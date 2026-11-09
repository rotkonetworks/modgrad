//! Faithful Ctm CTM forward pass — single neuron pool.
//!
//! Matches `ContinuousThoughtMachine.forward()` from ctm.py exactly.
//! One synapse (U-Net), one NLM, two sync readouts, multihead attention.
//! No regions, no neuromod, no Hebbian. Just the core CTM algorithm.

use modgrad_compute::neuron::Linear;
use super::weights::{CtmWeights, CtmState};
use crate::sync_norm::SyncNorm;

/// Result of one forward pass.
pub struct CtmOutput {
    /// Predictions at each tick: predictions[t] has length out_dims.
    pub predictions: Vec<Vec<f32>>,
    /// Certainty at each tick: [normalized_entropy, 1 - normalized_entropy].
    pub certainties: Vec<[f32; 2]>,
    /// Final sync output.
    pub sync_out: Vec<f32>,
    /// Adaptive exit: per-tick instantaneous exit probability λ_t ∈ (0,1).
    /// Empty when exit gate is off.
    pub exit_lambdas: Vec<f32>,
    /// How many ticks actually ran (may be < iterations if early exit).
    pub ticks_used: usize,
    /// Per-tick activated states, flat `[ticks_used * d_model]`.
    /// Only populated when `config.collect_trajectories` is true — enables
    /// episodic-memory trajectory storage. Empty otherwise.
    pub trajectory: Vec<f32>,
}

/// Input to a CTM forward pass. Carries the projection state of the
/// observation; the episodic-memory behavior is owned by
/// `state.episodic.is_some()`, not by which constructor was called.
///
/// Per the SaaF symmetry-duals review (#6.4): three near-identical
/// `ctm_forward*` entry points with the same internal tick loop were
/// branching on input-shape encoded as a function name. This enum
/// makes the projection state explicit; callers that want to bypass
/// `kv_proj` use `Projected`.
pub enum CtmInput<'a> {
    /// Raw observation, will be projected through `kv_proj` + LayerNorm
    /// before MHA. Most callers want this.
    ///
    /// `obs`: `[n_tokens × raw_dim]` flat. `raw_dim` must equal
    /// `w.kv_proj.in_dim`.
    Raw { obs: &'a [f32], n_tokens: usize, raw_dim: usize },
    /// Pre-projected KV — already in `d_input` space. Used by callers
    /// that have their own projection chain (e.g. external embedding
    /// table, frozen language model bridge).
    Projected { kv: &'a [f32], n_tokens: usize },
}

/// Faithful CTM forward pass.
///
/// When `state.episodic` is `Some` and non-empty, episodic entries are
/// prepended to the MHA KV stream. After the tick loop completes, the
/// current observation's projected KV is appended to episodic memory.
/// `state.episodic = None` is the no-memory default.
pub fn ctm_forward(
    w: &CtmWeights,
    state: &mut CtmState,
    input: CtmInput<'_>,
) -> CtmOutput {
    let d_in = w.config.d_input;

    // Step 1: produce this call's KV (project Raw, pass through Projected).
    let (new_kv, n_new) = match input {
        CtmInput::Raw { obs, n_tokens, raw_dim } => {
            let mut kv = Vec::with_capacity(n_tokens * d_in);
            for t in 0..n_tokens {
                let tok = &obs[t * raw_dim..(t + 1) * raw_dim];
                let mut projected = {
                    let _g = crate::dispatch_profile::Guard::new(
                        crate::dispatch_profile::DispatchKind::KvProj);
                    w.kv_proj.forward(tok)
                };
                affine_ln(&mut projected, &w.kv_ln_gamma, &w.kv_ln_beta);
                kv.extend_from_slice(&projected);
            }
            (kv, n_tokens)
        }
        CtmInput::Projected { kv, n_tokens } => (kv.to_vec(), n_tokens),
    };

    // Step 2: prepend episodic entries if present. Episodic store owns
    // its own already-projected KV ring; concat is in d_input space.
    let has_episodic_entries =
        state.episodic.as_ref().map_or(false, |e| !e.is_empty());
    let (kv_used, n_total) = if has_episodic_entries {
        let ep = state.episodic.as_ref().unwrap();
        let ep_n = ep.n_tokens();
        let mut combined = Vec::with_capacity((ep_n + n_new) * d_in);
        combined.extend_from_slice(&ep.as_kv());
        combined.extend_from_slice(&new_kv);
        (combined, ep_n + n_new)
    } else {
        (new_kv.clone(), n_new)
    };

    // Step 3: tick loop on the combined KV.
    let output = ctm_forward_with_kv(w, state, &kv_used, n_total);

    // Step 4: persist this call's KV into episodic if the slot exists.
    // (Empty episodic still gets pushed to — first-call bootstrap.)
    if let Some(ref mut mem) = state.episodic {
        for t in 0..n_new {
            mem.push(&new_kv[t * d_in..(t + 1) * d_in]);
        }
    }

    output
}

/// Forward pass with pre-built KV buffer (skips kv_proj). Private
/// because the public surface routes everything through `CtmInput`.
///
/// **Cross-forward state contract** (relevant for AdaptiveGate /
/// Certainty early-exit and any caller reusing a `CtmState`):
///
/// - `state.alpha_out` / `state.beta_out`: **reset every call**. The
///   `sync_init` invocation below clears and re-initialises them
///   from `state.activated` regardless of how the previous forward
///   exited. There is no cross-forward bleed of sync accumulators
///   even when the prior forward terminated mid-trajectory.
/// - `state.alpha_action` / `state.beta_action` (Option): **vestigial
///   on `CtmState`**; the action sync uses local Vecs inside this
///   function and never writes back. The struct fields exist for
///   serialisation symmetry with `*_out`.
/// - `state.activated` / `state.trace`: **persist across forwards**.
///   `sync_init` *reads* the previous activated to seed `alpha_out`,
///   then the tick loop fully overwrites both. Continuous-thinking
///   semantics: a caller that reuses a `CtmState` is implicitly
///   running connected trajectories. A caller that wants fresh
///   thinking per sample must construct a new `CtmState`.
/// - `state.episodic`: persists by design (the memory store).
fn ctm_forward_with_kv(
    w: &CtmWeights,
    state: &mut CtmState,
    kv: &[f32],
    n_tokens: usize,
) -> CtmOutput {
    ctm_forward_with_kv_inner(w, state, kv, n_tokens, None)
}

/// Like `ctm_forward` but also returns the per-tick × per-head softmax
/// attention weights over input tokens, shape `[ticks_used][n_heads][n_tokens]`.
/// Used by visualisation tools (and any caller wanting to inspect what
/// the CTM is attending to). Numerics match `ctm_forward` exactly when
/// `state` is constructed identically.
pub fn ctm_forward_with_attn_trace(
    w: &CtmWeights,
    state: &mut CtmState,
    input: CtmInput<'_>,
) -> (CtmOutput, Vec<Vec<Vec<f32>>>) {
    let d_in = w.config.d_input;
    let (new_kv, n_new) = match input {
        CtmInput::Raw { obs, n_tokens, raw_dim } => {
            let mut kv = Vec::with_capacity(n_tokens * d_in);
            for t in 0..n_tokens {
                let tok = &obs[t * raw_dim..(t + 1) * raw_dim];
                let mut projected = w.kv_proj.forward(tok);
                affine_ln(&mut projected, &w.kv_ln_gamma, &w.kv_ln_beta);
                kv.extend_from_slice(&projected);
            }
            (kv, n_tokens)
        }
        CtmInput::Projected { kv, n_tokens } => (kv.to_vec(), n_tokens),
    };
    let has_episodic_entries =
        state.episodic.as_ref().map_or(false, |e| !e.is_empty());
    let (kv_used, n_total) = if has_episodic_entries {
        let ep = state.episodic.as_ref().unwrap();
        let ep_n = ep.n_tokens();
        let mut combined = Vec::with_capacity((ep_n + n_new) * d_in);
        combined.extend_from_slice(&ep.as_kv());
        combined.extend_from_slice(&new_kv);
        (combined, ep_n + n_new)
    } else {
        (new_kv.clone(), n_new)
    };
    let mut trace: Vec<Vec<Vec<f32>>> = Vec::with_capacity(w.config.iterations);
    let output = ctm_forward_with_kv_inner(w, state, &kv_used, n_total, Some(&mut trace));
    if let Some(ref mut mem) = state.episodic {
        for t in 0..n_new {
            mem.push(&new_kv[t * d_in..(t + 1) * d_in]);
        }
    }
    (output, trace)
}

fn ctm_forward_with_kv_inner(
    w: &CtmWeights,
    state: &mut CtmState,
    kv: &[f32],
    n_tokens: usize,
    mut attn_trace: Option<&mut Vec<Vec<Vec<f32>>>>,
) -> CtmOutput {
    let cfg = &w.config;
    let d = cfg.d_model;
    let d_in = cfg.d_input;
    let k = cfg.iterations;
    let m = cfg.memory_length;

    let r_out: Vec<f32> = w.decay_params_out.iter()
        .map(|&p| (-p.clamp(0.0, 15.0)).exp()).collect();
    let r_action: Vec<f32> = w.decay_params_action.iter()
        .map(|&p| (-p.clamp(0.0, 15.0)).exp()).collect();

    sync_init(&state.activated, &w.sync_out_left, &w.sync_out_right,
        &mut state.alpha_out, &mut state.beta_out);

    let mut alpha_action: Vec<f32> = Vec::new();
    let mut beta_action: Vec<f32> = Vec::new();
    let mut action_initialized = false;

    let mut predictions = Vec::with_capacity(k);
    let mut certainties = Vec::with_capacity(k);
    let mut exit_lambdas: Vec<f32> = Vec::new();
    let mut exit_cdf = 0.0f32;
    let mut survival = 1.0f32;
    let collect_traj = cfg.collect_trajectories;
    let mut trajectory = if collect_traj { Vec::with_capacity(k * d) } else { Vec::new() };

    for _tick in 0..k {
        let sync_action = if !action_initialized {
            sync_init(&state.activated, &w.sync_action_left, &w.sync_action_right,
                &mut alpha_action, &mut beta_action);
            action_initialized = true;
            sync_read(w.config.sync_norm, &alpha_action, &beta_action)
        } else {
            sync_update(&state.activated, &w.sync_action_left, &w.sync_action_right,
                &mut alpha_action, &mut beta_action, &r_action, w.config.sync_norm)
        };

        let q = {
            let _g = crate::dispatch_profile::Guard::new(
                crate::dispatch_profile::DispatchKind::QProj);
            w.q_proj.forward(&sync_action)
        };
        let attn_out = {
            let _g = crate::dispatch_profile::Guard::new(
                crate::dispatch_profile::DispatchKind::MhaIn);
            if attn_trace.is_some() {
                let mut tick_attn: Vec<Vec<f32>> = Vec::new();
                let out = multihead_attention_with_attn(
                    &q, kv, n_tokens, d_in, cfg.heads,
                    &w.mha_in_proj, &w.mha_out_proj,
                    w.attn_sink_key.as_deref(),
                    Some(&mut tick_attn),
                );
                if let Some(ref mut t) = attn_trace { t.push(tick_attn); }
                out
            } else {
                multihead_attention(
                    &q, kv, n_tokens, d_in, cfg.heads,
                    &w.mha_in_proj, &w.mha_out_proj,
                    w.attn_sink_key.as_deref(),
                )
            }
        };

        let mut pre_syn = Vec::with_capacity(d_in + d);
        pre_syn.extend_from_slice(&attn_out);
        pre_syn.extend_from_slice(&state.activated);
        let pre_act = {
            let _g = crate::dispatch_profile::Guard::new(
                crate::dispatch_profile::DispatchKind::Synapse);
            w.synapse.forward(&pre_syn)
        };

        for n in 0..d {
            let base = n * m;
            state.trace.copy_within(base + 1..base + m, base);
            state.trace[base + m - 1] = pre_act[n];
        }

        state.activated = {
            let _g = crate::dispatch_profile::Guard::new(
                crate::dispatch_profile::DispatchKind::NlmS1);
            nlm_forward(&state.trace, &w.nlm_stage1, w.nlm_stage2.as_ref(), d)
        };

        if collect_traj {
            trajectory.extend_from_slice(&state.activated);
        }

        let sync_out = sync_update(&state.activated, &w.sync_out_left, &w.sync_out_right,
            &mut state.alpha_out, &mut state.beta_out, &r_out, w.config.sync_norm);

        let pred = {
            let _g = crate::dispatch_profile::Guard::new(
                crate::dispatch_profile::DispatchKind::OutProjRegion);
            w.output_proj.forward(&sync_out)
        };
        let cert = compute_certainty(&pred);
        predictions.push(pred);
        certainties.push(cert);

        match &cfg.exit_strategy {
            crate::config::ExitStrategy::AdaptiveGate { threshold, .. } => {
                if let Some(ref gate) = w.exit_gate {
                    let _g = crate::dispatch_profile::Guard::new(
                        crate::dispatch_profile::DispatchKind::ExitGateRegion);
                    let gate_logit = gate.forward(&sync_out);
                    let lambda = 1.0 / (1.0 + (-gate_logit[0]).exp());
                    exit_lambdas.push(lambda);
                    let p_exit = lambda * survival;
                    exit_cdf += p_exit;
                    survival *= 1.0 - lambda;
                    if exit_cdf > *threshold { break; }
                }
            }
            crate::config::ExitStrategy::Certainty { threshold } => {
                if cert[1] > *threshold { break; }
            }
            crate::config::ExitStrategy::None => {}
        }
    }

    let ticks_used = predictions.len();
    let sync_out = sync_read(w.config.sync_norm, &state.alpha_out, &state.beta_out);
    CtmOutput { predictions, certainties, sync_out, exit_lambdas, ticks_used, trajectory }
}
// ─── Sync (random-pairing) ─────────────────────────────────

/// Initialize sync accumulators from current activations.
fn sync_init(
    activated: &[f32], left: &[usize], right: &[usize],
    alpha: &mut Vec<f32>, beta: &mut Vec<f32>,
) {
    let n = left.len();
    alpha.clear();
    alpha.reserve(n);
    beta.clear();
    beta.resize(n, 1.0);
    for i in 0..n {
        alpha.push(activated[left[i]] * activated[right[i]]);
    }
}

/// Update sync accumulators with exponential decay.
fn sync_update(
    activated: &[f32], left: &[usize], right: &[usize],
    alpha: &mut Vec<f32>, beta: &mut Vec<f32>, r: &[f32], norm: SyncNorm,
) -> Vec<f32> {
    let n = left.len();
    for i in 0..n {
        let pw = activated[left[i]] * activated[right[i]];
        alpha[i] = r[i] * alpha[i] + pw;
        beta[i] = r[i] * beta[i] + 1.0;
    }
    sync_read(norm, alpha, beta)
}

/// Read normalized sync: `alpha / norm(beta)` (see [`SyncNorm`]).
fn sync_read(norm: SyncNorm, alpha: &[f32], beta: &[f32]) -> Vec<f32> {
    norm.read_all(alpha, beta)
}

// ─── Batched sync (per-example offsets) ────────────────────────
// The sync recurrence is independent across examples, so the batched
// variants are the scalar ones with an outer batch loop: `activated` is
// `[batch × d_model]`, `alpha`/`beta`/`sync` are `[batch × n_pairs]`.
// (Tiny / host-side — no GEMM here; this is plumbing so the tick loop can
// carry B examples.)

/// Batched `sync_init`: `alpha[b,i] = activated[b,left]·activated[b,right]`,
/// `beta = 1`. Sizes `alpha`/`beta` to `batch × n_pairs`.
#[cfg_attr(not(test), allow(dead_code))]
fn sync_init_batched(
    activated: &[f32], left: &[usize], right: &[usize],
    alpha: &mut Vec<f32>, beta: &mut Vec<f32>, batch: usize, d_model: usize,
) {
    let n = left.len();
    alpha.clear();
    alpha.resize(batch * n, 0.0);
    beta.clear();
    beta.resize(batch * n, 1.0);
    for b in 0..batch {
        let ao = b * d_model;
        for i in 0..n {
            alpha[b * n + i] = activated[ao + left[i]] * activated[ao + right[i]];
        }
    }
}

/// Batched `sync_update` with exponential decay. Returns `[batch × n_pairs]`.
#[cfg_attr(not(test), allow(dead_code))]
fn sync_update_batched(
    activated: &[f32], left: &[usize], right: &[usize],
    alpha: &mut [f32], beta: &mut [f32], r: &[f32], batch: usize, d_model: usize,
    norm: SyncNorm,
) -> Vec<f32> {
    let n = left.len();
    let mut sync = vec![0.0f32; batch * n];
    for b in 0..batch {
        let ao = b * d_model;
        let so = b * n;
        for i in 0..n {
            let pw = activated[ao + left[i]] * activated[ao + right[i]];
            alpha[so + i] = r[i] * alpha[so + i] + pw;
            beta[so + i] = r[i] * beta[so + i] + 1.0;
            sync[so + i] = norm.read(alpha[so + i], beta[so + i]);
        }
    }
    sync
}

/// Batched `sync_update_reverse_host` — the Bug-3 recurrence carry per
/// example. `d_sync`/`alpha`/`beta`/`d_alpha_carry` are `[batch × n_pairs]`,
/// `activated`/`d_activated` are `[batch × d_model]`.
#[cfg_attr(not(test), allow(dead_code))]
fn sync_update_reverse_host_batched(
    d_sync: &[f32], activated: &[f32], _alpha: &[f32], beta: &[f32], r: &[f32],
    left: &[usize], right: &[usize],
    d_activated: &mut [f32], d_alpha_carry: &mut [f32],
    batch: usize, d_model: usize, norm: SyncNorm,
) {
    let n = left.len();
    for b in 0..batch {
        let ao = b * d_model;
        let so = b * n;
        for i in 0..n {
            let a_i = d_sync[so + i] * norm.d_alpha(beta[so + i]) + r[i] * d_alpha_carry[so + i];
            d_activated[ao + left[i]] += a_i * activated[ao + right[i]];
            d_activated[ao + right[i]] += a_i * activated[ao + left[i]];
            d_alpha_carry[so + i] = a_i;
        }
    }
}

// ─── NLM (trace processor) ─────────────────────────────────

/// Per-neuron GLU: [n_neurons × 2k] → [n_neurons × k].
fn per_neuron_glu(x: &[f32], n_neurons: usize, out_per: usize) -> Vec<f32> {
    let half = out_per / 2;
    let mut result = Vec::with_capacity(n_neurons * half);
    for n in 0..n_neurons {
        let base = n * out_per;
        for j in 0..half {
            let val = x[base + j];
            let gate = 1.0 / (1.0 + (-x[base + half + j]).exp());
            result.push(val * gate);
        }
    }
    result
}

fn nlm_forward(
    trace: &[f32],
    stage1: &modgrad_compute::neuron::SuperLinear,
    stage2: Option<&modgrad_compute::neuron::SuperLinear>,
    d_model: usize,
) -> Vec<f32> {
    let s1 = stage1.forward(trace);
    let s1_glu = per_neuron_glu(&s1, d_model, stage1.out_per);

    if let Some(s2) = stage2 {
        let s2_out = s2.forward(&s1_glu);
        per_neuron_glu(&s2_out, d_model, s2.out_per)
    } else {
        s1_glu
    }
}

// ─── Multihead attention ───────────────────────────────────

fn multihead_attention(
    q_in: &[f32],
    kv_flat: &[f32],
    n_tokens: usize,
    d_input: usize,
    n_heads: usize,
    in_proj: &Linear,
    out_proj: &Linear,
    sink_key: Option<&[f32]>,
) -> Vec<f32> {
    multihead_attention_with_attn(q_in, kv_flat, n_tokens, d_input, n_heads, in_proj, out_proj, sink_key, None)
}

/// Like `multihead_attention` but optionally writes per-head softmax
/// weights into `attn_out` as `[head][token]`. Used by
/// `ctm_forward_with_attn_trace` for visualisation; behaviour and
/// numerics are identical to `multihead_attention` when `attn_out` is None.
fn multihead_attention_with_attn(
    q_in: &[f32],       // [d_input]
    kv_flat: &[f32],    // [n_tokens × d_input]
    n_tokens: usize,
    d_input: usize,
    n_heads: usize,
    in_proj: &Linear,    // d_input → 3×d_input
    out_proj: &Linear,   // d_input → d_input
    sink_key: Option<&[f32]>, // zero-value sink key [d_input] (crate::attn_sink)
    attn_out: Option<&mut Vec<Vec<f32>>>,
) -> Vec<f32> {
    let d_head = d_input / n_heads;
    let scale = 1.0 / (d_head as f32).sqrt();

    // Project query
    let q_full = linear_slice(q_in, in_proj, 0, d_input);

    // Project all KV tokens
    let mut k_all = Vec::with_capacity(n_tokens * d_input);
    let mut v_all = Vec::with_capacity(n_tokens * d_input);
    for t in 0..n_tokens {
        let tok = &kv_flat[t * d_input..(t + 1) * d_input];
        k_all.extend_from_slice(&linear_slice(tok, in_proj, d_input, 2 * d_input));
        v_all.extend_from_slice(&linear_slice(tok, in_proj, 2 * d_input, 3 * d_input));
    }

    // Per-head scaled dot-product attention
    let mut concat_heads = Vec::with_capacity(d_input);
    let collect_attn = attn_out.is_some();
    let mut per_head_weights: Vec<Vec<f32>> = if collect_attn {
        Vec::with_capacity(n_heads)
    } else { Vec::new() };
    for h in 0..n_heads {
        let q_h = &q_full[h * d_head..(h + 1) * d_head];

        // Scores
        let mut scores = Vec::with_capacity(n_tokens);
        for t in 0..n_tokens {
            let k_h = &k_all[t * d_input + h * d_head..t * d_input + (h + 1) * d_head];
            let dot: f32 = q_h.iter().zip(k_h).map(|(&a, &b)| a * b).sum();
            scores.push(dot * scale);
        }

        // Softmax (legacy arithmetic kept verbatim when there is no sink,
        // so sink-less checkpoints stay bit-identical).
        let weights: Vec<f32> = match crate::attn_sink::sink_logit(sink_key, q_h, h, d_head, scale) {
            None => {
                let max_s = scores.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
                let exp_s: Vec<f32> = scores.iter().map(|&s| (s - max_s).exp()).collect();
                let sum_s: f32 = exp_s.iter().sum();
                let inv_sum = 1.0 / sum_s;
                exp_s.iter().map(|&e| e * inv_sum).collect()
            }
            Some(s) => crate::attn_sink::softmax_with_sink(&scores, s).0,
        };

        // Weighted sum of values (the sink's value is zero: it contributes nothing)
        let mut head_out = vec![0.0f32; d_head];
        let mut head_weights: Vec<f32> = if collect_attn {
            Vec::with_capacity(n_tokens)
        } else { Vec::new() };
        for t in 0..n_tokens {
            let w = weights[t];
            if collect_attn { head_weights.push(w); }
            let v_h = &v_all[t * d_input + h * d_head..t * d_input + (h + 1) * d_head];
            for j in 0..d_head {
                head_out[j] += w * v_h[j];
            }
        }
        if collect_attn { per_head_weights.push(head_weights); }
        concat_heads.extend_from_slice(&head_out);
    }

    if let Some(out) = attn_out { *out = per_head_weights; }
    out_proj.forward(&concat_heads)
}

/// Partial matvec: compute rows `[row_start, row_end)` of
/// `out = linear.weight @ x + linear.bias`.
///
/// The slice `linear.weight[row_start * in_dim .. row_end * in_dim]`
/// is contiguous (weight is row-major `[out_dim × in_dim]`), so the
/// partial computation is itself a well-formed matvec on the weight
/// sub-block — dispatched through `ops::matvec`.
fn linear_slice(x: &[f32], linear: &Linear, row_start: usize, row_end: usize) -> Vec<f32> {
    let in_dim = linear.in_dim;
    let out_dim = row_end - row_start;
    let w_slice = &linear.weight[row_start * in_dim..row_end * in_dim];
    let b_slice = &linear.bias[row_start..row_end];
    let mut out = vec![0.0f32; out_dim];
    modgrad_device::backend::ops::matvec(
        x, w_slice, b_slice, &mut out,
        out_dim, in_dim,
        modgrad_device::backend::QuantKind::F32,
    ).expect("linear_slice: matvec dispatch");
    out
}

// ─── Certainty ─────────────────────────────────────────────

pub fn compute_certainty_pub(prediction: &[f32]) -> [f32; 2] { compute_certainty(prediction) }

fn compute_certainty(prediction: &[f32]) -> [f32; 2] {
    let n = prediction.len();
    if n <= 1 { return [0.0, 1.0]; }
    let max_p = prediction.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    let exp_s: Vec<f32> = prediction.iter().map(|&x| (x - max_p).exp()).collect();
    let sum: f32 = exp_s.iter().sum();
    let max_ent = (n as f32).ln();
    let ent: f32 = exp_s.iter()
        .map(|&e| { let p = e / sum; if p > 1e-10 { -p * p.ln() } else { 0.0 } })
        .sum();
    let ne = if max_ent > 0.0 { (ent / max_ent).clamp(0.0, 1.0) } else { 0.0 };
    [ne, 1.0 - ne]
}

// ─── Affine LayerNorm ──────────────────────────────────────

fn affine_ln(x: &mut [f32], gamma: &[f32], beta: &[f32]) {
    let n = x.len();
    if n == 0 { return; }
    let nf = n as f32;
    let mean: f32 = x.iter().sum::<f32>() / nf;
    let var: f32 = x.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / nf;
    let inv_std = 1.0 / (var + 1e-5).sqrt();
    for i in 0..n {
        x[i] = gamma[i] * (x[i] - mean) * inv_std + beta[i];
    }
}
// Device-generic CTM forward pass. v0 covers the core path:
//   - Raw single-token input
//   - Standard tick loop with kv_proj → MHA → synapse → trace shift
//     → NLM → output_proj
//   - ExitStrategy::None (no exit gate)
//   - No episodic memory
//   - No trajectory collection
//
// Big matvecs (kv_proj, q_proj, mha_in/out_proj, output_proj),
// synapse U-Net, and NLM SuperLinears all route through the typed
// cascade — for D = Rocm, weights stay on-device.
//
// Orchestration ops (sync_init/sync_update, per-head softmax+reduction
// in MHA, per-neuron GLU, trace shift) currently fall back to host
// computation per tick. They are small (O(d_model × n_heads × n_tokens))
// and the matmuls dwarf them; full Path-C kernelisation is a v1
// optimisation tracked as TODO. The download/upload bracket around
// these ops is the visible host-fallback PCIe cost.

use modgrad_device::backend::tensor as tensor_typed;
use modgrad_device::backend::tensor::{Device as TensorDevice, Tensor};
use modgrad_memory::gated_delta_device::{GatedDeltaMemory, Step as GDStep};
use modgrad_device::backend::BackendError;
use crate::weights::CtmWeightsTyped;

/// Forward pass through a typed CTM cell. Mirrors `ctm_forward` for
/// the supported feature subset (single-token Raw input, no episodic,
/// no exit gate, no trajectory). Returns identical output (within
/// float tolerance) to the untyped path on the same weights and input.
pub fn ctm_forward_typed<D: TensorDevice>(
    w: &CtmWeightsTyped<D>,
    activated: &mut Vec<f32>,   // [d_model], persistent across ticks
    trace: &mut Vec<f32>,       // [d_model × memory_length], persistent
    obs: &[f32],                 // [raw_input_dim] single token
) -> Result<CtmOutput, BackendError> {
    refuse_state_ln(w, "ctm_forward_typed");
    let cfg = &w.config;
    let d = cfg.d_model;
    let d_in = cfg.d_input;
    let k = cfg.iterations;
    let m = cfg.memory_length;

    // ── Step 1: project the single observation token → d_input ──
    let obs_t = Tensor::<D>::from_slice(obs)?;
    let proj_pre_ln = w.kv_proj.forward(&obs_t)?;
    let mut kv_t = Tensor::<D>::zeros(d_in)?;
    tensor_typed::layer_norm(
        &proj_pre_ln, &w.kv_ln_gamma, &w.kv_ln_beta,
        &mut kv_t, 1, d_in,
    )?;
    // kv on host for the multi-head softmax dance (host-fallback
    // orchestration; see module-level comment).
    let kv_host: Vec<f32> = kv_t.to_vec()?;
    let n_tokens = 1;

    // ── Step 2: tick-loop bookkeeping (mirrors ctm_forward_with_kv) ──
    let mut alpha_out: Vec<f32> = Vec::new();
    let mut beta_out: Vec<f32> = Vec::new();
    let decay_out_host: Vec<f32> = w.decay_params_out.to_vec()?
        .iter().map(|&p| (-p.clamp(0.0, 15.0)).exp()).collect();
    let decay_action_host: Vec<f32> = w.decay_params_action.to_vec()?
        .iter().map(|&p| (-p.clamp(0.0, 15.0)).exp()).collect();

    sync_init(activated, &w.sync_out_left, &w.sync_out_right,
        &mut alpha_out, &mut beta_out);

    let mut alpha_action: Vec<f32> = Vec::new();
    let mut beta_action: Vec<f32> = Vec::new();
    let mut action_initialized = false;

    let mut predictions = Vec::with_capacity(k);
    let mut certainties = Vec::with_capacity(k);

    // ── Step 3: tick loop. Same structure as ctm_forward_with_kv. ──
    for _tick in 0..k {
        // 3a. sync_action via host (small per-pair).
        let sync_action: Vec<f32> = if !action_initialized {
            sync_init(activated, &w.sync_action_left, &w.sync_action_right,
                &mut alpha_action, &mut beta_action);
            action_initialized = true;
            sync_read(w.config.sync_norm, &alpha_action, &beta_action)
        } else {
            sync_update(activated, &w.sync_action_left, &w.sync_action_right,
                &mut alpha_action, &mut beta_action, &decay_action_host, w.config.sync_norm)
        };

        // 3b. q_proj on device.
        let sa_t = Tensor::<D>::from_slice(&sync_action)?;
        let q_t = w.q_proj.forward(&sa_t)?;

        // 3c. MHA. v0: download q, run host MHA helper. The two big
        //     matvecs (mha_in_proj, mha_out_proj) go through typed
        //     Linear; the per-head softmax+sum stays host (it's
        //     n_heads × n_tokens × d_head — small for typical CTM).
        let q_host: Vec<f32> = q_t.to_vec()?;
        let attn_out_host = multihead_attention_typed_helper::<D>(
            &q_host, &kv_host, n_tokens, d_in, cfg.heads,
            &w.mha_in_proj, &w.mha_out_proj, w.attn_sink_key.as_deref(),
        )?;

        // 3d. concat(attn_out, activated) → synapse U-Net.
        let mut pre_syn_host = Vec::with_capacity(d_in + d);
        pre_syn_host.extend_from_slice(&attn_out_host);
        pre_syn_host.extend_from_slice(activated);
        let pre_syn_t = Tensor::<D>::from_slice(&pre_syn_host)?;
        let pre_act_t = w.synapse.forward(&pre_syn_t)?;
        let pre_act_host: Vec<f32> = pre_act_t.to_vec()?;

        // 3e. trace shift (host bookkeeping).
        for n in 0..d {
            let base = n * m;
            trace.copy_within(base + 1..base + m, base);
            trace[base + m - 1] = pre_act_host[n];
        }

        // 3f. NLM stage1 + GLU + optional stage2 + GLU.
        let trace_t = Tensor::<D>::from_slice(trace)?;
        let activated_new_host = nlm_forward_typed_helper::<D>(
            &trace_t, &w.nlm_stage1, w.nlm_stage2.as_ref(), d,
        )?;
        *activated = activated_new_host;

        // 3g. sync_out update.
        let sync_out = sync_update(activated, &w.sync_out_left, &w.sync_out_right,
            &mut alpha_out, &mut beta_out, &decay_out_host, w.config.sync_norm);

        // 3h. output_proj on device.
        let so_t = Tensor::<D>::from_slice(&sync_out)?;
        let pred_t = w.output_proj.forward(&so_t)?;
        let pred_host: Vec<f32> = pred_t.to_vec()?;
        let cert = compute_certainty(&pred_host);
        predictions.push(pred_host);
        certainties.push(cert);
    }

    let ticks_used = predictions.len();
    let sync_out_final = sync_read(w.config.sync_norm, &alpha_out, &beta_out);
    Ok(CtmOutput {
        predictions,
        certainties,
        sync_out: sync_out_final,
        exit_lambdas: Vec::new(),
        ticks_used,
        trajectory: Vec::new(),
    })
}

// ─── ctm_forward_typed_with_cache + ctm_backward_typed ───────
//
// Slice 4 orchestration: forward returns every intermediate the
// matched backward needs; backward walks reverse-tick consuming
// the cache. v0 covers the same feature subset as ctm_forward_typed
// (single-token, no episodic, no exit gate) — full features land
// after the parity loop is closed.

/// Per-tick cache populated by `ctm_forward_typed_with_cache`.
pub struct TickCacheTyped<D: TensorDevice> {
    pub sync_action: Vec<f32>,
    pub q: Tensor<D>,
    pub mha: MhaCacheTyped<D>,
    pub attn_out: Tensor<D>,
    pub activated_pre_tick: Vec<f32>,    // activated[] before this tick's NLM
    pub activated_post: Vec<f32>,         // activated[] after this tick's NLM (sync_out reads this)
    pub trace_pre_tick: Vec<f32>,         // trace before shift
    pub synapse_input: Tensor<D>,         // [d_input + d_model] the "concat(attn, activated)"
    pub synapse_cache: super::synapse::SynapseUNetCacheTyped<D>,
    pub pre_act: Tensor<D>,                // synapse output (= NLM input via shift)
    pub trace_post_shift: Vec<f32>,
    pub nlm: NlmCacheTyped<D>,
    pub sync_out_for_pred: Vec<f32>,       // post-update sync, fed into output_proj
    pub alpha_out_post: Vec<f32>,
    pub beta_out_post: Vec<f32>,
    pub alpha_action_post: Vec<f32>,
    pub beta_action_post: Vec<f32>,
}

/// Top-level cache: per-tick + KV path intermediates from before the loop.
pub struct CtmCacheTyped<D: TensorDevice> {
    pub obs: Tensor<D>,                    // raw obs token
    pub kv_pre_ln: Tensor<D>,              // kv_proj output before LN
    pub kv_ln_cache: Tensor<D>,            // mean+rstd from layer_norm_train
    pub kv: Tensor<D>,                     // post-LN, fed into MHA per tick
    pub ticks: Vec<TickCacheTyped<D>>,
    pub d_input: usize,
    pub d_model: usize,
    pub raw_input_dim: usize,
    pub memory_length: usize,
    /// Per-tick gated-delta test-time-memory steps (empty unless memory is on).
    /// Device-agnostic (host scalars/vectors), so it carries no `D`.
    pub mem_steps: Vec<GDStep>,
}

/// Forward pass with full cache for backward. Same algorithm as
/// `ctm_forward_typed` but captures every intermediate. No test-time memory.
pub fn ctm_forward_typed_with_cache<D: TensorDevice>(
    w: &CtmWeightsTyped<D>,
    activated: &mut Vec<f32>,
    trace: &mut Vec<f32>,
    obs: &[f32],
) -> Result<(CtmOutput, CtmCacheTyped<D>), BackendError> {
    ctm_forward_typed_with_cache_mem(w, activated, trace, obs, None)
}

/// As `ctm_forward_typed_with_cache`, plus an optional gated-delta test-time
/// memory (Family B). When `Some`, each tick reads the fresh activated state,
/// writes it into the memory's fast weight `S` (reset per call = per event),
/// and folds the primed recollection back before `sync_out` reads it. `S` and
/// the per-tick `Step`s live on the stack / in the returned cache, so gradients
/// flow through the CTM's own manual backward (`ctm_backward_typed_mem`).
#[allow(clippy::too_many_arguments)]
pub fn ctm_forward_typed_with_cache_mem<D: TensorDevice>(
    w: &CtmWeightsTyped<D>,
    activated: &mut Vec<f32>,
    trace: &mut Vec<f32>,
    obs: &[f32],
    mem: Option<&GatedDeltaMemory<D>>,
) -> Result<(CtmOutput, CtmCacheTyped<D>), BackendError> {
    refuse_state_ln(w, "ctm_forward_typed_with_cache_mem");
    let cfg = &w.config;
    let d = cfg.d_model;
    if let Some(m) = mem {
        // Folding the read-out into `activated` requires matching dims.
        assert_eq!(m.d_model(), d, "memory d_model must equal CTM d_model");
        assert_eq!(m.dim(), d, "memory dim must equal CTM d_model (square fold)");
    }
    let d_in = cfg.d_input;
    let k = cfg.iterations;
    let m = cfg.memory_length;

    // KV projection + LN with cache.
    let obs_t = Tensor::<D>::from_slice(obs)?;
    let kv_pre_ln = w.kv_proj.forward(&obs_t)?;
    let mut kv_post = Tensor::<D>::zeros(d_in)?;
    let mut kv_ln_cache = Tensor::<D>::zeros(2)?;
    tensor_typed::layer_norm_train(
        &kv_pre_ln, &w.kv_ln_gamma, &w.kv_ln_beta,
        &mut kv_post, &mut kv_ln_cache, 1, d_in,
    )?;
    let kv_host: Vec<f32> = kv_post.to_vec()?;
    let n_tokens = 1;

    // Bookkeeping.
    let mut alpha_out: Vec<f32> = Vec::new();
    let mut beta_out: Vec<f32> = Vec::new();
    let decay_out_host: Vec<f32> = w.decay_params_out.to_vec()?
        .iter().map(|&p| (-p.clamp(0.0, 15.0)).exp()).collect();
    let decay_action_host: Vec<f32> = w.decay_params_action.to_vec()?
        .iter().map(|&p| (-p.clamp(0.0, 15.0)).exp()).collect();
    sync_init(activated, &w.sync_out_left, &w.sync_out_right,
        &mut alpha_out, &mut beta_out);

    let mut alpha_action: Vec<f32> = Vec::new();
    let mut beta_action: Vec<f32> = Vec::new();
    let mut action_initialized = false;

    let mut predictions = Vec::with_capacity(k);
    let mut certainties = Vec::with_capacity(k);
    let mut tick_caches: Vec<TickCacheTyped<D>> = Vec::with_capacity(k);

    // Test-time memory running state (reset per call = per event) + step cache.
    let mut mem_s: Vec<f32> = mem.map(|m| m.new_state()).unwrap_or_default();
    let mut mem_steps: Vec<GDStep> = Vec::new();

    for _tick in 0..k {
        let activated_pre_tick = activated.clone();
        let trace_pre_tick = trace.clone();

        // sync_action.
        let sync_action: Vec<f32> = if !action_initialized {
            sync_init(activated, &w.sync_action_left, &w.sync_action_right,
                &mut alpha_action, &mut beta_action);
            action_initialized = true;
            sync_read(w.config.sync_norm, &alpha_action, &beta_action)
        } else {
            sync_update(activated, &w.sync_action_left, &w.sync_action_right,
                &mut alpha_action, &mut beta_action, &decay_action_host, w.config.sync_norm)
        };
        let alpha_action_post = alpha_action.clone();
        let beta_action_post = beta_action.clone();

        // q_proj.
        let sa_t = Tensor::<D>::from_slice(&sync_action)?;
        let q_t = w.q_proj.forward(&sa_t)?;
        let q_host: Vec<f32> = q_t.to_vec()?;

        // MHA with cache.
        let (attn_out_h, mha_cache) = multihead_attention_with_cache_typed::<D>(
            &q_host, &kv_host, n_tokens, d_in, cfg.heads,
            &w.mha_in_proj, &w.mha_out_proj, w.attn_sink_key.as_deref(),
        )?;
        let attn_out_t = Tensor::<D>::from_slice(&attn_out_h)?;

        // synapse input = concat(attn_out, activated).
        let mut pre_syn_host = Vec::with_capacity(d_in + d);
        pre_syn_host.extend_from_slice(&attn_out_h);
        pre_syn_host.extend_from_slice(activated);
        let pre_syn_t = Tensor::<D>::from_slice(&pre_syn_host)?;
        let (pre_act_t, synapse_cache) = w.synapse.forward_with_cache(&pre_syn_t)?;
        let pre_act_host: Vec<f32> = pre_act_t.to_vec()?;

        // Trace shift.
        for n in 0..d {
            let base = n * m;
            trace.copy_within(base + 1..base + m, base);
            trace[base + m - 1] = pre_act_host[n];
        }
        let trace_post_shift = trace.clone();

        // NLM forward with cache.
        let trace_t = Tensor::<D>::from_slice(trace)?;
        let (activated_new_host, nlm_cache) = nlm_forward_with_cache::<D>(
            &trace_t, &w.nlm_stage1, w.nlm_stage2.as_ref(), d,
        )?;
        *activated = activated_new_host;

        // Test-time memory: read the fresh activated state, write it into S, and
        // fold the primed recollection back BEFORE sync_out/activated_post — so
        // the memory steers this tick's readout and the next tick's input.
        if let Some(m) = mem {
            let (o, step) = m.step_forward(&mut mem_s, activated)?;
            for i in 0..d {
                activated[i] += o[i];
            }
            mem_steps.push(step);
        }
        let activated_post = activated.clone();

        // sync_out update.
        let sync_out = sync_update(activated, &w.sync_out_left, &w.sync_out_right,
            &mut alpha_out, &mut beta_out, &decay_out_host, w.config.sync_norm);
        let alpha_out_post = alpha_out.clone();
        let beta_out_post = beta_out.clone();

        // output_proj.
        let so_t = Tensor::<D>::from_slice(&sync_out)?;
        let pred_t = w.output_proj.forward(&so_t)?;
        let pred_host: Vec<f32> = pred_t.to_vec()?;
        let cert = compute_certainty(&pred_host);
        predictions.push(pred_host);
        certainties.push(cert);

        tick_caches.push(TickCacheTyped {
            sync_action,
            q: q_t,
            mha: mha_cache,
            attn_out: attn_out_t,
            activated_pre_tick,
            activated_post,
            trace_pre_tick,
            synapse_input: pre_syn_t,
            synapse_cache,
            pre_act: pre_act_t,
            trace_post_shift,
            nlm: nlm_cache,
            sync_out_for_pred: sync_out,
            alpha_out_post,
            beta_out_post,
            alpha_action_post,
            beta_action_post,
        });
    }

    let ticks_used = predictions.len();
    let sync_out_final = sync_read(w.config.sync_norm, &alpha_out, &beta_out);
    let output = CtmOutput {
        predictions, certainties,
        sync_out: sync_out_final,
        exit_lambdas: Vec::new(),
        ticks_used,
        trajectory: Vec::new(),
    };
    let cache = CtmCacheTyped {
        obs: obs_t,
        kv_pre_ln,
        kv_ln_cache,
        kv: kv_post,
        ticks: tick_caches,
        d_input: d_in,
        d_model: d,
        raw_input_dim: obs.len(),
        memory_length: m,
        mem_steps,
    };
    Ok((output, cache))
}

/// Batched per-neuron GLU over `[batch × n_neurons × out_per]`. Every
/// (example, neuron) row is independent, so rows run in parallel with the
/// same per-element formula as `per_neuron_glu` (bit-identical).
/// `CtmWeightsTyped::state_ln`: parameter-free LayerNorm of each row of
/// `x` (`[batch × d]`) in place, `y = (x - mean) / sqrt(var + 1e-5)`
/// (biased variance). Returns each row's `rstd` for [`state_ln_backward`].
fn state_ln_forward(x: &mut [f32], batch: usize, d: usize) -> Vec<f32> {
    const EPS: f64 = 1e-5;
    assert_eq!(x.len(), batch * d, "state_ln_forward: x is not [batch x d]");
    let mut rstd = Vec::with_capacity(batch);
    for row in x.chunks_exact_mut(d) {
        let mean = row.iter().map(|&v| v as f64).sum::<f64>() / d as f64;
        let var = row.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / d as f64;
        let r = 1.0 / (var + EPS).sqrt();
        for v in row.iter_mut() { *v = ((*v as f64 - mean) * r) as f32; }
        rstd.push(r as f32);
    }
    rstd
}

/// Adjoint of [`state_ln_forward`]: given `dy` on the normed rows `y` and
/// their `rstd`, `dx = rstd · (dy − mean(dy) − y · mean(dy · y))`.
fn state_ln_backward(dy: &[f32], y: &[f32], rstd: &[f32], d: usize) -> Vec<f32> {
    assert!(dy.len() == y.len() && dy.len() == rstd.len() * d, "state_ln_backward: shape mismatch");
    let mut dx = vec![0.0f32; dy.len()];
    for (b, &r) in rstd.iter().enumerate() {
        let (g, yy) = (&dy[b * d..(b + 1) * d], &y[b * d..(b + 1) * d]);
        let mg = g.iter().map(|&v| v as f64).sum::<f64>() / d as f64;
        let mgy = g.iter().zip(yy).map(|(&a, &c)| a as f64 * c as f64).sum::<f64>() / d as f64;
        for j in 0..d { dx[b * d + j] = (r as f64 * (g[j] as f64 - mg - yy[j] as f64 * mgy)) as f32; }
    }
    dx
}

/// Entry points that do not implement `state_ln` refuse a model that sets it.
fn refuse_state_ln<D: TensorDevice>(w: &CtmWeightsTyped<D>, entry: &str) {
    assert!(!w.state_ln, "{entry}: state_ln is only implemented by the batched typed forward/backward");
}

fn per_neuron_glu_batched(x: &[f32], n_neurons: usize, out_per: usize, batch: usize) -> Vec<f32> {
    use crate::rayon_shim::*;
    let half = out_per / 2;
    let rows = batch * n_neurons;
    let mut out = vec![0.0f32; rows * half];
    if half == 0 { return out; }
    let row = |(r, o): (usize, &mut [f32])| {
        let xr = &x[r * out_per..(r + 1) * out_per];
        for j in 0..half {
            o[j] = xr[j] * (1.0 / (1.0 + (-xr[half + j]).exp()));
        }
    };
    if rows * half < 1 << 14 {
        out.chunks_mut(half).enumerate().for_each(row);
    } else {
        out.par_chunks_mut(half).enumerate().for_each(row);
    }
    out
}

/// Batched NLM forward — `trace` is `[batch × d_model × m]`, returns the
/// batched activated `[batch × d_model × out/2]` (flattened per example).
fn nlm_forward_batched<D: TensorDevice>(
    trace: &Tensor<D>,
    stage1: &tensor_typed::SuperLinear<D>,
    stage2: Option<&tensor_typed::SuperLinear<D>>,
    d_model: usize,
    batch: usize,
) -> Result<Vec<f32>, BackendError> {
    let s1 = stage1.forward_batched(trace, batch)?;
    let s1_glu = per_neuron_glu_batched(&s1.to_vec()?, d_model, stage1.out_per, batch);
    if let Some(s2) = stage2 {
        let s1_glu_t = Tensor::<D>::from_slice(&s1_glu)?;
        let s2_out = s2.forward_batched(&s1_glu_t, batch)?;
        Ok(per_neuron_glu_batched(&s2_out.to_vec()?, d_model, s2.out_per, batch))
    } else {
        Ok(s1_glu)
    }
}

/// Per-tick batched cache (M1) — the batched analog of [`TickCacheTyped`].
/// Host `Vec`s are `[batch × …]`; tensors carry the batch dim; `mha` is a
/// per-example B-loop. Consumed by `ctm_backward_typed_batched`.
/// Batched single-token MHA forward (M1 increment 3 — residency/de-loop).
/// Replaces the per-example B-loop over `multihead_attention_with_cache_typed`
/// with batched Linear GEMMs. For `n_tokens == 1` and no sink:
///   attn_out = out_proj( V ),  V = in_proj(kv)[2·d_input .. 3·d_input]
/// (softmax over one token = 1.0; Q/K irrelevant to the output). With an
/// attention sink ([`crate::attn_sink`]) each head's output is
/// `p_h · V_h`, `p_h = softmax([s_tok, s_sink])[0]`, so Q and K matter and
/// the query path gets gradient. `kv` and `q_in` are `[batch × d_input]`.
/// Returns `(attn_out [batch × d_input], cache)`.
#[allow(clippy::too_many_arguments)]
fn mha_single_token_forward_batched<D: TensorDevice>(
    kv: &[f32],
    q_in: &[f32],
    batch: usize,
    d_input: usize,
    n_heads: usize,
    in_proj: &tensor_typed::Linear<D>,
    out_proj: &tensor_typed::Linear<D>,
    sink_key: Option<&[f32]>,
) -> Result<(Vec<f32>, BatchedMhaCacheTyped<D>), BackendError> {
    let kv_t = Tensor::<D>::from_slice(kv)?;
    let mut proj = Tensor::<D>::zeros(batch * 3 * d_input)?;
    in_proj.forward_batched(&kv_t, &mut proj, batch)?;
    let proj_h: Vec<f32> = proj.to_vec()?;
    let mut v = vec![0.0f32; batch * d_input];
    for b in 0..batch {
        let src = b * 3 * d_input + 2 * d_input;
        v[b * d_input..(b + 1) * d_input].copy_from_slice(&proj_h[src..src + d_input]);
    }
    let sink = match sink_key {
        None => None,
        Some(key) => {
            let d_head = d_input / n_heads;
            let scale = 1.0 / (d_head as f32).sqrt();
            let q_t = Tensor::<D>::from_slice(q_in)?;
            let mut qproj = Tensor::<D>::zeros(batch * 3 * d_input)?;
            in_proj.forward_batched(&q_t, &mut qproj, batch)?;
            let qproj_h: Vec<f32> = qproj.to_vec()?;
            let mut q = vec![0.0f32; batch * d_input];
            let mut k = vec![0.0f32; batch * d_input];
            let mut p = vec![0.0f32; batch * n_heads];
            let mut concat = vec![0.0f32; batch * d_input];
            for b in 0..batch {
                q[b * d_input..(b + 1) * d_input]
                    .copy_from_slice(&qproj_h[b * 3 * d_input..b * 3 * d_input + d_input]);
                k[b * d_input..(b + 1) * d_input]
                    .copy_from_slice(&proj_h[b * 3 * d_input + d_input..b * 3 * d_input + 2 * d_input]);
                for h in 0..n_heads {
                    let o = b * d_input + h * d_head;
                    let q_h = &q[o..o + d_head];
                    let s_tok = q_h.iter().zip(&k[o..o + d_head]).map(|(&a, &c)| a * c).sum::<f32>() * scale;
                    let s_sink = crate::attn_sink::sink_logit(Some(key), q_h, h, d_head, scale).unwrap();
                    let ph = crate::attn_sink::softmax_with_sink(&[s_tok], s_sink).0[0];
                    p[b * n_heads + h] = ph;
                    for j in 0..d_head { concat[o + j] = ph * v[o + j]; }
                }
            }
            Some(BatchedSinkCache { q_in: q_in.to_vec(), q, k, p, concat })
        }
    };
    let head_in = sink.as_ref().map_or(&v, |c| &c.concat);
    let v_t = Tensor::<D>::from_slice(head_in)?;
    let mut out = Tensor::<D>::zeros(batch * d_input)?;
    out_proj.forward_batched(&v_t, &mut out, batch)?;
    let attn = out.to_vec()?;
    Ok((attn, BatchedMhaCacheTyped { v_batched: v, kv_batched: kv.to_vec(), sink, multi: None, _marker: std::marker::PhantomData }))
}

/// Batched single-token MHA backward. `d_out` is `[batch × d_input]`.
/// Accumulates out_proj + in_proj grads and returns
/// `(d_kv [batch × d_input], d_q_in)`. Without a sink `d_q_in` is `None`:
/// it is exactly zero for `n_tokens == 1`. With a sink it is the real
/// query gradient and the sink-key gradient accumulates into `sink.1`.
#[allow(clippy::too_many_arguments)]
fn mha_single_token_backward_batched<D: TensorDevice>(
    d_out: &[f32],
    cache: &BatchedMhaCacheTyped<D>,
    batch: usize,
    d_input: usize,
    n_heads: usize,
    in_proj: &tensor_typed::Linear<D>,
    out_proj: &tensor_typed::Linear<D>,
    d_in_w: &mut Tensor<D>, d_in_b: &mut Tensor<D>,
    d_out_w: &mut Tensor<D>, d_out_b: &mut Tensor<D>,
    sink: Option<(&[f32], &mut [f32])>,
) -> Result<(Vec<f32>, Option<Vec<f32>>), BackendError> {
    let d_out_t = Tensor::<D>::from_slice(d_out)?;
    let head_in = cache.sink.as_ref().map_or(&cache.v_batched, |c| &c.concat);
    let v_t = Tensor::<D>::from_slice(head_in)?;
    let mut d_concat = Tensor::<D>::zeros(batch * d_input)?;
    out_proj.backward_batched(&d_out_t, &v_t, d_out_w, d_out_b, &mut d_concat, batch)?;
    let d_concat_h: Vec<f32> = d_concat.to_vec()?;

    let mut upstream = vec![0.0f32; batch * 3 * d_input];
    let mut d_q_in = None;
    match (&cache.sink, sink) {
        (None, _) => {
            for b in 0..batch {
                let dst = b * 3 * d_input + 2 * d_input;
                upstream[dst..dst + d_input].copy_from_slice(&d_concat_h[b * d_input..(b + 1) * d_input]);
            }
        }
        (Some(c), Some((key, d_key))) => {
            let d_head = d_input / n_heads;
            let scale = 1.0 / (d_head as f32).sqrt();
            let mut up_q = vec![0.0f32; batch * 3 * d_input];
            for b in 0..batch {
                for h in 0..n_heads {
                    let o = b * d_input + h * d_head;
                    let ph = c.p[b * n_heads + h];
                    let mut dp = 0.0f32;
                    for j in 0..d_head {
                        dp += d_concat_h[o + j] * cache.v_batched[o + j];
                        upstream[b * 3 * d_input + 2 * d_input + h * d_head + j] = ph * d_concat_h[o + j];
                    }
                    let dot_wd = ph * dp;
                    let d_s_tok = ph * (dp - dot_wd) * scale;
                    let q_h = &c.q[o..o + d_head];
                    let mut d_q_h = vec![0.0f32; d_head];
                    for j in 0..d_head {
                        d_q_h[j] += d_s_tok * c.k[o + j];
                        upstream[b * 3 * d_input + d_input + h * d_head + j] = d_s_tok * q_h[j];
                    }
                    crate::attn_sink::sink_backward(key, 1.0 - ph, dot_wd, scale, q_h, h, d_head, &mut d_q_h, d_key);
                    up_q[b * 3 * d_input + h * d_head..b * 3 * d_input + (h + 1) * d_head].copy_from_slice(&d_q_h);
                }
            }
            let up_q_t = Tensor::<D>::from_slice(&up_q)?;
            let q_in_t = Tensor::<D>::from_slice(&c.q_in)?;
            let mut dq = Tensor::<D>::zeros(batch * d_input)?;
            in_proj.backward_batched(&up_q_t, &q_in_t, d_in_w, d_in_b, &mut dq, batch)?;
            d_q_in = Some(dq.to_vec()?);
        }
        (Some(_), None) => panic!("mha_single_token_backward_batched: forward used a sink, backward got none"),
    }
    let up_t = Tensor::<D>::from_slice(&upstream)?;
    let kv_t = Tensor::<D>::from_slice(&cache.kv_batched)?;
    let mut d_kv = Tensor::<D>::zeros(batch * d_input)?;
    in_proj.backward_batched(&up_t, &kv_t, d_in_w, d_in_b, &mut d_kv, batch)?;
    Ok((d_kv.to_vec()?, d_q_in))
}

/// Add a host-side sink-key gradient into the typed gradient tensor.
fn accumulate_sink_grad<D: TensorDevice>(
    grads: &mut crate::weights::CtmGradientsTyped<D>, g: Option<Vec<f32>>,
) -> Result<(), BackendError> {
    if let (Some(g), Some(t)) = (g, grads.d_attn_sink_key.as_mut()) {
        let n = g.len();
        tensor_typed::add_assign(t, &Tensor::<D>::from_slice(&g)?, n)?;
    }
    Ok(())
}

/// Sink-path intermediates of [`mha_single_token_forward_batched`].
pub struct BatchedSinkCache {
    pub q_in: Vec<f32>,   // [batch × d_input] in_proj input for Q
    pub q: Vec<f32>,      // [batch × d_input] projected Q
    pub k: Vec<f32>,      // [batch × d_input] projected K
    pub p: Vec<f32>,      // [batch × n_heads] real-token weight per head
    pub concat: Vec<f32>, // [batch × d_input] out_proj input (p_h · V_h)
}

/// Batched single-token MHA cache. For `n_tokens == 1` with no sink (every
/// flat CTM region) the attention softmax is over one element → weight 1.0,
/// so the output collapses to `out_proj(V(in_proj(kv)))` — the Q/K paths carry
/// EXACTLY zero gradient and heads/scale are irrelevant to the output.
/// Backward needs only V (for out_proj) and kv (for in_proj), batched.
/// With a sink, `sink` holds the extra Q/K/weight intermediates.
pub struct BatchedMhaCacheTyped<D: TensorDevice> {
    pub v_batched: Vec<f32>,  // [batch × d_input] — concat_heads = V
    pub kv_batched: Vec<f32>, // [batch × d_input] — in_proj backward input
    pub sink: Option<BatchedSinkCache>,
    /// `Some` iff the observation has more than one token
    /// ([`mha_multi_token_forward_batched`]); then the fields above are unused.
    pub multi: Option<MultiTokenMhaCache>,
    pub _marker: std::marker::PhantomData<D>,
}

/// Intermediates of [`mha_multi_token_forward_batched`].
pub struct MultiTokenMhaCache {
    pub n_tokens: usize,
    pub kv: Vec<f32>,     // [batch·n_tokens × d_input] in_proj input for K and V
    pub q_in: Vec<f32>,   // [batch × d_input] in_proj input for Q
    pub q: Vec<f32>,      // [batch × d_input]
    pub k: Vec<f32>,      // [batch·n_tokens × d_input]
    pub v: Vec<f32>,      // [batch·n_tokens × d_input]
    pub p: Vec<f32>,      // [batch × n_heads × n_tokens] softmax weights
    pub concat: Vec<f32>, // [batch × d_input] out_proj input
}

/// Batched multi-token MHA forward: one query per example (from the action
/// sync) attends over that example's `n_tokens` key/value tokens. Q, K and V
/// come from `in_proj` (GEMMs over `batch` and `batch·n_tokens` rows); the
/// per-head softmax is a host loop. No attention sink. `kv` is
/// `[batch·n_tokens × d_input]` (example-major), `q_in` `[batch × d_input]`.
#[allow(clippy::too_many_arguments)]
fn mha_multi_token_forward_batched<D: TensorDevice>(
    kv: &[f32],
    q_in: &[f32],
    batch: usize,
    n_tokens: usize,
    d_input: usize,
    n_heads: usize,
    in_proj: &tensor_typed::Linear<D>,
    out_proj: &tensor_typed::Linear<D>,
) -> Result<(Vec<f32>, BatchedMhaCacheTyped<D>), BackendError> {
    assert_eq!(kv.len(), batch * n_tokens * d_input, "mha_multi_token_forward_batched: kv shape");
    assert_eq!(q_in.len(), batch * d_input, "mha_multi_token_forward_batched: q shape");
    assert!(d_input % n_heads == 0, "d_input {d_input} not divisible by heads {n_heads}");
    let rows = batch * n_tokens;
    let d_head = d_input / n_heads;
    let scale = 1.0 / (d_head as f32).sqrt();
    let kv_t = Tensor::<D>::from_slice(kv)?;
    let mut proj = Tensor::<D>::zeros(rows * 3 * d_input)?;
    in_proj.forward_batched(&kv_t, &mut proj, rows)?;
    let proj_h: Vec<f32> = proj.to_vec()?;
    let q_t = Tensor::<D>::from_slice(q_in)?;
    let mut qproj = Tensor::<D>::zeros(batch * 3 * d_input)?;
    in_proj.forward_batched(&q_t, &mut qproj, batch)?;
    let qproj_h: Vec<f32> = qproj.to_vec()?;
    let mut q = vec![0.0f32; batch * d_input];
    let mut k = vec![0.0f32; rows * d_input];
    let mut v = vec![0.0f32; rows * d_input];
    for b in 0..batch { q[b * d_input..(b + 1) * d_input].copy_from_slice(&qproj_h[b * 3 * d_input..b * 3 * d_input + d_input]); }
    for r in 0..rows {
        k[r * d_input..(r + 1) * d_input].copy_from_slice(&proj_h[r * 3 * d_input + d_input..r * 3 * d_input + 2 * d_input]);
        v[r * d_input..(r + 1) * d_input].copy_from_slice(&proj_h[r * 3 * d_input + 2 * d_input..r * 3 * d_input + 3 * d_input]);
    }
    let mut p = vec![0.0f32; batch * n_heads * n_tokens];
    let mut concat = vec![0.0f32; batch * d_input];
    for b in 0..batch {
        for h in 0..n_heads {
            let qh = &q[b * d_input + h * d_head..b * d_input + (h + 1) * d_head];
            let ps = &mut p[(b * n_heads + h) * n_tokens..(b * n_heads + h + 1) * n_tokens];
            for t in 0..n_tokens {
                let o = (b * n_tokens + t) * d_input + h * d_head;
                ps[t] = qh.iter().zip(&k[o..o + d_head]).map(|(a, c)| a * c).sum::<f32>() * scale;
            }
            let mx = ps.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut z = 0.0f32;
            for x in ps.iter_mut() { *x = (*x - mx).exp(); z += *x; }
            for x in ps.iter_mut() { *x /= z; }
            let out = &mut concat[b * d_input + h * d_head..b * d_input + (h + 1) * d_head];
            for t in 0..n_tokens {
                let o = (b * n_tokens + t) * d_input + h * d_head;
                for j in 0..d_head { out[j] += ps[t] * v[o + j]; }
            }
        }
    }
    let c_t = Tensor::<D>::from_slice(&concat)?;
    let mut out = Tensor::<D>::zeros(batch * d_input)?;
    out_proj.forward_batched(&c_t, &mut out, batch)?;
    let attn = out.to_vec()?;
    let multi = MultiTokenMhaCache { n_tokens, kv: kv.to_vec(), q_in: q_in.to_vec(), q, k, v, p, concat };
    Ok((attn, BatchedMhaCacheTyped { v_batched: Vec::new(), kv_batched: Vec::new(), sink: None, multi: Some(multi), _marker: std::marker::PhantomData }))
}

/// Backward of [`mha_multi_token_forward_batched`]. Accumulates in_proj and
/// out_proj grads; returns `(d_kv [batch·n_tokens × d_input], d_q_in [batch × d_input])`.
#[allow(clippy::too_many_arguments)]
fn mha_multi_token_backward_batched<D: TensorDevice>(
    d_out: &[f32],
    c: &MultiTokenMhaCache,
    batch: usize,
    d_input: usize,
    n_heads: usize,
    in_proj: &tensor_typed::Linear<D>,
    out_proj: &tensor_typed::Linear<D>,
    d_in_w: &mut Tensor<D>, d_in_b: &mut Tensor<D>,
    d_out_w: &mut Tensor<D>, d_out_b: &mut Tensor<D>,
) -> Result<(Vec<f32>, Vec<f32>), BackendError> {
    let n_tokens = c.n_tokens;
    let rows = batch * n_tokens;
    let d_head = d_input / n_heads;
    let scale = 1.0 / (d_head as f32).sqrt();
    let d_out_t = Tensor::<D>::from_slice(d_out)?;
    let c_t = Tensor::<D>::from_slice(&c.concat)?;
    let mut d_concat = Tensor::<D>::zeros(batch * d_input)?;
    out_proj.backward_batched(&d_out_t, &c_t, d_out_w, d_out_b, &mut d_concat, batch)?;
    let dc: Vec<f32> = d_concat.to_vec()?;
    // Upstream grads into in_proj's [Q | K | V] outputs.
    let mut up_kv = vec![0.0f32; rows * 3 * d_input];
    let mut up_q = vec![0.0f32; batch * 3 * d_input];
    for b in 0..batch {
        for h in 0..n_heads {
            let dch = &dc[b * d_input + h * d_head..b * d_input + (h + 1) * d_head];
            let ps = &c.p[(b * n_heads + h) * n_tokens..(b * n_heads + h + 1) * n_tokens];
            let qh = &c.q[b * d_input + h * d_head..b * d_input + (h + 1) * d_head];
            // dp_t = dch · V_t;  ds_t = p_t (dp_t − Σ p dp)
            let dp: Vec<f32> = (0..n_tokens).map(|t| {
                let o = (b * n_tokens + t) * d_input + h * d_head;
                dch.iter().zip(&c.v[o..o + d_head]).map(|(a, x)| a * x).sum::<f32>()
            }).collect();
            let pdp: f32 = ps.iter().zip(&dp).map(|(a, x)| a * x).sum();
            for t in 0..n_tokens {
                let r = b * n_tokens + t;
                let o = r * d_input + h * d_head;
                let ds = ps[t] * (dp[t] - pdp) * scale;
                for j in 0..d_head {
                    up_kv[r * 3 * d_input + 2 * d_input + h * d_head + j] = ps[t] * dch[j]; // dV
                    up_kv[r * 3 * d_input + d_input + h * d_head + j] = ds * qh[j];         // dK
                    up_q[b * 3 * d_input + h * d_head + j] += ds * c.k[o + j];              // dQ
                }
            }
        }
    }
    let up_kv_t = Tensor::<D>::from_slice(&up_kv)?;
    let kv_t = Tensor::<D>::from_slice(&c.kv)?;
    let mut d_kv = Tensor::<D>::zeros(rows * d_input)?;
    in_proj.backward_batched(&up_kv_t, &kv_t, d_in_w, d_in_b, &mut d_kv, rows)?;
    let up_q_t = Tensor::<D>::from_slice(&up_q)?;
    let q_t = Tensor::<D>::from_slice(&c.q_in)?;
    let mut d_q = Tensor::<D>::zeros(batch * d_input)?;
    in_proj.backward_batched(&up_q_t, &q_t, d_in_w, d_in_b, &mut d_q, batch)?;
    Ok((d_kv.to_vec()?, d_q.to_vec()?))
}

pub struct BatchedTickCacheTyped<D: TensorDevice> {
    pub sync_action: Vec<f32>,
    pub mha: BatchedMhaCacheTyped<D>,
    pub attn_out: Vec<f32>,
    pub activated_pre_tick: Vec<f32>,
    pub activated_post: Vec<f32>,
    pub trace_pre_tick: Vec<f32>,
    pub synapse_input: Tensor<D>,
    pub synapse_cache: super::synapse::SynapseUNetCacheTyped<D>,
    pub trace_post_shift: Vec<f32>,
    pub nlm: NlmCacheTyped<D>,
    pub sync_out_for_pred: Vec<f32>,
    /// Per-example `rstd` of the state LayerNorm (`Some` iff `w.state_ln`).
    pub state_ln_rstd: Option<Vec<f32>>,
    pub alpha_out_post: Vec<f32>,
    pub beta_out_post: Vec<f32>,
    pub alpha_action_post: Vec<f32>,
    pub beta_action_post: Vec<f32>,
}

/// Batched top-level cache (M1).
pub struct BatchedCtmCacheTyped<D: TensorDevice> {
    pub obs: Tensor<D>,
    pub kv: Vec<f32>, // post-LN kv, [batch × d_input]
    pub kv_pre_ln: Tensor<D>,
    pub kv_ln_cache: Tensor<D>,
    pub ticks: Vec<BatchedTickCacheTyped<D>>,
    pub batch: usize,
    /// Observation tokens per example (1 = the single-token path).
    pub n_tokens: usize,
    pub d_input: usize,
    pub d_model: usize,
    pub memory_length: usize,
}

/// BATCHED forward WITH cache (M1 increment 1c) — same composition as
/// `ctm_forward_typed_batched` but uses the with-cache variants
/// (`synapse.forward_with_cache_batched`, `nlm_forward_with_cache_batched`,
/// MHA B-loop caches) and records the per-tick intermediates a batched
/// backward needs. Predictions are identical to the cache-free path (verified
/// in tests). No halt-mask here (uniform K-tick shape for the backward).
#[allow(dead_code, clippy::type_complexity)]
pub fn ctm_forward_typed_batched_with_cache<D: TensorDevice>(
    w: &CtmWeightsTyped<D>,
    activated: &mut Vec<f32>,
    trace: &mut Vec<f32>,
    obs: &[f32],
    batch: usize,
) -> Result<(Vec<Vec<f32>>, BatchedCtmCacheTyped<D>), BackendError> {
    ctm_forward_typed_batched_with_cache_tokens(w, activated, trace, obs, batch, 1)
}

/// [`ctm_forward_typed_batched_with_cache`] over `n_tokens` observation tokens
/// per example: `obs` is `[batch·n_tokens × raw_input_dim]`, example-major.
/// Each token goes through `kv_proj` + kv LayerNorm; every tick the action-sync
/// query attends over the example's tokens (softmax over tokens, gradient into
/// the query path). `n_tokens == 1` is the single-token path, bit-identical.
/// Multi-token does not support an attention sink.
pub fn ctm_forward_typed_batched_with_cache_tokens<D: TensorDevice>(
    w: &CtmWeightsTyped<D>,
    activated: &mut Vec<f32>,
    trace: &mut Vec<f32>,
    obs: &[f32],
    batch: usize,
    n_tokens: usize,
) -> Result<(Vec<Vec<f32>>, BatchedCtmCacheTyped<D>), BackendError> {
    let cfg = &w.config;
    let d = cfg.d_model;
    let d_in = cfg.d_input;
    let k = cfg.iterations;
    let m = cfg.memory_length;
    assert!(n_tokens >= 1, "n_tokens must be >= 1");
    assert!(n_tokens == 1 || w.attn_sink_key.is_none(), "multi-token batched attention has no sink support");
    let rows = batch * n_tokens;

    let obs_t = Tensor::<D>::from_slice(obs)?;
    let mut kv_pre = Tensor::<D>::zeros(rows * d_in)?;
    w.kv_proj.forward_batched(&obs_t, &mut kv_pre, rows)?;
    let mut kv_post = Tensor::<D>::zeros(rows * d_in)?;
    let mut kv_ln_cache = Tensor::<D>::zeros(2 * rows)?;
    tensor_typed::layer_norm_train(&kv_pre, &w.kv_ln_gamma, &w.kv_ln_beta,
        &mut kv_post, &mut kv_ln_cache, rows, d_in)?;
    let kv_host: Vec<f32> = kv_post.to_vec()?;

    let decay_out: Vec<f32> = w.decay_params_out.to_vec()?
        .iter().map(|&p| (-p.clamp(0.0, 15.0)).exp()).collect();
    let decay_action: Vec<f32> = w.decay_params_action.to_vec()?
        .iter().map(|&p| (-p.clamp(0.0, 15.0)).exp()).collect();

    let mut alpha_out = Vec::new();
    let mut beta_out = Vec::new();
    sync_init_batched(activated, &w.sync_out_left, &w.sync_out_right,
        &mut alpha_out, &mut beta_out, batch, d);
    let mut alpha_action = Vec::new();
    let mut beta_action = Vec::new();
    let mut action_init = false;

    let mut predictions: Vec<Vec<f32>> = Vec::with_capacity(k);
    let mut ticks: Vec<BatchedTickCacheTyped<D>> = Vec::with_capacity(k);

    for _tick in 0..k {
        let activated_pre_tick = activated.clone();
        let trace_pre_tick = trace.clone();

        let sync_action: Vec<f32> = if !action_init {
            sync_init_batched(activated, &w.sync_action_left, &w.sync_action_right,
                &mut alpha_action, &mut beta_action, batch, d);
            action_init = true;
            sync_read(w.config.sync_norm, &alpha_action, &beta_action)
        } else {
            sync_update_batched(activated, &w.sync_action_left, &w.sync_action_right,
                &mut alpha_action, &mut beta_action, &decay_action, batch, d, w.config.sync_norm)
        };
        let alpha_action_post = alpha_action.clone();
        let beta_action_post = beta_action.clone();

        let sa_t = Tensor::<D>::from_slice(&sync_action)?;
        let mut q_t = Tensor::<D>::zeros(batch * d_in)?;
        w.q_proj.forward_batched(&sa_t, &mut q_t, batch)?;
        let q_host: Vec<f32> = q_t.to_vec()?;

        // Batched single-token MHA (increment 3): GEMMs, no B-loop. Without
        // a sink q_host does not affect the output (softmax over 1 token =
        // 1.0); with a sink it gates the token against "attend to nothing".
        let (attn_all, mha) = if n_tokens == 1 {
            mha_single_token_forward_batched::<D>(
                &kv_host, &q_host, batch, d_in, cfg.heads, &w.mha_in_proj, &w.mha_out_proj,
                w.attn_sink_key.as_deref(),
            )?
        } else {
            mha_multi_token_forward_batched::<D>(
                &kv_host, &q_host, batch, n_tokens, d_in, cfg.heads, &w.mha_in_proj, &w.mha_out_proj)?
        };

        let mut pre_syn = vec![0.0f32; batch * (d_in + d)];
        for b in 0..batch {
            let o = b * (d_in + d);
            pre_syn[o..o + d_in].copy_from_slice(&attn_all[b * d_in..(b + 1) * d_in]);
            pre_syn[o + d_in..o + d_in + d].copy_from_slice(&activated[b * d..(b + 1) * d]);
        }
        let pre_syn_t = Tensor::<D>::from_slice(&pre_syn)?;
        let (pre_act_t, synapse_cache) = w.synapse.forward_with_cache_batched(&pre_syn_t, batch)?;
        let pre_act_host: Vec<f32> = pre_act_t.to_vec()?;

        for b in 0..batch {
            let (to, ao) = (b * d * m, b * d);
            for n in 0..d {
                let base = to + n * m;
                trace.copy_within(base + 1..base + m, base);
                trace[base + m - 1] = pre_act_host[ao + n];
            }
        }
        let trace_post_shift = trace.clone();

        let trace_t = Tensor::<D>::from_slice(trace)?;
        let (activated_new, nlm) = nlm_forward_with_cache_batched::<D>(
            &trace_t, &w.nlm_stage1, w.nlm_stage2.as_ref(), d, batch)?;
        *activated = activated_new;
        let state_ln_rstd = if w.state_ln { Some(state_ln_forward(activated, batch, d)) } else { None };
        let activated_post = activated.clone();

        let sync_out = sync_update_batched(activated, &w.sync_out_left, &w.sync_out_right,
            &mut alpha_out, &mut beta_out, &decay_out, batch, d, w.config.sync_norm);
        let so_t = Tensor::<D>::from_slice(&sync_out)?;
        let mut pred_t = Tensor::<D>::zeros(batch * cfg.out_dims)?;
        w.output_proj.forward_batched(&so_t, &mut pred_t, batch)?;
        predictions.push(pred_t.to_vec()?);

        ticks.push(BatchedTickCacheTyped {
            sync_action,
            mha,
            attn_out: attn_all,
            activated_pre_tick,
            activated_post,
            trace_pre_tick,
            synapse_input: pre_syn_t,
            synapse_cache,
            trace_post_shift,
            nlm,
            sync_out_for_pred: sync_out,
            state_ln_rstd,
            alpha_out_post: alpha_out.clone(),
            beta_out_post: beta_out.clone(),
            alpha_action_post,
            beta_action_post,
        });
    }

    let cache = BatchedCtmCacheTyped {
        obs: obs_t,
        kv: kv_host,
        kv_pre_ln: kv_pre,
        kv_ln_cache,
        ticks,
        batch,
        n_tokens,
        d_input: d_in,
        d_model: d,
        memory_length: m,
    };
    Ok((predictions, cache))
}

/// Batched forward tick loop — the wiring capstone. Threads `batch`
/// through the whole per-tick op chain: GEMM-batched synapse / q_proj /
/// output_proj / kv_proj, batched NLM + sync, B-loop attention (small).
/// `activated` is `[batch × d_model]`, `trace` `[batch × d_model × m]`,
/// `obs` `[batch × raw_input_dim]`. Returns per-tick predictions, each
/// `[batch × out_dims]`. Forward only (no cache) — validates the batched
/// composition against B scalar `ctm_forward_typed_with_cache` calls.
/// (Backward + adaptive-exit halt-mask are the remaining wiring step.)
pub fn ctm_forward_typed_batched<D: TensorDevice>(
    w: &CtmWeightsTyped<D>,
    activated: &mut Vec<f32>,
    trace: &mut Vec<f32>,
    obs: &[f32],
    batch: usize,
) -> Result<(Vec<Vec<f32>>, Vec<usize>), BackendError> {
    let cfg = &w.config;
    let d = cfg.d_model;
    let d_in = cfg.d_input;
    let k = cfg.iterations;
    let m = cfg.memory_length;
    let raw = obs.len() / batch;
    let n_tokens = 1;

    // KV projection + LN (batched).
    let obs_t = Tensor::<D>::from_slice(obs)?;
    let mut kv_pre = Tensor::<D>::zeros(batch * d_in)?;
    w.kv_proj.forward_batched(&obs_t, &mut kv_pre, batch)?;
    let mut kv_post = Tensor::<D>::zeros(batch * d_in)?;
    let mut kv_ln_cache = Tensor::<D>::zeros(2 * batch)?;
    tensor_typed::layer_norm_train(&kv_pre, &w.kv_ln_gamma, &w.kv_ln_beta,
        &mut kv_post, &mut kv_ln_cache, batch, d_in)?;
    let kv_host: Vec<f32> = kv_post.to_vec()?;
    let _ = raw;

    let decay_out: Vec<f32> = w.decay_params_out.to_vec()?
        .iter().map(|&p| (-p.clamp(0.0, 15.0)).exp()).collect();
    let decay_action: Vec<f32> = w.decay_params_action.to_vec()?
        .iter().map(|&p| (-p.clamp(0.0, 15.0)).exp()).collect();

    let mut alpha_out = Vec::new();
    let mut beta_out = Vec::new();
    sync_init_batched(activated, &w.sync_out_left, &w.sync_out_right,
        &mut alpha_out, &mut beta_out, batch, d);
    let mut alpha_action = Vec::new();
    let mut beta_action = Vec::new();
    let mut action_init = false;

    let mut predictions: Vec<Vec<f32>> = Vec::with_capacity(k);
    for _tick in 0..k {
        // sync_action (batched).
        let sync_action: Vec<f32> = if !action_init {
            sync_init_batched(activated, &w.sync_action_left, &w.sync_action_right,
                &mut alpha_action, &mut beta_action, batch, d);
            action_init = true;
            sync_read(w.config.sync_norm, &alpha_action, &beta_action)
        } else {
            sync_update_batched(activated, &w.sync_action_left, &w.sync_action_right,
                &mut alpha_action, &mut beta_action, &decay_action, batch, d, w.config.sync_norm)
        };

        // q_proj (batched).
        let sa_t = Tensor::<D>::from_slice(&sync_action)?;
        let mut q_t = Tensor::<D>::zeros(batch * d_in)?;
        w.q_proj.forward_batched(&sa_t, &mut q_t, batch)?;
        let q_host: Vec<f32> = q_t.to_vec()?;

        // MHA (B-loop — small).
        let mut attn_all = vec![0.0f32; batch * d_in];
        for b in 0..batch {
            let (ao, _c) = multihead_attention_with_cache_typed::<D>(
                &q_host[b * d_in..(b + 1) * d_in],
                &kv_host[b * d_in..(b + 1) * d_in],
                n_tokens, d_in, cfg.heads, &w.mha_in_proj, &w.mha_out_proj, w.attn_sink_key.as_deref(),
            )?;
            attn_all[b * d_in..(b + 1) * d_in].copy_from_slice(&ao);
        }

        // synapse input = concat(attn_out, activated) per example.
        let mut pre_syn = vec![0.0f32; batch * (d_in + d)];
        for b in 0..batch {
            let o = b * (d_in + d);
            pre_syn[o..o + d_in].copy_from_slice(&attn_all[b * d_in..(b + 1) * d_in]);
            pre_syn[o + d_in..o + d_in + d].copy_from_slice(&activated[b * d..(b + 1) * d]);
        }
        let pre_syn_t = Tensor::<D>::from_slice(&pre_syn)?;
        let pre_act_t = w.synapse.forward_batched(&pre_syn_t, batch)?;
        let pre_act_host: Vec<f32> = pre_act_t.to_vec()?;

        // Trace shift (per example).
        for b in 0..batch {
            let to = b * d * m;
            let ao = b * d;
            for n in 0..d {
                let base = to + n * m;
                trace.copy_within(base + 1..base + m, base);
                trace[base + m - 1] = pre_act_host[ao + n];
            }
        }

        // NLM (batched).
        let trace_t = Tensor::<D>::from_slice(trace)?;
        *activated = nlm_forward_batched::<D>(&trace_t, &w.nlm_stage1, w.nlm_stage2.as_ref(), d, batch)?;
        if w.state_ln { state_ln_forward(activated, batch, d); }

        // sync_out (batched) → output_proj (batched).
        let sync_out = sync_update_batched(activated, &w.sync_out_left, &w.sync_out_right,
            &mut alpha_out, &mut beta_out, &decay_out, batch, d, w.config.sync_norm);
        let so_t = Tensor::<D>::from_slice(&sync_out)?;
        let mut pred_t = Tensor::<D>::zeros(batch * cfg.out_dims)?;
        w.output_proj.forward_batched(&so_t, &mut pred_t, batch)?;
        predictions.push(pred_t.to_vec()?);
    }

    // ── Adaptive-exit halt mask (run max-T, mask the output per example). ──
    // All B examples ran all k ticks (uniform shape — GPU-friendly). Now,
    // per example, find the first tick whose exit condition fires and FREEZE
    // its output there: later ticks' predictions are overwritten with the
    // halt-tick prediction (equivalent to freezing that example's state,
    // since a frozen state re-emits the same output_proj result).
    let od = cfg.out_dims;
    let mut ticks_used = vec![k; batch];
    for b in 0..batch {
        for tick in 0..k {
            let pred_b = &predictions[tick][b * od..(b + 1) * od];
            let halt = match &cfg.exit_strategy {
                crate::config::ExitStrategy::Certainty { threshold } => {
                    compute_certainty(pred_b)[1] > *threshold
                }
                // None and AdaptiveGate (needs the per-tick gate forward —
                // a follow-up) run all ticks here.
                _ => false,
            };
            if halt {
                ticks_used[b] = tick + 1;
                let frozen: Vec<f32> = pred_b.to_vec();
                for later in (tick + 1)..k {
                    predictions[later][b * od..(b + 1) * od].copy_from_slice(&frozen);
                }
                break;
            }
        }
    }
    Ok((predictions, ticks_used))
}

/// CTM backward orchestration. Given upstream `d_predictions[t]` for
/// each tick (typically from a loss function), walk reverse-tick and
/// accumulate gradients into `grads`. Returns `d_obs` (gradient flowing
/// into the raw observation) for upstream connection-synapse backward.
///
/// **Output convention:** all weight grads ACCUMULATE; `d_obs` OVERWRITTEN.
pub fn ctm_backward_typed<D: TensorDevice>(
    w: &CtmWeightsTyped<D>,
    cache: &CtmCacheTyped<D>,
    d_predictions: &[Vec<f32>],
    grads: &mut crate::weights::CtmGradientsTyped<D>,
    unet_grads: &mut crate::synapse::UNetGradsTyped<D>,
    d_obs: &mut Tensor<D>,
) -> Result<(), BackendError> {
    ctm_backward_typed_mem(w, cache, d_predictions, grads, unet_grads, d_obs, None)
}

/// As `ctm_backward_typed`, plus the optional gated-delta memory's backward.
/// When `Some`, at each reverse tick the cotangent on the folded `activated_post`
/// is routed into the memory read (`d_o`); the memory's input-gradient is added
/// back into `d_activated` before the NLM backward, and its `dS` cotangent is
/// threaded across ticks by `mem_carry`. Memory param grads accumulate into the
/// memory's own `g_*` (caller zeros between minibatches). Requires `cache` to
/// have come from `ctm_forward_typed_with_cache_mem` with the same memory.
#[allow(clippy::too_many_arguments)]
pub fn ctm_backward_typed_mem<D: TensorDevice>(
    w: &CtmWeightsTyped<D>,
    cache: &CtmCacheTyped<D>,
    d_predictions: &[Vec<f32>],
    grads: &mut crate::weights::CtmGradientsTyped<D>,
    unet_grads: &mut crate::synapse::UNetGradsTyped<D>,
    d_obs: &mut Tensor<D>,
    mut mem: Option<&mut GatedDeltaMemory<D>>,
) -> Result<(), BackendError> {
    refuse_state_ln(w, "ctm_backward_typed_mem");
    let cfg = &w.config;
    let d = cfg.d_model;
    let d_in = cfg.d_input;
    let m = cfg.memory_length;

    // Carries across ticks (reverse-tick walk):
    //   d_kv          — every tick reads the same kv from MHA, so its gradient sums.
    //   d_activated_carry — synapse U-Net backward at tick T emits
    //     d_synapse_input[d_in..] = d activated_pre_tick[T] = d activated_post_tick[T-1].
    //     We thread this back into the next iteration's d_activated (the earlier tick).
    let mut d_kv = Tensor::<D>::zeros(d_in)?;
    let mut d_activated_carry: Vec<f32> = vec![0.0f32; d];
    // Cross-tick trace gradient: trace is persistent state, so the
    // shift-adjoint's `d_trace_old` (gradient w.r.t. the pre-shift trace =
    // the previous tick's post-shift trace) must be threaded into the next
    // (earlier) reverse iteration. Dropping it severs NLM(tick T) → older
    // trace slots → pre_act(tick T-1).
    let mut d_trace_carry: Vec<f32> = vec![0.0f32; d * m];
    // Bug-3: sync accumulator recurrence trail (A_t = dL/d alpha_t) for the
    // out- and action-sync readouts. r[i] = exp(-decay[i]). Zero-init = A_{T+1}.
    let r_out: Vec<f32> = w.decay_params_out.to_vec()?
        .iter().map(|&p| (-p.clamp(0.0, 15.0)).exp()).collect();
    let r_action: Vec<f32> = w.decay_params_action.to_vec()?
        .iter().map(|&p| (-p.clamp(0.0, 15.0)).exp()).collect();
    let mut d_alpha_out_carry: Vec<f32> = vec![0.0f32; cfg.n_synch_out];
    let mut d_alpha_action_carry: Vec<f32> = vec![0.0f32; cfg.n_synch_action];
    // Test-time memory dS cotangent, threaded across the reverse-tick walk.
    let mut mem_carry: Vec<f32> = vec![0.0f32; d * d];

    // Walk ticks in reverse.
    let n_ticks = d_predictions.len().min(cache.ticks.len());
    for tick_idx in (0..n_ticks).rev() {
        let tick_cache = &cache.ticks[tick_idx];
        let d_pred_h = &d_predictions[tick_idx];
        let d_pred_t = Tensor::<D>::from_slice(d_pred_h)?;

        // Step 1: output_proj backward → d_sync_out.
        let so_t = Tensor::<D>::from_slice(&tick_cache.sync_out_for_pred)?;
        let mut d_sync_out = Tensor::<D>::zeros(cfg.n_synch_out)?;
        grads.backward_output_proj(w, &d_pred_t, &so_t, &mut d_sync_out)?;
        let d_sync_out_h: Vec<f32> = d_sync_out.to_vec()?;

        // Step 2: sync_update reverse → d_activated (host). Then add
        // the cross-tick carry from the synapse input of tick T+1
        // (which feeds this tick's post-tick activated state).
        let mut d_activated = vec![0.0f32; d];
        sync_update_reverse_host(
            &d_sync_out_h,
            &tick_cache.activated_post,      // sync_out readout is from POST-tick activated
            &tick_cache.alpha_out_post,
            &tick_cache.beta_out_post,
            &r_out,
            &w.sync_out_left, &w.sync_out_right,
            &mut d_activated,
            &mut d_alpha_out_carry, w.config.sync_norm,
        );
        for i in 0..d { d_activated[i] += d_activated_carry[i]; }

        // Test-time memory backward: d_activated is the cotangent on the folded
        // activated_post. Route it into the memory read (d_o), then add the
        // memory's input-gradient back so it flows into this tick's NLM backward.
        // step_backward also threads the dS cotangent via mem_carry (reverse BPTT
        // over the fast weight) and accumulates the memory's own param grads.
        if let Some(m) = mem.as_deref_mut() {
            let d_o = d_activated.clone();
            let d_x = m.step_backward(&cache.mem_steps[tick_idx], &d_o, &mut mem_carry)?;
            for i in 0..d { d_activated[i] += d_x[i]; }
        }

        // Step 3: NLM backward → d_trace.
        let d_activated_t = Tensor::<D>::from_slice(&d_activated)?;
        let mut d_trace = Tensor::<D>::zeros(d * m)?;
        let (s2_w, s2_b) = match (
            grads.nlm_s2_w.as_mut(),
            grads.nlm_s2_b.as_mut(),
        ) {
            (Some(w), Some(b)) => (Some(w), Some(b)),
            _ => (None, None),
        };
        nlm_backward_typed_helper::<D>(
            &d_activated_t, &tick_cache.nlm,
            &w.nlm_stage1, w.nlm_stage2.as_ref(),
            &mut grads.nlm_s1_w, &mut grads.nlm_s1_b,
            s2_w, s2_b,
            &mut d_trace,
        )?;

        // Step 4: trace shift adjoint → d_pre_act + d_trace_old.
        // Fold in the cross-tick trace carry, then refill it from this
        // tick's d_trace_old for the next (earlier) iteration.
        let mut d_trace_h: Vec<f32> = d_trace.to_vec()?;
        for i in 0..d * m { d_trace_h[i] += d_trace_carry[i]; }
        let mut d_pre_act = vec![0.0f32; d];
        let mut d_trace_old = vec![0.0f32; d * m];
        trace_shift_adjoint_host(&d_trace_h, &mut d_pre_act, &mut d_trace_old, d, m);
        d_trace_carry.copy_from_slice(&d_trace_old);

        // Step 5: synapse U-Net backward → d_synapse_input (= d concat(attn, activated)).
        let d_pre_act_t = Tensor::<D>::from_slice(&d_pre_act)?;
        let mut d_synapse_input = Tensor::<D>::zeros(d_in + d)?;
        w.synapse.backward(
            &d_pre_act_t, &tick_cache.synapse_cache, unet_grads, &mut d_synapse_input,
        )?;
        let d_synapse_input_h: Vec<f32> = d_synapse_input.to_vec()?;
        let d_attn_out = &d_synapse_input_h[..d_in];
        // The activated half of d_synapse_input carries gradient that
        // contributes to the *previous tick's* activated. Save it as
        // the carry for the next iteration of this reverse-tick loop.
        d_activated_carry.clear();
        d_activated_carry.extend_from_slice(&d_synapse_input_h[d_in..]);

        // Step 6: MHA backward → d_q_in + d_kv_tokens.
        let d_attn_out_t = Tensor::<D>::from_slice(d_attn_out)?;
        let mut sink_g = w.attn_sink_key.as_ref().map(|k| vec![0.0f32; k.len()]);
        let (d_q_in, d_kv_tokens) = multihead_attention_backward_typed::<D>(
            &d_attn_out_t, &tick_cache.mha, 1, d_in, cfg.heads,
            &w.mha_in_proj, &w.mha_out_proj,
            &mut grads.mha_in_w, &mut grads.mha_in_b,
            &mut grads.mha_out_w, &mut grads.mha_out_b, match (w.attn_sink_key.as_deref(), sink_g.as_deref_mut()) { (Some(k), Some(g)) => Some((k, g)), _ => None },
        )?;
        accumulate_sink_grad::<D>(grads, sink_g)?;

        // Accumulate d_kv across ticks (each tick reads same kv).
        let d_kv_t0 = Tensor::<D>::from_slice(&d_kv_tokens[0])?;
        tensor_typed::add_assign(&mut d_kv, &d_kv_t0, d_in)?;

        // Step 7: q_proj backward → d_sync_action. sync_action[T] is a
        // function of activated_pre_tick[T] = activated_post_tick[T-1],
        // so d_sync_action's gradient feeds the cross-tick carry.
        let d_q_t = Tensor::<D>::from_slice(&d_q_in)?;
        let mut d_sync_action = Tensor::<D>::zeros(cfg.n_synch_action)?;
        grads.backward_q_proj(w, &d_q_t, &Tensor::<D>::from_slice(&tick_cache.sync_action)?,
            &mut d_sync_action)?;
        let d_sync_action_h: Vec<f32> = d_sync_action.to_vec()?;
        sync_update_reverse_host(
            &d_sync_action_h,
            &tick_cache.activated_pre_tick,
            &tick_cache.alpha_action_post,
            &tick_cache.beta_action_post,
            &r_action,
            &w.sync_action_left, &w.sync_action_right,
            &mut d_activated_carry,
            &mut d_alpha_action_carry, w.config.sync_norm,
        );

        let _ = tick_idx;
    }

    // After tick loop: kv_ln backward → d_kv_pre_ln, then kv_proj backward → d_obs.
    let mut d_kv_pre_ln = Tensor::<D>::zeros(d_in)?;
    grads.backward_kv_ln(
        w, &d_kv, &cache.kv_pre_ln, &cache.kv_ln_cache,
        &mut d_kv_pre_ln, d_in,
    )?;
    grads.backward_kv_proj(w, &d_kv_pre_ln, &cache.obs, d_obs)?;

    Ok(())
}

/// BATCHED CTM backward (M1 increment 2) — reverse-tick BPTT over
/// [`BatchedCtmCacheTyped`], mirroring [`ctm_backward_typed`] with batched
/// primitives (synapse/NLM/Linear `backward_batched`; MHA + trace-shift as
/// B-loops). All weight grads ACCUMULATE (batch-summed); `d_obs` `[batch ×
/// raw]` overwritten. Bit-for-bit equal to B per-sample `ctm_backward_typed`
/// calls with grads summed — the parity rail for GPU training.
#[allow(clippy::too_many_arguments)]
pub fn ctm_backward_typed_batched<D: TensorDevice>(
    w: &CtmWeightsTyped<D>,
    cache: &BatchedCtmCacheTyped<D>,
    d_predictions: &[Vec<f32>],
    grads: &mut crate::weights::CtmGradientsTyped<D>,
    unet_grads: &mut crate::synapse::UNetGradsTyped<D>,
    d_obs: &mut Tensor<D>,
) -> Result<(), BackendError> {
    let cfg = &w.config;
    let (d, d_in, m) = (cfg.d_model, cfg.d_input, cfg.memory_length);
    let batch = cache.batch;
    let rows = batch * cache.n_tokens;

    let mut d_kv = Tensor::<D>::zeros(rows * d_in)?;
    let mut d_activated_carry = vec![0.0f32; batch * d];
    let mut d_trace_carry = vec![0.0f32; batch * d * m];
    let r_out: Vec<f32> = w.decay_params_out.to_vec()?.iter().map(|&p| (-p.clamp(0.0, 15.0)).exp()).collect();
    let r_action: Vec<f32> = w.decay_params_action.to_vec()?.iter().map(|&p| (-p.clamp(0.0, 15.0)).exp()).collect();
    let mut d_alpha_out_carry = vec![0.0f32; batch * cfg.n_synch_out];
    let mut d_alpha_action_carry = vec![0.0f32; batch * cfg.n_synch_action];

    let n_ticks = d_predictions.len().min(cache.ticks.len());
    for tick_idx in (0..n_ticks).rev() {
        let tc = &cache.ticks[tick_idx];
        let d_pred_t = Tensor::<D>::from_slice(&d_predictions[tick_idx])?;

        // 1. output_proj backward → d_sync_out.
        let so_t = Tensor::<D>::from_slice(&tc.sync_out_for_pred)?;
        let mut d_sync_out = Tensor::<D>::zeros(batch * cfg.n_synch_out)?;
        grads.backward_output_proj_batched(w, &d_pred_t, &so_t, &mut d_sync_out, batch)?;
        let d_sync_out_h: Vec<f32> = d_sync_out.to_vec()?;

        // 2. sync reverse → d_activated + cross-tick carry.
        let mut d_activated = vec![0.0f32; batch * d];
        sync_update_reverse_host_batched(
            &d_sync_out_h, &tc.activated_post, &tc.alpha_out_post, &tc.beta_out_post,
            &r_out, &w.sync_out_left, &w.sync_out_right,
            &mut d_activated, &mut d_alpha_out_carry, batch, d, w.config.sync_norm);
        for i in 0..batch * d { d_activated[i] += d_activated_carry[i]; }
        // State LayerNorm adjoint: every reader above saw the normed state.
        if let Some(rstd) = &tc.state_ln_rstd {
            d_activated = state_ln_backward(&d_activated, &tc.activated_post, rstd, d);
        }

        // 3. NLM backward → d_trace.
        let d_activated_t = Tensor::<D>::from_slice(&d_activated)?;
        let mut d_trace = Tensor::<D>::zeros(batch * d * m)?;
        let (s2w, s2b) = match (grads.nlm_s2_w.as_mut(), grads.nlm_s2_b.as_mut()) {
            (Some(a), Some(b)) => (Some(a), Some(b)),
            _ => (None, None),
        };
        nlm_backward_batched::<D>(&d_activated_t, &tc.nlm, &w.nlm_stage1, w.nlm_stage2.as_ref(),
            &mut grads.nlm_s1_w, &mut grads.nlm_s1_b, s2w, s2b, &mut d_trace, batch)?;

        // 4. trace-shift adjoint (B-loop) → d_pre_act + d_trace_old carry.
        let mut d_trace_h: Vec<f32> = d_trace.to_vec()?;
        for i in 0..batch * d * m { d_trace_h[i] += d_trace_carry[i]; }
        let mut d_pre_act = vec![0.0f32; batch * d];
        for b in 0..batch {
            let mut dpa = vec![0.0f32; d];
            let mut dto = vec![0.0f32; d * m];
            trace_shift_adjoint_host(&d_trace_h[b * d * m..(b + 1) * d * m], &mut dpa, &mut dto, d, m);
            d_pre_act[b * d..(b + 1) * d].copy_from_slice(&dpa);
            d_trace_carry[b * d * m..(b + 1) * d * m].copy_from_slice(&dto);
        }

        // 5. synapse backward → d_synapse_input; split [d_in | d].
        let d_pre_act_t = Tensor::<D>::from_slice(&d_pre_act)?;
        let mut d_synapse_input = Tensor::<D>::zeros(batch * (d_in + d))?;
        w.synapse.backward_batched(&d_pre_act_t, &tc.synapse_cache, unet_grads, &mut d_synapse_input, batch)?;
        let d_syn_h: Vec<f32> = d_synapse_input.to_vec()?;
        let mut d_attn = vec![0.0f32; batch * d_in];
        for b in 0..batch {
            let o = b * (d_in + d);
            d_attn[b * d_in..(b + 1) * d_in].copy_from_slice(&d_syn_h[o..o + d_in]);
            d_activated_carry[b * d..(b + 1) * d].copy_from_slice(&d_syn_h[o + d_in..o + d_in + d]);
        }

        // 6. Batched MHA backward → accumulate d_kv (+ d_q: with a sink, or
        // over several tokens).
        let mut d_kv_h = d_kv.to_vec()?;
        let (d_kv_batched, d_q_sink) = match &tc.mha.multi {
            Some(mc) => {
                let (dk, dq) = mha_multi_token_backward_batched::<D>(
                    &d_attn, mc, batch, d_in, cfg.heads, &w.mha_in_proj, &w.mha_out_proj,
                    &mut grads.mha_in_w, &mut grads.mha_in_b, &mut grads.mha_out_w, &mut grads.mha_out_b)?;
                (dk, Some(dq))
            }
            None => {
                let mut sink_g = w.attn_sink_key.as_ref().map(|k| vec![0.0f32; k.len()]);
                let r = mha_single_token_backward_batched::<D>(
                    &d_attn, &tc.mha, batch, d_in, cfg.heads, &w.mha_in_proj, &w.mha_out_proj,
                    &mut grads.mha_in_w, &mut grads.mha_in_b, &mut grads.mha_out_w, &mut grads.mha_out_b,
                    match (w.attn_sink_key.as_deref(), sink_g.as_deref_mut()) {
                        (Some(k), Some(g)) => Some((k, g)), _ => None })?;
                accumulate_sink_grad::<D>(grads, sink_g)?;
                r
            }
        };
        for i in 0..rows * d_in { d_kv_h[i] += d_kv_batched[i]; }
        d_kv = Tensor::<D>::from_slice(&d_kv_h)?;

        // 7. q_proj backward → d_sync_action; sync reverse (action) → carry.
        // Zero for a single token without a sink (softmax ≡ 1); real otherwise.
        let d_q_in_all = d_q_sink.unwrap_or_else(|| vec![0.0f32; batch * d_in]);
        let d_q_t = Tensor::<D>::from_slice(&d_q_in_all)?;
        let sa_t = Tensor::<D>::from_slice(&tc.sync_action)?;
        let mut d_sync_action = Tensor::<D>::zeros(batch * cfg.n_synch_action)?;
        grads.backward_q_proj_batched(w, &d_q_t, &sa_t, &mut d_sync_action, batch)?;
        let d_sync_action_h: Vec<f32> = d_sync_action.to_vec()?;
        sync_update_reverse_host_batched(
            &d_sync_action_h, &tc.activated_pre_tick, &tc.alpha_action_post, &tc.beta_action_post,
            &r_action, &w.sync_action_left, &w.sync_action_right,
            &mut d_activated_carry, &mut d_alpha_action_carry, batch, d, w.config.sync_norm);
    }

    // kv_ln backward → d_kv_pre_ln, then kv_proj backward → d_obs (all tokens).
    let mut d_kv_pre_ln = Tensor::<D>::zeros(rows * d_in)?;
    grads.backward_kv_ln_batched(w, &d_kv, &cache.kv_pre_ln, &cache.kv_ln_cache, &mut d_kv_pre_ln, d_in, rows)?;
    grads.backward_kv_proj_batched(w, &d_kv_pre_ln, &cache.obs, d_obs, rows)?;
    Ok(())
}

/// Exact reverse of the action-sync recurrence for one tick of ONE example
/// (host). Forward: `alpha = r·alpha_prev + pw(act_prev)`, `beta = r·beta_prev
/// + 1` (or `alpha = pw, beta = 1` on the initialising tick, `prev = None`),
/// `sync = alpha / norm(beta)` ([`SyncNorm`]). Scatters dalpha into `d_act` (gradient on
/// `act_prev`), updates the alpha/beta carries for the earlier tick, and
/// accumulates `dL/dr` into `d_r`.
#[allow(clippy::too_many_arguments)]
fn action_sync_reverse_host(
    d_sync: &[f32], act_prev: &[f32], alpha: &[f32], beta: &[f32],
    prev: Option<(&[f32], &[f32])>, r: &[f32],
    left: &[usize], right: &[usize],
    d_act: &mut [f32], d_alpha_carry: &mut [f32], d_beta_carry: &mut [f32],
    d_r: &mut [f32], norm: SyncNorm,
) {
    for i in 0..left.len() {
        let a = d_sync[i] * norm.d_alpha(beta[i]) + r[i] * d_alpha_carry[i];
        d_act[left[i]] += a * act_prev[right[i]];
        d_act[right[i]] += a * act_prev[left[i]];
        match prev {
            None => { d_alpha_carry[i] = 0.0; d_beta_carry[i] = 0.0; }
            Some((ap, bp)) => {
                let db = d_sync[i] * norm.d_beta(alpha[i], beta[i]) + r[i] * d_beta_carry[i];
                d_r[i] += a * ap[i] + db * bp[i];
                d_alpha_carry[i] = a;
                d_beta_carry[i] = db;
            }
        }
    }
}

/// `decay = exp(-clamp(p, 0, 15))` → `dp = -decay · dr` inside the interval.
fn decay_param_grad(params: &[f32], r: &[f32], d_r: &[f32]) -> Vec<f32> {
    params.iter().enumerate()
        .map(|(i, &p)| if p > 0.0 && p < 15.0 { -r[i] * d_r[i] } else { 0.0 })
        .collect()
}

/// BATCHED variant of [`ctm_backward_from_d_activated`]: seeds the region
/// backward from `d_activated_post_last_tick` (`[batch × d_model]`) and
/// credits the incoming-state gradient to `d_start_activated` /
/// `d_start_trace` (summed over the batch). Use
/// [`ctm_backward_from_d_activated_batched_bptt`] when the incoming state is
/// not the start state.
#[allow(clippy::too_many_arguments)]
pub fn ctm_backward_from_d_activated_batched<D: TensorDevice>(
    w: &CtmWeightsTyped<D>,
    cache: &BatchedCtmCacheTyped<D>,
    d_activated_post_last_tick: &[f32],
    grads: &mut crate::weights::CtmGradientsTyped<D>,
    unet_grads: &mut crate::synapse::UNetGradsTyped<D>,
    d_obs: &mut Tensor<D>,
) -> Result<(), BackendError> {
    let (d_act_in, d_trace_in) = ctm_backward_from_d_activated_batched_bptt(
        w, cache, d_activated_post_last_tick, None, grads, unet_grads, d_obs)?;
    credit_start_state::<D>(grads, &d_act_in, &d_trace_in, cache.batch)
}

/// Sum `[batch × n]` incoming-state gradients over the batch into
/// `d_start_activated` / `d_start_trace`.
fn credit_start_state<D: TensorDevice>(
    grads: &mut crate::weights::CtmGradientsTyped<D>,
    d_act_in: &[f32], d_trace_in: &[f32], batch: usize,
) -> Result<(), BackendError> {
    let fold = |v: &[f32]| -> Vec<f32> {
        let n = v.len() / batch.max(1);
        let mut out = vec![0.0f32; n];
        for b in 0..batch { for i in 0..n { out[i] += v[b * n + i]; } }
        out
    };
    let da = fold(d_act_in);
    let dt = fold(d_trace_in);
    tensor_typed::add_assign(&mut grads.d_start_activated, &Tensor::<D>::from_slice(&da)?, da.len())?;
    tensor_typed::add_assign(&mut grads.d_start_trace, &Tensor::<D>::from_slice(&dt)?, dt.len())?;
    Ok(())
}

/// Full BATCHED region BPTT for one call. Gradients w.r.t. the state at the
/// END of the call come in (`d_activated_post_last_tick`, optional
/// `d_trace_out`, both `[batch × …]`); gradients w.r.t. the state at the
/// START come out as `(d_activated_in, d_trace_in)` and are NOT credited
/// anywhere. Inner ticks carry `activated`, `trace` and the action-sync
/// alpha/beta (exact, including `d_decay_action`). Weight grads ACCUMULATE;
/// `d_obs` is OVERWRITTEN.
#[allow(clippy::too_many_arguments)]
pub fn ctm_backward_from_d_activated_batched_bptt<D: TensorDevice>(
    w: &CtmWeightsTyped<D>,
    cache: &BatchedCtmCacheTyped<D>,
    d_activated_post_last_tick: &[f32],
    d_trace_out: Option<&[f32]>,
    grads: &mut crate::weights::CtmGradientsTyped<D>,
    unet_grads: &mut crate::synapse::UNetGradsTyped<D>,
    d_obs: &mut Tensor<D>,
) -> Result<(Vec<f32>, Vec<f32>), BackendError> {
    refuse_state_ln(w, "ctm_backward_from_d_activated_batched_bptt");
    let cfg = &w.config;
    let (d, d_in, m) = (cfg.d_model, cfg.d_input, cfg.memory_length);
    assert_eq!(cache.n_tokens, 1, "ctm_backward_from_d_activated_batched_bptt: single-token caches only");
    let batch = cache.batch;
    let n_a = cfg.n_synch_action;

    let mut d_kv = Tensor::<D>::zeros(batch * d_in)?;
    let n_ticks = cache.ticks.len();
    let last_tick = n_ticks.saturating_sub(1);
    let mut d_activated_carry = vec![0.0f32; batch * d];
    let mut d_trace_carry = match d_trace_out {
        Some(t) => t.to_vec(),
        None => vec![0.0f32; batch * d * m],
    };
    let decay_action_h = w.decay_params_action.to_vec()?;
    let r_action: Vec<f32> = decay_action_h.iter().map(|&p| (-p.clamp(0.0, 15.0)).exp()).collect();
    let mut d_alpha_action_carry = vec![0.0f32; batch * n_a];
    let mut d_beta_action_carry = vec![0.0f32; batch * n_a];
    let mut d_r_action = vec![0.0f32; n_a];

    for tick_idx in (0..n_ticks).rev() {
        let tc = &cache.ticks[tick_idx];
        let mut d_activated = if tick_idx == last_tick {
            d_activated_post_last_tick.to_vec()
        } else {
            vec![0.0f32; batch * d]
        };
        for i in 0..batch * d { d_activated[i] += d_activated_carry[i]; }

        // NLM backward → d_trace.
        let d_activated_t = Tensor::<D>::from_slice(&d_activated)?;
        let mut d_trace = Tensor::<D>::zeros(batch * d * m)?;
        let (s2w, s2b) = match (grads.nlm_s2_w.as_mut(), grads.nlm_s2_b.as_mut()) {
            (Some(a), Some(b)) => (Some(a), Some(b)),
            _ => (None, None),
        };
        nlm_backward_batched::<D>(&d_activated_t, &tc.nlm, &w.nlm_stage1, w.nlm_stage2.as_ref(),
            &mut grads.nlm_s1_w, &mut grads.nlm_s1_b, s2w, s2b, &mut d_trace, batch)?;

        // Trace-shift adjoint with the cross-tick trace carry.
        let mut d_trace_h: Vec<f32> = d_trace.to_vec()?;
        for i in 0..batch * d * m { d_trace_h[i] += d_trace_carry[i]; }
        let mut d_pre_act = vec![0.0f32; batch * d];
        for b in 0..batch {
            let mut dpa = vec![0.0f32; d];
            let mut dto = vec![0.0f32; d * m];
            trace_shift_adjoint_host(&d_trace_h[b * d * m..(b + 1) * d * m], &mut dpa, &mut dto, d, m);
            d_pre_act[b * d..(b + 1) * d].copy_from_slice(&dpa);
            d_trace_carry[b * d * m..(b + 1) * d * m].copy_from_slice(&dto);
        }

        // Synapse backward → split [d_in | d].
        let d_pre_act_t = Tensor::<D>::from_slice(&d_pre_act)?;
        let mut d_synapse_input = Tensor::<D>::zeros(batch * (d_in + d))?;
        w.synapse.backward_batched(&d_pre_act_t, &tc.synapse_cache, unet_grads, &mut d_synapse_input, batch)?;
        let d_syn_h: Vec<f32> = d_synapse_input.to_vec()?;
        let mut d_attn = vec![0.0f32; batch * d_in];
        for b in 0..batch {
            let o = b * (d_in + d);
            d_attn[b * d_in..(b + 1) * d_in].copy_from_slice(&d_syn_h[o..o + d_in]);
            d_activated_carry[b * d..(b + 1) * d].copy_from_slice(&d_syn_h[o + d_in..o + d_in + d]);
        }

        // Batched single-token MHA backward → accumulate d_kv (+ d_q with a sink).
        let mut d_kv_h = d_kv.to_vec()?;
        let mut sink_g = w.attn_sink_key.as_ref().map(|k| vec![0.0f32; k.len()]);
        let (d_kv_batched, d_q_sink) = mha_single_token_backward_batched::<D>(
            &d_attn, &tc.mha, batch, d_in, cfg.heads, &w.mha_in_proj, &w.mha_out_proj,
            &mut grads.mha_in_w, &mut grads.mha_in_b, &mut grads.mha_out_w, &mut grads.mha_out_b,
            match (w.attn_sink_key.as_deref(), sink_g.as_deref_mut()) {
                (Some(k), Some(g)) => Some((k, g)), _ => None })?;
        accumulate_sink_grad::<D>(grads, sink_g)?;
        for i in 0..batch * d_in { d_kv_h[i] += d_kv_batched[i]; }
        d_kv = Tensor::<D>::from_slice(&d_kv_h)?;

        // q_proj backward → d_sync_action; exact action-sync reverse.
        // Zero without a sink (single-token softmax ≡ 1); real with one.
        let d_q_in_all = d_q_sink.unwrap_or_else(|| vec![0.0f32; batch * d_in]);
        let d_q_t = Tensor::<D>::from_slice(&d_q_in_all)?;
        let sa_t = Tensor::<D>::from_slice(&tc.sync_action)?;
        let mut d_sync_action = Tensor::<D>::zeros(batch * n_a)?;
        grads.backward_q_proj_batched(w, &d_q_t, &sa_t, &mut d_sync_action, batch)?;
        let d_sync_action_h: Vec<f32> = d_sync_action.to_vec()?;
        let prev_tc = if tick_idx > 0 { Some(&cache.ticks[tick_idx - 1]) } else { None };
        for b in 0..batch {
            let (so, ao) = (b * n_a, b * d);
            let prev = prev_tc.map(|p| (&p.alpha_action_post[so..so + n_a], &p.beta_action_post[so..so + n_a]));
            action_sync_reverse_host(
                &d_sync_action_h[so..so + n_a], &tc.activated_pre_tick[ao..ao + d],
                &tc.alpha_action_post[so..so + n_a], &tc.beta_action_post[so..so + n_a],
                prev, &r_action, &w.sync_action_left, &w.sync_action_right,
                &mut d_activated_carry[ao..ao + d],
                &mut d_alpha_action_carry[so..so + n_a], &mut d_beta_action_carry[so..so + n_a],
                &mut d_r_action, w.config.sync_norm);
        }
    }

    let dd = decay_param_grad(&decay_action_h, &r_action, &d_r_action);
    tensor_typed::add_assign(&mut grads.d_decay_action, &Tensor::<D>::from_slice(&dd)?, n_a)?;

    let mut d_kv_pre_ln = Tensor::<D>::zeros(batch * d_in)?;
    grads.backward_kv_ln_batched(w, &d_kv, &cache.kv_pre_ln, &cache.kv_ln_cache, &mut d_kv_pre_ln, d_in, batch)?;
    grads.backward_kv_proj_batched(w, &d_kv_pre_ln, &cache.obs, d_obs, batch)?;
    Ok((d_activated_carry, d_trace_carry))
}

/// Alternate CTM backward entry point: gradient enters via the
/// post-last-tick `activated[]` state, NOT via per-tick predictions.
///
/// **Why:** in the regional cascade, the brain-level `output_proj`
/// produces predictions; per-region CTMs feed only their final
/// `activated[]` upward into the global sync. So the per-region
/// backward must accept `d_activated_post_last_tick` as the seed
/// instead of synthesising fake `d_predictions`.
///
/// Assumes the call started from the start state: the incoming-state
/// gradient is credited to `d_start_activated` / `d_start_trace`. See
/// [`ctm_backward_from_d_activated_bptt`] for the general form.
///
/// **Output convention:** all weight grads ACCUMULATE; `d_obs`
/// OVERWRITTEN.
#[allow(clippy::too_many_arguments)]
pub fn ctm_backward_from_d_activated<D: TensorDevice>(
    w: &CtmWeightsTyped<D>,
    cache: &CtmCacheTyped<D>,
    d_activated_post_last_tick: &Tensor<D>,
    grads: &mut crate::weights::CtmGradientsTyped<D>,
    unet_grads: &mut crate::synapse::UNetGradsTyped<D>,
    d_obs: &mut Tensor<D>,
) -> Result<(), BackendError> {
    let seed = d_activated_post_last_tick.to_vec()?;
    let (d_act_in, d_trace_in) = ctm_backward_from_d_activated_bptt(
        w, cache, &seed, None, grads, unet_grads, d_obs)?;
    credit_start_state::<D>(grads, &d_act_in, &d_trace_in, 1)
}

/// Full region BPTT for one typed call (per-sample). Same contract as
/// [`ctm_backward_from_d_activated_batched_bptt`] with batch = 1: takes
/// dL/d(final activated) and optionally dL/d(final trace), returns
/// `(d_activated_in, d_trace_in)` for the state the call started from.
#[allow(clippy::too_many_arguments)]
pub fn ctm_backward_from_d_activated_bptt<D: TensorDevice>(
    w: &CtmWeightsTyped<D>,
    cache: &CtmCacheTyped<D>,
    d_activated_post_last_tick: &[f32],
    d_trace_out: Option<&[f32]>,
    grads: &mut crate::weights::CtmGradientsTyped<D>,
    unet_grads: &mut crate::synapse::UNetGradsTyped<D>,
    d_obs: &mut Tensor<D>,
) -> Result<(Vec<f32>, Vec<f32>), BackendError> {
    refuse_state_ln(w, "ctm_backward_from_d_activated_bptt");
    let cfg = &w.config;
    let d = cfg.d_model;
    let d_in = cfg.d_input;
    let m = cfg.memory_length;
    let n_a = cfg.n_synch_action;

    let mut d_kv = Tensor::<D>::zeros(d_in)?;
    let n_ticks = cache.ticks.len();
    let last_tick = n_ticks.saturating_sub(1);

    if d_activated_post_last_tick.len() != d {
        return Err(BackendError::Runtime(format!(
            "ctm_backward_from_d_activated: d_activated len {} != d_model {}",
            d_activated_post_last_tick.len(), d,
        )));
    }
    let mut d_activated_carry: Vec<f32> = vec![0.0f32; d];
    let mut d_trace_carry: Vec<f32> = match d_trace_out {
        Some(t) => t.to_vec(),
        None => vec![0.0f32; d * m],
    };
    let decay_action_h = w.decay_params_action.to_vec()?;
    let r_action: Vec<f32> = decay_action_h.iter().map(|&p| (-p.clamp(0.0, 15.0)).exp()).collect();
    let mut d_alpha_action_carry = vec![0.0f32; n_a];
    let mut d_beta_action_carry = vec![0.0f32; n_a];
    let mut d_r_action = vec![0.0f32; n_a];

    for tick_idx in (0..n_ticks).rev() {
        let tick_cache = &cache.ticks[tick_idx];

        let mut d_activated: Vec<f32> = if tick_idx == last_tick {
            d_activated_post_last_tick.to_vec()
        } else {
            vec![0.0f32; d]
        };
        for i in 0..d { d_activated[i] += d_activated_carry[i]; }

        // NLM backward → d_trace.
        let d_activated_t = Tensor::<D>::from_slice(&d_activated)?;
        let mut d_trace = Tensor::<D>::zeros(d * m)?;
        let (s2_w, s2_b) = match (
            grads.nlm_s2_w.as_mut(),
            grads.nlm_s2_b.as_mut(),
        ) {
            (Some(w), Some(b)) => (Some(w), Some(b)),
            _ => (None, None),
        };
        nlm_backward_typed_helper::<D>(
            &d_activated_t, &tick_cache.nlm,
            &w.nlm_stage1, w.nlm_stage2.as_ref(),
            &mut grads.nlm_s1_w, &mut grads.nlm_s1_b,
            s2_w, s2_b,
            &mut d_trace,
        )?;

        // Trace shift adjoint with the cross-tick trace carry.
        let mut d_trace_h: Vec<f32> = d_trace.to_vec()?;
        for i in 0..d * m { d_trace_h[i] += d_trace_carry[i]; }
        let mut d_pre_act = vec![0.0f32; d];
        let mut d_trace_old = vec![0.0f32; d * m];
        trace_shift_adjoint_host(&d_trace_h, &mut d_pre_act, &mut d_trace_old, d, m);
        d_trace_carry.copy_from_slice(&d_trace_old);

        // Synapse U-Net backward → d concat(attn_out, activated).
        let d_pre_act_t = Tensor::<D>::from_slice(&d_pre_act)?;
        let mut d_synapse_input = Tensor::<D>::zeros(d_in + d)?;
        w.synapse.backward(
            &d_pre_act_t, &tick_cache.synapse_cache, unet_grads, &mut d_synapse_input,
        )?;
        let d_synapse_input_h: Vec<f32> = d_synapse_input.to_vec()?;
        let d_attn_out = &d_synapse_input_h[..d_in];
        d_activated_carry.clear();
        d_activated_carry.extend_from_slice(&d_synapse_input_h[d_in..]);

        // MHA backward → d_q_in + d_kv_tokens.
        let d_attn_out_t = Tensor::<D>::from_slice(d_attn_out)?;
        let mut sink_g = w.attn_sink_key.as_ref().map(|k| vec![0.0f32; k.len()]);
        let (d_q_in, d_kv_tokens) = multihead_attention_backward_typed::<D>(
            &d_attn_out_t, &tick_cache.mha, 1, d_in, cfg.heads,
            &w.mha_in_proj, &w.mha_out_proj,
            &mut grads.mha_in_w, &mut grads.mha_in_b,
            &mut grads.mha_out_w, &mut grads.mha_out_b, match (w.attn_sink_key.as_deref(), sink_g.as_deref_mut()) { (Some(k), Some(g)) => Some((k, g)), _ => None },
        )?;
        accumulate_sink_grad::<D>(grads, sink_g)?;
        let d_kv_t0 = Tensor::<D>::from_slice(&d_kv_tokens[0])?;
        tensor_typed::add_assign(&mut d_kv, &d_kv_t0, d_in)?;

        // q_proj backward → d_sync_action; exact action-sync reverse.
        let d_q_t = Tensor::<D>::from_slice(&d_q_in)?;
        let mut d_sync_action = Tensor::<D>::zeros(n_a)?;
        grads.backward_q_proj(
            w, &d_q_t,
            &Tensor::<D>::from_slice(&tick_cache.sync_action)?,
            &mut d_sync_action,
        )?;
        let d_sync_action_h: Vec<f32> = d_sync_action.to_vec()?;
        let prev = if tick_idx > 0 {
            let p = &cache.ticks[tick_idx - 1];
            Some((p.alpha_action_post.as_slice(), p.beta_action_post.as_slice()))
        } else {
            None
        };
        action_sync_reverse_host(
            &d_sync_action_h, &tick_cache.activated_pre_tick,
            &tick_cache.alpha_action_post, &tick_cache.beta_action_post,
            prev, &r_action, &w.sync_action_left, &w.sync_action_right,
            &mut d_activated_carry, &mut d_alpha_action_carry, &mut d_beta_action_carry,
            &mut d_r_action, w.config.sync_norm,
        );
    }

    let dd = decay_param_grad(&decay_action_h, &r_action, &d_r_action);
    tensor_typed::add_assign(&mut grads.d_decay_action, &Tensor::<D>::from_slice(&dd)?, n_a)?;

    // kv_ln backward → d_kv_pre_ln, then kv_proj backward → d_obs.
    let mut d_kv_pre_ln = Tensor::<D>::zeros(d_in)?;
    grads.backward_kv_ln(
        w, &d_kv, &cache.kv_pre_ln, &cache.kv_ln_cache,
        &mut d_kv_pre_ln, d_in,
    )?;
    grads.backward_kv_proj(w, &d_kv_pre_ln, &cache.obs, d_obs)?;

    Ok((d_activated_carry, d_trace_carry))
}

/// Per-neuron NLM forward via typed SuperLinear<D>. v0 does the GLU
/// step on host between stages — typed `glu` exists but the layout
/// for per-neuron paired (value, gate) needs a small reshape.
fn nlm_forward_typed_helper<D: TensorDevice>(
    trace: &Tensor<D>,
    stage1: &tensor_typed::SuperLinear<D>,
    stage2: Option<&tensor_typed::SuperLinear<D>>,
    d_model: usize,
) -> Result<Vec<f32>, BackendError> {
    let s1_t = stage1.forward(trace)?;
    let s1_host: Vec<f32> = s1_t.to_vec()?;
    let s1_glu = per_neuron_glu(&s1_host, d_model, stage1.out_per);

    if let Some(s2) = stage2 {
        let s1_glu_t = Tensor::<D>::from_slice(&s1_glu)?;
        let s2_t = s2.forward(&s1_glu_t)?;
        let s2_host: Vec<f32> = s2_t.to_vec()?;
        Ok(per_neuron_glu(&s2_host, d_model, s2.out_per))
    } else {
        Ok(s1_glu)
    }
}

/// NLM forward + cache. Same as `nlm_forward_typed_helper` but
/// returns the intermediates needed by `nlm_backward_typed_helper`:
/// `s1` (pre-GLU stage1 output), `s1_glu` (post-GLU, = stage2 input),
/// `s2` (pre-GLU stage2 output, only when deep). Caller persists
/// these as part of `CtmCacheTyped<D>` for the backward pass.
pub struct NlmCacheTyped<D: TensorDevice> {
    pub trace: Tensor<D>,           // [d_model × in_per_1]
    pub s1: Tensor<D>,              // [d_model × out_per_1]
    pub s1_glu: Tensor<D>,          // [d_model × out_per_1/2]
    pub s2: Option<Tensor<D>>,      // [d_model × out_per_2] when stage2 present
}

#[allow(dead_code)] // wired by ctm_backward_typed in the next slice commit.
fn nlm_forward_with_cache<D: TensorDevice>(
    trace: &Tensor<D>,
    stage1: &tensor_typed::SuperLinear<D>,
    stage2: Option<&tensor_typed::SuperLinear<D>>,
    d_model: usize,
) -> Result<(Vec<f32>, NlmCacheTyped<D>), BackendError> {
    let s1_t = stage1.forward(trace)?;
    let s1_host: Vec<f32> = s1_t.to_vec()?;
    let s1_glu_host = per_neuron_glu(&s1_host, d_model, stage1.out_per);
    let s1_glu_t = Tensor::<D>::from_slice(&s1_glu_host)?;

    let (final_host, s2_cache) = if let Some(s2) = stage2 {
        let s2_t = s2.forward(&s1_glu_t)?;
        let s2_host: Vec<f32> = s2_t.to_vec()?;
        let final_glu = per_neuron_glu(&s2_host, d_model, s2.out_per);
        (final_glu, Some(s2_t))
    } else {
        (s1_glu_host.clone(), None)
    };

    let cache = NlmCacheTyped {
        trace: Tensor::<D>::from_slice(&trace.to_vec()?)?,
        s1: s1_t,
        s1_glu: s1_glu_t,
        s2: s2_cache,
    };
    Ok((final_host, cache))
}

/// BATCHED NLM forward saving the cache for the batched backward (M1 of the
/// GPU-training engine). `trace` is `[batch × d_model × in_per]`; mirrors
/// `nlm_forward_batched` but keeps the per-stage intermediates (each `[batch ×
/// d_model × out_per]`) so `nlm_backward_batched` can walk reverse. Forward
/// math is identical to `nlm_forward_batched` — verified bit-for-bit in tests.
#[allow(dead_code)] // consumed by nlm_backward_batched / the batched cached forward
pub(crate) fn nlm_forward_with_cache_batched<D: TensorDevice>(
    trace: &Tensor<D>,
    stage1: &tensor_typed::SuperLinear<D>,
    stage2: Option<&tensor_typed::SuperLinear<D>>,
    d_model: usize,
    batch: usize,
) -> Result<(Vec<f32>, NlmCacheTyped<D>), BackendError> {
    let s1_t = stage1.forward_batched(trace, batch)?;
    let s1_host: Vec<f32> = s1_t.to_vec()?;
    let s1_glu_host = per_neuron_glu_batched(&s1_host, d_model, stage1.out_per, batch);
    let s1_glu_t = Tensor::<D>::from_slice(&s1_glu_host)?;

    let (final_host, s2_cache) = if let Some(s2) = stage2 {
        let s2_t = s2.forward_batched(&s1_glu_t, batch)?;
        let s2_host: Vec<f32> = s2_t.to_vec()?;
        let final_glu = per_neuron_glu_batched(&s2_host, d_model, s2.out_per, batch);
        (final_glu, Some(s2_t))
    } else {
        (s1_glu_host.clone(), None)
    };

    let cache = NlmCacheTyped {
        trace: Tensor::<D>::from_slice(&trace.to_vec()?)?,
        s1: s1_t,
        s1_glu: s1_glu_t,
        s2: s2_cache,
    };
    Ok((final_host, cache))
}

/// BATCHED NLM backward (M1). Mirrors `nlm_backward_typed_helper` but threads
/// `batch`: GLU is weight-free per-element, so it flattens batch×neurons; the
/// SuperLinear stages use `backward_batched` (per-neuron weights are shared
/// across the batch, so it sums grads over examples). `d_activated` is
/// `[batch × n_neurons × out_per_final/2]`; `d_trace` (`[batch × n_neurons ×
/// in_per_1]`) overwritten; stage grads ACCUMULATE (batch-summed).
#[allow(dead_code)] // consumed by ctm_backward_typed_batched (next increment)
#[allow(clippy::too_many_arguments)]
fn nlm_backward_batched<D: TensorDevice>(
    d_activated: &Tensor<D>,
    cache: &NlmCacheTyped<D>,
    stage1: &tensor_typed::SuperLinear<D>,
    stage2: Option<&tensor_typed::SuperLinear<D>>,
    d_stage1_w: &mut Tensor<D>,
    d_stage1_b: &mut Tensor<D>,
    d_stage2_w: Option<&mut Tensor<D>>,
    d_stage2_b: Option<&mut Tensor<D>>,
    d_trace: &mut Tensor<D>,
    batch: usize,
) -> Result<(), BackendError> {
    let nn = stage1.n_neurons;
    let bn = batch * nn; // flattened neuron count for the weight-free GLU

    let d_s1_glu = if let Some(s2) = stage2 {
        let s2_cache = cache.s2.as_ref().expect("deep NLM cache requires s2");
        // d_s2 = glu_bwd(d_activated, s2)  — flatten batch×neurons.
        let mut d_s2 = Tensor::<D>::zeros(bn * s2.out_per)?;
        tensor_typed::glu_bwd(d_activated, s2_cache, &mut d_s2, bn, s2.out_per / 2)?;
        // stage2 backward → d_W2/d_b2 (sum), d_s1_glu (= d_trace of stage2).
        let mut d_s1_glu_buf = Tensor::<D>::zeros(batch * nn * s2.in_per)?;
        match (d_stage2_w, d_stage2_b) {
            (Some(dw), Some(db)) => {
                s2.backward_batched(&d_s2, &cache.s1_glu, dw, db, &mut d_s1_glu_buf, batch)?;
            }
            _ => return Err(BackendError::Runtime(
                "deep NLM backward needs stage2 grads".to_string())),
        }
        d_s1_glu_buf
    } else {
        // shallow: d_activated IS the gradient w.r.t. s1_glu.
        Tensor::<D>::from_slice(&d_activated.to_vec()?)?
    };

    // d_s1 = glu_bwd(d_s1_glu, s1); stage1 backward → d_W1/d_b1 (sum), d_trace.
    let mut d_s1 = Tensor::<D>::zeros(bn * stage1.out_per)?;
    tensor_typed::glu_bwd(&d_s1_glu, &cache.s1, &mut d_s1, bn, stage1.out_per / 2)?;
    stage1.backward_batched(&d_s1, &cache.trace, d_stage1_w, d_stage1_b, d_trace, batch)?;
    Ok(())
}

/// Reverse the sync_update / sync_init at one tick.
///
/// Forward: `alpha[i] = r[i]·alpha_prev[i] + activated[left[i]]·activated[right[i]]`
///          `beta[i]  = r[i]·beta_prev[i]  + 1`
///          `sync[i]  = alpha[i] / norm(beta[i])`   ([`SyncNorm`])
///
/// Backward (Bug-3 fix): the sync accumulator is a linear recurrence
/// `alpha_t = r·alpha_{t-1} + product_t`, so the readout at tick t
/// receives gradient from every later tick through the `r` chain. Define
/// `A_t = dL/d(alpha_t)`. The reverse recurrence is
///   `A_t[i] = d_sync_t[i]/norm(beta_t[i]) + r[i]·A_{t+1}[i]`
/// and `A_t` scatters into `activated_t` via the product term. The
/// `r·A_{t+1}` carry (~37%/tick at r=e⁻¹) was previously DROPPED — only
/// the current tick's product term was backprop'd, losing all cross-tick
/// sync gradient. `d_alpha_carry` is the running `A` trail: it holds
/// `A_{t+1}` on entry and is updated to `A_t` on exit (the caller
/// zero-inits it before the reverse-tick loop and reuses it each tick).
/// (`d_beta` stays omitted — `beta_t = r·beta_{t-1} + 1` has no
/// dependence on `activated`, so its path is identically zero.)
///
/// **Output convention:** d_activated ACCUMULATES (multiple sync
/// pairs may touch the same neuron index).
pub fn sync_update_reverse_host(
    d_sync: &[f32],
    activated: &[f32],
    alpha: &[f32],
    beta: &[f32],
    r: &[f32],                    // exponentiated decay per pair, r[i] = exp(-decay[i])
    left: &[usize],
    right: &[usize],
    d_activated: &mut [f32],
    d_alpha_carry: &mut [f32],    // in: A_{t+1}; out: A_t
    norm: SyncNorm,
) {
    let n_pairs = left.len();
    debug_assert_eq!(d_sync.len(), n_pairs);
    debug_assert_eq!(d_alpha_carry.len(), n_pairs);
    for i in 0..n_pairs {
        // A_t[i] = d_sync_t · ∂S/∂α + r[i]·A_{t+1}[i].
        let a_i = d_sync[i] * norm.d_alpha(beta[i]) + r[i] * d_alpha_carry[i];
        let l = left[i];
        let ri = right[i];
        // d_product / d_activated[left]  = activated[right]
        // d_product / d_activated[right] = activated[left]
        d_activated[l] += a_i * activated[ri];
        d_activated[ri] += a_i * activated[l];
        d_alpha_carry[i] = a_i; // carry A_t to the previous (earlier) tick
        let _ = alpha; // alpha read is reserved for the higher-order
                       // beta correction — kept in the signature so
                       // callers can plug it in when full correction
                       // is added. Today we use the dominant term.
    }
}

/// Reverse the per-neuron trace shift that `ctm_forward_typed` does:
///   forward:  trace_new[base+i] = trace_old[base+i+1]   for i in 0..m-1
///             trace_new[base+m-1] = pre_act[n]
///
/// backward: given `d_trace_new` (per neuron flat, length d_model*m),
/// produce `d_pre_act` (length d_model) and overwrite `d_trace_old`
/// with the shifted gradient.
///
/// **Output conventions:** d_pre_act OVERWRITTEN; d_trace_old OVERWRITTEN.
pub fn trace_shift_adjoint_host(
    d_trace_new: &[f32],
    d_pre_act: &mut [f32],
    d_trace_old: &mut [f32],
    d_model: usize,
    memory_length: usize,
) {
    debug_assert_eq!(d_trace_new.len(), d_model * memory_length);
    debug_assert_eq!(d_pre_act.len(), d_model);
    debug_assert_eq!(d_trace_old.len(), d_model * memory_length);
    for n in 0..d_model {
        let base = n * memory_length;
        // d_pre_act[n] picks up the gradient on the newly-inserted slot.
        d_pre_act[n] = d_trace_new[base + memory_length - 1];
        // Other slots: gradient on trace_new[base+i] flows to trace_old[base+i+1].
        // Equivalently: d_trace_old[base + i + 1] = d_trace_new[base + i] for i in 0..m-1.
        // Slot trace_old[base + 0] receives no gradient through the shift
        // (it was discarded by the forward; conceptually the oldest entry
        // falls out of the window).
        d_trace_old[base] = 0.0;
        for i in 0..memory_length - 1 {
            d_trace_old[base + i + 1] = d_trace_new[base + i];
        }
    }
}

/// NLM backward: given upstream `d_activated` (gradient w.r.t. NLM
/// output, length = `d_model × final_per_half`), compose backwards
/// through optional stage2-GLU and stage1-GLU, accumulating into
/// `d_W`/`d_b` for each stage and overwriting `d_trace`.
///
/// **Output convention:** d_W and d_b ACCUMULATE; d_trace is OVERWRITTEN.
pub fn nlm_backward_typed_helper<D: TensorDevice>(
    d_activated: &Tensor<D>,    // [d_model × out_per_2/2] (deep) or [d_model × out_per_1/2]
    cache: &NlmCacheTyped<D>,
    stage1: &tensor_typed::SuperLinear<D>,
    stage2: Option<&tensor_typed::SuperLinear<D>>,
    d_stage1_w: &mut Tensor<D>,
    d_stage1_b: &mut Tensor<D>,
    d_stage2_w: Option<&mut Tensor<D>>,
    d_stage2_b: Option<&mut Tensor<D>>,
    d_trace: &mut Tensor<D>,
) -> Result<(), BackendError> {
    let n_neurons = stage1.n_neurons;

    // d_s1_glu — gradient flowing into the stage1 GLU output.
    // For deep NLM: comes from stage2 backward.
    // For shallow: equals d_activated directly.
    let d_s1_glu = if let Some(s2) = stage2 {
        let s2_cache = cache.s2.as_ref()
            .expect("deep NLM cache requires s2");
        // Step 1: d_s2 = glu_bwd(d_activated, s2) — overwrite into a fresh buffer.
        let mut d_s2 = Tensor::<D>::zeros(n_neurons * s2.out_per)?;
        tensor_typed::glu_bwd(d_activated, s2_cache, &mut d_s2,
            n_neurons, s2.out_per / 2)?;
        // Step 2: super_linear backward — d_W2 += d_s2 ⊗ s1_glu, d_s1_glu = W2^T·d_s2.
        let mut d_s1_glu_buf = Tensor::<D>::zeros(n_neurons * s2.in_per)?;
        if let (Some(dw), Some(db)) = (d_stage2_w, d_stage2_b) {
            tensor_typed::super_linear_bwd_dw(&d_s2, &cache.s1_glu, dw,
                n_neurons, s2.in_per, s2.out_per)?;
            // d_b += d_s2 (per-neuron passthrough — same shape as biases).
            tensor_typed::add_assign(db, &d_s2, n_neurons * s2.out_per)?;
        }
        tensor_typed::super_linear_bwd_dx(&d_s2, &s2.weights, &mut d_s1_glu_buf,
            n_neurons, s2.in_per, s2.out_per)?;
        d_s1_glu_buf
    } else {
        // Shallow: d_activated IS the gradient w.r.t. s1_glu. Clone it
        // (we need a Tensor<D> to feed into the next glu_bwd call).
        let host: Vec<f32> = d_activated.to_vec()?;
        Tensor::<D>::from_slice(&host)?
    };

    // Step 3: d_s1 = glu_bwd(d_s1_glu, s1)
    let mut d_s1 = Tensor::<D>::zeros(n_neurons * stage1.out_per)?;
    tensor_typed::glu_bwd(&d_s1_glu, &cache.s1, &mut d_s1,
        n_neurons, stage1.out_per / 2)?;

    // Step 4: super_linear stage1 backward — d_W1 += d_s1 ⊗ trace, d_trace = W1^T·d_s1.
    tensor_typed::super_linear_bwd_dw(&d_s1, &cache.trace, d_stage1_w,
        n_neurons, stage1.in_per, stage1.out_per)?;
    tensor_typed::add_assign(d_stage1_b, &d_s1, n_neurons * stage1.out_per)?;
    tensor_typed::super_linear_bwd_dx(&d_s1, &stage1.weights, d_trace,
        n_neurons, stage1.in_per, stage1.out_per)?;

    Ok(())
}

/// MHA forward + cache. Same algorithm as `multihead_attention_typed_helper`
/// but returns the intermediates the matched backward needs:
/// `q_full` (= in_proj(q_in)[..d_input]), `k_all`, `v_all` (per-token K/V),
/// per-head softmax `weights`, the concat_heads input to out_proj, and
/// the q_in / kv_tokens used for in_proj backward.
pub struct MhaCacheTyped<D: TensorDevice> {
    pub q_full: Vec<f32>,
    pub k_all: Vec<f32>,
    pub v_all: Vec<f32>,
    pub attn_weights: Vec<Vec<f32>>,    // [n_heads][n_tokens]
    /// Per-head sink weight (empty when there is no sink).
    pub sink_weights: Vec<f32>,
    pub concat_heads: Tensor<D>,         // out_proj input — needed for Linear::backward
    pub q_in: Vec<f32>,
    pub kv_tokens: Vec<Vec<f32>>,
}

#[allow(dead_code)] // wired by ctm_backward_typed in next slice commit.
fn multihead_attention_with_cache_typed<D: TensorDevice>(
    q_in: &[f32],
    kv_flat: &[f32],
    n_tokens: usize,
    d_input: usize,
    n_heads: usize,
    in_proj: &tensor_typed::Linear<D>,
    out_proj: &tensor_typed::Linear<D>,
    sink_key: Option<&[f32]>,
) -> Result<(Vec<f32>, MhaCacheTyped<D>), BackendError> {
    let d_head = d_input / n_heads;
    let scale = 1.0 / (d_head as f32).sqrt();

    // Q projection.
    let q_in_t = Tensor::<D>::from_slice(q_in)?;
    let q_full_t = in_proj.forward(&q_in_t)?;
    let q_full_h: Vec<f32> = q_full_t.to_vec()?;
    let q_full = q_full_h[..d_input].to_vec();

    // KV projection — store per-token K + V slices.
    let mut k_all = Vec::with_capacity(n_tokens * d_input);
    let mut v_all = Vec::with_capacity(n_tokens * d_input);
    let mut kv_tokens = Vec::with_capacity(n_tokens);
    for t in 0..n_tokens {
        let tok = &kv_flat[t * d_input..(t + 1) * d_input];
        kv_tokens.push(tok.to_vec());
        let tok_t = Tensor::<D>::from_slice(tok)?;
        let proj_t = in_proj.forward(&tok_t)?;
        let proj_h: Vec<f32> = proj_t.to_vec()?;
        k_all.extend_from_slice(&proj_h[d_input..2 * d_input]);
        v_all.extend_from_slice(&proj_h[2 * d_input..3 * d_input]);
    }

    // Per-head softmax + weighted sum (host).
    let mut all_weights = Vec::with_capacity(n_heads);
    let mut sink_weights = Vec::new();
    let mut concat_heads_h = Vec::with_capacity(d_input);
    for h in 0..n_heads {
        let q_h = &q_full[h * d_head..(h + 1) * d_head];
        let mut scores = Vec::with_capacity(n_tokens);
        for t in 0..n_tokens {
            let k_h = &k_all[t * d_input + h * d_head..t * d_input + (h + 1) * d_head];
            scores.push(q_h.iter().zip(k_h).map(|(&a, &b)| a * b).sum::<f32>() * scale);
        }
        let weights: Vec<f32> = match crate::attn_sink::sink_logit(sink_key, q_h, h, d_head, scale) {
            None => {
                let max_s = scores.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
                let exp_s: Vec<f32> = scores.iter().map(|&s| (s - max_s).exp()).collect();
                let sum_s: f32 = exp_s.iter().sum();
                exp_s.iter().map(|&e| e / sum_s).collect()
            }
            Some(s) => {
                let (w, ws) = crate::attn_sink::softmax_with_sink(&scores, s);
                sink_weights.push(ws);
                w
            }
        };
        let mut head_out = vec![0.0f32; d_head];
        for t in 0..n_tokens {
            let v_h = &v_all[t * d_input + h * d_head..t * d_input + (h + 1) * d_head];
            for j in 0..d_head { head_out[j] += weights[t] * v_h[j]; }
        }
        all_weights.push(weights);
        concat_heads_h.extend_from_slice(&head_out);
    }

    // out_proj.
    let concat_t = Tensor::<D>::from_slice(&concat_heads_h)?;
    let out_t = out_proj.forward(&concat_t)?;
    let out_h: Vec<f32> = out_t.to_vec()?;

    let cache = MhaCacheTyped {
        q_full, k_all, v_all,
        attn_weights: all_weights,
        sink_weights,
        concat_heads: Tensor::<D>::from_slice(&concat_heads_h)?,
        q_in: q_in.to_vec(),
        kv_tokens,
    };
    Ok((out_h, cache))
}

/// MHA backward — composes Linear<D>::backward (out_proj, in_proj × per-token) with
/// per-head host softmax_bwd + Q·K^T adjoint + value-weighted-sum adjoint. Returns
/// (d_q_in, d_kv_tokens).
///
/// in_proj backward: we don't have a row-sliced backward, so we build masked
/// upstream gradients (length 3*d_input) and call Linear::backward once per
/// input (q_in, then per-token kv). All calls accumulate into the same d_W/d_b.
#[allow(dead_code)] // wired by ctm_backward_typed in next slice commit.
fn multihead_attention_backward_typed<D: TensorDevice>(
    d_out: &Tensor<D>,
    cache: &MhaCacheTyped<D>,
    n_tokens: usize,
    d_input: usize,
    n_heads: usize,
    in_proj: &tensor_typed::Linear<D>,
    out_proj: &tensor_typed::Linear<D>,
    d_in_w: &mut Tensor<D>, d_in_b: &mut Tensor<D>,
    d_out_w: &mut Tensor<D>, d_out_b: &mut Tensor<D>,
    sink: Option<(&[f32], &mut [f32])>, // (sink key, its gradient accumulator)
) -> Result<(Vec<f32>, Vec<Vec<f32>>), BackendError> {
    let d_head = d_input / n_heads;
    let scale = 1.0 / (d_head as f32).sqrt();
    let mut sink = sink;

    // 1. out_proj backward → d_concat (length d_input).
    let mut d_concat = Tensor::<D>::zeros(d_input)?;
    out_proj.backward(d_out, &cache.concat_heads, d_out_w, d_out_b, &mut d_concat)?;
    let d_concat_h: Vec<f32> = d_concat.to_vec()?;

    // 2. Per-head softmax+sum reverse (host).
    let mut d_q_full = vec![0.0f32; d_input];
    let mut d_k_all = vec![0.0f32; n_tokens * d_input];
    let mut d_v_all = vec![0.0f32; n_tokens * d_input];
    for h in 0..n_heads {
        let d_head_out = &d_concat_h[h * d_head..(h + 1) * d_head];
        let weights = &cache.attn_weights[h];
        let mut d_weights = vec![0.0f32; n_tokens];
        for t in 0..n_tokens {
            let v_h = &cache.v_all[t * d_input + h * d_head..t * d_input + (h + 1) * d_head];
            for j in 0..d_head {
                d_weights[t] += d_head_out[j] * v_h[j];
                d_v_all[t * d_input + h * d_head + j] += weights[t] * d_head_out[j];
            }
        }
        // softmax_bwd in closed form (Jacobian-vector product).
        let dot_wd: f32 = weights.iter().zip(&d_weights).map(|(&w, &d)| w * d).sum();
        let d_scores: Vec<f32> = (0..n_tokens)
            .map(|t| weights[t] * (d_weights[t] - dot_wd) * scale)
            .collect();
        // Reverse Q·K^T.
        let q_h = &cache.q_full[h * d_head..(h + 1) * d_head];
        if let Some((key, d_key)) = sink.as_mut() {
            crate::attn_sink::sink_backward(key, cache.sink_weights[h], dot_wd, scale, q_h, h, d_head,
                &mut d_q_full[h * d_head..(h + 1) * d_head], d_key);
        }
        for t in 0..n_tokens {
            let k_start = t * d_input + h * d_head;
            for j in 0..d_head {
                d_q_full[h * d_head + j] += d_scores[t] * cache.k_all[k_start + j];
                d_k_all[k_start + j] += d_scores[t] * q_h[j];
            }
        }
    }

    // 3. in_proj backward for Q from q_in.
    //    Mask: upstream = [d_q_full, 0, 0] (length 3*d_input).
    let mut q_upstream = vec![0.0f32; 3 * d_input];
    q_upstream[..d_input].copy_from_slice(&d_q_full);
    let q_upstream_t = Tensor::<D>::from_slice(&q_upstream)?;
    let q_in_t = Tensor::<D>::from_slice(&cache.q_in)?;
    let mut d_q_in_t = Tensor::<D>::zeros(d_input)?;
    in_proj.backward(&q_upstream_t, &q_in_t, d_in_w, d_in_b, &mut d_q_in_t)?;
    let d_q_in: Vec<f32> = d_q_in_t.to_vec()?;

    // 4. in_proj backward for K + V from each kv_token.
    //    Mask: upstream = [0, d_k_t, d_v_t].
    let mut d_kv_tokens: Vec<Vec<f32>> = Vec::with_capacity(n_tokens);
    for t in 0..n_tokens {
        let mut kv_upstream = vec![0.0f32; 3 * d_input];
        kv_upstream[d_input..2 * d_input].copy_from_slice(
            &d_k_all[t * d_input..(t + 1) * d_input],
        );
        kv_upstream[2 * d_input..3 * d_input].copy_from_slice(
            &d_v_all[t * d_input..(t + 1) * d_input],
        );
        let upstream_t = Tensor::<D>::from_slice(&kv_upstream)?;
        let tok_t = Tensor::<D>::from_slice(&cache.kv_tokens[t])?;
        let mut d_tok = Tensor::<D>::zeros(d_input)?;
        in_proj.backward(&upstream_t, &tok_t, d_in_w, d_in_b, &mut d_tok)?;
        d_kv_tokens.push(d_tok.to_vec()?);
    }

    Ok((d_q_in, d_kv_tokens))
}

/// Multi-head attention via typed `Linear<D>` for the two big matmuls;
/// per-head dot-products + softmax + value-weighted-sum are host
/// (small, intricate to typify). Mirrors `multihead_attention` exactly.
fn multihead_attention_typed_helper<D: TensorDevice>(
    q_in: &[f32],            // [d_input]
    kv_flat: &[f32],         // [n_tokens × d_input]
    n_tokens: usize,
    d_input: usize,
    n_heads: usize,
    in_proj: &tensor_typed::Linear<D>,    // d_input → 3×d_input
    out_proj: &tensor_typed::Linear<D>,   // d_input → d_input
    sink_key: Option<&[f32]>,
) -> Result<Vec<f32>, BackendError> {
    let d_head = d_input / n_heads;
    let scale = 1.0 / (d_head as f32).sqrt();

    // Project query through full in_proj (we'll slice the [Q | K | V]
    // result on host since Q only uses the first d_input of 3*d_input).
    let q_in_t = Tensor::<D>::from_slice(q_in)?;
    let q_full_t = in_proj.forward(&q_in_t)?;   // [3*d_input]
    let q_full_host: Vec<f32> = q_full_t.to_vec()?;
    let q_full = &q_full_host[..d_input];

    // Project all KV tokens — for each token, we need K (slice
    // d_input..2*d_input) and V (slice 2*d_input..3*d_input).
    let mut k_all = Vec::with_capacity(n_tokens * d_input);
    let mut v_all = Vec::with_capacity(n_tokens * d_input);
    for t in 0..n_tokens {
        let tok = &kv_flat[t * d_input..(t + 1) * d_input];
        let tok_t = Tensor::<D>::from_slice(tok)?;
        let proj_t = in_proj.forward(&tok_t)?;     // [3*d_input]
        let proj_host: Vec<f32> = proj_t.to_vec()?;
        k_all.extend_from_slice(&proj_host[d_input..2 * d_input]);
        v_all.extend_from_slice(&proj_host[2 * d_input..3 * d_input]);
    }

    // Per-head scaled dot-product attention (host arithmetic).
    let mut concat_heads = Vec::with_capacity(d_input);
    for h in 0..n_heads {
        let q_h = &q_full[h * d_head..(h + 1) * d_head];

        let mut scores = Vec::with_capacity(n_tokens);
        for t in 0..n_tokens {
            let k_h = &k_all[t * d_input + h * d_head..t * d_input + (h + 1) * d_head];
            let dot: f32 = q_h.iter().zip(k_h).map(|(&a, &b)| a * b).sum();
            scores.push(dot * scale);
        }

        let weights: Vec<f32> = match crate::attn_sink::sink_logit(sink_key, q_h, h, d_head, scale) {
            None => {
                let max_s = scores.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
                let exp_s: Vec<f32> = scores.iter().map(|&s| (s - max_s).exp()).collect();
                let sum_s: f32 = exp_s.iter().sum();
                exp_s.iter().map(|&e| e / sum_s).collect()
            }
            Some(s) => crate::attn_sink::softmax_with_sink(&scores, s).0,
        };

        let mut head_out = vec![0.0f32; d_head];
        for t in 0..n_tokens {
            let w = weights[t];
            let v_h = &v_all[t * d_input + h * d_head..t * d_input + (h + 1) * d_head];
            for j in 0..d_head {
                head_out[j] += w * v_h[j];
            }
        }
        concat_heads.extend_from_slice(&head_out);
    }

    let concat_t = Tensor::<D>::from_slice(&concat_heads)?;
    let out_t = out_proj.forward(&concat_t)?;
    out_t.to_vec()
}

/// Resident trace-rotate via a shift-matrix GEMM (M1 rung-4 primitive).
///
/// The per-tick trace shift — rotate each neuron's `m`-slot memory window left
/// by one and write the new pre-activation into the last slot — is the one
/// per-tick op (besides sync) that kept the CTM state on the host. Expressed as
///   `trace_new = trace @ S + new_val ⊗ e_last`
/// where `S[i][j] = 1 iff i == j+1` (drops slot 0, shifts left; last col 0) and
/// `e_last = [0,…,0,1]`, it becomes one rocBLAS GEMM plus one outer-product
/// accumulate — fully on-device, NO host round-trip and NO custom kernel (so it
/// dodges the adamw-style fatbin-registration risk). `trace` is
/// `[batch·d_model × m]` row-major per (example,neuron); `new_val` is
/// `[batch·d_model]`. Returns the rotated trace as a fresh device tensor.
///
/// This is the verifiable foundation for the resident tick loop (rung 4); the
/// companion sync gather (`activated @ selection-matrix`) follows the same
/// GEMM-reformulation. Wiring these into `ctm_forward_typed_batched_with_cache`
/// so `activated`/`trace` never leave the device is the remaining work.
pub fn trace_rotate_resident<D: TensorDevice>(
    trace: &Tensor<D>, new_val: &Tensor<D>,
    batch: usize, d_model: usize, m: usize,
) -> Result<Tensor<D>, BackendError> {
    let rows = batch * d_model;
    let mut s = vec![0.0f32; m * m];
    for j in 0..m.saturating_sub(1) { s[(j + 1) * m + j] = 1.0; }
    let s_t = Tensor::<D>::from_slice(&s)?;
    let mut e_last = vec![0.0f32; m];
    if m > 0 { e_last[m - 1] = 1.0; }
    let e_t = Tensor::<D>::from_slice(&e_last)?;
    let mut shifted = Tensor::<D>::zeros(rows * m)?;
    tensor_typed::matmul_nn::<D>(trace, &s_t, &mut shifted, rows, m, m)?;
    tensor_typed::outer_product_acc::<D>(new_val, &e_t, &mut shifted, rows, m)?;
    Ok(shifted)
}

/// Resident sync gather via a selection-matrix GEMM (M1 rung-4 primitive).
///
/// The sync accumulators read specific neuron pairs out of `activated`
/// (`gathered[b][i] = activated[b][indices[i]]`) — an index gather that forced
/// `activated` to the host each tick. Expressed as `activated @ Sel` with a
/// one-hot selection matrix `Sel[d][i] = 1 iff indices[i] == d`, the gather
/// becomes one rocBLAS GEMM producing `[batch × n]` on-device. Only these small
/// gathered values (n = n_pairs ≪ d_model) need leave the device for the tiny
/// host `α = r·α + L·R`, `sync = α/√β` step (√/÷ aren't resident ops); the big
/// `activated` state stays resident. `activated` is `[batch × d_model]`.
pub fn sync_gather_resident<D: TensorDevice>(
    activated: &Tensor<D>, indices: &[usize], batch: usize, d_model: usize,
) -> Result<Tensor<D>, BackendError> {
    let n = indices.len();
    let mut sel = vec![0.0f32; d_model * n];
    for (i, &idx) in indices.iter().enumerate() {
        if idx < d_model { sel[idx * n + i] = 1.0; }
    }
    let sel_t = Tensor::<D>::from_slice(&sel)?;
    let mut out = Tensor::<D>::zeros(batch * n)?;
    tensor_typed::matmul_nn::<D>(activated, &sel_t, &mut out, batch, d_model, n)?;
    Ok(out)
}

#[cfg(test)]
mod typed_forward_tests {
    use super::*;
    use modgrad_device::backend::tensor::Cpu;

    /// Rung-4 primitive: the shift-matrix GEMM trace-rotate must match the
    /// host `copy_within` shift used in the tick loop.
    #[test]
    fn cpu_trace_rotate_resident_matches_host() {
        let (batch, d_model, m) = (3usize, 4usize, 5usize);
        let rows = batch * d_model;
        let trace: Vec<f32> = (0..rows * m).map(|i| (i as f32) * 0.1 - 2.0).collect();
        let new_val: Vec<f32> = (0..rows).map(|i| (i as f32) + 100.0).collect();
        // host reference: out[k]=in[k+1] for k<m-1, out[m-1]=new_val.
        let mut host = trace.clone();
        for r in 0..rows {
            let base = r * m;
            for k in 0..m - 1 { host[base + k] = trace[base + k + 1]; }
            host[base + m - 1] = new_val[r];
        }
        let tt = Tensor::<Cpu>::from_slice(&trace).unwrap();
        let nv = Tensor::<Cpu>::from_slice(&new_val).unwrap();
        let got = trace_rotate_resident::<Cpu>(&tt, &nv, batch, d_model, m).unwrap().to_vec().unwrap();
        for i in 0..rows * m {
            assert!((got[i] - host[i]).abs() < 1e-5,
                "trace_rotate[{i}]: resident {} vs host {}", got[i], host[i]);
        }
    }

    /// Rung-4 primitive: the selection-matrix GEMM gather must match a plain
    /// host index gather of neuron pairs out of `activated`.
    #[test]
    fn cpu_sync_gather_resident_matches_host() {
        let (batch, d_model) = (3usize, 8usize);
        let indices = [0usize, 3, 7, 2, 5]; // n_pairs = 5
        let n = indices.len();
        let activated: Vec<f32> = (0..batch * d_model).map(|i| (i as f32) * 0.25 - 1.0).collect();
        let mut host = vec![0.0f32; batch * n];
        for b in 0..batch {
            for (i, &idx) in indices.iter().enumerate() {
                host[b * n + i] = activated[b * d_model + idx];
            }
        }
        let at = Tensor::<Cpu>::from_slice(&activated).unwrap();
        let got = sync_gather_resident::<Cpu>(&at, &indices, batch, d_model).unwrap().to_vec().unwrap();
        for i in 0..batch * n {
            assert!((got[i] - host[i]).abs() < 1e-5,
                "sync_gather[{i}]: resident {} vs host {}", got[i], host[i]);
        }
    }
    #[cfg(feature = "rocm")]
    use modgrad_device::backend::tensor::Rocm;
    use crate::config::CtmConfig;
    use crate::weights::{CtmWeights, CtmState};

    fn small_cfg() -> CtmConfig {
        CtmConfig {
            iterations: 2,
            d_model: 4,
            d_input: 8,
            heads: 2,
            n_synch_out: 4,
            n_synch_action: 4,
            synapse_depth: 2,
            memory_length: 4,
            deep_nlms: false,
            memory_hidden_dims: 0,
            out_dims: 3,
            n_random_pairing_self: 0,
            min_width: 2,
            exit_strategy: crate::config::ExitStrategy::None,
            collect_trajectories: false,
            spatial: None,
            sync_norm: crate::SyncNorm::Linear,
            attn_sink: crate::AttnSink::LearnedKey,
        }
    }

    /// Run untyped ctm_forward on Raw single-token input and the
    /// typed Cpu version on the same weights — assert predictions
    /// agree to 1e-4. The parity proof: typed cascade reproduces
    /// the brain forward semantics exactly.
    #[test]
    fn cpu_typed_ctm_forward_matches_untyped_single_token() {
        let cfg = small_cfg();
        let raw_input_dim = 6;
        let w = CtmWeights::new(cfg.clone(), raw_input_dim);
        let typed = CtmWeightsTyped::<Cpu>::from_untyped(&w)
            .expect("from_untyped");

        let obs: Vec<f32> = (0..raw_input_dim).map(|i| (i as f32 - 2.5) * 0.3).collect();

        // Untyped reference.
        let mut state = CtmState::new(&w);
        let ref_out = ctm_forward(&w, &mut state, CtmInput::Raw {
            obs: &obs, n_tokens: 1, raw_dim: raw_input_dim,
        });

        // Typed.
        let mut activated = w.start_activated.clone();
        let mut trace = w.start_trace.clone();
        let typed_out = ctm_forward_typed::<Cpu>(
            &typed, &mut activated, &mut trace, &obs,
        ).expect("typed forward");

        assert_eq!(ref_out.predictions.len(), typed_out.predictions.len());
        assert_eq!(ref_out.ticks_used, typed_out.ticks_used);
        for (tick, (a, b)) in ref_out.predictions.iter()
            .zip(&typed_out.predictions).enumerate()
        {
            for (i, (x, y)) in a.iter().zip(b).enumerate() {
                assert!((x - y).abs() < 1e-3,
                    "tick {} pred[{}] disagree: untyped={} typed={}",
                    tick, i, x, y);
            }
        }
    }

    /// **The closing capability test.** Run ctm_forward_typed_with_cache,
    /// then ctm_backward_typed with hand-cooked d_predictions, verify
    /// every CtmGradientsTyped buffer has non-zero entries (gradient
    /// flowed through every weight). Confirms the full backward chain
    /// composes correctly.
    /// The wiring capstone: the batched forward tick loop must produce the
    /// same per-tick predictions as `batch` independent scalar forwards.
    /// Validates the whole batched composition end-to-end.
    #[test]
    fn cpu_ctm_forward_typed_batched_matches_scalar() {
        let cfg = small_cfg();
        let raw = 6usize;
        let batch = 3usize;
        let w = CtmWeights::new(cfg.clone(), raw);
        let typed = CtmWeightsTyped::<Cpu>::from_untyped(&w).unwrap();
        let obs: Vec<f32> = (0..batch * raw).map(|i| ((i * 3 % 7) as f32 - 3.0) * 0.2).collect();

        let mut act_b: Vec<f32> = (0..batch).flat_map(|_| w.start_activated.clone()).collect();
        let mut tr_b: Vec<f32> = (0..batch).flat_map(|_| w.start_trace.clone()).collect();
        // exit_strategy is None in small_cfg ⇒ all ticks run, no masking.
        let (preds_b, ticks_used) = ctm_forward_typed_batched::<Cpu>(&typed, &mut act_b, &mut tr_b, &obs, batch).unwrap();
        assert!(ticks_used.iter().all(|&t| t == cfg.iterations));

        for b in 0..batch {
            let mut a = w.start_activated.clone();
            let mut t = w.start_trace.clone();
            let (out, _) = ctm_forward_typed_with_cache::<Cpu>(
                &typed, &mut a, &mut t, &obs[b * raw..(b + 1) * raw],
            ).unwrap();
            for tick in 0..cfg.iterations {
                let pb = &preds_b[tick][b * cfg.out_dims..(b + 1) * cfg.out_dims];
                for j in 0..cfg.out_dims {
                    let exp = out.predictions[tick][j];
                    assert!((pb[j] - exp).abs() < 1e-4,
                        "pred[tick{tick}][b{b}][{j}]: {} vs {}", pb[j], exp);
                }
            }
        }
    }

    /// M1: the batched NLM forward-with-cache matches B per-sample calls
    /// bit-for-bit (the cache/backward groundwork for GPU training).
    #[test]
    fn cpu_nlm_forward_with_cache_batched_matches_scalar() {
        let cfg = small_cfg(); // shallow NLM (deep_nlms=false → stage2=None)
        let raw = 6usize;
        let batch = 4usize;
        let w = CtmWeights::new(cfg.clone(), raw);
        let typed = CtmWeightsTyped::<Cpu>::from_untyped(&w).unwrap();
        let (d, m) = (cfg.d_model, cfg.memory_length);

        let trace_b: Vec<f32> = (0..batch * d * m)
            .map(|i| (((i * 5 % 11) as f32) - 5.0) * 0.1)
            .collect();
        let trace_b_t = Tensor::<Cpu>::from_slice(&trace_b).unwrap();
        let (out_b, _cache) = nlm_forward_with_cache_batched::<Cpu>(
            &trace_b_t, &typed.nlm_stage1, typed.nlm_stage2.as_ref(), d, batch,
        ).unwrap();

        for b in 0..batch {
            let tr = &trace_b[b * d * m..(b + 1) * d * m];
            let tr_t = Tensor::<Cpu>::from_slice(tr).unwrap();
            let (out_s, _) = nlm_forward_with_cache::<Cpu>(
                &tr_t, &typed.nlm_stage1, typed.nlm_stage2.as_ref(), d,
            ).unwrap();
            let per = out_s.len();
            for j in 0..per {
                assert!((out_b[b * per + j] - out_s[j]).abs() < 1e-5,
                    "nlm[b{b}][{j}]: batched {} vs scalar {}", out_b[b * per + j], out_s[j]);
            }
        }
    }

    /// M1: the batched NLM backward matches B per-sample backwards — d_trace
    /// per-example and the summed weight/bias grads, bit-for-bit.
    #[test]
    fn cpu_nlm_backward_batched_matches_scalar() {
        let cfg = small_cfg(); // shallow NLM
        let (raw, batch) = (6usize, 4usize);
        let w = CtmWeights::new(cfg.clone(), raw);
        let typed = CtmWeightsTyped::<Cpu>::from_untyped(&w).unwrap();
        let (d, m) = (cfg.d_model, cfg.memory_length);
        let s1 = &typed.nlm_stage1;
        let out_half = s1.out_per / 2; // shallow final width per neuron

        let trace_b: Vec<f32> = (0..batch * d * m).map(|i| (((i * 5 % 11) as f32) - 5.0) * 0.1).collect();
        let trace_b_t = Tensor::<Cpu>::from_slice(&trace_b).unwrap();
        let (_o, cache_b) = nlm_forward_with_cache_batched::<Cpu>(&trace_b_t, s1, None, d, batch).unwrap();
        let d_act_b: Vec<f32> = (0..batch * d * out_half).map(|i| (((i * 3 % 7) as f32) - 3.0) * 0.05).collect();
        let d_act_b_t = Tensor::<Cpu>::from_slice(&d_act_b).unwrap();

        let mut dw_b = Tensor::<Cpu>::zeros(s1.weights.len()).unwrap();
        let mut db_b = Tensor::<Cpu>::zeros(s1.biases.len()).unwrap();
        let mut dtr_b = Tensor::<Cpu>::zeros(batch * d * m).unwrap();
        nlm_backward_batched::<Cpu>(&d_act_b_t, &cache_b, s1, None,
            &mut dw_b, &mut db_b, None, None, &mut dtr_b, batch).unwrap();

        // per-sample reference: sum grads, collect d_trace.
        let mut dw_s = Tensor::<Cpu>::zeros(s1.weights.len()).unwrap();
        let mut db_s = Tensor::<Cpu>::zeros(s1.biases.len()).unwrap();
        let mut dtr_s = vec![0.0f32; batch * d * m];
        for b in 0..batch {
            let tr = &trace_b[b * d * m..(b + 1) * d * m];
            let tr_t = Tensor::<Cpu>::from_slice(tr).unwrap();
            let (_o, cache_s) = nlm_forward_with_cache::<Cpu>(&tr_t, s1, None, d).unwrap();
            let da = &d_act_b[b * d * out_half..(b + 1) * d * out_half];
            let da_t = Tensor::<Cpu>::from_slice(da).unwrap();
            let mut dtrb = Tensor::<Cpu>::zeros(d * m).unwrap();
            nlm_backward_typed_helper::<Cpu>(&da_t, &cache_s, s1, None,
                &mut dw_s, &mut db_s, None, None, &mut dtrb).unwrap();
            dtr_s[b * d * m..(b + 1) * d * m].copy_from_slice(&dtrb.to_vec().unwrap());
        }

        let (dw_bv, dw_sv) = (dw_b.to_vec().unwrap(), dw_s.to_vec().unwrap());
        let (db_bv, db_sv) = (db_b.to_vec().unwrap(), db_s.to_vec().unwrap());
        let dtr_bv = dtr_b.to_vec().unwrap();
        for i in 0..dw_bv.len() { assert!((dw_bv[i] - dw_sv[i]).abs() < 1e-5, "dW[{i}]: {} vs {}", dw_bv[i], dw_sv[i]); }
        for i in 0..db_bv.len() { assert!((db_bv[i] - db_sv[i]).abs() < 1e-5, "db[{i}]"); }
        for i in 0..dtr_bv.len() { assert!((dtr_bv[i] - dtr_s[i]).abs() < 1e-5, "d_trace[{i}]: {} vs {}", dtr_bv[i], dtr_s[i]); }
    }

    /// M1 1c: the cached batched forward gives identical predictions to the
    /// plain batched forward (same math), and records K tick caches.
    #[test]
    fn cpu_ctm_forward_batched_with_cache_matches_plain() {
        let cfg = small_cfg(); // exit None → all ticks run; halt-mask is a no-op
        let (raw, batch) = (6usize, 3usize);
        let w = CtmWeights::new(cfg.clone(), raw);
        let typed = CtmWeightsTyped::<Cpu>::from_untyped(&w).unwrap();
        let obs: Vec<f32> = (0..batch * raw).map(|i| ((i * 3 % 7) as f32 - 3.0) * 0.2).collect();
        let mut a1: Vec<f32> = (0..batch).flat_map(|_| w.start_activated.clone()).collect();
        let mut t1: Vec<f32> = (0..batch).flat_map(|_| w.start_trace.clone()).collect();
        let (mut a2, mut t2) = (a1.clone(), t1.clone());
        let (p_plain, _) = ctm_forward_typed_batched::<Cpu>(&typed, &mut a1, &mut t1, &obs, batch).unwrap();
        let (p_cache, cache) = ctm_forward_typed_batched_with_cache::<Cpu>(&typed, &mut a2, &mut t2, &obs, batch).unwrap();
        assert_eq!(p_plain.len(), p_cache.len());
        for tick in 0..p_plain.len() {
            for j in 0..p_plain[tick].len() {
                assert!((p_plain[tick][j] - p_cache[tick][j]).abs() < 1e-5,
                    "pred[{tick}][{j}]: {} vs {}", p_plain[tick][j], p_cache[tick][j]);
            }
        }
        assert_eq!(cache.ticks.len(), cfg.iterations);
    }

    /// Adaptive-exit halt mask: with a Certainty exit, each example's output
    /// freezes at its halt tick (later ticks == halt-tick prediction) and
    /// ticks_used records where it stopped.
    #[test]
    fn cpu_ctm_forward_batched_halt_mask() {
        let mut cfg = small_cfg();
        cfg.iterations = 4;
        // Low threshold so at least some examples halt before the last tick.
        cfg.exit_strategy = crate::config::ExitStrategy::Certainty { threshold: 0.0 };
        let raw = 6usize;
        let batch = 3usize;
        let w = CtmWeights::new(cfg.clone(), raw);
        let typed = CtmWeightsTyped::<Cpu>::from_untyped(&w).unwrap();
        let obs: Vec<f32> = (0..batch * raw).map(|i| ((i * 5 % 7) as f32 - 3.0) * 0.2).collect();
        let mut act_b: Vec<f32> = (0..batch).flat_map(|_| w.start_activated.clone()).collect();
        let mut tr_b: Vec<f32> = (0..batch).flat_map(|_| w.start_trace.clone()).collect();
        let (preds, ticks_used) = ctm_forward_typed_batched::<Cpu>(&typed, &mut act_b, &mut tr_b, &obs, batch).unwrap();
        let od = cfg.out_dims;
        for b in 0..batch {
            let tu = ticks_used[b];
            assert!(tu >= 1 && tu <= cfg.iterations);
            // Post-halt ticks must equal the halt-tick prediction (frozen).
            if tu < cfg.iterations {
                let halt_pred = preds[tu - 1][b * od..b * od + od].to_vec();
                for tick in tu..cfg.iterations {
                    let later = &preds[tick][b * od..b * od + od];
                    for j in 0..od {
                        assert!((later[j] - halt_pred[j]).abs() < 1e-6,
                            "frozen pred mismatch b{b} tick{tick}");
                    }
                }
            }
        }
    }

    #[test]
    fn cpu_ctm_backward_typed_full_chain_flows_gradients() {
        use crate::weights::{CtmWeights, CtmGradientsTyped};
        use crate::synapse::UNetGradsTyped;

        let cfg = small_cfg();
        let raw_input_dim = 6;
        let w = CtmWeights::new(cfg.clone(), raw_input_dim);
        let typed = CtmWeightsTyped::<Cpu>::from_untyped(&w).unwrap();

        let obs: Vec<f32> = (0..raw_input_dim).map(|i| (i as f32 - 2.5) * 0.3).collect();
        let mut activated = w.start_activated.clone();
        let mut trace = w.start_trace.clone();

        let (out, cache) = ctm_forward_typed_with_cache::<Cpu>(
            &typed, &mut activated, &mut trace, &obs,
        ).expect("forward");

        // Hand-cooked d_predictions: ones at every tick.
        let d_preds: Vec<Vec<f32>> = out.predictions.iter()
            .map(|p| vec![1.0; p.len()])
            .collect();

        let mut grads = CtmGradientsTyped::<Cpu>::zeros(&typed).unwrap();
        let mut unet_grads = UNetGradsTyped::<Cpu>::zeros(&typed.synapse).unwrap();
        let mut d_obs = Tensor::<Cpu>::zeros(raw_input_dim).unwrap();
        ctm_backward_typed::<Cpu>(
            &typed, &cache, &d_preds,
            &mut grads, &mut unet_grads, &mut d_obs,
        ).expect("backward");

        // Every primary weight gradient must be non-zero (the chain
        // succeeded in propagating gradient to that weight).
        // Note: q_proj_w is intentionally NOT probed — with n_tokens=1
        // (single-token KV) the softmax output is trivially [1.0]
        // and ∂attn/∂Q = 0, so q_proj sees zero gradient. Multi-token
        // tests will exercise the Q path.
        let probes = [
            ("out_proj_w", &grads.out_proj_w),
            ("kv_proj_w", &grads.kv_proj_w),
            ("mha_in_w", &grads.mha_in_w),
            ("mha_out_w", &grads.mha_out_w),
            ("nlm_s1_w", &grads.nlm_s1_w),
        ];
        for (name, t) in probes {
            let v = t.to_vec().unwrap();
            assert!(v.iter().any(|&x| x.abs() > 1e-6),
                "{} all zero — backward did not flow into this weight", name);
        }
        // Synapse first projection grad should also be non-zero.
        let dw_first = unet_grads.first.d_w.to_vec().unwrap();
        assert!(dw_first.iter().any(|&x| x.abs() > 1e-6),
            "unet_grads.first.d_w all zero");
        // d_obs should be non-zero (gradient flowed all the way back).
        let do_h = d_obs.to_vec().unwrap();
        assert!(do_h.iter().any(|&x| x.abs() > 1e-6),
            "d_obs all zero — kv_proj backward did not flow");
    }

    /// M1 increment 2 — THE parity rail: the batched CTM backward's grads
    /// (batch-summed) and d_obs match B per-sample ctm_backward_typed calls,
    /// bit-for-bit. (kv_ln d_gamma/d_beta skipped — per-sample overwrites them;
    /// the batched sum is the correct multi-example training grad. q_proj
    /// skipped — zero with single-token KV.)
    #[test]
    fn cpu_ctm_backward_typed_batched_matches_scalar() {
        use crate::weights::CtmGradientsTyped;
        use crate::synapse::UNetGradsTyped;
        let cfg = small_cfg();
        let (raw, batch) = (6usize, 3usize);
        let w = CtmWeights::new(cfg.clone(), raw);
        let typed = CtmWeightsTyped::<Cpu>::from_untyped(&w).unwrap();
        let obs: Vec<f32> = (0..batch * raw).map(|i| ((i * 3 % 7) as f32 - 3.0) * 0.2).collect();

        // ── batched forward+backward ──
        let mut a: Vec<f32> = (0..batch).flat_map(|_| w.start_activated.clone()).collect();
        let mut t: Vec<f32> = (0..batch).flat_map(|_| w.start_trace.clone()).collect();
        let (preds_b, cache_b) = ctm_forward_typed_batched_with_cache::<Cpu>(&typed, &mut a, &mut t, &obs, batch).unwrap();
        let d_preds_b: Vec<Vec<f32>> = preds_b.iter().map(|p| vec![1.0; p.len()]).collect();
        let mut g_b = CtmGradientsTyped::<Cpu>::zeros(&typed).unwrap();
        let mut ug_b = UNetGradsTyped::<Cpu>::zeros(&typed.synapse).unwrap();
        let mut dobs_b = Tensor::<Cpu>::zeros(batch * raw).unwrap();
        ctm_backward_typed_batched::<Cpu>(&typed, &cache_b, &d_preds_b, &mut g_b, &mut ug_b, &mut dobs_b).unwrap();

        // ── per-sample reference (grads accumulate across B calls) ──
        let mut g_s = CtmGradientsTyped::<Cpu>::zeros(&typed).unwrap();
        let mut ug_s = UNetGradsTyped::<Cpu>::zeros(&typed.synapse).unwrap();
        let mut dobs_s = vec![0.0f32; batch * raw];
        for b in 0..batch {
            let ob = &obs[b * raw..(b + 1) * raw];
            let mut a1 = w.start_activated.clone();
            let mut t1 = w.start_trace.clone();
            let (out, cache) = ctm_forward_typed_with_cache::<Cpu>(&typed, &mut a1, &mut t1, ob).unwrap();
            let d_preds: Vec<Vec<f32>> = out.predictions.iter().map(|p| vec![1.0; p.len()]).collect();
            let mut dob = Tensor::<Cpu>::zeros(raw).unwrap();
            ctm_backward_typed::<Cpu>(&typed, &cache, &d_preds, &mut g_s, &mut ug_s, &mut dob).unwrap();
            dobs_s[b * raw..(b + 1) * raw].copy_from_slice(&dob.to_vec().unwrap());
        }

        let cmp = |name: &str, a: &Tensor<Cpu>, b: &Tensor<Cpu>| {
            let (av, bv) = (a.to_vec().unwrap(), b.to_vec().unwrap());
            for i in 0..av.len() {
                assert!((av[i] - bv[i]).abs() < 1e-4, "{name}[{i}]: batched {} vs scalar {}", av[i], bv[i]);
            }
        };
        cmp("out_proj_w", &g_b.out_proj_w, &g_s.out_proj_w);
        cmp("kv_proj_w", &g_b.kv_proj_w, &g_s.kv_proj_w);
        cmp("mha_in_w", &g_b.mha_in_w, &g_s.mha_in_w);
        cmp("mha_out_w", &g_b.mha_out_w, &g_s.mha_out_w);
        cmp("nlm_s1_w", &g_b.nlm_s1_w, &g_s.nlm_s1_w);
        cmp("unet_first_dw", &ug_b.first.d_w, &ug_s.first.d_w);
        let dob_bv = dobs_b.to_vec().unwrap();
        for i in 0..dob_bv.len() {
            assert!((dob_bv[i] - dobs_s[i]).abs() < 1e-4, "d_obs[{i}]: {} vs {}", dob_bv[i], dobs_s[i]);
        }
    }

    /// Increment 4b prereq: the batched from-d_activated backward (the entry
    /// the regional cascade uses — gradient enters via each region's output
    /// activation, not predictions) must match the per-sample reference.
    #[test]
    fn cpu_ctm_backward_from_d_activated_batched_matches_scalar() {
        use crate::weights::CtmGradientsTyped;
        use crate::synapse::UNetGradsTyped;
        let cfg = small_cfg();
        let (raw, batch) = (6usize, 3usize);
        let w = CtmWeights::new(cfg.clone(), raw);
        let typed = CtmWeightsTyped::<Cpu>::from_untyped(&w).unwrap();
        let d = cfg.d_model;
        let obs: Vec<f32> = (0..batch * raw).map(|i| ((i * 5 % 11) as f32 - 5.0) * 0.15).collect();
        // Seed: a distinct d_activated per example.
        let d_act: Vec<f32> = (0..batch * d).map(|i| ((i * 7 % 13) as f32 - 6.0) * 0.1).collect();

        // ── batched ──
        let mut a: Vec<f32> = (0..batch).flat_map(|_| w.start_activated.clone()).collect();
        let mut t: Vec<f32> = (0..batch).flat_map(|_| w.start_trace.clone()).collect();
        let (_p, cache_b) = ctm_forward_typed_batched_with_cache::<Cpu>(&typed, &mut a, &mut t, &obs, batch).unwrap();
        let mut g_b = CtmGradientsTyped::<Cpu>::zeros(&typed).unwrap();
        let mut ug_b = UNetGradsTyped::<Cpu>::zeros(&typed.synapse).unwrap();
        let mut dobs_b = Tensor::<Cpu>::zeros(batch * raw).unwrap();
        ctm_backward_from_d_activated_batched::<Cpu>(&typed, &cache_b, &d_act, &mut g_b, &mut ug_b, &mut dobs_b).unwrap();

        // ── per-sample reference ──
        let mut g_s = CtmGradientsTyped::<Cpu>::zeros(&typed).unwrap();
        let mut ug_s = UNetGradsTyped::<Cpu>::zeros(&typed.synapse).unwrap();
        let mut dobs_s = vec![0.0f32; batch * raw];
        for b in 0..batch {
            let ob = &obs[b * raw..(b + 1) * raw];
            let mut a1 = w.start_activated.clone();
            let mut t1 = w.start_trace.clone();
            let (_o, cache) = ctm_forward_typed_with_cache::<Cpu>(&typed, &mut a1, &mut t1, ob).unwrap();
            let seed = Tensor::<Cpu>::from_slice(&d_act[b * d..(b + 1) * d]).unwrap();
            let mut dob = Tensor::<Cpu>::zeros(raw).unwrap();
            ctm_backward_from_d_activated::<Cpu>(&typed, &cache, &seed, &mut g_s, &mut ug_s, &mut dob).unwrap();
            dobs_s[b * raw..(b + 1) * raw].copy_from_slice(&dob.to_vec().unwrap());
        }

        let cmp = |name: &str, a: &Tensor<Cpu>, b: &Tensor<Cpu>| {
            let (av, bv) = (a.to_vec().unwrap(), b.to_vec().unwrap());
            for i in 0..av.len() {
                assert!((av[i] - bv[i]).abs() < 1e-4, "{name}[{i}]: batched {} vs scalar {}", av[i], bv[i]);
            }
        };
        cmp("kv_proj_w", &g_b.kv_proj_w, &g_s.kv_proj_w);
        cmp("mha_in_w", &g_b.mha_in_w, &g_s.mha_in_w);
        cmp("mha_out_w", &g_b.mha_out_w, &g_s.mha_out_w);
        cmp("nlm_s1_w", &g_b.nlm_s1_w, &g_s.nlm_s1_w);
        cmp("unet_first_dw", &ug_b.first.d_w, &ug_s.first.d_w);
        let dob_bv = dobs_b.to_vec().unwrap();
        for i in 0..dob_bv.len() {
            assert!((dob_bv[i] - dobs_s[i]).abs() < 1e-4, "d_obs[{i}]: {} vs {}", dob_bv[i], dobs_s[i]);
        }
    }

    /// Finite-difference gradcheck for the typed CTM backward.
    ///
    /// The existing `cpu_ctm_backward_typed_full_chain_flows_gradients`
    /// only checks gradients are *non-zero* (a smoke test). This is the
    /// numerical check the crate was missing: with `d_preds = ones` at
    /// every tick the loss is the smooth scalar `L = Σ_{tick,i}
    /// predictions[tick][i]`, so `∂L/∂w` from `ctm_backward_typed` must
    /// match central finite differences of the forward.
    ///
    /// Limitation (same shape as the BLT lesson): the typed forward is
    /// single-token, so the softmax is trivially `[1.0]` and the
    /// attention-score / Q path carries ~zero gradient — this gradcheck
    /// validates synapse, NLM, sync, output_proj, and the K/V + kv_proj
    /// projections, but NOT the multi-token attention score path. A
    /// multi-token typed forward is needed to close that gap.
    ///
    /// STATUS 2026-06-10: PASSES. Found and fixed four bugs in the typed
    /// backward: (1) sync_out reverse used the pre-tick activated instead
    /// of post-tick; (2) CPU `glu_bwd` dispatched the flat GLU instead of
    /// the per-neuron variant, scrambling NLM grads across neurons; (3)
    /// the cross-tick trace gradient `d_trace_old` was discarded; (4) the
    /// sync accumulator recurrence (`r·alpha_prev`) was dropped in
    /// `sync_update_reverse_host`. With all four fixed, every probed weight
    /// matches finite differences within tolerance (small attention grads
    /// sit at the FD floor — see ABS_FLOOR).
    #[test]
    fn cpu_ctm_backward_typed_matches_finite_difference() {
        typed_fd(crate::SyncNorm::Linear);
        typed_fd(crate::SyncNorm::LegacySqrt);
    }
    fn typed_fd(norm: crate::SyncNorm) {
        use crate::weights::{CtmWeights, CtmGradientsTyped};
        use crate::synapse::UNetGradsTyped;

        let mut cfg = small_cfg();
        cfg.sync_norm = norm;
        let raw_input_dim = 6;
        let w = CtmWeights::new(cfg.clone(), raw_input_dim);
        let obs: Vec<f32> = (0..raw_input_dim).map(|i| (i as f32 - 2.5) * 0.3).collect();

        // L = sum of all per-tick predictions  ⇒  d_preds = ones.
        // Summed in f64 so the reduction itself adds no FD noise.
        let loss_of = |w: &CtmWeights| -> f64 {
            let typed = CtmWeightsTyped::<Cpu>::from_untyped(w).unwrap();
            let mut activated = w.start_activated.clone();
            let mut trace = w.start_trace.clone();
            let (out, _) = ctm_forward_typed_with_cache::<Cpu>(
                &typed, &mut activated, &mut trace, &obs,
            ).expect("forward");
            out.predictions.iter().flat_map(|p| p.iter()).map(|&x| x as f64).sum::<f64>()
        };

        // Analytic grads at the base point.
        let typed = CtmWeightsTyped::<Cpu>::from_untyped(&w).unwrap();
        let mut activated = w.start_activated.clone();
        let mut trace = w.start_trace.clone();
        let (out, cache) = ctm_forward_typed_with_cache::<Cpu>(
            &typed, &mut activated, &mut trace, &obs,
        ).expect("forward");
        let d_preds: Vec<Vec<f32>> =
            out.predictions.iter().map(|p| vec![1.0; p.len()]).collect();
        let mut grads = CtmGradientsTyped::<Cpu>::zeros(&typed).unwrap();
        let mut unet_grads = UNetGradsTyped::<Cpu>::zeros(&typed.synapse).unwrap();
        let mut d_obs = Tensor::<Cpu>::zeros(raw_input_dim).unwrap();
        ctm_backward_typed::<Cpu>(
            &typed, &cache, &d_preds, &mut grads, &mut unet_grads, &mut d_obs,
        ).expect("backward");

        // EPS = 3e-3, not 1e-3: measured on mha_out_w[16] (|g| ≈ 5e-4) the
        // central difference at 1e-3 / 3e-4 / 1e-4 scatters (2.2e-4, 4.1e-4,
        // -3.7e-4) around the analytic 4.3e-4 — f32 forward rounding — while
        // at 3e-3 it lands within 1–3%. Curvature at 3e-3 is negligible here.
        const EPS: f32 = 3e-3;
        const TOL: f32 = 2e-2;
        // Central-difference floor: at EPS=1e-3 with loss ~O(1) and f32 ULP
        // ~1.2e-7 the absolute FD noise is ~|L|·ulp/(2·EPS) ≈ 1e-4. Small-
        // magnitude grads (the ~1e-3 attention weights) hit that floor and
        // show 3-5% relative error that is pure noise, not a backward bug.
        // A key passes if EITHER the relative error is within TOL OR the
        // absolute difference is below the FD floor. (Real backward bugs
        // were 30-190% on grads ≥1e-2 — abs diffs far above this floor.)
        const ABS_FLOOR: f32 = 3e-4;

        // (name, analytic grad host vec, mutable access to the weight Vec)
        // We FD a few interior indices per weight group. q_proj is skipped
        // (single-token ⇒ zero grad, documented above).
        let probes: &[(&str, Vec<f32>, fn(&mut CtmWeights) -> &mut Vec<f32>)] = &[
            ("mha_in_w",   grads.mha_in_w.to_vec().unwrap(),   |w| &mut w.mha_in_proj.weight),
            ("mha_out_w",  grads.mha_out_w.to_vec().unwrap(),  |w| &mut w.mha_out_proj.weight),
            ("nlm_s1_w",   grads.nlm_s1_w.to_vec().unwrap(),   |w| &mut w.nlm_stage1.weights),
            ("out_proj_w", grads.out_proj_w.to_vec().unwrap(), |w| &mut w.output_proj.weight),
            ("kv_proj_w",  grads.kv_proj_w.to_vec().unwrap(),  |w| &mut w.kv_proj.weight),
        ];

        let mut failures: Vec<String> = Vec::new();
        for (name, analytic, accessor) in probes {
            let n = analytic.len();
            // Sample up to 4 indices spread across the buffer.
            let idxs: Vec<usize> = (0..4).map(|j| (j * n / 4).min(n - 1)).collect();
            for &idx in &idxs {
                let mut wp = w.clone();
                let orig = accessor(&mut wp)[idx];
                accessor(&mut wp)[idx] = orig + EPS;
                let lp = loss_of(&wp);
                accessor(&mut wp)[idx] = orig - EPS;
                let lm = loss_of(&wp);
                // The perturbation actually applied (f32 rounding of orig±EPS).
                let h = ((orig + EPS) as f64 - (orig - EPS) as f64) as f64;
                let fd = ((lp - lm) / h) as f32;
                let a = analytic[idx];
                let abs_diff = (fd - a).abs();
                let denom = fd.abs().max(a.abs()).max(1e-4);
                let rel = abs_diff / denom;
                eprintln!(
                    "ctm-gradcheck[{norm:?}]: {name}[{idx}] analytic={a:+.6e} fd={fd:+.6e} rel={rel:.3e} abs={abs_diff:.3e}"
                );
                if rel > TOL && abs_diff > ABS_FLOOR {
                    failures.push(format!(
                        "{name}[{idx}]: analytic={a:+e} fd={fd:+e} rel={rel:.3e} abs={abs_diff:.3e}"
                    ));
                }
            }
        }
        assert!(
            failures.is_empty(),
            "CTM typed backward disagrees with finite differences:\n  {}",
            failures.join("\n  "),
        );
    }

    #[test]
    fn cpu_mha_backward_smoke() {
        // Build mha_in_proj (d_input → 3*d_input) and mha_out_proj (d_input → d_input).
        // d_input=4, n_heads=2, d_head=2. n_tokens=2.
        let d_input = 4;
        let n_heads = 2;
        let n_tokens = 2;

        // Random-ish weights using deterministic init.
        let in_w: Vec<f32> = (0..3 * d_input * d_input).map(|i| (i as f32 - 24.0) * 0.05).collect();
        let in_b = vec![0.0f32; 3 * d_input];
        let in_proj = tensor_typed::Linear::<Cpu>::from_host(
            &in_w, &in_b, d_input, 3 * d_input,
        ).unwrap();
        let out_w: Vec<f32> = (0..d_input * d_input).map(|i| (i as f32 - 8.0) * 0.1).collect();
        let out_b = vec![0.0f32; d_input];
        let out_proj = tensor_typed::Linear::<Cpu>::from_host(
            &out_w, &out_b, d_input, d_input,
        ).unwrap();

        let q_in: Vec<f32> = (0..d_input).map(|i| (i as f32 + 1.0) * 0.2).collect();
        let kv: Vec<f32> = (0..n_tokens * d_input).map(|i| (i as f32 - 4.0) * 0.15).collect();

        let (out, cache) = multihead_attention_with_cache_typed::<Cpu>(
            &q_in, &kv, n_tokens, d_input, n_heads, &in_proj, &out_proj, None,
        ).unwrap();
        assert_eq!(out.len(), d_input);

        // Run backward with a hand-cooked d_out.
        let d_out_h = vec![1.0, 0.5, -0.5, -1.0];
        let d_out_t = Tensor::<Cpu>::from_slice(&d_out_h).unwrap();
        let mut d_in_w = Tensor::<Cpu>::zeros(in_w.len()).unwrap();
        let mut d_in_b = Tensor::<Cpu>::zeros(in_b.len()).unwrap();
        let mut d_out_w_t = Tensor::<Cpu>::zeros(out_w.len()).unwrap();
        let mut d_out_b_t = Tensor::<Cpu>::zeros(out_b.len()).unwrap();
        let (d_q_in, d_kv_tokens) = multihead_attention_backward_typed::<Cpu>(
            &d_out_t, &cache, n_tokens, d_input, n_heads,
            &in_proj, &out_proj,
            &mut d_in_w, &mut d_in_b, &mut d_out_w_t, &mut d_out_b_t, None,
        ).unwrap();

        // Sanity: d_q_in should be non-zero (gradient flowed through Q path).
        assert!(d_q_in.iter().any(|&v| v.abs() > 1e-6),
            "d_q_in all zero — Q backward did not flow");
        // d_kv_tokens should have an entry per token, each non-zero overall.
        assert_eq!(d_kv_tokens.len(), n_tokens);
        for (t, dt) in d_kv_tokens.iter().enumerate() {
            assert!(dt.iter().any(|&v| v.abs() > 1e-6),
                "d_kv_tokens[{}] all zero — K/V backward did not flow", t);
        }
        // in_proj.d_W must have non-zero entries (accumulated from Q + K + V calls).
        let dw = d_in_w.to_vec().unwrap();
        assert!(dw.iter().any(|&v| v.abs() > 1e-6),
            "d_in_w all zero — in_proj weight grad did not accumulate");
    }

    #[test]
    fn cpu_trace_shift_adjoint_redistributes_gradient() {
        // 2 neurons, memory_length=3. d_trace_new = [10,20,30, 100,200,300].
        // For neuron 0:
        //   d_pre_act[0] = d_trace_new[2] = 30
        //   d_trace_old[0] = 0 (oldest entry discarded)
        //   d_trace_old[1] = d_trace_new[0] = 10
        //   d_trace_old[2] = d_trace_new[1] = 20
        // Symmetric for neuron 1.
        let d_trace_new = vec![10.0, 20.0, 30.0, 100.0, 200.0, 300.0];
        let mut d_pre_act = vec![0.0f32; 2];
        let mut d_trace_old = vec![0.0f32; 6];
        trace_shift_adjoint_host(&d_trace_new, &mut d_pre_act, &mut d_trace_old, 2, 3);
        assert_eq!(d_pre_act, vec![30.0, 300.0]);
        assert_eq!(d_trace_old, vec![0.0, 10.0, 20.0, 0.0, 100.0, 200.0]);
    }

    #[test]
    fn cpu_sync_batched_matches_scalar() {
        let (batch, d_model) = (3usize, 4usize);
        let left = vec![0usize, 1];
        let right = vec![2usize, 3];
        let n = left.len();
        let r = vec![0.5f32, 0.7];
        let activated: Vec<f32> = (0..batch * d_model)
            .map(|i| ((i * 3 % 5) as f32 - 2.0) * 0.4 + 0.1).collect();

        // Batched: init + one update.
        let mut alpha_b = Vec::new();
        let mut beta_b = Vec::new();
        sync_init_batched(&activated, &left, &right, &mut alpha_b, &mut beta_b, batch, d_model);
        let sync_b = sync_update_batched(&activated, &left, &right, &mut alpha_b, &mut beta_b, &r, batch, d_model, SyncNorm::LegacySqrt);

        // Scalar per example.
        for b in 0..batch {
            let act_b = &activated[b * d_model..(b + 1) * d_model];
            let mut a = Vec::new();
            let mut be = Vec::new();
            sync_init(act_b, &left, &right, &mut a, &mut be);
            let s = sync_update(act_b, &left, &right, &mut a, &mut be, &r, SyncNorm::LegacySqrt);
            for i in 0..n {
                assert!((sync_b[b * n + i] - s[i]).abs() < 1e-5, "sync[{b}][{i}]");
                assert!((alpha_b[b * n + i] - a[i]).abs() < 1e-5, "alpha[{b}][{i}]");
            }
        }

        // Batched reverse vs scalar reverse.
        let d_sync: Vec<f32> = (0..batch * n).map(|i| (i as f32 - 2.0) * 0.3).collect();
        let mut d_act_b = vec![0.0f32; batch * d_model];
        let mut carry_b = vec![0.0f32; batch * n];
        sync_update_reverse_host_batched(&d_sync, &activated, &alpha_b, &beta_b, &r,
            &left, &right, &mut d_act_b, &mut carry_b, batch, d_model, SyncNorm::LegacySqrt);
        for b in 0..batch {
            let act_b = &activated[b * d_model..(b + 1) * d_model];
            let mut da = vec![0.0f32; d_model];
            let mut carry = vec![0.0f32; n];
            sync_update_reverse_host(&d_sync[b * n..(b + 1) * n], act_b,
                &alpha_b[b * n..(b + 1) * n], &beta_b[b * n..(b + 1) * n], &r,
                &left, &right, &mut da, &mut carry, SyncNorm::LegacySqrt);
            for j in 0..d_model {
                assert!((d_act_b[b * d_model + j] - da[j]).abs() < 1e-5, "d_act[{b}][{j}]");
            }
        }
    }

    #[test]
    fn cpu_sync_update_reverse_accumulates_into_activated() {
        // 4 neurons, 2 sync pairs.
        // alpha = [1.0, 2.0], beta = [4.0, 4.0]  → sqrt(beta) = 2.
        // left = [0, 1], right = [2, 3].
        // d_sync = [4.0, 8.0] →
        //   d_alpha[0] = 4.0/2 = 2.0
        //   d_alpha[1] = 8.0/2 = 4.0
        // For activated = [1, 1, 5, 5]:
        //   d_activated[0] += 2.0 * 5 = 10
        //   d_activated[2] += 2.0 * 1 = 2
        //   d_activated[1] += 4.0 * 5 = 20
        //   d_activated[3] += 4.0 * 1 = 4
        let d_sync = vec![4.0, 8.0];
        let activated = vec![1.0, 1.0, 5.0, 5.0];
        let alpha = vec![1.0, 2.0];
        let beta = vec![4.0, 4.0];
        let left = vec![0, 1];
        let right = vec![2, 3];
        let mut d_activated = vec![0.0f32; 4];
        // Single-tick: zero d_alpha carry ⇒ no recurrence term, output is
        // purely this tick's product backward (r is unused when carry=0).
        let r = vec![0.5f32, 0.5];
        let mut d_alpha_carry = vec![0.0f32; 2];
        sync_update_reverse_host(&d_sync, &activated, &alpha, &beta,
            &r, &left, &right, &mut d_activated, &mut d_alpha_carry, SyncNorm::LegacySqrt);
        assert!((d_activated[0] - 10.0).abs() < 1e-5);
        assert!((d_activated[1] - 20.0).abs() < 1e-5);
        assert!((d_activated[2] - 2.0).abs() < 1e-5);
        assert!((d_activated[3] - 4.0).abs() < 1e-5);
    }

    #[test]
    fn cpu_nlm_backward_smoke_shallow() {
        // Shallow NLM: 4 neurons, in_per=4, out_per=2 (so post-GLU = 1 per neuron).
        // Build a SuperLinear, run forward-with-cache, backward.
        // Verifies wiring: d_W and d_b accumulate, d_trace overwrites,
        // shapes line up.
        let n = 4; let in_per = 4; let out_per = 2;
        let weights: Vec<f32> = (0..n * out_per * in_per).map(|i| (i as f32) * 0.1).collect();
        let biases = vec![0.0f32; n * out_per];
        let stage1 = tensor_typed::SuperLinear::<Cpu>::from_host(
            &weights, &biases, n, in_per, out_per,
        ).unwrap();

        let trace: Vec<f32> = (0..n * in_per).map(|i| (i as f32 + 1.0) * 0.05).collect();
        let trace_t = Tensor::<Cpu>::from_slice(&trace).unwrap();

        let (output, cache) = nlm_forward_with_cache::<Cpu>(
            &trace_t, &stage1, None, n,
        ).unwrap();
        assert_eq!(output.len(), n * (out_per / 2));

        let d_activated = Tensor::<Cpu>::from_slice(&vec![1.0; n * (out_per / 2)]).unwrap();
        let mut d_w1 = Tensor::<Cpu>::zeros(n * out_per * in_per).unwrap();
        let mut d_b1 = Tensor::<Cpu>::zeros(n * out_per).unwrap();
        let mut d_trace = Tensor::<Cpu>::zeros(n * in_per).unwrap();
        nlm_backward_typed_helper::<Cpu>(
            &d_activated, &cache, &stage1, None,
            &mut d_w1, &mut d_b1, None, None,
            &mut d_trace,
        ).expect("nlm backward");

        // Sanity: d_trace must have non-zero entries (gradient flowed).
        let dt = d_trace.to_vec().unwrap();
        assert!(dt.iter().any(|&v| v.abs() > 1e-6),
            "d_trace all zero — backward did not flow");
        // d_W1 must have non-zero entries (outer product accumulation).
        let dw = d_w1.to_vec().unwrap();
        assert!(dw.iter().any(|&v| v.abs() > 1e-6),
            "d_W1 all zero — outer product accumulation failed");
    }

    /// NLM backward (per-neuron GLU) must agree between CPU and ROCm.
    /// Regression: the ROCm `glu_bwd` used MIOpen's whole-buffer GLU, so
    /// with more than one neuron the GPU paired the wrong values and gates.
    #[cfg(feature = "rocm")]
    #[test]
    fn cpu_and_rocm_typed_nlm_backward_match() {
        fn run<D: TensorDevice>(w: &CtmWeights) -> Result<(Vec<f32>, Vec<f32>), BackendError> {
            let typed = CtmWeightsTyped::<D>::from_untyped(w)?;
            let s1 = &typed.nlm_stage1;
            let s2 = typed.nlm_stage2.as_ref();
            let n = s1.n_neurons;
            let trace: Vec<f32> = (0..n * s1.in_per).map(|i| ((i as f32) * 0.13).sin()).collect();
            let trace_t = Tensor::<D>::from_slice(&trace)?;
            let (out, cache) = nlm_forward_with_cache(&trace_t, s1, s2, n)?;
            let d_act: Vec<f32> = (0..out.len()).map(|i| ((i as f32) * 0.29).cos()).collect();
            let d_act_t = Tensor::<D>::from_slice(&d_act)?;
            let mut dw1 = Tensor::<D>::zeros(n * s1.in_per * s1.out_per)?;
            let mut db1 = Tensor::<D>::zeros(n * s1.out_per)?;
            let (mut dw2, mut db2) = match s2 {
                Some(s2) => (Some(Tensor::<D>::zeros(n * s2.in_per * s2.out_per)?),
                             Some(Tensor::<D>::zeros(n * s2.out_per)?)),
                None => (None, None),
            };
            let mut d_trace = Tensor::<D>::zeros(n * s1.in_per)?;
            nlm_backward_typed_helper(&d_act_t, &cache, s1, s2, &mut dw1, &mut db1,
                dw2.as_mut(), db2.as_mut(), &mut d_trace)?;
            Ok((d_trace.to_vec()?, dw1.to_vec()?))
        }
        let cfg = small_cfg();
        let w = CtmWeights::new(cfg, 6);
        let (cpu_dt, cpu_dw) = run::<Cpu>(&w).unwrap();
        let (rocm_dt, rocm_dw) = match run::<Rocm>(&w) {
            Ok(v) => v,
            Err(BackendError::Runtime(msg)) if msg.contains("hipMalloc") => return,
            Err(BackendError::Unsupported { .. }) => return,
            Err(e) => panic!("rocm nlm backward failed: {:?}", e),
        };
        for (name, a, b) in [("d_trace", &cpu_dt, &rocm_dt), ("d_w1", &cpu_dw, &rocm_dw)] {
            assert_eq!(a.len(), b.len());
            for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
                assert!((x - y).abs() < 1e-3 * (1.0 + x.abs()),
                    "{name}[{i}] CPU vs Rocm disagree: cpu={x} rocm={y}");
            }
        }
    }

    #[cfg(feature = "rocm")]
    #[test]
    fn cpu_and_rocm_typed_ctm_forward_match() {
        let cfg = small_cfg();
        let raw_input_dim = 6;
        let w = CtmWeights::new(cfg.clone(), raw_input_dim);

        let obs: Vec<f32> = (0..raw_input_dim).map(|i| (i as f32 - 2.5) * 0.3).collect();

        // Cpu typed.
        let cpu_typed = CtmWeightsTyped::<Cpu>::from_untyped(&w).unwrap();
        let mut a_cpu = w.start_activated.clone();
        let mut t_cpu = w.start_trace.clone();
        let cpu_out = ctm_forward_typed::<Cpu>(
            &cpu_typed, &mut a_cpu, &mut t_cpu, &obs,
        ).unwrap();

        // Rocm typed.
        let rocm_typed = match CtmWeightsTyped::<Rocm>::from_untyped(&w) {
            Ok(t) => t,
            Err(BackendError::Runtime(msg)) if msg.contains("hipMalloc") => return,
            Err(e) => panic!("rocm CtmWeightsTyped build failed: {:?}", e),
        };
        let mut a_rocm = w.start_activated.clone();
        let mut t_rocm = w.start_trace.clone();
        let rocm_out = match ctm_forward_typed::<Rocm>(
            &rocm_typed, &mut a_rocm, &mut t_rocm, &obs,
        ) {
            Ok(o) => o,
            Err(BackendError::Runtime(msg)) if msg.contains("hipMalloc") => return,
            Err(BackendError::Unsupported { .. }) => return,
            Err(e) => panic!("rocm typed forward failed: {:?}", e),
        };

        for (tick, (a, b)) in cpu_out.predictions.iter()
            .zip(&rocm_out.predictions).enumerate()
        {
            for (i, (x, y)) in a.iter().zip(b).enumerate() {
                assert!((x - y).abs() < 1e-2,
                    "tick {} pred[{}] CPU vs Rocm disagree: cpu={} rocm={}",
                    tick, i, x, y);
            }
        }
    }

    /// Multi-token config: no sink (multi-token refuses one), 3 ticks so the
    /// query path (tick t's attention → activated → tick t+1's query) is live.
    fn tokens_cfg() -> CtmConfig {
        CtmConfig { iterations: 3, attn_sink: crate::AttnSink::Off, ..small_cfg() }
    }

    fn tokens_loss(typed: &CtmWeightsTyped<Cpu>, w: &CtmWeights, obs: &[f32], batch: usize, n_tok: usize, r: &[f32]) -> f32 {
        let mut a: Vec<f32> = (0..batch).flat_map(|_| w.start_activated.clone()).collect();
        let mut t: Vec<f32> = (0..batch).flat_map(|_| w.start_trace.clone()).collect();
        let (preds, _) = ctm_forward_typed_batched_with_cache_tokens::<Cpu>(typed, &mut a, &mut t, obs, batch, n_tok).unwrap();
        preds.iter().flatten().zip(r).map(|(p, q)| p * q).sum()
    }

    /// n identical tokens: the softmax is uniform over identical V, so the
    /// attention output (and every prediction) equals the single-token path.
    #[test]
    fn cpu_batched_tokens_identical_tokens_match_single_token() {
        let cfg = tokens_cfg();
        let (raw, batch, n_tok) = (6usize, 3usize, 5usize);
        let w = CtmWeights::new(cfg, raw);
        let typed = CtmWeightsTyped::<Cpu>::from_untyped(&w).unwrap();
        let obs1: Vec<f32> = (0..batch * raw).map(|i| ((i * 3 % 7) as f32 - 3.0) * 0.2).collect();
        let obsn: Vec<f32> = (0..batch).flat_map(|b| (0..n_tok).flat_map(move |_| (0..raw).map(move |j| ((((b * raw + j) * 3) % 7) as f32 - 3.0) * 0.2))).collect();
        let start = |w: &CtmWeights| ((0..batch).flat_map(|_| w.start_activated.clone()).collect::<Vec<f32>>(), (0..batch).flat_map(|_| w.start_trace.clone()).collect::<Vec<f32>>());
        let (mut a1, mut t1) = start(&w);
        let (p1, _) = ctm_forward_typed_batched_with_cache::<Cpu>(&typed, &mut a1, &mut t1, &obs1, batch).unwrap();
        let (mut an, mut tn) = start(&w);
        let (pn, cn) = ctm_forward_typed_batched_with_cache_tokens::<Cpu>(&typed, &mut an, &mut tn, &obsn, batch, n_tok).unwrap();
        assert!(cn.ticks[0].mha.multi.is_some());
        for (x, y) in p1.iter().flatten().zip(pn.iter().flatten()) { assert!((x - y).abs() < 1e-5, "{x} vs {y}"); }
    }

    /// Finite-difference gradcheck of the multi-token batched backward:
    /// L = Σ_ticks Σ preds · R. Checks d_obs over every token (through K, V,
    /// the softmax, kv LayerNorm and kv_proj, and — with 3 ticks — the query
    /// path via activated) and the q_proj weights directly.
    #[test]
    fn cpu_batched_tokens_backward_matches_finite_differences() {
        use crate::weights::CtmGradientsTyped;
        use crate::synapse::UNetGradsTyped;
        let cfg = tokens_cfg();
        let (raw, batch, n_tok) = (6usize, 2usize, 4usize);
        let mut w = CtmWeights::new(cfg.clone(), raw);
        let typed = CtmWeightsTyped::<Cpu>::from_untyped(&w).unwrap();
        let obs: Vec<f32> = (0..batch * n_tok * raw).map(|i| (((i * 7) % 13) as f32 - 6.0) * 0.15).collect();
        let r: Vec<f32> = (0..cfg.iterations * batch * cfg.out_dims).map(|i| (((i * 5) % 9) as f32 - 4.0) * 0.25).collect();

        let mut a: Vec<f32> = (0..batch).flat_map(|_| w.start_activated.clone()).collect();
        let mut t: Vec<f32> = (0..batch).flat_map(|_| w.start_trace.clone()).collect();
        let (preds, cache) = ctm_forward_typed_batched_with_cache_tokens::<Cpu>(&typed, &mut a, &mut t, &obs, batch, n_tok).unwrap();
        let per = batch * cfg.out_dims;
        let d_preds: Vec<Vec<f32>> = (0..preds.len()).map(|k| r[k * per..(k + 1) * per].to_vec()).collect();
        let mut g = CtmGradientsTyped::<Cpu>::zeros(&typed).unwrap();
        let mut ug = UNetGradsTyped::<Cpu>::zeros(&typed.synapse).unwrap();
        let mut dobs = Tensor::<Cpu>::zeros(batch * n_tok * raw).unwrap();
        ctm_backward_typed_batched::<Cpu>(&typed, &cache, &d_preds, &mut g, &mut ug, &mut dobs).unwrap();
        let dobs = dobs.to_vec().unwrap();
        assert!(dobs.iter().any(|x| x.abs() > 1e-4), "d_obs all zero");

        let eps = 1e-2f32;
        let close = |name: &str, an: f32, num: f32| {
            let tol = 2e-2 * an.abs().max(num.abs()).max(1e-2);
            assert!((an - num).abs() <= tol, "{name}: analytic {an} vs numeric {num}");
        };
        for i in (0..obs.len()).step_by(5) {
            let (mut op, mut om) = (obs.clone(), obs.clone());
            op[i] += eps; om[i] -= eps;
            let num = (tokens_loss(&typed, &w, &op, batch, n_tok, &r) - tokens_loss(&typed, &w, &om, batch, n_tok, &r)) / (2.0 * eps);
            close(&format!("d_obs[{i}]"), dobs[i], num);
        }
        let dq = g.q_proj_w.to_vec().unwrap();
        assert!(dq.iter().any(|x| x.abs() > 1e-5), "q_proj grad all zero: the query path carries no gradient");
        for i in (0..w.q_proj.weight.len()).step_by(7) {
            let orig = w.q_proj.weight[i];
            w.q_proj.weight[i] = orig + eps;
            let lp = tokens_loss(&CtmWeightsTyped::<Cpu>::from_untyped(&w).unwrap(), &w, &obs, batch, n_tok, &r);
            w.q_proj.weight[i] = orig - eps;
            let lm = tokens_loss(&CtmWeightsTyped::<Cpu>::from_untyped(&w).unwrap(), &w, &obs, batch, n_tok, &r);
            w.q_proj.weight[i] = orig;
            close(&format!("q_proj_w[{i}]"), dq[i], (lp - lm) / (2.0 * eps));
        }
    }
}
