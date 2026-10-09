//! Finite-difference check of the regional brain's backward across
//! MULTIPLE OUTER TICKS, for every trainable parameter group, on all three
//! training entry points:
//!
//! - `<RegionalBrain as Brain>::forward_cached` + `backward` (untyped)
//! - `regional_train_step_generic` (untyped, the path the maze trainers use)
//! - `RegionalWeightsTyped::regional_forward_typed_batched_with_cache` +
//!   `regional_backward_typed_batched` (typed, batch = 1)
//!
//! Loss is linear in the predictions, `L = Σ_t d_pred_t · pred_t` with a
//! fixed `d_pred`, so the analytic gradient is exactly `backward(d_pred)`
//! and FD needs no loss-specific selection logic. For each parameter group
//! we compare the directional derivative along a fixed pseudo-random
//! direction `v`: analytic `<g, v>` vs central FD `(L(w+εv) − L(w−εv))/2ε`.
//!
//! Every check runs under three variants (see `VARIANTS`): the new-config
//! default (`SyncNorm::Linear` + attention sink), the shipped-checkpoint
//! semantics (`LegacySqrt`, no sink), and `LegacySqrt` with a sink, so both
//! sync normalisations and both attention forms are gradchecked across
//! multiple outer ticks.
//!
//! Config: `eight_region_small_scaled(…, 32, 4)` with the outer exit gate
//! removed (it adds a loss term the caller does not own), and the decay
//! parameters moved strictly inside the clamp interval (0, 15) so they have
//! a gradient at all.

use modgrad_ctm::graph::{
    regional_train_step_generic, RegionalBrain, RegionalConfig, RegionalGradients,
    RegionalGradientsTyped, RegionalState, RegionalWeights, RegionalWeightsTyped,
};
use modgrad_ctm::{AttnSink, CtmWeights, SyncNorm};

type Variant = (SyncNorm, AttnSink);
const VARIANTS: [Variant; 3] = [
    (SyncNorm::Linear, AttnSink::LearnedKey),
    (SyncNorm::LegacySqrt, AttnSink::Off),
    (SyncNorm::LegacySqrt, AttnSink::LearnedKey),
];
use modgrad_device::backend::tensor::Cpu;
use modgrad_traits::{Brain, TokenInput};

const OBS_DIM: usize = 6;
const OUT_DIMS: usize = 4;

fn frac(i: usize, salt: f32) -> f32 {
    let x = ((i as f32 + 1.0) * 12.9898 + salt * 78.233).sin() * 43758.547;
    x - x.floor()
}

fn make_weights(ticks: usize, (norm, sink): Variant) -> RegionalWeights {
    let mut cfg = RegionalConfig::eight_region_small_scaled(OBS_DIM, OUT_DIMS, ticks, 32, 4);
    cfg.global_sync_norm = norm;
    for r in cfg.regions.iter_mut() { r.sync_norm = norm; r.attn_sink = sink; }
    let mut w = RegionalWeights::new_seeded(cfg, 11);
    assert!(w.regions.iter().all(|r| r.config.sync_norm == norm));
    assert!(w.regions.iter().all(|r| r.attn_sink_key.is_some() == (sink == AttnSink::LearnedKey)));
    w.outer_exit_gate = None;
    for (i, d) in w.global_decay.iter_mut().enumerate() {
        *d = 0.2 + 0.8 * frac(i, 1.0);
    }
    for (r, rw) in w.regions.iter_mut().enumerate() {
        for (i, d) in rw.decay_params_action.iter_mut().enumerate() {
            *d = 0.2 + 0.8 * frac(i + 100 * r, 2.0);
        }
        for (i, d) in rw.decay_params_out.iter_mut().enumerate() {
            *d = 0.2 + 0.8 * frac(i + 100 * r, 3.0);
        }
        // Non-zero sink key so its gradient path is not degenerate.
        if let Some(k) = rw.attn_sink_key.as_mut() {
            for (i, x) in k.iter_mut().enumerate() { *x = 0.4 * (frac(i + 100 * r, 6.0) - 0.5); }
        }
        // Non-trivial start trace so d_start_trace is exercised.
        for (i, t) in rw.start_trace.iter_mut().enumerate() {
            *t = 0.3 * (frac(i + 1000 * r, 4.0) - 0.5);
        }
    }
    w
}

fn obs() -> Vec<f32> {
    (0..OBS_DIM).map(|i| (i as f32 * 0.9 + 0.3).sin() * 0.7).collect()
}

fn d_preds(ticks: usize) -> Vec<Vec<f32>> {
    (0..ticks)
        .map(|t| (0..OUT_DIMS).map(|j| ((t * OUT_DIMS + j) as f32 * 1.7 + 0.4).cos()).collect())
        .collect()
}

fn linear_loss(preds: &[Vec<f32>], dp: &[Vec<f32>]) -> f64 {
    preds.iter().zip(dp)
        .map(|(p, d)| p.iter().zip(d).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>())
        .sum()
}

// ── parameter walk (weights) and the matching gradient flatten ──

fn walk_ctm(rw: &mut CtmWeights, p: &str, f: &mut dyn FnMut(String, &mut [f32])) {
    let u = &mut rw.synapse;
    let mut blk = |name: String, b: &mut modgrad_ctm::synapse::SynapseBlock,
                   f: &mut dyn FnMut(String, &mut [f32])| {
        f(format!("{name}.w"), &mut b.linear.weight);
        f(format!("{name}.b"), &mut b.linear.bias);
        f(format!("{name}.ln_gamma"), &mut b.ln_gamma);
        f(format!("{name}.ln_beta"), &mut b.ln_beta);
    };
    blk(format!("{p}.unet.first"), &mut u.first_projection, f);
    for (i, b) in u.down_blocks.iter_mut().enumerate() { blk(format!("{p}.unet.down{i}"), b, f); }
    for (i, b) in u.up_blocks.iter_mut().enumerate() { blk(format!("{p}.unet.up{i}"), b, f); }
    for (i, g) in u.skip_ln_gamma.iter_mut().enumerate() { f(format!("{p}.unet.skip{i}.gamma"), g); }
    for (i, g) in u.skip_ln_beta.iter_mut().enumerate() { f(format!("{p}.unet.skip{i}.beta"), g); }
    f(format!("{p}.nlm_s1.w"), &mut rw.nlm_stage1.weights);
    f(format!("{p}.nlm_s1.b"), &mut rw.nlm_stage1.biases);
    if let Some(s2) = rw.nlm_stage2.as_mut() {
        f(format!("{p}.nlm_s2.w"), &mut s2.weights);
        f(format!("{p}.nlm_s2.b"), &mut s2.biases);
    }
    f(format!("{p}.start_activated"), &mut rw.start_activated);
    f(format!("{p}.start_trace"), &mut rw.start_trace);
    f(format!("{p}.kv_proj.w"), &mut rw.kv_proj.weight);
    f(format!("{p}.kv_proj.b"), &mut rw.kv_proj.bias);
    f(format!("{p}.kv_ln.gamma"), &mut rw.kv_ln_gamma);
    f(format!("{p}.kv_ln.beta"), &mut rw.kv_ln_beta);
    f(format!("{p}.q_proj.w"), &mut rw.q_proj.weight);
    f(format!("{p}.q_proj.b"), &mut rw.q_proj.bias);
    f(format!("{p}.mha_in.w"), &mut rw.mha_in_proj.weight);
    f(format!("{p}.mha_in.b"), &mut rw.mha_in_proj.bias);
    f(format!("{p}.mha_out.w"), &mut rw.mha_out_proj.weight);
    f(format!("{p}.mha_out.b"), &mut rw.mha_out_proj.bias);
    f(format!("{p}.decay_out"), &mut rw.decay_params_out);
    f(format!("{p}.decay_action"), &mut rw.decay_params_action);
    f(format!("{p}.out_proj.w"), &mut rw.output_proj.weight);
    f(format!("{p}.out_proj.b"), &mut rw.output_proj.bias);
    if let Some(g) = rw.exit_gate.as_mut() {
        f(format!("{p}.exit_gate.w"), &mut g.weight);
        f(format!("{p}.exit_gate.b"), &mut g.bias);
    }
    if let Some(k) = rw.attn_sink_key.as_mut() { f(format!("{p}.attn_sink_key"), k); }
}

fn walk(w: &mut RegionalWeights, f: &mut dyn FnMut(String, &mut [f32])) {
    for (r, rw) in w.regions.iter_mut().enumerate() { walk_ctm(rw, &format!("r{r}"), f); }
    for (ci, s) in w.connection_synapses.iter_mut().enumerate() {
        f(format!("conn{ci}.w"), &mut s.weight);
        f(format!("conn{ci}.b"), &mut s.bias);
    }
    f("obs_proj.w".into(), &mut w.obs_proj.weight);
    f("obs_proj.b".into(), &mut w.obs_proj.bias);
    f("global_decay".into(), &mut w.global_decay);
    f("output_proj.w".into(), &mut w.output_proj.weight);
    f("output_proj.b".into(), &mut w.output_proj.bias);
}

fn groups(w: &RegionalWeights) -> Vec<(String, usize)> {
    let mut w = w.clone();
    let mut v = Vec::new();
    walk(&mut w, &mut |n, s| v.push((n, s.len())));
    v
}

fn flat_untyped(g: &RegionalGradients) -> Vec<f32> {
    let mut b = Vec::new();
    for rg in &g.region_grads { rg.flatten_into(&mut b); }
    for ci in 0..g.connection_dw.len() {
        b.extend_from_slice(&g.connection_dw[ci]);
        b.extend_from_slice(&g.connection_db[ci]);
    }
    b.extend_from_slice(&g.obs_proj_dw);
    b.extend_from_slice(&g.obs_proj_db);
    b.extend_from_slice(&g.global_decay_grad);
    b.extend_from_slice(&g.output_proj_dw);
    b.extend_from_slice(&g.output_proj_db);
    b
}

fn flat_typed(g: &RegionalGradientsTyped<Cpu>) -> Vec<f32> {
    let mut b = Vec::new();
    let mut push = |t: &modgrad_device::backend::tensor::Tensor<Cpu>, b: &mut Vec<f32>| {
        b.extend_from_slice(&t.to_vec().unwrap());
    };
    for (rg, ug) in g.regions.iter().zip(&g.region_unets) {
        let blk = |bg: &modgrad_ctm::synapse::SynapseBlockGradsTyped<Cpu>, b: &mut Vec<f32>,
                   push: &mut dyn FnMut(&modgrad_device::backend::tensor::Tensor<Cpu>, &mut Vec<f32>)| {
            push(&bg.d_w, b); push(&bg.d_b, b); push(&bg.d_gamma, b); push(&bg.d_beta, b);
        };
        blk(&ug.first, &mut b, &mut push);
        for d in &ug.downs { blk(d, &mut b, &mut push); }
        for u in &ug.ups { blk(u, &mut b, &mut push); }
        for t in &ug.skip_d_gamma { push(t, &mut b); }
        for t in &ug.skip_d_beta { push(t, &mut b); }
        push(&rg.nlm_s1_w, &mut b); push(&rg.nlm_s1_b, &mut b);
        if let Some(t) = &rg.nlm_s2_w { push(t, &mut b); }
        if let Some(t) = &rg.nlm_s2_b { push(t, &mut b); }
        push(&rg.d_start_activated, &mut b); push(&rg.d_start_trace, &mut b);
        push(&rg.kv_proj_w, &mut b); push(&rg.kv_proj_b, &mut b);
        push(&rg.kv_ln_d_gamma, &mut b); push(&rg.kv_ln_d_beta, &mut b);
        push(&rg.q_proj_w, &mut b); push(&rg.q_proj_b, &mut b);
        push(&rg.mha_in_w, &mut b); push(&rg.mha_in_b, &mut b);
        push(&rg.mha_out_w, &mut b); push(&rg.mha_out_b, &mut b);
        push(&rg.d_decay_out, &mut b); push(&rg.d_decay_action, &mut b);
        push(&rg.out_proj_w, &mut b); push(&rg.out_proj_b, &mut b);
        if let Some(t) = &rg.exit_gate_w { push(t, &mut b); }
        if let Some(t) = &rg.exit_gate_b { push(t, &mut b); }
        if let Some(t) = &rg.d_attn_sink_key { push(t, &mut b); }
    }
    for c in &g.connection_synapses { push(&c.d_w, &mut b); push(&c.d_b, &mut b); }
    push(&g.obs_proj.d_w, &mut b); push(&g.obs_proj.d_b, &mut b);
    push(&g.global_decay, &mut b);
    push(&g.output_proj.d_w, &mut b); push(&g.output_proj.d_b, &mut b);
    b
}

// ── the three entry points: loss and analytic gradient ──

#[derive(Clone, Copy, Debug, PartialEq)]
enum Path { Brain, TrainStep, TypedBatched }

fn input() -> TokenInput {
    TokenInput { tokens: obs(), n_tokens: 1, token_dim: OBS_DIM }
}

fn loss(path: Path, w: &RegionalWeights, dp: &[Vec<f32>]) -> f64 {
    match path {
        Path::Brain => {
            let (out, _s, _c) = RegionalBrain::forward_cached(w, RegionalState::new(w), &input());
            linear_loss(&out.predictions, dp)
        }
        Path::TrainStep => {
            let mut g = RegionalGradients::zeros(w);
            let mut l = 0.0;
            regional_train_step_generic(w, &mut g, &obs(), |preds, _c| {
                l = linear_loss(preds, dp);
                (l as f32, dp.to_vec())
            });
            l
        }
        Path::TypedBatched => {
            let typed = RegionalWeightsTyped::<Cpu>::from_untyped(w).unwrap();
            let n_sync = w.config.n_global_sync;
            let mut ra: Vec<Vec<f32>> = w.regions.iter().map(|r| r.start_activated.clone()).collect();
            let mut rt: Vec<Vec<f32>> = w.regions.iter().map(|r| r.start_trace.clone()).collect();
            let mut ga = vec![0.0f32; n_sync];
            let mut gb = vec![1.0f32; n_sync];
            let (preds, _cache) = typed.regional_forward_typed_batched_with_cache(
                &obs(), &mut ra, &mut rt, &mut ga, &mut gb, 1).unwrap();
            linear_loss(&preds, dp)
        }
    }
}

fn analytic(path: Path, w: &RegionalWeights, dp: &[Vec<f32>]) -> Vec<f32> {
    match path {
        Path::Brain => {
            let (_out, _s, cache) = RegionalBrain::forward_cached(w, RegionalState::new(w), &input());
            flat_untyped(&RegionalBrain::backward(w, cache, dp))
        }
        Path::TrainStep => {
            let mut g = RegionalGradients::zeros(w);
            regional_train_step_generic(w, &mut g, &obs(), |preds, _c| {
                (linear_loss(preds, dp) as f32, dp.to_vec())
            });
            flat_untyped(&g)
        }
        Path::TypedBatched => {
            let typed = RegionalWeightsTyped::<Cpu>::from_untyped(w).unwrap();
            let n_sync = w.config.n_global_sync;
            let mut ra: Vec<Vec<f32>> = w.regions.iter().map(|r| r.start_activated.clone()).collect();
            let mut rt: Vec<Vec<f32>> = w.regions.iter().map(|r| r.start_trace.clone()).collect();
            let mut ga = vec![0.0f32; n_sync];
            let mut gb = vec![1.0f32; n_sync];
            let (_preds, cache) = typed.regional_forward_typed_batched_with_cache(
                &obs(), &mut ra, &mut rt, &mut ga, &mut gb, 1).unwrap();
            let mut g = RegionalGradientsTyped::<Cpu>::zeros(&typed).unwrap();
            let mut d_obs = modgrad_device::backend::tensor::Tensor::<Cpu>::zeros(OBS_DIM).unwrap();
            typed.regional_backward_typed_batched(&cache, dp, &mut g, &mut d_obs).unwrap();
            flat_typed(&g)
        }
    }
}

/// Directional derivatives below this are at the f32-forward FD noise
/// level (measured |FD − analytic| up to ~3e-4 on such groups across step
/// sizes); relative error is taken against at least this magnitude.
const FD_FLOOR: f64 = 2.5e-2;
/// With the attention sink the query path (action sync → q_proj → softmax
/// gate) is live, which adds curvature and f32 rounding noise to the forward.
/// Measured at 4 outer ticks: small groups (|<g,v>| ~ 5e-3, e.g. sink key,
/// decay_action) show |FD − analytic| up to ~3e-3, and the FD value moves by
/// that much between ε = 2e-4, 5e-4 and the default ε while the analytic
/// value is fixed (noise, not bias). Typed and untyped backwards, written
/// independently, agree to 1e-3 (`typed_matches_untyped_gradients`), and
/// the single-CTM sink gradcheck in train.rs checks the sink path
/// element-wise. Floor for sink variants is therefore doubled.
const FD_FLOOR_SINK: f64 = 5e-2;

struct GroupResult { name: String, analytic: f64, fd: f64, floor: f64 }

impl GroupResult {
    /// Relative error with an absolute floor (see `FD_FLOOR`).
    fn rel(&self) -> f64 {
        (self.analytic - self.fd).abs() / self.analytic.abs().max(self.fd.abs()).max(self.floor)
    }
}

fn fd_check(path: Path, ticks: usize, v: Variant) -> Vec<GroupResult> {
    let w = make_weights(ticks, v);
    let dp = d_preds(ticks);
    let g = analytic(path, &w, &dp);
    let gs = groups(&w);
    assert_eq!(g.len(), gs.iter().map(|x| x.1).sum::<usize>(), "grad flatten / weight walk length mismatch");
    // Richardson-extrapolated central difference: D = (4·D(h) − D(2h)) / 3
    // cancels the O(h²) curvature term, so h can be large enough that the
    // f32 forward's rounding noise stays well below the signal.
    // The step is scaled per group so that ε·|<g,v>| ≈ 2e-3: large enough
    // to dominate the f32 forward's rounding noise, small enough to stay in
    // the linear regime for the steep groups (|<g,v>| up to ~20 at 4 ticks).
    let eps_override: Option<f32> = std::env::var("FD_EPS").ok().and_then(|v| v.parse().ok());
    let mut out = Vec::new();
    let mut off = 0usize;
    for (gi, (name, len)) in gs.iter().enumerate() {
        let dir: Vec<f32> = (0..*len).map(|i| 2.0 * frac(i + 7919 * gi, 5.0) - 1.0).collect();
        let a: f64 = g[off..off + len].iter().zip(&dir).map(|(x, v)| *x as f64 * *v as f64).sum();
        let perturbed = |sign: f32, eps: f32| {
            let mut wp = w.clone();
            let mut k = 0usize;
            walk(&mut wp, &mut |_n, s| {
                if k == gi { for (x, v) in s.iter_mut().zip(&dir) { *x += sign * eps * v; } }
                k += 1;
            });
            loss(path, &wp, &dp)
        };
        let base = eps_override.unwrap_or_else(|| (2e-3 / a.abs().max(1e-9)).clamp(1e-4, 4e-3) as f32);
        let floor = if v.1 == AttnSink::LearnedKey { FD_FLOOR_SINK } else { FD_FLOOR };
        // Step ladder: no single f32 step suits every group — large steps
        // cross kinks/curvature (e.g. conn3.w at 3 ticks: fd -1.95 at the
        // base step, 0.898 at 1e-3, matches 0.853 at <= 3e-4), small steps
        // drown in rounding on other groups. A correct gradient matches at
        // SOME step; a wrong one matches at none. Keep the best.
        let ladder: &[f32] = if eps_override.is_some() { &[1.0] } else { &[1.0, 0.5, 0.25, 0.0625] };
        let mut best: Option<GroupResult> = None;
        for &f in ladder {
            let eps = base * f;
            let d_h = (perturbed(1.0, eps) - perturbed(-1.0, eps)) / (2.0 * eps as f64);
            let d_2h = (perturbed(1.0, 2.0 * eps) - perturbed(-1.0, 2.0 * eps)) / (4.0 * eps as f64);
            let fd = (4.0 * d_h - d_2h) / 3.0;
            let r = GroupResult { name: name.clone(), analytic: a, fd, floor };
            if best.as_ref().map_or(true, |b| r.rel() < b.rel()) { best = Some(r); }
        }
        out.push(best.unwrap());
        off += len;
    }
    out
}

fn report(path: Path, ticks: usize, v: Variant, res: &[GroupResult]) -> f64 {
    let mut worst = 0.0f64;
    let mut worst_name = String::new();
    for r in res {
        if r.rel() > worst { worst = r.rel(); worst_name = r.name.clone(); }
    }
    eprintln!("[{path:?} T={ticks} {v:?}] groups={} max_rel={worst:.4} ({worst_name})", res.len());
    for r in res.iter().filter(|r| r.rel() > 0.02) {
        eprintln!("    {:<28} analytic {:>12.6} fd {:>12.6} rel {:.3}", r.name, r.analytic, r.fd, r.rel());
    }
    worst
}

fn run(path: Path, ticks: usize) {
    for v in VARIANTS {
        let res = fd_check(path, ticks, v);
        let worst = report(path, ticks, v, &res);
        assert!(worst < 0.02, "{path:?} {v:?} at {ticks} outer ticks: max rel err {worst:.4}");
    }
}

#[test] fn brain_fd_1_tick() { run(Path::Brain, 1); }
#[test] fn brain_fd_2_ticks() { run(Path::Brain, 2); }
#[test] fn brain_fd_3_ticks() { run(Path::Brain, 3); }
#[test] fn brain_fd_4_ticks() { run(Path::Brain, 4); }
#[test] fn train_step_fd_1_tick() { run(Path::TrainStep, 1); }
#[test] fn train_step_fd_2_ticks() { run(Path::TrainStep, 2); }
#[test] fn train_step_fd_3_ticks() { run(Path::TrainStep, 3); }
#[test] fn train_step_fd_4_ticks() { run(Path::TrainStep, 4); }
#[test] fn typed_fd_1_tick() { run(Path::TypedBatched, 1); }
#[test] fn typed_fd_2_ticks() { run(Path::TypedBatched, 2); }
#[test] fn typed_fd_3_ticks() { run(Path::TypedBatched, 3); }
#[test] fn typed_fd_4_ticks() { run(Path::TypedBatched, 4); }

/// The three paths must run the SAME forward (the typed path and the
/// deployed inference forward reset the per-region sync accumulators each
/// outer tick; the untyped training forward used to carry them).
#[test]
fn forwards_agree_across_paths() {
    for (ticks, v) in (1..=4).flat_map(|t| VARIANTS.map(|v| (t, v))) {
        let w = make_weights(ticks, v);
        let dp = d_preds(ticks);
        let lb = loss(Path::Brain, &w, &dp);
        let ls = loss(Path::TrainStep, &w, &dp);
        let lt = loss(Path::TypedBatched, &w, &dp);
        eprintln!("T={ticks}: brain {lb:.6} train_step {ls:.6} typed {lt:.6}");
        assert!((lb - ls).abs() < 1e-4 * lb.abs().max(1.0), "T={ticks}: brain vs train_step forward");
        assert!((lb - lt).abs() < 1e-4 * lb.abs().max(1.0), "T={ticks}: brain vs typed forward");
    }
}

/// Typed and untyped gradients must agree element-wise.
#[test]
fn typed_matches_untyped_gradients() {
    for (ticks, v) in (1..=4).flat_map(|t| VARIANTS.map(|v| (t, v))) {
        let w = make_weights(ticks, v);
        let dp = d_preds(ticks);
        let gu = analytic(Path::Brain, &w, &dp);
        let gs = analytic(Path::TrainStep, &w, &dp);
        let gt = analytic(Path::TypedBatched, &w, &dp);
        let mut off = 0;
        let mut worst = (0.0f64, String::new(), String::new());
        for (name, len) in groups(&w) {
            for (other, lbl) in [(&gs, "train_step"), (&gt, "typed")] {
                let num: f64 = (off..off + len).map(|i| ((gu[i] - other[i]) as f64).powi(2)).sum::<f64>().sqrt();
                let den: f64 = (off..off + len).map(|i| (gu[i] as f64).powi(2)).sum::<f64>().sqrt().max(1e-4);
                if num / den > worst.0 { worst = (num / den, name.clone(), lbl.into()); }
            }
            off += len;
        }
        eprintln!("T={ticks}: worst brain-vs-other rel {:.4} at {} ({})", worst.0, worst.1, worst.2);
        assert!(worst.0 < 1e-3, "T={ticks}: gradients disagree: {:?}", worst);
    }
}

/// Every trainable tensor gets a gradient, except the ones that provably
/// cannot affect the regional loss in this (non-spatial, no local head)
/// config: per-region `out_proj` / `exit_gate` / `decay_out` (the region's
/// own `sync_out` only feeds its discarded per-region predictions),
/// and `obs_proj` (every region has an incoming connection). WITHOUT an
/// attention sink, `q_proj` / `decay_action` are dead too: with ONE kv token
/// the softmax is identically 1 and attention ignores the query. The sink
/// is the fix, so with it they must be alive. The FD tests above confirm
/// the dead ones are zero by FD as well.
#[test]
fn only_structurally_dead_groups_have_zero_gradient() {
  for v in VARIANTS {
    let sink = v.1 == AttnSink::LearnedKey;
    let structural = |n: &str| {
        n.ends_with(".out_proj.w") || n.ends_with(".out_proj.b")
            || n.ends_with(".exit_gate.w") || n.ends_with(".exit_gate.b")
            || n.ends_with(".decay_out")
            || (!sink && (n.ends_with(".decay_action")
                || n.ends_with(".q_proj.w") || n.ends_with(".q_proj.b")))
            || n.starts_with("obs_proj.")
    };
    for path in [Path::Brain, Path::TrainStep, Path::TypedBatched] {
        let w = make_weights(3, v);
        let g = analytic(path, &w, &d_preds(3));
        let mut off = 0;
        let mut bad = Vec::new();
        for (name, len) in groups(&w) {
            let zero = g[off..off + len].iter().all(|&x| x == 0.0);
            if zero != structural(&name) { bad.push(format!("{name} (zero={zero})")); }
            off += len;
        }
        assert!(bad.is_empty(), "{path:?} {v:?}: unexpected gradient presence: {bad:?}");
    }
  }
}
