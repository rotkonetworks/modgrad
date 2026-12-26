//! Native pure-Rust `Inkling2Loop` architecture (Thinking Machines Lab Inkling-2-Mini).
//!
//! Matches upstream `llama.cpp` `src/models/{inkling2,inkling2-loop}.cpp` semantics:
//! - Depth-recurrent looped core: prelude (`0..core_start`), `num_passes` over `core_start..core_end`
//!   with Attention Residuals and rank-`gate_rank` `(gain, forget)` loop controllers on `pass > 0`,
//!   then coda (`core_end..num_hidden_layers`).
//! - Causal short convolution (`sconv`) on K, V, attention output, and FFN output (with input-dependent
//!   dynamic taps on global layers' K and V).
//! - Hybrid sliding-window + global attention with per-head L2 Q/K/Rel clipping, value RMSNorm,
//!   relative-position bias, learned attention sinks, and log-position scaling (`tau`) on global layers.
//! - Sparse sigmoid-routed MoE FFN with soft-capped `SiTU` activation.
//! - Built-in residual tap extraction at `tap_layers` (e.g. `[5, 23, 41, 48]`) for MTP / JLD / episodic recall.

use crate::kv_cache::HybridKvBudget;
use serde_json::Value;

/// Architecture hyperparameters for an `Inkling2Loop` model.
#[derive(Debug, Clone, PartialEq)]
pub struct Inkling2LoopConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub vocab_size_padded: usize,
    pub vocab_size_unpadded: usize,
    pub num_attention_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub d_rel: usize,
    pub rel_extent: usize,
    pub sliding_window_size: usize,
    pub local_layer_ids: Vec<usize>,
    pub attn_res_block_size: usize,
    pub sconv_kernel_size: usize,
    pub n_routed_experts: usize,
    pub num_experts_per_tok: usize,
    pub intermediate_size: usize,
    pub rms_norm_eps: f32,
    pub qk_l2_clip: f32,
    pub rel_l2_clip: f32,
    pub log_scale_floor: usize,
    pub log_scale_alpha: f32,
    pub mlp_gate_softcap: f32,
    pub mlp_up_softcap: f32,
    pub route_scale: f32,
    pub final_logit_softcapping: f32,
    pub core_start: usize,
    pub core_end: usize,
    pub num_passes: usize,
    pub gate_rank: usize,
    pub tap_layers: Vec<usize>,
}

impl Inkling2LoopConfig {
    /// Exact hyperparameters for `thinkingmachines/Inkling-2-Mini` (26.4B total / ~3.4B active).
    pub fn mini_26b() -> Self {
        Self {
            hidden_size: 2304,
            num_hidden_layers: 24,
            vocab_size_padded: 201_024,
            vocab_size_unpadded: 200_058,
            num_attention_heads: 24,
            num_kv_heads: 8,
            head_dim: 128,
            d_rel: 16,
            rel_extent: 1024,
            sliding_window_size: 1024,
            local_layer_ids: vec![
                0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22,
            ],
            attn_res_block_size: 6,
            sconv_kernel_size: 4,
            n_routed_experts: 128,
            num_experts_per_tok: 8,
            intermediate_size: 1152,
            rms_norm_eps: 1e-6,
            qk_l2_clip: 22.627_417,
            rel_l2_clip: 8.0,
            log_scale_floor: 8192,
            log_scale_alpha: 0.1,
            mlp_gate_softcap: 4.0,
            mlp_up_softcap: 25.0,
            route_scale: 8.0,
            final_logit_softcapping: 30.0,
            core_start: 6,
            core_end: 18,
            num_passes: 3,
            gate_rank: 64,
            tap_layers: vec![5, 23, 41, 48],
        }
    }

    /// Number of virtual layer visits per token (`prelude + passes * core + coda`).
    pub fn virtual_layers(&self) -> usize {
        self.num_hidden_layers + self.num_passes.saturating_sub(1) * (self.core_end - self.core_start)
    }

    /// Physical layer index for a virtual KV/sconv slot.
    pub fn phys_of_slot(&self, slot: usize) -> usize {
        if slot < self.num_hidden_layers {
            slot
        } else {
            self.core_start + (slot - self.num_hidden_layers) % (self.core_end - self.core_start)
        }
    }

    #[inline]
    pub fn is_swa(&self, phys: usize) -> bool {
        self.local_layer_ids.contains(&phys)
    }

    /// Effective hybrid KV budget across all virtual layer visits (each loop pass holds its own KV).
    pub fn kv_budget(&self) -> HybridKvBudget {
        let total = self.virtual_layers();
        let mut sliding = 0usize;
        let mut global = 0usize;
        for slot in 0..total {
            if self.is_swa(self.phys_of_slot(slot)) {
                sliding += 1;
            } else {
                global += 1;
            }
        }
        HybridKvBudget {
            total_layers: total,
            global_layers: global,
            sliding_layers: sliding,
            sliding_window: self.sliding_window_size,
            q_heads: self.num_attention_heads,
            kv_heads: self.num_kv_heads,
            head_dim: self.head_dim,
        }
    }

    /// Parse HuggingFace `config.json` (`text_config` + optional `mtp_config.target_layer_ids`).
    pub fn from_hf_json(v: &Value) -> Result<Self, String> {
        let tc = v.get("text_config").ok_or("missing text_config")?;
        let lc = tc.get("loop_config").ok_or("missing text_config.loop_config")?;
        let u = |obj: &Value, k: &str| -> Result<usize, String> {
            obj.get(k)
                .and_then(Value::as_u64)
                .map(|x| x as usize)
                .ok_or_else(|| format!("missing u64 key {k}"))
        };
        let f = |obj: &Value, k: &str, def: f32| -> f32 {
            obj.get(k).and_then(Value::as_f64).map(|x| x as f32).unwrap_or(def)
        };
        let arr_u = |obj: &Value, k: &str| -> Vec<usize> {
            obj.get(k)
                .and_then(Value::as_array)
                .map(|a| a.iter().filter_map(|x| x.as_u64().map(|n| n as usize)).collect())
                .unwrap_or_default()
        };

        let vocab_padded = u(tc, "vocab_size")?;
        let vocab_unpadded = tc
            .get("unpadded_vocab_size")
            .and_then(Value::as_u64)
            .map(|x| x as usize)
            .unwrap_or(vocab_padded);
        let tap_layers = v
            .get("mtp_config")
            .map(|m| arr_u(m, "target_layer_ids"))
            .unwrap_or_default();

        Ok(Self {
            hidden_size: u(tc, "hidden_size")?,
            num_hidden_layers: u(tc, "num_hidden_layers")?,
            vocab_size_padded: vocab_padded,
            vocab_size_unpadded: vocab_unpadded,
            num_attention_heads: u(tc, "num_attention_heads")?,
            num_kv_heads: u(tc, "num_key_value_heads")?,
            head_dim: u(tc, "head_dim")?,
            d_rel: tc.get("d_rel").and_then(Value::as_u64).unwrap_or(16) as usize,
            rel_extent: tc.get("rel_extent").and_then(Value::as_u64).unwrap_or(1024) as usize,
            sliding_window_size: u(tc, "sliding_window_size")?,
            local_layer_ids: arr_u(tc, "local_layer_ids"),
            attn_res_block_size: tc.get("n_layers_per_attn_res_block").and_then(Value::as_u64).unwrap_or(6) as usize,
            sconv_kernel_size: tc.get("sconv_kernel_size").and_then(Value::as_u64).unwrap_or(4) as usize,
            n_routed_experts: u(tc, "n_routed_experts")?,
            num_experts_per_tok: u(tc, "num_experts_per_tok")?,
            intermediate_size: u(tc, "intermediate_size")?,
            rms_norm_eps: f(tc, "rms_norm_eps", 1e-6),
            qk_l2_clip: f(tc, "qk_l2_clip_threshold", 22.627_417),
            rel_l2_clip: f(tc, "rel_l2_clip_threshold", 8.0),
            log_scale_floor: tc.get("log_scaling_n_floor").and_then(Value::as_u64).unwrap_or(8192) as usize,
            log_scale_alpha: f(tc, "log_scaling_alpha", 0.1),
            mlp_gate_softcap: f(tc, "mlp_gate_softcap", 4.0),
            mlp_up_softcap: f(tc, "mlp_up_softcap", 25.0),
            route_scale: f(tc, "route_scale", 8.0),
            final_logit_softcapping: f(tc, "final_logit_softcapping", 0.0),
            core_start: u(lc, "core_start")?,
            core_end: u(lc, "core_end")?,
            num_passes: u(lc, "num_passes")?,
            gate_rank: u(lc, "gate_rank")?,
            tap_layers,
        })
    }
}

// ─── Pure f32 Reference Primitives ──────────────────────────────────────────

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// Matrix-vector multiply: `w` is `[out_dim, in_dim]` row-major.
#[inline]
fn matvec(w: &[f32], x: &[f32], out_dim: usize, in_dim: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; out_dim];
    for r in 0..out_dim {
        out[r] = dot(&w[r * in_dim..(r + 1) * in_dim], x);
    }
    out
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// RMSNorm over a single vector with optional learned weight `gamma`.
pub fn rms_norm_vec(x: &[f32], weight: Option<&[f32]>, eps: f32) -> Vec<f32> {
    let n = x.len().max(1) as f32;
    let ms = x.iter().map(|v| v * v).sum::<f32>() / n;
    let inv = 1.0 / (ms + eps).sqrt();
    match weight {
        Some(w) => x.iter().zip(w.iter()).map(|(v, g)| v * inv * g).collect(),
        None => x.iter().map(|v| v * inv).collect(),
    }
}

/// Scale vector down so its L2 norm never exceeds `threshold`, after optional per-channel scaling.
pub fn l2_clip_vec(x: &[f32], scale: Option<&[f32]>, threshold: f32) -> Vec<f32> {
    let mut y: Vec<f32> = match scale {
        Some(s) => x.iter().zip(s.iter()).map(|(v, g)| v * g).collect(),
        None => x.to_vec(),
    };
    let norm = y.iter().map(|v| v * v).sum::<f32>().sqrt();
    if norm > threshold && norm > 0.0 {
        let f = threshold / norm;
        for v in &mut y {
            *v *= f;
        }
    }
    y
}

/// Attention Residuals depth mixer matching `inkling2.cpp::mix`.
/// Stacks `[norm(b_n-1), ..., norm(b_0), norm(cur)]`, scores against `n_queries` learned vectors
/// (`[n_queries, d]`), softmaxes over depth with scale `1/sqrt(d)`, and returns one mixed vector per query.
pub fn attn_res_mix(
    blocks: &[Vec<f32>],
    cur: &[f32],
    queries: &[f32],
    n_queries: usize,
    d: usize,
    eps: f32,
) -> Vec<Vec<f32>> {
    let mut states: Vec<Vec<f32>> = Vec::with_capacity(blocks.len() + 1);
    for b in blocks.iter().rev() {
        states.push(rms_norm_vec(b, None, eps));
    }
    states.push(rms_norm_vec(cur, None, eps));

    let inv_sqrt_d = 1.0 / (d.max(1) as f32).sqrt();
    let mut outputs = Vec::with_capacity(n_queries);
    for q in 0..n_queries {
        let qv = &queries[q * d..(q + 1) * d];
        let mut scores: Vec<f32> = states.iter().map(|st| dot(st, qv) * inv_sqrt_d).collect();
        let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        for s in &mut scores {
            *s = (*s - max_s).exp();
            sum += *s;
        }
        let inv_s = 1.0 / sum.max(1e-12);
        let mut mixed = vec![0.0f32; d];
        for (st, &sc) in states.iter().zip(scores.iter()) {
            let w = sc * inv_s;
            for i in 0..d {
                mixed[i] += w * st[i];
            }
        }
        outputs.push(mixed);
    }
    outputs
}

/// Rank-`r` cross-pass loop controller matching `inkling2.cpp::control`:
/// `gate = down @ [rms_norm(cur); rms_norm(message)]`
/// `out  = (1 - tanh(forget @ gate)) * cur + tanh(gain @ gate) * message`
pub fn loop_control(
    cur: &[f32],
    message: &[f32],
    down: &[f32],
    gain: &[f32],
    forget: &[f32],
    rank: usize,
    eps: f32,
) -> Vec<f32> {
    let d = cur.len();
    // Matches `inkling2.cpp:295`: `cur` and `message` are RMS-normalized independently
    // as two rows of length `d`, then concatenated side by side into `[norm(cur); norm(message)]`.
    let mut normed = Vec::with_capacity(2 * d);
    normed.extend_from_slice(&rms_norm_vec(cur, None, eps));
    normed.extend_from_slice(&rms_norm_vec(message, None, eps));
    let gate = matvec(down, &normed, rank, 2 * d);
    let g_proj = matvec(gain, &gate, d, rank);
    let f_proj = matvec(forget, &gate, d, rank);
    let mut out = vec![0.0f32; d];
    for i in 0..d {
        out[i] = (1.0 - f_proj[i].tanh()) * cur[i] + g_proj[i].tanh() * message[i];
    }
    out
}

/// Single-token causal depthwise short convolution with residual scaling matching `inkling2.cpp::convolve`.
/// - `static_w`: `[k_conv, channels]` laid out lag `0..k_conv` (newest lag = `k_conv - 1`).
/// - `dyn_taps`: optional `[n_heads, k_conv]` per-head dynamic taps (`lag = 0` = newest input).
/// - `history`: ring of previous `k_conv - 1` vectors (oldest first), updated in place.
pub fn causal_short_conv_step(
    cur: &[f32],
    static_w: &[f32],
    dyn_taps: Option<&[f32]>,
    history: &mut Vec<Vec<f32>>,
    k_conv: usize,
) -> Vec<f32> {
    let ch = cur.len();
    let need_past = k_conv.saturating_sub(1);
    while history.len() < need_past {
        history.insert(0, vec![0.0f32; ch]);
    }
    let mut out = vec![0.0f32; ch];
    // Window [oldest .. newest, cur] of length k_conv
    for tap in 0..k_conv {
        let src = if tap == need_past {
            cur
        } else {
            history[tap].as_slice()
        };
        let w_row = &static_w[tap * ch..(tap + 1) * ch];
        for c in 0..ch {
            out[c] += src[c] * w_row[c];
        }
    }
    if let Some(dt) = dyn_taps {
        let n_heads = (dt.len() / k_conv).max(1);
        let head_ch = ch / n_heads;
        for lag in 0..k_conv {
            // lag 0 = newest (cur), lag > 0 = history[need_past - lag]
            let src = if lag == 0 {
                cur
            } else {
                history[need_past - lag].as_slice()
            };
            for h in 0..n_heads {
                let w = dt[h * k_conv + lag];
                for j in 0..head_ch {
                    let c = h * head_ch + j;
                    out[c] += src[c] * w;
                }
            }
        }
    }
    let scale = 1.0 / (((if dyn_taps.is_some() { 2 } else { 1 }) * k_conv + 1) as f32).sqrt();
    let res: Vec<f32> = cur.iter().zip(out.iter()).map(|(a, b)| (a + b) * scale).collect();

    if need_past > 0 {
        history.remove(0);
        history.push(cur.to_vec());
    }
    res
}

/// Sparse sigmoid-routed MoE FFN with soft-capped `SiTU` activation.
/// - `experts_gate_up`: `[n_experts][2 * inter, d]`
/// - `experts_down`: `[n_experts][d, inter]`
pub fn situ_moe_step(
    x: &[f32],
    router_w: &[f32],
    router_bias: Option<&[f32]>,
    experts_gate_up: &[Vec<f32>],
    experts_down: &[Vec<f32>],
    d: usize,
    inter: usize,
    top_k: usize,
    route_scale: f32,
    gate_cap: f32,
    up_cap: f32,
) -> Vec<f32> {
    let n_exp = experts_gate_up.len();
    let mut raw = matvec(router_w, x, n_exp, d);
    let mut scores = vec![0.0f32; n_exp];
    for i in 0..n_exp {
        let bias = router_bias.map_or(0.0, |b| b[i]);
        scores[i] = sigmoid(raw[i] + bias);
        raw[i] = sigmoid(raw[i]);
    }
    let mut order: Vec<usize> = (0..n_exp).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    order.truncate(top_k.min(n_exp));
    let w_sum: f32 = order.iter().map(|&e| raw[e]).sum::<f32>().max(1e-20);

    let mut acc = vec![0.0f32; d];
    for e in order {
        let wt = (raw[e] / w_sum) * route_scale;
        let gu = matvec(&experts_gate_up[e], x, 2 * inter, d);
        let mut h = vec![0.0f32; inter];
        for i in 0..inter {
            let g_raw = gu[i];
            let u_raw = gu[inter + i];
            let act = gate_cap * (g_raw / gate_cap).tanh() * sigmoid(g_raw);
            let u = up_cap * (u_raw / up_cap).tanh();
            h[i] = act * u;
        }
        let down = matvec(&experts_down[e], &h, d, inter);
        for i in 0..d {
            acc[i] += wt * down[i];
        }
    }
    acc
}

// ─── Model & State Structures ───────────────────────────────────────────────

#[derive(Debug, Clone)]
pub struct Inkling2LayerWeights {
    pub attn_res_query: Vec<f32>, // [3, d] (only query 0 used for SWA without loop msg)
    pub attn_norm: Vec<f32>,      // [d]
    pub wq: Vec<f32>,             // [n_head * head_dim, d]
    pub wk: Vec<f32>,             // [n_kv * head_dim, d]
    pub wv: Vec<f32>,             // [n_kv * head_dim, d]
    pub wo: Vec<f32>,             // [d, n_head * head_dim]
    pub wqkv_gate: Vec<f32>,      // [n_head * head_dim, d]
    pub attn_k_conv: Vec<f32>,    // [k_conv, kv_dim]
    pub attn_v_conv: Vec<f32>,    // [k_conv, kv_dim]
    pub attn_post_conv: Vec<f32>, // [k_conv, d]
    pub attn_sink_proj: Vec<f32>, // [n_head, d]
    pub attn_rel: Vec<f32>,       // [n_head * d_rel, d]
    pub attn_rel_bias: Vec<f32>,  // [rel_extent, d_rel]
    pub ffn_res_query: Vec<f32>,  // [d]
    pub ffn_norm: Vec<f32>,       // [d]
    pub ffn_gate_inp: Vec<f32>,   // [n_exp, d]
    pub ffn_exp_bias: Option<Vec<f32>>,
    pub ffn_gate_up_exps: Vec<Vec<f32>>, // [n_exp][2*inter, d]
    pub ffn_down_exps: Vec<Vec<f32>>,    // [n_exp][d, inter]
    pub ffn_post_conv: Vec<f32>,         // [k_conv, d]
}

#[derive(Debug, Clone)]
pub struct Inkling2LoopCtrlWeights {
    pub msg_query: Vec<f32>,      // [4, d] (Q, K, V, FFN)
    pub ctrl_down: [Vec<f32>; 4], // [rank, 2*d]
    pub ctrl_gain: [Vec<f32>; 4], // [d, rank]
    pub ctrl_forget: [Vec<f32>; 4], // [d, rank]
}

#[derive(Debug, Clone)]
pub struct Inkling2SlotState {
    pub k_cache: Vec<Vec<f32>>, // [t][kv_dim]
    pub v_cache: Vec<Vec<f32>>, // [t][kv_dim]
    pub k_conv_hist: Vec<Vec<f32>>,
    pub v_conv_hist: Vec<Vec<f32>>,
    pub attn_conv_hist: Vec<Vec<f32>>,
    pub ffn_conv_hist: Vec<Vec<f32>>,
}

impl Inkling2SlotState {
    pub fn empty() -> Self {
        Self {
            k_cache: Vec::new(),
            v_cache: Vec::new(),
            k_conv_hist: Vec::new(),
            v_conv_hist: Vec::new(),
            attn_conv_hist: Vec::new(),
            ffn_conv_hist: Vec::new(),
        }
    }
}

use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_GPU_SESSION_ID: AtomicU64 = AtomicU64::new(1);

fn next_gpu_session_id() -> u64 {
    NEXT_GPU_SESSION_ID.fetch_add(1, Ordering::Relaxed)
}

#[derive(Debug)]
pub struct Inkling2LoopState {
    pub slots: Vec<Inkling2SlotState>,
    pub pos: usize,
    /// Monotonic session tag for device-resident GPU KV cache reuse.
    pub gpu_session_id: u64,
    /// Token IDs processed so far (allows seamless GPU KV re-sync on cloned/switched sessions).
    pub token_ids: Vec<u32>,
}

impl Clone for Inkling2LoopState {
    fn clone(&self) -> Self {
        Self {
            slots: self.slots.clone(),
            pos: self.pos,
            gpu_session_id: next_gpu_session_id(),
            token_ids: self.token_ids.clone(),
        }
    }
}

impl Inkling2LoopState {
    pub fn new(cfg: &Inkling2LoopConfig) -> Self {
        Self {
            slots: (0..cfg.virtual_layers()).map(|_| Inkling2SlotState::empty()).collect(),
            pos: 0,
            gpu_session_id: next_gpu_session_id(),
            token_ids: Vec::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Inkling2LoopModel {
    pub cfg: Inkling2LoopConfig,
    pub tok_embd: Vec<f32>,        // [vocab_padded, d]
    pub tok_norm: Vec<f32>,        // [d]
    pub layers: Vec<Inkling2LayerWeights>, // len = num_hidden_layers
    pub loop_ctrls: Vec<Inkling2LoopCtrlWeights>, // len = core_end - core_start
    pub output_res_query: Vec<f32>, // [d]
    pub output_norm: Vec<f32>,     // [d]
    pub output: Vec<f32>,          // [vocab_padded, d]
}

impl Inkling2LoopModel {
    fn run_layer(
        &self,
        slot_state: &mut Inkling2SlotState,
        phys: usize,
        pos: usize,
        cur_in: &[f32],
        blocks: &mut Vec<Vec<f32>>,
        messages: Option<&[Vec<f32>]>,
        ctrl: Option<&Inkling2LoopCtrlWeights>,
    ) -> Vec<f32> {
        let c = &self.cfg;
        let d = c.hidden_size;
        let l = &self.layers[phys];
        let is_swa = c.is_swa(phys);
        let q_dim = c.num_attention_heads * c.head_dim;
        let kv_dim = c.num_kv_heads * c.head_dim;
        let tau = if !is_swa {
            let ratio = ((pos + 1) as f32 / c.log_scale_floor.max(1) as f32).max(1.0);
            1.0 + c.log_scale_alpha * ratio.ln()
        } else {
            1.0
        };

        let inp_sa = cur_in.to_vec();
        let mixed = attn_res_mix(blocks, cur_in, &l.attn_res_query, 3, d, c.rms_norm_eps);
        let mut inputs = if is_swa {
            [mixed[0].clone(), mixed[0].clone(), mixed[0].clone()]
        } else {
            [mixed[0].clone(), mixed[1].clone(), mixed[2].clone()]
        };
        if let (Some(msgs), Some(lc)) = (messages, ctrl) {
            for j in 0..3 {
                inputs[j] = loop_control(
                    &inputs[j],
                    &msgs[j],
                    &lc.ctrl_down[j],
                    &lc.ctrl_gain[j],
                    &lc.ctrl_forget[j],
                    c.gate_rank,
                    c.rms_norm_eps,
                );
            }
        }
        let normed: [Vec<f32>; 3] = [
            rms_norm_vec(&inputs[0], Some(&l.attn_norm), c.rms_norm_eps),
            rms_norm_vec(&inputs[1], Some(&l.attn_norm), c.rms_norm_eps),
            rms_norm_vec(&inputs[2], Some(&l.attn_norm), c.rms_norm_eps),
        ];

        // Q, K, V, Rel projections + causal sconv on K, V
        let q_raw = matvec(&l.wq, &normed[0], q_dim, d);
        let k_raw = causal_short_conv_step(
            &matvec(&l.wk, &normed[1], kv_dim, d),
            &l.attn_k_conv,
            None,
            &mut slot_state.k_conv_hist,
            c.sconv_kernel_size,
        );
        let v_raw = causal_short_conv_step(
            &matvec(&l.wv, &normed[2], kv_dim, d),
            &l.attn_v_conv,
            None,
            &mut slot_state.v_conv_hist,
            c.sconv_kernel_size,
        );
        let r_raw = matvec(&l.attn_rel, &normed[0], c.num_attention_heads * c.d_rel, d);
        let sinks = matvec(&l.attn_sink_proj, &normed[0], c.num_attention_heads, d);

        let mut q_heads = vec![0.0f32; q_dim];
        for h in 0..c.num_attention_heads {
            let mut qh = l2_clip_vec(&q_raw[h * c.head_dim..(h + 1) * c.head_dim], None, c.qk_l2_clip);
            if !is_swa {
                for v in &mut qh { *v *= tau; }
            }
            q_heads[h * c.head_dim..(h + 1) * c.head_dim].copy_from_slice(&qh);
        }
        let mut k_heads = vec![0.0f32; kv_dim];
        let mut v_heads = vec![0.0f32; kv_dim];
        for kh in 0..c.num_kv_heads {
            let ksl = l2_clip_vec(&k_raw[kh * c.head_dim..(kh + 1) * c.head_dim], None, c.qk_l2_clip);
            let vsl = rms_norm_vec(&v_raw[kh * c.head_dim..(kh + 1) * c.head_dim], None, c.rms_norm_eps);
            k_heads[kh * c.head_dim..(kh + 1) * c.head_dim].copy_from_slice(&ksl);
            v_heads[kh * c.head_dim..(kh + 1) * c.head_dim].copy_from_slice(&vsl);
        }
        slot_state.k_cache.push(k_heads);
        slot_state.v_cache.push(v_heads);

        // GQA attention with relative bias + learned sink logit
        let gqa = c.num_attention_heads / c.num_kv_heads;
        let inv_sqrt_hd = 1.0 / (c.head_dim as f32).sqrt();
        let t_end = slot_state.k_cache.len();
        let t_start = if is_swa {
            t_end.saturating_sub(c.sliding_window_size)
        } else {
            0
        };
        let mut attn_out = vec![0.0f32; q_dim];
        for h in 0..c.num_attention_heads {
            let kh = h / gqa;
            let qh = &q_heads[h * c.head_dim..(h + 1) * c.head_dim];
            let mut rh = l2_clip_vec(&r_raw[h * c.d_rel..(h + 1) * c.d_rel], None, c.rel_l2_clip);
            if !is_swa {
                for v in &mut rh { *v *= tau; }
            }
            let sink_t = sinks[h];
            let mut logits = Vec::with_capacity(t_end - t_start + 1);
            for t in t_start..t_end {
                let kvec = &slot_state.k_cache[t][kh * c.head_dim..(kh + 1) * c.head_dim];
                let dist = (t_end - 1 - t).min(c.rel_extent.saturating_sub(1));
                let rel_b = dot(&l.attn_rel_bias[dist * c.d_rel..(dist + 1) * c.d_rel], &rh);
                logits.push(dot(qh, kvec) * inv_sqrt_hd + rel_b - sink_t);
            }
            // Zero sink slot
            logits.push(0.0);
            let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for v in &mut logits {
                *v = (*v - max_l).exp();
                sum += *v;
            }
            let inv_s = 1.0 / sum.max(1e-12);
            let out_h = &mut attn_out[h * c.head_dim..(h + 1) * c.head_dim];
            for (idx, t) in (t_start..t_end).enumerate() {
                let w = logits[idx] * inv_s;
                let vvec = &slot_state.v_cache[t][kh * c.head_dim..(kh + 1) * c.head_dim];
                for j in 0..c.head_dim {
                    out_h[j] += w * vvec[j];
                }
            }
        }

        let gate = matvec(&l.wqkv_gate, &normed[0], q_dim, d);
        for i in 0..q_dim {
            attn_out[i] *= sigmoid(gate[i]);
        }
        let attn_proj = causal_short_conv_step(
            &matvec(&l.wo, &attn_out, d, q_dim),
            &l.attn_post_conv,
            None,
            &mut slot_state.attn_conv_hist,
            c.sconv_kernel_size,
        );

        let mut cur = attn_proj;
        if phys % c.attn_res_block_size == 0 {
            blocks.push(inp_sa);
        } else {
            for i in 0..d {
                cur[i] += inp_sa[i];
            }
        }

        // MoE FFN with AttnRes + loop control + post sconv
        let ffn_inp = cur.clone();
        let mut ffn_x = attn_res_mix(blocks, &cur, &l.ffn_res_query, 1, d, c.rms_norm_eps).pop().unwrap();
        if let (Some(msgs), Some(lc)) = (messages, ctrl) {
            ffn_x = loop_control(
                &ffn_x,
                &msgs[3],
                &lc.ctrl_down[3],
                &lc.ctrl_gain[3],
                &lc.ctrl_forget[3],
                c.gate_rank,
                c.rms_norm_eps,
            );
        }
        let ffn_n = rms_norm_vec(&ffn_x, Some(&l.ffn_norm), c.rms_norm_eps);
        let moe_out = situ_moe_step(
            &ffn_n,
            &l.ffn_gate_inp,
            l.ffn_exp_bias.as_deref(),
            &l.ffn_gate_up_exps,
            &l.ffn_down_exps,
            d,
            c.intermediate_size,
            c.num_experts_per_tok,
            c.route_scale,
            c.mlp_gate_softcap,
            c.mlp_up_softcap,
        );
        let ffn_conv = causal_short_conv_step(
            &moe_out,
            &l.ffn_post_conv,
            None,
            &mut slot_state.ffn_conv_hist,
            c.sconv_kernel_size,
        );
        let mut out = vec![0.0f32; d];
        for i in 0..d {
            out[i] = ffn_inp[i] + ffn_conv[i];
        }
        out
    }

    /// Run one token through the full looped transformer and return:
    /// `(unpadded_logits, residual_taps_at_cfg_tap_layers)`.
    pub fn forward_step_with_taps(
        &self,
        state: &mut Inkling2LoopState,
        token_id: u32,
    ) -> (Vec<f32>, Vec<(usize, Vec<f32>)>) {
        let c = &self.cfg;
        let d = c.hidden_size;
        let pos = state.pos;
        let tok = (token_id as usize).min(c.vocab_size_padded.saturating_sub(1));
        let mut cur = rms_norm_vec(
            &self.tok_embd[tok * d..(tok + 1) * d],
            Some(&self.tok_norm),
            c.rms_norm_eps,
        );
        let mut blocks: Vec<Vec<f32>> = Vec::new();
        let mut taps = Vec::new();
        let mut visit = 0usize;

        // 1. Prelude: 0..core_start
        for phys in 0..c.core_start {
            if c.tap_layers.contains(&visit) { taps.push((visit, cur.clone())); }
            visit += 1;
            cur = self.run_layer(&mut state.slots[phys], phys, pos, &cur, &mut blocks, None, None);
        }

        // 2. Looped core: core_start..core_end executed `num_passes` times
        let prelude = cur.clone();
        let prelude_blocks = blocks.clone();
        for pass in 0..c.num_passes {
            let mut bank: Vec<Vec<f32>> = Vec::new();
            let mut bank_out: Vec<f32> = Vec::new();
            if pass > 0 {
                let skip = prelude_blocks.len() + 1;
                if blocks.len() > skip {
                    bank = blocks[skip..].to_vec();
                }
                bank_out = cur.clone();
                cur = prelude.clone();
                blocks = prelude_blocks.clone();
            }
            for phys in c.core_start..c.core_end {
                let slot = if pass == 0 {
                    phys
                } else {
                    c.num_hidden_layers + (pass - 1) * (c.core_end - c.core_start) + (phys - c.core_start)
                };
                if c.tap_layers.contains(&visit) { taps.push((visit, cur.clone())); }
                visit += 1;
                if pass == 0 {
                    cur = self.run_layer(&mut state.slots[slot], phys, pos, &cur, &mut blocks, None, None);
                } else {
                    let lc = &self.loop_ctrls[phys - c.core_start];
                    let msgs = attn_res_mix(&bank, &bank_out, &lc.msg_query, 4, d, c.rms_norm_eps);
                    cur = self.run_layer(
                        &mut state.slots[slot],
                        phys,
                        pos,
                        &cur,
                        &mut blocks,
                        Some(&msgs),
                        Some(lc),
                    );
                }
            }
        }

        // 3. Coda: core_end..num_hidden_layers
        for phys in c.core_end..c.num_hidden_layers {
            if c.tap_layers.contains(&visit) { taps.push((visit, cur.clone())); }
            visit += 1;
            cur = self.run_layer(&mut state.slots[phys], phys, pos, &cur, &mut blocks, None, None);
        }

        // Output head with AttnRes + RMSNorm + softcapping + unpadded slice
        let mixed = attn_res_mix(&blocks, &cur, &self.output_res_query, 1, d, c.rms_norm_eps).pop().unwrap();
        let h_final = rms_norm_vec(&mixed, Some(&self.output_norm), c.rms_norm_eps);
        if c.tap_layers.contains(&visit) { taps.push((visit, h_final.clone())); }

        let mut logits = matvec(&self.output, &h_final, c.vocab_size_unpadded, d);
        if c.final_logit_softcapping > 0.0 {
            let cap = c.final_logit_softcapping;
            for v in &mut logits {
                *v = cap * (*v / cap).tanh();
            }
        }
        state.pos += 1;
        (logits, taps)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_tiny_model(num_passes: usize) -> Inkling2LoopModel {
        let cfg = Inkling2LoopConfig {
            hidden_size: 8,
            num_hidden_layers: 4,
            vocab_size_padded: 12,
            vocab_size_unpadded: 10,
            num_attention_heads: 2,
            num_kv_heads: 1,
            head_dim: 4,
            d_rel: 2,
            rel_extent: 8,
            sliding_window_size: 4,
            local_layer_ids: vec![0, 1, 2],
            attn_res_block_size: 2,
            sconv_kernel_size: 2,
            n_routed_experts: 2,
            num_experts_per_tok: 1,
            intermediate_size: 4,
            rms_norm_eps: 1e-6,
            qk_l2_clip: 8.0,
            rel_l2_clip: 4.0,
            log_scale_floor: 2,
            log_scale_alpha: 0.1,
            mlp_gate_softcap: 4.0,
            mlp_up_softcap: 25.0,
            route_scale: 1.0,
            final_logit_softcapping: 30.0,
            core_start: 1,
            core_end: 3,
            num_passes,
            gate_rank: 2,
            tap_layers: vec![0, 2, 4],
        };
        let det = |n: usize, seed: f32| -> Vec<f32> {
            (0..n).map(|i| ((i as f32 + seed) * 0.37).sin() * 0.25).collect()
        };
        let d = cfg.hidden_size;
        let qd = cfg.num_attention_heads * cfg.head_dim;
        let kvd = cfg.num_kv_heads * cfg.head_dim;
        let layers = (0..cfg.num_hidden_layers)
            .map(|i| {
                let s = i as f32 * 3.1 + 1.0;
                Inkling2LayerWeights {
                    attn_res_query: det(3 * d, s),
                    attn_norm: vec![1.0; d],
                    wq: det(qd * d, s + 0.1),
                    wk: det(kvd * d, s + 0.2),
                    wv: det(kvd * d, s + 0.3),
                    wo: det(d * qd, s + 0.4),
                    wqkv_gate: det(qd * d, s + 0.5),
                    attn_k_conv: det(cfg.sconv_kernel_size * kvd, s + 0.6),
                    attn_v_conv: det(cfg.sconv_kernel_size * kvd, s + 0.7),
                    attn_post_conv: det(cfg.sconv_kernel_size * d, s + 0.8),
                    attn_sink_proj: det(cfg.num_attention_heads * d, s + 0.9),
                    attn_rel: det(cfg.num_attention_heads * cfg.d_rel * d, s + 1.1),
                    attn_rel_bias: det(cfg.rel_extent * cfg.d_rel, s + 1.2),
                    ffn_res_query: det(d, s + 1.3),
                    ffn_norm: vec![1.0; d],
                    ffn_gate_inp: det(cfg.n_routed_experts * d, s + 1.4),
                    ffn_exp_bias: Some(vec![0.05; cfg.n_routed_experts]),
                    ffn_gate_up_exps: (0..cfg.n_routed_experts).map(|e| det(2 * cfg.intermediate_size * d, s + 2.0 + e as f32)).collect(),
                    ffn_down_exps: (0..cfg.n_routed_experts).map(|e| det(d * cfg.intermediate_size, s + 4.0 + e as f32)).collect(),
                    ffn_post_conv: det(cfg.sconv_kernel_size * d, s + 1.5),
                }
            })
            .collect();
        let loop_ctrls = (cfg.core_start..cfg.core_end)
            .map(|i| {
                let s = 20.0 + i as f32 * 5.0;
                Inkling2LoopCtrlWeights {
                    msg_query: det(4 * d, s),
                    ctrl_down: std::array::from_fn(|c| det(cfg.gate_rank * 2 * d, s + c as f32 + 0.2)),
                    ctrl_gain: std::array::from_fn(|c| det(d * cfg.gate_rank, s + c as f32 + 0.5)),
                    ctrl_forget: std::array::from_fn(|c| det(d * cfg.gate_rank, s + c as f32 + 0.8)),
                }
            })
            .collect();
        Inkling2LoopModel {
            tok_embd: det(cfg.vocab_size_padded * d, 0.3),
            tok_norm: vec![1.0; d],
            layers,
            loop_ctrls,
            output_res_query: det(d, 9.0),
            output_norm: vec![1.0; d],
            output: det(cfg.vocab_size_padded * d, 11.0),
            cfg,
        }
    }

    #[test]
    fn inkling2_mini_config_and_kv_budget() {
        let cfg = Inkling2LoopConfig::mini_26b();
        assert_eq!(cfg.virtual_layers(), 48);
        let b = cfg.kv_budget();
        assert_eq!(b.total_layers, 48);
        // 4 global physical layers: 5 (1 pass), 11 (3 passes), 17 (3 passes), 23 (1 pass) = 8 global virtual layers
        assert_eq!(b.global_layers, 8);
        assert_eq!(b.sliding_layers, 40);

        let sample = serde_json::json!({
            "text_config": {
                "hidden_size": 2304,
                "num_hidden_layers": 24,
                "vocab_size": 201024,
                "unpadded_vocab_size": 200058,
                "num_attention_heads": 24,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "sliding_window_size": 1024,
                "local_layer_ids": [0, 1, 2],
                "n_routed_experts": 128,
                "num_experts_per_tok": 8,
                "intermediate_size": 1152,
                "loop_config": { "core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 64 }
            },
            "mtp_config": { "target_layer_ids": [5, 23, 41, 48] }
        });
        let parsed = Inkling2LoopConfig::from_hf_json(&sample).expect("parse hf json");
        assert_eq!(parsed.virtual_layers(), 48);
        assert_eq!(parsed.tap_layers, vec![5, 23, 41, 48]);
    }

    #[test]
    fn inkling2_l2_clip_and_attn_res_math() {
        let big = vec![3.0f32, 4.0f32];
        let clipped = l2_clip_vec(&big, None, 2.5);
        let norm = clipped.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm - 2.5).abs() < 1e-5, "norm={norm}");

        let blocks = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        let cur = vec![0.5, 0.5];
        let mixed = attn_res_mix(&blocks, &cur, &[1.0, 0.0], 1, 2, 1e-6);
        assert_eq!(mixed.len(), 1);
        assert!(mixed[0].iter().all(|v| v.is_finite()));
        assert!(mixed[0][0] > mixed[0][1]);
    }

    #[test]
    fn inkling2_loop_forward_and_loop_causality() {
        let m1 = mk_tiny_model(1);
        let m3 = mk_tiny_model(3);
        let mut s1 = Inkling2LoopState::new(&m1.cfg);
        let mut s3 = Inkling2LoopState::new(&m3.cfg);

        let mut l1 = Vec::new();
        let mut l3 = Vec::new();
        let mut last_taps = Vec::new();
        for tok in [1u32, 3, 7] {
            let (o1, _) = m1.forward_step_with_taps(&mut s1, tok);
            let (o3, taps) = m3.forward_step_with_taps(&mut s3, tok);
            l1 = o1;
            l3 = o3;
            last_taps = taps;
        }
        assert_eq!(l1.len(), 10);
        assert_eq!(l3.len(), 10);
        assert!(l3.iter().all(|v| v.is_finite() && v.abs() <= 30.0));
        let tap_ids: Vec<usize> = last_taps.iter().map(|(id, _)| *id).collect();
        assert_eq!(tap_ids, vec![0, 2, 4]);
        let diff = l1.iter().zip(&l3).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(diff > 1e-4, "loop passes 1 vs 3 should produce different logits, diff={diff}");
    }
}
