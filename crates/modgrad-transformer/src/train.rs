//! Training loop: forward + backward + optimizer step.
//!
//! Manual backward pass (no autograd framework):
//!   - Each module has a `backward` method that computes gradients
//!   - Gradient buffers are pre-allocated per layer
//!   - Gradient checkpointing: recompute activations instead of storing all
//!   - Optimizer: AdamW for embeddings/scalars, Muon for weight matrices
//!
//! Memory layout for large models:
//!   - Weights: CPU RAM (via WeightOffloader), streamed to VRAM per-layer
//!   - Gradients: CPU RAM, accumulated per micro-batch
//!   - Optimizer state: CPU RAM (AdamW moments, Muon momentum+variance)
//!   - Activations: VRAM during forward, recomputed during backward (checkpointing)

use super::config::GptConfig;
use super::offload::{WeightOffloader, LayerOffsets};
use super::optim::adamw::AdamW;
use super::optim::muon::Muon;
use super::ops::TransformerOps;

/// Per-layer gradient buffers (same layout as layer weights).
pub struct LayerGradients {
    /// Concatenated gradients: [wq|wk|wv|wo|fc|proj], same layout as CpuLayerWeights.
    pub data: Vec<f32>,
    pub offsets: LayerOffsets,
}

impl LayerGradients {
    pub fn new(offsets: LayerOffsets) -> Self {
        Self {
            data: vec![0.0; offsets.total_elems],
            offsets,
        }
    }

    pub fn zero(&mut self) {
        self.data.fill(0.0);
    }

    pub fn wq_mut(&mut self) -> &mut [f32] {
        let o = &self.offsets;
        &mut self.data[o.wq..o.wk]
    }

    pub fn wk_mut(&mut self) -> &mut [f32] {
        let o = &self.offsets;
        &mut self.data[o.wk..o.wv]
    }

    pub fn wv_mut(&mut self) -> &mut [f32] {
        let o = &self.offsets;
        &mut self.data[o.wv..o.wo]
    }

    pub fn wo_mut(&mut self) -> &mut [f32] {
        let o = &self.offsets;
        &mut self.data[o.wo..o.mlp_fc]
    }

    pub fn mlp_fc_mut(&mut self) -> &mut [f32] {
        let o = &self.offsets;
        &mut self.data[o.mlp_fc..o.mlp_proj]
    }

    pub fn mlp_proj_mut(&mut self) -> &mut [f32] {
        let o = &self.offsets;
        &mut self.data[o.mlp_proj..o.total_elems]
    }
}

/// Gradient buffers for the full model.
pub struct ModelGradients {
    /// Per-layer gradients.
    pub layers: Vec<LayerGradients>,
    /// Token embedding gradients: [vocab_size * model_dim].
    pub embed: Vec<f32>,
    /// LM head gradients: [vocab_size * model_dim].
    pub lm_head: Vec<f32>,
    /// Final norm scale gradients: [model_dim].
    pub norm_scale: Vec<f32>,
    /// Smear gate gradients.
    pub smear_gate: Vec<f32>,
    /// Per-layer attention output gate gradients; sized to the
    /// offloader's gates on the first backward (empty = no gates).
    pub attn_gate: Vec<Vec<f32>>,
    /// Ouro-style exit-gate weight gradients `[model_dim]` (empty when `!has_exit_gate`).
    pub exit_gate_w: Vec<f32>,
    /// Ouro-style exit-gate bias gradient.
    pub exit_gate_b: f32,
}

impl ModelGradients {
    pub fn new(config: &GptConfig) -> Self {
        let md = config.model_dim.get();
        let kv_dim = config.num_kv_heads.get() * config.head_dim.get();
        let mlp_dim = config.mlp_dim.get();
        let vocab = config.vocab_size.get();
        let offsets = LayerOffsets::compute(md, kv_dim, mlp_dim);

        Self {
            layers: (0..config.num_layers.get())
                .map(|_| LayerGradients::new(offsets))
                .collect(),
            embed: vec![0.0; vocab * md],
            lm_head: vec![0.0; vocab * md],
            norm_scale: vec![0.0; md],
            smear_gate: vec![0.0; md * config.smear.gate_channels],
            attn_gate: Vec::new(),
            exit_gate_w: if config.has_exit_gate { vec![0.0; md] } else { Vec::new() },
            exit_gate_b: 0.0,
        }
    }

    /// Match `attn_gate` buffers to `gates` (allocating zeros on mismatch).
    fn fit_attn_gates(&mut self, gates: &[crate::attn_gate::AttnOutGate]) {
        let fits = self.attn_gate.len() == gates.len()
            && self.attn_gate.iter().zip(gates).all(|(g, w)| g.len() == w.weight.len());
        if !fits {
            self.attn_gate = gates.iter().map(|w| vec![0.0; w.weight.len()]).collect();
        }
    }

    /// Match `exit_gate_w` length to `offloader.exit_gate_w`.
    fn fit_exit_gate(&mut self, weight: &[f32]) {
        if self.exit_gate_w.len() != weight.len() {
            self.exit_gate_w = vec![0.0; weight.len()];
        }
    }

    /// Zero all gradients (before accumulation).
    pub fn zero(&mut self) {
        for lg in &mut self.layers {
            lg.zero();
        }
        self.embed.fill(0.0);
        self.lm_head.fill(0.0);
        self.norm_scale.fill(0.0);
        self.smear_gate.fill(0.0);
        for g in &mut self.attn_gate { g.fill(0.0); }
        self.exit_gate_w.fill(0.0);
        self.exit_gate_b = 0.0;
    }

    /// Scale all gradients (for gradient averaging over micro-batches).
    pub fn scale(&mut self, factor: f32) {
        for lg in &mut self.layers {
            for v in &mut lg.data { *v *= factor; }
        }
        for v in &mut self.embed { *v *= factor; }
        for v in &mut self.lm_head { *v *= factor; }
        for v in &mut self.norm_scale { *v *= factor; }
        for v in &mut self.smear_gate { *v *= factor; }
        for v in self.attn_gate.iter_mut().flatten() { *v *= factor; }
        for v in &mut self.exit_gate_w { *v *= factor; }
        self.exit_gate_b *= factor;
    }
}

/// Per-layer optimizer state.
struct LayerOptimizers {
    /// Muon for weight matrices (wq, wk, wv, wo, mlp_fc, mlp_proj).
    wq: Muon,
    wk: Muon,
    wv: Muon,
    wo: Muon,
    mlp_fc: Muon,
    mlp_proj: Muon,
}

/// Full model optimizer state.
pub struct ModelOptimizer {
    /// Per-layer Muon optimizers.
    layers: Vec<LayerOptimizers>,
    /// AdamW for embeddings.
    embed_opt: AdamW,
    /// AdamW for LM head.
    lm_head_opt: AdamW,
    /// AdamW for norm scale.
    #[allow(dead_code)] // reserved: norm/smear param updates land in a follow-up
    norm_opt: AdamW,
    /// AdamW for smear gate.
    #[allow(dead_code)] // reserved: norm/smear param updates land in a follow-up
    smear_opt: AdamW,
    /// AdamW per attention output gate; created on the first step that
    /// sees gates.
    attn_gate_opt: Vec<AdamW>,
    /// AdamW for Ouro exit-gate weight `[model_dim]`.
    exit_gate_w_opt: Option<AdamW>,
    /// AdamW for Ouro exit-gate scalar bias.
    exit_gate_b_opt: Option<AdamW>,
    /// Base learning rates (AdamW, Muon) that `set_lr_mul` scales.
    base_lr: f32,
    base_muon_lr: f32,
    lr_mul: f32,
}

impl ModelOptimizer {
    pub fn new(config: &GptConfig, lr: f32, muon_lr: f32) -> Self {
        let md = config.model_dim.get();
        let kv_dim = config.num_kv_heads.get() * config.head_dim.get();
        let mlp_dim = config.mlp_dim.get();
        let vocab = config.vocab_size.get();

        let layers = (0..config.num_layers.get()).map(|_| {
            LayerOptimizers {
                wq: Muon::new(md, md, muon_lr),
                wk: Muon::new(kv_dim, md, muon_lr),
                wv: Muon::new(kv_dim, md, muon_lr),
                wo: Muon::new(md, md, muon_lr),
                mlp_fc: Muon::new(mlp_dim, md, muon_lr),
                mlp_proj: Muon::new(md, mlp_dim, muon_lr),
            }
        }).collect();

        let (exit_gate_w_opt, exit_gate_b_opt) = if config.has_exit_gate {
            (
                Some(AdamW::new(md, lr).with_weight_decay(0.0)),
                Some(AdamW::new(1, lr).with_weight_decay(0.0)),
            )
        } else {
            (None, None)
        };

        Self {
            layers,
            embed_opt: AdamW::new(vocab * md, lr),
            lm_head_opt: AdamW::new(vocab * md, lr),
            norm_opt: AdamW::new(md, lr).with_weight_decay(0.0),
            smear_opt: AdamW::new(md * config.smear.gate_channels, lr),
            attn_gate_opt: Vec::new(),
            exit_gate_w_opt,
            exit_gate_b_opt,
            base_lr: lr,
            base_muon_lr: muon_lr,
            lr_mul: 1.0,
        }
    }

    /// Scale every group's learning rate to `mul ×` its base (for a
    /// scheduler such as `WarmupStableDecay::multiplier`).
    pub fn set_lr_mul(&mut self, mul: f32) {
        assert!(mul >= 0.0 && mul.is_finite(), "lr multiplier must be finite and ≥ 0");
        self.lr_mul = mul;
        let (lr, muon_lr) = (self.base_lr * mul, self.base_muon_lr * mul);
        for o in [&mut self.embed_opt, &mut self.lm_head_opt, &mut self.norm_opt, &mut self.smear_opt] {
            o.lr = lr;
        }
        for o in &mut self.attn_gate_opt { o.lr = lr; }
        if let Some(o) = &mut self.exit_gate_w_opt { o.lr = lr; }
        if let Some(o) = &mut self.exit_gate_b_opt { o.lr = lr; }
        for l in &mut self.layers {
            for m in [&mut l.wq, &mut l.wk, &mut l.wv, &mut l.wo, &mut l.mlp_fc, &mut l.mlp_proj] {
                m.lr = muon_lr;
            }
        }
    }

    /// Apply one AdamW update to ONLY the Ouro exit gate (Stage II frozen backbone).
    pub fn step_exit_gate_only(
        &mut self,
        offloader: &mut WeightOffloader,
        grads: &ModelGradients,
    ) {
        if offloader.exit_gate_w.is_empty() {
            return;
        }
        assert_eq!(
            grads.exit_gate_w.len(),
            offloader.exit_gate_w.len(),
            "exit gate grads missing: run backward with the same offloader"
        );
        let lr = self.base_lr * self.lr_mul;
        let w_len = offloader.exit_gate_w.len();
        let w_opt = self
            .exit_gate_w_opt
            .get_or_insert_with(|| AdamW::new(w_len, lr).with_weight_decay(0.0));
        let b_opt = self
            .exit_gate_b_opt
            .get_or_insert_with(|| AdamW::new(1, lr).with_weight_decay(0.0));
        w_opt.step(&mut offloader.exit_gate_w, &grads.exit_gate_w);
        let mut b_slice = [offloader.exit_gate_b];
        b_opt.step(&mut b_slice, &[grads.exit_gate_b]);
        offloader.exit_gate_b = b_slice[0];
    }

    /// Apply one optimizer step using accumulated gradients.
    pub fn step(
        &mut self,
        offloader: &mut WeightOffloader,
        grads: &ModelGradients,
        backend: &dyn TransformerOps,
    ) {
        // Embeddings (AdamW)
        self.embed_opt.step(&mut offloader.embed, &grads.embed);
        self.lm_head_opt.step(&mut offloader.lm_head, &grads.lm_head);

        // Ouro exit gate (AdamW, no weight decay)
        self.step_exit_gate_only(offloader, grads);

        // Attention output gates (AdamW, no weight decay: zero is identity-ish)
        if !offloader.attn_gates.is_empty() {
            assert_eq!(grads.attn_gate.len(), offloader.attn_gates.len(),
                "attn gate grads missing: run backward with the same offloader");
            if self.attn_gate_opt.len() != offloader.attn_gates.len() {
                let lr = self.base_lr * self.lr_mul;
                self.attn_gate_opt = offloader.attn_gates.iter()
                    .map(|g| AdamW::new(g.weight.len(), lr).with_weight_decay(0.0))
                    .collect();
            }
            for ((g, o), d) in offloader.attn_gates.iter_mut().zip(&mut self.attn_gate_opt).zip(&grads.attn_gate) {
                o.step(&mut g.weight, d);
            }
        }

        // Per-layer weight matrices (Muon)
        for (i, (lg, lo)) in grads.layers.iter().zip(self.layers.iter_mut()).enumerate() {
            let layer = &mut offloader.layers[i];
            let o = &lg.offsets;

            lo.wq.step(&mut layer.data[o.wq..o.wk], &lg.data[o.wq..o.wk], backend);
            lo.wk.step(&mut layer.data[o.wk..o.wv], &lg.data[o.wk..o.wv], backend);
            lo.wv.step(&mut layer.data[o.wv..o.wo], &lg.data[o.wv..o.wo], backend);
            lo.wo.step(&mut layer.data[o.wo..o.mlp_fc], &lg.data[o.wo..o.mlp_fc], backend);
            lo.mlp_fc.step(
                &mut layer.data[o.mlp_fc..o.mlp_proj],
                &lg.data[o.mlp_fc..o.mlp_proj],
                backend,
            );
            lo.mlp_proj.step(
                &mut layer.data[o.mlp_proj..o.total_elems],
                &lg.data[o.mlp_proj..o.total_elems],
                backend,
            );
        }
    }
}

/// Cross-entropy loss: -log(softmax(logits)[target]).
///
/// Returns (loss, d_logits).
pub fn cross_entropy_loss(logits: &[f32], target: usize) -> (f32, Vec<f32>) {
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|&x| (x - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    let probs: Vec<f32> = exps.iter().map(|&e| e / sum).collect();

    let loss = -(probs[target].max(1e-10)).ln();

    // Gradient: probs - one_hot(target)
    let mut d_logits = probs;
    d_logits[target] -= 1.0;

    (loss, d_logits)
}

/// Backward through lm_head: d_hidden = W^T @ d_logits.
///
/// Also accumulates gradient into d_lm_head: d_W += d_logits ⊗ hidden.
pub fn backward_lm_head(
    d_logits: &[f32],
    hidden: &[f32],
    lm_head: &[f32],
    d_hidden: &mut [f32],
    d_lm_head: &mut [f32],
    vocab: usize,
    model_dim: usize,
) {
    // d_hidden = W^T @ d_logits (transpose of forward: logits = W @ hidden)
    for i in 0..model_dim {
        let mut s = 0.0f32;
        for v in 0..vocab {
            s += lm_head[v * model_dim + i] * d_logits[v];
        }
        d_hidden[i] = s;
    }

    // d_W += d_logits ⊗ hidden (outer product, accumulated)
    for v in 0..vocab {
        for i in 0..model_dim {
            d_lm_head[v * model_dim + i] += d_logits[v] * hidden[i];
        }
    }
}

/// Backward through RMS norm with scale.
///
/// Given forward: y = (x / rms(x)) * scale
/// Computes d_x and accumulates d_scale.
pub fn backward_scaled_rms_norm(
    d_y: &[f32],
    x: &[f32],
    scale: &[f32],
    d_x: &mut [f32],
    d_scale: &mut [f32],
    eps: f32,
) {
    let n = x.len() as f32;
    let ss: f32 = x.iter().map(|v| v * v).sum();
    let rms = (ss / n + eps).sqrt();
    let inv_rms = 1.0 / rms;

    // d_scale += d_y * (x / rms)
    for i in 0..x.len() {
        d_scale[i] += d_y[i] * x[i] * inv_rms;
    }

    // d_x: chain rule through rms normalization
    //   d_x_i = inv_rms * (scale_i * d_y_i - x_normed_i * mean(d_y * scale * x_normed))
    // (The second term used to be missing its `inv_rms` factor, so the
    // gradient was wrong whenever rms(x) != 1 — see the FD test below.)
    let mut dot_dy_xn = 0.0f32;
    for i in 0..x.len() {
        let x_normed = x[i] * inv_rms;
        dot_dy_xn += d_y[i] * scale[i] * x_normed;
    }
    dot_dy_xn /= n;

    for i in 0..x.len() {
        let x_normed = x[i] * inv_rms;
        d_x[i] = inv_rms * (scale[i] * d_y[i] - x_normed * dot_dy_xn);
    }
}

/// Backward through a bias-free linear: y = W @ x.
///
/// Computes d_x = W^T @ d_y and accumulates d_W += d_y ⊗ x.
pub fn backward_linear(
    d_y: &[f32],
    x: &[f32],
    weight: &[f32],
    d_x: &mut [f32],
    d_weight: &mut [f32],
    out_dim: usize,
    in_dim: usize,
) {
    // d_x = W^T @ d_y
    for j in 0..in_dim {
        let mut s = 0.0f32;
        for i in 0..out_dim {
            s += weight[i * in_dim + j] * d_y[i];
        }
        d_x[j] = s;
    }

    // d_W += d_y ⊗ x
    for i in 0..out_dim {
        for j in 0..in_dim {
            d_weight[i * in_dim + j] += d_y[i] * x[j];
        }
    }
}

/// Backward through ReLU²: y = max(0, x)².
/// d_x = d_y * 2 * max(0, x) * (x > 0)
pub fn backward_relu_squared(d_y: &[f32], x: &[f32], d_x: &mut [f32]) {
    for i in 0..x.len() {
        d_x[i] = if x[i] > 0.0 { d_y[i] * 2.0 * x[i] } else { 0.0 };
    }
}

// ─── Attention backward primitives ──────────────────────────

/// Backward through softmax.
///
/// Given forward: p = softmax(s), and d_p (gradient from weighted V sum),
/// compute d_s (gradient w.r.t. pre-softmax scores).
///
/// d_s_i = p_i * (d_p_i - sum_j(p_j * d_p_j))
pub fn backward_softmax(d_p: &[f32], p: &[f32], d_s: &mut [f32]) {
    let dot: f32 = p.iter().zip(d_p.iter()).map(|(pi, di)| pi * di).sum();
    for i in 0..p.len() {
        d_s[i] = p[i] * (d_p[i] - dot);
    }
}

/// Backward through RoPE rotation.
///
/// Forward: [x1', x2'] = [x1*cos - x2*sin, x1*sin + x2*cos]
/// Backward: [d_x1, d_x2] = [d_x1'*cos + d_x2'*sin, -d_x1'*sin + d_x2'*cos]
///
/// (RoPE is an orthogonal rotation — its transpose is the inverse rotation.)
pub fn backward_rope(
    d_head: &[f32],
    cos_table: &[f32],
    sin_table: &[f32],
    d_input: &mut [f32],
    half_dim: usize,
) {
    let (d_left, d_right) = d_head.split_at(half_dim);
    let (out_left, out_right) = d_input.split_at_mut(half_dim);
    for i in 0..half_dim {
        // Inverse rotation (transpose of forward)
        out_left[i]  = d_left[i] * cos_table[i] + d_right[i] * sin_table[i];
        out_right[i] = -d_left[i] * sin_table[i] + d_right[i] * cos_table[i];
    }
}

/// Backward through RMS norm (no learnable params).
///
/// Forward: y = x / sqrt(mean(x²) + eps)
/// Backward: d_x_i = (d_y_i - y_i * mean(d_y * y)) / rms
pub fn backward_rms_norm(
    d_y: &[f32],
    x: &[f32],
    d_x: &mut [f32],
    eps: f32,
) {
    let n = x.len() as f32;
    let ss: f32 = x.iter().map(|v| v * v).sum();
    let rms = (ss / n + eps).sqrt();
    let inv_rms = 1.0 / rms;

    // y = x * inv_rms
    let mut dot_dy_y = 0.0f32;
    for i in 0..x.len() {
        let y_i = x[i] * inv_rms;
        dot_dy_y += d_y[i] * y_i;
    }
    dot_dy_y /= n;

    for i in 0..x.len() {
        let y_i = x[i] * inv_rms;
        d_x[i] = inv_rms * (d_y[i] - y_i * dot_dy_y);
    }
}

/// Full backward through one attention head for a single query position.
///
/// Given saved forward state:
///   - `q_normed`: normalized+scaled+RoPE'd query `[head_dim]`
///   - `k_normed_all`: normalized+scaled K for each attended position `[attn_len, head_dim]`
///   - `v_all`: V for each attended position `[attn_len, head_dim]`
///   - `attn_probs`: softmax output `[attn_len]`
///   - `d_head_out`: gradient from output projection `[head_dim]`
///
/// Computes:
///   - `d_q_pre_rope`: gradient for Q before RoPE `[head_dim]`
///   - `d_k_pre_rope`: gradient for each K before RoPE `[attn_len, head_dim]`
///   - `d_v`: gradient for each V `[attn_len, head_dim]`
pub fn backward_attention_head(
    d_head_out: &[f32],
    q_normed: &[f32],
    k_normed_all: &[f32],
    v_all: &[f32],
    attn_probs: &[f32],
    attn_len: usize,
    head_dim: usize,
    d_v: &mut [f32],
    d_scores: &mut [f32],
    d_q_normed: &mut [f32],
    d_k_normed: &mut [f32],
) {
    // ─── Backward through weighted V sum ────────────────
    // head_out = sum_t(probs[t] * v[t])
    // d_v[t] = probs[t] * d_head_out  (for each attended position)
    // d_probs[t] = dot(d_head_out, v[t])
    let mut d_probs = vec![0.0f32; attn_len];
    for t in 0..attn_len {
        let v_t = &v_all[t * head_dim..(t + 1) * head_dim];
        let mut dot = 0.0f32;
        for i in 0..head_dim {
            d_v[t * head_dim + i] += attn_probs[t] * d_head_out[i];
            dot += d_head_out[i] * v_t[i];
        }
        d_probs[t] = dot;
    }

    // ─── Backward through softmax ───────────────────────
    backward_softmax(&d_probs, attn_probs, d_scores);

    // ─── Backward through QK dot products ───────────────
    // score[t] = dot(q_normed, k_normed[t])
    // d_q_normed += d_scores[t] * k_normed[t]  (accumulated over t)
    // d_k_normed[t] = d_scores[t] * q_normed
    d_q_normed.fill(0.0);
    for t in 0..attn_len {
        let k_t = &k_normed_all[t * head_dim..(t + 1) * head_dim];
        let ds = d_scores[t];
        for i in 0..head_dim {
            d_q_normed[i] += ds * k_t[i];
            d_k_normed[t * head_dim + i] = ds * q_normed[i];
        }
    }
}

/// Training configuration.
pub struct TrainConfig {
    /// Learning rate for embeddings/scalars (AdamW).
    pub lr: f32,
    /// Learning rate for weight matrices (Muon).
    pub muon_lr: f32,
    /// Gradient accumulation steps.
    pub grad_accum_steps: usize,
    /// Whether to use gradient checkpointing.
    pub gradient_checkpointing: bool,
    /// Max gradient norm for clipping.
    pub max_grad_norm: f32,
    /// L1 coefficient on the ReLU² MLP activations — the non-gated
    /// variant of the activation-sparsity recipe (Cetin et al., arXiv
    /// 2603.23198): adds `act_l1 · (1/L) Σ_l (1/(T·H)) Σ |act_l|` to the
    /// objective. 0 = off.
    pub act_l1: f32,
    /// Ouro Stage I entropy-regularization coefficient `β` (`arXiv:2510.25741 Eq. 4`).
    pub loop_kl_beta: f32,
    /// Ouro Stage II mode (`arXiv:2510.25741 §3.4`): freeze the LM backbone and
    /// train only the exit gate against realized loss improvements.
    pub stage2_gate_only: bool,
    /// Ouro Stage II target continuation slope `k` in `σ(k · (I - γ))`.
    pub stage2_slope_k: f32,
    /// Ouro Stage II marginal loss-improvement threshold `γ`.
    pub stage2_threshold_gamma: f32,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            lr: 3e-4,
            muon_lr: 2e-2,
            grad_accum_steps: 1,
            gradient_checkpointing: true,
            max_grad_norm: 1.0,
            act_l1: 0.0,
            loop_kl_beta: 0.05,
            stage2_gate_only: false,
            stage2_slope_k: 50.0,
            stage2_threshold_gamma: 0.005,
        }
    }
}

/// LoopLM metrics captured on the most recent looped training step.
#[derive(Debug, Clone)]
pub struct LoopTrainStats {
    pub task_loss: f32,
    pub entropy: f32,
    pub step_losses: Vec<f32>,
    pub mean_exit_probs: Vec<f32>,
}

// ─── Full training loop ─────────────────────────────────────

/// Full training loop over a dataset.
///
/// This is the top-level entry point that ties together:
///   - DataLoader (batches)
///   - GptModel (forward)
///   - loss.rs (cross_entropy / loop_stage1 / loop_stage2)
///   - Backward pass (train.rs primitives)
///   - ModelOptimizer (step / step_exit_gate_only)
///   - WeightOffloader (weight storage)
pub struct Trainer {
    pub grads: ModelGradients,
    pub optimizer: ModelOptimizer,
    pub config: TrainConfig,
    /// Running average loss for logging.
    pub running_loss: f32,
    /// Total steps completed.
    pub step_count: u64,
    /// Per-layer MLP activation stats from the last step (L0 / L1).
    pub last_mlp_stats: Vec<MlpActStats>,
    /// Per-step loss / exit-distribution stats from the last looped Stage I step.
    pub last_loop_stats: Option<LoopTrainStats>,
}

impl Trainer {
    pub fn new(model_config: &super::config::GptConfig, train_config: TrainConfig) -> Self {
        Self {
            grads: ModelGradients::new(model_config),
            optimizer: ModelOptimizer::new(
                model_config,
                train_config.lr,
                train_config.muon_lr,
            ),
            config: train_config,
            running_loss: 0.0,
            step_count: 0,
            last_mlp_stats: Vec::new(),
            last_loop_stats: None,
        }
    }

    /// Scale both learning rates to `mul ×` their configured values from
    /// the next step on.
    pub fn set_lr_mul(&mut self, mul: f32) {
        self.optimizer.set_lr_mul(mul);
    }

    /// Run one full forward + backward + optimizer step.
    ///
    /// `token_ids`: input sequence `[seq_len]`.
    /// `targets`: target token IDs `[seq_len]`.
    /// `offloader`: weight storage for optimizer step.
    /// `rope`: rotary embeddings.
    /// `norm_scale`: final norm scale weights.
    /// `backend`: compute backend.
    ///
    /// Returns loss for this step.
    pub fn step(
        &mut self,
        token_ids: &[i64],
        targets: &[i64],
        offloader: &mut WeightOffloader,
        config: &super::config::GptConfig,
        rope: &RotaryEmbedding,
        norm_scale: &[f32],
        backend: &dyn TransformerOps,
    ) -> f32 {
        self.step_batch(&[(token_ids, targets)], offloader, config, rope, norm_scale, backend)
    }

    /// One optimizer step over several micro-batches: gradients of each
    /// `(token_ids, targets)` pair are accumulated and averaged before the
    /// clip and update. Sequences may differ in length, so a batch-size /
    /// sequence-length schedule (`modgrad_training::optim::StageSchedule`)
    /// maps directly onto this call. Returns the mean loss.
    pub fn step_batch(
        &mut self,
        micro: &[(&[i64], &[i64])],
        offloader: &mut WeightOffloader,
        config: &super::config::GptConfig,
        rope: &RotaryEmbedding,
        norm_scale: &[f32],
        backend: &dyn TransformerOps,
    ) -> f32 {
        assert!(!micro.is_empty(), "step_batch: no micro-batches");
        let vocab = config.vocab_size.get();

        self.grads.zero();
        let mut loss = 0.0f32;
        let is_looped = config.recurrent_steps > 1
            || config.has_exit_gate
            || self.config.stage2_gate_only;

        if !is_looped {
            self.last_loop_stats = None;
            for &(token_ids, targets) in micro {
                // Forward pass (saves activations)
                let (logits, saved) = forward_train(
                    token_ids, offloader, config, rope, norm_scale, backend,
                );
                let (l, d_logits) = crate::loss::cross_entropy(&logits, targets, vocab);
                loss += l;
                // Backward accumulates into self.grads.
                backward_train_with(
                    &d_logits, token_ids, &saved, offloader, &mut self.grads,
                    config, rope, norm_scale, backend, self.config.act_l1,
                );
                self.last_mlp_stats = saved.mlp_act_stats();
            }
        } else if self.config.stage2_gate_only {
            assert!(
                config.has_exit_gate && config.recurrent_steps > 1,
                "stage2_gate_only requires has_exit_gate = true and recurrent_steps > 1"
            );
            self.last_loop_stats = None;
            let s2_cfg = crate::loss::LoopStage2Config {
                slope_k: self.config.stage2_slope_k,
                threshold_gamma: self.config.stage2_threshold_gamma,
            };
            for &(token_ids, targets) in micro {
                let (logits_per_step, gate_logits_per_step, saved) = forward_train_looped(
                    token_ids, offloader, config, rope, norm_scale, backend,
                );
                let (l, d_gate) = crate::loss::loop_stage2_adaptive_loss(
                    &logits_per_step, &gate_logits_per_step, targets, vocab, s2_cfg,
                );
                loss += l;
                backward_exit_gate_only(&d_gate, &saved, &mut self.grads, config);
                if let Some(last) = saved.steps.last() {
                    self.last_mlp_stats = mlp_act_stats_for(&last.layers, saved.n_positions);
                }
            }
        } else if config.has_exit_gate {
            for &(token_ids, targets) in micro {
                let (logits_per_step, gate_logits_per_step, saved) = forward_train_looped(
                    token_ids, offloader, config, rope, norm_scale, backend,
                );
                let out = crate::loss::loop_stage1_cross_entropy(
                    &logits_per_step, &gate_logits_per_step, targets, vocab, self.config.loop_kl_beta,
                );
                loss += out.total_loss;
                backward_train_looped(
                    &out.d_logits_per_step,
                    Some(&out.d_gate_logits_per_step),
                    token_ids,
                    &saved,
                    offloader,
                    &mut self.grads,
                    config,
                    rope,
                    norm_scale,
                    backend,
                    self.config.act_l1,
                );
                self.last_loop_stats = Some(LoopTrainStats {
                    task_loss: out.task_loss,
                    entropy: out.entropy,
                    step_losses: out.step_losses,
                    mean_exit_probs: out.mean_exit_probs,
                });
                if let Some(last) = saved.steps.last() {
                    self.last_mlp_stats = mlp_act_stats_for(&last.layers, saved.n_positions);
                }
            }
        } else {
            self.last_loop_stats = None;
            for &(token_ids, targets) in micro {
                let (logits_per_step, _gate_logits, saved) = forward_train_looped(
                    token_ids, offloader, config, rope, norm_scale, backend,
                );
                let r_steps = logits_per_step.len();
                let (l, d_last) = crate::loss::cross_entropy(
                    &logits_per_step[r_steps - 1], targets, vocab,
                );
                loss += l;
                let mut d_logits_per_step = vec![vec![0.0f32; d_last.len()]; r_steps];
                d_logits_per_step[r_steps - 1] = d_last;
                backward_train_looped(
                    &d_logits_per_step,
                    None,
                    token_ids,
                    &saved,
                    offloader,
                    &mut self.grads,
                    config,
                    rope,
                    norm_scale,
                    backend,
                    self.config.act_l1,
                );
                if let Some(last) = saved.steps.last() {
                    self.last_mlp_stats = mlp_act_stats_for(&last.layers, saved.n_positions);
                }
            }
        }

        let n = micro.len() as f32;
        loss /= n;
        if micro.len() > 1 {
            self.grads.scale(1.0 / n);
        }

        // Clip and step
        let _norm = clip_grad_norm(&mut self.grads, self.config.max_grad_norm);
        if self.config.stage2_gate_only {
            self.optimizer.step_exit_gate_only(offloader, &self.grads);
        } else {
            self.optimizer.step(offloader, &self.grads, backend);
        }

        // Update running stats
        self.step_count += 1;
        let alpha = 0.99f32;
        self.running_loss = if self.step_count == 1 {
            loss
        } else {
            alpha * self.running_loss + (1.0 - alpha) * loss
        };

        loss
    }
}

// ─── Full training forward + backward ──────────────────────

use super::rope::RotaryEmbedding;

/// Per-layer saved activations (for gradient checkpointing, save only essentials).
pub struct LayerSaved {
    /// Input to this layer [seq_len * md].
    input: Vec<f32>,
    /// Attention normed input [seq_len * md].
    attn_normed: Vec<f32>,
    /// Q, K, V projections.
    q_proj: Vec<f32>,  // [seq_len * md]
    k_proj: Vec<f32>,  // [seq_len * kv_dim]
    v_proj: Vec<f32>,  // [seq_len * kv_dim]
    /// Concatenated attention head outputs, as fed to `wo` [seq_len * md].
    concat_heads: Vec<f32>,
    /// Head outputs before the output gate [seq_len * md]; empty when the
    /// layer has no gate.
    concat_pre_gate: Vec<f32>,
    /// Post-attention residual hidden [seq_len * md].
    post_attn: Vec<f32>,
    /// MLP normed input [seq_len * md].
    mlp_normed: Vec<f32>,
    /// MLP up-projection output (before relu²) [seq_len * mlp_dim].
    mlp_up: Vec<f32>,
    /// MLP activated output (after relu²) [seq_len * mlp_dim].
    mlp_act: Vec<f32>,
    /// Pre-norm attention output `[seq_len * md]` when `sandwich_norm == true`; else empty.
    attn_out_pre_norm: Vec<f32>,
    /// Pre-norm MLP output `[seq_len * md]` when `sandwich_norm == true`; else empty.
    mlp_out_pre_norm: Vec<f32>,
}

/// Per-layer statistics of the ReLU² MLP activations for one sequence.
#[derive(Debug, Clone, Copy, Default)]
pub struct MlpActStats {
    /// Mean over positions of the number of non-zero activations (L0).
    pub l0_mean: f32,
    /// Max over positions of the per-position L0.
    pub l0_max: usize,
    /// `(1/(T·H)) Σ |act|` — this layer's unweighted L1 term.
    pub l1: f32,
}

fn mlp_act_stats_for(layers: &[LayerSaved], n_positions: usize) -> Vec<MlpActStats> {
    let n = n_positions.max(1);
    layers.iter().map(|ls| {
        let h = ls.mlp_act.len() / n;
        let row_l0: Vec<usize> = ls.mlp_act.chunks(h.max(1))
            .map(|r| r.iter().filter(|&&v| v != 0.0).count()).collect();
        let l1: f64 = ls.mlp_act.iter().map(|&v| v.abs() as f64).sum();
        MlpActStats {
            l0_mean: row_l0.iter().sum::<usize>() as f32 / n as f32,
            l0_max: row_l0.iter().copied().max().unwrap_or(0),
            l1: (l1 / ls.mlp_act.len().max(1) as f64) as f32,
        }
    }).collect()
}

impl ForwardSaved {
    /// L0 / L1 of each layer's MLP activations (`relu(fc·x)²`).
    pub fn mlp_act_stats(&self) -> Vec<MlpActStats> {
        mlp_act_stats_for(&self.layers, self.n_positions)
    }

    /// Unweighted penalty `(1/L) Σ_l (1/(T·H)) Σ |act_l|`.
    pub fn mlp_act_l1(&self) -> f32 {
        let st = self.mlp_act_stats();
        if st.is_empty() { return 0.0; }
        st.iter().map(|s| s.l1).sum::<f32>() / st.len() as f32
    }
}

/// All saved state from forward pass.
pub struct ForwardSaved {
    /// Sequence length T.
    n_positions: usize,
    layers: Vec<LayerSaved>,
    /// Post-embed hidden [seq_len * md].
    #[allow(dead_code)] // reserved for embed backward; currently unused
    post_embed: Vec<f32>,
    /// Pre-lm_head hidden (after final norm) [seq_len * md].
    final_hidden: Vec<f32>,
    /// Pre-norm hidden (before final norm) [seq_len * md].
    pre_norm_hidden: Vec<f32>,
}

/// Saved activations for one recurrent step of LoopLM training.
pub struct StepSaved {
    pub layers: Vec<LayerSaved>,
    pub pre_norm_hidden: Vec<f32>,
    pub final_hidden: Vec<f32>,
}

/// Saved activations across all recurrent steps of LoopLM training.
pub struct LoopForwardSaved {
    pub n_positions: usize,
    pub recurrent_steps: usize,
    pub steps: Vec<StepSaved>,
}

/// Run one pass of all transformer blocks in-place on `hidden`, returning saved activations.
fn forward_layers_once(
    hidden: &mut [f32],
    seq_len: usize,
    offloader: &WeightOffloader,
    config: &super::config::GptConfig,
    rope: &RotaryEmbedding,
    backend: &dyn TransformerOps,
) -> Vec<LayerSaved> {
    let md = config.model_dim.get();
    let kv_dim = config.num_kv_heads.get() * config.head_dim.get();
    let mlp_dim = config.mlp_dim.get();
    let n_heads = config.num_heads.get();
    let n_kv = config.num_kv_heads.get();
    let hd = config.head_dim.get();
    let gqa = config.gqa_ratio();
    let eps = config.norm_eps;
    let sandwich = offloader.sandwich_norm;

    let mut layers_saved = Vec::with_capacity(config.num_layers.get());

    for layer in 0..config.num_layers.get() {
        let wq = offloader.layer_wq(layer);
        let wk = offloader.layer_wk(layer);
        let wv = offloader.layer_wv(layer);
        let wo = offloader.layer_wo(layer);
        let fc = offloader.layer_mlp_fc(layer);
        let proj = offloader.layer_mlp_proj(layer);

        let layer_input = hidden.to_vec();

        // ── Attention norm ──────────────────────────────────
        let mut attn_normed = vec![0.0f32; seq_len * md];
        for t in 0..seq_len {
            rms_norm_slice(
                &hidden[t * md..(t + 1) * md],
                &mut attn_normed[t * md..(t + 1) * md],
                eps,
            );
        }

        // ── Q, K, V projections ─────────────────────────────
        let mut q_proj = vec![0.0f32; seq_len * md];
        let mut k_proj = vec![0.0f32; seq_len * kv_dim];
        let mut v_proj = vec![0.0f32; seq_len * kv_dim];

        for t in 0..seq_len {
            let x = &attn_normed[t * md..(t + 1) * md];
            backend.matvec_nobias(wq, x, &mut q_proj[t * md..(t + 1) * md], md, md);
            backend.matvec_nobias(wk, x, &mut k_proj[t * kv_dim..(t + 1) * kv_dim], kv_dim, md);
            backend.matvec_nobias(wv, x, &mut v_proj[t * kv_dim..(t + 1) * kv_dim], kv_dim, md);
        }

        // ── RoPE on K ──────────────────────────────────────
        for t in 0..seq_len {
            for h in 0..n_kv {
                rope.apply(&mut k_proj[t * kv_dim + h * hd..t * kv_dim + (h + 1) * hd], t);
            }
        }

        // ── Per-head attention ──────────────────────────────
        let mut concat_heads = vec![0.0f32; seq_len * md];

        for t in 0..seq_len {
            for h in 0..n_heads {
                let kv_h = h / gqa;

                // Q head + RoPE
                let mut q_head: Vec<f32> = q_proj[t * md + h * hd..t * md + (h + 1) * hd].to_vec();
                rope.apply(&mut q_head, t);

                // Compute attention scores
                let mut scores = vec![f32::NEG_INFINITY; t + 1];
                for s in 0..=t {
                    let k_s = &k_proj[s * kv_dim + kv_h * hd..s * kv_dim + (kv_h + 1) * hd];
                    let mut dot = 0.0f32;
                    for i in 0..hd { dot += q_head[i] * k_s[i]; }
                    scores[s] = dot / (hd as f32).sqrt();
                }

                // Softmax
                backend.softmax_inplace(&mut scores);

                // Weighted V sum
                for s in 0..=t {
                    let v_s = &v_proj[s * kv_dim + kv_h * hd..s * kv_dim + (kv_h + 1) * hd];
                    let w = scores[s];
                    for i in 0..hd {
                        concat_heads[t * md + h * hd + i] += w * v_s[i];
                    }
                }
            }
        }

        // ── Output gate ─────────────────────────────────────
        let concat_pre_gate = match offloader.attn_gates.get(layer) {
            Some(g) => {
                let pre = concat_heads.clone();
                for t in 0..seq_len {
                    g.apply(&attn_normed[t * md..(t + 1) * md], &mut concat_heads[t * md..(t + 1) * md]);
                }
                pre
            }
            None => Vec::new(),
        };

        // ── Output projection ───────────────────────────────
        let mut attn_out = vec![0.0f32; seq_len * md];
        for t in 0..seq_len {
            backend.matvec_nobias(
                wo,
                &concat_heads[t * md..(t + 1) * md],
                &mut attn_out[t * md..(t + 1) * md],
                md, md,
            );
        }

        // ── Optional sandwich post-attention RMSNorm ────────
        let attn_out_pre_norm = if sandwich {
            let pre = attn_out.clone();
            for t in 0..seq_len {
                rms_norm_slice(
                    &pre[t * md..(t + 1) * md],
                    &mut attn_out[t * md..(t + 1) * md],
                    eps,
                );
            }
            pre
        } else {
            Vec::new()
        };

        // ── Attention residual ──────────────────────────────
        for i in 0..seq_len * md {
            hidden[i] += attn_out[i];
        }
        let post_attn = hidden.to_vec();

        // ── MLP norm ────────────────────────────────────────
        let mut mlp_normed = vec![0.0f32; seq_len * md];
        for t in 0..seq_len {
            rms_norm_slice(
                &hidden[t * md..(t + 1) * md],
                &mut mlp_normed[t * md..(t + 1) * md],
                eps,
            );
        }

        // ── MLP forward ────────────────────────────────────
        let mut mlp_up = vec![0.0f32; seq_len * mlp_dim];
        let mut mlp_act = vec![0.0f32; seq_len * mlp_dim];
        let mut mlp_out = vec![0.0f32; seq_len * md];

        for t in 0..seq_len {
            backend.matvec_nobias(
                fc,
                &mlp_normed[t * md..(t + 1) * md],
                &mut mlp_up[t * mlp_dim..(t + 1) * mlp_dim],
                mlp_dim, md,
            );
        }

        // ReLU²
        for i in 0..seq_len * mlp_dim {
            mlp_act[i] = if mlp_up[i] > 0.0 { mlp_up[i] * mlp_up[i] } else { 0.0 };
        }

        for t in 0..seq_len {
            backend.matvec_nobias(
                proj,
                &mlp_act[t * mlp_dim..(t + 1) * mlp_dim],
                &mut mlp_out[t * md..(t + 1) * md],
                md, mlp_dim,
            );
        }

        // ── Optional sandwich post-MLP RMSNorm ──────────────
        let mlp_out_pre_norm = if sandwich {
            let pre = mlp_out.clone();
            for t in 0..seq_len {
                rms_norm_slice(
                    &pre[t * md..(t + 1) * md],
                    &mut mlp_out[t * md..(t + 1) * md],
                    eps,
                );
            }
            pre
        } else {
            Vec::new()
        };

        // ── MLP residual ────────────────────────────────────
        for i in 0..seq_len * md {
            hidden[i] += mlp_out[i];
        }

        layers_saved.push(LayerSaved {
            input: layer_input,
            attn_normed,
            q_proj,
            k_proj,
            v_proj,
            concat_heads,
            concat_pre_gate,
            post_attn,
            mlp_normed,
            mlp_up,
            mlp_act,
            attn_out_pre_norm,
            mlp_out_pre_norm,
        });
    }

    layers_saved
}

/// Backward through one pass of all transformer blocks in reverse order,
/// accumulating parameter gradients into `grads` and returning `d_input`.
#[allow(clippy::too_many_arguments)]
fn backward_layers_once(
    mut d_hidden: Vec<f32>,
    layers_saved: &[LayerSaved],
    seq_len: usize,
    offloader: &WeightOffloader,
    grads: &mut ModelGradients,
    config: &super::config::GptConfig,
    rope: &RotaryEmbedding,
    backend: &dyn TransformerOps,
    act_l1: f32,
    total_layer_evals: usize,
) -> Vec<f32> {
    let md = config.model_dim.get();
    let kv_dim = config.num_kv_heads.get() * config.head_dim.get();
    let mlp_dim = config.mlp_dim.get();
    let n_heads = config.num_heads.get();
    let n_kv = config.num_kv_heads.get();
    let hd = config.head_dim.get();
    let gqa = config.gqa_ratio();
    let eps = config.norm_eps;
    let sandwich = offloader.sandwich_norm;

    for layer in (0..config.num_layers.get()).rev() {
        let ls = &layers_saved[layer];
        let fc = offloader.layer_mlp_fc(layer);
        let proj = offloader.layer_mlp_proj(layer);
        let wq = offloader.layer_wq(layer);
        let wk = offloader.layer_wk(layer);
        let wv = offloader.layer_wv(layer);
        let wo = offloader.layer_wo(layer);
        let lg = &mut grads.layers[layer];

        // ── MLP residual backward ───────────────────────────
        let d_mlp_out = if sandwich {
            let mut d_pre = vec![0.0f32; seq_len * md];
            for t in 0..seq_len {
                backward_rms_norm(
                    &d_hidden[t * md..(t + 1) * md],
                    &ls.mlp_out_pre_norm[t * md..(t + 1) * md],
                    &mut d_pre[t * md..(t + 1) * md],
                    eps,
                );
            }
            d_pre
        } else {
            d_hidden.clone()
        };

        // ── MLP backward: proj ──────────────────────────────
        let mut d_mlp_act = vec![0.0f32; seq_len * mlp_dim];
        for t in 0..seq_len {
            backward_linear(
                &d_mlp_out[t * md..(t + 1) * md],
                &ls.mlp_act[t * mlp_dim..(t + 1) * mlp_dim],
                proj,
                &mut d_mlp_act[t * mlp_dim..(t + 1) * mlp_dim],
                lg.mlp_proj_mut(),
                md, mlp_dim,
            );
        }

        // ── Activation-L1 gradient ──────────────────────────
        if act_l1 != 0.0 {
            let scale = act_l1 / (seq_len * mlp_dim * total_layer_evals.max(1)) as f32;
            for (d, &a) in d_mlp_act.iter_mut().zip(&ls.mlp_act) {
                if a > 0.0 { *d += scale; }
            }
        }

        // ── MLP backward: relu² ─────────────────────────────
        let mut d_mlp_up = vec![0.0f32; seq_len * mlp_dim];
        for i in 0..seq_len * mlp_dim {
            d_mlp_up[i] = if ls.mlp_up[i] > 0.0 {
                d_mlp_act[i] * 2.0 * ls.mlp_up[i]
            } else { 0.0 };
        }

        // ── MLP backward: fc ────────────────────────────────
        let mut d_mlp_normed = vec![0.0f32; seq_len * md];
        for t in 0..seq_len {
            backward_linear(
                &d_mlp_up[t * mlp_dim..(t + 1) * mlp_dim],
                &ls.mlp_normed[t * md..(t + 1) * md],
                fc,
                &mut d_mlp_normed[t * md..(t + 1) * md],
                lg.mlp_fc_mut(),
                mlp_dim, md,
            );
        }

        // ── MLP backward: norm ──────────────────────────────
        let mut d_post_attn = vec![0.0f32; seq_len * md];
        for t in 0..seq_len {
            backward_rms_norm(
                &d_mlp_normed[t * md..(t + 1) * md],
                &ls.post_attn[t * md..(t + 1) * md],
                &mut d_post_attn[t * md..(t + 1) * md],
                eps,
            );
        }
        // Add residual gradient
        for i in 0..seq_len * md {
            d_post_attn[i] += d_hidden[i];
        }

        // ── Attention residual backward ─────────────────────
        let d_attn_out = if sandwich {
            let mut d_pre = vec![0.0f32; seq_len * md];
            for t in 0..seq_len {
                backward_rms_norm(
                    &d_post_attn[t * md..(t + 1) * md],
                    &ls.attn_out_pre_norm[t * md..(t + 1) * md],
                    &mut d_pre[t * md..(t + 1) * md],
                    eps,
                );
            }
            d_pre
        } else {
            d_post_attn.clone()
        };

        // ── Attention backward: output projection ───────────
        let mut d_concat = vec![0.0f32; seq_len * md];
        for t in 0..seq_len {
            backward_linear(
                &d_attn_out[t * md..(t + 1) * md],
                &ls.concat_heads[t * md..(t + 1) * md],
                wo,
                &mut d_concat[t * md..(t + 1) * md],
                lg.wo_mut(),
                md, md,
            );
        }

        // ── Attention backward: output gate ─────────────────
        let mut d_gate_x = Vec::new();
        if let Some(g) = offloader.attn_gates.get(layer) {
            d_gate_x = vec![0.0f32; seq_len * md];
            for t in 0..seq_len {
                let row = t * md..(t + 1) * md;
                g.backward(
                    &ls.attn_normed[row.clone()], &ls.concat_pre_gate[row.clone()],
                    &mut d_concat[row.clone()], &mut grads.attn_gate[layer], &mut d_gate_x[row],
                );
            }
        }

        // ── Attention backward: per-head ────────────────────
        let mut d_q_all = vec![0.0f32; seq_len * md];
        let mut d_k_all = vec![0.0f32; seq_len * kv_dim];
        let mut d_v_all = vec![0.0f32; seq_len * kv_dim];

        for t in 0..seq_len {
            for h in 0..n_heads {
                let kv_h = h / gqa;
                let d_head = &d_concat[t * md + h * hd..t * md + (h + 1) * hd];

                let mut q_head: Vec<f32> = ls.q_proj[t * md + h * hd..t * md + (h + 1) * hd].to_vec();
                rope.apply(&mut q_head, t);

                let attn_len = t + 1;
                let mut scores = vec![0.0f32; attn_len];
                let scale = 1.0 / (hd as f32).sqrt();
                for s in 0..attn_len {
                    let k_s = &ls.k_proj[s * kv_dim + kv_h * hd..s * kv_dim + (kv_h + 1) * hd];
                    let mut dot = 0.0f32;
                    for i in 0..hd { dot += q_head[i] * k_s[i]; }
                    scores[s] = dot * scale;
                }
                let mut probs = scores.clone();
                backend.softmax_inplace(&mut probs);

                let mut d_probs = vec![0.0f32; attn_len];
                for s in 0..attn_len {
                    let v_s = &ls.v_proj[s * kv_dim + kv_h * hd..s * kv_dim + (kv_h + 1) * hd];
                    for i in 0..hd {
                        d_v_all[s * kv_dim + kv_h * hd + i] += probs[s] * d_head[i];
                        d_probs[s] += d_head[i] * v_s[i];
                    }
                }

                let mut d_scores = vec![0.0f32; attn_len];
                backward_softmax(&d_probs, &probs, &mut d_scores);
                for s in &mut d_scores { *s *= scale; }

                let mut d_q_head = vec![0.0f32; hd];
                for s in 0..attn_len {
                    let k_s = &ls.k_proj[s * kv_dim + kv_h * hd..s * kv_dim + (kv_h + 1) * hd];
                    for i in 0..hd {
                        d_q_head[i] += d_scores[s] * k_s[i];
                        d_k_all[s * kv_dim + kv_h * hd + i] += d_scores[s] * q_head[i];
                    }
                }

                backward_rope(
                    &d_q_head,
                    rope.cos_at(t),
                    rope.sin_at(t),
                    &mut d_q_all[t * md + h * hd..t * md + (h + 1) * hd],
                    rope.half_dim(),
                );
            }
        }

        // Backward through K RoPE
        for t in 0..seq_len {
            for h in 0..n_kv {
                let mut d_k_roped = vec![0.0f32; hd];
                d_k_roped.copy_from_slice(
                    &d_k_all[t * kv_dim + h * hd..t * kv_dim + (h + 1) * hd]
                );
                backward_rope(
                    &d_k_roped,
                    rope.cos_at(t),
                    rope.sin_at(t),
                    &mut d_k_all[t * kv_dim + h * hd..t * kv_dim + (h + 1) * hd],
                    rope.half_dim(),
                );
            }
        }

        // ── Attention backward: Q, K, V projections ─────────
        let mut d_attn_normed = vec![0.0f32; seq_len * md];
        for t in 0..seq_len {
            let x = &ls.attn_normed[t * md..(t + 1) * md];

            let mut d_normed_q = vec![0.0f32; md];
            backward_linear(
                &d_q_all[t * md..(t + 1) * md], x, wq,
                &mut d_normed_q, lg.wq_mut(), md, md,
            );

            let mut d_normed_k = vec![0.0f32; md];
            backward_linear(
                &d_k_all[t * kv_dim..(t + 1) * kv_dim], x, wk,
                &mut d_normed_k, lg.wk_mut(), kv_dim, md,
            );

            let mut d_normed_v = vec![0.0f32; md];
            backward_linear(
                &d_v_all[t * kv_dim..(t + 1) * kv_dim], x, wv,
                &mut d_normed_v, lg.wv_mut(), kv_dim, md,
            );

            for i in 0..md {
                d_attn_normed[t * md + i] = d_normed_q[i] + d_normed_k[i] + d_normed_v[i];
            }
        }

        for (d, g) in d_attn_normed.iter_mut().zip(&d_gate_x) { *d += g; }

        // ── Attention backward: norm ────────────────────────
        let mut d_layer_input = vec![0.0f32; seq_len * md];
        for t in 0..seq_len {
            backward_rms_norm(
                &d_attn_normed[t * md..(t + 1) * md],
                &ls.input[t * md..(t + 1) * md],
                &mut d_layer_input[t * md..(t + 1) * md],
                eps,
            );
        }

        // Add residual gradient (attention residual)
        for i in 0..seq_len * md {
            d_layer_input[i] += d_post_attn[i];
        }

        d_hidden = d_layer_input;
    }

    d_hidden
}

/// Training forward pass: embed → blocks → norm → lm_head.
///
/// Saves all activations needed for backward. Operates directly on
/// weight slices from the offloader (no GptModel struct needed).
///
/// Simplified: no smear, no VE, no backout, no sliding window.
/// These can be added incrementally.
pub fn forward_train(
    token_ids: &[i64],
    offloader: &WeightOffloader,
    config: &super::config::GptConfig,
    rope: &RotaryEmbedding,
    norm_scale: &[f32],
    backend: &dyn TransformerOps,
) -> (Vec<f32>, ForwardSaved) {
    let md = config.model_dim.get();
    let vocab = config.vocab_size.get();
    let seq_len = token_ids.len();
    let eps = config.norm_eps;

    // ─── Embedding ──────────────────────────────────────────
    let mut hidden = vec![0.0f32; seq_len * md];
    for (t, &tid) in token_ids.iter().enumerate() {
        let row_start = tid as usize * md;
        hidden[t * md..(t + 1) * md]
            .copy_from_slice(&offloader.embed[row_start..row_start + md]);
    }
    let post_embed = hidden.clone();

    // ─── Blocks ─────────────────────────────────────────────
    let layers_saved = forward_layers_once(&mut hidden, seq_len, offloader, config, rope, backend);

    // ─── Final norm ─────────────────────────────────────────
    let pre_norm_hidden = hidden.clone();
    let mut normed = vec![0.0f32; seq_len * md];
    for t in 0..seq_len {
        let src = &hidden[t * md..(t + 1) * md];
        let dst = &mut normed[t * md..(t + 1) * md];
        rms_norm_slice(src, dst, eps);
        for i in 0..md { dst[i] *= norm_scale[i]; }
    }

    // ─── LM head ────────────────────────────────────────────
    let mut logits = vec![0.0f32; seq_len * vocab];
    for t in 0..seq_len {
        backend.matvec_nobias(
            &offloader.lm_head,
            &normed[t * md..(t + 1) * md],
            &mut logits[t * vocab..(t + 1) * vocab],
            vocab, md,
        );
    }

    let saved = ForwardSaved {
        n_positions: seq_len,
        layers: layers_saved,
        post_embed,
        final_hidden: normed,
        pre_norm_hidden,
    };

    (logits, saved)
}

/// Ouro LoopLM training forward pass (`arXiv:2510.25741 §3.1–§3.2`):
/// embeds once, applies the weight-tied block stack `config.recurrent_steps.max(1)`
/// times feeding the **pre-final-norm** hidden state into the next step, and
/// emits per-step logits and exit-gate logits from `final_norm(hidden)`.
///
/// Returns `(logits_per_step, gate_logits_per_step, saved)`.
pub fn forward_train_looped(
    token_ids: &[i64],
    offloader: &WeightOffloader,
    config: &super::config::GptConfig,
    rope: &RotaryEmbedding,
    norm_scale: &[f32],
    backend: &dyn TransformerOps,
) -> (Vec<Vec<f32>>, Vec<Vec<f32>>, LoopForwardSaved) {
    let md = config.model_dim.get();
    let vocab = config.vocab_size.get();
    let seq_len = token_ids.len();
    let eps = config.norm_eps;
    let r_steps = config.recurrent_steps.max(1);
    let has_gate = !offloader.exit_gate_w.is_empty();

    let mut hidden = vec![0.0f32; seq_len * md];
    for (t, &tid) in token_ids.iter().enumerate() {
        let row_start = tid as usize * md;
        hidden[t * md..(t + 1) * md]
            .copy_from_slice(&offloader.embed[row_start..row_start + md]);
    }

    let mut logits_per_step = Vec::with_capacity(r_steps);
    let mut gate_logits_per_step = Vec::with_capacity(r_steps);
    let mut steps = Vec::with_capacity(r_steps);

    for _step in 0..r_steps {
        let layers = forward_layers_once(&mut hidden, seq_len, offloader, config, rope, backend);

        let pre_norm_hidden = hidden.clone();
        let mut final_hidden = vec![0.0f32; seq_len * md];
        for t in 0..seq_len {
            let src = &hidden[t * md..(t + 1) * md];
            let dst = &mut final_hidden[t * md..(t + 1) * md];
            rms_norm_slice(src, dst, eps);
            for i in 0..md { dst[i] *= norm_scale[i]; }
        }

        let mut logits = vec![0.0f32; seq_len * vocab];
        for t in 0..seq_len {
            backend.matvec_nobias(
                &offloader.lm_head,
                &final_hidden[t * md..(t + 1) * md],
                &mut logits[t * vocab..(t + 1) * vocab],
                vocab, md,
            );
        }

        let mut gate_logits = vec![0.0f32; seq_len];
        if has_gate {
            for t in 0..seq_len {
                let h = &final_hidden[t * md..(t + 1) * md];
                let mut z = offloader.exit_gate_b;
                for i in 0..md {
                    z += offloader.exit_gate_w[i] * h[i];
                }
                gate_logits[t] = z;
            }
        }

        logits_per_step.push(logits);
        gate_logits_per_step.push(gate_logits);
        steps.push(StepSaved {
            layers,
            pre_norm_hidden,
            final_hidden,
        });
    }

    let saved = LoopForwardSaved {
        n_positions: seq_len,
        recurrent_steps: r_steps,
        steps,
    };
    (logits_per_step, gate_logits_per_step, saved)
}

/// Full backward pass: lm_head → final_norm → blocks (reverse) → embed.
///
/// Accumulates all gradients into `grads`.
pub fn backward_train(
    d_logits: &[f32],           // [seq_len * vocab]
    token_ids: &[i64],          // [seq_len] for embedding grad
    saved: &ForwardSaved,
    offloader: &WeightOffloader,
    grads: &mut ModelGradients,
    config: &super::config::GptConfig,
    rope: &RotaryEmbedding,
    norm_scale: &[f32],
    backend: &dyn TransformerOps,
) {
    backward_train_with(d_logits, token_ids, saved, offloader, grads,
        config, rope, norm_scale, backend, 0.0);
}

/// [`backward_train`] plus the gradient of the MLP activation-L1 penalty
/// `act_l1 · (1/L) Σ_l (1/(T·H)) Σ |act_l|` ([`TrainConfig::act_l1`]).
/// `d_logits` from `loss::cross_entropy` are already mean-scaled, so the
/// injected term is `act_l1 · sign(act) / (T·H·L)` on `d_act`, ahead of
/// the ReLU² backward (act = relu(u)² ≥ 0, so it lands only where u > 0).
/// `act_l1 == 0.0` skips it.
pub fn backward_train_with(
    d_logits: &[f32],           // [seq_len * vocab]
    token_ids: &[i64],          // [seq_len] for embedding grad
    saved: &ForwardSaved,
    offloader: &WeightOffloader,
    grads: &mut ModelGradients,
    config: &super::config::GptConfig,
    rope: &RotaryEmbedding,
    norm_scale: &[f32],
    backend: &dyn TransformerOps,
    act_l1: f32,
) {
    let md = config.model_dim.get();
    let vocab = config.vocab_size.get();
    let seq_len = d_logits.len() / vocab;
    let eps = config.norm_eps;

    // ─── Backward: lm_head ──────────────────────────────────
    let mut d_hidden = vec![0.0f32; seq_len * md];
    for t in 0..seq_len {
        let dl = &d_logits[t * vocab..(t + 1) * vocab];
        let h = &saved.final_hidden[t * md..(t + 1) * md];
        let dh = &mut d_hidden[t * md..(t + 1) * md];
        backward_lm_head(dl, h, &offloader.lm_head, dh, &mut grads.lm_head, vocab, md);
    }

    // ─── Backward: final scaled RMS norm ────────────────────
    let mut d_pre_norm = vec![0.0f32; seq_len * md];
    for t in 0..seq_len {
        backward_scaled_rms_norm(
            &d_hidden[t * md..(t + 1) * md],
            &saved.pre_norm_hidden[t * md..(t + 1) * md],
            norm_scale,
            &mut d_pre_norm[t * md..(t + 1) * md],
            &mut grads.norm_scale,
            eps,
        );
    }

    grads.fit_attn_gates(&offloader.attn_gates);

    let d_hidden = backward_layers_once(
        d_pre_norm, &saved.layers, seq_len, offloader, grads,
        config, rope, backend, act_l1, config.num_layers.get(),
    );

    // ─── Backward: embedding ────────────────────────────────
    for (t, &tid) in token_ids.iter().enumerate() {
        let row_start = tid as usize * md;
        for i in 0..md {
            grads.embed[row_start + i] += d_hidden[t * md + i];
        }
    }
}

/// Full BPTT backward across all recurrent steps of LoopLM training,
/// accumulating shared layer gradients into `grads`.
#[allow(clippy::too_many_arguments)]
pub fn backward_train_looped(
    d_logits_per_step: &[Vec<f32>],
    d_gate_logits_per_step: Option<&[Vec<f32>]>,
    token_ids: &[i64],
    saved: &LoopForwardSaved,
    offloader: &WeightOffloader,
    grads: &mut ModelGradients,
    config: &super::config::GptConfig,
    rope: &RotaryEmbedding,
    norm_scale: &[f32],
    backend: &dyn TransformerOps,
    act_l1: f32,
) {
    let md = config.model_dim.get();
    let vocab = config.vocab_size.get();
    let seq_len = saved.n_positions;
    let eps = config.norm_eps;
    let r_steps = saved.recurrent_steps;
    let total_layer_evals = config.num_layers.get() * r_steps;

    assert_eq!(d_logits_per_step.len(), r_steps);
    grads.fit_attn_gates(&offloader.attn_gates);
    grads.fit_exit_gate(&offloader.exit_gate_w);

    let mut d_hidden = vec![0.0f32; seq_len * md];

    for step in (0..r_steps).rev() {
        let ss = &saved.steps[step];

        // ─── LM head backward ───────────────────────────────
        let mut d_final = vec![0.0f32; seq_len * md];
        for t in 0..seq_len {
            let dl = &d_logits_per_step[step][t * vocab..(t + 1) * vocab];
            let h = &ss.final_hidden[t * md..(t + 1) * md];
            let dh = &mut d_final[t * md..(t + 1) * md];
            backward_lm_head(dl, h, &offloader.lm_head, dh, &mut grads.lm_head, vocab, md);
        }

        // ─── Exit gate backward ─────────────────────────────
        if let Some(dg_all) = d_gate_logits_per_step {
            if !offloader.exit_gate_w.is_empty() {
                for t in 0..seq_len {
                    let dz = dg_all[step][t];
                    if dz == 0.0 { continue; }
                    let h = &ss.final_hidden[t * md..(t + 1) * md];
                    for i in 0..md {
                        grads.exit_gate_w[i] += dz * h[i];
                        d_final[t * md + i] += dz * offloader.exit_gate_w[i];
                    }
                    grads.exit_gate_b += dz;
                }
            }
        }

        // ─── Final scaled RMSNorm backward ──────────────────
        let mut d_pre_norm = vec![0.0f32; seq_len * md];
        for t in 0..seq_len {
            backward_scaled_rms_norm(
                &d_final[t * md..(t + 1) * md],
                &ss.pre_norm_hidden[t * md..(t + 1) * md],
                norm_scale,
                &mut d_pre_norm[t * md..(t + 1) * md],
                &mut grads.norm_scale,
                eps,
            );
        }

        for i in 0..seq_len * md {
            d_hidden[i] += d_pre_norm[i];
        }

        d_hidden = backward_layers_once(
            d_hidden, &ss.layers, seq_len, offloader, grads,
            config, rope, backend, act_l1, total_layer_evals,
        );
    }

    // ─── Embedding backward ─────────────────────────────────
    for (t, &tid) in token_ids.iter().enumerate() {
        let row_start = tid as usize * md;
        for i in 0..md {
            grads.embed[row_start + i] += d_hidden[t * md + i];
        }
    }
}

/// Ouro Stage II backward (`arXiv:2510.25741 §3.4`): accumulates gradients ONLY
/// for `exit_gate_w` and `exit_gate_b`, keeping the LM backbone frozen.
pub fn backward_exit_gate_only(
    d_gate_logits_per_step: &[Vec<f32>],
    saved: &LoopForwardSaved,
    grads: &mut ModelGradients,
    config: &super::config::GptConfig,
) {
    let md = config.model_dim.get();
    let seq_len = saved.n_positions;
    if grads.exit_gate_w.len() != md {
        grads.exit_gate_w = vec![0.0; md];
    }
    assert_eq!(d_gate_logits_per_step.len(), saved.recurrent_steps);
    for (step, ss) in saved.steps.iter().enumerate() {
        for t in 0..seq_len {
            let dz = d_gate_logits_per_step[step][t];
            if dz == 0.0 { continue; }
            let h = &ss.final_hidden[t * md..(t + 1) * md];
            for i in 0..md {
                grads.exit_gate_w[i] += dz * h[i];
            }
            grads.exit_gate_b += dz;
        }
    }
}

/// Helper: RMS norm on a slice.
fn rms_norm_slice(src: &[f32], dst: &mut [f32], eps: f32) {
    let n = src.len() as f32;
    let ss: f32 = src.iter().map(|x| x * x).sum();
    let inv_rms = 1.0 / (ss / n + eps).sqrt();
    for (d, s) in dst.iter_mut().zip(src.iter()) {
        *d = s * inv_rms;
    }
}

/// Clip gradient norm in-place. Returns the original norm.
pub fn clip_grad_norm(grads: &mut ModelGradients, max_norm: f32) -> f32 {
    let mut total_sq = 0.0f32;
    for lg in &grads.layers {
        total_sq += lg.data.iter().map(|v| v * v).sum::<f32>();
    }
    total_sq += grads.embed.iter().map(|v| v * v).sum::<f32>();
    total_sq += grads.lm_head.iter().map(|v| v * v).sum::<f32>();
    total_sq += grads.norm_scale.iter().map(|v| v * v).sum::<f32>();
    total_sq += grads.smear_gate.iter().map(|v| v * v).sum::<f32>();
    total_sq += grads.attn_gate.iter().flatten().map(|v| v * v).sum::<f32>();
    total_sq += grads.exit_gate_w.iter().map(|v| v * v).sum::<f32>();
    total_sq += grads.exit_gate_b * grads.exit_gate_b;

    let norm = total_sq.sqrt();
    if norm > max_norm {
        grads.scale(max_norm / norm);
    }
    norm
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::*;
    use crate::dims::*;
    use crate::weights::{BlockWeights, GptWeights};
    use modgrad_compute::backend::CpuBackend;
    use modgrad_compute::neuron::SimpleRng;

    fn tiny() -> (GptConfig, WeightOffloader, RotaryEmbedding, Vec<f32>) {
        let (hd, nh) = (4usize, 2usize);
        let md = hd * nh;
        let config = GptConfig {
            model_dim: ModelDim::new(md),
            num_heads: NumHeads::new(nh),
            num_kv_heads: NumKvHeads::new(nh),
            head_dim: HeadDim::new(hd),
            num_layers: NumLayers::new(2),
            vocab_size: VocabSize::new(6),
            mlp_dim: MlpDim::new(md * 2),
            max_seq_len: SeqLen::new(8),
            rope_base: 10000.0,
            qk_norm_scale: 1.0,
            use_qk_norm: false,
            window_pattern: WindowPattern::Full,
            mlp_activation: MlpActivation::ReluSquared,
            layer_overrides: Vec::new(),
            tie_embeddings: false,
            logit_cap: 0.0,
            recurrent_steps: 1,
            has_exit_gate: false,
            value_embed: ValueEmbedConfig::default(),
            residual: ResidualConfig {
                resid_start: 1.0, resid_end: 1.0,
                x0_start: 0.0, x0_end: 0.0,
                backout_lambda: 0.0,
            },
            smear: SmearConfig::default(),
            precision: Precision::F32,
            norm_eps: 1e-5,
        };
        let (vocab, mlp) = (6usize, md * 2);
        let mut rng = SimpleRng::new(11);
        let mut randn = |n: usize| -> Vec<f32> { (0..n).map(|_| rng.next_normal() * 0.5).collect() };
        let blocks = (0..2).map(|_| BlockWeights {
            wq: randn(md * md), wk: randn(md * md), wv: randn(md * md), wo: randn(md * md),
            mlp_fc: randn(mlp * md), mlp_proj: randn(md * mlp),
            ve_table: None, ve_gate: None,
        }).collect();
        let weights = GptWeights {
            token_embed: randn(vocab * md),
            lm_head: randn(vocab * md),
            final_norm_scale: vec![1.0; md],
            smear_gate: Vec::new(),
            blocks,
        };
        let off = WeightOffloader::from_weights(weights, &config, 0);
        let rope = RotaryEmbedding::new(config.head_dim, config.max_seq_len, config.rope_base);
        (config, off, rope, vec![1.0; md])
    }

    /// With non-zero attention output gates, analytic gradients of the
    /// cross-entropy match central differences on the gate weights (the
    /// gate's own path), on wq (gradient through the gated head outputs)
    /// and on the token embeddings (the gate's input path via the norm).
    #[test]
    fn attn_gate_gradients_match_finite_difference() {
        let (config, off, rope, ns) = tiny();
        let nh = config.num_heads.get();
        let mut off = off.with_attn_gates(nh, 4, 2.0);
        let mut rng = SimpleRng::new(23);
        for g in &mut off.attn_gates {
            for w in &mut g.weight { *w = rng.next_normal() * 0.8; }
        }
        let be = CpuBackend::new();
        let toks: Vec<i64> = vec![1, 4, 2, 5, 0];
        let tgts: Vec<i64> = vec![4, 2, 5, 0, 3];
        let vocab = config.vocab_size.get();
        let md = config.model_dim.get();
        let loss_of = |off: &WeightOffloader| -> f64 {
            let (logits, _) = forward_train(&toks, off, &config, &rope, &ns, &be);
            crate::loss::cross_entropy(&logits, &tgts, vocab).0 as f64
        };

        let (logits, saved) = forward_train(&toks, &off, &config, &rope, &ns, &be);
        let (_l, dl) = crate::loss::cross_entropy(&logits, &tgts, vocab);
        let mut g = ModelGradients::new(&config);
        backward_train_with(&dl, &toks, &saved, &off, &mut g, &config, &rope, &ns, &be, 0.0);

        let eps = 1e-3f32;
        let check = |ana: f32, num: f64, what: &str| {
            let err = (num - ana as f64).abs() / (1e-3 + 2e-2 * num.abs().max(ana.abs() as f64));
            assert!(err < 1.0, "{what}: analytic {ana:.6} vs numeric {num:.6}");
        };
        let fd = |off: &mut WeightOffloader, set: &dyn Fn(&mut WeightOffloader, f32)| {
            set(off, eps);
            let lp = loss_of(off);
            set(off, -2.0 * eps);
            let lm = loss_of(off);
            set(off, eps);
            (lp - lm) / (2.0 * eps as f64)
        };
        for layer in 0..2 {
            for k in 0..off.attn_gates[layer].weight.len() {
                let num = fd(&mut off, &|o, d| o.attn_gates[layer].weight[k] += d);
                check(g.attn_gate[layer][k], num, &format!("gate L{layer}[{k}]"));
            }
            let o = off.offsets;
            for k in (o.wq..o.wk).step_by(5) {
                let num = fd(&mut off, &|of, d| of.layers[layer].data[k] += d);
                check(g.layers[layer].data[k], num, &format!("wq L{layer}[{k}]"));
            }
        }
        for &tok in &[1usize, 4] {
            for i in 0..md {
                let k = tok * md + i;
                let num = fd(&mut off, &|o, d| o.embed[k] += d);
                check(g.embed[k], num, &format!("embed[{tok},{i}]"));
            }
        }
    }

    /// Two identical micro-batches average to the single-batch gradient,
    /// so `step_batch` lands on the same weights as `step` — catches any
    /// gradient buffer that is overwritten instead of accumulated.
    #[test]
    fn step_batch_of_duplicates_matches_step() {
        let (config, _, rope, ns) = tiny();
        let be = CpuBackend::new();
        let toks: Vec<i64> = vec![1, 4, 2, 5, 0, 3];
        let tgts: Vec<i64> = vec![4, 2, 5, 0, 3, 1];
        let run = |batch: usize| {
            let (_, mut off, _, _) = tiny(); // deterministic: same init each call
            let mut tr = Trainer::new(&config, TrainConfig { max_grad_norm: 1e9, ..TrainConfig::default() });
            let micro: Vec<(&[i64], &[i64])> = (0..batch).map(|_| (&toks[..], &tgts[..])).collect();
            let loss = tr.step_batch(&micro, &mut off, &config, &rope, &ns, &be);
            (loss, off)
        };
        let (l1, a) = run(1);
        let (l2, b) = run(2);
        assert!((l1 - l2).abs() < 1e-6);
        let diff = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(p, q)| (p - q).abs()).fold(0.0f32, f32::max);
        assert!(diff(&a.embed, &b.embed) < 1e-5, "embed {}", diff(&a.embed, &b.embed));
        assert!(diff(&a.lm_head, &b.lm_head) < 1e-5, "lm_head");
        for (la, lb) in a.layers.iter().zip(&b.layers) {
            assert!(diff(&la.data, &lb.data) < 1e-4, "layer {}", diff(&la.data, &lb.data));
        }
    }

    /// The L1 term's gradient, isolated as `grad(c) − grad(0)`, matches a
    /// central difference of `c · saved.mlp_act_l1()` on `mlp_fc`.
    #[test]
    fn mlp_act_l1_gradient_matches_finite_difference() {
        let (config, mut off, rope, ns) = tiny();
        let be = CpuBackend::new();
        let toks: Vec<i64> = vec![1, 4, 2, 5, 0];
        let coef = 0.7f32;
        let vocab = config.vocab_size.get();

        let (logits, saved) = forward_train(&toks, &off, &config, &rope, &ns, &be);
        let (_l, dl) = crate::loss::cross_entropy(&logits, &toks, vocab);
        let mut g0 = ModelGradients::new(&config);
        let mut g1 = ModelGradients::new(&config);
        backward_train_with(&dl, &toks, &saved, &off, &mut g0, &config, &rope, &ns, &be, 0.0);
        backward_train_with(&dl, &toks, &saved, &off, &mut g1, &config, &rope, &ns, &be, coef);

        let o = off.offsets;
        let eps = 1e-3f32;
        let mut checked = 0;
        for layer in 0..2 {
            for k in (o.mlp_fc..o.mlp_proj).step_by(3) {
                let base = off.layers[layer].data[k];
                off.layers[layer].data[k] = base + eps;
                let (_, sp) = forward_train(&toks, &off, &config, &rope, &ns, &be);
                off.layers[layer].data[k] = base - eps;
                let (_, sm) = forward_train(&toks, &off, &config, &rope, &ns, &be);
                off.layers[layer].data[k] = base;
                let num = coef as f64 * (sp.mlp_act_l1() as f64 - sm.mlp_act_l1() as f64) / (2.0 * eps as f64);
                let ana = (g1.layers[layer].data[k] - g0.layers[layer].data[k]) as f64;
                let err = (num - ana).abs() / (1e-3 + 2e-2 * num.abs().max(ana.abs()));
                assert!(err < 1.0, "layer {layer} fc[{}]: analytic {ana:.6} vs numeric {num:.6}", k - o.mlp_fc);
                checked += 1;
            }
        }
        assert!(checked > 20);
    }

    #[test]
    fn mlp_act_stats_counts_relu_squared_zeros() {
        let (config, off, rope, ns) = tiny();
        let be = CpuBackend::new();
        let toks: Vec<i64> = vec![1, 4, 2, 5, 0];
        let (_, saved) = forward_train(&toks, &off, &config, &rope, &ns, &be);
        let st = saved.mlp_act_stats();
        assert_eq!(st.len(), 2);
        for s in &st {
            assert!(s.l0_mean > 0.0 && s.l0_mean < 16.0, "relu² should be partly zero: {s:?}");
            assert!(s.l0_max <= 16);
            assert!(s.l1 > 0.0);
        }
    }

    fn tiny_looped(recurrent_steps: usize, has_exit_gate: bool, sandwich_norm: bool)
        -> (GptConfig, WeightOffloader, RotaryEmbedding, Vec<f32>)
    {
        let (hd, nh) = (4usize, 2usize);
        let md = hd * nh;
        let vocab = 6usize;
        let mlp = md * 2;
        let config = GptConfig {
            model_dim: ModelDim::new(md),
            num_heads: NumHeads::new(nh),
            num_kv_heads: NumKvHeads::new(nh),
            head_dim: HeadDim::new(hd),
            num_layers: NumLayers::new(2),
            vocab_size: VocabSize::new(vocab),
            mlp_dim: MlpDim::new(mlp),
            max_seq_len: SeqLen::new(8),
            rope_base: 10000.0,
            qk_norm_scale: 1.0,
            use_qk_norm: false,
            window_pattern: WindowPattern::Full,
            mlp_activation: MlpActivation::ReluSquared,
            layer_overrides: Vec::new(),
            tie_embeddings: false,
            logit_cap: 0.0,
            recurrent_steps,
            has_exit_gate,
            value_embed: ValueEmbedConfig::default(),
            residual: ResidualConfig {
                resid_start: 1.0, resid_end: 1.0,
                x0_start: 0.0, x0_end: 0.0,
                backout_lambda: 0.0,
            },
            smear: SmearConfig::default(),
            precision: Precision::F32,
            norm_eps: 1e-5,
        };
        let mut rng = SimpleRng::new(37);
        let mut randn = |n: usize| -> Vec<f32> { (0..n).map(|_| rng.next_normal() * 0.4).collect() };
        let blocks = (0..2).map(|_| BlockWeights {
            wq: randn(md * md), wk: randn(md * md), wv: randn(md * md), wo: randn(md * md),
            mlp_fc: randn(mlp * md), mlp_proj: randn(md * mlp),
            ve_table: None, ve_gate: None,
        }).collect();
        let weights = GptWeights {
            token_embed: randn(vocab * md),
            lm_head: randn(vocab * md),
            final_norm_scale: vec![1.0; md],
            smear_gate: Vec::new(),
            blocks,
        };
        let mut off = WeightOffloader::from_weights(weights, &config, 0)
            .with_sandwich_norm(sandwich_norm);
        if has_exit_gate {
            off = off.with_exit_gate(randn(md), 0.15);
        }
        let rope = RotaryEmbedding::new(config.head_dim, config.max_seq_len, config.rope_base);
        (config, off, rope, vec![1.0; md])
    }

    #[test]
    fn looped_stage1_gradients_match_fd() {
        let (config, mut off, rope, mut ns) = tiny_looped(3, true, true);
        let be = CpuBackend::new();
        let toks: Vec<i64> = vec![1, 4, 2, 5];
        let tgts: Vec<i64> = vec![4, 2, 5, 0];
        let vocab = config.vocab_size.get();
        let md = config.model_dim.get();
        let beta = 0.08f32;

        let eval_loss = |off: &WeightOffloader, ns: &[f32]| -> f64 {
            let (ls, gs, _) = forward_train_looped(&toks, off, &config, &rope, ns, &be);
            crate::loss::loop_stage1_cross_entropy(&ls, &gs, &tgts, vocab, beta).total_loss as f64
        };

        let (ls, gs, saved) = forward_train_looped(&toks, &off, &config, &rope, &ns, &be);
        let out = crate::loss::loop_stage1_cross_entropy(&ls, &gs, &tgts, vocab, beta);
        let mut g = ModelGradients::new(&config);
        backward_train_looped(
            &out.d_logits_per_step, Some(&out.d_gate_logits_per_step), &toks, &saved,
            &off, &mut g, &config, &rope, &ns, &be, 0.0,
        );

        let eps = 1e-3f32;
        let check = |ana: f32, num: f64, what: &str| {
            let err = (num - ana as f64).abs() / (1e-3 + 3e-2 * num.abs().max(ana.abs() as f64));
            assert!(err < 1.0, "{what}: analytic {ana:.6} vs numeric {num:.6}");
        };

        // exit_gate_w & exit_gate_b
        for k in 0..md {
            let orig = off.exit_gate_w[k];
            off.exit_gate_w[k] = orig + eps;
            let lp = eval_loss(&off, &ns);
            off.exit_gate_w[k] = orig - eps;
            let lm = eval_loss(&off, &ns);
            off.exit_gate_w[k] = orig;
            check(g.exit_gate_w[k], (lp - lm) / (2.0 * eps as f64), &format!("exit_gate_w[{k}]"));
        }
        {
            let orig = off.exit_gate_b;
            off.exit_gate_b = orig + eps;
            let lp = eval_loss(&off, &ns);
            off.exit_gate_b = orig - eps;
            let lm = eval_loss(&off, &ns);
            off.exit_gate_b = orig;
            check(g.exit_gate_b, (lp - lm) / (2.0 * eps as f64), "exit_gate_b");
        }

        // norm_scale
        for k in 0..md {
            let orig = ns[k];
            ns[k] = orig + eps;
            let lp = eval_loss(&off, &ns);
            ns[k] = orig - eps;
            let lm = eval_loss(&off, &ns);
            ns[k] = orig;
            check(g.norm_scale[k], (lp - lm) / (2.0 * eps as f64), &format!("norm_scale[{k}]"));
        }

        // wq & mlp_fc across both layers
        let o = off.offsets;
        for layer in 0..2 {
            for k in (o.wq..o.wk).step_by(7) {
                let orig = off.layers[layer].data[k];
                off.layers[layer].data[k] = orig + eps;
                let lp = eval_loss(&off, &ns);
                off.layers[layer].data[k] = orig - eps;
                let lm = eval_loss(&off, &ns);
                off.layers[layer].data[k] = orig;
                check(g.layers[layer].data[k], (lp - lm) / (2.0 * eps as f64), &format!("wq L{layer}[{k}]"));
            }
            for k in (o.mlp_fc..o.mlp_proj).step_by(11) {
                let orig = off.layers[layer].data[k];
                off.layers[layer].data[k] = orig + eps;
                let lp = eval_loss(&off, &ns);
                off.layers[layer].data[k] = orig - eps;
                let lm = eval_loss(&off, &ns);
                off.layers[layer].data[k] = orig;
                check(g.layers[layer].data[k], (lp - lm) / (2.0 * eps as f64), &format!("mlp_fc L{layer}[{k}]"));
            }
        }

        // lm_head & embed
        for k in (0..vocab * md).step_by(7) {
            let orig = off.lm_head[k];
            off.lm_head[k] = orig + eps;
            let lp = eval_loss(&off, &ns);
            off.lm_head[k] = orig - eps;
            let lm = eval_loss(&off, &ns);
            off.lm_head[k] = orig;
            check(g.lm_head[k], (lp - lm) / (2.0 * eps as f64), &format!("lm_head[{k}]"));
        }
        for &tok in &[1usize, 4] {
            for i in 0..md {
                let k = tok * md + i;
                let orig = off.embed[k];
                off.embed[k] = orig + eps;
                let lp = eval_loss(&off, &ns);
                off.embed[k] = orig - eps;
                let lm = eval_loss(&off, &ns);
                off.embed[k] = orig;
                check(g.embed[k], (lp - lm) / (2.0 * eps as f64), &format!("embed[{tok},{i}]"));
            }
        }
    }

    #[test]
    fn looped_stage2_updates_only_exit_gate() {
        let (config, mut off, rope, ns) = tiny_looped(3, true, true);
        let be = CpuBackend::new();
        let toks: Vec<i64> = vec![1, 4, 2, 5];
        let tgts: Vec<i64> = vec![4, 2, 5, 0];

        let embed_before = off.embed.clone();
        let lm_head_before = off.lm_head.clone();
        let layers_before: Vec<Vec<f32>> = off.layers.iter().map(|l| l.data.clone()).collect();
        let gate_w_before = off.exit_gate_w.clone();
        let gate_b_before = off.exit_gate_b;

        let mut tr = Trainer::new(&config, TrainConfig {
            lr: 0.05,
            muon_lr: 0.05,
            stage2_gate_only: true,
            stage2_slope_k: 20.0,
            stage2_threshold_gamma: 0.005,
            ..TrainConfig::default()
        });
        let first_loss = tr.step(&toks, &tgts, &mut off, &config, &rope, &ns, &be);
        let mut last_loss = first_loss;
        for _ in 0..10 {
            last_loss = tr.step(&toks, &tgts, &mut off, &config, &rope, &ns, &be);
        }

        // Backbone must remain bit-identical.
        assert_eq!(off.embed, embed_before);
        assert_eq!(off.lm_head, lm_head_before);
        for (l, prev) in off.layers.iter().zip(&layers_before) {
            assert_eq!(l.data, *prev);
        }
        // Exit gate must have updated and loss must have decreased.
        assert!(off.exit_gate_w != gate_w_before || off.exit_gate_b != gate_b_before);
        assert!(last_loss < first_loss, "stage2 loss did not drop: {first_loss} -> {last_loss}");
    }

    #[test]
    fn looped_stage1_training_decreases_loss() {
        let (config, mut off, rope, ns) = tiny_looped(3, true, true);
        let be = CpuBackend::new();
        let toks: Vec<i64> = vec![1, 4, 2, 5, 0];
        let tgts: Vec<i64> = vec![4, 2, 5, 0, 3];
        let mut tr = Trainer::new(&config, TrainConfig {
            lr: 0.03,
            muon_lr: 0.05,
            loop_kl_beta: 0.05,
            ..TrainConfig::default()
        });
        let l0 = tr.step(&toks, &tgts, &mut off, &config, &rope, &ns, &be);
        let mut l_last = l0;
        for _ in 0..12 {
            l_last = tr.step(&toks, &tgts, &mut off, &config, &rope, &ns, &be);
        }
        let st = tr.last_loop_stats.as_ref().expect("loop stats recorded");
        assert_eq!(st.step_losses.len(), 3);
        assert_eq!(st.mean_exit_probs.len(), 3);
        assert!((st.mean_exit_probs.iter().sum::<f32>() - 1.0).abs() < 1e-4);
        assert!(l_last < l0, "looped stage1 loss did not drop: {l0} -> {l_last}");
    }
}

#[cfg(test)]
mod rms_backward_tests {
    use super::*;

    /// Finite-difference check of `backward_scaled_rms_norm` (d_x and d_scale)
    /// with rms(x) far from 1, where the old missing-`inv_rms` bug showed.
    #[test]
    fn scaled_rms_norm_backward_matches_fd() {
        let n = 16;
        let x: Vec<f64> = (0..n).map(|i| 3.0 * ((i as f64 * 0.37).sin() + 0.2)).collect();
        let g: Vec<f64> = (0..n).map(|i| 0.5 + 0.1 * i as f64).collect();
        let w: Vec<f64> = (0..n).map(|i| ((i as f64) * 1.3).cos()).collect();
        let eps = 1e-6;
        // L = sum_i w_i * y_i, y = g * x / rms(x)
        let loss = |x: &[f64], g: &[f64]| -> f64 {
            let r = (x.iter().map(|v| v * v).sum::<f64>() / n as f64 + eps).sqrt();
            (0..n).map(|i| w[i] * g[i] * x[i] / r).sum()
        };
        let xf: Vec<f32> = x.iter().map(|&v| v as f32).collect();
        let gf: Vec<f32> = g.iter().map(|&v| v as f32).collect();
        let dyf: Vec<f32> = w.iter().map(|&v| v as f32).collect();
        let mut dx = vec![0.0f32; n];
        let mut dg = vec![0.0f32; n];
        backward_scaled_rms_norm(&dyf, &xf, &gf, &mut dx, &mut dg, eps as f32);
        let h = 1e-6;
        for i in 0..n {
            let mut xp = x.clone(); xp[i] += h;
            let mut xm = x.clone(); xm[i] -= h;
            let fd = (loss(&xp, &g) - loss(&xm, &g)) / (2.0 * h);
            assert!((fd - dx[i] as f64).abs() < 1e-4 * (1.0 + fd.abs()),
                "d_x[{i}]: fd {fd} vs analytic {}", dx[i]);
            let mut gp = g.clone(); gp[i] += h;
            let mut gm = g.clone(); gm[i] -= h;
            let fdg = (loss(&x, &gp) - loss(&x, &gm)) / (2.0 * h);
            assert!((fdg - dg[i] as f64).abs() < 1e-4 * (1.0 + fdg.abs()),
                "d_scale[{i}]: fd {fdg} vs analytic {}", dg[i]);
        }
    }
}
