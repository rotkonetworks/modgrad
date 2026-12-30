//! Optimizers — pure functions from (weights, gradients, state) → (weights, state).
//!
//! Each optimizer is a stateless type (ZST).
//! The mutable state (momentum, second moments) is explicit — passed in,
//! returned out. Learning rate comes from the Scheduler, not the optimizer.
//!
//! The training loop threads state through:
//!   let lr = scheduler.get_lr(step);
//!   opt_state = Adam::step(&mut weights, &grads, opt_state, lr, clip);

use modgrad_traits::optim::{adam_bias_correction, adamw_update};
use serde::{Deserialize, Serialize};

// ─── Optimizer trait ──────────────────────────────────────────

/// A weight update rule: (weights, gradients, state, lr) → state.
///
/// Weights are mutated in-place (performance — no allocation per step).
/// State is explicit: passed in and returned, never hidden behind &mut self.
/// Learning rate comes from the Scheduler (separation of concerns).
pub trait Optimizer {
    /// Optimizer-specific state (momentum, second moments, step count).
    type State;

    /// Create initial state for n parameters.
    fn init(n_params: usize, config: &OptimizerConfig) -> Self::State;

    /// One optimization step. Mutates weights, returns new state.
    fn step(
        weights: &mut [f32],
        grads: &[f32],
        state: Self::State,
        lr: f32,
        grad_clip: f32,
    ) -> Self::State;
}

/// Optimizer configuration (shared across all optimizer types).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OptimizerConfig {
    pub lr: f32,
    pub weight_decay: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub grad_clip: f32,
}

impl Default for OptimizerConfig {
    fn default() -> Self {
        Self {
            lr: 1e-3,
            weight_decay: 0.0,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            grad_clip: 1.0,
        }
    }
}

// ─── Gradient clipping (pure function) ────────────────────────

/// Compute gradient norm and clipping scale factor.
/// Pure function: grads in, scale out.
#[inline]
pub fn clip_scale(grads: &[f32], max_norm: f32) -> f32 {
    if max_norm <= 0.0 { return 1.0; }
    let norm: f32 = grads.iter().map(|g| g * g).sum::<f32>().sqrt();
    if norm > max_norm { max_norm / norm } else { 1.0 }
}

// ─── SGD ───────────────────────────────────────────────────

/// SGD with optional weight decay. Zero state.
pub struct Sgd;

impl Optimizer for Sgd {
    type State = ();

    fn init(_n_params: usize, _config: &OptimizerConfig) -> () {}

    fn step(
        weights: &mut [f32], grads: &[f32], _state: (),
        lr: f32, grad_clip: f32,
    ) -> () {
        let scale = clip_scale(grads, grad_clip);
        for (w, g) in weights.iter_mut().zip(grads) {
            *w -= lr * g * scale;
        }
    }
}

// ─── Adam ──────────────────────────────────────────────────

/// Adam optimizer state — explicit, serializable, inspectable.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdamState {
    pub m: Vec<f32>,  // first moment
    pub v: Vec<f32>,  // second moment
    pub t: usize,     // step count
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
}

/// Adam optimizer (Kingma & Ba 2014). Zero-sized type.
pub struct Adam;

impl Optimizer for Adam {
    type State = AdamState;

    fn init(n_params: usize, config: &OptimizerConfig) -> AdamState {
        AdamState {
            m: vec![0.0; n_params],
            v: vec![0.0; n_params],
            t: 0,
            beta1: config.beta1,
            beta2: config.beta2,
            eps: config.eps,
        }
    }

    fn step(
        weights: &mut [f32], grads: &[f32], mut state: AdamState,
        lr: f32, grad_clip: f32,
    ) -> AdamState {
        state.t += 1;
        let (bc1_inv, bc2_inv) = adam_bias_correction(state.beta1, state.beta2, state.t as u32);
        let scale = clip_scale(grads, grad_clip);
        adamw_update(weights, grads, &mut state.m, &mut state.v,
            lr, state.beta1, state.beta2, state.eps, 0.0, bc1_inv, bc2_inv, scale);
        state
    }
}

// ─── AdamW ─────────────────────────────────────────────────

/// AdamW: decoupled weight decay (Loshchilov & Hutter 2017). Zero-sized type.
pub struct AdamW;

/// AdamW state — same structure as Adam, plus weight decay.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdamWState {
    pub m: Vec<f32>,
    pub v: Vec<f32>,
    pub t: usize,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
}

impl Optimizer for AdamW {
    type State = AdamWState;

    fn init(n_params: usize, config: &OptimizerConfig) -> AdamWState {
        AdamWState {
            m: vec![0.0; n_params],
            v: vec![0.0; n_params],
            t: 0,
            beta1: config.beta1,
            beta2: config.beta2,
            eps: config.eps,
            weight_decay: config.weight_decay,
        }
    }

    fn step(
        weights: &mut [f32], grads: &[f32], mut state: AdamWState,
        lr: f32, grad_clip: f32,
    ) -> AdamWState {
        state.t += 1;
        let (bc1_inv, bc2_inv) = adam_bias_correction(state.beta1, state.beta2, state.t as u32);
        let scale = clip_scale(grads, grad_clip);
        adamw_update(weights, grads, &mut state.m, &mut state.v,
            lr, state.beta1, state.beta2, state.eps, state.weight_decay, bc1_inv, bc2_inv, scale);
        state
    }
}

// ─── Muon (Newton-Schulz Orthogonalized Momentum) ──────────
// Keller Jordan et al. (2024/2025) + Moonlight RMS scaling (Liu et al. 2025).
// Applies 5-step quintic Newton-Schulz orthogonalization to 2D weight matrices
// (`rows >= 2 && cols >= 2`), falling back to AdamW for 1D biases, norms, and
// scalar parameters.

/// Configuration for [`Muon`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MuonConfig {
    pub lr: f32,
    /// Momentum factor `β` for 2D Muon matrices (default `0.95`).
    pub momentum: f32,
    /// Use Nesterov lookahead momentum before Newton-Schulz (default `true`).
    pub nesterov: bool,
    /// Newton-Schulz iterations (default `5`).
    pub ns_steps: usize,
    /// Decoupled weight decay applied to both 2D Muon and 1D AdamW params.
    pub weight_decay: f32,
    /// AdamW `β₁` for 1D parameters (default `0.9`).
    pub adam_beta1: f32,
    /// AdamW `β₂` for 1D parameters (default `0.999`).
    pub adam_beta2: f32,
    /// AdamW `ε` for 1D parameters (default `1e-8`).
    pub adam_eps: f32,
    pub grad_clip: f32,
}

impl Default for MuonConfig {
    fn default() -> Self {
        Self {
            lr: 3e-4,
            momentum: 0.95,
            nesterov: true,
            ns_steps: 5,
            weight_decay: 1e-4,
            adam_beta1: 0.9,
            adam_beta2: 0.999,
            adam_eps: 1e-8,
            grad_clip: 0.5,
        }
    }
}

/// Persistent state for [`Muon`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MuonState {
    /// Momentum buffer for all parameters (Muon `m` on 2D, AdamW `m` on 1D).
    pub m: Vec<f32>,
    /// Second-moment buffer (used on 1D AdamW parameters).
    pub v: Vec<f32>,
    pub t: usize,
    pub config: MuonConfig,
}

/// Quintic Newton-Schulz iteration that maps a 2D matrix `G` (`rows × cols`,
/// row-major) to its approximate nearest semi-orthogonal matrix `U Vᵀ`.
///
/// Uses the optimal quintic coefficients `(3.4445, -4.7750, 2.0315)` from
/// Jordan et al. (2024), working along the shorter dimension so complexity is
/// `O(steps · min(r, c)² · max(r, c))`.
pub fn newton_schulz5(mat: &mut [f32], rows: usize, cols: usize, steps: usize) {
    assert_eq!(mat.len(), rows * cols);
    if rows == 0 || cols == 0 || steps == 0 {
        return;
    }
    let norm = mat.iter().map(|&x| x * x).sum::<f32>().sqrt();
    if norm < 1e-12 || !norm.is_finite() {
        return;
    }
    let inv = 1.0 / (norm + 1e-7);
    for x in mat.iter_mut() {
        *x *= inv;
    }

    const A: f32 = 3.4445;
    const B: f32 = -4.7750;
    const C: f32 = 2.0315;

    // Transpose if tall (`rows > cols`) so `r <= c` and Gram matrix `X Xᵀ` is `r × r`.
    let transposed = rows > cols;
    let (r, c) = if transposed { (cols, rows) } else { (rows, cols) };
    let mut x = vec![0.0f32; r * c];
    if transposed {
        for i in 0..rows {
            for j in 0..cols {
                x[j * rows + i] = mat[i * cols + j];
            }
        }
    } else {
        x.copy_from_slice(mat);
    }

    let mut gram = vec![0.0f32; r * r];
    let mut gram2 = vec![0.0f32; r * r];
    let mut poly = vec![0.0f32; r * r];
    let mut next = vec![0.0f32; r * c];

    for _ in 0..steps {
        // gram = X · Xᵀ  [r, r]
        for i in 0..r {
            let ri = &x[i * c..(i + 1) * c];
            for j in i..r {
                let rj = &x[j * c..(j + 1) * c];
                let mut dot = 0.0f32;
                for k in 0..c {
                    dot += ri[k] * rj[k];
                }
                gram[i * r + j] = dot;
                gram[j * r + i] = dot;
            }
        }
        // gram2 = gram · gram  [r, r] (contiguous i-k-j for SIMD auto-vectorization)
        gram2.fill(0.0);
        for i in 0..r {
            let g2_row = &mut gram2[i * r..(i + 1) * r];
            let gi = &gram[i * r..(i + 1) * r];
            for k in 0..r {
                let aik = gi[k];
                let gk = &gram[k * r..(k + 1) * r];
                for j in 0..r {
                    g2_row[j] += aik * gk[j];
                }
            }
        }
        // poly = B · gram + C · gram2  [r, r]
        for idx in 0..(r * r) {
            poly[idx] = B * gram[idx] + C * gram2[idx];
        }
        // next = A · X + poly · X  [r, c] (contiguous i-k-j for SIMD auto-vectorization)
        for i in 0..r {
            let nx_row = &mut next[i * c..(i + 1) * c];
            let xi = &x[i * c..(i + 1) * c];
            for j in 0..c {
                nx_row[j] = A * xi[j];
            }
            let pi = &poly[i * r..(i + 1) * r];
            for k in 0..r {
                let pik = pi[k];
                let xk = &x[k * c..(k + 1) * c];
                for j in 0..c {
                    nx_row[j] += pik * xk[j];
                }
            }
        }
        std::mem::swap(&mut x, &mut next);
    }

    if transposed {
        for i in 0..rows {
            for j in 0..cols {
                mat[i * cols + j] = x[j * rows + i];
            }
        }
    } else {
        mat.copy_from_slice(&x);
    }
}

/// Hybrid Muon + AdamW optimizer for flat parameter stores (`ParamStore`).
pub struct Muon;

impl Muon {
    pub fn init(n_params: usize, config: &MuonConfig) -> MuonState {
        MuonState {
            m: vec![0.0; n_params],
            v: vec![0.0; n_params],
            t: 0,
            config: config.clone(),
        }
    }

    /// **Muon Split** (GLM-5, arXiv:2602.15763 §2.1): split a multi-head
    /// projection matrix `(offset, rows, cols)` with `rows == n_heads * d_head`
    /// into `n_heads` independent `(offset_h, d_head, cols)` descriptors so each
    /// attention head (`W_Q`, `W_K`, `W_V`) is orthogonalized at its own scale.
    ///
    /// In GLM-5 this closes the MLA-vs-GQA gap and keeps attention logits stable
    /// without logit clipping. If `n_heads <= 1` or `rows` is not divisible by
    /// `n_heads`, returns the unsplit descriptor as a single-element `Vec`.
    pub fn split_head_shapes(
        offset: usize,
        rows: usize,
        cols: usize,
        n_heads: usize,
    ) -> Vec<(usize, usize, usize)> {
        if n_heads <= 1 || rows % n_heads != 0 {
            return vec![(offset, rows, cols)];
        }
        let d_head = rows / n_heads;
        let stride = d_head * cols;
        (0..n_heads)
            .map(|h| (offset + h * stride, d_head, cols))
            .collect()
    }

    /// Build a flat shape descriptor list over `(name, offset, rows, cols)`
    /// entries, automatically splitting multi-head attention projections
    /// (`.wq`, `.wk`, `.wv`) along rows via [`Self::split_head_shapes`].
    pub fn build_head_split_shapes(
        entries: &[(&str, usize, usize, usize)],
        n_heads: usize,
    ) -> Vec<(usize, usize, usize)> {
        let mut shapes = Vec::with_capacity(entries.len() + n_heads * 3);
        for &(name, offset, rows, cols) in entries {
            let is_qkv = name.ends_with(".wq") || name.ends_with(".wk") || name.ends_with(".wv");
            if is_qkv && n_heads > 1 && rows % n_heads == 0 {
                shapes.extend(Self::split_head_shapes(offset, rows, cols, n_heads));
            } else {
                shapes.push((offset, rows, cols));
            }
        }
        shapes
    }

    /// Update `weights` given flat `grads` and per-tensor `(offset, rows, cols)`
    /// descriptors (e.g. from `ParamStore::entries`).
    ///
    /// - 2D tensors (`rows >= 2 && cols >= 2`): Muon (momentum + 5-step Newton-Schulz
    ///   orthogonalization + Moonlight RMS scaling `0.2 · √max(r, c)` + decoupled decay).
    /// - 1D/scalar tensors (`rows <= 1 || cols <= 1`): AdamW with the same `lr`.
    pub fn step_slices(
        weights: &mut [f32],
        grads: &[f32],
        shapes: &[(usize, usize, usize)],
        mut state: MuonState,
        lr: f32,
        grad_clip: f32,
    ) -> MuonState {
        state.t += 1;
        let scale = clip_scale(grads, grad_clip);
        let cfg = &state.config;
        let (bc1_inv, bc2_inv) = adam_bias_correction(cfg.adam_beta1, cfg.adam_beta2, state.t as u32);

        #[allow(clippy::too_many_arguments)]
        fn update_slice(
            w: &mut [f32],
            g: &[f32],
            m: &mut [f32],
            v: &mut [f32],
            rows: usize,
            cols: usize,
            cfg: &MuonConfig,
            lr: f32,
            bc1_inv: f32,
            bc2_inv: f32,
            scale: f32,
            scratch: &mut Vec<f32>,
        ) {
            let len = rows * cols;
            let wd = cfg.weight_decay;
            let beta = cfg.momentum;
            if rows >= 2 && cols >= 2 {
                scratch.resize(len, 0.0);
                for i in 0..len {
                    let gi = g[i] * scale;
                    m[i] = beta * m[i] + gi;
                    scratch[i] = if cfg.nesterov { gi + beta * m[i] } else { m[i] };
                }
                newton_schulz5(scratch, rows, cols, cfg.ns_steps);
                // Moonlight RMS-matched LR scaling (0.2 * sqrt(max(r, c))) so Muon
                // shares AdamW's learning rate scale across arbitrary matrix shapes.
                let rms_scale = 0.2 * (rows.max(cols) as f32).sqrt();
                let step_lr = lr * rms_scale;
                for i in 0..len {
                    w[i] -= step_lr * scratch[i] + lr * wd * w[i];
                }
            } else {
                adamw_update(
                    w,
                    g,
                    m,
                    v,
                    lr,
                    cfg.adam_beta1,
                    cfg.adam_beta2,
                    cfg.adam_eps,
                    wd,
                    bc1_inv,
                    bc2_inv,
                    scale,
                );
            }
        }

        #[cfg(feature = "full")]
        {
            let mut valid: Vec<(usize, usize, usize)> = shapes
                .iter()
                .copied()
                .filter(|&(offset, rows, cols)| {
                    let len = rows * cols;
                    len > 0
                        && offset + len <= weights.len()
                        && offset + len <= grads.len()
                        && offset + len <= state.m.len()
                        && offset + len <= state.v.len()
                })
                .collect();
            valid.sort_unstable_by_key(|&(offset, _, _)| offset);
            let disjoint = valid
                .windows(2)
                .all(|pair| pair[0].0 + pair[0].1 * pair[0].2 <= pair[1].0);
            if disjoint && valid.len() > 1 {
                use rayon::prelude::*;
                let mut rem_w = weights;
                let mut rem_m = state.m.as_mut_slice();
                let mut rem_v = state.v.as_mut_slice();
                let mut cursor = 0usize;
                let mut slices = Vec::with_capacity(valid.len());
                for (offset, rows, cols) in valid {
                    let len = rows * cols;
                    let skip = offset - cursor;
                    let (_, tail_w) = rem_w.split_at_mut(skip);
                    let (w_sl, rest_w) = tail_w.split_at_mut(len);
                    rem_w = rest_w;
                    let (_, tail_m) = rem_m.split_at_mut(skip);
                    let (m_sl, rest_m) = tail_m.split_at_mut(len);
                    rem_m = rest_m;
                    let (_, tail_v) = rem_v.split_at_mut(skip);
                    let (v_sl, rest_v) = tail_v.split_at_mut(len);
                    rem_v = rest_v;
                    let g_sl = &grads[offset..offset + len];
                    slices.push((w_sl, g_sl, m_sl, v_sl, rows, cols));
                    cursor = offset + len;
                }
                slices.into_par_iter().for_each_init(
                    Vec::new,
                    |scratch, (w, g, m, v, rows, cols)| {
                        update_slice(
                            w, g, m, v, rows, cols, cfg, lr, bc1_inv, bc2_inv, scale, scratch,
                        );
                    },
                );
                return state;
            }
        }

        let mut scratch = Vec::new();
        for &(offset, rows, cols) in shapes {
            let len = rows * cols;
            if len == 0 || offset + len > weights.len() || offset + len > grads.len() {
                continue;
            }
            update_slice(
                &mut weights[offset..offset + len],
                &grads[offset..offset + len],
                &mut state.m[offset..offset + len],
                &mut state.v[offset..offset + len],
                rows,
                cols,
                cfg,
                lr,
                bc1_inv,
                bc2_inv,
                scale,
                &mut scratch,
            );
        }
        state
    }
}

/// Stateful in-place optimizer wrapper eliminating `std::mem::replace` glue
/// across `AdamW` and hybrid `Muon` (with optional per-head Q/K/V splitting).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ParamOptimizer {
    AdamW(AdamWState),
    Muon {
        state: MuonState,
        shapes: Vec<(usize, usize, usize)>,
    },
}

impl ParamOptimizer {
    /// Construct an `AdamW` optimizer for `n_params` flat parameters.
    pub fn adamw(n_params: usize, config: &OptimizerConfig) -> Self {
        Self::AdamW(AdamW::init(n_params, config))
    }

    /// Construct a hybrid `Muon` + `AdamW` optimizer for `n_params` flat
    /// parameters and per-tensor `(offset, rows, cols)` shape descriptors.
    pub fn muon(
        n_params: usize,
        config: &MuonConfig,
        shapes: Vec<(usize, usize, usize)>,
    ) -> Self {
        Self::Muon {
            state: Muon::init(n_params, config),
            shapes,
        }
    }

    /// Apply one optimization step in-place.
    pub fn step(&mut self, weights: &mut [f32], grads: &[f32], lr: f32, grad_clip: f32) {
        match self {
            Self::AdamW(st) => {
                let taken = std::mem::replace(
                    st,
                    AdamWState {
                        m: Vec::new(),
                        v: Vec::new(),
                        t: 0,
                        beta1: 0.9,
                        beta2: 0.999,
                        eps: 1e-8,
                        weight_decay: 0.0,
                    },
                );
                *st = AdamW::step(weights, grads, taken, lr, grad_clip);
            }
            Self::Muon { state, shapes } => {
                let taken = std::mem::replace(
                    state,
                    MuonState {
                        m: Vec::new(),
                        v: Vec::new(),
                        t: 0,
                        config: MuonConfig::default(),
                    },
                );
                *state = Muon::step_slices(weights, grads, shapes, taken, lr, grad_clip);
            }
        }
    }

    /// Reset optimizer moments and step count while keeping the variant and
    /// tensor shape descriptors.
    pub fn reset(&mut self, lr: f32, weight_decay: f32, grad_clip: f32) {
        match self {
            Self::AdamW(st) => {
                let n = st.m.len();
                let cfg = OptimizerConfig {
                    lr,
                    weight_decay,
                    beta1: st.beta1,
                    beta2: st.beta2,
                    eps: st.eps,
                    grad_clip,
                };
                *st = AdamW::init(n, &cfg);
            }
            Self::Muon { state, .. } => {
                let n = state.m.len();
                let mcfg = MuonConfig {
                    lr,
                    weight_decay,
                    grad_clip,
                    ..state.config.clone()
                };
                *state = Muon::init(n, &mcfg);
            }
        }
    }
}

// ─── Scheduler ─────────────────────────────────────────────
// Pure function: step → lr.

/// Learning rate scheduler: step → lr.
pub trait Scheduler {
    fn get_lr(&self, step: usize) -> f32;
}

/// Constant learning rate.
pub struct ConstantLR { pub lr: f32 }
impl Scheduler for ConstantLR {
    fn get_lr(&self, _step: usize) -> f32 { self.lr }
}

/// Linear warmup then constant.
pub struct LinearWarmup {
    pub base_lr: f32,
    pub warmup_steps: usize,
}
impl Scheduler for LinearWarmup {
    fn get_lr(&self, step: usize) -> f32 {
        if step < self.warmup_steps {
            self.base_lr * (step + 1) as f32 / self.warmup_steps as f32
        } else {
            self.base_lr
        }
    }
}

/// Cosine annealing with warmup.
pub struct WarmupCosine {
    pub base_lr: f32,
    pub min_lr: f32,
    pub warmup_steps: usize,
    pub total_steps: usize,
}
impl Scheduler for WarmupCosine {
    fn get_lr(&self, step: usize) -> f32 {
        if step < self.warmup_steps {
            self.base_lr * (step + 1) as f32 / self.warmup_steps as f32
        } else {
            let progress = (step - self.warmup_steps) as f32
                / (self.total_steps - self.warmup_steps).max(1) as f32;
            let cosine = (1.0 + (std::f32::consts::PI * progress).cos()) / 2.0;
            self.min_lr + (self.base_lr - self.min_lr) * cosine
        }
    }
}

/// Warmup → stable → linear cooldown ("WSD", the modded-nanogpt shape):
/// linear warmup over `warmup_steps`, flat at `base_lr`, then over the last
/// `cooldown_frac` of `total_steps` a linear decay to `floor_frac · base_lr`.
/// Steps past `total_steps` stay at the floor.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct WarmupStableDecay {
    pub base_lr: f32,
    pub warmup_steps: usize,
    pub total_steps: usize,
    /// Fraction of `total_steps` spent cooling down, in [0, 1].
    pub cooldown_frac: f32,
    /// Final lr as a fraction of `base_lr` (modded-nanogpt: 0.3).
    pub floor_frac: f32,
}

impl WarmupStableDecay {
    /// Multiplier on `base_lr` at `step`, in [floor_frac, 1].
    pub fn multiplier(&self, step: usize) -> f32 {
        assert!((0.0..=1.0).contains(&self.cooldown_frac), "cooldown_frac in [0,1]");
        if step < self.warmup_steps {
            return (step + 1) as f32 / self.warmup_steps as f32;
        }
        let cd = ((1.0 - self.cooldown_frac) * self.total_steps as f32) as usize;
        let cd = cd.max(self.warmup_steps);
        if step < cd || self.total_steps <= cd {
            return 1.0;
        }
        let t = ((step - cd) as f32 / (self.total_steps - cd) as f32).min(1.0);
        1.0 - t * (1.0 - self.floor_frac)
    }
}

impl Scheduler for WarmupStableDecay {
    fn get_lr(&self, step: usize) -> f32 {
        self.base_lr * self.multiplier(step)
    }
}

/// One training stage: from the previous stage's `until_step` up to (not
/// including) this one's, train at this sequence length and batch.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Stage {
    pub until_step: usize,
    /// Tokens per sequence.
    pub seq_len: usize,
    /// Micro-batches accumulated per optimizer step (the batch size).
    pub grad_accum: usize,
    /// Learning-rate multiplier for this stage, applied on top of the
    /// scheduler (modded-nanogpt scales it as (batch / batch₀)^0.5–0.6).
    pub lr_mul: f32,
}

/// Batch-size / sequence-length warmup: a step → `Stage` lookup. The last
/// stage holds for every step past its `until_step`.
///
/// Composed with an lr schedule, one optimizer step of the transformer
/// `Trainer` looks like:
///
/// ```text
/// let st = stages.at(step);
/// trainer.set_lr_mul(wsd.multiplier(step) * st.lr_mul);
/// let micro: Vec<(&[i64], &[i64])> = (0..st.grad_accum)
///     .map(|_| loader.next_pair(st.seq_len))
///     .collect();
/// trainer.step_batch(&micro, &mut offloader, &config, &rope, &norm_scale, &backend);
/// ```
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StageSchedule {
    stages: Vec<Stage>,
}

impl StageSchedule {
    /// `stages` must be non-empty with strictly increasing `until_step`,
    /// non-zero `seq_len` / `grad_accum`, and positive `lr_mul`.
    pub fn new(stages: Vec<Stage>) -> Self {
        assert!(!stages.is_empty(), "StageSchedule: no stages");
        for w in stages.windows(2) {
            assert!(w[0].until_step < w[1].until_step, "StageSchedule: until_step must increase");
        }
        for s in &stages {
            assert!(s.seq_len > 0 && s.grad_accum > 0, "StageSchedule: zero seq_len or grad_accum");
            assert!(s.lr_mul > 0.0 && s.lr_mul.is_finite(), "StageSchedule: lr_mul must be positive");
        }
        Self { stages }
    }

    /// A single stage that never changes.
    pub fn constant(seq_len: usize, grad_accum: usize) -> Self {
        Self::new(vec![Stage { until_step: usize::MAX, seq_len, grad_accum, lr_mul: 1.0 }])
    }

    pub fn at(&self, step: usize) -> &Stage {
        self.stages.iter().find(|s| step < s.until_step).unwrap_or_else(|| self.stages.last().unwrap())
    }

    pub fn stages(&self) -> &[Stage] {
        &self.stages
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sgd_step() {
        let mut w = vec![1.0, 2.0, 3.0];
        let g = vec![0.1, 0.2, 0.3];
        Sgd::step(&mut w, &g, (), 0.1, 0.0);
        assert!((w[0] - 0.99).abs() < 1e-6);
        assert!((w[1] - 1.98).abs() < 1e-6);
    }

    #[test]
    fn adam_converges() {
        let cfg = OptimizerConfig { lr: 0.1, grad_clip: 0.0, ..Default::default() };
        let mut state = Adam::init(1, &cfg);
        let mut w = vec![5.0];
        for _ in 0..100 {
            let g = vec![w[0]]; // gradient = w (minimize w²/2)
            state = Adam::step(&mut w, &g, state, 0.1, 0.0);
        }
        assert!(w[0].abs() < 0.1, "Adam should converge near 0, got {}", w[0]);
    }

    #[test]
    fn adam_state_is_explicit() {
        let cfg = OptimizerConfig::default();
        let state = Adam::init(3, &cfg);
        assert_eq!(state.t, 0);
        assert_eq!(state.m.len(), 3);
        // State is inspectable, serializable, checkpointable
        let json = serde_json::to_string(&state).unwrap();
        assert!(json.contains("\"t\":0"));
    }

    #[test]
    fn param_optimizer_adamw_and_muon_step() {
        let cfg = OptimizerConfig { lr: 0.1, weight_decay: 0.0, grad_clip: 0.0, ..Default::default() };
        let mut opt_a = ParamOptimizer::adamw(4, &cfg);
        let mut wa = vec![2.0f32; 4];
        for _ in 0..80 {
            let g = wa.clone();
            opt_a.step(&mut wa, &g, 0.1, 0.0);
        }
        assert!(wa.iter().all(|v| v.abs() < 0.2), "AdamW did not converge: {wa:?}");
        opt_a.reset(0.05, 1e-4, 0.5);
        match opt_a {
            ParamOptimizer::AdamW(st) => assert_eq!(st.t, 0),
            _ => panic!("expected AdamW"),
        }

        let entries = [("blk.0.wq", 0usize, 4usize, 2usize), ("blk.0.b", 8usize, 1usize, 2usize)];
        let shapes = Muon::build_head_split_shapes(&entries, 2);
        assert_eq!(shapes, vec![(0, 2, 2), (4, 2, 2), (8, 1, 2)]);
        let mcfg = MuonConfig { lr: 0.05, weight_decay: 0.0, grad_clip: 0.0, ..Default::default() };
        let mut opt_m = ParamOptimizer::muon(10, &mcfg, shapes);
        let mut wm = vec![1.0f32; 10];
        let g = vec![0.5f32; 10];
        let before = wm.clone();
        opt_m.step(&mut wm, &g, 0.05, 0.0);
        assert!(wm.iter().zip(&before).all(|(a, b)| a < b));
        opt_m.reset(0.01, 1e-4, 0.5);
        match opt_m {
            ParamOptimizer::Muon { state, shapes } => {
                assert_eq!(state.t, 0);
                assert_eq!(shapes.len(), 3);
            }
            _ => panic!("expected Muon"),
        }
    }

    #[test]
    fn warmup_cosine_schedule() {
        let sched = WarmupCosine { base_lr: 1e-3, min_lr: 1e-5, warmup_steps: 100, total_steps: 1000 };
        assert!((sched.get_lr(0) - 1e-5).abs() < 1e-5);
        assert!((sched.get_lr(100) - 1e-3).abs() < 1e-5);
        assert!(sched.get_lr(500) < 1e-3);
        assert!(sched.get_lr(999) < sched.get_lr(500));
    }

    #[test]
    fn wsd_shape() {
        let s = WarmupStableDecay { base_lr: 1.0, warmup_steps: 10, total_steps: 100, cooldown_frac: 0.5, floor_frac: 0.3 };
        assert!((s.get_lr(0) - 0.1).abs() < 1e-6);
        assert!((s.get_lr(9) - 1.0).abs() < 1e-6);
        assert_eq!(s.get_lr(30), 1.0);
        assert_eq!(s.get_lr(49), 1.0);
        assert!((s.get_lr(75) - 0.65).abs() < 1e-6);
        assert!((s.get_lr(100) - 0.3).abs() < 1e-6);
        assert!((s.get_lr(500) - 0.3).abs() < 1e-6);
        // Monotone non-increasing after warmup.
        for t in 10..200 { assert!(s.get_lr(t + 1) <= s.get_lr(t) + 1e-7); }
    }

    #[test]
    fn wsd_without_cooldown_is_flat() {
        let s = WarmupStableDecay { base_lr: 2.0, warmup_steps: 0, total_steps: 10, cooldown_frac: 0.0, floor_frac: 0.0 };
        for t in 0..20 { assert_eq!(s.get_lr(t), 2.0); }
    }

    #[test]
    fn stage_lookup() {
        let s = StageSchedule::new(vec![
            Stage { until_step: 100, seq_len: 256, grad_accum: 1, lr_mul: 1.0 },
            Stage { until_step: 300, seq_len: 512, grad_accum: 2, lr_mul: 1.52 },
            Stage { until_step: 400, seq_len: 1024, grad_accum: 3, lr_mul: 1.73 },
        ]);
        assert_eq!(s.at(0).seq_len, 256);
        assert_eq!(s.at(99).seq_len, 256);
        assert_eq!(s.at(100).grad_accum, 2);
        assert_eq!(s.at(399).seq_len, 1024);
        assert_eq!(s.at(10_000).seq_len, 1024);
    }

    #[test]
    #[should_panic(expected = "until_step must increase")]
    fn stage_schedule_rejects_unordered() {
        StageSchedule::new(vec![
            Stage { until_step: 10, seq_len: 1, grad_accum: 1, lr_mul: 1.0 },
            Stage { until_step: 10, seq_len: 1, grad_accum: 1, lr_mul: 1.0 },
        ]);
    }

    #[test]
    fn newton_schulz5_orthogonalizes_both_wide_and_tall() {
        // Test with an ill-conditioned diagonal + rotation matrix:
        // quintic NS5 (a=3.4445, b=-4.775, c=2.0315) maps singular values in (0, 1] into ~[0.65, 1.25],
        // compressing a 20:1 condition number down to <2:1 for both wide and tall shapes!
        let mut wide = vec![0.0f32; 32]; // 4x8
        let scales = [1.0f32, 0.4, 0.15, 0.05];
        for i in 0..4 {
            wide[i * 8 + i] = scales[i];
        }
        newton_schulz5(&mut wide, 4, 8, 5);
        for i in 0..4 {
            for j in 0..4 {
                let dot: f32 = (0..8).map(|k| wide[i * 8 + k] * wide[j * 8 + k]).sum();
                if i == j {
                    assert!(dot > 0.45 && dot < 1.55, "wide diag ({i},{i})={dot}");
                } else {
                    assert!(dot.abs() < 1e-4, "wide offdiag ({i},{j})={dot}");
                }
            }
        }
        // Tall 8x4 matrix with 20:1 singular value spread
        let mut tall = vec![0.0f32; 32];
        for i in 0..4 {
            tall[i * 4 + i] = scales[i];
        }
        newton_schulz5(&mut tall, 8, 4, 5);
        for i in 0..4 {
            for j in 0..4 {
                let dot: f32 = (0..8).map(|k| tall[k * 4 + i] * tall[k * 4 + j]).sum();
                if i == j {
                    assert!(dot > 0.45 && dot < 1.55, "tall diag ({i},{i})={dot}");
                } else {
                    assert!(dot.abs() < 1e-4, "tall offdiag ({i},{j})={dot}");
                }
            }
        }
    }

    #[test]
    fn muon_step_slices_minimizes_2d_and_1d_params() {
        // 2x3 matrix (Muon) + 1x2 bias (AdamW)
        let shapes = [(0usize, 2usize, 3usize), (6usize, 1usize, 2usize)];
        let target = [0.5f32, -0.4, 0.2, -0.3, 0.7, -0.1, 0.25, -0.5];
        let mut w = vec![0.0f32; 8];
        let cfg = MuonConfig { lr: 0.08, momentum: 0.85, weight_decay: 0.0, grad_clip: 0.0, ..MuonConfig::default() };
        let mut st = Muon::init(8, &cfg);
        let init_loss: f32 = w.iter().zip(&target).map(|(a, b)| (a - b).powi(2)).sum();
        for step in 0..160 {
            let lr = 0.08 * (1.0 - step as f32 / 162.0).max(0.01);
            let g: Vec<f32> = w.iter().zip(&target).map(|(a, b)| 2.0 * (a - b)).collect();
            st = Muon::step_slices(&mut w, &g, &shapes, st, lr, 0.0);
        }
        let final_loss: f32 = w.iter().zip(&target).map(|(a, b)| (a - b).powi(2)).sum();
        assert!(final_loss < init_loss * 0.01, "muon failed to converge: {init_loss} -> {final_loss}");
    }

    #[test]
    fn muon_split_head_shapes_partitions_and_orthogonalizes_per_head() {
        let split = Muon::split_head_shapes(10, 8, 6, 4);
        assert_eq!(split, vec![(10, 2, 6), (22, 2, 6), (34, 2, 6), (46, 2, 6)]);
        // Non-divisible or n_heads<=1 falls back to unsplit.
        assert_eq!(Muon::split_head_shapes(4, 7, 6, 4), vec![(4, 7, 6)]);
        assert_eq!(Muon::split_head_shapes(4, 8, 6, 1), vec![(4, 8, 6)]);
        // Per-head orthogonalization normalizes head 0 and head 1 independently even
        // when head 0 has 100× larger gradient norm than head 1.
        let mut w_split = vec![0.0f32; 2 * 2 * 4];
        let mut g = vec![0.0f32; 16];
        g[0] = 100.0; g[5] = 100.0; // head 0
        g[8] = 1.0; g[13] = 1.0;    // head 1 (100× smaller)
        let cfg = MuonConfig { lr: 0.1, momentum: 0.0, weight_decay: 0.0, grad_clip: 0.0, ..MuonConfig::default() };
        let st = Muon::init(16, &cfg);
        let shapes = Muon::split_head_shapes(0, 4, 4, 2);
        let _ = Muon::step_slices(&mut w_split, &g, &shapes, st, 0.1, 0.0);
        let h0_norm: f32 = w_split[0..8].iter().map(|x| x * x).sum::<f32>().sqrt();
        let h1_norm: f32 = w_split[8..16].iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((h0_norm - h1_norm).abs() < 1e-4 && h0_norm > 0.01, "per-head step norms diverged: {h0_norm} vs {h1_norm}");
    }
}
