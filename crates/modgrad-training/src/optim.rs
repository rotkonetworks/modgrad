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
}
