//! The model interface shared by the CTM core and the transformer baseline.
//!
//! A model owns ONE shared core plus, per registered task, an input encoder
//! (tokens -> core input) and an output head (core features -> classes).
//! `k` is the thinking budget in ticks; fixed-depth models ignore it.

use crate::{Example, TaskSpec};

pub trait Model: Send {
    fn name(&self) -> String;
    /// Register a task; creates a fresh encoder + head. Returns its slot.
    fn add_task(&mut self, spec: &TaskSpec, seed: u64) -> usize;
    /// Re-initialise a task's encoder + head (fresh adapters on a kept core).
    fn reset_task(&mut self, slot: usize, seed: u64);
    /// Reset all optimiser moments and the step counter.
    fn reset_optimizer(&mut self);
    /// One optimiser step on a single-task batch, reading out at tick `k`.
    /// Returns the mean cross-entropy.
    fn train_step(&mut self, slot: usize, batch: &[Example], k: usize, lr: f32) -> f32;
    /// Argmax answers read out at every tick `1..=k_max` (one forward pass):
    /// `out[t][i]` = answer for example i after t+1 ticks. Fixed-depth models
    /// return a single row (the same answer for every k).
    fn predict_all_ticks(&mut self, slot: usize, batch: &[Example], k_max: usize) -> Vec<Vec<u32>>;
    /// Raw logits (before any softmax) of each example after `k` ticks
    /// (1-based, as in `predict_all_ticks`): `out[i]` has one entry per class
    /// of the task. Fixed-depth models ignore `k`. Its argmax is
    /// `predict_all_ticks(..)[k - 1][i]`.
    fn logits_at(&mut self, slot: usize, batch: &[Example], k: usize) -> Vec<Vec<f32>>;
    /// Trainable parameters in the shared core.
    fn core_params(&self) -> usize;
    /// Trainable parameters in one task's encoder + head.
    fn task_params(&self, slot: usize) -> usize;
}

/// Accuracy at each tick on an eval set, batched.
pub fn eval_by_tick(m: &mut dyn Model, slot: usize, set: &[Example], k_max: usize, bs: usize) -> Vec<f64> {
    let mut correct: Vec<usize> = Vec::new();
    for chunk in set.chunks(bs) {
        let preds = m.predict_all_ticks(slot, chunk, k_max);
        if correct.is_empty() { correct = vec![0; preds.len()]; }
        for (t, row) in preds.iter().enumerate() {
            correct[t] += row.iter().zip(chunk).filter(|(a, ex)| ex.correct(**a)).count();
        }
    }
    correct.iter().map(|&c| c as f64 / set.len().max(1) as f64).collect()
}
