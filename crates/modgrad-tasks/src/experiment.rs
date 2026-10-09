//! Training / evaluation loops shared by the CLI.

use crate::model::{eval_by_tick, Model};
use crate::{AnyTask, Example, Split};
use rand::{Rng, SeedableRng};
use std::time::Instant;

/// Fixed seed for every eval set: all runs and seeds sit the same exam.
pub const EVAL_SEED: u64 = 0xE7A1_5EED;

/// Ticks at which CTM accuracy is reported.
pub const EVAL_TICKS: [usize; 8] = [1, 2, 4, 8, 12, 16, 24, 32];

#[derive(Clone, Debug)]
pub struct TrainCfg {
    pub steps: usize,
    pub batch: usize,
    pub lr: f32,
    pub warmup: usize,
    /// Random readout tick K ~ U[k_min, k_max] per step (CTM only).
    pub k_min: usize,
    pub k_max: usize,
    pub eval_every: usize,
    pub eval_n: usize,
}

impl Default for TrainCfg {
    fn default() -> Self {
        Self { steps: 2000, batch: 64, lr: 1e-3, warmup: 200, k_min: 2, k_max: 16, eval_every: 0, eval_n: 1000 }
    }
}

pub struct TaskRun<'a> {
    pub task: &'a dyn AnyTask,
    pub slot: usize,
    pub eval: Vec<Example>,
}

/// Accuracy at each of `EVAL_TICKS` (fixed-depth models: same value repeated).
pub fn eval_ticks(m: &mut dyn Model, slot: usize, set: &[Example]) -> Vec<f64> {
    let k_max = *EVAL_TICKS.last().unwrap();
    let by = eval_by_tick(m, slot, set, k_max, 256);
    EVAL_TICKS.iter().map(|&k| by[(k - 1).min(by.len() - 1)]).collect()
}

/// Round-robin multi-task training. Calls `on_eval(step, task_index, accs)`
/// every `eval_every` steps (and at the end). Returns wall seconds.
pub fn train(m: &mut dyn Model, runs: &[TaskRun], cfg: &TrainCfg, seed: u64,
             mut on_eval: impl FnMut(usize, usize, &[f64], f32)) -> f64 {
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed ^ 0xDA7A);
    let t0 = Instant::now();
    let mut ema = vec![f32::NAN; runs.len()];
    for step in 1..=cfg.steps {
        let ti = (step - 1) % runs.len();
        let r = &runs[ti];
        let batch: Vec<Example> = (0..cfg.batch).map(|_| r.task.sample_example(&mut rng, Split::Train)).collect();
        let k = rng.random_range(cfg.k_min..=cfg.k_max);
        let lr = cfg.lr * (step as f32 / cfg.warmup.max(1) as f32).min(1.0);
        let loss = m.train_step(r.slot, &batch, k, lr);
        ema[ti] = if ema[ti].is_nan() { loss } else { 0.98 * ema[ti] + 0.02 * loss };
        let last = step == cfg.steps;
        if (cfg.eval_every > 0 && step % cfg.eval_every == 0) || last {
            for (i, r) in runs.iter().enumerate() {
                let accs = eval_ticks(m, r.slot, &r.eval);
                on_eval(step, i, &accs, ema[i]);
            }
        }
    }
    t0.elapsed().as_secs_f64()
}
