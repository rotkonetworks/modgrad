//! Muon optimizer (NorMuon variant): Nesterov momentum → Polar Express
//! orthogonalisation → per-lane second-moment equalisation → cautious WD.
//!
//! For 2D weight matrices only. 1D params must use AdamW.
//!
//! Pipeline:
//!   1. Nesterov momentum on the gradient
//!   2. Polar Express (`TransformerOps::polar_express`): Frobenius-normalise,
//!      then quintic maps drive every singular value to ≈ 1
//!   3. NorMuon lane equaliser (arXiv 2510.05491): one lane per entry of the
//!      longer dimension, EMA of its mean squared update, rescale each lane by
//!      the inverse root, then restore the update's pre-equalisation
//!      Frobenius norm so `lr` keeps its meaning
//!   4. Cautious weight decay: only where sign(update) == sign(param)
//!
//! The step is `lr · √max(1, rows/cols)`, the usual Muon shape factor.

use super::super::ops::TransformerOps;

/// Muon optimizer state for a single 2D weight matrix.
pub struct Muon {
    /// Momentum buffer [rows * cols].
    momentum: Vec<f32>,
    /// Per-lane EMA of the mean squared orthogonalised update
    /// [max(rows, cols)].
    lane_energy: Vec<f32>,
    rows: usize,
    cols: usize,
    /// Timestep.
    t: u64,
    /// Steps whose orthogonalisation produced a non-finite value (the step
    /// is then skipped for this matrix).
    pub nonfinite_steps: u64,
    /// Learning rate.
    pub lr: f32,
    /// Momentum coefficient (default: 0.95).
    pub mu: f32,
    /// Lane-energy EMA decay (default: 0.95).
    pub var_beta: f32,
    /// Weight decay coefficient (default: 0.01).
    pub weight_decay: f32,
}

impl Muon {
    pub fn new(rows: usize, cols: usize, lr: f32) -> Self {
        assert!(rows > 0 && cols > 0, "Muon: empty matrix {rows}x{cols}");
        Self {
            momentum: vec![0.0; rows * cols],
            lane_energy: vec![0.0; rows.max(cols)],
            rows,
            cols,
            t: 0,
            nonfinite_steps: 0,
            lr,
            mu: 0.95,
            var_beta: 0.95,
            weight_decay: 0.01,
        }
    }

    /// `√max(1, rows/cols)`: tall matrices get a proportionally larger step
    /// so the per-entry update RMS matches square ones.
    pub fn shape_scale(&self) -> f32 {
        (self.rows as f32 / self.cols as f32).max(1.0).sqrt()
    }

    /// Perform one optimization step.
    ///
    /// `params`: mutable weight matrix [rows * cols], row-major.
    /// `grads`: gradient matrix [rows * cols], row-major.
    /// `backend`: for Polar Express computation.
    pub fn step(&mut self, params: &mut [f32], grads: &[f32], backend: &dyn TransformerOps) {
        assert_eq!(params.len(), self.rows * self.cols, "Muon: params shape");
        assert_eq!(grads.len(), self.rows * self.cols, "Muon: grads shape");

        self.t += 1;
        let (rows, cols) = (self.rows, self.cols);

        // ── 1. Nesterov momentum ────────────────────────────
        let mut update = vec![0.0f32; rows * cols];
        for i in 0..rows * cols {
            self.momentum[i] = self.mu * self.momentum[i] + grads[i];
            update[i] = self.mu * self.momentum[i] + grads[i];
        }

        // ── 2. Polar Express (normalises internally) ────────
        backend.polar_express(&mut update, rows, cols);
        if update.iter().any(|v| !v.is_finite()) {
            self.nonfinite_steps += 1;
            debug_assert!(false, "Muon: polar_express produced a non-finite value");
            return;
        }

        // ── 3. NorMuon lane equaliser ───────────────────────
        self.equalize(&mut update);

        // ── 4. Cautious weight decay + update ───────────────
        let lr = self.lr * self.shape_scale();
        for (p, &g) in params.iter_mut().zip(&update) {
            // Decay only where the update already moves p toward zero.
            if self.weight_decay > 0.0 && g * *p > 0.0 {
                *p -= lr * self.weight_decay * *p;
            }
            *p -= lr * g;
        }
    }

    /// Rescale each lane (row when tall, column when wide) by the inverse
    /// root of its bias-corrected energy EMA, then restore the input's
    /// Frobenius norm.
    fn equalize(&mut self, update: &mut [f32]) {
        let (rows, cols) = (self.rows, self.cols);
        let by_row = rows >= cols;
        let (lanes, lane_len) = if by_row { (rows, cols) } else { (cols, rows) };
        let at = |l: usize, k: usize| if by_row { l * cols + k } else { k * cols + l };

        let mut power = vec![0.0f32; lanes];
        for (l, pw) in power.iter_mut().enumerate() {
            *pw = (0..lane_len).map(|k| update[at(l, k)].powi(2)).sum::<f32>() / lane_len as f32;
        }
        let bc = 1.0 - self.var_beta.powi(self.t.clamp(1, i32::MAX as u64) as i32);
        let mut gain = vec![0.0f32; lanes];
        let (mut pre, mut post) = (0.0f32, 0.0f32);
        for l in 0..lanes {
            let e = &mut self.lane_energy[l];
            *e = self.var_beta * *e + (1.0 - self.var_beta) * power[l];
            gain[l] = 1.0 / (*e / bc).max(1e-10).sqrt();
            pre += power[l];
            post += power[l] * gain[l] * gain[l];
        }
        let restore = if post > 1e-20 { (pre / post).sqrt() } else { 1.0 };
        for l in 0..lanes {
            let s = gain[l] * restore;
            for k in 0..lane_len { update[at(l, k)] *= s; }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::cpu;
    use modgrad_compute::backend::CpuBackend;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }
    }

    /// Scalar check of the maps: every σ ∈ [0.01, 1]/margin lands near 1.
    #[test]
    fn maps_drive_singular_values_to_one() {
        for i in 0..=2000 {
            let s0 = 10f32.powf(-2.0 + 2.0 * i as f32 / 2000.0) / cpu::FROBENIUS_MARGIN;
            let mut s = s0;
            for (a, b, c) in cpu::POLAR_MAPS { s = a * s + b * s.powi(3) + c * s.powi(5); }
            assert!((s - 1.0).abs() < 2e-3, "σ0={s0} → {s}");
        }
    }

    /// Gram of the short side of `x` [rows×cols], as [n×n].
    fn short_gram(x: &[f32], rows: usize, cols: usize) -> (Vec<f32>, usize) {
        let n = rows.min(cols);
        let mut g = vec![0.0f32; n * n];
        for i in 0..n {
            for j in 0..n {
                g[i * n + j] = if rows > cols {
                    (0..rows).map(|k| x[k * cols + i] * x[k * cols + j]).sum()
                } else {
                    (0..cols).map(|k| x[i * cols + k] * x[j * cols + k]).sum()
                };
            }
        }
        (g, n)
    }

    /// Full-rank tall, wide and square inputs come out (semi-)orthogonal,
    /// including a matrix whose spectrum is dominated by one direction —
    /// the case the old ‖X‖_F/√min(r,c) pre-scale pushed past σ = 1.
    #[test]
    fn polar_express_orthogonalises_every_shape() {
        let mut rng = Lcg(7);
        for &(rows, cols, spike) in &[(24, 8, 0.0), (8, 24, 0.0), (16, 16, 0.0), (24, 8, 20.0), (8, 24, 20.0)] {
            let u: Vec<f32> = (0..rows).map(|_| rng.next()).collect();
            let v: Vec<f32> = (0..cols).map(|_| rng.next()).collect();
            let mut x: Vec<f32> = (0..rows * cols).map(|_| rng.next()).collect();
            for r in 0..rows { for c in 0..cols { x[r * cols + c] += spike * u[r] * v[c]; } }
            cpu::polar_express(&mut x, rows, cols);
            let (g, n) = short_gram(&x, rows, cols);
            for i in 0..n {
                for j in 0..n {
                    let want = if i == j { 1.0 } else { 0.0 };
                    assert!((g[i * n + j] - want).abs() < 0.05,
                        "{rows}x{cols} spike {spike}: G[{i},{j}] = {}", g[i * n + j]);
                }
            }
        }
    }

    /// The equaliser changes lane balance but not the update's norm.
    #[test]
    fn equalizer_preserves_frobenius_norm() {
        let mut rng = Lcg(3);
        for &(rows, cols) in &[(12, 5), (5, 12)] {
            let mut m = Muon::new(rows, cols, 0.02);
            for _ in 0..3 {
                let mut u: Vec<f32> = (0..rows * cols).map(|i| rng.next() * (1 + i % 4) as f32).collect();
                let before = u.iter().map(|v| v * v).sum::<f32>().sqrt();
                m.equalize(&mut u);
                let after = u.iter().map(|v| v * v).sum::<f32>().sqrt();
                assert!((before - after).abs() < 1e-4 * before, "{rows}x{cols}: {before} → {after}");
            }
        }
    }

    /// One step moves a quadratic's weights downhill and stays finite.
    #[test]
    fn step_descends_quadratic() {
        let (rows, cols) = (10, 6);
        let mut rng = Lcg(11);
        let target: Vec<f32> = (0..rows * cols).map(|_| rng.next()).collect();
        let mut w = vec![0.0f32; rows * cols];
        let mut m = Muon::new(rows, cols, 0.02);
        m.weight_decay = 0.0;
        let loss = |w: &[f32]| w.iter().zip(&target).map(|(a, b)| (a - b).powi(2)).sum::<f32>();
        let be = CpuBackend::new();
        let l0 = loss(&w);
        for _ in 0..50 {
            let g: Vec<f32> = w.iter().zip(&target).map(|(a, b)| 2.0 * (a - b)).collect();
            m.step(&mut w, &g, &be);
        }
        assert_eq!(m.nonfinite_steps, 0);
        assert!(loss(&w) < 0.2 * l0, "{l0} → {}", loss(&w));
    }
}
