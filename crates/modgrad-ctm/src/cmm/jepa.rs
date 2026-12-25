//! Generic H-step Temporal JEPA forward world-model predictor over `Tape`.

use modgrad_autograd::{Tape, Tensor, Var};
use modgrad_compute::neuron::SimpleRng;

/// Linear H-step forward latent predictor:
/// `[z_t; mean(LTM_t); action_t] -> [stop_grad(z_{t+H}); obs_delta_t]`.
#[derive(Debug, Clone)]
pub struct TemporalJepa {
    pub in_dim: usize,
    pub out_dim: usize,
    pub horizon: usize,
    pub weight: Vec<f32>,
}

impl TemporalJepa {
    /// Initialize a new `TemporalJepa` predictor with `N(0, (0.25 / √in_dim)²)`.
    pub fn new(in_dim: usize, out_dim: usize, horizon: usize, seed: u64) -> Self {
        assert!(in_dim > 0 && out_dim > 0 && horizon > 0, "TemporalJepa dims/horizon must be > 0");
        let mut rng = SimpleRng::new(seed);
        let scale = (1.0 / in_dim as f32).sqrt() * 0.25;
        let weight: Vec<f32> = (0..in_dim * out_dim)
            .map(|_| rng.next_normal() * scale)
            .collect();
        Self { in_dim, out_dim, horizon, weight }
    }

    /// Lift the predictor weight matrix `[in_dim, out_dim]` onto `tape`.
    pub fn lift_tape(&self, tape: &mut Tape) -> Var {
        tape.leaf(Tensor {
            data: self.weight.clone(),
            rows: self.in_dim,
            cols: self.out_dim,
        })
    }

    /// Accumulate the H-step JEPA MSE loss across all valid steps `t ∈ 0..T-H`.
    ///
    /// Returns `(optional_scaled_loss_var, mean_raw_mse)`.
    #[allow(clippy::too_many_arguments)]
    pub fn loss_on_tape(
        &self,
        tape: &mut Tape,
        w_var: Var,
        z_vars: &[Var],
        ltm_means: &[Var],
        action_feats: &[Vec<f32>],
        obs_deltas: &[Option<&[f32]>],
        valid_steps: &[bool],
        coef: f32,
        inv_batch: f32,
    ) -> (Option<Var>, f32) {
        if coef <= 0.0 {
            return (None, 0.0);
        }
        let n_j = z_vars.len().saturating_sub(self.horizon);
        if n_j == 0 || ltm_means.len() < z_vars.len() {
            return (None, 0.0);
        }
        let n_valid = valid_steps.iter().take(n_j).filter(|&&v| v).count();
        if n_valid == 0 {
            return (None, 0.0);
        }
        let inv_j = coef * inv_batch / (n_valid as f32 * self.out_dim as f32);
        let mut acc: Option<Var> = None;
        let mut mse_sum = 0.0f32;

        for t in 0..n_j {
            if !valid_steps[t] {
                continue;
            }
            let a_len = action_feats[t].len();
            let a_v = tape.leaf(Tensor {
                data: action_feats[t].clone(),
                rows: 1,
                cols: a_len,
            });
            let zl = tape.hcat(z_vars[t], ltm_means[t]);
            let feat = tape.hcat(zl, a_v);
            let pred = tape.matmul(feat, w_var);

            let z_fut = &tape.val(z_vars[t + self.horizon]).data;
            let mut tgt = Vec::with_capacity(self.out_dim);
            tgt.extend_from_slice(z_fut);
            if let Some(delta) = obs_deltas[t] {
                tgt.extend_from_slice(delta);
            }
            debug_assert_eq!(tgt.len(), self.out_dim, "TemporalJepa target width mismatch");
            let tgt_v = tape.leaf(Tensor {
                data: tgt,
                rows: 1,
                cols: self.out_dim,
            });
            let diff = tape.sub(pred, tgt_v);
            let sq = tape.mul(diff, diff);
            let raw_mse = tape.sum(sq);
            mse_sum += tape.val(raw_mse).data[0] / (n_valid as f32 * self.out_dim as f32);
            let scaled = tape.scalar_mul(raw_mse, 0.5 * inv_j);
            acc = Some(match acc {
                None => scaled,
                Some(prev) => tape.add(prev, scaled),
            });
        }
        (acc, mse_sum)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use modgrad_autograd::grad_check;

    #[test]
    fn temporal_jepa_gradients_match_fd() {
        let jepa = TemporalJepa::new(3 + 3 + 2, 3 + 2, 2, 123);
        let z_data: Vec<Vec<f32>> = (0..4)
            .map(|t| vec![0.2 * t as f32, -0.3 + 0.1 * t as f32, 0.4])
            .collect();
        let lm_data: Vec<Vec<f32>> = (0..4)
            .map(|t| vec![0.1, 0.2 * t as f32, -0.1])
            .collect();
        let act = vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![1.0, 0.0], vec![0.0, 1.0]];
        let deltas_buf = vec![[0.5f32, -0.2], [-0.1, 0.3], [0.0, 0.0], [0.0, 0.0]];
        let deltas: Vec<Option<&[f32]>> = deltas_buf.iter().map(|d| Some(&d[..])).collect();
        let valid = vec![true, true, false, false];

        let eval = |w: &[f32]| -> (f32, Vec<f32>) {
            let mut t = Tape::new();
            let mut j = jepa.clone();
            j.weight = w.to_vec();
            let wv = j.lift_tape(&mut t);
            let zs: Vec<Var> = z_data.iter().map(|v| t.leaf(Tensor::from_slice(v, 1, 3))).collect();
            let lms: Vec<Var> = lm_data.iter().map(|v| t.leaf(Tensor::from_slice(v, 1, 3))).collect();
            let (loss, _) = j.loss_on_tape(&mut t, wv, &zs, &lms, &act, &deltas, &valid, 0.5, 1.0);
            let lv = loss.unwrap();
            let val = t.val(lv).data[0];
            let g = t.backward(lv).get(wv).data.clone();
            (val, g)
        };
        let (_, ana) = eval(&jepa.weight);
        let err = grad_check(&jepa.weight, &ana, |w| eval(w).0, 1e-3);
        assert!(err < 1e-2, "TemporalJepa FD err={err}");
    }
}
