//! Loss functions for transformer training.

/// Cross-entropy loss for language model training.
///
/// Takes logits [seq_len * vocab_size] and target token IDs [seq_len].
/// Returns (scalar loss, gradient w.r.t. logits).
pub fn cross_entropy(
    logits: &[f32],
    targets: &[i64],
    vocab_size: usize,
) -> (f32, Vec<f32>) {
    let seq_len = targets.len();
    debug_assert_eq!(logits.len(), seq_len * vocab_size);

    let mut total_loss = 0.0f32;
    let mut grad = vec![0.0f32; seq_len * vocab_size];

    for t in 0..seq_len {
        let offset = t * vocab_size;
        let row = &logits[offset..offset + vocab_size];
        let target = targets[t] as usize;

        let max = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut sum_exp = 0.0f32;
        for &v in row {
            sum_exp += (v - max).exp();
        }
        let log_sum_exp = max + sum_exp.ln();

        total_loss += log_sum_exp - row[target];

        let inv_sum = 1.0 / sum_exp;
        for i in 0..vocab_size {
            let prob = (row[i] - max).exp() * inv_sum;
            grad[offset + i] = prob;
        }
        grad[offset + target] -= 1.0;
    }

    let inv_seq = 1.0 / seq_len as f32;
    total_loss *= inv_seq;
    for g in &mut grad {
        *g *= inv_seq;
    }

    (total_loss, grad)
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn softplus_f32(x: f32) -> f32 {
    if x > 0.0 {
        x + (-x).exp().ln_1p()
    } else {
        x.exp().ln_1p()
    }
}

/// Output of Ouro Stage I entropy-regularized LoopLM loss (`arXiv:2510.25741 §3.3`).
#[derive(Debug, Clone)]
pub struct LoopStage1Loss {
    /// Total objective `E_t[L^(t)] - β H(p)` averaged over tokens.
    pub total_loss: f32,
    /// Expected cross-entropy `E_t[L^(t)]` averaged over tokens.
    pub task_loss: f32,
    /// Mean exit-distribution entropy `H(p)` averaged over tokens.
    pub entropy: f32,
    /// Mean cross-entropy at each recurrent step `t`.
    pub step_losses: Vec<f32>,
    /// Mean exit probability `p(t)` at each recurrent step `t`.
    pub mean_exit_probs: Vec<f32>,
    /// Gradients w.r.t. logits `[step][seq_len * vocab_size]`.
    pub d_logits_per_step: Vec<Vec<f32>>,
    /// Gradients w.r.t. exit-gate logits `[step][seq_len]` (last step is always 0).
    pub d_gate_logits_per_step: Vec<Vec<f32>>,
}

/// Ouro Stage I entropy-regularized LoopLM cross-entropy loss (Eq. 4):
///
/// `L = (1/M) Σ_i [ Σ_t p_ϕ(t | x_{1:i}) · ℓ_i^(t) - β · H(p_ϕ(· | x_{1:i})) ]`
///
/// where `λ_t = σ(gate_logits[t][i])`, `p(t) = λ_t · Π_{j<t}(1 - λ_j)` for
/// `t < T - 1`, and `p(T - 1) = Π_{j<T-1}(1 - λ_j)`.
///
/// Gate-logit gradients use the exact singularity-free survival identity:
/// `∂L_i/∂z_t = p_t (1 - λ_t) g_p[t] - λ_t Σ_{s>t} p_s g_p[s]`
/// where `g_p[s] = ℓ_i^(s) + β (1 + ln p_s)`.
pub fn loop_stage1_cross_entropy(
    logits_per_step: &[Vec<f32>],
    gate_logits_per_step: &[Vec<f32>],
    targets: &[i64],
    vocab_size: usize,
    beta: f32,
) -> LoopStage1Loss {
    let steps = logits_per_step.len();
    let seq_len = targets.len();
    assert!(steps >= 1, "loop_stage1_cross_entropy: empty steps");
    assert_eq!(
        steps,
        gate_logits_per_step.len(),
        "loop_stage1_cross_entropy: gate_logits_per_step length mismatch"
    );
    assert!(seq_len >= 1, "loop_stage1_cross_entropy: empty sequence");

    let mut d_logits_per_step = vec![vec![0.0f32; seq_len * vocab_size]; steps];
    let mut d_gate_logits_per_step = vec![vec![0.0f32; seq_len]; steps];
    let mut step_losses = vec![0.0f32; steps];
    let mut mean_exit_probs = vec![0.0f32; steps];
    let mut total_task = 0.0f32;
    let mut total_ent = 0.0f32;

    let inv_seq = 1.0 / seq_len as f32;

    let mut ce = vec![0.0f32; steps];
    let mut probs = vec![vec![0.0f32; vocab_size]; steps];
    let mut lam = vec![0.0f32; steps];
    let mut p = vec![0.0f32; steps];
    let mut g_p = vec![0.0f32; steps];
    let mut suf = vec![0.0f32; steps];

    for i in 0..seq_len {
        let target = targets[i] as usize;
        let offset = i * vocab_size;

        for t in 0..steps {
            debug_assert_eq!(logits_per_step[t].len(), seq_len * vocab_size);
            debug_assert_eq!(gate_logits_per_step[t].len(), seq_len);
            let row = &logits_per_step[t][offset..offset + vocab_size];
            let max = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut sum_exp = 0.0f32;
            for &v in row {
                sum_exp += (v - max).exp();
            }
            let lse = max + sum_exp.ln();
            ce[t] = lse - row[target];
            step_losses[t] += ce[t];

            let inv_sum = 1.0 / sum_exp;
            for v in 0..vocab_size {
                probs[t][v] = (row[v] - max).exp() * inv_sum;
            }
            probs[t][target] -= 1.0;

            lam[t] = sigmoid_f32(gate_logits_per_step[t][i]);
        }

        // Survival exit distribution over 0..steps.
        let mut surv = 1.0f32;
        for t in 0..steps - 1 {
            p[t] = lam[t] * surv;
            surv *= 1.0 - lam[t];
        }
        p[steps - 1] = surv;

        let mut token_task = 0.0f32;
        let mut token_ent = 0.0f32;
        for t in 0..steps {
            mean_exit_probs[t] += p[t];
            token_task += p[t] * ce[t];
            let ln_p = p[t].max(1e-30).ln();
            token_ent -= p[t] * ln_p;
            g_p[t] = ce[t] + beta * (1.0 + ln_p);

            let scale = p[t] * inv_seq;
            let dst = &mut d_logits_per_step[t][offset..offset + vocab_size];
            for v in 0..vocab_size {
                dst[v] = scale * probs[t][v];
            }
        }
        total_task += token_task;
        total_ent += token_ent;

        // Exact singularity-free gate-logit gradient:
        // dL_i/dz_t = p_t*(1 - lam_t)*g_p[t] - lam_t * sum_{s > t} p_s * g_p[s]
        let mut acc = 0.0f32;
        for t in (0..steps).rev() {
            suf[t] = acc;
            acc += p[t] * g_p[t];
        }
        for t in 0..steps - 1 {
            d_gate_logits_per_step[t][i] =
                (p[t] * (1.0 - lam[t]) * g_p[t] - lam[t] * suf[t]) * inv_seq;
        }
        d_gate_logits_per_step[steps - 1][i] = 0.0;
    }

    let task_loss = total_task * inv_seq;
    let entropy = total_ent * inv_seq;
    for s in &mut step_losses {
        *s *= inv_seq;
    }
    for m in &mut mean_exit_probs {
        *m *= inv_seq;
    }
    LoopStage1Loss {
        total_loss: task_loss - beta * entropy,
        task_loss,
        entropy,
        step_losses,
        mean_exit_probs,
        d_logits_per_step,
        d_gate_logits_per_step,
    }
}

/// Hyperparameters for Ouro Stage II focused adaptive exit training (`arXiv:2510.25741 §3.4`).
#[derive(Debug, Clone, Copy)]
pub struct LoopStage2Config {
    /// Logistic steepness `k` in `w_i^(t) = σ(k · (I_i^(t) - γ))`.
    pub slope_k: f32,
    /// Marginal loss-improvement threshold `γ`.
    pub threshold_gamma: f32,
}

impl Default for LoopStage2Config {
    fn default() -> Self {
        Self {
            slope_k: 50.0,
            threshold_gamma: 0.005,
        }
    }
}

/// Ouro Stage II focused adaptive gate loss (Eqs. 5–6).
///
/// Treats `logits_per_step` as detached (frozen LM) and returns
/// `(loss, d_gate_logits_per_step)`.
pub fn loop_stage2_adaptive_loss(
    logits_per_step: &[Vec<f32>],
    gate_logits_per_step: &[Vec<f32>],
    targets: &[i64],
    vocab_size: usize,
    cfg: LoopStage2Config,
) -> (f32, Vec<Vec<f32>>) {
    let steps = logits_per_step.len();
    let seq_len = targets.len();
    assert!(steps >= 1, "loop_stage2_adaptive_loss: empty steps");
    assert_eq!(steps, gate_logits_per_step.len());
    assert!(seq_len >= 1, "loop_stage2_adaptive_loss: empty sequence");

    let mut d_gate_logits_per_step = vec![vec![0.0f32; seq_len]; steps];
    if steps <= 1 {
        return (0.0, d_gate_logits_per_step);
    }

    // Detached per-step, per-token CE losses.
    let mut ce = vec![vec![0.0f32; seq_len]; steps];
    for t in 0..steps {
        debug_assert_eq!(logits_per_step[t].len(), seq_len * vocab_size);
        debug_assert_eq!(gate_logits_per_step[t].len(), seq_len);
        for i in 0..seq_len {
            let offset = i * vocab_size;
            let row = &logits_per_step[t][offset..offset + vocab_size];
            let target = targets[i] as usize;
            let max = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut sum_exp = 0.0f32;
            for &v in row {
                sum_exp += (v - max).exp();
            }
            ce[t][i] = (max + sum_exp.ln()) - row[target];
        }
    }

    let inv_norm = 1.0 / ((steps - 1) * seq_len) as f32;
    let mut total_loss = 0.0f32;
    for t in 1..steps {
        for i in 0..seq_len {
            let imp = (ce[t - 1][i] - ce[t][i]).max(0.0);
            let w = sigmoid_f32(cfg.slope_k * (imp - cfg.threshold_gamma));
            let z = gate_logits_per_step[t - 1][i];
            total_loss += w * softplus_f32(z) + (1.0 - w) * softplus_f32(-z);
            d_gate_logits_per_step[t - 1][i] = (sigmoid_f32(z) + w - 1.0) * inv_norm;
        }
    }

    (total_loss * inv_norm, d_gate_logits_per_step)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loop_stage1_and_stage2_gradients_match_fd() {
        let steps = 4usize;
        let seq_len = 3usize;
        let vocab = 5usize;
        let targets = vec![2i64, 0, 4];
        let beta = 0.08f32;

        let logits: Vec<Vec<f32>> = (0..steps)
            .map(|t| {
                (0..seq_len * vocab)
                    .map(|k| ((t * 17 + k * 7) as f32 * 0.23).sin() * 1.2 - 0.1 * t as f32)
                    .collect()
            })
            .collect();
        let gates: Vec<Vec<f32>> = (0..steps)
            .map(|t| {
                (0..seq_len)
                    .map(|i| ((t * 11 + i * 5 + 1) as f32 * 0.41).cos() * 0.9)
                    .collect()
            })
            .collect();

        // Stage I FD check on logits and gate logits.
        let out = loop_stage1_cross_entropy(&logits, &gates, &targets, vocab, beta);
        let eps = 5e-3f32;
        for t in 0..steps {
            for k in (0..seq_len * vocab).step_by(3) {
                let mut lp = logits.clone();
                let mut lm = logits.clone();
                lp[t][k] += eps;
                lm[t][k] -= eps;
                let fp = loop_stage1_cross_entropy(&lp, &gates, &targets, vocab, beta).total_loss;
                let fm = loop_stage1_cross_entropy(&lm, &gates, &targets, vocab, beta).total_loss;
                let fd = (fp - fm) / (2.0 * eps);
                let ana = out.d_logits_per_step[t][k];
                let rel = (fd - ana).abs() / fd.abs().max(ana.abs()).max(1e-3);
                assert!(rel < 2e-2, "stage1 logit[{t},{k}]: fd={fd} ana={ana} rel={rel}");
            }
            for i in 0..seq_len {
                let mut gp = gates.clone();
                let mut gm = gates.clone();
                gp[t][i] += eps;
                gm[t][i] -= eps;
                let fp = loop_stage1_cross_entropy(&logits, &gp, &targets, vocab, beta).total_loss;
                let fm = loop_stage1_cross_entropy(&logits, &gm, &targets, vocab, beta).total_loss;
                let fd = (fp - fm) / (2.0 * eps);
                let ana = out.d_gate_logits_per_step[t][i];
                let rel = (fd - ana).abs() / fd.abs().max(ana.abs()).max(1e-3);
                assert!(rel < 2e-2, "stage1 gate[{t},{i}]: fd={fd} ana={ana} rel={rel}");
            }
        }

        // Stage II FD check on gate logits.
        let cfg = LoopStage2Config { slope_k: 25.0, threshold_gamma: 0.01 };
        let (_s2_loss, s2_dg) = loop_stage2_adaptive_loss(&logits, &gates, &targets, vocab, cfg);
        for t in 0..steps {
            for i in 0..seq_len {
                let mut gp = gates.clone();
                let mut gm = gates.clone();
                gp[t][i] += eps;
                gm[t][i] -= eps;
                let fp = loop_stage2_adaptive_loss(&logits, &gp, &targets, vocab, cfg).0;
                let fm = loop_stage2_adaptive_loss(&logits, &gm, &targets, vocab, cfg).0;
                let fd = (fp - fm) / (2.0 * eps);
                let ana = s2_dg[t][i];
                let rel = (fd - ana).abs() / fd.abs().max(ana.abs()).max(1e-3);
                assert!(rel < 2e-2, "stage2 gate[{t},{i}]: fd={fd} ana={ana} rel={rel}");
            }
        }
    }
}
