//! Per-completion weights that turn scored samples into weighted-MLE data.
//!
//! Song, Zhang, Tajwar et al., "Training Foundation Models with a Single
//! Algorithm", arXiv:2610.40564. For one prompt, `N` completions are sampled
//! and each gets a reward (a number; no task is assumed). The functions here
//! map the `N` rewards to one weight `A_i` per completion; every completion
//! token then carries `A_i` in a [`crate::weighted_mle::WeightedSeq`]
//! ([`completion_seqs`]) and the update is the ordinary weighted-MLE loss.
//!
//! | objective | rewards | weight `A_i` |
//! |---|---|---|
//! | [`maxrl_weights`] | `{0, 1}` | `r_i / p̂`, `p̂ = (Σ r)/N`; all 0 if `p̂ = 0` |
//! | [`maxrl_baselined_weights`] | `{0, 1}` | `(r_i − p̂)/p̂`; all 0 if `p̂ = 0` |
//! | [`reinforce_weights`] | `[0, 1]` | `r_i` |
//! | [`tailrl_weights`] | `[0, 1]` | `∫₀^{r_i} 1/q̂(τ) dτ`, `q̂(τ) = #{j: r_j > τ}/N` |
//!
//! MaxRL is the empirical success-conditioned target: the average weighted
//! score `(1/N) Σ A_i g_i` is the mean of `g` over the correct completions.
//! REINFORCE has the same target with prompts weighted by `p̂`, i.e.
//! `reinforce = p̂ · maxrl`. TailRL extends MaxRL to continuous rewards and
//! reduces to it on binary rewards.

use crate::weighted_mle::{WeightedSeq, WeightedSeqError};

/// Why a reward vector was rejected.
#[derive(Clone, Debug, PartialEq)]
pub enum RewardError {
    /// A binary objective got a reward other than exactly 0 or 1.
    NotBinary { index: usize, value: f32 },
    /// A reward is NaN, infinite, or outside `[0, 1]`.
    OutOfRange { index: usize, value: f32 },
}

impl std::fmt::Display for RewardError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for RewardError {}

fn check_unit(rewards: &[f32]) -> Result<(), RewardError> {
    for (index, &value) in rewards.iter().enumerate() {
        if !(0.0..=1.0).contains(&value) {
            return Err(RewardError::OutOfRange { index, value });
        }
    }
    Ok(())
}

fn check_binary(rewards: &[f32]) -> Result<(), RewardError> {
    for (index, &value) in rewards.iter().enumerate() {
        if value != 0.0 && value != 1.0 {
            return Err(RewardError::NotBinary { index, value });
        }
    }
    Ok(())
}

/// Empirical success rate `p̂ = (# rewards equal to 1)/N` of binary rewards.
/// `N = 0` gives 0.
pub fn success_rate(rewards: &[f32]) -> Result<f32, RewardError> {
    check_binary(rewards)?;
    if rewards.is_empty() {
        return Ok(0.0);
    }
    let c = rewards.iter().filter(|&&r| r == 1.0).count();
    Ok(c as f32 / rewards.len() as f32)
}

/// MaxRL weights for binary rewards: `A_i = r_i / p̂`, i.e. `1/p̂` for a
/// correct completion and 0 otherwise. If no completion is correct
/// (`p̂ = 0`) every weight is 0 and the prompt contributes no update.
pub fn maxrl_weights(rewards: &[f32]) -> Result<Vec<f32>, RewardError> {
    let p = success_rate(rewards)?;
    if p == 0.0 {
        return Ok(vec![0.0; rewards.len()]);
    }
    Ok(rewards.iter().map(|&r| r / p).collect())
}

/// Baseline-subtracted MaxRL: `A_i = (r_i − p̂)/p̂`, all 0 if `p̂ = 0`. Its
/// on-policy expected gradient equals [`maxrl_weights`]' because the baseline
/// term `−1 · Σ_i ∇log π(y_i)` has zero expectation. Incorrect completions
/// get `−1`, so these weights are negative; [`WeightedSeq`] accepts them.
pub fn maxrl_baselined_weights(rewards: &[f32]) -> Result<Vec<f32>, RewardError> {
    let p = success_rate(rewards)?;
    if p == 0.0 {
        return Ok(vec![0.0; rewards.len()]);
    }
    Ok(rewards.iter().map(|&r| (r - p) / p).collect())
}

/// REINFORCE weights for rewards in `[0, 1]`: `A_i = r_i`. For binary rewards
/// this is MaxRL's success-conditioned target with the prompt weighted by
/// `p̂`: `reinforce_weights = p̂ · maxrl_weights`.
pub fn reinforce_weights(rewards: &[f32]) -> Result<Vec<f32>, RewardError> {
    check_unit(rewards)?;
    Ok(rewards.to_vec())
}

/// TailRL weights for continuous rewards in `[0, 1]`.
///
/// # Warning: Weighted MLE Only — Do Not Multiply Signed PPO/GAE Advantages
///
/// `tailrl_weights` returns **non-negative** sample weights `A_i >= 0` designed
/// for weighted-MLE / SFT objectives (`-A_i * log π(y_i | x)`), where winning
/// completions receive higher positive weight and losing completions receive
/// weight near `0`. **Never multiply zero-mean signed actor-critic advantages
/// (`advantage *= A_i`)**: zeroing out losing trajectories erases negative
/// advantage feedback and can slow PPO learning by >10× (observed empirically
/// in controlled Warlok RL ablations). For PPO, use uniform advantages or
/// baseline-subtracted weights only when matching the exact estimator.
///
/// The target is `∫₀¹ ν(y|x) 1{r > τ} / q(x, τ) dτ`, `q(x, τ) = P(r > τ)`.
/// With `N` samples and `q̂(τ) = #{j : r_j > τ}/N`, sample `i` gets
///
/// ```text
/// A_i = ∫₀^{r_i} 1/q̂(τ) dτ = ∫₀^{r_i} N / #{j : r_j > τ} dτ.
/// ```
///
/// `q̂` is piecewise constant between sorted rewards. Sort ascending,
/// `s_(1) ≤ … ≤ s_(N)`, and set `s_(0) = 0`. On `τ ∈ [s_(m−1), s_(m))` of
/// positive length, `r_j > τ ⇔ r_j ≥ s_(m)`, and since `s_(m−1) < s_(m)` the
/// first sample with value `s_(m)` has rank `m`, so `#{r_j > τ} = N − m + 1`.
/// Zero-length intervals (ties) contribute nothing. Hence the sample of rank
/// `k` gets
///
/// ```text
/// A_(k) = Σ_{m=1}^{k} (s_(m) − s_(m−1)) · N / (N − m + 1),
/// ```
///
/// a prefix sum; tied rewards get equal weights, and the divisor is `≥ 1`.
///
/// Binary reduction: with `c` correct of `N`, the only positive increment is
/// at `m = N − c + 1` (from 0 to 1), with factor `N/c = 1/p̂`. Correct samples
/// get `1/p̂`, incorrect get 0, all-incorrect gives all 0: [`maxrl_weights`].
/// Note the first segment `[0, s_(1))` has `q̂ = 1`, so equal rewards
/// `r_i = r > 0` all get weight `r`.
pub fn tailrl_weights(rewards: &[f32]) -> Result<Vec<f32>, RewardError> {
    check_unit(rewards)?;
    let n = rewards.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| rewards[a].total_cmp(&rewards[b]));
    let mut out = vec![0.0f32; n];
    let mut acc = 0.0f64;
    let mut prev = 0.0f64;
    for (m0, &i) in order.iter().enumerate() {
        // m = m0 + 1; N − m + 1 = n − m0.
        let s = rewards[i] as f64;
        acc += (s - prev) * n as f64 / (n - m0) as f64;
        prev = s;
        out[i] = acc as f32;
    }
    Ok(out)
}

/// The objectives above, as a value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RlObjective {
    MaxRl,
    MaxRlBaselined,
    Reinforce,
    TailRl,
}

/// Weights for one prompt's `N` rewards under `objective`.
pub fn rl_weights(objective: RlObjective, rewards: &[f32]) -> Result<Vec<f32>, RewardError> {
    match objective {
        RlObjective::MaxRl => maxrl_weights(rewards),
        RlObjective::MaxRlBaselined => maxrl_baselined_weights(rewards),
        RlObjective::Reinforce => reinforce_weights(rewards),
        RlObjective::TailRl => tailrl_weights(rewards),
    }
}

/// One [`WeightedSeq`] per completion: `prompt ++ completions[i]`, prompt
/// masked, every completion token weighted `weights[i]`. Zero-weight
/// completions are kept: their tokens count in `T_B`.
pub fn completion_seqs(
    prompt: &[u32],
    completions: &[Vec<u32>],
    weights: &[f32],
) -> Result<Vec<WeightedSeq>, WeightedSeqError> {
    assert_eq!(completions.len(), weights.len(), "one weight per completion");
    completions
        .iter()
        .zip(weights)
        .map(|(c, &w)| {
            let mut toks = Vec::with_capacity(prompt.len() + c.len());
            toks.extend_from_slice(prompt);
            toks.extend_from_slice(c);
            WeightedSeq::completion(toks, prompt.len(), w)
        })
        .collect()
}

/// **IcePop** training-inference mismatch filter (GLM-5, arXiv:2602.15763 §3.2 Eq. 1).
///
/// Given `log π_train(a|s)` and `log π_infer(a|s)` at the rollout policy checkpoint,
/// computes `ρ = exp(log_p_train - log_p_infer)` and returns `ρ` when
/// `1/beta <= ρ <= beta`, or `0.0` outside that trust band (suppressing tokens
/// corrupted by inference-engine / quantization / async-lag divergence).
/// GLM-5 uses `beta = 2.0`.
#[inline]
pub fn icepop_weight(log_p_train: f32, log_p_infer: f32, beta: f32) -> f32 {
    debug_assert!(beta >= 1.0);
    let rho = (log_p_train - log_p_infer).clamp(-20.0, 20.0).exp();
    if rho >= 1.0 / beta && rho <= beta {
        rho
    } else {
        0.0
    }
}

/// **Direct Double-Sided Importance Sampling** mask for asynchronous RL
/// (GLM-5, arXiv:2602.15763 §4.1.2 Eq. 3–5).
///
/// Reuses rollout log-probabilities directly without storing historical
/// checkpoints: `r = exp(log_p_train - log_p_rollout)`, returning `r` if
/// `1 - eps_low < r < 1 + eps_high` and `0.0` otherwise (hard trust-region
/// masking of stale/off-policy tokens). GLM-5 uses `eps_low = 0.20, eps_high = 0.28`.
#[inline]
pub fn double_sided_is_weight(
    log_p_train: f32,
    log_p_rollout: f32,
    eps_low: f32,
    eps_high: f32,
) -> f32 {
    let r = (log_p_train - log_p_rollout).clamp(-20.0, 20.0).exp();
    if r > 1.0 - eps_low && r < 1.0 + eps_high {
        r
    } else {
        0.0
    }
}

/// **On-Policy Cross-Stage Distillation** advantage (GLM-5, arXiv:2602.15763 §3.5 Eq. 2).
///
/// Computes the detached reverse-KL token/action advantage
/// `Â = sg[log π_teacher(a|s) - log π_student(a|s)]` on trajectories sampled
/// **on-policy** from the student. Eliminates exposure bias vs offline
/// behavioral cloning and prevents catastrophic forgetting across RL stages.
#[inline]
pub fn on_policy_distill_advantage(log_p_teacher: f32, log_p_student: f32) -> f32 {
    log_p_teacher - log_p_student
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(state: &mut u64) -> f32 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*state >> 40) as f32) / ((1u64 << 24) as f32)
    }

    #[test]
    fn maxrl_weights_at_p0_quarter_one() {
        assert_eq!(maxrl_weights(&[0.0, 0.0, 0.0, 0.0]).unwrap(), vec![0.0; 4]);
        assert_eq!(maxrl_weights(&[0.0, 1.0, 0.0, 0.0]).unwrap(), vec![0.0, 4.0, 0.0, 0.0]);
        assert_eq!(maxrl_weights(&[1.0; 4]).unwrap(), vec![1.0; 4]);
        assert_eq!(maxrl_weights(&[]).unwrap(), Vec::<f32>::new());
        assert_eq!(maxrl_weights(&[0.5]), Err(RewardError::NotBinary { index: 0, value: 0.5 }));
    }

    #[test]
    fn maxrl_average_score_is_mean_over_correct() {
        let rewards = [1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let a = maxrl_weights(&rewards).unwrap();
        let mut st = 5u64;
        let d = 3;
        let g: Vec<Vec<f32>> = (0..rewards.len()).map(|_| (0..d).map(|_| lcg(&mut st) - 0.5).collect()).collect();
        for k in 0..d {
            let avg: f64 = (0..8).map(|i| a[i] as f64 * g[i][k] as f64).sum::<f64>() / 8.0;
            let correct: Vec<usize> = (0..8).filter(|&i| rewards[i] == 1.0).collect();
            let mean: f64 = correct.iter().map(|&i| g[i][k] as f64).sum::<f64>() / correct.len() as f64;
            assert!((avg - mean).abs() < 1e-6, "{avg} vs {mean}");
        }
    }

    #[test]
    fn maxrl_baselined_weights_values() {
        let w = maxrl_baselined_weights(&[0.0, 1.0, 0.0, 0.0]).unwrap();
        assert_eq!(w, vec![-1.0, 3.0, -1.0, -1.0]);
        // Differs from MaxRL by −1 on every completion (zero-mean baseline).
        let m = maxrl_weights(&[0.0, 1.0, 0.0, 0.0]).unwrap();
        assert!(w.iter().zip(&m).all(|(b, a)| (a - b - 1.0).abs() < 1e-6));
        assert_eq!(maxrl_baselined_weights(&[0.0; 3]).unwrap(), vec![0.0; 3]);
        // Negative weights are accepted by WeightedSeq.
        assert!(completion_seqs(&[1, 2], &[vec![3, 4]], &[-1.0]).is_ok());
    }

    #[test]
    fn reinforce_weights_are_rewards_and_scale_maxrl_by_p_hat() {
        assert_eq!(reinforce_weights(&[0.0, 0.3, 1.0]).unwrap(), vec![0.0, 0.3, 1.0]);
        assert!(matches!(reinforce_weights(&[1.5]), Err(RewardError::OutOfRange { .. })));
        assert!(matches!(reinforce_weights(&[f32::NAN]), Err(RewardError::OutOfRange { .. })));
        let r = [1.0, 0.0, 1.0, 1.0, 0.0];
        let p = success_rate(&r).unwrap();
        let m = maxrl_weights(&r).unwrap();
        let re = reinforce_weights(&r).unwrap();
        assert!(re.iter().zip(&m).all(|(a, b)| (a - p * b).abs() < 1e-6));
    }

    #[test]
    fn tailrl_reduces_to_maxrl_on_binary_rewards() {
        let mut st = 11u64;
        for n in 1..=12 {
            for _ in 0..20 {
                let r: Vec<f32> = (0..n).map(|_| if lcg(&mut st) < 0.4 { 1.0 } else { 0.0 }).collect();
                let t = tailrl_weights(&r).unwrap();
                let m = maxrl_weights(&r).unwrap();
                for (a, b) in t.iter().zip(&m) {
                    assert!((a - b).abs() <= 1e-5 * b.max(1.0), "{r:?}: {t:?} vs {m:?}");
                }
            }
        }
    }

    /// Midpoint rule on `K` cells of `[0, 1]`, recomputing `q̂(τ)` per cell.
    fn tailrl_brute(r: &[f32], k: usize) -> Vec<f64> {
        let n = r.len() as f64;
        let h = 1.0 / k as f64;
        r.iter()
            .map(|&ri| {
                let ri = ri as f64;
                let mut acc = 0.0;
                for c in 0..k {
                    let lo = c as f64 * h;
                    if lo >= ri {
                        break;
                    }
                    let tau = lo + 0.5 * h;
                    let width = (ri - lo).min(h);
                    // Sample q̂ inside the covered part of the cell.
                    let tau = if width < h { lo + 0.5 * width } else { tau };
                    let cnt = r.iter().filter(|&&x| x as f64 > tau).count() as f64;
                    acc += width * n / cnt;
                }
                acc
            })
            .collect()
    }

    #[test]
    fn tailrl_matches_brute_force_integral() {
        let mut st = 0xBEEFu64;
        for n in [1usize, 2, 3, 5, 8, 16] {
            for _ in 0..5 {
                let mut r: Vec<f32> = (0..n).map(|_| lcg(&mut st)).collect();
                if n >= 3 {
                    r[1] = r[0]; // a tie
                    r[2] = 0.0; // a zero reward
                }
                let t = tailrl_weights(&r).unwrap();
                let b = tailrl_brute(&r, 100_000);
                for i in 0..n {
                    assert!((t[i] as f64 - b[i]).abs() < 1e-3 * b[i].max(1.0), "{r:?}: {t:?} vs {b:?}");
                }
                if n >= 3 {
                    assert_eq!(t[0], t[1]);
                    assert_eq!(t[2], 0.0);
                }
            }
        }
        // Equal positive rewards: q̂ = 1 below them, weight = r.
        assert_eq!(tailrl_weights(&[0.5, 0.5]).unwrap(), vec![0.5, 0.5]);
    }

    #[test]
    fn completion_seqs_mask_prompt_and_keep_failures() {
        let s = completion_seqs(&[7, 8], &[vec![1, 2, 3], vec![4]], &[2.0, 0.0]).unwrap();
        assert_eq!(s[0].weights, vec![0.0, 0.0, 2.0, 2.0, 2.0]);
        assert_eq!(s[1].weights, vec![0.0, 0.0, 0.0]);
        assert_eq!(s[1].num_loss_tokens(), 1);
    }

    #[test]
    fn glm5_icepop_double_sided_is_and_on_policy_distill() {
        // IcePop: inside [0.5, 2.0] passes rho; outside masks to 0.
        assert!((icepop_weight(-1.0, -1.0, 2.0) - 1.0).abs() < 1e-6);
        assert!((icepop_weight(-1.0 + 0.5, -1.0, 2.0) - 0.5f32.exp()).abs() < 1e-5);
        assert_eq!(icepop_weight(-1.0 + 1.0, -1.0, 2.0), 0.0); // e > 2.0
        assert_eq!(icepop_weight(-1.0 - 1.0, -1.0, 2.0), 0.0); // e^-1 < 0.5

        // Direct Double-Sided IS with GLM-5 asymmetric band (0.20, 0.28) => (0.80, 1.28).
        assert!((double_sided_is_weight(-2.0, -2.0, 0.20, 0.28) - 1.0).abs() < 1e-6);
        assert!((double_sided_is_weight(-2.0 + 0.22, -2.0, 0.20, 0.28) - 0.22f32.exp()).abs() < 1e-5); // 1.246 < 1.28
        assert_eq!(double_sided_is_weight(-2.0 + 0.30, -2.0, 0.20, 0.28), 0.0); // 1.35 >= 1.28
        assert_eq!(double_sided_is_weight(-2.0 - 0.25, -2.0, 0.20, 0.28), 0.0); // 0.779 <= 0.80

        // On-policy cross-stage distillation advantage = log(pi_teacher / pi_student).
        assert!((on_policy_distill_advantage(-0.5, -1.2) - 0.7).abs() < 1e-6);
        assert!((on_policy_distill_advantage(-1.5, -0.5) - (-1.0)).abs() < 1e-6);
    }
}
