//! Pure-math reinforcement-learning utilities (wasm32-safe, zero extra deps).
//!
//! Provides GAE, advantage normalization, temperature-scaled masked categorical
//! sampling, and PPO clipped surrogate coefficient calculation so downstream RL
//! binaries don't re-implement boilerplate math.

/// Compute Generalized Advantage Estimation (`GAE(γ, λ)`).
///
/// Returns `(advantages, returns)` where `returns[i] = advantages[i] + values[i]`.
pub fn compute_gae(
    rewards: &[f32],
    values: &[f32],
    dones: &[bool],
    gamma: f32,
    lam: f32,
) -> (Vec<f32>, Vec<f32>) {
    let n = rewards.len();
    assert_eq!(n, values.len(), "compute_gae: rewards/values length mismatch");
    assert_eq!(n, dones.len(), "compute_gae: rewards/dones length mismatch");

    let mut advantages = vec![0.0f32; n];
    let mut returns = vec![0.0f32; n];
    let mut gae = 0.0f32;
    for i in (0..n).rev() {
        let next_v = if dones[i] || i + 1 >= n { 0.0 } else { values[i + 1] };
        let delta = rewards[i] + gamma * next_v - values[i];
        gae = delta + gamma * lam * if dones[i] { 0.0 } else { gae };
        advantages[i] = gae;
        returns[i] = gae + values[i];
    }
    (advantages, returns)
}

/// Normalize `advs` in-place to zero mean and unit standard deviation, then
/// symmetrically clamp to `[-clip, clip]` when `clip > 0.0`.
pub fn normalize_advantages(advs: &mut [f32], clip: f32) {
    if advs.is_empty() {
        return;
    }
    let n = advs.len() as f32;
    let mean = advs.iter().sum::<f32>() / n;
    let var = advs.iter().map(|&a| (a - mean) * (a - mean)).sum::<f32>() / n;
    let inv_std = 1.0 / (var + 1e-8).sqrt();
    for a in advs.iter_mut() {
        let norm = (*a - mean) * inv_std;
        *a = if clip > 0.0 { norm.clamp(-clip, clip) } else { norm };
    }
}

/// Temperature-scaled masked categorical sampling using caller-supplied
/// uniform draw `u01 ∈ [0, 1)`.
///
/// Returns `(selected_index, log_prob)`. If all logits are masked out, returns
/// `(0, 0.0)`.
pub fn sample_masked_categorical(
    logits: &[f32],
    mask: Option<&[bool]>,
    temp: f32,
    u01: f32,
) -> (usize, f32) {
    let n = logits.len();
    if n == 0 {
        return (0, 0.0);
    }
    if let Some(m) = mask {
        debug_assert_eq!(m.len(), n, "sample_masked_categorical: mask len mismatch");
    }
    let inv_t = 1.0 / temp.max(1e-3);

    // Inline fast path avoids heap allocation for typical action heads (≤ 32).
    if n <= 32 {
        let mut scaled = [f32::NEG_INFINITY; 32];
        let mut max_v = f32::NEG_INFINITY;
        for i in 0..n {
            if mask.is_none_or(|m| m[i]) {
                let v = logits[i] * inv_t;
                scaled[i] = v;
                if v > max_v {
                    max_v = v;
                }
            }
        }
        let mut probs = [0.0f32; 32];
        let mut sum = 0.0f32;
        for i in 0..n {
            if scaled[i].is_finite() {
                let e = (scaled[i] - max_v).exp();
                probs[i] = e;
                sum += e;
            }
        }
        if sum <= 0.0 {
            return (0, 0.0);
        }
        let inv_s = 1.0 / sum;
        for i in 0..n {
            probs[i] *= inv_s;
        }
        let mut r = u01.clamp(0.0, 1.0);
        let mut pick = 0usize;
        for i in 0..n {
            if probs[i] > 0.0 {
                pick = i;
                r -= probs[i];
                if r <= 0.0 {
                    break;
                }
            }
        }
        return (pick, probs[pick].max(1e-8).ln());
    }

    let mut scaled = vec![f32::NEG_INFINITY; n];
    let mut max_v = f32::NEG_INFINITY;
    for i in 0..n {
        if mask.is_none_or(|m| m[i]) {
            let v = logits[i] * inv_t;
            scaled[i] = v;
            if v > max_v {
                max_v = v;
            }
        }
    }
    let mut probs = vec![0.0f32; n];
    let mut sum = 0.0f32;
    for i in 0..n {
        if scaled[i].is_finite() {
            let e = (scaled[i] - max_v).exp();
            probs[i] = e;
            sum += e;
        }
    }
    if sum <= 0.0 {
        return (0, 0.0);
    }
    let inv_s = 1.0 / sum;
    for p in &mut probs {
        *p *= inv_s;
    }
    let mut r = u01.clamp(0.0, 1.0);
    let mut pick = 0usize;
    for (i, &p) in probs.iter().enumerate() {
        if p > 0.0 {
            pick = i;
            r -= p;
            if r <= 0.0 {
                break;
            }
        }
    }
    (pick, probs[pick].max(1e-8).ln())
}

/// PPO clipped surrogate gradient multiplier and approximate KL estimator.
///
/// Returns `(surrogate_coeff, approx_kl)` where:
/// - `diff = (new_logp - old_logp).clamp(-10.0, 10.0)`
/// - `ratio = exp(diff)`
/// - `approx_kl = (ratio - 1.0) - diff` (non-negative K3 estimator)
/// - `surrogate_coeff = 0.0` when clipped, else `-ratio * advantage`.
#[inline]
pub fn ppo_clip_coeff(new_logp: f32, old_logp: f32, advantage: f32, clip_eps: f32) -> (f32, f32) {
    let diff = (new_logp - old_logp).clamp(-10.0, 10.0);
    let ratio = diff.exp();
    let approx_kl = (ratio - 1.0) - diff;
    let clipped = (advantage > 0.0 && ratio > 1.0 + clip_eps)
        || (advantage < 0.0 && ratio < 1.0 - clip_eps);
    let coeff = if clipped { 0.0 } else { -ratio * advantage };
    (coeff, approx_kl)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compute_gae_matches_hand_calc() {
        let rewards = [1.0, 0.0, 2.0];
        let values = [0.5, 0.4, 0.1];
        let dones = [false, false, true];
        let (gamma, lam) = (0.99, 0.95);
        let (adv, ret) = compute_gae(&rewards, &values, &dones, gamma, lam);

        let d2 = 2.0 + 0.0 - 0.1;
        let a2 = d2;
        let d1 = 0.0 + gamma * 0.1 - 0.4;
        let a1 = d1 + gamma * lam * a2;
        let d0 = 1.0 + gamma * 0.4 - 0.5;
        let a0 = d0 + gamma * lam * a1;
        for (got, exp) in adv.iter().zip([a0, a1, a2]) {
            assert!((got - exp).abs() < 1e-5, "adv mismatch: {got} vs {exp}");
        }
        for i in 0..3 {
            assert!((ret[i] - (adv[i] + values[i])).abs() < 1e-5);
        }
    }

    #[test]
    fn normalize_advantages_zero_mean_unit_std_and_clip() {
        let mut adv = vec![1.0, 2.0, 3.0, 4.0, 100.0];
        normalize_advantages(&mut adv, 1.5);
        assert!(adv.iter().all(|&a| a >= -1.5 && a <= 1.5));

        let mut adv2 = vec![2.0, 4.0, 6.0, 8.0];
        normalize_advantages(&mut adv2, 0.0);
        let mean: f32 = adv2.iter().sum::<f32>() / adv2.len() as f32;
        let var: f32 = adv2.iter().map(|&a| (a - mean) * (a - mean)).sum::<f32>() / adv2.len() as f32;
        assert!(mean.abs() < 1e-5);
        assert!((var - 1.0).abs() < 1e-4);
    }

    #[test]
    fn sample_masked_categorical_respects_mask_and_large_n() {
        let logits = [10.0, 1.0, 2.0, 0.0];
        let mask = [false, false, true, false];
        let (idx, lp) = sample_masked_categorical(&logits, Some(&mask), 1.0, 0.5);
        assert_eq!(idx, 2);
        assert!(lp.abs() < 1e-5);

        // Large n > 32 fallback path.
        let big_logits: Vec<f32> = (0..40).map(|i| if i == 37 { 20.0 } else { 0.0 }).collect();
        let (bidx, blp) = sample_masked_categorical(&big_logits, None, 1.0, 0.5);
        assert_eq!(bidx, 37);
        assert!(blp.abs() < 1e-4);
    }

    #[test]
    fn ppo_clip_coeff_clips_and_computes_kl() {
        let (c_ok, kl_zero) = ppo_clip_coeff(-1.0, -1.0, 2.0, 0.2);
        assert!((c_ok - -2.0).abs() < 1e-6);
        assert!(kl_zero.abs() < 1e-6);

        // Positive advantage with ratio > 1 + clip_eps -> clipped to 0.
        let (c_hi, kl_hi) = ppo_clip_coeff(0.5, 0.0, 1.5, 0.2);
        assert_eq!(c_hi, 0.0);
        assert!(kl_hi > 0.0);

        // Negative advantage with ratio > 1 + clip_eps -> NOT clipped.
        let (c_neg, _) = ppo_clip_coeff(0.5, 0.0, -1.5, 0.2);
        assert!(c_neg > 0.0);
    }
}
