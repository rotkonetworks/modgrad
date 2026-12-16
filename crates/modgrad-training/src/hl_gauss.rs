//! HL-Gauss Distributional Value / Scalar Regression (`Stop Regressing`,
//! Farebrother et al., ICML 2024).
//!
//! Replaces brittle scalar MSE regression (`0.5 * (v - y)^2`) with a
//! `num_bins`-class categorical distribution trained via cross-entropy against
//! Gaussian-smoothed histogram targets. Consistently improves RL critic
//! sample efficiency, stability under non-stationary returns, and feature
//! scaling in deeper architectures — with zero extra dependencies (`wasm32`-safe).

use serde::{Deserialize, Serialize};

/// Pure-Rust Abramowitz & Stegun 7.1.26 approximation to `erf(x)` (max error < 1.5e-7).
fn erf_approx(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t
        + 0.254829592)
        * t;
    sign * (1.0 - poly * (-ax * ax).exp())
}

/// Histogram Loss with Gaussian smoothing over `[v_min, v_max]`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HlGauss {
    pub v_min: f32,
    pub v_max: f32,
    pub num_bins: usize,
    /// Standard deviation `σ = sigma_ratio * bin_width` (paper recommends `0.75`).
    pub sigma: f32,
    bin_width: f32,
    /// Precomputed bin centers (`len == num_bins`).
    centers: Vec<f32>,
    /// Precomputed bin edges (`len == num_bins + 1`).
    edges: Vec<f32>,
}

impl HlGauss {
    /// Construct an HL-Gauss transform over `[v_min, v_max]` with `num_bins >= 2`
    /// and smoothing ratio `sigma_ratio` (recommended `0.75`).
    pub fn new(v_min: f32, v_max: f32, num_bins: usize, sigma_ratio: f32) -> Self {
        let n = num_bins.max(2);
        let lo = v_min.min(v_max - 1e-4);
        let hi = v_max.max(lo + 1e-4);
        let bin_width = (hi - lo) / n as f32;
        let sigma = (sigma_ratio.max(0.1) * bin_width).max(1e-5);
        let edges: Vec<f32> = (0..=n).map(|i| lo + i as f32 * bin_width).collect();
        let centers: Vec<f32> = (0..n).map(|i| lo + (i as f32 + 0.5) * bin_width).collect();
        Self { v_min: lo, v_max: hi, num_bins: n, sigma, bin_width, centers, edges }
    }

    pub fn centers(&self) -> &[f32] {
        &self.centers
    }

    pub fn bin_width(&self) -> f32 {
        self.bin_width
    }

    /// Encode scalar target `value` (clamped to `[v_min, v_max]`) into a
    /// normalised `num_bins`-length categorical probability distribution.
    pub fn target_probs(&self, value: f32) -> Vec<f32> {
        let mu = value.clamp(self.v_min, self.v_max);
        let inv_sqrt2_sig = 1.0 / (std::f32::consts::SQRT_2 * self.sigma);
        let mut cdf = Vec::with_capacity(self.num_bins + 1);
        for &edge in &self.edges {
            cdf.push(0.5 * (1.0 + erf_approx((edge - mu) * inv_sqrt2_sig)));
        }
        let mut probs = Vec::with_capacity(self.num_bins);
        let mut sum = 0.0f32;
        for i in 0..self.num_bins {
            let p = (cdf[i + 1] - cdf[i]).max(0.0);
            probs.push(p);
            sum += p;
        }
        if sum > 1e-12 {
            let inv = 1.0 / sum;
            for p in &mut probs {
                *p *= inv;
            }
        } else {
            let idx = (((mu - self.v_min) / self.bin_width) as usize).min(self.num_bins - 1);
            probs[idx] = 1.0;
        }
        probs
    }

    /// Expected scalar value `E[V] = Σ_i p_i · center_i` from bin probabilities.
    pub fn expected_value(&self, probs: &[f32]) -> f32 {
        probs.iter().zip(&self.centers).map(|(&p, &c)| p * c).sum()
    }

    /// Expected scalar value directly from raw unnormalised bin logits.
    pub fn expected_from_logits(&self, logits: &[f32]) -> f32 {
        let probs = softmax(logits);
        self.expected_value(&probs)
    }

    /// Compute HL-Gauss cross-entropy loss `-Σ q_i log softmax(logits)_i`
    /// and its exact gradient `dL/d(logits) = p - q`.
    pub fn cross_entropy_with_grad(&self, logits: &[f32], target: f32) -> (f32, Vec<f32>) {
        assert_eq!(logits.len(), self.num_bins);
        let q = self.target_probs(target);
        let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut exps = Vec::with_capacity(self.num_bins);
        let mut sum = 0.0f32;
        for &l in logits {
            let e = (l - max_l).exp();
            exps.push(e);
            sum += e;
        }
        let log_z = max_l + sum.ln();
        let inv_s = 1.0 / sum;
        let mut loss = 0.0f32;
        let mut grad = Vec::with_capacity(self.num_bins);
        for i in 0..self.num_bins {
            let p_i = exps[i] * inv_s;
            let log_p_i = logits[i] - log_z;
            loss -= q[i] * log_p_i;
            grad.push(p_i - q[i]);
        }
        (loss, grad)
    }
}

fn softmax(logits: &[f32]) -> Vec<f32> {
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut out: Vec<f32> = logits.iter().map(|&l| (l - max_l).exp()).collect();
    let sum: f32 = out.iter().sum::<f32>().max(1e-12);
    for v in &mut out {
        *v /= sum;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hl_gauss_probs_normalised_and_recover_value() {
        let hl = HlGauss::new(-10.0, 10.0, 51, 0.75);
        for &val in &[-6.5f32, -1.25, 0.0, 3.7, 7.2] {
            let q = hl.target_probs(val);
            let sum: f32 = q.iter().sum();
            assert!((sum - 1.0).abs() < 1e-5, "sum={sum}");
            let rec = hl.expected_value(&q);
            assert!((rec - val).abs() < 0.05, "val={val} recovered={rec}");
        }
    }

    #[test]
    fn hl_gauss_cross_entropy_grad_matches_fd() {
        let hl = HlGauss::new(-5.0, 5.0, 16, 0.75);
        let mut logits: Vec<f32> = (0..16).map(|i| ((i as f32) * 0.7).sin() * 1.5).collect();
        let target = 1.35;
        let (_, grad) = hl.cross_entropy_with_grad(&logits, target);
        let eps = 1e-3f32;
        for i in 0..16 {
            let orig = logits[i];
            logits[i] = orig + eps;
            let (lp, _) = hl.cross_entropy_with_grad(&logits, target);
            logits[i] = orig - eps;
            let (lm, _) = hl.cross_entropy_with_grad(&logits, target);
            logits[i] = orig;
            let fd = (lp - lm) / (2.0 * eps);
            assert!((fd - grad[i]).abs() < 1e-3, "bin {i}: fd={fd} grad={}", grad[i]);
        }
    }
}
