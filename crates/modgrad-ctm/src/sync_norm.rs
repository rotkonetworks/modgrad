//! Synchronisation read-out normalisation — the one place the CTM's
//! `S = α / norm(β)` is defined, with its derivatives.
//!
//! Every sync accumulator in the SDK runs the same recurrence
//!
//! ```text
//!   α_t = r·α_{t-1} + z_l z_r        β_t = r·β_{t-1} + 1        r = e^{-decay}
//! ```
//!
//! and reads `S_t = α_t / norm(β_t)`. The CTM paper (arXiv 2505.05522) uses
//! `norm(β) = √β`. The numerator is a weighted *sum* while `√β` grows more
//! slowly, so when the learned decay goes to `r → 1` the magnitude of `S`
//! grows like `√t`: a model trained at K ticks sees out-of-range sync at 4K.
//! CMM (arXiv 2610.07907, App. A.3) divides by the linear sum instead, which
//! makes `S` an exponential moving average whose expected magnitude does not
//! depend on the tick count.
//!
//! Callers never spell out the formula; they call [`SyncNorm::read`] and, in
//! backward, [`SyncNorm::d_alpha`] / [`SyncNorm::d_beta`]. That is what keeps
//! the ~40 forward/backward sites (single CTM host/typed/batched, the
//! regional brain's global sync, the train.rs tape-free backward) consistent.

use serde::{Deserialize, Serialize};
use wincode_derive::{SchemaRead, SchemaWrite};

/// How the sync accumulator is normalised on read.
///
/// `Default` is [`SyncNorm::LegacySqrt`] **on purpose**: it is the value a
/// checkpoint gets when the field is missing (serde default / wincode skip),
/// i.e. the semantics every pre-existing checkpoint was trained with. New
/// configs built in code (`CtmConfig::default()`, `CtmConfig::region`, the
/// regional presets) select [`SyncNorm::Linear`] explicitly.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, SchemaRead, SchemaWrite)]
pub enum SyncNorm {
    /// `S = α / max(√β, 1e-8)` — original CTM. Magnitude ∝ √t as r → 1.
    #[default]
    LegacySqrt,
    /// `S = α / max(β, 1e-8)` — a normalised EMA (CMM App. A.3). Bounded,
    /// tick-count invariant.
    Linear,
}

impl SyncNorm {
    /// The denominator `norm(β)` (clamped away from zero).
    #[inline(always)]
    pub fn denom(self, beta: f32) -> f32 {
        match self {
            // Exactly the legacy expression (`b.sqrt().max(1e-8)`), so
            // LegacySqrt reads stay bit-identical to pre-SyncNorm code.
            SyncNorm::LegacySqrt => beta.sqrt().max(1e-8),
            SyncNorm::Linear => beta.max(1e-8),
        }
    }

    /// `S = α / norm(β)`.
    #[inline(always)]
    pub fn read(self, alpha: f32, beta: f32) -> f32 {
        alpha / self.denom(beta)
    }

    /// Vectorised [`read`](Self::read).
    pub fn read_all(self, alpha: &[f32], beta: &[f32]) -> Vec<f32> {
        alpha.iter().zip(beta).map(|(&a, &b)| self.read(a, b)).collect()
    }

    /// Recover `α` from a read-out (`α = S · norm(β)`), for backward passes
    /// that cache `S` and `β` but not `α`.
    #[inline(always)]
    pub fn alpha_from_read(self, sync: f32, beta: f32) -> f32 {
        sync * self.denom(beta)
    }

    /// `∂S/∂α = 1 / norm(β)`.
    #[inline(always)]
    pub fn d_alpha(self, beta: f32) -> f32 {
        1.0 / self.denom(beta)
    }

    /// `∂S/∂β` at `(α, β)`: `−½ α β^{-3/2}` (LegacySqrt) or `−α β^{-2}`
    /// (Linear). Flows into the learned decay through `β_t = r β_{t-1} + 1`.
    #[inline(always)]
    pub fn d_beta(self, alpha: f32, beta: f32) -> f32 {
        let n = self.denom(beta);
        match self {
            SyncNorm::LegacySqrt => -0.5 * alpha / (n * n * n),
            SyncNorm::Linear => -alpha / (n * n),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_is_legacy_so_missing_fields_keep_old_semantics() {
        assert_eq!(SyncNorm::default(), SyncNorm::LegacySqrt);
    }

    #[test]
    fn legacy_read_matches_the_pre_syncnorm_expression_bitwise() {
        for &(a, b) in &[(0.3f32, 1.7f32), (-2.0, 9.0), (1e-3, 1e-20), (5.0, 1.0)] {
            assert_eq!(SyncNorm::LegacySqrt.read(a, b).to_bits(), (a / b.sqrt().max(1e-8)).to_bits());
        }
    }

    #[test]
    fn derivatives_match_finite_differences() {
        for norm in [SyncNorm::LegacySqrt, SyncNorm::Linear] {
            let (a, b) = (0.7f64 as f32, 2.3f32);
            let eps = 1e-3f32;
            let fd_a = (norm.read(a + eps, b) - norm.read(a - eps, b)) / (2.0 * eps);
            let fd_b = (norm.read(a, b + eps) - norm.read(a, b - eps)) / (2.0 * eps);
            assert!((fd_a - norm.d_alpha(b)).abs() < 1e-3, "{norm:?} dα");
            assert!((fd_b - norm.d_beta(a, b)).abs() < 1e-3, "{norm:?} dβ");
        }
    }

    /// The property CMM App. A.3 is about. Same weights, same constant input,
    /// decay at the slow end of its range (`r = 1`, i.e. decay param 0 — the
    /// only regime where the two differ asymptotically; at the init decay
    /// `r = e^{-1}` both converge because `β → 1/(1-r)`). Under LegacySqrt
    /// the read-out grows like √t; under Linear it is constant.
    #[test]
    fn linear_is_tick_invariant_legacy_grows_sqrt_t() {
        let pw = 0.6f32; // constant pairwise product z_l z_r
        let r = 1.0f32;  // exp(-0): slowest decay the clamp allows
        let read_at = |norm: SyncNorm, ticks: usize| {
            let (mut a, mut b) = (pw, 1.0f32); // sync_init
            for _ in 1..ticks {
                a = r * a + pw;
                b = r * b + 1.0;
            }
            norm.read(a, b)
        };
        for t in [8usize, 32, 128, 512] {
            let lin = read_at(SyncNorm::Linear, t);
            let leg = read_at(SyncNorm::LegacySqrt, t);
            assert!((lin - pw).abs() < 1e-5, "Linear must equal the EMA value at t={t}: {lin}");
            let ratio = leg / (pw * (t as f32).sqrt());
            assert!((ratio - 1.0).abs() < 1e-4, "LegacySqrt must grow as √t at t={t}: {leg}");
        }
    }
}
