//! Optimizer arithmetic shared by every optimizer in the SDK.
//!
//! One definition of the AdamW update, at the bottom of the crate graph so
//! every crate (including the dependency-free `modgrad-training::optim` and
//! the device CPU kernel) calls the same code. GPU kernels are tested
//! against it (`modgrad-device/tests/miopen_ops.rs`).

/// The AdamW update — the one definition every CPU optimizer in the SDK
/// calls (and the reference the GPU kernels are tested against).
///
/// `g` is scaled by `grad_scale` (1.0, or a clip factor) on the fly, so no
/// scaled copy is allocated. `bc1_inv`/`bc2_inv` are `1/(1 − β^t)`.
/// Decoupled weight decay: `w -= lr·(m̂/(√v̂ + eps) + wd·w)`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn adamw_update(
    w: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32],
    lr: f32, beta1: f32, beta2: f32, eps: f32, weight_decay: f32,
    bc1_inv: f32, bc2_inv: f32, grad_scale: f32,
) {
    debug_assert!(g.len() >= w.len() && m.len() >= w.len() && v.len() >= w.len());
    for i in 0..w.len() {
        let gi = g[i] * grad_scale;
        m[i] = beta1 * m[i] + (1.0 - beta1) * gi;
        v[i] = beta2 * v[i] + (1.0 - beta2) * gi * gi;
        let m_hat = m[i] * bc1_inv;
        let v_hat = v[i] * bc2_inv;
        w[i] -= lr * (m_hat / (v_hat.sqrt() + eps) + weight_decay * w[i]);
    }
}

/// `(1/(1 − β₁^t), 1/(1 − β₂^t))` for step `t ≥ 1`.
#[inline]
pub fn adam_bias_correction(beta1: f32, beta2: f32, t: u32) -> (f32, f32) {
    (1.0 / (1.0 - beta1.powi(t as i32)), 1.0 / (1.0 - beta2.powi(t as i32)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// First step from zero moments, by hand: m = (1−β₁)g, v = (1−β₂)g²,
    /// m̂ = g, v̂ = g², so w -= lr·(sign(g)·|g|/(|g| + eps) + wd·w).
    #[test]
    fn first_step_matches_hand_calculation() {
        let (lr, b1, b2, eps, wd) = (0.1f32, 0.9f32, 0.999f32, 1e-8f32, 0.01f32);
        let (c1, c2) = adam_bias_correction(b1, b2, 1);
        let mut w = [1.0f32, -2.0];
        let g = [0.5f32, -0.25];
        let (mut m, mut v) = ([0.0f32; 2], [0.0f32; 2]);
        adamw_update(&mut w, &g, &mut m, &mut v, lr, b1, b2, eps, wd, c1, c2, 1.0);
        let want = [1.0 - lr * (0.5 / (0.5 + eps) + wd * 1.0), -2.0 - lr * (-0.25 / (0.25 + eps) + wd * -2.0)];
        for (a, b) in w.iter().zip(&want) { assert!((a - b).abs() < 1e-6, "{a} vs {b}"); }
    }

    /// `grad_scale` is the same as pre-scaling the gradient.
    #[test]
    fn grad_scale_equals_prescaled_gradient() {
        let (c1, c2) = adam_bias_correction(0.9, 0.999, 3);
        let g = [0.3f32, -1.2, 0.0, 2.5];
        let gs: Vec<f32> = g.iter().map(|x| x * 0.5).collect();
        let (mut w1, mut m1, mut v1) = ([0.1f32, 0.2, 0.3, 0.4], [0.01f32; 4], [0.02f32; 4]);
        let (mut w2, mut m2, mut v2) = (w1, m1, v1);
        adamw_update(&mut w1, &g, &mut m1, &mut v1, 1e-2, 0.9, 0.999, 1e-8, 0.0, c1, c2, 0.5);
        adamw_update(&mut w2, &gs, &mut m2, &mut v2, 1e-2, 0.9, 0.999, 1e-8, 0.0, c1, c2, 1.0);
        assert_eq!(w1, w2);
        assert_eq!(m1, m2);
        assert_eq!(v1, v2);
    }
}
