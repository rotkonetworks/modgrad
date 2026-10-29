//! TransformerOps trait — transformer-specific compute operations.
//!
//! Separate from ComputeBackend to avoid polluting the base trait with
//! architecture-specific methods. Explicitly implemented per-backend
//! so GPU backends can override individual methods.

/// Transformer-specific compute operations.
///
/// Explicitly implemented for CpuBackend and HsaBackend.
/// GPU backends override methods with dispatch to compute shaders.
pub trait TransformerOps: Send + Sync {
    /// RMS normalization: dst[i] = src[i] / sqrt(mean(src²) + eps)
    fn rms_norm(&self, src: &[f32], dst: &mut [f32], eps: f32);

    /// Bias-free matrix-vector multiply: y = W * x
    /// W is [out_dim × in_dim] row-major.
    fn matvec_nobias(&self, weight: &[f32], x: &[f32],
                     y: &mut [f32], out_dim: usize, in_dim: usize);

    /// Softmax in-place over a slice.
    fn softmax_inplace(&self, x: &mut [f32]);

    /// ReLU² activation: y = max(0, x)²
    fn relu_squared_inplace(&self, x: &mut [f32]);

    /// SiLU (swish) in-place: x[i] = x[i] * sigmoid(x[i])
    fn silu_inplace(&self, x: &mut [f32]);

    /// SiLU-gated multiply: out[i] = silu(gate[i]) * up[i]
    /// Used by SwiGLU FFN. `gate` and `up` are same length.
    fn silu_gated(&self, gate: &[f32], up: &[f32], out: &mut [f32]);

    /// Scaled RMS norm: dst[i] = scale[i] * src[i] / sqrt(mean(src²) + eps)
    fn scaled_rms_norm(&self, src: &[f32], scale: &[f32], dst: &mut [f32], eps: f32);

    /// Polar Express: approximate matrix sign function via Newton-Schulz iteration.
    ///
    /// Input: arbitrary matrix X (flattened row-major, [rows × cols]).
    /// Output: orthogonal approximation in-place.
    ///
    /// Normalises X by its Frobenius norm itself, then applies
    /// `cpu::POLAR_MAPS`. Singular vectors are kept; singular values
    /// ≥ 0.01·‖X‖_F come out ≈ 1, smaller ones are shrunk less.
    fn polar_express(&self, x: &mut [f32], rows: usize, cols: usize);
}

// ─── CPU default implementations as free functions ──────────

pub(crate) mod cpu {
    use modgrad_compute::backend::dot;

    pub fn rms_norm(src: &[f32], dst: &mut [f32], eps: f32) {
        let n = src.len() as f32;
        let ss: f32 = src.iter().map(|x| x * x).sum();
        let inv_rms = 1.0 / (ss / n + eps).sqrt();
        for (d, s) in dst.iter_mut().zip(src.iter()) {
            *d = s * inv_rms;
        }
    }

    pub fn matvec_nobias(weight: &[f32], x: &[f32],
                         y: &mut [f32], out_dim: usize, in_dim: usize) {
        debug_assert_eq!(weight.len(), out_dim * in_dim);
        debug_assert!(x.len() >= in_dim);
        debug_assert!(y.len() >= out_dim);
        for r in 0..out_dim {
            let row = &weight[r * in_dim..(r + 1) * in_dim];
            y[r] = dot(row, &x[..in_dim]);
        }
    }

    pub fn softmax_inplace(x: &mut [f32]) {
        let max = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        for v in x.iter_mut() {
            *v = (*v - max).exp();
            sum += *v;
        }
        let inv_sum = 1.0 / sum;
        for v in x.iter_mut() {
            *v *= inv_sum;
        }
    }

    pub fn relu_squared_inplace(x: &mut [f32]) {
        for v in x.iter_mut() {
            *v = if *v > 0.0 { *v * *v } else { 0.0 };
        }
    }

    pub fn silu_inplace(x: &mut [f32]) {
        for v in x.iter_mut() {
            *v *= 1.0 / (1.0 + (-*v).exp());
        }
    }

    pub fn silu_gated(gate: &[f32], up: &[f32], out: &mut [f32]) {
        for i in 0..out.len() {
            let s = gate[i] / (1.0 + (-gate[i]).exp()); // silu(gate)
            out[i] = s * up[i];
        }
    }

    pub fn scaled_rms_norm(src: &[f32], scale: &[f32], dst: &mut [f32], eps: f32) {
        let n = src.len() as f32;
        let ss: f32 = src.iter().map(|x| x * x).sum();
        let inv_rms = 1.0 / (ss / n + eps).sqrt();
        for i in 0..src.len() {
            dst[i] = scale[i] * src[i] * inv_rms;
        }
    }

    /// Quintic maps `x ← a·x + b·x³ + c·x⁵` applied to the singular
    /// values, from modded-nanogpt's ANVIL cascade (record #360). Starting
    /// from any σ ∈ [0.01, 1] they land within 1e-3 of 1 (see the
    /// `maps_drive_singular_values_to_one` test); σ > 1 diverges, hence the
    /// Frobenius normalisation below.
    pub const POLAR_MAPS: [(f32, f32, f32); 6] = [
        (3.923798, -6.095027, 3.905235),
        (3.278127, -3.328923, 0.989127),
        (3.505298, -5.137359, 1.968326),
        (2.815059, -3.685181, 1.417196),
        (2.245504, -2.443827, 0.963092),
        (2.256537, -2.166840, 0.929501),
    ];

    /// Divisor margin on ‖X‖_F: keeps σ_max strictly below 1 under
    /// rounding (ANVIL uses the same 1.05).
    pub const FROBENIUS_MARGIN: f32 = 1.05;

    pub fn polar_express(x: &mut [f32], rows: usize, cols: usize) {
        debug_assert_eq!(x.len(), rows * cols);

        // σ_max ≤ ‖X‖_F, so dividing by the Frobenius norm puts every
        // singular value in the maps' convergent range.
        let frob = x.iter().map(|v| v * v).sum::<f32>().sqrt();
        if !(frob > 1e-12) || !frob.is_finite() { return; }
        let inv = 1.0 / (frob * FROBENIUS_MARGIN + 1e-6);
        for v in x.iter_mut() { *v *= inv; }

        // Gram on the short side: tall X uses A = XᵀX [cols×cols] and
        // X ← aX + XB; wide X uses A = XXᵀ [rows×rows] and X ← aX + BX.
        let tall = rows > cols;
        let n = if tall { cols } else { rows };
        let mut a_mat = vec![0.0f32; n * n];
        let mut b_mat = vec![0.0f32; n * n];
        let mut out = vec![0.0f32; rows * cols];

        for &(a, b, c) in &POLAR_MAPS {
            for i in 0..n {
                for j in i..n {
                    let s = if tall {
                        (0..rows).map(|k| x[k * cols + i] * x[k * cols + j]).sum::<f32>()
                    } else {
                        dot(&x[i * cols..(i + 1) * cols], &x[j * cols..(j + 1) * cols])
                    };
                    a_mat[i * n + j] = s;
                    a_mat[j * n + i] = s;
                }
            }
            // B = b·A + c·A² (A symmetric, so A² row i · col j = A_i · A_j).
            for i in 0..n {
                for j in i..n {
                    let s = dot(&a_mat[i * n..(i + 1) * n], &a_mat[j * n..(j + 1) * n]);
                    let v = b * a_mat[i * n + j] + c * s;
                    b_mat[i * n + j] = v;
                    b_mat[j * n + i] = v;
                }
            }
            if tall {
                // out[r] = Σ_k x[r,k] B[k,·]
                for r in 0..rows {
                    let o = &mut out[r * cols..(r + 1) * cols];
                    o.fill(0.0);
                    for k in 0..cols {
                        let xv = x[r * cols + k];
                        for (oj, bj) in o.iter_mut().zip(&b_mat[k * n..(k + 1) * n]) {
                            *oj += xv * bj;
                        }
                    }
                }
            } else {
                // out[i] = Σ_k B[i,k] x[k,·]
                for i in 0..rows {
                    let o = &mut out[i * cols..(i + 1) * cols];
                    o.fill(0.0);
                    for k in 0..rows {
                        let bv = b_mat[i * n + k];
                        for (oj, xj) in o.iter_mut().zip(&x[k * cols..(k + 1) * cols]) {
                            *oj += bv * xj;
                        }
                    }
                }
            }
            for (xi, oi) in x.iter_mut().zip(&out) { *xi = a * *xi + oi; }
        }
    }
}

// ─── CpuBackend implementation ──────────────────────────────

use modgrad_compute::backend::CpuBackend;

impl TransformerOps for CpuBackend {
    fn rms_norm(&self, src: &[f32], dst: &mut [f32], eps: f32) {
        cpu::rms_norm(src, dst, eps);
    }

    fn matvec_nobias(&self, weight: &[f32], x: &[f32],
                     y: &mut [f32], out_dim: usize, in_dim: usize) {
        cpu::matvec_nobias(weight, x, y, out_dim, in_dim);
    }

    fn softmax_inplace(&self, x: &mut [f32]) {
        cpu::softmax_inplace(x);
    }

    fn relu_squared_inplace(&self, x: &mut [f32]) {
        cpu::relu_squared_inplace(x);
    }

    fn silu_inplace(&self, x: &mut [f32]) {
        cpu::silu_inplace(x);
    }

    fn silu_gated(&self, gate: &[f32], up: &[f32], out: &mut [f32]) {
        cpu::silu_gated(gate, up, out);
    }

    fn scaled_rms_norm(&self, src: &[f32], scale: &[f32], dst: &mut [f32], eps: f32) {
        cpu::scaled_rms_norm(src, scale, dst, eps);
    }

    fn polar_express(&self, x: &mut [f32], rows: usize, cols: usize) {
        cpu::polar_express(x, rows, cols);
    }
}
