//! Elementwise / small-matrix primitives, matched bit-closely to the JAX/Flax
//! reference so the ported forward pass reproduces the fixture.

/// A dense (affine) layer. Weight is stored row-major `[out, in]` — i.e. already
/// transposed from Flax's `[in, out]` kernel — so `y[o] = sum_i W[o,i] x[i] + b[o]`.
#[derive(Debug, Clone)]
pub struct Dense {
    pub w: Vec<f32>, // [out * in]
    pub b: Vec<f32>, // [out]
    pub in_dim: usize,
    pub out_dim: usize,
}

impl Dense {
    pub fn forward(&self, x: &[f32], out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.in_dim);
        debug_assert_eq!(out.len(), self.out_dim);
        for o in 0..self.out_dim {
            let row = &self.w[o * self.in_dim..(o + 1) * self.in_dim];
            let mut acc = self.b[o];
            for i in 0..self.in_dim {
                acc += row[i] * x[i];
            }
            out[o] = acc;
        }
    }
    pub fn forward_vec(&self, x: &[f32]) -> Vec<f32> {
        let mut y = vec![0.0f32; self.out_dim];
        self.forward(x, &mut y);
        y
    }
}

/// `jax.nn.gelu(x, approximate=True)` — the tanh approximation (the JAX default).
#[inline]
pub fn gelu_tanh(x: f32) -> f32 {
    const C: f32 = 0.7978845608028654; // sqrt(2/pi)
    0.5 * x * (1.0 + (C * (x + 0.044715 * x * x * x)).tanh())
}

/// `jax.nn.softplus(x) = log(1 + e^x)`, numerically stable.
#[inline]
pub fn softplus(x: f32) -> f32 {
    // max(x,0) + log1p(exp(-|x|))
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

/// `math.log(expm1(x))` for `x <= 20`, else `x` — matches `admm.inverse_softplus`.
#[inline]
pub fn inverse_softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp_m1().ln() }
}

/// Proximal operator of the L1 norm: `sign(x) * max(|x| - thr, 0)`.
#[inline]
pub fn soft_threshold(x: f32, thr: f32) -> f32 {
    x.signum() * (x.abs() - thr).max(0.0)
}

/// RMSNorm with a learnable per-channel scale: `x / sqrt(mean(x^2) + eps) * scale`.
pub fn rms_norm(x: &[f32], scale: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len();
    let mut ms = 0.0f32;
    for &v in x {
        ms += v * v;
    }
    ms /= n as f32;
    let inv = 1.0 / (ms + eps).sqrt();
    (0..n).map(|i| x[i] * inv * scale[i]).collect()
}

/// LayerNorm over the last axis: `(x - mean) / sqrt(var + eps) * scale + bias`.
/// `var` is the population (biased, `/N`) variance, matching Flax.
pub fn layer_norm(x: &[f32], scale: &[f32], bias: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len();
    let mean = x.iter().sum::<f32>() / n as f32;
    let var = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n as f32;
    let inv = 1.0 / (var + eps).sqrt();
    (0..n).map(|i| (x[i] - mean) * inv * scale[i] + bias[i]).collect()
}
