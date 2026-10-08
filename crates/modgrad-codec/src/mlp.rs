//! `MlpHead` — a reusable seam-correct, `Vjp`-implementing 2-layer MLP head.
//!
//! The shared geometric read-out primitive over `VisualCortex` features:
//! `in_dim → hidden → out_dim` (Linear · SiLU · Linear). Two current uses,
//! same code:
//!   - boundary anchors: `out_dim = 2 * n_ctrl`
//!   - reconstruction / SDF field: `out_dim = 1` (per-pixel occupancy/field)
//!
//! First-class modgrad citizen (per "your neural net as a function"):
//!   - every matmul dispatches through `modgrad_device::backend::ops` — runs on
//!     whatever backend the registry picks (GPU / CPU / wasm); hardware is never
//!     named here.
//!   - implements [`Vjp`]: forward and backward paired at the type level, with
//!     `MlpCache` as the contract.
//!   - serde-serializable → trained weights ship to the wasm client as JSON.
//!   - the optimizer lives in the training loop; the head is a pure function.

use modgrad_traits::Vjp;
use serde::{Deserialize, Serialize};

/// Two-layer MLP: `in_dim → hidden → out_dim`. Weights flat, row-major `[out×in]`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MlpHead {
    pub in_dim: usize,
    pub hidden: usize,
    pub out_dim: usize,
    pub w1: Vec<f32>, // [hidden × in_dim]
    pub b1: Vec<f32>, // [hidden]
    pub w2: Vec<f32>, // [out_dim × hidden]
    pub b2: Vec<f32>, // [out_dim]
}

/// Forward state the backward pass needs (the `Vjp` contract).
pub struct MlpCache {
    pub n: usize,
    input: Vec<f32>, // [n × in_dim]
    h_pre: Vec<f32>, // [n × hidden] pre-SiLU
    h_act: Vec<f32>, // [n × hidden] post-SiLU
}

/// Parameter grads (flat, weight layout) + gradient into the inputs (`d_input`,
/// e.g. into V4 features) so the backbone can be fine-tuned.
pub struct MlpGrads {
    pub dw1: Vec<f32>,
    pub db1: Vec<f32>,
    pub dw2: Vec<f32>,
    pub db2: Vec<f32>,
    pub d_input: Vec<f32>, // [n × in_dim]
}

// ─── seam-dispatched linear algebra (nothing names a device) ───

/// `y[m×n] = x[m×k] · wᵀ (w is [n×k]) + bias(per-col)`.
fn linear_forward_seam(x: &[f32], w: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; m * n];
    modgrad_device::backend::ops::matmul_nt(x, w, &mut y, None, m, k, n)
        .expect("MlpHead: matmul_nt dispatch");
    for r in 0..m {
        for c in 0..n {
            y[r * n + c] += b[c];
        }
    }
    y
}

/// Backward of the above. Given `dy[m×n]`, returns `(dx[m×k], dw[n×k], db[n])`.
fn linear_backward_seam(x: &[f32], w: &[f32], dy: &[f32], m: usize, k: usize, n: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut dx = vec![0.0f32; m * k];
    modgrad_device::backend::ops::matmul_nn(dy, w, &mut dx, None, m, n, k)
        .expect("MlpHead: matmul_nn dispatch");
    let mut dw = vec![0.0f32; n * k];
    modgrad_device::backend::ops::matmul_tn(dy, x, &mut dw, None, n, m, k)
        .expect("MlpHead: matmul_tn dispatch");
    let mut db = vec![0.0f32; n];
    for r in 0..m {
        for c in 0..n {
            db[c] += dy[r * n + c];
        }
    }
    (dx, dw, db)
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn rng_normal(state: &mut u64, scale: f32) -> f32 {
    let mut u = || {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*state >> 33) as f32 / (1u64 << 31) as f32).clamp(1e-7, 1.0 - 1e-7)
    };
    let (u1, u2) = (u(), u());
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos() * scale
}

impl MlpHead {
    pub fn new(in_dim: usize, hidden: usize, out_dim: usize) -> Self {
        let mut s = 0xB0_1D_5EEDu64 ^ ((out_dim as u64) << 17);
        let w1_scale = (2.0 / in_dim as f32).sqrt();
        let w2_scale = (2.0 / hidden as f32).sqrt();
        Self {
            in_dim,
            hidden,
            out_dim,
            w1: (0..hidden * in_dim).map(|_| rng_normal(&mut s, w1_scale)).collect(),
            b1: vec![0.0; hidden],
            w2: (0..out_dim * hidden).map(|_| rng_normal(&mut s, w2_scale)).collect(),
            b2: vec![0.0; out_dim],
        }
    }

    /// Average-pool V4 spatial tokens `[n_tokens × channels]` → `[channels]`.
    pub fn pool_tokens(tokens: &[f32], n_tokens: usize, channels: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; channels];
        for t in 0..n_tokens {
            for c in 0..channels {
                out[c] += tokens[t * channels + c];
            }
        }
        let inv = 1.0 / n_tokens.max(1) as f32;
        for c in out.iter_mut() {
            *c *= inv;
        }
        out
    }

    /// Forward on `[n × in_dim]` → `[n × out_dim]` + cache.
    pub fn forward(&self, input: &[f32], n: usize) -> (Vec<f32>, MlpCache) {
        let h_pre = linear_forward_seam(input, &self.w1, &self.b1, n, self.in_dim, self.hidden);
        let h_act: Vec<f32> = h_pre.iter().map(|&x| x * sigmoid(x)).collect();
        let out = linear_forward_seam(&h_act, &self.w2, &self.b2, n, self.hidden, self.out_dim);
        (out, MlpCache { n, input: input.to_vec(), h_pre, h_act })
    }

    /// Backward. `d_out` is dL/dout `[n × out_dim]`.
    pub fn backward(&self, d_out: &[f32], c: &MlpCache) -> MlpGrads {
        let (d_hact, dw2, db2) =
            linear_backward_seam(&c.h_act, &self.w2, d_out, c.n, self.hidden, self.out_dim);
        let d_hpre: Vec<f32> = c
            .h_pre
            .iter()
            .zip(&d_hact)
            .map(|(&x, &g)| {
                let s = sigmoid(x);
                g * (s * (1.0 + x * (1.0 - s)))
            })
            .collect();
        let (d_input, dw1, db1) =
            linear_backward_seam(&c.input, &self.w1, &d_hpre, c.n, self.in_dim, self.hidden);
        MlpGrads { dw1, db1, dw2, db2, d_input }
    }
}

// ─── Vjp: forward and backward paired at the type level ────────

pub struct MlpVjp<'a>(core::marker::PhantomData<&'a ()>);

pub struct MlpPrimal<'a> {
    pub head: &'a MlpHead,
    pub input: &'a [f32], // [n × in_dim]
    pub n: usize,
}

impl<'a> Vjp for MlpVjp<'a> {
    type Primal = MlpPrimal<'a>;
    type Output = Vec<f32>;
    type Cache = MlpCache;
    type Cotangent = Vec<f32>;
    type Grad = MlpGrads;

    fn forward(p: &Self::Primal) -> (Self::Output, Self::Cache) {
        p.head.forward(p.input, p.n)
    }
    fn backward(p: &Self::Primal, cache: &Self::Cache, cotangent: &Self::Cotangent) -> Self::Grad {
        p.head.backward(cotangent, cache)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overfit_one_out2() {
        let mut h = MlpHead::new(8, 16, 6);
        let x = [0.1f32, -0.2, 0.3, 0.4, -0.5, 0.6, 0.0, 0.2];
        let gt = [0.2f32, 0.8, 0.5, 0.5, 0.7, 0.3];
        let mut last = f32::INFINITY;
        for _ in 0..300 {
            let (pred, cache) = h.forward(&x, 1);
            let mut d = vec![0.0f32; 6];
            let mut loss = 0.0;
            for i in 0..6 {
                let e = pred[i] - gt[i];
                loss += e * e;
                d[i] = 2.0 * e / 6.0;
            }
            let g = h.backward(&d, &cache);
            for (w, gr) in h.w1.iter_mut().zip(&g.dw1) { *w -= 0.1 * gr; }
            for (w, gr) in h.b1.iter_mut().zip(&g.db1) { *w -= 0.1 * gr; }
            for (w, gr) in h.w2.iter_mut().zip(&g.dw2) { *w -= 0.1 * gr; }
            for (w, gr) in h.b2.iter_mut().zip(&g.db2) { *w -= 0.1 * gr; }
            last = loss / 6.0;
        }
        assert!(last < 1e-3, "mse={last}");
    }

    #[test]
    fn field_out1_and_vjp() {
        // out_dim=1 (the recon field case) + Vjp parity.
        let h = MlpHead::new(4, 8, 1);
        let x = vec![0.3f32, -0.1, 0.5, 0.2];
        let p = MlpPrimal { head: &h, input: &x, n: 1 };
        let (a, _) = <MlpVjp as Vjp>::forward(&p);
        let (b, _) = h.forward(&x, 1);
        assert_eq!(a, b);
        assert_eq!(a.len(), 1);
    }
}
