//! `BoundaryHead` — the geometric read-out of the visual retina.
//!
//! Regresses a shape's *ordered boundary control points* from `VisualCortex`
//! V4 features: pooled V4 observation → MLP → `2·n_ctrl` normalized (x,y)
//! anchors. The "see the shape as vectors" head, sitting where the brain puts
//! curvature-boundary coding — V4 (Pasupathy & Connor 1999–2002).
//!
//! Philosophy (per "your neural net as a function"): a first-class modgrad
//! citizen, not a bolted-on CPU MLP.
//!   - every matmul dispatches through `modgrad_device::backend::ops`, so the
//!     head runs on whatever backend the registry picks (GPU / CPU / wasm) —
//!     hardware is an env var, never named here.
//!   - it implements [`Vjp`]: forward and backward are paired at the type
//!     level, with `HeadCache` as the contract between them. You cannot ship a
//!     forward without the backward that undoes it.
//!   - weights are serde-serializable, so a trained head ships to the wasm
//!     client as JSON (à la `load_learned_vin`).
//!   - the optimizer lives in the training loop; the head is a pure function.

use modgrad_traits::Vjp;
use serde::{Deserialize, Serialize};

/// Two-layer MLP head over pooled V4 features → ordered boundary anchors.
/// Weights stored flat (row-major, `[out × in]`) for trivial serde / wasm JSON.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BoundaryHead {
    /// Input feature width (V4 channels, e.g. 128).
    pub in_dim: usize,
    /// Hidden width (e.g. 256).
    pub hidden: usize,
    /// Number of ordered boundary control points; output is `2 * n_ctrl`.
    pub n_ctrl: usize,
    pub w1: Vec<f32>, // [hidden × in_dim]
    pub b1: Vec<f32>, // [hidden]
    pub w2: Vec<f32>, // [2*n_ctrl × hidden]
    pub b2: Vec<f32>, // [2*n_ctrl]
}

/// Everything forward stashes for backward (the `Vjp` contract).
pub struct HeadCache {
    pub n: usize,
    pooled: Vec<f32>, // [n × in_dim]
    h_pre: Vec<f32>,  // [n × hidden] pre-SiLU
    h_act: Vec<f32>,  // [n × hidden] post-SiLU
}

/// Per-parameter gradients (same flat layout as the weights) + gradient into
/// the V4 features (`d_pooled`), kept so the backbone can be fine-tuned.
pub struct HeadGrads {
    pub dw1: Vec<f32>,
    pub db1: Vec<f32>,
    pub dw2: Vec<f32>,
    pub db2: Vec<f32>,
    pub d_pooled: Vec<f32>, // [n × in_dim]
}

// ─── seam-dispatched linear algebra ───────────────────────────
// All matmuls go through the backend registry; nothing here names a device.

/// `y[m×n] = x[m×k] · wᵀ (w is [n×k]) + bias(per-col)`.
fn linear_forward_seam(x: &[f32], w: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; m * n];
    modgrad_device::backend::ops::matmul_nt(x, w, &mut y, None, m, k, n)
        .expect("BoundaryHead: matmul_nt dispatch");
    for r in 0..m {
        for c in 0..n {
            y[r * n + c] += b[c];
        }
    }
    y
}

/// Backward of the above. Given `dy[m×n]`, returns
/// `(dx[m×k], dw[n×k], db[n])`.
fn linear_backward_seam(x: &[f32], w: &[f32], dy: &[f32], m: usize, k: usize, n: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut dx = vec![0.0f32; m * k]; // dx = dy · w  → matmul_nn
    modgrad_device::backend::ops::matmul_nn(dy, w, &mut dx, None, m, n, k)
        .expect("BoundaryHead: matmul_nn dispatch");
    let mut dw = vec![0.0f32; n * k]; // dw = dyᵀ · x → matmul_tn
    modgrad_device::backend::ops::matmul_tn(dy, x, &mut dw, None, n, m, k)
        .expect("BoundaryHead: matmul_tn dispatch");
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

/// Tiny LCG → approx-normal (Box–Muller) for reproducible He init.
fn rng_normal(state: &mut u64, scale: f32) -> f32 {
    let mut u = || {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*state >> 33) as f32 / (1u64 << 31) as f32).clamp(1e-7, 1.0 - 1e-7)
    };
    let (u1, u2) = (u(), u());
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos() * scale
}

impl BoundaryHead {
    pub fn new(in_dim: usize, hidden: usize, n_ctrl: usize) -> Self {
        let out = 2 * n_ctrl;
        let mut s = 0xB0_1D_5EEDu64;
        let w1_scale = (2.0 / in_dim as f32).sqrt();
        let w2_scale = (2.0 / hidden as f32).sqrt();
        Self {
            in_dim,
            hidden,
            n_ctrl,
            w1: (0..hidden * in_dim).map(|_| rng_normal(&mut s, w1_scale)).collect(),
            b1: vec![0.0; hidden],
            w2: (0..out * hidden).map(|_| rng_normal(&mut s, w2_scale)).collect(),
            b2: vec![0.0; out],
        }
    }

    /// Output dimension (`2 * n_ctrl`).
    pub fn out_dim(&self) -> usize {
        2 * self.n_ctrl
    }

    /// Average-pool V4 spatial tokens `[n_tokens × channels]` (the layout
    /// `VisualCortex::spatial_tokens` returns) → a single `[channels]` vector.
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

    /// Forward on a batch of pooled features `[n × in_dim]` (flat slice).
    /// Returns (predictions `[n × 2*n_ctrl]`, cache for backward).
    pub fn forward(&self, pooled: &[f32], n: usize) -> (Vec<f32>, HeadCache) {
        let h_pre = linear_forward_seam(pooled, &self.w1, &self.b1, n, self.in_dim, self.hidden);
        // SiLU: y = x·σ(x)
        let h_act: Vec<f32> = h_pre.iter().map(|&x| x * sigmoid(x)).collect();
        let pred = linear_forward_seam(&h_act, &self.w2, &self.b2, n, self.hidden, self.out_dim());
        (pred, HeadCache { n, pooled: pooled.to_vec(), h_pre, h_act })
    }

    /// Backward. `d_pred` is dL/dpred `[n × 2*n_ctrl]`. Returns all parameter
    /// grads plus `d_pooled` (gradient into V4).
    pub fn backward(&self, d_pred: &[f32], c: &HeadCache) -> HeadGrads {
        let (d_hact, dw2, db2) =
            linear_backward_seam(&c.h_act, &self.w2, d_pred, c.n, self.hidden, self.out_dim());
        // SiLU backward: silu'(x) = σ(x)·(1 + x·(1−σ(x)))
        let d_hpre: Vec<f32> = c
            .h_pre
            .iter()
            .zip(&d_hact)
            .map(|(&x, &g)| {
                let s = sigmoid(x);
                g * (s * (1.0 + x * (1.0 - s)))
            })
            .collect();
        let (d_pooled, dw1, db1) =
            linear_backward_seam(&c.pooled, &self.w1, &d_hpre, c.n, self.in_dim, self.hidden);
        HeadGrads { dw1, db1, dw2, db2, d_pooled }
    }
}

// ─── Vjp: forward and backward paired at the type level ────────

/// Marker type carrying the `BoundaryHead`'s [`Vjp`] impl. The head's weights
/// live in [`HeadPrimal`] (a pure function of its inputs), matching the
/// modgrad convention where weights are passed in, not hidden in `self`. The
/// lifetime is carried here so the impl's `Primal = HeadPrimal<'a>` is
/// constrained by `Self`.
pub struct BoundaryVjp<'a>(core::marker::PhantomData<&'a ()>);

/// Everything the forward consumes: the head + its input features.
pub struct HeadPrimal<'a> {
    pub head: &'a BoundaryHead,
    pub pooled: &'a [f32], // [n × in_dim]
    pub n: usize,
}

impl<'a> Vjp for BoundaryVjp<'a> {
    type Primal = HeadPrimal<'a>;
    type Output = Vec<f32>; // pred [n × 2*n_ctrl]
    type Cache = HeadCache;
    type Cotangent = Vec<f32>; // d_pred [n × 2*n_ctrl]
    type Grad = HeadGrads;

    fn forward(p: &Self::Primal) -> (Self::Output, Self::Cache) {
        p.head.forward(p.pooled, p.n)
    }

    fn backward(p: &Self::Primal, cache: &Self::Cache, cotangent: &Self::Cotangent) -> Self::Grad {
        p.head.backward(cotangent, cache)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forward_shapes_and_overfit_one() {
        // A single fixed input → target; a few manual SGD steps must drive
        // the MSE down (sanity that forward/backward are wired correctly and
        // dispatch through the backend seam).
        let mut h = BoundaryHead::new(8, 16, 3); // out = 6
        let pooled = [0.1f32, -0.2, 0.3, 0.4, -0.5, 0.6, 0.0, 0.2];
        let gt = [0.2f32, 0.8, 0.5, 0.5, 0.7, 0.3];
        let mut last = f32::INFINITY;
        for _ in 0..300 {
            let (pred, cache) = h.forward(&pooled, 1);
            let mut d = vec![0.0f32; 6];
            let mut loss = 0.0;
            for i in 0..6 {
                let e = pred[i] - gt[i];
                loss += e * e;
                d[i] = 2.0 * e / 6.0;
            }
            let g = h.backward(&d, &cache);
            let lr = 0.1;
            for (w, gr) in h.w1.iter_mut().zip(&g.dw1) { *w -= lr * gr; }
            for (w, gr) in h.b1.iter_mut().zip(&g.db1) { *w -= lr * gr; }
            for (w, gr) in h.w2.iter_mut().zip(&g.dw2) { *w -= lr * gr; }
            for (w, gr) in h.b2.iter_mut().zip(&g.db2) { *w -= lr * gr; }
            last = loss / 6.0;
        }
        assert!(last < 1e-3, "head failed to overfit one sample: mse={last}");
    }

    #[test]
    fn vjp_matches_inherent() {
        let head = BoundaryHead::new(8, 16, 3);
        let pooled = vec![0.1f32, -0.2, 0.3, 0.4, -0.5, 0.6, 0.0, 0.2];
        let primal = HeadPrimal { head: &head, pooled: &pooled, n: 1 };
        let (out_vjp, _) = <BoundaryVjp as Vjp>::forward(&primal);
        let (out_inh, _) = head.forward(&pooled, 1);
        assert_eq!(out_vjp, out_inh);
    }
}
