//! Forward op constructors: compute the value (reusing modgrad kernels where they
//! exist) and record a node. Only ops with no library equivalent (tanh-GELU,
//! relu, elementwise, sum) carry their own tiny loop.
//!
//! Panic policy: shape/dimension mismatches are **programming errors** and panic
//! (`assert!` / `.expect` on the kernel dispatch), not recoverable conditions —
//! a well-formed model never hits them. There is no fallible op surface by design.

use modgrad_device::backend::ops as dops;

use crate::tape::{Node, Tape, Var};
use crate::tensor::owned;

const GC: f32 = 0.7978845608028654; // sqrt(2/pi)
const GA: f32 = 0.044715;

/// tanh-approximation GELU (matches `jax.nn.gelu(approximate=True)`; no library op).
pub fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + (GC * (x + GA * x * x * x)).tanh())
}
pub fn gelu_grad(x: f32) -> f32 {
    let u = GC * (x + GA * x * x * x);
    let t = u.tanh();
    let du = GC * (1.0 + 3.0 * GA * x * x);
    0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * du
}

impl Tape {
    fn same_shape(&self, a: Var, b: Var) {
        let (x, y) = (&self.vals[a.0], &self.vals[b.0]);
        assert!(x.rows == y.rows && x.cols == y.cols, "elementwise shape mismatch");
    }

    pub fn add(&mut self, a: Var, b: Var) -> Var {
        self.same_shape(a, b);
        let (r, c) = (self.vals[a.0].rows, self.vals[a.0].cols);
        let data = self.vals[a.0].data.iter().zip(&self.vals[b.0].data).map(|(x, y)| x + y).collect();
        self.push(owned(data, r, c), Node::Add(a.0, b.0))
    }

    pub fn sub(&mut self, a: Var, b: Var) -> Var {
        self.same_shape(a, b);
        let (r, c) = (self.vals[a.0].rows, self.vals[a.0].cols);
        let data = self.vals[a.0].data.iter().zip(&self.vals[b.0].data).map(|(x, y)| x - y).collect();
        self.push(owned(data, r, c), Node::Sub(a.0, b.0))
    }

    pub fn mul(&mut self, a: Var, b: Var) -> Var {
        self.same_shape(a, b);
        let (r, c) = (self.vals[a.0].rows, self.vals[a.0].cols);
        let data = self.vals[a.0].data.iter().zip(&self.vals[b.0].data).map(|(x, y)| x * y).collect();
        self.push(owned(data, r, c), Node::Mul(a.0, b.0))
    }

    pub fn scalar_mul(&mut self, a: Var, s: f32) -> Var {
        let (r, c) = (self.vals[a.0].rows, self.vals[a.0].cols);
        let data = self.vals[a.0].data.iter().map(|x| x * s).collect();
        self.push(owned(data, r, c), Node::ScalarMul(a.0, s))
    }

    /// Row-major matmul `[n,k] @ [k,m] -> [n,m]` via `backend::ops::matmul_nn`
    /// (CPU + GPU dispatch inherited from the device layer).
    pub fn matmul(&mut self, a: Var, b: Var) -> Var {
        let (n, ka) = (self.vals[a.0].rows, self.vals[a.0].cols);
        let (kb, m) = (self.vals[b.0].rows, self.vals[b.0].cols);
        assert_eq!(ka, kb, "matmul inner dim mismatch");
        let mut out = vec![0.0f32; n * m];
        dops::matmul_nn(&self.vals[a.0].data, &self.vals[b.0].data, &mut out, None, n, ka, m)
            .expect("matmul_nn");
        self.push(owned(out, n, m), Node::MatMul { a: a.0, b: b.0, n, k: ka, m })
    }

    /// Row-broadcast bias add: `x[n,m] + bias[1,m]` (bias stored as a `[1,m]` leaf).
    pub fn bias_add(&mut self, x: Var, b: Var) -> Var {
        let (n, m) = (self.vals[x.0].rows, self.vals[x.0].cols);
        assert_eq!(self.vals[b.0].data.len(), m, "bias length mismatch");
        let bias = self.vals[b.0].data.clone();
        let mut data = self.vals[x.0].data.clone();
        for row in 0..n {
            for j in 0..m {
                data[row * m + j] += bias[j];
            }
        }
        self.push(owned(data, n, m), Node::BiasAdd { x: x.0, b: b.0, n, m })
    }

    pub fn gelu(&mut self, a: Var) -> Var {
        let (r, c) = (self.vals[a.0].rows, self.vals[a.0].cols);
        let data = self.vals[a.0].data.iter().map(|&x| gelu(x)).collect();
        self.push(owned(data, r, c), Node::Gelu(a.0))
    }

    pub fn relu(&mut self, a: Var) -> Var {
        let (r, c) = (self.vals[a.0].rows, self.vals[a.0].cols);
        let data = self.vals[a.0].data.iter().map(|&x| x.max(0.0)).collect();
        self.push(owned(data, r, c), Node::Relu(a.0))
    }

    /// Sum all elements to a scalar `[1,1]`.
    pub fn sum(&mut self, a: Var) -> Var {
        let s: f32 = self.vals[a.0].data.iter().sum();
        self.push(owned(vec![s], 1, 1), Node::Sum(a.0))
    }

    /// `softplus(x) = log(1 + e^x)`, numerically stable (matches `jax.nn.softplus`).
    pub fn softplus(&mut self, a: Var) -> Var {
        let (r, c) = (self.vals[a.0].rows, self.vals[a.0].cols);
        let data = self.vals[a.0].data.iter().map(|&x| x.max(0.0) + (-x.abs()).exp().ln_1p()).collect();
        self.push(owned(data, r, c), Node::Softplus(a.0))
    }

    /// Logistic sigmoid `1/(1+e^-x)` elementwise (gate activations for the
    /// test-time memory: write strength β, forget α, priming g). Stable both tails.
    pub fn sigmoid(&mut self, a: Var) -> Var {
        let (r, c) = (self.vals[a.0].rows, self.vals[a.0].cols);
        let data = self.vals[a.0]
            .data
            .iter()
            .map(|&x| {
                if x >= 0.0 {
                    1.0 / (1.0 + (-x).exp())
                } else {
                    let e = x.exp();
                    e / (1.0 + e)
                }
            })
            .collect();
        self.push(owned(data, r, c), Node::Sigmoid(a.0))
    }

    /// L1 proximal operator `sign(x)·max(|x|−thr, 0)` with a scalar threshold.
    pub fn soft_threshold(&mut self, a: Var, thr: f32) -> Var {
        let (r, c) = (self.vals[a.0].rows, self.vals[a.0].cols);
        let data = self.vals[a.0].data.iter().map(|&x| x.signum() * (x.abs() - thr).max(0.0)).collect();
        self.push(owned(data, r, c), Node::SoftThreshold(a.0, thr))
    }

    /// Row-wise RMSNorm with learnable per-channel `scale` (`[1,d]` leaf):
    /// `y[r,i] = x[r,i] / sqrt(mean_i x[r,:]^2 + eps) · scale[i]`.
    pub fn rms_norm(&mut self, x: Var, scale: Var, eps: f32) -> Var {
        let (n, d) = (self.vals[x.0].rows, self.vals[x.0].cols);
        assert_eq!(self.vals[scale.0].data.len(), d, "rms_norm scale length");
        let vx = &self.vals[x.0].data;
        let vs = &self.vals[scale.0].data;
        let mut data = vec![0.0f32; n * d];
        for r in 0..n {
            let xr = &vx[r * d..(r + 1) * d];
            let ms = xr.iter().map(|v| v * v).sum::<f32>() / d as f32;
            let inv = 1.0 / (ms + eps).sqrt();
            for i in 0..d {
                data[r * d + i] = xr[i] * inv * vs[i];
            }
        }
        self.push(owned(data, n, d), Node::RmsNorm { x: x.0, scale: scale.0, n, d, eps })
    }

    /// Row-wise LayerNorm (population/biased variance) with learnable `scale` + `bias`
    /// (`[1,d]` leaves): `y = (x − mean)/sqrt(var + eps) · scale + bias`.
    pub fn layer_norm(&mut self, x: Var, scale: Var, bias: Var, eps: f32) -> Var {
        let (n, d) = (self.vals[x.0].rows, self.vals[x.0].cols);
        assert_eq!(self.vals[scale.0].data.len(), d, "layer_norm scale length");
        assert_eq!(self.vals[bias.0].data.len(), d, "layer_norm bias length");
        let vx = &self.vals[x.0].data;
        let (vs, vb) = (&self.vals[scale.0].data, &self.vals[bias.0].data);
        let mut data = vec![0.0f32; n * d];
        for r in 0..n {
            let xr = &vx[r * d..(r + 1) * d];
            let mean = xr.iter().sum::<f32>() / d as f32;
            let var = xr.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
            let inv = 1.0 / (var + eps).sqrt();
            for i in 0..d {
                data[r * d + i] = (xr[i] - mean) * inv * vs[i] + vb[i];
            }
        }
        self.push(owned(data, n, d), Node::LayerNorm { x: x.0, scale: scale.0, bias: bias.0, n, d, eps })
    }

    /// Gather rows of `x[_, d]` by constant `idx` → `[idx.len(), d]`, `out[k]=x[idx[k]]`.
    /// The workhorse for the sheaf edge topology (read each edge's endpoint agents).
    pub fn gather_rows(&mut self, x: Var, idx: Vec<usize>) -> Var {
        let d = self.vals[x.0].cols;
        let e = idx.len();
        let vx = &self.vals[x.0].data;
        let mut data = vec![0.0f32; e * d];
        for k in 0..e {
            let src = idx[k];
            data[k * d..(k + 1) * d].copy_from_slice(&vx[src * d..(src + 1) * d]);
        }
        let topo = self.topo(idx);
        self.push(owned(data, e, d), Node::GatherRows { x: x.0, topo, e, d })
    }

    /// Scatter-add rows of `src[e, d]` into an `[n, d]` accumulator by constant
    /// `idx`: `out[idx[k],:] += src[k,:]`. Adjoint of `gather_rows`; the workhorse
    /// for consensus (sum each agent's incident edge contributions).
    pub fn scatter_add_rows(&mut self, src: Var, idx: Vec<usize>, n: usize) -> Var {
        let d = self.vals[src.0].cols;
        assert_eq!(self.vals[src.0].rows, idx.len(), "scatter row count");
        let vs = &self.vals[src.0].data;
        let mut data = vec![0.0f32; n * d];
        for k in 0..idx.len() {
            let t = idx[k];
            for i in 0..d {
                data[t * d + i] += vs[k * d + i];
            }
        }
        let topo = self.topo(idx);
        self.push(owned(data, n, d), Node::ScatterRows { src: src.0, topo, n, d })
    }

    /// Elementwise `min(a, b)`.
    pub fn minimum(&mut self, a: Var, b: Var) -> Var {
        self.same_shape(a, b);
        let (r, c) = (self.vals[a.0].rows, self.vals[a.0].cols);
        let data = self.vals[a.0].data.iter().zip(&self.vals[b.0].data).map(|(x, y)| x.min(*y)).collect();
        self.push(owned(data, r, c), Node::Minimum(a.0, b.0))
    }

    /// Elementwise reciprocal `1/x`.
    pub fn recip(&mut self, a: Var) -> Var {
        let (r, c) = (self.vals[a.0].rows, self.vals[a.0].cols);
        let data = self.vals[a.0].data.iter().map(|x| 1.0 / x).collect();
        self.push(owned(data, r, c), Node::Recip(a.0))
    }

    /// Elementwise add scalar: `x + s`.
    pub fn add_scalar(&mut self, a: Var, s: f32) -> Var {
        let (r, c) = (self.vals[a.0].rows, self.vals[a.0].cols);
        let data = self.vals[a.0].data.iter().map(|x| x + s).collect();
        self.push(owned(data, r, c), Node::AddScalar(a.0, s))
    }

    /// Broadcast scalar-`Var` multiply: `v[n,m] · s`, where `s` is a `[1,1]` Var
    /// that carries gradient (used for CG's data-dependent α, β).
    pub fn broadcast_scalar_mul(&mut self, v: Var, s: Var) -> Var {
        assert_eq!(self.vals[s.0].data.len(), 1, "broadcast scalar must be [1,1]");
        let (r, c) = (self.vals[v.0].rows, self.vals[v.0].cols);
        let sval = self.vals[s.0].data[0];
        let data = self.vals[v.0].data.iter().map(|x| x * sval).collect();
        self.push(owned(data, r, c), Node::BroadcastScalarMul { v: v.0, s: s.0 })
    }

    /// 2-D transpose `a[r,c] -> [c,r]`.
    pub fn transpose(&mut self, a: Var) -> Var {
        let (r, c) = (self.vals[a.0].rows, self.vals[a.0].cols);
        let src = &self.vals[a.0].data;
        let mut data = vec![0.0f32; r * c];
        for i in 0..r {
            for j in 0..c {
                data[j * r + i] = src[i * c + j];
            }
        }
        self.push(owned(data, c, r), Node::Transpose { a: a.0, r, c })
    }

    /// Extract `rows*cols` contiguous elements of `a` (flat) from `start`, as `[rows, cols]`.
    pub fn slice_reshape(&mut self, a: Var, start: usize, rows: usize, cols: usize) -> Var {
        let src = &self.vals[a.0].data;
        assert!(start + rows * cols <= src.len(), "slice_reshape out of range");
        let data = src[start..start + rows * cols].to_vec();
        self.push(owned(data, rows, cols), Node::SliceReshape { a: a.0, start, rows, cols })
    }

    /// Stack `rows` (each a `[1, d]` Var) vertically into `[e, d]`.
    pub fn stack_rows(&mut self, rows: &[Var]) -> Var {
        let e = rows.len();
        assert!(e > 0, "stack_rows empty");
        let d = self.vals[rows[0].0].cols;
        let mut data = vec![0.0f32; e * d];
        for (k, v) in rows.iter().enumerate() {
            assert_eq!(self.vals[v.0].data.len(), d, "stack_rows row width");
            data[k * d..(k + 1) * d].copy_from_slice(&self.vals[v.0].data);
        }
        let ids: Vec<usize> = rows.iter().map(|v| v.0).collect();
        let list = self.varlist(ids);
        self.push(owned(data, e, d), Node::StackRows { list, e, d })
    }

    /// Batched matrix×vector: `x[e,k]`, `w` flat `[e·m·k]` viewed `[e,m,k]` ->
    /// `out[e,m]`, `out[b,i] = Σ_j x[b,j]·w[b,i,j]`. The batched workhorse for the
    /// per-edge Laplacian — one node instead of E small matmuls.
    pub fn bmv_mm(&mut self, x: Var, w: Var, m: usize, k: usize) -> Var {
        let e = self.vals[x.0].rows;
        assert_eq!(self.vals[x.0].cols, k, "bmv_mm x cols");
        assert_eq!(self.vals[w.0].data.len(), e * m * k, "bmv_mm w len");
        let vx = &self.vals[x.0].data;
        let vw = &self.vals[w.0].data;
        let mut out = vec![0.0f32; e * m];
        for b in 0..e {
            let xb = &vx[b * k..(b + 1) * k];
            let wbase = b * m * k;
            for i in 0..m {
                let wrow = wbase + i * k;
                let mut acc = 0.0f32;
                for j in 0..k {
                    acc += xb[j] * vw[wrow + j];
                }
                out[b * m + i] = acc;
            }
        }
        self.push(owned(out, e, m), Node::BmvMm { x: x.0, w: w.0, e, m, k })
    }

    /// Batched 2-D transpose: `x` flat `[e·a·b]` viewed `[e,a,b]` -> `[e,b,a]`.
    /// Returns a `[e, b*a]` tensor (flat batched).
    pub fn batched_transpose(&mut self, x: Var, a: usize, b: usize) -> Var {
        let e = self.vals[x.0].rows;
        assert_eq!(self.vals[x.0].data.len(), e * a * b, "batched_transpose len");
        let vx = &self.vals[x.0].data;
        let mut out = vec![0.0f32; e * a * b];
        for p in 0..e {
            for i in 0..a {
                for j in 0..b {
                    out[p * b * a + j * a + i] = vx[p * a * b + i * b + j];
                }
            }
        }
        self.push(owned(out, e, b * a), Node::BatchedT { x: x.0, e, a, b })
    }

    /// Fused softmax cross-entropy over rows of `logits[rows, c]` vs per-row target
    /// class indices. Returns the mean CE as a scalar `[1,1]`. Numerically stable.
    pub fn softmax_cross_entropy(&mut self, logits: Var, targets: Vec<usize>) -> Var {
        let (rows, c) = (self.vals[logits.0].rows, self.vals[logits.0].cols);
        assert_eq!(targets.len(), rows, "softmax_ce target count");
        let vx = &self.vals[logits.0].data;
        let mut loss = 0.0f32;
        for r in 0..rows {
            let row = &vx[r * c..(r + 1) * c];
            let m = row.iter().copied().fold(f32::MIN, f32::max);
            let mut sum = 0.0f32;
            for &v in row {
                sum += (v - m).exp();
            }
            let lse = m + sum.ln();
            loss += lse - row[targets[r]];
        }
        loss /= rows as f32;
        let tgt = self.topo(targets);
        self.push(owned(vec![loss], 1, 1), Node::SoftmaxCe { x: logits.0, tgt, rows, c })
    }

    /// Pure reshape (data unchanged): reinterpret with new `[rows, cols]`.
    pub fn reshape(&mut self, a: Var, rows: usize, cols: usize) -> Var {
        assert_eq!(self.vals[a.0].data.len(), rows * cols, "reshape size");
        let data = self.vals[a.0].data.clone();
        self.push(owned(data, rows, cols), Node::Reshape(a.0))
    }

    /// Column concat `a[n,ca] ++ b[n,cb] -> [n, ca+cb]`.
    pub fn hcat(&mut self, a: Var, b: Var) -> Var {
        let (n, ca) = (self.vals[a.0].rows, self.vals[a.0].cols);
        let cb = self.vals[b.0].cols;
        assert_eq!(self.vals[b.0].rows, n, "hcat row mismatch");
        let w = ca + cb;
        let mut data = vec![0.0f32; n * w];
        for r in 0..n {
            data[r * w..r * w + ca].copy_from_slice(&self.vals[a.0].data[r * ca..(r + 1) * ca]);
            data[r * w + ca..r * w + w].copy_from_slice(&self.vals[b.0].data[r * cb..(r + 1) * cb]);
        }
        self.push(owned(data, n, w), Node::HCat { a: a.0, b: b.0, n, ca, cb })
    }
}
