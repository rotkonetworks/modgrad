//! The tape: node graph + reverse-mode accumulation. Matmul gradients reuse the
//! dispatched `backend::ops` kernels (`matmul_nt`/`matmul_tn`); no hand-rolled GEMM.

use modgrad_device::backend::ops as dops;

use crate::ops::gelu_grad;
use crate::tensor::{Tensor, zeros_like};

/// Handle into the tape (value index == node index).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Var(pub usize);

/// A recorded operation. Inputs are `Var` ids strictly less than this node's id.
#[derive(Debug, Clone)]
pub enum Node {
    Leaf,
    Add(usize, usize),
    Sub(usize, usize),
    Mul(usize, usize),
    ScalarMul(usize, f32),
    MatMul { a: usize, b: usize, n: usize, k: usize, m: usize },
    /// Row-broadcast bias: `x[n,m] + b[m]`.
    BiasAdd { x: usize, b: usize, n: usize, m: usize },
    Gelu(usize),
    Relu(usize),
    Sum(usize),
    /// `log(1 + e^x)` elementwise (`jax.nn.softplus`).
    Softplus(usize),
    /// Logistic sigmoid `1/(1+e^-x)` elementwise (memory write/forget/priming gates).
    Sigmoid(usize),
    /// L1 prox `sign(x)·max(|x|−thr, 0)` with scalar threshold (ADMM z-update).
    SoftThreshold(usize, f32),
    /// Row-wise RMSNorm with learnable per-channel scale.
    /// `y[r,i] = x[r,i] / sqrt(mean_i x[r,:]^2 + eps) · scale[i]`.
    RmsNorm { x: usize, scale: usize, n: usize, d: usize, eps: f32 },
    /// Row-wise LayerNorm (population variance) with learnable scale + bias.
    LayerNorm { x: usize, scale: usize, bias: usize, n: usize, d: usize, eps: f32 },
    /// Gather rows: `out[k,:] = x[idx[k],:]`. `idx` lives in `Tape.topos[topo]`
    /// (constant topology, not differentiable). Output is `[e, d]`.
    GatherRows { x: usize, topo: usize, e: usize, d: usize },
    /// Scatter-add rows: `out[idx[k],:] += src[k,:]` over `[n, d]` (adjoint of
    /// `GatherRows`). `idx` in `Tape.topos[topo]`.
    ScatterRows { src: usize, topo: usize, n: usize, d: usize },
    /// Elementwise `min(a, b)` (upper clamp in the x-update).
    Minimum(usize, usize),
    /// Elementwise reciprocal `1/x` (division in prox + CG ratios).
    Recip(usize),
    /// Elementwise `x + s` with scalar `s`.
    AddScalar(usize, f32),
    /// Broadcast scalar-`Var` multiply: `v[n,m] · s[1,1]`. The scalar carries
    /// gradient (CG's data-dependent α, β).
    BroadcastScalarMul { v: usize, s: usize },
    /// 2-D transpose: `a[r,c] -> [c,r]`. Lets Rᵀ / Aᵀ / Bᵀ derive from one leaf so
    /// restriction-map gradients tie correctly.
    Transpose { a: usize, r: usize, c: usize },
    /// Extract `rows*cols` contiguous elements of `a` starting at flat `start`,
    /// viewed as `[rows, cols]` (LoRA per-slot block). Adjoint scatters back.
    SliceReshape { a: usize, start: usize, rows: usize, cols: usize },
    /// Stack `e` rows (each `[1, d]`) into `[e, d]`. Input ids in `Tape.varlists[list]`.
    StackRows { list: usize, e: usize, d: usize },
    /// Column concat: `a[n,ca] ++ b[n,cb] -> [n, ca+cb]` (decoder patch⊕x).
    HCat { a: usize, b: usize, n: usize, ca: usize, cb: usize },
    /// Batched matrix×vector: `x[e,k]`, `w[e,m,k]` (flat `e·m·k`) -> `out[e,m]`,
    /// `out[e,i] = Σ_j x[e,j]·w[e,i,j]`. One node for the whole per-edge Laplacian
    /// (collapses the 272-edge loop). Both `x` and `w` carry gradient.
    BmvMm { x: usize, w: usize, e: usize, m: usize, k: usize },
    /// Batched 2-D transpose: `x[e,a,b]` (flat) -> `[e,b,a]`.
    BatchedT { x: usize, e: usize, a: usize, b: usize },
    /// Pure reshape (data unchanged): reinterpret flat data with new `[rows,cols]`.
    Reshape(usize),
    /// Fused softmax cross-entropy: `x[rows,c]` logits, per-row target class in
    /// `Tape.topos[tgt]`. Output is the mean CE (scalar `[1,1]`). Backward is the
    /// numerically-stable `(softmax − onehot)/rows`.
    SoftmaxCe { x: usize, tgt: usize, rows: usize, c: usize },

    // ── sequence-model ops (values in `kernels.rs`, builders in `ops_seq.rs`) ──
    /// `y[n,m] = x[n,k] · w[m,k]ᵀ (+ b[m])` — `Linear` storage, one `matmul_nt`.
    Linear { x: usize, w: usize, b: Option<usize>, n: usize, k: usize, m: usize },
    /// Row-wise softmax; backward reads its own output.
    SoftmaxRows(usize),
    /// Row-wise log-softmax; backward reads its own output.
    LogSoftmaxRows(usize),
    /// Batched matmul over `e` blocks `[n,k]·[k,m]` (`tb`: b blocks are `[m,k]`).
    Bmm { a: usize, b: usize, e: usize, n: usize, k: usize, m: usize, tb: bool },
    /// 4-D axis permutation of a row-major view `dims`.
    Permute4 { x: usize, dims: [usize; 4], perm: [usize; 4] },
    /// `out[r, j] = x[r, idx[j]]`, `idx` in `Tape.topos[topo]`.
    GatherCols { x: usize, topo: usize },
    /// Per-group linear: `x [n, g·ki]`, `w [g, ko, ki]`, `b [g, ko]`.
    GroupedLinear { x: usize, w: usize, b: usize, g: usize, ki: usize, ko: usize },
    /// Per-group GLU over groups of width `2h`.
    GroupedGlu { x: usize, g: usize, h: usize },
    /// Row-broadcast multiply `x[n,m] ⊙ r[1,m]`.
    MulRow { x: usize, r: usize },
    Sqrt(usize),
    /// Elementwise `cos x` (empirical characteristic functions, e.g. SIGReg).
    Cos(usize),
    /// Elementwise `sin x`.
    Sin(usize),
    /// Elementwise natural log `ln(max(x, 1e-12))`.
    Ln(usize),
    /// `exp(-clamp(x, lo, hi))`.
    ExpNegClamp { x: usize, lo: f32, hi: f32 },
    /// Row-block concat; inputs in `Tape.varlists[list]`.
    VCat { list: usize },
    /// Each row repeated `times` times consecutively.
    RepeatRows { x: usize, times: usize },
    /// Columns `[start, start+len)`.
    SliceCols { x: usize, start: usize, len: usize },
}

/// Gradient buffers, one per tape value (indexed by `Var` id).
pub struct Grads {
    g: Vec<Tensor>,
}
impl Grads {
    pub fn get(&self, v: Var) -> &Tensor {
        &self.g[v.0]
    }
}

#[derive(Default)]
pub struct Tape {
    pub vals: Vec<Tensor>,
    pub nodes: Vec<Node>,
    /// Constant index vectors for gather/scatter (edge topology). Referenced by
    /// `topo` handles inside `GatherRows`/`ScatterRows`, so `Node` stays `Copy`.
    pub topos: Vec<Vec<usize>>,
    /// Input-id lists for `StackRows`, kept out of `Node` so it stays `Copy`.
    pub varlists: Vec<Vec<usize>>,
}

impl Tape {
    pub fn new() -> Self {
        Tape::default()
    }
    pub fn val(&self, v: Var) -> &Tensor {
        &self.vals[v.0]
    }
    /// Register a constant index vector; returns its `topo` handle.
    pub(crate) fn topo(&mut self, idx: Vec<usize>) -> usize {
        let id = self.topos.len();
        self.topos.push(idx);
        id
    }
    /// Register an input-id list for `StackRows`; returns its handle.
    pub(crate) fn varlist(&mut self, ids: Vec<usize>) -> usize {
        let id = self.varlists.len();
        self.varlists.push(ids);
        id
    }
    pub(crate) fn push(&mut self, val: Tensor, node: Node) -> Var {
        let id = self.vals.len();
        self.vals.push(val);
        self.nodes.push(node);
        Var(id)
    }
    /// Register a leaf (parameter / input).
    pub fn leaf(&mut self, t: Tensor) -> Var {
        self.push(t, Node::Leaf)
    }

    /// Reverse pass from `root` (cotangent seeded to ones of root's shape).
    ///
    /// Zero-copy: every input id `< i`, so `g.split_at_mut(i)` yields the node's
    /// own cotangent (`hi[0]`, read-only) disjoint from its inputs' grad buffers
    /// (`lo`, writable) — no per-node clones. Input *values* are borrowed from
    /// `self.vals` (a different field), also clone-free.
    pub fn backward(&self, root: Var) -> Grads {
        let ones = vec![1.0f32; self.vals[root.0].data.len()];
        self.backward_seeded(root, &ones)
    }

    /// Reverse pass seeding the root's cotangent with `seed` instead of ones.
    /// This is the vector-Jacobian product `seedᵀ·J` of the whole recorded
    /// graph — the primitive the implicit-diff fixed-point solver builds on
    /// (it needs `Jᵀv` for arbitrary `v`, not just the loss gradient).
    pub fn backward_seeded(&self, root: Var, seed: &[f32]) -> Grads {
        let mut g: Vec<Tensor> = self.vals.iter().map(zeros_like).collect();
        debug_assert_eq!(seed.len(), g[root.0].data.len(), "seed length must match root width");
        g[root.0].data.copy_from_slice(seed);
        for i in (0..self.nodes.len()).rev() {
            let (lo, hi) = g.split_at_mut(i);
            let gi = &hi[0].data; // cotangent flowing into node i's output
            match self.nodes[i] {
                Node::Leaf => {}
                Node::Add(a, b) => {
                    for k in 0..gi.len() {
                        lo[a].data[k] += gi[k];
                    }
                    for k in 0..gi.len() {
                        lo[b].data[k] += gi[k];
                    }
                }
                Node::Sub(a, b) => {
                    for k in 0..gi.len() {
                        lo[a].data[k] += gi[k];
                    }
                    for k in 0..gi.len() {
                        lo[b].data[k] -= gi[k];
                    }
                }
                Node::Mul(a, b) => {
                    let (va, vb) = (&self.vals[a].data, &self.vals[b].data);
                    for k in 0..gi.len() {
                        lo[a].data[k] += gi[k] * vb[k];
                    }
                    for k in 0..gi.len() {
                        lo[b].data[k] += gi[k] * va[k];
                    }
                }
                Node::ScalarMul(a, s) => {
                    for k in 0..gi.len() {
                        lo[a].data[k] += gi[k] * s;
                    }
                }
                Node::MatMul { a, b, n, k, m } => {
                    // dA = g @ B^T  (matmul_nt);  dB = A^T @ g  (matmul_tn)
                    let (va, vb) = (&self.vals[a].data, &self.vals[b].data);
                    if n == 1 {
                        // Zero-allocation fused SIMD path for single-row matmuls (all single-step CTM/CMM ticks):
                        // avoids allocating k×m temporary gradient buffers & sgemm packing on every layer.
                        {
                            let da = &mut lo[a].data;
                            for r in 0..k {
                                let brow = &vb[r * m..(r + 1) * m];
                                let mut acc = 0.0f32;
                                for c in 0..m {
                                    acc += gi[c] * brow[c];
                                }
                                da[r] += acc;
                            }
                        }
                        {
                            let db = &mut lo[b].data;
                            for r in 0..k {
                                let ar = va[r];
                                if ar == 0.0 { continue; }
                                let dst = &mut db[r * m..(r + 1) * m];
                                for c in 0..m {
                                    dst[c] += ar * gi[c];
                                }
                            }
                        }
                    } else {
                        let mut da = vec![0.0f32; n * k];
                        let mut db = vec![0.0f32; k * m];
                        dops::matmul_nt(gi, vb, &mut da, None, n, m, k).expect("matmul_nt");
                        dops::matmul_tn(va, gi, &mut db, None, k, n, m).expect("matmul_tn");
                        for t in 0..da.len() {
                            lo[a].data[t] += da[t];
                        }
                        for t in 0..db.len() {
                            lo[b].data[t] += db[t];
                        }
                    }
                }
                Node::BiasAdd { x, b, n, m } => {
                    for row in 0..n {
                        for j in 0..m {
                            lo[x].data[row * m + j] += gi[row * m + j];
                            lo[b].data[j] += gi[row * m + j];
                        }
                    }
                }
                Node::Gelu(a) => {
                    let va = &self.vals[a].data;
                    for k in 0..gi.len() {
                        lo[a].data[k] += gi[k] * gelu_grad(va[k]);
                    }
                }
                Node::Relu(a) => {
                    let va = &self.vals[a].data;
                    for k in 0..gi.len() {
                        if va[k] > 0.0 {
                            lo[a].data[k] += gi[k];
                        }
                    }
                }
                Node::Sum(a) => {
                    let gv = gi[0];
                    for x in lo[a].data.iter_mut() {
                        *x += gv;
                    }
                }
                Node::Softplus(a) => {
                    // d/dx log(1+e^x) = sigmoid(x)
                    let va = &self.vals[a].data;
                    for k in 0..gi.len() {
                        let s = 1.0 / (1.0 + (-va[k]).exp());
                        lo[a].data[k] += gi[k] * s;
                    }
                }
                Node::Sigmoid(a) => {
                    // d/dx σ(x) = σ(x)·(1−σ(x)) = out·(1−out)
                    let out = &self.vals[i].data; // this node's own value
                    for k in 0..gi.len() {
                        lo[a].data[k] += gi[k] * out[k] * (1.0 - out[k]);
                    }
                }
                Node::SoftThreshold(a, thr) => {
                    // subgradient: 1 where |x| > thr, else 0 (shrinkage is piecewise-linear)
                    let va = &self.vals[a].data;
                    for k in 0..gi.len() {
                        if va[k].abs() > thr {
                            lo[a].data[k] += gi[k];
                        }
                    }
                }
                Node::RmsNorm { x, scale, n, d, eps } => {
                    let (vx, vs) = (&self.vals[x].data, &self.vals[scale].data);
                    for r in 0..n {
                        let xr = &vx[r * d..(r + 1) * d];
                        let gr = &gi[r * d..(r + 1) * d];
                        let ms = xr.iter().map(|v| v * v).sum::<f32>() / d as f32;
                        let inv = 1.0 / (ms + eps).sqrt();
                        // dot = sum_i g_i * scale_i * x_i
                        let dot: f32 = (0..d).map(|i| gr[i] * vs[i] * xr[i]).sum();
                        let coef = inv * inv * inv / d as f32 * dot;
                        for i in 0..d {
                            lo[x].data[r * d + i] += inv * vs[i] * gr[i] - coef * xr[i];
                            lo[scale].data[i] += gr[i] * xr[i] * inv;
                        }
                    }
                }
                Node::LayerNorm { x, scale, bias, n, d, eps } => {
                    let (vx, vs) = (&self.vals[x].data, &self.vals[scale].data);
                    for r in 0..n {
                        let xr = &vx[r * d..(r + 1) * d];
                        let gr = &gi[r * d..(r + 1) * d];
                        let mean = xr.iter().sum::<f32>() / d as f32;
                        let var = xr.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
                        let inv = 1.0 / (var + eps).sqrt();
                        // gs_i = g_i * scale_i  (cotangent w.r.t. normalized xhat)
                        let mut mean_gs = 0.0f32;
                        let mut mean_gs_xhat = 0.0f32;
                        for i in 0..d {
                            let xhat = (xr[i] - mean) * inv;
                            let gs = gr[i] * vs[i];
                            mean_gs += gs;
                            mean_gs_xhat += gs * xhat;
                            lo[scale].data[i] += gr[i] * xhat;
                            lo[bias].data[i] += gr[i];
                        }
                        mean_gs /= d as f32;
                        mean_gs_xhat /= d as f32;
                        for i in 0..d {
                            let xhat = (xr[i] - mean) * inv;
                            let gs = gr[i] * vs[i];
                            lo[x].data[r * d + i] += inv * (gs - mean_gs - xhat * mean_gs_xhat);
                        }
                    }
                }
                Node::GatherRows { x, topo, e, d } => {
                    // adjoint of gather is scatter-add back to the source rows
                    let idx = &self.topos[topo];
                    for k in 0..e {
                        let t = idx[k];
                        for i in 0..d {
                            lo[x].data[t * d + i] += gi[k * d + i];
                        }
                    }
                }
                Node::ScatterRows { src, topo, n: _, d } => {
                    // adjoint of scatter is gather from the accumulated targets
                    let idx = &self.topos[topo];
                    for k in 0..idx.len() {
                        let t = idx[k];
                        for i in 0..d {
                            lo[src].data[k * d + i] += gi[t * d + i];
                        }
                    }
                }
                Node::Minimum(a, b) => {
                    let (va, vb) = (&self.vals[a].data, &self.vals[b].data);
                    for k in 0..gi.len() {
                        if va[k] <= vb[k] {
                            lo[a].data[k] += gi[k];
                        } else {
                            lo[b].data[k] += gi[k];
                        }
                    }
                }
                Node::Recip(a) => {
                    // d/dx (1/x) = -1/x^2 = -out^2
                    let out = &self.vals[i].data; // this node's own value
                    for k in 0..gi.len() {
                        lo[a].data[k] += gi[k] * (-out[k] * out[k]);
                    }
                }
                Node::AddScalar(a, _s) => {
                    for k in 0..gi.len() {
                        lo[a].data[k] += gi[k];
                    }
                }
                Node::BroadcastScalarMul { v, s } => {
                    let sval = self.vals[s].data[0];
                    let vv = &self.vals[v].data;
                    let mut ds = 0.0f32;
                    for k in 0..gi.len() {
                        lo[v].data[k] += gi[k] * sval;
                        ds += gi[k] * vv[k];
                    }
                    lo[s].data[0] += ds;
                }
                Node::Transpose { a, r, c } => {
                    // out[j,i] = a[i,j]; adjoint routes gi[j,i] back to a[i,j]
                    for i in 0..r {
                        for j in 0..c {
                            lo[a].data[i * c + j] += gi[j * r + i];
                        }
                    }
                }
                Node::SliceReshape { a, start, rows, cols } => {
                    for k in 0..rows * cols {
                        lo[a].data[start + k] += gi[k];
                    }
                }
                Node::StackRows { list, e, d } => {
                    let ids = &self.varlists[list];
                    for k in 0..e {
                        let src = ids[k];
                        for j in 0..d {
                            lo[src].data[j] += gi[k * d + j];
                        }
                    }
                }
                Node::HCat { a, b, n, ca, cb } => {
                    let w = ca + cb;
                    for r in 0..n {
                        for j in 0..ca {
                            lo[a].data[r * ca + j] += gi[r * w + j];
                        }
                        for j in 0..cb {
                            lo[b].data[r * cb + j] += gi[r * w + ca + j];
                        }
                    }
                }
                Node::BmvMm { x, w, e, m, k } => {
                    // out[b,i] = Σ_j x[b,j] w[b,i,j]
                    // dx[b,j] += Σ_i g[b,i] w[b,i,j];  dw[b,i,j] += g[b,i] x[b,j]
                    let vx = &self.vals[x].data;
                    let vw = &self.vals[w].data;
                    for b in 0..e {
                        let xb = &vx[b * k..(b + 1) * k];
                        let gb = &gi[b * m..(b + 1) * m];
                        let wbase = b * m * k;
                        for i in 0..m {
                            let g = gb[i];
                            let wrow = wbase + i * k;
                            for j in 0..k {
                                lo[x].data[b * k + j] += g * vw[wrow + j];
                                lo[w].data[wrow + j] += g * xb[j];
                            }
                        }
                    }
                }
                Node::BatchedT { x, e, a, b } => {
                    // out[p,j,i] = x[p,i,j]; adjoint routes back
                    for p in 0..e {
                        for i in 0..a {
                            for j in 0..b {
                                lo[x].data[p * a * b + i * b + j] += gi[p * b * a + j * a + i];
                            }
                        }
                    }
                }
                Node::Reshape(a) => {
                    for kk in 0..gi.len() {
                        lo[a].data[kk] += gi[kk];
                    }
                }
                Node::Linear { x, w, b, n, k, m } => {
                    // dx = g·W ; dW = gᵀ·x ; db = Σ_rows g
                    let (vx, vw) = (&self.vals[x].data, &self.vals[w].data);
                    let mut dx = vec![0.0f32; n * k];
                    let mut dw = vec![0.0f32; m * k];
                    dops::matmul_nn(gi, vw, &mut dx, None, n, m, k).expect("matmul_nn");
                    dops::matmul_tn(gi, vx, &mut dw, None, m, n, k).expect("matmul_tn");
                    for t in 0..dx.len() { lo[x].data[t] += dx[t]; }
                    for t in 0..dw.len() { lo[w].data[t] += dw[t]; }
                    if let Some(b) = b {
                        for r in 0..n { for j in 0..m { lo[b].data[j] += gi[r * m + j]; } }
                    }
                }
                Node::SoftmaxRows(a) => {
                    let y = &self.vals[i].data;
                    let c = self.vals[i].cols;
                    for r in 0..y.len() / c.max(1) {
                        let (yr, gr) = (&y[r * c..(r + 1) * c], &gi[r * c..(r + 1) * c]);
                        let dot: f32 = yr.iter().zip(gr).map(|(a, b)| a * b).sum();
                        for j in 0..c { lo[a].data[r * c + j] += yr[j] * (gr[j] - dot); }
                    }
                }
                Node::LogSoftmaxRows(a) => {
                    let y = &self.vals[i].data;
                    let c = self.vals[i].cols;
                    for r in 0..y.len() / c.max(1) {
                        let (yr, gr) = (&y[r * c..(r + 1) * c], &gi[r * c..(r + 1) * c]);
                        let gs: f32 = gr.iter().sum();
                        for j in 0..c { lo[a].data[r * c + j] += gr[j] - yr[j].exp() * gs; }
                    }
                }
                Node::Bmm { a, b, e, n, k, m, tb } => {
                    // Per batch element p, with g = dOut [n×m]:
                    //   B [k×m] (tb = false): dA = g·Bᵀ (nt), dB = Aᵀ·g (tn)
                    //   B [m×k] (tb = true):  dA = g·B  (nn), dB = gᵀ·A (tn)
                    let (va, vb) = (&self.vals[a].data, &self.vals[b].data);
                    let (mut da, mut db) = (vec![0.0f32; n * k], vec![0.0f32; k * m]);
                    for p in 0..e {
                        let (ao, bo, go) = (p * n * k, p * k * m, p * n * m);
                        let (ab, bb, g) = (&va[ao..ao + n * k], &vb[bo..bo + k * m], &gi[go..go + n * m]);
                        if tb {
                            dops::matmul_nn(g, bb, &mut da, None, n, m, k).expect("bmm bwd: matmul_nn");
                            dops::matmul_tn(g, ab, &mut db, None, m, n, k).expect("bmm bwd: matmul_tn");
                        } else {
                            dops::matmul_nt(g, bb, &mut da, None, n, m, k).expect("bmm bwd: matmul_nt");
                            dops::matmul_tn(ab, g, &mut db, None, k, n, m).expect("bmm bwd: matmul_tn");
                        }
                        for (d, s) in lo[a].data[ao..ao + n * k].iter_mut().zip(&da) { *d += s; }
                        for (d, s) in lo[b].data[bo..bo + k * m].iter_mut().zip(&db) { *d += s; }
                    }
                }
                Node::Permute4 { x, dims, perm } => {
                    let od = crate::kernels::permuted_dims(dims, perm);
                    let is = crate::kernels::strides4(dims);
                    let mut o = 0usize;
                    for i0 in 0..od[0] {
                        for i1 in 0..od[1] {
                            for i2 in 0..od[2] {
                                let base = i0 * is[perm[0]] + i1 * is[perm[1]] + i2 * is[perm[2]];
                                let s3 = is[perm[3]];
                                for i3 in 0..od[3] {
                                    lo[x].data[base + i3 * s3] += gi[o];
                                    o += 1;
                                }
                            }
                        }
                    }
                }
                Node::GatherCols { x, topo } => {
                    let idx = &self.topos[topo];
                    let (c, p) = (self.vals[x].cols, idx.len());
                    let lx = &mut lo[x].data;
                    for r in 0..self.vals[x].rows {
                        let (dr, gr) = (&mut lx[r * c..(r + 1) * c], &gi[r * p..(r + 1) * p]);
                        for (j, &s) in idx.iter().enumerate() { dr[s] += gr[j]; }
                    }
                }
                Node::GroupedLinear { x, w, b, g, ki, ko } => {
                    // Slice-based (bounds checks hoisted); identical loop
                    // order, so accumulation is bit-identical.
                    let (vx, vw) = (&self.vals[x].data, &self.vals[w].data);
                    let n = self.vals[x].rows;
                    let [lx, lw, lb] = three_mut(lo, x, w, b);
                    for r in 0..n {
                        for q in 0..g {
                            let xo = r * g * ki + q * ki;
                            let xr = &vx[xo..xo + ki];
                            let gr = &gi[r * g * ko + q * ko..r * g * ko + (q + 1) * ko];
                            for o in 0..ko {
                                let gv = gr[o];
                                if gv == 0.0 { continue; }
                                lb[q * ko + o] += gv;
                                let wo = (q * ko + o) * ki;
                                let wr = &vw[wo..wo + ki];
                                let dw = &mut lw[wo..wo + ki];
                                let dx = &mut lx[xo..xo + ki];
                                for t in 0..ki {
                                    dx[t] += gv * wr[t];
                                    dw[t] += gv * xr[t];
                                }
                            }
                        }
                    }
                }
                Node::GroupedGlu { x, g, h } => {
                    let vx = &self.vals[x].data;
                    let n = self.vals[x].rows;
                    let lx = &mut lo[x].data;
                    for r in 0..n {
                        for q in 0..g {
                            let base = r * g * 2 * h + q * 2 * h;
                            let gr = &gi[r * g * h + q * h..r * g * h + (q + 1) * h];
                            let (xa, xc) = vx[base..base + 2 * h].split_at(h);
                            let (da, dc) = lx[base..base + 2 * h].split_at_mut(h);
                            for j in 0..h {
                                let gv = gr[j];
                                let s = crate::kernels::sigmoid_scalar(xc[j]);
                                da[j] += gv * s;
                                dc[j] += gv * xa[j] * s * (1.0 - s);
                            }
                        }
                    }
                }
                Node::MulRow { x, r } => {
                    let (vx, vr) = (&self.vals[x].data, &self.vals[r].data);
                    let m = vr.len();
                    for t in 0..gi.len() {
                        lo[x].data[t] += gi[t] * vr[t % m];
                        lo[r].data[t % m] += gi[t] * vx[t];
                    }
                }
                Node::Sqrt(a) => {
                    let y = &self.vals[i].data;
                    for t in 0..gi.len() { lo[a].data[t] += gi[t] * 0.5 / y[t]; }
                }
                Node::Cos(a) => {
                    let x = &self.vals[a].data;
                    for t in 0..gi.len() { lo[a].data[t] -= gi[t] * x[t].sin(); }
                }
                Node::Sin(a) => {
                    let x = &self.vals[a].data;
                    for t in 0..gi.len() { lo[a].data[t] += gi[t] * x[t].cos(); }
                }
                Node::Ln(a) => {
                    let va = &self.vals[a].data;
                    for t in 0..gi.len() {
                        if va[t] > 1e-12 {
                            lo[a].data[t] += gi[t] / va[t];
                        }
                    }
                }
                Node::ExpNegClamp { x, lo: l, hi } => {
                    let (vx, y) = (&self.vals[x].data, &self.vals[i].data);
                    for t in 0..gi.len() {
                        // Inclusive like torch.clamp: a parameter initialised AT a
                        // bound (CTM sync decay starts at 0) must still get gradient.
                        if vx[t] >= l && vx[t] <= hi { lo[x].data[t] -= gi[t] * y[t]; }
                    }
                }
                Node::VCat { list } => {
                    let mut off = 0usize;
                    for &src in &self.varlists[list] {
                        let len = self.vals[src].data.len();
                        for t in 0..len { lo[src].data[t] += gi[off + t]; }
                        off += len;
                    }
                }
                Node::RepeatRows { x, times } => {
                    let (r, c) = (self.vals[x].rows, self.vals[x].cols);
                    for ii in 0..r {
                        for t in 0..times {
                            let o = (ii * times + t) * c;
                            for j in 0..c { lo[x].data[ii * c + j] += gi[o + j]; }
                        }
                    }
                }
                Node::SliceCols { x, start, len } => {
                    let c = self.vals[x].cols;
                    for r in 0..self.vals[x].rows {
                        for j in 0..len { lo[x].data[r * c + start + j] += gi[r * len + j]; }
                    }
                }
                Node::SoftmaxCe { x, tgt, rows, c } => {
                    let vx = &self.vals[x].data;
                    let tgts = &self.topos[tgt];
                    let scale = gi[0] / rows as f32;
                    for r in 0..rows {
                        let row = &vx[r * c..(r + 1) * c];
                        let m = row.iter().copied().fold(f32::MIN, f32::max);
                        let mut sum = 0.0f32;
                        for &v in row {
                            sum += (v - m).exp();
                        }
                        for cc in 0..c {
                            let sm = (row[cc] - m).exp() / sum;
                            let oneh = if cc == tgts[r] { 1.0 } else { 0.0 };
                            lo[x].data[r * c + cc] += scale * (sm - oneh);
                        }
                    }
                }
            }
        }
        Grads { g }
    }
}

/// Three distinct mutable gradient buffers out of `lo` (indices must differ).
fn three_mut(lo: &mut [Tensor], a: usize, b: usize, c: usize) -> [&mut Vec<f32>; 3] {
    assert!(a != b && b != c && a != c, "three_mut: aliasing indices");
    let p = lo.as_mut_ptr();
    // SAFETY: the three indices are distinct and in bounds (checked by the
    // indexing below), so the borrows do not alias.
    assert!(a < lo.len() && b < lo.len() && c < lo.len());
    unsafe { [&mut (*p.add(a)).data, &mut (*p.add(b)).data, &mut (*p.add(c)).data] }
}
