//! Tape builders for the sequence-model ops. Each computes its value with the
//! shared `kernels::*` function (the same one `Eager` calls) and records one
//! node; the reverse rule lives in `tape.rs`. Every op here is covered by the
//! finite-difference harness in `tests/seq_ops.rs`.

use crate::kernels as k;
use crate::tape::{Node, Tape, Var};

impl Tape {
    /// `y = x · wᵀ (+ b)` with `w` in `[out × in]` storage (see `kernels::linear`).
    pub fn linear(&mut self, x: Var, w: Var, b: Option<Var>) -> Var {
        let v = k::linear(&self.vals[x.0], &self.vals[w.0], b.map(|b| &self.vals[b.0]));
        let (n, kk, m) = (self.vals[x.0].rows, self.vals[x.0].cols, self.vals[w.0].rows);
        self.push(v, Node::Linear { x: x.0, w: w.0, b: b.map(|b| b.0), n, k: kk, m })
    }

    /// Row-wise softmax.
    pub fn softmax_rows(&mut self, x: Var) -> Var {
        let v = k::softmax_rows(&self.vals[x.0]);
        self.push(v, Node::SoftmaxRows(x.0))
    }

    /// Row-wise log-softmax (soft-target cross-entropy, log-probability of a subset).
    pub fn log_softmax_rows(&mut self, x: Var) -> Var {
        let v = k::log_softmax_rows(&self.vals[x.0]);
        self.push(v, Node::LogSoftmaxRows(x.0))
    }

    /// Batched matmul over `e` blocks (see `kernels::bmm`).
    pub fn bmm(&mut self, a: Var, b: Var, e: usize, n: usize, kk: usize, m: usize, trans_b: bool) -> Var {
        let v = k::bmm(&self.vals[a.0], &self.vals[b.0], e, n, kk, m, trans_b);
        self.push(v, Node::Bmm { a: a.0, b: b.0, e, n, k: kk, m, tb: trans_b })
    }

    /// 4-D axis permutation (see `kernels::permute4`).
    pub fn permute4(&mut self, x: Var, dims: [usize; 4], perm: [usize; 4]) -> Var {
        let v = k::permute4(&self.vals[x.0], dims, perm);
        self.push(v, Node::Permute4 { x: x.0, dims, perm })
    }

    /// Gather columns by constant indices.
    pub fn gather_cols(&mut self, x: Var, idx: Vec<usize>) -> Var {
        let v = k::gather_cols(&self.vals[x.0], &idx);
        let topo = self.topo(idx);
        self.push(v, Node::GatherCols { x: x.0, topo })
    }

    /// Grouped ("SuperLinear") linear (see `kernels::grouped_linear`).
    pub fn grouped_linear(&mut self, x: Var, w: Var, b: Var, g: usize, ki: usize, ko: usize) -> Var {
        let v = k::grouped_linear(&self.vals[x.0], &self.vals[w.0], &self.vals[b.0], g, ki, ko);
        self.push(v, Node::GroupedLinear { x: x.0, w: w.0, b: b.0, g, ki, ko })
    }

    /// Grouped GLU (see `kernels::grouped_glu`).
    pub fn grouped_glu(&mut self, x: Var, g: usize, h: usize) -> Var {
        let v = k::grouped_glu(&self.vals[x.0], g, h);
        self.push(v, Node::GroupedGlu { x: x.0, g, h })
    }

    /// Row-broadcast multiply `x[n,m] ⊙ r[1,m]`; both carry gradient.
    pub fn mul_row(&mut self, x: Var, r: Var) -> Var {
        let v = k::mul_row(&self.vals[x.0], &self.vals[r.0]);
        self.push(v, Node::MulRow { x: x.0, r: r.0 })
    }

    pub fn sqrt(&mut self, x: Var) -> Var {
        let v = k::sqrt(&self.vals[x.0]);
        self.push(v, Node::Sqrt(x.0))
    }

    /// Elementwise `cos x`.
    pub fn cos(&mut self, x: Var) -> Var {
        let (r, c) = (self.vals[x.0].rows, self.vals[x.0].cols);
        let data = self.vals[x.0].data.iter().map(|v| v.cos()).collect();
        self.push(crate::tensor::owned(data, r, c), Node::Cos(x.0))
    }

    /// Elementwise `sin x`.
    pub fn sin(&mut self, x: Var) -> Var {
        let (r, c) = (self.vals[x.0].rows, self.vals[x.0].cols);
        let data = self.vals[x.0].data.iter().map(|v| v.sin()).collect();
        self.push(crate::tensor::owned(data, r, c), Node::Sin(x.0))
    }

    /// `exp(-clamp(x, lo, hi))`; gradient is zero outside `(lo, hi)`.
    pub fn exp_neg_clamp(&mut self, x: Var, lo: f32, hi: f32) -> Var {
        let v = k::exp_neg_clamp(&self.vals[x.0], lo, hi);
        self.push(v, Node::ExpNegClamp { x: x.0, lo, hi })
    }

    /// Stack row blocks (equal column counts).
    pub fn vcat(&mut self, parts: &[Var]) -> Var {
        let v = {
            let refs: Vec<&crate::Tensor> = parts.iter().map(|p| &self.vals[p.0]).collect();
            k::vcat(&refs)
        };
        let list = self.varlist(parts.iter().map(|p| p.0).collect());
        self.push(v, Node::VCat { list })
    }

    /// Columns `[start, start+len)` of every row.
    pub fn slice_cols(&mut self, x: Var, start: usize, len: usize) -> Var {
        let v = k::slice_cols(&self.vals[x.0], start, len);
        self.push(v, Node::SliceCols { x: x.0, start, len })
    }

    /// Repeat each row `times` times consecutively.
    pub fn repeat_rows(&mut self, x: Var, times: usize) -> Var {
        let v = k::repeat_rows(&self.vals[x.0], times);
        self.push(v, Node::RepeatRows { x: x.0, times })
    }
}
