//! `Ops` — the numeric seam. A forward pass written generically over `O: Ops`
//! runs two ways with no duplication:
//!
//! * `Eager` (`Val = Tensor`) — computes values now, for **inference**.
//! * `Tape`  (`Val = Var`)    — records the graph, for **training** (`grad`).
//!
//! This is the same "semantics vs runtime" split modgrad uses for hardware
//! backends, applied to autodiff: model code names *what* is computed; whether it
//! evaluates or records is the backend's business. Lock-free — `Tape` is threaded
//! as `&mut self`.

use modgrad_device::backend::ops as dops;

use crate::ops::gelu as gelu_scalar;
use crate::tape::{Tape, Var};
use crate::kernels as k;
use crate::tensor::{Tensor, owned};

/// Numeric operations a generic forward pass is written against.
pub trait Ops {
    type Val: Clone;
    /// Lift a constant/parameter tensor into this backend's value type.
    fn constant(&mut self, t: Tensor) -> Self::Val;
    fn matmul(&mut self, a: &Self::Val, b: &Self::Val) -> Self::Val;
    fn bias_add(&mut self, x: &Self::Val, b: &Self::Val) -> Self::Val;
    fn add(&mut self, a: &Self::Val, b: &Self::Val) -> Self::Val;
    fn sub(&mut self, a: &Self::Val, b: &Self::Val) -> Self::Val;
    fn mul(&mut self, a: &Self::Val, b: &Self::Val) -> Self::Val;
    fn scalar_mul(&mut self, a: &Self::Val, s: f32) -> Self::Val;
    fn minimum(&mut self, a: &Self::Val, b: &Self::Val) -> Self::Val;
    fn clamp(&mut self, x: &Self::Val, lo: f32, hi: f32) -> Self::Val;
    fn gelu(&mut self, a: &Self::Val) -> Self::Val;
    fn relu(&mut self, a: &Self::Val) -> Self::Val;
    fn sum(&mut self, a: &Self::Val) -> Self::Val;

    // ── sequence-model ops (one value definition each, in `kernels`) ──
    /// Shape `(rows, cols)` of a value.
    fn shape(&self, a: &Self::Val) -> (usize, usize);
    /// `x · wᵀ (+ b)`, `w` in `[out × in]` storage.
    fn linear(&mut self, x: &Self::Val, w: &Self::Val, b: Option<&Self::Val>) -> Self::Val;
    fn softmax_rows(&mut self, x: &Self::Val) -> Self::Val;
    fn log_softmax_rows(&mut self, x: &Self::Val) -> Self::Val;
    #[allow(clippy::too_many_arguments)]
    fn bmm(&mut self, a: &Self::Val, b: &Self::Val, e: usize, n: usize, k: usize, m: usize, trans_b: bool) -> Self::Val;
    fn permute4(&mut self, x: &Self::Val, dims: [usize; 4], perm: [usize; 4]) -> Self::Val;
    fn gather_cols(&mut self, x: &Self::Val, idx: &[usize]) -> Self::Val;
    fn grouped_linear(&mut self, x: &Self::Val, w: &Self::Val, b: &Self::Val, g: usize, ki: usize, ko: usize) -> Self::Val;
    fn grouped_glu(&mut self, x: &Self::Val, g: usize, h: usize) -> Self::Val;
    fn mul_row(&mut self, x: &Self::Val, r: &Self::Val) -> Self::Val;
    fn sqrt(&mut self, x: &Self::Val) -> Self::Val;
    /// Elementwise `cos x`.
    fn cos(&mut self, x: &Self::Val) -> Self::Val;
    /// Elementwise `sin x`.
    fn sin(&mut self, x: &Self::Val) -> Self::Val;
    /// Elementwise `ln(max(x, 1e-12))`.
    fn ln(&mut self, x: &Self::Val) -> Self::Val;
    fn exp_neg_clamp(&mut self, x: &Self::Val, lo: f32, hi: f32) -> Self::Val;
    fn vcat(&mut self, parts: &[Self::Val]) -> Self::Val;
    fn repeat_rows(&mut self, x: &Self::Val, times: usize) -> Self::Val;
    fn sigmoid(&mut self, x: &Self::Val) -> Self::Val;
    fn softplus(&mut self, x: &Self::Val) -> Self::Val;
    fn layer_norm(&mut self, x: &Self::Val, scale: &Self::Val, bias: &Self::Val, eps: f32) -> Self::Val;
    fn rms_norm(&mut self, x: &Self::Val, scale: &Self::Val, eps: f32) -> Self::Val;
    fn add_scalar(&mut self, x: &Self::Val, s: f32) -> Self::Val;
    fn recip(&mut self, x: &Self::Val) -> Self::Val;
    /// Contiguous rows `[start, start+rows)` of `x`.
    fn slice_rows(&mut self, x: &Self::Val, start: usize, rows: usize) -> Self::Val;
    /// Reinterpret with a new `[rows, cols]` (data unchanged).
    fn reshape(&mut self, x: &Self::Val, rows: usize, cols: usize) -> Self::Val;
    fn hcat(&mut self, a: &Self::Val, b: &Self::Val) -> Self::Val;
    fn slice_cols(&mut self, x: &Self::Val, start: usize, len: usize) -> Self::Val;
    /// `x · s` with `s` a `[1,1]` value that carries gradient.
    fn scale_by(&mut self, x: &Self::Val, s: &Self::Val) -> Self::Val;
    /// Read a value out (copy). Lets diagnostics inspect the real forward on
    /// either backend.
    fn to_tensor(&self, x: &Self::Val) -> Tensor;
}

/// Eager backend: computes values immediately (inference). Reuses `backend::ops`
/// for GEMM; the rest are elementwise.
pub struct Eager;

impl Ops for Eager {
    type Val = Tensor;
    fn constant(&mut self, t: Tensor) -> Tensor {
        t
    }
    fn matmul(&mut self, a: &Tensor, b: &Tensor) -> Tensor {
        let (n, k, m) = (a.rows, a.cols, b.cols);
        let mut out = vec![0.0f32; n * m];
        dops::matmul_nn(&a.data, &b.data, &mut out, None, n, k, m).expect("matmul_nn");
        owned(out, n, m)
    }
    fn bias_add(&mut self, x: &Tensor, b: &Tensor) -> Tensor {
        let (n, m) = (x.rows, x.cols);
        let mut d = x.data.clone();
        for row in 0..n {
            for j in 0..m {
                d[row * m + j] += b.data[j];
            }
        }
        owned(d, n, m)
    }
    fn add(&mut self, a: &Tensor, b: &Tensor) -> Tensor {
        owned(a.data.iter().zip(&b.data).map(|(x, y)| x + y).collect(), a.rows, a.cols)
    }
    fn sub(&mut self, a: &Tensor, b: &Tensor) -> Tensor {
        owned(a.data.iter().zip(&b.data).map(|(x, y)| x - y).collect(), a.rows, a.cols)
    }
    fn mul(&mut self, a: &Tensor, b: &Tensor) -> Tensor {
        owned(a.data.iter().zip(&b.data).map(|(x, y)| x * y).collect(), a.rows, a.cols)
    }
    fn scalar_mul(&mut self, a: &Tensor, s: f32) -> Tensor {
        owned(a.data.iter().map(|x| x * s).collect(), a.rows, a.cols)
    }
    fn minimum(&mut self, a: &Tensor, b: &Tensor) -> Tensor {
        assert_eq!((a.rows, a.cols), (b.rows, b.cols), "minimum shape mismatch");
        owned(a.data.iter().zip(&b.data).map(|(x, y)| x.min(*y)).collect(), a.rows, a.cols)
    }
    fn clamp(&mut self, x: &Tensor, lo: f32, hi: f32) -> Tensor {
        owned(x.data.iter().map(|&v| v.clamp(lo, hi)).collect(), x.rows, x.cols)
    }
    fn gelu(&mut self, a: &Tensor) -> Tensor {
        owned(a.data.iter().map(|&x| gelu_scalar(x)).collect(), a.rows, a.cols)
    }
    fn relu(&mut self, a: &Tensor) -> Tensor {
        owned(a.data.iter().map(|&x| x.max(0.0)).collect(), a.rows, a.cols)
    }
    fn sum(&mut self, a: &Tensor) -> Tensor {
        owned(vec![a.data.iter().sum()], 1, 1)
    }
    fn shape(&self, a: &Tensor) -> (usize, usize) { (a.rows, a.cols) }
    fn linear(&mut self, x: &Tensor, w: &Tensor, b: Option<&Tensor>) -> Tensor { k::linear(x, w, b) }
    fn softmax_rows(&mut self, x: &Tensor) -> Tensor { k::softmax_rows(x) }
    fn log_softmax_rows(&mut self, x: &Tensor) -> Tensor { k::log_softmax_rows(x) }
    fn bmm(&mut self, a: &Tensor, b: &Tensor, e: usize, n: usize, kk: usize, m: usize, tb: bool) -> Tensor {
        k::bmm(a, b, e, n, kk, m, tb)
    }
    fn permute4(&mut self, x: &Tensor, dims: [usize; 4], perm: [usize; 4]) -> Tensor { k::permute4(x, dims, perm) }
    fn gather_cols(&mut self, x: &Tensor, idx: &[usize]) -> Tensor { k::gather_cols(x, idx) }
    fn grouped_linear(&mut self, x: &Tensor, w: &Tensor, b: &Tensor, g: usize, ki: usize, ko: usize) -> Tensor {
        k::grouped_linear(x, w, b, g, ki, ko)
    }
    fn grouped_glu(&mut self, x: &Tensor, g: usize, h: usize) -> Tensor { k::grouped_glu(x, g, h) }
    fn mul_row(&mut self, x: &Tensor, r: &Tensor) -> Tensor { k::mul_row(x, r) }
    fn sqrt(&mut self, x: &Tensor) -> Tensor { k::sqrt(x) }
    fn cos(&mut self, x: &Tensor) -> Tensor { owned(x.data.iter().map(|v| v.cos()).collect(), x.rows, x.cols) }
    fn sin(&mut self, x: &Tensor) -> Tensor { owned(x.data.iter().map(|v| v.sin()).collect(), x.rows, x.cols) }
    fn ln(&mut self, x: &Tensor) -> Tensor { owned(x.data.iter().map(|v| v.max(1e-12).ln()).collect(), x.rows, x.cols) }
    fn exp_neg_clamp(&mut self, x: &Tensor, lo: f32, hi: f32) -> Tensor { k::exp_neg_clamp(x, lo, hi) }
    fn vcat(&mut self, parts: &[Tensor]) -> Tensor {
        let refs: Vec<&Tensor> = parts.iter().collect();
        k::vcat(&refs)
    }
    fn repeat_rows(&mut self, x: &Tensor, times: usize) -> Tensor { k::repeat_rows(x, times) }
    fn sigmoid(&mut self, x: &Tensor) -> Tensor { k::sigmoid(x) }
    fn softplus(&mut self, x: &Tensor) -> Tensor { k::softplus(x) }
    fn layer_norm(&mut self, x: &Tensor, scale: &Tensor, bias: &Tensor, eps: f32) -> Tensor {
        k::layer_norm(x, scale, bias, eps)
    }
    fn rms_norm(&mut self, x: &Tensor, scale: &Tensor, eps: f32) -> Tensor { k::rms_norm(x, scale, eps) }
    fn add_scalar(&mut self, x: &Tensor, s: f32) -> Tensor {
        owned(x.data.iter().map(|v| v + s).collect(), x.rows, x.cols)
    }
    fn recip(&mut self, x: &Tensor) -> Tensor {
        owned(x.data.iter().map(|v| 1.0 / v).collect(), x.rows, x.cols)
    }
    fn slice_rows(&mut self, x: &Tensor, start: usize, rows: usize) -> Tensor {
        let c = x.cols;
        owned(x.data[start * c..(start + rows) * c].to_vec(), rows, c)
    }
    fn reshape(&mut self, x: &Tensor, rows: usize, cols: usize) -> Tensor {
        assert_eq!(x.data.len(), rows * cols, "reshape size");
        owned(x.data.clone(), rows, cols)
    }
    fn hcat(&mut self, a: &Tensor, b: &Tensor) -> Tensor {
        let (n, ca, cb) = (a.rows, a.cols, b.cols);
        assert_eq!(b.rows, n, "hcat row mismatch");
        let mut d = Vec::with_capacity(n * (ca + cb));
        for r in 0..n {
            d.extend_from_slice(&a.data[r * ca..(r + 1) * ca]);
            d.extend_from_slice(&b.data[r * cb..(r + 1) * cb]);
        }
        owned(d, n, ca + cb)
    }
    fn slice_cols(&mut self, x: &Tensor, start: usize, len: usize) -> Tensor { k::slice_cols(x, start, len) }
    fn scale_by(&mut self, x: &Tensor, s: &Tensor) -> Tensor {
        assert_eq!(s.data.len(), 1, "scale_by: scalar must be [1,1]");
        owned(x.data.iter().map(|v| v * s.data[0]).collect(), x.rows, x.cols)
    }
    fn to_tensor(&self, x: &Tensor) -> Tensor { x.clone() }
}

/// Tape backend: records each op (training). Delegates to the tape's builder
/// methods, so the value math lives in exactly one place per op.
impl Ops for Tape {
    type Val = Var;
    fn constant(&mut self, t: Tensor) -> Var {
        self.leaf(t)
    }
    fn matmul(&mut self, a: &Var, b: &Var) -> Var {
        Tape::matmul(self, *a, *b)
    }
    fn bias_add(&mut self, x: &Var, b: &Var) -> Var {
        Tape::bias_add(self, *x, *b)
    }
    fn add(&mut self, a: &Var, b: &Var) -> Var {
        Tape::add(self, *a, *b)
    }
    fn sub(&mut self, a: &Var, b: &Var) -> Var {
        Tape::sub(self, *a, *b)
    }
    fn mul(&mut self, a: &Var, b: &Var) -> Var {
        Tape::mul(self, *a, *b)
    }
    fn scalar_mul(&mut self, a: &Var, s: f32) -> Var {
        Tape::scalar_mul(self, *a, s)
    }
    fn minimum(&mut self, a: &Var, b: &Var) -> Var {
        Tape::minimum(self, *a, *b)
    }
    fn clamp(&mut self, x: &Var, lo: f32, hi: f32) -> Var {
        Tape::clamp(self, *x, lo, hi)
    }
    fn gelu(&mut self, a: &Var) -> Var {
        Tape::gelu(self, *a)
    }
    fn relu(&mut self, a: &Var) -> Var {
        Tape::relu(self, *a)
    }
    fn sum(&mut self, a: &Var) -> Var {
        Tape::sum(self, *a)
    }
    fn shape(&self, a: &Var) -> (usize, usize) { (self.vals[a.0].rows, self.vals[a.0].cols) }
    fn linear(&mut self, x: &Var, w: &Var, b: Option<&Var>) -> Var { Tape::linear(self, *x, *w, b.copied()) }
    fn softmax_rows(&mut self, x: &Var) -> Var { Tape::softmax_rows(self, *x) }
    fn log_softmax_rows(&mut self, x: &Var) -> Var { Tape::log_softmax_rows(self, *x) }
    fn bmm(&mut self, a: &Var, b: &Var, e: usize, n: usize, kk: usize, m: usize, tb: bool) -> Var {
        Tape::bmm(self, *a, *b, e, n, kk, m, tb)
    }
    fn permute4(&mut self, x: &Var, dims: [usize; 4], perm: [usize; 4]) -> Var { Tape::permute4(self, *x, dims, perm) }
    fn gather_cols(&mut self, x: &Var, idx: &[usize]) -> Var { Tape::gather_cols(self, *x, idx.to_vec()) }
    fn grouped_linear(&mut self, x: &Var, w: &Var, b: &Var, g: usize, ki: usize, ko: usize) -> Var {
        Tape::grouped_linear(self, *x, *w, *b, g, ki, ko)
    }
    fn grouped_glu(&mut self, x: &Var, g: usize, h: usize) -> Var { Tape::grouped_glu(self, *x, g, h) }
    fn mul_row(&mut self, x: &Var, r: &Var) -> Var { Tape::mul_row(self, *x, *r) }
    fn sqrt(&mut self, x: &Var) -> Var { Tape::sqrt(self, *x) }
    fn cos(&mut self, x: &Var) -> Var { Tape::cos(self, *x) }
    fn sin(&mut self, x: &Var) -> Var { Tape::sin(self, *x) }
    fn ln(&mut self, x: &Var) -> Var { Tape::ln(self, *x) }
    fn exp_neg_clamp(&mut self, x: &Var, lo: f32, hi: f32) -> Var { Tape::exp_neg_clamp(self, *x, lo, hi) }
    fn vcat(&mut self, parts: &[Var]) -> Var { Tape::vcat(self, parts) }
    fn repeat_rows(&mut self, x: &Var, times: usize) -> Var { Tape::repeat_rows(self, *x, times) }
    fn sigmoid(&mut self, x: &Var) -> Var { Tape::sigmoid(self, *x) }
    fn softplus(&mut self, x: &Var) -> Var { Tape::softplus(self, *x) }
    fn layer_norm(&mut self, x: &Var, scale: &Var, bias: &Var, eps: f32) -> Var {
        Tape::layer_norm(self, *x, *scale, *bias, eps)
    }
    fn rms_norm(&mut self, x: &Var, scale: &Var, eps: f32) -> Var { Tape::rms_norm(self, *x, *scale, eps) }
    fn add_scalar(&mut self, x: &Var, s: f32) -> Var { Tape::add_scalar(self, *x, s) }
    fn recip(&mut self, x: &Var) -> Var { Tape::recip(self, *x) }
    fn slice_rows(&mut self, x: &Var, start: usize, rows: usize) -> Var {
        let c = self.vals[x.0].cols;
        Tape::slice_reshape(self, *x, start * c, rows, c)
    }
    fn reshape(&mut self, x: &Var, rows: usize, cols: usize) -> Var { Tape::reshape(self, *x, rows, cols) }
    fn hcat(&mut self, a: &Var, b: &Var) -> Var { Tape::hcat(self, *a, *b) }
    fn slice_cols(&mut self, x: &Var, start: usize, len: usize) -> Var { Tape::slice_cols(self, *x, start, len) }
    fn scale_by(&mut self, x: &Var, s: &Var) -> Var { Tape::broadcast_scalar_mul(self, *x, *s) }
    fn to_tensor(&self, x: &Var) -> Tensor { self.vals[x.0].clone() }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grad_check;

    #[test]
    fn ln_eager_tape_and_fd() {
        let data = vec![0.15f32, 0.5, 1.0, 2.3, 4.7, 0.02];
        let x = Tensor::from_slice(&data, 2, 3);
        let mut ea = Eager;
        let ye = ea.ln(&x);

        let mut t = Tape::new();
        let vx = t.leaf(x.clone());
        let vy = Ops::ln(&mut t, &vx);
        assert_eq!(ye.data, t.val(vy).data);

        let w = vec![0.7f32, -1.2, 0.4, 1.5, -0.3, 0.9];
        let wt = t.leaf(Tensor::from_slice(&w, 2, 3));
        let prod = t.mul(vy, wt);
        let loss = t.sum(prod);
        let grads = t.backward(loss);
        let ana = &grads.get(vx).data;

        let max_d = grad_check(
            &data,
            ana,
            |xs| {
                xs.iter().zip(&w).map(|(a, b)| a.max(1e-12).ln() * b).sum()
            },
            1e-3,
        );
        assert!(max_d < 5e-2, "ln FD max diff too large: {max_d}");
    }
}
