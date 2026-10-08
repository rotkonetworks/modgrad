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
    fn gelu(&mut self, a: &Self::Val) -> Self::Val;
    fn relu(&mut self, a: &Self::Val) -> Self::Val;
    fn sum(&mut self, a: &Self::Val) -> Self::Val;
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
    fn gelu(&mut self, a: &Tensor) -> Tensor {
        owned(a.data.iter().map(|&x| gelu_scalar(x)).collect(), a.rows, a.cols)
    }
    fn relu(&mut self, a: &Tensor) -> Tensor {
        owned(a.data.iter().map(|&x| x.max(0.0)).collect(), a.rows, a.cols)
    }
    fn sum(&mut self, a: &Tensor) -> Tensor {
        owned(vec![a.data.iter().sum()], 1, 1)
    }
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
    fn gelu(&mut self, a: &Var) -> Var {
        Tape::gelu(self, *a)
    }
    fn relu(&mut self, a: &Var) -> Var {
        Tape::relu(self, *a)
    }
    fn sum(&mut self, a: &Var) -> Var {
        Tape::sum(self, *a)
    }
}
