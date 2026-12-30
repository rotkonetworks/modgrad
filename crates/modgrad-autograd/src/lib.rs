//! `modgrad-autograd` — a small, native reverse-mode autodiff tape.
//!
//! Define-then-run (Wengert list): each op computes its forward value AND records
//! a node; `backward` walks the tape in reverse, accumulating cotangents into
//! per-node gradient buffers. Every activation is retained (no separate cache),
//! so backward reads the forward values directly.
//!
//! Design goals (see the modgrad gradient-engine plan):
//! - CPU / wasm-first, no heap-boxed closures (enum-dispatched nodes).
//! - Differentiates through unrolled Rust loops for free (BPTT, ADMM sweeps).
//! - Kernels stay swappable — the M1+ path lowers these to `modgrad-device`
//!   `*_backward` ops; this M0 core is self-contained for validation.
//!
//! Invariant: an op pushes exactly one value and one node, so a `Var`'s id is
//! both its value index and its node index, and every input id is strictly less
//! than its consumer's id (topological by construction).

mod fixed_point;
pub mod kernels;
mod ops_seq;
mod numeric;
mod ops;
mod tape;
mod tensor;
mod transform;

#[cfg(all(feature = "rocm", not(target_arch = "wasm32")))]
pub mod gpu;

pub use fixed_point::{value_and_grad_fixed_point, FixedPointOpts, FixedPointResult};
pub use numeric::{Eager, Ops};
pub use tape::{Grads, Node, Tape, Var};
pub use tensor::Tensor;
pub use transform::{grad, value_and_grad};

#[cfg(all(feature = "rocm", not(target_arch = "wasm32")))]
pub use gpu::{DevBuf, DevIdxBuf, GpuGradBuf, GpuParamSlab, GpuTensor, RocmCtx, RocmEager, RocmTape};

/// Central finite-difference gradient check: perturbs each entry of `x` and
/// compares the numeric gradient of `loss(x)` to `analytic`. Returns the max
/// absolute difference. `loss` must be a pure function of the passed slice.
pub fn grad_check<F: Fn(&[f32]) -> f32>(x: &[f32], analytic: &[f32], loss: F, eps: f32) -> f32 {
    let mut max_d = 0.0f32;
    let mut xv = x.to_vec();
    for i in 0..xv.len() {
        let orig = xv[i];
        xv[i] = orig + eps;
        let lp = loss(&xv);
        xv[i] = orig - eps;
        let lm = loss(&xv);
        xv[i] = orig;
        let num = (lp - lm) / (2.0 * eps);
        max_d = max_d.max((num - analytic[i]).abs());
    }
    max_d
}
