//! Functional transforms — the JAX-like surface: `grad` / `value_and_grad`.
//!
//! You write a *pure function* of parameters (and inputs) that builds a scalar
//! loss on an explicitly-threaded tape and returns its node; the transform runs
//! the reverse pass and returns the gradients w.r.t. the parameters.
//!
//! Lock-free by construction: the tape is a **local owned value**, threaded to
//! the closure as `&mut Tape` (a compile-time-checked borrow, zero runtime cost)
//! — no shared/global tape, no `RefCell`, no interior mutability. The graph is
//! data (`Vec<Node>`); `backward` is the runtime that walks it. This mirrors
//! modgrad's `State`-threading and `Vjp`/composition-as-data design.

use crate::tape::{Tape, Var};
use crate::tensor::Tensor;

/// Trace `f(tape, params, inputs) -> loss` and return `(loss, d loss / d params)`.
/// `params` and `inputs` are lifted to tape leaves; only `params` gradients are
/// returned (inputs are constants, JAX `argnums=0`).
pub fn value_and_grad<F>(params: &[Tensor], inputs: &[Tensor], f: F) -> (f32, Vec<Tensor>)
where
    F: FnOnce(&mut Tape, &[Var], &[Var]) -> Var,
{
    let mut tape = Tape::new();
    let pv: Vec<Var> = params.iter().map(|t| tape.leaf(t.clone())).collect();
    let iv: Vec<Var> = inputs.iter().map(|t| tape.leaf(t.clone())).collect();
    let loss = f(&mut tape, &pv, &iv);
    let loss_val = tape.val(loss).data[0];
    let grads = tape.backward(loss);
    let pgrads = pv.iter().map(|v| grads.get(*v).clone()).collect();
    (loss_val, pgrads)
}

/// `grad(f)` — gradients of a scalar-valued function w.r.t. its parameters.
pub fn grad<F>(params: &[Tensor], inputs: &[Tensor], f: F) -> Vec<Tensor>
where
    F: FnOnce(&mut Tape, &[Var], &[Var]) -> Var,
{
    value_and_grad(params, inputs, f).1
}
