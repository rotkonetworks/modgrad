//! Differentiable fixed points via the implicit function theorem (IFT).
//!
//! A learned unrolled optimizer (Sheaf-ADMM, VIN value iteration, a DEQ layer)
//! computes `z* = F(z*, θ)` — the output is a *fixed point* of a map `F`. The
//! naive way to get `dL/dθ` is to unroll the K sweeps onto the tape and BPTT
//! through all of them: O(K) memory, and the gradient is only as good as the
//! truncation. The IFT gives the exact gradient of the fixed point while
//! recording **one** application of `F`, independent of how many sweeps the
//! forward solve took — O(1) memory in K.
//!
//! Differentiating `z* = F(z*, θ)`:
//! ```text
//!   (I - ∂F/∂z) · dz*/dθ = ∂F/∂θ         (implicit function theorem)
//!   dL/dθ = ∂L/∂θ + v ᵀ ∂F/∂θ ,  where  v = (I - Jᵀ)⁻¹ ḡ ,  ḡ = ∂L/∂z*, J = ∂F/∂z
//! ```
//! We never form `J`. `v` is found by the Neumann iteration `v ← ḡ + Jᵀv`
//! (converges **iff** `F` is a contraction at `z*`, i.e. `‖J‖ < 1`), and each
//! `Jᵀv` / `∂F/∂θ ᵀ v` is one seeded reverse pass of a single `F` application
//! (`Tape::backward_seeded`). So the Neumann solve surfaces contractivity as a
//! live, testable condition — exactly the property a K-fixed unrolled readout
//! may *lack*, which is why this primitive is the honest keystone: it works when
//! the forward map really converges, and visibly fails to converge otherwise.

use crate::tape::{Tape, Var};
use crate::tensor::Tensor;

/// Stopping controls for the two solves (forward fixed-point, backward Neumann).
#[derive(Clone, Copy)]
pub struct FixedPointOpts {
    /// Max forward iterations of `z ← F(z)` to locate `z*`.
    pub max_fwd: usize,
    /// Forward stop tolerance on `‖z_{n+1} − z_n‖`.
    pub fwd_tol: f32,
    /// Max Neumann iterations of `v ← ḡ + Jᵀv`.
    pub max_bwd: usize,
    /// Backward stop tolerance on `‖v_{n+1} − v_n‖`.
    pub bwd_tol: f32,
}
impl Default for FixedPointOpts {
    fn default() -> Self {
        FixedPointOpts { max_fwd: 500, fwd_tol: 1e-7, max_bwd: 500, bwd_tol: 1e-8 }
    }
}

/// Loss, exact fixed-point gradient, and convergence diagnostics.
pub struct FixedPointResult {
    pub loss: f32,
    /// `dL/dθ`, one tensor per entry of `params` (direct + implicit paths summed).
    pub param_grads: Vec<Tensor>,
    /// The located fixed point `z*`.
    pub z_star: Tensor,
    pub fwd_iters: usize,
    pub bwd_iters: usize,
    /// Final forward residual `‖Δz‖` — small ⇒ a real fixed point was found.
    pub fwd_resid: f32,
    /// Final Neumann residual `‖Δv‖` — small ⇒ `F` is contractive at `z*`.
    pub bwd_resid: f32,
}

fn diff_norm(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| { let d = (x - y) as f64; d * d }).sum::<f64>().sqrt() as f32
}

/// One value-only application `F(z, θ)` on a throwaway tape (the tape is dropped
/// on return, so the forward solve's peak memory is a single application).
fn apply_value<Fmap>(map: &Fmap, params: &[Tensor], z: &Tensor) -> Tensor
where
    Fmap: Fn(&mut Tape, Var, &[Var]) -> Var,
{
    let mut tape = Tape::new();
    let zv = tape.leaf(z.clone());
    let pv: Vec<Var> = params.iter().map(|t| tape.leaf(t.clone())).collect();
    let y = map(&mut tape, zv, &pv);
    tape.val(y).clone()
}

/// `Jᵀ v` — the vector-Jacobian product of one `F` application w.r.t. `z` at
/// `z*`, seeded with `v`. One recorded application, one seeded reverse pass.
fn jt_v<Fmap>(map: &Fmap, params: &[Tensor], z_star: &Tensor, v: &[f32]) -> Vec<f32>
where
    Fmap: Fn(&mut Tape, Var, &[Var]) -> Var,
{
    let mut tape = Tape::new();
    let zv = tape.leaf(z_star.clone());
    let pv: Vec<Var> = params.iter().map(|t| tape.leaf(t.clone())).collect();
    let y = map(&mut tape, zv, &pv);
    let grads = tape.backward_seeded(y, v);
    grads.get(zv).data.clone()
}

/// Differentiate a scalar loss through the fixed point `z* = F(z*, θ)`.
///
/// - `map`   builds one application `F(z, θ)` on the tape (must preserve `z`'s
///           shape — it maps `z → z`). Called many times, so `Fn`.
/// - `loss_fn` builds the scalar loss `L(z*, θ)` (`θ` may appear directly — the
///           "direct" `∂L/∂θ` path is handled alongside the implicit one).
///
/// Returns the loss, `dL/dθ`, `z*`, and convergence diagnostics. The gradient is
/// exact at the fixed point regardless of how the forward solve was run.
pub fn value_and_grad_fixed_point<Fmap, Floss>(
    params: &[Tensor],
    z0: Tensor,
    map: Fmap,
    loss_fn: Floss,
    opts: &FixedPointOpts,
) -> FixedPointResult
where
    Fmap: Fn(&mut Tape, Var, &[Var]) -> Var,
    Floss: FnOnce(&mut Tape, Var, &[Var]) -> Var,
{
    // ── 1. forward: iterate F to the fixed point z* (peak memory = one apply) ──
    let mut z = z0;
    let mut fwd_iters = 0;
    let mut fwd_resid = f32::INFINITY;
    for it in 0..opts.max_fwd {
        let zn = apply_value(&map, params, &z);
        fwd_resid = diff_norm(&zn.data, &z.data);
        z = zn;
        fwd_iters = it + 1;
        if fwd_resid < opts.fwd_tol {
            break;
        }
    }
    let z_star = z;

    // ── 2. downstream: ḡ = ∂L/∂z*  and the direct ∂L/∂θ (θ inside the loss) ──
    let mut tape = Tape::new();
    let zv = tape.leaf(z_star.clone());
    let pv: Vec<Var> = params.iter().map(|t| tape.leaf(t.clone())).collect();
    let loss = loss_fn(&mut tape, zv, &pv);
    let loss_val = tape.val(loss).data[0];
    let grads = tape.backward(loss);
    let gbar = grads.get(zv).data.clone();
    let mut param_grads: Vec<Tensor> = pv.iter().map(|v| grads.get(*v).clone()).collect();

    // ── 3. Neumann solve v = ḡ + Jᵀv  ⇔  v = (I − Jᵀ)⁻¹ ḡ  (needs ‖J‖ < 1) ──
    let mut v = gbar.clone();
    let mut bwd_iters = 0;
    let mut bwd_resid = f32::INFINITY;
    for it in 0..opts.max_bwd {
        let jtv = jt_v(&map, params, &z_star, &v);
        let vn: Vec<f32> = gbar.iter().zip(&jtv).map(|(g, j)| g + j).collect();
        bwd_resid = diff_norm(&vn, &v);
        v = vn;
        bwd_iters = it + 1;
        if bwd_resid < opts.bwd_tol {
            break;
        }
    }

    // ── 4. implicit param grad: (∂F/∂θ)ᵀ v, added onto the direct path ──
    let mut tape = Tape::new();
    let zv = tape.leaf(z_star.clone());
    let pv: Vec<Var> = params.iter().map(|t| tape.leaf(t.clone())).collect();
    let y = map(&mut tape, zv, &pv);
    let grads = tape.backward_seeded(y, &v);
    for (j, pvj) in pv.iter().enumerate() {
        let gj = grads.get(*pvj);
        for k in 0..param_grads[j].data.len() {
            param_grads[j].data[k] += gj.data[k];
        }
    }

    FixedPointResult { loss: loss_val, param_grads, z_star, fwd_iters, bwd_iters, fwd_resid, bwd_resid }
}
