//! Gradchecks for the x-update / CG primitives: minimum (upper clamp), recip
//! (division), add_scalar, and broadcast_scalar_mul with a *data-dependent* scalar
//! — the last is what lets an unrolled conjugate-gradient solve (α,β computed from
//! dot products) backprop end to end.

use modgrad_autograd::{Tape, Tensor, Var, grad_check, value_and_grad};

fn sample(n: usize, salt: usize) -> Vec<f32> {
    (0..n).map(|i| (((i * 43 + salt) % 17) as f32 - 8.0) * 0.12).collect()
}

#[test]
fn minimum_grad() {
    let (n, d) = (3usize, 4);
    let a = Tensor::from_slice(&sample(n * d, 1), n, d);
    let b = Tensor::from_slice(&sample(n * d, 9), n, d);
    let params = vec![a.clone(), b.clone()];
    let f = |t: &mut Tape, p: &[Var], _i: &[Var]| -> Var {
        let m = t.minimum(p[0], p[1]);
        let sq = t.mul(m, m);
        t.sum(sq)
    };
    let (_, g) = value_and_grad(&params, &[], f);
    let da = grad_check(&a.data, &g[0].data, |ad| value_and_grad(&[Tensor::from_slice(ad, n, d), b.clone()], &[], f).0, 1e-3);
    let db = grad_check(&b.data, &g[1].data, |bd| value_and_grad(&[a.clone(), Tensor::from_slice(bd, n, d)], &[], f).0, 1e-3);
    println!("minimum da={da:.2e} db={db:.2e}");
    assert!(da < 2e-3 && db < 2e-3, "minimum grad");
}

#[test]
fn recip_grad() {
    // keep away from 0
    let x: Vec<f32> = sample(12, 3).iter().map(|v| v + 2.0).collect();
    let x = Tensor::from_slice(&x, 3, 4);
    let params = vec![x.clone()];
    let f = |t: &mut Tape, p: &[Var], _i: &[Var]| -> Var {
        let r = t.recip(p[0]);
        t.sum(r)
    };
    let (_, g) = value_and_grad(&params, &[], f);
    let d = grad_check(&x.data, &g[0].data, |xd| value_and_grad(&[Tensor::from_slice(xd, 3, 4)], &[], f).0, 1e-3);
    println!("recip d={d:.2e}");
    assert!(d < 2e-3, "recip grad {d:.2e}");
}

// A miniature CG-style step: alpha = <r,r> / <p,p>, x' = x + alpha*p, all scalars
// data-dependent. Exercises broadcast_scalar_mul + recip + add_scalar together.
fn cg_step(t: &mut Tape, p: &[Var], _i: &[Var]) -> Var {
    let (x, pv, r) = (p[0], p[1], p[2]);
    let rr = { let m = t.mul(r, r); t.sum(m) };      // <r,r>  [1,1]
    let pp = { let m = t.mul(pv, pv); t.sum(m) };     // <p,p>  [1,1]
    let denom = t.add_scalar(pp, 1e-6);
    let inv = t.recip(denom);
    let alpha = t.mul(rr, inv);                        // scalar [1,1]
    let step = t.broadcast_scalar_mul(pv, alpha);      // alpha * p
    let xn = t.add(x, step);
    let sq = t.mul(xn, xn);
    t.sum(sq)
}

#[test]
fn broadcast_scalar_mul_cg_grad() {
    let (n, d) = (3usize, 3);
    let x = Tensor::from_slice(&sample(n * d, 2), n, d);
    let pv = Tensor::from_slice(&sample(n * d, 5), n, d);
    let r = Tensor::from_slice(&sample(n * d, 8), n, d);
    let params = vec![x.clone(), pv.clone(), r.clone()];
    let (_, g) = value_and_grad(&params, &[], cg_step);
    let dx = grad_check(&x.data, &g[0].data, |v| value_and_grad(&[Tensor::from_slice(v, n, d), pv.clone(), r.clone()], &[], cg_step).0, 1e-3);
    let dp = grad_check(&pv.data, &g[1].data, |v| value_and_grad(&[x.clone(), Tensor::from_slice(v, n, d), r.clone()], &[], cg_step).0, 1e-3);
    let dr = grad_check(&r.data, &g[2].data, |v| value_and_grad(&[x.clone(), pv.clone(), Tensor::from_slice(v, n, d)], &[], cg_step).0, 1e-3);
    println!("cg_step dx={dx:.2e} dp={dp:.2e} dr={dr:.2e}");
    assert!(dx < 3e-3 && dp < 3e-3 && dr < 3e-3, "cg_step grad dx={dx:.2e} dp={dp:.2e} dr={dr:.2e}");
}
