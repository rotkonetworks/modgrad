//! Finite-difference gradchecks for the Sheaf-ADMM–specific primitives:
//! softplus (ρ), soft-threshold (L1 prox / z-update), and the row-wise norms.
//! These are the ops the forward pass adds on top of the core matmul/elementwise
//! set; the structured Laplacian/CG is then just unrolled loops over these.

use modgrad_autograd::{Tape, Tensor, Var, grad_check, value_and_grad};

fn sample(n: usize, salt: usize) -> Vec<f32> {
    (0..n).map(|i| (((i * 37 + salt) % 23) as f32 - 11.0) * 0.13).collect()
}

#[test]
fn softplus_grad() {
    let x = Tensor::from_slice(&sample(12, 1), 3, 4);
    let params = vec![x.clone()];
    let f = |t: &mut Tape, p: &[Var], _i: &[Var]| -> Var {
        let s = t.softplus(p[0]);
        t.sum(s)
    };
    let (_, g) = value_and_grad(&params, &[], f);
    let d = grad_check(&x.data, &g[0].data, |xd| {
        value_and_grad(&[Tensor::from_slice(xd, 3, 4)], &[], f).0
    }, 1e-3);
    println!("softplus d={d:.2e}");
    assert!(d < 2e-3, "softplus grad {d:.2e}");
}

#[test]
fn soft_threshold_grad() {
    // keep samples away from the ±thr kinks so finite-diff is valid
    let x = Tensor::from_slice(&sample(12, 5), 3, 4);
    let thr = 0.2f32;
    let params = vec![x.clone()];
    let f = move |t: &mut Tape, p: &[Var], _i: &[Var]| -> Var {
        let s = t.soft_threshold(p[0], thr);
        // weight it so the loss isn't just a straight sum (nontrivial cotangent)
        let sq = t.mul(s, s);
        t.sum(sq)
    };
    let (_, g) = value_and_grad(&params, &[], f);
    let d = grad_check(&x.data, &g[0].data, |xd| {
        value_and_grad(&[Tensor::from_slice(xd, 3, 4)], &[], f).0
    }, 1e-3);
    println!("soft_threshold d={d:.2e}");
    assert!(d < 3e-3, "soft_threshold grad {d:.2e}");
}

#[test]
fn rms_norm_grad() {
    let (n, d) = (3usize, 5);
    let x = Tensor::from_slice(&sample(n * d, 3), n, d);
    let scale = Tensor::from_slice(&sample(d, 9).iter().map(|v| v + 1.0).collect::<Vec<_>>(), 1, d);
    let params = vec![x.clone(), scale.clone()];
    let f = |t: &mut Tape, p: &[Var], _i: &[Var]| -> Var {
        let y = t.rms_norm(p[0], p[1], 1e-6);
        let sq = t.mul(y, y);
        t.sum(sq)
    };
    let (_, g) = value_and_grad(&params, &[], f);
    let dx = grad_check(&x.data, &g[0].data, |xd| {
        value_and_grad(&[Tensor::from_slice(xd, n, d), scale.clone()], &[], f).0
    }, 1e-3);
    let ds = grad_check(&scale.data, &g[1].data, |sd| {
        value_and_grad(&[x.clone(), Tensor::from_slice(sd, 1, d)], &[], f).0
    }, 1e-3);
    println!("rms_norm  dx={dx:.2e} dscale={ds:.2e}");
    assert!(dx < 3e-3 && ds < 3e-3, "rms_norm grad dx={dx:.2e} ds={ds:.2e}");
}

#[test]
fn layer_norm_grad() {
    let (n, d) = (3usize, 5);
    let x = Tensor::from_slice(&sample(n * d, 7), n, d);
    let scale = Tensor::from_slice(&sample(d, 2).iter().map(|v| v + 1.0).collect::<Vec<_>>(), 1, d);
    let bias = Tensor::from_slice(&sample(d, 8), 1, d);
    // a fixed, non-uniform cotangent via  loss = sum(layer_norm(x) * w):
    let w = Tensor::from_slice(&sample(n * d, 4), n, d);
    let params = vec![x.clone(), scale.clone(), bias.clone()];
    let inputs = vec![w.clone()];
    let f = |t: &mut Tape, p: &[Var], i: &[Var]| -> Var {
        let y = t.layer_norm(p[0], p[1], p[2], 1e-6);
        let wy = t.mul(y, i[0]);
        t.sum(wy)
    };
    let (_, g) = value_and_grad(&params, &inputs, f);
    let dx = grad_check(&x.data, &g[0].data, |xd| {
        value_and_grad(&[Tensor::from_slice(xd, n, d), scale.clone(), bias.clone()], &inputs, f).0
    }, 1e-3);
    let ds = grad_check(&scale.data, &g[1].data, |sd| {
        value_and_grad(&[x.clone(), Tensor::from_slice(sd, 1, d), bias.clone()], &inputs, f).0
    }, 1e-3);
    let db = grad_check(&bias.data, &g[2].data, |bd| {
        value_and_grad(&[x.clone(), scale.clone(), Tensor::from_slice(bd, 1, d)], &inputs, f).0
    }, 1e-3);
    println!("layer_norm dx={dx:.2e} dscale={ds:.2e} dbias={db:.2e}");
    // dx runs through the mean/var reduction (subtractive cancellation) — its f32
    // central-difference floor is ~2e-3; scale/bias share the same backward and pin
    // tight, confirming the formula.
    assert!(dx < 3e-3 && ds < 2e-3 && db < 2e-3, "layer_norm grad");
}
