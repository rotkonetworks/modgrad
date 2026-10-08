//! Gradchecks for the batched Laplacian primitives: bmv_mm (per-edge matrix×vector),
//! batched_transpose, reshape. These collapse the 272-edge loop into a few big ops.

use modgrad_autograd::{Tape, Tensor, Var, grad_check, value_and_grad};

fn sample(n: usize, salt: usize) -> Vec<f32> {
    (0..n).map(|i| (((i * 37 + salt) % 23) as f32 - 11.0) * 0.1).collect()
}

#[test]
fn bmv_mm_grad() {
    let (e, m, k) = (4usize, 3, 5);
    let x = Tensor::from_slice(&sample(e * k, 1), e, k);
    let w = Tensor::from_slice(&sample(e * m * k, 6), e, m * k);
    let cw = Tensor::from_slice(&sample(e * m, 2), e, m); // fixed cotangent weights
    let params = vec![x.clone(), w.clone()];
    let inputs = vec![cw.clone()];
    let f = move |t: &mut Tape, p: &[Var], i: &[Var]| -> Var {
        let o = t.bmv_mm(p[0], p[1], m, k);
        let wo = t.mul(o, i[0]);
        t.sum(wo)
    };
    let (_, g) = value_and_grad(&params, &inputs, f);
    let dx = grad_check(&x.data, &g[0].data, |v| value_and_grad(&[Tensor::from_slice(v, e, k), w.clone()], &inputs, f).0, 1e-3);
    let dw = grad_check(&w.data, &g[1].data, |v| value_and_grad(&[x.clone(), Tensor::from_slice(v, e, m * k)], &inputs, f).0, 1e-3);
    println!("bmv_mm dx={dx:.2e} dw={dw:.2e}");
    assert!(dx < 2e-3 && dw < 2e-3, "bmv_mm grad dx={dx:.2e} dw={dw:.2e}");
}

#[test]
fn batched_transpose_grad() {
    let (e, a, b) = (3usize, 4, 2);
    let x = Tensor::from_slice(&sample(e * a * b, 3), e, a * b);
    let cw = Tensor::from_slice(&sample(e * a * b, 7), e, b * a);
    let params = vec![x.clone()];
    let inputs = vec![cw.clone()];
    let f = move |t: &mut Tape, p: &[Var], i: &[Var]| -> Var {
        let o = t.batched_transpose(p[0], a, b);
        let wo = t.mul(o, i[0]);
        t.sum(wo)
    };
    let (_, g) = value_and_grad(&params, &inputs, f);
    let dx = grad_check(&x.data, &g[0].data, |v| value_and_grad(&[Tensor::from_slice(v, e, a * b)], &inputs, f).0, 1e-3);
    println!("batched_transpose dx={dx:.2e}");
    assert!(dx < 2e-3, "batched_transpose grad {dx:.2e}");
}

#[test]
fn reshape_grad() {
    let x = Tensor::from_slice(&sample(12, 4), 3, 4);
    let cw = Tensor::from_slice(&sample(12, 8), 2, 6);
    let params = vec![x.clone()];
    let inputs = vec![cw.clone()];
    let f = |t: &mut Tape, p: &[Var], i: &[Var]| -> Var {
        let o = t.reshape(p[0], 2, 6);
        let wo = t.mul(o, i[0]);
        t.sum(wo)
    };
    let (_, g) = value_and_grad(&params, &inputs, f);
    let dx = grad_check(&x.data, &g[0].data, |v| value_and_grad(&[Tensor::from_slice(v, 3, 4)], &inputs, f).0, 1e-3);
    println!("reshape dx={dx:.2e}");
    assert!(dx < 2e-3, "reshape grad {dx:.2e}");
}
