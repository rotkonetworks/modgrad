//! The seam: ONE forward pass, written generically over `O: Ops`, drives both
//! inference (`Eager` → values) and training (`Tape` → gradients). No second
//! implementation of the forward for the backward pass — the same `tiny_net`
//! runs eager for the value and traced for the gradient, and the traced gradient
//! is cross-checked against finite differences of the eager value.

use modgrad_autograd::{Eager, Ops, Tape, Tensor, Var, grad_check, value_and_grad};

// A small net, written once against the numeric seam:
//   h = gelu(x @ w1 + b1);  y = h @ w2;  loss = sum(relu(y) * y)
fn tiny_net<O: Ops>(o: &mut O, x: &O::Val, w1: &O::Val, b1: &O::Val, w2: &O::Val) -> O::Val {
    let a = o.matmul(x, w1);
    let a = o.bias_add(&a, b1);
    let h = o.gelu(&a);
    let y = o.matmul(&h, w2);
    let r = o.relu(&y);
    let ry = o.mul(&r, &y);
    o.sum(&ry)
}

// Adapter so the SAME `tiny_net` is the closure `value_and_grad` records.
fn loss_traced(t: &mut Tape, p: &[Var], i: &[Var]) -> Var {
    tiny_net(t, &i[0], &p[0], &p[1], &p[2])
}

#[test]
fn one_forward_serves_eager_and_traced() {
    let (n, k, m, o) = (2usize, 3, 4, 2);
    let xd: Vec<f32> = (0..n * k).map(|i| ((i * 31 % 13) as f32 - 6.0) * 0.1).collect();
    let w1d: Vec<f32> = (0..k * m).map(|i| ((i * 17 % 11) as f32 - 5.0) * 0.1).collect();
    let b1d: Vec<f32> = (0..m).map(|i| (i as f32 - 1.5) * 0.05).collect();
    let w2d: Vec<f32> = (0..m * o).map(|i| ((i * 23 % 7) as f32 - 3.0) * 0.1).collect();
    let x = Tensor::from_slice(&xd, n, k);
    let w1 = Tensor::from_slice(&w1d, k, m);
    let b1 = Tensor::from_slice(&b1d, 1, m);
    let w2 = Tensor::from_slice(&w2d, m, o);

    // --- inference: run the net eagerly, get a value ---
    let mut eager = Eager;
    let y_eager = tiny_net(&mut eager, &x, &w1, &b1, &w2);
    let value_eager = y_eager.data[0];

    // --- training: the SAME net, recorded, differentiated ---
    let params = vec![w1.clone(), b1.clone(), w2.clone()];
    let inputs = vec![x.clone()];
    let (value_traced, grads) = value_and_grad(&params, &inputs, loss_traced);

    // The two backends must agree on the value.
    assert!(
        (value_eager - value_traced).abs() < 1e-5,
        "eager {value_eager} != traced {value_traced}"
    );
    assert_eq!(grads.len(), 3);

    // The traced gradient must match finite differences of the eager forward,
    // i.e. gradient of the exact same math the inference path computes.
    let eps = 1e-3;
    let eager_loss = |w1d: &[f32], b1d: &[f32], w2d: &[f32]| -> f32 {
        let mut e = Eager;
        let w1 = Tensor::from_slice(w1d, k, m);
        let b1 = Tensor::from_slice(b1d, 1, m);
        let w2 = Tensor::from_slice(w2d, m, o);
        tiny_net(&mut e, &x, &w1, &b1, &w2).data[0]
    };
    let d_w1 = grad_check(&w1.data, &grads[0].data, |wd| eager_loss(wd, &b1.data, &w2.data), eps);
    let d_b1 = grad_check(&b1.data, &grads[1].data, |bd| eager_loss(&w1.data, bd, &w2.data), eps);
    let d_w2 = grad_check(&w2.data, &grads[2].data, |wd| eager_loss(&w1.data, &b1.data, wd), eps);
    println!("one forward: value={value_eager:.5}  d/dW1={d_w1:.2e} d/db1={d_b1:.2e} d/dW2={d_w2:.2e}");
    assert!(d_w1 < 2e-3 && d_b1 < 2e-3 && d_w2 < 2e-3, "grad mismatch");
}
