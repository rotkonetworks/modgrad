//! The lock-free JAX-like surface: write a pure loss function over an explicit
//! `&mut Tape`, call `value_and_grad`, get gradients. Cross-checked with finite
//! differences.

use modgrad_autograd::{Tape, Tensor, Var, grad_check, value_and_grad};

// A tiny 2-layer MLP loss, pure function of an explicitly-threaded tape:
//   h = gelu(x @ w1);  y = h @ w2;  loss = sum(relu(y) * y) * 0.5
fn mlp_loss(t: &mut Tape, p: &[Var], i: &[Var]) -> Var {
    let (x, w1, w2) = (i[0], p[0], p[1]);
    let a = t.matmul(x, w1);
    let h = t.gelu(a);
    let y = t.matmul(h, w2);
    let r = t.relu(y);
    let ry = t.mul(r, y);
    let half = t.scalar_mul(ry, 0.5);
    t.sum(half)
}

#[test]
fn value_and_grad_matches_finite_diff() {
    let (n, k, m, o) = (2usize, 3, 4, 2);
    let xd: Vec<f32> = (0..n * k).map(|i| ((i * 31 % 13) as f32 - 6.0) * 0.1).collect();
    let w1d: Vec<f32> = (0..k * m).map(|i| ((i * 17 % 11) as f32 - 5.0) * 0.1).collect();
    let w2d: Vec<f32> = (0..m * o).map(|i| ((i * 23 % 7) as f32 - 3.0) * 0.1).collect();
    let x = Tensor::from_slice(&xd, n, k);
    let w1 = Tensor::from_slice(&w1d, k, m);
    let w2 = Tensor::from_slice(&w2d, m, o);

    let params = vec![w1.clone(), w2.clone()];
    let inputs = vec![x.clone()];

    let (loss, grads) = value_and_grad(&params, &inputs, mlp_loss);
    println!("loss = {loss:.5}");
    assert_eq!(grads.len(), 2);

    let eps = 1e-3;
    let loss_of = |w1d: &[f32], w2d: &[f32]| -> f32 {
        let p = vec![Tensor::from_slice(w1d, k, m), Tensor::from_slice(w2d, m, o)];
        value_and_grad(&p, &inputs, mlp_loss).0
    };
    let d_w1 = grad_check(&w1.data, &grads[0].data, |wd| loss_of(wd, &w2.data), eps);
    let d_w2 = grad_check(&w2.data, &grads[1].data, |wd| loss_of(&w1.data, wd), eps);
    println!("value_and_grad vs finite-diff:  d/dW1={d_w1:.3e}  d/dW2={d_w2:.3e}");
    assert!(d_w1 < 2e-3 && d_w2 < 2e-3, "grad mismatch W1={d_w1:.3e} W2={d_w2:.3e}");
}
