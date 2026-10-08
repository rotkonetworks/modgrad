//! The full lock-free training loop: `value_and_grad` → gradient-descent update →
//! repeat. Fits a linear model to a known target and asserts the loss collapses.

use modgrad_autograd::{Tape, Tensor, Var, value_and_grad};
use modgrad_training::optim::{Optimizer, Sgd};

// mean-squared error of a linear model:  loss = sum( (X@W - Y)^2 )
fn mse(t: &mut Tape, p: &[Var], i: &[Var]) -> Var {
    let pred = t.matmul(i[0], p[0]);
    let d = t.sub(pred, i[1]);
    let sq = t.mul(d, d);
    t.sum(sq)
}

#[test]
fn trains_linear_regression() {
    let (n, k) = (16usize, 4);
    let x: Vec<f32> = (0..n * k).map(|i| ((i * 29 % 17) as f32 - 8.0) * 0.1).collect();
    let w_true = [0.5f32, -1.2, 0.3, 0.8];
    let y: Vec<f32> = (0..n)
        .map(|r| (0..k).map(|c| x[r * k + c] * w_true[c]).sum())
        .collect();

    let inputs = vec![Tensor::from_slice(&x, n, k), Tensor::from_slice(&y, n, 1)];
    let mut params = vec![Tensor::zeros(k, 1)]; // init W at zero

    let lr = 0.02;
    let (mut first, mut last) = (0.0f32, 0.0f32);
    for step in 0..200 {
        let (loss, grads) = value_and_grad(&params, &inputs, mse);
        if step == 0 {
            first = loss;
        }
        last = loss;
        Sgd::step(&mut params[0].data, &grads[0].data, (), lr, 0.0);
    }
    let learned = &params[0].data;
    println!("loss {first:.4} -> {last:.6}");
    println!("W*   = {w_true:?}");
    println!("W_hat= {learned:?}");
    assert!(last < first * 1e-4, "loss did not converge: {first} -> {last}");
    for c in 0..k {
        assert!((learned[c] - w_true[c]).abs() < 1e-2, "W[{c}] off: {} vs {}", learned[c], w_true[c]);
    }
}
