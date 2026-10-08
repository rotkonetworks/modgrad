//! M0: finite-difference gradient check for the tape core.
//!
//! Exercises MatMul, Gelu, Mul, Add, Relu, ScalarMul, Sum in one graph and
//! confirms the reverse-mode gradients for both a "weight" and an "input" leaf
//! match central finite differences.

use modgrad_autograd::{Tape, Tensor, grad_check};

const N: usize = 3;
const K: usize = 4;
const M: usize = 5;

/// loss = sum( 0.5 * relu( gelu(x@W) + gelu(x@W)*(x@W) ) )
fn build(tape: &mut Tape, xd: &[f32], wd: &[f32]) -> (modgrad_autograd::Var, modgrad_autograd::Var, modgrad_autograd::Var) {
    let x = tape.leaf(Tensor::from_slice(&(xd.to_vec()), N, K));
    let w = tape.leaf(Tensor::from_slice(&(wd.to_vec()), K, M));
    let a = tape.matmul(x, w); // [N,M]
    let g = tape.gelu(a);
    let e = tape.mul(g, a);
    let s = tape.add(g, e);
    let r = tape.relu(s);
    let h = tape.scalar_mul(r, 0.5);
    let loss = tape.sum(h);
    (x, w, loss)
}

fn forward_loss(xd: &[f32], wd: &[f32]) -> f32 {
    let mut tape = Tape::new();
    let (_x, _w, loss) = build(&mut tape, xd, wd);
    tape.val(loss).data[0]
}

#[test]
fn gradcheck_core_ops() {
    // deterministic pseudo-random inputs (no rng dep)
    let xd: Vec<f32> = (0..N * K).map(|i| ((i * 37 % 19) as f32 - 9.0) * 0.1).collect();
    let wd: Vec<f32> = (0..K * M).map(|i| ((i * 53 % 23) as f32 - 11.0) * 0.1).collect();

    let mut tape = Tape::new();
    let (x, w, loss) = build(&mut tape, &xd, &wd);
    let grads = tape.backward(loss);
    let gx = grads.get(x).data.clone();
    let gw = grads.get(w).data.clone();

    let eps = 1e-3;
    let dx = grad_check(&xd, &gx, |xp| forward_loss(xp, &wd), eps);
    let dw = grad_check(&wd, &gw, |wp| forward_loss(&xd, wp), eps);
    println!("gradcheck max|Δ|:  d/dx={dx:.3e}  d/dW={dw:.3e}");
    assert!(dx < 2e-3, "x-gradient mismatch: {dx:.3e}");
    assert!(dw < 2e-3, "W-gradient mismatch: {dw:.3e}");
}

/// A tape can differentiate through an unrolled Rust loop (BPTT-style): the loop
/// just appends more nodes. loss = sum(h_T) where h_{t+1} = gelu(h_t @ W).
#[test]
fn gradcheck_unrolled_loop() {
    let d = 4;
    let steps = 5;
    let h0: Vec<f32> = (0..d).map(|i| (i as f32 - 2.0) * 0.2).collect();
    let wd: Vec<f32> = (0..d * d).map(|i| ((i * 41 % 17) as f32 - 8.0) * 0.05).collect();

    let run = |wd: &[f32]| -> f32 {
        let mut tape = Tape::new();
        let mut h = tape.leaf(Tensor::from_slice(&(h0.clone()), 1, d));
        let w = tape.leaf(Tensor::from_slice(&(wd.to_vec()), d, d));
        for _ in 0..steps {
            let a = tape.matmul(h, w);
            h = tape.gelu(a);
        }
        let loss = tape.sum(h);
        tape.val(loss).data[0]
    };

    let mut tape = Tape::new();
    let mut h = tape.leaf(Tensor::from_slice(&(h0.clone()), 1, d));
    let w = tape.leaf(Tensor::from_slice(&(wd.clone()), d, d));
    for _ in 0..steps {
        let a = tape.matmul(h, w);
        h = tape.gelu(a);
    }
    let loss = tape.sum(h);
    let grads = tape.backward(loss);
    let gw = grads.get(w).data.clone();

    let dw = grad_check(&wd, &gw, run, 1e-3);
    println!("unrolled-loop gradcheck max|Δ| d/dW={dw:.3e}");
    assert!(dw < 5e-3, "BPTT gradient mismatch: {dw:.3e}");
}
