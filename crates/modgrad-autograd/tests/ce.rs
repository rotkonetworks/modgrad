//! Gradcheck the fused softmax cross-entropy loss (the training objective).
use modgrad_autograd::{Tape, Tensor, Var, grad_check, value_and_grad};

#[test]
fn softmax_ce_grad() {
    let (rows, c) = (5usize, 4);
    let x: Vec<f32> = (0..rows * c).map(|i| ((i * 31 % 13) as f32 - 6.0) * 0.2).collect();
    let x = Tensor::from_slice(&x, rows, c);
    let targets = vec![0usize, 3, 1, 2, 0];
    let params = vec![x.clone()];
    let f = move |t: &mut Tape, p: &[Var], _i: &[Var]| -> Var {
        t.softmax_cross_entropy(p[0], targets.clone())
    };
    let (loss, g) = value_and_grad(&params, &[], f.clone());
    let d = grad_check(&x.data, &g[0].data, |v| value_and_grad(&[Tensor::from_slice(v, rows, c)], &[], f.clone()).0, 1e-3);
    println!("softmax_ce loss={loss:.5} grad d={d:.2e}");
    assert!(d < 2e-3, "softmax_ce grad {d:.2e}");
}
