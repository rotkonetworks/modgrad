//! Gradchecks for the structural ops used by the sheaf Laplacian: transpose
//! (so Rᵀ/Aᵀ/Bᵀ derive from one leaf) and slice_reshape (LoRA per-slot block).

use modgrad_autograd::{Tape, Tensor, Var, grad_check, value_and_grad};

fn sample(n: usize, salt: usize) -> Vec<f32> {
    (0..n).map(|i| (((i * 39 + salt) % 17) as f32 - 8.0) * 0.1).collect()
}

#[test]
fn transpose_grad() {
    let (r, c) = (3usize, 4);
    let a = Tensor::from_slice(&sample(r * c, 1), r, c);
    let w = Tensor::from_slice(&sample(r * c, 5), c, r); // weight in transposed shape
    let params = vec![a.clone()];
    let inputs = vec![w.clone()];
    let f = |t: &mut Tape, p: &[Var], i: &[Var]| -> Var {
        let at = t.transpose(p[0]);
        let wa = t.mul(at, i[0]);
        t.sum(wa)
    };
    let (_, g) = value_and_grad(&params, &inputs, f);
    let d = grad_check(&a.data, &g[0].data, |ad| value_and_grad(&[Tensor::from_slice(ad, r, c)], &inputs, f).0, 1e-3);
    println!("transpose d={d:.2e}");
    assert!(d < 2e-3, "transpose grad {d:.2e}");
}

#[test]
fn slice_reshape_grad() {
    // a is a [1,12] row; pull the middle [2,3] block (start=3)
    let a = Tensor::from_slice(&sample(12, 2), 1, 12);
    let w = Tensor::from_slice(&sample(6, 7), 2, 3);
    let params = vec![a.clone()];
    let inputs = vec![w.clone()];
    let f = |t: &mut Tape, p: &[Var], i: &[Var]| -> Var {
        let blk = t.slice_reshape(p[0], 3, 2, 3);
        let wb = t.mul(blk, i[0]);
        t.sum(wb)
    };
    let (_, g) = value_and_grad(&params, &inputs, f);
    let d = grad_check(&a.data, &g[0].data, |ad| value_and_grad(&[Tensor::from_slice(ad, 1, 12)], &inputs, f).0, 1e-3);
    println!("slice_reshape d={d:.2e}");
    assert!(d < 2e-3, "slice_reshape grad {d:.2e}");
    // grad must be zero outside the [3..9) block
    for k in 0..12 {
        if !(3..9).contains(&k) {
            assert_eq!(g[0].data[k], 0.0, "grad leaked outside slice at {k}");
        }
    }
}
