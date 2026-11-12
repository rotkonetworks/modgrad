//! Finite-difference harness for the sequence-model ops (`ops_seq.rs`) and
//! the `Ops` seam: for every op, (1) the `Eager` value equals the recorded
//! `Tape` value bit-for-bit (one value definition, `kernels.rs`), and (2) the
//! reverse-mode gradient of `L = Σ out ⊙ C` (fixed random `C`) w.r.t. every
//! input matches central finite differences of the eager forward.

use modgrad_autograd::{Eager, Ops, Tape, Tensor, Var};

fn rnd(n: usize, salt: f32) -> Vec<f32> {
    (0..n).map(|i| {
        let x = ((i as f32 + 1.0) * 12.9898 + salt * 78.233).sin() * 43758.547;
        (x - x.floor()) * 2.0 - 1.0
    }).collect()
}

type Shape = (usize, usize);

macro_rules! op_check {
    ($name:expr, $shapes:expr, |$o:ident, $x:ident| $body:expr) => {{
        fn run<O: Ops>($o: &mut O, $x: &[O::Val]) -> O::Val { $body }
        let shapes: Vec<Shape> = $shapes;
        let inputs: Vec<Vec<f32>> = shapes.iter().enumerate()
            .map(|(i, (r, c))| rnd(r * c, i as f32 + 0.37)).collect();
        // Eager value.
        let mk = |d: &[Vec<f32>]| -> Vec<Tensor> {
            d.iter().zip(&shapes).map(|(v, (r, c))| Tensor::from_slice(v, *r, *c)).collect()
        };
        let mut e = Eager;
        let ev = run(&mut e, &mk(&inputs));
        let cw = rnd(ev.data.len(), 9.1);
        let eager_loss = |d: &[Vec<f32>]| -> f64 {
            let mut e = Eager;
            let v = run(&mut e, &mk(d));
            v.data.iter().zip(&cw).map(|(a, b)| *a as f64 * *b as f64).sum()
        };
        // Tape value + gradient.
        let mut t = Tape::new();
        let leaves: Vec<Var> = mk(&inputs).into_iter().map(|x| t.leaf(x)).collect();
        let out = run(&mut t, &leaves);
        assert_eq!(t.val(out).data.len(), ev.data.len(), "{}: shape", $name);
        for (a, b) in t.val(out).data.iter().zip(&ev.data) {
            assert_eq!(a.to_bits(), b.to_bits(), "{}: eager and tape values differ", $name);
        }
        let g = t.backward_seeded(out, &cw);
        let mut worst = 0.0f64;
        for (li, leaf) in leaves.iter().enumerate() {
            let an = g.get(*leaf).data.clone();
            for j in 0..an.len() {
                let eps = 1e-2f32;
                let mut dp = inputs.clone(); dp[li][j] += eps;
                let mut dm = inputs.clone(); dm[li][j] -= eps;
                let fd = (eager_loss(&dp) - eager_loss(&dm)) / (2.0 * eps as f64);
                let err = (fd - an[j] as f64).abs() / fd.abs().max(an[j].abs() as f64).max(1.0);
                worst = worst.max(err);
            }
        }
        eprintln!("{:<16} max rel err {worst:.2e}", $name);
        assert!(worst < 5e-3, "{}: gradient mismatch {worst:.3e}", $name);
    }};
}

#[test]
fn seq_ops_eager_equals_tape_and_gradcheck() {
    op_check!("linear+bias", vec![(3, 4), (5, 4), (1, 5)], |o, x| o.linear(&x[0], &x[1], Some(&x[2])));
    op_check!("linear", vec![(3, 4), (5, 4)], |o, x| o.linear(&x[0], &x[1], None));
    op_check!("softmax_rows", vec![(3, 5)], |o, x| o.softmax_rows(&x[0]));
    op_check!("log_softmax_rows", vec![(3, 5)], |o, x| o.log_softmax_rows(&x[0]));
    op_check!("bmm", vec![(2 * 3, 4), (2 * 4, 5)], |o, x| o.bmm(&x[0], &x[1], 2, 3, 4, 5, false));
    op_check!("bmm_tb", vec![(2 * 3, 4), (2 * 5, 4)], |o, x| o.bmm(&x[0], &x[1], 2, 3, 4, 5, true));
    op_check!("permute4", vec![(2 * 3 * 4, 5)], |o, x| o.permute4(&x[0], [2, 3, 4, 5], [1, 3, 0, 2]));
    op_check!("gather_cols", vec![(3, 6)], |o, x| o.gather_cols(&x[0], &[0, 5, 2, 2, 1]));
    op_check!("grouped_linear", vec![(3, 4 * 2), (4 * 3 * 2, 1), (4 * 3, 1)],
        |o, x| o.grouped_linear(&x[0], &x[1], &x[2], 4, 2, 3));
    op_check!("grouped_glu", vec![(3, 4 * 2 * 2)], |o, x| o.grouped_glu(&x[0], 4, 2));
    op_check!("mul_row", vec![(3, 4), (1, 4)], |o, x| o.mul_row(&x[0], &x[1]));
    op_check!("sqrt", vec![(3, 4)], |o, x| { let a = o.mul(&x[0], &x[0]); let a = o.add_scalar(&a, 0.5); o.sqrt(&a) });
    op_check!("cos", vec![(3, 4)], |o, x| { let a = o.scalar_mul(&x[0], 2.5); o.cos(&a) });
    op_check!("sin", vec![(3, 4)], |o, x| { let a = o.scalar_mul(&x[0], 2.5); o.sin(&a) });
    op_check!("exp_neg_clamp", vec![(3, 4)], |o, x| { let a = o.add_scalar(&x[0], 1.0); o.exp_neg_clamp(&a, 0.0, 15.0) });
    op_check!("vcat", vec![(2, 3), (1, 3), (4, 3)], |o, x| o.vcat(&[x[0].clone(), x[1].clone(), x[2].clone()]));
    op_check!("repeat_rows", vec![(2, 3)], |o, x| o.repeat_rows(&x[0], 3));
    op_check!("sigmoid", vec![(3, 4)], |o, x| o.sigmoid(&x[0]));
    op_check!("softplus", vec![(3, 4)], |o, x| o.softplus(&x[0]));
    op_check!("layer_norm", vec![(3, 5), (1, 5), (1, 5)], |o, x| o.layer_norm(&x[0], &x[1], &x[2], 1e-5));
    op_check!("rms_norm", vec![(3, 5), (1, 5)], |o, x| o.rms_norm(&x[0], &x[1], 1e-8));
    op_check!("recip", vec![(3, 4)], |o, x| { let a = o.mul(&x[0], &x[0]); let a = o.add_scalar(&a, 0.5); o.recip(&a) });
    op_check!("slice_rows", vec![(5, 3)], |o, x| o.slice_rows(&x[0], 1, 3));
    op_check!("reshape", vec![(4, 3)], |o, x| o.reshape(&x[0], 2, 6));
    op_check!("hcat", vec![(3, 2), (3, 4)], |o, x| o.hcat(&x[0], &x[1]));
    op_check!("slice_cols", vec![(3, 6)], |o, x| o.slice_cols(&x[0], 2, 3));
    op_check!("scale_by", vec![(3, 4), (1, 1)], |o, x| o.scale_by(&x[0], &x[1]));
}
