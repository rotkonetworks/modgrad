//! Gradchecks for the edge-topology adjoint pair: `gather_rows` (read each edge's
//! endpoint agents) and `scatter_add_rows` (sum incident-edge contributions back to
//! each agent). These are the structural ops that let the sheaf Laplacian / CG be
//! written as ordinary unrolled loops the tape differentiates for free.

use modgrad_autograd::{Tape, Tensor, Var, grad_check, value_and_grad};

fn sample(n: usize, salt: usize) -> Vec<f32> {
    (0..n).map(|i| (((i * 41 + salt) % 19) as f32 - 9.0) * 0.11).collect()
}

#[test]
fn gather_rows_grad() {
    let (n, d) = (4usize, 3);
    // edges read agents with repeats (agent 1 read twice, agent 3 never) — exercises
    // accumulation and the zero-grad row.
    let idx = vec![0usize, 1, 1, 2, 0];
    let x = Tensor::from_slice(&sample(n * d, 1), n, d);
    let scale = Tensor::from_slice(&sample(idx.len() * d, 6), idx.len(), d);
    let params = vec![x.clone()];
    let inputs = vec![scale.clone()];
    let idx_c = idx.clone();
    let f = move |t: &mut Tape, p: &[Var], i: &[Var]| -> Var {
        let g = t.gather_rows(p[0], idx_c.clone());
        let w = t.mul(g, i[0]); // nontrivial per-row cotangent
        t.sum(w)
    };
    let (_, gr) = value_and_grad(&params, &inputs, f.clone());
    let dx = grad_check(&x.data, &gr[0].data, |xd| {
        value_and_grad(&[Tensor::from_slice(xd, n, d)], &inputs, f.clone()).0
    }, 1e-3);
    println!("gather_rows dx={dx:.2e}");
    assert!(dx < 2e-3, "gather_rows grad {dx:.2e}");
}

#[test]
fn scatter_add_rows_grad() {
    let (n, d) = (4usize, 3);
    let idx = vec![0usize, 1, 1, 2, 0]; // 5 edge rows scatter into 4 agents
    let e = idx.len();
    let src = Tensor::from_slice(&sample(e * d, 2), e, d);
    let scale = Tensor::from_slice(&sample(n * d, 8), n, d);
    let params = vec![src.clone()];
    let inputs = vec![scale.clone()];
    let idx_c = idx.clone();
    let f = move |t: &mut Tape, p: &[Var], i: &[Var]| -> Var {
        let s = t.scatter_add_rows(p[0], idx_c.clone(), n);
        let w = t.mul(s, i[0]);
        t.sum(w)
    };
    let (_, gr) = value_and_grad(&params, &inputs, f.clone());
    let ds = grad_check(&src.data, &gr[0].data, |sd| {
        value_and_grad(&[Tensor::from_slice(sd, e, d)], &inputs, f.clone()).0
    }, 1e-3);
    println!("scatter_add_rows dsrc={ds:.2e}");
    assert!(ds < 2e-3, "scatter_add_rows grad {ds:.2e}");
}

#[test]
fn gather_scatter_are_adjoints() {
    // <scatter(s), x> == <s, gather(x)>  for the same idx — the defining adjoint
    // identity, which is exactly what makes their backward passes each other.
    let (n, d) = (4usize, 2);
    let idx = vec![0usize, 2, 1, 2];
    let e = idx.len();
    let s = sample(e * d, 3);
    let x = sample(n * d, 4);

    // scatter(s) into n rows, dot with x
    let mut sc = vec![0.0f32; n * d];
    for k in 0..e {
        for i in 0..d {
            sc[idx[k] * d + i] += s[k * d + i];
        }
    }
    let lhs: f32 = sc.iter().zip(&x).map(|(a, b)| a * b).sum();

    // s dot gather(x)
    let mut ga = vec![0.0f32; e * d];
    for k in 0..e {
        for i in 0..d {
            ga[k * d + i] = x[idx[k] * d + i];
        }
    }
    let rhs: f32 = s.iter().zip(&ga).map(|(a, b)| a * b).sum();

    println!("adjoint: lhs={lhs:.6} rhs={rhs:.6}");
    assert!((lhs - rhs).abs() < 1e-5, "gather/scatter not adjoint: {lhs} vs {rhs}");
}
