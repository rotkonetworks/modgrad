//! End-to-end gradient check: the BPTT gradient of a scalar loss over the FULL
//! maze forward (encode → 8 ADMM sweeps → 5-iter CG each → decode) must match
//! finite differences. Validates the whole reverse pass, not just the primitives.
//! Uses a surrogate loss (sum of squared logits) so no path labels are needed.

use std::collections::HashMap;

use modgrad_autograd::{Tape, Tensor, Var};
use modgrad_sheaf::config::SheafConfig;
use modgrad_sheaf::ops::{inverse_softplus, softplus};
use modgrad_sheaf::traced::{build_topo, loss_logits, param_tensors, value_and_grad_logits};
use modgrad_sheaf::weights::{FlatTensor, SheafWeights};
use serde_json::Value;

fn tensor(v: &Value) -> FlatTensor {
    let shape = v["shape"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
    let data = v["data"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect();
    FlatTensor { shape, data }
}
fn f32s(v: &Value) -> Vec<f32> {
    v["data"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect()
}

// A well-conditioned linear loss  L = Σ_bi Σ_i c[bi][i] · logit[bi][i]  with fixed
// pseudo-random coefficients. Linear in the outputs => the finite-difference of
// L(params) has no output-side curvature and a nontrivial cotangent into every
// logit, so it exercises the whole backward (incl. rm → CG → Laplacian).
fn coeff(bi: usize, i: usize) -> f32 {
    (((bi * 2654435761 + i * 40503) % 1009) as f32 / 1009.0 - 0.5) * 2.0
}
fn linear_loss(t: &mut Tape, logits: &[Var]) -> Var {
    let mut acc: Option<Var> = None;
    for (bi, &lg) in logits.iter().enumerate() {
        let (r, c) = (t.val(lg).rows, t.val(lg).cols);
        let cdata: Vec<f32> = (0..r * c).map(|i| coeff(bi, i)).collect();
        let cleaf = t.leaf(Tensor::from_slice(&cdata, r, c));
        let prod = t.mul(lg, cleaf);
        let s = t.sum(prod);
        acc = Some(match acc {
            None => s,
            Some(a) => t.add(a, s),
        });
    }
    acc.unwrap()
}

// NOTE: superseded by `traced_grad_kladder` (Rust-vs-JAX autograd). Finite-diff is
// unreliable for THIS model: the L1-prox soft-threshold and the upper clamp are
// non-differentiable (kinks), so central differences cross discontinuities and
// disagree with the subgradient — even at K=2 where f32 is well-conditioned and the
// tape matches JAX autograd to ~1e-4. Kept, ignored, as a record of that fact.
#[test]
#[ignore = "finite-diff invalid through L1-prox/clamp kinks; see traced_grad_kladder"]
fn maze_traced_bptt_matches_finite_diff() {
    let raw = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/maze_forward.json"))
        .expect("fixture present");
    let j: Value = serde_json::from_str(&raw).unwrap();
    // Validate at K=2: the unrolled-CG BPTT is numerically well-conditioned in f32
    // here (at the fixture's K=8 even JAX's own f32 grad is ~O(1) off from f64 —
    // see benchmarks/.../jax_f32_vs_f64.py — so finite-diff is meaningless there).
    let k_iters = 2usize;
    let n_agents = j["meta"]["n_agents"].as_u64().unwrap() as usize;
    let batch = j["meta"]["batch"].as_u64().unwrap() as usize;

    let mut m: HashMap<String, FlatTensor> = HashMap::new();
    for (k, v) in j["params"].as_object().unwrap() {
        m.insert(k.clone(), tensor(v));
    }
    let cfg = SheafConfig::default();
    let w = SheafWeights::from_flat(&m, cfg.clone());
    let rho = softplus(w.rho_raw + inverse_softplus(cfg.rho_init));

    let patches = f32s(&j["inputs"]["patches"]);
    let ei: Vec<i64> = j["inputs"]["edge_indices"]["data"].as_array().unwrap().iter().map(|x| x.as_i64().unwrap()).collect();
    let edges: Vec<(usize, usize)> = ei.chunks(2).map(|c| (c[0] as usize, c[1] as usize)).collect();
    let np = f32s(&j["inputs"]["node_positions"]);
    let node_pos: Vec<(f32, f32)> = np.chunks(2).map(|c| (c[0], c[1])).collect();
    let topo = build_topo(&edges, &node_pos, &cfg);

    let params = param_tensors(&w);
    let n_params: usize = params.iter().map(|t| t.data.len()).sum();
    println!("flat param groups={} total scalars={}", params.len(), n_params);

    // analytic gradient (one BPTT pass)
    let (loss0, grads) = value_and_grad_logits(&params, &patches, &topo, &cfg, rho, n_agents, batch, k_iters, linear_loss);
    println!("loss = {loss0:.5}");
    assert_eq!(grads.len(), params.len());

    let loss_at = |ps: &[Tensor]| -> f32 {
        loss_logits(ps, &patches, &topo, &cfg, rho, n_agents, batch, k_iters, linear_loss)
    };

    // spread of param groups, each exercising a different backward path:
    //   input-norm, encoder dense (weight+bias), a q-head, LoRA-A, decoder weight,
    //   and BOTH restriction maps (the rm → CG → Laplacian path).
    let checks: &[(usize, usize, &str)] = &[
        (0, 3, "enc.input_norm_scale"),
        (1, 100, "enc.dense.w"),
        (2, 5, "enc.dense.b"),
        (7, 4, "enc.q_diag.w"),
        (17, 30, "enc.lora_a.w"),
        (24, 40, "dec.output_dense.w"),
        (26, 12, "rm[0]"),
        (params.len() - 1, 12, "rm[last]"),
    ];
    let eps = 1e-3f32;
    let mut worst = 0.0f32;
    for &(pi, ei, name) in checks {
        let mut pp = params.clone();
        let orig = pp[pi].data[ei];
        pp[pi].data[ei] = orig + eps;
        let lp = loss_at(&pp);
        pp[pi].data[ei] = orig - eps;
        let lm = loss_at(&pp);
        let num = (lp - lm) / (2.0 * eps);
        let ana = grads[pi].data[ei];
        let rel = (num - ana).abs() / (ana.abs().max(1e-2));
        println!("{name:22} [{pi},{ei}]  analytic={ana:+.5e}  fd={num:+.5e}  rel={rel:.2e}");
        worst = worst.max(rel);
    }
    println!("worst rel = {worst:.3e}");
    assert!(worst < 1e-2, "BPTT vs finite-diff relative error too high: {worst:.2e}");
}
