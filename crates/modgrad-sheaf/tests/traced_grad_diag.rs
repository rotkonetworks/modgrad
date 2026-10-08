//! Diagnostic: localize the BPTT bug by sweeping k_iters (0 = no ADMM, x=h;
//! 1 = one sweep; 8 = full). Prints analytic vs finite-diff for a few params.

use std::collections::HashMap;

use modgrad_autograd::{Tape, Tensor, Var};
use modgrad_sheaf::config::SheafConfig;
use modgrad_sheaf::ops::{inverse_softplus, softplus};
use modgrad_sheaf::traced::{build_topo, loss_logits, param_tensors, set_smooth_x, value_and_grad_logits};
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
        acc = Some(match acc { None => s, Some(a) => t.add(a, s) });
    }
    acc.unwrap()
}

#[test]
#[ignore = "diagnostic"]
fn diag_k_ladder() {
    let raw = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/maze_forward.json")).unwrap();
    let j: Value = serde_json::from_str(&raw).unwrap();
    let n_agents = j["meta"]["n_agents"].as_u64().unwrap() as usize;
    let batch = j["meta"]["batch"].as_u64().unwrap() as usize;
    let mut m: HashMap<String, FlatTensor> = HashMap::new();
    for (k, v) in j["params"].as_object().unwrap() { m.insert(k.clone(), tensor(v)); }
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

    // params that reach loss via x (through the ADMM), plus one decoder-local:
    let checks: &[(usize, usize, &str)] = &[
        (3, 20, "enc.comm_dense.w"),  // reaches loss via h -> x (even at k=0)
        (24, 40, "dec.output_dense.w"), // decoder-local
    ];
    // smooth (kink-free) x-update: if the k=8 gradient now matches fd, the backward
    // is correct and the earlier mismatch was L1-prox/clamp kink-crossing in fd.
    set_smooth_x(true);
    let eps = 1e-3f32;
    for k in [0usize, 1, 8] {
        let (_l, grads) = value_and_grad_logits(&params, &patches, &topo, &cfg, rho, n_agents, batch, k, linear_loss);
        for &(pi, ei, name) in checks {
            let mut pp = params.clone();
            let orig = pp[pi].data[ei];
            pp[pi].data[ei] = orig + eps;
            let lp = loss_logits(&pp, &patches, &topo, &cfg, rho, n_agents, batch, k, linear_loss);
            pp[pi].data[ei] = orig - eps;
            let lm = loss_logits(&pp, &patches, &topo, &cfg, rho, n_agents, batch, k, linear_loss);
            let num = (lp - lm) / (2.0 * eps);
            let ana = grads[pi].data[ei];
            let rel = (num - ana).abs() / ana.abs().max(1e-2);
            println!("k={k}  {name:20} analytic={ana:+.4e} fd={num:+.4e} rel={rel:.2e}");
        }
    }
}
