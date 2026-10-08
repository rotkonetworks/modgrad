//! Gold-standard gradient validation: Rust tape grads vs JAX `jax.grad`, both for
//! loss = sum(logits) on the same fixture. Autograd-vs-autograd — no finite-diff,
//! no kink ambiguity — so agreement to ~f32 precision is expected. Reads the JAX
//! dump produced by benchmarks/maze_vs_sakana_v1/jax_grad_dump.py; skips if absent.

use std::collections::HashMap;

use modgrad_autograd::{Tape, Var};
use modgrad_sheaf::config::SheafConfig;
use modgrad_sheaf::ops::{inverse_softplus, softplus};
use modgrad_sheaf::traced::{build_topo, param_tensors, value_and_grad_logits};
use modgrad_sheaf::weights::{FlatTensor, SheafWeights};
use serde_json::Value;

const JAX_DUMP: &str = "/steam/rotko/modgrad/benchmarks/maze_vs_sakana_v1/jax_grads.json";

fn tensor(v: &Value) -> FlatTensor {
    let shape = v["shape"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
    let data = v["data"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect();
    FlatTensor { shape, data }
}
fn f32s(v: &Value) -> Vec<f32> {
    v["data"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect()
}

fn sum_all(t: &mut Tape, logits: &[Var]) -> Var {
    let mut acc: Option<Var> = None;
    for &lg in logits {
        let s = t.sum(lg);
        acc = Some(match acc { None => s, Some(a) => t.add(a, s) });
    }
    acc.unwrap()
}

#[test]
#[ignore = "K=8 f32 unrolled-CG BPTT is ill-conditioned; see kladder test for the real check"]
fn maze_traced_grad_matches_jax() {
    if !std::path::Path::new(JAX_DUMP).exists() {
        eprintln!("SKIP: {JAX_DUMP} not present (run jax_grad_dump.py)");
        return;
    }
    let jx: Value = serde_json::from_str(&std::fs::read_to_string(JAX_DUMP).unwrap()).unwrap();

    let raw = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/maze_forward.json")).unwrap();
    let j: Value = serde_json::from_str(&raw).unwrap();
    let k_iters = j["meta"]["K"].as_u64().unwrap() as usize;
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

    let (loss, grads) = value_and_grad_logits(&params, &patches, &topo, &cfg, rho, n_agents, batch, k_iters, sum_all);
    println!("Rust loss(sum logits) = {loss:.5}  (JAX {:.5})", jx["loss"].as_f64().unwrap());

    // (rust flat-param index, JAX dump key)
    let map: &[(usize, &str)] = &[
        (3, "comm_dense.kernel"),
        (7, "q_diag.kernel"),
        (17, "lora_a.kernel"),
        (24, "output_dense.kernel"),
        (26, "rm_R_N"),
        (33, "rm_R_NW"),
    ];
    let mut worst = 0.0f32;
    for &(pi, key) in map {
        let jg = f32s(&jx["grads"][key]);
        let rg = &grads[pi].data;
        assert_eq!(jg.len(), rg.len(), "{key}: len {} vs {}", jg.len(), rg.len());
        let mut max_abs = 0.0f32;
        let mut max_rel = 0.0f32;
        let mut gmax = 0.0f32;
        for (a, b) in rg.iter().zip(&jg) {
            max_abs = max_abs.max((a - b).abs());
            let denom = a.abs().max(b.abs()).max(1.0);
            max_rel = max_rel.max((a - b).abs() / denom);
            gmax = gmax.max(b.abs());
        }
        println!("{key:20} |Δ|max={max_abs:.3e}  relmax={max_rel:.3e}  (|g|max={gmax:.2e})");
        worst = worst.max(max_rel);
    }
    println!("worst rel = {worst:.3e}");
    assert!(worst < 1e-3, "Rust tape grad disagrees with JAX autograd: rel={worst:.3e}");
}
