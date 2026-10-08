//! Wallclock timing of the traced forward and forward+backward on the maze fixture,
//! for comparison against Sakana's JAX (benchmarks/.../jax_timing.py). Run with:
//!   cargo test -p modgrad-sheaf --release --test timing -- --ignored --nocapture

use std::collections::HashMap;
use std::time::Instant;

use modgrad_autograd::{Tape, Var};
use modgrad_sheaf::config::SheafConfig;
use modgrad_sheaf::ops::{inverse_softplus, softplus};
use modgrad_sheaf::traced::{build_topo, loss_logits, param_tensors, traced_forward, value_and_grad_logits};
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
fn sum_all(t: &mut Tape, logits: &[Var]) -> Var {
    let mut acc: Option<Var> = None;
    for &lg in logits {
        let s = t.sum(lg);
        acc = Some(match acc { None => s, Some(a) => t.add(a, s) });
    }
    acc.unwrap()
}

#[test]
#[ignore = "benchmark; run with --release --ignored"]
fn time_forward_and_backward() {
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

    let n = 20;
    // forward-only (value-reading path, matches JAX apply)
    let _ = traced_forward(&w, &patches, &edges, &node_pos, n_agents, batch, k_iters);
    let t0 = Instant::now();
    for _ in 0..n { let _ = loss_logits(&params, &patches, &topo, &cfg, rho, n_agents, batch, k_iters, sum_all); }
    let fwd_ms = t0.elapsed().as_secs_f64() / n as f64 * 1e3;

    // forward + backward
    let _ = value_and_grad_logits(&params, &patches, &topo, &cfg, rho, n_agents, batch, k_iters, sum_all);
    let t1 = Instant::now();
    for _ in 0..n { let _ = value_and_grad_logits(&params, &patches, &topo, &cfg, rho, n_agents, batch, k_iters, sum_all); }
    let grad_ms = t1.elapsed().as_secs_f64() / n as f64 * 1e3;

    println!("Rust CPU (K={k_iters}, batch={batch}, release, single-thread):");
    println!("  forward        {fwd_ms:8.2} ms");
    println!("  forward+grad   {grad_ms:8.2} ms");
}
