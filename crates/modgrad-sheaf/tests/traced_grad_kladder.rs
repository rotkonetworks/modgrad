//! AUTHORITATIVE gradient validation: Rust tape BPTT vs JAX `jax.grad`, at K=1 and
//! K=2 where float32 is numerically reliable. (At K=8 the unrolled-CG backward is
//! f32-ill-conditioned — JAX's own f32-vs-f64 grads disagree by the same amount my
//! Rust differs from JAX-f32; see benchmarks/.../jax_f32_vs_f64.py. So we assert
//! correctness where f32 is trustworthy.) Dumps from jax_grad_dump.py (K_OVERRIDE).
//!
//! The JAX dumps live outside the repo (benchmarks/maze_vs_sakana_v1, untracked).
//! A missing dump is a hard FAILURE — this test must never pass vacuously. Set
//! `MG_ALLOW_MISSING_JAX_FIXTURES=1` to explicitly skip on machines without them.

use std::collections::HashMap;

use modgrad_autograd::{Tape, Var};
use modgrad_sheaf::config::SheafConfig;
use modgrad_sheaf::traced::{RHO_PARAM, build_topo, param_tensors, value_and_grad_logits};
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
fn kladder_vs_jax() {
    let raw = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/maze_forward.json")).unwrap();
    let j: Value = serde_json::from_str(&raw).unwrap();
    let n_agents = j["meta"]["n_agents"].as_u64().unwrap() as usize;
    let batch = j["meta"]["batch"].as_u64().unwrap() as usize;
    let mut m: HashMap<String, FlatTensor> = HashMap::new();
    for (k, v) in j["params"].as_object().unwrap() { m.insert(k.clone(), tensor(v)); }
    let cfg = SheafConfig::default();
    let w = SheafWeights::from_flat(&m, cfg.clone()).expect("load sheaf weights");
    let patches = f32s(&j["inputs"]["patches"]);
    let ei: Vec<i64> = j["inputs"]["edge_indices"]["data"].as_array().unwrap().iter().map(|x| x.as_i64().unwrap()).collect();
    let edges: Vec<(usize, usize)> = ei.chunks(2).map(|c| (c[0] as usize, c[1] as usize)).collect();
    let np = f32s(&j["inputs"]["node_positions"]);
    let node_pos: Vec<(f32, f32)> = np.chunks(2).map(|c| (c[0], c[1])).collect();
    let topo = build_topo(&edges, &node_pos, &cfg);
    let params = param_tensors(&w);

    // rho_raw is checked when the dump carries it (jax_grad_dump.py with the
    // learnable-rho key); older dumps without it check the rest.
    let map: &[(usize, &str)] =
        &[(3, "comm_dense.kernel"), (7, "q_diag.kernel"), (26, "rm_R_N"), (RHO_PARAM, "rho_raw")];
    let dir = std::env::var("MG_JAX_GRADS_DIR")
        .unwrap_or_else(|_| "/steam/rotko/modgrad/benchmarks/maze_vs_sakana_v1".to_string());
    let allow_missing = std::env::var("MG_ALLOW_MISSING_JAX_FIXTURES").as_deref() == Ok("1");
    let mut worst = 0.0f32;
    let mut checked = 0usize;
    for k in [1usize, 2] {
        let path = format!("{dir}/jax_grads_k{k}.json");
        if !std::path::Path::new(&path).exists() {
            assert!(
                allow_missing,
                "JAX fixture {path} missing: regenerate with jax_grad_dump.py (K_OVERRIDE={k}), \
                 or set MG_ALLOW_MISSING_JAX_FIXTURES=1 to skip explicitly"
            );
            eprintln!("SKIP K={k}: {path} missing (MG_ALLOW_MISSING_JAX_FIXTURES=1)");
            continue;
        }
        checked += 1;
        let jx: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let (loss, grads) = value_and_grad_logits(&params, &patches, &topo, &cfg, n_agents, batch, k, sum_all);
        println!("K={k}  Rust loss={loss:.4}  JAX loss={:.4}", jx["loss"].as_f64().unwrap());
        for &(pi, key) in map {
            if jx["grads"].get(key).is_none() {
                println!("  K={k}  {key:20} (not in this dump)");
                continue;
            }
            let jg = f32s(&jx["grads"][key]);
            let rg = &grads[pi].data;
            let mut ma = 0.0f32;
            let mut mr = 0.0f32;
            for (a, b) in rg.iter().zip(&jg) {
                ma = ma.max((a - b).abs());
                mr = mr.max((a - b).abs() / a.abs().max(b.abs()).max(1.0));
            }
            println!("  K={k}  {key:20} |Δ|max={ma:.3e} relmax={mr:.3e}");
            worst = worst.max(mr);
        }
    }
    if checked == 0 {
        eprintln!("kladder_vs_jax: NOTHING CHECKED (all fixtures missing, explicitly allowed)");
        return;
    }
    assert!(worst < 2e-3, "Rust BPTT disagrees with JAX autograd at K<=2: rel={worst:.3e}");
}
