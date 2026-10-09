//! Numeric parity for the TAPE forward: `traced::traced_forward` (which records
//! every op onto the autograd tape) must reproduce (a) the JAX/Flax reference
//! outputs and (b) the eager `forward.rs` outputs, bit-closely. Same fixture as
//! `parity.rs`. This validates the traced graph's forward values before training.

use std::collections::HashMap;

use modgrad_sheaf::config::SheafConfig;
use modgrad_sheaf::forward::forward;
use modgrad_sheaf::traced::traced_forward;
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
fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "length mismatch {} vs {}", a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

#[test]
fn maze_traced_forward_parity() {
    let raw = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/maze_forward.json"))
        .expect("fixture present");
    let j: Value = serde_json::from_str(&raw).unwrap();

    let k_iters = j["meta"]["K"].as_u64().unwrap() as usize;
    let n_agents = j["meta"]["n_agents"].as_u64().unwrap() as usize;
    let batch = j["meta"]["batch"].as_u64().unwrap() as usize;

    let mut m: HashMap<String, FlatTensor> = HashMap::new();
    for (k, v) in j["params"].as_object().unwrap() {
        m.insert(k.clone(), tensor(v));
    }
    let w = SheafWeights::from_flat(&m, SheafConfig::default()).expect("load sheaf weights");

    let patches = f32s(&j["inputs"]["patches"]);
    let ei_data: Vec<i64> = j["inputs"]["edge_indices"]["data"].as_array().unwrap().iter().map(|x| x.as_i64().unwrap()).collect();
    let edges: Vec<(usize, usize)> = ei_data.chunks(2).map(|c| (c[0] as usize, c[1] as usize)).collect();
    let np = f32s(&j["inputs"]["node_positions"]);
    let node_pos: Vec<(f32, f32)> = np.chunks(2).map(|c| (c[0], c[1])).collect();

    // eager (already JAX-validated) and traced, same inputs
    let eager = forward(&w, &patches, &edges, &node_pos, n_agents, batch, k_iters);
    let (tx, tl) = traced_forward(&w, &patches, &edges, &node_pos, n_agents, batch, k_iters);

    let ref_logits = f32s(&j["outputs"]["logits"]);
    let ref_x = f32s(&j["outputs"]["final_x"]);

    // traced vs JAX reference
    let dx_ref = max_abs_diff(&tx, &ref_x);
    let dl_ref = max_abs_diff(&tl, &ref_logits);
    // traced vs eager (both in-SDK; should be near-identical modulo f32 order)
    let dx_eager = max_abs_diff(&tx, &eager.final_x);
    let dl_eager = max_abs_diff(&tl, &eager.logits);
    println!("traced vs JAX : final_x max|Δ|={dx_ref:.3e}  logits max|Δ|={dl_ref:.3e}");
    println!("traced vs eager: final_x max|Δ|={dx_eager:.3e}  logits max|Δ|={dl_eager:.3e}");

    assert!(dx_ref < 5e-3, "traced final_x vs JAX: {dx_ref:.3e}");
    assert!(dl_ref < 1e-2, "traced logits vs JAX: {dl_ref:.3e}");
    assert!(dx_eager < 1e-3, "traced final_x vs eager: {dx_eager:.3e}");
    assert!(dl_eager < 1e-3, "traced logits vs eager: {dl_eager:.3e}");
}
