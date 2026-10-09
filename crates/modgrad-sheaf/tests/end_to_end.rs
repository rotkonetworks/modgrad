//! End-to-end I/O parity: raw maze tokens -> Rust patchify/graph -> forward ->
//! reassemble -> prediction, each stage checked against the JAX reference.

use std::collections::HashMap;

use modgrad_sheaf::config::SheafConfig;
use modgrad_sheaf::forward::forward;
use modgrad_sheaf::maze::{build_edges, grid_agent_centers, patchify, reassemble_argmax};
use modgrad_sheaf::weights::{FlatTensor, SheafWeights};
use serde_json::Value;

fn tensor(v: &Value) -> FlatTensor {
    FlatTensor {
        shape: v["shape"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect(),
        data: v["data"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect(),
    }
}
fn ints(v: &Value) -> Vec<i64> {
    v["data"].as_array().unwrap().iter().map(|x| x.as_i64().unwrap()).collect()
}
fn f32s(v: &Value) -> Vec<f32> {
    v["data"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect()
}

#[test]
fn maze_end_to_end_io_parity() {
    let raw = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/maze_forward.json")).unwrap();
    let j: Value = serde_json::from_str(&raw).unwrap();

    let k_iters = j["meta"]["K"].as_u64().unwrap() as usize;
    let batch = j["meta"]["batch"].as_u64().unwrap() as usize;
    let hw = j["inputs"]["image_hw"].as_array().unwrap();
    let (h, w) = (hw[0].as_u64().unwrap() as usize, hw[1].as_u64().unwrap() as usize);
    let stride = j["inputs"]["stride"].as_u64().unwrap() as usize;
    let conn = j["inputs"]["connectivity"].as_u64().unwrap() as usize;

    let cfg = SheafConfig::default();

    // --- graph parity ---
    let centers = grid_agent_centers(h, w, stride, cfg.patch);
    let ref_centers: Vec<(usize, usize)> = ints(&j["inputs"]["centers"]).chunks(2).map(|c| (c[0] as usize, c[1] as usize)).collect();
    assert_eq!(centers, ref_centers, "centers mismatch");

    let edges = build_edges(&centers, stride, conn);
    let ref_edges: Vec<(usize, usize)> = ints(&j["inputs"]["edge_indices"]).chunks(2).map(|c| (c[0] as usize, c[1] as usize)).collect();
    assert_eq!(edges, ref_edges, "edges mismatch (n={} vs {})", edges.len(), ref_edges.len());

    // --- patchify parity ---
    let tokens: Vec<usize> = ints(&j["inputs"]["tokens"]).iter().map(|&x| x as usize).collect();
    let patches = patchify(&cfg, &tokens, batch, h, w, &centers);
    let ref_patches = f32s(&j["inputs"]["patches"]);
    let pmax = patches.iter().zip(&ref_patches).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(pmax < 1e-6, "patchify mismatch: max|Δ|={pmax:.3e}");

    // --- forward + reassemble -> prediction parity ---
    let mut m: HashMap<String, FlatTensor> = HashMap::new();
    for (k, v) in j["params"].as_object().unwrap() {
        m.insert(k.clone(), tensor(v));
    }
    let wts = SheafWeights::from_flat(&m, cfg.clone()).expect("load sheaf weights");
    let node_pos: Vec<(f32, f32)> = centers.iter().map(|&(y, x)| (y as f32, x as f32)).collect();
    let out = forward(&wts, &patches, &edges, &node_pos, centers.len(), batch, k_iters);

    let pred = reassemble_argmax(&cfg, &out.logits, batch, h, w, &centers);
    let ref_pred: Vec<usize> = ints(&j["outputs"]["pred"]).iter().map(|&x| x as usize).collect();
    let mism = pred.iter().zip(&ref_pred).filter(|(a, b)| a != b).count();
    println!("prediction cells mismatched: {mism} / {}", pred.len());
    assert_eq!(mism, 0, "reassembled prediction mismatch in {mism} cells");
}
