//! Native maze solve: load a REAL trained checkpoint + real held-out mazes, run the
//! whole pipeline in the Rust engine (patchify → traced forward → reassemble →
//! solved), and report solve rate — including OOD (2×/4× larger than training).
//! This is the end goal: a generalizing maze solver running natively. Skips unless
//! benchmarks/.../sheaf_weights.json is present (exported from the JAX checkpoint).

use std::collections::HashMap;

use modgrad_sheaf::config::SheafConfig;
use modgrad_sheaf::maze::{build_edges, grid_agent_centers, patchify, reassemble_argmax, solved};
use modgrad_sheaf::traced::traced_forward;
use modgrad_sheaf::weights::{FlatTensor, SheafWeights};
use serde_json::Value;

const BENCH: &str = "/steam/rotko/modgrad/benchmarks/maze_vs_sakana_v1";
fn weights_path() -> String {
    std::env::var("MG_WEIGHTS")
        .unwrap_or_else(|_| format!("{BENCH}/sheaf_weights.json"))
}

fn tensor(v: &Value) -> FlatTensor {
    FlatTensor {
        shape: v["shape"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect(),
        data: v["data"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect(),
    }
}

fn solve_split(w: &SheafWeights, cfg: &SheafConfig, split: &str, k_iters: usize) -> Option<(usize, usize)> {
    let path = format!("{BENCH}/mazes_{split}.json");
    if !std::path::Path::new(&path).exists() {
        return None;
    }
    let j: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let (h, w_) = (j["h"].as_u64().unwrap() as usize, j["w"].as_u64().unwrap() as usize);
    let (stride, conn) = (j["stride"].as_u64().unwrap() as usize, j["connectivity"].as_u64().unwrap() as usize);
    let batch = j["batch"].as_u64().unwrap() as usize;
    let tokens: Vec<usize> = j["tokens"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
    let labels: Vec<usize> = j["labels"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();

    let centers = grid_agent_centers(h, w_, stride, cfg.patch);
    let edges = build_edges(&centers, stride, conn);
    let node_pos: Vec<(f32, f32)> = centers.iter().map(|&(r, c)| (r as f32, c as f32)).collect();
    let n_agents = centers.len();
    let patches = patchify(cfg, &tokens, batch, h, w_, &centers);

    let (_fx, logits) = traced_forward(w, &patches, &edges, &node_pos, n_agents, batch, k_iters);
    let pred = reassemble_argmax(cfg, &logits, batch, h, w_, &centers);

    let cells = h * w_;
    let mut solved_count = 0;
    let mut cell_hits = 0usize;
    for b in 0..batch {
        let p = &pred[b * cells..(b + 1) * cells];
        let l = &labels[b * cells..(b + 1) * cells];
        if solved(p, l) {
            solved_count += 1;
        }
        cell_hits += p.iter().zip(l).filter(|&(&a, &b)| a == b).count();
    }
    let cell_acc = 100.0 * cell_hits as f32 / (batch * cells) as f32;

    // If a JAX prediction dump exists for this split, measure native-vs-JAX cell
    // agreement — validates the whole native pipeline (patchify->forward->reassemble)
    // against the reference, independent of how well-trained the model is.
    let jax_path = format!("{BENCH}/jax_pred_{split}.json");
    let agree = if std::path::Path::new(&jax_path).exists() {
        let jj: Value = serde_json::from_str(&std::fs::read_to_string(&jax_path).unwrap()).unwrap();
        let jpred: Vec<usize> = jj["pred"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
        let hits = pred.iter().zip(&jpred).filter(|&(&a, &b)| a == b).count();
        Some(100.0 * hits as f32 / pred.len() as f32)
    } else {
        None
    };
    println!(
        "  {split:14} {solved_count}/{batch} solved | cell_acc {cell_acc:.2}%{}",
        agree.map(|a| format!(" | native≈JAX {a:.2}%")).unwrap_or_default()
    );
    Some((solved_count, batch))
}

#[test]
fn native_maze_solve_rate() {
    let weights = weights_path();
    if !std::path::Path::new(&weights).exists() {
        eprintln!("SKIP: {weights} not present (export the JAX checkpoint first)");
        return;
    }
    let j: Value = serde_json::from_str(&std::fs::read_to_string(&weights).unwrap()).unwrap();
    let mut m: HashMap<String, FlatTensor> = HashMap::new();
    let params = j.get("params").unwrap_or(&j).as_object().unwrap();
    for (k, v) in params {
        m.insert(k.clone(), tensor(v));
    }
    let cfg = SheafConfig::default();
    let w = SheafWeights::from_flat(&m, cfg.clone()).expect("load sheaf weights");

    // K_eval sweep: bigger OOD mazes need more ADMM sweeps to propagate info across
    // the larger graph ("think longer"). MG_KS="32,64,128" overrides; default 32.
    let ks: Vec<usize> = std::env::var("MG_KS")
        .ok()
        .map(|s| s.split(',').filter_map(|x| x.trim().parse().ok()).collect())
        .unwrap_or_else(|| vec![32]);
    let splits: Vec<String> = std::env::var("MG_SPLITS")
        .ok()
        .map(|s| s.split(',').map(|x| x.trim().to_string()).collect())
        .unwrap_or_else(|| vec!["test".into(), "test_ood_2x".into(), "test_ood_4x".into()]);
    for k_iters in ks {
        println!("Native Sheaf-ADMM solve (K={k_iters}):");
        for split in &splits {
            solve_split(&w, &cfg, split, k_iters);
        }
    }
}
