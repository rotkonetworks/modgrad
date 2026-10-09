//! Run a trained Sheaf-ADMM maze model over an eval batch, in-SDK.
//!
//! Usage: cargo run -p modgrad-sheaf --example solve -- <weights.json> <mazes.json> [K]
//!
//! `weights.json`: flat `{params: {name: {shape,data}}}` from `export_ckpt.py`.
//! `mazes.json`:   `{batch,H,W,tokens,labels}` from `dump_eval_batch.py`.
//! Prints per-maze solve (exact path-set match) and mean cell accuracy.

use std::collections::HashMap;

use modgrad_sheaf::config::SheafConfig;
use modgrad_sheaf::forward::forward;
use modgrad_sheaf::maze::{build_edges, grid_agent_centers, patchify, reassemble_argmax, solved};
use modgrad_sheaf::weights::{FlatTensor, SheafWeights};
use serde_json::Value;

fn tensor(v: &Value) -> FlatTensor {
    FlatTensor {
        shape: v["shape"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect(),
        data: v["data"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect(),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: solve <weights.json> <mazes.json> [K]");
        std::process::exit(2);
    }
    let k_iters: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(100);

    let wj: Value = serde_json::from_str(&std::fs::read_to_string(&args[1]).unwrap()).unwrap();
    let mut m: HashMap<String, FlatTensor> = HashMap::new();
    for (k, v) in wj["params"].as_object().unwrap() {
        m.insert(k.clone(), tensor(v));
    }
    let cfg = SheafConfig::default();
    let w = SheafWeights::from_flat(&m, cfg.clone()).expect("load sheaf weights");

    let mj: Value = serde_json::from_str(&std::fs::read_to_string(&args[2]).unwrap()).unwrap();
    let batch = mj["batch"].as_u64().unwrap() as usize;
    let (h, ww) = (mj["H"].as_u64().unwrap() as usize, mj["W"].as_u64().unwrap() as usize);
    let tokens: Vec<usize> = mj["tokens"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
    let labels: Vec<usize> = mj["labels"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();

    let centers = grid_agent_centers(h, ww, 2, cfg.patch);
    let edges = build_edges(&centers, 2, 8);
    let node_pos: Vec<(f32, f32)> = centers.iter().map(|&(y, x)| (y as f32, x as f32)).collect();
    let patches = patchify(&cfg, &tokens, batch, h, ww, &centers);

    let out = forward(&w, &patches, &edges, &node_pos, centers.len(), batch, k_iters);
    let pred = reassemble_argmax(&cfg, &out.logits, batch, h, ww, &centers);

    let cells = batch * h * ww;
    let correct = pred.iter().zip(&labels).filter(|(a, b)| a == b).count();
    let mut nsolved = 0usize;
    for bi in 0..batch {
        let s = bi * h * ww;
        if solved(&pred[s..s + h * ww], &labels[s..s + h * ww]) {
            nsolved += 1;
        }
    }
    println!("mazes={batch}  grid={h}x{ww}  K={k_iters}  agents={}", centers.len());
    println!("solved (exact path set): {nsolved}/{batch} = {:.1}%", 100.0 * nsolved as f32 / batch as f32);
    println!("cell accuracy: {:.2}%", 100.0 * correct as f32 / cells as f32);
}
