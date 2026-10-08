//! The native training step = forward → softmax-CE → BPTT → AdamW update, the body
//! of an in-browser `sleep_step`. Proves the whole loop LEARNS: overfitting the
//! fixture batch to fixed pseudo-labels drives the loss down. K=2 (f32-stable).

use std::collections::HashMap;

use modgrad_autograd::{Tape, Var};
use modgrad_sheaf::config::SheafConfig;
use modgrad_sheaf::ops::{inverse_softplus, softplus};
use modgrad_sheaf::traced::{build_topo, param_tensors, value_and_grad_logits};
use modgrad_sheaf::weights::{FlatTensor, SheafWeights};
use modgrad_training::optim::{AdamW, Optimizer, OptimizerConfig};
use serde_json::Value;

fn tensor(v: &Value) -> FlatTensor {
    let shape = v["shape"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
    let data = v["data"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect();
    FlatTensor { shape, data }
}
fn f32s(v: &Value) -> Vec<f32> {
    v["data"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect()
}

#[test]
fn native_training_step_learns() {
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

    let (patch, nc) = (cfg.patch, cfg.num_classes);
    let cells_per_agent = patch * patch; // 9
    let rows = n_agents * cells_per_agent;
    // fixed deterministic pseudo-labels per batch element (one class per cell)
    let targets: Vec<Vec<usize>> = (0..batch)
        .map(|bi| (0..rows).map(|i| (i * 7 + bi * 3) % nc).collect())
        .collect();

    let ce = move |t: &mut Tape, logits: &[Var]| -> Var {
        let mut acc: Option<Var> = None;
        for (bi, &lg) in logits.iter().enumerate() {
            let cells = t.reshape(lg, rows, nc); // [n*9, 6]
            let l = t.softmax_cross_entropy(cells, targets[bi].clone());
            acc = Some(match acc { None => l, Some(a) => t.add(a, l) });
        }
        acc.unwrap()
    };

    let k_iters = 2usize;
    let (lr, clip) = (5e-3f32, 1.0f32);
    let opt_cfg = OptimizerConfig { lr, grad_clip: clip, weight_decay: 0.0, ..Default::default() };
    let mut params = param_tensors(&w);
    let mut states: Vec<_> = params.iter().map(|p| AdamW::init(p.data.len(), &opt_cfg)).collect();

    let (mut first, mut last) = (0.0f32, 0.0f32);
    for step in 0..40 {
        let cef = ce.clone();
        let (loss, grads) = value_and_grad_logits(&params, &patches, &topo, &cfg, rho, n_agents, batch, k_iters, cef);
        if step == 0 { first = loss; }
        last = loss;
        if step % 8 == 0 { println!("step {step:2}  loss {loss:.4}"); }
        for pi in 0..params.len() {
            let st = std::mem::replace(&mut states[pi], AdamW::init(0, &opt_cfg));
            states[pi] = AdamW::step(&mut params[pi].data, &grads[pi].data, st, lr, clip);
        }
    }
    println!("CE loss {first:.4} -> {last:.4}");
    assert!(last < first * 0.5, "training did not reduce loss: {first:.4} -> {last:.4}");
}
