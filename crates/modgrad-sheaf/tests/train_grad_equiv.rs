//! Harness-vs-validated-path gradient equivalence, plus checkpoint round-trip.
//!
//! The training harness computes per-batch-element gradients on independent
//! tapes (rayon) and averages them. Gradients are linear in the loss, so this
//! must equal the JAX-validated shared-tape `value_and_grad_logits` gradient of
//! the batch-mean loss up to f32 reassociation. This test pins that identity on
//! the real fixture, so the harness can't silently perturb the validated grads.

use std::collections::HashMap;

use modgrad_autograd::{Tape, Var};
use modgrad_sheaf::config::SheafConfig;
use modgrad_sheaf::traced::{RHO_PARAM, build_topo, param_tensors, value_and_grad_logits, value_and_grad_logits_window};
use modgrad_sheaf::train::{load_checkpoint, params_to_flat_map, save_checkpoint};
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

struct Fixture {
    w: SheafWeights,
    patches: Vec<f32>,
    edges: Vec<(usize, usize)>,
    node_pos: Vec<(f32, f32)>,
    n_agents: usize,
    batch: usize,
}

fn load_fixture() -> Fixture {
    let raw = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/maze_forward.json")).unwrap();
    let j: Value = serde_json::from_str(&raw).unwrap();
    let n_agents = j["meta"]["n_agents"].as_u64().unwrap() as usize;
    let batch = j["meta"]["batch"].as_u64().unwrap() as usize;
    let mut m: HashMap<String, FlatTensor> = HashMap::new();
    for (k, v) in j["params"].as_object().unwrap() {
        m.insert(k.clone(), tensor(v));
    }
    let cfg = SheafConfig::default();
    let w = SheafWeights::from_flat(&m, cfg).expect("load sheaf weights");
    let patches = f32s(&j["inputs"]["patches"]);
    let ei: Vec<i64> = j["inputs"]["edge_indices"]["data"].as_array().unwrap().iter().map(|x| x.as_i64().unwrap()).collect();
    let edges: Vec<(usize, usize)> = ei.chunks(2).map(|c| (c[0] as usize, c[1] as usize)).collect();
    let np = f32s(&j["inputs"]["node_positions"]);
    let node_pos: Vec<(f32, f32)> = np.chunks(2).map(|c| (c[0], c[1])).collect();
    Fixture { w, patches, edges, node_pos, n_agents, batch }
}

/// Per-element patches slice in the `(agent*batch + bi)` layout, as batch=1.
fn element_patches(patches: &[f32], n_agents: usize, batch: usize, bi: usize, plen: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n_agents * plen];
    for n in 0..n_agents {
        let src = (n * batch + bi) * plen;
        out[n * plen..(n + 1) * plen].copy_from_slice(&patches[src..src + plen]);
    }
    out
}

#[test]
fn per_element_grad_accumulation_matches_shared_tape() {
    let fx = load_fixture();
    let cfg = fx.w.cfg.clone();
    let topo = build_topo(&fx.edges, &fx.node_pos, &cfg);
    let params = param_tensors(&fx.w);
    let (n, b, k) = (fx.n_agents, fx.batch, 2usize);
    let (ps, nc) = (cfg.patch, cfg.num_classes);
    let rows = n * ps * ps;
    let plen = cfg.patch_len();

    // fixed pseudo-labels (same construction as train_step.rs)
    let targets: Vec<Vec<usize>> = (0..b).map(|bi| (0..rows).map(|i| (i * 7 + bi * 3) % nc).collect()).collect();

    // (a) validated shared-tape path: batch-mean CE on ONE tape
    let tg = targets.clone();
    let shared_loss = move |t: &mut Tape, logits: &[Var]| -> Var {
        let mut acc: Option<Var> = None;
        for (bi, &lg) in logits.iter().enumerate() {
            let cells = t.reshape(lg, rows, nc);
            let l = t.softmax_cross_entropy(cells, tg[bi].clone());
            acc = Some(match acc {
                None => l,
                Some(a) => t.add(a, l),
            });
        }
        let a = acc.unwrap();
        t.scalar_mul(a, 1.0 / b as f32)
    };
    let (loss_shared, g_shared) =
        value_and_grad_logits(&params, &fx.patches, &topo, &cfg, n, b, k, shared_loss);

    // (b) harness path: per-element window(=1) tapes, averaged
    let mut g_accum: Vec<Vec<f32>> = params.iter().map(|p| vec![0.0f32; p.data.len()]).collect();
    let mut loss_accum = 0.0f32;
    for bi in 0..b {
        let ep = element_patches(&fx.patches, n, b, bi, plen);
        let tgt = targets[bi].clone();
        let loss_fn = move |t: &mut Tape, logits: &[Vec<Var>]| -> Var {
            let window = &logits[0];
            assert_eq!(window.len(), 1);
            let cells = t.reshape(window[0], rows, nc);
            t.softmax_cross_entropy(cells, tgt)
        };
        let (l, g) = value_and_grad_logits_window(&params, &ep, &topo, &cfg, n, 1, k, 1, loss_fn);
        loss_accum += l;
        for (acc, gi) in g_accum.iter_mut().zip(&g) {
            for (a, x) in acc.iter_mut().zip(&gi.data) {
                *a += x / b as f32;
            }
        }
    }
    loss_accum /= b as f32;

    println!("loss shared {loss_shared:.6} vs accumulated {loss_accum:.6}");
    assert!((loss_shared - loss_accum).abs() < 1e-4 * loss_shared.abs().max(1.0));

    let mut worst = 0.0f32;
    for (pi, gs) in g_shared.iter().enumerate() {
        for (a, bv) in gs.data.iter().zip(&g_accum[pi]) {
            let denom = a.abs().max(bv.abs()).max(1e-3);
            worst = worst.max((a - bv).abs() / denom);
        }
    }
    println!("worst grad rel diff = {worst:.3e}");
    assert!(worst < 1e-3, "per-element accumulation diverged from validated shared-tape grads: {worst:.3e}");
}

#[test]
fn window1_matches_final_only_path() {
    // value_and_grad_logits_window(loss_window=1) must be bit-identical in value
    // to value_and_grad_logits (the delegation refactor's safety net).
    let fx = load_fixture();
    let cfg = fx.w.cfg.clone();
    let topo = build_topo(&fx.edges, &fx.node_pos, &cfg);
    let params = param_tensors(&fx.w);
    let (n, b, k) = (fx.n_agents, fx.batch, 3usize);

    let sum_all = |t: &mut Tape, logits: &[Var]| -> Var {
        let mut acc: Option<Var> = None;
        for &lg in logits {
            let s = t.sum(lg);
            acc = Some(match acc {
                None => s,
                Some(a) => t.add(a, s),
            });
        }
        acc.unwrap()
    };
    let sum_all_w = |t: &mut Tape, logits: &[Vec<Var>]| -> Var {
        let mut acc: Option<Var> = None;
        for w in logits {
            for &lg in w {
                let s = t.sum(lg);
                acc = Some(match acc {
                    None => s,
                    Some(a) => t.add(a, s),
                });
            }
        }
        acc.unwrap()
    };
    let (l1, g1) = value_and_grad_logits(&params, &fx.patches, &topo, &cfg, n, b, k, sum_all);
    let (l2, g2) = value_and_grad_logits_window(&params, &fx.patches, &topo, &cfg, n, b, k, 1, sum_all_w);
    assert_eq!(l1, l2, "window=1 loss must be bit-identical");
    for (a, bt) in g1.iter().zip(&g2) {
        assert_eq!(a.data, bt.data, "window=1 grads must be bit-identical");
    }
    println!("window=1 == final-only: loss {l1:.6}, all grads bit-identical");
}

#[test]
fn checkpoint_roundtrip_preserves_params() {
    let fx = load_fixture();
    let cfg = fx.w.cfg.clone();
    let params = param_tensors(&fx.w);

    // name map -> SheafWeights -> param_tensors must reproduce the flat params
    let m = params_to_flat_map(&params);
    assert_eq!(m["rho_raw"].shape, Vec::<usize>::new(), "rho_raw exports as a scalar");
    let w2 = SheafWeights::from_flat(&m, cfg.clone()).expect("load sheaf weights");
    let params2 = param_tensors(&w2);
    assert_eq!(params.len(), params2.len());
    for (a, b) in params.iter().zip(&params2) {
        assert_eq!(a.data, b.data, "flat->named->flat must be exact");
    }

    // disk round-trip through the native_solve.rs schema (rho_raw included)
    let dir = std::env::temp_dir().join("modgrad_sheaf_ckpt_test");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("ckpt.json");
    let mut params_r = params.clone();
    params_r[RHO_PARAM].data[0] = 0.123; // a non-init rho must survive the trip
    save_checkpoint(path.to_str().unwrap(), &params_r).unwrap();
    let params3 = load_checkpoint(path.to_str().unwrap(), &cfg).unwrap();
    assert_eq!(params3[RHO_PARAM].data[0], 0.123);
    for (a, b) in params_r.iter().zip(&params3) {
        assert_eq!(a.data, b.data, "disk round-trip must be exact");
    }

    // a pre-learnable-rho checkpoint (no rho_raw key) loads with rho at init
    let mut m_old = params_to_flat_map(&params_r);
    m_old.remove("rho_raw");
    let w_old = SheafWeights::from_flat(&m_old, cfg.clone()).expect("old checkpoint loads");
    assert_eq!(w_old.rho_raw, 0.0);

    // missing / mis-shaped tensors are errors, not panics
    let mut m_bad = params_to_flat_map(&params);
    m_bad.remove("rm/R_N");
    let e = SheafWeights::from_flat(&m_bad, cfg.clone()).err().expect("missing tensor must error");
    assert!(e.contains("rm/R_N"), "{e}");
    let mut m_bad = params_to_flat_map(&params);
    m_bad.get_mut("MLPEncoderV2_0/dense/kernel").unwrap().shape = vec![1, 1];
    assert!(SheafWeights::from_flat(&m_bad, cfg.clone()).is_err(), "shape mismatch must error");
    let mut small = cfg.clone();
    small.enc_hidden = 128;
    assert!(SheafWeights::from_flat(&params_to_flat_map(&params), small).is_err(), "config mismatch must error");
    std::fs::write(&path, "{\"params\": {\"rho_raw\": {\"shape\": [], \"data\": [\"x\"]}}}").unwrap();
    assert!(load_checkpoint(path.to_str().unwrap(), &cfg).is_err(), "malformed data must error");
    println!("checkpoint round-trip exact ({} tensors incl. rho_raw)", params.len());
}
