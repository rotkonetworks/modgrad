//! The learnable ADMM penalty `rho = softplus(rho_raw + invsp(rho_init))`
//! (reference `rho_learnable: True`):
//!
//! 1. the tape's d loss / d rho_raw matches central finite differences on the
//!    full maze forward (encode → K ADMM sweeps → CG → decode). The tight check
//!    uses the smooth (kink-free) x-update, where FD is valid; the real model's
//!    L1-prox / clamp kinks make FD only approximately valid, so that one is
//!    reported with a loose bound;
//! 2. a short CPU training run actually moves rho_raw (it is in AdamW, the
//!    global clip, EMA and the checkpoint).

use std::collections::HashMap;

use modgrad_autograd::{Tape, Tensor, Var};
use modgrad_sheaf::config::SheafConfig;
use modgrad_sheaf::traced::{
    RHO_PARAM, build_topo, loss_logits, param_tensors, rho_from_params, set_smooth_x, value_and_grad_logits,
};
use modgrad_sheaf::train::{KSchedule, MazeSplit, TrainConfig, fit, load_checkpoint};
use modgrad_sheaf::weights::{FlatTensor, SheafWeights};
use serde_json::Value;

const BENCH: &str = "/steam/rotko/modgrad/benchmarks/maze_vs_sakana_v1";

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
/// Linear loss in the logits (fixed pseudo-random coefficients): no output-side
/// curvature, a non-trivial cotangent into every logit.
fn linear_loss(t: &mut Tape, logits: &[Var]) -> Var {
    let mut acc: Option<Var> = None;
    for (bi, &lg) in logits.iter().enumerate() {
        let (r, c) = (t.val(lg).rows, t.val(lg).cols);
        let cdata: Vec<f32> = (0..r * c).map(|i| coeff(bi, i)).collect();
        let cleaf = t.leaf(Tensor::from_slice(&cdata, r, c));
        let prod = t.mul(lg, cleaf);
        let s = t.sum(prod);
        acc = Some(match acc {
            None => s,
            Some(a) => t.add(a, s),
        });
    }
    acc.unwrap()
}

struct Fx {
    params: Vec<Tensor>,
    patches: Vec<f32>,
    topo: modgrad_sheaf::traced::EdgeTopoV,
    cfg: SheafConfig,
    n_agents: usize,
    batch: usize,
}

fn fixture() -> Fx {
    let raw = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/maze_forward.json")).unwrap();
    let j: Value = serde_json::from_str(&raw).unwrap();
    let mut m: HashMap<String, FlatTensor> = HashMap::new();
    for (k, v) in j["params"].as_object().unwrap() {
        m.insert(k.clone(), tensor(v));
    }
    let cfg = SheafConfig::default();
    let w = SheafWeights::from_flat(&m, cfg.clone()).expect("fixture weights");
    let ei: Vec<i64> = j["inputs"]["edge_indices"]["data"].as_array().unwrap().iter().map(|x| x.as_i64().unwrap()).collect();
    let edges: Vec<(usize, usize)> = ei.chunks(2).map(|c| (c[0] as usize, c[1] as usize)).collect();
    let np = f32s(&j["inputs"]["node_positions"]);
    let node_pos: Vec<(f32, f32)> = np.chunks(2).map(|c| (c[0], c[1])).collect();
    Fx {
        params: param_tensors(&w),
        patches: f32s(&j["inputs"]["patches"]),
        topo: build_topo(&edges, &node_pos, &cfg),
        n_agents: j["meta"]["n_agents"].as_u64().unwrap() as usize,
        batch: j["meta"]["batch"].as_u64().unwrap() as usize,
        cfg,
    }
}

/// (analytic, central-FD) d loss / d rho_raw at `rho_raw`, K sweeps.
fn rho_grad_vs_fd(fx: &Fx, rho_raw: f32, k: usize, eps: f32) -> (f32, f32) {
    let mut p = fx.params.clone();
    p[RHO_PARAM].data[0] = rho_raw;
    let (_l, g) = value_and_grad_logits(&p, &fx.patches, &fx.topo, &fx.cfg, fx.n_agents, fx.batch, k, linear_loss);
    let at = |v: f32| -> f64 {
        let mut q = p.clone();
        q[RHO_PARAM].data[0] = v;
        loss_logits(&q, &fx.patches, &fx.topo, &fx.cfg, fx.n_agents, fx.batch, k, linear_loss) as f64
    };
    let fd = (at(rho_raw + eps) - at(rho_raw - eps)) / (2.0 * eps as f64);
    (g[RHO_PARAM].data[0], fd as f32)
}

#[test]
fn rho_grad_matches_finite_diff_smooth() {
    let fx = fixture();
    set_smooth_x(true);
    let mut worst = 0.0f32;
    for &(k, rho_raw) in &[(2usize, 0.0f32), (2, 0.5), (6, 0.0), (6, -0.4)] {
        let (ana, fd) = rho_grad_vs_fd(&fx, rho_raw, k, 1e-2);
        let rel = (ana - fd).abs() / fd.abs().max(1e-3);
        println!("smooth K={k} rho_raw={rho_raw:+.2}: analytic {ana:+.6e}  fd {fd:+.6e}  rel {rel:.2e}");
        assert!(ana != 0.0, "rho gradient is exactly zero — rho is not on the tape");
        worst = worst.max(rel);
    }
    set_smooth_x(false);
    assert!(worst < 5e-3, "d/d rho_raw vs finite differences: rel {worst:.2e}");
}

#[test]
fn rho_grad_matches_finite_diff_real_model() {
    // The real x-update has L1-prox / clamp kinks; at K=2 on the fixture the FD
    // step rarely crosses one, so this agrees closely but is only a loose check.
    let fx = fixture();
    set_smooth_x(false);
    let (ana, fd) = rho_grad_vs_fd(&fx, 0.0, 2, 1e-2);
    let rel = (ana - fd).abs() / fd.abs().max(1e-3);
    println!("real-model K=2: analytic {ana:+.6e}  fd {fd:+.6e}  rel {rel:.2e}");
    assert!(rel < 5e-2, "d/d rho_raw (real model) vs FD: rel {rel:.2e}");
}

#[test]
fn rho_moves_in_short_training_run() {
    let cfg = SheafConfig::default();
    let Ok(split) = MazeSplit::load(&format!("{BENCH}/mazes_test.json")) else {
        panic!("{BENCH}/mazes_test.json missing (untracked benchmark data)");
    };
    let train = split.take(64);
    let val = MazeSplit::load(&format!("{BENCH}/mazes_test.json")).unwrap().take(8);
    let mut params = load_checkpoint(&format!("{BENCH}/sheaf_weights.json"), &cfg).expect("ckpt");
    let raw0 = params[RHO_PARAM].data[0];
    let rho0 = rho_from_params(&params, &cfg);
    let tc = TrainConfig {
        epochs: 3,
        batch_size: 8,
        warmup_steps: 1,
        k_schedule: KSchedule::Uniform { min: 4, max: 8 },
        k_eval: 8,
        eval_n: 8,
        val_every: 1000,
        ..TrainConfig::default()
    };
    let out = std::env::temp_dir().join("modgrad_sheaf_rho_moves");
    let _ = fit(&mut params, &train, &val, &cfg, &tc, out.to_str().unwrap());
    let raw1 = params[RHO_PARAM].data[0];
    let rho1 = rho_from_params(&params, &cfg);
    println!("24 AdamW steps @ lr 3e-4: rho_raw {raw0:+.6} -> {raw1:+.6}  rho {rho0:.6} -> {rho1:.6}");
    assert!((raw1 - raw0).abs() > 1e-3, "rho_raw did not move: {raw0} -> {raw1}");
    // and it round-trips through the checkpoint the run wrote
    let last = load_checkpoint(out.join("sheaf_native_last.json").to_str().unwrap(), &cfg).unwrap();
    assert_eq!(last[RHO_PARAM].data[0], raw1, "checkpoint must carry the trained rho_raw");
}
