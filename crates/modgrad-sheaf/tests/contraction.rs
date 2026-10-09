//! PIECE 0 MEASUREMENT: is the trained Sheaf-ADMM forward actually a contraction?
//!
//! The implicit-diff fixed-point primitive (piece 1) only gives a correct
//! gradient if the forward map converges — its Neumann backward `v ← ḡ + Jᵀv`
//! converges iff the sweep Jacobian has spectral radius `ρ(J) < 1`. The deployed
//! model reads out at K≈32 and DEGRADES when run longer, which suggests it does
//! NOT sit at a fixed point. This measures `ρ(J)` on the real checkpoint + real
//! mazes so we know, empirically, how far from contractive it is — the number
//! that tells piece 0 how much damping (if any) it must add. Report-only (no
//! assertion): it's a diagnostic, and it SKIPS if the checkpoint isn't present.

use std::collections::HashMap;

use modgrad_sheaf::config::SheafConfig;
use modgrad_sheaf::maze::{build_edges, grid_agent_centers, patchify};
use modgrad_sheaf::traced::{admm_spectral_radius, admm_spectral_radius_damped, Damping};
use modgrad_sheaf::weights::{FlatTensor, SheafWeights};
use serde_json::Value;

const BENCH: &str = "/steam/rotko/modgrad/benchmarks/maze_vs_sakana_v1";

fn tensor(v: &Value) -> FlatTensor {
    FlatTensor {
        shape: v["shape"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect(),
        data: v["data"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect(),
    }
}

fn load_weights() -> Option<(SheafWeights, SheafConfig)> {
    let weights = std::env::var("MG_WEIGHTS").unwrap_or_else(|_| format!("{BENCH}/sheaf_weights.json"));
    if !std::path::Path::new(&weights).exists() {
        eprintln!("SKIP: {weights} not present (export the JAX checkpoint first)");
        return None;
    }
    let j: Value = serde_json::from_str(&std::fs::read_to_string(&weights).unwrap()).unwrap();
    let mut m: HashMap<String, FlatTensor> = HashMap::new();
    for (k, v) in j.get("params").unwrap_or(&j).as_object().unwrap() {
        m.insert(k.clone(), tensor(v));
    }
    let cfg = SheafConfig::default();
    let w = SheafWeights::from_flat(&m, cfg.clone()).expect("load sheaf weights");
    Some((w, cfg))
}

/// Load one split's maze geometry + patches. Returns (n_agents, edges, node_pos, patches, batch).
#[allow(clippy::type_complexity)]
fn load_split(cfg: &SheafConfig, split: &str) -> Option<(usize, Vec<(usize, usize)>, Vec<(f32, f32)>, Vec<f32>, usize)> {
    let path = format!("{BENCH}/mazes_{split}.json");
    if !std::path::Path::new(&path).exists() {
        return None;
    }
    let mz: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let (h, w_) = (mz["h"].as_u64().unwrap() as usize, mz["w"].as_u64().unwrap() as usize);
    let (stride, conn) = (mz["stride"].as_u64().unwrap() as usize, mz["connectivity"].as_u64().unwrap() as usize);
    let batch = mz["batch"].as_u64().unwrap() as usize;
    let tokens: Vec<usize> = mz["tokens"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
    let centers = grid_agent_centers(h, w_, stride, cfg.patch);
    let edges = build_edges(&centers, stride, conn);
    let node_pos: Vec<(f32, f32)> = centers.iter().map(|&(r, c)| (r as f32, c as f32)).collect();
    let patches = patchify(cfg, &tokens, batch, h, w_, &centers);
    Some((centers.len(), edges, node_pos, patches, batch))
}

#[test]
fn measure_admm_contraction_factor() {
    let weights = std::env::var("MG_WEIGHTS").unwrap_or_else(|_| format!("{BENCH}/sheaf_weights.json"));
    if !std::path::Path::new(&weights).exists() {
        eprintln!("SKIP: {weights} not present (export the JAX checkpoint first)");
        return;
    }
    let j: Value = serde_json::from_str(&std::fs::read_to_string(&weights).unwrap()).unwrap();
    let mut m: HashMap<String, FlatTensor> = HashMap::new();
    for (k, v) in j.get("params").unwrap_or(&j).as_object().unwrap() {
        m.insert(k.clone(), tensor(v));
    }
    let cfg = SheafConfig::default();
    let w = SheafWeights::from_flat(&m, cfg.clone()).expect("load sheaf weights");

    // Measure on in-distribution ("test") and the two OOD splits — the whole
    // point is whether contractivity holds as the graph grows.
    let splits: Vec<String> = std::env::var("MG_SPLITS")
        .ok()
        .map(|s| s.split(',').map(|x| x.trim().to_string()).collect())
        .unwrap_or_else(|| vec!["test".into(), "test_ood_2x".into(), "test_ood_4x".into()]);
    // Warm-up K to reach the operating point before measuring the Jacobian there.
    let k_warm: usize = std::env::var("MG_KWARM").ok().and_then(|s| s.parse().ok()).unwrap_or(32);
    let power_iters: usize = std::env::var("MG_POWER").ok().and_then(|s| s.parse().ok()).unwrap_or(50);
    let n_batch: usize = std::env::var("MG_NBATCH").ok().and_then(|s| s.parse().ok()).unwrap_or(4);

    println!("\nADMM contraction factor ρ(J) at K_warm={k_warm}  (power_iters={power_iters}):");
    for split in &splits {
        let path = format!("{BENCH}/mazes_{split}.json");
        if !std::path::Path::new(&path).exists() {
            println!("  {split:14} (no maze file)");
            continue;
        }
        let mz: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let (h, w_) = (mz["h"].as_u64().unwrap() as usize, mz["w"].as_u64().unwrap() as usize);
        let (stride, conn) = (mz["stride"].as_u64().unwrap() as usize, mz["connectivity"].as_u64().unwrap() as usize);
        let batch = mz["batch"].as_u64().unwrap() as usize;
        let tokens: Vec<usize> = mz["tokens"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();

        let centers = grid_agent_centers(h, w_, stride, cfg.patch);
        let edges = build_edges(&centers, stride, conn);
        let node_pos: Vec<(f32, f32)> = centers.iter().map(|&(r, c)| (r as f32, c as f32)).collect();
        let n_agents = centers.len();
        let patches = patchify(&cfg, &tokens, batch, h, w_, &centers);

        let nb = n_batch.min(batch);
        let mut rho_sum = 0.0f32;
        let mut rho_max = 0.0f32;
        let mut last_ratio = 0.0f32;
        for bi in 0..nb {
            let rep = admm_spectral_radius(&w, &patches, &edges, &node_pos, n_agents, batch, bi, k_warm, power_iters);
            rho_sum += rep.rho;
            rho_max = rho_max.max(rep.rho);
            if let Some(&r) = rep.resid_ratios.last() {
                last_ratio += r;
            }
        }
        println!(
            "  {split:14} n_agents={n_agents:4}  ρ(J) mean {:.4}  max {:.4}   fwd resid-ratio(last) {:.4}   [{}]",
            rho_sum / nb as f32,
            rho_max,
            last_ratio / nb as f32,
            if rho_max < 1.0 { "CONTRACTIVE ✓" } else { "NOT contractive ✗" }
        );
    }
}

/// PIECE-0 SEARCH: sweep damping knobs and report ρ(J), to find the setting that
/// pulls the sweep below 1 (contractive) so the implicit-diff backend applies.
/// In-distribution split by default (fast); `MG_SPLITS`/`MG_NBATCH`/`MG_KWARM`
/// override. Report-only.
#[test]
fn sweep_damping_for_contraction() {
    let Some((w, cfg)) = load_weights() else { return };
    let split = std::env::var("MG_SPLITS").unwrap_or_else(|_| "test".into());
    let Some((n_agents, edges, node_pos, patches, batch)) = load_split(&cfg, &split) else {
        println!("no maze file for split {split}");
        return;
    };
    let k_warm: usize = std::env::var("MG_KWARM").ok().and_then(|s| s.parse().ok()).unwrap_or(32);
    let power: usize = std::env::var("MG_POWER").ok().and_then(|s| s.parse().ok()).unwrap_or(40);
    let nb: usize = std::env::var("MG_NBATCH").ok().and_then(|s| s.parse().ok()).unwrap_or(2).min(batch);

    // (rho_scale, dual_eta, km_lambda)
    let configs: Vec<(f32, f32, f32)> = vec![
        (1.0, 1.0, 1.0), // native (baseline)
        (1.5, 1.0, 1.0),
        (2.0, 1.0, 1.0),
        (3.0, 1.0, 1.0),
        (5.0, 1.0, 1.0),
        (1.0, 0.7, 1.0),
        (1.0, 0.5, 1.0),
        (1.0, 1.0, 0.7),
        (1.0, 1.0, 0.5),
        (2.0, 0.7, 1.0),
        (2.0, 0.5, 0.7),
    ];

    println!("\nPiece-0 damping sweep  split={split}  n_agents={n_agents}  K_warm={k_warm}  (mean over {nb} mazes):");
    println!("  {:>9} {:>8} {:>9}  {:>10}   {}", "rho_scale", "dual_eta", "km_lambda", "rho(J)", "verdict");
    for (rs, de, kl) in configs {
        let damp = Damping { rho_scale: rs, dual_eta: de, km_lambda: kl };
        let mut rho_sum = 0.0f32;
        let mut rho_max = 0.0f32;
        for bi in 0..nb {
            let rep = admm_spectral_radius_damped(
                &w, &patches, &edges, &node_pos, n_agents, batch, bi, k_warm, power, damp,
            );
            rho_sum += rep.rho;
            rho_max = rho_max.max(rep.rho);
        }
        let mean = rho_sum / nb as f32;
        println!(
            "  {rs:>9.2} {de:>8.2} {kl:>9.2}  {mean:>10.4}   {}",
            if rho_max < 1.0 { "CONTRACTIVE ✓" } else { "expands ✗" }
        );
    }
    // Reference: the native factor via the default entry point (sanity).
    let base = admm_spectral_radius(&w, &patches, &edges, &node_pos, n_agents, batch, 0, k_warm, power);
    println!("  (native ρ single-maze sanity: {:.4})", base.rho);
}
