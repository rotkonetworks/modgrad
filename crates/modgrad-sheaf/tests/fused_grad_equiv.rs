//! The fused, hand-differentiated ADMM core (`fused.rs`, wrapped by
//! `traced::value_and_grad_fused`) must reproduce the tape's training-step loss
//! and gradients (`train::train_step`, itself pinned to JAX) on real mazes.
//! This is the reference the GPU kernel is validated against, so it is checked
//! with the trained checkpoint (realistic operating point: active prox kinks,
//! clamps, non-trivial LoRA) AND scratch init, at a random-K-like K.

use modgrad_sheaf::config::SheafConfig;
use modgrad_sheaf::fused::FusedTopo;
use modgrad_sheaf::maze::{label_patches, patchify};
use modgrad_sheaf::ops::{inverse_softplus, softplus};
use modgrad_sheaf::traced::{CpuCore, value_and_grad_fused};
use modgrad_sheaf::train::{MazeGraph, MazeSplit, init_params, load_checkpoint, train_step};

const BENCH: &str = "/steam/rotko/modgrad/benchmarks/maze_vs_sakana_v1";

fn rel_err(a: &[f32], b: &[f32]) -> f32 {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (x, y) in a.iter().zip(b) {
        num += ((x - y) as f64).powi(2);
        den += (*y as f64).powi(2);
    }
    (num.sqrt() / den.sqrt().max(1e-12)) as f32
}

fn check(params: &[modgrad_autograd::Tensor], rho_raw: f32, k: usize, window: usize, tol: f32, label: &str) {
    let cfg = SheafConfig::default();
    let split = MazeSplit::load(&format!("{BENCH}/mazes_test.json")).expect("maze split");
    let graph = MazeGraph::build(&cfg, split.h, split.w, split.stride, split.connectivity);
    let rho = softplus(rho_raw + inverse_softplus(cfg.rho_init));
    let idx = [3usize, 17, 40];
    let (ref_loss, ref_g) = train_step(params, &split, &graph, &cfg, rho, &idx, k, window);

    let cells = split.h * split.w;
    let mut patches = Vec::new();
    let mut targets = Vec::new();
    for &mi in &idx {
        let toks: Vec<usize> = split.tokens[mi * cells..(mi + 1) * cells].iter().map(|&t| t as usize).collect();
        let labs: Vec<usize> = split.labels[mi * cells..(mi + 1) * cells].iter().map(|&t| t as usize).collect();
        patches.extend(patchify(&cfg, &toks, 1, split.h, split.w, &graph.centers));
        targets.extend(label_patches(&cfg, &labs, 1, split.h, split.w, &graph.centers));
    }
    let mut core = CpuCore { topo: FusedTopo::build(&graph.edges, &graph.node_pos, graph.n_agents, &cfg) };
    let (loss, g) =
        value_and_grad_fused(&mut core, params, &patches, &targets, &cfg, rho, graph.n_agents, idx.len(), k, window);

    let lrel = ((loss - ref_loss) / ref_loss).abs();
    println!("[{label}] K={k} W={window} loss tape {ref_loss:.7} fused {loss:.7} (rel {lrel:.2e})");
    assert!(lrel < 1e-5, "[{label}] loss mismatch");
    let all_a: Vec<f32> = g.iter().flat_map(|t| t.data.clone()).collect();
    let all_b: Vec<f32> = ref_g.iter().flat_map(|t| t.data.clone()).collect();
    let mut worst = 0.0f32;
    for (i, (a, b)) in g.iter().zip(&ref_g).enumerate() {
        let e = rel_err(&a.data, &b.data);
        worst = worst.max(e);
        println!("  param {i:2} [{}x{}] rel {e:.2e}", b.rows, b.cols);
    }
    let global = rel_err(&all_a, &all_b);
    println!("[{label}] global grad rel err {global:.2e}, worst tensor {worst:.2e}");
    assert!(global < tol, "[{label}] global grad rel err {global:.2e} >= {tol:.0e}");
}

#[test]
fn fused_matches_tape_trained_checkpoint() {
    let cfg = SheafConfig::default();
    let (params, rho_raw) = load_checkpoint(&format!("{BENCH}/sheaf_weights.json"), &cfg).expect("ckpt");
    check(&params, rho_raw, 6, 4, 1e-5, "trained");
    check(&params, rho_raw, 27, 4, 1e-4, "trained-K27");
}

#[test]
fn fused_matches_tape_scratch_init() {
    let cfg = SheafConfig::default();
    let (params, rho_raw) = init_params(&cfg, 7);
    check(&params, rho_raw, 15, 4, 1e-5, "scratch");
}
