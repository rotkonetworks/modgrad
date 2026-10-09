//! The fused, hand-differentiated ADMM core (`fused.rs`, wrapped by
//! `traced::value_and_grad_fused`) must reproduce the tape's training-step loss
//! and gradients (`train::train_step`, itself pinned to JAX) on real mazes.
//! This is the reference the GPU kernel is validated against, so it is checked
//! with the trained checkpoint (realistic operating point: active prox kinks,
//! clamps, non-trivial LoRA) AND scratch init, at a random-K-like K.

use modgrad_sheaf::config::SheafConfig;
use modgrad_sheaf::fused::FusedTopo;
use modgrad_sheaf::maze::{label_patches, patchify};
use modgrad_sheaf::traced::{CpuCore, RHO_PARAM, value_and_grad_fused};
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

fn check(params: &[modgrad_autograd::Tensor], k: usize, window: usize, tol: f32, rho_tol: f32, label: &str) {
    let cfg = SheafConfig::default();
    let split = MazeSplit::load(&format!("{BENCH}/mazes_test.json")).expect("maze split");
    let graph = MazeGraph::build(&cfg, split.h, split.w, split.stride, split.connectivity);
    let idx = [3usize, 17, 40];
    let (ref_loss, ref_g) = train_step(params, &split, &graph, &cfg, &idx, k, window);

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
        value_and_grad_fused(&mut core, params, &patches, &targets, &cfg, graph.n_agents, idx.len(), k, window);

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
    // the learnable ADMM penalty: d loss / d rho_raw (a scalar summed over every
    // sweep/CG step, so it gets its own, looser check)
    let (gr, rr) = (g[RHO_PARAM].data[0], ref_g[RHO_PARAM].data[0]);
    let rrel = (gr - rr).abs() / rr.abs().max(1e-12);
    println!("[{label}] d/d rho_raw: tape {rr:.6e} fused {gr:.6e} (rel {rrel:.2e})");
    assert!(rr != 0.0, "[{label}] tape rho grad is exactly zero — rho not on the tape?");
    assert!(rrel < rho_tol, "[{label}] rho grad rel err {rrel:.2e} >= {rho_tol:.0e}");
}

#[test]
fn fused_matches_tape_trained_checkpoint() {
    let cfg = SheafConfig::default();
    let params = load_checkpoint(&format!("{BENCH}/sheaf_weights.json"), &cfg).expect("ckpt");
    check(&params, 6, 4, 1e-5, 1e-3, "trained");
    check(&params, 27, 4, 1e-4, 1e-2, "trained-K27");
}

#[test]
fn fused_matches_tape_scratch_init() {
    let cfg = SheafConfig::default();
    let mut params = init_params(&cfg, 7);
    params[RHO_PARAM].data[0] = 0.4; // off-init rho: exercises the softplus chain factor
    check(&params, 15, 4, 1e-5, 1e-3, "scratch");
}
