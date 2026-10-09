//! ROCm training path vs the CPU tape (`--features rocm`; skipped otherwise).
//!
//! 1. `GpuCore` (fused ADMM kernels; encoder/decoder still on the CPU tape)
//!    through `value_and_grad_fused` must match the tape's `train_step`.
//! 2. `GpuTrainer` (the whole step device-resident) must match too.
//!
//! Real mazes, trained checkpoint and scratch init, K in the random-K range.
//!
//!   cargo test --release --features rocm -p modgrad-sheaf --test gpu_grad_equiv -- --nocapture --test-threads=1
#![cfg(feature = "rocm")]

use modgrad_autograd::Tensor;
use modgrad_sheaf::config::SheafConfig;
use modgrad_sheaf::fused::FusedTopo;
use modgrad_sheaf::gpu::{GpuCore, GpuTrainer};
use modgrad_sheaf::maze::{label_patches, patchify};
use modgrad_sheaf::traced::{RHO_PARAM, value_and_grad_fused};
use modgrad_sheaf::train::{MazeGraph, MazeSplit, init_params, load_checkpoint, train_step};

const BENCH: &str = "/steam/rotko/modgrad/benchmarks/maze_vs_sakana_v1";

fn rel(a: &[f32], b: &[f32]) -> f32 {
    let num: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
    let den: f64 = b.iter().map(|y| (*y as f64).powi(2)).sum();
    (num.sqrt() / den.sqrt().max(1e-12)) as f32
}

fn flat(g: &[Tensor]) -> Vec<f32> {
    g.iter().flat_map(|t| t.data.clone()).collect()
}

fn report(label: &str, loss: f32, g: &[Tensor], ref_loss: f32, ref_g: &[Tensor]) -> (f32, f32) {
    let lrel = ((loss - ref_loss) / ref_loss).abs();
    let grel = rel(&flat(g), &flat(ref_g));
    let worst = g.iter().zip(ref_g).map(|(a, b)| rel(&a.data, &b.data)).fold(0.0f32, f32::max);
    println!("[{label}] loss {loss:.7} vs tape {ref_loss:.7} (rel {lrel:.2e}) | grad global rel {grel:.2e}, worst tensor {worst:.2e}");
    (lrel, grel)
}

fn run(params: &[Tensor], k: usize, label: &str, tol: f32, rho_tol: f32) {
    let cfg = SheafConfig::default();
    let split = MazeSplit::load(&format!("{BENCH}/mazes_test.json")).expect("maze split");
    let graph = MazeGraph::build(&cfg, split.h, split.w, split.stride, split.connectivity);
    let idx: Vec<usize> = vec![3, 17, 40, 5, 63, 22, 9, 31];
    let window = 4;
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
    let topo = FusedTopo::build(&graph.edges, &graph.node_pos, graph.n_agents, &cfg);

    let mut core = GpuCore::new(&topo, &cfg, idx.len()).expect("GpuCore");
    let (l1, g1) =
        value_and_grad_fused(&mut core, params, &patches, &targets, &cfg, graph.n_agents, idx.len(), k, window);
    let (lr1, gr1) = report(&format!("{label} GpuCore"), l1, &g1, ref_loss, &ref_g);

    let mut tr = GpuTrainer::new(&topo, &cfg, params).expect("GpuTrainer");
    let (l2, g2) = tr.step(params, &patches, &targets, idx.len(), k, window).expect("gpu step");
    let (lr2, gr2) = report(&format!("{label} GpuTrainer"), l2, &g2, ref_loss, &ref_g);
    for (i, (a, b)) in g2.iter().zip(&ref_g).enumerate() {
        let e = rel(&a.data, &b.data);
        if e > tol {
            println!("   param {i:2} [{}x{}] rel {e:.2e}", b.rows, b.cols);
        }
    }
    assert!(lr1 < 1e-5 && gr1 < tol, "[{label}] GpuCore mismatch");
    assert!(lr2 < 1e-5 && gr2 < tol, "[{label}] GpuTrainer mismatch");
    // learnable ADMM penalty: d loss / d rho_raw (per-maze kernel partials,
    // block-summed on device, summed + softplus-chained on the host)
    let rr = ref_g[RHO_PARAM].data[0];
    assert!(rr != 0.0, "[{label}] tape rho grad is exactly zero");
    for (name, g) in [("GpuCore", &g1), ("GpuTrainer", &g2)] {
        let gr = g[RHO_PARAM].data[0];
        let rrel = (gr - rr).abs() / rr.abs();
        println!("[{label}] {name} d/d rho_raw {gr:.6e} vs tape {rr:.6e} (rel {rrel:.2e})");
        assert!(gr != 0.0, "[{label}] {name} rho grad exactly zero — stale code object or g_rho unwired");
        assert!(rrel < rho_tol, "[{label}] {name} rho grad rel {rrel:.2e} >= {rho_tol:.0e}");
    }
}

#[test]
fn gpu_matches_tape_trained() {
    let cfg = SheafConfig::default();
    let params = load_checkpoint(&format!("{BENCH}/sheaf_weights.json"), &cfg).expect("ckpt");
    run(&params, 6, "trained K=6", 1e-5, 1e-3);
    run(&params, 27, "trained K=27", 1e-4, 1e-2);
}

#[test]
fn gpu_matches_tape_scratch() {
    let cfg = SheafConfig::default();
    let mut params = init_params(&cfg, 7);
    params[RHO_PARAM].data[0] = 0.4; // off-init rho: exercises the softplus chain factor
    run(&params, 15, "scratch K=15", 1e-5, 1e-3);
}
