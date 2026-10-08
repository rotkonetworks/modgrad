//! Throughput of the real maze training step (batch 128, windowed CE, BPTT),
//! for each available ADMM-core backend:
//!
//! - `tape`  — the validated per-maze tape path (`train::train_step`), the
//!   reference and default trainer;
//! - `fused` — encoder/decoder on the tape, ADMM core hand-differentiated on
//!   CPU (`fused.rs`);
//! - `gpucore` — same, ADMM core on ROCm, encoder/decoder still on the CPU
//!   tape (`--features rocm`);
//! - `gpu`   — the whole step device-resident (`gpu::GpuTrainer`);
//! - `opcost` — round-trip cost of ONE host-dispatched graph op (upload →
//!   kernel → download) at batch-128 sizes, for estimating a tape that
//!   dispatches its gather/scatter/bmv nodes to the GPU one by one.
//!
//! With `--features rocm` the tape's dense matmuls (≥64 dims) also dispatch to
//! ROCm with per-call transfers; set `MODGRAD_BACKEND=cpu` for pure-CPU
//! `tape`/`fused` numbers.
//!
//!   RAYON_NUM_THREADS=12 cargo run --release -p modgrad-sheaf --example bench_train_step
//!
//! Env: MG_MODES (tape,fused[,gpu]), MG_BS (128), MG_K (27 = mean of U[15,40]),
//! MG_WINDOW (4), MG_STEPS (3). Prints s/step per mode and the projected
//! wall-clock of the paper run (50 epochs × 80k rows / batch).

use std::time::Instant;

use modgrad_sheaf::config::SheafConfig;
use modgrad_sheaf::fused::FusedTopo;
use modgrad_sheaf::maze::{label_patches, patchify};
use modgrad_sheaf::ops::{inverse_softplus, softplus};
use modgrad_sheaf::traced::{AdmmCore, CpuCore, value_and_grad_fused};
use modgrad_sheaf::train::{MazeGraph, MazeSplit, init_params, train_step};

const BENCH: &str = "/steam/rotko/modgrad/benchmarks/maze_vs_sakana_v1";

fn env_or<T: std::str::FromStr>(key: &str, default: T) -> T {
    std::env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn time_it(steps: usize, mut f: impl FnMut()) -> f64 {
    f(); // warm
    let mut best = f64::MAX;
    for _ in 0..steps {
        let t0 = Instant::now();
        f();
        best = best.min(t0.elapsed().as_secs_f64());
    }
    best
}

#[allow(clippy::too_many_arguments)]
fn fused_step<C: AdmmCore>(
    core: &mut C,
    params: &[modgrad_autograd::Tensor],
    patches: &[f32],
    targets: &[usize],
    cfg: &SheafConfig,
    rho: f32,
    n: usize,
    bs: usize,
    k: usize,
    window: usize,
) -> f32 {
    value_and_grad_fused(core, params, patches, targets, cfg, rho, n, bs, k, window).0
}

/// Per-op cost of host-dispatched graph ops at batched (B mazes) sizes:
/// CPU op vs ROCm round trip (upload inputs → kernel → download output).
#[cfg(feature = "rocm")]
fn opcost(graph: &MazeGraph, bs: usize) {
    use modgrad_device::backend::ops as dops;
    use modgrad_device::backend::sheaf_hip as sh;
    use modgrad_sheaf::fused::batched_indices;
    let d = 10usize;
    let us: Vec<usize> = graph.edges.iter().map(|&(u, _)| u).collect();
    let idx = batched_indices(&us, graph.n_agents, bs);
    let (n, e) = (bs * graph.n_agents, idx.len());
    let x: Vec<f32> = (0..n * d).map(|i| (i as f32 * 0.37).sin()).collect();
    let w: Vec<f32> = (0..e * 5 * d).map(|i| (i as f32 * 0.11).cos()).collect();
    let mut out = vec![0.0f32; e * d];
    let mut out5 = vec![0.0f32; e * 5];
    let reps = 200;
    let cpu = modgrad_device::backend::CpuBackend::new();
    let t_cpu = time_it(3, || {
        for _ in 0..reps {
            let mut op = modgrad_device::backend::Op::GatherRows { x: &x, idx: &idx, out: &mut out, e, d };
            modgrad_device::backend::Backend::dispatch(&cpu, &mut op).unwrap();
        }
    }) / reps as f64;
    let t_cpu_bmv = time_it(3, || {
        for _ in 0..reps {
            let mut op = modgrad_device::backend::Op::BmvMm { x: &out, w: &w, out: &mut out5, e, m: 5, k: d };
            modgrad_device::backend::Backend::dispatch(&cpu, &mut op).unwrap();
        }
    }) / reps as f64;
    let xb = sh::alloc(n * d).unwrap();
    let ob = sh::alloc(e * d).unwrap();
    let ib = sh::upload_u32(&idx).unwrap();
    let t_gpu_rt = time_it(3, || {
        for _ in 0..reps {
            xb.copy_from_host(&x).unwrap();
            unsafe { dops::gather_rows_resident(xb.f32_ptr(), ib.device_ptr() as *const u32, ob.f32_at(0), e, d).unwrap() };
            ob.copy_to_host(&mut out).unwrap();
        }
    }) / reps as f64;
    let t_gpu_res = time_it(3, || {
        for _ in 0..reps {
            unsafe { dops::gather_rows_resident(xb.f32_ptr(), ib.device_ptr() as *const u32, ob.f32_at(0), e, d).unwrap() };
        }
        sh::sync().unwrap();
    }) / reps as f64;
    println!(
        "opcost (B={bs}: gather [{e}x{d}] from [{n}x{d}]): CPU {:.1} us | ROCm round-trip {:.1} us | ROCm resident (queued) {:.1} us | CPU bmv [{e}x5x{d}] {:.1} us",
        t_cpu * 1e6, t_gpu_rt * 1e6, t_gpu_res * 1e6, t_cpu_bmv * 1e6
    );
}

fn main() {
    let cfg = SheafConfig::default();
    let bs: usize = env_or("MG_BS", 128);
    let k: usize = env_or("MG_K", 27);
    let window: usize = env_or("MG_WINDOW", 4);
    let steps: usize = env_or("MG_STEPS", 3);
    let modes = std::env::var("MG_MODES").unwrap_or_else(|_| "tape,fused".into());
    // the test split has only 64 mazes; tile indices to reach the batch size
    let split = MazeSplit::load(&format!("{BENCH}/mazes_test.json")).expect("split");
    let graph = MazeGraph::build(&cfg, split.h, split.w, split.stride, split.connectivity);
    let (params, rho_raw) = init_params(&cfg, 42);
    let rho = softplus(rho_raw + inverse_softplus(cfg.rho_init));
    let idx: Vec<usize> = (0..bs).map(|i| i % split.n).collect();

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
    let full_steps = 50.0 * (80_000 / bs) as f64;
    let threads = rayon::current_num_threads();

    for mode in modes.split(',') {
        let s = match mode.trim() {
            "tape" => time_it(steps, || {
                let _ = train_step(&params, &split, &graph, &cfg, rho, &idx, k, window);
            }),
            "fused" => {
                let mut core = CpuCore { topo: topo.clone() };
                time_it(steps, || {
                    fused_step(&mut core, &params, &patches, &targets, &cfg, rho, graph.n_agents, bs, k, window);
                })
            }
            #[cfg(feature = "rocm")]
            "gpucore" => {
                let mut core = modgrad_sheaf::gpu::GpuCore::new(&topo, &cfg, bs).expect("gpu core");
                time_it(steps, || {
                    fused_step(&mut core, &params, &patches, &targets, &cfg, rho, graph.n_agents, bs, k, window);
                })
            }
            #[cfg(feature = "rocm")]
            "gpu" => {
                let mut tr = modgrad_sheaf::gpu::GpuTrainer::new(&topo, &cfg, &params).expect("gpu trainer");
                time_it(steps, || {
                    let _ = tr.step(&params, &patches, &targets, rho, bs, k, window).expect("gpu step");
                })
            }
            #[cfg(feature = "rocm")]
            "opcost" => {
                opcost(&graph, bs);
                continue;
            }
            other => {
                eprintln!("unknown/unavailable mode {other}");
                continue;
            }
        };
        println!(
            "{mode:>5}: bs={bs} K={k} W={window} threads={threads} -> {s:.3} s/step ({:.2} steps/s) | 50-epoch run ({} steps) ≈ {:.1} h",
            1.0 / s,
            full_steps as usize,
            s * full_steps / 3600.0
        );
    }
}
