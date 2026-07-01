//! M1 GPU engine payoff check: does a FULL batched regional train step
//! (forward → ImaginationLoss → backward → AdamW) run faster on ROCm than the
//! same batched step on the CPU? This is the training workload the SDK is
//! meant to accelerate. The GEMMs (synapse, NLM, MHA proj, output_proj,
//! connection Linear, kv_proj) run on-device; the per-tick sync/trace/MHA
//! B-loops still bounce through the host, so this measures the real, not
//! idealised, batched-resident speedup on the maze brain. Run:
//!   HSA_OVERRIDE_GFX_VERSION=11.0.0 cargo test -p modgrad-ctm --release \
//!     --features rocm --test gpu_train_step_bench -- --ignored --nocapture

#[cfg(feature = "rocm")]
#[test]
#[ignore = "benchmark; run explicitly with --ignored --nocapture"]
fn bench_regional_train_step_batched_rocm_vs_cpu() {
    use modgrad_ctm::graph::{RegionalConfig, RegionalWeights, RegionalWeightsTyped,
        RegionalAdamWTyped, RegionalGradientsTyped};
    use modgrad_device::backend::tensor::{Cpu, Rocm};
    use std::time::Instant;

    let obs_dim = 128usize;
    let out_dims = 4usize;
    let ticks = 8usize;
    let batch = 128usize;

    // eight_region_medium: cortex 256 / sub 32 — a realistic trainable brain.
    let cfg = RegionalConfig::eight_region_medium(obs_dim, out_dims, ticks);
    let w = RegionalWeights::new(cfg);
    println!("brain params: {}", w.n_params());

    let obs: Vec<f32> = (0..batch * obs_dim)
        .map(|i| (((i * 7 % 13) as f32) - 6.0) * 0.05).collect();
    let targets: Vec<usize> = (0..batch).map(|b| b % out_dims).collect();

    let run = |label: &str, batched_ms: f64| {
        println!("{label}: {batched_ms:.2} ms/step ({} samples)", batch);
    };

    // ── ROCm ──
    let rocm_ms = {
        let typed = RegionalWeightsTyped::<Rocm>::from_untyped(&w).expect("upload brain to ROCm");
        let mut opt = RegionalAdamWTyped::<Rocm>::new(&typed).unwrap().with_lr(3e-3);
        let mut typed = typed;
        let mut grads = RegionalGradientsTyped::<Rocm>::zeros(&typed).unwrap();
        // warm (JIT kernels)
        grads.zero().unwrap();
        let _ = typed.regional_train_step_batched(&obs, &targets, batch, &mut grads).unwrap();
        opt.step(&mut typed, &mut grads).unwrap();
        let iters = 5;
        let t = Instant::now();
        for _ in 0..iters {
            grads.zero().unwrap();
            let _ = typed.regional_train_step_batched(&obs, &targets, batch, &mut grads).unwrap();
            opt.step(&mut typed, &mut grads).unwrap();
        }
        t.elapsed().as_secs_f64() * 1e3 / iters as f64
    };
    run("ROCm  batched train step", rocm_ms);

    // ── CPU ──
    let cpu_ms = {
        let typed = RegionalWeightsTyped::<Cpu>::from_untyped(&w).expect("build brain on CPU");
        let mut opt = RegionalAdamWTyped::<Cpu>::new(&typed).unwrap().with_lr(3e-3);
        let mut typed = typed;
        let mut grads = RegionalGradientsTyped::<Cpu>::zeros(&typed).unwrap();
        grads.zero().unwrap();
        let _ = typed.regional_train_step_batched(&obs, &targets, batch, &mut grads).unwrap();
        opt.step(&mut typed, &mut grads).unwrap();
        let iters = 5;
        let t = Instant::now();
        for _ in 0..iters {
            grads.zero().unwrap();
            let _ = typed.regional_train_step_batched(&obs, &targets, batch, &mut grads).unwrap();
            opt.step(&mut typed, &mut grads).unwrap();
        }
        t.elapsed().as_secs_f64() * 1e3 / iters as f64
    };
    run("CPU   batched train step", cpu_ms);

    println!("speedup (CPU/ROCm): {:.2}x", cpu_ms / rocm_ms);
}
