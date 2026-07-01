//! Isolation: which stage of the batched train step trips the HIP
//! module-symbol assertion on this brain? Prints a marker before each stage
//! and flushes, so the last marker before SIGABRT names the culprit.
//!   HSA_OVERRIDE_GFX_VERSION=11.0.0 cargo test -p modgrad-ctm --release \
//!     --features rocm --test gpu_train_step_isolate -- --ignored --nocapture

#[cfg(feature = "rocm")]
#[test]
#[ignore = "diagnostic; run explicitly with --ignored --nocapture"]
fn isolate_train_step_stage() {
    use modgrad_ctm::graph::{RegionalConfig, RegionalWeights, RegionalWeightsTyped,
        RegionalAdamWTyped, RegionalGradientsTyped};
    use modgrad_device::backend::tensor::{Rocm, Tensor as TensorG};
    use std::io::Write;

    let mark = |s: &str| { println!("STAGE: {s}"); std::io::stdout().flush().ok(); };

    let obs_dim = 128usize;
    let out_dims = 4usize;
    let ticks = 8usize;
    let batch = 32usize;

    let cfg = RegionalConfig::eight_region_medium(obs_dim, out_dims, ticks);
    // Report region shapes (spatial vs flat) — a spatial region would mean
    // multi-token KV, which the batched primitives don't yet cover.
    for (i, r) in cfg.regions.iter().enumerate() {
        let nm = cfg.region_names.get(i).map(|s| s.as_str()).unwrap_or("?");
        println!("region {i} {nm} d_model={} d_input={} spatial={:?}",
            r.d_model, r.d_input, r.spatial);
    }
    let w = RegionalWeights::new(cfg);
    println!("brain params: {}", w.n_params());

    let obs: Vec<f32> = (0..batch * obs_dim)
        .map(|i| (((i * 7 % 13) as f32) - 6.0) * 0.05).collect();
    let n_sync = w.config.n_global_sync;

    mark("upload");
    let typed = RegionalWeightsTyped::<Rocm>::from_untyped(&w).expect("upload");

    mark("forward-with-cache");
    let mut ra: Vec<Vec<f32>> = typed.regions.iter()
        .map(|r| { let sa = r.start_activated.to_vec().unwrap(); (0..batch).flat_map(|_| sa.clone()).collect() }).collect();
    let mut rt: Vec<Vec<f32>> = typed.regions.iter()
        .map(|r| { let st = r.start_trace.to_vec().unwrap(); (0..batch).flat_map(|_| st.clone()).collect() }).collect();
    let mut ga = vec![0.0f32; batch * n_sync];
    let mut gb = vec![1.0f32; batch * n_sync];
    let (preds, cache) = typed.regional_forward_typed_batched_with_cache(
        &obs, &mut ra, &mut rt, &mut ga, &mut gb, batch).expect("forward");
    println!("forward ok: {} ticks", preds.len());

    mark("backward");
    let od = out_dims;
    let d_preds: Vec<Vec<f32>> = (0..preds.len()).map(|_| vec![0.01f32; batch * od]).collect();
    let mut grads = RegionalGradientsTyped::<Rocm>::zeros(&typed).unwrap();
    let mut dobs = TensorG::<Rocm>::zeros(batch * obs_dim).unwrap();
    typed.regional_backward_typed_batched(&cache, &d_preds, &mut grads, &mut dobs).expect("backward");
    println!("backward ok");

    mark("adamw");
    let mut typed = typed;
    let mut opt = RegionalAdamWTyped::<Rocm>::new(&typed).unwrap().with_lr(3e-3);
    opt.step(&mut typed, &mut grads).expect("adamw");
    println!("adamw ok");

    mark("DONE");
}
