//! Increment-3 targeting: WHERE does a batched train step spend its time?
//! Runs on CPU (fast to build) so the numbers reflect algorithmic overhead
//! (per-example B-loops, per-tick allocations) rather than PCIe. Whatever
//! dominates here is what residency/batched-kernel work must attack — the
//! same host-side B-loops that also make the ROCm path bounce per tick.
//!   cargo test -p modgrad-ctm --release --test cpu_train_step_profile -- --ignored --nocapture

#[test]
#[ignore = "profile; run explicitly with --ignored --nocapture"]
fn profile_batched_train_step_stages() {
    use modgrad_ctm::graph::{RegionalConfig, RegionalWeights, RegionalWeightsTyped,
        RegionalGradientsTyped};
    use modgrad_ctm::forward::{ctm_forward_typed_batched_with_cache, ctm_backward_from_d_activated_batched};
    use modgrad_ctm::weights::{CtmGradientsTyped};
    use modgrad_ctm::synapse::UNetGradsTyped;
    use modgrad_device::backend::tensor::{Cpu, Tensor as TensorG};
    use std::time::Instant;

    let obs_dim = 128usize;
    let out_dims = 4usize;
    let ticks = 8usize;
    let batch = 128usize;

    let cfg = RegionalConfig::eight_region_medium(obs_dim, out_dims, ticks);
    let w = RegionalWeights::new(cfg);
    let typed = RegionalWeightsTyped::<Cpu>::from_untyped(&w).unwrap();
    let n_sync = typed.config.n_global_sync;
    println!("brain params: {}  batch: {batch}", w.n_params());

    let obs: Vec<f32> = (0..batch * obs_dim).map(|i| (((i * 7 % 13) as f32) - 6.0) * 0.05).collect();
    let targets: Vec<usize> = (0..batch).map(|b| b % out_dims).collect();

    // ── whole-step timing ──
    let mut grads = RegionalGradientsTyped::<Cpu>::zeros(&typed).unwrap();
    let t = Instant::now();
    let _ = typed.regional_train_step_batched(&obs, &targets, batch, &mut grads).unwrap();
    println!("FULL regional_train_step_batched: {:.1} ms", t.elapsed().as_secs_f64() * 1e3);

    // ── regional forward-with-cache alone ──
    let mut ra: Vec<Vec<f32>> = typed.regions.iter()
        .map(|r| { let sa = r.start_activated.to_vec().unwrap(); (0..batch).flat_map(|_| sa.clone()).collect() }).collect();
    let mut rt: Vec<Vec<f32>> = typed.regions.iter()
        .map(|r| { let st = r.start_trace.to_vec().unwrap(); (0..batch).flat_map(|_| st.clone()).collect() }).collect();
    let mut ga = vec![0.0f32; batch * n_sync];
    let mut gb = vec![1.0f32; batch * n_sync];
    let t = Instant::now();
    let (_p, _c) = typed.regional_forward_typed_batched_with_cache(&obs, &mut ra, &mut rt, &mut ga, &mut gb, batch).unwrap();
    println!("  regional forward-with-cache: {:.1} ms", t.elapsed().as_secs_f64() * 1e3);

    // ── single CTM region: batched forward-with-cache vs backward ──
    // Region 0 (cortex 256) is representative of the 4 heavy cortical regions.
    let r0 = &typed.regions[0];
    let d_in0 = r0.config.d_input;
    let robs: Vec<f32> = (0..batch * d_in0).map(|i| ((i % 7) as f32 - 3.0) * 0.1).collect();
    let mut a0: Vec<f32> = { let sa = r0.start_activated.to_vec().unwrap(); (0..batch).flat_map(|_| sa.clone()).collect() };
    let mut t0: Vec<f32> = { let st = r0.start_trace.to_vec().unwrap(); (0..batch).flat_map(|_| st.clone()).collect() };
    let t = Instant::now();
    let (_pp, cache0) = ctm_forward_typed_batched_with_cache::<Cpu>(r0, &mut a0, &mut t0, &robs, batch).unwrap();
    println!("  1 cortex region forward-with-cache: {:.1} ms", t.elapsed().as_secs_f64() * 1e3);

    let d_act = vec![0.01f32; batch * r0.config.d_model];
    let mut g0 = CtmGradientsTyped::<Cpu>::zeros(r0).unwrap();
    let mut ug0 = UNetGradsTyped::<Cpu>::zeros(&r0.synapse).unwrap();
    let mut dobs0 = TensorG::<Cpu>::zeros(batch * d_in0).unwrap();
    let t = Instant::now();
    ctm_backward_from_d_activated_batched::<Cpu>(r0, &cache0, &d_act, &mut g0, &mut ug0, &mut dobs0).unwrap();
    println!("  1 cortex region backward: {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
}
