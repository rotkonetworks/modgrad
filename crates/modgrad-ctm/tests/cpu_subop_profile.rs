//! Sub-op profile: within ONE cortex region tick (batch 128), which op
//! dominates — synapse U-Net (batched GEMM), NLM SuperLinear (batch B-loop),
//! or the small Linears? Tells us which residency rung actually pays.
//!   cargo test -p modgrad-ctm --release --test cpu_subop_profile -- --ignored --nocapture

#[test]
#[ignore = "profile; run explicitly with --ignored --nocapture"]
fn profile_region_subops() {
    use modgrad_ctm::graph::{RegionalConfig, RegionalWeights, RegionalWeightsTyped};
    use modgrad_ctm::forward::nlm_forward_with_cache_batched;
    use modgrad_device::backend::tensor::{Cpu, Tensor as TensorG};
    use std::time::Instant;

    let cfg = RegionalConfig::eight_region_medium(128, 4, 8);
    let w = RegionalWeights::new(cfg);
    let typed = RegionalWeightsTyped::<Cpu>::from_untyped(&w).unwrap();
    let r = &typed.regions[0]; // cortex, d_model 256
    let d = r.config.d_model;
    let d_in = r.config.d_input;
    let m = r.config.memory_length;
    let batch = 128usize;
    let iters = 50;
    println!("cortex region: d_model={d} d_input={d_in} memory={m} deep_nlms={}", r.config.deep_nlms);

    // synapse U-Net forward (batched GEMM path)
    let pre_syn = TensorG::<Cpu>::from_slice(&vec![0.01f32; batch * (d_in + d)]).unwrap();
    let t = Instant::now();
    for _ in 0..iters { let _ = r.synapse.forward_with_cache_batched(&pre_syn, batch).unwrap(); }
    println!("  synapse fwd_with_cache_batched: {:.2} ms/call", t.elapsed().as_secs_f64() * 1e3 / iters as f64);

    // NLM SuperLinear forward (the batch B-loop op)
    let trace = TensorG::<Cpu>::from_slice(&vec![0.01f32; batch * d * m]).unwrap();
    let t = Instant::now();
    for _ in 0..iters {
        let _ = nlm_forward_with_cache_batched::<Cpu>(&trace, &r.nlm_stage1, r.nlm_stage2.as_ref(), d, batch).unwrap();
    }
    println!("  NLM fwd_with_cache_batched:     {:.2} ms/call", t.elapsed().as_secs_f64() * 1e3 / iters as f64);

    // a d_in->3*d_in Linear (mha_in_proj) batched
    let x = TensorG::<Cpu>::from_slice(&vec![0.01f32; batch * d_in]).unwrap();
    let mut y = TensorG::<Cpu>::zeros(batch * 3 * d_in).unwrap();
    let t = Instant::now();
    for _ in 0..iters { r.mha_in_proj.forward_batched(&x, &mut y, batch).unwrap(); }
    println!("  mha_in_proj fwd_batched:        {:.2} ms/call", t.elapsed().as_secs_f64() * 1e3 / iters as f64);
}
