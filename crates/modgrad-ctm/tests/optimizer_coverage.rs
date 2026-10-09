//! The untyped `RegionalAdamW` must update every parameter that receives a
//! gradient, and agree with the typed `RegionalAdamWTyped` on the tensors
//! both cover.
//!
//! Gradients are filled directly with deterministic nonzero values (no
//! backward), so the test isolates the optimiser.

use modgrad_ctm::graph::{
    RegionalAdamW, RegionalAdamWTyped, RegionalConfig, RegionalGradients,
    RegionalGradientsTyped, RegionalWeights, RegionalWeightsTyped,
};
use modgrad_ctm::CtmWeights;
use modgrad_device::backend::tensor::{Cpu, Tensor};

fn frac(i: usize, salt: f32) -> f32 {
    let x = ((i as f32 + 1.0) * 12.9898 + salt * 78.233).sin() * 43758.547;
    x - x.floor()
}

/// Deterministic nonzero gradient values in [-1, -0.1] ∪ [0.1, 1].
fn fill(v: &mut [f32], salt: &mut f32) {
    *salt += 1.0;
    for (i, x) in v.iter_mut().enumerate() {
        let u = frac(i, *salt);
        let mag = 0.1 + 0.9 * u;
        *x = if (i + *salt as usize) % 2 == 0 { mag } else { -mag };
    }
}

fn walk_ctm(rw: &CtmWeights, p: &str, f: &mut dyn FnMut(String, &[f32])) {
    let u = &rw.synapse;
    let blk = |name: String, b: &modgrad_ctm::synapse::SynapseBlock,
                   f: &mut dyn FnMut(String, &[f32])| {
        f(format!("{name}.w"), &b.linear.weight);
        f(format!("{name}.b"), &b.linear.bias);
        f(format!("{name}.ln_gamma"), &b.ln_gamma);
        f(format!("{name}.ln_beta"), &b.ln_beta);
    };
    blk(format!("{p}.unet.first"), &u.first_projection, f);
    for (i, b) in u.down_blocks.iter().enumerate() { blk(format!("{p}.unet.down{i}"), b, f); }
    for (i, b) in u.up_blocks.iter().enumerate() { blk(format!("{p}.unet.up{i}"), b, f); }
    for (i, g) in u.skip_ln_gamma.iter().enumerate() { f(format!("{p}.unet.skip{i}.gamma"), g); }
    for (i, g) in u.skip_ln_beta.iter().enumerate() { f(format!("{p}.unet.skip{i}.beta"), g); }
    f(format!("{p}.nlm_s1.w"), &rw.nlm_stage1.weights);
    f(format!("{p}.nlm_s1.b"), &rw.nlm_stage1.biases);
    if let Some(s2) = rw.nlm_stage2.as_ref() {
        f(format!("{p}.nlm_s2.w"), &s2.weights);
        f(format!("{p}.nlm_s2.b"), &s2.biases);
    }
    f(format!("{p}.start_activated"), &rw.start_activated);
    f(format!("{p}.start_trace"), &rw.start_trace);
    f(format!("{p}.kv_proj.w"), &rw.kv_proj.weight);
    f(format!("{p}.kv_proj.b"), &rw.kv_proj.bias);
    f(format!("{p}.kv_ln.gamma"), &rw.kv_ln_gamma);
    f(format!("{p}.kv_ln.beta"), &rw.kv_ln_beta);
    f(format!("{p}.q_proj.w"), &rw.q_proj.weight);
    f(format!("{p}.q_proj.b"), &rw.q_proj.bias);
    f(format!("{p}.mha_in.w"), &rw.mha_in_proj.weight);
    f(format!("{p}.mha_in.b"), &rw.mha_in_proj.bias);
    f(format!("{p}.mha_out.w"), &rw.mha_out_proj.weight);
    f(format!("{p}.mha_out.b"), &rw.mha_out_proj.bias);
    f(format!("{p}.decay_out"), &rw.decay_params_out);
    f(format!("{p}.decay_action"), &rw.decay_params_action);
    f(format!("{p}.out_proj.w"), &rw.output_proj.weight);
    f(format!("{p}.out_proj.b"), &rw.output_proj.bias);
    if let Some(g) = rw.exit_gate.as_ref() {
        f(format!("{p}.exit_gate.w"), &g.weight);
        f(format!("{p}.exit_gate.b"), &g.bias);
    }
    if let Some(k) = rw.attn_sink_key.as_ref() { f(format!("{p}.attn_sink_key"), k); }
}

/// Every weight tensor with a gradient field in `RegionalGradients`, in the
/// same order as `walk_grads`.
fn walk_weights(w: &RegionalWeights, f: &mut dyn FnMut(String, &[f32])) {
    f("embeddings".into(), &w.embeddings);
    for (r, rw) in w.regions.iter().enumerate() { walk_ctm(rw, &format!("r{r}"), f); }
    for (ci, s) in w.connection_synapses.iter().enumerate() {
        f(format!("conn{ci}.w"), &s.weight);
        f(format!("conn{ci}.b"), &s.bias);
    }
    f("obs_proj.w".into(), &w.obs_proj.weight);
    f("obs_proj.b".into(), &w.obs_proj.bias);
    f("global_decay".into(), &w.global_decay);
    f("output_proj.w".into(), &w.output_proj.weight);
    f("output_proj.b".into(), &w.output_proj.bias);
    if let Some(g) = &w.outer_exit_gate {
        f("outer_exit_gate.w".into(), &g.weight);
        f("outer_exit_gate.b".into(), &g.bias);
    }
    if let Some(r) = &w.router {
        for (i, l) in r.to_route.iter().enumerate() {
            f(format!("router.to{i}.w"), &l.weight);
            f(format!("router.to{i}.b"), &l.bias);
        }
        for (i, l) in r.from_route.iter().enumerate() {
            f(format!("router.from{i}.w"), &l.weight);
            f(format!("router.from{i}.b"), &l.bias);
        }
        f("router.tick_embed".into(), &r.tick_embed);
        f("router.route_proj.w".into(), &r.route_proj.weight);
        f("router.route_proj.b".into(), &r.route_proj.bias);
    }
}

fn walk_grads(g: &mut RegionalGradients, f: &mut dyn FnMut(&mut [f32])) {
    f(&mut g.embed_grad);
    for rg in &mut g.region_grads { rg.for_each_tensor_mut(f); }
    for ci in 0..g.connection_dw.len() {
        f(&mut g.connection_dw[ci]);
        f(&mut g.connection_db[ci]);
    }
    f(&mut g.obs_proj_dw);
    f(&mut g.obs_proj_db);
    f(&mut g.global_decay_grad);
    f(&mut g.output_proj_dw);
    f(&mut g.output_proj_db);
    if let Some(v) = &mut g.outer_exit_gate_dw { f(v); }
    if let Some(v) = &mut g.outer_exit_gate_db { f(v); }
    if let Some(r) = &mut g.router_grads {
        for i in 0..r.to_route_dw.len() { f(&mut r.to_route_dw[i]); f(&mut r.to_route_db[i]); }
        for i in 0..r.from_route_dw.len() { f(&mut r.from_route_dw[i]); f(&mut r.from_route_db[i]); }
        f(&mut r.tick_embed_grad);
        f(&mut r.route_proj_dw);
        f(&mut r.route_proj_db);
    }
}

fn snapshot(w: &RegionalWeights) -> Vec<(String, Vec<f32>)> {
    let mut v = Vec::new();
    walk_weights(w, &mut |n, s| v.push((n, s.to_vec())));
    v
}

fn filled_grads(w: &RegionalWeights, with_embed: bool) -> RegionalGradients {
    let mut g = RegionalGradients::zeros(w);
    let mut salt = 0.0f32;
    walk_grads(&mut g, &mut |v| fill(v, &mut salt));
    if !with_embed { g.embed_grad.fill(0.0); }
    g
}

/// After one step, every tensor that received a nonzero gradient changed.
/// Before the fix: the per-region `decay_out` / `decay_action`, every router
/// tensor and the outer exit gate stayed bit-identical.
#[test]
fn untyped_adamw_updates_every_tensor_with_a_gradient() {
    let cfg = RegionalConfig::eight_region(8, 16, 2);
    let mut w = RegionalWeights::new(cfg);
    assert!(w.router.is_some() && w.outer_exit_gate.is_some(),
        "config must exercise the router and the outer exit gate");
    let mut g = filled_grads(&w, true);
    let before = snapshot(&w);
    let mut opt = RegionalAdamW::new(&w);
    assert!(opt.step(&mut w, &mut g));
    let after = snapshot(&w);
    assert_eq!(before.len(), after.len());
    let frozen: Vec<&str> = before.iter().zip(&after)
        .filter(|((_, a), (_, b))| !a.is_empty() && a == b)
        .map(|((n, _), _)| n.as_str())
        .collect();
    assert!(frozen.is_empty(), "tensors with a gradient that did not move: {frozen:?}");
}

// ── typed vs untyped ──

fn to_typed_grads(g: &RegionalGradients, wt: &RegionalWeightsTyped<Cpu>) -> RegionalGradientsTyped<Cpu> {
    let mut gt = RegionalGradientsTyped::<Cpu>::zeros(wt).unwrap();
    let set = |t: &mut Tensor<Cpu>, src: &[f32], off: &mut usize| {
        let n = t.len();
        *t = Tensor::<Cpu>::from_slice(&src[*off..*off + n]).unwrap();
        *off += n;
    };
    for (r, rg) in g.region_grads.iter().enumerate() {
        let mut flat = Vec::new();
        rg.flatten_into(&mut flat);
        let mut off = 0usize;
        let ug = &mut gt.region_unets[r];
        for b in std::iter::once(&mut ug.first).chain(ug.downs.iter_mut()).chain(ug.ups.iter_mut()) {
            set(&mut b.d_w, &flat, &mut off); set(&mut b.d_b, &flat, &mut off);
            set(&mut b.d_gamma, &flat, &mut off); set(&mut b.d_beta, &flat, &mut off);
        }
        for t in ug.skip_d_gamma.iter_mut() { set(t, &flat, &mut off); }
        for t in ug.skip_d_beta.iter_mut() { set(t, &flat, &mut off); }
        let c = &mut gt.regions[r];
        set(&mut c.nlm_s1_w, &flat, &mut off); set(&mut c.nlm_s1_b, &flat, &mut off);
        if let Some(t) = c.nlm_s2_w.as_mut() { set(t, &flat, &mut off); }
        if let Some(t) = c.nlm_s2_b.as_mut() { set(t, &flat, &mut off); }
        for t in [&mut c.d_start_activated, &mut c.d_start_trace,
                  &mut c.kv_proj_w, &mut c.kv_proj_b,
                  &mut c.kv_ln_d_gamma, &mut c.kv_ln_d_beta,
                  &mut c.q_proj_w, &mut c.q_proj_b,
                  &mut c.mha_in_w, &mut c.mha_in_b,
                  &mut c.mha_out_w, &mut c.mha_out_b,
                  &mut c.d_decay_out, &mut c.d_decay_action,
                  &mut c.out_proj_w, &mut c.out_proj_b] { set(t, &flat, &mut off); }
        if let Some(t) = c.exit_gate_w.as_mut() { set(t, &flat, &mut off); }
        if let Some(t) = c.exit_gate_b.as_mut() { set(t, &flat, &mut off); }
        if let Some(t) = c.d_attn_sink_key.as_mut() { set(t, &flat, &mut off); }
        assert_eq!(off, flat.len(), "region {r}: typed/untyped gradient layouts differ");
    }
    for (ci, c) in gt.connection_synapses.iter_mut().enumerate() {
        c.d_w = Tensor::from_slice(&g.connection_dw[ci]).unwrap();
        c.d_b = Tensor::from_slice(&g.connection_db[ci]).unwrap();
    }
    gt.obs_proj.d_w = Tensor::from_slice(&g.obs_proj_dw).unwrap();
    gt.obs_proj.d_b = Tensor::from_slice(&g.obs_proj_db).unwrap();
    gt.global_decay = Tensor::from_slice(&g.global_decay_grad).unwrap();
    gt.output_proj.d_w = Tensor::from_slice(&g.output_proj_dw).unwrap();
    gt.output_proj.d_b = Tensor::from_slice(&g.output_proj_db).unwrap();
    if let (Some(t), Some(dw), Some(db)) = (gt.outer_exit_gate.as_mut(),
        g.outer_exit_gate_dw.as_ref(), g.outer_exit_gate_db.as_ref()) {
        t.d_w = Tensor::from_slice(dw).unwrap();
        t.d_b = Tensor::from_slice(db).unwrap();
    }
    gt
}

/// Typed weights flattened in `walk_weights` order (embeddings excluded:
/// the typed optimiser does not step them and the untyped one gets a zero
/// gradient here).
fn typed_flat(wt: &RegionalWeightsTyped<Cpu>) -> Vec<(String, Vec<f32>)> {
    let mut v: Vec<(String, Vec<f32>)> = Vec::new();
    let mut push = |n: String, t: &Tensor<Cpu>| v.push((n, t.to_vec().unwrap()));
    for (r, rw) in wt.regions.iter().enumerate() {
        let p = format!("r{r}");
        let u = &rw.synapse;
        let blk = |name: String, b: &modgrad_ctm::synapse::SynapseBlockTyped<Cpu>,
                       push: &mut dyn FnMut(String, &Tensor<Cpu>)| {
            push(format!("{name}.w"), &b.linear.weight);
            push(format!("{name}.b"), &b.linear.bias);
            push(format!("{name}.ln_gamma"), &b.ln_gamma);
            push(format!("{name}.ln_beta"), &b.ln_beta);
        };
        blk(format!("{p}.unet.first"), &u.first_projection, &mut push);
        for (i, b) in u.down_blocks.iter().enumerate() { blk(format!("{p}.unet.down{i}"), b, &mut push); }
        for (i, b) in u.up_blocks.iter().enumerate() { blk(format!("{p}.unet.up{i}"), b, &mut push); }
        for (i, g) in u.skip_ln_gamma.iter().enumerate() { push(format!("{p}.unet.skip{i}.gamma"), g); }
        for (i, g) in u.skip_ln_beta.iter().enumerate() { push(format!("{p}.unet.skip{i}.beta"), g); }
        push(format!("{p}.nlm_s1.w"), &rw.nlm_stage1.weights);
        push(format!("{p}.nlm_s1.b"), &rw.nlm_stage1.biases);
        if let Some(s2) = rw.nlm_stage2.as_ref() {
            push(format!("{p}.nlm_s2.w"), &s2.weights);
            push(format!("{p}.nlm_s2.b"), &s2.biases);
        }
        push(format!("{p}.start_activated"), &rw.start_activated);
        push(format!("{p}.start_trace"), &rw.start_trace);
        push(format!("{p}.kv_proj.w"), &rw.kv_proj.weight);
        push(format!("{p}.kv_proj.b"), &rw.kv_proj.bias);
        push(format!("{p}.kv_ln.gamma"), &rw.kv_ln_gamma);
        push(format!("{p}.kv_ln.beta"), &rw.kv_ln_beta);
        push(format!("{p}.q_proj.w"), &rw.q_proj.weight);
        push(format!("{p}.q_proj.b"), &rw.q_proj.bias);
        push(format!("{p}.mha_in.w"), &rw.mha_in_proj.weight);
        push(format!("{p}.mha_in.b"), &rw.mha_in_proj.bias);
        push(format!("{p}.mha_out.w"), &rw.mha_out_proj.weight);
        push(format!("{p}.mha_out.b"), &rw.mha_out_proj.bias);
        push(format!("{p}.decay_out"), &rw.decay_params_out);
        push(format!("{p}.decay_action"), &rw.decay_params_action);
        push(format!("{p}.out_proj.w"), &rw.output_proj.weight);
        push(format!("{p}.out_proj.b"), &rw.output_proj.bias);
        if let Some(g) = rw.exit_gate.as_ref() {
            push(format!("{p}.exit_gate.w"), &g.weight);
            push(format!("{p}.exit_gate.b"), &g.bias);
        }
        if let Some(k) = rw.attn_sink_key.as_ref() {
            push(format!("{p}.attn_sink_key"), &Tensor::<Cpu>::from_slice(k).unwrap());
        }
    }
    for (ci, s) in wt.connection_synapses.iter().enumerate() {
        push(format!("conn{ci}.w"), &s.weight);
        push(format!("conn{ci}.b"), &s.bias);
    }
    push("obs_proj.w".into(), &wt.obs_proj.weight);
    push("obs_proj.b".into(), &wt.obs_proj.bias);
    push("global_decay".into(), &wt.global_decay);
    push("output_proj.w".into(), &wt.output_proj.weight);
    push("output_proj.b".into(), &wt.output_proj.bias);
    if let Some(g) = &wt.outer_exit_gate {
        push("outer_exit_gate.w".into(), &g.weight);
        push("outer_exit_gate.b".into(), &g.bias);
    }
    v
}

/// From the same weights and gradients, one untyped step and one typed step
/// produce the same weights (no router / aux heads: the typed weights do
/// not carry them).
#[test]
fn untyped_and_typed_adamw_agree() {
    let cfg = RegionalConfig::eight_region_small_scaled(6, 4, 2, 32, 4);
    let mut w = RegionalWeights::new_seeded(cfg, 5);
    assert!(w.router.is_none() && w.outer_exit_gate.is_some());
    let mut g = filled_grads(&w, false);

    let mut wt = RegionalWeightsTyped::<Cpu>::from_untyped(&w).unwrap();
    let mut gt = to_typed_grads(&g, &wt);
    // Clip well above the norm so both take the unclipped step.
    let mut opt_t = RegionalAdamWTyped::<Cpu>::new(&wt).unwrap().with_lr(1e-2).with_clip(1e9);
    assert!(opt_t.step(&mut wt, &mut gt).unwrap());

    let mut opt_u = RegionalAdamW::new(&w).with_lr(1e-2).with_clip(1e9);
    assert!(opt_u.step(&mut w, &mut g));

    let u: Vec<(String, Vec<f32>)> = snapshot(&w).into_iter()
        .filter(|(n, _)| n != "embeddings").collect();
    let t = typed_flat(&wt);
    assert_eq!(u.len(), t.len());
    let mut bad = Vec::new();
    for ((nu, a), (nt, b)) in u.iter().zip(&t) {
        assert_eq!(nu, nt);
        let worst = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        if worst > 1e-5 { bad.push(format!("{nu}: max |Δ| {worst:e}")); }
    }
    assert!(bad.is_empty(), "untyped vs typed optimiser disagree: {bad:?}");
}
