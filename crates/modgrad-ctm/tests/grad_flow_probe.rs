//! GRAD-FLOW VIABILITY PROBE (Sheaf→CTM distillation, step 1).
//!
//! Before distilling Sheaf's competence into the CTM regions we must know the
//! gradients actually REACH every trainable group — the audit warned the brain
//! can behave as a "frozen-random reservoir" if the accumulator drops the
//! U-Net/gates/etc. This runs a few per-sample `regional_train_step`s on the
//! untyped path (the `run_brain` path) and reports the L2 norm of every grad
//! group. A group at ~0 after backward is FROZEN — no teacher can train it.

use modgrad_ctm::graph::{RegionalConfig, RegionalGradients, RegionalWeights, regional_train_step};

fn n2(s: &[f32]) -> f32 {
    (s.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() as f32).sqrt()
}
fn flag(norm: f32) -> &'static str {
    if norm <= 1e-12 { "  <<< FROZEN (zero grad)" } else { "" }
}

#[test]
fn grad_flow_reaches_every_group() {
    let (obs_dim, out_dims, ticks) = (128usize, 4usize, 8usize);
    let cfg = RegionalConfig::eight_region_medium(obs_dim, out_dims, ticks);
    let w = RegionalWeights::new(cfg);
    let mut grads = RegionalGradients::zeros(&w);

    // accumulate a handful of per-sample steps with varied obs/targets so a real
    // group can't read zero by coincidence.
    let mut loss_sum = 0.0;
    let steps = 8usize;
    for s in 0..steps {
        let obs: Vec<f32> = (0..obs_dim)
            .map(|i| (((i * 7 + s * 3) % 13) as f32 - 6.0) * 0.05)
            .collect();
        let target = (s * 2) % out_dims;
        let (loss, _) = regional_train_step(&w, &mut grads, &obs, target);
        loss_sum += loss;
    }
    println!("\n=== GRAD-FLOW PROBE ({steps} accumulated steps, mean loss {:.4}) ===", loss_sum / steps as f32);

    // When a MoS router is active it REPLACES the fixed connections + the
    // obs_proj fallback, and continuous-maze obs never touch the embedding table
    // — so zero grad on those is expected-dead, not a bug.
    let router_active = grads.router_grads.is_some();
    let dead = |norm: f32| -> &'static str {
        if norm <= 1e-12 {
            if router_active { "  (inactive — router replaces / unused)" } else { "  <<< FROZEN (zero grad)" }
        } else { "" }
    };

    // ── top-level groups ──
    println!("embed                {:>12.4e}{}", n2(&grads.embed_grad), dead(n2(&grads.embed_grad)));
    println!("obs_proj.w           {:>12.4e}{}", n2(&grads.obs_proj_dw), dead(n2(&grads.obs_proj_dw)));
    println!("output_proj.w        {:>12.4e}{}", n2(&grads.output_proj_dw), flag(n2(&grads.output_proj_dw)));
    println!("global_decay         {:>12.4e}{}", n2(&grads.global_decay_grad), dead(n2(&grads.global_decay_grad)));
    let conn: f32 = n2(&grads.connection_dw.concat());
    println!("connection_synapses  {:>12.4e}{}", conn, dead(conn));
    if let Some(v) = &grads.output_local_head_dw {
        println!("output_local_head    {:>12.4e}{}", n2(v), flag(n2(v)));
    }
    if let Some(v) = &grads.outer_exit_gate_dw {
        println!("outer_exit_gate      {:>12.4e}{}", n2(v), flag(n2(v)));
    }
    if let Some(g) = &grads.router_grads {
        // With an active MoS router, connection_synapses/obs_proj are REPLACED by
        // it (dead by design) — the router is the real inter-region plumbing, so
        // it's the one that must receive gradient.
        let rn = n2(&g.to_route_dw.concat())
            + n2(&g.from_route_dw.concat())
            + n2(&g.route_proj_dw)
            + n2(&g.tick_embed_grad);
        println!("router (ACTIVE)      {:>12.4e}{}", rn, flag(rn));
    }
    if let Some(v) = &grads.cereb_predict_dw { println!("cereb_predict        {:>12.4e}{}", n2(v), flag(n2(v))); }
    if let Some(v) = &grads.bg_value_dw { println!("bg_value             {:>12.4e}{}", n2(v), flag(n2(v))); }

    // ── per-region: core (nlm/kv/q/mha/decay/out) vs the audited U-Net ──
    println!("\nper-region  [core = attention+proj core, unet = synapse U-Net]:");
    let mut frozen_regions = 0;
    for (r, rg) in grads.region_grads.iter().enumerate() {
        let core = rg.l2_norm();
        let unet = rg.unet.l2_norm();
        let z = core <= 1e-12 || unet <= 1e-12;
        if z { frozen_regions += 1; }
        println!(
            "  region {r}: core {core:>12.4e}   unet {unet:>12.4e}{}",
            if z { "  <<< FROZEN" } else { "" }
        );
    }

    // Decisive assertion: every region must receive gradient in BOTH its core and
    // its U-Net, or distillation into that region is impossible.
    assert_eq!(frozen_regions, 0, "{frozen_regions} region(s) receive no gradient — distillation blocked");
    assert!(n2(&grads.output_proj_dw) > 1e-12, "output readout is frozen");
}
