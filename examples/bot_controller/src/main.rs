//! `bot_controller` — pure-CPU robotics & real-time bot quickstart for `modgrad`.
//!
//! Demonstrates the three core building blocks for embodied agents and bots:
//! 1. **Training** a `Ctm<CmmMemory>` (`CoreOptions::cmm_v4`, `Residual::Gated`,
//!    log-spaced sync decays, `settle_penalty`, and `lejepa::sigreg`) on a
//!    partial-observability 50 Hz 2D control task (remembering an initial goal
//!    cue while dodging hazards and emitting steering actions).
//! 2. **Pause-time consolidation + Felt episodic memory**: replaying salient
//!    moments in reverse order via `SalienceBuffer` + `consolidate_reverse`
//!    between episodes (`0 µs` active control overhead), extracting pure latent
//!    tokens (`extract_latent_tokens(0)`), and archiving them in
//!    `FeltEpisodicMemory` with `KeepHeadsAndLatestFelt` vs FIFO (`Oldest`).
//! 3. **Edge latency & footprint benchmark**: measuring single-core CPU
//!    `Eager` step latency (`µs/step`), max control rate (`Hz`), parameter
//!    count, and approximate `int8` weight footprint (`KB`) at Warlok-scale
//!    (`d = 96` default, configurable via `--bench-d`).
//!
//! Run:
//!   cargo run -p bot_controller --release
//!   cargo run -p bot_controller --release -- --d 48 --steps 60 --bench-d 96 --bench-ticks 500

use std::num::NonZeroU32;
use std::time::Instant;

use modgrad_autograd::{Eager, Ops, Tape};
use modgrad_compute::neuron::SimpleRng;
use modgrad_ctm::cmm::consolidation::{consolidate_reverse, SalienceBuffer};
use modgrad_ctm::cmm::lejepa::{sigreg_sampled, EppsPulleyGrid};
use modgrad_ctm::cmm::{
    init_log_spaced_decay, pack_snapshots, settle_penalty, snapshot_from_state, CmmConfig,
    CmmMemory, CoreOptions, Ctm, CtmCoreConfig, ParamStore, Reset, Residual,
};
use modgrad_memory::chains::Oldest;
use modgrad_memory::experience::{
    Affect, FeltEpisodicMemory, KeepHeadsAndLatestFelt, TAG_NEGATIVE, TAG_POSITIVE,
};
use modgrad_training::optim::{AdamW, Optimizer, OptimizerConfig};

const OBS_DIM: usize = 8;
const ACT_DIM: usize = 4; // 0: +X, 1: -X, 2: +Y, 3: -Y
const EPISODE_LEN: usize = 16;

struct Args {
    d: usize,
    steps: usize,
    bench_d: usize,
    bench_ticks: usize,
}

fn parse_args() -> Args {
    let mut args = Args {
        d: 48,
        steps: 60,
        bench_d: 96,
        bench_ticks: 500,
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut val = || it.next().and_then(|s| s.parse::<usize>().ok());
        match flag.as_str() {
            "--d" => args.d = val().unwrap_or(args.d).max(16),
            "--steps" => args.steps = val().unwrap_or(args.steps).max(4),
            "--bench-d" => args.bench_d = val().unwrap_or(args.bench_d).max(16),
            "--bench-ticks" => args.bench_ticks = val().unwrap_or(args.bench_ticks).max(10),
            "--help" | "-h" => {
                println!("Usage: bot_controller [--d 48] [--steps 60] [--bench-d 96] [--bench-ticks 500]");
                std::process::exit(0);
            }
            _ => {}
        }
    }
    args
}

/// Generate a partial-observability 50 Hz 2D robot control episode.
///
/// At `t = 0`, the robot briefly observes a one-hot directional cue telling it
/// which quadrant holds the goal (for `t >= 1` the cue disappears, so the
/// controller must retain it in memory). A moving hazard occasionally forces
/// an immediate evasive maneuver (`action = (cue + 2) % 4` when hazard is near).
fn sample_episode(rng: &mut SimpleRng) -> (Vec<[f32; OBS_DIM]>, Vec<usize>, f32) {
    let cue = rng.below(ACT_DIM);
    let mut obs = Vec::with_capacity(EPISODE_LEN);
    let mut targets = Vec::with_capacity(EPISODE_LEN);
    let mut pos_x = 0.0f32;
    let mut pos_y = 0.0f32;
    let mut phase = rng.next_f32() * std::f32::consts::TAU;

    for t in 0..EPISODE_LEN {
        let mut x = [0.0f32; OBS_DIM];
        if t == 0 {
            x[cue] = 1.0; // transient cue visible only on frame 0
        }
        let hazard_x = (phase.sin() * 0.8).clamp(-1.0, 1.0);
        let hazard_y = (phase.cos() * 0.8).clamp(-1.0, 1.0);
        let hazard_near = t >= 6 && t % 5 == 0;
        let mut noise = || (rng.next_f32() - 0.5) * 0.08;
        x[4] = pos_x + noise();
        x[5] = pos_y + noise();
        x[6] = if hazard_near { 1.0 } else { hazard_x * 0.25 };
        x[7] = if hazard_near { hazard_y } else { 0.0 };

        let act = if hazard_near { (cue + 2) % ACT_DIM } else { cue };
        match act {
            0 => pos_x = (pos_x + 0.1).min(1.0),
            1 => pos_x = (pos_x - 0.1).max(-1.0),
            2 => pos_y = (pos_y + 0.1).min(1.0),
            _ => pos_y = (pos_y - 0.1).max(-1.0),
        }
        phase += 0.35;
        obs.push(x);
        targets.push(act);
    }

    let final_dist = (pos_x * pos_x + pos_y * pos_y).sqrt();
    (obs, targets, final_dist)
}

fn argmax(v: &[f32]) -> usize {
    let mut best = 0;
    for i in 1..v.len() {
        if v[i] > v[best] {
            best = i;
        }
    }
    best
}

fn build_controller(d: usize, m_s: usize, m_l: usize, syn_depth: usize, cadence: u32, seed: u64) -> (Ctm<CmmMemory>, ParamStore) {
    let mut store = ParamStore::new();
    let mut rng = SimpleRng::new(seed);
    let cfg = CtmCoreConfig {
        d_in: OBS_DIM,
        d,
        m_s,
        nlm_hidden: 8,
        n_sync: d,
        out_dims: ACT_DIM,
        syn_depth,
    };
    let mem_cfg = CmmConfig {
        m_l,
        blocks: 1,
        heads: 4,
        residual: Residual::Gated,
        cadence: NonZeroU32::new(cadence.max(1)).unwrap(),
        recall_k: 2,
        ..Default::default()
    };
    let ctm = Ctm::<CmmMemory>::build_with(
        "bot",
        cfg,
        CoreOptions::cmm_v4(syn_depth),
        &mem_cfg,
        &mut store,
        &mut rng,
    );
    init_log_spaced_decay(&mut store, 0.35, 4.5);
    (ctm, store)
}

fn main() {
    let args = parse_args();
    println!("=== modgrad bot_controller (pure CPU) ===");

    // ── Phase 1: Train Ctm<CmmMemory> on partial-observability control ──────
    let (ctm, mut store) = build_controller(args.d, 4, 6, 4, 2, 2026);
    println!(
        "\n[1/3] Training Ctm<CmmMemory> (d={}, params={}, int8≈{} KB, steps={})",
        args.d,
        store.data.len(),
        store.data.len() / 1024,
        args.steps
    );

    let mut rng = SimpleRng::new(7);
    let grid = EppsPulleyGrid::default();
    let opt_cfg = OptimizerConfig {
        lr: 3e-3,
        grad_clip: 1.0,
        ..Default::default()
    };
    let mut opt_state = AdamW::init(store.data.len(), &opt_cfg);
    let batch = 8usize;

    let mut first_loss = 0.0f32;
    let mut last_loss = 0.0f32;
    let mut first_acc = 0.0f32;
    let mut last_acc = 0.0f32;
    let t_train = Instant::now();

    for step in 0..args.steps {
        let mut episodes = Vec::with_capacity(batch);
        for _ in 0..batch {
            episodes.push(sample_episode(&mut rng));
        }

        let mut tape = Tape::new();
        let p = store.lift_tape(&mut tape);
        let mut st = ctm.init(&mut tape, &p, batch, &Reset::Learned);
        let mut prev_z = st.z.clone();
        let mut ce_acc = None;
        let mut settle_acc = None;
        let mut z_last = None;
        let mut correct = 0usize;
        let mut total_tok = 0usize;

        for t in 0..EPISODE_LEN {
            let mut x_buf = Vec::with_capacity(batch * OBS_DIM);
            let mut tgts = Vec::with_capacity(batch);
            for (obs, acts, _) in &episodes {
                x_buf.extend_from_slice(&obs[t]);
                tgts.push(acts[t]);
            }
            let x = Ctm::<CmmMemory>::input(&mut tape, &x_buf, batch, OBS_DIM);
            let logits = ctm.step(&mut tape, &p, &mut st, &x, batch);

            // Track online action accuracy across the hidden-cue steps (t >= 1)
            if t >= 1 {
                let ldata = &tape.val(logits).data;
                for b in 0..batch {
                    if argmax(&ldata[b * ACT_DIM..(b + 1) * ACT_DIM]) == tgts[b] {
                        correct += 1;
                    }
                    total_tok += 1;
                }
            }

            let ce = tape.softmax_cross_entropy(logits, tgts);
            ce_acc = Some(match ce_acc {
                None => ce,
                Some(prev) => Ops::add(&mut tape, &prev, &ce),
            });
            if t >= EPISODE_LEN - 2 {
                let sp = settle_penalty(&mut tape, &prev_z, &st.z, 0.01);
                settle_acc = Some(match settle_acc {
                    None => sp,
                    Some(prev) => Ops::add(&mut tape, &prev, &sp),
                });
            }
            prev_z = st.z.clone();
            if t == EPISODE_LEN - 1 {
                z_last = Some(st.z.clone());
            }
        }

        let ce_mean = Ops::scalar_mul(&mut tape, &ce_acc.unwrap(), 1.0 / EPISODE_LEN as f32);
        let sig_raw = sigreg_sampled(&mut tape, z_last.as_ref().unwrap(), 16, &mut rng, &grid);
        let sig = Ops::scalar_mul(&mut tape, &sig_raw, 0.02);
        let loss0 = Ops::add(&mut tape, &ce_mean, &sig);
        let loss = Ops::add(&mut tape, &loss0, &settle_acc.unwrap());

        let lv = tape.val(loss).data[0];
        let acc = correct as f32 / total_tok.max(1) as f32;
        if step == 0 {
            first_loss = lv;
            first_acc = acc;
        }
        last_loss = lv;
        last_acc = acc;

        let frac = step as f32 / args.steps.max(1) as f32;
        let lr = opt_cfg.lr * (0.2 + 0.8 * 0.5 * (1.0 + (std::f32::consts::PI * frac).cos()));
        let g = tape.backward(loss);
        let grads = store.collect_grads(&g, &p);
        opt_state = AdamW::step(&mut store.data, &grads, opt_state, lr, opt_cfg.grad_clip);

        if step == 0 || (step + 1) % (args.steps / 4).max(1) == 0 || step + 1 == args.steps {
            println!("  step {:3}/{:<3} loss={lv:.4} cue_memory_acc={:.1}% lr={lr:.5}", step + 1, args.steps, acc * 100.0);
        }
    }
    println!(
        "  done in {:.2}s: loss {:.4} -> {:.4}, accuracy {:.1}% -> {:.1}%",
        t_train.elapsed().as_secs_f32(),
        first_loss,
        last_loss,
        first_acc * 100.0,
        last_acc * 100.0
    );

    // ── Phase 2: Pause-time consolidation + FeltEpisodicMemory retention ────
    println!("\n[2/3] Pause-time reverse consolidation + FeltEpisodicMemory (4 zones, budget=8)");
    let mut ea = Eager;
    let pe = store.lift(&mut ea);
    let n_zones = 4usize;
    let budget = 8usize; // 4 chain heads + 4 felt slots (strictly smaller than 12 total episodes)
    let mut fifo = FeltEpisodicMemory::new(Some(budget), 0.3);
    let mut felt = FeltEpisodicMemory::new(Some(budget), 0.3);
    let p_fifo = Oldest;
    let p_felt = KeepHeadsAndLatestFelt::new(|zone: &usize| *zone as u64);

    // Record 1 salient episode per zone (alternating goal/hazard), then 2 routine patrols per zone.
    let mut t_clock = 0u64;
    let mut expected_tags = Vec::new();
    for round in 0..3 {
        for zone in 0..n_zones {
            let (obs, _, dist) = sample_episode(&mut rng);
            let mut st = ctm.init(&mut ea, &pe, 1, &Reset::Learned);
            let mut salience = SalienceBuffer::new(4);
            for (step_idx, x_arr) in obs.iter().enumerate() {
                let x = Ctm::<CmmMemory>::input(&mut ea, x_arr, 1, OBS_DIM);
                let _ = ctm.step(&mut ea, &pe, &mut st, &x, 1);
                let s = x_arr[6].abs() + if step_idx == 0 { 1.0 } else { 0.0 };
                salience.push(s, x);
            }
            // Dormant reverse-replay consolidation between episodes (0 µs during active control).
            let replay = salience.drain_reverse_salient(3);
            consolidate_reverse(&ctm, &mut ea, &pe, &mut st, &replay, 1);

            // Pure internal latent state (zero raw obs, zero affect floats inside tokens).
            let affect = if round == 0 {
                if zone % 2 == 0 {
                    expected_tags.push((zone, TAG_POSITIVE, t_clock));
                    Affect { valence: 0.9, arousal: 0.85, surprise: 0.4 + dist * 0.1 }
                } else {
                    expected_tags.push((zone, TAG_NEGATIVE, t_clock));
                    Affect { valence: -0.9, arousal: 0.95, surprise: 0.5 }
                }
            } else {
                Affect { valence: 0.0, arousal: 0.1, surprise: 0.05 }
            };
            let snap = snapshot_from_state(&st, 0, affect);
            fifo.record(zone, t_clock, snap.clone(), &p_fifo);
            felt.record(zone, t_clock, snap, &p_felt);
            t_clock += 1;
        }
    }

    let fifo_hits = expected_tags
        .iter()
        .filter(|&&(z, tag, ts)| fifo.recall_felt(&z, tag).is_some_and(|e| e.time == ts))
        .count();
    let felt_hits = expected_tags
        .iter()
        .filter(|&&(z, tag, ts)| felt.recall_felt(&z, tag).is_some_and(|e| e.time == ts))
        .count();
    println!(
        "  exact felt recall after {} routine patrols: FeltEpisodicMemory {}/{} ({:.0}%) vs FIFO {}/{} ({:.0}%)",
        n_zones * 2,
        felt_hits,
        expected_tags.len(),
        100.0 * felt_hits as f32 / expected_tags.len() as f32,
        fifo_hits,
        expected_tags.len(),
        100.0 * fifo_hits as f32 / expected_tags.len() as f32,
    );

    // Closed-loop recall check: inject FeltEpisodicMemory snapshots back into [sink; B; E; A]
    let pos_snap = felt.recall_felt(&0, TAG_POSITIVE).map(|e| &e.payload);
    let neg_snap = felt.recall_felt(&1, TAG_NEGATIVE).map(|e| &e.payload);
    let probe_obs = sample_episode(&mut rng).0[0];
    let x_probe = Ctm::<CmmMemory>::input(&mut ea, &probe_obs, 1, OBS_DIM);
    let mut run_with = |s: Option<&modgrad_memory::experience::ExperienceSnapshot>| {
        let mut st = ctm.init(&mut ea, &pe, 1, &Reset::Learned);
        st.set_recall(pack_snapshots(&mut ea, &[s], args.d, 2));
        let _ = ctm.step(&mut ea, &pe, &mut st, &x_probe, 1);
        let y = ctm.step(&mut ea, &pe, &mut st, &x_probe, 1);
        y.data
    };
    let y_none = run_with(None);
    let y_pos = run_with(pos_snap);
    let y_neg = run_with(neg_snap);
    let l2 = |a: &[f32], b: &[f32]| -> f32 {
        a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f32>().sqrt()
    };
    println!(
        "  closed-loop recall effect: ||y(pos)-y(none)||={:.4} ||y(pos)-y(neg)||={:.4}",
        l2(&y_pos, &y_none),
        l2(&y_pos, &y_neg),
    );

    // ── Phase 3: Edge single-core CPU latency & footprint benchmark ─────────
    let (bench_ctm, bench_store) = build_controller(args.bench_d, 6, 6, 4, 2, 99);
    let bp = bench_store.lift(&mut ea);
    let mut bst = bench_ctm.init(&mut ea, &bp, 1, &Reset::Learned);
    let x_bench = Ctm::<CmmMemory>::input(&mut ea, &[0.25, -0.1, 0.0, 0.4, 0.1, -0.3, 0.0, 0.0], 1, OBS_DIM);
    // Warmup
    for _ in 0..20 {
        let _ = bench_ctm.step(&mut ea, &bp, &mut bst, &x_bench, 1);
    }
    let t0 = Instant::now();
    for _ in 0..args.bench_ticks {
        let _ = bench_ctm.step(&mut ea, &bp, &mut bst, &x_bench, 1);
    }
    let elapsed_us = t0.elapsed().as_secs_f64() * 1e6;
    let us_per_step = elapsed_us / args.bench_ticks as f64;
    let max_hz = 1e6 / us_per_step;
    let params = bench_store.data.len();
    println!("\n[3/3] Single-core CPU Eager latency benchmark (d={}, syn_depth=4, m_s=6, m_l=6)", args.bench_d);
    println!("  params={params} | int8≈{:.1} KB | {:.1} µs/step | max≈{:.0} Hz", params as f64 / 1024.0, us_per_step, max_hz);
}
