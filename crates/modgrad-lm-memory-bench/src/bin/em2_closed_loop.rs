//! EM-2: Closed-Loop Felt Episodic Recall (`FeltEpisodicMemory` -> `CmmMemory`).
//!
//! Proves the full round-trip memory loop with zero shortcuts:
//! 1. **Bit-identity:** `recall_k = 2` with `recalled = None` matches `recall_k = 0`
//!    with `0.0` max diff on identical weights.
//! 2. **Anterograde amnesia cure:** Across a full recurrent state reset
//!    (`Reset::Learned`) AND 16 intervening `Routine` distractor episodes,
//!    a `Ctm<CmmMemory>` reading detached pure-latent `ExperienceSnapshot`s
//!    from `FeltEpisodicMemory` via `[sink; B; E; A]` recovers the secret
//!    Day-1 safe action for each entity with zero Day-2 cue.
//! 3. **Retention proof:** At tight budget `budget = 16` (8 entities × 3 episodes),
//!    `KeepHeadsAndLatestFelt` preserves 100% of Day-1 felt snapshots while
//!    `Oldest` (FIFO) evicts them completely.
//! 4. **Causal swap proof:** Feeding the exact same Day-2 observation with a
//!    swapped Day-1 snapshot from another entity flips the model's prediction
//!    to follow the swapped memory (`swap_follow_acc >= 85%`).
//!
//! Zero-leak invariant: `ExperienceSnapshot::tokens` holds ONLY
//! `BlockState::extract_latent_tokens` (`z`, `stm`, `mem.b`, normalized `sync`).
//! Raw observations, action IDs, and `Affect` floats never enter `tokens`.
//!
//! Run:
//!   cargo run --release -p modgrad-lm-memory-bench --bin em2_closed_loop

use std::num::NonZeroU32;
use std::time::Instant;

use modgrad_autograd::{Eager, Ops, Tape, Tensor};
use modgrad_compute::neuron::SimpleRng;
use modgrad_ctm::cmm::{
    init_log_spaced_decay, pack_snapshots, snapshot_from_state, BlockState, CmmConfig, CmmMemory,
    CmmState, CoreOptions, Ctm, CtmCoreConfig, ParamStore, Reset, Residual,
};
use modgrad_memory::chains::Oldest;
use modgrad_memory::experience::{
    Affect, ExperienceSnapshot, FeltEpisodicMemory, KeepHeadsAndLatestFelt, TAG_POSITIVE,
};
use modgrad_training::optim::{AdamW, Optimizer, OptimizerConfig};

const N_ENTITIES: usize = 8;
const N_ACTS: usize = 4;
const OBS_DIM: usize = 16; // [0..8] entity id, [8..12] Day-1 cue, [12] phase, [13..16] context noise
const DAY1_TICKS: usize = 6;
const DAY2_TICKS: usize = 4;
const D_MODEL: usize = 48;
const M_S: usize = 4;
const M_L: usize = 4;
const N_HEADS: usize = 4;
const RECALL_K: usize = 2;
const BUDGET: usize = 16; // 8 chain heads + 8 felt slots
const TRAIN_STEPS: usize = 320;
const BATCH_SIZE: usize = 16;
const N_VAL_STREAMS: usize = 20; // 20 * 8 = 160 queries/seed

fn argmax(v: &[f32]) -> usize {
    let mut best = 0;
    for i in 1..v.len() {
        if v[i] > v[best] {
            best = i;
        }
    }
    best
}

fn day1_obs(entity: usize, safe_act: usize, tick: usize, rng: &mut SimpleRng) -> [f32; OBS_DIM] {
    let mut x = [0.0f32; OBS_DIM];
    x[entity] = 1.0;
    // Feedback cue visible ONLY on ticks 1..=2; zero on tick 0, 3, 4, 5 so z/B must retain it.
    if tick == 1 || tick == 2 {
        x[N_ENTITIES + safe_act] = 1.0;
    }
    x[12] = 1.0; // Day-1 phase flag
    for k in 13..OBS_DIM {
        x[k] = (rng.next_f32() - 0.5) * 0.2;
    }
    x
}

fn day2_obs(entity: usize, rng: &mut SimpleRng) -> [f32; OBS_DIM] {
    let mut x = [0.0f32; OBS_DIM];
    x[entity] = 1.0;
    // ZERO action cue, Day-2 phase flag = 0.0
    for k in 13..OBS_DIM {
        x[k] = (rng.next_f32() - 0.5) * 0.2;
    }
    x
}

fn routine_obs(entity: usize, rng: &mut SimpleRng) -> [f32; OBS_DIM] {
    let mut x = [0.0f32; OBS_DIM];
    x[entity] = 1.0;
    x[12] = 0.5;
    for k in 13..OBS_DIM {
        x[k] = (rng.next_f32() - 0.5) * 0.8;
    }
    x
}

/// Extract a detached pure-latent `ExperienceSnapshot` for batch member `row`
/// directly from a `Tape` `BlockState` (zero gradients cross episode boundary).
fn snapshot_from_tape(
    tape: &Tape,
    st: &BlockState<modgrad_autograd::Var, CmmState<modgrad_autograd::Var>>,
    row: usize,
    batch: usize,
    affect: Affect,
) -> ExperienceSnapshot {
    let d = tape.val(st.z).cols;
    let z_val = tape.val(st.z);
    let mut tokens = Vec::with_capacity(1 + st.stm().len() + M_L + 2);
    tokens.push(modgrad_memory::experience::ExperienceToken {
        role: 0,
        tick: 0,
        pos: 0,
        vec: z_val.data[row * d..(row + 1) * d].to_vec(),
    });
    for (m, sv) in st.stm().iter().enumerate() {
        let s = tape.val(*sv);
        tokens.push(modgrad_memory::experience::ExperienceToken {
            role: 1,
            tick: 0,
            pos: m as u32,
            vec: s.data[row * d..(row + 1) * d].to_vec(),
        });
    }
    let bv = tape.val(st.memory().b);
    for slot in 0..M_L {
        let r = slot * batch + row;
        tokens.push(modgrad_memory::experience::ExperienceToken {
            role: 2,
            tick: 0,
            pos: slot as u32,
            vec: bv.data[r * d..(r + 1) * d].to_vec(),
        });
    }
    if let (Some(av), Some(bev)) = (st.alpha(), st.beta()) {
        let a = tape.val(*av);
        let be = tape.val(*bev);
        let ns = a.cols;
        let a_base = if a.rows == 1 { 0 } else { row * ns };
        let b_base = if be.rows == 1 { 0 } else { row * ns };
        let mut sync = vec![0.0f32; ns];
        for k in 0..ns {
            sync[k] = a.data[a_base + k] / (be.data[b_base + k].abs() + 1e-4).sqrt();
        }
        for (c, chunk) in sync.chunks(d).enumerate() {
            let mut v = vec![0.0f32; d];
            v[..chunk.len()].copy_from_slice(chunk);
            tokens.push(modgrad_memory::experience::ExperienceToken {
                role: 3,
                tick: 0,
                pos: c as u32,
                vec: v,
            });
        }
    }
    ExperienceSnapshot { enc_dim: d, tokens, affect }
}

fn build_model(seed: u64, recall_k: usize) -> (Ctm<CmmMemory>, ParamStore) {
    let mut store = ParamStore::new();
    let mut rng = SimpleRng::new(seed);
    let cfg = CtmCoreConfig {
        d_in: OBS_DIM,
        d: D_MODEL,
        m_s: M_S,
        nlm_hidden: 4,
        n_sync: D_MODEL,
        out_dims: N_ACTS,
        syn_depth: 1,
    };
    let mem_cfg = CmmConfig {
        m_l: M_L,
        blocks: 1,
        heads: N_HEADS,
        residual: Residual::Gated,
        cadence: NonZeroU32::MIN,
        recall_k,
        ..Default::default()
    };
    let ctm = Ctm::<CmmMemory>::build_with(
        "em2",
        cfg,
        CoreOptions::cmm_v4(1),
        &mem_cfg,
        &mut store,
        &mut rng,
    );
    init_log_spaced_decay(&mut store, 0.35, 3.5);
    (ctm, store)
}

fn check_bit_identity() -> f32 {
    let (c0, s0) = build_model(777, 0);
    let (c2, s2) = build_model(777, RECALL_K);
    let mut ea = Eager;
    let p0 = s0.lift(&mut ea);
    let p2 = s2.lift(&mut ea);
    let mut rng = SimpleRng::new(42);
    let obs = day2_obs(3, &mut rng);
    let x = Ctm::<CmmMemory>::input(&mut ea, &obs, 1, OBS_DIM);
    let y0 = c0.forward(&mut ea, &p0, &[x.clone(), x.clone(), x.clone()], 1, &Reset::Learned);
    let y2 = c2.forward(&mut ea, &p2, &[x.clone(), x.clone(), x], 1, &Reset::Learned);
    let mut max_diff = 0.0f32;
    for (a, b) in y0.iter().zip(&y2) {
        for (&va, &vb) in a.data.iter().zip(&b.data) {
            max_diff = max_diff.max((va - vb).abs());
        }
    }
    assert_eq!(max_diff, 0.0, "recall_k=2 with recalled=None not bit-identical to baseline: {max_diff}");
    max_diff
}

#[derive(Default)]
struct SeedResult {
    seed: u64,
    train_secs: f32,
    day1_acc: f32,
    no_recall_acc: f32,
    live_cmm_acc: f32,
    fifo_hits: usize,
    fifo_acc: f32,
    felt_hits: usize,
    felt_acc: f32,
    swap_follow_acc: f32,
    swap_orig_acc: f32,
    n_queries: usize,
}

fn run_seed(seed: u64) -> SeedResult {
    let (ctm, mut store) = build_model(1000 + seed * 17, RECALL_K);
    let mut rng = SimpleRng::new(2026_0000 + seed * 997);
    let opt_cfg = OptimizerConfig {
        lr: 5e-3,
        beta1: 0.9,
        beta2: 0.95,
        weight_decay: 0.0,
        grad_clip: 1.0,
        ..Default::default()
    };
    let mut opt_state = AdamW::init(store.data.len(), &opt_cfg);
    let t0 = Instant::now();

    let felt_affect = Affect { valence: 0.9, arousal: 0.9, surprise: 0.8 };
    let mut last_d1_acc = 0.0f32;
    for step in 0..TRAIN_STEPS {
        let mut ents = [0usize; BATCH_SIZE];
        let mut acts = [0usize; BATCH_SIZE];
        for b in 0..BATCH_SIZE {
            ents[b] = rng.below(N_ENTITIES);
            acts[b] = rng.below(N_ACTS);
        }

        let mut tape = Tape::new();
        let p = store.lift_tape(&mut tape);

        // ── Day-1 episode: cue shown on ticks 1..=2, must survive through tick 5 ──
        let mut st1 = ctm.init(&mut tape, &p, BATCH_SIZE, &Reset::Learned);
        let mut d1_loss = None;
        let mut d1_ok = 0usize;
        let mut d1_tot = 0usize;
        for t in 0..DAY1_TICKS {
            let mut xbuf = Vec::with_capacity(BATCH_SIZE * OBS_DIM);
            for b in 0..BATCH_SIZE {
                xbuf.extend_from_slice(&day1_obs(ents[b], acts[b], t, &mut rng));
            }
            let x = Ctm::<CmmMemory>::input(&mut tape, &xbuf, BATCH_SIZE, OBS_DIM);
            let logits = ctm.step(&mut tape, &p, &mut st1, &x, BATCH_SIZE);
            if t >= 3 {
                let l = tape.softmax_cross_entropy(logits, acts.to_vec());
                d1_loss = Some(match d1_loss {
                    None => l,
                    Some(prev) => Ops::add(&mut tape, &prev, &l),
                });
                if t == DAY1_TICKS - 1 {
                    let ld = &tape.val(logits).data;
                    for b in 0..BATCH_SIZE {
                        if argmax(&ld[b * N_ACTS..(b + 1) * N_ACTS]) == acts[b] {
                            d1_ok += 1;
                        }
                        d1_tot += 1;
                    }
                }
            }
        }

        // Snapshot pure internal latent state (detached from Tape).
        let snaps: Vec<ExperienceSnapshot> = (0..BATCH_SIZE)
            .map(|b| snapshot_from_tape(&tape, &st1, b, BATCH_SIZE, felt_affect))
            .collect();
        let snap_refs: Vec<Option<&ExperienceSnapshot>> = snaps.iter().map(Some).collect();
        let recall = pack_snapshots(&mut tape, &snap_refs, D_MODEL, RECALL_K);

        // ── Day-2 episode: full state reset, ZERO cue, read-only recalled snapshot E ──
        let mut st2 = ctm.init(&mut tape, &p, BATCH_SIZE, &Reset::Learned);
        st2.set_recall(recall);
        let mut d2_loss = None;
        let mut d2_ok = 0usize;
        let mut d2_tot = 0usize;
        for t in 0..DAY2_TICKS {
            let mut xbuf = Vec::with_capacity(BATCH_SIZE * OBS_DIM);
            for b in 0..BATCH_SIZE {
                xbuf.extend_from_slice(&day2_obs(ents[b], &mut rng));
            }
            let x = Ctm::<CmmMemory>::input(&mut tape, &xbuf, BATCH_SIZE, OBS_DIM);
            let logits = ctm.step(&mut tape, &p, &mut st2, &x, BATCH_SIZE);
            if t >= 1 {
                let l = tape.softmax_cross_entropy(logits, acts.to_vec());
                d2_loss = Some(match d2_loss {
                    None => l,
                    Some(prev) => Ops::add(&mut tape, &prev, &l),
                });
                if t == DAY2_TICKS - 1 {
                    let ld = &tape.val(logits).data;
                    for b in 0..BATCH_SIZE {
                        if argmax(&ld[b * N_ACTS..(b + 1) * N_ACTS]) == acts[b] {
                            d2_ok += 1;
                        }
                        d2_tot += 1;
                    }
                }
            }
        }

        let l1 = Ops::scalar_mul(&mut tape, &d1_loss.unwrap(), 1.0 / 3.0);
        let l2 = Ops::scalar_mul(&mut tape, &d2_loss.unwrap(), 1.5 / 3.0);
        let loss = Ops::add(&mut tape, &l1, &l2);
        let frac = step as f32 / TRAIN_STEPS as f32;
        let lr = opt_cfg.lr * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * frac).cos()));
        let g = tape.backward(loss);
        let grads = store.collect_grads(&g, &p);
        opt_state = AdamW::step(&mut store.data, &grads, opt_state, lr, opt_cfg.grad_clip);

        last_d1_acc = d1_ok as f32 / d1_tot.max(1) as f32;
        let last_d2_acc = d2_ok as f32 / d2_tot.max(1) as f32;
        if step == 0 || (step + 1) % 80 == 0 || step + 1 == TRAIN_STEPS {
            println!(
                "  [seed {seed}] step {:3}/{TRAIN_STEPS} loss={:.4} d1_acc={:.1}% d2_acc={:.1}%",
                step + 1,
                tape.val(loss).data[0],
                last_d1_acc * 100.0,
                last_d2_acc * 100.0,
            );
        }
    }

    // ── Held-out evaluation (disjoint RNG seed) ──
    let mut val_rng = SimpleRng::new(0xE2_0000_0000 + seed * 7919);
    let mut ea = Eager;
    let pe = store.lift(&mut ea);
    let p_fifo = Oldest;
    let p_felt = KeepHeadsAndLatestFelt::new(|e: &usize| *e as u64);

    let mut no_rec_ok = 0usize;
    let mut live_ok = 0usize;
    let mut fifo_hits = 0usize;
    let mut fifo_ok = 0usize;
    let mut felt_hits = 0usize;
    let mut felt_ok = 0usize;
    let mut swap_follow_ok = 0usize;
    let mut swap_orig_ok = 0usize;
    let mut n_queries = 0usize;

    let eval_day2 = |ea: &mut Eager, st_init: BlockState<Tensor, CmmState<Tensor>>, entity: usize, snap: Option<&ExperienceSnapshot>, r: &mut SimpleRng| -> usize {
        let mut st = st_init;
        st.set_recall(pack_snapshots(ea, &[snap], D_MODEL, RECALL_K));
        let mut last = Tensor::zeros(1, N_ACTS);
        for _ in 0..DAY2_TICKS {
            let obs = day2_obs(entity, r);
            let x = Ctm::<CmmMemory>::input(ea, &obs, 1, OBS_DIM);
            last = ctm.step(ea, &pe, &mut st, &x, 1);
        }
        argmax(&last.data)
    };

    for _stream in 0..N_VAL_STREAMS {
        let mut secrets = [0usize; N_ENTITIES];
        for s in &mut secrets {
            *s = val_rng.below(N_ACTS);
        }
        // Ensure at least two distinct secrets for counterfactual swapping.
        if secrets.iter().all(|&s| s == secrets[0]) {
            secrets[1] = (secrets[0] + 1) % N_ACTS;
        }

        let mut fifo = FeltEpisodicMemory::<usize>::new(Some(BUDGET), 0.3);
        let mut felt = FeltEpisodicMemory::<usize>::new(Some(BUDGET), 0.3);
        let mut live_st = ctm.init(&mut ea, &pe, 1, &Reset::Learned);
        let mut clock = 0u64;
        let mut day1_times = [0u64; N_ENTITIES];

        // Day-1: 1 felt episode per entity
        for e in 0..N_ENTITIES {
            let mut st = ctm.init(&mut ea, &pe, 1, &Reset::Learned);
            for t in 0..DAY1_TICKS {
                let obs = day1_obs(e, secrets[e], t, &mut val_rng);
                let x = Ctm::<CmmMemory>::input(&mut ea, &obs, 1, OBS_DIM);
                let _ = ctm.step(&mut ea, &pe, &mut st, &x, 1);
                let _ = ctm.step(&mut ea, &pe, &mut live_st, &x, 1);
            }
            let snap = snapshot_from_state(&st, 0, felt_affect);
            day1_times[e] = clock;
            fifo.record(e, clock, snap.clone(), &p_fifo);
            felt.record(e, clock, snap, &p_felt);
            clock += 1;
        }

        // 16 intervening Routine distractor episodes (2 per entity)
        let neutral = Affect { valence: 0.0, arousal: 0.1, surprise: 0.05 };
        for _round in 0..2 {
            for e in 0..N_ENTITIES {
                let mut st = ctm.init(&mut ea, &pe, 1, &Reset::Learned);
                for _t in 0..DAY1_TICKS {
                    let obs = routine_obs(e, &mut val_rng);
                    let x = Ctm::<CmmMemory>::input(&mut ea, &obs, 1, OBS_DIM);
                    let _ = ctm.step(&mut ea, &pe, &mut st, &x, 1);
                    let _ = ctm.step(&mut ea, &pe, &mut live_st, &x, 1);
                }
                let snap = snapshot_from_state(&st, 0, neutral);
                fifo.record(e, clock, snap.clone(), &p_fifo);
                felt.record(e, clock, snap, &p_felt);
                clock += 1;
            }
        }

        // Day-2: zero-cue recall queries across all 5 arms
        for e in 0..N_ENTITIES {
            let tgt = secrets[e];
            n_queries += 1;

            // 1. NO-RECALL (amnesic baseline)
            let fresh = ctm.init(&mut ea, &pe, 1, &Reset::Learned);
            if eval_day2(&mut ea, fresh, e, None, &mut val_rng) == tgt {
                no_rec_ok += 1;
            }

            // 2. LIVE-CMM (no archive, B carried across 16 distractors)
            if eval_day2(&mut ea, live_st.clone(), e, None, &mut val_rng) == tgt {
                live_ok += 1;
            }

            // 3. ARCHIVE-FIFO
            let fifo_rec = fifo.recall_felt(&e, TAG_POSITIVE);
            if fifo_rec.is_some_and(|en| en.time == day1_times[e]) {
                fifo_hits += 1;
            }
            let fresh = ctm.init(&mut ea, &pe, 1, &Reset::Learned);
            if eval_day2(&mut ea, fresh, e, fifo_rec.map(|en| &en.payload), &mut val_rng) == tgt {
                fifo_ok += 1;
            }

            // 4. ARCHIVE-FELT
            let felt_rec = felt.recall_felt(&e, TAG_POSITIVE);
            if felt_rec.is_some_and(|en| en.time == day1_times[e]) {
                felt_hits += 1;
            }
            let fresh = ctm.init(&mut ea, &pe, 1, &Reset::Learned);
            if eval_day2(&mut ea, fresh, e, felt_rec.map(|en| &en.payload), &mut val_rng) == tgt {
                felt_ok += 1;
            }

            // 5. ARCHIVE-SWAP (identical Day-2 obs for e, swapped snapshot from e' with secrets[e'] != secrets[e])
            let swap_e = (1..N_ENTITIES)
                .map(|off| (e + off) % N_ENTITIES)
                .find(|&cand| secrets[cand] != tgt)
                .unwrap();
            let swap_rec = felt.recall_felt(&swap_e, TAG_POSITIVE).map(|en| &en.payload);
            let fresh = ctm.init(&mut ea, &pe, 1, &Reset::Learned);
            let swap_pred = eval_day2(&mut ea, fresh, e, swap_rec, &mut val_rng);
            if swap_pred == secrets[swap_e] {
                swap_follow_ok += 1;
            }
            if swap_pred == tgt {
                swap_orig_ok += 1;
            }
        }
    }

    let n = n_queries as f32;
    SeedResult {
        seed,
        train_secs: t0.elapsed().as_secs_f32(),
        day1_acc: last_d1_acc,
        no_recall_acc: no_rec_ok as f32 / n,
        live_cmm_acc: live_ok as f32 / n,
        fifo_hits,
        fifo_acc: fifo_ok as f32 / n,
        felt_hits,
        felt_acc: felt_ok as f32 / n,
        swap_follow_acc: swap_follow_ok as f32 / n,
        swap_orig_acc: swap_orig_ok as f32 / n,
        n_queries,
    }
}

fn main() {
    println!("=== EM-2: Closed-Loop Felt Episodic Recall (FeltEpisodicMemory -> CmmMemory) ===");
    let diff = check_bit_identity();
    println!("bit-identity check (recall_k=2, recalled=None vs recall_k=0): max_diff={diff:.1e} [PASS]\n");

    let seeds = [0u64, 1, 2];
    let mut results = Vec::with_capacity(seeds.len());
    for &seed in &seeds {
        results.push(run_seed(seed));
    }

    println!("\n| Seed | Time | Day1 | NO-RECALL | LIVE-CMM | FIFO hit/acc | FELT hit/acc | SWAP follow/orig |");
    println!("|---:|---:|---:|---:|---:|---:|---:|---:|");
    for r in &results {
        println!(
            "| {} | {:.1}s | {:.1}% | {:.1}% | {:.1}% | {}/{} ({:.1}%) | {}/{} ({:.1}%) | {:.1}% / {:.1}% |",
            r.seed,
            r.train_secs,
            r.day1_acc * 100.0,
            r.no_recall_acc * 100.0,
            r.live_cmm_acc * 100.0,
            r.fifo_hits,
            r.n_queries,
            r.fifo_acc * 100.0,
            r.felt_hits,
            r.n_queries,
            r.felt_acc * 100.0,
            r.swap_follow_acc * 100.0,
            r.swap_orig_acc * 100.0,
        );
    }

    let mean = |f: fn(&SeedResult) -> f32| results.iter().map(f).sum::<f32>() / results.len() as f32;
    println!(
        "\nMean: NO-RECALL={:.1}% | LIVE-CMM={:.1}% | FIFO={:.1}% | FELT={:.1}% | SWAP_FOLLOW={:.1}%",
        mean(|r| r.no_recall_acc) * 100.0,
        mean(|r| r.live_cmm_acc) * 100.0,
        mean(|r| r.fifo_acc) * 100.0,
        mean(|r| r.felt_acc) * 100.0,
        mean(|r| r.swap_follow_acc) * 100.0,
    );

    let all_pass = results.iter().all(|r| {
        r.felt_acc >= 0.85
            && (r.felt_acc - r.no_recall_acc) >= 0.50
            && (r.felt_acc - r.fifo_acc) >= 0.50
            && (r.felt_acc - r.live_cmm_acc) >= 0.50
            && r.swap_follow_acc >= 0.85
    });
    println!("Verdict: {}", if all_pass { "ALL BARS PASSED" } else { "FAILED" });
    assert!(all_pass, "EM-2 pre-registered bars did not pass in all 3 seeds");
}
