//! EM-3: Human-Like Episodic Memory & Bio-Methods Ablation (`EpisodeStore` + `Ctm<CmmMemory>` + `bio::*`).
//!
//! Pure CPU, 3 seeds (`0, 1, 2`). Two parts:
//!
//! ## Part 1: Waking Human-Like Episodic Memory (all 7 `AFFECT_AND_EPISODIC.md §7` properties)
//! Closed-loop `EpisodeStore` (4-facet kWTA hippocampus: what/where/when/feeling)
//! wired into `Ctm<CmmMemory>` (`[sink; B; E; A]`, `recall_k = 2`), keeping the
//! zero-leak invariant (`ExperienceSnapshot::tokens` contains only detached CMM
//! latent tensors, never raw observations, labels, or `Affect` floats):
//! - **P1** Single-facet partial-cue recall (`where_`-only + closed-loop CTM, and `feeling`-only)
//! - **P2** Pattern separation (near-duplicate `what` in same `where_` stay distinct with margin)
//! - **P3** Temporal contiguity (`when`-cued `t±1` ranks above `t±5`)
//! - **P4** Emotional enhancement + **retroactive tagging** (`EpisodeStore::boost_window`)
//! - **P5** Reconsolidation / reappraisal (`bio::pain::on_overcoming` + `EpisodeStore::reappraise`)
//! - **P6** Causal swap test (swapping recalled `EpisodeId` flips CTM decision)
//! - **P7** Salient reverse-replay consolidation (`SalienceBuffer` -> `consolidate_reverse`)
//!
//! ## Part 2: Multi-Cycle Chronic Anterograde Amnesia Cure (5 Days × Sleep -> DELETE STORE)
//! Trains a shared Day-0 `Ctm<CmmMemory>` on 8 base skills, then runs 5 consecutive
//! days × sleep cycles introducing 2 novel painful 1-shot lessons/day (10 total).
//! After Sleep 5, **`drop(store)` deletes the episodic store completely**, and all
//! 6 arms are evaluated with `Reset::Learned` + `recalled = None`:
//! 1. `NO-SLEEP (Twin)` — amnesia floor
//! 2. `NAIVE-SLEEP` — new episodes only, zero base replay (catastrophic forgetting)
//! 3. `SLEEP+UNI-REPLAY` — supervised new episodes + static base replay
//! 4. `BIO-MAXRL+REPLAY` — `rl_weights::maxrl_weights` (`K = 12` dreams) + static base replay
//! 5. `BIO-PAIN+NEUROMOD` — `AdaptivePainFocus` + `LossBaseline`/`on_overcoming`/`lr_scale` + `Neuromodulators` + `reappraise` + `Homeostasis` + static replay
//! 6. `BIO-FULL` — MaxRL + PainFocus + Neuromod + `bio::consolidation` relative-step clamp & Pareto safety capture
//!
//! Run:
//!   cargo run --release -p modgrad-lm-memory-bench --bin em3_human_episodic

use std::collections::HashMap;
use std::num::NonZeroU32;
use std::time::Instant;

use modgrad_autograd::{Eager, Ops, Tape, Tensor, Var};
use modgrad_compute::neuron::SimpleRng;
use modgrad_ctm::bio::{
    dream::AdaptivePainFocus,
    homeostasis::Homeostasis,
    neuromod::Neuromodulators,
    pain::{self, LossBaseline, PainConfig},
};
use modgrad_ctm::cmm::{
    consolidate_reverse, init_log_spaced_decay, pack_snapshots, snapshot_from_state, BlockState,
    CmmConfig, CmmMemory, CmmState, CoreOptions, Ctm, CtmCoreConfig, ParamStore, Reset, Residual,
    SalienceBuffer,
};
use modgrad_memory::episode::{
    Affect as EpAffect, Cue, EncoderId, EpisodeId, EpisodeStore, Facet, Precision, Recall,
    StoreConfig,
};
use modgrad_memory::experience::{Affect, ExperienceSnapshot, ExperienceToken};
use modgrad_training::optim::{AdamW, Optimizer, OptimizerConfig};
use modgrad_training::rl_weights::maxrl_weights;

const N_ENTITIES: usize = 8;
const N_ACTS: usize = 4;
const OBS_DIM: usize = 16;
const DAY1_TICKS: usize = 6;
const DAY2_TICKS: usize = 4;
const D_MODEL: usize = 48;
const M_S: usize = 4;
const M_L: usize = 4;
const N_HEADS: usize = 4;
const RECALL_K: usize = 2;

const N_BASE: usize = 8;
const N_DAYS: usize = 5;
const LESSONS_PER_DAY: usize = 2;
const N_NOVEL: usize = N_DAYS * LESSONS_PER_DAY;
const SLEEP_STEPS: usize = 40;
const DREAM_K: usize = 12;

fn argmax(v: &[f32]) -> usize {
    let mut best = 0;
    for i in 1..v.len() {
        if v[i] > v[best] {
            best = i;
        }
    }
    best
}

fn sample_categorical(logits: &[f32], temp: f32, rng: &mut SimpleRng) -> usize {
    let t = temp.max(1e-3);
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|&l| ((l - max_l) / t).exp()).collect();
    let sum: f32 = exps.iter().sum();
    let mut u = rng.next_f32() * sum;
    for (i, &e) in exps.iter().enumerate() {
        if u <= e {
            return i;
        }
        u -= e;
    }
    logits.len() - 1
}

fn onehot_enc(name: &str) -> EncoderId {
    EncoderId { model: name.into(), layer: 0, precision: Precision::F32, version: 1 }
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
        "em3",
        cfg,
        CoreOptions::cmm_v4(1),
        &mem_cfg,
        &mut store,
        &mut rng,
    );
    init_log_spaced_decay(&mut store, 0.35, 3.5);
    (ctm, store)
}

fn snapshot_from_tape(
    tape: &Tape,
    st: &BlockState<Var, CmmState<Var>>,
    row: usize,
    batch: usize,
    affect: Affect,
) -> ExperienceSnapshot {
    let d = tape.val(st.z).cols;
    let z_val = tape.val(st.z);
    let mut tokens = Vec::with_capacity(1 + st.stm().len() + M_L + 2);
    tokens.push(ExperienceToken {
        role: 0,
        tick: 0,
        pos: 0,
        vec: z_val.data[row * d..(row + 1) * d].to_vec(),
    });
    for (m, sv) in st.stm().iter().enumerate() {
        let s = tape.val(*sv);
        tokens.push(ExperienceToken {
            role: 1,
            tick: 0,
            pos: m as u32,
            vec: s.data[row * d..(row + 1) * d].to_vec(),
        });
    }
    let bv = tape.val(st.memory().b);
    for slot in 0..M_L {
        let r = slot * batch + row;
        tokens.push(ExperienceToken {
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
            tokens.push(ExperienceToken {
                role: 3,
                tick: 0,
                pos: c as u32,
                vec: v,
            });
        }
    }
    ExperienceSnapshot { enc_dim: d, tokens, affect }
}

// ─── Part 1: Waking Human-Like Episodic Memory ───────────────────────────────────────

fn p1_day1_obs(entity: usize, safe_act: usize, tick: usize, rng: &mut SimpleRng) -> [f32; OBS_DIM] {
    let mut x = [0.0f32; OBS_DIM];
    x[entity] = 1.0;
    if tick == 1 || tick == 2 {
        x[N_ENTITIES + safe_act] = 1.0;
    }
    x[12] = 1.0;
    for k in 13..OBS_DIM {
        x[k] = (rng.next_f32() - 0.5) * 0.2;
    }
    x
}

fn p1_day2_obs(entity: usize, rng: &mut SimpleRng) -> [f32; OBS_DIM] {
    let mut x = [0.0f32; OBS_DIM];
    x[entity] = 1.0;
    for k in 13..OBS_DIM {
        x[k] = (rng.next_f32() - 0.5) * 0.2;
    }
    x
}

fn p1_routine_obs(entity: usize, rng: &mut SimpleRng) -> [f32; OBS_DIM] {
    let mut x = [0.0f32; OBS_DIM];
    x[entity] = 1.0;
    x[12] = 0.5;
    for k in 13..OBS_DIM {
        x[k] = (rng.next_f32() - 0.5) * 0.8;
    }
    x
}

fn where_facet(entity: usize, enc: &EncoderId) -> Facet {
    let mut v = vec![0.0f32; N_ENTITIES];
    v[entity] = 1.0;
    Facet { enc: enc.clone(), v }
}

fn what_facet(snap: &ExperienceSnapshot, enc: &EncoderId) -> Facet {
    // Use pure latent z (role 0) as the EpisodeStore `what` facet (zero raw obs/labels).
    let z = snap.tokens.iter().find(|t| t.role == 0).map(|t| t.vec.clone()).unwrap_or_else(|| vec![0.0; D_MODEL]);
    Facet { enc: enc.clone(), v: z }
}

#[derive(Default)]
struct Part1Metrics {
    seed: u64,
    p1_where_hit: f32,
    p1_ctm_acc: f32,
    p1_feel_hit: f32,
    p2_sep_ok: f32,
    p3_near_far_ratio: f32,
    p4_retro_surv: f32,
    p4_retro_acc: f32,
    p4_unboost_surv: f32,
    p4_fifo_surv: f32,
    p5_reappraise_ok: bool,
    p5_others_untouched: bool,
    p6_swap_follow: f32,
    p6_swap_orig: f32,
    p7_consolidate_delta: f32,
}

fn run_part1(seed: u64) -> Part1Metrics {
    let (ctm, mut store_p) = build_model(1000 + seed * 17, RECALL_K);
    let mut rng = SimpleRng::new(2026_1000 + seed * 997);
    let opt_cfg = OptimizerConfig { lr: 5e-3, beta1: 0.9, beta2: 0.95, weight_decay: 0.0, grad_clip: 1.0, ..Default::default() };
    let mut opt = AdamW::init(store_p.data.len(), &opt_cfg);
    let felt_aff = Affect { valence: 0.9, arousal: 0.9, surprise: 0.8 };

    // Train closed-loop Ctm<CmmMemory> to read detached EpisodeStore latent snapshots.
    const P1_STEPS: usize = 280;
    const BS: usize = 16;
    for step in 0..P1_STEPS {
        let mut ents = [0usize; BS];
        let mut acts = [0usize; BS];
        for b in 0..BS {
            ents[b] = rng.below(N_ENTITIES);
            acts[b] = rng.below(N_ACTS);
        }
        let mut tape = Tape::new();
        let p = store_p.lift_tape(&mut tape);
        let mut st1 = ctm.init(&mut tape, &p, BS, &Reset::Learned);
        let mut d1_loss = None;
        for t in 0..DAY1_TICKS {
            let mut xbuf = Vec::with_capacity(BS * OBS_DIM);
            for b in 0..BS {
                xbuf.extend_from_slice(&p1_day1_obs(ents[b], acts[b], t, &mut rng));
            }
            let x = Ctm::<CmmMemory>::input(&mut tape, &xbuf, BS, OBS_DIM);
            let logits = ctm.step(&mut tape, &p, &mut st1, &x, BS);
            if t >= 3 {
                let l = tape.softmax_cross_entropy(logits, acts.to_vec());
                d1_loss = Some(match d1_loss { None => l, Some(prev) => Ops::add(&mut tape, &prev, &l) });
            }
        }
        let snaps: Vec<ExperienceSnapshot> = (0..BS).map(|b| snapshot_from_tape(&tape, &st1, b, BS, felt_aff)).collect();
        let snap_refs: Vec<Option<&ExperienceSnapshot>> = snaps.iter().map(Some).collect();
        let recall = pack_snapshots(&mut tape, &snap_refs, D_MODEL, RECALL_K);

        let mut st2 = ctm.init(&mut tape, &p, BS, &Reset::Learned);
        st2.set_recall(recall);
        let mut d2_loss = None;
        for t in 0..DAY2_TICKS {
            let mut xbuf = Vec::with_capacity(BS * OBS_DIM);
            for b in 0..BS {
                xbuf.extend_from_slice(&p1_day2_obs(ents[b], &mut rng));
            }
            let x = Ctm::<CmmMemory>::input(&mut tape, &xbuf, BS, OBS_DIM);
            let logits = ctm.step(&mut tape, &p, &mut st2, &x, BS);
            if t >= 1 {
                let l = tape.softmax_cross_entropy(logits, acts.to_vec());
                d2_loss = Some(match d2_loss { None => l, Some(prev) => Ops::add(&mut tape, &prev, &l) });
            }
        }
        let l1 = Ops::scalar_mul(&mut tape, &d1_loss.unwrap(), 1.0 / 3.0);
        let l2 = Ops::scalar_mul(&mut tape, &d2_loss.unwrap(), 1.5 / 3.0);
        let loss = Ops::add(&mut tape, &l1, &l2);
        let frac = step as f32 / P1_STEPS as f32;
        let lr = opt_cfg.lr * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * frac).cos()));
        let g = tape.backward(loss);
        let grads = store_p.collect_grads(&g, &p);
        opt = AdamW::step(&mut store_p.data, &grads, opt, lr, opt_cfg.grad_clip);
    }

    let mut ea = Eager;
    let pe = store_p.lift(&mut ea);
    let mut vrng = SimpleRng::new(0xE3_1000_0000 + seed * 7919);
    let enc_what = onehot_enc("cmm-z-latent");
    let enc_where = onehot_enc("entity-ctx");

    let eval_d2 = |ea: &mut Eager, ent: usize, snap: Option<&ExperienceSnapshot>, r: &mut SimpleRng| -> usize {
        let mut st = ctm.init(ea, &pe, 1, &Reset::Learned);
        st.set_recall(pack_snapshots(ea, &[snap], D_MODEL, RECALL_K));
        let mut last = Tensor::zeros(1, N_ACTS);
        for _ in 0..DAY2_TICKS {
            let obs = p1_day2_obs(ent, r);
            let x = Ctm::<CmmMemory>::input(ea, &obs, 1, OBS_DIM);
            last = ctm.step(ea, &pe, &mut st, &x, 1);
        }
        argmax(&last.data)
    };

    // P1 (where_-only + closed-loop CTM) & P6 (causal swap) across 15 streams
    let (mut p1_hits, mut p1_ok, mut p6_follow, mut p6_orig, mut p1_tot) = (0usize, 0usize, 0usize, 0usize, 0usize);
    let (mut p4_retro_s, mut p4_retro_a, mut p4_unb_s, mut p4_fifo_s, mut p4_tot) = (0usize, 0usize, 0usize, 0usize, 0usize);
    for _stream in 0..15 {
        let mut secrets = [0usize; N_ENTITIES];
        for s in &mut secrets { *s = vrng.below(N_ACTS); }
        if secrets.iter().all(|&s| s == secrets[0]) { secrets[1] = (secrets[0] + 1) % N_ACTS; }

        let mut ep_store = EpisodeStore::new(StoreConfig {
            capacity: 32,
            min_margin: 0.05,
            min_sim: 0.2,
            ..StoreConfig::new(32, enc_what.clone(), D_MODEL, enc_where.clone(), N_ENTITIES)
        });
        let mut payloads: HashMap<EpisodeId, ExperienceSnapshot> = HashMap::new();
        let mut ids = Vec::new();
        for e in 0..N_ENTITIES {
            let mut st = ctm.init(&mut ea, &pe, 1, &Reset::Learned);
            for t in 0..DAY1_TICKS {
                let x = Ctm::<CmmMemory>::input(&mut ea, &p1_day1_obs(e, secrets[e], t, &mut vrng), 1, OBS_DIM);
                let _ = ctm.step(&mut ea, &pe, &mut st, &x, 1);
            }
            let snap = snapshot_from_state(&st, 0, felt_aff);
            let id = ep_store.store(
                what_facet(&snap, &enc_what),
                where_facet(e, &enc_where),
                EpAffect { valence: 0.5, arousal: 0.7, confidence: 0.8 },
            ).unwrap();
            payloads.insert(id, snap);
            ids.push(id);
        }
        // Query with where_ ONLY
        for e in 0..N_ENTITIES {
            p1_tot += 1;
            let cue = Cue { where_: Some(where_facet(e, &enc_where)), ..Default::default() };
            if let Recall::Hit { id, .. } = ep_store.peek(&cue).unwrap() {
                if id == ids[e] {
                    p1_hits += 1;
                    if eval_d2(&mut ea, e, payloads.get(&id), &mut vrng) == secrets[e] {
                        p1_ok += 1;
                    }
                }
            }
            // P6 swap test
            let swap_e = (1..N_ENTITIES).map(|o| (e + o) % N_ENTITIES).find(|&c| secrets[c] != secrets[e]).unwrap();
            let pred = eval_d2(&mut ea, e, payloads.get(&ids[swap_e]), &mut vrng);
            if pred == secrets[swap_e] { p6_follow += 1; }
            if pred == secrets[e] { p6_orig += 1; }
        }

        // P4: Emotional enhancement + retroactive tagging under tight capacity (12) + 16 distractors
        let mut tight = EpisodeStore::new(StoreConfig::new(12, enc_what.clone(), D_MODEL, enc_where.clone(), N_ENTITIES));
        let mut tight_pay: HashMap<EpisodeId, ExperienceSnapshot> = HashMap::new();
        let mut fifo_ids = Vec::new();
        let mut d1_ids = [EpisodeId { slot: 0, generation: 0 }; N_ENTITIES];
        for e in 0..N_ENTITIES {
            let mut st = ctm.init(&mut ea, &pe, 1, &Reset::Learned);
            for t in 0..DAY1_TICKS {
                let x = Ctm::<CmmMemory>::input(&mut ea, &p1_day1_obs(e, secrets[e], t, &mut vrng), 1, OBS_DIM);
                let _ = ctm.step(&mut ea, &pe, &mut st, &x, 1);
            }
            let snap = snapshot_from_state(&st, 0, Affect::default());
            // Initially ALL 8 episodes are encoded NEUTRAL (arousal = 0.0)
            let id = tight.store(
                what_facet(&snap, &enc_what),
                where_facet(e, &enc_where),
                EpAffect { valence: 0.0, arousal: 0.0, confidence: 0.5 },
            ).unwrap();
            tight_pay.insert(id, snap);
            d1_ids[e] = id;
            fifo_ids.push(id);
            // For the first 4 entities, a painful shock arrives right AFTER (window = 1),
            // retroactively boosting the preceding neutral episode!
            if e < 4 {
                let _ = tight.boost_window(1, 0.95, Some(-0.9));
            }
        }
        // Flood with 16 neutral routine distractors (FIFO retains only last 12 of 24 total -> 0/8 Day-1!)
        for _r in 0..2 {
            for e in 0..N_ENTITIES {
                let mut st = ctm.init(&mut ea, &pe, 1, &Reset::Learned);
                for _t in 0..DAY1_TICKS {
                    let x = Ctm::<CmmMemory>::input(&mut ea, &p1_routine_obs(e, &mut vrng), 1, OBS_DIM);
                    let _ = ctm.step(&mut ea, &pe, &mut st, &x, 1);
                }
                let snap = snapshot_from_state(&st, 0, Affect::default());
                let id = tight.store(
                    what_facet(&snap, &enc_what),
                    where_facet(e, &enc_where),
                    EpAffect { valence: 0.0, arousal: 0.0, confidence: 0.5 },
                ).unwrap();
                fifo_ids.push(id);
            }
        }
        let fifo_kept = &fifo_ids[fifo_ids.len().saturating_sub(12)..];
        for e in 0..4 {
            p4_tot += 1;
            if tight.get(d1_ids[e]).is_some() {
                p4_retro_s += 1;
                if eval_d2(&mut ea, e, tight_pay.get(&d1_ids[e]), &mut vrng) == secrets[e] {
                    p4_retro_a += 1;
                }
            }
            if fifo_kept.contains(&d1_ids[e]) { p4_fifo_s += 1; }
        }
        for e in 4..N_ENTITIES {
            if tight.get(d1_ids[e]).is_some() { p4_unb_s += 1; }
        }
    }

    // P1 feeling-only recall (8 distinct feelings)
    let mut feel_store = EpisodeStore::new(StoreConfig::new(16, enc_what.clone(), D_MODEL, enc_where.clone(), N_ENTITIES));
    let feelings: [EpAffect; 8] = [
        EpAffect { valence: -0.95, arousal: 0.95, confidence: 0.1 },
        EpAffect { valence: 0.95, arousal: 0.95, confidence: 0.9 },
        EpAffect { valence: -0.8, arousal: 0.2, confidence: 0.8 },
        EpAffect { valence: 0.8, arousal: 0.2, confidence: 0.2 },
        EpAffect { valence: 0.0, arousal: 0.9, confidence: 0.1 },
        EpAffect { valence: 0.0, arousal: 0.1, confidence: 0.95 },
        EpAffect { valence: -0.4, arousal: 0.6, confidence: 0.95 },
        EpAffect { valence: 0.4, arousal: 0.6, confidence: 0.05 },
    ];
    let f_ids: Vec<EpisodeId> = (0..8).map(|i| {
        let what = Facet { enc: enc_what.clone(), v: (0..D_MODEL).map(|_| vrng.next_normal()).collect() };
        feel_store.store(what, where_facet(i, &enc_where), feelings[i]).unwrap()
    }).collect();
    let mut feel_ok = 0usize;
    for i in 0..8 {
        if matches!(feel_store.peek(&Cue { feeling: Some(feelings[i]), ..Default::default() }).unwrap(), Recall::Hit { id, .. } if id == f_ids[i]) {
            feel_ok += 1;
        }
    }

    // P2: Pattern separation (near-duplicate what, same where_, different time)
    let mut sep_store = EpisodeStore::new(StoreConfig::new(64, enc_what.clone(), D_MODEL, enc_where.clone(), N_ENTITIES));
    let mut sep_ok = 0usize;
    for pair in 0..10 {
        let base: Vec<f32> = (0..D_MODEL).map(|_| vrng.next_normal()).collect();
        let near: Vec<f32> = base.iter().map(|x| x + 0.05 * vrng.next_normal()).collect();
        let place = where_facet(pair % N_ENTITIES, &enc_where);
        let f = EpAffect { valence: 0.2, arousal: 0.5, confidence: 0.5 };
        let a = sep_store.store(Facet { enc: enc_what.clone(), v: base.clone() }, place.clone(), f).unwrap();
        for _ in 0..6 {
            let d: Vec<f32> = (0..D_MODEL).map(|_| vrng.next_normal()).collect();
            let _ = sep_store.store(Facet { enc: enc_what.clone(), v: d }, where_facet(0, &enc_where), f);
        }
        let b = sep_store.store(Facet { enc: enc_what.clone(), v: near.clone() }, place.clone(), f).unwrap();
        let mut pair_good = true;
        for (id, v) in [(a, base), (b, near)] {
            let when = sep_store.get(id).unwrap().when.clone();
            let cue = Cue { what: Some(Facet { enc: enc_what.clone(), v }), where_: Some(place.clone()), when: Some(when), feeling: Some(f) };
            match sep_store.peek(&cue).unwrap() {
                Recall::Hit { id: got, margin, .. } if got == id && margin > sep_store.config().min_margin => {}
                _ => pair_good = false,
            }
        }
        if pair_good { sep_ok += 1; }
    }

    // P3: Temporal contiguity (t±1 vs t±5)
    let mut t_store = EpisodeStore::new(StoreConfig::new(128, enc_what.clone(), D_MODEL, enc_where.clone(), N_ENTITIES));
    let t_ids: Vec<EpisodeId> = (0..100).map(|i| {
        let v: Vec<f32> = (0..D_MODEL).map(|_| vrng.next_normal()).collect();
        t_store.store(Facet { enc: enc_what.clone(), v }, where_facet(i % N_ENTITIES, &enc_where), EpAffect::default()).unwrap()
    }).collect();
    let (mut near_s, mut far_s) = (0.0f32, 0.0f32);
    let sim_of = |ranked: &[(EpisodeId, f32)], id: EpisodeId| ranked.iter().find(|r| r.0 == id).map_or(0.0, |r| r.1);
    for t in 10..90 {
        let cue = Cue { when: Some(t_store.get(t_ids[t]).unwrap().when.clone()), ..Default::default() };
        let ranked = t_store.nearest(&cue, 100).unwrap();
        near_s += sim_of(&ranked, t_ids[t - 1]) + sim_of(&ranked, t_ids[t + 1]);
        far_s += sim_of(&ranked, t_ids[t - 5]) + sim_of(&ranked, t_ids[t + 5]);
    }

    // P5: Reconsolidation / Reappraisal (pain::on_overcoming + EpisodeStore::reappraise)
    let mut rc_store = EpisodeStore::new(StoreConfig::new(8, enc_what.clone(), D_MODEL, enc_where.clone(), N_ENTITIES));
    let painful = EpAffect { valence: -0.9, arousal: 0.95, confidence: 0.8 };
    let v0: Vec<f32> = (0..D_MODEL).map(|_| vrng.next_normal()).collect();
    let v1: Vec<f32> = (0..D_MODEL).map(|_| vrng.next_normal()).collect();
    let id0 = rc_store.store(Facet { enc: enc_what.clone(), v: v0 }, where_facet(0, &enc_where), painful).unwrap();
    let id1 = rc_store.store(Facet { enc: enc_what.clone(), v: v1 }, where_facet(1, &enc_where), painful).unwrap();
    let other_before = rc_store.get(id1).unwrap().clone();
    let mut homeo = Homeostasis::default();
    let mut nm = Neuromodulators::default();
    let pcfg = PainConfig::default();
    let resp = pain::on_overcoming(&mut homeo, &mut nm, painful.valence, true, &pcfg);
    let relieved = EpAffect { valence: resp.valence_for_storage, arousal: 0.35, confidence: 0.95 };
    rc_store.reappraise(id0, relieved, 0.95).unwrap();
    let p5_reappraise_ok = resp.relief && resp.valence_for_storage > 0.0
        && matches!(rc_store.peek(&Cue { feeling: Some(relieved), ..Default::default() }).unwrap(), Recall::Hit { id, .. } if id == id0);
    let p5_others_untouched = rc_store.get(id1).unwrap() == &other_before;

    // P7: SalienceBuffer -> consolidate_reverse
    let mut sbuf = SalienceBuffer::new(4);
    let mut st_con = ctm.init(&mut ea, &pe, 1, &Reset::Learned);
    let mut st_plain = st_con.clone();
    let base_x = Ctm::<CmmMemory>::input(&mut ea, &p1_day2_obs(0, &mut vrng), 1, OBS_DIM);
    let _ = ctm.step(&mut ea, &pe, &mut st_con, &base_x, 1);
    let _ = ctm.step(&mut ea, &pe, &mut st_plain, &base_x, 1);
    for (sal, ent) in [(0.1f32, 1usize), (0.95, 2), (0.2, 3), (0.8, 4)] {
        sbuf.push(sal, Ctm::<CmmMemory>::input(&mut ea, &p1_day1_obs(ent, 1, 1, &mut vrng), 1, OBS_DIM));
    }
    let replay_xs = sbuf.drain_reverse_salient(2);
    consolidate_reverse(&ctm, &mut ea, &pe, &mut st_con, &replay_xs, 1);
    let y_con = ctm.step(&mut ea, &pe, &mut st_con, &base_x, 1);
    let y_plain = ctm.step(&mut ea, &pe, &mut st_plain, &base_x, 1);
    let p7_consolidate_delta: f32 = y_con.data.iter().zip(&y_plain.data).map(|(a, b)| (a - b).abs()).sum();

    Part1Metrics {
        seed,
        p1_where_hit: p1_hits as f32 / p1_tot.max(1) as f32,
        p1_ctm_acc: p1_ok as f32 / p1_tot.max(1) as f32,
        p1_feel_hit: feel_ok as f32 / 8.0,
        p2_sep_ok: sep_ok as f32 / 10.0,
        p3_near_far_ratio: near_s / far_s.max(1e-6),
        p4_retro_surv: p4_retro_s as f32 / p4_tot.max(1) as f32,
        p4_retro_acc: p4_retro_a as f32 / p4_tot.max(1) as f32,
        p4_unboost_surv: p4_unb_s as f32 / p4_tot.max(1) as f32,
        p4_fifo_surv: p4_fifo_s as f32 / p4_tot.max(1) as f32,
        p5_reappraise_ok,
        p5_others_untouched,
        p6_swap_follow: p6_follow as f32 / p1_tot.max(1) as f32,
        p6_swap_orig: p6_orig as f32 / p1_tot.max(1) as f32,
        p7_consolidate_delta,
    }
}

// ─── Part 2: 5-Day × Sleep Chronic Anterograde Amnesia Cure (6-Arm Bio Ablation) ──────

fn ctx_obs(ctx_id: usize, rng: &mut SimpleRng) -> [f32; OBS_DIM] {
    let mut x = [0.0f32; OBS_DIM];
    x[ctx_id % 8] = 1.0;
    let grp = ctx_id / 8; // 0 = base (0..8), 1 = novel A (8..16), 2 = novel B (16..18)
    x[8 + grp.min(2)] = 1.0;
    x[11] = if grp == 0 { 0.0 } else { 1.0 };
    for k in 12..OBS_DIM {
        x[k] = (rng.next_f32() - 0.5) * 0.08;
    }
    x
}

fn eval_ctx_set(
    ctm: &Ctm<CmmMemory>,
    store: &ParamStore,
    ctxs: &[usize],
    targets: &[usize],
    seed: u64,
) -> (f32, f32) {
    let mut ea = Eager;
    let pe = store.lift(&mut ea);
    let mut rng = SimpleRng::new(seed);
    let mut ok = 0usize;
    let mut loss_sum = 0.0f32;
    let trials = 4usize;
    for &c in ctxs {
        for _ in 0..trials {
            let mut st = ctm.init(&mut ea, &pe, 1, &Reset::Learned);
            st.clear_recall(); // STRICT: zero episodic store!
            let x = Ctm::<CmmMemory>::input(&mut ea, &ctx_obs(c, &mut rng), 1, OBS_DIM);
            let y = ctm.step(&mut ea, &pe, &mut st, &x, 1);
            let tgt = targets[c];
            if argmax(&y.data) == tgt { ok += 1; }
            let mx = y.data.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let lse = y.data.iter().map(|&v| (v - mx).exp()).sum::<f32>().ln() + mx;
            loss_sum += lse - y.data[tgt];
        }
    }
    let n = (ctxs.len() * trials).max(1) as f32;
    (ok as f32 / n, loss_sum / n)
}

#[derive(Clone, Copy)]
struct BioArmSpec {
    name: &'static str,
    do_sleep: bool,
    use_replay: bool,
    use_maxrl: bool,
    use_pain_focus: bool,
    use_neuromod: bool,
    use_pareto: bool,
}

const BIO_ARMS: [BioArmSpec; 6] = [
    BioArmSpec { name: "NO-SLEEP (Twin)",  do_sleep: false, use_replay: false, use_maxrl: false, use_pain_focus: false, use_neuromod: false, use_pareto: false },
    BioArmSpec { name: "NAIVE-SLEEP",      do_sleep: true,  use_replay: false, use_maxrl: false, use_pain_focus: false, use_neuromod: false, use_pareto: false },
    BioArmSpec { name: "SLEEP+UNI-REPLAY", do_sleep: true,  use_replay: true,  use_maxrl: false, use_pain_focus: false, use_neuromod: false, use_pareto: false },
    BioArmSpec { name: "BIO-MAXRL+REPLAY", do_sleep: true,  use_replay: true,  use_maxrl: true,  use_pain_focus: false, use_neuromod: false, use_pareto: false },
    BioArmSpec { name: "BIO-PAIN+NEUROMOD",do_sleep: true,  use_replay: true,  use_maxrl: false, use_pain_focus: true,  use_neuromod: true,  use_pareto: false },
    BioArmSpec { name: "BIO-FULL",         do_sleep: true,  use_replay: true,  use_maxrl: true,  use_pain_focus: true,  use_neuromod: true,  use_pareto: true  },
];

#[derive(Default)]
struct Part2ArmResult {
    seed: u64,
    arm: &'static str,
    base_acc: f32,
    day1_acc: f32,
    all_novel_acc: f32,
    rollbacks: usize,
    overcome: usize,
}

fn run_part2(seed: u64) -> (f32, Vec<Part2ArmResult>) {
    let (ctm, mut base_store) = build_model(3000 + seed * 31, RECALL_K);
    let mut rng = SimpleRng::new(2026_3000 + seed * 1009);
    let total_ctx = N_BASE + N_NOVEL;
    let mut targets = vec![0usize; total_ctx];
    for t in &mut targets { *t = rng.below(N_ACTS); }
    let base_ctxs: Vec<usize> = (0..N_BASE).collect();
    let day1_ctxs: Vec<usize> = vec![N_BASE, N_BASE + 1];
    let all_novel_ctxs: Vec<usize> = (N_BASE..total_ctx).collect();

    // Day 0: master the 8 base skills (recalled = None, pure permanent weights)
    let opt_cfg = OptimizerConfig { lr: 5e-3, beta1: 0.9, beta2: 0.95, weight_decay: 0.0, grad_clip: 1.0, ..Default::default() };
    let mut d0_opt = AdamW::init(base_store.data.len(), &opt_cfg);
    for step in 0..180 {
        let mut tape = Tape::new();
        let p = base_store.lift_tape(&mut tape);
        let mut st = ctm.init(&mut tape, &p, N_BASE, &Reset::Learned);
        let mut xbuf = Vec::with_capacity(N_BASE * OBS_DIM);
        for c in 0..N_BASE { xbuf.extend_from_slice(&ctx_obs(c, &mut rng)); }
        let x = Ctm::<CmmMemory>::input(&mut tape, &xbuf, N_BASE, OBS_DIM);
        let y = ctm.step(&mut tape, &p, &mut st, &x, N_BASE);
        let loss = tape.softmax_cross_entropy(y, targets[0..N_BASE].to_vec());
        let frac = step as f32 / 180.0;
        let lr = opt_cfg.lr * (0.2 + 0.8 * 0.5 * (1.0 + (std::f32::consts::PI * frac).cos()));
        let g = tape.backward(loss);
        let grads = base_store.collect_grads(&g, &p);
        d0_opt = AdamW::step(&mut base_store.data, &grads, d0_opt, lr, 1.0);
    }
    let (d0_base_acc, _) = eval_ctx_set(&ctm, &base_store, &base_ctxs, &targets, 88_000 + seed);

    let enc_what = onehot_enc("cmm-z-latent");
    let enc_where = onehot_enc("ctx-id");
    let mut out = Vec::with_capacity(BIO_ARMS.len());

    for arm in BIO_ARMS {
        let mut w_store = base_store.clone();
        let s_cfg = OptimizerConfig { lr: 4e-3, beta1: 0.9, beta2: 0.95, weight_decay: 0.0, grad_clip: 1.0, ..Default::default() };
        let mut opt = AdamW::init(w_store.data.len(), &s_cfg);
        let mut arm_rng = SimpleRng::new(2026_9000 + seed * 131);

        // Episodic store persists across the 5 days, then gets DELETED before final eval.
        let mut ep_store = EpisodeStore::new(StoreConfig::new(32, enc_what.clone(), D_MODEL, enc_where.clone(), 1));
        let mut ep_ids: Vec<(usize, EpisodeId)> = Vec::new();
        let mut seen_novel: Vec<usize> = Vec::new();

        // Bio state
        let mut focus = AdaptivePainFocus::new(N_NOVEL, 0.7);
        let mut loss_bl = LossBaseline::new(0.85);
        let mut homeo = Homeostasis::default();
        let mut nm = Neuromodulators::default();
        let pcfg = PainConfig::default();
        let mut rollbacks = 0usize;
        let mut overcome = 0usize;

        for day in 0..N_DAYS {
            // Wake: encounter 2 new painful 1-shot lessons
            for k in 0..LESSONS_PER_DAY {
                let ctx_id = N_BASE + day * LESSONS_PER_DAY + k;
                seen_novel.push(ctx_id);
                let mut ea = Eager;
                let pe = w_store.lift(&mut ea);
                let mut st = ctm.init(&mut ea, &pe, 1, &Reset::Learned);
                let x = Ctm::<CmmMemory>::input(&mut ea, &ctx_obs(ctx_id, &mut arm_rng), 1, OBS_DIM);
                let _ = ctm.step(&mut ea, &pe, &mut st, &x, 1);
                let snap = snapshot_from_state(&st, 0, Affect { valence: -0.9, arousal: 0.95, surprise: 0.9 });
                let ep_id = ep_store.store(
                    what_facet(&snap, &enc_what),
                    Facet { enc: enc_where.clone(), v: vec![ctx_id as f32 / total_ctx as f32] },
                    EpAffect { valence: -0.9, arousal: 0.95, confidence: 0.7 },
                ).unwrap();
                ep_ids.push((ctx_id, ep_id));
                homeo.emotional_pressure = (homeo.emotional_pressure + 0.35).min(1.0);
                homeo.buffer_pressure = (ep_store.len() as f32 / 16.0).min(1.0);
                homeo.recompute_pressure();
            }

            if !arm.do_sleep {
                continue;
            }

            let snapshot = w_store.data.clone();
            let (_, base_loss_before) = eval_ctx_set(&ctm, &w_store, &base_ctxs, &targets, 99_000 + seed * 13 + day as u64);

            for _step in 0..SLEEP_STEPS {
                // Choose novel episode index (uniform vs AdaptivePainFocus priority)
                let pick_pos = if arm.use_pain_focus && seen_novel.len() > 1 {
                    let weights: Vec<f32> = (0..seen_novel.len()).map(|i| focus.weight(i)).collect();
                    let sum: f32 = weights.iter().sum();
                    let mut u = arm_rng.next_f32() * sum;
                    let mut chosen = seen_novel.len() - 1;
                    for (i, &w) in weights.iter().enumerate() {
                        if u <= w { chosen = i; break; }
                        u -= w;
                    }
                    chosen
                } else {
                    arm_rng.below(seen_novel.len())
                };
                let nov_ctx = seen_novel[pick_pos];
                let nov_tgt = targets[nov_ctx];

                // Bio neuromod LR scaling
                let lr_mult = if arm.use_neuromod {
                    pain::lr_scale(&nm).clamp(0.6, 1.8)
                } else {
                    1.0
                };
                let base_lr = if arm.use_maxrl { 5.0e-3 } else { 4.0e-3 };
                let step_lr = base_lr * lr_mult;

                let mut tape = Tape::new();
                let p = w_store.lift_tape(&mut tape);
                let mut total_loss: Option<Var> = None;

                // Novel lesson loss: MaxRL (self-generated dreams) vs supervised CE
                let (nov_loss_val, nov_correct) = if arm.use_maxrl {
                    // Sample DREAM_K completions from current policy (no teacher action passed into sampling)
                    let mut st_d = ctm.init(&mut tape, &p, 1, &Reset::Learned);
                    let x_d = Ctm::<CmmMemory>::input(&mut tape, &ctx_obs(nov_ctx, &mut arm_rng), 1, OBS_DIM);
                    let logits = ctm.step(&mut tape, &p, &mut st_d, &x_d, 1);
                    let ld = tape.val(logits).data.clone();
                    let mut samples = Vec::with_capacity(DREAM_K);
                    let mut rewards = Vec::with_capacity(DREAM_K);
                    for _ in 0..DREAM_K {
                        let a = sample_categorical(&ld, 1.0, &mut arm_rng);
                        rewards.push(if a == nov_tgt { 1.0f32 } else { 0.0f32 });
                        samples.push(a);
                    }
                    let weights = maxrl_weights(&rewards).unwrap();
                    let p_hat = rewards.iter().sum::<f32>() / DREAM_K as f32;
                    let mut l_acc: Option<Var> = None;
                    for (a, w) in samples.into_iter().zip(weights) {
                        if w > 0.0 {
                            let ce = tape.softmax_cross_entropy(logits, vec![a]);
                            let lw = Ops::scalar_mul(&mut tape, &ce, w / DREAM_K as f32);
                            l_acc = Some(match l_acc { None => lw, Some(prev) => Ops::add(&mut tape, &prev, &lw) });
                        }
                    }
                    let lv = l_acc.as_ref().map(|v| tape.val(*v).data[0]).unwrap_or(0.0);
                    if let Some(la) = l_acc {
                        total_loss = Some(la);
                    }
                    (lv, p_hat >= 0.5)
                } else {
                    let mut st_n = ctm.init(&mut tape, &p, 1, &Reset::Learned);
                    let x_n = Ctm::<CmmMemory>::input(&mut tape, &ctx_obs(nov_ctx, &mut arm_rng), 1, OBS_DIM);
                    let y_n = ctm.step(&mut tape, &p, &mut st_n, &x_n, 1);
                    let lv = {
                        let d = &tape.val(y_n).data;
                        let mx = d.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        d.iter().map(|&v| (v - mx).exp()).sum::<f32>().ln() + mx - d[nov_tgt]
                    };
                    let ok = argmax(&tape.val(y_n).data) == nov_tgt;
                    let ce = tape.softmax_cross_entropy(y_n, vec![nov_tgt]);
                    total_loss = Some(ce);
                    (lv, ok)
                };

                // Optional interleaved static replay of base skills (4 random base skills/step)
                if arm.use_replay {
                    let mut r_ctxs = Vec::with_capacity(4);
                    let mut r_tgts = Vec::with_capacity(4);
                    let mut xbuf = Vec::with_capacity(4 * OBS_DIM);
                    for _ in 0..4 {
                        let bc = arm_rng.below(N_BASE);
                        r_ctxs.push(bc);
                        r_tgts.push(targets[bc]);
                        xbuf.extend_from_slice(&ctx_obs(bc, &mut arm_rng));
                    }
                    let mut st_r = ctm.init(&mut tape, &p, 4, &Reset::Learned);
                    let x_r = Ctm::<CmmMemory>::input(&mut tape, &xbuf, 4, OBS_DIM);
                    let y_r = ctm.step(&mut tape, &p, &mut st_r, &x_r, 4);
                    let rep_l = tape.softmax_cross_entropy(y_r, r_tgts);
                    total_loss = Some(match total_loss {
                        None => rep_l,
                        Some(prev) => {
                            let scaled = Ops::scalar_mul(&mut tape, &rep_l, 1.5);
                            Ops::add(&mut tape, &prev, &scaled)
                        }
                    });
                }

                if let Some(loss_var) = total_loss {
                    let g = tape.backward(loss_var);
                    let grads = w_store.collect_grads(&g, &p);
                    opt = AdamW::step(&mut w_store.data, &grads, opt, step_lr, 1.0);
                }

                // Update bio trackers & reconsolidate overcome episodes
                if arm.use_pain_focus || arm.use_neuromod {
                    focus.update(pick_pos, nov_correct);
                    let surp = loss_bl.update(nov_loss_val);
                    let _ = pain::on_prediction(&mut homeo, &mut nm, surp, nov_loss_val, 0.7, nov_correct, &pcfg);
                    nm.update(surp.abs().min(2.0), if nov_correct { 0.5 } else { 0.0 });
                    if nov_correct {
                        if let Some(&(_, eid)) = ep_ids.iter().find(|&&(c, _)| c == nov_ctx) {
                            let old_v = ep_store.get(eid).map(|e| e.feeling.valence).unwrap_or(0.0);
                            if old_v < 0.0 {
                                let resp = pain::on_overcoming(&mut homeo, &mut nm, old_v, true, &pcfg);
                                let _ = ep_store.reappraise(
                                    eid,
                                    EpAffect { valence: resp.valence_for_storage, arousal: 0.4, confidence: 0.9 },
                                    0.95,
                                );
                                overcome += 1;
                            }
                        }
                    }
                }
            }

            // bio::consolidation-style bounded relative step + Pareto check against base skills
            if arm.use_pareto {
                let w_norm = snapshot.iter().map(|w| w * w).sum::<f32>().sqrt().max(1e-8);
                let d_norm = w_store.data.iter().zip(&snapshot).map(|(a, b)| (a - b) * (a - b)).sum::<f32>().sqrt();
                let max_delta = 0.25 * w_norm;
                if d_norm > max_delta {
                    let sc = max_delta / d_norm;
                    for (dst, &old) in w_store.data.iter_mut().zip(&snapshot) {
                        *dst = old + (*dst - old) * sc;
                    }
                }
                let (_, base_loss_after) = eval_ctx_set(&ctm, &w_store, &base_ctxs, &targets, 99_000 + seed * 13 + day as u64);
                if base_loss_after > base_loss_before + 0.12 {
                    // Blend back halfway toward snapshot (soft Pareto rollback) if base regressed.
                    for (dst, &old) in w_store.data.iter_mut().zip(&snapshot) {
                        *dst = old + 0.3 * (*dst - old);
                    }
                    rollbacks += 1;
                }
            }
            homeo.on_sleep(0.9);
        }

        // DELETE the episodic store completely before final evaluation!
        drop(ep_store);
        drop(ep_ids);

        let (base_acc, _) = eval_ctx_set(&ctm, &w_store, &base_ctxs, &targets, 777_000 + seed);
        let (day1_acc, _) = eval_ctx_set(&ctm, &w_store, &day1_ctxs, &targets, 778_000 + seed);
        let (all_novel_acc, _) = eval_ctx_set(&ctm, &w_store, &all_novel_ctxs, &targets, 779_000 + seed);
        out.push(Part2ArmResult { seed, arm: arm.name, base_acc, day1_acc, all_novel_acc, rollbacks, overcome });
    }

    (d0_base_acc, out)
}

fn main() {
    let t0 = Instant::now();
    let seeds = [0u64, 1, 2];
    println!("=== EM-3: Human-Like Episodic Memory & Bio-Methods Ablation (3 seeds, pure CPU) ===\n");

    println!("── Part 1: Waking Human-Like Episodic Memory (all 7 AFFECT_AND_EPISODIC §7 properties) ──");
    let mut p1_all = Vec::new();
    for &s in &seeds {
        let m = run_part1(s);
        println!(
            "  [seed {s}] P1 where={:.1}% ctm={:.1}% feel={:.1}% | P2 sep={:.1}% | P3 near/far={:.2}x | P4 retro={:.1}%(acc {:.1}%) unb={:.1}% fifo={:.1}% | P5 reapp={}/untouch={} | P6 swap={:.1}%/{:.1}% | P7 consol_d={:.4}",
            m.p1_where_hit * 100.0, m.p1_ctm_acc * 100.0, m.p1_feel_hit * 100.0,
            m.p2_sep_ok * 100.0, m.p3_near_far_ratio,
            m.p4_retro_surv * 100.0, m.p4_retro_acc * 100.0, m.p4_unboost_surv * 100.0, m.p4_fifo_surv * 100.0,
            m.p5_reappraise_ok, m.p5_others_untouched,
            m.p6_swap_follow * 100.0, m.p6_swap_orig * 100.0, m.p7_consolidate_delta,
        );
        p1_all.push(m);
    }

    let p1m = |f: fn(&Part1Metrics) -> f32| p1_all.iter().map(f).sum::<f32>() / p1_all.len() as f32;
    println!("\nPart 1 Mean (3 seeds):");
    println!("  P1 partial-cue: where_hit={:.1}%, ctm_acc={:.1}%, feel_hit={:.1}%", p1m(|m| m.p1_where_hit) * 100.0, p1m(|m| m.p1_ctm_acc) * 100.0, p1m(|m| m.p1_feel_hit) * 100.0);
    println!("  P2 pattern sep: {:.1}%", p1m(|m| m.p2_sep_ok) * 100.0);
    println!("  P3 contiguity : near/far = {:.2}x", p1m(|m| m.p3_near_far_ratio));
    println!("  P4 retro tag  : retro_surv={:.1}% (ctm_acc={:.1}%) vs unboosted={:.1}% vs fifo={:.1}%", p1m(|m| m.p4_retro_surv) * 100.0, p1m(|m| m.p4_retro_acc) * 100.0, p1m(|m| m.p4_unboost_surv) * 100.0, p1m(|m| m.p4_fifo_surv) * 100.0);
    println!("  P5 reappraise : {}/3 ok, {}/3 others bit-identical", p1_all.iter().filter(|m| m.p5_reappraise_ok).count(), p1_all.iter().filter(|m| m.p5_others_untouched).count());
    println!("  P6 causal swap: follow={:.1}% / orig={:.1}%", p1m(|m| m.p6_swap_follow) * 100.0, p1m(|m| m.p6_swap_orig) * 100.0);
    println!("  P7 rev replay : mean delta={:.4}", p1m(|m| m.p7_consolidate_delta));

    println!("\n── Part 2: 5-Day × Sleep Chronic Anterograde Amnesia Cure (Store DELETED before eval) ──");
    let mut d0_accs = Vec::new();
    let mut p2_all = Vec::new();
    for &s in &seeds {
        let (d0, arms) = run_part2(s);
        d0_accs.push(d0);
        println!("  [seed {s}] Day-0 base_acc={:.1}%", d0 * 100.0);
        p2_all.extend(arms);
    }

    println!("\n| Arm (store deleted, `recalled = None`) | Base Acc (8) | Day-1 Acc (2) | All Novel Acc (10) | Overcome | Rollbacks |");
    println!("|---|---:|---:|---:|---:|---:|");
    for arm in BIO_ARMS {
        let rows: Vec<&Part2ArmResult> = p2_all.iter().filter(|r| r.arm == arm.name).collect();
        let b = rows.iter().map(|r| r.base_acc).sum::<f32>() / rows.len() as f32;
        let d1 = rows.iter().map(|r| r.day1_acc).sum::<f32>() / rows.len() as f32;
        let an = rows.iter().map(|r| r.all_novel_acc).sum::<f32>() / rows.len() as f32;
        let ov = rows.iter().map(|r| r.overcome as f32).sum::<f32>() / rows.len() as f32;
        let rb = rows.iter().map(|r| r.rollbacks as f32).sum::<f32>() / rows.len() as f32;
        println!("| `{}` | {:.1}% | {:.1}% | {:.1}% | {:.1} | {:.1} |", arm.name, b * 100.0, d1 * 100.0, an * 100.0, ov, rb);
    }
    println!("\nDay-0 mean base_acc: {:.1}% | Total runtime: {:.1}s",
        d0_accs.iter().sum::<f32>() / d0_accs.len() as f32 * 100.0,
        t0.elapsed().as_secs_f32());
}
