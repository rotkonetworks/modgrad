//! EM-4: Evolving Bio-Memory Genomes (CEM) & Generational Cultural Teaching
//!
//! Combines Llion Jones's evolutionary/emergent engine with de Valence's strict
//! zero-leak and store-deleted invariants (pure CPU, 3 held-out seeds):
//!
//! ## Part 1: Evolving a Bio-Memory & Sleep Genome over 10 Days × Sleep (Store Deleted)
//! Evolves a 6-gene bio-memory genome with `modgrad_training::cem::Cem` on a tight
//! `EpisodeStore` (capacity 12 across 20 novel painful lessons over 10 days):
//!   `sleep_lr`, `replay_weight`, `pain_focus_alpha`, `neuromod_gain`,
//!   `retro_arousal_boost`, `pareto_slack`.
//! Evaluates the evolved genome **zero-shot on 3 disjoint held-out seeds** after
//! `drop(ep_store)` (`recalled = None`, `Reset::Learned`), compared against:
//! `NO-SLEEP (Twin)`, `HAND-NAIVE`, `HAND-BIO`, and `EVOLVED-BIO`.
//!
//! ## Part 2: Generational Cultural Teaching (Champion CMM -> Rookie CMM)
//! Two **independent** `Ctm<CmmMemory>` networks (separate seeds & weights):
//! - Champion experiences unseen Day-1 secrets and emits a detached pure-latent
//!   `ExperienceSnapshot` (`z, stm, B, sync`; zero raw obs/labels/affect).
//! - Rookie receives ONLY Champion's latent teaching via `[sink; B; E; A]`:
//!   1. Waking transfer (`ROOKIE+TEACHING` vs `ROOKIE-ALONE`)
//!   2. Causal swap gate on the teaching channel (`swap_follow` vs `swap_orig`)
//!   3. Sleep absorption: Rookie self-distills its own recalled-teaching predictions
//!      into permanent weights + base replay (ZERO ground-truth labels in sleep!),
//!      then **`drop(teachings)` deletes every teaching** and evaluates Rookie
//!      with `recalled = None`.
//!
//! Run:
//!   cargo run --release -p modgrad-lm-memory-bench --bin em4_evolve_bio_memory

use std::num::NonZeroU32;
use std::time::Instant;

use modgrad_autograd::{Eager, Ops, Tape, Tensor, Var};
use modgrad_compute::neuron::SimpleRng;
use modgrad_ctm::bio::{
    dream::AdaptivePainFocus,
    homeostasis::Homeostasis,
    neuromod::Neuromodulators,
    pain::{self, LossBaseline, PainConfig},
    sleep_policy::BioSleepPolicy,
};
use modgrad_ctm::cmm::{
    init_log_spaced_decay, pack_snapshots, snapshot_from_state, BlockState, CmmConfig, CmmMemory,
    CmmState, CoreOptions, Ctm, CtmCoreConfig, ParamStore, Reset, Residual,
};
use modgrad_memory::episode::{
    Affect as EpAffect, EncoderId, EpisodeId, EpisodeStore, Facet, Precision, StoreConfig,
};
use modgrad_memory::experience::{Affect, ExperienceSnapshot, ExperienceToken};
use modgrad_training::cem::Cem;
use modgrad_training::optim::{AdamW, Optimizer, OptimizerConfig};
use rayon::prelude::*;

const N_ENTITIES: usize = 8;
const N_ACTS: usize = 4;
const OBS_DIM: usize = 20;
const D_MODEL: usize = 48;
const M_S: usize = 4;
const M_L: usize = 4;
const N_HEADS: usize = 4;
const RECALL_K: usize = 2;

const N_BASE: usize = 8;
const N_DAYS: usize = 10;
const LESSONS_PER_DAY: usize = 2;
const N_NOVEL: usize = N_DAYS * LESSONS_PER_DAY;
const TIGHT_CAP: usize = 12;

fn sigmoid(x: f64) -> f32 {
    (1.0 / (1.0 + (-x.clamp(-12.0, 12.0)).exp())) as f32
}

fn argmax(v: &[f32]) -> usize {
    let mut best = 0;
    for i in 1..v.len() {
        if v[i] > v[best] { best = i; }
    }
    best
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
        "em4",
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
        role: 0, tick: 0, pos: 0,
        vec: z_val.data[row * d..(row + 1) * d].to_vec(),
    });
    for (m, sv) in st.stm().iter().enumerate() {
        let s = tape.val(*sv);
        tokens.push(ExperienceToken {
            role: 1, tick: 0, pos: m as u32,
            vec: s.data[row * d..(row + 1) * d].to_vec(),
        });
    }
    let bv = tape.val(st.memory().b);
    for slot in 0..M_L {
        let r = slot * batch + row;
        tokens.push(ExperienceToken {
            role: 2, tick: 0, pos: slot as u32,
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
        for k in 0..ns { sync[k] = a.data[a_base + k] / (be.data[b_base + k].abs() + 1e-4).sqrt(); }
        for (c, chunk) in sync.chunks(d).enumerate() {
            let mut v = vec![0.0f32; d];
            v[..chunk.len()].copy_from_slice(chunk);
            tokens.push(ExperienceToken { role: 3, tick: 0, pos: c as u32, vec: v });
        }
    }
    ExperienceSnapshot { enc_dim: d, tokens, affect }
}

// ─── Part 1: 10-Day Bio-Memory Genome Evolution (CEM) ────────────────────────────────

#[derive(Clone, Copy, Debug)]
struct BioGenome {
    sleep_lr: f32,
    replay_weight: f32,
    pain_focus_alpha: f32,
    neuromod_gain: f32,
    retro_arousal_boost: f32,
    pareto_slack: f32,
}

impl BioGenome {
    fn from_vec(g: &[f64]) -> Self {
        Self {
            sleep_lr: 1.0e-3 + 1.1e-2 * sigmoid(g[0]),
            replay_weight: 0.1 + 2.9 * sigmoid(g[1]),
            pain_focus_alpha: 0.2 + 0.75 * sigmoid(g[2]),
            neuromod_gain: 1.5 * sigmoid(g[3]),
            retro_arousal_boost: sigmoid(g[4]),
            pareto_slack: 0.02 + 0.33 * sigmoid(g[5]),
        }
    }

    fn hand_naive() -> Self {
        Self {
            sleep_lr: 4.5e-3,
            replay_weight: 0.0,
            pain_focus_alpha: 0.7,
            neuromod_gain: 0.0,
            retro_arousal_boost: 0.0,
            pareto_slack: 10.0,
        }
    }

    fn hand_bio() -> Self {
        Self {
            sleep_lr: 4.5e-3,
            replay_weight: 1.2,
            pain_focus_alpha: 0.7,
            neuromod_gain: 0.6,
            retro_arousal_boost: 0.9,
            pareto_slack: 0.15,
        }
    }
}

fn p1_obs(ctx_id: usize, rng: &mut SimpleRng) -> [f32; OBS_DIM] {
    let mut x = [0.0f32; OBS_DIM];
    x[ctx_id % 8] = 1.0;
    x[8 + (ctx_id / 8).min(3)] = 1.0;
    x[12] = if ctx_id < N_BASE { 0.0 } else { 1.0 };
    for k in 13..OBS_DIM {
        x[k] = (rng.next_f32() - 0.5) * 0.08;
    }
    x
}

fn eval_ctxs(
    ctm: &Ctm<CmmMemory>,
    store: &ParamStore,
    ctxs: &[usize],
    targets: &[usize],
    seed: u64,
) -> (f32, f32) {
    let mut ea = Eager;
    let pe = store.lift(&mut ea);
    let mut rng = SimpleRng::new(seed);
    let (mut ok, mut loss_sum) = (0usize, 0.0f32);
    let trials = 3usize;
    for &c in ctxs {
        for _ in 0..trials {
            let mut st = ctm.init(&mut ea, &pe, 1, &Reset::Learned);
            st.clear_recall();
            let x = Ctm::<CmmMemory>::input(&mut ea, &p1_obs(c, &mut rng), 1, OBS_DIM);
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

fn build_day0(seed: u64) -> (Ctm<CmmMemory>, ParamStore, Vec<usize>) {
    let (ctm, mut store) = build_model(4000 + seed * 31, RECALL_K);
    let mut rng = SimpleRng::new(2026_4000 + seed * 1009);
    let total = N_BASE + N_NOVEL;
    let mut targets = vec![0usize; total];
    for t in &mut targets { *t = rng.below(N_ACTS); }
    let opt_cfg = OptimizerConfig { lr: 5e-3, beta1: 0.9, beta2: 0.95, weight_decay: 0.0, grad_clip: 1.0, ..Default::default() };
    let mut opt = AdamW::init(store.data.len(), &opt_cfg);
    for step in 0..160 {
        let mut tape = Tape::new();
        let p = store.lift_tape(&mut tape);
        let mut st = ctm.init(&mut tape, &p, N_BASE, &Reset::Learned);
        let mut xbuf = Vec::with_capacity(N_BASE * OBS_DIM);
        for c in 0..N_BASE { xbuf.extend_from_slice(&p1_obs(c, &mut rng)); }
        let x = Ctm::<CmmMemory>::input(&mut tape, &xbuf, N_BASE, OBS_DIM);
        let y = ctm.step(&mut tape, &p, &mut st, &x, N_BASE);
        let loss = tape.softmax_cross_entropy(y, targets[0..N_BASE].to_vec());
        let frac = step as f32 / 160.0;
        let lr = opt_cfg.lr * (0.2 + 0.8 * 0.5 * (1.0 + (std::f32::consts::PI * frac).cos()));
        let g = tape.backward(loss);
        let grads = store.collect_grads(&g, &p);
        opt = AdamW::step(&mut store.data, &grads, opt, lr, 1.0);
    }
    (ctm, store, targets)
}

fn eval_genome_10days(
    ctm: &Ctm<CmmMemory>,
    day0: &ParamStore,
    targets: &[usize],
    genome: BioGenome,
    do_sleep: bool,
    sleep_steps: usize,
    seed: u64,
) -> (f32, f32, f32) {
    let mut w_store = day0.clone();
    let base_ctxs: Vec<usize> = (0..N_BASE).collect();
    let day1_ctxs: Vec<usize> = vec![N_BASE, N_BASE + 1];
    let all_novel_ctxs: Vec<usize> = (N_BASE..N_BASE + N_NOVEL).collect();

    if do_sleep {
        let opt_cfg = OptimizerConfig { lr: genome.sleep_lr, beta1: 0.9, beta2: 0.95, weight_decay: 0.0, grad_clip: 1.0, ..Default::default() };
        let mut opt = AdamW::init(w_store.data.len(), &opt_cfg);
        let mut rng = SimpleRng::new(2026_8000 + seed * 137);
        let enc_what = onehot_enc("em4-z");
        let enc_where = onehot_enc("em4-ctx");
        let mut cfg = StoreConfig::new(TIGHT_CAP, enc_what.clone(), D_MODEL, enc_where.clone(), 1);
        cfg.recency_tau = 40.0;
        let mut ep_store = EpisodeStore::new(cfg);
        let mut tracked: Vec<(usize, EpisodeId)> = Vec::new();
        let mut focus = AdaptivePainFocus::new(N_NOVEL, genome.pain_focus_alpha);
        let mut loss_bl = LossBaseline::new(0.85);
        let mut homeo = Homeostasis::default();
        let mut nm = Neuromodulators::default();
        let pcfg = PainConfig::default();

        for day in 0..N_DAYS {
            // Wake: encode 2 novel painful lessons into finite EpisodeStore (cap = 12)
            for k in 0..LESSONS_PER_DAY {
                let ctx_id = N_BASE + day * LESSONS_PER_DAY + k;
                let mut ea = Eager;
                let pe = w_store.lift(&mut ea);
                let mut st = ctm.init(&mut ea, &pe, 1, &Reset::Learned);
                let x = Ctm::<CmmMemory>::input(&mut ea, &p1_obs(ctx_id, &mut rng), 1, OBS_DIM);
                let _ = ctm.step(&mut ea, &pe, &mut st, &x, 1);
                let z = st.z.data[..D_MODEL].to_vec();
                let id = ep_store.store(
                    Facet { enc: enc_what.clone(), v: z },
                    Facet { enc: enc_where.clone(), v: vec![ctx_id as f32 / (N_BASE + N_NOVEL) as f32] },
                    EpAffect { valence: 0.0, arousal: 0.0, confidence: 0.5 },
                ).unwrap();
                // Retroactive emotional tagging strengthens recent painful episodes vs eviction
                if genome.retro_arousal_boost > 0.0 {
                    let _ = ep_store.boost_window(2, genome.retro_arousal_boost, Some(-0.9));
                }
                tracked.push((ctx_id, id));
            }
            // Keep only episodes still alive in the finite EpisodeStore
            let live: Vec<(usize, EpisodeId)> = tracked
                .iter()
                .copied()
                .filter(|&(_, eid)| ep_store.get(eid).is_some())
                .collect();
            if live.is_empty() { continue; }

            let snap = w_store.data.clone();
            let (_, base_loss_before) = eval_ctxs(ctm, &w_store, &base_ctxs, targets, 51_000 + seed * 17 + day as u64);

            for _step in 0..sleep_steps {
                let weights: Vec<f32> = live
                    .iter()
                    .map(|&(c, _)| focus.weight(c - N_BASE))
                    .collect();
                let wsum: f32 = weights.iter().sum();
                let mut u = rng.next_f32() * wsum;
                let mut pick = live.len() - 1;
                for (i, &w) in weights.iter().enumerate() {
                    if u <= w { pick = i; break; }
                    u -= w;
                }
                let (nov_ctx, nov_eid) = live[pick];
                let nov_tgt = targets[nov_ctx];

                let raw_scale = pain::lr_scale(&nm);
                let lr_mult = (1.0 + genome.neuromod_gain * (raw_scale - 1.0)).clamp(0.5, 2.0);
                let step_lr = genome.sleep_lr * lr_mult;

                let mut tape = Tape::new();
                let p = w_store.lift_tape(&mut tape);
                let mut st_n = ctm.init(&mut tape, &p, 1, &Reset::Learned);
                let x_n = Ctm::<CmmMemory>::input(&mut tape, &p1_obs(nov_ctx, &mut rng), 1, OBS_DIM);
                let y_n = ctm.step(&mut tape, &p, &mut st_n, &x_n, 1);
                let d = &tape.val(y_n).data;
                let mx = d.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let nov_loss_val = d.iter().map(|&v| (v - mx).exp()).sum::<f32>().ln() + mx - d[nov_tgt];
                let nov_ok = argmax(d) == nov_tgt;
                let mut loss = tape.softmax_cross_entropy(y_n, vec![nov_tgt]);

                if genome.replay_weight > 0.0 {
                    let mut xbuf = Vec::with_capacity(4 * OBS_DIM);
                    let mut r_tgts = Vec::with_capacity(4);
                    for _ in 0..4 {
                        let bc = rng.below(N_BASE);
                        r_tgts.push(targets[bc]);
                        xbuf.extend_from_slice(&p1_obs(bc, &mut rng));
                    }
                    let mut st_r = ctm.init(&mut tape, &p, 4, &Reset::Learned);
                    let x_r = Ctm::<CmmMemory>::input(&mut tape, &xbuf, 4, OBS_DIM);
                    let y_r = ctm.step(&mut tape, &p, &mut st_r, &x_r, 4);
                    let rep_l = tape.softmax_cross_entropy(y_r, r_tgts);
                    let scaled = Ops::scalar_mul(&mut tape, &rep_l, genome.replay_weight);
                    loss = Ops::add(&mut tape, &loss, &scaled);
                }

                let g = tape.backward(loss);
                let grads = w_store.collect_grads(&g, &p);
                opt = AdamW::step(&mut w_store.data, &grads, opt, step_lr, 1.0);

                focus.update(nov_ctx - N_BASE, nov_ok);
                let surp = loss_bl.update(nov_loss_val);
                let _ = pain::on_prediction(&mut homeo, &mut nm, surp, nov_loss_val, 0.7, nov_ok, &pcfg);
                if nov_ok {
                    if let Some(ep) = ep_store.get(nov_eid) {
                        if ep.feeling.valence < 0.0 {
                            let resp = pain::on_overcoming(&mut homeo, &mut nm, ep.feeling.valence, true, &pcfg);
                            let _ = ep_store.reappraise(
                                nov_eid,
                                EpAffect { valence: resp.valence_for_storage, arousal: 0.4, confidence: 0.9 },
                                0.95,
                            );
                        }
                    }
                }
            }

            if genome.pareto_slack < 1.0 {
                let (_, base_loss_after) = eval_ctxs(ctm, &w_store, &base_ctxs, targets, 51_000 + seed * 17 + day as u64);
                if base_loss_after > base_loss_before + genome.pareto_slack {
                    for (dst, &old) in w_store.data.iter_mut().zip(&snap) {
                        *dst = old + 0.35 * (*dst - old);
                    }
                }
            }
            homeo.on_sleep(0.9);
        }
        // DELETE the episodic store completely!
        drop(ep_store);
        drop(tracked);
    }

    let (base_acc, _) = eval_ctxs(ctm, &w_store, &base_ctxs, targets, 61_000 + seed);
    let (day1_acc, _) = eval_ctxs(ctm, &w_store, &day1_ctxs, targets, 62_000 + seed);
    let (all_novel_acc, _) = eval_ctxs(ctm, &w_store, &all_novel_ctxs, targets, 63_000 + seed);
    (base_acc, day1_acc, all_novel_acc)
}

// ─── Part 2: Generational Cultural Teaching (Champion CMM -> Rookie CMM) ─────────────

fn p2_day1_obs(entity: usize, secret: usize, tick: usize, rng: &mut SimpleRng) -> [f32; OBS_DIM] {
    let mut x = [0.0f32; OBS_DIM];
    x[entity] = 1.0;
    if tick == 1 || tick == 2 { x[N_ENTITIES + secret] = 1.0; }
    x[12] = 1.0; // cultural lesson flag
    for k in 13..OBS_DIM { x[k] = (rng.next_f32() - 0.5) * 0.16; }
    x
}

fn p2_day2_obs(entity: usize, rng: &mut SimpleRng) -> [f32; OBS_DIM] {
    let mut x = [0.0f32; OBS_DIM];
    x[entity] = 1.0;
    x[12] = 1.0; // cultural lesson flag, ZERO secret cue
    for k in 13..OBS_DIM { x[k] = (rng.next_f32() - 0.5) * 0.16; }
    x
}

fn p2_base_obs(entity: usize, rng: &mut SimpleRng) -> [f32; OBS_DIM] {
    let mut x = [0.0f32; OBS_DIM];
    x[entity] = 1.0;
    x[12] = 0.0; // Rookie base skill flag
    for k in 13..OBS_DIM { x[k] = (rng.next_f32() - 0.5) * 0.16; }
    x
}

struct Part2Metrics {
    rookie_alone: f32,
    rookie_taught: f32,
    swap_follow: f32,
    swap_orig: f32,
    absorbed_base: f32,
    absorbed_lessons: f32,
}

fn eval_policy_10days(
    ctm: &Ctm<CmmMemory>,
    day0: &ParamStore,
    targets: &[usize],
    seed: u64,
) -> (f32, f32, f32) {
    let mut w_store = day0.clone();
    let base_ctxs: Vec<usize> = (0..N_BASE).collect();
    let day1_ctxs: Vec<usize> = vec![N_BASE, N_BASE + 1];
    let all_novel_ctxs: Vec<usize> = (N_BASE..N_BASE + N_NOVEL).collect();
    let mut policy = BioSleepPolicy::new(N_NOVEL);

    let init_lr = policy.step_lr(0, 35);
    let opt_cfg = OptimizerConfig { lr: init_lr, beta1: 0.9, beta2: 0.95, weight_decay: 0.0, grad_clip: 1.0, ..Default::default() };
    let mut opt = AdamW::init(w_store.data.len(), &opt_cfg);
    let mut rng = SimpleRng::new(2026_8000 + seed * 137);
    let enc_what = onehot_enc("em4-z");
    let enc_where = onehot_enc("em4-ctx");
    let mut cfg = StoreConfig::new(TIGHT_CAP, enc_what.clone(), D_MODEL, enc_where.clone(), 1);
    cfg.recency_tau = 40.0;
    let mut ep_store = EpisodeStore::new(cfg);
    let mut tracked: Vec<(usize, EpisodeId)> = Vec::new();

    for day in 0..N_DAYS {
        for k in 0..LESSONS_PER_DAY {
            let ctx_id = N_BASE + day * LESSONS_PER_DAY + k;
            let mut ea = Eager;
            let pe = w_store.lift(&mut ea);
            let mut st = ctm.init(&mut ea, &pe, 1, &Reset::Learned);
            let x = Ctm::<CmmMemory>::input(&mut ea, &p1_obs(ctx_id, &mut rng), 1, OBS_DIM);
            let _ = ctm.step(&mut ea, &pe, &mut st, &x, 1);
            let z = st.z.data[..D_MODEL].to_vec();
            let id = ep_store.store(
                Facet { enc: enc_what.clone(), v: z },
                Facet { enc: enc_where.clone(), v: vec![ctx_id as f32 / (N_BASE + N_NOVEL) as f32] },
                EpAffect { valence: 0.0, arousal: 0.0, confidence: 0.5 },
            ).unwrap();
            policy.on_wake_encode(&mut ep_store);
            tracked.push((ctx_id, id));
        }
        let live: Vec<(usize, EpisodeId)> = tracked
            .iter()
            .copied()
            .filter(|&(_, eid)| ep_store.get(eid).is_some())
            .collect();
        if live.is_empty() { continue; }
        let live_slots: Vec<usize> = live.iter().map(|&(c, _)| c - N_BASE).collect();

        let snap = w_store.data.clone();
        let (_, base_loss_before) = eval_ctxs(ctm, &w_store, &base_ctxs, targets, 51_000 + seed * 17 + day as u64);
        let n_steps = policy.sleep_steps_for_day(day, live.len());
        let rep_w = policy.replay_weight(day, N_DAYS, live.len());

        for step in 0..n_steps {
            let pick = policy.select_rehearsal(&live_slots, rng.next_f32());
            let (nov_ctx, nov_eid) = live[pick];
            let nov_tgt = targets[nov_ctx];
            let step_lr = policy.step_lr(step, n_steps);

            let mut tape = Tape::new();
            let p = w_store.lift_tape(&mut tape);
            let mut st_n = ctm.init(&mut tape, &p, 1, &Reset::Learned);
            let x_n = Ctm::<CmmMemory>::input(&mut tape, &p1_obs(nov_ctx, &mut rng), 1, OBS_DIM);
            let y_n = ctm.step(&mut tape, &p, &mut st_n, &x_n, 1);
            let d = &tape.val(y_n).data;
            let mx = d.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let nov_loss_val = d.iter().map(|&v| (v - mx).exp()).sum::<f32>().ln() + mx - d[nov_tgt];
            let nov_ok = argmax(d) == nov_tgt;
            let mut loss = tape.softmax_cross_entropy(y_n, vec![nov_tgt]);

            if rep_w > 0.0 {
                let mut xbuf = Vec::with_capacity(4 * OBS_DIM);
                let mut r_tgts = Vec::with_capacity(4);
                for _ in 0..4 {
                    let bc = rng.below(N_BASE);
                    r_tgts.push(targets[bc]);
                    xbuf.extend_from_slice(&p1_obs(bc, &mut rng));
                }
                let mut st_r = ctm.init(&mut tape, &p, 4, &Reset::Learned);
                let x_r = Ctm::<CmmMemory>::input(&mut tape, &xbuf, 4, OBS_DIM);
                let y_r = ctm.step(&mut tape, &p, &mut st_r, &x_r, 4);
                let rep_l = tape.softmax_cross_entropy(y_r, r_tgts);
                let scaled = Ops::scalar_mul(&mut tape, &rep_l, rep_w);
                loss = Ops::add(&mut tape, &loss, &scaled);
            }

            let g = tape.backward(loss);
            let grads = w_store.collect_grads(&g, &p);
            opt = AdamW::step(&mut w_store.data, &grads, opt, step_lr, 1.0);
            policy.on_outcome(nov_ctx - N_BASE, nov_loss_val, nov_ok, &mut ep_store, nov_eid);
        }

        let (_, base_loss_after) = eval_ctxs(ctm, &w_store, &base_ctxs, targets, 51_000 + seed * 17 + day as u64);
        let _ = policy.pareto_capture(&mut w_store.data, &snap, base_loss_before, base_loss_after);
    }

    drop(ep_store);
    drop(tracked);
    let (base_acc, _) = eval_ctxs(ctm, &w_store, &base_ctxs, targets, 61_000 + seed);
    let (day1_acc, _) = eval_ctxs(ctm, &w_store, &day1_ctxs, targets, 62_000 + seed);
    let (all_novel_acc, _) = eval_ctxs(ctm, &w_store, &all_novel_ctxs, targets, 63_000 + seed);
    (base_acc, day1_acc, all_novel_acc)
}

fn run_part2(seed: u64, policy: Option<&BioSleepPolicy>) -> Part2Metrics {
    // TWO INDEPENDENT Ctm<CmmMemory> NETWORKS (Champion vs Rookie)
    let (champ, mut champ_p) = build_model(7100 + seed * 19, RECALL_K);
    let (rookie, mut rookie_p) = build_model(7500 + seed * 29, RECALL_K);
    let mut rng = SimpleRng::new(2026_7000 + seed * 997);

    let mut base_targets = [0usize; N_ENTITIES];
    for t in &mut base_targets { *t = rng.below(N_ACTS); }

    let opt_cfg = OptimizerConfig { lr: 5e-3, beta1: 0.9, beta2: 0.95, weight_decay: 0.0, grad_clip: 1.0, ..Default::default() };
    let mut c_opt = AdamW::init(champ_p.data.len(), &opt_cfg);
    let mut r_opt = AdamW::init(rookie_p.data.len(), &opt_cfg);
    let aff = Affect { valence: 0.9, arousal: 0.9, surprise: 0.8 };

    // Jointly evolve a pure-latent teaching channel between Champion and Rookie
    // (ZERO gradients cross the detached ExperienceSnapshot!)
    const STEPS: usize = 280;
    const BS: usize = 16;
    for step in 0..STEPS {
        let mut ents = [0usize; BS];
        let mut acts = [0usize; BS];
        for b in 0..BS {
            ents[b] = rng.below(N_ENTITIES);
            acts[b] = rng.below(N_ACTS);
        }

        // Champion encodes Day-1 secrets (cue only on ticks 1..2)
        let mut ctape = Tape::new();
        let cp = champ_p.lift_tape(&mut ctape);
        let mut cst = champ.init(&mut ctape, &cp, BS, &Reset::Learned);
        let mut c_loss: Option<Var> = None;
        for t in 0..6 {
            let mut xbuf = Vec::with_capacity(BS * OBS_DIM);
            for b in 0..BS { xbuf.extend_from_slice(&p2_day1_obs(ents[b], acts[b], t, &mut rng)); }
            let x = Ctm::<CmmMemory>::input(&mut ctape, &xbuf, BS, OBS_DIM);
            let y = champ.step(&mut ctape, &cp, &mut cst, &x, BS);
            if t >= 3 {
                let l = ctape.softmax_cross_entropy(y, acts.to_vec());
                c_loss = Some(match c_loss { None => l, Some(prev) => Ops::add(&mut ctape, &prev, &l) });
            }
        }
        // Detached pure-latent teachings emitted by Champion
        let teachings: Vec<ExperienceSnapshot> = (0..BS)
            .map(|b| snapshot_from_tape(&ctape, &cst, b, BS, aff))
            .collect();
        let frac = step as f32 / STEPS as f32;
        let lr = opt_cfg.lr * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * frac).cos()));
        let cg = ctape.backward(c_loss.unwrap());
        let cgrads = champ_p.collect_grads(&cg, &cp);
        c_opt = AdamW::step(&mut champ_p.data, &cgrads, c_opt, lr, 1.0);

        // Independent Rookie reads ONLY Champion's latent teachings + zero-cue Day-2 obs
        let mut rtape = Tape::new();
        let rp = rookie_p.lift_tape(&mut rtape);
        let refs: Vec<Option<&ExperienceSnapshot>> = teachings.iter().map(Some).collect();
        let recall = pack_snapshots(&mut rtape, &refs, D_MODEL, RECALL_K);
        let mut rst = rookie.init(&mut rtape, &rp, BS, &Reset::Learned);
        rst.set_recall(recall);
        let mut r_loss: Option<Var> = None;
        for t in 0..4 {
            let mut xbuf = Vec::with_capacity(BS * OBS_DIM);
            for b in 0..BS { xbuf.extend_from_slice(&p2_day2_obs(ents[b], &mut rng)); }
            let x = Ctm::<CmmMemory>::input(&mut rtape, &xbuf, BS, OBS_DIM);
            let y = rookie.step(&mut rtape, &rp, &mut rst, &x, BS);
            if t >= 1 {
                let l = rtape.softmax_cross_entropy(y, acts.to_vec());
                r_loss = Some(match r_loss { None => l, Some(prev) => Ops::add(&mut rtape, &prev, &l) });
            }
        }
        // Also maintain Rookie's own base skills (flag = 0.0, no teaching)
        let mut bst = rookie.init(&mut rtape, &rp, N_ENTITIES, &Reset::Learned);
        let mut bbuf = Vec::with_capacity(N_ENTITIES * OBS_DIM);
        for e in 0..N_ENTITIES { bbuf.extend_from_slice(&p2_base_obs(e, &mut rng)); }
        let bx = Ctm::<CmmMemory>::input(&mut rtape, &bbuf, N_ENTITIES, OBS_DIM);
        let by = rookie.step(&mut rtape, &rp, &mut bst, &bx, N_ENTITIES);
        let bl = rtape.softmax_cross_entropy(by, base_targets.to_vec());
        let rl_avg = Ops::scalar_mul(&mut rtape, &r_loss.unwrap(), 1.0 / 3.0);
        let tot = Ops::add(&mut rtape, &rl_avg, &bl);
        let rg = rtape.backward(tot);
        let rgrads = rookie_p.collect_grads(&rg, &rp);
        r_opt = AdamW::step(&mut rookie_p.data, &rgrads, r_opt, lr, 1.0);
    }

    // Held-out waking cultural transfer & causal swap gate (160 queries/seed)
    let mut ea = Eager;
    let cpe = champ_p.lift(&mut ea);
    let rpe = rookie_p.lift(&mut ea);
    let mut vrng = SimpleRng::new(0xE4_2000_0000 + seed * 7919);

    let eval_rookie = |ea: &mut Eager, rp: &[Tensor], e: usize, teaching: Option<&ExperienceSnapshot>, r: &mut SimpleRng| -> usize {
        let mut st = rookie.init(ea, rp, 1, &Reset::Learned);
        st.set_recall(pack_snapshots(ea, &[teaching], D_MODEL, RECALL_K));
        let mut last = Tensor::zeros(1, N_ACTS);
        for _ in 0..4 {
            let x = Ctm::<CmmMemory>::input(ea, &p2_day2_obs(e, r), 1, OBS_DIM);
            last = rookie.step(ea, rp, &mut st, &x, 1);
        }
        argmax(&last.data)
    };

    let (mut alone_ok, mut taught_ok, mut swap_follow, mut swap_orig, mut tot) = (0usize, 0usize, 0usize, 0usize, 0usize);
    let mut last_secrets = [0usize; N_ENTITIES];
    let mut last_teachings: Vec<ExperienceSnapshot> = Vec::new();
    for _stream in 0..20 {
        let mut secrets = [0usize; N_ENTITIES];
        for s in &mut secrets { *s = vrng.below(N_ACTS); }
        if secrets.iter().all(|&s| s == secrets[0]) { secrets[1] = (secrets[0] + 1) % N_ACTS; }
        let mut teachings = Vec::with_capacity(N_ENTITIES);
        for e in 0..N_ENTITIES {
            let mut cst = champ.init(&mut ea, &cpe, 1, &Reset::Learned);
            for t in 0..6 {
                let x = Ctm::<CmmMemory>::input(&mut ea, &p2_day1_obs(e, secrets[e], t, &mut vrng), 1, OBS_DIM);
                let _ = champ.step(&mut ea, &cpe, &mut cst, &x, 1);
            }
            teachings.push(snapshot_from_state(&cst, 0, aff));
        }
        for e in 0..N_ENTITIES {
            tot += 1;
            if eval_rookie(&mut ea, &rpe, e, None, &mut vrng) == secrets[e] { alone_ok += 1; }
            if eval_rookie(&mut ea, &rpe, e, Some(&teachings[e]), &mut vrng) == secrets[e] { taught_ok += 1; }
            let sw = (1..N_ENTITIES).map(|o| (e + o) % N_ENTITIES).find(|&c| secrets[c] != secrets[e]).unwrap();
            let sp = eval_rookie(&mut ea, &rpe, e, Some(&teachings[sw]), &mut vrng);
            if sp == secrets[sw] { swap_follow += 1; }
            if sp == secrets[e] { swap_orig += 1; }
        }
        last_secrets = secrets;
        last_teachings = teachings;
    }

    // Sleep absorption: Rookie self-distills its own recalled-teaching predictions (ZERO ground-truth labels!)
    let distilled_labels: Vec<usize> = (0..N_ENTITIES)
        .map(|e| eval_rookie(&mut ea, &rpe, e, Some(&last_teachings[e]), &mut vrng))
        .collect();
    // DELETE all Champion teachings before permanent eval!
    drop(last_teachings);

    let c_ticks = policy.map_or(1, |p| p.cultural_sleep_ticks());
    let c_steps = policy.map_or(70, |p| p.cultural_sleep_steps());
    let c_lr = policy.map_or(4e-3, |p| p.cultural_sleep_lr());
    let c_rep_w = policy.map_or(1.0, |p| p.cultural_replay_weight());
    let s_cfg = OptimizerConfig { lr: c_lr, beta1: 0.9, beta2: 0.95, weight_decay: 0.0, grad_clip: 1.0, ..Default::default() };
    let mut s_opt = AdamW::init(rookie_p.data.len(), &s_cfg);
    for _step in 0..c_steps {
        let mut rtape = Tape::new();
        let rp = rookie_p.lift_tape(&mut rtape);
        let mut lst = rookie.init(&mut rtape, &rp, N_ENTITIES, &Reset::Learned);
        let mut ly = rtape.leaf(Tensor::zeros(N_ENTITIES, N_ACTS));
        for _t in 0..c_ticks {
            let mut lbuf = Vec::with_capacity(N_ENTITIES * OBS_DIM);
            for e in 0..N_ENTITIES { lbuf.extend_from_slice(&p2_day2_obs(e, &mut vrng)); }
            let lx = Ctm::<CmmMemory>::input(&mut rtape, &lbuf, N_ENTITIES, OBS_DIM);
            ly = rookie.step(&mut rtape, &rp, &mut lst, &lx, N_ENTITIES);
        }
        let ll = rtape.softmax_cross_entropy(ly, distilled_labels.clone());

        let mut bst = rookie.init(&mut rtape, &rp, N_ENTITIES, &Reset::Learned);
        let mut bbuf = Vec::with_capacity(N_ENTITIES * OBS_DIM);
        for e in 0..N_ENTITIES { bbuf.extend_from_slice(&p2_base_obs(e, &mut vrng)); }
        let bx = Ctm::<CmmMemory>::input(&mut rtape, &bbuf, N_ENTITIES, OBS_DIM);
        let by = rookie.step(&mut rtape, &rp, &mut bst, &bx, N_ENTITIES);
        let bl = rtape.softmax_cross_entropy(by, base_targets.to_vec());
        let bl_s = Ops::scalar_mul(&mut rtape, &bl, c_rep_w);
        let loss = Ops::add(&mut rtape, &ll, &bl_s);
        let g = rtape.backward(loss);
        let grads = rookie_p.collect_grads(&g, &rp);
        s_opt = AdamW::step(&mut rookie_p.data, &grads, s_opt, c_lr, 1.0);
    }

    let rpe_after = rookie_p.lift(&mut ea);
    let mut abs_base = 0usize;
    let mut abs_les = 0usize;
    for e in 0..N_ENTITIES {
        if eval_rookie(&mut ea, &rpe_after, e, None, &mut vrng) == last_secrets[e] { abs_les += 1; }
        let mut st = rookie.init(&mut ea, &rpe_after, 1, &Reset::Learned);
        let x = Ctm::<CmmMemory>::input(&mut ea, &p2_base_obs(e, &mut vrng), 1, OBS_DIM);
        let y = rookie.step(&mut ea, &rpe_after, &mut st, &x, 1);
        if argmax(&y.data) == base_targets[e] { abs_base += 1; }
    }

    Part2Metrics {
        rookie_alone: alone_ok as f32 / tot.max(1) as f32,
        rookie_taught: taught_ok as f32 / tot.max(1) as f32,
        swap_follow: swap_follow as f32 / tot.max(1) as f32,
        swap_orig: swap_orig as f32 / tot.max(1) as f32,
        absorbed_base: abs_base as f32 / N_ENTITIES as f32,
        absorbed_lessons: abs_les as f32 / N_ENTITIES as f32,
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut eval_policy = false;
    let mut seeds: Vec<u64> = vec![0, 1, 2];
    let mut ai = 1;
    while ai < args.len() {
        match args[ai].as_str() {
            "--eval-policy" => { eval_policy = true; }
            "--seeds" => {
                ai += 1;
                if let Some(s) = args.get(ai) {
                    let parsed: Vec<u64> = s.split(',').filter_map(|x| x.trim().parse().ok()).collect();
                    if !parsed.is_empty() { seeds = parsed; }
                }
            }
            _ => {}
        }
        ai += 1;
    }

    if eval_policy {
        let pol = BioSleepPolicy::new(N_NOVEL);
        let p1_res: Vec<(f32, f32, f32)> = seeds
            .par_iter()
            .map(|&s| {
                let (c, d0, tgts) = build_day0(s);
                eval_policy_10days(&c, &d0, &tgts, s)
            })
            .collect();
        let p2_res: Vec<Part2Metrics> = seeds
            .par_iter()
            .map(|&s| run_part2(s, Some(&pol)))
            .collect();
        let n = seeds.len().max(1) as f32;
        let base_ret = p1_res.iter().map(|r| r.0).sum::<f32>() / n;
        let day1_ret = p1_res.iter().map(|r| r.1).sum::<f32>() / n;
        let all_nov = p1_res.iter().map(|r| r.2).sum::<f32>() / n;
        let c_wake = p2_res.iter().map(|r| r.rookie_taught).sum::<f32>() / n;
        let c_swap = p2_res.iter().map(|r| r.swap_follow).sum::<f32>() / n;
        let c_abs = p2_res.iter().map(|r| r.absorbed_lessons).sum::<f32>() / n;
        let c_abs_base = p2_res.iter().map(|r| r.absorbed_base).sum::<f32>() / n;
        let score = 0.25 * (base_ret + day1_ret + all_nov + c_abs);
        println!(
            "EVAL_JSON:{{\"base_retention\":{base_ret:.6},\"day1_retention\":{day1_ret:.6},\"all_novel_10d\":{all_nov:.6},\"cultural_waking\":{c_wake:.6},\"cultural_swap\":{c_swap:.6},\"cultural_absorb\":{c_abs:.6},\"cultural_absorb_base\":{c_abs_base:.6},\"score\":{score:.6}}}"
        );
        return;
    }

    let t0 = Instant::now();
    println!("=== EM-4: Evolved Bio-Memory Genome (CEM) & Generational Cultural Teaching ===\n");

    // ── Part 1: Evolve 6-gene Bio-Memory Genome on seed 100 ──
    let (e_ctm, e_day0, e_targets) = build_day0(100);
    let cem = Cem { population: 12, elite: 4, generations: 5, init_mean: 0.0, init_sd: 1.0, sd_floor: 0.15 };
    let mut cem_rng = SimpleRng::new(2026_9999);
    println!("── Part 1: CEM Evolution (10 days × sleep, tight EpisodeStore cap={TIGHT_CAP}, seed=100) ──");
    let best_vec = cem.maximise(
        6,
        None,
        &mut || cem_rng.next_f32(),
        |pop| {
            pop.par_iter()
                .enumerate()
                .map(|(i, g)| {
                    let genome = BioGenome::from_vec(g);
                    let (b, d1, an) = eval_genome_10days(&e_ctm, &e_day0, &e_targets, genome, true, 25, 100 + i as u64);
                    (0.4 * b + 0.3 * d1 + 0.3 * an) as f64
                })
                .collect()
        },
        |g| {
            println!("  [GEN {}/5] best={:.3} mean={:.3}", g.generation, g.best, g.mean_reward);
        },
    );
    let evolved = BioGenome::from_vec(&best_vec);
    println!(
        "  Evolved genome: sleep_lr={:.5} replay_w={:.2} pain_alpha={:.2} neuromod_gain={:.2} retro_boost={:.2} pareto_slack={:.2}\n",
        evolved.sleep_lr, evolved.replay_weight, evolved.pain_focus_alpha,
        evolved.neuromod_gain, evolved.retro_arousal_boost, evolved.pareto_slack
    );

    let eval_seeds = [0u64, 1, 2];
    let day0s: Vec<_> = eval_seeds.iter().map(|&s| (s, build_day0(s))).collect();
    let arms = [
        ("NO-SLEEP (Twin)", false, BioGenome::hand_naive()),
        ("HAND-NAIVE",      true,  BioGenome::hand_naive()),
        ("HAND-BIO",        true,  BioGenome::hand_bio()),
        ("EVOLVED-BIO",     true,  evolved),
    ];
    println!("| Arm (10 days, store DELETED, `recalled = None`) | Base Acc (8) | Day-1 Acc (2) | All Novel (20) |");
    println!("|---|---:|---:|---:|");
    for (name, do_sleep, g) in arms {
        let res: Vec<_> = day0s.par_iter()
            .map(|(s, (c, d0, tgts))| eval_genome_10days(c, d0, tgts, g, do_sleep, 35, *s))
            .collect();
        let b = res.iter().map(|r| r.0).sum::<f32>() / res.len() as f32;
        let d1 = res.iter().map(|r| r.1).sum::<f32>() / res.len() as f32;
        let an = res.iter().map(|r| r.2).sum::<f32>() / res.len() as f32;
        println!("| `{name}` | {:.1}% | {:.1}% | {:.1}% |", b * 100.0, d1 * 100.0, an * 100.0);
    }

    // ── Part 2: Generational Cultural Teaching (Champion -> Rookie) ──
    println!("\n── Part 2: Generational Cultural Teaching (Independent Champion -> Rookie, 3 seeds) ──");
    let p2_res: Vec<Part2Metrics> = eval_seeds.par_iter().map(|&s| run_part2(s, None)).collect();
    for (s, m) in eval_seeds.iter().zip(&p2_res) {
        println!(
            "  [seed {s}] ALONE={:.1}% | TAUGHT={:.1}% | SWAP follow/orig={:.1}%/{:.1}% | ABSORBED(teaching deleted) base={:.1}% lessons={:.1}%",
            m.rookie_alone * 100.0, m.rookie_taught * 100.0,
            m.swap_follow * 100.0, m.swap_orig * 100.0,
            m.absorbed_base * 100.0, m.absorbed_lessons * 100.0
        );
    }
    let pm = |f: fn(&Part2Metrics) -> f32| p2_res.iter().map(f).sum::<f32>() / p2_res.len() as f32;
    println!(
        "\nPart 2 Mean: ALONE={:.1}% | TAUGHT={:.1}% | SWAP={:.1}%/{:.1}% | ABSORBED base={:.1}% lessons={:.1}%",
        pm(|m| m.rookie_alone) * 100.0,
        pm(|m| m.rookie_taught) * 100.0,
        pm(|m| m.swap_follow) * 100.0,
        pm(|m| m.swap_orig) * 100.0,
        pm(|m| m.absorbed_base) * 100.0,
        pm(|m| m.absorbed_lessons) * 100.0,
    );
    println!("Total runtime: {:.1}s", t0.elapsed().as_secs_f32());
}
