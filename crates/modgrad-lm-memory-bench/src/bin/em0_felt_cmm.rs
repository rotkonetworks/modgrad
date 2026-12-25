//! `em0_felt_cmm`: End-to-end prototype & pre-registered `EM-0` experiment
//! (`docs/design/em0-felt-episodic.md`).
//!
//! Architecture:
//!   Continuous trajectory (16 steps x 16-d)
//!        │
//!        ▼  Ctm<CmmMemory> (d=64, m_s=4, m_l=6, syn_depth=4) + optional reverse-replay consolidation
//!   Pure internal latent state (`extract_latent_tokens(0)` — ZERO raw obs, ZERO labels)
//!        │
//!        ▼  FeltEpisodicMemory (budget m=1.5 = 12 entries across 8 entities x 3 eps = 24 eps)
//!   Retrieved ExperienceSnapshot (affect tag kept strictly separate for retention)
//!        │
//!        ▼  modgrad-mouth GatedXAttn bridge (4 blocks at [24, 26, 28, 30], alpha init 0)
//!   Frozen SmolLM2-360M-Instruct (byte-for-byte identical prompt for every episode)
//!
//! Build & run (RX 7600M XT ROCm):
//!   cargo run --release -p modgrad-lm-memory-bench --features rocm --bin em0_felt_cmm -- --smoke

use std::collections::HashSet;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::num::NonZeroU32;
use std::path::PathBuf;
use std::time::Instant;

use modgrad_autograd::{Eager, Ops, Tape, Tensor};
use modgrad_compute::neuron::SimpleRng;
use modgrad_ctm::cmm::consolidation::{consolidate_reverse, SalienceBuffer};
use modgrad_ctm::cmm::lejepa::{sigreg_sampled, EppsPulleyGrid};
use modgrad_ctm::cmm::{
    settle_penalty, BlockState, CmmConfig, CmmMemory, CmmState, CoreOptions, Ctm, CtmCoreConfig,
    Init, ParamStore, Reset, Residual, P,
};
use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_memory::chains::{Oldest, Tag};
use modgrad_memory::experience::{
    Affect, ExperienceSnapshot, ExperienceToken, FeltEpisodicMemory, KeepHeadsAndLatestFelt,
    TAG_NEGATIVE, TAG_POSITIVE,
};
use modgrad_mouth::{Bridge, ExpertMemory, GatedXAttnConfig, MemToken};
use modgrad_training::optim::{AdamW, Optimizer, OptimizerConfig};
use modgrad_transformer::model::GptModel;
use modgrad_transformer::seq::{cross_entropy_rows, LayerCache, Segment};

const OBS_DIM: usize = 16;
const SEQ_LEN: usize = 16;
const D_MODEL: usize = 64;
const M_S: usize = 4;
const M_L: usize = 6;
const N_HEADS: usize = 4;
const N_SYNC: usize = 64;
const BRIDGE_LAYERS: [usize; 4] = [24, 26, 28, 30];
const N_ROLES: usize = 4;
const MAX_TICKS: usize = 1;
const PROMPT: &str = "<|im_start|>system\nYou read an agent's internal episodic memory. Briefly describe what happened and how it felt.\n<|im_end|>\n<|im_start|>user\nRecall that episode and how it felt.\n<|im_end|>\n<|im_start|>assistant\n";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Archetype {
    Triumph = 0,
    Relief = 1,
    Frustration = 2,
    Shock = 3,
    Routine = 4,
}

const ALL_ARCH: [Archetype; 5] = [
    Archetype::Triumph,
    Archetype::Relief,
    Archetype::Frustration,
    Archetype::Shock,
    Archetype::Routine,
];

impl Archetype {
    fn name(self) -> &'static str {
        match self {
            Archetype::Triumph => "Triumph",
            Archetype::Relief => "Relief",
            Archetype::Frustration => "Frustration",
            Archetype::Shock => "Shock",
            Archetype::Routine => "Routine",
        }
    }

    fn affect_target(self) -> (f32, f32) {
        match self {
            Archetype::Triumph => (0.9, 0.9),
            Archetype::Relief => (0.6, 0.8),
            Archetype::Frustration => (-0.8, 0.8),
            Archetype::Shock => (-0.9, 1.0),
            Archetype::Routine => (0.0, 0.1),
        }
    }

    fn train_phrases(self) -> &'static [&'static str] {
        match self {
            Archetype::Triumph => &[
                "Things climbed steadily from start to finish and ended in a clear win, feeling triumphant.",
                "Every step built positive momentum right into a strong finish, leaving a proud feeling.",
                "The trajectory rose cleanly with no setback and closed high, feeling energized and victorious.",
                "Progress kept stacking upward until the payoff landed, bringing a bright sense of success.",
                "From early on it trended upward and capped off with a solid triumph, feeling confident.",
                "Each phase improved on the last and finished right at the top, sparking real joy.",
                "A smooth rise led directly to a rewarding outcome at the close, feeling accomplished.",
                "Momentum grew without interruption straight into a great result, leaving a buoyant mood.",
            ],
            Archetype::Relief => &[
                "It dipped sharply in the middle before turning around for a good outcome, bringing relief.",
                "After a tense drop midway through, everything recovered safely and ended positively.",
                "A rough patch threatened the run, yet a late rescue saved it and left a relieved exhale.",
                "Things sagged badly for a moment before bouncing back to a favorable end, feeling reassuring.",
                "Midway trouble pulled everything down until a strong comeback closed it well, feeling relieved.",
                "It looked shaky during the middle stretch, then pulled upright for a happy finish.",
                "A steep setback gave way to steady recovery and a positive ending, easing all tension.",
                "After falling behind halfway through, a timely rebound turned things around and felt reassuring.",
            ],
            Archetype::Frustration => &[
                "Conditions slid downward step after step and ended badly, feeling frustrating.",
                "Slow grinding losses kept piling up with no rescue, leaving a worn, frustrated mood.",
                "Momentum drained away throughout the episode and closed low, feeling discouraging.",
                "Each moment got slightly worse until the bleak ending hit, bringing heavy frustration.",
                "Things eroded steadily from the beginning to a disappointing close, feeling exasperated.",
                "A long downward drift left nothing recovered at the end, sparking quiet anger.",
                "It slipped lower and lower with zero rebound and finished poorly, feeling drained.",
                "Persistent decline wore the run down to a harsh close, leaving sour frustration.",
            ],
            Archetype::Shock => &[
                "Everything stayed calm and flat until a sudden violent hit landed at the end, feeling shocked.",
                "A quiet baseline broke abruptly into a sharp late blow, leaving a stunned reaction.",
                "Nothing warned of trouble until a sudden negative jolt struck late, causing alarm and shock.",
                "Smooth stillness snapped into an unexpected harsh ending, feeling blindsided.",
                "Calm steady levels held right up until an abrupt late crash hit, feeling jolted.",
                "For most of the stretch it seemed harmless, then a sudden blow arrived out of nowhere.",
                "A peaceful run cracked open with a steep last-minute drop, leaving pure disbelief.",
                "Steady uneventful progress ended in a sudden nasty ambush, feeling sharply rattled.",
            ],
            Archetype::Routine => &[
                "Nothing notable shifted along the way and it closed flat, feeling calm and routine.",
                "Steady background activity passed without highs or lows, leaving a neutral mood.",
                "An ordinary, uneventful stretch ended right where it began, feeling indifferent.",
                "Signals stayed level and quiet throughout with no surprise, feeling plain and neutral.",
                "Everything drifted evenly with barely a ripple from start to finish, feeling unremarkable.",
                "A predictable, muted stretch rolled past without any drama, leaving a flat mood.",
                "Low-key baseline motion continued uninterrupted and ended evenly, feeling ordinary.",
                "Nothing stood out as good or bad across the whole sequence, feeling matter-of-fact.",
            ],
        }
    }

    fn heldout_phrases(self) -> &'static [&'static str] {
        match self {
            Archetype::Triumph => &[
                "A sustained upward run crowned by a rewarding peak; deeply elated.",
                "Unbroken gains carried straight through to victory; genuinely exhilarated.",
                "Consistent ascent from beginning to end delivered a clean win; uplifted.",
                "Rising strength throughout culminated in a decisive high; proud and bright.",
            ],
            Archetype::Relief => &[
                "A worrying trough gave way to a timely comeback; noticeably eased.",
                "Troubled halfway, then salvaged nicely at the close; deeply grateful and steady.",
                "An alarming dip reversed into a safe positive landing; breathing easily now.",
                "Shaken mid-course before rallying back to good ground; warmly reassured.",
            ],
            Archetype::Frustration => &[
                "Persistent erosion wore things down to a poor finish; bitter and weary.",
                "Steady decline with no turnaround left a sour, irritated ending.",
                "Gradual deterioration dragged everything into a grim close; deeply annoyed.",
                "Unrelenting slide ended in a bleak loss without relief; fed up.",
            ],
            Archetype::Shock => &[
                "Tranquil stretch abruptly shattered at the very end; sharply startled.",
                "Peaceful until a jarring final reversal hit out of nowhere; rattled.",
                "Quiet stability suddenly tore apart on the last turn; caught off guard.",
                "Stillness gave way instantaneously to a brutal late strike; stunned.",
            ],
            Archetype::Routine => &[
                "Flat unremarkable sequence with zero drama; completely unbothered.",
                "Quiet predictable interval without incident; entirely neutral.",
                "Even humdrum span lacking any real swing; calm and indifferent.",
                "Dull steady passage with nothing out of place; plain and composed.",
            ],
        }
    }
}

fn verify_disjoint_phrases() {
    for a in ALL_ARCH {
        let tr: HashSet<&str> = a.train_phrases().iter().copied().collect();
        for p in a.heldout_phrases() {
            assert!(!tr.contains(p), "phrase leak in {:?}: {p}", a);
        }
    }
}

/// Generate one noisy 16-step continuous trajectory in `OBS_DIM` for `arch`.
fn sample_trajectory(arch: Archetype, rng: &mut SimpleRng) -> (Vec<[f32; OBS_DIM]>, [f32; 2]) {
    let mut seq = vec![[0.0f32; OBS_DIM]; SEQ_LEN];
    let (val, aro) = arch.affect_target();
    let phase = rng.next_f32() * std::f32::consts::TAU;
    for t in 0..SEQ_LEN {
        let u = t as f32 / (SEQ_LEN - 1) as f32;
        let (level, trend) = match arch {
            Archetype::Triumph => (-0.2 + 1.4 * u, 0.8),
            Archetype::Relief => {
                if u < 0.55 {
                    (-1.1 * (u / 0.55).sin(), -0.6)
                } else {
                    (-0.6 + 1.5 * ((u - 0.55) / 0.45), 1.0)
                }
            }
            Archetype::Frustration => (0.2 - 1.4 * u, -0.8),
            Archetype::Shock => {
                if t < SEQ_LEN - 3 {
                    (0.05 * (u * 6.0 + phase).sin(), 0.0)
                } else {
                    (-1.8, -1.6)
                }
            }
            Archetype::Routine => (0.04 * (u * 4.0 + phase).sin(), 0.0),
        };
        for j in 0..OBS_DIM {
            let noise = rng.next_normal() * 0.22;
            let basis = match j % 4 {
                0 => level,
                1 => trend,
                2 => level * (j as f32 * 0.37 + phase).cos() * 0.7,
                _ => {
                    if t == SEQ_LEN - 1 {
                        val * 1.1
                    } else {
                        0.15 * level
                    }
                }
            };
            seq[t][j] = basis + noise;
        }
        // Terminal outcome channel on the last step
        if t == SEQ_LEN - 1 {
            seq[t][0] += val * 1.4;
            seq[t][1] += aro * 0.8;
        }
    }
    (seq, [val, aro])
}

/// Pure-CMM experiencing model with next-step prediction & terminal affect heads.
struct ExperiencingCmm {
    ctm: Ctm<CmmMemory>,
    store: ParamStore,
    w_next: P,
    b_next: P,
    w_aff: P,
    b_aff: P,
}

impl ExperiencingCmm {
    fn new(seed: u64) -> Self {
        let mut store = ParamStore::new();
        let mut rng = SimpleRng::new(seed);
        let cfg = CtmCoreConfig {
            d_in: OBS_DIM,
            d: D_MODEL,
            m_s: M_S,
            nlm_hidden: 8,
            n_sync: N_SYNC,
            out_dims: D_MODEL,
            syn_depth: 4,
        };
        let mem_cfg = CmmConfig {
            m_l: M_L,
            blocks: 1,
            heads: N_HEADS,
            residual: Residual::Gated,
            cadence: NonZeroU32::new(2).unwrap(),
            qk_norm: false,
            attn_gate: false,
            situ_glu: false,
            attn_res: false,
            recurrent_steps: 1,
            sandwich_norm: false,
            recall_k: 0,
        };
        let ctm = Ctm::build_with("ctm", cfg, CoreOptions::cmm_v4(4), &mem_cfg, &mut store, &mut rng);
        let w_next = store.add("head.w_next", OBS_DIM, D_MODEL, Init::Normal((2.0 / (OBS_DIM + D_MODEL) as f32).sqrt()), &mut rng);
        let b_next = store.add("head.b_next", 1, OBS_DIM, Init::Zeros, &mut rng);
        let w_aff = store.add("head.w_aff", 2, D_MODEL, Init::Normal((2.0 / (2 + D_MODEL) as f32).sqrt()), &mut rng);
        let b_aff = store.add("head.b_aff", 1, 2, Init::Zeros, &mut rng);
        Self { ctm, store, w_next, b_next, w_aff, b_aff }
    }

    fn train(&mut self, steps: usize, batch: usize, seed: u64) -> (f32, f32) {
        let mut rng = SimpleRng::new(seed ^ 0xA11CE);
        let opt_cfg = OptimizerConfig {
            lr: 2.5e-3,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 1e-4,
            grad_clip: 2.0,
        };
        let mut opt_state = AdamW::init(self.store.len(), &opt_cfg);
        let grid = EppsPulleyGrid::trapezoid(3.0, 17);
        for step in 0..steps {
            let prog = step as f32 / steps.max(1) as f32;
            let lr = opt_cfg.lr * (0.15 + 0.85 * 0.5 * (1.0 + (std::f32::consts::PI * prog).cos()));

            let mut seqs = Vec::with_capacity(batch);
            let mut targets = Vec::with_capacity(batch);
            for b in 0..batch {
                let arch = ALL_ARCH[(step * batch + b) % ALL_ARCH.len()];
                let (s, af) = sample_trajectory(arch, &mut rng);
                seqs.push(s);
                targets.push(af);
            }

            let mut tape = Tape::new();
            let p = self.store.lift_tape(&mut tape);
            let mut st = self.ctm.init(&mut tape, &p, batch, &Reset::Learned);
            let mut pred_loss_acc = None;
            let mut last_y = None;
            let mut prev_z = st.z.clone();
            let mut settle_acc = None;
            let mut z_batch_last = None;

            for t in 0..SEQ_LEN {
                let mut x_data = Vec::with_capacity(batch * OBS_DIM);
                for b in 0..batch {
                    x_data.extend_from_slice(&seqs[b][t]);
                }
                let x = tape.leaf(Tensor { data: x_data, rows: batch, cols: OBS_DIM });
                let y = self.ctm.step_ticks(&mut tape, &p, &mut st, &x, batch, 1);

                // Next-step prediction loss for t < SEQ_LEN - 1
                if t + 1 < SEQ_LEN {
                    let mut nx = Vec::with_capacity(batch * OBS_DIM);
                    for b in 0..batch {
                        nx.extend_from_slice(&seqs[b][t + 1]);
                    }
                    let tgt = tape.constant(Tensor { data: nx, rows: batch, cols: OBS_DIM });
                    let yhat = Ops::linear(&mut tape, &y, &p[self.w_next.0], Some(&p[self.b_next.0]));
                    let diff = Ops::sub(&mut tape, &yhat, &tgt);
                    let sq = Ops::mul(&mut tape, &diff, &diff);
                    let s_sq = Ops::sum(&mut tape, &sq);
                    let mse = Ops::scalar_mul(&mut tape, &s_sq, 1.0 / (batch * OBS_DIM) as f32);
                    pred_loss_acc = Some(match pred_loss_acc {
                        None => mse,
                        Some(prev) => Ops::add(&mut tape, &prev, &mse),
                    });
                }
                if t >= SEQ_LEN - 2 {
                    let sp = settle_penalty(&mut tape, &prev_z, &st.z, 0.01);
                    settle_acc = Some(match settle_acc {
                        None => sp,
                        Some(prev) => Ops::add(&mut tape, &prev, &sp),
                    });
                }
                prev_z = st.z.clone();
                if t == SEQ_LEN - 1 {
                    last_y = Some(y);
                    z_batch_last = Some(st.z.clone());
                }
            }

            let y_last = last_y.unwrap();
            let pred_mse = Ops::scalar_mul(&mut tape, &pred_loss_acc.unwrap(), 1.0 / (SEQ_LEN - 1) as f32);
            let mut af_data = Vec::with_capacity(batch * 2);
            for af in &targets {
                af_data.extend_from_slice(af);
            }
            let af_tgt = tape.constant(Tensor { data: af_data, rows: batch, cols: 2 });
            let af_hat = Ops::linear(&mut tape, &y_last, &p[self.w_aff.0], Some(&p[self.b_aff.0]));
            let af_diff = Ops::sub(&mut tape, &af_hat, &af_tgt);
            let af_sq = Ops::mul(&mut tape, &af_diff, &af_diff);
            let s_af = Ops::sum(&mut tape, &af_sq);
            let af_mse = Ops::scalar_mul(&mut tape, &s_af, 0.5 / (batch * 2) as f32);

            let sig_raw = sigreg_sampled(&mut tape, z_batch_last.as_ref().unwrap(), 32, &mut rng, &grid);
            let sig = Ops::scalar_mul(&mut tape, &sig_raw, 0.02);
            let total = Ops::add(&mut tape, &pred_mse, &af_mse);
            let total = Ops::add(&mut tape, &total, &sig);
            let total = Ops::add(&mut tape, &total, &settle_acc.unwrap());

            let last_loss = tape.val(total).data[0];
            let g = tape.backward(total);
            let grads = self.store.collect_grads(&g, &p);
            opt_state = AdamW::step(&mut self.store.data, &grads, opt_state, lr, opt_cfg.grad_clip);

            if (step + 1) % (steps / 4).max(1) == 0 || step == 0 || step + 1 == steps {
                eprintln!("  [CMM step {:3}/{steps}] total_loss={last_loss:.4} lr={lr:.5}", step + 1);
            }
        }

        // Held-out affect accuracy (valence sign match among felt + routine within |v|<0.3)
        let mut vrng = SimpleRng::new(seed ^ 0xBAD_5EED);
        let p = self.store.lift(&mut Eager);
        let n_eval = 100usize;
        let mut correct = 0usize;
        let mut sq_err = 0.0f32;
        for i in 0..n_eval {
            let arch = ALL_ARCH[i % ALL_ARCH.len()];
            let (seq, af_t) = sample_trajectory(arch, &mut vrng);
            let mut st = self.ctm.init(&mut Eager, &p, 1, &Reset::Learned);
            let mut y = Tensor::zeros(1, D_MODEL);
            for x_row in &seq {
                let x = Tensor::from_slice(x_row, 1, OBS_DIM);
                y = self.ctm.step_ticks(&mut Eager, &p, &mut st, &x, 1, 1);
            }
            let pred = Ops::linear(&mut Eager, &y, &p[self.w_aff.0], Some(&p[self.b_aff.0]));
            let (pv, pa) = (pred.data[0], pred.data[1]);
            sq_err += (pv - af_t[0]).powi(2) + (pa - af_t[1]).powi(2);
            let pred_tag = Affect { valence: pv, arousal: pa.max(0.0), surprise: 0.0 }.tag(0.3);
            let true_tag = Affect { valence: af_t[0], arousal: af_t[1], surprise: 0.0 }.tag(0.3);
            if pred_tag == true_tag {
                correct += 1;
            }
        }
        let val_acc = correct as f32 / n_eval as f32;
        let val_mse = sq_err / (n_eval * 2) as f32;
        eprintln!("  [CMM held-out] affect_mse={val_mse:.4} valence_tag_acc={:.1}%", val_acc * 100.0);
        (val_acc, val_mse)
    }

    /// Run one episode through the CMM (purely from `seq`) and extract a
    /// zero-leak `ExperienceSnapshot`. Optionally runs `consolidate_reverse`
    /// on the top-4 highest-salience steps from `SalienceBuffer(8)`.
    fn experience_episode(
        &self,
        seq: &[[f32; OBS_DIM]],
        state: Option<&mut BlockState<Tensor, CmmState<Tensor>>>,
        consolidate: bool,
    ) -> ExperienceSnapshot {
        let p = self.store.lift(&mut Eager);
        let mut local_st;
        let st = match state {
            Some(s) => s,
            None => {
                local_st = self.ctm.init(&mut Eager, &p, 1, &Reset::Learned);
                &mut local_st
            }
        };
        let mut sal_buf: SalienceBuffer<Tensor> = SalienceBuffer::new(8);
        let mut y = Tensor::zeros(1, D_MODEL);
        let mut prev_pred: Option<Vec<f32>> = None;
        let mut max_surprise = 0.0f32;

        for x_row in seq {
            let x = Tensor::from_slice(x_row, 1, OBS_DIM);
            let surprise = if let Some(pp) = &prev_pred {
                let mse: f32 = pp.iter().zip(x_row).map(|(a, b)| (a - b).powi(2)).sum::<f32>() / OBS_DIM as f32;
                mse.sqrt()
            } else {
                0.0
            };
            if surprise > max_surprise {
                max_surprise = surprise;
            }
            if consolidate {
                let energy = x_row.iter().map(|v| v.abs()).sum::<f32>() / OBS_DIM as f32;
                sal_buf.push(surprise + 0.5 * energy, x.clone());
            }
            y = self.ctm.step_ticks(&mut Eager, &p, st, &x, 1, 1);
            let ny = Ops::linear(&mut Eager, &y, &p[self.w_next.0], Some(&p[self.b_next.0]));
            prev_pred = Some(ny.data);
        }

        if consolidate {
            let replay = sal_buf.drain_reverse_salient(4);
            consolidate_reverse(&self.ctm, &mut Eager, &p, st, &replay, 1);
        }

        // Affect comes strictly from the CMM's own predicted head (zero ground-truth label leak!).
        let aff_pred = Ops::linear(&mut Eager, &y, &p[self.w_aff.0], Some(&p[self.b_aff.0]));
        let affect = Affect {
            valence: aff_pred.data[0].clamp(-1.0, 1.0),
            arousal: aff_pred.data[1].max(0.0),
            surprise: max_surprise,
        };

        // Pure internal latent state tokens ONLY (zero raw obs, zero archetype IDs, zero affect floats).
        let tokens = st
            .extract_latent_tokens(0)
            .into_iter()
            .map(|(role, tick, pos, vec)| ExperienceToken { role, tick, pos, vec })
            .collect();

        ExperienceSnapshot {
            enc_dim: D_MODEL,
            tokens,
            affect,
        }
    }
}

struct CachedEx {
    h_prefix: Vec<f32>,
    seq_len: usize,
    rows: Vec<usize>,
    targets: Vec<u32>,
    arch: Archetype,
    snap: ExperienceSnapshot,
    phrase: String,
}

fn cache_example(
    lm: &GptModel,
    tok: &HfTokenizer,
    im_end: u32,
    first_layer: usize,
    arch: Archetype,
    phrase: &str,
    snap: ExperienceSnapshot,
) -> CachedEx {
    let p_ids = tok.encode(PROMPT).expect("encode prompt");
    let mut t_ids = tok.encode(phrase).expect("encode target");
    t_ids.push(im_end);
    let mut full = p_ids.clone();
    full.extend_from_slice(&t_ids);
    let segs = [Segment { start: 0, len: full.len() }];
    let mut h = lm.embed_seq(&full);
    for li in 0..first_layer {
        lm.blocks[li].forward_seq(&mut h, &segs, &lm.rope, &lm.lambdas, None);
    }
    let start_row = p_ids.len() - 1;
    let rows: Vec<usize> = (start_row..start_row + t_ids.len()).collect();
    CachedEx {
        h_prefix: h,
        seq_len: full.len(),
        rows,
        targets: t_ids,
        arch,
        snap,
        phrase: phrase.to_string(),
    }
}

fn score_ex(
    lm: &GptModel,
    bridge: &Bridge,
    first_layer: usize,
    vocab: usize,
    ex: &CachedEx,
    snap: &ExperienceSnapshot,
    mask: bool,
) -> f64 {
    let toks = snap.memory_tokens();
    let mems: [&[MemToken]; 1] = [&toks];
    let segs = [Segment { start: 0, len: ex.seq_len }];
    let w = modgrad_mouth::forward(lm, bridge, ex.h_prefix.clone(), first_layer, &segs, &mems, mask, false)
        .expect("bridge forward");
    let (lg, _) = lm.logits_rows(&w.h, &ex.rows);
    let (loss, _) = cross_entropy_rows(&lg, &ex.targets, vocab);
    loss as f64
}

fn greedy_generate(
    lm: &GptModel,
    tok: &HfTokenizer,
    im_end: u32,
    bridge: &Bridge,
    snap: &ExperienceSnapshot,
    mask: bool,
    max_new: usize,
) -> String {
    let p_ids = tok.encode(PROMPT).expect("encode prompt");
    let toks = snap.memory_tokens();
    let kv = bridge.mem.matrix(&toks, mask);
    let nl = lm.blocks.len();
    let d = lm.config.model_dim.get();
    let mut cache = vec![LayerCache::default(); nl];
    let step = |ids: &[u32], cache: &mut [LayerCache]| -> Vec<f32> {
        let mut h = lm.embed_seq(ids);
        for li in 0..nl {
            for (bi, &dl) in bridge.layers.iter().enumerate() {
                if dl == li {
                    let _ = bridge.blocks[bi].forward(&mut h, &kv, false).expect("gen xattn");
                }
            }
            lm.blocks[li].forward_incremental(&mut h, &lm.rope, &lm.lambdas, &mut cache[li], None);
        }
        lm.logits_rows(&h, &[ids.len() - 1]).0
    };
    let mut logits = step(&p_ids, &mut cache);
    let mut out_ids = Vec::with_capacity(max_new);
    for _ in 0..max_new {
        let mut best_id = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_id = i;
            }
        }
        if best_id as u32 == im_end {
            break;
        }
        out_ids.push(best_id as u32);
        logits = step(&[best_id as u32], &mut cache);
    }
    let _ = d;
    tok.decode(&out_ids).unwrap_or_default().trim().to_string()
}

#[derive(Debug)]
struct ArmMetrics {
    name: &'static str,
    exact_hit_rate: f64,
    any_recall_rate: f64,
    matched_nll: f64,
    swapped_nll: f64,
    masked_nll: f64,
    delta_swap: f64,
    delta_mask: f64,
    swap_acc: f64,
    eff_recall: f64,
}

#[derive(Debug, Clone, Copy)]
struct ExPoolScore {
    matched_nll: f64,
    swapped_nll_sum: f64,
    swapped_pairs: usize,
    swap_wins: usize,
}

fn eval_pool_scores(
    lm: &GptModel,
    bridge: &Bridge,
    first_layer: usize,
    vocab: usize,
    val_ex: &[CachedEx],
    snaps: &[ExperienceSnapshot],
    pool: &[ExperienceSnapshot],
    pool_arch: &[Archetype],
    n_swaps: usize,
) -> Vec<ExPoolScore> {
    val_ex
        .iter()
        .enumerate()
        .map(|(i, ex)| {
            let nm = score_ex(lm, bridge, first_layer, vocab, ex, &snaps[i], false);
            let mut s_sum = 0.0f64;
            let mut wins = 0usize;
            let mut pairs = 0usize;
            for step in 1..pool.len() {
                let j = (i + step * 3) % pool.len();
                if pool_arch[j] == ex.arch {
                    continue;
                }
                let ns = score_ex(lm, bridge, first_layer, vocab, ex, &pool[j], false);
                s_sum += ns;
                pairs += 1;
                if nm < ns {
                    wins += 1;
                }
                if pairs >= n_swaps {
                    break;
                }
            }
            ExPoolScore {
                matched_nll: nm,
                swapped_nll_sum: s_sum,
                swapped_pairs: pairs,
                swap_wins: wins,
            }
        })
        .collect()
}

fn eval_arm(
    name: &'static str,
    val_ex: &[CachedEx],
    recalled: &[Option<bool>],
    pool_scores: &[ExPoolScore],
    masked_nlls: &[f64],
) -> ArmMetrics {
    let mut exact_hits = 0usize;
    let mut any_recalls = 0usize;
    let mut m_sum = 0.0f64;
    let mut s_sum = 0.0f64;
    let mut z_sum = 0.0f64;
    let mut m_toks = 0usize;
    let mut s_toks = 0usize;
    let mut wins = 0usize;
    let mut pairs = 0usize;

    for (i, ex) in val_ex.iter().enumerate() {
        let Some(is_exact) = recalled[i] else { continue };
        any_recalls += 1;
        if !is_exact {
            continue;
        }
        exact_hits += 1;
        let nt = ex.targets.len();
        let sc = pool_scores[i];
        m_sum += sc.matched_nll * nt as f64;
        z_sum += masked_nlls[i] * nt as f64;
        m_toks += nt;
        s_sum += sc.swapped_nll_sum * nt as f64;
        s_toks += nt * sc.swapped_pairs;
        wins += sc.swap_wins;
        pairs += sc.swapped_pairs;
    }

    let n = val_ex.len().max(1) as f64;
    let exact_hit_rate = exact_hits as f64 / n;
    let any_recall_rate = any_recalls as f64 / n;
    let matched_nll = if m_toks > 0 { m_sum / m_toks as f64 } else { 0.0 };
    let swapped_nll = if s_toks > 0 { s_sum / s_toks as f64 } else { 0.0 };
    let masked_nll = if m_toks > 0 { z_sum / m_toks as f64 } else { 0.0 };
    let swap_acc = if pairs > 0 { wins as f64 / pairs as f64 } else { 0.0 };
    ArmMetrics {
        name,
        exact_hit_rate,
        any_recall_rate,
        matched_nll,
        swapped_nll,
        masked_nll,
        delta_swap: swapped_nll - matched_nll,
        delta_mask: masked_nll - matched_nll,
        swap_acc,
        eff_recall: exact_hit_rate * swap_acc,
    }
}

struct StreamRecord {
    arch: Archetype,
    phrase: String,
    snap_c: ExperienceSnapshot,
    snap_nc: ExperienceSnapshot,
    live_snap: ExperienceSnapshot,
    /// `None` = no entry with `want_tag`; `Some(true)` = exact `target_t` hit;
    /// `Some(false)` = distractor false-tag recall.
    fifo_16: Option<bool>,
    felt_16: Option<bool>,
    felt_nc_16: Option<bool>,
    fifo_12: Option<bool>,
    felt_12: Option<bool>,
    felt_nc_12: Option<bool>,
}

/// Build an episode stream across 8 entities x 3 episodes = 24 episodes, evaluating
/// both primary budget `m=2.0` (`16`) and tight stress budget `m=1.5` (`12`).
/// Returns `(records, routine_false_tags, routine_total)`.
fn run_stream(
    cmm: &ExperiencingCmm,
    rng: &mut SimpleRng,
    use_heldout_phrases: bool,
) -> (Vec<StreamRecord>, usize, usize) {
    let n_ent = 8u32;
    let mut mem_fifo_16 = FeltEpisodicMemory::new(Some(16), 0.3);
    let mut mem_felt_16 = FeltEpisodicMemory::new(Some(16), 0.3);
    let mut mem_felt_nc_16 = FeltEpisodicMemory::new(Some(16), 0.3);
    let mut mem_fifo_12 = FeltEpisodicMemory::new(Some(12), 0.3);
    let mut mem_felt_12 = FeltEpisodicMemory::new(Some(12), 0.3);
    let mut mem_felt_nc_12 = FeltEpisodicMemory::new(Some(12), 0.3);
    let p_fifo = Oldest;
    let p_felt = KeepHeadsAndLatestFelt::new(|k: &u32| *k as u64);

    // Phase 1: 8 felt episodes (one per entity, t = 0..8)
    let mut targets: Vec<(u32, u64, Archetype, String, ExperienceSnapshot, ExperienceSnapshot, ExperienceSnapshot)> = Vec::new();
    let felt_archs = [
        Archetype::Triumph,
        Archetype::Relief,
        Archetype::Frustration,
        Archetype::Shock,
    ];
    for e in 0..n_ent {
        let arch = felt_archs[(e as usize + rng.below(4)) % 4];
        let (seq, _) = sample_trajectory(arch, rng);
        let snap_consol = cmm.experience_episode(&seq, None, true);
        let p_eager = cmm.store.lift(&mut Eager);
        let mut live_st = cmm.ctm.init(&mut Eager, &p_eager, 1, &Reset::Learned);
        let snap_noconsol = cmm.experience_episode(&seq, Some(&mut live_st), false);

        // LIVE-CMM: same episode followed by 8 mixed intervening distractor episodes
        // (6 Routine + 2 non-matching felt archetypes at indices 2 and 5) without reset.
        let other_felt: Vec<Archetype> = felt_archs.into_iter().filter(|&a| a != arch).collect();
        let mut live_snap = snap_noconsol.clone();
        for d_idx in 0..8 {
            let d_arch = if d_idx == 2 || d_idx == 5 {
                other_felt[rng.below(other_felt.len())]
            } else {
                Archetype::Routine
            };
            let (dseq, _) = sample_trajectory(d_arch, rng);
            live_snap = cmm.experience_episode(&dseq, Some(&mut live_st), false);
        }

        let target_t = e as u64;
        mem_fifo_16.record(e, target_t, snap_noconsol.clone(), &p_fifo);
        mem_felt_16.record(e, target_t, snap_consol.clone(), &p_felt);
        mem_felt_nc_16.record(e, target_t, snap_noconsol.clone(), &p_felt);
        mem_fifo_12.record(e, target_t, snap_noconsol.clone(), &p_fifo);
        mem_felt_12.record(e, target_t, snap_consol.clone(), &p_felt);
        mem_felt_nc_12.record(e, target_t, snap_noconsol.clone(), &p_felt);

        let phrases = if use_heldout_phrases {
            arch.heldout_phrases()
        } else {
            arch.train_phrases()
        };
        let phrase = phrases[rng.below(phrases.len())].to_string();
        targets.push((e, target_t, arch, phrase, snap_consol, snap_noconsol, live_snap));
    }

    // Phase 2: 16 Routine distractor episodes (2 per entity, t = 8..24) — floods both budgets
    let mut t = n_ent as u64;
    let mut routine_false_tags = 0usize;
    let mut routine_total = 0usize;
    for _round in 0..2 {
        for e in 0..n_ent {
            let (dseq, _) = sample_trajectory(Archetype::Routine, rng);
            let ds_c = cmm.experience_episode(&dseq, None, true);
            let ds_nc = cmm.experience_episode(&dseq, None, false);
            routine_total += 1;
            if ds_nc.affect.tag(0.3) != Tag::NONE {
                routine_false_tags += 1;
            }
            mem_fifo_16.record(e, t, ds_nc.clone(), &p_fifo);
            mem_felt_16.record(e, t, ds_c.clone(), &p_felt);
            mem_felt_nc_16.record(e, t, ds_nc.clone(), &p_felt);
            mem_fifo_12.record(e, t, ds_nc.clone(), &p_fifo);
            mem_felt_12.record(e, t, ds_c, &p_felt);
            mem_felt_nc_12.record(e, t, ds_nc, &p_felt);
            t += 1;
        }
    }

    let records = targets
        .into_iter()
        .map(|(e, target_t, arch, phrase, snap_c, snap_nc, live_snap)| {
            let want_tag = if matches!(arch, Archetype::Triumph | Archetype::Relief) {
                TAG_POSITIVE
            } else {
                TAG_NEGATIVE
            };
            let check = |mem: &FeltEpisodicMemory<u32>| {
                mem.recall_felt(&e, want_tag).map(|en| en.time == target_t)
            };
            StreamRecord {
                arch,
                phrase,
                snap_c,
                snap_nc,
                live_snap,
                fifo_16: check(&mem_fifo_16),
                felt_16: check(&mem_felt_16),
                felt_nc_16: check(&mem_felt_nc_16),
                fifo_12: check(&mem_fifo_12),
                felt_12: check(&mem_felt_12),
                felt_nc_12: check(&mem_felt_nc_12),
            }
        })
        .collect();
    (records, routine_false_tags, routine_total)
}

fn eval_nll(
    lm: &GptModel,
    bridge: &Bridge,
    first_layer: usize,
    vocab: usize,
    exs: &[CachedEx],
    mask: bool,
) -> f64 {
    let mut sum = 0.0f64;
    let mut toks = 0usize;
    for ex in exs {
        let nt = ex.targets.len();
        sum += score_ex(lm, bridge, first_layer, vocab, ex, &ex.snap, mask) * nt as f64;
        toks += nt;
    }
    if toks > 0 { sum / toks as f64 } else { 0.0 }
}

fn main() {
    verify_disjoint_phrases();
    let args: Vec<String> = std::env::args().collect();
    let mut lm_dir: Option<PathBuf> = None;
    let mut seed: u64 = 0;
    let mut smoke = false;
    let mut cmm_steps: usize = 250;
    let mut bridge_epochs: usize = 5;
    let mut out_dir = PathBuf::from("benchmarks/em0");

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--lm-dir" => { i += 1; lm_dir = args.get(i).map(PathBuf::from); }
            "--seed" => { i += 1; seed = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(seed); }
            "--smoke" => { smoke = true; }
            "--cmm-steps" => { i += 1; cmm_steps = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(cmm_steps); }
            "--bridge-epochs" => { i += 1; bridge_epochs = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(bridge_epochs); }
            "--out-dir" => { i += 1; if let Some(p) = args.get(i) { out_dir = PathBuf::from(p); } }
            _ => {}
        }
        i += 1;
    }

    let (n_train, n_val) = if smoke {
        cmm_steps = 100;
        bridge_epochs = 3;
        (60usize, 16usize)
    } else {
        (160usize, 40usize)
    };

    let lm_path = lm_dir
        .or_else(|| {
            let p = PathBuf::from("/home/alice/rotko/warlok/train/models/smollm2-360m-instruct");
            p.join("config.json").exists().then_some(p)
        })
        .or_else(|| hf_cache_snapshot("HuggingFaceTB/SmolLM2-360M-Instruct"))
        .expect("SmolLM2-360M-Instruct not found (pass --lm-dir)");

    let t0 = Instant::now();
    eprintln!("=== EM-0 FELT EPISODIC MEMORY (seed={seed}, smoke={smoke}, cmm_steps={cmm_steps}, bridge_epochs={bridge_epochs}, n_train={n_train}, n_val={n_val}) ===");

    // Stage A: Train Ctm<CmmMemory> on continuous trajectory dynamics only
    let t_a = Instant::now();
    eprintln!("[Stage A] Training Ctm<CmmMemory> (d={D_MODEL}, m_s={M_S}, m_l={M_L}, syn=4)...");
    let mut cmm = ExperiencingCmm::new(seed.wrapping_add(101));
    let (cmm_val_acc, cmm_val_mse) = cmm.train(cmm_steps, 16, seed.wrapping_add(202));
    let s_stage_a = t_a.elapsed().as_secs_f32();
    eprintln!("  Stage A took {s_stage_a:.1}s");

    // Stage B: Generate disjoint train (50/50 consol/noconsol) & held-out episodes + archive streams
    let t_b = Instant::now();
    eprintln!("[Stage B] Running episode streams (train={n_train}, val={n_val} felt targets)...");
    let mut tr_rng = SimpleRng::new(seed.wrapping_add(10_000));
    let mut tr_items: Vec<(Archetype, String, ExperienceSnapshot)> = Vec::with_capacity(n_train);
    for idx in 0..n_train {
        let arch = ALL_ARCH[idx % ALL_ARCH.len()];
        let (seq, _) = sample_trajectory(arch, &mut tr_rng);
        let consol = idx % 2 == 0;
        let snap = cmm.experience_episode(&seq, None, consol);
        let phrases = arch.train_phrases();
        let phrase = phrases[tr_rng.below(phrases.len())].to_string();
        tr_items.push((arch, phrase, snap));
    }

    let mut val_rng = SimpleRng::new(seed.wrapping_add(99_999));
    let mut val_records: Vec<StreamRecord> = Vec::new();
    let mut routine_ft = 0usize;
    let mut routine_tot = 0usize;
    while val_records.len() < n_val {
        let (recs, ft, tot) = run_stream(&cmm, &mut val_rng, true);
        val_records.extend(recs);
        routine_ft += ft;
        routine_tot += tot;
    }
    val_records.truncate(n_val);
    let routine_false_tag_rate = routine_ft as f64 / routine_tot.max(1) as f64;
    let s_stage_b = t_b.elapsed().as_secs_f32();
    eprintln!("  Stage B took {s_stage_b:.1}s (routine_false_tag_rate={:.2}% [{routine_ft}/{routine_tot}])", routine_false_tag_rate * 100.0);

    // Stage C: Frozen SmolLM2-360M-Instruct + modgrad-mouth GatedXAttn bridge
    eprintln!("[Stage C] Loading frozen SmolLM2-360M-Instruct from {}...", lm_path.display());
    let tok = HfTokenizer::from_file(lm_path.join("tokenizer.json").to_str().unwrap()).expect("load tokenizer");
    let im_end = tok.inner().token_to_id("<|im_end|>").unwrap_or(2);
    let lm = load_hf_llama_family(&lm_path, 256, None).expect("load SmolLM2-360M-Instruct");
    let lm_dim = lm.config.model_dim.get();
    let vocab = lm.config.vocab_size.get();

    let cfg = GatedXAttnConfig {
        lm_dim,
        enc_dim: D_MODEL,
        num_heads: 8,
        head_dim: 64,
        norm_eps: 1e-5,
    };
    let mut bridge = Bridge::new(cfg, BRIDGE_LAYERS.to_vec(), MAX_TICKS, N_ROLES, seed + 777, 0.0)
        .expect("init GPU bridge");
    let first_layer = bridge.first_layer();
    eprintln!("  Bridge ready: {} trainable params at layers {:?} (from={first_layer})", bridge.param_count(), BRIDGE_LAYERS);

    let t_pre = Instant::now();
    let train_enc: Vec<CachedEx> = tr_items
        .iter()
        .map(|(arch, phrase, snap)| cache_example(&lm, &tok, im_end, first_layer, *arch, phrase, snap.clone()))
        .collect();
    let val_enc: Vec<CachedEx> = val_records
        .iter()
        .map(|r| cache_example(&lm, &tok, im_end, first_layer, r.arch, &r.phrase, r.snap_c.clone()))
        .collect();
    let s_prefix = t_pre.elapsed().as_secs_f32();
    eprintln!("  Stage C prefix cached (0..{first_layer}) in {s_prefix:.1}s");

    // Alpha == 0 bit-identity check before any gradient step
    let on0 = score_ex(&lm, &bridge, first_layer, vocab, &val_enc[0], &val_enc[0].snap, false);
    let mk0 = score_ex(&lm, &bridge, first_layer, vocab, &val_enc[0], &val_enc[0].snap, true);
    assert!((on0 - mk0).abs() < 1e-5, "alpha==0 identity check failed: on={on0} mask={mk0}");
    eprintln!("  [CHECK] alpha==0 identity OK (on={on0:.6}, mask={mk0:.6}, diff={:.2e})", (on0 - mk0).abs());

    // Match warlok_mouth bridge optimization: faster alpha gate LR + minibatch accumulation.
    for b in &mut bridge.blocks {
        b.alpha_lr_mult = 12.0;
    }

    let t_tr = Instant::now();
    let base_lr = 1.0e-3f32;
    let batch_size = 2usize;
    let mut ord: Vec<usize> = (0..train_enc.len()).collect();
    let mut shuf_rng = SimpleRng::new(seed ^ 0xBEEF);
    for ep in 0..bridge_epochs {
        for k in (1..ord.len()).rev() {
            let j = shuf_rng.below(k + 1);
            ord.swap(k, j);
        }
        let prog = ep as f32 / bridge_epochs.max(1) as f32;
        let lr = base_lr * (0.15 + 0.85 * 0.5 * (1.0 + (std::f32::consts::PI * prog).cos()));
        let mut tr_loss_sum = 0.0f64;
        let mut tr_toks = 0usize;
        for chunk in ord.chunks(batch_size) {
            bridge.zero_grads().expect("zero_grads");
            for &idx in chunk {
                let ex = &train_enc[idx];
                let toks = ex.snap.memory_tokens();
                let mems: [&[MemToken]; 1] = [&toks];
                let segs = [Segment { start: 0, len: ex.seq_len }];
                let w = modgrad_mouth::forward(&lm, &bridge, ex.h_prefix.clone(), first_layer, &segs, &mems, false, true)
                    .expect("train forward");
                let (lg, _) = lm.logits_rows(&w.h, &ex.rows);
                let (loss, dl) = cross_entropy_rows(&lg, &ex.targets, vocab);
                let mut dh = vec![0.0f32; w.h.len()];
                lm.backward_logits_rows(&w.h, &ex.rows, &dl, &mut dh);
                let _ = modgrad_mouth::backward(&lm, &mut bridge, &w, dh, &segs, &mems, false)
                    .expect("train backward");
                tr_loss_sum += loss as f64 * ex.targets.len() as f64;
                tr_toks += ex.targets.len();
            }
            let gscale = 1.0 / chunk.len().max(1) as f32;
            bridge.adamw_step(lr, gscale).expect("adamw_step");
        }
        let val_on = eval_nll(&lm, &bridge, first_layer, vocab, &val_enc, false);
        let gates: Vec<f32> = bridge.blocks.iter().map(|b| b.alpha.tanh()).collect();
        if ep + 1 == bridge_epochs {
            let val_mask = eval_nll(&lm, &bridge, first_layer, vocab, &val_enc, true);
            eprintln!(
                "  [Bridge ep {}/{bridge_epochs}] lr={lr:.5} train_nll={:.4} val_on={val_on:.4} val_mask={val_mask:.4} Δmask={:+.4} gates={:?}",
                ep + 1,
                tr_loss_sum / tr_toks.max(1) as f64,
                val_mask - val_on,
                gates
            );
        } else {
            eprintln!(
                "  [Bridge ep {}/{bridge_epochs}] lr={lr:.5} train_nll={:.4} val_on={val_on:.4} gates={:?}",
                ep + 1,
                tr_loss_sum / tr_toks.max(1) as f64,
                gates
            );
        }
    }
    let s_bridge = t_tr.elapsed().as_secs_f32();
    eprintln!("  Bridge train took {s_bridge:.1}s");

    // Deduplicated evaluation: compute masked NLL once and each pool (live, c, nc) once.
    let t_ev = Instant::now();
    let pool_c: Vec<ExperienceSnapshot> = val_records.iter().map(|r| r.snap_c.clone()).collect();
    let pool_nc: Vec<ExperienceSnapshot> = val_records.iter().map(|r| r.snap_nc.clone()).collect();
    let pool_live: Vec<ExperienceSnapshot> = val_records.iter().map(|r| r.live_snap.clone()).collect();
    let pool_arch: Vec<Archetype> = val_records.iter().map(|r| r.arch).collect();

    let val_masked_nlls: Vec<f64> = val_enc
        .iter()
        .map(|ex| score_ex(&lm, &bridge, first_layer, vocab, ex, &ex.snap, true))
        .collect();
    let scores_live = eval_pool_scores(&lm, &bridge, first_layer, vocab, &val_enc, &pool_live, &pool_live, &pool_arch, 2);
    let scores_c = eval_pool_scores(&lm, &bridge, first_layer, vocab, &val_enc, &pool_c, &pool_c, &pool_arch, 2);
    let scores_nc = eval_pool_scores(&lm, &bridge, first_layer, vocab, &val_enc, &pool_nc, &pool_nc, &pool_arch, 2);

    let rec_live: Vec<Option<bool>> = vec![Some(true); val_records.len()];
    let rec_fifo_16: Vec<Option<bool>> = val_records.iter().map(|r| r.fifo_16).collect();
    let rec_felt_16: Vec<Option<bool>> = val_records.iter().map(|r| r.felt_16).collect();
    let rec_felt_nc_16: Vec<Option<bool>> = val_records.iter().map(|r| r.felt_nc_16).collect();
    let rec_fifo_12: Vec<Option<bool>> = val_records.iter().map(|r| r.fifo_12).collect();
    let rec_felt_12: Vec<Option<bool>> = val_records.iter().map(|r| r.felt_12).collect();
    let rec_felt_nc_12: Vec<Option<bool>> = val_records.iter().map(|r| r.felt_nc_12).collect();

    let arms = [
        eval_arm("LIVE-CMM", &val_enc, &rec_live, &scores_live, &val_masked_nlls),
        eval_arm("ARCHIVE-FIFO@m2.0", &val_enc, &rec_fifo_16, &scores_nc, &val_masked_nlls),
        eval_arm("ARCHIVE-FELT@m2.0", &val_enc, &rec_felt_16, &scores_c, &val_masked_nlls),
        eval_arm("ARCHIVE-FELT-NC@m2.0", &val_enc, &rec_felt_nc_16, &scores_nc, &val_masked_nlls),
        eval_arm("ARCHIVE-FIFO@m1.5", &val_enc, &rec_fifo_12, &scores_nc, &val_masked_nlls),
        eval_arm("ARCHIVE-FELT@m1.5", &val_enc, &rec_felt_12, &scores_c, &val_masked_nlls),
        eval_arm("ARCHIVE-FELT-NC@m1.5", &val_enc, &rec_felt_nc_12, &scores_nc, &val_masked_nlls),
    ];
    let s_eval = t_ev.elapsed().as_secs_f32();
    eprintln!("  Eval took {s_eval:.1}s");

    println!("\n=== EM-0 RESULTS (seed={seed}, val={n_val} felt episodes, unseen phrasings) ===");
    println!(
        "CMM held-out valence_tag_acc={:.1}%  affect_mse={cmm_val_mse:.4}  routine_false_tag_rate={:.2}% ({routine_ft}/{routine_tot})",
        cmm_val_acc * 100.0,
        routine_false_tag_rate * 100.0,
    );
    println!(
        "{:<22} {:>7} {:>7} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8}",
        "Arm", "Exact%", "Any%", "Match", "Swap", "Mask", "Δ_swap", "Δ_mask", "SwapAcc", "EffRec"
    );
    for a in &arms {
        println!(
            "{:<22} {:>6.1}% {:>6.1}% {:>8.4} {:>8.4} {:>8.4} {:>+8.4} {:>+8.4} {:>7.1}% {:>7.1}%",
            a.name,
            a.exact_hit_rate * 100.0,
            a.any_recall_rate * 100.0,
            a.matched_nll,
            a.swapped_nll,
            a.masked_nll,
            a.delta_swap,
            a.delta_mask,
            a.swap_acc * 100.0,
            a.eff_recall * 100.0,
        );
    }

    let t_gen = Instant::now();
    if smoke || seed == 0 {
        let pos_idx = val_enc.iter().position(|ex| matches!(ex.arch, Archetype::Triumph | Archetype::Relief));
        let neg_idx = val_enc.iter().position(|ex| matches!(ex.arch, Archetype::Frustration | Archetype::Shock));
        println!("\n=== SAMPLE GENERATIONS (held-out, identical prompt) ===");
        for idx in [pos_idx, neg_idx].into_iter().flatten() {
            let ex = &val_enc[idx];
            let g_on = greedy_generate(&lm, &tok, im_end, &bridge, &ex.snap, false, 20);
            let g_mk = greedy_generate(&lm, &tok, im_end, &bridge, &ex.snap, true, 20);
            println!("  [{}] target={:?}: \"{}\"", idx, ex.arch.name(), ex.phrase);
            println!("    Brain ON : {g_on}");
            println!("    Masked   : {g_mk}");
        }
    }
    let s_gen = t_gen.elapsed().as_secs_f32();
    eprintln!("  Gen took {s_gen:.1}s");

    let _ = fs::create_dir_all(&out_dir);
    let log_path = out_dir.join(if smoke { "smoke.jsonl" } else { "results.jsonl" });
    if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(&log_path) {
        let rec = serde_json::json!({
            "seed": seed,
            "smoke": smoke,
            "cmm_steps": cmm_steps,
            "bridge_epochs": bridge_epochs,
            "n_train": n_train,
            "n_val": n_val,
            "cmm_val_acc": cmm_val_acc,
            "cmm_val_mse": cmm_val_mse,
            "routine_false_tags": routine_ft,
            "routine_total": routine_tot,
            "routine_false_tag_rate": routine_false_tag_rate,
            "timings_s": {
                "stage_a": s_stage_a,
                "stage_b": s_stage_b,
                "stage_c_prefix": s_prefix,
                "bridge_train": s_bridge,
                "eval": s_eval,
                "gen": s_gen,
            },
            "elapsed_s": t0.elapsed().as_secs_f32(),
            "gates": bridge.blocks.iter().map(|b| b.alpha.tanh()).collect::<Vec<_>>(),
            "arms": arms.iter().map(|a| serde_json::json!({
                "name": a.name,
                "exact_hit_rate": a.exact_hit_rate,
                "any_recall_rate": a.any_recall_rate,
                "hit_rate": a.exact_hit_rate,
                "matched_nll": a.matched_nll,
                "swapped_nll": a.swapped_nll,
                "masked_nll": a.masked_nll,
                "delta_swap": a.delta_swap,
                "delta_mask": a.delta_mask,
                "swap_acc": a.swap_acc,
                "eff_recall": a.eff_recall,
            })).collect::<Vec<_>>(),
        });
        let _ = writeln!(f, "{rec}");
    }
    eprintln!("Done in {:.1}s -> {}", t0.elapsed().as_secs_f32(), log_path.display());
}
