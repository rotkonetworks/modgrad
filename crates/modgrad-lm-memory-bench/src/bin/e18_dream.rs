//! E18 (ctm-lm.md §13 step 2, dreams): do memories consolidate from the
//! model's own moments as well as from text? Night-0's harness (a learned
//! 64-row bank, frozen read after block 22, latent + KL distillation, cues
//! checked against the teacher, replay), run twice with one change: the
//! teacher. TEXT: the frozen model with the fact's statement in context (as
//! night-0). MOMENT: the frozen model reading the fact's stored moment
//! (states after block 22, taken under "On Monday, at home.") through E11's
//! trained K/V read; no text.
//!   E18_TEACHER=text|moment cargo run --release -p modgrad-lm-memory-bench --bin e18_dream
//!
//! PRE-REGISTERED (written 2026-10-18, before either run):
//! - SmolLM2-360M bf16 (E11's read was trained on it). Facts, control facts,
//!   cues, bank, read, 600 steps × 8, 3 seeds as night-0; replay on and
//!   w_latent 3 (night-0's exploratory setting that kept drift in bounds).
//! - Metrics as night-0: memory-off 4-way recall on the trained cue and the
//!   never-trained paraphrase question, TRAINED − INIT; untrained control
//!   facts; calibration NLL drift.
//! - CONSOLIDATES FROM MOMENTS if MOMENT's mean gains on CUE and on
//!   PARAPHRASE are each ≥ 0.75 × TEXT's, and both arms' drift is within
//!   ±0.05. Prediction: ratio 0.9–1.0 (E11: the moment teacher answers like
//!   the text one).
//! - Night-0 (f32, text teacher, replay, w_latent 3, 1 seed) got cue +13.3,
//!   paraphrase +10.0, drift +0.040: TEXT here should land near that.
//!
//! RESULT (2026-10-18, 3 seeds each): CONSOLIDATES FROM MOMENTS: NO, by
//! 0.01. TEXT: cue +21.1 (std 5.9), paraphrase +12.2 (1.4), control −5.6 /
//! −4.4, drift +0.029, 46 cues. MOMENT: cue +15.6 (3.6), paraphrase +14.4
//! (3.6), control −3.3 / +3.3, drift +0.021, 28 cues (only 14 prefix cues
//! pass the moment teacher's anchor check vs 30). Ratios: cue 0.74, para-
//! phrase 1.18. With fewer cues the moment night writes less cue-specific
//! and more transferable memory. Neither reaches night-0's "writes" bar.
//!
//! PRE-REGISTERED E19 (2026-10-18, before running; E18_TRAIN_READ=1):
//! night-0's stated next arm. The read trains with the bank (Wq / Wk / Wv /
//! Wo / null bias, Adam 5e-4; bank Adam 3e-3 as before), both teachers,
//! otherwise E18. INIT is the untrained read and initial bank; TRAINED both
//! trained. Bar: night-0's — WRITES if cue ≥ +30 and paraphrase ≥ +15 (and
//! > 2× pooled std), SPECIFIC if control within ±10, drift within ±0.05.
//! Prediction: TEXT writes (cue ≈ +35, paraphrase ≈ +18); MOMENT within 0.75
//! of TEXT on both, as E18's ratio suggested once cues aren't the limit.
//!
//! RESULT E19 (2026-10-18, 3 seeds each): the night writes. TEXT + trained
//! read: cue +34.4 (std 2.7), paraphrase +26.7 (4.7), control +3.3 / +5.6,
//! drift +0.015 → WRITES AND TRANSFERS; SPECIFIC (first night past night-0's
//! bar). MOMENT + trained read: cue +24.4 (1.4), paraphrase +25.6 (1.4),
//! control +6.7 / +5.6, drift −0.004 → DOESN'T WRITE (cue < 30); ratios to
//! TEXT cue 0.71, paraphrase 0.96. The moment teacher again trains on 28
//! cues vs 46. Prediction: TEXT right (cue ≈ 35), paraphrase better than
//! predicted; MOMENT within 0.75 held for paraphrase only.

use std::sync::Arc;
use std::time::Instant;

use modgrad_compute::neuron::SimpleRng;
use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory_bench::bench::{fact_set_large, Fact, CALIBRATION, DISTRACTORS};
use modgrad_lm_memory::distill::{student_grads, student_input, student_loss, teacher, teacher_prefix, DistillConfig, StudentInput, Target};
use modgrad_lm_memory::keys::LayerStats;
use modgrad_lm_memory::rehearse::{prefix_cue, rehearse};
use modgrad_lm_memory::distill::{student_nll_grads, student_sample};
use modgrad_training::mixture::MixtureSampler;
use modgrad_training::rl_weights::maxrl_weights;
use modgrad_lm_memory::kv_read::MomentKvRead;
use modgrad_lm_memory::moments::capture_session;
use modgrad_lm_memory::{FrozenLm, LmInputs, MemoryAdapter};

const L: usize = 22;
const HEADS: [usize; 4] = [9, 12, 14, 4];
const LATENT: usize = 27;
const M: usize = 64;
const BATCH: usize = 8;
const LR: f32 = 3e-3;

struct Item { input: StudentInput, target: Arc<Target> }

fn last_anchor(s: &str) -> String {
    s.split(|c: char| !c.is_alphanumeric()).filter(|w| w.len() >= 3).last().unwrap().to_lowercase()
}

/// Cues for one fact that pass the teacher check, with their targets.
/// The teacher for one fact and cue: the statement in context (TEXT) or its
/// moment through the K/V read (MOMENT).
fn teach(lm: &FrozenLm, f: &Fact, cue: &[u32], cfg: &DistillConfig, read: Option<&MomentKvRead>) -> Target {
    match read {
        None => teacher(&lm.model, &lm.encode(&format!("{}\n", f.statement)), cue, &cfg.latent),
        Some(r) => {
            let m = capture_session(lm, L, "On Monday, at home.", &[f.statement.clone()]).remove(0);
            teacher_prefix(&lm.model, &r.prepare(&m.rows), cue, &cfg.latent)
        }
    }
}

fn cues(lm: &FrozenLm, f: &Fact, cfg: &DistillConfig, read: Option<&MomentKvRead>) -> Vec<(String, Arc<Target>)> {
    let ctx = lm.encode(&format!("{}\n", f.statement));
    let anchor = last_anchor(&f.statement);
    let mut texts = vec![prefix_cue(&f.statement).expect("prefix cue")];
    for qa in rehearse(lm, &f.statement).qas { texts.push(format!("Q: {}\nA:", qa.question)); }
    let vocab = lm.model.config.vocab_size.get();
    let mut out = Vec::new();
    for t in texts {
        assert!(!t.to_lowercase().contains(&f.question.to_lowercase()), "training cue equals the evaluation question: {t}");
        let _ = &ctx;
        let tg = teach(lm, f, &lm.encode(&t), cfg, read);
        let last = &tg.logp[(tg.cue_len - 1) * vocab..];
        let arg = (0..vocab).max_by(|&a, &b| last[a].total_cmp(&last[b])).unwrap() as u32;
        let w = lm.tok.decode(&[arg]).unwrap_or_default().trim().to_lowercase();
        if !w.is_empty() && anchor.starts_with(&w) { out.push((t, Arc::new(tg))); }
    }
    out
}

fn with_bank(ad: &MemoryAdapter, bank: Option<&[f32]>) -> LmInputs {
    match bank {
        Some(b) => LmInputs { adapter: Some(Arc::new((ad.clone(), ad.prepare_rows(b)))), ..Default::default() },
        None => LmInputs::default(),
    }
}

/// 4-way accuracy (candidates[0] is right) of `prompt(f)` over `facts`.
fn four_way(lm: &FrozenLm, facts: &[Fact], prompt: &dyn Fn(&Fact) -> String, inp: &dyn Fn(&Fact) -> LmInputs) -> f32 {
    let mut ok = 0;
    for f in facts {
        let conts: Vec<Vec<u32>> = f.candidates.iter().map(|c| lm.encode(&format!(" {c}"))).collect();
        let s = lm.score(&lm.encode(&prompt(f)), &conts, &inp(f));
        ok += ((0..s.len()).max_by(|&a, &b| s[a].total_cmp(&s[b])).unwrap() == 0) as usize;
    }
    ok as f32 / facts.len() as f32
}

/// Mean per-token NLL of the calibration texts.
fn calib_nll(lm: &FrozenLm, inp: &LmInputs) -> f32 {
    let mut s = 0.0;
    for t in CALIBRATION {
        let toks = lm.encode(t);
        s -= lm.score(&toks[..1], &[toks[1..].to_vec()], inp)[0];
    }
    s / CALIBRATION.len() as f32
}

/// Mean latent error `e` on the paraphrase cue (teacher has the statement).
fn latent_error(lm: &FrozenLm, ad: &MemoryAdapter, bank: &[f32], facts: &[Fact], cfg: &DistillConfig) -> f32 {
    let e_cfg = DistillConfig { w_latent: 1.0, w_kl: 0.0, ..cfg.clone() };
    let mut s = 0.0;
    for f in facts {
        let cue = lm.encode(&format!("Q: {}\nA:", f.question));
        let tg = teacher(&lm.model, &lm.encode(&format!("{}\n", f.statement)), &cue, &cfg.latent);
        s += student_loss(&lm.model, ad, bank, &student_input(&lm.model, L, &[], &cue), &tg, &e_cfg).latent;
    }
    s / facts.len() as f32
}

fn mean_std(v: &[f32]) -> (f32, f32) {
    let m = v.iter().sum::<f32>() / v.len() as f32;
    (m, (v.iter().map(|x| (x - m).powi(2)).sum::<f32>() / (v.len() - 1).max(1) as f32).sqrt())
}

fn gain(a: &[f32], b: &[f32]) -> (f32, f32) {
    let d: Vec<f32> = a.iter().zip(b).map(|(x, y)| x - y).collect();
    let (sa, sb) = (mean_std(a).1, mean_std(b).1);
    (mean_std(&d).0, ((sa * sa + sb * sb) / 2.0).sqrt())
}

/// E20 (docs/design/dream-unified.md): which night. Unset = E19 exactly.
#[derive(Clone, Copy, PartialEq)]
enum Arm { Uni, Staged }

/// E20 dreams: completions sampled per cue, and the longest completion.
const DREAM_N: usize = 8;
const DREAM_MAX_NEW: usize = 6;

/// Items per update from (S1 teacher cues, S2 replay, D dreams) for `arm`
/// at update `step` of `steps`.
fn e20_fractions(arm: Arm, step: usize, steps: usize) -> [f64; 3] {
    match arm {
        Arm::Uni => [0.375, 0.375, 0.25],
        Arm::Staged => if step < steps * 3 / 4 { [0.5, 0.5, 0.0] } else { [0.0, 0.0, 1.0] },
    }
}

/// Whether `anchor` appears as a whole word in `text`.
fn has_word(text: &str, anchor: &str) -> bool {
    text.to_lowercase().split(|c: char| !c.is_alphanumeric()).any(|w| w == anchor)
}

fn main() {
    let name = "HuggingFaceTB/SmolLM2-360M";
    let snap = hf_cache_snapshot(name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let model = load_hf_llama_family_bf16(&snap, 1024, None).unwrap();
    let lm = FrozenLm { model, tok, name: name.into() };
    let d = lm.model.config.model_dim.get();
    let steps: usize = std::env::var("NIGHT0_STEPS").ok().and_then(|s| s.parse().ok()).unwrap_or(600);
    let seeds: u64 = std::env::var("NIGHT0_SEEDS").ok().and_then(|s| s.parse().ok()).unwrap_or(3);

    let all = fact_set_large(0);
    let trained: Vec<Fact> = all.iter().enumerate().filter(|(i, _)| i % 15 < 5).map(|(_, f)| f.clone()).collect();
    let control: Vec<Fact> = all.iter().enumerate().filter(|(i, _)| (5..10).contains(&(i % 15))).map(|(_, f)| f.clone()).collect();

    let calib: Vec<f32> = CALIBRATION.iter().flat_map(|t| lm.token_hidden(&lm.encode(t), LATENT)).collect();
    let env_f = |k: &str, v: f32| std::env::var(k).ok().and_then(|s| s.parse().ok()).unwrap_or(v);
    let replay = true;
    let cfg = DistillConfig { latent: LayerStats::from_rows(LATENT, &calib, d), w_latent: 3.0, w_kl: 1.0 };
    let _ = env_f;
    let mode = std::env::var("E18_TEACHER").unwrap_or_else(|_| "text".into());
    let read: Option<MomentKvRead> = (mode == "moment").then(|| bincode::deserialize::<(String, MomentKvRead)>(
        &std::fs::read("benchmarks/e11_kv_read/read_seed0.bin").expect("E11 read")).expect("decode").1);
    eprintln!("E18 teacher: {mode}");
    let ad = MemoryAdapter::from_heads(&lm.model, L, &HEADS, 0.0);
    let pool: Vec<f32> = DISTRACTORS[..15].iter()
        .flat_map(|t| lm.token_hidden(&lm.encode(t), L).chunks(d).flat_map(|r| ad.normalise(r)).collect::<Vec<_>>()).collect();
    let fillers: Vec<&str> = DISTRACTORS[15..].to_vec();

    let t0 = Instant::now();
    let fact_cues: Vec<Vec<(String, Arc<Target>)>> = trained.iter().map(|f| cues(&lm, f, &cfg, read.as_ref())).collect();
    let n_cues: usize = fact_cues.iter().map(|c| c.len()).sum();
    let n_prefix = fact_cues.iter().filter(|c| c.first().is_some_and(|(t, _)| !t.starts_with("Q:"))).count();
    eprintln!("cues: {n_cues} kept over {} facts ({n_prefix} prefix cues pass the teacher check) in {:.0}s", trained.len(), t0.elapsed().as_secs_f32());
    for (f, c) in trained.iter().zip(&fact_cues).take(4) { eprintln!("  {} → {:?}", f.statement, c.iter().map(|x| &x.0).collect::<Vec<_>>()); }

    let none = LmInputs::default();
    let text = |f: &Fact| LmInputs { prefix: lm.encode(&format!("{}\n", f.statement)), ..Default::default() };
    let para = |f: &Fact| format!("Q: {}\nA:", f.question);
    let cue_p = |f: &Fact| prefix_cue(&f.statement).unwrap();
    // Arms that don't depend on the seed.
    let base = [four_way(&lm, &trained, &para, &|_| none.clone()), four_way(&lm, &trained, &cue_p, &|_| none.clone()),
                four_way(&lm, &trained, &para, &text), four_way(&lm, &trained, &cue_p, &text),
                four_way(&lm, &control, &para, &|_| none.clone()), four_way(&lm, &control, &cue_p, &|_| none.clone())];
    let nll_none = calib_nll(&lm, &none);
    eprintln!("NONE para {:.1} cue {:.1} | TEXT para {:.1} cue {:.1} | control NONE para {:.1} cue {:.1} | calib NLL {nll_none:.3}",
        base[0] * 100.0, base[1] * 100.0, base[2] * 100.0, base[3] * 100.0, base[4] * 100.0, base[5] * 100.0);

    // per seed: [init para, init cue, trained para, trained cue, ctrl para, ctrl cue, nll, e_init_tr, e_tr_tr, e_init_ctrl, e_tr_ctrl]
    let mut rows: Vec<[f32; 11]> = Vec::new();
    for seed in 0..seeds {
        let mut rng = SimpleRng::new(1000 + seed);
        let n_pool = pool.len() / d;
        let mut bank: Vec<f32> = (0..M).flat_map(|_| { let j = rng.below(n_pool); pool[j * d..(j + 1) * d].to_vec() }).collect();
        let init = bank.clone();
        let mut items: Vec<Item> = Vec::new();
        let e20_arm = match std::env::var("E20_ARM").as_deref() {
            Ok("uni") => Some(Arm::Uni), Ok("staged") => Some(Arm::Staged), Ok("e19r") | Err(_) => None,
            Ok(o) => panic!("E20_ARM={o}: expected uni, staged or e19r"),
        };
        assert!(e20_arm.is_none() || (replay && std::env::var("E18_TRAIN_READ").is_ok_and(|v| v == "1")), "E20 arms extend E19 (replay on, E18_TRAIN_READ=1)");
        for c in fact_cues.iter().flatten() {
            let cue = lm.encode(&c.0);
            for k in 0..3 {
                let fill: String = (0..k).map(|_| format!("{} ", fillers[rng.below(fillers.len())])).collect::<String>();
                let ftoks = if k == 0 { Vec::new() } else { lm.encode(&format!("{}\n", fill.trim_end())) };
                items.push(Item { input: student_input(&lm.model, L, &ftoks, &cue), target: c.1.clone() });
            }
        }
        let n_fact_items = items.len();
        if replay {
            // As many replay items as fact items, so off-cue silence weighs as much as recall.
            let n_fact = items.len();
            let rep: Vec<Item> = fillers.iter().map(|t| {
                let toks = lm.encode(t);
                Item { input: student_input(&lm.model, L, &[], &toks), target: Arc::new(teacher(&lm.model, &[], &toks, &cfg.latent)) }
            }).collect();
            for k in 0..n_fact { let r = &rep[k % rep.len()]; items.push(Item { input: r.input.clone(), target: r.target.clone() }); }
        }
        if std::env::var("NIGHT0_GRADNORM").is_ok_and(|v| v == "1") {
            // Size of each loss term's bank gradient at unit weight, on 24 items.
            let norm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
            let (mut nl, mut nk) = (Vec::new(), Vec::new());
            for it in items.iter().step_by((items.len() / 24).max(1)).take(24) {
                let lat = DistillConfig { w_latent: 1.0, w_kl: 0.0, ..cfg.clone() };
                let kl = DistillConfig { w_latent: 0.0, w_kl: 1.0, ..cfg.clone() };
                nl.push(norm(&student_grads(&lm.model, &ad, &bank, &it.input, &it.target, &lat).2));
                nk.push(norm(&student_grads(&lm.model, &ad, &bank, &it.input, &it.target, &kl).2));
            }
            let (ml, mk) = (mean_std(&nl).0, mean_std(&nk).0);
            println!("bank gradient norm at unit weight: latent {ml:.3e}, KL {mk:.3e}, ratio latent/KL {:.4}", ml / mk);
            return;
        }
        let (mut m1, mut m2) = (vec![0.0f32; bank.len()], vec![0.0f32; bank.len()]);
        let train_read = std::env::var("E18_TRAIN_READ").is_ok_and(|v| v == "1");
        let mut ad_s = ad.clone();
        let mut opt = modgrad_lm_memory::AdapterAdam::new(&ad_s, 5e-4);
        let t1 = Instant::now();
        let mut sampler = MixtureSampler::new(3, BATCH as f64);
        let mut drng = SimpleRng::new(5000 + seed);
        let newline: Vec<u32> = lm.encode("\n");
        let mut dream_log: Vec<(usize, f32)> = Vec::new();
        let mut dream_correct: Vec<std::collections::BTreeSet<String>> = vec![Default::default(); trained.len()];
        let mut dream_nll = 0.0f32;
        for step in 0..steps {
            let mut g = vec![0.0f32; bank.len()];
            let mut gread: Option<modgrad_lm_memory::adapter::AdapterGrads> = None;
            let (mut lat, mut kl) = (0.0, 0.0);
            // Static items for this update. Unset E20_ARM draws exactly as E19
            // did (the same rng calls in the same order).
            let (picks, n_dream): (Vec<usize>, usize) = match e20_arm {
                None => ((0..BATCH).map(|_| rng.below(items.len())).collect(), 0),
                Some(arm) => {
                    let c = sampler.counts(&e20_fractions(arm, step, steps), &[1.0, 1.0, 1.0]);
                    let n_rep = items.len() - n_fact_items;
                    let mut p: Vec<usize> = (0..c[0]).map(|_| rng.below(n_fact_items)).collect();
                    p.extend((0..c[1]).map(|_| n_fact_items + rng.below(n_rep)));
                    (p, c[2])
                }
            };
            assert_eq!(picks.len() + n_dream, BATCH, "mixture must fill the batch");
            for _ in 0..n_dream {
                // One dream: a trained fact's cue, DREAM_N attempts from the
                // current student, MaxRL weights on anchor matches.
                let fi = drng.below(trained.len());
                let fc = &fact_cues[fi];
                if fc.is_empty() { continue; }
                let cue = lm.encode(&fc[drng.below(fc.len())].0);
                let anchor = last_anchor(&trained[fi].statement);
                let comps: Vec<Vec<u32>> = (0..DREAM_N).map(|_| student_sample(&lm.model, &ad_s, &bank, &[], &cue, DREAM_MAX_NEW, &newline, 1.0, &mut drng)).collect();
                let texts: Vec<String> = comps.iter().map(|c| lm.tok.decode(c).unwrap_or_default()).collect();
                let rewards: Vec<f32> = texts.iter().map(|t| has_word(t, &anchor) as u8 as f32).collect();
                let w = maxrl_weights(&rewards).expect("binary rewards");
                let p_hat = rewards.iter().sum::<f32>() / DREAM_N as f32;
                dream_log.push((fi, p_hat));
                for ((comp, &wi), t) in comps.iter().zip(&w).zip(&texts) {
                    if wi == 0.0 || comp.is_empty() { continue; }
                    dream_correct[fi].insert(t.trim().to_lowercase());
                    let full: Vec<u32> = cue.iter().chain(comp).copied().collect();
                    let inp = student_input(&lm.model, L, &[], &full);
                    // Item loss = (1/N) Σ A_i · mean-token NLL_i: the MaxRL estimator, token-mean per completion.
                    let (nll, ga, db) = student_nll_grads(&lm.model, &ad_s, &bank, &inp, comp, wi, (DREAM_N * comp.len()) as f32);
                    dream_nll += nll;
                    for (a, x) in g.iter_mut().zip(&db) { *a += x / BATCH as f32; }
                    if train_read { match &mut gread { Some(acc) => acc.add(&ga), None => gread = Some(ga) } }
                }
            }
            for &k in &picks {
                let it = &items[k];
                let (p, ga, db) = student_grads(&lm.model, &ad_s, &bank, &it.input, &it.target, &cfg);
                lat += p.latent; kl += p.kl;
                for (a, x) in g.iter_mut().zip(&db) { *a += x / BATCH as f32; }
                if train_read { match &mut gread { Some(acc) => acc.add(&ga), None => gread = Some(ga) } }
            }
            if let Some(mut gr) = gread.take() { gr.scale(1.0 / BATCH as f32); opt.step(&mut ad_s, &gr); }
            let t = (step + 1) as i32;
            for i in 0..bank.len() {
                m1[i] = 0.9 * m1[i] + 0.1 * g[i];
                m2[i] = 0.999 * m2[i] + 0.001 * g[i] * g[i];
                bank[i] -= LR * (m1[i] / (1.0 - 0.9f32.powi(t))) / ((m2[i] / (1.0 - 0.999f32.powi(t))).sqrt() + 1e-8);
            }
            if step % 50 == 0 || step + 1 == steps {
                eprintln!("seed {seed} step {step}: latent {:.3} kl {:.3} ({:.2}s/step)", lat / BATCH as f32, kl / BATCH as f32,
                    t1.elapsed().as_secs_f32() / (step + 1) as f32);
                if e20_arm.is_some() && !dream_log.is_empty() {
                    let mut per: Vec<Vec<f32>> = vec![Vec::new(); trained.len()];
                    for &(fi, p) in &dream_log { per[fi].push(p); }
                    let seen: Vec<f32> = per.iter().filter(|v| !v.is_empty()).map(|v| v.iter().sum::<f32>() / v.len() as f32).collect();
                    let zero = seen.iter().filter(|&&p| p == 0.0).count();
                    let distinct: usize = dream_correct.iter().map(|s| s.len()).sum();
                    eprintln!("seed {seed} step {step} dreams: {} attempts-sets, mean p̂ {:.3}, facts with p̂=0 {}/{}, distinct correct completions {} ({:.2}/fact), weighted NLL {:.3}",
                        dream_log.len(), seen.iter().sum::<f32>() / seen.len().max(1) as f32, zero, seen.len(), distinct, distinct as f32 / trained.len() as f32, dream_nll);
                    dream_log.clear();
                    dream_nll = 0.0;
                }
            }
        }
        let (bi, bt) = (with_bank(&ad, Some(&init)), with_bank(&ad_s, Some(&bank)));
        let r = [four_way(&lm, &trained, &para, &|_| bi.clone()), four_way(&lm, &trained, &cue_p, &|_| bi.clone()),
                 four_way(&lm, &trained, &para, &|_| bt.clone()), four_way(&lm, &trained, &cue_p, &|_| bt.clone()),
                 four_way(&lm, &control, &para, &|_| bt.clone()), four_way(&lm, &control, &cue_p, &|_| bt.clone()),
                 calib_nll(&lm, &bt) - nll_none,
                 latent_error(&lm, &ad, &init, &trained, &cfg), latent_error(&lm, &ad_s, &bank, &trained, &cfg),
                 latent_error(&lm, &ad, &init, &control, &cfg), latent_error(&lm, &ad_s, &bank, &control, &cfg)];
        eprintln!("seed {seed}: INIT para {:.1} cue {:.1} | TRAINED para {:.1} cue {:.1} | control TRAINED para {:.1} cue {:.1} | NLL drift {:+.4} | e trained {:.3}→{:.3} control {:.3}→{:.3}",
            r[0] * 100.0, r[1] * 100.0, r[2] * 100.0, r[3] * 100.0, r[4] * 100.0, r[5] * 100.0, r[6], r[7], r[8], r[9], r[10]);
        rows.push(r);
    }
    let col = |i: usize| rows.iter().map(|r| r[i]).collect::<Vec<f32>>();
    let (g_cue, s_cue) = gain(&col(3), &col(1));
    let (g_para, s_para) = gain(&col(2), &col(0));
    let n = rows.len();
    let ctrl_para = mean_std(&col(4)).0 - base[4];
    let ctrl_cue = mean_std(&col(5)).0 - base[5];
    println!("E18 teacher {mode}{} | {name}, {} trained facts, {n} seeds, {steps} steps × {BATCH}, {n_cues} cues, w_latent {} w_kl {}, replay {replay}", if std::env::var("E18_TRAIN_READ").is_ok_and(|v| v == "1") { " + read trained (E19)" } else { "" }, trained.len(), cfg.w_latent, cfg.w_kl);
    println!("PARAPHRASE: NONE {:.1} INIT {:.1} TRAINED {:.1} TEXT {:.1} → gain {:+.1} (pooled std {:.1})",
        base[0] * 100.0, mean_std(&col(0)).0 * 100.0, mean_std(&col(2)).0 * 100.0, base[2] * 100.0, g_para * 100.0, s_para * 100.0);
    println!("CUE:        NONE {:.1} INIT {:.1} TRAINED {:.1} TEXT {:.1} → gain {:+.1} (pooled std {:.1})",
        base[1] * 100.0, mean_std(&col(1)).0 * 100.0, mean_std(&col(3)).0 * 100.0, base[3] * 100.0, g_cue * 100.0, s_cue * 100.0);
    println!("control (untrained facts), TRAINED − NONE: paraphrase {:+.1}, cue {:+.1}", ctrl_para * 100.0, ctrl_cue * 100.0);
    println!("calibration NLL drift {:+.4} ± {:.4}; e trained {:.3} → {:.3}, control {:.3} → {:.3}",
        mean_std(&col(6)).0, mean_std(&col(6)).1, mean_std(&col(7)).0, mean_std(&col(8)).0, mean_std(&col(9)).0, mean_std(&col(10)).0);
    let counts = |g: f32, s: f32, th: f32| g > th && g > 2.0 * s;
    let verdict = if !counts(g_cue, s_cue, 0.30) { "DOESN'T WRITE" }
        else if counts(g_para, s_para, 0.15) { "WRITES AND TRANSFERS" } else { "WRITES, READ DOESN'T TRANSFER" };
    let spec = if ctrl_para.abs() <= 0.10 && ctrl_cue.abs() <= 0.10 { "SPECIFIC" } else { "TEMPLATE PRIOR" };
    println!("→ {verdict}; {spec}");
}
