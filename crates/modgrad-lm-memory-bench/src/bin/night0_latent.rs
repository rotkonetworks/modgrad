//! Night-0 (ctm-lm.md §11): does latent distillation write facts into a
//! learned bank at all? One night, 30 facts, recall with memory off.
//!   cargo run --release -p modgrad-lm-memory-bench --bin night0_latent
//!
//! PRE-REGISTERED (written before the first run, 2026-10-15):
//! - Model SmolLM2-360M, frozen. Read: `MemoryAdapter::from_heads` (block 23
//!   heads 9/12/14/4, after block 22, null 0), frozen. Bank: 64 rows in the
//!   read's normalised space, initialised from layer-22 token states of
//!   DISTRACTORS[..15] (no facts). Only the bank trains.
//! - Teacher: the frozen model with "{statement}\n" before the cue. Student:
//!   filler (none, 1 or 2 sentences of DISTRACTORS[15..]) then the cue, bank
//!   read on. Loss: standardised MSE at the output of block 27 (statistics
//!   from CALIBRATION) + KL on the cue rows, weights 1 and 1.
//! - Training: 600 steps × batch 8 (cue × filler items drawn uniformly), Adam
//!   3e-3 on the bank rows. Fixed after a 20-step timing run (1.0 s/step;
//!   its evaluation was at chance and not used to choose anything).
//! - Cues (training only): the prefix cue ("Erik is allergic to") and the
//!   model's own self-checked questions from `rehearse` ("Q: …\nA:"). A cue
//!   is kept only if the teacher's argmax after it is a prefix of the
//!   episode's last anchor (§11.1). Asserted at runtime: no training cue equals
//!   an evaluation question.
//! - Trained facts: `fact_set_large(0)` items i % 15 < 5 (30). Untrained
//!   control: items 5 ≤ i % 15 < 10 (30 other people, same templates).
//! - Evaluation, memory off (no episode in context), 4-way (chance 25%):
//!   PARAPHRASE = "Q: {f.question}\nA:" (the bench question; never trained);
//!   CUE = the prefix cue. Arms: NONE (no read), INIT (bank before training),
//!   TRAINED, TEXT (statement in context, ceiling). 3 seeds (bank init draw,
//!   filler draw, batch order).
//! - Rule (E6 style): a gain counts if mean over seeds > threshold AND > 2×
//!   pooled std. Outcomes:
//!   * TRAINED − INIT on CUE ≥ 30 points and on PARAPHRASE ≥ 15 → WRITES AND TRANSFERS;
//!   * CUE ≥ 30 but PARAPHRASE < 15 → WRITES, READ DOESN'T TRANSFER (the bank
//!     holds the fact; the frozen query doesn't generalise → next arm trains Wq/Wk/null);
//!   * CUE < 30 → DOESN'T WRITE.
//!   Specificity: TRAINED − NONE on the untrained control (PARAPHRASE and
//!   CUE) within ±10 points, else TEMPLATE PRIOR.
//! - EXPLORATORY (added after seed 0 showed +0.94 nats calibration NLL drift;
//!   not part of the pre-registration): NIGHT0_REPLAY=1 mixes in replay items,
//!   the filler sentences with the frozen model itself as teacher (empty
//!   context), so the bank learns to stay silent off-cue (§9.3 replay);
//!   NIGHT0_W_LATENT / NIGHT0_W_KL override the loss weights.
//! - Also reported: mean NLL drift on CALIBRATION with the bank on (TRAINED
//!   vs NONE), and `e` (§11.2: latent error, KL off) on the PARAPHRASE cue for
//!   trained and control facts, INIT vs TRAINED.
//!
//! RESULT 2026-10-15 (pre-registered run, 3 seeds, benchmarks/night0_latent):
//!   PARAPHRASE: NONE 30.0, INIT 30.0, TRAINED 44.4, TEXT 93.3 → +14.4 (pooled std 1.4)
//!   CUE:        NONE 30.0, INIT 33.3, TRAINED 60.0, TEXT 100.0 → +26.7 (pooled std 2.4)
//!   control TRAINED − NONE: paraphrase +1.1, cue +0.0 → SPECIFIC
//!   calibration NLL drift +0.77 ± 0.19 nats; e trained 0.733 → 0.863, control 0.746 → 0.885
//!   → DOESN'T WRITE by the pre-registered thresholds (cue +26.7 < 30), with
//!   both gains far above seed noise and the control flat: the bank holds
//!   specific facts, below threshold. The bank damages generic text, and `e`
//!   rises equally on trained and control facts: the read adds a shift on
//!   every token; the latent match didn't improve.
//!   Gradient balance (NIGHT0_GRADNORM=1, 24 items, initial bank): bank
//!   gradient norm at unit weight latent 0.072, KL 0.267 (ratio 0.27): the
//!   latent term was on, at about a quarter of the KL's pull.
//!
//! EXPLORATORY run 1 (stated before running): NIGHT0_REPLAY=1,
//! NIGHT0_W_LATENT=3 (gradients balanced), 1 seed. Counts as fixing the damage
//! if calibration NLL drift is within ±0.05 nats and `e` on control facts no
//! longer rises, while the cue/paraphrase gains stay within seed noise of
//! +27/+14. Drift gone but gains gone → the frozen read can't be silent
//! off-cue and recall on-cue; the next arm trains the null bias and Wq.
//! RESULT (1 seed): paraphrase INIT 30.0 → 40.0 (+10.0), cue 33.3 → 46.7
//! (+13.3); control −3.3/−3.3; NLL drift +0.040 (fixed); e trained
//! 0.734 → 0.698, control 0.746 → 0.715 (falls, but equally on both: not
//! fact-specific). Drift fixed, gains halved (cue +13 vs +27, outside seed
//! noise) → with a frozen read, silence off-cue and recall on-cue trade off.
//! Next arm: train the null bias and Wq/Wk with the bank.

use std::sync::Arc;
use std::time::Instant;

use modgrad_compute::neuron::SimpleRng;
use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory_bench::bench::{fact_set_large, Fact, CALIBRATION, DISTRACTORS};
use modgrad_lm_memory::distill::{student_grads, student_input, student_loss, teacher, DistillConfig, StudentInput, Target};
use modgrad_lm_memory::keys::LayerStats;
use modgrad_lm_memory::rehearse::{prefix_cue, rehearse};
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
fn cues(lm: &FrozenLm, f: &Fact, cfg: &DistillConfig) -> Vec<(String, Arc<Target>)> {
    let ctx = lm.encode(&format!("{}\n", f.statement));
    let anchor = last_anchor(&f.statement);
    let mut texts = vec![prefix_cue(&f.statement).expect("prefix cue")];
    for qa in rehearse(lm, &f.statement).qas { texts.push(format!("Q: {}\nA:", qa.question)); }
    let vocab = lm.model.config.vocab_size.get();
    let mut out = Vec::new();
    for t in texts {
        assert!(!t.to_lowercase().contains(&f.question.to_lowercase()), "training cue equals the evaluation question: {t}");
        let tg = teacher(&lm.model, &ctx, &lm.encode(&t), &cfg.latent);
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

fn main() {
    let name = "HuggingFaceTB/SmolLM2-360M";
    let snap = hf_cache_snapshot(name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let model = load_hf_llama_family(&snap, 1024, None).unwrap();
    let lm = FrozenLm { model, tok, name: name.into() };
    let d = lm.model.config.model_dim.get();
    let steps: usize = std::env::var("NIGHT0_STEPS").ok().and_then(|s| s.parse().ok()).unwrap_or(600);
    let seeds: u64 = std::env::var("NIGHT0_SEEDS").ok().and_then(|s| s.parse().ok()).unwrap_or(3);

    let all = fact_set_large(0);
    let trained: Vec<Fact> = all.iter().enumerate().filter(|(i, _)| i % 15 < 5).map(|(_, f)| f.clone()).collect();
    let control: Vec<Fact> = all.iter().enumerate().filter(|(i, _)| (5..10).contains(&(i % 15))).map(|(_, f)| f.clone()).collect();

    let calib: Vec<f32> = CALIBRATION.iter().flat_map(|t| lm.token_hidden(&lm.encode(t), LATENT)).collect();
    let env_f = |k: &str, v: f32| std::env::var(k).ok().and_then(|s| s.parse().ok()).unwrap_or(v);
    let replay = std::env::var("NIGHT0_REPLAY").is_ok_and(|v| v == "1");
    let cfg = DistillConfig { latent: LayerStats::from_rows(LATENT, &calib, d), w_latent: env_f("NIGHT0_W_LATENT", 1.0), w_kl: env_f("NIGHT0_W_KL", 1.0) };
    let ad = MemoryAdapter::from_heads(&lm.model, L, &HEADS, 0.0);
    let pool: Vec<f32> = DISTRACTORS[..15].iter()
        .flat_map(|t| lm.token_hidden(&lm.encode(t), L).chunks(d).flat_map(|r| ad.normalise(r)).collect::<Vec<_>>()).collect();
    let fillers: Vec<&str> = DISTRACTORS[15..].to_vec();

    let t0 = Instant::now();
    let fact_cues: Vec<Vec<(String, Arc<Target>)>> = trained.iter().map(|f| cues(&lm, f, &cfg)).collect();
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
        for c in fact_cues.iter().flatten() {
            let cue = lm.encode(&c.0);
            for k in 0..3 {
                let fill: String = (0..k).map(|_| format!("{} ", fillers[rng.below(fillers.len())])).collect::<String>();
                let ftoks = if k == 0 { Vec::new() } else { lm.encode(&format!("{}\n", fill.trim_end())) };
                items.push(Item { input: student_input(&lm.model, L, &ftoks, &cue), target: c.1.clone() });
            }
        }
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
        let t1 = Instant::now();
        for step in 0..steps {
            let mut g = vec![0.0f32; bank.len()];
            let (mut lat, mut kl) = (0.0, 0.0);
            for _ in 0..BATCH {
                let it = &items[rng.below(items.len())];
                let (p, _, db) = student_grads(&lm.model, &ad, &bank, &it.input, &it.target, &cfg);
                lat += p.latent; kl += p.kl;
                for (a, x) in g.iter_mut().zip(&db) { *a += x / BATCH as f32; }
            }
            let t = (step + 1) as i32;
            for i in 0..bank.len() {
                m1[i] = 0.9 * m1[i] + 0.1 * g[i];
                m2[i] = 0.999 * m2[i] + 0.001 * g[i] * g[i];
                bank[i] -= LR * (m1[i] / (1.0 - 0.9f32.powi(t))) / ((m2[i] / (1.0 - 0.999f32.powi(t))).sqrt() + 1e-8);
            }
            if step % 50 == 0 || step + 1 == steps {
                eprintln!("seed {seed} step {step}: latent {:.3} kl {:.3} ({:.2}s/step)", lat / BATCH as f32, kl / BATCH as f32,
                    t1.elapsed().as_secs_f32() / (step + 1) as f32);
            }
        }
        let on = |b: &[f32]| with_bank(&ad, Some(b));
        let (bi, bt) = (on(&init), on(&bank));
        let r = [four_way(&lm, &trained, &para, &|_| bi.clone()), four_way(&lm, &trained, &cue_p, &|_| bi.clone()),
                 four_way(&lm, &trained, &para, &|_| bt.clone()), four_way(&lm, &trained, &cue_p, &|_| bt.clone()),
                 four_way(&lm, &control, &para, &|_| bt.clone()), four_way(&lm, &control, &cue_p, &|_| bt.clone()),
                 calib_nll(&lm, &bt) - nll_none,
                 latent_error(&lm, &ad, &init, &trained, &cfg), latent_error(&lm, &ad, &bank, &trained, &cfg),
                 latent_error(&lm, &ad, &init, &control, &cfg), latent_error(&lm, &ad, &bank, &control, &cfg)];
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
    println!("{name}, {} trained facts, {n} seeds, {steps} steps × {BATCH}, {n_cues} cues, w_latent {} w_kl {}, replay {replay}", trained.len(), cfg.w_latent, cfg.w_kl);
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
