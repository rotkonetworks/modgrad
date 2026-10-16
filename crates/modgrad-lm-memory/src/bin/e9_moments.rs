//! E9 (ctm-lm.md §13): can the model remember through its own states of
//! the moment instead of reading notes? A new conversation gets no text at
//! all; the episodes it needs come back as the hidden states the model had
//! when they happened (`moments`), read through a trained `MemoryAdapter`.
//!   cargo run --release -p modgrad-lm-memory --bin e9_moments
//!   E9_STEPS, E9_SEEDS, E9_INDEX=0 (skip the 3B-judged index arm)
//!
//! PRE-REGISTERED (written 2026-10-16, before the first run):
//! - Model SmolLM2-360M, frozen. Read after block 22 (`from_heads`, block-23
//!   heads 9/12/14/4, as night-0); all read parameters train (Wq, Wk, Wv,
//!   Wo, null bias: night-0's frozen read traded silence for recall).
//! - Moments: each conversation ("On <day>, <place>." then its turns) runs
//!   once; a turn's moment is the layer-22 states of the header and the turn
//!   in that live context, plus its NLL (the arousal tag, logged only here).
//! - Teacher: the frozen model with the question's resolved conversations
//!   (as lived: header and every turn, time order) before "Q: …\nA: <gold>".
//!   Student: the same cue in a fresh context, the read over the moments of
//!   the resolved turns, sometimes with 1–6 other turns' moments mixed in
//!   (p = 0.5). Loss: §11 latent (block-27 output, standardised) + KL, both
//!   weight 1. Replay: as many items again of filler with a random set of
//!   moments and the plain model as teacher (silence off-cue).
//! - Training data: `training_timeline` worlds only (relations, values,
//!   roles, names and filler disjoint from E8, tested). 600 steps × batch 8,
//!   Adam 5e-4, 3 seeds. Evaluation: E8 worlds 0–7, untouched.
//! - Arms (no text in the student's context unless named): NONE; TEXT-1
//!   (ORACLE-1 stamped notes, the text bar); LIVE (the teacher's own view);
//!   UNTRAINED-1 (moments of the resolved turns, read before training);
//!   MOMENT-1 (same, trained read); MOMENT-ALL (all 48 turns' moments, no
//!   index); MOMENT-INDEX (the turns `recall_current` picks: lexical
//!   mentions + 3B update judge, as in E8's IDENTITY+UPDATES).
//! - Scoring: E8's calibrated 4-way (no-notes prior), raw beside it.
//! - Verdicts (mean over seeds):
//!   * READS ITS MOMENTS if MOMENT-1 ≥ TEXT-1 − 10 in every category and
//!     MOMENT-1 − UNTRAINED-1 > 20 and > 2× pooled std in ≥ 4 of 6.
//!   * CLOSER THAN TEXT if the latent error to the LIVE teacher on E8 cues,
//!     e(MOMENT-1), is below e(TEXT-1) by > 2× pooled std (the measurable
//!     side of "being back in the moment" rather than reading about it).
//!   * Drift: calibration NLL with the trained read over a random world's
//!     moments within +0.05 nats of none.
//! - Predictions: Current / Previous / Alias / Lure read; When / Where are
//!   weakest (day and place live only in the header rows); CLOSER THAN TEXT
//!   holds (trained toward the live teacher; text isn't); overall partial.

use std::sync::Arc;
use std::time::Instant;

use modgrad_compute::neuron::SimpleRng;
use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::bench::{CALIBRATION, TRAIN_FILLER};
use modgrad_lm_memory::distill::{student_grads, student_input, student_loss, teacher, DistillConfig};
use modgrad_lm_memory::keys::LayerStats;
use modgrad_lm_memory::mentions::LexicalMentions;
use modgrad_lm_memory::moments::{capture_session, Moment};
use modgrad_lm_memory::supersede::{asks_past, LmUpdateJudge};
use modgrad_lm_memory::timeline::{timeline, training_timeline, Kind, Timeline, DAYS, KINDS, PLACES};
use modgrad_lm_memory::{AdapterAdam, Agent, AgentConfig, FrozenLm, LmInputs, MemoryAdapter, ReadPath, Recalled, TextRead};
use modgrad_memory::episode::Stamp;

const L: usize = 22;
const HEADS: [usize; 4] = [9, 12, 14, 4];
const LATENT: usize = 27;
const BATCH: usize = 8;
const LR: f32 = 5e-4;
const N_TRAIN_WORLDS: usize = 160;

const ARMS: [&str; 7] = ["NONE", "TEXT-1", "LIVE", "UNTRAINED-1", "MOMENT-1", "MOMENT-ALL", "MOMENT-INDEX"];

struct World { t: Timeline, moments: Vec<Moment>, /// per session: its header and turn indices
    sessions: Vec<(String, Vec<usize>)> }

fn header(day: usize, place: usize) -> String { format!("On {}, {}.", DAYS[day], PLACES[place]) }

fn world(lm: &FrozenLm, t: Timeline) -> World {
    let n_s = t.turns.iter().map(|x| x.session).max().unwrap() + 1;
    let mut moments: Vec<Option<Moment>> = vec![None; t.turns.len()];
    let mut sessions = Vec::new();
    for s in 0..n_s {
        let idx: Vec<usize> = (0..t.turns.len()).filter(|&i| t.turns[i].session == s).collect();
        let h = header(t.turns[idx[0]].day, t.turns[idx[0]].place);
        let texts: Vec<String> = idx.iter().map(|&i| t.turns[i].text.clone()).collect();
        for (i, m) in idx.iter().zip(capture_session(lm, L, &h, &texts)) { moments[*i] = Some(m); }
        sessions.push((h, idx));
    }
    World { t, moments: moments.into_iter().map(Option::unwrap).collect(), sessions }
}

/// The conversations holding `turns`, as lived (header and all turns), in
/// time order.
fn lived(w: &World, turns: &[usize]) -> String {
    let mut ss: Vec<usize> = turns.iter().map(|&i| w.t.turns[i].session).collect();
    ss.sort_unstable();
    ss.dedup();
    ss.iter().map(|&s| { let (h, idx) = &w.sessions[s]; format!("{h}\n{}\n", idx.iter().map(|&i| w.t.turns[i].text.clone()).collect::<Vec<_>>().join("\n")) })
        .collect::<String>()
}

/// Moment rows of `turns`, in the read's normalised space.
fn bank(ad: &MemoryAdapter, w: &World, turns: &[usize], d: usize) -> Vec<f32> {
    turns.iter().flat_map(|&i| w.moments[i].rows.chunks(d).flat_map(|r| ad.normalise(r)).collect::<Vec<_>>()).collect()
}

fn cue(q: &str, gold: &str) -> String { format!("Q: {q}\nA: {gold}") }

fn scores(lm: &FrozenLm, inp: &LmInputs, question: &str, cands: &[String]) -> Vec<f32> {
    let prompt = lm.encode(&format!("Q: {question}\nA:"));
    let conts: Vec<Vec<u32>> = cands.iter().map(|c| lm.encode(&format!(" {c}"))).collect();
    lm.score(&prompt, &conts, inp)
}

fn argmax(s: &[f32]) -> usize { (0..s.len()).max_by(|&a, &b| s[a].total_cmp(&s[b])).unwrap() }

fn mean_std(v: &[f32]) -> (f32, f32) {
    let m = v.iter().sum::<f32>() / v.len() as f32;
    (m, (v.iter().map(|x| (x - m).powi(2)).sum::<f32>() / (v.len() - 1).max(1) as f32).sqrt())
}

fn with_rows(ad: &MemoryAdapter, rows: &[f32]) -> LmInputs {
    LmInputs { adapter: Some(Arc::new((ad.clone(), ad.prepare_rows(rows)))), ..Default::default() }
}

fn calib_nll(lm: &FrozenLm, inp: &LmInputs) -> f32 {
    CALIBRATION.iter().map(|t| { let k = lm.encode(t); -lm.score(&k[..1], &[k[1..].to_vec()], inp)[0] }).sum::<f32>() / CALIBRATION.len() as f32
}

fn load(name: &str) -> FrozenLm {
    let snap = hf_cache_snapshot(name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    FrozenLm { model: load_hf_llama_family(&snap, 2048, None).unwrap(), tok, name: name.into() }
}

fn main() {
    let env = |k: &str, v: usize| std::env::var(k).ok().and_then(|s| s.parse().ok()).unwrap_or(v);
    let (steps, seeds) = (env("E9_STEPS", 600), env("E9_SEEDS", 3) as u64);
    let use_index = std::env::var("E9_INDEX").map(|v| v != "0").unwrap_or(true);
    let lm = load("HuggingFaceTB/SmolLM2-360M");
    let d = lm.model.config.model_dim.get();
    let calib: Vec<f32> = CALIBRATION.iter().flat_map(|t| lm.token_hidden(&lm.encode(t), LATENT)).collect();
    let cfg = DistillConfig { latent: LayerStats::from_rows(LATENT, &calib, d), w_latent: 1.0, w_kl: 1.0 };
    let e_cfg = DistillConfig { w_latent: 1.0, w_kl: 0.0, ..cfg.clone() };
    let ad0 = MemoryAdapter::from_heads(&lm.model, L, &HEADS, 0.0);

    let t0 = Instant::now();
    let train: Vec<World> = (0..N_TRAIN_WORLDS).map(|w| world(&lm, training_timeline(w))).collect();
    let eval: Vec<World> = (0..8).map(|w| world(&lm, timeline(w))).collect();
    let arousal: Vec<f32> = train[0].moments.iter().map(|m| m.nll).collect();
    eprintln!("moments for {} training + {} evaluation worlds in {:.0}s; world-0 turn NLL {:.2}–{:.2}", train.len(), eval.len(),
        t0.elapsed().as_secs_f32(), arousal.iter().copied().fold(f32::INFINITY, f32::min), arousal.iter().copied().fold(0.0, f32::max));

    // The index arm: the E8 agent with lexical mentions and the 3B judge.
    let judge_lm = use_index.then(|| load("HuggingFaceTB/SmolLM3-3B"));
    let index_turns: Vec<Vec<Vec<usize>>> = eval.iter().enumerate().map(|(wi, w)| {
        let Some(j) = &judge_lm else { return vec![Vec::new(); w.t.questions.len()] };
        let dir = std::path::PathBuf::from(format!("/tmp/claude-1000/e9-index-w{wi}"));
        let _ = std::fs::remove_dir_all(&dir);
        let cfg = AgentConfig { key_layer: lm.model.blocks.len() - 2, kv_layers: Vec::new(),
            calibration: CALIBRATION.iter().map(|s| s.to_string()).collect(), capacity: 256 };
        let mut a = Agent::open(&dir, &lm, cfg).unwrap().with_mentions(Box::new(LexicalMentions))
            .with_judge(Box::new(LmUpdateJudge { lm: j, threshold: 2.0 }));
        let ids: Vec<_> = w.t.turns.iter().map(|x| a.observe_at(&x.text, Stamp { time: x.session as u64, place: PLACES[x.place].into() })).collect();
        w.t.questions.iter().map(|q| a.recall_current(&q.text, asks_past(&q.text)).iter()
            .filter_map(|e| ids.iter().position(|x| x == e)).collect()).collect()
    }).collect();
    drop(judge_lm);

    // Per-question things that don't depend on the seed.
    struct EvalQ { wi: usize, qi: usize, prior: Vec<f32>, live: Arc<modgrad_lm_memory::distill::Target> }
    let mut eq: Vec<EvalQ> = Vec::new();
    for (wi, w) in eval.iter().enumerate() {
        for (qi, q) in w.t.questions.iter().enumerate() {
            let prior = scores(&lm, &LmInputs::default(), &q.text, &q.candidates);
            let live = teacher(&lm.model, &lm.encode(&lived(w, &q.resolved)), &lm.encode(&cue(&q.text, &q.candidates[0])), &cfg.latent);
            eq.push(EvalQ { wi, qi, prior, live: Arc::new(live) });
        }
    }
    let kind_of = |e: &EvalQ| KINDS.iter().position(|k| *k == eval[e.wi].t.questions[e.qi].kind).unwrap();
    let kind_n: Vec<usize> = (0..KINDS.len()).map(|k| eq.iter().filter(|e| kind_of(e) == k).count()).collect();
    // Accuracy per kind for one arm: `inp` builds the read for a question.
    let run_arm = |inp: &dyn Fn(&EvalQ) -> LmInputs| -> ([f32; 6], [f32; 6]) {
        let (mut cal, mut raw) = ([0usize; 6], [0usize; 6]);
        for e in &eq {
            let q = &eval[e.wi].t.questions[e.qi];
            let s = scores(&lm, &inp(e), &q.text, &q.candidates);
            let c: Vec<f32> = s.iter().zip(&e.prior).map(|(a, b)| a - b).collect();
            cal[kind_of(e)] += (argmax(&c) == 0) as usize;
            raw[kind_of(e)] += (argmax(&s) == 0) as usize;
        }
        (std::array::from_fn(|k| cal[k] as f32 / kind_n[k] as f32), std::array::from_fn(|k| raw[k] as f32 / kind_n[k] as f32))
    };
    let text1 = |e: &EvalQ| {
        let w = &eval[e.wi];
        let notes: Vec<String> = w.t.questions[e.qi].resolved.iter().map(|&i| w.t.turns[i].stamped()).collect();
        TextRead.inputs(&lm, &Recalled { texts: notes, ..Default::default() })
    };
    let live_in = |e: &EvalQ| LmInputs { prefix: lm.encode(&lived(&eval[e.wi], &eval[e.wi].t.questions[e.qi].resolved)), ..Default::default() };
    let fixed = [run_arm(&|_| LmInputs::default()), run_arm(&text1), run_arm(&live_in)];
    // e(TEXT-1): the notes-in-context state vs the live teacher, on the cue rows.
    let e_text: f32 = eq.iter().map(|e| {
        let w = &eval[e.wi];
        let q = &w.t.questions[e.qi];
        let notes = format!("Notes: {}\n", q.resolved.iter().map(|&i| w.t.turns[i].stamped()).collect::<Vec<_>>().join(" "));
        let z = teacher(&lm.model, &lm.encode(&notes), &lm.encode(&cue(&q.text, &q.candidates[0])), &cfg.latent).z;
        z.iter().zip(&e.live.z).map(|(a, b)| (a - b).powi(2)).sum::<f32>() / z.len() as f32
    }).sum::<f32>() / eq.len() as f32;
    let e_of = |ad: &MemoryAdapter| -> f32 {
        eq.iter().map(|e| {
            let w = &eval[e.wi];
            let q = &w.t.questions[e.qi];
            let inp = student_input(&lm.model, L, &[], &lm.encode(&cue(&q.text, &q.candidates[0])));
            student_loss(&lm.model, ad, &bank(ad, w, &q.resolved, d), &inp, &e.live, &e_cfg).latent
        }).sum::<f32>() / eq.len() as f32
    };
    let nll_none = calib_nll(&lm, &LmInputs::default());
    let untrained = run_arm(&|e| with_rows(&ad0, &bank(&ad0, &eval[e.wi], &eval[e.wi].t.questions[e.qi].resolved, d)));
    let e_untrained = e_of(&ad0);
    eprintln!("fixed arms done ({:.0}s): e(TEXT-1) {e_text:.3}, e(UNTRAINED-1) {e_untrained:.3}", t0.elapsed().as_secs_f32());

    // seed rows: [MOMENT-1, MOMENT-ALL, MOMENT-INDEX] (cal, raw), e, drift
    let mut per_seed: Vec<([([f32; 6], [f32; 6]); 3], f32, f32)> = Vec::new();
    for seed in 0..seeds {
        let mut rng = SimpleRng::new(9000 + seed);
        let mut ad = ad0.clone();
        let mut opt = AdapterAdam::new(&ad, LR);
        let t1 = Instant::now();
        for step in 0..steps {
            let mut g = None::<modgrad_lm_memory::adapter::AdapterGrads>;
            let (mut lat, mut kl) = (0.0, 0.0);
            for b in 0..BATCH {
                let w = &train[rng.below(train.len())];
                let n = w.t.turns.len();
                let (inp, tg, turns) = if b % 2 == 0 {
                    let q = &w.t.questions[rng.below(w.t.questions.len())];
                    let mut turns = q.resolved.clone();
                    if rng.below(2) == 0 {
                        for _ in 0..1 + rng.below(6) { let j = rng.below(n); if !turns.contains(&j) { turns.push(j); } }
                    }
                    let c = lm.encode(&cue(&q.text, &q.candidates[0]));
                    (student_input(&lm.model, L, &[], &c), teacher(&lm.model, &lm.encode(&lived(w, &q.resolved)), &c, &cfg.latent), turns)
                } else {
                    let c = lm.encode(TRAIN_FILLER[rng.below(TRAIN_FILLER.len())]);
                    let turns: Vec<usize> = (0..1 + rng.below(6)).map(|_| rng.below(n)).collect();
                    (student_input(&lm.model, L, &[], &c), teacher(&lm.model, &[], &c, &cfg.latent), turns)
                };
                let (p, gr, _) = student_grads(&lm.model, &ad, &bank(&ad, w, &turns, d), &inp, &tg, &cfg);
                lat += p.latent; kl += p.kl;
                match &mut g { Some(acc) => acc.add(&gr), None => g = Some(gr) }
            }
            let mut g = g.unwrap();
            g.scale(1.0 / BATCH as f32);
            opt.step(&mut ad, &g);
            if step % 50 == 0 || step + 1 == steps {
                eprintln!("seed {seed} step {step}: latent {:.3} kl {:.3} ({:.2}s/step)", lat / BATCH as f32, kl / BATCH as f32, t1.elapsed().as_secs_f32() / (step + 1) as f32);
            }
        }
        let m1 = run_arm(&|e| with_rows(&ad, &bank(&ad, &eval[e.wi], &eval[e.wi].t.questions[e.qi].resolved, d)));
        let mall = run_arm(&|e| { let w = &eval[e.wi]; with_rows(&ad, &bank(&ad, w, &(0..w.t.turns.len()).collect::<Vec<_>>(), d)) });
        let midx = run_arm(&|e| with_rows(&ad, &bank(&ad, &eval[e.wi], &index_turns[e.wi][e.qi], d)));
        let e_m = e_of(&ad);
        let w0 = &eval[(seed as usize) % eval.len()];
        let drift = calib_nll(&lm, &with_rows(&ad, &bank(&ad, w0, &(0..6).collect::<Vec<_>>(), d))) - nll_none;
        eprintln!("seed {seed}: MOMENT-1 {:?} | ALL {:?} | INDEX {:?} | e {e_m:.3} | drift {drift:+.4}",
            m1.0.map(|x| (x * 100.0).round()), mall.0.map(|x| (x * 100.0).round()), midx.0.map(|x| (x * 100.0).round()));
        per_seed.push(([m1, mall, midx], e_m, drift));
    }

    println!("E9 moments, SmolLM2-360M, {steps} steps × {BATCH}, {seeds} seeds, {N_TRAIN_WORLDS} training worlds; E8 worlds 0–7 (calibrated %, raw in brackets)");
    print!("{:14}", "");
    for k in KINDS { print!("{:>16}", format!("{k:?}")); }
    println!();
    let show = |name: &str, cal: &[[f32; 6]], raw: &[[f32; 6]]| {
        print!("{name:14}");
        for k in 0..6 {
            let (c, r) = (mean_std(&cal.iter().map(|x| x[k]).collect::<Vec<_>>()), mean_std(&raw.iter().map(|x| x[k]).collect::<Vec<_>>()));
            print!("{:>16}", format!("{:.0}±{:.0} [{:.0}]", c.0 * 100.0, c.1 * 100.0, r.0 * 100.0));
        }
        println!();
    };
    // NONE is its own prior, so its calibrated score is a tie: show raw.
    show("NONE (raw)", &[fixed[0].1], &[fixed[0].1]);
    for (i, a) in fixed.iter().enumerate().skip(1) { show(ARMS[i], &[a.0], &[a.1]); }
    show("UNTRAINED-1", &[untrained.0], &[untrained.1]);
    for (j, name) in ["MOMENT-1", "MOMENT-ALL", "MOMENT-INDEX"].iter().enumerate() {
        if j == 2 && !use_index { continue; }
        show(name, &per_seed.iter().map(|s| s.0[j].0).collect::<Vec<_>>(), &per_seed.iter().map(|s| s.0[j].1).collect::<Vec<_>>());
    }
    let es: Vec<f32> = per_seed.iter().map(|s| s.1).collect();
    let drifts: Vec<f32> = per_seed.iter().map(|s| s.2).collect();
    let (em, es_sd) = mean_std(&es);
    println!("latent error to the live teacher: TEXT-1 {e_text:.3}, UNTRAINED-1 {e_untrained:.3}, MOMENT-1 {em:.3} ± {es_sd:.3}");
    println!("calibration NLL drift {:+.4} ± {:.4}", mean_std(&drifts).0, mean_std(&drifts).1);
    // Verdicts.
    let m1: Vec<[f32; 6]> = per_seed.iter().map(|s| s.0[0].0).collect();
    let mut ok_text = true;
    let mut gains = 0;
    for k in 0..6 {
        let (m, s) = mean_std(&m1.iter().map(|x| x[k]).collect::<Vec<_>>());
        ok_text &= m >= fixed[1].0[k] - 0.10;
        let g = m - untrained.0[k];
        if g > 0.20 && g > 2.0 * s { gains += 1; }
        println!("  {:9} MOMENT-1 {:.1} vs TEXT-1 {:.1} (gap {:+.1}); vs UNTRAINED-1 {:+.1}", format!("{:?}", KINDS[k]), m * 100.0, fixed[1].0[k] * 100.0, (m - fixed[1].0[k]) * 100.0, g * 100.0);
    }
    println!("READS ITS MOMENTS: {} (within 10 of text everywhere: {ok_text}; trained gains in {gains}/6)", if ok_text && gains >= 4 { "YES" } else { "NO" });
    // e(TEXT-1) has no seed variance; compare against the seed spread.
    println!("CLOSER THAN TEXT: {}", if em < e_text - 2.0 * es_sd.max(1e-6) { "YES" } else { "NO" });
    println!("DRIFT within +0.05: {}", if mean_std(&drifts).0 <= 0.05 { "YES" } else { "NO" });
    let _ = Kind::Current;
}
