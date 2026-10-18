//! E11 (ctm-lm.md §14): the moment K/V read. Does feeding the stored
//! layer-22 moments into every upper block's attention (per-layer
//! projections, DeepSeek-CED-style) read better than E9's one-layer read,
//! and does it carry context the words don't (E10)?
//!   cargo run --release -p modgrad-lm-memory-bench --bin e11_kv_read
//!   E11_STEPS (600), E11_SEEDS (3)
//!
//! PRE-REGISTERED (written 2026-10-17, before the first run):
//! - SmolLM2-360M, frozen, bf16 weights. Moments after block 22 (as E9).
//!   Read: `MomentKvRead::from_model(22)` into blocks 23–31, projections
//!   initialised from each block's own wk/wv (UNTRAINED-KV = the moments read
//!   as if they were prefix tokens at every layer). Trained: all projections,
//!   Adam 2e-4, 600 steps × batch 8, 3 seeds.
//! - Training data (none from any evaluation world): per batch, half
//!   questions (E9's training timelines, and `contextual_training` worlds,
//!   alternating), the read over the moments of the answer-stating turns
//!   (E9: resolved turns, half the time + 1–6 other turns; context: the fact
//!   turns), teacher = the lived conversation(s) before the cue; half
//!   replay (filler, random moments, plain model as teacher). Loss §11
//!   (latent block 27 + KL).
//! - Evaluation 1 (E9's questions, E8 dev worlds 0–7, resolved moments):
//!   TEXT-1, MOMENT-1 (E9's adapter read, benchmarks/e10_context/
//!   read_seed{0,1,2}.bin, same worlds), UNTRAINED-KV, KV-1. KV READS if KV-1
//!   ≥ TEXT-1 − 10 in every category (E9's bar).
//! - Evaluation 2 (E10's questions, worlds 0–7): TEXT-1 (fact turns),
//!   TEXT-CONV, UNTRAINED-KV, KV-1. On a valid kind (TEXT-CONV ≥ 60), CARRIES
//!   CONTEXT if KV-1 − TEXT-1 > 20 and > 2× seed std.
//! - Drift: calibration NLL with the trained read over 6 random moments
//!   within +0.05 nats of none.
//! - Calibrated 4-way scoring (no-notes prior), raw beside it.
//! - Predictions: UNTRAINED-KV beats E9's MOMENT-1 on Current / Previous /
//!   Alias (the model's own attention reads value tokens); KV READS in ≥ 4
//!   of 6 but not all (When stays hard); Pronoun KV-1 − TEXT-1 ≈ +10, short
//!   of the +20 bar: PARTIAL.
//!
//! RESULT (2026-10-18, 3 seeds): KV READS: YES. KV-1 100 / 100 / 100 / 100 /
//! 96.9 / 100 (± 0) vs TEXT-1 100 / 100 / 100 / 100 / 96.9 / 96.9; untrained
//! already 100 / 100 / 97.9 / 100 / 96.9 / 96.9; E9's adapter 55.6 / 59.7 /
//! 18.8 / 99.3 / 44.8 / 74.0. CARRIES CONTEXT: NO (Pronoun KV-1 54.2 ± 3.6 vs
//! TEXT-1 47.9, +6.3; TEXT-CONV 68.8; Ellipsis invalid). Drift −0.081 ±
//! 0.026 (untrained +0.085): training taught the read to stay quiet off-cue.
//! Predictions: "≥ 4 of 6 but not all" was too pessimistic; context +6 vs
//! predicted +10, verdict NO rather than PARTIAL.
//!
//! PRE-REGISTERED E20 (2026-10-18, before running): the same on SmolLM3-3B
//! (E11_MODEL=HuggingFaceTB/SmolLM3-3B E11_LAYER=25 E11_LATENT=30 E11_GPU=1
//! E11_SEEDS=1 E11_OUT=benchmarks/e20_kv_read_3b): moments after block 25,
//! read into 26–35, latent at 30 (proportional to 360M's 22 / 27), weights
//! resident on the GPU (bf16 activations there: one answer flipped in the
//! timing check). One seed. Same bars. MOMENT-1 (360M reads) is skipped.
//! Prediction: UNTRAINED-KV ≈ TEXT-1 again; KV READS; on 3B the whole
//! conversation reads pronouns far better than 360M, so context gets closer
//! but stays under +20 (E13: K/V of the turn alone carries no referent).
//!
//! RESULT E20 (2026-10-18, 1 seed): KV READS: YES — trained 100 / 97.9 /
//! 100 / 100 / 100 / 100 vs TEXT-1 100 everywhere; untrained weaker than on
//! 360M (95.8 / 91.7 / 64.6 / 91.7 / 90.6 / 93.8). CARRIES CONTEXT: NO
//! (Pronoun 47.9 = TEXT-1, TEXT-CONV 79.2; Ellipsis 31.2 vs 34.4, TEXT-CONV
//! 96.9). Drift −1.02 nats is NOT a pass: the bar is one-sided, and on 3B
//! the "no memory" baseline scores each calibration sentence from its first
//! token with nothing before it, so any prefix (6 moments) acts as context
//! and lowers NLL. The drift control has to compare against an equal-size
//! neutral prefix (or text notes), not against none; not yet run.

use std::sync::Arc;
use std::time::Instant;

use modgrad_compute::neuron::SimpleRng;
use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory_bench::bench::{CALIBRATION, TRAIN_FILLER};
use modgrad_lm_memory_bench::contextual::{contextual, contextual_training, CWorld, CKINDS};
use modgrad_lm_memory::distill::{student_input, teacher, DistillConfig, StudentInput, Target};
use modgrad_lm_memory::keys::LayerStats;
use modgrad_lm_memory::kv_read::{kv_student_grads, KvReadAdam, KvReadGrads, MomentKvRead};
use modgrad_lm_memory_bench::moment_read::{bank, cue, header, lived, load, world, World};
use modgrad_lm_memory::moments::{capture_session, Moment};
use modgrad_lm_memory_bench::timeline::{timeline, training_timeline, KINDS};
use modgrad_lm_memory::{FrozenLm, LmInputs, MemoryAdapter, ReadPath, Recalled, TextRead};

/// Moment layer and latent layer: 22 / 27 for SmolLM2-360M (as E9);
/// E11_LAYER / E11_LATENT override (E20 on SmolLM3-3B: 25 / 30).
fn layer() -> usize { std::env::var("E11_LAYER").ok().and_then(|s| s.parse().ok()).unwrap_or(22) }
fn latent_layer() -> usize { std::env::var("E11_LATENT").ok().and_then(|s| s.parse().ok()).unwrap_or(27) }
fn out_dir() -> String { std::env::var("E11_OUT").unwrap_or_else(|_| "benchmarks/e11_kv_read".into()) }
const BATCH: usize = 8;
const LR: f32 = 2e-4;

/// A contextual world with its moments and conversations.
struct CW { c: CWorld, moments: Vec<Moment>, sessions: Vec<(String, Vec<usize>)> }

fn capture_c(lm: &FrozenLm, c: CWorld) -> CW {
    let n_s = c.turns.iter().map(|t| t.session).max().unwrap() + 1;
    let mut moments: Vec<Option<Moment>> = vec![None; c.turns.len()];
    let mut sessions = Vec::new();
    for s in 0..n_s {
        let idx: Vec<usize> = (0..c.turns.len()).filter(|&i| c.turns[i].session == s).collect();
        let h = header(c.turns[idx[0]].day, c.turns[idx[0]].place);
        let texts: Vec<String> = idx.iter().map(|&i| c.turns[i].text.clone()).collect();
        for (i, m) in idx.iter().zip(capture_session(lm, layer(), &h, &texts)) { moments[*i] = Some(m); }
        sessions.push((h, idx));
    }
    CW { c, moments: moments.into_iter().map(Option::unwrap).collect(), sessions }
}

fn c_rows(w: &CW, turns: &[usize]) -> Vec<f32> { turns.iter().flat_map(|&i| w.moments[i].rows.clone()).collect() }
fn c_lived(w: &CW, turns: &[usize]) -> String {
    let mut ss: Vec<usize> = turns.iter().map(|&i| w.c.turns[i].session).collect();
    ss.sort_unstable();
    ss.dedup();
    ss.iter().map(|&s| { let (h, idx) = &w.sessions[s]; format!("{h}\n{}\n", idx.iter().map(|&i| w.c.turns[i].text.clone()).collect::<Vec<_>>().join("\n")) }).collect()
}
fn raw_rows(w: &World, turns: &[usize]) -> Vec<f32> { turns.iter().flat_map(|&i| w.moments[i].rows.clone()).collect() }

fn scores(lm: &FrozenLm, inp: &LmInputs, q: &str, cands: &[String]) -> Vec<f32> {
    let prompt = lm.encode(&format!("Q: {q}\nA:"));
    let conts: Vec<Vec<u32>> = cands.iter().map(|c| lm.encode(&format!(" {c}"))).collect();
    lm.score(&prompt, &conts, inp)
}
fn argmax(s: &[f32]) -> usize { (0..s.len()).max_by(|&a, &b| s[a].total_cmp(&s[b])).unwrap() }
fn mean_std(v: &[f32]) -> (f32, f32) {
    let m = v.iter().sum::<f32>() / v.len() as f32;
    (m, (v.iter().map(|x| (x - m).powi(2)).sum::<f32>() / (v.len() - 1).max(1) as f32).sqrt())
}
fn kv_inputs(read: &MomentKvRead, rows: &[f32]) -> LmInputs { LmInputs { kv_prefix: Some(Arc::new(read.prepare(rows))), ..Default::default() } }
fn ad_inputs(ad: &MemoryAdapter, rows: &[f32]) -> LmInputs { LmInputs { adapter: Some(Arc::new((ad.clone(), ad.prepare_rows(rows)))), ..Default::default() } }

/// Calibrated and raw accuracy per kind; `kind` maps a question to its index.
struct Q { prompt: String, cands: Vec<String>, kind: usize, prior: Vec<f32> }
fn acc(lm: &FrozenLm, qs: &[Q], nk: usize, inp: &dyn Fn(usize) -> LmInputs) -> (Vec<f32>, Vec<f32>) {
    let (mut c, mut r, mut n) = (vec![0usize; nk], vec![0usize; nk], vec![0usize; nk]);
    for (i, q) in qs.iter().enumerate() {
        let s = scores(lm, &inp(i), &q.prompt, &q.cands);
        let cal: Vec<f32> = s.iter().zip(&q.prior).map(|(a, b)| a - b).collect();
        n[q.kind] += 1;
        c[q.kind] += (argmax(&cal) == 0) as usize;
        r[q.kind] += (argmax(&s) == 0) as usize;
    }
    ((0..nk).map(|k| c[k] as f32 / n[k].max(1) as f32).collect(), (0..nk).map(|k| r[k] as f32 / n[k].max(1) as f32).collect())
}

fn main() {
    let env = |k: &str, v: usize| std::env::var(k).ok().and_then(|s| s.parse().ok()).unwrap_or(v);
    let (steps, seeds) = (env("E11_STEPS", 600), env("E11_SEEDS", 3) as u64);
    let name_s = std::env::var("E11_MODEL").unwrap_or_else(|_| "HuggingFaceTB/SmolLM2-360M".into());
    let name = name_s.as_str();
    let snap = hf_cache_snapshot(name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    #[allow(unused_mut)]
    let mut model = load_hf_llama_family_bf16(&snap, 2048, None).unwrap();
    if std::env::var("E11_GPU").is_ok_and(|v| v == "1") {
        #[cfg(feature = "rocm")]
        { let b = model.upload_weights_to_device().expect("upload"); eprintln!("E11_GPU: {:.2} GB resident", b as f64 / 1e9); }
        #[cfg(not(feature = "rocm"))]
        panic!("E11_GPU needs --features rocm");
    }
    let lm = FrozenLm { model, tok, name: name.into() };
    let d = lm.model.config.model_dim.get();
    let calib: Vec<f32> = CALIBRATION.iter().flat_map(|t| lm.token_hidden(&lm.encode(t), latent_layer())).collect();
    let cfg = DistillConfig { latent: LayerStats::from_rows(latent_layer(), &calib, d), w_latent: 1.0, w_kl: 1.0 };
    let t0 = Instant::now();
    let train_t: Vec<World> = (0..160).map(|w| world(&lm, layer(), training_timeline(w))).collect();
    let train_c: Vec<CW> = (0..120).map(|w| capture_c(&lm, contextual_training(w))).collect();
    let dev: Vec<World> = (0..8).map(|w| world(&lm, layer(), timeline(w))).collect();
    let ctx: Vec<CW> = (0..8).map(|w| capture_c(&lm, contextual(w))).collect();
    eprintln!("moments captured in {:.0}s", t0.elapsed().as_secs_f32());

    // Evaluation sets.
    let none = LmInputs::default();
    let mk_q = |q: &str, cands: &[String], kind: usize| Q { prompt: q.to_string(), cands: cands.to_vec(), kind, prior: scores(&lm, &none, q, cands) };
    let mut e1: Vec<(usize, usize, Q)> = Vec::new();
    for (wi, w) in dev.iter().enumerate() {
        for (qi, q) in w.t.questions.iter().enumerate() {
            e1.push((wi, qi, mk_q(&q.text, &q.candidates, KINDS.iter().position(|k| *k == q.kind).unwrap())));
        }
    }
    let mut e2: Vec<(usize, usize, Q)> = Vec::new();
    for (wi, w) in ctx.iter().enumerate() {
        for (qi, q) in w.c.questions.iter().enumerate() {
            e2.push((wi, qi, mk_q(&q.text, &q.candidates, CKINDS.iter().position(|k| *k == q.kind).unwrap())));
        }
    }
    let q1: Vec<Q> = e1.iter().map(|x| Q { prompt: x.2.prompt.clone(), cands: x.2.cands.clone(), kind: x.2.kind, prior: x.2.prior.clone() }).collect();
    let q2: Vec<Q> = e2.iter().map(|x| Q { prompt: x.2.prompt.clone(), cands: x.2.cands.clone(), kind: x.2.kind, prior: x.2.prior.clone() }).collect();
    let res1 = |i: usize| -> Vec<usize> { let (wi, qi, _) = &e1[i]; dev[*wi].t.questions[*qi].resolved.clone() };
    let fact2 = |i: usize| -> Vec<usize> { let (wi, qi, _) = &e2[i]; ctx[*wi].c.questions[*qi].fact_turns.clone() };
    let text1_1 = acc(&lm, &q1, 6, &|i| { let w = &dev[e1[i].0]; TextRead.inputs(&lm, &Recalled { texts: res1(i).iter().map(|&t| w.t.turns[t].stamped()).collect(), ..Default::default() }) });
    let text1_2 = acc(&lm, &q2, 2, &|i| { let w = &ctx[e2[i].0]; TextRead.inputs(&lm, &Recalled { texts: fact2(i).iter().map(|&t| w.c.turns[t].stamped()).collect(), ..Default::default() }) });
    let conv_2 = acc(&lm, &q2, 2, &|i| LmInputs { prefix: lm.encode(&c_lived(&ctx[e2[i].0], &fact2(i))), ..Default::default() });
    let read0 = MomentKvRead::from_model(&lm.model, layer());
    let untr_1 = acc(&lm, &q1, 6, &|i| kv_inputs(&read0, &raw_rows(&dev[e1[i].0], &res1(i))));
    let untr_2 = acc(&lm, &q2, 2, &|i| kv_inputs(&read0, &c_rows(&ctx[e2[i].0], &fact2(i))));
    let mut m1 = Vec::new();
    for s in 0..3 {
        if let Ok(ad) = load(std::path::Path::new(&format!("benchmarks/e10_context/read_seed{s}.bin")), name) {
            m1.push(acc(&lm, &q1, 6, &|i| ad_inputs(&ad, &bank(&ad, &dev[e1[i].0], &res1(i)))));
        }
    }
    eprintln!("fixed arms ({:.0}s): TEXT-1 {:?} | UNTRAINED-KV {:?} | ctx TEXT-1 {:?} CONV {:?} UNTRAINED-KV {:?}", t0.elapsed().as_secs_f32(),
        text1_1.0, untr_1.0, text1_2.0, conv_2.0, untr_2.0);
    let nll = |inp: &LmInputs| CALIBRATION.iter().map(|t| { let k = lm.encode(t); -lm.score(&k[..1], &[k[1..].to_vec()], inp)[0] }).sum::<f32>() / CALIBRATION.len() as f32;
    let nll_none = nll(&none);

    let mut kv1 = Vec::new();
    let mut kv2 = Vec::new();
    let mut drifts = Vec::new();
    for seed in 0..seeds {
        let mut rng = SimpleRng::new(11_000 + seed);
        let mut read = read0.clone();
        let mut opt = KvReadAdam::new(&read, LR);
        let t1 = Instant::now();
        for step in 0..steps {
            let mut g: Option<KvReadGrads> = None;
            let (mut lat, mut kl) = (0.0, 0.0);
            for b in 0..BATCH {
                let (inp, tg, rows): (StudentInput, Target, Vec<f32>) = if b % 2 == 0 {
                    if b % 4 == 0 {
                        let w = &train_t[rng.below(train_t.len())];
                        let q = &w.t.questions[rng.below(w.t.questions.len())];
                        let mut turns = q.resolved.clone();
                        if rng.below(2) == 0 { for _ in 0..1 + rng.below(6) { let j = rng.below(w.t.turns.len()); if !turns.contains(&j) { turns.push(j); } } }
                        let c = lm.encode(&cue(&q.text, &q.candidates[0]));
                        (student_input(&lm.model, layer(), &[], &c), teacher(&lm.model, &lm.encode(&lived(w, &q.resolved)), &c, &cfg.latent), raw_rows(w, &turns))
                    } else {
                        let w = &train_c[rng.below(train_c.len())];
                        let q = &w.c.questions[rng.below(w.c.questions.len())];
                        let c = lm.encode(&cue(&q.text, &q.candidates[0]));
                        (student_input(&lm.model, layer(), &[], &c), teacher(&lm.model, &lm.encode(&c_lived(w, &q.fact_turns)), &c, &cfg.latent), c_rows(w, &q.fact_turns))
                    }
                } else {
                    let w = &train_t[rng.below(train_t.len())];
                    let c = lm.encode(TRAIN_FILLER[rng.below(TRAIN_FILLER.len())]);
                    let turns: Vec<usize> = (0..1 + rng.below(6)).map(|_| rng.below(w.t.turns.len())).collect();
                    (student_input(&lm.model, layer(), &[], &c), teacher(&lm.model, &[], &c, &cfg.latent), raw_rows(w, &turns))
                };
                let (p, gr) = kv_student_grads(&lm.model, &read, &rows, &inp, &tg, &cfg);
                lat += p.latent;
                kl += p.kl;
                match &mut g { Some(a) => a.add(&gr), None => g = Some(gr) }
            }
            let mut g = g.unwrap();
            g.scale(1.0 / BATCH as f32);
            opt.step(&mut read, &g);
            if step % 50 == 0 || step + 1 == steps {
                eprintln!("seed {seed} step {step}: latent {:.3} kl {:.3} ({:.2}s/step)", lat / BATCH as f32, kl / BATCH as f32, t1.elapsed().as_secs_f32() / (step + 1) as f32);
            }
        }
        let _ = std::fs::create_dir_all(out_dir());
        let _ = std::fs::write(format!("{}/read_seed{seed}.bin", out_dir()), bincode::serialize(&(name, &read)).unwrap());
        let a1 = acc(&lm, &q1, 6, &|i| kv_inputs(&read, &raw_rows(&dev[e1[i].0], &res1(i))));
        let a2 = acc(&lm, &q2, 2, &|i| kv_inputs(&read, &c_rows(&ctx[e2[i].0], &fact2(i))));
        let w0 = &dev[seed as usize % dev.len()];
        let drift = nll(&kv_inputs(&read, &raw_rows(w0, &(0..6).collect::<Vec<_>>()))) - nll_none;
        eprintln!("seed {seed}: KV-1 {:?} | ctx {:?} | drift {drift:+.4}", a1.0, a2.0);
        kv1.push(a1);
        kv2.push(a2);
        drifts.push(drift);
    }

    let pr = |v: &[f32]| v.iter().map(|x| format!("{:5.1}", x * 100.0)).collect::<Vec<_>>().join(" ");
    let mean_of = |runs: &[(Vec<f32>, Vec<f32>)], k: usize| mean_std(&runs.iter().map(|r| r.0[k]).collect::<Vec<_>>());
    println!("E11 moment K/V read, {name} (bf16), {steps} steps × {BATCH}, {seeds} seeds, calibrated % (raw in brackets)");
    println!("E9 questions (E8 dev worlds 0–7): {}", KINDS.iter().map(|k| format!("{k:?}")).collect::<Vec<_>>().join(" / "));
    println!("  TEXT-1        {}   [{}]", pr(&text1_1.0), pr(&text1_1.1));
    let m1m: Vec<f32> = (0..6).map(|k| mean_of(&m1, k).0).collect();
    println!("  MOMENT-1 (E9) {}", pr(&m1m));
    println!("  UNTRAINED-KV  {}   [{}]", pr(&untr_1.0), pr(&untr_1.1));
    let kvm: Vec<f32> = (0..6).map(|k| mean_of(&kv1, k).0).collect();
    let kvs: Vec<f32> = (0..6).map(|k| mean_of(&kv1, k).1).collect();
    println!("  KV-1          {}   ± {}", pr(&kvm), pr(&kvs));
    let reads = (0..6).all(|k| kvm[k] >= text1_1.0[k] - 0.10);
    println!("  KV READS: {}", if reads { "YES" } else { "NO" });
    println!("E10 questions (worlds 0–7): Pronoun / Ellipsis");
    println!("  TEXT-1 {} | TEXT-CONV {} | UNTRAINED-KV {}", pr(&text1_2.0), pr(&conv_2.0), pr(&untr_2.0));
    let (mut valid, mut carried) = (0, 0);
    for k in 0..2 {
        let (m, s) = mean_of(&kv2, k);
        if conv_2.0[k] < 0.60 { println!("  {:?}: INVALID (TEXT-CONV < 60)", CKINDS[k]); continue; }
        valid += 1;
        let gain = m - text1_2.0[k];
        let ok = gain > 0.20 && gain > 2.0 * s;
        carried += ok as usize;
        println!("  {:?}: KV-1 {:.1} ± {:.1}, KV-1 − TEXT-1 {:+.1} → {}", CKINDS[k], m * 100.0, s * 100.0, gain * 100.0, if ok { "CARRIES CONTEXT" } else { "no" });
    }
    println!("  CARRIES CONTEXT: {}", if valid == 0 { "NO VALID KIND" } else if carried == valid { "YES" } else if carried > 0 { "PARTIAL" } else { "NO" });
    let (dm, ds) = mean_std(&drifts);
    println!("drift {dm:+.4} ± {ds:.4} → {}", if dm <= 0.05 { "within +0.05" } else { "TOO HIGH" });
}
