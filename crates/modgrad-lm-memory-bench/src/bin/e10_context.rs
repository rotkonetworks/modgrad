//! E10 (ctm-lm.md §13): do moments carry what a note can't? Turns whose
//! meaning is in their conversation ("She has taken up judo" after "I ran
//! into Ansel"; "I took the second one" after an offer). The memory hands
//! over exactly the turns that state the answer, either as text or as their
//! moments; the conversation around them is not handed over.
//!   cargo run --release -p modgrad-lm-memory-bench --bin e10_context
//!   E10_SEEDS (3). Reads are trained with E9's recipe (`moment_read`) on the
//!   E9 training worlds, or loaded from benchmarks/e10_context/read_seed*.bin.
//!
//! PRE-REGISTERED (written 2026-10-17, before the first run):
//! - SmolLM2-360M frozen; read after block 22 as E9; trained only on E9's
//!   training timelines (no pronoun or ellipsis items), so E10 tests
//!   transfer, not fitting. 8 worlds × (6 Pronoun + 4 Ellipsis) questions,
//!   vocabulary disjoint from E8, training and the held-out set (tested).
//! - Arms: NONE (raw); TEXT-1 (the answer-stating turns, stamped);
//!   TEXT-CONV (their whole conversations as text: the ceiling);
//!   UNTRAINED-1 / MOMENT-1 (the answer-stating turns' moments, read before /
//!   after training). Calibrated 4-way (no-notes prior), raw beside it.
//! - A kind is VALID if TEXT-CONV ≥ 60. On a valid kind, MOMENTS CARRY
//!   CONTEXT if MOMENT-1 − TEXT-1 > 20 points and > 2× the seed std.
//!   Verdict: YES (every valid kind), PARTIAL (some), NO (none).
//! - Predictions: TEXT-1 near 50 on Pronoun (two identical notes) and near
//!   chance on Ellipsis; MOMENT-1 carries Ellipsis better than Pronoun;
//!   overall PARTIAL. If NO, moments as stored here carry nothing a note
//!   doesn't, and the case for them rests on compression alone.
//!
//! RESULT (2026-10-17, 3 seeds): MOMENTS CARRY CONTEXT: NO. Pronoun (valid,
//! TEXT-CONV 69): TEXT-1 48, UNTRAINED-1 46, MOMENT-1 48 ± 2 (+0.0).
//! Ellipsis INVALID: even the whole conversation as text is 44, beyond
//! 360M. Prediction (PARTIAL) wrong. The context that makes "She has taken
//! up judo" Ansel's is in the conversation (69) but not in what this read
//! takes from the turn's layer-22 states (48 = the bare text).

use std::sync::Arc;

use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory_bench::bench::CALIBRATION;
use modgrad_lm_memory_bench::contextual::{contextual, CKind, CWorld, CKINDS};
use modgrad_lm_memory::distill::DistillConfig;
use modgrad_lm_memory::keys::LayerStats;
use modgrad_lm_memory_bench::moment_read::{header, load, save, train_read, world, TrainConfig};
use modgrad_lm_memory::moments::{capture_session, rows_for, Moment};
use modgrad_lm_memory_bench::timeline::training_timeline;
use modgrad_lm_memory::{FrozenLm, LmInputs, MemoryAdapter, ReadPath, Recalled, TextRead};

const L: usize = 22;
const HEADS: [usize; 4] = [9, 12, 14, 4];
const LATENT: usize = 27;
const N_TRAIN_WORLDS: usize = 160;

struct CW { c: CWorld, moments: Vec<Moment>, sessions: Vec<(String, Vec<usize>)> }

fn capture(lm: &FrozenLm, c: CWorld) -> CW {
    let n_s = c.turns.iter().map(|t| t.session).max().unwrap() + 1;
    let mut moments: Vec<Option<Moment>> = vec![None; c.turns.len()];
    let mut sessions = Vec::new();
    for s in 0..n_s {
        let idx: Vec<usize> = (0..c.turns.len()).filter(|&i| c.turns[i].session == s).collect();
        let h = header(c.turns[idx[0]].day, c.turns[idx[0]].place);
        let texts: Vec<String> = idx.iter().map(|&i| c.turns[i].text.clone()).collect();
        for (i, m) in idx.iter().zip(capture_session(lm, L, &h, &texts)) { moments[*i] = Some(m); }
        sessions.push((h, idx));
    }
    CW { c, moments: moments.into_iter().map(Option::unwrap).collect(), sessions }
}

fn rows(ad: &MemoryAdapter, w: &CW, turns: &[usize]) -> Vec<f32> {
    let r = rows_for(&w.moments[0].enc, turns.iter().map(|&i| &w.moments[i])).expect("stale moment");
    r.chunks(ad.d).flat_map(|x| ad.normalise(x)).collect()
}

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

fn main() {
    let seeds: u64 = std::env::var("E10_SEEDS").ok().and_then(|s| s.parse().ok()).unwrap_or(3);
    let name = "HuggingFaceTB/SmolLM2-360M";
    let snap = hf_cache_snapshot(name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let lm = FrozenLm { model: load_hf_llama_family(&snap, 2048, None).unwrap(), tok, name: name.into() };
    let d = lm.model.config.model_dim.get();
    let ad0 = MemoryAdapter::from_heads(&lm.model, L, &HEADS, 0.0);
    let worlds: Vec<CW> = (0..8).map(|w| capture(&lm, contextual(w))).collect();
    let qs: Vec<(usize, usize)> = worlds.iter().enumerate().flat_map(|(wi, w)| (0..w.c.questions.len()).map(move |qi| (wi, qi))).collect();
    let kind = |&(wi, qi): &(usize, usize)| CKINDS.iter().position(|k| *k == worlds[wi].c.questions[qi].kind).unwrap();
    let priors: Vec<Vec<f32>> = qs.iter().map(|&(wi, qi)| { let q = &worlds[wi].c.questions[qi]; scores(&lm, &LmInputs::default(), &q.text, &q.candidates) }).collect();
    let run = |inp: &dyn Fn(usize, usize) -> LmInputs| -> ([f32; 2], [f32; 2]) {
        let (mut cal, mut raw, mut n) = ([0usize; 2], [0usize; 2], [0usize; 2]);
        for (j, q0) in qs.iter().enumerate() {
            let (wi, qi) = *q0;
            let q = &worlds[wi].c.questions[qi];
            let s = scores(&lm, &inp(wi, qi), &q.text, &q.candidates);
            let c: Vec<f32> = s.iter().zip(&priors[j]).map(|(a, b)| a - b).collect();
            let k = kind(q0);
            n[k] += 1;
            cal[k] += (argmax(&c) == 0) as usize;
            raw[k] += (argmax(&s) == 0) as usize;
        }
        (std::array::from_fn(|k| cal[k] as f32 / n[k] as f32), std::array::from_fn(|k| raw[k] as f32 / n[k] as f32))
    };
    let text1 = run(&|wi, qi| {
        let w = &worlds[wi];
        let notes = w.c.questions[qi].fact_turns.iter().map(|&i| w.c.turns[i].stamped()).collect();
        TextRead.inputs(&lm, &Recalled { texts: notes, ..Default::default() })
    });
    let conv = run(&|wi, qi| {
        let w = &worlds[wi];
        let mut ss: Vec<usize> = w.c.questions[qi].fact_turns.iter().map(|&i| w.c.turns[i].session).collect();
        ss.dedup();
        let text: String = ss.iter().map(|&s| { let (h, idx) = &w.sessions[s]; format!("{h}\n{}\n", idx.iter().map(|&i| w.c.turns[i].text.clone()).collect::<Vec<_>>().join("\n")) }).collect();
        LmInputs { prefix: lm.encode(&text), ..Default::default() }
    });
    let none_raw = { let mut r = [0usize; 2]; let mut n = [0usize; 2];
        for (j, q0) in qs.iter().enumerate() { let k = kind(q0); n[k] += 1; r[k] += (argmax(&priors[j]) == 0) as usize; }
        [r[0] as f32 / n[0] as f32, r[1] as f32 / n[1] as f32] };
    let with = |ad: &MemoryAdapter, wi: usize, qi: usize| -> LmInputs {
        let r = rows(ad, &worlds[wi], &worlds[wi].c.questions[qi].fact_turns);
        LmInputs { adapter: Some(Arc::new((ad.clone(), ad.prepare_rows(&r)))), ..Default::default() }
    };
    let untrained = run(&|wi, qi| with(&ad0, wi, qi));
    eprintln!("fixed: NONE raw {none_raw:?} TEXT-1 {:?} TEXT-CONV {:?} UNTRAINED-1 {:?}", text1.0, conv.0, untrained.0);

    let calib: Vec<f32> = CALIBRATION.iter().flat_map(|t| lm.token_hidden(&lm.encode(t), LATENT)).collect();
    let cfg = DistillConfig { latent: LayerStats::from_rows(LATENT, &calib, d), w_latent: 1.0, w_kl: 1.0 };
    let mut train = None;
    let _ = std::fs::create_dir_all("benchmarks/e10_context");
    let mut m1: Vec<([f32; 2], [f32; 2])> = Vec::new();
    for seed in 0..seeds {
        let path = std::path::PathBuf::from(format!("benchmarks/e10_context/read_seed{seed}.bin"));
        let ad = match load(&path, name) {
            Ok(ad) => ad,
            Err(_) => {
                let tr = train.get_or_insert_with(|| (0..N_TRAIN_WORLDS).map(|w| world(&lm, L, training_timeline(w))).collect::<Vec<_>>());
                let ad = train_read(&lm, &ad0, tr, &cfg, TrainConfig { steps: 600, batch: 8, lr: 5e-4, seed }, &mut |s, la, kl| eprintln!("seed {seed} step {s}: latent {la:.3} kl {kl:.3}"));
                save(&path, name, &ad).expect("save read");
                ad
            }
        };
        let r = run(&|wi, qi| with(&ad, wi, qi));
        eprintln!("seed {seed}: MOMENT-1 {:?}", r.0);
        m1.push(r);
    }

    println!("E10 context, {name}, 8 worlds, {seeds} seeds (calibrated %, raw in brackets)");
    for (k, kk) in CKINDS.iter().enumerate() {
        let (m, s) = mean_std(&m1.iter().map(|r| r.0[k]).collect::<Vec<_>>());
        let mr = mean_std(&m1.iter().map(|r| r.1[k]).collect::<Vec<_>>()).0;
        println!("{:9} NONE {:.0} | TEXT-1 {:.0} [{:.0}] | TEXT-CONV {:.0} [{:.0}] | UNTRAINED-1 {:.0} [{:.0}] | MOMENT-1 {:.0}±{:.0} [{:.0}]",
            format!("{kk:?}"), none_raw[k] * 100.0, text1.0[k] * 100.0, text1.1[k] * 100.0, conv.0[k] * 100.0, conv.1[k] * 100.0,
            untrained.0[k] * 100.0, untrained.1[k] * 100.0, m * 100.0, s * 100.0, mr * 100.0);
    }
    let mut valid = 0;
    let mut carried = 0;
    for k in 0..2 {
        let (m, s) = mean_std(&m1.iter().map(|r| r.0[k]).collect::<Vec<_>>());
        if conv.0[k] < 0.60 { println!("{:?}: INVALID (TEXT-CONV < 60)", CKINDS[k]); continue; }
        valid += 1;
        let g = m - text1.0[k];
        let ok = g > 0.20 && g > 2.0 * s;
        carried += ok as usize;
        println!("{:?}: MOMENT-1 − TEXT-1 {:+.1} (seed std {:.1}) → {}", CKINDS[k], g * 100.0, s * 100.0, if ok { "CARRIES CONTEXT" } else { "no" });
    }
    println!("MOMENTS CARRY CONTEXT: {}", if valid == 0 { "NO VALID KIND" } else if carried == valid { "YES" } else if carried > 0 { "PARTIAL" } else { "NO" });
    let _ = CKind::Pronoun;
}
