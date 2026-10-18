//! B1 (ctm-lm.md §15): does the toy's mechanism carry over? In M2 the
//! 384-parameter read fails only when a single stored row out-votes the
//! queried one, and that account predicts accuracy 5× better than sampling.
//! Here the same account is put to SmolLM2-360M's moment read: with the
//! answer turn's moment and six distractor turns' moments recalled
//! together, is the model's answer right exactly when no single distractor,
//! recalled alone with the answer turn, would flip it?
//!   cargo run --release -p modgrad-lm-memory-bench --bin b1_bad_row
//!
//! PRE-REGISTERED (written 2026-10-18, before the first run):
//! - SmolLM2-360M bf16, moments after block 22, E11's trained K/V read.
//!   E9's questions on E8 dev worlds 0–7; the answer turns are `resolved`;
//!   six distractor turns per question drawn (seeded) from the world's other
//!   turns. Calibrated 4-way (no-notes prior).
//! - Runs per question: ALL (answer turns + the six distractors, in time
//!   order), PAIR_i (answer turns + distractor i) for i = 1..6, ALONE
//!   (answer turns only).
//! - Prediction of ALL: right iff every PAIR_i is right (the M2 account).
//! - Reported: ALL, ALONE and predicted accuracy; per-question agreement of
//!   the prediction with ALL; the 2×2 table (predicted × actual).
//! - THE ACCOUNT CARRIES OVER if agreement ≥ 90% and the predicted accuracy
//!   is within 3 points of ALL's.
//! - Prediction: agreement ≈ 90%, the misses mostly "ALL wrong though every
//!   pair is right" (several moderate distractors adding up, which a 360M
//!   read can do and the toy's sharp attention could not): borderline.
//!
//! RESULT (2026-10-18): THE ACCOUNT CARRIES OVER: NO, narrowly. 256
//! questions: ALONE 99.6, ALL 74.2, predicted 70.7; agreement 88.7% (bar
//! 90). Misses go the other way from my prediction: 19 questions survive
//! all six distractors though one pair alone fails (a bad row diluted by
//! the others), 10 fail with all six though every pair succeeds (rows
//! adding up). The single-row account explains most of the 360M read's
//! failures; what it lacks is dilution, which the toy's four-row softmax
//! had too little of to show.

use std::sync::Arc;

use modgrad_compute::neuron::SimpleRng;
use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::kv_read::MomentKvRead;
use modgrad_lm_memory::{FrozenLm, LmInputs};
use modgrad_lm_memory_bench::moment_read::{world, World};
use modgrad_lm_memory_bench::timeline::timeline;

const L: usize = 22;

fn scores(lm: &FrozenLm, inp: &LmInputs, q: &str, cands: &[String]) -> Vec<f32> {
    let prompt = lm.encode(&format!("Q: {q}\nA:"));
    let conts: Vec<Vec<u32>> = cands.iter().map(|c| lm.encode(&format!(" {c}"))).collect();
    lm.score(&prompt, &conts, inp)
}
fn argmax(s: &[f32]) -> usize { (0..s.len()).max_by(|&a, &b| s[a].total_cmp(&s[b])).unwrap() }

fn main() {
    let name = "HuggingFaceTB/SmolLM2-360M";
    let snap = hf_cache_snapshot(name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let lm = FrozenLm { model: load_hf_llama_family_bf16(&snap, 2048, None).unwrap(), tok, name: name.into() };
    let read: MomentKvRead = bincode::deserialize::<(String, MomentKvRead)>(&std::fs::read("benchmarks/e11_kv_read/read_seed0.bin").expect("E11 read")).expect("decode").1;
    let none = LmInputs::default();
    let right = |w: &World, turns: &[usize], q: &str, cands: &[String], prior: &[f32]| -> bool {
        let mut t = turns.to_vec();
        t.sort_unstable();
        let rows: Vec<f32> = t.iter().flat_map(|&i| w.moments[i].rows.clone()).collect();
        let inp = LmInputs { kv_prefix: Some(Arc::new(read.prepare(&rows))), ..Default::default() };
        let s = scores(&lm, &inp, q, cands);
        argmax(&s.iter().zip(prior).map(|(a, b)| a - b).collect::<Vec<_>>()) == 0
    };
    let (mut all_r, mut alone_r, mut pred_r, mut agree, mut n) = (0, 0, 0, 0, 0);
    let mut table = [[0usize; 2]; 2]; // [predicted right][actual right]
    for wi in 0..8 {
        let w = world(&lm, L, timeline(wi));
        let mut rng = SimpleRng::new(0xB1_0000 + wi as u64);
        for q in &w.t.questions {
            if q.resolved.is_empty() { continue; }
            let others: Vec<usize> = (0..w.t.turns.len()).filter(|i| !q.resolved.contains(i)).collect();
            let mut pick = others.clone();
            for i in (1..pick.len()).rev() { let j = rng.below(i + 1); pick.swap(i, j); }
            pick.truncate(6);
            let prior = scores(&lm, &none, &q.text, &q.candidates);
            let all: Vec<usize> = q.resolved.iter().copied().chain(pick.iter().copied()).collect();
            let a = right(&w, &all, &q.text, &q.candidates, &prior);
            let alone = right(&w, &q.resolved, &q.text, &q.candidates, &prior);
            let pairs_ok = pick.iter().all(|&d| { let t: Vec<usize> = q.resolved.iter().copied().chain(std::iter::once(d)).collect(); right(&w, &t, &q.text, &q.candidates, &prior) });
            all_r += a as usize;
            alone_r += alone as usize;
            pred_r += pairs_ok as usize;
            agree += (a == pairs_ok) as usize;
            table[pairs_ok as usize][a as usize] += 1;
            n += 1;
        }
        eprintln!("world {wi}: n {n}, ALL {all_r}, predicted {pred_r}, agree {agree}");
    }
    let pct = |x: usize| 100.0 * x as f32 / n as f32;
    println!("B1 one bad row, {name}, E11 trained K/V read, {n} questions, answer turns + 6 distractor turns (calibrated 4-way)");
    println!("  ALONE {:.1} | ALL {:.1} | predicted from pairs {:.1} | agreement {:.1}%", pct(alone_r), pct(all_r), pct(pred_r), pct(agree));
    println!("  predicted right & actual right {} | predicted right & actual wrong {} | predicted wrong & actual right {} | both wrong {}",
        table[1][1], table[1][0], table[0][1], table[0][0]);
    let ok = pct(agree) >= 90.0 && (pct(pred_r) - pct(all_r)).abs() <= 3.0;
    println!("THE ACCOUNT CARRIES OVER: {}", if ok { "YES" } else { "NO" });
}
