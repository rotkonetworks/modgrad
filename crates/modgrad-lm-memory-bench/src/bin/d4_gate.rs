//! D4 (ctm-lm.md §15): a gate on the memory. On 3B the K/V read costs
//! +0.136 nats on unrelated text even with context present (D2), trained or
//! not, and the attention sink isn't why (D3). What remains is plain
//! attention mass: memory rows draw it from the text. A logit bias β on the
//! memory rows (`MemPrefix::bias`) turns the memory down for every query;
//! fixed, it trades recall against drift, so the question is whether some β
//! gives both.
//!   cargo run --release -p modgrad-lm-memory-bench --bin d4_gate   (D4_GPU=1 with --features rocm)
//!
//! PRE-REGISTERED (written 2026-10-18, before the first run):
//! - SmolLM3-3B, layer 25, E20's trained read. β ∈ {0, −1, −2, −4}.
//! - Drift: D2's items and measure (CTX+TRAINED-KV − CTX, nats).
//! - Recall: E9's questions on E8 dev worlds 0–7, the answer turns' moments
//!   through the read, calibrated 4-way; mean over the 6 categories.
//! - THE GATE FIXES DRIFT if some β < 0 has drift ≤ +0.05 and recall within
//!   2 points of β = 0.
//! - Prediction: β = −2 does it (drift ≈ +0.04, recall −1); β = −4 costs
//!   recall (≈ −10).
//!
//! RESULT (2026-10-19): THE GATE FIXES DRIFT: NO, narrowly. β 0: drift
//! +0.136, recall 99.7; β −1: +0.094, 99.7; β −2: +0.056, 97.6; β −4:
//! +0.013, 93.1. A smooth trade: each −1 of bias removes ~0.04 nats of
//! drift, recall holds to −1 and then falls (Previous / Alias first). β −2
//! misses both clauses by a hair (0.056 > 0.05; −2.1 points). A fixed gate
//! turns the memory down for every cue; one that opens only when the cue
//! asks (a trained gate or a quieter read, D6) is what is needed.
//! Predictions: β −2 right in shape (predicted +0.04 / −1), β −4 recall
//! cost smaller than predicted (−6.6, not −10).

use std::sync::Arc;

use modgrad_compute::neuron::SimpleRng;
use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::kv_read::MomentKvRead;
use modgrad_lm_memory::{FrozenLm, LmInputs, ReadPath, Recalled, TextRead};
use modgrad_lm_memory_bench::bench::{CALIBRATION, DISTRACTORS};
use modgrad_lm_memory_bench::moment_read::{world, World};
use modgrad_lm_memory_bench::timeline::{timeline, KINDS};

const BETAS: [f32; 4] = [0.0, -1.0, -2.0, -4.0];

fn scores(lm: &FrozenLm, inp: &LmInputs, q: &str, cands: &[String]) -> Vec<f32> {
    let prompt = lm.encode(&format!("Q: {q}\nA:"));
    let conts: Vec<Vec<u32>> = cands.iter().map(|c| lm.encode(&format!(" {c}"))).collect();
    lm.score(&prompt, &conts, inp)
}
fn argmax(s: &[f32]) -> usize { (0..s.len()).max_by(|&a, &b| s[a].total_cmp(&s[b])).unwrap() }

fn main() {
    let name = "HuggingFaceTB/SmolLM3-3B";
    let layer = 25;
    let snap = hf_cache_snapshot(name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    #[allow(unused_mut)]
    let mut model = load_hf_llama_family_bf16(&snap, 2048, None).unwrap();
    if std::env::var("D4_GPU").is_ok_and(|v| v == "1") {
        #[cfg(feature = "rocm")]
        { model.upload_weights_to_device().expect("upload"); }
        #[cfg(not(feature = "rocm"))]
        panic!("D4_GPU needs --features rocm");
    }
    let lm = FrozenLm { model, tok, name: name.into() };
    let (_, read): (String, MomentKvRead) = bincode::deserialize(&std::fs::read("benchmarks/e20_kv_read_3b/read_seed0.bin").expect("E20 read")).expect("decode");
    let neutral_all: Vec<u32> = DISTRACTORS.iter().flat_map(|t| lm.encode(&format!("{t}\n"))).collect();
    let cal: Vec<Vec<u32>> = CALIBRATION.iter().map(|t| lm.encode(t)).collect();
    let nll = |inp: &LmInputs| cal.iter().map(|k| -lm.score(&k[..1], &[k[1..].to_vec()], inp)[0]).sum::<f32>() / cal.len() as f32;
    let dev: Vec<World> = (0..8).map(|w| world(&lm, layer, timeline(w))).collect();
    let kv = |rows: &[f32], beta: f32, prefix: Vec<u32>| LmInputs { prefix, kv_prefix: Some(Arc::new(read.prepare(rows))), kv_bias: beta, ..Default::default() };
    // Drift.
    let mut drift = [0f64; 4];
    let mut n = 0usize;
    for (wi, w) in dev.iter().enumerate() {
        let mut rng = SimpleRng::new(0xD1_0000 + wi as u64);
        for _ in 0..4 {
            let mut turns: Vec<usize> = Vec::new();
            while turns.len() < 6 { let j = rng.below(w.t.turns.len()); if !turns.contains(&j) { turns.push(j); } }
            let rows: Vec<f32> = turns.iter().flat_map(|&i| w.moments[i].rows.clone()).collect();
            let notes = TextRead.inputs(&lm, &Recalled { texts: turns.iter().map(|&t| w.t.turns[t].stamped()).collect(), ..Default::default() });
            let ctx: Vec<u32> = neutral_all[..notes.prefix.len().min(neutral_all.len())].to_vec();
            let base = nll(&LmInputs { prefix: ctx.clone(), ..Default::default() }) as f64;
            for (bi, &b) in BETAS.iter().enumerate() { drift[bi] += nll(&kv(&rows, b, ctx.clone())) as f64 - base; }
            n += 1;
        }
        eprintln!("drift world {wi}: {:?}", drift.map(|x| (x / n as f64) as f32));
    }
    // Recall.
    let none = LmInputs::default();
    let mut acc = [[(0usize, 0usize); 6]; 4];
    for w in &dev {
        for q in &w.t.questions {
            if q.resolved.is_empty() { continue; }
            let k = KINDS.iter().position(|x| *x == q.kind).unwrap();
            let prior = scores(&lm, &none, &q.text, &q.candidates);
            let rows: Vec<f32> = q.resolved.iter().flat_map(|&i| w.moments[i].rows.clone()).collect();
            for (bi, &b) in BETAS.iter().enumerate() {
                let s = scores(&lm, &kv(&rows, b, Vec::new()), &q.text, &q.candidates);
                acc[bi][k].0 += (argmax(&s.iter().zip(&prior).map(|(a, c)| a - c).collect::<Vec<_>>()) == 0) as usize;
                acc[bi][k].1 += 1;
            }
        }
    }
    println!("D4 memory gate, {name} layer {layer}, E20 trained read; drift over {n} items (nats), recall on E9 dev questions (calibrated 4-way)");
    let mean = |a: &[(usize, usize); 6]| 100.0 * a.iter().map(|(r, c)| *r as f32 / (*c).max(1) as f32).sum::<f32>() / 6.0;
    let r0 = mean(&acc[0]);
    let mut ok = false;
    for (bi, &b) in BETAS.iter().enumerate() {
        let (d, r) = ((drift[bi] / n as f64) as f32, mean(&acc[bi]));
        println!("  β {b:+.0}: drift {d:+.4} | recall {r:5.1} ({}) ", acc[bi].iter().map(|(x, c)| format!("{:.0}", 100.0 * *x as f32 / (*c).max(1) as f32)).collect::<Vec<_>>().join(" / "));
        if b < 0.0 && d <= 0.05 && r >= r0 - 2.0 { ok = true; }
    }
    println!("THE GATE FIXES DRIFT: {}", if ok { "YES" } else { "NO" });
}
