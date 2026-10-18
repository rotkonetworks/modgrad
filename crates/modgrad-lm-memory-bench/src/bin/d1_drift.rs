//! D1 (ctm-lm.md §14): a fair drift control for the moment K/V read. E11's
//! drift compared memory against no memory at all; on 3B any prefix lowers
//! the NLL of an unrelated sentence (it is context), so E20's −1.02 nats
//! said nothing. Here the read is compared against what memory as text would
//! do: the same recalled turns written out as notes, and neutral text of the
//! same length.
//!   cargo run --release -p modgrad-lm-memory-bench --bin d1_drift
//!   D1_MODEL / D1_LAYER / D1_READ, D1_GPU=1 (with --features rocm)
//!
//! PRE-REGISTERED (written 2026-10-18, before the first run):
//! - Items: E8 dev worlds 0–7 × 4 draws of 6 distinct turns (seeded);
//!   per item, the NLL of every `CALIBRATION` sentence after its first
//!   token (unrelated to the memory), mean over sentences and items.
//! - Arms: NONE; NEUTRAL (distractor sentences, cut to the notes' token
//!   count); NOTES (the 6 turns, stamped, through `TextRead`: the text
//!   memory path); UNTRAINED-KV (`MomentKvRead::from_model`); TRAINED-KV
//!   (E11 seed 0 for 360M, E20 for 3B).
//! - HARMLESS if TRAINED-KV ≤ NOTES + 0.05 and ≤ NEUTRAL + 0.05 nats: the
//!   read perturbs unrelated text no more than recalled notes or neutral
//!   context would. Run on SmolLM2-360M (layer 22) and SmolLM3-3B (layer 25).
//! - Prediction: passes on both; TRAINED-KV lands between NONE and NOTES
//!   (E11: training taught the read to stay quiet off-cue).
//!
//! PRE-REGISTERED D2 (2026-10-18, before running; same items, arms printed
//! after D1's): D1 compares a memory against text, but any text before a
//! sentence lowers its NLL by telling the model it is in a document (3B,
//! first worlds: NONE 6.14, NEUTRAL 2.98), so D1 mostly measures how good a
//! prefix is as context. D2 asks what the memory does once context is
//! there, as in use: CTX = NEUTRAL; CTX+NOTES (notes after the neutral
//! text); CTX+UNTRAINED-KV and CTX+TRAINED-KV (the K/V read before the
//! neutral text). Shift = arm − CTX. HARMLESS IN CONTEXT if CTX+TRAINED-KV's
//! shift ≤ max(0, CTX+NOTES' shift) + 0.05 nats. Prediction: passes on
//! both models; shifts within ±0.1.
//!
//! RESULT (2026-10-18). D1: DRIFTS on both, as its confound predicts (any
//! text prefix is context): 360M NONE 4.06, NEUTRAL 3.13, NOTES 3.33,
//! UNTRAINED-KV 4.11, TRAINED-KV 3.98; 3B 6.14 / 2.96 / 3.30 / 4.84 / 5.22.
//! D2 (the fair test): 360M HARMLESS IN CONTEXT: YES — TRAINED-KV shift
//! +0.037 (UNTRAINED +0.029; NOTES −0.252). 3B: NO — TRAINED-KV +0.136,
//! UNTRAINED +0.124 (NOTES −0.265). On 3B the injected prefix costs about
//! 0.13 nats on unrelated text whether trained or not: a property of the
//! projected-K/V prefix at this scale, not something training introduced.
//! The read should carry a gate (attend to memory only when the cue asks),
//! or the prefix should be dropped when recall returns nothing relevant.

use std::sync::Arc;

use modgrad_compute::neuron::SimpleRng;
use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory_bench::bench::{CALIBRATION, DISTRACTORS};
use modgrad_lm_memory::kv_read::MomentKvRead;
use modgrad_lm_memory_bench::moment_read::world;
use modgrad_lm_memory_bench::timeline::timeline;
use modgrad_lm_memory::{FrozenLm, LmInputs, ReadPath, Recalled, TextRead};

const ARMS: [&str; 8] = ["NONE", "NEUTRAL", "NOTES", "UNTRAINED-KV", "TRAINED-KV", "CTX+NOTES", "CTX+UNTRAINED-KV", "CTX+TRAINED-KV"];

fn main() {
    let name = std::env::var("D1_MODEL").unwrap_or_else(|_| "HuggingFaceTB/SmolLM2-360M".into());
    let big = name.contains("3B");
    let layer: usize = std::env::var("D1_LAYER").ok().and_then(|s| s.parse().ok()).unwrap_or(if big { 25 } else { 22 });
    let read_path = std::env::var("D1_READ").unwrap_or_else(|_| if big { "benchmarks/e20_kv_read_3b/read_seed0.bin" } else { "benchmarks/e11_kv_read/read_seed0.bin" }.into());
    let snap = hf_cache_snapshot(&name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    #[allow(unused_mut)]
    let mut model = load_hf_llama_family_bf16(&snap, 2048, None).unwrap();
    if std::env::var("D1_GPU").is_ok_and(|v| v == "1") {
        #[cfg(feature = "rocm")]
        { model.upload_weights_to_device().expect("upload"); }
        #[cfg(not(feature = "rocm"))]
        panic!("D1_GPU needs --features rocm");
    }
    let lm = FrozenLm { model, tok, name: name.clone() };
    let (stored, trained): (String, MomentKvRead) = bincode::deserialize(&std::fs::read(&read_path).expect("trained read")).expect("decode");
    assert_eq!(stored, name, "read was trained on another model");
    let untrained = MomentKvRead::from_model(&lm.model, layer);
    let neutral_all: Vec<u32> = DISTRACTORS.iter().flat_map(|t| lm.encode(&format!("{t}\n"))).collect();
    let cal: Vec<Vec<u32>> = CALIBRATION.iter().map(|t| lm.encode(t)).collect();
    let nll = |inp: &LmInputs| cal.iter().map(|k| -lm.score(&k[..1], &[k[1..].to_vec()], inp)[0]).sum::<f32>() / cal.len() as f32;

    let mut sums = [0f64; 8];
    let mut n = 0usize;
    for wi in 0..8 {
        let w = world(&lm, layer, timeline(wi));
        let mut rng = SimpleRng::new(0xD1_0000 + wi as u64);
        for _ in 0..4 {
            let mut turns: Vec<usize> = Vec::new();
            while turns.len() < 6 { let j = rng.below(w.t.turns.len()); if !turns.contains(&j) { turns.push(j); } }
            let rows: Vec<f32> = turns.iter().flat_map(|&i| w.moments[i].rows.clone()).collect();
            let notes = TextRead.inputs(&lm, &Recalled { texts: turns.iter().map(|&t| w.t.turns[t].stamped()).collect(), ..Default::default() });
            let len = notes.prefix.len().min(neutral_all.len());
            let neutral = LmInputs { prefix: neutral_all[..len].to_vec(), ..Default::default() };
            let kv = |r: &MomentKvRead| LmInputs { kv_prefix: Some(Arc::new(r.prepare(&rows))), ..Default::default() };
            let ctx_notes = LmInputs { prefix: neutral.prefix.iter().chain(&notes.prefix).copied().collect(), ..Default::default() };
            let ctx_kv = |r: &MomentKvRead| LmInputs { prefix: neutral.prefix.clone(), ..kv(r) };
            let arms = [LmInputs::default(), neutral.clone(), notes, kv(&untrained), kv(&trained), ctx_notes, ctx_kv(&untrained), ctx_kv(&trained)];
            for (a, inp) in arms.iter().enumerate() { sums[a] += nll(inp) as f64; }
            n += 1;
        }
        eprintln!("world {wi}: {:?}", sums.map(|s| (s / n as f64) as f32));
    }
    let m = sums.map(|s| (s / n as f64) as f32);
    println!("D1 drift on unrelated text, {name} layer {layer}, {n} items × {} calibration sentences (mean NLL, nats)", cal.len());
    for (a, nm) in ARMS.iter().enumerate().take(5) { println!("  {nm:16} {:.4}  ({:+.4} vs NONE)", m[a], m[a] - m[0]); }
    let ok = m[4] <= m[2] + 0.05 && m[4] <= m[1] + 0.05;
    println!("TRAINED-KV − NOTES {:+.4} | − NEUTRAL {:+.4} → {}", m[4] - m[2], m[4] - m[1], if ok { "HARMLESS" } else { "DRIFTS" });
    println!("D2, after neutral context (CTX = NEUTRAL {:.4}):", m[1]);
    for (a, nm) in ARMS.iter().enumerate().skip(5) { println!("  {nm:16} {:.4}  (shift {:+.4})", m[a], m[a] - m[1]); }
    let ok2 = m[7] - m[1] <= (m[5] - m[1]).max(0.0) + 0.05;
    println!("HARMLESS IN CONTEXT: {}", if ok2 { "YES" } else { "NO" });
}
