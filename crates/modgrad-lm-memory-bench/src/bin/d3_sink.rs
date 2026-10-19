//! D3 (ctm-lm.md §15): is D2's drift the attention sink? Our prompts carry
//! no BOS, so the model's first token is where idle attention goes; a
//! memory prefix sits at positions 0..n of every upper layer and takes that
//! place, so a stored moment row becomes the sink. On 3B, D2 measured +0.136
//! nats on unrelated text with the trained read and +0.124 untrained: a
//! cost of the prefix itself, as a stolen sink would be.
//!   cargo run --release -p modgrad-lm-memory-bench --bin d3_sink   (D3_MODEL, D3_GPU=1 with --features rocm)
//!
//! PRE-REGISTERED (written 2026-10-18, before the first run):
//! - D1/D2's items (E8 dev worlds 0–7 × 4 draws of 6 turns; CALIBRATION
//!   sentences after their first token; neutral context CTX of the notes'
//!   length). Models: SmolLM3-3B (layer 25, E20's read; sink token
//!   <|begin_of_text|> 128000) and SmolLM2-360M (layer 22, E11's read; sink
//!   <|endoftext|> 0).
//! - SINK ROW: the sink token's own K/V, taken alone at position 0, for
//!   every layer the read writes, placed before the memory rows.
//! - Arms: CTX; CTX+KV (D2's, memory rows from position 0); ROW+CTX (sink
//!   row only); ROW+KV+CTX (sink row, then memory rows); ROW+UNTRAINED+CTX.
//! - Shift with the sink = (ROW+KV+CTX) − (ROW+CTX); D2's shift =
//!   (CTX+KV) − CTX, reported beside.
//! - THE SINK EXPLAINS IT if on 3B the shift with the sink is ≤ +0.05 (from
//!   D2's +0.136) and less than half of D2's shift in the same run.
//! - Prediction: yes on 3B (≈ +0.03); on 360M little change (its D2 shift
//!   was already +0.037).
//!
//! RESULT (2026-10-18, 3B): THE SINK EXPLAINS IT: NO. CTX 2.9644, CTX+KV
//! 3.1007 (+0.136, D2 reproduced), ROW+CTX 2.9620 (the sink row itself
//! −0.002), ROW+KV+CTX 3.0873 (+0.125), untrained +0.151. Giving the model
//! its own sink back changes almost nothing: the cost is the memory rows'
//! content drawing attention, not a lost sink. (360M not run: its D2 shift
//! already passed.) Next: a gate (D4), and a read trained to stay quiet.

use std::sync::Arc;

use modgrad_compute::neuron::SimpleRng;
use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::kv_read::MomentKvRead;
use modgrad_lm_memory::{FrozenLm, LmInputs, ReadPath, Recalled, TextRead};
use modgrad_lm_memory_bench::bench::{CALIBRATION, DISTRACTORS};
use modgrad_lm_memory_bench::moment_read::world;
use modgrad_lm_memory_bench::timeline::timeline;
use modgrad_transformer::seq::{KvCapture, Segment};

const ARMS: [&str; 5] = ["CTX", "CTX+KV", "ROW+CTX", "ROW+KV+CTX", "ROW+UNTRAINED+CTX"];

type Prefix = Vec<(usize, Vec<f32>, Vec<f32>)>;

/// The sink token's K/V at position 0 for every layer (RoPE is the identity there).
fn sink_rows(lm: &FrozenLm, tok: u32) -> Vec<(Vec<f32>, Vec<f32>)> {
    let m = &lm.model;
    let segs = [Segment { start: 0, len: 1 }];
    let mut h = m.embed_seq(&[tok]);
    m.blocks.iter().map(|b| {
        let mut cap = KvCapture::default();
        b.forward_seq_mem(&mut h, &segs, &m.rope, &m.lambdas, None, Some(&mut cap), None);
        (cap.keys, cap.values)
    }).collect()
}

fn with_row(row: &[(Vec<f32>, Vec<f32>)], layers: &[usize], mem: Option<&Prefix>) -> Prefix {
    layers.iter().map(|&l| {
        let (mut k, mut v) = row[l].clone();
        if let Some(p) = mem { let (_, mk, mv) = p.iter().find(|(x, _, _)| *x == l).unwrap(); k.extend_from_slice(mk); v.extend_from_slice(mv); }
        (l, k, v)
    }).collect()
}

fn main() {
    let name = std::env::var("D3_MODEL").unwrap_or_else(|_| "HuggingFaceTB/SmolLM3-3B".into());
    let big = name.contains("3B");
    let layer = if big { 25 } else { 22 };
    let sink: u32 = if big { 128000 } else { 0 };
    let read_path = if big { "benchmarks/e20_kv_read_3b/read_seed0.bin" } else { "benchmarks/e11_kv_read/read_seed0.bin" };
    let snap = hf_cache_snapshot(&name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    #[allow(unused_mut)]
    let mut model = load_hf_llama_family_bf16(&snap, 2048, None).unwrap();
    if std::env::var("D3_GPU").is_ok_and(|v| v == "1") {
        #[cfg(feature = "rocm")]
        { model.upload_weights_to_device().expect("upload"); }
        #[cfg(not(feature = "rocm"))]
        panic!("D3_GPU needs --features rocm");
    }
    let lm = FrozenLm { model, tok, name: name.clone() };
    let (stored, trained): (String, MomentKvRead) = bincode::deserialize(&std::fs::read(read_path).expect("trained read")).expect("decode");
    assert_eq!(stored, name);
    let untrained = MomentKvRead::from_model(&lm.model, layer);
    let layers: Vec<usize> = (layer + 1..lm.model.blocks.len()).collect();
    let row = sink_rows(&lm, sink);
    let neutral_all: Vec<u32> = DISTRACTORS.iter().flat_map(|t| lm.encode(&format!("{t}\n"))).collect();
    let cal: Vec<Vec<u32>> = CALIBRATION.iter().map(|t| lm.encode(t)).collect();
    let nll = |inp: &LmInputs| cal.iter().map(|k| -lm.score(&k[..1], &[k[1..].to_vec()], inp)[0]).sum::<f32>() / cal.len() as f32;
    let mut sums = [0f64; 5];
    let mut n = 0usize;
    for wi in 0..8 {
        let w = world(&lm, layer, timeline(wi));
        let mut rng = SimpleRng::new(0xD1_0000 + wi as u64);
        for _ in 0..4 {
            let mut turns: Vec<usize> = Vec::new();
            while turns.len() < 6 { let j = rng.below(w.t.turns.len()); if !turns.contains(&j) { turns.push(j); } }
            let rows: Vec<f32> = turns.iter().flat_map(|&i| w.moments[i].rows.clone()).collect();
            let notes = TextRead.inputs(&lm, &Recalled { texts: turns.iter().map(|&t| w.t.turns[t].stamped()).collect(), ..Default::default() });
            let ctx: Vec<u32> = neutral_all[..notes.prefix.len().min(neutral_all.len())].to_vec();
            let (pt, pu) = (trained.prepare(&rows), untrained.prepare(&rows));
            let mk = |p: Option<Prefix>| LmInputs { prefix: ctx.clone(), kv_prefix: p.map(Arc::new), ..Default::default() };
            let arms = [mk(None), mk(Some(pt.clone())), mk(Some(with_row(&row, &layers, None))), mk(Some(with_row(&row, &layers, Some(&pt)))), mk(Some(with_row(&row, &layers, Some(&pu))))];
            for (a, inp) in arms.iter().enumerate() { sums[a] += nll(inp) as f64; }
            n += 1;
        }
        eprintln!("world {wi}: {:?}", sums.map(|s| (s / n as f64) as f32));
    }
    let m = sums.map(|s| (s / n as f64) as f32);
    println!("D3 attention sink, {name} layer {layer}, sink token {sink}, {n} items (mean NLL of unrelated text, nats)");
    for (a, nm) in ARMS.iter().enumerate() { println!("  {nm:18} {:.4}", m[a]); }
    let (d2, with_sink, row_cost, untr) = (m[1] - m[0], m[3] - m[2], m[2] - m[0], m[4] - m[2]);
    println!("  D2 shift {d2:+.4} | shift with the sink row {with_sink:+.4} (untrained {untr:+.4}) | the sink row itself {row_cost:+.4}");
    println!("THE SINK EXPLAINS IT: {}", if with_sink <= 0.05 && with_sink < d2 / 2.0 { "YES" } else { "NO" });
}
