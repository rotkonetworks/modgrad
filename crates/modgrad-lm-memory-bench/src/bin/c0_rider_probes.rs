//! C0 (ctm-lm.md §16): before training the rider, can the frozen LM read
//! what an untrained pointer slot hands it? The rider's slots are blends of
//! the LM's own block-22 rows; at init the pointer attention is near uniform,
//! so a slot is close to a mean of a chunk's rows. E21 found no summary rows
//! in 360M moments, so a mean may not be a state the LM reads.
//!   cargo run --release -p modgrad-lm-memory-bench --bin c0_rider_probes
//!
//! PRE-REGISTERED (written 2026-10-19, before the first run):
//! - SmolLM2-360M bf16, moments after block 22 (as E11), the rider's read
//!   (`MomentKvRead::from_model(22)`, untrained). E8 dev worlds 0–7, every
//!   question; LM context = the question only ("Q: …\nA:"); 4-way,
//!   calibrated against no memory (E11).
//! - Arms (memory rows handed to the read):
//!   NONE; ROWS (the resolved turns' moments, header included: E11's
//!   untrained arm); MEAN (one row: the mean of those rows); SEG8 (8 rows:
//!   the means of 8 equal segments of them); RETRIEVE (every turn's moment
//!   in the world, the selection ceiling for a fixed read); RIDER (the
//!   untrained rider, pointer + persistent slots, gate bias −2, after
//!   perceiving the whole timeline as lived, session by session).
//! - BLENDS READABLE if SEG8 ≥ ROWS − 15 overall; if not, the pointer init
//!   must be sharpened before training (fewer rows per slot, a temperature).
//! - Predictions: ROWS ≈ 99 (E11), MEAN ≈ 40, SEG8 ≈ 70 (below the bar),
//!   RETRIEVE ≈ 45 (too many rows of other days), RIDER ≈ NONE ≈ 30.
//!
//! RESULT (2026-10-19): BLENDS READABLE: NO. All (4-way): NONE 24.2, ROWS
//! 98.8, MEAN 44.5, SEG8 68.8, RETRIEVE 32.4, RIDER (untrained) 25.4. A
//! slot is read well only when it is close to a real state: one mean
//! carries a little (Where 62.5), 8 segment means more (Lure 90.6, When
//! 35.4), the answer turn's own rows everything. Every row of the world at
//! once is near chance (other days' rows outvote). So the pointer must
//! start sharp (near one row per slot) before training, not near uniform.

use std::sync::Arc;

use modgrad_ctm::cmm::{CmmConfig, CmmMemory, CtmCoreConfig};
use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::brain::BrainConfig;
use modgrad_lm_memory::kv_read::MomentKvRead;
use modgrad_lm_memory::rider::{Rider, RiderConfig};
use modgrad_lm_memory::{FrozenLm, LmInputs};
use modgrad_lm_memory_bench::moment_read::world;
use modgrad_lm_memory_bench::timeline::{timeline, KINDS};

const LAYER: usize = 22;

fn main() {
    let name = "HuggingFaceTB/SmolLM2-360M";
    let snap = hf_cache_snapshot(name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let lm = FrozenLm { model: load_hf_llama_family_bf16(&snap, 4096, None).unwrap(), tok, name: name.into() };
    let d = lm.model.config.model_dim.get();
    let read = MomentKvRead::from_model(&lm.model, LAYER);
    let inp = |rows: &[f32]| if rows.is_empty() { LmInputs::default() } else { LmInputs { kv_prefix: Some(Arc::new(read.prepare(rows))), ..Default::default() } };
    let mean_of = |rows: &[f32], segs: usize| -> Vec<f32> {
        let n = rows.len() / d;
        let segs = segs.min(n).max(1);
        (0..segs).flat_map(|s| {
            let (a, b) = (s * n / segs, ((s + 1) * n / segs).max(s * n / segs + 1));
            let mut m = vec![0.0f32; d];
            for r in a..b { for (x, y) in m.iter_mut().zip(&rows[r * d..(r + 1) * d]) { *x += y / (b - a) as f32; } }
            m
        }).collect()
    };
    let brain = BrainConfig {
        d_lm: d, heads: 4, d_head: 32, n_action: 64, slots: 8, pairs_per_slot: 16, slot_rank: 16,
        persist: true, gate_bias: -2.0, pointer: true, ptr_dim: 32, ptr_temp: 0.0, ptr_keep: false,
        core: CtmCoreConfig { d_in: 64, d: 128, m_s: 4, nlm_hidden: 8, n_sync: 8, out_dims: 1, syn_depth: 1 },
    };
    let mem = CmmConfig { m_l: 8, blocks: 1, heads: 4, ..Default::default() };

    const ARMS: [&str; 6] = ["NONE", "ROWS", "MEAN", "SEG8", "RETRIEVE", "RIDER"];
    let nk = KINDS.len();
    let mut right = vec![vec![0usize; nk]; ARMS.len()];
    let mut n = vec![0usize; nk];
    for wi in 0..8 {
        let w = world(&lm, LAYER, timeline(wi));
        let all: Vec<f32> = w.moments.iter().flat_map(|m| m.rows.clone()).collect();
        let mut rider: Rider<CmmMemory> = Rider::new(&lm, brain.clone(), &mem, RiderConfig { layer: LAYER, chunk: 32, ticks: 4 }, 0xC0 + wi as u64);
        for (h, idx) in &w.sessions {
            let text = format!("{h}\n{}\n", idx.iter().map(|&i| w.t.turns[i].text.clone()).collect::<Vec<_>>().join("\n"));
            rider.perceive(&lm.encode(&text));
        }
        let rider_rows = rider.slots().to_vec();
        for q in &w.t.questions {
            let k = KINDS.iter().position(|x| *x == q.kind).unwrap();
            let prompt = lm.encode(&format!("Q: {}\nA:", q.text));
            let conts: Vec<Vec<u32>> = q.candidates.iter().map(|c| lm.encode(&format!(" {c}"))).collect();
            let prior = lm.score(&prompt, &conts, &LmInputs::default());
            let res: Vec<f32> = q.resolved.iter().flat_map(|&i| w.moments[i].rows.clone()).collect();
            let arms: [Vec<f32>; 6] = [Vec::new(), res.clone(), mean_of(&res, 1), mean_of(&res, 8), all.clone(), rider_rows.clone()];
            for (ai, rows) in arms.iter().enumerate() {
                let s = if ai == 0 { prior.clone() } else { lm.score(&prompt, &conts, &inp(rows)) };
                // NONE is scored raw (calibrating it against itself is a tie).
                let ok = if ai == 0 { (1..s.len()).all(|j| s[0] > s[j]) } else { (1..s.len()).all(|j| s[0] - prior[0] > s[j] - prior[j]) };
                right[ai][k] += ok as usize;
            }
            n[k] += 1;
        }
        eprintln!("world {wi} done");
    }
    println!("C0 rider probes, {name}, moments after block {LAYER}; E8 dev worlds 0–7, cue-only context, 4-way");
    println!("{:9} | {} | all", "arm", KINDS.iter().map(|k| format!("{:>8}", format!("{k:?}"))).collect::<Vec<_>>().join(" "));
    let mut overall = vec![0.0f32; ARMS.len()];
    for (ai, a) in ARMS.iter().enumerate() {
        let tot: usize = right[ai].iter().sum();
        overall[ai] = 100.0 * tot as f32 / n.iter().sum::<usize>() as f32;
        println!("{a:9} | {} | {:5.1}", (0..nk).map(|k| format!("{:8.1}", 100.0 * right[ai][k] as f32 / n[k] as f32)).collect::<Vec<_>>().join(" "), overall[ai]);
    }
    println!("BLENDS READABLE: {} (SEG8 {:.1} vs ROWS {:.1} − 15)", if overall[3] >= overall[1] - 15.0 { "YES" } else { "NO" }, overall[3], overall[1]);
}
