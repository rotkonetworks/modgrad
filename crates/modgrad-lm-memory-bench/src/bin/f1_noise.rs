//! F1 (ctm-lm.md §15): is the moment memory read through the model's own
//! machinery? Hilton's faithfulness test (2026): perturb the weights and
//! predict how behaviour degrades from the mechanism. If moments are the
//! model's own states, then reading moments that the noisy model wrote
//! itself (FRESH) should degrade like reading text notes. Moments written by
//! the clean model and read by the noisy one (STALE) carry a writer/reader
//! mismatch on top, so they should degrade faster, more as σ grows.
//!   cargo run --release -p modgrad-lm-memory-bench --bin f1_noise
//!
//! PRE-REGISTERED (written 2026-10-18, before the first run):
//! - SmolLM2-360M bf16 reader; E11's trained K/V read (read_seed0.bin),
//!   itself unperturbed. Noise: N(0, σ²) on every weight matrix
//!   (`GptModel::perturb_weights`, norm gains untouched), σ ∈ {0, 0.001,
//!   0.0025, 0.005, 0.01}, noise seeds 0 and 1 (σ = 0 once).
//! - Items: E8 dev worlds 0–7, E9's questions; the answer-stating turns
//!   (`resolved`, oracle selection: this tests the read, not recall).
//! - Arms, all answered by the noisy model: NONE; NOTES (the turns as
//!   stamped text); STALE (moments the clean model took, layer 22, in the
//!   live conversations); FRESH (the same moments retaken by the noisy
//!   model). Calibrated 4-way (the noisy model's own no-notes prior), and
//!   open generation (gold in ≤ 10 tokens).
//! - Reported per σ: accuracy per arm (mean over categories and seeds);
//!   drop from σ = 0; relative moment change ‖FRESH − STALE‖ / ‖STALE‖.
//! - OWN MACHINERY if, at every σ ≤ 0.005, FRESH's 4-way drop is within 5
//!   points of NOTES' drop. WRITER/READER MISMATCH SHOWS if STALE's drop
//!   exceeds FRESH's by ≥ 5 at σ = 0.005 and the excess grows with σ.
//! - Predictions: OWN MACHINERY yes; mismatch shows. At σ = 0.0025 the
//!   360M model barely moves (its weights' std is ~0.04: ≈ 6% noise), so
//!   the action is at 0.005–0.01.
//!
//! RESULT (2026-10-18): OWN MACHINERY: YES, but trivially — 4-way stayed at
//! ceiling at every σ (NOTES 99.0–99.5, STALE 99.5–100, FRESH 99.5–99.7),
//! so the bar cannot discriminate. WRITER/READER MISMATCH: NO (prediction
//! wrong): moments the clean model wrote read as well as the noisy model's
//! own (relative change 5.2% at σ 0.01). The informative signal is open
//! generation: at σ 0.01 NOTES 91.7 → 74.7 (−17.0), STALE 80.7 → 75.6
//! (−5.1), FRESH 80.7 → 76.0 (−4.7). The moment read degrades about 3×
//! less than reading the same facts as text. A wider sweep (σ 0.02–0.05,
//! where 4-way moves) is what the bar needed.

use std::sync::Arc;

use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::kv_read::MomentKvRead;
use modgrad_lm_memory_bench::moment_read::{world, World};
use modgrad_lm_memory_bench::timeline::{timeline, KINDS};
use modgrad_lm_memory::{FrozenLm, LmInputs, ReadPath, Recalled, TextRead};

const NAME: &str = "HuggingFaceTB/SmolLM2-360M";
const LAYER: usize = 22;

fn load(sigma: f32, seed: u64) -> FrozenLm {
    let snap = hf_cache_snapshot(NAME).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let mut model = load_hf_llama_family_bf16(&snap, 2048, None).unwrap();
    if sigma > 0.0 { model.perturb_weights(sigma, 0xF1_0000 + seed); }
    FrozenLm { model, tok, name: NAME.into() }
}

fn scores(lm: &FrozenLm, inp: &LmInputs, q: &str, cands: &[String]) -> Vec<f32> {
    let prompt = lm.encode(&format!("Q: {q}\nA:"));
    let conts: Vec<Vec<u32>> = cands.iter().map(|c| lm.encode(&format!(" {c}"))).collect();
    lm.score(&prompt, &conts, inp)
}
fn argmax(s: &[f32]) -> usize { (0..s.len()).max_by(|&a, &b| s[a].total_cmp(&s[b])).unwrap() }
fn hit(text: &str, gold: &str) -> bool {
    let g = gold.to_lowercase();
    let k = g.strip_prefix("at the ").or_else(|| g.strip_prefix("at ")).unwrap_or(&g).to_string();
    text.to_lowercase().split(|c: char| !c.is_alphanumeric() && c != 'é').any(|w| w == k)
}
fn rows(w: &World, turns: &[usize]) -> Vec<f32> { turns.iter().flat_map(|&i| w.moments[i].rows.clone()).collect() }

fn main() {
    let read: MomentKvRead = bincode::deserialize::<(String, MomentKvRead)>(&std::fs::read("benchmarks/e11_kv_read/read_seed0.bin").expect("E11 read")).expect("decode").1;
    let clean = load(0.0, 0);
    let stale: Vec<World> = (0..8).map(|w| world(&clean, LAYER, timeline(w))).collect();
    drop(clean);
    println!("F1 weight noise, {NAME} bf16, E11 trained K/V read, E8 dev worlds 0–7, oracle turns; mean over the 6 categories (and noise seeds)");
    println!("  σ       | 4-way NONE NOTES STALE FRESH | open NONE NOTES STALE FRESH | ‖ΔFRESH‖/‖STALE‖");
    // (σ, [4-way per arm], [open per arm], rel change), averaged over seeds
    let mut table: Vec<(f32, [f32; 4], [f32; 4], f32)> = Vec::new();
    for sigma in [0.0f32, 0.001, 0.0025, 0.005, 0.01] {
        let seeds: &[u64] = if sigma == 0.0 { &[0] } else { &[0, 1] };
        let (mut mc, mut op, mut rel) = ([0f32; 4], [0f32; 4], 0f32);
        for &seed in seeds {
            let lm = load(sigma, seed);
            let stop = lm.encode("\n");
            let none = LmInputs::default();
            // [arm][kind] (right, n)
            let (mut c4, mut co) = ([[(0usize, 0usize); 6]; 4], [[(0usize, 0usize); 6]; 4]);
            let (mut dn, mut dd) = (0f64, 0f64);
            for (wi, sw) in stale.iter().enumerate() {
                let fresh = world(&lm, LAYER, timeline(wi));
                for (a, b) in fresh.moments.iter().zip(&sw.moments) {
                    for (x, y) in a.rows.iter().zip(&b.rows) { dn += ((x - y) as f64).powi(2); dd += (*y as f64).powi(2); }
                }
                for q in &sw.t.questions {
                    let k = KINDS.iter().position(|x| *x == q.kind).unwrap();
                    let kv = |w: &World| { let r = rows(w, &q.resolved); if r.is_empty() { none.clone() } else { LmInputs { kv_prefix: Some(Arc::new(read.prepare(&r))), ..Default::default() } } };
                    let notes = TextRead.inputs(&lm, &Recalled { texts: q.resolved.iter().map(|&t| sw.t.turns[t].stamped()).collect(), ..Default::default() });
                    let inputs = [none.clone(), notes, kv(sw), kv(&fresh)];
                    let prior = scores(&lm, &none, &q.text, &q.candidates);
                    let prompt = lm.encode(&format!("Q: {}\nA:", q.text));
                    for (a, inp) in inputs.iter().enumerate() {
                        let s = scores(&lm, inp, &q.text, &q.candidates);
                        let pick = if a == 0 { argmax(&s) } else { argmax(&s.iter().zip(&prior).map(|(x, y)| x - y).collect::<Vec<_>>()) };
                        c4[a][k].0 += (pick == 0) as usize;
                        c4[a][k].1 += 1;
                        co[a][k].0 += hit(&lm.generate(&prompt, inp, 10, &stop), &q.candidates[0]) as usize;
                        co[a][k].1 += 1;
                    }
                }
            }
            let mean = |t: &[(usize, usize); 6]| 100.0 * t.iter().map(|(r, n)| *r as f32 / (*n).max(1) as f32).sum::<f32>() / 6.0;
            for a in 0..4 { mc[a] += mean(&c4[a]) / seeds.len() as f32; op[a] += mean(&co[a]) / seeds.len() as f32; }
            rel += (dn / dd).sqrt() as f32 / seeds.len() as f32;
            eprintln!("σ {sigma} seed {seed}: 4-way {:?} open {:?} rel {:.4}", c4.map(|t| mean(&t)), co.map(|t| mean(&t)), (dn / dd).sqrt());
        }
        println!("  {sigma:<7} | {:5.1} {:5.1} {:5.1} {:5.1} | {:5.1} {:5.1} {:5.1} {:5.1} | {rel:.4}", mc[0], mc[1], mc[2], mc[3], op[0], op[1], op[2], op[3]);
        table.push((sigma, mc, op, rel));
    }
    let base = table[0].1;
    let drop = |row: &(f32, [f32; 4], [f32; 4], f32), a: usize| base[a] - row.1[a];
    let own = table.iter().filter(|r| r.0 <= 0.005).all(|r| (drop(r, 3) - drop(r, 1)).abs() <= 5.0);
    let excess: Vec<f32> = table.iter().map(|r| drop(r, 2) - drop(r, 3)).collect();
    let at5 = table.iter().position(|r| r.0 == 0.005).unwrap();
    let grows = excess.windows(2).skip(1).all(|w| w[1] >= w[0] - 1.0);
    println!("4-way drops from σ = 0 (NOTES / STALE / FRESH): {}", table.iter().map(|r| format!("σ {}: {:.1} / {:.1} / {:.1}", r.0, drop(r, 1), drop(r, 2), drop(r, 3))).collect::<Vec<_>>().join(" | "));
    println!("OWN MACHINERY (FRESH drop within 5 of NOTES drop, σ ≤ 0.005): {}", if own { "YES" } else { "NO" });
    println!("WRITER/READER MISMATCH SHOWS (STALE − FRESH drop ≥ 5 at σ 0.005, growing): {}", if excess[at5] >= 5.0 && grows { "YES" } else { "NO" });
}
