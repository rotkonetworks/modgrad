//! E22 (ctm-lm.md §14, after E21): compress a moment by keeping its most
//! surprising rows. E21 showed the memory sits on content tokens; the
//! content that matters (names, values) is what the model couldn't predict.
//! Each row's NLL in its live conversation is recorded at capture
//! (`Moment::row_nll`), so selection needs no question.
//!   cargo run --release -p modgrad-lm-memory-bench --bin e22_surprise_rows
//!
//! PRE-REGISTERED (written 2026-10-18, before the first run):
//! - As E21 (SmolLM2-360M bf16, E9 questions on dev and held-out, resolved
//!   turns, E11's trained K/V read, not retrained).
//! - Row sets per turn: FULL; SURPRISE-50 and SURPRISE-30 (the turn's
//!   50% / 30% highest-NLL rows, header included in the ranking, at least
//!   one row); RANDOM-30 (30% chosen by a fixed hash of row and turn).
//! - SURPRISE COMPRESSES if, on both sets, SURPRISE-30 is within 5 points of
//!   FULL in every category on 4-way, and beats RANDOM-30 by > 10 points on
//!   the 4-way mean. Open generation reported.
//! - Prediction: SURPRISE-50 within 5; SURPRISE-30 within 5 except When /
//!   Where (the header's day and place are predictable tokens after "On"),
//!   so likely NO; RANDOM-30 well below.
//!
//! RESULT (2026-10-18): SURPRISE COMPRESSES: NO (strict bar). 4-way mean,
//! dev / held-out: FULL 99.5 / 97.1, SURPRISE-50 95.1 / 94.9, SURPRISE-30
//! 82.3 / 79.5, RANDOM-30 47.4 / 54.0. Surprise picks the right rows (+28
//! to +35 over random at 30%), and 50% is within ~3 points of FULL on 4-way;
//! 30% misses "within 5" mainly on Previous / Alias (and held-out Lure).
//! Open generation: compression *helps* When (81 / 75 → 100 / 96 at 50%)
//! and Where (19 / 17 → 44 / 38) and costs the values (Current 96 → 67).

use std::sync::Arc;

use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::kv_read::MomentKvRead;
use modgrad_lm_memory_bench::moment_read::{world, World};
use modgrad_lm_memory_bench::timeline::{heldout_timeline, timeline, Timeline, KINDS};
use modgrad_lm_memory::{FrozenLm, LmInputs};

const L: usize = 22;
const ARMS: [&str; 4] = ["FULL", "SURPRISE-50", "SURPRISE-30", "RANDOM-30"];

/// Row indices of turn `i`'s moment to keep for `arm`.
fn keep(w: &World, i: usize, arm: usize) -> Vec<usize> {
    let nll = &w.moments[i].row_nll;
    let n = nll.len();
    let frac = match arm { 0 => 1.0, 1 => 0.5, _ => 0.3 };
    let k = ((n as f32 * frac).round() as usize).clamp(1, n);
    let mut idx: Vec<usize> = (0..n).collect();
    match arm {
        3 => idx.sort_by_key(|&r| (r as u64 ^ (i as u64).wrapping_mul(0x9E37_79B9)).wrapping_mul(0x2545_F491_4F6C_DD1D)),
        _ => idx.sort_by(|&a, &b| nll[b].total_cmp(&nll[a])),
    }
    idx.truncate(k);
    idx.sort_unstable();
    idx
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

fn main() {
    let name = "HuggingFaceTB/SmolLM2-360M";
    let snap = hf_cache_snapshot(name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let lm = FrozenLm { model: load_hf_llama_family_bf16(&snap, 2048, None).unwrap(), tok, name: name.into() };
    let d = lm.model.config.model_dim.get();
    let read: MomentKvRead = bincode::deserialize::<(String, MomentKvRead)>(&std::fs::read("benchmarks/e11_kv_read/read_seed0.bin").expect("E11 read")).expect("decode").1;
    let stop = lm.encode("\n");
    let none = LmInputs::default();
    println!("E22 surprise rows, {name} bf16, E11 trained K/V read (calibrated 4-way % | open %)");
    let mut verdict = true;
    for (set, make) in [("dev", timeline as fn(usize) -> Timeline), ("held-out", heldout_timeline)] {
        let (mut mc, mut op, mut n) = ([[0usize; 6]; 4], [[0usize; 6]; 4], [0usize; 6]);
        let (mut rows_kept, mut rows_full) = ([0usize; 4], 0usize);
        for wi in 0..8 {
            let w = world(&lm, L, make(wi));
            for q in &w.t.questions {
                let k = KINDS.iter().position(|x| *x == q.kind).unwrap();
                n[k] += 1;
                let prior = scores(&lm, &none, &q.text, &q.candidates);
                let prompt = lm.encode(&format!("Q: {}\nA:", q.text));
                for a in 0..4 {
                    let mut rows = Vec::new();
                    for &i in &q.resolved {
                        let ks = keep(&w, i, a);
                        let m = &w.moments[i].rows;
                        rows_kept[a] += ks.len();
                        if a == 0 { rows_full += ks.len(); }
                        for r in ks { rows.extend_from_slice(&m[r * d..(r + 1) * d]); }
                    }
                    let inp = if rows.is_empty() { none.clone() } else { LmInputs { kv_prefix: Some(Arc::new(read.prepare(&rows))), ..Default::default() } };
                    let s = scores(&lm, &inp, &q.text, &q.candidates);
                    let cal: Vec<f32> = s.iter().zip(&prior).map(|(x, y)| x - y).collect();
                    mc[a][k] += (argmax(&cal) == 0) as usize;
                    op[a][k] += hit(&lm.generate(&prompt, &inp, 10, &stop), &q.candidates[0]) as usize;
                }
            }
            eprintln!("{set} world {wi} done");
        }
        println!("{set}: {}", KINDS.iter().map(|k| format!("{k:?}")).collect::<Vec<_>>().join(" / "));
        let pct = |x: usize, k: usize| 100.0 * x as f32 / n[k] as f32;
        for a in 0..4 {
            println!("  {:8} 4-way {} | open {} | rows {:.0}% of FULL", ARMS[a],
                (0..6).map(|k| format!("{:5.1}", pct(mc[a][k], k))).collect::<String>(),
                (0..6).map(|k| format!("{:5.1}", pct(op[a][k], k))).collect::<String>(),
                100.0 * rows_kept[a] as f32 / rows_full as f32);
        }
        let mean = |a: usize| (0..6).map(|k| pct(mc[a][k], k)).sum::<f32>() / 6.0;
        let ok = (0..6).all(|k| pct(mc[2][k], k) >= pct(mc[0][k], k) - 5.0) && mean(2) - mean(3) > 10.0;
        verdict &= ok;
        println!("  SURPRISE-30 within 5 of FULL everywhere and > RANDOM-30 by 10 on the mean ({:.1} vs {:.1}): {ok}", mean(2), mean(3));
    }
    println!("SURPRISE COMPRESSES: {}", if verdict { "YES" } else { "NO" });
}
