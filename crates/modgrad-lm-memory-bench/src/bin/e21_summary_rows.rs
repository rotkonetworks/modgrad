//! E21 (ctm-lm.md §14; the summary motif of Cammarata 2026: attention
//! gathers a sentence's meaning onto punctuation and the end of a phrase):
//! can a moment be stored as its summary rows only?
//!   cargo run --release -p modgrad-lm-memory-bench --bin e21_summary_rows
//!
//! PRE-REGISTERED (written 2026-10-18, before the first run):
//! - SmolLM2-360M bf16. E9's questions on E8 dev worlds 0–7 and held-out
//!   worlds 0–7; memory = the resolved turns' moments (layer 22) through
//!   E11's trained K/V read (read_seed0.bin, trained on full rows; not
//!   retrained).
//! - Row sets per turn: FULL (header + turn rows, as stored); SUMMARY (rows
//!   whose token is punctuation or a newline, plus each turn's last row);
//!   LAST (only each turn's last row, plus the header's last row); CONTENT
//!   (FULL minus SUMMARY: the control that drops exactly what SUMMARY keeps).
//! - Calibrated 4-way (no-notes prior), and open generation (gold in ≤ 10
//!   tokens), as E12.
//! - SUMMARY SUFFICES if, on both sets, SUMMARY is within 5 points of FULL
//!   in every category on 4-way, with ≤ 35% of FULL's rows. Reported: open
//!   generation, row fractions, LAST and CONTENT.
//! - Prediction: SUMMARY within 5 on 4-way with ~25% of the rows; CONTENT
//!   loses more than SUMMARY (the values sit in the content tokens too, so
//!   CONTENT won't collapse); LAST loses the values.
//!
//! RESULT (2026-10-18): SUMMARY SUFFICES: NO, decisively. SUMMARY (29% of
//! rows) is at chance on both sets (4-way 16–41, open 0–6); LAST (11%) the
//! same; CONTENT (71%, everything SUMMARY drops) equals FULL (4-way 97–100,
//! open as FULL). In SmolLM2-360M's layer-22 states the memory lives on the
//! content tokens, not on punctuation or turn ends. Caveats: the read was
//! trained on full rows, and the summary motif was reported for far larger
//! models (Qwen3-32B); a read trained on summary rows, or a 3B test, could
//! differ.

use std::sync::Arc;

use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::kv_read::MomentKvRead;
use modgrad_lm_memory_bench::moment_read::{header, world, World};
use modgrad_lm_memory_bench::timeline::{heldout_timeline, timeline, Timeline, KINDS};
use modgrad_lm_memory::{FrozenLm, LmInputs};

const L: usize = 22;
const ARMS: [&str; 4] = ["FULL", "SUMMARY", "LAST", "CONTENT"];

fn is_summary_token(lm: &FrozenLm, t: u32) -> bool {
    let s = lm.tok.decode(&[t]).unwrap_or_default();
    !s.is_empty() && s.chars().all(|c| c.is_ascii_punctuation() || c.is_whitespace())
}

/// Row indices of turn `i`'s moment to keep for `arm`.
fn keep(lm: &FrozenLm, w: &World, i: usize, arm: usize) -> Vec<usize> {
    let t = &w.t.turns[i];
    let head = lm.encode(&format!("{}\n", header(t.day, t.place)));
    let turn = lm.encode(&format!("{}\n", t.text));
    let toks: Vec<u32> = head.iter().chain(&turn).copied().collect();
    let (hn, n) = (head.len(), toks.len());
    let summary: Vec<usize> = (0..n).filter(|&r| is_summary_token(lm, toks[r]) || r == n - 1 || r == hn - 1).collect();
    match arm {
        0 => (0..n).collect(),
        1 => summary,
        2 => vec![hn - 1, n - 1],
        _ => (0..n).filter(|r| !summary.contains(r)).collect(),
    }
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
    println!("E21 summary rows, {name} bf16, E11 trained K/V read (calibrated 4-way % | open %)");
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
                        let ks = keep(&lm, &w, i, a);
                        let m = &w.moments[i].rows;
                        assert_eq!(m.len() / d, keep(&lm, &w, i, 0).len(), "moment rows vs re-encoded tokens");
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
        let ok = (0..6).all(|k| pct(mc[1][k], k) >= pct(mc[0][k], k) - 5.0) && (rows_kept[1] as f32) <= 0.35 * rows_full as f32;
        verdict &= ok;
        println!("  SUMMARY within 5 of FULL on 4-way with ≤ 35% rows: {ok}");
    }
    println!("SUMMARY SUFFICES: {}", if verdict { "YES" } else { "NO" });
}
