//! E3 (docs/design/llm-memory.md §0b): does a constant-size compressed past
//! at NoPE layers carry information beyond the window?
//!   cargo run --release -p modgrad-lm-memory-bench --bin e3_compressed
//!
//! PRE-REGISTERED (written before the first run, 2026-10-10):
//! - Stream per set (3 disjoint sets): the 30 fact statements, then filler
//!   (the distractor sentences, repeated to ≈ 400 tokens), streamed in
//!   chunks of 32 with the cache policy applied between chunks. Then each of
//!   the 30 name-based questions ("\nQ: <question>\nA:") is scored as
//!   multiple choice (correct + 3 same-category) on a copy of the cache.
//!   Chance 25%. No episodic store: this isolates the cache.
//! - Arms: FULL (keep all; upper bound); WINDOW-64 (lower bound);
//!   WH = WINDOW-64 + 64 heaviest older rows at NoPE layers only
//!   (H2O-style, training-free, read by the model's own attention);
//!   WINDOW-128 (more raw memory everywhere).
//! - PRIMARY: WH beats WINDOW-64 if mean − WINDOW-64's > 10 points and > 2×
//!   the pooled std across sets. SECONDARY (reported): WH vs WINDOW-128, and
//!   the share of the WINDOW-64→FULL gap that WH closes.
//!
//! RESULT 2026-10-10: FULL 98.9 ± 1.9, WINDOW-64 22.2 ± 3.8, WH 24.4 ± 3.8,
//! WINDOW-128 20.0 ± 5.8. PRIMARY WH − WINDOW-64 +2.2 (pooled std 3.8) → NO
//! DIFFERENCE; WH closes 3% of the gap. Training-free heavy-hitter retention
//! carries nothing about facts 400 tokens back: the compressed past must be
//! learned (written), not selected.

use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory_bench::bench::{fact_set, DISTRACTORS};
use modgrad_lm_memory::{CachePolicy, FrozenLm};

fn mean_std(v: &[f32]) -> (f32, f32) {
    let m = v.iter().sum::<f32>() / v.len() as f32;
    (m, (v.iter().map(|x| (x - m).powi(2)).sum::<f32>() / (v.len() - 1).max(1) as f32).sqrt())
}

fn main() {
    let snap = hf_cache_snapshot("HuggingFaceTB/SmolLM3-3B").expect("SmolLM3-3B snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let model = load_hf_llama_family(&snap, 2048, None).unwrap();
    let lm = FrozenLm { model, tok, name: "HuggingFaceTB/SmolLM3-3B".into() };
    let arms: [(&str, CachePolicy); 4] = [
        ("full", CachePolicy::Full),
        ("window-64", CachePolicy::Window(64)),
        ("wh-64+64", CachePolicy::WindowHeavy { window: 64, heavy: 64 }),
        ("window-128", CachePolicy::Window(128)),
    ];
    let mut acc: Vec<Vec<f32>> = vec![Vec::new(); arms.len()];
    for set in 0..3 {
        let facts = fact_set(set);
        let mut text = facts.iter().map(|f| f.statement.as_str()).collect::<Vec<_>>().join(" ");
        let mut filler = String::new();
        while lm.encode(&filler).len() < 400 {
            for d in DISTRACTORS { filler.push(' '); filler.push_str(d); }
        }
        text.push_str(&filler);
        let toks = lm.encode(&text);
        let mut line = format!("set {set} ({} tokens):", toks.len());
        for (ai, (name, policy)) in arms.iter().enumerate() {
            let caches = lm.stream(&toks, 32, *policy);
            let mut correct = 0usize;
            for f in &facts {
                let prompt = lm.encode(&format!("\nQ: {}\nA:", f.question));
                let conts: Vec<Vec<u32>> = f.candidates.iter().map(|c| lm.encode(&format!(" {c}"))).collect();
                let s = lm.score_cached(&caches, &prompt, &conts);
                correct += ((0..s.len()).max_by(|&a, &b| s[a].total_cmp(&s[b])).unwrap() == 0) as usize;
            }
            line.push_str(&format!("  {name} {correct}/30"));
            acc[ai].push(correct as f32 / 30.0);
        }
        eprintln!("{line}");
    }
    println!("E3 results (3 sets × 30 questions, chance 25%)");
    let stats: Vec<(f32, f32)> = acc.iter().map(|v| mean_std(v)).collect();
    for ((name, _), (m, s)) in arms.iter().zip(&stats) { println!("  {name:11} {:5.1}% ± {:4.1}", m * 100.0, s * 100.0); }
    let (full, w64, wh, w128) = (stats[0], stats[1], stats[2], stats[3]);
    let pooled = ((wh.1.powi(2) + w64.1.powi(2)) / 2.0).sqrt();
    let gap = wh.0 - w64.0;
    let verdict = if gap > 0.10 && gap > 2.0 * pooled { "WH BEATS WINDOW" }
        else if -gap > 0.10 && -gap > 2.0 * pooled { "WH LOSES" } else { "NO DIFFERENCE" };
    let closed = if full.0 > w64.0 { (wh.0 - w64.0) / (full.0 - w64.0) } else { 0.0 };
    println!("PRIMARY WH − WINDOW-64 = {:+.1} points, pooled std {:.1} → {verdict}; WH − WINDOW-128 = {:+.1}; WH closes {:.0}% of the WINDOW→FULL gap",
        gap * 100.0, pooled * 100.0, (wh.0 - w128.0) * 100.0, closed * 100.0);
}
