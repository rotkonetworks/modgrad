//! C23 (ctm-lm.md §16): from recall to answers. C22's recallers, read by
//! SmolLM3-3B: the top 5 recalled lines as notes before the question, open
//! generation (12 tokens, the gold answer in them). The test questions are
//! C15–C22's (the last 16 generated episodes, 192 questions).
//!   cargo run --release -p modgrad-lm-memory-bench --features rocm --bin c23_answer -- <dump dir>...
//!
//! Notes: each line "On <day>, <place>. <line>", one per row, in recall
//! order; prompt "<notes>\nUser: <question>\nAssistant:". Arms per dump
//! dir (one per seed, from `c21_token_recall` with C21_DUMP): BM25 (its top
//! 5), TOK1 fused with BM25, TOK1 + MAXSIM + BM25. Seed-free: NONE (no
//! notes), GOLD (the cited line alone), ORACLE (the whole episode as lived,
//! C15b's 47.9).
//!
//! PRE-REGISTERED (2026-10-21, before running; dumps of seeds 0 and 1):
//! - RECALL PAYS if THREE's open accuracy (two-seed mean) ≥ BM25's + 5.
//! - Predictions: NONE ≈ 1, ORACLE ≈ 48, GOLD ≈ 55, BM25 ≈ 35, THREE ≈ 40
//!   (YES).
//!
//! RESULT (2026-10-21; benchmarks/c23_answer/result.txt): RECALL PAYS, YES.
//! THREE 48.2 (49.5 / 46.9) vs BM25 42.7 (both seeds), +5.5. TOK1+BM25 42.4.
//! NONE 1.0, ORACLE 51.0, GOLD 55.2. Five recalled lines read about as well
//! as the whole episode (48.2 vs 51.0); the ceiling with the right line is
//! 55.2, so recall leaves 7 points and the 3B reader leaves 45. The fused
//! TOK1 alone gains nothing over BM25 at answer time, unlike at recall (C21).

use std::collections::HashMap;

use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::{FrozenLm, LmInputs};

fn main() {
    let dirs: Vec<String> = std::env::args().skip(1).collect();
    assert!(!dirs.is_empty(), "dump dirs");
    // The held-out episodes: question text → (answer, the episode as lived).
    let mut files: Vec<_> = std::fs::read_dir("benchmarks/c13_sonnet").unwrap().filter_map(|e| e.ok()).map(|e| e.path())
        .filter(|p| p.extension().map_or(false, |x| x == "json")).collect();
    files.sort();
    let mut eps = Vec::new();
    for f in files {
        let raw: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&f).unwrap()).unwrap();
        eps.extend(raw["structured_output"]["episodes"].as_array().unwrap().iter().cloned());
    }
    let mut truth: HashMap<String, (String, String)> = HashMap::new();
    for e in &eps[eps.len() - 16..] {
        let lived: String = e["sessions"].as_array().unwrap().iter().map(|s| format!("On {}, {}.\n{}\n", s["day"].as_str().unwrap(), s["place"].as_str().unwrap(),
            s["lines"].as_array().unwrap().iter().map(|l| format!("User: {}", l["text"].as_str().unwrap())).collect::<Vec<_>>().join("\n"))).collect();
        for q in e["questions"].as_array().unwrap() {
            truth.insert(q["text"].as_str().unwrap().to_string(), (q["answer"].as_str().unwrap().trim().to_lowercase(), lived.clone()));
        }
    }
    let name = "HuggingFaceTB/SmolLM3-3B";
    let snap = hf_cache_snapshot(name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    #[allow(unused_mut)]
    let mut model = load_hf_llama_family_bf16(&snap, 4096, None).unwrap();
    #[cfg(feature = "rocm")]
    { model.upload_weights_to_device().expect("upload"); }
    let lm = FrozenLm { model, tok, name: name.into() };
    let stop = lm.encode("\nUser:");
    let ask = |notes: &str, q: &str, gold: &str| -> bool {
        let p = lm.encode(&format!("{notes}User: {q}\nAssistant:"));
        lm.generate(&p, &LmInputs::default(), 12, &stop).to_lowercase().contains(gold)
    };
    let notes = |ls: &[serde_json::Value]| -> String { ls.iter().map(|l| format!("{}\n", l.as_str().unwrap())).collect() };
    println!("C23 answers, reader {name}; open generation (gold in 12 tokens)");
    let mut seed_free_done = false;
    let mut by_arm: HashMap<String, Vec<f32>> = HashMap::new();
    for dir in &dirs {
        let read = |arm: &str| -> Vec<serde_json::Value> { std::fs::read_to_string(format!("{dir}/{arm}.jsonl")).expect("dump").lines().map(|l| serde_json::from_str(l).unwrap()).collect() };
        let (bm, tk) = (read("BM25"), read("TOK1"));
        let mut hits: Vec<(&str, usize)> = vec![("BM25", 0), ("TOK1+BM25", 0), ("THREE", 0)];
        let (mut none, mut gold, mut oracle) = (0usize, 0usize, 0usize);
        for (b, t) in bm.iter().zip(&tk) {
            let q = t["question"].as_str().unwrap();
            assert_eq!(b["question"].as_str().unwrap(), q, "dumps out of step");
            let (ans, lived) = &truth[q];
            hits[0].1 += ask(&notes(b["alone"].as_array().unwrap()), q, ans) as usize;
            hits[1].1 += ask(&notes(t["fused"].as_array().unwrap()), q, ans) as usize;
            hits[2].1 += ask(&notes(t["three"].as_array().unwrap()), q, ans) as usize;
            if !seed_free_done {
                none += ask("", q, ans) as usize;
                gold += ask(&format!("{}\n", t["gold"].as_str().unwrap()), q, ans) as usize;
                oracle += ask(lived, q, ans) as usize;
            }
        }
        let n = tk.len() as f32;
        if !seed_free_done {
            println!("NONE      {:5.1}", 100.0 * none as f32 / n);
            println!("GOLD      {:5.1}", 100.0 * gold as f32 / n);
            println!("ORACLE    {:5.1}", 100.0 * oracle as f32 / n);
            seed_free_done = true;
        }
        for (arm, h) in &hits {
            println!("{arm:9} {:5.1}   ({dir})", 100.0 * *h as f32 / n);
            by_arm.entry(arm.to_string()).or_default().push(100.0 * *h as f32 / n);
        }
    }
    let mean = |a: &str| { let v = &by_arm[a]; v.iter().sum::<f32>() / v.len() as f32 };
    let (b, t3) = (mean("BM25"), mean("THREE"));
    println!("means: BM25 {b:.1}, TOK1+BM25 {:.1}, THREE {t3:.1}", mean("TOK1+BM25"));
    println!("RECALL PAYS: {} (THREE {t3:.1} vs BM25 {b:.1})", if t3 >= b + 5.0 { "YES" } else { "NO" });
}
