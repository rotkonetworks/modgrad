//! C26 (ctm-lm.md §16): from two-hop recall to answers. C25's recallers on
//! its 128 two-hop test questions (the last 16 episodes of
//! benchmarks/c24_twohop), read by SmolLM3-3B as C23: 5 recalled lines as
//! notes before the question, open generation (12 tokens, the gold answer
//! in them).
//!   cargo run --release -p modgrad-lm-memory-bench --features rocm --bin c26_twohop_answer -- <dump dir>...
//!
//! Dumps from `c25_two_hop` with C25_DUMP, C25j jP's setup (C25_GOLD=1
//! C25_FEEDPROJ=1 C25_FEED=1 …), one dir per seed. Arms, 5 lines each in
//! recall order:
//! - BM25: its top 5 (the question as query).
//! - ONE: the one-tick reader (the K1 arm) at K1, top 5.
//! - CUE+ONE: BM25's top line, then ONE's top 4 other lines (a control:
//!   the cue without the ticks).
//! - PIPE: BM25's top line, then the gold-trained loop fed it (C25j's bm25
//!   eval) at K4, top 4 other lines.
//! Seed-free: NONE (no notes), GOLD (the hop-1 and hop-2 lines).
//!
//! PRE-REGISTERED (2026-10-27, before running; dumps of seeds 0 and 1):
//! - TICKS PAY IN ANSWERS if PIPE (two-seed mean) ≥ max(BM25, ONE,
//!   CUE+ONE) + 3.
//! - Predictions: NONE ≈ 3, GOLD ≈ 60, BM25 ≈ 35, ONE ≈ 38, CUE+ONE ≈ 40,
//!   PIPE ≈ 42 (NO, the margin over CUE+ONE under 3).
//!
//! RESULT (2026-10-27; benchmarks/c26_twohop_answer/result.txt): TICKS PAY
//! IN ANSWERS, NO. PIPE 21.1 / 23.4 → 22.3; CUE+ONE 24.2 / 19.5 → 21.9;
//! BM25 21.1; ONE 23.4 / 18.0 → 20.7. NONE 0.0, GOLD 33.6. All my
//! predictions were high: the reader is the cap. Handed the hop-1 and hop-2
//! lines, the 3B answers a third of the two-hop questions (C23's one-hop
//! GOLD 55.2), and every recaller sits within 2 points of the rest, so
//! PIPE's hop-2 @1 gain (C25j 40.6 vs 34.4) doesn't reach the answers.
//!
//! PRE-REGISTERED C26b (2026-10-27, before running; written after reading
//! the GOLD arm's generations, C26_SHOW=1 → gold_show.tsv: at 24 tokens it
//! answers 65 of the first 104, who 22/26, where 14/26, when 3/16, the
//! "when" misses mostly "May 2" for "2026-05-02" or cut off; so open
//! generation at 12 tokens with substring match scores format, not
//! reading). Same dumps and arms, C26_MC=1: each question's answer and its
//! 3 distractors (from the episode) scored as the reply, mean log-prob per
//! token; right if the answer is the most likely (chance 25).
//! - READER OK if GOLD ≥ 70.
//! - TICKS PAY IN ANSWERS (C26's bar) if PIPE ≥ max(BM25, ONE, CUE+ONE) + 3.
//! - Predictions: NONE ≈ 35, GOLD ≈ 80, BM25 ≈ 55, ONE ≈ 57, CUE+ONE ≈ 58,
//!   PIPE ≈ 60 (NO).
//!
//! RESULT C26b (2026-10-27; benchmarks/c26_twohop_answer/result_c26b.txt):
//! READER OK YES, TICKS PAY IN ANSWERS NO. NONE 31.2, GOLD 74.2. PIPE 56.2
//! / 63.3 → 59.8; BM25 58.6 (both seeds); ONE 60.2 / 53.1 → 56.6; CUE+ONE
//! 57.8 / 55.5 → 56.6. PIPE leads by 1.2 of the 3 needed, and its better
//! seed is the one with the weaker hop-2 @1 (37.5 vs 43.8): at 128
//! questions (SD ≈ 4.4 per arm) the answers don't separate the recallers.
//! The reader leaves 14–18 points between any recaller's 5 lines and the
//! gold pair. (Open generation's GOLD at 24 tokens, gold_show.tsv: 77/128.)

use std::collections::HashMap;

use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::{FrozenLm, LmInputs};

fn main() {
    let dirs: Vec<String> = std::env::args().skip(1).collect();
    assert!(!dirs.is_empty(), "dump dirs");
    // Question text → answer, from every two-hop batch (C25_EXTRA's too).
    let mut answer: HashMap<String, String> = HashMap::new();
    // C26b: the answer then its 3 distractors, as written.
    let mut choices: HashMap<String, Vec<String>> = HashMap::new();
    for f in ["benchmarks/c24_twohop", "benchmarks/c25_twohop_more"].iter().flat_map(|d| std::fs::read_dir(d).unwrap().filter_map(|e| e.ok()).map(|e| e.path())) {
        if f.extension().map_or(true, |x| x != "json") { continue; }
        let raw: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&f).unwrap()).unwrap();
        for e in raw["structured_output"]["episodes"].as_array().unwrap() {
            for q in e["questions"].as_array().unwrap() {
                answer.insert(q["text"].as_str().unwrap().to_string(), q["answer"].as_str().unwrap().trim().to_lowercase());
                choices.insert(q["text"].as_str().unwrap().to_string(), std::iter::once(&q["answer"]).chain(q["distractors"].as_array().unwrap())
                    .map(|x| x.as_str().unwrap().trim().to_string()).collect());
            }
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
    // C26b (C26_MC=1): multiple choice, the answer and its 3 distractors
    // scored as the reply (mean log-prob per token); right if the answer is
    // the most likely.
    let mc = std::env::var("C26_MC").is_ok();
    let ask = |notes: &[String], q: &str, gold: &str| -> bool {
        let n: String = notes.iter().map(|l| format!("{l}\n")).collect();
        let p = lm.encode(&format!("{n}User: {q}\nAssistant:"));
        if mc {
            let conts: Vec<Vec<u32>> = choices[q].iter().map(|c| lm.encode(&format!(" {c}"))).collect();
            let sc = lm.score(&p, &conts, &LmInputs::default());
            return (1..sc.len()).all(|i| sc[0] > sc[i]);
        }
        lm.generate(&p, &LmInputs::default(), 12, &stop).to_lowercase().contains(gold)
    };
    let strs = |v: &serde_json::Value| -> Vec<String> { v.as_array().unwrap().iter().map(|x| x.as_str().unwrap().to_string()).collect() };
    // The cue, then the first 4 of `rest` that aren't it.
    let cued = |cue: &str, rest: &[String]| -> Vec<String> {
        std::iter::once(cue.to_string()).chain(rest.iter().filter(|l| *l != cue).take(4).cloned()).collect()
    };
    // C26_SHOW=1: the GOLD arm's generations on the first dump, and stop.
    if std::env::var("C26_SHOW").is_ok() {
        let path = format!("{}/K1_seed0.jsonl", dirs[0]);
        for l in std::fs::read_to_string(path).unwrap().lines() {
            let o: serde_json::Value = serde_json::from_str(l).unwrap();
            let q = o["question"].as_str().unwrap();
            let n: String = strs(&o["gold"]).iter().map(|l| format!("{l}\n")).collect();
            let g = lm.generate(&lm.encode(&format!("{n}User: {q}\nAssistant:")), &LmInputs::default(), 24, &stop);
            println!("{}\t{q}\t{}\t{}", g.to_lowercase().contains(&answer[q]) as u8, answer[q], g.replace('\n', " "));
        }
        return;
    }
    if mc { println!("C26b two-hop answers, reader {name}; multiple choice (answer + 3 distractors, mean log-prob)"); }
    else { println!("C26 two-hop answers, reader {name}; open generation (gold in 12 tokens)"); }
    let mut seed_free_done = false;
    let mut by_arm: HashMap<&str, Vec<f32>> = HashMap::new();
    for dir in &dirs {
        let read = |f: &str| -> Vec<serde_json::Value> {
            let path = std::fs::read_dir(dir).unwrap().filter_map(|e| e.ok()).map(|e| e.path())
                .find(|p| p.file_name().unwrap().to_str().unwrap().starts_with(f)).unwrap_or_else(|| panic!("{dir}: no {f}*"));
            std::fs::read_to_string(path).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect()
        };
        let (one, chain, fed) = (read("K1_seed"), read("CHAIN_seed"), read("CHAIN_bm25_seed"));
        // C26_N: the first N questions only (a smoke run).
        let lim: usize = std::env::var("C26_N").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX);
        let (one, chain, fed) = (&one[..lim.min(one.len())], &chain[..lim.min(chain.len())], &fed[..lim.min(fed.len())]);
        let arms = ["BM25", "ONE", "CUE+ONE", "PIPE"];
        let mut hits = [0usize; 4];
        let (mut none, mut gold) = (0usize, 0usize);
        for ((o, c), f) in one.iter().zip(chain.iter()).zip(fed.iter()) {
            let q = o["question"].as_str().unwrap();
            assert!(c["question"].as_str() == Some(q) && f["question"].as_str() == Some(q), "dumps out of step");
            let ans = &answer[q];
            let bm = strs(&o["bm25"]);
            let one5 = strs(&o["top5_k1"]);
            let notes = [bm.clone(), one5.clone(), cued(&bm[0], &one5), cued(&bm[0], &strs(&f["top5_k4"]))];
            for (h, n) in hits.iter_mut().zip(&notes) { *h += ask(n, q, ans) as usize; }
            if !seed_free_done {
                none += ask(&[], q, ans) as usize;
                gold += ask(&strs(&o["gold"]), q, ans) as usize;
            }
        }
        let n = one.len() as f32;
        if !seed_free_done {
            println!("NONE      {:5.1}", 100.0 * none as f32 / n);
            println!("GOLD      {:5.1}", 100.0 * gold as f32 / n);
            seed_free_done = true;
        }
        for (arm, h) in arms.iter().zip(hits) {
            println!("{arm:9} {:5.1}   ({dir})", 100.0 * h as f32 / n);
            by_arm.entry(arm).or_default().push(100.0 * h as f32 / n);
        }
    }
    let mean = |a: &str| { let v = &by_arm[a]; v.iter().sum::<f32>() / v.len() as f32 };
    let (b, o, co, pi) = (mean("BM25"), mean("ONE"), mean("CUE+ONE"), mean("PIPE"));
    println!("means: BM25 {b:.1}, ONE {o:.1}, CUE+ONE {co:.1}, PIPE {pi:.1}");
    println!("TICKS PAY IN ANSWERS: {} (PIPE {pi:.1} vs best other {:.1})", if pi >= b.max(o).max(co) + 3.0 { "YES" } else { "NO" }, b.max(o).max(co));
}
