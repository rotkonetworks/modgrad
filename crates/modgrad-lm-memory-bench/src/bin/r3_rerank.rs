//! R3 (ctm-lm.md §15): retrieval past keywords on real conversation, by
//! spending the frozen 3B model at read time. R1: BM25 coverage@10 49.0,
//! the agent's 360M MaxSim 43.3; 3B reader F1 none 8.6 / oracle 44.3 /
//! BM25-10 22.9; multi-hop questions almost never have all evidence in the
//! top 10 (7.1). Two read-time mechanisms (`modgrad_lm_memory::rerank`):
//! a prompted relevance judge over the first stage's top 30, and iterative
//! recall (the model reads the first 5 found and writes one follow-up query).
//!   cargo run --release --features rocm -p modgrad-lm-memory-bench --bin r3_rerank
//!   R3_DATA (path to locomo10.json), R3_GPU=1, R3_OUT (per-question jsonl)
//!
//! PRE-REGISTERED (written 2026-10-19, before the first run):
//! - LoCoMo as R1 (categories 1, 2, 4; 1444 questions; R1's turn text). The
//!   READING SUBSET is R1's: 40 questions per conversation, R1's seeds (400).
//! - First stage: BM25 (R1's). R2 (BM25/3B-MaxSim fusion) has not run yet,
//!   so it is not used; if fusion later beats BM25, reranking it is R3b.
//! - RERANK (subset only, cost: 30 judge passes per question): the BM25 top
//!   30, each scored by SmolLM3-3B as log P(" yes") − log P(" no") after
//!   `JUDGE_SHOTS` (4 generic worked examples, 2 yes / 2 no, none from
//!   LoCoMo) + "Turn: On <date>: <turn>\nQuestion: <q>\nDoes the turn help
//!   answer the question? Answer:"; sorted by that score (ties: BM25 order).
//! - HOP (all 1444): the BM25 top 5 as notes ("On <date>: <turn>", time
//!   order) after `FOLLOW_UP_SHOTS` (one generic example), "What else should
//!   be looked up to answer the question? One short search query:", greedy
//!   ≤ 24 tokens, one line; BM25 over that query alone; merged = BM25 top 5,
//!   then the follow-up's ranking, then BM25's, deduplicated, 10.
//! - RERANK+HOP (subset): as HOP with the reranked top 5 as head and notes.
//! - Metrics: coverage@10 (all evidence turns in the 10) and evidence
//!   recall@10 (mean share of a question's evidence turns in the 10), by
//!   category (multi-hop / temporal / single-hop) and all. BM25@30 on the
//!   subset is RERANK's ceiling. Reader F1 (R1's reader: SmolLM3-3B, notes in
//!   time order via `TextRead`, "Q: …\nA:", greedy ≤ 24) on the subset for
//!   BM25-10, RERANK-10, HOP-10, RERANK+HOP-10.
//! - Bars. RERANK BEATS KEYWORDS if RERANK coverage@10 ≥ BM25@10 + 5 on the
//!   subset (not + 10: the ceiling BM25@30 is ≈ BM25@10 + 9 by R1's @25).
//!   HOP HELPS MULTI-HOP if HOP's multi-hop evidence recall@10 ≥ BM25's + 5
//!   (all 1444; coverage is near floor for multi-hop, so recall is the
//!   measure). READING GAINS if the best arm's F1 ≥ BM25-10 + 3.
//! - Predictions: RERANK coverage@10 ≈ 54 vs BM25 ≈ 49 (ceiling ≈ 58): YES,
//!   barely; RERANK F1 ≈ 26 vs 23. HOP: the follow-up mostly restates the
//!   question, multi-hop recall +2 → NO; HOP overall coverage@10 falls (≈ 45:
//!   it gives up BM25's ranks 6–10); RERANK+HOP ≈ RERANK − 2. READING GAINS:
//!   YES via RERANK.
//! - Amendment (2026-10-19, before any metric was seen): the first launch
//!   ran at ~40 s per question (≈ 13 h); it was stopped after 45 questions,
//!   unread. The judge now runs `JUDGE_SHOTS` once and continues each
//!   candidate from its K/V cache (`FrozenLm::next_logprobs_cached`; the
//!   shots and the candidate are tokenized separately). Design unchanged.
//!
//! RESULT (2026-10-19, 4.2 h on GPU; 1443 questions load, BM25 matches R1):
//! all three bars YES. Coverage@10 (multi-hop / temporal / single-hop |
//! all), subset of 400: BM25 5.3 / 56.7 / 58.1 | 47.8; BM25@30 (ceiling)
//! 56.8; RERANK 7.9 / 62.2 / 68.8 | 55.8 (+8.0, YES; 98% of its ceiling);
//! HOP 52.0; RERANK+HOP 10.5 / 64.4 / 70.9 | 58.0 (above the ceiling: the
//! follow-up reaches past BM25's top 30). All 1443: BM25 49.0, HOP 53.2;
//! multi-hop evidence recall@10 BM25 21.0 → HOP 26.9 (+5.9, YES; coverage
//! 7.1 → 10.3). Token F1 (subset): BM25-10 22.9, RERANK-10 25.3, HOP-10
//! 22.6, RERANK+HOP-10 26.0 (YES by 0.1; paired differences vs BM25: +2.4
//! ± 1.1, −0.3 ± 0.9, +3.1 ± 1.1 s.e.). Wrong predictions: HOP was to
//! restate the question and lose BM25's ranks 6–10 (≈ 45); it gained 4.2
//! coverage overall and on every category. RERANK+HOP was to trail RERANK;
//! it leads by 2.2. RERANK coverage was as predicted (55.8 vs ≈ 54), F1
//! slightly under (25.3 vs ≈ 26). Retrieval gains turn into reading gains
//! at about a third the rate: +10 coverage → +3 F1, oracle still 44.

use std::io::Write as _;

use modgrad_compute::neuron::SimpleRng;
use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::rerank::{merge_hop, order_by, FollowUp, LmFollowUp, LmJudge, Rerank, FOLLOW_UP_SHOTS, JUDGE_SHOTS};
use modgrad_lm_memory::{FrozenLm, ReadPath, Recalled, TextRead};
use modgrad_lm_memory_bench::locomo::{f1, load as load_locomo, Bm25, Conv};

fn load(name: &str, gpu: bool) -> FrozenLm {
    let snap = hf_cache_snapshot(name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    #[allow(unused_mut)]
    let mut model = load_hf_llama_family_bf16(&snap, 4096, None).unwrap();
    if gpu {
        #[cfg(feature = "rocm")]
        { model.upload_weights_to_device().expect("upload"); }
        #[cfg(not(feature = "rocm"))]
        panic!("R3_GPU needs --features rocm");
    }
    FrozenLm { model, tok, name: name.into() }
}

/// (coverage, recall) sums and count, per category.
#[derive(Default, Clone, Copy)]
struct Acc { cov: f32, rec: f32, n: usize }
impl Acc {
    fn add(&mut self, got: &[usize], ev: &[usize]) {
        let hit = ev.iter().filter(|e| got.contains(e)).count();
        self.cov += (hit == ev.len()) as u8 as f32;
        self.rec += hit as f32 / ev.len() as f32;
        self.n += 1;
    }
}
fn sum(v: &[Acc; 3]) -> Acc { v.iter().fold(Acc::default(), |a, b| Acc { cov: a.cov + b.cov, rec: a.rec + b.rec, n: a.n + b.n }) }

fn note(c: &Conv, i: usize) -> String { format!("On {}: {}", c.turns[i].date, c.turns[i].text) }
fn notes(c: &Conv, sel: &[usize]) -> Vec<String> {
    let mut s = sel.to_vec();
    s.sort_unstable();
    s.iter().map(|&i| note(c, i)).collect()
}

fn main() {
    let data = std::env::var("R3_DATA").expect("R3_DATA = path to locomo10.json");
    let gpu = std::env::var("R3_GPU").is_ok_and(|v| v == "1");
    let mut out = std::env::var("R3_OUT").ok().map(|p| std::fs::File::create(p).expect("R3_OUT"));
    let cats = [1u64, 2, 4];
    let convs = load_locomo(&data, &cats);
    let big = load("HuggingFaceTB/SmolLM3-3B", gpu);
    let stop = big.encode("\n");
    let judge = LmJudge::new(&big, JUDGE_SHOTS);
    let hop = LmFollowUp { lm: &big, shots: FOLLOW_UP_SHOTS, max_new: 24 };
    // Coverage arms: (name, on all questions?).
    const COV: [(&str, bool); 7] = [("BM25@10", true), ("HOP@10", true), ("BM25@10", false), ("BM25@30", false), ("RERANK@10", false), ("HOP@10", false), ("RERANK+HOP@10", false)];
    const READ: [&str; 4] = ["BM25-10", "RERANK-10", "HOP-10", "RERANK+HOP-10"];
    let mut cov = [[Acc::default(); 3]; 7];
    let mut f1s = [[(0f32, 0usize); 3]; 4];
    println!("R3 LoCoMo: BM25 first stage; SmolLM3-3B relevance judge over the top 30; one follow-up query; reader SmolLM3-3B");
    let t_all = std::time::Instant::now();
    for (ci, c) in convs.iter().enumerate() {
        let t0 = std::time::Instant::now();
        let n = c.turns.len();
        let bm = Bm25::new(&c.turns.iter().map(|t| t.text.clone()).collect::<Vec<_>>());
        let mut rng = SimpleRng::new(0x51_0000 + ci as u64);
        let mut order: Vec<usize> = (0..c.questions.len()).collect();
        for i in (1..order.len()).rev() { let j = rng.below(i + 1); order.swap(i, j); }
        let read_set: Vec<usize> = order.iter().copied().take(40).collect();
        for (qi, q) in c.questions.iter().enumerate() {
            let cat = cats.iter().position(|x| *x == q.category).unwrap();
            let r_bm = bm.rank(&q.text);
            let head: Vec<usize> = r_bm[..5.min(n)].to_vec();
            let tg = std::time::Instant::now();
            let fq = hop.follow_up(&q.text, &notes(c, &head));
            if std::env::var("R3_TIMING").is_ok() { eprintln!("  follow-up: {:.1}s", tg.elapsed().as_secs_f32()); }
            let second = if fq.trim().is_empty() { Vec::new() } else { bm.rank(&fq) };
            let hop10 = merge_hop(&r_bm, &second, 5, 10);
            let bm10 = &r_bm[..10.min(n)];
            cov[0][cat].add(bm10, &q.evidence);
            cov[1][cat].add(&hop10, &q.evidence);
            let mut rec = serde_json::json!({"conv": ci, "q": qi, "cat": q.category, "question": q.text, "answer": q.answer,
                "evidence": q.evidence, "bm25": &r_bm[..30.min(n)], "follow_up": fq, "hop": hop10});
            if read_set.contains(&qi) {
                let top30: Vec<usize> = r_bm[..30.min(n)].to_vec();
                let tj = std::time::Instant::now();
                let s = judge.scores(&q.text, &top30.iter().map(|&i| note(c, i)).collect::<Vec<_>>());
                if qi == read_set[0] || std::env::var("R3_TIMING").is_ok() { eprintln!("  judge 30 candidates: {:.1}s", tj.elapsed().as_secs_f32()); }
                let rr = order_by(&top30, &s);
                let rr_head: Vec<usize> = rr[..5.min(rr.len())].to_vec();
                let fq2 = hop.follow_up(&q.text, &notes(c, &rr_head));
                let second2 = if fq2.trim().is_empty() { Vec::new() } else { bm.rank(&fq2) };
                let rrhop10 = merge_hop(&rr, &second2, 5, 10);
                let rr10 = &rr[..10.min(rr.len())];
                cov[2][cat].add(bm10, &q.evidence);
                cov[3][cat].add(&top30, &q.evidence);
                cov[4][cat].add(rr10, &q.evidence);
                cov[5][cat].add(&hop10, &q.evidence);
                cov[6][cat].add(&rrhop10, &q.evidence);
                let prompt = big.encode(&format!("Q: {}\nA:", q.text));
                let sets: [&[usize]; 4] = [bm10, rr10, &hop10, &rrhop10];
                let mut answers = Vec::new();
                for (a, sel) in sets.iter().enumerate() {
                    let r = Recalled { texts: notes(c, sel), ..Default::default() };
                    let ans = big.generate(&prompt, &TextRead.inputs(&big, &r), 24, &stop);
                    let f = &mut f1s[a][cat];
                    f.0 += f1(&ans, &q.answer);
                    f.1 += 1;
                    answers.push(ans);
                }
                if qi == read_set[0] {
                    eprintln!("  {} (gold {:?}) follow-up {fq:?} / {fq2:?}", q.text, q.answer);
                    for (a, ans) in answers.iter().enumerate() { eprintln!("    [{}] {ans:?}", READ[a]); }
                }
                rec["judge"] = serde_json::json!(s);
                rec["rerank"] = serde_json::json!(rr);
                rec["follow_up_rr"] = serde_json::json!(fq2);
                rec["rerank_hop"] = serde_json::json!(rrhop10);
                rec["answers"] = serde_json::json!(answers);
            }
            if let Some(f) = out.as_mut() { writeln!(f, "{rec}").unwrap(); }
        }
        eprintln!("conversation {ci}: {n} turns, {} questions ({:.0}s, total {:.0}s)", c.questions.len(), t0.elapsed().as_secs_f32(), t_all.elapsed().as_secs_f32());
    }
    let pct = |x: f32, n: usize| 100.0 * x / n.max(1) as f32;
    println!("coverage@k / evidence recall@k, multi-hop / temporal / single-hop | all  (n)");
    for (a, (nm, all_q)) in COV.iter().enumerate() {
        let v = &cov[a];
        let s = sum(v);
        println!("  {:5} {nm:14} cov {:5.1} {:5.1} {:5.1} | {:5.1}   rec {:5.1} {:5.1} {:5.1} | {:5.1}  ({})", if *all_q { "all" } else { "subset" },
            pct(v[0].cov, v[0].n), pct(v[1].cov, v[1].n), pct(v[2].cov, v[2].n), pct(s.cov, s.n),
            pct(v[0].rec, v[0].n), pct(v[1].rec, v[1].n), pct(v[2].rec, v[2].n), pct(s.rec, s.n), s.n);
    }
    println!("token F1 (subset), multi-hop / temporal / single-hop | all:");
    let fall = |v: &[(f32, usize); 3]| pct(v.iter().map(|x| x.0).sum(), v.iter().map(|x| x.1).sum());
    for (a, nm) in READ.iter().enumerate() {
        let v = &f1s[a];
        println!("  {nm:14} {:5.1} {:5.1} {:5.1} | {:5.1}", pct(v[0].0, v[0].1), pct(v[1].0, v[1].1), pct(v[2].0, v[2].1), fall(v));
    }
    let (bm_s, rr_s) = (sum(&cov[2]), sum(&cov[4]));
    let (bm_c, rr_c) = (pct(bm_s.cov, bm_s.n), pct(rr_s.cov, rr_s.n));
    println!("RERANK@10 {rr_c:.1} vs BM25@10 {bm_c:.1} (subset) → RERANK BEATS KEYWORDS: {}", if rr_c >= bm_c + 5.0 { "YES" } else { "NO" });
    let (bm_m, hop_m) = (pct(cov[0][0].rec, cov[0][0].n), pct(cov[1][0].rec, cov[1][0].n));
    println!("HOP multi-hop recall@10 {hop_m:.1} vs BM25 {bm_m:.1} (all) → HOP HELPS MULTI-HOP: {}", if hop_m >= bm_m + 5.0 { "YES" } else { "NO" });
    let best = (1..4).map(|a| fall(&f1s[a])).fold(f32::NEG_INFINITY, f32::max);
    println!("best arm F1 {best:.1} vs BM25-10 {:.1} → READING GAINS: {}", fall(&f1s[0]), if best >= fall(&f1s[0]) + 3.0 { "YES" } else { "NO" });
}
