//! C16 (ctm-lm.md §16): the CTM as the recaller. A store that is read well
//! once the right turns are picked exists (E15–E17); what fails at scale is
//! the picking (E9 MOMENT-ALL at chance, C0 RETRIEVE 32.4, C15c). Here the
//! brain gets a question, then a pool of stored lines, and its pointer
//! attention over the pool is the recall: no slots, no LM read, only "which
//! line holds the answer".
//!   cargo run --release -p modgrad-lm-memory-bench --bin c16_recall
//!
//! Store: each line of the generated episodes (benchmarks/c13_sonnet) as
//! one row, the mean of its block-22 rows read in its episode (360M). The
//! question as its own block-22 rows, read alone. Pool: the question's
//! episode and 7 others (~120 lines); gold: the line the generator cited.
//! Train on the first 184 episodes, test on the last 16 (C15's split; the
//! test pool is the question's episode and the next 7 test episodes).
//!
//! Arms:
//! - BM25 over the line's text with its session header ("On <day>, <place>.").
//! - COS: untrained cosine of the centred mean question row and line rows.
//! - DUAL: learned one-step dot product (query and key projections, 32-d).
//! - TICK1 / TICK4: the brain (CTM + CMM bank 8, 4 pointer slots) thinks
//!   over the question as one chunk, then over the pool as the next; its
//!   pointer attention, mean over slots, scores the lines. 1 or 4 ticks.
//!
//! Rows are centred on the training store's mean line row and scaled to
//! unit rms, for every arm.
//!
//! Loss: −log of the gold line's score (a softmax over the pool). Recall@k
//! = the gold line in the top k; reported @1 and @5.
//!
//! PRE-REGISTERED (2026-10-21, before running; 3000 steps, seed 0; 192 test
//! questions, recall s.e. ≈ 3.5):
//! - CTM RECALLS if TICK4 recall@5 ≥ BM25 + 5 and ≥ DUAL + 5.
//! - TICKS HELP if TICK4 ≥ TICK1 + 5 on recall@5.
//! - Predictions: BM25 ≈ 60, COS ≈ 25, DUAL ≈ 50, TICK1 ≈ TICK4 ≈ 50: NO
//!   and NO (the questions reuse the line's words, which favours BM25).
//! RESULT (seed 0): BM25 56.8 / 74.0 (recall@1 / @5; chance @5 3.4), COS
//! 1.0 / 4.7, DUAL 0.5 / 24.5, TICK1 2.1 / 15.6, TICK4 2.6 / 7.3. CTM
//! RECALLS: NO; TICKS HELP: NO (four ticks worse than one). Predictions
//! right on the verdicts; the learned arms fell far below them (50
//! predicted). DUAL's held-out loss sat at the clamp (−ln 1e-9) throughout:
//! overconfident, it found the episode (24.5 @5 is about 5 random lines of
//! the right episode, ~18 lines) but not the line. From mean block-22 rows
//! and 2208 training questions, no learned scorer comes near lexical
//! matching; untrained, the rows carry no retrieval signal at all (COS).
//!
//! PRE-REGISTERED C16b (2026-10-21, before running; C16_RERANK=20
//! C16_STEPS=20000 C16_LR=3e-4): the learned arms rerank BM25's top 20
//! instead of searching the pool (R3's role, where a 3B judge added +8
//! coverage). Training lists hold the gold line (it replaces the 20th when
//! BM25 missed it); test lists never do, and below the top 20 BM25's order
//! stands. Ceiling: BM25's recall@20.
//! - CTM RERANKS if TICK4 recall@1 ≥ BM25 recall@1 + 5 and ≥ DUAL + 5.
//! - Prediction: NO; TICK4 ≈ DUAL ≈ BM25 − 10 (the rows still lack the
//!   signal; 20 candidates do not create it).
//! RESULT C16b: ceiling (BM25 recall@20) 86.5. BM25 56.8 / 74.0; DUAL
//! 9.4 / 67.2; TICK1 45.8 / 79.7; TICK4 41.1 / 77.6. CTM RERANKS: NO. But
//! both CTM arms lift recall@5 over BM25 (+5.7, +3.6) while losing @1
//! (−11.0, −15.7): they pull the gold line into the top 5 and lose BM25's
//! word-exact top pick. Four ticks again no better than one. Prediction
//! right on the verdict, wrong on the shape (≈ BM25 − 10 on both).
//!
//! PRE-REGISTERED C16c (2026-10-21, before running; C16b's settings plus
//! C16_FUSE=1): fuse the two, reciprocal-rank fusion (k = 60, R2's) of
//! BM25's rank and the learned arm's rank within the top 20.
//! - FUSION HELPS if TICK1+BM25 or TICK4+BM25 recall@1 ≥ BM25 + 5 (61.8).
//! - Prediction: YES, narrowly (≈ 62 @1, ≈ 82 @5); DUAL+BM25 ≈ BM25.
//! RESULT C16c (seed 0): TICK1+BM25 64.1 / 80.7, TICK4+BM25 60.9 / 80.2,
//! DUAL+BM25 55.7 / 73.4, BM25 56.8 / 74.0 (the unfused arms repeat C16b
//! exactly). FUSION HELPS: YES (+7.3 @1, +6.7 @5 for TICK1); the CTM adds
//! what the dual does not. Four ticks still trail one. Prediction right.
//! One seed, 192 questions: a replication is due before it stands.
//!
//! PRE-REGISTERED R3 (2026-10-21, before running): C16c with C16_SEED=1.
//! REPLICATES if TICK1+BM25 or TICK4+BM25 recall@1 ≥ BM25 + 5 again.
//! RESULT R3 (seed 1): TICK1+BM25 57.8 / 78.1, TICK4+BM25 58.9 / 80.2,
//! DUAL+BM25 57.3 / 79.7, BM25 56.8 / 74.0. REPLICATES: NO (+2.1 at best).
//! Seed variance is large: DUAL alone 9.4 / 67.2 on seed 0, 42.2 / 77.6 on
//! seed 1. Two-seed means, fused @1: TICK1 61.0, TICK4 59.9, DUAL 56.5 vs
//! BM25 56.8. What stands: fusing a learned reranker lifts recall@5 by
//! 4–7 on both seeds (BM25 74.0); recall@1 gains are within seed noise.
//!
//! PRE-REGISTERED C17 (2026-10-21, before running; C16c's settings, seed 0,
//! C16_ARMS=ATTN,TICK1,TICK2,TICK4L,TICK4X): why four ticks trail one.
//! ATTN: no CTM; a learned query attends over the question's rows and the
//! pooled row is the pointer query. TICK2: two ticks. TICK4L: four ticks,
//! write-sync decay started at 3 (old ticks weigh e⁻³: the latest
//! dominates, against the equal average at decay 0). TICK4X: four ticks, 3×
//! the steps. All fused with BM25, judged on recall@1.
//! - CTM CORE NEEDED if TICK1+BM25 ≥ ATTN+BM25 + 5.
//! - TICKS CAN HELP if TICK2, TICK4L or TICK4X (+BM25) ≥ TICK1+BM25 + 5.
//! - Predictions: ATTN+BM25 ≈ 62 (CORE: NO); TICK2 ≈ 63, TICK4L ≈ 64,
//!   TICK4X ≈ 62 (TICKS: NO; the questions are one-hop).
//! AMENDED before any C17 result (after R3 showed the seed variance): run
//! seeds 0 and 1, judge both bars on the two-seed means.
//! RESULT C17 (fused recall@1, seed 0 / seed 1 / mean): ATTN 57.3 / 53.6 /
//! 55.5; TICK1 64.1 / 57.8 / 61.0; TICK2 61.5 / 55.2 / 58.4; TICK4L 54.7 /
//! 53.1 / 53.9; TICK4X 60.9 / 61.5 / 61.2 (BM25 56.8). CTM CORE NEEDED: YES
//! by the letter (+5.5 over ATTN on the mean, bar 5; seed 1 alone +4.2):
//! marginal. TICKS CAN HELP: NO. Four ticks with 3× the steps reach one
//! tick's level (and the most stable across seeds): extra ticks cost
//! training, they don't buy recall. Weighting the latest tick (TICK4L) is
//! the worst arm, so the tick average is not what hurts. Predictions: CORE
//! NO (wrong, narrowly); TICKS NO (right).
//!
//! PRE-REGISTERED C19 (2026-10-21, before running): do ticks pay on
//! two-hop questions? When / where questions are two-hop: the cited line,
//! then its session's day or place, a header the line never repeats. C17's
//! TICK1 and TICK4X arms, the same settings (deterministic: totals repeat
//! C17), seeds 0 and 1, recall@1 split by kind (~64 two-hop questions a
//! seed).
//! - TICKS HELP ON TWO-HOP if TICK4X+BM25 two-hop recall@1 ≥ TICK1+BM25 +
//!   8 on the two-seed mean.
//! - Prediction: NO (≈ +2): the store row is the line's own mean, read in
//!   context, so the header is already in it or nowhere; a second hop has
//!   nothing separate to attend to.
//!
//! PRE-REGISTERED C20 (2026-10-21, before running): is the training
//! signal the limit? A learning curve: TICK1 (C17's settings, fused,
//! 20000 steps, 360M rows), C16_TRAIN_EPS = 46, 92, 184 training episodes
//! (≈ 550, 1100, 2208 questions), seeds 0 and 1; 184 repeats C17's TICK1.
//! - DATA-LIMITED if the mean fused recall@1 at 184 ≥ at 92 + 4 (then more
//!   episodes are the next lever; flat means the representation is).
//! - Prediction: 52 / 57 / 61: YES, narrowly.
//! RESULT C17 (fused recall@1, seed 0 / seed 1 / mean): ATTN 57.3 / 53.6 /
//! 55.5; TICK1 64.1 / 57.8 / 61.0; TICK2 61.5 / 55.2 / 58.4; TICK4L 54.7 /
//! 53.1 / 53.9; TICK4X 60.9 / 61.5 / 61.2. CTM CORE NEEDED: YES (+5.5 on
//! the mean, at the bar; both seeds favour TICK1 over ATTN). TICKS CAN
//! HELP: NO (TICK4X +0.2). Favouring the latest tick hurts (TICK4L last);
//! three times the steps brings four ticks level with one, not past it.
//! Predictions: CORE NO wrong, TICKS NO right. The CTM's single step, not
//! its iteration, carries the gain over an attention read.
//!
//! PRE-REGISTERED C18 (2026-10-21, before running): the reader's rows.
//! C16c's setup (rerank BM25's top 20, fused, 20000 steps, lr 3e-4) with
//! the store and question rows from SmolLM3-3B layer 25 (E20's moment
//! layer) instead of the 360M's block 22. Arms DUAL, TICK1, TICK4; seeds 0
//! and 1; two-seed means.
//! - 3B ROWS HELP if the best fused arm's recall@1 ≥ BM25 + 5 (61.8) on
//!   the two-seed mean, and ≥ the same arm's 360M two-seed mean + 3.
//! - Reported too: COS (does the 3B's untrained geometry retrieve?).
//! - Prediction: COS ≈ 10, best fused ≈ 63 (YES, narrowly).
//! RESULT C18 (fused recall@1, seed 0 / 1 / mean): DUAL 55.7 / 58.3 / 57.0,
//! TICK1 60.4 / 60.4 / 60.4, TICK4 56.8 / 57.3 / 57.1 (BM25 56.8; 360M
//! means: TICK1 61.0, TICK4 59.9, DUAL 56.5). 3B ROWS HELP: NO (60.4, bar
//! 61.8; −0.6 against the 360M). The 3B's untrained geometry does carry
//! some retrieval signal (COS 7.8 / 20.8 against 1.0 / 4.7) and its TICK1 is
//! steadier across seeds, but nothing reaches the bar. Fused recall@5 stays
//! ≈ 80 for every learned arm on both readers. With one row per line and
//! 2208 training questions, a bigger reader does not move recall.
//! RESULT C18 (fused recall@1, seed 0 / seed 1 / mean; the 360M's mean
//! from C16c/R3): DUAL 55.7 / 58.3 / 57.0 (360M 56.5); TICK1 60.4 / 60.4 /
//! 60.4 (61.0); TICK4 56.8 / 57.3 / 57.1 (59.9). 3B ROWS HELP: NO (best
//! 60.4 < 61.8, and below the 360M's TICK1). COS 7.8 / 20.8 (360M 1.0 /
//! 4.7). Alone, the dual gains most (41.2 mean @1 vs the 360M's 25.8) but
//! fused that is gone. Prediction wrong (63). The reader's rows are not
//! what limits learned recall here; C19b uses the 360M's.
//!
//! PRE-REGISTERED C19a (2026-10-21, before running; C16_JUDGE=1
//! C16_RERANK=20 C16_ARMS= ; GPU): R3's prompted 3B relevance judge over
//! BM25's top 20, alone and fused. The reference a learned recaller would
//! have to approach, and the teacher C19b would distil.
//! - JUDGE BEATS BM25 if JUDGE or JUDGE+BM25 recall@1 ≥ BM25 + 5.
//! - Prediction: JUDGE ≈ 70 @1, ≈ 85 @5 (YES).
//! RESULT C19a: JUDGE 67.7 / 83.3, JUDGE+BM25 64.6 / 79.2 (BM25 56.8 /
//! 74.0; ceiling 86.5). JUDGE BEATS BM25: YES (+10.9 @1), alone better than
//! fused. Cost: 2754 s on GPU for 192 questions (14 s each, 20 passes of
//! the 3B). Prediction right. Aside: the 3B layer-25 rows, untrained,
//! retrieve a little (COS 7.8 / 20.8, the 360M's 1.0 / 4.7).
//!
//! PRE-REGISTERED C19b (2026-10-21, before labelling or training): distil
//! the judge. Labels (C16_LABEL_OUT): each of the 2208 training questions
//! over a fixed pool (its episode and the next 7 training episodes), the
//! judge's score for each line of BM25's top 20. Training on those fixed
//! pools: target = ½ softmax(judge scores) + ½ one-hot gold over the 20
//! (the gold replaces the 20th when BM25 missed it, with no judge share).
//! Arms TICK1, ATTN, DUAL; rows from C18's winner (the 3B's if 3B ROWS
//! HELP, else the 360M's); seeds 0 and 1; 20000 steps, lr 3e-4.
//! - DISTILLED if the best arm alone reaches recall@1 ≥ JUDGE − 5 (62.7)
//!   or fused ≥ BM25 + 10 (66.8), two-seed means: the judge's 14 s per
//!   question bought by a learned recaller at about 0.01 s.
//! - Prediction: NO (best alone ≈ 50, fused ≈ 61).
//! RESULT C19b (this session's C19b, distinct from the one-hop/two-hop C19;
//! seed 0 / seed 1 / mean, recall@1 alone | fused): TICK1 44.8 / 39.1 /
//! 42.0 | 59.9 / 60.9 / 60.4; ATTN 4.2 / 32.3 / 18.3 | 56.8 / 47.4 / 52.1;
//! DUAL 31.8 / 39.1 / 35.5 | 51.6 / 58.9 / 55.3. DISTILLED: NO (bars 62.7
//! alone, 66.8 fused). Gold-only TICK1 (C17): 43.5 | 61.0, so the judge's
//! graded labels add nothing. Prediction right fused, high alone (50).
//! With data (C13a), the reader's rows (C18), ticks (C17) and labels (C19b)
//! ruled out, what is left is the mean row per line: the judge reads every
//! word against the question; the student sees one average.

use std::collections::HashMap;
use std::time::Instant;

use modgrad_autograd::{Eager, Ops, Tape, Tensor};
use modgrad_compute::neuron::SimpleRng;
use modgrad_ctm::cmm::{CmmConfig, CmmMemory, CtmCoreConfig, Init, ParamStore};
use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::brain::{Brain, BrainConfig};
use modgrad_lm_memory::FrozenLm;
use modgrad_lm_memory::rerank::{LmJudge, Rerank, JUDGE_SHOTS};
use modgrad_lm_memory_bench::locomo::Bm25;
use modgrad_traits::optim::{adam_bias_correction, adamw_update};

const POOL: usize = 8;

/// A stored line: its text with the session header, its row.
struct Line { text: String, row: Vec<f32> }
/// A question: its rows (read alone), its text, the gold line's index in the episode.
struct Q { text: String, rows: Vec<f32>, n: usize, gold: usize }
struct Ep { lines: Vec<Line>, qs: Vec<Q> }

fn episodes(lm: &FrozenLm, dir: &str, layer: usize) -> Vec<Ep> {
    let d = lm.model.config.model_dim.get();
    let mut files: Vec<_> = std::fs::read_dir(dir).expect("data dir").filter_map(|e| e.ok()).map(|e| e.path())
        .filter(|p| p.extension().map_or(false, |x| x == "json")).collect();
    files.sort();
    let mut out = Vec::new();
    for f in files {
        let raw: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&f).unwrap()).unwrap();
        for e in raw["structured_output"]["episodes"].as_array().unwrap() {
            // The episode as lived: header per session, "User: …" per line.
            let mut toks: Vec<u32> = Vec::new();
            let mut spans = Vec::new();
            let mut index: HashMap<(usize, usize), usize> = HashMap::new();
            let mut texts = Vec::new();
            for (si, s) in e["sessions"].as_array().unwrap().iter().enumerate() {
                let head = format!("On {}, {}.", s["day"].as_str().unwrap(), s["place"].as_str().unwrap());
                toks.extend(lm.encode(&format!("{head}\n")));
                for (li, l) in s["lines"].as_array().unwrap().iter().enumerate() {
                    let t = lm.encode(&format!("User: {}\n", l["text"].as_str().unwrap()));
                    index.insert((si, li), spans.len());
                    spans.push((toks.len(), toks.len() + t.len()));
                    texts.push(format!("{head} {}", l["text"].as_str().unwrap()));
                    toks.extend(t);
                }
            }
            let h = lm.token_hidden(&toks, layer);
            let lines = spans.iter().zip(texts).map(|(&(a, b), text)| {
                let mut row = vec![0.0f32; d];
                for r in a..b { for i in 0..d { row[i] += h[r * d + i] / (b - a) as f32; } }
                Line { text, row }
            }).collect();
            let qs = e["questions"].as_array().unwrap().iter().filter_map(|q| {
                let gold = *index.get(&(q["session"].as_u64()? as usize, q["line"].as_u64()? as usize))?;
                let text = q["text"].as_str()?.to_string();
                let t = lm.encode(&format!("User: {text}\n"));
                Some(Q { rows: lm.token_hidden(&t, layer), n: t.len(), text, gold })
            }).collect();
            out.push(Ep { lines, qs });
        }
    }
    out
}

/// A pool: the lines of `eps` (the question's episode first), and the gold index.
fn pool<'a>(all: &'a [Ep], eps: &[usize], gold: usize) -> (Vec<&'a Line>, usize) {
    (eps.iter().flat_map(|&e| all[e].lines.iter()).collect(), gold)
}

fn recall(rank: &[usize], gold: usize, k: usize) -> bool { rank.iter().take(k).any(|&i| i == gold) }
fn argsort(s: &[f32]) -> Vec<usize> { let mut i: Vec<usize> = (0..s.len()).collect(); i.sort_by(|a, b| s[*b].total_cmp(&s[*a])); i }

/// The learned scorers: DUAL (one-step dot product) or the brain with `ticks`.
enum Arm { Dual { q: (usize, usize), k: (usize, usize) }, Attn { u: usize, q: usize, k: usize }, Brain(Brain<CmmMemory>, usize) }

fn scores<O: Ops>(o: &mut O, p: &[O::Val], arm: &Arm, q: &Q, rows: &[f32], c: usize, d: usize) -> O::Val {
    let x = o.constant(Tensor::from_slice(rows, c, d));
    match arm {
        Arm::Dual { q: (qw, _), k: (kw, _) } => {
            let mut m = vec![0.0f32; d];
            for r in 0..q.n { for i in 0..d { m[i] += q.rows[r * d + i] / q.n as f32; } }
            let mq = o.constant(Tensor::from_slice(&m, 1, d));
            let qv = o.linear(&mq, &p[*qw], None);
            let kv = o.linear(&x, &p[*kw], None);
            let dp = 32;
            let sc = o.bmm(&qv, &kv, 1, 1, dp, c, true);
            let sc = o.scalar_mul(&sc, 1.0 / (dp as f32).sqrt());
            o.softmax_rows(&sc)
        }
        Arm::Attn { u, q: qw, k: kw } => {
            // C17 ATTN: no CTM; a learned query attends over the question's
            // rows, the pooled row is the pointer query.
            let qx = o.constant(Tensor::from_slice(&q.rows, q.n, d));
            let a = o.bmm(&p[*u], &qx, 1, 1, d, q.n, true);
            let a = o.scalar_mul(&a, 1.0 / (d as f32).sqrt());
            let a = o.softmax_rows(&a);
            let pooled = o.bmm(&a, &qx, 1, 1, q.n, d, false);
            let qv = o.linear(&pooled, &p[*qw], None);
            let kv = o.linear(&x, &p[*kw], None);
            let sc = o.bmm(&qv, &kv, 1, 1, 32, c, true);
            let sc = o.scalar_mul(&sc, 1.0 / (32f32).sqrt());
            o.softmax_rows(&sc)
        }
        Arm::Brain(b, ticks) => {
            let mut st = b.init(o, p, 1);
            let qx = o.constant(Tensor::from_slice(&q.rows, q.n, d));
            b.chunk_out(o, p, &mut st, &qx, 1, q.n, *ticks);
            b.chunk_out(o, p, &mut st, &x, 1, c, *ticks).ptr_att.expect("pointer")
        }
    }
}

fn main() {
    let env = |k: &str, v: i64| std::env::var(k).ok().and_then(|s| s.parse().ok()).unwrap_or(v);
    let (steps, seed) = (env("C16_STEPS", 3000) as usize, env("C16_SEED", 0) as u64);
    let rerank = env("C16_RERANK", 0) as usize;
    let fuse = env("C16_FUSE", 0) == 1;
    // C20: train on the first C16_TRAIN_EPS training episodes only (their
    // questions and their lines as distractors); the test is unchanged.
    let train_eps = env("C16_TRAIN_EPS", 0) as usize;
    let lr = std::env::var("C16_LR").ok().and_then(|s| s.parse().ok()).unwrap_or(1e-3f32);
    let bm25_rank = |lines: &[&Line], q: &str| -> Vec<usize> { Bm25::new(&lines.iter().map(|l| l.text.clone()).collect::<Vec<_>>()).rank(q) };
    let dir = std::env::var("C16_DATA").unwrap_or_else(|_| "benchmarks/c13_sonnet".into());
    // C18: the reader whose rows make the store (C16_MODEL, C16_LAYER;
    // C16_GPU=1 keeps its weights resident). C16_CACHE=file keeps the rows:
    // read once (C16_READ_ONLY=1 stops there, so the read can hold the GPU
    // lock and the training the CPU lock).
    let name_s = std::env::var("C16_MODEL").unwrap_or_else(|_| "HuggingFaceTB/SmolLM2-360M".into());
    let name = name_s.as_str();
    let layer = env("C16_LAYER", if name.contains("3B") { 25 } else { 22 }) as usize;
    let cache = std::env::var("C16_CACHE").ok();
    let t0 = Instant::now();
    type Raw = Vec<(Vec<(String, Vec<f32>)>, Vec<(String, Vec<f32>, usize, usize)>)>;
    let all: Vec<Ep> = match cache.as_ref().filter(|f| std::path::Path::new(f).exists()) {
        Some(f) => {
            let raw: Raw = bincode::deserialize(&std::fs::read(f).expect("read cache")).expect("decode cache");
            raw.into_iter().map(|(ls, qs)| Ep {
                lines: ls.into_iter().map(|(text, row)| Line { text, row }).collect(),
                qs: qs.into_iter().map(|(text, rows, n, gold)| Q { text, rows, n, gold }).collect(),
            }).collect()
        }
        None => {
            let snap = hf_cache_snapshot(name).expect("snapshot");
            let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
            #[allow(unused_mut)]
            let mut model = load_hf_llama_family_bf16(&snap, 4096, None).unwrap();
            if env("C16_GPU", 0) == 1 {
                #[cfg(feature = "rocm")]
                { model.upload_weights_to_device().expect("upload"); }
                #[cfg(not(feature = "rocm"))]
                panic!("C16_GPU needs --features rocm");
            }
            let lm = FrozenLm { model, tok, name: name.into() };
            let all = episodes(&lm, &dir, layer);
            if let Some(f) = &cache {
                let raw: Raw = all.iter().map(|e| (e.lines.iter().map(|l| (l.text.clone(), l.row.clone())).collect(),
                    e.qs.iter().map(|q| (q.text.clone(), q.rows.clone(), q.n, q.gold)).collect())).collect();
                std::fs::write(f, bincode::serialize(&raw).unwrap()).expect("write cache");
            }
            all
        }
    };
    if env("C16_READ_ONLY", 0) == 1 { println!("read {} episodes into {:?} in {:.0}s", all.len(), cache, t0.elapsed().as_secs_f32()); return; }
    let d = all[0].lines[0].row.len();
    let n_dev = 16;
    let n_train = all.len() - n_dev;
    let n_used = if train_eps > 0 { train_eps.min(n_train) } else { n_train };
    assert!(n_used >= POOL, "C16_TRAIN_EPS below the pool size");
    println!("C16 recall, {name} block {layer}; {} episodes ({n_train} train, {n_dev} test), {} test questions; read in {:.0}s",
        all.len(), all[n_train..].iter().map(|e| e.qs.len()).sum::<usize>(), t0.elapsed().as_secs_f32());
    // Centring for COS: the mean line row over the training store.
    let mut mu = vec![0.0f32; d];
    let n_lines: usize = all[..n_train].iter().map(|e| e.lines.len()).sum();
    for e in &all[..n_train] { for l in &e.lines { for i in 0..d { mu[i] += l.row[i] / n_lines as f32; } } }
    // Every row (stored and question) centred on that mean and scaled to
    // unit rms over the training store, for all arms: raw block-22 rows
    // (norm ≈ 240) saturate DUAL's softmax.
    let rms = (all[..n_train].iter().flat_map(|e| e.lines.iter()).map(|l| l.row.iter().zip(&mu).map(|(a, b)| (a - b) * (a - b)).sum::<f32>()).sum::<f32>() / (n_lines * d) as f32).sqrt();
    let mut all = all;
    for e in &mut all {
        for l in &mut e.lines { for (x, m) in l.row.iter_mut().zip(&mu) { *x = (*x - m) / rms; } }
        for q in &mut e.qs { for (i, x) in q.rows.iter_mut().enumerate() { *x = (*x - mu[i % d]) / rms; } }
    }
    let mu = vec![0.0f32; d];

    // Test items: (episode, question, pool episodes).
    let test: Vec<(usize, usize, Vec<usize>)> = (n_train..all.len()).flat_map(|e| {
        let eps: Vec<usize> = (0..POOL).map(|i| n_train + (e - n_train + i) % n_dev).collect();
        (0..all[e].qs.len()).map(move |q| (e, q, eps.clone()))
    }).collect();
    // C19: each question's kind, from the episode files (the same filter as
    // `episodes`, no LM): when / where are two-hop (the cited line, then its
    // session's day or place), the rest one-hop.
    let two_hop: Vec<Vec<bool>> = {
        let mut files: Vec<_> = std::fs::read_dir(&dir).expect("data dir").filter_map(|e| e.ok()).map(|e| e.path())
            .filter(|p| p.extension().map_or(false, |x| x == "json")).collect();
        files.sort();
        files.iter().flat_map(|f| {
            let raw: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(f).unwrap()).unwrap();
            raw["structured_output"]["episodes"].as_array().unwrap().iter().map(|e| {
                let ss = e["sessions"].as_array().unwrap();
                e["questions"].as_array().unwrap().iter().filter(|q| {
                    let (Some(si), Some(li)) = (q["session"].as_u64(), q["line"].as_u64()) else { return false };
                    ss.get(si as usize).map_or(false, |s| (li as usize) < s["lines"].as_array().unwrap().len()) && q["text"].as_str().is_some()
                }).map(|q| matches!(q["kind"].as_str(), Some("when") | Some("where"))).collect::<Vec<bool>>()
            }).collect::<Vec<_>>()
        }).collect()
    };
    assert!(two_hop.len() == all.len() && two_hop.iter().zip(&all).all(|(k, e)| k.len() == e.qs.len()), "question kinds do not line up");
    let mut table: Vec<(String, f32, f32)> = Vec::new();
    let mut hop_table: Vec<(String, f32, f32)> = Vec::new();
    let mut score_arm = |name: &str, f: &mut dyn FnMut(&Q, &[&Line]) -> Vec<f32>, table: &mut Vec<(String, f32, f32)>| {
        let (mut r1, mut r5) = (0usize, 0usize);
        let (mut h2, mut n2, mut h1, mut n1) = (0usize, 0usize, 0usize, 0usize);
        for (e, qi, eps) in &test {
            let q = &all[*e].qs[*qi];
            let (lines, gold) = pool(&all, eps, q.gold);
            let rank = argsort(&f(q, &lines));
            let hit = recall(&rank, gold, 1) as usize;
            r1 += hit;
            r5 += recall(&rank, gold, 5) as usize;
            if two_hop[*e][*qi] { h2 += hit; n2 += 1; } else { h1 += hit; n1 += 1; }
        }
        let n = test.len() as f32;
        let (p2, p1) = (100.0 * h2 as f32 / n2.max(1) as f32, 100.0 * h1 as f32 / n1.max(1) as f32);
        println!("{name:6} recall@1 {:5.1}  recall@5 {:5.1}   (@1 two-hop when/where {p2:.1} of {n2}, one-hop {p1:.1} of {n1})", 100.0 * r1 as f32 / n, 100.0 * r5 as f32 / n);
        hop_table.push((name.to_string(), p2, p1));
        table.push((name.to_string(), 100.0 * r1 as f32 / n, 100.0 * r5 as f32 / n));
    };
    let n_pool = test.iter().map(|(_, _, eps)| eps.iter().map(|&e| all[e].lines.len()).sum::<usize>()).sum::<usize>() as f32 / test.len() as f32;
    println!("test pool: {n_pool:.0} lines on average (chance recall@5 {:.1})", 500.0 / n_pool);

    if rerank > 0 {
        let hit = test.iter().filter(|(e, q, eps)| { let q = &all[*e].qs[*q]; let (lines, gold) = pool(&all, eps, q.gold); recall(&bm25_rank(&lines, &q.text), gold, rerank) }).count();
        println!("rerank BM25's top {rerank}: ceiling (BM25 recall@{rerank}) {:.1}", 100.0 * hit as f32 / test.len() as f32);
    }
    score_arm("BM25", &mut |q, lines| {
        let bm = Bm25::new(&lines.iter().map(|l| l.text.clone()).collect::<Vec<_>>());
        let rank = bm.rank(&q.text);
        let mut s = vec![0.0f32; lines.len()];
        for (r, &i) in rank.iter().enumerate() { s[i] = -(r as f32); }
        s
    }, &mut table);
    score_arm("COS", &mut |q, lines| {
        let mut m = vec![0.0f32; d];
        for r in 0..q.n { for i in 0..d { m[i] += q.rows[r * d + i] / q.n as f32 - mu[i] / q.n as f32; } }
        let nm = m.iter().map(|x| x * x).sum::<f32>().sqrt();
        lines.iter().map(|l| {
            let c: Vec<f32> = l.row.iter().zip(&mu).map(|(a, b)| a - b).collect();
            c.iter().zip(&m).map(|(a, b)| a * b).sum::<f32>() / (c.iter().map(|x| x * x).sum::<f32>().sqrt() * nm + 1e-6)
        }).collect()
    }, &mut table);

    // The learned arms, trained the same way.
    // C17: C16_ARMS picks the learned arms: DUAL, ATTN, TICK<n>, with
    // suffix L (write-sync decay started at 3: the latest tick dominates)
    // or X (3× the steps).
    // C19b: C16_LABELS=file (C16_LABEL_OUT's) trains on the judge's labels.
    let labels: Option<Vec<(usize, usize, Vec<(usize, usize, f32)>)>> = std::env::var("C16_LABELS").ok().map(|f| {
        std::fs::read_to_string(&f).expect("labels").lines().map(|l| {
            let v: serde_json::Value = serde_json::from_str(l).unwrap();
            let ls = v["lines"].as_array().unwrap().iter().map(|x| (x[0].as_u64().unwrap() as usize, x[1].as_u64().unwrap() as usize, x[2].as_f64().unwrap() as f32)).collect();
            (v["episode"].as_u64().unwrap() as usize, v["question"].as_u64().unwrap() as usize, ls)
        }).collect()
    });
    if let Some(l) = &labels { println!("training on {} judge-labelled questions", l.len()); }
    let arms_s = std::env::var("C16_ARMS").unwrap_or_else(|_| "DUAL,TICK1,TICK4".into());
    let arm_names: Vec<String> = arms_s.split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect();
    // C19a (C16_JUDGE=1, needs C16_RERANK): R3's prompted relevance judge
    // (SmolLM3-3B, log P(yes) − log P(no) after JUDGE_SHOTS) reranks BM25's
    // top `rerank`; alone and fused with BM25 as the learned arms are.
    if env("C16_JUDGE", 0) == 1 {
        assert!(rerank > 0, "C16_JUDGE needs C16_RERANK");
        let jname = "HuggingFaceTB/SmolLM3-3B";
        let snap = hf_cache_snapshot(jname).expect("snapshot");
        let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
        #[allow(unused_mut)]
        let mut model = load_hf_llama_family_bf16(&snap, 4096, None).unwrap();
        #[cfg(feature = "rocm")]
        if env("C16_GPU", 0) == 1 { model.upload_weights_to_device().expect("upload"); }
        let jlm = FrozenLm { model, tok, name: jname.into() };
        let judge = LmJudge::new(&jlm, JUDGE_SHOTS);
        let tj = Instant::now();
        // C19b labels (C16_LABEL_OUT=file): every training question over a
        // fixed pool (its episode and the next 7 training episodes), the
        // judge's score for each of BM25's top `rerank`, as JSON lines
        // {episode, question, lines: [[pool episode, line, score], …]}.
        if let Ok(out) = std::env::var("C16_LABEL_OUT") {
            use std::io::Write;
            let mut w = std::io::BufWriter::new(std::fs::File::create(&out).expect("label out"));
            for e in 0..n_train {
                let eps: Vec<usize> = (0..POOL).map(|i| (e + i) % n_train).collect();
                let ids: Vec<(usize, usize)> = eps.iter().flat_map(|&p| (0..all[p].lines.len()).map(move |l| (p, l))).collect();
                let (lines, _) = pool(&all, &eps, 0);
                for (qi, q) in all[e].qs.iter().enumerate() {
                    let cand = bm25_rank(&lines, &q.text);
                    let k = rerank.min(cand.len());
                    let js = judge.scores(&q.text, &cand[..k].iter().map(|&i| lines[i].text.clone()).collect::<Vec<_>>());
                    let l: Vec<(usize, usize, f32)> = cand[..k].iter().zip(&js).map(|(&i, &v)| (ids[i].0, ids[i].1, v)).collect();
                    writeln!(w, "{}", serde_json::json!({"episode": e, "question": qi, "lines": l})).unwrap();
                }
                w.flush().unwrap();
                eprintln!("labelled episode {}/{n_train} ({:.0}s)", e + 1, tj.elapsed().as_secs_f32());
            }
            return;
        }
        for fused in [false, true] {
            score_arm(if fused { "JUDGE+BM25" } else { "JUDGE" }, &mut |q, lines| {
                let cand = bm25_rank(lines, &q.text);
                let k = rerank.min(cand.len());
                let js = judge.scores(&q.text, &cand[..k].iter().map(|&i| lines[i].text.clone()).collect::<Vec<_>>());
                let jr = argsort(&js);
                let mut rr = vec![0usize; k];
                for (pos, &r) in jr.iter().enumerate() { rr[r] = pos; }
                let mut s = vec![0.0f32; lines.len()];
                for (r, &i) in cand.iter().enumerate() {
                    s[i] = if r >= k { -(r as f32) } else if fused { 1e3 + 1.0 / (60.0 + r as f32) + 1.0 / (60.0 + rr[r] as f32) } else { 1e3 + js[r] };
                }
                s
            }, &mut table);
        }
        println!("judge: {:.0}s", tj.elapsed().as_secs_f32());
    }
    for arm_name in arm_names.iter().map(|x| x.as_str()) {
        let arm_steps = if arm_name.ends_with('X') { 3 * steps } else { steps };
        let mut rng = SimpleRng::new(0xC16 + seed);
        let mut store = ParamStore::new();
        let arm = match arm_name {
            "DUAL" => {
                let s = 1.0 / (d as f32).sqrt();
                let q = store.add("dual.q", 32, d, Init::Normal(s), &mut rng);
                let k = store.add("dual.k", 32, d, Init::Normal(s), &mut rng);
                Arm::Dual { q: (q.0, 0), k: (k.0, 0) }
            }
            "ATTN" => {
                let s = 1.0 / (d as f32).sqrt();
                let u = store.add("attn.u", 1, d, Init::Normal(1.0), &mut rng);
                let q = store.add("attn.q", 32, d, Init::Normal(s), &mut rng);
                let k = store.add("attn.k", 32, d, Init::Normal(s), &mut rng);
                Arm::Attn { u: u.0, q: q.0, k: k.0 }
            }
            _ => {
                let ticks: usize = arm_name.trim_start_matches("TICK").trim_end_matches(['L', 'X']).parse().expect("arm TICK<n>[L|X]");
                let cfg = BrainConfig {
                    d_lm: d, heads: 4, d_head: 32, n_action: 64, slots: 4, pairs_per_slot: 16, slot_rank: 16,
                    persist: false, gate_bias: 0.0, pointer: true, ptr_dim: 32, ptr_temp: 1.0, ptr_keep: false,
                    core: CtmCoreConfig { d_in: 64, d: 256, m_s: 4, nlm_hidden: 8, n_sync: 8, out_dims: 1, syn_depth: 1 },
                };
                let mem = CmmConfig { m_l: 8, blocks: 1, heads: 4, ..Default::default() };
                let b = Brain::<CmmMemory>::build(cfg, &mem, &mut store, &mut rng);
                if arm_name.ends_with('L') {
                    let e = store.entries.iter().find(|e| e.name == "brain.write.decay").expect("write decay");
                    let r = e.offset..e.offset + e.rows * e.cols;
                    store.data[r].fill(3.0);
                }
                Arm::Brain(b, ticks)
            }
        };
        let n_p = store.data.len();
        let (mut m1, mut m2) = (vec![0.0f32; n_p], vec![0.0f32; n_p]);
        let mut rng = SimpleRng::new(0xC16_00 + seed);
        let t0 = Instant::now();
        let mut lsum = 0.0f32;
        for step in 0..arm_steps {
            // C19b: a labelled question, its fixed pool's 20 lines, the target
            // ½ softmax(judge) + ½ one-hot gold.
            let (q, lines, gold, target): (&Q, Vec<&Line>, usize, Option<Vec<f32>>) = if let Some(lab) = &labels {
                let (e, qi, ls) = &lab[rng.below(lab.len())];
                let q = &all[*e].qs[*qi];
                let mut ids: Vec<(usize, usize)> = ls.iter().map(|x| (x.0, x.1)).collect();
                let mut js: Vec<Option<f32>> = ls.iter().map(|x| Some(x.2)).collect();
                let g = match ids.iter().position(|&x| x == (*e, q.gold)) {
                    Some(g) => g,
                    None => { let n = ids.len() - 1; ids[n] = (*e, q.gold); js[n] = None; n }
                };
                let mx = js.iter().flatten().cloned().fold(f32::MIN, f32::max);
                let z: f32 = js.iter().flatten().map(|v| (v - mx).exp()).sum();
                let t: Vec<f32> = js.iter().enumerate().map(|(i, v)| 0.5 * v.map_or(0.0, |v| (v - mx).exp() / z) + if i == g { 0.5 } else { 0.0 }).collect();
                (q, ids.iter().map(|&(p, l)| &all[p].lines[l]).collect(), g, Some(t))
            } else {
            let e = rng.below(n_used);
            if all[e].qs.is_empty() { continue; }
            let q = &all[e].qs[rng.below(all[e].qs.len())];
            let mut eps = vec![e];
            while eps.len() < POOL { let j = rng.below(n_used); if !eps.contains(&j) { eps.push(j); } }
            let (lines, gold) = pool(&all, &eps, q.gold);
            let (lines, gold) = if rerank > 0 {
                let mut top: Vec<usize> = bm25_rank(&lines, &q.text).into_iter().take(rerank).collect();
                if !top.contains(&gold) { *top.last_mut().unwrap() = gold; }
                let g = top.iter().position(|&i| i == gold).unwrap();
                (top.iter().map(|&i| lines[i]).collect::<Vec<_>>(), g)
            } else { (lines, gold) };
            (q, lines, gold, None)
            };
            let c = lines.len();
            let rows: Vec<f32> = lines.iter().flat_map(|l| l.row.iter().copied()).collect();
            let mut tape = Tape::new();
            let leaves = store.lift_tape(&mut tape);
            let att = scores(&mut tape, &leaves, &arm, q, &rows, c, d);
            let a = tape.vals[att.0].data.clone();
            let m = a.len() / c;
            let pj: Vec<f32> = (0..c).map(|j| (0..m).map(|s| a[s * c + j]).sum::<f32>() / m as f32).collect();
            let tgt = target.unwrap_or_else(|| (0..c).map(|j| (j == gold) as u8 as f32).collect());
            lsum += -tgt.iter().zip(&pj).map(|(t, p)| t * p.max(1e-9).ln()).sum::<f32>();
            let mut seed_g = vec![0.0f32; a.len()];
            for s in 0..m { for j in 0..c { if tgt[j] > 0.0 { seed_g[s * c + j] = -tgt[j] / (m as f32 * pj[j].max(1e-9)); } } }
            let grads = tape.backward_seeded(att, &seed_g);
            let g = store.collect_grads(&grads, &leaves);
            let (bc1, bc2) = adam_bias_correction(0.9, 0.999, (step + 1) as u32);
            adamw_update(&mut store.data, &g, &mut m1, &mut m2, lr, 0.9, 0.999, 1e-8, 0.0, bc1, bc2, 1.0);
            if (step + 1) % 250 == 0 {
                eprintln!("{arm_name} step {}: loss {:.3} | {:.2}s/step", step + 1, lsum / 250.0, t0.elapsed().as_secs_f32() / (step + 1) as f32);
                println!("{arm_name} step {}: loss {:.3}", step + 1, lsum / 250.0);
                lsum = 0.0;
            }
        }
        let mut e = Eager;
        let p = store.lift(&mut e);
        if fuse && rerank > 0 { score_arm(&format!("{arm_name}+BM25"), &mut |q, lines| {
            // Reciprocal-rank fusion within BM25's top `rerank`.
            let cand = bm25_rank(lines, &q.text);
            let k = rerank.min(cand.len());
            let rows: Vec<f32> = cand[..k].iter().flat_map(|&i| lines[i].row.iter().copied()).collect();
            let att = scores(&mut e, &p, &arm, q, &rows, k, d);
            let m = att.data.len() / k;
            let learned: Vec<f32> = (0..k).map(|r| (0..m).map(|h| att.data[h * k + r]).sum::<f32>()).collect();
            let lr_rank = argsort(&learned);
            let mut rr = vec![0usize; k];
            for (pos, &r) in lr_rank.iter().enumerate() { rr[r] = pos; }
            let mut s = vec![0.0f32; lines.len()];
            for (r, &i) in cand.iter().enumerate() {
                s[i] = if r < k { 1e3 + 1.0 / (60.0 + r as f32) + 1.0 / (60.0 + rr[r] as f32) } else { -(r as f32) };
            }
            s
        }, &mut table); }
        score_arm(arm_name, &mut |q, lines| {
            // Rerank: score BM25's top `rerank` and keep BM25's order below.
            let cand: Vec<usize> = if rerank > 0 { bm25_rank(lines, &q.text) } else { (0..lines.len()).collect() };
            let k = if rerank > 0 { rerank.min(cand.len()) } else { cand.len() };
            let rows: Vec<f32> = cand[..k].iter().flat_map(|&i| lines[i].row.iter().copied()).collect();
            let att = scores(&mut e, &p, &arm, q, &rows, k, d);
            let m = att.data.len() / k;
            let mut s = vec![0.0f32; lines.len()];
            for (r, &i) in cand.iter().enumerate() {
                s[i] = if r < k { 1e3 + (0..m).map(|h| att.data[h * k + r]).sum::<f32>() } else { -(r as f32) };
            }
            s
        }, &mut table);
    }
    if arm_names.is_empty() { return; }
    let hop = |n: &str| hop_table.iter().find(|t| t.0 == n).map(|t| t.1);
    if let (Some(t1), Some(t4)) = (hop("TICK1+BM25"), hop("TICK4X+BM25")) {
        println!("C19 two-hop @1 (fused): TICK4X {t4:.1} vs TICK1 {t1:.1}");
    }
    if arms_s != "DUAL,TICK1,TICK4" {
        // C17's verdicts (fused, recall@1).
        let at1 = |n: &str| table.iter().find(|t| t.0 == n).map(|t| t.1);
        if let (Some(t1), Some(a)) = (at1("TICK1+BM25"), at1("ATTN+BM25")) {
            println!("CTM CORE NEEDED: {} (TICK1+BM25 {t1:.1} vs ATTN+BM25 {a:.1})", if t1 >= a + 5.0 { "YES" } else { "NO" });
        }
        if let Some(t1) = at1("TICK1+BM25") {
            let best = ["TICK2+BM25", "TICK4L+BM25", "TICK4X+BM25"].iter().filter_map(|n| at1(n).map(|v| (n, v))).fold(("none", f32::MIN), |a, (n, v)| if v > a.1 { (n, v) } else { a });
            println!("TICKS CAN HELP: {} (best {} {:.1} vs TICK1+BM25 {t1:.1})", if best.1 >= t1 + 5.0 { "YES" } else { "NO" }, best.0, best.1);
        }
        return;
    }
    let get = |n: &str| table.iter().find(|t| t.0 == n).unwrap().2;
    let (b, du, t1, t4) = (get("BM25"), get("DUAL"), get("TICK1"), get("TICK4"));
    if rerank > 0 {
        let at1 = |n: &str| table.iter().find(|t| t.0 == n).unwrap().1;
        let (b1, d1, t41) = (at1("BM25"), at1("DUAL"), at1("TICK4"));
        if fuse {
            let (f1, f4, fd) = (at1("TICK1+BM25"), at1("TICK4+BM25"), at1("DUAL+BM25"));
            println!("FUSION HELPS: {} (TICK1+BM25 {f1:.1}, TICK4+BM25 {f4:.1} vs BM25 {b1:.1}; DUAL+BM25 {fd:.1})", if f1.max(f4) >= b1 + 5.0 { "YES" } else { "NO" });
        }
        println!("CTM RERANKS: {} (TICK4 recall@1 {t41:.1} vs BM25 {b1:.1}, DUAL {d1:.1}; TICK1 {:.1})", if t41 >= b1 + 5.0 && t41 >= d1 + 5.0 { "YES" } else { "NO" }, at1("TICK1"));
        return;
    }
    println!("CTM RECALLS: {} (TICK4 {t4:.1} vs BM25 {b:.1}, DUAL {du:.1})", if t4 >= b + 5.0 && t4 >= du + 5.0 { "YES" } else { "NO" });
    println!("TICKS HELP: {} (TICK4 {t4:.1} vs TICK1 {t1:.1})", if t4 >= t1 + 5.0 { "YES" } else { "NO" });
}
