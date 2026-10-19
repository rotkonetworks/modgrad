//! R4b (ctm-lm.md §15): index what happened, not who; and a bounded update
//! judge. R1: with two speakers the person index narrows nothing (its
//! candidates are 56% of a conversation's turns) and INDEX→LATE trails
//! BM25 on evidence coverage@10 (43.0 vs 49.0); the update judge, comparing
//! a new turn with every earlier episode of each person it names, would
//! need 1,712,400 comparisons.
//!   cargo run --release -p modgrad-lm-memory-bench --bin r4b_topics   (R4_DATA)
//!
//! PRE-REGISTERED (written 2026-10-19, before the first run):
//! - LoCoMo as R1 (categories 1, 2, 4; 1444 questions; same turn text).
//!   Agent as R1 (SmolLM2-360M keys, `LexicalMentions`, coreference off),
//!   plus `ContentWords` topic keys (`with_topics`): content words,
//!   stemmed, minus the capitalised mentions (names live in the entity
//!   index), BM25-scored; and the update judge bounded to the top 10 per
//!   entity (`with_judge_bound(10)`), with a counting judge that never
//!   says yes (so nothing is superseded and every turn is compared).
//! - Arms (coverage@10 and @25 = share of questions whose evidence turns
//!   are all in the top k): BM25, LATE, INDEX→LATE (R1's; must reproduce
//!   49.0 / 43.3 / 43.0); TOPIC (`recall_topic_scored`, entity weight 0);
//!   TOPIC+ENT (entity weight 1: each entity the question names adds its
//!   idf to the episodes linked to it; a speaker of half the turns adds
//!   ~0.7, a rare name several points; a weight, not a filter);
//!   TOPIC+ENT→LATE (TOPIC+ENT's top 50 reranked by LATE); TOPIC+ENT⊕LATE
//!   (reciprocal-rank fusion, k 60). Episodes a topic arm scores 0 follow
//!   in LATE order.
//! - EVENT INDEX BEATS KEYWORDS if TOPIC+ENT coverage@10 ≥ BM25 + 5;
//!   BEATS THE PERSON INDEX if TOPIC+ENT ≥ INDEX→LATE + 5.
//! - Judge: comparisons made by the bounded judge on the real code path
//!   (3B calls it would cost), against R1's unbounded 1,712,400; plus the
//!   number of cheap similarity evaluations used to pick the top 10.
//! - Predictions: TOPIC ≈ 47, TOPIC+ENT ≈ 50 (≈ BM25: the same lexical
//!   signal, names moved from terms to the entity weight, stemming the only
//!   addition); TOPIC+ENT→LATE lower (≈ 46: LATE trails BM25 in R1, so a
//!   LATE rerank inside lexical candidates loses); TOPIC+ENT⊕LATE ≈ 51.
//!   First bar NO, second YES. Judge: ≈ 10 per entity per turn, ≈ 1.2 × 10⁵
//!   comparisons in all (≈ 15× fewer), linear in turns rather than
//!   quadratic.
//!
//! RESULT (2026-10-19, CPU): EVENT INDEX BEATS KEYWORDS: YES; BEATS THE
//! PERSON INDEX: YES. The reference arms reproduce R1 exactly (BM25 49.0,
//! LATE 43.3, INDEX→LATE 43.0). Coverage@10 (multi-hop / temporal /
//! single-hop / all): TOPIC 12.1 / 61.2 / 62.3 / 52.3; TOPIC+ENT 12.8 /
//! 68.4 / 64.7 / 55.4 (+6.4 over BM25, +12.4 over INDEX→LATE); →LATE 51.5;
//! ⊕LATE 54.5. @25: TOPIC+ENT 64.4, ⊕LATE 65.5 (BM25 57.2). The
//! predictions were too pessimistic: content keys alone already beat BM25
//! (52.3 vs predicted 47), and the entity weight adds 3 more (mostly
//! temporal, 61 → 68); multi-hop coverage nearly doubles (7 → 13). As
//! predicted, a LATE rerank inside the topic candidates loses (51.5) and
//! fusing with LATE doesn't help at @10. Caveat: the stop list (function
//! words plus chat filler such as "awesome") was written knowing
//! LoCoMo's register. Judge: 102,560 comparisons with the bound (16.7×
//! fewer than 1,712,400; ≈ 17 per turn, linear in turns), but picking the
//! top 10 took 1,693,925 cheap similarity evaluations, so the ranking step
//! is still quadratic; ingest ran 4–9 minutes per conversation on the
//! shared CPU. Next: draw the judge's candidates from the topic index (the
//! same fact shares content keys) instead of ranking every earlier episode.

use std::cell::Cell;
use std::collections::HashMap;
use std::path::PathBuf;

use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::mentions::LexicalMentions;
use modgrad_lm_memory::topics::ContentWords;
use modgrad_lm_memory::{Agent, AgentConfig, FrozenLm};
use modgrad_lm_memory_bench::bench::CALIBRATION;
use modgrad_lm_memory_bench::locomo::{load as load_locomo, rrf, Bm25};
use modgrad_memory::entity::UpdateJudge;
use modgrad_memory::episode::{EpisodeId, Stamp};

/// Counts the comparisons it is asked for; never says yes.
struct Counting<'c>(&'c Cell<u64>);
impl UpdateJudge for Counting<'_> {
    fn updates(&self, _older: &str, _newer: &str) -> bool { self.0.set(self.0.get() + 1); false }
}

const ARMS: [&str; 7] = ["BM25", "LATE", "INDEX→LATE", "TOPIC", "TOPIC+ENT", "TOPIC+ENT→LATE", "TOPIC+ENT⊕LATE"];
const JUDGE_K: usize = 10;

fn main() {
    let data = std::env::var("R4_DATA").expect("R4_DATA = path to locomo10.json");
    let cats = [1u64, 2, 4];
    let convs = load_locomo(&data, &cats);
    let snap = hf_cache_snapshot("HuggingFaceTB/SmolLM2-360M").expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let lm = FrozenLm { model: load_hf_llama_family_bf16(&snap, 4096, None).unwrap(), tok, name: "HuggingFaceTB/SmolLM2-360M".into() };
    // cov[arm][k-index][cat]
    let mut cov = vec![[[(0f32, 0usize); 3]; 2]; ARMS.len()];
    let calls = Cell::new(0u64);
    let mut unbounded = 0u64;
    let mut sims = 0u64;
    for (ci, conv) in convs.iter().enumerate() {
        let dir = PathBuf::from(format!("/tmp/claude-1000/r4b-locomo-{ci}"));
        let _ = std::fs::remove_dir_all(&dir);
        let cfg = AgentConfig { key_layer: lm.model.blocks.len() - 2, kv_layers: Vec::new(),
            calibration: CALIBRATION.iter().map(|s| s.to_string()).collect(), capacity: 2048 };
        let mut agent = Agent::open(&dir, &lm, cfg).unwrap().with_mentions(Box::new(LexicalMentions)).with_topics(Box::new(ContentWords))
            .with_judge(Box::new(Counting(&calls))).with_judge_bound(JUDGE_K);
        let t0 = std::time::Instant::now();
        let mut eps: Vec<EpisodeId> = Vec::new();
        let mut session = 0;
        for t in &conv.turns {
            if t.session != session { agent.begin_conversation(); session = t.session; }
            eps.push(agent.observe_at(&t.text, Stamp { time: t.day, place: String::new() }));
        }
        let n = eps.len();
        let of_ep: HashMap<(u32, u32), usize> = eps.iter().enumerate().map(|(i, e)| ((e.slot, e.generation), i)).collect();
        for e in agent.entities().iter() {
            let k = e.episodes.len() as u64;
            unbounded += k * k.saturating_sub(1) / 2;
            // The j-th episode of an entity (0-based) has j earlier ones; past
            // the bound, all j are ranked by similarity (nothing superseded).
            sims += (0..k).filter(|j| *j > JUDGE_K as u64).sum::<u64>();
        }
        let texts: Vec<String> = conv.turns.iter().map(|t| t.text.clone()).collect();
        let bm = Bm25::new(&texts);
        let ingest = t0.elapsed().as_secs_f32();
        for q in &conv.questions {
            let cat = cats.iter().position(|c| *c == q.category).unwrap();
            let idx = |e: &EpisodeId| of_ep[&(e.slot, e.generation)];
            let late: Vec<usize> = agent.recall_late_scored(&q.text, n).iter().map(|(e, _)| idx(e)).collect();
            let cands: Vec<usize> = agent.resolve(&q.text).iter().map(|c| idx(&c.id)).collect();
            let index: Vec<usize> = if cands.is_empty() { late.clone() } else { late.iter().copied().filter(|i| cands.contains(i)).collect() };
            // A topic ranking, then everything it scored 0 in LATE order.
            let fill = |head: Vec<usize>| -> Vec<usize> { let mut r = head.clone(); r.extend(late.iter().copied().filter(|i| !head.contains(i))); r };
            let topic = fill(agent.recall_topic_scored(&q.text, 0.0).iter().map(|(e, _)| idx(e)).collect());
            let ent = fill(agent.recall_topic_scored(&q.text, 1.0).iter().map(|(e, _)| idx(e)).collect());
            let head: Vec<usize> = ent.iter().copied().take(50).collect();
            let rerank = fill(late.iter().copied().filter(|i| head.contains(i)).collect());
            let fused = rrf(&[&ent, &late], n);
            let ranked = [bm.rank(&q.text), late.clone(), index, topic, ent, rerank, fused];
            for (a, r) in ranked.iter().enumerate() {
                for (ki, k) in [10usize, 25].iter().enumerate() {
                    let got = &r[..(*k).min(r.len())];
                    let c = &mut cov[a][ki][cat];
                    c.0 += q.evidence.iter().all(|e| got.contains(e)) as u8 as f32;
                    c.1 += 1;
                }
            }
        }
        eprintln!("conversation {ci}: {n} turns, {} questions, ingest {ingest:.0}s, judge comparisons so far {}", conv.questions.len(), calls.get());
    }
    let pct = |x: (f32, usize)| 100.0 * x.0 / x.1.max(1) as f32;
    let all = |v: &[(f32, usize); 3]| (v.iter().map(|x| x.0).sum::<f32>(), v.iter().map(|x| x.1).sum::<usize>());
    println!("R4b LoCoMo, agent keys SmolLM2-360M, LexicalMentions + ContentWords topics, update judge bounded to top {JUDGE_K} per entity");
    println!("update judge comparisons: {} bounded (measured), R1's unbounded count {unbounded}; similarity evaluations to pick the top {JUDGE_K}: {sims}", calls.get());
    println!("coverage (all evidence in top-k), multi-hop / temporal / single-hop / all:");
    for (a, nm) in ARMS.iter().enumerate() {
        for (ki, k) in [10, 25].iter().enumerate() {
            let v = &cov[a][ki];
            println!("  {nm:15} @{k:2}  {:5.1} {:5.1} {:5.1} | {:5.1}", pct(v[0]), pct(v[1]), pct(v[2]), pct(all(v)));
        }
    }
    let (te, bm, ix) = (pct(all(&cov[4][0])), pct(all(&cov[0][0])), pct(all(&cov[2][0])));
    println!("TOPIC+ENT @10 {te:.1} vs BM25 {bm:.1} → EVENT INDEX BEATS KEYWORDS: {}", if te >= bm + 5.0 { "YES" } else { "NO" });
    println!("TOPIC+ENT @10 {te:.1} vs INDEX→LATE {ix:.1} → BEATS THE PERSON INDEX: {}", if te >= ix + 5.0 { "YES" } else { "NO" });
}
