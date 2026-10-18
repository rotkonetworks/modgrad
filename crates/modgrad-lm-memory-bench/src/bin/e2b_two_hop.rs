//! E2b (docs/design/llm-memory.md §0b): recall when the question shares no
//! name with the needed fact. The person is named only by a description
//! that appears in a separate "bridge" episode, so answering takes two hops.
//!   cargo run --release -p modgrad-lm-memory-bench --bin e2b_two_hop
//!
//! PRE-REGISTERED (written before the first run, 2026-10-10):
//! - Per set (3 disjoint sets): store 30 facts, 30 bridges
//!   ("{P} is the person who {D}.") and 30 distractors (90 episodes).
//!   Question: e.g. "Which city does the person who {D} come from?".
//!   Multiple choice by mean log-prob (correct + 3 same-category), chance 25%.
//! - Arms (all late-interaction recall, text read):
//!   SINGLE = top-3 for the question;
//!   ITER = known iterative retrieval: top-3 for the question, then re-query
//!   with "question + recalled text" for each of the top 2, take their top 2,
//!   union (≤ 7 episodes, de-duplicated, question's own top-3 first);
//!   ORACLE = the fact and its bridge only.
//! - Reported: QA accuracy per arm; "fact recalled" rate per arm.
//! - Decision: ITER beats SINGLE if mean QA − SINGLE's > 10 points and > 2×
//!   the pooled std across sets; loses on the mirror; else no difference.
//!   If ITER stays > 10 points below ORACLE, a learned recall loop (CTM bet)
//!   has room to earn its place.
//!
//! STOPPED 2026-10-10 after set 0 (direction change, llm-memory.md §0c: text
//! read is RAG, demoted to an oracle arm). Set 0: QA single 7/30, iter 8/30,
//! oracle 30/30; fact recalled single 0/30, iter 0/30. Partial, one set, no
//! verdict, but clear: token MaxSim finds nothing without a shared surface
//! token, and query expansion doesn't bridge the hop.

use std::path::PathBuf;

use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory_bench::bench::{two_hop_set, CALIBRATION, DISTRACTORS};
use modgrad_lm_memory::{Agent, AgentConfig, FrozenLm, NopeLayer, ReadPath, Recalled, TextRead};
use modgrad_memory::episode::EpisodeId;

fn config(lm: &FrozenLm) -> AgentConfig {
    AgentConfig { key_layer: 23, kv_layers: vec![NopeLayer::new(&lm.model, 23).unwrap()],
        calibration: CALIBRATION.iter().map(|s| s.to_string()).collect(), capacity: 256 }
}

fn answer(lm: &FrozenLm, recalled: &Recalled, question: &str, cands: &[String]) -> usize {
    let prompt = lm.encode(&format!("Q: {question}\nA:"));
    let conts: Vec<Vec<u32>> = cands.iter().map(|c| lm.encode(&format!(" {c}"))).collect();
    let s = lm.score(&prompt, &conts, &TextRead.inputs(lm, recalled));
    (0..s.len()).max_by(|&a, &b| s[a].total_cmp(&s[b])).unwrap()
}

fn mean_std(v: &[f32]) -> (f32, f32) {
    let m = v.iter().sum::<f32>() / v.len() as f32;
    (m, (v.iter().map(|x| (x - m).powi(2)).sum::<f32>() / (v.len() - 1).max(1) as f32).sqrt())
}

fn main() {
    let snap = hf_cache_snapshot("HuggingFaceTB/SmolLM3-3B").expect("SmolLM3-3B snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let model = load_hf_llama_family(&snap, 512, None).unwrap();
    let lm = FrozenLm { model, tok, name: "HuggingFaceTB/SmolLM3-3B".into() };
    let names = ["single", "iter", "oracle"];
    let mut qa = vec![Vec::new(); 3];
    let mut found = vec![Vec::new(); 2];
    for set in 0..3 {
        let items = two_hop_set(set);
        let dir = PathBuf::from(format!("/tmp/claude-1000/e2b-agent-set{set}"));
        let _ = std::fs::remove_dir_all(&dir);
        let mut agent = Agent::open(&dir, &lm, config(&lm)).unwrap();
        let fact_ids: Vec<EpisodeId> = items.iter().map(|t| agent.observe(&t.fact.statement)).collect();
        let bridge_ids: Vec<EpisodeId> = items.iter().map(|t| agent.observe(&t.bridge)).collect();
        for d in DISTRACTORS { agent.observe(d); }
        let (mut cq, mut cf) = ([0usize; 3], [0usize; 2]);
        for ((t, fid), bid) in items.iter().zip(&fact_ids).zip(&bridge_ids) {
            let (single_ids, single) = agent.recall_late(&t.question, 3);
            // Known iterative retrieval: expand the query with each of the top 2.
            let mut iter_ids = single_ids.clone();
            for txt in single.texts.iter().take(2) {
                let (more, _) = agent.recall_late(&format!("{} {}", t.question, txt), 2);
                for id in more { if !iter_ids.contains(&id) { iter_ids.push(id); } }
            }
            let iter = agent.recalled(&iter_ids);
            let oracle = agent.recalled(&[*bid, *fid]);
            cf[0] += single_ids.contains(fid) as usize;
            cf[1] += iter_ids.contains(fid) as usize;
            for (ai, r) in [&single, &iter, &oracle].into_iter().enumerate() {
                cq[ai] += (answer(&lm, r, &t.question, &t.fact.candidates) == 0) as usize;
            }
        }
        eprintln!("set {set}: QA single {} iter {} oracle {} | fact recalled: single {} iter {}  (of 30)",
            cq[0], cq[1], cq[2], cf[0], cf[1]);
        for ai in 0..3 { qa[ai].push(cq[ai] as f32 / 30.0); }
        for ai in 0..2 { found[ai].push(cf[ai] as f32 / 30.0); }
    }
    println!("E2b results (3 sets × 30 two-hop questions, 90 episodes each, chance 25%)");
    for ai in 0..3 {
        let (m, s) = mean_std(&qa[ai]);
        let f = if ai < 2 { format!("  fact recalled {:5.1}%", mean_std(&found[ai]).0 * 100.0) } else { String::new() };
        println!("  {:7} QA {:5.1}% ± {:4.1}{f}", names[ai], m * 100.0, s * 100.0);
    }
    let (s, i, o) = (mean_std(&qa[0]), mean_std(&qa[1]), mean_std(&qa[2]));
    let pooled = ((s.1.powi(2) + i.1.powi(2)) / 2.0).sqrt();
    let gap = i.0 - s.0;
    let verdict = if gap > 0.10 && gap > 2.0 * pooled { "ITER BEATS SINGLE" }
        else if -gap > 0.10 && -gap > 2.0 * pooled { "ITER LOSES" } else { "NO DIFFERENCE" };
    println!("ITER − SINGLE = {:+.1} points, pooled std {:.1} → {verdict}; ORACLE − ITER = {:+.1} points{}",
        gap * 100.0, pooled * 100.0, (o.0 - i.0) * 100.0,
        if o.0 - i.0 > 0.10 { " → room for a learned recall loop" } else { "" });
}
