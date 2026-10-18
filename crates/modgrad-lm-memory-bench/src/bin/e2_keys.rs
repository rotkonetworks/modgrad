//! E2 (docs/design/llm-memory.md §9): can keys find the right episode for a
//! paraphrased question? E1 showed retrieval is the bottleneck.
//!   cargo run --release -p modgrad-lm-memory-bench --bin e2_keys
//!
//! PRE-REGISTERED (written before the first run, 2026-10-10):
//! - Same model, facts, distractors and key layer as E1 (60 episodes per set:
//!   30 facts + 30 distractors; 3 disjoint fact sets).
//! - Arms: POOLED (centred mean hidden state, the E1 key) vs LATE
//!   (late interaction: per-token centred states, score = mean over query
//!   tokens of the max cosine over the episode's tokens). Both training-free.
//! - Metrics: recall@1 and recall@3 of the correct fact for each question;
//!   QA accuracy with TextRead on the top-3 (E1 protocol) for each retriever.
//! - Decision: LATE wins if mean recall@3 − POOLED's > 10 points and > 2× the
//!   pooled std across sets; loses on the mirror; otherwise no difference.
//!
//! RESULT 2026-10-10: POOLED recall@1 15.6, @3 22.2, QA 40.0; LATE recall@1
//! 94.4, @3 97.8, QA 97.8 (± ~2) → LATE WINS (+75.6, pooled std 3.0).
//! Caveat: questions share the person's name with the statement, so this
//! shows lexical-entity matching works; a no-shared-token (descriptor,
//! two-hop) split is the real test (E2b).

use std::path::PathBuf;

use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory_bench::bench::{fact_set, CALIBRATION, DISTRACTORS};
use modgrad_lm_memory::{Agent, AgentConfig, FrozenLm, NopeLayer, ReadPath, Recalled, TextRead};

fn config(lm: &FrozenLm) -> AgentConfig {
    AgentConfig {
        key_layer: 23,
        kv_layers: vec![NopeLayer::new(&lm.model, 23).unwrap()],
        calibration: CALIBRATION.iter().map(|s| s.to_string()).collect(),
        capacity: 256,
    }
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
    let names = ["pooled", "late"];
    let (mut r1, mut r3, mut qa) = (vec![Vec::new(); 2], vec![Vec::new(); 2], vec![Vec::new(); 2]);
    for set in 0..3 {
        let facts = fact_set(set);
        let dir = PathBuf::from(format!("/tmp/claude-1000/e2-agent-set{set}"));
        let _ = std::fs::remove_dir_all(&dir);
        let mut agent = Agent::open(&dir, &lm, config(&lm)).unwrap();
        let ids: Vec<_> = facts.iter().map(|f| agent.observe(&f.statement)).collect();
        for d in DISTRACTORS { agent.observe(d); }
        let mut c1 = [0usize; 2];
        let mut c3 = [0usize; 2];
        let mut cq = [0usize; 2];
        for (f, id) in facts.iter().zip(&ids) {
            for (ai, (got, rec)) in [agent.recall(&f.question, 3), agent.recall_late(&f.question, 3)].into_iter().enumerate() {
                c1[ai] += (got.first() == Some(id)) as usize;
                c3[ai] += got.contains(id) as usize;
                cq[ai] += (answer(&lm, &rec, &f.question, &f.candidates) == 0) as usize;
            }
        }
        let n = facts.len() as f32;
        eprintln!("set {set}: pooled r@1 {} r@3 {} qa {} | late r@1 {} r@3 {} qa {}  (of 30)", c1[0], c3[0], cq[0], c1[1], c3[1], cq[1]);
        for ai in 0..2 {
            r1[ai].push(c1[ai] as f32 / n);
            r3[ai].push(c3[ai] as f32 / n);
            qa[ai].push(cq[ai] as f32 / n);
        }
    }
    println!("E2 results (3 sets × 30 questions, 60 episodes each)");
    for ai in 0..2 {
        let (a, b, c) = (mean_std(&r1[ai]), mean_std(&r3[ai]), mean_std(&qa[ai]));
        println!("  {:7} recall@1 {:5.1}% ± {:4.1}  recall@3 {:5.1}% ± {:4.1}  QA(text) {:5.1}% ± {:4.1}",
            names[ai], a.0 * 100.0, a.1 * 100.0, b.0 * 100.0, b.1 * 100.0, c.0 * 100.0, c.1 * 100.0);
    }
    let (p, l) = (mean_std(&r3[0]), mean_std(&r3[1]));
    let gap = l.0 - p.0;
    let pooled = ((p.1.powi(2) + l.1.powi(2)) / 2.0).sqrt();
    let verdict = if gap > 0.10 && gap > 2.0 * pooled { "LATE WINS" }
        else if -gap > 0.10 && -gap > 2.0 * pooled { "LATE LOSES" } else { "NO DIFFERENCE" };
    println!("recall@3 LATE − POOLED = {:+.1} points, pooled std {:.1} → {verdict}", gap * 100.0, pooled * 100.0);
}
