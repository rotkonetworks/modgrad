//! E1 (docs/design/llm-memory.md §9, §13.5): does reading memory through
//! attention (stored K/V at NoPE layers) beat pasting recalled text?
//!   cargo run --release -p modgrad-lm-memory-bench --bin e1_read_path
//!
//! PRE-REGISTERED (written before the first run, 2026-10-10):
//! - Model: SmolLM3-3B (frozen, f32, CPU). Keys: pooled, centred hidden
//!   state after layer 24. K/V stored at NoPE layers 15, 19, 23, 27, 31, 35.
//! - Protocol per fact set (3 disjoint sets of 30 facts): session 1 tells the
//!   30 facts (one episode each); sessions 2–4 tell 30 distractor sentences;
//!   the agent is closed and reopened (restart); session 5 asks a paraphrased
//!   question per fact. Answer = argmax over 4 candidates (correct + 3 of the
//!   same category) of the model's mean log-probability of the candidate
//!   after "Q: <question>\nA:". Chance = 25%.
//! - Arms: NONE; TEXT and KV reading the top-3 recalled episodes; TEXT-ORACLE
//!   and KV-ORACLE reading the correct fact's episode only (read-path quality
//!   independent of retrieval).
//! - Decisions: memory helps at all if TEXT > NONE by > 5 points and > 2× the
//!   std across sets. PRIMARY: KV beats TEXT if mean(KV) − mean(TEXT) > 5
//!   points and > 2× the pooled std across sets; KV loses on the mirror;
//!   otherwise no difference (keep TEXT, the simpler read). Recall@3 is
//!   reported to separate retrieval failures from read failures.
//!
//! RESULT 2026-10-10: NONE 28.9 ± 5.1, TEXT 40.0 ± 10.0, KV 32.2 ± 10.7,
//! TEXT-ORACLE 97.8 ± 1.9, KV-ORACLE 63.3 ± 0.0, recall@3 22.2%. Memory
//! helps: NO (gap +11.1 < 2σ). PRIMARY: KV − TEXT −7.8, pooled std 10.4 → NO
//! DIFFERENCE (keep TEXT). Diagnosis: retrieval is the bottleneck (given the
//! right fact, text reads at 97.8%); untrained K/V injection reads at 63%.

use std::path::PathBuf;

use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory_bench::bench::{fact_set, CALIBRATION, DISTRACTORS};
use modgrad_lm_memory::{Agent, AgentConfig, FrozenLm, KvRead, NoRead, NopeLayer, ReadPath, Recalled, TextRead};

const KEY_LAYER: usize = 23; // pooled after 24 blocks
const TOP_K: usize = 3;

fn config(lm: &FrozenLm) -> AgentConfig {
    let kv_layers: Vec<NopeLayer> = [15usize, 19, 23, 27, 31, 35].iter()
        .map(|&l| NopeLayer::new(&lm.model, l).expect("SmolLM3 NoPE layer")).collect();
    AgentConfig { key_layer: KEY_LAYER, kv_layers, calibration: CALIBRATION.iter().map(|s| s.to_string()).collect(), capacity: 256 }
}

fn answer(lm: &FrozenLm, read: &dyn ReadPath, recalled: &Recalled, question: &str, cands: &[String]) -> usize {
    let prompt = lm.encode(&format!("Q: {question}\nA:"));
    let conts: Vec<Vec<u32>> = cands.iter().map(|c| lm.encode(&format!(" {c}"))).collect();
    let scores = lm.score(&prompt, &conts, &read.inputs(lm, recalled));
    (0..scores.len()).max_by(|&a, &b| scores[a].total_cmp(&scores[b])).unwrap()
}

fn mean_std(v: &[f32]) -> (f32, f32) {
    let m = v.iter().sum::<f32>() / v.len() as f32;
    (m, (v.iter().map(|x| (x - m).powi(2)).sum::<f32>() / (v.len() - 1).max(1) as f32).sqrt())
}

fn main() {
    let snap = hf_cache_snapshot("HuggingFaceTB/SmolLM3-3B").expect("SmolLM3-3B snapshot in the HF cache");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let model = load_hf_llama_family(&snap, 512, None).unwrap();
    let lm = FrozenLm { model, tok, name: "HuggingFaceTB/SmolLM3-3B".into() };
    let arms = ["none", "text", "kv", "text-oracle", "kv-oracle"];
    let mut acc: Vec<Vec<f32>> = vec![Vec::new(); arms.len()];
    let mut recall_at_k = Vec::new();

    for set in 0..3 {
        let facts = fact_set(set);
        let dir = PathBuf::from(format!("/tmp/claude-1000/e1-agent-set{set}"));
        let _ = std::fs::remove_dir_all(&dir);
        // Session 1: tell the facts.
        let mut agent = Agent::open(&dir, &lm, config(&lm)).unwrap();
        let ids: Vec<_> = facts.iter().map(|f| agent.observe(&f.statement)).collect();
        agent.close().unwrap();
        // Sessions 2–4: distractors, each a separate open/close.
        for chunk in DISTRACTORS.chunks(10) {
            let mut a = Agent::open(&dir, &lm, config(&lm)).unwrap();
            for d in chunk { a.observe(d); }
            a.close().unwrap();
        }
        // Restart invariants.
        let agent = Agent::open(&dir, &lm, config(&lm)).unwrap();
        assert_eq!(agent.len(), facts.len() + DISTRACTORS.len(), "episodes survive restarts");
        assert_eq!(agent.session(), 4);
        let mut wrong = config(&lm);
        wrong.key_layer = 11;
        assert!(Agent::open(&dir, &lm, wrong).is_err(), "a different key layout is refused");

        // Session 5: questions.
        let mut correct = vec![0usize; arms.len()];
        let mut hits = 0usize;
        for (f, id) in facts.iter().zip(&ids) {
            let (got, recalled) = agent.recall(&f.question, TOP_K);
            hits += got.contains(id) as usize;
            let oracle = agent.recalled(&[*id]);
            let reads: [(&dyn ReadPath, &Recalled); 5] = [
                (&NoRead, &recalled), (&TextRead, &recalled), (&KvRead, &recalled),
                (&TextRead, &oracle), (&KvRead, &oracle),
            ];
            for (ai, (rp, rc)) in reads.iter().enumerate() {
                correct[ai] += (answer(&lm, *rp, rc, &f.question, &f.candidates) == 0) as usize;
            }
        }
        let n = facts.len() as f32;
        eprintln!("set {set}: recall@{TOP_K} {hits}/{}  | {}", facts.len(),
            arms.iter().zip(&correct).map(|(a, c)| format!("{a} {c}/{}", facts.len())).collect::<Vec<_>>().join("  "));
        for (ai, c) in correct.iter().enumerate() { acc[ai].push(*c as f32 / n); }
        recall_at_k.push(hits as f32 / n);
    }

    println!("E1 results (3 fact sets × 30, chance 25%)");
    for (a, v) in arms.iter().zip(&acc) {
        let (m, s) = mean_std(v);
        println!("  {a:12} {:5.1}% ± {:4.1}   per set {:?}", m * 100.0, s * 100.0, v.iter().map(|x| (x * 1000.0).round() / 10.0).collect::<Vec<_>>());
    }
    let (rm, _) = mean_std(&recall_at_k);
    println!("  recall@{TOP_K}     {:5.1}%", rm * 100.0);
    let (none, text, kv) = (mean_std(&acc[0]), mean_std(&acc[1]), mean_std(&acc[2]));
    let helps = text.0 - none.0 > 0.05 && text.0 - none.0 > 2.0 * text.1.max(none.1);
    let pooled = ((text.1.powi(2) + kv.1.powi(2)) / 2.0).sqrt();
    let gap = kv.0 - text.0;
    let primary = if gap > 0.05 && gap > 2.0 * pooled { "KV BEATS TEXT" }
        else if -gap > 0.05 && -gap > 2.0 * pooled { "KV LOSES TO TEXT" }
        else { "NO DIFFERENCE (keep TEXT)" };
    println!("memory helps (TEXT vs NONE): {}  |  PRIMARY: KV − TEXT = {:+.1} points, pooled std {:.1} → {primary}",
        if helps { "YES" } else { "NO" }, gap * 100.0, pooled * 100.0);
}
