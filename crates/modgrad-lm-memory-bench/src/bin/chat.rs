//! Talk to a frozen SmolLM3 that remembers across sessions.
//!   cargo run --release -p modgrad-lm-memory-bench --bin chat -- <agent-dir>
//! Lines on stdin:
//!   remember: <text>   store an episode
//!   ask: <question>    recall (late interaction, top 3) → text read → generated answer
//!   quit               persist and exit (reopen later with the same dir)

use std::io::BufRead;
use std::path::PathBuf;

use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory_bench::bench::CALIBRATION;
use modgrad_lm_memory::{Agent, AgentConfig, FrozenLm, NopeLayer, ReadPath, TextRead};

fn main() {
    let dir = PathBuf::from(std::env::args().nth(1).expect("usage: chat <agent-dir>"));
    let snap = hf_cache_snapshot("HuggingFaceTB/SmolLM3-3B").expect("SmolLM3-3B snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let model = load_hf_llama_family(&snap, 1024, None).unwrap();
    let lm = FrozenLm { model, tok, name: "HuggingFaceTB/SmolLM3-3B".into() };
    let cfg = AgentConfig {
        key_layer: 23,
        kv_layers: vec![NopeLayer::new(&lm.model, 23).unwrap()],
        calibration: CALIBRATION.iter().map(|s| s.to_string()).collect(),
        capacity: 4096,
    };
    let mut agent = Agent::open(&dir, &lm, cfg).unwrap();
    println!("[session {} · {} memories]", agent.session(), agent.len());
    for line in std::io::stdin().lock().lines() {
        let line = line.unwrap();
        let line = line.trim();
        if let Some(t) = line.strip_prefix("remember:") {
            agent.observe(t.trim());
            println!("[stored · {} memories]", agent.len());
        } else if let Some(q) = line.strip_prefix("ask:") {
            let q = q.trim();
            let (_, recalled) = agent.recall_late(q, 3);
            println!("[recalled] {}", recalled.texts.join(" | "));
            let prompt = lm.encode(&format!("Q: {q}\nA:"));
            let a = lm.generate(&prompt, &TextRead.inputs(&lm, &recalled), 32, &[]);
            println!("A: {a}");
        } else if line == "quit" {
            break;
        }
    }
    agent.close().unwrap();
    println!("[saved]");
}
