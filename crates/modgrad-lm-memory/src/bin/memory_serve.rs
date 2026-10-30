//! A frozen model that remembers, behind modgrad-serve (REST, Anthropic
//! Messages API, MCP). Every user message is recalled against and then
//! stored; the store persists in `MEM_DIR` across restarts.
//!   cargo run --release -p modgrad-lm-memory --bin memory_serve
//!   MEM_MODEL (HuggingFaceTB/SmolLM2-360M), MEM_DIR, MEM_ADDR (127.0.0.1:8090), MEM_K (6)
//!
//! Backends: by default the agent (episodes keyed by pooled facets, recalled
//! text prepended, `MemoryChat`). With `MEM_NOTES=<notes checkpoint>` the
//! brain's own notes instead (`notes::NoteChat`): each user message is
//! written as a note by the checkpoint's writer (tap: the checkpoint's model,
//! which must be `MEM_MODEL`), and each reply chases `MEM_HOPS` (2) notes
//! and hands their text to the answering model, `MEM_ANSWER_MODEL` (default
//! `MEM_MODEL`).
// A native tool (loads an HF model from disk); on wasm32 (where the
// library builds for the browser) it is a stub.
#![cfg_attr(target_arch = "wasm32", allow(unused))]

use std::path::PathBuf;

#[cfg(not(target_arch = "wasm32"))]
use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::coref::RecencyCoref;
use modgrad_lm_memory::recall::AdmitAll;
use modgrad_lm_memory::mentions::LexicalMentions;
use modgrad_lm_memory::notes::{NoteBrains, NoteChat, NoteMemory};
use modgrad_lm_memory::{plain_template, Agent, AgentConfig, FrozenLm, MemoryChat, TextRead};
use modgrad_memory::episode::Stamp;
use modgrad_serve::{serve, ServeConfig};

/// Generic calibration text for centring facets (nothing a user would say
/// about themselves).
const CALIBRATION: &[&str] = &[
    "It rained most of the afternoon, so we stayed inside.", "Please remember to bring the documents tomorrow.",
    "The shop sells fresh bread every morning.", "We should call them back after lunch.",
    "The meeting was moved to the larger room.", "The road along the river is closed for repairs.",
];

#[cfg(not(target_arch = "wasm32"))]
fn load(name: &str) -> FrozenLm {
    let snap = hf_cache_snapshot(name).expect("model snapshot in the HF cache");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    FrozenLm { model: load_hf_llama_family_bf16(&snap, 2048, None).unwrap(), tok, name: name.to_string() }
}

#[cfg(target_arch = "wasm32")]
fn main() { panic!("memory_serve is a native tool"); }

#[cfg(not(target_arch = "wasm32"))]
fn main() {
    let env = |k: &str, v: &str| std::env::var(k).unwrap_or_else(|_| v.to_string());
    let name = env("MEM_MODEL", "HuggingFaceTB/SmolLM2-360M");
    let lm = load(&name);
    let dir = PathBuf::from(env("MEM_DIR", "memory_store"));
    let start = std::time::Instant::now();
    let serve_cfg = ServeConfig { addr: env("MEM_ADDR", "127.0.0.1:8090"), tool_prefix: "memory".into(), server_name: "modgrad-memory".into() };
    if let Ok(ck) = std::env::var("MEM_NOTES") {
        let brains = NoteBrains::load(std::path::Path::new(&ck)).expect("notes checkpoint");
        let answer_name = env("MEM_ANSWER_MODEL", &name);
        let other = (answer_name != name).then(|| load(&answer_name));
        let memory = NoteMemory::open(&dir, &lm, brains).expect("open note store");
        eprintln!("memory_serve: notes backend, tap {name}, answering {answer_name}, {} notes in {}", memory.len(), dir.display());
        let chat = NoteChat {
            memory, answerer: other.as_ref().unwrap_or(&lm), hops: env("MEM_HOPS", "2").parse().unwrap_or(2),
            template: Box::new(plain_template), stop: "\n".into(), context_len: 2048,
            now: Box::new(move || start.elapsed().as_secs()),
        };
        serve(chat, serve_cfg).expect("serve");
        return;
    }
    let cfg = AgentConfig { key_layer: lm.model.blocks.len() - 2, kv_layers: Vec::new(),
        calibration: CALIBRATION.iter().map(|s| s.to_string()).collect(), capacity: 4096 };
    let agent = Agent::open(&dir, &lm, cfg).expect("open memory").with_mentions(Box::new(LexicalMentions)).with_coref(Box::new(RecencyCoref));
    let chat = MemoryChat {
        agent, lm: &lm, read: Box::new(TextRead), k: env("MEM_K", "6").parse().unwrap_or(6),
        relevance: Box::new(AdmitAll),
        now: Box::new(move || Stamp { time: start.elapsed().as_secs(), place: String::new() }),
        template: Box::new(plain_template), stop: "\n".into(), context_len: 2048,
    };
    eprintln!("memory_serve: {name}, store {}", dir.display());
    serve(chat, serve_cfg).expect("serve");
}
