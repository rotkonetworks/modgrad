//! The rider ([`Rider`], ctm-lm.md §16) as a zish session feat: the frozen
//! LM answers through a CTM over zish's frame protocol (zish
//! docs/frames.md), newline-delimited JSON on stdin/stdout.
//!   ctm <first line>        then each next line arrives as a `prompt` answer
//!                           (`session answer <id> <text>`)
//! Lines `:on` / `:off` (brain read), `:reset` (fresh brain), `:quit`.
//! The brain is `brain.bin` next to the executable's directory (the feat dir:
//! `<feat>/bin/ctm`, `<feat>/brain.bin`) unless CTM_FEAT_BRAIN names one;
//! CTM_FEAT_SLOTS (32) and CTM_FEAT_SEED (193, C4's build seed) must match it.
//! Without the `prompt` capability (sync host, extra tier) it answers the
//! first line and ends. Brain state lives only as long as the session.

use std::io::{BufRead, Write};
use std::path::PathBuf;

use modgrad_ctm::cmm::{CmmConfig, CmmMemory};
use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::rider::{chat_brain, Rider, RiderConfig};
use modgrad_lm_memory::FrozenLm;
use serde_json::{json, Value};

fn env(k: &str, d: usize) -> usize { std::env::var(k).ok().and_then(|s| s.parse().ok()).unwrap_or(d) }

fn send(f: Value) {
    let mut out = std::io::stdout().lock();
    let _ = writeln!(out, "{f}");
    let _ = out.flush();
}

fn say(text: &str) { send(json!({"t": "say", "text": text})); }

/// The next host frame, or None at EOF.
fn recv(lines: &mut impl Iterator<Item = String>) -> Option<Value> {
    lines.find_map(|l| serde_json::from_str::<Value>(&l).ok())
}

fn brain_path() -> PathBuf {
    if let Ok(p) = std::env::var("CTM_FEAT_BRAIN") { return p.into(); }
    let exe = std::env::current_exe().unwrap_or_default();
    exe.parent().and_then(|b| b.parent()).map(|f| f.join("brain.bin")).unwrap_or_else(|| "brain.bin".into())
}

fn main() {
    let first = std::env::args().skip(1).collect::<Vec<_>>().join(" ");
    let mut lines = std::io::stdin().lock().lines().map_while(Result::ok);
    let caps: Vec<String> = match recv(&mut lines) {
        Some(h) if h["t"] == "hello" => h["caps"].as_array().map(|a| a.iter().filter_map(|c| c.as_str().map(String::from)).collect()).unwrap_or_default(),
        _ => Vec::new(),
    };
    let can_prompt = caps.iter().any(|c| c == "prompt");

    let name = std::env::var("CTM_FEAT_MODEL").unwrap_or_else(|_| "HuggingFaceTB/SmolLM2-360M".into());
    let Some(snap) = hf_cache_snapshot(&name) else { say(&format!("ctm: {name} is not in the HF cache")); send(json!({"t": "done"})); std::process::exit(1) };
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let lm = FrozenLm { model: load_hf_llama_family_bf16(&snap, 2048, None).unwrap(), tok, name: name.clone() };
    let d = lm.model.config.model_dim.get();
    let slots = env("CTM_FEAT_SLOTS", 32);
    let mem = CmmConfig { m_l: 8, blocks: 1, heads: 4, ..Default::default() };
    let cfg = RiderConfig { layer: 22, chunk: 32, ticks: 4 };
    let mut rider: Rider<CmmMemory> = Rider::new(&lm, chat_brain(d, slots), &mem, cfg, env("CTM_FEAT_SEED", 193) as u64);
    let path = brain_path();
    match std::fs::read(&path).ok().and_then(|b| bincode::deserialize::<Vec<f32>>(&b).ok()) {
        Some(data) if data.len() == rider.store.data.len() => rider.store.data = data,
        Some(_) => { say(&format!("ctm: {} is for another brain config (slots {slots})", path.display())); send(json!({"t": "done"})); std::process::exit(1) }
        None => say(&format!("ctm: no trained brain at {}, running untrained", path.display())),
    }

    let mut line = first;
    loop {
        match line.trim() {
            "" => {}
            ":quit" => break,
            ":on" => { rider.enabled = true; say("brain read on"); }
            ":off" => { rider.enabled = false; say("brain read off (plain LM)"); }
            ":reset" => { rider.reset(); say("fresh brain"); }
            l => {
                let (answer, _) = rider.respond(&format!("User: {l}\nAssistant:"), 48, "\nUser:");
                say(answer.trim());
            }
        }
        if !can_prompt { break; }
        send(json!({"t": "prompt", "text": "ctm>"}));
        // Skip frames until the answer (or the end) arrives.
        line = loop {
            match recv(&mut lines) {
                Some(f) if f["t"] == "event" && f["kind"] == "submitted" => break f["text"].as_str().unwrap_or("").to_string(),
                Some(f) if f["t"] == "event" => break ":quit".into(),
                Some(_) => continue,
                None => break ":quit".into(),
            }
        };
    }
    send(json!({"t": "done"}));
}
