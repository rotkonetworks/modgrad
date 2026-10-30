//! Talk to a frozen LM through a CTM ([`Rider`], ctm-lm.md §16). Each line
//! you type is perceived by the brain chunk by chunk, the LM answers with
//! only that line in its context plus the brain's slots, and the answer is
//! perceived too. The brain is untrained unless CTM_CHAT_BRAIN points at a
//! saved parameter store.
//!   cargo run --release -p modgrad-lm-memory --bin ctm_chat
//!   CTM_CHAT_MODEL (SmolLM2-360M), CTM_CHAT_LAYER (22), CTM_CHAT_CHUNK (32),
//!   CTM_CHAT_TICKS (4), CTM_CHAT_SCRIPT=file (one prompt per line, no stdin),
//!   CTM_CHAT_BRAIN=file (a trained brain; rider.json beside it rebuilds it,
//!   else CTM_CHAT_SEED + CTM_CHAT_SLOTS must match its training)
//! Commands: :on / :off (brain read), :reset (fresh brain), :trace (show
//! which tokens each slot points at), :quit.
// A native tool (loads an HF model from disk); on wasm32 (where the
// library builds for the browser) it is a stub.
#![cfg_attr(target_arch = "wasm32", allow(unused))]

use std::io::{BufRead, Write};

use modgrad_ctm::cmm::CmmMemory;
#[cfg(not(target_arch = "wasm32"))]
use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::rider::{ChunkTrace, Rider, RiderSpec};
use modgrad_lm_memory::FrozenLm;

fn env(k: &str, d: usize) -> usize { std::env::var(k).ok().and_then(|s| s.parse().ok()).unwrap_or(d) }

fn show(lm: &FrozenLm, t: &[ChunkTrace]) {
    for c in t {
        let words: Vec<String> = c.tokens.iter().map(|&x| lm.tok.decode(&[x]).unwrap_or_default()).collect();
        let picks: Vec<String> = c.ptr_att.iter().map(|a| {
            let (i, w) = a.iter().enumerate().fold((0, f32::MIN), |b, (i, &w)| if w > b.1 { (i, w) } else { b });
            format!("{:?}@{:.2}", words[i].trim(), w)
        }).collect();
        println!("  [{}] slots → {}", words.concat().replace('\n', "⏎"), picks.join(" "));
    }
}

#[cfg(target_arch = "wasm32")]
fn main() { panic!("ctm_chat is a native tool"); }

#[cfg(not(target_arch = "wasm32"))]
fn main() {
    // A trained brain's rider.json says how to rebuild it; otherwise the
    // env (and C1's build seed convention: 0xC1 + seed).
    let brain_file = std::env::var("CTM_CHAT_BRAIN").ok();
    let spec = brain_file.as_ref().and_then(|p| std::fs::read_to_string(std::path::Path::new(p).with_file_name("rider.json")).ok())
        .and_then(|j| serde_json::from_str::<RiderSpec>(&j).ok())
        .unwrap_or_else(|| {
            let slots = env("CTM_CHAT_SLOTS", 8);
            RiderSpec {
                model: std::env::var("CTM_CHAT_MODEL").unwrap_or_else(|_| "HuggingFaceTB/SmolLM2-360M".into()),
                layer: env("CTM_CHAT_LAYER", 22), chunk: env("CTM_CHAT_CHUNK", 32), ticks: env("CTM_CHAT_TICKS", 4),
                slots, core: (8 * slots).max(128), bank: 8, seed: env("CTM_CHAT_SEED", 0xC7) as u64, keep: false,
            }
        });
    let name = spec.model.clone();
    let snap = hf_cache_snapshot(&name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let lm = FrozenLm { model: load_hf_llama_family_bf16(&snap, 2048, None).unwrap(), tok, name: name.clone() };
    let d = lm.model.config.model_dim.get();
    let cfg = spec.rider();
    let mut rider: Rider<CmmMemory> = Rider::new(&lm, spec.brain(d), &spec.memory(), cfg, spec.seed);
    if let Some(path) = brain_file {
        // The parameter values (bincode Vec<f32>) of a brain with this config.
        let data: Vec<f32> = bincode::deserialize(&std::fs::read(&path).expect("brain file")).expect("decode brain");
        assert_eq!(data.len(), rider.store.data.len(), "brain file is for another config");
        rider.store.data = data;
    }
    println!("ctm_chat: {name}, brain after block {} (CTM + CMM, {} pointer slots), chunk {}, {} ticks. :help for commands.", cfg.layer, rider.brain.cfg.slots, cfg.chunk, cfg.ticks);

    let lines: Box<dyn Iterator<Item = String>> = match std::env::var("CTM_CHAT_SCRIPT") {
        Ok(f) => Box::new(std::fs::read_to_string(f).expect("script").lines().map(String::from).collect::<Vec<_>>().into_iter()),
        Err(_) => Box::new(std::io::stdin().lock().lines().map_while(Result::ok)),
    };
    let mut trace = false;
    print!("> ");
    std::io::stdout().flush().ok();
    for line in lines {
        let line = line.trim().to_string();
        match line.as_str() {
            "" => {}
            ":quit" => break,
            ":on" => { rider.enabled = true; println!("brain read on"); }
            ":off" => { rider.enabled = false; println!("brain read off (plain LM)"); }
            ":reset" => { rider.reset(); println!("fresh brain"); }
            ":trace" => { trace = !trace; println!("trace {}", if trace { "on" } else { "off" }); }
            ":help" => println!(":on :off :reset :trace :quit"),
            _ => {
                let prompt = format!("User: {line}\nAssistant:");
                let t0 = std::time::Instant::now();
                let (answer, t) = rider.respond(&prompt, 48, "\nUser:");
                if std::env::var("CTM_CHAT_SCRIPT").is_ok() { println!("{line}"); }
                println!("{}  ({:.1}s)", answer.trim(), t0.elapsed().as_secs_f32());
                if trace { show(&lm, &t); }
            }
        }
        print!("> ");
        std::io::stdout().flush().ok();
    }
}
