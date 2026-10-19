//! Talk to a frozen LM through a CTM ([`Rider`], ctm-lm.md §16). Each line
//! you type is perceived by the brain chunk by chunk, the LM answers with
//! only that line in its context plus the brain's slots, and the answer is
//! perceived too. The brain is untrained unless CTM_CHAT_BRAIN points at a
//! saved parameter store.
//!   cargo run --release -p modgrad-lm-memory --bin ctm_chat
//!   CTM_CHAT_MODEL (SmolLM2-360M), CTM_CHAT_LAYER (22), CTM_CHAT_CHUNK (32),
//!   CTM_CHAT_TICKS (4), CTM_CHAT_SCRIPT=file (one prompt per line, no stdin),
//!   CTM_CHAT_BRAIN=file + CTM_CHAT_SEED + CTM_CHAT_SLOTS (the trained brain, its build seed, its slots)
//! Commands: :on / :off (brain read), :reset (fresh brain), :trace (show
//! which tokens each slot points at), :quit.

use std::io::{BufRead, Write};

use modgrad_ctm::cmm::{CmmConfig, CmmMemory, CtmCoreConfig};
use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::brain::BrainConfig;
use modgrad_lm_memory::rider::{ChunkTrace, Rider, RiderConfig};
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

fn main() {
    let name = std::env::var("CTM_CHAT_MODEL").unwrap_or_else(|_| "HuggingFaceTB/SmolLM2-360M".into());
    let snap = hf_cache_snapshot(&name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let lm = FrozenLm { model: load_hf_llama_family_bf16(&snap, 2048, None).unwrap(), tok, name: name.clone() };
    let d = lm.model.config.model_dim.get();
    let cfg = RiderConfig { layer: env("CTM_CHAT_LAYER", 22), chunk: env("CTM_CHAT_CHUNK", 32), ticks: env("CTM_CHAT_TICKS", 4) };
    let brain = BrainConfig {
        d_lm: d, heads: 4, d_head: 32, n_action: 64, slots: env("CTM_CHAT_SLOTS", 8), pairs_per_slot: 16, slot_rank: 16,
        persist: true, gate_bias: -2.0, pointer: true, ptr_dim: 32, ptr_temp: 0.1,
        core: CtmCoreConfig { d_in: 64, d: (8 * env("CTM_CHAT_SLOTS", 8)).max(128), m_s: 4, nlm_hidden: 8, n_sync: 8, out_dims: 1 },
    };
    let mem = CmmConfig { m_l: 8, blocks: 1, heads: 4, ..Default::default() };
    // The seed fixes the brain's sync pairings (not in the parameter store):
    // load a trained brain with the seed it was built with (C1: 0xC1 + seed).
    let seed = env("CTM_CHAT_SEED", 0xC7) as u64;
    let mut rider: Rider<CmmMemory> = Rider::new(&lm, brain, &mem, cfg, seed);
    if let Ok(path) = std::env::var("CTM_CHAT_BRAIN") {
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
