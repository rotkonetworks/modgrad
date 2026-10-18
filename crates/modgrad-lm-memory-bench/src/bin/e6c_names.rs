//! E6c diagnostic (not pre-registered): is the transfer failure about unseen
//! *relations* or unseen *name style*? Training used synthetic names
//! ("Kalin"); evaluation uses real ones ("Bruno"). Swaps them, with the saved
//! E6c weights, 16 episodes:
//!   A. training relations, real names (10-way, chance 10%)
//!   B. evaluation relations, synthetic names (4-way, chance 25%)
//!   cargo run --release -p modgrad-lm-memory-bench --bin e6c_names

use std::sync::Arc;

use modgrad_compute::neuron::SimpleRng;
use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory_bench::bench::{fact_set, synthetic_name, train_example_v2_names, DISTRACTORS, NAMES};
use modgrad_lm_memory::{FrozenLm, LmInputs, MemoryAdapter};

const L: usize = 22;

fn main() {
    let snap = hf_cache_snapshot("HuggingFaceTB/SmolLM2-360M").expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let model = load_hf_llama_family(&snap, 512, None).unwrap();
    let lm = FrozenLm { model, tok, name: "HuggingFaceTB/SmolLM2-360M".into() };
    let ad: MemoryAdapter = serde_json::from_slice(&std::fs::read("/tmp/claude-1000/e6c-head-c.json").unwrap()).unwrap();
    let read = |states: Vec<f32>| LmInputs { adapter: Some(Arc::new((ad.clone(), ad.prepare(&states)))), ..Default::default() };
    let pick = |prompt: &[u32], conts: &[Vec<u32>], inp: &LmInputs| {
        let s = lm.score(prompt, conts, inp);
        (0..s.len()).max_by(|&a, &b| s[a].total_cmp(&s[b])).unwrap()
    };

    // A: training relations with real names.
    let mut rng = SimpleRng::new(123);
    let (mut a_all, mut a_rem, mut a_none) = (0, 0, 0);
    for _ in 0..100 {
        let ex = train_example_v2_names(&mut rng, 16, &mut |r: &mut SimpleRng| NAMES[r.below(NAMES.len())].to_string());
        let eps: Vec<Vec<u32>> = ex.episodes.iter().map(|e| lm.encode(e)).collect();
        let per = lm.token_hidden_packed(&eps, L);
        let truth = ex.values.iter().position(|v| format!(" {v}") == ex.answer).unwrap();
        let conts: Vec<Vec<u32>> = ex.values.iter().map(|v| lm.encode(&format!(" {v}"))).collect();
        let prompt = lm.encode(&ex.prompt);
        let rem: Vec<f32> = per.iter().enumerate().filter(|(i, _)| *i != ex.target).flat_map(|(_, s)| s.iter().copied()).collect();
        a_all += (pick(&prompt, &conts, &read(per.iter().flatten().copied().collect())) == truth) as usize;
        a_rem += (pick(&prompt, &conts, &read(rem)) == truth) as usize;
        a_none += (pick(&prompt, &conts, &LmInputs::default()) == truth) as usize;
    }
    println!("A. training relations, real names: all {a_all}/100, removed {a_rem}/100, none {a_none}/100");

    // B: evaluation relations with synthetic names.
    let (mut b_all, mut b_rem, mut b_none) = (0, 0, 0);
    let mut drng = SimpleRng::new(124);
    for set in 0..3 {
        let facts = fact_set(set);
        let real: Vec<String> = facts.iter().map(|f| f.statement.split(|c: char| c == ' ' || c == '\'').next().unwrap().to_string()).collect();
        let mut synth: Vec<String> = Vec::new();
        while synth.len() < real.len() { let n = synthetic_name(&mut drng); if !synth.contains(&n) { synth.push(n); } }
        let swap = |t: &str, k: usize| t.replace(&real[k], &synth[k]);
        let pool: Vec<String> = facts.iter().enumerate().map(|(k, f)| swap(&f.statement, k))
            .chain(DISTRACTORS.iter().map(|s| s.to_string())).collect();
        for (k, f) in facts.iter().enumerate() {
            let mut others: Vec<usize> = (0..pool.len()).filter(|&i| i != k).collect();
            for i in (1..others.len()).rev() { let j = drng.below(i + 1); others.swap(i, j); }
            let mut ids = others[..15].to_vec();
            ids.insert(drng.below(16), k);
            let eps: Vec<Vec<u32>> = ids.iter().map(|&i| lm.encode(&pool[i])).collect();
            let per = lm.token_hidden_packed(&eps, L);
            let prompt = lm.encode(&format!("Q: {}\nA:", swap(&f.question, k)));
            let conts: Vec<Vec<u32>> = f.candidates.iter().map(|c| lm.encode(&format!(" {c}"))).collect();
            let rem: Vec<f32> = ids.iter().zip(&per).filter(|(i, _)| **i != k).flat_map(|(_, s)| s.iter().copied()).collect();
            b_all += (pick(&prompt, &conts, &read(per.iter().flatten().copied().collect())) == 0) as usize;
            b_rem += (pick(&prompt, &conts, &read(rem)) == 0) as usize;
            b_none += (pick(&prompt, &conts, &LmInputs::default()) == 0) as usize;
        }
    }
    println!("B. evaluation relations, synthetic names: all {b_all}/90, removed {b_rem}/90, none {b_none}/90");
}
