//! Demo (ctm-lm.md §14): a fresh context answers from the model's own
//! stored moments, in free generation, with no text of the memory in its
//! context. Untrained moment K/V read (each upper block projects the stored
//! layer-22 states with its own wk/wv). Compared with text notes and with no
//! memory. Qualitative; the measured numbers are E11's.
//!   cargo run --release -p modgrad-lm-memory-bench --bin demo_relive [world]

use std::sync::Arc;

use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::kv_read::MomentKvRead;
use modgrad_lm_memory_bench::moment_read::world;
use modgrad_lm_memory_bench::timeline::timeline;
use modgrad_lm_memory::{FrozenLm, LmInputs, ReadPath, Recalled, TextRead};

fn main() {
    let wi: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(0);
    let name = "HuggingFaceTB/SmolLM2-360M";
    let snap = hf_cache_snapshot(name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let lm = FrozenLm { model: load_hf_llama_family_bf16(&snap, 2048, None).unwrap(), tok, name: name.into() };
    let w = world(&lm, 22, timeline(wi));
    let read = MomentKvRead::from_model(&lm.model, 22);
    let stop: Vec<u32> = lm.encode("\n");
    for q in w.t.questions.iter().take(12) {
        let prompt = lm.encode(&format!("Q: {}\nA:", q.text));
        let rows: Vec<f32> = q.resolved.iter().flat_map(|&i| w.moments[i].rows.clone()).collect();
        let relive = LmInputs { kv_prefix: Some(Arc::new(read.prepare(&rows))), ..Default::default() };
        let notes = TextRead.inputs(&lm, &Recalled { texts: q.resolved.iter().map(|&i| w.t.turns[i].stamped()).collect(), ..Default::default() });
        println!("{:?}: {}   (gold: {})", q.kind, q.text, q.candidates[0]);
        println!("  moments: {}", lm.generate(&prompt, &relive, 8, &stop));
        println!("  notes:   {}", lm.generate(&prompt, &notes, 8, &stop));
        println!("  none:    {}", lm.generate(&prompt, &LmInputs::default(), 8, &stop));
        println!("  (turns: {})", q.resolved.iter().map(|&i| w.t.turns[i].stamped()).collect::<Vec<_>>().join(" | "));
    }
}
