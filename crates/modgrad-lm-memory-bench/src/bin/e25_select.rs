//! E25 selection (docs/design/e25-keys.md §2): retrieval@1 of every
//! candidate key on the 60 held-out facts (distractors + controls stored
//! together, each queried with its cue and reworded prompt).

use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::FrozenLm;
use modgrad_lm_memory_bench::bench::{fact_set_large, Fact, CALIBRATION};
use modgrad_lm_memory_bench::fc1;
use modgrad_lm_memory_bench::keys25::{Key, KeyIndex};

fn main() {
    let name = "HuggingFaceTB/SmolLM2-360M";
    let snap = hf_cache_snapshot(name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let lm = FrozenLm { model: load_hf_llama_family_bf16(&snap, 1024, None).unwrap(), tok, name: name.into() };
    let held: Vec<Fact> = fact_set_large(0).into_iter().enumerate().filter(|(i, _)| (5..15).contains(&(i % 15))).map(|(_, f)| f).collect();
    let mut ix = KeyIndex::new(&lm, CALIBRATION);
    for f in &held { ix.add(&f.statement); }
    let mut best: Option<(Key, f32)> = None;
    for key in Key::ALL {
        let mut hits = [0usize; 2];
        for (i, f) in held.iter().enumerate() {
            for (k, p) in [fc1::cue_prompt(f), fc1::para_prompt(f)].iter().enumerate() { hits[k] += (ix.nearest(key, p) == Some(i)) as usize; }
        }
        let (c, p) = (100.0 * hits[0] as f32 / 60.0, 100.0 * hits[1] as f32 / 60.0);
        println!("{} {:40} held-out ret@1 cue {c:5.1} para {p:5.1}", key.name(), key.label());
        if c >= 90.0 && best.is_none_or(|(_, bp)| p > bp) { best = Some((key, p)); }
    }
    match best { Some((k, p)) => println!("SELECTED (rule §2): {} {} (held-out para {p:.1})", k.name(), k.label()), None => println!("SELECTED: none passes cue ≥ 90") }
}
