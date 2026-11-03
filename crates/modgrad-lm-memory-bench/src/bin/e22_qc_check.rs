//! E22 pre-check (docs/design/e22-question-cues.md): for every trained fact
//! and every candidate question cue, does the statement teacher pass E19's
//! anchor rule, and what does its argmax decode to? Also flags candidates
//! that duplicate a cue E19 already keeps (`--cues` = fc1's cues.json).
//!
//!   e22_qc_check [--cues benchmarks/fc1_sessions/gpu/ckpt/cues.json] [QC wordings with {P} ...]

use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::distill::DistillConfig;
use modgrad_lm_memory::keys::LayerStats;
use modgrad_lm_memory::FrozenLm;
use modgrad_lm_memory_bench::bench::{fact_set_large, Fact, CALIBRATION, LARGE_PER_RELATION};
use modgrad_lm_memory_bench::e21::person;
use modgrad_lm_memory_bench::fc1::{last_anchor, passes_anchor, teach};

const LATENT: usize = 27;

fn main() {
    let mut v: Vec<String> = std::env::args().skip(1).collect();
    let mut cues_path = "benchmarks/fc1_sessions/gpu/ckpt/cues.json".to_string();
    if let Some(i) = v.iter().position(|a| a == "--cues") { cues_path = v[i + 1].clone(); v.drain(i..=i + 1); }
    let (_, kept): (Vec<String>, Vec<Vec<String>>) = serde_json::from_str(&std::fs::read_to_string(&cues_path).expect("cues.json")).unwrap();
    let name = "HuggingFaceTB/SmolLM2-360M";
    let snap = hf_cache_snapshot(name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let lm = FrozenLm { model: load_hf_llama_family_bf16(&snap, 1024, None).unwrap(), tok, name: name.into() };
    let d = lm.model.config.model_dim.get();
    let calib: Vec<f32> = CALIBRATION.iter().flat_map(|t| lm.token_hidden(&lm.encode(t), LATENT)).collect();
    let dcfg = DistillConfig { latent: LayerStats::from_rows(LATENT, &calib, d), w_latent: 3.0, w_kl: 1.0 };
    let vocab = lm.model.config.vocab_size.get();
    let all = fact_set_large(0);
    let trained: Vec<Fact> = all.iter().enumerate().filter(|(i, _)| i % 15 < 5).map(|(_, f)| f.clone()).collect();
    let relation: Vec<usize> = (0..all.len()).filter(|i| i % 15 < 5).map(|i| i / LARGE_PER_RELATION).collect();
    // Candidates per relation: "rel|wording" arguments.
    let qcs: Vec<(usize, String)> = v.iter().map(|a| { let (r, w) = a.split_once('|').expect("rel|wording"); (r.parse().unwrap(), w.to_string()) }).collect();
    for (r, w) in &qcs {
        let (mut pass, mut n, mut dup) = (0, 0, 0);
        let mut args = Vec::new();
        for (fi, f) in trained.iter().enumerate().filter(|(fi, _)| relation[*fi] == *r) {
            let text = format!("Q: {}\nA:", w.replace("{P}", &person(f)));
            if kept[fi].contains(&text) { dup += 1; }
            let tg = teach(&lm, f, &lm.encode(&text), &dcfg);
            let last = &tg.logp[(tg.cue_len - 1) * vocab..];
            let arg = (0..vocab).max_by(|&a, &b| last[a].total_cmp(&last[b])).unwrap() as u32;
            n += 1;
            if passes_anchor(&lm, &tg, &last_anchor(&f.statement)) { pass += 1; }
            args.push(format!("{:?}", lm.tok.decode(&[arg]).unwrap_or_default()));
        }
        println!("rel {r} {w:45} pass {pass}/{n} dup {dup} argmax {}", args.join(" "));
    }
}
