//! E6 diagnostic (not a pre-registered test): does the trained adapter recall
//! *specific* episodes in distribution (training templates, fresh names)?
//! Compares answer NLL with all 16 episodes vs with the target removed, and
//! the target's rank among its template's 10 values.
//!   cargo run --release -p modgrad-lm-memory-bench --bin e6_diag

use std::sync::Arc;

use modgrad_compute::neuron::SimpleRng;
use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory_bench::bench::{train_example, train_values};
use modgrad_lm_memory::{FrozenLm, LmInputs, MemoryAdapter};

const L: usize = 20;

fn main() {
    let snap = hf_cache_snapshot("HuggingFaceTB/SmolLM2-360M").expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let model = load_hf_llama_family(&snap, 512, None).unwrap();
    let lm = FrozenLm { model, tok, name: "HuggingFaceTB/SmolLM2-360M".into() };
    let ad: MemoryAdapter = serde_json::from_slice(&std::fs::read("/tmp/claude-1000/e6-adapter.json").unwrap()).unwrap();
    let mut rng = SimpleRng::new(99);
    let (mut c_all, mut c_abl, mut c_none, n) = (0usize, 0usize, 0usize, 100usize);
    let (mut null_m, mut tgt_m, mut share, mut cnt) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    for _ in 0..n {
        let ex = train_example(&mut rng, 16);
        let per: Vec<Vec<f32>> = ex.episodes.iter().map(|e| lm.token_hidden(&lm.encode(e), L)).collect();
        let all: Vec<f32> = per.iter().flatten().copied().collect();
        let abl: Vec<f32> = per.iter().enumerate().filter(|(i, _)| *i != ex.target).flat_map(|(_, s)| s.iter().copied()).collect();
        let vals = train_values(&ex.prompt);
        let truth = vals.iter().position(|v| format!(" {v}") == ex.answer).unwrap();
        let conts: Vec<Vec<u32>> = vals.iter().map(|v| lm.encode(&format!(" {v}"))).collect();
        let prompt = lm.encode(&ex.prompt);
        let pick = |inp: &LmInputs| { let s = lm.score(&prompt, &conts, inp); (0..s.len()).max_by(|&a, &b| s[a].total_cmp(&s[b])).unwrap() };
        c_all += (pick(&LmInputs { adapter: Some(Arc::new((ad.clone(), ad.prepare(&all)))), ..Default::default() }) == truth) as usize;
        c_abl += (pick(&LmInputs { adapter: Some(Arc::new((ad.clone(), ad.prepare(&abl)))), ..Default::default() }) == truth) as usize;
        c_none += (pick(&LmInputs::default()) == truth) as usize;
        let pm = ad.prepare(&all);
        let att = ad.attention(&lm.token_hidden(&prompt, L), &pm);
        let rows: Vec<usize> = per.iter().map(|s| s.len() / ad.d).collect();
        let start: usize = rows[..ex.target].iter().sum();
        let (lo, hi) = (1 + start, 1 + start + rows[ex.target]);
        let nrow = pm.n + 1;
        for a in att.chunks(nrow) { null_m += a[0]; tgt_m += a[lo..hi].iter().sum::<f32>(); share += rows[ex.target] as f32 / pm.n as f32; cnt += 1.0; }
    }
    println!("E6 diag (in-distribution, 10-way, chance 10%): all {c_all}/{n}  target removed {c_abl}/{n}  none {c_none}/{n}");
    println!("attention per question token: null {:.3}, target episode {:.3} (uniform share {:.3})", null_m / cnt, tgt_m / cnt, share / cnt);
}
