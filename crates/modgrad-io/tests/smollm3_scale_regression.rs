//! Regression guard for the missing-1/sqrt(head_dim) bug (fixed for the
//! resident path in 2573898): with `use_qk_norm = false`, SmolLM3 must match
//! HF transformers at the exact `1/sqrt(128)` query scale, and perturbing the
//! scale by √2 must BREAK parity — i.e. the parity check can see this bug.
//!
//! Needs the SmolLM3-3B HF cache snapshot and an HF reference dump
//! (scripts/smollm3_ref/dump_ref.py); set SMOLLM3_REF (default below).
//!   cargo test --release -p modgrad-io --test smollm3_scale_regression -- --ignored --nocapture

use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family};
use modgrad_transformer::seq::set_query_scale_mult_for_test;

fn read_f32(p: &str) -> Vec<f32> {
    std::fs::read(p).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}
fn argmax(v: &[f32]) -> usize { (0..v.len()).max_by(|&a, &b| v[a].partial_cmp(&v[b]).unwrap()).unwrap() }

#[test]
#[ignore]
fn query_scale_is_load_bearing_for_hf_parity() {
    let ref_dir = std::env::var("SMOLLM3_REF").unwrap_or("/tmp/claude-1000/smollm3-ref/out".into());
    let Some(snap) = hf_cache_snapshot("HuggingFaceTB/SmolLM3-3B") else { eprintln!("no model"); return };
    let Ok(meta) = std::fs::read_to_string(format!("{ref_dir}/meta.json")) else { eprintln!("no ref"); return };
    let meta: serde_json::Value = serde_json::from_str(&meta).unwrap();
    let ids: Vec<u32> = meta["prompts"][0]["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let reference = read_f32(&format!("{ref_dir}/logits_0.bin"));
    let lm = load_hf_llama_family(&snap, 256, None).unwrap();
    assert!(!lm.config.use_qk_norm);
    assert_eq!(lm.config.head_dim.get(), 128);
    let vocab = lm.config.vocab_size.get();
    let n = ids.len();
    let stats = |mult: f32| {
        set_query_scale_mult_for_test(mult);
        let lg = lm.forward_seq_logits(&ids);
        set_query_scale_mult_for_test(1.0);
        let maxd = lg.iter().zip(&reference).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let top1 = (0..n).filter(|&r| argmax(&lg[r * vocab..(r + 1) * vocab]) == argmax(&reference[r * vocab..(r + 1) * vocab])).count();
        eprintln!("scale x{mult:.4}: max|Δlogit| {maxd:.3e}, top-1 {top1}/{n}");
        (maxd, top1)
    };
    let (d_ok, t_ok) = stats(1.0);
    assert!(d_ok < 2e-3 && t_ok == n, "exact 1/sqrt(128) scale must match HF");
    for m in [std::f32::consts::SQRT_2, 1.0 / std::f32::consts::SQRT_2] {
        let (d, t) = stats(m);
        assert!(d > 0.5 && t < n, "scale x{m} did not break parity — the check is blind to the scale bug");
    }
}
