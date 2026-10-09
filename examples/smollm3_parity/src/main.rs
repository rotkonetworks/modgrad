//! SmolLM3-3B parity gate (CPU f32, host seq path).
//!
//!   1. tokenizer: Rust `tokenizers` ids == HF ids for every reference prompt
//!   2. logits: every position of each ≥64-token prompt vs HF transformers fp32
//!      (max abs diff, top-1 agreement)
//!   3. greedy generation == HF `generate(do_sample=False)` token for token
//!   4. throughput: forward and forward+input-backward tok/s
//!
//! usage: smollm3_parity <ref_dir> [--gpu] [--repo org/name]  (ref_dir from scripts/smollm3_ref/dump_ref.py)

use std::time::Instant;

use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_transformer::seq::{single_segment, BlockSaved, cross_entropy_rows};

fn read_f32(p: &str) -> Vec<f32> {
    let b = std::fs::read(p).expect(p);
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn argmax(v: &[f32]) -> usize {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() { if x > v[best] { best = i; } }
    best
}

fn main() {
    let ref_dir = std::env::args().nth(1).expect("usage: smollm3_parity <ref_dir> [--gpu]");
    let gpu = std::env::args().any(|a| a == "--gpu");
    if gpu {
        modgrad_transformer::seq::set_device_gemm(true);
        println!("mode: forward GEMMs (m>=64) on GPU via hipBLAS, f32 weights streamed per call");
    } else {
        println!("mode: CPU f32 (matrixmultiply)");
    }
    let gen_only_cpu = gpu; // greedy/backward rows < 64 stay on CPU anyway
    let args: Vec<String> = std::env::args().collect();
    let repo = args.iter().position(|a| a == "--repo").and_then(|i| args.get(i + 1)).cloned()
        .unwrap_or_else(|| "HuggingFaceTB/SmolLM3-3B".into());
    let snap = hf_cache_snapshot(&repo).unwrap_or_else(|| panic!("{repo} not in HF cache"));
    println!("model: {repo}");
    let meta: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(format!("{ref_dir}/meta.json")).unwrap()).unwrap();

    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let t0 = Instant::now();
    let model = load_hf_llama_family(&snap, 512, None).expect("load");
    eprintln!("loaded in {:.1}s", t0.elapsed().as_secs_f32());
    let vocab = model.config.vocab_size.get();

    // ── 1+2: tokenizer + logits parity ──
    let mut all_ok = true;
    for (i, p) in meta["prompts"].as_array().unwrap().iter().enumerate() {
        let ref_ids: Vec<u32> = p["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
        let ours = tok.encode(p["text"].as_str().unwrap()).unwrap();
        let tok_ok = ours == ref_ids;
        all_ok &= tok_ok;
        let ref_logits = read_f32(&format!("{ref_dir}/logits_{i}.bin"));
        let t = Instant::now();
        let logits = model.forward_seq_logits(&ref_ids);
        let secs = t.elapsed().as_secs_f32();
        let n = ref_ids.len();
        assert_eq!(ref_logits.len(), n * vocab);
        let (mut maxd, mut top1, mut sum_abs) = (0.0f32, 0usize, 0.0f64);
        let mut max_ref = 0.0f32;
        for r in 0..n {
            let a = &logits[r * vocab..(r + 1) * vocab];
            let b = &ref_logits[r * vocab..(r + 1) * vocab];
            for j in 0..vocab {
                let dd = (a[j] - b[j]).abs();
                maxd = maxd.max(dd);
                sum_abs += dd as f64;
                max_ref = max_ref.max(b[j].abs());
            }
            if argmax(a) == argmax(b) { top1 += 1; }
        }
        println!("prompt {i}: {n} tok | tokenizer {} | max|Δlogit| {maxd:.3e} (max|logit| {max_ref:.1}) | mean|Δ| {:.2e} | top-1 {top1}/{n} | fwd {secs:.1}s ({:.1} tok/s)",
            if tok_ok { "MATCH" } else { "MISMATCH" }, sum_abs / (n * vocab) as f64, n as f32 / secs);
        all_ok &= top1 == n;
    }

    // ── 3: greedy generation ──
    let g = &meta["gen"];
    let mut ids: Vec<u32> = g["prompt_ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let want: Vec<u32> = g["new_ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let mut got = Vec::new();
    let t = Instant::now();
    for _ in 0..want.len() {
        let segs = single_segment(ids.len());
        let mut h = model.embed_seq(&ids);
        model.forward_blocks_seq(&mut h, &segs, 0..model.blocks.len());
        let (lg, _) = model.logits_rows(&h, &[ids.len() - 1]);
        let nx = argmax(&lg) as u32;
        got.push(nx);
        ids.push(nx);
    }
    let gen_ok = got == want;
    all_ok &= gen_ok;
    println!("greedy ({} tok, {:.1}s, no KV cache): {} | ours: {:?}",
        want.len(), t.elapsed().as_secs_f32(), if gen_ok { "MATCH" } else { "MISMATCH" },
        tok.decode(&got).unwrap());
    if !gen_ok { println!("  want {want:?}\n  got  {got:?}"); }

    let _ = gen_only_cpu;
    // ── 4: throughput, 64-token sequence ──
    let ids: Vec<u32> = meta["prompts"][0]["ids"].as_array().unwrap().iter().take(64).map(|v| v.as_u64().unwrap() as u32).collect();
    let n = ids.len();
    let segs = single_segment(n);
    let t = Instant::now();
    let mut h = model.embed_seq(&ids);
    let mut saved = vec![BlockSaved::default(); model.blocks.len()];
    for (li, b) in model.blocks.iter().enumerate() {
        b.forward_seq(&mut h, &segs, &model.rope, &model.lambdas, Some(&mut saved[li]));
    }
    let rows: Vec<usize> = (0..n - 1).collect();
    let (lg, _) = model.logits_rows(&h, &rows);
    let fwd = t.elapsed().as_secs_f32();
    let (loss, dl) = cross_entropy_rows(&lg, &ids[1..], vocab);
    let mut dh = vec![0.0f32; h.len()];
    model.backward_logits_rows(&h, &rows, &dl, &mut dh);
    for li in (0..model.blocks.len()).rev() {
        model.blocks[li].backward_seq_input(&mut dh, &saved[li], &segs, &model.rope, &model.lambdas);
    }
    let tot = t.elapsed().as_secs_f32();
    let gnorm: f32 = dh.iter().map(|v| v * v).sum::<f32>().sqrt();
    println!("throughput (T={n}, {} threads): fwd+save {fwd:.2}s ({:.1} tok/s) | fwd+bwd(input grads, all 36 layers) {tot:.2}s ({:.1} tok/s) | NLL {loss:.3} | |dL/dembed| {gnorm:.3e}",
        std::env::var("RAYON_NUM_THREADS").unwrap_or_default(), n as f32 / fwd, n as f32 / tot);
    println!("RESULT: {}", if all_ok { "PASS" } else { "FAIL" });
}
