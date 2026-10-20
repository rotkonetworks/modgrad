//! J3 (ctm-lm.md §15): does the J-space say what matters? Each line of an
//! episode (generated with an importance label 1–5, `claude -p` generator)
//! is read in context; its rows at block `J3_BLOCK` (22: where the rider's
//! brain perceives) are scored by how much they would steer the output
//! through J0b's J, and by baselines that need no J. The labels are only
//! ground truth here: nothing is trained on them.
//!   cargo run --release -p modgrad-lm-memory-bench --bin j3_salience -- episodes.json
//!
//! PRE-REGISTERED (2026-10-20, before running; pilot: 8 episodes, ~117
//! lines): important = importance 4–5, trivial = 1–2 (3 left out). Scores
//! per line, mean over its tokens, rows centred on the episode's mean row:
//! - JGAIN ‖J·h‖ / ‖h‖ (higher = more salient), JPEAK the J-lens readout's
//!   top probability (higher = more salient);
//! - baselines: LEN (tokens), NORM ‖h‖, LPEAK the logit lens's top
//!   probability.
//! J PREDICTS IMPORTANCE if JGAIN or JPEAK has AUROC ≥ 0.70 and beats every
//! baseline by ≥ 0.05. Pilot only: n ≈ 45 per class, AUROC s.e. ≈ 0.06.
//! Prediction (J0c: content read passively stays out of the J-space):
//! JGAIN ≈ 0.6, JPEAK ≈ 0.55, LEN ≈ 0.65 — NO at write time.
//! RESULT (pilot, 47 vs 46 lines): block 22 JGAIN 0.358, JPEAK 0.464, LEN
//! 0.763, NORM 0.603, LPEAK 0.621. NO: the line's length beats every J
//! score, and JGAIN points the wrong way (trivial lines steer more).
//! Exploratory, not registered: block 27 JGAIN 0.399, JPEAK 0.585. The
//! prediction's NO was right; its values for J were too high.

use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::FrozenLm;
use modgrad_transformer::lens::token_cotangent;
use modgrad_transformer::seq::gemm_nt;
use modgrad_transformer::tensor::WeightView;

/// AUROC of `pos` over `neg` (ties count half).
fn auroc(pos: &[f32], neg: &[f32]) -> f32 {
    let mut s = 0.0f64;
    for p in pos { for n in neg { s += if p > n { 1.0 } else if p == n { 0.5 } else { 0.0 }; } }
    (s / (pos.len() * neg.len()) as f64) as f32
}

fn top_prob(s: &[f32]) -> f32 {
    let m = s.iter().cloned().fold(f32::MIN, f32::max);
    let z: f32 = s.iter().map(|x| (x - m).exp()).sum();
    1.0 / z
}

fn main() {
    let path = std::env::args().nth(1).expect("episodes JSON (claude -p output or {episodes: [...]})");
    let block = std::env::var("J3_BLOCK").ok().and_then(|s| s.parse().ok()).unwrap_or(22usize);
    let raw: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path).expect("read episodes")).expect("parse");
    let doc = if raw.get("structured_output").is_some() { raw["structured_output"].clone() } else if let Some(r) = raw.get("result").and_then(|r| r.as_str()) { serde_json::from_str(r).expect("result JSON") } else { raw };
    let episodes = doc["episodes"].as_array().expect("episodes").clone();

    let name = "HuggingFaceTB/SmolLM2-360M";
    let snap = hf_cache_snapshot(name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let lm = FrozenLm { model: load_hf_llama_family_bf16(&snap, 2048, None).unwrap(), tok, name: name.into() };
    let (d, vocab) = (lm.model.config.model_dim.get(), lm.model.config.vocab_size.get());
    let jacs: Vec<Vec<f32>> = bincode::deserialize(&std::fs::read("benchmarks/j0b_band/jac_all_SmolLM2-360M.bin").expect("J0b's J")).expect("decode J");
    let j = &jacs[block];
    let u: Vec<f32> = (0..vocab).flat_map(|t| token_cotangent(&lm.model, t as u32)).collect();
    let readout = |g: &[f32]| -> Vec<f32> { let mut s = vec![0.0f32; vocab]; gemm_nt(g, WeightView::F32(&u), &mut s, 1, d, vocab); s };
    let apply_j = |h: &[f32]| -> Vec<f32> { (0..d).map(|i| j[i * d..(i + 1) * d].iter().zip(h).map(|(a, x)| a * x).sum()).collect() };
    let norm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();

    // Per line: (importance, [JGAIN, JPEAK, LEN, NORM, LPEAK]).
    let mut lines: Vec<(i64, [f32; 5])> = Vec::new();
    for e in &episodes {
        // The episode as the rider hears it: a header line per session, then
        // "User: …" lines; each line's token span recorded.
        let mut toks: Vec<u32> = Vec::new();
        let mut spans: Vec<(usize, usize, i64)> = Vec::new();
        for s in e["sessions"].as_array().unwrap() {
            toks.extend(lm.encode(&format!("On {}, {}.\n", s["day"].as_str().unwrap(), s["place"].as_str().unwrap())));
            for l in s["lines"].as_array().unwrap() {
                let t = lm.encode(&format!("User: {}\n", l["text"].as_str().unwrap()));
                spans.push((toks.len(), toks.len() + t.len(), l["importance"].as_i64().unwrap()));
                toks.extend(t);
            }
        }
        let h = lm.token_hidden(&toks, block);
        let n = toks.len();
        let mean: Vec<f32> = (0..d).map(|i| (0..n).map(|r| h[r * d + i]).sum::<f32>() / n as f32).collect();
        for (a, b, imp) in spans {
            let mut f = [0.0f32; 5];
            for r in a..b {
                let hc: Vec<f32> = (0..d).map(|i| h[r * d + i] - mean[i]).collect();
                let g = apply_j(&hc);
                f[0] += norm(&g) / norm(&hc).max(1e-6);
                f[1] += top_prob(&readout(&g));
                f[3] += norm(&hc);
                f[4] += top_prob(&readout(&h[r * d..(r + 1) * d]));
            }
            let k = (b - a) as f32;
            for x in [0, 1, 3, 4] { f[x] /= k; }
            f[2] = k;
            lines.push((imp, f));
        }
    }
    let names = ["JGAIN", "JPEAK", "LEN", "NORM", "LPEAK"];
    let pos: Vec<&[f32; 5]> = lines.iter().filter(|l| l.0 >= 4).map(|l| &l.1).collect();
    let neg: Vec<&[f32; 5]> = lines.iter().filter(|l| l.0 <= 2).map(|l| &l.1).collect();
    println!("J3 J-salience vs importance, {name}, block {block}; {} episodes, {} important (4–5) vs {} trivial (1–2) lines", episodes.len(), pos.len(), neg.len());
    let mut a = [0.0f32; 5];
    for k in 0..5 {
        let p: Vec<f32> = pos.iter().map(|f| f[k]).collect();
        let q: Vec<f32> = neg.iter().map(|f| f[k]).collect();
        a[k] = auroc(&p, &q);
        println!("  {:6} AUROC {:.3}   (mean important {:.4}, trivial {:.4})", names[k], a[k], p.iter().sum::<f32>() / p.len() as f32, q.iter().sum::<f32>() / q.len() as f32);
    }
    let best_base = a[2].max(a[3]).max(a[4]);
    let jbest = a[0].max(a[1]);
    let yes = jbest >= 0.70 && jbest >= best_base + 0.05;
    println!("J PREDICTS IMPORTANCE: {} (best J {:.3}, best baseline {:.3})", if yes { "YES" } else { "NO" }, jbest, best_base);
}
