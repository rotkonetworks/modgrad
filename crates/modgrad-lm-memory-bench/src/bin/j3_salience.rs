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
//!
//! PRE-REGISTERED J3b (2026-10-20, before running; J3_TARGET=model, block
//! 22, the pilot plus batches 00–02: 32 episodes, ~800 lines): importance as
//! the model's own need, not a label. FUT = log p(rest of the episode | with
//! the line) − log p(rest | without it). ANS = the same for the episode's 12
//! answers asked after it. Important = top third of lines, trivial = bottom
//! third; POS (earliness: more future to lean on it) joins the baselines.
//! - J PREDICTS IT (primary, FUT) if JGAIN or JPEAK has AUROC ≥ 0.70 and
//!   beats every baseline by ≥ 0.05. ANS secondary. Also reported: how well
//!   FUT and ANS sort the labels (4–5 vs 1–2).
//! - Predictions: NO again (J0c); LEN and POS lead FUT (≈ 0.75); ANS sorts
//!   the labels at ≈ 0.7 (the questions were written about important lines),
//!   FUT at ≈ 0.6.
//! RESULT J3b (32 episodes, 505 lines, 169 per third): FUT: JGAIN 0.555,
//! JPEAK 0.497 vs POS 0.784, LEN 0.681. ANS: JGAIN 0.492, JPEAK 0.494 vs LEN
//! 0.697. J PREDICTS IT: NO on both. The model's need does track the labels:
//! FUT sorts 4–5 vs 1–2 at 0.695, ANS at 0.658. Predictions: NO, POS and LEN
//! leading, and ANS ≈ 0.7 right; FUT ≈ 0.6 too low. A read-time J score
//! carries neither kind of importance; the need is measurable (FUT) but
//! only after the fact, so a write rule must learn to predict it.
//!
//! PRE-REGISTERED J3c (2026-10-21, before running; J3_TARGET=model
//! J3_DUMP, the pilot plus batches 00–04: 48 episodes, ~750 lines; probe in
//! benchmarks/j3_salience/probe.py): can a learned linear read of the line's
//! mean centred block-22 row predict the model's need? Ridge, 4 folds by
//! episode, strength by an inner split. Primary target: FUT with position
//! and length regressed out (what neither baseline explains); top vs bottom
//! third, AUROC of the held-out prediction.
//! - LEARNABLE if that AUROC ≥ 0.65 (POS and LEN ≈ 0.5 by construction).
//! - Reported too: ANS likewise, raw FUT, the labels 4–5 vs 1–2 (vs LEN).
//! - Prediction: 0.62 (NO, narrowly); the labels ≈ 0.75 (≈ LEN).
//! RESULT J3c (48 episodes, 734 lines): FUT beyond position and length,
//! probe AUROC 0.737 (POS 0.435, LEN 0.440; r +0.35): LEARNABLE: YES. ANS
//! likewise 0.673; raw FUT 0.855 (POS 0.792); the labels 4–5 vs 1–2 0.985
//! (LEN 0.763). Control: labels and targets shuffled, all 0.50–0.52.
//! Predictions wrong, both low. The fixed J-map reads none of it (J3b);
//! a linear read of the same block-22 row reads most of it. Importance is
//! in the row, not in the J-space: a write rule can learn it at read time.

use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::{FrozenLm, LmInputs};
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
    let paths: Vec<String> = std::env::args().skip(1).collect();
    assert!(!paths.is_empty(), "episodes JSON files (claude -p output or {{episodes: [...]}})");
    let block = std::env::var("J3_BLOCK").ok().and_then(|s| s.parse().ok()).unwrap_or(22usize);
    // J3b (J3_TARGET=model): importance as the model's own need for the line.
    let model_target = std::env::var("J3_TARGET").map_or(false, |v| v == "model");
    let mut episodes = Vec::new();
    for path in &paths {
        let raw: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).expect("read episodes")).expect("parse");
        let doc = if raw.get("structured_output").is_some() { raw["structured_output"].clone() } else if let Some(r) = raw.get("result").and_then(|r| r.as_str()) { serde_json::from_str(r).expect("result JSON") } else { raw };
        episodes.extend(doc["episodes"].as_array().expect("episodes").iter().cloned());
    }

    let name = "HuggingFaceTB/SmolLM2-360M";
    let snap = hf_cache_snapshot(name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    #[allow(unused_mut)]
    let mut model = load_hf_llama_family_bf16(&snap, 2048, None).unwrap();
    if std::env::var("J3_GPU").map_or(false, |v| v == "1") {
        #[cfg(feature = "rocm")]
        { model.upload_weights_to_device().expect("upload"); }
        #[cfg(not(feature = "rocm"))]
        panic!("J3_GPU needs --features rocm");
    }
    let lm = FrozenLm { model, tok, name: name.into() };
    let (d, vocab) = (lm.model.config.model_dim.get(), lm.model.config.vocab_size.get());
    let jacs: Vec<Vec<f32>> = bincode::deserialize(&std::fs::read("benchmarks/j0b_band/jac_all_SmolLM2-360M.bin").expect("J0b's J")).expect("decode J");
    let j = &jacs[block];
    let u: Vec<f32> = (0..vocab).flat_map(|t| token_cotangent(&lm.model, t as u32)).collect();
    let readout = |g: &[f32]| -> Vec<f32> { let mut s = vec![0.0f32; vocab]; gemm_nt(g, WeightView::F32(&u), &mut s, 1, d, vocab); s };
    let apply_j = |h: &[f32]| -> Vec<f32> { (0..d).map(|i| j[i * d..(i + 1) * d].iter().zip(h).map(|(a, x)| a * x).sum()).collect() };
    let norm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();

    // Per line: (importance, [JGAIN, JPEAK, LEN, NORM, LPEAK, POS], FUT, ANS).
    let mut lines: Vec<(i64, [f32; 6], f32, f32)> = Vec::new();
    // J3c (J3_DUMP=file): per line its episode, label, FUT, ANS, POS, LEN and
    // mean centred block row, as JSON lines, for a probe fit outside.
    let mut dump = std::env::var("J3_DUMP").ok().map(|f| std::io::BufWriter::new(std::fs::File::create(f).expect("J3_DUMP")));
    for (ei, e) in episodes.iter().enumerate() {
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
        // J3b: what the line is worth to the model. FUT: log-probability of
        // everything after it, with the line minus without (the rest of the
        // conversation leans on it). ANS: the same for the episode's
        // questions' answers, asked after the whole episode.
        let qs: Vec<(Vec<u32>, Vec<u32>)> = if model_target { e["questions"].as_array().unwrap().iter().map(|q|
            (lm.encode(&format!("User: {}\nAssistant:", q["text"].as_str().unwrap())), lm.encode(&format!(" {}", q["answer"].as_str().unwrap())))).collect() } else { Vec::new() };
        let ans = |ctx: &[u32]| -> f32 { qs.iter().map(|(q, a)| { let p: Vec<u32> = ctx.iter().chain(q).copied().collect(); lm.score(&p, &[a.clone()], &LmInputs::default())[0] }).sum() };
        let ans_full = if model_target { ans(&toks) } else { 0.0 };
        let worth: Vec<(f32, f32)> = spans.iter().map(|&(a, b, _)| {
            if !model_target { return (0.0, 0.0); }
            let without: Vec<u32> = toks[..a].iter().chain(&toks[b..]).copied().collect();
            let fut = if b < n {
                let rest = toks[b..].to_vec();
                lm.score(&toks[..b], &[rest.clone()], &LmInputs::default())[0] - lm.score(&toks[..a], &[rest], &LmInputs::default())[0]
            } else { 0.0 };
            (fut, ans_full - ans(&without))
        }).collect();
        if model_target { eprintln!("episode {ei}/{}: {} lines", episodes.len(), spans.len()); }
        let n_lines = spans.len();
        let mean: Vec<f32> = (0..d).map(|i| (0..n).map(|r| h[r * d + i]).sum::<f32>() / n as f32).collect();
        for (li, (a, b, imp)) in spans.into_iter().enumerate() {
            let mut f = [0.0f32; 6];
            let mut row = vec![0.0f32; d];
            for r in a..b {
                let hc: Vec<f32> = (0..d).map(|i| h[r * d + i] - mean[i]).collect();
                let g = apply_j(&hc);
                f[0] += norm(&g) / norm(&hc).max(1e-6);
                f[1] += top_prob(&readout(&g));
                f[3] += norm(&hc);
                for (x, y) in row.iter_mut().zip(&hc) { *x += y / (b - a) as f32; }
                f[4] += top_prob(&readout(&h[r * d..(r + 1) * d]));
            }
            let k = (b - a) as f32;
            for x in [0, 1, 3, 4] { f[x] /= k; }
            f[2] = k;
            // POS: how early the line comes (more future to lean on it).
            f[5] = 1.0 - li as f32 / n_lines as f32;
            if let Some(w) = dump.as_mut() {
                use std::io::Write;
                writeln!(w, "{}", serde_json::json!({"episode": ei, "label": imp, "fut": worth[li].0, "ans": worth[li].1, "pos": f[5], "len": f[2], "row": row})).unwrap();
            }
            lines.push((imp, f, worth[li].0, worth[li].1));
        }
    }
    drop(dump);
    let names = ["JGAIN", "JPEAK", "LEN", "NORM", "LPEAK", "POS"];
    let report = |title: &str, pos: Vec<&[f32; 6]>, neg: Vec<&[f32; 6]>| {
        println!("{title}: {} important vs {} trivial lines", pos.len(), neg.len());
        let mut a = [0.0f32; 6];
        for k in 0..6 {
            let p: Vec<f32> = pos.iter().map(|f| f[k]).collect();
            let q: Vec<f32> = neg.iter().map(|f| f[k]).collect();
            a[k] = auroc(&p, &q);
            println!("  {:6} AUROC {:.3}   (mean important {:.4}, trivial {:.4})", names[k], a[k], p.iter().sum::<f32>() / p.len() as f32, q.iter().sum::<f32>() / q.len() as f32);
        }
        let best_base = a[2].max(a[3]).max(a[4]).max(if model_target { a[5] } else { 0.0 });
        let jbest = a[0].max(a[1]);
        let yes = jbest >= 0.70 && jbest >= best_base + 0.05;
        println!("J PREDICTS IT: {} (best J {:.3}, best baseline {:.3})", if yes { "YES" } else { "NO" }, jbest, best_base);
    };
    println!("J3 J-salience, {name}, block {block}; {} episodes, {} lines", episodes.len(), lines.len());
    if !model_target {
        report("labelled importance 4–5 vs 1–2", lines.iter().filter(|l| l.0 >= 4).map(|l| &l.1).collect(), lines.iter().filter(|l| l.0 <= 2).map(|l| &l.1).collect());
        return;
    }
    // J3b: the model's importance, top third vs bottom third of lines.
    let third = |v: &dyn Fn(&(i64, [f32; 6], f32, f32)) -> f32| -> (f32, f32) {
        let mut x: Vec<f32> = lines.iter().map(|l| v(l)).collect();
        x.sort_by(|a, b| a.partial_cmp(b).unwrap());
        (x[x.len() / 3], x[2 * x.len() / 3])
    };
    let (lo, hi) = third(&|l| l.2);
    report("FUT (the rest of the conversation leans on it) top vs bottom third", lines.iter().filter(|l| l.2 >= hi).map(|l| &l.1).collect(), lines.iter().filter(|l| l.2 <= lo).map(|l| &l.1).collect());
    let (lo, hi) = third(&|l| l.3);
    report("ANS (the answers lean on it) top vs bottom third", lines.iter().filter(|l| l.3 >= hi).map(|l| &l.1).collect(), lines.iter().filter(|l| l.3 <= lo).map(|l| &l.1).collect());
    // How the model's importance relates to the labelled one.
    let lab = |pick: fn(&(i64, [f32; 6], f32, f32)) -> f32| {
        let p: Vec<f32> = lines.iter().filter(|l| l.0 >= 4).map(pick).collect();
        let q: Vec<f32> = lines.iter().filter(|l| l.0 <= 2).map(pick).collect();
        auroc(&p, &q)
    };
    println!("labelled 4–5 vs 1–2 by the model's importance: FUT AUROC {:.3}, ANS AUROC {:.3}", lab(|l| l.2), lab(|l| l.3));
}
