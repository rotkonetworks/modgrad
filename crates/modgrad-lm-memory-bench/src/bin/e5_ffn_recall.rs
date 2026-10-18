//! E5 (docs/design/llm-memory.md §0d): do episodic FFN neurons let the frozen
//! model answer from an experience whose text is no longer anywhere in its
//! input? No retrieval, no text: the past enters only as neuron writes.
//!   cargo run --release -p modgrad-lm-memory-bench --bin e5_ffn_recall
//!
//! PRE-REGISTERED (written before the first run, 2026-10-10):
//! - Per set (3 disjoint sets): 60 episodes = 30 fact statements + 30
//!   distractors. Neurons after block 23: keys = each episode's centred token
//!   states; margin = 99th percentile of calibration-token distinctiveness
//!   (best − runner-up episode similarity). Values solved per episode: Adam,
//!   25 steps, lr = 0.05 × rms(layer-23 states), ‖V‖ ≤ 2 × mean state-row norm,
//!   objective = the episode's own next-token NLL (other neurons off).
//! - Test: the 30 paraphrased questions ("Q: …\nA:"), multiple choice by mean
//!   log-prob over correct + 3 same-category, chance 25%; nothing about the
//!   episode is in the prompt.
//! - Arms: NONE; NEURONS (all 60); ABLATED (all but the correct episode's,
//!   strength 0); TEXT-ORACLE ("Notes: <statement>", the RAG reference).
//! - Reported: statement NLL before/after solving; how often the correct
//!   episode fires on some question token.
//! - PRIMARY: NEURONS − NONE > 10 points and > 2× pooled std across sets →
//!   FFN MEMORY IS USED; mirror → HURTS; else NO EFFECT. Specificity:
//!   NEURONS − ABLATED by the same rule.
//!
//! RESULT 2026-10-10: none 28.9 ± 5.1, neurons 28.9 ± 5.1, ablated 28.9,
//! text-oracle 97.8 → NO EFFECT. Calibrated margin 0.0083: raw centred
//! token states at block 23 are near-collinear (massive outlier dimensions),
//! so 30–32 of 60 episodes never fired even on their own text, and the
//! correct episode fired on 0/30 questions. Solving lowered statement NLL only
//! 7.6 → 6.3. Diagnosis: the hand-built interface (raw cosine keys, raw-state
//! value space) doesn't fit the LM's representation → train the interface
//! (§0e, E6).

use std::sync::Arc;

use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory_bench::bench::{fact_set, CALIBRATION, DISTRACTORS};
use modgrad_lm_memory::{solve_value, EpisodicLayer, FrozenLm, LmInputs, Solve};

const L: usize = 23;

fn mean_std(v: &[f32]) -> (f32, f32) {
    let m = v.iter().sum::<f32>() / v.len() as f32;
    (m, (v.iter().map(|x| (x - m).powi(2)).sum::<f32>() / (v.len() - 1).max(1) as f32).sqrt())
}

fn rule(a: (f32, f32), b: (f32, f32), yes: &str) -> String {
    let (gap, pooled) = (a.0 - b.0, ((a.1 * a.1 + b.1 * b.1) / 2.0).sqrt());
    let v = if gap > 0.10 && gap > 2.0 * pooled { yes } else if -gap > 0.10 && -gap > 2.0 * pooled { "HURTS" } else { "NO EFFECT" };
    format!("{:+.1} points (pooled std {:.1}) → {v}", gap * 100.0, pooled * 100.0)
}

fn main() {
    let snap = hf_cache_snapshot("HuggingFaceTB/SmolLM3-3B").expect("SmolLM3-3B snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let model = load_hf_llama_family(&snap, 512, None).unwrap();
    let lm = FrozenLm { model, tok, name: "HuggingFaceTB/SmolLM3-3B".into() };
    let d = lm.model.config.model_dim.get();
    let calib: Vec<Vec<f32>> = CALIBRATION.iter().map(|t| lm.token_hidden(&lm.encode(t), L)).collect();
    let mut center = vec![0.0f32; d];
    let rows: usize = calib.iter().map(|c| c.len() / d).sum();
    for c in &calib { for r in c.chunks(d) { for (a, x) in center.iter_mut().zip(r) { *a += x / rows as f32; } } }
    let arms = ["none", "neurons", "ablated", "text-oracle"];
    let mut acc: Vec<Vec<f32>> = vec![Vec::new(); arms.len()];
    for set in 0..3 {
        let facts = fact_set(set);
        let texts: Vec<String> = facts.iter().map(|f| f.statement.clone()).chain(DISTRACTORS.iter().map(|s| s.to_string())).collect();
        let toks: Vec<Vec<u32>> = texts.iter().map(|t| lm.encode(t)).collect();
        let states: Vec<Vec<f32>> = toks.iter().map(|t| lm.token_hidden(t, L)).collect();
        let mut layer = EpisodicLayer::new(L, center.clone());
        for s in &states { layer.add(s); }
        let mut dist: Vec<f32> = calib.iter().flat_map(|c| layer.distinctiveness(c)).collect();
        dist.sort_by(f32::total_cmp);
        layer.margin = dist[((dist.len() as f32 * 0.99).ceil() as usize).min(dist.len()) - 1].max(1e-4);
        let all: Vec<f32> = states.iter().flatten().copied().collect();
        let rms = (all.iter().map(|x| x * x).sum::<f32>() / all.len() as f32).sqrt();
        let row_norm = all.chunks(d).map(|r| r.iter().map(|x| x * x).sum::<f32>().sqrt()).sum::<f32>() / (all.len() / d) as f32;
        let solve = Solve { steps: 25, lr: 0.05 * rms, max_norm: 2.0 * row_norm };
        let (mut nb, mut na, mut silent) = (0.0f32, 0.0f32, 0usize);
        for e in 0..texts.len() {
            let (b, a) = solve_value(&lm, &mut layer, e, &toks[e], solve);
            nb += b; na += a;
            silent += layer.values[e].iter().all(|x| *x == 0.0) as usize;
        }
        let n_ep = texts.len() as f32;
        eprintln!("set {set}: margin {:.4}, rms {rms:.3}, statement NLL {:.3} → {:.3}, {silent} episodes never fired on themselves",
            layer.margin, nb / n_ep, na / n_ep);
        let full = Arc::new(layer);
        let mut correct = [0usize; 4];
        let mut fires = 0usize;
        for (k, f) in facts.iter().enumerate() {
            let prompt = lm.encode(&format!("Q: {}\nA:", f.question));
            fires += lm.token_hidden(&prompt, L).chunks(d).any(|r| full.fire(r).map(|x| x.episode) == Some(k)) as usize;
            let conts: Vec<Vec<u32>> = f.candidates.iter().map(|c| lm.encode(&format!(" {c}"))).collect();
            let mut abl = (*full).clone();
            abl.strength[k] = 0.0;
            let inputs = [
                LmInputs::default(),
                LmInputs { episodic: Some(full.clone()), ..Default::default() },
                LmInputs { episodic: Some(Arc::new(abl)), ..Default::default() },
                LmInputs { prefix: lm.encode(&format!("Notes: {}\n", f.statement)), ..Default::default() },
            ];
            for (ai, inp) in inputs.iter().enumerate() {
                let s = lm.score(&prompt, &conts, inp);
                correct[ai] += ((0..s.len()).max_by(|&a, &b| s[a].total_cmp(&s[b])).unwrap() == 0) as usize;
            }
        }
        eprintln!("set {set}: correct episode fires on {fires}/30 questions | {}",
            arms.iter().zip(&correct).map(|(a, c)| format!("{a} {c}/30")).collect::<Vec<_>>().join("  "));
        for ai in 0..4 { acc[ai].push(correct[ai] as f32 / 30.0); }
    }
    println!("E5 results (3 sets × 30 questions, 60 episodes each, chance 25%)");
    let st: Vec<(f32, f32)> = acc.iter().map(|v| mean_std(v)).collect();
    for (a, (m, s)) in arms.iter().zip(&st) { println!("  {a:12} {:5.1}% ± {:4.1}", m * 100.0, s * 100.0); }
    println!("PRIMARY NEURONS − NONE: {}", rule(st[1], st[0], "FFN MEMORY IS USED"));
    println!("specificity NEURONS − ABLATED: {}", rule(st[1], st[2], "SPECIFIC"));
}
