//! E6 (docs/design/llm-memory.md §0e): can a *trained* interface let a frozen
//! LM use episodes whose text is nowhere in its input, on templates and names
//! it never saw in training?
//!   cargo run --release -p modgrad-lm-memory-bench --bin e6_symbiosis
//!
//! PRE-REGISTERED (written before the first run, 2026-10-10):
//! - Model SmolLM2-360M (f32, CPU, frozen). Adapter after block 20 of 32,
//!   rank 64, null slot, Wo = 0 at init; per-dimension standardisation from
//!   CALIBRATION + TRAIN_FILLER token states.
//! - Training: 3000 steps, one `train_example` per step (16 episodes: 1 target
//!   fact + other facts + filler; 8 training-only templates, synthetic names),
//!   Adam lr 1e-3, loss = the frozen LM's NLL of the answer tokens after
//!   "Q: <question>\nA:" with the episodes' text absent. Seed 1.
//! - Evaluation (held-out templates and names): the bench `fact_set(0..3)`, 60
//!   episodes each (30 facts + 30 DISTRACTORS), paraphrased questions,
//!   multiple choice (correct + 3 same-category), chance 25%.
//!   Arms: NONE; ADAPTER (all 60); ABLATED (target episode removed);
//!   TEXT-ORACLE ("Notes: <statement>"). Also reported: in-distribution
//!   answer NLL on 100 fresh training-distribution examples (seed 99), with
//!   vs without memory.
//! - PRIMARY: ADAPTER − NONE > 10 points and > 2× pooled std across sets →
//!   INTERFACE LEARNED (generalises to new templates); mirror → HURTS; else
//!   NO EFFECT. Specificity: ADAPTER − ABLATED by the same rule.
//!
//! RESULT 2026-10-10: none 20.0 ± 5.8, adapter 21.1 ± 8.4, ablated 21.1 ±
//! 8.4, text-oracle 86.7 ± 5.8 → NO EFFECT, not specific. In-distribution
//! answer NLL fell 8.30 → 2.97 with memory, but the diagnostic (bin/e6_diag)
//! shows that is a category prior, not recall: 10-way accuracy all 6/100,
//! target removed 6/100, none 5/100; attention on the target episode is 0.138
//! vs a uniform share of 0.064 (2×, far too diffuse), and the null slot is
//! unused. The interface did not learn retrieval in 3000 single-example
//! steps, even in distribution.

use std::sync::Arc;

use modgrad_compute::neuron::SimpleRng;
use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory_bench::bench::{fact_set, train_example, TrainExample, CALIBRATION, DISTRACTORS, TRAIN_FILLER};
use modgrad_lm_memory::{AdapterAdam, FrozenLm, LmInputs, MemoryAdapter};
use modgrad_transformer::seq::{cross_entropy_rows, BlockSaved, Segment};

const L: usize = 20;
const R: usize = 64;
const STEPS: usize = 3000;

fn mean_std(v: &[f32]) -> (f32, f32) {
    let m = v.iter().sum::<f32>() / v.len() as f32;
    (m, (v.iter().map(|x| (x - m).powi(2)).sum::<f32>() / (v.len() - 1).max(1) as f32).sqrt())
}

fn rule(a: (f32, f32), b: (f32, f32), yes: &str) -> String {
    let (gap, pooled) = (a.0 - b.0, ((a.1 * a.1 + b.1 * b.1) / 2.0).sqrt());
    let v = if gap > 0.10 && gap > 2.0 * pooled { yes } else if -gap > 0.10 && -gap > 2.0 * pooled { "HURTS" } else { "NO EFFECT" };
    format!("{:+.1} points (pooled std {:.1}) → {v}", gap * 100.0, pooled * 100.0)
}

/// Episode token states after block L, concatenated.
fn memory_states(lm: &FrozenLm, episodes: &[String]) -> Vec<f32> {
    episodes.iter().flat_map(|e| lm.token_hidden(&lm.encode(e), L)).collect()
}

/// Answer NLL with the adapter (optionally) reading `mem`; with `train`, also
/// returns the adapter gradients.
fn answer_nll(lm: &FrozenLm, ad: &MemoryAdapter, ex: &TrainExample, mem_states: Option<&[f32]>, train: bool)
    -> (f32, Option<modgrad_lm_memory::adapter::AdapterGrads>) {
    let m = &lm.model;
    let d = m.config.model_dim.get();
    let vocab = m.config.vocab_size.get();
    let (p, a) = (lm.encode(&ex.prompt), lm.encode(&ex.answer));
    let toks: Vec<u32> = p.iter().chain(&a).copied().collect();
    let n = toks.len();
    let segs = [Segment { start: 0, len: n }];
    let mut h = lm.token_hidden(&toks, L);
    let prepared = mem_states.map(|s| ad.prepare(s));
    let cache = prepared.as_ref().map(|pm| {
        let (delta, c) = ad.forward(&h, pm);
        for (x, dx) in h.iter_mut().zip(&delta) { *x += dx; }
        c
    });
    let mut saved: Vec<BlockSaved> = vec![BlockSaved::default(); m.blocks.len()];
    for li in L + 1..m.blocks.len() { m.blocks[li].forward_seq(&mut h, &segs, &m.rope, &m.lambdas, Some(&mut saved[li])); }
    let rows: Vec<usize> = (p.len() - 1..n - 1).collect();
    let (logits, _) = m.logits_rows(&h, &rows);
    let (loss, dlogits) = cross_entropy_rows(&logits, &a, vocab);
    if !train { return (loss, None); }
    let mut dh = vec![0.0f32; n * d];
    m.backward_logits_rows(&h, &rows, &dlogits, &mut dh);
    for li in (L + 1..m.blocks.len()).rev() { m.blocks[li].backward_seq_input(&mut dh, &saved[li], &segs, &m.rope, &m.lambdas); }
    (loss, Some(ad.backward(prepared.as_ref().unwrap(), cache.as_ref().unwrap(), &dh)))
}

fn main() {
    let snap = hf_cache_snapshot("HuggingFaceTB/SmolLM2-360M").expect("SmolLM2-360M snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let model = load_hf_llama_family(&snap, 512, None).unwrap();
    let lm = FrozenLm { model, tok, name: "HuggingFaceTB/SmolLM2-360M".into() };
    let d = lm.model.config.model_dim.get();
    let stats: Vec<f32> = CALIBRATION.iter().chain(TRAIN_FILLER).flat_map(|t| lm.token_hidden(&lm.encode(t), L)).collect();
    let rows = stats.len() / d;
    let mut mu = vec![0.0f32; d];
    for r in stats.chunks(d) { for (m, x) in mu.iter_mut().zip(r) { *m += x / rows as f32; } }
    let mut sd = vec![0.0f32; d];
    for r in stats.chunks(d) { for ((s, x), m) in sd.iter_mut().zip(r).zip(&mu) { *s += (x - m).powi(2) / rows as f32; } }
    sd.iter_mut().for_each(|s| *s = s.sqrt());
    let mut ad = MemoryAdapter::new(L, mu, &sd, R, 1);
    let mut opt = AdapterAdam::new(&ad, 1e-3);

    let held: Vec<TrainExample> = { let mut r = SimpleRng::new(99); (0..100).map(|_| train_example(&mut r, 16)).collect() };
    let held_eval = |ad: &MemoryAdapter| -> (f32, f32) {
        let (mut with, mut without) = (0.0f32, 0.0f32);
        for ex in &held {
            let ms = memory_states(&lm, &ex.episodes);
            with += answer_nll(&lm, ad, ex, Some(&ms), false).0;
            without += answer_nll(&lm, ad, ex, None, false).0;
        }
        (with / held.len() as f32, without / held.len() as f32)
    };
    let mut rng = SimpleRng::new(1);
    let mut run = 0.0f32;
    for step in 1..=STEPS {
        let ex = train_example(&mut rng, 16);
        let ms = memory_states(&lm, &ex.episodes);
        let (loss, g) = answer_nll(&lm, &ad, &ex, Some(&ms), true);
        opt.step(&mut ad, g.as_ref().unwrap());
        run = if step == 1 { loss } else { 0.98 * run + 0.02 * loss };
        if step % 100 == 0 { eprintln!("step {step}: train answer NLL (ema) {run:.3}, null bias {:.3}", ad.b[0]); }
        if step % 1000 == 0 {
            let (w, wo) = held_eval(&ad);
            eprintln!("step {step}: held-out in-distribution answer NLL with memory {w:.3}, without {wo:.3}");
        }
    }
    let _ = std::fs::write("/tmp/claude-1000/e6-adapter.json", serde_json::to_vec(&ad).unwrap());

    let arms = ["none", "adapter", "ablated", "text-oracle"];
    let mut acc: Vec<Vec<f32>> = vec![Vec::new(); arms.len()];
    for set in 0..3 {
        let facts = fact_set(set);
        let eps: Vec<String> = facts.iter().map(|f| f.statement.clone()).chain(DISTRACTORS.iter().map(|s| s.to_string())).collect();
        let per: Vec<Vec<f32>> = eps.iter().map(|e| lm.token_hidden(&lm.encode(e), L)).collect();
        let all: Vec<f32> = per.iter().flatten().copied().collect();
        let full = Arc::new((ad.clone(), ad.prepare(&all)));
        let mut correct = [0usize; 4];
        for (k, f) in facts.iter().enumerate() {
            let without: Vec<f32> = per.iter().enumerate().filter(|(i, _)| *i != k).flat_map(|(_, s)| s.iter().copied()).collect();
            let prompt = lm.encode(&format!("Q: {}\nA:", f.question));
            let conts: Vec<Vec<u32>> = f.candidates.iter().map(|c| lm.encode(&format!(" {c}"))).collect();
            let inputs = [
                LmInputs::default(),
                LmInputs { adapter: Some(full.clone()), ..Default::default() },
                LmInputs { adapter: Some(Arc::new((ad.clone(), ad.prepare(&without)))), ..Default::default() },
                LmInputs { prefix: lm.encode(&format!("Notes: {}\n", f.statement)), ..Default::default() },
            ];
            for (ai, inp) in inputs.iter().enumerate() {
                let s = lm.score(&prompt, &conts, inp);
                correct[ai] += ((0..s.len()).max_by(|&a, &b| s[a].total_cmp(&s[b])).unwrap() == 0) as usize;
            }
        }
        eprintln!("set {set}: {}", arms.iter().zip(&correct).map(|(a, c)| format!("{a} {c}/30")).collect::<Vec<_>>().join("  "));
        for ai in 0..4 { acc[ai].push(correct[ai] as f32 / 30.0); }
    }
    println!("E6 results (held-out templates and names; 3 sets × 30, 60 episodes each, chance 25%)");
    let st: Vec<(f32, f32)> = acc.iter().map(|v| mean_std(v)).collect();
    for (a, (m, s)) in arms.iter().zip(&st) { println!("  {a:12} {:5.1}% ± {:4.1}", m * 100.0, s * 100.0); }
    println!("PRIMARY ADAPTER − NONE: {}", rule(st[1], st[0], "INTERFACE LEARNED"));
    println!("specificity ADAPTER − ABLATED: {}", rule(st[1], st[2], "SPECIFIC"));
}
