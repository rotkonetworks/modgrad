//! E6d (docs/design/llm-memory.md §0e): does keeping the model's own value
//! and output maps (training only where to read: Wq, Wk, null) make the
//! memory read transfer to unseen relations?
//!   cargo run --release -p modgrad-lm-memory-bench --bin e6d_qk_only
//!
//! Motivation (E6c diagnostics): on held-out relations the trained read
//! attends to the right episode (heads 0/1: 38–45% of attention vs a 6%
//! uniform share at 16 episodes) yet answers wrongly (30% vs the in-context
//! ceiling 79%): retrieval transferred, the trained write (Wv/Wo) didn't.
//!
//! PRE-REGISTERED (written before the first run, 2026-10-10):
//! - QK: from_heads (block 23 heads 9/12/14/4, after block 22), trained
//!   exactly as E6c (2000 steps × 8 `train_example_v2`, episodes 8..=64,
//!   Adam 5e-4, seed 1) except Wv and Wo receive no updates.
//! - FULL: the saved E6c weights (/tmp/claude-1000/e6c-head-c.json).
//! - Evaluation: `fact_set_large` (3 rotations × 90 held-out facts, unseen
//!   relations, real names), memory = the target + (n − 1) random others from
//!   its 90 facts + 30 DISTRACTORS, n ∈ {16, 60}; 4-way, chance 25%. Arms
//!   NONE, QK, FULL (each with target removed), TEXT (target only) and
//!   CEILING (all n episodes pasted as text).
//! - PRIMARY (n = 16): QK − NONE > 10 points and > 2× pooled std across
//!   rotations, AND QK − QK-removed > 10 points → TRANSFERS; else NO
//!   TRANSFER. SECONDARY: QK vs FULL by the same 10-point / 2σ rule; n = 60
//!   reported the same way; share of the NONE → CEILING gap closed.
//!
//! RESULT 2026-10-10 (270 held-out questions per memory size):
//!   n=16: none 23.7 ± 2.3, qk 26.3 (removed 23.0), full 31.5 ± 2.3 (removed
//!   23.7 ± 3.9), text 87.0, ceiling 74.8 → PRIMARY NO TRANSFER (QK +2.6).
//!   n=60: none 23.7, qk 22.6 (removed 21.9), full 27.0 (removed 23.7),
//!   ceiling 53.7.
//! Freezing V/O does not help; it removes the small transfer the full read
//! has (+7.8 points specific at n=16, now measurable with the larger eval:
//! 15% of the NONE→CEILING gap). Unseen relations remain unsolved by a
//! one-layer, 4-head read.

use std::sync::Arc;

use modgrad_compute::neuron::SimpleRng;
use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::adapter::AdapterGrads;
use modgrad_lm_memory_bench::bench::{fact_set_large, train_example_v2, TrainExample, DISTRACTORS};
use modgrad_lm_memory::{AdapterAdam, FrozenLm, LmInputs, MemoryAdapter};
use modgrad_transformer::seq::{cross_entropy_rows, BlockSaved, Segment};

const L: usize = 22;
const HEADS: [usize; 4] = [9, 12, 14, 4];
const STEPS: usize = 2000;
const BATCH: usize = 8;

fn mean_std(v: &[f32]) -> (f32, f32) {
    let m = v.iter().sum::<f32>() / v.len() as f32;
    (m, (v.iter().map(|x| (x - m).powi(2)).sum::<f32>() / (v.len() - 1).max(1) as f32).sqrt())
}

fn rule(a: (f32, f32), b: (f32, f32), yes: &str) -> String {
    let (gap, pooled) = (a.0 - b.0, ((a.1 * a.1 + b.1 * b.1) / 2.0).sqrt());
    let v = if gap > 0.10 && gap > 2.0 * pooled { yes } else if -gap > 0.10 && -gap > 2.0 * pooled { "HURTS" } else { "NO EFFECT" };
    format!("{:+.1} points (pooled std {:.1}) → {v}", gap * 100.0, pooled * 100.0)
}

struct Cached { mem: Vec<f32>, q_toks: Vec<u32>, a_toks: Vec<u32>, q_h: Vec<f32> }

fn cache(lm: &FrozenLm, ex: TrainExample) -> Cached {
    let eps: Vec<Vec<u32>> = ex.episodes.iter().map(|e| lm.encode(e)).collect();
    let mem: Vec<f32> = lm.token_hidden_packed(&eps, L).into_iter().flatten().collect();
    let (q_toks, a_toks) = (lm.encode(&ex.prompt), lm.encode(&ex.answer));
    let toks: Vec<u32> = q_toks.iter().chain(&a_toks).copied().collect();
    let q_h = lm.token_hidden(&toks, L);
    Cached { mem, q_toks, a_toks, q_h }
}

fn grads(lm: &FrozenLm, ad: &MemoryAdapter, c: &Cached) -> (f32, AdapterGrads) {
    let m = &lm.model;
    let (d, vocab) = (m.config.model_dim.get(), m.config.vocab_size.get());
    let n = c.q_toks.len() + c.a_toks.len();
    let segs = [Segment { start: 0, len: n }];
    let pm = ad.prepare(&c.mem);
    let mut h = c.q_h.clone();
    let (delta, rc) = ad.forward(&h, &pm);
    for (x, dx) in h.iter_mut().zip(&delta) { *x += dx; }
    let mut saved: Vec<BlockSaved> = vec![BlockSaved::default(); m.blocks.len()];
    for li in L + 1..m.blocks.len() { m.blocks[li].forward_seq(&mut h, &segs, &m.rope, &m.lambdas, Some(&mut saved[li])); }
    let rows: Vec<usize> = (c.q_toks.len() - 1..n - 1).collect();
    let (logits, _) = m.logits_rows(&h, &rows);
    let (loss, dlogits) = cross_entropy_rows(&logits, &c.a_toks, vocab);
    let mut dh = vec![0.0f32; n * d];
    m.backward_logits_rows(&h, &rows, &dlogits, &mut dh);
    for li in (L + 1..m.blocks.len()).rev() { m.blocks[li].backward_seq_input(&mut dh, &saved[li], &segs, &m.rope, &m.lambdas); }
    (loss, ad.backward(&pm, &rc, &dh))
}

/// In-distribution 10-way accuracy with all episodes and with the target removed.
fn gate(lm: &FrozenLm, ad: Option<&MemoryAdapter>, held: &[TrainExample]) -> (usize, usize) {
    let (mut all, mut rem) = (0, 0);
    for ex in held {
        let eps: Vec<Vec<u32>> = ex.episodes.iter().map(|e| lm.encode(e)).collect();
        let per = lm.token_hidden_packed(&eps, L);
        let vals = &ex.values;
        let truth = vals.iter().position(|v| format!(" {v}") == ex.answer).unwrap();
        let conts: Vec<Vec<u32>> = vals.iter().map(|v| lm.encode(&format!(" {v}"))).collect();
        let prompt = lm.encode(&ex.prompt);
        let pick = |states: Vec<f32>| {
            let inp = match ad { Some(a) => LmInputs { adapter: Some(Arc::new((a.clone(), a.prepare(&states)))), ..Default::default() }, None => LmInputs::default() };
            let s = lm.score(&prompt, &conts, &inp);
            (0..s.len()).max_by(|&a, &b| s[a].total_cmp(&s[b])).unwrap()
        };
        all += (pick(per.iter().flatten().copied().collect()) == truth) as usize;
        rem += (pick(per.iter().enumerate().filter(|(i, _)| *i != ex.target).flat_map(|(_, s)| s.iter().copied()).collect()) == truth) as usize;
    }
    (all, rem)
}

/// Per rotation accuracies for every arm at memory size `n`.
fn evaluate(lm: &FrozenLm, qk: &MemoryAdapter, full: &MemoryAdapter, n: usize) -> Vec<Vec<f32>> {
    // arms: none, qk, qk-removed, full, full-removed, text, ceiling
    let mut acc = vec![Vec::new(); 7];
    let mut drng = SimpleRng::new(300 + n as u64);
    for rot in 0..3 {
        let facts = fact_set_large(rot);
        let pool: Vec<String> = facts.iter().map(|f| f.statement.clone()).chain(DISTRACTORS.iter().map(|s| s.to_string())).collect();
        let mut c = [0usize; 7];
        for (k, f) in facts.iter().enumerate() {
            let mut others: Vec<usize> = (0..pool.len()).filter(|&i| i != k).collect();
            for i in (1..others.len()).rev() { let j = drng.below(i + 1); others.swap(i, j); }
            let mut ids = others[..n - 1].to_vec();
            ids.insert(drng.below(n), k);
            let eps: Vec<Vec<u32>> = ids.iter().map(|&i| lm.encode(&pool[i])).collect();
            let per = lm.token_hidden_packed(&eps, L);
            let all: Vec<f32> = per.iter().flatten().copied().collect();
            let rem: Vec<f32> = ids.iter().zip(&per).filter(|(i, _)| **i != k).flat_map(|(_, s)| s.iter().copied()).collect();
            let prompt = lm.encode(&format!("Q: {}\nA:", f.question));
            let conts: Vec<Vec<u32>> = f.candidates.iter().map(|c| lm.encode(&format!(" {c}"))).collect();
            let best = |inp: &LmInputs| { let s = lm.score(&prompt, &conts, inp); ((0..s.len()).max_by(|&a, &b| s[a].total_cmp(&s[b])).unwrap() == 0) as usize };
            let read = |a: &MemoryAdapter, st: &[f32]| LmInputs { adapter: Some(Arc::new((a.clone(), a.prepare(st)))), ..Default::default() };
            let ctx: Vec<&str> = ids.iter().map(|&i| pool[i].as_str()).collect();
            c[0] += best(&LmInputs::default());
            c[1] += best(&read(qk, &all));
            c[2] += best(&read(qk, &rem));
            c[3] += best(&read(full, &all));
            c[4] += best(&read(full, &rem));
            c[5] += best(&LmInputs { prefix: lm.encode(&format!("Notes: {}\n", f.statement)), ..Default::default() });
            c[6] += best(&LmInputs { prefix: lm.encode(&format!("{}\n", ctx.join(" "))), ..Default::default() });
        }
        eprintln!("  n={n} rotation {rot}: none {} qk {} (removed {}) full {} (removed {}) text {} ceiling {}  (of 90)", c[0], c[1], c[2], c[3], c[4], c[5], c[6]);
        for (i, v) in c.iter().enumerate() { acc[i].push(*v as f32 / 90.0); }
    }
    acc
}

fn main() {
    let snap = hf_cache_snapshot("HuggingFaceTB/SmolLM2-360M").expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let model = load_hf_llama_family(&snap, 2048, None).unwrap();
    let lm = FrozenLm { model, tok, name: "HuggingFaceTB/SmolLM2-360M".into() };
    let full: MemoryAdapter = serde_json::from_slice(&std::fs::read("/tmp/claude-1000/e6c-head-c.json").expect("E6c weights")).unwrap();
    let mut ad = MemoryAdapter::from_heads(&lm.model, L, &HEADS, 0.0);
    let mut opt = AdapterAdam::new(&ad, 5e-4);
    let mut rng = SimpleRng::new(1);
    let mut ema = 0.0f32;
    for step in 1..=STEPS {
        let batch: Vec<Cached> = (0..BATCH).map(|_| { let n = 8 + rng.below(57); cache(&lm, train_example_v2(&mut rng, n)) }).collect();
        let mut acc: Option<AdapterGrads> = None;
        let mut loss = 0.0f32;
        for c in &batch {
            let (l, g) = grads(&lm, &ad, c);
            loss += l / BATCH as f32;
            match acc.as_mut() { Some(a) => a.add(&g), None => acc = Some(g) }
        }
        let mut g = acc.unwrap();
        g.scale(1.0 / BATCH as f32);
        g.wv.iter_mut().for_each(|x| *x = 0.0);
        g.wo.iter_mut().for_each(|x| *x = 0.0);
        opt.step(&mut ad, &g);
        ema = if step == 1 { loss } else { 0.95 * ema + 0.05 * loss };
        if step % 50 == 0 { eprintln!("step {step}: answer NLL (ema) {ema:.3}"); }
    }
    let _ = std::fs::write("/tmp/claude-1000/e6d-qk.json", serde_json::to_vec(&ad).unwrap());
    let names = ["none", "qk", "qk-removed", "full", "full-removed", "text", "ceiling"];
    for n in [16usize, 60] {
        let acc = evaluate(&lm, &ad, &full, n);
        let st: Vec<(f32, f32)> = acc.iter().map(|v| mean_std(v)).collect();
        println!("E6d n={n} (held-out relations, 3 rotations × 90, chance 25%)");
        for (nm, (m, s)) in names.iter().zip(&st) { println!("  {nm:13} {:5.1}% ± {:4.1}", m * 100.0, s * 100.0); }
        let spec = st[1].0 - st[2].0;
        let base = rule(st[1], st[0], "BEATS NONE");
        let gap = if st[6].0 > st[0].0 { (st[1].0 - st[0].0) / (st[6].0 - st[0].0) } else { 0.0 };
        println!("{} n={n}: QK − NONE {base}; QK − removed {:+.1} → {}; QK vs FULL {}; QK closes {:.0}% of the NONE→CEILING gap",
            if n == 16 { "PRIMARY" } else { "secondary" }, spec * 100.0,
            if base.ends_with("BEATS NONE") && spec > 0.10 { "TRANSFERS" } else { "NO TRANSFER" },
            rule(st[1], st[3], "QK BETTER"), gap * 100.0);
    }
}
