//! E6c (docs/design/llm-memory.md §0e): does the head-initialised memory read
//! transfer to unseen kinds of fact when trained on many kinds?
//!   cargo run --release -p modgrad-lm-memory-bench --bin e6c_many_relations
//!
//! PRE-REGISTERED (written before the first run, 2026-10-10):
//! - Same model, read and heads as E6b (SmolLM2-360M, after block 22, block
//!   23 heads 9/12/14/4, content-only scores). One trained arm, HEAD-C:
//!   from_heads, 2000 steps × 8 `train_example_v2`s (29 relations × 2
//!   statement and 2 question phrasings, synthetic names, episode count
//!   uniform in 8..=64), Adam lr 5e-4, answer NLL with the text absent.
//!   The 6 evaluation relations (pets, jobs, birth cities, colours, cars,
//!   allergies) and their values never appear in training (unit test).
//! - GATE (in distribution, 100 fresh examples each, seed 99): 16 and 60
//!   episodes; SPECIFIC if all − target-removed > 10 points.
//! - PRIMARY (held-out relations and names, bench fact_set 0..3, 60
//!   episodes, chance 25%): HEAD-C − NONE > 10 points and > 2× pooled std
//!   AND HEAD-C − target-removed > 10 points → TRANSFERS; else NO TRANSFER.
//!   Also reported: 16-episode held-out, TEXT-ORACLE, and E6b's numbers for
//!   reference (head-t 26.7%, removed 24.4%).
//!
//! RESULT 2026-10-10: GATE 16 eps 65/100 vs removed 9/100, 60 eps 43 vs 13
//! → SPECIFIC (stronger than E6b: 51/6, 27/9). PRIMARY (held-out, 60 eps):
//! none 20.0 ± 5.8, head-c 24.4 ± 7.7, removed 18.9, text 86.7 → NO EFFECT,
//! NO TRANSFER. Held-out at 16 eps: 30.0 ± 14.5 vs removed 14.4 (+15.6).
//! Name-swap diagnostic (bin/e6c_names, post hoc): training relations with
//! real names 56 vs 12 (names don't matter); evaluation relations with
//! synthetic names 36/90 vs 21/90 removed, 17/90 none. Reading: partial
//! transfer to unseen relations exists (~+15 points specific at 16
//! memories) but collapses at 60 memories; in-distribution recall is ~2×
//! stronger. 29 relations are still too few, and one 4-head read is
//! interference-limited.

use std::sync::Arc;

use modgrad_compute::neuron::SimpleRng;
use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::adapter::AdapterGrads;
use modgrad_lm_memory_bench::bench::{fact_set, train_example_v2, TrainExample, DISTRACTORS};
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

fn rule(a: (f32, f32), b: (f32, f32)) -> String {
    let (gap, pooled) = (a.0 - b.0, ((a.1 * a.1 + b.1 * b.1) / 2.0).sqrt());
    let v = if gap > 0.10 && gap > 2.0 * pooled { "USES MEMORY" } else if -gap > 0.10 && -gap > 2.0 * pooled { "HURTS" } else { "NO EFFECT" };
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

fn held_out(lm: &FrozenLm, ad: Option<&MemoryAdapter>, n_mem: usize, seed: u64) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let (mut all_v, mut rem_v, mut text_v) = (Vec::new(), Vec::new(), Vec::new());
    let mut drng = SimpleRng::new(seed);
    for set in 0..3 {
        let facts = fact_set(set);
        let pool: Vec<String> = facts.iter().map(|f| f.statement.clone()).chain(DISTRACTORS.iter().map(|s| s.to_string())).collect();
        let (mut c_all, mut c_rem, mut c_text) = (0usize, 0usize, 0usize);
        for (k, f) in facts.iter().enumerate() {
            let ids: Vec<usize> = if n_mem >= pool.len() { (0..pool.len()).collect() } else {
                let mut others: Vec<usize> = (0..pool.len()).filter(|&i| i != k).collect();
                for i in (1..others.len()).rev() { let j = drng.below(i + 1); others.swap(i, j); }
                let mut ids = others[..n_mem - 1].to_vec();
                ids.insert(drng.below(n_mem), k);
                ids
            };
            let eps: Vec<Vec<u32>> = ids.iter().map(|&i| lm.encode(&pool[i])).collect();
            let per = lm.token_hidden_packed(&eps, L);
            let prompt = lm.encode(&format!("Q: {}\nA:", f.question));
            let conts: Vec<Vec<u32>> = f.candidates.iter().map(|c| lm.encode(&format!(" {c}"))).collect();
            let best = |inp: &LmInputs| { let s = lm.score(&prompt, &conts, inp); ((0..s.len()).max_by(|&a, &b| s[a].total_cmp(&s[b])).unwrap() == 0) as usize };
            let with = |states: Vec<f32>| match ad {
                Some(a) => LmInputs { adapter: Some(Arc::new((a.clone(), a.prepare(&states)))), ..Default::default() },
                None => LmInputs::default(),
            };
            c_all += best(&with(per.iter().flatten().copied().collect()));
            c_rem += best(&with(ids.iter().zip(&per).filter(|(i, _)| **i != k).flat_map(|(_, s)| s.iter().copied()).collect()));
            c_text += best(&LmInputs { prefix: lm.encode(&format!("Notes: {}\n", f.statement)), ..Default::default() });
        }
        eprintln!("  held-out set {set}, {n_mem} episodes: all {c_all}/30, removed {c_rem}/30, text {c_text}/30");
        all_v.push(c_all as f32 / 30.0); rem_v.push(c_rem as f32 / 30.0); text_v.push(c_text as f32 / 30.0);
    }
    (all_v, rem_v, text_v)
}

fn main() {
    let snap = hf_cache_snapshot("HuggingFaceTB/SmolLM2-360M").expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let model = load_hf_llama_family(&snap, 512, None).unwrap();
    let lm = FrozenLm { model, tok, name: "HuggingFaceTB/SmolLM2-360M".into() };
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
        opt.step(&mut ad, &g);
        ema = if step == 1 { loss } else { 0.95 * ema + 0.05 * loss };
        if step % 50 == 0 { eprintln!("step {step}: answer NLL (ema) {ema:.3}"); }
    }
    let _ = std::fs::write("/tmp/claude-1000/e6c-head-c.json", serde_json::to_vec(&ad).unwrap());
    for n in [16usize, 60] {
        let held: Vec<TrainExample> = { let mut r = SimpleRng::new(99 + n as u64); (0..100).map(|_| train_example_v2(&mut r, n)).collect() };
        let (a, r) = gate(&lm, Some(&ad), &held);
        eprintln!("gate HEAD-C, {n} episodes: all {a}/100, target removed {r}/100 → {}", if a as i32 - r as i32 > 10 { "SPECIFIC" } else { "NOT SPECIFIC" });
    }
    let (none, _, _) = held_out(&lm, None, 60, 5);
    let (all60, rem60, text60) = held_out(&lm, Some(&ad), 60, 5);
    let (all16, rem16, _) = held_out(&lm, Some(&ad), 16, 6);
    let st = |v: &[f32]| mean_std(v);
    println!("E6c results (held-out relations and names, 3 sets × 30, chance 25%)");
    println!("  none            {:5.1}% ± {:4.1}", st(&none).0 * 100.0, st(&none).1 * 100.0);
    println!("  head-c, 60 eps  {:5.1}% ± {:4.1}   target removed {:5.1}%", st(&all60).0 * 100.0, st(&all60).1 * 100.0, st(&rem60).0 * 100.0);
    println!("  head-c, 16 eps  {:5.1}% ± {:4.1}   target removed {:5.1}%", st(&all16).0 * 100.0, st(&all16).1 * 100.0, st(&rem16).0 * 100.0);
    println!("  text-oracle     {:5.1}%", st(&text60).0 * 100.0);
    let spec = st(&all60).0 - st(&rem60).0;
    let base = rule(st(&all60), st(&none));
    let transfers = base.ends_with("USES MEMORY") && spec > 0.10;
    println!("PRIMARY head-c − NONE: {base}; all − removed {:+.1} points → {}", spec * 100.0, if transfers { "TRANSFERS" } else { "NO TRANSFER" });
}
