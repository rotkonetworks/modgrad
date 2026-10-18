//! E6b (docs/design/llm-memory.md §0e): does borrowing the frozen model's own
//! retrieval heads give the memory read what E6's from-scratch read never
//! learned?
//!   cargo run --release -p modgrad-lm-memory-bench --bin e6b_heads_init
//!
//! PRE-REGISTERED (written before the first run, 2026-10-10):
//! - Model SmolLM2-360M (f32, CPU, frozen). Read after block 22, reading as
//!   block 23 does (its RMSNorm). Heads chosen by bin/e6_heads (in-context
//!   target mass, seed 7, before this test): block 23 heads 9, 12, 14, 4.
//! - Arms: NONE; HEAD-0 = from_heads, untrained (null score 0); HEAD-T =
//!   from_heads, trained; SCRATCH = 4 random heads × 64 with the same norm,
//!   Wo = 0, trained. Both trained arms see the same examples: 1000 steps × 8
//!   `train_example`s (16 episodes; training templates, synthetic names),
//!   Adam lr 5e-4, loss = the frozen LM's answer NLL with the text absent.
//! - GATE (in distribution, 100 fresh examples, seed 99, 10-way over the
//!   template's values, chance 10%): an arm is SPECIFIC if accuracy with all
//!   episodes − with the target removed > 10 points.
//! - PRIMARY (held-out templates and names, bench fact_set 0..3, 60
//!   episodes, chance 25%): arm − NONE > 10 points and > 2× pooled std →
//!   USES MEMORY; mirror → HURTS; else NO EFFECT; reported for each arm with
//!   its target-removed ablation and TEXT-ORACLE.
//!
//! RESULT 2026-10-10: GATE head-t all 51/100, target removed 6/100 →
//! SPECIFIC (first specific recall from memory with the text absent);
//! scratch 6/6, head-0 5/5, none 5. PRIMARY (held-out): none 20.0 ± 5.8,
//! head-0 21.1, head-t 26.7 ± 14.5 (removed 24.4), scratch 21.1,
//! text-oracle 86.7 → NO EFFECT for every arm. Borrowing the model's own
//! retrieval heads makes recall learnable (scratch learns nothing at the same
//! budget), but what was learned doesn't transfer to new templates and 60
//! episodes. Post-hoc 2×2 diagnostic (templates × episode count, added after
//! this result, not pre-registered) separates the two.
//! DIAG (rerun, gate reproduced 51/6): training templates × 60 episodes: all
//! 27/100 vs removed 9/100 (still specific, half the strength); held-out
//! templates × 16 episodes: all 25/90 (chance) vs removed 16/90. Both factors
//! hurt; unseen templates hurt most → train on many more templates with
//! varied episode counts (E6c).

use std::sync::Arc;

use modgrad_compute::neuron::SimpleRng;
use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::adapter::AdapterGrads;
use modgrad_lm_memory_bench::bench::{fact_set, train_example, train_values, TrainExample, DISTRACTORS};
use modgrad_lm_memory::{AdapterAdam, FrozenLm, LmInputs, MemoryAdapter};
use modgrad_transformer::seq::{cross_entropy_rows, BlockSaved, Segment};

const L: usize = 22;
const HEADS: [usize; 4] = [9, 12, 14, 4];
const STEPS: usize = 1000;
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

struct Cached { ex: TrainExample, mem: Vec<f32>, q_toks: Vec<u32>, a_toks: Vec<u32>, q_h: Vec<f32> }

fn cache(lm: &FrozenLm, ex: TrainExample) -> Cached {
    let eps: Vec<Vec<u32>> = ex.episodes.iter().map(|e| lm.encode(e)).collect();
    let mem: Vec<f32> = lm.token_hidden_packed(&eps, L).into_iter().flatten().collect();
    let (q_toks, a_toks) = (lm.encode(&ex.prompt), lm.encode(&ex.answer));
    let toks: Vec<u32> = q_toks.iter().chain(&a_toks).copied().collect();
    let q_h = lm.token_hidden(&toks, L);
    Cached { ex, mem, q_toks, a_toks, q_h }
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
        let vals = train_values(&ex.prompt);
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

fn main() {
    let snap = hf_cache_snapshot("HuggingFaceTB/SmolLM2-360M").expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let model = load_hf_llama_family(&snap, 512, None).unwrap();
    let lm = FrozenLm { model, tok, name: "HuggingFaceTB/SmolLM2-360M".into() };
    let head0 = MemoryAdapter::from_heads(&lm.model, L, &HEADS, 0.0);
    let norm = head0.norm.clone();
    let mut head_t = head0.clone();
    let mut scratch = MemoryAdapter::random(L, norm, HEADS.len(), 64, 1);
    let (mut opt_h, mut opt_s) = (AdapterAdam::new(&head_t, 5e-4), AdapterAdam::new(&scratch, 5e-4));

    let held: Vec<TrainExample> = { let mut r = SimpleRng::new(99); (0..100).map(|_| train_example(&mut r, 16)).collect() };
    let (a, r) = gate(&lm, Some(&head0), &held);
    eprintln!("gate HEAD-0 (before training): all {a}/100, target removed {r}/100");

    let mut rng = SimpleRng::new(1);
    let (mut eh, mut es) = (0.0f32, 0.0f32);
    for step in 1..=STEPS {
        let batch: Vec<Cached> = (0..BATCH).map(|_| cache(&lm, train_example(&mut rng, 16))).collect();
        for (ad, opt, ema) in [(&mut head_t, &mut opt_h, &mut eh), (&mut scratch, &mut opt_s, &mut es)] {
            let mut acc: Option<AdapterGrads> = None;
            let mut loss = 0.0f32;
            for c in &batch {
                let (l, g) = grads(&lm, ad, c);
                loss += l / BATCH as f32;
                match acc.as_mut() { Some(a) => a.add(&g), None => acc = Some(g) }
            }
            let mut g = acc.unwrap();
            g.scale(1.0 / BATCH as f32);
            opt.step(ad, &g);
            *ema = if step == 1 { loss } else { 0.95 * *ema + 0.05 * loss };
        }
        if step % 50 == 0 { eprintln!("step {step}: answer NLL (ema) head-t {eh:.3} scratch {es:.3}"); }
    }
    for (name, ad) in [("HEAD-T", &head_t), ("SCRATCH", &scratch)] {
        let (a, r) = gate(&lm, Some(ad), &held);
        eprintln!("gate {name}: all {a}/100, target removed {r}/100 → {}", if a as i32 - r as i32 > 10 { "SPECIFIC" } else { "NOT SPECIFIC" });
    }
    let (a, _) = gate(&lm, None, &held);
    eprintln!("gate NONE: {a}/100");
    let _ = std::fs::write("/tmp/claude-1000/e6b-head-t.json", serde_json::to_vec(&head_t).unwrap());
    let _ = std::fs::write("/tmp/claude-1000/e6b-scratch.json", serde_json::to_vec(&scratch).unwrap());

    // Post-hoc diagnostic (not pre-registered): templates × episode count.
    let held60: Vec<TrainExample> = { let mut r = SimpleRng::new(98); (0..100).map(|_| train_example(&mut r, 60)).collect() };
    let (a, r) = gate(&lm, Some(&head_t), &held60);
    eprintln!("diag head-t, training templates, 60 episodes: all {a}/100, target removed {r}/100");
    let (mut c_all, mut c_rem) = (0usize, 0usize);
    let mut drng = SimpleRng::new(97);
    for set in 0..3 {
        let facts = fact_set(set);
        let pool: Vec<String> = facts.iter().map(|f| f.statement.clone()).chain(DISTRACTORS.iter().map(|s| s.to_string())).collect();
        for (k, f) in facts.iter().enumerate() {
            let mut others: Vec<usize> = (0..pool.len()).filter(|&i| i != k).collect();
            for i in (1..others.len()).rev() { let j = drng.below(i + 1); others.swap(i, j); }
            let mut ids: Vec<usize> = others[..15].to_vec();
            ids.insert(drng.below(16), k);
            let eps: Vec<Vec<u32>> = ids.iter().map(|&i| lm.encode(&pool[i])).collect();
            let per = lm.token_hidden_packed(&eps, L);
            let prompt = lm.encode(&format!("Q: {}\nA:", f.question));
            let conts: Vec<Vec<u32>> = f.candidates.iter().map(|c| lm.encode(&format!(" {c}"))).collect();
            let best = |states: Vec<f32>| { let inp = LmInputs { adapter: Some(Arc::new((head_t.clone(), head_t.prepare(&states)))), ..Default::default() };
                let s = lm.score(&prompt, &conts, &inp); ((0..s.len()).max_by(|&a, &b| s[a].total_cmp(&s[b])).unwrap() == 0) as usize };
            c_all += best(per.iter().flatten().copied().collect());
            c_rem += best(ids.iter().zip(&per).filter(|(i, _)| **i != k).flat_map(|(_, s)| s.iter().copied()).collect());
        }
    }
    eprintln!("diag head-t, held-out templates, 16 episodes: all {c_all}/90, target removed {c_rem}/90 (chance 25%)");

    let arms: [(&str, Option<&MemoryAdapter>); 4] = [("none", None), ("head-0", Some(&head0)), ("head-t", Some(&head_t)), ("scratch", Some(&scratch))];
    let mut acc: Vec<Vec<f32>> = vec![Vec::new(); arms.len() * 2 + 1];
    for set in 0..3 {
        let facts = fact_set(set);
        let eps: Vec<Vec<u32>> = facts.iter().map(|f| lm.encode(&f.statement)).chain(DISTRACTORS.iter().map(|s| lm.encode(s))).collect();
        let per = lm.token_hidden_packed(&eps, L);
        let mut correct = vec![0usize; arms.len() * 2 + 1];
        for (k, f) in facts.iter().enumerate() {
            let prompt = lm.encode(&format!("Q: {}\nA:", f.question));
            let conts: Vec<Vec<u32>> = f.candidates.iter().map(|c| lm.encode(&format!(" {c}"))).collect();
            let all: Vec<f32> = per.iter().flatten().copied().collect();
            let rem: Vec<f32> = per.iter().enumerate().filter(|(i, _)| *i != k).flat_map(|(_, s)| s.iter().copied()).collect();
            let best = |inp: &LmInputs| { let s = lm.score(&prompt, &conts, inp); ((0..s.len()).max_by(|&a, &b| s[a].total_cmp(&s[b])).unwrap() == 0) as usize };
            for (ai, (_, ad)) in arms.iter().enumerate() {
                match ad {
                    None => { let c = best(&LmInputs::default()); correct[2 * ai] += c; correct[2 * ai + 1] += c; }
                    Some(a) => {
                        correct[2 * ai] += best(&LmInputs { adapter: Some(Arc::new(((*a).clone(), a.prepare(&all)))), ..Default::default() });
                        correct[2 * ai + 1] += best(&LmInputs { adapter: Some(Arc::new(((*a).clone(), a.prepare(&rem)))), ..Default::default() });
                    }
                }
            }
            correct[arms.len() * 2] += best(&LmInputs { prefix: lm.encode(&format!("Notes: {}\n", f.statement)), ..Default::default() });
        }
        eprintln!("set {set}: {} | text-oracle {}/30",
            arms.iter().enumerate().map(|(ai, (n, _))| format!("{n} {}/30 (removed {})", correct[2 * ai], correct[2 * ai + 1])).collect::<Vec<_>>().join("  "),
            correct[arms.len() * 2]);
        for (i, c) in correct.iter().enumerate() { acc[i].push(*c as f32 / 30.0); }
    }
    println!("E6b results (held-out templates and names; 3 sets × 30, 60 episodes, chance 25%)");
    let st: Vec<(f32, f32)> = acc.iter().map(|v| mean_std(v)).collect();
    for (ai, (n, _)) in arms.iter().enumerate() {
        println!("  {n:8} {:5.1}% ± {:4.1}   target removed {:5.1}%", st[2 * ai].0 * 100.0, st[2 * ai].1 * 100.0, st[2 * ai + 1].0 * 100.0);
    }
    println!("  text-oracle {:5.1}%", st[arms.len() * 2].0 * 100.0);
    for ai in 1..arms.len() { println!("PRIMARY {} − NONE: {}", arms[ai].0, rule(st[2 * ai], st[0])); }
}
