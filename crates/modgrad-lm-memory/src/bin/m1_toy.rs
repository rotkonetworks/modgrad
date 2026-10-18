//! M1 (ctm-lm.md §15, mechanism tier): the moment memory in a model small
//! enough to understand completely. A ~5.6k-parameter Llama-family model is
//! trained on symbolic facts in context; then the facts are taken out of
//! the context and given back only as stored moments through the same
//! untrained K/V read as E11 (the model's own wk/wv). If the read works
//! here, the toy is the place to account for it mechanistically (M2) and to
//! test that account the way Hilton asks: predict accuracy, and its decay
//! under weight noise, from the mechanism alone.
//!   cargo run --release -p modgrad-lm-memory --bin m1_toy
//!
//! PRE-REGISTERED (written 2026-10-18, before the first run):
//! - Vocabulary (28): BOS, 8 names, 8 values, 6 days, "is", ";", "Q", "?",
//!   "when". A fact: `day name is value ;`. A context: 4 facts about 4
//!   distinct names. A query: `Q name ?` → value, or `Q name when` → day.
//! - Model: 2 Llama blocks (RoPE), d 16, 2 heads × 8, MLP 32, tied
//!   embeddings: 5648 parameters. Adam 3e-3, batch 32, 4000 steps, loss on
//!   the answer token only; one seed.
//! - Evaluation, 1000 fresh worlds (one query each, half value, half day):
//!   IN-CONTEXT (BOS + context + query); NONE (BOS + query); MEMORY (BOS +
//!   query, with each fact's moment — its rows after block 0, taken in the
//!   live context — read into block 1 by `MomentKvRead::from_model(0)`,
//!   untrained).
//! - MEMORY READS if training reaches IN-CONTEXT ≥ 95 and MEMORY ≥
//!   IN-CONTEXT − 5 on both query kinds.
//! - Mechanistic prediction (what M2 will check): block 0 binds the name
//!   into its fact's rows; block 1's query position attends by name to the
//!   fact and copies its value or day. The query needs nothing from the
//!   context in block 0, so the read is exact up to positions: MEMORY ≈
//!   IN-CONTEXT. Chance: 12.5 (values), 16.7 (days).

use modgrad_compute::neuron::SimpleRng;
use modgrad_lm_memory::kv_read::MomentKvRead;
use modgrad_transformer::config::*;
use modgrad_transformer::dims::*;
use modgrad_transformer::model::GptModel;
use modgrad_transformer::seq::{llama_family_model, LlamaLayerWeights, MemPrefix, Segment};

const BOS: u32 = 0;
const NAME0: u32 = 1;
const VAL0: u32 = 9;
const DAY0: u32 = 17;
const IS: u32 = 23;
const SEMI: u32 = 24;
const Q: u32 = 25;
const QM: u32 = 26;
const WHEN: u32 = 27;
const VOCAB: usize = 28;
const D: usize = 16;

struct World { facts: Vec<[u32; 5]>, query: [u32; 3], answer: u32 }

fn world(rng: &mut SimpleRng) -> World {
    let mut names: Vec<u32> = (0..8).collect();
    for i in (1..8).rev() { let j = rng.below(i + 1); names.swap(i, j); }
    let facts: Vec<[u32; 5]> = names[..4].iter().map(|&n| [DAY0 + rng.below(6) as u32, NAME0 + n, IS, VAL0 + rng.below(8) as u32, SEMI]).collect();
    let f = facts[rng.below(4)];
    let when = rng.below(2) == 1;
    World { facts, query: [Q, f[1], if when { WHEN } else { QM }], answer: if when { f[0] } else { f[3] } }
}

fn context(w: &World) -> Vec<u32> { std::iter::once(BOS).chain(w.facts.iter().flatten().copied()).collect() }

fn toy_model(seed: u64) -> GptModel {
    let (nh, hd, f, nl) = (2, 8, 32, 2);
    let config = GptConfig {
        model_dim: ModelDim::new(D), num_heads: NumHeads::new(nh), num_kv_heads: NumKvHeads::new(nh),
        head_dim: HeadDim::new(hd), num_layers: NumLayers::new(nl), vocab_size: VocabSize::new(VOCAB),
        mlp_dim: MlpDim::new(f), max_seq_len: SeqLen::new(64), rope_base: 10_000.0,
        qk_norm_scale: 1.0, use_qk_norm: false, window_pattern: WindowPattern::Full,
        mlp_activation: MlpActivation::SwiGlu, layer_overrides: vec![LayerOverride::default(); nl], tie_embeddings: true,
        logit_cap: 0.0, recurrent_steps: 1, has_exit_gate: false, value_embed: ValueEmbedConfig::default(),
        residual: ResidualConfig { resid_start: 1.0, resid_end: 1.0, x0_start: 0.0, x0_end: 0.0, backout_lambda: 0.0 },
        smear: SmearConfig::default(), precision: Precision::F32, norm_eps: 1e-6,
    };
    let mut rng = SimpleRng::new(seed);
    let mut v = |n: usize, s: f32| -> Vec<f32> { (0..n).map(|_| (rng.below(20001) as f32 / 10000.0 - 1.0) * s).collect() };
    let s_in = (3.0 / D as f32).sqrt();
    let layers = (0..nl).map(|_| LlamaLayerWeights {
        wq: v(D * D, s_in), wk: v(D * D, s_in), wv: v(D * D, s_in), wo: v(D * D, s_in * 0.5),
        gate: v(f * D, s_in), up: v(f * D, s_in), down: v(D * f, (3.0 / f as f32).sqrt() * 0.5),
        attn_norm: vec![1.0; D], mlp_norm: vec![1.0; D],
    }).collect();
    llama_family_model(config, v(VOCAB * D, 1.0), vec![1.0; D], None, layers).unwrap()
}

fn argmax(x: &[f32]) -> usize { (0..x.len()).max_by(|&a, &b| x[a].total_cmp(&x[b])).unwrap() }

/// Logits at the last row of `toks`, with an optional memory prefix into
/// block 1 (`(keys, values, rows)`).
fn last_logits(m: &GptModel, toks: &[u32], mem: Option<&(Vec<f32>, Vec<f32>, usize)>) -> Vec<f32> {
    let segs = [Segment { start: 0, len: toks.len() }];
    let mut h = m.embed_seq(toks);
    for (li, b) in m.blocks.iter().enumerate() {
        match (li, mem) {
            (1, Some((k, v, n))) => b.forward_seq_prefix(&mut h, &segs, &m.rope, &m.lambdas, MemPrefix { keys: k, values: v, n: *n }, None),
            _ => b.forward_seq(&mut h, &segs, &m.rope, &m.lambdas, None),
        }
    }
    m.logits_rows(&h, &[toks.len() - 1]).0
}

/// Each fact's rows after block 0, taken in the live context (BOS + facts).
fn moments(m: &GptModel, w: &World) -> Vec<f32> {
    let toks = context(w);
    let segs = [Segment { start: 0, len: toks.len() }];
    let mut h = m.embed_seq(&toks);
    m.blocks[0].forward_seq(&mut h, &segs, &m.rope, &m.lambdas, None);
    h[D..].to_vec() // fact rows (BOS dropped)
}

fn main() {
    let mut model = toy_model(0x70_0000);
    let n_params: usize = model.params_mut().iter().map(|p| p.len()).sum();
    println!("M1 toy memory: 2 blocks, d {D}, {n_params} parameters");
    let (lr, b1, b2, steps, batch) = (3e-3f32, 0.9f32, 0.999f32, 4000, 32);
    let sizes: Vec<usize> = model.params_mut().iter().map(|p| p.len()).collect();
    let (mut m1, mut m2): (Vec<Vec<f32>>, Vec<Vec<f32>>) = (sizes.iter().map(|&n| vec![0.0; n]).collect(), sizes.iter().map(|&n| vec![0.0; n]).collect());
    let mut rng = SimpleRng::new(0x71_0000);
    for step in 0..steps {
        let ws: Vec<World> = (0..batch).map(|_| world(&mut rng)).collect();
        let mut toks = Vec::new();
        let (mut segs, mut rows, mut targets) = (Vec::new(), Vec::new(), Vec::new());
        for w in &ws {
            let s: Vec<u32> = context(w).into_iter().chain(w.query).collect();
            segs.push(Segment { start: toks.len(), len: s.len() });
            rows.push(toks.len() + s.len() - 1);
            targets.push(w.answer);
            toks.extend(s);
        }
        let (loss, g) = model.lm_grads(&toks, &segs, &rows, &targets);
        let t = (step + 1) as i32;
        let (c1, c2) = (1.0 - b1.powi(t), 1.0 - b2.powi(t));
        for (pi, (p, gp)) in model.params_mut().into_iter().zip(g.parts()).enumerate() {
            for i in 0..p.len() {
                m1[pi][i] = b1 * m1[pi][i] + (1.0 - b1) * gp[i];
                m2[pi][i] = b2 * m2[pi][i] + (1.0 - b2) * gp[i] * gp[i];
                p[i] -= lr * (m1[pi][i] / c1) / ((m2[pi][i] / c2).sqrt() + 1e-8);
            }
        }
        model.retie();
        if step % 500 == 0 || step + 1 == steps { eprintln!("step {step}: loss {loss:.4}"); }
    }

    let read = MomentKvRead::from_model(&model, 0);
    let mut erng = SimpleRng::new(0x72_0000);
    // [arm][kind: 0 value, 1 day] (right, n)
    let mut acc = [[(0usize, 0usize); 2]; 3];
    for _ in 0..1000 {
        let w = world(&mut erng);
        let kind = (w.query[2] == WHEN) as usize;
        let q: Vec<u32> = std::iter::once(BOS).chain(w.query).collect();
        let full: Vec<u32> = context(&w).into_iter().chain(w.query).collect();
        let rows = moments(&model, &w);
        let prefix = read.prepare(&rows);
        let mem = prefix.iter().find(|(l, _, _)| *l == 1).map(|(_, k, v)| (k.clone(), v.clone(), rows.len() / D)).expect("block 1 prefix");
        let picks = [argmax(&last_logits(&model, &full, None)), argmax(&last_logits(&model, &q, None)), argmax(&last_logits(&model, &q, Some(&mem)))];
        for (a, p) in picks.iter().enumerate() { acc[a][kind].0 += (*p as u32 == w.answer) as usize; acc[a][kind].1 += 1; }
    }
    let pct = |x: (usize, usize)| 100.0 * x.0 as f32 / x.1.max(1) as f32;
    for (a, nm) in ["IN-CONTEXT", "NONE", "MEMORY"].iter().enumerate() {
        println!("  {nm:10} value {:5.1} | day {:5.1}", pct(acc[a][0]), pct(acc[a][1]));
    }
    let ok = (0..2).all(|k| pct(acc[0][k]) >= 95.0 && pct(acc[2][k]) >= pct(acc[0][k]) - 5.0);
    println!("MEMORY READS: {}", if ok { "YES" } else { "NO" });
    let _ = std::fs::create_dir_all("benchmarks/m1_toy");
    let _ = std::fs::write("benchmarks/m1_toy/model.bin", bincode::serialize(&model.params_mut().iter().map(|p| p.to_vec()).collect::<Vec<_>>()).unwrap());
}
