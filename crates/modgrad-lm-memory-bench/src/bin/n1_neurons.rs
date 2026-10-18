//! N1 (ctm-lm.md §14; after Cammarata 2026, "Neural Networks Are Already
//! Clean": read the network through its own neurons): when the model
//! answers from a stored moment, does the same MLP machinery fire as when it
//! answers from the text of that turn? Native SwiGLU activations
//! (silu(gate)·up, both poles kept) at the answer position, blocks 23–31.
//!   cargo run --release -p modgrad-lm-memory-bench --bin n1_neurons
//!
//! PRE-REGISTERED (written 2026-10-18, before the first run):
//! - SmolLM2-360M bf16. E9's questions (E8 dev worlds 0–7, 256), memory =
//!   the resolved turns. Cue "Q: <question>\nA:"; activations at its last
//!   row.
//! - Arms: NOTES (stamped turns as text before the cue, as TextRead);
//!   NONE; KV-UNTRAINED and KV-TRAINED (moments through the K/V read,
//!   E11's read_seed0.bin); SHUFFLED (KV-TRAINED with another question's
//!   moments: same machinery, wrong memory).
//! - Per layer and question: cosine to NOTES of the activation vector, and
//!   Jaccard overlap of the 64 largest-|activation| neurons with NOTES'.
//!   Report means over questions, per layer and averaged over 23–31.
//! - SAME READERS if KV-TRAINED's mean cosine to NOTES exceeds NONE's by
//!   > 0.10 and SHUFFLED's by > 0.05, and its top-64 overlap is ≥ 1.5×
//!   NONE's. Prediction: yes, rising with depth (answers converge late).
//!
//! RESULT (2026-10-18): SAME READERS: NO by the bar, but ordered as
//! expected: mean cosine to NOTES — SHUFFLED 0.851 < NONE 0.872 <
//! KV-UNTRAINED 0.891 < KV-TRAINED 0.899; at blocks 27–29 TRAINED 0.89–0.91
//! vs NONE 0.83–0.84 vs SHUFFLED 0.79–0.82. The metric is saturated: the
//! answer row is mostly the question itself (NONE already 0.87), so raw
//! similarity can't separate much.
//!
//! PRE-REGISTERED N1b (2026-10-18, after N1, before running): compare what
//! the memory *adds*: Δ_arm = act_arm − act_NONE vs Δ_NOTES = act_NOTES −
//! act_NONE, cosine per layer, mean over questions. ALIGNED if KV-TRAINED's
//! mean Δ-cosine over blocks 23–31 is > 0.30 and exceeds SHUFFLED's by >
//! 0.15. Prediction: ≈ 0.4, peaking at 27–30; SHUFFLED ≈ 0.1.
//!
//! RESULT N1b (2026-10-18): ALIGNED: YES. Mean Δ-cosine with what notes add:
//! KV-TRAINED 0.497, KV-UNTRAINED 0.395, SHUFFLED 0.331 (TRAINED − SHUFFLED
//! +0.166); peaks at block 27 (0.637). SHUFFLED is higher than predicted
//! (0.33 vs 0.1): any memory pushes the answer row in a shared "memory is
//! present" direction; the question-specific part is the gap above it.

use std::sync::Arc;

use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::kv_read::MomentKvRead;
use modgrad_lm_memory_bench::moment_read::world;
use modgrad_lm_memory_bench::timeline::timeline;
use modgrad_lm_memory::{FrozenLm, ReadPath, Recalled, TextRead};
use modgrad_transformer::model::GptModel;
use modgrad_transformer::seq::{BlockSaved, MemPrefix, Segment};

const L: usize = 22;
const TOPK: usize = 64;

/// SwiGLU activations at the last row for blocks `L+1..`, optionally with
/// per-layer memory prefixes.
fn acts(model: &GptModel, toks: &[u32], prefix: Option<&[(usize, Vec<f32>, Vec<f32>)]>) -> Vec<Vec<f32>> {
    let segs = [Segment { start: 0, len: toks.len() }];
    let mut h = model.embed_seq(toks);
    let mut out = Vec::new();
    for (li, blk) in model.blocks.iter().enumerate() {
        let mut saved = BlockSaved::default();
        let save = if li > L { Some(&mut saved) } else { None };
        match prefix.and_then(|p| p.iter().find(|x| x.0 == li)).filter(|x| !x.1.is_empty()) {
            Some((_, k, v)) => {
                let kvd = blk.attn.head_dims().1 * blk.attn.head_dims().2;
                blk.forward_seq_prefix(&mut h, &segs, &model.rope, &model.lambdas, MemPrefix { keys: k, values: v, n: k.len() / kvd, bias: 0.0 }, save);
            }
            None => blk.forward_seq(&mut h, &segs, &model.rope, &model.lambdas, save),
        }
        if li > L {
            let f = saved.gate.len() / toks.len();
            let r = toks.len() - 1;
            out.push((0..f).map(|j| { let g = saved.gate[r * f + j]; (g / (1.0 + (-g).exp())) * saved.up[r * f + j] }).collect());
        }
    }
    out
}

fn cos(a: &[f32], b: &[f32]) -> f32 {
    let (ab, aa, bb) = a.iter().zip(b).fold((0.0f64, 0.0f64, 0.0f64), |(s, x, y), (p, q)| (s + (p * q) as f64, x + (p * p) as f64, y + (q * q) as f64));
    (ab / (aa.sqrt() * bb.sqrt()).max(1e-12)) as f32
}

fn top(a: &[f32]) -> Vec<usize> {
    let mut i: Vec<usize> = (0..a.len()).collect();
    i.sort_by(|&x, &y| a[y].abs().total_cmp(&a[x].abs()));
    i.truncate(TOPK);
    i.sort_unstable();
    i
}

fn jaccard(a: &[usize], b: &[usize]) -> f32 {
    let inter = a.iter().filter(|x| b.binary_search(x).is_ok()).count();
    inter as f32 / (a.len() + b.len() - inter) as f32
}

fn main() {
    let name = "HuggingFaceTB/SmolLM2-360M";
    let snap = hf_cache_snapshot(name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let lm = FrozenLm { model: load_hf_llama_family_bf16(&snap, 2048, None).unwrap(), tok, name: name.into() };
    let trained: MomentKvRead = bincode::deserialize::<(String, MomentKvRead)>(&std::fs::read("benchmarks/e11_kv_read/read_seed0.bin").expect("E11 read")).expect("decode").1;
    let untrained = MomentKvRead::from_model(&lm.model, L);
    let nl = lm.model.blocks.len() - L - 1;
    let arms = ["NONE", "KV-UNTRAINED", "KV-TRAINED", "SHUFFLED"];
    // sums[arm][layer] of cosine and jaccard vs NOTES
    let (mut cs, mut js, mut n) = (vec![vec![0.0f64; nl]; 4], vec![vec![0.0f64; nl]; 4], 0usize);
    let mut ds = vec![vec![0.0f64; nl]; 4];
    for w in 0..8 {
        let wd = world(&lm, L, timeline(w));
        let qs = &wd.t.questions;
        for (qi, q) in qs.iter().enumerate() {
            let cue = lm.encode(&format!("Q: {}\nA:", q.text));
            let rows = |turns: &[usize]| -> Vec<f32> { turns.iter().flat_map(|&i| wd.moments[i].rows.clone()).collect() };
            let notes = TextRead.inputs(&lm, &Recalled { texts: q.resolved.iter().map(|&i| wd.t.turns[i].stamped()).collect(), ..Default::default() });
            let nt: Vec<u32> = notes.prefix.iter().chain(&cue).copied().collect();
            let a_notes = acts(&lm.model, &nt, None);
            let other = &qs[(qi + qs.len() / 2) % qs.len()].resolved;
            let pu = untrained.prepare(&rows(&q.resolved));
            let pt = trained.prepare(&rows(&q.resolved));
            let ps = trained.prepare(&rows(other));
            let arm_acts = [acts(&lm.model, &cue, None), acts(&lm.model, &cue, Some(&pu)), acts(&lm.model, &cue, Some(&pt)), acts(&lm.model, &cue, Some(&ps))];
            for (a, aa) in arm_acts.iter().enumerate() {
                for l in 0..nl {
                    cs[a][l] += cos(&aa[l], &a_notes[l]) as f64;
                    js[a][l] += jaccard(&top(&aa[l]), &top(&a_notes[l])) as f64;
                    let dn: Vec<f32> = a_notes[l].iter().zip(&arm_acts[0][l]).map(|(x, y)| x - y).collect();
                    let da: Vec<f32> = aa[l].iter().zip(&arm_acts[0][l]).map(|(x, y)| x - y).collect();
                    ds[a][l] += if a == 0 { 0.0 } else { cos(&da, &dn) as f64 };
                }
            }
            n += 1;
        }
        eprintln!("world {w} done ({n} questions)");
    }
    let _ = Arc::new(());
    println!("N1 neuron overlap with NOTES, {name} bf16, {n} E9 questions, SwiGLU activations at the answer row, blocks {}–{}", L + 1, L + nl);
    println!("{:14} {}", "", (L + 1..=L + nl).map(|l| format!("{l:>6}")).collect::<String>());
    let mut mean = vec![(0.0f64, 0.0f64); 4];
    for (a, name) in arms.iter().enumerate() {
        let c: Vec<f64> = cs[a].iter().map(|x| x / n as f64).collect();
        let j: Vec<f64> = js[a].iter().map(|x| x / n as f64).collect();
        println!("{:14} {}", format!("{name} cos"), c.iter().map(|x| format!("{x:6.3}")).collect::<String>());
        println!("{:14} {}", format!("{name} top{TOPK}"), j.iter().map(|x| format!("{x:6.3}")).collect::<String>());
        mean[a] = (c.iter().sum::<f64>() / nl as f64, j.iter().sum::<f64>() / nl as f64);
    }
    for (a, name) in arms.iter().enumerate() { println!("mean {name:13} cos {:.3} top{TOPK} {:.3}", mean[a].0, mean[a].1); }
    println!("N1b: cosine of what memory adds (Δ vs NONE) with what NOTES add");
    let mut dm = vec![0.0f64; 4];
    for a in 1..4 {
        let d: Vec<f64> = ds[a].iter().map(|x| x / n as f64).collect();
        println!("{:14} {}", format!("{} Δcos", arms[a]), d.iter().map(|x| format!("{x:6.3}")).collect::<String>());
        dm[a] = d.iter().sum::<f64>() / nl as f64;
    }
    println!("mean Δcos: KV-UNTRAINED {:.3} | KV-TRAINED {:.3} | SHUFFLED {:.3}", dm[1], dm[2], dm[3]);
    println!("ALIGNED (N1b): {}", if dm[2] > 0.30 && dm[2] - dm[3] > 0.15 { "YES" } else { "NO" });
    let same = mean[2].0 - mean[0].0 > 0.10 && mean[2].0 - mean[3].0 > 0.05 && mean[2].1 >= 1.5 * mean[0].1;
    println!("SAME READERS: {}", if same { "YES" } else { "NO" });
}
