//! Key sweep for the memory layer: which layer, pooling and normalisation
//! of the frozen model's own hidden states make the best episode keys?
//! No training. An instrument, not a pre-registered test.
//!   cargo run --release -p modgrad-lm-memory-bench --bin key_sweep [model]
//!
//! Store (per set 0..3): 30 facts + 30 bridges ("P is the person who D.") +
//! 30 distractors = 90 episodes. Queries per item:
//!   exact   = the fact statement itself              → target: the fact
//!   named   = the paraphrased question (shares the name) → target: the fact
//!   descr   = question by description (no name)      → target: the bridge (first hop)
//!   absent  = a named question about a person NOT stored (from another set)
//! Metrics: recall@1/@3 per query type; and AUC of the top score for named
//! (present) vs absent queries (how well a CRI-style threshold can tell "I
//! remember this" from "never seen").
//!
//! RESULT 2026-10-11, SmolLM2-360M (scratchpad keysweep_360m.txt):
//! - Per-dimension standardisation beats centring everywhere, often by a lot.
//!   E.g. layer 27 mean-pooled named recall@1: centred 21.1%, raw 34.4%, std
//!   96.7%. The centred pooled key used in E1/E2 (22% recall) was the
//!   normalisation, not the pooling.
//! - Last-token keys (CRI style) are poor for paraphrased questions (1–19% at
//!   layers 7–23; 65.6% at 27 with std) and fail descriptor queries.
//! - Early-layer token MaxSim + std (layer 7) best separates "stored" vs
//!   "never seen" (AUC 0.940, named r@1 85.6%); late-layer mean + std (27) is
//!   best for named recall (96.7% r@1, 100% r@3, AUC 0.772).
//! - Caveat: descriptor queries reach the bridge at ~100% by lexical overlap
//!   (the description phrase appears in the bridge), not by meaning.
//!
//! RESULT 2026-10-11, SmolLM3-3B (scratchpad keysweep_3b.txt): the same
//! structure. Late mean + std is the index (layer 27: named r@1 87.8%, r@3
//! 97.8%; centred 20.0%). Early MaxSim is the trigger (layer 3 std: AUC
//! 0.934; layer 31 std: AUC 0.951). Best named recall: layer 11 MaxSim raw,
//! 100%. The 3B is not better than the 360M as a key source (360M: 96.7% r@1
//! with late mean + std).

use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory_bench::bench::{fact_set, two_hop_set, CALIBRATION, DISTRACTORS};
use modgrad_lm_memory::FrozenLm;
use modgrad_transformer::seq::Segment;

#[derive(Clone, Copy, PartialEq)]
enum Pool { Last, Mean, MaxSim }
#[derive(Clone, Copy, PartialEq)]
enum Norm { Raw, Centred, Standard }

/// Hidden states after each block in `layers` for `toks` (one pass).
fn states(lm: &FrozenLm, toks: &[u32], layers: &[usize]) -> Vec<Vec<f32>> {
    let m = &lm.model;
    let segs = [Segment { start: 0, len: toks.len() }];
    let mut h = m.embed_seq(toks);
    let mut out = Vec::new();
    for (i, blk) in m.blocks.iter().enumerate().take(layers.iter().max().unwrap() + 1) {
        blk.forward_seq(&mut h, &segs, &m.rope, &m.lambdas, None);
        if layers.contains(&i) { out.push(h.clone()); }
    }
    out
}

struct Stats { mu: Vec<f32>, inv_sd: Vec<f32> }

fn normalise(rows: &[f32], d: usize, norm: Norm, st: &Stats) -> Vec<f32> {
    let mut v: Vec<f32> = rows.to_vec();
    for r in v.chunks_mut(d) {
        match norm {
            Norm::Raw => {}
            Norm::Centred => for (x, m) in r.iter_mut().zip(&st.mu) { *x -= m },
            Norm::Standard => for ((x, m), s) in r.iter_mut().zip(&st.mu).zip(&st.inv_sd) { *x = (*x - m) * s },
        }
        let n = r.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-8);
        r.iter_mut().for_each(|x| *x /= n);
    }
    v
}

/// Key rows for one text: one row (last or mean) or all token rows (MaxSim).
fn key(rows: &[f32], d: usize, pool: Pool) -> Vec<f32> {
    let t = rows.len() / d;
    match pool {
        Pool::Last => rows[(t - 1) * d..].to_vec(),
        Pool::Mean => {
            let mut m = vec![0.0f32; d];
            for r in rows.chunks(d) { for (a, x) in m.iter_mut().zip(r) { *a += x / t as f32; } }
            let n = m.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-8);
            m.iter_mut().for_each(|x| *x /= n);
            m
        }
        Pool::MaxSim => rows.to_vec(),
    }
}

fn score(q: &[f32], k: &[f32], d: usize, pool: Pool) -> f32 {
    let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
    match pool {
        Pool::MaxSim => q.chunks(d).map(|qr| k.chunks(d).map(|kr| dot(qr, kr)).fold(f32::NEG_INFINITY, f32::max)).sum::<f32>() / (q.len() / d) as f32,
        _ => dot(q, k),
    }
}

fn auc(pos: &[f32], neg: &[f32]) -> f32 {
    let mut s = 0.0f32;
    for p in pos { for n in neg { s += if p > n { 1.0 } else if p == n { 0.5 } else { 0.0 }; } }
    s / (pos.len() * neg.len()) as f32
}

fn main() {
    let name = std::env::args().nth(1).unwrap_or("HuggingFaceTB/SmolLM2-360M".into());
    let snap = hf_cache_snapshot(&name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let model = load_hf_llama_family(&snap, 512, None).unwrap();
    let lm = FrozenLm { model, tok, name: name.clone() };
    let d = lm.model.config.model_dim.get();
    let nb = lm.model.blocks.len();
    let layers: Vec<usize> = (3..nb).step_by(4).collect();
    // Calibration statistics per layer (token rows of unrelated text).
    let calib: Vec<Vec<Vec<f32>>> = CALIBRATION.iter().map(|t| states(&lm, &lm.encode(t), &layers)).collect();
    let stats: Vec<Stats> = (0..layers.len()).map(|li| {
        let rows: Vec<&[f32]> = calib.iter().flat_map(|c| c[li].chunks(d)).collect();
        let n = rows.len() as f32;
        let mut mu = vec![0.0f32; d];
        for r in &rows { for (a, x) in mu.iter_mut().zip(*r) { *a += x / n; } }
        let mut var = vec![0.0f32; d];
        for r in &rows { for ((v, x), m) in var.iter_mut().zip(*r).zip(&mu) { *v += (x - m).powi(2) / n; } }
        Stats { mu, inv_sd: var.iter().map(|v| 1.0 / v.sqrt().max(1e-6)).collect() }
    }).collect();

    let pools = [(Pool::Last, "last"), (Pool::Mean, "mean"), (Pool::MaxSim, "maxsim")];
    let norms = [(Norm::Raw, "raw"), (Norm::Centred, "centred"), (Norm::Standard, "std")];
    // results[li][pool][norm] = [r1 exact, r3 exact, r1 named, r3 named, r1 descr, r3 descr, auc] summed over sets
    let mut res = vec![vec![vec![[0.0f32; 7]; 3]; 3]; layers.len()];
    for set in 0..3 {
        let items = two_hop_set(set);
        let absent = fact_set((set + 1) % 3);
        let episodes: Vec<String> = items.iter().map(|t| t.fact.statement.clone())
            .chain(items.iter().map(|t| t.bridge.clone()))
            .chain(DISTRACTORS.iter().map(|s| s.to_string())).collect();
        let ep_states: Vec<Vec<Vec<f32>>> = episodes.iter().map(|e| states(&lm, &lm.encode(e), &layers)).collect();
        let q_states = |texts: Vec<String>| -> Vec<Vec<Vec<f32>>> { texts.iter().map(|t| states(&lm, &lm.encode(t), &layers)).collect() };
        let exact = q_states(items.iter().map(|t| t.fact.statement.clone()).collect());
        let named = q_states(items.iter().map(|t| t.fact.question.clone()).collect());
        let descr = q_states(items.iter().map(|t| t.question.clone()).collect());
        let absq = q_states(absent.iter().map(|f| f.question.clone()).collect());
        let n = items.len();
        for li in 0..layers.len() {
            for (pi, (pool, _)) in pools.iter().enumerate() {
                for (ni, (norm, _)) in norms.iter().enumerate() {
                    let keys: Vec<Vec<f32>> = ep_states.iter().map(|s| key(&normalise(&s[li], d, *norm, &stats[li]), d, *pool)).collect();
                    let rank = |q: &[f32]| -> Vec<(usize, f32)> {
                        let qk = key(&normalise(q, d, *norm, &stats[li]), d, *pool);
                        let mut sc: Vec<(usize, f32)> = keys.iter().enumerate().map(|(i, k)| (i, score(&qk, k, d, *pool))).collect();
                        sc.sort_by(|a, b| b.1.total_cmp(&a.1));
                        sc
                    };
                    let r = &mut res[li][pi][ni];
                    let (mut top_named, mut top_abs) = (Vec::new(), Vec::new());
                    for k in 0..n {
                        let e = rank(&exact[k][li]);
                        r[0] += (e[0].0 == k) as u8 as f32; r[1] += e.iter().take(3).any(|x| x.0 == k) as u8 as f32;
                        let q = rank(&named[k][li]);
                        r[2] += (q[0].0 == k) as u8 as f32; r[3] += q.iter().take(3).any(|x| x.0 == k) as u8 as f32;
                        top_named.push(q[0].1);
                        let ds = rank(&descr[k][li]);
                        r[4] += (ds[0].0 == n + k) as u8 as f32; r[5] += ds.iter().take(3).any(|x| x.0 == n + k) as u8 as f32;
                        top_abs.push(rank(&absq[k][li])[0].1);
                    }
                    r[6] += auc(&top_named, &top_abs) * n as f32;
                }
            }
        }
        eprintln!("set {set} done");
    }
    let tot = 90.0f32;
    println!("{name}: key sweep, 3 sets × 30 (90 queries per type), 90 episodes per set");
    println!("layer pool   norm     | exact r@1 r@3 | named r@1 r@3 | descr r@1 r@3 | present-vs-absent AUC");
    let mut best: Vec<(f32, String)> = Vec::new();
    for (li, l) in layers.iter().enumerate() {
        for (pi, (_, pn)) in pools.iter().enumerate() {
            for (ni, (_, nn)) in norms.iter().enumerate() {
                let r = res[li][pi][ni];
                let line = format!("{l:5} {pn:6} {nn:8} | {:5.1} {:5.1} | {:5.1} {:5.1} | {:5.1} {:5.1} | {:.3}",
                    r[0] / tot * 100.0, r[1] / tot * 100.0, r[2] / tot * 100.0, r[3] / tot * 100.0, r[4] / tot * 100.0, r[5] / tot * 100.0, r[6] / tot);
                println!("{line}");
                best.push((r[2] / tot + r[6] / tot, line));
            }
        }
    }
    best.sort_by(|a, b| b.0.total_cmp(&a.0));
    println!("top 5 by named r@1 + AUC:");
    for (_, l) in best.iter().take(5) { println!("  {l}"); }
}
