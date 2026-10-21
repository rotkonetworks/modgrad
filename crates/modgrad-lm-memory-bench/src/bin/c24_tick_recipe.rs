//! C24 (ctm-lm.md §16): making the CTM's ticks pay, by the recipe latent-
//! reasoning models use (researched 2026-10-21): Huginn (arXiv 2502.05171)
//! re-injects the input at every iteration and samples the iteration count
//! per sequence; HRM / TRM / Deep Improvement Supervision (2511.16886) and
//! the CTM paper supervise every step; Ouro (2510.25741) and TRM learn or
//! derive when to stop. C16–C22 broke all three: the question was read once
//! as its own chunk (every tick drifted further from it), the tick count was
//! fixed, and only the final, tick-averaged read had a loss. Four ticks never
//! beat one (C16, C17, C22).
//!   cargo run --release -p modgrad-lm-memory-bench --bin c24_tick_recipe
//!
//! Setup as C21 (token rows of BM25's top 20, 360M block 22, rows centred,
//! fusion with BM25 and three-way with MAXSIM; 20000 steps, lr 3e-4; seeds
//! 0 and 1). The brain (CTM + CMM bank 8, 4 pointer slots) runs one tick per
//! call on the same percept, its state carried:
//! - re-injection: the percept every tick is [question rows; candidate
//!   rows]; a line's score is its rows' pointer attention, mean over slots,
//!   normalised over the candidates (the question's own rows excluded);
//! - per-tick supervision, the CTM paper's: loss = ½ (the tick of least
//!   loss + the tick of most certainty, 1 − normalised entropy);
//! - the tick count drawn per question, uniform 1–8.
//! At test: the read after K = 1, 2, 4, 8 ticks, and EXIT (stop when no
//! line's score moves by more than 0.01 between ticks, at most 8).
//!
//! PRE-REGISTERED (2026-10-21, before running; two-seed means, recall@1):
//! - TICKS PAY if the best of K = 2, 4, 8 and EXIT, fused with BM25, is ≥
//!   K = 1 + 3, and also three-way.
//! - Reported: C21's TOK1 (63.1 fused, 66.9 three-way, C22) for reference.
//! - Prediction: NO, narrowly (K = 4 ≈ K = 1 + 2): the questions are one
//!   look-up; the recipe should stop ticks from hurting, not make them pay.
//! RESULT (seed 0 only; seed 1 cancelled): K1 fused 53.6 (alone 34.4), K2
//! 42.2, K4 38.5, K8 37.0; EXIT never fired (8.00 ticks). Ticks hurt more
//! than ever. Not a test of the recipe: the "ticks" were one `chunk_out`
//! call each, and `chunk_out` restarts the sync accumulators every call,
//! so every tick read only the latest z (found by a peer session). The
//! loss also left all but two ticks unsupervised, and the standalone CTM's
//! own run-longer recipe (brain-graph.md §1: answer tick random in [4, 32]
//! plus `settle_penalty`) was missing.
//!
//! PRE-REGISTERED C24b (2026-10-21, before running; replaces C24's tick
//! code; seeds 0 and 1, two-seed means, recall@1): the ticks are
//! `Brain::chunk_ticks` (one loop, the sync carried; its last read equals
//! `chunk_out`'s, tested). The tick count is drawn uniform 4–16 per
//! question. Every tick gets the loss, weight ∝ t (normalised; Deep
//! Improvement Supervision's rising weights), plus `settle_penalty` μ = 1
//! on the last state change. Read at K = 1, 2, 4, 8, 16 and EXIT (≤ 16).
//! - TICKS DON'T HURT if the best of K = 4, 8, 16 fused ≥ C21's TOK1+BM25
//!   (63.1) − 2, and EXIT fires before 16 on average.
//! - TICKS PAY if that best ≥ 63.1 + 3.
//! - Prediction: DON'T HURT yes (≈ 62), PAY no (one-hop questions).
//!
//! RESULT C24b (2026-10-21; result_c24b_seed{0,1}.txt): DON'T HURT NO, PAY
//! NO. Best of K4/8/16 fused 31.8 / 35.4 → 33.6 (bar 61.1); alone @1 6.8 /
//! 8.3 (chance over 20 ≈ 5); EXIT 2.00 / 2.02 ticks. The recaller never left
//! its starting plateau (loss 2.90 → 2.70 / 2.66; C24's per-call loop was at
//! 2.27 by step 5000), so every K reads the same and the settle penalty went
//! to 0 because the state stopped moving, not because it was strong (0.0035
//! vs CE 2.90 at step 1000). The gradient seeding is C25's REC arm's, which
//! trained. Not a test of ticks: a recaller that doesn't learn. Likely the
//! question-free first tick (its query comes from the initial state) plus
//! the loss spread over 4–16 ticks leaving early ticks little signal; not
//! isolated.

use std::time::Instant;

use modgrad_autograd::{Eager, Ops, Tape, Tensor};
use modgrad_compute::neuron::SimpleRng;
use modgrad_ctm::cmm::ctm::settle_penalty;
use modgrad_ctm::cmm::{CmmConfig, CmmMemory, CtmCoreConfig, ParamStore};
use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::brain::{Brain, BrainConfig};
use modgrad_lm_memory::FrozenLm;
use modgrad_lm_memory_bench::locomo::Bm25;
use modgrad_traits::optim::{adam_bias_correction, adamw_update};

const LAYER: usize = 22;
const POOL: usize = 8;
const TOP: usize = 20;

/// A stored line: its text with the session header, its token rows `[n × d]`.
struct Line { text: String, rows: Vec<f32>, n: usize }
struct Q { text: String, rows: Vec<f32>, n: usize, gold: usize }
struct Ep { lines: Vec<Line>, qs: Vec<Q> }
type Raw = Vec<(Vec<(String, Vec<f32>, usize)>, Vec<(String, Vec<f32>, usize, usize)>)>;

fn read(lm: &FrozenLm, dir: &str) -> Vec<Ep> {
    let d = lm.model.config.model_dim.get();
    let mut files: Vec<_> = std::fs::read_dir(dir).expect("data dir").filter_map(|e| e.ok()).map(|e| e.path())
        .filter(|p| p.extension().map_or(false, |x| x == "json")).collect();
    files.sort();
    let mut out = Vec::new();
    for f in files {
        let raw: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&f).unwrap()).unwrap();
        for e in raw["structured_output"]["episodes"].as_array().unwrap() {
            let mut toks: Vec<u32> = Vec::new();
            let mut spans = Vec::new();
            let mut index = std::collections::HashMap::new();
            let mut texts = Vec::new();
            for (si, s) in e["sessions"].as_array().unwrap().iter().enumerate() {
                let head = format!("On {}, {}.", s["day"].as_str().unwrap(), s["place"].as_str().unwrap());
                toks.extend(lm.encode(&format!("{head}\n")));
                for (li, l) in s["lines"].as_array().unwrap().iter().enumerate() {
                    let t = lm.encode(&format!("User: {}\n", l["text"].as_str().unwrap()));
                    index.insert((si, li), spans.len());
                    spans.push((toks.len(), toks.len() + t.len()));
                    texts.push(format!("{head} {}", l["text"].as_str().unwrap()));
                    toks.extend(t);
                }
            }
            let h = lm.token_hidden(&toks, LAYER);
            let lines = spans.iter().zip(texts).map(|(&(a, b), text)| Line { text, rows: h[a * d..b * d].to_vec(), n: b - a }).collect();
            let qs = e["questions"].as_array().unwrap().iter().filter_map(|q| {
                let gold = *index.get(&(q["session"].as_u64()? as usize, q["line"].as_u64()? as usize))?;
                let text = q["text"].as_str()?.to_string();
                let t = lm.encode(&format!("User: {text}\n"));
                Some(Q { rows: lm.token_hidden(&t, LAYER), n: t.len(), text, gold })
            }).collect();
            out.push(Ep { lines, qs });
        }
    }
    out
}

fn argsort(s: &[f32]) -> Vec<usize> { let mut i: Vec<usize> = (0..s.len()).collect(); i.sort_by(|a, b| s[*b].total_cmp(&s[*a])); i }
fn bm25_rank(lines: &[&Line], q: &str) -> Vec<usize> { Bm25::new(&lines.iter().map(|l| l.text.clone()).collect::<Vec<_>>()).rank(q) }

fn main() {
    let env = |k: &str, v: i64| std::env::var(k).ok().and_then(|s| s.parse().ok()).unwrap_or(v);
    let (steps, seed) = (env("C24_STEPS", 20000) as usize, env("C24_SEED", 0) as u64);
    let lr = 3e-4f32;
    let dir = "benchmarks/c13_sonnet";
    let cache = std::env::var("C24_CACHE").ok();
    let name = "HuggingFaceTB/SmolLM2-360M";
    let t0 = Instant::now();
    let all: Vec<Ep> = match cache.as_ref().filter(|f| std::path::Path::new(f).exists()) {
        Some(f) => {
            let raw: Raw = bincode::deserialize(&std::fs::read(f).expect("read cache")).expect("decode cache");
            raw.into_iter().map(|(ls, qs)| Ep {
                lines: ls.into_iter().map(|(text, rows, n)| Line { text, rows, n }).collect(),
                qs: qs.into_iter().map(|(text, rows, n, gold)| Q { text, rows, n, gold }).collect(),
            }).collect()
        }
        None => {
            let snap = hf_cache_snapshot(name).expect("snapshot");
            let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
            let lm = FrozenLm { model: load_hf_llama_family_bf16(&snap, 4096, None).unwrap(), tok, name: name.into() };
            let all = read(&lm, dir);
            if let Some(f) = &cache {
                let raw: Raw = all.iter().map(|e| (e.lines.iter().map(|l| (l.text.clone(), l.rows.clone(), l.n)).collect(),
                    e.qs.iter().map(|q| (q.text.clone(), q.rows.clone(), q.n, q.gold)).collect())).collect();
                std::fs::write(f, bincode::serialize(&raw).unwrap()).expect("write cache");
            }
            all
        }
    };
    let d = all[0].lines[0].rows.len() / all[0].lines[0].n;
    let (n_dev, n_train) = (16, all.len() - 16);
    // Centre on the training store's mean token row, unit rms.
    let mut mu = vec![0.0f32; d];
    let mut nt = 0usize;
    for e in &all[..n_train] { for l in &e.lines { for r in 0..l.n { for i in 0..d { mu[i] += l.rows[r * d + i]; } } nt += l.n; } }
    for v in &mut mu { *v /= nt as f32; }
    let rms = (all[..n_train].iter().flat_map(|e| e.lines.iter()).map(|l| l.rows.iter().enumerate().map(|(j, x)| (x - mu[j % d]).powi(2)).sum::<f32>()).sum::<f32>() / (nt * d) as f32).sqrt();
    let mut all = all;
    for e in &mut all {
        for l in &mut e.lines { for (j, x) in l.rows.iter_mut().enumerate() { *x = (*x - mu[j % d]) / rms; } }
        for q in &mut e.qs { for (j, x) in q.rows.iter_mut().enumerate() { *x = (*x - mu[j % d]) / rms; } }
    }
    println!("C24 tick recipe, {name} block {LAYER}; {} episodes ({n_train} train, {n_dev} test); {} test questions; seed {seed}; read in {:.0}s",
        all.len(), all[n_train..].iter().map(|e| e.qs.len()).sum::<usize>(), t0.elapsed().as_secs_f32());

    let test: Vec<(usize, usize, Vec<usize>)> = (n_train..all.len()).flat_map(|e| {
        let eps: Vec<usize> = (0..POOL).map(|i| n_train + (e - n_train + i) % n_dev).collect();
        (0..all[e].qs.len()).map(move |q| (e, q, eps.clone()))
    }).collect();
    let pool = |eps: &[usize]| -> Vec<&Line> { eps.iter().flat_map(|&e| all[e].lines.iter()).collect() };

    let ranks = |s: &[f32]| -> Vec<usize> { let o = argsort(s); let mut rr = vec![0usize; s.len()]; for (pos, &r) in o.iter().enumerate() { rr[r] = pos; } rr };
    let maxsim = |q: &Q, l: &Line| -> f32 {
        let nr = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
        (0..q.n).map(|a| { let qa = &q.rows[a * d..(a + 1) * d]; (0..l.n).map(|b| { let lb = &l.rows[b * d..(b + 1) * d]; qa.iter().zip(lb).map(|(x, y)| x * y).sum::<f32>() / (nr(qa) * nr(lb)) }).fold(f32::MIN, f32::max) }).sum::<f32>()
    };

    let mut rng = SimpleRng::new(0xC24 + seed);
    let mut store = ParamStore::new();
    let cfg = BrainConfig {
        d_lm: d, heads: 4, d_head: 32, n_action: 64, slots: 4, pairs_per_slot: 16, slot_rank: 16,
        persist: false, gate_bias: 0.0, pointer: true, ptr_dim: 32, ptr_temp: 1.0, ptr_keep: false,
        core: CtmCoreConfig { d_in: 64, d: 256, m_s: 4, nlm_hidden: 8, n_sync: 8, out_dims: 1, syn_depth: 1 },
    };
    let b = Brain::<CmmMemory>::build(cfg, &CmmConfig { m_l: 8, blocks: 1, heads: 4, ..Default::default() }, &mut store, &mut rng);
    let n_p = store.data.len();
    let (mut m1, mut m2) = (vec![0.0f32; n_p], vec![0.0f32; n_p]);
    let mut rng = SimpleRng::new(0xC24_00 + seed);
    let (t0, mut lsum, mut ksum, mut ssum) = (Instant::now(), 0.0f32, 0usize, 0.0f32);
    for step in 0..steps {
        let e = rng.below(n_train);
        if all[e].qs.is_empty() { continue; }
        let q = &all[e].qs[rng.below(all[e].qs.len())];
        let mut eps = vec![e];
        while eps.len() < POOL { let j = rng.below(n_train); if !eps.contains(&j) { eps.push(j); } }
        let lines = pool(&eps);
        let mut top: Vec<usize> = bm25_rank(&lines, &q.text).into_iter().take(TOP).collect();
        if !top.contains(&q.gold) { *top.last_mut().unwrap() = q.gold; }
        let g = top.iter().position(|&i| i == q.gold).unwrap();
        let cand: Vec<&Line> = top.iter().map(|&i| lines[i]).collect();
        let k = 4 + rng.below(13);
        ksum += k;
        let mut tape = Tape::new();
        let leaves = store.lift_tape(&mut tape);
        let (atts, zs, spans, c) = ticks(&mut tape, &leaves, &b, q, &cand, k, d);
        let all_att = tape.vcat(&atts);
        let settle = settle_penalty(&mut tape, &zs[k - 2], &zs[k - 1], 1.0);
        let n_att = tape.vals[all_att.0].data.len();
        let flat = tape.reshape(all_att, 1, n_att);
        let root = tape.hcat(flat, settle);
        let a = tape.vals[all_att.0].data.clone();
        let m = a.len() / (k * c);
        // Per tick: the candidates' normalised scores, the loss, the certainty.
        let per: Vec<(Vec<f32>, f32, f32)> = (0..k).map(|t| {
            let at = &a[t * m * c..(t + 1) * m * c];
            let s = cand_scores(at, &spans, c);
            let z: f32 = s.iter().sum::<f32>().max(1e-12);
            let p: Vec<f32> = s.iter().map(|x| x / z).collect();
            let loss = -p[g].max(1e-9).ln();
            let ent = -p.iter().map(|x| if *x > 0.0 { x * x.ln() } else { 0.0 }).sum::<f32>() / (p.len() as f32).ln();
            (s, loss, 1.0 - ent)
        }).collect();
        // Every tick, weight ∝ t + 1; the settle penalty's seed is 1.
        let wsum = (k * (k + 1) / 2) as f32;
        let mut seed_g = vec![0.0f32; a.len() + 1];
        for t in 0..k {
            let w = (t + 1) as f32 / wsum;
            lsum += w * per[t].1;
            let s = &per[t].0;
            let (sg, z) = (s[g].max(1e-12), s.iter().sum::<f32>().max(1e-12));
            for h in 0..m { for (j, &(lo, hi)) in spans.iter().enumerate() { for i in lo..hi {
                seed_g[t * m * c + h * c + i] += w * (1.0 / m as f32) * (1.0 / z - if j == g { 1.0 / sg } else { 0.0 });
            } } }
        }
        seed_g[a.len()] = 1.0;
        ssum += tape.vals[settle.0].data[0];
        let grads = tape.backward_seeded(root, &seed_g);
        let gr = store.collect_grads(&grads, &leaves);
        let (bc1, bc2) = adam_bias_correction(0.9, 0.999, (step + 1) as u32);
        adamw_update(&mut store.data, &gr, &mut m1, &mut m2, lr, 0.9, 0.999, 1e-8, 0.0, bc1, bc2, 1.0);
        if (step + 1) % 1000 == 0 {
            eprintln!("step {}: loss {:.3} | settle {:.4} | mean ticks {:.1} | {:.3}s/step", step + 1, lsum / 1000.0, ssum / 1000.0, ksum as f32 / 1000.0, t0.elapsed().as_secs_f32() / (step + 1) as f32);
            println!("step {}: loss {:.3} settle {:.4}", step + 1, lsum / 1000.0, ssum / 1000.0);
            lsum = 0.0; ksum = 0; ssum = 0.0;
        }
    }

    // Evaluation: 8 ticks per question, read after K = 1, 2, 4, 8 and EXIT.
    let mut ea = Eager;
    let p = store.lift(&mut ea);
    let names = ["K1", "K2", "K4", "K8", "K16", "EXIT"];
    let mut hits = vec![[0usize; 6]; names.len()];
    let mut bm = [0usize; 2];
    let mut exit_ticks = 0usize;
    for (e, qi, eps) in &test {
        let q = &all[*e].qs[*qi];
        let lines = pool(eps);
        let cand = bm25_rank(&lines, &q.text);
        let k = TOP.min(cand.len());
        let top: Vec<&Line> = cand[..k].iter().map(|&i| lines[i]).collect();
        let gold = cand.iter().position(|&i| std::ptr::eq(lines[i], &all[*e].lines[q.gold])).unwrap();
        let hit = |order: &[usize], n: usize| order.iter().take(n).any(|&r| r == gold);
        let bmo: Vec<usize> = (0..k).collect();
        bm[0] += hit(&bmo, 1) as usize; bm[1] += hit(&bmo, 5) as usize;
        let (atts, _, spans, c) = ticks(&mut ea, &p, &b, q, &top, 16, d);
        let reads: Vec<Vec<f32>> = atts.iter().map(|a| cand_scores(&a.data, &spans, c)).collect();
        let mut exit = 15;
        for t in 1..16 {
            let (za, zb) = (reads[t - 1].iter().sum::<f32>().max(1e-12), reads[t].iter().sum::<f32>().max(1e-12));
            if reads[t].iter().zip(&reads[t - 1]).all(|(x, y)| (x / zb - y / za).abs() < 0.01) { exit = t; break; }
        }
        exit_ticks += exit + 1;
        let mr = ranks(&top.iter().map(|l| maxsim(q, l)).collect::<Vec<_>>());
        for (ni, &t) in [0usize, 1, 3, 7, 15, exit].iter().enumerate() {
            let own = argsort(&reads[t]);
            let rr = ranks(&reads[t]);
            let mut fused: Vec<usize> = (0..k).collect();
            fused.sort_by(|&x, &y| (1.0 / (60.0 + y as f32) + 1.0 / (60.0 + rr[y] as f32)).total_cmp(&(1.0 / (60.0 + x as f32) + 1.0 / (60.0 + rr[x] as f32))));
            let mut three: Vec<usize> = (0..k).collect();
            let sc = |r: usize| 1.0 / (60.0 + r as f32) + 1.0 / (60.0 + rr[r] as f32) + 1.0 / (60.0 + mr[r] as f32);
            three.sort_by(|&x, &y| sc(y).total_cmp(&sc(x)));
            for (oi, o) in [&own, &fused, &three].iter().enumerate() {
                hits[ni][oi * 2] += hit(o, 1) as usize;
                hits[ni][oi * 2 + 1] += hit(o, 5) as usize;
            }
        }
    }
    let n = test.len() as f32;
    let pc = |x: usize| 100.0 * x as f32 / n;
    println!("BM25    recall@1 {:5.1} @5 {:5.1}", pc(bm[0]), pc(bm[1]));
    for (ni, name) in names.iter().enumerate() {
        let h = &hits[ni];
        println!("{name:5} alone @1 {:5.1} @5 {:5.1} | fused @1 {:5.1} @5 {:5.1} | three-way @1 {:5.1} @5 {:5.1}", pc(h[0]), pc(h[1]), pc(h[2]), pc(h[3]), pc(h[4]), pc(h[5]));
    }
    println!("EXIT: {:.2} ticks on average", exit_ticks as f32 / n);
}

/// K ticks over the percept [question rows; candidate rows] in one loop
/// (`Brain::chunk_ticks`, the sync carried): each tick's pointer attention, the
/// candidates' row spans in the percept, and the percept's row count.
fn ticks<O: Ops>(o: &mut O, p: &[O::Val], b: &Brain<CmmMemory>, q: &Q, cand: &[&Line], k: usize, d: usize) -> (Vec<O::Val>, Vec<O::Val>, Vec<(usize, usize)>, usize) {
    let mut rows = q.rows.clone();
    let mut spans = Vec::new();
    for l in cand { let a = rows.len() / d; rows.extend_from_slice(&l.rows); spans.push((a, rows.len() / d)); }
    let c = rows.len() / d;
    let x = o.constant(Tensor::from_slice(&rows, c, d));
    let mut st = b.init(o, p, 1);
    let (atts, zs) = b.chunk_ticks(o, p, &mut st, &x, 1, c, k).into_iter().unzip();
    (atts, zs, spans, c)
}

/// The candidates' scores from one tick's attention `[M × c]`: each line's
/// rows' attention, mean over slots (the question's rows get none).
fn cand_scores(a: &[f32], spans: &[(usize, usize)], c: usize) -> Vec<f32> {
    let m = a.len() / c;
    spans.iter().map(|&(s, e)| (0..m).map(|h| (s..e).map(|j| a[h * c + j]).sum::<f32>()).sum::<f32>() / m as f32).collect()
}
