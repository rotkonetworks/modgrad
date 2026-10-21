//! C21 (ctm-lm.md §16): the recaller over token rows. C16–C19b ruled out
//! data, the reader's rows, ticks and the judge's labels as what limits a
//! learned recaller; each stored line was one mean row. Here a line is kept
//! as its own token rows (block 22, read in its episode, as E21 found
//! memory lives on the content tokens), and the brain's pointer attends
//! over the tokens of BM25's top 20 lines; a line's score is the attention
//! its tokens get.
//!   cargo run --release -p modgrad-lm-memory-bench --bin c21_token_recall
//!
//! Setup as C16c (benchmarks/c13_sonnet; train on the first 184 episodes,
//! test on the last 16; a test question's pool is its episode and the next
//! 7 test episodes; BM25 over "On <day>, <place>. <line>"; its top 20
//! reranked; reciprocal-rank fusion with BM25, k = 60; 20000 steps, lr
//! 3e-4; the gold line replaces BM25's 20th in training when missed). Rows
//! centred on the training store's mean token row, unit rms.
//!
//! Arms:
//! - MAXSIM: untrained late interaction, Σ over question tokens of the max
//!   cosine to the line's tokens (R2's MaxSim, on the 360M's block 22).
//! - MEAN1: C16's TICK1 (one mean row per line), rebuilt here as the control.
//! - TOK1: the same brain, one tick, over the lines' token rows.
//!
//! PRE-REGISTERED (2026-10-21, before running; seeds 0 and 1, two-seed
//! means, fused recall@1; 192 test questions):
//! - TOKENS HELP if TOK1+BM25 ≥ BM25 + 5 (61.8) and ≥ MEAN1+BM25 + 3.
//! - Predictions: MAXSIM ≈ 30 alone; MEAN1+BM25 ≈ 61 (C17); TOK1+BM25 ≈ 64
//!   (YES).
//! RESULT (seed 0 / seed 1 / mean; recall@1 alone | fused): BM25 56.8;
//! MAXSIM 58.3 | 60.9 (untrained, both seeds); MEAN1 44.8 / 46.4 / 45.6 |
//! 57.8 / 59.4 / 58.6; TOK1 42.7 / 45.3 / 44.0 | 62.0 / 64.1 / 63.1.
//! Recall@5 alone: TOK1 81.8 / 82.3, MEAN1 75.5 / 76.6, BM25 74.0. TOKENS
//! HELP: YES (63.1 ≥ 61.8, +4.5 over MEAN1; both seeds, +4.2 and +4.7).
//! Predictions right (MAXSIM well above: 58 alone, not 30). The untrained
//! token geometry already retrieves (MAXSIM beats BM25 alone; mean-row
//! cosine was at chance, C16): the mean row was what threw the signal
//! away. Trained TOK1 leads untrained MAXSIM by only 2.2 fused; the 3B
//! judge (C19a) is at 67.7.
//!
//! PRE-REGISTERED C22 (2026-10-21, before running; C21_ARMS=TOK1,TOK4,
//! seeds 0 and 1, two-seed means, recall@1): (a) three-way fusion, BM25 +
//! MAXSIM + the arm (reciprocal ranks, k = 60, each in the top 20); (b)
//! ticks over token rows (TOK4: four ticks, ~340 rows to sift where C17's
//! mean rows gave 20).
//! - THREE-WAY HELPS if TOK1+MAXSIM+BM25 ≥ TOK1+BM25 + 3.
//! - TICKS HELP ON TOKENS if TOK4 (+BM25) ≥ TOK1 (+BM25) + 3.
//! - Predictions: three-way ≈ 66 (YES); TOK4 ≈ TOK1 (NO, as C17).
//! RESULT C22 (seed 0 / seed 1 / mean, recall@1): TOK1+MAXSIM+BM25 66.1 /
//! 67.7 / 66.9 vs TOK1+BM25 62.0 / 64.1 / 63.1: THREE-WAY HELPS: YES
//! (+3.9; the 3B judge, C19a, is at 67.7). TOK4+BM25 61.5 / 60.4 / 61.0,
//! three-way 62.5 / 64.1 / 63.3: TICKS HELP ON TOKENS: NO (−2.1). Both
//! predictions right.

use std::time::Instant;

use modgrad_autograd::{Eager, Ops, Tape, Tensor};
use modgrad_compute::neuron::SimpleRng;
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
fn mean_row(l: &Line, d: usize) -> Vec<f32> { (0..d).map(|i| (0..l.n).map(|r| l.rows[r * d + i]).sum::<f32>() / l.n as f32).collect() }

/// Line scores from the brain: question chunk, then the candidates (token
/// rows, or one mean row each); a line's score is its rows' pointer
/// attention, mean over slots. Returns the attention and each line's row span.
fn brain_att<O: Ops>(o: &mut O, p: &[O::Val], b: &Brain<CmmMemory>, q: &Q, cand: &[&Line], tokens: bool, ticks: usize, d: usize) -> (O::Val, Vec<(usize, usize)>) {
    let mut rows = Vec::new();
    let mut spans = Vec::new();
    for l in cand {
        let a = rows.len() / d;
        if tokens { rows.extend_from_slice(&l.rows); } else { rows.extend(mean_row(l, d)); }
        spans.push((a, rows.len() / d));
    }
    let c = rows.len() / d;
    let mut st = b.init(o, p, 1);
    let qx = o.constant(Tensor::from_slice(&q.rows, q.n, d));
    b.chunk_out(o, p, &mut st, &qx, 1, q.n, ticks);
    let x = o.constant(Tensor::from_slice(&rows, c, d));
    (b.chunk_out(o, p, &mut st, &x, 1, c, ticks).ptr_att.expect("pointer"), spans)
}

fn line_scores(a: &[f32], spans: &[(usize, usize)]) -> Vec<f32> {
    let c = spans.last().unwrap().1;
    let m = a.len() / c;
    spans.iter().map(|&(s, e)| (0..m).map(|h| (s..e).map(|j| a[h * c + j]).sum::<f32>()).sum::<f32>() / m as f32).collect()
}

fn main() {
    let env = |k: &str, v: i64| std::env::var(k).ok().and_then(|s| s.parse().ok()).unwrap_or(v);
    let (steps, seed) = (env("C21_STEPS", 20000) as usize, env("C21_SEED", 0) as u64);
    let lr = 3e-4f32;
    let dir = "benchmarks/c13_sonnet";
    let cache = std::env::var("C21_CACHE").ok();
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
    println!("C21 token recall, {name} block {LAYER}; {} episodes ({n_train} train, {n_dev} test); {} test questions; seed {seed}; read in {:.0}s",
        all.len(), all[n_train..].iter().map(|e| e.qs.len()).sum::<usize>(), t0.elapsed().as_secs_f32());

    let test: Vec<(usize, usize, Vec<usize>)> = (n_train..all.len()).flat_map(|e| {
        let eps: Vec<usize> = (0..POOL).map(|i| n_train + (e - n_train + i) % n_dev).collect();
        (0..all[e].qs.len()).map(move |q| (e, q, eps.clone()))
    }).collect();
    let pool = |eps: &[usize]| -> Vec<&Line> { eps.iter().flat_map(|&e| all[e].lines.iter()).collect() };
    // An arm scores BM25's top 20 (`None`: BM25's own order); recall@1/@5
    // alone and fused, the rest of the pool in BM25's order.
    let mut table: Vec<(String, f32)> = Vec::new();
    let maxsim = |q: &Q, l: &Line| -> f32 {
        let nr = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
        (0..q.n).map(|a| { let qa = &q.rows[a * d..(a + 1) * d]; (0..l.n).map(|b| { let lb = &l.rows[b * d..(b + 1) * d]; qa.iter().zip(lb).map(|(x, y)| x * y).sum::<f32>() / (nr(qa) * nr(lb)) }).fold(f32::MIN, f32::max) }).sum::<f32>()
    };
    let ranks = |s: &[f32]| -> Vec<usize> { let o = argsort(s); let mut rr = vec![0usize; s.len()]; for (pos, &r) in o.iter().enumerate() { rr[r] = pos; } rr };
    let eval = |name: &str, f: &mut dyn FnMut(&Q, &[&Line]) -> Vec<f32>, table: &mut Vec<(String, f32)>| {
        let (mut a1, mut a5, mut f1, mut f5) = (0usize, 0usize, 0usize, 0usize);
        // C22: also BM25 + MAXSIM + the arm.
        let (mut t1, mut t5) = (0usize, 0usize);
        // C23 (C21_DUMP=dir): per test question, the top 5 lines of this arm
        // alone, fused, and three-way, as JSON lines for the reader.
        let mut dump = std::env::var("C21_DUMP").ok().map(|dir| std::io::BufWriter::new(std::fs::File::create(format!("{dir}/{name}.jsonl")).expect("dump")));
        for (e, qi, eps) in &test {
            let q = &all[*e].qs[*qi];
            let lines = pool(eps);
            let cand = bm25_rank(&lines, &q.text);
            let k = TOP.min(cand.len());
            let top: Vec<&Line> = cand[..k].iter().map(|&i| lines[i]).collect();
            let s = f(q, &top);
            let own = argsort(&s);
            let mut rr = vec![0usize; k];
            for (pos, &r) in own.iter().enumerate() { rr[r] = pos; }
            let mut fused: Vec<usize> = (0..k).collect();
            fused.sort_by(|&a, &b| (1.0 / (60.0 + b as f32) + 1.0 / (60.0 + rr[b] as f32)).total_cmp(&(1.0 / (60.0 + a as f32) + 1.0 / (60.0 + rr[a] as f32))));
            let gold = cand.iter().position(|&i| std::ptr::eq(lines[i], &all[*e].lines[q.gold])).unwrap();
            let hit = |order: &[usize], n: usize| order.iter().take(n).any(|&r| r == gold);
            a1 += hit(&own, 1) as usize; a5 += hit(&own, 5) as usize;
            f1 += hit(&fused, 1) as usize; f5 += hit(&fused, 5) as usize;
            let mr = ranks(&top.iter().map(|l| maxsim(q, l)).collect::<Vec<_>>());
            let mut three: Vec<usize> = (0..k).collect();
            let sc = |r: usize| 1.0 / (60.0 + r as f32) + 1.0 / (60.0 + rr[r] as f32) + 1.0 / (60.0 + mr[r] as f32);
            three.sort_by(|&a, &b| sc(b).total_cmp(&sc(a)));
            t1 += hit(&three, 1) as usize; t5 += hit(&three, 5) as usize;
            if let Some(w) = dump.as_mut() {
                use std::io::Write;
                let texts = |o: &[usize]| o.iter().take(5).map(|&r| top[r].text.clone()).collect::<Vec<_>>();
                writeln!(w, "{}", serde_json::json!({"question": q.text, "gold": all[*e].lines[q.gold].text, "alone": texts(&own), "fused": texts(&fused), "three": texts(&three)})).unwrap();
            }
        }
        let n = test.len() as f32;
        println!("{name:7} alone recall@1 {:5.1} @5 {:5.1} | fused recall@1 {:5.1} @5 {:5.1} | +MAXSIM+BM25 recall@1 {:5.1} @5 {:5.1}", 100.0 * a1 as f32 / n, 100.0 * a5 as f32 / n, 100.0 * f1 as f32 / n, 100.0 * f5 as f32 / n, 100.0 * t1 as f32 / n, 100.0 * t5 as f32 / n);
        table.push((name.to_string(), 100.0 * f1 as f32 / n));
        table.push((format!("{name}+3"), 100.0 * t1 as f32 / n));
    };
    eval("BM25", &mut |_, top| (0..top.len()).map(|r| -(r as f32)).collect(), &mut table);
    eval("MAXSIM", &mut |q, top| top.iter().map(|l| maxsim(q, l)).collect(), &mut table);

    // C22: C21_ARMS picks the arms (MEAN<n> / TOK<n>, n ticks).
    let arms_s = std::env::var("C21_ARMS").unwrap_or_else(|_| "MEAN1,TOK1".into());
    for arm in arms_s.split(',').map(|x| x.trim()) {
        let tokens = arm.starts_with("TOK");
        let ticks: usize = arm.trim_start_matches("TOK").trim_start_matches("MEAN").parse().expect("arm MEAN<n> / TOK<n>");
        let mut rng = SimpleRng::new(0xC16 + seed);
        let mut store = ParamStore::new();
        let cfg = BrainConfig {
            d_lm: d, heads: 4, d_head: 32, n_action: 64, slots: 4, pairs_per_slot: 16, slot_rank: 16,
            persist: false, gate_bias: 0.0, pointer: true, ptr_dim: 32, ptr_temp: 1.0, ptr_keep: false,
            core: CtmCoreConfig { d_in: 64, d: 256, m_s: 4, nlm_hidden: 8, n_sync: 8, out_dims: 1, syn_depth: 1 },
        };
        let b = Brain::<CmmMemory>::build(cfg, &CmmConfig { m_l: 8, blocks: 1, heads: 4, ..Default::default() }, &mut store, &mut rng);
        let n_p = store.data.len();
        let (mut m1, mut m2) = (vec![0.0f32; n_p], vec![0.0f32; n_p]);
        let mut rng = SimpleRng::new(0xC16_00 + seed);
        let (t0, mut lsum) = (Instant::now(), 0.0f32);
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
            let mut tape = Tape::new();
            let leaves = store.lift_tape(&mut tape);
            let (att, spans) = brain_att(&mut tape, &leaves, &b, q, &cand, tokens, ticks, d);
            let a = tape.vals[att.0].data.clone();
            let c = spans.last().unwrap().1;
            let m = a.len() / c;
            let pg = line_scores(&a, &spans)[g];
            lsum += -pg.max(1e-9).ln();
            let mut seed_g = vec![0.0f32; a.len()];
            for h in 0..m { for j in spans[g].0..spans[g].1 { seed_g[h * c + j] = -1.0 / (m as f32 * pg.max(1e-9)); } }
            let grads = tape.backward_seeded(att, &seed_g);
            let gr = store.collect_grads(&grads, &leaves);
            let (bc1, bc2) = adam_bias_correction(0.9, 0.999, (step + 1) as u32);
            adamw_update(&mut store.data, &gr, &mut m1, &mut m2, lr, 0.9, 0.999, 1e-8, 0.0, bc1, bc2, 1.0);
            if (step + 1) % 1000 == 0 {
                eprintln!("{arm} step {}: loss {:.3} | {:.3}s/step", step + 1, lsum / 1000.0, t0.elapsed().as_secs_f32() / (step + 1) as f32);
                println!("{arm} step {}: loss {:.3}", step + 1, lsum / 1000.0);
                lsum = 0.0;
            }
        }
        let mut ea = Eager;
        let p = store.lift(&mut ea);
        eval(arm, &mut |q, top| { let (att, spans) = brain_att(&mut ea, &p, &b, q, top, tokens, ticks, d); line_scores(&att.data, &spans) }, &mut table);
    }
    println!("fused recall@1: {}", table.iter().map(|t| format!("{} {:.1}", t.0, t.1)).collect::<Vec<_>>().join(", "));
}
