//! C31: do the CTM's ticks earn their keep? Two non-ticking readers on
//! C28's data and split.
//!
//! Same episodes as C28 (C25's bincode cache of SmolLM2-360M block-22 rows,
//! C25o's arrangement: train on C25's episodes plus the extra set, test on
//! C25's last 16 ([orig], 128 questions) and the extra set's last 64 ([new],
//! 512)). A question's candidates are its own episode's lines (C28 has no
//! pool); a reader is right when its top line is hop 2.
//! Arms (C31_ARMS, default BM25,TF,TFAUX):
//!   BM25   no learning, over the line text ("On <day>, <place>. <line>").
//!          BM25: the question as query. BM25x2: the classic two-step, the
//!          top line's text appended to the question and BM25 again, the
//!          first pick excluded (C25's BM25x2). MAXSIM: untrained max-sim
//!          over the normalised rows (C21's, as C25 runs it).
//!   TF     a 2-layer pre-LN transformer encoder (4 heads × 32, FFN 512,
//!          GELU, no causal mask) over [question rows; raw line rows], the
//!          rows projected 960 → 128 and tagged by a learned question/line
//!          type embedding. No positions: the CTM reader's percept has none,
//!          and positions would let it learn "hop 2 follows hop 1" (~70% of
//!          questions), which is not about ticks. One forward, no loop. A
//!          pointer head (4 slots × 32, query from the mean of the question
//!          rows' outputs, keys from every row, softmax over rows) is scored
//!          exactly as C28 scores (`pointer::cand_scores` over the lines'
//!          spans, loss `pointer_seed`, target hop 2).
//!   TFAUX  TF plus a second pointer query trained on hop 1 at weight 0.5
//!          (CHAIN's tick-1 weight), hop 2 at 1.0; scored on the hop-2 head.
//! Training as C28: one episode per step (all its questions, one backward),
//! 7500 steps, AdamW lr 3e-4, no weight decay, C28's row normalisation.
//!
//! PRE-REGISTERED C31 (2026-10-30, reviewed by the lead, before the TF/TFAUX runs):
//! seeds 0–3 for TF and TFAUX (C31_SEED), BM25 seed-free; [new] 512.
//! The reference is C28c's four-seed means: iso CHAIN hard-own K4 67.3,
//! iso K1 arm 71.1; raw CHAIN hard-own K4 59.0, raw K1 arm 66.9.
//! - TICKS EARN THEIR KEEP if iso CHAIN hard-own K4 (67.3) ≥ TF + 5 AND ≥
//!   BM25x2 + 5. TF's side HOLDS only if TF's four-seed mean is ≤ 62.3 and
//!   ≥ 3 of 4 seeds are individually ≤ 62.3 (no same-seed pairing exists
//!   across the two binaries, so the rule is per seed against the fixed
//!   67.3, not on differences). Same bar reported with TFAUX in TF's place.
//! - Also reported: the same comparison against iso's K1 arm (71.1), and
//!   the ticks-only comparison, both readers on raw rows: raw CHAIN K4
//!   (59.0) and raw K1 (66.9) vs TF; iso bundles the trained write with the
//!   ticks, raw does not.
//! - Reported for every reader: [new] and [orig], hop-1-first and
//!   hop-2-first splits, the hop-2 reader's top on hop 1, TFAUX's hop-1 @1.
//! - BM25 is seed-free and was run while drafting (2026-10-30, local, real
//!   caches), so its half of the bar is known, not predicted: [new] BM25
//!   15.6 (hop-1-first 15.9, hop-2-first 15.0), BM25x2 16.0 (16.2 / 15.7),
//!   MAXSIM 14.5 (10.0 / 24.8); BM25 hop 1 @1 75.6. [orig]: BM25 21.1,
//!   BM25x2 14.8, MAXSIM 18.0, hop 1 71.9 (C25's pool-1 numbers exactly,
//!   which checks the loader and split). 67.3 ≥ 16.0 + 5: that half is YES.
//!   Appending the right hop-1 line rarely helps BM25: BM25x2 is right on
//!   15.0% with its first pick on hop 1 (of 75.6%).
//! - Predictions (TF not run beyond a smoke): TF ≈ 63 (the K1 arm on raw
//!   rows is itself a one-forward reader at 66.9; two layers of
//!   self-attention between question and lines can do the bridge lookup a
//!   K1 tick cannot), so 67.3 − 63 = 4.3: TICKS EARN THEIR KEEP NO,
//!   borderline. TFAUX ≈ TF + 2.
//! - Scope: whether looping beats depth at a matched step budget on one
//!   episode's store; not parameter-matched (both counts printed: TF
//!   551,680, TFAUX 568,064, C28's reader brain 914,739).
//! Smoke (150 steps, 2 threads, nice 19): 0.32 s/step, loss 2.77 → 2.36;
//! one arm and seed ≈ 40 min at 2 threads; peak RSS 7.5 GB (the two
//! caches in memory). TFAUX's logged loss includes its 0.5 × hop-1 term, so
//! it is not TF's loss column. Per-head attention goes through
//! `linear`/`matmul` (GEMM both ways); the `bmm` kernel was 5× slower.
//!
//! RESULT C31 (2026-10-30; result_c31_seed*; bkk07): TICKS EARN THEIR KEEP
//! NO. [new] 512, hop 2 @1, seeds 0 / 1 / 2 / 3 → mean; "n/4" = seeds at
//! or under 62.3.
//!   TF:    62.9 / 78.7 / 64.6 / 61.1 → 66.8, 1/4. 67.3 − TF = +0.5.
//!   TFAUX: 63.3 / 63.1 / 64.6 / 60.2 → 62.8, 1/4. 67.3 − TFAUX = +4.5.
//!   BM25x2 16.0: that half was YES before running.
//!   Against iso's K1 arm (71.1): TF −4.3, TFAUX −8.3, so one trained CTM
//!   tick on the trained write still leads both. Ticks only (raw rows):
//!   raw CHAIN K4 59.0 is 7.8 under TF; raw K1 66.9 equals TF.
//!   Hop-1-first / hop-2-first, [new]: TF 71.0 / 57.0, TFAUX 66.9 / 53.1.
//!   Hop-2 head's top on hop 1: TF 6.3, TFAUX 8.9; TFAUX's aux head hop 1
//!   @1 71.4. [orig] TF 71.1, TFAUX 71.5.
//! TF's seed 1 (78.7, the best reader of any C28–C31 run) is an outlier;
//! the other three average 62.9, near the predicted 63. The aux hop-1 head
//! did not help (−4.0 mean). A two-layer transformer over the same rows
//! does as well as the CTM loop and as one CTM tick on raw rows; what the
//! brain adds is the trained write (iso), not the ticks.

use std::time::Instant;

use modgrad_autograd::{Eager, Ops, Tape, Tensor};
use modgrad_compute::neuron::SimpleRng;
use modgrad_ctm::cmm::params::Init;
use modgrad_ctm::cmm::{CmmConfig, CmmMemory, CtmCoreConfig, ParamStore, P};
use modgrad_lm_memory::brain::{Brain, BrainConfig};
use modgrad_lm_memory_bench::locomo::Bm25;
use modgrad_lm_memory_bench::pointer::{argsort, cand_scores, pointer_loss, pointer_seed};
use modgrad_traits::optim::{adam_bias_correction, adamw_update};

struct Line { text: String, rows: Vec<f32>, n: usize }
struct Q { text: String, rows: Vec<f32>, n: usize, hop1: usize, hop2: usize }
struct Ep { lines: Vec<Line>, qs: Vec<Q> }
type Raw = Vec<(Vec<(String, Vec<f32>, usize)>, Vec<(String, Vec<f32>, usize, usize, usize)>)>;

/// C25's bincode cache of the episodes' block-22 rows, with the text.
fn load(cache: &str) -> Vec<Ep> {
    let raw: Raw = bincode::deserialize(&std::fs::read(cache).expect("read cache")).expect("decode cache");
    raw.into_iter().map(|(ls, qs)| Ep {
        lines: ls.into_iter().map(|(text, rows, n)| Line { text, rows, n }).collect(),
        qs: qs.into_iter().map(|(text, rows, n, hop1, hop2)| Q { text, rows, n, hop1, hop2 }).collect(),
    }).collect()
}

/// BM25 with the question, then BM25 with the question and the top line's
/// text, the first pick excluded: (first pick, second pick).
fn bm25_twice(texts: &[String], q: &str) -> (usize, usize) {
    let bm = Bm25::new(texts);
    let r1 = bm.rank(q)[0];
    let r2 = bm.rank(&format!("{q} {}", texts[r1])).into_iter().find(|&i| i != r1).unwrap_or(r1);
    (r1, r2)
}

struct Layer { ln1: (P, P), qkv: P, o: P, ln2: (P, P), f1: (P, P), f2: (P, P) }

/// The non-ticking reader: a pre-LN transformer encoder over the percept
/// and a pointer head (plus, with `aux`, a second pointer query for hop 1).
struct Tf { inp: P, typ: P, layers: Vec<Layer>, lnf: (P, P), pk: P, pq: P, aq: Option<P>, h: usize, heads: usize, m: usize, dp: usize }

impl Tf {
    #[allow(clippy::too_many_arguments)]
    fn build(s: &mut ParamStore, rng: &mut SimpleRng, d_in: usize, h: usize, heads: usize, ff: usize, n_layers: usize, m: usize, dp: usize, aux: bool, std: Option<f32>) -> Self {
        let w = |s: &mut ParamStore, rng: &mut SimpleRng, name: String, r: usize, c: usize| s.add(name, r, c, Init::Normal(std.unwrap_or(1.0 / (c as f32).sqrt())), rng);
        let ln = |s: &mut ParamStore, rng: &mut SimpleRng, name: &str| {
            let g = if std.is_some() { Init::Normal(1.0) } else { Init::Ones };
            (s.add(format!("{name}.g"), 1, h, g, rng), s.add(format!("{name}.b"), 1, h, Init::Zeros, rng))
        };
        let inp = w(s, rng, "tf.inp".into(), h, d_in);
        let typ = w(s, rng, "tf.typ".into(), 2, h);
        let mut layers = Vec::new();
        for l in 0..n_layers {
            let ln1 = ln(s, rng, &format!("tf.{l}.ln1"));
            let qkv = w(s, rng, format!("tf.{l}.qkv"), 3 * h, h);
            let o = w(s, rng, format!("tf.{l}.o"), h, h);
            let ln2 = ln(s, rng, &format!("tf.{l}.ln2"));
            let f1 = (w(s, rng, format!("tf.{l}.f1"), ff, h), s.add(format!("tf.{l}.f1b"), 1, ff, Init::Zeros, rng));
            let f2 = (w(s, rng, format!("tf.{l}.f2"), h, ff), s.add(format!("tf.{l}.f2b"), 1, h, Init::Zeros, rng));
            layers.push(Layer { ln1, qkv, o, ln2, f1, f2 });
        }
        let lnf = ln(s, rng, "tf.lnf");
        let pk = w(s, rng, "tf.ptr.k".into(), m * dp, h);
        let pq = w(s, rng, "tf.ptr.q".into(), m * dp, h);
        let aq = aux.then(|| w(s, rng, "tf.ptr.aux_q".into(), m * dp, h));
        Tf { inp, typ, layers, lnf, pk, pq, aq, h, heads, m, dp }
    }

    /// One forward over [question rows; line rows] (`x`, `c × d_in`, the
    /// first `nq` rows the question's). Returns the hop-2 pointer attention
    /// `[m × c]` and, with `aux`, the hop-1 one.
    fn forward<O: Ops>(&self, o: &mut O, p: &[O::Val], x: &O::Val, nq: usize) -> (O::Val, Option<O::Val>) {
        let (c, _) = o.shape(x);
        let (h, nh) = (self.h, self.heads);
        let dh = h / nh;
        let onehot: Vec<f32> = (0..c).flat_map(|i| if i < nq { [1.0, 0.0] } else { [0.0, 1.0] }).collect();
        let t = o.constant(Tensor::from_slice(&onehot, c, 2));
        let t = o.matmul(&t, &p[self.typ.0]);
        let x = o.linear(x, &p[self.inp.0], None);
        let mut x = o.add(&x, &t);
        for l in &self.layers {
            let y = o.layer_norm(&x, &p[l.ln1.0 .0], &p[l.ln1.1 .0], 1e-5);
            let qkv = o.linear(&y, &p[l.qkv.0], None);
            // Per head through `linear`/`matmul` (GEMM, forward and backward).
            let mut y: Option<O::Val> = None;
            for i in 0..nh {
                let (q, k, v) = (o.slice_cols(&qkv, i * dh, dh), o.slice_cols(&qkv, h + i * dh, dh), o.slice_cols(&qkv, 2 * h + i * dh, dh));
                let s = o.linear(&q, &k, None);
                let s = o.scalar_mul(&s, 1.0 / (dh as f32).sqrt());
                let a = o.softmax_rows(&s);
                let yi = o.matmul(&a, &v);
                y = Some(match y { None => yi, Some(acc) => o.hcat(&acc, &yi) });
            }
            let y = y.unwrap();
            let y = o.linear(&y, &p[l.o.0], None);
            x = o.add(&x, &y);
            let y = o.layer_norm(&x, &p[l.ln2.0 .0], &p[l.ln2.1 .0], 1e-5);
            let y = o.linear(&y, &p[l.f1.0 .0], Some(&p[l.f1.1 .0]));
            let y = o.gelu(&y);
            let y = o.linear(&y, &p[l.f2.0 .0], Some(&p[l.f2.1 .0]));
            x = o.add(&x, &y);
        }
        let x = o.layer_norm(&x, &p[self.lnf.0 .0], &p[self.lnf.1 .0], 1e-5);
        let (m, dp) = (self.m, self.dp);
        let k = o.linear(&x, &p[self.pk.0], None);
        let mean = o.constant(Tensor::from_slice(&vec![1.0 / nq as f32; nq], 1, nq));
        let xq = o.slice_rows(&x, 0, nq);
        let pooled = o.matmul(&mean, &xq);
        let mut head = |w: P| {
            let q = o.linear(&pooled, &p[w.0], None);
            let rows: Vec<O::Val> = (0..m).map(|j| {
                let (qj, kj) = (o.slice_cols(&q, j * dp, dp), o.slice_cols(&k, j * dp, dp));
                o.linear(&qj, &kj, None)
            }).collect();
            let s = o.vcat(&rows);
            let s = o.scalar_mul(&s, 1.0 / (dp as f32).sqrt());
            o.softmax_rows(&s)
        };
        let a2 = head(self.pq);
        let a1 = self.aq.map(&mut head);
        (a2, a1)
    }
}

/// The percept [question rows; line rows] and the lines' row spans.
fn percept(q: &Q, ep: &Ep, d: usize) -> (Tensor, Vec<(usize, usize)>) {
    let mut rows = q.rows.clone();
    let mut spans = Vec::with_capacity(ep.lines.len());
    let mut c = q.n;
    for l in &ep.lines {
        assert_eq!(l.rows.len(), l.n * d);
        spans.push((c, c + l.n));
        c += l.n;
        rows.extend_from_slice(&l.rows);
    }
    (Tensor::from_slice(&rows, c, d), spans)
}

/// One question's loss terms: (attention, target, weight) per head.
fn heads<V>(a2: V, a1: Option<V>, q: &Q) -> Vec<(V, usize, f32)> {
    let mut v = vec![(a2, q.hop2, 1.0)];
    if let Some(a1) = a1 { v.push((a1, q.hop1, 0.5)); }
    v
}

fn brain_cfg(d: usize) -> BrainConfig {
    BrainConfig {
        d_lm: d, heads: 4, d_head: 32, n_action: 64, slots: 4, pairs_per_slot: 16, slot_rank: 16,
        persist: false, gate_bias: 0.0, pointer: true, ptr_dim: 32, ptr_temp: 1.0, ptr_keep: false,
        core: CtmCoreConfig { d_in: 64, d: 256, m_s: 4, nlm_hidden: 8, n_sync: 8, out_dims: 1, syn_depth: 1 },
    }
}

fn main() {
    let env = |k: &str, v: i64| std::env::var(k).ok().and_then(|s| s.parse().ok()).unwrap_or(v);
    let (steps, seed) = (env("C31_STEPS", 7500) as usize, env("C31_SEED", 0) as u64);
    let lr = 3e-4f32;
    let t0 = Instant::now();
    // C28's (C25o's) arrangement, verbatim.
    let mut all = load(&std::env::var("C31_CACHE").expect("C31_CACHE"));
    let mut extra = load(&std::env::var("C31_EXTRA_CACHE").expect("C31_EXTRA_CACHE"));
    let nd2 = 64usize;
    let held = extra.split_off(extra.len() - nd2);
    let test16 = all.split_off(all.len() - 16);
    all.extend(extra);
    all.extend(test16);
    all.extend(held);
    let d = all[0].lines[0].rows.len() / all[0].lines[0].n;
    let n_dev = 16 + nd2;
    let n_train = all.len() - n_dev;
    let mut mu = vec![0.0f32; d];
    let mut nt = 0usize;
    for e in &all[..n_train] { for l in &e.lines { for r in 0..l.n { for i in 0..d { mu[i] += l.rows[r * d + i]; } } nt += l.n; } }
    for v in &mut mu { *v /= nt as f32; }
    let rms = (all[..n_train].iter().flat_map(|e| e.lines.iter()).map(|l| l.rows.iter().enumerate().map(|(j, x)| (x - mu[j % d]).powi(2)).sum::<f32>()).sum::<f32>() / (nt * d) as f32).sqrt();
    for e in &mut all {
        for l in &mut e.lines { for (j, x) in l.rows.iter_mut().enumerate() { *x = (*x - mu[j % d]) / rms; } }
        for q in &mut e.qs { for (j, x) in q.rows.iter_mut().enumerate() { *x = (*x - mu[j % d]) / rms; } }
    }
    let n_lines: usize = all.iter().map(|e| e.lines.len()).sum();
    let n_rows: usize = all.iter().flat_map(|e| e.lines.iter()).map(|l| l.n).sum();
    let max_c = all.iter().map(|e| e.lines.iter().map(|l| l.n).sum::<usize>() + e.qs.iter().map(|q| q.n).max().unwrap_or(0)).max().unwrap();
    println!("C31 reader baselines; {} episodes ({n_train} train, {n_dev} test); {:.1} lines/episode, {:.1} rows/line, max percept {max_c} rows; seed {seed}; read in {:.0}s",
        all.len(), n_lines as f32 / all.len() as f32, n_rows as f32 / n_lines as f32, t0.elapsed().as_secs_f32());
    let groups = [("orig", n_train, n_train + 16), ("new", n_train + 16, all.len())];
    let lim = env("C31_TEST_LIMIT", i64::MAX) as usize;
    let pc = |x: usize, n: usize| 100.0 * x as f32 / n.max(1) as f32;
    // hits: [all, hop-1-first, hop-2-first] for a reader's top line == hop 2.
    let report = |name: &str, group: &str, h: [usize; 3], n: [usize; 3]| println!(
        "{name:7} [{group}] hop2 @1 {:5.1} | hop1 first ({}) {:5.1} | hop2 first ({}) {:5.1}", pc(h[0], n[0]), n[1], pc(h[1], n[1]), n[2], pc(h[2], n[2]));
    let tally = |h: &mut [usize; 3], q: &Q, hit: bool| if hit { h[0] += 1; h[if q.hop1 < q.hop2 { 1 } else { 2 }] += 1; };

    let arms_s = std::env::var("C31_ARMS").unwrap_or_else(|_| "BM25,TF,TFAUX".into());
    for arm in arms_s.split(',').map(|x| x.trim()) {
        if arm == "BM25" {
            let maxsim = |q: &Q, l: &Line| -> f32 {
                let nr = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
                (0..q.n).map(|a| { let qa = &q.rows[a * d..(a + 1) * d]; (0..l.n).map(|b| { let lb = &l.rows[b * d..(b + 1) * d]; qa.iter().zip(lb).map(|(x, y)| x * y).sum::<f32>() / (nr(qa) * nr(lb)) }).fold(f32::MIN, f32::max) }).sum::<f32>()
            };
            for (group, lo, hi) in groups {
                let hi = hi.min(lo.saturating_add(lim));
                let (mut n, mut b1, mut b2, mut ms) = ([0usize; 3], [0usize; 3], [0usize; 3], [0usize; 3]);
                let (mut bh1, mut bfirst2) = (0usize, 0usize);
                for ep in &all[lo..hi] {
                    let texts: Vec<String> = ep.lines.iter().map(|l| l.text.clone()).collect();
                    for q in &ep.qs {
                        let (r1, r2) = bm25_twice(&texts, &q.text);
                        let m = argsort(&ep.lines.iter().map(|l| maxsim(q, l)).collect::<Vec<_>>())[0];
                        tally(&mut n, q, true);
                        tally(&mut b1, q, r1 == q.hop2);
                        tally(&mut b2, q, r2 == q.hop2);
                        tally(&mut ms, q, m == q.hop2);
                        bh1 += (r1 == q.hop1) as usize;
                        bfirst2 += (r2 == q.hop2 && r1 == q.hop1) as usize;
                    }
                }
                report("BM25", group, b1, n);
                report("BM25x2", group, b2, n);
                report("MAXSIM", group, ms, n);
                println!("BM25    [{group}] hop1 @1 {:5.1}; BM25x2 right with first pick hop 1 {:5.1}", pc(bh1, n[0]), pc(bfirst2, n[0]));
            }
            continue;
        }
        let aux = match arm { "TF" => false, "TFAUX" => true, a => panic!("C31_ARMS: BM25, TF, TFAUX; got {a}") };
        let mut rng = SimpleRng::new(0xC31 + seed);
        let mut store = ParamStore::new();
        let tf = Tf::build(&mut store, &mut rng, d, 128, 4, 512, 2, 4, 32, aux, None);
        let mut sb = ParamStore::new();
        let _ = Brain::<CmmMemory>::build(brain_cfg(d), &CmmConfig { m_l: 8, blocks: 1, heads: 4, ..Default::default() }, &mut sb, &mut SimpleRng::new(0))
            .with_feed_proj(&mut sb, &mut SimpleRng::new(0));
        println!("{arm:5} params {} (C28's reader brain {})", store.data.len(), sb.data.len());
        let n_p = store.data.len();
        let (mut a1, mut a2) = (vec![0.0f32; n_p], vec![0.0f32; n_p]);
        let mut rng = SimpleRng::new(0xC31_00 + seed);
        let (t1, mut lsum, mut lcount) = (Instant::now(), 0.0f32, 0usize);
        for step in 0..steps {
            let ep = &all[rng.below(n_train)];
            if ep.qs.is_empty() { continue; }
            let mut tape = Tape::new();
            let leaves = store.lift_tape(&mut tape);
            let mut root: Option<modgrad_autograd::Var> = None;
            let mut seed_g: Vec<f32> = Vec::new();
            for q in &ep.qs {
                let (x, spans) = percept(q, ep, d);
                let c = x.rows;
                let x = tape.constant(x);
                let (h2, h1) = tf.forward(&mut tape, &leaves, &x, q.n);
                for (att, target, wt) in heads(h2, h1, q) {
                    let a = tape.vals[att.0].data.clone();
                    let s = cand_scores(&a, &spans, c);
                    lsum += wt * pointer_loss(&s, target);
                    let base = seed_g.len();
                    seed_g.resize(base + a.len(), 0.0);
                    pointer_seed(&mut seed_g[base..], &s, &spans, c, target, wt);
                    let r = tape.reshape(att, 1, a.len());
                    root = Some(match root { None => r, Some(acc) => tape.hcat(acc, r) });
                }
                lcount += 1;
            }
            let grads = tape.backward_seeded(root.unwrap(), &seed_g);
            let (bc1, bc2) = adam_bias_correction(0.9, 0.999, (step + 1) as u32);
            let g = store.collect_grads(&grads, &leaves);
            adamw_update(&mut store.data, &g, &mut a1, &mut a2, lr, 0.9, 0.999, 1e-8, 0.0, bc1, bc2, 1.0);
            if (step + 1) % 250 == 0 || (steps < 250 && (step + 1) % 25 == 0) {
                eprintln!("{arm} step {}: loss {:.3} | {:.3}s/step", step + 1, lsum / lcount as f32, t1.elapsed().as_secs_f32() / (step + 1) as f32);
                println!("{arm} step {}: loss {:.3}", step + 1, lsum / lcount as f32);
                lsum = 0.0;
                lcount = 0;
            }
        }

        let mut ea = Eager;
        let p = store.lift(&mut ea);
        let mut perq = Vec::new();
        for (group, lo, hi) in groups {
            let hi = hi.min(lo.saturating_add(lim));
            let (mut n, mut h, mut on1, mut aux1) = ([0usize; 3], [0usize; 3], 0usize, 0usize);
            for e in lo..hi {
                let ep = &all[e];
                for (qi, q) in ep.qs.iter().enumerate() {
                    let (x, spans) = percept(q, ep, d);
                    let c = x.rows;
                    let (h2, h1) = tf.forward(&mut ea, &p, &x, q.n);
                    let t2 = argsort(&cand_scores(&h2.data, &spans, c))[0];
                    let t1 = h1.map(|a| argsort(&cand_scores(&a.data, &spans, c))[0]);
                    tally(&mut n, q, true);
                    tally(&mut h, q, t2 == q.hop2);
                    on1 += (t2 == q.hop1) as usize;
                    aux1 += (t1 == Some(q.hop1)) as usize;
                    perq.push(serde_json::json!({"group": group, "e": e, "q": qi, "hop1": q.hop1, "hop2": q.hop2, "top": t2, "aux_top": t1}));
                }
            }
            report(arm, group, h, n);
            println!("{arm:7} [{group}] hop-2 head's top is hop 1 {:5.1}{}", pc(on1, n[0]),
                if aux { format!("; aux head hop1 @1 {:5.1}", pc(aux1, n[0])) } else { String::new() });
        }
        if let Ok(dir) = std::env::var("C31_DUMP") {
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(format!("{dir}/{arm}_seed{seed}.jsonl"), perq.iter().map(|v| format!("{v}\n")).collect::<String>()).unwrap();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The second retrieval excludes the first pick even when it would win
    /// again, and the appended text pulls in the bridge line.
    #[test]
    fn bm25_twice_excludes_first_pick() {
        let texts: Vec<String> = ["Anna gave the violin to Marek", "Marek moved to Lisbon", "The weather was cold", "Anna likes the violin and the violin likes Anna"]
            .iter().map(|s| s.to_string()).collect();
        let q = "Where did the person Anna gave the violin to move";
        let bm = Bm25::new(&texts);
        let r1 = bm.rank(q)[0];
        // Without exclusion the first pick also tops the expanded query.
        assert_eq!(bm.rank(&format!("{q} {}", texts[r1]))[0], r1);
        let (a, b) = bm25_twice(&texts, q);
        assert_eq!(a, r1);
        assert_ne!(b, a);
        assert!(a == 0 || a == 3);
        assert_eq!(bm25_twice(&texts[..3], q), (0, 1));
    }

    /// The tape gradient of the pointer loss (hop 2 at 1.0, hop 1 at 0.5)
    /// matches central differences on every parameter of a tiny reader. Not
    /// seq.rs: this reader is written on the autograd Ops, so seq.rs's
    /// gradcheck does not cover it.
    #[test]
    fn pointer_loss_gradient_matches_finite_differences() {
        let (d, nq) = (6usize, 2usize);
        let mut rng = SimpleRng::new(7);
        let mut store = ParamStore::new();
        let tf = Tf::build(&mut store, &mut rng, d, 8, 2, 12, 2, 2, 4, true, Some(0.3));
        let mk = |n: usize, rng: &mut SimpleRng| (0..n * d).map(|_| rng.next_normal()).collect::<Vec<f32>>();
        let ep = Ep { lines: [2usize, 3, 2].iter().map(|&n| Line { text: String::new(), rows: mk(n, &mut rng), n }).collect(), qs: vec![] };
        let q = Q { text: String::new(), rows: mk(nq, &mut rng), n: nq, hop1: 0, hop2: 2 };
        let (x, spans) = percept(&q, &ep, d);
        let c = x.rows;
        let loss = |s: &ParamStore| -> f32 {
            let mut ea = Eager;
            let p = s.lift(&mut ea);
            let (h2, h1) = tf.forward(&mut ea, &p, &x, nq);
            heads(h2, h1, &q).into_iter().map(|(a, t, w)| w * pointer_loss(&cand_scores(&a.data, &spans, c), t)).sum()
        };
        let mut tape = Tape::new();
        let leaves = store.lift_tape(&mut tape);
        let xv = tape.constant(x.clone());
        let (h2, h1) = tf.forward(&mut tape, &leaves, &xv, nq);
        let (mut root, mut seed) = (None, Vec::new());
        for (att, t, w) in heads(h2, h1, &q) {
            let a = tape.vals[att.0].data.clone();
            let base = seed.len();
            seed.resize(base + a.len(), 0.0);
            pointer_seed(&mut seed[base..], &cand_scores(&a, &spans, c), &spans, c, t, w);
            let r = tape.reshape(att, 1, a.len());
            root = Some(match root { None => r, Some(acc) => tape.hcat(acc, r) });
        }
        let g = store.collect_grads(&tape.backward_seeded(root.unwrap(), &seed), &leaves);
        let eps = 1e-2f32;
        let mut worst = 0.0f32;
        for i in 0..store.data.len() {
            let (mut sp, mut sm) = (store.clone(), store.clone());
            sp.data[i] += eps;
            sm.data[i] -= eps;
            let fd = (loss(&sp) - loss(&sm)) / (2.0 * eps);
            let err = (fd - g[i]).abs() / (1e-2 + fd.abs().max(g[i].abs()));
            worst = worst.max(err);
            assert!(err < 5e-2, "param {i}: tape {} fd {fd}", g[i]);
        }
        assert!(g.iter().any(|x| x.abs() > 1e-3), "gradient is all zero");
        eprintln!("{} params, worst relative error {worst:.4}", store.data.len());
    }
}
