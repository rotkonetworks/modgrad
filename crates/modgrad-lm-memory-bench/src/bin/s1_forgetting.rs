//! S1 (ctm-lm.md §15): does a plastic pathway survive sequential writes?
//! The learned stage stores memory as a change of weights. Every earlier
//! route failed by overwrite (CTM slots, M1 toys, nanoctm's compacts all
//! landing in 2–3 directions of one matrix). Before any architecture: write
//! facts one after another and measure what the early ones become.
//!   cargo run --release -p modgrad-lm-memory-bench --bin s1_forgetting   (S1_ORDERS, S1_FACTS)
//!
//! PRE-REGISTERED (written 2026-10-19, before the first run):
//! - SmolLM2-360M, f32 weights, frozen except the pathway under test.
//!   Plastic site: the MLP down projections of blocks 12–19 (8 matrices,
//!   960 × 2560 each).
//! - Facts: 64 per order, each a new synthetic person with one of 5
//!   relations (cat name, job, city, car, instrument; E8's values, 10 per
//!   relation, distinct first tokens). A write = SGD on the cross-entropy
//!   of the value tokens after the prompt ("Kalin's cat is called" →
//!   " Mochi"), steps until that loss < 0.05 or 40 steps.
//! - Arms:
//!   MAIN: SGD on the 8 matrices themselves (nanoctm's failure: writes in
//!   the main weights).
//!   LORA: a persistent rank-8 pathway per matrix, W = W₀ + B·A, A random
//!   N(0, 1/2560), B zero (nanoctm's zero-norm A/B fixed), SGD on A and B.
//!   NULL: a persistent full-rank plastic ΔW per matrix, W = W₀ + ΔW, each
//!   step's gradient projected off the input directions of earlier facts'
//!   writes (Q: per fact, the top 4 right singular vectors of its summed
//!   gradient, made orthogonal to Q, appended).
//! - Learning rate per arm, from a pilot on 4 other facts (other seed): the
//!   smallest of {1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1} that writes all 4
//!   within 40 steps.
//! - Measured after n = 1, 2, 4, 8, 16, 32, 64 facts, 4 orders: EARLY =
//!   recall of facts 1–min(8, n); ALL = recall of facts 1–n; recall = the
//!   gold value's first token beats the relation's 9 other values' at the
//!   prompt (10-way, chance 10); DRIFT = mean NLL per token of 8 calibration
//!   sentences minus the unwritten model's. PARAPHRASE at n = 64 (reported):
//!   the same 10-way at "Q: {question}\nA:".
//! - An arm PASSES if at n = 64 EARLY ≥ 75, ALL ≥ 75 and DRIFT ≤ +0.05.
//! - Predictions: unwritten ≈ 15. MAIN: EARLY 30, ALL 50, DRIFT +0.15 →
//!   fail. LORA: EARLY 35, ALL 45, DRIFT +0.05 → fail (one shared low-rank
//!   subspace, the nanoctm failure in a cleaner form). NULL: EARLY 85, ALL
//!   85, DRIFT +0.04 → pass, narrowly on drift. PARAPHRASE well below the
//!   prompt it was written with (≈ 30): a written fact is a completion, not
//!   yet a memory that answers questions.
//!
//! RESULT (2026-10-19, 4 orders × 64 facts): NULL PASSES; MAIN and LORA
//! FAIL. At n = 64 (EARLY / ALL / DRIFT): MAIN 31.2 / 27.7 / −0.063 (lr
//! 0.1, 5.9 steps per write; early facts gone by n = 16: 31.2); LORA 18.8 /
//! 17.2 / +1.407 (lr 0.3; one shared rank-8 pathway is overwritten fastest
//! and wrecks general text, +1.6 nats at n = 32); NULL 100 / 98.4 / −0.046
//! (lr 0.1, 21.2 steps per write: protecting earlier directions makes each
//! write slower but nothing is lost). Unwritten recall 11.3 (chance 10).
//! PARAPHRASE at n = 64: 14.5 / 17.6 / 15.6 — a written fact completes the
//! sentence it was written as and does not answer a question about it, in
//! every arm. Predictions: MAIN 30 / 50 / +0.15 (early right, all and drift
//! wrong sign), LORA 35 / 45 / +0.05 (far worse), NULL 85 / 85 / +0.04
//! (better: no forgetting at all), PARAPHRASE ≈ 30 (worse: ≈ chance).

use std::time::Instant;

use modgrad_compute::neuron::SimpleRng;
use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::{FrozenLm, LmInputs};
use modgrad_lm_memory_bench::bench::{synthetic_name, CALIBRATION};
use modgrad_transformer::seq::{cross_entropy_rows, gemm_nn, gemm_nt, Segment};
use modgrad_transformer::tensor::WeightView;

const BLOCKS: std::ops::Range<usize> = 12..20;
const RANK: usize = 8;
const MAX_STEPS: usize = 40;
const CHECK: [usize; 7] = [1, 2, 4, 8, 16, 32, 64];
const LRS: [f32; 7] = [1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0];

struct Rel { prompt: &'static str, question: &'static str, values: [&'static str; 10] }
const RELS: [Rel; 5] = [
    Rel { prompt: "{P}'s cat is called", question: "What is {P}'s cat called?", values: ["Pepper", "Mochi", "Biscuit", "Luna", "Ziggy", "Tofu", "Pumpkin", "Nugget", "Clover", "Basil"] },
    Rel { prompt: "{P} works as a", question: "What does {P} do for a living?", values: ["dentist", "pilot", "carpenter", "librarian", "chemist", "plumber", "journalist", "baker", "surveyor", "nurse"] },
    Rel { prompt: "{P} lives in", question: "Which city does {P} live in?", values: ["Lisbon", "Osaka", "Nairobi", "Tallinn", "Bishkek", "Quito", "Bergen", "Hanoi", "Porto", "Adelaide"] },
    Rel { prompt: "{P} drives a", question: "What make of car does {P} drive?", values: ["Volvo", "Subaru", "Fiat", "Skoda", "Mazda", "Peugeot", "Kia", "Saab", "Lancia", "Dacia"] },
    Rel { prompt: "{P} plays the", question: "Which instrument does {P} play?", values: ["violin", "cello", "flute", "trumpet", "harp", "drums", "oboe", "banjo", "saxophone", "clarinet"] },
];

#[derive(Clone)]
struct Fact { name: String, rel: usize, val: usize }

#[derive(Clone, Copy, PartialEq, Debug)]
enum Arm { Main, Lora, Null }

/// The plastic pathway's state for every site matrix.
struct Pathway { arm: Arm, lr: f32, a: Vec<Vec<f32>>, b: Vec<Vec<f32>>, delta: Vec<Vec<f32>>, q: Vec<Vec<f32>>, nq: Vec<usize> }

struct S1 { lm: FrozenLm, w0: Vec<Vec<f32>>, d: usize, dff: usize, idx: Vec<usize> }

impl S1 {
    fn new_pathway(&self, arm: Arm, lr: f32, seed: u64) -> Pathway {
        let n = self.w0.len();
        let mut rng = SimpleRng::new(seed);
        let sd = (1.0 / self.dff as f32).sqrt();
        let a = if arm == Arm::Lora { (0..n).map(|_| (0..RANK * self.dff).map(|_| rng.next_normal() * sd).collect()).collect() } else { vec![] };
        let b = if arm == Arm::Lora { vec![vec![0.0; self.d * RANK]; n] } else { vec![] };
        let delta = if arm != Arm::Lora { vec![vec![0.0; self.d * self.dff]; n] } else { vec![] };
        Pathway { arm, lr, a, b, delta, q: vec![Vec::new(); n], nq: vec![0; n] }
    }

    /// Put W₀ + the pathway into the model.
    fn apply(&mut self, p: &Pathway) {
        let (d, dff) = (self.d, self.dff);
        let idx = self.idx.clone();
        let mut params = self.lm.model.params_mut();
        for (m, &pi) in idx.iter().enumerate() {
            let w = &mut params[pi];
            w.copy_from_slice(&self.w0[m]);
            match p.arm {
                Arm::Main | Arm::Null => for (x, dx) in w.iter_mut().zip(&p.delta[m]) { *x += dx; },
                // W += B[d×r] · A[r×dff]: gemm_nn(dy = B, w = A).
                Arm::Lora => gemm_nn(&p.b[m], WeightView::F32(&p.a[m]), w, d, RANK, dff, true),
            }
        }
    }

    fn tokens(&self, f: &Fact) -> (Vec<u32>, usize) {
        let p = self.lm.encode(&RELS[f.rel].prompt.replace("{P}", &f.name));
        let v = self.lm.encode(&format!(" {}", RELS[f.rel].values[f.val]));
        let n = p.len();
        (p.into_iter().chain(v).collect(), n)
    }

    /// One write: SGD on the pathway until the value loss < 0.05. Returns
    /// (steps, summed site gradients for the null-space basis).
    fn write(&mut self, p: &mut Pathway, f: &Fact) -> (usize, Vec<Vec<f32>>) {
        let (d, dff) = (self.d, self.dff);
        let (toks, np) = self.tokens(f);
        let rows: Vec<usize> = (np - 1..toks.len() - 1).collect();
        let targets: Vec<u32> = toks[np..].to_vec();
        let segs = [Segment { start: 0, len: toks.len() }];
        let mut sum = vec![vec![0.0f32; d * dff]; self.w0.len()];
        for step in 0..MAX_STEPS {
            self.apply(p);
            let (loss, g) = self.lm.model.lm_grads(&toks, &segs, &rows, &targets);
            if loss < 0.05 { return (step, sum); }
            for (m, bi) in BLOCKS.enumerate() {
                let mut gw = g.blocks[bi].down.clone();
                for (s, x) in sum[m].iter_mut().zip(&gw) { *s += x; }
                match p.arm {
                    Arm::Main => for (x, dx) in p.delta[m].iter_mut().zip(&gw) { *x -= p.lr * dx; },
                    Arm::Null => {
                        if p.nq[m] > 0 {
                            // gw −= (gw Qᵀ) Q, Q rows = basis vectors in the input space.
                            let k = p.nq[m];
                            let mut c = vec![0.0f32; d * k];
                            gemm_nt(&gw, WeightView::F32(&p.q[m]), &mut c, d, dff, k);
                            for x in c.iter_mut() { *x = -*x; }
                            gemm_nn(&c, WeightView::F32(&p.q[m]), &mut gw, d, k, dff, true);
                        }
                        for (x, dx) in p.delta[m].iter_mut().zip(&gw) { *x -= p.lr * dx; }
                    }
                    Arm::Lora => {
                        // gA = Bᵀ gw [r×dff]; gB = gw Aᵀ [d×r].
                        let mut ga = vec![0.0f32; RANK * dff];
                        for i in 0..d { for r in 0..RANK { let bir = p.b[m][i * RANK + r]; if bir == 0.0 { continue; }
                            for (o, x) in ga[r * dff..(r + 1) * dff].iter_mut().zip(&gw[i * dff..(i + 1) * dff]) { *o += bir * x; } } }
                        let mut gb = vec![0.0f32; d * RANK];
                        gemm_nt(&gw, WeightView::F32(&p.a[m]), &mut gb, d, dff, RANK);
                        for (x, dx) in p.a[m].iter_mut().zip(&ga) { *x -= p.lr * dx; }
                        for (x, dx) in p.b[m].iter_mut().zip(&gb) { *x -= p.lr * dx; }
                    }
                }
            }
        }
        (MAX_STEPS, sum)
    }

    /// After a NULL write: the top 4 right singular vectors of the fact's
    /// summed gradient, orthogonalised against Q, appended to Q.
    fn extend_basis(&self, p: &mut Pathway, sum: &[Vec<f32>], seed: u64) {
        let (d, dff) = (self.d, self.dff);
        let mut rng = SimpleRng::new(seed);
        for (m, g) in sum.iter().enumerate() {
            let mut vs: Vec<Vec<f32>> = (0..4).map(|_| (0..dff).map(|_| rng.next_normal()).collect()).collect();
            for _ in 0..20 {
                for v in vs.iter_mut() {
                    let mut gv = vec![0.0f32; d];
                    gemm_nt(v.as_slice(), WeightView::F32(g), &mut gv, 1, dff, d);
                    gemm_nn(&gv, WeightView::F32(g), v.as_mut_slice(), 1, d, dff, false);
                }
                orthonormalise(&mut vs, &[]);
            }
            let q = std::mem::take(&mut p.q[m]);
            let prev: Vec<&[f32]> = q.chunks(dff).collect();
            orthonormalise(&mut vs, &prev);
            let mut q = q;
            for v in vs.iter().filter(|v| v.iter().any(|x| x.is_finite() && *x != 0.0)) { q.extend_from_slice(v); p.nq[m] += 1; }
            p.q[m] = q;
        }
    }

    fn recall(&self, f: &Fact, paraphrase: bool) -> bool {
        let r = &RELS[f.rel];
        let text = if paraphrase { format!("Q: {}\nA:", r.question.replace("{P}", &f.name)) } else { r.prompt.replace("{P}", &f.name) };
        let l = self.lm.logits_tapped(&self.lm.encode(&text), &LmInputs::default(), &mut |_, _| {});
        let first = |v: &str| self.lm.encode(&format!(" {v}"))[0] as usize;
        let g = l[first(r.values[f.val])];
        (0..10).filter(|&k| k != f.val).all(|k| l[first(r.values[k])] < g)
    }

    fn calib_nll(&self) -> f32 {
        let vocab = self.lm.model.config.vocab_size.get();
        let (mut tot, mut n) = (0.0f32, 0usize);
        for s in &CALIBRATION[..8] {
            let t = self.lm.encode(s);
            let mut h = self.lm.model.embed_seq(&t);
            self.lm.model.forward_blocks_seq(&mut h, &[Segment { start: 0, len: t.len() }], 0..self.lm.model.blocks.len());
            let rows: Vec<usize> = (0..t.len() - 1).collect();
            let (logits, _) = self.lm.model.logits_rows(&h, &rows);
            let (loss, _) = cross_entropy_rows(&logits, &t[1..], vocab);
            tot += loss * rows.len() as f32;
            n += rows.len();
        }
        tot / n as f32
    }
}

fn orthonormalise(vs: &mut [Vec<f32>], against: &[&[f32]]) {
    for i in 0..vs.len() {
        for _ in 0..2 {
            for a in against { let c: f32 = vs[i].iter().zip(*a).map(|(x, y)| x * y).sum(); for (x, y) in vs[i].iter_mut().zip(*a) { *x -= c * y; } }
            for j in 0..i { let c: f32 = vs[i].iter().zip(&vs[j]).map(|(x, y)| x * y).sum(); let vj = vs[j].clone(); for (x, y) in vs[i].iter_mut().zip(&vj) { *x -= c * y; } }
        }
        let n = vs[i].iter().map(|x| x * x).sum::<f32>().sqrt();
        if n > 1e-6 { for x in vs[i].iter_mut() { *x /= n; } } else { for x in vs[i].iter_mut() { *x = 0.0; } }
    }
}

fn facts(n: usize, seed: u64) -> Vec<Fact> {
    let mut rng = SimpleRng::new(seed);
    let mut names: Vec<String> = Vec::new();
    while names.len() < n { let s = synthetic_name(&mut rng); if !names.contains(&s) { names.push(s); } }
    names.into_iter().map(|name| Fact { name, rel: rng.below(5), val: rng.below(10) }).collect()
}

fn main() {
    let env = |k: &str, d: usize| std::env::var(k).ok().and_then(|s| s.parse().ok()).unwrap_or(d);
    let (orders, nfacts) = (env("S1_ORDERS", 4), env("S1_FACTS", 64));
    let name = "HuggingFaceTB/SmolLM2-360M";
    let snap = hf_cache_snapshot(name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let mut lm = FrozenLm { model: load_hf_llama_family(&snap, 512, None).unwrap(), tok, name: name.into() };
    let d = lm.model.config.model_dim.get();
    let tied = lm.model.config.tie_embeddings;
    let base = 1 + (!tied) as usize + 1;
    let idx: Vec<usize> = BLOCKS.map(|b| base + b * 9 + 6).collect();
    let w0: Vec<Vec<f32>> = { let p = lm.model.params_mut(); idx.iter().map(|&i| p[i].to_vec()).collect() };
    let dff = w0[0].len() / d;
    for r in &RELS { let f: Vec<u32> = r.values.iter().map(|v| lm.encode(&format!(" {v}"))[0]).collect(); for (i, a) in f.iter().enumerate() { assert!(!f[..i].contains(a), "shared first token in {:?}", r.values); } }
    let mut s = S1 { lm, w0, d, dff, idx };
    let nll0 = s.calib_nll();
    println!("S1 sequential forgetting, {name} f32; site: MLP down, blocks {BLOCKS:?} ({d} × {dff}); {orders} orders × {nfacts} facts; calibration NLL {nll0:.3}");
    let t0 = Instant::now();

    for arm in [Arm::Main, Arm::Lora, Arm::Null] {
        // Pilot: smallest learning rate that writes 4 other facts.
        let pilot = facts(4, 0x9170);
        let mut lr = None;
        for &c in &LRS {
            let mut p = s.new_pathway(arm, c, 1);
            let mut ok = true;
            for (i, f) in pilot.iter().enumerate() {
                let (steps, sum) = s.write(&mut p, f);
                if steps >= MAX_STEPS { ok = false; break; }
                if arm == Arm::Null { s.extend_basis(&mut p, &sum, 7 + i as u64); }
            }
            if ok { lr = Some(c); break; }
        }
        let Some(lr) = lr else { println!("{arm:?}: no learning rate in {LRS:?} writes the pilot facts → FAIL"); continue; };
        eprintln!("{arm:?}: lr {lr} ({:.0}s)", t0.elapsed().as_secs_f32());

        let mut early = vec![0.0f32; CHECK.len()];
        let mut all = vec![0.0f32; CHECK.len()];
        let mut drift = vec![0.0f32; CHECK.len()];
        let (mut para, mut steps_tot, mut unwritten) = (0.0f32, 0usize, 0.0f32);
        for o in 0..orders {
            let fs = facts(nfacts, 0x51_000 + o as u64);
            let mut p = s.new_pathway(arm, lr, 100 + o as u64);
            s.apply(&p);
            unwritten += fs.iter().filter(|f| s.recall(f, false)).count() as f32 / fs.len() as f32;
            for (n, f) in fs.iter().enumerate() {
                let (st, sum) = s.write(&mut p, f);
                steps_tot += st;
                if arm == Arm::Null { s.extend_basis(&mut p, &sum, 1000 * o as u64 + n as u64); }
                if let Some(ci) = CHECK.iter().position(|&c| c == n + 1) {
                    s.apply(&p);
                    let e = fs[..(n + 1).min(8)].iter().filter(|f| s.recall(f, false)).count() as f32 / (n + 1).min(8) as f32;
                    let a = fs[..=n].iter().filter(|f| s.recall(f, false)).count() as f32 / (n + 1) as f32;
                    early[ci] += e;
                    all[ci] += a;
                    drift[ci] += s.calib_nll() - nll0;
                    if n + 1 == nfacts { para += fs.iter().filter(|f| s.recall(f, true)).count() as f32 / fs.len() as f32; }
                }
            }
            eprintln!("{arm:?} order {o} done ({:.0}s)", t0.elapsed().as_secs_f32());
        }
        let k = orders as f32;
        println!("{arm:?} (lr {lr}; mean steps per write {:.1}; unwritten recall {:.1}):", steps_tot as f32 / (orders * nfacts) as f32, 100.0 * unwritten / k);
        println!("   n | EARLY | ALL   | DRIFT");
        for (ci, &c) in CHECK.iter().enumerate().filter(|(_, c)| **c <= nfacts) {
            println!("  {c:2} | {:5.1} | {:5.1} | {:+.3}", 100.0 * early[ci] / k, 100.0 * all[ci] / k, drift[ci] / k);
        }
        let last = CHECK.iter().position(|&c| c == nfacts);
        let pass = last.is_some_and(|ci| 100.0 * early[ci] / k >= 75.0 && 100.0 * all[ci] / k >= 75.0 && drift[ci] / k <= 0.05);
        println!("  PARAPHRASE at n = {nfacts}: {:.1} | {arm:?}: {}", 100.0 * para / k, if pass { "PASS" } else { "FAIL" });
        let reset = s.new_pathway(Arm::Main, 0.0, 0);
        s.apply(&reset);
    }
}
