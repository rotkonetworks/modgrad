//! SM: spatial memory (docs/design/spatial-memory.md, pre-registered in
//! 0179ed5 before this file existed). Multi-hop recall over per-episode
//! chains of facts, read either from a flat bank by an attention CTM
//! (`cmm::AttnCtm`) or from a 2D sheet by a spatial CTM (`cmm::ConvCtm`) whose
//! layout comes from a learned link predictor, random positions, or the true
//! links (oracle).
//!
//! Task: 24 fresh random entities (R^16, N(0, 1/16)) cut into 4 chains of 6;
//! one record per entity `[e(A); e(next A) or 0; 1; has_next; cue]`; the cue
//! marks the start; k hop commands arrive as a one-bit input on k ticks; the
//! answer is the entity k hops on, chosen among the 24 (chance 1/24).
//! Train k ∈ {1, 2}, T = 6, pulses at random distinct ticks in [0, 4); test
//! k = 1..4 with pulses at ticks 0..k−1, read at T = 6, 12, 24 (one 24-tick
//! run per test episode: a readout at tick t of it is exactly a T = t run).
//!
//! Usage: `spatial_mem --arm flat|learned|random|oracle --seed S
//!         [--steps 4000] [--k-train 1,2] [--flat-d 32] [--out FILE]`
//! (`MODGRAD_BACKEND=cpu RAYON_NUM_THREADS=4`). `--count` prints parameter
//! counts and exits.

use modgrad_autograd::{Eager, Ops, Tape, Tensor};
use modgrad_compute::neuron::SimpleRng;
use modgrad_ctm::cmm::{settle_penalty, AttnCtm, AttnCtmConfig, ConvCtm, ConvCtmConfig, CtmCoreConfig, Init, ParamStore, P};
use rayon::prelude::*;
use std::io::Write;

const N: usize = 24;
const CHAINS: usize = 4;
const CLEN: usize = 6;
const DE: usize = 16;
const REC: usize = 2 * DE + 3;
const SIDE: usize = 8;
const CELLS: usize = SIDE * SIDE;
const T_TRAIN: usize = 6;
const PULSE_WIN: usize = 4;
const T_TEST: usize = 24;
const BATCH: usize = 16;
const CHUNKS: usize = 4;
const N_TEST: usize = 1024;
const TEST_SEED: u64 = 0x5_3E57;
const PTR: usize = 16;
const MU: f32 = 1.0;
/// The link predictor's lr is 30x the reader's (sanity fix 1: at 1x its BCE
/// was 0.50 after 1,000 steps with no episode exactly right, so the learned
/// layout was random). Same schedule.
const LP_LR_SCALE: f32 = 30.0;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Arm { Flat, Learned, Random, Oracle }

impl Arm {
    fn parse(s: &str) -> Arm {
        match s { "flat" => Arm::Flat, "learned" => Arm::Learned, "random" => Arm::Random, "oracle" => Arm::Oracle, _ => panic!("--arm flat|learned|random|oracle, not {s}") }
    }
    fn tag(self) -> &'static str { match self { Arm::Flat => "flat", Arm::Learned => "learned", Arm::Random => "random", Arm::Oracle => "oracle" } }
}

/// One episode: entities, true successors, the query and its answer.
#[derive(Clone)]
struct Ep {
    e: Vec<f32>,
    next: [Option<usize>; N],
    start: usize,
    ans: usize,
    pulses: Vec<bool>,
}

impl Ep {
    fn sample(rng: &mut SimpleRng, k: usize, ticks: usize, train: bool) -> Ep {
        let e: Vec<f32> = (0..N * DE).map(|_| rng.next_normal() * 0.25).collect();
        let mut perm: Vec<usize> = (0..N).collect();
        shuffle(&mut perm, rng);
        let mut next = [None; N];
        for c in 0..CHAINS { for i in 0..CLEN - 1 { next[perm[c * CLEN + i]] = Some(perm[c * CLEN + i + 1]); } }
        let c = rng.below(CHAINS);
        let pos = rng.below(CLEN - k);
        let (start, ans) = (perm[c * CLEN + pos], perm[c * CLEN + pos + k]);
        let mut pulses = vec![false; ticks];
        if train {
            let mut t: Vec<usize> = (0..PULSE_WIN).collect();
            shuffle(&mut t, rng);
            for &x in &t[..k] { pulses[x] = true; }
        } else {
            for x in pulses.iter_mut().take(k) { *x = true; }
        }
        Ep { e, next, start, ans, pulses }
    }
    fn ent(&self, a: usize) -> &[f32] { &self.e[a * DE..(a + 1) * DE] }
    /// The record of entity `a`, REC channels.
    fn record(&self, a: usize, out: &mut [f32]) {
        out[..DE].copy_from_slice(self.ent(a));
        match self.next[a] { Some(b) => out[DE..2 * DE].copy_from_slice(self.ent(b)), None => out[DE..2 * DE].fill(0.0) }
        out[2 * DE] = 1.0;
        out[2 * DE + 1] = if self.next[a].is_some() { 1.0 } else { 0.0 };
        out[2 * DE + 2] = if a == self.start { 1.0 } else { 0.0 };
    }
    fn hop(&self, a: usize, k: usize) -> usize { (0..k).fold(a, |x, _| self.next[x].unwrap()) }
}

fn shuffle<T>(v: &mut [T], rng: &mut SimpleRng) {
    for i in (1..v.len()).rev() { let j = rng.below(i + 1); v.swap(i, j); }
}

/// The link predictor `s_ij = σ(b − ‖A (tail(i) − e(j))‖²)`, `A` stored in
/// `w` (16×16) — sanity fix 2: the pre-registered bilinear form
/// `σ(tail(i)ᵀ W e(j) + b)`, same 257 parameters, reached only 80% layout
/// adjacency (oracle 99%) because `|e|²` varies as much as the cross terms.
struct LinkPred { w: Vec<f32>, b: f32 }

impl LinkPred {
    /// `u_ij = A (tail(i) − e(j))` and `s_ij = b − ‖u_ij‖²`.
    fn u(&self, ep: &Ep, i: usize, j: usize) -> ([f32; DE], [f32; DE]) {
        let mut diff = [0.0f32; DE];
        for c in 0..DE { diff[c] = ep.next[i].map_or(0.0, |b| ep.ent(b)[c]) - ep.ent(j)[c]; }
        let mut u = [0.0f32; DE];
        for a in 0..DE { u[a] = (0..DE).map(|c| self.w[a * DE + c] * diff[c]).sum(); }
        (u, diff)
    }
    fn logits(&self, ep: &Ep) -> Vec<f32> {
        let mut l = vec![0.0f32; N * N];
        for i in 0..N { for j in 0..N { let (u, _) = self.u(ep, i, j); l[i * N + j] = self.b - u.iter().map(|x| x * x).sum::<f32>(); } }
        l
    }
    /// BCE over all ordered pairs i ≠ j (mean), its gradient added into
    /// `(gw, gb)` scaled by `scale`; returns (loss, all pairs right).
    fn loss_grad(&self, ep: &Ep, gw: &mut [f32], gb: &mut f32, scale: f32) -> (f32, bool) {
        let np = (N * (N - 1)) as f32;
        let (mut loss, mut all) = (0.0f32, true);
        for i in 0..N {
            for j in 0..N {
                if i == j { continue; }
                let (u, diff) = self.u(ep, i, j);
                let x = self.b - u.iter().map(|v| v * v).sum::<f32>();
                let y = if ep.next[i] == Some(j) { 1.0 } else { 0.0 };
                loss += (x.max(0.0) + (-x.abs()).exp().ln_1p()) - y * x;
                if (x > 0.0) != (y > 0.5) { all = false; }
                let d = (1.0 / (1.0 + (-x).exp()) - y) / np * scale;
                *gb += d;
                // ds/dA[a][c] = −2 u[a] diff[c]
                for a in 0..DE { let ua = -2.0 * d * u[a]; for c in 0..DE { gw[a * DE + c] += ua * diff[c]; } }
            }
        }
        (loss / np, all)
    }
    /// Predicted successors: pairs with logit > 0 by descending logit,
    /// accepted if i has no successor, j no predecessor, and no cycle closes.
    fn links(&self, ep: &Ep) -> [Option<usize>; N] {
        let l = self.logits(ep);
        let mut c: Vec<(f32, usize, usize)> = (0..N).flat_map(|i| (0..N).map(move |j| (i, j))).filter(|&(i, j)| i != j && l[i * N + j] > 0.0).map(|(i, j)| (l[i * N + j], i, j)).collect();
        c.sort_by(|a, b| b.0.total_cmp(&a.0));
        let (mut succ, mut pred) = ([None; N], [false; N]);
        for (_, i, j) in c {
            if succ[i].is_some() || pred[j] { continue; }
            let mut x = j;
            let mut cyc = false;
            while let Some(y) = succ[x] { if y == i { cyc = true; break; } x = y; }
            if cyc || x == i { continue; }
            succ[i] = Some(j);
            pred[j] = true;
        }
        succ
    }
}

/// Placement (pre-registered step 3): chains by descending length, each from
/// a random free cell, each next record at a random free 8-neighbour of the
/// current cell, else at a random free cell. Returns cell of each entity.
fn place(succ: &[Option<usize>; N], rng: &mut SimpleRng) -> Vec<usize> {
    let mut has_pred = [false; N];
    for s in succ.iter().flatten() { has_pred[*s] = true; }
    let mut heads: Vec<usize> = (0..N).filter(|&i| !has_pred[i]).collect();
    shuffle(&mut heads, rng);
    let chain = |h: usize| { let mut v = vec![h]; while let Some(n) = succ[*v.last().unwrap()] { v.push(n); } v };
    let mut chains: Vec<Vec<usize>> = heads.iter().map(|&h| chain(h)).collect();
    chains.sort_by(|a, b| b.len().cmp(&a.len()));
    assert_eq!(chains.iter().map(|c| c.len()).sum::<usize>(), N, "every entity in exactly one chain");
    let mut free = [true; CELLS];
    let mut pos = vec![usize::MAX; N];
    let rand_free = |free: &[bool; CELLS], rng: &mut SimpleRng| { let f: Vec<usize> = (0..CELLS).filter(|&c| free[c]).collect(); f[rng.below(f.len())] };
    for ch in chains {
        let mut cur = rand_free(&free, rng);
        for (i, &a) in ch.iter().enumerate() {
            if i > 0 {
                let (y, x) = ((cur / SIDE) as i64, (cur % SIDE) as i64);
                let nb: Vec<usize> = (-1i64..=1).flat_map(|dy| (-1i64..=1).map(move |dx| (dy, dx)))
                    .filter(|&(dy, dx)| (dy, dx) != (0, 0))
                    .map(|(dy, dx)| (y + dy, x + dx))
                    .filter(|&(yy, xx)| yy >= 0 && xx >= 0 && yy < SIDE as i64 && xx < SIDE as i64)
                    .map(|(yy, xx)| yy as usize * SIDE + xx as usize).filter(|&c| free[c]).collect();
                cur = if nb.is_empty() { rand_free(&free, rng) } else { nb[rng.below(nb.len())] };
            }
            free[cur] = false;
            pos[a] = cur;
        }
    }
    pos
}

fn random_place(rng: &mut SimpleRng) -> Vec<usize> {
    let mut c: Vec<usize> = (0..CELLS).collect();
    shuffle(&mut c, rng);
    c.truncate(N);
    c
}

fn adjacent(a: usize, b: usize) -> bool {
    let (ya, xa, yb, xb) = ((a / SIDE) as i64, (a % SIDE) as i64, (b / SIDE) as i64, (b % SIDE) as i64);
    a != b && (ya - yb).abs() <= 1 && (xa - xb).abs() <= 1
}

/// Where each entity sits: sheet cell (spatial arms) or token index (flat).
fn layout(arm: Arm, ep: &Ep, lp: &LinkPred, rng: &mut SimpleRng) -> Vec<usize> {
    match arm {
        Arm::Flat => { let mut v: Vec<usize> = (0..N).collect(); shuffle(&mut v, rng); v }
        Arm::Random => random_place(rng),
        Arm::Oracle => place(&ep.next, rng),
        Arm::Learned => place(&lp.links(ep), rng),
    }
}

enum Net { Flat { m: AttnCtm, ln_g: P, ln_b: P, wp: P }, Sheet(ConvCtm) }

fn build(arm: Arm, seed: u64, flat_d: usize) -> (Net, ParamStore) {
    let mut store = ParamStore::new();
    let mut rng = SimpleRng::new(0x5_0000 + seed);
    let net = match arm {
        Arm::Flat => {
            let cfg = AttnCtmConfig {
                c_in: REC, conv: vec![], heads: 2, d_head: 16, n_action: 32, c_tick: 1,
                core: CtmCoreConfig { d_in: 32 + 1, d: flat_d, m_s: 4, nlm_hidden: 4, n_sync: 32, out_dims: PTR, syn_depth: 1 },
            };
            let m = AttnCtm::build(cfg, &mut store, &mut rng);
            let ln_g = store.add("ptr.ln.g", 1, REC, Init::Ones, &mut rng);
            let ln_b = store.add("ptr.ln.b", 1, REC, Init::Zeros, &mut rng);
            let wp = store.add("ptr.w", PTR, REC, Init::Normal(1.0 / (REC as f32).sqrt()), &mut rng);
            Net::Flat { m, ln_g, ln_b, wp }
        }
        _ => {
            let cfg = ConvCtmConfig {
                c_in: REC, backbone: vec![], z_conv: 16, c_tick: 1,
                core: CtmCoreConfig { d_in: REC + 1 + 16, d: 32, m_s: 4, nlm_hidden: 4, n_sync: 32, out_dims: 1, syn_depth: 1 },
            };
            Net::Sheet(ConvCtm::build(cfg, &mut store, &mut rng))
        }
    };
    (net, store)
}

/// Per-tick logits over the candidates `[B, C]` and states, plus targets.
/// Flat: C = 24 tokens; sheet: C = 64 cells with empty cells at −1e4.
fn forward<O: Ops>(o: &mut O, p: &[O::Val], net: &Net, eps: &[Ep], lay: &[Vec<usize>], ticks: usize) -> (Vec<(O::Val, O::Val)>, Vec<usize>) {
    let b = eps.len();
    let tin: Vec<Option<O::Val>> = (0..ticks).map(|t| Some(o.constant(Tensor::from_slice(&eps.iter().map(|e| if e.pulses[t] { 1.0 } else { 0.0 }).collect::<Vec<_>>(), b, 1)))).collect();
    match net {
        Net::Flat { m, ln_g, ln_b, wp } => {
            let mut rows = vec![0.0f32; b * N * REC];
            for (bi, (e, l)) in eps.iter().zip(lay).enumerate() {
                for (ti, &a) in l.iter().enumerate() { e.record(a, &mut rows[(bi * N + ti) * REC..(bi * N + ti + 1) * REC]); }
            }
            let img = o.constant(Tensor::from_slice(&rows, b * N, REC));
            let ys = m.forward_driven(o, p, &img, b, 1, N, &tin, None);
            let tl = o.layer_norm(&img, &p[ln_g.0], &p[ln_b.0], 1e-5);
            let kp = o.linear(&tl, &p[wp.0], None);
            let out = ys.into_iter().map(|(y, z)| {
                let s = o.bmm(&y, &kp, b, 1, PTR, N, true);
                (o.scalar_mul(&s, 1.0 / (PTR as f32).sqrt()), z)
            }).collect();
            let tg = eps.iter().zip(lay).map(|(e, l)| l.iter().position(|&a| a == e.ans).unwrap()).collect();
            (out, tg)
        }
        Net::Sheet(m) => {
            let mut rows = vec![0.0f32; b * CELLS * REC];
            let mut mask = vec![-1e4f32; b * CELLS];
            for (bi, (e, l)) in eps.iter().zip(lay).enumerate() {
                for (a, &c) in l.iter().enumerate() {
                    e.record(a, &mut rows[(bi * CELLS + c) * REC..(bi * CELLS + c + 1) * REC]);
                    mask[bi * CELLS + c] = 0.0;
                }
            }
            let img = o.constant(Tensor::from_slice(&rows, b * CELLS, REC));
            let mk = o.constant(Tensor::from_slice(&mask, b, CELLS));
            let ys = m.forward_driven(o, p, &img, b, SIDE, SIDE, &tin, None);
            let out = ys.into_iter().map(|(y, z)| { let r = o.reshape(&y, b, CELLS); (o.add(&r, &mk), z) }).collect();
            let tg = eps.iter().zip(lay).map(|(e, l)| l[e.ans]).collect();
            (out, tg)
        }
    }
}

/// Loss (CE at the last tick + settle) and gradient for a chunk; (loss, grads, right).
fn chunk_grad(net: &Net, store: &ParamStore, eps: &[Ep], lay: &[Vec<usize>]) -> (f32, Vec<f32>, usize) {
    let mut t = Tape::new();
    let leaves = store.lift_tape(&mut t);
    let (out, tg) = forward(&mut t, &leaves, net, eps, lay, T_TRAIN);
    let (y, z) = &out[T_TRAIN - 1];
    let right = argmax_rows(&t.vals[y.0]).iter().zip(&tg).filter(|(a, b)| a == b).count();
    let ce = t.softmax_cross_entropy(*y, tg);
    let st = settle_penalty(&mut t, &out[T_TRAIN - 2].1, z, MU);
    let root = t.add(ce, st);
    let loss = t.vals[root.0].data[0];
    let g = t.backward(root);
    (loss, store.collect_grads(&g, &leaves), right)
}

fn argmax_rows(x: &Tensor) -> Vec<usize> {
    (0..x.rows).map(|r| { let row = &x.data[r * x.cols..(r + 1) * x.cols]; (0..x.cols).max_by(|&a, &b| row[a].total_cmp(&row[b])).unwrap() }).collect()
}

struct Adam { m: Vec<f32>, v: Vec<f32>, t: i32 }
impl Adam {
    fn new(n: usize) -> Self { Adam { m: vec![0.0; n], v: vec![0.0; n], t: 0 } }
    fn step(&mut self, w: &mut [f32], g: &[f32], lr: f32) {
        self.t += 1;
        let (b1, b2) = (0.9f32, 0.999f32);
        let (c1, c2) = (1.0 - b1.powi(self.t), 1.0 - b2.powi(self.t));
        for i in 0..w.len() {
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * g[i];
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * g[i] * g[i];
            w[i] -= lr * (self.m[i] / c1) / ((self.v[i] / c2).sqrt() + 1e-8);
        }
    }
}

fn lr_at(step: usize, steps: usize) -> f32 {
    let (lr, warm) = (1e-3f32, 200usize);
    if step < warm { return lr * (step + 1) as f32 / warm as f32; }
    let p = (step - warm) as f32 / (steps - warm).max(1) as f32;
    lr * 0.5 * (1.0 + (std::f32::consts::PI * p).cos())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get = |k: &str| args.iter().position(|a| a == k).map(|i| args[i + 1].clone());
    let arm = Arm::parse(&get("--arm").unwrap_or_else(|| "learned".into()));
    let seed: u64 = get("--seed").map(|s| s.parse().unwrap()).unwrap_or(0);
    let steps: usize = get("--steps").map(|s| s.parse().unwrap()).unwrap_or(4000);
    let flat_d: usize = get("--flat-d").map(|s| s.parse().unwrap()).unwrap_or(32);
    let k_train: Vec<usize> = get("--k-train").unwrap_or_else(|| "1,2".into()).split(',').map(|s| s.parse().unwrap()).collect();
    let k_test: Vec<usize> = get("--k-test").unwrap_or_else(|| "1,2,3,4".into()).split(',').map(|s| s.parse().unwrap()).collect();
    let out_path = get("--out");

    let (net, mut store) = build(arm, seed, flat_d);
    let link_params = if arm == Arm::Flat { 0 } else { DE * DE + 1 };
    let n_params = store.len() + link_params;
    if args.iter().any(|a| a == "--count") {
        for a in [Arm::Flat, Arm::Learned] { let (_, s) = build(a, 0, flat_d); println!("{} {}", a.tag(), s.len() + if a == Arm::Flat { 0 } else { DE * DE + 1 }); }
        return;
    }
    let mut lp_rng = SimpleRng::new(0x5_1000 + seed);
    let mut lp = LinkPred { w: (0..DE * DE).map(|_| lp_rng.next_normal() / DE as f32).collect(), b: 0.0 };
    eprintln!("SM arm {} seed {seed} params {n_params} steps {steps} k_train {k_train:?}", arm.tag());

    let mut data_rng = SimpleRng::new(0x5_2000 + seed);
    let mut lay_rng = SimpleRng::new(0x5_3000 + seed);
    let mut adam = Adam::new(store.len());
    let mut adam_lp = Adam::new(DE * DE + 1);
    let t0 = std::time::Instant::now();
    let (mut acc_loss, mut acc_right, mut acc_n, mut acc_link, mut acc_link_ok) = (0.0f32, 0usize, 0usize, 0.0f32, 0usize);
    for step in 0..steps {
        let eps: Vec<Ep> = (0..BATCH).map(|_| { let k = k_train[data_rng.below(k_train.len())]; Ep::sample(&mut data_rng, k, T_TRAIN, true) }).collect();
        // Link predictor (spatial arms): same loop, its own loss.
        if arm != Arm::Flat {
            let mut gw = vec![0.0f32; DE * DE];
            let mut gb = 0.0f32;
            for e in &eps { let (l, ok) = lp.loss_grad(e, &mut gw, &mut gb, 1.0 / BATCH as f32); acc_link += l / BATCH as f32; acc_link_ok += ok as usize; }
            let mut wv: Vec<f32> = lp.w.clone(); wv.push(lp.b);
            gw.push(gb);
            adam_lp.step(&mut wv, &gw, LP_LR_SCALE * lr_at(step, steps));
            lp.b = wv.pop().unwrap();
            lp.w = wv;
        }
        let lay: Vec<Vec<usize>> = eps.iter().map(|e| layout(arm, e, &lp, &mut lay_rng)).collect();
        let cs = BATCH / CHUNKS;
        let res: Vec<(f32, Vec<f32>, usize)> = (0..CHUNKS).into_par_iter().map(|c| chunk_grad(&net, &store, &eps[c * cs..(c + 1) * cs], &lay[c * cs..(c + 1) * cs])).collect();
        let mut g = vec![0.0f32; store.len()];
        for (l, gi, r) in &res {
            acc_loss += l / CHUNKS as f32;
            acc_right += r;
            for (a, b) in g.iter_mut().zip(gi) { *a += b / CHUNKS as f32; }
        }
        acc_n += BATCH;
        let norm = g.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 1.0 { for x in g.iter_mut() { *x /= norm; } }
        adam.step(&mut store.data, &g, lr_at(step, steps));
        if (step + 1) % 200 == 0 || step + 1 == steps {
            eprintln!("step {} loss {:.4} train_acc {:.3} link_bce {:.4} link_exact {:.3} gnorm {:.3} {:.0}s", step + 1, acc_loss / (acc_n / BATCH) as f32, acc_right as f32 / acc_n as f32,
                      acc_link / (acc_n / BATCH) as f32, acc_link_ok as f32 / acc_n as f32, norm, t0.elapsed().as_secs_f32());
            (acc_loss, acc_right, acc_n, acc_link, acc_link_ok) = (0.0, 0, 0, 0.0, 0);
        }
    }
    let train_secs = t0.elapsed().as_secs_f32();

    // Test: per k, N_TEST episodes (fixed seed), one 24-tick run, accuracy at every tick.
    let mut res = serde_json::Map::new();
    let mut adj_num = 0usize;
    let mut adj_den = 0usize;
    let mut exact = 0usize;
    for &k in &k_test {
        let mut r = SimpleRng::new(TEST_SEED + k as u64);
        let eps: Vec<Ep> = (0..N_TEST).map(|_| Ep::sample(&mut r, k, T_TEST, false)).collect();
        let mut lr = SimpleRng::new(TEST_SEED + 100 + k as u64);
        let lay: Vec<Vec<usize>> = eps.iter().map(|e| layout(arm, e, &lp, &mut lr)).collect();
        if arm != Arm::Flat {
            for (e, l) in eps.iter().zip(&lay) {
                for a in 0..N { if let Some(b) = e.next[a] { adj_den += 1; adj_num += adjacent(l[a], l[b]) as usize; } }
            }
            if arm == Arm::Learned { exact += eps.iter().filter(|e| lp.links(e) == e.next).count(); }
        }
        let cb = 64;
        let per: Vec<Vec<usize>> = (0..N_TEST / cb).into_par_iter().map(|c| {
            let mut o = Eager;
            let p = store.lift(&mut o);
            let (out, tg) = forward(&mut o, &p, &net, &eps[c * cb..(c + 1) * cb], &lay[c * cb..(c + 1) * cb], T_TEST);
            out.iter().map(|(y, _)| argmax_rows(y).iter().zip(&tg).filter(|(a, b)| a == b).count()).collect()
        }).collect();
        let acc: Vec<f64> = (0..T_TEST).map(|t| per.iter().map(|v| v[t]).sum::<usize>() as f64 / N_TEST as f64).collect();
        eprintln!("k={k}: T=6 {:.3}  T=12 {:.3}  T=24 {:.3}", acc[5], acc[11], acc[23]);
        res.insert(format!("k{k}"), serde_json::json!(acc));
    }
    // Sanity on the episode generator: the answer is k hops on.
    debug_assert!({ let mut r = SimpleRng::new(1); let e = Ep::sample(&mut r, 3, 6, true); e.hop(e.start, 3) == e.ans });
    let line = serde_json::json!({
        "exp": "SM", "arm": arm.tag(), "seed": seed, "params": n_params, "steps": steps, "k_train": k_train,
        "train_secs": train_secs, "acc_by_tick": res,
        "adjacency": if adj_den > 0 { Some(adj_num as f64 / adj_den as f64) } else { None },
        "link_exact_test": if arm == Arm::Learned { Some(exact as f64 / (N_TEST * k_test.len()) as f64) } else { None },
    });
    println!("{line}");
    if let Some(p) = out_path {
        let mut f = std::fs::OpenOptions::new().create(true).append(true).open(p).unwrap();
        writeln!(f, "{line}").unwrap();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn episodes_chains_and_answers() {
        let mut r = SimpleRng::new(3);
        for k in 1..=4 {
            for _ in 0..50 {
                let e = Ep::sample(&mut r, k, 24, false);
                assert_eq!(e.hop(e.start, k), e.ans);
                assert_eq!(e.pulses.iter().filter(|&&p| p).count(), k);
                assert_eq!(e.next.iter().flatten().count(), CHAINS * (CLEN - 1));
                let mut indeg = [0; N];
                for s in e.next.iter().flatten() { indeg[*s] += 1; }
                assert!(indeg.iter().all(|&d| d <= 1));
            }
        }
        let e = Ep::sample(&mut r, 2, T_TRAIN, true);
        assert!(e.pulses[PULSE_WIN..].iter().all(|&p| !p));
    }

    #[test]
    fn oracle_placement_makes_links_adjacent_and_cells_distinct() {
        let mut r = SimpleRng::new(5);
        let mut adj = 0;
        for _ in 0..200 {
            let e = Ep::sample(&mut r, 1, 6, true);
            let pos = place(&e.next, &mut r);
            let mut seen = std::collections::HashSet::new();
            assert!(pos.iter().all(|&c| c < CELLS && seen.insert(c)));
            for a in 0..N { if let Some(b) = e.next[a] { adj += adjacent(pos[a], pos[b]) as usize; } }
        }
        let frac = adj as f64 / (200 * CHAINS * (CLEN - 1)) as f64;
        assert!(frac > 0.95, "oracle adjacency {frac}");
    }

    #[test]
    fn link_predictor_gradient_matches_finite_differences() {
        let mut r = SimpleRng::new(7);
        let e = Ep::sample(&mut r, 1, 6, true);
        let mut lp = LinkPred { w: (0..DE * DE).map(|_| r.next_normal() * 0.3).collect(), b: 0.3 };
        let mut gw = vec![0.0; DE * DE];
        let mut gb = 0.0;
        lp.loss_grad(&e, &mut gw, &mut gb, 1.0);
        let lossf = |lp: &LinkPred| { let mut a = vec![0.0; DE * DE]; let mut b = 0.0; lp.loss_grad(&e, &mut a, &mut b, 1.0).0 };
        for i in [0, 17, 100, 255] {
            let o = lp.w[i];
            lp.w[i] = o + 1e-2; let lp_ = lossf(&lp);
            lp.w[i] = o - 1e-2; let lm = lossf(&lp);
            lp.w[i] = o;
            let fd = (lp_ - lm) / 2e-2;
            assert!((fd - gw[i]).abs() < 1e-3 + 2e-2 * fd.abs(), "w[{i}] fd {fd} analytic {}", gw[i]);
        }
        lp.b += 1e-2; let a = lossf(&lp); lp.b -= 2e-2; let b = lossf(&lp); lp.b += 1e-2;
        assert!(((a - b) / 2e-2 - gb).abs() < 1e-3);
        // A ∝ I, b > 0 accepts only (near-)identical tails: nearly all links right.
        let lp = LinkPred { w: (0..DE * DE).map(|i| if i % (DE + 1) == 0 { 2.0 } else { 0.0 }).collect(), b: 2.0 };
        let (mut ok, mut tot) = (0, 0);
        for _ in 0..20 { let e = Ep::sample(&mut r, 1, 6, true); let l = lp.links(&e); for a in 0..N { tot += 1; ok += (l[a] == e.next[a]) as usize; } }
        assert!(ok as f64 / tot as f64 > 0.9, "{ok}/{tot}");
    }

    /// The flat target is the answer's token, the sheet target its cell, and
    /// both candidate sets have 24 live entries.
    #[test]
    fn targets_point_at_the_answer() {
        let mut r = SimpleRng::new(9);
        let eps: Vec<Ep> = (0..3).map(|_| Ep::sample(&mut r, 2, 6, true)).collect();
        let lp = LinkPred { w: vec![0.0; DE * DE], b: 0.0 };
        for arm in [Arm::Flat, Arm::Oracle] {
            let (net, store) = build(arm, 0, 32);
            let lay: Vec<Vec<usize>> = eps.iter().map(|e| layout(arm, e, &lp, &mut r)).collect();
            let mut o = Eager;
            let p = store.lift(&mut o);
            let (out, tg) = forward(&mut o, &p, &net, &eps, &lay, 2);
            for (bi, e) in eps.iter().enumerate() {
                let a = lay[bi].iter().position(|&x| x == tg[bi]);
                match arm { Arm::Flat => assert_eq!(lay[bi][tg[bi]], e.ans), _ => assert_eq!(a, Some(e.ans)) }
                let row = &out[1].0.data[bi * out[1].0.cols..(bi + 1) * out[1].0.cols];
                assert_eq!(row.iter().filter(|&&v| v > -1e3).count(), N);
            }
        }
    }
}
