//! C30: a routed slot memory (Raven) as the brain's episodic store.
//!
//! C28's one stable gain was the trained write: each line written alone by
//! the writer brain (`iso`, `Brain::chunk`, 4 rows per line) beats the raw
//! rows by +8.3 at CHAIN hard-own K4 over four seeds. Its two attempts to
//! bind lines at write time failed: carrying the writer's state (seq) and
//! copying earlier entries into the current one (ctx). Both bind inside
//! the writer. C30 binds in the store: the writer's entries stream through
//! a routed slot memory (`modgrad_memory::routed_slots`, Raven: Afzal, Bick
//! et al. 2026, eq. 18–20), so a later line can be routed into the slot that
//! holds an earlier line and the slot then carries both.
//!
//! Stores (C30_STORE):
//!   iso     C28's iso store, code path and RNG streams identical to C28
//!           (the control; it should reproduce C28's iso runs).
//!   routed  iso's writer, then the routed slot memory over its entries.
//!
//! The routed write, one tick per line j (entry E_j, `[b × d]`, b = 4):
//!   x_j  = mean of E_j's rows                     (`[1 × d]`)
//!   m_j  = σ(W_r x_j + n_j)                       (n_j Gumbel in training, else 0)
//!   g_j  = m_j on its top-K slots, 0 elsewhere
//!   r_j  = g_j / (α Σ g_j)                        (α = 1)
//!   keep = exp(−softplus(w_a·x_j) · e^Δ · r_j)    (1 off the top-K)
//!   C    ← keep ⊙ C + (1 − keep) e_jᵀ             (C: `[S × L]`, slot × line)
//! and slot s holds V_s = Σ_j C[s, j] E_j (`[b × d]`): the Raven value
//! recurrence S^v ← keep·S^v + (1 − keep)·v with v = E_j (identity value
//! map, so slots stay in the reader's row space), written in closed form
//! through C, the coefficient each line has in each slot. A test checks
//! V against `RoutedSlotMemory::record`'s values. Each line is one tick
//! (not each row) because each write to a slot scales what it held by
//! keep ≈ 0.5 at init: per row, an earlier line would be ~2^−8 of the slot
//! by the time a later one lands; per line it stays comparable. The
//! memory's own query read (W_k, W_q, W_g) is not used: the reader brain's
//! pointer is the read. K ≥ 2, because at K = 1 r ≡ 1/α and the router
//! gets no gradient.
//!
//! The reader's percept is [question rows; S·b slot rows]. Scoring maps
//! its attention to lines through ownership: own[s, j] = C[s, j] / Σ_j'
//! C[s, j'], each written slot's coefficients normalised over lines (the
//! reader layer-norms rows, so a slot's scale is invisible to it; only its
//! mix of lines is). Line j's score is Σ_s Ā_s own[s, j], Ā_s the tick's
//! attention on slot s's rows, mean over pointer heads: the read's mass on
//! line j's content. With one line per slot (own an indicator) this is
//! C28's span score exactly (tested). The loss is C28's cross-entropy of
//! the normalised scores; its gradient w.r.t. the attention and w.r.t. own
//! is written out by hand (`soft_seed`, FD-tested) and own carries the rest
//! back to the router and decay on the tape. The gold-fed read for line j
//! weights slot rows by own[·, j] normalised (one line per slot: C28's
//! uniform span read). Nothing in own sees the question: it is the write's
//! routing alone. Caveat: a slot written with tiny intensity is almost
//! zero, looks like every empty slot after layer norm, yet is owned fully
//! by its line; the pointer has no position term, so identical-looking
//! rows cannot be told apart and this gives no usable shortcut.
//!
//! Readers (C30_ARMS): C28's K1 and CHAIN, unchanged (question read 2 ticks
//! first, read fed forward; CHAIN gold-fed hop 1, tick 1 on hop 1 weight
//! 0.5, the rest split between the lowest-loss and most certain of ticks
//! 2..k on hop 2). One episode per step, 7500 steps, lr 3e-4, C28's data
//! split and [new] 512 / [orig] 128 test questions. Router params W_r
//! (N(0, 1/d), from their own RNG per seed), w_a (0), Δ (0) train with the
//! writer. Gumbel noise from its own RNG, so the writer/reader init and
//! the episode/tick draws are C28's for every store.
//!
//! PRE-REGISTERED C30a (2026-10-30, reviewed by the lead, before running; nothing
//! run). Hypothesis: binding lines in the store, a later line routed into
//! the slot that holds an earlier one, does what binding in the writer
//! (C28's seq, ctx) did not: a one-tick reader that matches hop 1's
//! content reads hop 2, without losing iso's clean entries. Store routed
//! with S = 16 slots (C30_SLOTS; 16·4 = 64 rows, iso's
//! 64 at ~16 lines per episode), K = 2 (C30_TOPK), against iso; seeds 0
//! and 1, then 2 and 3. [new] 512. Differences are routed − iso on the
//! same seed; iso is C28's runs (C28a/c), whose code path and RNG streams
//! C30's iso reproduces. Check first: C30 iso seed 0 must match C28a iso
//! seed 0 (K1 arm 73.0, CHAIN hard-own K2 59.6) within 0.5; if it does
//! not, iso is rerun in C30 for all four seeds and the bars use those.
//! - ROUTED BINDS if routed's K1 arm on hop-1-first questions (359) ≥ iso's
//!   + 5, and that gain exceeds the gain on hop-2-first questions (153) by
//!   ≥ 3. (A slot written by hop 1 and later by hop 2 is owned more by hop
//!   2, so a one-tick read that matches hop 1's content lands on hop 2; in
//!   the other order it lands on hop 1.)
//! - ROUTED STILL WRITES if routed's CHAIN hard-own at K4 (the reader's
//!   best K in C28c) ≥ iso's − 3.
//! - Four-seed rule: a bar HOLDS only if its four-seed mean of differences
//!   clears it and ≥ 3 of the 4 seeds clear it alone; seeds 0 and 1 alone
//!   give a provisional verdict.
//! - Reported: K1 arm all questions, CHAIN own/hard-own/gold at every K,
//!   tick-1 hop 1, [orig] 128, and the write's shape at test (slots
//!   written; lines with own > 0.1 per written slot; the top line's own
//!   per written slot; the top slot's share of r per line).
//! - Predictions: BINDS NO (hop-1-first −1, order gap +1); STILL WRITES NO
//!   (−4): C28b showed that mixing other lines into an entry blurs what the
//!   reader must match, and at 32 writes into 16 slots the router cannot
//!   keep every line apart. The router will push the top slot's share of r
//!   towards 1 (a near-K = 1 write), ~2 lines per written slot.
//! - Scope: memory within one episode, written once and read back.
//!
//! RESULT C30a (2026-10-30; benchmarks/c30_routed_store/result_c30a_*;
//! bkk07): ROUTED BINDS NO, ROUTED STILL WRITES NO. [new] 512; routed −
//! iso on the same seed (iso = C28a/c's, seeds 0 / 1 / 2 / 3).
//!   Reproduction check: C30 iso seed 0 = C28a iso seed 0 exactly (K1 arm
//!     73.0, CHAIN hard-own K2 59.6), so the bars use C28's iso.
//!   K1 arm on hop-1-first: −20.6 / −18.1 / −17.5 / −18.4 → −18.6 (bar
//!     +5), 0/4. Order gap (hop-1-first gain − hop-2-first gain): +16.4 /
//!     +12.0 / +12.7 / +21.1 → +15.6 (bar +3), 4/4.
//!   CHAIN hard-own at K4: −27.8 / −26.4 / −26.0 / −23.0 → −25.8 (bar −3),
//!     0/4. Routed K1 arm (all) 47.5 / 50.8 / 48.8 / 44.1; CHAIN K4 41.0 /
//!     41.2 / 40.6 / 43.2.
//!   Write shape at test: 11.5–12.8 of 16 slots written per episode, ~2.1
//!     lines per written slot, top line's own 0.70–0.76.
//! Routing binds in the direction predicted, on every seed: a slot written
//! by hop 1 and then hop 2 is read as hop 2, so hop-1-first questions lose
//! 16 points less than hop-2-first ones. But two lines per slot blur both,
//! and every question loses (−19 and −26 at the reader's best). The same
//! failure as C28b's ctx and C29's collapsed entries: mixing a line into
//! another line's entry costs more than the link gives. My predictions:
//! BINDS NO (right; I said hop-1-first −1, it is −19), order gap +1 (it is
//! +16), STILL WRITES NO at −4 (it is −26).
//! Cost: the routed write is 16 ticks of `[1 × 960]·[960 × 16]` and an
//! `[16 × 16]·[16 × 3840]` blend, small beside the reader; the percept is
//! as large as iso's. Expect C28's speed: ~0.14 s/step K1, ~0.30 s/step
//! CHAIN on bkk07 (4 threads), about 1–1.5 hours per store and seed.
//!
//! Run (cache from C25, as C28):
//!   MODGRAD_BACKEND=cpu C30_CACHE=… C30_EXTRA_CACHE=… C30_STORE=routed \
//!   C30_SEED=0 cargo run --release -p modgrad-lm-memory-bench --bin c30_routed_store
//! Optional: C30_STEPS (7500), C30_SLOTS (16), C30_TOPK (2), C30_WTICKS (2),
//! C30_ARMS (K1,CHAIN), C30_DUMP (per-question jsonl dir), C30_TEST_LIMIT.
//! C30_CACHE / C30_EXTRA_CACHE fall back to C28_CACHE / C28_EXTRA_CACHE.

use std::time::Instant;

use modgrad_autograd::{Eager, Ops, Tape, Tensor};
use modgrad_compute::neuron::SimpleRng;
use modgrad_ctm::cmm::ctm::settle_penalty;
use modgrad_ctm::cmm::params::{Init, P};
use modgrad_ctm::cmm::{CmmConfig, CmmMemory, CtmCoreConfig, ParamStore};
use modgrad_lm_memory::brain::{Brain, BrainConfig};
use modgrad_lm_memory_bench::pointer::{argsort, cand_scores, certainty, pointer_seed};
use modgrad_memory::routed_slots::gumbel;
use modgrad_traits::optim::{adam_bias_correction, adamw_update};

struct Line { rows: Vec<f32>, n: usize }
struct Q { rows: Vec<f32>, n: usize, hop1: usize, hop2: usize }
struct Ep { lines: Vec<Line>, qs: Vec<Q> }
type Raw = Vec<(Vec<(String, Vec<f32>, usize)>, Vec<(String, Vec<f32>, usize, usize, usize)>)>;

/// C25's bincode cache of the episodes' block-22 rows (C28's loader).
fn load(cache: &str) -> Vec<Ep> {
    let raw: Raw = bincode::deserialize(&std::fs::read(cache).expect("read cache")).expect("decode cache");
    raw.into_iter().map(|(ls, qs)| Ep {
        lines: ls.into_iter().map(|(_, rows, n)| Line { rows, n }).collect(),
        qs: qs.into_iter().map(|(_, rows, n, hop1, hop2)| Q { rows, n, hop1, hop2 }).collect(),
    }).collect()
}

#[derive(Clone, Copy, PartialEq)]
enum Store { Iso, Routed }

/// C28's iso write: one entry per line, the writer's state fresh per line.
fn write_iso<O: Ops>(o: &mut O, pw: &[O::Val], w: &Brain<CmmMemory>, ep: &Ep, d: usize, wticks: usize) -> Vec<O::Val> {
    ep.lines.iter().map(|l| {
        assert_eq!(l.rows.len(), l.n * d);
        let mut st = w.init(o, pw, 1);
        let line = o.constant(Tensor::from_slice(&l.rows, l.n, d));
        w.chunk(o, pw, &mut st, &line, 1, l.n, wticks)
    }).collect()
}

/// Mask of the `k` largest entries, ties to the lower index
/// (`routed_slots`' rule).
fn top_k_mask(scores: &[f32], k: usize) -> Vec<f32> {
    let mut idx: Vec<usize> = (0..scores.len()).collect();
    idx.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    let mut mask = vec![0.0; scores.len()];
    for &i in &idx[..k] { mask[i] = 1.0; }
    mask
}

/// The routed slot memory's learned parameters (handles into a store).
#[derive(Clone, Copy)]
struct Router { wr: P, wa: P, delta: P, slots: usize, top_k: usize, alpha: f32 }

/// One episode's routed write.
struct Routed<V> {
    /// Slot contents, `[S·b × d]` (slot s owns rows s·b..(s+1)·b).
    rows: V,
    /// Ownership `[S × L]`: each written slot's line coefficients over lines.
    own: V,
    /// Write intensities r per line (`[S]`, zero off the top-K), host.
    routes: Vec<Vec<f32>>,
}

impl Router {
    fn build(store: &mut ParamStore, d: usize, slots: usize, top_k: usize, rng: &mut SimpleRng) -> Self {
        assert!(top_k >= 2 && top_k <= slots, "C30: need 2 ≤ top_k ≤ slots (at K = 1 the router gets no gradient)");
        let wr = store.add("routed.wr", slots, d, Init::Normal(1.0 / (d as f32).sqrt()), rng);
        let wa = store.add("routed.wa", 1, d, Init::Zeros, rng);
        let delta = store.add("routed.delta", 1, 1, Init::Zeros, rng);
        Self { wr, wa, delta, slots, top_k, alpha: 1.0 }
    }

    /// Stream the entries (`[b × d]` each, one tick per line) through the
    /// memory. `noise`: `[L × S]` added to the router logits, or none.
    fn write<O: Ops>(&self, o: &mut O, p: &[O::Val], entries: &[O::Val], noise: Option<&[f32]>) -> Routed<O::Val> {
        let (s, l) = (self.slots, entries.len());
        let (b, d) = o.shape(&entries[0]);
        if let Some(n) = noise { assert_eq!(n.len(), l * s, "noise must be [lines × slots]"); }
        let ones_l = o.constant(Tensor::from_slice(&vec![1.0; l], 1, l));
        let mean_b = o.constant(Tensor::from_slice(&vec![1.0 / b as f32; b], 1, b));
        let neg = o.scalar_mul(&p[self.delta.0], -1.0);
        let e_delta = o.exp_neg_clamp(&neg, -30.0, 30.0); // e^Δ
        let mut c = o.constant(Tensor::zeros(s, l));
        let mut routes = Vec::with_capacity(l);
        for (j, e) in entries.iter().enumerate() {
            assert_eq!(o.shape(e), (b, d), "every entry must be [b × d]");
            let x = o.matmul(&mean_b, e); // [1, d]
            let logits = o.linear(&x, &p[self.wr.0], None); // [1, S]
            let logits = match noise {
                Some(n) => { let nz = o.constant(Tensor::from_slice(&n[j * s..(j + 1) * s], 1, s)); o.add(&logits, &nz) }
                None => logits,
            };
            let m = o.sigmoid(&logits);
            let mask = top_k_mask(&o.to_tensor(&m).data, self.top_k);
            let mask = o.constant(Tensor::from_slice(&mask, 1, s));
            let g = o.mul(&m, &mask);
            let total = o.sum(&g);
            let inv = o.recip(&total);
            let r = o.scale_by(&g, &inv);
            let r = o.scalar_mul(&r, 1.0 / self.alpha);
            routes.push(o.to_tensor(&r).data);
            let za = o.linear(&x, &p[self.wa.0], None); // [1, 1]
            let za = o.softplus(&za);
            let z = o.mul(&za, &e_delta);
            let zr = o.scale_by(&r, &z);
            let keep = o.exp_neg_clamp(&zr, -1.0, 60.0); // [1, S]
            let keep = o.reshape(&keep, s, 1);
            let nk = o.scalar_mul(&keep, -1.0);
            let write = o.add_scalar(&nk, 1.0);
            let keep_sl = o.matmul(&keep, &ones_l); // [S, L]
            let kept = o.mul(&c, &keep_sl);
            let mut ej = vec![0.0f32; l];
            ej[j] = 1.0;
            let ej = o.constant(Tensor::from_slice(&ej, 1, l));
            let new = o.matmul(&write, &ej);
            c = o.add(&kept, &new);
        }
        let flat: Vec<O::Val> = entries.iter().map(|e| o.reshape(e, 1, b * d)).collect();
        let ef = o.vcat(&flat);
        let v = o.matmul(&c, &ef); // [S, b·d]
        let rows = o.reshape(&v, s * b, d);
        let ones_c = o.constant(Tensor::from_slice(&vec![1.0; l], l, 1));
        let tot = o.matmul(&c, &ones_c); // [S, 1]
        let tot = o.add_scalar(&tot, 1e-6);
        let inv = o.recip(&tot);
        let inv = o.matmul(&inv, &ones_l); // [S, L]
        let own = o.mul(&c, &inv);
        Routed { rows, own, routes }
    }
}

/// Slot s's share of one tick's attention `a` (`[M × c]`): its b rows from
/// `off + s·b`, summed, mean over the M pointer heads.
fn slot_mass(a: &[f32], c: usize, off: usize, s: usize, b: usize) -> Vec<f32> {
    let m = a.len() / c;
    (0..s).map(|j| (0..m).map(|h| (0..b).map(|r| a[h * c + off + j * b + r]).sum::<f32>()).sum::<f32>() / m as f32).collect()
}

/// Each line's score: Σ_s Ā_s own[s, j] (`own` `[S × L]`).
fn soft_scores(a: &[f32], c: usize, off: usize, own: &[f32], s: usize, l: usize, b: usize) -> Vec<f32> {
    let mass = slot_mass(a, c, off, s, b);
    (0..l).map(|i| (0..s).map(|j| mass[j] * own[j * l + i]).sum()).collect()
}

/// Accumulate `w · ∂(pointer_loss(soft_scores))/∂att` into `seed_a`
/// (`[M × c]`) and `w · ∂/∂own` into `seed_own` (`[S × L]`).
#[allow(clippy::too_many_arguments)]
fn soft_seed(seed_a: &mut [f32], seed_own: &mut [f32], a: &[f32], c: usize, off: usize, own: &[f32],
             s: usize, l: usize, b: usize, target: usize, w: f32) {
    let m = a.len() / c;
    let mass = slot_mass(a, c, off, s, b);
    let sc = soft_scores(a, c, off, own, s, l, b);
    let (st, z) = (sc[target].max(1e-12), sc.iter().sum::<f32>().max(1e-12));
    let g: Vec<f32> = (0..l).map(|i| 1.0 / z - if i == target { 1.0 / st } else { 0.0 }).collect();
    for j in 0..s {
        let gj = w * (0..l).map(|i| g[i] * own[j * l + i]).sum::<f32>() / m as f32;
        for h in 0..m { for r in 0..b { seed_a[h * c + off + j * b + r] += gj; } }
        for i in 0..l { seed_own[j * l + i] += w * g[i] * mass[j]; }
    }
}

/// How a store's rows map to lines.
enum Scorer {
    /// Entry rows per line (iso): C28's spans.
    Spans(Vec<usize>),
    /// Routed: ownership `[S × L]`, `b` rows per slot.
    Soft { own: Vec<f32>, s: usize, l: usize, b: usize },
}

impl Scorer {
    fn spans(&self, qn: usize) -> Vec<(usize, usize)> {
        let Scorer::Spans(lens) = self else { unreachable!() };
        let mut c = qn;
        lens.iter().map(|&r| { c += r; (c - r, c) }).collect()
    }

    fn scores(&self, a: &[f32], qn: usize, c: usize) -> Vec<f32> {
        match self {
            Scorer::Spans(_) => cand_scores(a, &self.spans(qn), c),
            Scorer::Soft { own, s, l, b } => soft_scores(a, c, qn, own, *s, *l, *b),
        }
    }

    /// Weights over the percept's c rows for the gold-fed read of line i.
    fn gold(&self, i: usize, qn: usize, c: usize) -> Vec<f32> {
        let mut w = vec![0.0f32; c];
        match self {
            Scorer::Spans(_) => {
                let (lo, hi) = self.spans(qn)[i];
                for x in &mut w[lo..hi] { *x = 1.0 / (hi - lo) as f32; }
            }
            Scorer::Soft { own, s, l, b } => {
                let z: f32 = (0..*s).map(|j| own[j * l + i]).sum::<f32>() * *b as f32;
                if z > 0.0 { for j in 0..*s { for r in 0..*b { w[qn + j * b + r] = own[j * l + i] / z; } } }
            }
        }
        w
    }
}

/// A store as the reader sees it: rows to append after the question, how
/// they map to lines, and (routed, training) the ownership on the tape.
struct Mem<V> { parts: Vec<V>, scorer: Scorer, own: Option<V> }

fn build_mem<O: Ops>(o: &mut O, pw: &[O::Val], w: &Brain<CmmMemory>, router: Option<&Router>, ep: &Ep, d: usize,
                     wticks: usize, noise: Option<&[f32]>) -> (Mem<O::Val>, Option<Vec<Vec<f32>>>) {
    let entries = write_iso(o, pw, w, ep, d, wticks);
    match router {
        None => {
            let lens = entries.iter().map(|e| o.shape(e).0).collect();
            (Mem { parts: entries, scorer: Scorer::Spans(lens), own: None }, None)
        }
        Some(rt) => {
            let b = o.shape(&entries[0]).0;
            let out = rt.write(o, pw, &entries, noise);
            let own = o.to_tensor(&out.own).data;
            let scorer = Scorer::Soft { own, s: rt.slots, l: entries.len(), b };
            (Mem { parts: vec![out.rows], scorer, own: Some(out.own) }, Some(out.routes))
        }
    }
}

enum Force { Own, Blank, Gold(usize) }

/// C28's reader loop over [question rows; store rows]. Returns each tick's
/// pointer attention and z, and the percept's row count.
fn ticks<O: Ops>(o: &mut O, p: &[O::Val], b: &Brain<CmmMemory>, q: &Q, mem: &Mem<O::Val>, k: usize, d: usize, force: Force)
                 -> (Vec<O::Val>, Vec<O::Val>, usize) {
    let mut parts = vec![o.constant(Tensor::from_slice(&q.rows, q.n, d))];
    parts.extend(mem.parts.iter().cloned());
    let c = q.n + mem.parts.iter().map(|e| o.shape(e).0).sum::<usize>();
    let x = o.vcat(&parts);
    let mut st = b.init(o, p, 1);
    let xq = o.constant(Tensor::from_slice(&q.rows, q.n, d));
    b.chunk_ticks(o, p, &mut st, &xq, 1, q.n, 2);
    let force = match force {
        Force::Own => None,
        Force::Blank => Some(o.constant(Tensor::zeros(1, b.cfg.heads * b.cfg.d_head))),
        Force::Gold(i) => { let w = mem.scorer.gold(i, q.n, c); Some(b.read_with(o, p, &x, 1, c, &w)) }
    };
    let (out, _) = b.chunk_ticks_swap(o, p, &mut st, &x, 1, c, k, true, force);
    let (atts, zs) = out.into_iter().unzip();
    (atts, zs, c)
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
    let (steps, seed) = (env("C30_STEPS", 7500) as usize, env("C30_SEED", 0) as u64);
    let wticks = env("C30_WTICKS", 2) as usize;
    let (n_slots, top_k) = (env("C30_SLOTS", 16) as usize, env("C30_TOPK", 2) as usize);
    let store_s = std::env::var("C30_STORE").unwrap_or_else(|_| "routed".into());
    let store = match store_s.as_str() {
        "iso" => Store::Iso, "routed" => Store::Routed,
        s => panic!("C30_STORE: iso|routed, got {s}"),
    };
    let cache = |a: &str, b: &str| std::env::var(a).or_else(|_| std::env::var(b)).unwrap_or_else(|_| panic!("{a} (or {b})"));
    let lr = 3e-4f32;
    let t0 = Instant::now();
    // C28's arrangement (C25o's): C25's episodes and the extra set for
    // training, C25's last 16 ([orig]) and the extra set's last 64 ([new]).
    let mut all = load(&cache("C30_CACHE", "C28_CACHE"));
    let mut extra = load(&cache("C30_EXTRA_CACHE", "C28_EXTRA_CACHE"));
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
    let lines_n: Vec<usize> = all.iter().map(|e| e.lines.len()).collect();
    println!("C30 routed store, store {store_s}, slots {n_slots}, top-K {top_k}, writer ticks {wticks}; {} episodes ({n_train} train, {n_dev} test), lines/episode {}–{} (mean {:.1}); seed {seed}; read in {:.0}s",
        all.len(), lines_n.iter().min().unwrap(), lines_n.iter().max().unwrap(),
        lines_n.iter().sum::<usize>() as f32 / lines_n.len() as f32, t0.elapsed().as_secs_f32());

    let ks = [1usize, 2, 4, 8, 16];
    let arms_s = std::env::var("C30_ARMS").unwrap_or_else(|_| "K1,CHAIN".into());
    for arm in arms_s.split(',').map(|x| x.trim()) {
        let chain = arm == "CHAIN";
        assert!(chain || arm == "K1", "C30_ARMS: K1, CHAIN");
        // Reader and writer init exactly as C28 (same RNG stream).
        let mut rng = SimpleRng::new(0xC28 + seed);
        let mut store_r = ParamStore::new();
        let b = Brain::<CmmMemory>::build(brain_cfg(d), &CmmConfig { m_l: 8, blocks: 1, heads: 4, ..Default::default() }, &mut store_r, &mut rng)
            .with_feed_proj(&mut store_r, &mut rng);
        let mut store_w = ParamStore::new();
        let w = Brain::<CmmMemory>::build(brain_cfg(d), &CmmConfig { m_l: 8, blocks: 1, heads: 4, ..Default::default() }, &mut store_w, &mut rng);
        // The router: its own RNG, appended after the writer's tensors.
        let router = (store == Store::Routed).then(|| Router::build(&mut store_w, d, n_slots, top_k, &mut SimpleRng::new(0xC30 + seed)));
        let (n_r, n_w) = (store_r.data.len(), store_w.data.len());
        let (mut ar1, mut ar2) = (vec![0.0f32; n_r], vec![0.0f32; n_r]);
        let (mut aw1, mut aw2) = (vec![0.0f32; n_w], vec![0.0f32; n_w]);
        let mut rng = SimpleRng::new(0xC28_00 + seed);
        let mut nrng = SimpleRng::new(0xC30_6 + seed);
        let (t1, mut lsum, mut lcount) = (Instant::now(), 0.0f32, 0usize);
        for step in 0..steps {
            let e = rng.below(n_train);
            let ep = &all[e];
            if ep.qs.is_empty() { continue; }
            let mut tape = Tape::new();
            let lr_leaves = store_r.lift_tape(&mut tape);
            let lw_leaves = store_w.lift_tape(&mut tape);
            let noise: Option<Vec<f32>> = router.as_ref().map(|rt| (0..ep.lines.len() * rt.slots).map(|_| gumbel(nrng.next_f32())).collect());
            let (mem, _) = build_mem(&mut tape, &lw_leaves, &w, router.as_ref(), ep, d, wticks, noise.as_deref());
            let mut seed_own = vec![0.0f32; if let Scorer::Soft { s, l, .. } = &mem.scorer { s * l } else { 0 }];
            let mut root: Option<modgrad_autograd::Var> = None;
            let mut seed_g: Vec<f32> = Vec::new();
            for q in &ep.qs {
                let k = if chain { 4 + rng.below(13) } else { 1 };
                let force = if chain { Force::Gold(q.hop1) } else { Force::Own };
                let (atts, zs, cn) = ticks(&mut tape, &lr_leaves, &b, q, &mem, k, d, force);
                let all_att = tape.vcat(&atts);
                let n_att = tape.vals[all_att.0].data.len();
                let flat = tape.reshape(all_att, 1, n_att);
                let (r, settle) = if k > 1 {
                    let st = settle_penalty(&mut tape, &zs[k - 2], &zs[k - 1], 1.0);
                    (tape.hcat(flat, st), true)
                } else { (flat, false) };
                let a = tape.vals[all_att.0].data.clone();
                let m = a.len() / (k * cn);
                let target = |t: usize| if chain && t == 0 { q.hop1 } else { q.hop2 };
                let per: Vec<(Vec<f32>, f32)> = (0..k).map(|t| {
                    let s = mem.scorer.scores(&a[t * m * cn..(t + 1) * m * cn], q.n, cn);
                    let z: f32 = s.iter().sum::<f32>().max(1e-12);
                    let l = -(s[target(t)] / z).max(1e-9).ln();
                    (s, l)
                }).collect();
                let weights: Vec<(usize, f32)> = if chain {
                    let ta = (1..k).min_by(|&x, &y| per[x].1.total_cmp(&per[y].1)).unwrap();
                    let tb = (1..k).max_by(|&x, &y| certainty(&per[x].0).total_cmp(&certainty(&per[y].0))).unwrap();
                    vec![(0, 0.5), (ta, 0.25), (tb, 0.25)]
                } else { vec![(0, 1.0)] };
                let base = seed_g.len();
                seed_g.resize(base + a.len() + settle as usize, 0.0);
                if settle { seed_g[base + a.len()] = 1.0; }
                for &(t, wt) in &weights {
                    lsum += wt * per[t].1;
                    let at = base + t * m * cn;
                    let att = &a[t * m * cn..(t + 1) * m * cn];
                    match &mem.scorer {
                        Scorer::Spans(_) => pointer_seed(&mut seed_g[at..at + m * cn], &per[t].0, &mem.scorer.spans(q.n), cn, target(t), wt),
                        Scorer::Soft { own, s, l, b: rb } => soft_seed(&mut seed_g[at..at + m * cn], &mut seed_own, att, cn, q.n, own, *s, *l, *rb, target(t), wt),
                    }
                }
                lcount += 1;
                root = Some(match root { None => r, Some(acc) => tape.hcat(acc, r) });
            }
            // Routed: the ownership is a root too, seeded with ∂L/∂own.
            let mut root = root.unwrap();
            if let Some(own) = mem.own {
                let n = tape.vals[own.0].data.len();
                let fo = tape.reshape(own, 1, n);
                root = tape.hcat(root, fo);
                seed_g.extend_from_slice(&seed_own);
            }
            let grads = tape.backward_seeded(root, &seed_g);
            let (bc1, bc2) = adam_bias_correction(0.9, 0.999, (step + 1) as u32);
            let gr = store_r.collect_grads(&grads, &lr_leaves);
            adamw_update(&mut store_r.data, &gr, &mut ar1, &mut ar2, lr, 0.9, 0.999, 1e-8, 0.0, bc1, bc2, 1.0);
            let gw = store_w.collect_grads(&grads, &lw_leaves);
            adamw_update(&mut store_w.data, &gw, &mut aw1, &mut aw2, lr, 0.9, 0.999, 1e-8, 0.0, bc1, bc2, 1.0);
            if (step + 1) % 250 == 0 {
                eprintln!("{arm} step {}: loss {:.3} | {:.3}s/step", step + 1, lsum / lcount as f32, t1.elapsed().as_secs_f32() / (step + 1) as f32);
                println!("{arm} step {}: loss {:.3}", step + 1, lsum / lcount as f32);
                lsum = 0.0;
                lcount = 0;
            }
        }

        // Test: each episode written once, then its questions.
        if let Some(rt) = &router {
            println!("{arm:5} learned Δ {:.3}, |w_a| {:.3}", store_w.slice(rt.delta)[0],
                store_w.slice(rt.wa).iter().map(|x| x * x).sum::<f32>().sqrt());
        }
        let mut ea = Eager;
        let p = store_r.lift(&mut ea);
        let pw = store_w.lift(&mut ea);
        let mut perq = Vec::new();
        let lim = env("C30_TEST_LIMIT", i64::MAX) as usize;
        for (group, lo, hi) in [("orig", n_train, n_train + 16), ("new", n_train + 16, all.len())] {
            let hi = hi.min(lo.saturating_add(lim));
            let kinds = ["own", "hard-own", "gold", "blank"];
            let mut hits = vec![vec![0usize; ks.len()]; kinds.len()];
            let (mut fwd_hits, mut fwd_n) = (vec![vec![0usize; ks.len()]; kinds.len()], 0usize);
            let (mut nq, mut h1) = (0usize, 0usize);
            // Write shape: slots written, lines (own > 0.1) per written
            // slot, top line's own per written slot, top slot's share of r.
            let (mut sw, mut lps, mut topown, mut nws, mut topr, mut nl, mut neps) = (0usize, 0usize, 0.0f32, 0usize, 0.0f32, 0usize, 0usize);
            for e in lo..hi {
                let ep = &all[e];
                let (mem, routes) = build_mem(&mut ea, &pw, &w, router.as_ref(), ep, d, wticks, None);
                if let (Scorer::Soft { own, s, l, .. }, Some(routes)) = (&mem.scorer, routes) {
                    neps += 1;
                    for j in 0..*s {
                        let col = &own[j * l..(j + 1) * l];
                        let written = routes.iter().any(|r| r[j] != 0.0);
                        if !written { continue; }
                        sw += 1;
                        nws += 1;
                        lps += col.iter().filter(|&&x| x > 0.1).count();
                        topown += col.iter().cloned().fold(0.0, f32::max);
                    }
                    for r in &routes {
                        let tot: f32 = r.iter().sum();
                        topr += r.iter().cloned().fold(0.0, f32::max) / tot.max(1e-12);
                        nl += 1;
                    }
                }
                for (qi, q) in ep.qs.iter().enumerate() {
                    let (atts, _, cn) = ticks(&mut ea, &p, &b, q, &mem, 16, d, Force::Own);
                    let top = |atts: &[Tensor], kk: usize| argsort(&mem.scorer.scores(&atts[kk - 1].data, q.n, cn))[0];
                    let t1 = top(&atts, 1);
                    h1 += (t1 == q.hop1) as usize;
                    let fwd = q.hop1 < q.hop2;
                    nq += 1;
                    fwd_n += fwd as usize;
                    let mut row = serde_json::json!({"group": group, "e": e, "q": qi, "hop1": q.hop1, "hop2": q.hop2, "tick1": t1});
                    for (kj, kind) in kinds.iter().enumerate() {
                        let a = match *kind {
                            "own" => atts.clone(),
                            "hard-own" => ticks(&mut ea, &p, &b, q, &mem, 16, d, Force::Gold(t1)).0,
                            "gold" => ticks(&mut ea, &p, &b, q, &mem, 16, d, Force::Gold(q.hop1)).0,
                            _ => ticks(&mut ea, &p, &b, q, &mem, 16, d, Force::Blank).0,
                        };
                        let hv: Vec<bool> = ks.iter().map(|&kk| top(&a, kk) == q.hop2).collect();
                        for (ki, &h) in hv.iter().enumerate() {
                            hits[kj][ki] += h as usize;
                            if fwd { fwd_hits[kj][ki] += h as usize; }
                        }
                        row[*kind] = serde_json::json!(hv);
                    }
                    perq.push(row);
                }
            }
            let pc = |x: usize, n: usize| 100.0 * x as f32 / n.max(1) as f32;
            println!("{arm:5} [{group}] {nq} questions, tick 1 hop1 @1 {:5.1}", pc(h1, nq));
            if neps > 0 {
                println!("{arm:5} [{group}] write: {:.1} slots written / episode, {:.2} lines (own > 0.1) per written slot, top line's own {:.2}, top slot's share of r {:.2}",
                    sw as f32 / neps as f32, lps as f32 / nws.max(1) as f32, topown / nws.max(1) as f32, topr / nl.max(1) as f32);
            }
            for (kj, kind) in kinds.iter().enumerate() {
                let fmt = |h: &[usize], n: usize| ks.iter().zip(h).map(|(kk, &x)| format!("K{kk} {:.1}", pc(x, n))).collect::<Vec<_>>().join("  ");
                println!("{arm:5} [{group}] {kind:8} hop2 @1: {}", fmt(&hits[kj], nq));
                println!("{arm:5} [{group}] {kind:8} hop2 @1 (hop1 first, {fwd_n}): {}", fmt(&fwd_hits[kj], fwd_n));
            }
        }
        if let Ok(dir) = std::env::var("C30_DUMP") {
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(format!("{dir}/{store_s}_{arm}_seed{seed}.jsonl"), perq.iter().map(|v| format!("{v}\n")).collect::<String>()).unwrap();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use modgrad_lm_memory_bench::pointer::pointer_loss;
    use modgrad_memory::routed_slots::RoutedSlotMemory;

    fn att(m: usize, c: usize) -> Vec<f32> { (0..m * c).map(|i| 0.05 + ((i * 7 % 11) as f32) * 0.03).collect() }

    /// `soft_seed` is the gradient of the loss it claims, w.r.t. every
    /// attention entry and every ownership entry, by central differences;
    /// the question's rows get no gradient.
    #[test]
    fn soft_seed_matches_finite_differences() {
        let (m, off, s, l, b) = (3usize, 2usize, 3usize, 4usize, 2usize);
        let c = off + s * b;
        let a = att(m, c);
        let own: Vec<f32> = (0..s * l).map(|i| 0.1 + ((i * 5 % 7) as f32) * 0.1).collect();
        let (target, w) = (2usize, 0.7f32);
        let loss = |a: &[f32], own: &[f32]| w * pointer_loss(&soft_scores(a, c, off, own, s, l, b), target);
        let (mut sa, mut so) = (vec![0.0f32; m * c], vec![0.0f32; s * l]);
        soft_seed(&mut sa, &mut so, &a, c, off, &own, s, l, b, target, w);
        let eps = 1e-3f32;
        for i in 0..a.len() {
            let (mut p, mut q) = (a.clone(), a.clone());
            p[i] += eps;
            q[i] -= eps;
            let fd = (loss(&p, &own) - loss(&q, &own)) / (2.0 * eps);
            assert!((fd - sa[i]).abs() < 1e-3 * (1.0 + fd.abs()), "att[{i}]: seed {} fd {fd}", sa[i]);
        }
        for i in 0..own.len() {
            let (mut p, mut q) = (own.clone(), own.clone());
            p[i] += eps;
            q[i] -= eps;
            let fd = (loss(&a, &p) - loss(&a, &q)) / (2.0 * eps);
            assert!((fd - so[i]).abs() < 1e-3 * (1.0 + fd.abs()), "own[{i}]: seed {} fd {fd}", so[i]);
        }
        assert!((0..m).all(|h| sa[h * c..h * c + off].iter().all(|&g| g == 0.0)));
    }

    /// With one line per slot (own the identity), soft scoring, its seed and
    /// the gold read are C28's span scoring exactly.
    #[test]
    fn indicator_ownership_is_span_scoring() {
        let (m, off, l, b) = (4usize, 3usize, 5usize, 4usize);
        let c = off + l * b;
        let a = att(m, c);
        let own: Vec<f32> = (0..l * l).map(|i| if i / l == i % l { 1.0 } else { 0.0 }).collect();
        let soft = Scorer::Soft { own: own.clone(), s: l, l, b };
        let spans = Scorer::Spans(vec![b; l]);
        for (x, y) in soft.scores(&a, off, c).iter().zip(spans.scores(&a, off, c)) { assert!((x - y).abs() < 1e-6); }
        for i in 0..l { assert_eq!(soft.gold(i, off, c), spans.gold(i, off, c)); }
        let (mut sa, mut so, mut sp) = (vec![0.0f32; m * c], vec![0.0f32; l * l], vec![0.0f32; m * c]);
        soft_seed(&mut sa, &mut so, &a, c, off, &own, l, l, b, 1, 0.5);
        pointer_seed(&mut sp, &spans.scores(&a, off, c), &spans.spans(off), c, 1, 0.5);
        for (x, y) in sa.iter().zip(&sp) { assert!((x - y).abs() < 1e-5, "{x} vs {y}"); }
    }

    fn router_store(d: usize, s: usize, k: usize) -> (ParamStore, Router) {
        let mut st = ParamStore::new();
        let rt = Router::build(&mut st, d, s, k, &mut SimpleRng::new(7));
        // Spread the router's scores so ±EPS never flips a top-K choice.
        for (i, x) in st.slice_mut(rt.wr).iter_mut().enumerate() { *x = ((i * i * 31 + 7 * i + 3) % 23) as f32 * 0.1 - 1.1; }
        for (i, x) in st.slice_mut(rt.wa).iter_mut().enumerate() { *x = ((i * 3 % 5) as f32 - 2.0) * 0.3; }
        st.slice_mut(rt.delta)[0] = 0.4;
        (st, rt)
    }

    fn entries(l: usize, b: usize, d: usize) -> Vec<Tensor> {
        (0..l).map(|j| Tensor::from_slice(&(0..b * d).map(|i| (((i + 3 * j) * 5 % 9) as f32 - 4.0) * 0.25).collect::<Vec<_>>(), b, d)).collect()
    }

    /// The closed-form write (slot = Σ_j C[s, j] E_j) is the Raven value
    /// recurrence: with one-row entries and an identity value map it equals
    /// `RoutedSlotMemory::record`'s slot values.
    #[test]
    fn routed_write_matches_routed_slots() {
        let (d, s, k, l) = (4usize, 5usize, 2usize, 6usize);
        let (st, rt) = router_store(d, s, k);
        let es = entries(l, 1, d);
        let mut ea = Eager;
        let p = st.lift(&mut ea);
        let noise: Vec<f32> = (0..l * s).map(|i| gumbel(((i * 7 % 13) as f32 + 0.5) / 13.0)).collect();
        let out = rt.write(&mut ea, &p, &es, Some(&noise));
        let mut mem = RoutedSlotMemory::new_seeded(d, d, s, k);
        mem.wr = st.slice(rt.wr).to_vec();
        mem.wa = st.slice(rt.wa).to_vec();
        mem.delta = st.slice(rt.delta)[0];
        mem.wv = (0..d * d).map(|i| if i / d == i % d { 1.0 } else { 0.0 }).collect();
        let xs: Vec<f32> = es.iter().flat_map(|e| e.data.iter().copied()).collect();
        let mut tape = Tape::new();
        let rec = mem.record(&mut tape, &xs, l, Some(&noise));
        assert_eq!(out.routes, rec.routes);
        let want = &tape.val(rec.values).data;
        assert!(out.routes.iter().all(|r| r.iter().filter(|&&x| x != 0.0).count() == k));
        for (x, y) in out.rows.data.iter().zip(want) { assert!((x - y).abs() < 1e-5, "slot value {x} vs {y}"); }
        // Every written slot's ownership sums to 1 over lines.
        for j in 0..s {
            let col: f32 = out.own.data[j * l..(j + 1) * l].iter().sum();
            let written = out.routes.iter().any(|r| r[j] != 0.0);
            assert!(!written || (col - 1.0).abs() < 1e-4, "slot {j}: own sums to {col}");
        }
    }

    /// End to end through the tape: seeding the ownership with `soft_seed`'s
    /// ∂L/∂own gives the router, decay and Δ the gradient of the loss, by
    /// central differences on the forward write.
    #[test]
    fn router_gradient_matches_finite_differences() {
        let (d, s, k, l, b, m, off) = (4usize, 4usize, 2usize, 5usize, 2usize, 3usize, 2usize);
        let c = off + s * b;
        let (st, rt) = router_store(d, s, k);
        let es = entries(l, b, d);
        let a = att(m, c);
        let (target, w) = (3usize, 1.0f32);
        // Loss and the top-K selections (piecewise constant: FD is only
        // valid where ±EPS leaves them alone).
        let loss = |st: &ParamStore| {
            let mut ea = Eager;
            let p = st.lift(&mut ea);
            let out = rt.write(&mut ea, &p, &es, None);
            let sel: Vec<Vec<bool>> = out.routes.iter().map(|r| r.iter().map(|&x| x != 0.0).collect()).collect();
            (w * pointer_loss(&soft_scores(&a, c, off, &out.own.data, s, l, b), target), sel)
        };
        let sel0 = loss(&st).1;
        let mut tape = Tape::new();
        let leaves = st.lift_tape(&mut tape);
        let ev: Vec<_> = es.iter().map(|e| tape.constant(e.clone())).collect();
        let out = rt.write(&mut tape, &leaves, &ev, None);
        let own = tape.vals[out.own.0].data.clone();
        let (mut sa, mut so) = (vec![0.0f32; m * c], vec![0.0f32; s * l]);
        soft_seed(&mut sa, &mut so, &a, c, off, &own, s, l, b, target, w);
        let root = tape.reshape(out.own, 1, s * l);
        let grads = tape.backward_seeded(root, &so);
        let g = st.collect_grads(&grads, &leaves);
        let eps = 1e-3f32;
        let (mut checked, mut flipped) = (0, 0);
        for i in 0..st.data.len() {
            let (mut sp, mut sm) = (st.clone(), st.clone());
            sp.data[i] += eps;
            sm.data[i] -= eps;
            let ((lp, selp), (lm, selm)) = (loss(&sp), loss(&sm));
            if selp != sel0 || selm != sel0 { flipped += 1; continue; }
            let fd = (lp - lm) / (2.0 * eps);
            let abs = (fd - g[i]).abs();
            assert!(abs < 2e-3 * (1.0 + fd.abs()), "param {i}: analytic {} fd {fd}", g[i]);
            checked += (fd.abs() > 1e-3) as usize;
        }
        assert!(flipped <= st.data.len() / 10, "{flipped} parameters flip a top-K choice under ±EPS");
        assert!(checked > st.data.len() / 3, "too few parameters move the loss ({checked})");
    }
}
