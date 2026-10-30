//! C28: the brain writes its own episodic store, and answers from it.
//!
//! Through C25 the reader's percept was [question rows; the episode's raw
//! line rows]: the brain retrieved from a store it was handed. Here a
//! writer brain reads the episode first, with no question anywhere in its
//! percept, and writes one entry per line (`Brain::chunk`: `slots` rows,
//! each the pointer's blend of the line's rows plus a learned readout of
//! the writer's sync, zero at init). At question time the raw rows are
//! gone: the reader's percept is [question rows; the written entries], and
//! it is scored exactly as C25 scores (which line's span the pointer
//! picks). Writer and reader train together through the reader's loss.
//!
//! Stores (C28_STORE):
//!   raw     the line rows themselves (C25 oP; the control).
//!   iso     each line written alone, the writer's state fresh per line.
//!   seq     lines written in episode order, the writer's state carried:
//!           entry i is written after lines 1..i, so a binding of hop 1 to
//!           hop 2 can form at write time.
//!   frozen  seq with the writer never trained (untrained pooling).
//!   ctx     (C28b) each line written with the entries already written in
//!           its percept, [line rows; entries 1..i−1], the writer's state
//!           fresh per line: the pointer can copy an earlier line's rows
//!           into this entry.
//! Readers (C28_ARMS): K1 (one tick, hop 2 at tick 1) and CHAIN, both with
//! C25 oP's recipe fixed here: the question read for 2 ticks first, the
//! read fed forward through its own projection; CHAIN trained with the gold
//! hop-1 entry fed, tick 1 on hop 1 (weight 0.5), the rest split between
//! the lowest-loss and the most certain of ticks 2..k, on hop 2.
//! One episode per step (all 8 questions, one backward), so the writer
//! writes each episode once per step; 7500 steps = C25o's 60000 question
//! exposures.
//!
//! PRE-REGISTERED C28a (2026-10-29, before running): seeds 0 and 1, the
//! [new] 512 held-out questions (C25o's), two-seed means. Primary: CHAIN
//! hard-own at K2 (tick 1's own top entry fed from tick 2), the K1 arm at
//! K1; no K picked on the test set.
//! - STORE WRITES if iso CHAIN hard-own ≥ raw CHAIN hard-own − 3.
//! - THINKING BINDS if seq's K1 arm ≥ raw's K1 arm + 5: a one-tick reader
//!   answering hop 2 because the chaining happened when the memory was
//!   written. Reported split by order (hop 1 before hop 2, ~72%), where a
//!   forward write can bind.
//! - TRAINING THE WRITE MATTERS if seq CHAIN hard-own ≥ frozen's + 3.
//! - Also: seq CHAIN vs raw, own-loop and gold-fed hop 2 at every K, tick-1
//!   hop 1, the [orig] 128.
//! - Predictions: iso ≈ raw − 2 (YES); seq K1 ≈ raw K1 + 2 (NO); seq vs
//!   frozen +6 (YES).
//! - Scope: memory within one episode, written once and read back; not
//!   cross-context persistence (identity/time/place across sessions).
//! Smoke (250 steps, 4 threads): 0.11 s/step K1, 0.29–0.31 s/step CHAIN;
//! about 1–1.5 hours per store and seed on bkk07 build-node-07, 8 runs in
//! two lanes. raw here is not C25o oP: one episode per step, 7500 steps.
//!
//! RESULT C28a (2026-10-30; result_c28a_*, dump_c28a; bkk07; raw seed 1
//! rerun alone after the first was OOM-killed sharing 16 GB): STORE WRITES
//! YES, THINKING BINDS NO, TRAINING THE WRITE MATTERS YES. [new] 512,
//! seeds 0 / 1 → mean.
//!   K1 arm at K1: raw 66.4 / 66.2 → 66.3; iso 73.0 / 72.5 → 72.8; seq
//!     70.9 / 68.9 → 69.9; frozen 62.7 / 62.3 → 62.5.
//!   CHAIN hard-own at K2: raw 51.4 / 58.0 → 54.7; iso 59.6 / 57.6 → 58.6;
//!     seq 57.6 / 64.6 → 61.1; frozen 51.2 / 59.0 → 55.1.
//!   Hop-1-first (359), K1 arm: raw 70.2 / 69.9 → 70.1; iso 76.6 / 76.3 →
//!     76.5; seq 73.5 / 72.1 → 72.8.
//!   [orig] 128, K1 arm: raw 71.1 / 65.6, iso 74.2 / 75.0, seq 70.3 / 70.3.
//! The brain's own write is a better store than the raw rows: iso's K1
//! reader +6.5 over raw, its CHAIN +3.9, and an untrained writer is worse
//! than raw (−3.8). Carrying state across lines does not bind: seq is
//! +3.6 over raw (bar +5) and below iso everywhere on the one-tick reader,
//! hop-1-first questions included. What the write adds is a cleaner entry,
//! not a link between lines. My predictions: iso −2 (it was +3.9), seq K1
//! NO right, seq vs frozen +6 right.
//!
//! PRE-REGISTERED C28b (2026-10-30, before running; C28a's raw seed 1 still
//! rerunning, its other seven runs seen): in C28a the trained write beat
//! the raw rows (K1 reader iso 72.8, seq 69.9, raw seed 0 66.4) but seq did
//! not beat iso, not even when hop 1 comes first: an entry was only its own
//! line's rows plus a small learned readout, so nothing let a later line's
//! entry take in an earlier line. C28b: store ctx, seeds 0 and 1, against
//! C28a's iso (same code path otherwise), [new] 512, two-seed means.
//! - BINDS if ctx's K1 arm on hop-1-first questions (359) ≥ iso's + 5, and
//!   that gain exceeds the gain on hop-2-first questions (153; a forward
//!   write cannot bind those) by ≥ 3.
//! - STILL WRITES if ctx CHAIN hard-own at K2 ≥ iso's − 3.
//! - Predictions: hop-1-first +3 (NO), order gap +3 (borderline), STILL
//!   WRITES YES.
//!
//! RESULT C28b (2026-10-30; result_c28b_ctx_*, dump_c28b; bkk07): BINDS NO,
//! STILL WRITES NO. [new] 512, seeds 0 / 1 → mean; hop-2-first is the full
//! score less the hop-1-first subset.
//!   K1 arm, hop-1-first: ctx 75.8 / 72.7 → 74.3 (iso 76.5): −2.2.
//!   K1 arm, hop-2-first: ctx 60.1 / 59.7 → 59.9 (iso 64.1): −4.2.
//!   Order gap +2.0 (bar ≥ 3, and the forward gain is negative).
//!   K1 arm, all: ctx 71.1 / 68.8 → 70.0 (iso 72.8).
//!   CHAIN hard-own at K2: ctx 57.2 / 49.6 → 53.4 (iso 58.6): −5.2. At K4
//!     (not registered) ctx 67.9, iso 68.2.
//! Letting the writer copy earlier entries into the current one makes the
//! store worse, less on questions whose hop 1 comes first than on the
//! rest: a hint of direction (+2) under an overall cost. The pointer's
//! blend now spends weight on other lines' rows, which blurs the entry the
//! reader must match. My predictions: forward +3 (it was −2.2), order gap
//! +3 (+2.0), STILL WRITES YES (NO).
//!
//! PRE-REGISTERED C28c (2026-10-30, before running; nothing of C28b seen):
//! seeds 2 and 3 of every store (raw, iso, seq, frozen, ctx), because C25p
//! showed two seeds can carry a +5 that a second pair reverses. The C28a
//! and C28b bars stay as registered on seeds 0 and 1; C28c reports each
//! bar's four-seed mean and how many of the four seeds clear it alone.
//! A bar HOLDS only if its four-seed mean clears it and ≥ 3 of 4 seeds
//! do. Same binary as C28b; bkk07 build-node-07 widened to 64 cores and
//! 128 GB (CPU weight 10), watchdog pausing at Tctl ≥ 85 °C.
//!
//! PRE-REGISTERED C28d (2026-10-30, before running; nothing of C28b/c
//! seen): does thinking longer while writing make a better memory? Writer
//! ticks C28_WTICKS ∈ {1, 4, 8} for iso and ctx, seeds 0 and 1, against
//! C28a/b's 2; [new] 512, two-seed means.
//! - MORE WRITE TICKS HELP if iso's K1 arm at 4 ticks ≥ at 1 tick + 3 (and
//!   likewise reported for ctx and for CHAIN hard-own at K2).
//! - Reported: each store's curve over 1, 2, 4, 8 ticks.
//! - Prediction: flat within ±2 (NO); a rise, if any, saturating by 4.
//!
//! PRE-REGISTERED C28e (2026-10-30, before running; nothing of C28c/d
//! seen): inhibition of return in the reader (C28_INHIBIT=1, λ learned,
//! zero at init, its own RNG so the writer's init is C28a's). CHAIN only,
//! stores iso and raw, seeds 0 and 1, against C28a's CHAIN on the same
//! store and seeds, [new] 512, two-seed means, fixed K4.
//! - INHIBITION HELPS if iso's CHAIN hard-own at K4 ≥ C28a iso's (68.2) + 3,
//!   and likewise reported for raw (C28a 62.0) and for own-loop hop 2.
//! - Prediction: +2 (NO): on C25's real lines the loop already lets go by
//!   K4 (hard-own peaks there), unlike C27's synthetic world.
//! - Amended before any C28e result (2026-10-30, seeds 0/1 at ~step 3000):
//!   seeds 2 and 3 too, against C28c's seeds 2 and 3 of the same store;
//!   the bar HOLDS only if its four-seed mean clears it and ≥ 3 of 4 seeds
//!   do (C28c's rule). Bar unchanged: + 3 at K4 over the no-inhibition run.
//!
//! PRE-REGISTERED C28f (2026-10-30, before running): does thinking about
//! the question before looking at the store help? C28_QTICKS question-only
//! ticks (the reader's state carried, those reads unused) before the ticks
//! over [question; entries]; every run so far used 2 (C25d's pre-read,
//! never ablated since). Store iso, arms K1 and CHAIN, QTICKS 0 and 8,
//! seeds 0–3, [new] 512, against the four C28a/c iso runs (QTICKS 2, same
//! binary path). Differences on the same seed; a bar HOLDS only if the
//! four-seed mean clears it and ≥ 3 of 4 seeds do.
//! - PRE-THINKING HELPS if the K1 arm at 2 ≥ at 0 + 3 (also reported:
//!   CHAIN hard-own at K4, tick-1 hop 1).
//! - MORE PRE-THINKING HELPS if the K1 arm at 8 ≥ at 2 + 3.
//! - Prediction: 0 → −3 on the K1 arm (HELPS NO, borderline; C25d's +5.8
//!   was two noisy seeds on another setup), 8 → ±1 (NO).
//!
//! RESULT C28c (2026-10-30; result_c28c_*; bkk07): C28a's verdicts survive
//! four seeds, C28b's stay failed. [new] 512, seeds 0 / 1 / 2 / 3 → mean
//! of the differences; "n/4" = seeds clearing the bar alone.
//!   STORE WRITES (iso − raw, CHAIN hard-own K2 ≥ −3): +8.2 / −0.4 / +6.7 /
//!     +1.4 → +4.0, 4/4: HOLDS.
//!   THINKING BINDS (seq − raw, K1 arm ≥ +5): +4.5 / +2.7 / +4.1 / −4.3 →
//!     +1.7, 0/4: FAILS.
//!   TRAINING THE WRITE MATTERS (seq − frozen, CHAIN K2 ≥ +3): +6.4 / +5.6
//!     / +0.9 / +7.2 → +5.0, 3/4: HOLDS.
//!   C28b BINDS (ctx − iso, K1 hop-1-first ≥ +5): −0.8 / −3.6 / +0.9 /
//!     −2.3 → −1.4, 0/4: FAILS. Order gap (≥ +3): +3.7 / +0.3 / −1.7 /
//!     +5.7 → +2.0, 2/4: FAILS.
//!   C28b STILL WRITES (ctx − iso, CHAIN K2 ≥ −3): −2.4 / −8.0 / −2.8 /
//!     −8.8 → −5.5, 2/4: FAILS.
//!   Not registered: iso − raw on the K1 arm +6.6 / +6.3 / +5.1 / −1.1 →
//!     +4.2 (3/4 positive); on CHAIN hard-own K4 +4.0 / +8.4 / +10.0 /
//!     +10.7 → +8.3 (4/4). Four-seed means: K1 arm raw 66.9, iso 71.1, seq
//!     68.6, frozen 64.0, ctx 69.0; CHAIN K4 raw 59.0, iso 67.3, seq 67.2,
//!     frozen 61.1, ctx 66.7.
//! The trained write is the one stable gain: at the reader's best K it is
//! +8 over the raw rows on every seed. Nothing that would bind lines at
//! write time (seq's carried state, ctx's copied entries) beats writing
//! each line alone.
//!
//! RESULT C28d (2026-10-30; result_c28d_*; bkk07; 8 ticks still running):
//! MORE WRITE TICKS HELP NO. [new] 512, seeds 0 / 1 → mean; 2 ticks is
//! C28a/b's run.
//!   iso K1 arm: 1 tick 70.5 / 74.0 → 72.2; 2: 72.8; 4: 73.6 / 70.9 →
//!     72.2. 4 − 1 = 0.0 (bar +3).
//!   ctx K1 arm: 1: 70.3; 2: 69.9; 4: 70.8.
//!   CHAIN hard-own K2, iso: 63.2 / 58.6 / 63.5; ctx: 60.2 / 53.4 / 63.1.
//!     K4, iso: 66.7 / 68.2 / 69.2; ctx: 67.1 / 67.8 / 68.6.
//! Flat, as predicted: a line's entry is as good after one writer tick as
//! after four. The CHAIN K2 dip at 2 ticks (iso 59.0 over all four C28c
//! seeds) is not a trend in ticks; at K4 the curve rises +2.5 from 1 to 4
//! ticks for iso, under the bar's size and not registered.

use std::time::Instant;

use modgrad_autograd::{Eager, Ops, Tape, Tensor};
use modgrad_compute::neuron::SimpleRng;
use modgrad_ctm::cmm::ctm::settle_penalty;
use modgrad_ctm::cmm::{CmmConfig, CmmMemory, CtmCoreConfig, ParamStore};
use modgrad_lm_memory::brain::{Brain, BrainConfig};
use modgrad_lm_memory_bench::pointer::{argsort, cand_scores, certainty, pointer_seed, top};
use modgrad_traits::optim::{adam_bias_correction, adamw_update};

struct Line { rows: Vec<f32>, n: usize }
struct Q { rows: Vec<f32>, n: usize, hop1: usize, hop2: usize }
struct Ep { lines: Vec<Line>, qs: Vec<Q> }
type Raw = Vec<(Vec<(String, Vec<f32>, usize)>, Vec<(String, Vec<f32>, usize, usize, usize)>)>;

/// C25's bincode cache of the episodes' block-22 rows.
fn load(cache: &str) -> Vec<Ep> {
    let raw: Raw = bincode::deserialize(&std::fs::read(cache).expect("read cache")).expect("decode cache");
    raw.into_iter().map(|(ls, qs)| Ep {
        lines: ls.into_iter().map(|(_, rows, n)| Line { rows, n }).collect(),
        qs: qs.into_iter().map(|(_, rows, n, hop1, hop2)| Q { rows, n, hop1, hop2 }).collect(),
    }).collect()
}

#[derive(Clone, Copy, PartialEq)]
enum Store { Raw, Iso, Seq, Frozen, Ctx }

/// The episode's store: one entry per line, `[rows × d]` each.
fn write<O: Ops>(o: &mut O, pw: &[O::Val], w: &Brain<CmmMemory>, ep: &Ep, d: usize, wticks: usize, store: Store) -> Vec<O::Val> {
    if store == Store::Raw {
        return ep.lines.iter().map(|l| o.constant(Tensor::from_slice(&l.rows, l.n, d))).collect();
    }
    let mut st = w.init(o, pw, 1);
    let mut out: Vec<O::Val> = Vec::with_capacity(ep.lines.len());
    for l in &ep.lines {
        if matches!(store, Store::Iso | Store::Ctx) { st = w.init(o, pw, 1); }
        // The writer's percept is the line's rows (no question) and, for
        // ctx, the entries already written: [line rows; entries 1..i−1],
        // so the pointer can blend an earlier line's rows into this entry.
        assert_eq!(l.rows.len(), l.n * d);
        let line = o.constant(Tensor::from_slice(&l.rows, l.n, d));
        let (x, c) = if store == Store::Ctx && !out.is_empty() {
            let mut parts = vec![line];
            parts.extend(out.iter().cloned());
            let c = l.n + out.iter().map(|e| o.shape(e).0).sum::<usize>();
            (o.vcat(&parts), c)
        } else { (line, l.n) };
        out.push(w.chunk(o, pw, &mut st, &x, 1, c, wticks));
    }
    out
}

static QTICKS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();

enum Force { Own, Blank, Gold(usize) }

/// The reader's K ticks over [question rows; entries], C25 oP's loop: the
/// question read for 2 ticks first, each tick's read fed to the next.
/// Returns each tick's pointer attention and z, and the entries' row spans.
fn ticks<O: Ops>(o: &mut O, p: &[O::Val], b: &Brain<CmmMemory>, q: &Q, entries: &[O::Val], k: usize, d: usize, force: Force)
                 -> (Vec<O::Val>, Vec<O::Val>, Vec<(usize, usize)>, usize) {
    let mut parts = vec![o.constant(Tensor::from_slice(&q.rows, q.n, d))];
    let mut spans = Vec::with_capacity(entries.len());
    let mut c = q.n;
    for e in entries {
        let r = o.shape(e).0;
        spans.push((c, c + r));
        c += r;
        parts.push(e.clone());
    }
    let x = o.vcat(&parts);
    let mut st = b.init(o, p, 1);
    let xq = o.constant(Tensor::from_slice(&q.rows, q.n, d));
    // C28f: C28_QTICKS question-only ticks before the store (default 2, C25 oP's).
    let qt = *QTICKS.get_or_init(|| std::env::var("C28_QTICKS").ok().and_then(|v| v.parse().ok()).unwrap_or(2));
    if qt > 0 { b.chunk_ticks(o, p, &mut st, &xq, 1, q.n, qt); }
    let force = match force {
        Force::Own => None,
        Force::Blank => Some(o.constant(Tensor::zeros(1, b.cfg.heads * b.cfg.d_head))),
        Force::Gold(i) => {
            let (lo, hi) = spans[i];
            let w: Vec<f32> = (0..c).map(|j| if j >= lo && j < hi { 1.0 / (hi - lo) as f32 } else { 0.0 }).collect();
            Some(b.read_with(o, p, &x, 1, c, &w))
        }
    };
    let (out, _) = b.chunk_ticks_swap(o, p, &mut st, &x, 1, c, k, true, force);
    let (atts, zs) = out.into_iter().unzip();
    (atts, zs, spans, c)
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
    let (steps, seed) = (env("C28_STEPS", 7500) as usize, env("C28_SEED", 0) as u64);
    let wticks = env("C28_WTICKS", 2) as usize;
    let store = match std::env::var("C28_STORE").unwrap_or_else(|_| "raw".into()).as_str() {
        "raw" => Store::Raw, "iso" => Store::Iso, "seq" => Store::Seq, "frozen" => Store::Frozen, "ctx" => Store::Ctx,
        s => panic!("C28_STORE: raw|iso|seq|frozen|ctx, got {s}"),
    };
    let store_s = std::env::var("C28_STORE").unwrap_or_else(|_| "raw".into());
    let lr = 3e-4f32;
    let t0 = Instant::now();
    // C25o's arrangement: C25's episodes and the extra set for training,
    // C25's last 16 ([orig]) and the extra set's last 64 ([new]) for test.
    let mut all = load(&std::env::var("C28_CACHE").expect("C28_CACHE"));
    let mut extra = load(&std::env::var("C28_EXTRA_CACHE").expect("C28_EXTRA_CACHE"));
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
    println!("C28 episodic write, store {store_s}, writer ticks {wticks}; {} episodes ({n_train} train, {n_dev} test); seed {seed}; read in {:.0}s",
        all.len(), t0.elapsed().as_secs_f32());

    let ks = [1usize, 2, 4, 8, 16];
    let arms_s = std::env::var("C28_ARMS").unwrap_or_else(|_| "K1,CHAIN".into());
    let mut record = String::new();
    for arm in arms_s.split(',').map(|x| x.trim()) {
        let chain = arm == "CHAIN";
        assert!(chain || arm == "K1", "C28_ARMS: K1, CHAIN");
        let mut rng = SimpleRng::new(0xC28 + seed);
        let mut store_r = ParamStore::new();
        let b = Brain::<CmmMemory>::build(brain_cfg(d), &CmmConfig { m_l: 8, blocks: 1, heads: 4, ..Default::default() }, &mut store_r, &mut rng)
            .with_feed_proj(&mut store_r, &mut rng);
        // C28e: inhibition of return in the reader's tick loop (C28_INHIBIT=1).
        let b = if std::env::var("C28_INHIBIT").is_ok() { b.with_return_inhibition(&mut store_r, &mut SimpleRng::new(0xC28E)) } else { b };
        let mut store_w = ParamStore::new();
        let w = Brain::<CmmMemory>::build(brain_cfg(d), &CmmConfig { m_l: 8, blocks: 1, heads: 4, ..Default::default() }, &mut store_w, &mut rng);
        let train_w = matches!(store, Store::Iso | Store::Seq | Store::Ctx);
        let (n_r, n_w) = (store_r.data.len(), store_w.data.len());
        let (mut ar1, mut ar2) = (vec![0.0f32; n_r], vec![0.0f32; n_r]);
        let (mut aw1, mut aw2) = (vec![0.0f32; n_w], vec![0.0f32; n_w]);
        let mut rng = SimpleRng::new(0xC28_00 + seed);
        let (t1, mut lsum, mut lcount) = (Instant::now(), 0.0f32, 0usize);
        for step in 0..steps {
            let e = rng.below(n_train);
            let ep = &all[e];
            if ep.qs.is_empty() { continue; }
            let mut tape = Tape::new();
            let lr_leaves = store_r.lift_tape(&mut tape);
            let lw_leaves = store_w.lift_tape(&mut tape);
            let entries = write(&mut tape, &lw_leaves, &w, ep, d, wticks, store);
            let mut root: Option<modgrad_autograd::Var> = None;
            let mut seed_g: Vec<f32> = Vec::new();
            for q in &ep.qs {
                let k = if chain { 4 + rng.below(13) } else { 1 };
                let force = if chain { Force::Gold(q.hop1) } else { Force::Own };
                let (atts, zs, spans, cn) = ticks(&mut tape, &lr_leaves, &b, q, &entries, k, d, force);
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
                    let s = cand_scores(&a[t * m * cn..(t + 1) * m * cn], &spans, cn);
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
                    pointer_seed(&mut seed_g[at..at + m * cn], &per[t].0, &spans, cn, target(t), wt);
                }
                lcount += 1;
                root = Some(match root { None => r, Some(acc) => tape.hcat(acc, r) });
            }
            let grads = tape.backward_seeded(root.unwrap(), &seed_g);
            let (bc1, bc2) = adam_bias_correction(0.9, 0.999, (step + 1) as u32);
            let gr = store_r.collect_grads(&grads, &lr_leaves);
            adamw_update(&mut store_r.data, &gr, &mut ar1, &mut ar2, lr, 0.9, 0.999, 1e-8, 0.0, bc1, bc2, 1.0);
            if train_w {
                let gw = store_w.collect_grads(&grads, &lw_leaves);
                adamw_update(&mut store_w.data, &gw, &mut aw1, &mut aw2, lr, 0.9, 0.999, 1e-8, 0.0, bc1, bc2, 1.0);
            }
            if (step + 1) % 250 == 0 {
                eprintln!("{arm} step {}: loss {:.3} | {:.3}s/step", step + 1, lsum / lcount as f32, t1.elapsed().as_secs_f32() / (step + 1) as f32);
                println!("{arm} step {}: loss {:.3}", step + 1, lsum / lcount as f32);
                lsum = 0.0;
                lcount = 0;
            }
        }

        // Test: each episode written once, then its questions.
        if let Some(e) = store_r.entries.iter().find(|e| e.name == "brain.ptr.inhibit") {
            println!("{arm:5} learned inhibition λ {:.3}", store_r.data[e.offset]);
        }
        let mut ea = Eager;
        let p = store_r.lift(&mut ea);
        let pw = store_w.lift(&mut ea);
        let mut perq = Vec::new();
        // C28_TEST_LIMIT: test episodes per group (smoke runs only).
        let lim = env("C28_TEST_LIMIT", i64::MAX) as usize;
        for (group, lo, hi) in [("orig", n_train, n_train + 16), ("new", n_train + 16, all.len())] {
            let hi = hi.min(lo.saturating_add(lim));
            let kinds = ["own", "hard-own", "gold", "blank"];
            let mut hits = vec![vec![0usize; ks.len()]; kinds.len()];
            let (mut fwd_hits, mut fwd_n) = (vec![vec![0usize; ks.len()]; kinds.len()], 0usize);
            let (mut nq, mut h1) = (0usize, 0usize);
            for e in lo..hi {
                let ep = &all[e];
                let entries = write(&mut ea, &pw, &w, ep, d, wticks, store);
                for (qi, q) in ep.qs.iter().enumerate() {
                    let (atts, _, spans, cn) = ticks(&mut ea, &p, &b, q, &entries, 16, d, Force::Own);
                    let top = |atts: &[Tensor], kk: usize| argsort(&cand_scores(&atts[kk - 1].data, &spans, cn))[0];
                    let t1 = top(&atts, 1);
                    h1 += (t1 == q.hop1) as usize;
                    let fwd = q.hop1 < q.hop2;
                    nq += 1;
                    fwd_n += fwd as usize;
                    let mut row = serde_json::json!({"group": group, "e": e, "q": qi, "hop1": q.hop1, "hop2": q.hop2, "tick1": t1});
                    for (kj, kind) in kinds.iter().enumerate() {
                        let a = match *kind {
                            "own" => atts.clone(),
                            "hard-own" => ticks(&mut ea, &p, &b, q, &entries, 16, d, Force::Gold(t1)).0,
                            "gold" => ticks(&mut ea, &p, &b, q, &entries, 16, d, Force::Gold(q.hop1)).0,
                            _ => ticks(&mut ea, &p, &b, q, &entries, 16, d, Force::Blank).0,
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
            for (kj, kind) in kinds.iter().enumerate() {
                let fmt = |h: &[usize], n: usize| ks.iter().zip(h).map(|(kk, &x)| format!("K{kk} {:.1}", pc(x, n))).collect::<Vec<_>>().join("  ");
                println!("{arm:5} [{group}] {kind:8} hop2 @1: {}", fmt(&hits[kj], nq));
                println!("{arm:5} [{group}] {kind:8} hop2 @1 (hop1 first, {fwd_n}): {}", fmt(&fwd_hits[kj], fwd_n));
            }
        }
        if let Ok(dir) = std::env::var("C28_DUMP") {
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(format!("{dir}/{store_s}_{arm}_seed{seed}.jsonl"), perq.iter().map(|v| format!("{v}\n")).collect::<String>()).unwrap();
        }
        // C28_RECORD=<path>: the reader's own-loop pointer, tick by tick, on
        // the first C28_RECORD_N (4) test episodes of each group, one JSON
        // line per question. After all scoring, Eager only: no printed
        // number or RNG draw moves.
        if let Ok(path) = std::env::var("C28_RECORD") {
            let n = env("C28_RECORD_N", 4) as usize;
            for (group, lo, hi) in [("orig", n_train, n_train + 16), ("new", n_train + 16, all.len())] {
                for e in lo..hi.min(lo + n) {
                    let ep = &all[e];
                    let entries = write(&mut ea, &pw, &w, ep, d, wticks, store);
                    for (qi, q) in ep.qs.iter().enumerate() {
                        let (atts, zs, spans, cn) = ticks(&mut ea, &p, &b, q, &entries, 16, d, Force::Own);
                        let sc: Vec<Vec<f32>> = atts.iter().map(|a| cand_scores(&a.data, &spans, cn)).collect();
                        record.push_str(&format!("{}\n", serde_json::json!({
                            "group": group, "episode": e - lo, "e": e, "q": qi, "hop1": q.hop1, "hop2": q.hop2,
                            "arm": arm, "store": store_s, "seed": seed, "k": atts.len(),
                            "scores": sc, "certainty": sc.iter().map(|s| certainty(s)).collect::<Vec<_>>(),
                            "top": sc.iter().map(|s| top(s)).collect::<Vec<_>>(),
                            "z_norm": zs.iter().map(|z| z.data.iter().map(|x| x * x).sum::<f32>().sqrt()).collect::<Vec<_>>(),
                        })));
                    }
                }
            }
            std::fs::write(&path, &record).unwrap();
        }
    }
}
