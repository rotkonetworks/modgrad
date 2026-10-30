//! C29: can writing bind two lines, in a world where only binding works?
//!
//! C28 wrote an episodic store from the brain's own ticks and found the
//! written store beat the raw rows, but carried state (seq) and copying
//! earlier entries (ctx) never beat writing each line alone (iso): on C25's
//! real lines the question shares meaning with the hop-2 line, so a
//! one-tick reader needs no binding. Here C27's world: the hop-2 line
//! shares no token with the question and is reached only through the
//! hop-1 line's name. C27: a one-tick reader over the raw lines is at
//! chance (9.7; 1/12 = 8.3).
//!
//! World and episodes are C27's (d 128, 12 lines of [name, attr, attr,
//! filler], each name in 2 lines, lines shuffled; question = [qword, the
//! hop-1 line's 2 attributes]; one question per episode, every step a
//! fresh episode, 512 held-out test questions). A writer brain (C28's
//! write, `Brain::chunk`, 4 slot rows per line, 2 ticks) writes the
//! episode's 12 lines in their order before the question; the reader (C27's
//! brain, one tick, loss on hop 2) reads [question; entries]. Stores
//! (C29_STORE): raw (the line rows), iso (each line alone), seq (writer
//! state carried in order), ctx (the writer's percept is [line; entries
//! already written], state fresh per line). Only seq and ctx can bind, and
//! only when the hop-1 line comes first (~50%): then the hop-2 line's
//! entry can take in the hop-1 line's attributes, which the question asks
//! for.
//!
//! PRE-REGISTERED C29 (2026-10-30, before running): seeds 0 and 1, 20000
//! steps, K1 reader hop 2 @1 on the 512, two-seed means, split by order
//! (hop 1 first / hop 2 first).
//! - CONTROL HOLDS if raw and iso hop 2 ≤ 12 on both orders.
//! - WRITING BINDS if ctx (or seq) hop 2 on hop-1-first ≥ 25 and ≥ iso's +
//!   15, while on hop-2-first it stays ≤ 15.
//! - Predictions: raw ≈ iso ≈ 9 (YES); ctx hop-1-first ≈ 20 (NO; the
//!   hop-1 entry holds the same attributes, a tie as C27c found); seq ≈ 10.
//!
//! RESULT C29 (2026-10-30; benchmarks/c29_synth_write/result_*; bkk07):
//! CONTROL HOLDS YES, WRITING BINDS NO. Hop 2 @1, hop-1-first / hop-2-first,
//! seeds 0 / 1 → mean (chance 8.3):
//!   raw 13.3 / 9.5 → 11.4 | 8.9 / 7.3 → 8.1;  iso 9.1 / 8.3 → 8.7 | 9.3 /
//!   7.3 → 8.3;  seq 9.5 / 8.0 → 8.8 | 9.3 / 7.7 → 8.5;  ctx 8.3 / 4.9 →
//!   6.6 | 6.9 / 6.5 → 6.7.
//!   Train loss 2.487–2.493 for every store at 20000 steps: ln 12 = 2.485,
//!   so the reader never moved off chance.
//! No store binds, and nothing was learned at all: the reader's hop-2 loss
//! gives the writer a gradient toward binding only once the hop-2 entry
//! already holds something the question matches, and before that every
//! entry is equally wrong. C27 hit the same wall from the read side. My
//! prediction for ctx (20) was high; the verdict right.
//!
//! PRE-REGISTERED C29b (2026-10-30, before running): give the writer its
//! own signal. ctx, and while writing a line whose name partner was
//! written earlier, slot 0 of the writer's pointer over [line; earlier
//! entries] gets a cross-entropy toward that partner's entry, weight
//! C29_AUX ∈ {0.3, 1, 3} (0 is C29's ctx, bit-identical). The other slots
//! stay free. If slot 0 learns it, the hop-2 line's entry carries the
//! hop-1 line's attributes, which the question asks for. No questions in
//! the link loss; the name labels come from the generator. Seeds 0 and 1,
//! 20000 steps, two-seed means. Smoke (aux 1, 3000 steps): link loss 2.11
//! → 1.98, slot 0 on the partner 16.5% of 768 test lines.
//! - LINK LEARNED if slot 0 is on the earlier partner ≥ 60% at aux 1.
//! - BINDING PAYS if at some aux the K1 reader's hop 2 on hop-1-first ≥ 25
//!   and ≥ iso's (8.7) + 15, while hop-2-first stays ≤ 15. Uninformative if
//!   LINK LEARNED fails at every aux.
//! - Predictions: link ≈ 70 at aux 1 (YES); hop-1-first ≈ 20 (NO: the
//!   reader must also learn to use slot 0, and the hop-1 entry holds the
//!   same attributes, a tie).
//!
//! DIAGNOSIS C29b (2026-10-30; local CPU, link only = C29_MAIN=0, 64-test
//! eval = 384 link lines, seed 0 unless said): bkk07's aux 1 / 0.3 runs sat
//! at `loss 2.488 link 1.943` from step 7000 to 10000. Not a wiring bug: the
//! link gradient reaches the writer (per-step |grad| ptr.k ~12, ptr.q.w ~4,
//! out.w ~16), and on 4 fixed episodes (C29_FIXED=4) link-only fits 1.64 →
//! 0.02, slot 0 on the partner 24/24. On fresh episodes it learns one
//! thing, to leave its own line: the partner sits at position i with
//! P ∝ i, so chance over the earlier entries only is Σ i·ln i / 66 = 1.946,
//! top 1/6 = 16.7; the runs' 1.943 and the smoke's 16.5% are that floor
//! (new eval line: slot 0's share on its own line, and its top among the
//! earlier entries, chance 16.7). Matched 1200 steps, lr 1e-3, link only:
//! - as C29b: link 1.955, own line 0.0, top among earlier 16.1 (chance).
//! - candidates the earlier lines' raw rows (C29_DIAG_RAWCTX): 15.6.
//! - C29_RQ (below), raw rows: 91.4 (link 1.20).
//! - C29_RQ, the real entries: 39.3 (link 1.91); seed 1 24.0; at lr 3e-4
//!   22.4.
//! So two gaps. (1) The slot queries come from the core's sync only, and
//! nothing reaches them that says which line is being written: C27's dead
//! path (a fed read reaches the pointer only through the core), now at
//! write time; with raw rows the queries alone take 15.6 to 91.4. (2) The
//! entries are temperature-1 blends, so a partner's entry holds its name
//! diluted, and the keys match less well (91.4 raw vs 39.3 written). Tried
//! and dropped (600–1200 steps, all ≤ 22.7): lr 1e-3 alone; a fixed marker
//! vector on the line's rows; slot 1 trained onto its own line; writer
//! pointer temperature 0.3.
//!
//! RESULT C29b (2026-10-30; logs only, no eval; bkk07): LINK LEARNED NO,
//! BINDING PAYS uninformative. Stopped early by the lead once the diagnosis
//! above showed the floor, to free CPU (bkk07 had reached 85 °C): aux 1
//! seed 0 at step 14000 `loss 2.489 link 1.947`, seed 1 at 13000 `2.488 /
//! 1.936`, aux 0.3 seed 0 at 11000 `2.487 / 1.947`; aux 0.3 seed 1 and
//! aux 3 never started. Every run sat at the self-excluded floor (1.946)
//! and the reader at ln 12 from step ~2000 on. My prediction (link ≈ 70)
//! was wrong: the writer could not tell which line it was writing.
//!
//! PRE-REGISTERED C29c (2026-10-30, reviewed by the lead, before running;
//! C29b still running, at the floor above): C29b plus C29_RQ=1, the
//! writer's uniform read of the line it is writing (`Brain::read_with` on
//! the line's rows) added straight into its slot queries through
//! `read_query` (`Brain::chunk_out_keyed`, C27b's path at write time; zero
//! effect with C29_RQ unset, so C29b reproduces). ctx, aux 1, lr 3e-4
//! (C29's, so the key path is the only change), 20000 steps, seeds 0–3;
//! a bar HOLDS only if its four-seed mean clears it and ≥ 3 of 4 seeds do.
//! Also a link-only arm (C29_MAIN=0), seeds 0 and 1, as the writer's
//! ceiling (reported, no bar).
//! - LINK LEARNED as C29b: slot 0's top (over all candidates, its own line
//!   included) on the partner ≥ 60% at aux 1. Reported beside it, not a
//!   criterion: top among earlier entries (chance 16.7) and own-line share.
//! - BINDING PAYS as C29b (hop 2 on hop-1-first ≥ 25 and ≥ iso + 15,
//!   hop-2-first ≤ 15).
//! - Predictions: link-only ≈ 60, with the reader's loss ≈ 45 (NO, gap 2);
//!   binding NO.
//!
//! RESULT C29c (2026-10-30; result_c29c_*; bkk07): LINK LEARNED YES,
//! BINDING PAYS NO. aux 1, seeds 0 / 1 / 2 / 3:
//!   slot 0 top on the partner: 98.7 / 99.0 / 98.1 / 98.7 → 98.6, 4/4 ≥ 60
//!     (own-line share 0.1–0.2; top among earlier 98.1–99.1, chance 16.7).
//!   Link-only ceiling (no reader loss), seeds 0 / 1: 98.9 / 99.0.
//!   Reader, hop 2 @1 on hop-1-first: 10.2 / 7.2 / 12.1 / 8.0 → 9.4 (bar
//!     ≥ 25 and ≥ iso + 15), hop-2-first 6.5 / 7.7 / 6.5 / 6.5; all 7.2–9.4,
//!     chance 8.3. Reader loss 2.488 = ln 12 from step 1000 to 20000.
//! Keyed by the line it writes, the writer binds: slot 0 of nearly every
//! entry now points at the earlier line sharing its name, as fast with the
//! reader's loss as without. The store holds the link and the reader
//! still learns nothing: the bottleneck in C27's world is the reader (C29a:
//! every store at chance, iso included), not the write. My predictions:
//! link ≈ 45 with the reader's loss (it is 98.6), binding NO (right).
//!
//! DIAGNOSIS C29d (2026-10-30; local CPU, seed 0, 256 test questions, runs
//! of 1500–12000 steps, each ≤ 3 min). Two causes, one per hypothesis.
//! (1) The reader. C29's reader is C27's K1 op for op (same config, feed
//! projection, 2 question ticks, lr, one tick, loss on hop 2 only), and C27
//! recorded K1 at ln 12 (ONE TICK CAN'T): raw at chance is that control,
//! not a broken reader. Nothing in a hop-2-only loss at one tick rewards
//! matching the question: the entry that matches (hop 1) is always wrong,
//! so the pointer is pushed off it (raw top=hop1 3.1 at 200 steps, 5.5 at
//! 2000; C29a's 7.2–8.6 at 20000, chance 8.3). With a hop-1 loss on its tick (C29_READER_H1=1, C29_READER_H2=0,
//! no hop 2) the same reader learns: raw hop 1 @1 87.5 at 4000 steps (loss
//! 2.17 at 2000, 1.12 at 4000; C27's H1 arm run here: 2.17, 1.15, 81.2), iso
//! 71.1 at 3500 (1.59 at 3000): written iso entries keep the attributes.
//! Both losses on one tick fight (hop-1 loss 2.49 at 2000 vs 2.17 alone).
//! On two fed ticks (tick 1 hop 1, tick 2 hop 2; C27's CHAIN with
//! C29_READER_K=2, C29_READER_RQ=1) raw at 12000 steps: tick 1 hop 1 93.0
//! fed its own soft read, hop 2 9.0 (C27b's CHAIN+RQ own, at chance); fed
//! tick 1's hard top (C29_READER_FEED=hard, C27c's CHAINH): tick 1 94.9,
//! hop 2 12.9 and climbing (loss 2.21), top = fed 68.4, hop 2 with the fed
//! line left out 49.2 (C27c's tie).
//! (2) The ctx entries. Same hop-1-only reader on ctx at 3000 steps: hop 1
//! 43.4 (loss 2.27) for C29a's ctx writer, 16.4 (2.47, flat) for C29c's
//! keyed writer with the link (C29_RQ=1, C29_AUX=1), vs iso 71.1. New eval
//! line (any C29d switch on), 1500 steps: an episode's entries' mean
//! pairwise cosine raw 0.024, iso 0.035, ctx 0.840, keyed ctx 0.885; an
//! entry's cosine with its own line minus with the others raw 0.976, iso
//! 0.371, ctx 0.078, keyed ctx 0.047. A ctx entry reads at temperature 1
//! over [line; every earlier entry], each itself such a blend, so the
//! store collapses to near one vector: the entry that carries the link no
//! longer carries its line, and no reader can find hop 1 in it. With the
//! full reader fix on keyed ctx (2500 steps) tick 1's hop-1 loss sits at
//! 2.488, hop 1 9.0; iso the same 2500 steps 30.1 (loss 2.25, falling).
//! So: the reader needs a hop-1 signal and a second, fed tick to learn at
//! all (hypothesis 1, raw and iso); and ctx's written entries erase the
//! line identity the reader must match (hypothesis 2, ctx only), so binding
//! can't pay through them as written. The second is a writer change (e.g.
//! an entry keeps its line's rows beside its slots; DIAGNOSIS C29b's
//! raw-row candidates with C29_RQ gave the link 91.4) and is not in C29d.
//!
//! PRE-REGISTERED C29d (2026-10-30; reviewed by the lead, before running): the
//! reader fix, C27's CHAINH recipe over the store: C29_READER_K=2 (two
//! ticks over [question; entries], the loop closed), C29_READER_H1=1 (tick
//! 1's loss on hop 1, tick 2's on hop 2, equal weight), C29_READER_RQ=1
//! (the fed read into tick 2's pointer query), C29_READER_FEED=hard (tick 2
//! fed tick 1's top entry, read uniformly, from a one-tick pass with the
//! current weights; no gold anywhere). All default off: C29a–c reproduce
//! bit-identically (score dumps compared). Arms: ctx = C29c's keyed writer
//! with the link (C29_STORE=ctx C29_RQ=1 C29_AUX=1) + the fix; iso + the
//! fix; raw + the fix. 20000 steps, lr 3e-4, seeds 0–3, 512 test
//! questions; a bar holds only if its four-seed mean clears it and ≥ 3 of
//! 4 seeds do. Reported, no bar: tick 1 hop 1 per store, top = fed, hop 2
//! excl fed, entries' cosines, the write link.
//! - READER LEARNS if raw tick 1 hop 1 @1 ≥ 50.
//! - BINDING PAYS (as C29b) if ctx tick 2 hop 2 @1 on hop-1-first ≥ 25 and
//!   ≥ iso's + 15, while on hop-2-first it stays ≤ 15. Caveat: a fed
//!   two-tick reader can reach hop 2 by the name alone in any store (C27's
//!   mechanism on raw lines, both orders), so "≥ iso + 15" is the clause
//!   that isolates binding; hop-2-first ≤ 15 may fail in every store for
//!   that reason and then says nothing about binding.
//! - Predictions: READER LEARNS YES (raw ≈ 97, iso ≈ 93); ctx tick 1 hop 1
//!   ≈ 15 (collapsed entries); hop 2 on hop-1-first raw ≈ 20, iso ≈ 18, ctx
//!   ≈ 9; BINDING PAYS NO, by cause (2). How this fails: here the writer
//!   gets a hop-1 gradient through the reader for the first time and may
//!   learn over 20000 steps to keep its line (the cosines above are at
//!   1500 steps only); the reported entry cosines say which.
//! - Run (per arm, seed s): C29_SEED=s C29_STEPS=20000 C29_READER_K=2
//!   C29_READER_H1=1 C29_READER_RQ=1 C29_READER_FEED=hard plus
//!   C29_STORE=raw | C29_STORE=iso | C29_STORE=ctx C29_RQ=1 C29_AUX=1.
//!   Local: ~0.013 s/step raw, ~0.06 iso / ctx.

use std::time::Instant;

use modgrad_autograd::{Eager, Ops, Tape, Tensor};
use modgrad_compute::neuron::SimpleRng;
use modgrad_ctm::cmm::{CmmConfig, CmmMemory, CtmCoreConfig, ParamStore};
use modgrad_lm_memory::brain::{Brain, BrainConfig};
use modgrad_lm_memory_bench::pointer::{cand_scores, pointer_loss, pointer_seed, top};
use modgrad_traits::optim::{adam_bias_correction, adamw_update};

const D: usize = 128;
const NAMES: usize = 200;
const ATTRS: usize = 400;
const FILLERS: usize = 50;
const QWORDS: usize = 4;
const PER_EP: usize = 6;
const NOISE: f32 = 0.3;
const LINE_ROWS: usize = 4;

/// The vocabulary's vectors: names, then attributes, fillers, question words.
struct World { vocab: Vec<Vec<f32>> }
/// A question's rows, its episode's lines (12 × 4 rows) in presentation
/// order, hop 1 and hop 2.
/// `partner[i]`: the other line with line i's name.
struct Item { q: Vec<f32>, lines: Vec<Vec<f32>>, hop1: usize, hop2: usize, partner: Vec<usize> }

fn gauss(rng: &mut SimpleRng) -> f32 {
    let (u1, u2) = (rng.next_f32().max(1e-7), rng.next_f32());
    (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
}

impl World {
    fn new(seed: u64) -> Self {
        let mut rng = SimpleRng::new(seed);
        let vocab = (0..NAMES + ATTRS + FILLERS + QWORDS).map(|_| (0..D).map(|_| gauss(&mut rng)).collect()).collect();
        Self { vocab }
    }
    fn row(&self, id: usize, rng: &mut SimpleRng, out: &mut Vec<f32>) {
        out.extend(self.vocab[id].iter().map(|&v| v + NOISE * gauss(rng)));
    }
    /// One episode and one question on it (C27's generator).
    fn item(&self, rng: &mut SimpleRng) -> Item {
        let pick = |rng: &mut SimpleRng, n: usize, k: usize| -> Vec<usize> {
            let mut v: Vec<usize> = (0..n).collect();
            for i in 0..k { let j = i + rng.below(n - i); v.swap(i, j); }
            v.truncate(k);
            v
        };
        let names = pick(rng, NAMES, PER_EP);
        let attrs = pick(rng, ATTRS, 4 * PER_EP);
        let order = pick(rng, 2 * PER_EP, 2 * PER_EP);
        let mut lines = vec![Vec::new(); 2 * PER_EP];
        for (l, &slot) in order.iter().enumerate() {
            let mut r = Vec::with_capacity(LINE_ROWS * D);
            self.row(names[l / 2], rng, &mut r);
            self.row(NAMES + attrs[2 * l], rng, &mut r);
            self.row(NAMES + attrs[2 * l + 1], rng, &mut r);
            self.row(NAMES + ATTRS + rng.below(FILLERS), rng, &mut r);
            lines[slot] = r;
        }
        let l1 = rng.below(2 * PER_EP);
        let l2 = l1 ^ 1;
        let mut q = Vec::with_capacity(3 * D);
        self.row(NAMES + ATTRS + FILLERS + rng.below(QWORDS), rng, &mut q);
        self.row(NAMES + attrs[2 * l1], rng, &mut q);
        self.row(NAMES + attrs[2 * l1 + 1], rng, &mut q);
        let mut partner = vec![0; 2 * PER_EP];
        for l in 0..2 * PER_EP { partner[order[l]] = order[l ^ 1]; }
        Item { q, lines, hop1: order[l1], hop2: order[l2], partner }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Store { Raw, Iso, Seq, Ctx }

/// C29b: for a ctx line whose name partner was written earlier, the
/// writer's pointer attention `[M × c]` over [line; earlier entries], the
/// candidates' spans (the line itself first, then each earlier entry) and
/// the partner's candidate index.
struct Link<V> { att: V, cands: Vec<(usize, usize)>, c: usize, target: usize }

/// The episode's store, one entry per line in presentation order (C28's
/// write; the writer never sees the question), and the ctx links.
fn write<O: Ops>(o: &mut O, pw: &[O::Val], w: &Brain<CmmMemory>, it: &Item, wticks: usize, store: Store, rq: bool, raw_ctx: bool) -> (Vec<O::Val>, Vec<Link<O::Val>>) {
    if store == Store::Raw {
        return (it.lines.iter().map(|l| o.constant(Tensor::from_slice(l, LINE_ROWS, D))).collect(), Vec::new());
    }
    let mut links = Vec::new();
    let mut st = w.init(o, pw, 1);
    let mut out: Vec<O::Val> = Vec::with_capacity(it.lines.len());
    for l in &it.lines {
        if matches!(store, Store::Iso | Store::Ctx) { st = w.init(o, pw, 1); }
        let line = o.constant(Tensor::from_slice(l, LINE_ROWS, D));
        let (x, c) = if store == Store::Ctx && !out.is_empty() {
            let mut parts = vec![line];
            if raw_ctx {
                // Diagnostic (C29c): the earlier lines' raw rows in place of
                // their entries, so the keys hold each line's name intact.
                parts.extend(it.lines[..out.len()].iter().map(|e| o.constant(Tensor::from_slice(e, LINE_ROWS, D))));
            } else { parts.extend(out.iter().cloned()); }
            let c = LINE_ROWS + out.iter().map(|e| o.shape(e).0).sum::<usize>();
            (o.vcat(&parts), c)
        } else { (line, LINE_ROWS) };
        let i = out.len();
        // C29c (C29_RQ): in ctx, the read of the line being written (its
        // rows, uniform) goes straight into the slot queries (C27b's path).
        let key = (rq && store == Store::Ctx).then(|| {
            let wl: Vec<f32> = (0..c).map(|j| if j < LINE_ROWS { 1.0 / LINE_ROWS as f32 } else { 0.0 }).collect();
            w.read_with(o, pw, &x, 1, c, &wl)
        });
        let co = w.chunk_out_keyed(o, pw, &mut st, &x, 1, c, wticks, key.as_ref());
        if store == Store::Ctx && it.partner[i] < i {
            let mut cands = vec![(0, LINE_ROWS)];
            let mut at = LINE_ROWS;
            for e in &out { let r = o.shape(e).0; cands.push((at, at + r)); at += r; }
            links.push(Link { att: co.ptr_att.expect("pointer write"), cands, c, target: it.partner[i] + 1 });
        }
        out.push(co.slots);
    }
    (out, links)
}

/// What the reader is fed from tick 2 on (C29d; C27's kinds): its own soft
/// read, or a uniform read of one candidate's rows (`Line`: the gold hop-1
/// line, or tick 1's top from a one-tick pass with the same weights).
#[derive(Clone, Copy, PartialEq)]
enum Feed { Own, Hard, Gold }

/// The reader (C27's): `k` ticks over [question; entries], after 2 ticks on
/// the question alone, the loop closed (`feed`); with `line` every tick from
/// 2 on is fed that candidate's rows read uniformly ([`Brain::read_with`]).
/// Each tick's pointer attention, the entries' spans and c. At k = 1 with
/// no line this is C29's one-tick reader, op for op.
fn read_ticks<O: Ops>(o: &mut O, p: &[O::Val], b: &Brain<CmmMemory>, it: &Item, entries: &[O::Val], k: usize, line: Option<usize>) -> (Vec<O::Val>, Vec<(usize, usize)>, usize) {
    let nq = it.q.len() / D;
    let mut parts = vec![o.constant(Tensor::from_slice(&it.q, nq, D))];
    let mut spans = Vec::with_capacity(entries.len());
    let mut c = nq;
    for e in entries {
        let r = o.shape(e).0;
        spans.push((c, c + r));
        c += r;
        parts.push(e.clone());
    }
    let x = o.vcat(&parts);
    let mut st = b.init(o, p, 1);
    let xq = o.constant(Tensor::from_slice(&it.q, nq, D));
    b.chunk_ticks(o, p, &mut st, &xq, 1, nq, 2);
    let force = line.map(|l| {
        let (lo, hi) = spans[l];
        let w: Vec<f32> = (0..c).map(|j| if j >= lo && j < hi { 1.0 / (hi - lo) as f32 } else { 0.0 }).collect();
        b.read_with(o, p, &x, 1, c, &w)
    });
    let (out, _) = b.chunk_ticks_swap(o, p, &mut st, &x, 1, c, k, true, force);
    (out.into_iter().map(|(a, _)| a).collect(), spans, c)
}

/// The fed candidate for `feed` at k ≥ 2; `top1` gives tick 1's top from a
/// one-tick pass (`Hard`; no gradient through the choice).
fn fed_line(feed: Feed, k: usize, it: &Item, top1: impl FnOnce() -> usize) -> Option<usize> {
    match (k, feed) {
        (1, _) | (_, Feed::Own) => None,
        (_, Feed::Gold) => Some(it.hop1),
        (_, Feed::Hard) => Some(top1()),
    }
}

/// The reader's loss seed over its ticks' attentions (`a`, k slabs of
/// `[M × c]`): hop 2 at the last tick (weight `h2`; C29's is 1) and, with
/// `h1 > 0`, hop 1 at tick 1 (weight `h1`; C27's H1 / CHAIN tick 1).
/// Returns (hop-2 loss, hop-1 loss, seed).
fn reader_seed(a: &[f32], spans: &[(usize, usize)], c: usize, k: usize, it: &Item, h1: f32, h2: f32) -> (f32, f32, Vec<f32>) {
    let n = a.len() / k;
    let mut seed = vec![0.0f32; a.len()];
    let s2 = cand_scores(&a[(k - 1) * n..], spans, c);
    if h2 > 0.0 { pointer_seed(&mut seed[(k - 1) * n..], &s2, spans, c, it.hop2, h2); }
    let mut l1 = 0.0;
    if h1 > 0.0 {
        let s1 = cand_scores(&a[..n], spans, c);
        l1 = pointer_loss(&s1, it.hop1);
        pointer_seed(&mut seed[..n], &s1, spans, c, it.hop1, h1);
    }
    (pointer_loss(&s2, it.hop2), l1, seed)
}

fn brain_cfg() -> BrainConfig {
    BrainConfig {
        d_lm: D, heads: 4, d_head: 32, n_action: 64, slots: 4, pairs_per_slot: 16, slot_rank: 16,
        persist: false, gate_bias: 0.0, pointer: true, ptr_dim: 32, ptr_temp: 1.0, ptr_keep: false,
        core: CtmCoreConfig { d_in: 64, d: 256, m_s: 4, nlm_hidden: 8, n_sync: 8, out_dims: 1, syn_depth: 1 },
    }
}

fn main() {
    let env = |k: &str, d: u64| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    let seed = env("C29_SEED", 0);
    let steps = env("C29_STEPS", 20000) as usize;
    let n_test = env("C29_TEST", 512) as usize;
    let wticks = env("C29_WTICKS", 2) as usize;
    // C29b: weight of the write-time link loss on slot 0 of the ctx writer's
    // pointer (toward the earlier entry sharing this line's name).
    let aux_w = std::env::var("C29_AUX").ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.0);
    let store_s = std::env::var("C29_STORE").unwrap_or_else(|_| "raw".into());
    let store = match store_s.as_str() {
        "raw" => Store::Raw, "iso" => Store::Iso, "seq" => Store::Seq, "ctx" => Store::Ctx,
        s => panic!("C29_STORE: raw|iso|seq|ctx, got {s}"),
    };
    let lr = std::env::var("C29_LR").ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(3e-4);
    // C29c, C29_RQ=1: the writer's read of its own line into the slot
    // queries (`Brain::chunk_out_keyed`).
    let rq = env("C29_RQ", 0) != 0;
    // Diagnostic: ctx candidates the earlier lines' raw rows (see `write`).
    let raw_ctx = std::env::var("C29_DIAG_RAWCTX").is_ok();
    // C29d, the reader (all default off: C29a–c's one-tick reader, loss on
    // hop 2 only). C29_READER_H1=w: hop-1 cross-entropy on tick 1, weight w
    // (C27's H1 / CHAIN tick 1). C29_READER_K=k: k ticks over [question;
    // entries], the loop closed, hop 2 at the last tick. C29_READER_RQ=1:
    // the fed read straight into the next tick's pointer query
    // (`Brain::with_read_query`, C27b; no effect at k = 1).
    // C29_READER_FEED=own|hard|gold: what ticks 2.. are fed (C27's kinds).
    let h1_w = std::env::var("C29_READER_H1").ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.0);
    // Diagnostic C29_READER_H2=w: the hop-2 weight (1; 0 is hop 1 only).
    let h2_w = std::env::var("C29_READER_H2").ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(1.0);
    let rk = (env("C29_READER_K", 1) as usize).max(1);
    let reader_rq = env("C29_READER_RQ", 0) != 0;
    let feed = match std::env::var("C29_READER_FEED").as_deref() {
        Err(_) | Ok("own") => Feed::Own, Ok("hard") => Feed::Hard, Ok("gold") => Feed::Gold,
        Ok(s) => panic!("C29_READER_FEED: own|hard|gold, got {s}"),
    };
    let world = World::new(0xC27);
    let mut trng = SimpleRng::new(0xC27_7E57);
    let test: Vec<Item> = (0..n_test).map(|_| world.item(&mut trng)).collect();
    println!("C29 synthetic two-hop, written store {store_s}, writer ticks {wticks}; {n_test} test questions; seed {seed}; {steps} steps");

    let mut rng = SimpleRng::new(0xC29 + seed);
    let mut store_r = ParamStore::new();
    let b = Brain::<CmmMemory>::build(brain_cfg(), &CmmConfig { m_l: 8, blocks: 1, heads: 4, ..Default::default() }, &mut store_r, &mut rng)
        .with_feed_proj(&mut store_r, &mut rng);
    let mut store_w = ParamStore::new();
    let w = Brain::<CmmMemory>::build(brain_cfg(), &CmmConfig { m_l: 8, blocks: 1, heads: 4, ..Default::default() }, &mut store_w, &mut rng);
    let w = if rq { w.with_read_query(&mut store_w, &mut rng) } else { w };
    // Own rng, after the writer: the writer's init is the same with or without.
    let b = if reader_rq { b.with_read_query(&mut store_r, &mut SimpleRng::new(0xC29D + seed)) } else { b };
    let c29d = h1_w > 0.0 || h2_w != 1.0 || rk > 1 || reader_rq || feed != Feed::Own;
    if c29d {
        println!("C29d reader: hop-1 weight {h1_w}, hop-2 weight {h2_w}, ticks {rk}, read→query {reader_rq}, fed {}", ["own", "hard", "gold"][feed as usize]);
    }
    let train_w = store != Store::Raw;
    let (n_r, n_w) = (store_r.data.len(), store_w.data.len());
    let (mut ar1, mut ar2) = (vec![0.0f32; n_r], vec![0.0f32; n_r]);
    let (mut aw1, mut aw2) = (vec![0.0f32; n_w], vec![0.0f32; n_w]);
    let mut rng = SimpleRng::new(0xC29_00 + seed);
    // Diagnostics: C29_FIXED=n trains on n fixed episodes (cycled) and
    // reports the link on them (an overfit test); C29_MAIN=0 drops the
    // reader's loss (link only); C29_EVERY sets the report interval.
    let fixed = env("C29_FIXED", 0) as usize;
    let main_on = env("C29_MAIN", 1) != 0;
    let every = env("C29_EVERY", 1000) as usize;
    let fixed_items: Vec<Item> = { let mut frng = SimpleRng::new(0xF1_7ED); (0..fixed).map(|_| world.item(&mut frng)).collect() };
    let (t0, mut lsum, mut asum, mut an, mut l1sum) = (Instant::now(), 0.0f32, 0.0f32, 0usize, 0.0f32);
    let mut gsum = vec![0.0f32; store_w.entries.len()];
    for step in 0..steps {
        let fresh;
        let it = if fixed > 0 { &fixed_items[step % fixed] } else { fresh = world.item(&mut rng); &fresh };
        let mut tape = Tape::new();
        let lr_leaves = store_r.lift_tape(&mut tape);
        let lw_leaves = store_w.lift_tape(&mut tape);
        let (entries, links) = write(&mut tape, &lw_leaves, &w, it, wticks, store, rq, raw_ctx);
        let (mut seed_g, mut root) = if main_on {
            let line = fed_line(feed, rk, it, || {
                let (a1, sp, cn) = read_ticks(&mut tape, &lr_leaves, &b, it, &entries, 1, None);
                top(&cand_scores(&tape.vals[a1[0].0].data, &sp, cn))
            });
            let (atts, spans, cn) = read_ticks(&mut tape, &lr_leaves, &b, it, &entries, rk, line);
            let att = if rk == 1 { atts[0] } else { tape.vcat(&atts) };
            let a = tape.vals[att.0].data.clone();
            let (l2, l1, seed_g) = reader_seed(&a, &spans, cn, rk, it, h1_w, h2_w);
            lsum += l2;
            l1sum += l1;
            (seed_g, Some(tape.reshape(att, 1, a.len())))
        } else { (Vec::new(), None) };
        if aux_w > 0.0 {
            for l in &links {
                // Slot 0's row of the writer's pointer, toward the partner.
                let la = tape.vals[l.att.0].data.clone();
                let ls = cand_scores(&la[..l.c], &l.cands, l.c);
                asum += pointer_loss(&ls, l.target);
                an += 1;
                let base = seed_g.len();
                seed_g.resize(base + la.len(), 0.0);
                pointer_seed(&mut seed_g[base..base + l.c], &ls, &l.cands, l.c, l.target, aux_w);
                let flat = tape.reshape(l.att, 1, la.len());
                root = Some(match root { Some(r) => tape.hcat(r, flat), None => flat });
            }
        }
        let Some(root) = root else { continue };
        let grads = tape.backward_seeded(root, &seed_g);
        let (bc1, bc2) = adam_bias_correction(0.9, 0.999, (step + 1) as u32);
        if main_on {
            let gr = store_r.collect_grads(&grads, &lr_leaves);
            adamw_update(&mut store_r.data, &gr, &mut ar1, &mut ar2, lr, 0.9, 0.999, 1e-8, 0.0, bc1, bc2, 1.0);
        }
        if train_w {
            let gw = store_w.collect_grads(&grads, &lw_leaves);
            for (k, e) in store_w.entries.iter().enumerate() {
                gsum[k] += gw[e.offset..e.offset + e.rows * e.cols].iter().map(|g| g * g).sum::<f32>().sqrt();
            }
            adamw_update(&mut store_w.data, &gw, &mut aw1, &mut aw2, lr, 0.9, 0.999, 1e-8, 0.0, bc1, bc2, 1.0);
        }
        if (step + 1) % every == 0 {
            eprintln!("step {}: loss {:.3} link {:.3} | {:.3}s/step", step + 1, lsum / every as f32, asum / an.max(1) as f32, t0.elapsed().as_secs_f32() / (step + 1) as f32);
            println!("step {}: loss {:.3} link {:.3}", step + 1, lsum / every as f32, asum / an.max(1) as f32);
            if h1_w > 0.0 { println!("  reader hop-1 loss {:.3}", l1sum / every as f32); }
            l1sum = 0.0;
            if std::env::var("C29_GRADS").is_ok() {
                let g: Vec<String> = store_w.entries.iter().zip(&gsum).filter(|(e, _)| e.name.starts_with("brain.")).map(|(e, g)| format!("{} {:.2e}", e.name, g / every as f32)).collect();
                println!("  writer |grad| mean: {}", g.join(", "));
            }
            gsum.iter_mut().for_each(|g| *g = 0.0);
            lsum = 0.0;
            asum = 0.0;
            an = 0;
        }
    }

    let mut ea = Eager;
    let p = store_r.lift(&mut ea);
    let pw = store_w.lift(&mut ea);
    // Hop 2 @1 and where the top lands (hop 1, hop 2), split by order.
    let (mut n, mut h2, mut on1) = ([0usize; 2], [0usize; 2], [0usize; 2]);
    // C29b: slot 0 of the ctx writer's pointer on the earlier name partner.
    let (mut ln, mut lhit) = (0usize, 0usize);
    // Slot 0's share on the line itself (candidate 0), and its top among the
    // earlier entries only (chance there: 1/6 over the partner's position).
    let (mut lself, mut lhit_e) = (0.0f32, 0usize);
    // C29d, k ≥ 2: tick 1 on hop 1, and the last tick on the fed candidate
    // and hop 2 with the fed candidate left out, split by order.
    let (mut t1h1, mut onfed, mut excl) = ([0usize; 2], [0usize; 2], [0usize; 2]);
    // C29d: how alike an episode's entries are (mean pairwise cosine of the
    // flattened entries; random lines ≈ 0), and each line's own entry
    // against the other lines' (cosine of the entry with its line's raw
    // rows, minus the mean with the other lines' rows).
    let (mut ecos, mut eself) = (0.0f32, 0.0f32);
    let mut dump = String::new();
    let test = if fixed > 0 { fixed_items } else { test };
    let n_test = test.len();
    for (i, it) in test.iter().enumerate() {
        let (entries, links) = write(&mut ea, &pw, &w, it, wticks, store, rq, raw_ctx);
        for l in &links {
            ln += 1;
            let sc = cand_scores(&l.att.data[..l.c], &l.cands, l.c);
            lhit += (top(&sc) == l.target) as usize;
            lself += sc[0] / sc.iter().sum::<f32>().max(1e-12);
            lhit_e += (1 + top(&sc[1..]) == l.target) as usize;
        }
        if c29d {
            let cos = |a: &[f32], b: &[f32]| {
                let d: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
                d / (a.iter().map(|x| x * x).sum::<f32>().sqrt() * b.iter().map(|x| x * x).sum::<f32>().sqrt()).max(1e-12)
            };
            let ne = entries.len();
            let (mut sum, mut m) = (0.0f32, 0usize);
            for a in 0..ne { for b2 in a + 1..ne { sum += cos(&entries[a].data, &entries[b2].data); m += 1; } }
            ecos += sum / m as f32;
            let mut own = 0.0f32;
            for (a, e) in entries.iter().enumerate() {
                let others: f32 = (0..ne).filter(|&b2| b2 != a).map(|b2| cos(&e.data, &it.lines[b2])).sum::<f32>() / (ne - 1) as f32;
                own += cos(&e.data, &it.lines[a]) - others;
            }
            eself += own / ne as f32;
        }
        let line = fed_line(feed, rk, it, || {
            let (a1, sp, cn) = read_ticks(&mut ea, &p, &b, it, &entries, 1, None);
            top(&cand_scores(&a1[0].data, &sp, cn))
        });
        let (atts, spans, cn) = read_ticks(&mut ea, &p, &b, it, &entries, rk, line);
        let s = cand_scores(&atts[rk - 1].data, &spans, cn);
        let t = top(&s);
        let o = (it.hop1 > it.hop2) as usize; // 0: hop 1 first
        n[o] += 1;
        h2[o] += (t == it.hop2) as usize;
        on1[o] += (t == it.hop1) as usize;
        if rk > 1 {
            t1h1[o] += (top(&cand_scores(&atts[0].data, &spans, cn)) == it.hop1) as usize;
            // Own feed: the fed read is tick 1's soft read; count its top.
            let f = line.unwrap_or_else(|| top(&cand_scores(&atts[0].data, &spans, cn)));
            onfed[o] += (t == f) as usize;
            let te = (0..s.len()).filter(|&j| j != f).max_by(|&a, &b| s[a].total_cmp(&s[b])).unwrap();
            excl[o] += (te == it.hop2) as usize;
        }
        dump.push_str(&format!("{{\"q\":{i},\"hop1\":{},\"hop2\":{},\"top\":{t},\"scores\":{:?}}}\n", it.hop1, it.hop2, s));
    }
    let pc = |x: usize, n: usize| 100.0 * x as f32 / n.max(1) as f32;
    println!("{store_s:4} hop2 @1 all {:5.1} | hop1 first ({}) {:5.1}  hop2 first ({}) {:5.1}",
        pc(h2[0] + h2[1], n_test), n[0], pc(h2[0], n[0]), n[1], pc(h2[1], n[1]));
    println!("{store_s:4} top=hop1   all {:5.1} | hop1 first {:5.1}  hop2 first {:5.1}",
        pc(on1[0] + on1[1], n_test), pc(on1[0], n[0]), pc(on1[1], n[1]));
    if c29d {
        println!("{store_s:4} entries: mean pairwise cos {:.3}; cos with own line − with others {:.3}", ecos / n_test as f32, eself / n_test as f32);
    }
    if rk > 1 {
        let row = |v: &[usize; 2]| format!("all {:5.1} | hop1 first {:5.1}  hop2 first {:5.1}", pc(v[0] + v[1], n_test), pc(v[0], n[0]), pc(v[1], n[1]));
        println!("{store_s:4} tick 1 hop1 @1  {}", row(&t1h1));
        println!("{store_s:4} K{rk} top=fed     {}", row(&onfed));
        println!("{store_s:4} K{rk} hop2 excl fed {}", row(&excl));
    }
    if ln > 0 {
        println!("{store_s:4} write link: slot 0 on the earlier name partner {:5.1} ({ln} lines)", pc(lhit, ln));
        println!("{store_s:4} write link: slot 0 share on its own line {:5.1}; top among earlier entries on the partner {:5.1} (chance 16.7)", 100.0 * lself / ln as f32, pc(lhit_e, ln));
    }
    if let Ok(d) = std::env::var("C29_DUMP") {
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(format!("{d}/{store_s}_aux{aux_w}_seed{seed}.jsonl"), dump).unwrap();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The C29d reader: `k` ticks over [question; raw lines], tick 1 seeded
    /// toward hop 1, the last tick toward hop 2, fed `line` (or its own read)
    /// with the read→query path. Loss and the reader's gradient.
    fn loss_and_grads(store: &ParamStore, b: &Brain<CmmMemory>, it: &Item, k: usize, line: Option<usize>, mutate: bool) -> (f32, Vec<f32>) {
        let (h1, h2) = (0.7f32, 1.0f32);
        let mut t = Tape::new();
        let leaves = store.lift_tape(&mut t);
        let entries: Vec<_> = it.lines.iter().map(|l| t.constant(Tensor::from_slice(l, LINE_ROWS, D))).collect();
        let (atts, spans, c) = read_ticks(&mut t, &leaves, b, it, &entries, k, line);
        let att = if k == 1 { atts[0] } else { t.vcat(&atts) };
        let a = t.vals[att.0].data.clone();
        let (l2, l1, mut seed) = reader_seed(&a, &spans, c, k, it, h1, h2);
        if mutate {
            // A wrong seed: tick 1's hop-1 slab written onto the last tick.
            let n = a.len() / k;
            let (head, tail) = seed.split_at_mut((k - 1) * n);
            tail.iter_mut().zip(&head[..n]).for_each(|(s, h)| *s += *h);
            head[..n].iter_mut().for_each(|h| *h = 0.0);
        }
        let root = t.reshape(att, 1, a.len());
        let g = t.backward_seeded(root, &seed);
        (h1 * l1 + h2 * l2, store.collect_grads(&g, &leaves))
    }

    /// The hand seed over two fed ticks (hop 1 at tick 1, hop 2 at tick 2)
    /// is the gradient of the loss it reports, through the forced read and
    /// the read→query path, by central differences on each tensor's
    /// largest-gradient entry; and a seed on the wrong tick is caught.
    #[test]
    fn reader_gradients_match_finite_differences() {
        let world = World::new(0xC27);
        let it = world.item(&mut SimpleRng::new(5));
        let mut store = ParamStore::new();
        let mut rng = SimpleRng::new(7);
        let b = Brain::<CmmMemory>::build(brain_cfg(), &CmmConfig { m_l: 8, blocks: 1, heads: 4, ..Default::default() }, &mut store, &mut rng)
            .with_feed_proj(&mut store, &mut rng)
            .with_read_query(&mut store, &mut rng);
        // Decays start at 0, the clamp's kink in `exp_neg_clamp` (FD there is
        // half the one-sided slope); move them off it, as brain.rs's `liven`.
        for e in &store.entries.clone() {
            if e.name.ends_with("decay") { store.data[e.offset..e.offset + e.rows * e.cols].iter_mut().for_each(|v| *v = 0.3); }
        }
        for line in [Some(it.hop1), None] {
            let (_, g) = loss_and_grads(&store, &b, &it, 2, line, false);
            let (_, gm) = loss_and_grads(&store, &b, &it, 2, line, true);
            let rq = store.entries.iter().find(|e| e.name == "brain.ptr.read_q").unwrap();
            let gq = g[rq.offset..rq.offset + rq.rows * rq.cols].iter().fold(0.0f32, |m, x| m.max(x.abs()));
            assert!(gq > 1e-5, "read→query gets gradient: {gq}");
            let mut s2 = store.clone();
            let (mut worst, mut caught) = (0.0f32, 0.0f32);
            let mut checked = 0;
            for e in &store.entries {
                let r = e.offset..e.offset + e.rows * e.cols;
                let i = r.clone().max_by(|&x, &y| g[x].abs().total_cmp(&g[y].abs())).unwrap();
                if g[i].abs() < 1e-3 { continue; }
                checked += 1;
                let orig = s2.data[i];
                let mut best = (f32::INFINITY, f32::INFINITY);
                for eps in [1e-3f32, 3e-3] {
                    s2.data[i] = orig + eps;
                    let (lp, _) = loss_and_grads(&s2, &b, &it, 2, line, false);
                    s2.data[i] = orig - eps;
                    let (lm, _) = loss_and_grads(&s2, &b, &it, 2, line, false);
                    s2.data[i] = orig;
                    let fd = (lp - lm) / (2.0 * eps);
                    let rel = |x: f32| (fd - x).abs() / fd.abs().max(x.abs()).max(2e-2);
                    best = (best.0.min(rel(g[i])), best.1.min(rel(gm[i])));
                }
                if best.0 > 5e-2 { eprintln!("FD MISMATCH {} (line {line:?}): analytic {}", e.name, g[i]); }
                worst = worst.max(best.0);
                caught = caught.max(best.1);
            }
            assert!(checked >= 10, "only {checked} tensors with gradient");
            assert!(worst < 5e-2, "fed {line:?}: worst relative FD error {worst}");
            assert!(caught > 0.2, "fed {line:?}: a seed on the wrong tick goes unnoticed ({caught})");
        }
    }

    /// At k = 1, no fed line and hop 1 off, the seed is C29's (hop 2 only).
    #[test]
    fn default_seed_is_c29s() {
        let world = World::new(0xC27);
        let it = world.item(&mut SimpleRng::new(9));
        let (m, c) = (4usize, 3 + 12 * LINE_ROWS);
        let spans: Vec<(usize, usize)> = (0..12).map(|l| (3 + l * LINE_ROWS, 3 + (l + 1) * LINE_ROWS)).collect();
        let a: Vec<f32> = (0..m * c).map(|i| 0.01 + ((i * 13 % 17) as f32) * 0.01).collect();
        let (l2, l1, seed) = reader_seed(&a, &spans, c, 1, &it, 0.0, 1.0);
        let s = cand_scores(&a, &spans, c);
        let mut want = vec![0.0f32; a.len()];
        pointer_seed(&mut want, &s, &spans, c, it.hop2, 1.0);
        assert_eq!(seed, want);
        assert_eq!((l2, l1), (pointer_loss(&s, it.hop2), 0.0));
    }
}
