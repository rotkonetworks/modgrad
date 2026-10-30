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
//!
//! C28g (built 2026-10-30): C27e's CHAINN on the real data, plus a
//! structural visited mask. C27e: a loop trained fed its own tick-1 top
//! line snapped to that line's name row chained (hop 2 33.4 at K4, 4/4
//! seeds, 3.4× K1); a soft read did not, and realigning a soft read helped
//! only in proportion to α. C28's CHAIN is not that recipe: it trains fed
//! the gold hop-1 entry and sees its own hard pick only at test (hard-own).
//! - C28_ARMS=CHAINN: CHAIN's loss and K draw, but each question's feed is
//!   its own tick-1 pick (the same tick 1 as the K-tick pass; current
//!   weights; argmax, held fixed), snapped per C28_SNAP. The snapped
//!   weights are read on the tape through `read_with`, like `Gold`, so the
//!   writer keeps the fed path's gradient; only the pick is a constant
//!   (C27 fed a constant read, but C27 had no writer).
//! - C28_SNAP: there is no labelled name row on real data, and on iso an
//!   entry is 4 pointer-blended slot rows, not tokens, so C27e's grain has
//!   no literal analogue. `entry` (default): the whole top entry, which at
//!   test is hard-own to the digit; the arm then differs from CHAIN only in
//!   training on its own hard pick, the part of C27e that C28 never ran.
//!   `row`: the top entry's most-attended row (C27e's `row` fed the
//!   question back, 99.8% on an attribute, and did nothing; the
//!   most-attended row is by construction what matched the question).
//!   `shared`: the top entry's row most like a row of another entry, a
//!   parameter-free "what two entries share" decode, the only one aimed at
//!   the bridge entity (on these episodes, headers like "On 3 January
//!   2026, Komfo Anokye hospital" repeat across lines too, so it may land
//!   on those). By the C27e evidence, `entry` is the primary: it is the
//!   decode that tested well at eval in C28 (hard-own 67.3), and `row` is
//!   the decode that failed in C27. C28_SNAP_EVAL=row,shared adds eval
//!   kinds `snap-<x>` on any loop to measure the other grains without
//!   training them; CHAINN adds kind `snap` (its trained feed).
//! - C28_VISITED=1: from tick 2 the fed entry (own pick; CHAIN in training:
//!   the gold hop 1; eval `gold`: hop 1, every other kind: tick 1's top
//!   entry) is masked out of the pointer, train and test, no parameter.
//!   Done here, not in brain.rs: each slot row's attention renormalised
//!   without the entry (`mask_att`) and the seed carried back through it
//!   (`mask_grad`) is exactly a −∞ logit mask, because with a forced feed
//!   and no inhibition a tick's pointer reaches nothing later (the fed read
//!   is `force`; test `forced_feed_cuts_the_pointer_out_of_the_loop`). So it
//!   is exact for training and for hard-own, gold, blank and snap; for the
//!   soft `own` kind it masks the score only. Not with C28_INHIBIT. A
//!   question whose hop 2 is the masked entry (tick 1 picked hop 2) keeps
//!   only its tick-1 term in training and scores a miss at K ≥ 2.
//! - C28g runs also print, per kind, top = fed entry and hop 2 @1 with the
//!   fed entry left out, on unmasked scores (C27c's diagnostics). C28_DUMP
//!   files of a visited run end in `vis`.
//! With the switches off, every output is bit-identical to C28f's binary
//! (fake-cache runs of iso K1,CHAIN and raw with C28_INHIBIT and C28_DUMP).
//!
//! PRE-REGISTERED C28g (2026-10-30, reviewed by the lead, before running): store iso,
//! seeds 0–3, 7500 steps, [new] 512, fixed K2 and K4 (K4 primary), C28c's
//! rule: a bar HOLDS only if the four-seed mean clears it and ≥ 3 of 4
//! seeds do, each seed against its own C28a/c run.
//!   A  CHAINN, snap entry, visited (C28_SNAP_EVAL=row,shared reported).
//!   B  CHAIN, visited (the mask alone).
//!   C  CHAINN, snap entry, no mask (own hard training alone).
//!   Against C28a/c iso: CHAIN hard-own at K4, four-seed mean 67.3; K1 arm
//!   at K1, 71.1. 12 runs, ~1.2–1.7 h each on bkk07 (estimated, not
//!   measured: CHAINN's pick pass puts QTICKS + 1 more reader ticks per
//!   question on the tape, ~+20–25% time and tape memory over CHAIN).
//! - SNAP CHAINS ON REAL DATA if A's `snap` hop 2 @1 at K4 ≥ CHAIN hard-own
//!   K4 + 5 (72.3) AND ≥ the K1 arm + 3 (74.1): the loop finally beats one
//!   tick. Effective bar 74.1.
//! - Reported, no bar: B − CHAIN (mask), C − CHAIN (own training), A − C;
//!   top = fed and hop 2 excl fed at K2 and K4; tick-1 hop 1; how often the
//!   mask removes hop 2 (tick 1 on hop 2); hop-1-first split; A's snap-row
//!   and snap-shared.
//! - Confounds: no read→query path (C27 chained only with C27_RQ; C28 has
//!   no such switch, and its CHAIN gold already chains, 67 vs 59 raw);
//!   iso entries are slot blends, not tokens; one tick reaches hop 2 71% of
//!   the time when trained to (the K1 arm), so a loop's tick 1 (trained on
//!   hop 1) will sometimes land on hop 2, and the mask then removes it.
//! - Predictions: A ≈ 70 at K4 (NO: under 74.1, over 67.3 by ≈ 3); B ≈
//!   +2 over CHAIN (the loop mostly lets go by K4, C28e's premise); C ≈
//!   CHAIN ± 2 (C27c: training on its own pick was no better than gold
//!   once tick 1 is mostly right); snap-row below snap (question echo).
//!
//! RESULT C28g (2026-10-30; result_c28g_*; bkk07): SNAP CHAINS ON REAL
//! DATA NO. [new] 512, hop 2 @1 at K4, seeds 0 / 1 / 2 / 3 → mean; each
//! seed's bar is max(its CHAIN hard-own K4 + 5, its K1 arm + 3) = 76.0 /
//! 75.5 / 73.1 / 71.8.
//!   A snap: 68.8 / 68.6 / 67.2 / 55.9 → 65.1, 0/4. A − CHAIN 0.0 / +1.0 /
//!     +0.6 / −10.3 → −2.2; A − K1 arm −4.2 / −3.9 / −2.9 / −12.9 → −6.0.
//!   B − CHAIN (mask alone, hard-own): +4.8 / −0.6 / +3.3 / −0.8 → +1.7.
//!   C − CHAIN (own training alone, snap): +1.1 / +3.1 / +1.6 / −0.2 → +1.4.
//!   A − C (the mask on top of own training): −1.1 / −2.1 / −1.0 / −10.1 →
//!     −3.6. Seed 3's A is the outlier (gold 61.7, so the reader, not the
//!     feed); seeds 0–2 alone put A at 68.2, still under every bar.
//!   A's snap-row and snap-shared sit within 1.6 of snap at K4.
//! Predictions held for B (+2) and C (±2); A came in under its 70. Every
//! loop arm stays below one trained tick (71.1): on these episodes the loop
//! does not earn its ticks, and neither ingredient that made C27 chain
//! (own hard feed, visited mask) moves real data by more than ~2. The v1
//! checkpoint (arm A, ckpt_v1) is this arm, so E1's BRAIN is a 65-level
//! hop-2 finder, not a 98 one.
//!
//! Checkpoints (2026-10-30; for the notes pipeline, modgrad_lm_memory::notes
//! and bench e1_memory_answer): the brains are built by the library's
//! `NoteBrains::build` in C28's order (bit-identical to before on fake-cache
//! runs of iso K1,CHAINN+visited, raw CHAIN, iso CHAIN+inhibit).
//! - C28_SAVE=<root>: after training, each arm's writer and reader values to
//!   <root>/<store>_<arm>[vis]_seed<seed>/ (brains.json: both BrainConfigs,
//!   the CMM config, build seed, row mu/rms, store, writer ticks, question
//!   ticks, read K, arm/snap/visited/steps/data as provenance, parameter
//!   layouts; writer.bin, reader.bin: bincode Vec<f32>). Then a reload
//!   check: the library's write and chase on the first C28_CHECK_N (2)
//!   [new] episodes against this eval (entries, tick-1 top, hop 2 = the
//!   masked top at tick C28_SAVE_K fed tick 1's entry).
//! - C28_LOAD=<root>: each arm's brains from there instead of training
//!   (eval only; dumps and printed eval identical to the saving run's).
//! - C28_SAVE_K: the tick a loaded reader reads hop 2 at (default 4).
//! Store raw or iso only. v1 checkpoint (C28g arm A), one seed:
//!   C28_CACHE=twohop_rows.bin C28_EXTRA_CACHE=twohop_big_rows.bin \
//!   C28_STORE=iso C28_ARMS=CHAINN C28_SNAP=entry C28_VISITED=1 \
//!   C28_STEPS=7500 C28_SEED=0 C28_SAVE=ckpt_c28g ./c28_episodic_write
//! (add K1 to C28_ARMS for e1's BRAIN-K1 arm: its own writer and reader).

use std::time::Instant;

use modgrad_autograd::{Eager, Ops, Tape, Tensor};
use modgrad_compute::neuron::SimpleRng;
use modgrad_ctm::cmm::ctm::settle_penalty;
use modgrad_ctm::cmm::{CmmConfig, CmmMemory, CtmCoreConfig};
use modgrad_lm_memory::brain::{Brain, BrainConfig};
use modgrad_lm_memory::notes::{self, NoteBrains, NoteSpec, Store as NoteStore};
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

/// `Weights` (C28g): fixed read weights over the c percept rows, read on the
/// tape through `Brain::read_with` like `Gold` (so the writer still gets the
/// fed path's gradient; only the pick is a constant).
enum Force { Own, Blank, Gold(usize), Weights(Vec<f32>) }

/// C28g: how tick 1's own pick is snapped into the read fed from tick 2 on.
/// On iso/seq/ctx an entry is `slots` (4) pointer-blended rows, not tokens:
/// there is no "name row" to snap to, only the entry or one of its rows.
/// `Entry`: every row of tick 1's top entry, uniform (= hard-own's feed).
/// `Row`: the top entry's row with the most tick-1 pointer attention (mean
/// over slots), inside that entry's span (C27e's `row`, restricted to the
/// top entry). `Shared`: the top entry's row most like some row of another
/// entry (max cosine over the other entries' rows, question rows excluded):
/// a parameter-free "what two entries share" decode, the bridge if any.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Snap { Entry, Row, Shared }

impl Snap {
    fn parse(s: &str) -> Self {
        match s { "entry" => Snap::Entry, "row" => Snap::Row, "shared" => Snap::Shared, _ => panic!("C28_SNAP: entry, row or shared, not {s:?}") }
    }
    fn tag(self) -> &'static str { match self { Snap::Entry => "entry", Snap::Row => "row", Snap::Shared => "shared" } }
}

/// The snapped pick as fixed read weights over the c rows, from tick 1's
/// pointer attention `att` (`[M × c]`): (its entry, the weights). `rows`:
/// the percept's rows (`[c × d]`), needed by `Shared` only.
fn snap_weights(att: &[f32], spans: &[(usize, usize)], c: usize, rows: Option<&[f32]>, d: usize, snap: Snap) -> (usize, Vec<f32>) {
    let e = top(&cand_scores(att, spans, c));
    let (lo, hi) = spans[e];
    let mut w = vec![0.0f32; c];
    match snap {
        Snap::Entry => for x in &mut w[lo..hi] { *x = 1.0 / (hi - lo) as f32; },
        Snap::Row => {
            let m = att.len() / c;
            let mass = |j: usize| (0..m).map(|h| att[h * c + j]).sum::<f32>();
            let j = (lo..hi).max_by(|&a, &b| mass(a).total_cmp(&mass(b))).unwrap();
            w[j] = 1.0;
        }
        Snap::Shared => {
            let x = rows.expect("Snap::Shared needs the percept rows");
            assert_eq!(x.len(), c * d);
            let r = |j: usize| &x[j * d..(j + 1) * d];
            let cos = |a: &[f32], b: &[f32]| {
                let n = |v: &[f32]| v.iter().map(|t| t * t).sum::<f32>().sqrt().max(1e-12);
                a.iter().zip(b).map(|(p, q)| p * q).sum::<f32>() / (n(a) * n(b))
            };
            let others: Vec<usize> = spans.iter().enumerate().filter(|&(i, _)| i != e).flat_map(|(_, &(a, b))| a..b).collect();
            let link = |j: usize| others.iter().map(|&o| cos(r(j), r(o))).fold(f32::NEG_INFINITY, f32::max);
            let j = (lo..hi).max_by(|&a, &b| link(a).total_cmp(&link(b))).unwrap();
            w[j] = 1.0;
        }
    }
    (e, w)
}

/// C28g: tick 1 alone (the same tick 1 as any K-tick pass: `force` acts
/// from tick 2), its top entry snapped per `snap`: (that entry, the feed).
/// On the tape its nodes are off the loss's path (the pick is a constant).
fn snap_pick<O: Ops>(o: &mut O, p: &[O::Val], b: &Brain<CmmMemory>, q: &Q, entries: &[O::Val], d: usize, snap: Snap) -> (usize, Force) {
    let (a1, _, spans, c) = ticks(o, p, b, q, entries, 1, d, Force::Own);
    let att = o.to_tensor(&a1[0]).data;
    let rows = (snap == Snap::Shared).then(|| {
        let mut r = q.rows.clone();
        for e in entries { r.extend_from_slice(&o.to_tensor(e).data); }
        r
    });
    let (e, w) = snap_weights(&att, &spans, c, rows.as_deref(), d, snap);
    (e, if snap == Snap::Entry { Force::Gold(e) } else { Force::Weights(w) })
}

/// C28g visited mask on one tick's pointer attention `a` (`[M × c]`): the
/// entry `span` zeroed and each slot row renormalised over the rest, which
/// is the softmax with that span's logits at −∞. Exact as a logit mask
/// whenever the feed is forced and inhibition is off: then a tick's
/// pointer attention reaches nothing downstream (brain.rs
/// `chunk_ticks_swap`: the fed read and `read_query`'s `prev` are `force`),
/// only this bench's score and loss. Also returns each row's kept mass S_h,
/// floored at 1e-6 so a slot that sits wholly on the masked entry cannot
/// hand the tape a seed of ~1/S (its row then sums to under 1: the one
/// place the mask is not exact).
fn mask_att(a: &[f32], span: (usize, usize), c: usize) -> (Vec<f32>, Vec<f32>) {
    let m = a.len() / c;
    let mut out = vec![0.0f32; a.len()];
    let mut s = vec![0.0f32; m];
    for h in 0..m {
        let row = &a[h * c..(h + 1) * c];
        s[h] = row.iter().enumerate().filter(|&(j, _)| j < span.0 || j >= span.1).map(|(_, &x)| x).sum::<f32>().max(1e-6);
        for j in 0..c { if j < span.0 || j >= span.1 { out[h * c + j] = row[j] / s[h]; } }
    }
    (out, s)
}

/// The gradient w.r.t. the unmasked attention from `g1`, the gradient w.r.t.
/// the masked one `a1` (`mask_att`'s output, S its kept masses): zero on the
/// span, and through the softmax backward zero on its logits too (Σ a·g = 0
/// per row), so the masked entry gets no gradient through the pointer.
fn mask_grad(g1: &[f32], a1: &[f32], s: &[f32], span: (usize, usize), c: usize) -> Vec<f32> {
    let mut g = vec![0.0f32; g1.len()];
    for (h, &sh) in s.iter().enumerate() {
        let dot: f32 = (0..c).map(|j| a1[h * c + j] * g1[h * c + j]).sum();
        for j in 0..c { if j < span.0 || j >= span.1 { g[h * c + j] = (g1[h * c + j] - dot) / sh; } }
    }
    g
}

/// One tick's candidate scores, with entry `vis` masked when given.
fn tick_scores(a: &[f32], spans: &[(usize, usize)], c: usize, vis: Option<usize>) -> Vec<f32> {
    match vis { Some(v) => cand_scores(&mask_att(a, spans[v], c).0, spans, c), None => cand_scores(a, spans, c) }
}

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
        Force::Weights(w) => Some(b.read_with(o, p, &x, 1, c, &w)),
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
    let n_extra = extra.len();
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
    // C28g: CHAINN's snap (C28_SNAP, default entry), extra snap eval kinds on
    // any loop (C28_SNAP_EVAL=entry,row,shared), and the visited mask
    // (C28_VISITED=1: from tick 2 the fed entry is masked out of the pointer).
    let snap = Snap::parse(&std::env::var("C28_SNAP").unwrap_or_else(|_| "entry".into()));
    let snap_eval: Vec<Snap> = std::env::var("C28_SNAP_EVAL").ok().map(|v| v.split(',').map(|x| Snap::parse(x.trim())).collect()).unwrap_or_default();
    let visited = std::env::var("C28_VISITED").is_ok();
    assert!(!(visited && std::env::var("C28_INHIBIT").is_ok()), "C28_VISITED masks after the fact: exact only without C28_INHIBIT");
    // C28_SAVE / C28_LOAD (notes checkpoints, modgrad_lm_memory::notes):
    // raw and iso only (the stores the library writes). C28_SAVE_K: the
    // tick at which a loaded reader reads hop 2 (default 4, C28g's primary).
    if std::env::var("C28_SAVE").is_ok() || std::env::var("C28_LOAD").is_ok() {
        assert!(matches!(store, Store::Raw | Store::Iso), "C28_SAVE / C28_LOAD: store raw or iso");
    }
    let save_k = env("C28_SAVE_K", 4) as usize;
    assert!(save_k >= 2);
    if visited || arms_s.split(',').any(|a| a.trim() == "CHAINN") || !snap_eval.is_empty() {
        println!("C28g: snap {}, visited mask {}", snap.tag(), if visited { "on" } else { "off" });
    }
    for arm in arms_s.split(',').map(|x| x.trim()) {
        let chainn = arm == "CHAINN";
        let chain = arm == "CHAIN" || chainn;
        assert!(chain || arm == "K1", "C28_ARMS: K1, CHAIN, CHAINN");
        // Built by the library (modgrad_lm_memory::notes), in C28's order:
        // the reader (+ feed projection) then the writer from one
        // SimpleRng(0xC28 + seed); C28e's inhibition (C28_INHIBIT=1) from
        // its own. So a C28_SAVE checkpoint rebuilds exactly.
        let qt = *QTICKS.get_or_init(|| std::env::var("C28_QTICKS").ok().and_then(|v| v.parse().ok()).unwrap_or(2));
        let spec = NoteSpec {
            format: notes::FORMAT, model: "HuggingFaceTB/SmolLM2-360M".into(), layer: 22, writer: brain_cfg(d), reader: brain_cfg(d),
            memory: CmmConfig { m_l: 8, blocks: 1, heads: 4, ..Default::default() }, seed: 0xC28 + seed,
            inhibit: std::env::var("C28_INHIBIT").is_ok().then_some(0xC28E), mu: mu.clone(), rms,
            // seq / frozen / ctx have no library writer: C28_SAVE refuses them.
            store: if store == Store::Raw { NoteStore::Raw } else { NoteStore::Iso },
            write_ticks: wticks, question_ticks: qt, read_k: save_k,
            provenance: serde_json::json!({"bench": "c28_episodic_write", "arm": arm, "store": store_s, "snap": snap.tag(), "visited": visited,
                "steps": steps, "seed": seed, "episodes": all.len(), "train": n_train, "test_orig": 16, "test_new": nd2,
                "extra_episodes": n_extra, "cache": std::env::var("C28_CACHE").ok(), "extra_cache": std::env::var("C28_EXTRA_CACHE").ok()}),
            writer_layout: Vec::new(), reader_layout: Vec::new(),
        };
        let NoteBrains { spec, reader: b, rstore: mut store_r, writer: w, wstore: mut store_w } = NoteBrains::build(spec);
        let ck_name = format!("{store_s}_{arm}{}_seed{seed}", if visited { "vis" } else { "" });
        // C28_LOAD=<root>: this arm's saved brains (<root>/<name>, as
        // C28_SAVE wrote them) in place of training; eval only.
        let loaded = std::env::var("C28_LOAD").ok().map(|root| {
            let l = NoteBrains::load(&std::path::Path::new(&root).join(&ck_name)).unwrap_or_else(|e| panic!("C28_LOAD {root}/{ck_name}: {e}"));
            assert_eq!((l.spec.writer_layout.clone(), l.spec.reader_layout.clone()), (spec.writer_layout.clone(), spec.reader_layout.clone()), "C28_LOAD: another build");
            assert_eq!((l.spec.seed, l.spec.write_ticks, l.spec.question_ticks, l.spec.store), (spec.seed, spec.write_ticks, spec.question_ticks, spec.store), "C28_LOAD: another run's settings");
            store_r.data = l.rstore.data;
            store_w.data = l.wstore.data;
            println!("{arm:5} loaded {root}/{ck_name} (no training)");
        }).is_some();
        let steps = if loaded { 0 } else { steps };
        let train_w = matches!(store, Store::Iso | Store::Seq | Store::Ctx);
        let (n_r, n_w) = (store_r.data.len(), store_w.data.len());
        let (mut ar1, mut ar2) = (vec![0.0f32; n_r], vec![0.0f32; n_r]);
        let (mut aw1, mut aw2) = (vec![0.0f32; n_w], vec![0.0f32; n_w]);
        let mut rng = SimpleRng::new(0xC28_00 + seed);
        let (t1, mut lsum, mut lcount) = (Instant::now(), 0.0f32, 0usize);
        // C28g: training questions whose hop 2 the visited mask removed.
        let (mut n_lost, mut n_seen) = (0usize, 0usize);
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
                // CHAINN (C28g): fed its own tick-1 pick, snapped, held fixed
                // (C27e's recipe); CHAIN: the gold hop-1 entry. The fed entry
                // is the one the visited mask removes from tick 2 on.
                let (force, fed) = if chainn { let (e, f) = snap_pick(&mut tape, &lr_leaves, &b, q, &entries, d, snap); (f, e) }
                    else if chain { (Force::Gold(q.hop1), q.hop1) } else { (Force::Own, 0) };
                let vis = (visited && chain).then_some(fed);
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
                // Ticks 2.. with the visited entry masked (C28g); none without.
                let mvis = |t: usize| if t > 0 { vis } else { None };
                let per: Vec<(Vec<f32>, f32)> = (0..k).map(|t| {
                    let s = tick_scores(&a[t * m * cn..(t + 1) * m * cn], &spans, cn, mvis(t));
                    let z: f32 = s.iter().sum::<f32>().max(1e-12);
                    let l = -(s[target(t)] / z).max(1e-9).ln();
                    (s, l)
                }).collect();
                // A masked hop 2 (tick 1 picked it, or hop 1 = hop 2) has no
                // hop-2 loss: only tick 1's term is kept.
                let lost = vis.is_some_and(|v| v == q.hop2);
                n_lost += lost as usize;
                n_seen += 1;
                let weights: Vec<(usize, f32)> = if chain && lost { vec![(0, 0.5)] } else if chain {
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
                    let at_t = &a[t * m * cn..(t + 1) * m * cn];
                    match mvis(t) {
                        None => pointer_seed(&mut seed_g[at..at + m * cn], &per[t].0, &spans, cn, target(t), wt),
                        Some(v) => {
                            let (a1, s1) = mask_att(at_t, spans[v], cn);
                            let mut g1 = vec![0.0f32; m * cn];
                            pointer_seed(&mut g1, &per[t].0, &spans, cn, target(t), wt);
                            for (x, g) in seed_g[at..at + m * cn].iter_mut().zip(mask_grad(&g1, &a1, &s1, spans[v], cn)) { *x += g; }
                        }
                    }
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

        if visited && chain && !loaded {
            println!("{arm:5} visited mask removed hop 2 from {n_lost} of {n_seen} training questions ({:.1}%)", 100.0 * n_lost as f32 / n_seen.max(1) as f32);
        }
        // C28_SAVE=<root>: the trained brains to <root>/<name> (notes
        // checkpoint: brains.json, writer.bin, reader.bin).
        let saved = std::env::var("C28_SAVE").ok().map(|root| {
            let dir = std::path::Path::new(&root).join(&ck_name);
            notes::save_checkpoint(&dir, &spec, &store_w, &store_r).unwrap_or_else(|e| panic!("C28_SAVE {}: {e}", dir.display()));
            println!("{arm:5} saved {}", dir.display());
            dir
        });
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
            // C28g: CHAINN adds "snap" (its trained feed); C28_SNAP_EVAL adds
            // "snap-<x>" on any loop. With C28_VISITED, every kind masks its
            // fed entry from tick 2 (gold: hop 1; the rest: tick 1's top
            // entry, which every snap lies in). "own" (soft feed): the mask
            // is on the score only; its fed read is the unmasked pointer's.
            let mut kinds: Vec<String> = ["own", "hard-own", "gold", "blank"].map(String::from).to_vec();
            if chainn { kinds.push("snap".into()); }
            if chain { for s in &snap_eval { kinds.push(format!("snap-{}", s.tag())); } }
            // top = fed entry, and hop 2 @1 with the fed entry left out, on
            // the unmasked scores (C27c's diagnostics), printed for C28g runs.
            let fedstats = visited || chainn || !snap_eval.is_empty();
            let (mut on_fed, mut excl) = (vec![vec![0usize; ks.len()]; kinds.len()], vec![vec![0usize; ks.len()]; kinds.len()]);
            let mut hits = vec![vec![0usize; ks.len()]; kinds.len()];
            let (mut fwd_hits, mut fwd_n) = (vec![vec![0usize; ks.len()]; kinds.len()], 0usize);
            let (mut nq, mut h1, mut t1h2) = (0usize, 0usize, 0usize);
            for e in lo..hi {
                let ep = &all[e];
                let entries = write(&mut ea, &pw, &w, ep, d, wticks, store);
                for (qi, q) in ep.qs.iter().enumerate() {
                    let (atts, _, spans, cn) = ticks(&mut ea, &p, &b, q, &entries, 16, d, Force::Own);
                    let top = |atts: &[Tensor], kk: usize| argsort(&cand_scores(&atts[kk - 1].data, &spans, cn))[0];
                    // The top with entry `vis` masked from tick 2 (C28g).
                    let top_v = |atts: &[Tensor], kk: usize, vis: Option<usize>| argsort(&tick_scores(&atts[kk - 1].data, &spans, cn, if kk > 1 { vis } else { None }))[0];
                    let t1 = top(&atts, 1);
                    h1 += (t1 == q.hop1) as usize;
                    t1h2 += (t1 == q.hop2) as usize;
                    let fwd = q.hop1 < q.hop2;
                    nq += 1;
                    fwd_n += fwd as usize;
                    let mut row = serde_json::json!({"group": group, "e": e, "q": qi, "hop1": q.hop1, "hop2": q.hop2, "tick1": t1});
                    for (kj, kind) in kinds.iter().enumerate() {
                        let kind = kind.as_str();
                        let (a, fed) = match kind {
                            "own" => (atts.clone(), t1),
                            "hard-own" => (ticks(&mut ea, &p, &b, q, &entries, 16, d, Force::Gold(t1)).0, t1),
                            "gold" => (ticks(&mut ea, &p, &b, q, &entries, 16, d, Force::Gold(q.hop1)).0, q.hop1),
                            "blank" => (ticks(&mut ea, &p, &b, q, &entries, 16, d, Force::Blank).0, t1),
                            _ => {
                                let s = kind.strip_prefix("snap-").map_or(snap, Snap::parse);
                                let (e, f) = snap_pick(&mut ea, &p, &b, q, &entries, d, s);
                                debug_assert_eq!(e, t1);
                                (ticks(&mut ea, &p, &b, q, &entries, 16, d, f).0, e)
                            }
                        };
                        let vis = visited.then_some(fed);
                        let hv: Vec<bool> = ks.iter().map(|&kk| top_v(&a, kk, vis) == q.hop2).collect();
                        for (ki, &h) in hv.iter().enumerate() {
                            hits[kj][ki] += h as usize;
                            if fwd { fwd_hits[kj][ki] += h as usize; }
                        }
                        if fedstats {
                            for (ki, &kk) in ks.iter().enumerate() {
                                let s = cand_scores(&a[kk - 1].data, &spans, cn);
                                on_fed[kj][ki] += (argsort(&s)[0] == fed) as usize;
                                let te = (0..s.len()).filter(|&j| j != fed).max_by(|&x, &y| s[x].total_cmp(&s[y])).unwrap();
                                excl[kj][ki] += (te == q.hop2) as usize;
                            }
                        }
                        row[kind] = serde_json::json!(hv);
                    }
                    perq.push(row);
                }
            }
            let pc = |x: usize, n: usize| 100.0 * x as f32 / n.max(1) as f32;
            println!("{arm:5} [{group}] {nq} questions, tick 1 hop1 @1 {:5.1}", pc(h1, nq));
            // C28g: tick 1 already on hop 2 (what the visited mask then removes).
            if fedstats { println!("{arm:5} [{group}] tick 1 on hop2 @1 {:5.1}", pc(t1h2, nq)); }
            for (kj, kind) in kinds.iter().enumerate() {
                let fmt = |h: &[usize], n: usize| ks.iter().zip(h).map(|(kk, &x)| format!("K{kk} {:.1}", pc(x, n))).collect::<Vec<_>>().join("  ");
                println!("{arm:5} [{group}] {kind:8} hop2 @1: {}", fmt(&hits[kj], nq));
                println!("{arm:5} [{group}] {kind:8} hop2 @1 (hop1 first, {fwd_n}): {}", fmt(&fwd_hits[kj], fwd_n));
                if fedstats {
                    println!("{arm:5} [{group}] {kind:8} top=fed (unmasked): {}", fmt(&on_fed[kj], nq));
                    println!("{arm:5} [{group}] {kind:8} hop2 @1 excl fed (unmasked): {}", fmt(&excl[kj], nq));
                }
            }
        }
        // C28_SAVE: reload the checkpoint through the library and check it
        // writes and reads as this run does, on the first C28_CHECK_N (2)
        // [new] test episodes: the entries, tick 1's top (hop 1), and the
        // top at tick C28_SAVE_K fed tick 1's entry with that entry masked
        // (hop 2: the library's chase vs this eval's hard-own feed with
        // C28g's after-the-fact mask).
        if let Some(dir) = &saved {
            let l = NoteBrains::load(dir).expect("reload the checkpoint");
            let n = env("C28_CHECK_N", 2) as usize;
            let (mut same1, mut same2, mut nq, mut ediff) = (0usize, 0usize, 0usize, 0.0f32);
            for e in n_train + 16..(n_train + 16 + n).min(all.len()) {
                let ep = &all[e];
                let entries = write(&mut ea, &pw, &w, ep, d, wticks, store);
                let lib: Vec<Vec<f32>> = ep.lines.iter().map(|li| l.write(&li.rows, li.n)).collect();
                for (a, x) in entries.iter().zip(&lib) {
                    assert_eq!(a.data.len(), x.len());
                    ediff = ediff.max(a.data.iter().zip(x).map(|(u, v)| (u - v).abs()).fold(0.0, f32::max));
                }
                let lib_refs: Vec<&[f32]> = lib.iter().map(|v| v.as_slice()).collect();
                for q in &ep.qs {
                    let (atts, _, spans, cn) = ticks(&mut ea, &p, &b, q, &entries, 1, d, Force::Own);
                    let t1 = top(&cand_scores(&atts[0].data, &spans, cn));
                    let a2 = ticks(&mut ea, &p, &b, q, &entries, save_k, d, Force::Gold(t1)).0;
                    let h2 = top(&tick_scores(&a2[save_k - 1].data, &spans, cn, Some(t1)));
                    let hs = l.read(&q.rows, q.n, &lib_refs, 2);
                    same1 += (hs[0].pick == t1) as usize;
                    same2 += (hs[1].pick == h2) as usize;
                    nq += 1;
                }
            }
            println!("{arm:5} reload check ({nq} questions): entries max |diff| {ediff:.2e}; library hop 1 = tick-1 top {same1}/{nq}, hop 2 = masked top at K{save_k} {same2}/{nq}");
        }
        if let Ok(dir) = std::env::var("C28_DUMP") {
            std::fs::create_dir_all(&dir).unwrap();
            let arm = if visited { format!("{arm}vis") } else { arm.to_string() };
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

#[cfg(test)]
mod tests {
    use super::*;
    use modgrad_lm_memory_bench::pointer::pointer_loss;
    use modgrad_ctm::cmm::ParamStore;

    /// Question rows 0..3, then entries of 4, 4 and 3 rows; 2 slots.
    fn spans() -> Vec<(usize, usize)> { vec![(3, 7), (7, 11), (11, 14)] }
    const C: usize = 14;

    fn att(hot: &[(usize, f32)]) -> Vec<f32> {
        let mut a = vec![0.01f32; 2 * C];
        for &(j, v) in hot { a[j] = v; a[C + j] = v; }
        a
    }

    fn softmax_rows(sc: &[f32], c: usize) -> Vec<f32> {
        sc.chunks(c).flat_map(|r| {
            let mx = r.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let e: Vec<f32> = r.iter().map(|x| (x - mx).exp()).collect();
            let z: f32 = e.iter().sum();
            e.into_iter().map(move |x| x / z)
        }).collect()
    }

    #[test]
    fn snap_picks_the_right_rows() {
        let sp = spans();
        // Entry 1 wins on the sum (rows 8, 9, 10), but the single largest
        // row is a question row (1), then entry 0's row 5.
        let a = att(&[(1, 0.9), (5, 0.5), (8, 0.3), (9, 0.35), (10, 0.3)]);
        let (e, w) = snap_weights(&a, &sp, C, None, 0, Snap::Entry);
        assert_eq!(e, 1);
        assert_eq!(&w[7..11], &[0.25; 4]);
        assert_eq!(w.iter().sum::<f32>(), 1.0);
        let (e, w) = snap_weights(&a, &sp, C, None, 0, Snap::Row);
        assert_eq!(e, 1);
        assert_eq!(w.iter().position(|&x| x == 1.0), Some(9), "the top entry's own most-attended row, not the global max (1 or 5)");
        assert_eq!(w.iter().sum::<f32>(), 1.0);
        // Shared: row 8 of the top entry is the one that recurs in entry 2
        // (row 12); question row 0 matches entry 1's other rows exactly but
        // is not an entry, so it does not count.
        let d = 3;
        let mut x = vec![0.0f32; C * d];
        let set = |x: &mut Vec<f32>, j: usize, v: [f32; 3]| x[j * d..(j + 1) * d].copy_from_slice(&v);
        for j in 0..C { set(&mut x, j, [0.0, 0.0, 1.0 + j as f32]); }
        for j in 7..11 { set(&mut x, j, [1.0, 0.0, 0.0]); }
        set(&mut x, 8, [0.0, 1.0, 0.0]);
        set(&mut x, 12, [0.0, 2.0, 0.1]);
        set(&mut x, 0, [1.0, 0.0, 0.0]);
        let (e, w) = snap_weights(&a, &sp, C, Some(&x), d, Snap::Shared);
        assert_eq!((e, w.iter().position(|&v| v == 1.0)), (1, Some(8)));
        // Moving the attention moves the pick.
        let b = att(&[(4, 0.4), (5, 0.3), (6, 0.45)]);
        assert_eq!(snap_weights(&b, &sp, C, None, 0, Snap::Row).1.iter().position(|&v| v == 1.0), Some(6));
        assert_eq!(snap_weights(&b, &sp, C, None, 0, Snap::Entry).0, 0);
    }

    /// The mask is the softmax with the visited span's logits at −∞.
    #[test]
    fn mask_is_a_minus_infinity_logit_mask() {
        let sp = spans();
        let sc: Vec<f32> = (0..2 * C).map(|i| ((i * 7 % 13) as f32) * 0.3 - 1.5).collect();
        let a = softmax_rows(&sc, C);
        let (am, s) = mask_att(&a, sp[1], C);
        let mut scm = sc.clone();
        for h in 0..2 { for j in 7..11 { scm[h * C + j] = f32::NEG_INFINITY; } }
        let want = softmax_rows(&scm, C);
        for (x, y) in am.iter().zip(&want) { assert!((x - y).abs() < 1e-6, "{x} vs {y}"); }
        for h in 0..2 {
            assert!(am[h * C + 7..h * C + 11].iter().all(|&x| x == 0.0), "masked entry gets exactly zero attention");
            assert!((am[h * C..(h + 1) * C].iter().sum::<f32>() - 1.0).abs() < 1e-6);
            assert!(s[h] < 1.0 && s[h] > 0.0);
        }
        assert_eq!(tick_scores(&a, &sp, C, Some(1))[1], 0.0);
        assert_eq!(tick_scores(&a, &sp, C, None), cand_scores(&a, &sp, C));
    }

    /// The training seed through the mask is the gradient of the masked loss,
    /// by central differences on the logits, and exactly zero on the masked
    /// entry's logits (through the softmax backward).
    #[test]
    fn masked_seed_is_the_gradient_and_zero_on_the_visited_entry() {
        let sp = spans();
        let (v, target, w) = (0usize, 2usize, 0.25f32);
        let loss = |sc: &[f32]| w * pointer_loss(&tick_scores(&softmax_rows(sc, C), &sp, C, Some(v)), target);
        let sc: Vec<f32> = (0..2 * C).map(|i| ((i * 5 % 11) as f32) * 0.25 - 1.0).collect();
        let a = softmax_rows(&sc, C);
        // The bench's path: seed w.r.t. the masked attention, then mask_grad.
        let (a1, s1) = mask_att(&a, sp[v], C);
        let mut g1 = vec![0.0f32; 2 * C];
        pointer_seed(&mut g1, &cand_scores(&a1, &sp, C), &sp, C, target, w);
        let g = mask_grad(&g1, &a1, &s1, sp[v], C);
        // Softmax backward to the logits, per slot row.
        let dsc: Vec<f32> = (0..2).flat_map(|h| {
            let (ar, gr) = (&a[h * C..(h + 1) * C], &g[h * C..(h + 1) * C]);
            let dot: f32 = ar.iter().zip(gr).map(|(x, y)| x * y).sum();
            (0..C).map(move |j| ar[j] * (gr[j] - dot)).collect::<Vec<_>>()
        }).collect();
        for h in 0..2 {
            assert!(g[h * C + 3..h * C + 7].iter().all(|&x| x == 0.0), "no seed on the visited entry");
            for j in 3..7 { assert!(dsc[h * C + j].abs() < 1e-7, "visited logit gradient {}", dsc[h * C + j]); }
        }
        let eps = 1e-2f32;
        for i in 0..sc.len() {
            let (mut p, mut q) = (sc.clone(), sc.clone());
            p[i] += eps;
            q[i] -= eps;
            let fd = (loss(&p) - loss(&q)) / (2.0 * eps);
            assert!((fd - dsc[i]).abs() < 2e-3 * (1.0 + fd.abs()), "logit {i}: analytic {} fd {fd}", dsc[i]);
        }
    }

    /// Why the mask can sit outside the brain: with a forced feed (and no
    /// inhibition) the pointer at tick t reaches nothing at later ticks, so
    /// the core's state is the same whatever the pointer's query weights.
    /// Fed its own read instead, it is not (so the test can fail).
    #[test]
    fn forced_feed_cuts_the_pointer_out_of_the_loop() {
        let d = 16;
        let mut rng = SimpleRng::new(7);
        let mut store = ParamStore::new();
        let b = Brain::<CmmMemory>::build(brain_cfg(d), &CmmConfig { m_l: 8, blocks: 1, heads: 4, ..Default::default() }, &mut store, &mut rng)
            .with_feed_proj(&mut store, &mut rng);
        let c = 9;
        let rows: Vec<f32> = (0..c * d).map(|i| ((i * 37 % 101) as f32) / 50.0 - 1.0).collect();
        let pq = store.entries.iter().find(|e| e.name == "brain.write.ptr.q.w").unwrap();
        let (off, n) = (pq.offset, pq.rows * pq.cols);
        let run = |store: &ParamStore, forced: bool| -> Vec<Vec<f32>> {
            let mut ea = Eager;
            let p = store.lift(&mut ea);
            let x = ea.constant(Tensor::from_slice(&rows, c, d));
            let mut st = b.init(&mut ea, &p, 1);
            let w: Vec<f32> = (0..c).map(|j| if (3..6).contains(&j) { 1.0 / 3.0 } else { 0.0 }).collect();
            let force = forced.then(|| b.read_with(&mut ea, &p, &x, 1, c, &w));
            b.chunk_ticks_swap(&mut ea, &p, &mut st, &x, 1, c, 4, true, force).0.into_iter().map(|(_, z)| z.data).collect()
        };
        let mut moved = store.clone();
        for i in off..off + n { moved.data[i] += 0.5 * ((i % 7) as f32 - 3.0); }
        assert_eq!(run(&store, true), run(&moved, true), "forced: z never sees the pointer");
        let (a, bb) = (run(&store, false), run(&moved, false));
        assert_eq!(a[0], bb[0], "tick 1 never sees it");
        assert_ne!(a[3], bb[3], "own feed: the pointer's read reaches tick 2 on");
    }
}
