//! `maze_cmp` — M-cmp (docs/design/maze-flat-vs-spatial.md): the flat-token CTM
//! (`ctm_core::CtmModel` + `FlatEncoder`) against the spatial CTM (S2) on S2's
//! exact mazes, scored by walk-solve.
//!
//!   maze_cmp params                                   # parameter counts, no training
//!   maze_cmp run --seed S [--steps N] [--out DIR]     # train + evaluate one seed
//!   maze_cmp report DIR                               # tables + verdict from DIR/maze_cmp_s*.json
//!
//! A run with `--steps` other than 4000 is a pilot (marked in its JSON; never
//! counted by `report`).
//!
//! PRE-REGISTRATION (2026-10-31, before any number of this comparison; the
//! arms, metric, decision rule and VOID conditions are the doc's and are not
//! restated here, only the details the doc left open and what the reference
//! says). Choices made before the timing pilot:
//! - Reference (read from the modgrad-maze worktree, branch
//!   `maze-label-fraction`, commit 0fa0e4e, `examples/maze_spatial.rs` and
//!   `runs/maze_spatial_s2/report.md`, result commit 4acbda7): S2_spatial_11,
//!   ConvCtm, 27,522 params (all of it: conv backbone, core, readout), ticks
//!   uniform in [20, 40] per batch, 4000 AdamW steps x batch 16 mazes
//!   (= 64,000 maze presentations), lr 1e-3, warmup 200, cosine, clip 1.0,
//!   seeds 0 1 2. TRAINING DATA IS THE 11x11 v1 POOL ONLY (10,000 mazes,
//!   distance 4-16, seed 0x7EA1_0001) with a random dihedral transform per
//!   draw. The doc calls 11x11 and 17x17 "the training sizes"; per S2's code
//!   only 11x11 is trained and 17x17 (17s, distance 4-16) is held out. "S2's
//!   exact training mazes (same sizes ...)" is followed as written: the flat
//!   arm trains on 11x11 only, so the position-embedding rows used by 17x17
//!   and larger boards (anything outside the top-left 11x11, other than the
//!   wall pad) are never trained. That is a property of the pre-registered
//!   arm and is why the doc's prediction (17x17 falls short) is not a surprise
//!   by construction; it is stated here so the result is not misread.
//! - Pools: `tasks::maze_pool::s2_pools` (copy of the reference generator;
//!   `pools_match_the_reference_hashes` pins them to hashes printed by the
//!   reference `maze_spatial::data` itself, built and run from the worktree
//!   via a throwaway crate in /tmp that include!s the reference file). Held-out
//!   sets: 11s (1000), 17s (1000), 25a (300), 33a (300).
//! - Parameters = total trainable count as `Model` reports it: core_params()
//!   (includes start_activated/start_trace, which the batched backward does
//!   not train) + task_params() (FlatEncoder table + bias + head). S2's 27,522
//!   is a total too. Band 24,770..=30,274. The encoder table is 1089 x 4 x
//!   d_obs, so d_obs is tiny; sizes are in `SIZE` below and `params` prints
//!   the counts. Fixed before the pilot.
//! - Canvas 33x33, top-left aligned, pixel (2y+1, 2x+1) is cell (y, x): token
//!   0 wall/pad, 1 open, 2 current cell, 3 goal. Moves use the reference
//!   convention (0 up, 1 down, 2 left, 3 right), for labels, walk and verifier.
//! - Training examples: each of the 16 mazes of a step (random pool index,
//!   random dihedral transform, as in S2) contributes ALL its shortest-path
//!   cells except the goal (cell -> BFS next move), so a step is 16 mazes
//!   (~200 cells) and 4000 steps present exactly 64,000 mazes, the same as S2;
//!   no wall-clock fallback. Loss: CE of the move at tick K = 8 only (ticks
//!   1..7 unsupervised; per-tick accuracy is reported). Optimiser: CtmModel's
//!   AdamW (clip 1.0), lr 1e-3, warmup 200, cosine to 0, same as S2.
//! - Walk (the doc's): from the start the model predicts a move at tick 8,
//!   the walker moves; fail on a wall/edge, a revisited cell, or more than 2x
//!   the BFS shortest length; success iff the goal is reached and `verify`
//!   accepts the moves. No solver, no fallback.
//! - Comparison numbers: S2's walk-solve at its primary budget 4*side ticks
//!   (11s: 44, 17s: 68, 25a: 100, 33a: 132), 3-seed means 99.4 / 96.6 / 88.8
//!   / 76.6; YES needs flat >= 94.4 at 11x11 and >= 91.6 at 17x17. maze_dt is
//!   an exact-mask metric (not walk-solve), shown for reference only.
//! - Size (chosen from `params` counts only, before any training): CtmSize
//!   { d_model 32, d_input 32, d_obs 4, d_feat 32, memory_length 4,
//!   synapse_depth 1 }: core 10,560 + encoder/head 17,560 = 28,120 params,
//!   +2.2% of S2's 27,522 (rejected for the band: d_model 32/d_input 16 =
//!   23,224, d_input 16 with memory 8 = 24,376, d_model 40 = 24,528; d_model 48
//!   d_input 32 = 31,368). The 17,424-weight encoder table is 62% of it.
//! - Compute gate: 3 seeds locally only if one seed (train + eval) is about 3
//!   hours or less on 4 threads, else the plan is reported and bkk07 is the
//!   user's to launch.
//! - TIMING PILOT (disclosed; seed 100, never counted): 300 steps = 2.5 s train
//!   (8.5 ms/step, ~200 cells per step) + 2.1 s eval on the four sets, 4 threads
//!   (`MODGRAD_BACKEND=cpu RAYON_NUM_THREADS=4 nice -n 19`). A seed is ~40 s,
//!   far inside the gate, so all 3 seeds run locally. I also ran seed 100 at
//!   the full 4000 steps as a pipeline check before seeds 0-2 (loss_ema 1.386
//!   -> 1.229, 11s walk-solve 1.9%); nothing in this header or the code was
//!   changed after seeing it except adding this paragraph.
//!
//! RESULT M-cmp (2026-10-31; results/maze_cmp.jsonl, seeds 0 1 2; 4000 steps x
//! 16 mazes = 64,000 mazes presented per seed, ~553k path cells; 28,120 params
//! against S2's 27,522, +2.2%, in band; pools match the reference hashes; all
//! seeds ran; ~40 s per seed): NO. Valid (no VOID condition).
//! Walk-solve %, mean (s0 s1 s2); S2 = spatial CTM at 4*side ticks; maze_dt is
//! an exact-mask metric, so only indicative:
//!   set   flat                    S2 spatial               maze_dt
//!   11s   2.7  (2.8 4.0 1.4)      99.4 (99.9 99.8 98.5)    100.0
//!   17s   0.3  (0.3 0.3 0.3)      96.6 (97.3 97.7 94.9)     99.7
//!   25a   0.0  (0 0 0)            88.8 (89.3 89.0 88.0)     66.6
//!   33a   0.0  (0 0 0)            76.6 (77.3 80.0 72.3)     37.2
//! - Rule: YES needs flat >= 94.4 at 11x11 and >= 91.6 at 17x17; flat is 2.7
//!   and 0.3, 92 and 96 points short.
//! - Next-move accuracy at tick 8 (seed mean; chance ~0.25): 11s 0.428, 17s
//!   0.289, 25a 0.262, 33a 0.254. Per tick 1..8 on 11s: 0.310 0.312 0.332
//!   0.344 0.345 0.368 0.406 0.428 (ticks 1..7 are unsupervised, yet accuracy
//!   rises monotonically with ticks, tick 1 already above chance).
//! - Prediction (NO; "close at 11x11, short at 17x17") was half wrong: the
//!   verdict held, but the flat arm is not close at 11x11 either (2.7%).
//! - Read this as "this recipe at this budget", not "a flat core cannot": the
//!   flat arm is far from converged (final loss_ema 1.12, 1.19, 1.31 against
//!   ln 4 = 1.386; 11s accuracy 0.34-0.49 across seeds) and 62% of its
//!   parameters are the position-embedding table. 17x17 and up are out of
//!   distribution by construction (see the training-sizes note above), so
//!   their near-zero is as the doc expected; the 11x11 collapse is the
//!   informative number. Per the rule none of that changes the verdict.
//!
//! ===========================================================================
//! M-CMP2 PRE-REGISTRATION (2026-11-01, before any M-cmp2 number; the claim is
//! docs/design/grown-not-designed.md §3 "M-cmp2" under decision D1, unchanged):
//! the flat CTM core fed through a SHARED LOCAL ENCODER, parameter-matched to S2
//! (+-10% of 27,522 total, band 24,770..=30,274), on S2's exact mazes with the
//! same walk-solve metric: YES if within 10 points of S2 at 11x11, i.e. mean over
//! 3 seeds >= 99.4 - 10 = 89.4% walk-solve on the 1000 held-out 11s mazes. NO
//! otherwise. VOID if the total parameter count misses the band, the pools stop
//! matching the reference hashes, or any seed fails to run. 17x17 and larger are
//! reported, not judged. This separates "the core cannot" from "the encoder
//! starved it": a YES says the M-cmp NO was the position table; a NO says a flat
//! single-vector core is the limit at this budget even with a fair encoder.
//! Run with `--encoder shared` (the flat arm, `--encoder flat`, is M-cmp unchanged).
//!
//! Everything else is as M-cmp: S2's training mazes (11x11 v1 pool, random
//! dihedral per draw), 4000 steps x 16 mazes = 64,000 maze presentations, all
//! shortest-path cells per maze as examples, K = 8 (loss at tick 8 only), AdamW
//! lr 1e-3 warmup 200 cosine clip 1.0, seeds 0 1 2, the walk definition, the
//! held-out sets 11s/17s/25a/33a, the 33x33 token canvas (0 wall/pad, 1 open,
//! 2 current cell, 3 goal) as the encoder's input.
//!
//! Encoder design (fixed before any run; `SharedEncoder`):
//! - Input: the same 33x33 token canvas. The encoder crops to the bounding box
//!   of the non-wall tokens grown by 1 pixel (= the maze with its border wall),
//!   so the output does not depend on where the maze sits on the canvas
//!   (tested: shifting the canvas content leaves the observation unchanged).
//! - Per-pixel: a shared 4-token embedding (c = 16 channels), then three
//!   residual 3x3 conv blocks h <- h + GELU(conv(h) + b), dilations 1, 2, 4,
//!   zero padding at the crop edge, one weight set per block applied identically
//!   at every pixel. No normalisation layer. Receptive field of a pixel after the
//!   stack: +-7 pixels = +-3.5 cells, i.e. a cell at the middle of a 5x5-cell
//!   (11x11-pixel) maze sees the whole maze through the conv stack.
//! - HOW THE PER-CELL FEATURES REACH THE CORE (the choice the task asked to
//!   state): a cell-at-marker READ, not attention. The observation is one
//!   linear map (no nonlinearity) of the concatenation of (a) the final feature
//!   vector at the CURRENT-cell pixel (token 2), (b) at the GOAL pixel (token 3),
//!   (c) the mean of the final features over the crop, and (d) the goal-minus-
//!   current offset (dy, dx) in pixels / 16. (a) and (b) are gathers at the
//!   markers, (c) is a pool, (d) is translation-INVARIANT (a difference), not a
//!   position table. Width 3c + 2 = 50 -> d_obs = 32 (1,632 params). The core
//!   then reads that fixed 32-vector exactly as it read the flat arm's.
//! - Position code: none. Position-indexed parameters = 0, so the shared
//!   fraction is 1.000 (D1 needs >= 0.9; asserted by test
//!   `shared_encoder_is_at_least_ninety_percent_shared` and at the start of
//!   every `run`, and written into the result JSON).
//! - Because the core is single-token (ctm_core.rs header), the core cannot
//!   itself pass messages over the lattice; all lattice computation is the
//!   encoder's 3 conv blocks. That is the design under test, not a handicap added.
//! - Core and sizes (chosen from `maze_cmp params shared ...` counts only, before
//!   any training): CtmSize { d_model 64, d_input 32, d_obs 32, d_feat 32,
//!   memory_length 4, synapse_depth 1 } + c = 16: core 18,464 + encoder 8,656
//!   (embed 64, convs 6,960, readout 1,632) + head 132 = 27,252 total, -1.0% vs
//!   S2's 27,522, in band. The core, not the encoder, gets the freed budget (claim
//!   6: sharing makes the encoder cheap). Rejected: d_model 32 = 20,244 (-26.4%),
//!   d_model 48 = 23,492 (-14.6%), d_model 64 with d_input 48 = 34,564 (+25.6%),
//!   d_model 96 = 36,308, d_model 64 with c = 20 = 31,552 (+14.6%); in band but
//!   not chosen: d_model 64 memory 8 = 29,556 (+7.4%), d_model 48 c = 20 = 27,792
//!   (+1.0%; the chosen core:encoder split follows the sentence above).
//! - Backward: hand-written (conv, residual, gather, pool, readout). Pinned by an
//!   encoder-only finite-difference test and an end-to-end one through the CTM
//!   core and head (`shared_*_backward_matches_finite_differences`); a mutation
//!   of the pool gradient fails both. `SharedCtm` duplicates the glue of
//!   `ctm_core::CtmModel` (and uses its public weights) instead of editing
//!   ctm_core.rs, which is under concurrent edit.
//! - Compute: CPU, `MODGRAD_BACKEND=cpu`, nice 19, RAYON_NUM_THREADS=4, cargo -j2;
//!   if one seed (train + eval) would exceed about 3 hours the plan is reported
//!   and nothing is run.
//! - PREDICTION (written before any run): NO, about 20% YES. The conv stack is
//!   feed-forward and 3 blocks deep; finding a shortest path across a maze with
//!   dead ends is a multi-hop computation, which S2 does by iterating ticks over
//!   the lattice and this arm cannot (its ticks act on one 32-vector). I expect
//!   the arm to beat the table arm clearly (11x11 walk-solve well above 2.7%,
//!   next-move accuracy above the table arm's 0.43) and to land in the tens of
//!   percent, short of 89.4.
//! ===========================================================================
//!
//! RESULT M-cmp2 (2026-11-01; results/maze_cmp.jsonl lines with "encoder":"shared",
//! seeds 0 1 2; 4000 steps x 16 mazes = 64,000 mazes presented per seed; 27,252
//! params against S2's 27,522, -1.0%, in band; shared fraction 1.000; pools match
//! the reference hashes; all seeds ran; ~150 s per seed; nothing in the design
//! above was changed after seeing any number; a 100-step timing pilot, seed 100,
//! never counted, gave 5.9% on 11s): NO. Valid (no VOID condition).
//! Walk-solve %, mean (s0 s1 s2); S2 at 4*side ticks; maze_dt is an exact-mask
//! metric, indicative only:
//!   set   shared (M-cmp2)         flat table (M-cmp)  S2 spatial               maze_dt
//!   11s   53.5 (51.9 54.0 54.6)    2.7                 99.4 (99.9 99.8 98.5)    100.0
//!   17s   34.6 (35.4 35.0 33.4)    0.3                 96.6 (97.3 97.7 94.9)     99.7
//!   25a    7.1 (6.3 8.7 6.3)       0.0                 88.8 (89.3 89.0 88.0)     66.6
//!   33a    3.6 (3.7 3.0 4.0)       0.0                 76.6 (77.3 80.0 72.3)     37.2
//! - Rule: YES needs shared >= 89.4 at 11x11; it is 53.5, 35.9 points short.
//! - Next-move accuracy at tick 8 (seed mean; chance ~0.25): 11s 0.875, 17s 0.827,
//!   25a 0.647, 33a 0.613 (the table arm: 0.428 / 0.289 / 0.262 / 0.254). Per tick
//!   1..8 on 11s: 0.282 0.359 0.376 0.613 0.628 0.653 0.753 0.875. Final loss_ema
//!   0.292 0.307 0.305 (table arm 1.12-1.31; ln 4 = 1.386).
//! - Prediction (NO, ~20% YES; "well above 2.7%, tens of percent, short of 89.4")
//!   held, including the accuracy claim.
//! - Reading: the encoder was most of the M-cmp collapse (2.7 -> 53.5 at 11x11,
//!   0.3 -> 34.6 at 17x17, and 17x17+ now generalise partly, as a shared encoder
//!   should), but a fair encoder does not close the gap: per-cell accuracy 87.5%
//!   compounds over a ~10-20 move walk into 53.5%, and S2 (iterated lattice ticks)
//!   is 99.4. This is "this encoder (3 feed-forward conv blocks, marker reads) +
//!   single-vector core at this budget", not a proof that no flat core can; the
//!   core's ticks cannot propagate over the lattice here by construction.

use modgrad_ctm::forward::{ctm_backward_typed_batched, ctm_forward_typed_batched, ctm_forward_typed_batched_with_cache};
use modgrad_ctm::synapse::UNetGradsTyped;
use modgrad_ctm::weights::{CtmGradientsTyped, CtmWeightsTyped};
use modgrad_device::backend::tensor::{Cpu, Tensor};
use modgrad_tasks::ctm_core::{CtmModel, CtmSize};
use modgrad_tasks::model::{eval_by_tick, Model};
use modgrad_tasks::nn::{self, argmax, gelu, gelu_grad, AdamHyper, Head, Param};
use rayon::prelude::*;
use modgrad_tasks::tasks::maze_pool::{bfs_route, dihedral, s2_pools, verify, Maze, WAIT};
use modgrad_tasks::{Example, TaskSpec};
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use std::collections::BTreeMap;
use std::path::PathBuf;

const CANVAS: usize = 33;
const K: usize = 8;
const STEPS: usize = 4000;
const BATCH_MAZES: usize = 16;
const LR: f32 = 1e-3;
const WARMUP: usize = 200;
/// S2's total parameter count and the +-10% band.
const S2_PARAMS: usize = 27_522;
const BAND: (usize, usize) = (24_770, 30_274);
const SIZE: CtmSize = CtmSize { d_model: 32, d_input: 32, d_obs: 4, d_feat: 32, memory_length: 4, synapse_depth: 1 };
/// M-cmp2 shared-encoder arm: core size and encoder channels (see the header).
const SHARED_SIZE: CtmSize = CtmSize { d_model: 64, d_input: 32, d_obs: 32, d_feat: 32, memory_length: 4, synapse_depth: 1 };
const SHARED_C: usize = 16;

/// S2 walk-solve at 4*side ticks, 3 seeds (report.md): (set, mean, per seed).
const S2_WALK: [(&str, f64, [f64; 3]); 4] = [
    ("11s", 99.4, [99.9, 99.8, 98.5]),
    ("17s", 96.6, [97.3, 97.7, 94.9]),
    ("25a", 88.8, [89.3, 89.0, 88.0]),
    ("33a", 76.6, [77.3, 80.0, 72.3]),
];
/// maze_dt 3-seed EXACT-mask at 4*side iterations (runs/maze_dt/REPORT.md).
const DT_EXACT: [(&str, f64); 4] = [("11s", 100.0), ("17s", 99.7), ("25a", 66.6), ("33a", 37.2)];

// ---------------------------------------------------------------------------
// M-cmp2: the shared local encoder (D1) and the CTM that carries it.
// ---------------------------------------------------------------------------

/// Dilations of the residual conv blocks (3x3 kernels on the pixel lattice).
const DILS: [usize; 3] = [1, 2, 4];
/// Scale of the relative goal-minus-current offset fed to the readout (pixels / this).
const OFFSET_SCALE: f32 = 16.0;

/// Shape of the shared encoder: channels `c`, observation width `d_obs`.
#[derive(Clone, Copy, Debug)]
struct EncShape {
    c: usize,
    d_obs: usize,
}

impl EncShape {
    /// Readout input: [features at the current cell | at the goal cell | mean over the crop | dy, dx].
    fn d_feat_in(&self) -> usize { 3 * self.c + 2 }
}

/// Translation-equivariant encoder. Tokens -> per-cell embedding -> residual
/// dilated 3x3 convs (shared weights, applied identically at every pixel of
/// the maze crop) -> gather at the current-cell and goal-cell markers, mean
/// over the crop, and the goal-minus-current offset -> one linear map to the
/// fixed-size `d_obs` observation. There is NO per-position table (the
/// position-code budget, <= 10% of encoder params, is spent at 0).
#[derive(Clone)]
struct SharedEncoder {
    shape: EncShape,
    embed: Param,       // [4 tokens x c]
    conv_w: Vec<Param>, // per layer [9 taps x c_in x c_out]
    conv_b: Vec<Param>, // per layer [c]
    read_w: Param,      // [d_obs x d_feat_in]
    read_b: Param,      // [d_obs]
    /// Parameters that are indexed by absolute position (the allowed small additive code). Always 0 here.
    pos_code: usize,
}

struct EncCache {
    h: usize,
    w: usize,
    ids: Vec<u8>,
    hs: Vec<Vec<f32>>, // hs[0] embedding, hs[l+1] after block l
    zs: Vec<Vec<f32>>, // pre-activation of block l
    cur: usize,
    goal: usize,
}

struct EncGrads {
    embed: Vec<f32>,
    conv_w: Vec<Vec<f32>>,
    conv_b: Vec<Vec<f32>>,
}

impl EncGrads {
    fn zeros(e: &SharedEncoder) -> Self {
        Self {
            embed: vec![0.0; e.embed.len()],
            conv_w: e.conv_w.iter().map(|p| vec![0.0; p.len()]).collect(),
            conv_b: e.conv_b.iter().map(|p| vec![0.0; p.len()]).collect(),
        }
    }
    fn add(mut self, o: Self) -> Self {
        let add = |a: &mut [f32], b: &[f32]| a.iter_mut().zip(b).for_each(|(x, y)| *x += y);
        add(&mut self.embed, &o.embed);
        for (a, b) in self.conv_w.iter_mut().zip(&o.conv_w) { add(a, b); }
        for (a, b) in self.conv_b.iter_mut().zip(&o.conv_b) { add(a, b); }
        self
    }
}

/// The bounding box (y0, x0, h, w) of the non-wall tokens, grown by one pixel
/// (the maze's border wall), so the crop is exactly the maze and independent
/// of where on the canvas it sits.
fn crop(tokens: &[u32]) -> (usize, usize, usize, usize) {
    let (mut y0, mut y1, mut x0, mut x1) = (CANVAS, 0, CANVAS, 0);
    for (i, &t) in tokens.iter().enumerate() {
        if t != 0 {
            let (y, x) = (i / CANVAS, i % CANVAS);
            y0 = y0.min(y); y1 = y1.max(y); x0 = x0.min(x); x1 = x1.max(x);
        }
    }
    assert!(y1 >= y0, "empty canvas");
    let (y0, x0) = (y0.saturating_sub(1), x0.saturating_sub(1));
    let (y1, x1) = ((y1 + 1).min(CANVAS - 1), (x1 + 1).min(CANVAS - 1));
    (y0, x0, y1 - y0 + 1, x1 - x0 + 1)
}

/// out[p] = b + sum over the 9 dilated taps in bounds of x[p + tap] . W[tap]   (zero padding).
fn conv_fwd(x: &[f32], wt: &[f32], b: &[f32], h: usize, w: usize, c: usize, dil: usize, out: &mut [f32]) {
    for y in 0..h {
        for xx in 0..w {
            let o = &mut out[(y * w + xx) * c..][..c];
            o.copy_from_slice(b);
            for ky in 0..3usize {
                let yy = y as isize + (ky as isize - 1) * dil as isize;
                if yy < 0 || yy >= h as isize { continue; }
                for kx in 0..3usize {
                    let xs = xx as isize + (kx as isize - 1) * dil as isize;
                    if xs < 0 || xs >= w as isize { continue; }
                    let xi = &x[(yy as usize * w + xs as usize) * c..][..c];
                    let tw = &wt[(ky * 3 + kx) * c * c..][..c * c];
                    for ci in 0..c {
                        let v = xi[ci];
                        let row = &tw[ci * c..][..c];
                        for co in 0..c { o[co] += v * row[co]; }
                    }
                }
            }
        }
    }
}

/// Backward of `conv_fwd`: accumulates dW, db and dx from dz.
#[allow(clippy::too_many_arguments)]
fn conv_bwd(x: &[f32], wt: &[f32], dz: &[f32], h: usize, w: usize, c: usize, dil: usize,
            dw: &mut [f32], db: &mut [f32], dx: &mut [f32]) {
    for y in 0..h {
        for xx in 0..w {
            let d = &dz[(y * w + xx) * c..][..c];
            for co in 0..c { db[co] += d[co]; }
            for ky in 0..3usize {
                let yy = y as isize + (ky as isize - 1) * dil as isize;
                if yy < 0 || yy >= h as isize { continue; }
                for kx in 0..3usize {
                    let xs = xx as isize + (kx as isize - 1) * dil as isize;
                    if xs < 0 || xs >= w as isize { continue; }
                    let base = (yy as usize * w + xs as usize) * c;
                    let xi = &x[base..][..c];
                    let tw = &wt[(ky * 3 + kx) * c * c..][..c * c];
                    let tdw = &mut dw[(ky * 3 + kx) * c * c..][..c * c];
                    let dxi = &mut dx[base..][..c];
                    for ci in 0..c {
                        let v = xi[ci];
                        let row = &tw[ci * c..][..c];
                        let drow = &mut tdw[ci * c..][..c];
                        let mut acc = 0.0f32;
                        for co in 0..c { drow[co] += v * d[co]; acc += row[co] * d[co]; }
                        dxi[ci] += acc;
                    }
                }
            }
        }
    }
}

impl SharedEncoder {
    fn new(shape: EncShape, rng: &mut impl Rng) -> Self {
        let c = shape.c;
        let embed = Param::new((0..4 * c).map(|_| rng.random_range(-1.0f32..1.0)).collect(), true);
        let conv_w = DILS.iter().map(|_| Param::uniform(9 * c * c, 9 * c, rng)).collect();
        let conv_b = DILS.iter().map(|_| Param::zeros(c)).collect();
        let read_w = Param::uniform(shape.d_obs * shape.d_feat_in(), shape.d_feat_in(), rng);
        Self { shape, embed, conv_w, conv_b, read_w, read_b: Param::zeros(shape.d_obs), pos_code: 0 }
    }

    fn params_mut(&mut self) -> Vec<&mut Param> {
        let mut v: Vec<&mut Param> = vec![&mut self.embed];
        v.extend(self.conv_w.iter_mut());
        v.extend(self.conv_b.iter_mut());
        v.push(&mut self.read_w);
        v.push(&mut self.read_b);
        v
    }

    #[cfg(test)]
    fn params_mut_len_max(&mut self) -> usize { self.params_mut().iter().map(|p| p.len()).max().unwrap() }

    fn n_params(&self) -> usize {
        self.embed.len() + self.conv_w.iter().chain(&self.conv_b).map(Param::len).sum::<usize>() + self.read_w.len() + self.read_b.len()
    }

    /// D1: the share of encoder parameters that are position-independent.
    fn shared_fraction(&self) -> f64 { 1.0 - self.pos_code as f64 / self.n_params() as f64 }

    fn forward_one(&self, tokens: &[u32]) -> (Vec<f32>, EncCache) {
        let c = self.shape.c;
        let (y0, x0, h, w) = crop(tokens);
        let n = h * w;
        let mut ids = vec![0u8; n];
        let (mut cur, mut goal) = (usize::MAX, usize::MAX);
        for y in 0..h {
            for x in 0..w {
                let t = tokens[(y0 + y) * CANVAS + x0 + x];
                ids[y * w + x] = t as u8;
                if t == 2 { cur = y * w + x; }
                if t == 3 { goal = y * w + x; }
            }
        }
        assert!(cur != usize::MAX && goal != usize::MAX, "canvas without a current-cell or goal marker");
        let mut h0 = vec![0.0f32; n * c];
        for p in 0..n { h0[p * c..][..c].copy_from_slice(&self.embed.w[ids[p] as usize * c..][..c]); }
        let (mut hs, mut zs) = (vec![h0], Vec::new());
        for (l, &dil) in DILS.iter().enumerate() {
            let mut z = vec![0.0f32; n * c];
            conv_fwd(&hs[l], &self.conv_w[l].w, &self.conv_b[l].w, h, w, c, dil, &mut z);
            let mut hn = hs[l].clone();
            for i in 0..n * c { hn[i] += gelu(z[i]); }
            hs.push(hn);
            zs.push(z);
        }
        let last = &hs[DILS.len()];
        let mut feat = Vec::with_capacity(self.shape.d_feat_in());
        feat.extend_from_slice(&last[cur * c..][..c]);
        feat.extend_from_slice(&last[goal * c..][..c]);
        feat.extend((0..c).map(|j| (0..n).map(|p| last[p * c + j]).sum::<f32>() / n as f32));
        feat.push(((goal / w) as f32 - (cur / w) as f32) / OFFSET_SCALE);
        feat.push(((goal % w) as f32 - (cur % w) as f32) / OFFSET_SCALE);
        (feat, EncCache { h, w, ids, hs, zs, cur, goal })
    }

    /// batch -> (observation [B x d_obs], readout inputs [B x d_feat_in], caches)
    fn forward(&self, batch: &[Example]) -> (Vec<f32>, Vec<f32>, Vec<EncCache>) {
        let (fi, d) = (self.shape.d_feat_in(), self.shape.d_obs);
        let outs: Vec<(Vec<f32>, EncCache)> = batch.par_iter().map(|e| self.forward_one(&e.tokens)).collect();
        let mut feats = Vec::with_capacity(batch.len() * fi);
        let mut caches = Vec::with_capacity(batch.len());
        for (f, c) in outs { feats.extend(f); caches.push(c); }
        let obs = nn::linear_fwd(&feats, &self.read_w.w, &self.read_b.w, batch.len(), fi, d);
        (obs, feats, caches)
    }

    fn backward_one(&self, cache: &EncCache, dfeat: &[f32], g: &mut EncGrads) {
        let c = self.shape.c;
        let n = cache.h * cache.w;
        let l = DILS.len();
        let mut dh = vec![0.0f32; n * c];
        for j in 0..c {
            dh[cache.cur * c + j] += dfeat[j];
            dh[cache.goal * c + j] += dfeat[c + j];
        }
        for p in 0..n { for j in 0..c { dh[p * c + j] += dfeat[2 * c + j] / n as f32; } }
        for i in (0..l).rev() {
            let z = &cache.zs[i];
            let dz: Vec<f32> = (0..n * c).map(|k| dh[k] * gelu_grad(z[k])).collect();
            // dh_i = dh_{i+1} (residual) + conv^T dz
            conv_bwd(&cache.hs[i], &self.conv_w[i].w, &dz, cache.h, cache.w, c, DILS[i], &mut g.conv_w[i], &mut g.conv_b[i], &mut dh);
        }
        for p in 0..n {
            let t = cache.ids[p] as usize;
            for j in 0..c { g.embed[t * c + j] += dh[p * c + j]; }
        }
    }

    /// Accumulates parameter gradients from d_obs [B x d_obs].
    fn backward(&mut self, feats: &[f32], caches: &[EncCache], d_obs: &[f32]) {
        let (fi, d) = (self.shape.d_feat_in(), self.shape.d_obs);
        let b = caches.len();
        let dfeats = nn::linear_bwd(d_obs, feats, &self.read_w.w, &mut self.read_w.g, &mut self.read_b.g, b, fi, d, true);
        let this = &*self;
        let g = (0..b).into_par_iter()
            .fold(|| EncGrads::zeros(this), |mut g, i| { this.backward_one(&caches[i], &dfeats[i * fi..][..fi], &mut g); g })
            .reduce(|| EncGrads::zeros(this), EncGrads::add);
        for (a, b) in self.embed.g.iter_mut().zip(&g.embed) { *a += b; }
        for l in 0..DILS.len() {
            for (a, b) in self.conv_w[l].g.iter_mut().zip(&g.conv_w[l]) { *a += b; }
            for (a, b) in self.conv_b[l].g.iter_mut().zip(&g.conv_b[l]) { *a += b; }
        }
    }
}

/// (weight, grad) pairs of every core tensor the batched backward trains
/// (a copy of `ctm_core::core_pairs`, which is private there and under edit).
fn core_pairs<'a>(w: &'a mut CtmWeightsTyped<Cpu>, g: &'a CtmGradientsTyped<Cpu>, ug: &'a UNetGradsTyped<Cpu>)
    -> Vec<(&'a mut Tensor<Cpu>, &'a Tensor<Cpu>)> {
    let mut v: Vec<(&mut Tensor<Cpu>, &Tensor<Cpu>)> = Vec::new();
    let s = &mut w.synapse;
    v.push((&mut s.first_projection.linear.weight, &ug.first.d_w));
    v.push((&mut s.first_projection.linear.bias, &ug.first.d_b));
    v.push((&mut s.first_projection.ln_gamma, &ug.first.d_gamma));
    v.push((&mut s.first_projection.ln_beta, &ug.first.d_beta));
    for (blk, gb) in s.down_blocks.iter_mut().zip(&ug.downs).chain(s.up_blocks.iter_mut().zip(&ug.ups)) {
        v.push((&mut blk.linear.weight, &gb.d_w));
        v.push((&mut blk.linear.bias, &gb.d_b));
        v.push((&mut blk.ln_gamma, &gb.d_gamma));
        v.push((&mut blk.ln_beta, &gb.d_beta));
    }
    for (t, gt) in s.skip_ln_gamma.iter_mut().zip(&ug.skip_d_gamma) { v.push((t, gt)); }
    for (t, gt) in s.skip_ln_beta.iter_mut().zip(&ug.skip_d_beta) { v.push((t, gt)); }
    v.push((&mut w.nlm_stage1.weights, &g.nlm_s1_w));
    v.push((&mut w.nlm_stage1.biases, &g.nlm_s1_b));
    if let (Some(s2), Some(gw), Some(gb)) = (w.nlm_stage2.as_mut(), g.nlm_s2_w.as_ref(), g.nlm_s2_b.as_ref()) {
        v.push((&mut s2.weights, gw));
        v.push((&mut s2.biases, gb));
    }
    v.push((&mut w.kv_proj.weight, &g.kv_proj_w));
    v.push((&mut w.kv_proj.bias, &g.kv_proj_b));
    v.push((&mut w.kv_ln_gamma, &g.kv_ln_d_gamma));
    v.push((&mut w.kv_ln_beta, &g.kv_ln_d_beta));
    v.push((&mut w.q_proj.weight, &g.q_proj_w));
    v.push((&mut w.q_proj.bias, &g.q_proj_b));
    v.push((&mut w.mha_in_proj.weight, &g.mha_in_w));
    v.push((&mut w.mha_in_proj.bias, &g.mha_in_b));
    v.push((&mut w.mha_out_proj.weight, &g.mha_out_w));
    v.push((&mut w.mha_out_proj.bias, &g.mha_out_b));
    v.push((&mut w.output_proj.weight, &g.out_proj_w));
    v.push((&mut w.output_proj.bias, &g.out_proj_b));
    v
}

/// The same single-pool CTM core as `ctm_core::CtmModel` (its weights are
/// built by `CtmModel::new` and used through the public `w`), with the shared
/// encoder in place of `FlatEncoder`. One task slot. Same optimiser, clip and
/// readout as the flat arm. Duplicated glue (not a change to `ctm_core.rs`)
/// because that file is under concurrent edit.
struct SharedCtm {
    core: CtmModel,
    core_m: Vec<(Vec<f32>, Vec<f32>)>,
    enc: Option<SharedEncoder>,
    head: Option<Head>,
    shape: EncShape,
    hyper: AdamHyper,
}

impl SharedCtm {
    fn new(size: CtmSize, c: usize, seed: u64) -> Self {
        let mut s = Self { core: CtmModel::new(size, seed), core_m: Vec::new(), enc: None, head: None, shape: EncShape { c, d_obs: size.d_obs }, hyper: AdamHyper::new(1e-3) };
        s.reset_optimizer();
        s
    }

    fn tiled_state(&self, batch: usize) -> (Vec<f32>, Vec<f32>) {
        (self.core.w.start_activated.to_vec().unwrap().repeat(batch), self.core.w.start_trace.to_vec().unwrap().repeat(batch))
    }

    fn tick_logits(&mut self, batch: &[Example], k_max: usize, first: usize) -> Vec<Vec<f32>> {
        assert!(first >= 1 && first <= k_max, "ticks are 1-based: {first}..={k_max}");
        let (bsz, df) = (batch.len(), self.core.size.d_feat);
        self.core.w.config.iterations = k_max;
        let (obs, _, _) = self.enc.as_ref().expect("add_task first").forward(batch);
        let (mut act, mut tr) = self.tiled_state(bsz);
        let (preds, _) = ctm_forward_typed_batched(&self.core.w, &mut act, &mut tr, &obs, bsz).unwrap();
        let head = self.head.as_ref().unwrap();
        preds[first - 1..].iter().map(|feat| nn::linear_fwd(feat, &head.w.w, &head.b.w, bsz, df, head.dout)).collect()
    }

    fn loss_and_grads(&mut self, batch: &[Example], k: usize) -> (f32, CtmGradientsTyped<Cpu>, UNetGradsTyped<Cpu>) {
        let (bsz, df, d_obs_n) = (batch.len(), self.core.size.d_feat, self.core.size.d_obs);
        self.core.w.config.iterations = k;
        let (obs, feats, caches) = self.enc.as_ref().expect("add_task first").forward(batch);
        let (mut act, mut tr) = self.tiled_state(bsz);
        let (preds, cache) = ctm_forward_typed_batched_with_cache(&self.core.w, &mut act, &mut tr, &obs, bsz).unwrap();
        let feat = &preds[k - 1];
        let head = self.head.as_mut().unwrap();
        let logits = nn::linear_fwd(feat, &head.w.w, &head.b.w, bsz, df, head.dout);
        let targets: Vec<u32> = batch.iter().map(|e| e.target).collect();
        let (loss, dlog, _) = nn::softmax_ce(&logits, &targets, head.dout);
        let d_feat = nn::linear_bwd(&dlog, feat, &head.w.w, &mut head.w.g, &mut head.b.g, bsz, df, head.dout, true);
        let mut d_preds: Vec<Vec<f32>> = (0..k).map(|_| vec![0.0f32; bsz * df]).collect();
        d_preds[k - 1] = d_feat;
        let mut g = CtmGradientsTyped::<Cpu>::zeros(&self.core.w).unwrap();
        let mut ug = UNetGradsTyped::<Cpu>::zeros(&self.core.w.synapse).unwrap();
        let mut d_obs = Tensor::<Cpu>::zeros(bsz * d_obs_n).unwrap();
        ctm_backward_typed_batched(&self.core.w, &cache, &d_preds, &mut g, &mut ug, &mut d_obs).unwrap();
        let d_obs_h = d_obs.to_vec().unwrap();
        self.enc.as_mut().unwrap().backward(&feats, &caches, &d_obs_h);
        (loss, g, ug)
    }

    fn adapters(&mut self) -> Vec<&mut Param> {
        let mut v = self.enc.as_mut().unwrap().params_mut();
        let h = self.head.as_mut().unwrap();
        v.push(&mut h.w);
        v.push(&mut h.b);
        v
    }
}

impl Model for SharedCtm {
    fn name(&self) -> String { format!("ctm-d{}-shared-enc", self.core.size.d_model) }

    fn add_task(&mut self, spec: &TaskSpec, seed: u64) -> usize {
        assert!(self.enc.is_none(), "SharedCtm has one task slot");
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        self.enc = Some(SharedEncoder::new(self.shape, &mut rng));
        self.head = Some(Head::new(self.core.size.d_feat, spec.n_classes, &mut rng));
        0
    }

    fn reset_task(&mut self, _slot: usize, seed: u64) {
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        let n = self.head.as_ref().unwrap().dout;
        self.enc = Some(SharedEncoder::new(self.shape, &mut rng));
        self.head = Some(Head::new(self.core.size.d_feat, n, &mut rng));
    }

    fn reset_optimizer(&mut self) {
        let g = CtmGradientsTyped::<Cpu>::zeros(&self.core.w).unwrap();
        let ug = UNetGradsTyped::<Cpu>::zeros(&self.core.w.synapse).unwrap();
        self.core_m = core_pairs(&mut self.core.w, &g, &ug).iter().map(|(t, _)| (vec![0.0; t.len()], vec![0.0; t.len()])).collect();
        if self.enc.is_some() { for p in self.adapters() { p.reset_moments(); } }
        self.hyper.t = 0;
    }

    fn train_step(&mut self, _slot: usize, batch: &[Example], k: usize, lr: f32) -> f32 {
        for p in self.adapters() { p.zero_grad(); }
        let (loss, g, ug) = self.loss_and_grads(batch, k);
        let mut sq = 0.0f64;
        let pairs = core_pairs(&mut self.core.w, &g, &ug);
        for (_, gt) in &pairs { sq += gt.buffer().as_slice().iter().map(|&x| (x as f64).powi(2)).sum::<f64>(); }
        drop(pairs);
        for p in self.adapters() { sq += p.grad_sq(); }
        let norm = sq.sqrt() as f32;
        let scale = if norm > self.core.clip { self.core.clip / norm } else { 1.0 };
        self.hyper.t += 1;
        self.hyper.lr = lr;
        let h = self.hyper;
        for p in self.adapters() { p.adamw(&h, scale); }
        let pairs = core_pairs(&mut self.core.w, &g, &ug);
        for ((wt, gt), (m, v)) in pairs.into_iter().zip(self.core_m.iter_mut()) {
            nn::adamw_slice(wt.buffer_mut().as_mut_slice(), gt.buffer().as_slice(), m, v, &h, scale, false);
        }
        loss
    }

    fn predict_all_ticks(&mut self, _slot: usize, batch: &[Example], k_max: usize) -> Vec<Vec<u32>> {
        let dout = self.head.as_ref().unwrap().dout;
        self.tick_logits(batch, k_max, 1).iter().map(|l| l.chunks(dout).map(nn::argmax).collect()).collect()
    }

    fn logits_at(&mut self, _slot: usize, batch: &[Example], k: usize) -> Vec<Vec<f32>> {
        let dout = self.head.as_ref().unwrap().dout;
        self.tick_logits(batch, k, k).pop().expect("k >= 1").chunks(dout).map(<[f32]>::to_vec).collect()
    }

    fn core_params(&self) -> usize { self.core.core_params() }
    fn task_params(&self, _slot: usize) -> usize { self.enc.as_ref().unwrap().n_params() + self.head.as_ref().unwrap().n_params() }
}

fn usage() -> ! {
    eprintln!("usage:\n  maze_cmp params [flat|shared [d_model d_input d_obs d_feat mem depth c]]\n  maze_cmp run --seed S [--encoder flat|shared] [--steps N] [--out DIR]\n  maze_cmp report DIR [flat|shared]");
    std::process::exit(2)
}

fn spec() -> TaskSpec {
    TaskSpec { name: "maze_cmp".into(), vocab: 4, seq_len: CANVAS * CANVAS, n_classes: 4 }
}

/// The 33x33 token canvas for maze `m` with the walker at cell `cur`.
fn canvas(m: &Maze, cur: (usize, usize)) -> Vec<u32> {
    let s = m.side();
    let mut t = vec![0u32; CANVAS * CANVAS];
    for y in 0..s {
        for x in 0..s {
            t[y * CANVAS + x] = m.open[y * s + x] as u32;
        }
    }
    t[(2 * m.goal.0 + 1) * CANVAS + 2 * m.goal.1 + 1] = 3;
    t[(2 * cur.0 + 1) * CANVAS + 2 * cur.1 + 1] = 2;
    t
}

/// One example per shortest-path cell except the goal: (cell -> BFS next move).
fn path_examples(m: &Maze) -> Vec<Example> {
    let route = bfs_route(m, 100_000);
    let len = route.iter().take_while(|&&r| r != WAIT).count();
    let mut c = m.start;
    let mut out = Vec::with_capacity(len);
    for &mv in &route[..len] {
        out.push(Example { tokens: canvas(m, c), target: mv as u32, accept: vec![mv as u32], key: 0, tag: len as u32 });
        c = m.can_move(c, mv as usize).expect("BFS route is legal");
    }
    out
}

fn lr_at(step: usize, steps: usize) -> f32 {
    if step < WARMUP {
        return LR * (step + 1) as f32 / WARMUP as f32;
    }
    let p = (step - WARMUP) as f32 / (steps - WARMUP).max(1) as f32;
    LR * 0.5 * (1.0 + (std::f32::consts::PI * p).cos())
}

struct WalkStats {
    solved: usize,
    n: usize,
}

/// The doc's walk, all mazes of the set stepped together in batches.
fn walk_solve(model: &mut dyn Model, slot: usize, set: &[Maze]) -> WalkStats {
    let limit: Vec<usize> = set.iter().map(|m| 2 * bfs_route(m, 100_000).iter().take_while(|&&r| r != WAIT).count()).collect();
    let mut cur: Vec<(usize, usize)> = set.iter().map(|m| m.start).collect();
    let mut seen: Vec<Vec<bool>> = set.iter().map(|m| { let mut v = vec![false; m.k * m.k]; v[m.start.0 * m.k + m.start.1] = true; v }).collect();
    let mut route: Vec<Vec<u8>> = vec![Vec::new(); set.len()];
    let mut live: Vec<usize> = (0..set.len()).collect();
    let mut solved = 0;
    while !live.is_empty() {
        let mut next_live = Vec::new();
        for chunk in live.chunks(512) {
            let batch: Vec<Example> = chunk.iter().map(|&i| Example { tokens: canvas(&set[i], cur[i]), target: 0, accept: vec![], key: 0, tag: 0 }).collect();
            let logits = model.logits_at(slot, &batch, K);
            for (&i, l) in chunk.iter().zip(&logits) {
                let mv = argmax(l) as usize;
                route[i].push(mv as u8);
                let Some(n) = set[i].can_move(cur[i], mv) else { continue }; // wall / edge: failed
                let k = set[i].k;
                if seen[i][n.0 * k + n.1] { continue; } // revisit: failed
                seen[i][n.0 * k + n.1] = true;
                cur[i] = n;
                if n == set[i].goal {
                    if verify(&set[i], &route[i]).is_some() { solved += 1; }
                } else if route[i].len() < limit[i] {
                    next_live.push(i);
                }
            }
        }
        live = next_live;
    }
    WalkStats { solved, n: set.len() }
}

/// Next-move accuracy on every shortest-path cell of the set: (cells, acc per tick 1..=K).
fn cell_accuracy(model: &mut dyn Model, slot: usize, set: &[Maze]) -> (usize, Vec<f64>) {
    let ex: Vec<Example> = set.iter().flat_map(path_examples).collect();
    (ex.len(), eval_by_tick(model, slot, &ex, K, 256))
}

#[cfg(test)]
fn count(model: &dyn Model, slot: usize) -> (usize, usize, usize) {
    (model.core_params(), model.task_params(slot), model.core_params() + model.task_params(slot))
}

/// Which encoder the CtmModel core is fed through.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Arm { Flat, Shared }

impl Arm {
    fn parse(s: &str) -> Self { match s { "flat" => Arm::Flat, "shared" => Arm::Shared, _ => usage() } }
    fn tag(self) -> &'static str { match self { Arm::Flat => "flat", Arm::Shared => "shared" } }
    /// Output file stem; the flat arm keeps M-cmp's names so its report is unchanged.
    fn stem(self) -> &'static str { match self { Arm::Flat => "maze_cmp", Arm::Shared => "maze_cmp2_shared" } }
}

fn build(arm: Arm, size: CtmSize, c: usize, seed: u64) -> (Box<dyn Model>, usize) {
    match arm {
        Arm::Flat => {
            let mut m = CtmModel::new(size, seed);
            let slot = m.add_task(&spec(), seed ^ 1);
            (Box::new(m), slot)
        }
        Arm::Shared => {
            let mut m = SharedCtm::new(size, c, seed);
            let slot = m.add_task(&spec(), seed ^ 1);
            (Box::new(m), slot)
        }
    }
}

fn params(arm: Arm, over: &[usize]) {
    let (mut size, mut c) = match arm { Arm::Flat => (SIZE, 0), Arm::Shared => (SHARED_SIZE, SHARED_C) };
    if over.len() == 7 {
        size = CtmSize { d_model: over[0], d_input: over[1], d_obs: over[2], d_feat: over[3], memory_length: over[4], synapse_depth: over[5] };
        c = over[6];
    }
    let (m, slot) = build(arm, size, c, 0);
    let (core, task, total) = (m.core_params(), m.task_params(slot), m.core_params() + m.task_params(slot));
    let verdict = if (BAND.0..=BAND.1).contains(&total) { "in band" } else { "OUT OF BAND" };
    let enc = match arm {
        Arm::Flat => format!("encoder table {} + bias {} + head", 1089 * 4 * size.d_obs, size.d_obs),
        Arm::Shared => {
            let e = SharedEncoder::new(EncShape { c, d_obs: size.d_obs }, &mut rand::rngs::StdRng::seed_from_u64(0));
            format!("shared encoder {} (embed {} + convs {} + readout {}; position code {}, shared fraction {:.3}) + head {}",
                e.n_params(), e.embed.len(), e.conv_w.iter().chain(&e.conv_b).map(Param::len).sum::<usize>(), e.read_w.len() + e.read_b.len(),
                e.pos_code, e.shared_fraction(), size.d_feat * 4 + 4)
        }
    };
    println!("{arm:?} {size:?} c={c}\ncore {core} + task {task} ({enc}) = {total} vs S2 {S2_PARAMS} ({:+.1}%), band {}..={}: {verdict}",
        100.0 * (total as f64 / S2_PARAMS as f64 - 1.0), BAND.0, BAND.1);
}

fn run(flags: &BTreeMap<String, String>) {
    let seed: u64 = flags.get("seed").and_then(|v| v.parse().ok()).unwrap_or_else(|| usage());
    let steps: usize = flags.get("steps").map(|v| v.parse().unwrap_or_else(|_| usage())).unwrap_or(STEPS);
    let arm = flags.get("encoder").map(|s| Arm::parse(s)).unwrap_or(Arm::Flat);
    let pilot = steps != STEPS;
    let t0 = std::time::Instant::now();
    let pools = s2_pools();
    let (size, c) = match arm { Arm::Flat => (SIZE, 0), Arm::Shared => (SHARED_SIZE, SHARED_C) };
    let (mut model, slot) = build(arm, size, c, seed);
    let (core, task, total) = (model.core_params(), model.task_params(slot), model.core_params() + model.task_params(slot));
    assert!((BAND.0..=BAND.1).contains(&total), "VOID: {total} params outside the +-10% band");
    let shared_fraction = match arm {
        Arm::Flat => 0.0,
        Arm::Shared => {
            let f = SharedEncoder::new(EncShape { c, d_obs: size.d_obs }, &mut rand::rngs::StdRng::seed_from_u64(seed)).shared_fraction();
            assert!(f >= 0.9, "D1 violated: shared fraction {f}");
            f
        }
    };
    eprintln!("maze_cmp: encoder {} seed {seed} steps {steps}{} params core {core} + task {task} = {total} (shared fraction {shared_fraction:.3})",
        arm.tag(), if pilot { " (PILOT)" } else { "" });

    let mut rng = rand::rngs::StdRng::seed_from_u64(seed ^ 0xBA7C);
    let (mut ema, mut cells_seen) = (f32::NAN, 0usize);
    let t1 = std::time::Instant::now();
    for step in 0..steps {
        let mut batch: Vec<Example> = Vec::new();
        for _ in 0..BATCH_MAZES {
            let i = rng.random_range(0..pools.train.len());
            let (m, _) = dihedral(&pools.train[i], &[], rng.random_range(0..8));
            batch.extend(path_examples(&m));
        }
        batch.shuffle(&mut rng);
        cells_seen += batch.len();
        let loss = model.train_step(slot, &batch, K, lr_at(step, steps));
        ema = if ema.is_nan() { loss } else { 0.98 * ema + 0.02 * loss };
        if (step + 1) % 100 == 0 || step + 1 == steps {
            eprintln!("maze_cmp: step {}/{steps} loss_ema {ema:.4} ({:.0}s)", step + 1, t1.elapsed().as_secs_f64());
        }
    }
    let train_secs = t1.elapsed().as_secs_f64();

    let t2 = std::time::Instant::now();
    let mut evals = serde_json::Map::new();
    for (name, set) in &pools.evals {
        let w = walk_solve(&mut *model, slot, set);
        let (cells, acc) = cell_accuracy(&mut *model, slot, set);
        eprintln!("maze_cmp: {name} walk-solve {}/{} = {:.1}%  next-move acc@{K} {:.3}", w.solved, w.n, 100.0 * w.solved as f64 / w.n as f64, acc[K - 1]);
        evals.insert(name.to_string(), serde_json::json!({
            "n": w.n, "solved": w.solved, "walk_solve": 100.0 * w.solved as f64 / w.n as f64,
            "cells": cells, "next_move_acc": acc[K - 1], "acc_by_tick": acc,
        }));
    }
    let result = serde_json::json!({
        "encoder": arm.tag(), "shared_fraction": shared_fraction, "shared_c": c,
        "seed": seed, "pilot": pilot, "steps": steps, "batch_mazes": BATCH_MAZES, "k": K, "size": format!("{size:?}"),
        "params_core": core, "params_task": task, "params": total, "s2_params": S2_PARAMS,
        "mazes_presented": steps * BATCH_MAZES, "cells_seen": cells_seen, "loss_ema": ema,
        "train_secs": train_secs, "eval_secs": t2.elapsed().as_secs_f64(), "total_secs": t0.elapsed().as_secs_f64(), "evals": evals,
    });
    println!("{result}");
    if let Some(dir) = flags.get("out").map(PathBuf::from) {
        std::fs::create_dir_all(&dir).expect("create the output dir");
        let tag = if pilot { "pilot" } else { "s" };
        let path = dir.join(format!("{}_{tag}{seed}.json", arm.stem()));
        std::fs::write(&path, serde_json::to_string_pretty(&result).unwrap()).unwrap_or_else(|e| panic!("write {}: {e}", path.display()));
    }
}

/// M-cmp's flat-arm walk-solve means (results/maze_cmp.jsonl; docs/design/maze-flat-vs-spatial.md).
const FLAT_MCMP: [(&str, f64); 4] = [("11s", 2.7), ("17s", 0.3), ("25a", 0.0), ("33a", 0.0)];
/// M-cmp2: YES if the shared arm is within this many points of S2 at 11x11.
const M2_MARGIN: f64 = 10.0;

fn report(arm: Arm, dir: &str) {
    let mut runs: Vec<serde_json::Value> = Vec::new();
    for seed in 0..3 {
        let p = PathBuf::from(dir).join(format!("{}_s{seed}.json", arm.stem()));
        match std::fs::read_to_string(&p) {
            Ok(s) => runs.push(serde_json::from_str(&s).unwrap_or_else(|e| panic!("parse {}: {e}", p.display()))),
            Err(e) => println!("VOID: seed {seed} did not run ({}: {e})", p.display()),
        }
    }
    let params_ok = runs.iter().all(|r| (BAND.0..=BAND.1).contains(&(r["params"].as_u64().unwrap() as usize)));
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let mut arm_mean: BTreeMap<String, f64> = BTreeMap::new();
    for (i, (set, s2, s2_seeds)) in S2_WALK.iter().enumerate() {
        let walk: Vec<f64> = runs.iter().map(|r| r["evals"][*set]["walk_solve"].as_f64().unwrap()).collect();
        let acc: Vec<f64> = runs.iter().map(|r| 100.0 * r["evals"][*set]["next_move_acc"].as_f64().unwrap()).collect();
        let fm = mean(&walk);
        arm_mean.insert(set.to_string(), fm);
        println!("\n{set}: walk-solve % (mean, per seed)   next-move acc % @8");
        println!("| arm | mean | s0 | s1 | s2 |\n|---|---|---|---|---|");
        println!("| {} | {fm:.1} | {} |", match arm { Arm::Flat => "flat CtmModel (table)", Arm::Shared => "flat CtmModel + shared encoder (M-cmp2)" },
            walk.iter().map(|x| format!("{x:.1}")).collect::<Vec<_>>().join(" | "));
        if arm == Arm::Shared { println!("| flat CtmModel, position table (M-cmp) | {:.1} | | | |", FLAT_MCMP[i].1); }
        println!("| S2 spatial (4*side ticks) | {s2:.1} | {} |", s2_seeds.iter().map(|x| format!("{x:.1}")).collect::<Vec<_>>().join(" | "));
        println!("| maze_dt (exact-mask, not walk-solve) | {:.1} | | | |", DT_EXACT[i].1);
        println!("next-move acc %: mean {:.1}, per seed {}", mean(&acc), acc.iter().map(|x| format!("{x:.1}")).collect::<Vec<_>>().join(", "));
        let ticks: Vec<String> = (0..K).map(|t| format!("{:.3}", mean(&runs.iter().map(|r| r["evals"][*set]["acc_by_tick"][t].as_f64().unwrap()).collect::<Vec<_>>()))).collect();
        println!("next-move acc per tick 1..{K} (seed mean): {}", ticks.join(" "));
    }
    let params: Vec<String> = runs.iter().map(|r| r["params"].to_string()).collect();
    println!("\nparams {} vs S2 {S2_PARAMS} (band {}..={})", params.join("/"), BAND.0, BAND.1);
    let verdict = if runs.len() < 3 || !params_ok {
        "VOID".to_string()
    } else if arm == Arm::Shared {
        let a = arm_mean["11s"];
        let thr = 99.4 - M2_MARGIN;
        format!("{} (11x11 {a:.1} vs S2 99.4, needs >= {thr:.1})", if a >= thr { "YES" } else { "NO" })
    } else {
        let (a, b) = (arm_mean["11s"], arm_mean["17s"]);
        let yes = a >= 99.4 - 5.0 && b >= 96.6 - 5.0;
        format!("{} (11x11 {a:.1} vs {:.1}, 17x17 {b:.1} vs {:.1})", if yes { "YES" } else { "NO" }, 99.4 - 5.0, 96.6 - 5.0)
    };
    println!("VERDICT: {verdict}");
}

fn main() {
    let mut args = std::env::args().skip(1);
    let cmd = args.next().unwrap_or_else(|| usage());
    match cmd.as_str() {
        "params" => {
            let arm = args.next().map(|s| Arm::parse(&s)).unwrap_or(Arm::Flat);
            let over: Vec<usize> = args.map(|a| a.parse().unwrap_or_else(|_| usage())).collect();
            params(arm, &over);
        }
        "report" => {
            let dir = args.next().unwrap_or_else(|| usage());
            let arm = args.next().map(|s| Arm::parse(&s)).unwrap_or(Arm::Flat);
            report(arm, &dir);
        }
        "run" => {
            let mut flags = BTreeMap::new();
            while let Some(k) = args.next() {
                let Some(k) = k.strip_prefix("--") else { usage() };
                flags.insert(k.to_string(), args.next().unwrap_or_else(|| usage()));
            }
            run(&flags);
        }
        _ => usage(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The labels are right: following every example's target from the start
    /// walks the BFS route and `verify` accepts it; the canvas marks the
    /// current cell (2) and the goal (3) at the right pixels and pads with walls.
    #[test]
    fn labels_walk_to_the_goal_and_canvas_is_aligned() {
        let pools = s2_pools();
        for m in pools.evals[0].1.iter().take(50) {
            let ex = path_examples(m);
            let route: Vec<u8> = ex.iter().map(|e| e.target as u8).collect();
            assert!(verify(m, &route).is_some());
            let t = &ex[0].tokens;
            assert_eq!(t.len(), CANVAS * CANVAS);
            assert_eq!(t[(2 * m.start.0 + 1) * CANVAS + 2 * m.start.1 + 1], 2);
            assert_eq!(t[(2 * m.goal.0 + 1) * CANVAS + 2 * m.goal.1 + 1], 3);
            assert_eq!(t.iter().filter(|&&x| x == 2).count(), 1);
            assert!(t.iter().enumerate().all(|(i, &x)| x == 0 || (i / CANVAS < m.side() && i % CANVAS < m.side())));
        }
    }

    #[test]
    fn size_is_inside_the_band() {
        for (arm, size, c) in [(Arm::Flat, SIZE, 0), (Arm::Shared, SHARED_SIZE, SHARED_C)] {
            let (m, slot) = build(arm, size, c, 0);
            let (_, _, total) = count(&*m, slot);
            assert!((BAND.0..=BAND.1).contains(&total), "{arm:?}: {total}");
        }
    }

    fn demo_examples(n: usize) -> Vec<Example> {
        let pools = s2_pools();
        pools.evals[0].1.iter().take(n).flat_map(|m| path_examples(m).into_iter().take(2)).collect()
    }

    /// D1 (invariant, grown-not-designed.md): at least 90% of the encoder's
    /// parameters are position-independent; here the position code is 0.
    #[test]
    fn shared_encoder_is_at_least_ninety_percent_shared() {
        let mut e = SharedEncoder::new(EncShape { c: SHARED_C, d_obs: SHARED_SIZE.d_obs }, &mut rand::rngs::StdRng::seed_from_u64(0));
        assert!(e.shared_fraction() >= 0.9, "{}", e.shared_fraction());
        assert_eq!(e.pos_code, 0);
        // No parameter tensor is sized by canvas position: every one is independent of the 33x33 extent.
        assert!(e.params_mut_len_max() < CANVAS * CANVAS * 4, "a tensor as large as a position table");
    }

    /// Translation equivariance: the same maze at a different canvas offset
    /// gives an identical observation.
    #[test]
    fn shared_encoder_is_translation_invariant() {
        let e = SharedEncoder::new(EncShape { c: 4, d_obs: 6 }, &mut rand::rngs::StdRng::seed_from_u64(3));
        for ex in demo_examples(6) {
            let mut shifted = vec![0u32; CANVAS * CANVAS];
            let (sy, sx) = (4usize, 8usize);
            for y in 0..CANVAS - sy { for x in 0..CANVAS - sx { shifted[(y + sy) * CANVAS + x + sx] = ex.tokens[y * CANVAS + x]; } }
            let (a, _, _) = e.forward(std::slice::from_ref(&ex));
            let sh = Example { tokens: shifted, ..ex.clone() };
            let (b, _, _) = e.forward(std::slice::from_ref(&sh));
            assert!(a.iter().zip(&b).all(|(x, y)| (x - y).abs() < 1e-5), "{a:?} vs {b:?}");
        }
    }

    /// FD check of the encoder alone: loss = obs . r for a fixed random r.
    #[test]
    fn shared_encoder_backward_matches_finite_differences() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(9);
        let mut e = SharedEncoder::new(EncShape { c: 3, d_obs: 4 }, &mut rng);
        for p in e.params_mut() { for x in p.w.iter_mut() { if *x == 0.0 { *x = rng.random_range(-0.2..0.2); } } }
        let batch = demo_examples(2);
        let r: Vec<f32> = (0..batch.len() * 4).map(|_| rng.random_range(-1.0..1.0)).collect();
        let loss = |e: &SharedEncoder| -> f64 { e.forward(&batch).0.iter().zip(&r).map(|(a, b)| (*a as f64) * (*b as f64)).sum() };
        for p in e.params_mut() { p.zero_grad(); }
        let (_, feats, caches) = e.forward(&batch);
        e.backward(&feats, &caches, &r);
        let eps = 1e-2f32;
        let n_par = e.params_mut().len();
        let (mut checked, mut bad) = (0, Vec::new());
        for pi in 0..n_par {
            let len = e.params_mut()[pi].len();
            for probe in 0..4usize {
                let idx = (probe * 7 + pi * 3 + 1) % len;
                let (orig, an) = { let p = &e.params_mut()[pi]; (p.w[idx], p.g[idx] as f64) };
                e.params_mut()[pi].w[idx] = orig + eps; let lp = loss(&e);
                e.params_mut()[pi].w[idx] = orig - eps; let lm = loss(&e);
                e.params_mut()[pi].w[idx] = orig;
                let num = (lp - lm) / (2.0 * eps as f64);
                checked += 1;
                if (num - an).abs() > 2e-3 + 5e-2 * num.abs() { bad.push(format!("param{pi}[{idx}] an {an:.5} fd {num:.5}")); }
            }
        }
        assert!(bad.is_empty(), "{checked} probes, mismatches:\n{}", bad.join("\n"));
    }

    /// End-to-end FD check: shared encoder -> batched CTM core (readout at
    /// tick k) -> head, probing every adapter tensor and every trained core tensor.
    #[test]
    fn shared_ctm_backward_matches_finite_differences() {
        let size = CtmSize { d_model: 8, d_input: 8, d_obs: 6, d_feat: 5, memory_length: 3, synapse_depth: 2 };
        let mut m = SharedCtm::new(size, 3, 11);
        m.add_task(&spec(), 5);
        let batch = demo_examples(3);
        let k = 4;
        let loss_only = |m: &mut SharedCtm| -> f64 {
            let logits = m.tick_logits(&batch, k, k).pop().unwrap();
            let tg: Vec<u32> = batch.iter().map(|e| e.target).collect();
            nn::softmax_ce(&logits, &tg, 4).0 as f64
        };
        for p in m.adapters() { p.zero_grad(); }
        let (_, g, ug) = m.loss_and_grads(&batch, k);
        let eps = 1e-2f32;
        let (mut checked, mut bad) = (0, Vec::new());
        let n_ad = m.adapters().len();
        for pi in 0..n_ad {
            let len = m.adapters()[pi].len();
            for probe in 0..3usize {
                let idx = (probe * 5 + pi * 3 + 1) % len;
                let (orig, an) = { let p = &m.adapters()[pi]; (p.w[idx], p.g[idx] as f64) };
                m.adapters()[pi].w[idx] = orig + eps; let lp = loss_only(&mut m);
                m.adapters()[pi].w[idx] = orig - eps; let lm = loss_only(&mut m);
                m.adapters()[pi].w[idx] = orig;
                let num = (lp - lm) / (2.0 * eps as f64);
                checked += 1;
                if (num - an).abs() > 2e-3 + 5e-2 * num.abs() { bad.push(format!("adapter{pi}[{idx}] an {an:.5} fd {num:.5}")); }
            }
        }
        let n_pairs = core_pairs(&mut m.core.w, &g, &ug).len();
        for pi in 0..n_pairs {
            for probe in 0..2usize {
                let (len, an) = {
                    let pairs = core_pairs(&mut m.core.w, &g, &ug);
                    let (wt, gt) = &pairs[pi];
                    let idx = (probe * 5 + pi) % wt.len();
                    (wt.len(), gt.buffer().as_slice()[idx] as f64)
                };
                let idx = (probe * 5 + pi) % len;
                let orig = { let mut p = core_pairs(&mut m.core.w, &g, &ug); p[pi].0.buffer_mut().as_mut_slice()[idx] };
                let mut set = |m: &mut SharedCtm, v: f32| { let mut p = core_pairs(&mut m.core.w, &g, &ug); p[pi].0.buffer_mut().as_mut_slice()[idx] = v; };
                set(&mut m, orig + eps); let lp = loss_only(&mut m);
                set(&mut m, orig - eps); let lm = loss_only(&mut m);
                set(&mut m, orig);
                let num = (lp - lm) / (2.0 * eps as f64);
                checked += 1;
                if (num - an).abs() > 2e-3 + 5e-2 * num.abs() { bad.push(format!("core{pi}[{idx}] an {an:.5} fd {num:.5}")); }
            }
        }
        assert!(bad.is_empty(), "{checked} probes, mismatches:\n{}", bad.join("\n"));
    }
}
