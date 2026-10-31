# M-cmp: the flat-token CTM vs the spatial CTM on the same mazes

Status: pre-registration, 2026-10-31, before any code or number of this
comparison. Branch `tasks-episode`.

## Question

The spatial CTM (`cmm::ConvCtm`, `maze_spatial` on branch
`maze-label-fraction`, S2 checkpoints) reads the maze as a pixel lattice and
outputs a path mask; it met its DECENT bar (≥ 90% walk-solve at 11×11, ≥ 70%
at 17×17). The flat-token CTM core (`modgrad_tasks::ctm_core::CtmModel`,
the brain of the episode harness and E2) reads a fixed token sequence and
answers one class. It has never been run on these mazes. Does the general
flat core match the maze-specific spatial one on the same data and metric?

## Arms

* **Spatial (reference):** S2, its pre-registered 3-seed results as reported
  in `maze_spatial` (not re-run), plus the `maze_dt` comparator's numbers.
* **Flat:** `CtmModel` with parameters within ±10% of S2's, a `FlatEncoder`
  over the maze pixels (0 wall, 1 open, 2 current cell, 3 goal) on a fixed
  33×33 canvas (smaller mazes padded with walls, top-left aligned), and a
  4-class head: the next move toward the goal from the current cell.
  * Training: behaviour cloning on S2's **exact training mazes** (same
    sizes, same generator and seeds, same count). Each maze contributes its
    shortest-path cells as examples (current cell → next move, BFS label).
    Optimiser steps × batch matched to S2's number of training examples
    seen (stated in the result; if the per-cell expansion makes an exact
    match impossible, match wall-clock compute on the same machine and say
    so).
  * Read out at tick K = S2's tick count scaled to one move (K fixed before
    training: K = 8; per-tick accuracy also reported).

## Metric

**Walk-solve %** on S2's held-out sets: 11×11 and 17×17 (the training
sizes, v1 sets) and 25×25 / 33×33 any-distance. The flat model walks: from
the start cell it predicts a move, moves, and repeats with the current cell
updated, until it reaches the goal (solved) or hits a wall, revisits a cell,
or exceeds 2 × the shortest path length (failed). No solver, no fallback;
the maze verifier checks the walk, as in `maze_spatial`.

Also reported: next-move accuracy on held-out cells per size, and per-tick
accuracy.

## Decision

* **YES (flat matches spatial)** if, mean over 3 seeds, the flat arm's
  walk-solve is within 5 points of S2's at **both** 11×11 and 17×17.
* **NO** otherwise.
* 25×25 and 33×33 are reported, not judged: the flat encoder has learned
  position embeddings and has never seen positions outside 17×17, so its
  extrapolation is expected to collapse; that is a property of the arm, not
  of the comparison.
* **VOID** if the flat arm's parameter count misses the ±10% band, the
  training mazes cannot be reproduced exactly, or any seed fails to run.

## Prediction

NO. The flat arm comes close at 11×11 (every move is a local decision with
the whole maze in view) but falls well short at 17×17, where one global sync
vector has to carry a longer route; extrapolation to 25/33 collapses. About
25% YES.

## Compute

CPU. If one seed takes more than about 3 hours on 4 local threads, the runs
move to `build-node-07` on bkk07 (pct 977, MODGRAD_BACKEND=cpu, the thermal
watchdog) and the plan is reported before starting them.

## Result (2026-10-31)

Run by `maze_cmp` (`crates/modgrad-tasks/src/bin/maze_cmp.rs`, whose header
holds the pre-registered choices and the full RESULT block; raw lines in
`crates/modgrad-tasks/results/maze_cmp.jsonl`). **NO. Valid, not VOID.**

* Flat arm: 28,120 parameters (core 10,560 + encoder/head 17,560; S2 27,522,
  +2.2%, in band). S2's mazes reproduced exactly (the pools' hashes equal those
  printed by running S2's own `data()` from the modgrad-maze worktree). 3 seeds
  ran, 4000 steps x 16 mazes = 64,000 mazes presented, as S2; about 40 s per
  seed on 4 CPU threads, so everything ran locally.
* Walk-solve %, mean (per seed). S2 is its walk-solve at 4 x side ticks;
  maze_dt is an exact-mask metric, indicative only.

| set | flat | S2 spatial | maze_dt |
|---|---|---|---|
| 11x11 (11s) | 2.7 (2.8, 4.0, 1.4) | 99.4 (99.9, 99.8, 98.5) | 100.0 |
| 17x17 (17s) | 0.3 (0.3, 0.3, 0.3) | 96.6 (97.3, 97.7, 94.9) | 99.7 |
| 25x25 any | 0.0 | 88.8 (89.3, 89.0, 88.0) | 66.6 |
| 33x33 any | 0.0 | 76.6 (77.3, 80.0, 72.3) | 37.2 |

* The rule needs flat >= 94.4 at 11x11 and >= 91.6 at 17x17; it is 92 and 96
  points short. Next-move accuracy at tick 8 on 11s is 0.43 (chance 0.25),
  rising with tick (0.31 at tick 1).
* Prediction: NO held, but the reasoning was off. The flat arm is not close at
  11x11 either (2.7%, not "close").
* Two things to carry. (1) S2 trains on 11x11 only; the text above calls 17x17
  a training size, but S2's code holds it out, and the pre-registered "same
  sizes" was followed as S2 ran it, so the flat arm's 17x17 and larger inputs
  use position rows it never trained. (2) The flat arm is far from converged
  at S2's step count (loss 1.12 to 1.31 against ln 4 = 1.386), and 62% of its
  parameters are the encoder's position table. The NO is for this recipe at
  this budget, not a ceiling for a flat core.
