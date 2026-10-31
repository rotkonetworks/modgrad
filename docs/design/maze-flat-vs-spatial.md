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
