# SM: spatial memory, multi-hop recall as path-finding

Status: pre-registration, 2026-11-02, before any code or number of this
experiment. Branch `tasks-episode`.

## Question

The spatial maze CTM (`cmm::ConvCtm`, `maze_spatial` on `maze-label-fraction`)
gets better with more ticks because information spreads one cell per tick. In
memory, extra ticks rarely paid on two-hop recall (C25 to C31: a ticking reader
chasing a second line did not beat one tick, except with the hard
snap-and-mask rule of C27f). Hypothesis: **ticks pay in memory when memory has
geography.** If facts are written onto a 2D sheet so that linked facts sit next
to each other, a spatial CTM can follow a chain by spreading activity cell by
cell, and should extrapolate to more hops than it trained on, as the maze CTM
extrapolates to larger mazes.

## Task (synthetic, per-episode memory)

Every episode is a fresh world, so nothing about it can live in the weights.

* 24 entities, each a fresh random vector `e ∈ R^16`, entries N(0, 1/16)
  (drawn per episode; there is no fixed vocabulary).
* Links: the 24 entities are cut into 4 disjoint directed chains of 6
  (`A1 → A2 → … → A6`), so every entity has at most one successor and at most
  one predecessor and "follow k hops" is deterministic.
* Memory = one record per entity: `[e(A); e(next(A)) or 0; 1 (occupied);
  has_next; cue]`, 35 channels. `cue` is 1 on the start entity's record only.
  (One record per entity, not per link, so k hops = k moves; the chain's last
  entity has a record with a zero tail.)
* Query: a start entity X with at least k successors (cued as above) and
  **k hop commands**: a one-bit `hop` input that is 1 on k ticks, 0 otherwise.
  Answer: the entity reached after k hops, chosen among the episode's 24
  entities (chance 1/24 = 4.2%).
  * Why pulses and not a number: a scalar or one-hot k trained on {1, 2} and
    tested on {3, 4} is an unseen input value; both arms would fail it for a
    reason that has nothing to do with geography. k pulses make k = 3 three
    applications of the one-hop rule that was trained.
* Training: k ∈ {1, 2} uniform; budget **T_train = 6 ticks**; the k pulses at
  random distinct ticks in [0, 4) (so the rule is "on a pulse, advance one
  hop" at any time; consecutive placements included), answer read at the last
  tick (tick 6).
* Test: k = 1, 2, 3, 4; pulses at ticks 0..k−1 (consecutive, the hardest
  timing); budgets T = 6 (1×, the training budget), 12 (2×), 24 (4×); answer at
  the last tick. At k = 4 and T = 6 there are 2 ticks of slack after the last
  pulse, at k = 3 three; at 4× twenty or more. 1,024 test episodes per k from
  a fixed test seed, the same for every arm and seed.

## Arms

All arms: same records, same per-episode data stream (same generator seed per
training seed), same loss (cross-entropy over the 24 entities at the last
tick, plus the cmm settle penalty `μ · mean((z_T − z_{T−1})²)`, μ = 1, as
`cmm::settle_penalty`), AdamW lr 1e-3 with 200 warmup steps and cosine decay,
clip 1.0, batch 16 episodes, **4,000 steps**, 3 seeds (0, 1, 2). Parameter
counts within ±10% of arm (b)'s (printed in the result; if a count misses,
the width is adjusted before the real run, not after).

**(a) Flat: AttnCtm reading a flat bank.** The 24 records are tokens (shuffled,
no position). Per tick the block attends over them with a query from its
action synchronisation and feeds the read plus the `hop` bit into the CTM
step: the CTM paper's attention read, as `cmm::attn::AttnCtm` on
`maze-label-fraction`, which is also exactly the perceive of the C-series
`Brain` (its header says it is a port of it). It is the most faithful existing
"CTM reads a store" path; the Brain's slot-writing machinery is for feeding an
LM and is not part of reading. Answer: a pointer, logits over the 24 tokens =
`(W_out · sync) · (W_p · LN(token))ᵀ / √16`; the answer is the head entity of
the chosen token. Config: heads 2 × d_head 16, n_action 32, core d = 32,
m_s = 4, nlm_hidden 4, n_sync 32 (width adjusted to the ±10% band).

**(b) Spatial-learned: ConvCtm over a sheet with a learned layout.** An 8 × 8
sheet (64 cells, 24 occupied). Each record is written to one cell; empty cells
are zero. Recall is `cmm::ConvCtm` (no backbone; the record is the cell's
feature, re-injected every tick), extended with a per-tick input broadcast to
every cell (here the `hop` bit), so the cell input is
`[record(p); hop_t; relu(conv3×3(z_{t−1}))(p)]`. Core d = 32, m_s = 4,
nlm_hidden 4, n_sync 32, z_conv 16, out_dims 1: one logit per cell, softmax
over the 24 occupied cells (empty cells get a constant −1e4), answer = the
head entity of the argmax cell.

*Layout (the learned key), exactly:*
1. Link predictor: `s_ij = σ(e_tail(i)ᵀ W e_head(j) + b)` for every ordered
   pair of records i ≠ j, `W ∈ R^{16×16}`, `b` scalar (257 parameters).
   Trained by binary cross-entropy against the true successor relation
   (positives: `next(head(i)) = head(j)`; negatives: every other pair), mean
   over pairs, **in the same training loop** as recall (its loss is added to
   the recall loss each step on the batch's episodes).
2. Predicted successors: pairs with `s_ij > 0.5` taken in descending score;
   accept (i → j) if i has no successor yet, j has no predecessor yet, and it
   closes no cycle. The accepted links form maximal chains.
3. Placement (fixed, not learned): chains in descending length; each chain
   starts at a uniformly random free cell; each next record goes to a
   uniformly random free cell among the current cell's 8 neighbours (the
   reach of the 3 × 3 conv); if none is free, to a uniformly random free cell
   (the link is broken on the sheet). The walk's turns are random, so the
   direction to a successor carries no information: the reader must compare
   contents (a cell's tail with a neighbour's head) to know where to go.
4. The layout is recomputed per episode from the current predictor; it is a
   discrete snap, so the recall loss does not reach `W`. "Jointly" means both
   losses in one loop, not one gradient.

**(c) Spatial-random: the same as (b) with random positions.** Every record
goes to a uniformly random distinct cell. It carries the same `W, b`
(trained by the same link loss, unused) so the parameter count is identical.

**(d) Spatial-oracle (reported, not judged).** As (b) with the true links in
step 2. The upper bound that separates "geography does not help" from "the
predictor did not learn".

Diagnostic per seed: **adjacency**, the fraction of true links whose two
records sit in 8-neighbouring cells at test time ((c): expected 8/63 ≈ 13%
before edge effects, about 11%).

## Metrics and rule

Primary: accuracy at k = 3 and k = 4 at the training budget T = 6 (never
trained hop counts). Secondary: accuracy at T = 6, 12, 24 per k.

* **YES** if, in **every one of the 3 seeds**, (b) − (a) ≥ 10 points at
  k = 3, T = 6, **and** (b) at k = 3 improves by ≥ 5 points from T = 6 to
  T = 24.
* **NO** if (b) ≤ (a) at k = 3, T = 6 (mean over seeds).
* **INCONCLUSIVE** otherwise.
* (c) and (d) are reported beside it. If (b) wins but (c) is as good, the win
  is the spatial reader, not the layout; the text will say so.
* **VOID / fix first** (sanity, before the real run): one seed, 1,000 steps,
  k = 1 only; (a), (b) and (d) must each reach ≥ 90% at k = 1, T = 6. (c) is
  reported but not gated: in (c), k = 1 means finding the successor anywhere
  on the sheet, which a 3 × 3 spread cannot do in 6 ticks unless it happens
  to be near. If (a), (b) or (d) fails k = 1, the code is fixed and the
  failure reported.

## Predictions

* (a) learns k = 1 and k = 2 (attend to the cued token, then to the token
  whose head matches its tail) but extrapolates poorly to k = 3, 4, as the
  C-series reader did: about 30% at k = 3 and 15% at k = 4, flat in T.
* (b) adjacency > 95% (the predictor is a bilinear match of identical
  vectors; it should become near-perfect within a few hundred steps). It
  learns a local hand-off and extrapolates: about 80% at k = 3, 65% at k = 4
  at T = 6, slightly higher at T = 24 (+2 to +5: consecutive pulses at test
  leave hand-offs lagging, extra settle ticks let them finish).
* (c) good at k = 1 only when the successor lands nearby; about 15 to 25% at
  k ≥ 2, slowly rising with T.
* (d) ≈ (b).
* Verdict: INCONCLUSIVE most likely (about 45%: (b) clearly beats (a) but the
  +5-point tick gain at k = 3 does not show in every seed, because hops are
  clocked by pulses and the front has 3 slack ticks already), YES 30%, NO 25%.

## Compute

CPU, `MODGRAD_BACKEND=cpu`, `nice`, ≤ 4 threads locally (a 1,024-row
ConvCtm step at d = 32 for 6 ticks is a few tens of MFLOP; minutes per run,
13 runs). No bkk07 needed; if one run exceeds 2 hours, the plan is revised and
reported before continuing.
