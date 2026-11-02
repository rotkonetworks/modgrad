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

## Result (2026-11-02)

Run by `spatial_mem` (`crates/modgrad-tasks/src/bin/spatial_mem.rs`), raw lines
in `crates/modgrad-tasks/results/sm/sm.jsonl`, rule applied by
`results/sm/analyze.py`, launcher `results/sm/run.sh`. All runs local CPU,
1 thread each, about 6 minutes per spatial run and 10 s per flat run.
**Verdict by the rule: INCONCLUSIVE.** But the run does not test the
hypothesis. No arm learned the *training* task (k ∈ {1, 2}): final training
accuracy 0.33 to 0.39 (spatial) and 0.22 to 0.40 (flat). Read the k = 3, 4
numbers below as models that never solved k ≤ 2.

### Deviations, all made before the real run

* **Sanity (k = 1 only, seed 0).** At the registered 1,000 sanity steps every
  arm failed the 90% gate (flat 59.3, learned 17.7, oracle 49.8, random 4.8):
  all were still learning, and the link predictor had not learned (BCE 0.50,
  no episode with exactly right links). Sanity was re-run at the real run's
  4,000 steps, with two fixes to the link predictor (the reader of each arm is
  unchanged):
  1. its lr is 30× the reader's (same schedule);
  2. its form is `s_ij = σ(b − ‖A (tail(i) − e(j))‖²)` instead of the
     registered bilinear `σ(tail(i)ᵀ W e(j) + b)`, same 257 parameters. With
     the bilinear form layout adjacency stayed at 80% (oracle 99%), because
     `|e|²` varies about as much as the random cross terms.
  After the fixes, k = 1 at T = 6: flat 95.2, learned 92.1 (adjacency 99.3%,
  links exact on 100% of test episodes), oracle 90.5, random 5.8 (not gated).
  The gate passed for (a), (b) and (d).
* Weight decay 0 (the pre-registration left it open). The link predictor has
  its own Adam and is not in the reader's gradient clip.
* Parameters: flat 11,756; spatial arms 12,210 (flat −3.7%, in band).

### Numbers

Accuracy %, mean (seeds 0, 1, 2). Chance is 4.2%. Pulses at test are at ticks
0..k−1. Accuracy at T = 12 and 24 is read from the same 24-tick run.

| arm | k | T = 6 | T = 12 | T = 24 |
|---|---|---|---|---|
| flat (a) | 1 | 64.2 (76.8, 46.3, 69.6) | 60.9 | 54.7 |
| | 2 | 4.0 (6.6, 2.8, 2.5) | 4.6 | 4.5 |
| | 3 | **5.5** (8.9, 5.1, 2.6) | 5.4 | 5.5 |
| | 4 | **7.1** (11.6, 6.2, 3.4) | 7.1 | 7.4 |
| learned (b) | 1 | 39.7 (40.7, 39.2, 39.3) | 23.3 (33.9, 0.2, 35.8) | 22.4 |
| | 2 | 32.9 (33.5, 33.2, 32.1) | 16.3 | 13.0 |
| | 3 | **13.5** (16.1, 12.5, 12.0) | 11.5 | 7.9 (5.4, 7.5, 10.9) |
| | 4 | **11.6** (11.9, 11.6, 11.2) | 6.9 | 4.5 |
| random (c) | 1 | 6.2 | 6.2 | 5.7 |
| | 2 | 6.1 | 6.1 | 6.3 |
| | 3 | 8.3 (7.1, 8.8, 8.9) | 7.9 | 8.2 |
| | 4 | 12.3 (11.9, 11.7, 13.4) | 13.3 | 13.3 |
| oracle (d) | 1 | 41.6 | 27.3 | 28.5 |
| | 2 | 35.2 | 19.3 | 15.0 |
| | 3 | 17.2 (17.4, 16.6, 17.5) | 10.8 | 8.5 |
| | 4 | 8.5 (15.0, 7.7, 2.8) | 7.2 | 7.3 |

* Layout: learned adjacency 99.3% in all seeds (links exact on 100% of test
  episodes), identical to the oracle's. Random 10.5%.
* Rule: (b) − (a) at k = 3, T = 6 is +7.2, +7.4, +9.4 (the bar was ≥ 10 in
  every seed). (b) from T = 6 to 24 at k = 3 is −10.7, −5.0, −1.1 (the bar was
  ≥ +5). (b) > (a) on the mean, so not NO. **INCONCLUSIVE.**

### Reading

* **The training task was not learned, so the hypothesis was not tested.**
  Trained on k = 1 alone, the spatial reader learned it (92%). On the mixture
  of k = 1 and 2 with pulses at random ticks, the spatial arms reached about
  40% at k = 1 and 33 to 35% at k = 2. One reading fits: the front moves, but
  the reader does not count the pulses, so it splits between the 1-hop and
  2-hop answers. That is an inference from the numbers, not a measured
  diagnostic. The flat arm learned only k = 1 (64%), and k = 2 stayed at
  chance.
* **More ticks hurt, not helped.** Every spatial arm loses accuracy from
  T = 6 to T = 24 at every k. Seed 1 collapses to 0.1 to 0.2% at k = 1, 2 by
  T = 12. The front does not hold after its last pulse; the settle penalty on
  the last trained tick did not make the map contractive beyond T = 6. This is
  the opposite of the maze CTM, which never had to stop.
* The spatial arms' k = 3 lead over flat (+8 points) and their k = 4 numbers
  sit near what a reader gets from structure alone. The random arm, which
  cannot follow links, scores 12.3% at k = 4 by using the `has_next` flag: a
  k = 4 answer is a chain end half the time, and there are 4 chain ends. So
  k = 4 accuracy around 12% is a prior, not chaining.
  The same arithmetic at k = 3 (a chain end 1/3 of the time) gives 8.3%,
  and random scores exactly 8.3. Against that prior, learned (13.5) is +5
  and oracle (17.2) +9 at k = 3: the only signal above structure in the
  table, and a small one. Flat (5.5) is below the prior; it did not even
  pick up the chain-end flag. The seed-1 collapse of learned to 0.1 to 0.2%
  at T = 12 is below chance (4.2%), so the reader's hold failure picks
  something systematically wrong rather than drifting at random.
* Layout matters for what was learned: learned and oracle (adjacency 99%)
  are far above random (10.5%) at k = 1, 2 (about 40 and 33 vs 6). Learned and
  oracle are the same layout here, because the predictor became exact.
* Prediction check: INCONCLUSIVE held, but not for the predicted reason (the
  pre-registration expected (b) at about 80% at k = 3 and a small tick gain;
  it got 13.5% and a tick loss).

### What this does and does not say

It does not say geography fails to make ticks pay in memory. It says this
recipe (k as pulses at random times, 4,000 steps, read at one tick) did not
learn even two hops. A follow-up that could answer the question needs the
training task solved first: e.g. a per-tick target along the path (the front
at hop j after pulse j, as the maze CTM had a target on every path cell), or
more steps. That would be a new pre-registration, not a rescue of this one.

---

# SM2 (NEW test): spatial memory as the exact memory analogue of the maze CTM

**Status: ON HOLD until the CTM/CMM paper reproductions pass.** Written
2026-11-02, before any SM2 code or run, and committed for review only. Nothing
of SM2 has been run.

## Why SM did not test the idea

SM departed from the maze recipe it was meant to mirror, in two ways.
(1) **Readout:** SM read the last tick only. The maze CTM trains with the
CTM paper's dual-tick selection (min-CE tick + most-certain tick) and is
evaluated at the most-certain tick within the budget, so a model that has
reached its answer is never penalised for what it does afterwards. SM's
"more ticks hurt" is what last-tick readout produces.
(2) **k as pulses:** counting hop pulses turned "does activity spread through
a laid-out memory" into "can the model count", the C-series failure again.
SM2 copies `maze_spatial` (branch `maze-label-fraction`, pre-registration S2
in its header, `dual_tick_grad`) and changes only what the domain forces.

## Task (maze → memory)

* Every episode is a fresh random **tree** of N = 40 entities, each a fresh
  vector in R^16, entries N(0, 1/16). Generator: a spine of 13 entities (so
  12-hop paths exist), then the other 27 attached one at a time to a
  uniformly random existing entity of degree < 4. Branches off the path are
  the distractors (the maze's dead ends).
* Memory = one record per entity, stored as its parent link (the tree is
  rooted at the spine's first entity): `[e(A); e(parent A) or 0; 1;
  has_parent; is_start; is_goal]`, 36 channels.
* Query: a START and a GOAL entity are marked (the maze's two ends).
* Target: a per-entity mask, 1 on every entity of the unique START–GOAL tree
  path (both ends included), 0 elsewhere (the maze's BFS path mask).
* Training pool: 10,000 episodes with path length uniform in 2–6 hops (S2
  trained on a fixed 10,000-maze pool). Test: 1,000 episodes at 2–6 hops
  (in distribution) and 1,000 at 7–12 hops (never trained; the analogue of
  larger mazes). Fixed seeds. The spatial layout is redrawn each time a
  training episode is drawn (the analogue of S2's random dihedral transforms).

## Training (exactly as S2)

Per-entity 2-class CE (the maze's per-pixel CE, restricted to the 40
entities). Dual-tick selection per sample: t1 = argmin of the per-tick mean
CE, t2 = argmin of the per-tick mean entropy, loss 0.5 (CE_t1 + CE_t2),
gradient through those two ticks only (`dual_tick_grad`). The tick count is
drawn per batch uniformly in **[10, 20]**. S2 used [20, 40] for paths of up
to 16 moves = 32 pixels, i.e. about 1.25 ticks per path pixel at the
maximum. Here the longest trained path is 6 hops of about one cell each,
which gives 1.7 to 3.3 ticks per hop: at least as generous as S2. 4,000
AdamW steps × batch 16, lr 1e-3, 200 warmup, cosine, clip 1.0, weight decay
0, `modgrad_traits::optim::adamw_update`, 4 shards. Seeds 0, 1, 2.

## Eval (exactly as S2)

Prediction at the **most-certain tick** (lowest mean entropy over the
entities) within the budget. Budgets **20, 40, 80** (1×, 2×, 4× the training
maximum).

* **PRIMARY, walk-solve:** start at START. Step to the unvisited tree
  neighbour (true tree edges, the analogue of the maze's moves, which the
  verifier checks) with the highest p(on-path) > 0.5. Stop when there is
  none. Solved if GOAL is reached.
* **SECONDARY, path-exact:** the thresholded mask (p > 0.5) equals the true
  path mask on all 40 entities.

## Arms (parameter-matched ±10%; same pool, steps, seeds)

* **(b) learned layout:** a 10 × 10 sheet. ConvCtm with **S2's exact
  config**: backbone 32, 32; z_conv 32; d = 32; M_S = 4; NLM hidden 4;
  32 sync pairs; per-cell 2 logits (c_in = 36). Plus SM's link predictor in
  its fixed form `s_ij = σ(b − ‖A (parent_tail(i) − e(j))‖²)`, 257
  parameters, its own Adam at 30× lr, trained by BCE in the same loop. Links
  are accepted by descending score: each entity gets at most one parent, no
  cycles. Placement: roots in random order, BFS down each tree. A root goes
  to a random free cell; each child goes to a random free 8-neighbour of its
  parent's cell, or a random free cell if none is free. About 37.3k
  parameters.
* **(c) random layout:** as (b) with uniformly random distinct cells. Same
  parameters, predictor trained and unused.
* **(d) oracle layout:** as (b) with the true parent links. Reported, not
  judged.
* **(a) flat:** AttnCtm over the 40 records (heads 2 × d_head 16,
  n_action 32, M_S 4, NLM hidden 4, 32 sync pairs, core d = 96, out_dims 32
  = the sync feature s_t). The per-record 2-class logits are
  `[0, vᵀ tanh(W_r LN(r_i) + s_t) + c]` with W_r 32 × 36. Same dual-tick
  loss and eval. Its d is chosen to land in ±10% of (b) (about 37.0k); exact
  counts are printed before any run and d is adjusted only if out of band.
  Any flat reader must write a whole set mask from one global state. That is
  the arm's bottleneck, as in M-cmp, not a defect of the test.
* Diagnostics per seed: layout adjacency (the fraction of tree edges on
  8-neighbouring cells) and predictor exactness.

## Rule (as given)

* **YES** if (b) beats (a) on walk-solve at 7–12 hops at the 80-tick (4×)
  budget by ≥ 10 points in all 3 seeds, **and** (b) at 7–12 hops improves by
  ≥ 5 points from 20 to 80 ticks (mean over seeds).
* **NO** if (b) ≤ (a) at 7–12 hops at 80 ticks (mean).
* **INCONCLUSIVE** otherwise.
* (c) and (d) are reported. If (c) ≈ (b), the win is the spatial reader, not
  the layout.
* Sanity, only after review: each arm must learn the in-distribution task
  (walk-solve ≥ 90% at 2–6 hops at 20 ticks for (a), (b), (d)). If any
  fails, it is fixed and reported before the real run.

## Predictions

* (b): 2–6 hops about 90%; 7–12 hops about 45% at 20 ticks, rising to about
  65% at 80 ticks (the maze CTM's extrapolation shape). Adjacency about 95%
  (tree crowding breaks some links).
* (d) ≈ (b). (c): below 30% even in distribution, since a 3 × 3 spread
  cannot follow links that land anywhere.
* (a): 2–6 hops 20 to 40%; 7–12 hops under 10%, flat in ticks (M-cmp's flat
  reader reached 2.7% walk-solve on mazes).
* Verdict: YES 50%, INCONCLUSIVE 35% (most likely through the +5-tick
  clause), NO 15%.

## Compute (when released)

CPU, `MODGRAD_BACKEND=cpu`, nice, ≤ 4 threads locally. About 100 cells × 15
ticks × batch 16 per step; estimated 10 to 35 minutes per run, 12 runs.
