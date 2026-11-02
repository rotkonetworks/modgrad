# Grown, not designed: what "Neural Networks Are Already Clean" changes in our design

Status: design, 2026-11-01. Source: N. Cammarata, *Neural Networks Are Already Clean* (Goodfire, 2026), a
working hypothesis the author holds at ~85%. We adopt it as a **prior that our own tests can overturn**, not
as a fact. Every adoption below ends in a decision, an invariant or a pre-registered test (README rules).

## 0. The claim, distilled

1. **One learning principle.** Networks group things because they share a pattern that is useful to build
   on (generalization, composition), not because they rarely collide (superposition as arbitrary packing).
2. **Circuit racing.** What already fires broadly and has readers captures the error first; competitors
   starve (gradient starvation). Hence generalization from the first step, coarse to fine.
3. **Recursive generalization.** A neuron grows outward along several axes, its branches branching again
   ("iy" -> "diy" -> "do it yourself"). Most residual "polysemanticity" is this, and it is local.
4. **Rare facts ride existing circuits** as small off-ramps between related routes (the umbrella taught to
   be a bee recruits bee neurons), never as isolated hidden features.
5. **Neurons are gates.** A neuron draws a distinction; its negative pole is what it keeps out, and
   matters as much as its positive.
6. **Architecture and tools decide what looks messy.** InceptionV1's late layers were bad learning
   (no residual, no LayerNorm) seen through a reward-hacked microscope, not a second principle.
7. **Read the network's own units first**; dictionaries and probes are late add-ons, and can fracture a
   unit that was already a clean idea (the V split into "cat" and "car").

## 1. Evidence we already have that fits (measured, before reading it)

| our result | reading under the prior |
|---|---|
| M-cmp: flat CTM 2.7% vs spatial CTM 99.4% walk-solve, same mazes and parameters ([maze-flat-vs-spatial.md](maze-flat-vs-spatial.md)) | claim 6: a position table spends 62% of the budget on parameters nothing can share; the shared-weight encoder lets broad features win and be reused |
| M3b NO: hand-built chunks (0.16-0.31) and random kWTA codes lost to a few raw boards at equal bytes ([carlsen-test.md](carlsen-test.md) §10) | claims 1, 7: useful chunks are grown for downstream readers; random or hand-picked keys are neither grown nor read |
| DoG priors generalize, Gabor V1 over-specializes; per-token LN lifts effective rank 4-7x | claims 2, 6: what lets general features win the race wins |
| E2 NO: 8 ticks do not beat 1 tick against a greedy teacher | claim 2: when a shallow circuit can capture the error, the deep one starves; the test needs targets a shallow circuit cannot fit |
| brain-graph: one block beats a composed graph at matched parameters | claims 2, 6: composition must be grown by the task, not imposed |

## 2. Design decisions

**D1. Encoders share weights across positions.** Any input with spatial or sequential structure (mazes,
boards, images, glimpses) enters the CTM through a translation-equivariant local encoder (conv / per-cell
shared MLP / per-token shared projection). Per-position tables are allowed only as a small additive
position code (≤ 10% of encoder parameters). Invariant (test): `encoder_shared_fraction ≥ 0.9` for every
`TokenSpec` whose domain declares a geometry. Applies to `modgrad-tasks` (`FlatEncoder` becomes the
exception, not the default) and the chess view (the 69-token board gets a per-square shared embedding).

**D2. Keys are grown, not drawn.** Long-lived memory keys (episodic index, plastic-weight keys, Carlsen
store) come from **learned** features read off the brain, trained so that what belongs together lands
together (same game, same person, same scene). Random projections (kWTA over a fixed `P`) and hashed
chunks stay only as baselines. Invariant: every key carries an `EncoderId` of a trained encoder (already
required by memory-tiers; now the encoder must be trained, not random). Test: M3c (§3).

**D3. Writes are off-ramps.** A Day write (plastic tier) must land on circuits related to what it writes.
The S1 arm that passes (`NullSpace<FullDelta>`) is kept, and gains a locality check: the weight change for a
fact concentrates on units whose own top activations relate to the fact's entities. A write that spreads
into unrelated units is a bug (interference), not storage. Test: T-offramp (§3).

**D4. Hashed memory is for the structureless tail only.** Engram-style hashing (`modgrad-memory::engram`,
n-gram hints) is the right tool where inputs have no structure to grow on (surface strings, exact
n-grams), and the wrong one for facts with entities. `memory-tiers.md` gains a column: *structure* (grown /
hashed), and a hashed tier must say why its inputs have none.

**D5. Ticks earn their keep only against shortcut-free targets.** Every tick experiment (E3 and later)
includes a slice where the best one-step policy is measurably wrong (chess positions where 1-ply greedy
and the shallow model disagree with the engine; mazes beyond the size a single sweep solves), and the
pre-registered claim is made on that slice. Curriculum rule: do not let early training be dominated by
targets a shallow circuit fits, or the deep circuit starves (claim 2).

**D6. Read the brain's own units.** The CTM already has the right unit: one neuron-level model per neuron,
and sync pairs as its readers. We name and study **neurons and sync pairs**, not dictionary features:
- every trained brain exports, per neuron: top positive and top **negative** inputs, the raw activation
  distribution (not percentiles), and its strongest readers (sync pairs and readout weights);
- at checkpoints, so growth can be watched (claim 3);
- dictionaries (SAE) only after this, and never as the primary view.
Earned names (README rule 5) now have a procedure: a neuron gets a name when its positive pole, negative pole
and readers agree and a near-miss test (essay appendix) separates it.

**D7. Microscope hygiene.** Before calling any unit messy, check the tools and the architecture:
- **sink coordinates:** the share of state energy in the largest single coordinate (a LayerNorm saliency
  sink makes maps look like one arc); reported per layer, removed from visualizations;
- **sign regimes:** wherever we use gated units (GLU in the synapse / `cortex`), activations are split by
  (gate sign, value sign), and the double-negative regime is shown separately;
- **long context:** neuron exemplars include enough context (whole episode / whole game), or long-context
  units look polysemantic.
These are checks in the export, not judgment calls.

**D8. Interpretability is a product feature of obs.** The export in D6 is logged through obs like any
other run data, and obs gets a "neurons over training" view: pick a neuron, see its top +/- exemplars at
each checkpoint, its raw distribution, its readers, and its branches as they form. This is what
experiment trackers do not offer, and what the essay's method needs (watching growth is its strongest
test). Design note to follow: `obs-neurons.md` in the modgrad.com repo.

## 3. Pre-registered tests (each written before its code)

**T-growth (claims 3, 1).** During an existing training (chess E3 or the S2 maze recipe), export each
neuron's top-64 inputs at 8 checkpoints. Measure **locality of growth**: for each neuron, the semantic
similarity (same task-level label, or embedding cosine of exemplars) between its top set at checkpoint t and
the *new* members at t+1, against a shuffled-neuron control. Prediction: new members are significantly closer
to the existing set than the control (recursive generalization), in ≥ 80% of neurons; **NO** if ≤ 50%.

**T-growth: fixed choices** (written and committed 2026-11-01, before any T-growth run or look at
top-64 data; the only inspect output seen before this was the K=8 demo summary).

- **Run.** The E2 arm-A recipe, seed 0: `episodes bc --games 1500 --eval-games 200 --steps 4000 --size s
  --seed 0 --k 8 --train-k 8 --play-ticks 1,8 --ckpt-dir benchmarks/t_growth/seed0/ckpt --ckpt-every 500`,
  binary built from d7931d9, `MODGRAD_BACKEND=cpu`, 4 threads. Checkpoints: steps 500, 1000, ..., 4000
  (8, evenly spaced; init is not one of them). Export: `episodes inspect --top-k 64 --tick last
  --eval-games 200` on all 8, one JSONL. Every checkpoint is read on the **same** 8459 held-out positions,
  so an exemplar id (the position's key) means the same input at every t; that is what makes "new member"
  well defined. Seeds 1 and 2 (same recipe) are run as a **replication**, reported next to seed 0; the
  verdict is seed 0's, and a seed that disagrees is reported as such (README rule 7 asks for 3 seeds).
- **Primary similarity (not the network).** The export carries per exemplar only the teacher's move (from-to
  in the side-to-move frame) and its move number; the board and piece type are not in it, and the code that
  regenerates the positions is private to `episodes.rs`. So the primary measure is move geometry, a
  task-level label: `sim(a, b) = 1 - (cheb(from_a, from_b) + cheb(to_a, to_b)) / 14`, `cheb` the Chebyshev
  (king-move) distance between squares, on the first 4 characters of the label (an under-promotion suffix
  is dropped). In [0, 1], 1 for the same move, deterministic, computed from the teacher, not from any
  activation. Secondary, reported only: exact-move match rate (`sim = 1[label_a = label_b]`), the same
  pipeline otherwise.
- **New members.** `new(n, t) = ids(pos_top64(n, t+1)) \ ids(pos_top64(n, t))`, for the 7 transitions.
  Each new member's score is its mean `sim` to the 64 members of `pos_top64(n, t)`; a neuron's **own** score
  pools all its new members over the 7 transitions (mean over members, so a transition weighs by its
  count). **Eligible:** ≥ 8 pooled new members; the excluded count is reported. **VOID** if fewer than 64 of
  the 128 neurons are eligible.
- **Shuffled-neuron control.** One draw: for each transition t, a neuron `m ≠ n` drawn uniformly (seeded
  PRNG, Python `random.Random(20261101)`, draws in neuron order), and n's new members at t scored against
  `pos_top64(m, t)`; pooled exactly like the own score. S = 200 draws per neuron.
- **Per-neuron rule.** `p = (1 + #{draws with control ≥ own}) / (S + 1)`; the neuron **passes** if p < 0.05.
- **Verdict.** YES if ≥ 80% of eligible neurons pass, NO if ≤ 50%, else INCONCLUSIVE.
- **Prediction.** YES: a neuron's new members sit closer (in move geometry) to its own existing top set than
  to another neuron's, at p < 0.05, in ≥ 80% of eligible neurons.
- **Secondary, not in the verdict.** (a) Exact-move match as the similarity. (b) The negative pole, for
  neurons with |min| > |max| over the data (negative-dominant: their positive top-64 is the top of a noise
  floor), same pipeline on `neg`. (c) Per-transition pass rates and new-member counts (if top sets stop
  changing late in training, that is a result, not a reason to loosen the threshold). (d) The sink neuron(s)
  of the D7 check, reported by name.
- **Known limit.** The control separates "grows near its own set" from "grows at random"; it does not
  separate recursive generalization from a selectivity that is merely stable. A YES supports claim 3 only
  together with the fact that the sets do change (new-member counts).

**T-growth result (2026-11-01): NO. Valid, not VOID.** Seed 0, primary measure: 128/128 neurons eligible,
**64 pass (50.0%)**, which is the NO side of the rule (≤ 50%). The replications agree: seed 1 64/128
(50.0%), seed 2 60/128 (46.9%), both NO. Run by `benchmarks/t_growth/run.sh` (binary from d7931d9),
analysed by `benchmarks/t_growth/analyze.py`; one line per seed in `benchmarks/t_growth/results.jsonl`.
The runs reproduce E2 arm A (seed 0: loss_ema 4.859, tick-8 move match 9.5% vs chance 3.4%).

Negative-dominant (last column) is classified at the last checkpoint (step 4000). Control-seed spread
(not the verdict; the pre-registered PRNG seed fixes it): seed 0 re-scored with `random.Random(1|2|3)` gives
63, 63, 61 of 128, so NO does not hinge on the control draws, though it sits near the INCONCLUSIVE line.

| seed | primary pass | own sim | control sim | own > control mean | median p | exact-move pass | neg pole (neg-dominant) |
|---|---|---|---|---|---|---|---|
| 0 | 64/128 (50.0%) NO | 0.504 | 0.478 | 90.6% | 0.052 | 69/128 (53.9%) | 37/65 (56.9%) |
| 1 | 64/128 (50.0%) NO | 0.496 | 0.471 | 87.5% | 0.052 | 75/128 (58.6%) | 34/67 (50.7%) |
| 2 | 60/128 (46.9%) NO | 0.489 | 0.468 | 94.5% | 0.060 | 72/128 (56.3%) | 29/70 (41.4%) |

What the numbers say:
- **The direction is there, the size is not.** In ~90% of neurons the new members sit closer to the
  neuron's own set than to the average other neuron's, but by ~0.025 on a [0, 1] scale where any two moves
  score ~0.47; p sits at the 0.05 line for the median neuron. Locality of growth is weak, not absent; by the
  pre-registered rule this is NO, and nothing here licenses calling it YES.
- **Top sets turn over, they do not grow.** Every neuron has new members at every transition; on average
  ~40 of 64 exemplars are replaced every 500 steps (283 new per neuron over 7 transitions, of 448
  possible), and turnover barely slows late (seed 0: 52 per neuron at 500→1000, 34 at 3500→4000). Per
  single transition only 9-23% of neurons pass. This is replacement more than outward growth.
- **Limits that bear on the reading.** The model is weak (9.5% move match), so this is a young network, not a
  converged one; and the only non-network feature in the export is the teacher's move, so a neuron whose
  idea is about the board (phase, material) is invisible to this measure (see the sink below). A board-feature
  similarity needs the positions in the export (or a positions dump from `episodes`); that is the next
  instrument, not a reason to re-score this run.
- **Sink neuron (D7).** Seed 0's z sink is neuron 23 at every checkpoint (35-60% of squared z): always
  positive-dominant (min ≥ -0.7 at every checkpoint, ≥ +1.2 from step 2000 on; max ≈ +14 to +20), and over
  training its top set drifts to the opening (mean move number of its top-64 falls from 12-17 to 4.6; the top
  10 at step 4000, verbatim: e2a6 b2b4 c2c3 a2a4 f2f3 h2h4 b4f8 g1f3 b1a3 b2b4). A "game phase" unit; it fails the
  move-geometry test (p = 0.065), as expected of a measure that cannot see phase. Seeds 1 and 2 have
  different, weaker sinks (n36 at 13%, n81 at 26%), which pass.

**T-growth2: fixed choices** (written and committed 2026-11-01, before any T-growth2 training or
measurement). Same question as T-growth (claims 3, 1), with the two limits that run named fixed: an older
network and a board-based similarity. **T-growth's NO stands and is not re-scored**: its runs are not
re-analysed with the new measure, and nothing below changes its verdict.

- **Run.** `benchmarks/t_growth2/run.sh BIN SEED`, binary from 7d70276 (`episodes`, which adds the
  `--positions` side file and logs held-out `eval_match` at each checkpoint; training is otherwise the code
  T-growth ran). Recipe: `episodes bc --games 6000 --eval-games 200 --steps 48000 --size s --seed S --k 8
  --train-k 8 --play-ticks 1,8 --ckpt-every 6000` (everything else default: greedy teacher, batch 64, lr 1e-3,
  warmup 100), `MODGRAD_BACKEND=cpu`, 4 threads, `nice -n 10`. 4x the games (~4x the positions) and 12x the
  steps of T-growth (~12 epochs instead of ~4); at ~27 ms/step that is ~22 min of training, under 1 h per
  seed with eval and inspect. Fixed step budget, no early stop. Checkpoints: steps 6000, 12000, ..., 48000
  (all 8, evenly spaced; init is not one). Export: `episodes inspect --top-k 64 --tick last --eval-games 200
  --positions positions.jsonl` on all 8. Every checkpoint is read on the same held-out positions, so an
  exemplar id means the same board at every t.
- **Not young (VOID gate).** The run is VOID ("young") unless the held-out move match at tick 8 of the
  last checkpoint (`eval_match` in `bc.log`) is ≥ 0.125, i.e. ≥ 3 points above T-growth's 9.5% (≈ 10 standard
  errors on ~8.5k positions). Reported, not gated: the `eval_match` curve over the 8 checkpoints (a plateau
  is change < 1 point over the last two), loss EMA. The greedy teacher breaks ties at random, so top-1
  match is capped far below 1 and "converged" can only mean "much better than T-growth and flattening".
- **Board export.** `positions.jsonl` maps each exemplar id to `{fen, step, fullmove, side, label, uci,
  repetitions}`; a test in `episodes.rs` pins the map (re-encoding the row's FEN gives exactly the tokens the
  model read under that id; the teacher's move is legal there and encodes to the exemplar's class). The
  analysis also asserts every exemplar id of the export resolves to a row with the same label.
- **Primary similarity (not the network).** Jaccard of the two boards' piece-square sets, in the
  side-to-move (POV) frame: element = (own or opponent's, piece type, square), with the board mirrored
  vertically and colours swapped when Black is to move. `sim(a, b) = |A ∩ B| / |A ∪ B|`, in [0, 1], 1 for the
  same placement; deterministic, from the FEN only. Why this one: it is the input the network reads (64
  square tokens in exactly this frame), with no hand-picked features, so a neuron that "is about" a
  configuration of the board is measured on what it can see; the POV frame avoids penalising a neuron that
  treats "my king side" alike for both colours. Its known confound: Jaccard is strongly phase-correlated
  (a full board and an endgame share little), so a pass can be partly phase; that is what secondary (a) shows.
  Castling, en passant, the clocks and repetition are not in the set.
- **Secondary, not in the verdict.** (a) **Game phase**: non-pawn material phase `ph = N + B + 2R + 4Q`
  (both sides, clamped to 24), `sim = 1 - |ph_a - ph_b| / 24`, same pipeline. (b) **Move geometry**, T-growth's
  primary, on this run (so a change against T-growth can be split into "older network" and "board measure").
  (c) The negative pole of negative-dominant neurons (|min| > |max| at the last checkpoint), Jaccard.
  (d) Per-transition pass rates and new-member counts. (e) The z sink neuron(s) of D7 by name, with the mean
  phase of their top-64 per checkpoint.
- **New members, control, rule, verdict: as T-growth.** `new(n, t) = ids(pos_top64(n, t+1)) \
  ids(pos_top64(n, t))` for the 7 transitions; a member's score is its mean `sim` to the 64 members of
  `pos_top64(n, t)`; a neuron's own score pools its new members over the 7 transitions (mean over members).
  Eligible: ≥ 8 pooled new members (excluded count reported); **VOID** if fewer than 64 of 128 are eligible
  (sets that stop changing are then the result). Control: S = 200 draws, each drawing per transition a neuron
  `m ≠ n` uniformly (`random.Random(20261101)`, draws in neuron order, for every neuron), n's new members
  scored against `pos_top64(m, t)`, pooled the same way. `p = (1 + #{control ≥ own}) / (S + 1)`; pass if
  p < 0.05. **YES** if ≥ 80% of eligible neurons pass, **NO** if ≤ 50%, else INCONCLUSIVE. Seeds 0, 1, 2 (same
  recipe); the verdict is seed 0's, the others are a replication reported next to it. Analysis:
  `benchmarks/t_growth2/analyze.py` (committed with this text; numpy for the similarity matrices).
- **Prediction.** Board similarity sees what move geometry could not (T-growth's sink neuron tracked phase),
  and an older network should hold steadier top sets, so own > control should be larger than T-growth's
  +0.025; but other neurons share broad phase preferences, which makes the control hard to beat at p < 0.05.
  YES about 35%, INCONCLUSIVE 35%, NO 20%, VOID (young or ineligible) 10%. A YES supports claim 3 only if the
  sets still change (new-member counts) and only as far as secondary (a) shows it is more than phase.
- **Known limit (as T-growth).** The control separates "grows near its own set" from "grows at random"; it does
  not separate recursive generalization from a stable selectivity. Jaccard on whole boards rewards phase and
  pawn structure more than tactics; a neuron about a tactic (a pin, a hanging piece) may still be invisible.
- **Smoke.** Before the real runs, the pipeline may be exercised once on a toy run (≤ 50 games, ≤ 300 steps,
  separate directory, deleted) to check that `run.sh` and `analyze.py` execute; its numbers are not
  results and do not change any choice above. A bug found there is fixed in code and named in the Result.

**T-growth2 result (2026-11-01): NO. Valid, not VOID.** Seed 0, primary (POV piece-square Jaccard):
128/128 neurons eligible, **52 pass (40.6%)**, the NO side of the rule (≤ 50%). The replications agree:
seed 1 48/128 (37.5%), seed 2 49/128 (38.3%), both NO. Run by `benchmarks/t_growth2/run.sh` (binary from
7d70276), analysed by `benchmarks/t_growth2/analyze.py`; one line per seed in
`benchmarks/t_growth2/results.jsonl`. One code fix after the smoke run, before the real runs: `analyze.py`
printed "selftest ok" to stdout, which broke the JSON line; it now goes to stderr (no change to any measure).
T-growth's NO stands as it was.

Not young: held-out tick-8 move match at the last checkpoint is 17.3% (seeds 1, 2: 14.4%, 15.4%), above the
0.125 bar in every seed (T-growth: 9.5%). Curve, seed 0, steps 6k..48k: 10.5, 12.0, 13.5, 14.9, 15.8, 16.2,
16.6, 17.3; the last step adds 0.7 points (plateau by the stated < 1 point; seed 1 +0.0, seed 2 +1.0, so seed 2
is still rising). Loss EMA 3.81 (T-growth 4.86); ~17-19 min of training per seed.

| seed | Jaccard pass (primary) | own / control Jaccard | own > control mean | median p | phase pass | move-geometry pass | neg pole Jaccard (neg-dominant) |
|---|---|---|---|---|---|---|---|
| 0 | 52/128 (40.6%) NO | 0.260 / 0.202 | 72.7% | 0.157 | 87/128 (68.0%) | 61/128 (47.7%) | 25/63 (39.7%) |
| 1 | 48/128 (37.5%) NO | 0.252 / 0.196 | 67.2% | 0.199 | 80/128 (62.5%) | 58/128 (45.3%) | 34/66 (51.5%) |
| 2 | 49/128 (38.3%) NO | 0.286 / 0.222 | 68.0% | 0.204 | 83/128 (64.8%) | 57/128 (44.5%) | 23/66 (34.8%) |

What the numbers say:
- **A larger gap on average does not mean more neurons pass.** Own minus control is +0.057 Jaccard (about
  28% of the control level, against T-growth's +0.025 move geometry on a 0.47 base), but fewer neurons sit
  above the control mean (73% vs 91%) and the median p is higher (0.16 vs 0.05). This is consistent with a control
  that varies a lot with which neuron is drawn (whole-board Jaccard follows how much material is on the
  board); the control's spread was not measured.
  New members land near the neuron's own set in some neurons and not in most. By the rule this is NO.
- **Phase is the axis on which growth is local.** The phase secondary passes in 62-68% of neurons (median
  p 0.012-0.015, own > control mean in 94-96%): still INCONCLUSIVE, not YES, and it is not in the verdict.
  What a neuron adds tends to share its material level more than its piece placement. This is the
  "stable selectivity" reading the known limit warned about more than recursive growth on the board.
- **The older network does not change the move-geometry answer.** On this run move geometry passes 44-48%,
  as in T-growth (47-50%). So T-growth's NO was not just youth.
- **Top sets still turn over, more slowly.** New members per neuron per transition fall from 46 (6k→12k) to
  26 (42k→48k), seed 0; every neuron changes at every transition. Per single transition, 8-22 of 128 neurons
  pass.
- **Sink (D7).** Seed 0's z sink is again neuron 23 at every checkpoint (share falls from 44% to 19%). Its
  top-64 sits at a high material level (mean phase 19.4-21.8 vs 12.5 over all positions), and it passes
  Jaccard, phase and move geometry (p = 0.02 each). Seed 1's sink moves (n126, then n60 at 11-16%, then
  n75): n60 and n126 are high-material units that pass, and n75 (low material, mean phase 7-12) fails
  Jaccard (p = 0.995) but passes phase. Seed 2's sink is n11 from step 12k on (mean phase ~8, an endgame
  unit), which passes Jaccard and phase. The sinks are game-phase units, as T-growth suspected.
- **Prediction.** I gave YES about 35%; the outcome is NO, with the predicted confound (phase) carrying
  what locality there is.

**T-sink: pre-registration** (claim 6, D7; written and committed 2026-11-02, before any T-sink code or run).
Question: is the z sink of the chess BC CTM (one neuron carrying a large share of the state's squared value,
tracking game phase: n23 in T-growth seed 0) an architecture artifact that a normalisation change removes, and
are the neurons more legible without it?

- **What is already known (stated so the rule can be judged).** The T-growth2 runs *are* the baseline recipe.
  Their final-checkpoint (step 48000) z sink shares are **19.5% (n23), 10.7% (n75), 15.5% (n11)** for seeds
  0, 1, 2, down from 44.4%, 9.1%, 22.9% at step 6000; the 35-60% figure is T-growth's young network. So an
  absolute bar alone cannot say NO (seed 1 is already under 15%, nothing is above 30%), and the rule below is
  paired per seed against the baseline. The largest sink of any recorded state at step 48000 is the synapse
  output's in seed 2 (26.5%), so "the sink moved to another state" is a live outcome.
- **Arm (one change).** A parameter-free LayerNorm on the NLM output at every tick, per example, across the
  `d_model` = 128 neurons: `z = (a - mean(a)) / sqrt(var(a) + 1e-5)`, `a` the NLM's GLU output. The normed `z`
  *is* the state: it is what the inspect records as `z`, what both sync accumulators read, and the next tick's
  synapse input. `start_activated` (tick 0's state) is not normed. Why this one: `z` is the one un-normed state
  in a path that already normalises its input (`kv_ln`) and every synapse block (LN after each linear); it is
  the CTM's analogue of the transformer's normed residual read and of the vision work's per-token LN; and the
  options "LN on the synapse input" would only re-norm what the synapse's first LN already norms after its
  linear. Why parameter-free: exactly parameter-matched (+0 parameters, core and task counts identical), no
  change to the checkpoint weight stream, and no learnable bias that could reinstate a constant coordinate by a
  second mechanism. The metric is not forced down: LN fixes each example's mean and variance across neurons,
  but one coordinate can still carry up to (d-1)/d of the squared value (one coordinate at ~sqrt(d-1), the rest
  near -1/sqrt(d)); a sink under LN has to be paid for by squashing the other 127.
- **Implementation.** A flag on the typed weights (`state_ln`, default off), honoured by
  `ctm_forward_typed_batched`, `ctm_forward_typed_batched_with_cache` (training, eval match, play, inspect) and
  `ctm_backward_typed_batched`; every other typed forward/backward entry point refuses a model with the flag on
  instead of ignoring it. `episodes bc --state-norm ln` sets it; the checkpoint header records it (absent =
  off) so `episodes inspect` rebuilds the same model. Defaults do not change. Before any real run:
  `ctm_model_backward_matches_finite_differences` passes with the flag on (a new test), the existing tests pass
  with it off.
- **Runs.** Recipe = `benchmarks/t_growth2/run.sh` exactly, plus `--state-norm ln` (`benchmarks/t_sink/run.sh`):
  `bc --games 6000 --eval-games 200 --steps 48000 --size s --seed S --k 8 --train-k 8 --play-ticks 1,8
  --ckpt-every 6000`, 8 checkpoints, `inspect --top-k 64 --tick last --eval-games 200 --positions`,
  `MODGRAD_BACKEND=cpu`, 4 threads, `nice -n 10`, seeds 0, 1, 2. **Baseline:** the flag-off path is meant to be
  bit-identical to 7d70276 (the T-growth2 binary; nothing in forward/weights changed since). Check: the new
  binary, flag off, seed 0, `--steps 6000 --ckpt-every 6000`; if its `step_006000.ckpt` is byte-identical to
  `t_growth2/seed0/ckpt/step_006000.ckpt`, the T-growth2 checkpoints are the baseline arm (re-inspected with the
  new binary, so both arms have the health fields); if not, the baseline is re-run for all 3 seeds with the new
  binary. Either way both arms are inspected by the same binary.
- **Primary (a): z sink share** = the `LayerSink` share of state `z` at the step-48000 checkpoint (share of the
  dataset's total squared value in the largest single coordinate, `modgrad_ctm::inspect`), per seed,
  `S_ln(s)` against `S_base(s)`.
- **Guard (b): held-out move match** at tick 8, final checkpoint (`eval_match` in `bc.log`):
  `M_ln(s) >= M_base(s) - 0.010` in every seed (baseline 17.3 / 14.4 / 15.4%; SE ~0.4 points on 8459 positions).
- **Verdict.** **YES** if, in all 3 seeds, `S_ln < 0.15` and `S_ln < S_base`, and the guard holds in all 3.
  **NO** if `S_ln > 0.30` in any seed, or `S_ln >= S_base` in 2 or more seeds. Otherwise **INCONCLUSIVE**
  (this includes "the sink falls but the guard fails": removed at a cost, not an artifact removed for free).
  **VOID** if a run fails or the flag-on gradcheck fails.
- **Secondary, not in the verdict.** (1) The z sink curve over all 8 checkpoints and its maximum (does LN stop
  the early 44%?), and the sink neuron's mean top-64 phase (as T-growth2). (2) The sink share of the other
  recorded states (`synapse`, `sync_out`, `pred`) at step 48000; the largest of the four is reported as "max
  over states", and a YES on z with a new sink elsewhere above `S_base` is named as a moved sink. (3) Effective
  rank of `z` (`neurons/z/erank`, inspect health, participation ratio) at step 48000. (4) Legibility: the share
  of neurons passing T-growth2's primary (POV piece-square Jaccard locality of new top-64 members against the
  shuffled-neuron control, `benchmarks/t_growth2/analyze.py` unchanged, same PRNG seed) and its phase
  secondary. (5) Double-negative regime share: mean over the 128 neurons of `regimes[3] / n` (gate < 0 and
  value < 0 of the NLM's GLU, the readout tick) at step 48000. (6) Play vs random and greedy at ticks 1 and 8.
  "More legible" is claimed only if the verdict is YES *and* the Jaccard pass share rises by ≥ 10 points in
  at least 2 seeds; otherwise legibility is reported, not claimed.
- **Analysis.** `benchmarks/t_sink/analyze.py` (committed with this text; calls the T-growth2 analysis for
  (4)), one JSON line per (arm, seed) plus a verdict line, in `benchmarks/t_sink/results.jsonl`.
- **Prediction.** The baseline sink already dissolves with training, and LN makes a dominant coordinate
  costly, so I expect `S_ln` below baseline in most seeds; but a phase coordinate is useful to the sync
  readers (a near-constant `z_c` turns the products `z_c z_j` into linear reads of `z_j`), so a phase sink of
  10-20% can survive LN. YES 35%, INCONCLUSIVE 40%, NO 25%. Erank of z higher under LN (≥ 1.2x) about 60%.
  Jaccard pass share within ±5 points of baseline about 65% (the T-growth2 sinks passed it anyway).
- **Smoke.** The arm may be exercised once on a toy run (≤ 50 games, ≤ 300 steps, separate directory,
  deleted); its numbers are not results. A bug found there is fixed in code and named in the Result.

**T-sink result (2026-11-02): NO. Valid, not VOID.** With the state LayerNorm on, the z sink is *larger* than
the baseline's in all 3 seeds (the rule's NO: `S_ln >= S_base` in ≥ 2 seeds; no seed is above 30%). The guard
holds, and the arm matches the teacher slightly *better* in every seed. Code 040d507 (pre-registration 6250b26);
the flag-on FD gradcheck passes, and a mutant without the LN adjoint fails it. The flag-off check passed: the new
binary, seed 0, 6000 steps, gives a `step_006000.ckpt` byte-identical to T-growth2's. So the T-growth2 checkpoints
are the baseline arm, re-inspected by the same binary as the arm (their sink shares and Jaccard numbers reproduce
T-growth2's exactly). Runs: `benchmarks/t_sink/run.sh` (arm) and `reinspect_base.sh` (baseline). The analysis is
`benchmarks/t_sink/analyze.py`, one line per (arm, seed) plus the verdict line in `benchmarks/t_sink/results.jsonl`.
Smoke run: no bug found. The arm takes ~20-23 min of training per seed (baseline 17-19).

| seed | z sink base → LN (neuron) | move match base → LN | z sink at 6k → 48k, LN (base) | max over states, LN | z erank base → LN | Jaccard pass base → LN | phase pass | dneg share |
|---|---|---|---|---|---|---|---|---|
| 0 | 19.5% (n23) → **27.0%** (n23) | 17.3 → 18.1 | 16.4 → 27.0 (44.4 → 19.5) | z 27.0% | 12.8 → 6.8 | 40.6 → 41.4% | 68.0 → 71.1% | 0.19 → 0.15 |
| 1 | 10.7% (n75) → **15.6%** (n75) | 14.4 → 15.2 | 17.6 → 15.6 (9.1 → 10.7) | synapse 15.7% | 13.3 → 8.0 | 37.5 → 37.5% | 62.5 → 63.3% | 0.32 → 0.21 |
| 2 | 15.5% (n11) → **28.8%** (n5) | 15.4 → 16.1 | 20.5 → 28.8 (22.9 → 15.5) | synapse 30.3% | 7.0 → 9.5 | 38.3 → 37.5% | 64.8 → 60.9% | 0.26 → 0.18 |

What the numbers say:
- **The sink is not an artifact this normalisation removes; under LN it grows.** Baseline sinks shrink over
  training (44 → 19%, 23 → 15%). Under LN they start lower at 6k steps in seeds 0 and 2, then climb steadily to
  27-29%. In seed 0 it is the *same neuron*: n23 is the sink with and without LN. Seed 1's sink is n75 in both arms.
  A per-example LN makes a dominant coordinate costly (the other 127 are squashed to pay for it), and the network
  pays anyway. So the coordinate is doing something the readers want, not drifting in unconstrained scale.
- **It is still a phase unit.** The LN sinks' top-64 sit at low or mid material: n23 mean phase 15.9 at 48k
  (baseline n23: 19.8, all positions 12.5), n75 6.9-7.4, n5 8.4-10.5. The same kind of unit as in T-growth2, at a
  different point of the phase axis.
- **The guard holds with room to spare: LN helps the task a little.** Move match is +0.7 to +0.8 points in every
  seed (about 2 SE each), with a lower loss EMA (3.72/3.68/3.79 vs 3.81/3.87/3.96) and play vs random at tick 1 up
  by 0.05-0.12 (0.52-0.54 vs 0.43-0.48). That is a side result, not a verdict: one recipe, one budget.
- **Neurons are not more legible.** The Jaccard pass share moves by -0.8 to +0.8 points (no claim; the bar was
  +10 points in 2 seeds). The phase pass share moves by -4 to +3 points. The z effective rank *falls* in seeds 0
  and 1 (0.53x, 0.60x) and rises only in seed 2 (1.36x). So the vision result (LN lifts rank 4-7x) does not
  transfer: there LN fixed a collapsed input, and here the input is already normed (`kv_ln`). The double-negative
  regime share falls in every seed (0.19/0.32/0.26 → 0.15/0.21/0.18).
- **Sinks elsewhere.** The synapse output's sink is ≥ the z sink in seeds 1 and 2 under LN (15.7%, 30.3%; seed 2's
  is above the 30% line on a secondary state). That is consistent with the sink being wanted somewhere in the loop,
  not with LN moving it out.
- **Prediction.** I gave YES 35%, INCONCLUSIVE 40%, NO 25%, and expected LN to lower the sink. It raised it. The
  "useful to the sync readers" mechanism I named as the reason a sink might survive fits the outcome better than
  the artifact reading, though this test does not isolate it. A direct test would give the sync readers a constant
  input (a bias pair), which removes the sink's suspected job rather than its scale. Erank ≥ 1.2x (60%) held in 1
  of 3 seeds; Jaccard within ±5 points (65%) held in 3 of 3.
- **Reading under claim 6.** "Architecture decides what looks messy" is not supported for this unit. The sink
  survives, and strengthens under, the most direct normalisation change, and it keeps a clean task meaning
  (material phase). D7 should keep reporting it and removing it from visualizations, but it should be read as a
  real phase unit with large magnitude, not as a microscope artifact.

**M3c (claims 1, 7; D2).** The Carlsen test at the M3b budgets (32 / 128 B per game), plus a new **far** cue
kind (15-30 plies from any stored position). Arm: a small encoder trained contrastively so positions of the
same game and the same player map close, codes stored at the budget. YES if it beats `near-sub` on identity
by ≥ 0.05 on **far** cues at both budgets and N ≥ 10k, without losing more than 0.05 on near cues. Also
reported: the real-vs-shuffled gap (a grown code should show it; a random code did not).

**T-offramp (claim 4; D3).** In the S1 setup, write N novel facts about known entities through the plastic
tier. For each, rank units by weight-change magnitude; measure how many of the top-k changed units have
the fact's entity among their own top activations, against a matched random-fact control. Prediction:
≥ 3x enrichment. NO if < 1.5x (writes are not off-ramps and D3 must be revisited).

**T-offramp: fixed choices** (written and committed 2026-11-01, before any T-offramp code ran; nothing about
probe activations or write locations of the 360M was looked at before this).

- **Setup kept from S1** (`s1_forgetting` / `s1_generic`): SmolLM2-360M, f32, CPU; plastic site the MLP
  `down` projections of blocks 12-19 (8 matrices, 960 x 2560); the passing arm `NullSpace<FullDelta>` written
  through `Day::write`, one tier per order, facts written in sequence; S1's 5 relation templates and their
  10 values each; lr 0.1 (S1's pilot for Null), at most 40 steps, stop at value loss < 0.05.
- **What changes, and why it is not a VOID.** S1's facts are about *synthetic* people (`synthetic_name`), which
  the LM does not know; the test asks for known entities. So the entity pool is replaced, nothing else:
  96 candidate famous people, 12 in each of 8 categories (physicist, singer, painter, writer, actor,
  composer, footballer, politician), the list fixed in `t_offramp.rs`. **Known** = at the prompt
  `"{E} was a famous"` the first token of the entity's own category word beats the other 7 categories' (8-way,
  base model, no overlay). Entities that fail are dropped and counted. A fact is then counterfactual and
  novel ("Albert Einstein's cat is called Mochi"); the write path is S1's, byte for byte.
- **Unit.** One MLP neuron: neuron j of block b, i.e. column j of that block's `down` (the input of `down`);
  8 x 2560 = 20,480 units, pooled over blocks.
- **Weight change per unit, per fact.** `c(u, f) = ||ΔW_after[:, j] - ΔW_before[:, j]||_2`, the tier's overlay
  just before and just after fact f's write (so it is f's own change, including the null-space projection
  off earlier facts' directions). Note: NullSpace projects in the 2560-d input space, i.e. it directly steers
  which neurons later facts may write; fact 1 is plain FullDelta.
- **k** = 64 top units per fact by `c(u, f)` (0.3% of units).
- **A unit's top activations.** Activation `a_j = silu(gate_j) * up_j` (the input of `down`), base model, no
  overlay, read at the **last token of the entity** in 6 neutral probe sentences per entity, none of them a
  write template (fixed in `t_offramp.rs`, e.g. "Yesterday I read a long article about {E} in the
  newspaper."). Per unit, entity score = mean over the 6 sentences of `|a_j|` (both poles: the gradient on a
  `down` column scales with `|a_j|`, and D6 says the negative pole counts). The probe pool is **all known
  entities** (M of them), not just the written ones. **"Entity among the unit's top activations"** = the
  entity is in the unit's top **K = 5** entities by that score (base rate 5/M).
- **Facts.** One fact per entity: per order, the known entities shuffled by a seeded `SimpleRng`, the first
  **N = min(64, M)** written, each with relation `rng.below(5)` and value `rng.below(10)`.
- **Matched random-fact control.** For fact f (entity e, relation r): the top-64 units of every *other* written
  fact g of the same order with the **same relation** (a fact of the same template and write locus, about a
  different random known entity), counted for e: `ctrl(f) = mean_g hits(top64(g), e)`. `own(f) = hits(top64(f),
  e)`. This absorbs hub units every write of a template touches. Facts with no same-relation partner are
  dropped from both sums (counted).
- **Enrichment** `= sum_f own(f) / sum_f ctrl(f)`. 95% CI: bootstrap over facts, 2000 resamples,
  `random.Random(20261101)`.
- **Seeds.** Order seed 0 decides the verdict; orders 1 and 2 (other entity order and relation/value draws) are
  replications, reported next to it, a disagreeing seed reported as such.
- **Verdict.** YES if enrichment ≥ 3, NO if < 1.5, else INCONCLUSIVE. **VOID** if fewer than 30 entities are
  known, if more than 10% of writes hit the 40-step cap, or if `sum_f ctrl(f) = 0`.
- **Prediction.** About 2x, INCONCLUSIVE (I put ~30% on YES, ~30% on NO). Reason: the gradient on column j is
  `sum_t delta(t) a_j(t)` and most of it comes from the last prompt token and the value tokens, not the
  entity's own position, so only the entity information carried forward to those rows links the write to
  entity-selective neurons.
- **Secondary, not in the verdict.** (a) k in {16, 256}, K in {1, 10}. (b) A random-units control (64 units
  drawn uniformly). (c) Enrichment for facts 1-32 vs 33-64 (does the null-space projection push later writes
  off entity neurons?). (d) Activation at the mean over the entity's tokens instead of the last. (e) Positive
  pole only (top-K by mean signed `a_j`). (f) Hub units: units in the top-64 of more than half the facts,
  counted (D7). (g) Recall of each fact right after its write and of all at the end (S1's 10-way). (h)
  Surface control, order 0 only, if time: the same pipeline with 64 S1 synthetic names as the entity pool
  (probe pool = those 64); enrichment there would mean the measure sees name *tokens*, not known entities.
- **Known limit.** The probe is entity mentions only, so "top activations" means top among entities, not top
  over all text; a neuron whose idea is the relation, not the entity, is invisible here, and is exactly what
  the same-relation control cancels.

**T-offramp result (2026-11-01): INCONCLUSIVE (seed 0: 2.58x, 95% CI 2.16-3.02). Valid, not VOID.** 95 of 96
candidates count as known (one singer fails), so M = 95 and N = 64. Seed 0 had 4/64 writes at the 40-step cap
(6%, under the 10% VOID line) and recalls 63/64 after its write and at the end. The run is
`t_offramp` (a0bee5d, `crates/modgrad-lm-memory-bench/src/bin/t_offramp.rs`), CPU, 4 threads, ~14 min per
order. It is analysed by `benchmarks/t_offramp/analyze.py`, one line per (pool, order) in
`benchmarks/t_offramp/results.jsonl`.

| order | own hits / 64 | same-rel ctrl | random units | enrichment (CI) | rule | capped | k16 K1 | 1st / 2nd half |
|---|---|---|---|---|---|---|---|---|
| 0 (verdict) | 8.25 | 3.20 | 3.40 | **2.58** (2.16-3.02) | INCONCLUSIVE | 4 | 6.7 | 2.89 / 2.24 |
| 1 | 9.56 | 3.22 | 3.39 | 2.97 (2.52-3.47) | INCONCLUSIVE | 5 | 7.7 | 2.54 / 3.38 |
| 2 | 9.89 | 3.21 | 3.40 | 3.08 (2.70-3.49) | VOID (9 capped, 14%) | 9 | 7.3 | 3.12 / 3.03 |
| synthetic names, 0 (surface control) | 12.42 | 4.83 | 5.00 | 2.57 (2.26-2.88) | VOID (8 capped) | 8 | 6.7 | 2.48 / 2.67 |

(The base rate is K/M = 5.3% for known entities, so 3.4 of 64 units. For the 64 synthetic names it is 7.8%.)
Departures from the fixed choices, both minor: the "random units" column is the analytic expectation (k x the
share of units with e in their top-K), not a draw of 64 units, which is the same in expectation. The synthetic arm
was pre-registered as a secondary. `analyze.py` applies the primary cap rule to every arm, which is why that
arm is labelled VOID in `results.jsonl`. Its number is used here only as the secondary it is.

What the numbers say:
- **Writes are local; on the cap rule, writes are not diffuse (not NO).** The top-64 changed units hold the
  fact's own entity 2.6-3.1x more often than a same-template write about another entity. The control sits at
  the random-unit rate (3.2 vs 3.4), and no unit is in the top-64 of more than half the facts. So
  there are no template hubs, and the excess is entity-specific. It sharpens toward the top: at k = 16 and
  K = 1, the entity's single most responsive neurons are 6.7-7.7x over-represented. The rule asks ≥ 3x at
  k = 64, K = 5. Seed 0 is below that, seed 1 just below, and seed 2 just above but VOID on the step cap.
  This is INCONCLUSIVE, close to the line, and not a YES.
- **The null-space projection does not push later writes off entity neurons.** The half-split has no
  consistent sign (2.89/2.24, 2.54/3.38, 3.12/3.03).
- **The surface control matches (the main surprise).** Synthetic names the LM has never seen as names, though every subword piece is familiar ("Pemar",
  "Zosel") give the same enrichment, 2.57x, with the same k/K profile. So what this measure sees is
  name-token selectivity: neurons that respond to these name tokens are the ones the write moves. That is
  claim 4's mechanism at the token level ("rides what already fires for this input"). It is not evidence that a
  fact about a *known* entity joins the entity's *knowledge* circuit, since an unknown name does the same.
  Mechanically this is close to expected: a `down` column's gradient scales with that neuron's activation on
  the write prompt, and the name's activations carry forward. The excess over the same-template control is
  real but cheap.
- **D3 stands as a locality invariant, not as an off-ramp claim.** "The weight change concentrates on units
  that respond to the fact's entity" holds at ~2.5-3x with this tier. "Rides the entity's existing circuits"
  is not separated from "rides the name's token units" by this test. Separating them needs a probe that
  does not contain the name: entity descriptions ("the physicist who proposed relativity") or the known
  attribute. Then the known/synthetic gap would be the off-ramp signal. That is a follow-up to pre-register, not
  a re-scoring of this run.
- **Readings, secondaries.** Mean |a| over the entity's tokens gives 2.30 / 2.57 / 2.73. The positive pole only
  gives 1.95 / 2.14 / 2.21, so the negative pole carries part of the signal, as D6 says. Capped writes still
  recall: the 40-step cap is a loss threshold, not failure, and recall at the end is 97-100% in every run.

**M-cmp2 (claim 6; D1).** The flat CTM core with a shared local encoder (D1), parameter-matched to S2, on
S2's exact mazes. YES if within 10 points of S2 at 11x11. This separates "the core cannot" from "the
encoder starved it".

**M-cmp2 result (2026-11-01): NO. Valid, not VOID.** Run by `maze_cmp run --encoder shared`
(`crates/modgrad-tasks/src/bin/maze_cmp.rs`, whose header holds the pre-registration, committed before any run
in 3f2064b, and the full RESULT; raw lines in `crates/modgrad-tasks/results/maze_cmp.jsonl`). Encoder: shared
4-token embedding (16 channels), three residual dilated (1, 2, 4) 3x3 conv blocks, then one linear read of
[features at the current-cell marker, at the goal marker, crop mean, goal-minus-current offset] into the
core's 32-d observation; no position table (shared fraction 1.000, asserted). 27,252 parameters (core 18,464,
encoder 8,656, head 132), -1.0% against S2's 27,522; S2's exact mazes, 64,000 presentations, K = 8, 3 seeds.

| walk-solve % | shared encoder (M-cmp2) | flat, position table (M-cmp) | S2 spatial | maze_dt |
|---|---|---|---|---|
| 11x11 | 53.5 (51.9, 54.0, 54.6) | 2.7 | 99.4 | 100.0 |
| 17x17 | 34.6 (35.4, 35.0, 33.4) | 0.3 | 96.6 | 99.7 |
| 25x25 any | 7.1 | 0.0 | 88.8 | 66.6 |
| 33x33 any | 3.6 | 0.0 | 76.6 | 37.2 |

The rule needs >= 89.4 at 11x11; it is 53.5. Next-move accuracy at tick 8 on 11s is 0.875 (table arm 0.428).
Reading: the position table was most of the M-cmp collapse (claim 6 supported in direction: +51 points at 11x11,
and the larger boards now partly transfer), but the sharing alone does not make the flat core match S2. A single
32-vector core cannot propagate over the lattice; per-move accuracy 87.5% compounds over a walk. The NO is for
this encoder and budget, not a proof against every flat core. Prediction (NO, about 20% YES) held.

**E3 amendment (D5).** E3 (calibration and adaptive ticks) reports its primary claim on the shortcut-free
slice, defined before training as positions where the 1-ply greedy move and the engine's best move differ
by ≥ 0.1 in win probability.

## 4. What we do not adopt

- That superposition never happens. We keep it as the **last** hypothesis, after tools, architecture and
  recursive generalization, as the essay recommends, and we would update on one clean counterexample.
- Its numbers for models we cannot inspect (Kimi K3, Qwen3.6): not used as evidence here.
- Any single "cleanliness score" as a target. We measure locality of growth, enrichment, and task outcomes.

## 5. Order

1. D7 checks and D6 export in `modgrad-ctm` (cheap; makes everything after visible).
2. T-growth on a run we already train (no new model).
3. M-cmp2 and M3c in parallel (both CPU, small).
4. T-offramp with the S1 harness.
5. D8 in obs, built on the export from step 1.
