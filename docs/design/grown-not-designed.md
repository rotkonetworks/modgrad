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

**M3c (claims 1, 7; D2).** The Carlsen test at the M3b budgets (32 / 128 B per game), plus a new **far** cue
kind (15-30 plies from any stored position). Arm: a small encoder trained contrastively so positions of the
same game and the same player map close, codes stored at the budget. YES if it beats `near-sub` on identity
by ≥ 0.05 on **far** cues at both budgets and N ≥ 10k, without losing more than 0.05 on near cues. Also
reported: the real-vs-shuffled gap (a grown code should show it; a random code did not).

**T-offramp (claim 4; D3).** In the S1 setup, write N novel facts about known entities through the plastic
tier. For each, rank units by weight-change magnitude; measure how many of the top-k changed units have
the fact's entity among their own top activations, against a matched random-fact control. Prediction:
≥ 3x enrichment. NO if < 1.5x (writes are not off-ramps and D3 must be revisited).

**M-cmp2 (claim 6; D1).** The flat CTM core with a shared local encoder (D1), parameter-matched to S2, on
S2's exact mazes. YES if within 10 points of S2 at 11x11. This separates "the core cannot" from "the
encoder starved it".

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
