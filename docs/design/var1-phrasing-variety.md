# VAR-1: does training on more phrasings carry the pair-state writer to unseen phrasing? (pre-registered 2026-11-12, before any code or run)

Three results ended at the same wall: RW-3 (write decisions on held-out templates F1 0.60–0.68), RW-3b, and HEBB-1 (set A 0.96, new names 0.92, new templates 0.56). Each generator has 3–6 training wordings per fact type. VAR-1 changes one thing: the number of training wordings. The model, the test worlds and the bar are HEBB-1's.

## What changes

`jg0.rs` gets **extra training-only wordings**, used only when a variety level asks for them. The held-out wordings, and therefore every TEST, B and C world, are byte-identical to HEBB-1's.

| piece | HEBB-1 (level 0) | level 1 | level 2 |
|---|---|---|---|
| fact templates per relation | 4 | 10 | 16 |
| stamp templates | 3 | 7 | 12 |
| feeling descriptions per feeling | 6 | 11 | 16 |
| question wordings per kind | 2 | 4 | 6 |
| narrator frames | 3 | 5 | 6 |

Level 1 is a fixed prefix of level 2's lists.

**Rules for the new wordings (enforced by unit tests):**
- every slot of the piece occurs exactly once; facts keep the "They / Their" form (no name), stamps keep the name;
- no feeling stem (`FEELING_STEMS`) and no feeling label in any text;
- no new training wording equals a held-out wording, and none shares a run of 3 consecutive words (slots excluded, case-folded) with a held-out wording of the same piece;
- stamps vary the order of name, day and place (the single held-out stamp puts the day first);
- a new feeling description must describe behaviour, as the existing ones do, and must not reuse a content word that occurs only in the held-out descriptions of that feeling (listed in the test).

## Arms

HEBB-SPARSE exactly as HEBB-1 (same sizes, 20,000 steps, three seeds), trained at level 1 and at level 2. Level 0 is HEBB-1's recorded run and is not rerun. Set A is drawn at the arm's own level (seen names, seen wordings); B, C and TEST are HEBB-1's.

## Rules

- **Harness check:** at level 0 the first evaluation line of seed 0 equals HEBB-1's (same TEST worlds, same numbers).
- **Primary:** HEBB-SPARSE at level 2, M1 raw on TEST, mean of three seeds.
  - **VARIETY CARRIES IT:** ≥ 0.590 (HEBB-1's bar: floor + 20 points).
  - **NO:** < 0.527 (less than +3 points over level 0's 0.497).
  - **PARTLY:** otherwise.
- **Secondary:** set B and the per-attribute table at each level; the slope from level 0 to 1 to 2; set A at level 2 (must stay ≥ 0.90, else the model no longer fits the wider training set and the test is of capacity).

## Predictions

| | level 0 (measured) | level 1 | level 2 |
|---|---|---|---|
| TEST M1 raw | 0.497 | 0.56 | 0.61 |
| set B | 0.555 | 0.63 | 0.69 |
| TEST relations | 0.47 | 0.56 | 0.62 |
| TEST day | 0.43 | 0.70 | 0.80 |
| TEST feeling | 0.27 | 0.30 | 0.34 |
| set A | 0.96 | 0.94 | 0.92 |

- The day should move most: its failure is word order in the one held-out stamp, and the new stamps vary the order.
- The feeling should move least: the held-out descriptions share almost no words with the training ones, and the writer reads input embeddings, not meanings.
- Primary about 0.61 → **VARIETY CARRIES IT**, narrowly; about a 50% chance.

## What follows

- **Carries it →** the same widening goes into state_track (RW-3's PEOPLE write policy) and the sparse pair-state write replaces the given entity list there.
- **NO or PARTLY with a flat slope →** more wordings of the same kind will not do it; the writer's input changes from the LM's input embeddings to its contextual hidden states (block 22), which RW-3 showed carry what a sentence says.
- **Feeling stays at chance while the rest moves →** the feeling needs the contextual input whatever the variety; recorded as such.

## RESULT (2026-11-12): VARIETY CARRIES IT (level 2 TEST 0.674, +17.7 points over level 0; bar 0.590)

Three seeds per level, 20,000 steps, `benchmarks/var1/primary_var1.py`. Harness check: at level 0 the first evaluation line of seed 0 equals HEBB-1's digit for digit.

| | level 0 (HEBB-1) | level 1 | level 2 | predicted (1 / 2) |
|---|---|---|---|---|
| **TEST M1 raw** | 0.497 | 0.620 | **0.674** | 0.56 / 0.61 |
| seeds | 0.467 / 0.499 / 0.524 | 0.519 / 0.631 / 0.711 | 0.740 / 0.614 / 0.669 | |
| set B (seen names, new wording) | 0.555 | 0.668 | 0.718 | 0.63 / 0.69 |
| set A (seen, seen, own level) | 0.959 | 0.906 | 0.910 | 0.94 / 0.92 |
| set C (new names, level-0 wording) | 0.923 | 0.885 | 0.883 | |
| TEST relations | 0.47 | 0.64 | 0.76 | 0.56 / 0.62 |
| TEST day | 0.43 | 0.65 | 0.60 | 0.70 / 0.80 |
| TEST place | 0.87 | 0.86 | 0.81 | |
| TEST feeling | 0.27 | 0.28 | 0.37 | 0.30 / 0.34 |
| active fraction of the key | 0.074 | 0.092 | 0.182 | |

- **Primary:** 0.674 ≥ 0.590 → **VARIETY CARRIES IT**. This is the bar JG-0, RW-1 and HEBB-1 all missed (floor + 20 points; here floor + 28). Every level-2 seed clears it (lowest 0.614). Set A at level 2 is 0.910, above the 0.90 capacity guard.
- **The slope has not flattened:** +12.4 from level 0 to 1, +5.4 from 1 to 2. The bound relations rise steadily (0.47 → 0.64 → 0.76).
- **Not converged:** final train CE is 0.14 at levels 1 and 2 against 0.07 at level 0, and seed spread is wide (0.61–0.74). The same 20,000 steps now cover four times the wordings.
- **Wrong predictions:** the day moved less than I said (0.60, predicted 0.80) and fell from level 1 to 2; varying the stamp order was not the whole of it. The place fell a little (0.87 → 0.81). The feeling moved slightly more than predicted (0.37) and remains the weakest attribute: unseen behaviour descriptions are still mostly unread from input embeddings.
- **Caveat on the wordings:** the new training wordings pass the registered leak rules (no shared three-word run with a held-out wording), and some are still close paraphrases of held-out ones ("Their cat answers to the name {V}" against the held-out "The cat they look after answers to {V}"). That closeness is what more variety buys, and it also means the test measures coverage of a neighbourhood of phrasings, not arbitrary rewording.

**What it settles.** The wall that RW-3, RW-3b and HEBB-1 ended at was the training generator, not the mechanism. The sparse pair-state writer binds person to fact and reads unseen wording once it has seen enough wordings.

**What follows.**
1. The same widening for state_track's PEOPLE events, and RW-3's write policy retrained on it (its held-out-wording decisions were F1 0.60–0.68).
2. The pair-state write in place of the given entity list in that stream, with overwrite when a key gets a new value.
3. For the feeling and the remaining gap: the writer's input from the LM's contextual hidden states (block 22) instead of its input embeddings. Longer training at level 2 is the cheap first check.

## VAR-1b: longer training at level 2 (pre-registered 2026-11-13, before the run)

VAR-1 ended unconverged (train CE 0.14 at 20,000 steps, seed spread 0.61–0.74). One change: **60,000 steps** at level 2, same three seeds, everything else identical.

- **Primary:** TEST M1 raw, mean of three seeds, 60,000 steps − 20,000 steps (0.674), paired by test world (`per_world` in `summary.json`, seeds averaged per world). **LONGER HELPS** if ≥ +3 points and > 2 s.e.; **NO** if < +1; else INCONCLUSIVE.
- **Secondary:** per attribute (feeling 0.37, day 0.60), set A / B / C, seed spread, final train CE.
- **Predictions:** TEST 0.72; relations 0.82; day 0.65; feeling 0.40 (it needs meaning, not more steps); seed spread narrows to under 0.06. About 65% for the primary.
- Scored with `benchmarks/var1/primary_var1b.py`.

### VAR-1b RESULT (2026-11-13; `benchmarks/var1/l2x3_s{0,1,2}`): **NO**, longer training does not help

**Primary:** 60,000 steps − 20,000 steps, TEST, paired by world: **−0.1 points** (s.e. 0.2, 1,000 worlds).

| level 2 | TEST (seeds) | A | B | C | train CE |
|---|---|---|---|---|---|
| 20,000 steps | 0.674 (0.740 / 0.614 / 0.669) | 0.910 | 0.718 | 0.883 | 0.141 |
| 60,000 steps | 0.674 (0.743 / 0.610 / 0.667) | 0.930 | 0.731 | 0.888 | 0.101 |

TEST per attribute at 60k: day 0.613, feeling 0.355, place 0.803, relations 0.760 / 0.750 / 0.760 (20k: 0.597, 0.372, 0.810, 0.754 / 0.759 / 0.752).

- Each seed lands within half a point of its own 20k value. The seed spread (0.61 to 0.74) is a property of the initialisation, not of unfinished training.
- Seen wording improved a little (A +2, B +1.3); unseen names with unseen phrasing did not move. The limit at level 2 is not optimisation.
- **Predictions, recorded honestly:** TEST 0.72 (got 0.674), relations 0.82 (got 0.76), day 0.65 (got 0.61), feeling 0.40 (got 0.36). All wrong in the same direction: I read the unconverged train CE as headroom on Test.
- **What follows:** more steps is closed. The remaining levers are more wording variety (level 2 was the largest step so far), the seed spread (which initialisation property separates 0.74 from 0.61), and contextual hidden states as writer input for the feeling (0.36).
