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
