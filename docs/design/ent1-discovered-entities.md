# ENT-1: the joined memory without the entity list (pre-registered 2026-11-13, before any code or run)

JOIN-1 and JOIN-2 still hand the memory a list of entity names. The list does three jobs: it says which words in a sentence are candidates for a write, it says that two mentions are the same entity, and it fixes the set of slots. ENT-1 removes it. **Every word of every sentence is a candidate, the write policy must decide which words are entities whose state changed, and a slot is whatever word the policy wrote under.** Test entities have names never seen in training, so the policy cannot learn the list by heart.

This is the plain version: two mentions are the same entity when they are the same word. Aliases and descriptions ("the manager", "she") need keys compared in latent space; that is the pair-state write and comes after.

## Stream

- JOIN-1's units (no outcome clauses), Train at variety level 1, same worlds and logs.
- **Test is renamed:** in every Test event line each entity name is replaced, whole word, by a new one. PEOPLE: Lena, Omar, Petra, Hugo, Yuki, Dario, Nadia, Felix. INVENTORY: vase, coin, mug, diary, glove, radio, candle, atlas, brooch, pencil, clock, teapot. None of these words may occur in any Train or original Test line (asserted). Places, containers and all other words are unchanged. Train keeps the original names.
- The harness keeps the map from new name to entity index for scoring only.

## Memory

- **Candidates:** every whole word (maximal alphanumeric run) of an event line. Features as RW-3's: mean hidden state of the word's tokens (block 22), the line's last-token state, relative position; z-scored with Train statistics of this candidate set.
- **Write policy:** RW-3's MLP and training (SUP on the change log, seeds 0/1/2, 30 epochs), on these candidates. A word that is not an entity name is a negative for every attribute. So one policy learns both "is this an entity" and "did its state change".
- **Slot:** (the word as written, lower-cased; attribute). A chain per slot, as before. Nothing tells the memory how many slots there are.
- **Budget:** B as in JOIN-1 (round(m × the true number of slots)), m ∈ {1.5, 2, 3, ∞}. A write under a wrong word creates a slot that takes room.
- **Drop policy:** JOIN-1's RL-DROP (seven features, CEM, three seeds per write seed), retrained on this arm's Train chains. SYM and FIFO also run.
- **Reading:** NOW and PAST questions as JOIN-1 (reader-free). The asked entity's chain is looked up by its name.

## Arms

| arm | candidates | same-entity |
|---|---|---|
| GIVEN-LIST | words on the true name list (JOIN-1's pipeline, on the renamed Test) | list index |
| **DISCOVERED** | every word | same word |
| ORACLE-WRITE | the log | |

## Rules

- **Validity:** ORACLE-WRITE at m = ∞ is 100 / 100. GIVEN-LIST on the *original* Test names at m = ∞ reproduces JOIN-1 (NOW 92.1, PAST 87.0 per unit) within 0.5.
- **Primary:** DISCOVERED − GIVEN-LIST, combined score, RL-DROP, m = 2, renamed Test, per unit, mean over the 9 policies each, paired by unit.
  - **THE ENTITY LIST IS NOT NEEDED:** ≥ −5 points.
  - **NO:** ≤ −15 points.
- **Reported:** both arms at every m with every drop rule; NOW and PAST; by domain; GIVEN-LIST renamed against original names (what new names alone cost); for DISCOVERED on Test: the share of writes under a non-entity word, the number of spurious slots per unit, and recall of true writes.

## Predictions (combined, m = 2, RL-DROP, renamed Test)

| | NOW | PAST | combined |
|---|---|---|---|
| GIVEN-LIST, original names (JOIN-1) | 92.1 | 82.3 | 87.2 |
| GIVEN-LIST, renamed | 87 | 76 | 81 |
| DISCOVERED, renamed | 80 | 64 | 72 |

- Primary about −9 → INCONCLUSIVE, leaning to the list still helping.
- New names alone cost GIVEN-LIST about 6 points: the name's own hidden state is half the feature.
- DISCOVERED writes about 3% of its entries under non-entity words (containers and places most). Each such slot has a head, and the drop policy protects heads, so the damage grows as the budget tightens.
- INVENTORY loses more than PEOPLE: an unseen item word next to a seen container word is the hardest case.
- If DISCOVERED lands near GIVEN-LIST, the next step is aliases (latent keys). If it fails on spurious slots, the next step is a keep-score feature for how often a slot has been written.

## Code

- `crates/modgrad-lm-memory-bench/src/bin/ent1.rs`, `benchmarks/ent1/primary_ent1.py`.
