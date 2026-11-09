# E28: a token-level key for the latest change (pre-registration, reader-free)

Written 2026-11-09, **before any code or run**. Follows [e27-latest.md](e27-latest.md). E27 found that sentence keys find the event that last changed the asked key at top-1 only 25% of the time, against 87% at top-20. The misses are later events about *other* entities (Train: 135 of 142 on INVENTORY, 65 of 105 on PEOPLE). A sentence vector carries an event's topic, not whose state it changes.

**Question.** Does a token-level key (late interaction: every question token finds its best-matching event token) put the latest change on top? Alone and with E27's recency prior. Same harness, store, ground truth and splits as E27.

## 1. Keys (added to `keys25`; task-neutral, no names or templates)

| key | score of a stored event for a question |
|---|---|
| **K6** MaxSim | mean over the question's tokens (after the first) of the max over the event's tokens (after the first) of the cosine between centred block-8 states (K0's rows) |
| **K7** IDF-MaxSim | K6 with each question token weighted by its IDF (K1's weights: calibration texts plus the stored events), normalised by the sum of weights |

## 2. Rules and selection (E27's harness)

- **Rules:** TOP1 and RECENCY-λ (λ ∈ {0.25, 0.5, 1, 2, 4}, z over the episode's events) for each of K6 and K7: 12 rules. E27's SIM-TOP1 (K5) and RECENCY-1 (K5) are reported as references.
- **Selection:** on E27's Train split (seed 1, 40 units), highest pooled exact retrieval@1, ties to table order (K6 before K7, TOP1 before RECENCY-λ in increasing λ). No Test number is read before the choice.
- **Primary (Test, E27's 120 units):** the selected rule − K5 SIM-TOP1, pooled exact, paired per episode, s.e. over episodes.
  - **YES:** ≥ +20 and > 2 × s.e.
  - **NO:** < +20.
  - **INCONCLUSIVE:** otherwise.
- **Reported:** per domain and age bin; value hit; recall@{1, 5, 10, 20} for K6 and K7. On Train only, the same miss diagnostic as E27 (different entity vs the subject in another role).

**Predictions (now):**
- **K7 is selected,** with recency (RECENCY-1 or 2). IDF removes "Where", "is", "now" and "?", which every question shares, and leaves the name.
- **Test exact:** PEOPLE about 40 (role confusions remain, e.g. "Ravi is now Sanna's manager" for "Where is Ravi?"), INVENTORY about 60 (items are named once per event, and an event names its item).
- **Pooled about 50,** +25 over K5 SIM-TOP1 → **YES.**
- **What remains wrong on Train:** most misses on PEOPLE name the subject in another role; on INVENTORY, mostly a near tie between the latest change and an older change of the same item, which recency resolves only partly.
- **If NO:** retrieval by similarity of any granularity does not solve supersession on these worlds. The "now" must come from a state written per entity (consolidation), and the next test trains it.

## 3. Build and compute

- `keys25`: `Key::K6`, `Key::K7` in a separate `Key::TOKEN` list. `Key::ALL` stays E25's six candidates, so E25 reruns unchanged.
- `bin/e27_latest --keys k6k7` runs E28's rule set, writing to its own directory. E27's default rule set is unchanged.
- **Compute:** as E27, plus a 20×40-token max-cosine per question-event pair: seconds. Local CPU.
