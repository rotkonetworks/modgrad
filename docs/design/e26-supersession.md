# E26: the episodic tier on facts that change (pre-registration)

Written 2026-11-09, **before any code or run**. Follows [e25-keys.md](e25-keys.md). The episodic tier recalls static facts at 86.7% on reworded questions, with unique names. This test is the who/where-*now* problem: the same entity changes again and again, and the store holds every old value (E8's supersession failure; state-tracking.md).

## 1. Setup

- **Worlds:** state-tracking's simulators (unchanged), PEOPLE and INVENTORY, Test split, seed 0. There are 60 episodes per domain, at 40, 60 and 80 events (20 each), and 20 questions per episode, as registered there.
- **Store:** every event line of the episode, stored once in event order, with its event index as `when`.
- **Key:** E25's K5, with the question text as the query.
- **Reader:** SmolLM2-360M, log-prob scoring with the options prompt, scored per question.

**Conditions (the reader's context before the question; the opening is always included, as in state-tracking):**

| condition | context after the opening |
|---|---|
| NONE | nothing |
| LAST-CHUNK | the last 10 events |
| FULL | all events |
| ORACLE-STATE | the true final state (state-tracking's ORACLE) |
| **EP-TOP1** | the single most similar stored event |
| **EP-RECENT** | of the 5 most similar stored events, the latest |
| **EP-TOP5** | the 5 most similar stored events, in event order (oldest first) |

## 2. Metrics and rules (state-tracking §3)

- Accuracy at age ≥ 1 (an entity last changed before the last chunk), per domain, calibrated (score − NONE score) as state-tracking's primary.
- **Reader validity:** ORACLE-STATE − NONE ≥ 20 on the raw sum, at age ≥ 1. An invalid reader makes no claim.
- **Primary:** EP-TOP5 − LAST-CHUNK at age ≥ 1, pooled over both domains. These are paired items, with the std over episodes.
  - **YES:** ≥ +10 and > 2 × std;
  - **NO:** < +10;
  - **INCONCLUSIVE:** otherwise.
- **Reported:**
  - EP-TOP1 and EP-RECENT;
  - EP-TOP5 against FULL;
  - the stale-value rate (state-tracking's) per condition;
  - accuracy by age bin;
  - **retrieval@5:** whether the entity's latest change is among the 5 retrieved.

**Predictions (now):**
- The 360M is **valid on PEOPLE** (single sentences such as "X is at Y") and borderline on INVENTORY.
- EP-TOP5 beats LAST-CHUNK at age ≥ 1 by about +15 (YES): LAST-CHUNK does not contain the entity's last change at age ≥ 1, while the top-5 retrieved usually does.
- EP-TOP1 has the **highest stale-value rate**: similarity does not prefer the newest value.
- EP-RECENT sits between the two.
- FULL is about equal to EP-TOP5 at 40 events and worse at 80 (dilution).

## 3. Build and compute

- `bin/e26_supersede`, reusing `state_track` (episodes, questions, opening, options prompt, scoring) and `keys25`. Nothing changes in either.
- **Compute:** 120 episodes × 20 questions × 7 contexts on the 360M, CPU; about an hour at nice 19, under the supervisor.

## Amendment 1 (2026-11-09, before the registered run)

- **The "std" in §2 is the standard error of the mean per-episode difference** (EP-TOP5 − LAST-CHUNK, over episodes). §2's rule reads "> 2 × std".
- **Retrieval@5 is reported as "gold value in the 5 recalled events".** The simulators do not expose which event is an entity's last change, and the gold value appearing in a recalled event is the computable proxy.
- **Build:**
  - the four fixed contexts are scored once per episode. Rows are identical to the per-question build (checked on episode 0: 20 of 20 rows identical);
  - the run is sharded 8 ways on bkk07.
- **Seen before this amendment:** only that 2-episode check, plus one episode of the stopped first launch. Its numbers (n = 18 questions) changed nothing here.

## RESULT (2026-11-09, bkk07 CPU, 8 shards, 120 units × 20 questions; `benchmarks/e26_supersede/summary.txt`, `by_age.txt`): **INVALID READER, no claim**

At age ≥ 1, calibrated / raw:

| | NONE | LAST-CHUNK | FULL | ORACLE-STATE | EP-TOP1 | EP-RECENT | EP-TOP5 | gold in top 5 |
|---|---|---|---|---|---|---|---|---|
| PEOPLE (n = 593) | 14.2 / 18.4 | 15.2 / 18.4 | 16.9 / 17.9 | 23.6 / 18.0 | 16.7 / 19.9 | 20.7 / 17.9 | 21.6 / 18.5 | 74.9% |
| INVENTORY (n = 567) | 23.5 / 23.1 | 30.0 / 27.7 | 32.6 / 26.6 | 31.0 / 27.5 | 42.2 / 33.5 | 33.0 / 29.3 | 38.4 / 27.2 | 34.2% |
| pooled (n = 1,160) | 18.7 / 20.7 | 22.4 / 22.9 | 24.6 / 22.2 | 27.2 / 22.7 | 29.1 / 26.6 | 26.7 / 23.4 | 29.8 / 22.8 | 55.0% |

- **Validity (ORACLE-STATE − NONE, raw, needs ≥ 20):** PEOPLE −0.3, INVENTORY +4.4, pooled +2.0. **The reader fails on both domains.** With the true final state in its context, the 360M still answers no better than with nothing. By §2, an invalid reader makes no claim.
- **The primary, computed but void:** EP-TOP5 − LAST-CHUNK = +7.6 (per-episode sd 13.5, s.e. 1.2, 120 episodes). By the number alone that is NO (< +10). It is not a verdict, because the reader cannot use even the oracle.
- **Retrieval (independent of the reader):** with K5, the gold value is among the 5 recalled events for **74.9%** of PEOPLE questions and **34.2%** of INVENTORY questions. INVENTORY's events are near-identical counts of the same items, so similarity alone does not find the latest one. This part of the measurement holds whatever the reader.
- **Build check:** state-tracking's own smoke run (`benchmarks/state_track/smoke_smollm2-360m_n3_e40_s0`, separate harness) also finds the 360M INVALID on PEOPLE: calibrated ORACLE-STATE 26.9 at age ≥ 1, ORACLE − NONE +7.7. E26's 23.6 agrees, so the failure is the reader, not E26's context building.
- **The gold-in-top-5 figure is a proxy and overstates retrieval.** Place and person names recur in other entities' events, so an event about someone else at the same place counts as a hit. E27 measures the exact figure: the event that last changed the asked key.
- **Not reported:** the stale-value rate. The run computed it but the rows did not save it (a build gap; `rows` keeps raw/cal and drops the stale flag). Getting it needs a rerun, which is pointless with this reader.
- **By age** (`by_age.txt`): nothing distinguishable from noise at this reader's level.

**Predictions:**
- I predicted the 360M would be valid on PEOPLE. It was not (−0.3). Wrong.
- The rest (EP-TOP5 +15, TOP1 most stale, FULL dilution) cannot be checked with an invalid reader.

**Reading.**
- This is state-tracking's reader problem again: the 360M cannot answer multiple-choice state questions even from the true state. The episodic tier's test of supersession needs a reader that passes validity first (the 3B, as state-tracking item 5 already says, at its cost).
- **What E26 does say, about the key:** By the proxy, K5's top 5 holds the right value for at most 3 of 4 PEOPLE questions and 1 of 3 INVENTORY questions. On updates, similarity retrieval misses the latest value once the events become alike. The fix must use `when` (the event index the store already holds): e.g. retrieve by entity, then take the latest. That is a retrieval test that needs no reader, and it is next.
