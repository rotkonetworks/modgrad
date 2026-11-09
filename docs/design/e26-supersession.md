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

## RESULT

(empty: not run)
