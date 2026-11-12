# JOIN-1: write policy, chains and reward-trained retention on one stream (pre-registered 2026-11-13, before any code or run)

Until now three mechanisms were tested on separate streams: the learned write policy and its slots (RW-3c), the per-slot chains (EP-1c), and reward-trained dropping under a budget (FEEL-3/4, on the ROUTINE world). JOIN-1 runs them together on the state-tracking stream: **the learned write policy writes the chains, the memory has a fixed size, and a reward-trained policy decides what to drop when it overflows.** One memory then has to answer both "what is true now" and "what was true then".

Not in JOIN-1: surprise and felt outcome as inputs to retention. The state-tracking stream has no outcomes. Adding them to this stream is JOIN-2.

## Stream and write policy

- EP-1c's setting unchanged: PEOPLE and INVENTORY, Train 100 units per domain at variety level 1 (seed 1), Test 60 units per domain (seed 0), 40/60/80 events.
- Write policy: SUP, seeds 0/1/2, trained exactly as in `ep1_episodes --variety 1`. Also ORACLE-WRITE (chains from the log) to separate write errors from retention errors.

## Memory under a budget

- A unit's memory is all its chains together. **Budget B = round(m × number of slots)**, slots = entities × attributes (PEOPLE 16, INVENTORY 12), m ∈ {1.5, 2, 3}. So B is 24/32/48 entries for PEOPLE and 18/24/36 for INVENTORY, against roughly 40 to 80 writes per unit.
- Events arrive in order. After an event's writes are appended, while the memory holds more than B entries, one entry is dropped. The decision uses only what is in memory at that moment (no log, no future, no questions).
- Also run: m = ∞ (no dropping), which must reproduce EP-1c.

## Questions (reader-free, both from the simulator's log)

- **NOW:** one per slot with at least one change in the log. Gold = the slot's last change event. Exact = the head of the memory's chain for that slot is the gold event.
- **PAST:** EP-1's questions unchanged (`build_questions`: PREVIOUS, AT-SAME, AT-OTHER, at most 10 of each per unit), answered from the surviving chains by EP-1's `answer`.
- **Combined score of a unit** = mean of its NOW exact rate and its PAST exact rate.

## Drop policies

| arm | drops |
|---|---|
| FIFO | the oldest entry in memory (recency only) |
| RANDOM | a uniformly random entry (seeded per unit) |
| SYM (hand rule) | the oldest entry that is not the head of its chain; if every entry is a head, the oldest head |
| **RL-DROP** | the entry with the lowest learned keep-score; ties to the older entry |
| ORACLE-DROP (hindsight, upper reference) | the oldest entry not needed by any of the unit's questions (not a NOW gold, PAST gold, or PAST reference event); if all are needed, the oldest |

**RL-DROP keep-score** = w · f, seven features, all computed from the memory at decision time:

1. is the head of its chain
2. is the entry just below the head
3. 1 / (1 + depth below the head)
4. recency: 1 − (current event index − entry's event index) / (current event index + 1)
5. its chain's length / the longest chain's length
6. context: the share of other non-empty chains whose head's time t satisfies "this entry is the latest entry of its own chain with time < t" (the entry is what was true of its slot when another slot last changed)
7. the write policy's confidence for the write, sigmoid(z) (1 for ORACLE-WRITE)

- Trained by CEM on the Train units only: population 64, elite 12, 40 generations, initial mean 0 and s.d. 1, weights only (no bias, since only the order matters). Reward = mean combined score over Train units and the three budgets; one weight vector for all budgets. CEM seeds 0/1/2, one policy per (write seed, CEM seed), trained on that write seed's Train chains.
- Disclosed: Train chains come from a write policy that was fitted on those same Train units, so they are cleaner than Test chains.

## Rules

- **Validity:** ORACLE-WRITE at m = ∞ scores 100% on NOW and PAST; SUP at m = ∞ reproduces EP-1c's PAST exact per seed (pooled 85.6 over seeds) within 0.2 points.
- **Primary:** RL-DROP − FIFO, combined score, SUP-written chains, m = 2, per Test unit, mean over the 9 (write seed, CEM seed) policies, paired by unit.
  - **REWARD-TRAINED RETENTION HOLDS ON THE JOINED STREAM:** ≥ +5 points and > 2 × s.e.
  - **NO:** < +2 points.
- **Second:** RL-DROP − SYM, same measure. **MATCHES THE HAND RULE:** ≥ −1 point. **BEATS IT:** ≥ +2 and > 2 × s.e.
- **Reported:** every arm at every m, NOW and PAST separately, by domain, under SUP and ORACLE-WRITE; the share of the m = ∞ score each arm keeps; the learned weights.

## Predictions (combined, SUP-written, Test)

| m | FIFO | RANDOM | SYM | RL-DROP | ORACLE-DROP | ∞ |
|---|---|---|---|---|---|---|
| 1.5 | 50 | 45 | 68 | 70 | 82 | 89 |
| 2 | 60 | 55 | 76 | 78 | 87 | 89 |
| 3 | 75 | 68 | 85 | 85 | 89 | 89 |

- Primary about +18 → **HOLDS**. Second about +2 → MATCHES, not clearly BEATS.
- FIFO loses NOW answers: a slot that changed once early loses its only entry. SYM and RL-DROP should keep NOW near the m = ∞ value at every m.
- Expected weights: large positive on feature 1, positive on 2 and 6, small on 4.
- The context feature (6) is where RL-DROP can pass SYM: AT-TIME questions need the entry that was current when another slot changed, which is not always the newest non-head.

## What follows

- JOIN-2: outcomes in this stream, so surprise and felt outcome enter the keep-score.
- The given entity list replaced by the pair-state write (after VAR-1b).

## Code

- `crates/modgrad-lm-memory-bench/src/bin/join1.rs`, `benchmarks/join1/primary_join1.py`.

## RESULT (2026-11-13, Test seed 0, 120 units; `benchmarks/join1/summary.txt`, `run/rows.jsonl`, `run/weights.json`): **REWARD-TRAINED RETENTION HOLDS ON THE JOINED STREAM**, and **BEATS** the hand rule

**Validity:** ORACLE-WRITE at m = ∞ is 100 / 100. SUP at m = ∞ PAST pooled 86.5 / 85.9 / 84.4, mean 85.6 (EP-1c: 85.6).

**Primary:** RL-DROP − FIFO, combined, SUP chains, m = 2: **+39.1 points** (s.e. 2.2, 120 units). **Second:** RL-DROP − SYM: **+12.0** (s.e. 0.65).

Combined / NOW / PAST, SUP-written chains, mean per unit:

| m | FIFO | RANDOM | SYM | **RL-DROP** | ORACLE-DROP | ∞ |
|---|---|---|---|---|---|---|
| 1.5 | 39.3 / 46.1 / 32.5 | 34.8 / 45.6 / 24.0 | 70.9 / 92.1 / 49.8 | **82.9 / 92.1 / 73.8** | 83.5 / 88.0 / 79.1 | 89.5 / 92.1 / 87.0 |
| 2 | 48.1 / 54.2 / 42.0 | 44.2 / 54.0 / 34.3 | 75.2 / 92.1 / 58.3 | **87.2 / 92.1 / 82.3** | 89.6 / 92.3 / 86.9 | |
| 3 | 63.8 / 68.9 / 58.6 | 64.9 / 72.7 / 57.2 | 80.9 / 92.1 / 69.8 | **89.2 / 92.1 / 86.4** | 89.6 / 92.1 / 87.0 | |

- **Share of the unlimited score kept by RL-DROP:** 92.6% at m = 1.5, 97.4% at m = 2, 99.6% at m = 3. A memory of twice the slot count (about half of what was written) loses 2.3 points.
- **NOW is never lost** by RL-DROP or SYM (92.1 at every m, the m = ∞ value): both learned or were told to keep heads. FIFO loses about 40 points of NOW at m = 2.
- **The gain over SYM is all PAST** (58.3 → 82.3 at m = 2). The learned weights, all 12 policies: head 1.1 to 2.1, below-head 0.9 to 1.5, context 0.9 to 1.9, depth 0.2 to 0.8, chain length 0.1 to 0.2, recency about 0, write confidence unstable in sign (−1.9 to +1.5, so not used). The policy keeps what was true of a slot when another slot last changed, which the hand rule does not know about.
- **With perfect writes** (ORACLE-WRITE) RL-DROP reaches 92.3 / 97.4 / 99.7 combined. The remaining loss on SUP chains is the write policy's (PEOPLE m = ∞ is 79.1), not retention's.
- **By domain (SUP, m = 2):** PEOPLE 77.2 against 79.6 unlimited; INVENTORY 97.2 against 100.

**Predictions, recorded honestly:** primary predicted +18, got +39; second predicted +2, got +12. I put FIFO at 60 (got 48.1) and RL-DROP at 78 (got 87.2); SYM was right (76 against 75.2). The weights prediction held (head and context large, recency small).

**Caveats**
- SYM is the hand rule I wrote before the run, and it ignores AT-TIME context. A hand rule given feature 6 would likely close most of the +12; the claim is that reward found that rule on its own, not that no hand rule can.
- ORACLE-DROP is not a true upper bound at tight budgets: when every entry is needed it drops the oldest, heads included, so RL-DROP passes it on NOW at m = 1.5.
- Train reward (0.963) is above Test because Train chains come from a write policy fitted on those units.
- The seven features were designed for these question types, and the questions are reader-free (structured fields, not text).
- No surprise or felt outcome here: JOIN-2.
