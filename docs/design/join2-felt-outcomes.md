# JOIN-2: felt outcomes on the joined stream (pre-registered 2026-11-13, before any code or run)

JOIN-1 ([join1-one-stream.md](join1-one-stream.md)) joined the learned write policy, the chains and reward-trained dropping on the state-tracking stream, with no feeling in it. JOIN-2 adds felt outcomes to that stream: **some events carry how they went, the memory tags those entries from the frozen LM's hidden state, and the drop policy can use the tag.** One memory then answers what is true now, what was true then, and when something last went well or badly for an entity.

Surprise is left out on purpose: in this stream every event is a change, there is no routine to deviate from. Surprise stays a ROUTINE-world signal (FEEL-1/4) until a stream has both.

## Stream

- JOIN-1's units unchanged (same worlds, same logs). After generation, each event line gets an outcome clause appended with probability 0.25, positive or negative with equal chance, drawn with a separate RNG `SimpleRng::new(unit.seed ^ 0x0F17)` in event order, so the worlds and logs are byte-identical to JOIN-1's.
- Clause wordings are ROUTINE's (`routine::clause_text`): **Train** uses the nine training wordings per valence (base indices 0 to 2 and the seven level-1 extras); **Test** uses only the held-out wording (index 3). So every Test clause is unseen.
- The write policy (SUP, seeds 0/1/2) is retrained on the Train units with clauses, by JOIN-1's procedure.

## Tag

- A three-way linear softmax probe (none / positive / negative) on the write policy's z-scored candidate features, trained on Train candidates (label = the event's outcome), Adam, lr 1e-3, 30 epochs, seed = the write seed. An entry's tag is the probe's argmax for its candidate. ORACLE-WRITE entries take the true outcome.
- Reported: probe accuracy and false-tag rate on Test (all Test clauses are the held-out wording).

## Questions

- NOW and PAST: JOIN-1's.
- **FELT:** for an entity and a valence with at least one such event among the entity's log changes: "When did things last go badly (well) for X?" Gold = the latest log change event of X (any attribute) carrying that valence. At most 10 per unit (shuffled with `SimpleRng::new(unit.seed ^ 0xFE17)`, entities in name order, negative before positive, before the shuffle). Memory's answer: the latest entry in X's chains tagged with that valence. Exact = it is the gold event.
- **Combined** = mean of the NOW, PAST and FELT exact rates of a unit (a rate with no questions is left out of the mean).

## Drop policies, budgets m ∈ {1.5, 2, 3} as in JOIN-1

| arm | drops |
|---|---|
| FIFO | the oldest entry |
| SYM | JOIN-1's hand rule (oldest non-head) |
| SYM-FELT | the oldest entry that is neither a head nor the latest entry of its entity with its tag (tag ≠ none); if none, SYM's choice |
| RL-7 | JOIN-1's seven features, retrained on JOIN-2's reward |
| **RL-10** | the seven plus: (8) tagged positive or negative; (9) it is the latest negative-tagged entry of its entity; (10) it is the latest positive-tagged entry of its entity |
| ORACLE-DROP | JOIN-1's, with FELT golds added to the needed set |

CEM as JOIN-1 (population 64, elite 12, 40 generations, CEM seeds 0/1/2 per write seed), reward = mean combined over Train units and the three budgets.

## Rules

- **Validity:** ORACLE-WRITE at m = ∞ is 100% on NOW, PAST and FELT. SUP at m = ∞: NOW and PAST within 3 points of JOIN-1's (92.1 / 87.0 per unit), so the clauses did not break the write policy.
- **Primary:** RL-10 − RL-7, combined, SUP chains, m = 2, per Test unit, mean over the 9 policies, paired by unit.
  - **THE FEELING TAG EARNS ITS PLACE IN RETENTION:** ≥ +3 points and > 2 × s.e.
  - **NO:** < +1.
- **Second:** RL-10 − SYM-FELT. MATCHES ≥ −1; BEATS ≥ +2 and > 2 s.e.
- **Third (cost):** RL-10's NOW and PAST at m = 2 against JOIN-1's RL-DROP (92.1 / 82.3). Reported, no verdict: keeping felt entries takes room from the past.
- Reported: every arm, every m, by question type and domain; probe accuracy; weights.

## Predictions (SUP chains, m = 2, Test)

| | NOW | PAST | FELT | combined |
|---|---|---|---|---|
| FIFO | 54 | 42 | 55 | 50 |
| SYM | 91 | 57 | 45 | 64 |
| SYM-FELT | 91 | 52 | 85 | 76 |
| RL-7 | 91 | 78 | 50 | 73 |
| RL-10 | 91 | 74 | 85 | 83 |
| ∞ | 91 | 86 | 90 | 89 |

- Primary about +10 → **EARNS ITS PLACE**. Second about +7 → BEATS (the hand rule has no context feature).
- Probe accuracy on the held-out clause about 97%; if it falls below 90% the FELT column falls with it, and that is the likeliest way the primary fails.
- Cost: PAST about 4 points under JOIN-1's at m = 2, more at m = 1.5 where INVENTORY has 18 entries for 12 heads and up to 24 felt targets.
- Weights on 9 and 10 large and positive; 8 near zero.

## Amendments before the run (2026-11-13)

- **Train uses ten clause wordings per valence, not nine** (base 0 to 2 and extras 4 to 10); my count was off by one.
- The tag probe has a bias per class. SYM-FELT's fallback when every non-head is a latest-tagged entry is SYM's choice (as written above), so it can then drop a latest-tagged entry.
- RANDOM is not run.

## Code

- `crates/modgrad-lm-memory-bench/src/bin/join2.rs`, `benchmarks/join2/primary_join2.py`.

## RESULT (2026-11-13, Test seed 0, 120 units; `benchmarks/join2/summary.txt`, `run/rows.jsonl`, `run/weights.json`): **THE FEELING TAG EARNS ITS PLACE IN RETENTION**, and RL-10 **BEATS** the tag-aware hand rule

**Validity:** ORACLE-WRITE at m = ∞ is 100 / 100 / 100. SUP at m = ∞: NOW 90.4, PAST 85.1 (JOIN-1: 92.1 / 87.0, both within 3), FELT 86.2.

**Tag probe on Test** (every clause is the unseen wording): accuracy 99.2 to 99.4%, false tags 0.4 to 0.6%, misses 1.2 to 1.5%.

**Primary:** RL-10 − RL-7, combined, SUP chains, m = 2: **+8.3 points** (s.e. 0.49, 120 units). **Second:** RL-10 − SYM-FELT: **+5.6** (s.e. 0.32).

Combined / NOW / PAST / FELT, SUP-written chains, mean per unit:

| m | FIFO | SYM | SYM-FELT | RL-7 | **RL-10** | ORACLE-DROP | ∞ |
|---|---|---|---|---|---|---|---|
| 1.5 | 38.9 | 61.4 | 74.4 / 90.4 / 49.3 / 83.5 | 69.3 / 90.4 / 71.1 / 46.3 | **77.5 / 90.4 / 58.3 / 83.7** | 72.7 | 87.3 / 90.4 / 85.1 / 86.2 |
| 2 | 48.4 | 67.5 | 78.3 / 90.4 / 58.3 / 86.2 | 75.6 / 90.4 / 78.9 / 57.6 | **83.9 / 90.4 / 75.2 / 86.2** | 84.4 | |
| 3 | 63.9 | 76.5 | 82.0 / 90.4 / 69.4 / 86.2 | 82.0 / 90.4 / 83.2 / 72.4 | **86.8 / 90.4 / 83.6 / 86.2** | 87.3 | |

- **One memory, three kinds of question, at twice the slot count: 83.9 against 87.3 unlimited** (96% kept). NOW and FELT are at their unlimited values at m = 2 and 3; all of the budget's cost falls on PAST.
- **The cost of keeping felt entries (third):** PAST 75.2 at m = 2, against RL-7's 78.9 here and JOIN-1's 82.3. At m = 1.5 it is large: PAST 58.3 against RL-7's 71.1. The policy gives up the past to keep the felt, which the equal-weight reward asks for.
- **Weights (12 policies):** head 1.5 to 4.2, latest-negative 1.1 to 1.9, latest-positive 1.2 to 2.0, context 0.7 to 1.4, below-head 0.6 to 1.1, tagged-at-all 0.0, recency slightly negative, write confidence unstable in sign. A tag alone is worth nothing; being the latest felt event of its kind for the entity is worth about as much as the context of another slot's change.
- **With perfect writes:** RL-10 96.4 at m = 2 and 99.6 at m = 3, FELT 100.
- **PEOPLE is the weak domain** (SUP, m = ∞ combined 75.9; RL-10 at m = 2 74.0): the write policy, as in JOIN-1. The clauses cost it about 3 points of NOW on PEOPLE (84.1 → 80.9).

**Predictions, recorded honestly:** primary predicted +10, got +8.3; second predicted +7, got +5.6. RL-10 combined predicted 83, got 83.9; FELT 85 against 86.2; PAST 74 against 75.2; probe 97% against 99.3%. RL-7 predicted 73, got 75.6; SYM-FELT 76 against 78.3. The cost prediction (PAST about 4 under JOIN-1's) was too small: it is 7.

**Caveats**
- The tag comes from a probe trained on Train outcome labels. The label-free outcome signal is still not working (FEEL-1/2).
- Features 9 and 10 are the FELT question's answer rule written as features; the learned part is their weight against the other needs. SYM-FELT loses because it has no context feature, as in JOIN-1.
- ORACLE-DROP is not an upper bound at m = 1.5 (72.7, below RL-10), as noted in JOIN-1.
- Reader-free questions, hand-designed features, entity list given.
