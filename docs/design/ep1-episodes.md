# EP-1: episodes per slot, and recall of the past (pre-registered 2026-11-12, before any code or run)

Step 2 of the path in [memory-review.md](memory-review.md) as revised on 2026-11-12. RW-3 ([rw3-slots.md](rw3-slots.md)) showed that state written per (entity, attribute) answers "what is true now" (86.6 exact against 42.0). A slot there holds one event: the latest. **An episodic memory must also answer what was true before, and what else was true at the time of something.** EP-1 keeps every write to a slot, in order, and asks about the past.

## Memory

- **A slot's chain:** every event written to the slot, in order, each with its time (the event index). Nothing is overwritten; the head of the chain is RW-3's slot.
- An **episode** here is one entry of a chain: (entity, attribute, event, time). The same event can be an entry in several chains (a move changes the mover's place; a manager change changes one person's manager).
- No content vector yet and no feeling yet. Those are the next steps; this test fixes the indexing they will sit on.

## Questions about the past (built from the simulator's log; reader-free)

On RW-3's 120 Test units. Up to 10 of each type per unit, sampled with a fixed seed; a question is kept only if its gold event exists.

| type | example | gold event |
|---|---|---|
| **PREVIOUS** (all three attributes) | "Where was Mira before the café?" / "Who managed Mira before Kalin?" / "Where was the lamp before the shelf?" | the second-to-last change of the key |
| **AT-TIME, same entity** (PEOPLE) | "Where was Mira when Kalin became Mira's manager?" | Mira's last place change before that manager change |
| **AT-TIME, other entity** (PEOPLE and INVENTORY) | "Where was Ravi when Kalin became Mira's manager?" / "Where was the key when the lamp was moved to the shelf?" | the other entity's last change before the reference event |

- The reference event of an AT-TIME question is the *latest* event matching its description, so the description is unambiguous by construction.
- **Exact:** the event the memory returns is the gold event.

## How each memory answers

- **Chains:** PREVIOUS returns the second-to-last entry of the asked slot's chain. AT-TIME finds the reference in the chain of the slot the description names (the latest entry whose event names the other party or the destination), takes its time, and returns the last entry of the target slot's chain before that time.
- **Append-only store with a similarity read (the baseline):** every event stored once; the question text is the query; K7 top-1 (E28's token key, no recency, since recency points the wrong way for the past). Also reported: K7 recall@5.

## Arms

| arm | chains written by |
|---|---|
| ORACLE | the log (harness check, must be 100%) |
| RULE-FIRST | RW-3's rule: the first-named entity's slots |
| **SUP** | RW-3's supervised write policy, seeds 0/1/2 |
| RL | RW-3's reward-trained write policy, seeds 0/1/2 |
| K7-TOP1 | no chains: the similarity read over the append-only store |

If RW-3b's verdict is JUDGEMENT HELPS, its HYB-SUP policy is added as an arm and reported; the primary stays on SUP.

## Rules

- **Validity:** ORACLE exact = 100%.
- **Primary:** SUP − K7-TOP1, exact over all past questions, per unit, mean over SUP's 3 seeds, paired by unit.
  - **EPISODES RECALL THE PAST:** ≥ +20 points and > 2 × s.e.
  - **NO:** < +20.
- **Secondary:** by question type and domain; SUP − RULE-FIRST; RL − SUP; chain quality (the share of slots whose whole chain equals the log's).

## Predictions

| exact | PREVIOUS | AT-TIME same | AT-TIME other | all |
|---|---|---|---|---|
| K7-TOP1 | 15 | 10 | 8 | 12 |
| RULE-FIRST | 55 | 35 | 45 | 47 |
| SUP | 68 | 50 | 55 | 60 |
| RL | 66 | 48 | 53 | 58 |

- Primary about +48 → **EPISODES RECALL THE PAST**.
- Errors compound: a past answer needs two or three writes right (the answer and its neighbours in the chain, and the reference), where "now" needs one. So these sit well under RW-3's 86.6.
- INVENTORY should be near 100% for every chain arm, since its chains are exact by the rule; PEOPLE carries the error.
- Whole-chain equality for PEOPLE under SUP: about 35% of slots.

## What follows

- Chain entries get content (a latent row snapshot) and a strength. Strength is the feeling gain: surprise from row prediction and outcome, with the retroactive window ([memory-review.md](memory-review.md) §4.3).
- Under a budget, chains must drop entries. What to drop is the next decision RL trains, and EP-1's past questions are its reward.

## RESULT (2026-11-12, Test seed 0, 120 units, 2,376 past questions; `benchmarks/ep1/summary.txt`, `rows.jsonl`, `chains.txt`): **EPISODES RECALL THE PAST**

**Primary:** SUP − K7-TOP1, exact per unit = **+74.1 points** (s.e. 2.0, 120 units; pooled 76.5 against 4.2). ORACLE is 100% on every cell, so the run is valid.

| exact | PREVIOUS (972) | AT-TIME same (212) | AT-TIME other (1,192) | all (2,376) |
|---|---|---|---|---|
| K7-TOP1 (similarity read) | 4.6 | 0.0 | 4.6 | 4.2 |
| K7, gold in top 5 | 48.7 | 14.6 | 16.8 | 29.6 |
| RULE-FIRST chains | 74.1 | 47.6 | 79.0 | 74.2 |
| **SUP chains** (seeds 78.3 / 76.0 / 75.1) | 76.5 | 59.0 | 79.6 | **76.5** |
| RL chains (seeds 75.4 / 74.9 / 74.9) | 75.2 | 57.1 | 78.2 | 75.1 |
| ORACLE chains | 100.0 | 100.0 | 100.0 | 100.0 |

| by domain, all types | K7-TOP1 | RULE-FIRST | SUP | RL |
|---|---|---|---|---|
| PEOPLE (1,313) | 1.4 | 53.3 | 57.4 | 54.9 |
| INVENTORY (1,063) | 7.7 | 100.0 | 100.0 | 100.0 |

- **Secondary:** SUP − RULE-FIRST = +1.4 (s.e. 1.8; not distinguishable). RL − SUP = −1.3 (s.e. 0.2).
- **Whole-chain equality with the log:** PEOPLE 12.8% for RULE-FIRST, 23–31% for SUP, 25–28% for RL; INVENTORY 100% for every chain arm.
- **Predictions:**

  | | predicted | measured | |
  |---|---|---|---|
  | K7-TOP1, all | 12 | 4.2 | lower |
  | RULE-FIRST, all | 47 | 74.2 | wrong, far better |
  | SUP, all | 60 | 76.5 | better |
  | RL, all | 58 | 75.1 | better |
  | INVENTORY, chain arms | near 100 | 100.0 | right |
  | PEOPLE whole-chain equality, SUP | about 35% | 23–31% | a little lower |
  | primary | +48 | +74.1 | right verdict, larger |

**Reading.**
1. **A similarity read cannot answer questions about the past at all** (4.2%; 0 of 212 on "where was P when Q became P's manager"). The gold event is in its top 5 only 30% of the time. Questions about the past name the *current* or a *reference* fact, so the most similar event is almost never the one asked for.
2. **Chains answer three in four.** Keeping each slot's writes in order, with their times, makes "before" and "at the time of" simple lookups.
3. **Here the structure does nearly all of it.** The learned write policy adds 1.4 points over the first-named-entity rule on these questions, against 6.7 points on "now" in RW-3. It helps most where a reference must be found in the manager chain (AT-TIME same: 59.0 against 47.6).
4. **PEOPLE is the limit again** (57.4), for the reason RW-3 found: write decisions on unseen phrasing. Only about a quarter of PEOPLE chains equal the log's end to end, yet over half of the past questions are still answered, because a question needs only its own neighbourhood of the chain to be right.
5. Errors compound less than I assumed: I predicted 60 from "two or three writes must be right" and measured 76.5.

**Next:** chain entries get a strength (FEEL-1) and content; the write policy's phrasing gap is RW-3b's subject.

## EP-1c: the chains with the write policy trained on varied wordings (pre-registered 2026-11-12, before the code change or any run)

RW-3c lifted the write policy on PEOPLE from 70.1 to 83.8 by training on 12 wordings per event type. EP-1's chains are written by the same decisions, and its PEOPLE past-state score (57.4) was limited by them. EP-1c reruns EP-1 with one change: `--variety 1` on the Train split (`state_track::build_split_v`). Test units, questions, arms, settings and seeds are EP-1's.

- **Validity:** ORACLE as in EP-1; RULE-FIRST and K7-TOP1 per-question rows identical to EP-1's.
- **Primary:** SUP chains, exact on PEOPLE past questions, level 1 − level 0 (EP-1's rows), paired per PEOPLE unit, mean of three seeds. **VARIETY CARRIES THE CHAINS** if ≥ +8 points and > 2 s.e.; **NO** if < +3; else INCONCLUSIVE.
- **Secondary:** RL; pooled; by question type (PREVIOUS / AT-SAME / AT-OTHER).
- **Predictions:** SUP PEOPLE 57.4 → 72 (a past-state answer needs two consecutive chain entries right, so it gains less than the square root suggests it should lose: about +15); pooled 76.5 → 85; RL within 2 points of SUP. About 70% for the primary.
- Scored by `benchmarks/ep1c/primary_ep1c.py` (EP-1's table script on the new rows, plus the paired difference against EP-1's rows).

### EP-1c RESULT (2026-11-13): VARIETY CARRIES THE CHAINS (PEOPLE past questions 57.4 → 73.9, +16.8 ± 1.4)

Validity: ORACLE, RULE-FIRST and K7-TOP1 identical to EP-1 on all 2,376 questions. `benchmarks/ep1c/{summary.txt, rows.jsonl}`.

| exact, past questions | level 0 (EP-1) | **level 1** | predicted |
|---|---|---|---|
| SUP chains, PEOPLE | 57.4 | **73.9** | 72 |
| RL chains, PEOPLE | 54.9 | **74.3** | within 2 of SUP |
| SUP, pooled | 76.5 | 85.6 | 85 |
| RL, pooled | 75.1 | 85.8 | |
| RULE-FIRST, PEOPLE | 53.3 | 53.3 | |
| K7-TOP1 (similarity read), pooled | 4.2 | 4.2 | |

- **Primary:** +16.8 points (s.e. 1.4, 60 units) → **VARIETY CARRIES THE CHAINS**. RL: +19.6; it is now level with SUP (74.3 against 73.9).
- By question type on PEOPLE: PREVIOUS 55.1 → 79.2, AT-SAME 59.0 → 69.8, AT-OTHER 58.8 → 70.8. The question that needs the entry just before the current one gains most.
- The learned chains are now 20 points above the first-named-entity rule on PEOPLE (they were 4 above), so the write decisions were the limit, as assumed.
- INVENTORY stays at 100.

State of the stream (state_track, Test seed 0, both domains pooled): "what is true now" 92.7 (RW-3c), "what was true then" 85.6 (this), both from a policy that can be trained on answers alone. The best similarity read scores 42.0 and 4.2.
