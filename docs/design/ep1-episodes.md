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
