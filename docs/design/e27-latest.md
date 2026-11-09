# E27: retrieving the latest value (pre-registration, reader-free)

Written 2026-11-09, **before any code or run**. Follows [e26-supersession.md](e26-supersession.md). E26 could not test recall, because the 360M fails reader validity. Its retrieval proxy (the gold value appearing among K5's top 5) was 74.9% on PEOPLE and 34.2% on INVENTORY. That is an overestimate: names recur in other entities' events.

**Question.** When a fact changes again and again, does the episodic tier's read find the *latest* change? Which task-neutral selection rule does it best? No reader is involved, so the 360M's limit does not matter here.

## 1. Ground truth (a simulator bookkeeping change; episodes stay byte-identical)

- `state_track`'s change log also records the **flat event index** (0-based over chunks 1.., the store's `when`) of every change.
- `Question` gains `last_event: Option<usize>`: the index of the latest event that changed the asked key. It is set only for questions that a single event answers:
  - PEOPLE `where` and `manager`;
  - INVENTORY `where` and `in`.
- **Excluded:**
  - `count` and FILES: the answer is not in any one event;
  - `previous`: its answer is the value before the latest one;
  - untouched entities: the answer is in the opening, which is always in context and never stored.
- **Check:** episodes from the changed simulator equal the old ones, every line and question; a unit test.

## 2. Store and rules (no reader)

**Store:** E26's: every event line stored once, in order, with `when` = its flat index. The query is the question text.

| rule | selection |
|---|---|
| **SIM-TOP1** | K5's most similar event (E26's EP-TOP1) |
| **SIM-k→LATEST**, k ∈ {5, 10, 20} | of K5's k most similar, the latest `when` (E26's EP-RECENT at k = 5) |
| **BM25-k→LATEST**, k ∈ {5, 10, 20} | of K3's (BM25's) k best, the latest |
| **RECENCY-λ**, λ ∈ {0.25, 0.5, 1, 2, 4} | argmax of z(K5 score) + λ · when / (N − 1), with z over the episode's events |

None of these uses entity names, templates or relations. K5 and BM25 are E25's implementations, unchanged.

## 3. Metrics and verdict

- **Exact retrieval@1:** the selected event is `last_event`.
- **Value hit (reported):** the selected event's recorded value equals the current value. An older event that set the same value counts as a hit.
- **Recall@k of `last_event` under K5 and BM25** (k = 1, 5, 10, 20): the ceiling of each k→LATEST rule.
- All of these per domain and by age bin.

**Selection (Train split, seed 1, 20 episodes per domain per length {40, 60, 80}):** the rule with the highest pooled exact retrieval@1, ties to the simpler rule in table order. No Test number is read before the choice.

**Primary (Test split, seed 0, E26's 120 units):** the selected rule − SIM-TOP1, pooled exact retrieval@1. Paired by episode, s.e. over episodes.
- **YES:** ≥ +20 and > 2 × s.e.
- **NO:** < +20.
- **INCONCLUSIVE:** otherwise.

A YES means: put a `when`-aware read into the SDK (`EpisodeStore`, beside `nearest_dense`: cue, k, recency weight).

**Predictions (now):**
- **SIM-TOP1 exact:** PEOPLE about 30, INVENTORY about 15. Events about one entity look alike, and similarity does not prefer the newest.
- **Recall@20 under K5:** PEOPLE about 85, INVENTORY about 50.
- **The k→LATEST rules fail in a specific way:** a later event that only *mentions* the entity (PEOPLE: "Q joins P at T" names P but moves Q) is chosen over the real change. The best k is small.
- **The selected rule is BM25-5→LATEST or RECENCY-1:** PEOPLE about 60, INVENTORY about 35, so pooled about +25 over SIM-TOP1 → **YES**.
- **Value hit exceeds exact by about 10 points:** old events often set the same value.

## 4. Build and compute

- `state_track`: log index and `last_event` (bookkeeping only), with the equality test.
- `bin/e27_latest`: E26's store and K5/BM25 via `keys25`, no scoring of answers.
- **Compute:** about 240 episodes × ~60 events, encoded once by the 360M (two layers), plus the questions. CPU, minutes, run locally when no game is running.

## Selection (2026-11-09, Train split, seed 1, 40 units, 443 questions; `benchmarks/e27_latest/train/summary.txt`), recorded before any Test number

**Selected: RECENCY-1.** Pooled exact 31.8, against SIM-TOP1 28.9 (+2.9 on Train).

| pooled, Train | exact / value hit |
|---|---|
| SIM-TOP1 | 28.9 / 35.7 |
| SIM-5/10/20-LATEST | 23.0 / 20.1 / 16.0 |
| BM25-5/10/20-LATEST | 23.7 / 21.2 / 17.2 |
| RECENCY-0.25/0.5/**1**/2/4 | 30.2 / 30.0 / **31.8** / 30.5 / 23.5 |

Recall@{1, 5, 10, 20} of `last_event`:

| | K5 | BM25 |
|---|---|---|
| PEOPLE | 20.3 / 50.3 / 65.0 / 79.7 | 13.2 / 38.1 / 62.4 / 77.2 |
| INVENTORY | 35.8 / 65.9 / 83.7 / 94.3 | 26.0 / 71.1 / 85.0 / 95.5 |

- **The k→LATEST rules are worse than taking the top-1, and fail most where the fact is oldest.**
  - At age 0 they help: PEOPLE SIM-20-LATEST 46.3 vs top-1 20.9; INVENTORY SIM-10-LATEST 74.2 vs 19.4.
  - At age 3+ they fall to about 0, because the top k always holds some *later* event that resembles the question without changing the asked key: another person at the same place, or another item in the same container.
  - "Newest among the similar" therefore picks the newest event about a *neighbour*.
- **The recency prior helps only a little,** for the same reason.
- My prediction (selected rule about +25 over SIM-TOP1) already looks wrong on Train. The Test verdict will say.

**Diagnostic (Train only; `benchmarks/e27_latest/train_texts/`, a re-run with event texts in the rows; summary bit-identical to the first):** what SIM-10-LATEST picks when it misses at age ≥ 2.

| | picked event names a different entity | names the subject, wrong attribute or a mention |
|---|---|---|
| INVENTORY (142 misses) | 135 | 7 |
| PEOPLE (105 misses) | 65 | 40 |

Every miss picked an event *later* than the true one. Examples:
- "Where is Ana now?": the truth is "From the office, Ana headed over to home.", and the pick is "Kalin is at home now, having left the café."
- "Where is Ravi now?": the pick is "Ravi is now Sanna's manager." (Ravi as the manager, not as the one who moved).

So the neighbour hypothesis holds. The key carries the *topic* of an event (a move, a place, a manager change) more than *whose* state it changes.

## RESULT (2026-11-09, Test split, seed 0, E26's 120 units, 1,323 questions; `benchmarks/e27_latest/test/summary.txt`): **NO**

**Primary:** RECENCY-1 − SIM-TOP1 = **+3.5** (per-episode sd 9.1, s.e. 0.8, 120 episodes; pooled 28.4 vs 25.3). The bar is +20, so **NO**.

Exact / value hit:

| Test | SIM-TOP1 | SIM-5-LATEST | BM25-5-LATEST | RECENCY-1 (selected) | K5 recall@1/5/10/20 | BM25 recall@1/5/10/20 |
|---|---|---|---|---|---|---|
| PEOPLE (n = 593) | 18.4 / 19.6 | 20.6 / 22.1 | 14.8 / 16.0 | 21.4 / 21.9 | 18.4 / 54.3 / 73.5 / 84.5 | 9.3 / 39.6 / 56.7 / 75.5 |
| INVENTORY (n = 730) | 31.0 / 40.4 | 20.4 / 22.1 | 28.5 / 30.0 | 34.1 / 40.0 | 31.0 / 60.4 / 73.6 / 89.0 | 34.5 / 74.7 / 88.6 / 95.6 |
| pooled | 25.3 / 31.1 | 20.5 / 22.1 | 22.4 / 23.7 | 28.4 / 31.9 | 25.3 / 57.7 / 73.5 / 87.0 | 23.2 / 59.0 / 74.3 / 86.6 |

**Predictions:**

| | predicted | measured | |
|---|---|---|---|
| SIM-TOP1, PEOPLE / INVENTORY | 30 / 15 | 18.4 / 31.0 | both wrong, in opposite directions |
| K5 recall@20, PEOPLE / INVENTORY | 85 / 50 | 84.5 / 89.0 | PEOPLE right, INVENTORY far too low |
| k→LATEST fails on later mentions | yes | yes | right, and worse than predicted: they lose to top-1 |
| selected rule +25, YES | YES | +3.5, NO | wrong |
| value hit about +10 over exact | +10 | about +6 pooled, +9 on INVENTORY top-1 | roughly right |

**Reading.**
1. **The episode with the latest value is usually *in* the top 20 (87%) but almost never on top (25%).** No rule that orders the retrieved set by similarity and time picks it out. Train's diagnostic says why: the later events in the set are about *other* entities, or about the subject in another role.
2. **The key represents an event's topic, not whose state it changes.** One sentence vector (K5: a mean plus the last token) cannot express "this changes Ana's place"; it says "a move to home". This is the limit of whole-sentence keys, not of recency.
3. **For the memory architecture:**
   - the episodic tier (store everything, recall by similarity) answers *what happened like this*. It does not answer *what is true now*;
   - "now" needs a representation addressed by *whose state* changes: an entity-attribute index, or a state that is rewritten on each event (what NOTES and the ORACLE-STATE do in text);
   - that is the consolidation job in memory-architecture.md (episodic → structured), and for the user's identity / time / place target, it is the part that matters.
4. **Next step, still reader-free (E28):** a token-level key (late interaction). Each event keeps its per-token states, and a question matches by the sum over its tokens of the best-matching event token, with recency as in RECENCY-λ. It is task-neutral. It should remove most "different entity" misses (135 of 142 on INVENTORY, 65 of 105 on PEOPLE in Train), because an event without the asked name token scores low. It cannot see roles: "Ravi is now Sanna's manager" still matches "Where is Ravi now?". So its expected ceiling on PEOPLE is lower. If that also fails, retrieval alone does not solve supersession: the write must keep a per-entity state, i.e. the CTM's consolidation, trained against ORACLE-STATE.
