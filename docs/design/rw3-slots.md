# RW-3: write-time state per entity, inside a given structure (pre-registered 2026-11-12, before any run)

Decided with the user on 2026-11-12, after RW-1's rows arm failed to discover routing from text (0.42 / 0.23 / 0.31 against a predicted 0.75; [rw1-routed-rows.md](rw1-routed-rows.md)) and JG-0 had failed the same way: **stop asking a small model to discover binding. Take the structure that has worked (entities named by a mention rule, one record per entity) as given, and learn inside it.** RW-3 goes straight to the measured failure: "what is true now", 42% exact in E28.

This is E29's draft made concrete. It replaces step 3 of [memory-review.md](memory-review.md) §6 and moves it ahead of RW-2.

## Measure: E27/E28's, unchanged

- Test: E28's 120 units (PEOPLE and INVENTORY, 60 episodes each, seed 0, Test split, 40/60/80 events), its 1,323 questions that one event answers.
- **Exact:** the event the memory returns for a question is the event that last changed the asked key (`last_event`). Reader-free. **Value hit:** the returned event set the key to its current value.
- The number to beat: K7-RECENCY-2, **42.0** pooled (PEOPLE 23.6, INVENTORY 56.8), `benchmarks/e28_token_key/test/rows.jsonl`.

## Structure that is given

- **Slots:** one per (entity, attribute) a question can ask about. PEOPLE: (person, place) and (person, manager). INVENTORY: (item, location). The entity list is the domain's.
- **Candidates:** an event's candidate slots are those of the entities its text names (whole-word match). This is the mention rule the live system already uses.
- **A slot holds the last event written to it.** A question reads its own (entity, attribute) slot: the entity by the same word match, the attribute from the question kind (the benchmark's question templates are fixed).
- **Not given:** which of the named entities an event actually changes, and in which attribute. That is E28's remaining failure ("Ravi is now Sanna's manager": two people named, one changed, one attribute).

## What is learned: the write policy

For each (event, named entity, attribute): overwrite the slot or not.
- **Input:** the frozen SmolLM2-360M hidden state after block 22 at the entity's tokens (mean) and at the event's last token, plus the mention's relative position; z-scored with Train statistics. One layer, fixed here, no selection.
- **Policy:** MLP (256 hidden) → one logit per attribute. Adam lr 1e-3, 30 epochs, one unit per step; no selection.
- **Train:** 200 Train-split units (seed 1), which use only the three training templates per event type. Test units also use the fourth, held-out template. Entity names are shared across splits (as E29 noted), so the test is the role structure and the unseen phrasing.

## Arms (`crates/modgrad-lm-memory-bench/src/bin/rw3_slots.rs`)

| arm | write rule | training signal |
|---|---|---|
| ORACLE | from the simulator's log | none; harness check, must be 100% |
| RULE-ALL | every candidate slot | none: a slot is the last event *naming* its entity |
| RULE-FIRST | only the first-named entity's slots | none |
| **SUP** | the policy | the simulator's change log |
| **RL** | the policy | **the questions alone, no log** |

**RL arm.** The reward of an asked slot is 1 if the event it finally holds is a value event for the question. With independent write decisions, P(slot ends on event i) = p_i · Π over later candidates (1 − p_j), so the expected reward is exact and needs no sampling; the loss is −log of it. Only the slots a Train question asks about give any signal (about 11 per unit). This is the training signal a real deployment has: whether later answers come out right, with no log of what each event changed.

Three seeds each for SUP and RL.

## Rules

- **Validity:** ORACLE exact = 100% on every question whose asked entity is found. If not, the harness is wrong and the run is void.
- **Primary:** SUP exact − K7-RECENCY-2 exact, per episode, mean over SUP's 3 seeds, paired by unit with E28's rows (`benchmarks/rw3/primary_rw3.py`).
  - **WRITE-TIME STATE WORKS:** ≥ +20 points (E28's bar) and > 2 × s.e.
  - **NO:** < +20.
- **Secondary:**
  - RL − RULE-ALL: does reward alone learn the policy? RL − SUP: what the log is worth.
  - By domain and by age; write decisions against the log (precision, recall, F1), overall and on held-out-template events.

## Predictions

| exact | PEOPLE | INVENTORY | pooled |
|---|---|---|---|
| K7-RECENCY-2 (E28, measured) | 23.6 | 56.8 | 42.0 |
| RULE-ALL | 35 | 97 | 69 |
| RULE-FIRST | 55 | 97 | 78 |
| SUP | 88 | 98 | 93 |
| RL | 80 | 97 | 89 |

- **INVENTORY is nearly solved by the structure alone:** an item is named only when it moves, so the last event naming it is its last change. Whole-word matching removes E28's "cup / cupboard" confusion.
- **PEOPLE is where the policy matters:** who changed, and which attribute. SUP's risk is the held-out template (decision F1 there about 0.85 against 0.98 overall).
- Primary about +51 → **WRITE-TIME STATE WORKS**.
- RL lands a little under SUP: its signal is sparser and it never sees a negative label directly.

## What it would and would not show

- A pass shows that the "what is true now" failure is fixed by state written per entity at write time, with a small learned policy, on the exact measure where every read rule failed. It also shows whether reward alone can train that policy.
- It does **not** show discovery of entities or slots: those are given. That was the decision.
- It is reader-free. Whether a language model can then *answer* from the slot is the reader question (E26, ORACLE-SLOT) and needs the 3B.

## Next

- **Pass →** the slot content becomes a latent row (what RW-2's per-row objective trains), episodes snapshot the rows an event touched, and the affect facet enters as the retention gain (memory-review.md §4.3). RL then has two more decisions to train: what to keep under a budget, and what to recall.
- **SUP fails on held-out templates →** the features, not the structure: try the LM's own judgement of the event (a yes/no prompt per candidate) as the policy input.

## RESULT (2026-11-12, Test seed 0, 120 units, 1,323 questions; `benchmarks/rw3/summary.txt`, `rows.jsonl`, `decisions.txt`): **WRITE-TIME STATE WORKS**

**Primary:** SUP − K7-RECENCY-2, exact per episode = **+44.9 points** (s.e. 1.6, 120 episodes). ORACLE is 100% with 0 misses, so the run is valid. The changed entity is among the candidates for 100% of logged changes.

| exact | PEOPLE (593) | INVENTORY (730) | pooled |
|---|---|---|---|
| K7-RECENCY-2 (E28's best read) | 23.6 | 56.8 | 42.0 |
| RULE-ALL | 40.8 | 100.0 | 73.5 |
| RULE-FIRST | 55.1 | 100.0 | 79.9 |
| **SUP** (seeds 88.2 / 86.2 / 85.3) | 70.1 | 100.0 | **86.6** |
| **RL** (seeds 86.6 / 85.6 / 85.9) | 68.8 | 100.0 | **86.0** |
| ORACLE | 100.0 | 100.0 | 100.0 |

**PEOPLE by age** (chunks since the asked key last changed):

| age | K7-RECENCY-2 | RULE-ALL | RULE-FIRST | SUP | RL |
|---|---|---|---|---|---|
| 0 | 33.2 | 79.1 | 80.6 | 73.1 | 71.6 |
| 1 | 30.6 | 44.9 | 63.3 | 68.4 | 67.7 |
| 2 | 22.9 | 21.9 | 45.8 | 72.2 | 70.5 |
| 3+ | 9.6 | 5.3 | 27.1 | **66.5** | **65.4** |

- **RL − SUP = −0.7 points** (s.e. 0.2). RL − RULE-ALL = +13.6 (s.e. 1.8). RL − K7-RECENCY-2 = +44.2.
- **Write decisions against the log:** SUP F1 0.905–0.926 on all events and **0.60–0.68 on held-out-template events** (recall 0.54–0.59). RL: 0.910–0.918 and 0.61–0.64.
- Both policies reach a training loss of 0.000: they fit the three training templates exactly.
- **Predictions:**

  | | predicted | measured | |
  |---|---|---|---|
  | RULE-ALL pooled | 69 | 73.5 | about right |
  | RULE-FIRST pooled | 78 | 79.9 | right |
  | INVENTORY, any slot arm | 97–98 | 100.0 | right |
  | SUP PEOPLE | 88 | 70.1 | wrong, by 18 |
  | SUP pooled | 93 | 86.6 | lower |
  | RL pooled | 89 | 86.0 | lower; the gap to SUP (−0.7) is smaller than predicted (−4) |
  | held-out-template F1 | 0.85 | 0.60–0.68 | wrong |
  | primary | +51 | +44.9 | right verdict |

**Reading.**
1. **The structure does most of it.** With one slot per (entity, attribute) and events routed by the entities they name, a rule with nothing learned scores 73.5–79.9 where the best read over an append-only store scored 42.0. INVENTORY goes to 100% by the rule alone.
2. **The learned policy fixes what the rule cannot: old facts.** On PEOPLE at age 3+, the rules are at 5–27% (there is almost always a later event naming the person) and the policy is at 65–67%. This is the role confusion E28 identified, and it is the largest single gain in the table.
3. **Reward alone trains the policy as well as the log does.** RL is within 0.7 points of SUP, with no label for what any event changed. The exact expected-reward objective works here as it did in chess D11.
4. **The remaining error is unseen phrasing, not structure.** Decision F1 falls from 0.92 to about 0.63 on the held-out template, and at age 0 the rules beat the policy (79–81 against 72–73) because the policy misses writes it should make. Three templates per event type are too few for the policy to learn the meaning; it learns the templates.
5. PEOPLE's ceiling in this design is the policy's recall on new phrasings. That is a feature problem, as the pre-registration's "if SUP fails on held-out templates" branch anticipated.

**What this does not show** (as registered): discovery of entities or slots, and whether a language model can answer from the slot.

**Next.**
- **RW-3b, the held-out-phrasing gap:** the policy input becomes the LM's own reading of the event, e.g. its yes/no judgement or continuation likelihood for "this changes where {name} is", which does not depend on having seen the template. Registered separately.
- Then the rest of memory-review.md §4: slot content as a latent row, episodes as snapshots, the affect gain, and RL on the next two decisions (what to keep under a budget, what to recall).
