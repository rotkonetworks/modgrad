# RW-1: can a routed-row writer bind in language? (pre-registered 2026-11-12, before any training run beyond 20-step timing smokes)

Step 1 of [memory-review.md](memory-review.md) §6. JG-0 ([jepa-cmm.md](jepa-cmm.md)) was void because its writer, trained directly on the questions, scored *below* bag-of-words (20.8 against 33.3). No objective can be compared on a writer that cannot learn the task. RW-1 asks only that: with rows that are routed and never pooled, can a small writer learn it?

## Task: JG-0's, unchanged

- **World:** two people, each with a name, the day and place they were met, how the meeting felt, and three facts. Both people have the same three relations with different values, so every asked attribute has two candidates in the text and a bag of words is at 50% within a kind.
- **Text:** `jg0::render`. Each person is named once, in a stamp sentence; their three facts follow and refer to them by pronoun. Frames and filler sentences vary.
- **Input:** the frozen SmolLM2-360M input-embedding row of each token (a lookup; the LM never runs).
- **Test:** JG-0's 1,000 test worlds: held-out names, one fixed rendering each with held-out templates, stamps, frames and feeling descriptions, and all 12 questions with held-out question templates.
- **M1:** accuracy per attribute (three relations, day, place, feeling; the argmax inside the asked kind's classes), then the mean over the six. Raw. Chance is about 16%.

## Arms (`crates/modgrad-lm-memory-bench/src/bin/rw1_rows.rs`)

All are trained end to end on the questions: fresh training worlds each step, batch 16 worlds (192 questions), **20,000 steps**, Adam lr 1e-3, gradient clip 1, seeds 0/1/2.

| arm | memory | write |
|---|---|---|
| **ROWS** | 4 rows × 64 floats | a GRU controller reads the tokens; at each token it emits an address over the rows (softmax of a query against 4 learned row keys, blended with the previous address by a learned switch gate, so an address can persist through a sentence), a write gate and a value; each row moves toward the value by address × gate |
| **POOLED** | 1 row × 256 floats | the same controller and gated write into one vector: the same number of floats, no routing |
| **BAG** | none | the reader attends directly over the projected token embeddings (the lexical floor) |

**Reader, the same form in every arm:** the question's mean token embedding → MLP → a query that attends over the rows → [attended row; question features] → MLP → 64 classes.

The controller is a plain GRU on purpose. RW-1 tests the memory's structure. The CTM replaces the controller only after the structure holds (memory-review.md §6, step 5).

## Rules

- **Validity (JG-0's VOID rule 1):** ROWS M1 ≥ BAG M1 + 20 points, mean over seeds. If not, **VOID**: this writer cannot learn the task either, and nothing else is concluded.
- **Primary:** ROWS − POOLED on M1, mean over 3 seeds, paired by test world (`benchmarks/rw1/primary_rw1.py`).
  - **ROWS BIND:** ≥ +10 points and > 2 × s.e.
  - **NO:** < +5 points.
  - **INCONCLUSIVE:** otherwise.
- **Reported:**
  - M1 per attribute for every arm, the feeling separately;
  - **separation:** the share of test worlds where the two people's write mass (address × gate, summed over each person's sentences) peaks on different rows. This is whether the writer actually routes by person.

## Predictions

| | BAG | POOLED | ROWS |
|---|---|---|---|
| M1 raw | 0.34 | 0.50 | 0.75 |
| feeling | 0.27 | 0.35 | 0.50 |
| separation | — | — | 0.90 |

- Validity holds (ROWS about +40 over BAG) and the primary is about +25 → **ROWS BIND**.
- JG-0 measured BAG at 0.333 with its own head; this reader is similar.
- POOLED can bind in principle (256 floats hold twelve values) but must learn its own layout with no routing prior.
- The feeling is the least certain number: it is shown only through descriptions, and the test descriptions share no content word with the training ones, so it rests on what the frozen embeddings carry.
- The most likely way this fails: ROWS learns to route by sentence position, not by person, so separation is high and the reader still cannot find the row for a held-out name.

## If ROWS BIND / if not

- **ROWS BIND →** RW-2: the per-row latent objectives (prediction, good views) on this writer, against next-token and this supervised result.
- **POOLED matches ROWS →** rows are not what was missing at this scale; the next test is the update stream (RW-3), where the E27/E28 failure lives, before any objective work.
- **VOID →** the writer is redesigned before anything else; the first suspect is the reader's addressing of a row by a name it has never seen.

## RESULT (2026-11-12, 1,000 test worlds, 3 seeds; `benchmarks/rw1/`): **VOID**

| arm | M1 raw (seeds) | mean | relations | day | place | feeling | separation |
|---|---|---|---|---|---|---|---|
| BAG | 0.389 / 0.395 / 0.385 | **0.390** | 0.41 | 0.35 | 0.50 | 0.25 | — |
| POOLED | 0.290 / 0.322 / 0.273 | 0.295 | 0.25 | 0.26 | 0.50 | 0.25 | — |
| ROWS | 0.425 / 0.230 / 0.309 | 0.321 | 0.24 | 0.34 | 0.62 | 0.25 | 0.56 / 0.00 / 0.00 |

- **Validity fails:** ROWS − BAG = **−6.8 points** (needed +20). The writer does not learn the task, so the run is **VOID**, as JG-0 was.
- The primary, computed but void: ROWS − POOLED = +2.6 points (s.e. 0.3).
- Two of three ROWS seeds never put the two people on different rows. The one that did (seed 0, 56% of worlds) fits its training worlds (train CE 0.35) and scores 0.42 on held-out names and templates.
- POOLED was at about 0.39 on the 200-world check at 8k steps and ended at 0.29: it over-fits the training names.
- The feeling is at chance (0.25) in every arm, as in JG-0.
- **Predictions:**

  | | predicted | measured | |
  |---|---|---|---|
  | BAG | 0.34 | 0.390 | a little higher |
  | POOLED | 0.50 | 0.295 | wrong; below BAG |
  | ROWS | 0.75 | 0.321 | wrong; below BAG |
  | separation | 0.90 | 0.19 | wrong |
  | feeling, ROWS | 0.50 | 0.25 | wrong; chance |

**Reading.**
- This is JG-0's failure again with a different writer: a small model trained with supervision on a two-person world ends at or below "knows the candidate values, cannot say whose". Two writers, one result.
- The design left the router to be discovered, with a softmax over anonymous row keys and a reader that must find a row for a name it has never seen. That was the risk the pre-registration named, and the design did not address it.
- Both writers are also worse than no writer on held-out names: they learn the training names' identities.

**Decision (with the user, 2026-11-12):** no third from-scratch writer. The structure that has worked (entities named by a mention rule, one record per entity) is taken as given, and learning happens inside it. Next is [rw3-slots.md](rw3-slots.md).
