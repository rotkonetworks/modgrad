# EXT-0: does the frozen LM know which entity changed? (pre-registered 2026-11-20, before any code or run)

ENT-1b and VAR-2 trained a write policy on one word's hidden state (block 22) plus the line's last token. It finds discovered entities perfectly in sentence forms (100%) and badly in the held-out log-line form (24%), and sentence variety did not help. Before building a different writer, EXT-0 measures whether the knowledge is in the frozen model at all: **with no training, can SmolLM2-360M say which word of a line names the entity whose state changed?**

## Method (no training)

- **Lines:** every event line of the renamed Test units (ENT-1b's Test: seed 0, 60 units per domain), PEOPLE and INVENTORY; for each line the true changed entities from the change log (INVENTORY: the item; PEOPLE move / join: the person who moved; manager change: the person whose manager changed).
- **Candidates:** every whole word of the line (as ENT-1).
- **Score:** a few-shot prompt, then the line, then a fixed question, then the candidate word; score = the mean log-probability of the candidate's tokens. The prediction is the highest-scoring word.

  ```
  Each line reports one change. Name the thing or person whose place or boss changed.
  Line: <example 1>
  Changed: <answer 1>
  … (4 examples)
  Line: <test line>
  Changed: <candidate>
  ```

- **Examples:** four fixed Train lines in **sentence forms only** (two INVENTORY, two PEOPLE, original Train names), chosen by a fixed seed before the run. No log-form example appears, so the log line is as unseen as it is for the trained policy.
- Model: SmolLM2-360M (the same snapshot the experiments use), bf16 weights, CPU, on bkk07.

## Measure

Top-1 accuracy (the highest-scoring word is a true changed entity), by domain and by form (held-out form against the three Train forms). For INVENTORY this is directly comparable with the trained policy's write recall on the same lines (VAR-2: 100% / 24.3%), though not identical (recall counts a write under the right entity; here only the top word counts).

## Rules

- **Primary:** INVENTORY, held-out form, top-1 accuracy. **THE MODEL KNOWS** if ≥ 70%; **IT DOES NOT** if ≤ 40%; else INCONCLUSIVE.
- **Guard (the probe works at all):** INVENTORY sentence forms ≥ 85%. If it fails, the result is VOID (the prompt, not the model, is being measured).
- Reported: all four cells (domain × form), the rank of the true word, the most frequent wrong picks.

## Predictions

| | sentence forms | held-out form |
|---|---|---|
| INVENTORY | 92% | 75% |
| PEOPLE | 80% | 55% |

- Primary 75% → THE MODEL KNOWS. A 360M base model reads `Log: vase discarded (by Ana).` well enough to say what was discarded; the trained writer cannot reach that because it sees one word's state, not the relation.
- PEOPLE is harder: join lines name two people and only one moved.

## What follows

- **Knows →** a writer that uses the model's own reading: the candidate's score from this probe (or the attention behind it) as a write feature, trained as before; the next test is ENT-1b's Test with that feature.
- **Does not →** the knowledge is not in a 360M model at this layer of reading; the lever is a larger reader (3B) or training data that covers formats (VAR-3's answer).

## Code

`crates/modgrad-lm-memory-bench/src/bin/ext0.rs` (stream and renaming as ENT-1b; `FrozenLm` forward with log-probabilities), `benchmarks/ext0/primary_ext0.py`.

## RESULT (2026-11-20, bkk07, 6,939 renamed Test lines; `benchmarks/ext0/summary.txt`, `run1/rows.jsonl`): **VOID** (the guard failed)

| top-1 | sentence forms | held-out form |
|---|---|---|
| INVENTORY | **44.3%** (n = 2,670) | 74.9% (n = 930) |
| PEOPLE | 90.3% (n = 2,487) | 97.5% (n = 852) |

- **Guard:** INVENTORY sentence forms 44.3% < 85% → **VOID** by rule. The primary cell (74.9%, above the 70% line) is not read as a result.
- **Why it failed:** on item sentences the top word is the actor's name (Dora 447, Chen 423, Ben 308, Ana 286 of the 1,487 misses), and the item is at rank 2 in 52% of lines. The prompt asked one question for both domains ("the thing or person whose place or boss changed") and two of its four examples answered with a person's name, so it taught "the answer is a name". On log lines the actor is in parentheses at the end, and the item still wins 75% of the time (rank ≤ 2: 98%); the misses there are the word `Log` (233). The probe measured the prompt.
- Descriptively only: the true word is at rank 1 or 2 in 96–100% of lines in every cell, so a probe that separates "the actor" from "the thing that changed" may well find the knowledge. That is a new test (EXT-0b), not a reading of this one.

**Predictions, recorded honestly:** INVENTORY 92% / 75%, PEOPLE 80% / 55% predicted; got 44% / 75% and 90% / 98%. The PEOPLE held-out form (`Org change:` lines, `->` lines) was easier than the sentences, against my expectation.

**EXT-0b (to be pre-registered before any run):** a question per domain ("Which object was moved or thrown away?"; "Who moved, or got a new boss?") with two examples per domain, the prompt chosen among a few written candidates **on Train lines only** (sentence forms, which Train has) before Test is scored once. This run's Test numbers have been seen; that is disclosed in EXT-0b, and the choice of prompt must not look at Test.

## EXT-0b (pre-registered 2026-11-20, after EXT-0's VOID result, before any EXT-0b code or run)

**Disclosed:** EXT-0's Test accuracies (above) have been seen. EXT-0b's prompt is chosen without Test: on Train lines only.

- **Prompt per domain:** the domain's own question and two examples of that domain (Train sentence forms, original names, fixed seed; never a held-out-form line). Three written candidates per domain, fixed now:
  - INVENTORY: (a) `Which object was moved or thrown away?` (b) `The item this line is about:` (c) `What thing changed place?`
  - PEOPLE: (a) `Who moved, or got a new boss?` (b) `The person whose place or boss changed:` (c) `Which person changed place or manager?`
- **Selection on Train:** each candidate is scored on 600 Train lines per domain (seed 1, variety level 1, sentence forms only, the 147-word vocabulary for INVENTORY nouns so that the item words are not the four Train actors' names' neighbours by habit), and the candidate with the highest Train top-1 is fixed per domain. Ties: (a) before (b) before (c). The choice and the Train accuracies are recorded before Test is scored.
- **Test:** the chosen prompt per domain on the same 6,939 renamed Test lines, scored once.
- **Rules (as EXT-0):** guard INVENTORY sentence forms ≥ 85% (else VOID); primary INVENTORY held-out form top-1: **THE MODEL KNOWS** ≥ 70%, **IT DOES NOT** ≤ 40%, else INCONCLUSIVE. Also reported: PEOPLE cells, rank distribution, wrong picks.
- **Predictions:** INVENTORY sentence forms 93%, held-out form 82%; PEOPLE 92% / 96%. Primary → THE MODEL KNOWS.

## EXT-0b RESULT (2026-11-20, bkk07; `benchmarks/ext0/summary_b.txt`, `run2/`): **VOID** again (guard 78.9% < 85%)

Selection on Train (600 lines per domain, before Test): INVENTORY (a) 87.0%, (b) 64.5%, (c) 86.3% → **(a)** `Which object was moved or thrown away?`; PEOPLE (a) 82.7%, (b) 83.5%, (c) 83.0% → **(b)**.

| top-1 on Test | sentence forms | held-out form |
|---|---|---|
| INVENTORY | **78.9%** (guard: FAIL) | 73.0% |
| PEOPLE | 86.0% | 90.5% |

- Wrong picks on items are now mostly containers (`cupboard` 435, `drawer` 84) and still the actor `Dora` (202): the 360M base model, read this way, confuses the moved thing with where it went.
- **Descriptively only (both probes are VOID by rule):** the frozen model's own reading is *not* format-bound. Its accuracy on the held-out log lines (73–75%) is about its accuracy on sentences (79%), while the trained writer is 100% on sentences and 24% on log lines. The trained writer's failure is in what it learned from the features, not in what the model can read; but the model's reading on its own is too weak (≈ 75–80%) to be the writer.
- **Predictions:** 93% / 82% for INVENTORY; got 78.9% / 73.0%. I over-rated a 360M base model's few-shot extraction twice.
- **This line stops here.** A third prompt would be prompt search on a void guard. What the two runs license is a design, not a result: give the trained writer the probe's per-candidate score as an extra feature (it is format-robust where the writer is not) and test that on ENT-1b's Test as its own pre-registered experiment.
