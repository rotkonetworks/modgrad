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
