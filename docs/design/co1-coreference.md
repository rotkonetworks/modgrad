# CO-1: writes to entities named by a pronoun or description (pre-registered 2026-11-21, before any code or run)

RT-1 measured co-reference on real text: 24% of ProPara's changes happen in sentences that do not name the changed participant, and the best writer finds 18% of them. Our synthetic stream never had such a line: every event names its entity, so our word-candidate writer (ENT-1 … VAR-3) has no way to write for an entity it cannot see. CO-1 adds them to the stream, where the labels are free, and compares two writers.

## Stream

ENT-1b / VAR-3's stream (PEOPLE and INVENTORY, Train level 2 with VAR-3's sealed formats, the 147-word vocabulary, renamed Test), plus **reference lines**: with probability 0.3, an event line whose entity was the entity of the immediately preceding event line is rendered with a reference instead of the name:

- PEOPLE: `she` / `he` / `they` (each person has a fixed pronoun drawn per unit) or `the same person`; e.g. `Ana went to the gym. Then she moved to the library.`
- INVENTORY: `it` or `that one` (never the item's own noun); e.g. `Ben put the lamp in the drawer. Later it was moved to the shelf.`

Reference templates: 6 per event type for Train, 2 different ones held out for Test. The change log is unchanged; the harness knows which entity each reference line changes.

## Writers

| arm | candidates | how a write is keyed |
|---|---|---|
| WORD (VAR-3's writer, retrained on this Train) | every word | the word; a write under `she`/`it` makes a slot `she`/`it` (wrong entity) |
| **QUERY** (RT-1's PP design on the stream) | every entity seen so far in the unit (a word the WORD writer has written under before, plus the given names for GIVEN-LIST) × the current line | query-conditioned features: encode `previous line + current line + "\n" + entity name`; last-token state, end-of-line state, mention state if named, mention flag; MLP, SUP on the change log |
| GIVEN-LIST | as ENT-1b | |
| ORACLE-WRITE | the log | |

Seeds 0/1/2; RL-DROP / SYM / FIFO; m ∈ {1.5, 2, 3, ∞}; reader-free NOW / PAST questions, as before.

## Rules

- **Validity:** ORACLE-WRITE 100 / 100. With the reference probability set to 0 (a validity rerun of Test only), WORD reproduces VAR-3's DISCOVERED-WIDE-V2 within 0.5.
- **Primary:** write recall on **reference lines** of Test (held-out reference templates), QUERY − WORD: **CO-REFERENCE WORKS** if QUERY ≥ 70% and ≥ +40 points over WORD; **NO** if QUERY ≤ 30%.
- **Secondary:** combined score, m = 2, RL-DROP: QUERY − WORD and QUERY − GIVEN-LIST; precision of each writer.
- Reported: recall on named lines (QUERY must not lose them: ≥ 95%), by domain, pronoun against description.

## Predictions

- WORD: reference-line recall ≈ 0% (it writes `it` / `she` slots), named recall 99%.
- QUERY: reference-line recall 75%, named 97%; precision 90%. Primary → CO-REFERENCE WORKS.
- Combined score: QUERY − WORD +8.

## Code and compute

`crates/modgrad-lm-memory-bench/src/bin/co1.rs` (state_track gets reference lines behind a new option; levels and outputs of existing bins byte-identical), `benchmarks/co1/primary_co1.py`. On bkk07.

**Amendments before the run (2026-11-21):**
1. **Validity:** the refs-off rerun checks that **GIVEN-LIST** (independent of Train references) reproduces VAR-3 within 0.5, plus ORACLE-WRITE 100 / 100 and zero reference lines. WORD's refs-off score against VAR-3 is reported as the cost of training with references, not as validity: WORD is retrained on a Train that contains reference lines, so it is not VAR-3's writer, and the original rule could fail for a legitimate reason.
2. **QUERY's entity set at Test** = the words WORD (same write seed) has written under up to and including the current line; so a reference can only be resolved if WORD wrote its referent before. The share of Test reference lines whose referent is in that set is reported (a coverage cap on QUERY). At Train, teacher forcing: entities changed so far on lines naming them, plus up to 2 distractors per line (on a reference line one is the reference word).
3. Reference lines come out at about 6% of all lines (0.3 × the share of events repeating the previous event's entity). PEOPLE use a description ("the same person") or a pronoun; INVENTORY "that one" or "it"; each about 25% descriptions.
4. A smoke-only switch that skipped Test redaction was removed from the code before the run.

## RESULT (2026-11-21, bkk07, renamed Test, 120 units; `benchmarks/co1/summary.txt`, `run/`, `run_off/`): **CO-REFERENCE WORKS**

**Validity (as amended):** PASS. ORACLE-WRITE 100 / 100; refs-off GIVEN-LIST INVENTORY 97.2 against VAR-3 97.1; no reference lines in the refs-off Test. Reported cost: WORD trained with references and tested without them scores 86.5 on INVENTORY (VAR-3 87.4, −0.9) and 76.5 on PEOPLE (VAR-3 72.9, +3.6).

Test write recall, mean of three write seeds (448 reference lines, 6,491 named lines per seed):

| writer | reference lines (pronoun / description) | named lines | precision |
|---|---|---|---|
| GIVEN-LIST | 0 | 95.2 | 99.0 |
| WORD | 0 | 93.7 | 90.2 |
| **QUERY** | **80.5** (81.4 / 77.7) | 96.3 | 97.8 |

- **Primary:** QUERY 80.5% on reference lines (held-out reference templates), WORD 0% → **+80.5** → **CO-REFERENCE WORKS** (seeds 80.6 / 73.0 / 87.9%). By domain: INVENTORY 85.2%, PEOPLE 74.8%.
- QUERY's candidate set (entities WORD wrote under so far) covered the referent on 99.6% of reference lines, so the coverage cap did not bind.
- **Guard:** QUERY named-line recall 96.3% ≥ 95%. Its precision is also the best of the learned writers (97.8% against WORD's 90.2%): asking "did this line change *this* entity?" removes most of WORD's spurious writes.
- **Secondary, combined score, m = 2, RL-DROP:** QUERY 85.6 against WORD 74.7 (+10.9, s.e. 0.95) and against GIVEN-LIST 80.3 (+5.3, s.e. 0.92). INVENTORY: QUERY 92.1, GIVEN-LIST 88.4, WORD 78.6. **The discovered, query-conditioned writer now beats the writer that is handed the entity list**, because the list writer cannot follow a pronoun.

**Predictions, recorded honestly:** QUERY reference recall 75% predicted, got 80.5%; named 97%, got 96.3%; precision 90%, got 97.8%; QUERY − WORD combined +8, got +10.9. WORD ≈ 0% on references, as predicted.

**What it shows:** the per-entity question ("given the previous line and this line, did *e* change?") is the right shape for the write decision: it resolves references it was trained on only in other wordings, and it is more precise than per-word writing. It is RT-1's PP design; on real text PP failed for lack of data (391 paragraphs), which RT-2 now tests with 2,153 generated paragraphs.
