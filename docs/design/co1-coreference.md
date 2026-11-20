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
