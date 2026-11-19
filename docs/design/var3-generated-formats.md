# VAR-3: generated structured formats for item events (pre-registered 2026-11-20, before any code change, generation or run)

VAR-2 located the whole discovered-entity gap. On Test, item write recall is **100%** on the three sentence forms Train also has, and **24%** on the held-out form, a structured log line (`Log: {I} relocated, {F} -> {T} (by {A}).`, `Log: {I} discarded (by {A}).`). Eighty-two generated *sentence* wordings did not move it (24.3% → 24.3%). VAR-3 asks whether **format** variety does: Train gets generated *structured* lines (records, rows, notes, status updates), none of them the held-out form.

## Formats (built and sealed before training)

VAR-2's pipeline (`benchmarks/var2/build_wordings.py`) in a new mode `--formats`, output in `benchmarks/var3/`:

- **Writer registers (12):** key–value record; table row with `|` separators; comma-separated row; shorthand note; status update; ticket or changelog entry; ledger entry; telegram style; bullet point; headline; audit-trail entry; label-colon-value list. Top-up registers (8): spreadsheet cell text, packing slip line, chat bot notification, field report, receipt line, maintenance record, index card, form field summary.
- **Writer rule changes** from VAR-2: one line of a structured record, not necessarily a sentence; a bare `{I}` without an article is allowed (and expected in records); everything else as VAR-2 (each slot exactly once, no other braces, no reason / time / feeling / second action, no line breaks, do not start with `Log`, no arrows).
- **Checker change:** `grammatical` is replaced by `well_formed` ("a careful reader would read this line as a complete record of this event"); the pass rule is otherwise VAR-2's (event stated, from / to / gone correct, no extra claim).
- **Vetoes:** VAR-2's, unchanged (slot counts, 20–160 characters after filling, shared word trigram with any Test template of the type, duplicates, no `->`, no `Log:` start in any case, no line break, no entity names).
- **Seal:** `benchmarks/var3/wordings.json` + `wordings.sha256` + `report.json`; floor 60 per type with one top-up, count recorded.

## Run

The `var2` binary unchanged, with `--wordings benchmarks/var3/wordings.json`. Its arm named `DISCOVERED-WIDE-V2` is, in this run, the arm trained on the VAR-3 formats (147-word vocabulary, level-2 Train = the 12 level-1 wordings plus the generated formats); called V3 below. GIVEN-LIST and DISCOVERED-WIDE are rerun and must reproduce ENT-1b. On bkk07 under the watchdog.

## Rules

- **Validity:** as VAR-2 (ORACLE-WRITE 100 / 100; GIVEN-LIST 97.1 and DISCOVERED-WIDE 70.9 within 0.5; hashes match).
- **Primary:** INVENTORY, combined, RL-DROP, m = 2, renamed Test, paired by unit: V3 − GIVEN-LIST. **THE ITEM LIST IS NOT NEEDED:** ≥ −8; **NO:** ≤ −20; else INCONCLUSIVE.
- **Secondary (format transfer):** item write recall on the held-out form, V3 − DISCOVERED-WIDE (pooled over write seeds): **FORMAT VARIETY TRANSFERS** if ≥ +20 points; **NO** if < +5.
- **Guard:** recall on the sentence forms stays ≥ 98%; PEOPLE V3 − WIDE ≥ −3.

## Predictions

| | INVENTORY score | item recall, sentence forms / held-out form |
|---|---|---|
| DISCOVERED-WIDE | 70.9 | 100% / 24% |
| V3 | 85 | 100% / 70% |

- Primary −12 → INCONCLUSIVE. Secondary +46 → FORMAT VARIETY TRANSFERS.
- If the held-out recall stays low, the limit is the write feature (the hidden state of one word at block 22 plus the line's last token), not the data, and the next step is the feature.

**Formats as sealed (2026-11-20, before training):** 136 move and 130 discard lines (SHA-256 `b21f81d0cea03a2259c3a5e4de8b386a9fb15bf8fd73712c70ebe4239c3f685a`); no top-up needed. Rejections: checker B 223, checker A 102, shared trigram 71, duplicate 31. Noted before the run: a few kept lines sit close to the held-out form without breaking a veto, e.g. `Moved {I} from {F} to {T} (by {A})` and `{I} thrown away by {A} and gone permanently`; they are kept as sealed, and the result will be read with that closeness in mind.

## RESULT (2026-11-20, bkk07, Test seed 0, 120 units; `benchmarks/var3/summary.txt`, `run/rows.jsonl`): **FORMAT VARIETY TRANSFERS**; primary **INCONCLUSIVE** (−9.8, line −8)

**Validity:** PASS (ORACLE-WRITE 100 / 100; GIVEN-LIST 97.1, DISCOVERED-WIDE 70.9 reproduced; hashes match). The first launch stopped at the hash check (the launch script did not pass `--wordings-hash`, so the binary compared against VAR-2's seal); it trained nothing and produced no Test number; the relaunch used the same code and data.

INVENTORY, combined, RL-DROP, m = 2, renamed Test: GIVEN-LIST 97.1, DISCOVERED-WIDE 70.9, **V3 87.4**.

- **Primary:** V3 − GIVEN-LIST = **−9.8** (s.e. 0.96) → INCONCLUSIVE, 1.8 points short of THE ITEM LIST IS NOT NEEDED.
- **Secondary (format transfer):** item recall on the held-out log line **24.3% → 84.4%** (+60.1; by write seed 75.6 / 92.0 / 85.7) → **FORMAT VARIETY TRANSFERS**. Sentence forms stay at 100.0%. In score: +16.5 (s.e. 1.5).
- **Guard:** PEOPLE −1.0 (s.e. 0.9), no cost. PEOPLE's own held-out forms move 56.6 → 63.6% with large seed spread (42–79%), though no PEOPLE format was generated.

**Precision fell:** items precision 100% → 89.2% (non-entity writes 0% → 10.8%, spurious slots per unit 0 → 1.22); PEOPLE 93.0% → 86.0%. Overall recall 84.3% → 93.2%. The writer now also writes under words that are not entities, which takes budget and makes slots that no question asks for.

**What it shows:** the writer did not need the exact held-out format; 266 generated record formats (none starting `Log:`, none with `->`) carried it from 24% to 84% on the unseen one. Format is a data-coverage problem, and the writer/checker/veto pipeline covers it. The remaining gap to the given list (−9.8) is the last 16% of log-line misses **and the new spurious writes** (precision 89%); the seed spread (76–92%) says the write policy's training, not only the data, decides how far it transfers.

**Caveat noted before the run:** a few sealed formats sit close to the held-out form without breaking a veto (`Moved {I} from {F} to {T} (by {A})`). How much of the +60 comes from those few lines is not measured here; an ablation without the closest lines would answer it.

**Predictions, recorded honestly:** V3 85 predicted, got 87.4; held-out recall 70% predicted, got 84.4%; primary −12 predicted (INCONCLUSIVE), got −9.8 (INCONCLUSIVE). The first prediction in this line that held.

**Next:** (1) the closeness ablation (drop the generated lines nearest the held-out form by a fixed rule, rerun V3); (2) WRT-1: the frozen model's format-robust probe score (EXT-0b) as an extra write feature on top of V3, aimed at the last 16%; (3) PEOPLE formats by the same pipeline.
