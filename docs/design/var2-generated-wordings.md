# VAR-2: generated training wordings for item events (pre-registered 2026-11-20, before any code, generation or run)

ENT-1b widened the Train item nouns from 12 to 147 and item recall on Test rose from 65% to 80%, then stopped: 48 nouns did as well as 147. The other narrow part of Train is the **wording**. At variety level 1 each INVENTORY event type has 12 Train wordings; Test draws from 4, one of which (index 3, e.g. `Log: {I} discarded (by {A}).`) is never in Train. VAR-2 gives Train hundreds of wordings for the two INVENTORY event types and changes nothing else.

## Wordings (built and sealed before training)

The ENT-1b pipeline (Delta League's writer / blind checker / veto / seal), for templates instead of nouns:

1. **Writers** (Sonnet, `claude -p`, no tools, empty working directory): for `move` (slots `{A}` actor, `{I}` item, `{F}` from-container, `{T}` to-container) and `discard` (`{A}`, `{I}`), 12 batches each of 25 one-sentence templates, each batch with an assigned register (plain report, log line, diary, inventory note, chat message, passive voice, item first, destination first, terse, long, question-and-answer, past perfect). Each template must state exactly that event and nothing else.
2. **Two blind checkers** (Haiku, ten templates per call, each answered separately): fill the template with fixed words (`Sam`, `widget`, `the tin`, `the crate`) and answer `{states_event, from, to, gone, extra_claim, grammatical}`. The second hunts for ambiguity: is it clear what moved, from where to where, or that it is gone; does the sentence claim anything else. Kept only if both say the event is stated correctly, grammatical, and no extra claim.
3. **Deterministic vetoes:** each required slot exactly once, no other `{…}`; 20–160 characters after filling; no word of the four Test templates' 3-word sequences (any shared word trigram with a Test template of the same event type, after lower-casing and removing slots, vetoes); no duplicates after normalising whitespace and case; no `->` and no line starting `Log:` (the Test held-out forms).
4. **Seal:** `benchmarks/var2/wordings.json` (`{"move": [...], "discard": [...]}`, each sorted), SHA-256 committed before training; checker answers and every rejection in `report.json`. If fewer than 60 per type survive, one top-up round with new registers; the count is recorded.

## Stream and arms

ENT-1b exactly (DISCOVERED arms, 147-word vocabulary, renamed Test, seeds, budgets, RL-DROP / SYM / FIFO), with one new variety level for Train:

- **Level 2 (Train only):** each INVENTORY event is rendered from the 12 level-1 wordings plus the sealed generated ones, uniform, from a separate stream seeded from the unit seed (as level 1). The world draws are unchanged. PEOPLE stays at level 1.

| arm | Train item nouns | Train wordings |
|---|---|---|
| GIVEN-LIST | original 12 | level 1 |
| DISCOVERED-WIDE (ENT-1b, rerun) | 147-word vocabulary | level 1 |
| **DISCOVERED-WIDE-V2** | 147-word vocabulary | level 2 |
| ORACLE-WRITE | | |

## Rules

- **Validity:** ORACLE-WRITE at m = ∞ 100 / 100; GIVEN-LIST and DISCOVERED-WIDE reproduce ENT-1b (97.1 and 70.9 on INVENTORY, m = 2, RL-DROP) within 0.5; wordings hash matches.
- **Primary:** INVENTORY, combined, RL-DROP, m = 2, renamed Test, paired by unit: DISCOVERED-WIDE-V2 − GIVEN-LIST. **THE ITEM LIST IS NOT NEEDED:** ≥ −8; **NO:** ≤ −20; else INCONCLUSIVE.
- **Secondary:** DISCOVERED-WIDE-V2 − DISCOVERED-WIDE ≥ +5 and > 2 s.e. → WORDINGS HELP.
- **Diagnostic (reported for both DISCOVERED arms):** item write recall on Test split by the event line's template: held-out form (index 3) against the three Train forms.
- **Guard:** PEOPLE V2 − WIDE reported; below −3 is a cost.

## Predictions (INVENTORY, combined, RL-DROP, m = 2)

| arm | score | item recall (Train forms / held-out form) |
|---|---|---|
| GIVEN-LIST | 97 | |
| DISCOVERED-WIDE | 71 | 88% / 55% |
| DISCOVERED-WIDE-V2 | 84 | 93% / 85% |

- Primary −13 → INCONCLUSIVE. Secondary +13 → WORDINGS HELP.
- The diagnostic is the point: if ENT-1b's misses sit in the held-out form, wording width is the lever; if they sit in Train forms too, the write features (one word's hidden state at block 22 plus the line's last token) are.

**Amendments before the build and the run (2026-11-20):** (1) for `discard`, the register "destination first" becomes "outcome first (the item is gone)". (2) The top-up is per type, only for a type under 60, with eight new registers of 25. (3) A checker pass also requires its `from` / `to` answers to name the filled containers with `gone` false (move), and `gone` true (discard). (4) Extra vetoes: no line break; no Test name or original entity name as a whole word (the run would otherwise abort on a sealed set); the `Log:` test ignores case. (5) Trigram windows span removed slots. (6) Duplicates are checked within the generated set only. (7) The held-out form is recognised from the line (`->`, `Log:`, `Org change:`), tested to equal template index 3. (8) **First build discarded (2026-11-20, before any training):** the writer prompt did not say that `{I}` is filled with a bare noun, so writers wrote `{A} moved {I} from {F} to {T}`; filled with `widget` the sentences lack an article, both checkers marked them ungrammatical, and only 4 wordings per type survived (seal `b75526f7…`). The prompt now says `{I}` is a bare noun to be written as `the {I}` or `a {I}`, and that `{F}` / `{T}` carry their article; the set was rebuilt from scratch with `--force`. Nothing else changed.

## Compute and code

- Wordings built on the workstation (`claude -p` only). Training on bkk07 under the watchdog.
- `benchmarks/var2/build_wordings.py`; `state_track.rs`: variety level 2 reading the sealed file (Train only, INVENTORY only; levels 0 and 1 byte-identical); `crates/modgrad-lm-memory-bench/src/bin/var2.rs` (ENT-1b plus the V2 arm and the template diagnostic); `benchmarks/var2/primary_var2.py`.

## RESULT (2026-11-20, bkk07, Test seed 0, 120 units; `benchmarks/var2/summary.txt`, `run/rows.jsonl`): **NO**, and the diagnostic finds the whole cause

**Validity:** PASS (ORACLE-WRITE 100 / 100; GIVEN-LIST 97.1 and DISCOVERED-WIDE 70.9 reproduce ENT-1b; both hashes match).

INVENTORY, combined, RL-DROP, m = 2, renamed Test: GIVEN-LIST 97.1, DISCOVERED-WIDE 70.9, **DISCOVERED-WIDE-V2 69.9**.

- **Primary:** V2 − GIVEN-LIST = **−27.3** (s.e. 1.7) → **NO**.
- **Secondary:** V2 − WIDE = **−1.0** (s.e. 0.3) → wordings do not help (they cost a point).
- **Guard:** PEOPLE +1.5, no cost.

**Diagnostic, item write recall on Test by the line's form:**

| arm | three Train forms | held-out form (`Log: {I} relocated, {F} -> {T} (by {A}).`, `Log: {I} discarded (by {A}).`) |
|---|---|---|
| DISCOVERED-WIDE | **100.0%** (n = 8,010) | **24.3%** (n = 2,790) |
| DISCOVERED-WIDE-V2 | 99.7% | 24.3% |
| PEOPLE, WIDE / V2 (held-out `->` / `Org change:` forms) | 99.4% / 99.4% | 56.6% / 61.0% |

**What it shows:** every item write the policy misses is in the log-style line. On sentences it finds new nouns perfectly (100% recall with 147 training nouns, unseen Test nouns); on `Log: vase discarded (by Ana).` it finds a quarter. Eighty-two generated sentence wordings change nothing there, because by registration they were all sentences: the vetoes removed `Log:` and `->` forms so that the held-out form stayed held out. So the gap is not wording count and not noun count; it is **format**: a structured log line, with a bare noun and no article, is a different kind of text from anything in Train. ENT-1b's "plateau at 80%" is exactly the share of Test lines in the held-out form (25.8% of item events) times its 76% miss rate.

**Predictions, recorded honestly:** DISCOVERED-WIDE predicted 88% / 55% recall (Train / held-out forms), got 100% / 24%; V2 predicted 93% / 85% and 84 points, got 99.7% / 24% and 69.9. I expected sentence variety to carry over to the log form; it does not at all.

**Next (VAR-3):** the same pipeline generating **structured formats** for Train (key–value records, table rows, CSV-like lines, shorthand notes, status updates, each with its own punctuation), still vetoed against the Test held-out forms (no `Log:` prefix, no `->`). The question becomes whether format variety in Train transfers to an unseen format, which is the real question for discovered entities in mixed text.
