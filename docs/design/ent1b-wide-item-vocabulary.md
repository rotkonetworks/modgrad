# ENT-1b: discovered entities with a wide training vocabulary (pre-registered 2026-11-19, before any code or run)

ENT-1 removed the entity list. For people it was not needed (−2.7 at m = ∞); for items it failed (INVENTORY 56.0 against 100.0) on **recall**: the write policy did not write under item nouns it had not seen, because Train had only twelve item nouns. ENT-1b changes one thing: **in Train, every INVENTORY unit's twelve item nouns are drawn from a vocabulary of hundreds.** Test is ENT-1's renamed Test, unchanged (vase, coin, mug, …, none of them in the vocabulary).

## The vocabulary (built and sealed before any training)

Built with the pipeline Delta League uses for its held-out sets (`benchmarks/heldout-v1` in ilblackdragon/deltaleague, ideas only, no code copied): model writers, two blind checkers, deterministic vetoes, a sealed hash. It runs on `claude -p` (subscription).

1. **Writers** (Sonnet): for each of 16 categories (kitchen, office, tools, clothing accessories, toys and games, sports gear, music, jewellery, small electronics, garden, bathroom, craft and sewing, travel, school, medicine cabinet, keepsakes), 50 candidates: a small object a person can carry and put in a box, a drawer or a bag; one lower-case English word; singular; countable; common.
2. **Two blind checkers** (Haiku, independent calls, each sees only the word): JSON `{portable, single_countable_noun, common, other_main_sense}`. The second is told to hunt for a reason to reject (a word that is mainly a verb, a name, a place, a container, a mass noun). A word is kept only if both answer `portable`, `single_countable_noun` and `common` true and `other_main_sense` false.
3. **Deterministic vetoes**, no model: matches `^[a-z]{3,12}$`; does not end in `s`; is not any word of any line of any original Train or Test unit of any domain (all splits, variety levels 0 and 1), not an ENT-1 Test name (people or items), not an original item noun; duplicates removed.
4. **Seal:** the kept words, sorted, one per line, in `benchmarks/ent1b/vocab/vocab.txt`; its SHA-256 is committed in `vocab.sha256` before any training. The per-word checker answers and the reason for every rejection go to `vocab/report.json`.

Expected size 300 to 600. If fewer than 200 words survive, the categories are topped up once (same rules, new categories) before sealing; the count is recorded.

## Stream

- JOIN-1's units, Train variety level 1, Test seed 0, as ENT-1.
- **Train INVENTORY renaming:** each Train INVENTORY unit `u` replaces its twelve item nouns, whole word, by twelve distinct words drawn without replacement from the vocabulary with seed `20261119 + u`. The world, events and log are unchanged; only words change (ENT-1's `rename_line`). PEOPLE Train units are unchanged.
- **Test:** ENT-1's renamed Test (new people names and new item nouns), unchanged. Asserted: no Test name is in the vocabulary.

## Arms

| arm | Train item nouns | candidates | same-entity |
|---|---|---|---|
| GIVEN-LIST | the original 12 | the true name list | list index |
| DISCOVERED-12 | the original 12 (ENT-1 DISCOVERED, rerun) | every word | same word |
| DISCOVERED-48 | drawn from the first 48 words of the vocabulary in a seeded shuffle (seed 20261119) | every word | same word |
| **DISCOVERED-WIDE** | drawn from the whole vocabulary | every word | same word |
| ORACLE-WRITE | the log | | |

Everything else is ENT-1: candidates, features (block 22, z-scored with each arm's own Train statistics), write policy (RW-3's MLP, SUP on the change log, seeds 0/1/2, 30 epochs), slots, budgets m ∈ {1.5, 2, 3, ∞}, RL-DROP (CEM, three seeds per write seed, retrained per arm), SYM, FIFO, reader-free NOW and PAST.

## Rules

- **Validity:** ORACLE-WRITE at m = ∞ is 100 / 100. DISCOVERED-12 reproduces ENT-1 DISCOVERED (combined, m = 2, RL-DROP: 64.3) within 0.5, and GIVEN-LIST reproduces 87.1 within 0.5. The vocabulary hash matches the committed one.
- **Primary:** INVENTORY only, combined score, RL-DROP, m = 2, renamed Test, per unit, mean over the 9 policies: DISCOVERED-WIDE − GIVEN-LIST, paired by unit.
  - **THE ITEM LIST IS NOT NEEDED:** ≥ −8 points.
  - **NO:** ≤ −25 points (ENT-1 was −44 at m = ∞).
  - Between: INCONCLUSIVE.
- **Secondary:** INVENTORY, DISCOVERED-WIDE − DISCOVERED-12 ("vocabulary width helps": ≥ +15). DISCOVERED-48 places a middle point on the curve.
- **Guard:** PEOPLE must not fall: PEOPLE DISCOVERED-WIDE − DISCOVERED-12 is reported; below −3 is called a cost.
- **Reported:** every arm at every m with every drop rule, NOW and PAST, by domain; for each DISCOVERED arm on Test: recall of true writes, precision, writes under a non-entity word, spurious slots per unit; recall on items alone.

## Predictions (INVENTORY, combined, RL-DROP, m = 2, renamed Test)

| arm | prediction |
|---|---|
| GIVEN-LIST | 97 |
| DISCOVERED-12 | 55 (ENT-1 gave 56.0 at m = ∞) |
| DISCOVERED-48 | 75 |
| DISCOVERED-WIDE | 88 |

- Primary about −9 → INCONCLUSIVE, close to the line. Secondary about +33 → width helps.
- Item recall rises from about 55% to about 90%; precision stays above 90% (wider nouns do not make container words look like items, because containers never change state).
- PEOPLE unchanged within ±2.
- If DISCOVERED-WIDE holds, the next step joins it with KEY-1c's synaptic binding (aliases for discovered entities). If width helps but stops short, the next step is wider Train **wordings** from the same pipeline (VAR-2), since templates are the other narrow part of Train.

## Compute

Hidden states for 100 Train INVENTORY units per vocabulary arm (two new texts) plus ENT-1's texts. Run on bkk07 (pct 977, under the watchdog). The vocabulary is built on the workstation (it is only `claude -p` calls).

**Amendments before the build and the run (2026-11-19):** (1) the checkers judge ten words per call, each with its own JSON answer, rather than one word per call; a missing or unparsable answer is a reject. (2) The deterministic vetoes run before the checkers (to save calls); both are recorded. (3) The exclusion list is a superset of the spec's: every line, state text and question of Train and Test units of all three domains, variety levels 0 and 1, seeds 0 to 2, plus domain headers. (4) `claude -p` runs with no tools, no session persistence and from an empty working directory, so no repository instructions reach the writers or checkers.

**Vocabulary as sealed (2026-11-19, before training):** 126 words survived the first pass, below 200, so the categories were topped up once as registered; **147 words** were sealed (SHA-256 `065f33aa52c2d59ce2df792a176dd65527bd6ee055f6234d497566167eea7395`), below the expected 300 to 600. Rejections: checker B 458, checker A 266, duplicates 439, stream or Test word 85, ends in s 53, format 4. The run proceeds with 147 (12× ENT-1's twelve; DISCOVERED-48 stays a middle point). A few kept words are not ideal items (`crate` and `lid` are container-like; `tooth`, `petal`); they are training nouns only and are kept as sealed.

## Code

- `benchmarks/ent1b/vocab/build_vocab.py` (writers, checkers, vetoes, seal; `--dry-run` with stub answers for the smoke).
- `crates/modgrad-lm-memory-bench/src/bin/ent1b.rs` (ENT-1 plus `--vocab FILE` and the arms above), `benchmarks/ent1b/primary_ent1b.py`.

## RESULT (2026-11-20, bkk07, Test seed 0, 120 units; `benchmarks/ent1b/summary.txt`, `run/rows.jsonl`): **NO** on the primary (−26.3), **width helps** (+15.9), and the gain stops at 48 words

**Validity:** PASS. ORACLE-WRITE 100 / 100; DISCOVERED-12 64.3 and GIVEN-LIST 87.1 reproduce ENT-1 exactly; vocabulary hash matches.

INVENTORY, combined, RL-DROP, m = 2, renamed Test:

| arm | score | item recall on Test | precision |
|---|---|---|---|
| GIVEN-LIST | 97.1 | | |
| DISCOVERED-WIDE (147 words) | 70.9 | 80.4% | 100% |
| DISCOVERED-48 | 70.4 | 79.6% | 99.9% |
| DISCOVERED-12 (ENT-1) | 55.1 | 65.3% | 100% |

- **Primary:** DISCOVERED-WIDE − GIVEN-LIST = **−26.3** (s.e. 1.75) → **NO** (line −25).
- **Secondary:** DISCOVERED-WIDE − DISCOVERED-12 = **+15.9** (s.e. 1.1) → width helps, just over the +15 bar. But **DISCOVERED-WIDE − DISCOVERED-48 = +0.45**: from 48 to 147 training nouns buys nothing. Recall rises 65 → 80% and stops.
- **Guard:** PEOPLE +0.4 (no cost). Precision on items stays 100%: no container or place word is ever written as an item.

**What it shows:** the noun count was one narrow part of Train and 48 nouns cover it. The remaining one item write in five is missed for another reason; nouns are no longer the limit. The obvious remaining narrow part is the **wordings** (a handful of event templates, with Test using held-out ones), which VAR-1/VAR-1b already showed limit the pair-state writer.

**Predictions, recorded honestly:** GIVEN-LIST 97 (got 97.1); DISCOVERED-12 55 (55.1); DISCOVERED-48 75 (70.4); DISCOVERED-WIDE 88 (70.9, wrong: I expected recall near 90%, it stopped at 80%). Primary predicted −9, got −26.3. I did not predict the plateau.

**Next:** VAR-2: the same writer / blind-checker / veto pipeline generates hundreds of Train event wordings per event type (move, discard; go, join, manager change), Test keeps its held-out wordings and new nouns. Before that, a cheap diagnostic on this run's rows: item recall on Test split by held-out against seen template, to confirm the misses sit in held-out wordings.
