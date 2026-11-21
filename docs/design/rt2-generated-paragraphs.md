# RT-2: training the real-text writer on generated process paragraphs (pre-registered 2026-11-21, before any code, generation or run)

RT-1: on ProPara test the query-conditioned writer (PP), trained on ProPara's 391 train paragraphs, ties the rule "write when the participant is named" (65.4 against 65.4); its training loss fell to 0.05, so 391 paragraphs are too few for 2,881 features. A quarter of real changes are unnamed, and PP finds 18% of them. VAR-3 showed that generated coverage fixes what narrow training data cannot. RT-2 generates thousands of process paragraphs **with gold change grids** and trains PP on them. **ProPara test is untouched and scored once.**

## Generated paragraphs (built and sealed before training)

The writer / blind solver / critic / veto / seal pipeline (Delta League's held-out recipe, as ENT-1b and VAR-2/3), on `claude -p` with no tools, no session persistence and an empty working directory:

1. **Topics:** 203 processes, written now in `benchmarks/rt2/topics.txt` before any generation: natural science (weather, geology, astronomy, chemistry), biology (body, plants, animals, ecology), technology (engines, electricity, manufacturing, recycling), everyday procedures (cooking, cleaning, building). ProPara's topics are allowed (its own train and test share topics).
2. **Writers** (Sonnet): per topic, 15 paragraphs over three calls of five, each 5–9 sentences in ProPara's style (simple present, one step per sentence), naming 3–6 participants, and **using pronouns, descriptions and subject-less steps where natural**. With each paragraph the writer gives the grid: each participant's location after every sentence, `-` when it does not exist, `?` when unknown, in ProPara's conventions (stated in the prompt with one ProPara *train* paragraph as the worked example).
3. **Two blind solvers** (Sonnet), each given only the paragraph and the participant list, produce the grid independently.
4. **Accept** a paragraph only if both solvers' **change sets** (the (participant, sentence) pairs whose label changes) equal the writer's change set exactly. Location strings may differ; RT-2 scores change timing, as RT-1.
5. **Deterministic vetoes:** 5–9 sentences; 3–6 participants; grid shape matches; every participant changes at least once; any shared 8-word sequence with any ProPara **test** sentence (lower-cased) vetoes; duplicates (same first sentence) veto.
6. **Seal:** `benchmarks/rt2/paragraphs.jsonl` in ProPara's JSON fields (`para_id`, `sentence_texts`, `participants`, `states`), its SHA-256 committed before training; `report.json` with every rejection and reason. Target ≥ 1,500 accepted paragraphs; the count is recorded. Only aggregate counts and the sealed file are committed; the file is generated text, not ProPara data.

## Arms (RT-1's code, features and training; ProPara test, 54 paragraphs)

| arm | PP trained on |
|---|---|
| MENTION | (rule) |
| PP-PROPARA | ProPara train (RT-1's PP, rerun; must reproduce RT-1) |
| **PP-GEN** | the generated paragraphs only |
| **PP-BOTH** | ProPara train + generated |

Seeds 0/1/2, 30 epochs, last epoch, threshold 0.5, z-scored with each arm's own training statistics. On bkk07.

## Rules

- **Validity:** ORACLE 100; MENTION equals `mention_check.py`; PP-PROPARA reproduces RT-1's PP combined score within 0.5; paragraph hash matches.
- **Primary:** PP-BOTH − MENTION, combined, paired by paragraph: **WORKS ON REAL TEXT** if ≥ +10 and > 2 s.e.; **NO** if ≤ 0.
- **Secondary:** PP-GEN − PP-PROPARA (does generated data beat the real train set?) and recall on **unnamed** changes per arm (RT-1: PP 18%).
- Reported: everything RT-1 reports.

## Predictions

| arm | combined | precision / recall | unnamed recall |
|---|---|---|---|
| MENTION | 65.4 | 52.5 / 76.3 | 0% |
| PP-PROPARA | 65.4 | 65.6 / 59.3 | 18% |
| PP-GEN | 70 | 68 / 70 | 35% |
| PP-BOTH | 73 | 70 / 72 | 40% |

Primary +7.6 → INCONCLUSIVE, leaning to works. The lesson of RT-1 (and every VAR test) says the writer is data-limited; the generated paragraphs' style differs from crowdworkers' (cleaner, more explicit), which will cost transfer.

## Code

- `benchmarks/rt2/build_paragraphs.py` (stdlib; reuses the shape of `benchmarks/var2/build_wordings.py`), `benchmarks/rt2/topics.txt`.
- `rt1.rs` gains `--train-extra FILE` (additional training paragraphs in ProPara's format) and the arm set above, or a new `rt2.rs` reusing it; `benchmarks/rt2/primary_rt2.py`.

**Amendment before the real build (2026-11-21):** two real probe builds into scratch (2 and 3 topics; not sealed, not used for training) showed that exact three-way agreement accepts 17% of paragraphs, and that the disagreements are almost always one or two genuinely ambiguous cells (e.g. "Some of the water evaporates": the writer marks `water` as changed, both solvers do not). Acceptance is changed to: **gold = the per-cell majority of writer, solver A and solver B; a paragraph is accepted when at most 2 cells are disputed and one annotator's grid has exactly the majority change set** (that grid is stored, labels stripped and lower-cased, and it must still pass "every participant changes"). Rejection records now keep the three change sets. `--topics-limit` is allowed for real runs only into a non-default output directory. The 3-topic probe under this rule accepted 28 of 45 (62%) with 24.4% of changes unnamed (ProPara test: 23.7%). Nothing else changed.

**Paragraphs as sealed (2026-11-21, before training):** 2,153 of 3,045 proposed accepted (70.7%; target 1,500 met); 14,768 sentences, 16,488 changes, 27.7% of them unnamed. Rejections: solver A disagreement 809, solver B 36, malformed solver output 34, duplicates 10, counts 3. 609 writer and 1,218 solver calls.

## RESULT (2026-11-21, bkk07, ProPara test, 54 paragraphs; `benchmarks/rt2/summary.txt`, `run/`): **INCONCLUSIVE** (PP-BOTH − MENTION +1.9); generated data helps a little, not enough

**Validity:** PASS (ORACLE 100; MENTION equals `mention_check.py`; PP-PROPARA reproduces RT-1, +0.05; paragraph hash matches).

| arm | combined | NOW / PAST | change precision / recall / F1 | recall named / **unnamed** |
|---|---|---|---|---|
| MENTION | 65.4 | 51.6 / 67.9 | 52.5 / 76.3 / 62.2 | 100 / 0 |
| PP-PROPARA (391 real) | 65.4 | 46.5 / 68.8 | 65.6 / 59.3 / 62.2 | 72.0 / 18.2 |
| PP-GEN (2,153 generated) | 67.2 | 53.2 / 69.6 | 63.8 / 68.8 / **66.2** | 82.1 / 26.0 |
| PP-BOTH | 67.3 | 54.2 / 69.6 | 63.1 / 67.2 / 65.1 | 78.8 / **30.2** |

- **Primary:** PP-BOTH − MENTION = **+1.9** (s.e. 2.2; seeds +1.3 / +1.6 / +2.8) → INCONCLUSIVE, far from +10.
- **Secondary:** PP-GEN − PP-PROPARA = +1.7 (s.e. 1.6), within noise: 2,153 generated paragraphs do as well as 391 real ones, not clearly better. Unnamed-change recall rises 18 → 26 → 30%; change F1 62.2 → 66.2.
- Training loss again ends near 0.06: the writer fits five times more data and still transfers only slightly.

**Predictions, recorded honestly:** PP-GEN 70 / PP-BOTH 73 predicted, got 67.2 / 67.3; unnamed recall 35 / 40 predicted, got 26 / 30; primary +7.6 predicted, got +1.9.

**What it shows:** on ProPara, data volume is not the main limit (5.5× more paragraphs: +1.9). The same query-conditioned writer resolves 80% of references in our stream (CO-1) and 30% on ProPara. What differs is the text: ProPara's changes are implicit (`Is buried in mud`), its participants are often abstract (`energy`, `mineral`), and its labels are noisy crowd judgements (our own three annotators disputed one or two cells in 30% of paragraphs). The frozen 360M's block-22 state of a name after the paragraph may simply not encode "this participant just changed" for such text. For scale, ProPara's own 2018 models reported sentence-level F1 around 0.5–0.6 on a related but different measure, so the name rule (and our 0.66) is a strong baseline here, not a weak one.

**Next for real text:** the reader, not the data: (1) a larger frozen model (SmolLM3-3B is local) for the same query features, which tests whether the 360M's reading is the limit; (2) the probe score of EXT-0b as a feature. Both on ProPara test, which has now been scored three times (RT-1, RT-2 arms): further real-text tests should move to ProPara dev for model choice and keep test for one final run.
