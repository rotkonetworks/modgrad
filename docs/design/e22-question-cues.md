# E22: a question cue for every fact (pre-registration)

Written 2026-11-04, **before any code or run**. Design only.

**Why.** Across E19, E20 and E21, the never-trained question (PARA) stays near 57% while the cue reaches 80–100%. E21 ruled out statement wording as the cause.

FC-1's first seed points to a simpler cause, though it is descriptive only (STUDY-ALL seed 0, `benchmarks/fc1_sessions/gpu/study/seed0.json`):
- E19's night trains a fact in question form only if the 360M's self-written question passes the teacher check (`fc1::cue_texts`). **16 of 30 facts** have such a cue: every cat and colour fact, 2 of 5 birthplace facts, 4 of 5 allergy facts, and **no job or car fact**.
- By test 7, facts with a question cue score PARA **88%**. Facts without one score **43%**, even though their cue is 100%.
- On job and car, which have no question cue at all, PARA is 6 of 60 fact-days for job and 11 of 60 for car, against 35 of 60 for cat.

**The confound:** relation. Job and car may simply be harder questions. Within birthplace, the facts without a question cue did as well as those with one, but their answer was mostly known without memory (`none_para` = 1). So the question cue's effect is not separable in this data. It needs an intervention.

## 1. The change (E19-R otherwise identical: 600 updates × 8, read trained, replay, latent + KL, 3 seeds, paired)

**Arm QC-NIGHT:** each trained fact's cue items get **two hand-written question cues** of the form "Q: {question}\nA:". The teacher is E19's statement (W0), unchanged. They are added to E19's cues, not swapped in. Each is kept only if the teacher check passes (E19's anchor rule), and each must not duplicate a self-written cue.

| relation | E19's evaluation question (never trained) | QC1 | QC2 |
|---|---|---|---|
| cat | "What name did {P} give the cat?" | "What is {P}'s cat called?" | "What do people call {P}'s cat?" |
| job | "What does {P} do for a living?" | "What is {P}'s job title?" | "{P}'s profession?" |
| birthplace | "Which city is {P} originally from?" | "Where was {P} born?" | "Where is {P}'s birthplace?" |
| colour | "Which colour does {P} like the most?" | "Name {P}'s favourite colour." | "Tell me {P}'s favourite colour." |
| car | "What make of car does {P} own?" | "Which brand does {P} drive?" | "Which brand of vehicle does {P} drive?" |
| allergy | "Which food makes {P} ill?" | "What does {P} have an allergy to?" | "Name what {P} is allergic to." |

**Pre-check (2026-11-04, before commit; `bin/e22_qc_check`, CPU, the frozen teacher only, no training).** For each candidate, the teacher check was run on the 5 trained facts. The table's wordings were chosen by **teacher pass rate**, never by any recall outcome:
- **Why job and car had no question cue:** neutral wordings fail the anchor rule. For "What does {P} drive?" and "Which vehicle does {P} drive?" the teacher's argmax is " A" for 5 of 5 facts: the article in "drives a Saab". For "What is {P}'s job?" and "What is {P}'s occupation?" it is " She" or " He": the teacher answers in a sentence. Wordings that invite the bare value pass: "job title" and "profession?" 5 of 5; "brand" 5 of 5.
  - So the self-written questions most likely failed for a **format** reason (article or sentence start), not because the facts are harder.
- **Pass rates of the chosen wordings (of 5):**
  - cat 5, 5;
  - job 5, 5;
  - birthplace 4, 5;
  - colour 5, 4;
  - car 5, 5;
  - allergy 5, 5.
- **Rejected:**
  - "What is {P}'s favourite colour?" and "What is {P} allergic to?" are byte-identical to self-written cues E19 already keeps (5 and 4 facts), so they would add nothing.
  - These failed the check: "What is {P}'s place of birth?" 3/5, "What gives {P} an allergic reaction?" 0/5, "What triggers {P}'s allergy?" 0/5, "What is {P}'s allergy?" 0/5, "In which place was {P} born?" 0/5 (" In").
- **Leak note:** "brand" is a near-synonym of the evaluation question's "make". The leak rule is lexical and passes it; this is disclosed here.
- **Dose:** 9–10 kept QC items per relation (57 of 60 pass), so the per-relation reading is not skewed by dose.

**Unit tests:**
- the chosen wordings pass the pre-check's numbers (the run re-checks and logs per-fact keeps);
- E21's leak rule: no content word of length ≥ 4 (stems compared, function words excluded) shared with the evaluation question, unless it is also in E19's statement. Stems shorter than 4 letters are checked by hand: "car" and "own" appear in no QC.
- No QC equals the evaluation question.
- The value appears in no QC.
- Item counts are allotted so the 1 : 1 fact : replay ratio and the 600 × 8 budget are E19's: the extra cues share the fact half; they do not enlarge it.

**Arm E19-R:** reused from E20 (same seeds and harness), not re-run, as in E21.

## 2. Metrics (E19's, as E21)

- **PARA:** the never-trained evaluation question. **Primary.**
- **CUE:** E19's prefix cue.
- **Control facts:** PARA and CUE.
- **Calibration drift.**
- **New, reported, does not decide:** QC-NIGHT's PARA per relation, TRAINED − INIT. E19-R has no per-fact rows, so this is within-arm only. The predicted locus is job and car.

## 3. Verdict (E21's rules)

- **BETTER:** QC-NIGHT − E19-R on PARA ≥ +5 and > 2 × pooled std, CUE not lower by more than 5, control within ±10 on both, drift within ±0.05.
- **NO GAIN:** |Δ PARA| < 5.
- **WORSE:** Δ PARA ≤ −5.
- **INCONCLUSIVE:** otherwise.

**Predictions (now):**
- PARA +8 (about +35 against +26.7). BETTER is more likely than INCONCLUSIVE if the cue-coverage reading is right. If PARA moves less than 5, the gap is relation difficulty, not cue form.
- The gain concentrates on job and car.
- **CUE about +31** (about −3 against +34.4), inside the guard. The fact half stays the same size while its cue list grows from 46 to about 103, so the prefix cue gets about half its E19 share. If CUE falls by more than 5, BETTER is impossible by rule. That is intended: a fix that costs the cue is not a clean default.
- Control para may rise by a few points, because question-form training also teaches the answer format (E20 UNI's +11.1). That is why control is within ±10.

**If BETTER:** hand-written (or checked) question cues for every fact become the night's default, and FC-1's next registration uses them. **If not:** the job and car gap is relation difficulty, and the next step is a per-relation look at what the reader does with those questions.

## 4. Build and compute

- An arm in the E21 harness (`src/e21.rs`, `bin/e21_views`), behind a flag, reusing its leak rule, plan, keep and verdict code. Not in `bin/e18_dream`, and not in `bin/fc1_sessions`, which FC-1 is running.
- **CPU:** about 1 h per seed on 4 threads (as E21), under `supervise.sh`. It runs locally beside FC-1, which is on the GPU, or on bkk07's pct 977.

**Caveat to carry into the RESULT:** E19-R ran the GPU build and E22 runs on the CPU, as E21 did.

## RESULT (2026-11-04, 3 seeds, paired with E19-R): NO GAIN

| | PARA (never-trained question) | CUE | control (para / cue) | drift |
|---|---|---|---|---|
| E19-R | +26.7 | +34.4 | +5.6 / +2.2 | +0.0145 |
| QC-NIGHT (104 cues: E19's 46 + 58 question cues) | **+31.1** (std 2.7) | +27.8 (3.6) | +2.2 / +4.4 | +0.0156 ± 0.024 |

- **Δ PARA = +4.4** (pooled std 5.4): just under the +5 bar, so NO GAIN by rule. Per seed, PARA was 56.7 / 63.3 / 63.3 against E19-R's 63.3 / 50.0 / 56.7.
- **Δ CUE = −6.7.** This would also have blocked BETTER. The dilution was predicted (−3); the observed size is about twice that.
- Control and drift stayed within limits.
- **Per relation** (PARA TRAINED, 15 fact-seeds each; INIT equals NONE fact by fact):

  | relation | NONE | TRAINED | gain |
  |---|---|---|---|
  | cat | 3 | 12 | +60 |
  | job | 0 | 7 | +47 |
  | birthplace | 12 | 12 | 0 |
  | colour | 9 | 9 | 0 |
  | car | 0 | 3 | +20 |
  | allergy | 3 | 12 | +60 |

  The binary's printed per-relation line divided by 5 too many (a denominator bug, fixed after the run). The numbers in the table come from the per-fact strings in `stdout.txt` and do not affect the verdict.
- **Caveat:** E19-R ran the GPU build, this run the CPU one, as in E21.

**Reading:**
- **Job moved:** 0 → 7 of 15. It had never had a question cue, and E19-R has no per-relation rows to compare against, so this is within-arm only.
- **Car moved little:** 0 → 3 of 15, even with 5 of 5 question cues kept.
- **Birthplace and colour gained nothing:** the facts the reader didn't already know stayed wrong.
- Overall the effect is in the predicted direction (+4.4 against a predicted +8), but it is smaller than the bar, and it cost the cue.
- The FC-1 split (88% with a question cue vs 43% without) was mostly relation difficulty plus repetition, not cue form alone.
- Question cues are **not** made the night's default.
- What remains is car (a make-of-car question whose answer the reader rarely ranks first even after training), and whatever repetition across nights adds. FC-1 measures the latter.
