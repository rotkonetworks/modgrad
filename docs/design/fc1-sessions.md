# FC-1: does memory grow across sessions, with correction and spacing? (pre-registration)

Written 2026-11-03, **before any code or run**. Design only.

**Why.** Every memory result so far is one night (E19: cue +34, reworded question +27, 30 facts). People memorise over many sessions:
- each retrieval strengthens the trace;
- being corrected after failing teaches more than re-reading (the testing effect, errorful generation);
- spaced practice beats massed practice at equal total effort.

The two-tier design (ctm-lm.md §9) assumes repeated day/night cycles, but nothing has measured whether memory **grows, holds or decays** across them. Two current gaps motivate this:
- E20's dreams give **no update** to a fact the memory gets wrong in every attempt (5 of 28 at the end of seed 0);
- every fact gets the same effort whether known or not.

## 1. Setup (E19's harness, unchanged parts named)

- **Model, memory and read:** E19 as reproduced in E20 (SmolLM2-360M bf16 frozen; 64-row bank read after block 22; trained read; latent + KL distillation; replay). The night is E19-R's 600 updates × 8 items.
- **Facts:** E19's 30 trained facts are split into 3 cohorts of 10, introduced on days 1, 2 and 3. The 30 control facts stay untrained throughout.

**A session ("day") for each cohort present:**
1. **Test:** memory-only 4-way recall on every introduced fact, on the cue and on a reworded question. This is the retrieval attempt.
2. **Feedback** (arm-dependent, §2): the correct statement is shown for some facts.
3. **Night:** the night trains on the facts that day's arm selects, with the same night budget in every arm.

**Schedule:** 6 days. Cohort A arrives day 1, B day 2, C day 3. Days 4–6 introduce nothing new: they are practice and test only. **Day 7 is a test only**, with no night before it beyond day 6's, to measure retention.

## 2. Arms (the same total night updates in every arm, 3 seeds, paired)

| Arm | What the night trains on each day |
|---|---|
| **STUDY-ALL** | Every introduced fact, equally (E19 repeated nightly) |
| **CORRECT** | Only the facts failed in that day's test, each with its correct statement shown at feedback; the budget is spread over the failures |
| **CORRECT+KEEP** | Failures get 2× weight; facts passed today get 1×, so known facts are maintained |
| **MASSED** | All of a cohort's practice on the day it arrives, then nothing for it. The same total per-fact budget as STUDY-ALL, front-loaded: the spacing control |

All arms keep E19's replay, so off-cue silence and drift protection stay identical.

## 3. Metrics

- **Learning curve:** per cohort, cue and reworded recall after each night (days 1–6).
- **Retention:** day 7 recall per cohort, against its best day.
- **Sessions to criterion:** nights until a fact is recalled on 2 consecutive days.
- **Interference:** cohort A's recall on days 2–3, the nights when B and C are added, against day 1.
- **Specificity and drift each day:** control facts and calibration NLL, as E19.

## 4. Verdict (computed on day 7, 3 seeds, pooled std as E19)

- **Grows:** STUDY-ALL day-7 cue recall on cohort A beats its day-1 value by ≥ 10 points.
- **Correction helps:** CORRECT or CORRECT+KEEP beats STUDY-ALL on day-7 reworded recall by ≥ 5 points (> 2 × pooled std), with control and drift within E19's limits.
- **Spacing helps:** STUDY-ALL beats MASSED on day-7 recall by ≥ 5 points.
- **Interference:** reported. A drop of more than 10 points in cohort A when B and C arrive is flagged as overwriting.

Otherwise each claim is NO or INCONCLUSIVE, by E19's rules.

**Predictions (now):**
- Grows: yes, about +10 to +15. Repeated nights strengthen; a bank of 64 rows holds 30 facts.
- Correction helps: weakly, about +3 to +6, more likely INCONCLUSIVE than a clean YES.
- CORRECT alone risks forgetting known facts, which is the reason CORRECT+KEEP exists.
- Spacing helps: yes, about +5. MASSED's cohorts decay over days 4–7.
- Interference: about −5 on cohort A.

## 5. Build and compute

- A session driver around `bin/e18_dream`'s night: test → feedback → night, carrying the bank and read between days, with checkpoints after every night so a game pause loses nothing.
- **Compute:** about 6 nights × 600 updates × 4 arms × 3 seeds ≈ 72 nights. At E19's 1.07 s/update that is about 13 h on the local GPU, under the supervisor.
- Runs after E20 frees the GPU.

## Amendments after the build (2026-11-03, before any registered run; only a 20-step smoke run has executed)

1. **Budget: equal per week in every arm.** STUDY-ALL, CORRECT and CORRECT+KEEP also get 600 updates every night. MASSED is cramming: each cohort's whole week share goes on its arrival night (1,700 / 1,100 / 800 updates on nights 1–3, 0 on nights 4–6, 3,600 in total). §1's "same night budget in every arm" is relaxed for MASSED alone; a fixed nightly budget would make it not massed.
2. **The build's readings, accepted:**
   - "equally" is per cue item, as E19 draws;
   - E19's random half fact / half replay per batch is kept;
   - the cohort split is fixed by seed and shared across arms, so arms stay paired;
   - "failed" = missed on the cue or the reworded question;
   - all 30 facts are tested every day (unintroduced cohorts give a baseline);
   - "after night d" = the test on day d+1. Grows compares test 7 with test 2;
   - interference = cohort A at tests 3–4 vs test 2;
   - criterion = cue and question both pass on 2 consecutive days;
   - retention = last test minus the best earlier post-night test;
   - spacing is reported on both cue and reworded recall;
   - every claim uses E19's rule (≥ threshold and > 2 × pooled std = YES; ≥ threshold only = INCONCLUSIVE).
3. **"Feedback shows the correct statement"** = the failed fact's statement-teacher cue items are in that night's material: what a fact's training material is in E19.
4. **Watch:** the smoke run's drift was +0.084 after 20 updates of CORRECT+KEEP (E19's limit, ±0.05, is judged after a full night). It is reported per night in the run.
5. **Compute:** CPU ≈ 2.0 s/update on 4 threads (GPU 1.07). The run may go to bkk07's CPUs after the CMM gate, leaving the user's GPU free.

## RESULT (2026-11-04, 4 arms × 3 seeds, local GPU, `benchmarks/fc1_sessions/gpu/verdict.txt`)

| claim (§4) | measured | verdict | prediction |
|---|---|---|---|
| **Grows** (STUDY-ALL cohort A cue, test 7 − test 2) | −6.7 (std 4.1) | **NO** | +10 to +15 |
| **Correction helps**: CORRECT − STUDY-ALL, para, test 7 | −15.6 (std 2.7) | **NO** (worse) | +3 to +6, inconclusive |
| **Correction helps**: CORRECT+KEEP − STUDY-ALL, para, test 7 | −3.3 (std 3.3) | **NO** | as above |
| **Spacing helps**: STUDY-ALL − MASSED, cue / para, test 7 | +37.8 (6.9) / +12.2 (3.6) | **YES** on both | +5 |
| **Interference**: STUDY-ALL cohort A cue, test 3 − test 2 | −10.0 | reported | −5 |

The printed "OVERWRITING" flag on STUDY-ALL's −10.0 is a float artefact: the code tests `g < −0.10`. The spec flags drops of *more than* 10, so it is not flagged.

**Curves (STUDY-ALL, mean of 3 seeds, test days 1–7):**

| cohort | cue | para |
|---|---|---|
| A | 26.7 → 100 → 90 → 90 → 90 → 93.3 → 93.3 | 26.7 → 73.3 → 66.7 → 63.3 → 73.3 → 73.3 → 70.0 |
| B | arrives night 2; 93.3 by day 7 | 60.0 by day 7 |
| C | arrives night 3; 100 by day 7 | 70.0 by day 7 |

- Drift reached +0.037 by day 7 (limit ±0.05).
- Controls stayed within ±8.

**Reading:**
1. **One night already saturates the cue.** Cohort A is at 100% after its first night, so "grows" had no room. The registered comparison (test 7 vs test 2) was the wrong one for a memory that saturates in one night. Against test 1 (before any night) the gain is +66.7, but that is not the registered claim. The reworded question plateaus at about 60–73% whatever the number of nights: **repetition does not close the statement→question gap.** That makes four failures to close it (E20, E21, E22, FC-1).
2. **The bank overwrites old facts when only new ones are trained.**
   - Under MASSED, cohort A falls from 96.7 to 40.0 on the cue the first night it is not trained, while B is written (interference −56.7), and stays there.
   - Under CORRECT, facts passed today get no practice, are overwritten, fail, are retrained, and so on. The curves oscillate (A cue 93 → 47 → 77 → 53 → 87 → 70), with day-7 retention −23 to −33.
   - CORRECT+KEEP (known facts kept at 1×) is stable, but no better than training everything equally.
3. **"Spacing helps" is really "rehearsal protects".** MASSED does not lose to STUDY-ALL through spacing in the psychological sense (equal repetitions spread out). It loses because its old cohorts get no training while new facts are written into the same 64 rows. The YES is real by the registered rule, but the mechanism is interference, not a spacing benefit.

**Consequences:**
- A fact must keep being rehearsed while new facts are written into the bank. A cohort that is not rehearsed loses about 57 points of cue recall in one night. This is the two-tier design's consolidation problem, measured directly: the fast bank cannot serve as a long-term store without replaying what it already holds.
- Correction-only practice is harmful.
- The next memory step is not more views or more nights for the question gap. Two concrete directions:
  - a write that does not overwrite (e.g. the null-space write that passed S1, project_learned_stage), measured as cohort A's interference under MASSED;
  - a different read for the question form.
