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

## RESULT

(empty: not run)
