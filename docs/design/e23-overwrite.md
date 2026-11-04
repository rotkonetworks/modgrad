# E23: what overwrites an unrehearsed cohort? (pre-registration)

Written 2026-11-04, **before any code or run**. Design only.

**Why.** FC-1's MASSED arm (fc1-sessions.md RESULT) wrote cohort A on night 1 to a cue recall of 96.7%. Cohort A was not trained again. The night cohort B was written, A fell to 40.0 and stayed there; B likewise fell 93.3 → 33.3 when C was written.

Three parts of that night can each erase A:
1. **Read drift:** the read adapter keeps training (lr 5e-4) on B's items.
2. **Dense bank writes:** Adam normalises each element, so every one of the 64 rows that receives any gradient moves on B's night.
3. **The replay half:** it trains the bank towards the unwritten model's output on filler text. With no B at all, that could already pull A's rows away.

A projection scheme (OGD/GPM, null-space writes) addresses only 2. This test separates 1 and 2, using an oracle allocation, before any such scheme is built.

## 1. Arms (FC-1's MASSED schedule, cues, seeds and harness unchanged; 3 seeds, paired)

| Arm | Read | Bank step on night d |
|---|---|---|
| **MASSED** | trained every night | all 64 rows. **Reused from FC-1** (`benchmarks/fc1_sessions/gpu/massed/seed*.json`), not re-run |
| **FREEZE** | trained on night 1 only, frozen after | all 64 rows |
| **PARTITION** | as FREEZE | only the rows of the cohort arriving that night: A rows 0–20, B 21–41, C 42–63. Rows outside get no step, and their Adam moments are not updated. Replay items are masked the same way (the whole step is masked) |

- PARTITION is the **oracle for "writes do not collide"**: allocation is fixed by hand, not learned.
- **If A survives under PARTITION**, dense writes are the cause, and a learned allocation (OGD, null-space) is worth building as E24.
- **If A still falls**, then A's rows and the read were bit-for-bit unchanged after night 1. The only remaining cause is **competition at read time**: B's newly written rows draw attention away from A's on A's cues. No projection of writes fixes that. The next step is then the read (e.g. sharper or keyed attention), not a new write rule.
- **Not included: an OGD arm.** It is the soft version of PARTITION and should not run before the oracle says it can help.

## 2. Metrics

- **Primary:** cue recall at **test 7** of the **unrehearsed cohorts A and B** (10 facts each, pooled to 20 per seed). FC-1's MASSED values are A 40.0 and B 33.3.
- **Reported:**
  - the same for the reworded question;
  - each cohort's recall at its arrival test (tests 2, 3, 4), since PARTITION gives a cohort 21 rows instead of 64;
  - cohort C at test 7;
  - control facts and drift each day, as FC-1.

## 3. Verdict (E19's rule, per arm against MASSED, paired by seed)

- **PROTECTS:** Δ (arm − MASSED) on primary ≥ +10 and > 2 × pooled std, and drift within ±0.05 at test 7.
- **NO:** Δ < +10.
- **INCONCLUSIVE:** otherwise.

The table of outcomes:

| FREEZE | PARTITION | reading |
|---|---|---|
| PROTECTS | PROTECTS | the read's drift alone is the overwrite; freezing it is the fix |
| NO | PROTECTS | dense bank writes; build a learned non-colliding write |
| NO | NO | read-time competition between rows (A's rows and the read are untouched under PARTITION) |
| PROTECTS | NO | not expected (PARTITION includes FREEZE); a bug, or capacity loss from 21 rows |

**Predictions (now):**
- **FREEZE:** primary about 50, +13 over MASSED's ~37, likely INCONCLUSIVE or narrow PROTECTS. The read is a small part of the damage.
- **PARTITION:** primary about 80, +43, **PROTECTS**.
- Arrival recall under PARTITION about 85: somewhat below MASSED's 93–97, from the fewer rows.

## 4. Pre-check (before the run; recorded as an amendment)

From FC-1's final MASSED checkpoints (`benchmarks/fc1_sessions/gpu/ckpt/massed/seed*.bin`, after night 6):
- ‖read − ad0‖ / ‖ad0‖;
- the per-row bank movement ‖bank_i − bank0_i‖, summarised by quartiles.

These are only totals over all nights. The checkpoint keeps the last state only, so they cannot split night 1 from nights 2–3. They are recorded to show whether the read moved at all.

## 5. Build and compute

- **`fc1.rs`:** a night variant (frozen read; bank step masked to a row range) behind a new `run_seed_with`. `run_seed` is unchanged, so FC-1 and E21/E22 are untouched.
- **`bin/e23_overwrite`:** arms `freeze` and `partition`, plus a `--precheck` mode and the verdict against FC-1's MASSED json.
- **Compute:** 3,600 updates per seed. On bkk07 pct 977 (CPU, 4 threads, about 2 s/update), 2 arms × 3 seeds in parallel take about 2 h. It runs under the watchdog with `JOBS=e23_overwrite`.
- **Caveat:** FC-1's MASSED ran the GPU build, E23 runs the CPU build. FREEZE's night 1 is MASSED's night 1 exactly (same items, rng and steps), so its test-2 cohort A recall against FC-1's shows the size of the device difference. PARTITION's night 1 already differs (A gets 21 rows).

## Amendment: pre-check numbers (2026-11-04, before the run; `e23_overwrite --precheck` on bkk07, FC-1's final MASSED checkpoints after 6 nights)

| seed | read ‖Δ‖/‖ad0‖ | bank row ‖Δ_i‖/‖b0_i‖: min / q1 / median / q3 / max |
|---|---|---|
| 0 | 0.282 | 0.36 / 0.68 / 0.80 / 0.90 / 2.16 |
| 1 | 0.285 | 0.31 / 0.65 / 0.74 / 0.87 / 1.83 |
| 2 | 0.284 | 0.39 / 0.64 / 0.77 / 1.01 / 1.65 |

- The read moved by about 28% of its initial norm in total.
- **Every** one of the 64 bank rows moved by at least 31% of its own norm (median about 77%): MASSED's writes are dense, as §0 supposed.
- These are totals over all nights. They do not say which night moved what.
- Predictions are unchanged.

## RESULT (2026-11-04, bkk07 CPU, 3 seeds, paired with FC-1's MASSED; `benchmarks/e23_overwrite/verdict.txt`): FREEZE NO, PARTITION NO → read-time competition

| arm | primary: cue A+B at test 7 | Δ vs MASSED (pooled std) | verdict | reworded A+B Δ (reported) | drift test 7 |
|---|---|---|---|---|---|
| MASSED (FC-1) | 36.7 | | | | +0.030 |
| FREEZE | 35.0 | −1.7 (10.2) | **NO** | +0.0 | +0.046 |
| PARTITION | 45.0 | +8.3 (10.8) | **NO** | +10.0 (9.8) | +0.048 |

**Per cohort, cue** (arrival → test 7):
- FREEZE: A 96.7 → 33.3, B 96.7 → 36.7, C 96.7 → 96.7.
- PARTITION: A 96.7 → 46.7, B 93.3 → 43.3, C 93.3 → 93.3.

**Device check:** FREEZE's cohort A at arrival is 96.7, the same as FC-1's GPU MASSED (night 1 is identical training).

**Reading** (§3 table, row NO / NO):
- **Read drift is not the cause.** Freezing the read after night 1 changed nothing (−1.7).
- **Write allocation is not the cause either.** Under PARTITION, cohort A's 21 rows and the read are **bit-for-bit unchanged** after night 1, and A still falls from 96.7 to 46.7 the night B's rows are written.
- **What remains is competition at read time.** Rows written to answer B's cues also answer A's cues, because the soft-attention read weighs every row for every query. A non-colliding write cannot fix that, so OGD and null-space bank writes are ruled out as the fix.
- This is the third property of memory-architecture.md, measured directly: a slot memory read by soft attention, with rows trained to steer the output, has no addressing. The +8.3 under PARTITION (inconclusive in size) is all that dense writes contribute.
- **Predictions:**
  - FREEZE: +13 predicted, −1.7 measured. Wrong.
  - PARTITION: +43 predicted, PROTECTS, against +8.3, NO. Wrong in kind: I expected the write, and it is the read.
- **Consequence:** the episodic tier with a key-addressed read (E24) is the direct test of the alternative. In E24, a stored episode changes another episode's recall only by out-scoring it at retrieval, and that is measured as retrieval@1.
