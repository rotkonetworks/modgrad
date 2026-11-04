# E24: the episodic tier on FC-1's schedule (pre-registration)

Written 2026-11-04, **before any code or run**. Design only. Reasons: [memory-architecture.md](memory-architecture.md).

**Question.** On FC-1's exact facts, cohorts, days and tests, what does an append-only episodic store recalled into context give? It has no training and no rehearsal. The comparison is with the gradient-written bank (FC-1's rows), on recall, on the reworded question, on interference, and on cost to control facts and general text.

## 1. System (no gradient anywhere; the frozen SmolLM2-360M is the only model)

**Store:** `modgrad_memory::episode::EpisodeStore`, default `StoreConfig`, capacity 256.
- The `what` facet is the frozen model's mean hidden state over the statement's tokens after block 22, with `EncoderId { SmolLM2-360M, layer 22, Bf16, version 1 }`.
- The `where` facet is a constant vector: every episode is in the same place.
- **Payload:** the statement text, kept beside the store by `EpisodeId`. `Episode` has no payload field yet; if E24 is the reference, the field is added.

**Day d (FC-1's schedule, MASSED-like single write):**
1. Each fact of the cohort arriving on day d is stored once, with no rehearsal later.
2. On day 1, before any test, the store also receives the 30 untrained facts not used in FC-1 (`fact_set_large` items with i mod 15 in 10..15). These are distractor episodes, so recall chooses among up to 60. They are never tested.

**Test (FC-1's prompts):** the cue prompt and the reworded-question prompt, 4-way, for all 30 trained facts and the 30 control facts.
- The test cue's `what` facet uses the same encoder over the prompt.
- **ALWAYS** (primary): the `nearest` episode's statement is prepended as "{statement}\n" to the prompt; with an empty store, nothing is prepended.
- **GATED** (reported): prepend only on `recall` = `Hit` under the default `min_sim` and `min_margin`.
- Day 1's test runs before anything is stored (FC-1's test 1 is also pre-night), so test 1 equals NONE.

**Seeds** 0, 1, 2 give FC-1's cohort split (`fc1::cohorts`). Nothing else is random apart from the store's projection, which is seeded by `StoreConfig.seed`, fixed.

## 2. Metrics

- **Primary:** reworded-question recall over all 30 trained facts at **test 7**. Pre-registered comparisons:
  - against FC-1 STUDY-ALL (the bank with full rehearsal): **66.7** (per seed 66.7 / 70.0 / 63.3; cue 95.6);
  - against FC-1 MASSED (the bank without rehearsal): **54.4** (cue 57.8).
- **Also:**
  - cue recall at test 7;
  - **retrieval@1** (the nearest episode is the asked fact's) for cue and question prompts, per test;
  - **interference:** cohort A at tests 3 and 4 minus test 2, as FC-1;
  - **control:** TRAINED − NONE on control facts, limit ±10 as E19;
  - **drift:** calibration NLL with the nearest episode prepended (ALWAYS) or the gated read, minus NONE, limit ±0.05.

## 3. Verdict

- **REFERENCE HOLDS:** EPISODIC − STUDY-ALL on primary ≥ +10 and > 2 × pooled std, with control within ±10.
  - Drift is **reported separately** under ALWAYS and GATED, and decides the read rule: GATED is required if ALWAYS's drift exceeds ±0.05.
- **NO:** Δ < +10.
- **INCONCLUSIVE:** otherwise.

**Predictions (now):**
- Retrieval@1 is about 85% for the reworded question (mean pooling dilutes the name) and about 95% for the cue.
- PARA at test 7 is about 82 (0.85 × 93 + 0.15 × ~30), so +15 over STUDY-ALL: **REFERENCE HOLDS**. Cue is about 95.
- Interference is about −3: retrieval competition as B and C arrive.
- Control para is about +3 or worse, because a wrongly retrieved fact can supply a wrong value.
- Drift is +0.1 under ALWAYS (fails) and within limits under GATED.
- If retrieval@1 for the question is below 70%, the episodic tier's open problem is its key, and the next test is the key (e.g. entity-anchored or late-layer keys), not the write.

## 4. Build and compute

- `bin/e24_episodic`, reusing `fc1`'s facts, cohorts, prompts, `four_way_each` and `calib_nll` (prefix via `LmInputs.prefix`), and `EpisodeStore` unchanged.
- **Compute:** forward passes only, about 7 tests × (120 prompts + calibration) per seed, minutes on the CPU. Run on bkk07 or locally when no game is running.
- The verdict reads FC-1's `benchmarks/fc1_sessions/gpu/{study,massed}/seed*.json`.

## RESULT

(empty: not run)
