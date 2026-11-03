# E20: dreaming as unified training (pre-registration)

Written 2026-11-02, **before any code or run**. Design only: it stops for review.

Source: Song, Zhang, Tajwar et al., *Training Foundation Models with a Single Algorithm*, arXiv 2610.40564 (29 Oct 2026).
- Pretraining, SFT and MaxRL are all weighted maximum likelihood on one evolving data mixture.
- Mixing earlier data into RL retains capabilities better than staged training, and better than a KL penalty toward the base model (their §5.1.3, App. E).
- MaxRL fits the model's own **success-conditioned** generations: correct samples get weight 1/p̂ and wrong ones 0, so hard prompts weigh more.

SDK primitives: `modgrad-training` `weighted_mle`, `rl_weights`, `mixture` (714e05a). The asynchronous generator/trainer loop is being added to the same crate.

## 0. What a night is today, and what changes

**E19** (ctm-lm.md §11, `bin/e18_dream` with `E18_TRAIN_READ=1`), the first night past night-0's bar:
- SmolLM2-360M bf16, frozen. A 64-row bank is read after block 22 by a trained `MemoryAdapter` read.
- 600 steps × 8 items, two sources mixed 1:1:
  - **(S1) teacher cues:** prefix cues and self-written questions about each fact, kept only if the teacher's argmax is the fact's last anchor. Target: the teacher's latent state and next-token distribution (latent MSE × 3 + KL).
  - **(S2) replay:** filler sentences with the teacher reading the same text and no fact, so the memory stays silent off-cue.
- Result: cue +34.4, never-trained paraphrase question +26.7, control +3.3 / +5.6, drift +0.015 (3 seeds).

**In the paper's terms:**
- **S2 is the paper's static replay**, with a soft target.
- **S1's KL term is likelihood fitting to the teacher's distribution.** Forward KL is cross-entropy to soft targets minus a constant, so it is the paper's static SFT source. S1's latent term is not a likelihood. It stays a separately weighted term: a stated departure from "one loss".
- **What E19 lacks is the paper's RL source:** the memory's own recall attempts, kept when right.

**New source (D), dreams.** A generator takes a snapshot of the current bank and read. For each trained fact it:
- takes one of that fact's training cues (S1's cue set, never the evaluation question);
- samples N = 8 continuations from the **student** (frozen LM + bank + read, no fact text in context), temperature 1.0, up to 6 tokens;
- gives reward r = 1 if the fact's last anchor appears as a whole word in the continuation, else 0. The anchor is the same one S1's cue check uses. "First content word" would mis-score "A: The violin." Anchors are distinct values within a relation, so false positives need the model to name another fact's value;
- weights by MaxRL (`rl_weights::maxrl_weights`): A = 1/p̂ on correct samples, 0 on wrong ones, and no update at all when p̂ = 0;
- trains on the weighted NLL of the sampled tokens under the student, gradient into bank and read only.

**Why this could help:**
- The night reinforces recall the memory can already produce from a cue, in the memory's own words.
- 1/p̂ concentrates effort on facts that are recalled only sometimes.

**Why it could hurt:**
- It reinforces only what the memory already says, which can narrow it: the paper's coverage/accuracy trade-off.
- Answer tokens chosen by the student may differ from the teacher's.

## 1. Arms (3 seeds, paired: the same facts, cues, initial bank, data order, generation RNG)

All arms make 600 updates × 8 items, with E19's optimiser, read training and evaluation. Items per update are allotted by `MixtureSampler` (cumulative rounding).

| Arm | Mixture over the 600 updates | Tests |
|---|---|---|
| **E19-R** | S1 : S2 = 1 : 1 (E19 exactly) | E19 reproduces. It is the reference for everything below. |
| **UNI** | D at a constant 25% of items; S1 : S2 = 1 : 1 in the rest | The paper's unified training: static and own-generated data together throughout. |
| **STAGED** | updates 1–450 as E19-R, then 451–600 D only | The paper's staged baseline, at the same update count and the same total number of D items as UNI. |

**What is matched and what is not:**
- Matched: updates and items per update.
- Not matched: compute. D costs N sampled continuations per item. The count of generated tokens is reported (the paper reports compute too).
- The dream generator runs in the SDK loop's **synchronous mode**, bit-reproducible per seed, for every registered number. The asynchronous mode (generator on a published snapshot, publish every k = 4 updates) runs once per seed as an engineering check. Its numbers are reported; they do not decide anything.

## 2. Metrics (E19's, unchanged)

- **Recall with memory and no text:** 4-way recall on the trained cue (CUE) and on the never-trained evaluation question (PARA), TRAINED − INIT.
- **Control facts** (untrained): the same.
- **Drift:** mean calibration NLL with the bank minus the base model's.
- **Dream log per 50 updates:** mean p̂ over trained facts, the fraction of facts with p̂ = 0, and the distinct correct continuations per fact (a coverage proxy: the paper's pass@k concern).

## 3. Verdict

**Gate:**
- E19-R must reproduce E19 within 2 pooled std on CUE and PARA, and must pass E19's own bar (CUE ≥ +30, PARA ≥ +15, control within ±10, drift within ±0.05).
- If E19-R fails, the result is VOID: the base night does not reproduce, so nothing is compared.

**Primary, UNI vs E19-R on PARA** (the transfer we care about):
- **BETTER:** UNI − E19-R ≥ +5 points and > 2 × pooled std. CUE not lower by more than 5. Control within ±10. Drift within ±0.05.
- **NO GAIN:** |UNI − E19-R| < 5.
- **WORSE:** UNI − E19-R ≤ −5.
- **INCONCLUSIVE:** otherwise.

**Secondary, UNI vs STAGED** (the paper's retention claim):
- Drift and control at the end, reported.
- The paper predicts STAGED drifts more, because its last 150 updates have no replay.
- Reported only; no verdict.

**Predictions, written now:**

| | CUE | PARA | drift |
|---|---|---|---|
| E19-R | ≈ +34 | ≈ +27 | ≈ +0.015 |
| UNI | ≈ +36 | ≈ +29 | ≈ +0.02 |
| STAGED | ≈ +36 | ≈ +27 | ≈ +0.05 |

- I expect NO GAIN on the primary more likely than BETTER. D reinforces cue-form answers, and PARA asks in a form D never trains.
- I expect STAGED to drift more than UNI.
- I expect p̂ to start near E19's trained cue level and the p̂ = 0 fraction to fall over the night.

## 4. What must be built

- **SDK (`modgrad-training`, in progress):** the generator/buffer/trainer loop, task-neutral, with sync and async modes and staleness logging.
- **`modgrad-lm-memory`:**
  - sampling from the student with the bank in place (`FrozenLm` with an adapter `LmInputs`);
  - the weighted token-NLL gradient into bank and read: the existing KL backward with a one-hot weighted target in place of the teacher distribution. **Gradcheck required.**
- **Bench:** `bin/e20_dream_unified`, built on E18's harness, which stays unchanged so E19-R is the same code path. Arms are selected by `E20_ARM=e19r|uni|staged`.

**Compute and safety:**
- The RX 7600M as E19 ran.
- Any HIP path syncs per training step: unsynced rocBLAS calls crashed Xorg on 2026-04-25.
- Generation and training share the one GPU, so asynchrony buys nothing here, which is why sync mode is registered.
- Every unit test is CPU (`MODGRAD_BACKEND=cpu`).

## 5. If BETTER / if not

- **BETTER:** dreams become part of the default night, and the same source is used in JG-1's consolidation.
- **Otherwise:** written up. D is kept only as a measurement (p̂ per fact is a cheap, oracle-free readout of what the memory can recall).

## Build notes (2026-11-02, before any registered run; only a 3-update smoke test has run)

- **Where the arms live:** `bin/e18_dream`, behind `E20_ARM=uni|staged`, not a new binary. With `E20_ARM` unset (or `e19r`), every line of E19's path runs as before: the same rng calls in the same order. Static picks are drawn into a list before the step, and `student_grads` uses no rng. That guarantees E19-R is E19's code better than a copy would.
- **Dream RNG:** dreams use their own RNG (`5000 + seed`), so the static stream is not shifted by how many samples a dream takes.
- **Item loss of a dream:** (1/N) Σᵢ Aᵢ · (mean-token NLL of completion i). This is the MaxRL estimator with a token-mean per completion. With MaxRL weights it equals the mean NLL over the correct completions, on the same per-item scale as a static item's mean-over-cue-rows loss. The batch is the mean over the 8 items, as in E19.
- **The async mode is not run under this registration.** `gen_loop`'s generated source allots by loss-bearing *tokens* (the paper's semantics), while E20 registers item fractions. Registered arms generate inline each update (sync). The async loop, in `modgrad_training::gen_loop`, is tested on its own (8ffb515). Using it for a night needs the fractions restated in tokens, which belongs in a new registration.
- **Allotment:** `MixtureSampler` with every source's mean set to 1 item, B = 8. UNI is exactly 3 S1 + 3 S2 + 2 D per update. STAGED is 4 + 4 + 0 for updates 1–450, then 0 + 0 + 8.

## RESULT

**Gate: E19-R reproduces E19 (2026-11-03, 3 seeds).**
- CUE +34.4 (pooled std 2.7), PARA +26.7 (4.7): identical to E19's +34.4 / +26.7.
- Control +5.6 / +2.2. Drift +0.0145 ± 0.0164.
- Passes E19's own bar (WRITES AND TRANSFERS; SPECIFIC).
- Per seed: PARA 63.3 / 50.0 / 56.7, CUE 70.0 / 70.0 / 63.3.
- The gate holds; UNI and STAGED are compared against these rows.

**Compute, correcting my estimate.** I told the user about 3 hours for all of E20. With dreams the cost is ≈ 23 s/update (vs 1.07 s for E19-R): each dream samples 8 completions token by token with a full recompute per token. UNI takes ≈ 4 h per seed. STAGED's dream-only last quarter will be slower still. The whole run is about a day on the GPU. Early dreams succeed rarely (mean p̂ 0.005 at update 50; 24 of 28 facts at p̂ = 0), as expected before the night has written anything.

**UNI vs E19-R, primary verdict (2026-11-03, 3 seeds each): NO GAIN.**

| | PARA (never-trained question) | CUE | control (para / cue) | drift |
|---|---|---|---|---|
| E19-R | +26.7 (std 4.7) | +34.4 (2.7) | +5.6 / +2.2 | +0.0145 |
| UNI (dreams 25%) | +26.7 (0.0) | **+41.1** (2.7) | **+11.1** / +4.4 | +0.0258 ± 0.046 |

- **Primary: UNI − E19-R on PARA = 0.0 → NO GAIN** (|Δ| < 5), as predicted ("NO GAIN more likely than BETTER").
- **The cue rose +6.7.** The dreams practise cue-form recall and that form improves; the never-trained question form does not.
- **Specificity weakened.** Control facts rose +11.1 on the paraphrase question, past E19's ±10 SPECIFIC line, and the harness prints TEMPLATE PRIOR. Dreams teach the answer *format* generally, not just the facts dreamed about.
- **Drift is within ±0.05 on the mean,** but seed 1 alone was +0.079.
- **Dream dynamics:** recall success on the student's own attempts rose from ≈ 0.5% (update 50) to ≈ 0.22–0.30 by update 600, with 5 of 28 facts never recalled at the end of seed 0.

**UNI vs STAGED, the secondary (the paper's retention claim) (2026-11-04, 3 seeds):**

| | PARA | CUE | control (para / cue) | drift |
|---|---|---|---|---|
| UNI (dreams 25% throughout, replay kept) | +26.7 | +41.1 | +11.1 / +4.4 | **+0.026** |
| STAGED (E19 for 450 updates, then dreams only) | +27.8 | +30.0 | −2.2 / +0.0 | **+0.642 ± 0.054** |

- **STAGED wrecks general text:** drift +0.59 to +0.70 nats on every seed, 13× the ±0.05 limit, while UNI stays within it. The last 150 dream-only updates (no replay, no teacher items) undo the night's protection, and latent error rises (0.73 → 1.33).
- **STAGED's cue gain is the lowest of the three nights** (+30.0), and by E19's own bar it is DOESN'T WRITE (cue < 30 needed > 30).
- This is the unified-training paper's retention result, reproduced in our night: **mix the old data in throughout, or the model forgets** (here, general language). My prediction (STAGED drifts more) held; the size (0.05 predicted, 0.64 measured) was far larger.

**E20 overall:**
- **Primary: NO GAIN.** Dreams don't improve the never-trained paraphrase.
- **Dreams improve the practised cue form and teach the answer format generally** (control +11.1).
- **Dreams without replay damage the model badly.**
- **Kept:** the dream success rate p̂ as a diagnostic. Dreams are **not** made a default part of the night.
