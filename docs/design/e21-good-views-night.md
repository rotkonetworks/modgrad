# E21: good views in the night (pre-registration)

Written 2026-11-03, **before any code or run**. Design only.

**Why.** The night writes facts (E19: cue +34.4, never-trained question +26.7), but every version today left the reworded question at about 57%. E20's dreams lifted the cue (+41.1) without moving the paraphrase, and taught the answer format generally (control +11.1).

The JEPA paper (Balestriero & LeCun, arXiv 2610.39302) predicts this:
- a target built from **one observation** of a fact (one statement) is a bad view, so the memory keeps the wording;
- **several observations of the same fact** (good views) leave only the fact in common.

E19's teacher sees exactly one statement per fact. This is the smallest change that gives it good views. It runs on the recipe that already works, not from scratch (JG-0 tests the from-scratch version).

## 1. The change (E19-R otherwise identical: 600 updates × 8, read trained, replay, latent + KL, 3 seeds, paired)

**Wordings: 6 per relation,** hand-written, each stating the fact once, value included.
- **W0** is E19's statement.
- **W1–W4** are training wordings.
- **W5** is held out and is never seen in any arm.

| relation | W1 | W2 | W3 | W4 | W5 (held out) |
|---|---|---|---|---|---|
| cat | "{P} has a cat called {X}." | "The cat that lives with {P} goes by {X}." | "{X} is {P}'s cat." | "{P} calls the family cat {X}." | "{P}'s cat answers to {X}." |
| job | "{P} is employed as a {X}." | "By trade, {P} is a {X}." | "{P}'s job: {X}." | "{P} has worked as a {X} for years." | "{P} trained to be a {X}." |
| birthplace | "{P} comes from {X}." | "{X} is where {P} was born." | "{P}'s birthplace is {X}." | "{P} was born and raised in {X}." | "{P} first saw the light of day in {X}." |
| colour | "{P}'s top colour is {X}." | "Of all colours, {P} prefers {X}." | "{X} is {P}'s favourite colour." | "Ask {P} for a favourite colour and you will hear {X}." | "{P} always picks {X} over any other colour." |
| car | "{P} is behind the wheel of a {X}." | "{P} drives around in a {X} these days." | "The {X} parked outside belongs to {P}." | "{P} gets around in a {X}." | "{P} bought a {X} last year." |
| allergy | "{P} breaks out in hives after eating {X}." | "{P} can't eat {X}." | "{P} has an allergy to {X}." | "{P} reacts badly to {X}." | "{P} must stay away from {X}." |

**Unit tests:**
- every wording renders the person and the value exactly once;
- no wording shares a content word (length ≥ 4, stems compared: "name" = "named") with the evaluation question, except words also in E19's statement. The first draft broke this rule six times ("makes … ill", "living", "name"/"named", "likes", "owns"/"car", "city"), all fixed before commit;
- W5 is absent from every training pool.

**Arm GV-NIGHT:**
- Each training cue item's **teacher** reads one wording drawn uniformly from W0–W4. The context is "{wording}\n", in place of E19's "{statement}\n".
- The **cues** are E19's prefix and question cues, plus the prefix cue of each W1–W4, each kept only if the teacher check passes (E19's anchor rule).
- Item counts are allotted so the 1 : 1 fact : replay ratio and the 600 × 8 budget are E19's.

**Arm E19-R:** reused from E20 (same seeds and harness), not re-run.

## 2. Metrics (E19's)

- **PARA:** the never-trained evaluation question. **Primary.**
- **CUE:** E19's prefix cue.
- **CUE-W5:** the prefix of the held-out wording W5, never seen in training. New: transfer to an unseen phrasing of the statement.
- **Control facts:** PARA and CUE.
- **Calibration drift.**

## 3. Verdict

- **BETTER:** GV-NIGHT − E19-R on PARA ≥ +5 and > 2 × pooled std, CUE not lower by more than 5, control within ±10 on both, drift within ±0.05.
- **NO GAIN:** |Δ PARA| < 5.
- **WORSE:** Δ PARA ≤ −5.
- **INCONCLUSIVE:** otherwise.

CUE-W5 is reported and does not decide.

**Predictions (now):**
- PARA +4 (about +31 against +26.7), so INCONCLUSIVE more likely than BETTER. One night may be too little to separate the fact from five wordings.
- CUE-W5 better than E19-R by about +8: unseen statement phrasings benefit most directly.
- Control within ±10.

If BETTER, good views become the night's default and enter FC-1's next registration. If not, the wording gap needs something other than more views of the statement, e.g. question-form training views.

## 4. Build and compute

- An arm `E21_ARM=gv` in a **copy** of the night harness (not `e18_dream`, which E20 is still running), or behind a flag once E20 ends.
- CPU ≈ 2.0 s/update on 4 threads (FC-1 smoke). 3 seeds ≈ 1 h each on bkk07 or the local CPU.

## Amendments after the build (2026-11-03, before the registered run; only a 20-update smoke run has executed)

1. **Teacher draw:** each cue's teacher is drawn uniformly **among the W0–W4 wordings that pass the anchor check for that cue**, fixed per cue by a seed-independent RNG.
   - E19's 46 cues always pass under W0, so all are kept, exactly E19's cue set, with varied teachers where another wording also passes.
   - Prefix cues of W1–W4 are added when at least one wording passes for them.
   - **E19-origin cues are exactly E19's 46** (those passing under W0). Four E19 question cues fail under W0 but pass under another wording; they are dropped, so GV-NIGHT gets no extra question-form practice, the form closest to PARA, beyond E19's.
   - The literal reading ("draw, then keep if it passes") dropped 8 of E19's cues and left 2 facts without any cue. That would handicap GV-NIGHT on CUE for reasons unrelated to good views.
2. **Content-word rule:** a function-word list (what, which, does, from, with, that, this, have, will, where, when, there, over) is excluded. "From" in birthplace W1 is a function word, not leakage.
   - Stems shorter than 4 letters ("own", "car") escape the length ≥ 4 rule. Those were removed by hand in the wordings and are kept out by review, not by the test.
3. **A "prefix cue of a wording"** is the text before `{X}`. Wordings that open with the value (cat W3, birthplace W2, colour W3, car W3) give no prefix cue but still serve as teachers.
4. **CUE-W5** is reported as GV-NIGHT's own TRAINED − INIT. E19-R never measured it, so the "+8 over E19-R" prediction cannot be checked under this registration. CUE-W5 decides nothing, as registered.

## RESULT (2026-11-04, 3 seeds, paired with E19-R): NO GAIN

| | PARA (never-trained question) | CUE | control (para / cue) | drift |
|---|---|---|---|---|
| E19-R | +26.7 | +34.4 | +5.6 / +2.2 | +0.0145 |
| GV-NIGHT (5 wordings) | +24.4 (std 4.9) | +34.4 (3.6) | +7.8 / +3.3 | +0.0354 ± 0.020 |

- **Δ PARA = −2.2** (pooled std 6.8): NO GAIN. Per seed, PARA 60.0 / 56.7 / 46.7 against E19-R's 63.3 / 50.0 / 56.7.
- **CUE unchanged.** CUE-W5 (held-out wording, within-arm only) +21.1: the memory transfers to an unseen *statement* phrasing, but no better to the *question* form than E19.
- **Drift** stayed within ±0.05, at about twice E19-R's.
- **Caveat:** E19-R ran the GPU build and this run the CPU one. The reference rows matched exactly, but the training arithmetic is not bit-identical across devices.

**Reading.** Varying the statement's wording (the teacher's view) does not move recall of a differently-phrased *question*. The gap is between statement form and question form, not between statement wordings, and good views of statements don't bridge it. My prediction (+4, inconclusive) was in the right direction for "no clean gain", but the sign was wrong.

**Next idea, not registered:** views that differ in *form* (statement vs question vs dialogue), or question-form teacher targets. That is a new registration.

