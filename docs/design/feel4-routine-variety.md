# FEEL-4: the same retention policies after training on many wordings (pre-registered 2026-11-12, before any code or run)

FEEL-3 ([feel3-online-retention.md](feel3-online-retention.md)) ended with the felt-event score capped at 0.71 by one thing: the outcome probe's tag threshold, fitted on Train where every wording is familiar, falsely tags 12% of Test events written in the held-out template. VAR-1 showed the same wall falls to more training wordings in the binding task. FEEL-4 applies that here and changes nothing else.

## What changes

`routine.rs` gets **training-only** wordings, used only at a variety level:

| piece | FEEL-1..3 (level 0) | level 1 |
|---|---|---|
| event templates | 3 | 12 |
| positive outcome clauses | 3 | 10 |
| negative outcome clauses | 3 | 10 |

- Rules for the new wordings (unit-tested): each slot ({D}, {S}, {P}, {T}) exactly once in an event template, with varied slot order and at least three templates that, like the held-out one, are not a full sentence with a verb; none equals a held-out wording or shares a run of 3 consecutive words with it (slots excluded, case-folded); the first sentence of an event still ends at its first full stop and no template contains another full stop; clauses are one sentence starting with a space; positive and negative clauses share no content word that decides the valence wrongly (no negated forms such as "not bad").
- **Test is byte-identical** to FEEL-1..3 (same 60 episodes, same text, same questions); its caches are reused. Train is 40 new episodes (seed 1) rendered at level 1: the same worlds as before in different words, so a new LM pass over Train only.
- Everything downstream is retrained on the new Train exactly as before: LAT-GV encoder, OUT-PROBE, VAL-J median, HAND-PROBE's statistics, RL-PROBE (FEEL-2's procedure), RL-ONLINE (FEEL-3's procedure, three seeds).

## Arms

RECENT · SYM · ORACLE (unchanged, must reproduce) · HAND-PROBE, RL-PROBE, RL-ONLINE at level 1. The level-0 numbers are FEEL-3's recorded ones.

## Rules

- **Validity:** ALL 100%, ORACLE at K = 12 ≥ 95%; RECENT, SYM, ORACLE equal FEEL-3's table.
- **Primary:** the combined score averaged over K ∈ {4, 8, 12}, RL-ONLINE at level 1 − RL-ONLINE at level 0 (FEEL-3's rows), paired per unit. **VARIETY FIXES THE TAG** if ≥ +3 points and > 2 s.e.; **NO** if < +1 point; else INCONCLUSIVE.
- **Secondary:** the false-tag rate on Test no-outcome events (level 0: 11.9%) and on held-out-template events alone; FELT at each K; LAT-GV's AUROC on held-out-template events (level 0: 0.713) and overall (0.862); the spread of θ across the three CEM seeds; RL-ONLINE − SYM at K = 8 (level 0: −11.1).

## Predictions

| | level 0 (measured) | level 1 |
|---|---|---|
| false-tag rate, Test no-outcome events | 11.9% | 3% |
| LAT-GV AUROC, held-out template | 0.713 | 0.80 |
| RL-ONLINE FELT, mean over K | 0.713 | 0.80 |
| RL-ONLINE PAST-STATE, mean over K | 0.923 | 0.925 |
| RL-ONLINE combined, mean over K | 0.818 | 0.86 |

- Primary about +4.5 → **VARIETY FIXES THE TAG**. About 60%.
- The way it fails: the held-out event template ("{S} of day {D} — {P}: {T}.") is a fragment, unlike most sentences one would write, and twelve templates may not surround it; then the false-tag rate stays near 10% and the result is NO, which would say that the probe needs calibration from a few examples of the new wording, not more variety.
- θ's spread across seeds stays wide if Train remains perfectly separable; that is expected and harmless if the false-tag rate falls.

## RESULT (2026-11-12): VARIETY FIXES THE TAG (+12.8 ± 0.8); the reward-trained online policy now beats the symbolic and oracle hand rules

Registered run; `benchmarks/feel4/{summary.txt, signals.txt, rows.jsonl}`. Validity: ALL 100%, ORACLE at K = 12 96.9%; RECENT, SYM, ORACLE (and ALL, SCHEMA-ONLY) identical to FEEL-3 on all 27,610 per-question entries.

| combined, mean over K ∈ {4, 8, 12} | level 0 (FEEL-3) | **level 1** | predicted |
|---|---|---|---|
| RECENT | 0.743 | 0.743 | |
| HAND-PROBE | 0.704 | 0.765 | |
| RL-PROBE (fixed at arrival) | 0.805 | 0.882 | |
| **RL-ONLINE** | 0.818 | **0.946** | 0.86 |
| SYM | 0.891 | 0.891 | |
| ORACLE | 0.896 | 0.896 | |

- **Primary:** RL-ONLINE level 1 − level 0 = **+12.8 points** (s.e. 0.8) → **VARIETY FIXES THE TAG**. Predicted +4.5.
- **The tag:** false-tag rate on Test no-outcome events 11.9% → **0.0%**, and 0.0% on the held-out template alone, at every seed's θ (−0.24, 1.76, 1.45) and at θ = 0; miss rate 0.0%. Predicted 3%. θ still is not pinned by Train, and no longer needs to be: the margin is wide.
- **Felt events:** RL-ONLINE 0.959 / 0.962 / 0.955 at K = 4 / 8 / 12 (level 0: 0.72 / 0.71 / 0.71; predicted mean 0.80). Past state 0.934 mean (+1.1).
- **Surprise in the row space also gained:** LAT-GV's AUROC against deviation 0.862 → 0.904 overall and **0.713 → 0.898 on the held-out template**. Predicted 0.80.

**Against the hand rules.** RL-ONLINE is above SYM and ORACLE at every budget on the combined score (K = 8: +2.4 ± 0.5 over SYM; K = 4: 0.917 against 0.763). Those arms have exact signals and a fixed-at-arrival rule; they are not an upper bound on policies, and the result shows it: with 4 slots, a rule cannot hold seven exceptions and the latest good and bad event, and the learned policy chooses to protect the latter (FELT 0.96 against ORACLE's 0.65) while matching them on the past state from K = 8 up. The true ceiling here is ALL (1.000).

**Ordering of what mattered** (combined, mean over K): hand gains 0.765 → reward-trained gains 0.882 → reward-trained drop-at-overflow 0.946. With the tag fixed, FEEL-3's change is worth +6.4, not the +1.3 it measured when the tag was broken. FEEL-3's INCONCLUSIVE was the tag, as diagnosed.

**Caveats.**
- Train reward (0.857) is lower than Test (0.946). The Train episodes now use 20 clauses and 12 templates and the Test episodes 8 and 4, so Train is the harder distribution for the valence reading; I have not broken down which Train wordings cost it. The Test numbers are the registered ones.
- One world, one simulator; the questions (latest felt event, uniform past state) are what the reward optimised, and the same kinds are asked at Test.
- FEEL-1's label-free outcome signal (VAL-ABS) is still broken (LAT-GV + OUT FELT 0.23); what works is the Train-labelled probe.

**What it settles for the design.** An episodic store with a budget, where (i) surprise is distance in a per-row good-view latent space, (ii) outcome is read from the hidden state, and (iii) what to keep is decided at overflow by a policy trained on answer reward, keeps both the exceptions and the felt events, and beats hand rules given exact signals. Each of the three needed training wordings broad enough to cover the test's.

**What follows.**
1. The retroactive window (the last untested row of memory-review.md §4.3), in a world where the lead-up to a felt event is what a later question asks.
2. Join the lines: this retention policy on the state_track stream with RW-3's slots and EP-1's chains, where the write decision, not only retention, is learned.
3. Outcome as a reward the agent receives, in place of the Train-labelled probe.
