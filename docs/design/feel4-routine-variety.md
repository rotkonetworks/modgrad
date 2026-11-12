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
