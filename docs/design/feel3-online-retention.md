# FEEL-3: retention decided when the budget overflows, trained by reward (pre-registered 2026-11-12, before any code or run)

FEEL-2 ([feel2-outcome-rl.md](feel2-outcome-rl.md)) left two faults in the reward-trained retention policy: an event's score is fixed when it arrives, so a new felt event cannot demote an older one (FELT 0.770 against SYM's 0.927), and a policy trained at K = 8 falls below RECENT at K = 12. FEEL-3 changes the decision, not the signals.

Same world, episodes, schema, questions, encoder and OUT-PROBE as FEEL-2 (caches of FEEL-1 and FEEL-2 are read; LAT-GV must reproduce 0.862).

## The policy (RL-ONLINE)

Each person's chain holds at most K entries. When an event arrives it is added; if the chain then holds K + 1, **the entry with the lowest score is dropped**, with scores computed at that moment over all K + 1 entries (the new one included). Nothing from the future enters.

Score of an entry = w · f + ((K − 8) / 8) · u · f, with f its seven features at decision time:

1. z(LAT-GV) (its surprise when it arrived)
2. z(OUT-PROBE logit)
3. tagged negative (0/1)
4. tagged positive (0/1)
5. age: (current step − its step) / 36
6. it is the latest negative-tagged entry in the chain (0/1)
7. it is the latest positive-tagged entry in the chain (0/1)

A tag is: probe logit > θ, with valence from VAL-J against its Train median. θ is learned. So 15 numbers: w (7), u (7), θ.

- **Reward:** on the 40 Train episodes, the mean over K ∈ {4, 8, 12} of the combined score (mean of PAST-STATE and FELT accuracy), Train question seed as FEEL-2.
- **Optimiser:** cross-entropy method, population 128, elite 24, 60 generations, three seeds; initial mean w = (1, 1, 0, 0, −1, 0, 0), u = 0, θ = 0; initial s.d. 1 (θ's s.d. in logit units: 5). The seed with the highest Train reward is reported.

## Arms, at K ∈ {4, 8, 12}

RECENT · HAND-PROBE · RL-PROBE (FEEL-2's fixed-at-arrival policy, retrained by FEEL-2's procedure at K = 8; must reproduce its Test numbers) · **RL-ONLINE** · SYM · ORACLE.

## Rules

- **Validity:** FEEL-2's (ALL 100%, ORACLE at K = 12 ≥ 95%, LAT-GV AUROC within 0.02 of 0.862), and RECENT / HAND-PROBE / RL-PROBE reproduce FEEL-2's table.
- **Primary:** the combined score averaged over K ∈ {4, 8, 12} on Test, RL-ONLINE − RL-PROBE, paired per unit. **ONLINE DROP HELPS** if ≥ +3 points and > 2 s.e.; **NO** if < +1 point; else INCONCLUSIVE.
- **Secondary:** RL-ONLINE − RECENT at K = 12 (the budget fault: must be > 0); RL-ONLINE − SYM at K = 8 (the remaining gap; FEEL-2's was −9.9); FELT and PAST-STATE separately; the learned weights and θ; false-tag rate on Test no-outcome events at the learned θ (FEEL-2: 14.2% at θ = 0).

## Predictions

| combined | K = 4 | K = 8 | K = 12 | mean |
|---|---|---|---|---|
| RECENT (measured) | 0.630 | 0.758 | 0.842 | 0.743 |
| RL-PROBE (measured) | 0.753 | 0.832 | 0.831 | 0.805 |
| RL-ONLINE | 0.77 | 0.88 | 0.93 | 0.86 |
| SYM (measured) | 0.763 | 0.931 | 0.978 | 0.891 |

- Primary about +5.5 → **ONLINE DROP HELPS**. About 65%.
- The "latest tagged" features should carry most of it: FELT at K = 8 about 0.87 (from 0.770), with PAST-STATE back to about 0.90.
- θ moves up from 0 and the false-tag rate falls below 5%, unless the Train episodes (which have no held-out template) give no reason to move it; that is the likeliest way this prediction fails.
- The largest gain should be at K = 12 (about +10), where FEEL-2's policy was mis-scaled.
