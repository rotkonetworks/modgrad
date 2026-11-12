# FEEL-2: a working outcome signal, and RL on what to keep (pre-registered 2026-11-12, before any code or run)

FEEL-1 ([feel1-surprise.md](feel1-surprise.md)) showed retention by surprise (+5.2 on the past state) and failed on the felt events (0.21 against RECENT's 0.66), because the 360M cannot say whether a sentence states an outcome. With exact outcome detection the same rule scores 0.93. FEEL-2 fixes the signal and then lets reward set the gains.

Same world (ROUTINE), same episodes (40 Train seed 1, 60 Test seed 0), same schema, budget and questions as FEEL-1. FEEL-1's caches (`benchmarks/feel1/base_{train,test}.bin`) are reused; its LAT-GV encoder is retrained with the same seed and settings (its AUROC must reproduce: 0.862).

## Part A: outcome presence from the hidden state

- **OUT-PROBE:** a logistic regression on the frozen LM's hidden state after block 22 at the **last token of the whole event text** (FEEL-1's latent stops at the first full stop, so a new LM pass is needed), z-scored with Train statistics, L2 1e-3, trained on the 8,640 Train events against the simulator's "has an outcome". Train episodes contain only the training clauses; Test contains the held-out ones.
- This uses a label, which FEEL-1's arousal did not. The label stands for what an agent would have: whether something good or bad followed. It is a Train-only label, as RW-3's SUP policy used the change log.
- Valence tag: sign of VAL-J against its Train median (FEEL-1 measured 0.999).
- **HAND-PROBE arm:** A = z(LAT-GV) + z(OUT-PROBE logit); FELT tag gate = probe probability > 0.5.

## Part B: RL on retention

- **Policy:** an event's keep-score, fixed when it arrives, is linear in five features: z(LAT-GV), z(OUT-PROBE logit), probe probability × 1[negative], probe probability × 1[positive], and the step index / 36. Top K by score are kept (ties to the more recent).
- **Reward:** on Train episodes, the mean of PAST-STATE accuracy and FELT accuracy at K = 8, with questions generated as in FEEL-1 (Train question seed distinct from Test's). No log label enters; only whether the answers were right.
- **Optimiser:** cross-entropy method over the five weights (population 64, elite 16, 40 generations, initial mean = HAND-PROBE's weights (1, 1, 0, 0, 0), initial s.d. 1), three seeds. Top-K is not differentiable and the policy has five numbers, so direct search on the reward is the plain choice. The seed with the highest Train reward is reported as RL; all three are listed.
- **RL-PROBE arm:** that policy, evaluated on Test.

## Arms at K ∈ {4, 8, 12}

RECENT · LAT-GV + OUT (FEEL-1's, recomputed) · HAND-PROBE · RL-PROBE · SYM · ORACLE.

## Rules

- **Validity:** as FEEL-1 (ALL 100%, ORACLE at K = 12 ≥ 95%), and LAT-GV's AUROC within 0.02 of FEEL-1's 0.862.
- **Primary A (outcome fixed):** FELT accuracy at K = 8, HAND-PROBE − RECENT, paired per unit: **FIXED** if ≥ +10 points and > 2 s.e., and HAND-PROBE's PAST-STATE accuracy is at least RECENT's + 3 points. **NO** if FELT < RECENT + 3 points. Otherwise INCONCLUSIVE.
- **Primary B (RL):** the combined score (mean of PAST-STATE and FELT accuracy, K = 8) on Test, RL-PROBE − HAND-PROBE, paired per unit: **RL IMPROVES RETENTION** if ≥ +2 points and > 2 s.e.; **NO** if < +1 point; else INCONCLUSIVE.
- **Secondary:** OUT-PROBE's AUROC against "has an outcome", overall and on held-out-clause events; the learned weights; RL-PROBE against SYM (the ceiling: 0.936 / 0.927); K = 4 and 12 with the K = 8 policy.

## Predictions

| K = 8 | PAST-STATE | FELT | combined |
|---|---|---|---|
| RECENT | 0.862 | 0.655 | 0.759 |
| LAT-GV + OUT (FEEL-1) | 0.914 | 0.214 | 0.564 |
| HAND-PROBE | 0.905 | 0.80 | 0.85 |
| RL-PROBE | 0.905 | 0.88 | 0.89 |
| SYM | 0.936 | 0.927 | 0.932 |

- OUT-PROBE AUROC 0.98 overall and 0.93 on held-out clauses: an added sentence is easy to see in the hidden state. The held-out clause is the risk, as held-out wording has been in every test this week.
- Primary A: **FIXED** (about +15 on FELT). Primary B: about +4 → **RL IMPROVES RETENTION**; the lever I expect it to find is recency among felt events (only the latest good and bad event is ever asked, so an older felt event is worth less than a hand rule gives it). About 60% for B.
- If B is NO, the hand gains were already near what five weights can do, and RL's place is the write decision (RW-3), not retention.

## RESULT (2026-11-12): A is NO (the probe sees outcomes perfectly, yet the hand rule still loses the felt events); B is RL IMPROVES RETENTION (+12.5 ± 1.0)

Registered run. Files: `benchmarks/feel2/{summary.txt, signals.txt, rows.jsonl, rl_log.jsonl}`.

**Validity:** ALL 100%, ORACLE at K = 12 96.9%; LAT-GV AUROC 0.862 (FEEL-1: 0.862); RECENT, LAT-GV + OUT, SYM and ORACLE reproduce FEEL-1's numbers exactly → valid.

| K = 8 | PAST-STATE | FELT | combined | predicted (PAST / FELT) |
|---|---|---|---|---|
| RECENT | 0.862 | 0.655 | 0.758 | |
| LAT-GV + OUT (FEEL-1) | 0.914 | 0.214 | 0.564 | |
| HAND-PROBE | 0.916 | 0.499 | 0.708 | 0.905 / 0.80 |
| **RL-PROBE** | 0.894 | **0.770** | **0.832** | 0.905 / 0.88 |
| SYM | 0.936 | 0.927 | 0.931 | |

- **Primary A:** FELT, HAND-PROBE − RECENT = **−15.6 points** (s.e. 2.3) → **NO**. (Its past-state guard holds: +5.4.) Predicted about +15.
- **Primary B:** combined, RL-PROBE − HAND-PROBE = **+12.5 points** (s.e. 1.0) → **RL IMPROVES RETENTION**. Predicted about +4.
- Against the stronger baseline, not registered as a rule: RL-PROBE − RECENT on the combined score is +7.4 (s.e. 1.0). RL is the first learned arm to beat RECENT on both questions at K = 8 (past +3.2, felt +11.5). It is still 9.9 below SYM.

**Why A failed although the signal is fixed.**
- OUT-PROBE's AUROC against "has an outcome" is 1.000 on Test, and 1.000 on held-out clauses (predicted 0.98 / 0.93). Outcome presence is linearly readable from the hidden state; the 360M's verbal answer was the only thing wrong in FEEL-1.
- The hand rule is what loses the felt events. A person has about 9 outcome events and 7 deviations for 8 places. SYM's scores are integers, so its ties fall to the more recent event and the latest good and bad events survive. HAND-PROBE's scores are continuous, so among outcome events the most *surprising* survive, not the latest. FELT is 0.51 even where the gold event uses a seen clause, so this is not a wording effect.
- A second, smaller fault: at the fixed gate p > 0.5 the probe tags 14.2% of Test no-outcome events as felt (0% miss on true ones). Ranking is perfect; the threshold moved on the held-out event template. The phrasing wall again, in the calibration this time.
- My prediction (0.80) missed the first point entirely: I treated detection as the whole problem.

**What RL found.** Three seeds agree (Train reward 0.884 / 0.883 / 0.882, from 0.714 for the hand weights):

| seed | surprise | outcome | × negative | × positive | recency |
|---|---|---|---|---|---|
| 0 (reported) | 1.06 | 1.61 | −0.18 | 0.44 | **2.83** |
| 1 | 1.06 | 1.33 | 0.14 | 0.51 | 1.72 |
| 2 | 0.60 | 0.77 | 0.46 | 0.64 | 2.12 |

- The lever is recency, as predicted, and it is large: reward alone discovered that an old felt event is worth less than a new one, which no hand gain of mine encoded.
- The price is 2.2 points of past state against the hand rule (0.894 against 0.916).
- **The policy is tied to its budget.** Trained at K = 8, it is +16.1 over the hand rule at K = 4 and only +1.7 at K = 12, where it is below RECENT (0.831 against 0.842). A retention policy has to see the budget, or be trained per budget.
- Caveat: the probe, the encoder and the weights all trained on the same 40 episodes. The Test gain (+12.5) is close to the Train gain (+17.0), so the weights transfer, with some loss.

**What follows.**
1. The gap to SYM (9.9 points) is mostly FELT (0.770 against 0.927). Two causes are visible: fixed-at-arrival scores cannot demote an old felt event when a newer one arrives, and the tag gate's threshold. So next: retention decided when the budget overflows (the policy sees the incoming event and what is kept, and picks what to drop), trained by the same reward; and the gate threshold as a sixth learned number.
2. The budget as a policy input.
3. Then the retroactive window.
