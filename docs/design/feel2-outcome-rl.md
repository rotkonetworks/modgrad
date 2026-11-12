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
