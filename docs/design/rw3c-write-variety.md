# RW-3c: the write policy after training on many wordings (pre-registered 2026-11-12, before any code or run)

RW-3 ([rw3-slots.md](rw3-slots.md)) learned which slots an event overwrites and scored 86.6 pooled, with PEOPLE at 70.1 (INVENTORY 100) and write decisions on held-out-template events at F1 0.60–0.68. RW-3b showed the 360M's verbal judgement does not help. VAR-1 and FEEL-4 showed the same wall fall to more training wordings. RW-3c applies that to the write policy and changes nothing else.

## What changes

`state_track.rs` gets **training-only** wordings for every PEOPLE and INVENTORY event type (changes of each attribute, and the distractor / mention-only event types), used only at a variety level:

- level 1: at least **four times** the level-0 number of training wordings for each event type (for an event type with n training templates, 3n or more extras).
- Rules (unit-tested): each slot of the event type exactly once; no extra equals a held-out wording or shares a run of 3 consecutive words with a held-out wording of the same event type (slots excluded, case-folded); the surface cues `slots.rs` uses to mark held-out-template events ("->", leading "Log:", leading "Org change:") never occur in an extra; an extra for a non-changing event type must not assert a change, and the reverse; the order of entities in multi-entity events varies across extras (RW-3's RULE-FIRST gained from first-mention position).
- **Test units are byte-identical** to RW-3's (E27/E28's units, seed 0); the level-0 Train split is byte-identical too. Level-1 Train units are the same worlds (same change log and questions) in other words.

## Arms

RW-3's, retrained at level 1 with RW-3's settings (100 Train episodes, 30 epochs, three seeds): **SUP** and **RL**. RULE-ALL, RULE-FIRST and ORACLE are recomputed and must equal RW-3's. Level-0 numbers are RW-3's recorded ones.

## Rules

- **Validity:** ORACLE 100%; RULE-ALL and RULE-FIRST equal RW-3's per-question rows.
- **Primary:** SUP exact on PEOPLE questions, level 1 − level 0 (RW-3's rows), paired per PEOPLE unit, mean of three seeds. **VARIETY CARRIES THE WRITE POLICY** if ≥ +8 points and > 2 s.e. (RW-3b's bar); **NO** if < +3; else INCONCLUSIVE.
- **Secondary:** the same for RL; write-decision precision / recall / F1 against the log on held-out-template events (level 0: F1 0.60–0.68) and on all events; PEOPLE by age bin; INVENTORY stays 100; RL − SUP.

## Predictions

| | level 0 (measured) | level 1 |
|---|---|---|
| SUP, PEOPLE exact | 70.1 | 83 |
| RL, PEOPLE exact | 68.8 | 81 |
| SUP decision F1, held-out-template events | 0.60–0.68 | 0.85 |
| pooled exact (SUP) | 86.6 | 92 |

- Primary about +13 → **VARIETY CARRIES THE WRITE POLICY**. About 65%.
- The way it fails: the PEOPLE held-out templates differ from training in form (log-style "A -> B" lines), and paraphrases of sentences may not cover a change of register. HEBB-1's writer read input embeddings; this policy reads contextual hidden states, which should cover more.
- RL stays within 2 points of SUP, as in RW-3.

## What follows

- **Carries →** the three pieces are in place on one stream: write policy (this), chains (EP-1), retention (FEEL-4). They are joined on state_track with a budget, and the sparse pair-state write replaces the given entity list.
- **NO →** the held-out forms need a few examples of the new register (few-shot calibration at deployment), measured as a curve: accuracy against the number of labelled events in the new form.

## RESULT (2026-11-12): VARIETY CARRIES THE WRITE POLICY (PEOPLE +13.9 ± 1.5; pooled 86.6 → 92.7)

Registered run (level 1: 12 training wordings per event type, 9 new; Test byte-identical); `benchmarks/rw3c/{summary.txt, rows.jsonl, decisions.txt}`. Validity: ORACLE 100%; RULE-ALL and RULE-FIRST per-question rows identical to RW-3's (0 differing).

| exact | level 0 (RW-3) | **level 1** | predicted |
|---|---|---|---|
| SUP, PEOPLE | 70.1 | **83.8** (84.7 / 84.5 / 82.3) | 83 |
| RL, PEOPLE | 68.8 | **83.3** (83.3 / 84.1 / 82.5) | 81 |
| SUP, pooled | 86.6 | 92.7 | 92 |
| RL, pooled | 86.0 | 92.5 | |
| INVENTORY (both) | 100.0 | 100.0 | 100 |
| SUP decision F1, held-out-template events | 0.638 | 0.867 | 0.85 |
| RL decision F1, held-out-template events | 0.620 | 0.857 | |
| K7-RECENCY-2 (the best read rule, E28) | 42.0 pooled | | |

- **Primary:** SUP on PEOPLE, level 1 − level 0 = **+13.9 points** (s.e. 1.5, 60 units) → **VARIETY CARRIES THE WRITE POLICY**. RL: +14.7 (s.e. 1.5).
- The gain is even across ages of the asked fact (+9.7 to +15.0); the oldest bin (3+ chunks since the key last changed) is now 81.0, where the best read rule scored 9.6 and RULE-FIRST 27.1.
- On held-out-template events precision rose 0.74 → 0.94 and recall 0.56 → 0.80: the remaining error is missed writes on the log-style lines, not false writes.
- **RL − SUP = −0.5** (s.e. 0.5): the policy trained on answers alone, with no change log, equals the one trained on the log. That was −0.7 at level 0.
- All four predictions landed within 2.5 points; the first set today to do so, on the third application of the same remedy.

**Caveat.** The held-out wordings are still a different register (log lines) and cost 13 points of F1 against all events (0.867 against 0.968). The entity list and the slot structure are given, as in RW-3.

**What it settles.** With VAR-1 and FEEL-4: in three separate mechanisms (binding, retention tag, write decision) the failure on unseen wording was the narrowness of the training generator, and four times the wordings removed most of it. The pieces now stand on the state-tracking stream at: write policy 92.7 exact for "what is true now" (RW-3c), chains for "what was true then" (EP-1, 76.5 at level 0), and on ROUTINE a reward-trained retention policy (FEEL-4).

**What follows.**
1. EP-1's chains re-scored with the level-1 write policy (its PEOPLE past-state score, 57.4, was limited by the same write decisions).
2. The join: slots + chains + budgeted retention on one stream, every decision trained by answer reward.
3. The sparse pair-state write in place of the given entity list.
