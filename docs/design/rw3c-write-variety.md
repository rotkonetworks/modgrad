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
