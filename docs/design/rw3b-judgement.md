# RW-3b: the language model's own reading as the write policy's input (pre-registered 2026-11-12, before any code or run)

**Why.** RW-3 ([rw3-slots.md](rw3-slots.md)) passed, and its remaining error is unseen phrasing: the write policy's decision F1 is 0.92 on all events and about 0.63 on the held-out template, and PEOPLE exact is 70.1. The policy reaches zero training loss on three templates per event type; it learns the templates. RW-3's pre-registration named the next step for this case: give the policy the LM's own judgement of the event, which does not depend on having seen the template.

## The judgement feature

For each (event, named entity, attribute), one prompt to the frozen SmolLM2-360M and one number:

```
Sentence: {event}
Question: {question}
Answer:
```

| attribute | question |
|---|---|
| PEOPLE place | Does this sentence say where {name} is now? |
| PEOPLE manager | Does this sentence say who {name}'s manager is now? |
| INVENTORY location | Does this sentence say where the {item} is now? |

**j = log p(" Yes") − log p(" No")** for the next token. The wording is fixed here; nothing is selected.

## Arms (same units, questions and measure as RW-3)

| arm | write rule | trained on |
|---|---|---|
| J-ZERO | write iff j > 0 | nothing |
| J-CAL | logistic on j alone, per attribute (2 parameters each) | the log |
| SUP | RW-3's policy, unchanged (rerun in the same binary) | the log |
| **HYB-SUP** | RW-3's policy with j (z-scored) appended to its input | the log |
| HYB-RL | the same | the questions alone |
| RULE-ALL, RULE-FIRST, ORACLE | as RW-3 | — |

Everything else is RW-3's: the slots, the candidates, 200 Train units, 30 epochs, Adam lr 1e-3, seeds 0/1/2, Test seed 0, 120 units.

## Rules

- **Validity:** ORACLE exact = 100%, and the rerun SUP arm reproduces RW-3's pooled exact (86.6) within 1 point.
- **Primary:** PEOPLE exact, **HYB-SUP − SUP**, per PEOPLE episode (60), mean over 3 seeds, paired by unit.
  - **JUDGEMENT HELPS:** ≥ +8 points and > 2 × s.e.
  - **NO:** < +3 points.
  - **INCONCLUSIVE:** otherwise.
- **Secondary:** decision F1 on held-out-template events for every learned arm; J-ZERO and J-CAL alone (can the 360M read the event at all?); HYB-RL − HYB-SUP; PEOPLE by age.

## Predictions

| | PEOPLE exact | held-out-template F1 |
|---|---|---|
| SUP (RW-3, measured) | 70.1 | 0.60–0.68 |
| J-ZERO | 45 | 0.50 |
| J-CAL | 52 | 0.55 |
| HYB-SUP | 76 | 0.72 |
| HYB-RL | 75 | 0.70 |

- Primary about **+6 → INCONCLUSIVE**. The 360M's yes/no judgements are weak (its comment in `supersede.rs` says it "can't judge" updates; E26 found it cannot read a state list), so j is a noisy feature that helps at the margin.
- If J-ZERO is near the rules' level or below, the 360M does not read these events well enough, and the same test belongs on the 3B.

## If NO

The phrasing gap is then a matter of training variety, not features: train the policy on many more surface forms (generated paraphrases of each event type), which is cheap, before spending GPU on the 3B.

## RESULT (2026-11-12, Test seed 0, 120 units, 1,323 questions; `benchmarks/rw3b/summary.txt`, `decisions.txt`, `rows.jsonl`): **NO**

**Primary:** PEOPLE exact, HYB-SUP − SUP = **+1.1 points** (s.e. 0.2, 60 episodes; 71.2 against 70.1). Below +3: **NO**. Both validity checks hold (ORACLE 100%; the rerun SUP reproduces RW-3's 86.6 exactly).

| exact | PEOPLE | INVENTORY | pooled |
|---|---|---|---|
| RULE-FIRST | 55.1 | 100.0 | 79.9 |
| J-ZERO (the LM's yes/no alone) | 28.8 | 61.0 | 46.6 |
| J-CAL (calibrated on the log) | 27.7 | 100.0 | 67.6 |
| SUP (RW-3) | 70.1 | 100.0 | 86.6 |
| **HYB-SUP** (seeds 75.2 / 69.0 / 69.3 on PEOPLE) | 71.2 | 100.0 | 87.1 |
| HYB-RL | 69.3 | 100.0 | 86.2 |

- **The judgement carries almost no information on PEOPLE.** AUROC of j against the log: place 0.554 on Train and **0.451 on Test**; manager 0.564 and 0.563. The 360M's "Yes" − "No" score is nearly the same whoever is asked about.
- Decision F1 on held-out-template events: SUP 0.60–0.68, HYB-SUP 0.63–0.68, HYB-RL 0.60–0.64. No change.
- J-CAL reaches 100% on INVENTORY only because its fitted bias writes everything (weight 0.000), which is RULE-ALL.
- HYB-RL − HYB-SUP = −1.9 (s.e. 0.5).
- **Predictions:**

  | | predicted | measured | |
  |---|---|---|---|
  | J-ZERO PEOPLE | 45 | 28.8 | wrong, much worse |
  | J-CAL PEOPLE | 52 | 27.7 | wrong |
  | HYB-SUP PEOPLE | 76 | 71.2 | wrong, smaller gain |
  | held-out-template F1, HYB-SUP | 0.72 | 0.63–0.68 | wrong, unchanged |
  | primary | +6, INCONCLUSIVE | +1.1, NO | wrong; the feature is noise |

**Reading.** The SmolLM2-360M cannot say, by a yes/no question, whether a sentence changes where a named person is. This is the fourth place the 360M fails as a judge or reader of state (E26, ORACLE-SLOT, the supersession judge's own comment, and here). Its hidden states do carry the information (RW-3's policy reads them to F1 0.92 on seen phrasing); its verbal judgement does not.

**Next, as registered for NO:** the phrasing gap is a matter of training variety, not of this feature. Train the write policy on many more surface forms of each event type. The simulator has four templates per type; a generator with a few dozen paraphrases per type, held-out ones for test, is cheap and CPU-only. The same test on the 3B stays a GPU item for the user to schedule.
