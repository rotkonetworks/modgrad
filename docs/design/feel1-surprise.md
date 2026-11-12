# FEEL-1: feeling-gated episodic retention (pre-registered 2026-11-12, before any code or run)

Steps 3 and 4 of the path agreed on 2026-11-12 ([memory-review.md](memory-review.md) §4.3). RW-3 and EP-1 give the indexing: state per entity, and a chain of episodes per slot. FEEL-1 adds what makes the chain an *emotional* memory: each episode gets an arousal computed after the fact, and under a budget the arousal decides what is kept.

**The functional claim being tested** (from how people do it): a mind does not keep everything. It keeps a schema of what usually happens, and it keeps the episodes that departed from the schema or that mattered. What usually happens can be rebuilt from the schema; the exceptions cannot. So under a fixed budget, keeping the surprising and the felt episodes should preserve more of the past than keeping the recent ones. The questions are uniform over the past, so nothing in the measure favours surprising events.

## World: ROUTINE (new simulator, `routine.rs` in the bench crate)

- 6 people, 6 places, 12 days × 3 times of day (morning, afternoon, evening) = 36 steps. At every step every person has exactly one event: 216 events per episode, in step order (people in a seeded random order within a step).
- **Routine:** per episode, each person has one usual place for each time of day (sampled uniformly, repeats allowed).
- **Deviation:** at each step, with probability 0.2 the person is at a uniformly random *other* place.
- **Outcome:** independently, with probability 0.25 the event carries an outcome clause, positive or negative with equal probability.
- **Text.** Deviations use the same templates as routine events, so surprise cannot be read from phrasing.
  - Event templates (three train, the fourth held out): "On day {D} in the {S}, {P} was at {T}." / "Day {D}, {S}: {P} went to {T}." / "{P} spent the {S} of day {D} at {T}." / held out: "{S} of day {D} — {P}: {T}."
  - Positive clauses: " It went really well." / " That turned out great." / " A lovely time." / held out: " Things could not have gone better."
  - Negative clauses: " It went badly." / " That was a miserable time." / " Everything went wrong." / held out: " It was a disaster from start to finish."
  - Train episodes use only the training templates and clauses; Test episodes use all four of each, uniformly.
- Train: 100 episodes (seed 1). Test: 60 episodes (seed 0).

## Memory

- **Slots and chains (given, as RW-3 and EP-1):** one slot per person; every event is written to its person's chain with its step. The write is trivial here on purpose: FEEL-1 isolates retention.
- **Schema (semantic memory):** for each (person, time of day), the count of each place over every event seen so far, updated online. It is not budgeted and is the same in every arm. Its answer for a (person, time of day) is the most frequent place.
- **Budget:** each person's chain keeps at most **K** of its 36 entries. K ∈ {4, 8, 12}.
- **Answering "where was P on day D in the S":** the kept entry for that step if there is one, else the schema's answer.

## Arousal signals (computed per event at the time it arrives; no future information)

| signal | definition |
|---|---|
| ORACLE | 1 if the simulator marks the event a deviation or it has an outcome |
| SYM | 1 if the event's place differs from the schema's current answer for (P, time of day) (0 while the schema has no count for that cell); plus 1 if the text contains an outcome clause (string match) |
| LAT-RAW | cosine distance between the event's latent and the mean latent of P's earlier events at the same time of day (0 if none yet). The latent is the frozen SmolLM2-360M hidden state after block 22 at the last token of the event's first sentence (up to its first full stop, so an outcome clause is not in it), z-scored with Train statistics |
| **LAT-GV** | the same distance in a learned **row space**: an encoder (MLP 960 → 256 → 64) trained with LeJEPA (`modgrad_ctm::cmm::lejepa`: invariance + λ·SIGReg, λ = 0.02) on Train episodes. The views of one row are different renderings of the same (person, place): 2 global views, other templates, days and times. This is the per-row good-view objective: the row latent keeps who is where and drops the wording |
| LM-SURP | the event text's mean per-token surprisal under the frozen LM with no context (the signal our earlier tiering test found worse than uniform) |
| OUT-J | the LM's reading of the outcome: j = log p(" Yes") − log p(" No") after "Sentence: {event}\nQuestion: Does this sentence say how it went?\nAnswer:" |
| VAL-J | its sign: the same with "Question: Did it go well?" |

**The learned arousal** used by the primary arm: A = z(LAT-GV) + z(OUT-J), each z-scored with Train statistics. No label enters it.

## Retention arms (same schema, same budget; only what is kept differs)

RECENT (the last K) · RANDOM · LM-SURP · LAT-RAW + OUT-J · **LAT-GV + OUT-J** · SYM · ORACLE.
Each keeps the K entries of highest arousal, ties to the more recent. Arousal is fixed when the event arrives.

## Questions (reader-free)

- **PAST-STATE:** 30 per unit, uniform over (person, day, time of day). Correct if the answer is the true place.
- **FELT:** for each person with at least one negative-outcome event: "the last time it went badly for P" → the latest such event. An arm answers with its latest kept entry tagged negative (the tag is the true valence in ORACLE and SYM, and OUT-J > 0 and VAL-J < 0 in the learned arms). Correct if it is the gold event. The same for positive.
- Also reported with no memory at all: SCHEMA-ONLY (K = 0) and ALL (K = 36).

## Rules

- **Validity:** ALL scores 100% on PAST-STATE, and ORACLE at K = 12 scores at least 95%.
- **Primary:** PAST-STATE accuracy at **K = 8**, **(LAT-GV + OUT-J) − RECENT**, per unit, paired.
  - **FEELING-GATED RETENTION HELPS:** ≥ +5 points and > 2 × s.e.
  - **NO:** < +2 points.
  - **INCONCLUSIVE:** otherwise.
- **Secondary:**
  - AUROC of each signal against the simulator's deviation flag, overall and on held-out-template events; AUROC of OUT-J against "has an outcome" and of VAL-J against valence.
  - LAT-GV against LAT-RAW (does the good-view row space matter?) and against LM-SURP.
  - The trade: PAST-STATE accuracy on outcome events that follow the routine against those kept by RECENT (what the outcome term costs), and FELT accuracy per arm.
  - K = 4 and K = 12.

## Predictions

| PAST-STATE, K = 8 | accuracy |
|---|---|
| SCHEMA-ONLY | 0.78 |
| RECENT | 0.83 |
| RANDOM | 0.83 |
| LM-SURP | 0.83 |
| LAT-RAW + OUT-J | 0.86 |
| **LAT-GV + OUT-J** | **0.90** |
| SYM | 0.93 |
| ORACLE | 0.95 |
| ALL | 1.00 |

- Each person deviates about 7 times in 36 steps; K = 8 can hold them all if they are found, but the outcome term spends part of the budget on routine events that went well or badly, so even ORACLE is below 1.
- AUROC against deviation: SYM 0.97, LAT-GV 0.85, LAT-RAW 0.70, LM-SURP 0.55. Overall the same; on the held-out template LAT-GV falls to 0.75 and LAT-RAW to 0.60.
- OUT-J AUROC 0.90, VAL-J 0.90: sentiment is easy for a language model, unlike the indirect feeling descriptions of JG-0.
- Primary about **+7 → FEELING-GATED RETENTION HELPS**. The least certain number is LAT-GV's AUROC: the earlier good-view attempt (JG-0) collapsed.
- FELT: ORACLE and SYM about 0.90; the learned arm about 0.70.

## Not in FEEL-1 (next, once this holds)

- The retroactive window (strengthening what came just before a strong event) needs a world where the lead-up explains the exception.
- RL on retention: the keep / drop decision trained by the answers' reward, against these hand-set gains.
- Outcome as reward for the agent, not only as text.

## Amendments after the build (2026-11-12, before the registered run; only a plumbing smoke has executed: 2 Train and 2 Test episodes, 50 encoder steps)

**What the smoke showed, disclosed.** It was meant to check plumbing, and its report also carried one number about a registered signal: on the 2 smoke Test episodes, OUT-J as worded ("Does this sentence say how it went?") is near "Yes" for almost every event, with an AUROC of 0.44 against "has an outcome" (my prediction was 0.90). VAL-J's AUROC against valence was 0.999. So the registered outcome-presence signal is broken by its wording, and 2 of the 60 Test episodes have been seen for this one fact. They stay in the test set.

1. **The outcome-presence signal is selected on Train events only.** Candidates, fixed here:
   - (a) OUT-J as registered;
   - (b) OUT-J2: the same prompt with "Question: Does this sentence say whether things went well or badly?";
   - (c) VAL-ABS: |VAL-J − the median VAL-J of the selection events|. No extra prompt: an event with no outcome should sit near the middle of "Did it go well?".

   **Selection:** the highest AUROC against "has an outcome" on the first 10 Train episodes (2,160 events). The selected signal is called OUT everywhere the registration says OUT-J: in the learned arousal A = z(LAT-GV) + z(OUT), in LAT-RAW + OUT, and in the FELT tag gate. The gate's threshold is the one that maximises balanced accuracy on the same 10 Train episodes (it was 0). All three candidates' Train AUROCs are reported. No Test event enters the choice.
2. **Compute: 40 Train episodes, not 100.** The LM pass measured 0.49 s per event under load; 160 episodes would be about 4.7 hours. With 40 Train and 60 Test episodes it is 21,600 events. The encoder trains on Train rows only, and 40 episodes hold about 1,400 (episode, person, place) rows. Candidate (b) is computed only on the 10 selection episodes unless it is selected.
3. **Readings taken by the build, accepted:** LM-SURP scores every token after the first with no BOS; effective rank is the exponential of the entropy of the normalised singular values; SIGReg is the mean of the two views' terms, with no gradient clipping; in FELT, SCHEMA-ONLY always misses and ALL uses the true valence.

The primary, its bar and every other rule are unchanged.
