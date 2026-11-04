# Memory architecture: what E19–E23 got wrong (decision record, 2026-11-04)

## The finding

Four fixes (E20 dreams, E21 good views, E22 question cues, FC-1 repetition) failed on the same two symptoms:
- the reworded question plateaus at about 60–70%, although the frozen model scores **93.3%** on it with the statement in context (E21's TEXT row);
- a cohort that is not rehearsed loses about 57 points of cue recall the night new facts are written (FC-1 MASSED).

No fix changed the cause, because the cause is the architecture.

## What the E19 bank is

64 vectors plus a read adapter (4 attention heads after block 22), **both written by gradient descent at night**, by distilling the frozen model's behaviour with the statement in context onto a few cue texts.

That object has three properties, each of which produces one observed failure:

| Property of the E19 bank | Invariant it breaks | Observed failure |
|---|---|---|
| A fact has no location: it is spread over all 64 rows by SGD (pre-check: every row moved 31–216% of its norm) | writing B must not change what reading A returns | −57 cue points on the unrehearsed cohort (FC-1 MASSED) |
| The read adapter is retrained every night | a stored item is readable only under the encoder that wrote it (`EncoderId`, memory-tiers.md invariant 3) | the same; E23 FREEZE measures how much |
| What is stored is "these cue texts → this answer distribution", keyed by the cue's hidden state | store the experience, read it with the model's own machinery | the reworded question gets a different key: ~60% vs 93% in context |

**It is also not a tier.** memory-tiers.md: "A store not in this table must not exist." The bank is not in the table. By its write rule (gradient, at night, needs interleaved replay) it belongs to the slow class (Weights), not to the fast one (Episodic). Its forgetting without rehearsal is the textbook behaviour of a slow learner: McClelland, McNaughton & O'Reilly 1995, complementary learning systems. FC-1's STUDY-ALL schedule (replay every fact every night) is the correct way to train it, and that is what reached the plateau.

## The architecture the design already states

1. **Episodic tier (fast, `EpisodeStore`).**
   - Write once, by appending, with no gradient. Keys are produced by a fixed, versioned encoder (`EncoderId`).
   - Non-interference holds by construction: storing B never changes A's entry. The only competition is at retrieval, and that is measurable as retrieval accuracy.
   - **Read:** recall the episode and give its content to the model in context, so the model reads it with all of its machinery. For a correctly recalled fact, the reworded question inherits the in-context ceiling (93%).
2. **Slow tier (Night).**
   - Consolidates into weights (the bank, plastic weights, or main weights) **only by interleaved replay sampled from the episodic tier**, never on new material alone.
   - An episode is evicted only after a test shows the consolidated weights answer it as well as the episode does, on the cue and on the reworded question.
3. **The CTM's job is selection:** what to store, what to recall, when. It is not the storage medium.

The bank is not discarded. It becomes a slow-tier candidate measured against the episodic reference ("the symbolic index stays as the reference the learned memory must match", 2026-10-19).

## What this changes

- **No more night-only writers for fast recall.** E23's arms (FREEZE, PARTITION) still run: they size the encoder-drift and allocation effects inside the slow tier.
- **The OGD/null-space bank write is not built.** It would make a slow learner a little less slow.
- **The next measurement is E24** ([e24-episodic.md](e24-episodic.md)): the episodic tier on FC-1's exact schedule and facts, against FC-1's bank rows. This is the reference every learned tier must then match.
- **The hard part moves to retrieval:**
  - keys that find a fact from a reworded question;
  - scale (thousands of episodes, near-duplicate people);
  - and updates (who/where *now*: state-tracking.md PEOPLE, and E8's supersession failure).

  These are what state-tracking and LoCoMo measure. The 30-fact FC-1 set is easy for retrieval, and E24 says so in its own terms.
