# Memory architecture: fundamental review (2026-11-12)

Sources: every recorded memory result in `docs/design/` (ledger compiled 2026-11-12), the code in `modgrad-memory` and `modgrad-lm-memory` as it stands, and this week's chess results (chess-distill.md D5–D11, blindfold-chess.md BT-1). Statements marked *inference* are mine and are not in the source docs.

This replaces the reading in [memory-architecture.md](memory-architecture.md) where the two disagree (§3.1).

## 1. What the code does today

Three live paths exist. None holds "the current value" of anything.

| Path | Write | Read | Learned? |
|---|---|---|---|
| **Agent + `EpisodeStore`** (default chat) | every utterance appended as an episode (what / where / when / affect facets); eviction by `strength × recency`, with `strength = 1 + arousal` | token MaxSim over all episodes, filtered to a named entity's episodes, top 6 pasted as text | no |
| **Notes** (`MEM_NOTES`) | a CTM (`Brain<CmmMemory>`) writes one entry per line, appended | a CTM pointer-chases over all entries; the picked lines' text is pasted | yes |
| **Rider** (`ctm_chat`) | a CTM rewrites 8–32 slots once per 32-token chunk | slots injected as a K/V prefix | yes (distillation) |

- **Conflicts are not resolved anywhere.** An old and a new value for the same entity both stay and both can reach the prompt, in similarity order.
- The update judge that could mark "this replaces that" is not switched on in the server, and needs the 3B model.
- `EntityIndex` has the right key (one record per entity) and no value: it lists episodes.
- The Rider's slots are overwritten in place, but a slot is chosen by a learned query, not by an entity, so "the asked entity's slot" cannot be addressed.
- `routed_slots` (learned sparse overwrite) is bench-only and resets per sequence.

## 2. What the experiments found, by the stage that failed

*Inference: the grouping. The numbers are the docs'.*

**(a) Read addressing picks the wrong item.** The largest group and the best evidence.
- E27/E28: the event that last changed the asked key is in the top 20 87–95% of the time and on top 25–42%. Similarity picks a neighbour entity; recency helps new facts and costs old ones (PEOPLE age 3+: 9.6 against 22.3).
- E23: a fact was forgotten with its rows bit-identical and the read frozen. The loss was competition at read time: soft attention over rows has no addressing.
- E1, E2b, E5, D5: pooled or raw-state keys do not find the fact.

**(b) The write stored the sentence, not the fact.**
- S1: 98.4% of written facts are kept, yet a question about them scores 15–18% (chance 10).
- E19–E22, FC-1: the reworded question plateaus at 60–70% against 93% with the statement in context. Four fixes did not move it.
- JG-0: the writer trained directly on the questions scored *below* bag-of-words (20.8 against 33.3), and the good-view embedding collapsed to rank 2.8 of 96.

**(c) The reader could not use correct content.**
- E26: with the true final state in context, the 360M scores no better than with nothing (PEOPLE −0.3).
- ORACLE-SLOT: given the single right event, raw +13.8 (bar 20); calibrated 20 → 52.
- LoCoMo: +10 coverage becomes +3 F1.

**(d) The evaluation was invalid.** E26, JG-0, the spatial-memory test, FC-1's "Grows" comparison, earlier drift numbers. Several "memory failures" were reader or harness failures.

**What worked.**
- Structure decided at write time: entity index (who / alias / where 100 / 97 / 98), a 3B update judge (supersession 100), coreference resolved at write time (E14, one question short).
- Reading stored states with the model's own machinery: E11, an untrained multi-layer K/V read through each block's own attention, matches text notes.
- Keys that separate content from wording: K5 (E25: paraphrase 86.7, retrieval@1 93.3, zero interference).
- Protected weight writes: null-space write (S1), bank with a trained read (E19), rehearsal (FC-1).
- Salience-weighted retention: at 30% of the rows, keeping the salient ones matched the full store (77 against 60 uniform). The same test found per-token LM surprise ranks importance *worse* than uniform.
- CMM core: reproduces the paper's sort generalisation and recall accuracy.

## 3. The diagnosis

### 3.1 A correction

memory-architecture.md blamed the bank's forgetting on facts having no location and on the nightly retrained read. E23 measured both and ruled both out. The cause is read-time competition without addressing. That record's conclusion (episodic tier, append-only) stands; its stated mechanism does not.

### 3.2 Three structural faults

1. **Pooling.** We repeatedly compress a structured thing into one vector and ask a reader to unpack it.
   - The pooled episode key (E1), the mean of the memory rows as the JEPA target (JG-0), the single sync vector, the pooled chess reader.
   - D9 is the cleanest measurement: 2,053 parameters reading a move from its own two squares beat every pooled CTM student (0.853 against 0.791–0.806). Data, width and targets did nothing, because none of them changed the reader.
2. **No addressing by what an event is about.** Every store is either append-only with similarity read, or a set of slots chosen by a learned query with no identity. Neither can answer "what is true of X now". E27/E28 put a number on it (42%).
3. **The CTM has had the wrong job.** Ticks added nothing in five chess tests; our CTM matches the CMM on recall. Where the input is fully given, there is nothing to carry and nothing to decide. The one job that needs computation, deciding what an event changes and where to write it, has been done by fixed rules or not at all.

### 3.3 What the 2026-11-12 discussion fixed as the target

- The memory is **episodic, with feeling attached**, and it lives **in latent space**: the CMM's rows are the state, not a summary of it.
- Single-vector compression is out, including as a training target.

## 4. The design

### 4.1 Objects

| Store | Holds | Write | Read |
|---|---|---|---|
| **Rows (working / current state)** | one row per entity: content latents, never pooled | routed: an event updates the rows of the things it changes and leaves the rest bit-identical | address the asked entity's row; read it per row |
| **Episodes** (exists: `EpisodeStore`) | a snapshot of the rows an event touched, plus when / where and the affect facet | append once, no gradient | by key, for "what happened" |
| **Affect** | per row and per episode: arousal and valence, stored beside the content, never mixed into it | set by appraisal after the event (§4.3) | returned with the content; sets recall priority |

The rows answer "what is true now". Episodes answer "what happened, and how it felt". E27/E28 failed by asking the episode store the first question.

### 4.2 Latent-space objective (JEPA on rows)

- **Prediction:** from the rows before an event and the event, predict the rows after it. No token is decoded.
- **Good views:** the same world told in different words must give the same rows, matched row by row (not through their mean).
- The per-row prediction error is the surprise signal of §4.3.

### 4.3 Emotional memory, adapted from how people form it

*From memory of the literature, not re-checked against sources.*

| In people | Here |
|---|---|
| Fact and value are stored by different systems and are separable | content rows and an affect facet under one index; affect is readable without the content |
| Arousal modulates consolidation; it is not the content | affect is a gain on write strength and retention (`strength = 1 + arousal` already exists in `EpisodeStore`) |
| Everything is first written weakly with a tag; arousal arriving later strengthens what was tagged nearby, including earlier events | weak write for every event; when the arousal signal arrives, upgrade the rows and episodes written within a window before and after |
| Arousal comes from appraisal: surprise, outcome, novelty, goal relevance | per-row prediction error (§4.2) and outcome. Not per-token LM surprise, which our own test found worse than uniform |
| Sleep replay favours tagged memories | Night replay samples in proportion to the tag |
| A small mismatch at recall updates the memory; a large one starts a new episode | the rule E29 left open: low prediction error on an entity's row overwrites it; a spike opens a new episode |
| Central detail is strengthened and peripheral detail lost; vividness is not accuracy | affect never counts as evidence of truth; the retention test measures the cost to untagged items |

### 4.4 The CTM's job

The writer: for each event, which rows change and to what. That is the decision E28 showed no read rule can make, and the one place in this design that needs computation over the event.

## 5. Evidence for the design so far

- **BT-1** (blindfold-chess.md; partial, 40-game subset, full result pending): per-square slots with routing track the board at about 1.00 in the trained length and 0.99 at twice the length. A pooled GRU reaches 0.94–0.96 and 0.84–0.87. A hand-written copy rule scores 0.998.
- Chess is the easy case: a move names the squares it changes. Text does not name its entities that cleanly. **The open risk is the router in language.**

## 6. Order of tests

JG-0's lesson is the rule here: show the writer can learn the task before comparing objectives on it.

1. **RW-1: can a routed-row writer bind in language?** JG-0's two-person world (its generator, held-out names, templates and feeling descriptions). Supervised. Rows with routing against one pooled vector of the same size against the bag-of-words floor. The bar is the one JG-0 missed: floor + 20 points. Pre-registered in [rw1-routed-rows.md](rw1-routed-rows.md).
2. **RW-2: per-row JEPA** (prediction and good views) against next-token and supervised, on the writer RW-1 validates.
3. **RW-3: updates.** The same writer on state-tracking's PEOPLE / INVENTORY streams, scored reader-free against the simulator's log (E29's measure; 42% to beat).
4. **RW-4: feeling.** Tagged retention with the retroactive window against uniform retention at a fixed row and episode budget; the cost to untagged items is reported.
5. **The CTM as the writer** replaces the simple controller once 1–3 hold.

Each step is reader-free or uses a small trained readout. No frozen-LM reader is in the loop until the carrier works; the 360M is invalid for state questions (E26) and the 3B needs the GPU.
