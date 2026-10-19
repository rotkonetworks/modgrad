# CTM-LM: a frozen language model with a thinking, remembering brain

Status: design, 2026-10-11. Builds on `hardware-split.md`, `llm-memory.md` (§0c–0e, E1–E6d), `brain-graph.md`, and the maze results (`maze-decent-level`).

## 0. The claim, and how it fails

A frozen LM plus a CTM brain that reads the LM's hidden states once per chunk, thinks for K ticks, and writes a small set of memory vectors back through the LM's own retrieval machinery. The combination predicts long text better than the LM alone at the same window, and the gain comes from the brain carrying information across chunks.

It is false if the brain doesn't beat, on the pre-registered test (§7):
- a param-matched non-CTM recurrent writer (an RMT-style MLP/GRU), at equal compute; or
- the retrieval baseline (store raw percepts, read with the E6b head-initialised read).

A component that fails is removed, not tuned until it passes.

## 1. What we already know (measured, not assumed)

- **The read works only when it starts from the model's own retrieval heads** (E6b/E6c). Recall was specific in distribution (65 vs 9/100); a read trained from scratch learned nothing.
- **Readout shape decides everything.** On mazes, the same CTM went from 45% to 99% when its readout went local (per pixel) instead of a global vector. So the brain's interface to the LM must be rich: many slots read by many heads, not one pooled vector.
- **Random-K ticks make running longer help, not hurt** (S2 accuracy rises past the trained tick range). Fixed K trains a fixed-depth net.
- **Self-training without replay collapses; with replay it holds** (B3 vs B4). Every phase that updates the brain keeps a replay stream of what it already does well.
- **Link** (`hardware-split.md`): 46 µs per synchronous exchange, 14 GB/s bulk.
  - A per-token exchange is cheap.
  - CTM ticks per token are what cost: 30 ticks × ~1 ms × every token is far too slow. This is the real bandwidth problem. It is compute serialised across tokens, not bytes.

## 2. The unit of thought is a chunk, not a token

The brain runs once per chunk of C tokens (C = 64 to start), not once per token.
- The LM processes a chunk in parallel on the GPU.
- The brain is sequential only across chunks: T/C steps per document instead of T.
- One exchange per chunk: the chunk's percept goes to the CPU (C·d floats, 512 KB at C=64, d=2048: ~40 µs), and M memory slots come back (M·d, e.g. 16 slots = 128 KB).
- At 64-token chunks, the brain gets 64× the thinking budget per token of a per-token design, at the same wall time.

Causality is one chunk delayed, by construction: slots written after chunk i are read only by chunk i+1 onward (read-before-write, `llm-memory.md` §6).

## 3. Objects, each with one owner and one clock

| Object | Where | Changes | Clock |
|---|---|---|---|
| `FrozenLm` | GPU (CPU fallback) | never; identity = `EncoderId` | — |
| `Tap(ℓ)` | — | — | constructed only for a valid layer ℓ: percept = hidden after block ℓ |
| `Percept` `[C × d]` | GPU → CPU | per chunk | chunk |
| `Brain` = perceive + `Ctm` (+ optional CMM LTM) + write | CPU | weights: training only | chunk |
| `BrainState` (z, short-term trace, LTM tokens) | CPU | every chunk | chunk; **constant size** |
| `Slots` `[M × d_slot]` | CPU → GPU | every chunk | chunk |
| `Read` (`MemoryAdapter::from_heads`, H heads) | GPU | weights: training only | token (inside the LM forward) |
| `Episodes` (store + CRI index) | CPU | append, evict | chunk |
| `Consolidator` (LoRA) | GPU | sleep only, accept/rollback | sleep |

## 4. The step (one chunk)

```
percept_i  = lm.lower(chunk_i, tap ℓ)                  // GPU, no grad into the LM, parallel over C tokens
(state, slots_i) = brain.think(state, percept_i, K)     // CPU, K ticks, K ~ U[K_lo, K_hi] in training
                                                        //   perceive: cross-attn from sync over percept rows (AttnCtm read)
                                                        //   write:    M slots from per-neuron/sync readout (rich, not pooled)
logits_{i+1} = lm.upper(chunk_{i+1}, read(slots_i))     // GPU; the Read adds memory K/V seen by the borrowed heads
```

- **Perceive.** The CTM's attention query (from action sync) reads the chunk's C token rows, exactly the `AttnCtm` read, which is FD-tested.
- **Write.** M slot vectors.
  - Each slot is a learned linear readout of a group of neurons' sync, M groups, so the readout is local per slot, not one pooled vector.
  - Slots are projected into the LM's state space after block ℓ, so `Read::from_heads` can attend to them as memory rows.
- **Think.** K ticks per chunk. Random K in training; at inference, fixed K or adaptive halt (certainty).

## 5. Invariants, as tests written before the code

1. **Causality:** logits for chunk i+1 are bit-identical whether chunks ≥ i+1 are present or not, for any brain weights. This is a perturbation test.
2. **Constant size:** `BrainState` bytes are identical after 1 and after 10,000 chunks.
3. **Frozen:** LM weights hash-identical before and after training. No gradient buffer exists for them.
4. **No-op at init:** with the write's output projection zero-initialised, CTM-LM logits equal the LM's logits (window C) exactly.
5. **Device parity:** the GPU-LM pipeline equals the CPU reference within a stated tolerance, on the same chunked protocol (gate 3).
6. **Gradient boundary:** finite-difference checks for perceive, think, write and read, composed end to end on a tiny LM (`tiny_llama_model`).

## 6. Training

- **Loss:** the frozen LM's own next-token NLL on chunks 1..n. No labels, no oracle.
- **Backprop path:**
  1. loss → upper LM blocks (GPU, input-gradient only: `backward_seq_input` / resident backward);
  2. → read weights and slot rows;
  3. → slots_i (CPU);
  4. → brain through `think`, with truncated BPTT over W chunks;
  5. percepts are inputs, so there is no gradient into the LM.
- **Gradients crossing the link:** d(slots) per chunk, M·d floats, small.
- **Tape memory:** K ticks × chunks × state.
  - Gate 2 (`hardware-split.md`, gradient checkpointing) decides affordable K and W.
  - Start at K ∈ [8, 24], W = 4 chunks.
- **Replay:** a fixed fraction of every batch is generic text where memory can't help, so the brain must learn when not to write (the null/sink path, null score b). This is the B4 lesson.
- **Data, two streams:**
  1. **Synthetic long-range:** facts (our 29+6 relations, synthetic names) scattered early in a document; questions about them 2–8 chunks later; filler in between. This is cheap, exact and has a measurable recall.
  2. **Natural long text** (book or code files, split into chunks). This is the real target.

## 7. First experiment (CTM-LM-0), pre-registered before the first run

- **Model:** SmolLM2-360M frozen, ℓ = 22, C = 64, M = 16, n = 8 chunks (512 tokens).
- **Read:** block 23 retrieval heads (E6b).
- **Arms, param-matched:**
  1. NONE (LM, window C);
  2. FULL (LM sees all 512 tokens, the upper bound);
  3. RETRIEVE (store raw percepts of past chunks, read with the same `Read`; no brain);
  4. RMT (an MLP/GRU writer of M slots);
  5. CTM (`Ctm<NoMemory>`, random K);
  6. CMM (`Ctm<CmmMemory>`, random K).
- **Metrics:**
  - synthetic answer accuracy and NLL on question chunks;
  - natural-text NLL on chunks 1..7;
  - the gap closed between NONE and FULL;
  - solve-vs-K at inference.
- **Rules:**
  - The brain earns its place if CTM − RMT > 10% of the NONE→FULL gap and > 2σ over 3 seeds, on both streams.
  - CMM earns its LTM if CMM − CTM clears the same bar on the synthetic stream (distances ≥ 4 chunks).
  - RETRIEVE is the known-good reference that both must at least match.

## 8. Order of work, each step landing with its tests

1. **Chunked LM API** on the host path: `lower(chunk, ℓ)`, `upper(chunk, slots)` with input-gradient. Invariants 1, 3, 4 on the CPU.
2. **`Brain`:** perceive (reuse the AttnCtm read), think (`cmm::Ctm`), write (grouped sync readout → M slots). Invariant 2, FD.
3. **Synthetic data generator** (reuse `bench`), the trainer loop with truncated BPTT and replay. A CPU-only toy run on `tiny_llama_model` to see the loss drop.
4. **Gate 2** (checkpointed tape) → choose K and W.
5. **Gate 3** (GPU LM pipeline) → move `lower`/`upper` to the GPU behind the same API (invariant 5).
6. **CTM-LM-0** pre-registration, then runs.
7. **Later:** episodes + CRI trigger feeding `think`; sleep consolidation (LoRA, rehearsal, replay, accept/rollback gate); affect in the write gate.

## 9. Day and night: one system with three clocks (not a bolted-on sleep)

### 9.1 Three memories, three clocks, one writer each
| Memory | Holds | Clock | Changes weights? | Owner (single writer) |
|---|---|---|---|---|
| Working | brain state + slots | chunk | no | `Day` (the brain's step) |
| Episodic | `Episode` records (tokens, percept summary, slots snapshot, surprise, time) | session | no (append/evict) | `Day` |
| Semantic | LoRA on the frozen LM's upper blocks + the brain's weights | night | **yes, only here** | `Night` |

Invariant: weights change only at night. `Day` holds `&Weights`, `Night` holds `&mut Weights`, so the borrow checker enforces that a day and a night never overlap. Every weight set is versioned (`WeightsVersion`), and episodes record the version they were written under.

### 9.2 One record flows from day to night
```rust
struct Episode {
    tokens: Vec<u32>,          // what was experienced (the hippocampus keeps detail)
    percept_key: Vec<f32>,     // retrieval/CRI key (centred, calibrated)
    slots: Vec<f32>,           // the brain's writes at the time (working memory snapshot)
    surprise: f32,             // the frozen LM's own NLL on it, relative to baseline (affect)
    written_under: WeightsVersion,
}
```
- `Day` appends episodes. The brain decides what is an episode: a write whose slot change exceeds a threshold, or high surprise.
- `Night` reads them, and nothing else crosses the boundary.

### 9.3 Night, as code
```
night(episodes, weights) -> Accepted | RolledBack
  1. pick:      priority ∝ surprise × (1 − current recall)        // bio/dream.rs priority table, reused
  2. rehearse:  the frozen LM (+ current LoRA) writes paraphrases and questions about each picked episode;
                held-out ones become tonight's probe set           // oracle-free: the model makes its own material
  3. train:     LoRA (and optionally the brain) on rehearsal ∪ replay (generic text + earlier nights' probes)
                memory OFF: no slots, no episodes in context       // the content must enter the weights
  4. gate:      accept iff probe recall (memory off) rises AND held-out generic NLL rises < ε
                AND earlier nights' probes don't drop; else roll back   // the maze lesson: no unguarded updates
  5. re-index:  if accepted, bump WeightsVersion and re-key episodes
```

### 9.4 How the parts reinforce each other
- **Surprise is the single affect signal.** It gates what the brain writes (day), what becomes an episode, and what gets rehearsed (night). Zeroing it is the affect ablation (E6 in the old plan).
- **Consolidation frees working memory.** After a night, facts known from the weights no longer surprise, so the brain stops spending slots on them. That's a measurable prediction: slot write magnitude on consolidated facts drops.
- **Two kinds of backprop with different jobs.**
  - Training time teaches the brain *how* to remember: §6, across many documents.
  - Night teaches the model *what* happened: specific episodes into LoRA.
  - They never run at the same time.

### 9.5 Tests (invariants)
- Weights are bit-identical across a day; only `Night` can produce a new `WeightsVersion`.
- A rolled-back night is bit-identical to no night.
- Memory-off evaluation really is off: no slots, no episodes, no retrieval reachable. That is enforced by the type of the evaluation context.
- Multi-night accumulation: recall of night-1 facts after night 5 is reported as a forgetting curve.

### 9.6 Experiment E7 (pre-registered when built)
- **Days:** day 1 tells 30 facts, the first night consolidates them, day 2 asks about them with memory off.
- **Arms:**
  - (a) no night;
  - (b) raw replay of tokens;
  - (c) rehearsal;
  - (d) rehearsal + replay + gate;
  - (d) with surprise zeroed.
- **Also reported:** the five-night forgetting curve, and generic NLL drift.

### 9.7 What's missing in the SDK
- **LoRA weight gradients in the transformer host path.** `backward_seq_input` computes input gradients only.
- **Rehearsal generation.** Greedy generation exists (`FrozenLm::generate`); LoRA has to be applied in it.

## 10. Memory layer, revised after the key sweep and the Kyrgyz trip (2026-10-11)

### 10.1 Multi-layer keys: the face and the ledger
The key sweep (`bin/key_sweep`, SmolLM2-360M, no training) found that one key does two jobs badly, and two keys from different layers do them well. **Per-dimension standardisation is required for both.** Centring alone was the cause of E1's 22% recall: it gives 21% at layer 27, standardisation gives 97%.

| Job | Key | Measured |
|---|---|---|
| **Trigger, "have I experienced this?"** (familiarity, CRI gate) | early layer (7), per-token MaxSim, standardised | stored vs never-seen AUC 0.940 |
| **Index, "which episode?"** (recall) | late layer (27), mean-pooled, standardised | named recall@1 96.7%, @3 100% |
| (CRI-style last token) | any layer | paraphrase recall 1–19% at layers 7–23. Not used for recall. |

Every `Episode` stores both keys plus the calibration statistics' `EncoderId`. Standardisation statistics are part of the key's identity: they change only with a version bump and a re-key.
- The trigger decides whether to recall: an open gate is the familiarity signal, and it also feeds surprise and affect.
- The index decides what to recall.
- Recall happens only when the trigger fires, so the index is never queried for content that was never experienced.

The multi-layer idea extends naturally to a learned combination across layers (weights fitted on the sweep's objective). That's open, after the fixed two-key version is measured end to end.

### 10.2 Episodes are scenes, not transcripts
A remembered episode is something the model can re-tell in its own words, not a string to repeat.
- **Stored:** the two keys, the brain's slots, anchors (who, what, the surprising part, extracted as the episode's first and last content words, plus its highest-surprise tokens), surprise, and the tokens (kept for rehearsal).
- **Recall:** the read brings the scene in through the model's own retrieval heads (§4). The model generates; it doesn't copy.

### 10.3 Night is performance
Rehearsal (`rehearse.rs`) is how a memory survives, not a training trick. Each night, the model re-tells the day's scenes:
- paraphrases (sampled, for variety);
- self-checked questions.

The gate keeps only re-tellings that stay consistent with the scene, and replay keeps old memories intact.

Measured 2026-10-14 (`bin/rehearsal_filter_probe`, 239 hand-labelled candidates): sampled re-tellings from 360M are only 55% true after the anchor check, and 14% would teach a wrong answer. 360M can't judge its own (yes/no AUROC 0.49); its own likelihood filters to 83% at 2.87 per fact; a 3B judge reaches AUROC 0.91. Training on re-tellings as targets therefore needs a judge. §11 avoids the problem instead. Every night is climb-high-sleep-low: small steps (B3: large updates on long recurrences collapse) plus replay (B4: no forgetting).

### 10.4 E7, revised success measure
Next-day, memory-off evaluation, replacing verbatim recall:
1. **Re-telling:** asked to tell what they know about a person, the model's generation contains the episode's anchors in its own words. Scored oracle-free: the anchors are present, and verbatim overlap is capped (n-gram copy rate reported).
2. **Implant inference, the manaschi test:** questions that require going beyond the stored words (born in Osaka → which country), scored against the relation's derived value.
3. **Familiarity:** the trigger key fires for experienced scenes and not for never-seen same-template lures (AUC).
4. **No damage:** generic NLL drift, and earlier nights' anchors (forgetting curve).

Arms as in §9.6. The pre-registration is written when the E7 harness exists.

### 10.5 Persistence by default
Slots and LTM hold by default. The write gate is initialised toward keep, and forgetting is a gated decision. Toy finding (`ctmlm_toy`): fixed-delay recall is learnable; variable delay sits at the prior when slots are rewritten every chunk.

## 11. Memory as latent-state prediction (2026-10-14)

A memory is the state the model was in, not the words it read. Remembering is getting back into that state from a cue; the words come out of the state. Training the memory is therefore JEPA-shaped: predict the representation, not the tokens.

### 11.1 Teacher, student, cue
| | Sees | Role |
|---|---|---|
| Teacher | frozen LM, the true episode in context, then the cue | target encoder; frozen, so the stop-gradient comes free and there is no collapse |
| Student | frozen LM + semantic memory weights, neutral filler of random length (including none), then the cue | predictor; memory off for episodes |
| Cue | an episode prefix cut before its last anchor ("Freya is allergic to"), or a model-written question | input only |

Loss, at the cue rows: per-dimension standardised MSE between teacher and student hidden states at the index layer (the §10.1 standardisation, same calibration), plus KL between their next-token distributions. The teacher's cue rows attend to the episode; the student's attend to filler. Supplying the difference is the bank's job. The filler length is random and includes zero, because day-2 evaluation presents the cue alone; a fixed filler would teach "filler + cue → state" instead of "cue → state".
- **Cues are prefixes and questions, never statements.** A teacher reading a false statement ("Freya is not allergic to eggs") represents the false statement even with the true episode in context.
- **Question cues are kept only if the teacher's argmax at the answer position is the episode's last anchor** (the self-check of §10.3, 25/30 at 360M). Otherwise the KL target teaches the teacher's wrong answer.

What this buys: generated text is never a target. A bad cue makes a useless pair (the teacher answers from the true episode); it can't write a false fact. The §10.3 judge problem goes away, and 360M can write its own cues.

### 11.2 Surprise is latent prediction error
`e(episode) = mean over cues of ‖std(h_teacher) − std(h_student)‖²`: how far the weights alone are from the state the episode puts the model in. It needs a stored episode to act as teacher, so it is a **night** signal; the day's write decision keeps NLL-relative surprise (§9.4).
- **Night:** pick priority ∝ `e`. Consolidation is lowering `e`.
- **Gate:** accept iff `e` on *held-out* cues drops, generic NLL drift < ε, and earlier nights' held-out `e` doesn't rise. That makes the gate oracle-free with no self-checked answers.
- **Prediction:** after an accepted night, `e` on consolidated episodes falls, and so does slot write magnitude on them (§9.4).
- **Open:** a day-time version, a forward predictor of the state at the next anchor from the prefix, compared with the state after reading it. It's a different object from `e`, and it would make latent error the single affect signal. Not part of the E7 pre-registration.

### 11.3 Where the semantic weights live
First version, buildable now: a learned bank of `M` rows read by a `MemoryAdapter` after block ℓ. It's the same read as §0e, but over trained rows instead of stored episode states. The bank is the semantic memory. LoRA stays the alternative once the weight gradients of §9.7 exist.
- **Gradient path:** loss → `backward_seq_input` down to ℓ → `MemoryAdapter::backward`. Missing: the gradient into the rows, `Wkᵀ dk + Wvᵀ dv` (`backward` already computes `dk`/`dv`). The rows are stored already normalised, so `normalise` isn't on the path.
- **Gradcheck:** finite differences on the rows, and on the full chain teacher-target → loss.

### 11.4 E7 arms added
- **(e)** latent + KL distillation on cues, with replay and the §11.2 gate;
- **(e′)** KL only (separates the latent target from plain context distillation);
- **(e″)** latent only.

Compared with (c) and (d) of §9.6 on the §10.4 measures, plus **leakage**: yes/no probes on holder swaps and negations ("Is Freya's mother allergic to eggs?"), whose yes rate must not rise over the no-night arm.

Expected: (e) ≥ (d) on re-telling and inference with lower leakage, and (e) ≥ (e′) on re-telling. If (e′) matches (e), the latent target adds nothing, and context distillation is enough.

**Night-0 result (2026-10-15, `bin/night0_latent`, SmolLM2-360M, 30 facts, 64-row bank, frozen `from_heads` read at layer 22, bank only trained).** Pre-registered, 3 seeds: memory-off 4-way recall rose by +26.7 points on the trained cue (33 → 60) and +14.4 on the never-trained paraphrase question (30 → 44), with untrained control facts flat. That is below the pre-registered bar (30 / 15), so the verdict is DOESN'T WRITE, but the gains are far above seed noise (pooled std 2.4 / 1.4). The bank damaged generic text (+0.77 nats), and `e` rose on trained and control facts alike. Exploratory, 1 seed, with replay and balanced latent/KL gradients: the drift is fixed (+0.04) and `e` falls, but equally on control facts, and the gains halve (+13 / +10). With a frozen read, staying silent off-cue and recalling on-cue trade off. Next: train the read's null bias and Wq/Wk together with the bank.

## 12. Who, when, where across conversations (2026-10-15)
The memory the user cares about isn't isolated facts but a persistent who / when / where, updated in every conversation: the same person recognised across contexts (by name, alias, or told apart from a namesake), values that change (a new cat, a move), and when and where each thing was heard. Night-0's bank is the wrong home for this: it writes in hundreds of gradient steps and superposes facts in shared rows, so state that changes daily belongs in fast stores; the night consolidates only what stays stable.

Time and place come from the environment (clock, channel, place), not inferred; the model infers only what's in the text.

**E8 (`bin/e8_who_when_where`, `timeline.rs`):** 6 simulated days × 2 conversations at 4 places; per world 6 changed values (Current, Previous, When, Where), 4 aliases ("my sister" told on a later day, asked by name), 2 same-name pairs met at different places (Lure). Calibrated 4-way multiple choice. Floor on SmolLM2-360M, 8 worlds (v2, pre-registered; v1 pilot kept as `pilot_360m.txt`):

| | Current | Previous | When | Where | Alias | Lure |
|---|---|---|---|---|---|---|
| AGENT (today) | 35 | 63 | 19 | 33 | 50 | 41 |
| STAMPED | 42 | 50 | 69 | 67 | 34 | 66 |
| ORACLE (all evidence) | 46 | 67 | 100 | 100 | 97 | 59 |
| ORACLE-1 (resolved note) | 100 | 100 | 100 | 100 | 97 | 97 |
| STAMPED evidence recall | 94 | 94 | 100 | 100 | 19 | 94 |

- **The reader can't sort notes; the memory must.** Given both values (or both namesakes) the model picks wrongly half the time; given the one resolved note it's ~100%. Supersession and identity resolution have to happen in the store, before the read.
- **Aliases are a retrieval failure:** the question names a person the fact doesn't, so retrieval finds both turns only 19% of the time.
- **Stamps in text fix When/Where only partly:** with the evidence always retrieved, 4 notes with 4 stamps drop it from 100 to 67–69; again, fewer, resolved notes.

Next: an identity layer in `modgrad-memory` (task-neutral): entities with stable ids, alias links, and per-entity episode links stamped with the environment's time and place; a read that hands over the latest (or asked-for) resolved note.

**Identity layer v1 (2026-10-16, `modgrad_memory::entity`, `Agent::recall_about`, `mentions::LexicalMentions`).** Entities with stable ids, aliases bound by apposition, episodes stamped with the environment's time and place; the read takes the question's entities, narrows to a place the question names, and renders one note. Against the pre-registered bar (close half the agent → ORACLE-1 gap everywhere, Lure > 75%) it fails twice, on the same thing:
- **Who and where work:** same-name pairs 100, aliases 97, where 98 (agent: 41 / 50 / 33).
- **Which value is current doesn't:** with both values in one note, the 360M reader takes whichever sits nearest the question, whether labelled "Latest" or not (Current 40–48, Previous 69–79 depending on order).
- **When** was fixed by returning only the episode the question quotes (79 → 98).
- Fault analysis also exposed the scoring: calibrating against a no-notes prior rewards rare words that merely appear in the notes (25 of 51 misses); calibrating against a null question over the same notes is worse (it cancels the evidence of a one-note answer). Raw and no-notes-calibrated scores are both reported; neither is trusted alone.

Next: supersession in the store. By default the read hands over only the latest value per topic; earlier values only when the question asks about the past.

**SmolLM3-3B (2026-10-16, same E8):** the identity layer gets When / Where / Alias / Lure 100 (agent 25–41) and Previous 85–96; Current is 75–77 with either note format. The reader alone, given both true notes, rises from 46 to 77 on Current and 67 to 96 on Previous: most of 360M's failure was capacity. The single resolved note is still 100, so supersession in the store remains worth ~23 points at 3B. 3B becomes the baseline reader; 360M stays the fast check.

**Supersession (2026-10-16, `supersede.rs`, `EntityIndex::supersede`, `Agent::recall_current`).** Text similarity can't tell an update from another fact about the same person (360M states: "lives in Bergen" / "moved to Quito" 0.939, "cat is Pepper" / "plays the harp" 0.939), so at write time a judge model is asked whether the new note changes the fact in an earlier one about the same entity (SmolLM3-3B yes/no, AUROC 0.97 on calibration pairs; 360M 0.45). The read hands over the current notes, or the replaced ones when the question asks about the past. E8, pre-registered bar passed on both readers: 3B 100 in every category (the one-resolved-note ceiling); 360M with the 3B judge 87.5–100. Caveats: templated text, extractor and past cue written knowing E8's phrasing, one changing fact per person. Next: an E8 that breaks those (several changing facts per person, pronouns, unseen phrasings), then real conversation logs.

## 13. Remembering through the moment, not the notes (2026-10-16)
Text notes work (§12) but are alien to a new context window: the model reads a stranger's diary. In brains, a memory is tagged at encoding by how much the moment mattered, replayed in sleep in that order, and replay reactivates the activity of the moment itself. The plan, in three steps, each a test that can fail on its own:

1. **Capture the moment and read it** (`moments.rs`, `bin/e9_moments`). Each conversation runs once; a turn's moment is the model's layer-ℓ states for the conversation's header and the turn, in that live context, plus its NLL (the arousal tag). The entity index of §12 still picks which episodes; a new conversation gets their moments through a trained `MemoryAdapter`, no text. Trained toward the model *as it was in those conversations* (teacher = the lived conversations in context). Measures: E8 accuracy against text notes, and latent error to the live teacher (the measurable side of "back in the moment"). Training data shares no relations, values, roles, names or filler with E8.
2. **Dreams:** replay ordered by arousal; cue → moment-state as the night target, consolidating stable content into weights (§11's bank).
3. **CMM LTM as the writer:** compresses many moments into a learned bank (`modgrad_ctm::cmm`), seeded from the index (`Reset::Seeded`); compared against storing every moment.

**Review (2026-10-17), what holds and what doesn't:**
- E9's "closer than text" is circular (the read is trained on that latent error); it's a training metric. The test that moments carry something text can't must be behavioural and unoptimised: E10, answers that depend on what the model inferred in the conversation, not on its words.
- The decisions that made E8 work (who, which value is current, which namesake) are symbolic. E9 replaces only the delivery, and text delivery is already ~100%: E9 can at best tie.
- Moments are a function of the weights and layer, so they're a cache over the conversation logs, which stay the source of truth. Every `Moment` carries the `EncoderId` it was taken with, and a read refuses a mismatch.
- The update judge is a write path: it needs provenance and an override policy before real users (memory poisoning). Its cost grows with the busiest entity, so grouping by topic must come before judging.
- `Agent`'s read is split into typed stages (resolve → narrow → focus → supersede), each with its own test.
- E8 has been iterated on four times and is a dev set now; a held-out benchmark is written before further tuning.

**E9 result (2026-10-17, 360M, 3 seeds): no.** Through its own moments and a trained read, with the right turns chosen by the index, the model answers where (99) and same-name pairs (85) about as well as from notes, and everything else far worse (current 49, previous 56, when 26, alias 36; notes ~100). Training moved previous and where up, current and alias down. Without the index (all 48 turns' moments) it is at chance. So the one-layer read over stored states can carry a salient label (place) but not a specific value; the notes win on every category.

**E10 result (2026-10-17, 360M, 3 seeds): no.** On pronoun turns ("She has taken up judo" after "I ran into Ansel"), the turn's moment read through the trained read scores 48, the same as the bare text of the turn (48); the whole conversation as text scores 69. Ellipsis ("I took the second one") is beyond 360M even with the conversation in context (44). As stored and read here (one layer, the turn's rows, a one-layer read), moments carry nothing the words don't. What's left untested is whether that's the read or the idea: the turn's K/V at every layer, taken in its live conversation, is the faithful version of "the moment" and needs no training.

**P1 probe (2026-10-17): the context is partly there.** A linear map from a pronoun turn's stored layer-22 states to the person tells the two people apart 64% (turn mean, pre-registered: WEAK) and 77% from the pronoun's own row (exploratory); without the introducing turns, 46–50%. E10's read, given those same rows, scored 48. So the moment carries context the text doesn't, and the read (never trained on context-dependent turns) fails to use it. Next: context-dependent turns in the read's training data, then a bigger read / LoRA.

## 14. Adapted from DeepSeek-V4.1-Flash's KV design (2026-10-17)
The report (user-provided) solves a cousin of our problem at scale: most of what a model needs later is stored state, not recomputation. What carries over, in build order:

1. **Prefix reuse when scoring.** Every question scores 4 candidates over the same notes and question; each recomputes that prefix. `FrozenLm::score_cached` already runs a prefix once and continues each candidate from a copy of its caches. Use it in E8/E9/E10 (expected several-fold faster scoring, identical answers).
2. **One stored layer feeds every upper layer (CED).** V4.1 projects the upper half's KV from a single middle-layer hidden state with per-layer weights. Our moments are one layer's states (22), and a one-layer read failed (E9, E10) while the information is partly there (P1). So: a *moment KV read* that projects the stored layer-22 rows into K/V for each upper block (23…31), per-layer projections initialised from that block's own `wk`/`wv`, injected through the existing `MemKv` path as position-free keys. Needs the backward of attention with respect to memory K/V (missing; FD-gradchecked on the tiny model first), then training as E9 with context-dependent turns in the data.
3. **Select once, reuse across layers (CSA2).** The entity index is already the candidate pool; inside it, the first memory layer picks the top-k moment rows and later layers reuse that selection (or re-score inside the pool) instead of each attending to everything.
4. **Low-bit storage, trained in.** Moments and memory K/V in bf16 now (stamped in `EncoderId.precision`); FP4 (E2M1, one E4M3 scale per 16 channels) only with quantisation in the read's training and an equivalence check, as V4.1 does with QAT.
5. **Bounded replay.** A missing or stale moment (new weights, evicted cache) is rebuilt by replaying only the last window of its conversation from the log, not the whole conversation: moments stay a cache over the logs.
6. **Tiered lifetimes.** Long-lived episodic state (entities, stamps, logs: persistent) vs short-lived working state (per-conversation K/V: minutes, in RAM), as V4.1 separates global KV (≥72 h on SSD) from SWA KV (minutes in a host pool).

Not adopted: MoE, mHC, DSpark and the RL pipeline: they're about scale and serving, not memory. Engram (hashed n-gram lookup tables) is noted as a separate memory kind beside the entity index, not planned.

**E11 untrained arm (2026-10-17, from the smoke run; the untrained arms are deterministic and identical in the full run): the moment K/V read works without training.** Feeding the stored layer-22 moments into every upper block (23–31) as a memory prefix, each block projecting them with its own `wk`/`wv`, the frozen 360M answers E9's questions from moments alone as well as from text notes: 100 / 100 / 98 / 100 / 97 / 97 (Current / Previous / When / Where / Alias / Lure) vs text 100 / 100 / 100 / 100 / 97 / 97, where E9's trained one-layer adapter got 56 / 60 / 19 / 99 / 45 / 74. The model reads its own past states with its own attention. Not yet: context (E10 pronouns 52 vs text 48 vs conversation 69), and ordinary-text drift with 6 unrelated moments as prefix (+0.085 nats; to compare against text notes as prefix).

**Progress on §14 (2026-10-17/18):**
- *Held-out E8* (vocabulary never seen while building): identity + updates passes on both readers, equal to the one-resolved-note ceiling in every category (360M with the 3B judge, and 3B).
- *Memory prefix* (`seq::MemPrefix`): per-layer K/V as a virtual prefix on RoPE and NoPE layers, with backward; equals a real cached prefix; gradchecked. Generation uses it as pre-filled K/V caches (`GptModel::prefix_caches`).
- *Moment K/V read* (`kv_read.rs`): untrained, reads moments as well as text notes on E9's questions (above). E11 trains it.
- *bf16 weights*, identical E8 answers, 3B faster on CPU. *Prefix reuse* in scoring: only pays on wide models at E8's prefix lengths.
- *GPU*: frozen weights resident on the 7600M (uploaded once, f32 or bf16), matmuls there, attention and the memory hooks on the host; identical E8 answers on 360M. Timing on a quiet machine is pending.
- *Open-generation check* (demo, then E12 pre-registered): multiple choice flatters recall; asked openly, "where" fails from moments and partly from notes.

**E11–E13 (2026-10-18): moments are readable; context isn't in them.** E11: the trained K/V read reads moments at or above text notes on every E9 category, and training fixes the drift. E12: in open generation trained moments recall 81 / 77 (dev / held-out) vs notes 92 / 89 — equal on values, behind on when, failing on where. E13: replaying a turn's true per-layer K/V equals having its text in context (also raw), and carries no pronoun referent (50 vs text 48, conversation 69). So the read side works; what a pronoun refers to has to be resolved when the turn is stored, by the index (as names are), with a model as resolver like the update judge.

**E14 (2026-10-18): coreference at write time.** The agent resolves a turn's pronoun against the conversation's names when storing it and links the turn to that person (`Coref`). With a 3B resolver and four worked examples (chosen on calibration worlds), the person's pronoun turn is found for 89.6% (E10) and 95.8% (E10b, gender-decided) of questions, answers 87.5 / 95.8; the pre-registered bar (90 on both) is missed by one question. Read-side approaches got 50–54% (E11, E13). Recency alone is 100 / 58.

**E15 (2026-10-18): the whole system on the model's own states.** Index (names, supersession judge, write-time coreference) selects, moments arrive through the trained K/V read with no memory text: 4-way within a few points of text notes on dev and held-out (bar missed on held-out by 1–2 questions in Previous and Alias). Open generation: values as good as notes, when and where behind, because time and place are only in the moments' header rows. Next: carry the environment's stamp as a tiny text tag with the moments (the stamp is environment data, not memory content), or train the read on when/where.

**E16–E17 (2026-10-18): time and place.** A bare stamp tag with the moments fixes open when/where (E16) but pulls some value answers toward it (held-out Previous 98 → 81). Sending the tag only when the question asks when/where (E17, lexical cue) passes on both sets: open-generation mean 88.4 / 84.6 (dev / held-out) vs text notes 89.6 / 88.9, with the memory's content coming only from the model's own states.

**E18 (2026-10-18): dreams from moments.** Night-0's consolidation with the teacher reading the fact's moment (no text) instead of its statement: cue gain +15.6 vs +21.1 (ratio 0.74, bar 0.75), never-trained paraphrase +14.4 vs +12.2 (1.18), both drift-safe. The moment teacher passes fewer cues (28 vs 46) yet transfers better. The night itself is still weak (neither reaches +30 on cue); the bank night needs the trained read, LoRA or more cues, not a different teacher.

**E19 (2026-10-18): the night writes.** Training the read together with the bank (night-0's stated next arm) makes a night of latent distillation write 30 facts into the weights: memory-off recall +34.4 on the trained cue, +26.7 on a never-trained question, untrained facts flat, ordinary text unchanged — past night-0's pre-registered bar. From moments instead of text: +24.4 / +25.6 (transfer equal, cue short; the moment teacher passes fewer cues, 28 vs 46).

**N1 (2026-10-18): moments reach the same neurons as text.** Read through the model's own MLP neurons (SwiGLU activations at the answer row, blocks 23–31; after Cammarata 2026), what a moment adds through the trained K/V read aligns with what the turn's text adds: Δ-cosine 0.50 (untrained read 0.40, another question's moments 0.33), peaking at block 27 (0.64). About a third of the alignment is a generic "memory present" shift; the rest is specific to the memory. Raw similarity was too saturated by the shared question to show this (N1).

**E21 (2026-10-18): no summary rows in 360M moments.** Keeping only punctuation and turn-end rows (29% of a moment) leaves recall at chance; dropping exactly those rows (keeping 71%) loses nothing. At layer 22 of the 360M model the memory sits on the content tokens. Compression has to come from elsewhere (fewer content rows chosen by attention mass, a bigger model where the summary motif may hold, or a read trained on compressed rows).

**L3 (2026-10-18): coreference isn't in Jacobian space.** The untrained Jacobian lens (reverse mode, 3B, 160 × 64-token corpus) reads the referent's name from the "She" row at 49–55% (chance 50) across layers 16–30; P1's *trained* linear map found 64–77%. The referent is encoded, but not along the directions that make the model say the name. So Jacobian-space keys can't replace write-time coreference; the lens remains a candidate monitor (what an injected memory pushes toward) and a guide for write directions.

**E23 (2026-10-18): tiering works, surprise doesn't rank importance.** With a fixed 30% row budget, keeping the salient events' moments whole (benchmark labels) holds them at full-memory recall while routine events fade: the lossy-but-tight-where-it-mattered memory works. Ranking by the model's per-token surprise instead does worse than uniform: routine sentences ("Kofi had beans for lunch") are more surprising per token than life events. Importance needs another signal (the model's judgement of the event, affect, later use), tested next.

**E24 (2026-10-18): the model can judge what matters.** The 3B model's major/minor judgement puts all 96 salient events in the vivid tier (per-token surprise: 25), and at a ~30% budget those events keep full-memory recall (77 vs uniform 60 on 4-way; open 76 vs 38). Routine events fade to 38 (uniform 85). The pre-registered bar fails on budget overrun (32.3%) and on the routine clause (which the label oracle also fails): the signal is right, the fixed-25% vivid tier is the wrong policy.

**E25 (2026-10-18): lossy memory, tight where it mattered — passes.** Vivid tier = every turn the 3B judge calls major (margin > 0: 96 of 96 salient turns, 0 routine, 0 filler), row-capped at 25%. At 29.6% of rows: salient 4-way 77.1 / open 76.0 (= FULL; UNIFORM 60.4 / 37.5), routine 52.1 / 32.3 (= the label oracle). Exploratory JUDGE-MAJOR-60 (vivid turns keep their top 60% rows): salient 76.0 / 66.7, routine 70.8 / 42.7 — a better balance at the same budget. Prediction for JUDGE-MAJOR-60 (≈ 72 / 65) was close on salient, too pessimistic on routine.

**D1/D2 (2026-10-18): drift, done fairly.** E11/E20's drift compared memory against no context at all; any prefix lowers an unrelated sentence's NLL (3B: −3.2 nats for neutral text), so that test measured context, not harm. With neutral context present (D2), the trained K/V read shifts unrelated text by +0.037 nats on 360M (passes, bar +0.05) and +0.136 on 3B (fails; untrained +0.124, text notes −0.26). On 3B the projected prefix itself costs ~0.13 nats off-cue: the read needs a gate, or recall must return nothing when nothing is relevant.

**M1/M2 (2026-10-18): the mechanism tier.** M1 (2-block Llama toys, 5.6k–21k parameters, trained by the new `GptModel::lm_grads`) never learnt in-context recall (≈ 42% plateau at both sizes; the moment read kept ~75% of it): void, M1c diagnosing. Following ARC's AlgZoo (explanation = a mechanistic estimate of accuracy, judged against sampling over noisy models), M2 builds the read at a size that can be explained: one attention head over stored rows (E[key] + E[value]), 384 parameters, learnt exactly (100% over all 1.15M worlds; query–key margin 3.8 > value leakage 1.7). Three estimates of the accuracy of 20 noisy copies (σ 0.1, 95–100%): "attention is perfect" (E0) edges sampling at 64 units; a Gaussian sum over distractors (E1) loses badly (MSE 18.6 vs 0.17 ×10⁻⁴); "one bad distractor at a time" (E2) beats sampling 5× (0.021 vs 0.103 at 7168 units). The read's failures are single-row events, and that account predicts them.

**F1 (2026-10-18): weight noise (Hilton's knob) on 360M.** Multiple-choice recall is untouched up to σ 0.01 for notes and moments alike, so the pre-registered bar passes without telling anything. In open generation at σ 0.01, text notes lose 17 points (91.7 → 74.7) while the moment read loses 5 (80.7 → 75.6), whether the moments were written by the clean model or by the noisy one (no writer/reader mismatch; stored rows move 5%). Reading memory as the model's own states is the more noise-robust path.

**T1/T1b (2026-10-18): when is on the model's own axis.** After "When Models Manipulate Manifolds": at layer 22 of SmolLM2-360M the seven weekday means run in order around a circle (PC1–2, 59.7% of their variance). In stored moments, the header's day-word row reads the day perfectly (100%; the header *mean* reads nothing, because the place phrase dominates it), and shifting only that row inside a 3-dim day subspace moves 87.5% of When answers to the target day (random 3-dim shift of equal norm: 0%). Time can be kept, compared and edited as ~3 native coordinates; the content rows carry almost none of it (21%, chance 17), which is why E15's open When answers needed the stamp.

**R1 (2026-10-18): real conversation (LoCoMo, 10 conversations, 5882 turns, 1444 questions).** What the generated worlds hid: with two speakers, every turn names one of them, so the entity index's candidates are 56% of the conversation and narrow nothing; the write-time update judge would need 1.7M comparisons. Evidence coverage@10: BM25 49.0, our 360M MaxSim 43.3, index→MaxSim 43.0 (random 1.9); multi-hop 6–7 for all. 3B reader token F1: none 8.6, oracle evidence 44.3, BM25 22.9, ours 22.0. Next: retrieval that beats keywords (fusion, 3B keys, topic/event structure instead of person-only entities), a judge with a bounded comparison set, and multi-hop recall.

**J0 (2026-10-18): no J-space at 360M.** Full reverse-mode J at layer 22 (31 min on CPU). A 25-atom non-negative code over the J-lens vectors explains 4.8% of a moment row's variance (random dictionary 30.3%, logit lens 15.3%), readouts are barely peaked (excess kurtosis 0.7), and an answer value just said ranks ~14k of 49k. Consistent with L3; the workspace paper's structure is not visible at this size, so J-space memory (J1) waits for a 3B check.

**D3/D4 (2026-10-18/19): what the 3B drift is.** Not the attention sink: giving the model its own start-of-text K/V row before the memory changes the drift from +0.136 to +0.125. A fixed logit bias on the memory rows trades smoothly: β −1 +0.094 (recall 99.7), β −2 +0.056 (97.6), β −4 +0.013 (93.1). The cost is plain attention mass on memory rows; a cue-independent gate can't remove it for free.

**Refactor regression (2026-10-19).** After the integration pass (bench crate split, budget/read traits, `MemoryModel`, own facets), E8 held-out on 360M with the 3B judge reproduces every recorded row exactly (NONE, AGENT, ORACLE-1, IDENTITY+UPDATES; raw and evidence recall), and E23–E25 reproduces `result_e25.txt` byte for byte.

**J0b (2026-10-19): 360M has a J-space, and its content forms late.** Replicating the open recipe (eliebak.com/viz/jspace-open-v2: WikiText, 4096-token dictionary, all layers in one reverse sweep): a CKA block map splits SmolLM2-360M into input (blocks 0–8), middle (9–22, depth 0.31–0.72; median 87 effective directions) and output (23–30). The paper's two-hop test (is the unspoken intermediate in the lens?) finds it in the J-lens top 10 at 50–69% of prompts in blocks 26–29 versus 0–12.5% for the logit lens, and at ≤ 3% anywhere in the middle band. J0 measured block 22 — the band's last layer, before any content is sayable; the content tests move to blocks 26–29.

**J0c (2026-10-19): what was read is not in the workspace.** At 360M's content blocks (26–29), a stored turn's value is in the J-lens top 25 at most 11.7% of the time after it is said (logit lens 7.4%), and the pronoun's referent is at chance (51–56%). The same blocks put two-hop intermediates in the J-lens 50–69% of the time. As the workspace paper's §3.5 predicts, reading is automatic: the information stays in the residual (the K/V read retrieves it) but enters the J-space only when a task asks for it. A J-space memory has to be written when something asks — at the cue, or with a "remember this" at write time — not by compressing what reading left.

**J2 (2026-10-19): is a recalled memory felt?** The workspace paper's tests at the question, memory as E11's moment K/V read, as notes, or none. *Flexible* (F3): a remembered city or car make is used as an argument it was never stored with ("which country"): 75.0% through moments, 82.0% through notes, 25.0% without. *Reportable* (F1): the unsaid city surfaces at blocks 27–30 — more through moments than notes in the J-lens (55 vs 24% at block 29) — but the logit lens sees it equally (55%), and on WikiText the two lenses agree on the next token at every block (motor onset 30): at 360M there is no J-specific workspace code at the question to be in. *Causal* (F2): swapping the city's J-coordinates for another's at blocks 26–29 moves the country answer 17% of the time through moments, 8% through notes (random pair ≤ 2%, logit-lens swap ≤ 8%): real but small. *Provenance* (F4): no remember-vs-notes signal. FELT: NO, as predicted; the next step is the 3B test, with a cheap J validated against 360M's.

**W1 (2026-10-19): where a moment should be taken.** Linear probes (ridge, fit on training timelines, tested on E8 dev worlds) of a turn's own rows, header excluded, at every 360M block. Averaged over the turn, day and place are weak everywhere (≤ 53 / 63%, chance 17 / 25). The turn's closing row carries them strongly: place 88% from block 1, the day 91–94% only from block 28 (81% at 24, ≈ 46% at 15–23). The nulls hold (shuffled labels and header-absent at chance; paraphrased header 30–45%). By the pre-registered rule the write site is block 31 and the gate FAILS: with six turns from other days mixed in, the untrained K/V read answers when/where near chance at blocks 16, 22 and 27 alike (17–30%), so recall could not arbitrate. E11's 98% on When had only the resolved turns in memory. So the day is bound late and into a turn's last row, and the bench's block 22 sits in a dip. The 3B site is not chosen from this.

**J0d (2026-10-19): a cheap J, not yet trusted.** J from 8 × 64 tokens instead of 16 × 128 (41 min instead of 2.7 h on 360M) finds the same band (8–22 vs 9–22) and reproduces J2's F1 within 6 points. But it reads two-hop intermediates 12–16 points weaker at blocks 27 and 29, so by the pre-registered bar it is not trusted for 3B. A middle setting (16 × 64 or 8 × 128) would need its own pre-registration; 3B J-space work is gated by W1 anyway.


**R4 (2026-10-19): structure at write time, on real conversation.** Three write-time changes, each behind a trait. *Time* (`TimeResolver`, rule-based English): relative expressions are resolved against the session date when a turn is stored and kept beside the words ("yesterday (7 May 2023)"); on LoCoMo's 320 temporal questions the 3B reader's F1 rises from 20.0 to 30.3 on BM25's top 10 and from 26.7 to 42.3 on the evidence turns (wins:losses 130:21), and token F1 understates it (a correct absolute date scores below the relative gold phrasing). *What, not who* (`Topics` + `TopicIndex`): turns indexed by content words with names removed, and the people a question names as an idf weight instead of a filter, cover the evidence of 55.4% of questions in the top 10 (BM25 49.0, R1's person index 43.0; multi-hop 7 → 13); reranking those candidates with 360M MaxSim lowers it (51.5). *Bounded judge* (`with_judge_bound(10)`): 102,560 judge comparisons on LoCoMo instead of 1.7M, and on held-out E8 identical results at k = 10 and k = 1; but picking the top 10 still costs 1.7M cheap similarity evaluations, so candidates should come from the topic index next.

**R2 (2026-10-19): fusion beats keywords.** On LoCoMo, MaxSim keys from SmolLM3-3B's states alone cover the evidence of 48.0% of questions in the top 10 (BM25 49.0, 360M keys 43.3); reciprocal-rank fusion of the two, 54.3; adding each fused hit's next turn (the answer often follows the mention), 57.5 (@25: 66.2), at the cost of multi-hop (10.3 → 6.7). The 3B reader's F1 on that top 10: 26.4 vs BM25's 22.9. R4's topic index (55.4) and this fusion are independent and should stack.

**D5 (2026-10-19): a relevance threshold on recall can't gate the 3B read.** The library now has a `Relevance` gate on recall (`recall::MinScore`, `recall::AboveStore`; `Agent::recall_relevant`, `MemoryChat.relevance`): nothing admitted, nothing injected. On 3B (keys at layer 34, E20's read), unrelated sentences score *higher* against the store than E9's questions do against their answers (AUROC 0.29 dev, 0.67 held-out; as z over the store 0.58 / 0.75): off-cue declaratives near-paraphrase the stores' distractor turns, questions are short and mostly function words. Thresholds that bring drift under +0.05 shut out the questions (best: z ≥ 2.5, drift +0.038, oracle recall 50 vs 99.7). Retrieval similarity isn't relevance; the gate needs a calibrated signal (what the cue asks about, or a learned relevance head), and the read has to be quiet when handed something beside the point (D6).

**D6 (2026-10-19): the 3B read learns to stay quiet.** E20's off-cue replay never showed the read the case D2 measures: its filler sentence had nothing before it, and on 3B any prefix is welcome context there, so the plain-model teacher rewarded being read. Fine-tuning E20's read for 600 steps with off-cue replay *in context* (neutral sentences, then an unrelated one, memory present, teacher = the plain model on the same text; 3 of 8 per batch, plus 2 E20-style off-cue and 3 on-cue) and a learned per-layer gate (`kv_read::KvGate`, the memory logit bias, gradchecked) passes: drift +0.028 dev / +0.008 held-out (E20 +0.136 / +0.104), recall 100 dev (E20 99.7), 95.8 held-out (E20 96.9). The gate is unnecessary: the same projections without it drift less (+0.018 / +0.001) and recall as well (100 / 97.4). Quietness is cue-dependent and lives in the projections; it came from showing the read the right off-cue situation, not from turning memory down. Next: the same recipe for 360M (to confirm it doesn't cost 360M recall), and with context before on-cue questions too.


**R3 (2026-10-19): spending the 3B model at read time beats keywords on LoCoMo.** BM25 first stage (R2 had not run). A prompted 3B relevance judge (log P(yes) − log P(no), 4 generic shots) over BM25's top 30 lifts coverage@10 from 47.8 to 55.8 on R1's 400-question subset, 98% of its ceiling (BM25@30 56.8). One 3B-written follow-up query from the first 5 found, merged to 10, lifts coverage on all 1443 questions from 49.0 to 53.2 and multi-hop evidence recall from 21.0 to 26.9 (multi-hop coverage 7.1 → 10.3); it was predicted to hurt. Both together: 58.0, past the rerank ceiling. Reader F1: BM25 22.9, rerank 25.3, rerank+follow-up 26.0 (paired +3.1 ± 1.1); oracle 44.3, so the reader converts +10 coverage into only +3 F1. Mechanisms: `modgrad_lm_memory::rerank` (`Rerank`, `FollowUp`). Next: a wider candidate pool for the judge (its ceiling binds), and where the remaining 18 F1 to oracle goes (reader vs retrieval).

## 15. The learned stage: memory as a change of weights (2026-10-19)
Tommi's decision. The symbolic route (moments stored and read back into a frozen model, §12–§14) was the first stage of "symbolic structure first, learned stages later". It is done well enough to be the scaffold. Memory proper is meant to be a network whose weights change with experience, so that the changed network *is* the memory. (The J/W/R experiments above cite "§15"; they belong to the §14 log, and their results stand.)

**What stays.** The symbolic index (who, when, which value is current) stays as the reference the learned memory must match. J2's felt test (F1–F4) stays as the acceptance test, with one item added: "when did I learn this", since consolidation into weights tends to turn episodes into facts ("I know X") and lose when and where. W1, R3 and D6 run to completion.

**What has already failed, so it isn't repeated.**
- §10.5 `ctmlm_toy`: CTM slots rewritten every chunk did not learn variable-delay recall.
- §13 M1: in-context toys plateaued at ≈ 42%.
- E9/E10: a one-layer read over stored states carries a salient label, not a specific value.
- Outside this repo, nanoctm (Qwen2.5-0.5B + CTM): facts were recalled after `compact_memory`, but sequential compacts all wrote to the same 2–3 directions of a rank-65 c_proj. Its plastic A/B pathway was zero-norm (both factors initialised at zero, so neither got a gradient), and writes landed in the main weights.

The common failure is overwrite: in slots, in activations, then in weights.

**S1 first, everything else after.** S1 tests sequential forgetting (pre-registered in `s1_forgetting.rs`). Write facts one after another into a plastic pathway, then measure how well the early facts are still recalled after N later ones, and what the writes cost the model elsewhere (NLL drift). Arms:
- naive writes to the main weights (the nanoctm failure);
- a persistent LoRA pathway;
- a plastic matrix whose writes are projected away from earlier writes' input directions (null-space).

The in-tree gated-delta memory (`modgrad-memory::gated_delta`) is a CTM-substrate module whose state resets per sequence. Wiring and persisting it into the LM is its own step and is not assumed here. Until one arm passes S1, architecture choices are open. After an arm passes, F1–F4 run on it with no replay and no stored moments in context.

**Open decision (Tommi's): continuous or night-only weight change?** §9's invariant ("weights change only at night", `Day: &Weights`, `Night: &mut Weights`) forbids a weight that changes with every experience. My proposal is two tiers, with one writer and one clock per tier.
- **Fast plastic tier.** Small, keyed, episodic. Day holds `&mut FastWeights` and writes with every experience, with when/where in the write's key. It is bounded (decays or is evicted) and versioned like episodes.
- **Slow tier.** The LoRA/semantic weights of §9.1, which only Night writes, consolidating from the fast tier and the episode log; the fast tier is then cleared or decayed.

The borrow checker still enforces the core of §9 (one writer per weight set, no overlap between a writer and its consolidator). Its letter, "only at night", becomes "slow weights only at night". This overrides §9 for the fast tier and needs his OK. S1 doesn't depend on the answer: it measures whether any plastic tier survives sequential writes at all.

**Decided (2026-10-19, Tommi): two tiers.** Day writes a fast plastic tier with every experience, with when/where in the key. Only Night writes the slow weights, consolidating the fast tier and then decaying or clearing it. This overrides §9.1's "weights change only at night" for the fast tier only: `Day` holds `&mut PlasticWeights` and `&Weights`, `Night` holds `&mut` both, and they never overlap. The tier sits between Episodic and Weights in [memory-tiers.md](memory-tiers.md). Its link to the CTM is the existing one: at episode start, recall from it (and `EpisodeStore`) seeds the CMM bank (`Reset::Seeded`). F1–F4 are eventually measured on that CTM path too, not only on the frozen LM. Which pathway the tier uses is S1's answer.

**The plastic tier's test plan (2026-10-19, Tommi): three gates, in order.**
1. **S1:** the tier survives later writes, as pre-registered.
2. **His properties of 2026-10-09** ([AFFECT_AND_EPISODIC.md](../AFFECT_AND_EPISODIC.md) §7 #1–7), applied to the plastic tier: single-facet recall, temporal contiguity, emotional enhancement, pattern separation, encoding specificity, reconsolidation, payoff.
   - His rules hold: memory on vs off, held-out material, across restarts, pre-registered effect size, ≥ k seeds (init, not only order), material hash-disjoint from everything stored, a fixed logical clock.
   - Reconsolidation (#6) here means that recall is itself a small Day write to the plastic tier: it strengthens the trace and binds the current context, while keeping the original trace and its when/where. It is checked S1-style: recall fact 1 twenty times, then test fact 1, its original "when learned", and facts 2–64.
3. **F1–F4,** the felt test (J2), on the tier with no replay and no stored moments in context.

Tommi knows this route may not work and prefers it anyway: a well-measured negative is an acceptable outcome.

**S1 (2026-10-19): only a write kept off earlier writes' directions survives.** 64 facts written one after another into the MLP down projections of blocks 12–19 (360M, 4 orders). Main weights: the first 8 facts at 31% after all 64 (27.7% of all). A persistent rank-8 LoRA: 18.8% and the general text ruined (+1.4 nats). A full-rank plastic matrix whose every gradient is projected off the input directions of earlier facts: 100% of the first 8, 98.4% of all, and general text slightly *better* (−0.05). The plastic tier's overwrite problem is solved by the null-space write. But in every arm a written fact completes the sentence it was written as and does not answer a question about it (paraphrase recall 15–18%, chance 10): carving facts in by gradient is not yet memory the model can use. That is the gap the rider (§16) and a plastilin-style write — residue from riding, not facts hammered in — are meant to close.

## 16. The rider: prompting the frozen LM through the CTM (2026-10-19)
A CTM + CMM brain rides the frozen LM (`rider.rs`, `ctm_chat`). Each 32-token chunk of what is said goes through the LM's lower blocks to its block-22 states. The brain ticks over them, carrying its state and CMM bank from chunk to chunk, and writes 8 slots. The slots enter every upper block as a K/V prefix through that block's own wk/wv (E11's read). The LM's own context holds only the current prompt.
- **The write is a pointer.** Each slot is a softmax blend of the chunk's own rows, plus a learned correction that starts at zero, so slots are states the LM produced.
- **C0:** the LM reads a slot well only when it is close to one real state. Real rows give 98.8, 8 segment means 68.8, one mean 44.5. So the pointer starts sharp (temperature 0.1).
- **The training signal is dense.** The gradient reaches the slots through the frozen upper blocks (`kv_student_row_grads`, FD-checked) and the brain through its tape. The teacher is the LM reading the lived conversation (E9/E11), with off-cue replay (D6).
- **C1 (a whole 60-turn timeline into 8 slots): no.** The gate stayed flat at 0.12, so only the last chunks survive. This is the 2026-10-11 pilot's failure mode.
- **C2 (the one conversation that holds the answer): yes.** Recall goes 24.2 (no memory) → 46.1 (untrained) → 59.4 (trained) vs 22.3 with another conversation's slots. When goes 25 → 92, and the gate learned (0.12 → 0.22).

The CTM now measurably changes what the frozen LM says. Next steps:
- lengthen the horizon (2, 4, 8 conversations) and watch the gate hold;
- more seeds;
- the slot read in open generation, not only 4-way.

**C3/C4 (2026-10-19): the rider speaks in chat format.** Chat turns, chat prompts, and open generation scored as "is the gold value in the first 12 tokens".
- **8 slots:** each slot is one token's state (the pointer goes one-hot). They steer the 4-way choice weakly (32.0 vs 23.4) and never get the value said (1.6%).
- **32 slots:** 4-way 68.4 (Where 100, When 93.8) vs 26.2 with another conversation's slots, and the LM *says* the remembered value 28.5% of the time vs 2.0 without memory and 5.5 with the wrong slots.

Capacity, not the read, was the bottleneck.
