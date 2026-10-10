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
