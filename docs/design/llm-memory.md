# Memory for a frozen LLM

Status: design, 2026-10-10. Goal: a frozen language model that remembers situations across context windows and turns repeated experience into skill, as the substrate for general intelligence. Builds on `memory-tiers.md`, `AFFECT_AND_EPISODIC.md`, `brain-graph.md`.

## 0. The claim, and how it could be false
A frozen LLM plus (a) a constant-size, self-rewriting working memory, (b) a sparse episodic store, and (c) sleep consolidation behaves like a learner: it uses one exposure, it carries context past its window, and what recurs becomes competence without forgetting.
It is false if, at equal compute, any tier fails to beat its ablation on its pre-registered test (§9). A tier that fails is removed, not tuned until it passes.

## 1. Objects
| Object | Changes | Clock | Owner |
|---|---|---|---|
| `Lm` (SmolLM3-3B) | never | token | frozen weights; `EncoderId` |
| `WorkingMemory` | contents every write; weights only in training | turn | fast-weight matrices, constant size |
| `EpisodeStore` | append/evict; facets updated by reconsolidation | turn → years | `modgrad-memory::episode` (exists) |
| `KeyReadout` (`refine`) | in sleep only, versioned | sleep | small learned map above the key layer |
| `Consolidator` | LoRA on MLPs above the tap, in sleep only | sleep | accepted or rolled back |
| `Affect` | every turn | turn | computed from the Lm's own prediction error |
| `Controller` | weights in training | turn | linear (baseline) or CTM block |

One object per row, each with exactly one clock. Nothing written on a clock is read earlier on the same clock.

## 2. The tap: where memory meets the Lm
Memory never edits the Lm's weights at inference, and never injects content through logits (logit nudges are reserved for hard constraints: CRI).
- **Key tap.** Facets are pooled hidden states at a fixed layer `L_key`, centred (`LmFacetEncoder::calibrated`), then passed through `KeyReadout`. Identity: `EncoderId { model, layer: L_key, precision, version }`.
- **Read tap.** Recalled memory enters through attention, the Lm's native content-addressed read. It's one trait with three implementations, swapped by experiments:
  ```rust
  trait ReadPath { fn read(&self, lm: &Lm, ctx: &Context, recalled: &Recalled) -> LmInputs; }
  struct TextRead;                 // recalled text prepended to the prompt (baseline)
  struct KvRead { at: NopeLayer }  // stored per-token K/V prepended at a NoPE layer
  struct BridgeRead { .. }         // gated cross-attention (zero-init α) at chosen layers
  ```
- `NopeLayer` can only be constructed for a layer whose config has no positional encoding (SmolLM3: every 4th). So injecting stored keys into a RoPE layer, where their baked-in positions would be wrong, is unrepresentable.
- **Invariant (bus stability).** Every trainable adapter sits *above* `L_key`. Keys stored years ago stay valid; changing `KeyReadout` bumps `version`, and sleep re-indexes the store.

## 3. Working memory: constant size, rewritten every turn
State: per head a fast-weight matrix `S ∈ R^{d_k×d_v}`, plus a CMM-style bank of `M_L` tokens for the controller. Size is fixed at construction (`cost()` reports it) and is independent of conversation length.
- **Write (gated delta rule):** `S ← α·S·(I − β k kᵀ) + β v kᵀ`. Erase what's stored under `k`, then write `v`. `α` (forgetting) and `β` (write strength) are produced by the controller from the Lm's tap state. This is `modgrad-memory::gated_delta` (exists, FD-checked).
- **Read:** `v̂ = S q`; the results go to `ReadPath` as extra keys/values or bridge inputs.
- **Controller:** `Linear` (Gated DeltaNet-style projections) is the baseline; `Ctm` (an iterative block with tested invariants, `brain-graph.md`) must beat it on E7.
- **Session boundary:** at session end a summary of `S` becomes a facet of the session's episode; the next session starts `Reset::Seeded` from recall. Within a session `S` persists across turns.

## 4. Episodic store
Exists (`EpisodeStore`): facets what / where / when / feeling / outcome, a fixed sparse index, partial-cue recall with a margin, an `EncoderId` lock, strength × recency eviction, atomic persistence with rejection on mismatch. Additions:
- `kv: Option<KvBlob>`: the NoPE layer's per-token K/V for the exchange (for `KvRead`), stored compressed and evictable independently of the index.
- `outcome` written on the next turn (what happened after), so recall can answer "last time I did X here, Y followed".

## 5. Affect, made causal
Interoception per turn from the Lm itself: `prediction_error` = mean NLL of the observed user turn under the Lm's prediction, relative to a running baseline. `Affect { valence, arousal, confidence }` follows `AFFECT_AND_EPISODIC.md` §2. Consumers, each a fixed rule first:
- encoding strength = 1 + arousal (exists);
- consolidation priority ∝ arousal × |valence| (replay sampling in sleep);
- working-memory write bias: β += k·arousal (surprising things get written).

Invariant: zeroing `Affect` changes at least one measured outcome (E6), or the signal is cut.

## 6. Turn protocol (the DAG)
```
snapshot = (WM.read_view(), Store.read_view())    // immutable views from turn t−1
query    = KeyReadout(pool(Lm.hidden(ctx, L_key)))
recalled = Store.recall(query) ∪ WM.read(query)    // reads use the snapshot only
out      = Lm.generate(ReadPath.read(ctx, recalled))
affect   = Appraise(Lm.nll(user_turn))             // interoception, this turn
commit:  WM.write(k, v, gates(affect)); Store.store(facets, affect); Store.set_outcome(prev, …)
```
Writes go to a `Pending` value that `commit` applies. A read on turn t can't see turn t's writes, by construction (`read_view` borrows an immutable snapshot).

## 7. Training: what learns, from what
The Lm is frozen forever.
- `KeyReadout`: oracle-free contrastive learning. Two views of the same text (span crops, token dropout) are positives, other texts negatives. Judged by the paraphrase test (currently top-1 7–12/20, confident 0–3/20).
- WM write projections + controller + `BridgeRead`: the Lm's next-token loss on text whose prediction needs information outside the context window (long documents chunked past the window; synthetic fact/distractor streams). Truncated BPTT over turns.
- No oracle labels anywhere. Every signal is the Lm's own prediction or a two-view consistency.

## 8. Sleep: consolidation
`trait Refine { fn refine(&mut self, day: &[Episode], heldout: &[Episode]) -> Refined }` (`Accepted | RolledBack`).
1. Replay episodes sampled ∝ consolidation priority; train a LoRA on MLPs above `L_key` to predict their content with memory **off**.
2. Accept only if memory-off recall of the day's facts rises AND general LM loss on a fixed held-out text set doesn't rise more than ε. Otherwise roll back.
3. Re-index if `KeyReadout` changed (version bump), and decay strengths.

## 9. Experiments (each pre-registered, memory on vs off, ≥3 seeds or ≥3 independent fact sets)
| ID | Question | Arms | Pass rule |
|---|---|---|---|
| E1 | Does reading through attention beat pasting text? | TextRead vs KvRead(NoPE), no training | accuracy on cross-session paraphrased facts after restart; win = > 5 pts and > 2σ |
| E2 | Do learned keys fix paraphrase recall? | pooled vs `KeyReadout` | confident recall on held-out paraphrases |
| E3 | Does constant-size WM carry information past the window? | truncated Lm vs + WM | LM loss on window-exceeding dependencies |
| E4 | Do the tiers complement each other? | WM, Store, both | gist tasks favour WM, exact facts favour Store, both ≥ each |
| E5 | Does sleep turn memory into skill? | before vs after sleep, memory off | day facts ↑, held-out LM loss ≤ ε |
| E6 | Is affect causal? | affect vs zeroed affect | recall of high-surprise events drops when zeroed |
| E7 | Does the CTM controller earn its place? | Linear vs Ctm controller | multi-hop questions (two facts combined) |

## 10. Compute
8 GB GPU, CPU, wasm. SmolLM3-3B in f32 is ~12 GB, so: CPU inference for the benchmarks (small, slow, fine), loading only the layers each experiment needs (`load_hf_llama_family(.., n_layers)`), bf16 on GPU later. Training touches only small parts (KeyReadout, WM projections, bridge, LoRA) and caches Lm hidden states once per dataset, so Lm forwards aren't repeated per epoch.

## 11. Invariants as tests (written before the code they guard)
- Read-before-write: a read on turn t can't observe turn t's write (compile-time via snapshot; a test that tries).
- Constant size: WM bytes identical after 10 and 10,000 turns.
- Bus stability: a fact stored before a sleep is recalled after it (keys still valid), or the version bump forced a re-index.
- NoPE only: `KvRead` construction fails for RoPE layers.
- No inference-time weight change: Lm and adapter weights are bit-identical before and after a session.
- Persistence: kill and restart mid-session; the store and WM reload, mismatched encoders are refused.

## 12. Order of work
E1 first: no training, it decides the read path. Then E2, which is the bottleneck. Then E3–E4 for the working memory. Then E5 sleep, E6 affect, and E7 the CTM. Each step lands with its invariant tests and its pre-registered result, and a tier that fails its test is removed.
