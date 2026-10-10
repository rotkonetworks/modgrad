# Memory for a frozen LLM

Status: design, 2026-10-10. Goal: a frozen language model that remembers situations across context windows and turns repeated experience into skill, as the substrate for general intelligence. Builds on `memory-tiers.md`, `AFFECT_AND_EPISODIC.md`, `brain-graph.md`.

## 0. The claim, and how it could be false
A frozen LLM plus (a) a constant-size, self-rewriting working memory, (b) a sparse episodic store, and (c) sleep consolidation behaves like a learner: it uses one exposure, it carries context past its window, and what recurs becomes competence without forgetting.
It is false if, at equal compute, any tier fails to beat its ablation on its pre-registered test (§9). A tier that fails is removed, not tuned until it passes.

## 0b. Research position and tier plan (revised 2026-10-10, after E1/E2)
**A frozen LM gains a hippocampus–neocortex loop whose memory is trained oracle-free by the LM's own predictions, and every part is judged by behavioural tests against the best known simple method.**

Known-good methods are the defaults. Our bets replace them only by winning a pre-registered test, and each bet carries a retirement condition.

| Tier | Known-good default (built first) | Our bet | Test (pre-registered) | Retire the bet if |
|---|---|---|---|---|
| Episodic index | late interaction (token MaxSim), training-free: **E2 recall@3 97.8%** | CTM iterative recall loop (recall → think → re-query) | E2b: no shared surface tokens, person by description (two-hop) | the loop doesn't beat single-shot late interaction on E2b |
| Episodic read | paste recalled text (**E1 text-oracle 97.8%**) | none | — | — |
| Compressed working memory (replaces the far KV cache) | fixed-rule fast-weight write (Gated DeltaNet / Infini-attention) into the NoPE layers' native K/V space | CTM adaptive-compute writer: thinks longer on surprising evicted chunks (uses the proven run-longer property) | E3: long-document perplexity + needle at a fixed memory budget, between window-only and full-cache bounds | it doesn't beat the fixed-rule writer at equal memory and compute |
| Compressed read | the frozen LM's own attention at NoPE layers (**E1 untrained K/V-oracle 63%**: readable with no training); cheap upgrade = learned per-layer gate (Memorizing Transformers) | none | — | — |
| Consolidation | LoRA replay above the key layer, accepted by a held-out gate | none (affect-prioritised replay is a test, not a claim) | E5: memory-off recall rises, held-out LM loss doesn't | — |
| Affect | rule consumers (encoding strength, replay priority, write bias) | none (surprise-driven writes are known: Titans) | E6: zeroing affect changes what's remembered | the signal is decorative → cut |

Consequences for the earlier sections:
- **Text and K/V reads serve different tiers.** Episodic recall is read as text. The compressed tier, which has no text, writes into and is read from the NoPE layers' native K/V space through the LM's own attention, so no cross-attention bridge is needed there. The only learned part of the compressed tier is the *write*. (§2 `BridgeRead` is deferred.)
- **Training the writer:** first a compression proxy (reconstruct an evicted chunk's NoPE K/V from the fixed slots, using cached K/V so the LM runs once per dataset), on synthetic long-context tasks. LM-loss fine-tuning comes later, on GPU.
- **Precision:** the design is precision-agnostic (`EncoderId.precision`). Q4 on GPU is pursued only if the resident path already handles SmolLM3's NoPE layers, GQA and tied embeddings; otherwise generation uses a host KV cache on CPU.
- **First visible capability, built from known-good parts only:** tell it things → close → reopen → ask → a *generated* answer (late-interaction recall + text read + host KV-cache generation). Novel parts are then swapped in one at a time against this working baseline.

### 0c. Memory must be felt, not read (revised 2026-10-10, supersedes the "Episodic read" row)
Pasting recalled text is RAG. The model reads a description of its past, in the third person. Text read is kept only as an oracle ceiling arm, never as the product path. The product path is **reinstatement**: the past re-enters as the model's own internal state.
- **Trigger (CRI, `filter.rs` lineage):** each turn, the cosine between the current hidden state at `L_key` (centred) and the stored episode states. An episode fires spontaneously, with no query and no retrieval call, when its gate is open: `g = clamp((cos − θ)/(1 − θ)) × strength × fade × f(valence)`. The late-interaction index (E2) only narrows which episodes are candidates.
- **Reinstate (state, not tokens):** inject the fired episode's stored NoPE K/V scaled by `g`, and/or add its stored centred hidden state into the residual stream at `L_key` scaled by `g` (activation steering). The old `EpisodicFilter` logit biases stay banned here; logit nudges are reserved for hard constraints.
- **Episodes are first-person:** the agent's own turn (its input, its output, the reaction that followed) plus its interoception at the time (its own NLL/surprise). Third-person fact sets test only the index.
- **Acceptance tests (both need the episode's state, and both disappear under ablation):** (1) *familiarity*: "Have you encountered this before?" scored yes/no by log-prob, with the episode's own state vs a matched novel episode's state vs none; (2) *affect re-induction*: reinstating an episode encoded under high surprise or a negative reaction shifts current behaviour (entropy, choice of a cautious option) in that direction with no text saying so, and zeroing the affect tag removes the shift.
- These are the causal signatures of felt memory. They are not a claim that the model feels.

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

## 9. Experiments (original list; superseded by the §0b tier table where they differ)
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

## 13. Concrete software design

### 13.1 Crates
| Crate | Change | Why there |
|---|---|---|
| `modgrad-transformer` | `Block::forward_seq_mem` + `MemKv` | the only place K/V exist; one entry point, `forward_seq` = `forward_seq_mem(.., None, None)` |
| `modgrad-memory` | `Episode.kv: Option<KvRef>`; `WorkingMemory` over `gated_delta` | the store and fast weights already live here |
| `modgrad-mouth` | unchanged (`facet::LmFacetEncoder`, `Bridge`) | reused by `KeyTap` and `BridgeRead` |
| **`modgrad-lm-memory`** (new) | the system: lm, tap, read paths, turn protocol, affect, sleep, benches | depends on transformer, memory, mouth, io; nothing depends on it |

### 13.2 `modgrad-transformer`: the one new entry point
```rust
/// Memory keys/values prepended to one layer's attention. Every query row
/// attends to all `n` memory rows (no causal mask over memory), then to its
/// own causal context. Shapes: `[n × n_kv_heads·head_dim]`.
pub struct MemKv<'a> { pub keys: &'a [f32], pub values: &'a [f32], pub n: usize }

/// This layer's post-projection K/V (post-norm, and post-RoPE where it
/// applies), for storing an exchange.
pub struct KvCapture { pub keys: Vec<f32>, pub values: Vec<f32>, pub rows: usize }

impl Block {
    pub fn forward_seq_mem(&self, h: &mut [f32], segs: &[Segment], rope: &Rope, lambdas: &Lambdas,
                           mem: Option<MemKv<'_>>, capture: Option<&mut KvCapture>,
                           saved: Option<&mut BlockSaved>);
}
```
Tests: `mem = None` is bit-identical to today's `forward_seq`; a single memory row with a very large key match puts ≈ all attention mass on it; capture → re-inject round-trips shapes. Guard: `forward_seq_mem` with `Some(mem)` on a layer where `use_rope` is true panics. The type-level guard is `NopeLayer` below; this is the backstop.

### 13.3 `modgrad-lm-memory` modules
```
src/lm.rs       FrozenLm { model: GptModel, tok: HfTokenizer, id: EncoderId }
                  fn hidden_at(&self, toks: &[u32], layer: usize) -> Vec<f32>
                  fn nll(&self, ctx: &[u32], target: &[u32], reads: &LmInputs) -> f32
                  fn generate(&self, prompt: &[u32], reads: &LmInputs, max: usize) -> Vec<u32>
                  fn capture_kv(&self, toks: &[u32], at: NopeLayer) -> KvCapture
src/tap.rs      NopeLayer(u16): fn new(cfg: &GptConfig, layer: usize) -> Result<Self, TapError>
                KeyTap { layer: usize, enc: LmFacetEncoder, readout: Option<KeyReadout> }
                  fn key(&self, lm: &FrozenLm, toks: &[u32]) -> Facet
src/read.rs     trait ReadPath { fn inputs(&self, ctx: &[u32], recalled: &Recalled) -> LmInputs; }
                TextRead | KvRead { at: NopeLayer } | BridgeRead { bridge: mouth::Bridge }
                enum LmInputs { Prompt(Vec<u32>), Kv { at: NopeLayer, kv: OwnedMemKv }, Bridge(..) }
src/wm.rs       WorkingMemory { s: GatedDeltaState, proj: WmProjections }   // constant size
                  fn view(&self) -> WmView<'_>          // immutable snapshot for reads
                  fn plan_write(&self, tap: &[f32], affect: Affect) -> Pending
                  fn commit(&mut self, p: Pending)      // the only mutation
                  fn cost(&self) -> Cost
src/affect.rs   Appraise { baseline: Ema } : fn appraise(&mut self, nll: f32) -> Affect
src/agent.rs    Agent { lm, key: KeyTap, store: EpisodeStore, wm: WorkingMemory,
                        read: Box<dyn ReadPath>, appraise: Appraise, dir: AgentDir }
                  fn open(dir, lm, cfg) -> Result<Agent>      // loads + EncoderId lock
                  fn turn(&mut self, user: &str) -> Turn       // §6 protocol
                  fn close(self) -> Result<()>                 // atomic persist
src/sleep.rs    trait Refine; KeyReadoutTrainer (E2); LoraConsolidator (E5)
src/bench/      facts.rs (E1/E2 generator), longdoc.rs (E3), multihop.rs (E7)
src/bin/        e1_read_path.rs, e2_keys.rs, …
```
`Turn { reply: String, recalled: Vec<EpisodeId>, affect: Affect, wrote: Option<EpisodeId> }` is returned for logging and tests; nothing about a turn is hidden state.

### 13.4 On disk (`AgentDir`)
```
manifest.json   { format: 1, lm: EncoderId, key: EncoderId, kv_layer, created }
store.bin       EpisodeStore (magic + version; refused + moved aside on mismatch)
kv/<slot>-<gen>.bin   KvBlob per episode (f16), deleted with its episode
wm.bin          WorkingMemory (persist v2, named fields)
affect.json     Appraise baselines
```
Writes go to `*.tmp` then rename. Startup refuses a manifest whose `lm` differs from the loaded model.

### 13.5 E1, concretely (`bin/e1_read_path.rs`)
- Data: 30 synthetic facts per set ("Mika's cat is called Pepper"), with entities drawn from name lists disjoint across sets; 3 sets.
- Session 1: one fact per turn (stored). Sessions 2–4: 30 distractor turns. Restart (`close` + `open`).
- Session 5: a paraphrased question per fact. Scoring is multiple choice by Lm log-probability: the correct entity vs 3 entities from other facts. No generation parsing, cheap, deterministic.
- Arms: `None`, `TextRead`, `KvRead(NopeLayer = first NoPE ≥ L_key)`. Rule from §9.
- Cost: the CPU Lm runs only short prompts. The key layer and K/V capture need only the layers up to the tap; answer scoring needs the full stack, done once per question per arm.

### 13.6 Build order (each lands with its tests)
1. `forward_seq_mem` + tests (transformer).
2. `modgrad-lm-memory`: `lm`, `tap`, `read::{TextRead, KvRead}`, `agent` without WM, `bench::facts`, E1 binary. Run E1.
3. `KeyReadoutTrainer` + E2.
4. `wm` over `gated_delta` + projections + E3/E4.
5. `affect` consumers + E6; `LoraConsolidator` + E5; CTM controller + E7.

## 14. Results log
- **E1 (2026-10-10, f32 CPU, 3×30 facts):** NONE 28.9%, TEXT 40.0%, KV 32.2%, TEXT-ORACLE 97.8%, KV-ORACLE 63.3%, recall@3 22.2%. Pre-registered: memory helps NO, KV vs TEXT no difference → keep TextRead. Retrieval is the bottleneck: pooled keys match a question to its statement 22% of the time. Untrained K/V reads work (63%) but lose to text (98%).
- **E2 (2026-10-10):** POOLED recall@3 22.2%, QA 40.0%; LATE (token MaxSim, training-free) recall@1 94.4%, recall@3 97.8%, QA 97.8% → LATE WINS. End-to-end cross-session recall works on name-sharing paraphrases. Caveat: lexical entity overlap; the descriptor/two-hop split (E2b) decides whether learned keys or a recall loop are needed.
- **E2b (stopped after set 0, direction change §0c):** with no shared name between question and fact, token MaxSim recalled the fact 0/30 (single and iterative). QA single 7/30, iter 8/30, oracle 30/30.
- **E3 (2026-10-10, ~700-token stream):** FULL 98.9%, WINDOW-64 22.2%, WINDOW-64 + 64 NoPE heavy hitters 24.4%, WINDOW-128 20.0% → NO DIFFERENCE. Training-free selection of the past (H2O) carries nothing about facts 400 tokens back. The compressed tier must be *written* (learned), not selected.
- **E4 (2026-10-10, familiarity, felt path):** the CRI cosine trigger separates experienced from same-template lures perfectly (AUC 1.000). The model's yes/no familiarity: none 0.500, KV reinstatement 0.464 (NO EFFECT), residual steer 0.614 (+0.114, passes the rule), text 0.457. Forced own − other is specific but small (≈ 0.1 nats). The trigger knows; the model barely feels it, because a raw stored state is not a value the downstream layers read. Caveat: weak probe (text is at chance too). → Next: episodic FFN neurons with *solved* values (§0d).

### 0d. Episodic FFN neurons (CRI moved from the logits into the residual stream)
An FFN layer is a key→value memory. Episodes add neurons at a middle layer ℓ without touching frozen weights: `Δh = Σ_e V_e · gate(cos(K_e, h_tok))`, gate = clamp((cos − θ)/(1 − θ)) × strength × fade × f(valence). Keys are the model's own centred token states (CRI trigger, per token). Values are **solved**, not copied: a few gradient steps on `V_e` alone (model frozen, `backward_seq_input` through the upper layers) so that the model predicts the episode's continuation from a cue with the episode's text absent; this is the model's own loss, no oracle (known-good: GRACE / memory layers). Our bet: a CTM writer that produces `V_e` in one pass, thinking longer on surprising episodes, retired if it doesn't match per-episode solving. Because the memory enters the representation, the remaining layers think with it (the CRI logit path's "knows Paris, says Tokyo" split can't occur). E5' test: cue → recall with no text in context, vs text read and vs raw-state steer; ablation = remove the neuron.
- **E5 (2026-10-10, episodic FFN neurons, hand-built):** none 28.9%, neurons 28.9%, ablated 28.9%, text-oracle 97.8% → NO EFFECT. Raw centred token states are near-collinear (calibrated margin 0.008), so the correct episode fired on 0/30 questions and half the episodes never fired on themselves. → The interface must be trained (§0e).
- **E6 (2026-10-10, trained adapter, SmolLM2-360M, 3000 single-example steps):** held-out templates: none 20.0%, adapter 21.1%, ablated 21.1%, text 86.7% → NO EFFECT. In distribution it learned only the category prior (NLL 8.3 → 3.0, but 10-way accuracy 6% with or without the target); attention on the target is 2× uniform and the null slot is unused. Retrieval was not learned at this budget. Next: E6b with a fast packed pipeline, batches, more steps, multi-head, and an in-distribution specificity gate before any held-out claim.
- **E6b (2026-10-10, memory read initialised from the model's own retrieval heads, block 23 heads 9/12/14/4):** in-distribution gate: trained head-init 51/100 with all episodes vs 6/100 with the target removed → SPECIFIC; from-scratch 6/6, untrained heads 5/5, none 5. First specific recall from memory with its text absent. Held-out templates (60 episodes): head-t 26.7% (removed 24.4%), none 20.0%, text 86.7% → NO EFFECT. Borrowing the model's own heads makes recall learnable; what's learned doesn't yet transfer to new templates/more episodes (2×2 diagnostic next).
  - E6b 2×2 diagnostic: training templates with 60 episodes 27 vs 9/100 (specific, halved); held-out templates with 16 episodes 25/90 (chance) vs 16/90 removed. Unseen templates are the main failure, episode count secondary → E6c: many templates, varied episode counts.
- **E6c (2026-10-10, 29 training relations, 8–64 episodes):** in-distribution 65 vs 9/100 (16 eps), 43 vs 13 (60 eps) → stronger than E6b. Held-out relations at 60 eps: 24.4% vs removed 18.9%, none 20.0% → NO TRANSFER (pre-registered). At 16 eps: 30.0% vs 14.4% removed. Name-swap diagnostic: name style doesn't matter (56 vs 12 with real names on training relations); unseen relations with synthetic names 36/90 vs 21/90. Partial transfer (~+15 points) at small memory, collapsing at 60 memories.
  - E6c diagnostics (post hoc): in-context ceiling (all episodes pasted as text) 71/90 at 16 episodes, 44/90 at 60 (the model itself struggles at 60). Head-c attention on the target from the question's last token, held-out relations: heads 0/1 at 38–45% vs a 6.2% uniform share at 16 episodes, and 12–15% vs 1.7% at 60. Retrieval transfers; the trained write doesn't (30% vs ceiling 79%) → E6d trains Q/K only and keeps the model's own V/O.
- **E6d (2026-10-10, Q/K-only training vs full, 270 held-out questions):** n=16: none 23.7%, QK 26.3% (removed 23.0%), FULL (E6c) 31.5% (removed 23.7%), ceiling 74.8% → NO TRANSFER for QK; FULL shows a small real transfer (+7.8 points specific, 15% of the gap to the in-context ceiling). n=60: all near none; ceiling 53.7%. A single-layer 4-head read is the limit; next candidates: native multi-layer KV at consecutive virtual positions (the untested known-good ceiling), and far more relation diversity (natural text).
