# Affect and episodic memory: primitives and plumbing

Status: design, 2026-10-09. Nothing here is implemented unless the migration table says so.
House style follows `bio/pain.rs`: types first, every claim ends in a type, an invariant, or a test.

## 0. The one fact that drives this design

Every affect signal in the SDK today is driven by the **training loss**.
`Organism::after_batch` ticks homeostasis with `avg_loss`; `pain` measures loss against a
`LossBaseline`; `three_factor` uses externally supplied reward. isis passes output entropy,
which is closer to right.

A signal computed from the label does not exist at deployment, because there is no label.
So the current organism cannot feel anything while it acts; it can only be graded afterwards.
**Rule 0: affect is computed from signals the agent has at inference time. It never reads the training loss.**

## 1. Clocks

Three clocks. Every signal declares exactly one.

```rust
struct Tick(u32);      // inner CTM iteration
struct Sample(u64);    // one episode / one forward over an input
struct Sleep(u64);     // one consolidation cycle
struct PerTick<T>(T);  struct PerSample<T>(T);  struct PerSleep<T>(T);
```

- **Invariant:** an aggregate is converted explicitly between clocks (`PerTick<f32>` → `PerSample<f32>` via a named reduction). The surprise-vs-`receipt.loss` unit bug becomes a type error.
- **Invariant:** the store keeps a persisted logical clock (`Sample` count). It never uses wall time; `ReplayBuffer` does today, which makes replay order and tests nondeterministic.

## 2. Affect: a typed vector, computed internally

```rust
struct Interoception {          // raw internal signals, PerTick
    prediction_error: f32,      // SurpriseModel: predicted next state vs actual
    rpe: Option<f32>,           // BG critic: V(s') + r - V(s). None until a critic exists in the brain
                                // (the BG "value" binding is a label today; the VIN value is a separate planner)
    uncertainty: f32,           // policy entropy / exit-gate disagreement
    effort: f32,                // ticks used / tick budget
}
struct Affect {                 // PerSample, relative to running baselines
    valence: f32,               // signed, from RPE history
    arousal: f32,               // >= 0, from |prediction error| + |RPE|
    confidence: f32,            // 1 - normalised uncertainty
}
trait Appraise { fn appraise(&mut self, i: &[PerTick<Interoception>]) -> PerSample<Affect>; }
```

Affect is not a report. It is an input to exactly these consumers, each one a function of `Affect` alone:

| Consumer | Uses | Kind | Exists? |
|---|---|---|---|
| encoding strength of the episode | `arousal` | rule | new (store has `valence`/`strength` fields) |
| consolidation priority in sleep | `arousal × |valence|` | rule | `consolidation.rs`, rewire |
| learning-rate scale | `valence`, `arousal` | rule | `pain::lr_scale`, rewire input |
| tick budget (think longer when surprised) | `arousal` | rule | `surprise_tick_budget`, test-only today |
| retrieval cue | the whole vector | rule | new |
| insula input tokens | the whole vector | **learned** | new |

**Rule** consumers are fixed functions: testable now, no gradient needed. **Learned** consumers only matter once the brain has learned to use them, which trains through the multi-tick backward pass that is currently wrong (see §8).

- **Invariant (DAG):** within one tick, data flows Interoception → Affect → consumers. Nothing a consumer writes is read back into Interoception on the same tick, so there are no cycles.
- **Invariants inherited from `pain.rs`:** affect is relative to a running baseline, transient (decays to baseline), and monotone (pain never causes relief).
- **Welfare bound:** `valence` is bounded, decays without input, and some action available to the agent reduces it. Negative valence that the agent cannot act on is a configuration error.
- **Ablation test:** zeroing `Affect` changes at least one consumer's measurable output (memory strength, LR, ticks, recall). If it changes nothing, the signal is decorative and gets cut.

## 3. Region roles are types, and roles must be consumed

```rust
enum RegionRole { Input, Attention, Output, Motor, Cerebellum, BasalGanglia, Insula, Hippocampus }
enum Organ { Reflexes /* CRI */ }
```

This replaces `name.contains("hippocampus")` and the `cereb_idx` string search with `unwrap_or(4)`.

**Naming decision (2026-10-09):** the frozen expert model (SmolLM3 via `FrozenCerebellum`) **is** the Cerebellum. That is consistent with the biology: a language model is a next-token forward model, and its prediction error is the `prediction_error` input to `Interoception`. Through the bridge it also verbalises (the "mouth" job). For non-language domains the Cerebellum role is held by that domain's frozen predictor. One name, one job: predict, and report the miss.

| Role | Wired to | Earned-name test (delete the wiring → behaviour changes) |
|---|---|---|
| BasalGanglia | outputs V(s); the critic feeding `rpe` | value ablation changes RPE and the LR |
| Insula | receives `Affect` as input tokens every tick | affect ablation changes the motor output |
| Hippocampus | state seeded from the store before tick 0; output written back after the episode | memory on/off changes the decision on a recall task |
| Cerebellum | `SurpriseModel` (next-state predictor) | prediction ablation changes the tick budget |

- **Invariant:** a biological name with no consumer and no ablation test is renamed to what it does. Today `HippocampalCAM` (no callers), the VIN "hippocampus head" (label only) and the per-episode KV buffer fail this test.

## 4. An episode is bound facets; the index is not the content

```rust
struct EncoderId { model: &'static str, layer: u16, precision: Precision, version: u32 }
struct Facet<T> { enc: EncoderId, v: T }
struct Episode {
    what:    Facet<Vec<f32>>,   // pooled frozen-encoder (SmolLM3) states; NOT the final token alone
    where_:  Facet<Vec<f32>>,   // context: task, map, game phase, conversation/topic/speaker
    when:    Vec<f32>,          // temporal-context vector at encoding (drifts per Sample)
    feeling: Affect,
    outcome: Option<Vec<f32>>,  // what happened next. Written by the store at Sample t+1, the one
                                // deliberate exception to the per-tick DAG (it is a cross-Sample write)
    brain:   Option<Vec<f32>>,  // CTM state; advisory only, it drifts with training
    at: Sample, strength: f32, retrievals: u32,
}
struct Index(SparseCode);       // index = kWTA(P · concat(mask(facets)))
```

- **Index (pattern separation):** `P` is a **fixed** random projection, drawn once and persisted; `kWTA` keeps the top-k units (dentate-gyrus style). The index is computed from content, not drawn per episode, so a partial cue can reach it.
- **Masking rule (how "feeling alone retrieves the scene" works):** a cue projects the facets it has; absent facets are zeroed and their projection columns excluded from the norm, so matching uses only the present facets' share of the code. Pattern completion = attention of the masked cue code over stored codes, then the winner's full facets are reinstated.
- **Per-domain `what` encoder:** chess = the gym's 69-token board encoder; mazes = maze tokens (both deterministic and frozen, ideal `EncoderId`s); language = pooled SmolLM3 states. SmolLM3 is not in every loop.

- **Temporal context:** `c_{t+1} = ρ·c_t + (1−ρ)·f(input_t)`. Neighbouring samples are similar, so recalling one episode reinstates `when`, which cues its neighbours.
- **Retrieval** takes a partial cue (any non-empty subset of facets) and returns `Recall::{Hit{id, margin}, Ambiguous{top2}, Miss}`. It is attention over the index: pattern completion, best match with margin, **never a soft average**, so no hybrid memories. Consumers treat `Ambiguous` as `Miss`; it is logged for the pattern-separation test.
- **Invariant:** cue and stored facet must have the same `EncoderId` (model, layer, precision, version), or the match is refused. That is CRI's precision and backbone lock-in, enforced.
- **Invariant:** `what` is never the final-token state alone. CRI showed final-token states are dominated by local context.
- **Eviction:** reuse dead slots first, then the lowest `strength × recency` slot. Never evict by write pointer.

## 5. Ownership

- **One store:** `episodic.rs` implements `trait EpisodeStore { store, recall, evict, persist }`. `HippocampalCAM` and `ReplayBuffer` are deleted; prioritized replay becomes `recall` ordered by `arousal × |valence|` during sleep.
- **Reflexes are separate:** `trait Reflex` (CRI) sits at the mouth's logits, shares only `EncoderId`/the key encoder, and is used for hard constraints such as legal moves and formats.
- **Brain → mouth:** goes through the gated cross-attention bridge, never through logit injection.
  **Faithfulness gate:** swap the brain's state or affect → the mouth's explanation changes; change only the prompt wording → it doesn't.

## 6. Persistence boundary

| Survives across samples and restarts | Resets every sample |
|---|---|
| store + logical clock, affect baselines, temporal context, homeostasis, reflex bank | CTM activations, traces, per-episode KV buffer |

Persist with a format version plus every `EncoderId` used. On mismatch, move the file aside (`*.rejected`); never silently overwrite it. That logic already exists in isis `plural_nc.rs`.

## 7. Properties: tests that must fail on today's code

Each runs with memory on and memory off, on held-out material, across restarts.
**Pre-registered before running:** minimum effect size, ≥N episodes and ≥k seeds (seed changes init, not just data order), test material hash-disjoint from everything stored, and a fixed logical-clock schedule. Without that, the first "fingerprint" will be noise (see the 322-maze finding).

1. Single-facet recall: `where_` alone or `feeling` alone retrieves the episode.
2. Temporal contiguity: after recalling episode *t*, *t±1* is more likely next than *t±5*.
3. Emotional enhancement: high-`arousal` episodes beat matched low-arousal ones after N interfering samples.
4. Pattern separation: two near-duplicate episodes stay distinct (`Recall::Hit` gives the right one, margin > θ).
5. Encoding specificity: a matching `where_` at recall improves hit rate.
6. Reconsolidation: a recalled episode's facets update; an unrecalled one's don't.
7. Payoff: memory on beats memory off on a decision task where the answer was shown once, earlier.
8. Affect ablation (§2) and region ablations (§3).
9. Mouth faithfulness gate (§5).

## 8. Migration

| Component | Status | Action |
|---|---|---|
| `SurpriseModel` + `LinearSurprise` (`traits/surprise.rs`, `ctm/latent.rs`) | exists, unused in the brain | implemented BY the Cerebellum (frozen expert next-token/state surprise); feeds `prediction_error` |
| BG critic V(s) | **does not exist** in the brain (BG binding is a label; VIN value is a standalone planner) | new; `rpe = None` until then |
| `FrozenCerebellum` trait | frozen-LM mount | keep the name; SmolLM3 is the Cerebellum (predicts + verbalises) |
| `Neuromodulators`, `pain`, `Homeostasis` | exist, loss-driven | re-source from `Interoception`; keep the invariants |
| `surprise_tick_budget` | test-only | consumer of `arousal` |
| `episodic.rs` | being fixed on `fix/episodic-recall` | becomes `EpisodeStore`; facets, `Index`, `Recall` |
| `HippocampalCAM`, `ReplayBuffer` | no callers | delete |
| region name strings | string matching | `RegionRole` enum |
| CRI `EpisodicFilter`/`MemoryBank` | exists | `Reflex` trait, mouth-side only |
| SmolLM3 mouth + bridge | in progress (`feat/smollm3-mouth`) | `what`/`where_` encoder; faithfulness gate |

**Dependency:** anything learned through the multi-outer-tick brain gradient waits for the backward fix (see the SDK review). The store, `Appraise`, local rules and the frozen-encoder facets do not, so they can be built now.

**First slice (unblocks everything else, needs no brain gradient):** `Interoception` from `SurpriseModel` + entropy + effort (`rpe = None`), `Appraise` → `Affect` with the `pain.rs` invariants, the `RegionRole`/`Organ` enums, and the four **rule** consumers (encoding strength, consolidation priority, LR scale, tick budget), with §2's ablation test on those rule consumers. The learned consumers (Insula input, the brain using recall) come after the multi-tick backward fix. Until affect is computed at inference time and provably consumed, nothing above it means anything.

## 9. The bus: how modules talk to the frozen Cerebellum

The frozen Cerebellum's hidden-state space is the **bus**: one shared currency every module reads and writes. It is frozen, so it never drifts (memory keys and reflex triggers stay valid).
Connections are similarity-addressed (attention = normalised dot product). The modules on the bus are **not** all similarity layers:

| Module | Reads the bus by | Does | Writes |
|---|---|---|---|
| CTM core | gated cross-attention ("listening") | **recurrent thinking**: ticks, own state, decides (motor) | `ExpertMemory` tokens read by the Cerebellum ("speaking") |
| Hippocampus | cosine over stored episode indices (§4) | recall by partial cue | recalled facets as memory tokens |
| Reflexes (CRI) | cosine over trigger states | conditioning | logit nudges (hard constraints only) |
| Insula | Cerebellum prediction error | appraisal (§2) | affect tokens |

```rust
trait ExpertMemory { fn memory_tokens(&self) -> Vec<MemToken>; } // MemToken { role, tick, pos, vec }
```
Brain, a temporary Lc0 net, or a domain encoder implement it. The bridge sees only `ExpertMemory`, so swapping the expert is a constructor change.
Bridge = the existing `modgrad-blt` cross-attention with a tanh(α) gate (α=0 at init → frozen model bit-identical). Every block attends to all ticks with tick + role embeddings (no fixed tick↔layer pairing: ticks are iterations, not a depth hierarchy, and halting varies).

**Invariants (each is a test):**
1. **No side channel:** domain state reaches the Cerebellum only through `ExpertMemory`, never as prompt text.
2. **The brain decides:** the move/answer in an explanation is copied from the CTM's motor output, never generated by the Cerebellum. CRI may enforce format, never choose.
3. **Faithfulness gate:** masking or swapping the CTM's *late-tick and motor* tokens must change the explanation; masking only input/spatial tokens is not enough (the mouth could narrate the board, not the thought).
4. **CTM is not a router:** ablating the CTM must break tasks the frozen Cerebellum alone fails (multi-step iteration, lookahead, length generalisation).
5. **Listening can't take over:** with the Cerebellum input cut, the CTM's own task skill must survive (otherwise the LM thinks and the CTM decorates).
6. **Same halting in bridge training and deployment.**
7. **Pass/fail is playing strength + faithfulness**, never curriculum/QA accuracy alone.

**Order:** gradient fixes → CTM competent on tasks → freeze it, bridge a *small* Cerebellum (SmolLM2-class) → SmolLM3-3B → listening → inner speech (the Cerebellum's own explanation fed back to the CTM), each behind its gate. Training the CTM after the bridge invalidates the bridge (drift); retrain or co-train with a drift check.
**Honesty note:** grounded affect tokens let the Cerebellum report internal variables accurately. That is accurate reporting, not evidence of experience.

## 10. Plasticity: what changes from experience

The frozen Cerebellum is the innate prior. Everything else is plastic, on separate clocks:

| Clock | What changes | Mechanism |
|---|---|---|
| Tick | CTM activations | recurrence |
| Sample | fast weights | gated-delta memory (Family B) |
| Sample, one-shot | episodes, reflexes | `EpisodeStore`, CRI |
| Sample, online | CTM + bridge weights | **local rules: PC-ALM, neuromodulated three-factor**; LR gated by `Affect` |
| Sleep | CTM weights absorb episodes | interleaved replay (new + old) against forgetting |
| Sleep | Cerebellum **plastic readout** (small adapter ABOVE the bus layers; Purkinje / deep-nuclei analogue) | trained offline in sleep on the day's collected experience, with the Cerebellum's own prediction error as the teaching signal (climbing-fibre analogue). Bounded, low-rank, may grow slowly; accepted only if a held-out regression check passes, else rolled back. Keys come from layers BELOW it, so the bus never drifts. |
| Sleep | CRI reflexes | error-driven extinction / strengthening of reflexes from replay (cerebellar conditioning) |

The sleep-time cerebellar update is named **`refine`** (the cerebellum refines gain, timing and calibration; it doesn't learn new knowledge):

```rust
enum Refined { Accepted { delta_norm: f32, heldout: f32 }, RolledBack { reason: String } }
trait Refine {
    /// Sleep only. Trains the bounded readout above the bus layers on the day's
    /// experience, taught by the Cerebellum's own prediction error. Never touches
    /// the bus layers. Accepts only if the held-out regression check passes.
    fn refine(&mut self, day: &[Experience], heldout: &[Experience]) -> Refined;
}
```

**Test (continual benchmark):** tasks arrive in sequence; measure forgetting, forward transfer and backward transfer, with plasticity on vs off, pre-registered as in §7.

## 11. Working memory tier: CMM-style long-term tokens (arXiv 2610.07907)

CMM gives the CTM a matrix long-term memory (LTM) updated jointly with its short-term window (STM) by a small transformer. Its LTM resets per sequence, so in our tiers it is **episode-scale working memory**, between gated-delta fast weights (one thought) and the `EpisodeStore` (across sessions). It replaces the removed hippocampal KV buffer (§3), this time trained.

```rust
struct WorkingMemory { b: Mat /* M_L × d_mem, learned init B0 */, sink: Vec<f32> /* value zeroed */ }
// One update, every k inner ticks (not every tick: CMM's own cost note):
//   X = [sink ; B ; P_r(STM_r) for each region r]   (P_r: region width → d_mem)
//   X' = Block(X)   (J=1, pre-norm, bias-free, zero-init residual scalar γ, sink value = 0)
//   B ← LN(X'[LTM]);  each region's NLM reads its updated STM slice (P_r^T back)
```

- **Owner: the Hippocampus role.** One shared bank for the brain, not one per region. This is the earned-name test for the hippocampus: deleting it must hurt a task that needs memory (copy / recall / sort).
- **Tier links:** episode start: B0 = learned init + facets recalled from `EpisodeStore` (gated, α=0 init). Episode end: final B is written as a facet ("what was held in mind").
- **Budget (8 GB / CPU / wasm):** M_L 8–32, d_mem 64, J=1, update every k ticks and skipped when exit gates say settled. 8 regions × M_S 4 + M_L 16 + 1 sink ≈ 49 tokens of 64 dims per update, negligible next to the NLMs. CMM's 35× peak-memory cost came from updating every step at M_L=128.
- **Gates:** report the attention share on LTM vs the sink (CMM Fig. 6); if the sink takes everything, the LTM is unused and gets cut. Run an M_L=0 ablation. Pre-registered seeds (CMM's own maze seeds swing 23–91%).

**Two cheap fixes from CMM that come first, needing nothing else:**
1. **Sync normalisation (CMM App. A.3):** S = Σ e^{-r(t-τ)} z_i z_j / Σ e^{-r(t-τ)} (linear sum), not ÷ √Σ. Our `α/√β` makes sync magnitude grow with tick count, which breaks run-longer. Keep a `legacy_sync_norm` flag for old checkpoints; test the same weights at K ∈ {train range, 2×, 4×}.
2. **Sink token in CTM attention and the bridge:** an extra key with zero value. Attention can then pick "nothing", and single-token attention stops being a no-op with zero query gradient.

**Order:** sync norm → sink → multi-token CTM path (prerequisite) → reproduce CMM on its cheap tasks in the single-CTM core (parity and sort length generalisation at 60K params, copy/recall at 500K) as the gate → move into the regional brain as the Hippocampus bank → link to `EpisodeStore`.

**§11 implementation invariants (SDK shape):**
- `trait WorkingMemory<D> { type State; init; update(&mut State, &Stm<D>) -> Stm<D> }` (+ `Vjp` backward). `Ctm<M: WorkingMemory>`; `NoMemory` = identity ⇒ **CTM ≡ CMM<NoMemory>, bit-identical**; the paper's ablation is a type parameter.
- Illegal states unrepresentable: the sink has a key and NO value parameter; `SyncNorm` is an enum; cadence is `NonZeroU32`.
- Zero-init identity: all γ = 0 ⇒ the memory update is the identity ⇒ output == CTM (test).
- One of everything: existing attention, SuperLinear/NLM, `optim::AdamW`, `Vjp` for new ops; no new optimizer or gradient system.
- Device-generic over `Tensor<D>`; the wasm forward needs no tape.
- B lives in per-episode state; `Reset::{Learned, Seeded(&[Facet])}` is the episodic-store hook.
- Versioned, field-named checkpoints; missing `sync_norm` ⇒ `LegacySqrt`.
- `cost()` is API; the budget for the wasm config is asserted in tests.

## 12. Perception by querying: the brain builds its own model of the world

The CTM/CMM never sees the input directly. Its **action-sync** state forms queries over a bank of features (frozen backbone, or `ExpertMemory` tokens on the bus); what it reads each tick is what it chose to look at ("looking around"). Its **out-sync** forms decisions. What persists is not the image but the brain's own accumulated model of it: the working memory (§11) and, across episodes, the `EpisodeStore`.

- **Keep the split:** action-sync (queries) and out-sync (outputs) are separate pair sets (`SyncSets::Split`, default; `Shared` is an ablation).
- **Hypothesis (stated precisely):** the query is driven by a *short-horizon* summary of neural state and the readout by a *long-horizon* one (fast-decaying action pairs, slow-decaying output pairs). That is a claim about r_ij (how far back each pair's correlation estimate integrates), not "attention is fast". Evidence must come from decay plots and interventions: (1) init identical across sets, then diverging; (2) in `Shared`, a bimodal r with fast pairs weighting the query projection and slow pairs the output projection; (3) tying or swapping the decays degrades looking and output stability in the predicted directions. Motivation only, not evidence: fixations last a few hundred ms while transsaccadic integration builds a stable percept across many of them.
- **Make looking predictive (the world-model step):** before reading at a location/key, the brain predicts the feature it will get; the error is the Cerebellum-style surprise → `Interoception.prediction_error` (§2) and a learning signal. A model that can predict what it will see where it looks *is* a world model of the scene; attention maps become testable predictions, not just pictures.
- **Video:** the bank is per frame (frozen vision encoder features), Sheaf keeps it spatiotemporally consistent (§9), the CTM looks around across space and time, and the working memory holds the scene model between frames.
- **Test:** glimpse-prediction error falls as the brain explores a scene, and stays low when revisiting; ablating working memory makes revisits as surprising as first looks.
