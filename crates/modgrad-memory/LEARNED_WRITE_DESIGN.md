# Learned test-time memory for the CTM (Family B)

Status: design / proposal
Scope: `modgrad-memory`, wired into `modgrad-ctm` tick loop
Author: (design session 2026-07-05)

## 0. One-line thesis

Add a **differentiable, test-time-written associative memory** whose *write is an
optimizer step* — the Titans / Gated-DeltaNet recipe — as a trait-based module that
sits **alongside** the existing `EpisodicMemory`, not inside it. The bio store
(valence / dream / consolidation) stays untouched; the new module is the learned part.

## 1. Why, in one paragraph

The field converged on a single recipe: **surprise = the gradient of an
associative-recall loss `‖M(k) − v‖²`; the write gate = the step size on that gradient;
forgetting = weight decay.** Our current `EpisodicMemory` already has all four moving
parts — a surprise gate, a write, a decay, and a similarity read — but every one of them
is a **hand-tuned constant** (`min_surprise = 0.5`, `strength ×= 0.95`, cosine, temp
`0.1`). Family-B work says: make those four knobs *gradient-derived* instead of constant.
That is a smaller change than "add memory": we already own the skeleton.

## 2. What exists today (baseline)

From the current code (`src/episodic.rs`, `src/hippocampus.rs`, CTM `organism.rs`):

| Knob | Today | Learned target |
|---|---|---|
| Surprise gate | fixed `min_surprise = 0.5` scalar | `β_t = σ(Wβ·[x_t; err_t])` — data-dependent step size |
| Write | copy raw activation snapshot into a ring slot | gradient step into a fast-weight matrix `S` |
| Forgetting | fixed `strength ×= 0.95` per sleep | `α_t = σ(Wα·x_t)` — data-dependent decay gate |
| Read | fixed cosine + softmax temp `0.1` | learned-β / Hopfield read over `S q_t` |

Everything above the line is **non-differentiable**: no gradient flows into keys/values,
similarity is fixed cosine, the gate is a threshold. The bio layer on top (valence,
`dream_replay`, `reappraise`, semantic collapse, plural per-personality stores) is good and
stays as-is in Phase 1.

## 3. The mechanism (Gated DeltaNet, the cheap solid version)

State `S ∈ ℝ^{d_v × d_k}` is a **fast-weight matrix** — the memory. Per CTM tick `t`,
given the activated state `x_t ∈ ℝ^{d_model}`:

```
k_t = ℓ2( W_k x_t )          # key   (d_k)
q_t = ℓ2( W_q x_t )          # query (d_k)
v_t =     W_v x_t            # value (d_v)

α_t   = σ( W_α ·  x_t )                # forget gate                  ∈ (0,1)
err_t = v_t − α_t S_{t-1} k_t          # prediction error of the decayed state == SURPRISE
β_t   = σ( W_β · [x_t ; ‖err_t‖] )     # write strength / step size  ∈ (0,1)

S_t   = α_t · S_{t-1} (I − β_t k_t k_tᵀ) + β_t v_t k_tᵀ      # gated delta write
      = α_t · S_{t-1} + β_t err_t k_tᵀ                       # same thing: decay, then delta step
o_t   = S_t q_t                                             # read
```

Along `k_t` the residual after the write is `(1 − β_t κ) err_t` with `κ = ‖k_t‖²`, so the
write never overshoots while `β_t κ ≤ 1`; with ℓ2-normalized keys that holds for any
`β_t ∈ (0,1)`, independent of `α_t`.

**Implemented so far** (`gated_delta.rs`, `gated_delta_device.rs`): this write and read,
plus the priming gate `g_t` of §3.1. **Not yet:** ℓ2 normalization of `k_t`/`q_t` (so `κ`
is unbounded and `β_t κ ≤ 1` is not guaranteed), and the `‖err_t‖` input to `β_t`
(`β_t = σ(w_β · x_t)` today).

Why this is exactly the convergent recipe:

- `∂/∂S ‖S k − v‖² = 2 (S k − v) kᵀ`. The delta term `β_t (v_t − α_t S_{t-1}k_t) k_tᵀ`
  **is a gradient step** on the recall loss of the decayed state `α_t S_{t-1}`, with step
  size `β_t`. Surprise `err_t` is
  literally that gradient's residual.
- `α_t` is weight decay toward zero — **forgetting**, made data-dependent.
- Read `o_t = S_t q_t` is linear-attention retrieval; can be upgraded to a learned-β
  softmax / Hopfield read later (§6, Phase 2) if linear read underfits.

Titans is the same idea with a deep-MLP memory + momentum on the surprise. We start with
the **linear matrix** form: cheapest, gradcheckable, and our tick horizon is short so full
backprop-through-the-write is tractable (see §5).

### 3.1 Design lens: recall-miss vs trigger-miss (Daira / Shannon)

Daira Hopwood's Shannon splits memory failure into two modes; they map cleanly onto this
module and give us two **measurable** training objectives instead of a vibe:

- **Recall miss** — the right memory was written but not retrieved. Neural analogue: the
  read fails to surface a relevant `(k,v)` — gate/similarity too strict, or `q_t`/`k_t`
  projections misaligned. Optimized by the **learned read** (β/Hopfield, §6 Phase 4) and
  by training `W_k`/`W_q` end to end so relevance is *learned*, not fixed cosine.
- **Trigger miss** — the memory *was* retrieved but didn't change the output. Neural
  analogue: `o_t` is folded in too weakly to move the next tick — the learned successor to
  "`prime_state` blend too small." Optimized by a **learned priming strength** on the
  read-out fold-in (a per-tick gate `g_t = σ(W_g x_t)` scaling `o_t`), so the model learns
  *how hard* to let memory steer it.

So the pair {learned read, learned priming strength} is exactly optimizing against
{recall miss, trigger miss}. We can even instrument both directly: log retrieval hit-rate
(recall) and `‖g_t o_t‖ / ‖x_t‖` (trigger influence) during A/B.

## 4. Trait-based shape (modularity discipline)

New module, task-neutral, plugs in via a trait — does **not** touch `EpisodicMemory` or
`Connection`/`RegionalWeights` core fields.

```rust
/// A memory whose write is a (differentiable) test-time update.
/// D is the device/dtype marker from the typed autograd (Path C `Tensor<D>`).
pub trait TestTimeMemory<D> {
    /// One tick: read with the current state, then write it in. Returns the read-out
    /// to be folded back into the region output. Differentiable end to end.
    fn step(&mut self, x: &Tensor<D>) -> Tensor<D>;

    /// Reset the fast-weight state between sequences (S ← 0), keep the learned
    /// projections W_k/W_q/W_v/W_β/W_α.
    fn reset(&mut self);
}

pub struct GatedDeltaMemory<D> {
    w_k: Linear<D>, w_q: Linear<D>, w_v: Linear<D>,  // projections
    w_beta: Linear<D>, w_alpha: Linear<D>,           // write / forget gates
    w_g: Linear<D>,                                  // priming gate (trigger-miss knob)
    s: Tensor<D>,                                     // fast-weight state [d_v × d_k]
    cfg: GatedDeltaConfig,
}
```

`W_*` are learned parameters (trained by the normal AdamW loop, gradcheck-verified like
the existing `Linear<D>` / batched-GEMM path). `s` is the *test-time* state: reset per
sequence, updated by `step`, gradients flow **through** it across ticks.

## 5. Wiring into the CTM tick loop

- **Where:** inside `ctm_forward_typed_*`, one `mem.step(x_t)` per tick, on the activated
  state. The read-out is folded back as `x_t ← x_t + g_t · o_t` with a **learned priming
  gate** `g_t = σ(W_g x_t)` (the trigger-miss knob from §3.1) — the learned, in-loop,
  differentiable successor to today's pre-forward `dream::prime_state` blend. `W_g` lives in
  `GatedDeltaMemory` alongside the other projections.
- **Gradient story:** the whole recurrence is matmuls → differentiable. Our tick horizon is
  small (`max_ticks = 8`), so **full BPTT through the write is cheap and stable** — no need
  for the chunked-parallel trick yet. The SOTA recipe's "decouple write-store from read
  differentiability" is available as a knob: allow `stop_grad` on the `S_{t-1}` carry
  (TTT-style) if BPTT gradients get noisy. Start *with* full BPTT; add the detach only if a
  gradcheck / training-stability problem shows up.
- **Init:** `S_0 = 0`; `W_β` biased so `β ≈ 0.1` and `W_α` biased so `α ≈ 0.98` at init
  (write timidly, forget slowly) so early training ≈ identity and doesn't destabilize the
  existing CTM.

## 6. Phased plan (each phase independently shippable + gradchecked)

**Phase 1 — the module, in isolation.**
`GatedDeltaMemory<D>` + `TestTimeMemory` trait in `modgrad-memory`. Finite-difference
gradcheck on `W_k/W_q/W_v/W_β/W_α` through a short (`T=4`) unrolled sequence — same
discipline as the batched-`Linear` gradcheck. No CTM yet. Deliverable: green gradcheck +
a unit test that recall improves within a sequence (write a (k,v), read it back, error ↓).

**Phase 2 — wire into the CTM, A/B behind a config flag.**
`RegionalConfig`-level opt-in flag (default off, like `supervise_last`) so it's an ablation,
not a fork. Fold `o_t` into the region output. A/B on the maze benchmark in `examples/`
(task names stay out of the core crate). Success = per-step eval ≥ current, ideally on the
OOD (2×/4×) splits where memory should help most.

**Phase 3 — connect to the bio store (the hippocampal/neocortical split).**
Treat `GatedDeltaMemory` as **fast working memory** and `EpisodicMemory` as the **slow
consolidated store**: during `dream_replay`/sleep, distil stabilized fast-weight content
into episodic slots (EMA + replay), which is exactly the episodic→semantic consolidation
the recipe calls for and which our `semantic_collapse` already gestures at. This is where
the bio machinery and the learned memory finally meet.

**Phase 4 (optional) — learned read + learned eviction.**
Upgrade the linear read to a learned-β softmax/Hopfield read if it underfits. Learned
eviction on the episodic slots is **genuinely unclaimed territory** in the literature —
a real research contribution if Phases 1–3 land, but not before.

## 7. Risks / caveats (from the survey, so we don't repeat known mistakes)

- **Don't chase Titans' headline numbers.** The 2M-token / "beats GPT-4" results are
  small-scale/synthetic. The *framing* is durable; Gated DeltaNet gets most of the benefit
  cheaper. That's why Phase 1 is the linear form, not a deep-MLP memory.
- **Keep it task-neutral in the core.** Gates/projections/read live in `modgrad-memory`;
  anything maze-shaped lives in `examples/`.
- **Don't break the bio tests.** Phase 1–2 add a module; they must not change existing
  `episodic.rs` behavior. The `EpisodicMemory` test suite stays green throughout.
- **Gradient health across ticks** is the one real technical risk; the `stop_grad` carry is
  the escape hatch, gated on an actual gradcheck failure, not pre-emptively.

## 8. First commit

`modgrad-memory`: `TestTimeMemory` trait + `GatedDeltaMemory<D>` + a `T=4` gradcheck test.
Nothing wired into the CTM yet. Small, self-contained, verifiable — the Phase-1 deliverable.
```
