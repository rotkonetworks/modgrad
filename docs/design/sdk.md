# SDK design

Target shape of the modgrad SDK. Facts behind every decision: [`inventory-2026-10-09.md`](inventory-2026-10-09.md). Rules: [`README.md`](README.md). Status: **draft, pending adversarial review.**

## 1. Goal and non-goals

**Goal:** a small SDK in which each primitive exists once, is gradient-checked once, and composes: perception, CTM/CMM thinking, memory tiers, the frozen cerebellum, and learning rules, on CPU, ROCm and wasm.
**Non-goals:** keeping every experiment compiling forever, and serving as a model zoo. Experiments live in `examples/` or `apps/` and may rot without blocking the SDK.

## 2. Layers (dependencies point down only)

| Layer | Crates | May depend on |
|---|---|---|
| L0 contracts | `modgrad-traits` (all cross-crate traits, incl. `LanguageModel`, `WorkingMemory`, `EpisodeStore`, `Refine`, `ExpertMemory`, `Rng`) | std, serde |
| L1 numerics | `modgrad-device` (typed `Tensor<D>`, one `Device` trait, kernels), `modgrad-autograd` (tape over `Vjp` ops), `modgrad-persist` | L0 |
| L2 learning | `modgrad-training` (**the** optimizer, schedules, clipping, checkpoints) | L0–L1 |
| L3 models | `modgrad-ctm` (CTM, CMM, regional brain), `modgrad-transformer` (frozen LMs + loaders), `modgrad-memory` (all tiers), `modgrad-sheaf`, `modgrad-perception` (encoders, glimpses) | L0–L2, never each other except through L0 traits |
| L4 composition | `modgrad-mouth` (bridge), `modgrad-tasks` / `modgrad-chess` (worlds, evals) | L0–L3 |
| L5 apps | `apps/{isis, sonotxt, gemma, debugger}`, `crates/modgrad-wasm`, `examples/*` | anything |

**Edges to cut now:** `modgrad-blt → isis-runtime` (move `LanguageModel` to L0); `modgrad-codec → modgrad-ctm` (move `V4Ctm`, `topdown`, `genome` into ctm/perception; codec becomes pure data codecs); `modgrad-io → modgrad-transformer` (loaders move into transformer; io keeps transport only).
**CI check:** a script over `cargo metadata` fails on any edge that goes up a layer.

## 3. One owner per primitive

| Primitive | Owner (the only implementation) | Today (inventory) | Rule |
|---|---|---|---|
| Optimizer math | `modgrad-training::optim` (`Optimizer` trait: AdamW, SGD, Muon) | ~27 update impls, AdamW arithmetic ×9 | device kernels (CPU/HIP/KFD) are *backends* of one `step`, chosen by `Device`; a CI grep fails on new `*Adam*` structs elsewhere |
| Clipping | `training::clip` (global norm over all tensors, NaN → skip) | 3 policies | one policy, tested |
| Gradients | `Vjp` per op (forward, backward, FD test) + the autograd tape to compose | 1 tape + ~14 hand families | hand-written backward allowed only behind `Vjp` with an FD test; CTM keeps **one** backward (the typed path); host/untyped duplicates are deleted after parity |
| Attention, norms, linear | `modgrad-device` typed ops + `Vjp` | attention ×9, norms ×23, linear ×~12 | one each; sink token is a parameter of the one attention |
| RNG | `modgrad_traits::Rng` (SplitMix64 seed → xoshiro) | ~30 PRNGs + ~85 inline LCGs | every stochastic API takes `&mut impl Rng`; no `SystemTime` seeding (`NeuralComputer::new` today) |
| Checkpoints | safetensors files + JSON metadata `{format, version, encoder_ids, config}` | 6 positional binary formats | named tensors only; load refuses unknown versions; old formats get one-way importers, then are deleted |
| Weight loaders | `modgrad-transformer::load` (safetensors, GGUF) | 4 safetensors readers, GGUF under `device::kfd` | one reader each |
| Tokenizers | one HF wrapper in transformer | 3 wrappers + bespoke | — |
| Worlds / evals | `modgrad-tasks` (maze, sudoku, chess, addition) + hygiene (hash-disjoint, Wilson CIs) | 9 maze generators, 15 BFS copies | examples import worlds, never re-implement them |
| Memory stores | `modgrad-memory`, one row each in [`memory-tiers.md`](memory-tiers.md) | 3 unconsumed stores, 2 types named `EpisodicMemory` | a store not in the table is deleted |
| "Backend" | `Device` (typed) is the public one; the op registry is a private detail of `modgrad-device` | 5 overlapping abstractions | `ComputeBackend`, io `Backend`, `TransformerOps` fold in or die |

## 4. Features, tests, facade

- **Library crates default to no GPU features.** Only apps opt in. `default-members` excludes GPU-only examples, so `cargo test` on a machine without ROCm builds and runs.
- **A skipped test is `#[ignore = "reason"]` or feature-gated, never an early-return pass** (126 do that today). Fixtures used by tests are tracked in git (or downloaded by a script with a hash check), never read from untracked paths or a sibling repo.
- **The facade re-exports stable L0–L3 APIs only**; README examples are doctests.
- **Every component implements `cost()`**; budget tests for the wasm config.

## 5. Migration (each phase: bit-identical tests or a documented bug fix, then merge)

1. **Hygiene, no behaviour change:** delete the 8 uncompiled files and unconsumed modules (memory `hippocampus`/`replay`/`sleep`, `consolidation.rs`, unused retinas); move apps to `apps/`; fix the README doctest; turn early-return skips into `#[ignore]`; fix the 4 small bugs from the inventory (homeostasis double count, isis maze seed 42, `brain_qwen_nll` hippo-kv panic, legacy `quick_eval` overlap).
2. **Cut the upward edges** (§2) and add the layer CI check.
3. **One optimizer:** port the ~27 sites one at a time; each must reproduce the old updates exactly, or document why the old one was wrong.
4. **One RNG, one checkpoint format** (with importers).
5. **One gradient story:** wrap ops in `Vjp`; CTM keeps only the typed backward; delete untyped duplicates after parity tests.
6. **One attention / norm / linear; one maze world; one tokenizer and loader set.**

`feat/cmm` is the first component built to these rules; migration starts after it merges.
