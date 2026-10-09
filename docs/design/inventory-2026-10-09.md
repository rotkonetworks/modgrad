# modgrad SDK inventory

Repo `/steam/rotko/modgrad`, branch `feat/batched-brain-training`, HEAD `8ccfeaa` (2026-10-09). Read-only survey. Sources: `cargo metadata --no-deps --offline`, `rg`/`git log`, plus one niced background `cargo check --workspace --tests --examples -j2` (target dir `target/wt-inventory`). LOC counts are raw line counts of all `.rs` files under each member, tests included. "Stale" means the member's last commit is before 2026-07-11 (3 months before HEAD).

### Headline facts
- **Members:** 70 workspace members. About 223k LOC of Rust, with the bulk in device (30.6k), ctm (34.5k), isis (29.3k), blt (14.3k) and transformer (13.5k). 33 of 38 examples are stale (no commits since 2026-07-11).
- **Dead or unreferenced crates:** anneal, modgrad-prompts, modgrad-attribution, modgrad-pc, remu. Also 8 uncompiled source files (~2.1k LOC).
- **Upward and cross-layer dependency edges:**
  - `modgrad-blt → isis-runtime`, which is forced on in every workspace build via modgrad-mouth.
  - `modgrad-codec → modgrad-ctm`, which makes `modgrad-training(full)` transitively depend on ctm.
  - `modgrad-io → modgrad-transformer`.
- **Feature forcing:** ROCm is forced on in any `--workspace` build (mouth + 10 examples + isis defaults). CUDA is the facade default. No cycles.
- **Duplicated primitives:**
  - Optimizers: about 27 distinct AdamW/Adam/SGD/Muon update implementations, of which 9 write out the AdamW arithmetic literally. Plus 14 hand-written SGD sites.
  - Gradients: about 14 hand-written gradient families plus 1 tape. The tape is used only by memory, sheaf and wasm.
  - Attention: about 9 causal-attention implementations, and the CTM cross-attention 3 times.
  - Norms: about 23 host norm implementations.
  - Formats: 6 binary checkpoint formats, all positional.
  - Loaders and tokenizers: 4 safetensors readers and 3 HF-tokenizer wrappers.
  - RNGs: about 30 named PRNGs plus about 85 inline LCG sites.
  - Mazes: 9 DFS maze generators and 15 BFS oracles.
- **Traits:** 3 traits with no compiled impl (Flattenable, Attributable, Filter). 9 or more with no consumer, including 4 in the facade prelude (Vjp, LayerNorm, AddInPlace, SwiGLU). 5 overlapping "backend" abstractions, and 2 unrelated `LanguageModel` traits.
- **README:** the snippet does not compile (`opt.step(&mut w, &grads)` vs `step(&mut self, &mut RegionalWeights, &mut RegionalGradients)`) and is not doc-tested. The facade's own lib.rs doctest matches signatures by grep.
- **Tests:** `cargo check --workspace --tests --examples` passes (exit 0). Of 1230 tests:
  - 163 are feature-gated (153 behind `rocm`), so they only run in workspace or `--features rocm` builds.
  - 126 return early and pass when the GPU or fixtures are absent. The sheaf/wasm fixtures are untracked files, and one is in the sibling modgrad.com repo.
  - 28 are `#[ignore]`.
  - The one known-failing test is the BLT backward gradcheck (bug-A).
- **Biological naming:** neuromod, homeostasis, pain and salience reduce to an lr multiplier. `dream_replay` does no learning. modgrad-memory's hippocampus, replay and sleep have zero consumers.

## 1. Crates

70 workspace members: 32 libraries/apps (root facade, 26 under `crates/`, plus `isis`, `isis/runtime`, `anneal`, `debugger`, `extra/remu`) and 38 example binaries. `examples/` has 39 directories; `ocr_wasm` is not a member. Not members: `examples/ocr_wasm/` (a static web dir with `cdn/` and `www/`, no Cargo.toml) and `isis/benchmarks/fusion-blossom` (a vendored crate with its own Cargo.toml; its `blossom_v`/`qecp_integrate` cfgs show up in greps). The workspace sets no `resolver`; the root package is edition 2024, so the workspace uses resolver 3, which unifies features the same way resolver 2 does.

| crate | path | class | purpose | .rs LOC (files) | workspace dependents (normal) | commits | last commit |
|---|---|---|---|---|---|---|---|
| modgrad | . | facade | SDK facade: re-exports + init()/Platform + prelude | 161 (1) | isis | 93 | 2026-10-09 |
| modgrad-codec | crates/modgrad-codec | SDK core | modality codecs: VisualCortex (retina/V1/V2/V4 conv + V4Ctm), VQ-VAE, audio codec, SNAC, FSQ, ngram-hash, genome, bezier/MLP heads | 9135 (21) | 18 members | 26 | 2026-10-08 |
| modgrad-compute | crates/modgrad-compute | SDK core | Linear, neuron ops, tensor_device typed traits, OptimizerState, backend shim over device | 6349 (12) | 38 members | 50 | 2026-10-09 |
| modgrad-device | crates/modgrad-device | SDK core | device backends: CPU/ROCm(hipBLAS/MIOpen)/CUDA/Vulkan/KFD gfx1102 kernels, Op dispatch registry, typed Tensor<D> | 30567 (61) | 36 members | 115 | 2026-10-09 |
| modgrad-ctm | crates/modgrad-ctm | SDK core (architecture) | CTM (Sakana) + RegionalBrain graph, VIN planner, cerebellum bridges, NAS search space; hand-written BPTT | 34479 (52) | 26 members | 179 | 2026-10-09 |
| modgrad-memory | crates/modgrad-memory | SDK core | episodic memory, hippocampus CAM, replay, sleep, gated-delta test-time memory | 2358 (8) | isis,modgrad,modgrad-ctm | 9 | 2026-10-09 |
| modgrad-autograd | crates/modgrad-autograd | SDK core | reverse-mode tape (wasm-safe), composes compute kernels | 1998 (20) | modgrad-memory,modgrad-sheaf,modgrad-wasm | 1 | 2026-10-08 |
| modgrad-training | crates/modgrad-training | SDK core | optimizers (optim), scheduler, checkpoint, trainer loop, dream/sleep, inference; `full` default gates native deps | 3594 (15) | 11 members | 20 | 2026-10-08 |
| modgrad-data | crates/modgrad-data | SDK core | tokenize (UnifiedTokenizer/Code), token streams, multimodal interleave | 1697 (6) | cortex_cerebellum_reader,isis,modgrad,modgrad-training,multimodal_smoke | 7 | 2026-04-28 |
| modgrad-traits | crates/modgrad-traits | SDK core | core traits (Brain, Vjp, ParamIter, LossFn, cerebellum traits, StepwiseCE) | 1300 (6) | 19 members | 11 | 2026-07-03 |
| modgrad-persist | crates/modgrad-persist | SDK core | serialization helpers (persist module) | 823 (5) | 12 members | 6 | 2026-06-22 |
| modgrad-transformer | crates/modgrad-transformer | SDK core (architecture) | native GPT/Llama-family transformer: forward, KV cache, resident GPU path, seq backward | 13485 (36) | 24 members | 41 | 2026-10-09 |
| modgrad-ffn | crates/modgrad-ffn | SDK core (architecture) | SwiGLU MLP LM ("FFN cerebellum") + FfnAdamW + resident GPU path | 2720 (4) | isis,modgrad | 18 | 2026-10-09 |
| modgrad-io | crates/modgrad-io | SDK core | HF/Qwen/SmolLM loaders onto GptModel, telemetry (QUIC), config files, ONNX inference (opt) | 3391 (18) | 9 members | 15 | 2026-10-09 |
| remu | extra/remu | vendored | RDNA3 GPU emulator (tinygrad remu port); dev-dep of facade, referenced by no code | 4846 (6) | **none** | 2 | 2026-04-17 |
| modgrad-serve | crates/modgrad-serve | SDK peripheral | model-agnostic HTTP server (REST + Anthropic Messages + MCP) over LanguageModel trait | 334 (1) | modgrad-gemma | 1 | 2026-06-11 |
| modgrad-gemma | crates/modgrad-gemma | app | Gemma-4 GGUF inference + server (self-declared APPLICATION crate) | 806 (6) | **none** | 2 | 2026-06-11 |
| modgrad-sheaf | crates/modgrad-sheaf | SDK peripheral (model family) | Sheaf-ADMM learned unrolled convex optimizer (maze solver), traced grads, random-K trainer | 7638 (34) | mazes,modgrad-wasm | 4 | 2026-10-09 |
| modgrad-wasm | crates/modgrad-wasm | app (cdylib) | wasm-bindgen browser bindings consumed by modgrad.com /play | 1079 (2) | **none** | 7 | 2026-10-09 |
| modgrad-prompts | crates/modgrad-prompts | SDK peripheral | canonical prompt strings | 393 (2) | **none** | 2 | 2026-04-25 |
| modgrad-substrate | crates/modgrad-substrate | SDK peripheral | host sysfs telemetry (CPU freq/throttle/thermal) | 2324 (5) | mazes | 4 | 2026-04-21 |
| modgrad-blt | crates/modgrad-blt | SDK peripheral (model family) | Byte Latent Transformer (entropy patching), byteify-from-Qwen, trainer; almost all code rocm-gated | 14293 (13) | 7 members | 27 | 2026-06-10 |
| isis-runtime | isis/runtime | runtime | "isis" default brain: LanguageModel, LmTrainer, plural NC, layers | 6550 (20) | isis,lm_validate,minictm,modgrad-blt,modgrad-debugger,qwen_chat | 34 | 2026-10-09 |
| modgrad-mouth | crates/modgrad-mouth | SDK peripheral (model family) | frozen-LM gated cross-attention bridge (Flamingo/Queen) into SmolLM3 | 696 (3) | mouth_smoke | 5 | 2026-10-09 |
| modgrad-attribution | crates/modgrad-attribution | SDK peripheral | JL-projected per-sample gradient attribution | 714 (3) | **none** | 3 | 2026-05-03 |
| modgrad-pc | crates/modgrad-pc | standalone research | predictive coding / PC-ALM vs BP on residual MLP (no workspace deps) | 1512 (6) | **none** | 2 | 2026-10-08 |
| modgrad-chess | crates/modgrad-chess | app/gym | chess gym: shakmaty rules, encoding, UCI wrapper, Elo harness | 4251 (16) | modgrad-tasks | 3 | 2026-10-08 |
| modgrad-tasks | crates/modgrad-tasks | app/harness | multi-task harness (chess/mazes/sudoku/addition) over shared CTM core; `mt` bin | 2004 (13) | **none** | 3 | 2026-10-09 |
| sonotxt | crates/sonotxt | app | ROCm TTS CLI (Orpheus 3B + SNAC) | 686 (1) | **none** | 1 | 2026-06-22 |
| anneal | anneal | research lib | DiffusionBlocks decentralized training sketch | 149 (2) | **none** | 2 | 2026-06-15 |
| isis | isis | runtime/app | isis CLI + isisd daemon | 29261 (45) | **none** | 54 | 2026-10-09 |
| modgrad-debugger | debugger | app | TCP live NC debugger (GUI) | 969 (2) | **none** | 5 | 2026-04-21 |

| example | LOC | commits | last commit | stale (<2026-07-11) |
|---|---|---|---|---|
| minictm | 376 | 9 | 2026-04-19 | STALE |
| parity | 412 | 7 | 2026-06-22 | STALE |
| mazes | 10654 | 55 | 2026-10-09 |  |
| dream_bench | 330 | 2 | 2026-04-25 | STALE |
| dream_gallery | 371 | 3 | 2026-04-25 | STALE |
| maze_viz | 305 | 2 | 2026-04-25 | STALE |
| multimodal_smoke | 535 | 2 | 2026-04-28 | STALE |
| retina_viz | 1064 | 10 | 2026-05-07 | STALE |
| cifar10_probe | 445 | 8 | 2026-05-06 | STALE |
| attention_viz | 219 | 1 | 2026-05-07 | STALE |
| v4ctm_classifier | 437 | 3 | 2026-07-03 | STALE |
| babyai_probe | 840 | 5 | 2026-07-03 | STALE |
| filter_viz | 520 | 2 | 2026-04-25 | STALE |
| hebbian_sanity | 181 | 2 | 2026-04-25 | STALE |
| pretrain_retina | 203 | 1 | 2026-04-25 | STALE |
| bench_brain_crossover | 166 | 3 | 2026-05-07 | STALE |
| brain_nas_smoke | 280 | 1 | 2026-05-07 | STALE |
| brain_nas_train_smoke | 228 | 1 | 2026-05-07 | STALE |
| brain_nas_correlation | 405 | 1 | 2026-05-07 | STALE |
| brain_qwen_nll | 672 | 16 | 2026-10-09 |  |
| cortex_cerebellum_reader | 448 | 1 | 2026-04-29 | STALE |
| eight_region_v2_brain_smoke | 322 | 1 | 2026-04-29 | STALE |
| blt_byteify_smoke | 314 | 1 | 2026-04-28 | STALE |
| blt_cerebellum_smoke | 402 | 4 | 2026-06-22 | STALE |
| blt_generate | 365 | 3 | 2026-05-01 | STALE |
| blt_lifecycle | 399 | 2 | 2026-05-01 | STALE |
| blt_train_real_text | 263 | 3 | 2026-05-01 | STALE |
| blt_train_smoke | 173 | 2 | 2026-05-01 | STALE |
| lm_validate | 644 | 2 | 2026-04-26 | STALE |
| ocr_smoke | 1196 | 3 | 2026-06-22 | STALE |
| qwen_cerebellum_smoke | 314 | 1 | 2026-04-28 | STALE |
| qwen_chat | 130 | 1 | 2026-04-26 | STALE |
| smollm3_parity | 130 | 3 | 2026-10-09 |  |
| mouth_smoke | 245 | 3 | 2026-10-09 |  |
| qwen_load_smoke | 176 | 1 | 2026-04-26 | STALE |
| zec_mm_homeostatic | 487 | 1 | 2026-05-07 | STALE |
| penumbra_arena | 4635 | 2 | 2026-06-22 | STALE |
| bezier_fit | 3004 | 1 | 2026-10-08 |  |

**No workspace dependents:** `modgrad-gemma`, `modgrad-wasm` (a cdylib consumed by modgrad.com, so not dead), `modgrad-prompts`, `modgrad-attribution`, `modgrad-pc`, `modgrad-tasks`, `sonotxt`, `anneal`, `isis`, `modgrad-debugger`, every example, and `remu`. `remu` is only a dev-dep of the root facade, and the root has no tests that use it; its only mention is a comment at `crates/modgrad-device/src/kfd/stream.rs:310`. `modgrad-serve` is used only by `modgrad-gemma`. `modgrad-substrate` is used only by `examples/mazes`.

**Dead candidates (no dependents, and no references outside the crate by `rg -w`):** `anneal` (149 LOC, a lib with 1 test), `modgrad-prompts` (393 LOC), `modgrad-attribution` (714 LOC, exercised only by its own tests), `modgrad-pc` (1512 LOC, standalone with no workspace deps; has its own `examples/pc_mnist.rs` and `pc_cosine.rs`), and `remu` (4846 LOC, unreferenced).

**Stale examples:** 33 of 38 example members are stale. The 5 non-stale ones are `mazes`, `brain_qwen_nll`, `smollm3_parity`, `mouth_smoke` and `bezier_fit` (2026-10-08/09). `v4ctm_classifier` and `babyai_probe` were last touched 2026-07-03, by a mechanical trait-signature change only, so they count as stale. 13 examples have exactly 1 commit ever.

**Declared internal deps that the source never names (`rg -w <crate_ident>` over src/tests/examples/build.rs finds nothing):**
- Libraries: `modgrad -> modgrad-transformer`; `modgrad -> remu` (dev); `modgrad-training -> modgrad-compute` (optional, under `full`); `modgrad-transformer -> modgrad-traits`; `modgrad-io -> modgrad-compute`; `isis-runtime -> modgrad-io` (only touched through the `onnx` feature list); `isis -> modgrad-{data,io,memory,persist,traits,transformer}`. isis also depends on the facade, so some of these may be reached as `modgrad::*`; they are not referenced by their own crate name.
- Examples: `minictm -> {compute,persist}`; `parity -> {compute,persist,training}`; `mazes -> persist`; `babyai_probe -> compute`; `bench_brain_crossover -> {compute,traits}`; `blt_generate/blt_lifecycle/blt_train_real_text/blt_train_smoke -> compute`; `lm_validate -> traits`; `qwen_chat -> compute`; `zec_mm_homeostatic -> {training,traits}`. Several of these exist only to force the `(rocm)` feature on a crate (`modgrad-compute(rocm)` in the blt_* examples).

## 2. Dependency graph

### Internal edges (normal deps; `[nodef]` = default-features=false, `(f)` = features enabled, `{opt}` = optional, `{dev}` = dev-dep)

| crate | depends on (workspace only) |
|---|---|
| modgrad (facade) | codec, compute, ctm, data, device, ffn, io, memory, persist, training, traits, transformer; remu {dev} |
| modgrad-traits, modgrad-persist, modgrad-device, modgrad-substrate, modgrad-prompts, modgrad-serve, modgrad-pc, modgrad-chess, remu | — |
| modgrad-compute | device |
| modgrad-autograd | compute, device; training {dev} |
| modgrad-memory | autograd, device |
| modgrad-transformer | compute, device, traits; device(test-utils) {dev} |
| modgrad-ffn | compute, device, persist, traits |
| modgrad-ctm | compute, device, memory, persist, traits, transformer {opt, via `rocm`} |
| modgrad-codec | compute, **ctm**, device, persist, traits |
| modgrad-data | codec, compute, traits |
| modgrad-training | compute{opt}, data{opt}, persist{opt}, traits{opt} (all behind default `full`) |
| modgrad-io | compute, device, persist, transformer |
| modgrad-sheaf | autograd, device, training[nodef]; training (full) {dev} |
| modgrad-wasm | autograd, codec[nodef], ctm[nodef], sheaf, training[nodef] |
| modgrad-blt | codec, compute, device, io, traits, transformer; **isis-runtime[nodef] {opt, via `rocm`}** |
| modgrad-mouth | blt(rocm), compute(rocm), device(rocm), transformer; io {dev} |
| modgrad-attribution | compute; ctm, traits {dev} |
| modgrad-gemma | device, serve |
| modgrad-tasks | chess, ctm, device |
| sonotxt | codec, device |
| anneal | transformer |
| isis-runtime | codec, compute, ctm, device, io, persist, training, traits, transformer |
| isis | isis-runtime, modgrad (facade), codec, compute, ctm, data, device, ffn, io, memory, persist, training, traits, transformer |
| modgrad-debugger | isis-runtime |
| examples | see §1. Runtime deps from examples: `minictm`, `lm_validate`, `qwen_chat` -> isis-runtime |

### Layering used to judge edge direction
L0 primitives (traits, persist, device, substrate, prompts) → L1 compute/autograd → L2 architectures (ctm, transformer, ffn, memory) → L3 codecs/data/training/io → L4 model families/peripheral libs (sheaf, blt, mouth, attribution, pc, serve, chess) → L5 runtimes/apps (isis-runtime, isis, gemma, sonotxt, tasks, debugger, wasm, anneal) → examples.

### Upward or cross-layer edges
| edge | where / what is imported | note |
|---|---|---|
| **modgrad-blt → isis-runtime** (SDK lib → runtime) | `crates/modgrad-blt/src/model.rs:1903` `impl isis_runtime::language_model::LanguageModel for BltModel`; `trainer.rs:64` uses `isis_runtime::language_model::LanguageModel` | Optional behind blt's `rocm` feature. But `modgrad-mouth` depends on `modgrad-blt(rocm)` non-optionally, and so do the 6 `blt_*` examples, so every `--workspace` build turns the edge on. The `LanguageModel` trait lives in the runtime, not in modgrad-traits. |
| **modgrad-codec → modgrad-ctm** (codec → architecture) | `crates/modgrad-codec/src/topdown.rs:19` (`modulator::{BrainContext, BrainFlow, Modulator}`), `genome.rs:27` (`graph::RegionalConfig`), `retina.rs:1315` (`CtmWeights` field) | Because of this edge, modgrad-data → codec → ctm, and modgrad-training(full) → data → codec → ctm. The generic training crate therefore pulls in the CTM architecture (~34k LOC) transitively. |
| modgrad-data → modgrad-codec | `crates/modgrad-data/src/tokenize.rs:11-12` (NgramHashEmbeddings, VqVae), `stream.rs:67` (CifarImage), `tokenize.rs:230` (AudioCodec) | data pipeline depends on concrete codecs |
| modgrad-training → modgrad-data | `crates/modgrad-training/src/trainer.rs:111-122` (`ClassificationAdapter<D: DataStream>`, `tokenize::Code`) | the one consumer of the chain above |
| modgrad-ctm → modgrad-transformer (opt, `rocm`) | `qwen_cerebellum.rs:48` (KvCacheResident), `frozen_transformer.rs`. (`bridge.rs:26-29` also imports GptModel/KvCache, but bridge.rs is **not declared** in ctm `lib.rs`, so it is never compiled) | architecture → architecture; turned on by ctm's own `rocm` feature |
| modgrad-io → modgrad-transformer | `crates/modgrad-io/src/hf_llama.rs:19-25` | IO/loader crate is bound to one architecture |
| modgrad-memory → modgrad-autograd | `crates/modgrad-memory/src/gated_delta.rs:31`, `gated_delta_device.rs:348` | memory store depends on the autograd tape |
| modgrad-tasks → modgrad-chess | app → gym | lateral |
| isis → modgrad (facade) | and also directly on 13 member crates | runtime uses the facade and the sub-crates side by side |
| examples minictm / lm_validate / qwen_chat → isis-runtime | | "SDK" examples depend on the runtime |

**Cycles:** none in normal deps (cargo would reject them). Dev-dep loops: none. `modgrad-autograd` has a dev-dep on `modgrad-training`, but training does not depend on autograd.

### Default features and feature unification
| crate | default | effect |
|---|---|---|
| modgrad (facade) | `["cuda"]` → cudarc + `modgrad-device/cuda` | The lib.rs doc says "No build-time feature flags for platform" (`src/lib.rs` header), yet a default feature exists. `Platform::NvidiaCuda` is declared (`src/lib.rs:82`) but `init_with` never returns it. |
| isis-runtime | `["rocm"]` → device/compute/ctm/transformer `rocm` | `minictm`, `lm_validate`, `qwen_chat` and `modgrad-debugger` depend on it without `default-features=false`, so ROCm comes in with them. |
| isis | `["rocm"]` → `modgrad/rocm` + `isis-runtime/rocm`; isis also takes the facade with defaults (cuda) | Building isis turns on both ROCm and CUDA. |
| modgrad-training | `["full"]` (traits, compute, data, persist, wincode, bincode, ctrlc) | modgrad-wasm and modgrad-sheaf opt out with `[nodef]`, but sheaf's dev-dep, mazes, isis, isis-runtime, the facade and the examples turn `full` back on whenever they are in the same build. |
| modgrad-device | `[]` (`full` = cuda+gpu+rocm+kfd) | |
| modgrad-ctm / codec / blt / sheaf / gemma / sonotxt / chess / wasm | `[]` | |

**Non-optional `rocm` forcing (any `--workspace` build turns on ROCm):** `modgrad-mouth` (`modgrad-blt(rocm)`, `modgrad-compute(rocm)`, `modgrad-device(rocm)`); the examples `multimodal_smoke`, `cortex_cerebellum_reader`, `eight_region_v2_brain_smoke`, `qwen_cerebellum_smoke`, `blt_byteify_smoke`, `blt_cerebellum_smoke`, `blt_generate`, `blt_lifecycle`, `blt_train_real_text` and `blt_train_smoke` (each declares `default = []` but hard-codes `(rocm)` on its deps); and `isis`/`isis-runtime` through their defaults. The root Cargo.toml comment says `rocm.rs` uses hard-coded `#[link(name="amdhip64"/"hipblas")]`. `docs/BUILDING.md:79` confirms that "`cargo test --workspace` fails on boxes without ROCm because workspace feature unification forces `modgrad-device/rocm` active." This host has `/opt/rocm/lib/libamdhip64.so.7` and `libhipblas.so.3` (`ldconfig -p`), so the workspace links here.

**What the unification does to tests:** under `--workspace`, ~153 `#[cfg(feature="rocm")]` tests in device/compute/transformer/blt/ctm/ffn/sheaf/isis-runtime **are compiled in**. Under `cargo test -p <crate>` they are **not**, because each of those crates defaults to `[]`. So the same test suite differs between per-crate and workspace runs (see §7).

**wasm:** `modgrad-wasm` builds `ctm`, `codec` and `training` with `[nodef]`. That only holds when wasm is built alone (`-p modgrad-wasm --target wasm32-...`); in a workspace build ctm gets `rocm` and training gets `full`. `modgrad-ctm` has a `wasm-threads` feature (`dep:rayon`) that wasm's `parallel` feature enables.


### Uncompiled source files (on disk, not declared as modules)
| file | LOC | note |
|---|---|---|
| crates/modgrad-ctm/src/bridge.rs | 237 | imports modgrad_transformer GptModel/KvCache/TransformerOps |
| crates/modgrad-ctm/src/cortex.rs | 488 | Column/Cortex, `Projection` |
| crates/modgrad-ctm/src/filter.rs | 507 | all 4 `modgrad_io::Filter` impls |
| crates/modgrad-ctm/src/bio/autonomic.rs | 308 | `// pub mod autonomic; // needs modgrad-io types` (bio/mod.rs:19) |
| isis/runtime/src/neuvola.rs | 307 | imports nonexistent `super::organism`; sole user of persist `Vocab` |
| isis/runtime/src/pedagogy.rs | 231 | same |
| crates/modgrad-autograd/src/{module.rs, value.rs} | 26, 15 | self-labelled "DESIGN NOTE (not compiled)" |

## 3. Duplicated primitives

How this section was built:
- Four read-only `rg` sweeps (parallel sub-agents), spot-checked by hand.
- Caller counts are the number of files where `rg -l` finds the symbol, including the defining file unless noted. They are best-effort: calls through trait methods or glob imports can be missed.
- Uncompiled files are listed first because some greps hit them. These are present on disk but undeclared in their crate:
  - `crates/modgrad-ctm/src/{bridge.rs, cortex.rs, filter.rs}`
  - `crates/modgrad-ctm/src/bio/autonomic.rs` (commented out at `bio/mod.rs:19`)
  - `isis/runtime/src/{neuvola.rs, pedagogy.rs}` (they import a nonexistent `super::organism`)
  - `crates/modgrad-autograd/src/{module.rs, value.rs}` (self-declared "design note, not compiled")
- Any caller below located in one of those files does not count.

### 3.1 Optimizers

The table below lists 37 optimizer-related items. Not all of them are implementations:
- **Not implementations (10 rows):** rows 1, 2, 3, 7, 12, 14, 30, 31, 33 and 34 are traits, configs, factories, dispatch wrappers or FFI.
- **Distinct update-rule implementations, about 27:** each has its own state plus a step function or a kernel body. This is the figure to compare with the earlier "~16".
- **AdamW arithmetic written out literally: 9 places.** These are the dedup target: training/optim.rs, transformer/optim/adamw.rs, compute/tensor.rs, pc/lib.rs, tasks/nn.rs, device tensor.rs Cpu `adamw_step`, device cpu.rs `adamw`, adamw.hip and KFD adamw.s. The sheaf test makes a 10th.
- **Hand-written SGD/momentum sites:** 14 more, listed in 3.1b.

#### 3.1a Named optimizer structs, functions and kernels
| # | name | file:line | kind | variant | callers |
|---|---|---|---|---|---|
| 1 | `Optimizer` trait | crates/modgrad-training/src/optim.rs:20 | trait | explicit-state `init` / `step(w,g,state,lr,grad_clip)` | 7 files: autograd/tests/train_loop.rs, sheaf/src/train.rs, sheaf/tests/train_step.rs, wasm/src/lib.rs, examples/bezier_fit/{model,nn}.rs |
| 2 | `OptimizerConfig` | training/src/optim.rs:39 | struct | lr, wd, β1/β2, eps, grad_clip | 14 files (bezier_fit 7, sheaf 2, wasm, autograd tests, device backend/mod.rs) |
| 3 | `clip_scale` | training/src/optim.rs:~62 | fn | per-tensor L2 clip | internal |
| 4 | `Sgd` | training/src/optim.rs:75 | ZST | SGD with clip. The doc mentions WD but there is none | optim.rs tests only |
| 5 | `Adam` + `AdamState` | training/src/optim.rs:107 / :97 | ZST + state | bias-corrected, clip, no WD | optim.rs tests only |
| 6 | `AdamW` + `AdamWState` | training/src/optim.rs:150 / :154 | ZST + state | bias-corrected, decoupled WD, clip inside step | sheaf train + tests, wasm/src/lib.rs:549, autograd tests, bezier_fit (`HeadOpt`/`MlpOpt`/`EncOpt` nn.rs:137/168/347) |
| 7 | `OuterOptimizer<P>` + `NoOpOuter` | training/src/outer_optimizer.rs:41 / :69 | trait/struct | SparseLoCo protocol stub (no-op) | no real users |
| 8 | `AdamW` (transformer) | crates/modgrad-transformer/src/optim/adamw.rs:7 (step :55) | struct | bias-corrected, WD applied before the update, wd 0.01 default, no clip | transformer train.rs, modgrad-mouth/src/lib.rs:37/:238/:338, examples/mouth_smoke, isis/runtime/src/lm_trainer.rs |
| 9 | `Muon` | transformer/src/optim/muon.rs:25 (step :67) | struct | Nesterov plus Polar-Express orthogonalization, cautious WD | transformer train.rs only |
| 10 | `LayerOptimizers` / `ModelOptimizer` | transformer/src/train.rs:128 / :139 | struct | Muon on matrices, AdamW on embed/head/norm | defining file only (no external user of `transformer::train`) |
| 11 | `Adam` (compute) | crates/modgrad-compute/src/tensor.rs:254 (step :274) | struct | bias-corrected, no WD, no clip | only `MiniCtm::apply_grads` tensor.rs:441 |
| 12 | `OptimizerState` trait | compute/src/optimizer_state.rs:25 | trait | device-resident AdamW (`bc*_inv`, per-tensor WD closure) | compute, device, ffn, facade prelude |
| 13 | `impl OptimizerState for VramMirror` | compute/src/optimizer_state.rs:100 | impl | forwards to KFD `adamw` asm | via `make_optimizer_state` |
| 14 | `make_optimizer_state` | compute/src/lib.rs:31 | factory | returns a KFD VRAM mirror or None | compute, ffn, facade |
| 15 | `VramMirror` | crates/modgrad-device/src/kfd/vram_mirror.rs:39 | struct | w/g/m/v in VRAM | compute, device optim.rs |
| 16 | `FfnAdamW` | crates/modgrad-ffn/src/lib.rs:743 (`step_update` :920, `_vram` :995) | struct | bias-corrected, decoupled WD (0 on embed/LN/bias), global-norm clip | 8 files incl. isis/src/main.rs, training/checkpoint_bundle.rs, facade |
| 17 | `adamw_apply` | ffn/src/lib.rs:1065 | fn | pre-scales grads, then `ops::adamw` | ffn only |
| 18 | `CtmAdamW` | crates/modgrad-ctm/src/train.rs:1133 (step :1163) | struct | majors use `RegionInnerAdamW` on **unclipped** grads; the clip norm is computed over 5 tensors and only scales the lr of minor-tensor SGD; wd 0 | ctm train.rs, bezier_fit/train_supersdf.rs, ocr_smoke/bin/train.rs, v4ctm_classifier |
| 19 | `AdamWBuf` (ctm host) | ctm/src/graph.rs:4261 (step :4271) | struct | m/v pair, caller supplies bc1/bc2, calls `ops::adamw` | graph.rs |
| 20 | `RegionInnerAdamW` | ctm/src/graph.rs:4294 (:4335) | struct | per-region AdamW (NLM, q/kv/mha, out) | graph.rs, train.rs, v4ctm_classifier |
| 21 | `RegionalAdamW` | ctm/src/graph.rs:4384 (step :4515) | struct | global-norm clip on grads; skips non-finite steps; AdamW on majors/connections/router; SGD (`apply_minor`) on minors | **19 files**: ctm tests, mazes (main + 6 bins), minictm, zec_mm_homeostatic, babyai_probe, brain_nas_*, isis/runtime {challenges, lm_trainer, tests}, isis/src/main.rs |
| 22 | `RouterAdamW` | ctm/src/graph.rs:4431 | struct | AdamW on router | graph.rs |
| 23 | `RegionInnerAdamWTyped<D>` | ctm/src/graph.rs:4682 | struct | typed copy of #20 over device `AdamW<D>` | graph.rs |
| 24 | `RegionalAdamWTyped<D>` | ctm/src/graph.rs:4780 (step :4846) | struct | typed copy of #21 (`apply_minor_typed` :4935) | 9 files: ctm tests, babyai_probe, mazes/main.rs, penumbra_arena ×3 |
| 25 | `V4CtmAdamW` | examples/v4ctm_classifier/src/main.rs:38 | struct | own bias correction, wd 0.01, `ops::adamw` | same file |
| 26 | `AdamWBuf` (isis, rocm) | isis/runtime/src/lm_trainer.rs:145 (`step_resident` :187) | struct | resident m/v/g, bias-corrected, `ops::adamw_resident`. **Same name as #19, different type** | lm_trainer.rs, **modgrad-blt/src/trainer.rs:66** (SDK lib importing from the runtime) |
| 27 | `AdamHyper` + `Param::adamw` + `adamw_slice` | crates/modgrad-tasks/src/nn.rs:188 / :182 / :195 | struct + fn | bias-corrected, decoupled WD gated per param | tasks nn/ctm_core/transformer |
| 28 | `Adam` (pc) | crates/modgrad-pc/src/lib.rs:604 | struct | bias-corrected, no WD, nested `Vec<Vec>` | pc + its example |
| 29 | `Adam` (sheaf test) | crates/modgrad-sheaf/tests/contractive_finetune.rs:139 | struct | bias-corrected + WD | test |
| 30 | `AdamWArgs` / `Op::AdamW` | crates/modgrad-device/src/backend/op.rs:91 / :950 | args | precomputed `bc*_inv`, decoupled WD | via `ops::adamw` |
| 31 | `ops::adamw` | device/src/backend/ops.rs:1011 | registry dispatch | — | ctm graph.rs, device optim.rs, ffn, v4ctm_classifier |
| 32 | cpu `adamw` | device/src/backend/cpu.rs:662 | CPU kernel | `w -= lr*(m̂/(√v̂+eps)+wd*w)` | via #31 |
| 33 | `ops::adamw_resident` / `Op::AdamWResident` | ops.rs:1038 / op.rs:952 | unsafe fn | device-pointer AdamW | isis lm_trainer |
| 34 | ROCm `launch_adamw` FFI / `adamw_resident_f32` | device/src/backend/rocm.rs:521 / :3050 (stub :3084) | FFI | — | rocm.rs:1742 |
| 35 | `adamw_kernel` | crates/modgrad-device/kernels/adamw.hip:32 | HIP kernel | same arithmetic as #32 (per its comment) | rocm.rs |
| 36 | KFD `adamw.s` | device/src/kfd/kernels/adamw.s (loaded kfd/mod.rs:78,:458) | GCN asm | same | kfd/stream.rs :1894/:1945/:1993; kfd/accel.rs `try_adamw` :414, `_vram` :622, `_vram_batch` :655; backend/kfd.rs:241 |
| 37 | `AdamW<D: Device>` (typed) | device/src/backend/tensor.rs:1825 (step :1855) | struct | bias-corrected, decoupled WD, no clip, calls `D::adamw_step` | tensor.rs, ctm graph.rs |
| — | `Device::adamw_step` / `sgd_step` | tensor.rs:403 / :312; Cpu :882 / :700 (the Cpu impl is another inline AdamW loop, :1445); Rocm :1408 / :1212 | trait methods | — | via #37, `sgd_step<D>` :1922 |
| — | `BatchedOptimizer`, `CpuBatchedOptimizer`, `KfdBatchedOptimizer` | device/src/backend/optim.rs:46 / :65 / :130 | trait/structs | batched AdamW slots | device, compute optimizer_state.rs |
| — | SGD kernels `ops::sgd_update(_resident)` | ops.rs:1003 / :232; cpu.rs:277; rocm.rs:2179; kfd `sgd_update.s`; accel.rs:401 | kernels | `w -= lr*g` | ctm train.rs `SynapseBlockGrads::apply` :181 |

#### 3.1b Hand-written SGD/momentum update sites (no shared optimizer type)
| site | file:line | variant | callers |
|---|---|---|---|
| `CtmGradients::apply` | ctm/src/train.rs:1063 | clip-norm SGD | `Brain::apply_gradients` :2001 |
| `CtmGradients::apply_minor` | ctm/src/train.rs:1014 | raw SGD on UNet/LN/init/exit-gate | CtmAdamW, RegionalAdamW |
| `SynapseBlockGrads::apply` | ctm/src/train.rs:181 | `ops::sgd_update` plus inline `-= lr*g` | train.rs |
| `RegionalGradients::apply` | ctm/src/graph.rs:3541 | clip SGD | graph.rs |
| `LogitModulator::sgd_step` (dense / low-rank) | ctm/src/logit_modulator.rs:290 / :542 | SGD | examples/brain_qwen_nll |
| `Vin::apply_grads`, `consolidate_move` | ctm/src/vin.rs:1232, :618 | SGD | mazes vin_train, vin_finetune |
| `MiniCtm::apply_grads` | compute/src/tensor.rs:441 | uses compute `Adam` | internal |
| `SpindleProbe::cycle` | ctm/src/bio/consolidation.rs:54 | EMA momentum (SPSA) | none (§6) |
| `Denoiser::train_step` | transformer/src/denoiser.rs:68 | heavy-ball momentum | anneal |
| `pc_infer` | pc/src/reference.rs:114 | inference-state descent | pc |
| test-only SGD | codec/boundary.rs:231, blt/model.rs:2226, training/ctc.rs:394, examples/blt_cerebellum_smoke/tests/organism_proof.rs:164, ctm/tests/outer_halt_gate.rs (2) | SGD | tests |

#### 3.1c Duplication summary
- **5+ independent CPU Adam(W) loops with the same arithmetic:** training/optim.rs:131/188, transformer/optim/adamw.rs:55, compute/tensor.rs:274, pc/lib.rs:626, tasks/nn.rs:195, device tensor.rs Cpu `adamw_step` :1445, sheaf test :155. These sit alongside 3 GPU AdamW kernels (cpu.rs dispatch target, adamw.hip, KFD adamw.s).
- **7 sites compute bias correction themselves:** ctm graph.rs:4534, train.rs:1174, ffn lib.rs:925, isis lm_trainer.rs:201, device tensor.rs:1858, v4ctm main.rs:99, device tests/backend_proptest.rs:387.
- **3 clip policies:**
  - per-tensor (training::optim)
  - global-norm on grads (RegionalAdamW*, FfnAdamW)
  - partial-norm on lr (CtmAdamW)
- **4 optimizer-ish traits:** training `Optimizer`, `OuterOptimizer`, compute `OptimizerState`, device `BatchedOptimizer`.
- **Two types named `AdamWBuf`:** ctm graph.rs:4261 and isis lm_trainer.rs:145.

### 3.2 Gradient systems
| system | file:line | differentiates | callers |
|---|---|---|---|
| **Autograd tape**: `Tape`/`Var`/`Node`/`Grads`, `backward` | crates/modgrad-autograd/src/tape.rs:88/11/15/78, :134; ops.rs:34–351 (add, sub, mul, matmul :63, bias_add, gelu, relu, softplus, sigmoid, soft_threshold, rms_norm :140, layer_norm :159, gather/scatter rows, transpose, stack_rows, bmv_mm :282, softmax_cross_entropy :323, reshape, hcat) | generic | Crate dependents: **only memory, sheaf, wasm**. Files: memory/gated_delta.rs:31 (+ gated_delta_device.rs:348 used as an FD reference in a test), sheaf traced/gpu/train + 13 tests/examples, wasm/src/lib.rs:540, 11 autograd tests |
| `value_and_grad` / `grad` | autograd/src/transform.rs:19 / :34 | JAX-like wrapper | autograd tests, sheaf/src/traced.rs |
| `value_and_grad_fixed_point` | autograd/src/fixed_point.rs:100 | implicit diff at a fixed point | autograd tests only |
| `numeric::Ops` (Eager/Tape) | autograd/src/numeric.rs:19 | eager vs traced | autograd tests |
| `grad_check` | autograd/src/lib.rs:34 | central FD | autograd tests; ffn has its own copy (tests/activation_sparsity.rs:105) |
| **`Vjp` trait** | crates/modgrad-traits/src/vjp.rs:46 | primal/cache/cotangent contract | impls: codec/mlp.rs:165 `MlpVjp`, codec/boundary.rs:191 `BoundaryVjp` (plus test `Square`). No generic consumer (§4) |
| **`Brain` trait** forward_cached/backward/apply_gradients | crates/modgrad-traits/src/lib.rs:162 | per-model tick loop | impls: `Ctm` ctm/train.rs:1763, `RegionalBrain` ctm/graph.rs:7798 |
| **CTM single-region, hand-written host BPTT** | ctm/src/train.rs: linear_backward :41, affine_ln_backward :85, silu_backward :121, per_neuron_glu_backward :146, block_backward :232, unet_backward :435, superlinear_backward :489, sync_backward :524, mha_backward :603, nlm_backward :739, `Ctm::backward` :1935, backward_from_activated(_bptt) :2069/:2096, train_step :1376 | CTM | ctm, mazes/main.rs, ocr_smoke, v4ctm_classifier, bezier_fit/train_supersdf |
| **CTM typed device path (a second hand-written CTM backward)** | ctm/src/forward.rs: ctm_backward_typed :1464, _mem :1483, _batched :1656, ctm_backward_from_d_activated(_bptt)(_batched) :1804/:1844/:1970/:1989, nlm_backward_batched :2230, multihead_attention_backward_typed :2518, mha_single_token_backward_batched :1104; weights.rs backward_*_proj :451–551; synapse.rs backward(_batched) :1020/:1083/:1312/:1485 | CTM on `Tensor<D>` | ctm, ctm tests, tasks/ctm_core.rs |
| **RegionalBrain (host)** | ctm/src/graph.rs: regional_train_step* :3936–4018, regional_train_token* :5019–5089, multi_byte_train_step :5162 (def only), zero_backward :3667 | multi-region brain | 18 files (ctm tests, brain_nas, 6 mazes bins, zec_mm, isis/runtime tests); `regional_train_token*`: minictm, isis challenges, isis main |
| **RegionalBrain (typed)** | graph.rs: regional_backward_typed_with_d_obs :6147, regional_backward_typed :6405, _batched :6423, regional_train_step_batched :6471 | multi-region brain on `Tensor<D>` | graph, tests/regional_bptt_fd.rs, babyai_probe, mazes/main.rs, penumbra_arena |
| CTM extras | latent.rs think_backward :61/:159, predict_backward :220; cerebellum.rs backward_out :162; modulator.rs :101–134; vin.rs `Vin::backward` :1021; logit_modulator.rs :211/:254/:431/:488 | latent heads, cereb projection, VIN, logit modulator | vin: mazes bins, wasm, planning |
| **Transformer host training** | transformer/src/train.rs: backward_lm_head :236, backward_scaled_rms_norm :266, backward_linear :304, backward_relu_squared :332, backward_softmax :346, backward_rope :359, backward_rms_norm :379, backward_attention_head :417 / _layer :467 (**0 callers**), backward_train(_with) :938/:959 | GPT | **no external callers** (commit aa610af already deleted `transformer train::train`) |
| Transformer seq | transformer/src/seq.rs: backward_seq_input :255, rms_backward_add :343, attn_backward :404, backward_logits_rows :517 | Llama-family seq (SmolLM3 mouth path) | chess, io, mouth, tasks/sudoku, device, mouth_smoke, smollm3_parity |
| Transformer resident (GPU) | transformer/src/resident.rs: backward :671/:1923/:2419/:3274, backward_full_sequence_step :1258/:2641, rope_backward :1728, rms_norm_backward_per_head :1762, forward_for_backward :2212/:3186 | `GptModelResident` | 29 files (blt 9, isis/runtime 4, ctm 3, examples 8 …) |
| Diffusion | transformer dblock.rs:94, adaln.rs:68, denoiser.rs:48 | DiffusionBlocks | anneal |
| **FFN** | ffn/src/lib.rs ffn_backward :503, _with :525, layer_norm_backward_batched :649; resident.rs backward :315 | FFN LM | ffn, isis main, facade |
| **BLT** | blt model.rs :415/:518/:676/:726/:1851/:1974/:2074; encoder.rs:852; decoder.rs:596/:1371; cross_attn.rs :1511/:1756/:1974 | BLT | blt, blt_cerebellum_smoke test, isis/runtime language_model.rs, lm_trainer.rs |
| isis layers | isis/runtime/src/layer.rs backward :122/:227/:399/:620; language_model.rs :121–234 | `LinearLayer`, LM trait | isis/runtime |
| **Sheaf (both tape and hand-written)** | tape: sheaf/src/traced.rs (`value_and_grad_logits_window`, train.rs:25/34). Hand-written fused: fused.rs matvec_bwd :339, x_update_bwd :515, cg_bwd :625, admm_backward :750. GPU: gpu.rs try_backward :292, `AdmmCore::backward` :329; unified by `trait AdmmCore` traced.rs:1181 | Sheaf-ADMM unrolled solver | sheaf (15 files), wasm |
| **PC** | pc/src/lib.rs bp_grads :338, pc_grads :523, weight_grads :504, grad_h :421; reference.rs pc_infer :114 | MLP: BP vs predictive coding | pc only |
| compute | neuron.rs backward :232/:483/:788/:1154, host_linear_backward :2233; tensor.rs linear_backward :186, snake_backward :111, silu_backward :228, cat_cols_backward :238 | Linear*, MiniCtm | compute users |
| codec | mlp.rs linear_backward_seam :67, backward :137/:175; boundary.rs linear_backward_seam :75 (a copy of mlp's), backward :156/:202; retina.rs backward :279, leaky_relu_backward :1254; ngram_hash.rs embed_bytes_backward :206; fsq.rs fsq_backward :44 | heads, conv retina | codec, bezier_fit |
| tasks | tasks/src/nn.rs linear_bwd :64, ln_bwd :96; transformer.rs attn_bwd :210; ctm_core.rs backward :60 | modgrad-tasks' own tiny transformer and **its own CTM core** | tasks |
| mouth / memory | mouth lib.rs backward :181/:448; memory gated_delta_device.rs step_backward :203, backward :314 | xattn bridge, gated delta | mouth, ctm forward plumbing |
| bezier_fit | examples/bezier_fit/src/model.rs backward :207, leaky_relu_backward :46; nn.rs leaky_bwd :251 | example heads | example |
| **Device backward ops/kernels** | op.rs: SuperLinearBwdDw/Dx(Resident) :297/:316/:1019/:1029, RmsNormBackwardResident :535 (**unsupported on CPU, no ROCm arm, wrapper ops.rs:579 has 0 callers**), RopeBackwardResident :572, LayerNormBackwardResident :732, SoftmaxBackwardResident :755, ActivationBackwardResident :778, GluBackwardResident :799, LayerNormBwd :857, SiluBwd :905, GluBwd :919, PerNeuronGluBwd :926, SyncBackwardScatter :1054, BmvMmBackward(Resident) :1155/:1194. HIP: kernels/rms_norm_backward.hip (**compiled by build.rs:122, never bound**), rope_backward.hip. KFD asm: superlinear_bwd, sync_backward, ln_bwd, silu_bwd, glu_bwd, per_neuron_glu_bwd .s. backend/tensor.rs: 46 bwd fns incl. `Linear<D>::backward` :2046 | primitives | ctm typed path, transformer resident, blt |

**Finite-difference gradchecks:** 50+ FD tests spread over autograd, ffn, ctm (logit_modulator 4, latent 4, train 2, synapse 2, forward 1, graph 1, vin 1, tests/regional_bptt_fd.rs), transformer 8, blt 1 (ignored), sheaf 4, pc 2, tasks 2, training/ctc 2, memory 2, mouth 3, codec 2, compute 1, traits 1 and device 1. Each crate has its own FD helper (autograd `grad_check`, ffn `grad_check`, ctm `fd_check` tests/regional_bptt_fd.rs:272, blt `fd_num_and_loss_mag` :538, pc `finite_difference_grads` :32); the rest are inline.

**Count of independent gradient systems:** 1 tape (autograd) + Vjp contract (2 impls) + about 14 hand-written families: CTM host, CTM typed, Regional host, Regional typed, transformer host, transformer seq, transformer resident, diffusion, FFN, BLT, sheaf fused/GPU, PC, tasks, codec heads. Only memory, sheaf and wasm use the tape. The CTM, transformer and BLT are not differentiated by it.

### 3.3 Linear layers and matmul wrappers
**Linear-layer structs:**
| struct | file:line | notes | callers |
|---|---|---|---|
| `Linear` | crates/modgrad-compute/src/neuron.rs:58 | host; backward :232 | 25 import sites (ctm 11, ffn 3, blt 2, compute, codec, device, mouth, transformer, isis/runtime 2, cortex_cerebellum_reader) |
| `LinearResident`, `LinearResidentBf16`, `LinearResidentStreaming`, `LinearResidentQuantized` | neuron.rs:130 / :368 / :628 / :909 | GPU-resident variants | 15 / 3 / 3 / 3 files |
| `SuperLinear`, `SuperLinearResident` | neuron.rs:1396 / :1264 | per-neuron MLP | 19 files across both |
| `Linear<D: Device>`, `SuperLinear<D>` | crates/modgrad-device/src/backend/tensor.rs:1972 / :2175 | typed duplicates of the compute versions (its doc at :1968 says so) | 11 files (ctm 5, device 5, penumbra_arena) |
| `LinearLatent<D>` / `LinearSurprise<D>` | ctm/src/latent.rs:22 / :188 | wrappers | ctm |
| `LinearLayer` | isis/runtime/src/layer.rs:183 | runtime wrapper | 1 file |
| `Dense` / `LDense` | sheaf/src/ops.rs:7 / traced.rs:32 | sheaf eager / tape | sheaf |
| `Param` / `Head` | tasks/src/nn.rs:153 / :210 | own w/b plus m/v | tasks |
| `MlpHead` / `BoundaryHead` | codec/src/mlp.rs:23 / boundary.rs:26 | 2-layer heads; `linear_forward_seam`/`linear_backward_seam` duplicated (mlp.rs:54/67, boundary.rs:61/75) | codec, bezier_fit |
| `Projection` (attribution), `CerebProjection` (ctm cerebellum.rs:34), `VisualProjector` (codec/vlm_projector.rs:34) | | | own crates. `Projection` in ctm/cortex.rs:88 is uncompiled |

**Matmul / matvec / GEMM helpers:**
| helper | file:line | where | callers |
|---|---|---|---|
| `ops::matmul_nn/nt/tn`, `matvec`, `matvec_t` | crates/modgrad-device/src/backend/ops.rs:49/60/71/82/93 | registry (CPU/KFD/ROCm) | 19 files (ctm 6, codec 4, autograd 3, device 2, blt, compute, ffn, transformer) |
| `ops::*_resident` (matvec, matvec_t, matmul_resident_{nn,nt,tn}, bf16 variants, super_linear_fwd, bmv_mm) | ops.rs:119–1233 | GPU | compute neuron, transformer resident, blt |
| cpu `matmul`, `sgemm_par`, `matvec`, `matvec_t`, `super_linear_fwd`, `matmul_nn_2x2`, `matvec_identity_plus_bias` | device/backend/cpu.rs:423/452/485/506/678/834/849 | CPU kernels | via ops |
| ROCm hipBLAS FFI (Sgemv/Sgemm/SgemmStridedBatched) plus ~20 wrappers incl. quantized q4k/q5k/q6k(_dp4a) | device/backend/rocm.rs:91/118/140, :681–2882 | GPU | via ops |
| HIP quant kernels | device/kernels/matvec_q{4,5,6}k*.hip | GPU | rocm.rs |
| KFD asm (matvec, matvec_t, matvec_tiled, matvec_q4k, matmul, matmul_small, matmul_blocked, matmul_dbg, outer_product, matvec.cl) | device/src/kfd/kernels/ | GPU | stream.rs (8 wrappers :304–798), accel.rs (`try_matvec` :163, `try_matvec_t` :188, `try_matmul` :511, `_va` :702, `_t` :730, `_grad` :786), dispatch_queue.rs (:182/:235/:264), llm.rs (:468/:813/:847/:878), inference.rs (:865/:884) |
| `qmatvec` | kfd/quant_dot.rs:305; **duplicate** in crates/modgrad-gemma/src/rocm_gemma.rs:291 | GPU | 2 files |
| legacy `gpu::matvec` / `try_matvec` (Vulkan) | device/src/gpu.rs:373 / :505 | GPU | 5 files |
| CUDA `matvec` / `try_matvec(_on)` | device/src/cuda.rs:52/221/249 | GPU | device |
| sheaf HIP `bmv` / `bmv_bwd` / `sgemm` | device/backend/sheaf_hip.rs:194/202/502 | GPU (separate code object) | sheaf gpu.rs |
| `Device` trait matvec/matmul_* (trait, Cpu, Rocm, free fns) | backend/tensor.rs:88–119, 441–496, 1004–1056, 1635–1666 | typed | ctm typed path |
| compute `backend::matvec_tiled` / `matvec`; `tensor_device::matmul` ×3, `matmul_checked`; `tensor::linear_forward` | compute/backend.rs:417/652; tensor_device.rs:231/236/265/479; tensor.rs:46 | dispatch / CPU | compute |
| `TransformerOps::matvec_nobias` | transformer/src/ops.rs:17 (+ impls :60/:180) | CPU | transformer |
| `gemm_nt` / `gemm_nn` / `set_device_gemm` | transformer/src/seq.rs:79/107/50 | CPU + device hook | seq.rs |
| `matmul_rayon` / `_t_rayon` / `_grad_rayon` | ffn/src/lib.rs:330/348/364 | CPU | ffn |
| `gemm` / `sgemm_par` / `linear_fwd` | tasks/src/nn.rs:11/28/56 | CPU. `sgemm_par` repeats the name of device cpu.rs:452 | tasks |
| autograd `matmul` / `bmv_mm`; sheaf `matvec` (traced.rs:301, fused.rs:287); pc `mm_x_wt` (lib.rs:124); ctm `matvec_batch`/`matvec_bias_batch` (frozen_transformer.rs:270/282) | | CPU | local |

### 3.4 RNGs
- **Determinism:** every PRNG takes an explicit u64 seed **except** `NeuralComputer::new` (ctm/src/graph.rs:8202, `SystemTime::now()` nanos; verified).
- **`rand` crate:** used only by modgrad-chess (7 files) and modgrad-tasks (10 files), via `StdRng::seed_from_u64`. penumbra_arena declares `rand 0.8` (optional) but never uses it.

| PRNG | file:line | algorithm | callers |
|---|---|---|---|
| `SimpleRng` | crates/modgrad-compute/src/neuron.rs:1358 | MMIX LCG + Box-Muller | **47 files** (ctm, codec, blt, ffn, transformer, mouth, attribution, data, isis/runtime, ~10 examples) |
| `mix_seed` | neuron.rs:1381 | splitmix64 finalizer | 7 files |
| `SimpleRng` (private copy) | ctm/src/cerebellum.rs:434 | MMIX LCG (shadows the compute one) | cerebellum.rs |
| `mix64` | tasks/src/lib.rs:132 | splitmix64 | tasks |
| `StdRng` | tasks/src/lib.rs:119; chess/src/env.rs:323 | ChaCha | chess, tasks |
| `Rng` (pc) | pc/src/lib.rs:88 | splitmix64 | pc |
| `Rng` (sheaf) | sheaf/src/train.rs:107 | xorshift64* | sheaf |
| `MazeRng` | examples/mazes/src/maze_gen.rs:33 | MMIX LCG | 18 mazes files |
| `Rng{state}` / `XorRng` | penumbra_arena/src/replay.rs:18 / checkpoint.rs:149 | xorshift64, the same algorithm twice in one crate | penumbra |
| `Lcg` ×4 | anneal/src/convergence.rs:20; ocr_smoke/src/render.rs:165; transformer/src/denoiser.rs:117 (test); ctm/src/vin.rs:1339 (test, actually xorshift64*) | LCG | local |
| `Rng(u64)` ×6 | examples dream_gallery:109, filter_viz:35, maze_viz:30, parity:119, parity/bin/export.rs:26, retina_viz:34 | MMIX LCG | local |
| `Rng(pub u64)` | examples/bezier_fit/src/synth.rs:22 | xorshift64* | bezier_fit |
| test `Rng(u64)` ×4 | codec/tests/retina_wall_eval.rs:23; ctm/tests/{maze_ctm_model:16, gpu_maze_train:17, maze_reach_eval:18}; transformer/src/seq.rs:633 | xorshift64 | tests |
| sampler inline rngs | traits/src/lib.rs:587/635 (TopK/TopP); isis/runtime/src/sampler.rs:155 | xorshift64 | samplers |
| fn-style: `lcg`, `rng_normal` ×3, `simple_rng_normal`, retina xorshift, `xorshift64_star`, `rng_next_f32`, `splitmix`, `splitmix64_step`, `lcg_uniform` ×2, `lcg_bytes` | zec_mm:284; bezier_fit prep_supersdf:125, model.rs:119; codec boundary.rs:97, mlp.rs:88, retina.rs:40/:791; pretrain_retina:197; sonotxt main.rs:495; mazes vin_finetune:336; codec snac.rs:358; blt model.rs:834/1015 (test); blt tests/gradcheck.rs:1007 | various | local |
| **inline magic constants** | MMIX `6364136223846793005` at ~75 sites (debugger, v4ctm, isis training_data/challenges, ~12 examples, codec ×20, device tensor.rs + 14 proptest sites, training ctc, data stream ×2, io dataloader, ctm graph.rs:8324); splitmix `0x9E3779B97F4A7C15` at ~10 sites (compute ops.rs:22, codec snac/vlm_projector, penumbra, mazes vin_vs_sheaf, chess curriculum) | | |

Total: about 30 named PRNG types/fns plus about 85 inline LCG/splitmix sites. Only `SimpleRng` is shared across crates.

### 3.5 Attention implementations
| name | file:line | variant | backward? | callers |
|---|---|---|---|---|
| `CausalSelfAttention::forward_one` / `forward_prefill` / `new` | crates/modgrad-transformer/src/attention.rs:120 / :259 / :52 (type :26) | host: causal decode/prefill, GQA, RoPE, opt. QK-norm, SWA, sink bias | no (see train.rs/seq.rs) | forward_one: transformer resident(5), model(2), seq, block (the ctm/bridge.rs hit is uncompiled). `new`: 26 (transformer, isis lm_trainer, 6 examples) |
| `seq.rs attn_forward` / `attn_backward` | transformer/src/seq.rs:354 / :404 | host rayon, causal per Segment, GQA; RoPE in caller; no SWA | yes | seq.rs only |
| inline attention in `backward_train_with` | transformer/src/train.rs:959 (:1111) | host, causal, GQA, RoPE | yes | train.rs only |
| `backward_attention_head` / `_layer` | transformer/src/train.rs:417 / :467 | host per-head backward | bwd only | **0 (dead)** |
| `AttentionResident::forward` (struct :110) | transformer/src/resident.rs:237 | GPU (HIP matvec + MIOpen softmax), causal decode, GQA, RoPE, QK-norm, SWA, sink | yes: :671, `backward_full_sequence_step` :1258 | 56 refs (transformer 32, blt 22, io 2); via `GptModelResident` (149 refs) |
| `KvCacheResident` / `KvCache<State>` | transformer/src/kv_cache_resident.rs:104; kv_cache.rs:69 | GPU / host KV caches | — | 32 / 3 |
| `CrossAttention::forward_encoder/_decoder` (struct :160) | crates/modgrad-blt/src/cross_attn.rs:260 / :422 | GPU + host softmax; non-causal bytes↔patches cross-attn, MHA, RMSNorm inputs, no RoPE | yes: :1200/:1359, `cross_attn_encoder_backward` :1511, `_decoder_backward` :1756 | blt encoder/decoder; **mouth** (`new`, `forward_decoder_for_backward`, `cross_attn_decoder_backward`) |
| BLT host grad accumulators | blt encoder.rs:1213, decoder.rs:1522/:1545 | — | bwd | local |
| `GatedXAttn` (wrapper) | crates/modgrad-mouth/src/lib.rs:77 | tanh-gated wrapper over BLT `CrossAttention` | delegates | mouth, mouth_smoke |
| `multihead_attention(_with_attn)` | crates/modgrad-ctm/src/forward.rs:514 / :530 | host, one sync query over N obs tokens (non-causal cross-attn), packed in_proj, no RoPE | no | forward.rs |
| `multihead_attention_with_cache_typed` / `_backward_typed` / `_typed_helper` | ctm/src/forward.rs:2440 / :2518 / :2602 | typed `Tensor<D>` copy of the same CTM attention | yes | forward.rs |
| `mha_forward_cached` / `mha_backward` | ctm/src/train.rs:556 / :604 | **third copy** of the CTM cross-attn | yes | train.rs |
| `gqa_attention` | ctm/src/frozen_transformer.rs:311 | host causal prefill GQA (frozen Qwen/Llama cerebellum) | no | 1 |
| `attn_fwd` / `attn_bwd` | crates/modgrad-tasks/src/transformer.rs:180 / :210 | host, **non-causal**, MHA packed qkv, no RoPE | yes | tasks |
| `tensor::sdpa<D>` | crates/modgrad-device/src/backend/tensor.rs:1743 | in the device crate but host-bridged (to_vec plus CPU loops); causal, GQA, SWA, softcap | no | device tests/typed_sdpa.rs, examples/gemma4_infer.rs |
| `sdpa_decode_kernel` (HIP) | device/kernels/sdpa_decode.hip:18; `kern::sdpa_decode` rocm.rs:1003 | GPU decode, GQA, SWA | no | gemma/rocm_gemma.rs, device examples/rocm_glue_check.rs |
| `sdpa_decode_flash_kernel` (HIP) | device/kernels/sdpa_decode_flash.hip:37; rocm.rs:1010 | GPU flash online-softmax decode | no | **0 (unused)** |
| `cpu_attention` | device/src/kfd/llm.rs:986 | host decode (KFD LLM path), GQA, softcap | no | llm.rs |
| `Gemma4Model::cpu_attention_layer` | device/src/kfd/inference.rs:984 | host decode reading the VRAM KV cache, GQA, per-layer SWA | no | inference.rs |
| `RocmGemma::layer` | crates/modgrad-gemma/src/rocm_gemma.rs:429 | GPU Gemma4 decode, QK-norm, NEOX RoPE, SWA, calls `sdpa_decode` | no | gemma |
| `simple_attention` | compute/src/neuron.rs:1508 | host single-query toy | no | **0 (dead)** |
| `forward_with_attn_trace` | codec/src/retina.rs:1366 | wrapper over the ctm attention trace | — | attention_viz, mazes export |

Counts: causal self-attention appears about 9 times (attention.rs, seq.rs, train.rs inline, resident GPU, frozen_transformer, tensor::sdpa, kfd llm, kfd inference, and the HIP decode and flash kernels). The CTM cross-attention MHA appears 3 times (forward.rs host, forward.rs typed, train.rs). The tasks crate has a fourth, non-causal MHA.

### 3.6 LayerNorm / RMSNorm
There is no GroupNorm, BatchNorm or InstanceNorm anywhere.
| name | file:line | kind | fwd/bwd | CPU/GPU | callers |
|---|---|---|---|---|---|
| `RmsNorm` / `ScaledRmsNorm` | crates/modgrad-transformer/src/norm.rs:12 / :47 | RMS | fwd | CPU | 21 / 15 (transformer, isis lm_trainer, io/qwen2, ctm qwen_cerebellum, 6 examples) |
| `TransformerOps::rms_norm` / `scaled_rms_norm` | transformer/src/ops.rs:13/34, :51/:103, :176/:201 | RMS | fwd | CPU | train.rs, seq.rs |
| `scaled_rms` | transformer/src/block.rs:266 | RMS (duplicate) | fwd | CPU | seq, block |
| `backward_scaled_rms_norm` / `backward_rms_norm` / `rms_norm_slice` | transformer/src/train.rs:266 / :379 / :1237 | RMS | bwd/bwd/fwd | CPU | train, seq |
| `rms_backward_add` | transformer/src/seq.rs:343 | RMS | bwd | CPU | seq |
| `rms_norm_backward_per_head` | transformer/src/resident.rs:1762 | per-head QK RMS | bwd | host side of GPU | resident.rs (15) |
| `AdaLn` | transformer/src/adaln.rs:16 | adaptive RMS | fwd+bwd | CPU | dblock |
| BLT RMS backward helpers (**5 near-duplicates**) | blt cross_attn.rs:1974; model.rs:1851, :1868; decoder.rs:1371, :1389 | RMS | bwd | CPU | blt |
| frozen `rms_norm` | ctm/src/frozen_transformer.rs:249 | RMS | fwd | CPU | local |
| kfd `rms_norm` (Plain / GemmaPlusOne) | device/src/kfd/llm.rs:921 | RMS | fwd | CPU | llm.rs |
| `Gemma4Model::rms_norm_cpu/_inplace/_scaled/_scaled_inplace` | device/src/kfd/inference.rs:331–359 | RMS | fwd | CPU | inference.rs |
| `affine_layer_norm` | ctm/src/synapse.rs:30 | LN | fwd | dispatch | 1 |
| `affine_ln` | ctm/src/forward.rs:640 | LN | fwd | CPU | 2 |
| `affine_ln_forward` / `_backward` | ctm/src/train.rs:70 / :85 | LN | fwd/bwd | CPU | train.rs |
| `layer_norm_forward_batched` / `_backward_batched` | ffn/src/lib.rs:378 / :649 | LN | fwd/bwd | CPU | ffn |
| `layer_norm` | compute/src/neuron.rs:44 | LN (no affine) | fwd | CPU | **0 non-test** |
| `ComputeBackend::layer_norm_inplace` and inline LN in `synapse_fused` | compute/src/backend.rs:783, :435/:470 | LN | fwd | CPU | compute |
| `trait LayerNorm` (Cpu/Vram impls) | compute/src/tensor_device.rs:291 | LN | fwd | CPU+VRAM | own tests only (re-exported in facade prelude) |
| `per_token_layernorm` / `spatial_layernorm_chw` | codec/src/retina.rs:983 / :1214 | LN | fwd | CPU | retina |
| `ln_fwd` / `ln_bwd` | tasks/src/nn.rs:76 / :96 | LN | fwd/bwd | CPU | tasks |
| sheaf `rms_norm` / `layer_norm` | sheaf/src/ops.rs:61 / :74 | RMS/LN | fwd | CPU | sheaf forward |
| autograd `rms_norm` / `layer_norm` | autograd/src/ops.rs:140 / :159 | RMS/LN | fwd + tape | CPU | sheaf traced, tests |
| `Device::layer_norm/rms_norm/layer_norm_train/layer_norm_bwd` | device/backend/tensor.rs trait :212/:223/:372/:388; Cpu :529–863; Rocm :1086–1453; free fns :1686–1812 | LN/RMS | fwd+bwd | CPU+ROCm | ctm synapse(11), forward(4), weights(3); gemma4_infer |
| `Op::LayerNormFwd/Bwd/LnSiluFwd/LayerNormInplace` | device/backend/op.rs:837/857/–/1109; cpu.rs:540/563/599/800; ops.rs:906/917/931/1157 | LN | fwd/bwd | CPU+KFD | ctm synapse/weights/train |
| `Op::LayerNormResident/BackwardResident` → MIOpen | op.rs:593/:732; rocm.rs:3247/:3531 (FFI :339/:357) | LN | fwd/bwd | GPU (MIOpen) | ctm synapse(4), ffn resident |
| `Op::RmsNormResident` → `rms_norm_resident_f32` (two cfg variants) | op.rs:499; rocm.rs:2949/:2979 | RMS | fwd | GPU (custom HIP) | 23 (transformer resident 10, blt 12, tensor) |
| `Op::RmsNormBackwardResident` / `ops::rms_norm_backward_resident` | op.rs:535; ops.rs:579 | RMS | bwd | **unimplemented**: CPU returns Unsupported, no ROCm arm | **0 callers (verified)** |
| `rms_norm_kernel` HIP | device/kernels/rms_norm.hip:28 | RMS | fwd | GPU | gemma rocm_gemma (8) |
| `rms_norm_backward_dx/_dweight_kernel` HIP | device/kernels/rms_norm_backward.hip:47/:132 | RMS | bwd | GPU | **compiled by build.rs:122, no FFI binding (dead)** |
| sheaf HIP `rmsnorm_fwd/bwd_f32`, `layernorm_fwd/bwd_f32` | device/kernels/sheaf.hip:673–721; backend/sheaf_hip.rs:308–359 | RMS/LN | fwd+bwd | GPU (separate code object) | sheaf gpu.rs |
| KFD asm `layer_norm.s`, `ln_bwd.s`, `ln_silu.s` | device/src/kfd/kernels/ | LN | fwd/bwd/fused | GPU | stream.rs `layer_norm_inplace` :1441, `ln_backward` :1553 (ctm train.rs); accel.rs `try_layer_norm_inplace` :334. **0 callers:** `layer_norm_zerocopy` :705, `try_ln_backward` :476, `enqueue_ln_silu`/`enqueue_layer_norm` dispatch_queue.rs:211/:363 |
| inline LN | ffn/src/resident.rs:664 (test); babyai_probe main.rs:546; cifar10_probe main.rs:33 | LN | fwd | CPU | local |

Totals: about 13 host RMS implementations, about 10 host LN implementations, and 4 GPU norm kernel families (MIOpen LN; custom rms_norm.hip plus its dead backward; sheaf.hip RMS/LN; KFD asm LN).

### 3.7 Checkpoint / serialization formats
`modgrad_persist::persist::{save,load}` picks the format from the file extension: `.json` gives NAMED serde_json, anything else gives POSITIONAL wincode (byte-compatible with bincode 1.x). So every persist-backed type has two on-disk forms. bincode and wincode coexist (`persist.rs:153 estimated_size` still calls `bincode::serialized_size`).
| path | file:line | format | positional/named | magic/version | types | callers |
|---|---|---|---|---|---|---|
| `persist::save/load` (+ `save_to_bytes`/`load_from_bytes` :86/:102, 0 callers) | crates/modgrad-persist/src/persist.rs:63 / :124 | wincode or serde_json; headerless bin falls back to JSON | `.bin` POSITIONAL / `.json` NAMED | `b"ISIS"` + u8 VERSION=1 (:28-29), bin only, rejects newer | CtmWeights (ctm/weights.rs:166), RegionalWeights (graph.rs:2138), RegionalAdamW (:4660), FfnWeights (ffn:196), FfnAdamW (:913), MemoryBank (io/memory.rs:255/260), VisualCortex (codec/retina.rs:1532), VqVae (vqvae.rs:386), AudioCodec (audio_codec.rs:282), Genome (genome.rs:355), `CheckpointManager<T>` (training/checkpoint.rs:63), penumbra RegionalWeights (checkpoint.rs:31/41) | RegionalWeights::load 8, RegionalAdamW::load 4, CtmWeights::load 4, VisualCortex::load 7, FfnWeights/FfnAdamW 1 each; VqVae/AudioCodec::load 0; `CheckpointManager` only its own test |
| `MemoryBank::save/load` | modgrad-io/src/memory.rs:238 / :245 | JSON pretty | NAMED | none | MemoryBank | internal |
| `CheckpointBundle::save/load`, `save_training_checkpoint` | crates/modgrad-training/src/checkpoint_bundle.rs:163 / :195 / :236 | bincode, tmp+rename | POSITIONAL | `b"MGCK"` + u32 CURRENT_SCHEMA=1 + `model_kind` string | `<FfnWeights,FfnAdamW>`, `<RegionalWeights,RegionalAdamW>` | isis/src/main.rs:323/457/559/981/1463 |
| `NeuralComputer::save/load` | ctm/src/graph.rs:8229 / :8255 | persist weights + bincode `NcContinuity` sidecar | POSITIONAL | sidecar headerless | NeuralComputer | isis main, plural_nc, graph |
| `MemoryFile` | isis/runtime/src/plural_nc.rs:44 | bincode | POSITIONAL | `version: u32 = 2` field, no magic | Organism memory | in-file |
| `GptWeights::save_raw/load_raw` | transformer/src/weights.rs:102 / :148 | custom LE binary | POSITIONAL (names collected, not written) | u32 0x49534953 ("SISI" on disk); version written, not checked | GptWeights | **0 (dead)**. Module doc mentions flatbuffers |
| `save_blt_model` / `load_blt_model_into(_from_path)` | blt/src/checkpoint.rs:138 / :187 / :245 | custom LE binary | POSITIONAL (canonical order, lengths validated) | `b"BLTCKPT1"` + u32 FORMAT_VERSION=1; self-described "NOT a stable format"; no optimizer state | BltModel | blt_lifecycle only |
| sheaf `save_checkpoint` / `load_checkpoint` | sheaf/src/train.rs:273 / :296 | JSON `{params:{name:{shape,data}}}` | NAMED | none | sheaf params | sheaf tests, examples/train_maze, mazes vin_vs_sheaf |
| WASM/JSON weight exports | mazes/bin/export.rs:308, brain_train.rs:623-640, vin_train.rs:511; parity/bin/export.rs:200; bezier_fit/train_supersdf.rs:325 | serde_json of whole structs | NAMED (serde field names) | none | CtmWeights, RegionalWeights + VisualCortex, VinReadout, supersdf | modgrad-wasm `load_learned_vin` :140, `load_brain_weights` :498, `load_sheaf` :737 |
| telemetry / BrainArch JSON | io/telemetry.rs:239; ctm/search_space.rs:263 | JSON | NAMED | none | non-weight | — |
| `Bpe::save/load` | persist/src/bpe.rs:215 / :236 | tokenizer state | — | — | Bpe | io/dataloader |
| FlatBuffers | root Cargo.toml (`flatbuffers = "25.2.10"`) | — | — | — | **unused, no `.fbs` files** | — |
| safetensors writing | — | — | — | — | **none**; all safetensors code is read-only | — |

Summary: 6 binary formats (persist wincode, CheckpointBundle bincode, NC sidecar bincode, MemoryFile bincode, GptWeights raw, BLT raw) and 3 JSON conventions (serde struct dumps, sheaf named-tensor JSON, MemoryBank). 4 carry magic+version (ISIS, MGCK, BLTCKPT1, the unchecked SISI); MemoryFile has a version field only. Every binary format is positional. The only named and schema-tolerant one is sheaf's JSON.

### 3.8 Weight loaders
| loader | file:line | format | maps onto | callers |
|---|---|---|---|---|
| `GgufFile::parse` (the only GGUF parser; dequant :364–488) | crates/modgrad-device/src/kfd/gguf.rs:98 / :153 | GGUF | — | 14 (sonotxt, transformer arch, gemma, codec orpheus example, 9 device examples) |
| `LlmWeights::load_from_gguf` / `populate_from_gguf` | device/src/kfd/llm.rs:233 / :150 | GGUF | KFD Llama/Orpheus | sonotxt, orpheus examples |
| `Gemma4Model::load` | device/src/kfd/inference.rs:110 | GGUF (Q4_K into VRAM) | KFD Gemma4 | 3 |
| `RocmGemma::load` | crates/modgrad-gemma/src/rocm_gemma.rs:94 | GGUF | HIP Gemma4 | gemma serve_model, example |
| `TransformerArch::from_gguf` | transformer/src/arch.rs:59 | GGUF metadata | generic arch | **no external users** |
| gemma4_infer `load` | device/examples/gemma4_infer.rs:58 | GGUF → `Tensor<Cpu>` | typed demo | example |
| `kfd::safetensors_loader::load_from_safetensors` | device/src/kfd/safetensors_loader.rs:109 | safetensors (sharded, bf16/f16) with HF→GGUF renaming | LlmWeights | io/hf_llama.rs, sonotxt |
| `config_from_hf_json` / `load_hf_llama_family` / `hf_cache_snapshot` | crates/modgrad-io/src/hf_llama.rs:31 / :106 / :151 | HF config.json + safetensors (via the kfd loader) | host `GptModel` via `seq::llama_family_model` (SmolLM3-3B) | smollm3_parity, mouth_smoke, mouth tests, io tests |
| `SafetensorsFile::load` / `read_tensor` | io/src/safetensors.rs:38/49/106 | safetensors (2nd parser) | — | io/qwen2.rs |
| `load_qwen2_5_0_5b` | io/src/qwen2.rs:133 (config hard-coded :88) | safetensors bf16 | `GptModelResident` | qwen_load_smoke, qwen_chat, brain_qwen_nll, blt tests/byteify |
| `FrozenTransformer::load` + `parse_safetensors` | ctm/src/frozen_transformer.rs:80 / :374 | safetensors (3rd parser) + manual config | frozen Qwen/Llama cerebellum | isis/src/main.rs |
| `SnacDecoder24k::load_from_safetensors` | codec/src/snac_loader.rs:54 | safetensors (4th, via the `safetensors` crate) | SNAC audio decoder | sonotxt, codec examples |
| `OnnxCerebellum::load` | isis/runtime/src/onnx_cerebellum.rs:28 | ONNX (ort) | frozen cerebellum | isis main |
| `OnnxBackend::load` | io/src/inference.rs:21 | ONNX | io Backend | **0 (dead)** |

Summary: 4 safetensors readers, 1 GGUF parser feeding 3 GGUF model loaders (+1 unused arch spec), 2 HF-config sources (json-driven and hard-coded Qwen). The GGUF parser and the main safetensors loader live under `modgrad-device::kfd`, so any loader depends on the device crate's KFD module.

### 3.9 Tokenizers
| tokenizer | file:line | kind | callers |
|---|---|---|---|
| `HfTokenizer` | crates/modgrad-io/src/tokenizer.rs:11 | HF `tokenizers` wrapper (u32) | brain_qwen_nll, smollm3_parity, qwen_chat, mouth_smoke |
| `io::backend::Tokenizer` | io/src/backend.rs:12 | HF wrapper (i64), duplicate | **0 external** |
| gemma inline | crates/modgrad-gemma/src/serve_model.rs:13/34 | 3rd HF wrapper (`Tokenizer::from_file`) | gemma_serve |
| `LlamaBpeTokenizer::from_gguf` | device/src/kfd/tokenizer.rs:26/40 | hand-written Llama-3 BPE from GGUF | sonotxt |
| `Bpe` | crates/modgrad-persist/src/bpe.rs:22 | own byte-level + trained BPE | io/dataloader.rs |
| `Vocab` | persist/src/vocab.rs:15 | word-level | only isis/runtime/neuvola.rs, **which is uncompiled**, so 0 |
| `Tokenizer` trait + Bit/Byte/Image/Audio tokenizers | crates/modgrad-data/src/tokenize.rs:169 / :181 / :199 / :212 / :229 | typed `Code` | Bit/Byte: data stream.rs; Image/Audio: own file; `Code` used by training trainer.rs |
| `UnifiedTokenizer` | data/src/unified_tokenizer.rs:166 | codec IDs mapped onto Qwen vocab ranges | multimodal_smoke, cortex_cerebellum_reader |
| `NgramHashEmbeddings` | codec/src/ngram_hash.rs:47 | BLT hash n-gram byte embeddings | blt encoder, data tokenize |
| BLT raw bytes | blt/src/model.rs:261 (vocab 256) | byte-level | blt |
| `EntropyModel` / `EntropyPatcher` | blt/src/entropy.rs:133; patcher.rs:51 | BLT entropy patcher | **self-tests only; not wired into BltModel/trainer** |
| chess `encode_move`/`decode_move`; `encode`/`encode_fen`/`EncodedBoard::decode` | crates/modgrad-chess/src/vocab.rs:129/146; encode.rs:80/112/141 | move vocab (1858) / board tokens | chess, tasks (shared, not duplicated) |
| `VqVae::tokenize`, `AudioCodec::tokenize` | codec/src/vqvae.rs:361; audio_codec.rs:272 | VQ codes | isis main (6), isis nc_io, data |
| mouth_smoke `Encoder` | examples/mouth_smoke/src/main.rs:35 | learned chess embedding | local |

### 3.10 Maze generators, oracles and eval harnesses
**Generators:** about 9 copies of the DFS recursive-backtracker and 2 separate Wilson implementations.
| location | algorithm | seeding | callers |
|---|---|---|---|
| examples/mazes/src/maze_gen.rs:59 `generate_maze_legacy` | DFS backtracker, (1,1) to far corner | `MazeRng` | mazes main + ~12 bins via `#[path="../maze_gen.rs"]` (brain_train/flat/wide/real/spatial/export, export, vin_train/finetune/ripples, vin_vs_sheaf, brain_eval). Its doc says only ~322 distinct mazes exist at 9×9 |
| maze_gen.rs:166 `wilson_grid`, :219 `generate_maze_wilson`, :155 `Generator::WilsonCorners`, :151 `generate` | Wilson UST (random or corner endpoints) | `MazeRng` | main, hygiene.rs, maze_space.rs, tests/maze_hygiene.rs |
| maze_gen.rs:264 `load_maze_bank` | binary bank loader + BFS | — | main `--load-mazes`, hygiene |
| crates/modgrad-tasks/src/tasks/maze.rs:36 `MazeTask::generate` | Wilson (**2nd separate implementation**) | `dyn RngCore` | tasks |
| examples/maze_viz:64, filter_viz:48, dream_gallery:124 (byte-identical), retina_viz:47 | DFS copies | seed | local |
| ctm/tests/gpu_maze_train.rs:24, ctm/tests/maze_reach_eval.rs:34, codec/tests/retina_wall_eval.rs:36 | DFS copies | local Rng | tests |
| isis/runtime/src/training_data.rs:114 `gen_text_maze` / :99 `generate_maze_data` | DFS producing ASCII + route | **hard-coded rng=42 (:101)** | minictm:352, isis challenges.rs:218 |
| benchmarks/maze_vs_sakana_v1/export_*.py | exports Sakana's maze_std3_19px_10k splits (19², 37², 73²) to JSON | fixed | sheaf `MazeSplit::load` (train.rs:55) |
| crates/modgrad-sheaf/src/maze.rs | no generator: patchify :58, label_patches :91, reassemble_argmax :116, solved :161 | — | wasm, sheaf |

**BFS oracles:** about 15 copies. Canonical: `maze_gen.rs:303 bfs_path`. Others:
- `rl_dist` (mazes main.rs:1077)
- `dist_to_goal`+`optimal_move` copied into 7 bins (brain_train :94/:116, brain_flat :58/:80, brain_wide :59/:81, brain_real :87/:109, brain_spatial :62/:84, brain_export :43/:66, export :57/:80)
- `bfs_dist_to_goal`+`optimal_move` copied into 4 more (vin_train :34/:67, vin_finetune :39/:70, vin_ripples :22/:51, brain_eval :47/:66)
- `vin_vs_sheaf.rs:97 bfs_to`, `tasks/maze.rs:81 dist_to_goal`, `ctm tests gpu_maze_train.rs:48/:71`, `maze_reach_eval.rs:71`, `maze_viz:98 bfs_route`

**Eval harnesses:**
| location | metric | hygiene / seeding |
|---|---|---|
| examples/mazes/src/main.rs:939 `eval`, :925 `make_eval_set`, :730–751 OOD | first-step / per-step / prefix acc; ID vs OOD gap | 200-maze ID + OOD sets built before training, hash-disjoint from training; `eval_seed`; legacy `seed+999/+1999` only with `--allow-contaminated` |
| examples/mazes/src/hygiene.rs:174/210/227/238/255 | clean-eval build, bank eval, contamination `enforce`, Wilson CI | deterministic |
| `quick_eval` in brain_spatial.rs:192, brain_flat.rs:185, brain_export.rs:166, export.rs:177 | closed-loop solve rate | **legacy generator, no hash exclusion: can overlap training mazes** |
| mazes/bin/brain_eval.rs:127/100/167 | brain vs VIN closed loop | hygiene |
| vin_vs_sheaf.rs:286/316/476 | VIN vs Sheaf on eval10k test/ood_2x/ood_4x | fixed Sakana sets |
| vin_ripples.rs:178 | adaptive vs fixed sweeps | seeds `9_700_000+size*10_000+i` |
| crates/modgrad-sheaf/src/train.rs:531 `evaluate` | cell acc + exact-path solve | fixed JSON |
| sheaf tests native_solve.rs:82, contraction.rs:84, reach.rs:112/161/223, contractive_finetune.rs:112/247 | full-solve ID/OOD | fixed JSON (untracked; §7) |
| crates/modgrad-wasm/src/lib.rs:831 `sheaf_ood_sleep_improves` | OOD-2x split replay/eval | ignored |
| ctm/tests/maze_reach_eval.rs:211/258 | greedy solve from a field | seeded |
| tasks/src/model.rs:31 `eval_by_tick`, experiment.rs:40 | generic per-tick | `eval_set(..,seed)` lib.rs:117 |
| isis/runtime/src/challenges.rs:209 `challenge_maze_solving` | first route byte | **bug: the generator always seeds 42, so all 20 tests are the same maze; local rng (:212) unused** |
| examples/dream_bench | shells out to `./target/release/mazes` and parses its logs | — |

### 3.11 "Memory" stores
| type | file:line | mechanism | actual consumers (re-exports excluded) |
|---|---|---|---|
| `HippocampalCAM` | crates/modgrad-memory/src/hippocampus.rs:20 | ring buffer of normalized keys/values, cosine top-match above threshold, strength decay | **none** |
| `ReplayBuffer` / `ReplayEntry` | memory/src/replay.rs:17/25 | Vec of high-surprise observations, sorted, age-pruned | **none** |
| `SleepConsolidation` / `solve_least_squares` | memory/src/sleep.rs:12/102 | accumulates XᵀX/Xᵀy per layer, then normal-equation solve | **none** |
| `episodic::EpisodicMemory` + `store`/`store_with_valence`/`store_keyed`/`retrieve`/`consolidate`/`reappraise` | memory/src/episodic.rs:141 (fns :235–706) | fixed slots: key + tick trajectory + valence/strength; cosine retrieve and blend; evict weakest; merge similar | ctm organism.rs (:21,119,164,349,410), plural.rs (:24,36,131), bio/dream.rs (:14,43); mazes main.rs:1566 via Organism; isis/runtime/plural_nc.rs:32/494 (`OrganismNC`, itself unused). `ctm/forward.rs:327/348 store_episodic_from_output*`: **0 callers**. Facade prelude re-exports it |
| `gated_delta::GatedDeltaMemory` | memory/src/gated_delta.rs:42 | Gated DeltaNet fast weights S←αS+β(v−Sk)kᵀ on the autograd tape | only ctm latent.rs:329 (test) |
| `gated_delta_device::GatedDeltaMemory<D>` | memory/src/gated_delta_device.rs:61 | same on `Tensor<D>` with hand BPTT | plumbed through ctm forward.rs:672/865/1490 and `CtmLatent` (latent.rs:94/117), but attached via `with_memory` only in a test (latent.rs:351); the one non-test `CtmLatent` user (blt_cerebellum_smoke organism_proof) does not attach it |
| `kv_buffer::EpisodicMemory` (**same name, different type**) | crates/modgrad-compute/src/kv_buffer.rs:16 | 3-tier bounded buffer, Otsu dedup/merge, read as extra attention K/V | `CtmState.episodic` (ctm weights.rs:829/849, read forward.rs:86–181). Enabled only by `RegionalState::with_episodic_hippocampus` (graph.rs:2205), called only in graph.rs tests. `examples/brain_qwen_nll/src/main.rs:374` `.expect("hippocampus has episodic")` after `NeuralComputer::new`, which builds `RegionalState::new` without it, so the hippo-kv modes appear to panic |
| `MemoryBank` | crates/modgrad-io/src/memory.rs:88 | serializable alters/rules/avoidances per model | io (episode.rs, backend.rs). ctm consumers are in uncompiled filter.rs / autonomic.rs |
| `EpisodicFilter`, `WorkingMemoryFilter` | ctm/src/filter.rs:58/129 | filters over MemoryBank | **uncompiled** |
| `HippoGateHead` | ctm/src/planning.rs:42 | the VIN's sigmoid traversability linear layer | planning.rs, graph.rs, brain_eval |
| `training::replay` (`ReplayStep`, `mistake_states`, `prioritized_replay`) | crates/modgrad-training/src/replay.rs:25/57/78 | DAgger: states where policy ≠ expert, ordered backward from failure | mazes vin_finetune.rs:384 |
| `DreamHook` | training/src/dream.rs:22 | every-N-steps closure | isis main:1231, isis challenges:335, minictm:159 |
| `SyntheticReplay` | examples/penumbra_arena/src/replay.rs:109 | Brownian market-data generator (not a replay buffer) | penumbra |
| `EpisodicSpec` | codec/src/genome.rs:407 | config struct | none |

**modgrad-memory consumption:** ctm uses `episodic` and `gated_delta_device`. Nobody outside the crate uses `hippocampus`, `replay` or `sleep`, even though the crate description advertises "hippocampus, replay buffer, and sleep consolidation". isis-runtime uses it only through `plural_nc.rs` (`OrganismNC` is unused). The isis daemon (`isis/src`) uses nothing from it.

## 4. Trait surface

The table covers every `pub trait` in the workspace except vendored `isis/benchmarks/fusion-blossom`. Use sites are lines where the trait is a bound, a `dyn`, a supertrait or a UFCS call; re-exports are not counted. Counts are line-regex based, so a multi-line where-clause may be missed. "Uncompiled" marks hits that sit in files never declared as modules (see §3 preamble).

| trait | crate | def | #methods | implementors | #impl | use sites | flag |
|---|---|---|---|---|---|---|---|
| `Brain` | modgrad-traits | traits/src/lib.rs:162 | 6 + 5 assoc | `Ctm` ctm/train.rs:1763; `RegionalBrain` ctm/graph.rs:7798 | 2 | 6: training trainer.rs:154 (1 bound); ctm graph.rs UFCS ×5 (1 non-test :7624) | both impls are in ctm; trainer generic path barely used |
| `LatentThinker` | traits | traits/src/latent.rs:23 | 3 + Cache, Error | `LinearLatent<D>` ctm/latent.rs:42; `CtmLatent<D>` :128; `IdentityLatent` blt/model.rs:2063 (test) | 2 (+1 test) | 3: blt model.rs:293/687/738 | |
| `SurpriseModel` | traits | traits/src/surprise.rs:16 | 5 + Cache, Error | `LinearSurprise<D>` ctm/latent.rs:206 | 1 | 0 | **single-impl, no consumer** |
| `FrozenCerebellum` | traits | traits/src/cerebellum.rs:139 | 5 | BltCerebellum blt/cerebellum.rs:174; RandomExpansion ctm/cerebellum.rs:396; QwenCerebellum ctm/qwen_cerebellum.rs:125; FrozenTransformer ctm/frozen_transformer.rs:216; OnnxCerebellum isis/runtime/onnx_cerebellum.rs:68; StubCereb, PosStub (tests) | 5 (+2) | 12: ctm 8 (`dyn`), isis bin 4 | consumers import it via `modgrad_ctm::cerebellum::` |
| `Vjp` | traits | traits/src/vjp.rs:46 | 2 + 5 assoc | MlpVjp codec/mlp.rs:165; BoundaryVjp codec/boundary.rs:191; Square (test) | 2 (+1) | 0 generic/dyn uses | **no consumer** (in the facade prelude) |
| `ParamIter<T>` | traits | traits/src/param_iter.rs:37 | 4 | FfnWeights ffn/lib.rs:1388; FfnGradients :1423; Dummy (test) | 2 | 1: ffn lib.rs:180 | **only ffn implements or uses it** (facade prelude) |
| `Encoder` | traits | traits/src/lib.rs:101 | 4 + Raw | EmbeddingEncoder traits/lib.rs:132; VisualCortex codec/retina.rs:2524 | 2 | 0 bounds; method calls in examples mazes, babyai_probe | example-only consumers |
| `LossFn` | traits | traits/src/lib.rs:219 | 1 + Target | Imagination, DistributionLoss, ReconstructionLoss, RewardLoss, StepwiseCE (traits/lib.rs:253–455); CtmLoss, LastTickCE, ThinkingLoss, ImaginationLoss (ctm/loss.rs:12/52/84/160); ShimLoss (graph.rs:3975, fn-local); CtcLossFn (ocr_smoke/train.rs:54) | 11 | 10: ctm 5, training 1, mazes 4 | only one LossFn trait exists. `StepwiseCE` is a struct |
| `Flattenable` | traits | traits/src/lib.rs:29 | 3 | — | 0 | 0 | **no-impl, dead** |
| `Sampler` | traits | traits/src/lib.rs:559 | 1 | Greedy, TopK, TopP (:566/594/642) | 3 | 4: training inference.rs ×3, isis-runtime lib.rs:57 | name clash with struct `isis_runtime::sampler::Sampler` |
| `Device` (imported as `TensorDevice` in ctm) | modgrad-device | device/backend/tensor.rs:62 | 29 + Buffer | `Cpu` :422; `Rocm` :968 (feat rocm) | 2 | ~93: device ~54, ctm 23, penumbra 13, memory 2, compute 1 | the typed-tensor op API |
| `Backend` | device | device/backend/mod.rs:151 | 5 | Cpu cpu.rs:35, Cuda cuda_be.rs:60, Kfd kfd.rs:83, Rocm rocm.rs:1496, Vulkan vulkan.rs:45, Null (test) | 5 (+1) | 10, device only | crate-local. **Second op-dispatch abstraction** next to `Device`. Name clash with io `Backend` |
| `BufferBackend: Backend` | device | backend/mod.rs:194 | 1 + Buffer | Cpu, Kfd, Rocm ×2 (cfg variants), Cuda, Vulkan, Null | 6 (+1) | 2 | crate-local |
| `DeviceBuffer` | device | backend/buffer.rs:34 | 5 | HostBuffer, KfdBuffer, RocmBuffer, HipBuffer | 4 | 2 | crate-local |
| `BatchedOptimizer` | device | backend/optim.rs:46 | 2 | CpuBatchedOptimizer :76; KfdBatchedOptimizer :139 | 2 | 0 bounds (compute calls methods) | |
| `ComputeBackend` | modgrad-compute | compute/src/backend.rs:597 | 3 | CpuBackend :649; VramGpuBackend :1203; CudaBackend cuda_backend.rs:72 (feat) | 3 | 4 (compute `dyn`) | crate-local. **A fourth "backend" abstraction** |
| `OptimizerState` | compute | compute/src/optimizer_state.rs:25 | 12 | VramMirror :100 | 1 | 2: compute, ffn | **single-impl** (facade prelude) |
| `Matmul` | compute | compute/src/tensor_device.rs:226 | 1 | CpuTensor<f32>, VramTensor<f32> | 2 | 1 (`matmul_checked`) | crate-local (facade prelude) |
| `LayerNorm` | compute | tensor_device.rs:291 | 1 | CpuTensor, VramTensor | 2 | 0 | **no consumer** (facade prelude) |
| `AddInPlace` / `SwiGLU` | compute | tensor_device.rs:362 / :392 | 1 each | CpuTensor, VramTensor | 2 each | tests only | test-only use (facade prelude) |
| `Numeric` | compute | tensor_device.rs:444 | 1 | CpuTensor, VramTensor | 2 | 1 | crate-local |
| `DeviceElem` | compute | tensor_device.rs:72 | marker | f32 :78 | 1 | 7 (compute) | single-impl, crate-local |
| `ParIterShim` / `ParChunksShim<T>` / `IntoParIterShim` | compute, ctm, device, memory | `*/src/rayon_shim.rs` (compute :39/85/96; ctm :47/93/104; device and memory :25/71/82) | 1 each | `[T]`, `Vec<T>`, `Range` (wasm32 only) | — | crate-internal | **the same 3 traits copied into 4 crates** |
| `Task` | modgrad-tasks | tasks/src/lib.rs:55 | 6 + Problem | MazeTask, SudokuTask, ChessTask, AdditionTask | 4 | 1 (supertrait) | crate-local |
| `AnyTask` / `Tagged: Task` | tasks | lib.rs:90 / :96 | 2 / 1 | blanket / 4 tasks | — | 6 / 1 | crate-local |
| `Model` | tasks | tasks/src/model.rs:9 | 8 | CtmModel ctm_core.rs:200; TransformerModel transformer.rs:244 | 2 | 4 (`dyn Model`) | crate-local. **CtmModel is tasks' own CTM core, not modgrad-ctm's `Ctm`** |
| `Policy` | modgrad-chess | chess/src/policy.rs:25 | 8 | RandomPolicy, GreedyMaterial, EnginePolicy, TracedGreedy | 4 | 20, chess only | crate-local |
| `Evaluator` | chess | chess/src/eval.rs:154 | 3 | UciEngine engine.rs:339; MaterialSearch eval.rs:275 | 2 | 16, chess only | crate-local; `analyse` overlaps `Policy::analyse` |
| `ExpertMemory` | modgrad-mouth | mouth/src/lib.rs:283 | 1 | BoardView examples/mouth_smoke/src/main.rs:65 | 1 | 0 (mouth never takes it) | **single-impl, example-only, no consumer** |
| `LanguageModel` (serve) | modgrad-serve | serve/src/lib.rs:39 | 6 | GemmaLm gemma/serve_model.rs:47 | 1 | 5 (serve) | **single-impl**; name clash with the isis-runtime trait |
| `LanguageModel: Send` (runtime) | isis-runtime | isis/runtime/src/language_model.rs:70 | 8 + BackwardState | GptModelResident language_model.rs:179; **BltModel blt/model.rs:1903** | 2 | 3 (lm_trainer :246/281, sampler :67) | the SDK crate blt implements a runtime trait, which creates the upward edge (§2) |
| `Layer: Send` | isis-runtime | isis/runtime/src/layer.rs:97 | 8 | LinearLayer :211; LayerSequence :340 | 2 | 9 | crate-local |
| `LevelOps` | modgrad-sheaf | sheaf/src/multigrid.rs:19 | 6 | Poisson1D sheaf/tests/multigrid.rs:18 | 1 (test) | 4 | **single-impl, test-only impl** |
| `AdmmCore` | sheaf | sheaf/src/traced.rs:1181 | 2 + Saved | GpuCore gpu.rs:316; CpuCore traced.rs:1211 | 2 | 2 | crate-local |
| `Ops` | modgrad-autograd | autograd/src/numeric.rs:19 | 10 + Val | Eager :38; Tape :84 | 2 | 1 (tests) | test-only use |
| `Optimizer` | modgrad-training | training/src/optim.rs:20 | 2 + State | Sgd, Adam, AdamW | 3 | 0 bounds; method calls in wasm, sheaf, autograd tests, bezier_fit | |
| `Scheduler` | training | optim.rs:208 | 1 | ConstantLR, LinearWarmup, WarmupCosine | 3 | 1 | crate-local |
| `Metric` | training | training/src/metrics.rs:8 | 4 | Accuracy, TopKAccuracy, MeanLoss, BitsPerByte, Perplexity | 5 | 2 | crate-local |
| `OuterOptimizer<P>` | training | training/src/outer_optimizer.rs:41 | 2 | NoOpOuter :82; ScaledDelta (test) | 1 (+1) | 1 (test) | consumer only in tests |
| `SampleProvider<I,T>` | training | training/src/trainer.rs:102 | 2 | ClassificationAdapter<D> :115; Dummy (test) | 1 (+1) | 2 | single non-test impl, crate-local |
| `StepHook<W>` | training | trainer.rs:62 | 1 | `()`; DreamHook dream.rs:43 | 2 | 1 (+ isis, minictm through DreamHook) | |
| `Logger` | training | trainer.rs:72 | 2 | StderrLogger :80 | 1 | 1 | single-impl, crate-local |
| `DataStream` | modgrad-data | data/src/data_stream.rs:22 | 3 | ByteFileStream, InterleavedStream, WeightedStream | 3 | 7 (data 6, training 1) | |
| `DataSource` | data | data/src/stream.rs:22 | 2 | FileSource :46 | 1 | 0 | **single-impl, no consumer** |
| `Tokenizer` | data | data/src/tokenize.rs:169 | 1 + Input | Bit/Byte/Image/Audio tokenizers | 4 | 0 bounds | crate-local. A comment at codec audio_codec.rs:308 says an impl "lives in main crate"; it does not exist. Name clash with io/HF `Tokenizer` |
| `Retina` | modgrad-codec | codec/src/retina.rs:27 | 3 | VisualCortex :2559; AuditoryRetina :2630; TextRetina :2686; ProprioceptiveRetina :3010 | 4 | 0 | **no consumer** |
| `Modulator: Send` | modgrad-ctm | ctm/src/modulator.rs:87 | 5 | Chain, Identity (modulator.rs); TopdownMod codec/topdown.rs:62; Recorder, Counter (tests) | 3 (+2) | 4, all inside modulator.rs | **no consumer outside its own file**. One of three reasons for the codec→ctm edge; the structural one is `V4Ctm` holding `CtmWeights` (retina.rs:1315) |
| `ModulatorExt` | ctm | modulator.rs:141 | 1 | blanket | 1 | 0 | **no consumer** |
| `LogitModulator` | ctm | ctm/src/logit_modulator.rs:59 | 3 | BrainLogitModulator :593; LowRank… :601 | 2 | 2 (ctm, brain_qwen_nll) | |
| `Backend` (io) | modgrad-io | io/src/backend.rs:39 | 6 | OnnxBackend io/inference.rs:54 (feat onnx; its `load` has 0 callers) | 1 | 1 | **single-impl**, crate-local; name clash |
| `Service` | io | io/src/service.rs:71 | 1 | Filtered<F,S> :89; InferenceService :126 | 2 | io 3 (the 4 ctm hits are in uncompiled filter.rs) | the `__service_integration` cfg import in transformer/model.rs:12-13 is dead |
| `Filter` | io | service.rs:77 | 1 | AvoidanceFilter, EpisodicFilter, RulesFilter, WorkingMemoryFilter, **all in uncompiled ctm/src/filter.rs** | **0 compiled** | 2 (io) | effectively no-impl |
| `ServiceExt` | io | service.rs:96 | 1 | blanket | 1 | 0 | **no consumer** |
| `TransformerOps` | modgrad-transformer | transformer/src/ops.rs:11 | 8 | CpuBackend ops.rs:175 | 1 | 17 in transformer (the 3 ctm hits are in uncompiled bridge.rs) | **single-impl**, heavily used as `&dyn` |
| `HaltPolicy` | transformer | transformer/src/loop_lm.rs:55 | 2 | FixedDepth, CdfThreshold, ConvergenceThreshold, BudgetCap | 4 | 1 | crate-local |
| `PositionEncoding` | transformer | transformer/src/position/mod.rs:14 | 2 | DynamicPositioning, FixedPositioning | 2 | 4 | crate-local |
| `Attributable` | modgrad-attribution | attribution/src/lib.rs:61 | 2 | — | 0 | 0 | **no-impl, dead** (verified) |
| `PenumbraChain` | examples/penumbra_arena | chain.rs:182 | 13 | PcliChain, EmbeddedChain, HybridChain, MockChain | 4 | 7 | example-local |
| remu `IEEEClass`, `VOPModifier`, `Register`, `Value`, `ALUSrc` | extra/remu | helpers.rs:29/48; state.rs:3/51; thread.rs:1806 | — | in-file | — | crate-local | vendored |

**Summary flags:**
- **No impl:** `Flattenable`, `Attributable`, and `Filter` (all of its impls are uncompiled).
- **No consumer:** `SurpriseModel`, `Vjp`, `Retina`, `Modulator` (outside its own file), `ModulatorExt`, `ServiceExt`, `DataSource`, `ExpertMemory`, compute `LayerNorm`. `AddInPlace` and `SwiGLU` are used only by tests. Four of these are in the facade prelude: `Vjp`, `LayerNorm`, `AddInPlace`, `SwiGLU`.
- **Single impl:** `SurpriseModel`, `OptimizerState`, `DeviceElem`, `ExpertMemory`, serve `LanguageModel`, io `Backend`, `TransformerOps`, `Logger`, `DataSource`, `LevelOps` (test impl).
- **The Brain/LatentThinker/SurpriseModel/FrozenCerebellum family has implementors only in modgrad-ctm**, plus blt for FrozenCerebellum and the BLT test.

**Near-duplicate or overlapping traits:**
1. **"Backend": 4 abstractions plus a fifth op API.** `modgrad_device::backend::Backend` (op registry), `modgrad_device::backend::tensor::Device` (typed op trait), `modgrad_compute::backend::ComputeBackend` (alloc/arena), `modgrad_io::backend::Backend` (ONNX LM), `modgrad_transformer::ops::TransformerOps` (CPU op trait).
2. **`LanguageModel` ×2** with unrelated method sets: serve (inference serving) and isis-runtime (training forward/backward).
3. **Optimizer-ish ×4:** training `Optimizer`, `OuterOptimizer`, compute `OptimizerState`, device `BatchedOptimizer`.
4. **`Sampler`:** trait (traits) vs struct (isis-runtime). **`Tokenizer`:** trait (data) vs struct (io) vs HF `tokenizers::Tokenizer`.
5. **Perception encoders:** `Encoder` (traits) and `Retina` (codec). VisualCortex implements both, and neither has a non-example consumer.
6. **`and_then` combinators:** `ModulatorExt` (ctm) and `ServiceExt` (io) are identical, and neither is used.
7. **Brain/LM output modulation:** ctm `Modulator`, ctm `LogitModulator`, io `Filter`.
8. **Flat-parameter views:** `Flattenable` (0 impls), `ParamIter` (ffn only), `Attributable` (0 impls).
9. **Data sources:** `DataStream`, `DataSource` (unused), training `SampleProvider`.
10. **forward/backward contracts:** `Vjp`, `Brain`, `LatentThinker`/`SurpriseModel`, autograd `Ops`, sheaf `AdmmCore`, isis `Layer`, plus untyped `backward` methods on about 30 structs (§3.2).
11. **Rayon shim traits** copied into 4 crates.

## 5. Facade crate `modgrad` (`src/lib.rs`, 161 LOC, the only file)

**Re-exports (module aliases):** `traits` (modgrad-traits), `compute`, `compute::neuron`, `ctm`, `ctm::graph`, `training::{optim, inference, dream, trainer}` (the last three exist only under training's `full` feature, which the facade gets through defaults), `data::{tokenize, tokens, stream}`, `codec::{vqvae, audio_codec, retina, cifar}`, `device::device`, `persist::persist`, `io::{backend, telemetry}`.

**Prelude** (`src/lib.rs` `pub mod prelude`): `init, init_with, Platform, RuntimeConfig`; ffn `{FfnConfig, FfnWeights, FfnBlock, FfnAdamW, FfnGradients, FfnCache, ffn_train_step, ffn_forward, ffn_backward, ffn_loss, GateAct, FfnTrainOpts, DeadReinit, ActStats, SparsityWindow, ffn_train_step_with}`; ctm `{CtmConfig, CtmWeights, Ctm, CtmCache, CtmGradients, train_step, ctm_forward, RegionalBrain, RegionalCache}`; compute::tensor_device `{CpuTensor, VramTensor, DeviceElem, Matmul, LayerNorm, SwiGLU, AddInPlace, Numeric, matmul_checked}`; traits `{ParamIter, Vjp}`; `OptimizerState, make_optimizer_state`; memory `{EpisodicMemory, EpisodicConfig}`.

**Not reachable through the facade:**
- Declared but never re-exported: `modgrad-transformer` (a declared dep that is never referenced), the `modgrad-ffn` crate root (prelude items only), and the `modgrad-memory` crate root (prelude items only; no `hippocampus`, `replay`, `sleep` or `gated_delta`).
- Not depended on at all: `modgrad-autograd`, `modgrad-sheaf`, `modgrad-blt`, `modgrad-mouth`, `modgrad-substrate`, `modgrad-attribution`, `modgrad-pc`, `modgrad-chess`, `modgrad-tasks`, `modgrad-serve`, `modgrad-gemma`, `modgrad-prompts`.
- Within re-exported crates: `modgrad_device::backend` (the Op/registry/typed `Tensor<D>` layer that the comment says `init_with` relies on), `modgrad_training::trainer_loop`, `modgrad_ctm::{train, forward, loss, vin, planning, …}` beyond the prelude names, and the RegionalBrain training API from the README (`RegionalConfig`, `RegionalWeights`, `RegionalAdamW`, `RegionalGradients`, `regional_train_token`, `NeuralComputer`). These are reachable only by path as `modgrad::graph::*`, not through the prelude.
- `modgrad_io::inference` (ONNX) is not exported. The facade's `inference` is `modgrad_training::inference`, a different module with the same name.

**Runtime init:** `init_with` (`src/lib.rs`) checks for `/dev/kfd` and calls `modgrad_device::kfd::accel::init_arena` (`crates/modgrad-device/src/kfd/accel.rs:107`). The `kfd` module is **not** feature-gated (`crates/modgrad-device/src/lib.rs:21` `pub mod kfd;`), so this compiles under default features. The doc comment says backend selection is done by modgrad-device's registry plus the `MODGRAD_BACKEND` env var, and `init()` does not touch that registry. `Platform::NvidiaCuda` is never returned.

**Doc snippet in `src/lib.rs`** (`no_run`, compiled by `cargo test --doc -p modgrad`). Signatures matched by grep, not executed:
| call | definition | match |
|---|---|---|
| `FfnConfig::large(256)` | `crates/modgrad-ffn/src/lib.rs:81` `pub fn large(vocab: usize)` | ok |
| `FfnWeights::new(cfg)` | `:153` `pub fn new(config: FfnConfig)` | ok |
| `FfnAdamW::new(&model).with_lr(1e-4)` | `:785`, `:800` | ok |
| `FfnGradients::zeros(&model)` | `:462` | ok |
| `ffn_train_step(&mut model,&mut opt,&mut grads, chunk)` | `:1292` `(w,&mut FfnAdamW,&mut FfnGradients,&[usize]) -> (f32,f32)` | ok (return value discarded) |
| `model.save("cerebellum.bin")?` | `:195` `save(&self,&str) -> Result<(),Box<dyn Error>>` | ok |

**README.md snippet** (README.md:17-44). It is **not** compile-checked: there is no `#![doc = include_str!("../README.md")]` and no `rust`-tagged doctest harness. It is also a fragment with no `fn main`, and `your_data` is undefined.
| call | definition | match |
|---|---|---|
| `use modgrad_ctm::graph::{RegionalConfig, RegionalWeights, RegionalAdamW, RegionalGradients, regional_train_token, NeuralComputer}` | graph.rs: `RegionalAdamW` :4384, `regional_train_token` :5019, `NeuralComputer` :8168 | exist |
| `RegionalConfig::eight_region_small(128, 256, 16)` | `graph.rs:683 (obs_dim, out_dims, ticks)` | ok |
| `RegionalAdamW::new(&w).with_lr(3e-4)` | `:4473`, `:4506` | ok |
| `regional_train_token(&w, &mut grads, token, target)` | `:5019 (&RegionalWeights, &mut RegionalGradients, usize, usize) -> (f32, usize)` | ok |
| **`opt.step(&mut w, &grads)`** | **`:4515 step(&mut self, w: &mut RegionalWeights, grads: &mut RegionalGradients) -> bool`** | **MISMATCH: README passes `&grads` and the method takes `&mut`. Would not compile.** |
| `grads.zero()` | `:3344` | ok |
| `NeuralComputer::new(w)` / `nc.chat("hello", 100, 0.8)` | `:8199 new(RegionalWeights)`, `:8366 chat(&mut self,&str,usize,f32) -> String` | ok |
The README's dependency block points at `git = "https://github.com/rotkonetworks/modgrad"` for modgrad-ctm/compute/training. Pulling modgrad-training with defaults brings in data → codec → ctm (§2).

## 6. Biological names: what the code actually computes

"Consumers" means users outside the item's own module. The summary of findings is at the end of the section.

### modgrad-ctm
| item | actually computes | consumers |
|---|---|---|
| Region names (cortex, cerebellum, hippocampus, basal ganglia, insula, motor, …) in `graph.rs:605+` presets and the `config.rs:236–264` constructors | Each "region" is the same CTM block: synapse U-Net, neuron-level MLPs, sync readout. Only width, memory length and exit β differ. Wiring is a fixed `Connection` list (graph.rs:642–659) | names are matched by `contains("cerebellum")` etc.: graph.rs (17 sites), mazes main.rs:1631/1646/1673, isis/src/main.rs:661, brain_qwen_nll:366 |
| "cerebellar prediction" aux loss, graph.rs:3715 | linear head on the cerebellum-region output, MSE vs. the observation | config flag |
| "hippocampal contrastive" aux loss, graph.rs:3733 | `max(0, 1 − variance)` of the hippocampus output (anti-collapse); **not contrastive** | config flag |
| "BG temporal difference" aux loss, graph.rs:3760 | linear head on the BG output, `(v + prev_loss)²` | config flag |
| `bio/cerebellar.rs:9/25/52` | L2 error / n; outer-product delta rule; piecewise "dopamine" scalar update | **none** |
| `bio/salience.rs:23` | `|dopamine − baseline| ×` gap between the top-2 |motor| values | three_factor, plural |
| `bio/neuromod.rs:14 Neuromodulators` | 5 scalar EMAs ("dopamine", "serotonin", …) driven by prediction error / learning progress | organism, plural, monarch; mazes via Organism |
| `bio/three_factor.rs:13 EligibilityState` | outer-product trace with decay × (reward − EMA baseline), a REINFORCE-like ΔW | mazes main.rs:1133 (`--three-factor`) |
| `bio/homeostasis.rs:67 Homeostasis` | weighted sum of scalar EMAs giving "pressure", banded into `SleepZone` | organism, plural; io telemetry.rs (1). **Bug (verified):** `tick_from_ctm` :139 increments `steps_since_sleep`, then calls `tick_from_ctm_with`, which increments it again |
| `bio/pain.rs:153–302` | scalar rules that nudge the neuromod scalars on wrong/right outcomes; `lr_scale(neuromod)` | organism; mazes main.rs:1569. In mazes the only effect on training is `opt.lr = lr * batch.lr_scale` (:2097) |
| `bio/dream.rs:43 dream_replay` | re-evaluates the most-negative-valence episodes and rewrites valence metadata (`reappraise`). **No weight update** | organism.rs:414. `prime_state` (:126), a linear blend of a retrieved state into a region output, is used by isis plural_nc.rs:287 |
| `bio/consolidation.rs:54/91/167` "spindle/ripple" | SPSA: Rademacher ± perturbation, FD gradient step with momentum, norm clamp | **none** |
| `bio/autonomic.rs` | "emotional health" diagnostics over MemoryBank | **uncompiled** (`bio/mod.rs:19` commented out) |
| `organism.rs Organism` (`new` :151, `after_batch` :374) | glue: Homeostasis + Neuromod + EpisodicMemory. Returns an lr scale per batch; on "sleep" calls `consolidate` (merge similar episodes) and `dream_replay` (metadata only) | mazes main.rs:1768; isis plural_nc.rs (`OrganismNC`, which has no users) |
| `plural.rs:100 PluralSystem` | Vec of "personalities", each with its own EpisodicMemory/neuromod/homeostasis, plus a switch policy | organism, monarch, plural_nc |
| `monarch.rs` | logit suppression / "reflex" injection over PluralSystem (red-team scaffold) | plural_nc only |
| `planning.rs:31/42/53 BgValueHead, HippoGateHead, MotorHead` | the VIN readout's three linear heads, split per "region" and reassembled (:97/:119). Bit-exact with the monolithic VIN | graph.rs, brain_eval |
| `vin.rs:375 hippo_gate`, `:386 motor_agentness` | per-cell sigmoid(linear), linear score | **none** outside vin.rs |
| `synapse.rs:110 SynapseUNet` | MLP U-Net (down/up linears with skips), as in the CTM paper | ctm-internal |
| `cortex.rs Column/Cortex` | Linear → GLU → NLM pipeline | **uncompiled** |
| `cerebellum.rs:34 CerebProjection`, `:369 RandomExpansion` | learned softmax blend over a frozen LM's layer hiddens + linear projection; fixed random projection | graph.rs; examples blt_cerebellum_smoke, cortex_cerebellum_reader, eight_region_v2_brain_smoke, multimodal_smoke, qwen_cerebellum_smoke, mazes |
| `qwen_cerebellum.rs:70`, `cerebellum_service.rs:56` | frozen Qwen as a hidden-state-cache provider | same examples |
| `graph.rs:2101 with_frozen_cerebellum`, `:2803 frozen_cerebellum_forward` | projection setup; `frozen_cerebellum_forward` has **no callers** | — |
| `graph.rs:5122 dream_step` | teacher-forced training steps on a data slice with a scaled gradient (ordinary supervised replay) | isis main (2), isis challenges, minictm |
| `logit_modulator.rs:73/330` | linear / low-rank additive bias on LLM logits from brain state | graph.rs, brain_qwen_nll |

### modgrad-memory
See §3.11. In brief: "hippocampus" is a cosine ring buffer, "replay" a sorted Vec, "sleep" a least-squares solve. **None of the three has a consumer.** "episodic" is a slot store with valence. It is used by ctm Organism/Plural/dream.

### modgrad-codec
| item | actually computes | consumers |
|---|---|---|
| `retina.rs:1412 VisualCortex` (fields retina/v1/v2/v4) | 4 stacked `Conv2d`. "Retina" is a fixed 3×3 DoG init (:681), "V1" a Gabor init (:772), "V2" a contour init (:884). Then `V4Ctm` (:1313), a small CTM pooling spatial tokens. **No LGN anywhere** | widely used: mazes (main, brain_eval, brain_train, fold_vin, wall_probe), modgrad-wasm, bezier_fit, babyai_probe, cifar10_probe, attention_viz, dream_gallery, filter_viz, retina_viz, pretrain_retina, v4ctm_classifier |
| `hebbian_step` :1556, `ghl_step` :1608, `Conv2d::hebbian_update` :489 / `ghl_update` :342 | local Oja/Hebbian conv-filter updates | mazes main, hebbian_sanity, pretrain_retina, retina_wall_eval test |
| `ReceptorState` :1482 ("5-HT2A"), `lsd()` :2033, `LsdConfig` :2128 | a scalar that decays per dose and scales the lr. `lsd` = Hebbian training of V2/V4 on synthetic patterns from `dream_pixel` (:2360: random sparse V4 activations decoded back) | lsd: mazes, dream_gallery, filter_viz, retina_viz |
| `AuditoryRetina` :2609 ("cochlea/A1/A2") | 3 Conv1d | **none** |
| `TextRetina` :2669 | random embedding table | **none** |
| `ProprioceptiveRetina` :2820, `ComputeInteroception` :2784 | reads `/proc`/hwmon through a fixed random projection; metrics struct flattened to f32 | **none** |
| `genome.rs:38 Genome` (`express`) | serializable config bundle that builds VisualCortex + RegionalConfig (init-filter choices, topology, gates) | mazes main + 6 bins, wall_probe. `ByteCortexGenome`, `EpisodicSpec`, `SurpriseSpec`: **none** |
| `topdown.rs:40 TopdownMod` | a Modulator applying a V4→V2/V1 gain | **none** outside the file |

### modgrad-compute / device / training / traits / io
| item | actually computes | consumers |
|---|---|---|
| `compute/src/neuron.rs` (module name) | Linear, GLU, layernorm, GPU-resident Linear variants. A basic layer library, not neurons | everywhere |
| `compute/src/kv_buffer.rs:16 EpisodicMemory` | tiered vector buffer used as extra attention K/V | §3.11 (test-only activation) |
| `device ops per_neuron_glu_bwd` :982, `synapse_forward` :1145 | GLU backward; matmul+bias | ctm |
| `training/src/dream.rs:22 DreamHook` | every-N-steps closure callback | isis main, isis challenges, minictm |
| `training/src/replay.rs` | DAgger mistake collection | vin_finetune |
| `traits/src/cerebellum.rs:45/139 CerebellumCache, FrozenCerebellum` | per-layer hidden-state cache + trait for frozen LMs | blt, ctm, isis onnx_cerebellum |
| `io/src/telemetry.rs:92/109 pain_signals, PainTelemetry` | schema structs | **none** |

### modgrad-blt / isis-runtime / mouth / wasm / examples
| item | actually computes | consumers |
|---|---|---|
| `blt/src/cerebellum.rs:95 BltCerebellum` | BLT latent hiddens as a cache | blt_cerebellum_smoke |
| `blt` "organism" test | one SGD step on byte-CE | test |
| `isis/runtime/src/onnx_cerebellum.rs:14` | ONNX LM as a hidden-state cache | isis main |
| `isis/runtime/src/actors.rs:64 ActorBrain` | one thread per region exchanging vectors | isis/runtime tests/actor_brain.rs only |
| `isis/runtime/src/plural_nc.rs:53 OrganismNC` | NeuralComputer + Organism wrapper | **none** |
| `isis/runtime/src/{neuvola.rs, pedagogy.rs}` | — | **uncompiled, broken imports** |
| `modgrad-mouth GatedXAttn` :77 / `Bridge` :361 | Flamingo tanh(α)-gated cross-attention into frozen SmolLM3 | mouth_smoke, tests |
| `modgrad-wasm sheaf_sleep_step` :750 | one supervised gradient step on given mazes (fine-tune) | JS (/play); ignored test :831 |
| `examples/mazes/src/bin/vin_ripples.rs` "ripples" | value-iteration Bellman sweeps until move entropy < floor | standalone bin |
| `penumbra_arena/src/motor.rs` | decoder from a 12-dim output to market-making orders | penumbra bins |
| `examples/zec_mm_homeostatic` | REINFORCE-trained market-making brain with "homeostatic" naming | standalone |
| `modgrad-pc` | genuine predictive coding / PC-ALM (Seely & Gould), lib.rs:456 `primal_step`; standalone, not connected to the brain stack | own examples |

### Biological terms with no code
LGN, thalamus, amygdala, circadian: no type, module or function exists. These words appear only in comments (retina.rs, genome.rs, graph.rs, organism.rs, modulator.rs, io/service.rs, io/types.rs, mazes main.rs). The memory notes' "circadian DREAM_EVERY" refers to mazes CLI flags, not a type.

### Findings
- **Names that describe architecture:** region names, `VisualCortex` (conv stack with biologically motivated init), `SynapseUNet`, `planning.rs` heads.
- **Names that describe scalar bookkeeping:** neuromod, homeostasis, pain, salience. In the training path they only produce an lr multiplier.
- **Names promising a mechanism the code does not implement:**
  - `dream_replay` does no learning.
  - "hippocampal contrastive" is a variance floor.
  - modgrad-memory's `hippocampus`/`replay`/`sleep` are unconsumed.
  - `consolidation.rs` spindle/ripple is unconsumed.
  - `ProprioceptiveRetina`, `AuditoryRetina` and `TextRetina` are unconsumed.

## 7. Test health

**Compile status (run for this report):** `CARGO_TARGET_DIR=target/wt-inventory nice -n19 cargo check --workspace --tests --examples -j2` finished with **exit 0** in 1m27s (fresh target dir, 287 crates checked). That covers every test, example and bin target type-checking under workspace feature unification, which means `rocm` is on and the rocm-gated tests are included. 34 warning groups; the largest are `modgrad-device` lib with 59, `mazes` vin_* bins with 25 each, and `bezier_fit` bins with 5 to 23. `cargo test --workspace --no-run` (codegen plus link) was **not** run, to keep compute light. Linking needs `libamdhip64`/`libhipblas`, which this host has under `/opt/rocm/lib`. The repo has no CI config (`ls -a` shows no .github, gitlab-ci, woodpecker, drone or forgejo files). The last documented status is `docs/BUILDING.md:79`: "`cargo test --workspace` fails on boxes without ROCm."

**Counts** (heuristic scan of `#[test]` fns, vendored `isis/benchmarks/fusion-blossom` excluded): 1230 tests. Per member: ctm 298, device 172, isis+runtime ~110, codec 66, compute 60, training 59, blt 57, transformer 44, penumbra_arena 36, data 33, chess 33, sheaf 32, autograd 23, memory 20, ffn 18, substrate 15, io 15, persist 13, ocr_smoke 9, traits 8, mazes 7, wasm 6, tasks 6, pc 6, prompts 5, attribution 5, mouth 4, brain_nas_correlation 4, and 1 each in lm_validate, blt_cerebellum_smoke and anneal. `remu` has 155 `#[test]` attrs. The root facade has 0 tests besides its doctest.

**`#[ignore]` (28 attrs; reasons quoted from the source):**
| file:line | test | reason |
|---|---|---|
| crates/modgrad-blt/tests/gradcheck.rs:680 | full BLT gradcheck | "bug-A (cross-step KV gradient in AttentionResident::backward) remains the cap". **Known failing**: 8 gradcheck rows, per docs/BLT_BACKWARD.md:357 |
| crates/modgrad-blt/tests/gradcheck.rs:891 | encoder 2-layer carry | "bug-4 regression … HIP-gated" |
| crates/modgrad-blt/tests/gradcheck.rs:1018, :1128, :1344, :1829 | investigation variants | characterizations of bug-A residual / 21% rel_err on decoder.block.0.wv |
| crates/modgrad-blt/tests/byteify.rs:315 (+2 more attrs in file) | real Qwen2.5-0.5B Path B | needs ~3 GiB VRAM |
| crates/modgrad-sheaf/tests/traced_grad.rs:52 | traced BPTT vs finite-diff | "finite-diff invalid through L1-prox/clamp kinks" |
| crates/modgrad-sheaf/tests/traced_grad_vs_jax.rs:35 | grad vs JAX | "K=8 f32 unrolled-CG BPTT is ill-conditioned" |
| crates/modgrad-sheaf/tests/traced_grad_diag.rs:37, timing.rs:32, contractive_finetune.rs:171 (2 attrs) | diag/bench/probe | — |
| crates/modgrad-wasm/src/lib.rs:830 | `sheaf_ood_sleep_improves` | bare `#[ignore]` (matches memory note: OOD sleep does not improve) |
| crates/modgrad-mouth/tests/bridge_smollm3.rs:10, bridge_tiny.rs:60 | real SmolLM3 gradcheck / bench | bare |
| crates/modgrad-io/tests/smollm3_scale_regression.rs:19 | `query_scale_is_load_bearing_for_hf_parity` | bare (needs weights) |
| crates/modgrad-ctm/tests/{gpu_ctm_region_bench:11, gpu_train_step_bench:13, cpu_train_step_profile:9, gpu_maze_train:96}, crates/modgrad-device/tests/gpu_matmul_bench.rs:10 | benches/profiles | "benchmark; run explicitly" |
| examples/lm_validate/src/main.rs:596 (2 attrs) | LmTrainer validation | HIP + climbmix_*.txt |

**Feature-gated tests not run by `cargo test -p <crate>` defaults (163 tests):** 153 are behind `rocm`, the largest groups being `modgrad-device/src/backend/tensor.rs` (22), `modgrad-compute/src/neuron.rs` (16, mod-gated), `modgrad-transformer/src/resident.rs` (12, file-gated), `modgrad-device/tests/miopen_ops.rs` (11), `modgrad-blt/src/trainer.rs` (11), `modgrad-blt/src/model.rs` (8), `modgrad-blt/tests/gradcheck.rs` (6), `isis/runtime/src/layer.rs` (5), `isis/runtime/src/lm_trainer.rs` (4), `modgrad-device/tests/resident_matmul_{rms,bf16}.rs` (5+5) and `modgrad-transformer/src/kv_cache_resident.rs` (4). Most of `modgrad-blt` is `#![cfg(feature="rocm")]` (model.rs:27, encoder.rs:18, cerebellum.rs:70, checkpoint.rs:44), so `cargo test -p modgrad-blt` compiles almost nothing. Also `kfd`: 6 tests (`modgrad-device/tests/backend_buffer.rs`, `device_buffer_affinity.rs`), and `embedded`: 4 tests (`examples/penumbra_arena/src/embedded.rs`; that feature pulls in the penumbra SDK). Under `--workspace` the rocm-gated tests **are** compiled (unification, §2), but most then skip at runtime when no HIP device is present (below).

**Runtime skips (the test returns early and reports PASS): 126 tests use this pattern.**
- **No GPU, ~100 tests:** `if !runtime_available() { eprintln!("hip runtime unavailable, skipping"); return }` or `let Some(be) = RocmBackend::try_new() else { return }` or `move_to_vram() … None => return`. Found in compute/neuron.rs (15), transformer/resident.rs (12), device/tests/miopen_ops.rs (11), blt/model.rs (7), blt/tests/gradcheck.rs (6), device/tests/backend_buffer.rs (6), resident_matmul_rms (5), resident_matmul_bf16 (4), kv_cache_resident (4), blt/trainer.rs (4), blt/entropy.rs (3), mouth/tests/bridge_tiny.rs (2, `have_gpu()`), ctm/src/synapse.rs (2), examples/blt_cerebellum_smoke/tests/organism_proof.rs, and others. `docs/BUILDING.md` says hardware-gated tests "emit `[test] SKIP` … so CI without hardware does not produce silent greens". In practice they return `Ok` and cargo counts them as passed.
- **Missing data fixtures:** `crates/modgrad-sheaf/tests/contraction.rs:64` (`measure_admm_contraction_factor`), `native_solve.rs:82` (`native_maze_solve_rate`), `contractive_finetune.rs`, `traced_grad_vs_jax.rs`, and `traced_grad_kladder.rs:95`, which prints "NOTHING CHECKED (all fixtures missing, explicitly allowed)" and returns. Also `crates/modgrad-wasm/src/lib.rs:781/834` (`sheaf_wasm_surface_end_to_end`, "SKIP: fixtures absent"). These all read `benchmarks/maze_vs_sakana_v1/{sheaf_weights.json, mazes_test.json, jax_grads*.json}`, which are **untracked** in git (`git status` shows `??`), so the tests pass vacuously on a clean checkout. `crates/modgrad-wasm/src/lib.rs:345` reads `../../../modgrad.com/public/models/brain_solver_weights.json`, a file in a **sibling repository**. Also `modgrad-chess/tests/engine.rs:81,105` (no stockfish binary means return), `modgrad-transformer/src/arch.rs:123` (file open), `modgrad-io/tests/smollm3_scale_regression.rs` (weights), and `examples/ocr_smoke/src/render.rs`.
- **Env-var driven:** sheaf tests read `MG_WEIGHTS`, `MG_SPLITS`, `MG_NBATCH`, `MG_KWARM` (`contraction.rs:66,138`).

**Tests with no assertion (report-only or compile-only):** `isis/runtime/tests/regional_train_diag.rs:11,61` (`four_/eight_region_bptt_diagnostic`, prints only, file has 0 asserts); `crates/modgrad-ctm/tests/maze_reach_eval.rs:226` (`reach_scaling_across_sizes`, println table); `crates/modgrad-sheaf/tests/contraction.rs:135` (`sweep_damping_for_contraction`, "Report-only"); `crates/modgrad-ctm/src/modulator.rs:182` (`identity_compiles`); `crates/modgrad-blt/src/trainer.rs:1192`; and the `try_new_*_safe_without_*` no-panic checks in `device/src/backend/{cuda_be.rs:151, vulkan.rs:127, rocm.rs:3932}`. Flagged by the scan but **not** vacuous, because they delegate to an asserting helper: `device/tests/backend_parity.rs` (`run_parity`), `ffn/tests/activation_sparsity.rs:96-102` (`grad_check`), and `sheaf/tests/{fused_grad_equiv.rs:77, gpu_grad_equiv.rs:96}`.

**Known failing:** BLT backward gradcheck (8 rows, bug-A cross-step KV gradient; ignored). In the memory notes, sheaf OOD and sleep-improves are expected to fail (ignored at `modgrad-wasm/src/lib.rs:830`). No other test is documented as failing. This report did not execute any tests.
