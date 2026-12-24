# modgrad

**Real-time recurrent brains, persistent memory, and autograd in Rust for robotics and bots.**

Composable Rust crates (CPU-first, WebAssembly-ready, optional CUDA/ROCm) for building embodied agents and real-time controllers that think fast (`20–60+ Hz`), keep compact working and episodic memory (`100–400 KB` `int8` checkpoints), and optionally explain their internal state through a frozen language model — without putting an LLM in the control loop.

## Quick start (pure CPU, zero GPU toolkits)

```bash
cargo run -p bot_controller --release
```

Measured on this workstation (pure CPU release build, `examples/bot_controller`):
- Trains a `Ctm<CmmMemory>` (`d=48`, `35.8K` params, `~34 KB` int8) on a partial-observability 2D cue-retention + hazard-evasion task in **0.67 s** (`loss 2.1342 → 0.0851`, accuracy **`10.8% → 100.0%`**).
- Runs pause-time reverse-replay consolidation (`consolidate_reverse`) between episodes with zero active control overhead and preserves **`4/4 (100%)`** felt episodes vs **`0/4 (0%)`** FIFO under tight budget.
- Benchmarks single-core CPU `Eager` inference (`d=96`, `syn_depth=4`, `m_s=6`, `m_l=6`, `d_in=8`, `124.1K` params, `~121 KB` int8) at **`57.8 µs/step` (~17 kHz)**.

```toml
# Cargo.toml
[dependencies]
modgrad = { git = "https://github.com/rotkonetworks/modgrad" }
# or pick individual crates: modgrad-ctm, modgrad-autograd, modgrad-memory, modgrad-training
```

```rust
use std::num::NonZeroU32;
use modgrad::compute::neuron::SimpleRng;
use modgrad::prelude::*;

let mut store = ParamStore::new();
let mut rng = SimpleRng::new(0);
let cfg = CtmCoreConfig {
    d_in: 16, d: 96, m_s: 6, nlm_hidden: 8, n_sync: 96, out_dims: 4, syn_depth: 4,
};
let mem_cfg = CmmConfig {
    m_l: 6, blocks: 1, heads: 4, residual: Residual::Gated,
    cadence: NonZeroU32::new(2).unwrap(), ..Default::default()
};
let brain = CmmCtm::<CmmMemory>::build_with(
    "bot", cfg, CoreOptions::cmm_v4(4), &mem_cfg, &mut store, &mut rng,
);
init_log_spaced_decay(&mut store, 0.35, 4.5);

// Real-time zero-tape step (runs natively on CPU or in browser WASM)
let mut ea = Eager;
let params = store.lift(&mut ea);
let mut state = brain.init(&mut ea, &params, 1, &Reset::Learned);
let mut salience = SalienceBuffer::new(8);

let obs = CmmCtm::<CmmMemory>::input(&mut ea, &[0.0f32; 16], 1, 16);
let action_logits = brain.step(&mut ea, &params, &mut state, &obs, 1);
salience.push(1.0, obs);

// Between episodes / during pauses: consolidate salient moments (0 µs active cost)
let replay = salience.drain_reverse_salient(4);
consolidate_reverse(&brain, &mut ea, &params, &mut state, &replay, 1);

// Archive pure latent state with separate appraisal affect
let tokens = state.extract_latent_tokens(0).into_iter()
    .map(|(role, tick, pos, vec)| ExperienceToken { role, tick, pos, vec })
    .collect();
let mut archive = FeltEpisodicMemory::new(Some(16), 0.3);
let policy = KeepHeadsAndLatestFelt::new(|zone: &u32| *zone as u64);
archive.record(0, 1, ExperienceSnapshot {
    enc_dim: 96, tokens, affect: Affect { valence: 0.9, arousal: 0.8, surprise: 0.5 },
}, &policy);
let _ = action_logits;
```

## Measured results

We publish results with their caveats — including negative results and pre-registered misses.

- **20–60 Hz real-time bot control (`warlok-sim`, exploratory):** 39 single-seed 16-iter PPO ablation arms (`d=96..160`, `182–495K` params, `509–738 µs/step` eager CPU with `d_in=128` + policy/value heads, `188–418 KB` `int8` `.wlcm8` checkpoints in browser WebAssembly) and an 84-entrant, 6,600-round Plackett-Luce ladder. Removing `TailRL` from signed PPO GAE gave an 11–18× lift (`0.52% → 5.73%` `vsBig160-v2`). Pause-time reverse-replay consolidation (`v4_shop_dream`, `0 µs` combat overhead) ranked **#1 of 39 arms** (`23.44%` vs `Big160-v2`, `67.71%` vs `V1`, `45.83%` vs `Hard`), outperforming mid-combat ticking (`k=4`: `15.62%`, `4.3×` slower), GLM-5 `SimpleGDN` (`6.25%`) and Per-Head Muon Split (`5.21%`), and Kimi K3 `KDA` (`9.90%`), `SiTU-GLU` (`12.50%`), `AttnRes` (`8.85%`), and Gated Attention (`8.85%`). Full writeup and raw CSVs: [`docs/research/warlok-cmm.md`](docs/research/warlok-cmm.md) and [`benchmarks/warlok_cmm/`](benchmarks/warlok_cmm/). Play live in your browser: **[warlok.xyz/?boss=cmm](https://warlok.xyz/?boss=cmm)**.
- **Two-tier felt episodic memory (`EM-0`, pre-registered, 3 seeds):** Continuous-time `Ctm<CmmMemory>` archiving pure latent `ExperienceSnapshot`s into `FeltEpisodicMemory`, read through `modgrad-mouth` (`GatedXAttn`) by a frozen `SmolLM2-360M-Instruct` over byte-for-byte identical prompts.
  - **Q1 PASS:** `ARCHIVE-FELT@m2.0` `Δ_swap = +0.6032 ± 0.1928 nats`, counterfactual swap accuracy **`78.8 ± 7.8%`**.
  - **Q2 PASS:** **`+30.8 ± 4.4 pp`** effective recall over `LIVE-CMM` (`47.9 ± 3.6%`) after 8 mixed distractors.
  - **Q3 PASS:** **`100.0%`** exact felt retention vs **`0.0%`** FIFO at `m = 2.0` (`+78.8 ± 7.8 pp`), and **`50.0%` vs `0.0%`** under stress budget `m = 1.5` (`+42.5 ± 3.8 pp`).
  - **Q4 (descriptive):** inference-only `consolidate_reverse` trailed `ARCHIVE-FELT-NC@m2.0` (`82.5 ± 4.5%`) by `-0.0728 ± 0.0058 nats` `Δ_swap`. Full note: [`docs/design/em0-felt-episodic.md`](docs/design/em0-felt-episodic.md).
- **Spatial path planning (`S2`, pre-registered, 3 seeds):** A `27.5K`-param spatial CTM trained only on `11×11` mazes walk-solves **`99.4 ± 0.8%`** (`11×11`) and **`96.6 ± 1.5%`** (`17×17`), generalizing to `25×25` (**`93.4%`**) and `33×33` (**`81.4%`**) at 160 ticks.
- **Compact episodic recall (`M3c`, pre-registered):** At **32 bytes/episode**, a learned contrastive 64-bit key beats raw-state storage by `+32..49 pp` on distant cues (`+20..27 pp` over random codes with the same anchors).
- **Synthetic CMM reproduction (`cmm-repro`, pre-registered, 3 seeds):** Sort length-generalization (`n=50`) **PASS** (`74.9 ± 1.7%` vs `70.6 ± 3.1%` plain CTM); associative recall **FAIL** as a comparative gap because plain CTM tied CMM (`99.93%` vs `99.95%`). See [`docs/design/cmm-repro.md`](docs/design/cmm-repro.md).

## SDK crates

### Core robotics & bot stack

| crate | what it gives you |
|-------|-------------------|
| **modgrad-ctm** | `cmm` (ops-generic `Ctm<CmmMemory>`, `CoreOptions::cmm_v4`, `SalienceBuffer`, `consolidate_reverse`, `settle_penalty`, `lejepa::sigreg`, `DeltaMemory`, `AttnRes`, `SiTU-GLU`) + classic CTM, spatial maze CTM, and legacy graph composition |
| **modgrad-autograd** | `Ops` trait with zero-overhead `Eager` evaluation (CPU / WASM) and `Tape` reverse-mode autodiff (training) |
| **modgrad-memory** | `experience` (`FeltEpisodicMemory`, `ExperienceSnapshot`, `Affect`, `KeepHeadsAndLatestFelt`, retroactive appraisal), `chains`, `episode`, `entity`, `topic`, `gated_delta`, `ngram_hints`, `slot_index` |
| **modgrad-training** | `AdamW`, `Adam`, `SGD`, warmup/cosine schedules, `rl_weights` (`TailRL` / uniform PPO), `cem`, `hl_gauss`, `mixture`, `weighted_mle`, checkpointing |
| **modgrad-compute** | `Linear`, tensor ops, GPU-resident buffers (`GpuVec`), batched dispatch |
| **modgrad-device** | CPU / CUDA / ROCm / KFD / Vulkan backend abstraction and resident kernels |
| **modgrad-persist** | wincode / JSON / bincode save & load, quantization (`f32` / `f16` / `i8`) |
| **modgrad-wasm** | WebAssembly bindings for browser deployment of CTM/CMM & spatial planning models |
| **modgrad-traits** | core traits (`Brain`, `TokenInput`, `Encoder`, `LossFn`, `Vjp`) |

### Optional LLM mouth & research crates

| crate | what it gives you |
|-------|-------------------|
| **modgrad-mouth** | `GatedXAttn` Flamingo/Queen bridge letting a frozen LLM (`SmolLM2`/`SmolLM3`) read pure `ExpertMemory` / `ExperienceSnapshot` tokens — **runs in pure CPU f32 by default**, resident HIP/BLT with `--features rocm` |
| **modgrad-transformer** | transformer blocks, MHA, RoPE, KV cache, `GptModel`, `GptModelResident` |
| **modgrad-io** | telemetry streaming, safetensors / ONNX / GGUF loaders, Hugging Face tokenizer wrapper |
| **modgrad-blt** | byte-latent transformer (entropy patcher, local encoder/decoder, patch cross-attention) |
| **modgrad-lm-memory** | language-model memory harness, slot/chain tests, and `modgrad-lm-memory-bench` (includes `em0_felt_cmm`) |
| **modgrad-codec** | VQ-VAE, FSQ, audio codec, SNAC, byte n-gram hashing, legacy visual encoders |
| **modgrad-data** | multimodal tokenization and lazy data streaming |
| **modgrad-ffn** | SwiGLU MLP language prior + `FrozenCerebellum` trait |
| **modgrad-sheaf** | sheaf-ADMM generalizing maze solver with autodiff |
| **modgrad-serve** | local inference server (REST, Anthropic Messages API, MCP) |
| **isis** | optional 8-region multimodal runtime built on the SDK (builds on CPU with zero GPU flags) |

## Building

Everything builds cleanly on CPU out of the box — no ROCm or CUDA toolkit required:

```bash
cargo check --workspace                        # full CPU workspace check
cargo run -p bot_controller --release          # robotics/bot quickstart + CPU latency bench
cargo test -p modgrad-ctm --lib -p modgrad-memory -p modgrad-mouth --lib

# Optional GPU backends:
cargo build --release --features cuda          # NVIDIA (cudarc dynamic loading)
cargo build --release --features rocm          # AMD ROCm (requires libamdhip64 + libhipblas)
cargo run --release -p modgrad-lm-memory-bench --features rocm --bin em0_felt_cmm
```

See [`docs/BUILDING.md`](docs/BUILDING.md) for backend details. Requires Rust 2024 edition.

## Key examples

- `bot_controller` — pure-CPU `Ctm<CmmMemory>` training, pause-time consolidation, `FeltEpisodicMemory` vs FIFO, and single-core latency bench.
- `mazes` — spatial maze CTM training and tick-scaling evaluation (`S2`).
- `parity` — adaptive exit and tick-depth benchmark.
- `minictm` — minimal CTM text trainer.
- `lm_validate`, `qwen_chat`, `smollm3_parity`, `mouth_smoke` — optional transformer & frozen-LLM mouth checks.

## References

- Sakana AI CTM ([arXiv 2505.05522](https://arxiv.org/abs/2505.05522)) — Continuous Thought Machine
- Regan et al. ([arXiv 2610.07907](https://arxiv.org/abs/2610.07907)) — Continuous Memory Machines
- Pagnoni et al. ([arXiv 2412.09871](https://arxiv.org/abs/2412.09871)) — Byte Latent Transformer (`modgrad-blt`)
- Queen / Flamingo pattern ([arXiv 2610.03695](https://arxiv.org/abs/2610.03695)) — gated cross-attention bridge (`modgrad-mouth`)

## License

MIT
