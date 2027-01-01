# modgrad

**Real-time recurrent brains, native episodic memory, and pure-Rust autograd for bots, robotics, and local GPUs.**

**[Play live Warlok CMM bot (WASM)](https://warlok.xyz/?boss=cmm)** · **[modgrad.com](https://modgrad.com)** · **[Live dashboards (`app.modgrad.com`)](https://app.modgrad.com)**

Composable Rust crates (CPU-first, WebAssembly-ready, AMD RDNA3/RDNA4 ROCm, optional NVIDIA CUDA) with zero Python required in the core SDK, runtime, or telemetry path.

## Live Demos & Showcase

- **Warlok CMM ([warlok.xyz/?boss=cmm](https://warlok.xyz/?boss=cmm)):** Play against a `188–418 KB` `int8` `Ctm<CmmMemory>` checkpoint running directly in browser WebAssembly at 30–60 Hz. Backed by an 84-entrant, 6,600-round Plackett-Luce ladder and 39 single-seed ablation arms (`v4_shop_dream` pause-time reverse replay ranked #1 of 39 arms at `23.44%` vs `Big160-v2`, `0 µs` combat overhead). Full writeup & raw CSVs: [`docs/research/warlok-cmm.md`](docs/research/warlok-cmm.md) · [`benchmarks/warlok_cmm/`](benchmarks/warlok_cmm/).
- **Live Telemetry ([app.modgrad.com](https://app.modgrad.com)):** Pure-Rust HTTPS `ObsClient` (`MODGRAD_URL`, `MODGRAD_TOKEN` in `modgrad-io`) streams scalar curves, histograms, and 1D/N-D tensors for live 3D ridge views — zero Python scrapers.

## Hardware & Backends

| Backend | Feature / Env | Status & Notes |
|---|---|---|
| **CPU** | default | Builds out of the box with zero GPU toolkits; zero-tape `Eager` inference + `Tape` autodiff. |
| **WebAssembly** | `modgrad-wasm` | Runs trained `Ctm<CmmMemory>` and spatial maze solvers directly in the browser. |
| **AMD ROCm — RDNA3 & RDNA4** | `--features rocm`, `ROCM_ARCH=gfx1102` (RX 7600M XT) or `ROCM_ARCH=gfx1201` (RX 9070 XT) | Resident GPU weights, `hipblasSgemm`, and portable Wave32 HIP runtime code objects (`seq_ops.hip`, `quant_matvec.hip`, `sheaf.hip`). |
| **NVIDIA CUDA** | `--features cuda` | Dynamic loading via `cudarc` (no `nvcc` required at build time). |
| **AMD KFD** | `--features kfd` | Experimental pure-Rust `/dev/kfd` ioctl backend (RDNA3 / `gfx1102`). |

See [`docs/BUILDING.md`](docs/BUILDING.md) for exact build and test commands across backends.

## Quick Start

### 1. Pure CPU (zero GPU toolkits)

```bash
cargo run -p bot_controller --release
```

Trains a `Ctm<CmmMemory>` (`d=48`, `35.8K` params, `~34 KB` int8) on partial-observability cue retention + hazard evasion in **0.67 s** (`loss 2.1342 → 0.0851`, accuracy **`10.8% → 100.0%`**), preserves **`4/4`** felt episodes via pause-time reverse replay vs **`0/4`** FIFO, and benchmarks single-core `Eager` CPU inference (`124.1K` params) at **`57.8 µs/step` (~17 kHz)**.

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

let mut ea = Eager;
let params = store.lift(&mut ea);
let mut state = brain.init(&mut ea, &params, 1, &Reset::Learned);
let mut salience = SalienceBuffer::new(8);

let obs = CmmCtm::<CmmMemory>::input(&mut ea, &[0.0f32; 16], 1, 16);
let _logits = brain.step(&mut ea, &params, &mut state, &obs, 1);
salience.push(1.0, obs);

// Pause-time reverse replay (0 µs active control overhead)
consolidate_reverse(&brain, &mut ea, &params, &mut state, &salience.drain_reverse_salient(4), 1);
```

### 2. AMD RDNA3/RDNA4 native episodic memory training + live dashboard

```bash
# Set ROCM_ARCH=gfx1102 (RDNA3 / RX 7600M XT) or ROCM_ARCH=gfx1201 (RDNA4 / RX 9070 XT)
ROCM_ARCH=gfx1201 cargo run --release --features rocm -p qwen_chat --bin qwen25_mem_midtrain -- --gradcheck

MODGRAD_URL=https://app.modgrad.com MODGRAD_TOKEN=obsp_... \
ROCM_ARCH=gfx1201 cargo run --release --features rocm -p qwen_chat --bin qwen25_mem_midtrain -- \
  --steps 3000 --grad-accum 8 --num-slots 32 --mem-dim 512 --n-heads 8 --alpha-lr 5e-3
```

## Measured Results

All results are reported with caveats, including negative results and pre-registered misses.

| Experiment | Metric | Result | Caveat / Notes |
|---|---|---|---|
| **Warlok CMM RL** ([`warlok-cmm.md`](docs/research/warlok-cmm.md)) | 39-arm ablation, 6,600-round Plackett-Luce ladder | `v4_shop_dream` **#1/39** (`23.44%` vs `Big160-v2`, `67.71%` vs `V1`, `45.83%` vs `Hard`) | Exploratory single-seed arms. Passive bolt-on episodic store (`v4_episodic`), GLM-5 `SimpleGDN` (`6.25%`), `KDA` (`9.90%`), `AttnRes` (`8.85%`), and Gated Attn (`8.85%`) all trailed `v4_shop_dream`. |
| **Native In-Layer `EMEM1`** (`Qwen2.5-0.5B` Base, `L6/L12/L18`) | Held-out evicted-doc NLL recovery (`oracle` gap) | **`+20.1%`** (`2.7969 → 2.6348` vs `1.9900` oracle) in 1,500 `B=1` steps; **`0.000`** empty-memory drift | GPU-resident `seq_ops.hip` reached `821–989 tok/s` (`100%` busy on RX 9070 XT, `3.42 GiB` VRAM, gradcheck `max_rel_err=1.57e-2`). Disjoint entity reasoning (`0–2/20` at `α=0.03–0.05`) is in active training with `32` slots / `512` dim / `alpha_lr=5e-3`. |
| **Felt Episodic (`EM-0`)** ([`em0-felt-episodic.md`](docs/design/em0-felt-episodic.md)) | Pre-registered 3 seeds (`SmolLM2-360M` mouth) | Q1 **PASS** (`78.8 ± 7.8%` swap acc), Q2 **PASS** (`+30.8 ± 4.4 pp` vs live CMM), Q3 **PASS** (`100%` vs `0%` FIFO) | Q4 (inference-only `consolidate_reverse`) trailed no-consolidation by `-0.0728 ± 0.0058` nats. |
| **Spatial Mazes (`S2`)** | Pre-registered 3 seeds (`27.5K` params) | `99.4 ± 0.8%` (`11×11`), `96.6 ± 1.5%` (`17×17`), `93.4%` (`25×25`), `81.4%` (`33×33`) | Trained only on `11×11`, evaluated up to 160 ticks. |
| **Compact Recall (`M3c`)** | Pre-registered, 32 B/episode | `+32..49 pp` distant cue recall vs raw state | Learned contrastive 64-bit key (`+20..27 pp` vs random codes). |
| **CMM Repro** ([`cmm-repro.md`](docs/design/cmm-repro.md)) | Pre-registered 3 seeds | Sort gen **PASS** (`74.9%` vs `70.6%`), Recall **FAIL** (tie) | Plain CTM matched CMM on associative recall (`99.93%` vs `99.95%`). |

## Workspace Crates

### Core SDK

| Crate | Purpose |
|---|---|
| `modgrad-ctm` | `Ctm<CmmMemory>`, `CoreOptions::cmm_v4`, `SalienceBuffer`, `consolidate_reverse`, `lejepa::sigreg`, spatial maze CTM |
| `modgrad-autograd` | `Ops` trait with zero-overhead `Eager` (CPU/WASM) and `Tape` reverse-mode autodiff |
| `modgrad-memory` | `FeltEpisodicMemory`, `ExperienceSnapshot`, `Affect`, `KeepHeadsAndLatestFelt`, chains, entities, topics |
| `modgrad-training` | `AdamW`, `Adam`, `SGD`, schedules, PPO `rl_weights`, `cem`, `hl_gauss`, `weighted_mle` |
| `modgrad-compute` | `Linear`, tensor ops, `GpuVec`, batched dispatch |
| `modgrad-device` | CPU / CUDA / ROCm (`gfx1102` + `gfx1201`) / KFD / Vulkan backends and HIP code objects (`seq_hip`, `quant_hip`, `sheaf_hip`) |
| `modgrad-persist` | wincode / JSON / bincode save & load, `f32` / `f16` / `i8` quantization |
| `modgrad-wasm` | Browser WebAssembly bindings |
| `modgrad-traits` | Core traits (`Brain`, `TokenInput`, `Encoder`, `LossFn`, `Vjp`) |

### Transformer, Memory & Serving

| Crate | Purpose |
|---|---|
| `modgrad-transformer` | Transformer blocks, RoPE, KV cache, `GptModelResident`, `ResidentSeqEngine` (GPU-resident fwd + fused CE + bwd), `mem_xattn` (`EMEM1`) |
| `modgrad-io` | Safetensors / GGUF / ONNX loaders, HF tokenizer wrapper, pure-Rust HTTP/HTTPS `ObsClient` (`app.modgrad.com`) |
| `modgrad-mouth` | `GatedXAttn` bridge for frozen LLM narration (pure CPU `f32` default, optional `--features rocm`) |
| `modgrad-blt` | Byte-latent transformer (entropy patcher, local encoder/decoder, patch cross-attention) |
| `modgrad-lm-memory` | Language-model memory harness and benchmarks (`modgrad-lm-memory-bench`) |
| `modgrad-codec` · `modgrad-data` · `modgrad-ffn` · `modgrad-sheaf` · `modgrad-serve` · `isis` | Codecs, lazy data streaming, SwiGLU priors, sheaf-ADMM maze solver, local REST/MCP server, optional 8-region runtime |
| `modgrad-embroider` | EmbroiderAnything (`arXiv:2612.17744`) CPU reference kernels (graph/blend merge, ridges, direction fields, chaining) |

## Docs

- [`docs/BUILDING.md`](docs/BUILDING.md) — CPU, WebAssembly, AMD RDNA3/RDNA4 ROCm, NVIDIA CUDA, KFD, and `app.modgrad.com` telemetry setup.
- [`docs/research/warlok-cmm.md`](docs/research/warlok-cmm.md) — Warlok 20–60 Hz RL CMM ablations, ladder, and negative results.
- [`docs/design/README.md`](docs/design/README.md) — Index of design notes, memory tiers, and pre-registered experiment reports.

## Key Examples

- `bot_controller` — pure-CPU `Ctm<CmmMemory>` training, pause-time consolidation, `FeltEpisodicMemory` vs FIFO, latency benchmark.
- `mazes` — spatial maze CTM training and tick-scaling evaluation (`S2`).
- `qwen_chat` (`qwen25_mem_midtrain`) — GPU-resident native episodic memory (`EMEM1`) mid-training and parity/gradcheck harness.
- `parity`, `minictm`, `lm_validate`, `smollm3_parity`, `mouth_smoke` — adaptive exit, CTM text, and transformer checks.

## References

- Sakana AI CTM ([arXiv 2505.05522](https://arxiv.org/abs/2505.05522)) — Continuous Thought Machine
- Regan et al. ([arXiv 2610.07907](https://arxiv.org/abs/2610.07907)) — Continuous Memory Machines
- Pagnoni et al. ([arXiv 2412.09871](https://arxiv.org/abs/2412.09871)) — Byte Latent Transformer (`modgrad-blt`)
- Queen / Flamingo pattern ([arXiv 2610.03695](https://arxiv.org/abs/2610.03695)) — gated cross-attention bridge (`modgrad-mouth` / `mem_xattn`)

## License

MIT
