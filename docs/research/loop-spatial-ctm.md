# LoopSpatialCtm: Looped Spatial Recurrence on Frozen Visual Backbones

*Empirical report — December 2026. Companion primitives live in `modgrad_ctm::cmm::loop_spatial::LoopSpatialCtm` and `modgrad_ctm::cmm::loop_exit`.*

---

## Context

When grafting `Ctm<CmmMemory>` onto a frozen pretrained visual backbone (`DINOv3`, `14×14` patch grid) for dense spatial prediction (originating from dense orientation, edge, and zone field planning), a flat vanilla CTM head barely outperformed a plain MLP while costing significantly more compute.

To test whether LoopLM-style recurrence fixes this bottleneck without giving up CTM's working memory and sync readout, we ran a controlled 4-arm A/B experiment on an RX 9070 XT (`rocm` backend).

---

## Measurement hygiene & caveats

Keep three caveats in view when reading the tables below:

1. **Single training seed per arm.** All arms ran on the same split (`train=902`, `val=256`, `test_clean=64`, `test_jpeg=64`, hash-disjoint held-out splits, `14×14` patch grid) under `steps=600`, `batch_imgs=8` (`1568 rows/step`), `lr=0.001`, `seed=20261229`. Multi-seed replication is still pending.
2. **Bundled design change in Arm 3.** `dinov3_loop_spatial_ctm` combines four mechanisms at once: (a) LoopLM-style Prelude/Core/Coda with Huginn per-tick input injection, (b) per-tick 3×3 local conv + global mean-pool broadcast over `z`, (c) LayerNorm + learnable STARS bounded scale (`alpha <= 0.5`), and (d) Ouro Q-Exit adaptive halting (`q=0.65`). Component-level sub-ablations and non-vision replication remain future work.
3. **Latency and robustness trade-offs.** `dinov3_flat_mlp` remains ~38× faster in planner-only latency (`0.51 ms` vs `19.77 ms` with Q-Exit) and showed the smallest JPEG degradation (`+0.79°` vs `+2.05°`). `dinov3_loop_spatial_ctm` wins sharply on clean held-out accuracy (`11.72°` vs `16.54°` / `16.42°`), edge MAE, zone accuracy, and `T=8` depth-extrapolation stability (`20.55°` vs `33.21°`).

---

## 4-Arm Quality Comparison (Held-Out Immutable Test)

- **Backend:** `rocm` (`["rocm", "cpu"]`)
- **Schedule:** `steps=600`, `batch_imgs=8` (`1568 rows/step`), `lr=0.001`, `seed=20261229`
- **DINOv3 Prelude Cost:** `13.20 ms/img` (shared across Arms 1–3; `0 ms` for Arm 0)

| Arm | Val Ang (°) ↓ | Test Ang (°) ↓ | Edge MAE ↓ | Zone Acc (%) ↑ | JPEG Drop (°) ↓ | T=8 Ang (°) ↓ | `||z8||/||z4||` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `blind_local_cmm` | 10.34 | 15.96 | 0.1157 | 93.4% | +3.77 | — | — |
| `dinov3_flat_mlp` | 12.69 | 16.54 | 0.1033 | 93.7% | +0.79 | — | — |
| `dinov3_vanilla_ctm` | 12.54 | 16.42 | 0.1040 | 93.5% | +0.92 | 33.21° | 0.996× |
| `dinov3_loop_spatial_ctm` | 7.02 | 11.72 | 0.1009 | 94.6% | +2.05 | 20.55° | 1.002× |

---

## Computational Efficiency Comparison

| Arm | Params | Train (ms/step) | Planner Infer (ms/img) | Eff. Q-Exit (ms/img) | End-to-End w/ DINOv3 (ms/img) | Peak VRAM (MB) |
|---|---:|---:|---:|---:|---:|---:|
| `blind_local_cmm` | 207416 | 505.9 | 18.28 | 18.28 | 18.28 | 560 |
| `dinov3_flat_mlp` | 69126 | 9.2 | 0.51 | 0.51 | 13.70 | 404 |
| `dinov3_vanilla_ctm` | 208632 | 516.3 | 18.63 | 18.63 | 31.83 | 564 |
| `dinov3_loop_spatial_ctm` | 258137 | 603.1 | 20.88 | 19.77 | 32.97 | 564 |

---

## Ouro Q-Exit Adaptive Depth Breakdown (`q=0.65`)

- **Average ticks:** `3.79 / 4` (**5.3% compute saved**)
- **Ticks by zone:** Background `4.00` · Wide Fill `3.85` · Satin/Boundary Detail `3.77`
- **Q-Exit accuracy:** Test Ang `11.71°` (vs fixed T=4 `11.72°`), Edge MAE `0.1012` (vs `0.1009`), Zone Acc `94.5%` (vs `94.6%`)

---

## Mapping to `modgrad` primitives

| Finding | `modgrad` symbol / commit | Measured signal | Status / caveat |
|---|---|---|---|
| Residual Prelude + per-tick injection + 3×3/global spatial mixing + STARS scale `<= 0.5` | `modgrad_ctm::cmm::loop_spatial::LoopSpatialCtm` | Held-out test angle `16.42° → 11.72°` (`-28.6%`), `T=8` drift `33.21° → 20.55°`, `||z8||/||z4|| = 1.002×` | Single seed; bundled ablation |
| Entropy-regularized Stage I exit training + Q-exit halting | `modgrad_ctm::cmm::loop_exit::{loop_stage1_loss, q_exit_step}` | `3.79 / 4` avg ticks (`5.3%` compute saved), `11.71°` vs `11.72°` | Modest savings at `T=4`; may widen at larger `T` |
| ROCm arena + batched BMM + scratch lease | Commits `9b4c61f6`, `b309b545`, `8929393c` | Enabled `564 MB` peak VRAM and `~33 ms/img` end-to-end RX 9070 XT inference | Hardware-specific timings |
