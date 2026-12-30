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
2. **Unmatched control in the initial 4-arm sweep.** In the original table below, `dinov3_flat_mlp` had `69,126` parameters (`3.7×` smaller than `dinov3_loop_spatial_ctm`'s `258,137`) and lacked `3×3` spatial mixing and global pooling. See the matched-parameter follow-up below for the honest apples-to-apples control.
3. **Bundled design change in Arm 3.** `dinov3_loop_spatial_ctm` combines four mechanisms at once: (a) LoopLM-style Prelude/Core/Coda with Huginn per-tick input injection, (b) per-tick 3×3 local conv + global mean-pool broadcast over `z`, (c) LayerNorm + learnable STARS bounded scale (`alpha <= 0.5`), and (d) Ouro Q-Exit adaptive halting (`q=0.65`). Component-level sub-ablations and non-vision replication remain future work.
4. **Latency and robustness trade-offs.** `dinov3_flat_mlp` remains ~38× faster in planner-only latency (`0.51 ms` vs `19.77 ms` with Q-Exit) and showed the smallest JPEG degradation (`+0.79°` vs `+2.05°`). Against that smaller non-spatial MLP, `dinov3_loop_spatial_ctm` won sharply on clean held-out accuracy (`11.72°` vs `16.54°` / `16.42°`), edge MAE, zone accuracy, and `T=8` depth-extrapolation stability (`20.55°` vs `33.21°`).

---

## 4-Arm Quality Comparison (Held-Out Immutable Test)

- **Backend:** `rocm` (`["rocm", "cpu"]`)
- **Schedule:** `steps=600`, `batch_imgs=8` (`1568 rows/step`), `lr=0.001`, `seed=20261229`
- **DINOv3 Prelude Cost:** `13.20 ms/img` (shared across Arms 1–3; `0 ms` for Arm 0)

| Arm | Val Ang (°) ↓ | Test Ang (°) ↓ | Edge MAE ↓ | Zone Acc (%) ↑ | JPEG Drop (°) ↓ | T=8 Ang (°) ↓ | `‖z8‖/‖z4‖` |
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

## Follow-Up: Matched-Parameter Spatial Control & Hybrid Cortical Arm

Because `dinov3_flat_mlp` (`69K` params) lacked both parameter parity and spatial mixing, we ran a controlled 3-way matched-parameter A/B (`~260K` params, exact same split, `steps=600`, `batch_imgs=8`, `lr=0.001`, `seed=20261229`, `rocm` backend, shared DINOv3 cost `13.20 ms/img`):

- **`pure_spatial_conv_mlp` (T=1, zero loop):** `400 → 80` proj + 2× residual `(3×3 conv + global mean-pool + SwiGLU)` + SwiGLU coda.
- **`current_loop_spatial_ctm` (T=4):** Exact Arm 3 baseline from the 4-arm sweep above.
- **`hybrid_cortical_loop_cmm` (T=4):** Conv3+SwiGLU prelude → smaller `d=96` looped CMM core (`n_sync=48`, `out=48`) → skip-connected `[core ; x_pre]` SwiGLU coda.

| Arm | Val Ang (°) ↓ | Test Ang (°) ↓ | Edge MAE ↓ | Zone Acc (%) ↑ | JPEG Drop (°) ↓ | T=8 Ang (°) ↓ | `‖z8‖/‖z4‖` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `pure_spatial_conv_mlp` | 6.79 | 11.62 | 0.0898 | 94.7% | +1.87 | — | — |
| `current_loop_spatial_ctm` | 7.06 | 11.59 | 0.0994 | 94.6% | +2.17 | 19.14° | 0.999× |
| `hybrid_cortical_loop_cmm` | 7.68 | 12.40 | 0.0967 | 94.9% | +1.63 | 12.55° | 1.005× |

| Arm | Params | Train (ms/step) | Planner Infer (ms/img) | Eff. Q-Exit (ms/img) | End-to-End w/ DINOv3 (ms/img) | Peak VRAM (MB) |
|---|---:|---:|---:|---:|---:|---:|
| `pure_spatial_conv_mlp` | 262758 | 50.1 | 2.18 | 2.18 | 15.38 | 1076 |
| `current_loop_spatial_ctm` | 258137 | 546.5 | 20.76 | 19.60 | 32.80 | 1095 |
| `hybrid_cortical_loop_cmm` | 258953 | 505.8 | 26.94 | 20.58 | 33.78 | 1095 |

### Ouro Q-Exit Breakdown (3-Way Follow-Up, `q=0.65`)

- **`current_loop_spatial_ctm`:** avg `3.78 / 4` (**5.6% compute saved**) · bg `4.00` · fill `3.89` · satin `3.74` · Q-Exit Test `11.57°` (fixed `11.59°`), Edge MAE `0.0996` (fixed `0.0994`), Zone `94.6%` (fixed `94.6%`)
- **`hybrid_cortical_loop_cmm`:** avg `3.00 / 4` (**25.0% compute saved**) · bg `3.00` · fill `3.00` · satin `3.00` · Q-Exit Test `12.40°` (fixed `12.40°`), Edge MAE `0.0972` (fixed `0.0967`), Zone `94.9%` (fixed `94.9%`). Exit entropy plateaued at `H = 1.381 ≈ ln(4)` because the direct `x_pre` skip into the coda let tick 1 satisfy the loss immediately, flattening exit probabilities to uniform and causing deterministic `ticks = 3.00`.

### Honest Takeaway

Most of the original `16.54° → 11.72°` improvement over `dinov3_flat_mlp` came from **`3×3` spatial mixing and matching parameter count**, not from recurrent CTM/CMM looping. At matched `~260K` parameters on this static dense visual prediction task, feedforward `pure_spatial_conv_mlp` uses `~4×` fewer FLOPs, ties held-out test angle (`11.62°` vs `11.59°`), improves val angle (`6.79°` vs `7.06°`), reduces Edge MAE by `-9.7%` (`0.0898` vs `0.0994`), improves JPEG drop (`+1.87°` vs `+2.17°`), trains `10.9×` faster (`50.1 ms/step` vs `546.5 ms/step`), and infers `9.5×` faster (`2.18 ms/img` vs `20.76 ms/img`). The looped CMM arms remain compelling for **depth-extrapolation stability** (`hybrid_cortical_loop_cmm`: `12.40° → 12.55°` at `T=8`, `‖z8‖/‖z4‖ = 1.005×`) and genuinely sequential/dynamical tasks where state must evolve across steps rather than static spatial field lookup.

---

## Mapping to `modgrad` primitives

| Finding | `modgrad` symbol / commit | Measured signal | Status / caveat |
|---|---|---|---|
| Residual Prelude + per-tick injection + 3×3/global spatial mixing + STARS scale `<= 0.5` | `modgrad_ctm::cmm::loop_spatial::LoopSpatialCtm` | Held-out test angle `16.42° → 11.72°` (`-28.6%`), `T=8` drift `33.21° → 20.55°`, `‖z8‖/‖z4‖ = 1.002×` | Single seed; bundled ablation |
| Entropy-regularized Stage I exit training + Q-exit halting | `modgrad_ctm::cmm::loop_exit::{loop_stage1_loss, q_exit_step}` | `3.79 / 4` avg ticks (`5.3%` compute saved), `11.71°` vs `11.72°` | Modest savings at `T=4`; may widen at larger `T` |
| ROCm arena + batched BMM + scratch lease | Commits `9b4c61f6`, `b309b545`, `8929393c` | Enabled `564 MB` peak VRAM and `~33 ms/img` end-to-end RX 9070 XT inference | Hardware-specific timings |
