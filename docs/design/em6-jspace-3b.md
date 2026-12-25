# EM-6: Phase 2 Unified J-Space / JLD / NVMe-Streamed Packed-Batch Report

- Model: `HuggingFaceTB/SmolLM3-3B` (`BF16`, `nb=36`, `d=2048`, `vocab=128256`, `l_src=20`, `l_read=24`, `l_lat=30`, `heads=[0, 4, 8, 12]`, `M=64`)
- Backend: `ROCm / hipBLAS (GPU, 5865.0 MiB resident BF16)`
- NVMe Shard Cache: `186` cues (`24` §7 reflection cues), `top_k=64`, dense `592.3 MiB` → disk `13.97 MiB` (**42.4× smaller**), bounded RAM cache `16` items
- Runtime: `1057.4s` total (`60` steps/day × 3 days × `1` seeds, packed `BATCH=8`)

## Part A: Fast Hutchinson JLD Pullback (`M = E[J^T J]`)

| Layer | Probes | Sources | `jld_k` | Fit Time | Explained Trace Fraction |
|---|---:|---:|---:|---:|---:|
| `l_read=24` | 8 | 67 | 64 | 11.2s | 54.4% |
| `l_lat=30` | 8 | 67 | 64 | 8.8s | 74.8% |

## Part B: Yan Top-25% Energy + JLD `EpisodeStore` vs Raw Mean Cosine

- No-recall 4-way baseline: `66.7%`

| Representation | 12f Top-1 Retrieval | Pain Kept (`cap=8`+10d) | Store Pain Top-1 | Swap `TRUE` | Swap `SWAP` | Flip Rate |
|---|---:|---:|---:|---:|---:|---:|
| Centered Raw Mean Cosine (`d=2048`) | 8.3% | 4/4 | 25.0% | 66.7% | 66.7% | 33.3% |
| Centered JLD Mean (`k=64`) | 16.7% | — | — | — | — | — |
| **Centered JLD + Top-25% Energy (`k=64`)** | **50.0%** | 4/4 | **50.0%** | **83.3%** | 58.3% | 33.3% |

## Part C: NVMe-Streamed Packed-Batch 3-Day Sleep (**`EpisodeStore` DELETED**)

- Text-in-context oracle (all 24 paraphrases): `100.0%`
- No-memory base: `D1 cue=62.5% para=75.0% | ALL cue=37.5% para=41.7% | CTRL cue=25.0% para=25.0% | calib_NLL=6.1429`

| Arm (`store` deleted, `recalled=None`) | D1 Cue | D1 Para | All-3d Cue | All-3d Para | CTRL ΔCue | CTRL ΔPara | Calib ΔNLL | Sec/Day | Steps/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `NO-SLEEP` | 62.5% ± 0.0 | 75.0% ± 0.0 | 41.7% ± 0.0 | 41.7% ± 0.0 | +0.0 pp | +0.0 pp | +0.0850 ± 0.0000 | 0.0s | 0.00 |
| `BIO-BATCHED-RAW` | 100.0% ± 0.0 | 87.5% ± 0.0 | 58.3% ± 0.0 | 50.0% ± 0.0 | +0.0 pp | -16.7 pp | -0.2244 ± 0.0000 | 28.7s | 2.09 |
| `BIO-BATCHED-JLD` | 100.0% ± 0.0 | 75.0% ± 0.0 | 58.3% ± 0.0 | 45.8% ± 0.0 | +8.3 pp | +0.0 pp | -0.6532 ± 0.0000 | 29.1s | 2.06 |

## Part D: Murphy–Brostow Whitened Procrustes Cross-Layer Transfer

- Split: 18 paired facts fit (`rank=12`), 18 held-out facts (`l_src=20` → `l_read=24`)

| Method | Held-Out Mean Cosine | Held-Out Top-1 NN Accuracy |
|---|---:|---:|
| Unaligned Raw (`l_src` vs `l_read`) | 0.679 | 100.0% |
| **Whitened Procrustes** | **0.642** | **38.9%** |
