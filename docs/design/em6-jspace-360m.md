# EM-6: Phase 2 Unified J-Space / JLD / NVMe-Streamed Packed-Batch Report

- Model: `HuggingFaceTB/SmolLM2-360M-Instruct` (`BF16`, `nb=32`, `d=960`, `vocab=49152`, `l_src=18`, `l_read=22`, `l_lat=27`, `heads=[9, 12, 14, 4]`, `M=64`)
- Backend: `ROCm / hipBLAS (GPU, 690.0 MiB resident BF16)`
- NVMe Shard Cache: `189` cues (`24` §7 reflection cues), `top_k=64`, dense `240.9 MiB` → disk `7.36 MiB` (**32.7× smaller**), bounded RAM cache `16` items
- Runtime: `435.2s` total (`180` steps/day × 3 days × `1` seeds, packed `BATCH=8`)

## Part A: Fast Hutchinson JLD Pullback (`M = E[J^T J]`)

| Layer | Probes | Sources | `jld_k` | Fit Time | Explained Trace Fraction |
|---|---:|---:|---:|---:|---:|
| `l_read=22` | 8 | 67 | 64 | 6.5s | 67.8% |
| `l_lat=27` | 8 | 67 | 64 | 3.1s | 87.2% |

## Part B: Yan Top-25% Energy + JLD `EpisodeStore` vs Raw Mean Cosine

- No-recall 4-way baseline: `33.3%`

| Representation | 12f Top-1 Retrieval | Pain Kept (`cap=8`+10d) | Store Pain Top-1 | Swap `TRUE` | Swap `SWAP` | Flip Rate |
|---|---:|---:|---:|---:|---:|---:|
| Centered Raw Mean Cosine (`d=960`) | 8.3% | 4/4 | 25.0% | 41.7% | 41.7% | 25.0% |
| Centered JLD Mean (`k=64`) | 8.3% | — | — | — | — | — |
| **Centered JLD + Top-25% Energy (`k=64`)** | **16.7%** | 4/4 | **25.0%** | **66.7%** | 50.0% | 16.7% |

## Part C: NVMe-Streamed Packed-Batch 3-Day Sleep (**`EpisodeStore` DELETED**)

- Text-in-context oracle (all 24 paraphrases): `70.8%`
- No-memory base: `D1 cue=50.0% para=37.5% | ALL cue=41.7% para=37.5% | CTRL cue=8.3% para=25.0% | calib_NLL=4.1048`

| Arm (`store` deleted, `recalled=None`) | D1 Cue | D1 Para | All-3d Cue | All-3d Para | CTRL ΔCue | CTRL ΔPara | Calib ΔNLL | Sec/Day | Steps/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `NO-SLEEP` | 50.0% ± 0.0 | 37.5% ± 0.0 | 41.7% ± 0.0 | 37.5% ± 0.0 | +0.0 pp | +0.0 pp | -0.0124 ± 0.0000 | 0.0s | 0.00 |
| `BIO-BATCHED-RAW` | 100.0% ± 0.0 | 62.5% ± 0.0 | 58.3% ± 0.0 | 45.8% ± 0.0 | +0.0 pp | +0.0 pp | +0.1173 ± 0.0000 | 37.1s | 4.86 |
| `BIO-BATCHED-JLD` | 75.0% ± 0.0 | 62.5% ± 0.0 | 62.5% ± 0.0 | 45.8% ± 0.0 | +16.7 pp | -8.3 pp | +0.1439 ± 0.0000 | 30.0s | 6.00 |

## Part D: Murphy–Brostow Whitened Procrustes Cross-Layer Transfer

- Split: 18 paired facts fit (`rank=12`), 18 held-out facts (`l_src=18` → `l_read=22`)

| Method | Held-Out Mean Cosine | Held-Out Top-1 NN Accuracy |
|---|---:|---:|
| Unaligned Raw (`l_src` vs `l_read`) | 0.877 | 100.0% |
| **Whitened Procrustes** | **0.723** | **55.6%** |
