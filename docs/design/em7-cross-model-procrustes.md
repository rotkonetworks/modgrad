# EM-7: Real Cross-Model Murphy–Brostow Procrustes Memory Transfer (`360M → 3B`)

- Source (old model): `SmolLM2-360M-Instruct` (`l_read=22`, `d=960`, JLD fit `2.4s`, trace `68.5%`)
- Target (new model): `SmolLM3-3B` (`l_read=24`, `d=2048`, JLD fit `7.8s`, trace `53.3%`)
- Split: **45 anchor facts** (Procrustes fit only, `rank=24`) / **45 held-out episodes** (zero overlap, chance top-1 = `2.2%`, top-5 = `11.1%`)
- Runtime: `238.7s`

## 1. Held-Out Cross-Model Retrieval (`360M` stored episode → `Procrustes` → `3B`)

| Retrieval Direction | Representation | Key Dim | Mean Cosine | Top-1 | Top-5 |
|---|---|---:|---:|---:|---:|
| `360M → 3B` (stmt → stmt) | Raw Mean Centered | `960→2048` | 0.675 | 15.6% | 64.4% |
| `360M → 3B` (stmt → stmt) | **JLD + Yan Top-25% Energy** | **`64→64`** | **0.997** | **6.7%** | **26.7%** |
| `3B` query → `360M→3B` episode | Raw Mean Centered | `960→2048` | 0.080 | 2.2% | 17.8% |
| `3B` query → `360M→3B` episode | **JLD + Yan Top-25% Energy** | **`64→64`** | **0.995** | **4.4%** | **13.3%** |
| *Oracle* `3B` query → native `3B` | Raw Mean Centered | `2048` | -0.173 | 4.4% | 13.3% |
| *Oracle* `3B` query → native `3B` | **JLD + Yan Top-25% Energy** | **`64`** | **0.994** | **15.6%** | **35.6%** |

## 2. End-to-End `SmolLM3-3B` 4-Way QA Using Transferred `360M` Episodes

| Stored Episode Key (`360M → Procrustes → 3B`) | `NO-RECALL` | `RETRIEVED` | `SWAP` | `RETRIEVED − SWAP` |
|---|---:|---:|---:|---:|
| Raw Mean Centered | 33.3% | 35.6% | 33.3% | +2.2 pp |
| **JLD + Yan Top-25% Energy (`k=64`)** | 33.3% | **33.3%** | 33.3% | **+0.0 pp** |
