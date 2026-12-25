# EM-8: 30-Cycle Lifelong Neuroplasticity Stress Test (`SmolLM3-3B`)

- Model: `HuggingFaceTB/SmolLM3-3B` (`BF16`, `nb=36`, `d=2048`, `l_read=24`, `l_lat=30`, `jld_k=64`)
- Setup: `30` days × `3` facts/day = **`90` novel facts** across 6 semantic domains + `30` untouched control facts (`fact_set_large(1)`), tight `EP_CAP=12`, `25` steps/day, `BATCH=8`, **ALL `EpisodeStore`s deleted before eval**
- NVMe Shard Cache: `387` cues, `top_k=64`, dense `1096.9 MiB` → disk `23.38 MiB` (**46.9× smaller**), RAM cap `16`
- Text-in-context oracle (`90` para): `97.8%` | Base `calib_NLL=6.1429` | JLD fit `14.2s` | Runtime `3768.5s`
- Blind JLD+Energy Router (`6` specialist banks allocated, chance `16.7%`): Cue top-1 **`92.2%`**, Para top-1 **`30.0%`**

## 1. 30-Day Retention by Age Cohort (**`EpisodeStore` DELETED**, Cue / Unseen Para)

| Arm | Banks | Early D1–10 | Mid D11–20 | Recent D21–30 | **All 30d (90f)** | CTRL ΔCue/ΔPara | Calib ΔNLL | λ | Rb | Sec/Day |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `NO-SLEEP` | 1 | 20.0% / 30.0% | 43.3% / 40.0% | 20.0% / 23.3% | **27.8% / 31.1%** | +0.0 / +0.0 pp | +0.0897 | 0.00 | 0 | 0.00s |
| `SINGLE-BANK-HARD` | 1 | 56.7% / 53.3% | 46.7% / 46.7% | 23.3% / 36.7% | **42.2% / 45.6%** | -3.3 / -16.7 pp | -0.1933 | 0.00 | 11 | 16.24s |
| `SINGLE-BANK-DUAL` | 1 | 60.0% / 43.3% | 40.0% / 40.0% | 20.0% / 20.0% | **40.0% / 34.4%** | +0.0 / -13.3 pp | -0.6863 | 0.00 | 0 | 24.19s |
| **`ROUTED-BANKS-DUAL (Blind)`** | 6 | 53.3% / 40.0% | 33.3% / 46.7% | 20.0% / 23.3% | **35.6% / 36.7%** | -3.3 / -3.3 pp | -0.5770 | 0.46 | 1 | 23.15s |
| `ROUTED-BANKS-DUAL (Oracle)` | 6 | 56.7% / 46.7% | 30.0% / 40.0% | 16.7% / 16.7% | **34.4% / 34.4%** | -3.3 / -3.3 pp | -0.5770 | 0.46 | 1 | 23.15s |

## 2. Calibration NLL Trajectory (Day 0 → Day 30)

| Day | `SINGLE-BANK-HARD` | `SINGLE-BANK-DUAL` | `ROUTED-BANKS-DUAL` |
|---:|---:|---:|---:|
| 0 | 6.2327 | 6.2327 | 6.2327 |
| 5 | 5.1040 | 5.0253 | 5.2942 |
| 10 | 4.9916 | 4.9013 | 5.1859 |
| 15 | 5.1975 | 5.0045 | 6.4803 |
| 20 | 5.2477 | 5.1102 | 5.3617 |
| 25 | 5.1338 | 5.4554 | 5.3219 |
| 30 | 5.9497 | 5.4567 | 5.7515 |
