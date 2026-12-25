# EM-5: Real-LLM Human-Like Episodic Memory & 3-Day Sleep Amnesia Cure

- Model: `HuggingFaceTB/SmolLM2-360M-Instruct` (`BF16`, `d=960`, read layer `L=22`, latent match `LATENT=27`, `heads=[9, 12, 14, 4]`, bank `M=64`)
- Backend: `ROCm / hipBLAS (GPU)`
- Setup: `EP_CAP=14` across `24` novel facts (`8/day × 3 days`) + `12` untrained control facts; `180` steps/day × `8` batch; `3` seeds
- Runtime: `4468.5s`

## Part 1: Waking Human-Like Episodic Memory & Real-LLM Causal Swap

| Test | Result |
|---|---:|
| Retroactive retention (`boost_window` vs FIFO, `cap=8` + 10 distractors) | **4/4** vs 0/4 |
| Single-episode reconsolidation (`reappraise`) | `true` (others bit-identical: `true`) |
| Real-LLM 4-way `NO-RECALL` | 33.3% |
| Real-LLM 4-way `TRUE-RECALL` | **75.0%** |
| Real-LLM 4-way `SWAP-RECALL` | 50.0% |
| `TRUE - SWAP` | **+25.0 pp** |
| Prediction flip rate (`TRUE` vs `SWAP`) | 25.0% |

## Part 2: 3-Day Tight-Cap Sleep Amnesia Cure (**`EpisodeStore` DELETED Before Eval**)

- Text-in-context oracle (all 24 paraphrases): `70.8%`
- No-memory base: `D1 cue=50.0% para=37.5% | ALL cue=41.7% para=37.5% | CTRL cue=8.3% para=25.0% | calib_NLL=4.1047`

| Arm (`store` deleted, `recalled=None`) | D1 Cue | D1 Para | All-3d Cue | All-3d Para | CTRL ΔCue | CTRL ΔPara | Calib ΔNLL | Rb |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `NO-SLEEP` | 37.5% ± 0.0 | 37.5% ± 0.0 | 37.5% ± 0.0 | 37.5% ± 0.0 | +0.0 pp | +0.0 pp | -0.0131 ± 0.0107 | 0 |
| `NAIVE-SLEEP` | 33.3% ± 7.2 | 50.0% ± 0.0 | 55.6% ± 4.8 | 34.7% ± 4.8 | +13.9 pp | -8.3 pp | +1.1303 ± 0.1145 | 0 |
| `SLEEP+UNI-REPLAY` | 45.8% ± 19.1 | 37.5% ± 12.5 | 58.3% ± 8.3 | 30.6% ± 2.4 | +13.9 pp | +0.0 pp | -0.0174 ± 0.0184 | 0 |
| `BIO-EVOLVED-SLEEP` | 83.3% ± 7.2 | 54.2% ± 7.2 | 58.3% ± 4.2 | 37.5% ± 0.0 | +0.0 pp | -11.1 pp | -0.0244 ± 0.0216 | 0 |
