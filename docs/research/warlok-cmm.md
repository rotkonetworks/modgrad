# Continuous Memory Machines at 20–60 Hz: Warlok RL Findings & Ablations

*Empirical report — December 2026. Companion data in [`benchmarks/warlok_cmm/`](../../benchmarks/warlok_cmm/). Environment and trainers live in [`rotkonetworks/warlok`](https://github.com/rotkonetworks/warlok); all tested model, memory, regularization, optimizer, and bridge primitives live in this repository (`modgrad-ctm`, `modgrad-training`, `modgrad-mouth`). Play live in your browser against our strongest CMM (`v4_cmm/gen07`, 418 KB WASM): **[warlok.xyz/?boss=cmm](https://warlok.xyz/?boss=cmm)**.*

---

## Context: from `cmm-repro` to real-time RL

In November 2026, our pre-registered synthetic reproduction ([`docs/design/cmm-repro.md`](../design/cmm-repro.md)) found a split picture for `modgrad_ctm::cmm`:

- **Sort length-generalization (`n = 50`):** **PASS** — `CmmMemory` reached `74.9 ± 1.7%` vs `70.6 ± 3.1%` for plain CTM and `59.2 ± 1.1%` for `CTM-Ext.` (3 seeds).
- **Associative recall:** **FAIL** — `CmmMemory` matched the paper's `99.95%` bit accuracy, but our plain CTM also reached `99.93%` (`2.61e-3` vs `2.65e-3` BCE), leaving no CMM advantage at that synthetic scale.

In December 2026, we stress-tested the same `modgrad-ctm` CMM core in a harder domain: **`warlok-sim`**, a deterministic 240 Hz real-time multiplayer combat arena (`20–60 Hz` agent control, 3-round matches with an inter-round tech shop, sub-second cast/deflect/fake-cast/concussive-jump windows, compiled to browser WebAssembly with `111–418 KB` per-tensor `int8` `.wlcm8` weights).

This note records what worked, what failed, and what each result implies for `modgrad`'s SDK primitives.

---

## Measurement hygiene & caveats

Unlike the pre-registered tests in `docs/design/`, the Warlok RL work was **exploratory** (no pre-registered bars or predictions). Keep four caveats in view when reading the tables below:

1. **Single training seed per ablation arm.** Every arm in Suites 1–3 (`train/src/bin/ablate_cmm.rs`) ran under one shared initialization seed (`2026_5555`) and RNG seed (`2026_9999`), evaluated over `64 × 3 = 192` held-out FFA rounds against `3× Big160-v2` (plus `vsV1` and `vsHard`). At 192 rounds, binomial standard error around `20%` WR is `~2.9%` (`±5.7%` 95% CI). Small pairwise differences (`18.75%` vs `18.23%`) are inside eval noise; large separations (`23.44%` vs `5.21%–9.90%`, or `no_tailrl` `5.73%` vs `0.52%`) are well outside single-match noise, but **none of the ablation arms have 3-seed replication yet**. Do not treat single-seed margins as final SDK defaults without multi-seed confirmation.
2. **Exact arm counts.** Suite 1 has **13** arms, Suite 2 has **18** rows (`16` initial frontier arms + `2` appended later: `v4_shop_dream` and `v4_hier_div6_k2_fast2`, kept in `ablations_suite2_18arm.csv`), and Suite 3 has **8** GLM-5 / Kimi K3 arms compared against the `v4_shop_dream` control — **39** 16-iter arms total (referred to as 37 in the original Warlok paper before the 2 appended Suite 2 rows were counted separately), plus a 5-arm 4-iter local check (`ablations_local_k3_4iter.csv`).
3. **Short-horizon ablation inversion.** Comparing the 4-iter local check against the full 16-iter Suite 3 run proved that 4-iter RL winners (`v5_cmm_situ`, `v5_cmm_attnres`) can lose by `2×` once PPO runs to 16 iterations.
4. **Mouth bridge corpus diversity.** The frozen-LM bridge (`warlok_mouth` v2 `--pure-brain`) had `510` train / `90` held-out validation moments across 46 matches with `~3–4` hand-authored phrasing families per moment kind. Held-out counterfactual brain-swaps prove causal decoding of latent game state (`75.7%` pairwise on identical prompts), **not** open-ended linguistic generalization.

---

## Summary of findings (mapped to `modgrad` primitives)

| Finding | `modgrad` symbol / crate | Measured signal | Status / caveat |
|---|---|---|---|
| Removing `TailRL` from signed PPO GAE | `modgrad_training::rl_weights` | `vsBig160-v2`: `0.52% → 5.73%` (11×), `vsV1`: `1.04% → 18.75%` (18×) | Strong bug/mismatch fix; `TailRL` assumes positive weighted MLE |
| Explicit Matrix LTM beats `NoMemory` & linear delta recurrence | `modgrad_ctm::cmm::memory::CmmMemory` vs `NoMemory`, `delta::DeltaMemory` (`SimpleGDN`, `KDA`) | `v4_shop_dream` `23.44%` vs `KDA` `9.90%` vs `SimpleGDN` `6.25%`; in Suite 1 `cmm_unet4` `13.54%` vs `ctm_nomem_unet4` `3.12%` (`vsV1`) | 1 seed per arm; consistent across both Suite 1 and Suite 3 |
| Shop-phase dormant consolidation ("dreaming") | `modgrad_ctm::cmm::consolidation::{consolidate_reverse, SalienceBuffer}` | **#1 of 39 arms**: `23.44%` vs `Big160-v2`, `67.71%` vs `V1`, `45.83%` vs `Hard`, `0 µs` combat overhead | 1 seed in Suite 2; beats mid-combat `k=4` (`15.62%`, `4.3×` slower) |
| `SynapseUNET` depth scaling (`syn_depth = 1 → 4 → 6 → 8`) | `modgrad_ctm::cmm::ctm::Ctm` | At `d=128`: `8.85% → 14.06% → 19.79% → 11.46%` (`syn=6` peak, `+7.8%` R1→R3) | 1 seed; `d=96` prefers `syn=4` (`18.23%`) over `syn=6` (`11.46%`) |
| `TwoStage` NLM + `Distinct` pairing + `Learned` init | `CoreOptions { nlm: Nlm::TwoStage, pairing: Pairing::Distinct, init_state: InitState::Learned }` | `#1` Suite 1 `vsBig160-v2` (`6.25%`, `+1.6%` R1→R3) vs paper-faithful `SuperGluLn+Ordered+Zeros` (`0.52%`) | 1 seed; differs from synthetic `cmm-repro` defaults |
| Fixed-point `settle_penalty`, `LeJEPA SIGReg`, 200ms JEPA | `ctm::settle_penalty`, `lejepa::sigreg` | Dropping any one hurts: `no_settle` `0.00%`, `no_sigreg` `2.08%` (`0% vsHard`), `no_jepa` `-6.2%` R1→R3 | 1 seed per ablation |
| Zero-guardrail raw control (`v3`/`v4`) beats guardrailed bots | `CmmMemory` + raw polar cursor / autonomous shop | Swept ranks **1–17** of 55-model ladder (`+195` PL MMR over best guardrailed) and top **20** of 84-entrant ladder | Multi-generation self-play + `6,600`-round Plackett-Luce tournament |
| **Negative:** GLM-5 Per-Head Muon Split on PPO | `modgrad_training::optim` (Muon) | `5.21%` vs AdamW `23.44%` (`4.6×` slower); also hurt KDA (`9.90% → 5.73%`) | 1 seed; consistent across 2 arms (`v5_muon_split`, `v5_kda_muon`) |
| **Negative:** Kimi K3 `SiTU-GLU`, `AttnRes`, Gated Attn, QK-Norm | `cmm::attn_res`, `cmm::memory::CmmConfig` | `12.50%` / `8.85%` / `8.85%` / `8.85%` vs `23.44%` control at 16 iters (despite winning at 4 iters) | 1 seed; default `CmmConfig` keeps these opt-in |
| **Negative:** `Plain` residual on 2-block CMM | `CmmConfig { residual: Residual::Plain }` | `0.52%` (`0.00% vsHard`) vs zero-init `Residual::Gated` | Confirms `Residual::Gated` as default for RL |
| Frozen `SmolLM2-360M` bridge reading pure CMM state | `modgrad-mouth` (`GatedXAttn`, `tanh(α)` init 0) | `val_ON 0.6333` vs `val_MASK 3.7206` (`ΔNLL = +3.0873 nats`, `21.9×` ppl); counterfactual swap `75.7%` on identical prompts | GPU FD gradcheck `3.7e-6..5.5e-4`; zero-shot drops to `57.5%` after +5 RSI gens (basis drift) |

---

## 1. Controlled ablation suites (39 arms, `bkk07`, 96 Zen 4 cores)

All three suites ran in `warlok/train/src/bin/ablate_cmm.rs` under identical budget (`d = 128` unless specified, `5` bootstrap + `16` PPO iterations × `24` 3-round episodes, seed `2026_5555`, evaluated over `192` FFA rounds vs `3× Big160-v2`, plus `vsV1` and `vsHard`). Latency is eager CPU `µs/step`.

### Suite 1 — Core CMM / CTM & regularizer ablations (13 arms)

Raw CSV: [`benchmarks/warlok_cmm/ablations_suite1_13arm.csv`](../../benchmarks/warlok_cmm/ablations_suite1_13arm.csv).

| Rank | Arm | Params | µs/step | Boot CE | `vsBig160-v2` | R1→R3 Δ | `vsV1` | `vsHard` | Mechanism tested |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | `cmm_twostage` | 212K | 693.6 | 0.634 | **6.25%** | +1.6% | 20.83% | 16.67% | `Nlm::TwoStage(8)` + `Pairing::Distinct` + `InitState::Learned` |
| 2 | `graph_2blk` | 197K | 526.6 | 0.691 | **5.73%** | -1.6% | **29.17%** | **21.88%** | 2-block `Graph` (fast reflex + `CmmMemory` LTM, gated `mem→fast`) |
| 3 | `no_tailrl` | 193K | 687.6 | 0.731 | **5.73%** | -4.7% | 18.75% | 12.50% | Uniform PPO (removed `tailrl_weights` from signed GAE) |
| 4 | `cmm_cad1` | 193K | 1228.7 | 0.672 | 3.65% | +0.0% | 15.62% | 6.25% | Every-tick LTM update (`cadence = 1`, 2× latency) |
| 5 | `cmm_unet4` | 267K | 616.1 | **0.616** | 3.12% | **+3.1%** | 13.54% | 5.21% | `SynapseUNET` (`syn_depth = 4`, bottleneck `d→16→d`) |
| 6 | `no_jepa` | 193K | 612.9 | 0.731 | 3.12% | **-6.2%** | 9.38% | 5.21% | Dropped 200 ms forward JEPA predictor |
| 7 | `ctm_nomem` | 90K | 86.3 | 0.683 | 3.12% | +0.0% | 3.12% | 2.08% | `Ctm<NoMemory>` baseline |
| 8 | `no_sigreg` | 193K | 594.4 | 0.653 | 2.08% | -3.1% | 5.21% | 0.00% | Dropped `lejepa::sigreg` |
| 9 | `cmm_ml16` | 195K | 543.4 | 0.667 | 0.52% | +1.6% | 3.12% | 4.17% | 16 LTM slots (slot dilution without `no_tailrl`/`TwoStage`) |
| 10 | `ctm_nomem_unet4` | 165K | **79.1** | 0.639 | 0.52% | +0.0% | 3.12% | 6.25% | 2×2 control: `SynapseUNET` without `CmmMemory` |
| 11 | `cmm_blk2_plain` | 291K | 1264.1 | 0.637 | 0.52% | -1.6% | 2.08% | 0.00% | 2-block CMM with `Residual::Plain` |
| 12 | `baseline_cmm` | 193K | 625.2 | 0.731 | 0.52% | +0.0% | 1.04% | 2.08% | `SuperGluLn + Ordered + Zeros + syn=1 + TailRL` |
| 13 | `no_settle` | 193K | 664.3 | 0.731 | **0.00%** | +0.0% | 3.12% | 1.04% | Dropped `settle_penalty` |

**Takeaways from Suite 1:**
- **`no_tailrl` caught an algorithmic mismatch.** `TailRL` (`1/q(τ)` importance weighting) is derived for positive-only weighted MLE; multiplying zero-mean signed PPO GAE advantages by skewed tail weights damaged credit assignment (`0.52% → 5.73%` vs `Big160-v2`, `1.04% → 18.75%` vs `V1`).
- **2×2 interaction between `SynapseUNET` and `CmmMemory`:** Adding `syn_depth=4` to `Ctm<NoMemory>` kept `vsV1` flat at `3.12%`, whereas adding it to `CmmMemory` jumped `vsV1` from `1.04% → 13.54%` with `+3.1%` R1→R3 cross-round gain.
- **Regularizers matter for stability:** Dropping `settle_penalty` collapsed `vsBig160-v2` to `0.00%`; dropping `sigreg` collapsed `vsHard` to `0.00%`; dropping the 200 ms JEPA predictor flipped R1→R3 to `-6.2%`.

---

### Suite 2 — Stacking the winners, depth × inner ticks, hierarchical slow-brain, and shop-phase dreaming (18 arms)

All arms stack the Suite 1 winners (`no_tailrl` + `TwoStage(8)` + `Distinct` + `Learned` + `SIGReg` + `JEPA` + `settle_penalty`). Raw CSV: [`benchmarks/warlok_cmm/ablations_suite2_18arm.csv`](../../benchmarks/warlok_cmm/ablations_suite2_18arm.csv).

| Rank | Arm | Params | µs/step | Train s | Boot CE | `vsBig160-v2` | R1→R3 Δ | `vsV1` | `vsHard` | K/rd | Notes |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **1** | **`v4_shop_dream`** | 314.0K | 738.4 | 433.5 | 0.552 | **23.44%** | -1.6% | **67.71%** | **45.83%** | **0.615** | Dormant consolidation ticks during inter-round shop phase (`0 µs` combat cost) |
| 2 | `v4_syn6` | 314.0K | 676.2 | 435.9 | 0.552 | **19.79%** | **+7.8%** | 62.50% | 42.71% | 0.594 | `d=128`, `syn_depth=6` sweet spot |
| 3 | `v4_d160_syn8` | 494.5K | 1004.3 | 548.6 | **0.532** | 18.75% | -15.6% | 52.08% | 40.62% | 0.505 | Highest R1 (`29.7%`), heaviest model |
| 4 | **`v4_d96`** | **182.1K** | **509.7** | 408.5 | 0.598 | **18.23%** | -1.6% | 43.75% | 28.12% | 0.464 | Beats `v4_d160` (`16.67%`) at 44% of weights (`188 KB` `.wlcm8`) |
| 5 | `v4_d160` | 413.4K | 827.1 | 489.5 | 0.562 | 16.67% | +6.3% | 45.83% | 34.38% | 0.474 | `d=160`, `syn_depth=4` |
| 6 | `v4_k2` | 286.8K | 1294.0 | 608.5 | 0.573 | 15.62% | -1.6% | 32.29% | 32.29% | 0.531 | 2 inner CTM ticks/step (2× slower) |
| 7 | `v4_k4` | 286.8K | 2947.4 | 947.4 | 0.549 | 15.62% | -18.8% | 54.17% | 38.54% | 0.474 | 4 inner CTM ticks/step (4.3× slower, R1 overfit) |
| 8 | `v4_k2_cad1` | 286.8K | 2258.0 | 832.3 | 0.538 | 14.58% | -10.9% | 43.75% | 32.29% | 0.391 | Every-tick LTM + `k=2` |
| 9 | `v4_syn4` | 286.8K | 679.8 | 438.6 | 0.571 | 14.06% | +0.0% | 44.79% | 28.12% | 0.552 | `d=128`, `syn_depth=4` |
| 10 | `v4_hier_div8_k4` | 428.1K | 704.5 | 473.6 | 0.569 | 13.54% | **+7.8%** | 41.67% | 21.88% | 0.370 | Hierarchical slow-brain (`div=8`, `k=4`) |
| 11 | `v4_d96_k2` | 182.1K | 1022.4 | 490.7 | 0.561 | 11.98% | -4.7% | 44.79% | 28.12% | 0.427 | `d=96` + `k=2` drops from `18.23%` |
| 12 | `v4_syn8` | 340.4K | 757.0 | 475.8 | 0.572 | 11.46% | -6.2% | 36.46% | 33.33% | 0.401 | `syn_depth=8` over-compresses at `d=128` |
| 13 | `v4_hier_div6_k2_fast2` | 428.1K | 967.9 | 563.5 | 0.571 | 11.46% | -7.8% | 46.88% | 28.12% | 0.411 | Dual-speed hierarchical (`fast k=2`, `slow div=6`) |
| 14 | `v4_graph_k2` | 266.4K | 1362.0 | 616.9 | 0.536 | 11.46% | +3.1% | 39.58% | 34.38% | 0.505 | 2-block `Graph` + `k=2` |
| 15 | `v4_d96_syn6` | 198.2K | 538.9 | 388.0 | 0.579 | 11.46% | -1.6% | 43.75% | 30.21% | 0.401 | At `d=96`, `syn_depth=4` beats `syn_depth=6` |
| 16 | `v4_hier_div6_k2` | 428.1K | 514.1 | 436.9 | 0.592 | 9.38% | -3.1% | 31.25% | 30.21% | 0.359 | Hierarchical `div=6` (`fast k=1`) |
| 17 | `v4_syn1` | 212.0K | 673.2 | 435.2 | 0.618 | 8.85% | -4.7% | 34.38% | 26.04% | 0.380 | Shallow 1-layer synapse loses >2× vs `syn=6` |
| 18 | `v4_d160_syn6` | 454.4K | 769.9 | 512.9 | 0.547 | 4.69% | -1.6% | 44.79% | 29.17% | 0.370 | Single-seed PPO outlier (illustrates seed variance at 454K) |

**Takeaways from Suite 2:**
- **Extra thinking ticks belong in pauses, not mid-twitch.** Running `k=2` or `k=4` internal CTM ticks on every combat step cost `2×–4.3×` wall-clock compute and trailed `k=1` (`15.62%` vs `19.79%` for `v4_syn6`). Running differentiable reverse-replay consolidation (`modgrad_ctm::cmm::consolidation::consolidate_reverse`) *during the inter-round shop phase* (`v4_shop_dream`) gave **zero combat latency overhead** and reached the highest score of all 39 arms (`23.44%` vs `Big160-v2`, `67.71%` vs `V1`, `45.83%` vs `Hard`).
- **Synapse depth beats width up to `syn_depth=6` at `d=128`:** `8.85% (syn=1) → 14.06% (syn=4) → 19.79% (syn=6) → 11.46% (syn=8)`.
- **Compact `d=96` (`182K`, `188 KB` `.wlcm8`) punches above its weight:** `v4_d96` reached `18.23%` on 16-iter PPO and later placed `#6` overall in the 84-entrant ladder (`v5_d96_eff/gen00`).
- **Seed variance is real:** Look at row 18 (`v4_d160_syn6` at `4.69%` `vsBig160-v2` despite `44.79%` `vsV1` and `0.547` boot CE) — a reminder that single-seed 16-iter PPO runs can dip.

---

### Suite 3 — GLM-5 & Kimi K3 mechanisms in 300K-param real-time PPO (8 arms + control)

We implemented GLM-5 (`Muon` + Per-Head Muon Split, `SimpleGDN` linear delta recurrence, QK-Norm) and Kimi K3 (`KDA` lower-bounded channel decay `α = exp(-5·σ(-z))` + full-rank output gate, `SiTU-GLU`, `AttnRes`, Gated Attention) in `modgrad-ctm` and `modgrad-training`, all passing central finite-difference gradchecks, then tested them under the exact same 16-iter PPO harness against `v4_shop_dream`. Raw CSV: [`benchmarks/warlok_cmm/ablations_suite3_k3_glm5_16iter.csv`](../../benchmarks/warlok_cmm/ablations_suite3_k3_glm5_16iter.csv).

| Arm | Origin | Params | µs/step | Train s | Boot CE | `vsBig160-v2` | `vsV1` | `vsHard` | K/rd | Takeaway |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`v4_shop_dream`** *(control)* | CMM + AdamW | 314.0K | 738.4 | **433.5** | **0.552** | **23.44%** | **67.71%** | **45.83%** | **0.615** | Slot-based Matrix LTM + AdamW wins cleanly |
| `v5_cmm_situ` | Kimi K3 `SiTU-GLU` | 330.4K | 724.6 | 872.8 | 0.595 | 12.50% | 39.58% | 28.12% | 0.370 | Best K3 add-on; led at 4 iters, trailed at 16 |
| `v5_delta_kda` | Kimi K3 `KDA` | 315.2K | 445.1 | 617.4 | 0.592 | 9.90% | 38.54% | 26.04% | 0.406 | `+58%` relative over `SimpleGDN`, still < half of Matrix LTM |
| `v5_cmm_attnres` | Kimi K3 `AttnRes` | 314.7K | 414.0 | 940.2 | 0.582 | 8.85% | 40.62% | 25.00% | 0.292 | Strong R1 (`15.6%`) for `+768` params, trails overall |
| `v5_cmm_gate` | Kimi K3 Gated Attn | 330.4K | 551.5 | 892.7 | 0.589 | 8.85% | 33.33% | 21.88% | 0.365 | Helps early boot CE, noisier in PPO |
| `v5_qknorm` | QK-Norm in CMM | 314.0K | 635.2 | 816.2 | 0.563 | 8.85% | 41.67% | 28.12% | 0.318 | Removes learned sink/LTM salience magnitudes |
| `v5_delta_gdn` | GLM-5 `SimpleGDN` | 282.8K | **390.5** | 611.3 | 0.579 | 6.25% | 36.46% | 17.71% | 0.281 | Fast linear recurrence; weak multi-round recall |
| `v5_kda_muon` | KDA + Muon Split | 315.2K | 555.6 | 1828.6 | 0.570 | 5.73% | 28.12% | 28.12% | 0.286 | Muon hurt KDA (`9.90% → 5.73%`) at 3× wall-clock |
| `v5_muon_split` | GLM-5 Muon Split | 314.0K | 595.5 | 2013.7 | 0.572 | 5.21% | 34.38% | 25.00% | 0.286 | Underperformed AdamW (`4.5×` lower WR, `4.6×` slower) |

**Negative results & methodological lesson:**
1. **Explicit slot-based Matrix LTM (`CmmMemory`) beat linear delta recurrence (`DeltaMemory`) by >2×** (`23.44%` vs `9.90%` KDA / `6.25%` SimpleGDN), though KDA's bounded channel decay + output gate did beat `SimpleGDN` by `+58%` relative.
2. **AdamW decisively beat Per-Head Muon Split on noisy small-batch CPU PPO** across both tested architectures (`v4_shop_dream` and `KDA`), while running `3×–4.6×` faster.
3. **4-iter local checks inverted at 16 iters:** In [`benchmarks/warlok_cmm/ablations_local_k3_4iter.csv`](../../benchmarks/warlok_cmm/ablations_local_k3_4iter.csv) (4 PPO iters), `v5_cmm_situ` (`31.25%` `vsV1`, `20.83%` `vsHard`) and `v5_cmm_attnres` (`6.25%` `vsBig160-v2`) beat `v4_shop_dream` (`3.12%` `vsBig160-v2`, `12.50%` `vsV1`, `8.33%` `vsHard`). Running to 16 iters reversed the ranking (`23.44%` vs `12.50%` / `8.85%`). All K3/GLM-5 flags remain opt-in in `modgrad-ctm`.

---

## 2. Zero-guardrail self-play, two-timescale exploiters, 60 Hz rabbits & connected Plackett-Luce calibration

Full 84-entrant ladder: [`benchmarks/warlok_cmm/ladder_84entrant_plackett_luce.md`](../../benchmarks/warlok_cmm/ladder_84entrant_plackett_luce.md).

- **Removing action/shop/reward guardrails (`v3`/`v4`):** Replacing enemy-lock aim macros, dodge macros, hardcoded `META_BUILDS`, and parry reward shaping with a raw 360° polar cursor (`24 × 4` bins), raw 8-way + `STOP` movement, and a 20-logit autonomous neural shop let `v3` (`282 KB`) and `v4` (`418 KB`) sweep every top spot. In the earlier 55-model Swiss tournament (`4,200` rounds, `HardBot-0.85 = 1150`), zero-guardrail CMMs took **ranks 1–17** (`+195` PL MMR above the best guardrailed CMM).
- **AlphaStar Exploiters exposed a 111 KB capacity wall and enabled two-timescale adaptation:** Against our `d=96` guardrailed `2214` champion, an Exploiter immediately discovered `AcidFrostControl` (`29.2%` FFA WR); defending against both mirrors and Exploiters hit destructive interference at `107K` params (`d=96`), motivating `d=160` (`262K–418K`). *(Bug caught along the way: cloning weights into an Exploiter with a fresh random `N_SYNC` pairing gave `0.0%` WR until we shared the exact `Arc<Ctm<CmmMemory>>` pairing topology.)* Once Champions ran `--shop-dream`, frozen Champions adapted in-context via Matrix LTM between Rounds 1 and 3, forcing Exploiters to find structural multi-round counters.
- **60 Hz "Off-The-Leash" Rabbit broke the 30 Hz monoculture:** Teacher-bootstrapped 30 Hz runs locked onto `Steel Grille + Rig Drop` in `98.9%` (`d=128`) and `84.3%` (`d=96`) of iterations. A from-scratch 60 Hz run (`--cadence 1 --pure-outcome --boot-iters 0`, zero teacher, zero reward shaping) explored diverse builds and climbed organically from `-283 → +527` True MMR across 7 promotions in 2 hours.
- **Fixing disconnected-anchor Elo inflation:** In earlier 55-model ladders, `HumanBot-400` won `0.0%` of rounds, leaving its MLE rating poorly connected and inflating top MMR by `~+380` points. Including the 12 organic 60 Hz Rabbit rookies bridged the skill gap so `HumanBot-200/400/600` won `7.1%–9.6%` of rounds across **6,600 FFA rounds (84 entrants, anchored at `HumanBot-400 = 400`)**:

| Rank | Model | Arch | Size | Hz | True MMR | WR% | K/rd | Parries/rd |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | `v4_cmm/gen07_elo2718` | `CMMv4 d=160 u4` | 418 KB | 30 | **1329** | 49.5% | 1.20 | 15.51 |
| 2 | `v5_syn6/gen00_elo2384` | `CMMv4 d=128 u6` | 324 KB | 30 | **1306** | 49.0% | 1.10 | 13.59 |
| 6 | `v5_d96_eff/gen00_elo2411` | `CMMv4 d=96 u4` | **188 KB** | 30 | **1276** | 42.8% | 1.04 | 15.63 |
| 13 | `v5_shop_dream/gen00_elo2448` | `CMMv4 d=128 u6` | 324 KB | 30 | **1259** | 40.0% | 0.99 | 15.29 |
| 31 | `big160_3k/gen01_elo2213` *(best guardrailed)* | `CMM d=160 m=8/8` | 263 KB | 20 | **1196** | 30.0% | 1.04 | 12.65 |
| 58 | `HardBot-0.85` | Scripted | 0 KB | 60 | **957** | 19.5% | 0.76 | 1.28 |
| 66 | `V1-Apex` | `MLP-64` | 11 KB | 30 | **840** | 15.2% | 0.63 | 0.08 |
| 71 | `v6_rabbit_60hz/gen07_elo2886` | `CMMv4 d=96 u4` | 188 KB | 60 | **527** | 10.1% | 0.21 | 1.95 |
| 75 | `HumanBot-400` *(anchor)* | `v1-Human` | 11 KB | 30 | **400** | 7.1% | 0.22 | 0.05 |

Play directly against the top five zero-guardrail champions (`v4_cmm/gen07` through `gen02`, `418 KB` `.wlcm8` running in browser WASM) at **[warlok.xyz/?boss=cmm](https://warlok.xyz/?boss=cmm)**.

---

## 3. Reading a 111 KB CMM brain from a frozen 360M LLM (`modgrad-mouth`)

Building on Queen (Bhaskar et al., 2026) and Flamingo (Alayrac et al., 2022), we attached `4` trainable `GatedXAttn` blocks (`4.34M` params, `17.35 MB`, `tanh(α)` initialized at `α = 0` with non-zero output projection so `∂L/∂α ≠ 0` at step 0 while remaining bit-identical to the frozen LM at init) before layers `[24, 26, 28, 30]` of frozen `SmolLM2-360M-Instruct` (`dim = 960`, AMD RX 7600M XT ROCm).

- **On-device gradient audit (`bridge_tiny`):** `alpha_zero_is_bit_identical` passed; directional finite-difference check across all `GatedXAttn` parameters passed with relative error `3.7×10⁻⁶ .. 5.5×10⁻⁴`.
- **Leak audit (`v1 → v2 --pure-brain`):** `v1` achieved `ΔNLL = +3.117 nats`, but a line-by-line audit of `WarlokBrain::capture()` caught a shortcut: token 15 included `affect[40 + ev_tag] = 2.0` (event-classifier one-hot) and 40 slices of raw `obs`. We deleted both. In `v2 --pure-brain`, the 16 `96-d` `MemTokens` contain **only internal CMM state**: `st.z` (1), `st.stm[0..6]` (6), persistent Matrix LTM `st.b[0..6]` (6), neural sync `α_k / √(|β_k| + 10⁻⁴)` (2), and scaled policy logits + `V(s)` + `ΔV` (1). Prompts for Banter/Coach/Balance are byte-for-byte identical across events.

### Held-out validation curve (`v2 --pure-brain`, 510 train / 90 held-out val across 46 matches)

| Epoch | Train NLL | `val_ON` | `val_MASK` | `ΔNLL` | Perplexity ratio `exp(Δ)` | `tanh(α)` gates |
|---:|---:|---:|---:|---:|---:|---|
| 0 | — | 6.0368 | 6.0363 | -0.0005 | 1.00× | `[0.000, 0.000, 0.000, 0.000]` |
| 1 | 4.2484 | 3.8476 | 4.0913 | +0.2436 | 1.28× | `[0.604, 0.649, 0.658, 0.643]` |
| 3 | 0.7597 | 1.2051 | 3.5311 | +2.3261 | 10.24× | `[0.765, 0.782, 0.848, 0.805]` |
| **6** | **0.1932** | **0.6333** | **3.7206** | **+3.0873** | **21.92×** | `[0.806, 0.808, 0.874, 0.837]` |

### Counterfactual brain-swap & cross-generation basis drift

Zero-masking mixes *domain conditioning* (any non-zero CMM token tells the LM to output Warlok prose) with *causal moment decoding* (reading which event actually happened). Comparing **Matched Brain** vs **Swapped-Event Brain** (`kind_j ≠ kind_i`, non-zero) vs **Zero-Masked Brain** across `360` held-out pairs (`304` on identical prompts):

| Evaluation target | Matched NLL (`ppl`) | Swapped NLL (`ppl`) | Zero-Masked NLL (`ppl`) | `Δ_swap` (`ppl` ratio) | `Δ_mask` (`ppl` ratio) | Pairwise swap acc |
|---|---:|---:|---:|---:|---:|---:|
| Same CMM, unseen matches (360 pairs) | **0.6333** (`1.88`) | 0.8220 (`2.28`) | 3.7206 (`41.29`) | `+0.1887` (`1.21×`) | `+3.0873` (`21.92×`) | **75.6%** (`272/360`) |
| Same CMM, identical prompts (304 pairs) | **0.7026** (`2.02`) | 0.8836 (`2.42`) | 3.7657 (`43.19`) | `+0.1810` (`1.20×`) | `+3.0631` (`21.39×`) | **75.7%** (`230/304`) |
| Zero-shot `2237 LavaDemon` (+5 RSI gens, 360 pairs) | **1.7834** (`5.95`) | 2.0918 (`8.10`) | 3.5985 (`36.54`) | `+0.3084` (`1.36×`) | `+1.8150` (`6.14×`) | **57.5%** (`207/360`) |

Two findings from the swap test:
1. On identical prompts, `~2.88 nats` of `Δ_mask` is domain conditioning (`ppl 43.2 → 2.42`), and **`+0.181 nats` (`1.20×` ppl) / `75.7%` pairwise accuracy** (`>9σ` above 50%) is causal moment-specific state decoding from the 16 CMM vectors.
2. **Self-play rotates the brain's latent basis:** 5 RSI generations later, zero-shot transfer still beats masked by `6.14×` (`57.5%` swap acc), but absolute NLL degrades (`0.63 → 1.78`). Maintaining a stable Mouth across evolving RL checkpoints requires either latent basis stabilization (`lejepa::sigreg`) or multi-generation Hall-of-Fame bridge training.

---

## 4. Open work for `modgrad`

1. **Multi-seed confirmation (≥3 seeds):** Re-run the top Suite 2/3 contrasts (`v4_shop_dream` vs `v4_syn6` vs `v5_delta_kda` vs `v5_muon_split`) across ≥3 training seeds before changing `modgrad-ctm` defaults.
2. **Why `TwoStage` + `Learned` beat `SuperGluLn` + `Zeros` in RL:** In `cmm-repro.md` (supervised recall/sort), paper-faithful `SuperGluLn + Ordered + Zeros` matched the CMM paper; in Warlok PPO (Suite 1), `TwoStage + Distinct + Learned` won by `12×` (`6.25%` vs `0.52%`). Separating whether that gap comes from RL credit assignment vs the `syn_bias_uniform` / `TailRL` interaction is untested.
3. **Open-vocabulary Mouth corpus (`v3`):** Retrain `modgrad-mouth` on 5,000–10,000 paraphrased + real human chat pairs across multiple Hall-of-Fame generations to test open-ended generalization and cross-generation stability.
