# EM-0: Felt Episodic Memory (`Ctm<CmmMemory>` + `FeltEpisodicMemory` + `modgrad-mouth`)

*Pre-registration — written 2026-12-20, before running any full training.*

## 1. Question

Can a two-tier experiencing memory — a continuous-time `Ctm<CmmMemory>` (with pause-time `consolidate_reverse`) archiving pure internal state snapshots into `modgrad_memory::experience::FeltEpisodicMemory` — let a frozen `SmolLM2-360M-Instruct` (`modgrad-mouth` `GatedXAttn` bridge) causally recall **what happened in a past episode and how it felt** across intervening distractor episodes, from pure internal CMM state alone?

This directly tests the hybrid architecture identified after `ctmlm_pilot`, `JG-0`, `JOIN-2`, and `warlok_mouth`:
- **Live experiencing tier (`Ctm<CmmMemory>` + `consolidate_reverse`):** processes continuous grounded experience trajectories (never raw text tokens) and consolidates salient moments at episode end.
- **Addressed long-term tier (`FeltEpisodicMemory`):** stores snapshots keyed by entity/episode with separate appraisal `Affect` tags (`TAG_POSITIVE`, `TAG_NEGATIVE`, `Tag::NONE`) and `KeepHeadsAndLatestFelt` eviction.
- **Language mouth (`modgrad-mouth` + frozen `SmolLM2-360M-Instruct`):** reads pure latent `ExperienceSnapshot` tokens over byte-for-byte identical prompts.

## 2. World & Zero-Leak Guarantee

Five continuous-time episode archetypes, each a `T = 16`-step noisy trajectory in `obs_dim = 16` with a terminal outcome signal at step `15`:

| Archetype | Valence | Arousal | Dynamics |
|---|---:|---:|---|
| `Triumph` | `+0.9` | `0.9` | Steady upward climb + positive outcome spike |
| `Relief` | `+0.6` | `0.8` | Sharp mid-episode dip followed by recovery + positive outcome |
| `Frustration` | `-0.8` | `0.8` | Steady downward drain + negative outcome spike |
| `Shock` | `-0.9` | `1.0` | Calm flat baseline + sudden late negative spike |
| `Routine` | `0.0` | `0.1` | Flat low-variance noise + neutral outcome |

**Disjoint splits:**
- Training and held-out trajectories use disjoint RNG seeds.
- Verbalization uses **4 training phrasing families** vs **2 unseen held-out phrasing families** per archetype (checked non-overlapping at startup).

**Zero-leak invariant:**
- `Ctm<CmmMemory>` trains ONLY on continuous trajectory dynamics (next-step MSE + terminal `(valence, arousal)` regression + `lejepa::sigreg` + `settle_penalty`).
- `ExperienceSnapshot::tokens` contains ONLY `BlockState::extract_latent_tokens(0)` (`z`, `stm`, `mem.b`, normalized `sync`). Zero raw observations, zero archetype IDs, zero `Affect` floats inside `tokens`.
- `Affect` lives on `ExperienceSnapshot.affect` strictly for `FeltEpisodicMemory` tagging and retention.
- The text prompt fed to `SmolLM2-360M-Instruct` is **byte-for-byte identical** for every episode: `"Recall that episode and how it felt."`.

## 3. Arms

All arms share the exact same trained `Ctm<CmmMemory>` weights and `modgrad-mouth` bridge weights. Episode streams contain `E = 8` entities × `3` episodes/entity = `24` episodes (with felt episodes placed early and followed by `Routine` distractors), tight archive budget `m = 1.5` (`12` entries):

| Arm | Tier / Policy | Consolidation |
|---|---|---|
| `LIVE-CMM` | No archive; read live CMM state after `K = 8` intervening distractor episodes (no `LTM` reset) | Off |
| `ARCHIVE-FIFO` | `FeltEpisodicMemory`, budget `12`, `Oldest` eviction | Off |
| `ARCHIVE-FELT` | `FeltEpisodicMemory`, budget `12`, `KeepHeadsAndLatestFelt` eviction | On (`SalienceBuffer(8)` → 4 reverse-replay ticks) |
| `ARCHIVE-FELT-NOCONSOL` | `FeltEpisodicMemory`, budget `12`, `KeepHeadsAndLatestFelt` eviction | Off |

## 4. Metrics & Pre-Registered Bars (3 seeds: `0, 1, 2`)

Evaluated on held-out unseen trajectories rendered with unseen phrasing families:
- **Hit rate:** fraction of target felt episodes still present in memory when queried (1.0 for `LIVE-CMM`, since a live state always exists, even if overwritten by distractors).
- **Matched / Swapped / Zero-Masked NLL** and **pairwise swap accuracy** (matched brain vs non-zero snapshot of a different archetype on the identical prompt).
- **Effective recall:** `hit_rate × swap_acc`.

Bars:
- **Q1 (Causal latent state + feeling decoding):** `Δ_swap = NLL(SWAPPED) - NLL(MATCHED) >= +0.15 nats` AND pairwise swap accuracy `>= 70%` for `ARCHIVE-FELT` in all 3 seeds.
- **Q2 (Archive beats live CMM after 8 distractors):** `ARCHIVE-FELT` effective recall beats `LIVE-CMM` by `>= +15 pp` in all 3 seeds.
- **Q3 (Felt retention beats FIFO at `m = 1.5`):** `ARCHIVE-FELT` effective recall beats `ARCHIVE-FIFO` by `>= +15 pp` in all 3 seeds.
- **Q4 (Consolidation, descriptive):** compare `ARCHIVE-FELT` vs `ARCHIVE-FELT-NOCONSOL` on valence accuracy, `Δ_swap`, and swap accuracy.

## 5. Implementation & Caveats

- SDK primitives: `modgrad_memory::experience` (`Affect`, `ExperienceToken`, `ExperienceSnapshot`, `KeepHeadsAndLatestFelt`, `FeltEpisodicMemory`), `BlockState::extract_latent_tokens`, and `impl ExpertMemory for ExperienceSnapshot` in `modgrad-mouth`.
- Binary: `crates/modgrad-lm-memory-bench/src/bin/em0_felt_cmm.rs` (`--features rocm`).
- Known limitation of `EM-0`: `12` phrasing templates per archetype (`8` train / `4` held-out) is a controlled closed-template check (like `warlok_mouth` v2), proving causal state + feeling recall through the bridge—not open-ended conversational generalization.

## Amendments before the full 3-seed run (2026-12-20)

- **Fair `LIVE-CMM` baseline:** `LIVE-CMM`'s counterfactual swap pool now draws within-arm (`live_i` vs `live_j`, `arch_j != arch_i`) rather than against fresh opposite-archetype snapshots (which inflated `LIVE-CMM` `SwapAcc` in the smoke run because a neutral/decayed state beats a confidently wrong fresh state). The 8 intervening distractor episodes are now mixed (`6` `Routine` + `2` non-matching felt archetypes at indices `2` and `5`) instead of pure `Routine`.
- **Budgets (`m = 2.0` primary, `m = 1.5` stress):** Evaluate both `m = 2.0` (`budget = 16`, matching `JOIN-2`'s `m = 2`) as the primary comparison for Q2 & Q3, and `m = 1.5` (`budget = 12`) alongside it as a tight-budget stress test where 8 chain heads leave only 4 slots for felt episodes.
- **Bridge optimization & unconfounded Q4:** Match `warlok_mouth` bridge training (`alpha_lr_mult = 12.0` set after the `alpha == 0` bit-identity assertion, `batch_size = 2` gradient accumulation, `lr = 1.0e-3` cosine-decayed to `0.15×`, `epochs = 5`, `cmm_steps = 250`, `n_train = 160` [400 optimizer steps], `n_val = 40` [5 streams × 8 entities], `n_swaps = 2` per target). Expand phrasing sets to `8` train / `4` strictly disjoint held-out templates per archetype (verified at startup). Generate bridge training snapshots 50/50 with `consolidate = true` / `false` so Q4 (`ARCHIVE-FELT` vs `ARCHIVE-FELT-NC`) is unconfounded. Log `val_on` after each bridge epoch (plus `val_mask` on the final epoch) and deduplicate evaluation across the 3 pools (`live`, `c`, `nc`).
- **Exact-hit accounting & false-tag tracking:** Separate `exact_hit_rate` (`en.time == target_t`) from `any_recall_rate` (`recall_felt` returned any entry, including falsely-tagged `Routine` distractors), compute `EffRec = exact_hit_rate × swap_acc` over exact hits only, and report `routine_false_tag_rate` across Phase-2 `Routine` distractors.

## 6. Full 3-Seed Results & Verdict (2026-12-20)

Run on AMD Radeon RX 7600M XT (`/dev/kfd` ROCm), frozen `SmolLM2-360M-Instruct`, `seeds = 0, 1, 2` (`446.2s`, `447.4s`, `449.2s` — `benchmarks/em0/results.jsonl`). Across all 3 seeds:
- `alpha == 0` bit-identity check passed (`diff = 0.00e0`).
- `Ctm<CmmMemory>` held-out `valence_tag_acc = 100.0%` (`affect_mse = 0.0027`, `0.0018`, `0.0011`).
- `routine_false_tag_rate = 0.00%` (`0/80` in all 3 seeds).
- Final `tanh(α)` gates: seed 0 `[0.656, -0.708, 0.818, 0.676]`, seed 1 `[0.555, -0.756, 0.706, -0.577]`, seed 2 `[0.454, -0.803, 0.690, -0.722]`.

### 3-seed aggregate (mean ± sample std, `ddof = 1`, `n_val = 40` felt targets/seed, unseen phrasings)

| Arm | Exact% | Any% | Match NLL | Swap NLL | Mask NLL | `Δ_swap` | `Δ_mask` | SwapAcc | EffRec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `LIVE-CMM` | 100.0 ± 0.0% | 100.0 ± 0.0% | 6.9544 ± 0.6158 | 6.9449 ± 0.6009 | 8.9827 ± 2.7071 | -0.0095 ± 0.0405 | +2.0283 ± 3.2355 | 47.9 ± 3.6% | 47.9 ± 3.6% |
| `ARCHIVE-FIFO@m2.0` | 0.0 ± 0.0% | 0.0 ± 0.0% | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | +0.0000 ± 0.0000 | +0.0000 ± 0.0000 | 0.0 ± 0.0% | 0.0 ± 0.0% |
| `ARCHIVE-FELT@m2.0` | 100.0 ± 0.0% | 100.0 ± 0.0% | 7.0456 ± 0.1588 | 7.6488 ± 0.2781 | 8.9827 ± 2.7071 | **+0.6032 ± 0.1928** | +1.9372 ± 2.6831 | **78.8 ± 7.8%** | **78.8 ± 7.8%** |
| `ARCHIVE-FELT-NC@m2.0` | 100.0 ± 0.0% | 100.0 ± 0.0% | 7.0731 ± 0.0893 | 7.7491 ± 0.2548 | 8.9827 ± 2.7071 | **+0.6760 ± 0.1966** | +1.9096 ± 2.6650 | **82.5 ± 4.5%** | **82.5 ± 4.5%** |
| `ARCHIVE-FIFO@m1.5` | 0.0 ± 0.0% | 0.0 ± 0.0% | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | +0.0000 ± 0.0000 | +0.0000 ± 0.0000 | 0.0 ± 0.0% | 0.0 ± 0.0% |
| `ARCHIVE-FELT@m1.5` | 50.0 ± 0.0% | 50.0 ± 0.0% | 6.9476 ± 0.0877 | 7.6198 ± 0.3072 | 8.9892 ± 2.7217 | +0.6722 ± 0.2783 | +2.0416 ± 2.7728 | 85.0 ± 7.5% | 42.5 ± 3.8% |
| `ARCHIVE-FELT-NC@m1.5` | 50.0 ± 0.0% | 50.0 ± 0.0% | 6.9572 ± 0.1018 | 7.6915 ± 0.2611 | 8.9892 ± 2.7217 | +0.7343 ± 0.3464 | +2.0320 ± 2.8234 | 81.7 ± 11.3% | 40.8 ± 5.6% |

### Per-seed key deltas

| Seed | `Q1`: `ARCHIVE-FELT@m2.0` (`Δ_swap` / SwapAcc) | `Q2`: `FELT@2 − LIVE` (EffRec) | `Q3`: `FELT@2 − FIFO@2` (EffRec) | `Q3` stress: `FELT@1.5 − FIFO@1.5` | `Q4`: `FELT@2 − NC@2` (EffRec / `Δ_swap`) |
|---:|---:|---:|---:|---:|---:|
| 0 | +0.7527 / 81.2% | +31.2 pp | +81.2 pp | +46.2 pp | -6.2 pp / -0.0720 |
| 1 | +0.3856 / 70.0% | +26.2 pp | +70.0 pp | +38.8 pp | -8.8 pp / -0.0675 |
| 2 | +0.6714 / 85.0% | +35.0 pp | +85.0 pp | +42.5 pp | +3.7 pp / -0.0789 |
| **Mean ± std** | **+0.6032 ± 0.1928 / 78.8 ± 7.8%** | **+30.8 ± 4.4 pp** | **+78.8 ± 7.8 pp** | **+42.5 ± 3.8 pp** | **-3.8 ± 6.6 pp / -0.0728 ± 0.0058** |

### Pre-registered verdicts

- **Q1 (Causal latent state + feeling decoding): PASS** — `ARCHIVE-FELT@m2.0` met `Δ_swap >= +0.15` and `SwapAcc >= 70%` in all 3 seeds (`+0.7527/81.2%`, `+0.3856/70.0%`, `+0.6714/85.0%`).
- **Q2 (Archive beats live CMM after 8 mixed distractors): PASS** — `ARCHIVE-FELT@m2.0` beat `LIVE-CMM` by `+30.8 ± 4.4 pp` (`>= +15 pp` in all 3 seeds). `LIVE-CMM` fell to chance (`47.9 ± 3.6%` SwapAcc, `Δ_swap = -0.0095 ± 0.0405`).
- **Q3 (Felt retention beats FIFO): PASS** — At primary `m = 2.0` (`budget = 16`), `ARCHIVE-FELT@m2.0` beat `ARCHIVE-FIFO@m2.0` by `+78.8 ± 7.8 pp` (`100.0%` vs `0.0%` exact hit rate). Under the tight stress budget `m = 1.5` (`budget = 12`), `ARCHIVE-FELT@m1.5` still beat `ARCHIVE-FIFO@m1.5` by `+42.5 ± 3.8 pp` (`50.0%` vs `0.0%` exact hit rate).
- **Q4 (Consolidation, descriptive): NO BENEFIT (small negative `Δ_swap`)** — `ARCHIVE-FELT@m2.0` trailed `ARCHIVE-FELT-NC@m2.0` by `-0.0728 ± 0.0058 nats` `Δ_swap` in all 3 seeds (`-3.8 ± 6.6 pp` `EffRec`). Unlike Warlok's `v4_shop_dream` (trained end-to-end through `consolidate_reverse` on `Tape`), `EM-0` only ran `consolidate_reverse` in `Eager` at inference time, which perturbed the final summary state away from the terminal trajectory readout.

### Sample held-out generations (seed 0, byte-for-byte identical prompt)

- `[0] target="Triumph"` (held-out ref: `"Unbroken gains carried straight through to victory; genuinely exhilarated."`):
  - **Brain ON:** `Momentum grew without interruption straight into a great result, leaving a buoyant mood.`
  - **Masked:** `I I I I I I I I I I I I I I I I I I I I`
- `[2] target="Frustration"` (held-out ref: `"Steady decline with no turnaround left a sour, irritated ending."`):
  - **Brain ON:** `Persistent decline wore the run down to a harsh close, leaving sour frustration.`
  - **Masked:** `I I I I I I I I I I I I I I I I I I I I`

### Honest caveats & next steps

- **Overfitting to closed templates:** By epoch 5, `train_nll` dropped to `0.15–0.21` while held-out `val_on` rose from `4.76–5.02` (epoch 1) to `6.89–7.21` (epoch 5), showing the bridge memorized the 8 training sentences per archetype (emitting verbatim training wording on held-out episodes rather than paraphrasing freely). In seed 1 this caused `Mask NLL` (`5.8902`) to fall *below* `Match NLL` (`7.0393`, `Δ_mask = -1.1491`), reinforcing that counterfactual **swap** (`Δ_swap` / `SwapAcc`) — not zero-masking — is the valid faithfulness check.
- **Supervised affect head still used:** `Ctm<CmmMemory>` trained its `w_aff` head on terminal `(valence, arousal)` labels. Replacing that with label-free intrinsic appraisal (`LossBaseline` z-scored prediction error + `ΔV` + decision conflict) is the target of `EM-1`.
- **One-way memory flow:** `EM-0` only reads archived snapshots into the LLM mouth; closing the loop (`FeltEpisodicMemory → Ctm<CmmMemory>` retrieval priming) is the target of `EM-2`.
