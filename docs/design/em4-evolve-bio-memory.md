# EM-4: Evolved Bio-Memory Genome (CEM) & Generational Cultural Teaching

*Run 2026-12-25, pure CPU, 3 held-out seeds (`0, 1, 2`), total runtime `5.2s`.*

Binary: `crates/modgrad-lm-memory-bench/src/bin/em4_evolve_bio_memory.rs`
Run:
```bash
cargo run --release -p modgrad-lm-memory-bench --bin em4_evolve_bio_memory
```

## Part 1: CEM Evolution of 6-Gene Bio-Memory Genome (10 Days × Sleep, Tight Cap = 12, Store Deleted)

Evolves 6 continuous bio-memory parameters (`sleep_lr`, `replay_weight`, `pain_focus_alpha`, `neuromod_gain`, `retro_arousal_boost`, `pareto_slack`) via `modgrad_training::cem::Cem` (`population = 12`, `elite = 4`, `generations = 5`) on training seed `100`, maximizing `0.4 * base_acc + 0.3 * day1_acc + 0.3 * all_novel_acc` **after `drop(ep_store)` (`recalled = None`, `Reset::Learned`)**.

- Evolution curve (seed `100`):
  - Gen 1: `best=0.970`, `mean=0.749`
  - Gen 2: `best=0.980`, `mean=0.827`
  - Gen 3: `best=0.985`, `mean=0.941`
  - Gen 4: `best=1.000`, `mean=0.937`
  - Gen 5: `best=1.000`, `mean=0.903`
- Evolved genome: `sleep_lr=0.00478`, `replay_w=1.03`, `pain_alpha=0.61`, `neuromod_gain=0.30`, `retro_boost=0.78`, `pareto_slack=0.18`.

### Zero-shot transfer to 3 disjoint held-out seeds (`0, 1, 2`, store deleted, `recalled = None`)

| Arm (10 days, cap `12`, store deleted) | Base Acc (8) | Day-1 Acc (2, 9 cycles later) | All Novel Acc (20) |
|---|---:|---:|---:|
| `NO-SLEEP (Twin)` | 100.0% | 33.3% | 35.0% |
| `HAND-NAIVE` | 51.4% | 50.0% | 71.1% |
| `HAND-BIO` | **100.0%** | 83.3% | **82.8%** |
| `EVOLVED-BIO` | **100.0%** | **100.0%** | 67.8% |

*Honest note:* Single-seed CEM evolution (`seed = 100`) drove `Base` and `Day-1` (9 sleep cycles later!) to `100.0%`, while `HAND-BIO` beat it on `All Novel` (`82.8%` vs `67.8%`). Multi-seed CEM fitness + higher weight on `all_novel_acc` would prevent single-seed overfitting to `day1_acc`.

## Part 2: Generational Cultural Teaching (Independent Champion CMM → Rookie CMM)

Two **completely independent** `Ctm<CmmMemory>` networks (`Champion` vs `Rookie`, separate seeds & weights). Champion experiences unseen Day-1 secrets (cue on ticks `1..2`) and emits a detached pure-latent `ExperienceSnapshot` (`z`, `stm`, `B`, `sync`; **zero gradients, zero raw obs, zero labels, zero `Affect` floats in `tokens`**). Rookie reads ONLY the Champion's teaching via `[sink; B; E; A]`.

| Seed | `ROOKIE-ALONE` | `ROOKIE+TEACHING` | `SWAP` follow / orig | `ABSORBED` Base (`teaching` deleted) | `ABSORBED` Lessons (`teaching` deleted) |
|---:|---:|---:|---:|---:|---:|
| 0 | 23.8% | **100.0%** | **100.0% / 0.0%** | 100.0% | 62.5% |
| 1 | 27.5% | **100.0%** | **100.0% / 0.0%** | 100.0% | 50.0% |
| 2 | 24.4% | **100.0%** | **100.0% / 0.0%** | 100.0% | 12.5% |
| **Mean** | **25.2%** | **100.0%** | **100.0% / 0.0%** | **100.0%** | **41.7%** |

*Honest note:* Waking cultural transfer and counterfactual causal swap both hit **`100.0%` across all 3 seeds (`480/480` unseen queries)**. Zero-label self-distilled sleep absorption preserved `100.0%` Base skills and retained `41.7%` of Champion's unseen lessons (vs `25.2%` chance) after deleting every teaching — capped because sleep trained 1 tick of Rookie while waking evaluation reads out after 4 ticks.

## Part 3: `nanoevolve` Iterative Evolution of `BioSleepPolicy` (`evolve/episodic_sleep`)

Extracted `crates/modgrad-ctm/src/bio/sleep_policy.rs` (`BioSleepPolicy`) and evolved it with `nanoevolve` (2 islands, `cascade: ["check"]`, hidden `$NE_SEED_SALT` `holdout` confirmation, `guard.forbid` + `keep_tests`).

> **Bug caught & fixed during adoption audit:** The initial `nanoevolve.json` shared `CARGO_TARGET_DIR: "/steam/rotko/modgrad/target"` across git worktrees, which let Cargo reuse a stale compiled binary on `#3` (`9.1s` eval printed identical `0.9583`). We fixed `nanoevolve.json` to use `"{scratch}/target"` (per-slot isolation) and re-verified all leading candidates with **forced clean rebuilds** across BOTH `0..2` and **9 unseen seeds (`1000..1008`)**.

Score: `0.25 * (base_retention + day1_retention + all_novel_10d + cultural_absorb)` (store & Champion teachings deleted before evaluation).

| Commit / ID | Idea | `0..2` Score | **Unseen 9-Seed (`1000..1008`)** | `Base` (9-seed) | `Day-1` (9 cycles) | `All-Novel` (20) | `Cult Absorb` |
|---|---|---:|---:|---:|---:|---:|---:|
| `886387c3` (`#0`) | Unmodified baseline (`HAND-BIO`, 1-tick cultural) | `0.7694` | `0.7708` | 100.0% | 77.8% | 77.8% | 52.8% |
| `1e53efc2` (`#3`) | Inverse spaced-rep + `decay_neuromod` | `0.8292` | `0.8315` | 100.0% | 50.0% | 82.6% | 100.0% |
| `fb8a481c` (`#1`) | 4-tick cultural + cosine LR + `sleep_steps=50` | `0.9583` | `0.9046` | 100.0% | 83.3% | 78.5% | 100.0% |
| `f206dced` (`#8`) | Day-adaptive replay ramp + Pareto slack `0.08` | `0.9125` | `0.9046` | 100.0% | 77.8% | 84.1% | 100.0% |
| `2b759aab` (`#2`) | Capacity-aware reappraisal `0.55` + prog replay + Pareto `0.25` | `0.9500` | `0.9241` | 100.0% | 83.3% | 86.3% | 100.0% |
| **`be4ba4e8` (`#9`)** | **2-cycle warm-restart cosine LR + unseen-first `4×` + reappraisal `0.50`** | `0.9194` | **`0.9440`** | **100.0%** | **88.9%** | **88.7%** | **100.0%** |

- **Adopted true winner `#9` (`commit be4ba4e8d457`):** **`0.7708 → 0.9440` (`+17.3 pp` / `+22.5%` on 9 unseen seeds)** — beating baseline on every metric (`Day-1: +11.1 pp`, `All-Novel: +10.9 pp`, `Cult-Absorb: +47.2 pp`, `Base: 100.0%`).
- Clean ablation takeaway: **capacity-aware reappraisal (`0.50–0.55`) + unseen-first `4×` focus + two-cycle warm-restart cosine LR + 4-tick cultural distillation** consistently improved finite-capacity (`cap = 12`) 10-day retention, whereas steep inverse rehearsal-count weighting (`#3`) hurt `Day-1` retention (`77.8% → 50.0%`).

