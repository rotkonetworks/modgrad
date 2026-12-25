# EM-3: Human-Like Episodic Memory & Bio-Methods Ablation

*Run 2026-12-25, pure CPU, 3 seeds (`0, 1, 2`), total runtime `16.3s`.*

Binary: `crates/modgrad-lm-memory-bench/src/bin/em3_human_episodic.rs`
Primitives added in `crates/modgrad-memory/src/episode.rs`:
- `EpisodeStore::boost_window(window_samples, arousal_boost, new_valence)` — retroactive emotional tagging (Frey & Morris synaptic tag-and-capture; recomputes `pre[3]`)
- `EpisodeStore::reappraise(id, new_feeling, strength_mult)` — single-episode reconsolidation / reappraisal (leaves all other episodes bit-identical; recomputes `pre[3]`)

Run:
```bash
cargo test -p modgrad-memory --lib episode::tests
cargo run --release -p modgrad-lm-memory-bench --bin em3_human_episodic
```

## Part 1: Waking Human-Like Episodic Memory (all 7 `AFFECT_AND_EPISODIC.md §7` properties)

Closed-loop `EpisodeStore` (4-facet kWTA hippocampus: `what`/`where_`/`when`/`feeling`) wired into `Ctm<CmmMemory>` (`[sink; B; E; A]`, `recall_k = 2`, `d = 48`, `m_s = 4`, `m_l = 4`, `heads = 4`).
Zero-leak invariant preserved: `ExperienceSnapshot::tokens` holds only detached CMM latent tensors (`z`, `stm`, `mem.b`, normalized `sync`), never raw observations, labels, or `Affect` floats.

| Property | Seed 0 | Seed 1 | Seed 2 | Mean (3 seeds) |
|---|---:|---:|---:|---:|
| **P1** Partial-cue `where_`-only hit rate | 100.0% | 100.0% | 100.0% | **100.0%** |
| **P1** Closed-loop CTM acc from `where_`-only cue | 100.0% | 100.0% | 100.0% | **100.0%** |
| **P1** Partial-cue `feeling`-only hit rate | 100.0% | 100.0% | 100.0% | **100.0%** |
| **P2** Pattern separation (near-dup `what`, same `where_`) | 100.0% | 100.0% | 100.0% | **100.0%** |
| **P3** Temporal contiguity (`t±1` / `t±5` sim ratio) | 2.93× | 2.93× | 2.93× | **2.93×** |
| **P4** Retroactive tag survival (`boost_window` + flood) | 100.0% (acc 100.0%) | 100.0% (acc 100.0%) | 100.0% (acc 100.0%) | **100.0% (acc 100.0%)** |
| **P4** Unboosted matched survival / FIFO survival | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | **0.0% / 0.0%** |
| **P5** Reconsolidation (`on_overcoming` + `reappraise`) | `true` / `true` | `true` / `true` | `true` / `true` | **3/3 ok, 3/3 others bit-identical** |
| **P6** Causal swap test (follow swapped / keep orig) | 100.0% / 0.0% | 100.0% / 0.0% | 100.0% / 0.0% | **100.0% / 0.0%** |
| **P7** `SalienceBuffer` → `consolidate_reverse` delta | 25.0812 | 14.9508 | 6.1044 | **15.3788** |

## Part 2: 5-Day × Sleep Chronic Anterograde Amnesia Cure (Store Deleted Before Eval)

Shared Day-0 `Ctm<CmmMemory>` masters 8 base skills (`100.0%` on all 3 seeds).
Across 5 consecutive days, each day introduces 2 novel painful 1-shot lessons (10 total), logged into `EpisodeStore`.
After each day, each arm runs `40` offline sleep consolidation steps.
After Day 5 + Sleep 5, **`drop(ep_store)` deletes the episodic store completely**, and all 6 arms are evaluated with `Reset::Learned` and `recalled = None`.

| Arm (`store` deleted, `recalled = None`) | Base Acc (8) | Day-1 Acc (2) | All Novel Acc (10) | Overcome | Rollbacks |
|---|---:|---:|---:|---:|---:|
| `NO-SLEEP (Twin)` | 100.0% | 0.0% | 16.7% | 0.0 | 0.0 |
| `NAIVE-SLEEP` | 25.0% | 100.0% | 100.0% | 0.0 | 0.0 |
| `SLEEP+UNI-REPLAY` | **100.0%** | **100.0%** | **100.0%** | 0.0 | 0.0 |
| `BIO-MAXRL+REPLAY` | 100.0% | 16.7% | 40.0% | 0.0 | 0.0 |
| `BIO-PAIN+NEUROMOD` | **100.0%** | **100.0%** | **100.0%** | **10.0** | 0.0 |
| `BIO-FULL` | 100.0% | 33.3% | 50.0% | 4.7 | 0.0 |

## Key Findings

1. **All 7 waking human-like episodic properties hold 3/3 seeds** once `EpisodeStore` gains `boost_window` (retroactive emotional tagging) and `reappraise` (single-episode reconsolidation), wired closed-loop into `Ctm<CmmMemory>`.
2. **Catastrophic forgetting vs amnesia cure cleanly separated:**
   - `NO-SLEEP (Twin)` remembers nothing new (`0.0%` Day-1, `16.7%` all-novel).
   - `NAIVE-SLEEP` learns all 10 new lessons (`100.0%`) but destroys the 8 base skills (`100.0% → 25.0%`).
   - `SLEEP+UNI-REPLAY` and `BIO-PAIN+NEUROMOD` cure the 5-day anterograde amnesia completely with zero base forgetting (`100.0% / 100.0% / 100.0%`), and `BIO-PAIN+NEUROMOD` reappraises all `10.0/10` painful episodes into relieved states via `bio::pain::on_overcoming` + `EpisodeStore::reappraise`.
3. **Bio-RL diagnostic (`BIO-MAXRL+REPLAY` vs `BIO-FULL`):**
   - Pure positive-only `maxrl_weights` (`1/p̂` on successes, `0` on failures, `K = 12` dreams) lagged strongly (`40.0%` all-novel, `16.7%` Day-1) when the model only had self-generated guesses to reinforce.
   - Adding `AdaptivePainFocus` + `pain`/`Neuromodulators` LR gating + `Pareto` capture (`BIO-FULL`) improved `BIO-MAXRL` by `+10.0 pp` all-novel (`40.0% → 50.0%`) and `+16.7 pp` Day-1 (`16.7% → 33.3%`), overcoming `4.7/10` lessons vs `0.0/10`, while preserving `100.0%` base accuracy.
   - **Actionable implication for Warlok sleep consolidation:** Self-generated-only positive weights fail when baseline survival/win rate is low and there is no negative signal or teacher/failure focus. `AdaptivePainFocus` + `pain`/`Neuromodulators` + `reappraise` + interleaved replay are the strongest bio additions to carry into Warlok.
