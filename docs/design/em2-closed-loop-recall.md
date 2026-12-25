# EM-2: Closed-Loop Felt Episodic Recall (`FeltEpisodicMemory` → `CmmMemory`)

*Written 2026-12-25 after running the 3-seed pure-CPU proof.*

## 1. Architecture

Extends `CmmMemory` (`crates/modgrad-ctm/src/cmm/memory.rs`) with an optional,
zero-duplication, read-only episodic recall channel backed directly by the
existing `modgrad_memory::experience::FeltEpisodicMemory`:

- **Tokens:** `[sink; B; E; A]` where `E` holds `k_act <= recall_k` token-major
  pure-latent vectors extracted from `ExperienceSnapshot`s via
  `modgrad_ctm::cmm::recall::{snapshot_from_state, extract_recall_vectors, pack_snapshots, pack_multi_snapshots}`.
- **Type embedding:** When `recall_k > 0`, registers a single trailing
  `cmm.pos_e [1, d]` parameter after `cmm.seed_alpha`. When `recall_k == 0`,
  zero parameters are added and parameter layout is unchanged.
- **Read-only & padding-masked:** Outputs at `E` positions are discarded after
  the CMM block loop. Unfilled recall slots (`filled[i] == false`) have both
  their value zeroed (`vmask`) and their attention logits masked with `-1e4`
  (`attn_mask`) so padding never leaks content or dilutes softmax mass.
- **Bit-identity:** When `state.recalled` is `None`, `CmmMemory::update` runs
  the exact baseline `[sink; B; A]` path (`max_diff = 0.0e0`).
- **Batching:** `BlockState::stack_cmm` stacks mixed `Some(recall)` / `None`
  batch members into token-major `[k * batch, d]` with `None` members marked
  unfilled, matching unbatched `batch == 1` steps.

## 2. World & Zero-Leak Invariant (`em2_closed_loop`)

- `E = 8` entities, fresh random secret safe action `safe_act[e] ∈ 0..4` per
  `(stream, entity)` pair so weights cannot memorize entity→action.
- **Day 1 (`T = 6` ticks):** entity one-hot + feedback cue visible **only** on
  ticks `1..=2` (zero on ticks `0, 3, 4, 5`).
- **Distractor flood:** 16 intervening `Routine` episodes (2 per entity) under
  tight archive budget `budget = 16` (`8` chain heads + `8` felt slots).
- **Day 2 (`T = 4` ticks):** full recurrent state reset (`Reset::Learned`),
  zero action cue, reading only detached `ExperienceSnapshot`s via `[sink; B; E; A]`.
- **Zero-leak:** `ExperienceSnapshot::tokens` holds exclusively
  `BlockState::extract_latent_tokens` (`z`, `stm`, `mem.b`, normalized `sync`).
  Zero raw observations, action IDs, or `Affect` floats enter `tokens`.

## 3. Verified 3-Seed Results (pure CPU release, `cargo run --release -p modgrad-lm-memory-bench --bin em2_closed_loop`)

- Bit-identity (`recall_k = 2, recalled = None` vs `recall_k = 0`): **`max_diff = 0.0e0` [PASS]**
- Held-out evaluation: 20 disjoint streams × 8 entities = **160 queries/seed** (`320` AdamW steps, `batch = 16`, `d = 48`, `m_s = 4`, `m_l = 4`, `recall_k = 2`):

| Seed | Time | Day1 | `NO-RECALL` | `LIVE-CMM` | `ARCHIVE-FIFO` hit / acc | `ARCHIVE-FELT` hit / acc | `ARCHIVE-SWAP` follow / orig |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 5.7s | 100.0% | 23.8% | 23.8% | 0/160 (23.8%) | **160/160 (100.0%)** | **100.0% / 0.0%** |
| 1 | 5.7s | 100.0% | 30.6% | 28.8% | 0/160 (30.6%) | **160/160 (100.0%)** | **100.0% / 0.0%** |
| 2 | 5.7s | 100.0% | 22.5% | 25.0% | 0/160 (22.5%) | **160/160 (100.0%)** | **100.0% / 0.0%** |

**Means:** `NO-RECALL = 25.6%` | `LIVE-CMM = 25.8%` | `ARCHIVE-FIFO = 25.6%` | **`ARCHIVE-FELT = 100.0%`** | **`SWAP_FOLLOW = 100.0%`**

All pre-registered bars passed (`ARCHIVE-FELT >= 85%`, `+50 pp` margin over
`NO-RECALL`/`LIVE-CMM`/`FIFO`, and `SWAP_FOLLOW >= 85%` in all 3 seeds).
