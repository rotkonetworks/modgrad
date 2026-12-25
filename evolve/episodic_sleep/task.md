# Task: Evolve `BioSleepPolicy` for Human-Like Episodic Memory & Sleep Consolidation

Improve `crates/modgrad-ctm/src/bio/sleep_policy.rs` (`BioSleepPolicy`) to maximize long-horizon memory retention and cultural teaching absorption **after the episodic store and Champion teachings are completely deleted** (`recalled = None`, `Reset::Learned`).

## Score (higher is better, max 1.000)

`score = 0.25 * (base_retention + day1_retention + all_novel_10d + cultural_absorb)`

Evaluated across 3 seeds in `em4_evolve_bio_memory --eval-policy` (and re-confirmed on hidden `$NE_SEED_SALT` holdout seeds for every new best):

- `base_retention`: accuracy on the 8 original Day-0 skills after 10 consecutive days of sleep consolidation (must stay `>= 0.85`).
- `day1_retention`: accuracy on the 2 earliest painful Day-1 lessons **9 sleep cycles later**, with `EpisodeStore` (capacity `12`) deleted.
- `all_novel_10d`: accuracy across all 20 novel painful lessons across Days 1–10 with `EpisodeStore` deleted.
- `cultural_absorb`: accuracy of an independent Rookie CMM on Champion's unseen Day-1 lessons after zero-label self-distilled sleep absorption and **deleting all Champion teachings**.

## Rules & Constraints

- Edit ONLY `crates/modgrad-ctm/src/bio/sleep_policy.rs`.
- Keep all existing public method signatures and existing unit tests intact.
- Do NOT disable tests or hardcode seed-specific behavior.
- Respect method clamp bounds (`sleep_steps` in `15..=60`, `cultural_sleep_ticks` in `1..=4`, `cultural_sleep_steps` in `20..=120`, `cultural_sleep_lr` in `1e-4..=2e-2`, `replay_weight` in `0.0..=4.0`).
- Zero benchmark-specific constants, zero raw-label leaks.
