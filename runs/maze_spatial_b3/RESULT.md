# B3 result: DEGRADES

Pre-registration: bd23f0d (`PREREG_B3.txt`). Starts: S2 s0, s1 and s2, trained on 11×11 only.
- Board: 41×41, any distance.
- Ticks: 164 for decode and eval; training ticks drawn uniformly from [82, 164].
- Labels: verifier-only.

| step | walk-solve % | mask-exact % |
|---|---|---|
| 0 | 72.0 ± 5.7 | 39.2 ± 3.2 |
| 50 | 42.9 ± 30.7 | 19.8 ± 17.5 |
| 100 | 2.6 ± 2.4 | 0.8 ± 1.3 |
| 150 | 1.3 ± 1.3 | 0.0 ± 0.0 |
| 250 | 12.6 ± 19.5 | 3.3 ± 5.8 |

- **Change (step 250 minus step 0):** −59.4 ± 14.0 points, so the verdict is **DEGRADES**.
- **Per-start curves (walk-solve %):**
  - s0: 70.3 → 54.7 → 4.7 → 1.3 → 2.7
  - s1: 78.3 → 66.0 → 3.0 → 2.7 → 35.0
  - s2: 67.3 → 8.0 → 0.0 → … (see `stderr.log`)
- **Cost:** 10.5 s per train step and 0.35 s per maze for decoding, both at 4 threads.

## What it shows

Board size and recurrence length interact with the update size:
- At 25×25 with the same rule for training ticks (K∈[2s, 4s], T = 100), the pilot held (89.3 → 94.0 → 94.3 → 92.3; `runs/maze_spatial_b3_pilot/PILOTS.md`).
- At 41×41 (T = 164) all three starts collapse within 100 steps.

The labels are correct: they are verified walks, which on a perfect maze are the unique path (see the test in `maze_spatial.rs`).

So the collapse comes from the update, not the signal. Two follow-up PILOTS on s0 separate the possible causes: a smaller step size (lr 1e-5 with warmup), and drift away from the original skill (50% replay of the supervised 11×11 pool).
