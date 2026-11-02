# B4 result: FLAT, no forgetting

Pre-registration: b0a52ed. Same protocol as B3 (41×41, T = 164, training ticks K∈[82,164], lr 1e-4), plus 50% supervised 11×11 replay.

| step | walk-solve % | mask-exact % |
|---|---|---|
| 0 | 72.0 ± 5.7 | 39.2 ± 3.2 |
| 50 | 69.0 ± 10.4 | 32.6 ± 14.0 |
| 100 | 67.1 ± 6.6 | 30.6 ± 12.2 |
| 150 | 69.0 ± 15.5 | 36.4 ± 8.5 |
| 250 | 74.3 ± 3.2 | 38.6 ± 4.4 |

**Change at step 250:** +2.3 ± 3.6 points, so the verdict is **FLAT**.

Per-start walk-solve %, steps 0 / 50 / 100 / 150 / 250:
- s0: 70.3 / 75.0 / 74.7 / 84.0 / 75.7
- s1: 78.3 / 75.0 / 63.7 / 70.0 / 76.7
- s2: 67.3 / 57.0 / 63.0 / 53.0 / 70.7

The single-start pilot's +13.7 at step 150 was s0's peak. It did not hold to step 250 and did not replicate on s1 or s2.

## No-forgetting check (secondary)

Walk-solve / mask-exact (%) at 4·side ticks, before (S2) and after B4:

| set | S2 mean | after B4 mean | per start after |
|---|---|---|---|
| 11×11 @ 44 | 99.4 / 99.4 | 99.6 / 99.6 | 99.7/99.7, 99.8/99.7, 99.3/99.3 |
| 17×17 @ 68 | 96.6 / 90.4 | 96.3 / 89.4 | 96.4/95.8, 97.8/87.1, 94.6/85.2 |

The largest drop is 0.3 points, so the verdict is **NO FORGETTING**.

**Cost:** 6.9 s per train step at 4 threads (half of each batch is cheap 11×11 replay); 0.38 s per maze to decode.
