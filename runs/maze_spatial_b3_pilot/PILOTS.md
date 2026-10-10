# B3 pilots (NOT pre-registered), start S2 s0, verifier-only self-improvement

All at 25×25 any distance, decode and eval at T = 100 (4·side), 150 steps, otherwise the B2 protocol. Values are walk-solve / mask-exact (%) on 300 held-out mazes.

| step | K∈[20,100] | K∈[50,100] |
|---|---|---|
| 0 | 89.3 / 75.3 | 89.3 / 75.3 |
| 50 | 76.0 / 68.3 | 94.0 / 83.3 |
| 100 | 39.0 / 29.7 | 94.3 / 79.3 |
| 150 | 92.7 / 77.7 | 92.3 / 79.0 |

- **Train step:** 2.25 s at 4 threads, K mean 60–75.
- **Decode:** 71 ms per maze at T = 100.

Start rates at T = 4·side, S2 s0 (300 mazes each):

| board | ticks | walk-solve % | mask-exact % |
|---|---|---|---|
| 41×41 | 164 | 70.3 | 42.0 |
| 49×49 | 196 | 65.3 | 34.0 |

33×33 at T = 99, 4 threads: 11.25 s per train step and 0.14 s per maze for inference.
