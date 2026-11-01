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

## Post-B3 pilots: start s0, 41×41, T = 164, K∈[82,164], 150 steps, otherwise the B3 protocol

Values are walk-solve / mask-exact (%) on 300 held-out 41×41 mazes.

| step | B3 as registered (lr 1e-4) | lr 1e-5 + 50-step warmup | lr 1e-4 + 50% supervised 11×11 replay |
|---|---|---|---|
| 0 | 70.3 / 42.0 | 70.3 / 42.0 | 70.3 / 42.0 |
| 50 | 54.7 / 33.3 | 73.0 / 42.3 | 75.0 / 43.3 |
| 100 | 4.7 / 2.3 | 75.3 / 42.3 | 74.7 / 42.7 |
| 150 | 1.3 / 0.0 | 73.7 / 43.3 | 84.0 / 46.0 |

Either change stops the collapse. With replay the gain is larger, +13.7 points at step 150, single start.

The B3 collapse is consistent with drift away from what the model learned in supervised training. Replaying the original labelled data anchors that skill, and it does so at the full learning rate.
