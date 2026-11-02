
### 41x41 any distance, T = 164 (3 starts)
| step | walk-solve % | mask-exact % | self-labels |
|---|---|---|---|
| 0 | 72.0 ± 5.7 | 39.2 ± 3.2 | 0/0/0 |
| 50 | 69.0 ± 10.4 | 32.6 ± 14.0 | 333/312/377 |
| 100 | 67.1 ± 6.6 | 30.6 ± 12.2 | 667/630/772 |
| 150 | 69.0 ± 15.5 | 36.4 ± 8.5 | 1011/994/1114 |
| 250 | 74.3 ± 3.2 | 38.6 ± 4.4 | 1667/1366/1891 |
per-start S2_spatial_11_s0.ckpt.json: walk-solve 0:70.3 50:75.0 100:74.7 150:84.0 250:75.7 | after: 11s@T44 99.7/99.7, 17s@T68 96.4/95.8
per-start S2_spatial_11_s2.ckpt.json: walk-solve 0:67.3 50:57.0 100:63.0 150:53.0 250:70.7 | after: 11s@T44 99.3/99.3, 17s@T68 94.6/85.2
per-start S2_spatial_11_s1.ckpt.json: walk-solve 0:78.3 50:75.0 100:63.7 150:70.0 250:76.7 | after: 11s@T44 99.8/99.7, 17s@T68 97.8/87.1
solve@250 − solve@0 = 2.3 ± 3.6 → FLAT; train step 6.919s, decode 0.3782s/maze (4 threads)
