# Gate measurement 2: gradient checkpointing on the CTM tape (CPU)

Setup:
- **Model:** ConvCtm, the spatial CTM (27.5k params).
- **Loss:** one training step with the dual-tick loss.
- **Run conditions:** release build. Other users' processes were running too (load average about 10), so absolute times are noisy; compare rows within a column.
- **Implementation:** `ConvCtm::grad_checkpointed`, commit 7f21586.
- **Correctness:** the test `checkpointed_gradients_match_full_tape` covers k = 1, 2, 3, 7, 16.
  - fp32: max relative gradient difference 1.9e-7 (from summation order); bit-identical when k ≥ ticks.
  - bf16 checkpoints: 2.0e-3.
  - Forward logits are identical in every case.
  - With checkpointing off, the training path is md5-identical to before.

## One maze, 1 thread (the browser-relevant shape)

| board, ticks | tape | step time (s) | peak RSS |
|---|---|---|---|
| 41×41, 164 | full | 6.43 | 5.49 GB |
| 41×41, 164 | k=4 | 4.35 (1.48× faster) | 0.22 GB (25×) |
| 41×41, 164 | k=8 | 4.89 | 0.32 GB (17×) |
| 41×41, 164 | k=16 | 5.09 | 0.58 GB (9.4×) |
| 41×41, 164 | k=8, bf16 | 4.55 | 0.32 GB |
| 25×25, 100 | full | 1.41 | 1.19 GB |
| 25×25, 100 | k=4 | 1.08 (1.31×) | 0.074 GB (16×) |
| 25×25, 100 | k=8 | 1.08 | 0.12 GB |
| 25×25, 100 | k=16 | 1.13 | 0.22 GB |
| 25×25, 100 | k=8, bf16 | 1.10 | 0.12 GB |

## Batch 16, 4 threads, 1 maze per shard (the B3/B4 training shape)

| board, ticks | tape | step time (s) | peak RSS |
|---|---|---|---|
| 41×41, 164 | full | 20.6 | 22.6 GB |
| 41×41, 164 | k=4 | 21.7 | 0.88 GB (26×) |
| 41×41, 164 | k=8 | 22.6 | 1.29 GB |
| 41×41, 164 | k=16 | 21.7 | 2.90 GB |
| 41×41, 164 | k=8, bf16 | 21.8 | 1.28 GB |
| 25×25, 100 | full | 5.19 | 5.26 GB |
| 25×25, 100 | k=4 | 4.77 | 0.36 GB (15×) |
| 25×25, 100 | k=8 | 5.23 | 0.47 GB |
| 25×25, 100 | k=16 | 4.93 | 0.86 GB |
| 25×25, 100 | k=8, bf16 | 4.72 | 0.46 GB |

The 41×41 batch steps here use a fixed 164 ticks. B3/B4 used K drawn from [82,164], so this measures 20.6 s against B3's 10.5 s average.

## Reading

- **Memory falls 15–26× (k=4).** The large-board step no longer needs about 5.5 GB per maze; 0.2 GB is enough, which matters for wasm/browser (4 GB limit) and for more parallel shards.
- **Single-threaded, it is also faster.** Recomputing a short segment while it is still in cache beats streaming the whole tape: 1.3–1.5× at k=4.
- **With 4 threads and batch 16, time is unchanged.** At that shape the step is bound by something other than tape memory traffic, likely the per-tick op count and allocations of the naive kernels. The "large factor" in speed that §4.2 hoped for did not come from checkpointing.
- **Memory is the win; speed needs fused per-tick ops** (rule 4 of the doc).
- **bf16 checkpoints buy nothing here.** The checkpoints are already tiny next to one segment's tape.
