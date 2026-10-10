# Hardware split: frozen model on the GPU, growing brain on the CPU

Status: design, 2026-10-11. Gate measurements in §4; 1 of 3 done.

## 1. The split, by the shape of the work

| Work | Where | Why |
|---|---|---|
| Frozen LLM (attention, MLP), batched spatial CTM training | GPU | Large dense GEMMs over many rows; fixed weights; the 8 GB holds the frozen model + its KV cache. |
| CTM tick loop for one agent, episodic store + index, CRI trigger/gates, verifier, sleep bookkeeping (replay choice, accept/rollback) | CPU | Small, sequential, branchy, stateful; on the GPU each op is a launch (27 µs measured) and dynamic control flow stalls the device. |

The brain grows on the CPU, where its size is limited by RAM (98 GB), not VRAM. The GPU side never changes at inference.

## 2. Measured link (2026-10-11, RX 7600M XT, PCIe 4.0 ×8, HIP, `bench/linkbench.cpp`, built with `hipcc -O2 --offload-arch=gfx1102`)

| Transfer | Pinned | Pageable |
|---|---|---|
| 8 KB | 0.37–0.43 GB/s (~20 µs, latency-bound) | same |
| 64 KB | 5.2–5.5 GB/s (12 µs) | 3.3 GB/s |
| 1 MB | 12.8–12.9 GB/s | 7.8–9.5 GB/s |
| 16–256 MB | 13.8–14.2 GB/s | 13.9–14.1 GB/s |

- Per-token round trip (8 KB to the GPU, one kernel, 8 KB back, synchronous): **46 µs**, i.e. at most ~21.6k exchanges/s.
- One kernel launch plus sync: **27 µs**.

## 3. Design rules that follow

1. **One or two tap points per token, never per tick.** A tap costs 46 µs. At 100 tokens/s two taps are about 1% overhead. A tap per tick would be 50+ round trips per token, about 2.3 ms: pointless.
2. **Overlap via read-before-write** (llm-memory.md §6). Memory reads on token t come from the snapshot left by t−1, so the CPU brain thinks about token t while the GPU computes t+1. The cost is a one-token delay in what memory sees, which the turn protocol already accepts.
3. **Move indices, not contents.** The episodic index and trigger stay on the CPU, and only the episodes that fire cross the link.
   - Worst case: native K/V for 60 episodes × 10 tokens × 9 layers × (K, V) × 512 floats is about 22 MB, about 1.6 ms. Fine per turn, too much per token.
   - Today's small working set may live resident in VRAM.
4. **No per-op GPU kernels in the CTM tick loop.** A CTM tick is about 20 ops, so 27 µs of launch overhead each is about 0.5 ms per tick before any compute. The tick loop runs on the CPU, or on the GPU only as one fused or graph-captured kernel per tick.
5. **Training of the batched parts moves to the GPU. Training of the recurrent tape is fixed on the CPU first** (§4.2): it is memory-bandwidth bound there today.

## 4. Gate measurements

1. **Link throughput and latency.** DONE (§2).
2. **CTM tape on the CPU with gradient checkpointing.** Keep every k-th tick, recompute the rest in backward, and store activations in bf16.
   - Target: the 41×41/164-tick self-improvement step drops from 10.5 s and 5.6 GB per maze (measured, maze_spatial B3) by a large factor.
   - Correctness: bit-identical or tolerance-tested gradients against the current tape.
3. **Pipelined token loop.** Frozen SmolLM on the GPU, a CTM stub on the CPU, one-token-delayed residual writes.
   - Measure tokens/s against CPU-only.
   - Check outputs are identical to a CPU reference run with the same delayed protocol.

Only after all three do we build the full agent on this split.
