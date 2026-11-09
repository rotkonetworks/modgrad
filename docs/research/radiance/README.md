# radiance: what modgrad takes from it (study, 2026-11-09)

[radiance](https://codeberg.org/StillDeadcode/radiance) is an Apache-2.0 C++/HIP inference server for AMD GPUs. It ships RDNA3 (`libr3d`, gfx11xx) and RDNA4 kernels, AVX-512/AVX2 host kernels (`libavx`), quantisers, KV streaming, speculative decoding and a plugin ABI. Its main RDNA3 development card is a gfx1102, our chip.

Four read-only studies. The clone was never built or run; it was read at commit `451b136` (2026-11-05).

| report | lens |
|---|---|
| [r3d.md](r3d.md) | RDNA3 kernels, kernel testing, dispatch |
| [avx.md](avx.md) | AVX-512 host kernels |
| [quant.md](quant.md) | quantisation, KL evaluation, container |
| [engine.md](engine.md) | engine, KV cache, speculation, serving; the episodic-memory section |

## What to bring, ranked (value × effort)

**Tier 1: test discipline (cheap; protects everything after it)**

1. **KL harness.** Two studies reached this independently.
   - Record the reference model's log-probs once (top-N plus tail mass). Score any candidate at every position: mean, p99/p99.9/max KL, top-1 agreement, perplexity ratio, per source.
   - Measure the reference-vs-itself floor first. Score assistant turns apart from the rest. Read the tail, not the mean.
   - Uses: Gemma Q4 vs f32, GPU vs CPU, quantised KV, **and memory on vs off.** That makes a better drift metric for the memory benches than the mean NLL of 8 sentences.
   - quant.md items 1–2, engine.md item 2.
2. **GPU kernel hardening for gfx1102** (r3d.md items 1–3):
   - Audit our 16 `.hip` files against their gfx1102 miscompile list: DPP inside loops, strided `tid` loops, misaligned 16-byte LDS loads, `__syncthreads` reordering, `uint4` arrays left in scratch. Build with `-ffp-contract=off` and a wave32 guard.
   - Poisoned 256-byte margins checked after each launch. Poison fill for fresh allocations.
   - One process per kernel test. Mutant kernels the checks must catch.
   - Replace the "sync every ~256 rocBLAS calls" rule with back-pressure (an event every N launches) plus a 5-second stall watchdog.
3. **Invariance tests and tiny goldens** (engine.md item 1, avx.md item 5):
   - Chunking, batching, cache hits and speculation must "change no logit".
   - A threaded run must match the serial one byte for byte, and running a kernel twice must byte-compare.
   - Golden top-4 log-probs from a tiny random checkpoint keyed by a hash of its weights.
   - A tolerance table by op and dtype; all 65,536 bf16 patterns round-tripped; guard bytes around outputs.

**Tier 2: speed**

4. **Vector exp/sigmoid/silu** (`libavx/avx_vec.h`, about 60 lines): replaces the scalar `.exp()` in attention softmax, SwiGLU and CTM gates. avx.md item 3.
5. **bf16 GEMM with `vdpbf16ps`** for frozen-LM forwards (`seq.rs` `gemm_nt_bf16`/`gemm_nn_bf16`). Opt-in, because the numerics move to bf16. First measure how close `matrixmultiply` gets to Zen 4's peak: Zen 4 executes 512-bit FMAs at 256-bit width, so radiance's Zen 5 numbers do not transfer. avx.md items 1–2.
6. **Batched Gemma prefill.** Measure the cheap path first (our Q4_K dequant to f16, then hipBLAS); their w4a16 WMMA tile is the pattern if that is not enough. r3d.md item 4.

**Tier 3: adaptive quantisation** (quant.md items 3–5)

7. **Bit allocation by measured KL:**
   - Fake-quantise on the CPU (quantise, decode, KL-score against `hf_llama.rs`'s bf16 model).
   - Measure each band × projection's cost at each width, and choose a Q4_K/Q5_K/Q6_K mix that fits 8 GB. `rocm_gemma.rs` already picks the matvec per tensor type.
   - Needs Q5_K/Q6_K quantisers, imatrix weighting (`libquant/lq_ggml_port.*`, MIT) and a GGUF writer. GPTQ comes after.
   - radiance's own IQR result (6–37% lower KL than K-quants at equal size for V1) needs rotation plus GPTQ, and V4 needs new kernels.

**For the memory direction** (engine.md, section "for the episodic memory direction")

8. **The transport, not the meaning.** radiance never reuses KV computed under a different prefix: every block is named by a hash of all earlier tokens and its position. Position-free reading of stored KV (our NoPE/`MemPrefix` path) remains ours. What carries over:
   - **cache salting:** mix everything that changes hidden states into the key, i.e. `LmInputs`, (`EpisodeId`, generation) and weight overlays;
   - **a small key index on the GPU with episode KV in host memory,** copying in only the episodes selected;
   - **quantised KV for a host-side store** (fp8 halves the cost);
   - **their sparse-attention selector as a candidate retrieval key** for E25. This is an inference, not measured.

**Don't bother:**
- their paged attention (head dim 128 only; Gemma's is 256/512);
- fp8 and MoE kernels;
- int8 VNNI GEMM (they have no general one);
- runtime ISA dispatch (we build `target-cpu=native`);
- the `.rad` container: put the recipe and provenance in GGUF metadata instead;
- their Gated DeltaNet kernels as a lift. They are forward-only, measured on gfx1151, and the recurrent one has the DPP-in-loop bug; use them as a design reference.

## Bugs in modgrad found on the way

- **`modgrad-training/src/inference.rs` `generate_speculative` is off by one; checked 2026-11-09.**
  - The test's verifier returns the logits *after* each draft token, but acceptance compares each draft token against the verifier's logits *after* that same token.
  - On a rejection, the next loop samples the same position again from `verified[i]`.
  - Draft and verify share one sampler stream.
  - The only test uses oracle closures that ignore their inputs, so it passes regardless. There are no callers, so the bug is latent.
- **GGUF parser:** 32-byte alignment is hard-coded (`modgrad-io` `gguf.rs`), and `dequantize_tensor` panics on BF16 and Q8_0.

## Licence

Apache-2.0. Lifted files keep their headers and get a modification notice, and their NOTICE is carried. **Provenance check first:** the Gated DeltaNet and WMMA files say they came from "strix-halo-vllm", which radiance's NOTICE does not list.
