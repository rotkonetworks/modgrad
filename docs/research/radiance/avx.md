# radiance `libavx`: what modgrad should take

Source: shallow clone at `.../scratchpad/radiance-src/repo` (Apache-2.0). Nothing was built or run.
Paths below are relative to that repo (`libavx/...`) or to `/steam/rotko/modgrad` (`crates/...`).

Tags: **[read]** = I read it in the source. **[inf]** = my inference, not measured, not in their code.

---

## 0. Two facts that drive the ranking

1. **Every number they publish is from a Zen 5 part (Ryzen 9 9950X3D, 128 MiB L3), and it does not carry over to Zen 4.** [read: `libavx/README.md` "Measurement platform"]. On Zen 5 the AVX-512 f32 FMA peak is 2x AVX2 (351 vs 175 GFLOP/s per core). Zen 4 (our 7945HX and EPYC 9654) runs 512-bit ops on a 256-bit datapath, so its f32 FLOP/cycle peak is about the same at AVX-512 and AVX2. [inf] So on our hardware **a hand-written AVX-512 f32 GEMM can beat matrixmultiply's AVX2 8x8 kernel only through the larger register block (32 ZMM registers), fewer loads per FMA, masked tails and less repacking. It cannot double the peak.** Expect perhaps 1.1–1.4x, and measure before committing. Two AVX-512 features still roughly double throughput on Zen 4: `vdpbf16ps` (2 bf16 products per lane, about 2x f32 FMA FLOPs per instruction) and VNNI `vpdpbusd` (4 int8 products per lane). [inf: per-instruction FLOP count is architectural; Zen 4 per-instruction throughput not checked]
2. **Our side** [read]:
   - `Cargo.lock` pins matrixmultiply **0.3.10**, not 0.3.8. It has an AVX2+FMA 8x8 f32 kernel, MC=64, KC=256, NC=1024 (`~/.cargo/registry/.../matrixmultiply-0.3.10/src/archparam_defaults.rs`), and its `threading` feature is off. We split work on rayon ourselves.
   - Local CPU flags include `avx512f/bw/dq/vl`, `avx512_bf16`, `avx512_vnni`, `avx512vbmi`/`vbmi2` and `gfni`. rustc is 1.101-nightly.

### Where our CPU GEMMs and attention run [read]

| call site | what | notes |
|---|---|---|
| `crates/modgrad-transformer/src/seq.rs:269` `gemm_nt_bf16` | frozen-LM forward, f32 x bf16 W^T | widens each 64-row weight tile to an f32 `buf`, then `matrixmultiply::sgemm` **repacks it again**; one Vec alloc per column chunk |
| `seq.rs:296` `gemm_nt_f32` | f32 forward | `par_tiles` → one sgemm per output tile; every tile repacks its B |
| `seq.rs:328` `gemm_nn_bf16`, `seq.rs:363` `gemm_nn_f32` | input grad dx = dy·W (memory-adapter backward through the frozen LM) | same widen-then-repack pattern for bf16 |
| `seq.rs:903` `gemm_tn_acc` | weight grad dW += dyᵀ·x | sgemm per tile |
| `seq.rs:1181` `attn_forward` (+ `_mem` 1124, `_prefix` 1240, backward 1301/1379) | causal GQA attention: sgemm S=QKᵀ, scalar softmax, sgemm P·V; **materialises probs** for `BlockSaved` | scalar `.exp()` at seq.rs:1088, 1153, 1217, 1271, 2720 |
| `seq.rs:664, 786, 795` | SwiGLU forward/backward | scalar `.exp()` per element |
| `crates/modgrad-device/src/backend/cpu.rs:428` `matmul` / `:457` `sgemm_par` | registry CPU matmul NN/NT/TN, used by `modgrad-autograd` (`ops.rs:63`, `tape.rs:447`, `kernels.rs:57` bmm) → CTM training | rows-or-columns split on rayon |
| `crates/modgrad-tasks/src/nn.rs:28`, `transformer.rs:178`, `modgrad-ffn/src/lib.rs:330-364`, `modgrad-chess/src/bt5.rs:421`, `modgrad-compute/src/tensor_device.rs:253`, `modgrad-lm-memory/src/{plastic,kv_read}.rs`, `modgrad-transformer/src/dense_xattn.rs` | other sgemm users | — |
| `crates/modgrad-memory/src/gated_delta.rs` | GDN memory: per-tick autograd tape reference, BPTT through S | no SIMD; Phase-1 reference |

---

## 1. Their GEMM: what is actually there [read]

There are two drivers plus one integer special case, all for **NT layout only** (`C = A·Bᵀ`, both operands k-contiguous).

**(a) `gemm_drive`**: `libavx/avx_gemm.cpp:173-271`. This is a dot-product register block. MR×NR rows of A against rows of B, with **horizontal reductions per output** (`dot_block`, :56-78). The block is 4x6 at AVX-512 and 2x6 at AVX2, chosen by a sweep that is recorded in the file header (:15-28). Both operands are widened to f32, A once per M-block (256 KiB panel target, :204-219) and B once per 6-row block. It parallelises over N. It is now the fallback. **The per-op table's `gemm_nt` 187.8 GFLOP/s (M=512, 22870 µs) is this driver.** The time matches the 4x6 sweep entry of 22.1 ms, and the README rates it against the 351 GFLOP/s f32 FMA ceiling (54%), not the ~700 bf16 ceiling it uses for the tile-path conv rows. So treat it as the old path's number, not the tile driver's (or an f32-activation run that fails `qb_act`). [inf from two sources]

**(b) Tile drivers**: `libavx/avx_gemm_tile.cpp`. These are BLIS-style outer-product kernels over packed k-major panels:
- **f32, `tf_kernel`** (:749-768): 8 rows × 48 columns at AVX-512 (24 ZMM accumulators, 3 panel loads and 8 broadcasts per k) and 6x16 at AVX2 (:730-745). KC = 512, or 2048 when M ≤ 32 (:746). Panel packing transposes 16x16 blocks in registers (`tf_transpose`, :781-842). For **M ≤ 8** it switches to a dot-product form against the untransposed rows (`td_kernel`, :849-866), because an outer product reuses each panel load too few times to pay for the transpose.
- **bf16, `qb_kernel`** (:343-385): 8 rows × 48 columns, 24 accumulators. Per k-pair it does 3 aligned panel loads, then per row one 32-bit broadcast of the activation's bf16 pair and 3 `_mm512_dpbf16_ps`. The panel layout is `[k-pair][48 cols][2]`, which is vdpbf16ps's operand order. Weight codes (bf16, E4M3, int8, int4, e2m1) are expanded to bf16 **in the packing step** through an in-register LUT (`qb_lut`/`qb_tab`/`qb_pick`, :166-217: 8 ZMM tables with `vpermt2w`). For our case, bf16 weights are copied (`q.copy`). Per-group scales are applied once per group as `(sub*sa)*sb`. **Activations must be bf16, E4M3 or int8** (`qb_act`, :393). KC = 2048, or 8192 for few rows (:148).
- Blocking/threading (:60-85, :675-693): super-blocks of A rows sized to 16 MiB (meant to stay in L3), each one OpenMP region. Tasks are (job, panel group, row sub-block) with dynamic schedule (`TileSchedule`, :118-128), aiming for about 8 tasks per thread, sub-blocks of 64–512 rows. They prefetch weight rows 4 ahead (`tile_prefetch`, :132). **Determinism rule:** an output's arithmetic does not depend on blocking or team size (header :35-38). The checker enforces it (§3).

**(c) Int8 VNNI** appears only in the zero-point-grid small-M (M ≤ 16) path: `avx_gemm.cpp:485-610`, `zp_dot_plane` using `_mm256_dpbusd_epi32` behind a `__builtin_cpu_supports("avx512vnni")` check (:606). **There is no general int8×int8 GEMM.** The README says their prefill grids "widen codes to f32 rather than multiply as int8" and reach only a third of FMA peak.

### Reported GEMM numbers (all Zen 5, 9950X3D) [read: README]
- Single-thread peaks: FMA avx512 351 GFLOP/s, avx2 175; DRAM triad 42 GB/s; bf16 dot ceiling "about 700 GFLOP/s a core".
- Old driver `gemm_nt` M=512, 2048x2048: 187.8 GFLOP/s at AVX-512 (54% of f32 peak), 30.7 ms at AVX2 (about 140 GFLOP/s).
- Tile/bf16 path, single thread: conv2d-as-GEMM 500–619 GFLOP/s (70–88% of the bf16 ceiling).
- 16 threads: `gemm_nt` bf16 (DiT gate_up, M=1024) **5.2 TFLOP/s at AVX-512 against 0.64 at AVX2**. The AVX2 figure is low because AVX2 runs the generic driver, which forks a region per row block (README "At AVX2 the convolution..."). Joined-weight lm heads at M=64 reach 2.0–2.4 TFLOP/s.
- Decode (memory-bound): `logits_gemm` M=1, 32000x2048 bf16 at 23.7 GB/s on one thread. On 16 threads, lm heads run at 85–102% of a 70 GB/s read stream.
- **No CPU tok/s for 0.8B–3B models anywhere.** Every tok/s in `README.md`, `docs/`, `STRIX_HALOD_RADIANCE.md` is a GPU number (R9700, Strix Halo). [read, grep] To size a CPU decode you have to derive it from the GB/s figures. [inf]

### vs matrixmultiply on Zen 4 [inf]
- matrixmultiply's 8x8 AVX2 kernel uses 8 YMM accumulators, so each k step takes 1 B load and 8 broadcasts for 8 FMAs. Radiance's AVX-512 8x48 tile takes 3 loads and 8 broadcasts for 24 FMAs. That is about 3x fewer loads per FMA, which relieves Zen 4's load ports and leaves the FMA pipes as the limit. It is the only f32 lever on Zen 4.
- **Repacking is our bigger waste, not the kernel.** `gemm_nt_bf16` widens bf16 into a temp f32 buffer, then sgemm packs it again (KC=256, so the A panel is re-read for every NC=1024 block). `par_tiles` makes each output tile repack its own B. Radiance's design decodes the weight **once, in the packing step, straight into the kernel's panel layout**. Adopting that removes one full pass over the weight per forward, even with an f32 kernel.
- matrixmultiply's MC/KC/NC are tiny next to Zen 4's 1 MiB L2. Radiance's constants (256 KiB A panel, 16 MiB super-block) assume a 128 MiB L3. The EPYC 9654 has 32 MiB per 8-core CCD and the 7945HX 32 MiB per CCD, so **retune on port**.

---

## 2. Ranked ports (value × effort)

### #1: bf16 GEMM (`vdpbf16ps`) for frozen-LM forwards. High value, medium effort
- **Take:** `qb_kernel` (`avx_gemm_tile.cpp:343-385`), the pair-panel packer (the copy branch of `qb_codes` :222-262 plus `tr16` :312-337 and the pack loop :608-626), `tile_split` (:68-85), and the KC constants (:148).
- **Replaces:** `seq.rs:269 gemm_nt_bf16` (and through it `gemm_nt_w`/`gemm_nt_ov` at :111/:242, every SmolLM2/3B frozen-forward linear and the chunked LM head), plus `seq.rs:328 gemm_nn_bf16` for the adapter backward through the frozen LM.
- **Gain:** about 2x f32 FMA FLOPs per instruction, half the panel bytes, and no separate widen pass. Their 16-thread result is 8x the AVX2 path, but that compares a tuned tile driver against a weak fallback on Zen 5. On Zen 4 vs our current path, 2–3x is plausible. [inf, measure with `g0_gemm_bench`]
- **Numerics caveat (important):** vdpbf16ps needs **bf16 activations**. Our path keeps x in f32. Rounding x to bf16 changes results to bf16 tolerance; radiance's bar is rel_l2 8e-3 for bf16 gemm (`avx_check.cpp:126`). This has to go through seq.rs's HF-parity tests and be opt-in. If f32-grade activations are needed, an [inf, not in radiance] alternative is to split x = x_hi + x_lo (two bf16) and issue 2 vdpbf16ps per pair. That gives about 16 mantissa bits for twice the instructions: about f32-FMA speed but with half the weight traffic and no widen pass.
- **NN/TN:** the microkernel does not care about layout; only the packer changes. For `gemm_nn_bf16` (dx = dy·W, reduction over W's rows), pack W columns into pairs along n. That is a gather of two rows per pair, not a transpose. Activations (dy) also need bf16 rounding, which is riskier for gradients.
- **Rust notes:** `_mm512_dpbf16_ps`/`__m512bh` are in `core::arch::x86_64`; check they are usable on our nightly with `#[target_feature(enable="avx512f,avx512bf16")]`. `_mm512_load_si512` needs 64-byte alignment, which `Vec<u16>` doesn't give, so use an aligned scratch (radiance's `scratch_raw`, 64-aligned). Write `template<int MR>` as const generics with a `[fn; 9]` table for MR tails, the same as `kQbKernel`.

### #2: Fused "decode in pack" f32 tile GEMM. Medium–high value, medium effort
- **Take:** `tf_kernel` (`avx_gemm_tile.cpp:749-768`, 8x48 AVX-512), `tf_transpose` (:781-842), `td_kernel` for M ≤ 8 (:849-866), and the task split and schedule (:60-128).
- **Replaces:** `seq.rs:296 gemm_nt_f32`, `:363 gemm_nn_f32`, `:903 gemm_tn_acc`, and `modgrad-device/src/backend/cpu.rs:457 sgemm_par`. The last is the registry CPU matmul that `modgrad-autograd` (CTM training, bmm) calls. One kernel covers all three layouts: NT packs by transpose, NN/TN pack by copying rows, since B is already k-major when it is k×n row-major.
- **Gain:** on Zen 4, maybe 1.1–1.4x over matrixmultiply for large shapes [inf]. A bigger gain is plausible for skinny CTM/adapter shapes where matrixmultiply's per-call pack dominates, and for bf16 weights kept in f32 accumulate (decoding bf16 inside the pack keeps today's exact numerics, unlike #1). **Gate this on a measurement:** run `crates/modgrad-lm-memory-bench/src/bin/g0_gemm_bench.rs` with `MODGRAD_BACKEND=cpu`, single thread, to see what fraction of the ~Zen 4 f32 peak (about 32 FLOP/cycle per core) matrixmultiply already reaches. If it is above 75%, only the packing fix pays.
- **Cheaper half-step:** keep matrixmultiply but stop the double copy in `gemm_nt_bf16`/`gemm_nn_bf16`. Hoist `buf` out of the per-chunk closure (thread-local) and use the 16x16 vector widen (`cvt_bf16_to_f32`, `avx_vec.h:173`). [inf, low effort]

### #3: Vector exp / sigmoid / silu. Medium value, very low effort
- **Take:** `vf_exp` (`avx_vec.h:591-648`): Cody-Waite range reduction, a degree-6 Horner polynomial, an exponent-field build for 2^n, clamping, and explicit NaN and underflow-to-0 handling so that a fully masked softmax row stays NaN. Also `vf_sigmoid`/`vf_silu` (:647-653) and the cheaper `vf_exp_t4` (:660+, about 3e-4 error, bf16 outputs only). About 60 lines of `std::arch`.
- **Replaces:** the scalar `.exp()` in attention softmax (`seq.rs:1088, 1153, 1217, 1271, 2720`), SwiGLU (`seq.rs:664, 786, 795`), the CTM gates (`modgrad-compute/src/backend.rs:570, 771, 777`, `neuron.rs:25,39`, `tensor.rs:72,166,231`, `tensor_device.rs:403,738`) and `modgrad-autograd/src/ops.rs:296` (logsumexp). LLVM does not vectorise libm `expf`. [inf]
- **Gain:** the softmax and SwiGLU elementwise work has to go about 10x faster, or it becomes a visible share once the GEMMs speed up. [inf] Their ~1 ulp vs libm stays inside our FD gradchecks. Keep any golden hashes in mind (cf. commit d9b1dd0 re-recorded a hash after an SGEMM change).

### #4: Flash-style online-softmax attention for inference paths. Medium value, medium effort
- **Take:** `libavx/avx_attn.cpp` (header :1-30, `AVX_KV_TILE = 64` :46, one pass with a running max and rescale) for f32. For bf16, `libavx/avx_gen_attn.cpp` (header :1-30, KT=64 keys × QB=32 queries per task, both products as vdpbf16ps broadcasts against packed tiles, P rounded to bf16 like PyTorch CPU flash). They report 444 GFLOP/s on one Zen 5 thread, 64% of the bf16 ceiling.
- **Replaces:** only paths that don't need `probs`, i.e. `TransformerBlock::forward_incremental` (decode via `LayerCache`) and frozen-LM forward-only passes (`forward_seq_logits` :1595, rider/recall evals). **Not** `attn_forward` in training. It fills `BlockSaved.probs` for backward, and radiance has **no attention backward**. A flash backward (recompute P from Q, K and the saved row-logsumexp) would be our own work.
- **Gain:** removes the `[len × len]` probs allocation per (segment, head) and the scalar softmax. Large for long-context inference, none for training until a flash backward exists.

### #5: Correctness harness patterns. High value per line, low effort (see §3)

### #6: Vector bf16↔f32 / f32→bf16 RTNE conversions. Low–medium value, very low effort
- **Take:** `cvt_bf16_to_f32` (`avx_vec.h:173`), `bf16_round_bits` and `cvt_f32_to_bf16` (:205-265, RTNE with the NaN rule). They report 78.7 GB/s f32→bf16 at AVX-512 against 17.9 scalar (README conversion table).
- **Replaces:** `modgrad-transformer/src/tensor.rs:10-14` (`bf16_to_f32`/`f32_to_bf16`, scalar, called per element in the bf16 GEMM widen loops and wherever weights are converted), and the activation rounding #1 needs.

### #7: GDN chunked forward (algorithm, not code). Low now, medium later
- radiance's `libavx/avx_gdn.cpp` is **inference-only**: `gdn_kkt_solve` (:617-700) computes A = (I + strict_lower(diag β · KKᵀ · e^{g_i−g_j}))⁻¹ per chunk by forward substitution. `gdn_chunk_scan` (:702+) is the chunked WY-form scan, and `gdn_recurrent_update` (:942+) the decode step with fused gated RMSNorm. There are no gradients.
- Ours (`crates/modgrad-memory/src/gated_delta.rs`) is a per-tick autograd reference with d×d S, made for FD gradcheck. Nothing ports directly.
- **Worth copying when we write a fast or chunked GDN:**
  - Apply decay per element as e^{g_i−g_j} with i>j, so the exponent is ≤ 0. This is safer than splitting around a per-chunk reference, which they note overflows at long spans (header :9-11).
  - Use forward substitution, l-outer for contiguous vector work, mul+sub (not FMA) for bit-reproducibility (:676-684).
  - L2-norm eps convention: rsqrt(Σx² + 1e-6), no divide by width (header :18-19).
  - The `anchor` vs `per_candidate` state-form contract if we ever speculate.
- Our parameterisation (σ gates on α, β; S_t = α S_{t-1} + β err kᵀ) maps onto theirs with g = log α. [inf]

### #8: rmsnorm and elementwise structure. Low value, low effort
- `libavx/avx_norm.cpp:1-80`: widen the row to f32 scratch once and do both passes from scratch; widen the gain once per launch, not per row; use a 4-accumulator `row_sumsq` tree. They report 48 GB/s for rmsnorm M=512 n=2048 on one Zen 5 thread.
- Our `scaled_rms` (seq.rs, called in `forward_incremental`) is already par_chunks over f32 rows. Gain only if profiling shows it. [inf]

---

## 3. Dispatch and correctness patterns

### ISA dispatch [read: `avx_isa.h:1-30`, `avx_dispatch.cpp:1-80`, `avx_vec.h:42-72`]
- Every kernel TU is compiled 4 times (scalar/AVX/AVX2+FMA/AVX-512 F+BW+DQ+VL), each level in its own inline namespace so the symbols don't collide. A baseline-compiled dispatcher picks the level with `__builtin_cpu_supports` (which also checks XGETBV/OS-enabled ZMM state). `-march=native` appears nowhere. Optional extensions (`avx512bf16`, `avx512vnni`) are checked separately at the call site (`avx_gemm_tile.cpp:700`, `avx_gemm.cpp:606`).
- **For us: don't bother with the 4-level machinery.** `target-cpu=native` and both hosts are Zen 4. Keep one habit: guard bf16/VNNI functions with `is_x86_feature_detected!("avx512bf16")` once (a `OnceLock<bool>`) and keep a scalar or matrixmultiply fallback, the same as `modgrad-compute/src/backend.rs:288` already does for the dot. That covers moving a binary to a non-AVX-512 box (CI, wasm), and the fallback doubles as the test oracle. [inf]
- `avx_isa_force` / `avx_par_force` are exported test-only symbols, not env vars, so a deployment can't change numerics by accident. **The Rust analogue** is a `#[doc(hidden)] pub fn force_path(Path)` used only by tests. [inf]

### Checker [read: `libavx/README.md` "Correctness"; `avx_check.cpp:121-165`; `avx_harness.h:162-200`; `avx_check.h`]
Copy these, in order of value:
1. **Threaded rerun must be byte-identical to serial.** Each case is rerun with every parallel region forced to 4 threads and must reproduce bytes (`parallel_rerun`, `avx_check.h`). Their threading rule: partition only outer loops and never reduce across threads. Our `par_tiles` tiles are disjoint, so this should already hold, but only `gemm_tn_acc` has a serial twin (`seq.rs:922`). Add the same test to every rayon-split GEMM and attention, and to any new kernel.
2. **Guard bytes:** 64 bytes of a pattern on each side of every operand and scratch, checked after launch (`H_GUARD`, `avx_harness.h:162-200`). Our GEMMs write through `SendPtr`/raw pointers, where Rust bounds checks do nothing. A guarded-Vec test wrapper is about 30 lines.
3. **Inputs unchanged:** hash inputs and weights before and after.
4. **Tolerance table keyed by (op prefix, dtype), first match wins** (`avx_check.cpp:124-152`): gemm f32 2e-5, gemm bf16 8e-3, attn f32 1e-4 / bf16 2e-2, rmsnorm f32 1e-6 / bf16 4e-3, default f32 1e-5, bf16 6e-3. Metric is rel_l2, with the **finiteness pattern compared first** and ids compared exactly. These are sensible defaults for a `kernel_check` test module.
5. **Vacuity check:** fail a case whose reference output equals what was drawn (all-zero weights and so on).
6. **Exhaustive narrow-format conversion:** all 65536 bf16 patterns both ways, bit-identical including NaN, subnormals and −0 (`exhaustive_cast`, `avx_check.cpp:432-470`). Cheap, and it would pin `tensor.rs:14 f32_to_bf16` plus any vector replacement (#6).
7. **Zero-row case** must return a shape error and write nothing. Less relevant in Rust (asserts already).
8. Reference oracle = `libref` (scalar, per-element dtype switch). For us the oracle is the existing matrixmultiply/scalar path, kept behind the dispatch.

`tests/avx_check_general.sh` only checks that the checker works as a general host-library checker (coverage reporting, a declining row fails). Nothing to take.

---

## 4. Don't bother

- **Int8 VNNI GEMM as a port:** radiance has no general one (VNNI appears only in the M ≤ 16 zero-point-grid path, `avx_gemm.cpp:485-610`). Our workloads are f32 training and bf16 frozen forwards. An int8 path would be new design plus a quantisation-accuracy study. The only place it might pay is a quantised frozen 3B decode. [inf]
- **The 4-level ISA dispatch / inline-namespace build** (see §3).
- **fp8 / MXFP4 / e2m1 / ParoQuant / zero-point grids / joined planes / codebook MoE decode** (`avx_planes.h`, `avx_moe.cpp`, most of `avx_gemm.cpp` 431-1056, `avx_quant.cpp` Hadamard/Givens quantisers): formats we don't store. Exception if we revisit quantised weights: their lesson that an **fp8 decode by exponent reconstruction beats `vpgatherdd`** (gather 3.8 GB/s vs reconstruction 12.5 GB/s; README "Design choices") applies to our Q4_K path in `modgrad-device/src/kfd/llm.rs`. Use in-register `vpermt2w`/`vpermps` table lookups, not gathers.
- **`gemm_drive`** (the old dot-product driver): superseded by the tile driver. Its register-block sweep is the only useful part, as a lesson: at AVX2, 3x4/4x3 blocks spill and cost 1.9x; wider in N beats wider in M (`avx_gemm.cpp:15-28`).
- **`avx_registry.cpp`** [read header]: op schemas and kernel rows for their plugin ABI, a copy of libref's that must match it exactly (`schema_same`). It has no tunables. This is serving-ABI plumbing with nothing to port.
- **`avx_ngram.cpp`** (E4M3 embedding gather with an io_uring O_DIRECT row cache and CLOCK replacement): solves a GPU-deployment host-gather problem. Our Engram/ngram tables (`modgrad-memory`) are in RAM. The `vpermt2w` 256-entry LUT decode would matter only if we stored rows as E4M3.
- **`avx_lora.cpp`:** runtime-LoRA shrink/expand is a vectorised dot per output, nothing beyond #2. Our overlay path (`gemm_nt_ov`, seq.rs:242) materialises W+ΔW. A low-rank x·Aᵀ·Bᵀ form would be our own algorithmic change, not a port.
- **Paged-KV, speculative rollback, QSA/DSA/MLA/VSA, image/audio/video ops:** serving-engine specifics.
- **The `AVX_L2_PANEL` A-panel blocking:** they measured only about 6% on a 128 MiB L3 (`avx_gemm.cpp:191-203`). Re-measure on the 32 MiB-per-CCD EPYC before trusting either way.

---

## 5. Suggested order of work [inf]
1. Measure `g0_gemm_bench` single-thread and 32/64-thread (MODGRAD_BACKEND=cpu) to get matrixmultiply's fraction of Zen 4 peak. This decides whether #2 is a kernel port or only a packing fix.
2. #3 vector exp plus #6 conversions, with the §3 harness: exhaustive bf16, guard bytes, threaded-rerun tests. About a day.
3. #1 bf16 vdpbf16ps `gemm_nt` for frozen forwards, opt-in, validated against the HF-parity tests at a bf16 tolerance.
4. #2 f32 tile GEMM covering NT/NN/TN behind `sgemm_par` / seq.rs, if step 1 shows headroom.
5. #4 flash attention for `forward_incremental`, later a flash backward if training at long context needs it.
