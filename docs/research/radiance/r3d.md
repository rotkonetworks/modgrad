# radiance `libr3d` (RDNA3 / gfx11) — what modgrad should take

Source: shallow clone at `.../scratchpad/radiance-src/repo` (Apache-2.0). Read-only; nothing built or run.
`R/` = radiance repo root, `M/` = `/steam/rotko/modgrad`.
Tags: **[read]** = stated in source/docs; **[inferred]** = my reading or extrapolation; **[unmeasured]** = nobody has numbers for our case.

## 0. Context that frames everything

- libr3d covers gfx1100..gfx1153 + `gfx11-generic`, with **one code object per family** (`R/libr3d/README.md:3-23`). **The libr3d development card is a gfx1102 with 32 CU** (`R/libr3d/r3d_fp8_dequant.h:6`: "gfx1102, 32 CU"), so the same chip class and CU count as our RX 7600M XT. Several rows say "verified N/N on gfx1102" (`README.md:354-380`). This makes their gfx1102 notes unusually transferable. [read]
- The `r3dh_*` files (GDN, WMMA fragment layer) are libhalo's (gfx1151, RDNA 3.5) kernels, renamed. They "compile for gfx11-generic unchanged", but **every measurement is on gfx1151** (`README.md:415-419`, `r3dh_gdn_chunk_scan.hip:1-3`). [read]
- **For M=1, radiance's position is WMMA ≈ dot2.** `r3d_common.h:13-17`: WMMA "runs at the same rate as paired dot2 (about 2 TFLOP/s each on the tested part)". The README (`:199-204`) says WMMA is about 2× the ALU FMA rate and wins at prefill heights; at decode the two are close. (The two docs disagree a little; the README is newer and says WMMA wins at prefill.) WMMA matters at **M = 17..127**. [read]
- modgrad today: `M/crates/modgrad-gemma/src/rocm_gemma.rs` decodes with Q4_K/Q5_K/Q6_K **matvec** (`:304-307`) and `sdpa_decode` with an f32 KV cache (`:468`). `generate()` prefills **token by token** through `forward_token` (`:312, :369`). There is no batched prefill and no WMMA anywhere in `M/crates/modgrad-device/kernels/*.hip`. [read]
- Gemma head_dim is **256** (512 on global layers via key_length; `M/crates/modgrad-device/src/kfd/inference.rs:67,129-141`). radiance's attention is hard-wired to head_dim 128, so it is not a port candidate. [read]
- modgrad already has the loading path: `M/crates/modgrad-device/src/backend/sheaf_hip.rs` uses `hipcc --genco --offload-arch=gfx1102` (`M/crates/modgrad-device/build.rs:94-95`) plus `hipModuleLoadData`/`hipModuleLaunchKernel`. [read]

---

## 1. Ranked list (value × effort)

Ranked by what fixes our known pain first (hangs, Xorg crashes, silent wrong results), then by throughput.

### #1 — gfx1102 miscompile / hardware-trap catalog → audit our 16 `.hip` files  (value: very high, effort: low)

radiance hit and documented these on gfx1102 (or gfx11). Each one is silent wrong output or a hang, not a compile error. All [read]:

| trap | where documented | workaround they use |
|---|---|---|
| **A DPP exchange inside a loop body miscompiles on gfx1102**: a non-first wave drops out of the loop. Also affects DPP wave reductions (max/sum/min) and DPP row-shift scans. | `R/libr3d/r3d_had_quant_act_i8.hip:15-19`, `r3d_moe_router_topk_bf16.hip:9-15`, `r3d_moe_scatter.hip:14-22,88` | Hoist the DPP out of loops (single-block form), or do the reduction/scan through LDS. They call it "the same bug as the GDN recurrent kernel". |
| A strided `for (i = tid; i < n; i += blockDim)` stage loop gets **wave-specialised at small blocks and the upper wave's iterations vanish** (wave-1 rows came back NaN). | `R/libr3d/r3d_gemm_w4a16_nt_m64.hip:41-45, 225-230` | Use a count loop with a per-iteration guard. |
| **A misaligned `ds_load_b128` returns garbage silently**, "only for some register allocations". Row pitches of 136 B / 264 B put odd rows 8 B off a 16-B boundary. | `R/libr3d/r3dh_gdn_chunk_scan.hip:80-87` | LDS row pitches must be multiples of 16 B wherever a lane does 16-byte LDS reads. |
| A bare `__syncthreads()` gets **LDS traffic reordered across it** in unrolled straight-line code. | `R/libr3d/r3d_gemm_w4a16_nt_m64.hip:125-131`, `r3d_rmsnorm_quant_i8.hip:28` | `#define BARRIER() do{ __syncthreads(); asm volatile("" ::: "memory"); }while(0)` |
| Shifting a dword array by a byte amount miscompiles. | `R/libr3d/r3d_gemm_inta8.hip:172-175` | Load the 16-bit window at its own address. |
| A HIP `uint4` array carried across a loop **stays in scratch**. | `R/libr3d/r3d_common.h:62-66` | `typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));` |
| The 0x6400 f16 offset trick in packed half pairs **loses registers across an unrolled WMMA chain**. | `R/libr3d/r3d_gemm_w4a16_nt_m64.hip:94-105` | Subtract in integers, then convert once per element. |
| Too many WMMA accumulators (`npw==4 && mb>1` at 128 VGPR) make the **A-fragment loads collapse**, and half the rows come back NaN. | `r3d_gemm_w4a16_nt_m64.hip:59-64, 431` | The launcher refuses that point. |
| Reading a 16-bit WMMA accumulator through a union bit-cast returns the **stale srcC** (the tile reads back as 0). Mixing f32-acc and 16-bit-acc builtins behind a runtime `if` zeroes the 16-bit path. | `R/libr3d/README.md:479-484`, `r3d_moe_gemm_fp8_f32scale.hip:81` | Use a value conversion, and `if constexpr` (separate instantiations). |
| `-ffp-contract=off` on every HIP source, or the results cannot match a reference. | `README.md:486-489` | Set it library-wide. |
| Wave64 builds compute garbage for wave32 code. | `r3d_common.h:52-56` | Add an `#error` guard on `__AMDGCN_WAVEFRONT_SIZE != 32`. |
| `__builtin_amdgcn_cvt_pk_f16_fp8` compiles on gfx1102 but expands to software (about 100 instructions per 8 codes). | `R/libr3d/r3d_fp8_dequant.h:3-6` | Use a 256-entry LDS table. |
| gfx11 SGPR budget does not follow waves/SIMD. A TU whose kernel spills SGPRs and also needs a private segment **fails to launch** ("operation cannot be performed in the present state"). | `R/libr3d/r3d_attn_paged_h128.hip:80-92` | — |

**Action:** grep `M/crates/modgrad-device/kernels/*.hip` for `__shfl_xor`/`__shfl`/DPP inside `for` loops, strided `tid` stage loops, `__syncthreads()` without a memory clobber, `uint4` arrays, and LDS pitches. Add `-ffp-contract=off` and the wave32 guard to `M/crates/modgrad-device/build.rs`. Candidates [inferred, not yet inspected]: `sdpa_decode_flash.hip`, `matvec_q4k_dp4a.hip` (warp-shuffle reduction), `rms_norm.hip`, `transformer_ops.hip`.

### #2 — Validation-harness hardening (value: high, effort: low–medium)

All [read]:
- **Poisoned guard margins.** Every device allocation gets a poisoned 256-byte margin on each side, checked after the launch. This is their stand-in for ASan, which needs `xnack+`, and RDNA reports `XNACK enabled: NO` (`R/docs/KERNELS.md:11357-11368`). It catches OOB *writes* only. → Add a debug mode to `M/crates/modgrad-device/src/backend/rocm.rs` `HipBuffer` alloc (over-allocate, fill, verify after sync).
- **Poison fresh allocations** (`RADIANCE_DEBUG_POISON_ALLOC=B`, with an ordinal range for bisecting). A read-before-write then shows as garbage instead of lucky zeros (`R/core/device/dispatch.cpp:131-139, 440-460`). → Same place.
- **One child process per kernel case** (`posix_spawn` + re-exec `--case <name>`). A GPU page fault aborts ROCr, so isolation makes the fault name its row and lets the run continue (`R/libr3d/r3d_selftest.cpp:30-35, 3031-3036`). → modgrad's GPU tests could run each kernel test as its own process (e.g. `cargo test -- --test-threads=1 --exact` per test from a driver script). [inferred]
- **Clear `hipGetLastError()` before the launch, read it straight after.** On a refusal, print the grid, block, waves, splits and width chosen (`README.md:585-591`). Otherwise a stale async error is blamed on the wrong launch. → `sheaf_hip.rs::chk` and `rocm.rs` launch wrappers.
- **Launcher refuses, never clamps.** Constraints are a table (`C_GE/C_LE/C_DIV`, e.g. `R/libr3d/r3d_rows.cpp:1282`), and the launcher returns -1 for null pointers, -2 for unsupported shapes, -4 for launch failure (`r3d_gemm_bf16_nt_m64_wmma.hip:215-240`). This fits our defensive-programming rule. Note that their m64 launcher does not itself check the 16-B alignment its `uint4` weight loads need (`K % 8`). The row table may cover it; I did not verify.
- **Codec exhaustive tests.** bf16/f16 over all 65536 patterns, e4m3 over all 256, and int8 rounding over every tie (`README.md:525-530`). → Cheap to copy for our `dq_f16` in `matvec_q4k_dp4a.hip` and the Q4_K/Q6_K decoders.
- **Mutant test: a check that cannot fail is not a check.** Deliberately wrong kernel libraries must each fail the replay with the right message: tolerance, NaN, unwritten half, write past end, off-by-one id, write into an input (`R/tests/kbench_mutant_test.cpp:1-16`; `R/docs/DEVLOG-decode-floor.md` "Method notes"). → Apply to our gradcheck / CPU-vs-GPU parity tests.
- **CPU reference oracle in the reference's order** (`R/libref/*.cpp`, 22.8k lines), compared as rel_l2 against a per-op tolerance, with accumulation order part of the contract (`README.md:490-501`). We already do CPU-vs-GPU parity, so this is a principle, not a port.
- **Hardware-probe the WMMA layout; don't trust vendor docs.** `R/libr3d/r3dh_wmma.h:21-25` (`bench/wmma_layout_probe.hip`, which is not in this clone).

**remu vs their emulator (Q2 key finding).** Their emulator `R/tests/r4d_emu/emu/` is **source-level**. The `.hip` is compiled as host C++, each GPU thread is a fiber, and barriers/cross-lane ops are checked for deadlock and divergence (`R/tests/r4d_emu/emu/hip/hip_runtime.h:1-4`, `R/tests/CMakeLists.txt:511-534`). It **cannot see compiler miscompiles**, and those dominate the gfx1102 catalog above. remu (ISA-level, runs the real code object) can, so **keep remu as the gate**. But:
- remu's WMMA layout **agrees** with radiance's probed one. A: lane l row l&15 with k = e; B: column l&15; D: `[2e + (l>>4)][l&15]` (`M/extra/remu/src/thread.rs:1774-1800` vs `R/libr3d/r3dh_wmma.h:21-24`). [read, and I traced both]
- remu reads only lanes 0–15 for A/B. The ISA requires lanes 16–31 to replicate (`R/libr3d/r3d_gemm_f16_nt_m16_wmma.hip:19-20`), so **a kernel that fails to replicate passes remu and fails on the card**. → Add a replication assert to remu.
- remu implements WMMA ops 64–66 only (f32←f16, f32←bf16, f16←f16). bf16←bf16, **iu8 and iu4 hit `todo_instr`** (`thread.rs:509-543`). A grep for DPP in remu's sources found nothing, so I infer remu has **no DPP**. Anything using `r3d_xor_lane`/FWHT/DPP reductions or iu8 WMMA cannot be gated through remu today. → Add DPP row_xmask + permlanex16 and iu8 WMMA to remu before porting such kernels.
- A source-level fiber emulator *would* add value for logic bugs (barrier divergence, deadlock) in a card-free CI. It is medium effort; the 445-line `emu.cpp` is a template. [inferred]

### #3 — Queue back-pressure instead of "sync every ~256 calls" (value: high, effort: low)

`R/core/device/aql.cpp:960-990` `reserve()`: before writing a packet, spin on `hsa_queue_load_read_index_scacquire` until `idx + margin - rd <= size`. A full queue then waits instead of overflowing. There is also a progress-aware **stall watchdog**: if no queue read index moves for 5 s, it dumps every queue's write/read index and the kernel name at the read index (`aql.cpp:676-735`). On a GPU memory fault it **maps the fault address and the running kernel's pointer args against live and recently freed allocations**, then exits immediately with no core dump (`aql.cpp:737-760`). [read]

We cannot read rocBLAS's internal queue index. But we can **count our own launches and record a HIP event every N**, and wait only on the event from N-ago. That gives bounded in-flight work without a full `hipDeviceSynchronize`. A watchdog thread printing the last launched kernel name after 5 s is easy in `rocm.rs`. [inferred] The fault-address-to-allocation map pairs naturally with #2's alloc ledger.

**Don't port the AQL backend itself.** It is 4.3k lines of HSA queue ownership that interposes `hipLaunchKernel`. Its numbers explain our dispatch-overhead lesson, though; see §3.

### #4 — W4A16 m64 WMMA GEMM *pattern* → batched prefill for Gemma Q4_K (value: high, effort: medium-high)

`R/libr3d/r3d_gemm_w4a16_nt_m64.hip` (623 lines) [read]:
- **What:** `y[M,N] = a_f16[M,K] @ dequant(w4)[N,K]^T`, M = 1..64, f32 accumulate, bf16 store.
- **Format:** unsigned 4-bit codes, f16 scale + u8 zero per 128 of K, read in container order with no relayout (`:24-28`).
- **Tile:** one wave owns NPW 16-column tiles × MT 16-row tiles and streams the weight once (`:5-8`). A goes through LDS one 16-row tile at a time at a 68-dword pitch, which is bank-conflict-free (`:38-40`). Dequant is integer `code - zero` to f16 (`:94-121`). **The scale is applied to the f32 accumulator at the group end, not folded into the fragment**: folding cancels ~1024·s against ~4·s, about 12% error (`:33-36`). Split-K uses a global scratch plane and a separate reduce kernel in split order (`:47-56`). Tune axes `sk/wv/mb/npw/nt/acc`.
- **gfx1102:** yes, using gfx11 `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32`.
- **Fit for us:** **Q4_K is not this format.** Q4_K has a 256-element super-block with f16 d/dmin and 6-bit scale/min per 32. That is not a lossless repack to per-128 scale+zero. So **take the pattern, not the kernel**. Write a Q4_K variant: decode `d*sc` and `dmin*m` per 32-sub-block, accumulate each 32-k sub-block (two WMMA steps) in its own f32 accumulator, then `acc += d*sc*sub - dmin*m*sum_a`. [inferred design] It enables batched prefill (M = prompt chunk) in `rocm_gemma.rs`, replacing token-by-token `forward_token` for prompts, and speculative verify.
- **Alternative, much cheaper:** `R/libr3d/r3d_dequant_w4_bf16.hip` (90 lines) dequantises the whole weight to bf16 "for the prefill path where W4A8 gains nothing" (`README.md:356-359`). The modgrad equivalent is our existing `dequant_q4k.hip` → f16 + hipBLAS GEMM for prefill. **Measure that first.** The cost is a transient f16 copy of each layer's weights.

### #5 — Skinny bf16/f16 WMMA GEMM (M ≤ 16 and M = 17..127)  (value: medium, effort: low-medium; measure first)

`R/libr3d/r3d_gemm_f16_nt_m16_wmma.hip`, `r3d_gemm_bf16_nt_m16_wmma.hip`, `r3d_gemm_bf16_nt_m64_wmma.hip` (250–300 lines each) [read]:
- **m16:** one wave = one 16×16 output tile. A in LDS (16 × 128 k, 68-dword pitch), B streamed from global with 16 B per lane per step, about 34 VGPR (`f16_m16_wmma.hip:11-52`). The ragged K tail zero-fills the fragment.
- **m64:** MT ∈ {1,2,4} row tiles per block. The B fragment is loaded once per k-step and reused across MT; A comes from global with no LDS. The k-walk is double-buffered in registers. Split-K requires `K % (sk*16) == 0` and reduces in ascending split order (`bf16_nt_m64_wmma.hip:1-27, 100-110`).
- **gfx1102:** yes. 16-bit-accumulate arms are measured on gfx1102 to be imprecise (about 51 abs error after 256 k) with no speed gain. **Use f32 acc only** (`bf16_nt_m64_wmma.hip:80-88`).
- **Fit for us:** this competes with hipBLAS, which we already dispatch to. It only pays if hipBLAS is weak at skinny M on gfx1102 [unmeasured], or if we need a fused epilogue (bias/activation/quant) that hipBLAS cannot do. It is also the simplest **first WMMA kernel to bring up through remu**: f16 → op 64, which remu supports. A good vehicle to validate the layout, the replication assert and the build/launch path before #4. The likely touch points are the CTM batched Linear<D> path / `Op::Matmul*Resident` in `M/crates/modgrad-device/src/backend/rocm.rs`. Our training is f32, so this needs f16/bf16 operands. [inferred]

### #6 — Int8 path on gfx1102: matrix op exists, scalar dot does not  (value: medium, effort: medium)

[read]
- No scalar int8 dot on gfx1102 (`R/libr3d/r3d_gemm_nt_q_w2a8.hip:41-45`). This agrees with our own comment at `M/crates/modgrad-device/kernels/matvec_q4k_dp4a.hip:83`. Radiance's M=1 answer is to **widen to f16 and run `__builtin_amdgcn_fdot2` (v_dot2acc_f32_f16)**. Bias-trick: the f16 bits of `128+x` are `0x5800+8x`, and the bias is removed exactly with `128*a_sum` (`r3d_gemm_nt_q_w2a8.hip:46-52`). Caveat: fdot2 carries about 22 bits of mantissa on integer operands, so sums inexact past 2^20. → A candidate rewrite of `matvec_q4k_dp4a.hip` / `matvec_q6k_dp4a.hip`, if our `__dp4a` currently lowers to scalar emulation [inferred; check the ISA dump].
- **`V_WMMA_I32_16X16X16_IU8` runs natively on gfx11**, with exact i32 sub-sums per 128-group, then `acc += (sub*a_scale)*b_scale` (`R/libr3d/r3d_gemm_inta8_wmma.hip:1-45`). `moe_gemm_w4a4` (int4 widened to int8 on the i32 WMMA) is "bit-exact … verified 4/4 on gfx1102" (`README.md:348-354`). → For M ≥ 16 against our existing Q8_1 activations (`quantize_q8_1_kernel`), this is the exact integer prefill path. **remu cannot gate it** (iu8 is `todo_instr`), so it needs the remu extension from #2 first.

### #7 — Fused RMSNorm + quant, and FWHT (Hadamard) activation quant  (value: medium-low now, effort: low-medium)

[read]
- `R/libr3d/r3d_rmsnorm_quant_i8.hip` (208 lines) fuses post-norm, residual add, scalar, RMSNorm and per-row int8 quant into one dispatch, **byte-identical to the unfused chain** (`:1-22`). It replaces 4–5 dispatches per residual junction in sandwich-norm models. Gemma uses sandwich norms (`rocm_gemma.rs:9`). That matters given dispatch overhead (§3), but only once we have an int8 consumer (#6). It reduces in a fixed partition order, which suits gradcheck parity.
- `R/libr3d/r3d_fwht.h` (55 lines): a wave-local FWHT in registers with no LDS/barrier. VPL = HAD/32 values per lane; in-lane stages, then 5 xor-lane exchanges (masks 1..16). Unnormalised; fold 1/√HAD into the scale. Rationale (`r3d_had_quant_act_i8.hip:1-8`): per-token int8 activations are unusable without rotation, and a block Hadamard makes int8 "several times better than e4m3". **gfx1102 constraint:** DPP in a loop miscompiles, so only the single-block form (K == group == 128) ships (`:15-21`). → Relevant to an int8/fp8 KV or activation-quant path and to the DeepSeek-style FP4/FP8 KV ideas in memory. It needs DPP in remu first.

### #8 — Gated DeltaNet kernels as a *design reference* for TestTimeMemory  (value: medium for the memory roadmap, effort: high to port)

[read] `R/libr3d/r3dh_gdn_chunk_scan.hip` (724 lines), `r3dh_gdn_kkt_solve.hip` (366), `r3dh_gdn_recurrent_update.hip` (1229), reference `R/libref/ref_gdn.cpp:385-910`.
- **Shapes fixed:** head_k = head_v = 128, chunk 64, bf16 in, f32 (or f16) state.
- **kkt_solve:** `A = (I + strict_lower(diag(β) K Kᵀ e^{g_i-g_j}))^-1` per 64-chunk. The gram stays in LDS and is computed once per k-head. The inverse is blocked 16→32→64: fp32 forward substitution on the diagonal blocks, WMMA for the merges (`kkt_solve.hip:6-29`).
- **chunk_scan:** WY recompute, state recurrence and output in one kernel, with the state in WMMA accumulators across chunks (`chunk_scan.hip:6-23`). **Numerics invariant:** form only `e^{g_i-g_j}` (j ≤ i) and `e^{g_last-g_j}`, never a split about a per-chunk reference. The gate span reached 558 nats on real activations, which overflows f32 on one side (`:12-16`). The gfx11 port note: 357–379 VGPR spills fixed by transposed-copy aliasing, 820 → 155 µs on gfx1151 (`:96-110`).
- **recurrent_update (decode):** one thread owns one v-row and half its k range. S·k and S·q are in-lane dots closed by one `lane^1` exchange, and the outer-product update is 64 FMAs with no cross-lane traffic (`recurrent_update.hip:7-30`). State traffic is the whole cost. Non-temporal hints on the state flood help the next GEMM (14.9 → 20.4 µs GEMM slowdown behind a 12 MB write flood; `:51-56`).
- **gfx1102 status: compatible ≠ validated.** The had_quant headers say the **GDN recurrent kernel shares the gfx1102 DPP-in-loop miscompile** (`r3d_had_quant_act_i8.hip:16`). The recurrent kernel uses `r3dh_xor_lane<1..16>` (DPP/permlanex16) in reductions (`recurrent_update.hip:459-735`). Do not lift it blind.
- **Fit:** our learned-write TestTimeMemory (Gated-DeltaNet/Titans; `M/crates/modgrad-memory/LEARNED_WRITE_DESIGN.md`) is the consumer. Take the invariant, the register-resident state layout and the `ref_gdn.cpp` oracle structure. Port the kernel only once we run GDN at k = v = 128 on the GPU.

---

## 2. How they test and validate (Q2, condensed)

1. **Static table checks** with no card needed: unique names, every constraint key is a declared parameter, tunable defaults are legal, layout/relayout pairing, schema equality against `libref.so` (`r3d_selftest.cpp:1-12`, `README.md:531-539`).
2. **Exhaustive codec tests** (`README.md:525-530`).
3. **Every row run on the card** with a minimal valid input from its own `opd_shape`, outputs checked to be finite, **one child process per row** (`r3d_selftest.cpp:20-35`).
4. **Numerical oracle:** `rad-kbench` replays fixtures *recorded from real checkpoints* (real weight bytes) against `libref`. It reports rel_l2 against a per-op tolerance and runs `--all-rows` so untuned arms get covered. A coverage ratchet fails a row that stops being reachable (`README.md:544-574`). "A fixture covers a checkpoint, not the library."
5. **Guard margins + poison fill** (§1 #2).
6. **Source-level SIMT emulator** for card-free CI, with barrier deadlock and divergence detection (`R/tests/r4d_emu/`, `R/tests/halo_emu/`). Emulated tiles are compared against card-verified sibling rows (`R/tests/halo_emu/test_gemm.cpp:1-12`).
7. **Mutant libraries** prove the checker fails (`R/tests/kbench_mutant_test.cpp`).
8. **Hardware layout probe** before trusting any fragment map (`r3dh_wmma.h:21-25`).

What hardens our flow most: #2's guard margins, poison fill, per-test process isolation and error-flag hygiene; the remu replication assert plus DPP/iu8 support; mutant tests for our parity checks; recorded-from-real-GGUF fixtures for Gemma kernels.

## 3. Performance numbers and lessons (Q3)

Device tags matter. Only the **gfx1102** rows are our class of card.
- **gfx1102 (32 CU, their dev card):** the software E4M3 decode makes the M=1 vocab head ALU-bound at about **8× its DRAM floor**, and the LDS table fixes it (`r3d_fp8_dequant.h:3-6`). The sampler prefilter takes 3.6 ms per pass (`r3d_sample_pre_f32.hip:16`). For `moe_gemm_bf16` register budgets, 7 waves with 6 spills beat 5 waves by 38% at the latency-bound middle height, while (16,128) and (64,128) were 7–8% *slower*; "occupancy is a means to hide latency, not a goal" (`r3d_moe_gemm_bf16.hip:36-46`). 16-bit-acc WMMA gives no speedup (+0.05..−0.2%) and large error.
- **gfx1102/gfx11 throughput claim:** WMMA ≈ paired dot2 ≈ 2 TFLOP/s f16 (`r3d_common.h:13-17`). The README says 512 vs ~256 FLOPS/clk/CU (`README.md:202`).
- **Attention (dev card, inferred gfx1102):** decode is issue-starved, at about 15% of VALU slots at 256 sequences and under 4% at 8. Workgroup width is the main lever: at q_len 7, 2 waves take about half the time of 4. s_setprio, waves_per_eu, noinline and a two-stage pipeline did nothing (`r3d_attn_paged_h128.hip:68-98`). But for a ragged prefill step with few rows, four waves beat two (16.7 vs 19.3 ms at 2048 keys; `:1173-1178`).
- **Dispatch overhead** (`R/core/device/aql.cpp:1-28`): `hipLaunchKernel` costs **0.5–1.3 µs host time per dispatch** vs 6 ns for a raw AQL packet. HIP fences every kernel at **system scope, about 0.5 µs of device time** between dependent kernels. At about 1600 dispatches per step that adds up to milliseconds. This is the mechanism behind our "MIOpen per-dispatch overhead exceeds PCIe saved" result. Fusion (#7) and fewer, larger kernels are the lever. [read; the device is not stated, inferred to be general]
- **Not our card:** the launch floor of 2.44 µs back-to-back / 6.12 µs alone is on the R9700 (gfx1201) (`R/docs/KERNELS.md:6299`). The no-launch-cliff measurement is gfx1151 (`r3dh_common.h:315-328`). The GDN timings are gfx1151.
- **Bench method worth copying** (`KERNELS.md:6259-6290`): a gated batch that the host opens only after queuing everything; a keep-alive copy so the clock doesn't drop; discard batches during which a throttler engaged; a distribution-free 95% CI on the median. This matches our SMU-needs-≥10 s / CPU-governor variance lessons.
- **DEVLOG-decode-floor.md** is about server telemetry, not kernels. The transferable bits: "measure the premise first"; "a check that cannot fail is not a check" (delete the emit line and watch the test name it); "like-for-like = same statistic, same instrument, same condition" (which matches our CPU-vs-GPU framing rule). Host-side step brackets under pipelining can contain zero GPU work, so min-of-brackets latches artifacts. Use a window mean with step-level rejection.

## 4. Porting path (Q4)

- **Mechanism:** already in place. Compile each lifted `.hip` with `hipcc --genco --offload-arch=gfx1102 -O3 -ffp-contract=off` in `M/crates/modgrad-device/build.rs`, embed it with `include_bytes!`, and load it with `hipModuleLoadData` as `M/crates/modgrad-device/src/backend/sheaf_hip.rs` does. That file already notes that the static fatbin path drops kernels (adamw.hip), so keep to `--genco`. [read]
- **Name mangling:** radiance's kernels are C++ templates instantiated inside macro launchers (e.g. `R3D_WMT(NTV, MT, ACC)` in `r3d_gemm_bf16_nt_m64_wmma.hip:243-273`, about 12 variants of `gemm_m64_wmma_kernel<NT,MT,SPLIT,ACC>`). From Rust, either add `extern "C" __global__` wrappers per instantiation you need, or read the mangled `.kd` symbols from the code object's metadata. `R/core/device/aql_code.cpp` parses that msgpack note, including the per-kernel `kernarg_size`. Checking `kernarg_size` against our Rust arg struct before the first launch is a cheap defensive check. [read + inferred]
- **Dependencies to strip:** the `r3d_rad_*` shims depend on `rad_abi.h`, `rad_plugin.h`, `rad_planes.h` and `r3d_args.h` (RadArgs/RadTensor). Port the launcher layer (`r3d_<op>(long ptr, int M, …)`) to Rust and drop the shims. Kernel bodies need `r3d_common.h`, `r3d_codecs.h`, `r3d_launch.h` and possibly `r3d_tiling.h`. `R3D_KLAUNCH` is a macro precisely so tests can redirect launches (`r3d_launch.h:1-11`). Replace it with nothing and launch from Rust via `hipModuleLaunchKernel`. [read]
- **Remu gate:** f16/bf16 WMMA kernels (#5, #4) can go through remu now, after adding the lane-replication assert. iu8 (#6) and DPP-dependent kernels (#7, #8) need remu extensions first.
- **Licence (Apache-2.0):** for any lifted file, keep its copyright/attribution header, add a prominent "modified by modgrad" notice per §4(b), and carry the relevant `R/NOTICE` attribution text per §4(d). NOTICE reads "Copyright 2026 Deadcode and the radiance contributors", plus a per-contributor list. A `THIRD_PARTY/radiance/{LICENSE,NOTICE}` in modgrad plus a header comment per ported file covers it. **Verify the provenance of the `r3dh_*` files:** they say "Carried over from the strix-halo-vllm project's libhalo" (`R/libr3d/r3dh_wmma.h:4-5`), and NOTICE's third-party section does not list that project (`R/NOTICE:175-184`, which lists only llama.cpp, nlohmann/json and cpp-httplib under MIT). It is likely the same author, but I did not confirm it.

## 5. Don't bother

- **All fp8 rows** (`gemm_fp8a8_*`, `quant_fp8`, `vocab_bf16` fp8 head, `moe_gemm_q_e4m3`). gfx11 has no fp8 convert, so it is software decode, and we have no fp8 weights.
- **Paged attention h128** (`r3d_attn_paged_h128.hip`). Head_dim 128 / block 16 / gqa 8 / fp8 cache only, and our Gemma is 256/512. It is also dot2, not WMMA. Read its header as a design note (two-pass softmax for bit-reproducibility, lane owns an output row, per-wave LDS broadcast, workgroup width as the lever), nothing more.
- **MoE rows** (router, scatter, gather, grouped GEMMs). There are no MoE models in scope.
- **The AQL backend** (`core/device/aql.cpp`). It is the right idea at 1600 dispatches/step, but 4.3k lines interposing HIP is out of scale for us. Take `reserve()`/watchdog/fault-map ideas only (#3).
- **The tuning infrastructure** (`rad-tune`, impl/sk/wv/mb/npw axes as a cache). It is overkill until we have more than one arm per op.
- **16-bit-accumulate WMMA arms.** Measured on gfx1102: no speed, large error.
- **Samplers, DFlash drafter, QSA, ngram_ids, collectives.** Not our problems.
- **w2a8 / w5a16 / mxfp4 formats.** These are not our quantisation formats.
