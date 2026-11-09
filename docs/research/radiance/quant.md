# radiance: quantisation and model container, what modgrad should take

Source: shallow clone at `.../scratchpad/radiance-src/repo` (Apache-2.0; `libquant/lq_ggml_port.*` is
MIT, ggml authors). I only read it: nothing was built or run. Paths below are relative to that repo
unless they start with `crates/` (modgrad).

Tags: **[read path:line]** means I read it in the source. **[inferred]** means my own reasoning or
background knowledge that I did not check against this repo.

---

## Ranked list (value x effort)

| # | Item | Value | Effort | radiance source | modgrad files touched |
|---|---|---|---|---|---|
| 1 | **KL-divergence harness** (record the reference once, score each candidate per position, report the tail) | very high: every later item needs it | low-med (~500 LoC Rust) | `core/kld.h:1-38`, `core/kld.cpp:98-143, 297-331, 574-700, 741-808`, `docs/TOOLS.md:795-856` | new `crates/modgrad-io/src/kld.rs` (or `modgrad-serve`); CPU Gemma4 path `crates/modgrad-device/src/kfd/inference.rs`, `crates/modgrad-gemma/src/rocm_gemma.rs`, `crates/modgrad-io/src/hf_llama.rs` |
| 2 | **GGUF size-consistency test + BF16/Q8_0 dequant** | high (catches K-quant numbering bugs like the one we had; needed for the reference model) | trivial | `docs/qwen3-8-flash-next-gguf-quant-recipes.md:39-45` | `crates/modgrad-device/src/kfd/gguf.rs:12-77, 153-210, 488-505`, `tests/dequant_q4k.rs` |
| 3 | **Fake-quant ("gptqsim") evaluation path**: quantise, decode to f32, KL-score, with no kernel work | high: lets us try any grid or allocation on CPU | low | `libquant/lq_registry.cpp:351-355`, `lq_gptq.cpp:144-145` | `crates/modgrad-io/src/hf_llama.rs` (host f32 `GptModel`), `gguf.rs` quantise/dequantise pairs |
| 4 | **Per-tensor bit allocation from measured KL "prices"** (additive band model, then a knapsack over Q4_K/Q5_K/Q6_K) | high for fitting 12B into 8 GB | med (harness + Q5_K/Q6_K quantisers + GGUF writer) | `docs/IQR.md:42-56, 104-106, 180-184`; `docs/MOE-W4.md:55-59`; `docs/qwen3-8-flash-next-gguf-quant-recipes.md:68-92` | `gguf.rs` (new `quantize_row_q5_k/q6_k`, a GGUF writer), recipe file, kernels unchanged (`rocm_gemma.rs:289-307` already dispatches by dtype) |
| 5 | **imatrix-weighted K-quant search** (llama.cpp `quant_weights`, the diagonal of x xᵀ) | med-high, zero kernel change | low-med | `libquant/lq_ggml_port.h:20-40` (a faithful port of ggml's `make_qkx2/qkx3/qp_quants`), `core/format/imatrix.h:1-30` | `gguf.rs:534-600` (`quantize_sub_block`, `quantize_row_q4_k`); a tap in the host forward |
| 6 | **GPTQ (Rust port), static groups, targeting Q4_K's scales/mins** | high at 4 bits (the Gemma-31B tool-call stall fix) | med-high (Cholesky, Gram tap, ~45 GB of Grams at 31B) | `libquant/lq_gptq.h:1-91`, `lq_gptq.cpp:491-600`, `lq_hess.h:1-81`, `docs/GEMMA4-31B-GPTQ.md` | new `crates/modgrad-io/src/quant/gptq.rs`; Gram tap in the host forward; `gguf.rs` |
| 7 | **Provenance in GGUF KV**: recipe text, per-tensor quantiser+options, calib/eval corpus hash, `created_by` | med (reproducibility; the user's research discipline) | low | `abi/rad_format.h:41-49, 87-89`, `core/format/recipe.h:1-12`, `docs/SPARK25-IQ8R.md:32-56, 103-118` | GGUF writer from item 4; `gguf.rs` metadata reader |
| 8 | **AWQ, folded into the preceding RMSNorm gain** | med (cheaper than GPTQ, kernel-free if folded) | med | `libquant/lq_awq.cpp:1-26` (radiance stores, does not fold) | `hf_llama.rs` / Gemma weight load; norm gains |
| 9 | Hadamard (FWHT128) + GPTQ | high quality per bit, but needs activation-side FWHT in our matvec | high | `docs/MOE-W4.md:79-108, 210-215`, `docs/IQR.md:1-7` | `crates/modgrad-device/src/kfd/llm.rs`, rocm kernels |

### 1. KL harness. Copy it as a test discipline (exact description)

**What it measures** [read `core/kld.h:1-38`, `docs/TOOLS.md:801-820`]:
- `--kld-record DIR` runs the corpus through the **reference** (the bf16 checkpoint) once. `--kld-ref DIR`
  runs a **candidate** over the *stored tokens* (`tokens.i32`, so the candidate never re-tokenises)
  and scores each position's KL(P_ref || Q_cand) over the **whole vocabulary**. One prefill per
  candidate.
- **Corpus**: JSONL, one `{"prompt", "score_from", "source"}` a line. Only `prompt` is required. It
  is tokenised the way the server tokenises a rendered template: control tokens are parsed and
  nothing is prepended (no extra BOS) [read `kld.cpp:321-324`]. The positions scored are
  `[score_from, n-1)`, where the logits at p predict token p+1 [read `kld.h:37-38`]. `source`
  groups the report. The whole corpus file is FNV-1a hashed into the manifest [read `kld.cpp:305-308`].
- **Reference files**: `kld.json` (the manifest, written *last*, so an interrupted run is never read
  and a directory is never overwritten); `tokens.i32`; `logp.f16 [rows, V]` (full log-probs);
  `top.bin [rows,16] {i32 id, f32 logp}` (the 16 most likely tokens kept exactly, since f16 would
  cost ~1e-4 nats on confident rows); `rows.f32 [rows,2]` (the reference's NLL and entropy) [read `kld.h:21-35`].
- **Sparse form** `--kld-top N`: per row, the top-N exact plus the tail mass summed in double from the
  full row (not 1 − head, which would cancel). Both distributions are coarsened to {top-N, one tail
  bucket}. By the data-processing inequality this is a lower bound on the full KL, losing a few
  1e-4 nats on flat rows at N=512. A q_tail of zero is floored at DBL_MIN [read `kld.h:13-19`,
  `kld.cpp:640-698`]. Numbers from the two forms are not comparable [read `TOOLS.md:844-845`].
- **Math**: p is renormalised over the stored row, and KL = A/S − log S with S = Σp and
  A = Σ p(log p − log q) [read `kld.cpp:574-580, 620-631`]. Top-1 agreement uses a tie rule
  (lower id) that matches the candidate's argmax [read `kld.cpp:152-158`].
- **Report**: mean, median, p90, p95, p99, p99.9, p99.99, max (linear-interpolated percentiles,
  numpy's default), top-1 agreement, PPL of the candidate and the reference, and their ratio. It is
  given overall and **per source**, plus a `.rows` file `[positions, 4]` f32 (KL, NLL_q, NLL_p,
  top1) so two candidates can be compared position by position [read `kld.cpp:98-143, 741-808`].
- **Run settings**: speculation off, prefix cache off, the same flags for every candidate, and the
  reference recorded with a bf16 KV cache [read `TOOLS.md:821-833`].
- **Thresholds**: none are hard-coded. They publish distributions, plus counts such as "13 positions
  exceed 1 nat" and "% over 1 nat" [read `SPARK25-IQ8R.md:17`, `GEMMA4-31B-GPTQ.md:103-115`].

**The disciplines worth more than the code**:
1. **Measure the floor first.** Two bf16 implementations already disagree: Flash-Next 0.0399 mean
   KL overall, 0.142 on tool-doc system prompts [read `MOE-W4.md:34-39`]. HF transformers vs their
   engine was mean 0.0195 (median 1e-5) on Gemma-31B [read `GEMMA4-31B-GPTQ.md:72-76`]. For us the
   floor is our CPU Gemma4 vs HF, and our ROCm path vs our CPU path. Trust no quant number below the
   floor [inferred, as it applies to us].
2. **Score the model's own turns separately.** System and user positions are "numerically chaotic"
   and carry most of the mean: 46 of RTN's 50 worst positions were system or user tokens [read
   `GEMMA4-31B-GPTQ.md:77-82`]. Use `score_from` to start at the assistant reply.
3. **The tail is the signal.** The Gemma-31B RTN tool-call stall (`<|"|>` at ~1.0 in bf16 vs 41% in
   RTN) was a single high-KL position with a tiny effect on the mean [read `GEMMA4-31B-GPTQ.md:4-8, 89-97`].
   p99.99 of 83K positions rests on 8 of them, so the corpus needs volume [read `TOOLS.md:818-819`].
4. **Keep the eval corpus disjoint from calibration**, rendered through the chat template, mixed by
   source, with a seeded selection and an n-gram overlap check [read `SPARK25-IQ8R.md:46-56`,
   `GEMMA4-31B-GPTQ.md:29-45`].
5. **Bind provenance**: hash the reference model bytes, binary, corpus and settings into the
   reference, and refuse a reused reference whose binding differs [read `SPARK25-IQ8R.md:103-118`].
- **Unit tests to port** [read `tests/kld_test.cpp:139-454`]: a candidate's scores equal a direct
  double computation; the reference scored against itself is ≈0 (only f16 storage error); the
  sparse form against its own full form is 0; a reference is written once and read only when
  complete; a document with no scorable position is refused; a position fed twice counts once.
- **Where it runs for us** [inferred]: bf16 Gemma-12B (~24 GB) does not fit in 8 GB, so record the
  reference once on CPU (EPYC/bkk07, `MODGRAD_BACKEND=cpu`) in the sparse form (top-128 or 512 plus
  tail is ~1-4 KiB a position; the full 262K vocabulary in f16 is 0.5 MB a position). SmolLM2-360M
  and SmolLM3-3B fit the full form for ~50K positions.

### 2. GGUF size test + reference dequant [read our code; inferred fix]
- radiance's GGUF note warns that "A wrong enum silently mislabels the whole table", and validates
  `Σ ⌈n/block⌉·type_size` against the published file sizes to 4 significant figures [read
  `qwen3-8-flash-next-gguf-quant-recipes.md:39-45`]. Our parser computes `data_offset` with a
  hard-coded 32-byte alignment and does no size check [read `crates/modgrad-device/src/kfd/gguf.rs:204-207`].
  Add a test: the sum of `data_size()` (with padding) equals `file_len − data_offset`, and honour
  `general.alignment`.
- `dequantize_tensor` panics on BF16 and Q8_0 [read `gguf.rs:488-505`]. A BF16 or Q8_0 Gemma GGUF is
  the cheapest reference for item 1, and adding both is trivial.
- Our enum maps the IQ types past 16 to `Unknown` [read `gguf.rs:34-41`]. That is fine as long as an
  unknown type is an error and not a size of 0.

### 3. Fake-quant evaluation (gptqsim-style)
- radiance has `gptqsim`: "gptq on any grid with the decoded values stored as plain bf16 ... measured
  before its reader exists" [read `libquant/lq_registry.cpp:351-355`]. Their bring-up method is to
  quantise, decode, run at 16 bits, and KL-score.
- For us [inferred]: `hf_llama.rs` already gives a host f32 `GptModel` for SmolLM3-3B. Round-trip each
  weight through `quantize_row_q4_k → dequantize_row_q4_k` (and later GPTQ etc.) and KL-score
  against the unquantised model. Item 4's allocator then becomes a CPU experiment, with no GPU and
  no kernels. The same fake-quant weights also serve weight-space reading, since you read exactly
  what the quantised model computes.

### 4. Bit allocation by measured sensitivity (the transferable part of IQR)
- **What IQR does** [read `docs/IQR.md:42-56`]: a mix is chosen by an additive model,
  KL ≈ floor + Σ_bands share_b × (KL of band b's grid − floor). They found the per-band KL
  contributions "add up across bands to within a few percent". Eight bands of eight layers carry
  9/4/8/11/13/12/16/28% of the KL, so **the last layers are most sensitive** and the projections
  within a layer are about equal. The embedding and head are cheap to keep wide.
- V2 and later choose over 24 units (8 bands × gate_up / down / attention projections) and widths
  k=2..7 plus int8 "by an exact Pareto merge" [read `IQR.md:104-106`]. V4 prices each (band,
  projection) by "the KL a width step costs it, measured at the 2/3-, 3/4- and 4/5-bit boundaries
  and shrunk halfway to the model's prices", and bumps one outlier tensor (layer 63 `ffn_gate_up`)
  a width up [read `IQR.md:180-184`].
- **The allocator itself is not in the repo.** A grep of `tools/` and `scripts/` found no
  Pareto, band or price tooling. What ships is recipe files with explicit per-tensor rules
  (`data/recipes/q38-27b-iq4r-v4.recipe`, 308 lines, one line per tensor) and `rad-convert --reuse`,
  which assembles a mix from per-width base converts in minutes [read `IQR.md:84-87`,
  `tools/rad_convert.cpp:355-376`].
- **Independent corroboration**: the MoE study puts text/assistant sensitivity in layers 24-39 and
  finds that 5-bit down projections recover ~80% of what bf16 down projections would [read
  `MOE-W4.md:46-59`]. Unsloth's "UD/XL" GGUFs give layer 2 and layers 46-47 one notch more, and
  push `ffn_down` to Q8_0 on 5 named layers [read `qwen3-8-...-recipes.md:68-80`]. The pattern is
  last layers and down projections first.
- **Our version** [inferred]: (a) with harness item 1, price each (band × {attn_qkv, attn_o,
  gate/up, down}) at Q4_K→Q5_K and Q5_K→Q6_K by raising one unit at a time from an all-Q4_K base;
  (b) solve a knapsack under the VRAM budget (8 GB minus KV and activations); (c) write the GGUF with
  our own quantisers. `rocm_gemma.rs:289-307` already dispatches matvec by each tensor's actual
  dtype (Q4_K/Q5_K/Q6_K), so **no kernel change** is needed. Missing pieces: `quantize_row_q5_k` and
  `quantize_row_q6_k` (we only have Q4_K quantise, `gguf.rs:581`) and a GGUF writer. Use
  `lq_ggml_port.cpp` (MIT) or llama.cpp as the reference for faithful K-quant searches. Caveat:
  K-quant blocks are 256 wide, so a dimension that is not a multiple of 256 falls back (unsloth's
  320-wide tensors fall to Q5_0, `recipes.md:96-99`).
- **Quality vs GGUF K-quants at equal size** [read `IQR.md:58-77, 109-125, 201-217`]: Qwen3.8-27B,
  mean KL against the bf16 model's top-512, on "the competition's private tiers 1+2", bpw including
  embedding and head:

  | ~bpw | GGUF (Unsloth UD) KL | IQR V1 | IQR V4 |
  |---|---|---|---|
  | 6.4 | UD-Q6_K 0.00194 | 0.00123 | 0.00081 |
  | 5.4 | UD-Q5_K_S 0.00428 | 0.00300 | 0.00154 |
  | 4.46 | UD-Q4_K_S 0.01057 | 0.00904 | 0.00444 |
  | 4.13 | UD-IQ4_XS 0.01499 | 0.01327 | 0.00643 |
  | 3.46 | UD-IQ3_S 0.03473 | 0.03043 | 0.01495 |
  | 2.47 | UD-IQ2_S 0.12976 | 0.12234 | 0.06113 |

  V1 (rotation + GPTQ + int8-grid codes + allocation) is 6-37% better than the K-quants. V4
  (trellis codes) is ~2-2.5x better. Caveats: these are their own numbers on a private corpus,
  sparse top-512 KL, one model, not independently checked. The GGUFs were imatrix'd by Unsloth, not
  GPTQ'd [inferred]. **Most of V1's gain needs rotation+GPTQ, and V2-V4's gain needs new trellis
  decode kernels**, so the allocation idea is the only part that transfers cheaply.

### 5. imatrix-weighted K-quant search
- `ggml` quantiser: "A row is quantised by llama.cpp's own quantize_<type> ... with the imatrix's
  column importances as quant_weights". The planes reproduce llama.cpp bit for bit [read
  `libquant/lq_ggml.cpp:1-7, 46-62`]. `lq_ggml_port.h:20-40` lists exactly which ggml routines were
  ported (make_qkx2/qkx3/qp_quants, the per-type `_impl`).
- For us [inferred]: the imatrix is just Σx² per input column. Collect it in the host forward over a
  calibration corpus and pass it to an imatrix-aware `quantize_row_q{4,5,6}_k`. This gives
  llama.cpp-quality quants of *our own* models (SmolLM2/3, fine-tuned riders) without depending on
  third-party GGUFs. Check first whether our `quantize_sub_block` (`gguf.rs:534`) matches
  llama.cpp's `make_qkx2_quants` search. A radiance-style "same weights and imatrix → same bytes as
  llama.cpp" test is the oracle.

### 6. GPTQ
- radiance's GPTQ uses "static groups": scales are fixed from the (transformed) weight before the
  loop, then codes are chosen column by column with the error fed forward through the upper
  Cholesky factor of (H + λI)⁻¹, λ = `damp` × mean diag, default 0.01 [read `lq_gptq.h:1-15, 24-31`,
  `lq_registry.cpp:55`]. The core loop is ~100 lines: blocks of 128 columns, rows parallel, a tail
  update [read `lq_gptq.cpp:556-600`]. Options include `cd=N` coordinate-descent sweeps (~2% more,
  `MOE-W4.md:170`), `rescale` (least-squares row-scale refit), `dyn` (group scale chosen when
  reached), and act order [read `lq_registry.cpp:52-72`].
- The Hessian is H = Σ x xᵀ of each linear's real input, recorded by the engine tap [read
  `lq_hess.h:1-27`, `MOE-W4.md:218-249`]. Practical numbers: "A million tokens is enough for the
  tap's Hessians" (10M beat 1M by <1%); the Spark 4B used only 65,660 tokens [read `MOE-W4.md:245-249`,
  `SPARK25-IQ8R.md:34-40`]. Expert-own Grams from under 4·K rows overfit and are worse than RTN
  [read `lq_hess.h:44-51`]. For Gemma-31B: 45 GB of Grams, a 75-minute convert on a 48-thread EPYC,
  and a factorisation that needs LAPACK, since naive loops take hours per 21504-wide down projection
  [read `GEMMA4-31B-GPTQ.md:20-23, 66-68`].
- Its effect at w4 on Gemma-31B: GPTQ closes 78% (model turns) to 89% (all positions) of the
  RTN→Q8 KL gap, and it fixed the tool-call stall (0/20 stalls vs 10/20) [read `GEMMA4-31B-GPTQ.md:89-126`].
- **Test discipline** [read `MOE-W4.md:357-360`]: test GPTQ "against the objective it minimises",
  Σ e H eᵀ, *not* weight rel-L2. The control is that with no Hessian, gptq must produce rtn's bytes
  exactly. The Gram accumulator test is "launched twice over a seeded buffer" so a store-not-add bug
  shows [read `MOE-W4.md:378-380`].
- **Can it target our Q4_K kernels?** libquant's Grid has a code-domain `zero` but no value-domain
  `min`/`dmin` option [read `lq_quant.h:16-53`; grep of `lq_grid.cpp` shows no min level], and the
  `ggml` quantiser "is not over a grid" [read `lq_registry.cpp:7-8`]. So radiance does **not** GPTQ
  into Q4_K. Our version [inferred, design work]: compute Q4_K's per-sub-block (d·sc, dmin·m) from
  the weight first (static groups, exactly as radiance does), then run the GPTQ loop using
  "nearest q ∈ 0..15 given (scale, min)" as the rounding step. The output is valid Q4_K bytes, so
  kernels do not change. Intel AutoRound reportedly exports GGUF Q4_K this way [inferred, from
  background knowledge, unchecked].
- **Cost on our hardware** [inferred]: SmolLM3-3B (d=2048, d_ff=11008) has a down-proj Gram of
  11008² f32 ≈ 485 MB per layer. The loop is N·K² ≈ 2.5e11 FLOP per down projection, so minutes on
  EPYC. Gemma-12B (d_ff 15360) is ~0.9 GB per down Gram. Recording Grams needs an fp forward. On CPU,
  bf16 12B over ~100K-1M tokens is hours on bkk07. Ranking: imatrix (item 5) < GPTQ on 3B (EPYC,
  overnight at most) < GPTQ on 12B (bkk07 Gram recording).

### 7. Provenance (the useful ideas from `.rad`, carried in GGUF)
- `.rad` header fields `recipe` ("the recipe it was converted with, as text") and `created_by`
  (converter version + source identity) [read `abi/rad_format.h:41-49`]. Each entry records the
  `quantizer` and `options` "k=v,k=v sorted by key" [read `rad_format.h:87-89`], so `rad-info` can
  say what a file holds and `--reuse` can copy tensors whose options match [read `spec.md:590-610`,
  `spec.md:713-720`].
- Recipe syntax: `PATTERN QUANTISER key=value ...`, glob over the whole name, first match wins,
  unmatched tensors keep the source encoding, `$ENV` is expanded *and recorded*, and each rule has
  an origin ("file:12") [read `core/format/recipe.h:1-33`]. A broad pattern that hits a rank-1 tensor
  is declined, not an error [read `lq_quant.h:67-69`].
- For us [inferred]: GGUF supports arbitrary KV, so write `modgrad.recipe`,
  `modgrad.tensor.<name>.quant`, `modgrad.calib.corpus_fnv1a`, and `modgrad.eval.kld_report` into
  the GGUFs item 4 writes. There is no need for a new container.

### 8. AWQ
- radiance's AWQ scales input columns by s_j = a_j^α, with α searched over 20 steps (α=0 is RTN, so
  never worse), then a per-block clip search. Error is the Hessian quadratic form, and a_j =
  sqrt(H_jj) (or the imatrix) [read `lq_awq.cpp:1-24, 47-52`]. It *stores* 1/s as an extra scale
  plane instead of folding it into the preceding norm, because folding "needs the model graph" [read
  `lq_awq.cpp:20-24`].
- For us [inferred]: folding into the RMSNorm gain ahead of q/k/v and gate/up is kernel-free. It
  needs only the diagonal (imatrix), not full Grams, so it is cheaper than GPTQ. It cannot fold into
  `attn_output` or `ffn_down` without touching V or the activation.

### 9. Hadamard rotation (only with GPTQ)
- "On the 27B, Hadamard was 2x worse for RTN int4 ... The rotation is here as the basis an
  error-feedback packer quantises in, so a recipe asks for `transform=fwht128` together with `gptq`,
  not on its own" [read `MOE-W4.md:210-215`]. With GPTQ, act order then makes no difference [read
  `MOE-W4.md:63`].
- It needs the activation rotated by FWHT128 in the kernel (radiance folds it in at no cost because
  its wave mapping already matches) and the 1/128 folded into the weight scale [read `MOE-W4.md:79-108`].
  The Hessian rotates as H → F H F, so a Gram from the unrotated model serves a rotated recipe [read
  `lq_hess.h:5-11`].
- For us [inferred]: new kernel work in `llm.rs` and the ROCm matvecs, and per memory every new
  kernel path goes through remu first. It also destroys the channel basis that weight-space reading
  relies on. Defer.

---

## Don't bother (for now)

- **The `.rad` container itself.** Its advantages are MoE-specific (fixed-stride expert addressing,
  4 KiB movement units for O_DIRECT disk tiers, the expert-popularity profile) [read
  `abi/rad_format.h:1-17, 114-122`, `core/format/radfile.h:107-130`], plus encoding-as-data (`spec.md:497-540`). The
  parts we want (tokenizer, chat template, recipe, provenance) fit in GGUF KV. Two ideas are
  genuinely better but not worth a format switch: the tokenizer baked as interpreter steps rather
  than llama.cpp's hash→enum [read `rad_format.h:126-127`], and a drafter merged under `draft.`
  [read `tools/rad_convert.cpp:347-348`].
- **IQR's trellis codes (V2-V4, `tcq=`, `tcq_code=mad`)** [read `IQR.md:89-171`]. These need new
  GEMM/GEMV decode kernels (LDS tables or a hash per value) and a GPU Viterbi (`lq_tcq_gpu.hip`).
  They give the biggest quality jump, but only after items 1-6 exist.
- **Vector and scalar codebooks** (`iqr-vq*`, `w4nl`/`w5nl`). These need kernel changes, and `w4nl`
  was fitted to Hadamard-rotated weights [read `MOE-W4.md:110-130`].
- **Vocabulary-weighted lm_head** (4 width classes chosen by token probability) [read
  `IQR.md:186-192`]. This is a clever idea, but our Gemma head is a tied Q6_K embedding with a CPU
  fallback. Revisit once the head is the top KL price.
- **ParoQuant** (Adam over Givens angles, then AutoRound) [read `lq_paro.cpp:1-29`]. It needs a
  "givens" activation transform in the kernel and costs more than GPTQ.
- **AutoRound** [read `lq_autoround.cpp:1-18`]. It costs N·K² per step for 200 steps. Try it only
  after GPTQ, and only if GPTQ falls short.
- **MoE items**: protected experts, per-expert Grams, TP alignment of groups, E4M3 scales under a
  fixed 2^-13. None apply to dense 3B-12B on one card.
- **Hadamard without GPTQ** (2x worse for RTN, above).
