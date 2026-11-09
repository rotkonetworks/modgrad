# radiance: what modgrad should take from its engine, KV cache and serving design

Source: shallow clone at `/tmp/claude-1000/-steam-rotko-modgrad/22be569c-4d65-4dab-b8d5-c5fca096b6df/scratchpad/radiance-src/repo` (Apache-2.0, C++20 with a C ABI). Read only. Nothing in it was built or run.
Our side: `/steam/rotko/modgrad`.

Tags: **[read]** means I read it in the source or docs. **[inf]** means it is my inference or extrapolation. **[calc]** means arithmetic on model configs I assumed (SmolLM2-360M: 32 layers, 5 KV heads × 64; Llama-3.2-3B: 28 layers, 8 KV heads × 128). Those configs come from memory and were not checked in this repo.

---

## 0. The answer in one paragraph

radiance never splices KV that was computed under a different prefix. **[read]** Every stored KV byte is tied to its prefix and its position:
- prefix-cache blocks are named by a chained 128-bit hash over all earlier tokens (`core/mem/prefix.h:55-75`, `core/mem/prefix.cpp:29`);
- keys appear to be stored after RoPE **[inf, from the fused op name `qk_norm_rope_gate_kv_store`]**; the read evidence for position-binding is that the chain hash takes `block_begin`, the block's first token position (`prefix.h:75`);
- the host "mirror" used for streaming holds the sequence's own history, addressed by block id (`docs/KV-STREAMING.md` §3.2).

So radiance gives us the **transport** for an episodic KV store: pinned host slots, layer-major gather/scatter, a select→resolve→attend ring with deterministic placement, and tiered lifetimes. It gives us nothing on the **semantics** of position-free keys that work under any prefix. That half is still ours: `NopeLayer`, `MemKv` and `MemPrefix` in `crates/modgrad-transformer/src/seq.rs:440-461` and `crates/modgrad-lm-memory/src/lm.rs:8-36`.

One fact supports our NoPE-only rule **[read]**: GLM-5.3's sparse MLA layers, the ones radiance streams, have no RoPE (`docs/ARCHITECTURES.md:707`).

Of the DeepSeek-style KV tricks, radiance implements none of these: CED (KV from one mid layer), cross-layer KV reuse, FP4 KV. Our `MomentKvRead` (`crates/modgrad-lm-memory/src/kv_read.rs:1-30`) already does CED. **[read]**

---

## 1. Ranked list: general engine and serving (value × effort)

Ordering rule: value per unit effort, with correctness items ahead of speed items at equal ratio.

| # | Item | Value | Effort |
|---|---|---|---|
| 1 | Invariance e2e tests + tiny-checkpoint goldens | high | low |
| 2 | KLD mode (full-vocab reference record, tail percentiles) | high | low-med |
| 3 | Cache salting for any non-token input | high (correctness) | low |
| 4 | Prompt-lookup speculation + pay gate | high (memory workloads) | low |
| 5 | Fix/verify our speculative acceptance (RNG coordinate, reject path) | med | low |
| 6 | Quantised KV: fp8 / per-32-group int4-V | high on 8 GB | med |
| 7 | Chained-hash prefix cache in modgrad-serve | med-high | med |
| 8 | Name-and-refuse discipline + capability probe on `LanguageModel` | med | low |
| 9 | Control vectors in llama.cpp `controlvector` format | low-med | low |
| 10 | Tree verification (`accept_tree`) | low now | low (the host half) |

### 1. Invariance e2e tests and tiny-checkpoint goldens (highest value per hour)
**[read]**
- `tests/tiny_model.h` writes small HF-style checkpoints at test time:
  - seeded noise weights;
  - a `branch` gain so greedy text does not collapse to one token, because a collapsed model hides cross-row bugs;
  - a byte tokenizer, so token positions follow from the text.
- `tests/mktinygolden.py` (run by hand, never by the suite) records the reference forward's top-4 log-probs at every position, plus the FNV-1a hash of the weights. The test refuses a golden made from other weights (`tests/engine_e2e_test.cpp:1149-1196`).
- Tolerance: 0.2 nats, and a near-tie in the reference is allowed to fall either way.
- The invariance tests are the important pattern. Each one asserts that an engine choice "changes no logit":
  - `a_smaller_prefill_chunk_changes_no_logit` (:658)
  - `prefill_span…` (:667)
  - `batching_documents_together…` (:680)
  - `preemption_by_recompute…` (:689)
  - `concurrent_requests_return_what_each_returns_alone` (:1770)
  - `speculation_by_prompt_lookup_returns_the_greedy_tokens` (:1693)
  - `a_prompt_resumed_from_the_prefix_cache_returns_what_a_cold_run_does` (:1811)
  - `runtime_lora_scores_as_the_merged_checkpoint_does` (:944)
- `spec.md` §17 adds `RADIANCE_OP_REPEAT`: run a kernel twice on restored operands and byte-compare, with zero tolerance. It catches unordered reductions and workspace that is assumed to be zeroed.

**For modgrad** (touches `crates/modgrad-transformer/src/seq.rs` tests, `crates/modgrad-lm-memory/src/lm.rs`, `crates/modgrad-gemma`):
- Assert that `forward_incremental` in chunks of 1, 7 and 64 equals `forward_seq`. One version of this exists already ("Equals forward_seq … (tested)", `seq.rs:1023`).
- Assert that `stream()` + `score_cached()` equals `score()`.
- Assert that `MemPrefix` with `bias=0` and memory equal to the real prefix tokens equals the plain prefix forward.
- Assert that the GPU and CPU paths agree within rounding.
- The repeat check suits our ROCm paths, given the async-rocBLAS history.

### 2. KLD mode for every quantised or approximated path
**[read]** `core/kld.h:1-40`:
- `--kld-record` stores the reference's full-vocabulary log-probs as f16, plus an exact top-k (id, f32 log-prob) table, plus NLL and entropy per row.
- `--kld-ref` scores a candidate on the **same token ids**, with no re-tokenisation.
- It reports mean, median, p99, p99.9, p99.99 and max KL, top-1 agreement, and both perplexities.
- Sparse form: the top N exactly plus one bucket for everything else. By the data-processing inequality this is a lower bound on the true KL (it never overstates it).
- `docs/GUIDE.md:944-955` shows the use: the KV-quant layouts below were accepted on KL and top-1, not on how the text looked.

**For modgrad** (`crates/modgrad-gemma`, `crates/modgrad-lm-memory`): one `kld` bin that records a reference (CPU f32 or HF) and scores:
- Gemma Q4_K_S vs f32;
- the GPU path vs the CPU path;
- KV-quant variants;
- **memory-on vs memory-off** on unrelated text. That last one is the "does recall damage the base model" check, and it currently has no standard measure. **[inf]**

### 3. Cache salting: any non-token input is part of the KV key
**[read]** `core/sched/mem_iface.h:393-430`:
- A runtime LoRA's load uid (not its name, because a reload is new weights) enters the block hash chain as one span over the whole sequence.
- So does a control vector's content hash, and so does each image's content key (`MMContentKey`, `prefix.h:68-73`).
- The rule they state: "the hidden states differ, and the cache stores hidden states' consequences."

**For modgrad**: every `LmInputs` field except `prefix` changes the KV of all later tokens: KV read, residual steering, overlays, gates. Any cache we add must therefore key on a digest of them. That covers prefix caching (#7), the episodic KV store, and the `stream()` cache reuse in `lm.rs:275`.
- Recalled episodes become content-keyed spans `(tok_begin, tok_end, episode_id ⊕ store_generation)`. **[inf]**
- Touches `crates/modgrad-lm-memory/src/lm.rs` (LmInputs) and `crates/modgrad-memory/src/episode.rs` (`EpisodeId` already has `slot` + `generation`, which is the right key).

### 4. Prompt-lookup speculation with a pay gate (the drafter that fits our scale and our memory workload)
**[read]** How radiance does it:
- `core/sched/ngram.h:1-60` keeps an incremental, exact, open-addressed n-gram index: about 8 B per token per pattern length, and an O(n) lookup.
- `core/sched/lookup.h:1-40` verifies k drafts only when `E[accepted]·T(R) > tokens·(T(R+k)−T(R))`:
  - T is the measured decode-step time by row count;
  - E[accepted] is tracked per sequence, separately for long matches (≥8 tokens back) and short ones;
  - a proposal that is held back is still scored against what the sequence goes on to emit, so the estimate keeps learning for free.
- `core/sched/draft.h:1-90` adds an adaptive window: per-position smoothed acceptance, prior 0.8, half-life 16, hold 8, 2% hysteresis.
- A lookup draft is a point mass, so accepting when the token equals the target's own draw is distribution-exact at any temperature (`docs/GUIDE.md:1419-1422`).

**For modgrad** **[inf]**:
- In our direction, recalled episodes are pasted into context and answers copy from them. That is exactly where long n-gram matches occur (radiance: "pays where the reply copies its context").
- A 360M–3B decode step on Zen 4 or the 7600M is weight-bandwidth bound, and we measured GEMM at 15.4× GEMV. So k verify rows cost close to one row.
- Touches `crates/modgrad-training/src/inference.rs` (`generate_speculative` already exists) and `crates/modgrad-lm-memory/src/lm.rs::generate*`.
- It needs a `forward_incremental` verify over k rows plus KV rollback. On our `LayerCache` that means truncating `keys`/`values`/`mass`/`rows` **and rolling back `next_pos`**, since rows past the accepted point are simply dropped. **[inf]**

### 5. Check our speculative acceptance against radiance's exactness argument
- **[read]** `core/sample/accept.h:1-30`: token-matching acceptance is exact at T>0 *provided each verified position draws from its own RNG coordinate* (`p.pos = n_out + k`). That way the target's draw at a position does not depend on the draft.
- **[read]** Ours, `crates/modgrad-training/src/inference.rs:127-130`, says token-matching "may differ slightly", and it draws drafts and verifier choices from one shared `sampler` stream (`:150-165`).
- **[read]** The only test, `speculative_matches_normal` (`:279`), uses a perfect drafter, so the reject path is never exercised.
- **[inf, to verify, not a verdict]** On rejection the loop pushes `verifier_choice`, then sets `logits = verified[i]`. The next iteration samples `first` from those same logits, so the same position may be sampled twice unless the closure re-feeds the token. The `VerifyFn` contract is also ambiguous about whether `first` was already consumed.
- Fix:
  - give the sampler a per-position RNG (seeded by `(request_seed, absolute_position)`);
  - add a test with an imperfect drafter that asserts output equals non-speculative output at T=0, and has the same distribution at T>0.

### 6. Quantised KV cache
**[read]** Formats:
- `--kv-cache-dtype fp8`: E4M3 with per-(sequence, head) descales; halves the bytes per token (`docs/GUIDE.md:935`).
- `fp8_v4`: K in E4M3, V as int4. `k6_v4`: K as int6, V as int4. Both use groups of 32 dims with an f16 scale per group (absmax/7 or absmax/31). The exact byte layout is in `abi/rad_builder.h:59-77`.

Measured on Qwen3.8-27B vs bf16 (`docs/GUIDE.md:947-952`): pool size grows with no measurable loss.

| layout | pool vs fp8 | mean KL | top-1 |
|---|---|---|---|
| fp8 | 1.00 | 0.03996 | 94.03% |
| fp8_v4 | +28% | 0.04008 | 94.03% |
| k6_v4 | +46% | 0.03997 | 94.06% |

- Drafter caches stay at fp8.

**For modgrad**:
- `crates/modgrad-transformer/src/kv_cache.rs` (f32 `LayerKv`), `kv_cache_resident.rs`, and `seq.rs::LayerCache` (f32). We are f32 everywhere, so int8 or fp8 per-32-group K/V is 4× before anything clever. **[inf]**
- It matters most for the episodic store, not live decode: see E3 below. Validate with the KLD harness (#2).
- The packed layouts need their own attention kernels. In radiance the streaming path refuses them (`docs/KV-STREAMING.md:104,334`), so start with plain int8 or E4M3 rows plus scales. **[inf]**

### 7. Chained-hash prefix cache in modgrad-serve
**[read]** `core/mem/prefix.h:1-60` and `spec.md` §7.3:
- Blocks are content-hashed with a chained 128-bit hash; a token compare on lookup makes a wrong hit impossible.
- LRU eviction, copy-on-write on fork.
- **`--prefix-resume exact`** resumes only on the cold run's chunk grid, so a hit is bit-identical to a cold run.
- Hit rate "falls off a cliff" above ~75% pool utilisation.
- TTL expiry, stamped per chain, so a shared system prompt lives as long as any user of it.

**For modgrad**:
- `crates/modgrad-serve/src/lib.rs:39-61`: `LanguageModel::generate(messages, …)` has no session, no cache reuse and no log-probs. Every Anthropic/MCP turn re-prefills the whole transcript. **[read]**
- Add an optional `session`/`cache_key`, and cache `Vec<LayerCache>` by chained block hash inside the model impl (`crates/modgrad-gemma/src/serve_model.rs`).
- Also add `score(prompt, continuations) -> logprobs`, so the server can expose the KLD and eval paths. **[inf]**

### 8. Name-and-refuse discipline and a capability probe
**[read]**
- "Nothing unimplemented returns success" (`docs/IMPLEMENTATION.md`, Conventions; `spec.md` §17).
- Each architecture declares its capabilities in a probe (`RadArchProbe::kv_stream_ok`, `control_vector_ok`, `tree_pays`, `chain_pays`). The engine turns a flag off, with one warning naming why, when the model cannot honour it (`docs/KV-STREAMING.md` §4.5).
- A wrong fallback is "fluent but wrong text".

**For modgrad-serve**: add `fn capabilities(&self) -> Caps { kv_read, steering, logprobs, sessions, speculation }` to `LanguageModel`, and refuse unsupported request fields by name rather than ignoring them. Our `NopeLayer::new -> Err(UsesRope)` already follows this style. **[read]/[inf]**

### 9. Control vectors in the llama.cpp `controlvector` GGUF format
**[read]** `core/cvec.h:1-80`:
- Projection mode: `h ← h − s_l (h·v̂_l) v̂_l`.
- The file is validated: `general.architecture == controlvector`, `model_hint`, F32 `direction.<l>` at exactly `n_embd`, and the layer range.
- A sidecar JSON gives `layer_range` and `scale`.
- It is toggled per request and salted into the cache (#3).

**For modgrad**: residual steering in `lm.rs` LmInputs could read and write this format for interop with llama.cpp tooling. Low priority. **[inf]**

### 9b. Gemma 4 traps (for `crates/modgrad-gemma`) [read]
`docs/ARCHITECTURES.md:1313-1345` lists the traps radiance validated against transformers' `modeling_gemma4`. Each one "still produces fluent text" when wrong:
- **Global (full) layers have K = V** (`attention_k_eq_v`). V is the un-normed, un-rotated k projection, RMS-normed with a unit gain. **[inf]** A cache that stores both K and V for those layers holds twice what it needs, which is a real saving on 8 GB.
- **Proportional RoPE is not a partial rotary.** The first 64 frequency pairs of the 512-wide head rotate at θ^(−2j/512), with pair j at channels (j, j+256); the other 192 pairs are at frequency zero. A `rotary_dim` 128 rope is a different function.
- **The embedding scale is sqrt(hidden) rounded to bf16** (53.0, not 53.066 for the 26B). The drafter reads the same scaled embedding.
- **`final_logit_softcapping` 30;** attention scale 1, with q and k RMS-normed per head with a gain and v with none; `layer_scalar` multiplies the residual at the end of every layer.
- **Sliding layers are declared as a FULL KV group**, because a WINDOW group is not prefix-cached. This matters only if #7 lands.
- The router, `per_expert_scale` and two-arm feed-forward traps are MoE-only (26B-A4B) and don't apply to the dense 12B.

**[inf]** Check each one against `crates/modgrad-gemma/src/rocm_gemma.rs` and `crates/modgrad-device/examples/gemma4_run.rs`. The KLD harness (#2) is the instrument that would catch any of them.

### 10. Tree verification (later, only if we ever have a drafter that proposes candidate lattices)
- **[read]** `core/sample/accept.h:51-70`, `accept_tree`, is about 20 lines. From node 0 it takes the lowest-numbered child that matches the target, repeatedly.
- **[read]** The verify uses an ancestor mask (`RadBatch::spec_parent`, `abi/rad_builder.h:818-835`).
- **[read]** `Engine::tree_compact` moves the accepted path's K/V into place in every paged group (`core/engine_draft.cpp:199-215`).
- **[read]** Measured gain over the chain: +7% single stream and +6-9% aggregate on 4× R9700 (`arch/common/rad_gemma4_dflash.h:191-194`).
- **[inf]** Small gain, and it only pays with a block drafter we don't have.

---

## 2. For the episodic memory direction

Goal: an append-only episodic store recalled into context as text or KV; slow consolidation; DeepSeek-style KV tiering.

### E1. Two tiers by read density (resident index, host KV body) [read pattern, inf application]
**[read]** `docs/KV-STREAMING.md` §2, §3.1; `docs/QSA.md` "Block keys":
- The indexer's block keys are read in full every step, so they **stay resident**. They cost 64 B per token per QSA layer, about 3% of the main KV.
- The main KV is read sparsely (top-512 blocks), so it **streams** from a pinned host mirror.
- The rule they write down: a group read densely every step cannot stream.

**[inf]** For us:
- Keep a small, dense, VRAM-resident (or L3-resident) *episode key* table. That is our index (`episode.rs`) or a QSA-style pooled key.
- Keep the episodes' KV bodies (or CED moment rows) in pinned host memory, and copy in only the selected ones.
- Rough sizes **[calc]**:
  - SmolLM2-360M full KV is about 40 KiB per token in bf16;
  - a 100-token episode is about 4 MiB, so 1000 episodes is about 4 GB;
  - one mid layer (CED/`MomentKvRead`) is 1/32 of that, about 128 KiB per episode;
  - at int8, about 64 KiB per episode, so 100k episodes is about 6 GB of host RAM.
- That makes CED + int8 + host tier the combination that makes a large store fit.

### E2. `kv_resolve`: select → resolve into a VRAM ring → attend over slot ids [read]
**[read]** `docs/KV-STREAMING.md` §3.3-3.4; oracle in `libref/ref_kvstream.cpp:94-292`. The contract, in order:
1. bump the epoch;
2. look up every selected block (a hit stamps its slot and bumps a 2-bit heat counter);
3. sort misses **ascending by id** (this is what makes it deterministic);
4. pick a victim: the block's own slot, else a free slot, else a CLOCK sweep over heat that never takes a slot stamped in this call;
5. re-point the maps;
6. copy the bytes;
7. rewrite the selection as ring slots.

Two more rules:
- **Overflow** (the selection union doesn't fit) writes slot 0, a defined address, latches a flag, and fails the request by name. It never reads past the ring.
- **Writer rule**: the store writes the host mirror always and the ring slot only when resident, so nothing ever needs invalidating.

**[inf]** This is the template for splicing recalled episodes' KV "cheaply":
- the episodic recall emits episode ids;
- a resolve keeps hot episodes resident in a fixed VRAM ring (frequent identity/time/place episodes stay; see project_identity_time_place);
- attention reads ring slots through `MemKv`/`MemPrefix`.

Touches `crates/modgrad-memory/src/episode.rs` (ids), `crates/modgrad-lm-memory/src/kv_read.rs` and `recall.rs`, and `crates/modgrad-transformer/src/kv_cache_resident.rs` (ring buffer). Write the libref-style serial oracle first and test the device form against it.

### E3. Layer-major gather/scatter and fixed-slot pinned arena [read]
**[read]**
- `core/mem/hostarena.h`: fixed-size pinned slots and a bitmap allocator. Slots allocated together get consecutive ids, so a batch crosses PCIe as one strided copy.
- `core/mem/kvtier.h:30-40`: the pool is layer-major, so a logical block is n_layers small fragments. The unit of transfer is "one layer of many blocks": `gather_rows`/`scatter_rows`, one launch per (group, layer).
- They warn that per-block copies make the driver call rate the cost.

**[inf]** Episodes are fixed-size objects if stored at a fixed row budget (CED moments already are), so a bitmap arena fits. Batch recall copies per layer, not per episode. That also matches our "sync every ~256 rocBLAS calls" constraint.

### E4. Tiered KV lifetimes: copy-on-idle, free-on-demand, TTL, depth-weighted value [read]
**[read]** `core/mem/kvtier.h:1-30` and `spec.md` §7.3 "Idle session tiers":
- A finished turn is copied to host at once and keeps its VRAM copy (it is then "clean").
- The VRAM is given up only when something wants it.
- A restore keeps the host copy, so the next turn copies only what it added.
- Among equally old entries, the deeper block in the chain is worth less, so a conversation larger than the tier keeps its *start*.
- Every entry expires after `--prefix-cache-ttl`.
- No disk tier: "written at the prefill rate to save re-prefills only for what outgrows VRAM and host memory together."

**[inf]** This maps onto DeepSeek's tiered KV lifetimes:
- live context = VRAM;
- recent sessions = host, clean copies;
- the episodic store = host/disk, append-only;
- consolidation = weights.

Unlike radiance, our episodic tier *should* persist to disk, because it is memory, not a cache. Keep its write off the step path.

### E5. Geometric-backoff snapshot retention for recurrent (CTM) state [read]
**[read]** `core/mem/prefix.h:105-160`:
- Recurrent state can't be snapshotted per block (144 MiB per sequence on Qwen3.5), so it is checkpointed at an interval, and retention is a policy class.
- `GeometricBackoff`: at each scale S = interval·2^k, keep the shallowest checkpoint in the tip's bucket and in the bucket before it. That is about log2(n)+2 snapshots per session, and a divergence d tokens back resumes less than max(2d, 2·interval) below it.
- Measured contrast: tip-only made 5 of 8 sessions run unspeculated.

**[inf]**
- Our organism is a recurrent CTM, so its synch/state is exactly this kind of object. Retain CTM state snapshots per conversation with this ladder, and resume a rewritten turn from the nearest snapshot.
- The same ladder is a principled schedule for *which moments to keep* as episodes from a long stream: dense near now, logarithmic into the past. That is a tiered-lifetime rule with a proven resume bound.
- Touches `crates/modgrad-ctm`, `crates/modgrad-lm-memory/src/moments.rs`, and `crates/modgrad-memory/src/episode.rs` (eviction currently uses `strength × recency`).

### E6. QSA indexer as a candidate retrieval key and a hard-top-k read [read mechanism, inf relevance]
**[read]** `docs/QSA.md` "Computation":
- Per 4-token block: a mean-pooled raw key, then k-layernorm, then RoPE at the block's first position, giving a 128-d block key (computed once, then permanent).
- Per query: `score_b = Σ_{4 heads} relu(q_h·k_b)/√128`, keep the top 512 blocks plus the incomplete tail, attend only to those.
- Exact (bit for bit) below 2051 tokens, because top-k then covers everything.
- The indexer weights are trained (`index_qk_proj`, `q/k_layernorm`).
- GLM's DSA variant pools 4 keys to 1, Hadamard-rotates, and stores E4M3 plus a scale per page (`docs/ARCHITECTURES.md:711-713,766`).

**[inf]** Two links to our results:
1. FC-1/E24 say the bottleneck is the retrieval key: the kWTA index loses graded similarity, 13% vs 78% cosine. A learned, multi-head ReLU-dot block key with hard top-k is the obvious next candidate key. Training-free variants (score blocks with the layer's own q against pooled K) are worth a try first.
2. E23 says the bank forgets by **read-time competition in the soft-attention read**. QSA's hard top-k removes the unselected rows from the softmax entirely: selected-set attention, not soft attention over everything. A recall read that selects k episodes *before* the softmax should cut that interference.

Test discipline to copy: the exactness bound. With k ≥ #episodes, the sparse read must equal the dense `MemPrefix` read bit for bit (`QSA.md` "Exactness bound", "Checking"). Also: any two forms of the selection must produce the same bytes, because softmax summation order changes the result.

### E7. Content-keyed spans for spliced episodes in the cache [read pattern, inf application]
**[read]** `MMContentKey` (`core/mem/prefix.h:68-75`, `core/sched/mem_iface.h:421-430`):
- Image placeholder tokens are identical for every picture, so each run's *content key* is mixed into the chained hash.
- Result: the same picture at the same place hits, and two pictures never alias.

**[inf]**
- Text recall: if recalled episodes are pasted as text in a **stable order** (by episode id or time) right after the system prompt, the chained hash reuses `[system][ep A][ep B]` KV across turns. Only a changed recall set re-prefills.
- KV recall: the spliced rows are a span keyed by `(episode_id, generation, encoder/read version)`. `EncoderId` in `episode.rs:32` is already the right version field.

### E8. R-SWA "reference + ring" as a KV lifetime shape [read]
**[read]** `core/mem/kv.h:65-100` (`SeqWindow`):
- A per-sequence runtime window keeps the whole prefill as a never-recycled **reference** and appends decode tokens into a W-token **ring** right after it.
- RoPE positions keep increasing.
- Such sequences are excluded from prefix caching, forking and speculative rollback.

**[inf]** This is the shape of "recalled episodes plus system prompt fixed, live conversation in a bounded ring". It fits a small-VRAM organism that runs forever. Our `CachePolicy::WindowHeavy` (`lm.rs:39-50`) is the H2O variant; a reference+ring policy is about a 20-line addition.

### E9. Hot-swapping consolidated weights: LoRA slot life-cycle [read]
**[read]** `core/lora/slots.h:1-98`:
- Slot states: free → loaded → draining (in use when unloaded; no new request may name it) → free (cooling for `kSlotCoolRounds=3` step-loop rounds, because a step that read it may still be on the GPU).
- A fresh uid per load keys the prefix cache.
- `runtime_lora_scores_as_the_merged_checkpoint_does` (`tests/engine_e2e_test.cpp:944`) is the equivalence test.

**[inf]** Night consolidation produces weight deltas (`WeightOverlay` is imported in `lm.rs:5`; S1 null-space writes). Swapping a new overlay under a live server needs exactly this: uid-keyed cache salting (#3), drain, and a cool-down before reuse on GPU. Apply it with the equivalence test "overlay applied at runtime = merged weights".

---

## 3. Speculative decoding: mechanism, numbers, fit

**Mechanism [read]** (`spec.md` §10, `core/engine_draft.cpp:1-6`):
- The drafter is declared by the target's plugin. "Kind is a shape": SERIAL (MTP/EAGLE, `depth` dependent passes) or BLOCK (DFlash/DFlash2/DSpark: a context pass, then one pass that denoises the anchor plus block−1 mask tokens over the trunk's hidden states tapped at chosen layers).
- Acceptance is by agreement with the target's own token.
- Rejection: paged KV truncates; recurrent state rolls back by a read offset.
- DFlash2 trees: best-first over the candidate lattice by path probability (`arch/common/rad_block_dflash2.h:134-140`).
- `--draft-coupling` samples proposals from the drafter's top-8 and maximally couples the target's draw. The output distribution is unchanged (`docs/GUIDE.md:2166`).

**Numbers [read]** — none are at our scale:
- DFlash2 on a 35B-A3B MoE: ~49% acceptance at depth 7, 1.40× over its MTP head (393 vs 282 tok/s, 2× R9700; `docs/ARCHITECTURES.md:449-452`).
- Gemma 3 27B + custom-trained DFlash2: 3.3 tokens per verify, 152 vs 56 tok/s per stream (`docs/ARCHITECTURES.md:1732-1734`).
- Gemma 4 DFlash on prose: about a third of drafts accepted, about 2 tokens per step (`:1610`).
- GLM-5.3 MTP at TP8: acceptance 0.60–0.65 (`:971`).
- Trees: +4–9%. Coupling: +8–18% at T=1, −4% at T=0.3.
- DSpark: explicitly "not measured yet" (`:200`).
- Prompt lookup on a MoE: 5 verify rows cost 32 ms against 13.5 ms for a plain step, which is why the gate exists (`core/sched/lookup.h:4`).

**Fit for 0.36B–3B on one 7600M / Zen 4 [inf]**:
- Don't extrapolate those acceptance figures.
- What carries over is the cost model: when a step is weight-bound, k verify rows cost about one. Our dense small models should verify more cheaply than radiance's MoE.
- No MTP or DFlash head ships for SmolLM/Llama-3.2. Training a DFlash2 drafter (NeMo `TrainDFlash2Recipe` style) is a project and is not worth it before prompt lookup.
- **Do prompt lookup + the pay gate + per-position adaptive window first (#4).** It needs no model and pays exactly on recall-and-copy answers.

---

## 4. Plugin ABI and test discipline: what to take, what not

Take:
- name-and-refuse;
- capability probes (#8);
- kernel *band constraints* (a kernel declares the M/K band it is correct for; "test the whole concurrency ladder, not C=1", `docs/PLUGIN.md:96-99`);
- the reference library as **oracle**, and as a fallback only by opt-in (`--debug-accept-reference-kernels`; otherwise a reference fallback is fatal, `spec.md` §17);
- the in-engine per-op oracle on the engine's real shapes (`core/runtime/oracle.cpp:33-35`, `RADIANCE_OP_ORACLE`);
- red-zone poisoned margins in kernel tests (`docs/PLUGIN.md:262-264`).

These suit our ROCm/KFD defensive-programming rules, especially red zones, since RDNA3 has no device ASan (radiance notes it needs xnack+).

Don't take: the C ABI, the layout fingerprint, or the per-model architecture `.so` plugins. Our trait-based Rust crates already give a typed boundary, and we have one model family at a time.

---

## 5. Don't bother

- **KV streaming as a serving feature.** It pays only with indexer-selected attention (`KV-STREAMING.md` §2). Its floor is 32 768 tokens (`core/kvstream/plan.h:98`), and at 0.36B–3B the whole live KV fits in VRAM. Take its components for the episodic store (E1–E3), not the feature.
- **Kernels writing in place to host-mapped memory** (`KV-STREAMING.md` §3.2, §6.2). It is their "first in-place device writer of mapped host memory", pinned by a dedicated coherence test. On gfx1102 with our crash history, copy explicitly instead.
- **AQL queue ownership, `hipLaunchKernel` interposition, DMA-list rides, chained launches** (`docs/IMPLEMENTATION.md`; `KV-STREAMING.md` §5.3). We are on HIP/rocBLAS, and KFD is retired.
- **Tensor parallelism, collectives, the uneven-rank slot layout** (`kvtier`/`TierExec` TP sections). One GPU.
- **MoE expert placement, the heat engine and the mover** (`core/place/heat.h`: LFU-with-decay expert residency from router histograms). Dense models.
- **Multimodal processors, image/video/audio generation, mHC, Sinkhorn.**
- **The packed `fp8_v4`/`k6_v4` layouts verbatim.** Take the idea (per-32-group scales); plain int8 is enough at our scale and needs no custom attention kernel.
- **GDN-style linear-state replay between checkpoints and chunk-grid "exact resume".** Adopt only if the prefix cache (#7) lands and bit-exact resume matters.
- **DSpark, Markov-head drafters, draft coupling, trees.** Unmeasured upstream, or small gains that need a trained block drafter.
- **YaRN** (`docs/YARN.md`). Our contexts are far below the training window.
- **The LoRA PEFT site mapper** (`core/lora/lora.h`: fused-weight row parts, shard spans). Only the slot life-cycle (E9) matters to us.
- **Dashboard, `/metrics` naming, cgroup-aware pinning checks** (`core/engine_hostmem.h`). Nice to have only; the `lockable_room` idea (check RLIMIT_MEMLOCK and cgroup room before pinning a big episodic arena) is worth one function if the host arena gets large.

## 6. Not reviewed (named gaps)

Skimmed or not read, so absence of findings here does not mean nothing is there:
- `core/server/` beyond three headers. Read **[read]**:
  - `json_partial.h`: a tool call is reported only if its arguments parse whole, otherwise it is returned as content; streamed fragments end on a UTF-8 boundary;
  - `sink.h`: a lock-free SPSC token ring from the scheduler to the HTTP thread, carrying tokens rather than text, with detokenisation on the HTTP thread;
  - `iface.h`: the server is written against pure-virtual interfaces, so every endpoint is tested against a fake scheduler with no port or model.
  - **[inf]** All three are cheap wins for `crates/modgrad-serve/src/lib.rs`: the tool-call rule, the UTF-8 boundary, and fake-model endpoint tests.
- `core/sched/scheduler.cpp` (continuous batching, preemption).
- `core/sample/` grammar and GBNF.
- `core/runtime/` beyond `oracle.cpp`.
- `docs/ARCHITECTURES.md` beyond the drafter, Gemma, QSA and GLM sections.

## 7. Not in radiance (state of absence) [read]

These do not appear in the parts I read:
- position-independent KV reuse (CacheBlend-style);
- re-rotating stored keys to a new position — our `MemPrefix` stores pre-RoPE keys and rotates them at 0..n, which is the right approach and goes beyond radiance;
- CED, cross-layer KV sharing, FP4 KV;
- any learned or consolidating memory.
