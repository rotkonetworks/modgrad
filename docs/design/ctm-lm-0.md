# CTM-LM-0: does a CTM/CMM state carry a specific document into a frozen LM? (pre-registration)

Written 2026-11-02, **before any code for it exists and before any run**. Nothing below has been executed.

It replaces the six-arm sketch in [ctm-lm.md](ctm-lm.md) §7 and keeps that sketch's question. It drops §7's synthetic planted-fact stream: natural text only, as asked. The sketch's lesson from the pilot (472dab2) is now built into the design rather than added as an afterthought.

**Why this serves the goal.** See the keep-the-goal note. The organism is a recurrent CTM/CMM with a persistent state. This is the decisive check of whether that state can carry *content* (this document, not text in general) across a boundary the reader cannot see past.
- A NO stops the CTM-as-memory-writer line for language. The negative is reported as a result.
- A YES is the first CTM next-token result in our records (papers-ctm-cmm.md §C.2: "zero CTM next-token results").

## 0. Gate: the CMM reproduction

CTM-LM-0 runs only after the RESULT section of [cmm-repro.md](cmm-repro.md) is appended, and only on these verdicts (its §4):

| cmm-repro verdict | CTM-LM-0 |
|---|---|
| **REPRODUCED**, or **PARTIALLY REPRODUCED with recall PASS** | runs as registered; arm (b) is "the CMM" |
| PARTIALLY REPRODUCED with recall PARTIAL | arm (b) runs as **"our CMM variant"** and is excluded from the YES rule; (a) vs (c) still decides |
| **NOT REPRODUCED** | **does not run.** cmm-repro §4's one-difference-at-a-time diagnosis comes first; CTM-LM-0 is re-registered afterwards |

The same reproduction also validates the CTM core's paper-faithful options, since its CTM arm is the comparator. Both brain arms therefore use exactly the options cmm-repro tests (`CoreOptions::ctm_paper()` / `cmm_paper()`, `crates/modgrad-ctm/src/cmm/ctm.rs:109–117`). The rider's defaults (Gated residual, learned CMM init, two-stage NLM, depth-1 synapse) are the unverified configuration and are **not** used.

## 1. Frozen LM: SmolLM2-360M, bf16, resident on the RX 7600M XT

**Why this model.**
- It is the only LM on which every piece this test needs has run and been checked:
  - per-block K/V memory prefix with backward (`seq::MemPrefix`, gradchecked);
  - row gradients through the frozen upper blocks (`kv_student_row_grads`, FD-checked);
  - the untrained moment K/V read (E11);
  - the trained CTM rider (C1–C16).
- Resident bf16 weights take **0.72 GB** on the 7600M (`benchmarks/c1_rider_train/log_c12_k4.txt`, "C1_GPU: 0.72 GB resident"). That leaves room for activations at batch 8 × 512 tokens.

**Why not SmolLM3-3B.**
- About 6 GB resident on 8 GB.
- 36 blocks to back-propagate through per target.
- E8 timing: 3.5× faster than CPU, but still about 10× the 360M's cost per token.
- 12 training runs would not fit the budget in §6.

**The 360M ceiling.** It is a weak *reader* of QA (C15). The metric here is the LM's own next-token loss, which needs no reading skill beyond the LM's normal use of context.

**Fixed settings.**
- Tap ℓ = 22: the percept is the hidden state after block 22, the rider/E11 site.
- Memory enters blocks 23–31.
- The LM is frozen: weights are hash-checked before and after every run (invariant 3 of ctm-lm.md §5).

## 2. Unit, read interface, writer arms

### 2.1 Unit

**Window.** A window is n = 8 consecutive segments of C = 64 tokens (512 tokens), all inside one book.

**Writing.** The writer reads segments 0..k in order, carrying its state, with k = 0..5. Its fixed-size state after segment k is S_k.

**Reading.** The LM reads S_k as M = 16 memory rows while predicting one target segment, which is the only text in its context (window C).

**Targets per state.**
- **Primary: gap-2.** Segment k+2, so segment k+1 is never seen by anyone.
  - Its purpose is to remove sentence continuation across the boundary. That continuation is what a trivial 16-row recency cache can exploit, and the pilot's 32-token chunks rewarded it.
  - A right-vs-wrong gain at gap-2 has to come from what the document *is* (its people, places, terms, style), not from the last sentence.
- **Secondary: gap-1.** Segment k+1.

### 2.2 Read interface: the frozen moment K/V prefix (E11), identical for every arm

The M rows are vectors in the layer-22 state space. Each upper block l ∈ 23..31 projects them with **its own frozen wk/wv and RMSNorm** (`MomentKvRead`, initialised from the LM's own attention and **not trained**). They act as position-free prefix keys and values (`MemPrefix`).

Why this read:
1. **E11.** The untrained 360M reads its own layer-22 states through this path as well as text notes. No read training is needed for the read to work.
2. **It has zero trainable parameters.** The pilot's read was a trainable residual adapter at one layer, and it could inject a document-independent shift (§7, failures 1–2). This read cannot inject anything. Whatever the LM gains has to be in the rows.
3. **It is the read a rider already uses** (rider.rs), so the arms are judged on the interface the product would use.

Prefix tokens were considered and rejected: rows are not tokens. Cross-attention adapters were also rejected: they add trainable read parameters, which is the pilot's confound.

### 2.3 The shared state → rows head (identical in (a), (b), (c), CONST excepted)

C0 showed that the LM reads a row well only when the row is close to one real state: real rows 98.8, segment means 68.8, one mean 44.5. A writer that emits free vectors would therefore lose on the interface rather than on recurrence. Every writer arm uses the **same head**, the C11 K1 "keep" pointer write (`BrainConfig { pointer: true, ptr_dim: 32, ptr_temp: 0.1, ptr_keep: true, persist: true }`):

- **Inputs from the arm.** The arm emits M = 16 query vectors from its state (the arm's "state readout").
- **Pointer.** Slot m forms a softmax pointer over the current segment's 64 layer-22 rows, plus a learned **keep** score that retains slot m's previous row.
- **No scalar gate.** With `ptr_keep`, the keep candidate inside the softmax **replaces** the persistence gate: brain.rs:69–76, and the keep path returns at brain.rs:366 before the gate at :373. `persist: true` is required only to enable keep (brain.rs:212). The gate parameters `brain.write.gate.*` are still allocated but receive no gradient. They belong to the shared head and are excluded from the budget.
- **Correction.** A zero-initialised correction `W_c u_m` is added.

The 16 rows are therefore part of the fixed-size state: they are carried across segments and are always close to states the LM produced.

**Prior sink.** Every arm, including CONST, also gets P = 4 **learned constant rows**: input-independent and trained. Any document-independent gain has a place to go that is not the writer's state. That removes the incentive the pilot's writer had to encode a prior (§7, failure 1), and the CONST arm measures that prior directly.

The head, the keep scores, W_c and the 4 sink rows are **excluded** from the parameter budget below. They are identical across arms.

### 2.4 Arms

| Arm | Writer (trained) | What it tests |
|---|---|---|
| **(a) CTM** | `Brain<NoMemory>`, CTM core with `ctm_paper()` options: U-Net synapse D = 8, SuperGlu NLM, M_S = 10, sync RMSNorm tail, ordered pairs with self-pairs, learned z0/STM (the CTM paper's). Perceive is the AttnCtm cross-attention from action sync over the segment's 64 rows. K ~ U[4, 12] ticks per segment in training, K = 8 at evaluation. The slot queries come from per-slot sync groups. | The CTM as a recurrent document writer. |
| **(b) CMM** | `Brain<CmmMemory>` with `cmm_paper()`: Plain residual, zero z0/STM, SuperGluLn NLM, U-Net D = 8, sync RMSNorm, ordered pairs. Memory sizes are the **cmm-repro recall config (Table 7 Recall row)**: M_S = 10, M_L = 32, J = 1, 4 heads, memory update every tick. The LTM resets to B⁰ at the start of each window (per-episode, as in the paper) and is carried across its segments. Ticks as in (a). | Whether the CMM's LTM adds over (a). |
| **(c) RMT** | Recurrent memory tokens: 16 memory tokens of width d_r. Per segment, `[mem_in; W_in·percept rows]` (16 + 64 tokens) passes through J = 2 pre-norm bidirectional transformer blocks (4 heads, FFN 4·d_r). mem_out at the memory positions becomes the next mem_in and supplies the 16 slot queries. mem_in at window start is learned. This is RMT's recurrence (Bulatov et al. 2022; the CMM paper's RMT baseline, Table 8) with the frozen LM's percepts as input. | The standard memory baseline at matched parameters. |
| CONST | No writer. Only the 4 learned sink rows plus 16 learned constant rows (the head's slots replaced by parameters). | The document-independent prior. |
| NONE | No rows at all (the LM at window C). | Floor. Untrained. |
| RECENT | The last 16 layer-22 rows of segment k, read through the same frozen read. | Known-good recency cache. Untrained. Reference for gap-1. |
| FULL | The LM with segments 0..k (and k+1 for gap-1) as real context before the target. | Ceiling. Untrained. |
| ORACLE-16 | The 16 real layer-22 rows from segments 0..k that receive the most attention mass from the target's tokens in the FULL pass (summed over heads, blocks 23–31). | Interface reference: a strong untrained selection of 16 real rows. It is not a proven ceiling, because a trained head's correction and keep can produce rows this heuristic never considers. §9 stage 1. |

### 2.5 Parameter match and compute

**Budget.** Arm-specific trainable parameters are **1.00M ± 10%**, counting everything except the shared head of §2.3. This is close to the rider's ≈ 930k.

**Matching knobs.** The knob per arm is the width: core d for (a), d for (b) (a multiple of the head count), d_r for (c). As in cmm-repro §3, the largest width at or below 1.00M is used. The binary prints each count before training and **aborts if any arm is outside [0.90M, 1.10M]**.

**State size.** State bytes are reported per arm: the 16 carried rows are common to all; on top of them come z + STM for (a), z + STM + LTM for (b), and the memory tokens for (c).

**Equal compute.**
- **LM side: identical across arms.** Every arm makes the same LM passes, the same tokens and the same backward through blocks 23–31.
- **Writer side: reported, not equalised.** Writer FLOPs per segment are printed for each arm: K × (synapse + NLM + perceive) for (a)/(b), and J blocks over 80 tokens for (c).
- The LM costs about 33 GFLOP per 64-token segment (fwd + input-backward), so every writer is expected to be under 2% of the step. If any writer exceeds 10% of the LM's per-step FLOPs, that is reported beside the result.

## 3. Controls (evaluation-only, on each trained writer)

For a target segment and state S_k, let L(·) be its mean next-token NLL in nats per token. All controls use the same trained weights, the same target text and the same read.

| Control | State the LM reads | What a gap against it means |
|---|---|---|
| **WRONG-DOC** (primary) | The writer run over segments 0..k of a window from a **different test book**, at the same k. Averaged over **3 fixed derangements** of the test windows: a window is never paired with its own book, and pairings are fixed by a seed independent of the training seed. The pilot used one fixed i+1 pairing inside a small pool where the same article could recur. | **Δ_wrong = L(WRONG) − L(right).** The part of the gain that depends on *this* document. A document-independent prior scores 0. This is the pilot's BRAIN-SHUF made exact. |
| **FAR-SPAN** (same document, unrelated span) | The writer run over segments 0..k (**the same k**) of the **same book's** partner window, at least 8,192 tokens away from the target window (§4). | **Δ_far = L(FAR) − L(right).** Separates "carries this passage" from "carries this book" (names, style, register). |
| **SHUF-SEG** | The writer run over the right window's own segments 0..k, presented in a **random order** (same multiset, same k). | **Δ_order = L(SHUF-SEG) − L(right).** Does the state use order and recency, or a bag of segment content? Diagnostic only. |

**"The shuffled control" in the rule (§7).** This means WRONG-DOC, which is the pilot's BRAIN-SHUF ("slots written on another document") done properly. SHUF-SEG (order shuffle) is a diagnostic: a writer that carries content but not order is still memory, so SHUF-SEG cannot falsify memory and is kept out of the NO rule.

## 4. Data: PG-19

**Source.** PG-19 (Rae et al. 2019): Project Gutenberg books published before 1919, with official **book-level** splits of 28,602 train, 50 validation and 100 test books. The average book is about 69k words. Long single-author documents carry recurring entities and style over tens of thousands of tokens, which makes FAR-SPAN possible. WikiText-103 articles (about 3.6k tokens on average) are too short for FAR-SPAN at an 8k distance.

**Fetching** (not in the HF cache; only wikitext and climbmix are):
- Fetch the text only (a parquet or plain-text mirror; no dataset loading script is run) into its own new, empty directory under `benchmarks/ctm_lm_0/data/`.
- This needs **Tommi's go first**, under the reproduce-first approval gate.
- Downloaded files are data and are read with our own Rust tokenizer path (`HfTokenizer`, SmolLM2 tokenizer).

**Splits.**

| Split | Books | Used for |
|---|---|---|
| train | The first **3,000** train books by SHA-256 of the book id (about 270M tokens). Training windows are 512-token spans drawn uniformly without replacement. 16.4M tokens are consumed (§6), so no window repeats. | Training only |
| dev | The 50 validation books, 10 windows each | §9 pilot (both stages), fixing H and X; nothing else |
| test | The 100 test books, 10 windows each at fixed fractions 0.05, 0.14, …, 0.86 of the book. Each window's partner (FAR-SPAN) is window (w + 5) mod 10; a pair closer than 8,192 tokens drops FAR-SPAN for that window. | **Final evaluation, once** |

**No overlap.**
- Train books whose normalised title + author matches any dev or test book are dropped (Gutenberg has multiple editions of one work).
- A 50-token exact-match hash set over the train subset is built, and any dev or test window sharing a 50-token span with it is replaced by the book's next fraction.

**Contamination.**
- Gutenberg is in most pretraining mixes. A book the 360M has memorised has low NONE loss and little room for memory, which lowers power but cannot fake a gap: Δ_wrong is a within-model contrast.
- **Pre-registered:** test books whose mean NONE loss on their windows is in the **bottom decile** are excluded before any writer is evaluated, leaving 90 books.
- The same rule applies to dev.

## 5. Metrics

**Primary** (per arm, per seed): Δ_wrong at gap-2, in nats/token.
- Computed as mean over test books of the book's mean over (window, k, target token) of L(WRONG) − L(right).
- The book is the unit of analysis; the sem is taken over the 90 books.

**Secondary:**
- **Gain vs prior and floor.** L(CONST) − L(right) and L(NONE) − L(right), with the fraction of the NONE→FULL gap closed. Reported at gap-2 and gap-1.
- **Gap-1.** Δ_wrong at gap-1, and arm vs RECENT at gap-1.
- **Per-position curve.** Δ_wrong and L(NONE) − L(right) per target position 1..64, plus per k (does the state accumulate with more segments read?).
- **Document-specific tokens.** Δ_wrong restricted to target tokens that (i) begin a capitalised word, (ii) have train-split unigram frequency below 1e-5, and (iii) occurred in segments 0..k of the same window. These are rare entities the memory could carry. Their count is reported.
- **Controls.** Δ_far, Δ_order, and Δ_wrong of ORACLE-16 and RECENT.
- **Ticks.** For (a) and (b), Δ_wrong at K ∈ {1, 4, 8, 16} at evaluation, from the same trained model. Descriptive; ctm-lm.md §7's "solve-vs-K".

## 6. Training

**What is frozen.** The LM (all weights) and the read (each block's wk/wv and RMSNorm).

**What is trained.** The writer, the shared head (pointer projections, keep scores, W_c) and the 4 sink rows (CONST: its 20 rows).

**Objective.** The frozen LM's own next-token NLL, identical for every arm.
- Per window: the mean over k = 0..5 of [NLL(segment k+2 | S_k) + NLL(segment k+1 | S_k)] / 2, over all 64 target rows.
- No labels, no teacher, **no contrastive or wrong-document term** (§7.2).
- **Why no KL to a FULL-context teacher**, the rider's recipe: teacher passes for gap-2 need a separate forward per k (segments 0..k then k+2), which roughly doubles the LM cost per step. NLL is RMT's standard objective, and the metric is NLL.

**Backprop.** loss → blocks 31..23 (input-gradients only) → memory rows → head → writer, through truncated BPTT over the whole window (6 written segments).

**Optimiser.**
- AdamW, lr 1e-3 (the pilot's and the rider's), 200-step linear warm-up, cosine decay to 1e-4.
- Weight decay 0, global-norm clip 1.0.
- Batch 8 windows (from 8 different books) per step.
- **4,000 steps**, which is 32k windows and 16.4M tokens read: 28× the pilot's ≈ 0.58M.

**Seeds** 0, 1, 2.
- A seed sets init and training data order.
- At a given seed the data order is **identical across arms**, so arms are paired.
- Evaluation sets and derangements do not depend on the seed.

**Logged from step 0 (the pilot's failure modes):**
- train NLL;
- the keep fraction per slot;
- pointer entropy;
- slot change between consecutive segments (cosine);
- every 500 steps, dev Δ_wrong at gap-2 for the trained arm. This is a log, not a decision; dev never selects a checkpoint, and the **final step** is evaluated.

### Compute (estimate; the §9 probe replaces it)

**Per step, LM side.**
- Lower blocks 0–22 forward on 8 × 512 = 4,096 tokens: about 0.45 GFLOP/token → 1.8 TFLOP.
- Upper blocks 23–31 plus the head, forward and input-backward, on 8 × 12 targets × 64 = 6,144 tokens: about 0.55 GFLOP/token → 3.4 TFLOP.
- **≈ 5.2 TFLOP per step.**

**Throughput assumption.** At an assumed 1–3 TFLOP/s effective on the resident bf16 path (matmuls on device, attention and norms on host; gpu_resident README) plus about 0.5–1 s of CPU writer tape, a step takes **3–7 s, central 5 s**.

**Rider anchor.** The rider measured 1.8–2.2 s/step at chunk 32 and 4 ticks (C12 logs). Those steps carry about 30× fewer LM tokens and are latency-bound, so they bound our step only loosely.

**Totals.**
- **Per run:** 4,000 × 5 s ≈ **5.6 GPU-h**.
- **Training runs:** (CTM, CMM, RMT, CONST) × 3 seeds = 12 runs ≈ **67 GPU-h**.
- **Evaluation:** forward only. Per trained run, 90 books × 10 windows × 12 targets × 64 tokens ≈ 0.7M target tokens, for each of right, 3 × WRONG, FAR and SHUF-SEG; the untrained arms are evaluated once. About 0.5 h per run → about 6 h.
- **Total ≈ 75 GPU-h (range 45–150),** about 3–4 days of the 7600M. The brains' CPU tape runs on the host alongside it.

**Speed-probe rule** (mirrors cmm-repro):
- §9 stage 2 measures s/step.
- If s/step × 4,000 × 12 > 150 h, steps are cut **equally for all arms** to fit 150 h, but not below 2,000.
- If 2,000 steps still do not fit, the batch drops to 4 before steps do.
- Any reduction is stated in the RESULT section as reduced-scale.
- Following the HIP queue-overflow note, the GPU queue is synced at least every training step.

## 7. Decision rule

### 7.1 Thresholds and noise

**What noise we have, stated plainly.**
- The only nats-scale noise on record is the pilot's spread over documents of BRAIN − BRAIN-SHUF: **−0.004 ± 0.026 nats/token, sem 0.0015** (60 docs × 5 chunks, C = 32, one seed).
- The "1.4–2.4" figures in our records are night-0's pooled seed std in **4-way recall accuracy points**, not nats. They are not converted here.
- No seed-to-seed std in nats exists in our records.

The thresholds are therefore rules with floors, fixed before any trained run:

- **H** = L(NONE) − L(FULL) at gap-2 on **dev**, measured in §9 stage 1 (frozen LM only, no training) and written into this file's RESULT section before stage 2.
- **X = max(0.04, 0.05 · H)** nats/token.
  - The floor of 0.04 is 10× the pilot's measured |−0.004| right-minus-wrong difference.
  - It is also 27× the pilot's evaluation sem (0.0015). Book-level sem here is expected to be about 0.002–0.004 with 90 books and C = 64.
  - 0.05·H asks for at least 5% of the context gain the 512-token window would give.
- **Paired writer differences.** For writer W and seed s, d_s = Δ_wrong(W, s) − Δ_wrong(RMT, s). The pairing is valid because the data order is the same at a seed and the evaluation set is the same.
- **Y = max(0.01, 0.10 · mean_s Δ_wrong(RMT, s))** nats/token: at least 0.01, and at least a tenth of what RMT achieves. Beyond Y, the rule also requires mean(d) > 2·sd(d)/√3 and every d_s > 0.

### 7.2 Verdict

For each brain writer W ∈ {CTM, CMM}, at gap-2, on test:

- **YES**, if all four of these hold:
  1. Δ_wrong(W, s) ≥ X in **each** seed s = 0, 1, 2;
  2. L(CONST, s) − L(W right, s) ≥ X/2 in each seed: W helps beyond the learned prior, so the gap is not made only by wrong states hurting;
  3. mean_s d_s ≥ Y, every d_s > 0, and mean(d) > 2·sd(d)/√3;
  4. the same-seed CONST arm trained without divergence.
- **NO**, if any of these hold:
  - mean_s Δ_wrong(W) < 0.01, i.e. no more than the shuffled control: the gain is a prior, as in the pilot;
  - mean_s Δ_wrong(W) ≤ mean_s Δ_wrong(RMT);
  - mean_s L(W right) ≥ mean_s L(CONST).
- **INCONCLUSIVE** otherwise.

**Overall.** CTM-LM-0 is **YES** if CTM or CMM is YES; each is reported separately. Two writers are tested against one bar, which inflates the YES chance a little. The per-seed requirement in (1) is the guard. CMM's own question ("does the LTM add over CTM?") is reported descriptively as CMM − CTM with the same paired statistic. It is not part of this rule.

**Qualifiers on a YES** (descriptive, fixed now):
- **YES-SPAN** if Δ_far ≥ X/2: the state carries this passage beyond the book's general identity.
- **YES-BOOK** otherwise: it carries this book (entities, style) but not the passage.
- At gap-1, if W ≤ RECENT on Δ_wrong, the result adds "no better than a 16-row recency cache at the boundary".

**If RMT also clears X while (a) and (b) fail on condition 3,** the result is "a recurrent writer carries the document; the CTM does not add to it". That is reported as a NO for the CTM claim.

### 7.3 Predictions (before running)

| Outcome | Probability |
|---|---|
| ORACLE-16 Δ_wrong at gap-2 ≥ X (stage 1 passes) | 65% |
| RMT Δ_wrong ≥ X | 40% |
| CTM YES | 20% |
| CMM YES | 15% |
| CTM NO by "≤ RMT" | 45% |
| CTM NO by "< 0.01" (the pilot again) | 20% |

These follow papers-ctm-cmm.md §D: H1 NO about 25%, H2 NO about 25%. The CMM paper's few-shot result has the CMM tying RMT (30.63 vs 30.46).

## 8. Why 472dab2 failed, and what prevents each failure here

The pilot (`ctmlm_pilot.rs` header, branch `ctm-lm`; diagnostic `ctmlm_diag`, 9632454):
- SmolLM2-360M, C = 32, n = 6, `Ctm<NoMemory>` brain, K 8–16, W 5, batch 2.
- Arm B: `--persist`, 50% contiguous wikitext and 50% templated fact documents, 1,500 steps, one seed.
- Natural text: BRAIN − NONE −0.080; BRAIN-SHUF − NONE −0.076; BRAIN − BRAIN-SHUF −0.004 ± 0.026.

| # | What happened (from the code and its header) | Why that gives a prior, not memory | Prevention here |
|---|---|---|---|
| 1 | **Objective:** mean next-token NLL over all chunk rows. There was nothing anywhere for a document-independent gain to go except the writer's slots and a trainable read. | The easiest gradient is the doc-independent part: early positions in a 32-token window with no context. 0.076 of the 0.080 gain was that. | 4 learned **sink rows** in every arm absorb the prior. The **CONST** arm measures it. YES needs both Δ_wrong ≥ X and right beating CONST by X/2. The primary contrast is right vs wrong, so a prior scores 0. |
| 2 | **Read:** `MemoryAdapter::from_heads` at block 23 only: 4 heads, low rank, **trainable** (lr 5e-4), added as a residual Δh at the tap. Diagnostic: 0.81–0.95 of its attention mass was on the slots at every row, so it was not selective. | A trainable residual read can learn a constant shift that any non-zero slots trigger. That is a bias injector, which wrong-document slots trigger equally. | **Frozen** per-block K/V prefix through the LM's own wk/wv (E11) in blocks 23–31, with **no read parameters**. The LM's own attention decides whether to use the rows. |
| 3 | **Baseline:** NONE read nothing (`plain_nll` with empty slots), so BRAIN − NONE mixed the trained read's shift with memory. | The headline −0.080 mostly measured the read. | The rule never uses NONE. Its contrasts are WRONG (same read, same writer) and CONST (same read, learned constant rows). |
| 4 | **Persistence gate:** slots_i = g ⊙ new + (1−g) ⊙ old, bias −2. g stayed at ≈ 0.13 everywhere (0.148 at the fact chunk); the slots' cosine between fact and question was 0.945. Held, but barely written. | A near-constant gate makes the slots a slow average of everything, which is a prior by construction. | No scalar gate. The C11 K1 keep-pointer write lets each slot choose a fresh row or keep its own. Keep fraction and slot change are logged from step 0. |
| 5 | **Rows off the LM's manifold:** the slots were W_out projections of sync (zero-init), and C0 later showed the LM reads only rows close to real states. | Off-manifold rows are read as a generic perturbation. | The pointer write (rows are blends of real layer-22 rows, temperature 0.1), shared by every writer arm. |
| 6 | **Data:** wikitext-2 paragraphs, documents of 6 × 32 = 192 tokens starting at a random paragraph and running across article boundaries; half the batches were templated fact documents. | 192 tokens of Wikipedia hold little to carry. Crossing articles makes "earlier = this document" false. Templated facts pull capacity toward a different task. | PG-19 books. 512-token windows inside one book. Natural text only. Entities recur within books. |
| 7 | **Scale:** 1,500 steps × batch 2 ≈ 0.58M tokens, one seed, no decision rule ("PILOT ... no decision rule"). | Too little signal to learn a document-dependent write, and no way to tell noise from effect. | 16.4M tokens per run, 3 paired seeds, the rule above written before code. |
| 8 | **Diluted gradient:** the answer rows got about 8–11% of the gradient reaching the fact chunk. At C = 32, the 31 rows of the next chunk dominate with tokens whose loss does not depend on the past. | Most of the loss can be lowered without memory. | C = 64. The primary metric and half the training loss are at **gap-2**, where continuation across the boundary is unavailable, so a gain must come from document content. The rare-entity token metric measures the part that can only come from memory. |
| 9 | **Control:** BRAIN-SHUF paired doc i with doc i+1 once, both drawn from the same small held-out wikitext pool (the same article could recur). | One pairing; possibly same-source pairs. | WRONG-DOC is always a different book, at the same k, averaged over 3 derangements, with the book as the analysis unit. |
| 10 | **No baseline writer:** there was no RMT arm. | Even a document-specific gain could not be credited to the CTM. | Arm (c) RMT, parameter-matched, same head, same read, same data order. |
| 11 | **Unverified core:** a rider-style core (Gated residual, learned init, two-stage NLM, depth-1 synapse). | Any failure was uninterpretable. | §0 gate: paper-faithful options, run only after cmm-repro passes recall. |

### 8.1 A contrastive or wrong-document term in the loss: allowed, and not used

A term such as `max(0, m − (NLL(S_wrong) − NLL(S_right)))` computed on **training-split** pairs would not leak test information:
- test books, test windows and test derangements are drawn from the held-out split;
- it would be applied to every writer alike.

It is **not used** in the registered objective for three reasons:
1. **It optimises the primary metric directly.** Δ_wrong can then grow by making other documents' states *harmful* (raising L(WRONG)) without helping the right document. Condition 2 of the rule guards against that, but the objective would push toward it.
2. **It changes the question.** "Does a writer trained only to predict text carry the document?" becomes "can a writer be forced to be specific?" Only the first tests whether CTM/CMM state carries content on its own.
3. **The sink rows plus CONST already remove the prior's incentive and measure it,** at no extra LM cost. A contrastive term needs an extra LM pass per wrong state.

If the result is NO by "< 0.01" (the pilot again), a contrastive arm is the first item for a *new* pre-registration. It is not a re-run of this one.

## 9. Riskiest assumption and the pilot (≤ 2 GPU-h, on dev only)

**Riskiest assumption.** That 16 rows read through the frozen K/V prefix *can* lower the 360M's loss at gap-2 document-specifically by X at all.
- E11 shows the read works for E8 facts.
- But natural-text NLL at gap-2 may leave little document-specific headroom that 16 rows can deliver: style and topic may already be inferable from the target segment's own 64 tokens.
- If the interface cannot carry X with well-chosen real rows, a writer is very unlikely to pass, and 75 GPU-h would buy a near-certain NO.

**Stage 1. Interface reference (no training, about 20 min).** On dev (45 books after the decile exclusion, 10 windows each), with the frozen LM only:
- **Arms:** NONE, FULL, RECENT, ORACLE-16 (right) and ORACLE-16 (wrong: another book's oracle rows at the same k, 3 derangements). Gap-2 and gap-1.
- **Outputs:**
  - H, which fixes X (written into RESULT before stage 2);
  - **Δ_wrong(ORACLE-16)** at gap-2;
  - the book-level sem, the noise check for X.
- **Kill rule 1.** If Δ_wrong(ORACLE-16) at gap-2 < X, **stop**. This is a budget decision, not a proof:
  - a trained head could in principle exceed the attention-mass selection;
  - but if 16 well-chosen real rows cannot reach X, spending 75 GPU-h on writers that must beat it is not justified.

  This file then gets a RESULT saying so. Any change (gap-1 primary, M = 32, another tap layer) is a new pre-registration.
- **Kill rule 2.** If the book-level sem of Δ_wrong(ORACLE-16) exceeds X/5, the evaluation is underpowered: stop and re-register with more windows per book.

**Stage 2. Does the pilot's failure recur? (one CTM run, about 1.3 GPU-h).**
- Arm (a), seed 0, the registered config, on train data. Run for ~900 steps, or as many as fit in the remaining time; this also yields s/step for §6's probe rule.
- Every 300 steps: dev Δ_wrong at gap-2, and dev L(NONE) − L(right).
- **Kill rule 3.** Stop, and do not launch the 12 runs, if at the last checkpoint all three hold:
  - Δ_wrong < max(0.01, 0.10 · Δ_wrong(ORACLE-16));
  - L(NONE) − L(right) > 0.03, i.e. the arm does gain;
  - Δ_wrong has risen by less than 0.003 since the previous checkpoint.

  Together these say the gain is again a prior and is not growing.
- **Kill rule 4.** Stop if the keep fraction is constant within ±0.02 across all slots and checkpoints (the pilot's stuck gate in new form).
- **Otherwise,** launch the 12 runs at the probe-fixed step count.
- Stage 2 never selects hyperparameters: lr, M, K and the budget stay as registered. It only kills or proceeds.

## 10. What must be built (not yet in tree)

1. **PG-19 loader** (`modgrad-lm-memory-bench`): split hashing, edition dedupe, the 50-gram overlap filter, window and partner sampling, decile exclusion.
2. **Window trainer:** a writer over segments 0..5 with BPTT, and gap-1 and gap-2 reads through `MomentKvRead` with `kv_student_row_grads` using a **token-NLL target**. Today's `Target` is latent/KL distillation, so the loss head needs a CE variant, FD-checked.
3. **`Brain` with `CoreOptions`** (`ctm_paper()` / `cmm_paper()`) and the U-Net synapse. Today `chat_brain` builds the depth-1 rider core.
4. **RMT writer** with the same state → rows head. The head is factored out of `Brain` so (a), (b) and (c) share one implementation. Gradchecked.
5. **CONST arm, sink rows, RECENT, ORACLE-16** (attention-mass capture from the FULL pass).
6. **Evaluation binary:** all controls, book-level statistics, the rule printed as a verdict.

7. **Separate RNG streams.** Data order (and the evaluation derangements) come from their own seeded RNG stream, separate from the stream that draws K per step and from init. CTM/CMM consume RNG for ticks and RMT/CONST do not, so a shared stream would break the pairing of §6.

Each lands with tests:
- causality (target logits independent of segments after k);
- constant state size;
- the LM's hash unchanged;
- head and RMT gradchecks.

## RESULT

(appended after §9 stage 1: H, X, the stage-1 numbers; then stage 2; then the runs)
