# CMM reproduction gate (pre-registration)

Written 2026-11-02, **before any training run**. The only executions before
this commit were speed probes (`cmm_repro --probe N`), which print seconds per
step and nothing about loss or accuracy.

Paper: Regan, Arulkumaran, Darlow, Druga, Risi, Jones, *Continuous Memory
Machines*, arXiv 2610.07907 v1 (HTML read in full; local dump
`papers_dl/cmm.txt`). The public code (github.com/SakanaAI/continuous-memory-machines)
returned "repository not found" on 2026-11-02, so App. A and D are the spec.

Why this exists: our `cmm` core (`crates/modgrad-ctm/src/cmm/`) has never
reproduced any CMM result. The one comparison, `tests/cmm_vs_ctm.rs` v2, found
CTM 29.6 vs CMM 30.8 (no difference) on a task, scale and configuration that
are not the paper's. Nothing should be built on "our CMM" until it reproduces
the paper's qualitative claim.

## 1. Tasks

| | Primary: associative recall (App. D.2) | Secondary: sort length-generalisation (§4.1, App. D.3) |
|---|---|---|
| Episode | N ∈ {2..6} items, each 3 vectors × 6 random bits; items zero-padded to 18 steps; delimiter; 3-step query item (uniform over the first N−1 items); delimiter; 3 output steps. Target = the item after the query. **26 steps.** | n items (priority U[−1,1] and W = 4 random bits), then K = 4 query steps. Target at query k = the bits of the item with the k-th lowest priority. **n + 4 steps.** |
| Input channels (ours; the paper does not list them) | 6 data bits, delimiter-1 flag, delimiter-2 flag (8) | 4 bits, priority, query flag (6) |
| Loss | BCE over the 3 output vectors (18 bits), mean per bit | BCE over the 4 output vectors (16 bits), mean per bit |
| Train data | 6,400 fresh episodes per epoch | 13 batches × 64 per epoch, one n per batch, n = 4..16 balanced |
| Optimiser | AdamW lr 1e-4, wd 0, batch 32, global-norm clip 50 (Table 6) | AdamW lr 1e-3, wd 1e-4, batch 64, clip 50 (D.3) |
| Epochs | **1,000 (the paper's; 200,000 steps)** | **3,000 (the paper's; 39,000 steps)** |
| Budget | 500K params | 60K params |
| Test | 6,400 fresh episodes from a held-out RNG domain, identical across arms at a seed | 832 fresh episodes at each n ∈ {4, 8, 12, 16, 20, 30, 40, 50}, identical across arms at a seed |
| Paper numbers (text-stated) | CMM 99.95% accuracy, test loss < 1e-3; CTM 3.2e-2, "over 60 times" the CMM's | CMM 72.1% bit accuracy at n = 50; RMT 68.2%; DNC 55.8%; chance 50%. CTM / CTM-Ext. values are figure-only; caption: "The CMM generalizes best on sort." |

Why these two and not parity or the N = 20 priority sort:
- **Parity**: the paper gives no number and says "All evaluated architectures except the Transformer and the RMT perform strongly", so it cannot show a CMM-over-CTM gap.
- **Priority sort (N = 20, K = 16)**: M_S 20, M_L 128, J 2 gives 149 memory tokens per step; the probe measured **45 s per training step** single-thread (32,000 steps needed). Out of CPU reach. Sort length-generalisation is the paper's other sort experiment with a text-stated number and is cheap (60K params).

Recall-accuracy definition: **bit accuracy** over the 18 output bits (logit > 0 vs target), the paper's likely meaning of "99.95% accuracy". Item accuracy (all 18 bits right) is reported too.

One internal tick per input step for every arm. The paper's algorithmic tasks state no ticks-per-step; eq. 1 and Fig. 1 describe one synapse/memory/NLM update per timestep with the observation concatenated to z. The observation enters by concatenation (eq. 1), so the CTM paper's cross-attention is not used; the paper's input linear projection is absorbed into the synapse's first linear layer.

## 2. Our core made paper-faithful (`CoreOptions`, `CmmConfig`)

All behind options. `CoreOptions::default()` reproduces the previous core: parameter count identical, forward within 1e-5 relative (`default_build_is_unchanged`, values recorded from 040d507; CTM bit-identical, CMM 5e-7 off from the GEMM-backed `bmm` reassociating sums). `CmmConfig::default()` is untouched (still Gated), so `rider.rs` and `c1_rider_train.rs` are unchanged.

| # | Difference (papers-ctm-cmm.md §B.3) | Faithful setting used here | Flag |
|---|---|---|---|
| 1 | Residual gate on by default | **Plain** (γ = 1) for recall and sort (App. A.1: gated only for Maze and Parity) | `CmmConfig.residual = Residual::Plain` (existed) |
| 2 | Learned z0 and STM | **Zero buffers**, not parameters (App. A.1: B⁰ is the only learned initial state). The CTM arm keeps learned z0/STM ("Unlike the CTM") | `CoreOptions.init_state = InitState::Zeros` |
| 3 | 2-stage NLM, no LayerNorm | CMM: one per-neuron SuperLinear M_S → 2, GLU, **LayerNorm** (eq. 14). CTM arm: SuperLinear-GLU without the LN (eq. 14: "same SuperLinear-GLU structure as the CTM ... with the addition of a LayerNorm") | `CoreOptions.nlm = Nlm::SuperGluLn` / `Nlm::SuperGlu` |
| 4 | Synapse depth 1 | **U-Net, D = 8** (Table 7), both arms; our extra post-synapse LN switched off because the U-Net ends in LN | `syn_depth = 8`, `CoreOptions.syn_out_ln = false` |
| 5 | No post-sync RMSNorm | ratio + 1e-8, then **RMSNorm with learned scale** (App. A.3), both arms (A.3 describes "our implementation") | `CoreOptions.sync_rmsnorm = true` |
| 6 | Self-pairs excluded, n_sync free | **d pairs** drawn without replacement from the d² ordered pairs, self-pairs allowed (A.3), both arms | `CoreOptions.pairing = Pairing::Ordered`, `n_sync = d` |
| 7 | No cross-attention | Not applicable: on recall and sort the paper feeds the observation by concatenation (eq. 1, App. D.1 linear projection) | none |

Unchanged and matching the paper already: `[sink; B; A]`, pre-norm bias-free blocks, Q/K from LN(X)+P and V from LN(X), sink value zeroed, FFN W2·SiLU(W1·), shared P, B⁰ ~ N(0, 0.01²), sink zero-init, P ~ N(0, 0.02²), LN(B̃) before carrying, Ã to the NLMs and discarded, linear sync normalisation, LTM reset to B⁰ every episode.

Remaining known differences, stated rather than fixed:
- **No dropout.** The paper uses dropout 0.1 on sort length-generalisation (none stated for recall); our core has none.
- **Heads = 4** (not stated for recall/sort; the maze CMM uses 1, CMM-STM on few-shot uses 4).
- **Sort-lg J = 2**: J is not stated for length-generalisation; Table 7's Priority Sort row (J = 2) is used.
- Sync decay r initialised at 0 and clamped to [0, 15] (CTM paper); the CMM paper does not say.
- Recall input channels and sort-lg channels are ours (above).

Gradient checks: `paper_options_gradients_match_finite_differences` (FD through a Plain-residual 2-block CMM with every `cmm_paper()` option and a U-Net synapse, and through a `ctm_paper()` core). BCE is composed from existing ops (softplus(x) − y·x), so no new backward code.

## 3. Arms and sizes

Width d is the largest value (multiple of heads for the CMM) whose parameter count is ≤ the budget, so arms are parameter-matched from below.

| Task | Arm | M_S | M_L | J | d | params |
|---|---|---|---|---|---|---|
| recall | **CMM** | 10 | 32 | 1 | 180 | 486,819 |
| recall | **CTM** | 10 | – | – | 245 | 499,868 |
| recall | CTM-Ext. (diagnostic) | 42 | – | – | 239 | 499,498 |
| sort-lg | **CMM** | 4 | 22 | 2 | 48 | 56,729 |
| sort-lg | CTM | 4 | – | – | 78 | 59,512 |
| sort-lg | **CTM-Ext.** (the paper's 26-slot comparison) | 26 | – | – | 74 | 59,252 |

Seeds 0, 1, 2 (seed sets init and training data; test episodes depend on the seed only, so every arm sees the same test set at a seed).

**No size reduction.** Both tasks run at the paper's parameter budget and full epoch count. Cost from the probes on bkk07 (pct 977): recall CMM 0.49 s/step at 8 threads (≈ 27 h), CTM-Ext. 0.55 s/step at 4 threads (≈ 30 h), CTM ≈ 0.1–0.17 s/step; sort-lg CMM ≈ 0.3–0.45 s/step (≈ 4 h). The paper ran recall in 1.1 h per seed on an H100.

Run: `crates/modgrad-ctm/examples/cmm_repro.rs`, one process per (task, arm, seed), cross-built for bkk07 (glibc 2.36 zig), `RAYON_NUM_THREADS=1`, `--threads` data-parallel shards. Logs: `benchmarks/cmm_repro/<task>_<arm>_s<seed>.jsonl`.

## 4. Bars and verdict rules

Everything below uses final-epoch test numbers, mean over 3 seeds unless "per seed".

**Recall (primary, decides the gate).** BCE = mean per-bit BCE (nats).
- **PASS**: CMM bit accuracy ≥ 95% (mean) AND CMM BCE ≤ CTM BCE / 10 (means) AND CMM BCE < CTM BCE in every seed.
- **PARTIAL**: not PASS, but CMM BCE < CTM BCE in ≥ 2 of 3 seeds AND CMM bit accuracy ≥ 90% (a gap in the paper's direction, smaller than the paper's, or a CMM not quite at the paper's level).
- **FAIL**: anything else (CMM bit accuracy < 90%, or no gap in the paper's direction).

The paper's ratio is 60×; the bar is 10×. The paper's CMM accuracy is 99.95%; the bar is 95%. CTM accuracy has no bar (the paper's CTM loss 3.2e-2 is still high bit accuracy). CTM-Ext. is descriptive (the paper says it "performs well on recall").

**Sort length-generalisation (secondary).** Bit accuracy at n = 50.
- **PASS**: CMM ≥ 65% AND CMM − max(CTM, CTM-Ext.) ≥ 2 points.
- **PARTIAL**: exactly one of the two.
- **FAIL**: neither.
(65 = the paper's 72.1 minus 7 points for missing dropout and seed spread.) In-distribution (n = 16) accuracy is reported for every arm.

**Overall.** REPRODUCED if recall PASS and sort-lg not FAIL. PARTIALLY REPRODUCED if recall PASS with sort-lg FAIL, or recall PARTIAL. NOT REPRODUCED if recall FAIL.

**If recall FAILs** (step 4): diagnose one difference at a time. Starting from the faithful CMM, each ablation reverts exactly one of differences 1–6 to our old setting (`--residual gated`, `--init learned`, `--nlm two`, `--syn-depth 1 --syn-out-ln 1`, `--sync-rms 0`, `--pairs distinct`), seed 0, recall, 1,000 epochs if the budget allows, otherwise the same reduced epoch count for all ablations and a re-run faithful reference at that count. Also a learning-curve check (eval every 50 epochs is logged) before concluding.

## 5. Prediction (before running)

- Recall: PASS 45%, PARTIAL 25%, FAIL 30%. Main risk: our core trains slower than the paper's at lr 1e-4 on CPU f32, or the Plain-residual memory transformer is unstable without the paper's unknown details (heads, init of W_Q..W_O).
- Sort-lg: PASS 30%, PARTIAL 40%, FAIL 30%. Main risk: no dropout, and length-generalisation is seed-fragile.
- CTM-Ext. on recall ≥ 95% bit accuracy (paper: does well): 70%.

## Addendum A (2026-11-02, before any recall result exists)

The first recall launch (all 9 recall runs, 07:11) was lost at 14:03 when the
bkk07 host was rebooted by Proxmox (orderly `pve-ha-lrm` shutdown, not a
crash; Tctl was 79 °C). Recall runs had reached epoch 100 (CMM, CTM-Ext.) and
600 (CTM); those partial logs are kept in `benchmarks/cmm_repro/logs` of run 1
but carry no verdict. The sort-lg runs had finished (11:35) and are unaffected.

Two changes before relaunching recall, both made with no recall result read
beyond the logged epoch-100 curves:
1. `--ckpt` resume: the training data now come from a per-epoch RNG
   (`mix_seed(seed, epoch)`) and params + Adam moments are saved every eval
   epoch (25), so an interruption costs ≤ 25 epochs. Checked: 3 epochs + resume
   to 4 gives final evals identical to 4 straight.
2. **A bug the relaunch exposed: zero synapse biases with zero initial state.**
   With the new data stream, CMM seeds 0 and 2 hit a non-finite gradient at
   step 1. Cause: at tick 0, z = 0 (`InitState::Zeros`) and an all-zero first
   item vector (1 in 64 examples) give an all-zero synapse input row; with our
   zero-initialised biases it stays exactly zero through the U-Net, and each
   LayerNorm on a zero row scales its gradient by 1/√eps ≈ 316; through the
   depth-8 U-Net that reached −inf (6.6e37 one level above). Even when finite,
   such a row dominates the global-norm clip, so run 1's CMM arm may have been
   handicapped by it (the CTM arms learn z0 and never see a zero row). PyTorch
   `nn.Linear` (the papers' code) draws biases U(−1/√fan_in, 1/√fan_in), which
   makes the row non-constant. Fix: `CoreOptions.syn_bias_uniform` (default
   off; on in `cmm_paper()` and `ctm_paper()`), applied to the synapse biases.
   After it, step-1..30 gradient norms are 0.5–17 for the CMM and 1.5–6 for
   the CTM. Sort-lg never had the problem (the priority channel is never zero)
   and is not re-run; its CMM and CTM arms used zero synapse biases.

Recall bars, arms, sizes, epochs and seeds are unchanged. Run 2: CMM and
CTM-Ext. at 8 threads, CTM at 1, eval every 25 epochs.

## RESULT

### Sort length-generalisation (secondary): PASS

Final epoch 3,000, bit accuracy (%) on 832 fresh episodes per n, 3 seeds.

| Arm | params | n = 16 (in-dist.) per seed | mean ± sd | **n = 50** per seed | **mean ± sd** |
|---|---|---|---|---|---|
| CMM | 56,729 | 94.75 / 96.68 / 95.56 | 95.66 ± 0.97 | 75.15 / 76.40 / 73.10 | **74.88 ± 1.67** |
| CTM | 59,512 | 92.37 / 91.56 / 92.06 | 91.99 ± 0.41 | 73.17 / 67.17 / 71.35 | 70.56 ± 3.07 |
| CTM-Ext. | 59,252 | 95.34 / 95.21 / 94.83 | 95.13 ± 0.27 | 58.48 / 58.62 / 60.50 | 59.20 ± 1.13 |

Means over seeds at every n:

| n | 4 | 8 | 12 | 16 | 20 | 30 | 40 | 50 |
|---|---|---|---|---|---|---|---|---|
| CMM | 98.2 | 97.2 | 96.4 | 95.7 | 93.6 | 88.0 | 81.2 | 74.9 |
| CTM | 94.8 | 93.9 | 93.1 | 92.0 | 90.0 | 83.5 | 76.3 | 70.6 |
| CTM-Ext. | 96.1 | 96.0 | 95.7 | 95.1 | 88.3 | 63.5 | 59.1 | 59.2 |

- CMM at n = 50: 74.9% ≥ 65% (paper 72.1%). ✔
- CMM − max(CTM, CTM-Ext.) = 74.9 − 70.6 = **+4.3 points** ≥ 2. ✔ CMM beats CTM in every seed (+2.0, +9.2, +1.8) and CTM-Ext. by 15.7 points.
- **Verdict: PASS.** The paper's shape reproduces: CTM-Ext. (26-slot STM) fits in distribution as well as the CMM but collapses past n = 20, near the DNC's 55.8%; the CMM degrades gracefully. One difference from the paper's picture: the plain CTM (4-slot STM) generalises far better than CTM-Ext. and is only 4 points behind the CMM.
- Caveat: no dropout (paper 0.1); synapse biases zero-initialised in all three arms (Addendum A).

### Associative recall (primary): FAIL. Overall: NOT REPRODUCED (§4)

Final epoch 1,000, test BCE (nats per bit) and bit accuracy, 3 seeds (run 2, bkk07 pct 977, finished 2026-11-04 13:12).

| Arm | BCE per seed | mean BCE | bit acc per seed (%) | mean |
|---|---|---|---|---|
| CMM | 4.32e-3 / 1.59e-3 / 2.05e-3 | **2.65e-3** | 99.945 / 99.944 / 99.956 | **99.95** |
| CTM | 5.24e-3 / 6.86e-4 / 1.90e-3 | **2.61e-3** | 99.848 / 99.979 / 99.965 | 99.93 |
| CTM-Ext. | 4.34e-4 / 2.98e-4 / 8.72e-4 | 5.35e-4 | 99.989 / 99.995 / 99.984 | 99.99 |

- **PASS:** not met.
  - CMM bit accuracy is 99.95% ≥ 95% ✔ (the paper's own figure is also 99.95%).
  - But mean CMM BCE / CTM BCE = **1.02** (needs ≤ 0.1). ✘
  - CMM's BCE is below CTM's in 1 of 3 seeds (s0). ✘
- **PARTIAL:** not met (needs ≥ 2 of 3 seeds).
- **Verdict:** recall **FAIL**, because there is no gap in the paper's direction. With sort-lg PASS, the overall result is **NOT REPRODUCED** by the registered rule.
- **Predictions:**
  - recall PASS 45% / PARTIAL 25% / FAIL 30%: the outcome was FAIL;
  - CTM-Ext. ≥ 95%: yes, 99.99%.

**Reading.**
- **Our CMM reproduces the paper's CMM number.** 99.95% bit accuracy is the paper's figure. Its mean BCE of 2.6e-3 is about 5× the paper's ~5e-4 (32× below its CTM's 3.2e-2, the stated 60× ratio read loosely). That difference is within one order of magnitude.
- **What fails to reproduce is the paper's weak CTM baseline.** Our plain CTM reaches 2.6e-3, about 12× better than the paper's 3.2e-2. CTM-Ext. is the best arm of all, 5× below the CMM.
- The gap disappears from the **baseline** side, not the CMM side.
- **The registered step-4 diagnosis does not target this.** It reverts each CMM difference (1–6) toward our old settings, which can only move the CMM. Running it as written would spend about 2 days of bkk07 on the arm that already matches the paper. Not launched: this is the user's call.
- **Honest alternatives, not registered:**
  - (a) accept the result as written: the CMM's recall advantage does not survive a well-tuned CTM at this scale;
  - (b) a harder recall setting (longer sequences or more pairs) where the paper's gap could reappear, registered as a new test;
  - (c) audit why our CTM is stronger than the paper's: the CTM-arm settings in §2 (U-Net D = 8, RMSNorm sync, d ordered pairs) are paper-faithful but may differ from the paper's own CTM baseline.
- **For CTM-LM-0** (gated on this): our CMM core is the paper's CMM in sort-lg (PASS) and in absolute recall accuracy. The "CMM beats CTM" premise is not supported at this scale. CTM-LM-0 should carry a plain-CTM arm, not assume the CMM wins.
- **Caveat:** final-epoch BCE is noisy. CMM s0 was 3.0e-4 at epoch 950 and 4.3e-3 at epoch 1,000. The rule uses the final epoch, as registered.

Training curves, bit accuracy (%) at the logged evals (1,024 episodes), seeds 0 / 1 / 2:

| epoch | CMM | CTM | CTM-Ext. |
|---|---|---|---|
| 50 | 81.1 / 80.4 / 80.9 | 81.1 / 80.6 / 80.9 | 85.9 / 90.0 / 87.5 |
| 100 | 88.9 / 87.2 / 88.3 | 87.4 / 89.4 / 89.5 | 94.0 / 94.5 / 88.8 |
| 200 | 95.0 / 87.8 / 94.8 | 88.0 / 97.3 / 97.8 | 98.7 / 98.7 / 95.0 |
| 300 | 98.0 / 87.5 / 98.4 | 93.9 / 98.7 / 98.6 | 99.1 / 98.9 / 95.2 |
| 500 | 99.9 / 97.3 / 98.6 | 94.6 / 99.5 / 99.7 | 99.9 / 99.9 / 99.8 |
| 700 | 99.9 / 99.9 / 99.9 | 94.6 / 99.9 / 99.6 | 100.0 / 100.0 / 99.9 |
| 900 | 100.0 / 100.0 / 99.9 | 99.2 / 99.9 / 99.9 | 100.0 / 100.0 / 100.0 |

- The CMM is never ahead of the CTM early: they are tied at epoch 50, and CTM-Ext. leads both until about epoch 500.
- Both 10-slot arms stall on a plateau near 88% in one seed (CMM s1 from epoch 150 to 450, CTM s0 from 300 to 750) and then solve the task.
- By epoch 1,000 all arms are at ceiling, and the loss differences are within seed spread (CTM sd 2.4e-3 ≈ its mean).
- Logs: `benchmarks/cmm_repro/run2/*.jsonl`, plus run 1 (sort-lg finals and the lost recall partials) in `run1/`.
