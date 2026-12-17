# D1: distilling Leela's policy into a CTM student; K ticks vs 1 tick (design, not yet pre-registered)

Written 2026-11-09. Follows R1/R1b ([chess-rl.md](chess-rl.md)): a frozen 3B reading FEN text plays at 0.28 on the R0b reward, near random (0.24); Leela BT4-1740's one-node policy plays at 0.96. The plan the user set (Queen memory, 2026-10-31): Leela as the encoder, our CTM in place of the LM, a curriculum and distillation, search in ticks instead of text.

## What exists (checked 2026-11-09)

| piece | state |
|---|---|
| Reward / yardstick | R0b: 300 balanced real positions, Stockfish drop < 0.05, fast and deep audits (`reward_check`; any UCI policy via `--uci-policy`) |
| Teacher targets | lc0 + BT4-1740 with `VerboseMoveStats`: P(move) for every legal move at one node. Must set `PolicyTemperature 1` so the targets are the raw softmax |
| Student encoder | Queen HCE-4's BT5 encoder (`queen-work/hf/queen_hce-4/lc0/model.safetensors`, 1024 × 15 layers), CPU f32 port `modgrad-chess::bt5`, parity-tested (`tests/bt5_parity.rs`). It is a *different* net from the teacher (BT5 vs BT4). That is fine for distillation, and stated |
| CTM core | `modgrad-tasks::ctm_core`: batched typed forward/backward, gradchecked, **single-token**: the observation is one vector |
| Student policy head, data dump, training loop | missing |

## The design question the build must answer first

K ticks can only beat 1 tick if each tick can read *different* parts of the board. The batched CTM path collapses attention to one token. A student fed a pooled [1024] board vector cannot look again at a square it ignored, so K ticks would be tested against a handicap of the architecture, not of thinking.

**Build item 1, the precondition:** multi-token observation in the batched typed path. Per tick, attention over the 64 square states (keys and values from the frozen BT5 states, the query from the CTM's sync), with gradient through the query. The per-sample typed path is single-token too, so the check is a finite-difference gradcheck (as `ctm_core`'s header requires a checked path).

## Build items (in order)

1. **Multi-token batched CTM attention** (above). Gradcheck plus a parity test. **Done (f112524):**
   - `ctm_forward_typed_batched_with_cache_tokens(…, n_tokens)`, with `ctm_backward_typed_batched` reading `cache.n_tokens`;
   - finite-difference gradcheck on `d_obs` over every token (with 3 ticks, so it includes the query path) and on `q_proj_w`. A flipped key gradient is caught;
   - identical tokens reproduce the single-token predictions;
   - `n_tokens = 1` is the old code path, and all 317 `modgrad-ctm` lib tests pass;
   - not supported: an attention sink with several tokens, and the BPTT entry (both refuse explicitly).
2. **Teacher dump:** N positions (Queen's stage data FENs, disjoint from R0b's 300 and their source games) → `{fen, legal moves, P_teacher}` jsonl, via lc0 BT4 at one node (≈0.4 s per position on 4 CPU threads; 10k positions ≈ 1 h, run on bkk07).
3. **Encoder cache:** BT5 last-layer states [64 × 1024] per position (bf16, 128 KB). 10k positions ≈ 1.3 GB, computed once.
4. **Student head:** a move logit from (from-square, to-square, promotion) features of the CTM output at each tick, masked to legal moves. Loss: KL(P_teacher ‖ P_student) at the certainty-selected tick (CTM's standard loss) or the last tick.
5. **Eval:** the student as a policy in `reward_check` (a `Policy` impl, not UCI), on R0b's 300 positions, fast and deep, in the same run as RANDOM / GREEDY / LEELA-BT4.

## The test this enables (to be pre-registered when 1–3 exist)

- **Arms:** K = 1 vs K = 8 ticks; same CTM size, data, steps and seed set (3 seeds).
- **Primary:** deep reward on R0b's 300 positions, K8 − K1.
- **Reported:** KL to the teacher on held-out positions; the reward of a linear probe on the pooled BT5 state (the no-CTM baseline); the attention entropy per tick (do the ticks look at different squares?).
- **What a result means:**
  - K8 > K1 by a registered margin: the ticks are doing search-like work;
  - K8 ≈ K1 with both near the probe: the encoder already holds the move and the CTM adds nothing;
  - both far below the teacher: student capacity or data is the limit, not thinking.

## Costs and constraints

- **CPU only** (BT5 forward f32, about 0.2 s per position on 8 threads, needs measuring): encoder caching on bkk07 pct 977 under the watchdog. The student training is small (CTM d_model ≤ 512).
- **No paid generation:** the teacher is local lc0 and the reward local Stockfish.
- Nothing runs while dota2 runs (locally).

## D1 pre-registration (2026-11-09, before any training on real data)

**Built:** items 1–5 (f112524; `teacher_dump`, `bt5_cache`, `chess_student` e633f81, `d1_train` and `reward_check --policy-file` 28a6cb4). Only a 96-position Maia smoke run has trained.

**Data:**
- Teacher: lc0 BT4-1740, one node, T = 1, on Queen's HCE train positions minus any sharing a position with the eval games: 6,939 positions.
- The last 500 rows are held out (teacher CE and top-1 agreement); 6,439 train.
- Encoder: Queen HCE-4's BT5, last layer, bf16.

**Arms (3 seeds each, 0/1/2):**
- **K1** and **K8**: `size s` CTM (d_model 128), loss at the last tick, batch 32, lr 1e-3;
- the same number of steps for both arms.

**Pilot (allowed, recorded):** one K8 run, seed 0. It sets the step count as the step with the lowest held-out CE among {1k, 2k, 4k, 8k}. It reads only the held-out teacher positions, never the reward.

**Evaluation (one `reward_check` run, R0b's 300 positions, fast and deep):**
- RANDOM, GREEDY, MAIA-1100, LEELA-BT4;
- the 6 student runs' last-tick moves;
- for K8, also its tick-1 moves (the same network stopped early).

**Primary:** deep reward, K8 − K1, mean over seeds. Paired by position: per position, the mean over seeds of K8's reward minus K1's, with the s.e. over positions.
- **THINKING HELPS:** ≥ +0.05 and > 2 × s.e.
- **NO:** < +0.05.
- **INCONCLUSIVE:** otherwise.

**Reported:**
- held-out CE and agreement per tick;
- K8 at tick 1 vs tick 8 (does the same network improve as it thinks?);
- each arm against RANDOM, GREEDY and the teacher.

**Predictions (now):**
- 6.4k positions is little data. The student agrees with the teacher's top move on about 35% of held-out positions and scores about 0.55 deep: above GREEDY (0.50), far below the teacher (0.96).
- K8 − K1 about +0.03 → **NO**. With this little data, the limit is what the student learned, not how long it thinks.
- K8's tick-8 moves beat its own tick-1 moves by more (about +0.08), because the network was trained to answer at tick 8.
- **If the student stays near RANDOM,** the bottleneck is the head or the data, not the ticks. The next step is then more teacher positions (Lichess pools, 1.2 GB) before any thinking claim.

**Pilot (2026-11-09, K8 seed 0, held-out teacher positions only; `benchmarks/d1_distill/pilot.err`):** held-out CE at the last tick: 1k 2.521, **2k 2.514**, 4k 3.219, 8k 3.754 (top-1 agreement 28.0 / 34.6 / 31.4 / 29.8%). **Steps fixed at 2,000** for every arm. The student overfits the 6.4k positions after 2k steps (train CE keeps falling to 1.52). 0.05 s per step.

## D1 RESULT (2026-11-09, one `reward_check` run, R0b's 300 positions; `benchmarks/d1_distill/reward.txt`, `per_position.jsonl`, `scripts/primary.py`): **NO**

**Primary:** K8 − K1 deep reward = **+0.002** (s.e. 0.014, paired by position, mean over 3 seeds; K1 0.529, K8 0.531). The bar is +0.05, so **NO**.

| policy (1 decision per position) | deep reward | held-out top-1 agreement with the teacher |
|---|---|---|
| RANDOM | 0.240 | |
| K8 stopped at tick 1 (mean of 3 seeds) | 0.202 | 6.6 / 14.0 / 14.6% |
| GREEDY (material, 2 ply) | 0.503 | |
| **K1** seeds 0 / 1 / 2 | 0.513 / 0.527 / 0.547 | 35.0 / 31.4 / 35.0% |
| **K8** seeds 0 / 1 / 2 | 0.520 / 0.507 / 0.567 | 34.6 / 33.2 / 36.0% |
| MAIA-1100 | 0.727 | |
| LEELA-BT4 (the teacher) | 0.960 | |

- **First scoring run:** the student rows were missing. My shell passed the nine `--policy-file` arguments as one word (zsh does not split an unquoted variable), so only the baselines were scored (`reward_no_students.txt`). The run was repeated with an argument array; its baseline rows are identical.
- **Predictions:**

  | | predicted | measured | |
  |---|---|---|---|
  | held-out agreement | about 35% | 31–36% | right |
  | deep reward | about 0.55 | 0.53 | right |
  | K8 − K1 | +0.03, NO | +0.002, NO | right |
  | K8's tick 8 over its tick 1 | +0.08 | +0.33 | wrong in size |

**Reading.**
1. **Distillation works:** a 143k-parameter CTM reading BT5's square states, trained 2,000 steps on 6.4k positions of Leela's policy, goes from random (0.24) to GREEDY's level (0.53). It agrees with Leela's top move a third of the time on held-out positions.
2. **Thinking does not help at this scale:** 8 ticks equal 1 tick (+0.002 ± 0.014). This is what §D1's predictions said for little data. The student overfits after 2k steps (pilot: held-out CE rises from 2.51 to 3.75 by 8k while training CE falls). The limit is data, not ticks.
3. **The tick-1 vs tick-8 gap (+0.33) is not evidence of thinking.** With the loss on the last tick only, the intermediate ticks are never trained to answer. Tick 1 (0.20) is *below* random, and agreement rises tick by tick only because the readout was fitted to tick 8. A thinking claim needs a loss that rewards answering at every tick (`--loss mean`, or CTM's certainty-selected tick), so that "later is better" is learned, not imposed.
4. **Next (one change at a time):**
   - **more teacher data** (the Lichess pools, 1.2 GB; ≥ 100k positions at about 0.4 s each is about 11 h on 4 CPU threads, or faster on bkk07 with an lc0 build there) until held-out CE stops improving with data;
   - then re-run K1 vs K8 with `--loss mean`, at the step count the larger data supports;
   - RL with the Stockfish reward comes after, from a student no longer limited by 6k positions.

## D2: is the student data-limited? (pre-registered 2026-11-09, before the data exists)

**Change from D1: data only.**
- The teacher is the same (BT4-1740, one node, T = 1).
- The positions are D1's 6,939 HCE positions plus the first **40,000** distinct final positions of Queen's Lichess pool `train-000.jsonl`. Windows that share a position with the eval games are excluded; game-over positions are dropped.
- The held-out set is D1's 500 HCE rows (unchanged, so held-out CE is comparable). They are not trained on.
- Everything else is as D1: `size s`, last-tick loss, batch 32, lr 1e-3, 3 seeds, K1 and K8.

**Pilot (as D1):** K8 seed 0, steps chosen among {2k, 4k, 8k, 16k, 32k} by held-out CE alone.

**Primary:** deep reward on R0b's 300 positions, **D2-K8 − D1-K8**, paired by position, mean over 3 seeds, s.e. over positions. Both are scored in one new `reward_check` run, with D1's moves re-audited.
- **DATA HELPS:** ≥ +0.05 and > 2 × s.e.
- **NO:** < +0.05.
- **INCONCLUSIVE:** otherwise.

**Reported:** K8 − K1 (D1's primary rule, as a second reading), held-out CE and agreement, and the train/held-out CE gap.

**Predictions:**
- Held-out top-1 agreement rises from 34% to about 45%, and the best step count moves from 2k to about 16k.
- Deep reward from 0.53 to about 0.62 (+0.09) → **DATA HELPS**.
- K8 − K1 stays under +0.05 (last-tick loss).

**Compute:** BT4 at about 0.4 s per position on 4 local threads, so 40k positions take about 4.5 h. The local lc0 build needs glibc 2.43; bkk07's is 2.36, so the dump runs locally, niced, stopping if a game starts, and is resumable.

**D2 pilot (2026-11-10, K8 seed 0, held-out teacher positions only; `benchmarks/d1_distill/d2_pilot.err`).**
- Held-out CE at the last tick, at the pre-registered checkpoints: 2k 2.516, 4k 2.298, 8k 2.254, **16k 2.199**, 32k 2.569.
- Top-1 agreement at those checkpoints: 25.2 / 37.8 / 36.8 / 38.2 / 38.6%.
- **Steps fixed at 16,000** for every D2 arm.
- D1's best held-out CE was 2.514 at 2k. D2 reaches 2.199, and its best step moves from 2k to 16k, as predicted.
- The train CE still falls to 2.26 by 32k while held-out CE rises after 16k, so the student overfits again, later.
- The held-out CE readings between checkpoints are noisy (±0.1 from one 2k checkpoint to the next).
- 0.04 s per step.

## D2 RESULT (2026-11-10, one `reward_check` run, R0b's 300 positions; `benchmarks/d1_distill/reward_d2.txt`, `per_position_d2.jsonl`, `scripts/primary_d2.py`): **DATA HELPS**

**Primary:** D2-K8 − D1-K8 deep reward = **+0.098** (s.e. 0.020, paired by position, mean over 3 seeds; D1-K8 0.531, D2-K8 0.629). This is ≥ +0.05 and more than 2 s.e., so **DATA HELPS**.

| policy (1 decision per position) | deep reward | held-out top-1 agreement | held-out CE (last tick) |
|---|---|---|---|
| RANDOM | 0.240 | | |
| GREEDY (material, 2 ply) | 0.503 | | |
| D1-K8, re-audited, seeds 0 / 1 / 2 | 0.520 / 0.507 / 0.567 | 34.6 / 33.2 / 36.0% | 2.51 / 2.49 / 2.46 |
| **D2-K1** seeds 0 / 1 / 2 | 0.640 / 0.623 / 0.623 | 36.4 / 40.6 / 38.8% | 2.20 / 2.16 / 2.22 |
| **D2-K8** seeds 0 / 1 / 2 | 0.627 / 0.620 / 0.640 | 38.2 / 39.4 / 40.2% | 2.20 / 2.16 / 2.22 |
| MAIA-1100 | 0.727 | | |
| LEELA-BT4 (the teacher) | 0.960 | | |

- **Re-audit:** D1-K8's deep rewards in this run are identical to D1's own run (0.520 / 0.507 / 0.567), and so are the baselines. There is no audit drift at 1M nodes.
- **Second reading:** D2-K8 − D2-K1 = **−0.000** (s.e. 0.013) → NO. Eight ticks still equal one tick, now at 7× the data.
- **Overfitting:** at 16k steps, train CE is 2.40–2.45 and held-out CE 2.16–2.22. The gap is small, while D1 overfit after 2k steps.
- **Predictions:**

  | | predicted | measured | |
  |---|---|---|---|
  | best step count | about 16k | 16k | right |
  | deep reward | about 0.62 (+0.09) → DATA HELPS | 0.629 (+0.098) | right |
  | held-out agreement | about 45% | 36–41% | too high |

  The held-out set is all HCE positions, while 86% of D2's training data is Lichess.

**Reading.**
1. **The student was data-limited.** Seven times more teacher positions takes it from GREEDY's level (0.53) to 0.63, more than a third of the way to Maia-1100 (0.73). The 143k-parameter CTM keeps improving with Leela's labels.
2. **Thinking still does not help** (K8 = K1 twice, at 6.4k and at 46k positions). This is with the loss on the last tick only. Nothing in the objective rewards using extra ticks: one tick can already read all 64 BT5 square states through attention, and BT5 has already done the computation.
3. **Next, one change at a time:**
   - **D3, thinking test:** `--loss mean` (or CTM's certainty-selected tick) on the D2 data, K1 vs K8. This gives the intermediate ticks a reason to answer, so that "later is better" has to be learned.
   - **More data:** the curve has not flattened. The next Lichess shard is about 4.5 h of teacher dump plus 1 h of cache per 40k positions.
   - **RL with the Stockfish reward:** from a D2 student, on positions outside R0b. It comes after D3.

## D3: does thinking help when every tick must answer? (pre-registered 2026-11-10, before any D3 run)

**Change from D2: the loss only.** K8 is trained with `--loss mean` (cross-entropy to the teacher averaged over all 8 ticks; the gradient is checked by finite differences in `chess_student` tests). Everything else is unchanged:
- data: D2's 46,439 training positions and the same 500 held out;
- `size s`, batch 32, lr 1e-3, seeds 0/1/2;
- **16,000 steps** (D2's pilot). No new pilot, so the arms are compared at D2's budget.

**K1 arm: D2-K1, reused unchanged.** With one tick, the mean over ticks is the last tick, so a K1 `--loss mean` run is the D2-K1 run itself.

**Evaluation:** one `reward_check` run on R0b's 300 positions with:
- K8-MEAN's tick-8 and tick-1 moves;
- D2-K1 and D2-K8, re-audited;
- the four baselines.

**Primary:** deep reward, **K8-MEAN (tick 8) − D2-K1**, paired by position, mean over 3 seeds, s.e. over positions.
- **THINKING HELPS:** ≥ +0.05 and > 2 × s.e.
- **NO:** < +0.05.
- **INCONCLUSIVE:** otherwise.

**Reported:**
- K8-MEAN tick 8 − its own tick 1. Now that every tick is trained to answer, this is a real within-network "does it improve as it thinks" reading.
- Held-out CE and agreement per tick.
- K8-MEAN − D2-K8 (the loss change alone).

**Predictions:**
- K8-MEAN − D2-K1 about +0.01 → **NO**. One tick already attends over all 64 BT5 square states, and BT5 has done the board computation, so ticks add little.
- K8-MEAN tick 8 − tick 1 about +0.03: its tick 1 is now trained, so it lands near K1 rather than below RANDOM.
- If NO, the "thinking" question needs inputs that leave computation undone, e.g. an earlier BT5 layer or raw planes, not more ticks over the last layer.

## D3 RESULT (2026-11-10, one `reward_check` run; `benchmarks/d1_distill/reward_d3.txt`, `per_position_d3.jsonl`, `scripts/primary_d3.py`): **NO**

**Primary:** K8-MEAN (tick 8) − D2-K1 deep reward = **−0.016** (s.e. 0.013, paired by position, mean over 3 seeds; D2-K1 0.629, K8-MEAN 0.613). This is below +0.05, so **NO**.

- **K8-MEAN tick 8 − its tick 1:** −0.007 (s.e. 0.011; tick 1 0.620). The network does not improve as it ticks.
- **Held-out CE and agreement per tick** (seeds 0 / 1 / 2) are flat from tick 1 to tick 8:
  - seed 0: 2.22 → 2.26;
  - seed 1: 2.20 → 2.19;
  - seed 2: 2.19 → 2.18;
  - agreement stays within ±2 points of each run's own tick 1.
- **K8-MEAN − D2-K8 (the loss change alone):** −0.016 (s.e. 0.014).
- **Re-audit:** D2-K1 and D2-K8 are identical to the D2 run.
- **Predictions:**

  | | predicted | measured | |
  |---|---|---|---|
  | primary | about +0.01, NO | −0.016, NO | right |
  | tick 8 − tick 1 | about +0.03 | −0.007 | wrong; zero within noise |
  | tick 1 near K1, not below RANDOM | | 0.620 vs 0.629 | right |

**Reading.** When every tick must answer, tick 1 already answers as well as tick 8. Over BT5's last layer, there is nothing left for the CTM's ticks to compute: the encoder has done the board work, and one attention read over the 64 square states recovers what the student can learn. This is three NOs for thinking (D1, D2's second reading, D3). Each is consistent with the input, not the tick count, being the limit.

**Next.**
- **Thinking test with computation left undone (D4):** the same student and loss, reading an *earlier* BT5 layer (or raw input planes), K1 vs K8. If ticks matter anywhere, it is where the input still needs computing. D4 needs a `bt5_cache --layer` run, one cache per layer.
- **Separately, data keeps paying:** D2 showed +0.098 for 7× the data. More Lichess shards are the cheap lever for playing strength. Stockfish-reward RL from the D2 student comes after.

## D4: does thinking help when the input still needs computing? (pre-registered 2026-11-10, before any D4 cache or run)

**Change from D3: the input layer only.** The student reads BT5's state after the **embedding (layer 0)** or after **layer 8** of 15, instead of the last layer. `bt5_cache --layers 0,8` writes both from one encoder pass; its layer-15 output is byte-identical to the D2 cache on a 40-position check. Everything else is as D3:
- D2's data, 500 held out;
- `--loss mean` (every tick answers), `size s`, batch 32, lr 1e-3;
- 16,000 steps (no new pilot; recorded as a risk: a weaker input may want a different step count);
- seeds 0/1/2.

**Arms:** K1 and K8 at layer 0, and K1 and K8 at layer 8. That is 12 runs.

**Evaluation:** one `reward_check` run on R0b's 300 positions with:
- the 12 runs' last-tick moves;
- K8's tick-1 moves at both layers;
- D2-K1 re-audited (the layer-15 K1);
- the baselines.

**Primary:** deep reward at **layer 0, K8 − K1**, paired by position, mean over 3 seeds. The rule is D1's:
- **THINKING HELPS:** ≥ +0.05 and > 2 × s.e.
- **NO:** < +0.05.
- **INCONCLUSIVE:** otherwise.

**Reported:**
- layer 8, K8 − K1 (the same rule, as a second reading);
- K1 reward by input layer (0, 8, 15 = D2-K1);
- per-tick held-out CE at each layer;
- K8 tick 8 − its tick 1 at each layer.

**Predictions:**
- K1 reward falls with earlier input: layer 0 about 0.40, layer 8 about 0.60 (15: 0.629).
- At layer 0, K8 − K1 about +0.04 → **NO** (just under the bar). Held-out CE falls tick by tick by ≥ 0.05 from tick 1 to tick 8: the ticks do some of the encoder's work, but a 143k-parameter CTM cannot redo 15 transformer layers in 8 ticks.
- At layer 8, K8 − K1 about +0.01.

## D4 RESULT (2026-11-10, one `reward_check` run; `benchmarks/d1_distill/reward_d4.txt`, `per_position_d4.jsonl`, `scripts/primary_d4.py`): **NO** (thinking), with a large unregistered finding about the input layer

**Primary:** layer 0, K8 − K1 deep reward = **+0.016** (s.e. 0.014; K1 0.522, K8 0.538). This is below +0.05, so **NO**.
- **Second reading, layer 8:** K8 − K1 = +0.022 (s.e. 0.013; K1 0.807, K8 0.829) → NO.
- **K8 tick 8 − tick 1:** layer 0 +0.007 (s.e. 0.013); layer 8 +0.012 (s.e. 0.009).
- **Per-tick held-out CE** (seeds 0 / 1 / 2): almost all of the change happens by tick 2, then it is flat.
  - layer 0: 2.71 → 2.74, 2.65 → 2.60, 2.66 → 2.65;
  - layer 8: 1.46 → 1.44, 1.36 → 1.30, 1.36 → 1.35.

| policy (1 decision per position) | deep reward | held-out top-1 agreement | held-out CE |
|---|---|---|---|
| RANDOM / GREEDY | 0.240 / 0.503 | | |
| K1, BT5 layer 0 (embedding) | 0.522 | 29–31% | 2.61–2.65 |
| K8, layer 0 | 0.538 | 30–32% | 2.60–2.74 |
| K1, layer 15 (last; = D2-K1, re-audited identical) | 0.629 | 36–41% | 2.16–2.22 |
| MAIA-1100 | 0.727 | | |
| **K1, layer 8** | **0.807** | **67–69%** | **1.38–1.41** |
| **K8, layer 8** | **0.829** | **68–72%** | **1.30–1.44** |
| LEELA-BT4 (the teacher) | 0.960 | | |

**Paired by position, mean over 3 seeds:**
- layer 8 K1 − layer 15 K1 = **+0.178** (s.e. 0.024);
- layer 0 K1 − layer 15 K1 = −0.107 (s.e. 0.024);
- layer 8 K8 − MAIA-1100 = **+0.102** (s.e. 0.026).

**Predictions:**

| | predicted | measured | |
|---|---|---|---|
| primary (layer 0 K8 − K1) | +0.04, NO | +0.016, NO | verdict right |
| held-out CE falls ≥ 0.05 tick 1 → 8 at layer 0 | yes | 1 seed of 3 | wrong |
| K1 at layer 0 | 0.40 | 0.52 | wrong |
| K1 at layer 8 | 0.60, below layer 15 | 0.81, far above | **wrong in direction** |

**Reading.**
1. **Thinking:** four NOs (D1, D2, D3, D4). At every input layer, the CTM's ticks add at most +0.02. Whatever the student learns, it learns by tick 2. Ticks over a fixed 64-token input are not where this student's strength comes from. A real test of thinking needs a task where the answer requires iterated computation the input does not already contain (search, multi-move tactics, blindfold state). It does not need more ticks over the same board.
2. **The input layer matters far more than anything tested so far.** BT5's layer 8 of 15 is a much better policy input for this student than its last layer: +0.18 deep reward, and held-out agreement 68% vs 38%.
   - A likely reason: the encoder is **Queen HCE-4's**. Its last layer was tuned to feed a language model (Queen's verbal bridge), not Leela's policy head, so the move-relevant information is clearer mid-stack.
   - **This was not pre-registered as a comparison.** It is a reported number on R0b's 300 positions.
   - Held-out teacher CE and agreement (independent of R0b) agree strongly: 1.39 vs 2.20 CE.
   - Before any claim that uses a chosen layer, the layer must be **selected on held-out teacher CE only** (a sweep, e.g. layers 4–12), then **confirmed on fresh positions** not in R0b, because R0b has now informed the layer choice.
3. **Strength:** a 143k-parameter CTM head on layer 8 plays at 0.83, above Maia-1100 (0.73), with one forward pass and no search. Data still pays (D2), and the layer-8 student has not been data-scaled.

**Next (in order):**
- **D5, layer selection:** sweep layers {4, 6, 8, 10, 12} on held-out teacher CE alone, K1 (thinking adds nothing). Then confirm the chosen layer against layer 15 on a **fresh** 300-position set from the eval games, not R0b, pre-registered.
- **Then:** more Lichess shards at the chosen layer; then Stockfish-reward RL from that student.

## D5a: is D4's layer gap a conditioning artefact? (pre-registered 2026-11-10, before any standardised run)

**Found after D4, from 300 cached training positions:**
- Layer 15's per-token RMS is 1.44, against 0.077 at layer 8.
- **884 of its 1,024 channels are essentially dead** (std below 1e-3; median std 4.9e-5).
- The live channels have std up to 9.7, and the top 16 channels hold 56% of the energy.
- Layer 8 is isotropic: feature std 0.05–0.48, top 16 channels hold 20%.

The CTM applies LayerNorm *after* its key/value projection, so overall scale is removed, but the projection itself is dominated by a few outlier channels. D4's "layer 8 beats layer 15" could therefore be conditioning, not content.

**Change: input only.** `d1_train --standardize` z-scores each input feature with the mean and std of the first 2,000 training rows (std floored at 1e-3 × the largest std). The same statistics are applied to held-out and eval states. Everything else is as D4's K1:
- D2 data, `--loss mean` (= last for K1), 16k steps, seeds 0/1/2.

**Arms:** L15-STD K1 and L8-STD K1. They are compared to D2-K1 (raw L15, held-out CE 2.16–2.22, mean 2.193) and D4's L8 K1 (raw, held-out CE 1.38–1.41, mean 1.393).

**Primary: held-out teacher CE**, not R0b reward, because R0b has already informed the layer question. The metric is the mean over seeds of L15-STD K1's last-tick held-out CE.
- **ARTEFACT:** ≤ 1.79. Standardising closes at least half of the 0.80 gap to raw L8.
- **CONTENT:** > 2.0. Layer 15 stays far worse; the gap is in what the layer holds.
- **PARTIAL:** otherwise.

**Reported:** L8-STD K1's held-out CE (does standardising also move layer 8?), held-out agreement, and both arms' R0b deep reward (descriptive only).

**Prediction:** PARTIAL leaning ARTEFACT, with L15-STD at about 1.8. Most of the gap is conditioning. With 140 live channels, layer 15 still carries the policy-relevant information Leela's own head reads, but some is lost to bf16 in the near-dead channels. L8-STD ≈ L8 raw (±0.03).

## D5a RESULT (2026-11-10; `benchmarks/d1_distill/d5a_*`): **CONTENT**

**Primary:** L15-STD K1 held-out CE (mean of 3 seeds) = **2.200** (2.217 / 2.213 / 2.169). This is above 2.0, so **CONTENT**.
- Standardising does not move layer 15 at all (raw D2-K1: 2.193). The layer-8 advantage is in what the layer holds, not in how it is scaled.

| arm (K1, 16k steps) | held-out CE (seeds 0 / 1 / 2) | held-out top-1 agreement |
|---|---|---|
| L15 raw (D2-K1) | 2.20 / 2.16 / 2.22 | 36–41% |
| L15-STD | 2.22 / 2.21 / 2.17 | 39–40% |
| L8 raw (D4) | 1.41 / 1.39 / 1.38 | 67–69% |
| L8-STD | 1.38 / 1.39 / 1.35 | 68–69% |

- **bf16 is not the cause either.** Layer 15's near-dead channels are near zero (|mean| median 1.1e-5) with about 2,000 distinct values each. Their std is about 700 bf16 ulps, so the cache keeps what is there; there is just almost nothing there.
- **Prediction:** PARTIAL leaning ARTEFACT, about 1.8. **Wrong:** 2.20, CONTENT. L8-STD ≈ L8 raw was right (−0.02).

**Reading.** In Queen HCE-4's BT5, layer 15 has about 140 live channels and carries much less of Leela's policy than layer 8 does. That fits an encoder whose top was adapted to feed a language model: Queen's bridge reads the last layer, not Leela's policy head. It is not verified against the original BT5 weights, which are not on disk. For a CTM chess student, the input should be chosen by layer, and the last layer is not the default.

**Next: D5, layer selection** (to be pre-registered with the confirmation-set mechanics).
1. Sweep layers {4, 6, 8, 10, 12}, K1, 3 seeds, 16k steps. Select the layer with the lowest mean held-out CE alone.
2. Confirm the chosen layer against layer 15 on **fresh** 300 positions from the eval games, with R0b's positions excluded, drawn before any student is scored on them.
3. Then data-scale and RL at the chosen layer.

## D5: which BT5 layer, confirmed on fresh positions (pre-registered 2026-11-10, before any sweep run or fresh position is drawn)

**Selection (held-out teacher CE only):**
- Arms: K1 students (`--loss mean`, 16k steps, D2 data, seeds 0/1/2) reading BT5 layers **{4, 6, 10, 12}**, plus D4's layer-8 K1 runs reused (same settings).
- One `bt5_cache --layers 4,6,10,12` pass.
- **Rule:** the chosen layer has the lowest mean (over seeds) last-tick held-out CE on D1's 500 HCE rows. Ties within 0.01 go to the earlier layer (cheaper encoder).
- No reward is computed for the sweep.

**Confirmation set (fresh; never seen by any arm or selection):**
- Source: the first 1,000 distinct final positions of Queen's held-out Lichess shard `val_test-000.jsonl`, through `teacher_dump` (for the history), with the eval games excluded.
- Then drop any position whose FEN is in D2's training data.
- Then `reward_check --balanced --positions 300 --dump-positions`: the first 300 with fast-verifier best wp in [0.2, 0.8].
- If fewer than 300 remain, use all and record the number.

**Primary:** deep reward on the fresh set, **chosen-layer K1 − layer-15 K1** (D2-K1's settings, retrained deterministically with the fresh eval positions; training does not read eval positions, so the networks are the same as before), paired by position, mean over 3 seeds.
- **LAYER HELPS:** ≥ +0.05 and > 2 × s.e.
- **NO:** < +0.05.
- **INCONCLUSIVE:** otherwise.

**Reported:** the sweep's held-out CE and agreement per layer, and the fresh-set rewards of RANDOM, GREEDY, MAIA-1100 and LEELA-BT4.

**Predictions:**
- Held-out CE is U-shaped, lowest at layer 8 or 10.
- On fresh Lichess positions, chosen − 15 is about +0.12: smaller than R0b's +0.18, since the selection effect is gone and the distribution is the training data's majority. → **LAYER HELPS**.

**D5 selection (2026-11-10; held-out teacher CE only, recorded before any fresh-set scoring).** Mean last-tick held-out CE over 3 seeds (top-1 agreement):

| layer | 0 | 4 | 6 | 8 | **10** | 12 | 15 |
|---|---|---|---|---|---|---|---|
| CE | 2.631 (30.1%) | 1.600 (59.6%) | 1.444 (64.4%) | 1.393 (67.5%) | **1.335 (69.8%)** | 1.598 (60.7%) | 2.193 (38.6%) |

**Layer 10 is chosen** (no tie: 0.058 below layer 8). The curve is U-shaped with the minimum at 10, as predicted. Layers 0 and 15 come from D4 and D2; layer 8 from D4.

## D5 RESULT (2026-11-10, fresh val_test-000 set, one `reward_check` run; `benchmarks/d1_distill/reward_d5.txt`, `per_position_d5.jsonl`, `scripts/primary_d5.py`): **LAYER HELPS**

**Primary:** layer 10 K1 − layer 15 K1 deep reward on 300 fresh positions = **+0.209** (s.e. 0.027, paired by position, mean over 3 seeds; L15 0.564, L10 0.773). This is ≥ +0.05 and more than 2 s.e., so **LAYER HELPS**.

| policy (fresh val_test set, 1 decision per position) | deep reward |
|---|---|
| RANDOM | 0.173 |
| GREEDY | 0.483 |
| K1 reading layer 15 (seeds 0 / 1 / 2) | 0.560 / 0.577 / 0.557 |
| MAIA-1100 | 0.683 |
| **K1 reading layer 10** (seeds 0 / 1 / 2) | **0.787 / 0.760 / 0.773** |
| LEELA-BT4 (the teacher) | 0.943 |

- **Determinism:** the retrained students' held-out CE equals the sweep runs' exactly for all 6, so the scored networks are the selected ones.
- **The fresh set's integrity:**
  - all 300 positions pass the balanced filter again;
  - none is in D2's training data or the eval games (579 val_test positions shared one with an eval game and were dropped);
  - it was drawn and committed (bcb2eee) before any student moved on it.
- **Prediction:** about +0.12, LAYER HELPS. The verdict is right; the size was under-predicted (+0.21). The R0b gap (+0.18 at layer 8) did not shrink on fresh positions.

**Reading.**
1. **The chess student's input should be BT5 layer 10, not the last layer.** It is a 143k-parameter CTM, one forward pass, no search, trained on 46k Leela-labelled positions. Reading layer 10, it plays at 0.77 on fresh Lichess positions: above Maia-1100 (0.68) and 82% of the way from RANDOM to the teacher.
2. **Ranked by size,** the levers so far are: input layer (+0.21) > data, 6.4k → 46k positions (+0.10) > ticks (0, four times).

**Next (chess line):**
- **D6, data at layer 10:** more Lichess teacher shards (about 4.5 h per 40k), a pilot for the step count, and the fresh set as the confirmation.
- **Then RL with the Stockfish reward** from the layer-10 student, on positions outside both R0b and the fresh set.
- **Thinking moves to tasks that need carried state** (blindfold chess, CR-1), where the input does not already hold the answer. That is the memory line's question, not the policy head's.

## D6: data at layer 10 (pre-registered 2026-11-10, before any D6 cache or run)

**Change from D5's layer-10 K1: data only.**
- **Added:** BT4-1740 labels on the first 40,000 distinct final positions of Lichess `train-001`, with eval-game positions excluded (972). D2 duplicates are dropped (25); none is in the fresh set's 1,000-position source. That leaves 39,975 positions.
- **D6 set:** the new rows followed by D2's set, so D1's 500 HCE rows stay last and held out. Training grows from 46,439 to 86,414 positions (1.86×).
- **Unchanged:** layer-10 states, K1, `--loss mean`, `size s`, batch 32, lr 1e-3, seeds 0/1/2.

**Pilot:** K1 seed 0. Steps are chosen among {16k, 32k, 64k} by held-out CE alone.

**Primary:** deep reward on the **fresh** val_test set (D5's 300 positions), **D6 − D5 layer-10 K1**, paired by position, mean over 3 seeds. Both are scored in one new `reward_check` run, with D5's moves re-audited.
- **DATA HELPS:** ≥ +0.05 and > 2 × s.e.
- **NO:** < +0.05.
- **INCONCLUSIVE:** otherwise.

**Reported:** held-out CE and agreement, and the pilot's curve.

**Prediction:**
- Held-out CE improves a little (1.335 → about 1.29), and the best step count moves to 32k.
- Deep reward is about +0.03 → **NO**. D2 gave +0.10 for 7× the data; 1.86× should give roughly a third of that.
- If NO, the next data step should be ≥ 4×, i.e. several shards at about 4 h each, or a faster teacher run on more threads.

## D6 RESULT (2026-11-10, fresh val_test set; `benchmarks/d1_distill/reward_d6.txt`, `per_position_d6.jsonl`, `scripts/primary_d6.py`): **NO**

**Primary:** D6 − D5 (layer-10 K1) deep reward on the fresh set = **+0.018** (s.e. 0.013; D5 0.773, D6 0.791; seeds 0.797 / 0.780 / 0.797). This is below +0.05, so **NO**. D5's moves re-audit identical (0.787 / 0.760 / 0.773).

- **Pilot (K1 seed 0, held-out CE):** 16k 1.266, **32k 1.258**, 64k 1.296. Steps fixed at 32k.
- **Arms at 32k:** held-out CE 1.258 / 1.263 / 1.238 (mean 1.253, against D5's 1.335); agreement 72–73% (against 68–72%).
- **Train CE** is 1.94–2.01, *higher* than held-out CE. The training data is mostly Lichess, which is harder for the student than the HCE held-out rows. The student is not memorising; it is under-fitting the training distribution.
- **Predictions:**

  | | predicted | measured | |
  |---|---|---|---|
  | held-out CE | about 1.29 | 1.253 | better than predicted |
  | step count | 32k | 32k | right |
  | primary | +0.03, NO | +0.018, NO | right |

**Reading.** At layer 10, 1.86× the data buys +0.02 in reward and −0.08 in held-out CE. The data curve is flattening for this student. The train CE (about 2.0) staying above held-out and barely falling from 32k to 64k steps points to **capacity**: `size s` is d_model 128, 143k parameters, reading 64 × 1024 inputs.

**Next:** D7, capacity. `size m` (d_model 256) and `size l` (512) on the D6 data at layer 10, K1, with a pilot for steps, scored on the fresh set against D6. That is one change. RL with the Stockfish reward follows from the best supervised student.

## D7: capacity (pre-registered 2026-11-10, before any D7 run)

**Change from D6: the CTM size only.** `size m` (d_model 256, d_input 128) and `size l` (d_model 512, d_input 128) against D6's `size s`. Unchanged:
- D6 data, BT5 layer 10, K1, `--loss mean`;
- batch 32, lr 1e-3, seeds 0/1/2.

**Pilots:** seed 0 for each of m and l, to 64k steps. Each size's step count is chosen among {16k, 32k, 64k} by its own held-out CE.

**Size selection:** between m and l, the one with the lower mean held-out CE over 3 seeds at its chosen step count. Ties within 0.01 go to m. No reward is used.

**Primary:** deep reward on the fresh set, **chosen size − D6 (size s)**, paired by position, mean over 3 seeds. Both are scored in one new `reward_check` run, with D6's moves re-audited.
- **CAPACITY HELPS:** ≥ +0.05 and > 2 × s.e.
- **NO:** < +0.05.
- **INCONCLUSIVE:** otherwise.

**Reported:** both sizes' held-out CE, train CE and parameter counts, and the unchosen size's reward (descriptive).

**Prediction:**
- l is chosen, with held-out CE about 1.17 and train CE about 1.80.
- Deep reward about +0.04 → **INCONCLUSIVE** at about 2 s.e.
- Leela's own policy head on these states is far larger. A small recurrent head may need more than 4× width to close much of the remaining 0.15 gap to the teacher.

## D7 RESULT (2026-11-12, fresh val_test set; `benchmarks/d1_distill/reward_d7.txt`, `per_position_d7.jsonl`, `scripts/primary_d7.py`): **NO**

**Primary:** size m − size s (D6) deep reward on the fresh set = **+0.004** (s.e. 0.012; s 0.791, m 0.796; m seeds 0.783 / 0.797 / 0.807). Below +0.05, so **NO**. D6's moves re-audit identical (0.797 / 0.780 / 0.797).

- **Run note.** The run was interrupted once (session end) during the large pilot and resumed on 2026-11-12; the large pilot was rerun from scratch, and the finished medium runs were kept.
- **Pilots (seed 0, held-out CE at 16k / 32k / 64k):** m 1.256 / **1.226** / 1.227; l 1.263 / **1.226** / 1.283. Both fixed at 32k.
- **Arms at 32k:**

  | size | d_model | core params | held-out CE (seeds) | mean | train CE | agreement | deep reward (seeds) | mean |
  |---|---|---|---|---|---|---|---|---|
  | s (D6) | 128 | 143k | 1.258 / 1.263 / 1.238 | 1.253 | 1.94–2.01 | 72–73% | 0.797 / 0.780 / 0.797 | 0.791 |
  | m | 256 | 367k | 1.226 / 1.207 / 1.213 | 1.215 | 1.90–1.97 | 74–76% | 0.783 / 0.797 / 0.807 | 0.796 |
  | l | 512 | 663k | 1.226 / 1.206 / 1.238 | 1.223 | 1.85–1.94 | 73–74% | 0.797 / 0.820 / 0.800 | 0.806 |

- **Size selection:** m 1.215 against l 1.223 is within 0.01, so the tie rule picks **m**.
- **Unchosen size (descriptive):** l − s = +0.014 (s.e. 0.013). Also below the bar.
- **Predictions:**

  | | predicted | measured | |
  |---|---|---|---|
  | chosen size | l | m (tie rule) | wrong |
  | held-out CE | about 1.17 | 1.215 | wrong, smaller gain |
  | train CE | about 1.80 | 1.90–1.97 | wrong |
  | primary | +0.04, INCONCLUSIVE | +0.004, NO | wrong, smaller |

**Correction to the D6 reading.** D6 read "train CE about 2.0, above held-out CE" as under-fitting and so as a capacity limit. That was wrong. The targets are soft (teacher policy at T=1), so CE is bounded below by the teacher's entropy, and that differs by source (measured after D7 on `teacher_bt4_d6.jsonl`):
- train rows: mean teacher entropy **1.449** (Lichess part 1.480);
- held-out rows (HCE): **0.488**.

So the excess over the teacher (roughly the KL) is about 0.5 on train (1.94 − 1.45, size m) and about **0.73 on held-out** (1.215 − 0.488). That is an ordinary generalisation gap, not under-fitting. The held-out rows are also from a different source (HCE) than 99% of the training data.

**Reading.** 4.6× the parameters moves held-out CE by −0.03 to −0.04 and reward by +0.00 to +0.01. Width is not the limit at this data size. With D6 (data, +0.018) and D1–D4 (ticks, 0), the supervised student at layer 10 sits at about **0.79–0.81**, against the teacher's 0.943. Large also over-fits past 32k steps (1.283 at 64k).

**Next.**
- Future runs log teacher entropy and report KL (CE − entropy) beside CE, on a held-out set drawn from the same source as training.
- Supervised levers left are a ≥ 4× data step or sharper targets. Neither is cheap, and D6 says data is flattening.
- The goal's next step is **RL with the Stockfish reward**, starting from a D6/D7 student, on positions outside R0b and the fresh set. It trains on the measure that is scored, where the teacher's policy is only a proxy. To be pre-registered as D8.

## D8: Stockfish reward in the targets (pre-registered 2026-11-12, before any label on a training row or any D8 run)

**Why.** D5–D7 leave the layer-10 student at about 0.79–0.81. A post-hoc look at D7's scored moves on the fresh set (descriptive; teacher policy dumped on the 300 fresh positions afterwards) says where the loss is:
- The student and the teacher's top move agree on 61–64% of positions. Reward is 0.94 when they agree and **0.53–0.56 when they disagree**. All of the gap to the teacher is in the disagreements.
- Of the student's 61–66 blunders per seed: about 10 are the teacher's own top move; about 15 more have teacher p ≥ 0.10 (plausible alternatives the soft target rewards); and **19–31 have teacher p < 0.01** (the target already says no; these are fitting errors).

So a share of the blunders is *in the target*. The teacher's policy is a proxy for the reward. D8 puts the reward itself into the target.

This look used the fresh set, so the fresh set has now informed a design choice (which moves to label). The choice is coarse, and D8's verdict still comes from a pre-registered comparison on it.

**Method (one-step RL as reward-filtered distillation).** The task is a one-move decision, so the reward of each candidate move can be measured outright with no sampling:
- `reward_label` (new, `crates/modgrad-chess/src/bin/reward_label.rs`) audits, on every training row of `teacher_bt4_d6.jsonl` (86,414 rows; the 500 held-out rows are untouched), each move with teacher p ≥ 0.02 and always the teacher's top move. It uses the same `Judge::audit` as the scored reward at the **fast** budget (20k nodes). The deep budget is used only for scoring.
- `scripts/build_d8_targets.py` rewrites the training targets:
  - **RF:** p′ ∝ p · 1[audited and drop < 0.05]. If no audited move passes, all mass goes to Stockfish's best move.
  - **TOPK (control):** p′ ∝ p on the teacher's top-k moves, where k is the size of RF's support on that row. Same sharpening, no Stockfish information except the count.
- The trainer is unchanged. Size s, layer 10, K1, `--loss mean`, batch 32, lr 1e-3, **32k steps** (D6's; no pilot and no selection), seeds 0/1/2.

The labeller was smoke-tested on 40 fresh positions for plumbing only; that output was deleted and is not used.

**Primary:** deep reward on the fresh set, **RF − D6**, paired by position, mean over 3 seeds, one new `reward_check` run with D6's moves re-audited (`scripts/primary_d8.py`).
- **REWARD HELPS:** ≥ +0.05 and > 2 × s.e.
- **NO:** < +0.05.
- **INCONCLUSIVE:** otherwise.

**Secondary (descriptive):** RF − TOPK (is it the Stockfish label or the sharpening?) and TOPK − D6. Also reported: label statistics (mean support, how often the teacher's top move fails the fast audit, how often the fallback is used), and held-out CE against the unchanged teacher rows (expected to rise for both arms, since the targets differ).

**Prediction:**
- Labels: mean RF support about 2.5 moves; teacher's top move fails the fast audit on about 5% of rows; fallback under 1%.
- RF − D6 about **+0.03 → NO**. The filter can fix at most the blunders that sit in the target (about 25 of 300, +0.08), and the student must generalise the filter to unseen positions; the p < 0.01 blunders are untouched.
- TOPK − D6 about +0.01; RF − TOPK about +0.02.
- If RF helps at all, the on-policy step follows: audit the student's own top moves on positions it was not trained on, and penalise the bad ones.

## D8 RESULT (2026-11-12, fresh val_test set; `benchmarks/d1_distill/reward_d8.txt`, `per_position_d8.jsonl`, `scripts/primary_d8.py`): **NO**

**Primary:** RF − D6 deep reward on the fresh set = **−0.000** (s.e. 0.012; D6 0.791, RF 0.791; RF seeds 0.800 / 0.780 / 0.793). **NO.** D6's moves re-audit identical.

- **Secondary:** RF − TOPK +0.011 (s.e. 0.011; TOPK 0.780, seeds 0.797 / 0.770 / 0.773). TOPK − D6 −0.011 (s.e. 0.010).
- **Labels** (`labels_d8.jsonl.gz`, 473,301 fast audits on 86,414 rows, 101 audits/s):
  - mean RF support 4.86 moves, out of 5.46 audited per row;
  - only 34.1% of rows lose any teacher move with p ≥ 0.02;
  - the teacher's top move fails the fast audit on 2.7% of rows;
  - the fallback to Stockfish's best move is used on 0.03%.
- **Held-out CE** against the unchanged teacher rows rises as expected (RF 1.56–1.65, TOPK 1.51–1.55, against D6's 1.25); agreement is 71–74%, as in D6.
- **On the fresh set:** agreement with the teacher's top move is D6 0.626, RF 0.608, TOPK 0.613; mean deep drop is 0.050 / 0.053 / 0.050. The filter changed the student's behaviour very little.
- **Predictions:**

  | | predicted | measured | |
  |---|---|---|---|
  | RF support | about 2.5 | 4.86 | wrong; most plausible teacher moves pass |
  | teacher top move fails | about 5% | 2.7% | lower |
  | fallback | under 1% | 0.03% | right |
  | RF − D6 | +0.03, NO | −0.000, NO | right verdict, smaller |
  | TOPK − D6 | +0.01 | −0.011 | wrong sign, within noise |
  | RF − TOPK | +0.02 | +0.011 | about right, within noise |

**Reading.** The teacher's plausible moves are mostly acceptable by Stockfish: only about 11% of audited moves fail. The training set is not balanced like the fresh set, so many positions have several passing moves. Cleaning the target therefore changes little, and the student's blunders are not caused by the target. They are errors of the student's own function on unseen positions.

**Head form ruled out (post-hoc, `scripts/additive_bound.py`).** The head is additive, `a(from) + b(to) + c(promo)`. Fitted separately on each position (the best any additive head could do), it reproduces the teacher almost exactly:

| set | additive-oracle KL | top-1 agreement with the teacher |
|---|---|---|
| held-out 500 | 0.007 | 99.8% |
| fresh 300 | 0.017 | 99.0% |

So the additive head can express the teacher's policy on a position. The limit is in computing the right `h` from the 64 square states.

**Where this leaves the supervised student.** Five changes have now left it at about 0.79 on the fresh set: ticks (D1–D4), 1.86× data (D6), 4.6× width (D7), reward-filtered targets (D8), and the head's form (ruled out above). Only the input layer moved it (D5, +0.21).

**Next: D9, a reader baseline that is missing.** Every student so far pools the 64 square states into one vector `h` and reads all moves from it. Leela's own policy head reads a move from its from-square and to-square states directly. A per-square probe on the same layer-10 states, with no CTM, says whether 0.79 is what these features give or what the pooled reader loses:
- if the probe is also about 0.79, the features and data are the limit, and the reader is fine;
- if the probe is well above, the CTM student should read per-square states for its move logits, and that is the next change to the CTM.

## D9: per-square probe, no CTM (pre-registered 2026-11-12, before any probe training run)

**Question.** Is about 0.79 what the layer-10 states and 86k positions give, or what the pooled reader loses?

**Probe** (`crates/modgrad-tasks/src/bin/d9_probe.rs`; gradients checked against finite differences, worst relative error 4e-4 on parameters that carry gradient). A move's logit is read from its own two squares:

`logit(m) = (P x_from · Q x_to) / sqrt(r) + wf · x_from + wt · x_to + c[promo]`

- **LIN:** r = 0, the two linear terms only (2,053 parameters).
- **BIL:** r = 64 (133,125 parameters, close to size s's 143k).
- Inputs are z-scored per feature (D5a showed this does not change the CTM student's result at these layers).
- Everything else is D6's: `teacher_bt4_d6.jsonl`, layer 10, CE to the teacher, batch 32, lr 1e-3, the same 500 held-out rows, seeds 0/1/2.
- **Pilot:** seed 0 of each arm to 64k steps; the step count is chosen among {16k, 32k, 64k} by held-out CE.

**Primary:** deep reward on the fresh set, **BIL − D6**, paired by position, mean over 3 seeds, one new `reward_check` run with D6's moves re-audited (`scripts/primary_d9.py`).
- **READER LIMITS:** ≥ +0.05 and > 2 × s.e. The pooled reader loses reward that per-square reading keeps; the CTM student should read per-square states for its logits.
- **FEATURES LIMIT:** |BIL − D6| < 0.05. The reader is not the limit at this layer and data size.
- **CTM BETTER:** ≤ −0.05 and beyond 2 × s.e.
- **INCONCLUSIVE:** otherwise.

**Reported:** LIN's reward (how much is linearly readable from two squares), both arms' held-out CE and agreement, and BIL's agreement with the teacher's top move on the fresh set.

**Prediction:**
- BIL held-out CE about 1.05 (D6: 1.25); reward about 0.84, so BIL − D6 about **+0.05, borderline READER LIMITS / INCONCLUSIVE**. Leela's own policy head is a from-square × to-square bilinear read of its last-layer states, so layer-10 states should already be organised for it.
- LIN about 0.65: below D6, near Maia.

## D9 RESULT (2026-11-12, fresh val_test set; `benchmarks/d1_distill/reward_d9.txt`, `per_position_d9.jsonl`, `scripts/primary_d9.py`): **READER LIMITS**

**Primary:** BIL − D6 deep reward on the fresh set = **+0.052** (s.e. 0.017; D6 0.791, BIL 0.843; BIL seeds 0.827 / 0.847 / 0.857). That is ≥ +0.05 and 3 s.e., so **READER LIMITS**, just over the bar. D6's moves re-audit identical.

**The linear probe is the larger finding.** LIN − D6 = **+0.062** (s.e. 0.017; LIN 0.853, seeds 0.853 / 0.857 / 0.850).

| reader | parameters | training time | held-out CE | held-out agreement | fresh agreement with teacher top move | deep reward |
|---|---|---|---|---|---|---|
| CTM size s, pooled (D6) | 143k | about 7 min | 1.253 | 72–73% | 0.626 | 0.791 |
| CTM size l, pooled (D7) | 663k | about 13 min | 1.223 | 73–74% | — | 0.806 |
| **LIN**, per-square | **2,053** | **37 s** | **0.719** | 90–91% | 0.701 | **0.853** |
| BIL, per-square, r = 64 | 133k | about 9 min | 0.743 | 88–90% | 0.647 | 0.843 |
| teacher (Leela BT4) | | | | | 1 | 0.943 |

- **Pilots (held-out CE at 16k / 32k / 64k):** LIN 0.723 / 0.721 / **0.715**; BIL 0.756 / 0.757 / **0.722**. Both chose 64k, the edge of the grid. BIL is still improving there, so it is not converged; LIN is flat from 16k.
- **Excess over the teacher's entropy (0.488) on held-out:** LIN 0.23, against 0.77 for D6.
- **Predictions:**

  | | predicted | measured | |
  |---|---|---|---|
  | BIL held-out CE | about 1.05 | 0.743 | wrong, much better |
  | BIL − D6 | +0.05, borderline | +0.052, READER LIMITS | right |
  | LIN reward | about 0.65 | 0.853 | wrong by 0.20; LIN is the best reader so far |

**Reading.**
- Two linear maps of 1,024 weights each, applied to a move's from-square and to-square states, beat every CTM student so far, with 70× to 320× fewer parameters. The layer-10 states carry the policy in a form that is **linearly readable per square**.
- The pooled CTM reader discards that. It attends over the 64 squares into one vector and has to rebuild, for every move, what was already sitting at two squares. This is why data (D6), width (D7) and targets (D8) did not move it: none of them changes the reader.
- This also re-frames D1–D4. "Ticks do not help" was measured on a reader that loses the per-square signal. It is not yet a statement about thinking on top of a good reader.
- The bilinear term adds nothing over the linear terms at this budget (BIL ≤ LIN). BIL contains LIN, so this is optimisation, not capacity.
- LIN's remaining gap to the teacher is 0.09. Its fresh-set agreement with the teacher's top move is 0.70.

**Next: D10, the CTM on top of the per-square read.** The student's logit becomes `wf · x_from + wt · x_to + h · (FROM + TO + PROMO)`: the linear per-square read plus the CTM's pooled term. The questions, in order:
1. Does the CTM term add reward over LIN alone (K1)?
2. With the easy part read linearly, do ticks help now (K8 against K1)?

## D10: the CTM on top of the per-square read (pre-registered 2026-11-12, before any D10 run)

**Change.** `Student::enable_skip` (`d1_train --skip`): a move's logit is `wf · x_from + wt · x_to + h · (FROM + TO + PROMO)`. The first two terms are D9's LIN read, zero-initialised and trained jointly; the last is the CTM's pooled term, as before. Gradients for `wf` and `wt` are checked against finite differences in `student_gradients_match_finite_differences`.

**Arms.** Size s, layer 10, D6 data, `--standardize --skip --loss mean`, batch 32, lr 1e-3, seeds 0/1/2:
- **SKIP-K1:** 1 tick.
- **SKIP-K8:** 8 ticks, scored at tick 8.
- **Baseline:** D9's LIN, re-audited in the same `reward_check` run.

**Pilot:** SKIP-K1 seed 0 to 64k steps; the step count is chosen among {16k, 32k, 64k} by held-out CE and used for both arms.

**Primaries** (deep reward on the fresh set, paired by position, mean over 3 seeds; `scripts/primary_d10.py`):
1. **SKIP-K1 − LIN.** **CTM ADDS** if ≥ +0.05 and > 2 × s.e.; **NO** if < +0.05; otherwise INCONCLUSIVE.
2. **SKIP-K8 − SKIP-K1.** **THINKING HELPS** if ≥ +0.05 and > 2 × s.e.; **NO** if < +0.05; otherwise INCONCLUSIVE.

**Reported:** held-out CE and agreement for each arm; SKIP-K8's reward at tick 1 and tick 8.

**Caveat.** The fresh set has now given the verdict for D5 to D9. Its positions were never trained on, but five experiments have been chosen in the light of its scores. A positive D10 result should be re-checked on a second fresh set before it is relied on.

**Prediction:**
- SKIP-K1 held-out CE about 0.66 (LIN 0.72); reward about 0.865, so SKIP-K1 − LIN about **+0.01 → NO**. What two squares cannot give is global context; a 143k pooled CTM adds a little of it.
- SKIP-K8 − SKIP-K1 about **0.00 → NO**. Four earlier tests found no gain from ticks on a fixed board.

## D10 RESULT (2026-11-12, fresh val_test set; `benchmarks/d1_distill/reward_d10.txt`, `per_position_d10.jsonl`, `scripts/primary_d10.py`): **NO** and **NO**

1. **SKIP-K1 − LIN = +0.010** (s.e. 0.010; LIN 0.853, SKIP-K1 0.863; seeds 0.863 / 0.867 / 0.860). **NO**: the CTM term adds no reliable reward over the linear per-square read.
2. **SKIP-K8 − SKIP-K1 = −0.004** (s.e. 0.005; SKIP-K8 0.859; seeds 0.860 / 0.867 / 0.850). **NO**: thinking does not help. Within SKIP-K8, tick 8 − tick 1 = −0.003 (s.e. 0.003).

- **Pilot (SKIP-K1 seed 0, held-out CE):** **16k 0.726**, 32k 0.728, 64k 0.756. Steps fixed at 16k. With more steps the CTM term over-fits (agreement falls from 90.4% to 86.4%).
- **Held-out CE:** SKIP-K1 0.726 / 0.721 / 0.734; SKIP-K8 0.724 / 0.724 / 0.730 at every tick. LIN alone was 0.719. The CTM term does not lower held-out CE at all.
- LIN's moves re-audit identical (0.853 / 0.857 / 0.850).
- **Predictions:**

  | | predicted | measured | |
  |---|---|---|---|
  | SKIP-K1 held-out CE | about 0.66 | 0.727 | wrong; no gain over LIN |
  | SKIP-K1 − LIN | +0.01, NO | +0.010, NO | right |
  | SKIP-K8 − SKIP-K1 | 0.00, NO | −0.004, NO | right |

**Reading.** Once the policy is read linearly from each move's two squares, a 143k pooled CTM adds nothing measurable, and eight ticks add nothing to that. On a fully visible board with these encoder states, the per-move answer is already computed. The remaining 0.08 to the teacher is what the encoder's later computation adds, and no small reader on top of layer 10 recovers it with 86k positions.

## Where the D series stands (2026-11-12)

| lever | test | effect on deep reward |
|---|---|---|
| reader: per-square instead of pooled | D9 | **+0.06** (0.791 → 0.853) |
| input layer: 10 instead of 15 | D5 | **+0.21** |
| data: 6.4k → 46k | D2 | **+0.10** |
| data: 46k → 86k | D6 | +0.02 |
| width: 143k → 367k / 663k | D7 | +0.00 / +0.01 |
| Stockfish reward-filtered targets | D8 | 0.00 |
| CTM term on top of the per-square read | D10 | +0.01 |
| ticks (K8 against K1), five tests | D1–D4, D10 | 0.00 |

- Best student: SKIP-K1 or LIN at about **0.86**, against Maia-1100 at 0.68 and the teacher at 0.94.
- **The fixed-board distillation line is closed for the CTM.** The board is fully given at every step, so there is nothing to carry and nothing to think about that the encoder has not done. This is the same conclusion R0–D4 pointed to, now with the reader confound removed.
- The CTM's case has to be made where the state is **not** given: blindfold chess (moves in, no board) and the carried-state tasks. There the per-square lesson applies directly: the model's carried state should be per-square (64 slots), and moves should be read from the from-square and to-square slots. That is also E29's write-time per-entity slot, with squares as the entities.

## D11: RL with the Stockfish reward as the objective (pre-registered 2026-11-12, before any D11 run)

**Why.** D8 put the reward into the *targets* and still asked the student to match the teacher's distribution over the passing moves. The scored measure does not ask for that. It asks only that the chosen move passes. When the students disagree with the teacher's top move they are still right about half the time (D8's look), so matching the teacher is a stricter job than the reward needs.

**Objective.** A position is a one-step decision and D8's labels give the reward of every plausible move, so the expected reward of the policy is known exactly. No sampling is needed:

`loss = (1 − λ) · CE(teacher) − λ · log Σ_m π(m) r(m)`

- r(m) = 1 if the move passed the fast Stockfish audit (drop < 0.05) in `labels_d8.jsonl`, else 0. Unaudited moves (teacher p < 0.02) count as 0. If no audited move passes, Stockfish's best move gets 1.
- The second term is the log-probability that a move sampled from the policy earns the reward. Its gradient on the logits is `π − π·r / Σπr`: the policy-gradient direction with an exact baseline.
- `d9_probe --labels … --rl-weight λ`; gradients checked against finite differences at λ = 0.7.

**Arms.** The best reader so far, LIN (per-square linear, D9), on the D6 data at layer 10, 64k steps (D9's count; no pilot, no selection), seeds 0/1/2:
- **LIN-RL:** λ = 1, the reward alone, from scratch.
- **LIN-MIX:** λ = 0.5.
- **Baseline:** D9's LIN (λ = 0), re-audited in the same `reward_check` run.

**Primary:** deep reward on the fresh set, **LIN-RL − LIN**, paired by position, mean over 3 seeds (`scripts/primary_d11.py`).
- **RL HELPS:** ≥ +0.05 and > 2 × s.e.
- **NO:** < +0.05.
- **INCONCLUSIVE:** otherwise.

**Secondary:** LIN-MIX − LIN; each arm's agreement with the teacher's top move on the fresh set.

**Caveats.** Training labels are fast audits (20k nodes); scoring is deep. The fresh set has judged D5–D10.

**Prediction:**
- LIN-RL: agreement with the teacher's top move falls (0.70 → about 0.62); reward 0.853 → about 0.87, so **+0.02 → NO**.
- LIN-MIX about +0.02 as well.
- A linear read of two squares has little room to use the freedom the objective gives it.

## D11 RESULT (2026-11-12, fresh val_test set; `benchmarks/d1_distill/reward_d11.txt`, `per_position_d11.jsonl`, `scripts/primary_d11.py`): **NO** (+0.023, 1.8 s.e.)

**Primary:** LIN-RL − LIN deep reward on the fresh set = **+0.023** (s.e. 0.013; LIN 0.853, LIN-RL **0.877**; seeds 0.880 / 0.860 / 0.890). Below +0.05, so **NO** by the rule. LIN's moves re-audit identical.

- **Secondary:** LIN-MIX − LIN = −0.000 (s.e. 0.006; LIN-MIX 0.853, seeds 0.867 / 0.843 / 0.850).
- **Fast reward** (the budget the labels were made at): LIN 0.877, LIN-RL 0.900, LIN-MIX 0.872.
- **Agreement with the teacher's top move on the fresh set:** 0.701 / 0.701 / 0.700 for LIN / LIN-RL / LIN-MIX. LIN-RL's held-out agreement is 89–90%, as LIN's.
- LIN-RL's held-out CE to the teacher is 1.30–1.36 (LIN 0.72): it no longer models the teacher's distribution, as intended.
- **Predictions:**

  | | predicted | measured | |
  |---|---|---|---|
  | LIN-RL − LIN | +0.02, NO | +0.023, NO | right |
  | LIN-MIX − LIN | +0.02 | −0.000 | wrong |
  | LIN-RL agreement with teacher top move | falls to 0.62 | 0.701, unchanged | wrong |

**Reading.**
- Training on the reward alone gives the best student so far (0.877), with all three seeds at or above every LIN seed. The gain is 1.8 s.e., below the pre-registered bar, so it is not claimed.
- The policy still picks the teacher's top move exactly as often. The +0.02 comes from the positions where it does not: there it picks a passing move a little more often.
- Half reward, half teacher gives nothing. The teacher term dominates a mixed loss.
- Like D8, this says the labels on teacher-plausible moves carry little that the teacher's policy does not. A linear two-square reader is near what these states and 86k positions give.

**RL so far, in one place.** Stockfish reward in the targets (D8): 0.00. Stockfish reward as the objective (D11): +0.02, not significant. Both use reward labels on the teacher's plausible moves at the teacher's training positions. What has not been tried is reward on positions the teacher data does not cover (self-play or search-generated positions), which needs many more labelled positions than the 86k here.
