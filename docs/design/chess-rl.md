# Chess RL with Leela as teacher: does chess skill in embedding space make a better agent? (plan)

Written 2026-11-03. A plan, not a pre-registration. Its first experiment (CR-1, §5) is stated here with a decision rule. Each later step gets its own registration before it runs.

## 0. The bet, made testable

**Tommi's take:** if a ~4B model becomes really good at chess *in language*, and especially if the chess works through embedding space, it may become a smarter agent in general.

**The sharp version tested here:** RL with **verifiable rewards on state tracking** makes a model better at tracking state *outside chess*, without losing general ability. Chess is the cheapest unlimited source of such rewards.

**What counts:**
- Transfer to non-chess state tracking with general ability intact.
- Better chess alone is not the claim.

**Prior evidence, to be checked before we lean on it:**
- RL self-play on simple games (SPIRAL, 2025) was reported to lift maths benchmarks by a few points.
- Queen (arXiv 2610.03695) made SmolLM3-3B strong at chess: 1782 → 2697 by self-distillation. It still plays below its teacher (the "verbalization debt"), and I recall no broad transfer claim there.
- Narrow RL often costs general ability. The unified-training paper (arXiv 2610.40564) shows that mixing general data back in is what prevents it.

## 1. What we already have

| Piece | Where | State |
|---|---|---|
| Leela (lc0) built locally, plus a Maia-1100 net | `~/rotko/queen-work/engines/` | Built (eigen CPU backend only). Maia-1100 predicts a ~1100-rated human's move: a sparring partner, not a teacher |
| **Leela BT4-1740** (the strong transformer net Queen's code names) | `engines/dl-2026-11-03/lc0net/BT4-1740.pb.gz` (365 MB, storage.lczero.org) | Downloaded 2026-11-03 with the user's go. **≈ 1 node/s on CPU (eigen)**: usable only offline (policy/value on fixed positions) or with a GPU backend. Not the RL verifier |
| **Stockfish 19** | `engines/dl-2026-11-03/stockfish/stockfish/stockfish-linux-x86-64-universal` (official GitHub release sf_19) | Downloaded 2026-11-03. ≈ 550k nodes/s on CPU, depth 18 in 0.5 s: **the RL verifier** (`Judge` over UCI) |
| Queen curriculum data, stages 1–4 (~490 MB) | `~/rotko/queen-work/data/stage1..4` | Generated earlier |
| Queen's self-distillation miner (Algorithm 1) | `modgrad-chess/src/distill.rs` | Ported |
| **The RL reward:** `Judge::is_mistake` / `audit` (a move against the engine's best, in win probability) over any UCI engine (`Evaluator`, `EvalPool`) | `modgrad-chess/src/judge.rs`, `eval.rs` | In tree. Checked 2026-11-03: local lc0 + Maia-1100 answers UCI on CPU (eigen backend, ≈ 300 nodes/s). Maia is a weak human-like sparring net, not a teacher |
| UCI engine pool, encoders (Lc0-style POV), PGN, Elo, tablebase | `modgrad-chess` | In tree |
| Frozen-LM "mouth": a board encoder speaks through gated cross-attention into frozen SmolLM3-3B (the Queen/Flamingo pattern) | `modgrad-mouth` | Built, smoke-tested |
| Unified training: weighted MLE, MaxRL/REINFORCE/TailRL weights, mixture schedules, generator→trainer loop | `modgrad-training` (8800c6f, 60d84f4) | Built, tested |
| Blindfold chess across contexts (carried-state benchmark) | `docs/design/blindfold-chess.md` | Registered (3c859b2), not built |
| Lichess games, our Magnus/Carlsen store and encoders | `data/lichess/` | In use |

## 2. Two input routes, and why the embedding route matters

- **Text route.** The board arrives as SAN moves or a FEN string. Simple, but the model reasons over notation. That is next-token prediction on one rendering of the board: a bad view, in the JEPA paper's terms.
- **Embedding route.** A board encoder's states enter the LM through `modgrad-mouth`'s cross-attention. The LM reads a *state*, not its wording.
  - This is Tommi's emphasis.
  - It is where the JEPA result applies: an encoder trained with good views (transpositions: one position, different move orders) should hold the position and nothing else.
  - The same channel serves memory. In blindfold chess, the carried state can be a vector the LM reads back, not notes.

Both routes are kept, so their effect on transfer can be compared directly.

## 3. Leela's three roles (all through the one unified loss)

1. **Static data.**
   - Queen's QA curriculum (stages 1–4): which move is best, why, what is threatened.
   - Policy/value targets from lc0 on our positions.
   - Weighted-MLE examples, mixed with general text so the model does not forget.
2. **Verifier for RL (MaxRL).** The model proposes a move or an answer, an engine checks it (**Stockfish 19** on CPU: fast enough for every rollout; BT4 only offline), and the reward is 1 when the move is within Δ = 0.05 win-probability of lc0's best (Queen's `inject_drop`). MaxRL weights 1/p̂ put effort on positions the model gets right only sometimes. This is `rl_weights::maxrl_weights` and `gen_loop`, as built.
3. **Self-distillation (dreams).** Queen's miner: the model's own lines, repaired and accepted by lc0, become new static data. This is the chess form of E20's dream source.

**Blindfold questions** (where is the knight, is this legal, can Black castle) are a fourth, engine-free reward source: exact answers from shakmaty. They train the carried-state skill directly.

## 4. Scale

- **Locally (RX 7600M XT, 8 GB):**
  - SmolLM2-360M, fully trainable;
  - SmolLM3-3B frozen with a trainable mouth bridge (Queen's own setup).
- **A ~4B fully trained model** does not fit for RL here: it needs rented GPUs or LoRA. Only after a local result says it is worth paying for. We use subscription compute only: no paid generation.
- **Nothing runs while the user is using the machine** (the `dota2` guard pattern of `benchmarks/e20_dream/guard.sh`).

## 5. CR-1, the first experiment: does chess state-tracking RL transfer? (design; registered separately before running)

**Model.** SmolLM3-3B, frozen, with the mouth bridge, two routes:
- **TEXT:** board as text, LoRA rank 16;
- **EMBED:** board via encoder and bridge.

**Arms, at equal updates and equal general-text share (5% of tokens, constant):**

| Arm | Chess data |
|---|---|
| **BASE** | none (general text only) |
| **CHESS-SFT** | Queen stages 1–4 static data only |
| **CHESS-UNI** | the same, plus MaxRL lc0-verified moves, plus blindfold-question rewards |

**Evaluation, before and after:**
- **Chess:** Queen's tactical benchmark, and Elo against Maia-1100 (32-game ladder).
- **Blindfold chess:** the registered benchmark, MEMORY condition.
- **Transfer, primary:** **non-chess state tracking across contexts.** It is generated, exactly checkable and new: an inventory that changes over turns, a file system under shell commands, a timeline of who moved where. It takes the blindfold format: chunks read in fresh contexts, questions with nothing visible, and age bins.
- **General ability:** held-out text NLL, plus 4 small benchmarks (ARC-E, HellaSwag, WinoGrande, MMLU subset).
- **Language memory:** E8 Current/Previous.

**Decision rule (to be fixed in the registration):**
- TRANSFERS if CHESS-UNI beats BASE by ≥ 5 points on non-chess state tracking at age ≥ 1 (3 seeds, > 2 × pooled std), with general benchmarks down ≤ 1 point and held-out NLL up ≤ 0.02.
- CHESS-SFT vs CHESS-UNI separates static chess knowledge from RL.
- EMBED vs TEXT asks whether the embedding route transfers more.

**Prediction (now):**
- Chess improves in both chess arms, more with RL.
- Transfer is small: +0–4 points, most likely INCONCLUSIVE at 3B, frozen with a bridge.
- EMBED transfers less than TEXT, because a frozen LM learns little new reasoning through a bridge alone.

If that is the outcome, the next step is a trainable 1–4B model (rented), not more bridge work.

## 6. Order (behind the memory line, beside it)

1. **Build and run the blindfold benchmark.** It is CR-1's chess-side eval and our carried-state yardstick.
2. **Build the non-chess state-tracking generator** (inventory, file system, timeline) in the same format. It also extends our memory benchmarks beyond chess.
3. **Download a strong lc0 network** (needs a go).
4. **Register CR-1 and run it** on the local GPU when the machine is free.
5. **Only on TRANSFERS:** scale to ~4B, trainable, on rented compute.

## R0: the RL reward measured end to end (pre-registered 2026-11-09, before any run)

**Why.** The reward ("a move within Δ = 0.05 win probability of the engine's best") is code (`Judge::audit`), and Stockfish 19 is on disk, but the two have never run together. Before any RL, the reward needs measuring on three things:
- (a) **correctness:** it ranks good moves above bad ones;
- (b) **noise:** how often the fast verifier's label differs from a deep one;
- (c) **cost:** rewards per second on our CPUs.

**Setup.**
- **Positions:** 300 random-playout positions (seeded, plies 8–60, game-over skipped).
- **Policies:** **BEST** (Stockfish's own top move at the same budget), **GREEDY** (2-ply material search, `MaterialSearch`) and **RANDOM** (uniform legal move).
- **Verifier:** Stockfish 19, 1 thread, hash cleared per query.
  - The **fast** verifier uses 20k nodes per search (the RL budget).
  - The **deep** verifier uses 1M nodes (the reference).
- **Reward:** 1 if drop < 0.05.

**Measured:**
- reward rate and mean drop per policy, fast and deep;
- the label-flip rate between fast and deep;
- determinism: the fast audit repeated on 50 positions must be identical;
- audits per second for one engine and for 16 in parallel.

**Pass (the reward is fit for RL):**
- BEST reward ≥ 0.95 under the deep verifier;
- the ordering BEST > GREEDY > RANDOM, by ≥ 0.15 between each pair;
- label flips (fast vs deep) ≤ 15% on GREEDY and RANDOM moves;
- determinism exact.

**Predictions:**
- BEST deep ≈ 0.90–0.97. The fast best move is not always the deep one: that gap is the fast verifier's own noise floor.
- GREEDY ≈ 0.35, RANDOM ≈ 0.15.
- Flips ≈ 10%.
- One engine ≈ 15 audits/s at 20k nodes (an audit is two searches); 16 engines ≈ 200/s.

**R0 RESULT (2026-11-09, bkk07, 32 Stockfish 19 processes; `benchmarks/r0_reward/stdout.txt`): PASS.** The reward works end to end.

| policy | reward fast / deep | mean drop fast / deep | label flips fast vs deep | audits/s (32 engines) fast / deep |
|---|---|---|---|---|
| BEST | 1.000 / **0.977** | 0.000 / 0.003 | 2.3% | 690 / 15.6 |
| GREEDY (2-ply material) | 0.800 / 0.773 | 0.050 / 0.054 | 6.0% | 374 / 10.6 |
| RANDOM | 0.307 / 0.303 | 0.304 / 0.314 | 6.3% | 277 / 2.9 |

**Against the pass criteria:**
- BEST deep 0.977 ≥ 0.95 ✔.
- Ordering: BEST − GREEDY = +0.20 and GREEDY − RANDOM = +0.47, both ≥ 0.15 ✔.
- Flips 6% ≤ 15% ✔.
- 50 repeated fast audits identical ✔.
- One engine: 12.9 fast audits/s.

**Predictions:**
- Ordering and flips (≈10%; 6% measured) right.
- **GREEDY was badly wrong:** 0.35 predicted, 0.77 measured.

**Reading.**
- **Cost:** at the RL budget (20k nodes) the verifier gives about 280–690 rewards/s on 32 cores. Labels agree with a 50× deeper search 94% of the time.
- **The positions are the problem.** Random-playout positions are mostly already decided: win probability is near 0 or 1, so most moves cost little and a material-greedy move "passes" 77% of the time. That makes the reward weak at telling skill apart.
- **For RL, positions must come from real or self-played games with balanced evaluations.** For example, Lichess or Leela games, keeping positions whose win probability is in [0.2, 0.8], which is Queen's curriculum.
- Also consider grading the reward by drop (e.g. 1 − drop / 0.3) instead of a single threshold.
- **Next chess step:** a balanced position source and its R0 rerun. Then the policy: Queen HCE-4 (GPU, step 4), or the 360M/3B reader proposing moves in text, which is the blindfold-chess format.

## R0b: the reward on balanced real positions (pre-registered 2026-11-09, before the run)

- R0 unchanged, except for the positions: FENs from Queen's HCE eval set of real games (`queen-work/data/hce/eval.jsonl`, 1,000 positions), kept if the fast verifier's best-move win probability is in [0.2, 0.8]. Up to 300 are used.
- **Pass:** as R0.
- **Predictions:** GREEDY falls to about 0.40 and RANDOM to about 0.15, so the gap BEST − GREEDY widens to about 0.55. Flips rise to about 10% (balanced positions are where shallow and deep searches disagree). Throughput falls (harder positions).

**R0b RESULT (2026-11-09, `benchmarks/r0_reward/stdout_r0b.txt`): PASS.** 402 of 1,000 real positions were balanced; 300 were used.

| policy | reward fast / deep | mean drop fast / deep | flips | audits/s fast / deep |
|---|---|---|---|---|
| BEST | 1.000 / **0.987** | 0.000 / 0.003 | 1.3% | 788 / 16.4 |
| GREEDY | 0.500 / **0.503** | 0.104 / 0.110 | 7.0% | 362 / 9.7 |
| RANDOM | 0.273 / **0.237** | 0.217 / 0.223 | 7.7% | 310 / 3.1 |

**Against the pass criteria:**
- BEST deep 0.987 ✔.
- BEST − GREEDY = +0.48 and GREEDY − RANDOM = +0.27 ✔.
- Flips ≤ 7.7% ✔.
- Deterministic ✔.
- One engine: 15.7 fast audits/s.

**Predictions:** GREEDY 0.40 (0.50 measured), RANDOM 0.15 (0.24), flips about 10 (7). Right in direction; GREEDY and RANDOM were both a little higher than predicted.

**Reading.**
- On balanced real positions the reward separates skill: a material-greedy player passes half the time, against 77% on random positions.
- The fast verifier agrees with a 50× deeper one on 92–99% of labels.
- About 300–800 rewards/s on 32 cores, so one RL step with 64 rollouts costs well under a second of verification.
- **The reward side of chess RL is ready.** The position source is Queen's HCE games, filtered to balanced evaluations.
- **What is missing is the policy.** That is a model proposing moves in text: SmolLM-family readers, or Queen HCE-4 on the GPU (step 4).

## R1: the language model as a chess policy, before any RL (pre-registered 2026-11-09, before the run)

**Why.** R0b showed the reward is ready. RL needs a policy with a measurable starting reward that is not 0.

**Policy:**
- The frozen model reads "Chess position (FEN): {fen}\n{White|Black} to move. The best move is" and scores every legal move as " {SAN}" (summed log-prob). It plays the argmax.
- **Readers:** SmolLM2-360M (base) and SmolLM3-3B (raw prompt, no chat template: scoring, not generation).
- **Positions:** R0b's selection rule on the same FEN file (real positions, balanced, first 300).
- **Reward:** R0's (fast and deep).

**Reference:** RANDOM 0.237 and GREEDY 0.503 deep (R0b).

**Readout:** reward and mean drop per reader, plus legal-move entropy (how peaked the choice is). Nothing decides. It is a baseline for CR-1 and the RL plan.

**Predictions:** 360M ≈ 0.25 (random level); 3B ≈ 0.30. Text-only small LMs cannot read a FEN well (Queen's "verbalization debt" in reverse). If so, the RL starting point is near random, and Queen's BT5 bridge (step 4) is the stronger policy to start from.

**R1 RESULT (2026-11-09, local CPU; `benchmarks/r1_lm_policy/`):** both frozen LMs play at or near random level.

| policy, 300 balanced real positions | reward fast | reward deep | mean drop deep | choice entropy (1 = uniform) |
|---|---|---|---|---|
| RANDOM (R0b) | | 0.237 | | 1 |
| SmolLM2-360M | 0.247 | **0.213** | 0.202 | 0.756 |
| SmolLM3-3B | 0.317 | **0.283** | 0.180 | 0.597 |
| GREEDY, material depth 2 (R0b) | | 0.503 | | |
| BEST (R0b) | | 0.987 | | |

- **Predictions:** 360M ≈ 0.25 (it is 0.213); 3B ≈ 0.30 (it is 0.283). Both close.
- **The 3B's +0.046 over RANDOM is about 1.5 binomial s.e.** (s.e. ≈ 0.025 at n = 300). It is at most a weak signal.
- **The 3B is more decided** (entropy 0.60 vs 0.76) without being much better. It prefers some moves for reasons unrelated to the position, e.g. common SAN strings.
- **Consequence for the RL plan:**
  - an RL run from a frozen small LM starts at about random. Its early reward would be noise around 0.24, and a policy-gradient signal at that level is mostly from luck;
  - GREEDY's material search (0.503) is a stronger starting policy than either LM;
  - so is Queen's BT5 bridge (step 4), which reads the board through Leela's encoder rather than through FEN text;
  - the next policy test is therefore the BT5 bridge on the same 300 positions, with this table as its baseline, not RL on the LM.



## R1b: the teachers' raw policies (pre-registered 2026-11-09, before the run)

**Why.** R1 put the frozen LMs near random. Before choosing what an RL or distillation run starts from and learns towards, measure the policies that "Leela as training data" means, on the same footing.

**Policies (lc0 built locally, eigen CPU backend, one search node: the network's policy argmax, no search):**
- **LEELA-BT4:** BT4-1740 (`queen-work/engines/dl-2026-11-03/lc0net`).
- **MAIA-1100:** a human-like net trained on 1100-rated games.

**Same 300 balanced positions, same reward (R0's fast and deep), RANDOM / GREEDY / BEST from R0b as reference.** Build: `reward_check --uci-policy NAME=PATH[,opt=val...]` adds UCI engines as policies at `--uci-nodes 1`; R0b's three rows are recomputed in the same run (deterministic; they must match R0b).

**Readout only (nothing decides).** Predictions:
- LEELA-BT4 deep ≈ 0.85: a strong net's raw policy rarely drops 5% of win probability.
- MAIA-1100 deep ≈ 0.55, near GREEDY.

**Use.** LEELA-BT4's policy is the ceiling a distilled student (CTM, or the LM through the BT5 bridge) can reach at one node. The gap from R1's 0.28 to it is the room for training.

**R1b RESULT (2026-11-09, local CPU, pool 8; `benchmarks/r1b_teachers/stdout.txt`):**

| policy, 300 balanced real positions, 1 node | reward fast | reward deep | mean drop deep |
|---|---|---|---|
| RANDOM | 0.273 | 0.240 | 0.222 |
| SmolLM2-360M (R1) | 0.247 | 0.213 | 0.202 |
| SmolLM3-3B (R1) | 0.317 | 0.283 | 0.180 |
| GREEDY | 0.500 | 0.503 | 0.110 |
| **MAIA-1100** | 0.737 | **0.727** | 0.050 |
| **LEELA-BT4** | 0.973 | **0.960** | 0.006 |
| BEST (the verifier's own move) | 1.000 | 0.987 | 0.003 |

- **Predictions:** LEELA-BT4 ≈ 0.85 (it is 0.960: better than predicted); MAIA-1100 ≈ 0.55 (it is 0.727). Both underestimated.
- **Reproduction of R0b:** BEST and GREEDY are identical in every figure. RANDOM deep is 0.240 vs 0.237: one of 300 deep labels differs between this run (local, pool 8) and R0b (bkk07, pool 32). The fast audit's determinism check passes again. The deep (1M node) audit is not bit-identical across hosts. A one-label difference does not change any reading, but deep rewards should be compared within one run.
- **Cost:** BT4's policy on the eigen CPU backend takes 0.38 s per position (4 threads); Maia takes 0.01 s.

**Reading.**
- With no search at all, Leela's network chooses a move that keeps the position 96% of the time, close to Stockfish's own move at 20k nodes (98.7% deep). Even a human-like 1100 net keeps it 73% of the time.
- **The room for a student is 0.28 → 0.96 on this reward.** A frozen 3B reading FEN text sits at 0.28, near random.
- That favours **distillation from Leela's policy** over RL from the LM:
  - the targets are dense: a full move distribution per position, not one bit per move;
  - they are cheap: 0.38 s per position on CPU, or about 10/s with a lighter net;
  - they are nearly as good as the verifier itself.
  - RL with the Stockfish reward is then the second stage, as in Queen's self-distillation, starting from a student that is no longer at random.
- **Next (design, not run):** a distillation test with a held-out reward check. A student (the CTM on the BT5 encoder's states, or the LM through the bridge) is trained on Leela's policy over N positions and scored on these 300 positions with this reward. The registered question: how much of the 0.28 → 0.96 gap does K-tick thinking recover against 1 tick, at a fixed number of training positions? That is the K-tick vs 1-tick test from the Queen memory, with this reward as its yardstick.
