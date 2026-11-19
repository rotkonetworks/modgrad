# Blindfold chess across contexts: a benchmark for carried state (pre-registration)

Written 2026-11-03, **before any code or run**. Design only: it stops for review.

## 0. What it measures, and what it does not

The question: **can a system keep a constantly changing state across separate contexts, and always hold its latest value?**

- A game arrives in chunks. Each chunk is read in a fresh context. The question comes in a context with no moves at all.
- The only path from the moves to the answer is what the system carried between contexts.

**Why chess:**
- Every answer is checked exactly (shakmaty).
- Items are unlimited.
- No paraphraser or judge is needed.
- The state keeps changing, so a square's value is superseded many times per game.

That supersession is the failure E8 found in language memory: given an old and a new value, the 360M reader picks the current one only 40–48% of the time (ctm-lm.md §12). Here it is tested at scale, with exact answers.

**Not measured:** memory for people, times and places in text. This benchmark sits beside the language-memory tests (E8, E19, CTM-LM-0), not in place of them.

## 1. Items

**Games (two kinds, 200 each, fixed by seed):**
- **Real games:** held-out Lichess games from `data/lichess/` (the Carlsen/Magnus store, `chess_recall`; games never used to train any of our chess encoders). Familiar openings let a model answer from habit.
- **Random legal games:** uniformly random legal moves from the start position, with no engine, rejecting games that end before the cut. No habit helps, so the gap between the two kinds measures habit against tracking.

**Chunks and cuts:**
- Moves in standard algebraic notation (SAN) with move numbers, as a human writes them: "21. Nf3 Nc6 22. …".
- A chunk is **10 plies**.
- Each game is cut at ply 40, 60 or 80 (one cut per game, balanced), giving 4, 6 or 8 chunks.

**Questions at the cut:** 20 per game, all checked by shakmaty against the true position.

| Kind | Example | Answer space |
|---|---|---|
| `on` | What is on e4? | 13-way: empty, or one of 12 coloured pieces. Asked squares are sampled 25% empty, 75% occupied, so always answering "empty" scores 25%, not the ≈ 60% of empty squares on a midgame board |
| `where` | Where is the white queen? | the true square plus 3 squares holding nothing of that kind (4-way); only asked of pieces present exactly once |
| `legal` | Is Nf3 legal now? | yes/no, balanced 50/50 between legal and pseudo-legal-looking illegal moves |
| `castle` | Can Black still castle kingside? | yes/no |
| `move` | Whose move is it? | white/black (a control: answerable from the ply count alone) |

**Age of a question:** how many chunks ago the asked-about squares last changed.
- The bins are 0 (changed in the last chunk read), 1, 2, and 3+.
- A separate bin, **untouched**, holds squares never changed since the start. They are answerable from the start position, so they test the prior, not memory.

Questions are stratified so every bin holds at least 400 items per game kind.

## 2. Conditions (the same items in every condition)

| Condition | What the reader has at question time | Role |
|---|---|---|
| **MEMORY** | Only what the system carried across the chunk contexts (system-specific, §3) | The measurement |
| **LAST-CHUNK** | The last chunk's moves in context, nothing carried | Recency floor: what the latest moves alone explain |
| **NONE** | No moves, nothing carried | Prior floor |
| **FULL** | Every move of the game in one context | In-context ceiling: tracking when it can look back |
| **FEN** | The true position as a FEN string | Oracle state: whether the reader can read a board at all |
| **WRONG-GAME** | The memory carried from a different game (same kind, same cut ply; 3 fixed derangements) | Specificity: a general chess prior scores 0 against MEMORY |

## 3. Systems in this first registration (baselines that establish the benchmark)

Readers: **SmolLM2-360M** and **SmolLM3-3B**, frozen. Answers are scored by log-probability over the answer space (E8's method). Raw and no-moves-calibrated scores are both reported; raw scores decide.

| System | What is carried between contexts | Budget |
|---|---|---|
| **NOTES** | After each chunk, the model writes notes for its next self: its previous notes plus the new chunk in context, with the prompt "Write the current position compactly." Greedy decoding, truncated to the budget. | 96 tokens. A FEN is ≈ 40 tokens, so a perfect note fits. |
| **NOTES-ORACLE** | The true FEN after each chunk, as the note | The same channel with perfect content: separates writing notes from reading them |

**Excluded on purpose: a raw move store** (keeping all chunks and re-inserting them). It rebuilds the FULL context and would test retrieval budget, not carried state. Any system scored on this benchmark later must carry **a fixed budget smaller than the game**: here 96 tokens; for row memories, 16 rows as in CTM-LM-0.

**Later registrations (not this one)** score trained carriers on the same items:
- CTM/CMM writers reading the move stream;
- the CTM-LM-0 head;
- memory-augmented LMs.

The cross-architecture readout is a **linear probe of the carried state** onto the 64 × 13 board, fit on separate training games and scored on these items by the same bins.

## 4. Metrics

- **Primary per system: Δ_mem = MEMORY − LAST-CHUNK** accuracy on `on` questions at age ≥ 1, real and random games reported separately. This is what carrying added beyond the moves still visible to recency.
- **Specificity: MEMORY − WRONG-GAME** on the same items.
- **The memory curve:** accuracy by age bin, for every condition.
- **Habit gap:** real minus random, per condition.
- **Transposition consistency** (secondary):
  - 100 pairs of real-game cuts that reach the identical position by different move orders (found by position hash across the store);
  - the share of questions answered identically for both members of a pair, under MEMORY and under FULL;
  - a system that stores the position, not the moves, scores 1.

## 5. Validity rule (the benchmark, not a model claim)

**For a reader, the benchmark is VALID if:**
- FEN − NONE ≥ 20 points on `on` questions at age ≥ 1 on random games (the reader can read a board);
- NOTES-ORACLE − NONE ≥ 15 points (it can read a board from its notes channel);
- the `move` control is ≥ 90% under FULL (it reads the move list at all).

**A reader that fails is reported as unable to serve as a reader at this size.** No memory claim is then made with it. I expect the 360M to fail the FEN rule: small models parse FEN poorly. That is why the probe readout of §3 exists for trained carriers.

**For NOTES (frozen LMs writing their own memory):**
- YES, carries state: Δ_mem ≥ 10 points with Δ_mem > 2 × the bootstrap std (games as units), and MEMORY − WRONG-GAME ≥ 10.
- NO: Δ_mem ≤ 2.
- INCONCLUSIVE: otherwise.

## 6. Predictions (written now)

| `on`, age ≥ 1, random games | NONE | LAST-CHUNK | NOTES | NOTES-ORACLE | FULL | FEN |
|---|---|---|---|---|---|---|
| SmolLM2-360M | ≈ 28 | ≈ 28 | ≈ 28 | ≈ 32 | ≈ 32 | ≈ 32 |
| SmolLM3-3B | ≈ 28 | ≈ 32 | ≈ 33 | ≈ 50 | ≈ 45 | ≈ 55 |

(Always-"empty" baseline: 25.)

- **360M is INVALID as a reader** (FEN rule).
- **3B:** valid, with NOTES at NO or INCONCLUSIVE. Frozen models do not write usable positions for themselves. The gap between NOTES and NOTES-ORACLE, about 17 points, is the "writing debt".
- **Real games:** about 5–10 points above random in every condition (habit).
- **Untouched squares:** high everywhere (the prior).

If these hold, the benchmark's first finding is that frozen LMs cannot carry a changing state across contexts even through their own notes. That is the gap a trained carrier (CTM/CMM) must close, scored on the same items.

## 7. What must be built

- **Bench crate (`modgrad-lm-memory-bench`, `bin/bf_chess`):**
  - game sampling (real from the store, random legal);
  - chunking;
  - question generation with age bins and shakmaty truth;
  - the six conditions;
  - the NOTES loop;
  - log-prob scoring;
  - transposition-pair search;
  - JSONL per item.
- **Unit tests:**
  - every answer re-derived by replaying the moves;
  - age bins computed from the move history;
  - no question's answer appears in its own context under NONE or MEMORY;
  - the WRONG-GAME derangement never pairs a game with itself.
- **Compute:**
  - 360M on CPU (pct 977, after the CMM gate) or on the local GPU when free;
  - 3B on the local GPU only, synced per batch (the HIP rule);
  - nothing runs on the local machine while it is in use.

## Amendments after the build (2026-11-03, before any registered run; only a 3-game smoke run has executed)

1. **Scoring: calibrated summed log-probability is primary.** E8's mean per-token log-prob is degenerate here. "empty" is one token, piece names are two, and a near-certain second token halves a name's cost: the smoke run answered "black rook" almost everywhere. A raw sum would bias toward one-token "empty" instead. Primary: Σ log p(answer | context) − Σ log p(answer | the same context with no moves). That is the answer's pointwise mutual information with the moves, which cancels both length and prior. Raw-sum and mean-per-token are reported. This replaces "raw scores decide" in §3.
2. **Transposition pairs** are taken at plies 20/30/40. At 40/60/80 the 104k-game store holds 1/0/0 such positions; at ply 20 it holds 540.
3. **The `move` control:** each cut gets a random 0/1 ply offset, so the side to move varies. It was constant "white".
4. **`castle` is sampled 50/50 yes/no** where yes-items exist. If a game has none, its castle quota moves to `on`. It was ≈ 97% "no".
5. **Question mix per game:** `on` 8 (2 empty + 6 occupied), `where` 4, `legal` 4 (2 + 2), `castle` 3, `move` 1.
   - Ages of multi-square questions: `legal` takes the most recent change of its from/to squares; `castle` the king and rook home squares; `where` the true square.
   - The validity rule's items: `on` at age ≥ 1 on random games.
6. **Compute:** measured on the 360M on CPU, the full config is several days (≈ 21 h of NOTES writing plus ≈ 32 h of reading, a lower bound). The registered runs use the local GPU for the 3B and for the 360M, when the GPU is free.

**In code (2026-11-03):** amendment 1 is done: `bin/bf_chess` decides on the calibrated summed log-prob (and on it for the §4 primary metric and transposition consistency), reports the raw sum and per-token mean beside it, and applies the reader-validity rules against NONE on the raw sum, as `bin/state_track` does.

## Amendment 7 (2026-11-09, before any registered run)

- A chat reader (SmolLM3-3B) writes NOTES through its own chat template, as state-tracking.md item 5: one user turn, thinking off, no trailing "Notes:", ending at `<|im_end|>`.
- Base readers are unchanged. Move scoring stays raw.

## RESULT

(empty: not run)

## BT-1: trained carriers on the move stream (pre-registered 2026-11-12, before any training run beyond 20-step timing smokes)

This is the "later registration" of §3: trained carriers, read by a probe onto the 64 × 13 board. The frozen-LM runs above (NOTES, the six conditions) are still not run; they need the GPU. BT-1 is CPU-only and does not depend on them.

**Why now.** Two results point at the same design:
- E27/E28 (language memory): no read-time rule finds the latest change (best 42%); the E29 draft moves the choice to write time, one slot per entity.
- D9 (chess distillation): a pooled reader loses what is linearly readable per square; a per-square read wins with 2,053 parameters.

Chess gives the exact version of the E29 question: squares are the entities, a move names the entities it changes, and the truth is known for every square at every ply.

**Task** (`crates/modgrad-tasks/src/bin/bf_track.rs`).
- Games are uniformly random legal games from the start position (no habit to lean on), rejected if they end early.
- Each ply the carrier receives one move as (from-square, to-square, promotion), absolute squares. It never sees a board.
- After every ply, a 13-way readout per square is trained against the true board (cross-entropy over all 64 squares, mean over plies).
- **Training:** 40 plies per game, fresh random games every step, batch 16, 6,000 steps, AdamW lr 1e-3, gradient clip 1, full backpropagation through the 40 plies (`modgrad-autograd` tape).
- **Test:** 200 fixed games of 80 plies from a seed disjoint from every training seed, scored at plies 10, 20, …, 80.

**Carriers.**

| arm | carried state | update |
|---|---|---|
| **SLOT** | 64 slots × 32 = 2,048 floats | one cell shared by all squares; each slot sees its own state, its square embedding, two flags (it is the move's from-square / to-square), the states of the move's from- and to-slots, and the move's embeddings; gated update; 33,685 parameters |
| **SLOT-NOROUTE** (`slot-noaddr`) | the same | the same cell without the flags and without the from-/to-slot states: a slot sees only itself and the move's embeddings |
| **GRU-1024** | one vector, 1,024 floats | a GRU over move embeddings; board read by one linear map to 64 × 13 |
| GRU-2048 (seed 0 only) | 2,048 floats | state-size parity check |
| RULE (no learning) | the board | copy from → to, clear from, set the promotion piece; ignores the castling rook and en passant |

Seeds 0/1/2 for SLOT, SLOT-NOROUTE and GRU-1024.

**Measures** (per test game, then mean and s.e. over games):
- **Changed-square accuracy:** squares that have changed at least once since the start. Untouched squares are answerable from the start position and are reported separately.
- **In length:** plies 10–40. **Beyond:** plies 50–80, twice the trained length.
- By age (plies since the square last changed): 0–9, 10–19, 20–29, 30+.
- Exact-board rate (all 64 squares right).

**Floors and reference, measured before any training:**
- An untrained readout that answers "empty" everywhere scores **0.546** in length and 0.637 beyond on changed squares, because most changed squares are vacated squares.
- RULE: changed-square accuracy **0.998** in length and beyond; exact board 0.959 in length, 0.919 beyond. Castling and en passant are rare in random games, so the simple rule is nearly a ceiling.

**Primary:** in-length changed-square accuracy, **SLOT − GRU-1024**, mean over 3 seeds, paired by test game (`benchmarks/bf_track/primary_bt1.py`).
- **SLOTS CARRY:** ≥ +10 points and > 2 × s.e.
- **NO:** < +5 points.
- **INCONCLUSIVE:** otherwise.

**Secondary (descriptive):** SLOT − SLOT-NOROUTE (is it the routing or the slots?), every arm beyond length, by age, exact-board rate, and GRU-2048.

**Predictions:**

| | in length | beyond | exact board, in length |
|---|---|---|---|
| SLOT | 0.99 | 0.97 | 0.70 |
| SLOT-NOROUTE | 0.70 | 0.70 | 0.00 |
| GRU-1024 | 0.75 | 0.62 | 0.00 |
| GRU-2048 | 0.78 | 0.63 | 0.00 |

- Primary about +24 points → **SLOTS CARRY**.
- SLOT-NOROUTE can learn which squares a move vacates but not which piece arrives, since it never sees the from-slot's content.
- The GRU's accuracy falls with age and collapses toward the floor beyond the trained length.

**What it would mean.**
- If SLOTS CARRY with routing and not without, the write-time, per-entity state of E29 is confirmed in an exact domain, and the next step is the CTM as the cell (deciding what to write), then the same carrier scored on the §1 items.
- If the GRU matches SLOT, pooled recurrent state is enough at this scale and E29's premise needs another look.

## BT-1 RESULT (2026-11-12, 200 test games, `benchmarks/bf_track/`; `primary_bt1.py`): **INCONCLUSIVE** on the registered measure; the difference is in whole-board accuracy and beyond the trained length

**Primary:** SLOT − GRU-1024, changed-square accuracy in length = **+5.2 points** (s.e. 0.2). Above the NO line (+5) and below the bar (+10): **INCONCLUSIVE**.

| carrier | seeds | changed squares, in length | changed, beyond | whole board, in length | whole board, beyond |
|---|---|---|---|---|---|
| **SLOT** (routing) | 3 | **0.999** | **0.993** | **0.965** | **0.722** |
| SLOT-NOROUTE | 3 | 0.956 | 0.901 | 0.344 | 0.001 |
| GRU-1024 | 3 | 0.946 | 0.852 | 0.387 | 0.000 |
| GRU-2048 | 1 | 0.969 | 0.902 | 0.499 | 0.010 |
| RULE (no learning) | — | 0.998 | 0.998 | 0.959 | 0.919 |

- **Secondary:** SLOT − SLOT-NOROUTE in length +4.3 (s.e. 0.1); SLOT − GRU-1024 beyond length +14.1 (s.e. 0.2).
- **By age, in length** (changed-square accuracy): SLOT 0.998 / 0.999 / 1.000 / 1.000 for ages 0–9 / 10–19 / 20–29 / 30+; GRU-1024 0.935 / 0.950 / 0.968 / 0.983; SLOT-NOROUTE 0.934 / 0.973 / 0.990 / 0.997.
- **Predictions:**

  | | predicted | measured | |
  |---|---|---|---|
  | SLOT in length / beyond | 0.99 / 0.97 | 0.999 / 0.993 | right |
  | SLOT whole board in length | 0.70 | 0.965 | better |
  | SLOT-NOROUTE in length | 0.70 | 0.956 | wrong by 26 points |
  | GRU-1024 in length / beyond | 0.75 / 0.62 | 0.946 / 0.852 | wrong by 20 points |
  | GRU-2048 in length | 0.78 | 0.969 | wrong |
  | primary | +24, SLOTS CARRY | +5.2, INCONCLUSIVE | wrong |
  | pooled accuracy falls with age | yes | no: it is lowest on the *newest* changes | wrong direction |

**Reading.**
1. **A pooled recurrent state carries a chess position far better than I assumed:** 95–97% of changed squares in length. "Pooled state cannot carry" is false. The bar was set against a baseline I had mis-predicted by 20 points.
2. **What routing buys is exactness and extrapolation.** The whole board is right 97% of the time with routing and 34–50% without, and at twice the trained length 72% against 0–1%. Per-square accuracy hides this, because most squares are easy.
3. **It is the routing, not the slots.** Slots without routing behave like the pooled GRU.
4. **Pooled carriers miss the newest changes, not the oldest.** Their accuracy rises with age. The hard step is applying a move (which piece arrives), not holding it.
5. Learned slots match the hand-written rule in length and fall behind it beyond (0.72 against 0.92 whole-board): the learned cell has not fully generalised the copy.

**For the memory design** ([memory-review.md](memory-review.md)): this agrees with RW-3 on the language side. With routing by what an event names, per-entity state is exact and extrapolates; without it, a small model does not find the routing (RW-1) and a pooled state is approximately right but not exactly.

## BP-1: blindfold play (pre-registered 2026-11-12, before any code, data or run)

BT-1 showed routed per-square slots can carry the board from the move stream. The D-series showed a move can be read from its own two squares when the per-square states are good (0.853–0.877), and that an RL term on audited moves adds a little. BP-1 joins them: **the model never sees a board. It reads the moves of a real game, carries a per-square state, and chooses a move.** Trained by distillation from the Leela teacher, with and without the D11 reward term.

### Data (step 0, produced before any training; a new teacher dump is needed, nothing per-ply on full games exists)

- **Games:** the M3 store `data/lichess/recall_store_100000_0.jsonl` (real Lichess games from the start position, UCI). Train: the first 2,000 `game` lines with at least 40 plies. Test: the first 200 `heldout` lines with at least 40 plies. Any game sharing a position (first four FEN fields, start position aside) with `benchmarks/d1_distill/fresh_positions.jsonl` is dropped.
- **Positions:** after each of plies 8 … 39 (the model moves at plies 9 … 40; the first 8 plies are warm-up and carry no loss). About 64,000 train positions before deduplication.
- **Teacher:** lc0 BT4-1740, 1 node, policy temperature 1, with the true game history (as `teacher_dump`), for every train position and every test position.
- **Reward labels:** `reward_label` (Stockfish 20,000 nodes, drop < 0.05) on teacher moves with p ≥ 0.02, train positions only.
- Estimated cost on CPU: teacher about 7.5 h, labels about 1 h. Both stop if `dota2` starts and resume.

### Arms (same reader and head in all; d = 64)

The **reader**: two self-attention layers over the 64 square states (4 heads, pre-norm, with a learned square embedding added), then the D9 head: logit(m) = wf · x_from + wt · x_to + c[promo], softmax over the legal moves. Legal moves are given to every arm (as in the D-series).

| arm | where the 64 square states come from |
|---|---|
| **BLIND-SLOT** | BT-1's routed slot cell run over the move stream from the start position |
| BLIND-GRU | a pooled GRU (1024) over the move stream; its state is mapped to 64 × d by one linear layer |
| SEEN | an embedding of the true piece on each square, plus side to move (no carrying: the ceiling for this reader) |
| BLIND-SLOT-RL | BLIND-SLOT with the D11 term: loss = 0.5 · CE(teacher) − 0.5 · log Σ π(m) r(m) |
| SEEN-RL | SEEN with the same term |

- Loss, non-RL arms: CE to the teacher policy at plies 9 … 40. The blind arms also get BT-1's per-square board readout as an auxiliary loss (weight 0.5) from ply 1; an ablation without it is secondary.
- Same optimiser and budget for every arm: 30,000 steps, batch 16 games, three seeds.
- Squares are absolute in every arm; the side to move is an input to the reader.

### Measure

- **Reward rate:** on 300 test positions (drawn uniformly over the test games and plies 9 … 40, fixed seed), the share where the arm's top move loses less than 0.05 win probability by Stockfish at 20,000 nodes (`reward_check --policy-file`), as in the D-series. Also reported: teacher's own reward rate on these positions, top-1 agreement with the teacher, KL, the blind arms' whole-board accuracy at the asked ply, and the reward rate by ply (9–20, 21–30, 31–40).

### Rules

- **Validity:** the teacher's reward rate on the 300 positions ≥ 0.90; SEEN ≥ a uniformly random legal move + 0.15.
- **Primary (does carried state suffice to act?):** BLIND-SLOT − SEEN, paired per position, mean of three seeds. **CARRIED STATE PLAYS** if ≥ −0.03 (within three points of the seen board); **NO** if ≤ −0.08; else INCONCLUSIVE.
- **Second (routing):** BLIND-SLOT − BLIND-GRU ≥ +0.05 and > 2 s.e. → ROUTING MATTERS FOR PLAY.
- **Third (RL):** BLIND-SLOT-RL − BLIND-SLOT and SEEN-RL − SEEN, each ≥ +0.05 and > 2 s.e. → RL HELPS (D11's bar; D11 measured +0.023).

### Predictions

| | reward rate |
|---|---|
| random legal move | 0.20 |
| teacher | 0.94 |
| SEEN | 0.50 |
| BLIND-SLOT | 0.46 |
| BLIND-GRU | 0.33 |
| BLIND-SLOT-RL | 0.49 |

- The reader is small and trained on 64,000 positions from raw pieces; D2's pooled student reached 0.63 with 46,000 positions and a far larger model, so SEEN near 0.50 is a guess with wide error.
- Primary −0.04 → **INCONCLUSIVE**, leaning to plays: the slot board is near exact inside 40 plies (BT-1: 0.965 whole-board on random games; real games have castling and en passant, which BT-1's rule baseline does not handle and the learned cell must).
- GRU well behind: by ply 30 its whole-board accuracy was 0.39 in BT-1.
- RL about +0.03, short of the bar again, since the labels cover only teacher-plausible moves.

### What follows

- **Plays →** the carried state is good enough to act from; the next lever is the reader's quality (BT5-state distillation into the slots as an auxiliary target, about 2.3 h of encoder time), and RL by self-play outcome rather than audited teacher moves.
- **NO →** look at where: if whole-board accuracy is high and play is not, the slot state holds the pieces in a form the reader cannot use, and the readout loss is the wrong auxiliary.

### BP-1 amendments after the build (2026-11-12, before any training on real teacher data; smokes used a synthetic teacher, and no test-side number has been read)

1. **Reader details taken by the build, accepted:** a final LayerNorm before the move head; the head zero-initialised as in D9; side to move as a learned two-row embedding added to every square; the slot cell at BT-1's hidden width (128).
2. **BLIND-GRU's board readout** (the auxiliary loss) is applied to its 64 × d mapped square states, the same readout as the slot arm, not to the pooled state as in BT-1.
3. **Loss weighting:** mean over a game's positions with a teacher row, then over games. Labelled positions where no audited move earns the reward are treated as unlabelled (CE only).
4. **Evaluation set:** 300 positions sampled without replacement from the test index, seed 0xB91; 2 of them also occur in train games and results are reported with and without them.
5. **Compute:** measured 1.1–2.0 s/step, single core per run, so 30,000 steps is 11–16 hours per run; the 15 runs go in parallel as separate processes. The budget is unchanged.
6. **Gradient check:** full loss of each arm at registered width, worst relative error 0.9–1.9% on entries with |grad| ≥ 2e-3 (f32 finite differences); a new autograd op `log_softmax_rows` is unit-tested against finite differences.
7. Reward is scored at 20,000 nodes as registered (`drop_fast`); the 1M-node figure is reported beside it.

**BP-1 amendment (2026-11-13, during the run):** the registered training was started on the workstation at 08:04 and paused (SIGSTOP) at 20:27 after 12 h, at steps 6,000 to 18,000 of 30,000, because it made the user's machine unusable. The same 15 runs were restarted from step 0 on bkk07 (container 977) with the same arguments, seeds and data, from commit 43e026b built with rustc 1.97 stable (the workstation used a nightly). `eval_positions.jsonl` and the teacher's moves are byte-identical on both machines. The result will be the bkk07 runs; the paused workstation runs are discarded once the bkk07 runs are confirmed healthy. Nothing from the workstation runs' logs was used to change the protocol. The Stockfish audit runs on the workstation on the moves files copied back.

## BP-1 RESULT (2026-11-19, bkk07 runs, 300 test positions, Stockfish audit on the workstation; `benchmarks/bp1/summary_fast.txt`, `summary_deep.txt`, `runs/per_position.jsonl`): **NO** — carried state does not yet suffice to act

**Validity:** teacher 0.970 ≥ 0.90; SEEN 0.651 ≥ uniform 0.300 + 0.15. VALID. Only 2 of the 300 positions occur in train games; every number below moves by at most 0.005 without them.

Reward rate (Stockfish 20,000 nodes, the registered measure; deep 1,000,000 nodes in brackets), mean of three seeds:

| arm | reward | top-1 with teacher (9–20 / 21–30 / 31–40) | whole board exact (9–20 / 21–30 / 31–40) |
|---|---|---|---|
| TEACHER | 0.970 (0.963) | | |
| SEEN | 0.651 (0.627) | 0.33 / 0.29 / 0.24 | (sees it) |
| SEEN-RL | 0.661 | 0.33 / 0.36 / 0.23 | |
| BLIND-GRU | 0.616 (0.588) | 0.30 / 0.23 / 0.21 | 0.33 / 0.02 / 0.00 |
| BLIND-SLOT-RL | 0.617 | 0.27 / 0.29 / 0.22 | 0.95 / 0.83 / 0.66 |
| BLIND-SLOT | 0.563 (0.533) | 0.25 / 0.25 / 0.22 | 0.96 / 0.80 / 0.69 |
| uniform legal move | 0.300 | | |
| one-ply material search (R0's GREEDY) | 0.620 | | |

- **Primary:** BLIND-SLOT − SEEN = **−0.088** (s.e. 0.019) → **NO** (deep audit −0.093, also NO).
- **Second (routing):** BLIND-SLOT − BLIND-GRU = −0.052 (s.e. 0.018): the bar is not met; the GRU plays *better*.
- **Third (RL):** BLIND-SLOT-RL − BLIND-SLOT = +0.053 (s.e. 0.018) meets the bar; SEEN-RL − SEEN = +0.010 does not → RL does not help by the registered rule (both pairs must meet it). On the blind slots it does help, by the bar.

**What it shows**
- **The gap is not board error.** BLIND-SLOT − SEEN is −0.085, −0.094 and −0.084 in the three ply bins, while the slot board is 0.96 exact at plies 9–20 and 0.69 at 31–40. If the missing piece were wrong squares, the gap would grow with ply. It does not: the slot state holds the pieces in a form the shared reader uses worse than the raw board. This is the registered "NO →" branch: the readout loss is the wrong auxiliary.
- **The GRU plays without knowing the board.** 0.616 with a whole board exact at 0.00 past ply 30; its lead over the slots is all early (+0.088 at plies 9–20, −0.008 at 31–40). It plays move-pattern heuristics from the stream, which is what a 2,000-game training set rewards.
- **Every arm is weak, the seen one too.** SEEN 0.651 is barely above a one-ply material search (0.620) and its top-1 agreement with the teacher is 0.24–0.33. The reader and the data (64,000 positions from 2,000 games), not memory, limit play here. Train loss falls far below what test agreement supports (BP-1's overfitting, observed in the run).
- RL on the audited teacher moves helps the weakest arm (+0.053) and not the seen one (+0.010): it fixes blunders the state causes, not what the reader lacks.

**Predictions, recorded honestly:** SEEN 0.50 predicted, 0.651; BLIND-SLOT 0.46, 0.563; BLIND-GRU 0.33, 0.616 (very wrong: I expected its missing board to cost it, and it plays without one); BLIND-SLOT-RL 0.49, 0.617; teacher 0.94, 0.970; random 0.20, 0.300. Primary predicted −0.04 (INCONCLUSIVE leaning plays), got −0.088 (NO). RL predicted +0.03, got +0.053 on the slots and +0.010 seen.

**What follows (BP-2, to be pre-registered)**
- **Data first:** 2,000 games is the limit for every arm. Leela's published training data (positions with the search's policy target) gives millions of positions for distillation; this is the step D2 showed pays (0.53 → 0.63 with more data).
- **A state the reader can use:** train the slots against the seen arm's reader input (match SEEN's per-square embedding at each ply, frozen SEEN reader) rather than the piece readout, so the blind state is the seen state by construction.
- **Eval-matched training and cheap calibrations** (from Delta League): train under the decoding the audit scores (argmax); fit one temperature on validation; average seeds only for fine-tunes that share a parent checkpoint (needs checkpointing, SDK slice 3).

## BP-2: more data from Leela self-play (pre-registered 2026-11-20, before any code, data conversion or run)

BP-1 trained every arm on 64,000 positions from 2,000 games (30,000 steps × 16 = 480,000 samples, about 7.5 passes) and every arm, including the one that sees the board, ended near a one-ply material search. BP-2 asks one question: **at the same compute, does more distinct data help?** It changes only the training data: Leela's published training games (storage.lczero.org, `test80`, ODbL), whose every position carries the search's policy after hundreds of visits.

### Data

- Source: the hourly tars `training-run1-test80-20240401-0017.tar` and `-0117.tar` (SHA-256 recorded on download), lc0 V6 training records, one game per chunk file. A converter (our code; the data is only parsed) rebuilds each game's moves from `played_idx` and checks every ply against the record's own board planes; any game that fails a check is dropped and counted.
- Games with at least 40 plies; the first 40 plies are kept (as BP-1). Positions at plies 9 … 40 (32 per game, as BP-1). **15,000 games → 480,000 positions**: each training sample is seen about once.
- Teacher row per position: Leela's stored search policy over the legal moves, renormalised (BP-1 used BT4's raw net policy). The converter asserts every move with probability > 0 is legal.
- Written in BP-1's own file formats (`games_train`, `idx_train`, `pos_train`, `teacher_train` in `benchmarks/bp2/leela/`), so `bp1_play` trains unchanged with `--data`. **The test files are BP-1's** (`games_test`, `idx_test`, `pos_test`, `teacher_test`, and its 300 eval positions); no test game comes from Leela.
- Distribution note: Leela self-play games are not human games; the test games are. A gain has to survive that shift.

### Arms (BP-1's code and arguments: 30,000 steps, batch 16, lr 1e-3, aux 0.5 on blind arms, seeds 0/1/2; run on bkk07)

| arm | data |
|---|---|
| SEEN-L, BLIND-SLOT-L, BLIND-GRU-L | Leela, 480,000 positions |
| SEEN, BLIND-SLOT, BLIND-GRU | BP-1's runs, reused as they are (same binary, same seeds) |

No RL arms: the RL term needs Stockfish labels on the train positions, and engines stay on the workstation.

### Measure and rules

The BP-1 measure: reward rate on BP-1's 300 test positions by Stockfish at 20,000 nodes (deep audit reported too), paired per position, mean of seeds.

- **Validity:** the converter's checks pass on ≥ 95% of games; SEEN-L ≥ uniform + 0.15.
- **Primary (data):** SEEN-L − SEEN. **DATA HELPS** if ≥ +0.05 and > 2 s.e.; **NO** if ≤ 0.
- **Second (does the blind gap close with data?):** BLIND-SLOT-L − SEEN-L. ≥ −0.03 CARRIED STATE PLAYS; ≤ −0.08 NO; else INCONCLUSIVE. Reported beside BP-1's −0.088.
- **Third (routing once patterns cannot be memorised):** BLIND-SLOT-L − BLIND-GRU-L ≥ +0.05 and > 2 s.e. → ROUTING MATTERS FOR PLAY.
- Reported: by ply bin, top-1 and KL against BP-1's test teacher, whole-board accuracy, train loss against test agreement (overfitting).

### Predictions

| arm | reward |
|---|---|
| SEEN-L | 0.71 |
| BLIND-SLOT-L | 0.63 |
| BLIND-GRU-L | 0.56 |

- Primary +0.06 → DATA HELPS (D2: 0.53 → 0.63 with more data).
- Second −0.08 → NO, the blind gap stays: BP-1 showed the gap is the state's form, not missing data.
- Third +0.07 → ROUTING MATTERS: with each position seen once, the GRU cannot learn opening patterns by heart and needs the board.

### Not in BP-2 (and why)

- **Temperature:** the audit scores the argmax move, which a temperature does not change. Not applicable.
- **Seed soups:** BP-1/BP-2 seeds start from different random weights, so averaging them is meaningless. Needs fine-tunes from one parent checkpoint (SDK slice 3).
- **Matching the blind state to the seen arm's input:** the fix BP-1 points to; it needs SEEN-L trained first, so it is BP-2b.
