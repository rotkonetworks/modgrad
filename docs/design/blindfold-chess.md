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
