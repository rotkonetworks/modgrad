# M3, the "Carlsen test": recalling games from positions

Status: design, 2026-10-31. Branch `tasks-episode`. Builds on `episodes.md`.

## 1. Question

Strong players recall games from a position: who played it, when, where, what
came next, how it ended. Expert memory works through chunks and retrieval
structures (Chase & Simon; Gobet & Simon's templates; Ericsson & Kintsch's
long-term working memory), not raw capacity: recall of real positions is far
better than recall of shuffled ones.

M3 asks the same of our memory stores and, later, of the brain. It is the
identity / time / place target (`project_identity_time_place`) on data where
every answer is exact metadata, so no judge model is involved (the failure
that voided E1).

## 2. Data

* Lichess standard rated games, monthly files (CC0), from
  `database.lichess.org`. v1: `2013-01` (≈120k games) in
  `data/lichess/` (git-ignored).
* Kept: games of at least 20 plies with a result.
* **Players are pseudonymous**: usernames are mapped to `p<16 hex>` with a
  keyed hash (key in the store file, never printed). The test needs identity
  that is *consistent*, not names, and nothing personal is kept.
* Per game: `{id, white, black, white_elo, black_elo, utc_date, utc_time,
  event (Rated Bullet/Blitz/Classical/Correspondence game), time_control,
  result, moves (UCI)}`.
* Store sizes: N ∈ {1k, 10k, 100k} games; held-out games (never stored)
  give the "not seen" cues.

## 3. Cues

A cue is one position. Four kinds, in equal shares unless stated:

| cue | what it is | tests |
|---|---|---|
| `exact` | the position after ply p of a stored game, p uniform in [10, len-2] | lookup |
| `near` | the same game at ply p ± 1..4 (a position the store may not hold verbatim) | retrieval by structure, not key |
| `novel` | a position from a held-out game | knowing what you don't know |
| `shuffled` | an `exact` cue with its pieces placed on random squares (same material, legal kings) | the chunking signature: structured memory helps only on real positions |

## 4. Questions (one step, typed, in `chess_recall`)

| id | type | over | answer |
|---|---|---|---|
| `seen` | Bool | | is this position from a stored game |
| `white`, `black` | Choice | 8 candidates: the true player + 7 distractors from the store | identity |
| `day` | Choice | 31 | time: day of the month |
| `hour` | Choice | 6 four-hour bins (UTC) | time |
| `event` | Choice | the event kinds present | place |
| `next` | Choice | legal moves | content: the move played next |
| `result` | Choice | 1-0, 0-1, ½-½ | outcome |

For `novel` and `shuffled` cues only `seen` is graded (the true answer to the
rest does not exist or is not recoverable); a decider still answers them,
and confident answers there count against calibration.

Grading: exact match per question; `seen` also scored by AUROC and by Brier
(calibration, as E3 plans).

## 5. Deciders

Baselines (no learning), to calibrate the test itself:

* `chance`: uniform.
* `oracle`: knows the game id (the ceiling; 100% on `exact` and `near`).
* `exact`: a map from the position key (piece placement, side, castling, en
  passant) to games: perfect on `exact`, blind on `near`.
* `near`: nearest stored positions by square-wise Hamming distance on the 64
  squares (raw "pixel" similarity), top-k vote.

Then the systems under test (M3b, separate pre-registration): our episodic
store (`modgrad-memory` EpisodicMemory, kWTA index), Engram hashed memory,
the learned test-time memory, and the CTM brain reading them.

## 6. Pre-registration: M3a (baselines, no training)

Before any number is seen:

* Settings: stores of N = 1k, 10k, 100k games from `2013-01`; 2,000 cues per
  (N, kind); seed 0 for store and cues.
* Expected, and required for the test to be **valid** (else VOID and the test
  is fixed before M3b):
  1. `oracle` ≥ 0.99 on every graded question for `exact` and `near`.
  2. `exact` ≥ 0.95 on `white`/`black` for `exact` cues, and within 0.05 of
     chance on `near` cues.
  3. `chance` within 0.03 of 1/k on every Choice.
  4. `seen` for `exact`: AUROC ≥ 0.99 for `exact`; `shuffled` positions are
     never `seen` by `exact` (they are not in the store).
* Measured (no threshold; the reference M3b is judged against):
  `near`'s identity accuracy on `near` cues, per N; its `seen` AUROC; and its
  `shuffled` vs `exact` gap. Raw similarity is expected to degrade with N
  (more lookalikes), which is the gap a structured memory has to close.

## 7. Build

1. `modgrad-chess::pgn`: a small PGN reader (headers, SAN movetext;
   comments, NAGs and variations skipped) → UCI moves via shakmaty. No new
   dependency.
2. `modgrad-tasks::tasks::chess_recall`: the store (build from PGN, save and
   load as JSONL), the cue sampler, the `chess_recall` Domain with the
   questions above, the four baseline deciders.
3. `episodes recall --pgn … --n … --cues … --decider …`: prints per
   (question, cue kind) accuracy, `seen` AUROC and Brier as one JSON line.
4. Tests: the PGN reader on Lichess samples (move legality, header parse),
   pseudonym stability, cue kinds (`near` differs from `exact`, `shuffled`
   keeps material and is legal), graders, and the validity conditions in §6
   on a 500-game store.
