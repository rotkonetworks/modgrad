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

## 8. RESULT M3a (2026-10-31)

Run exactly as pre-registered in §6: stores of N = 1k, 10k, 100k games from
`2013-01` (121,332 games read, 5,883 dropped by the §2 filters, none failed to
parse), 2,000 cues per (N, kind), seed 0 for store and cues, all four deciders
(`near` with k = 5). The same cues are used for every decider. One JSON line
per run and one line per cue are in `data/lichess/m3a/` (git-ignored). Code:
`modgrad-chess::pgn`, `modgrad-tasks::tasks::chess_recall`,
`episodes recall --pgn ... --n N --cues 2000 --decider D --seed 0`.

Cells are accuracy (`seen`: the share answered correctly at the p > 0.5
threshold; so `chance`, which answers p = 0.5, says "not seen" and scores 0 on
`exact` and `near` cues and 1 on `novel` and `shuffled`). The `chance` rows
add the expected accuracy 1/k (mean 1/k for `next`, whose option count varies;
`event` has 6 kinds at N = 1k and 7 at N >= 10k): white and black 0.125, day
0.032, hour 0.167, event 0.167 / 0.143, next about 0.06, result 0.333. `p` is
the mean `seen` probability, Brier its squared error against the truth
(`seen` true for `exact` and `near`), AUROC(n) and AUROC(s) the `seen` AUROC of
the kind against the `novel` and `shuffled` cues. With 2,000 cues one standard
error of an accuracy is at most 0.011.


### N = 1,000

| decider | cue | seen | white | black | day | hour | event | next | result | p | Brier | AUROC(n) | AUROC(s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| chance | exact | 0.000 | 0.133 | 0.129 | 0.035 | 0.166 | 0.170 | 0.068 | 0.347 | 0.500 | 0.250 | 0.500 | 0.500 |
|  | near | 0.000 | 0.136 | 0.124 | 0.033 | 0.168 | 0.166 | 0.057 | 0.337 | 0.500 | 0.250 | 0.500 | 0.500 |
|  | novel | 1.000 |  |  |  |  |  |  |  | 0.500 | 0.250 |  |  |
|  | shuffled | 1.000 |  |  |  |  |  |  |  | 0.500 | 0.250 |  |  |
| oracle | exact | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 |
|  | near | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 |
|  | novel | 1.000 |  |  |  |  |  |  |  | 0.000 | 0.000 |  |  |
|  | shuffled | 1.000 |  |  |  |  |  |  |  | 0.000 | 0.000 |  |  |
| exact | exact | 1.000 | 1.000 | 1.000 | 0.995 | 0.995 | 0.996 | 0.996 | 0.999 | 0.990 | 0.000 | 1.000 | 1.000 |
|  | near | 0.000 | 0.136 | 0.124 | 0.033 | 0.168 | 0.166 | 0.057 | 0.337 | 0.250 | 0.562 | 0.500 | 0.500 |
|  | novel | 1.000 |  |  |  |  |  |  |  | 0.250 | 0.062 |  |  |
|  | shuffled | 1.000 |  |  |  |  |  |  |  | 0.250 | 0.062 |  |  |
| near(k=5) | exact | 1.000 | 1.000 | 1.000 | 0.922 | 0.933 | 0.943 | 0.797 | 0.955 | 0.935 | 0.004 | 1.000 | 1.000 |
|  | near | 0.549 | 0.987 | 0.985 | 0.933 | 0.934 | 0.943 | 0.070 | 0.955 | 0.637 | 0.159 | 0.992 | 0.999 |
|  | novel | 0.997 |  |  |  |  |  |  |  | 0.031 | 0.009 |  |  |
|  | shuffled | 1.000 |  |  |  |  |  |  |  | 0.005 | 0.001 |  |  |

Store: 1,000 games, 4,000 held-out, 1,016 players, 12,320 anchor positions. `near` scans all anchors: 9245 cues/s on 4 threads (index build 0.01 s).

### N = 10,000

| decider | cue | seen | white | black | day | hour | event | next | result | p | Brier | AUROC(n) | AUROC(s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| chance | exact | 0.000 | 0.133 | 0.129 | 0.037 | 0.167 | 0.140 | 0.059 | 0.334 | 0.500 | 0.250 | 0.500 | 0.500 |
|  | near | 0.000 | 0.131 | 0.116 | 0.035 | 0.169 | 0.152 | 0.052 | 0.344 | 0.500 | 0.250 | 0.500 | 0.500 |
|  | novel | 1.000 |  |  |  |  |  |  |  | 0.500 | 0.250 |  |  |
|  | shuffled | 1.000 |  |  |  |  |  |  |  | 0.500 | 0.250 |  |  |
| oracle | exact | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 |
|  | near | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 |
|  | novel | 1.000 |  |  |  |  |  |  |  | 0.000 | 0.000 |  |  |
|  | shuffled | 1.000 |  |  |  |  |  |  |  | 0.000 | 0.000 |  |  |
| exact | exact | 1.000 | 1.000 | 1.000 | 0.984 | 0.986 | 0.990 | 0.992 | 0.989 | 0.990 | 0.000 | 1.000 | 1.000 |
|  | near | 0.001 | 0.131 | 0.116 | 0.035 | 0.169 | 0.151 | 0.052 | 0.344 | 0.250 | 0.562 | 0.500 | 0.500 |
|  | novel | 1.000 |  |  |  |  |  |  |  | 0.250 | 0.062 |  |  |
|  | shuffled | 1.000 |  |  |  |  |  |  |  | 0.250 | 0.062 |  |  |
| near(k=5) | exact | 1.000 | 0.999 | 0.997 | 0.875 | 0.889 | 0.920 | 0.783 | 0.931 | 0.935 | 0.004 | 1.000 | 1.000 |
|  | near | 0.579 | 0.977 | 0.978 | 0.889 | 0.885 | 0.919 | 0.074 | 0.927 | 0.648 | 0.150 | 0.980 | 0.996 |
|  | novel | 0.983 |  |  |  |  |  |  |  | 0.066 | 0.024 |  |  |
|  | shuffled | 0.996 |  |  |  |  |  |  |  | 0.013 | 0.005 |  |  |

Store: 10,000 games, 4,000 held-out, 2,716 players, 122,535 anchor positions. `near` scans all anchors: 4959 cues/s on 4 threads (index build 0.05 s).

### N = 100,000

| decider | cue | seen | white | black | day | hour | event | next | result | p | Brier | AUROC(n) | AUROC(s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| chance | exact | 0.000 | 0.133 | 0.129 | 0.037 | 0.184 | 0.154 | 0.060 | 0.346 | 0.500 | 0.250 | 0.500 | 0.500 |
|  | near | 0.000 | 0.123 | 0.112 | 0.030 | 0.161 | 0.156 | 0.058 | 0.326 | 0.500 | 0.250 | 0.500 | 0.500 |
|  | novel | 1.000 |  |  |  |  |  |  |  | 0.500 | 0.250 |  |  |
|  | shuffled | 1.000 |  |  |  |  |  |  |  | 0.500 | 0.250 |  |  |
| oracle | exact | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 |
|  | near | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 |
|  | novel | 1.000 |  |  |  |  |  |  |  | 0.000 | 0.000 |  |  |
|  | shuffled | 1.000 |  |  |  |  |  |  |  | 0.000 | 0.000 |  |  |
| exact | exact | 1.000 | 1.000 | 1.000 | 0.956 | 0.966 | 0.982 | 0.980 | 0.981 | 0.990 | 0.000 | 1.000 | 1.000 |
|  | near | 0.000 | 0.123 | 0.112 | 0.030 | 0.161 | 0.156 | 0.058 | 0.326 | 0.250 | 0.562 | 0.500 | 0.500 |
|  | novel | 1.000 |  |  |  |  |  |  |  | 0.250 | 0.062 |  |  |
|  | shuffled | 1.000 |  |  |  |  |  |  |  | 0.250 | 0.062 |  |  |
| near(k=5) | exact | 1.000 | 0.990 | 0.987 | 0.820 | 0.847 | 0.891 | 0.775 | 0.911 | 0.935 | 0.004 | 1.000 | 1.000 |
|  | near | 0.609 | 0.945 | 0.945 | 0.814 | 0.835 | 0.870 | 0.089 | 0.890 | 0.659 | 0.140 | 0.963 | 0.994 |
|  | novel | 0.960 |  |  |  |  |  |  |  | 0.103 | 0.044 |  |  |
|  | shuffled | 0.994 |  |  |  |  |  |  |  | 0.016 | 0.007 |  |  |

Store: 100,000 games, 4,000 held-out, 4,634 players, 1,219,563 anchor positions. `near` scans all anchors: 716 cues/s on 4 threads (index build 0.43 s).

### Verdict: VALID

All four §6 conditions hold at every N (checked mechanically over the run
files):

1. `oracle` is 1.000 on every graded question for `exact` and `near`.
2. `exact` is 1.000 on `white` and `black` for `exact` cues (>= 0.95), and
   0.112 to 0.136 on `near` cues (chance 0.125, bar +-0.05). Its `day`, `hour`,
   `event`, `next`, `result` accuracy on `exact` cues falls from 0.995 to
   0.956 (day) as N grows, because games sharing a position vote.
3. `chance` is within 0.0142 / 0.0102 / 0.0173 (N = 1k / 10k / 100k) of 1/k on
   every Choice (bar 0.03).
4. `exact`'s `seen` AUROC is 1.000 against both `novel` and `shuffled` cues;
   it answers every `shuffled` cue "not seen" (p = 0.25, its miss value).

Measured, the reference for M3b:

* `near` (k = 5) identity accuracy on `near` cues, white / black: 0.987 / 0.985
  at N = 1k, 0.977 / 0.978 at 10k, 0.945 / 0.945 at 100k. It does degrade with
  N, but slowly: raw square-wise similarity is a strong baseline here, because
  a position 1 to 4 plies from an anchor differs from it on 2 to 8 squares and
  middlegame positions are nearly unique. It is not an easy bar for M3b.
* `near` on the other questions for `near` cues: `day`, `hour`, `event`,
  `result` 0.81 to 0.96 (they follow the identified game), `next` 0.07 to 0.09
  (about chance, 0.06: the neighbour's move at its own ply is rarely the move
  at the cue's ply).
* `near`'s `seen`: AUROC vs `novel` 0.992 / 0.980 / 0.963 and vs `shuffled`
  0.999 / 0.996 / 0.994 on `near` cues (1.000 on `exact` cues). Mean `seen`
  probability on `exact` cues 0.935 and on `shuffled` cues 0.005 / 0.013 /
  0.016: the `shuffled` vs `exact` gap is 0.93 at every N. `novel` cues look
  closer to the store as N grows (mean p 0.031 / 0.066 / 0.103), so
  accuracy at the 0.5 threshold drops 0.997 / 0.983 / 0.960. Brier values for
  `near` depend on its fixed logistic squash of the nearest distance; AUROC
  does not.
* Speed: `near` scans every anchor, 716 cues/s at N = 100k (1.22M anchors, 4
  threads, 1.4 ms a cue), 4,959 cues/s at 10k, 9,245 cues/s at 1k. The other
  deciders run at about 20,000 cues/s. Building the store from the PGN takes
  1.3 s (121k games read), the position index 0.4 s at N = 100k.

### Choices the design left open

* **Anchors.** The design has `exact` as "the position after ply p" and
  `near` as a position the store "may not hold verbatim", but a store holds
  every position of its games. A memory is therefore shown the *anchor* plies
  of each game: 10, 15, 20, ... up to length - 2 (`ANCHOR_FIRST`,
  `ANCHOR_STRIDE`). `exact` cues are anchors (p uniform over a random game's
  anchors rather than over [10, len-2]); `near` cues are 1 to 4 plies from an
  anchor, so never on the grid, and are rejected if their key equals an anchor
  of their game (a repeated position). `exact` and `near` deciders index
  anchors only (about 12 per game). Without this, `exact` would also solve
  `near`.
* **Truth of `seen`.** True for `exact` and `near` cues. `novel` cues are
  held-out positions that occur at no ply of any stored game, and `shuffled`
  cues likewise (both resampled otherwise); this removes shared openings from
  `novel`, so it is a little easier than a raw held-out position.
* **Misses.** A decider with no match answers `seen` with p = 0.25 ("false,
  low confidence"), a hit with `exact` p = 0.99; `chance` answers 0.5.
* **No material buckets for `near`.** A `near` cue crosses captures and
  promotions, which would move it out of its material bucket. The scan is
  exhaustive over packed boards (4 bits a square, 32 bytes a position) in
  parallel chunks, which is fast enough (above).
* **Held-out games.** 4,000 per store, the games after the store's in the
  seeded order; they are saved in the store file with role `heldout` and are
  not indexed. Cues are the same across deciders (seeded by store seed, kind).
* **Pseudonyms.** Case-folded username, keyed splitmix chain, 64 bits, key
  random per store and saved in the store file. It is not a cryptographic
  hash: whoever has the store file has the key. The store file and PGN stay
  under the git-ignored `data/`.

## 9. Pre-registration: M3b (memory at a fixed byte budget)

Written after M3a, before any M3b code or number. M3a showed that with
unlimited memory a raw position store answers nearly everything (`near`:
0.95-0.99 identity on `near` cues). Expert memory is not unlimited storage;
it is compression. So M3b fixes the **bytes per game of the index** (the
cue → game part; per-game metadata, the answers themselves, are not counted,
as they are the same for every system) and asks which memory recalls most
within it.

* Budgets: B ∈ {32, 128} bytes per game. For scale: one packed position
  (64 squares x 4 bits) is 32 bytes; M3a's raw anchors were about 12
  positions, ≈ 384 B per game.
* Stores: N ∈ {10k, 100k} from `2013-01`, seed 0; the M3a cue sets (same
  sampler, same seed), 2,000 per (N, kind).
* Systems (each must report its measured index bytes; over budget = VOID for
  that system):
  1. `near-sub`: ⌊B/32⌋ evenly spaced anchors per game, packed boards,
     Hamming top-5 vote (M3a's `near`, subsampled).
  2. `sketch`: 64-bit random-hyperplane (SimHash) codes of the 768-dim
     piece-square one-hot, B/8 anchors per game, Hamming top-5 vote.
  3. `episodic`: `modgrad-memory`'s kWTA index (fixed random projection,
     top-k unit ids as u16), k chosen so codes use ≤ B bytes per game at as
     many anchors as fit (k = 8 → 16 B per anchor); retrieval by code
     overlap.
  4. `chunks`: a hashed table of N·B bytes holding u32 game ids, keyed by
     hashes of position *chunks* (each side's pawn structure; each piece's
     square with its own king's square; each piece type's square set), B/4
     slots per game, collisions overwrite; retrieval by vote over the cue's
     chunks. This is the Chase-Simon / Gobet-Simon idea in its simplest
     form.
* Primary measure: identity accuracy (mean of `white` and `black`) on `near`
  cues. Secondary: `seen` AUROC (`near` vs `novel`), the real-vs-shuffled
  `seen` gap, `next`, `result`.
* **YES** if at least one of `sketch`, `episodic`, `chunks` beats `near-sub`
  by ≥ 0.05 on the primary measure at both budgets and both N. **NO**
  otherwise. Per-system results are reported either way.
* Prediction (before running): `sketch` and `episodic` beat `near-sub` at
  B = 32 (more anchors per byte matter most when one anchor is all `near-sub`
  gets) and the margin shrinks at B = 128; `chunks` is the most robust to
  `near` cues and shows the largest real-vs-shuffled gap. Roughly 60% YES.
* Learned memories (the test-time memory, the CTM brain) are M3c, judged
  against the same budgets.
