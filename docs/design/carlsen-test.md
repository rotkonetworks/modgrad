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

## 10. RESULT M3b (2026-10-31)

Run exactly as pre-registered in §9: B in {32, 128} bytes a game, N in {10k, 100k}
games from `2013-01`, seed 0 for store and cues, 2,000 cues per (N, kind), the
M3a cue sets (the same sampler and seeds; the stores are the M3a stores), four
systems. One JSON line and one line per cue per run are in `data/lichess/m3b/`
(git-ignored). Code: `modgrad-tasks::tasks::chess_recall` (`NearSubDecider`,
`SketchDecider`, `EpisodicDecider`, `ChunksDecider`, `Indexed`),
`modgrad-memory::episode::IndexProjection`,
`episodes recall --pgn ... --n N --cues 2000 --seed 0 --decider near-sub|sketch|episodic|chunks --budget B`.
No system was over budget (none VOID).

### What each system is, as built

* **How bytes are counted.** The measured bytes of the *codes or the table*
  only: `near-sub` 32 B a stored packed board; `sketch` 8 B a 64-bit code;
  `episodic` 2 B a u16 unit id, 16 B an anchor; `chunks` 4 B a slot of the
  table, `N * B / 4` slots. Not counted, as §9 says: per-game metadata (the
  answers), Vec overhead, and the side tables that say which game and ply a
  code belongs to (per-game offsets, about 4 B a game, with the ply following
  from the anchor's ordinal). The code systems need that table and `chunks`
  does not (its slots hold the game id); had it been counted, `near-sub` at
  B = 32 (exactly one board, 32 B) would be over budget, so the count is the
  one §9 defines, not a stricter one.
* **Anchors kept.** `evenly(n, m)` keeps `m` of a game's `n` anchors at
  indices `(2i + 1) n / 2m` (`m >= n`: all). `near-sub` m = B/32 (1 or 4),
  `sketch` B/8 (4 or 16), `episodic` B/16 (2 or 8). Games with fewer anchors
  than fit use less than B: at B = 128 `sketch` holds all of most games'
  anchors (16 fit, about 11 exist), so its measured size is 88 B a game, not
  128; `near-sub` 126.6, `episodic` 117.7, `chunks` exactly 128.
* `near-sub`: M3a's `NearDecider` (k = 5, Hamming on the 64 squares, same
  `seen` squash) over the kept anchors only.
* `sketch`: 64 Gaussian hyperplanes (seeded) over the 768-dim piece-square
  one-hot (`(piece code - 1) * 64 + square`), bit = sign; top 5 anchors by
  Hamming distance vote; `seen = 1 / (1 + exp((d - 12) / 3))` of the nearest
  distance `d` (fixed before any run).
* `episodic`: the kWTA index of `modgrad-memory`, k = 8 winners of 1024 units
  of a fixed random projection of the same one-hot, stored as u16 ids; the 5
  anchors with most shared units vote; `seen` = shared / 8 of the best.
  **API used.** `EpisodeStore` / `EpisodicMemory::store_keyed` do not fit a
  pure cue to id lookup (`EpisodeStore` keeps the dense pre-activation of every
  facet per slot, 4 KB a facet here, and ranks by recomputing codes; `store_keyed` is a
  cosine store of f32 keys), and its projection and kWTA were private. The
  smallest change that lets M3b use *its* index code: `Projection` is now
  reachable through a public `IndexProjection { new, code, code_active }`
  (same construction as the store's facet blocks) and `kwta` and `overlap` are
  `pub`. The retrieval scan (overlap with each stored code, top 5) is in
  `chess_recall`, not in `EpisodeStore`, whose `margin`/`min_sim` rule is not
  used. Index size 1024 (the store's default) and k = 8 (as §9) were fixed
  before running.
* `chunks`: per position at most 46 chunk hashes: each side's pawn set (2),
  each piece's square with its own king's square (up to 32), each piece
  type's square set per colour (up to 12). A game writes its `B/4` chunks seen
  in the most of its anchors (ties by a game-keyed hash) into slot
  `mulhi(mix(chunk), slots)`; a later game overwrites. A cue reads the slot of
  each of its chunks; each written slot votes for the game id it holds (no
  check bits); the 5 games with most votes win, weighted by their votes;
  `seen = v / (v + 4)` for `v` the top vote count. The table stores no ply, so
  the `next` question uses the voted game's anchor nearest to the cue (square-wise
  Hamming), found by replaying that game's moves: game metadata, no index
  bytes. Hence `next` is comparable to the others' (their ply is that of the
  matched anchor); it is not a measure of the table.

### Primary measure

Identity accuracy on `near` cues, mean of `white` and `black` (chance 0.125;
one standard error at most 0.011). `margin` is the system's minus `near-sub`'s.
For reference, M3a's `near` with every anchor (about 384 B a game, 12 anchors)
scored 0.977 at N = 10k and 0.945 at N = 100k.

| N | B | near-sub | sketch | margin | episodic | margin | chunks | margin |
|---|---|---|---|---|---|---|---|---|
| 10,000 | 32 | 0.645 | 0.621 | -0.024 | 0.413 | -0.232 | 0.196 | -0.449 |
| 10,000 | 128 | 0.926 | 0.822 | -0.105 | 0.652 | -0.274 | 0.308 | -0.618 |
| 100,000 | 32 | 0.551 | 0.496 | -0.055 | 0.297 | -0.254 | 0.157 | -0.394 |
| 100,000 | 128 | 0.870 | 0.682 | -0.188 | 0.494 | -0.376 | 0.211 | -0.659 |

### Secondary measures, `near` cues unless stated

`gap` is the mean `seen` probability on `exact` cues minus on `shuffled` cues
(depends on each system's fixed squash, so also given as AUROC(s), the `seen`
AUROC of `near` cues against `shuffled` ones). AUROC(n) is against `novel`
cues. Bytes are measured bytes a game (limit B). cues/s is on 4 threads over
all 8,000 cues, index build in seconds.

| N | B | system | AUROC(n) | AUROC(s) | gap | next | result | bytes/game | cues/s | build s |
|---|---|---|---|---|---|---|---|---|---|---|
| 10,000 | 32 | near-sub | 0.736 | 0.954 | 0.134 | 0.081 | 0.612 | 32.0 | 11403 | 0.05 |
| 10,000 | 32 | sketch | 0.641 | 0.952 | 0.533 | 0.070 | 0.621 | 31.7 | 10354 | 0.05 |
| 10,000 | 32 | episodic | 0.577 | 0.914 | 0.300 | 0.068 | 0.561 | 32.0 | 5771 | 0.17 |
| 10,000 | 32 | chunks | 0.523 | 0.937 | 0.198 | 0.056 | 0.454 | 32.0 | 9627 | 0.10 |
| 10,000 | 128 | near-sub | 0.898 | 0.981 | 0.494 | 0.080 | 0.771 | 126.6 | 7732 | 0.05 |
| 10,000 | 128 | sketch | 0.732 | 0.977 | 0.639 | 0.074 | 0.742 | 88.3 | 7892 | 0.06 |
| 10,000 | 128 | episodic | 0.644 | 0.943 | 0.511 | 0.075 | 0.634 | 117.7 | 4054 | 0.55 |
| 10,000 | 128 | chunks | 0.520 | 0.933 | 0.269 | 0.059 | 0.486 | 128.0 | 9516 | 0.11 |
| 100,000 | 32 | near-sub | 0.715 | 0.958 | 0.154 | 0.080 | 0.586 | 32.0 | 5109 | 0.46 |
| 100,000 | 32 | sketch | 0.612 | 0.954 | 0.448 | 0.078 | 0.591 | 31.6 | 4063 | 0.50 |
| 100,000 | 32 | episodic | 0.564 | 0.917 | 0.293 | 0.074 | 0.525 | 32.0 | 2521 | 1.81 |
| 100,000 | 32 | chunks | 0.523 | 0.919 | 0.182 | 0.070 | 0.472 | 32.0 | 9171 | 1.10 |
| 100,000 | 128 | near-sub | 0.868 | 0.979 | 0.491 | 0.092 | 0.740 | 126.6 | 2064 | 0.48 |
| 100,000 | 128 | sketch | 0.674 | 0.975 | 0.518 | 0.086 | 0.662 | 88.0 | 1798 | 0.57 |
| 100,000 | 128 | episodic | 0.615 | 0.939 | 0.469 | 0.074 | 0.594 | 117.7 | 809 | 5.19 |
| 100,000 | 128 | chunks | 0.517 | 0.937 | 0.232 | 0.067 | 0.478 | 128.0 | 9307 | 1.11 |

Cells in the full tables are accuracy (`seen`: the share answered correctly at
the p > 0.5 threshold), `p` the mean `seen` probability, Brier its squared error
against the truth, AUROC(n) and AUROC(s) the `seen` AUROC of the kind against
`novel` and `shuffled` cues, as in §8. Brier depends on each system's fixed
squash and is not comparable between systems; AUROC is.

#### N = 10,000

B = 32

| system | cue | seen | white | black | day | hour | event | next | result | p | Brier | AUROC(n) | AUROC(s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| near-sub | exact | 0.113 | 0.638 | 0.632 | 0.178 | 0.335 | 0.511 | 0.151 | 0.599 | 0.137 | 0.830 | 0.731 | 0.953 |
|  | near | 0.072 | 0.646 | 0.644 | 0.184 | 0.332 | 0.496 | 0.081 | 0.612 | 0.120 | 0.823 | 0.736 | 0.954 |
|  | novel | 1.000 |  |  |  |  |  |  |  | 0.010 | 0.001 |  |  |
|  | shuffled | 1.000 |  |  |  |  |  |  |  | 0.002 | 0.000 |  |  |
| sketch | exact | 0.838 | 0.718 | 0.714 | 0.269 | 0.396 | 0.544 | 0.393 | 0.643 | 0.797 | 0.093 | 0.738 | 0.961 |
|  | near | 0.804 | 0.621 | 0.622 | 0.233 | 0.374 | 0.533 | 0.070 | 0.621 | 0.722 | 0.119 | 0.641 | 0.952 |
|  | novel | 0.329 |  |  |  |  |  |  |  | 0.629 | 0.440 |  |  |
|  | shuffled | 0.978 |  |  |  |  |  |  |  | 0.265 | 0.082 |  |  |
| episodic | exact | 0.485 | 0.457 | 0.448 | 0.122 | 0.288 | 0.446 | 0.234 | 0.550 | 0.619 | 0.200 | 0.623 | 0.912 |
|  | near | 0.420 | 0.421 | 0.404 | 0.114 | 0.292 | 0.412 | 0.068 | 0.561 | 0.542 | 0.229 | 0.577 | 0.914 |
|  | novel | 0.704 |  |  |  |  |  |  |  | 0.502 | 0.267 |  |  |
|  | shuffled | 1.000 |  |  |  |  |  |  |  | 0.319 | 0.107 |  |  |
| chunks | exact | 0.469 | 0.198 | 0.199 | 0.043 | 0.228 | 0.366 | 0.111 | 0.455 | 0.505 | 0.252 | 0.516 | 0.936 |
|  | near | 0.488 | 0.203 | 0.189 | 0.037 | 0.235 | 0.355 | 0.056 | 0.454 | 0.507 | 0.250 | 0.523 | 0.937 |
|  | novel | 0.550 |  |  |  |  |  |  |  | 0.501 | 0.258 |  |  |
|  | shuffled | 0.997 |  |  |  |  |  |  |  | 0.308 | 0.102 |  |  |

B = 128

| system | cue | seen | white | black | day | hour | event | next | result | p | Brier | AUROC(n) | AUROC(s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| near-sub | exact | 0.460 | 0.926 | 0.924 | 0.603 | 0.645 | 0.725 | 0.370 | 0.770 | 0.503 | 0.415 | 0.902 | 0.982 |
|  | near | 0.256 | 0.924 | 0.928 | 0.592 | 0.623 | 0.711 | 0.080 | 0.771 | 0.377 | 0.470 | 0.898 | 0.981 |
|  | novel | 0.995 |  |  |  |  |  |  |  | 0.046 | 0.014 |  |  |
|  | shuffled | 0.999 |  |  |  |  |  |  |  | 0.009 | 0.003 |  |  |
| sketch | exact | 0.980 | 0.973 | 0.974 | 0.528 | 0.606 | 0.698 | 0.768 | 0.758 | 0.964 | 0.010 | 0.972 | 0.993 |
|  | near | 0.932 | 0.822 | 0.822 | 0.487 | 0.572 | 0.671 | 0.074 | 0.742 | 0.812 | 0.058 | 0.732 | 0.977 |
|  | novel | 0.246 |  |  |  |  |  |  |  | 0.675 | 0.493 |  |  |
|  | shuffled | 0.952 |  |  |  |  |  |  |  | 0.326 | 0.119 |  |  |
| episodic | exact | 0.824 | 0.829 | 0.837 | 0.332 | 0.435 | 0.580 | 0.585 | 0.652 | 0.868 | 0.067 | 0.848 | 0.965 |
|  | near | 0.651 | 0.659 | 0.645 | 0.284 | 0.417 | 0.535 | 0.075 | 0.634 | 0.620 | 0.165 | 0.644 | 0.943 |
|  | novel | 0.568 |  |  |  |  |  |  |  | 0.547 | 0.315 |  |  |
|  | shuffled | 1.000 |  |  |  |  |  |  |  | 0.357 | 0.132 |  |  |
| chunks | exact | 0.735 | 0.323 | 0.327 | 0.060 | 0.200 | 0.366 | 0.213 | 0.489 | 0.621 | 0.163 | 0.521 | 0.940 |
|  | near | 0.731 | 0.316 | 0.301 | 0.056 | 0.211 | 0.371 | 0.059 | 0.486 | 0.619 | 0.165 | 0.520 | 0.933 |
|  | novel | 0.278 |  |  |  |  |  |  |  | 0.609 | 0.391 |  |  |
|  | shuffled | 0.990 |  |  |  |  |  |  |  | 0.352 | 0.130 |  |  |

#### N = 100,000

B = 32

| system | cue | seen | white | black | day | hour | event | next | result | p | Brier | AUROC(n) | AUROC(s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| near-sub | exact | 0.117 | 0.580 | 0.561 | 0.147 | 0.338 | 0.496 | 0.157 | 0.568 | 0.158 | 0.794 | 0.703 | 0.956 |
|  | near | 0.071 | 0.557 | 0.545 | 0.160 | 0.334 | 0.482 | 0.080 | 0.586 | 0.136 | 0.794 | 0.715 | 0.958 |
|  | novel | 0.999 |  |  |  |  |  |  |  | 0.026 | 0.004 |  |  |
|  | shuffled | 1.000 |  |  |  |  |  |  |  | 0.005 | 0.001 |  |  |
| sketch | exact | 0.892 | 0.608 | 0.605 | 0.172 | 0.348 | 0.480 | 0.371 | 0.608 | 0.832 | 0.063 | 0.712 | 0.955 |
|  | near | 0.892 | 0.505 | 0.487 | 0.143 | 0.332 | 0.446 | 0.078 | 0.591 | 0.782 | 0.075 | 0.612 | 0.954 |
|  | novel | 0.169 |  |  |  |  |  |  |  | 0.725 | 0.554 |  |  |
|  | shuffled | 0.897 |  |  |  |  |  |  |  | 0.384 | 0.161 |  |  |
| episodic | exact | 0.631 | 0.406 | 0.400 | 0.108 | 0.278 | 0.441 | 0.243 | 0.543 | 0.677 | 0.149 | 0.624 | 0.923 |
|  | near | 0.601 | 0.304 | 0.289 | 0.079 | 0.240 | 0.398 | 0.074 | 0.525 | 0.605 | 0.175 | 0.564 | 0.917 |
|  | novel | 0.483 |  |  |  |  |  |  |  | 0.573 | 0.343 |  |  |
|  | shuffled | 0.997 |  |  |  |  |  |  |  | 0.383 | 0.151 |  |  |
| chunks | exact | 0.531 | 0.168 | 0.162 | 0.034 | 0.209 | 0.343 | 0.096 | 0.455 | 0.530 | 0.230 | 0.518 | 0.920 |
|  | near | 0.552 | 0.163 | 0.151 | 0.037 | 0.218 | 0.334 | 0.070 | 0.472 | 0.531 | 0.230 | 0.523 | 0.919 |
|  | novel | 0.473 |  |  |  |  |  |  |  | 0.524 | 0.284 |  |  |
|  | shuffled | 0.998 |  |  |  |  |  |  |  | 0.348 | 0.125 |  |  |

B = 128

| system | cue | seen | white | black | day | hour | event | next | result | p | Brier | AUROC(n) | AUROC(s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| near-sub | exact | 0.462 | 0.889 | 0.884 | 0.489 | 0.571 | 0.681 | 0.356 | 0.751 | 0.504 | 0.410 | 0.869 | 0.980 |
|  | near | 0.268 | 0.873 | 0.867 | 0.473 | 0.564 | 0.661 | 0.092 | 0.740 | 0.394 | 0.444 | 0.868 | 0.979 |
|  | novel | 0.978 |  |  |  |  |  |  |  | 0.077 | 0.029 |  |  |
|  | shuffled | 0.997 |  |  |  |  |  |  |  | 0.013 | 0.005 |  |  |
| sketch | exact | 0.992 | 0.961 | 0.961 | 0.417 | 0.542 | 0.634 | 0.753 | 0.733 | 0.970 | 0.005 | 0.974 | 0.995 |
|  | near | 0.965 | 0.685 | 0.678 | 0.329 | 0.443 | 0.573 | 0.086 | 0.662 | 0.842 | 0.040 | 0.674 | 0.975 |
|  | novel | 0.099 |  |  |  |  |  |  |  | 0.762 | 0.603 |  |  |
|  | shuffled | 0.783 |  |  |  |  |  |  |  | 0.452 | 0.217 |  |  |
| episodic | exact | 0.867 | 0.794 | 0.792 | 0.257 | 0.431 | 0.553 | 0.601 | 0.643 | 0.882 | 0.054 | 0.841 | 0.962 |
|  | near | 0.761 | 0.500 | 0.487 | 0.166 | 0.317 | 0.471 | 0.074 | 0.594 | 0.666 | 0.131 | 0.615 | 0.939 |
|  | novel | 0.374 |  |  |  |  |  |  |  | 0.610 | 0.387 |  |  |
|  | shuffled | 0.992 |  |  |  |  |  |  |  | 0.413 | 0.174 |  |  |
| chunks | exact | 0.743 | 0.230 | 0.228 | 0.043 | 0.217 | 0.359 | 0.143 | 0.470 | 0.593 | 0.179 | 0.518 | 0.934 |
|  | near | 0.740 | 0.219 | 0.202 | 0.040 | 0.223 | 0.346 | 0.067 | 0.478 | 0.593 | 0.178 | 0.517 | 0.937 |
|  | novel | 0.275 |  |  |  |  |  |  |  | 0.588 | 0.358 |  |  |
|  | shuffled | 0.995 |  |  |  |  |  |  |  | 0.361 | 0.134 |  |  |

### Verdict: NO

The §9 rule: YES if at least one of `sketch`, `episodic`, `chunks` beats
`near-sub` by 0.05 or more on the primary measure at both budgets and both N.
None does at any cell: every margin in the primary table is negative. The best
is `sketch` at N = 10k, B = 32 (-0.024, close to level); at N = 100k, B = 32 it is -0.055, and at B = 128 it is -0.105 and
-0.188. `episodic` is 0.23 to 0.38 below, `chunks` 0.39 to 0.66 below. Result:
**NO**, with `near-sub` the best system at all four (N, B) cells.

The prediction (roughly 60% YES) did not hold, on each of its parts:

* `sketch` and `episodic` do not beat `near-sub` at B = 32: `sketch` is level
  at N = 10k (-0.024) and below at 100k (-0.055); `episodic` is far below. The
  margin does not shrink at B = 128, it grows (`sketch` -0.105 and -0.188):
  with four stored boards `near-sub` is very strong (0.926 and 0.870, not far
  below M3a's full-anchor 0.977 and 0.945), while the 64-bit and kWTA codes
  lose the precision that the square-wise comparison keeps.
* `chunks` is not the most robust to `near` cues: it is the worst, 0.157 to
  0.308, and it is not the best at telling real from shuffled positions.
  Its `near` identity equals its `exact` identity (0.308 vs 0.325 at 10k,
  B = 128): the table is as good (or bad) on a stored position as on a
  neighbour, so it is robust, but at a low level. Its AUROC(s) is 0.919 to
  0.937 (the others 0.914 to 0.981) and its mean-`seen` gap is the smallest
  at B = 128 (0.269 and 0.232 vs 0.47 to 0.64). Its AUROC(n) is about 0.52:
  with `N * B / 4` slots written, about 60% of slots are occupied and a random
  chunk lands on a written slot as readily as a real one, so it cannot tell
  a `novel` position from a stored one by votes.

What is measured, beyond the verdict:

* More anchors per byte did not pay: `sketch` stores 4 to 16 anchors in the
  space of 1 to 4 boards and its `exact` identity is the best of all
  (0.973 / 0.961 at B = 128), but its `near` identity falls 0.09 to 0.28 from
  `exact` (0.973 to 0.822 at 10k, B = 128), so its code is a good key and a
  poorer similarity; `near-sub`'s `exact` to `near` fall is nil at 10k
  (0.925 to 0.926 at B = 128) and 0.02 at 100k.
* A single stored board per game (`near-sub`, B = 32) identifies the game
  from a cue 1 to 4 plies from a *different* anchor 0.65 (N = 10k) and 0.55
  (N = 100k) of the time, 4 to 5 times chance.
* `seen` AUROC(n) (near vs novel): `near-sub` is best at both budgets and N
  (0.736 / 0.898 at 10k, B = 32 / 128). `sketch` has the largest
  real-vs-shuffled gap in probability (0.53 to 0.64 at 10k) but its squash is
  loose: it also calls `novel` positions seen (accuracy on `novel` 0.25 to
  0.33 at 10k, 0.10 to 0.17 at 100k).
* `next` on `near` cues is chance-like for every system (0.056 to 0.092 vs
  about 0.06), as in M3a, because the matched anchor's ply is not the cue's.
  `result` follows the identified game as in M3a (0.45 to 0.77).
* Speed (4 threads): `near-sub`, `sketch` and `chunks` run 7,700 to 11,400
  cues/s at N = 10k and 1,800 to 9,300 at 100k; `episodic` is slower (4,000
  to 5,800 at 10k, 800 to 2,500 at 100k: its scan checks 8 unit ids a code). The `chunks`
  lookup does not scan, so its speed does not depend on N (about 9,200 to
  9,600 cues/s, dominated by the replay that finds the ply); the scanning
  systems slow with the number of codes held. Index builds take 0.05 to 5.2 s.

### Deviations from §9, and choices it left open

* **Nothing in §9 was changed, and no run deviated from it.** Stores, cue sets,
  budgets, seed and cue counts are as registered; no system was VOID.
* `modgrad-memory` was touched (allowed if a small public helper is needed):
  `IndexProjection` and two `pub` keywords; see the `episodic` entry above.
* §9 leaves open and this run fixed, before any number was seen: kWTA index
  size 1024 and k = 8; top-5 vote for `near-sub`, `sketch`, `episodic`
  (same k as M3a); `chunks` votes for the top 5 games weighted by their vote
  counts; the chunk-selection rule (most-persistent chunks of a game's
  anchors); the `seen` squashes of `sketch`, `episodic` and `chunks`; evenly
  spaced anchors at `(2i + 1) n / 2m`; and the ply rule of `chunks`. None was
  tuned. A different chunk-selection rule, check bits on the slots, or a
  learned (rather than random) projection could change the order of
  `sketch`, `episodic` and `chunks`; they would change the answer to the
  registered question only if they closed a gap of 0.05 or more to `near-sub`
  at all four cells.
* Systems that hold fewer bytes than B (short games have fewer anchors than
  fit) are not padded; the measured bytes are in the secondary table, and the
  comparison is therefore at equal *budget*, not equal bytes: at B = 128
  `sketch` used 88 B a game against `near-sub`'s 127.
* One seed. The standard error of a cell is at most 0.011; the margins that
  decide the verdict are 0.02 to 0.66.

## 11. Pre-registration: M3c (a trained encoder, and a far cue)

Written after M3b, before any M3c code or number. This is M3c of
`grown-not-designed.md` §3 (decision D2). The claim there is unchanged:
**YES** if a contrastively trained encoder beats `near-sub` on identity (mean
of `white` and `black`) by >= 0.05 on **far** cues at both budgets and both N
(10k, 100k), while losing no more than 0.05 on `near` cues; the real-vs-shuffled
gap is also reported. This section only makes the choices that note left open.
Everything is fixed here, before a number is seen.

### 11.1 The far cue

15-30 plies from *every* stored anchor of the game cannot exist: anchors are
5 plies apart (`ANCHOR_STRIDE`), so no ply is more than 2 from an anchor. The
fallback of the note is used, and fixed as follows.

* **The anchor set of a budget** is `near-sub`'s: for a game with anchors
  `anchor_plies(plies)` (10, 15, ... up to `plies - 2`), the `floor(B / 32)`
  anchors `evenly(n, m)` keeps (§10): one anchor at B = 32, four at B = 128. It
  is the baseline's set and the only one of the three arms' sets in which a
  15-30 ply gap can exist (`sketch` and the learned arm keep 4 / 16 anchors,
  i.e. at B = 128 every anchor of most games). Hence a far cue is **far from
  `near-sub`'s anchors; it is not far from `sketch`'s and the learned arm's**, and
  the more anchors an arm keeps the nearer its own nearest anchor is. This is
  stated, not hidden: the report gives, per arm, the mean distance of a far
  cue to the arm's own nearest kept anchor of that game, and the comparison
  of the learned arm with `sketch` (same anchors, same code length, a random
  rather than a trained projection) is reported next to the registered one
  (learned vs `near-sub`) as the contrast that isolates the training.
* **Far cue**: a position after ply `q` of a stored game with
  `10 <= q <= plies - 1` (it has a next move; the same floor as the other
  kinds), `min over a in kept(game, B) of |q - a|` in `[15, 30]`, and whose
  position key differs from every anchor position of the game (all anchors,
  not only the kept ones; as `near`). Sampling: a stored game uniformly,
  rejected if it has no such `q`; then `q` uniform among the eligible plies.
  So the games are those long enough to have a far ply, and (B = 128) mostly
  the ones that run well past their last kept anchor. The share of games
  that have one is reported per B. Because `kept` depends on B, the far cues
  of B = 32 and B = 128 differ; for one (N, B) all arms see the same far cues.
  `exact`, `near`, `novel`, `shuffled` cues are the M3a/M3b ones (same sampler,
  same seeds, same 2,000), so they are comparable with §10 to the cue.
  `far` has its own rng stream (`seed ^ 5 << 40`), 2,000 cues per (N, B).
* `far` is a stored-game kind: `seen` is true, all questions are graded
  (`from_store`), `seen` is not included in the `KINDS` of `Domain::sample`.

### 11.2 The encoder (arm `learned`)

* **Input**: the 768-dim piece-square one-hot of the board
  (`(piece code - 1) * 64 + square`), the same input as `sketch`.
* **Net**: `Linear(768 -> 512)`, GELU, `Linear(512 -> 64)`, `tanh`;
  426,560 parameters (393,728 + 32,832). The **code** is the sign of the
  pre-`tanh` output: 64 bits = 8 bytes, the same code as `sketch`'s, so bytes
  are counted as in M3b (8 B a stored code, `B / 8` anchors a game: 4 and
  16, evenly spaced by the same rule, side tables not counted) and the only
  difference from `sketch` is the projection. Retrieval: Hamming distance,
  top-5 vote, `seen = squash(nearest d, 12, 3)` -- all as `sketch`, no tuning.
  The encoder's own 426,560 f32 (1.7 MB) are a fixed cost of the system, not
  per-game (as `sketch`'s 768 x 64 planes were not counted in §10); they are
  reported.
* **Training data: training-split games only.** The M3a/M3b stores are the
  first 10,000 / 100,000 games of the seed-0 order of the filtered 2013-01
  games, with 4,000 held-out games following; the **training split** is every
  filtered, parseable game after position 104,000 of that order (about 11,000
  games), pseudonymised with the store's key so that "same player" is the
  same label as in the store. None of them is a stored game, a held-out game
  or a cue's game at any N (the ids are checked disjoint from the 100k
  store's, held-out ones included). The last 500 of them are a **dev set**,
  not trained on; the rest train. Players of the training games may also
  occur in the stores (they are the same population); the encoder never sees
  a store game.
* **Loss**: pairs `(x, x+)`. The anchor `x` is a position (ply in
  `[10, plies - 1]`) of a random training game. Its positive `x+` is, with
  probability 1/2, another ply of the same game (ply != the anchor's), else a
  random ply of another training game that shares a player with it (either
  colour; if the game's players have no other game, the same-game rule). A
  symmetric InfoNCE over a batch of M = 1,024 pairs, temperature 0.1,
  similarity `z . z+ / 64` (z the `tanh` outputs): the negatives of an anchor
  are the other pairs' positives (and anchors, for the reverse direction),
  except those that share a game or a player with it (masked, so a
  same-player pair is never a negative). Plus two small terms: `0.05 *
  mean(1 - z^2)` (pull towards +-1, so signs lose little) and `0.1 * mean_j
  (mean_i z_ij)^2` (bit balance).
* **Optimiser**: `modgrad-tasks::nn` (manual backward, `matrixmultiply`
  GEMMs, `Param` + AdamW through `modgrad-device`), the stack the other
  `modgrad-tasks` models train with. The autograd tape crates are made for
  the typed-tensor / GPU path; for a 2-layer MLP with a fixed loss the manual
  backward is the simplest correct trainer and gradient-checks against finite
  differences (a test). AdamW lr 1e-3, 200 warmup steps then cosine to 0,
  weight decay 0.01, gradient clip 1.0, 6,000 steps, seed 0. Init: uniform
  `+-1/sqrt(fan_in)`.
* **Dev set use.** The dev games (500) are a store of their own: a proxy
  checks that the trained codes retrieve better than `sketch`'s on far and
  `near` cues of that store. If it does not, nothing is changed silently:
  any change to the settings above after the dev check is a deviation
  and goes in §12. The dev set never decides the verdict.
* Frozen, then used: encode the store's kept anchors once; no training on the
  store or on cues, and nothing is tuned on them.

### 11.3 Run and verdict

* Arms: `near-sub`, `sketch`, `learned`; B in {32, 128}; N in {10k, 100k};
  seed 0; 2,000 cues of each of `exact`, `near`, `far`, `novel`, `shuffled` per
  (N, B). `episodic` and `chunks` are not rerun (they lost in M3b).
  `episodes recall --decider near-sub|sketch|learned --budget B ...`.
* Primary: identity (mean of `white`, `black`) on `far` cues, learned minus
  `near-sub`, at the four (N, B) cells. Guard: identity on `near` cues, learned
  minus `near-sub`, at the same four cells.
* **YES** if the primary margin is >= +0.05 at all four cells and the guard
  margin is >= -0.05 at all four cells. **NO** otherwise. (One standard error
  of a cell is at most 0.011.) Reported besides: both margins for `sketch`;
  the learned-vs-`sketch` margin on `far`; `seen` AUROC (`near` and `far` vs
  `novel`, vs `shuffled`) and the mean-`seen` gap `exact` - `shuffled`; `next`,
  `result`; the share of games with a far ply; the mean distance of a far cue
  to each arm's own nearest kept anchor.
* **Prediction (before running)**: `learned` beats `near-sub` on `far` at B = 32
  (four trained codes against one board, and the training is aimed at exactly
  this) by more than 0.05, but the `near` guard fails at B = 128, where
  `near-sub` keeps four packed boards (0.93 / 0.87 on `near` in §10) and a
  64-bit code is coarser than the squares it keeps: it is the guard, not the
  far margin, that decides. About 30% YES.
* Cost estimate (CPU, 4 threads, nice 19): training about 30 minutes, the 12
  evaluation runs about 30 minutes in all; under the 4 hour limit.

## 12. RESULT M3c (2026-11-01)

Run as pre-registered in §11: arms `near-sub`, `sketch`, `learned`; B in {32, 128};
N in {10k, 100k}; seed 0; 2,000 cues of each of `exact`, `near`, `far`, `novel`,
`shuffled` per (N, B). The `exact`, `near`, `novel`, `shuffled` cues are the M3a/M3b
ones (the `near-sub` and `sketch` rows reproduce §10 to the digit, e.g. `near`
identity 0.645 / 0.621 at N = 10k, B = 32). One JSON line and one line per cue per
run are in `data/lichess/m3c/` (git-ignored); the encoder is
`data/lichess/m3c/encoder.bin`, its training log `train.log` / `train.json`. Code:
`modgrad-tasks::tasks::recall_encoder` (encoder, trainer, dev proxy; the loss
gradient is finite-difference checked in a test), `chess_recall` (`far_plies`,
`ChessRecall::cue_far`, `BoardCoder`, `SketchDecider::with_coder`),
`episodes recall --train-encoder OUT` and
`episodes recall --decider learned --encoder OUT --budget B ...`. No arm was over
budget (none VOID). Commands: see the end of this section.

### Verdict: YES

The §11.3 rule: `learned` beats `near-sub` on `far` identity by >= 0.05 at all four
(N, B) cells (+0.488, +0.364, +0.467, +0.322) and loses nothing on `near` (the
guard margins are +0.237, +0.029, +0.221, +0.022; the floor was -0.05). One standard
error of a cell is at most 0.011.

The prediction (about 30% YES; `learned` beats `near-sub` on `far` at B = 32, but
the `near` guard fails at B = 128, "it is the guard, not the far margin, that
decides") **half held**: the far margin at B = 32 was right, and was larger than I
expected (+0.47 to +0.49). The guard prediction was wrong: at B = 128 `learned`
does not lose to four packed boards on `near` cues, it edges them (0.955 vs 0.926
at 10k, 0.891 vs 0.870 at 100k), where `sketch`, the same code length with a random
projection, lost 0.105 and 0.188. The trained projection removes the loss that a
random 64-bit code had.

### What the arms are, as built

* **Encoder.** As §11.2, unchanged: `768 -> 512 (GELU) -> 64`, tanh, code = sign;
  **426,560 parameters** (1.7 MB of f32, a fixed cost, not counted in the per-game
  bytes, as `sketch`'s planes were not in §10). Trained 6,000 steps, batch 1,024
  pairs, AdamW lr 1e-3, 200 warmup, cosine, wd 0.01, clip 1.0, seed 0, tau 0.1;
  281 s on 4 CPU threads. InfoNCE fell 6.92 (chance, ln 1024 = 6.93) to 5.12;
  the loss stays high, probably because many opening-like positions occur in
  several games and the player positives are weak (not examined).
* **Training data.** 10,949 training games (plus 500 dev games not trained on),
  from the 11,449 filtered games after position 104,000 of the seed-0 order,
  2,838 distinct players, 59.9 positions a game (plies 10 .. plies-1). Checked in
  code, at run time: the seeded order reproduces the 100k store's games and its
  held-out games exactly (first 104,000), and no training game is a stored game,
  a held-out game or (hence) a cue game at either N. Pseudonymised with the 100k
  store's key. **Overlap of players:** 93% of the 100k store's games have both
  players in the training games, 99.7% at least one (4,634 store players, 2,714 of
  them in training). The 10k store has its own pseudonym key, so its players
  cannot be matched by name; its games are the first 10k of the 100k store's, so
  the figures carry over by game id.
* **Bytes.** `learned` and `sketch` store 8 B a code, `B / 8` anchors a game
  (4 and 16, evenly spaced), measured 31.7 / 88.3 B a game at N = 10k and 31.6 /
  88.0 at 100k (B = 128 holds every anchor of most games: about 11 exist).
  `near-sub` 32.0 / 126.6.
* **Far cue, as built (§11.1).** `far_plies` = plies q in [10, plies-1] with
  distance to the nearest of `near-sub`'s kept anchors in [15, 30]. The share of
  stored games with such a ply is **0.891 at B = 32** and **0.131 / 0.127 at B =
  128** (N = 10k / 100k): at B = 128 `near-sub`'s four anchors are about 14 plies
  apart, so a far ply exists only past the last kept anchor of a long game
  (a ply past the last kept anchor, 15 or more plies on). Far cues at B = 128 are therefore cues from long games (mean
  distance to `near-sub`'s nearest anchor 16.1 / 16.2, at B = 32 20.7 / 20.9); this
  is a different, harder-to-compare population from B = 32's, and from `near`'s.

### Primary measure and guard

Identity accuracy (mean of `white` and `black`; chance 0.125), `margin` an arm
minus `near-sub`.

| N | B | cue | near-sub | sketch | margin | learned | margin |
|---|---|---|---|---|---|---|---|
| 10,000 | 32 | far | 0.379 | 0.595 | +0.217 | 0.866 | +0.488 |
| 10,000 | 32 | near | 0.645 | 0.621 | -0.024 | 0.882 | +0.237 |
| 10,000 | 128 | far | 0.424 | 0.551 | +0.127 | 0.788 | +0.364 |
| 10,000 | 128 | near | 0.926 | 0.822 | -0.105 | 0.955 | +0.029 |
| 100,000 | 32 | far | 0.278 | 0.484 | +0.206 | 0.745 | +0.467 |
| 100,000 | 32 | near | 0.551 | 0.496 | -0.055 | 0.772 | +0.221 |
| 100,000 | 128 | far | 0.330 | 0.453 | +0.123 | 0.652 | +0.322 |
| 100,000 | 128 | near | 0.870 | 0.682 | -0.188 | 0.891 | +0.022 |


### Secondary measures

`gap` = mean `seen` p on `exact` minus on `shuffled`; AUROC(n)/AUROC(s) of the `seen` p of the kind against `novel` / `shuffled`. `own` = mean distance (plies) of a far cue to the arm's own nearest kept anchor of its game.

| N | B | system | far AUROC(n) | far AUROC(s) | near AUROC(n) | near AUROC(s) | gap | far next | far result | bytes/game | own | cues/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 10,000 | 32 | near-sub | 0.532 | 0.919 | 0.736 | 0.954 | 0.134 | 0.102 | 0.531 | 32.0 | 20.7 | 9763 |
| 10,000 | 32 | sketch | 0.552 | 0.937 | 0.641 | 0.952 | 0.533 | 0.102 | 0.598 | 31.7 | 4.8 | 7801 |
| 10,000 | 32 | learned | 0.777 | 0.920 | 0.816 | 0.940 | 0.349 | 0.090 | 0.710 | 31.7 | 4.8 | 6938 |
| 10,000 | 128 | near-sub | 0.791 | 0.960 | 0.898 | 0.981 | 0.494 | 0.130 | 0.470 | 126.6 | 16.1 | 6717 |
| 10,000 | 128 | sketch | 0.258 | 0.711 | 0.732 | 0.977 | 0.639 | 0.138 | 0.557 | 88.3 | 3.7 | 7195 |
| 10,000 | 128 | learned | 0.818 | 0.949 | 0.912 | 0.979 | 0.379 | 0.131 | 0.723 | 88.3 | 3.7 | 6105 |
| 100,000 | 32 | near-sub | 0.523 | 0.928 | 0.715 | 0.958 | 0.154 | 0.103 | 0.527 | 32.0 | 20.9 | 4549 |
| 100,000 | 32 | sketch | 0.534 | 0.939 | 0.612 | 0.954 | 0.448 | 0.083 | 0.572 | 31.6 | 4.6 | 3926 |
| 100,000 | 32 | learned | 0.705 | 0.902 | 0.750 | 0.926 | 0.236 | 0.087 | 0.649 | 31.6 | 4.6 | 3527 |
| 100,000 | 128 | near-sub | 0.768 | 0.962 | 0.868 | 0.979 | 0.491 | 0.146 | 0.474 | 126.6 | 16.2 | 1937 |
| 100,000 | 128 | sketch | 0.228 | 0.715 | 0.674 | 0.975 | 0.518 | 0.127 | 0.542 | 88.0 | 3.7 | 1807 |
| 100,000 | 128 | learned | 0.745 | 0.922 | 0.849 | 0.963 | 0.254 | 0.123 | 0.667 | 88.0 | 3.7 | 1690 |

Far cues: share of stored games that have a far ply, and mean distance to `near-sub`'s anchor.

| N | B | share of games | mean dist to near-sub anchor |
|---|---|---|---|
| 10,000 | 32 | 0.891 | 20.7 |
| 10,000 | 128 | 0.131 | 16.1 |
| 100,000 | 32 | 0.891 | 20.9 |
| 100,000 | 128 | 0.127 | 16.2 |

### Full tables (accuracy per question; `seen`: the share answered correctly at p > 0.5)

#### N = 10,000

B = 32

| system | cue | seen | white | black | day | hour | event | next | result | p | Brier | AUROC(n) | AUROC(s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| near-sub | exact | 0.113 | 0.638 | 0.632 | 0.178 | 0.335 | 0.511 | 0.151 | 0.599 | 0.137 | 0.830 | 0.731 | 0.953 |
|  | near | 0.072 | 0.646 | 0.644 | 0.184 | 0.332 | 0.496 | 0.081 | 0.612 | 0.120 | 0.823 | 0.736 | 0.954 |
|  | far | 0.001 | 0.384 | 0.373 | 0.096 | 0.265 | 0.427 | 0.102 | 0.531 | 0.011 | 0.979 | 0.532 | 0.919 |
|  | novel | 1.000 |  |  |  |  |  |  |  | 0.010 | 0.001 |  |  |
|  | shuffled | 1.000 |  |  |  |  |  |  |  | 0.002 | 0.000 |  |  |
| sketch | exact | 0.838 | 0.718 | 0.714 | 0.269 | 0.396 | 0.544 | 0.393 | 0.643 | 0.797 | 0.093 | 0.738 | 0.961 |
|  | near | 0.804 | 0.621 | 0.622 | 0.233 | 0.374 | 0.533 | 0.070 | 0.621 | 0.722 | 0.119 | 0.641 | 0.952 |
|  | far | 0.695 | 0.596 | 0.595 | 0.192 | 0.340 | 0.483 | 0.102 | 0.598 | 0.663 | 0.159 | 0.552 | 0.937 |
|  | novel | 0.329 |  |  |  |  |  |  |  | 0.629 | 0.440 |  |  |
|  | shuffled | 0.978 |  |  |  |  |  |  |  | 0.265 | 0.082 |  |  |
| learned | exact | 0.970 | 0.904 | 0.898 | 0.500 | 0.586 | 0.673 | 0.403 | 0.715 | 0.873 | 0.036 | 0.853 | 0.949 |
|  | near | 0.967 | 0.880 | 0.883 | 0.503 | 0.563 | 0.681 | 0.063 | 0.725 | 0.833 | 0.044 | 0.816 | 0.940 |
|  | far | 0.945 | 0.862 | 0.871 | 0.393 | 0.507 | 0.620 | 0.090 | 0.710 | 0.812 | 0.055 | 0.777 | 0.920 |
|  | novel | 0.193 |  |  |  |  |  |  |  | 0.667 | 0.463 |  |  |
|  | shuffled | 0.582 |  |  |  |  |  |  |  | 0.525 | 0.291 |  |  |

B = 128

| system | cue | seen | white | black | day | hour | event | next | result | p | Brier | AUROC(n) | AUROC(s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| near-sub | exact | 0.460 | 0.926 | 0.924 | 0.603 | 0.645 | 0.725 | 0.370 | 0.770 | 0.503 | 0.415 | 0.902 | 0.982 |
|  | near | 0.256 | 0.924 | 0.928 | 0.592 | 0.623 | 0.711 | 0.080 | 0.771 | 0.377 | 0.470 | 0.898 | 0.981 |
|  | far | 0.042 | 0.418 | 0.430 | 0.137 | 0.282 | 0.438 | 0.130 | 0.470 | 0.176 | 0.716 | 0.791 | 0.960 |
|  | novel | 0.995 |  |  |  |  |  |  |  | 0.046 | 0.014 |  |  |
|  | shuffled | 0.999 |  |  |  |  |  |  |  | 0.009 | 0.003 |  |  |
| sketch | exact | 0.980 | 0.973 | 0.974 | 0.528 | 0.606 | 0.698 | 0.768 | 0.758 | 0.964 | 0.010 | 0.972 | 0.993 |
|  | near | 0.932 | 0.822 | 0.822 | 0.487 | 0.572 | 0.671 | 0.074 | 0.742 | 0.812 | 0.058 | 0.732 | 0.977 |
|  | far | 0.367 | 0.552 | 0.549 | 0.245 | 0.401 | 0.483 | 0.138 | 0.557 | 0.483 | 0.316 | 0.258 | 0.711 |
|  | novel | 0.246 |  |  |  |  |  |  |  | 0.675 | 0.493 |  |  |
|  | shuffled | 0.952 |  |  |  |  |  |  |  | 0.326 | 0.119 |  |  |
| learned | exact | 1.000 | 0.993 | 0.994 | 0.778 | 0.797 | 0.843 | 0.787 | 0.873 | 0.977 | 0.001 | 0.993 | 0.998 |
|  | near | 0.998 | 0.956 | 0.955 | 0.765 | 0.809 | 0.847 | 0.064 | 0.871 | 0.910 | 0.014 | 0.912 | 0.979 |
|  | far | 0.998 | 0.788 | 0.788 | 0.460 | 0.552 | 0.636 | 0.131 | 0.723 | 0.863 | 0.028 | 0.818 | 0.949 |
|  | novel | 0.076 |  |  |  |  |  |  |  | 0.725 | 0.540 |  |  |
|  | shuffled | 0.338 |  |  |  |  |  |  |  | 0.598 | 0.372 |  |  |

#### N = 100,000

B = 32

| system | cue | seen | white | black | day | hour | event | next | result | p | Brier | AUROC(n) | AUROC(s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| near-sub | exact | 0.117 | 0.580 | 0.561 | 0.147 | 0.338 | 0.496 | 0.157 | 0.568 | 0.158 | 0.794 | 0.703 | 0.956 |
|  | near | 0.071 | 0.557 | 0.545 | 0.160 | 0.334 | 0.482 | 0.080 | 0.586 | 0.136 | 0.794 | 0.715 | 0.958 |
|  | far | 0.003 | 0.284 | 0.273 | 0.065 | 0.235 | 0.420 | 0.103 | 0.527 | 0.029 | 0.947 | 0.523 | 0.928 |
|  | novel | 0.999 |  |  |  |  |  |  |  | 0.026 | 0.004 |  |  |
|  | shuffled | 1.000 |  |  |  |  |  |  |  | 0.005 | 0.001 |  |  |
| sketch | exact | 0.892 | 0.608 | 0.605 | 0.172 | 0.348 | 0.480 | 0.371 | 0.608 | 0.832 | 0.063 | 0.712 | 0.955 |
|  | near | 0.892 | 0.505 | 0.487 | 0.143 | 0.332 | 0.446 | 0.078 | 0.591 | 0.782 | 0.075 | 0.612 | 0.954 |
|  | far | 0.841 | 0.480 | 0.488 | 0.134 | 0.295 | 0.436 | 0.083 | 0.572 | 0.741 | 0.097 | 0.534 | 0.939 |
|  | novel | 0.169 |  |  |  |  |  |  |  | 0.725 | 0.554 |  |  |
|  | shuffled | 0.897 |  |  |  |  |  |  |  | 0.384 | 0.161 |  |  |
| learned | exact | 0.999 | 0.811 | 0.803 | 0.355 | 0.474 | 0.612 | 0.383 | 0.695 | 0.904 | 0.018 | 0.805 | 0.937 |
|  | near | 0.999 | 0.773 | 0.771 | 0.335 | 0.462 | 0.595 | 0.076 | 0.659 | 0.875 | 0.023 | 0.750 | 0.926 |
|  | far | 0.997 | 0.748 | 0.742 | 0.262 | 0.415 | 0.568 | 0.087 | 0.649 | 0.861 | 0.028 | 0.705 | 0.902 |
|  | novel | 0.009 |  |  |  |  |  |  |  | 0.793 | 0.638 |  |  |
|  | shuffled | 0.113 |  |  |  |  |  |  |  | 0.668 | 0.457 |  |  |

B = 128

| system | cue | seen | white | black | day | hour | event | next | result | p | Brier | AUROC(n) | AUROC(s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| near-sub | exact | 0.462 | 0.889 | 0.884 | 0.489 | 0.571 | 0.681 | 0.356 | 0.751 | 0.504 | 0.410 | 0.869 | 0.980 |
|  | near | 0.268 | 0.873 | 0.867 | 0.473 | 0.564 | 0.661 | 0.092 | 0.740 | 0.394 | 0.444 | 0.868 | 0.979 |
|  | far | 0.131 | 0.334 | 0.326 | 0.106 | 0.267 | 0.432 | 0.146 | 0.474 | 0.245 | 0.629 | 0.768 | 0.962 |
|  | novel | 0.978 |  |  |  |  |  |  |  | 0.077 | 0.029 |  |  |
|  | shuffled | 0.997 |  |  |  |  |  |  |  | 0.013 | 0.005 |  |  |
| sketch | exact | 0.992 | 0.961 | 0.961 | 0.417 | 0.542 | 0.634 | 0.753 | 0.733 | 0.970 | 0.005 | 0.974 | 0.995 |
|  | near | 0.965 | 0.685 | 0.678 | 0.329 | 0.443 | 0.573 | 0.086 | 0.662 | 0.842 | 0.040 | 0.674 | 0.975 |
|  | far | 0.544 | 0.458 | 0.448 | 0.180 | 0.309 | 0.452 | 0.127 | 0.542 | 0.584 | 0.205 | 0.228 | 0.715 |
|  | novel | 0.099 |  |  |  |  |  |  |  | 0.762 | 0.603 |  |  |
|  | shuffled | 0.783 |  |  |  |  |  |  |  | 0.452 | 0.217 |  |  |
| learned | exact | 1.000 | 0.977 | 0.974 | 0.631 | 0.691 | 0.772 | 0.787 | 0.817 | 0.978 | 0.001 | 0.987 | 0.996 |
|  | near | 1.000 | 0.892 | 0.890 | 0.617 | 0.668 | 0.745 | 0.071 | 0.785 | 0.925 | 0.009 | 0.849 | 0.963 |
|  | far | 1.000 | 0.653 | 0.651 | 0.346 | 0.487 | 0.548 | 0.123 | 0.667 | 0.896 | 0.016 | 0.745 | 0.922 |
|  | novel | 0.001 |  |  |  |  |  |  |  | 0.829 | 0.694 |  |  |
|  | shuffled | 0.024 |  |  |  |  |  |  |  | 0.724 | 0.534 |  |  |


### Reading the result

* **Most of the far margin of `learned` over `near-sub` is not the encoder.**
  Far is defined against `near-sub`'s anchors (§11.1); `sketch` and `learned`
  keep 4 or 16 anchors, so a far cue is only 3.7 to 4.8 plies from their
  nearest anchor against 16 to 21 for `near-sub` (column `own`). `sketch` alone
  gains +0.12 to +0.22 on far for that reason. The effect of *training* is
  learned minus `sketch` (same anchors, same code length, same bytes): on far
  **+0.271 / +0.237 / +0.261 / +0.199** (N = 10k B = 32 / 128, 100k B = 32 / 128), and
  on near **+0.261 / +0.133 / +0.276 / +0.209**. That is the number the YES
  should be credited to; it is smaller than the registered margin but still
  well above 0.05 at every cell.
* **`learned` is a better similarity, not only a better key.** In M3b `sketch`'s
  `exact` identity (0.97 at B = 128) fell on `near` cues to 0.82 / 0.68; the
  trained code does not fall (0.955 / 0.891 on near).
* **The real-vs-shuffled gap did not grow.** The `exact` minus `shuffled` mean
  `seen` p of `learned` is 0.349 / 0.379 / 0.236 / 0.254, below `sketch`'s 0.533 /
  0.639 / 0.448 / 0.518 and, at B = 32, above `near-sub`'s 0.134 / 0.154 only; the
  AUROC of `near` against `shuffled` is 0.940 / 0.979 / 0.926 / 0.963, level with
  or a little below `near-sub`'s 0.954 / 0.981 / 0.958 / 0.979. The prediction in
  the note ("a grown code should show it") did not materialise: the trained code
  recalls the game of a real position better but does not separate real from
  shuffled positions better. (The `seen` squash is `sketch`'s, untuned.) On
  `novel` positions `learned` is better than `sketch` at telling stored from
  unseen for far cues (AUROC(n) 0.78 / 0.82 / 0.71 / 0.75 vs 0.55 / 0.26 / 0.53 /
  0.23) and for near cues at B = 32.
* **Not an artefact of player overlap, mostly.** The same-player positives
  teach the encoder about players that also occur in the stores (above). A
  post-hoc control, trained after seeing the verdict, same everything but
  same-game positives only (`--p-same-game 1.0`, no player information at
  all; encoder `data/lichess/m3c/encoder_gameonly.bin`, outputs in
  `data/lichess/m3c/gameonly/`): far identity 0.844 / 0.742 / 0.695 / 0.619 and
  near 0.864 / 0.945 / 0.731 / 0.868 (N = 10k B = 32 / 128, 100k B = 32 / 128), i.e.
  far margins over `near-sub` of +0.465 / +0.318 / +0.417 / +0.289 and near
  margins of +0.219 / +0.019 / +0.180 / -0.002. Players cost the verdict
  nothing, and are worth 0.02 to 0.05 of far identity: most of the gain is
  within-game structure. (This ablation is a diagnostic; it is not part
  of the registered verdict, and at 100k B = 128 its near margin of -0.002 would
  still pass the -0.05 guard.)
* `next` on far cues is chance-like for all arms (0.08 to 0.15, as in M3a/M3b,
  because the matched anchor's ply is not the cue's). `result` follows the
  identified game: 0.65 to 0.72 for `learned`, 0.47 to 0.60 for the others.

### Deviations from §11, and limits

* **Nothing registered was changed.** The encoder settings are those of §11.2;
  the dev set (500 games) was used as the §11.2 proxy only: before the full
  run, a 40-step and a 300-step smoke run were made to check the timing and that
  the loss moved (the dev proxy of the 40-step encoder was printed; nothing
  was changed after it). The trained encoder's dev proxy (top-1 game among 500
  dev games, B = 32 / 128) was `learned` far 0.90 / 0.91, near 0.93 / 0.98, against
  `near-sub` 0.32 / 0.63 and 0.65 / 0.96 and `sketch` 0.64 / 0.69 and 0.69 / 0.88.
* Unrequested extras, all after the verdict: the game-only control above, and
  a `--players-out` flag that writes the training players' pseudonyms (used
  for the overlap figures). Neither touches the registered arms.
* Far at B = 128 is a long-game population (13% of games) and its cues differ
  from B = 32's; margins are not comparable across B, only within a cell.
* Far is defined against `near-sub`'s anchors (§11.1), which favours the
  arms that keep more anchors; see the first point of "Reading the result".
* One training seed and one cue seed; one standard error of a cell is at most
  0.011, the registered margins are 0.32 to 0.49. The encoder's 1.7 MB is
  outside the per-game bytes. Training positions are from the same month and
  population as the stores (the same site and time, and a small pool of
  prolific players), as §11.2 stated.
* Speed (4 threads): `learned` 1,690 to 6,938 cues/s, like `sketch`; encoding
  the store at build takes seconds.

Commands (CPU only: `MODGRAD_BACKEND=cpu RAYON_NUM_THREADS=4 nice -n 19`):

```
episodes recall --pgn data/lichess/lichess_db_standard_rated_2013-01.pgn --train-encoder data/lichess/m3c/encoder.bin
for n in 10000 100000; for b in 32 128; for d in near-sub sketch learned:
  episodes recall --pgn <pgn> --n $n --cues 2000 --seed 0 --decider $d --budget $b \
      --encoder data/lichess/m3c/encoder.bin --out data/lichess/m3c
```


### 12.1 Addendum (2026-11-01, after the verdict): second training seed, and the squash

Both are diagnostics added after §12; the verdict stands.

* **Second training seed** (`--train-seed 1`; same training split, same stores
  and cues; `data/lichess/m3c/seed1/`). Far identity, seed 0 / seed 1:
  0.866 / 0.863 (N = 10k, B = 32), 0.788 / 0.774 (10k, 128), 0.745 / 0.732
  (100k, 32), 0.652 / 0.629 (100k, 128); near: 0.882 / 0.876, 0.955 / 0.954,
  0.772 / 0.766, 0.891 / 0.889. The seeds differ by at most 0.023, far
  margins over `near-sub` for seed 1 are +0.484, +0.350, +0.454, +0.299; the
  verdict is the same with either seed.
* **The squash does not hide a gap.** The `seen` AUROC is rank-based, so a
  better squash cannot change it; and the best possible threshold on the
  recorded `seen` p of far cues against shuffled cues scores `learned` 0.851 /
  0.875 / 0.818 / 0.848 against `near-sub`'s 0.880 / 0.907 / 0.883 / 0.909.
  `learned` is no better at telling real from shuffled positions (AUROC of
  `exact` against `shuffled` 0.949 / 0.998 / 0.937 / 0.996 vs 0.953 / 0.982 /
  0.956 / 0.980). It is better at far-vs-`novel` (best-threshold accuracy
  0.71 / 0.74 / 0.67 / 0.68 vs 0.53 / 0.73 / 0.52 / 0.71). The "no real-vs-
  shuffled gap" finding of §12 stands.

## 13. Pre-registration: M3d (the CTM as the key encoder)

Written after M3c (§12), before any M3d code or number. §12 shows that a trained
64-bit code beats designed ones. The project's question is whether the recurrent
CTM can be that encoder, so the memory key is the organism's own state. Nothing
here changes §11's cue sets, budgets, arms or training split.

* **Arm `ctm-key`**: the board goes in as the 64 squares, each a learned
  embedding of its piece code plus a learned square embedding (D1: a shared
  per-square embedding, not the 768 one-hot), summed over squares to the core's
  `d_obs`. A `CtmModel` core of size `s` (d_model 128) runs `K = 4` ticks;
  the tick-K feature (`d_feat` 128) goes through `Linear(128 -> 64)`, `tanh`,
  and the code is its sign: the same 64 bits, 8 B a code, `B / 8` anchors, Hamming
  top-5 vote and `seen` squash as `sketch` and `learned`.
* **Training**: the §11.2 loss, positive rule, masking, regularisers, optimiser
  and training split, unchanged. Batch and steps are set by cost: a speed
  measurement comes first and the budget is at most 2 hours of CPU; the number
  of training pairs seen is reported against `learned`'s 6.1M (6,000 x 1,024).
  If fewer, a `learned` encoder trained on the same number of pairs is added as
  the matched control (a deviation to be recorded either way).
* **Cells and measures**: those of §11.3 (B in {32, 128}, N in {10k, 100k}, seed 0,
  2,000 cues per kind), arms `near-sub`, `sketch`, `learned`, `ctm-key`.
  Also: the code read at tick 1 instead of tick K, same weights (do extra ticks
  help `far`?).
* **Claim (non-inferiority, then ticks)**: **YES** if `ctm-key` is within 0.05 of
  `learned` (or of the matched-pairs `learned`) on `far` identity, i.e. margin
  >= -0.05, at all four cells, and beats `sketch` by >= 0.05 on `far` at all
  four. A second, separate claim: the tick-K code beats the tick-1 code by >= 0.03
  on `far` at all four cells. **NO** otherwise, each claim reported on its own.
* **Prediction (before running)**: the first claim about 45% YES (a CTM with a
  flat token input is weak at spatial board structure, M-cmp: 2.7% against the
  spatial S2 on mazes); the second about 35% (the extra ticks add little to a
  contrastive code that only needs persistent structure).
* **Needs**: a contrastive step on `CtmModel` (forward with cache, loss on the
  tick-K feature, `ctm_backward_typed_batched`, the AdamW step over `core_pairs`).
  `loss_and_grads` is task-loss only, and `core_pairs` and the optimiser are
  private to `ctm_core.rs`, which other work is editing. It is not started until
  that file is free or a hook (`loss_and_grads` over a caller-supplied
  `d_feat`) is agreed.

## 14. RESULT M3d (2026-11-01)

Run as pre-registered in §13: arm `ctm-key` against `near-sub`, `sketch` and the
MLP `learned` of §12 (all numbers for those are §10 / §12's), B in {32, 128}, N in
{10k, 100k}, seed 0, the same 2,000 cues per kind. Outputs are in
`data/lichess/m3c/ctm/` (tick 4) and `ctm_t1/` (tick 1); the encoder is
`data/lichess/m3c/ctm_key.bin`. Code: `modgrad-tasks::tasks::recall_ctm`
(`CtmKey`), `episodes recall --train-encoder OUT --ctm 1 --batch 1024` and
`--decider ctm-key --encoder OUT [--read-tick T]`. No arm was over budget.

### What it is, as built, and where it departs from §13

* **Model**: `FlatEncoder` (one learned embedding per (square, piece code) pair,
  64 x 13 table, summed to `d_obs` 128), the `s` CTM core (d_model 128, d_input 64,
  memory 8, synapse depth 2), K = 4 ticks, `Linear(128 -> 64)`, tanh, sign. **200,144
  parameters** (the MLP encoder has 426,560). Codes: 8 B, `B / 8` anchors, as `learned`.
* **Training**: the §11.2 recipe through shared code (`contrastive_loss`,
  `sample_pairs`): 6,000 steps x 1,024 pairs = 6.14M pairs, the same as `learned`,
  so no matched-pairs control is needed. Final InfoNCE 5.38 (MLP 5.12). 1,490 s
  on 4 CPU threads (MLP 281 s); the optimiser step is a copy of `CtmModel`'s, since
  that one is private to `ctm_core.rs`.
* **Departure from §13**: the registered input ("a learned embedding of the piece
  code plus a learned square embedding, summed") would be permutation-invariant
  over squares and cannot say where a piece is, so I used the workspace's
  `FlatEncoder` instead, a per-(square, piece) embedding (a linear map of a
  64 x 13 one-hot, as the other CTM tasks use). That is the D1 encoder in
  practice, but it is not what §13 spelled out.

### Verdict

* **Claim 1 (within 0.05 of `learned` on `far`, and beats `sketch` by >= 0.05): NO.**
  `ctm-key` is below `learned` on far identity by 0.075 / 0.104 / 0.106 / 0.122
  (floor -0.05). It does beat `sketch` by +0.196 / +0.133 / +0.155 / +0.077, so
  the second half holds and the first fails at all four cells.
* **Claim 2 (tick-4 code beats tick-1 code by >= 0.03 on `far`): YES, but see the
  caveat.** The margins are +0.407 / +0.363 / +0.375 / +0.307.

Prediction: claim 1 about 45% YES (wrong: NO); claim 2 about 35% YES (YES, but not
for the reason it asked).

| N | B | cue | near-sub | sketch | learned (MLP) | ctm-key tick 4 | margin vs MLP | ctm-key tick 1 |
|---|---|---|---|---|---|---|---|---|
| 10,000 | 32 | far | 0.379 | 0.595 | 0.866 | 0.791 | -0.075 | 0.384 |
| 10,000 | 32 | near | 0.645 | 0.621 | 0.882 | 0.830 | -0.052 | 0.420 |
| 10,000 | 128 | far | 0.424 | 0.551 | 0.788 | 0.684 | -0.104 | 0.321 |
| 10,000 | 128 | near | 0.926 | 0.822 | 0.955 | 0.928 | -0.027 | 0.515 |
| 100,000 | 32 | far | 0.278 | 0.484 | 0.745 | 0.639 | -0.106 | 0.264 |
| 100,000 | 32 | near | 0.551 | 0.496 | 0.772 | 0.673 | -0.099 | 0.280 |
| 100,000 | 128 | far | 0.330 | 0.453 | 0.652 | 0.530 | -0.122 | 0.223 |
| 100,000 | 128 | near | 0.870 | 0.682 | 0.891 | 0.823 | -0.068 | 0.321 |

Identity accuracy (mean of `white`, `black`). The CTM key still beats `near-sub` on
far at every cell (+0.412 / +0.260 / +0.361 / +0.200), and on near at three of four
cells (+0.185 / +0.002 / +0.122 / -0.047), so as a memory key it is a clear
improvement over designed codes, just a weaker one than the MLP.

### Reading it

* **The CTM is a worse key than the MLP here, by 0.08 to 0.12 on far at equal
  training pairs**, with half the parameters and five times the training time. It
  also trained slower (InfoNCE 5.38 vs 5.12). I did not test whether more steps or a
  bigger core close the gap; the comparison is at the registered, matched budget.
* **The tick-1 vs tick-4 comparison does not show that thinking helps.** The code
  head was trained on the tick-4 feature only, so reading tick 1 through it asks a
  head to decode features from a different point of the trajectory; it collapses
  to near `near-sub` level (0.22 to 0.38 on far). All it shows is that the code
  lives at the last tick. A fair test needs a head trained at each tick, or a loss
  on all ticks; not done.
* **Real vs shuffled is worse than the MLP's**: mean-`seen` gap 0.162 / 0.173 /
  0.084 / 0.097, and AUROC of `near` against `shuffled` 0.873 / 0.931 / 0.826 /
  0.892 (MLP 0.940 / 0.979 / 0.926 / 0.963, `near-sub` 0.954 / 0.981 / 0.958 /
  0.979). So the Carlsen-style shuffled-position signature is still absent.
* `result` on far follows the identified game: 0.59 to 0.65 (MLP 0.65 to 0.72).
* Limits: one training seed, one cue seed, one CTM size and tick count; the encoder
  is the flat-token one that lost to the spatial S2 on mazes (M-cmp), so this
  says little about a CTM with a spatial encoder. Dev proxy (500 games, top-1,
  B = 32 / 128): the CTM key scored far 0.84 / 0.86, near 0.89 / 0.95.
