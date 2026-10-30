//! C29: can writing bind two lines, in a world where only binding works?
//!
//! C28 wrote an episodic store from the brain's own ticks and found the
//! written store beat the raw rows, but carried state (seq) and copying
//! earlier entries (ctx) never beat writing each line alone (iso): on C25's
//! real lines the question shares meaning with the hop-2 line, so a
//! one-tick reader needs no binding. Here C27's world: the hop-2 line
//! shares no token with the question and is reached only through the
//! hop-1 line's name. C27: a one-tick reader over the raw lines is at
//! chance (9.7; 1/12 = 8.3).
//!
//! World and episodes are C27's (d 128, 12 lines of [name, attr, attr,
//! filler], each name in 2 lines, lines shuffled; question = [qword, the
//! hop-1 line's 2 attributes]; one question per episode, every step a
//! fresh episode, 512 held-out test questions). A writer brain (C28's
//! write, `Brain::chunk`, 4 slot rows per line, 2 ticks) writes the
//! episode's 12 lines in their order before the question; the reader (C27's
//! brain, one tick, loss on hop 2) reads [question; entries]. Stores
//! (C29_STORE): raw (the line rows), iso (each line alone), seq (writer
//! state carried in order), ctx (the writer's percept is [line; entries
//! already written], state fresh per line). Only seq and ctx can bind, and
//! only when the hop-1 line comes first (~50%): then the hop-2 line's
//! entry can take in the hop-1 line's attributes, which the question asks
//! for.
//!
//! PRE-REGISTERED C29 (2026-10-30, before running): seeds 0 and 1, 20000
//! steps, K1 reader hop 2 @1 on the 512, two-seed means, split by order
//! (hop 1 first / hop 2 first).
//! - CONTROL HOLDS if raw and iso hop 2 ≤ 12 on both orders.
//! - WRITING BINDS if ctx (or seq) hop 2 on hop-1-first ≥ 25 and ≥ iso's +
//!   15, while on hop-2-first it stays ≤ 15.
//! - Predictions: raw ≈ iso ≈ 9 (YES); ctx hop-1-first ≈ 20 (NO; the
//!   hop-1 entry holds the same attributes, a tie as C27c found); seq ≈ 10.
//!
//! RESULT C29 (2026-10-30; benchmarks/c29_synth_write/result_*; bkk07):
//! CONTROL HOLDS YES, WRITING BINDS NO. Hop 2 @1, hop-1-first / hop-2-first,
//! seeds 0 / 1 → mean (chance 8.3):
//!   raw 13.3 / 9.5 → 11.4 | 8.9 / 7.3 → 8.1;  iso 9.1 / 8.3 → 8.7 | 9.3 /
//!   7.3 → 8.3;  seq 9.5 / 8.0 → 8.8 | 9.3 / 7.7 → 8.5;  ctx 8.3 / 4.9 →
//!   6.6 | 6.9 / 6.5 → 6.7.
//!   Train loss 2.487–2.493 for every store at 20000 steps: ln 12 = 2.485,
//!   so the reader never moved off chance.
//! No store binds, and nothing was learned at all: the reader's hop-2 loss
//! gives the writer a gradient toward binding only once the hop-2 entry
//! already holds something the question matches, and before that every
//! entry is equally wrong. C27 hit the same wall from the read side. My
//! prediction for ctx (20) was high; the verdict right.
//!
//! PRE-REGISTERED C29b (2026-10-30, before running): give the writer its
//! own signal. ctx, and while writing a line whose name partner was
//! written earlier, slot 0 of the writer's pointer over [line; earlier
//! entries] gets a cross-entropy toward that partner's entry, weight
//! C29_AUX ∈ {0.3, 1, 3} (0 is C29's ctx, bit-identical). The other slots
//! stay free. If slot 0 learns it, the hop-2 line's entry carries the
//! hop-1 line's attributes, which the question asks for. No questions in
//! the link loss; the name labels come from the generator. Seeds 0 and 1,
//! 20000 steps, two-seed means. Smoke (aux 1, 3000 steps): link loss 2.11
//! → 1.98, slot 0 on the partner 16.5% of 768 test lines.
//! - LINK LEARNED if slot 0 is on the earlier partner ≥ 60% at aux 1.
//! - BINDING PAYS if at some aux the K1 reader's hop 2 on hop-1-first ≥ 25
//!   and ≥ iso's (8.7) + 15, while hop-2-first stays ≤ 15. Uninformative if
//!   LINK LEARNED fails at every aux.
//! - Predictions: link ≈ 70 at aux 1 (YES); hop-1-first ≈ 20 (NO: the
//!   reader must also learn to use slot 0, and the hop-1 entry holds the
//!   same attributes, a tie).
//!
//! DIAGNOSIS C29b (2026-10-30; local CPU, link only = C29_MAIN=0, 64-test
//! eval = 384 link lines, seed 0 unless said): bkk07's aux 1 / 0.3 runs sat
//! at `loss 2.488 link 1.943` from step 7000 to 10000. Not a wiring bug: the
//! link gradient reaches the writer (per-step |grad| ptr.k ~12, ptr.q.w ~4,
//! out.w ~16), and on 4 fixed episodes (C29_FIXED=4) link-only fits 1.64 →
//! 0.02, slot 0 on the partner 24/24. On fresh episodes it learns one
//! thing, to leave its own line: the partner sits at position i with
//! P ∝ i, so chance over the earlier entries only is Σ i·ln i / 66 = 1.946,
//! top 1/6 = 16.7; the runs' 1.943 and the smoke's 16.5% are that floor
//! (new eval line: slot 0's share on its own line, and its top among the
//! earlier entries, chance 16.7). Matched 1200 steps, lr 1e-3, link only:
//! - as C29b: link 1.955, own line 0.0, top among earlier 16.1 (chance).
//! - candidates the earlier lines' raw rows (C29_DIAG_RAWCTX): 15.6.
//! - C29_RQ (below), raw rows: 91.4 (link 1.20).
//! - C29_RQ, the real entries: 39.3 (link 1.91); seed 1 24.0; at lr 3e-4
//!   22.4.
//! So two gaps. (1) The slot queries come from the core's sync only, and
//! nothing reaches them that says which line is being written: C27's dead
//! path (a fed read reaches the pointer only through the core), now at
//! write time; with raw rows the queries alone take 15.6 to 91.4. (2) The
//! entries are temperature-1 blends, so a partner's entry holds its name
//! diluted, and the keys match less well (91.4 raw vs 39.3 written). Tried
//! and dropped (600–1200 steps, all ≤ 22.7): lr 1e-3 alone; a fixed marker
//! vector on the line's rows; slot 1 trained onto its own line; writer
//! pointer temperature 0.3.
//!
//! RESULT C29b (2026-10-30; logs only, no eval; bkk07): LINK LEARNED NO,
//! BINDING PAYS uninformative. Stopped early by the lead once the diagnosis
//! above showed the floor, to free CPU (bkk07 had reached 85 °C): aux 1
//! seed 0 at step 14000 `loss 2.489 link 1.947`, seed 1 at 13000 `2.488 /
//! 1.936`, aux 0.3 seed 0 at 11000 `2.487 / 1.947`; aux 0.3 seed 1 and
//! aux 3 never started. Every run sat at the self-excluded floor (1.946)
//! and the reader at ln 12 from step ~2000 on. My prediction (link ≈ 70)
//! was wrong: the writer could not tell which line it was writing.
//!
//! PRE-REGISTERED C29c (2026-10-30, reviewed by the lead, before running;
//! C29b still running, at the floor above): C29b plus C29_RQ=1, the
//! writer's uniform read of the line it is writing (`Brain::read_with` on
//! the line's rows) added straight into its slot queries through
//! `read_query` (`Brain::chunk_out_keyed`, C27b's path at write time; zero
//! effect with C29_RQ unset, so C29b reproduces). ctx, aux 1, lr 3e-4
//! (C29's, so the key path is the only change), 20000 steps, seeds 0–3;
//! a bar HOLDS only if its four-seed mean clears it and ≥ 3 of 4 seeds do.
//! Also a link-only arm (C29_MAIN=0), seeds 0 and 1, as the writer's
//! ceiling (reported, no bar).
//! - LINK LEARNED as C29b: slot 0's top (over all candidates, its own line
//!   included) on the partner ≥ 60% at aux 1. Reported beside it, not a
//!   criterion: top among earlier entries (chance 16.7) and own-line share.
//! - BINDING PAYS as C29b (hop 2 on hop-1-first ≥ 25 and ≥ iso + 15,
//!   hop-2-first ≤ 15).
//! - Predictions: link-only ≈ 60, with the reader's loss ≈ 45 (NO, gap 2);
//!   binding NO.
//!
//! RESULT C29c (2026-10-30; result_c29c_*; bkk07): LINK LEARNED YES,
//! BINDING PAYS NO. aux 1, seeds 0 / 1 / 2 / 3:
//!   slot 0 top on the partner: 98.7 / 99.0 / 98.1 / 98.7 → 98.6, 4/4 ≥ 60
//!     (own-line share 0.1–0.2; top among earlier 98.1–99.1, chance 16.7).
//!   Link-only ceiling (no reader loss), seeds 0 / 1: 98.9 / 99.0.
//!   Reader, hop 2 @1 on hop-1-first: 10.2 / 7.2 / 12.1 / 8.0 → 9.4 (bar
//!     ≥ 25 and ≥ iso + 15), hop-2-first 6.5 / 7.7 / 6.5 / 6.5; all 7.2–9.4,
//!     chance 8.3. Reader loss 2.488 = ln 12 from step 1000 to 20000.
//! Keyed by the line it writes, the writer binds: slot 0 of nearly every
//! entry now points at the earlier line sharing its name, as fast with the
//! reader's loss as without. The store holds the link and the reader
//! still learns nothing: the bottleneck in C27's world is the reader (C29a:
//! every store at chance, iso included), not the write. My predictions:
//! link ≈ 45 with the reader's loss (it is 98.6), binding NO (right).
//!
//! DIAGNOSIS C29d (2026-10-30; local CPU, seed 0, 256 test questions, runs
//! of 1500–12000 steps, each ≤ 3 min). Two causes, one per hypothesis.
//! (1) The reader. C29's reader is C27's K1 op for op (same config, feed
//! projection, 2 question ticks, lr, one tick, loss on hop 2 only), and C27
//! recorded K1 at ln 12 (ONE TICK CAN'T): raw at chance is that control,
//! not a broken reader. Nothing in a hop-2-only loss at one tick rewards
//! matching the question: the entry that matches (hop 1) is always wrong,
//! so the pointer is pushed off it (raw top=hop1 3.1 at 200 steps, 5.5 at
//! 2000; C29a's 7.2–8.6 at 20000, chance 8.3). With a hop-1 loss on its tick (C29_READER_H1=1, C29_READER_H2=0,
//! no hop 2) the same reader learns: raw hop 1 @1 87.5 at 4000 steps (loss
//! 2.17 at 2000, 1.12 at 4000; C27's H1 arm run here: 2.17, 1.15, 81.2), iso
//! 71.1 at 3500 (1.59 at 3000): written iso entries keep the attributes.
//! Both losses on one tick fight (hop-1 loss 2.49 at 2000 vs 2.17 alone).
//! On two fed ticks (tick 1 hop 1, tick 2 hop 2; C27's CHAIN with
//! C29_READER_K=2, C29_READER_RQ=1) raw at 12000 steps: tick 1 hop 1 93.0
//! fed its own soft read, hop 2 9.0 (C27b's CHAIN+RQ own, at chance); fed
//! tick 1's hard top (C29_READER_FEED=hard, C27c's CHAINH): tick 1 94.9,
//! hop 2 12.9 and climbing (loss 2.21), top = fed 68.4, hop 2 with the fed
//! line left out 49.2 (C27c's tie).
//! (2) The ctx entries. Same hop-1-only reader on ctx at 3000 steps: hop 1
//! 43.4 (loss 2.27) for C29a's ctx writer, 16.4 (2.47, flat) for C29c's
//! keyed writer with the link (C29_RQ=1, C29_AUX=1), vs iso 71.1. New eval
//! line (any C29d switch on), 1500 steps: an episode's entries' mean
//! pairwise cosine raw 0.024, iso 0.035, ctx 0.840, keyed ctx 0.885; an
//! entry's cosine with its own line minus with the others raw 0.976, iso
//! 0.371, ctx 0.078, keyed ctx 0.047. A ctx entry reads at temperature 1
//! over [line; every earlier entry], each itself such a blend, so the
//! store collapses to near one vector: the entry that carries the link no
//! longer carries its line, and no reader can find hop 1 in it. With the
//! full reader fix on keyed ctx (2500 steps) tick 1's hop-1 loss sits at
//! 2.488, hop 1 9.0; iso the same 2500 steps 30.1 (loss 2.25, falling).
//! So: the reader needs a hop-1 signal and a second, fed tick to learn at
//! all (hypothesis 1, raw and iso); and ctx's written entries erase the
//! line identity the reader must match (hypothesis 2, ctx only), so binding
//! can't pay through them as written. The second is a writer change (e.g.
//! an entry keeps its line's rows beside its slots; DIAGNOSIS C29b's
//! raw-row candidates with C29_RQ gave the link 91.4) and is not in C29d.
//!
//! PRE-REGISTERED C29d (2026-10-30; reviewed by the lead, before running): the
//! reader fix, C27's CHAINH recipe over the store: C29_READER_K=2 (two
//! ticks over [question; entries], the loop closed), C29_READER_H1=1 (tick
//! 1's loss on hop 1, tick 2's on hop 2, equal weight), C29_READER_RQ=1
//! (the fed read into tick 2's pointer query), C29_READER_FEED=hard (tick 2
//! fed tick 1's top entry, read uniformly, from a one-tick pass with the
//! current weights; no gold anywhere). All default off: C29a–c reproduce
//! bit-identically (score dumps compared). Arms: ctx = C29c's keyed writer
//! with the link (C29_STORE=ctx C29_RQ=1 C29_AUX=1) + the fix; iso + the
//! fix; raw + the fix. 20000 steps, lr 3e-4, seeds 0–3, 512 test
//! questions; a bar holds only if its four-seed mean clears it and ≥ 3 of
//! 4 seeds do. Reported, no bar: tick 1 hop 1 per store, top = fed, hop 2
//! excl fed, entries' cosines, the write link.
//! - READER LEARNS if raw tick 1 hop 1 @1 ≥ 50.
//! - BINDING PAYS (as C29b) if ctx tick 2 hop 2 @1 on hop-1-first ≥ 25 and
//!   ≥ iso's + 15, while on hop-2-first it stays ≤ 15. Caveat: a fed
//!   two-tick reader can reach hop 2 by the name alone in any store (C27's
//!   mechanism on raw lines, both orders), so "≥ iso + 15" is the clause
//!   that isolates binding; hop-2-first ≤ 15 may fail in every store for
//!   that reason and then says nothing about binding.
//! - Predictions: READER LEARNS YES (raw ≈ 97, iso ≈ 93); ctx tick 1 hop 1
//!   ≈ 15 (collapsed entries); hop 2 on hop-1-first raw ≈ 20, iso ≈ 18, ctx
//!   ≈ 9; BINDING PAYS NO, by cause (2). How this fails: here the writer
//!   gets a hop-1 gradient through the reader for the first time and may
//!   learn over 20000 steps to keep its line (the cosines above are at
//!   1500 steps only); the reported entry cosines say which.
//! - Run (per arm, seed s): C29_SEED=s C29_STEPS=20000 C29_READER_K=2
//!   C29_READER_H1=1 C29_READER_RQ=1 C29_READER_FEED=hard plus
//!   C29_STORE=raw | C29_STORE=iso | C29_STORE=ctx C29_RQ=1 C29_AUX=1.
//!   Local: ~0.013 s/step raw, ~0.06 iso / ctx.
//!
//! RESULT C29d (2026-10-30; result_c29d_*; bkk07): READER LEARNS YES,
//! BINDING PAYS NO. Seeds 0 / 1 / 2 / 3.
//!   Raw tick-1 hop 1: 96.5 / 96.9 / 93.8 / 96.7 → 96.0 (bar 50), 4/4; iso
//!     92.8 / 93.8 / 92.2 / 87.3; ctx 82.2 / 88.3 / 89.8 / 61.3.
//!   Hop 2 @1, hop-1-first: ctx 25.0 / 39.8 / 29.9 / 18.2 → 28.2; iso 23.9
//!     / 14.0 / 25.4 / 21.2 → 21.1; ctx − iso +1.1 / +25.8 / +4.5 / −3.0 →
//!     +7.1 (bar +15), 1/4. Hop-2-first: ctx 27.8 / 27.0 / 33.1 / 10.1
//!     (bar ≤ 15, 1/4). Raw (name route only) 25.0 / 26.1 / 26.9 / 25.4.
//!   Hop 2 all: raw 25.1, iso 19.9, ctx 26.4 (chance 8.3). The fed entry
//!     stays top at tick 2 on 57–72% (raw), 25–47% (iso), 36–63% (ctx);
//!     with it masked hop 2 is raw 76–82, iso 23–47, ctx 29–83.
//!   ctx entries: cosine 0.877 / 0.539 / 0.550 / 0.703 (C29c's ≈ 0.885 at
//!     1500 steps): the reader's hop-1 gradient partly un-collapses them.
//!     Link 98.0–98.8, 4/4.
//! The two-tick reader with a hop-1 loss learns C27's world over written
//! stores: hop 1 at tick 1 on every store, hop 2 at 3× chance. Binding
//! does not pay: ctx gains on both orders alike (the name route), and the
//! bound store beats iso by +15 on one seed only. What holds hop 2 down is
//! the reader returning to the entry it was fed (top = fed 36–72%); with
//! that entry masked, raw reaches ~80. That is C27c's tie and what C27d's
//! inhibition of return was built for. My predictions: READER LEARNS YES
//! (right; raw 96, I said 97), ctx tick 1 ≈ 15 (it is 80: the writer
//! un-collapsed under the reader's gradient, as the draft allowed),
//! BINDING PAYS NO (right).
//!
//! DIAGNOSIS C29e (2026-10-30; local CPU, seed 0, 256 test questions, C29d's
//! reader recipe throughout: C29_READER_K=2 C29_READER_H1=1
//! C29_READER_RQ=1 C29_READER_FEED=hard; ctx arms C29_RQ=1 C29_AUX=1).
//! Goal: entries that stay their own line while carrying the link. New
//! switches, all default off (C29a–d's dumps compared byte for byte):
//! C29_KEEP=line (entry = the line's raw rows, then the write's slot 0 as a
//! fifth row, the link slot), C29_KEEP=slot0 (entry = the write's slot 0,
//! then slots 1.. of a second write of the line alone, same weights),
//! C29_CTX=raw (the writer's candidates are the earlier lines' raw rows,
//! not their entries; = C29_DIAG_RAWCTX), C29_POOL=1 (below). C29_KEEP with
//! C29_STORE=iso is the shape-matched control: the same entry, slot 0
//! written from the line alone (no link). New eval lines: the entries'
//! line rows only (mean row: pairwise cosine, own line − others), the link
//! slot against the lines' attribute rows (partner − others, own − others;
//! the name row is left out, partners share it), slot 0's share on each of
//! the partner's rows, and at k ≥ 2 the last tick's top on the fed entry's
//! partner and its attention on the fed entry's link row.
//! 1500 steps (pairwise cos of whole entries; link = slot 0's top on the
//! earlier partner; tick 1 hop 1 @1):
//!   keyed ctx (C29d's arm)  0.864  link 22.2  tick 1 12.1
//!   ctx + C29_CTX=raw (b)   0.574  link 19.3  tick 1  9.8
//!   KEEP=slot0              0.365  link 33.6  tick 1 11.7
//!   KEEP=slot0 + raw (c)    0.068  link 18.9  tick 1 10.5
//!   KEEP=line + raw (c)     0.039  link 18.2  tick 1 15.6
//!   KEEP=line (a)           0.045  link 45.2  tick 1 13.3
//!   iso 0.020 (tick 1 12.9); iso KEEP=line 0.024 (tick 1 18.0).
//! (b) alone doesn't stop the collapse (0.574), likely because the writer's
//! shared readout makes every slot alike even without compounding. slot0 shares weights
//! between its two writes and its line-alone slots drift together too
//! (their mean rows 0.339). line keeps the line as data, so its identity
//! can't be written away (line rows 0.024, own − others 0.976 = raw's), and
//! its link learns fastest (raw candidates slow it: 18.2). So (a), line.
//! At 3500 steps KEEP=line: link 78.8 (loss 0.725), tick 1 hop 1 34.4 vs
//! its control 57.0; whole-entry cos 0.103. But the link slot carries the
//! partner's name, not its attributes: partner − others on attribute rows
//! 0.022, and slot 0's share on the partner's rows (link only, 2500 steps)
//! name 15.4 / attr 0.4 / attr 0.5 / filler 0.3 / its link row 26.0. The
//! keys match on the name, so the temperature-1 blend takes the name row,
//! which every partner holds already: as written the link adds nothing a
//! reader's hop 2 could use beyond C27's name route.
//! C29_POOL=1: slot 0 keeps its per-row pointer weights (the link loss is
//! the same), but takes from each candidate its mean row at the
//! candidate's total weight (slot 0 + a0·(Bx − x), B block averaging over
//! the candidates' spans). 3500 steps, KEEP=line + POOL vs its control (iso
//! KEEP=line POOL): whole-entry cos 0.038 / 0.025; link slot partner −
//! others 0.300 (partner earlier; −0.017 later) / 0.000; tick 1 hop 1 50.0
//! / 49.6 (iso 57.0); link 44.5 (loss 2.08 → 1.16 over 500–3500, unpooled
//! 0.725; own-line share 38.8). Pooling itself slows the link: link only
//! (no reader), 2500 steps, pooled 42.3 with own-line share 33.0 vs
//! unpooled 67.6 / 25.9; the reader adds a little on top. At 3500 no arm's hop 2 is off chance (5.9–9.8)
//! and no reader uses the link slot yet: top = fed's partner 7.8–9.8,
//! attention on the fed entry's link row 0.017–0.026 (uniform 0.016). Hop
//! 2 needs ≥ 12000 steps here (C29d's raw: 12.9 at 12000), so BINDING
//! PAYS can only be read off the full runs.
//!
//! PRE-REGISTERED C29e (2026-10-30, reviewed by the lead, before running):
//! C29d's reader recipe over kept, pooled entries. Arms: ctx = C29_STORE=ctx
//! C29_RQ=1 C29_AUX=1 C29_KEEP=line C29_POOL=1; control = C29_STORE=iso
//! C29_RQ=1 C29_KEEP=line C29_POOL=1 (same entry shape, slot 0 without the
//! earlier entries: binds nothing); reported beside them, no bar: plain iso
//! and raw under the same reader (C29d's arms; raw is the name-route
//! ceiling). 20000 steps, lr 3e-4, seeds 0–3, 512 test questions; a bar
//! holds only if its four-seed mean clears it and ≥ 3 of 4 seeds do.
//! - ENTRIES DISTINCT if ctx's mean pairwise cosine of whole entries ≤ 0.15
//!   (C29d's keyed ctx 0.885, iso 0.035) and its line rows' own − others ≥
//!   0.9 (raw's 0.976; by construction, a sanity check).
//! - LINK LEARNED if slot 0's top on the earlier partner ≥ 60 (as C29c).
//!   Reported: partner − others on attribute rows (the link carries the
//!   partner's attributes, not only its name), own-line share. BINDING
//!   PAYS is uninformative if LINK LEARNED fails (as C29b). Also run, no
//!   bar (decided before running, not on the result): the same ctx arm at
//!   C29_AUX=3, seeds 0–1, its link and hop 2 reported (the pooled link was
//!   44.5 at 3500 steps, its loss flattening).
//! - BINDING PAYS (as C29b/d) if ctx tick 2 hop 2 @1 on hop-1-first ≥ 25
//!   and ≥ the control's + 15, while on hop-2-first it stays ≤ 15. The
//!   control (not plain iso) isolates binding: both hold the raw rows and
//!   so C27's name route to hop 2 in either order (C29d's caveat), only ctx
//!   holds the link. Hop-2-first ≤ 15 may fail in both for that reason.
//!   And with KEEP=line, on hop-2-first the hop-1 entry is written second,
//!   so its pooled link slot holds hop 2's mean row: a ctx hop-2-first
//!   above the control's is the link read from the hop-1 entry, and is
//!   reported as that, not as the clause failing.
//!   Reported: top = fed's partner and attention on the fed entry's link
//!   row (does a reader on the hop-1 entry use its link?), tick 1 hop 1.
//! - Predictions: ENTRIES DISTINCT YES (≈ 0.05); LINK LEARNED YES but close
//!   (≈ 70; the pooled link learns slower, 44.5 at 3500, and the reader's
//!   hop-1 loss pulls the link slot toward its own line); tick 1 hop 1 ≈ 90
//!   for both; BINDING PAYS NO: ctx hop-1-first ≈ 22, control ≈ 15, hop-2
//!   -first ≈ 15 both. How it fails (for me): the hop-2 entry's link slot
//!   now holds the hop-1 line's attributes, which the question asks for, so
//!   tick 1 can tie between hop 1 and hop 2 entries (C27c's tie), and the
//!   fed hop-1 entry's own link slot points to hop 2 only on hop-2-first.
//! - Run (per arm, seed s): C29_SEED=s C29_STEPS=20000 C29_READER_K=2
//!   C29_READER_H1=1 C29_READER_RQ=1 C29_READER_FEED=hard C29_RQ=1
//!   C29_KEEP=line C29_POOL=1 plus C29_STORE=ctx C29_AUX=1 | C29_STORE=iso.
//!   Local, 2 threads: ~0.05 s/step for the ctx write alone (link only);
//!   with the reader about the C29d ctx arm's cost.
//!
//! C29f: pointers, not values. C29b–e stored the write-time link as a
//! value (a slot that blends the partner's rows into the entry); a value
//! carries the partner's name, which every partner holds already (C29e).
//! Here the link is stored as an index and followed as one. New switches,
//! all default off (C29a–e's stdout and score dumps compared byte for byte,
//! 200-step runs of C29a raw, C29c ctx, C29d raw and C29e's ctx arm):
//! - C29_LINK=index (needs C29_STORE=ctx; C29_RQ=1 C29_AUX=1 as C29c):
//!   an entry is its line's own 4 rows (no link slot), so the writer's
//!   output never enters the store and the writer trains on the link loss
//!   alone (the reader's loss doesn't reach it). The writer's pointer over
//!   [line; earlier entries] (= earlier raw lines) is C29c's, trained by the
//!   same C29_AUX loss on the lines whose partner is earlier; at write time
//!   it is reduced, for every line after the first (whatever its partner:
//!   which lines carry a true link is the generator's label, not the
//!   store's), to link[i] = slot 0's top among the earlier entries
//!   (`link_index`; own line left out, C29c's own-line share is 0.1–0.2%;
//!   no threshold, so a line whose partner is later stores a false edge).
//! - The reader is C29d's (two ticks, hop-1 loss on tick 1, tick 2 fed tick
//!   1's top f). At the last tick, in the hop-2 loss and in the decision,
//!   the visited entry f is dropped from the candidates (C29_READER_MASK=1;
//!   implied by C29_LINK) and every entry one edge from f gets
//!   C29_LINK_BETA (default 1; scores are attention shares summing to ≤ 1,
//!   so 1 nearly decides among the unvisited) added to its score. No learned
//!   parameter in either; the boost is a constant, so the seed is
//!   `pointer_seed` over the kept candidates (`prior_scores`). When f is
//!   hop 2 itself the hop-2 loss is 0 that step and the eval counts a miss.
//! - Edge direction: both (C29_LINK_DIR=both|fwd|rev, default both). The
//!   index points from the later line to the earlier one. On hop-1-first
//!   hop 2 is written after hop 1, so from f = hop 1 it is reached by the
//!   reverse edge (the lines whose link is f); on hop-2-first by the
//!   forward edge link[f]. The pre-registered bar is on hop-1-first, so the
//!   reverse edge is the one tested; both together make hop-2-first a
//!   number rather than a structural miss, at the cost of the false edges
//!   (lines whose partner is later point somewhere earlier, sometimes at
//!   f), which the reader's own tick-2 scores break. The eval reports each
//!   direction alone.
//! - C29_LINK=gold: the edges from the generator's partners, a diagnostic
//!   of the reader side only (never an arm). C29_EVAL_EVERY=n: the hop-2
//!   decision under the prior on 64 test questions every n steps.
//! - Mask-only control: C29_STORE=raw C29_READER_MASK=1. Its entries are
//!   the index arm's (raw lines), and its reader is the index arm's at the
//!   same seed op for op except for the boost (the reader's init and the
//!   episode stream don't depend on the writer), so the two differ only by
//!   the edges.
//! New eval lines (with the mask): the hop-2 decision under the prior, its
//! top on the visited entry (0 by construction), per edge direction; the
//! index store's link on the earlier partner; with f = hop 1, how often an
//! edge reaches hop 2 and how many entries the edges reach.
//!
//! SMOKE C29f (2026-10-30; local CPU, 2 threads, seed 0, 256 test questions
//! (128 for ctx), C29d's reader recipe; each run ≤ 3 min; hop 2 @1 on
//! hop-1-first / hop-2-first; eval64 = the 64-question line).
//!   raw, no mask (C29d), 11000 steps: hop 2 13.2 / 15.0, excl fed 41.1 /
//!     40.9, top=fed 56.6, tick 1 hop 1 95.7.
//!   raw + mask (the control), 11000: under the prior 55.0 / 47.2, tick 1
//!     95.3; eval64 hop-1-first 17.6 at 8000, 55.9 at 10000. Training with
//!     the mask alone lifts hop 2 over C29d's excl fed (41 → 51 all).
//!   raw + mask + gold edges (reader-side ceiling), 11000: 91.5 / 94.5 =
//!     tick 1's hop 1 exactly (93.0 all); eval64 hop-1-first 61.8 at 4000,
//!     79.4 at 6000. Fwd only 7.8 / 94.5, rev only 91.5 / 12.6: each order
//!     needs its own direction, as designed. The reader leans on the edge:
//!     its unboosted excl-fed top falls to 10.2.
//!   ctx index (C29_RQ=1 C29_AUX=1), 2400 steps (0.07 s/step): index link
//!     83.7 (C29c's own-line-included top 24.0, own-line share 42.2); tick
//!     1 hop 1 36.7; under the prior 15.9 / 30.8 (rev only 28.6 / 12.3, fwd
//!     only 4.8 / 32.3). From f = hop 1 an edge reaches hop 2 84.0 / 72.7,
//!     but on hop-1-first 2.52 entries are boosted (hop 1, written early,
//!     draws the false edges of lines whose partner is later, and its own
//!     forward edge is false): the reader's scores must break that tie.
//! Tests: index store and edge-following on a hand example; the index
//! write = raw entries + one pointer per line, equal to C29e's raw-ctx
//! write on the linked lines; FD + mutation on the prior's hop-2 seed (mask
//! dropped, boost on the wrong entries) and on the index writer's link
//! loss (`kept_entry_gradients_match_finite_differences`).
//!
//! PRE-REGISTERED C29f (2026-10-30, reviewed by the lead, before running):
//! does following a stored index beat the visited mask alone? Arms, seeds
//! 0–3, 20000 steps, lr 3e-4, 512 test questions, C29d's reader recipe
//! (C29_READER_K=2 C29_READER_H1=1 C29_READER_RQ=1 C29_READER_FEED=hard);
//! a bar holds only if its four-seed mean clears it and ≥ 3 of 4 seeds do.
//! - index: C29_STORE=ctx C29_RQ=1 C29_AUX=1 C29_LINK=index (both
//!   directions, β 1).
//! - mask-only control: C29_STORE=raw C29_READER_MASK=1 (same entries, same
//!   reader, same mask, no edges).
//! - reported, no bar: C29e's pooled ctx (its result files), C29d's raw.
//! Bars:
//! - LINK LEARNED if the index store's link (slot 0's top among earlier
//!   entries) is on the earlier partner ≥ 60. Reported beside it: C29c's
//!   own-line-included top and the own-line share. EDGES PAY is
//!   uninformative if this fails.
//! - EDGES PAY (lead's decision on the note below, before running): the
//!   bar is read on separate 10000-step runs of both arms (C29_STEPS=10000,
//!   full 512-question eval): index hop 2 @1 under the prior on
//!   hop-1-first ≥ the control's + 15. The 20000-step runs are reported
//!   with the same difference, no bar. Reported: hop-2-first, each direction alone, top = fed
//!   (0 by construction in both arms), tick 1 hop 1, edge reach and fan-out.
//! NOTE FOR THE LEAD (the bar may not be able to say YES): the control
//!   reached 55 at 11000 steps and was climbing; C29d's unmasked excl fed
//!   was 76–82 at 20000. The index arm's ceiling is tick 1 × the link ≈
//!   0.96 × 0.95 ≈ 91 (gold edges: 93.0 at 11000), less the false-edge ties.
//!   If the control lands near 80 the +15 bar needs ≥ 95 and reads NO even
//!   with edges working. Proposed, decided before running: also report,
//!   with C29_EVAL_EVERY=2000, the eval64 hop-1-first at steps 6000–10000
//!   and the first step at which it is ≥ 50, per arm (the gold smoke: 61.8
//!   at 4000; the control: 17.6 at 8000) as the speed reading; or move the
//!   bar to a step count (e.g. EDGES PAY if at 10000 index ≥ control + 15).
//! Predictions: LINK LEARNED YES (≈ 95; 83.7 at 2400 steps); tick 1 hop 1
//! ≈ 95 both arms; index hop-1-first ≈ 85, hop-2-first ≈ 88; control ≈ 78
//! / 76; EDGES PAY NO at 20000 by the +15 bar (≈ +7), YES at 10000 if that
//! reading is adopted. How it fails (for me): the false edges into hop 1
//! (fan-out 2.5 on hop-1-first) are boosted alike and the reader, leaning
//! on the boost as with gold edges, stops learning the name route that
//! breaks the tie; then index hop-1-first sits below the control.
//! Run (per seed s): C29_SEED=s C29_STEPS=20000 C29_EVAL_EVERY=2000
//!   C29_READER_K=2 C29_READER_H1=1 C29_READER_RQ=1 C29_READER_FEED=hard
//!   plus C29_STORE=ctx C29_RQ=1 C29_AUX=1 C29_LINK=index |
//!   C29_STORE=raw C29_READER_MASK=1. Local, 2 threads: ~0.07 s/step index,
//!   ~0.015 control.
//!
//! RESULT C29f, 10000-step runs (2026-10-30; result_c29f_{index,mask}_s10000
//! _seed{0..3}; bkk07; the 20000-step runs are appended when they finish):
//! LINK LEARNED YES; EDGES PAY NO. Seeds 0 / 1 / 2 / 3.
//!   Link on the earlier partner 98.0 / 97.6 / 97.8 / 97.7 (bar 60), 4/4.
//!   Edges from hop 1 reach hop 2 97–99%, but fan out to 2.6 entries on
//!   hop-1-first (1.1 on hop-2-first).
//!   Hop 2 @1 under the prior, hop-1-first: index 38.6 / 43.2 / 33.0 / 33.0
//!   → 37.0 vs control 43.2 / 45.8 / 41.3 / 29.9 → 40.1: −3.1 (bar +15),
//!   0/4.
//!   Reported: hop-2-first index 85.9 / 86.3 / 86.7 / 83.9 → 85.7 vs
//!   control 39.9 / 49.2 / 38.3 / 31.5 → 39.7 (+46.0); all questions 60.6
//!   vs 39.9 (+20.7). Each direction alone: forward edges hop-2-first 92.3,
//!   hop-1-first 2.2; reverse edges hop-1-first 65.9, hop-2-first 7.2.
//!   Tick 1 hop 1 ≈ 92–95 both arms; top=fed 0 everywhere (check passes).
//! The edges are right (98%) and pay where the question's order matches
//! one edge (hop-2-first: +46); on the registered case, hop-1-first, the
//! extra edges into the hop-1 neighbourhood tie with the right one and the
//! reader does not break the tie: −3, the failure I wrote down ("false
//! edges into hop 1 are boosted alike"). The direction split says why:
//! each order is served by exactly one edge direction (rev 66 on
//! hop-1-first, fwd 92 on hop-2-first) and "both" adds the wrong
//! direction's edges as distractors. The follow-up is an edge the reader
//! picks by direction (typed edges), not more edges. My predictions: LINK
//! ≈ 95 (98), index hop-1-first ≈ 85 (37, far off), hop-2-first ≈ 88
//! (85.7), control ≈ 78 / 76 at 20000 (10000: 40 / 40), EDGES PAY YES at
//! 10000 (NO).
//!
//! RESULT C29f, 20000-step runs (reported, no bar; result_c29f_{index,mask}
//! _s20000_seed{0..3}): the control overtakes the edges. Hop 2 @1 under
//! the prior, seeds 0 / 1 / 2 / 3:
//!   hop-1-first: index 53.4 / 40.5 / 39.0 / 36.7 → 42.4 vs control 86.0 /
//!     88.3 / 87.5 / 89.0 → 87.7 (−45.3).
//!   hop-2-first: index 91.9 / 89.1 / 89.9 / 87.9 → 89.7 vs control 89.1 /
//!     90.3 / 86.7 / 85.9 → 88.0 (+1.7).
//!   all: index 65.4 vs control 87.9 (−22.5). Link 98.2–98.6.
//! Between 10000 and 20000 steps the mask-only reader went from 40 to 88:
//! it learned the name route on its own, on both orders. The index reader
//! did not: hop-1-first moved 37 → 42 and hop-2-first stayed where the
//! forward edge put it. The edges are a crutch: where one is right the
//! reader leans on it, and the gradient that would have taught the name
//! route is spent elsewhere; where the edges are ambiguous it has nothing.
//! This is the failure I wrote down for C29f, larger than I guessed and
//! visible only with the longer run. For the notes pipeline (E1): no
//! stored edges in v1; the visited mask alone, trained long enough, is the
//! better reader. Typed edges are not worth a run unless a reader trained
//! with them keeps learning the content route (e.g. edges dropped out at
//! random in training).

use std::time::Instant;

use modgrad_autograd::{Eager, Ops, Tape, Tensor};
use modgrad_compute::neuron::SimpleRng;
use modgrad_ctm::cmm::{CmmConfig, CmmMemory, CtmCoreConfig, ParamStore};
use modgrad_lm_memory::brain::{Brain, BrainConfig};
use modgrad_lm_memory_bench::pointer::{cand_scores, pointer_loss, pointer_seed, top};
use modgrad_traits::optim::{adam_bias_correction, adamw_update};

const D: usize = 128;
const NAMES: usize = 200;
const ATTRS: usize = 400;
const FILLERS: usize = 50;
const QWORDS: usize = 4;
const PER_EP: usize = 6;
const NOISE: f32 = 0.3;
const LINE_ROWS: usize = 4;

/// The vocabulary's vectors: names, then attributes, fillers, question words.
struct World { vocab: Vec<Vec<f32>> }
/// A question's rows, its episode's lines (12 × 4 rows) in presentation
/// order, hop 1 and hop 2.
/// `partner[i]`: the other line with line i's name.
struct Item { q: Vec<f32>, lines: Vec<Vec<f32>>, hop1: usize, hop2: usize, partner: Vec<usize> }

fn gauss(rng: &mut SimpleRng) -> f32 {
    let (u1, u2) = (rng.next_f32().max(1e-7), rng.next_f32());
    (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
}

impl World {
    fn new(seed: u64) -> Self {
        let mut rng = SimpleRng::new(seed);
        let vocab = (0..NAMES + ATTRS + FILLERS + QWORDS).map(|_| (0..D).map(|_| gauss(&mut rng)).collect()).collect();
        Self { vocab }
    }
    fn row(&self, id: usize, rng: &mut SimpleRng, out: &mut Vec<f32>) {
        out.extend(self.vocab[id].iter().map(|&v| v + NOISE * gauss(rng)));
    }
    /// One episode and one question on it (C27's generator).
    fn item(&self, rng: &mut SimpleRng) -> Item {
        let pick = |rng: &mut SimpleRng, n: usize, k: usize| -> Vec<usize> {
            let mut v: Vec<usize> = (0..n).collect();
            for i in 0..k { let j = i + rng.below(n - i); v.swap(i, j); }
            v.truncate(k);
            v
        };
        let names = pick(rng, NAMES, PER_EP);
        let attrs = pick(rng, ATTRS, 4 * PER_EP);
        let order = pick(rng, 2 * PER_EP, 2 * PER_EP);
        let mut lines = vec![Vec::new(); 2 * PER_EP];
        for (l, &slot) in order.iter().enumerate() {
            let mut r = Vec::with_capacity(LINE_ROWS * D);
            self.row(names[l / 2], rng, &mut r);
            self.row(NAMES + attrs[2 * l], rng, &mut r);
            self.row(NAMES + attrs[2 * l + 1], rng, &mut r);
            self.row(NAMES + ATTRS + rng.below(FILLERS), rng, &mut r);
            lines[slot] = r;
        }
        let l1 = rng.below(2 * PER_EP);
        let l2 = l1 ^ 1;
        let mut q = Vec::with_capacity(3 * D);
        self.row(NAMES + ATTRS + FILLERS + rng.below(QWORDS), rng, &mut q);
        self.row(NAMES + attrs[2 * l1], rng, &mut q);
        self.row(NAMES + attrs[2 * l1 + 1], rng, &mut q);
        let mut partner = vec![0; 2 * PER_EP];
        for l in 0..2 * PER_EP { partner[order[l]] = order[l ^ 1]; }
        Item { q, lines, hop1: order[l1], hop2: order[l2], partner }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Store { Raw, Iso, Seq, Ctx }

/// C29b: for a ctx line whose name partner was written earlier, the
/// writer's pointer attention `[M × c]` over [line; earlier entries], the
/// candidates' spans (the line itself first, then each earlier entry) and
/// the partner's candidate index.
struct Link<V> { att: V, cands: Vec<(usize, usize)>, c: usize, target: usize }

/// C29e (C29_KEEP): what an entry is made of. `Off`: the write's slots
/// (C29a–d). `Line`: the line's raw rows, then the write's slot 0 (the link
/// slot) as a fifth row. `Slot0`: the write's slot 0, then slots 1.. of a
/// second write of the line alone (same weights, fresh state). Either way an
/// entry keeps rows that hold only its own line, beside one slot that may
/// read the earlier entries.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Keep { Off, Line, Slot0, Index }

impl Keep {
    /// The link slot's row within an entry.
    fn link_row(self) -> Option<usize> {
        match self { Keep::Off | Keep::Index => None, Keep::Line => Some(LINE_ROWS), Keep::Slot0 => Some(0) }
    }
}

/// The episode's store, one entry per line in presentation order (C28's
/// write; the writer never sees the question), the ctx links (the lines
/// whose partner was written earlier, for the link loss), and with
/// `Keep::Index` (C29f) the writer's pointer for every line after the
/// first, whatever its partner (`target` 0 when the partner is later), from
/// which the index store is read ([`link_index`]).
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn write<O: Ops>(o: &mut O, pw: &[O::Val], w: &Brain<CmmMemory>, it: &Item, wticks: usize, store: Store, rq: bool, raw_ctx: bool, keep: Keep, pool: bool) -> (Vec<O::Val>, Vec<Link<O::Val>>, Vec<Link<O::Val>>) {
    if store == Store::Raw {
        return (it.lines.iter().map(|l| o.constant(Tensor::from_slice(l, LINE_ROWS, D))).collect(), Vec::new(), Vec::new());
    }
    let mut links = Vec::new();
    let mut ptrs = Vec::new();
    let mut st = w.init(o, pw, 1);
    let mut out: Vec<O::Val> = Vec::with_capacity(it.lines.len());
    // The read of a percept's first LINE_ROWS rows (the line), uniform.
    let key_of = |o: &mut O, x: &O::Val, c: usize| {
        let wl: Vec<f32> = (0..c).map(|j| if j < LINE_ROWS { 1.0 / LINE_ROWS as f32 } else { 0.0 }).collect();
        w.read_with(o, pw, x, 1, c, &wl)
    };
    for l in &it.lines {
        if matches!(store, Store::Iso | Store::Ctx) { st = w.init(o, pw, 1); }
        let line = o.constant(Tensor::from_slice(l, LINE_ROWS, D));
        // The candidates' spans (the line itself first, then each earlier
        // entry, or each earlier line's raw rows), from the parts used.
        let mut cands = vec![(0, LINE_ROWS)];
        let (x, c) = if store == Store::Ctx && !out.is_empty() {
            let mut parts = vec![line.clone()];
            if raw_ctx {
                // C29c diagnostic, C29e's (b): the earlier lines' raw rows in
                // place of their entries, so the keys hold each line's name
                // intact and blends don't compound.
                parts.extend(it.lines[..out.len()].iter().map(|e| o.constant(Tensor::from_slice(e, LINE_ROWS, D))));
            } else { parts.extend(out.iter().cloned()); }
            let mut at = LINE_ROWS;
            for e in &parts[1..] { let r = o.shape(e).0; cands.push((at, at + r)); at += r; }
            (o.vcat(&parts), at)
        } else { (line.clone(), LINE_ROWS) };
        let i = out.len();
        // C29c (C29_RQ): in ctx, the read of the line being written (its
        // rows, uniform) goes straight into the slot queries (C27b's path).
        // C29e: with C29_KEEP, in iso too (the shape-matched control).
        let key = (rq && (store == Store::Ctx || keep != Keep::Off)).then(|| key_of(o, &x, c));
        let co = w.chunk_out_keyed(o, pw, &mut st, &x, 1, c, wticks, key.as_ref());
        // C29e (C29_POOL): slot 0 reads each candidate whole. Its pointer
        // weights stay per row (so the link loss is unchanged), but the value
        // it takes from a candidate is that candidate's mean row: slot 0 +
        // a0 · (B x − x), with B the block averaging over the spans. Without
        // it slot 0 takes the rows its keys match, the partner's name.
        let link0 = (pool && keep != Keep::Off).then(|| {
            let a0 = o.slice_rows(co.ptr_att.as_ref().expect("pointer write"), 0, 1);
            let mut bm = vec![0.0f32; c * c];
            for &(lo, hi) in &cands {
                for j in lo..hi { for k in lo..hi { bm[j * c + k] = 1.0 / (hi - lo) as f32; } }
            }
            let bm = o.constant(Tensor::from_slice(&bm, c, c));
            let bx = o.bmm(&bm, &x, 1, c, c, D, false);
            let dx = o.sub(&bx, &x);
            let shift = o.bmm(&a0, &dx, 1, 1, c, D, false);
            let s0 = o.slice_rows(&co.slots, 0, 1);
            o.add(&s0, &shift)
        });
        if keep == Keep::Index && i > 0 {
            let target = if it.partner[i] < i { it.partner[i] + 1 } else { 0 };
            ptrs.push(Link { att: co.ptr_att.clone().expect("pointer write"), cands: cands.clone(), c, target });
        }
        if store == Store::Ctx && it.partner[i] < i {
            links.push(Link { att: co.ptr_att.expect("pointer write"), cands, c, target: it.partner[i] + 1 });
        }
        // C29f: the entry is the line's own rows; the write leaves only its
        // pointer (an index, read off outside).
        let entry = if keep == Keep::Index { line } else if keep == Keep::Off { co.slots } else {
            let s0 = match link0 { Some(v) => v, None => o.slice_rows(&co.slots, 0, 1) };
            match keep {
                Keep::Line => o.vcat(&[line, s0]),
                _ => {
                    // Slot0: slots 1.. from the line alone; with nothing
                    // earlier in view (first line, or iso) that is this write.
                    let alone = if c == LINE_ROWS { co.slots } else {
                        let mut st1 = w.init(o, pw, 1);
                        let k1 = rq.then(|| key_of(o, &line, LINE_ROWS));
                        w.chunk_out_keyed(o, pw, &mut st1, &line, 1, LINE_ROWS, wticks, k1.as_ref()).slots
                    };
                    let m = o.shape(&alone).0;
                    if c == LINE_ROWS && !pool { alone } else {
                        let rest = o.slice_rows(&alone, 1, m - 1);
                        o.vcat(&[s0, rest])
                    }
                }
            }
        };
        out.push(entry);
    }
    (out, links, ptrs)
}

/// C29f: the index a line's write points at, an earlier entry (candidate j ≥
/// 1 is entry j − 1): the top of slot 0's candidate scores among the
/// earlier entries, its own line left out (C29c: slot 0's share on its own
/// line is 0.1–0.2%). No threshold: every line after the first stores one.
fn link_index(att: &[f32], cands: &[(usize, usize)], c: usize) -> Option<usize> {
    let s = cand_scores(&att[..c], cands, c);
    (s.len() > 1).then(|| top(&s[1..]))
}

/// C29f: which way an edge is followed from the visited entry `v`. The
/// writer's index points from a later line to an earlier one, so from `v`
/// the forward edge is `link[v]` (the partner written before v: hop 2 when
/// v = hop 1 on hop-2-first) and the reverse edges are the lines whose link
/// is v (hop 2 when v = hop 1 on hop-1-first).
#[derive(Clone, Copy, PartialEq, Debug)]
enum Dir { Both, Fwd, Rev }

/// The entries reached from `v` by one edge, `v` itself never among them.
fn followed(link: &[Option<usize>], v: usize, dir: Dir) -> Vec<usize> {
    let mut f = Vec::new();
    if dir != Dir::Rev { if let Some(j) = link[v] { if j != v { f.push(j); } } }
    if dir != Dir::Fwd {
        for (i, l) in link.iter().enumerate() { if *l == Some(v) && i != v && !f.contains(&i) { f.push(i); } }
    }
    f
}

/// C29f: the last tick's candidate scores after the structural prior: the
/// visited entry `mask` dropped, `beta` added to each followed entry's
/// score. Returns the kept candidates' indices, their spans and their
/// scores (the loss and the decision both read these; their gradient with
/// respect to the kept scores is `pointer_seed`'s, the boost a constant).
fn prior_scores(s: &[f32], spans: &[(usize, usize)], mask: Option<usize>, follow: &[usize], beta: f32) -> (Vec<usize>, Vec<(usize, usize)>, Vec<f32>) {
    let keep: Vec<usize> = (0..s.len()).filter(|&j| Some(j) != mask).collect();
    let sp = keep.iter().map(|&j| spans[j]).collect();
    let sc = keep.iter().map(|&j| s[j] + if follow.contains(&j) { beta } else { 0.0 }).collect();
    (keep, sp, sc)
}

/// C29f's prior at the last tick: none (C29a–e), or the visited mask and
/// the followed entries' boost.
#[derive(Clone, Default)]
struct Prior { mask: Option<usize>, follow: Vec<usize>, beta: f32 }

/// The last tick's choice under a prior.
fn decide(s: &[f32], spans: &[(usize, usize)], pr: &Prior) -> usize {
    let (keep, _, sc) = prior_scores(s, spans, pr.mask, &pr.follow, pr.beta);
    keep[top(&sc)]
}

/// What the reader is fed from tick 2 on (C29d; C27's kinds): its own soft
/// read, or a uniform read of one candidate's rows (`Line`: the gold hop-1
/// line, or tick 1's top from a one-tick pass with the same weights).
#[derive(Clone, Copy, PartialEq)]
enum Feed { Own, Hard, Gold }

/// The reader (C27's): `k` ticks over [question; entries], after 2 ticks on
/// the question alone, the loop closed (`feed`); with `line` every tick from
/// 2 on is fed that candidate's rows read uniformly ([`Brain::read_with`]).
/// Each tick's pointer attention, the entries' spans and c. At k = 1 with
/// no line this is C29's one-tick reader, op for op.
fn read_ticks<O: Ops>(o: &mut O, p: &[O::Val], b: &Brain<CmmMemory>, it: &Item, entries: &[O::Val], k: usize, line: Option<usize>) -> (Vec<O::Val>, Vec<(usize, usize)>, usize) {
    let nq = it.q.len() / D;
    let mut parts = vec![o.constant(Tensor::from_slice(&it.q, nq, D))];
    let mut spans = Vec::with_capacity(entries.len());
    let mut c = nq;
    for e in entries {
        let r = o.shape(e).0;
        spans.push((c, c + r));
        c += r;
        parts.push(e.clone());
    }
    let x = o.vcat(&parts);
    let mut st = b.init(o, p, 1);
    let xq = o.constant(Tensor::from_slice(&it.q, nq, D));
    b.chunk_ticks(o, p, &mut st, &xq, 1, nq, 2);
    let force = line.map(|l| {
        let (lo, hi) = spans[l];
        let w: Vec<f32> = (0..c).map(|j| if j >= lo && j < hi { 1.0 / (hi - lo) as f32 } else { 0.0 }).collect();
        b.read_with(o, p, &x, 1, c, &w)
    });
    let (out, _) = b.chunk_ticks_swap(o, p, &mut st, &x, 1, c, k, true, force);
    (out.into_iter().map(|(a, _)| a).collect(), spans, c)
}

/// The fed candidate for `feed` at k ≥ 2; `top1` gives tick 1's top from a
/// one-tick pass (`Hard`; no gradient through the choice).
fn fed_line(feed: Feed, k: usize, it: &Item, top1: impl FnOnce() -> usize) -> Option<usize> {
    match (k, feed) {
        (1, _) | (_, Feed::Own) => None,
        (_, Feed::Gold) => Some(it.hop1),
        (_, Feed::Hard) => Some(top1()),
    }
}

/// The reader's loss seed over its ticks' attentions (`a`, k slabs of
/// `[M × c]`): hop 2 at the last tick (weight `h2`; C29's is 1) and, with
/// `h1 > 0`, hop 1 at tick 1 (weight `h1`; C27's H1 / CHAIN tick 1).
/// C29f: with a `prior` the hop-2 loss is over the prior's scores (the
/// visited entry out, the followed ones boosted); when the visited entry is
/// hop 2 itself (tick 1 picked hop 2) the hop-2 loss is 0 that step.
/// Returns (hop-2 loss, hop-1 loss, seed).
fn reader_seed(a: &[f32], spans: &[(usize, usize)], c: usize, k: usize, it: &Item, h1: f32, h2: f32, prior: Option<&Prior>) -> (f32, f32, Vec<f32>) {
    let n = a.len() / k;
    let mut seed = vec![0.0f32; a.len()];
    let s2 = cand_scores(&a[(k - 1) * n..], spans, c);
    let mut l2 = 0.0;
    if let Some(pr) = prior {
        let (keep, sp, sc) = prior_scores(&s2, spans, pr.mask, &pr.follow, pr.beta);
        if let Some(t) = keep.iter().position(|&j| j == it.hop2) {
            l2 = pointer_loss(&sc, t);
            if h2 > 0.0 { pointer_seed(&mut seed[(k - 1) * n..], &sc, &sp, c, t, h2); }
        }
    } else {
        l2 = pointer_loss(&s2, it.hop2);
        if h2 > 0.0 { pointer_seed(&mut seed[(k - 1) * n..], &s2, spans, c, it.hop2, h2); }
    }
    let mut l1 = 0.0;
    if h1 > 0.0 {
        let s1 = cand_scores(&a[..n], spans, c);
        l1 = pointer_loss(&s1, it.hop1);
        pointer_seed(&mut seed[..n], &s1, spans, c, it.hop1, h1);
    }
    (l2, l1, seed)
}

fn brain_cfg() -> BrainConfig {
    BrainConfig {
        d_lm: D, heads: 4, d_head: 32, n_action: 64, slots: 4, pairs_per_slot: 16, slot_rank: 16,
        persist: false, gate_bias: 0.0, pointer: true, ptr_dim: 32, ptr_temp: 1.0, ptr_keep: false,
        core: CtmCoreConfig { d_in: 64, d: 256, m_s: 4, nlm_hidden: 8, n_sync: 8, out_dims: 1, syn_depth: 1 },
    }
}

fn main() {
    let env = |k: &str, d: u64| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    let seed = env("C29_SEED", 0);
    let steps = env("C29_STEPS", 20000) as usize;
    let n_test = env("C29_TEST", 512) as usize;
    let wticks = env("C29_WTICKS", 2) as usize;
    // C29b: weight of the write-time link loss on slot 0 of the ctx writer's
    // pointer (toward the earlier entry sharing this line's name).
    let aux_w = std::env::var("C29_AUX").ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.0);
    let store_s = std::env::var("C29_STORE").unwrap_or_else(|_| "raw".into());
    let store = match store_s.as_str() {
        "raw" => Store::Raw, "iso" => Store::Iso, "seq" => Store::Seq, "ctx" => Store::Ctx,
        s => panic!("C29_STORE: raw|iso|seq|ctx, got {s}"),
    };
    let lr = std::env::var("C29_LR").ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(3e-4);
    // C29c, C29_RQ=1: the writer's read of its own line into the slot
    // queries (`Brain::chunk_out_keyed`).
    let rq = env("C29_RQ", 0) != 0;
    // Diagnostic: ctx candidates the earlier lines' raw rows (see `write`).
    // C29e: C29_CTX=raw is the same switch under its C29e name.
    let raw_ctx = std::env::var("C29_DIAG_RAWCTX").is_ok() || std::env::var("C29_CTX").as_deref() == Ok("raw");
    // C29e, C29_KEEP=line|slot0: each entry keeps rows of its own line beside
    // the link slot (see `Keep`); unset is C29a–d's entry.
    let keep = match std::env::var("C29_KEEP").as_deref() {
        Err(_) | Ok("off") => Keep::Off, Ok("line") => Keep::Line, Ok("slot0") => Keep::Slot0,
        Ok(s) => panic!("C29_KEEP: off|line|slot0, got {s}"),
    };
    // C29e, C29_POOL=1 (with C29_KEEP): the link slot reads each candidate
    // whole (its mean row) at the pointer's per-candidate weight.
    let pool = env("C29_POOL", 0) != 0;
    assert!(!pool || keep != Keep::Off, "C29_POOL needs C29_KEEP");
    // C29d, the reader (all default off: C29a–c's one-tick reader, loss on
    // hop 2 only). C29_READER_H1=w: hop-1 cross-entropy on tick 1, weight w
    // (C27's H1 / CHAIN tick 1). C29_READER_K=k: k ticks over [question;
    // entries], the loop closed, hop 2 at the last tick. C29_READER_RQ=1:
    // the fed read straight into the next tick's pointer query
    // (`Brain::with_read_query`, C27b; no effect at k = 1).
    // C29_READER_FEED=own|hard|gold: what ticks 2.. are fed (C27's kinds).
    let h1_w = std::env::var("C29_READER_H1").ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.0);
    // Diagnostic C29_READER_H2=w: the hop-2 weight (1; 0 is hop 1 only).
    let h2_w = std::env::var("C29_READER_H2").ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(1.0);
    let rk = (env("C29_READER_K", 1) as usize).max(1);
    let reader_rq = env("C29_READER_RQ", 0) != 0;
    let feed = match std::env::var("C29_READER_FEED").as_deref() {
        Err(_) | Ok("own") => Feed::Own, Ok("hard") => Feed::Hard, Ok("gold") => Feed::Gold,
        Ok(s) => panic!("C29_READER_FEED: own|hard|gold, got {s}"),
    };
    // C29f. C29_READER_MASK=1: the visited (fed) entry is out of the last
    // tick's candidates, in the hop-2 loss and the decision (needs a fed
    // entry: C29_READER_K ≥ 2, C29_READER_FEED=hard|gold). C29_LINK=index:
    // entries are the lines' own rows, the keyed writer's pointer (trained by
    // the C29_AUX link loss as C29c) is stored as an index per line
    // ([`link_index`]) and the entries one edge from the visited one get
    // C29_LINK_BETA (default 1; scores are attention shares summing to ≤ 1)
    // added to their last-tick score, in the loss and the decision; implies
    // the mask. C29_LINK_DIR=both|fwd|rev (default both, see `Dir`).
    // C29_LINK=gold: the edges from the generator's partners (diagnostic of
    // the reader side only, never an arm). C29_EVAL_EVERY=n (n > 0): every n
    // steps the hop-2 decision on the first 64 test questions.
    let link_mode = std::env::var("C29_LINK").unwrap_or_else(|_| "off".into());
    assert!(matches!(link_mode.as_str(), "off" | "index" | "gold"), "C29_LINK: off|index|gold, got {link_mode}");
    let link_on = link_mode != "off";
    let mask = link_on || env("C29_READER_MASK", 0) != 0;
    let beta = std::env::var("C29_LINK_BETA").ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(1.0);
    let dir = match std::env::var("C29_LINK_DIR").as_deref() {
        Err(_) | Ok("both") => Dir::Both, Ok("fwd") => Dir::Fwd, Ok("rev") => Dir::Rev,
        Ok(s) => panic!("C29_LINK_DIR: both|fwd|rev, got {s}"),
    };
    let eval_every = env("C29_EVAL_EVERY", 0) as usize;
    if mask { assert!(rk >= 2 && feed != Feed::Own, "C29_READER_MASK / C29_LINK need C29_READER_K ≥ 2 and a fed entry (hard|gold)"); }
    let keep = if link_mode == "index" {
        assert!(keep == Keep::Off && !pool, "C29_LINK=index sets the entries itself: no C29_KEEP / C29_POOL");
        assert!(store == Store::Ctx, "C29_LINK=index needs C29_STORE=ctx");
        Keep::Index
    } else { keep };
    let world = World::new(0xC27);
    let mut trng = SimpleRng::new(0xC27_7E57);
    let test: Vec<Item> = (0..n_test).map(|_| world.item(&mut trng)).collect();
    println!("C29 synthetic two-hop, written store {store_s}, writer ticks {wticks}; {n_test} test questions; seed {seed}; {steps} steps");

    let mut rng = SimpleRng::new(0xC29 + seed);
    let mut store_r = ParamStore::new();
    let b = Brain::<CmmMemory>::build(brain_cfg(), &CmmConfig { m_l: 8, blocks: 1, heads: 4, ..Default::default() }, &mut store_r, &mut rng)
        .with_feed_proj(&mut store_r, &mut rng);
    let mut store_w = ParamStore::new();
    let w = Brain::<CmmMemory>::build(brain_cfg(), &CmmConfig { m_l: 8, blocks: 1, heads: 4, ..Default::default() }, &mut store_w, &mut rng);
    let w = if rq { w.with_read_query(&mut store_w, &mut rng) } else { w };
    // Own rng, after the writer: the writer's init is the same with or without.
    let b = if reader_rq { b.with_read_query(&mut store_r, &mut SimpleRng::new(0xC29D + seed)) } else { b };
    let c29d = h1_w > 0.0 || h2_w != 1.0 || rk > 1 || reader_rq || feed != Feed::Own || keep != Keep::Off;
    if mask { println!("C29f last tick: visited entry masked; links {link_mode}{}", if link_on { format!(", followed {dir:?}, boost {beta}") } else { String::new() }); }
    // C29f: the stored links of one written episode (`ptrs` from `write`).
    let links_of = |it: &Item, ptrs: &[(Vec<f32>, &[(usize, usize)], usize)]| -> Vec<Option<usize>> {
        match link_mode.as_str() {
            "gold" => (0..it.lines.len()).map(|i| (it.partner[i] < i).then_some(it.partner[i])).collect(),
            "index" => std::iter::once(None).chain(ptrs.iter().map(|(a, cs, c)| link_index(a, cs, *c))).collect(),
            _ => vec![None; it.lines.len()],
        }
    };
    if keep != Keep::Off { println!("C29e entries: keep {keep:?}, ctx candidates {}, link read pooled per candidate {pool}", if raw_ctx { "earlier raw lines" } else { "earlier entries" }); }
    if c29d {
        println!("C29d reader: hop-1 weight {h1_w}, hop-2 weight {h2_w}, ticks {rk}, read→query {reader_rq}, fed {}", ["own", "hard", "gold"][feed as usize]);
    }
    let train_w = store != Store::Raw;
    let (n_r, n_w) = (store_r.data.len(), store_w.data.len());
    let (mut ar1, mut ar2) = (vec![0.0f32; n_r], vec![0.0f32; n_r]);
    let (mut aw1, mut aw2) = (vec![0.0f32; n_w], vec![0.0f32; n_w]);
    let mut rng = SimpleRng::new(0xC29_00 + seed);
    // Diagnostics: C29_FIXED=n trains on n fixed episodes (cycled) and
    // reports the link on them (an overfit test); C29_MAIN=0 drops the
    // reader's loss (link only); C29_EVERY sets the report interval.
    let fixed = env("C29_FIXED", 0) as usize;
    let main_on = env("C29_MAIN", 1) != 0;
    let every = env("C29_EVERY", 1000) as usize;
    let fixed_items: Vec<Item> = { let mut frng = SimpleRng::new(0xF1_7ED); (0..fixed).map(|_| world.item(&mut frng)).collect() };
    let (t0, mut lsum, mut asum, mut an, mut l1sum) = (Instant::now(), 0.0f32, 0.0f32, 0usize, 0.0f32);
    let mut gsum = vec![0.0f32; store_w.entries.len()];
    for step in 0..steps {
        let fresh;
        let it = if fixed > 0 { &fixed_items[step % fixed] } else { fresh = world.item(&mut rng); &fresh };
        let mut tape = Tape::new();
        let lr_leaves = store_r.lift_tape(&mut tape);
        let lw_leaves = store_w.lift_tape(&mut tape);
        let (entries, links, ptrs) = write(&mut tape, &lw_leaves, &w, it, wticks, store, rq, raw_ctx, keep, pool);
        let lk = links_of(it, &ptrs.iter().map(|l| (tape.vals[l.att.0].data.clone(), &l.cands[..], l.c)).collect::<Vec<_>>());
        let (mut seed_g, mut root) = if main_on {
            let line = fed_line(feed, rk, it, || {
                let (a1, sp, cn) = read_ticks(&mut tape, &lr_leaves, &b, it, &entries, 1, None);
                top(&cand_scores(&tape.vals[a1[0].0].data, &sp, cn))
            });
            let (atts, spans, cn) = read_ticks(&mut tape, &lr_leaves, &b, it, &entries, rk, line);
            let att = if rk == 1 { atts[0] } else { tape.vcat(&atts) };
            let a = tape.vals[att.0].data.clone();
            let prior = mask.then(|| {
                let f = line.expect("a fed entry");
                Prior { mask: Some(f), follow: if link_on { followed(&lk, f, dir) } else { Vec::new() }, beta }
            });
            let (l2, l1, seed_g) = reader_seed(&a, &spans, cn, rk, it, h1_w, h2_w, prior.as_ref());
            lsum += l2;
            l1sum += l1;
            (seed_g, Some(tape.reshape(att, 1, a.len())))
        } else { (Vec::new(), None) };
        if aux_w > 0.0 {
            for l in &links {
                // Slot 0's row of the writer's pointer, toward the partner.
                let la = tape.vals[l.att.0].data.clone();
                let ls = cand_scores(&la[..l.c], &l.cands, l.c);
                asum += pointer_loss(&ls, l.target);
                an += 1;
                let base = seed_g.len();
                seed_g.resize(base + la.len(), 0.0);
                pointer_seed(&mut seed_g[base..base + l.c], &ls, &l.cands, l.c, l.target, aux_w);
                let flat = tape.reshape(l.att, 1, la.len());
                root = Some(match root { Some(r) => tape.hcat(r, flat), None => flat });
            }
        }
        let Some(root) = root else { continue };
        let grads = tape.backward_seeded(root, &seed_g);
        let (bc1, bc2) = adam_bias_correction(0.9, 0.999, (step + 1) as u32);
        if main_on {
            let gr = store_r.collect_grads(&grads, &lr_leaves);
            adamw_update(&mut store_r.data, &gr, &mut ar1, &mut ar2, lr, 0.9, 0.999, 1e-8, 0.0, bc1, bc2, 1.0);
        }
        if train_w {
            let gw = store_w.collect_grads(&grads, &lw_leaves);
            for (k, e) in store_w.entries.iter().enumerate() {
                gsum[k] += gw[e.offset..e.offset + e.rows * e.cols].iter().map(|g| g * g).sum::<f32>().sqrt();
            }
            adamw_update(&mut store_w.data, &gw, &mut aw1, &mut aw2, lr, 0.9, 0.999, 1e-8, 0.0, bc1, bc2, 1.0);
        }
        if (step + 1) % every == 0 {
            eprintln!("step {}: loss {:.3} link {:.3} | {:.3}s/step", step + 1, lsum / every as f32, asum / an.max(1) as f32, t0.elapsed().as_secs_f32() / (step + 1) as f32);
            println!("step {}: loss {:.3} link {:.3}", step + 1, lsum / every as f32, asum / an.max(1) as f32);
            if h1_w > 0.0 { println!("  reader hop-1 loss {:.3}", l1sum / every as f32); }
            l1sum = 0.0;
            if std::env::var("C29_GRADS").is_ok() {
                let g: Vec<String> = store_w.entries.iter().zip(&gsum).filter(|(e, _)| e.name.starts_with("brain.")).map(|(e, g)| format!("{} {:.2e}", e.name, g / every as f32)).collect();
                println!("  writer |grad| mean: {}", g.join(", "));
            }
            gsum.iter_mut().for_each(|g| *g = 0.0);
            lsum = 0.0;
            asum = 0.0;
            an = 0;
        }
        if mask && eval_every > 0 && (step + 1) % eval_every == 0 {
            // C29f: the hop-2 decision under the prior on 64 test questions.
            let mut ea = Eager;
            let (p, pw) = (store_r.lift(&mut ea), store_w.lift(&mut ea));
            let (mut n, mut h, mut t1) = ([0usize; 2], [0usize; 2], 0usize);
            for it in test.iter().take(64) {
                let (entries, _, ptrs) = write(&mut ea, &pw, &w, it, wticks, store, rq, raw_ctx, keep, pool);
                let lk = links_of(it, &ptrs.iter().map(|l| (l.att.data.clone(), &l.cands[..], l.c)).collect::<Vec<_>>());
                let (a1, sp, cn) = read_ticks(&mut ea, &p, &b, it, &entries, 1, None);
                let f = if feed == Feed::Gold { it.hop1 } else { top(&cand_scores(&a1[0].data, &sp, cn)) };
                let (atts, spans, cn) = read_ticks(&mut ea, &p, &b, it, &entries, rk, Some(f));
                t1 += (top(&cand_scores(&atts[0].data, &spans, cn)) == it.hop1) as usize;
                let pr = Prior { mask: Some(f), follow: if link_on { followed(&lk, f, dir) } else { Vec::new() }, beta };
                let o = (it.hop1 > it.hop2) as usize;
                n[o] += 1;
                h[o] += (decide(&cand_scores(&atts[rk - 1].data, &spans, cn), &spans, &pr) == it.hop2) as usize;
            }
            let pc = |x: usize, n: usize| 100.0 * x as f32 / n.max(1) as f32;
            println!("  eval64 hop2 under the prior: hop1 first {:5.1}  hop2 first {:5.1}; tick 1 hop1 {:5.1}", pc(h[0], n[0]), pc(h[1], n[1]), pc(t1, n[0] + n[1]));
        }
    }

    let mut ea = Eager;
    let p = store_r.lift(&mut ea);
    let pw = store_w.lift(&mut ea);
    // Hop 2 @1 and where the top lands (hop 1, hop 2), split by order.
    let (mut n, mut h2, mut on1) = ([0usize; 2], [0usize; 2], [0usize; 2]);
    // C29b: slot 0 of the ctx writer's pointer on the earlier name partner.
    let (mut ln, mut lhit) = (0usize, 0usize);
    // Slot 0's share on the line itself (candidate 0), and its top among the
    // earlier entries only (chance there: 1/6 over the partner's position).
    let (mut lself, mut lhit_e) = (0.0f32, 0usize);
    // C29e: slot 0's attention on each row of the partner's candidate.
    let mut prow = [0.0f32; LINE_ROWS + 1];
    // C29d, k ≥ 2: tick 1 on hop 1, and the last tick on the fed candidate
    // and hop 2 with the fed candidate left out, split by order.
    let (mut t1h1, mut onfed, mut excl) = ([0usize; 2], [0usize; 2], [0usize; 2]);
    // C29d: how alike an episode's entries are (mean pairwise cosine of the
    // flattened entries; random lines ≈ 0), and each line's own entry
    // against the other lines' (cosine of the entry with its line's raw
    // rows, minus the mean with the other lines' rows).
    let (mut ecos, mut eself) = (0.0f32, 0.0f32);
    // C29e (any C29d/e switch on): the same two on the entry's line rows only
    // (its rows that never see earlier entries: all of an Off entry, the raw
    // rows of Line, slots 1.. of Slot0), each entry's rows averaged to one
    // vector against its line's mean row; and the link slot (slot 0 of an
    // Off entry) against the mean row of its name partner's line minus the
    // others' (own line excluded), split by the partner written earlier /
    // later, and against its own line minus the others.
    let (mut idcos, mut idself) = (0.0f32, 0.0f32);
    let (mut lkp, mut lkn, mut lkown) = ([0.0f32; 2], [0usize; 2], 0.0f32);
    // C29e, k ≥ 2: the last tick's top on the fed entry's name partner, and
    // its attention (mean over slots) on the fed entry's link row, by order.
    let (mut onpart, mut linkatt) = ([0usize; 2], [0.0f32; 2]);
    // C29f: the index store's links on lines whose partner is earlier; the
    // decision under the prior, its top on the visited entry, the decision
    // per edge direction (both, fwd, rev); with the visited entry hop 1, how
    // often an edge reaches hop 2 and how many entries the edges reach.
    let (mut ixn, mut ixhit) = (0usize, 0usize);
    let (mut pdec, mut pfed, mut pdir) = ([0usize; 2], [0usize; 2], [[0usize; 2]; 3]);
    let (mut eon, mut ecov, mut esize) = ([0usize; 2], [0usize; 2], [0usize; 2]);
    let mut dump = String::new();
    let test = if fixed > 0 { fixed_items } else { test };
    let n_test = test.len();
    for (i, it) in test.iter().enumerate() {
        let (entries, links, ptrs) = write(&mut ea, &pw, &w, it, wticks, store, rq, raw_ctx, keep, pool);
        let lk = links_of(it, &ptrs.iter().map(|l| (l.att.data.clone(), &l.cands[..], l.c)).collect::<Vec<_>>());
        for (i, l) in lk.iter().enumerate() {
            if it.partner[i] < i { ixn += 1; ixhit += (*l == Some(it.partner[i])) as usize; }
        }
        for l in &links {
            ln += 1;
            let sc = cand_scores(&l.att.data[..l.c], &l.cands, l.c);
            lhit += (top(&sc) == l.target) as usize;
            lself += sc[0] / sc.iter().sum::<f32>().max(1e-12);
            lhit_e += (1 + top(&sc[1..]) == l.target) as usize;
            let (lo, hi) = l.cands[l.target];
            for (r, j) in (lo..hi).enumerate() { prow[r] += l.att.data[j]; }
        }
        if c29d {
            let cos = |a: &[f32], b: &[f32]| {
                let d: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
                d / (a.iter().map(|x| x * x).sum::<f32>().sqrt() * b.iter().map(|x| x * x).sum::<f32>().sqrt()).max(1e-12)
            };
            let ne = entries.len();
            let (mut sum, mut m) = (0.0f32, 0usize);
            for a in 0..ne { for b2 in a + 1..ne { sum += cos(&entries[a].data, &entries[b2].data); m += 1; } }
            ecos += sum / m as f32;
            let mut own = 0.0f32;
            for (a, e) in entries.iter().enumerate() {
                let others: f32 = (0..ne).filter(|&b2| b2 != a).map(|b2| cos(&e.data, &it.lines[b2])).sum::<f32>() / (ne - 1) as f32;
                own += cos(&e.data, &it.lines[a]) - others;
            }
            eself += own / ne as f32;
            let mean_rows = |x: &[f32]| -> Vec<f32> {
                let r = x.len() / D;
                (0..D).map(|j| (0..r).map(|k| x[k * D + j]).sum::<f32>() / r as f32).collect()
            };
            let lm: Vec<Vec<f32>> = it.lines.iter().map(|l| mean_rows(l)).collect();
            let id: Vec<Vec<f32>> = entries.iter().map(|e| {
                let r = e.data.len() / D;
                let (lo, hi) = match keep { Keep::Off | Keep::Index => (0, r), Keep::Line => (0, LINE_ROWS), Keep::Slot0 => (1, r) };
                mean_rows(&e.data[lo * D..hi * D])
            }).collect();
            let (mut sum, mut own) = (0.0f32, 0.0f32);
            for a in 0..ne { for b2 in a + 1..ne { sum += cos(&id[a], &id[b2]); } }
            idcos += sum / m as f32;
            for a in 0..ne {
                let others: f32 = (0..ne).filter(|&b2| b2 != a).map(|b2| cos(&id[a], &lm[b2])).sum::<f32>() / (ne - 1) as f32;
                own += cos(&id[a], &lm[a]) - others;
            }
            idself += own / ne as f32;
            // The link slot against the lines' attribute rows (rows 1, 2):
            // partners share their name row, so a whole-line mean would
            // credit the name to the link.
            let la: Vec<Vec<f32>> = it.lines.iter().map(|l| mean_rows(&l[D..3 * D])).collect();
            let lr = keep.link_row().unwrap_or(0);
            let mut lown = 0.0f32;
            // No link slot in a C29f entry (`Keep::Index`): nothing to score.
            for a in (0..ne).filter(|_| keep != Keep::Index) {
                let row = &entries[a].data[lr * D..(lr + 1) * D];
                let pa = it.partner[a];
                let rest: f32 = (0..ne).filter(|&b2| b2 != a && b2 != pa).map(|b2| cos(row, &la[b2])).sum::<f32>() / (ne - 2) as f32;
                let k = (pa > a) as usize; // 0: partner written earlier
                lkp[k] += cos(row, &la[pa]) - rest;
                lkn[k] += 1;
                let others: f32 = (0..ne).filter(|&b2| b2 != a).map(|b2| cos(row, &la[b2])).sum::<f32>() / (ne - 1) as f32;
                lown += cos(row, &la[a]) - others;
            }
            lkown += lown / ne as f32;
        }
        let line = fed_line(feed, rk, it, || {
            let (a1, sp, cn) = read_ticks(&mut ea, &p, &b, it, &entries, 1, None);
            top(&cand_scores(&a1[0].data, &sp, cn))
        });
        let (atts, spans, cn) = read_ticks(&mut ea, &p, &b, it, &entries, rk, line);
        let s = cand_scores(&atts[rk - 1].data, &spans, cn);
        let t = top(&s);
        let o = (it.hop1 > it.hop2) as usize; // 0: hop 1 first
        n[o] += 1;
        h2[o] += (t == it.hop2) as usize;
        on1[o] += (t == it.hop1) as usize;
        if rk > 1 {
            t1h1[o] += (top(&cand_scores(&atts[0].data, &spans, cn)) == it.hop1) as usize;
            // Own feed: the fed read is tick 1's soft read; count its top.
            let f = line.unwrap_or_else(|| top(&cand_scores(&atts[0].data, &spans, cn)));
            onfed[o] += (t == f) as usize;
            let te = (0..s.len()).filter(|&j| j != f).max_by(|&a, &b| s[a].total_cmp(&s[b])).unwrap();
            excl[o] += (te == it.hop2) as usize;
            onpart[o] += (t == it.partner[f]) as usize;
            let lr = spans[f].0 + keep.link_row().unwrap_or(0);
            let a = &atts[rk - 1].data;
            let mm = a.len() / cn;
            linkatt[o] += (0..mm).map(|r| a[r * cn + lr]).sum::<f32>() / mm as f32;
            if mask {
                // C29f: the decision under the prior (the arm's rule), and
                // under each edge direction alone; and the edges from the
                // visited entry when it is hop 1.
                let pr = |follow: Vec<usize>| Prior { mask: Some(f), follow, beta };
                let d = decide(&s, &spans, &pr(if link_on { followed(&lk, f, dir) } else { Vec::new() }));
                pdec[o] += (d == it.hop2) as usize;
                pfed[o] += (d == f) as usize;
                for (k, dk) in [Dir::Both, Dir::Fwd, Dir::Rev].into_iter().enumerate() {
                    pdir[k][o] += (decide(&s, &spans, &pr(followed(&lk, f, dk))) == it.hop2) as usize;
                }
                if f == it.hop1 {
                    let fl = followed(&lk, f, Dir::Both);
                    eon[o] += 1;
                    ecov[o] += fl.contains(&it.hop2) as usize;
                    esize[o] += fl.len();
                }
            }
        }
        dump.push_str(&format!("{{\"q\":{i},\"hop1\":{},\"hop2\":{},\"top\":{t},\"scores\":{:?}}}\n", it.hop1, it.hop2, s));
    }
    let pc = |x: usize, n: usize| 100.0 * x as f32 / n.max(1) as f32;
    println!("{store_s:4} hop2 @1 all {:5.1} | hop1 first ({}) {:5.1}  hop2 first ({}) {:5.1}",
        pc(h2[0] + h2[1], n_test), n[0], pc(h2[0], n[0]), n[1], pc(h2[1], n[1]));
    println!("{store_s:4} top=hop1   all {:5.1} | hop1 first {:5.1}  hop2 first {:5.1}",
        pc(on1[0] + on1[1], n_test), pc(on1[0], n[0]), pc(on1[1], n[1]));
    if c29d {
        if keep == Keep::Off {
            println!("{store_s:4} entries: mean pairwise cos {:.3}; cos with own line − with others {:.3}", ecos / n_test as f32, eself / n_test as f32);
        } else {
            // Row-by-row against the line is undefined for a kept entry.
            println!("{store_s:4} entries: mean pairwise cos {:.3}", ecos / n_test as f32);
        }
        println!("{store_s:4} entries' line rows (mean row): pairwise cos {:.3}; own line − others {:.3}", idcos / n_test as f32, idself / n_test as f32);
        if keep != Keep::Index {
            println!("{store_s:4} link slot (row {}) vs attribute rows: partner − others {:.3} (partner earlier) / {:.3} (later); own − others {:.3}",
                keep.link_row().unwrap_or(0), lkp[0] / lkn[0].max(1) as f32, lkp[1] / lkn[1].max(1) as f32, lkown / n_test as f32);
        }
    }
    if rk > 1 {
        let row = |v: &[usize; 2]| format!("all {:5.1} | hop1 first {:5.1}  hop2 first {:5.1}", pc(v[0] + v[1], n_test), pc(v[0], n[0]), pc(v[1], n[1]));
        println!("{store_s:4} tick 1 hop1 @1  {}", row(&t1h1));
        println!("{store_s:4} K{rk} top=fed     {}", row(&onfed));
        println!("{store_s:4} K{rk} hop2 excl fed {}", row(&excl));
        println!("{store_s:4} K{rk} top=fed's partner {}", row(&onpart));
        if keep != Keep::Index {
            println!("{store_s:4} K{rk} att on fed's link row: hop1 first {:.3}  hop2 first {:.3}", linkatt[0] / n[0].max(1) as f32, linkatt[1] / n[1].max(1) as f32);
        }
        if mask {
            println!("{store_s:4} C29f K{rk} hop2 under the prior ({link_mode}) {}", row(&pdec));
            println!("{store_s:4} C29f K{rk} prior's top=fed      {}", row(&pfed));
            if link_on {
                for (k, nm) in ["both", "fwd", "rev"].iter().enumerate() {
                    println!("{store_s:4} C29f K{rk} hop2, edges {nm:4}    {}", row(&pdir[k]));
                }
                println!("{store_s:4} C29f index store: link on the earlier partner {:5.1} ({ixn} lines)", pc(ixhit, ixn));
                println!("{store_s:4} C29f edges from hop 1 (fed = hop 1): reach hop 2 hop1 first {:5.1}  hop2 first {:5.1}; entries reached {:.2} / {:.2}",
                    pc(ecov[0], eon[0]), pc(ecov[1], eon[1]), esize[0] as f32 / eon[0].max(1) as f32, esize[1] as f32 / eon[1].max(1) as f32);
            }
        }
    }
    if ln > 0 {
        println!("{store_s:4} write link: slot 0 on the earlier name partner {:5.1} ({ln} lines)", pc(lhit, ln));
        println!("{store_s:4} write link: slot 0 share on its own line {:5.1}; top among earlier entries on the partner {:5.1} (chance 16.7)", 100.0 * lself / ln as f32, pc(lhit_e, ln));
        if keep != Keep::Off {
            let s: Vec<String> = prow.iter().map(|x| format!("{:.1}", 100.0 * x / ln as f32)).collect();
            println!("{store_s:4} write link: slot 0 share on the partner's rows (name, attr, attr, filler, link) {}", s.join(" / "));
        }
    }
    if let Ok(d) = std::env::var("C29_DUMP") {
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(format!("{d}/{store_s}_aux{aux_w}_seed{seed}.jsonl"), dump).unwrap();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The C29d reader: `k` ticks over [question; raw lines], tick 1 seeded
    /// toward hop 1, the last tick toward hop 2, fed `line` (or its own read)
    /// with the read→query path. Loss and the reader's gradient.
    fn loss_and_grads(store: &ParamStore, b: &Brain<CmmMemory>, it: &Item, k: usize, line: Option<usize>, mutate: bool) -> (f32, Vec<f32>) {
        let (h1, h2) = (0.7f32, 1.0f32);
        let mut t = Tape::new();
        let leaves = store.lift_tape(&mut t);
        let entries: Vec<_> = it.lines.iter().map(|l| t.constant(Tensor::from_slice(l, LINE_ROWS, D))).collect();
        let (atts, spans, c) = read_ticks(&mut t, &leaves, b, it, &entries, k, line);
        let att = if k == 1 { atts[0] } else { t.vcat(&atts) };
        let a = t.vals[att.0].data.clone();
        let (l2, l1, mut seed) = reader_seed(&a, &spans, c, k, it, h1, h2, None);
        if mutate {
            // A wrong seed: tick 1's hop-1 slab written onto the last tick.
            let n = a.len() / k;
            let (head, tail) = seed.split_at_mut((k - 1) * n);
            tail.iter_mut().zip(&head[..n]).for_each(|(s, h)| *s += *h);
            head[..n].iter_mut().for_each(|h| *h = 0.0);
        }
        let root = t.reshape(att, 1, a.len());
        let g = t.backward_seeded(root, &seed);
        (h1 * l1 + h2 * l2, store.collect_grads(&g, &leaves))
    }

    /// The hand seed over two fed ticks (hop 1 at tick 1, hop 2 at tick 2)
    /// is the gradient of the loss it reports, through the forced read and
    /// the read→query path, by central differences on each tensor's
    /// largest-gradient entry; and a seed on the wrong tick is caught.
    #[test]
    fn reader_gradients_match_finite_differences() {
        let world = World::new(0xC27);
        let it = world.item(&mut SimpleRng::new(5));
        let mut store = ParamStore::new();
        let mut rng = SimpleRng::new(7);
        let b = Brain::<CmmMemory>::build(brain_cfg(), &CmmConfig { m_l: 8, blocks: 1, heads: 4, ..Default::default() }, &mut store, &mut rng)
            .with_feed_proj(&mut store, &mut rng)
            .with_read_query(&mut store, &mut rng);
        // Decays start at 0, the clamp's kink in `exp_neg_clamp` (FD there is
        // half the one-sided slope); move them off it, as brain.rs's `liven`.
        for e in &store.entries.clone() {
            if e.name.ends_with("decay") { store.data[e.offset..e.offset + e.rows * e.cols].iter_mut().for_each(|v| *v = 0.3); }
        }
        for line in [Some(it.hop1), None] {
            let (_, g) = loss_and_grads(&store, &b, &it, 2, line, false);
            let (_, gm) = loss_and_grads(&store, &b, &it, 2, line, true);
            let rq = store.entries.iter().find(|e| e.name == "brain.ptr.read_q").unwrap();
            let gq = g[rq.offset..rq.offset + rq.rows * rq.cols].iter().fold(0.0f32, |m, x| m.max(x.abs()));
            assert!(gq > 1e-5, "read→query gets gradient: {gq}");
            let mut s2 = store.clone();
            let (mut worst, mut caught) = (0.0f32, 0.0f32);
            let mut checked = 0;
            for e in &store.entries {
                let r = e.offset..e.offset + e.rows * e.cols;
                let i = r.clone().max_by(|&x, &y| g[x].abs().total_cmp(&g[y].abs())).unwrap();
                if g[i].abs() < 1e-3 { continue; }
                checked += 1;
                let orig = s2.data[i];
                let mut best = (f32::INFINITY, f32::INFINITY);
                for eps in [1e-3f32, 3e-3] {
                    s2.data[i] = orig + eps;
                    let (lp, _) = loss_and_grads(&s2, &b, &it, 2, line, false);
                    s2.data[i] = orig - eps;
                    let (lm, _) = loss_and_grads(&s2, &b, &it, 2, line, false);
                    s2.data[i] = orig;
                    let fd = (lp - lm) / (2.0 * eps);
                    let rel = |x: f32| (fd - x).abs() / fd.abs().max(x.abs()).max(2e-2);
                    best = (best.0.min(rel(g[i])), best.1.min(rel(gm[i])));
                }
                if best.0 > 5e-2 { eprintln!("FD MISMATCH {} (line {line:?}): analytic {}", e.name, g[i]); }
                worst = worst.max(best.0);
                caught = caught.max(best.1);
            }
            assert!(checked >= 10, "only {checked} tensors with gradient");
            assert!(worst < 5e-2, "fed {line:?}: worst relative FD error {worst}");
            assert!(caught > 0.2, "fed {line:?}: a seed on the wrong tick goes unnoticed ({caught})");
        }
    }

    fn liven(store: &mut ParamStore) {
        for e in &store.entries.clone() {
            if e.name.ends_with("decay") { store.data[e.offset..e.offset + e.rows * e.cols].iter_mut().for_each(|v| *v = 0.3); }
        }
    }

    /// A keyed ctx writer and a C29d reader, each its own store (decays
    /// moved off the clamp's kink, see above).
    fn writer_reader() -> (ParamStore, Brain<CmmMemory>, ParamStore, Brain<CmmMemory>) {
        let cm = CmmConfig { m_l: 8, blocks: 1, heads: 4, ..Default::default() };
        let (mut sr, mut sw) = (ParamStore::new(), ParamStore::new());
        let mut rng = SimpleRng::new(11);
        let b = Brain::<CmmMemory>::build(brain_cfg(), &cm, &mut sr, &mut rng).with_feed_proj(&mut sr, &mut rng).with_read_query(&mut sr, &mut rng);
        let w = Brain::<CmmMemory>::build(brain_cfg(), &cm, &mut sw, &mut rng).with_read_query(&mut sw, &mut rng);
        liven(&mut sr);
        liven(&mut sw);
        (sw, w, sr, b)
    }

    /// C29e's training loss through a kept-entry ctx write: the two-tick
    /// reader fed hop 1 (hop 1 at tick 1, hop 2 at tick 2) over the written
    /// entries, plus the link loss on slot 0 of every linked write. Loss and
    /// the writer's gradient. `mutate`: the link seed aims at the line itself
    /// (candidate 0) instead of the partner, the loss unchanged.
    fn write_loss(sw: &ParamStore, w: &Brain<CmmMemory>, sr: &ParamStore, b: &Brain<CmmMemory>, it: &Item, keep: Keep, raw_ctx: bool, pool: bool, mutate: bool) -> (f32, Vec<f32>) {
        let (h1, h2, aux) = (0.7f32, 1.0f32, 0.5f32);
        let mut t = Tape::new();
        let lr = sr.lift_tape(&mut t);
        let lw = sw.lift_tape(&mut t);
        let (entries, links, _) = write(&mut t, &lw, w, it, 2, Store::Ctx, true, raw_ctx, keep, pool);
        assert!(!links.is_empty());
        let (atts, spans, c) = read_ticks(&mut t, &lr, b, it, &entries, 2, Some(it.hop1));
        let att = t.vcat(&atts);
        let a = t.vals[att.0].data.clone();
        let (l2, l1, mut seed) = reader_seed(&a, &spans, c, 2, it, h1, h2, None);
        let mut loss = h1 * l1 + h2 * l2;
        let mut root = t.reshape(att, 1, a.len());
        for l in &links {
            let la = t.vals[l.att.0].data.clone();
            let ls = cand_scores(&la[..l.c], &l.cands, l.c);
            loss += aux * pointer_loss(&ls, l.target);
            let base = seed.len();
            seed.resize(base + la.len(), 0.0);
            pointer_seed(&mut seed[base..base + l.c], &ls, &l.cands, l.c, if mutate { 0 } else { l.target }, aux);
            let flat = t.reshape(l.att, 1, la.len());
            root = t.hcat(root, flat);
        }
        let g = t.backward_seeded(root, &seed);
        (loss, sw.collect_grads(&g, &lw))
    }

    /// The writer's gradient through a kept entry (the raw rows beside the
    /// link slot, or slot 0 beside a second, line-alone write), from the
    /// reader's loss and the link loss together, is the gradient of the loss
    /// by central differences on each writer tensor's largest-gradient entry;
    /// a link seed on the wrong candidate is caught.
    #[test]
    fn kept_entry_gradients_match_finite_differences() {
        let world = World::new(0xC27);
        let it = world.item(&mut SimpleRng::new(3));
        let (sw, w, sr, b) = writer_reader();
        for (keep, raw_ctx, pool) in [(Keep::Index, false, false), (Keep::Line, false, false), (Keep::Slot0, false, false), (Keep::Line, true, false), (Keep::Line, false, true), (Keep::Slot0, false, true)] {
            let (_, g) = write_loss(&sw, &w, &sr, &b, &it, keep, raw_ctx, pool, false);
            let (_, gm) = write_loss(&sw, &w, &sr, &b, &it, keep, raw_ctx, pool, true);
            let mut s2 = sw.clone();
            let (mut worst, mut caught, mut checked) = (0.0f32, 0.0f32, 0);
            for e in &sw.entries {
                let r = e.offset..e.offset + e.rows * e.cols;
                let i = r.clone().max_by(|&x, &y| g[x].abs().total_cmp(&g[y].abs())).unwrap();
                if g[i].abs() < 1e-3 { continue; }
                checked += 1;
                let orig = s2.data[i];
                let mut best = (f32::INFINITY, f32::INFINITY);
                for eps in [1e-3f32, 3e-3] {
                    s2.data[i] = orig + eps;
                    let (lp, _) = write_loss(&s2, &w, &sr, &b, &it, keep, raw_ctx, pool, false);
                    s2.data[i] = orig - eps;
                    let (lm, _) = write_loss(&s2, &w, &sr, &b, &it, keep, raw_ctx, pool, false);
                    s2.data[i] = orig;
                    let fd = (lp - lm) / (2.0 * eps);
                    let rel = |x: f32| (fd - x).abs() / fd.abs().max(x.abs()).max(2e-2);
                    best = (best.0.min(rel(g[i])), best.1.min(rel(gm[i])));
                }
                if best.0 > 5e-2 { eprintln!("FD MISMATCH {} ({keep:?}, raw ctx {raw_ctx}, pool {pool}): analytic {}", e.name, g[i]); }
                worst = worst.max(best.0);
                caught = caught.max(best.1);
            }
            assert!(checked >= 10, "{keep:?}: only {checked} writer tensors with gradient");
            assert!(worst < 5e-2, "{keep:?} raw ctx {raw_ctx} pool {pool}: worst relative FD error {worst}");
            assert!(caught > 0.2, "{keep:?} raw ctx {raw_ctx} pool {pool}: a link seed on the wrong candidate goes unnoticed ({caught})");
        }
    }

    /// What a kept entry is: `Line` = [the line's raw rows; the ctx write's
    /// slot 0]; `Slot0` = [the ctx write's slot 0; slots 1.. of the iso
    /// write (keyed)]; slot 0 and the candidates are the same as with `Off`.
    #[test]
    fn kept_entries_are_their_parts() {
        let world = World::new(0xC27);
        let it = world.item(&mut SimpleRng::new(4));
        let (sw, w, _, _) = writer_reader();
        let mut e = Eager;
        let pw = sw.lift(&mut e);
        let (off, l_off, _) = write(&mut e, &pw, &w, &it, 2, Store::Ctx, true, true, Keep::Off, false);
        // The keyed iso write (a kept iso entry is keyed, as Slot0's
        // line-alone write).
        let (iso, _, _) = write(&mut e, &pw, &w, &it, 2, Store::Iso, true, false, Keep::Slot0, false);
        let (line, l_line, _) = write(&mut e, &pw, &w, &it, 2, Store::Ctx, true, true, Keep::Line, false);
        let (s0, _, _) = write(&mut e, &pw, &w, &it, 2, Store::Ctx, true, true, Keep::Slot0, false);
        // With raw candidates the ctx write of each line doesn't depend on
        // the earlier entries, so all three share their slot 0.
        assert_eq!(l_off.len(), l_line.len());
        for (a, b2) in l_off.iter().zip(&l_line) { assert_eq!(a.att.data, b2.att.data); assert_eq!(a.cands, b2.cands); }
        for i in 0..it.lines.len() {
            assert_eq!((line[i].rows, s0[i].rows), (LINE_ROWS + 1, 4));
            assert_eq!(&line[i].data[..LINE_ROWS * D], &it.lines[i][..]);
            assert_eq!(&line[i].data[LINE_ROWS * D..], &off[i].data[..D]);
            assert_eq!(&s0[i].data[..D], &off[i].data[..D]);
            assert_eq!(&s0[i].data[D..], &iso[i].data[D..]);
        }
        // Pooled: the link row is slot 0 with each candidate's per-row read
        // swapped for its mean row at the candidate's total weight.
        let (pl, _, _) = write(&mut e, &pw, &w, &it, 2, Store::Ctx, true, true, Keep::Line, true);
        let linked: Vec<usize> = (0..it.lines.len()).filter(|&i| it.partner[i] < i).collect();
        assert_eq!(linked.len(), l_off.len());
        for (l, &i) in l_off.iter().zip(&linked) {
            // The percept: [line i; lines 0..i] (raw candidates).
            let rows: Vec<&[f32]> = std::iter::once(i).chain(0..i).flat_map(|k| it.lines[k].chunks(D)).collect();
            let a0 = &l.att.data[..l.c];
            let mut want: Vec<f32> = off[i].data[..D].to_vec();
            for &(lo, hi) in &l.cands {
                for d in 0..D {
                    let mean = (lo..hi).map(|k| rows[k][d]).sum::<f32>() / (hi - lo) as f32;
                    for j in lo..hi { want[d] += a0[j] * (mean - rows[j][d]); }
                }
            }
            let got = &pl[i].data[LINE_ROWS * D..];
            let err = got.iter().zip(&want).fold(0.0f32, |m, (a, b2)| m.max((a - b2).abs()));
            assert!(err < 1e-4, "pooled link row of line {i}: max error {err}");
        }
    }

    /// C29f: the reader's loss over two ticks fed `it.hop1`, its hop-2 term
    /// under `prior` (the visited entry out, the followed ones boosted), and
    /// the gradient from the seed built with `seed_prior` (the same prior,
    /// or a wrong one for the mutation check).
    fn prior_loss_and_grads(store: &ParamStore, b: &Brain<CmmMemory>, it: &Item, prior: &Prior, seed_prior: &Prior) -> (f32, Vec<f32>) {
        let (h1, h2) = (0.7f32, 1.0f32);
        let mut t = Tape::new();
        let leaves = store.lift_tape(&mut t);
        let entries: Vec<_> = it.lines.iter().map(|l| t.constant(Tensor::from_slice(l, LINE_ROWS, D))).collect();
        let (atts, spans, c) = read_ticks(&mut t, &leaves, b, it, &entries, 2, Some(it.hop1));
        let att = t.vcat(&atts);
        let a = t.vals[att.0].data.clone();
        let (l2, l1, _) = reader_seed(&a, &spans, c, 2, it, h1, h2, Some(prior));
        let (_, _, seed) = reader_seed(&a, &spans, c, 2, it, h1, h2, Some(seed_prior));
        let root = t.reshape(att, 1, a.len());
        let g = t.backward_seeded(root, &seed);
        (h1 * l1 + h2 * l2, store.collect_grads(&g, &leaves))
    }

    /// C29f's new gradient path: the hop-2 loss over the prior's scores (the
    /// fed entry dropped, followed entries boosted by a constant) is what its
    /// seed differentiates, by central differences on each reader tensor's
    /// largest-gradient entry; a seed that forgets the mask, or boosts the
    /// wrong entries, is caught.
    #[test]
    fn prior_gradients_match_finite_differences() {
        let world = World::new(0xC27);
        let it = world.item(&mut SimpleRng::new(5));
        let mut store = ParamStore::new();
        let mut rng = SimpleRng::new(7);
        let b = Brain::<CmmMemory>::build(brain_cfg(), &CmmConfig { m_l: 8, blocks: 1, heads: 4, ..Default::default() }, &mut store, &mut rng)
            .with_feed_proj(&mut store, &mut rng)
            .with_read_query(&mut store, &mut rng);
        liven(&mut store);
        let other = (0..it.lines.len()).find(|&j| j != it.hop1 && j != it.hop2).unwrap();
        // (prior, a wrong seed prior, how far off the wrong seed must be). A
        // dropped mask changes the seed only through the fed entry's ~1/12
        // share of the normaliser at init, so its bar is lower (still 2× the
        // FD tolerance).
        let cases = [
            (Prior { mask: Some(it.hop1), follow: vec![], beta: 0.3 }, Prior { mask: None, follow: vec![], beta: 0.3 }, 0.1f32),
            (Prior { mask: Some(it.hop1), follow: vec![], beta: 0.3 }, Prior { mask: Some(it.hop1), follow: vec![it.hop2], beta: 0.3 }, 0.2),
            (Prior { mask: Some(it.hop1), follow: vec![it.hop2, other], beta: 0.3 }, Prior { mask: Some(it.hop1), follow: vec![], beta: 0.3 }, 0.2),
            (Prior { mask: Some(it.hop1), follow: vec![other], beta: 0.3 }, Prior { mask: Some(it.hop1), follow: vec![it.hop2], beta: 0.3 }, 0.2),
        ];
        for (pr, wrong, bar) in &cases {
            let (_, g) = prior_loss_and_grads(&store, &b, &it, pr, pr);
            let (_, gm) = prior_loss_and_grads(&store, &b, &it, pr, wrong);
            let mut s2 = store.clone();
            let (mut worst, mut caught, mut checked) = (0.0f32, 0.0f32, 0);
            for e in &store.entries {
                let r = e.offset..e.offset + e.rows * e.cols;
                let i = r.clone().max_by(|&x, &y| g[x].abs().total_cmp(&g[y].abs())).unwrap();
                if g[i].abs() < 1e-3 { continue; }
                checked += 1;
                let orig = s2.data[i];
                let mut best = (f32::INFINITY, f32::INFINITY);
                for eps in [1e-3f32, 3e-3] {
                    s2.data[i] = orig + eps;
                    let (lp, _) = prior_loss_and_grads(&s2, &b, &it, pr, pr);
                    s2.data[i] = orig - eps;
                    let (lm, _) = prior_loss_and_grads(&s2, &b, &it, pr, pr);
                    s2.data[i] = orig;
                    let fd = (lp - lm) / (2.0 * eps);
                    let rel = |x: f32| (fd - x).abs() / fd.abs().max(x.abs()).max(2e-2);
                    best = (best.0.min(rel(g[i])), best.1.min(rel(gm[i])));
                }
                if best.0 > 5e-2 { eprintln!("FD MISMATCH {} (follow {:?}): analytic {}", e.name, pr.follow, g[i]); }
                worst = worst.max(best.0);
                caught = caught.max(best.1);
            }
            assert!(checked >= 10, "only {checked} tensors with gradient");
            assert!(worst < 5e-2, "follow {:?}: worst relative FD error {worst}", pr.follow);
            assert!(caught > *bar, "follow {:?}: a wrong prior in the seed goes unnoticed ({caught})", pr.follow);
        }
    }

    /// C29f on a hand example: the index read off a pointer (own line left
    /// out), the edges followed each way from a visited entry, and the
    /// prior's decision (visited out, followed boosted).
    #[test]
    fn index_store_and_edges_on_a_hand_example() {
        // Candidates [own line; entries 0, 1, 2], 2 rows each, 2 slots: slot
        // 0 puts most on its own line, then entry 1; slot 1 half on entry 2.
        // The index is slot 0's top among the earlier entries (the link
        // loss's slot; slot 1 is free and would say entry 2).
        let cands = [(0usize, 2usize), (2, 4), (4, 6), (6, 8)];
        let c = 8;
        let mut att = vec![0.0f32; 2 * c];
        att[..c].copy_from_slice(&[0.3, 0.2, 0.05, 0.05, 0.25, 0.1, 0.0, 0.05]);
        att[c..].copy_from_slice(&[0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5]);
        // Slot 0's scores: own 0.5, e0 0.1, e1 0.35, e2 0.05.
        assert_eq!(link_index(&att, &cands, c), Some(1));
        assert_eq!(link_index(&att[..2], &cands[..1], 2), None, "the first line points nowhere");
        // Links: 1 → 0, 2 → 0, 3 → 2, 4 → 1; 0 is first.
        let link = [None, Some(0), Some(0), Some(2), Some(1)];
        assert_eq!(followed(&link, 0, Dir::Both), vec![1, 2], "two lines point at 0 (reverse)");
        assert_eq!(followed(&link, 0, Dir::Fwd), Vec::<usize>::new());
        assert_eq!(followed(&link, 2, Dir::Both), vec![0, 3]);
        assert_eq!(followed(&link, 2, Dir::Fwd), vec![0]);
        assert_eq!(followed(&link, 2, Dir::Rev), vec![3]);
        assert_eq!(followed(&link, 4, Dir::Rev), Vec::<usize>::new());
        assert_eq!(followed(&[None, Some(1)], 1, Dir::Both), Vec::<usize>::new(), "a self-link is never followed");
        // Scores over 5 entries: the visited (2) highest, then 4, then 3.
        let spans: Vec<(usize, usize)> = (0..5).map(|j| (2 * j, 2 * j + 2)).collect();
        let s = [0.05, 0.05, 0.5, 0.15, 0.25];
        let pr = |follow: Vec<usize>, beta: f32| Prior { mask: Some(2), follow, beta };
        assert_eq!(decide(&s, &spans, &Prior::default()), 2, "no prior: the visited entry wins");
        assert_eq!(decide(&s, &spans, &pr(vec![], 1.0)), 4, "mask only: the next best");
        assert_eq!(decide(&s, &spans, &pr(followed(&link, 2, Dir::Both), 1.0)), 3, "edges: 3 beats 0 among the followed");
        assert_eq!(decide(&s, &spans, &pr(followed(&link, 2, Dir::Fwd), 1.0)), 0, "forward only: 0");
        assert_eq!(decide(&s, &spans, &pr(vec![0], 0.05)), 4, "a weak boost doesn't override the scores");
        let (keep, sp, sc) = prior_scores(&s, &spans, Some(2), &[0], 1.0);
        assert_eq!((keep, sp, sc), (vec![0, 1, 3, 4], vec![(0, 2), (2, 4), (6, 8), (8, 10)], vec![1.05, 0.05, 0.15, 0.25]));
    }

    /// C29f's store: entries are the raw lines, one pointer per line after
    /// the first (whatever its partner), and with raw rows as the candidates
    /// each is the write C29e's `Line` with raw candidates makes.
    #[test]
    fn index_write_is_raw_entries_and_every_pointer() {
        let world = World::new(0xC27);
        let it = world.item(&mut SimpleRng::new(4));
        let (sw, w, _, _) = writer_reader();
        let mut e = Eager;
        let pw = sw.lift(&mut e);
        let (ix, links, ptrs) = write(&mut e, &pw, &w, &it, 2, Store::Ctx, true, false, Keep::Index, false);
        let (_, l_line, _) = write(&mut e, &pw, &w, &it, 2, Store::Ctx, true, true, Keep::Line, false);
        for i in 0..it.lines.len() { assert_eq!(&ix[i].data[..], &it.lines[i][..]); }
        assert_eq!(ptrs.len(), it.lines.len() - 1);
        assert_eq!(links.len(), l_line.len());
        let mut k = 0;
        for (n, p) in ptrs.iter().enumerate() {
            let i = n + 1;
            assert_eq!(p.cands.len(), i + 1);
            assert_eq!(p.target, if it.partner[i] < i { it.partner[i] + 1 } else { 0 });
            if it.partner[i] < i {
                assert_eq!(p.att.data, l_line[k].att.data);
                assert_eq!(p.att.data, links[k].att.data);
                k += 1;
            }
            let j = link_index(&p.att.data, &p.cands, p.c).unwrap();
            assert!(j < i, "a link points at an earlier entry");
        }
        assert_eq!(k, links.len());
    }

    /// At k = 1, no fed line and hop 1 off, the seed is C29's (hop 2 only).
    #[test]
    fn default_seed_is_c29s() {
        let world = World::new(0xC27);
        let it = world.item(&mut SimpleRng::new(9));
        let (m, c) = (4usize, 3 + 12 * LINE_ROWS);
        let spans: Vec<(usize, usize)> = (0..12).map(|l| (3 + l * LINE_ROWS, 3 + (l + 1) * LINE_ROWS)).collect();
        let a: Vec<f32> = (0..m * c).map(|i| 0.01 + ((i * 13 % 17) as f32) * 0.01).collect();
        let (l2, l1, seed) = reader_seed(&a, &spans, c, 1, &it, 0.0, 1.0, None);
        let s = cand_scores(&a, &spans, c);
        let mut want = vec![0.0f32; a.len()];
        pointer_seed(&mut want, &s, &spans, c, it.hop2, 1.0);
        assert_eq!(seed, want);
        assert_eq!((l2, l1), (pointer_loss(&s, it.hop2), 0.0));
    }
}
