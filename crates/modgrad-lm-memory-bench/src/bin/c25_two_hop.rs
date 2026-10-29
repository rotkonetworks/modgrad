//! C25 (ctm-lm.md §16): two-hop recall, where ticks should pay. Each
//! question (generated, benchmarks/c24_twohop: 16 Haiku batches of 8
//! episodes, 8 two-hop questions each) names a first line by description
//! ("the person who got you the bank interview") whose answer sits in a
//! second line that shares only a name with it ("Tariq called about the
//! flat"). The target is the second line (hop 2).
//!   cargo run --release -p modgrad-lm-memory-bench --bin c25_two_hop
//!
//! Store: each line's token rows (360M block 22, read in its episode),
//! centred and scaled as C21. Candidates: every line of the question's
//! episode and of the next 2 episodes (no BM25 prefilter: it would drop hop
//! 2, which shares no words with the question). Train on the first 112
//! episodes, test on the last 16 (128 questions); 20000 steps, lr 3e-4;
//! seeds 0 and 1. The brain is C24's: the percept every tick is [question
//! rows; candidate rows], one tick per call, state carried.
//!
//! Arms:
//! - BM25: the question as query. BM25x2: the classic two-step, BM25 again
//!   with the question plus its top line's text, the first hit excluded.
//! - MAXSIM (untrained, C21's).
//! - K1: one tick, loss on hop 2.
//! - REC: C24b's recipe (`Brain::chunk_ticks`, tick count uniform 4–16,
//!   every tick's loss on hop 2 with weight ∝ t, settle penalty μ = 1).
//! - CHAIN: as REC, but per-tick targets (Deep Improvement Supervision):
//!   tick 1 hop 1, every later tick hop 2.
//! (Amended before any result: C24's per-call tick loop, which restarted
//! the sync every tick, replaced by C24b's.)
//! Learned arms are read after K = 1, 2, 4, 8, 16 ticks (hop 2 recall@1 / @5);
//! CHAIN also reports hop 1 recall@1 at tick 1.
//!
//! PRE-REGISTERED (2026-10-21, before running; two-seed means; 128 test
//! questions, recall s.e. ≈ 4.4):
//! - TICKS PAY ON TWO-HOP if REC or CHAIN at some K ≥ 2 reaches hop-2
//!   recall@1 ≥ K1 + 5 and ≥ BM25x2 + 5.
//! - Predictions: BM25 ≈ 15, BM25x2 ≈ 30, MAXSIM ≈ 15, K1 ≈ 25, REC ≈ 28,
//!   CHAIN at K ≥ 2 ≈ 40 (YES, through CHAIN only).
//!
//! RESULT C25 (2026-10-21; result_seed{0,1}.txt): TICKS PAY ON TWO-HOP, NO.
//! Over ~48 candidates (3 episodes) no learned arm reaches the floor:
//! hop-2 recall@1 best at K ≥ 2, seeds 0 / 1: K1 arm 5.5 / 3.1, REC 5.5 /
//! 2.3, CHAIN 3.1 / 8.6; BM25 17.2, BM25x2 10.2, MAXSIM 16.4. CHAIN's tick 1
//! finds hop 1 3.9 / 3.9. The recallers don't learn on this candidate set
//! in 20000 steps (train loss 2.6–3.2 vs ln 48 ≈ 3.9).
//!
//! PRE-REGISTERED C25b (2026-10-21, before any C25 verdict, written when
//! C25 seed 0's K1 and REC arms read 3.1 and 5.5 hop-2 recall@1 against
//! BM25's 17.2 over ~48 lines): C25 with C25_POOL=1, the candidates only
//! the question's own episode (~16 lines; both hops are one person's
//! memories, which is how episodic recall is scoped). Same arms, seeds 0
//! and 1, same bar (REC or CHAIN at some K ≥ 2 ≥ K1 + 5 and ≥ BM25x2 + 5).
//! - Prediction: BM25 ≈ 35, K1 ≈ 25, CHAIN ≈ 35 (YES vs K1, NO vs BM25x2
//!   if BM25x2 ≈ 35).
//!
//! RESULT C25b (2026-10-21; result_c25b_seed{0,1}.txt): TICKS PAY ON
//! TWO-HOP, NO. Hop-2 recall@1, seeds 0 / 1 → mean:
//!   BM25 21.1, BM25x2 14.8, MAXSIM 18.0 (seed-free)
//!   K1 arm at K1   15.6 / 22.7 → 19.2 (more ticks only lose: K16 14.1 / 13.3)
//!   REC best K≥2   12.5 / 14.8 → 13.7 (K2)
//!   CHAIN K1        3.1 /  5.5 →  4.3; hop 1 at tick 1 14.1 / 14.1
//!   CHAIN best K≥2 20.3 / 18.8 → 19.6 (K16), K2 18.8
//! The bar needed 24.2 (K1 + 5) and 19.8 (BM25x2 + 5). CHAIN does use its
//! ticks: tick 1 finds hop 1 (14 vs ~6 chance over ~16 lines), and hop 2
//! jumps 4.3 → 18.8 at tick 2, the same on both seeds. That is consistent
//! with a two-step lookup across ticks but doesn't show one (tick 2 may
//! read hop 2 straight from the question; C25c tests it), and it lands
//! where a one-tick read of hop 2 already is, and plain BM25 (21.1) is above both. Hop 1 at 14% caps the
//! chain: the second step can only be as good as the first.
//!
//! PRE-REGISTERED C25c (2026-10-21, before running): does tick 2 use what
//! tick 1 found? C25b's setup (C25_POOL=1), arms K1 and CHAIN, seeds 0 and
//! 1, per test question pooled over seeds (256): h1 = CHAIN's tick-1 argmax
//! is hop 1. CHAIN's gap = P(CHAIN hop2 ✓ at K2 | h1) − P(… | ¬h1); the
//! control, K1's gap = P(K1 arm hop2 ✓ at K1 | h1) − P(… | ¬h1), the same
//! split, catches questions that are just easy on both hops.
//! - TICK 2 CHAINS if CHAIN's gap − K1's gap ≥ 15 points.
//! - Also printed: the share of tick-1 argmaxes on the most common
//!   candidate index (position bias; ~1/16 if tick 1 reads content).
//! - Prediction: NO (gaps alike, ~10 each); tick 1's query comes from the
//!   initial, question-free state, so its read is mostly position.
//!
//! RESULT C25c (2026-10-21; result_c25c.txt, dump_c25c/): TICK 2 CHAINS,
//! NO. Reproduces C25b exactly (same seeds). 36 / 256 tick-1 hop-1 hits.
//! CHAIN hop2 @K2 30.6 on those vs 16.8 otherwise (gap 13.7); the K1
//! arm's 25.0 vs 18.2 (gap 6.8); difference 6.9 (bar 15). Tick 1 picks
//! candidate 0 on 40.6% / 52.3% of questions, and 9 of its 18 hits per
//! seed are hop 1 = candidate 0: it reads position, not the question.
//! A small conditional edge (~7 points, n = 36) is all that's left.
//!
//! PRE-REGISTERED C25d (2026-10-21, before running; written after C25c seed
//! 0's dump: CHAIN's tick 1 picks candidate 0 on 52 / 128 questions, and 9
//! of its 18 hop-1 hits are hop 1 = candidate 0): the first tick is blind,
//! its query from the question-free initial state. C25d lets the state read
//! the question first: C25_QTICKS = 2 ticks of `chunk_ticks` over the
//! question's rows alone (state carried, those reads unused), then the
//! ticks over [question; candidates] as before. C25b's setup otherwise
//! (C25_POOL=1, arms K1 and CHAIN, both get the pre-read), seeds 0 and 1,
//! two-seed means, hop-2 recall@1 unless said.
//! - TICK 1 SEES if CHAIN's tick-1 hop-1 @1 ≥ 24 (C25b's 14.1 + 10).
//! - TICKS PAY ON TWO-HOP (C25's bar) if CHAIN at some K ≥ 2 ≥ this run's
//!   K1 arm + 5 and ≥ BM25x2 + 5 (19.8).
//! - Prediction: SEES yes (≈ 30), PAY no (CHAIN ≈ 24 vs K1 ≈ 20).
//!
//! RESULT C25d (2026-10-21; result_c25d_seed{0,1}.txt, result_c25d_chain.txt):
//! TICK 1 SEES NO, TICKS PAY NO, TICK 2 CHAINS NO. Seeds 0 / 1 → mean:
//!   K1 arm at K1     31.2 / 18.8 → 25.0 (C25b 19.2; BM25 21.1)
//!   CHAIN tick-1 hop 1  14.1 / 11.7 → 12.9 (bar 24)
//!   CHAIN best K≥2   21.1 / 21.9 → 21.5 (K8; bar 30.0)
//!   chain.py: CHAIN gap 5.4, K1 gap −4.3, difference 9.8 (bar 15)
//! Reading the question first moved tick 1 off position (candidate 0 on
//! 21% / 21%, was 41% / 52%) but not onto hop 1, and it lifted the one-tick
//! reader more than the chain (seed 0's 31.2 is the first learned recaller
//! above BM25; seed 1 is 18.8, so not reliably). Train loss 0.78–1.37 vs
//! ~20–30% test: 896 questions are memorised.
//!
//! PRE-REGISTERED C25f / C25g (2026-10-21, before running; written after
//! C25d seed 0: its CHAIN arm's train loss 0.78 against ~20% test, i.e. 896
//! questions are memorised, and after comparing our core with the CTM
//! paper's: 256 neurons, a one-layer synapse, a 4-tick window, NLM hidden 8,
//! against 1024–4096 neurons, an 8-deep U-Net synapse on mazes and ImageNet,
//! a 25-tick window, NLM hidden 16–64). C25d's setup (C25_POOL=1,
//! C25_QTICKS=2, arms K1 and CHAIN, the same 128 test questions), seeds 0
//! and 1, two-seed means, hop-2 recall@1; plus C25_EXTRA =
//! benchmarks/c25_twohop_more (48 more Haiku batches, ~384 episodes,
//! training only).
//!   C25f: C25d's core (64, 256, 4, 8, depth 1) on the larger training set.
//!   C25g: a paper-shaped core, C25_CORE = 128,512,16,16,8 (512 neurons,
//!         16-tick window, NLM hidden 16, 8-deep U-Net synapse), same data.
//! - DATA HELPS if C25f's K1 arm at K1 ≥ C25d's + 5.
//! - TICKS PAY ON TWO-HOP (C25's bar), per run: CHAIN at some K ≥ 2 ≥ that
//!   run's K1 arm + 5 and ≥ BM25x2 + 5 (19.8).
//! - DEPTH HELPS TICKS if C25g's (best CHAIN K ≥ 2 − K1 arm) ≥ C25f's + 5.
//! - TICK 2 CHAINS (C25c's chain.py, its 15-point bar) on each.
//! - Predictions: DATA HELPS yes; PAY no for C25f, yes for C25g at a
//!   margin of ~5; DEPTH HELPS yes; CHAINS no / yes.
//!
//! RESULT C25f (2026-10-25; benchmarks/c25_two_hop/result_c25f_*): DATA
//! HELPS YES, TICKS PAY NO, TICK 2 CHAINS NO. K1 arm 32.8 / 35.9 → 34.4
//! (C25d 25.0, +9.4). Best CHAIN K ≥ 2 26.6 (K16) / 34.4 (K16) → 30.5,
//! below the K1 arm in both seeds (−6.2, −1.5). CHAIN tick-1 hop 1 11.7 /
//! 14.1. chain.py: CHAIN gap 9.0 vs K1 gap 23.2 (−14.1); position bias down
//! to 17% / 14%. The one-tick reader takes 4× data; ticking still trails it.
//!
//! RESULT C25g (2026-10-25; benchmarks/c25_two_hop/result_c25g_*): DEPTH
//! HELPS TICKS NO, TICKS PAY NO, TICK 2 CHAINS NO. K1 arm 30.5 / 39.8 →
//! 35.2 (C25f 34.4). Best CHAIN K ≥ 2 26.6 (K4) / 39.1 (K4) → 32.9, still
//! under the K1 arm (−3.9, −0.7); CHAIN − K1 −2.3 vs C25f's −3.9, +1.6 of
//! the 5 needed. CHAIN tick-1 hop 1 16.4 / 18.0. chain.py: CHAIN gap 9.9 vs
//! K1 gap 1.5 (+8.4 < 15). The paper-shaped core (512 neurons, 8-deep
//! synapse, 16-tick window) is no better a two-hop ticker than the small
//! one; my DEPTH prediction was wrong, as the paper's own memory tasks
//! (depth 1) suggested.
//!
//! PRE-REGISTERED C25h (2026-10-22, before running; written after reading
//! why C25–C25d's CHAIN can't chain): (1) its tick 1 (the only hop-1
//! target) had loss weight 1/(k(k+1)/2), ~3% on average over k = 4–16;
//! (2) what the pointer finds at tick t never reaches tick t + 1, the input
//! read being a separate attention (`Brain::chunk_ticks`); (3) 79 of the
//! 128 test questions share a content word with the hop-2 line, a shortcut
//! past hop 1. C25f's setup (C25_POOL=1, C25_QTICKS=2, C25_EXTRA, the small
//! core), seeds 0 and 1, arms K1 and CHAIN, two runs:
//!   W:  C25_TICK1W=0.5 (tick 1 gets half the loss, on hop 1)
//!   WF: W plus C25_FEED=1 (`chunk_ticks_fed`: each tick's pointer read,
//!       through the input read's wv / wo, is added to the next tick's input)
//! Two-seed means, hop-2 recall@1; "no-shortcut" = the 49 test questions
//! sharing no content word with their hop-2 line (`hard`).
//! - TICK 1 SEES if W's CHAIN tick-1 hop 1 ≥ 24.
//! - THE LOOP HELPS if WF's best CHAIN K ≥ 2 ≥ W's + 5.
//! - TICKS PAY ON TWO-HOP (C25's bar) for WF: best CHAIN K ≥ 2 ≥ its K1
//!   arm + 5 and ≥ BM25x2 + 5.
//! - NO-SHORTCUT PAYS if WF's best CHAIN K ≥ 2 on the no-shortcut questions
//!   ≥ its K1 arm's there + 10.
//! - TICK 2 CHAINS (chain.py, 15 points) on WF.
//! - Predictions: SEES yes (≈ 35), LOOP HELPS yes, PAY no (≈ +3),
//!   NO-SHORTCUT yes, CHAINS yes.
//! - Added 2026-10-25, before running (the shuffle test of FlashMap,
//!   arXiv:2610.24365 §6.2; chain.py's hit/miss gap is a correlation that
//!   easy questions inflate): WF's CHAIN re-scored with tick 2 fed another
//!   episode's tick-1 read (`Brain::chunk_ticks_swap`). THE LOOP CARRIES if
//!   K2 hop-2 @1 own − swapped ≥ 5 (two-seed mean). Prediction: yes, ≈ 6.
//!
//! RESULT C25h (2026-10-25; benchmarks/c25_two_hop/result_c25h*): TICK 1
//! SEES YES; LOOP HELPS NO; TICKS PAY NO; NO-SHORTCUT PAYS NO; TICK 2
//! CHAINS NO; THE LOOP CARRIES NO.
//! - W: CHAIN tick-1 hop 1 53.9 / 46.9 → 50.4 (C25f 12.9): half the loss
//!   on tick 1 and it recalls hop 1. Best CHAIN K ≥ 2 28.1 / 30.5 → 29.3.
//! - WF: tick-1 hop 1 58.6 / 53.1; best CHAIN K ≥ 2 29.7 / 32.0 → 30.9
//!   (W + 1.6), K1 arm 34.4. No-shortcut: WF best 32.7 / 22.4 → 27.6 vs
//!   K1 arm 33.7. chain.py: CHAIN gap 6.9 vs K1 gap −5.0 (11.9 < 15).
//! - Shuffle: CHAIN K2 own 25.0 / 30.5, swapped 22.7 / 31.2: Δ 0.8. Tick 2
//!   barely uses tick 1's read, though that read is on hop 1 over half the
//!   time. The failure is the second step, not the first.
//!
//! PRE-REGISTERED C25i (2026-10-25, before running): does tick 2 fail to use
//! hop 1 because it can't (the mechanism), or because tick 1's read was
//! wrong half the time in training (it learned to ignore a noisy channel)?
//! C25h's shuffle was scored at K2 only, the tick with the least hop-2
//! loss, so it is re-scored at every K with a blank-read control. C25h WF's
//! setup (C25f's data and core, C25_FEED=1, C25_TICK1W=0.5) plus
//! C25_LOSS=pick: tick 1 keeps half the loss on hop 1; the other half is
//! split between the lowest-loss and the most certain of ticks 2..k, on hop
//! 2 (the CTM paper's §3.5 loss, kept hybrid because tick-1 supervision is
//! what moved tick-1 hop 1 from 12.9 to 50.4). Seeds 0 and 1, arms K1 and
//! CHAIN, three runs:
//!   iA: as above (CHAIN fed its own reads in training).
//!   iG: iA plus C25_GOLD=1: CHAIN trained with the gold hop-1 line's read
//!       (`Brain::read_with`, uniform over its rows) fed from tick 2 on.
//!   iP: iG plus C25_FEEDPROJ=1 (`Brain::with_feed_proj`): the fed read gets
//!       its own projection instead of sharing the input read's wo/bo.
//! Every run is evaluated four ways from tick 2 on (`Force`): own reads,
//! swapped (another episode's tick-1 read), blank, gold hop 1. Two-seed
//! means of hop-2 @1 at each eval's best K ≥ 2. Rescue / break: against the
//! K1 arm at K1, questions it misses that CHAIN gets, and the reverse.
//! - PICK HELPS if iA own ≥ C25h WF's 30.9 + 5.
//! - THE LOOP CARRIES if iA own − swapped ≥ 5 and own − blank ≥ 5.
//! - CEILING if iG gold ≥ K1 arm + 10: tick 2 can use a right hop-1 read.
//! - EXPOSURE PAYS if iG own ≥ iA own + 5.
//! - OWN PROJECTION HELPS if iP gold ≥ iG gold + 5.
//! - RESCUES, per run, own eval (and gold eval of iG): rescue − break ≥ 6.
//! - Reading: CEILING no → the loop can't carry hop 1 even when right (the
//!   mechanism; then the synthetic two-hop task with unlimited data
//!   separates core from data). CEILING yes, iA LOOP no → it ignores a
//!   noisy channel; fix tick 1, or train gold-then-own.
//! - Predictions: PICK no; LOOP CARRIES no; CEILING yes (≈ 45); EXPOSURE
//!   no; OWN PROJECTION yes; RESCUES no on own, yes on iG gold.
//!
//! RESULT C25i (2026-10-25; benchmarks/c25_two_hop/result_c25i{A,G,P}_*):
//! PICK HELPS NO, THE LOOP CARRIES NO, CEILING NO (by 1.0), EXPOSURE PAYS
//! NO, OWN PROJECTION HELPS NO, RESCUES yes on gold evals only. Per-seed
//! best K ≥ 2, seeds 0 / 1 → mean; K1 arm 32.8 / 35.9 → 34.4.
//!   iA own 35.2 / 26.6 → 30.9; swapped 29.7 / 28.9 → 29.3; blank 32.8 /
//!      28.1 → 30.5; gold 32.0 / 28.9 → 30.5. Trained on its own reads, it
//!      ignores the channel: even the right line doesn't help.
//!   iG own 30.5 / 32.8 → 31.6; blank 34.4 / 35.9 → 35.2; gold 45.3 /
//!      41.4 → 43.4 (K1 arm + 9.0, bar 10).
//!   iP own 30.5 / 32.8 → 31.6; gold 49.2 / 42.2 → 45.7 (+2.3 over iG;
//!      K1 arm + 11.3, past the CEILING bar, which was set on iG).
//!   Rescue − break: own iA +3 / −12, iG −3 / −4, iP −3 / −4; gold iG +16 /
//!   +7, iP +21 / +8. CHAIN tick-1 hop 1: iA 57.8 / 45.3, iG 46.1 / 54.7,
//!   iP 51.6 / 51.6. BM25 hop 1 @1 71.9.
//! Reading: by the letter, CEILING no → the synthetic two-hop task. Override
//! (stated as one): that task was to diagnose a mechanism failure, and the
//! carry works in all 4 gold runs, each beating its seed's K1 arm by 5.5 to
//! 16.4, gold − blank +8.2 on iG, gold rescues 29–37 of the questions the
//! one-tick reader misses against 16–24 breaks. Trained on its own
//! half-right reads, the loop learns to ignore them. Trained on gold, it
//! trusts the read, and on iG its own ~50% reads (31.6) do worse than a
//! blank (35.2): a wrong read misleads (iP: blank 27.0, the other way).
//! The bottleneck is tick 1's hop-1 cue (~50%, below BM25's 71.9), not the
//! carry.
//!
//! PRE-REGISTERED C25j (2026-10-25, before running): with a better cue,
//! does the carry pay? C25i showed a loop trained on right hop-1 reads uses
//! a right read (iP gold 45.7) but is misled by its own ~50% reads (31.6),
//! and BM25 finds hop 1 at 71.9. C25i iP's setup (C25_GOLD=1 C25_FEEDPROJ=1),
//! seeds 0 and 1, plus three more evals from tick 2 on:
//!   bm25: BM25's top line's read (the question as query) as the cue.
//!   oracle-gate: its own read where tick 1's top line is hop 1, else blank
//!     (the ceiling for any gate).
//!   cert-gate: its own read where tick 1's certainty (the paper's 1 − H/ln n
//!     over the candidates) is at least the test questions' median, else
//!     blank (label-free).
//! Two runs: jP (iP retrained, with the new evals) and jB (iP with
//! C25_GOLD=bm25: trained on BM25's top line's read, right ~72%, not gold).
//! Two-seed means of hop-2 @1 at per-seed best K ≥ 2; K1 arm 34.4.
//! - THE CUE CARRIES if jP bm25 ≥ K1 arm + 5.
//! - TRAINED ON THE CUE if jB bm25 ≥ jP bm25 + 3.
//! - GATE CEILING if jP oracle-gate ≥ K1 arm + 5.
//! - CERT GATE if jP cert-gate ≥ max(jP own, jP blank) + 3.
//! - TICKS PAY (deployable) if, on jP or jB, bm25 or cert-gate ≥ K1 arm + 5
//!   with rescue − break ≥ 6 in both seeds.
//! - Predictions: CUE ≈ 37 (no, linear between own 31.6 at ~52% and gold
//!   45.7); TRAINED ON THE CUE yes; GATE CEILING yes (≈ 40); CERT GATE no;
//!   TICKS PAY no.
//!
//! RESULT C25j (2026-10-26; benchmarks/c25_two_hop/result_c25j{P,B}_*):
//! THE CUE CARRIES YES, TRAINED ON THE CUE NO, GATE CEILING NO, CERT GATE
//! NO, TICKS PAY NO (the mean passes, rescue − break doesn't in seed 1).
//! jP reproduces iP to the digit. Per-seed best K ≥ 2, seeds 0 / 1 → mean;
//! K1 arm 34.4.
//!   jP bm25 43.8 / 37.5 → 40.6 (+6.3); gold 45.7; own 31.6; blank 27.0;
//!      oracle-gate 29.7 / 29.7 → 29.7; cert-gate 31.2 / 29.7 → 30.5.
//!   jB bm25 43.8 / 38.3 → 41.0 (+0.4 over jP); gold 43.0 / 41.4 → 42.2;
//!      own 30.5 / 32.8 → 31.6; oracle-gate 31.2 / 34.4 → 32.8.
//!   Rescue − break, bm25: jP +14 / +2, jB +14 / +3.
//! Reading: a 72%-right cue fed as a line (uniform over its rows) carries:
//! two ticks beat the one-tick reader by 6. Its own read does not, even
//! where tick 1's top line is hop 1 (oracle-gate below own): the fed own
//! read is each tick's soft attention, changing tick to tick, where gold and
//! bm25 feed one line, uniform over its rows, at every tick; so the gate
//! fails on the read's form, not on which questions it opens. Training on the noisier
//! BM25 cue costs nothing at gold and gains nothing at bm25.
//!
//! PRE-REGISTERED C25k (2026-10-26, before running): can the brain's own
//! recall be the cue, fed in the form that carries (one line, uniform over
//! its rows, at every tick)? Two new evals from tick 2 on:
//!   hard-own: tick 1's top line.
//!   fused: the top line of BM25's ranking and tick 1's, reciprocal-rank
//!     fused (k = 60); its hop-1 @1 printed as "fused cue".
//! C25j jP's setup, seeds 0 and 1, three runs:
//!   kP: jP retrained (gold-trained), with the new evals.
//!   kO: C25_GOLD=own: trained on tick 1's top line from a one-tick pass
//!       with the current weights.
//!   kF: C25_GOLD=fused: trained on the fused cue's line.
//! Two-seed means of hop-2 @1 at per-seed best K ≥ 2; K1 arm 34.4; jP own
//! 31.6, bm25 40.6.
//! - HARD OWN CARRIES if kP hard-own ≥ kP own + 5.
//! - FUSION HELPS HOP 1 if kP's fused cue hop-1 @1 ≥ BM25's 71.9 + 3.
//! - FUSED CARRIES if kP or kF fused ≥ jP bm25 + 3.
//! - SELF-CUE TRAINING if kO hard-own ≥ kP hard-own + 3.
//! - TICKS PAY (C25j's deployable bar) if, on some run, hard-own or fused ≥
//!   K1 arm + 5 with rescue − break ≥ 6 in both seeds.
//! - Predictions: HARD OWN yes (≈ 37, its cue right ~52%); FUSION no (≈ 74);
//!   FUSED no; SELF-CUE no; TICKS PAY no.
//!
//! RESULT C25k (2026-10-26; benchmarks/c25_two_hop/result_c25k{P,O,F}_*):
//! HARD OWN CARRIES NO (+4.4 of 5), FUSION HELPS HOP 1 NO, FUSED CARRIES
//! NO, SELF-CUE TRAINING NO, TICKS PAY NO. kP reproduces jP. Per-seed best
//! K ≥ 2, seeds 0 / 1 → mean; K1 arm 34.4.
//!   kP hard-own 38.3 / 33.6 → 36.0 (own 31.6); fused 44.5 / 37.5 → 41.0,
//!      rescue − break +15 / +2; fused cue hop 1 74.2 / 69.5 → 71.9 (BM25
//!      71.9).
//!   kO (trained on tick 1's top line): own 30.5 / 28.9, gold 31.2 / 27.3,
//!      hard-own 32.0 / 27.3 → 29.7; tick-1 hop 1 53.9 / 54.7.
//!   kF (trained on the fused cue): fused 38.3 / 29.7 → 34.0, gold 42.2 /
//!      33.6; tick-1 hop 1 49.2 / 38.3.
//! Reading: on the gold-trained loop, hop 2 rises with the fixed cue's
//! hop-1 accuracy: tick 1's line (~52%) 36.0, BM25's (72%) 40.6, gold
//! (100%) 45.7, about 26 + 20 × accuracy. A loop trained on its own ~50%
//! cue ignores the channel again (kO: gold no better than own), as in
//! C25i iA, whatever the read's form. jB's fixed external cue, as noisy
//! (72%), was fine; kO's and kF's cues come from the current weights, a
//! target that moves with training, and kF seed 1's tick 1 fell to 38.3.
//! The carry is trained on right or fixed cues and gated by cue accuracy;
//! tick 1's ~52% is the limit. Rescue − break on 128 questions has SD ≈ 8,
//! so the both-seeds ≥ 6 bar is underpowered.
//!
//! PRE-REGISTERED C25l (2026-10-26, before running): is tick 1's ~52% hop 1
//! the dense reader's ceiling, or is CHAIN's tick 1 starved by sharing the
//! brain with hop 2? A new arm H1: one tick, loss on hop 1 only (K1's
//! recipe, hop 1 the target). C25k's data and core (C25_POOL=1,
//! C25_QTICKS=2, no feed), seeds 0 and 1; its tick-1 hop-1 @1, two-seed
//! mean.
//! - DEDICATED READER if H1 hop 1 ≥ 65: then two stages (a hop-1 reader's
//!   line, fixed, into a gold-trained hop-2 loop).
//! - Below 60: the reader can't do hop 1 from these rows; the cue is
//!   external (BM25) into the gold-trained loop.
//! - Prediction: ≈ 58.
//!
//! RESULT C25l (2026-10-26; benchmarks/c25_two_hop/result_c25l_*):
//! DEDICATED READER NO. H1 hop 1 @1 52.3 / 50.0 → 51.2, CHAIN's tick 1
//! level (~52); train loss 0.87 / 1.09 at step 20000, so it fits the
//! training questions and stops at ~51 on new ones. Sharing with hop 2
//! costs tick 1 nothing; ~51% is the dense reader's hop 1 on this data,
//! below BM25's 71.9. The cue is external: BM25's line, fixed, into the
//! gold-trained loop (C25j jP, 40.6 vs the one-tick reader's 34.4).
//!
//! PRE-REGISTERED C25m (2026-10-27, before running): C27b/c's mechanism on
//! the real lines. On synthetic two-hop, a direct path from the fed read
//! into the next pointer query (`Brain::with_read_query`, C25_RQ=1) let a
//! fixed hop-1 line key hop 2 (chance → 30.9), and masking the fed line
//! lifted it to 84.6. Here, offline on C26's dumps (kP-equivalent, bm25
//! fed, K4), the top line is the cue only 12.5% of the time and masking it
//! lowers hop 2 (40.6 → 34.8: BM25's top is sometimes hop 2 itself); and a
//! hop-1 line's names recur in 2–4+ other lines (81% of hop-2 lines share
//! one), so name-following is a many-way tie here, not two. C25k kP's setup
//! (C25_GOLD=1 C25_FEEDPROJ=1, gold-trained), seeds 0 and 1:
//!   mR: plus C25_RQ=1, arms K1 and CHAIN.
//!   mN: kP retrained, CHAIN only (the mask without the path).
//! New evals: gold-mask, bm25-mask, hard-own-mask (hop 2 @1 with the fed
//! line left out). Per-seed best K ≥ 2, two-seed means; K1 arm 34.4, kP
//! gold 45.7, jP bm25 40.6.
//! - RQ KEYS (real) if mR gold ≥ 50.7 (kP gold + 5).
//! - RQ CARRIES THE CUE if mR bm25 ≥ 45.6 (jP bm25 + 5).
//! - OWN LINE PAYS if mR hard-own or hard-own-mask ≥ 39.4 (K1 + 5).
//! - MASK HELPS if, in mR, gold-mask ≥ gold + 3.
//! - Predictions: gold ≈ 50, bm25 ≈ 43, hard-own ≈ 37, mask +1; all NO
//!   (the real follow runs through descriptions and coreference, and the
//!   loop already reaches 45.7 without the path).
//!
//! RESULT C25m (2026-10-27; benchmarks/c25_two_hop/result_c25{mR,mN}_*):
//! RQ KEYS NO, RQ CARRIES THE CUE NO, OWN LINE PAYS NO, MASK HELPS YES (by
//! 0.1). Per-seed best K ≥ 2, seeds 0 / 1 → mean. mN reproduces kP to the
//! digit (gold 49.2 / 42.2).
//!   mR gold 45.3 / 43.0 → 44.2 (kP 45.7); gold-mask 48.4 / 46.1 → 47.3
//!      (+3.1); bm25 41.4 / 35.9 → 38.7 (jP 40.6); bm25-mask 36.7 / 34.4
//!      → 35.6; hard-own 34.4 / 32.8 → 33.6; hard-own-mask 32.8; own 30.5 /
//!      34.4 → 32.5; tick 1 hop 1 54.7 / 52.3.
//!   mN gold-mask 50.0 / 42.2 → 46.1 (gold 45.7, +0.4); bm25-mask 35.6.
//! The path that took synthetic hop 2 from chance to 31 (85 masked) adds
//! nothing on the real lines: CHAIN+RQ's train loss falls further (0.86–0.87
//! vs 1.11–1.13) and test hop 2 doesn't move; 4k questions are memorised
//! through it. Masking the fed line helps only with the path and only when
//! the fed line is right (gold); with BM25's or its own line it costs, since
//! those lines are hop 2 itself as often as they trap. My predictions: gold
//! high by 6, the rest within 5; all four NO predicted, mask came in YES.
//!
//! PRE-REGISTERED C25n (2026-10-27, before running): is data the limit on
//! the real lines too? C27 took the brain's own hop 1 from ~51 to 97 with
//! unlimited synthetic episodes, and C25m's read→query path lowered train
//! loss without moving test. benchmarks/c25_twohop_more grows from 48 to
//! up to 240 Haiku batches (same prompt, gen2hop_more.sh rounds 6–29;
//! ~4k → ~16k training questions; the 128 test questions unchanged),
//! everything else as before, 20000 steps (so data is the only change),
//! seeds 0 and 1, per-seed best K ≥ 2, two-seed means:
//!   nH: the H1 arm (C25l: hop 1 51.2).
//!   nP: C25k kP's setup, arms K1 and CHAIN (kP: gold 45.7, hard-own
//!       36.0; K1 arm 34.4).
//!   nR: nP plus C25_RQ=1, CHAIN only (C25m mR: gold 44.2).
//! - DATA LIFTS REAL HOP 1 if nH hop 1 ≥ 59 (C25l + 8).
//! - DATA LIFTS THE LOOP if nP CHAIN gold ≥ 50.7 (kP + 5).
//! - OWN LINE PAYS if nP CHAIN hard-own ≥ nP's K1 arm + 5.
//! - THE PATH NEEDED DATA if nR gold ≥ nP gold + 3.
//! - Predictions: hop 1 ≈ 58 (NO, near); gold ≈ 48 (NO); hard-own ≈ K1 + 3
//!   (NO); the path +1 (NO).
//!
//! RESULT C25n (2026-10-28; result_c25{nH,nP,nR}_*; 1920 new episodes,
//! 15360 questions, none of the test's questions or lines): DATA LIFTS
//! REAL HOP 1 NO, DATA LIFTS THE LOOP NO, OWN LINE PAYS NO, THE PATH
//! NEEDED DATA YES. Per-seed best K ≥ 2, seeds 0 / 1 → mean.
//!   nH hop 1 47.7 / 64.8 → 56.3 (train loss 1.66 / 0.97: seed 0 stalled);
//!      the CHAIN arms' tick 1 56–61 (C25k 52–55).
//!   nP K1 arm 29.7 / 32.8 → 31.3 (was 34.4); CHAIN gold 37.5 / 43.8 →
//!      40.7 (kP 45.7); bm25 36.8; hard-own 32.8 / 32.8 → 32.8; train
//!      loss 1.35 / 1.49 (kP 1.13): at 20000 steps the larger set is seen
//!      ~1.2 times, and the arms without the path fall back.
//!   nR (+ read→query) gold 46.9 / 50.0 → 48.5 (+7.8 over nP); gold-mask
//!      51.6 / 52.3 → 52.0; bm25 39.8 / 46.1 → 43.0; hard-own 35.9 / 39.1
//!      → 37.5 (nP's K1 arm + 6.2, C25k's + 3.1); hard-own-mask 37.5.
//! With 4x the data the path stops memorising: C25m's mR had it 1.5 under
//! the loop without it, here it is 7.8 over, and the gold-fed, masked loop
//! reaches 52.0, the first real-data hop 2 past kP + 5. The brain's own
//! line (hard-own) is still capped by its hop 1 (~58): 37.5, under every
//! bar that counts against the 34.4 reader. My predictions: hop 1 2 low,
//! gold 7 high, the path 7 low.
//! Caveat on THE PATH NEEDED DATA: nR vs nP is at ~1 epoch, where the arms
//! without the path are undertrained (K1 arm −3.1, CHAIN gold −5 vs kP);
//! the path fit train further in both C25m and C25n, so "the path learns
//! faster and the gap closes at convergence" is not ruled out.
//!
//! PRE-REGISTERED C25o (2026-10-28, before running): C25n at convergence,
//! on a test set big enough to see +3. C25n's setup and 4x data, 60000
//! steps (~3 epochs), and C25_NDEV2=64: the extra set's last 64 episodes
//! (512 questions, out of training) as a second test group, its candidate
//! pools drawn within itself; C25's 128 kept and reported apart ([orig]).
//! C25_DUMP writes per question: group, tick 1 right, each fed kind's hits
//! per K. Seeds 0 and 1, per-seed best K ≥ 2, two-seed means, bars on the
//! 512 ([new]):
//!   oP: kP's setup, arms K1 and CHAIN.
//!   oR: oP plus C25_RQ=1, CHAIN only.
//! - THE PATH HOLDS AT CONVERGENCE if oR gold ≥ oP gold + 3.
//! - DATA LIFTS HOP 1 if oP CHAIN tick 1 hop 1 ≥ 59.
//! - OWN LINE PAYS if oR hard-own or hard-own-mask ≥ oP's K1 arm + 5.
//! - Predictions: the path +2 (NO), hop 1 ≈ 62 (YES), own line +4 (NO).
//! About 7–8 CPU hours.
//!
//! RESULT C25o (2026-10-29; result_c25o{P,R}_*, dump_c25o{P,R}): THE PATH
//! HOLDS NO (it reverses), DATA LIFTS HOP 1 YES, OWN LINE PAYS NO. [new]
//! 512, per-seed best K ≥ 2, seeds 0 / 1 → mean.
//!   oP CHAIN tick 1 hop 1 76.0 / 77.1 → 76.6; K1 arm (at K1) 58.0 / 56.6
//!      → 57.3; CHAIN gold 65.2 / 65.0 → 65.1; gold-mask 67.4 / 67.8 →
//!      67.6; hard-own 62.3 / 63.1 → 62.7; hard-own-mask 61.3 / 64.8 →
//!      63.1; bm25 63.3 / 63.1; blank 61.9 / 61.1. Train loss CHAIN 0.63 /
//!      0.72, K1 1.07 / 1.04.
//!   oR (+ read→query) tick 1 hop 1 76.8 / 74.4 (no loss); gold 45.7 /
//!      41.6 → 43.7 (oP − 21.4); gold-mask 45.9; hard-own 39.3 / 36.1 →
//!      37.7 (oP's K1 arm − 19.6); hard-own-mask 39.9; blank 15.6 / 17.4;
//!      train loss 0.79 / 0.92, above oP's: a worse fit, not overfitting.
//!   [orig] 128 agrees: oP CHAIN gold 63.3 / 69.5, oR 47.7 / 46.9.
//! The C25n caveat held and then some: at ~3 epochs the loop without the
//! path passes C25n's nR by 17 on gold, and the path costs 21. With it,
//! hop 2 leans on the read (blank falls to ~16; oP's blank stays ~61),
//! and a wrong tick-1 read sinks the answer (hard-own on tick-1-wrong
//! questions 12.6 / 16.8; oP 59.3 / 53.8). Without it the
//! chained loop's own line reaches 62.7, +5.4 over the one-tick reader
//! at its best K: the brain's own two-tick chain now pays on real data,
//! on the arm the bar did not name. My predictions: path sign wrong, hop
//! 1 15 low, own line NO right but for the wrong arm.
//!
//! PRE-REGISTERED C25p (2026-10-29, before running): confirm C25o's
//! unregistered finding on fresh seeds. oP exactly (same binary, same
//! data, arms K1 and CHAIN), seeds 2 and 3, [new] 512, two-seed means.
//! K fixed in advance, no pick on the test set: CHAIN at K2 (the hop
//! count it trains on), the K1 arm at K1.
//! - THE LOOP'S OWN LINE PAYS if CHAIN hard-own at K2 ≥ K1 arm + 5.
//! - Holds on both seeds if each seed's gap ≥ +3.
//! - Reported too: best K ≥ 2, hard-own-mask, and the four-seed means
//!   (0–3) of the gap.
//! - Prediction: +5.0 at K2 (borderline YES), both seeds YES.
//! About 4 CPU hours, nice 19.
//!
//! RESULT C25p (2026-10-30; result_c25pP_seed{2,3}, dump_c25pP; seed 2 run
//! here, seed 3 on bkk07 build-node-07, same code, cross-built): THE LOOP'S
//! OWN LINE PAYS NO, on both seeds; the C25o finding does not replicate.
//!   K1 arm at K1 47.9 / 42.8 → 45.4 (seeds 0/1: 58.0 / 56.6); CHAIN
//!   hard-own at K2 38.7 / 35.7 → 37.2; gap −9.2 / −7.1 → −8.2.
//!   Best K ≥ 2 (not registered): hard-own 66.2 (K8) / 38.3 (K4); gap
//!   +18.3 / −4.5. hard-own-mask at K2 40.8 / 39.6. Tick-1 hop 1 72.9 / 69.9.
//!   Four-seed (0–3) gap at K2: +4.3, +6.1, −9.2, −7.1 → −1.5.
//!   Train loss K1 1.25 / 1.51, CHAIN 0.68 / 1.00 (seeds 0/1: ~1.05, 0.63 /
//!   0.72): seed 3 trained worse on both arms.
//! Seed spread swamps the effect: the one-tick reader ranges 42.8–58.0 over
//! four seeds, and the K where CHAIN peaks moves (K2, K4, K8, K4). Seed 2's
//! CHAIN reaches 66.2 at K8 but is 38.7 at K2. The C25o +5.4 was a
//! best-K-per-seed pick on two lucky seeds. My prediction (YES, +5) was
//! wrong. C28a's one-episode-per-step training gives a steadier reader (raw
//! K1 66.4 at 7500 steps), so the chaining question moves there.

use std::time::Instant;

use modgrad_autograd::{Eager, Ops, Tape, Tensor};
use modgrad_compute::neuron::SimpleRng;
use modgrad_ctm::cmm::ctm::settle_penalty;
use modgrad_ctm::cmm::{CmmConfig, CmmMemory, CtmCoreConfig, ParamStore};
use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::brain::{Brain, BrainConfig};
use modgrad_lm_memory::FrozenLm;
use modgrad_lm_memory_bench::locomo::Bm25;
use modgrad_traits::optim::{adam_bias_correction, adamw_update};

const LAYER: usize = 22;

struct Line { text: String, rows: Vec<f32>, n: usize }
/// A question: its text and rows, the hop-1 and hop-2 lines (episode indices).
struct Q { text: String, rows: Vec<f32>, n: usize, hop1: usize, hop2: usize }
struct Ep { lines: Vec<Line>, qs: Vec<Q> }
type Raw = Vec<(Vec<(String, Vec<f32>, usize)>, Vec<(String, Vec<f32>, usize, usize, usize)>)>;

fn read(lm: &FrozenLm, dir: &str) -> Vec<Ep> {
    let d = lm.model.config.model_dim.get();
    let mut files: Vec<_> = std::fs::read_dir(dir).expect("data dir").filter_map(|e| e.ok()).map(|e| e.path())
        .filter(|p| p.extension().map_or(false, |x| x == "json")).collect();
    files.sort();
    let mut out = Vec::new();
    for f in files {
        let raw: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&f).unwrap()).unwrap();
        for e in raw["structured_output"]["episodes"].as_array().unwrap() {
            let mut toks: Vec<u32> = Vec::new();
            let mut spans = Vec::new();
            let mut index = std::collections::HashMap::new();
            let mut texts = Vec::new();
            for (si, s) in e["sessions"].as_array().unwrap().iter().enumerate() {
                let head = format!("On {}, {}.", s["day"].as_str().unwrap(), s["place"].as_str().unwrap());
                toks.extend(lm.encode(&format!("{head}\n")));
                for (li, l) in s["lines"].as_array().unwrap().iter().enumerate() {
                    let t = lm.encode(&format!("User: {}\n", l["text"].as_str().unwrap()));
                    index.insert((si, li), spans.len());
                    spans.push((toks.len(), toks.len() + t.len()));
                    texts.push(format!("{head} {}", l["text"].as_str().unwrap()));
                    toks.extend(t);
                }
            }
            let h = lm.token_hidden(&toks, LAYER);
            let lines = spans.iter().zip(texts).map(|(&(a, b), text)| Line { text, rows: h[a * d..b * d].to_vec(), n: b - a }).collect();
            let at = |v: &serde_json::Value| -> Option<usize> { index.get(&(v["session"].as_u64()? as usize, v["line"].as_u64()? as usize)).copied() };
            let qs = e["questions"].as_array().unwrap().iter().filter_map(|q| {
                let (hop1, hop2) = (at(&q["hop1"])?, at(&q["hop2"])?);
                if hop1 == hop2 { return None; }
                let text = q["text"].as_str()?.to_string();
                let t = lm.encode(&format!("User: {text}\n"));
                Some(Q { rows: lm.token_hidden(&t, LAYER), n: t.len(), text, hop1, hop2 })
            }).collect();
            out.push(Ep { lines, qs });
        }
    }
    out
}

/// The episodes of `dir`, through the bincode cache `cache` when given.
fn load(name: &str, dir: &str, cache: Option<&str>) -> Vec<Ep> {
    if let Some(f) = cache.filter(|f| std::path::Path::new(f).exists()) {
        let raw: Raw = bincode::deserialize(&std::fs::read(f).expect("read cache")).expect("decode cache");
        return raw.into_iter().map(|(ls, qs)| Ep {
            lines: ls.into_iter().map(|(text, rows, n)| Line { text, rows, n }).collect(),
            qs: qs.into_iter().map(|(text, rows, n, hop1, hop2)| Q { text, rows, n, hop1, hop2 }).collect(),
        }).collect();
    }
    let snap = hf_cache_snapshot(name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let lm = FrozenLm { model: load_hf_llama_family_bf16(&snap, 4096, None).unwrap(), tok, name: name.into() };
    let all = read(&lm, dir);
    if let Some(f) = cache {
        let raw: Raw = all.iter().map(|e| (e.lines.iter().map(|l| (l.text.clone(), l.rows.clone(), l.n)).collect(),
            e.qs.iter().map(|q| (q.text.clone(), q.rows.clone(), q.n, q.hop1, q.hop2)).collect())).collect();
        std::fs::write(f, bincode::serialize(&raw).unwrap()).expect("write cache");
    }
    all
}

/// True if `q` shares no content word (lowercase, > 2 letters, not a stop
/// word) with `line`, the line's "On <day>, <place>." head excluded.
fn hard(q: &str, line: &str) -> bool {
    const STOP: &[&str] = &["the", "of", "to", "in", "on", "at", "my", "is", "was", "and", "for", "with", "what", "who", "where", "which",
        "did", "does", "that", "this", "from", "about", "her", "his", "their", "your", "you", "when", "how", "had", "has", "have", "are", "were", "they", "she", "him", "them", "its", "our", "one"];
    let words = |t: &str| -> std::collections::HashSet<String> {
        t.to_lowercase().split(|ch: char| !(ch.is_alphabetic() || ch == '\'')).filter(|w| w.chars().count() > 2 && !STOP.contains(w)).map(String::from).collect()
    };
    let body = line.split_once(". ").map_or(line, |(_, b)| b);
    words(q).is_disjoint(&words(body))
}

fn argsort(s: &[f32]) -> Vec<usize> { let mut i: Vec<usize> = (0..s.len()).collect(); i.sort_by(|a, b| s[*b].total_cmp(&s[*a])); i }

fn main() {
    let env = |k: &str, v: i64| std::env::var(k).ok().and_then(|s| s.parse().ok()).unwrap_or(v);
    let (steps, seed) = (env("C25_STEPS", 20000) as usize, env("C25_SEED", 0) as u64);
    let lr = 3e-4f32;
    let cache = std::env::var("C25_CACHE").ok();
    let name = "HuggingFaceTB/SmolLM2-360M";
    let t0 = Instant::now();
    let all = load(name, "benchmarks/c24_twohop", cache.as_deref());
    // C25f: more generated episodes, training only (the test episodes stay C25's last 16).
    // C25o: C25_NDEV2 more test episodes, the extra set's last, after C25's
    // 16 (each group draws its candidate pools from itself).
    let nd2 = env("C25_NDEV2", 0) as usize;
    let all = match std::env::var("C25_EXTRA") {
        Ok(dir) => {
            let mut extra = load(name, &dir, std::env::var("C25_EXTRA_CACHE").ok().as_deref());
            let held = extra.split_off(extra.len() - nd2);
            let mut all = all;
            let test = all.split_off(all.len() - 16);
            all.extend(extra);
            all.extend(test);
            all.extend(held);
            all
        }
        Err(_) => { assert_eq!(nd2, 0, "C25_NDEV2 needs C25_EXTRA"); all }
    };
    let d = all[0].lines[0].rows.len() / all[0].lines[0].n;
    let n_dev = 16 + nd2;
    let n_train = all.len() - n_dev;
    let mut mu = vec![0.0f32; d];
    let mut nt = 0usize;
    for e in &all[..n_train] { for l in &e.lines { for r in 0..l.n { for i in 0..d { mu[i] += l.rows[r * d + i]; } } nt += l.n; } }
    for v in &mut mu { *v /= nt as f32; }
    let rms = (all[..n_train].iter().flat_map(|e| e.lines.iter()).map(|l| l.rows.iter().enumerate().map(|(j, x)| (x - mu[j % d]).powi(2)).sum::<f32>()).sum::<f32>() / (nt * d) as f32).sqrt();
    let mut all = all;
    for e in &mut all {
        for l in &mut e.lines { for (j, x) in l.rows.iter_mut().enumerate() { *x = (*x - mu[j % d]) / rms; } }
        for q in &mut e.qs { for (j, x) in q.rows.iter_mut().enumerate() { *x = (*x - mu[j % d]) / rms; } }
    }
    println!("C25 two-hop recall, {name} block {LAYER}; {} episodes ({n_train} train, {n_dev} test); {} train / {} test questions; seed {seed}; read in {:.0}s",
        all.len(), all[..n_train].iter().map(|e| e.qs.len()).sum::<usize>(), all[n_train..].iter().map(|e| e.qs.len()).sum::<usize>(), t0.elapsed().as_secs_f32());
    // A question's candidates: its episode's lines first, then the next POOL − 1 episodes' (within its split).
    // C25b: C25_POOL episodes per candidate set (3 in C25).
    let pool_n = env("C25_POOL", 3) as usize;
    let cands = |e: usize, test: bool| -> Vec<&Line> {
        let (lo, n) = if !test { (0, n_train) } else if e < n_train + 16 { (n_train, 16) } else { (n_train + 16, nd2) };
        (0..pool_n).flat_map(|i| all[lo + (e - lo + i) % n].lines.iter()).collect()
    };
    let test: Vec<(usize, usize)> = (n_train..all.len()).flat_map(|e| (0..all[e].qs.len()).map(move |q| (e, q))).collect();
    let n = test.len() as f32;
    let pc = |x: usize| 100.0 * x as f32 / n;
    let texts = |c: &[&Line]| c.iter().map(|l| l.text.clone()).collect::<Vec<_>>();
    // Baselines.
    let (mut b1, mut b5, mut x1, mut x5, mut m1s, mut m5s, mut bh1) = (0, 0, 0, 0, 0, 0, 0);
    let maxsim = |q: &Q, l: &Line| -> f32 {
        let nr = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
        (0..q.n).map(|a| { let qa = &q.rows[a * d..(a + 1) * d]; (0..l.n).map(|b| { let lb = &l.rows[b * d..(b + 1) * d]; qa.iter().zip(lb).map(|(x, y)| x * y).sum::<f32>() / (nr(qa) * nr(lb)) }).fold(f32::MIN, f32::max) }).sum::<f32>()
    };
    for &(e, qi) in &test {
        let q = &all[e].qs[qi];
        let c = cands(e, true);
        let bm = Bm25::new(&texts(&c));
        let r1 = bm.rank(&q.text);
        b1 += (r1[0] == q.hop2) as usize; b5 += r1.iter().take(5).any(|&i| i == q.hop2) as usize;
        bh1 += (r1[0] == q.hop1) as usize;
        let r2: Vec<usize> = bm.rank(&format!("{} {}", q.text, c[r1[0]].text)).into_iter().filter(|&i| i != r1[0]).collect();
        x1 += (r2[0] == q.hop2) as usize; x5 += r2.iter().take(5).any(|&i| i == q.hop2) as usize;
        let ms = argsort(&c.iter().map(|l| maxsim(q, l)).collect::<Vec<_>>());
        m1s += (ms[0] == q.hop2) as usize; m5s += ms.iter().take(5).any(|&i| i == q.hop2) as usize;
    }
    println!("BM25    hop2 @1 {:5.1} @5 {:5.1}", pc(b1), pc(b5));
    println!("BM25    hop1 @1 {:5.1}", pc(bh1));
    println!("BM25x2  hop2 @1 {:5.1} @5 {:5.1}", pc(x1), pc(x5));
    println!("MAXSIM  hop2 @1 {:5.1} @5 {:5.1}", pc(m1s), pc(m5s));

    let core: Vec<usize> = std::env::var("C25_CORE").unwrap_or_else(|_| "64,256,4,8,1".into()).split(',').map(|x| x.trim().parse().unwrap()).collect();
    assert_eq!(core.len(), 5, "C25_CORE = d_in,d,m_s,nlm_hidden,syn_depth");
    let mut k1_hit: Vec<bool> = Vec::new();
    let arms_s = std::env::var("C25_ARMS").unwrap_or_else(|_| "K1,REC,CHAIN".into());
    for arm in arms_s.split(',').map(|x| x.trim()) {
        let mut rng = SimpleRng::new(0xC25 + seed);
        let mut store = ParamStore::new();
        let cfg = BrainConfig {
            d_lm: d, heads: 4, d_head: 32, n_action: 64, slots: 4, pairs_per_slot: 16, slot_rank: 16,
            persist: false, gate_bias: 0.0, pointer: true, ptr_dim: 32, ptr_temp: 1.0, ptr_keep: false,
            // C25e: the core's size (C25_CORE = d_in,d,m_s,nlm_hidden,syn_depth).
            core: CtmCoreConfig { d_in: core[0], d: core[1], m_s: core[2], nlm_hidden: core[3], n_sync: 8, out_dims: 1, syn_depth: core[4] },
        };
        let b = Brain::<CmmMemory>::build(cfg, &CmmConfig { m_l: 8, blocks: 1, heads: 4, ..Default::default() }, &mut store, &mut rng);
        // C25i: the fed read through its own projection (C25_FEEDPROJ=1).
        let b = if std::env::var("C25_FEEDPROJ").map_or(false, |v| v == "1") { b.with_feed_proj(&mut store, &mut rng) } else { b };
        // C25m: the fed read straight into the next pointer query (C25_RQ=1).
        let b = if std::env::var("C25_RQ").is_ok() { b.with_read_query(&mut store, &mut rng) } else { b };
        // C25i: CHAIN trained with the gold hop-1 line's read fed from tick 2 on (C25_GOLD=1);
        // C25j: or BM25's top line's (C25_GOLD=bm25).
        let gold_env = if arm == "CHAIN" { std::env::var("C25_GOLD").unwrap_or_default() } else { String::new() };
        let n_p = store.data.len();
        let (mut am1, mut am2) = (vec![0.0f32; n_p], vec![0.0f32; n_p]);
        let mut rng = SimpleRng::new(0xC25_00 + seed);
        let (t0, mut lsum) = (Instant::now(), 0.0f32);
        for step in 0..steps {
            let e = rng.below(n_train);
            if all[e].qs.is_empty() { continue; }
            let q = &all[e].qs[rng.below(all[e].qs.len())];
            let c = cands(e, false);
            let k = match arm { "K1" | "H1" => 1, _ => 4 + rng.below(13) };
            let mut tape = Tape::new();
            let leaves = store.lift_tape(&mut tape);
            // C25k: tick 1's own top line (C25_GOLD=own) or its fusion with
            // BM25's ranking (C25_GOLD=fused), from a one-tick pass with the
            // current weights.
            let tick1 = |c: &[&Line]| {
                let mut ea = Eager;
                let p = store.lift(&mut ea);
                let (atts, _, spans, cn, _) = ticks(&mut ea, &p, &b, q, c, 1, d, Force::Own);
                cand_scores(&atts[0].data, &spans, cn)
            };
            let force = match gold_env.as_str() {
                "1" => Force::Gold(q.hop1),
                "bm25" => Force::Gold(Bm25::new(&texts(&c)).rank(&q.text)[0]),
                "own" => Force::Gold(argsort(&tick1(&c))[0]),
                "fused" => Force::Gold(fused_top(&Bm25::new(&texts(&c)).rank(&q.text), &tick1(&c))),
                _ => Force::Own,
            };
            let (atts, zs, spans, cn, _) = ticks(&mut tape, &leaves, &b, q, &c, k, d, force);
            let all_att = tape.vcat(&atts);
            let n_att = tape.vals[all_att.0].data.len();
            let flat = tape.reshape(all_att, 1, n_att);
            let (root, settle) = if k > 1 {
                let st = settle_penalty(&mut tape, &zs[k - 2], &zs[k - 1], 1.0);
                (tape.hcat(flat, st), true)
            } else { (flat, false) };
            let a = tape.vals[all_att.0].data.clone();
            let m = a.len() / (k * cn);
            // Per tick: normalised candidate scores, and that tick's target.
            let per: Vec<(Vec<f32>, f32)> = (0..k).map(|t| {
                let s = cand_scores(&a[t * m * cn..(t + 1) * m * cn], &spans, cn);
                let tg = if arm == "H1" || (arm == "CHAIN" && t == 0) { q.hop1 } else { q.hop2 };
                let z: f32 = s.iter().sum::<f32>().max(1e-12);
                let l = -(s[tg] / z).max(1e-9).ln();
                (s, l)
            }).collect();
            // Which ticks get the loss, with what weight.
            let wsum = (k * (k + 1) / 2) as f32;
            // C25h: C25_TICK1W > 0 gives CHAIN's tick 1 (hop 1) that share of
            // the loss, the later ticks the rest, rising ∝ t as before.
            let w1 = std::env::var("C25_TICK1W").ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.0);
            // C25i: C25_LOSS=pick keeps tick 1's share on hop 1 and splits the
            // rest between the lowest-loss and the most certain of ticks 2..k
            // (the CTM paper's loss, §3.5), on hop 2.
            let pick = std::env::var("C25_LOSS").map_or(false, |v| v == "pick");
            let weights: Vec<(usize, f32)> = if arm == "CHAIN" && w1 > 0.0 && pick && k > 1 {
                let ta = (1..k).min_by(|&a, &b| per[a].1.total_cmp(&per[b].1)).unwrap();
                let tb = (1..k).max_by(|&a, &b| certainty(&per[a].0).total_cmp(&certainty(&per[b].0))).unwrap();
                vec![(0, w1), (ta, (1.0 - w1) / 2.0), (tb, (1.0 - w1) / 2.0)]
            } else if arm == "CHAIN" && w1 > 0.0 {
                let rest = (k * (k + 1) / 2 - 1) as f32;
                (0..k).map(|t| (t, if t == 0 { w1 } else { (1.0 - w1) * (t + 1) as f32 / rest })).collect()
            } else { (0..k).map(|t| (t, (t + 1) as f32 / wsum)).collect() };
            let mut seed_g = vec![0.0f32; a.len() + settle as usize];
            if settle { seed_g[a.len()] = 1.0; }
            for &(t, w) in &weights {
                lsum += w * per[t].1;
                let tg = if arm == "H1" || (arm == "CHAIN" && t == 0) { q.hop1 } else { q.hop2 };
                let s = &per[t].0;
                let (sg, z) = (s[tg].max(1e-12), s.iter().sum::<f32>().max(1e-12));
                for h in 0..m { for (j, &(lo, hi)) in spans.iter().enumerate() { for i in lo..hi {
                    seed_g[t * m * cn + h * cn + i] += w * (1.0 / m as f32) * (1.0 / z - if j == tg { 1.0 / sg } else { 0.0 });
                } } }
            }
            let grads = tape.backward_seeded(root, &seed_g);
            let gr = store.collect_grads(&grads, &leaves);
            let (bc1, bc2) = adam_bias_correction(0.9, 0.999, (step + 1) as u32);
            adamw_update(&mut store.data, &gr, &mut am1, &mut am2, lr, 0.9, 0.999, 1e-8, 0.0, bc1, bc2, 1.0);
            if (step + 1) % 1000 == 0 {
                eprintln!("{arm} step {}: loss {:.3} | {:.3}s/step", step + 1, lsum / 1000.0, t0.elapsed().as_secs_f32() / (step + 1) as f32);
                println!("{arm} step {}: loss {:.3}", step + 1, lsum / 1000.0);
                lsum = 0.0;
            }
        }
        let mut ea = Eager;
        let p = store.lift(&mut ea);
        let ks = [1usize, 2, 4, 8, 16];
        let mut hits = vec![[0usize; 2]; ks.len()];
        // C25h: hop-2 @1 on the questions sharing no content word with the
        // hop-2 line (no shortcut past hop 1).
        let mut hard_hits = vec![0usize; ks.len()];
        let mut h1 = 0usize;
        let mut perq = Vec::with_capacity(test.len());
        let mut own_hit: Vec<Vec<bool>> = Vec::with_capacity(test.len());
        // C25j: per question, tick 1's top line and its certainty.
        let mut t1s: Vec<(usize, f32)> = Vec::with_capacity(test.len());
        // C25k: the fused cue's line (BM25's ranking and tick 1's, RRF).
        let mut fus: Vec<usize> = Vec::with_capacity(test.len());
        for &(e, qi) in &test {
            let q = &all[e].qs[qi];
            let c = cands(e, true);
            let (atts, _, spans, cn, _) = ticks(&mut ea, &p, &b, q, &c, 16, d, Force::Own);
            own_hit.push((0..ks.len()).map(|ki| argsort(&cand_scores(&atts[ks[ki] - 1].data, &spans, cn))[0] == q.hop2).collect::<Vec<_>>());
            for (ki, &kk) in ks.iter().enumerate() {
                let o = argsort(&cand_scores(&atts[kk - 1].data, &spans, cn));
                hits[ki][0] += (o[0] == q.hop2) as usize;
                hits[ki][1] += o.iter().take(5).any(|&i| i == q.hop2) as usize;
                if hard(&q.text, &c[q.hop2].text) { hard_hits[ki] += (o[0] == q.hop2) as usize; }
            }
            let t1 = argsort(&cand_scores(&atts[0].data, &spans, cn))[0];
            h1 += (t1 == q.hop1) as usize;
            t1s.push((t1, certainty(&cand_scores(&atts[0].data, &spans, cn))));
            fus.push(fused_top(&Bm25::new(&texts(&c)).rank(&q.text), &cand_scores(&atts[0].data, &spans, cn)));
            let top = |kk: usize| argsort(&cand_scores(&atts[kk - 1].data, &spans, cn))[0];
            // C26: the top 5 lines' text at K1 and K4, BM25's, the gold pair.
            let top5 = |kk: usize| argsort(&cand_scores(&atts[kk - 1].data, &spans, cn)).iter().take(5).map(|&i| c[i].text.clone()).collect::<Vec<_>>();
            let bm5: Vec<String> = Bm25::new(&texts(&c)).rank(&q.text).iter().take(5).map(|&i| c[i].text.clone()).collect();
            perq.push(serde_json::json!({"e": e, "q": qi, "tick1": t1, "hop1": q.hop1, "hop2": q.hop2, "k1": top(1), "k2": top(2),
                "question": q.text, "top5_k1": top5(1), "top5_k4": top5(4), "bm25": bm5, "gold": [c[q.hop1].text, c[q.hop2].text]}));
        }
        if let Ok(dir) = std::env::var("C25_DUMP") {
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(format!("{dir}/{arm}_seed{seed}.jsonl"), perq.iter().map(|v| format!("{v}\n")).collect::<String>()).unwrap();
        }
        // C25h/C25i interventions on the fed read (C25_FEED=1), from tick 2
        // on: another episode's tick-1 read (a test question 8 on, the next
        // episode's), a blank read, the gold hop-1 line's read. Hop-2 @1 at
        // every K, against the own-read run above.
        let best = |hit: &[Vec<bool>]| (1..ks.len()).max_by_key(|&ki| hit.iter().filter(|h| h[ki]).count()).unwrap();
        let mut runs: Vec<(&str, Vec<Vec<bool>>)> = vec![("own", own_hit.clone())];
        if std::env::var("C25_FEED").map_or(false, |v| v == "1") {
            let nt = test.len();
            // C25j: the certainty gate's threshold, the median tick-1
            // certainty over the test questions (no labels).
            let mut cs: Vec<f32> = t1s.iter().map(|t| t.1).collect();
            cs.sort_by(|a, b| a.total_cmp(b));
            let thr = cs[cs.len() / 2];
            println!("{arm:5} fused cue hop1 @1 {:5.1}", pc(test.iter().zip(&fus).filter(|(t, f)| **f == all[t.0].qs[t.1].hop1).count()));
            let mut fed5 = Vec::new();
            for kind in ["swapped", "blank", "gold", "bm25", "oracle-gate", "cert-gate", "hard-own", "fused"] {
                let mut hv = Vec::with_capacity(nt);
                // C25m: hop 2 @1 with the fed line left out (gold, bm25, hard-own).
                let mut hx: Vec<Vec<bool>> = Vec::with_capacity(nt);
                for (i, &(e, qi)) in test.iter().enumerate() {
                    let q = &all[e].qs[qi];
                    let c = cands(e, true);
                    let f = match kind {
                        "swapped" => {
                            let mut j = (i + 8) % nt;
                            while test[j].0 == e { j = (j + 1) % nt; }
                            let (de, dq) = test[j];
                            let (_, _, _, _, dr) = ticks(&mut ea, &p, &b, &all[de].qs[dq], &cands(de, true), 2, d, Force::Own);
                            Force::Read(dr[0].clone())
                        }
                        "blank" => Force::Blank,
                        "gold" => Force::Gold(q.hop1),
                        // C25j: BM25's top line as the hop-1 cue.
                        "bm25" => Force::Gold(Bm25::new(&texts(&c)).rank(&q.text)[0]),
                        // C25j: its own read where tick 1 found hop 1, else blank.
                        "oracle-gate" => if t1s[i].0 == q.hop1 { Force::Own } else { Force::Blank },
                        // C25k: tick 1's top line, fed as a line; the fused cue's line.
                        "hard-own" => Force::Gold(t1s[i].0),
                        "fused" => Force::Gold(fus[i]),
                        _ => if t1s[i].1 >= thr { Force::Own } else { Force::Blank },
                    };
                    let (atts, _, spans, cn, _) = ticks(&mut ea, &p, &b, q, &c, 16, d, f);
                    // C26: the fed run's top 5 at K4.
                    if kind == "bm25" { fed5.push(serde_json::json!({"question": q.text, "top5_k4": argsort(&cand_scores(&atts[3].data, &spans, cn)).iter().take(5).map(|&i| c[i].text.clone()).collect::<Vec<_>>()})); }
                    hv.push((0..ks.len()).map(|ki| argsort(&cand_scores(&atts[ks[ki] - 1].data, &spans, cn))[0] == q.hop2).collect());
                    let fed = match kind { "gold" => Some(q.hop1), "bm25" => Some(Bm25::new(&texts(&c)).rank(&q.text)[0]), "hard-own" => Some(t1s[i].0), _ => None };
                    if let Some(l) = fed {
                        hx.push((0..ks.len()).map(|ki| argsort(&cand_scores(&atts[ks[ki] - 1].data, &spans, cn)).into_iter().find(|&j| j != l) == Some(q.hop2)).collect());
                    }
                }
                runs.push((kind, hv));
                if !hx.is_empty() { runs.push((match kind { "gold" => "gold-mask", "bm25" => "bm25-mask", _ => "hard-own-mask" }, hx)); }
            }
            if let Ok(dir) = std::env::var("C25_DUMP") {
                std::fs::write(format!("{dir}/{arm}_bm25_seed{seed}.jsonl"), fed5.iter().map(|v| format!("{v}\n")).collect::<String>()).unwrap();
            }
        }
        for (kind, hv) in &runs {
            println!("{arm:5} fed {kind:11} hop2 @1: {}", ks.iter().enumerate().map(|(ki, kk)| format!("K{kk} {:.1}", pc(hv.iter().filter(|h| h[ki]).count()))).collect::<Vec<_>>().join("  "));
        }
        // C25o: the two test groups apart (C25's 128, then the new held-out),
        // and per question: group, tick 1 right, each kind's hits per K.
        let n_orig = test.iter().filter(|t| t.0 < n_train + 16).count();
        if nd2 > 0 {
            let grp = |name: &str, r: std::ops::Range<usize>| {
                let m = r.len() as f32;
                let t1 = test[r.clone()].iter().zip(&t1s[r.clone()]).filter(|((e, qi), t)| t.0 == all[*e].qs[*qi].hop1).count();
                println!("{arm:5} [{name}] tick 1 hop1 @1 {:5.1}", 100.0 * t1 as f32 / m);
                for (kind, hv) in &runs {
                    println!("{arm:5} [{name}] fed {kind:11} hop2 @1: {}", ks.iter().enumerate().map(|(ki, kk)| format!("K{kk} {:.1}", 100.0 * hv[r.clone()].iter().filter(|h| h[ki]).count() as f32 / m)).collect::<Vec<_>>().join("  "));
                }
            };
            grp("orig", 0..n_orig);
            grp("new", n_orig..test.len());
        }
        if let Ok(dir) = std::env::var("C25_DUMP") {
            std::fs::create_dir_all(&dir).unwrap();
            let rows: String = test.iter().enumerate().map(|(i, &(e, qi))| {
                let mut o = serde_json::json!({"new": i >= n_orig, "t1_right": t1s[i].0 == all[e].qs[qi].hop1});
                for (kind, hv) in &runs { o[*kind] = serde_json::json!(hv[i]); }
                format!("{o}\n")
            }).collect();
            std::fs::write(format!("{dir}/{arm}_runs_seed{seed}.jsonl"), rows).unwrap();
        }
        // C25i: rescue / break against the one-tick reader (the K1 arm at K1,
        // run first): at this arm's best K ≥ 2 (own read), questions the
        // reader misses that this gets, and the reverse.
        if arm == "K1" { k1_hit = own_hit.iter().map(|h| h[0]).collect(); }
        else if !k1_hit.is_empty() {
            for (kind, hv) in &runs {
                let bk = best(hv);
                let rescue = hv.iter().zip(&k1_hit).filter(|(h, r)| h[bk] && !**r).count();
                let brk = hv.iter().zip(&k1_hit).filter(|(h, r)| !h[bk] && **r).count();
                println!("{arm:5} fed {kind:11} at K{}: rescue {rescue} break {brk} net {}", ks[bk], rescue as i64 - brk as i64);
            }
        }
        for (ki, &kk) in ks.iter().enumerate() { println!("{arm:5} K{kk} hop2 @1 {:5.1} @5 {:5.1}", pc(hits[ki][0]), pc(hits[ki][1])); }
        println!("{arm:5} tick 1 hop1 @1 {:5.1}", pc(h1));
        let n_hard = test.iter().filter(|&&(e, qi)| hard(&all[e].qs[qi].text, &cands(e, true)[all[e].qs[qi].hop2].text)).count();
        println!("{arm:5} no-shortcut ({n_hard} questions) hop2 @1: {}", ks.iter().zip(&hard_hits).map(|(kk, h)| format!("K{kk} {:.1}", 100.0 * *h as f32 / n_hard.max(1) as f32)).collect::<Vec<_>>().join("  "));
    }
}

/// What the closed loop feeds from tick 2 on.
enum Force<V> { Own, Read(V), Blank, Gold(usize) }

/// K ticks over the percept [question rows; candidate rows] in one loop
/// (`Brain::chunk_ticks`, the sync carried): each tick's pointer attention, the
/// candidates' row spans in the percept, and the percept's row count.
/// With C25_FEED=1, `force` replaces the read fed from tick 2 on; the last
/// value is each tick's own read.
fn ticks<O: Ops>(o: &mut O, p: &[O::Val], b: &Brain<CmmMemory>, q: &Q, cand: &[&Line], k: usize, d: usize, force: Force<O::Val>)
                 -> (Vec<O::Val>, Vec<O::Val>, Vec<(usize, usize)>, usize, Vec<O::Val>) {
    let qt: usize = std::env::var("C25_QTICKS").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let mut rows = q.rows.clone();
    let mut spans = Vec::new();
    for l in cand { let a = rows.len() / d; rows.extend_from_slice(&l.rows); spans.push((a, rows.len() / d)); }
    let c = rows.len() / d;
    let x = o.constant(Tensor::from_slice(&rows, c, d));
    let mut st = b.init(o, p, 1);
    // C25d: the state reads the question alone first.
    if qt > 0 { let xq = o.constant(Tensor::from_slice(&q.rows, q.n, d)); b.chunk_ticks(o, p, &mut st, &xq, 1, q.n, qt); }
    // C25h: the pointer's read fed into the next tick (C25_FEED=1).
    let feed = std::env::var("C25_FEED").map_or(false, |v| v == "1");
    let force = match force {
        Force::Own => None,
        Force::Read(r) => Some(r),
        Force::Blank => Some(o.constant(Tensor::zeros(1, b.cfg.heads * b.cfg.d_head))),
        // The gold line's rows, uniformly.
        Force::Gold(i) => { let (lo, hi) = spans[i]; let w: Vec<f32> = (0..c).map(|j| if j >= lo && j < hi { 1.0 / (hi - lo) as f32 } else { 0.0 }).collect(); Some(b.read_with(o, p, &x, 1, c, &w)) }
    };
    let (out, reads) = b.chunk_ticks_swap(o, p, &mut st, &x, 1, c, k, feed, force);
    let (atts, zs) = out.into_iter().unzip();
    (atts, zs, spans, c, reads)
}

/// Reciprocal-rank fusion (k = 60) of BM25's ranking and tick 1's scores:
/// the top line.
fn fused_top(bm: &[usize], t1: &[f32]) -> usize {
    let mut f = vec![0.0f32; t1.len()];
    for (r, &i) in bm.iter().enumerate() { f[i] += 1.0 / (60.0 + r as f32); }
    for (r, &i) in argsort(t1).iter().enumerate() { f[i] += 1.0 / (60.0 + r as f32); }
    argsort(&f)[0]
}

/// 1 − the normalised entropy of a tick's candidate scores (the CTM paper's
/// certainty).
fn certainty(sc: &[f32]) -> f32 {
    let z: f32 = sc.iter().sum::<f32>().max(1e-12);
    let h: f32 = sc.iter().map(|&x| { let p = (x / z).max(1e-12); -p * p.ln() }).sum();
    1.0 - h / (sc.len() as f32).ln()
}

/// The candidates' scores from one tick's attention `[M × c]`: each line's
/// rows' attention, mean over slots (the question's rows get none).
fn cand_scores(a: &[f32], spans: &[(usize, usize)], c: usize) -> Vec<f32> {
    let m = a.len() / c;
    spans.iter().map(|&(s, e)| (0..m).map(|h| (s..e).map(|j| a[h * c + j]).sum::<f32>()).sum::<f32>() / m as f32).collect()
}
