//! C1 (ctm-lm.md §16): teach the rider what to hold. The brain perceives a
//! whole timeline as lived (session by session, chunk by chunk, its state
//! carried through), and its final slots are what the frozen LM reads when a
//! question comes with nothing else in context. Teacher: the LM reading the
//! lived conversations before the cue (E9/E11's recipe); off-cue replay
//! (filler, teacher = the plain LM) keeps the slots quiet where nothing is
//! asked (D6). The gradient reaches the slots through the frozen upper
//! blocks (`kv_student_row_grads`) and the brain through its tape.
//!   cargo run --release -p modgrad-lm-memory-bench --bin c1_rider_train
//!   C1_STEPS (400), C1_SEED (0), C1_POINTER (1), C1_GATE (-2), C1_TEMP (0.1), C1_SHORT (0), C1_CHAT (0), C1_SLOTS (8), C1_NOEVAL=1 (timing smoke)
//!
//! PRE-REGISTERED (written 2026-10-19, before the first run):
//! - SmolLM2-360M bf16, block 22, chunk 32, 4 ticks, 8 slots, CTM + CMM
//!   (the C0 rider). Training: `training_timeline` 0–159 (vocabulary
//!   disjoint from E8's); per step one timeline, 2 questions and 1 filler;
//!   Adam 1e-3 on every brain parameter.
//! - Evaluation (C0's): E8 dev worlds 0–7, cue-only context, 4-way
//!   calibrated. RIDER (trained); SHUF (the same brain's slots from another
//!   dev world: memory or habit?). C0 gives NONE / RIDER-untrained /
//!   RETRIEVE / ROWS for the band.
//! - Structural limit: a pointer slot holds blends of rows it chose while
//!   perceiving, without knowing the question; 8 slots for ≈ 60 turns. It
//!   cannot reach ROWS (the answer's own turn handed over); a partial lift
//!   over NONE that SHUF does not have is the win.
//! - Logged from step 0 (the pilot's two failure modes): the mean gate on
//!   chunks, and the pointer attention entropy (÷ ln c; 1 = uniform).
//! - SMALL WIN if RIDER − SHUF ≥ 5 points overall.
//! - AMENDED before any run (2026-10-19, after C0: blends of more than a
//!   few rows are read poorly): pointer temperature 0.1, so each slot starts
//!   near one row; entropy then starts low and the log watches it not
//!   collapse to a fixed row.
//! - Predictions: RIDER ≈ NONE + 8; SHUF ≈ NONE + 2; gate moves away from
//!   σ(−2) on fact chunks; entropy falls from ≈ 0.99 to ≈ 0.8.
//!
//! RESULT (2026-10-19, seed 0, temperature 0.1): SMALL WIN: NO. All
//! (4-way): NONE 24.2, RIDER 23.8, SHUF 20.7 (RIDER − SHUF +3.1). Training
//! loss 1.76 → 1.30 per item (the log lines before 399 print sums of 25,
//! a logging bug since fixed); the gate never moved (0.10–0.13, the
//! pilot's failure mode one) while the pointer went one-hot (entropy 0.22
//! → 0.04). With a flat gate of ≈ 0.12 a slot keeps ≈ 0.88ⁿ of what it
//! held n chunks ago, so after a 30-chunk timeline it holds the last few
//! chunks; the loss gain is not memory of the timeline. Predictions:
//! RIDER ≈ NONE + 8 (no), SHUF ≈ NONE + 2 (−3.5), gate moves (no),
//! entropy ≈ 0.8 (0.04: the temperature amendment changed the start).
//!
//! PRE-REGISTERED C2 (2026-10-19, before running; C1_SHORT=1): can a
//! trained CTM carry ONE conversation into the frozen LM? Per question the
//! brain perceives only the sessions holding its answer (the teacher's
//! context, 2–4 chunks), from a fresh state; training as C1 with one
//! question and one filler per step. Evaluation per question (fresh brain,
//! its lived sessions); SHUF = the same question index's slots from the
//! next dev world (a different conversation). C0's ROWS (98.8) is the
//! ceiling, NONE 24.2 the floor. SMALL WIN if RIDER − SHUF ≥ 5 and RIDER ≥
//! NONE + 10. Also run untrained (C1_STEPS=0) as the start point.
//! Predictions: untrained RIDER ≈ 35 (sharp pointers on the fact rows),
//! trained ≈ 55, SHUF ≈ 22: YES.
//!
//! RESULT C2 (2026-10-19, seed 0): SMALL WIN: YES. All (4-way): NONE 24.2;
//! untrained RIDER 46.1 (SHUF 27.3); trained RIDER 59.4, SHUF 22.3 (+37.1
//! over SHUF, +35.2 over NONE). Per kind, trained: Current 41.7, Previous
//! 64.6, When 91.7 (untrained 25.0), Where 64.6, Alias 46.9, Lure 34.4
//! (untrained 59.4 — one seed, trades away). Loss 1.46 → 1.01; this time
//! the gate learned (0.12 → 0.22) and the pointer stayed sharp (≈ 0.05).
//! A trained CTM measurably moves the frozen LM: over a conversation it
//! perceived, with nothing but the question in context. Predictions:
//! untrained ≈ 35 (46.1), trained ≈ 55 (59.4), SHUF ≈ 22 (22.3).
//!
//! PRE-REGISTERED C3 (2026-10-19, before running; C1_SHORT=1 C1_CHAT=1):
//! C2 in the format ctm_chat speaks. Turns are "User: …" lines, the
//! teacher's cue and the evaluation prompt "User: {q}\nAssistant: …".
//! In chat, C2's brain steers the LM but garbles the answer ("On the left
//! side of the horse."). 4-way as C2, plus open generation: is the gold
//! value in the first 12 generated tokens (greedy)? SMALL WIN (4-way) as
//! C2; OPEN WIN if open RIDER − SHUF ≥ 10. Predictions: 4-way RIDER ≈ 55,
//! SHUF ≈ 22; open NONE ≈ 3, RIDER ≈ 20, SHUF ≈ 3: both YES.
//!
//! RESULT C3 (2026-10-19, seed 0): SMALL WIN: NO by C2's full bar (RIDER
//! − SHUF +8.2 passes, RIDER − NONE +8.6 < 10; the printed verdict checks
//! only the first). 4-way: NONE 23.4, RIDER 32.0 (Where 60.4), SHUF 23.8.
//! OPEN WIN: NO — gold in the first 12 tokens: NONE 2.0, RIDER 1.6, SHUF
//! 1.6. The gate stayed flat (0.12) in this format. Eight one-token slots
//! steer the LM but cannot spell a value (E12 spoke 81% with whole turns).
//! Predictions: 4-way RIDER ≈ 55 (32.0), open RIDER ≈ 20 (1.6).
//!
//! PRE-REGISTERED C4 (2026-10-19, before running; C1_SHORT=1 C1_CHAT=1
//! C1_SLOTS=32): capacity. C3 with 32 slots (core width 256 so each slot's
//! sync group has 8 neurons). Same bars as C3, with the full C2 bar
//! enforced in the verdict. Predictions: 4-way RIDER ≈ 45, open ≈ 8: 4-way
//! YES, open NO.
//!
//! RESULT C4 (2026-10-19, seed 0): SMALL WIN: YES; OPEN WIN: YES. 4-way:
//! NONE 23.4, RIDER 68.4 (Current 45.8, Previous 62.5, When 93.8, Where
//! 100, Alias 28.1, Lure 65.6), SHUF 26.2. Open generation, gold in the
//! first 12 tokens: NONE 2.0, RIDER 28.5 (When 58.3, Lure 43.8, Previous
//! 35.4; Where 4.2), SHUF 5.5. Capacity was the bottleneck: 8 one-token
//! slots steer, 32 let the LM say the value. The gate stayed ≈ 0.12 (short
//! episodes need little holding). Predictions: 4-way 45 (68.4), open 8
//! (28.5): both better than predicted.
//!
//! PRE-REGISTERED C5 (2026-10-20, before running; every arm C1_SHORT=1
//! C1_CHAT=1, C4's setup unless named): which kind of "larger" carries C4?
//! New knobs C1_CORE (core width), C1_TICKS, C1_BANK (CMM bank rows),
//! C1_STATIC, and C4's evaluation plus LIVE.
//! - STATIC is pooling without a brain: the pointer queries are learned
//!   per-slot constants (the query bias, started N(0,1) from seed 0x57A71C)
//!   over the learned key projection; the correction and the gate are
//!   constants (their readouts of the CTM's sync state held at 0). Nothing
//!   the slots hold depends on the CTM.
//! - LIVE: the same dev episodes lived as the zish feat lives them, each
//!   "User: …" line answered by the LM through the slots (12 tokens) and
//!   the line and reply perceived (header lines as is). Live chat (one
//!   example, 2026-10-20) answered "When does Anna move?" with "When the
//!   bus comes"; LIVE measures that gap on the benchmark.
//! - Arms, in queue order: N (m32 seed 1: the noise floor; |N − C4| on
//!   4-way and open is what a single-seed difference must beat); STATIC
//!   (m32); M64 (core 512); M128 (core 1024); WIDE (m32, core 1024); T16
//!   (m32, 16 ticks); BANK (m32, bank 64); LONG (m32, 2000 steps).
//! - Readings: STATIC within the noise floor of C4 on 4-way and open → the
//!   slot write carries C4 and the CTM has not earned its place yet (a
//!   measured negative; its job must be the holding C1 failed at). WIDE,
//!   T16 or BANK beyond the floor → the recurrent part scales. M64/M128
//!   beyond the floor and STATIC tracking them → capacity is copying room.
//! - Not in C5: the LM axis (360M → 3B, same brain) is C6.
//! - Predictions: N ≈ C4 ± 5; STATIC 4-way ≈ 60, open ≈ 20 (most of C4,
//!   the pointer does the work); M64 4-way ≈ 75, open ≈ 40; M128 ≈ M64
//!   (diminishing); WIDE, T16, BANK ≈ C4 (within noise); LONG 4-way ≈ 75,
//!   open ≈ 35; LIVE well below RIDER in every arm (open ≈ 10: replies
//!   overwrite what the gate holds).
//!
//! RESULT C5 N (2026-10-20, m32 seed 1): 4-way NONE 23.4, RIDER 73.4,
//! SHUF 25.0, LIVE 39.1; open NONE 2.0, RIDER 27.0, SHUF 3.9, LIVE 2.0.
//! Noise floor against C4 (seed 0): 4-way 5.0, open 1.5. LIVE keeps a
//! little of the 4-way lift and none of the open one: lived line by line,
//! as the feat lives it, the brain hands the LM nothing it can say. Gate
//! 0.148 at the end.
//!
//! RESULT C5 STATIC (2026-10-20, m32 seed 0): 4-way NONE 23.4, RIDER 66.4,
//! SHUF 27.0, LIVE 32.4; open RIDER 19.5, SHUF 3.9, LIVE 1.2. Against C4:
//! 4-way −2.0 (inside the 5.0 floor), open −11.4 (beyond the 1.5 floor).
//! Constant pointer queries over the learned keys carry the 4-way lift;
//! the CTM-driven write carries about a third of the open one (Where 0.0
//! vs C4's 6.2, Current 10.4 vs 18.8). Predictions (60 / 20): right.
//!
//! RESULT C5 M64 (2026-10-20, 64 slots, core 512): 4-way RIDER 59.4 (C4
//! 68.4), SHUF 24.2, LIVE 32.8; open RIDER 24.6 (C4 30.9), SHUF 3.5, LIVE
//! 1.6. Doubling the slots is worse by 9.0 on 4-way (beyond the 5.0 floor),
//! Where 37.5 from 100: on 2–4-chunk episodes more slots are more rows to
//! blend away from the one that answers. Predictions (75 / 40): wrong.
//! RESULT C5 M128 (128 slots, core 1024): 4-way RIDER 66.8, SHUF 26.6,
//! LIVE 31.6; open 23.8. Within the floor of C4 on 4-way (−1.6), −7.1 on
//! open: past 32 slots the gate brain gains nothing on short episodes.
//! RESULT C5 WIDE (32 slots, core 1024): 4-way 59.0, open 10.9 (C4 68.4 /
//! 30.9): worse beyond the floor. RESULT C5 T16 (16 ticks): 57.8 / 16.0:
//! worse. A wider core or more thinking per chunk, trained 400 steps on the
//! same 160 timelines, makes less of the same task. Predictions (WIDE, T16
//! ≈ C4): wrong in direction.
//! RESULT C5 BANK (CMM bank 64 rows): 4-way 59.8, open 19.9: worse than C4
//! (−8.6 / −11.0). RESULT C5 LONG (2000 steps): 4-way 55.9, open 19.9,
//! training loss 0.568 (C4 0.87): overfit, as C6b on 3B — When falls from
//! 93.8 to 18.8 while Where rises. C5 READING: no "larger" carries C4 on
//! this data. Slots, core width, ticks, bank and steps beyond C4 all lose;
//! the CTM write earns a third of open (STATIC). Predictions: BANK ≈ C4
//! (wrong), LONG 75 / 35 (wrong).
//!
//! PRE-REGISTERED C6 (2026-10-20, before running): the LM axis. C4's setup
//! (C1_SHORT=1 C1_CHAT=1 C1_SLOTS=32, seed 0) on SmolLM3-3B: moments after
//! block 25, read into 26–35, latent at 30 (E20's), weights resident on the
//! GPU (C1_GPU=1, bf16 activations there). Same bars and LIVE as C5; the
//! 3B NONE / SHUF are its own. Question: does a bigger reader make more of
//! the same brain's slots (J2: 360M does not treat injected memory as its
//! own)? Compared with C4 on RIDER − NONE (4-way and open), beyond C5's
//! noise floor. Predictions: NONE 4-way ≈ 30, open ≈ 5 (3B knows more
//! priors); RIDER 4-way ≈ 75, open ≈ 45; LIVE open ≈ 20: a larger lift
//! than C4 on open generation, the same on 4-way.
//!
//! RESULT C6 (2026-10-20): SMALL WIN: YES; OPEN WIN: NO; no larger lift
//! than C4. 4-way NONE 21.1, RIDER 49.6 (When 68.8, Where 77.1), SHUF
//! 25.4, LIVE 42.6; open NONE 1.2, RIDER 7.8, SHUF 2.3, LIVE 2.0 (C4:
//! 68.4 / 28.5). Final loss 1.37 (360M: 0.87): the same brain, 400 steps,
//! fitting a reader twice as wide, is likely undertrained; LIVE loses less
//! of the 4-way lift than on 360M (−7 vs −34). Predictions: RIDER 75
//! (49.6), open 45 (7.8): wrong in direction.
//!
//! PRE-REGISTERED C6b (2026-10-20, before running): C6 with 2000 steps
//! (C1_STEPS=2000), STREAM measured too (C9). Undertrained if RIDER 4-way
//! ≥ C6 + 10 or open ≥ C6 + 10. Predictions: 4-way ≈ 62, open ≈ 18: YES.
//!
//! RESULT C6b (2026-10-20): NOT undertrained; worse. 4-way NONE 21.1,
//! RIDER 29.7 (C6 49.6), SHUF 24.2, LIVE 25.8, STREAM 29.3; open RIDER
//! 5.5, SHUF 1.2, STREAM 3.9. SMALL WIN: NO (+5.5 over SHUF). Training loss
//! fell to 0.888 (C6 1.37) while dev fell to near chance, and the pointer
//! entropy went to 0.009 (C6 ≈ 0.07): five times the steps over the 160
//! training timelines fits them, not the skill (each question episode seen
//! ≈ 2–3 times). C6's gap to 360M is not steps. Predictions (62 / 18):
//! wrong.
//!
//! PRE-REGISTERED C7 (2026-10-20, before running; C1_REPLIES=1, C4's setup
//! otherwise): train on conversations as they are lived. Every "User: …"
//! line of an episode is followed by "Assistant: <the plain LM's own
//! 12-token reply to that line>" — in the brain's percepts, in the
//! teacher's context and in the RIDER evaluation. The live demo failed
//! where the brain perceived its own replies, which it never saw in
//! training. LIVE (slot-conditioned replies, as the zish feat) is the test.
//! - WIN if LIVE open ≥ C5 N's LIVE open + 10 and RIDER 4-way stays within
//!   C5's noise floor of C4.
//! - Predictions: RIDER 4-way ≈ 65, open ≈ 25; LIVE open ≈ 22 vs N's ≈ 10;
//!   the gate rises above 0.12 (replies are chunks to hold through): YES.
//!
//! RESULT C7 (2026-10-20, seed 0): WIN: NO. 4-way NONE 23.4, RIDER 43.4
//! (When 29.2, from C4's 93.8), SHUF 22.7, LIVE 32.0; open RIDER 6.6, SHUF
//! 1.2, LIVE 3.5. Voicing the episodes made them longer, and the brain
//! could not hold the facts through the replies (gate 0.13): the C1
//! failure again, not a format fix. Predictions: RIDER 65 (43.4), LIVE
//! open 22 (3.5), gate rises (barely: 0.12 → 0.13).
//!
//! PRE-REGISTERED C9 (2026-10-20, before running; C1_LOAD, no training):
//! why LIVE fails. A persistent slot is set outright by the first chunk
//! and written ≈ 12% by each after, and LIVE perceives every line as its
//! own chunk, so the session header ("On Monday, at the office") fills
//! every slot and the facts barely enter. STREAM hears the episode as one
//! stream (`Rider::hear`: whole 32-token chunks wherever they fall, the
//! replies generated from the slots plus the unperceived tail), flushed at
//! the episode's end. Brains: C4 (seed 0) and C5 N (seed 1); weights on
//! the GPU, so LIVE and STREAM are compared within each run.
//! - FIXED if STREAM open ≥ LIVE open + 10 on both brains.
//! - Predictions: STREAM 4-way ≈ 60, open ≈ 15; LIVE as C5 N: FIXED.
//!
//! RESULT C9 C4 (2026-10-20): STREAM open 14.5 vs LIVE 1.2 (+13.3), 4-way
//! 59.4 vs 31.6 (RIDER 68.4 / 30.9 in the same run). On this brain the
//! streaming hear recovers half the open lift that line-by-line living
//! lost. N: STREAM open 16.0 vs LIVE 3.9 (+12.1), 4-way 62.1 vs 39.5
//! (RIDER 73.0 / 28.1). FIXED on both brains. Streaming keeps 4-way within
//! ≈ 10 of RIDER and about half its open score: the remaining gap is the
//! replies (12 tokens each) the brain hears between the facts.
//! Predictions (60 / 15): right.
//!
//! PRE-REGISTERED C8 (2026-10-20, before running; C1_HORIZON=h, C4's setup
//! otherwise): holding. C2–C4 episodes are 2–4 chunks, so the brain never
//! had to keep anything (the gate never left 0.12). Now the answer's
//! episode sits at a random place among h − 1 other conversations (other
//! training timelines' question episodes; at evaluation, other dev worlds'
//! at a fixed place per question), all perceived in order from one fresh
//! state; the teacher still reads only the answer's episode. At a flat
//! write fraction g a fact k chunks back keeps ≈ (1 − g)^k; to hold across
//! 8 conversations (≈ 25 chunks) the gate must close on what does not
//! matter and open on what does.
//! - Arms: H2, H4, H8 (32 slots). LIVE as C5 (all h episodes lived).
//! - HOLDS at h if RIDER − SHUF ≥ 10 (4-way); the reading is how the lift
//!   falls with h, and whether the gate spreads (logged mean ≠ 0.12).
//! - Predictions: RIDER 4-way H2 ≈ 58, H4 ≈ 48, H8 ≈ 38 (SHUF ≈ 24
//!   throughout); open H2 ≈ 20, H8 ≈ 8; HOLDS at 2 and 4, not at 8; the
//!   mean gate falls below 0.10 (closing on distractors).
//!
//! RESULT C8 H2 (2026-10-20, seed 0): HOLDS at 2 (RIDER − SHUF +16.8),
//! barely. 4-way NONE 23.4, RIDER 37.5 (When 16.7 from C4's 93.8), SHUF
//! 20.7, LIVE 27.3; open RIDER 6.2, SHUF 1.2, LIVE 1.6. One other
//! conversation in the stream takes 31 of C4's 45-point lift. The gate
//! rose (0.119 → 0.134) instead of closing: it learned to write more, not
//! to choose. Predictions: 4-way 58 (37.5), open 20 (6.2), gate < 0.10
//! (0.134): wrong.
//!
//! RESULT C8 H4 (2026-10-20): does NOT hold at 4 (RIDER − SHUF +9.4). 4-way
//! RIDER 30.9, SHUF 21.5, LIVE 23.0; open RIDER 3.5. The gate fell a
//! little (0.115) but the lift is gone: the curve is 45 (H1), 14 (H2), 7
//! (H4) points over NONE. Predictions: H4 ≈ 48 (30.9), HOLDS at 4: wrong.
//! RESULT C8 H8: no lift at all (RIDER 30.1, SHUF 31.6, −1.6; open 3.1 =
//! SHUF). The gated brain holds nothing across 8 conversations. Curve over
//! NONE: 45 (H1), 14 (H2), 7 (H4), 7 (H8, all of it at SHUF's level).
//! Predictions: H8 ≈ 38 (30.1), HOLDS at 2 and 4 (only 2): wrong.
//!
//! PRE-REGISTERED C10 (2026-10-20, before running): why H2 loses the lift.
//! - D (C1_LOAD=h2 brain, no training, LIVE off): RIDER split by the
//!   answer's place (first / second of the two conversations), and the
//!   per-slot gate after the first chunk binned by tenths. ADMISSION if
//!   place 0 − place 1 ≥ 15 (4-way): the other conversation's first chunk
//!   sets every slot and the answer's facts enter at ≈ 13% per chunk.
//!   BLENDING if |place 0 − place 1| < 15: slots are degraded either way,
//!   and with the gate unimodal (≥ 80% of values in one or two adjacent
//!   tenths) the soft interpolation of two LM states — which C0 found the
//!   LM cannot read — is the suspect.
//! - Size: H2 with 64 and 128 slots (C1_SLOTS, core 8·M), 400 steps,
//!   C1_GPU=1. CAPACITY if RIDER 4-way at 64 or 128 ≥ H2 + 15 (both
//!   conversations fit); else write policy.
//! - Predictions: D shows BLENDING (place gap < 15, gate unimodal around
//!   0.1–0.2); M64 ≈ 42, M128 ≈ 44: not CAPACITY.
//!
//! RESULT C10 D (2026-10-20, GPU; RIDER 35.5 / open 5.9 here vs 37.5 / 6.2
//! on CPU): BLENDING. Place 0 (answer's conversation first) 4-way 40.6,
//! open 10.9; place 1: 30.5, 0.8 — gap 10.1 < 15. Gate after the first
//! chunk: 90.2% of per-slot values in [0, 0.2) (25.3 / 64.9), none above
//! 0.5 but 2.9%: unimodal, every slot fading a little every chunk. The
//! answer's facts are lost whichever side the other conversation is on.
//! RESULT C10 M64 (64 slots, H2): 4-way 50.8 (+13.3 over H2, under the 15
//! bar), open 10.9; place 0 64.1 vs place 1 37.5. Room helps hold what came
//! first, not admit what comes second: not CAPACITY.
//! RESULT C10 M128 (128 slots, H2): 4-way 50.4, open 16.0; place 0 61.7 /
//! 25.8, place 1 39.1 / 6.2. Same as M64 (+12.9 over H2): not CAPACITY.
//! Doubling again buys nothing on 4-way; the gate still blends (88% of
//! values under 0.2). The keep write at 32 slots (55.1 / 22.7) beats both.
//! Predictions: BLENDING (right), M64 ≈ 42 (50.8: more help than predicted).
//!
//! PRE-REGISTERED C11 (2026-10-20, before running; C1_KEEP=1, C4's setup
//! otherwise, C1_GPU=1): the keep write. From the second chunk on each
//! slot's previous content is one more candidate in its own pointer
//! softmax (temperature 0.1, a learned per-slot bias from 0), replacing
//! the gate: a slot holds or takes a row near-wholly. At init about half
//! the slots are rewritten per chunk (logged "gate" = share not kept,
//! 0.55 at step 0 on H2).
//! - Arms: K1 (no horizon: must not break C4), K2 (C1_HORIZON=2).
//! - KEEPS if K2 RIDER 4-way ≥ C8 H2 + 10 (47.5) and K1 within C5's noise
//!   floor of C4 on 4-way (≥ 63.4).
//! - Predictions: K1 4-way ≈ 66, open ≈ 25; K2 4-way ≈ 50, open ≈ 12: KEEPS;
//!   the logged share falls to ≈ 0.2.
//!
//! RESULT C11 K2 (2026-10-20): 4-way RIDER 55.1 (C8 H2 37.5: +17.6, bar
//! 47.5 passed), SHUF 25.4; open RIDER 22.7 (H2 6.2), SHUF 5.1: OPEN WIN.
//! The place gap is gone (place 0: 57.0 / 21.9; place 1: 53.1 / 23.4). The
//! share not kept, per slot after the first chunk, is bimodal: 55.6% in
//! [0, 0.1), 31.8% in [0.9, 1] — slots hold or replace, they no longer
//! fade. The mean share fell (0.55 → 0.30 by step 399, not to 0.2). With 32
//! slots it beats C10's 64-slot gate brain (50.8 / 10.9).
//! RESULT C11 K1 (2026-10-20): KEEPS: YES. Without a horizon the keep write
//! beats C4 beyond the noise floor: 4-way RIDER 74.6 (C4 68.4), SHUF 23.8;
//! open 37.9 (C4 30.9; When 89.6). And it closes C5's live gap: LIVE 71.9
//! / 35.2 (C4 brain: 31.6 / 1.2), STREAM 69.9 / 31.2. Per-line living hurt
//! only because a gated slot is filled by the first chunk and then fades;
//! a keep slot replaces the header line when the facts arrive. Share not
//! kept: 70.0% in [0, 0.1), 18.3% in [0.9, 1]. Predictions: K1 66 / 25
//! (74.6 / 37.9), K2 50 / 12 (55.1 / 22.7): KEEPS, both beaten.
//!
//! PRE-REGISTERED C12 (2026-10-20, before running; C1_KEEP=1, C1_GPU=1,
//! LIVE off): how far the keep write holds, and whether slots then pay.
//! - Arms: K4 (H4, 32 slots), K8 (H8, 32 slots), K4M64 (H4, 64 slots).
//! - HOLDS at h if RIDER − SHUF ≥ 10 (4-way), as C8; compared with C8 H4
//!   (30.9 / 3.5) and H8. SIZE PAYS if K4M64 4-way ≥ K4 + 10.
//! - Predictions: K4 4-way ≈ 45, open ≈ 14 (HOLDS; C8 H4 did not); K8 ≈ 35,
//!   open ≈ 7 (HOLDS barely); K4M64 ≈ 52, open ≈ 18: SIZE PAYS once the
//!   write chooses.
//!
//! RESULT C12 K4 (2026-10-20): does NOT hold at 4 with 32 slots (RIDER 25.8,
//! SHUF 22.7, +3.1; open 5.5), below the gated C8 H4 (30.9). By place:
//! 14.1, 28.1, 21.9, 39.1 — recency: 32 keep slots are rewritten by every
//! conversation (share not kept 0.22; 19.9% of values in [0.9, 1]) and the
//! last one wins.
//! RESULT C12 K4M64: HOLDS at 4 with 64 slots (RIDER 37.5, SHUF 22.3,
//! +15.2; open 9.0) and evenly (places 34.4, 35.9, 40.6, 39.1). SIZE PAYS:
//! +11.7 over K4. With a write that chooses, slots are capacity again (the
//! gate brain gained nothing from 64 → 128, C10). Predictions: K4 45 (25.8,
//! wrong), K4M64 52 (37.5), SIZE PAYS (right).
//! RESULT C12 K8 (32 slots, H8): does NOT hold (RIDER 26.2, SHUF 31.2,
//! −5.1; open 3.9): no place above 37.5. As expected after K4: 32 slots
//! carry about two conversations. Predictions: K8 ≈ 35, HOLDS barely: wrong.
//!
//! PRE-REGISTERED C12b (2026-10-20, before running): the size curve under
//! the keep write. K4M128 (H4, 128 slots, core 1024) and K8M128 (H8, 128).
//! SIZE PAYS AGAIN if K4M128 4-way ≥ K4M64 + 5 (C5's noise floor).
//! Predictions: K4M128 ≈ 45, open ≈ 13; K8M128 holds (≥ SHUF + 10), ≈ 35.
//! RESULT C12b K4M128 (H4, 128 slots, core 1024): SIZE PAYS AGAIN: NO.
//! 4-way 32.8 (K4M64 37.5), SHUF 24.2 (+8.6: does not hold by C8's bar);
//! open 5.9. Even across places (29.7–35.9): no recency, just less. The
//! 128-slot brain has 4× the core of K4M64 and the same 400 steps and data;
//! with C5 WIDE / T16 / M64 and C6b, every brain larger than the task needs
//! does worse here — the data and steps, not the architecture, set the size.
//! RESULT C12b K8M128 (H8, 128 slots): does NOT hold (RIDER 30.5, SHUF
//! 31.6; open 6.2 = SHUF). Predictions: K4M128 45 (32.8), K8M128 holds
//! (no): wrong. The keep write's size curve on this data: H4 holds at 64
//! slots only; H8 holds at none of 32 / 128.
//!
//! PRE-REGISTERED ORACLE (2026-10-20, before running; C1_LOAD, no
//! training): the ceiling. ORACLE answers with no brain and the episode's
//! text in the prompt (all h conversations under a horizon) — what the
//! teacher sees. Run on K1 (keep, H1) and K4M64 (keep, H4, 64 slots).
//! - HEADROOM if ORACLE − RIDER ≥ 15 (open) on K1: the memory, and its
//!   learning signal, are the limit. NEAR CEILING if < 15: the reader is.
//! - Predictions: ORACLE 4-way ≈ 85, open ≈ 55 at H1 (HEADROOM: +17);
//!   at H4 ≈ 75 / 40.
//! RESULT ORACLE K1: HEADROOM. ORACLE 4-way 87.1, open 67.2 vs RIDER 74.6 /
//! 37.9 (+29.3 open, bar 15). The reader can answer two thirds of the
//! questions from the episode; the slots give it a little over half of
//! that. Where is the reader's own weak spot (ORACLE open 43.8), Alias the
//! 4-way one (59.4). Predictions (85 / 55): right on 4-way, open higher.
//! RESULT ORACLE K4M64: with all four conversations in its prompt the 360M
//! reader itself manages only 48.8 / 30.1 (RIDER 37.5 / 9.0): four other
//! lives in context confuse it nearly as much as they cost the memory on
//! 4-way. The teacher reads only the answer's conversation (K1's ORACLE,
//! 87.1 / 67.2), so the training target stays above both. Predictions
//! (75 / 40): wrong — the reader, not only the memory, is weak at H4.
//!
//! PRE-REGISTERED R1 (2026-10-20, before running): the keep write's two
//! wins on a second seed (C1_SEED=1). K1s1 (keep, H1, 32 slots; CPU) and
//! K4M64s1 (keep, H4, 64 slots; GPU). REPLICATES if K1s1 4-way ≥ 68.4 + 5
//! and open ≥ 30.9 + 1.5 (beats C4 by the floor), and K4M64s1 holds (RIDER
//! − SHUF ≥ 10). Predictions: K1s1 ≈ 73 / 36, K4M64s1 ≈ 36: REPLICATES.
//!
//! RESULT R1 (2026-10-20): PARTLY. K1s1: 4-way 66.8, open 31.6 (ORACLE
//! 87.9 / 62.9) — does NOT beat C4 (bar 73.4 / 32.4). Over two seeds the
//! keep write at H1 is 70.7 / 34.8 and the gate (C4, N) 70.9 / 29.0: equal
//! on 4-way, keep ahead ≈ 6 on open. K11's "beats C4" was seed 0. K4M64s1
//! holds: RIDER 31.2, SHUF 18.8 (+12.5), open 7.4; by place 43.8, 25.0,
//! 29.7, 26.6 (the first conversation favoured). What stands on two seeds:
//! the keep write holds at H4 with 64 slots where the gate did not (C8 H4
//! +9.4, one seed). K2's gain over the gate (55.1 vs 37.5) and K1's LIVE
//! (71.9 / 35.2) are still one seed each. Predictions: wrong on K1.
//!
//! PRE-REGISTERED R2 (2026-10-20, before running): the remaining one-seed
//! claims on seed 1. K2s1 (keep, H2, 32 slots, trained; GPU): REPLICATES
//! if 4-way ≥ C8 H2 + 10 (47.5). K1s1 LIVE (C1_LOAD of R1's K1s1 brain,
//! LIVE on; CPU): REPLICATES if LIVE open ≥ C5 N's LIVE open + 10 (12.0).
//! Predictions: K2s1 ≈ 50 (yes), K1s1 LIVE ≈ 62 / 28 (yes).
//!
//! RESULT R2 (2026-10-20): K1s1 LIVE REPLICATES: LIVE 68.0 / 26.6, STREAM
//! 69.5 / 29.3 (C5 N's LIVE 39.1 / 2.0: open +24.6). On both seeds a keep
//! brain lived line by line scores as it does offline — the keep write's
//! firmest result. K2s1 does NOT replicate: 4-way 41.8 (bar 47.5), open
//! 10.2; it holds (SHUF 22.7, +19.1), places 38.3 / 45.3. Two-seed mean at
//! H2: 48.5 / 16.5 vs the gate's one seed 37.5 / 6.2. Predictions: right on
//! LIVE, K2 ≈ 50 (41.8) wrong.
//! STANDING (two seeds): the keep write (a) makes live per-line use work,
//! (b) holds at H2 and at H4 with 64 slots, (c) ties the gate offline at H1.
//!
//! PRE-REGISTERED C13a (2026-10-20, before running; keep write, H4,
//! C1_STEPS=1200): does more data let size pay? C1_TRAIN = number of
//! procedural training timelines (160 through C12; same templates, new
//! names and fact combinations). Arms: CTRL (64 slots, 160 timelines; CPU),
//! D64 (64 slots, 2000; GPU), D128 (128 slots, 2000; GPU).
//! - DATA HELPS if D64 4-way ≥ CTRL + 5 (the noise floor; same steps).
//! - SIZE PAYS WITH DATA if D128 ≥ D64 + 5 (C12b without data: 128 < 64).
//! - Predictions: CTRL ≈ 33 (overfits like LONG), D64 ≈ 42, D128 ≈ 46:
//!   both YES.
//! RESULT C13a: CTRL 29.3 / 2.7 (SHUF 27.3, ORACLE
//! 48.0), D64 31.6 / 7.4 (SHUF 23.0, ORACLE 48.8). DATA HELPS: NO (+2.3, bar
//! +5). Both sit below the 400-step K4M64 (37.5 / 9.0): at 1200 steps the
//! brain overfits whether there are 160 timelines or 2000. Open +4.7 with
//! data, beyond its 1.5 floor; at place 0/4 open 14.1 vs 4.7. Predictions
//! wrong (CTRL 33, D64 42). D128 (9.1M parameters) 32.0 / 6.2 (SHUF 22.3):
//! SIZE PAYS WITH DATA: NO (+0.4). More template data neither lets size pay
//! nor stops the long run's loss; the procedural world is the limit.
//!
//! PRE-REGISTERED C14 (2026-10-20, before running; C1_NOCMM=1, keep write):
//! does the CMM bank earn its place? The CTM runs as itself (`NoMemory`),
//! 530k parameters instead of 930k at 32 slots. Arms: N1 (H1, 32 slots;
//! CPU), N4 (H4, 64 slots; GPU), seed 0, 400 steps, 160 timelines.
//! - CMM EARNS if the keep brain beats NOCMM by ≥ 5 on 4-way: N1 vs K1's
//!   two-seed mean 70.7, N4 vs K4M64's two-seed mean 34.4. DEAD WEIGHT if
//!   NOCMM is within 5 on both.
//! - Predictions: N1 ≈ 69, N4 ≈ 32: DEAD WEIGHT (the LM never reads the
//!   bank, and BANK64 did worse than 8).
//! RESULT C14: N1 42.2 / 18.0 (SHUF 20.3) vs K1's 70.7 / 34.4: −28.5, the
//! bank earns at H1. N4 31.6 / 10.5 (SHUF 25.8) vs K4M64's 34.4: −2.8, within
//! the floor. CMM EARNS (at H1; at H4 both brains are near the floor).
//! Prediction DEAD WEIGHT wrong: the brain without its bank keeps half of
//! what it carries.
//!
//! PRE-REGISTERED C15 (2026-10-20, before running; keep write, H1):
//! natural episodes. C1_DATA = 25 `claude -p` batches of 8 (even Sonnet,
//! odd Haiku; 4–6 sessions of first-person lines, 2 questions of each of 6
//! kinds), the last 16 episodes held out. A question's sessions are the
//! whole episode (~25 lines), not the cited one: the brain must pick the
//! answer out of everything said. Arms: NAT32 (32 slots, CPU), NAT64 (64,
//! GPU), 400 steps, seed 0; XFER (C1_LOAD the procedural K1 brain,
//! keep_m32_chat_short_seed0, evaluated on the held-out episodes).
//! - NATURAL WORKS if NAT32 or NAT64 has SMALL WIN (RIDER − SHUF ≥ 5 and
//!   RIDER − NONE ≥ 10 on 4-way; ~190 questions, s.e. ≈ 3.5).
//! - TRANSFERS if XFER's RIDER − SHUF ≥ 5.
//! - Predictions: ORACLE ≈ 60, NAT32 ≈ 38 vs SHUF ≈ 28 (YES, narrowly),
//!   NAT64 ≈ NAT32, XFER ≈ SHUF (NO: the templates teach their own world).
//! RESULT C15 (192 held-out questions): ORACLE 37.0 / 17.2: the 360M reads
//! a whole natural episode barely above chance (where 15.6, when 37.5).
//! NAT32 24.0 / 1.6 (SHUF 21.9, NONE 23.4), NAT64 26.0 / 0.5 (SHUF 21.4):
//! NATURAL WORKS: NO. XFER 23.4 / 0.5 (SHUF 18.2): TRANSFERS by the letter
//! (+5.2) but RIDER = NONE and SHUF fell below chance; noise, not transfer.
//! Predictions wrong on ORACLE (60) and NAT32 (38). The teacher is the
//! same 360M with the episode in context; at 37% it teaches near noise. On
//! natural text the frozen reader, not the memory, is the limit.
//!
//! PRE-REGISTERED C15b (2026-10-21, before running): the reader axis.
//! Gate: SmolLM3-3B's ORACLE on the same 192 questions (C1_STEPS=0, CPU).
//! If ORACLE ≥ 55, train the 3B rider on the natural episodes (32 slots,
//! 400 steps, GPU) and score it with C15's bars. Prediction: 3B ORACLE ≈ 60,
//! the rider then ≈ 35 vs SHUF 25 (SMALL WIN, narrowly).
//! RESULT C15b gate: 3B ORACLE 44.3 4-way (bar 55): NO by the letter, no
//! training. But its open generation is 47.9 (360M: 17.2; who 87.5, current
//! 62.5): the 3B does read the episodes. The 4-way score fails here, not
//! the reader: `where` is 12.5 for both models, below chance, and 4-way sits
//! under open for the 3B. Free-form candidates of different lengths (a third
//! of Sonnet's distractors never said in the episode) break the
//! prior-corrected log-probability comparison.
//!
//! PRE-REGISTERED C15c (2026-10-21, before running): C15b's training run on
//! the open-generation metric, since 4-way is unreliable on natural
//! candidates. 3B rider, natural episodes, 32 slots, 400 steps, GPU, seed 0.
//! - OPEN WIN if RIDER − SHUF ≥ 10 on open generation (ORACLE 47.9 the
//!   ceiling, NONE 1.0). 4-way reported, not judged.
//! - Prediction: open ≈ 12 vs SHUF ≈ 1: YES, with who and current
//!   leading (the ORACLE's best kinds).
//! RESULT C15c: open RIDER 0.5 = SHUF 0.5 (NONE 1.0, ORACLE 47.9); 4-way
//! 22.9 vs SHUF 23.4. OPEN WIN: NO. Loss 3.44 → 2.85 by step 100, then
//! flat. Prediction wrong. With a reader that can read the episode, 32
//! slots of a ~25-line episode still carry nothing: the slot write cannot
//! select from natural text. That matches E9's MOMENT-ALL (at chance with
//! no index) and C0's RETRIEVE (32.4). The failure is selection, not
//! storage or the reader.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use modgrad_autograd::{Ops, Tape, Tensor};
use modgrad_compute::neuron::SimpleRng;
use modgrad_ctm::cmm::{CmmConfig, CmmMemory, CtmCoreConfig, NoMemory, WorkingMemory};
use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::brain::BrainConfig;
use modgrad_lm_memory::distill::{student_input, teacher, DistillConfig};
use modgrad_lm_memory::keys::LayerStats;
use modgrad_lm_memory::kv_read::{kv_student_row_grads, MomentKvRead};
use modgrad_lm_memory::rider::{Rider, RiderConfig, RiderSpec};
use modgrad_lm_memory::{FrozenLm, LmInputs};
use modgrad_lm_memory_bench::bench::{CALIBRATION, TRAIN_FILLER};
use modgrad_lm_memory_bench::moment_read::{cue, header};
use modgrad_lm_memory_bench::timeline::{timeline, training_timeline, Timeline, KINDS};
use modgrad_traits::optim::{adam_bias_correction, adamw_update};

const CHUNK: usize = 32;

static CHAT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
fn chat() -> bool { CHAT.load(std::sync::atomic::Ordering::Relaxed) }
/// A question as the LM sees it (with the gold answer for a training cue).
fn ask(q: &str, gold: Option<&str>) -> String {
    match (chat(), gold) {
        (true, Some(g)) => format!("User: {q}\nAssistant: {g}"),
        (true, None) => format!("User: {q}\nAssistant:"),
        (false, Some(g)) => cue(q, g),
        (false, None) => format!("Q: {q}\nA:"),
    }
}

/// A question about an episode: its kind (an index into the data's kind
/// names), the gold answer first in `cands`, and the sessions that hold
/// the answer (what the teacher reads).
struct Q { kind: usize, text: String, cands: Vec<String>, sess: Vec<usize> }
/// An episode as lived text, one string per session, in order.
struct Ep { sessions: Vec<String>, qs: Vec<Q> }

/// A line as the brain hears it.
fn said_line(text: &str) -> String { if chat() { format!("User: {text}") } else { text.to_string() } }

/// A procedural timeline as an episode.
fn from_timeline(t: &Timeline) -> Ep {
    let n_s = t.turns.iter().map(|x| x.session).max().unwrap() + 1;
    let sessions = (0..n_s).map(|s| {
        let idx: Vec<usize> = (0..t.turns.len()).filter(|&i| t.turns[i].session == s).collect();
        let h = header(t.turns[idx[0]].day, t.turns[idx[0]].place);
        format!("{h}\n{}\n", idx.iter().map(|&i| said_line(&t.turns[i].text)).collect::<Vec<_>>().join("\n"))
    }).collect();
    let qs = t.questions.iter().map(|q| {
        let mut sess: Vec<usize> = q.resolved.iter().map(|&i| t.turns[i].session).collect();
        sess.sort_unstable();
        sess.dedup();
        Q { kind: KINDS.iter().position(|x| *x == q.kind).unwrap(), text: q.text.clone(), cands: q.candidates.clone(), sess }
    }).collect();
    Ep { sessions, qs }
}

/// C15's kinds: the generated episodes' question kinds.
const NAT_KINDS: [&str; 6] = ["when", "where", "who", "what", "current", "previous"];

/// Generated episodes (`claude -p` batch files in `dir`, file order): each
/// question's sessions are the whole episode, so the brain must pick the
/// answer out of everything that was said. Questions whose candidates
/// repeat, or whose answer the episode never says, are dropped.
fn natural(dir: &str) -> Vec<Ep> {
    let mut files: Vec<_> = std::fs::read_dir(dir).expect("C1_DATA dir").filter_map(|e| e.ok()).map(|e| e.path())
        .filter(|p| p.extension().map_or(false, |x| x == "json")).collect();
    files.sort();
    let mut out = Vec::new();
    for f in files {
        let raw: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&f).expect("read batch")).expect("parse batch");
        for e in raw["structured_output"]["episodes"].as_array().expect("episodes") {
            let sessions: Vec<String> = e["sessions"].as_array().unwrap().iter().map(|s| {
                let lines: Vec<String> = s["lines"].as_array().unwrap().iter().map(|l| said_line(l["text"].as_str().unwrap())).collect();
                format!("On {}, {}.\n{}\n", s["day"].as_str().unwrap(), s["place"].as_str().unwrap(), lines.join("\n"))
            }).collect();
            let all = sessions.concat().to_lowercase();
            let qs = e["questions"].as_array().unwrap().iter().filter_map(|q| {
                let mut cands = vec![q["answer"].as_str()?.trim().to_string()];
                cands.extend(q["distractors"].as_array()?.iter().filter_map(|x| x.as_str()).map(|x| x.trim().to_string()));
                let mut low: Vec<String> = cands.iter().map(|c| c.to_lowercase()).collect();
                if !all.contains(&low[0]) { return None; }
                low.sort();
                low.dedup();
                if low.len() != 4 { return None; }
                let kind = NAT_KINDS.iter().position(|k| Some(*k) == q["kind"].as_str())?;
                Some(Q { kind, text: q["text"].as_str()?.to_string(), cands, sess: (0..sessions.len()).collect() })
            }).collect();
            out.push(Ep { sessions, qs });
        }
    }
    out
}

/// The sessions `sess` of an episode, as lived (the teacher's context).
fn lived(e: &Ep, sess: &[usize]) -> String { sess.iter().map(|&s| e.sessions[s].clone()).collect() }

fn main() {
    // C14: C1_NOCMM=1 runs the CTM without its CMM bank (`NoMemory`).
    if std::env::var("C1_NOCMM").map_or(false, |v| v == "1") { body::<NoMemory>(|_| ()) }
    else { body::<CmmMemory>(|bank| CmmConfig { m_l: bank, blocks: 1, heads: 4, ..Default::default() }) }
}

fn body<M: WorkingMemory>(mem_of: fn(usize) -> M::Config) {
    let env = |k: &str, v: i64| std::env::var(k).ok().and_then(|s| s.parse().ok()).unwrap_or(v);
    let (steps, seed) = (env("C1_STEPS", 400) as usize, env("C1_SEED", 0) as u64);
    let (pointer, gate) = (env("C1_POINTER", 1) == 1, env("C1_GATE", -2) as f32);
    // C2: short episodes — the brain perceives only the sessions holding the
    // question's answer (what the teacher reads), not the whole timeline.
    let short = env("C1_SHORT", 0) == 1;
    let n_slots = env("C1_SLOTS", 8) as usize;
    // C5 (size): core width, ticks per chunk, CMM bank rows; STATIC control.
    let core_d = env("C1_CORE", (8 * n_slots).max(128) as i64) as usize;
    let ticks = env("C1_TICKS", 4) as usize;
    let bank = env("C1_BANK", 8) as usize;
    let fixed = env("C1_STATIC", 0) == 1;
    // C11: the keep write (each slot's previous content a pointer candidate).
    let keep = env("C1_KEEP", 0) == 1;
    let replies = env("C1_REPLIES", 0) == 1;
    let horizon = env("C1_HORIZON", 1).max(1) as usize;
    assert!(horizon == 1 || short, "C1_HORIZON needs C1_SHORT=1");
    // C3: the chat format ctm_chat speaks — turns as "User: …" lines, cues
    // and questions as "User: …\nAssistant: …"; evaluated in open generation too.
    let chat = env("C1_CHAT", 0) == 1;
    CHAT.store(chat, std::sync::atomic::Ordering::Relaxed);
    let temp = std::env::var("C1_TEMP").ok().and_then(|s| s.parse().ok()).unwrap_or(0.1f32);
    // C6 (the LM axis): C1_MODEL, with moment / latent layers C1_LAYER /
    // C1_LATENT (SmolLM3-3B: 25 / 30, E20's), C1_GPU=1 keeps its weights
    // resident (needs --features rocm).
    let name_s = std::env::var("C1_MODEL").unwrap_or_else(|_| "HuggingFaceTB/SmolLM2-360M".into());
    let name = name_s.as_str();
    let big = name.contains("3B");
    let (layer, latent) = (env("C1_LAYER", if big { 25 } else { 22 }) as usize, env("C1_LATENT", if big { 30 } else { 27 }) as usize);
    let snap = hf_cache_snapshot(name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    #[allow(unused_mut)]
    let mut model = load_hf_llama_family_bf16(&snap, 4096, None).unwrap();
    if env("C1_GPU", 0) == 1 {
        #[cfg(feature = "rocm")]
        { let b = model.upload_weights_to_device().expect("upload"); eprintln!("C1_GPU: {:.2} GB resident", b as f64 / 1e9); }
        #[cfg(not(feature = "rocm"))]
        panic!("C1_GPU needs --features rocm");
    }
    let lm = FrozenLm { model, tok, name: name.into() };
    let d = lm.model.config.model_dim.get();
    let calib: Vec<f32> = CALIBRATION.iter().flat_map(|t| lm.token_hidden(&lm.encode(t), latent)).collect();
    let dcfg = DistillConfig { latent: LayerStats::from_rows(latent, &calib, d), w_latent: 1.0, w_kl: 1.0 };
    let read = MomentKvRead::from_model(&lm.model, layer);
    let brain = BrainConfig {
        d_lm: d, heads: 4, d_head: 32, n_action: 64, slots: n_slots, pairs_per_slot: 16, slot_rank: 16,
        persist: true, gate_bias: gate, pointer, ptr_dim: 32, ptr_temp: temp, ptr_keep: keep,
        core: CtmCoreConfig { d_in: 64, d: core_d, m_s: 4, nlm_hidden: 8, n_sync: 8, out_dims: 1, syn_depth: 1 },
    };
    let nocmm = std::env::var("C1_NOCMM").map_or(false, |v| v == "1");
    let bank = if nocmm { 0 } else { bank };
    let mem = mem_of(bank);
    let rcfg = RiderConfig { layer, chunk: CHUNK, ticks };
    let mut rider: Rider<M> = Rider::new(&lm, brain, &mem, rcfg, 0xC1 + seed);
    // C13a: how many procedural training timelines (160 through C12).
    let n_train = env("C1_TRAIN", 160) as usize;
    let data = std::env::var("C1_DATA").ok();
    assert!(data.is_none() || (short && chat), "C1_DATA needs C1_SHORT=1 C1_CHAT=1");
    let size = format!("{}{}{}{}", if core_d != (8 * n_slots).max(128) { format!("d{core_d}_") } else { String::new() }, if ticks != 4 { format!("t{ticks}_") } else { String::new() }, if bank != 8 { format!("b{bank}_") } else { String::new() }, if fixed { "static_" } else { "" }) + if keep { "keep_" } else { "" } + &if horizon > 1 { format!("h{horizon}_") } else { String::new() } + if replies { "voiced_" } else { "" } + &if steps != 400 { format!("s{steps}_") } else { String::new() } + &if n_train != 160 { format!("tr{n_train}_") } else { String::new() } + if data.is_some() { "nat_" } else { "" };
    let out = format!("benchmarks/c1_rider_train/{}{size}{}{}{}{}seed{seed}", if big { "3b_" } else { "" }, if n_slots != 8 { format!("m{n_slots}_") } else { String::new() }, if chat { "chat_" } else { "" }, if short { "short_" } else { "" }, if pointer { "" } else { "free_" });
    if std::env::var("C1_LOAD").is_err() { let _ = std::fs::create_dir_all(&out); }
    println!("C1 rider training, {name}; pointer {pointer} (temperature {temp}), gate bias {gate}, {steps} steps, seed {seed}");

    // C7 (C1_REPLIES=1): conversations voiced as the feat lives them — each
    // "User: …" line followed by the plain LM's own 12-token reply to it
    // (cached per line), for the brain's percepts, the teacher's context and
    // the RIDER evaluation alike. LIVE keeps the slot-conditioned replies.
    let said: std::cell::RefCell<HashMap<String, String>> = Default::default();
    let voice = |text: String| -> String {
        if !replies { return text; }
        let stop = lm.encode("\nUser:");
        text.lines().map(|l| if l.starts_with("User:") {
            let r = said.borrow_mut().entry(l.to_string()).or_insert_with(|| lm.generate(&lm.encode(&format!("{l}\nAssistant:")), &LmInputs::default(), 12, &stop).trim().to_string()).clone();
            format!("{l}\nAssistant: {r}\n")
        } else { format!("{l}\n") }).collect()
    };
    // Percepts of a timeline (frozen side, cached): per chunk the block-22 rows.
    let mut cache: HashMap<(usize, usize), Vec<Vec<f32>>> = HashMap::new();
    let chunked = |texts: &[String]| -> Vec<Vec<f32>> {
        texts.iter().flat_map(|s| lm.encode(s).chunks(CHUNK).map(|c| lm.token_hidden(c, layer)).collect::<Vec<_>>()).collect()
    };
    let percepts = |t: &Ep, qi: Option<usize>| -> Vec<Vec<f32>> {
        match qi {
            None => chunked(&t.sessions),
            Some(qi) => chunked(&[voice(lived(t, &t.qs[qi].sess))]),
        }
    };
    // C15 (C1_DATA=dir): generated episodes instead of procedural timelines;
    // the last C1_DEV of them (default 16) held out for evaluation.
    let (train, dev, kind_names): (Vec<Ep>, Vec<Ep>, Vec<String>) = match &data {
        Some(dir) => {
            let mut all = natural(dir);
            let n_dev = env("C1_DEV", 16) as usize;
            assert!(all.len() > n_dev, "C1_DATA: {} episodes, {n_dev} held out", all.len());
            let dev = all.split_off(all.len() - n_dev);
            (all, dev, NAT_KINDS.iter().map(|k| k.to_string()).collect())
        }
        None => ((0..n_train).map(|w| from_timeline(&training_timeline(w))).collect(), (0..8).map(|w| from_timeline(&timeline(w))).collect(), KINDS.iter().map(|k| format!("{k:?}")).collect()),
    };
    println!("data: {} training episodes ({} questions), {} held out ({} questions){}", train.len(), train.iter().map(|e| e.qs.len()).sum::<usize>(), dev.len(), dev.iter().map(|e| e.qs.len()).sum::<usize>(), data.as_ref().map_or(String::new(), |d| format!(", from {d}")));
    let n_p = rider.store.data.len();
    // STATIC: the slots no longer depend on the CTM. Pointer queries are
    // learned per-slot constants (the query bias, started random), the
    // correction and the gate are constants (their CTM readouts held at 0):
    // learned-query pooling with a learned constant hold.
    let frozen: Vec<std::ops::Range<usize>> = if fixed {
        let names = ["brain.write.ptr.q.w", "brain.write.out.w", "brain.write.gate.w"];
        let r: Vec<_> = rider.store.entries.iter().filter(|e| names.contains(&e.name.as_str())).map(|e| e.offset..e.offset + e.rows * e.cols).collect();
        assert_eq!(r.len(), 3, "STATIC: brain parameter names changed");
        for x in &r { rider.store.data[x.clone()].fill(0.0); }
        let qb = rider.store.entries.iter().find(|e| e.name == "brain.write.ptr.q.b").expect("pointer");
        let mut qr = SimpleRng::new(0x57A71C);
        for v in &mut rider.store.data[qb.offset..qb.offset + qb.rows * qb.cols] { *v = qr.next_normal(); }
        r
    } else { Vec::new() };
    println!("brain: {n_slots} slots, core {core_d}, {ticks} ticks, bank {bank}{}; {n_p} parameters", if fixed { ", STATIC (no CTM in the write)" } else if keep { ", KEEP write" } else { "" });
    // C1_LOAD=dir: evaluate a trained brain (its brain.bin; this build's
    // knobs must match its rider.json), no training.
    let load = std::env::var("C1_LOAD").ok();
    if let Some(dir) = &load {
        let data: Vec<f32> = bincode::deserialize(&std::fs::read(format!("{dir}/brain.bin")).expect("C1_LOAD brain.bin")).expect("decode brain");
        assert_eq!(data.len(), n_p, "C1_LOAD: {dir} is another brain config");
        rider.store.data = data;
        println!("loaded {dir}/brain.bin (no training)");
    }
    let steps = if load.is_some() { 0 } else { steps };
    let (mut m1, mut m2) = (vec![0.0f32; n_p], vec![0.0f32; n_p]);
    let mut rng = SimpleRng::new(0xC1_00 + seed);
    let t0 = Instant::now();
    let (mut lsum, mut gsum, mut esum, mut nlog) = (0.0f32, 0.0f32, 0.0f32, 0usize);
    for step in 0..steps {
        let wi = rng.below(train.len());
        let t = &train[wi];
        let qi = rng.below(t.qs.len());
        let key = (wi, if short { qi } else { usize::MAX });
        let mut ps = cache.entry(key).or_insert_with(|| percepts(t, short.then_some(qi))).clone();
        // C8 horizon: the answer's episode at a random place among
        // horizon − 1 other conversations (other training timelines).
        if horizon > 1 {
            let pos = rng.below(horizon);
            let mut seq = Vec::new();
            for i in 0..horizon {
                if i == pos { seq.extend(ps.iter().cloned()); continue; }
                let wj = (wi + 1 + rng.below(train.len() - 1)) % train.len();
                let qj = rng.below(train[wj].qs.len());
                seq.extend(cache.entry((wj, qj)).or_insert_with(|| percepts(&train[wj], Some(qj))).iter().cloned());
            }
            ps = seq;
        }
        // The brain perceives the whole timeline on a tape.
        let mut tape = Tape::new();
        let leaves = rider.store.lift_tape(&mut tape);
        let mut st = rider.brain.init(&mut tape, &leaves, 1);
        let mut slots = None;
        for h in &ps {
            let n = h.len() / d;
            let x = tape.constant(Tensor::from_slice(h, n, d));
            let co = rider.brain.chunk_out(&mut tape, &leaves, &mut st, &x, 1, n, ticks);
            if let Some(g) = &co.gate { gsum += tape.vals[g.0].data.iter().sum::<f32>() / tape.vals[g.0].data.len() as f32; }
            if let Some(a) = &co.ptr_att {
                let att = &tape.vals[a.0].data;
                let ent: f32 = att.chunks(n).map(|r| -r.iter().map(|p| if *p > 0.0 { p * p.ln() } else { 0.0 }).sum::<f32>()).sum::<f32>() / n_slots as f32;
                esum += if n > 1 { ent / (n as f32).ln() } else { 1.0 };
            }
            nlog += 1;
            slots = Some(co.slots);
        }
        let slots = slots.unwrap();
        let sv = tape.vals[slots.0].data.clone();
        // Loss at the slots: 2 questions + 1 off-cue filler.
        let mut seed_g = vec![0.0f32; sv.len()];
        let mut loss = 0.0;
        let items = if short { 2 } else { 3 };
        for k in 0..items {
            let (c, tg) = if k + 1 < items {
                let q = if short { &t.qs[qi] } else { &t.qs[rng.below(t.qs.len())] };
                let c = lm.encode(&ask(&q.text, Some(&q.cands[0])));
                let tg = teacher(&lm.model, &lm.encode(&voice(lived(t, &q.sess))), &c, &dcfg.latent);
                (c, tg)
            } else {
                let c = lm.encode(TRAIN_FILLER[rng.below(TRAIN_FILLER.len())]);
                let tg = teacher(&lm.model, &[], &c, &dcfg.latent);
                (c, tg)
            };
            let inp = student_input(&lm.model, layer, &[], &c);
            let (parts, dr) = kv_student_row_grads(&lm.model, &read, &sv, &inp, &tg, &dcfg);
            loss += parts.total();
            for (a, b) in seed_g.iter_mut().zip(&dr) { *a += b / items as f32; }
        }
        lsum += loss / items as f32;
        let grads = tape.backward_seeded(slots, &seed_g);
        let mut g = rider.store.collect_grads(&grads, &leaves);
        for x in &frozen { g[x.clone()].fill(0.0); }
        let (bc1, bc2) = adam_bias_correction(0.9, 0.999, (step + 1) as u32);
        adamw_update(&mut rider.store.data, &g, &mut m1, &mut m2, 1e-3, 0.9, 0.999, 1e-8, 0.0, bc1, bc2, 1.0);
        if step % 25 == 0 || step + 1 == steps {
            let k = if step == 0 { 1.0 } else { ((step - 1) % 25 + 1) as f32 };
            eprintln!("step {step}: loss {:.3} | gate {:.3} | pointer entropy {:.3} | {:.1}s/step",
                lsum / k, gsum / nlog.max(1) as f32, esum / nlog.max(1) as f32, t0.elapsed().as_secs_f32() / (step + 1) as f32);
            println!("step {step}: loss {:.3} gate {:.3} entropy {:.3}", lsum / k, gsum / nlog.max(1) as f32, esum / nlog.max(1) as f32);
            lsum = 0.0; gsum = 0.0; esum = 0.0; nlog = 0;
        }
    }
    if load.is_none() { let _ = std::fs::write(format!("{out}/brain.bin"), bincode::serialize(&rider.store.data).unwrap()); }
    let spec = RiderSpec { model: name.into(), layer, chunk: CHUNK, ticks, slots: n_slots, core: core_d, bank, seed: 0xC1 + seed, keep };
    if load.is_none() { let _ = std::fs::write(format!("{out}/rider.json"), serde_json::to_string_pretty(&spec).unwrap()); }

    if env("C1_NOEVAL", 0) == 1 { return; }
    // Evaluation on E8 dev worlds 0–7 (C15: the held-out episodes).
    // Slots per dev world (whole timeline) or per question (short episodes).
    // Per-slot gate values after the first chunk (the first sets the slots
    // outright), binned by tenths: blending (one mode near the mean) or
    // choosing (modes at 0 and 1).
    let mut gate_hist = [0usize; 10];
    let mut perceive = |texts: Vec<String>| -> Vec<f32> {
        rider.reset();
        let mut first = true;
        for s in texts { for c in rider.perceive(&lm.encode(&s)) {
            if !first { for g in &c.gate { gate_hist[((g * 10.0) as usize).min(9)] += 1; } }
            first = false;
        } }
        rider.slots().to_vec()
    };
    // An evaluation episode: the question's sessions, with C8's horizon the
    // sessions of horizon − 1 other dev worlds' questions around them (the
    // answer's place fixed per question).
    let pos_of = |wi: usize, qi: usize| (wi * 7 + qi) % horizon;
    let episode = |wi: usize, qi: usize| -> Vec<String> {
        let own = lived(&dev[wi], &dev[wi].qs[qi].sess);
        if horizon == 1 { return vec![own]; }
        let pos = pos_of(wi, qi);
        let mut others = (1..horizon).map(|i| { let wj = (wi + i) % dev.len(); lived(&dev[wj], &dev[wj].qs[qi % dev[wj].qs.len()].sess) });
        (0..horizon).map(|i| if i == pos { own.clone() } else { others.next().unwrap() }).collect()
    };
    let dev_slots: Vec<Vec<Vec<f32>>> = dev.iter().enumerate().map(|(wi, t)| if short {
        (0..t.qs.len()).map(|qi| perceive(episode(wi, qi).into_iter().map(&voice).collect())).collect()
    } else {
        vec![perceive(t.sessions.clone())]
    }).collect();
    let gh: usize = gate_hist.iter().sum();
    if gh > 0 { println!("per-slot gate after the first chunk, by tenths: {}", gate_hist.iter().map(|c| format!("{:.1}", 100.0 * *c as f32 / gh as f32)).collect::<Vec<_>>().join(" ")); }
    // C5 LIVE (short only): the episode lived as the zish feat lives it —
    // each "User: …" line answered by the LM through the slots (12 tokens),
    // then the line and the reply perceived; header lines perceived as is.
    let live = short && chat && env("C1_LIVE", 1) == 1;
    // (Per line: each line, prompt and reply perceived as chunks of their
    // own, the replies generated from the slots alone — C5's LIVE.)
    let stop = lm.encode("\nUser:");
    let live_slots: Vec<Vec<Vec<f32>>> = if live { dev.iter().enumerate().map(|(wi, t)| (0..t.qs.len()).map(|qi| {
        rider.reset();
        for l in episode(wi, qi).concat().lines() {
            if l.starts_with("User:") {
                let p = lm.encode(&format!("{l}\nAssistant:"));
                let a = lm.generate(&p, &rider.inputs(), 12, &stop);
                rider.perceive(&p);
                let a = lm.encode(a.trim());
                if !a.is_empty() { rider.perceive(&a); }
            } else { rider.perceive(&lm.encode(&format!("{l}\n"))); }
        }
        rider.slots().to_vec()
    }).collect()).collect() } else { Vec::new() };
    // C9 STREAM: the same, heard as one stream ([`Rider::hear`]: whole
    // chunks wherever they fall; replies from the slots and the unperceived
    // tail), flushed when the episode ends — the rider as the feat runs it.
    let stream_slots: Vec<Vec<Vec<f32>>> = if live { dev.iter().enumerate().map(|(wi, t)| (0..t.qs.len()).map(|qi| {
        rider.reset();
        for l in episode(wi, qi).concat().lines() {
            if l.starts_with("User:") { rider.respond(&format!("{l}\nAssistant:"), 12, "\nUser:"); } else { rider.hear(&lm.encode(&format!("{l}\n"))); }
        }
        rider.flush();
        rider.slots().to_vec()
    }).collect()).collect() } else { Vec::new() };
    let slots_for = |wi: usize, qi: usize| -> &Vec<f32> { if short { &dev_slots[wi][qi] } else { &dev_slots[wi][0] } };
    let inp = |rows: &[f32]| LmInputs { kv_prefix: Some(Arc::new(read.prepare(rows))), ..Default::default() };
    let nk = kind_names.len();
    let (mut r_rider, mut r_shuf, mut r_none, mut n) = (vec![0usize; nk], vec![0usize; nk], vec![0usize; nk], vec![0usize; nk]);
    let (mut g_rider, mut g_shuf, mut g_none) = (vec![0usize; nk], vec![0usize; nk], vec![0usize; nk]);
    let (mut r_live, mut g_live) = (vec![0usize; nk], vec![0usize; nk]);
    let (mut r_stream, mut g_stream) = (vec![0usize; nk], vec![0usize; nk]);
    // ORACLE (short only): no brain, the episode's text in the prompt — the
    // teacher's own answer, the ceiling the slots are distilled toward.
    let oracle = short && env("C1_ORACLE", 1) == 1;
    let (mut r_oracle, mut g_oracle) = (vec![0usize; nk], vec![0usize; nk]);
    // C8: RIDER by the answer's place among the horizon's conversations.
    let (mut r_pos, mut g_pos, mut n_pos) = (vec![vec![0usize; nk]; horizon], vec![vec![0usize; nk]; horizon], vec![vec![0usize; nk]; horizon]);
    for (wi, t) in dev.iter().enumerate() {
        for (qi, q) in t.qs.iter().enumerate() {
            let k = q.kind;
            let prompt = lm.encode(&ask(&q.text, None));
            let conts: Vec<Vec<u32>> = q.cands.iter().map(|c| lm.encode(&format!(" {c}"))).collect();
            let prior = lm.score(&prompt, &conts, &LmInputs::default());
            let ok = |s: &[f32]| (1..s.len()).all(|j| s[0] - prior[0] > s[j] - prior[j]);
            r_none[k] += (1..prior.len()).all(|j| prior[0] > prior[j]) as usize;
            let hit = ok(&lm.score(&prompt, &conts, &inp(slots_for(wi, qi)))) as usize;
            r_rider[k] += hit;
            let pq = if short { pos_of(wi, qi) } else { 0 };
            r_pos[pq][k] += hit;
            n_pos[pq][k] += 1;
            // Another world's slots (short: the same question index of the next world).
            let wj = (wi + 1) % dev.len();
            r_shuf[k] += ok(&lm.score(&prompt, &conts, &inp(slots_for(wj, qi.min(dev[wj].qs.len() - 1))))) as usize;
            if chat {
                let stop = lm.encode("\nUser:");
                let said = |i: &LmInputs| lm.generate(&prompt, i, 12, &stop).to_lowercase().contains(&q.cands[0].to_lowercase());
                g_none[k] += said(&LmInputs::default()) as usize;
                let said_r = said(&inp(slots_for(wi, qi))) as usize;
                g_rider[k] += said_r;
                g_pos[pq][k] += said_r;
                g_shuf[k] += said(&inp(slots_for(wj, qi.min(dev[wj].qs.len() - 1)))) as usize;
                if live {
                    r_live[k] += ok(&lm.score(&prompt, &conts, &inp(&live_slots[wi][qi]))) as usize;
                    g_live[k] += said(&inp(&live_slots[wi][qi])) as usize;
                    r_stream[k] += ok(&lm.score(&prompt, &conts, &inp(&stream_slots[wi][qi]))) as usize;
                    g_stream[k] += said(&inp(&stream_slots[wi][qi])) as usize;
                }
            }
            if oracle {
                let ctx: String = episode(wi, qi).into_iter().map(&voice).collect();
                let p_ctx = lm.encode(&format!("{ctx}{}", ask(&q.text, None)));
                r_oracle[k] += ok(&lm.score(&p_ctx, &conts, &LmInputs::default())) as usize;
                if chat {
                    let stop = lm.encode("\nUser:");
                    g_oracle[k] += lm.generate(&p_ctx, &LmInputs::default(), 12, &stop).to_lowercase().contains(&q.cands[0].to_lowercase()) as usize;
                }
            }
            n[k] += 1;
        }
    }
    let row = |r: &[usize]| format!("{} | {:5.1}", (0..nk).map(|k| format!("{:8.1}", 100.0 * r[k] as f32 / n[k].max(1) as f32)).collect::<Vec<_>>().join(" "),
        100.0 * r.iter().sum::<usize>() as f32 / n.iter().sum::<usize>() as f32);
    println!("{:7} | {} | all", "arm", kind_names.iter().map(|k| format!("{k:>8}")).collect::<Vec<_>>().join(" "));
    println!("{:7} | {}", "NONE", row(&r_none));
    println!("{:7} | {}", "RIDER", row(&r_rider));
    println!("{:7} | {}", "SHUF", row(&r_shuf));
    if live { println!("{:7} | {}", "LIVE", row(&r_live)); println!("{:7} | {}", "STREAM", row(&r_stream)); }
    if oracle { println!("{:7} | {}", "ORACLE", row(&r_oracle)); }
    if chat {
        println!("open generation (gold in the first 12 tokens):");
        println!("{:7} | {}", "NONE", row(&g_none));
        println!("{:7} | {}", "RIDER", row(&g_rider));
        println!("{:7} | {}", "SHUF", row(&g_shuf));
        if live { println!("{:7} | {}", "LIVE", row(&g_live)); println!("{:7} | {}", "STREAM", row(&g_stream)); }
        if oracle { println!("{:7} | {}", "ORACLE", row(&g_oracle)); }
    }
    let all = |r: &[usize]| 100.0 * r.iter().sum::<usize>() as f32 / n.iter().sum::<usize>() as f32;
    let win = all(&r_rider) - all(&r_shuf) >= 5.0 && (!short || all(&r_rider) - all(&r_none) >= 10.0);
    println!("SMALL WIN: {} (RIDER − SHUF {:+.1}, RIDER − NONE {:+.1})", if win { "YES" } else { "NO" }, all(&r_rider) - all(&r_shuf), all(&r_rider) - all(&r_none));
    if horizon > 1 {
        let tot = |r: &[usize], n: &[usize]| 100.0 * r.iter().sum::<usize>() as f32 / n.iter().sum::<usize>().max(1) as f32;
        for p in 0..horizon { println!("RIDER at place {p}/{horizon} ({} items): 4-way {:.1}, open {:.1}", n_pos[p].iter().sum::<usize>(), tot(&r_pos[p], &n_pos[p]), tot(&g_pos[p], &n_pos[p])); }
    }
    if chat {
        let o = all(&g_rider) - all(&g_shuf);
        println!("OPEN WIN: {} (RIDER − SHUF {o:+.1})", if o >= 10.0 { "YES" } else { "NO" });
    }
}
