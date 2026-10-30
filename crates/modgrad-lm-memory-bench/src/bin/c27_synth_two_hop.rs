//! C27 (ctm-lm.md §16): synthetic two-hop recall, unlimited data, no LM.
//! C25l left the brain's own hop 1 at ~51% on 4k generated questions with
//! train loss well under test; is that data, or the reader? Here every
//! training step is a fresh episode.
//!   cargo run --release -p modgrad-lm-memory-bench --bin c27_synth_two_hop
//!
//! Checkpoints (both off by default; nothing else changes when unset):
//! - C27_SAVE=<dir>: after each arm's training, write the brain to
//!   `<dir>/<ARM>_seed<C27_SEED>.brain` (`modgrad_lm_memory::brain_file`:
//!   b"MGBRAIN1", u64 header length, JSON header {brain config, CMM config,
//!   build seed, extensions, tensor names/shapes, meta}, then f32 LE). The
//!   meta carries what the eval needs besides the weights: arm, seed, steps,
//!   world seed 0xC27, test seed 0xC27_7E57, C27_TEST, and the RQ / INHIBIT /
//!   VISITED / REALIGN / ALPHAS / REALIGN_RAW flags. C27f's CHAINN seed 0,
//!   saved for the browser (modgrad-c27-wasm, obs #view=chase live):
//!     C27_ARMS=CHAINN C27_SEED=0 C27_RQ=1 C27_VISITED=1 C27_REALIGN=name \
//!     C27_ALPHAS=1 C27_SAVE=benchmarks/c27_synth_two_hop/brains \
//!     C27_DUMP=benchmarks/c27_synth_two_hop/dump_c27f_save \
//!     cargo run --release -p modgrad-lm-memory-bench --bin c27_synth_two_hop
//!   → benchmarks/c27_synth_two_hop/brains/CHAINN_seed0.brain (2.7 MB). The
//!   dump goes to a fresh dir, not over dump_c27f/ (the registered run's);
//!   on the same host it should equal dump_c27f/CHAINN_seed0.jsonl.
//! - C27_LOAD=<file>: start the arm from that brain instead of a fresh one
//!   (same C27_SEED, C27_RQ, C27_INHIBIT as it was saved with; checked);
//!   with C27_STEPS=0 the run is its eval alone, and C27_DUMP then matches
//!   the training run's dump byte for byte (checked on a local smoke).
//!
//! World (fixed per run): a vocabulary of random token vectors, N(0, 1) in
//! d = 128: 200 names, 400 attributes, 50 fillers, 4 question words. Every
//! occurrence of a token adds N(0, 0.3²) noise (no exact matches).
//! Episode: 6 names, each in exactly 2 of its 12 lines, each line [name,
//! attr, attr, filler] with its own 2 attributes (24 distinct per episode),
//! lines shuffled. Question: [qword, the hop-1 line's 2 attributes]; the
//! target (hop 2) is the other line with the hop-1 line's name, sharing no
//! token with the question. Candidates: the episode's 12 lines. Test: 512
//! questions from 512 held-out episodes.
//!
//! The brain is C25's (same config and core, C25_QTICKS=2's question
//! ticks, the fed read with its own projection). 20000 steps, lr 3e-4,
//! batch 1. Arms:
//! - K1: one tick, loss on hop 2. H1: one tick, loss on hop 1.
//! - CHAIN: 4–16 ticks, tick 1 half the loss on hop 1, the rest the
//!   paper's pick over ticks 2..k on hop 2 (C25i's recipe), its own read
//!   fed.
//! - CHAING: CHAIN trained with the gold hop-1 line fed from tick 2 on
//!   (C25i iG/iP).
//! Each is read at K = 1, 2, 4, 8, 16; CHAIN and CHAING fed four ways from
//! tick 2 on: own (soft), hard-own (tick 1's top line), gold, blank.
//!
//! PRE-REGISTERED (2026-10-27, before running; seeds 0 and 1, two-seed
//! means, @1, best K ≥ 2 for the loops; chance 1/12 = 8.3):
//! - DATA LIFTS HOP 1 if H1's hop 1 ≥ 90.
//! - ONE TICK CAN'T if K1's hop 2 ≤ 20.
//! - TICKS CHAIN (own) if CHAIN own ≥ K1 + 20.
//! - HARD-OWN CHAINS if CHAING hard-own ≥ K1 + 20.
//! - Predictions: H1 ≈ 95 (yes), K1 ≈ 15 (yes), CHAIN own ≈ 30 (no),
//!   CHAING hard-own ≈ 70 (yes).
//!
//! RESULT (2026-10-27; benchmarks/c27_synth_two_hop/result_seed{0,1}.txt):
//! DATA LIFTS HOP 1 YES, ONE TICK CAN'T YES, TICKS CHAIN NO, HARD-OWN
//! CHAINS NO. H1 hop 1 97.7 / 96.7 → 97.2 (train loss 0.08); CHAIN's and
//! CHAING's tick 1 also 96–98. K1 hop 2 at chance, best 9.4 / 10.0 → 9.7
//! (loss 2.49 = ln 12). But every loop is at chance on hop 2 at every K,
//! fed anything: CHAIN own 9.8 / 9.8, CHAING hard-own 12.1 / 10.5, CHAING
//! gold 12.3 / 10.4, blank 10.2 / 10.0; their hop-2 loss never left ln 12
//! (total 1.19–1.23 = 0.5 × ~0 + 0.5 × 2.48). Unlimited data takes the
//! brain's own hop 1 from ~51 to 97: on C25's lines, data was the limit.
//! But with a right hop-1 line fed, the loop can't find the other line
//! sharing its name: the fed read reaches the next pointer query only
//! through the CTM core and its sync, and here (no overlap in meaning to
//! lean on, unlike C25's gold +9) that path learns nothing in 20000 steps.
//!
//! PRE-REGISTERED C27b (2026-10-27, before running): a direct path from the
//! fed read into the next tick's pointer query (`Brain::with_read_query`,
//! C27_RQ=1), past the core: hop 2 keyed by what hop 1 found. Arms CHAIN
//! and CHAING as above, seeds 0 and 1, two-seed means at best K ≥ 2; K1
//! is C27's 9.7.
//! - THE READ KEYS HOP 2 if CHAING+RQ gold ≥ K1 + 20.
//! - HARD-OWN CHAINS if CHAING+RQ hard-own ≥ K1 + 20.
//! - TICKS CHAIN (own) if CHAIN+RQ own ≥ K1 + 20.
//! - Predictions: gold ≈ 50 (the hop-1 line holds the name too, a tie the
//!   core must break), hard-own ≈ 48, CHAIN own ≈ 40; all yes.
//!
//! RESULT C27b (2026-10-27; result_rq_seed{0,1}.txt; per-seed best K ≥ 2,
//! as C27): THE READ KEYS HOP 2 YES, HARD-OWN CHAINS YES, TICKS CHAIN (own)
//! NO. CHAING+RQ gold 31.4 (K8) / 30.3 (K2) → 30.9; hard-own 30.5 / 30.1
//! → 30.3; both clear 29.7 by under a point (at one fixed K, K8: 30.0 and
//! 29.4). Without the path (C27) the same arm was at chance (11–12): the
//! direct read→query path is what lets a fixed hop-1 line key hop 2, and
//! the brain's own tick-1 top line (97% right) does as well as the gold
//! line. CHAING's hop-2 loss fell to ~1.3 (total 0.66). But fed its own
//! soft read it drops below blank (4.9 / 8.4 vs 10.2 / 10.7): it learned on
//! one clean line. CHAIN+RQ (trained on its own soft read) stays at chance
//! (10.9 / 9.4 → 10.2; loss 1.29 ≈ 0.5 × ~0 + 0.5 × ln 12): from a moving
//! soft read nothing reaches hop 2, as C25k. All three predictions high
//! (gold 50, hard-own 48, own 40). What ~30 is short of isn't measured:
//! the misses may sit on the fed hop-1 line, which shares the name.
//!
//! PRE-REGISTERED C27c (2026-10-27, before running): where C27b's misses
//! go, what a wrong fed line does, and a loop with no teacher. C27_RQ=1,
//! arms CHAING and CHAINH (new: trained fed its own tick-1 top line, from
//! a one-tick Eager pass with the current weights, held fixed; no gold),
//! seeds 0 and 1, per-seed best K ≥ 2, two-seed means. New eval kind
//! "wrong" (fed a line neither hop 1 nor hop 2); for each fed kind also
//! top = fed line, top = the fed line's name partner, and hop 2 @1 with
//! the fed line left out (an eval-time mask). C27_DUMP writes every
//! question's scores at each K.
//! - TIE IS THE GAP if CHAING gold hop 2 @1 excl fed ≥ 60.
//! - NO TEACHER if CHAINH hard-own hop 2 @1 ≥ 29.7 (K1 + 20).
//! - FOLLOWS WHAT IT'S FED if CHAING wrong hop 2 @1 ≤ its blank and
//!   top = partner under wrong ≥ 20.
//! - Predictions: excl fed ≈ 55 (NO, near); CHAINH ≈ 29 (a coin flip at
//!   97% hop 1 its feed is nearly gold); wrong hop 2 ≈ 5, partner ≈ 25
//!   (YES).
//!
//! RESULT C27c (2026-10-27; result_c27c_seed{0,1}.txt, dump_c27c/): TIE IS
//! THE GAP YES, NO TEACHER NO, FOLLOWS WHAT IT'S FED YES. CHAING (the same
//! weights as C27b, seeds reproduce to the digit): fed gold, the top line
//! stays on the fed line 59–70% of the time and goes to its name partner
//! (= hop 2) the rest; with the fed line masked, hop 2 @1 87.5 / 81.6 →
//! 84.6 (hard-own 84.8 / 80.1 → 82.5). Fed a wrong line, it goes to that
//! line's partner (24.1) and hop 2 falls to 1.6, below blank (10.5): it
//! follows the name of whatever it is fed. CHAINH (own tick-1 top line,
//! no gold, tick 1 97%) hard-own 21.7 / 22.9 → 22.3, under 29.7; masked
//! 60.0 / 53.7 → 56.9; train loss 0.83–0.88 vs CHAING's 0.66 (likely its
//! first few thousand steps fed lines from a tick 1 still at chance). My
//! mask prediction was low (55 vs 85), the rest right in direction. The
//! read→query path chains: what's missing is letting go of the line it
//! was fed (inhibition of return), not following the name.
//!
//! PRE-REGISTERED C27d (2026-10-30, before running): inhibition of return
//! (`Brain::with_return_inhibition`, C27_INHIBIT=1; learned λ, zero at
//! init) on top of C27_RQ=1. Arms CHAIN (own soft read, no teacher) and
//! CHAING (gold hop-1 line fed in training), seeds 0 and 1, 20000 steps,
//! two-seed means, at fixed K4 (no K picked; C27b's numbers were best-K).
//! K1 is C27's 9.7.
//! - TAUGHT LOOP LETS GO if CHAING hard-own hop 2 @1 at K4 ≥ 50 (C27b best-K
//!   30.3; the masked ceiling C27c 82.5).
//! - THE LOOP CHAINS ON ITS OWN if CHAIN own hop 2 @1 at K4 ≥ 29.7 (K1 +
//!   20): the brain's own two-hop thinking, no teacher, no mask.
//! - Reported: learned λ, top=fed and top=partner at K4.
//! - Predictions: CHAING hard-own ≈ 60 (YES); CHAIN own ≈ 18 (NO).
//!
//! RESULT C27d (2026-10-30; result_c27d_seed{0,1}; bkk07): TAUGHT LOOP
//! LETS GO NO, THE LOOP CHAINS ON ITS OWN NO. Seeds 0 / 1, at K4.
//!   CHAING hard-own hop 2 @1: 19.7 / 13.1 → 16.4 (bar 50); best K2 29.5 /
//!     27.1 (C27b's best-K 30.3, so no gain). top=fed 59.2 / 43.9; masked
//!     (excl fed) K2 85.2 / 65.4. Learned λ 0.118 / 0.133.
//!   CHAIN own hop 2 @1: 9.0 / 10.9 → 10.0 (bar 29.7); tick 1 hop 1 96.7 /
//!     96.3. Learned λ 0.537 / 0.503.
//! The learned inhibition stays small where it matters (CHAING's λ ≈ 0.12)
//! and the loop still returns to the fed line (top=fed 44–59% at K4);
//! hop 2 falls from K2 to K4 as before. Where λ grew (CHAIN, ≈ 0.5) there
//! is no hop-2 circuit to free. Learning λ from zero does not find
//! inhibition: the gradient that would raise it is the same tie it must
//! break. My predictions: CHAING ≈ 60 YES (wrong, 16), CHAIN ≈ 18 NO
//! (right, 10).
//!
//! PRE-REGISTERED C27e (2026-10-30; reviewed by the lead, before running):
//! DiscoLoop (arXiv 2607.00341, §3.2 Eq. 3): a looped transformer decodes
//! the bridge after loop 1 (P(b | H₁) = 1.000) but H₁ sits at cos ≈ 0.3 to
//! the bridge's embedding W[b]; between the loops, at the bridge position
//! only, H₁ ← (1 − α)·H₁ + α·Norm(W[argmax W·H₁]), training-free, lifts OOD
//! two-hop 8.3 → 25.9 at α = 0.1 and to ≈ 100 (ID and OOD) at α ≈ 0.5. Its
//! premise: loop 2 already holds the b → c circuit (atomic facts are
//! learned in one loop); only its input is off. Ours: decode = tick 1's
//! pointer over the line rows (the logit lens), encode = those rows read
//! through the same values (`Brain::read_with`), H₁ = tick 1's own read r₁,
//! loop 2's input = the read fed from tick 2 on (fixed, as `force`: realigned
//! once, between tick 1 and the rest). C27_REALIGN=line,name,row adds eval
//! kinds `rl-<bridge>@<α>` (C27_ALPHAS, default 0.1,0.5,1): fed (1 − α)·r₁ +
//! α·e·|r₁|/|e| (Norm = r₁'s scale; C27_REALIGN_RAW=1 unscaled; rl-line@1
//! raw is hard-own to the digit). Bridges: `line` all 4 rows of the top line
//! (C27c's hard-own), `name` its name row (the bridge token proper; the
//! line's first row is structure the reader is given, as the paper is given
//! the bridge position), `row` the single line row with the most attention
//! (no structure assumed). New arm CHAINN: CHAINH's recipe fed rl-name@1
//! (trained on the decoded bridge token, hard; DiscoLoop with a hard
//! decode). Our soft fed read Σ att·v(row) is already Eq. 5's soft channel
//! over rows at τ = 1, so CHAIN is the closest analogue of the trained
//! DiscoLoop; what C27e adds is the hard / blended decode and its grain.
//! Run with C27_RQ=1 (without it nothing chains, C27), arms CHAIN, CHAING,
//! CHAINN, seeds 0–3, 20000 steps, at fixed K4 (K2, the paper's two loops,
//! reported). A claim holds only if the four-seed mean clears the bar and
//! at least 3 of 4 seeds do. K1 is C27's 9.7. Reported, no bar: cos(r₁, e)
//! (Table 1b), where `row` lands (name / attr / filler), top=fed,
//! top=partner, excl fed, each α.
//! - NO CIRCUIT, NO FIX (the paper's premise): CHAIN (own soft read; its
//!   hop-2 loss never left ln 12 in C27/C27b) rl-<any>@<any> hop 2 @1 at K4
//!   ≤ 19.7 (K1 + 10), every bridge and α: per seed the max over the 9
//!   cells; holds if the four-seed mean of that max is ≤ 19.7 and at least
//!   3 of 4 seeds' max are.
//! - REALIGNMENT LIFTS THE TAUGHT LOOP: CHAING rl-line@0.5 hop 2 @1 at K4 ≥
//!   its fed own at K4 + 15 (C27b own K4 4.5 / 5.7; hard-own K4 27.3 / 25.2).
//! - THE BRIDGE TOKEN BEATS THE LINE (grain): CHAING rl-name@1 at K4 ≥
//!   CHAING rl-line@1 at K4 + 10.
//! - TRAINED ON THE BRIDGE TOKEN CHAINS: CHAINN rl-name@1 hop 2 @1 at K4 ≥
//!   29.7 (K1 + 20; CHAINH, fed its whole top line, was 22.3 best-K).
//! - Predictions: CHAIN ≤ 12 at every cell (YES); CHAING rl-line@0.5 ≈ 22
//!   vs own ≈ 5 (YES); CHAING rl-name@1 ≈ 12 (NO: it was trained fed whole
//!   lines, one row is off its feed's distribution); CHAINN ≈ 32 (YES,
//!   near; the name row sits in both the hop-1 and the hop-2 line, so
//!   without inhibition the ceiling is a coin flip, ~48 at 97% hop 1); `row`
//!   lands on an attribute most of the time (≥ 60%), feeding the question
//!   back. If CHAINN clears, C27_INHIBIT=1 on it is the follow-up (C27d).
//!
//! RESULT C27e (2026-10-30; result_c27e_seed{0..3}; bkk07): NO CIRCUIT, NO
//! FIX YES; REALIGNMENT LIFTS THE TAUGHT LOOP NO; THE BRIDGE TOKEN BEATS
//! THE LINE NO; TRAINED ON THE BRIDGE TOKEN CHAINS YES. Seeds 0 / 1 / 2 / 3,
//! hop 2 @1 at K4.
//!   CHAIN, best of the 9 rl cells: 11.1 / 8.2 / 9.4 / 8.2 → 9.2 (bar ≤
//!     19.7), 4/4. cos(r₁, e) line 0.50, name 0.00, row 0.95 (row lands on
//!     an attribute 99.8%).
//!   CHAING rl-line@0.5 12.5 / 12.9 / 11.3 / 15.2 vs fed own 4.5 / 5.7 /
//!     5.7 / 4.9: +7.8 (bar +15), 0/4. Its hard-own (α = 1) 27.3 / 25.2 /
//!     27.9 / 32.2.
//!   CHAING rl-name@1 29.1 / 29.9 / 29.3 / 33.2 vs rl-line@1 26.8 / 28.5 /
//!     26.8 / 31.1: +2.1 (bar +10), 0/4.
//!   CHAINN rl-name@1 30.9 / 35.0 / 33.4 / 34.2 → 33.4 (bar 29.7), 4/4; K2
//!     32.6 / 36.9 / 33.6 / 29.5. Its own soft read 7.2–9.0 (chance).
//! The paper's premise holds here: realignment does nothing where loop 2
//! has no b → c circuit (CHAIN), and helps a loop that has one (CHAING),
//! but in proportion to α — a half-snapped read gets half the hard read's
//! gain, it does not unlock it. What chains is the discrete step itself:
//! CHAINN, trained with tick 1's own top line snapped to that line's name
//! row (its own choice, no teacher at test), reaches hop 2 at 33 on every
//! seed, 3.4× K1's 9.7. The brain's two-tick loop chains on its own once
//! the read between ticks is a token, not a blend. My predictions: CHAIN
//! YES (right), CHAING rl-line@0.5 ≈ 22 (12.97, wrong), name vs line NO
//! (right), CHAINN ≈ 32 YES (right, 33.4). Next per the draft: CHAINN with
//! inhibition of return (it still returns to the shared name's line).
//!
//! PRE-REGISTERED C27f (2026-10-30, reviewed by the lead; the bar below
//! was set before any run, the stricter one after the seed-0 smoke): a hard, structural visited-set mask in
//! place of C27d's learned inhibition (C27_VISITED=1;
//! `Brain::chunk_ticks_masked`). From tick 2 on, at train and test, the
//! rows of the lines already visited get −1e4 on the pointer logits before
//! the softmax: exactly zero attention, exactly zero gradient; a constant,
//! no parameter. Visited = tick 1's own top line (from the Eager one-tick
//! pass; the tape's tick 1 is the same, checked every step) and the fed
//! line: for CHAINN and hard-own one line, for CHAING gold hop 1 and tick
//! 1's pick, for own/blank tick 1's pick, for wrong both. Not the
//! cumulative set (each tick's top masked for every later tick): in the
//! fixed-read kinds scored here every tick from 2 on is fed the same read,
//! so each is "hop 2" again, and a
//! cumulative mask would forbid hop 2 at K4 whenever tick 2 or 3 found it;
//! hop 2 @1 at fixed K4 would be unscoreable. In this world the hop-2 line
//! is always the visited hop-1 line's name partner (reported: visited
//! partner = hop 2, 100 under gold; and hop 2 visited, where tick 1 picked
//! it). Arms CHAINN (C27_RQ=1, C27_REALIGN=name, C27_ALPHAS=1, as C27e;
//! scored cell rl-name@1) and CHAING (C27_RQ=1; scored cell hard-own),
//! both C27_VISITED=1, seeds 0–3, 20000 steps, fixed K4 (K2 reported). A
//! bar holds only if the four-seed mean clears it and at least 3 of 4
//! seeds do. top=fed at K ≥ 2 is 0 by construction (a check, not a result).
//! - THE RULE FREES HOP 2: CHAINN masked rl-name@1 hop 2 @1 at K4 ≥ 53.4
//!   (C27e's 33.4 + 20). Registered bar, unchanged.
//! - Stricter, set AFTER the seed-0 smoke (83.2 at 7000 steps), so
//!   weaker evidence: THE LOOP NEARLY SATURATES if CHAINN masked K4 ≥ 0.85
//!   × its own tick-1 ceiling (the share of questions where the fed
//!   line's name partner is hop 2), same four-seed rule.
//! - Reported, no bar: CHAING masked hard-own hop 2 @1 at K4; the gap from
//!   each to the masked-eval ceiling (C27c/C27d's eval-time "excl fed":
//!   CHAING 65–88, CHAINH 56.9); the rule-vs-learned gap (CHAING masked
//!   hard-own K4 − C27d's learned-λ hard-own K4 16.4); and the gap to the
//!   unmasked arms' own excl-fed, which says whether training under the
//!   mask (vs masking only at eval) changes what the loop learns.
//! - Predictions: CHAINN ≈ 58 (YES, near). Its tick 2 already goes to the
//!   fed line's name partner whenever it leaves the fed line (C27e: own
//!   loop 33 with the name shared by two lines, a coin flip at ~97% tick 1
//!   gives ≈ 48 at best); with the hop-1 line gone the name route has one
//!   line left, so the ceiling is CHAING's masked eval (≈ 80) times the
//!   rate the name read keys the right name; trained under the mask, K4
//!   no longer drifts back to the fed line (C27b–d's K2 → K4 fall). CHAING
//!   hard-own ≈ 75 (at its C27c masked-eval ceiling, 82.5; it was trained
//!   on gold, so the mask in training adds little). Rule − learned ≈ +58.
//! - Smoke (not the registered run; the predictions above were written
//!   before it): seed 0, 7000 steps, 256 test, local CPU. CHAINN masked
//!   rl-name@1 K2 79.7, K4 83.2 (tick 1 89.8; top=partner K4 92.6) vs
//!   unmasked at matched steps K4 23.0 (its eval-only excl fed 48.4).
//!   CHAING masked hard-own K4 54.7 (gold 60.5; tick 1 87.5) vs unmasked
//!   16.0 (excl fed 27.0). top=fed 0.0 at every K ≥ 2 in all masked kinds;
//!   tape tick-1 top = pre-pass in every step. Training under the mask,
//!   not just masking at eval, is most of the gain.
//!
//! RESULT C27f (2026-10-30; result_c27f_seed{0..3}; bkk07, 20000 steps): THE
//! RULE FREES HOP 2 YES; THE LOOP NEARLY SATURATES YES (post-smoke bar).
//! Seeds 0 / 1 / 2 / 3, hop 2 @1 at K4.
//!   CHAINN masked rl-name@1 97.1 / 97.9 / 98.6 / 98.4 → 98.0 (bar 53.4),
//!     4/4; K2 96.3 / 97.3 / 95.1 / 97.1. Its tick-1 ceiling (fed line's
//!     name partner = hop 2) 97.7 / 97.9 / 98.6 / 98.4: K4 is 99–100% of it
//!     (bar 85%), 4/4; top=partner K4 99.4–100. C27e unmasked: 33.4.
//!   Reported: CHAING masked hard-own 90.4 / 87.3 / 87.5 / 88.9 → 88.5 (gold
//!     92.2 / 89.5 / 89.6 / 92.4); rule − learned (C27d λ, 16.4) = +72.1.
//!     CHAINN fed its whole line (hard-own) 37.9 / 37.7 / 34.6 / 33.4: the
//!     name-trained loop needs the name, not the line. top=fed 0 at K ≥ 2
//!     everywhere (check passes); tape tick 1 = pre-pass every step.
//! Two discrete pieces, a snapped token between ticks and a visited set
//! that is a rule rather than a learned penalty, take the brain's own
//! two-tick loop from 33 to 98, i.e. to whatever tick 1 gets right. Caveat
//! on what this shows: in this world the hop-2 line is the only other line
//! carrying the fed name, so with the hop-1 line masked the step is "find
//! the other holder of this token" — the loop learned that lookup cleanly,
//! it did not have to choose among competing continuations. C28g tests the
//! same two pieces on real text where it would. My predictions: CHAINN ≈ 58
//! (YES right, value far low), CHAING ≈ 75 (low; 88.5), rule − learned ≈
//! +58 (+72).

use std::time::Instant;

use modgrad_autograd::{Eager, Tape};
use modgrad_compute::neuron::SimpleRng;
use modgrad_ctm::cmm::ctm::settle_penalty;
use modgrad_ctm::cmm::{CmmMemory, ParamStore};
use modgrad_lm_memory::brain::Brain;
use modgrad_lm_memory::brain_file::BrainFile;
use modgrad_lm_memory_bench::c27::{self, Bridge, Force, World, PER_EP, D, realigned, ticks, visited_set};
use modgrad_lm_memory_bench::pointer::{cand_scores, certainty, pointer_seed, top};
use modgrad_traits::optim::{adam_bias_correction, adamw_update};

fn main() {
    let env = |k: &str, d: u64| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    let seed = env("C27_SEED", 0);
    let steps = env("C27_STEPS", 20000) as usize;
    let n_test = env("C27_TEST", 512) as usize;
    let lr = 3e-4f32;
    let world = World::new(c27::WORLD_SEED);
    let test = world.test_set(n_test);
    let pc = |x: usize| 100.0 * x as f32 / n_test as f32;
    println!("C27 synthetic two-hop; d {D}, 12 lines/episode, {n_test} test questions; seed {seed}; {steps} steps");
    let arms = std::env::var("C27_ARMS").unwrap_or_else(|_| "H1,K1,CHAIN,CHAING".into());
    // C27e: DiscoLoop's realignment as extra eval kinds on the loops,
    // `rl-<bridge>@<α>`, each bridge in C27_REALIGN at each α in C27_ALPHAS;
    // C27_REALIGN_RAW=1 skips the norm match.
    let bridges: Vec<Bridge> = std::env::var("C27_REALIGN").ok().map(|v| v.split(',').map(|x| Bridge::parse(x.trim())).collect()).unwrap_or_default();
    let alphas: Vec<f32> = std::env::var("C27_ALPHAS").unwrap_or_else(|_| "0.1,0.5,1".into()).split(',').map(|x| x.trim().parse().expect("C27_ALPHAS")).collect();
    let raw = std::env::var("C27_REALIGN_RAW").is_ok();
    // C27f: the visited-set mask in every loop's tick loop, train and test.
    let visited_on = std::env::var("C27_VISITED").is_ok();
    for arm in arms.split(',').map(|x| x.trim()) {
        // The brain: C25's config, the fed read's own projection; C27b's
        // read → query path (C27_RQ=1); C27d's inhibition (C27_INHIBIT=1).
        let ext = c27::extensions(std::env::var("C27_RQ").is_ok(), std::env::var("C27_INHIBIT").is_ok());
        // C27_LOAD=<file>: start from a saved brain (C27_SAVE) instead of a
        // fresh one; with C27_STEPS=0 the run is that brain's eval alone.
        let (b, mut store) = match std::env::var("C27_LOAD") {
            Ok(path) => {
                let f = BrainFile::load(&path).unwrap_or_else(|e| panic!("C27_LOAD: {e}"));
                assert_eq!(f.extensions, ext, "C27_LOAD: {path} was built with other extensions (C27_RQ / C27_INHIBIT)");
                assert_eq!(f.build_seed, c27::build_seed(seed), "C27_LOAD: {path} is another seed's brain (C27_SEED)");
                println!("{arm:6} loaded {path} (arm {}, seed {}, {} steps)", f.meta["arm"], f.meta["seed"], f.meta["steps"]);
                f.build::<CmmMemory>().unwrap_or_else(|e| panic!("C27_LOAD {path}: {e}"))
            }
            Err(_) => c27::build_brain(seed, &ext),
        };
        let chain = arm.starts_with("CHAIN");
        let n_p = store.data.len();
        let (mut am1, mut am2) = (vec![0.0f32; n_p], vec![0.0f32; n_p]);
        let mut rng = SimpleRng::new(0xC27_00 + seed);
        let (t0, mut lsum, mut t1_miss) = (Instant::now(), 0.0f32, 0usize);
        for step in 0..steps {
            let it = world.item(&mut rng);
            let k = if chain { 4 + rng.below(13) } else { 1 };
            let mut tape = Tape::new();
            let leaves = store.lift_tape(&mut tape);
            // CHAINH (C27c): fed its own tick-1 top line, held fixed; no gold.
            // CHAINN (C27e): fed its own tick-1 top line's name row, Eq. 3 at α = 1.
            // C27f: tick 1's own top line, from an Eager one-tick pre-pass.
            let pre_t1 = |b: &Brain<CmmMemory>, store: &ParamStore| { let mut ea = Eager; let p = store.lift(&mut ea); let (a1, _, sp, cn, _) = ticks(&mut ea, &p, b, &it, 1, Force::Own, None); top(&cand_scores(&a1[0].data, &sp, cn)) };
            let (force, t1) = match arm {
                "CHAING" => (Force::Line(it.hop1), None),
                "CHAINH" => { let l = pre_t1(&b, &store); (Force::Line(l), Some(l)) }
                "CHAINN" => { let mut ea = Eager; let p = store.lift(&mut ea); let (r, l, _, _) = realigned(&mut ea, &p, &b, &it, Bridge::Name, 1.0, raw); (Force::Read(r), Some(l)) }
                _ => (Force::Own, None),
            };
            let vis = (visited_on && chain).then(|| {
                let t1 = t1.unwrap_or_else(|| pre_t1(&b, &store));
                visited_set(t1, if let Force::Line(l) = &force { Some(*l) } else { None })
            });
            let (atts, zs, spans, cn, _) = ticks(&mut tape, &leaves, &b, &it, k, force, vis.as_deref());
            let all_att = tape.vcat(&atts);
            let n_att = tape.vals[all_att.0].data.len();
            let flat = tape.reshape(all_att, 1, n_att);
            let (root, settle) = if k > 1 { let st = settle_penalty(&mut tape, &zs[k - 2], &zs[k - 1], 1.0); (tape.hcat(flat, st), true) } else { (flat, false) };
            let a = tape.vals[all_att.0].data.clone();
            let m = a.len() / (k * cn);
            let target = |t: usize| if arm == "H1" || (chain && t == 0) { it.hop1 } else { it.hop2 };
            let per: Vec<(Vec<f32>, f32)> = (0..k).map(|t| {
                let s = cand_scores(&a[t * m * cn..(t + 1) * m * cn], &spans, cn);
                let z: f32 = s.iter().sum::<f32>().max(1e-12);
                let l = -(s[target(t)] / z).max(1e-9).ln();
                (s, l)
            }).collect();
            // The pre-pass's tick 1 is the tape's tick 1 (never masked).
            if let Some(v) = &vis { t1_miss += (top(&per[0].0) != v[0]) as usize; }
            let weights: Vec<(usize, f32)> = if chain {
                let ta = (1..k).min_by(|&a, &b| per[a].1.total_cmp(&per[b].1)).unwrap();
                let tb = (1..k).max_by(|&a, &b| certainty(&per[a].0).total_cmp(&certainty(&per[b].0))).unwrap();
                vec![(0, 0.5), (ta, 0.25), (tb, 0.25)]
            } else { vec![(0, 1.0)] };
            let mut seed_g = vec![0.0f32; a.len() + settle as usize];
            if settle { seed_g[a.len()] = 1.0; }
            for &(t, w) in &weights {
                lsum += w * per[t].1;
                pointer_seed(&mut seed_g[t * m * cn..(t + 1) * m * cn], &per[t].0, &spans, cn, target(t), w);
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
        if visited_on && chain { println!("{arm:6} visited mask on; tape tick-1 top != pre-pass in {t1_miss} of {steps} steps"); }
        if let Some(e) = store.entries.iter().find(|e| e.name == "brain.ptr.inhibit") {
            println!("{arm:6} learned inhibition λ {:.3}", store.data[e.offset]);
        }
        // C27_SAVE=<dir>: the trained brain as <dir>/<ARM>_seed<seed>.brain,
        // with what its eval needs (world and test seeds, the eval flags).
        if let Ok(d) = std::env::var("C27_SAVE") {
            std::fs::create_dir_all(&d).unwrap();
            let meta = serde_json::json!({
                "bench": "c27_synth_two_hop", "arm": arm, "seed": seed, "steps": steps, "lr": lr,
                "world_seed": c27::WORLD_SEED, "test_seed": c27::TEST_SEED, "n_test": n_test,
                "rq": std::env::var("C27_RQ").is_ok(), "inhibit": std::env::var("C27_INHIBIT").is_ok(),
                "visited": visited_on, "realign": bridges.iter().map(|b| b.tag()).collect::<Vec<_>>(),
                "alphas": alphas, "raw": raw,
            });
            let path = format!("{d}/{arm}_seed{seed}.brain");
            BrainFile::capture(&b.cfg, &c27::cmm_config(), c27::build_seed(seed), &ext, &store, meta).save(&path).unwrap();
            println!("{arm:6} saved {path}");
        }
        let mut ea = Eager;
        let p = store.lift(&mut ea);
        let ks = [1usize, 2, 4, 8, 16];
        let mut kinds: Vec<String> = if chain { ["own", "hard-own", "gold", "blank", "wrong"].map(String::from).to_vec() } else { vec!["own".into()] };
        if chain { for br in &bridges { for a in &alphas { kinds.push(format!("rl-{}@{a}", br.tag())); } } }
        // C27c: per-question candidate scores at each K, per kind.
        let mut dump = String::new();
        let mut h1 = 0usize;
        let mut t1s = Vec::with_capacity(n_test);
        for it in &test {
            let (atts, _, spans, cn, _) = ticks(&mut ea, &p, &b, it, 1, Force::Own, None);
            let t1 = top(&cand_scores(&atts[0].data, &spans, cn));
            h1 += (t1 == it.hop1) as usize;
            t1s.push(t1);
        }
        println!("{arm:6} tick 1 hop1 @1 {:5.1}", pc(h1));
        for kind in &kinds {
            let kind = kind.as_str();
            // C27e: the bridge and α of an `rl-` kind; mean cos(r₁, e), and
            // where the picked row sits in its line (name, attr, attr, filler).
            let rl = kind.strip_prefix("rl-").map(|r| { let (br, a) = r.split_once('@').unwrap(); (Bridge::parse(br), a.parse::<f32>().unwrap()) });
            let (mut cos_sum, mut at_pos) = (0.0f32, [0usize; 4]);
            // hop 2 @1; top on the fed line; top on the fed line's partner;
            // hop 2 @1 with the fed line left out.
            let (mut hits, mut on_fed, mut on_partner, mut excl) = (vec![0usize; ks.len()], vec![0usize; ks.len()], vec![0usize; ks.len()], vec![0usize; ks.len()]);
            // C27f: questions where a visited line's name partner is hop 2
            // (the route the mask leaves open), and where hop 2 itself was
            // visited (masked out: it can't be scored right at K >= 2).
            let (mut vis_partner, mut vis_hop2) = (0usize, 0usize);
            for (i, it) in test.iter().enumerate() {
                // "wrong": a line that is neither hop 1 nor hop 2.
                let wrong = (0..2 * PER_EP).map(|j| (it.hop1 + 1 + (i + j) % (2 * PER_EP - 1)) % (2 * PER_EP)).find(|&j| j != it.hop1 && j != it.hop2).unwrap();
                let (fed, f) = if let Some((br, a)) = rl {
                    let (r, line, row, cos) = realigned(&mut ea, &p, &b, it, br, a, raw);
                    cos_sum += cos;
                    at_pos[row] += 1;
                    (Some(line), Force::Read(r))
                } else {
                    let fed = match kind { "hard-own" => Some(t1s[i]), "gold" => Some(it.hop1), "wrong" => Some(wrong), _ => None };
                    (fed, match (kind, fed) { ("own", _) => Force::Own, (_, Some(l)) => Force::Line(l), _ => Force::Blank })
                };
                let vis = (visited_on && chain).then(|| visited_set(t1s[i], fed));
                if let Some(v) = &vis {
                    vis_partner += v.iter().any(|&l| it.partner[l] == it.hop2) as usize;
                    vis_hop2 += v.contains(&it.hop2) as usize;
                }
                let (atts, _, spans, cn, _) = ticks(&mut ea, &p, &b, it, 16, f, vis.as_deref());
                let mut row = Vec::new();
                for (ki, &kk) in ks.iter().enumerate() {
                    let s = cand_scores(&atts[kk - 1].data, &spans, cn);
                    let t = top(&s);
                    hits[ki] += (t == it.hop2) as usize;
                    if let Some(l) = fed {
                        on_fed[ki] += (t == l) as usize;
                        on_partner[ki] += (t == it.partner[l]) as usize;
                        let te = (0..s.len()).filter(|&j| j != l).max_by(|&a, &b| s[a].total_cmp(&s[b])).unwrap();
                        excl[ki] += (te == it.hop2) as usize;
                    }
                    row.push(s);
                }
                dump.push_str(&format!("{{\"kind\":\"{kind}\",\"q\":{i},\"hop1\":{},\"hop2\":{},\"fed\":{},\"scores\":{:?}}}\n",
                    it.hop1, it.hop2, fed.map_or(-1, |l| l as i64), row));
            }
            let line = |v: &[usize]| ks.iter().zip(v).map(|(kk, h)| format!("K{kk} {:.1}", pc(*h))).collect::<Vec<_>>().join("  ");
            println!("{arm:6} fed {kind:8} hop2 @1: {}", line(&hits));
            if visited_on && chain {
                println!("{arm:6} fed {kind:8} visited: partner = hop2 {:.1}, hop2 visited {:.1}", pc(vis_partner), pc(vis_hop2));
            }
            if let Some((br, _)) = rl {
                println!("{arm:6} fed {kind:8} cos(r1, e) {:.3}", cos_sum / n_test as f32);
                if br == Bridge::Row {
                    println!("{arm:6} fed {kind:8} picked row name/attr/filler {:.1}/{:.1}/{:.1}", pc(at_pos[0]), pc(at_pos[1] + at_pos[2]), pc(at_pos[3]));
                }
            }
            if kind != "own" && kind != "blank" {
                println!("{arm:6} fed {kind:8} top=fed: {}", line(&on_fed));
                println!("{arm:6} fed {kind:8} top=partner: {}", line(&on_partner));
                println!("{arm:6} fed {kind:8} hop2 @1 excl fed: {}", line(&excl));
            }
        }
        if let Ok(d) = std::env::var("C27_DUMP") {
            std::fs::create_dir_all(&d).unwrap();
            std::fs::write(format!("{d}/{arm}_seed{seed}.jsonl"), dump).unwrap();
        }
    }
}
