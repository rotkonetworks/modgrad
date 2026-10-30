//! C27 (ctm-lm.md §16): synthetic two-hop recall, unlimited data, no LM.
//! C25l left the brain's own hop 1 at ~51% on 4k generated questions with
//! train loss well under test; is that data, or the reader? Here every
//! training step is a fresh episode.
//!   cargo run --release -p modgrad-lm-memory-bench --bin c27_synth_two_hop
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

use modgrad_autograd::{Eager, Ops, Tape, Tensor};
use modgrad_compute::neuron::SimpleRng;
use modgrad_ctm::cmm::ctm::settle_penalty;
use modgrad_ctm::cmm::{CmmConfig, CmmMemory, CtmCoreConfig, ParamStore};
use modgrad_lm_memory::brain::{Brain, BrainConfig};
use modgrad_lm_memory_bench::pointer::{cand_scores, certainty, pointer_seed, top};
use modgrad_traits::optim::{adam_bias_correction, adamw_update};

const D: usize = 128;
const NAMES: usize = 200;
const ATTRS: usize = 400;
const FILLERS: usize = 50;
const QWORDS: usize = 4;
const PER_EP: usize = 6;
const NOISE: f32 = 0.3;

/// The vocabulary's vectors: names, then attributes, fillers, question words.
struct World { vocab: Vec<Vec<f32>> }
/// A question's rows, its candidates' rows (12 lines × 4), hop 1 and hop 2.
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
    /// One episode and one question on it.
    fn item(&self, rng: &mut SimpleRng) -> Item {
        let pick = |rng: &mut SimpleRng, n: usize, k: usize| -> Vec<usize> {
            let mut v: Vec<usize> = (0..n).collect();
            for i in 0..k { let j = i + rng.below(n - i); v.swap(i, j); }
            v.truncate(k);
            v
        };
        let names = pick(rng, NAMES, PER_EP);
        let attrs = pick(rng, ATTRS, 4 * PER_EP);
        // Line l: name l / 2, attributes 2l and 2l + 1; then shuffled.
        let order = pick(rng, 2 * PER_EP, 2 * PER_EP);
        let mut lines = vec![Vec::new(); 2 * PER_EP];
        for (l, &slot) in order.iter().enumerate() {
            let mut r = Vec::with_capacity(4 * D);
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

/// `Read` (C27e): a precomputed read `[1, heads·d_head]`, fixed from tick 2 on.
enum Force { Own, Blank, Line(usize), Read(Vec<f32>) }

/// K ticks over [question; lines], after 2 ticks on the question alone; the
/// fed read replaced from tick 2 on per `force`; with `visited` (C27f) those
/// lines masked out of the pointer from tick 2 on. Also each tick's own read.
fn ticks<O: Ops>(o: &mut O, p: &[O::Val], b: &Brain<CmmMemory>, it: &Item, k: usize, force: Force, visited: Option<&[usize]>)
                 -> (Vec<O::Val>, Vec<O::Val>, Vec<(usize, usize)>, usize, Vec<O::Val>) {
    let mut rows = it.q.clone();
    let mut spans = Vec::new();
    for l in &it.lines { let a = rows.len() / D; rows.extend_from_slice(l); spans.push((a, rows.len() / D)); }
    let c = rows.len() / D;
    let x = o.constant(Tensor::from_slice(&rows, c, D));
    let mut st = b.init(o, p, 1);
    let xq = o.constant(Tensor::from_slice(&it.q, it.q.len() / D, D));
    b.chunk_ticks(o, p, &mut st, &xq, 1, it.q.len() / D, 2);
    let force = match force {
        Force::Own => None,
        Force::Blank => Some(o.constant(Tensor::zeros(1, b.cfg.heads * b.cfg.d_head))),
        Force::Line(i) => { let (lo, hi) = spans[i]; let w: Vec<f32> = (0..c).map(|j| if j >= lo && j < hi { 1.0 / (hi - lo) as f32 } else { 0.0 }).collect(); Some(b.read_with(o, p, &x, 1, c, &w)) }
        Force::Read(r) => { let n = r.len(); Some(o.constant(Tensor::from_slice(&r, 1, n))) }
    };
    let (out, reads) = match visited {
        None => b.chunk_ticks_swap(o, p, &mut st, &x, 1, c, k, true, force),
        Some(v) => {
            let mk = o.constant(Tensor::from_slice(&visited_mask(v, &spans, c, b.cfg.slots), b.cfg.slots, c));
            b.chunk_ticks_masked(o, p, &mut st, &x, 1, c, k, true, force, Some(&mk))
        }
    };
    let (atts, zs) = out.into_iter().unzip();
    (atts, zs, spans, c, reads)
}

/// C27f: the visited set's additive pointer mask, `[M × c]`: −1e4 (exp
/// underflows to exactly 0) on every row of each visited line, 0 elsewhere.
/// A constant, no parameter; applied from tick 2 on.
fn visited_mask(visited: &[usize], spans: &[(usize, usize)], c: usize, m: usize) -> Vec<f32> {
    let mut row = vec![0.0f32; c];
    for &l in visited { let (lo, hi) = spans[l]; for x in &mut row[lo..hi] { *x = -1e4; } }
    row.repeat(m)
}

/// C27f: the lines this question's loop has visited by tick 2, the rule's
/// set: tick 1's own top line and the fed line (the same line for CHAINN
/// and hard-own; gold hop 1 for CHAING; none for own and blank).
fn visited_set(t1: usize, fed: Option<usize>) -> Vec<usize> {
    match fed { Some(l) if l != t1 => vec![t1, l], _ => vec![t1] }
}

/// C27e: what tick 1 decodes as the bridge (DiscoLoop's b_max), at three
/// granularities. `Line`: every row of the top line (= C27c's hard-own);
/// `Name`: the top line's name row (its first; the bridge token proper);
/// `Row`: the single line row with the most pointer attention (mean over
/// slots; question rows excluded), no structure assumed.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Bridge { Line, Name, Row }

impl Bridge {
    fn parse(s: &str) -> Self {
        match s { "line" => Bridge::Line, "name" => Bridge::Name, "row" => Bridge::Row, _ => panic!("C27_REALIGN: line, name or row, not {s:?}") }
    }
    fn tag(self) -> &'static str { match self { Bridge::Line => "line", Bridge::Name => "name", Bridge::Row => "row" } }
}

/// The decoded bridge as fixed read weights over the c rows (for
/// `Brain::read_with`), from tick 1's pointer attention `att` (`[M × c]`):
/// (its line, the row picked (`Line`: the span start), the weights).
fn bridge_weights(att: &[f32], spans: &[(usize, usize)], c: usize, bridge: Bridge) -> (usize, usize, Vec<f32>) {
    let mut w = vec![0.0f32; c];
    let (line, row) = match bridge {
        Bridge::Line | Bridge::Name => { let l = top(&cand_scores(att, spans, c)); (l, spans[l].0) }
        Bridge::Row => {
            let m = att.len() / c;
            let mean = |j: usize| (0..m).map(|h| att[h * c + j]).sum::<f32>();
            let (l, j) = spans.iter().enumerate().flat_map(|(l, &(lo, hi))| (lo..hi).map(move |j| (l, j)))
                .max_by(|a, b| mean(a.1).total_cmp(&mean(b.1))).unwrap();
            (l, j)
        }
    };
    match bridge {
        Bridge::Line => { let (lo, hi) = spans[line]; for x in &mut w[lo..hi] { *x = 1.0 / (hi - lo) as f32; } }
        Bridge::Name | Bridge::Row => w[row] = 1.0,
    }
    (line, row, w)
}

/// DiscoLoop's Eq. 3 on the read fed into tick 2: `(1 − α)·r₁ + α·Norm(e)`,
/// r₁ tick 1's own read, e the decoded bridge's rows read through the same
/// values (`Brain::read_with`); Norm scales e to r₁'s norm (`raw`: not).
/// Returns the fed read and cos(r₁, e) (the paper's Table 1b).
fn realign(r1: &[f32], e: &[f32], alpha: f32, raw: bool) -> (Vec<f32>, f32) {
    let norm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
    let (n1, ne) = (norm(r1), norm(e).max(1e-12));
    let cos = r1.iter().zip(e).map(|(a, b)| a * b).sum::<f32>() / (n1.max(1e-12) * ne);
    let s = if raw { 1.0 } else { n1 / ne };
    (r1.iter().zip(e).map(|(a, b)| (1.0 - alpha) * a + alpha * s * b).collect(), cos)
}

/// Tick 1 with the current weights, then Eq. 3: the read to feed from tick 2
/// on, the decoded line, the picked row's place in it (0 = name), cos(r₁, e).
fn realigned(ea: &mut Eager, p: &[Tensor], b: &Brain<CmmMemory>, it: &Item, bridge: Bridge, alpha: f32, raw: bool) -> (Vec<f32>, usize, usize, f32) {
    let (a1, _, spans, c, r1) = ticks(ea, p, b, it, 1, Force::Own, None);
    let (line, row, w) = bridge_weights(&a1[0].data, &spans, c, bridge);
    let mut rows = it.q.clone();
    for l in &it.lines { rows.extend_from_slice(l); }
    let x = ea.constant(Tensor::from_slice(&rows, c, D));
    let e = b.read_with(ea, p, &x, 1, c, &w);
    let (f, cos) = realign(&r1[0].data, &e.data, alpha, raw);
    (f, line, row - spans[line].0, cos)
}

fn main() {
    let env = |k: &str, d: u64| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    let seed = env("C27_SEED", 0);
    let steps = env("C27_STEPS", 20000) as usize;
    let n_test = env("C27_TEST", 512) as usize;
    let lr = 3e-4f32;
    let world = World::new(0xC27);
    let mut trng = SimpleRng::new(0xC27_7E57);
    let test: Vec<Item> = (0..n_test).map(|_| world.item(&mut trng)).collect();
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
        let mut rng = SimpleRng::new(0xC27 + seed);
        let mut store = ParamStore::new();
        let cfg = BrainConfig {
            d_lm: D, heads: 4, d_head: 32, n_action: 64, slots: 4, pairs_per_slot: 16, slot_rank: 16,
            persist: false, gate_bias: 0.0, pointer: true, ptr_dim: 32, ptr_temp: 1.0, ptr_keep: false,
            core: CtmCoreConfig { d_in: 64, d: 256, m_s: 4, nlm_hidden: 8, n_sync: 8, out_dims: 1, syn_depth: 1 },
        };
        let b = Brain::<CmmMemory>::build(cfg, &CmmConfig { m_l: 8, blocks: 1, heads: 4, ..Default::default() }, &mut store, &mut rng)
            .with_feed_proj(&mut store, &mut rng);
        // C27b: the fed read into the next pointer query (C27_RQ=1).
        let b = if std::env::var("C27_RQ").is_ok() { b.with_read_query(&mut store, &mut rng) } else { b };
        // C27d: inhibition of return in the tick loop (C27_INHIBIT=1).
        let b = if std::env::var("C27_INHIBIT").is_ok() { b.with_return_inhibition(&mut store, &mut rng) } else { b };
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Question rows 0..3, then two lines of 4 rows; 2 slots.
    fn spans() -> Vec<(usize, usize)> { vec![(3, 7), (7, 11)] }

    fn att(hot: &[(usize, f32)]) -> Vec<f32> {
        let c = 11;
        let mut a = vec![0.01f32; 2 * c];
        for &(j, v) in hot { a[j] = v; a[c + j] = v; }
        a
    }

    #[test]
    fn bridge_weights_pick_the_decoded_rows() {
        let (sp, c) = (spans(), 11);
        // Line 1 wins on the sum (attrs 9, 10), but the single largest row
        // is a question row (1), then line 0's attr (5).
        let a = att(&[(1, 0.9), (5, 0.5), (9, 0.3), (10, 0.3)]);
        let (l, r, w) = bridge_weights(&a, &sp, c, Bridge::Line);
        assert_eq!((l, r), (1, 7));
        assert_eq!(w, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.25, 0.25, 0.25, 0.25]);
        let (l, r, w) = bridge_weights(&a, &sp, c, Bridge::Name);
        assert_eq!((l, r), (1, 7), "the name is the top line's first row");
        assert_eq!(w.iter().sum::<f32>(), 1.0);
        assert_eq!(w[7], 1.0);
        let (l, r, w) = bridge_weights(&a, &sp, c, Bridge::Row);
        assert_eq!((l, r), (0, 5), "the top line row, never a question row");
        assert_eq!(w[5], 1.0);
        assert_eq!(w.iter().sum::<f32>(), 1.0);
        // Moving the attention moves the decode.
        let b = att(&[(1, 0.9), (4, 0.4), (5, 0.45), (6, 0.4)]);
        assert_eq!(bridge_weights(&b, &sp, c, Bridge::Name), (0, 3, vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]));
        let b = att(&[(5, 0.5), (8, 0.6)]);
        assert_eq!(bridge_weights(&b, &sp, c, Bridge::Row).1, 8);
    }

    #[test]
    fn visited_mask_covers_the_visited_lines_rows() {
        let (sp, c) = (spans(), 11);
        assert_eq!(visited_set(1, None), [1]);
        assert_eq!(visited_set(1, Some(1)), [1], "CHAINN / hard-own: the fed line is tick 1's");
        assert_eq!(visited_set(1, Some(0)), [1, 0], "CHAING: gold hop 1 and tick 1's own pick");
        let mk = visited_mask(&[1], &sp, c, 2);
        assert_eq!(mk.len(), 2 * c);
        for h in 0..2 {
            for j in 0..c { assert_eq!(mk[h * c + j], if (7..11).contains(&j) { -1e4 } else { 0.0 }, "slot {h} row {j}"); }
        }
        assert!(visited_mask(&[0, 1], &sp, c, 1)[3..].iter().all(|&x| x == -1e4));
        assert!(visited_mask(&[0, 1], &sp, c, 1)[..3].iter().all(|&x| x == 0.0), "question rows never masked");
    }

    #[test]
    fn realign_is_eq3() {
        let r1 = [3.0f32, 4.0, 0.0];
        let e = [0.0f32, 0.0, 10.0];
        let close = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-6);
        // α = 0: untouched; α = 1: the bridge, scaled to r₁'s norm (5).
        assert!(close(&realign(&r1, &e, 0.0, false).0, &r1));
        assert!(close(&realign(&r1, &e, 1.0, false).0, &[0.0, 0.0, 5.0]));
        assert!(close(&realign(&r1, &e, 1.0, true).0, &e));
        // α = 0.5 blends; orthogonal vectors have cos 0, parallel 1.
        let (f, cos) = realign(&r1, &e, 0.5, false);
        assert!(close(&f, &[1.5, 2.0, 2.5]));
        assert!(cos.abs() < 1e-6);
        assert!((realign(&r1, &[6.0, 8.0, 0.0], 0.3, false).1 - 1.0).abs() < 1e-6);
    }
}
