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

enum Force { Own, Blank, Line(usize) }

/// K ticks over [question; lines], after 2 ticks on the question alone; the
/// fed read replaced from tick 2 on per `force`.
fn ticks<O: Ops>(o: &mut O, p: &[O::Val], b: &Brain<CmmMemory>, it: &Item, k: usize, force: Force)
                 -> (Vec<O::Val>, Vec<O::Val>, Vec<(usize, usize)>, usize) {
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
    };
    let (out, _) = b.chunk_ticks_swap(o, p, &mut st, &x, 1, c, k, true, force);
    let (atts, zs) = out.into_iter().unzip();
    (atts, zs, spans, c)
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
        let (t0, mut lsum) = (Instant::now(), 0.0f32);
        for step in 0..steps {
            let it = world.item(&mut rng);
            let k = if chain { 4 + rng.below(13) } else { 1 };
            let mut tape = Tape::new();
            let leaves = store.lift_tape(&mut tape);
            // CHAINH (C27c): fed its own tick-1 top line, held fixed; no gold.
            let force = match arm {
                "CHAING" => Force::Line(it.hop1),
                "CHAINH" => { let mut ea = Eager; let p = store.lift(&mut ea); let (a1, _, sp, cn) = ticks(&mut ea, &p, &b, &it, 1, Force::Own); Force::Line(top(&cand_scores(&a1[0].data, &sp, cn))) }
                _ => Force::Own,
            };
            let (atts, zs, spans, cn) = ticks(&mut tape, &leaves, &b, &it, k, force);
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
        if let Some(e) = store.entries.iter().find(|e| e.name == "brain.ptr.inhibit") {
            println!("{arm:6} learned inhibition λ {:.3}", store.data[e.offset]);
        }
        let mut ea = Eager;
        let p = store.lift(&mut ea);
        let ks = [1usize, 2, 4, 8, 16];
        let kinds: &[&str] = if chain { &["own", "hard-own", "gold", "blank", "wrong"] } else { &["own"] };
        // C27c: per-question candidate scores at each K, per kind.
        let mut dump = String::new();
        let mut h1 = 0usize;
        let mut t1s = Vec::with_capacity(n_test);
        for it in &test {
            let (atts, _, spans, cn) = ticks(&mut ea, &p, &b, it, 1, Force::Own);
            let t1 = top(&cand_scores(&atts[0].data, &spans, cn));
            h1 += (t1 == it.hop1) as usize;
            t1s.push(t1);
        }
        println!("{arm:6} tick 1 hop1 @1 {:5.1}", pc(h1));
        for &kind in kinds {
            // hop 2 @1; top on the fed line; top on the fed line's partner;
            // hop 2 @1 with the fed line left out.
            let (mut hits, mut on_fed, mut on_partner, mut excl) = (vec![0usize; ks.len()], vec![0usize; ks.len()], vec![0usize; ks.len()], vec![0usize; ks.len()]);
            for (i, it) in test.iter().enumerate() {
                // "wrong": a line that is neither hop 1 nor hop 2.
                let wrong = (0..2 * PER_EP).map(|j| (it.hop1 + 1 + (i + j) % (2 * PER_EP - 1)) % (2 * PER_EP)).find(|&j| j != it.hop1 && j != it.hop2).unwrap();
                let fed = match kind { "hard-own" => Some(t1s[i]), "gold" => Some(it.hop1), "wrong" => Some(wrong), _ => None };
                let f = match (kind, fed) { ("own", _) => Force::Own, (_, Some(l)) => Force::Line(l), _ => Force::Blank };
                let (atts, _, spans, cn) = ticks(&mut ea, &p, &b, it, 16, f);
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
