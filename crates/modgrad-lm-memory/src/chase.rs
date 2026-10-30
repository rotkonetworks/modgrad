//! Pointer chase over spans (C27e/C27f): the brain's tick loop follows a
//! chain of spans of its percept, one span per tick ("hop"), by two
//! discrete pieces and no new parameter.
//!
//! The percept's `c` rows hold candidate spans (row ranges, per batch item);
//! each span has one key row (by default its first). A tick's pointer
//! attention `[batch·M, c]` scores a span by its rows' attention summed,
//! mean over the item's M slots. Per hop t = 1..H:
//!   pick_t = the top span of tick t, among the spans not yet picked  (snap)
//!   tick t + 1 is fed the read of pick_t's key row alone (`Brain::read_with`
//!     on a one-hot row), in place of tick t's own soft read (a blend)
//!   tick t + 1's pointer logits get −1e4 on every row of every span picked
//!     so far (exactly zero attention and gradient there)   (visited set)
//! Hop 1 is neither fed nor masked. The visited set is cumulative, so a
//! chase never returns a span twice.
//!
//! C27f scored a non-cumulative variant (only tick 1's pick masked, the
//! same read fed at every tick from 2 on) because its fixed-read eval
//! repeats hop 2 at every later tick; with two hops the two are the same
//! computation (`tests::two_hops_is_the_masked_loop`). There the snapped
//! read went in detached and scaled to the tick's own read's norm
//! (DiscoLoop's Eq. 3 at α = 1); [`Chase::new`] does the same.
//!
//! Two knobs generalise it to C28g's reader (CHAINN, snap `entry`, visited
//! mask), which [`Chase::held`] sets: the fed read can be the picked span's
//! rows uniformly ([`Feed::Span`], `Brain::read_with` on the whole span, as
//! C28's `Force::Gold`) instead of its key row, and each hop from 2 on can
//! dwell several ticks with the same feed and mask held (`dwell`), the hop's
//! pick taken at its last tick. C28g fed tick 1's pick from tick 2 on and
//! read hop 2 at tick K: `Chase::held(2, K − 1)`.

use crate::brain::{Brain, BrainState, Steer};
use modgrad_autograd::{Ops, Tensor};
use modgrad_ctm::cmm::WorkingMemory;

/// Additive pointer logit on a visited row: exp(x − 1e4) underflows to
/// exactly 0 in f32 for any logit the pointer produces.
pub const VISITED: f32 = -1e4;

/// One span of the percept: rows `lo..hi`, its key row `lo + key`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Span {
    pub lo: usize,
    pub hi: usize,
    /// Offset of the key row within the span.
    pub key: usize,
}

impl Span {
    /// Rows `lo..hi`, keyed by the first.
    pub fn new(lo: usize, hi: usize) -> Self { Self::keyed(lo, hi, 0) }

    pub fn keyed(lo: usize, hi: usize, key: usize) -> Self {
        assert!(lo < hi && key < hi - lo, "span {lo}..{hi} with key offset {key}");
        Span { lo, hi, key }
    }

    pub fn key_row(&self) -> usize { self.lo + self.key }
}

/// The candidate spans of a batch of percepts, each `c` rows.
#[derive(Debug, Clone)]
pub struct Spans {
    c: usize,
    items: Vec<Vec<Span>>,
}

impl Spans {
    /// `items[b]`: batch item b's spans (any number, at least one), each
    /// within its `c` rows. Rows outside every span are never picked nor
    /// masked.
    pub fn new(c: usize, items: Vec<Vec<Span>>) -> Self {
        assert!(!items.is_empty());
        for (b, sp) in items.iter().enumerate() {
            assert!(!sp.is_empty(), "item {b} has no spans");
            for s in sp { assert!(s.hi <= c, "item {b}: span {}..{} past c = {c}", s.lo, s.hi); }
        }
        Spans { c, items }
    }

    pub fn batch(&self) -> usize { self.items.len() }

    /// Rows per percept.
    pub fn rows(&self) -> usize { self.c }

    pub fn item(&self, b: usize) -> &[Span] { &self.items[b] }

    /// Each span's share of a tick's attention `att` (`[batch·M, c]`):
    /// its rows summed, mean over the item's M slots. `[item][span]`.
    pub fn scores(&self, att: &[f32], m: usize) -> Vec<Vec<f32>> {
        let c = self.c;
        assert_eq!(att.len(), self.batch() * m * c);
        self.items.iter().enumerate().map(|(b, sp)| sp.iter().map(|s| {
            (0..m).map(|h| att[(b * m + h) * c + s.lo..(b * m + h) * c + s.hi].iter().sum::<f32>()).sum::<f32>() / m as f32
        }).collect()).collect()
    }

    /// Snap: per item, the top span by [`Self::scores`] among those not in
    /// `visited[b]` (ties to the lower id).
    pub fn top(&self, att: &[f32], m: usize, visited: &[Vec<usize>]) -> Vec<usize> {
        assert_eq!(visited.len(), self.batch());
        self.scores(att, m).iter().zip(visited).enumerate().map(|(b, (s, v))| {
            (0..s.len()).filter(|j| !v.contains(j)).fold(None, |best: Option<usize>, j| match best {
                Some(i) if s[i] >= s[j] => Some(i),
                _ => Some(j),
            }).unwrap_or_else(|| panic!("item {b}: every span visited"))
        }).collect()
    }

    /// The visited set's additive pointer mask `[batch·M, c]`: [`VISITED`]
    /// on every row of each span in `visited[b]`, in all of item b's M slot
    /// rows; 0 elsewhere.
    pub fn visited_mask(&self, visited: &[Vec<usize>], m: usize) -> Tensor {
        assert_eq!(visited.len(), self.batch());
        let c = self.c;
        let mut mk = vec![0.0f32; self.batch() * m * c];
        for (b, v) in visited.iter().enumerate() {
            for &j in v {
                let s = self.items[b][j];
                for h in 0..m { for x in &mut mk[(b * m + h) * c + s.lo..(b * m + h) * c + s.hi] { *x = VISITED; } }
            }
        }
        Tensor::from_slice(&mk, self.batch() * m, c)
    }

    /// Read weights (`batch·c`, for [`Brain::read_with`]): each item's
    /// picked span's rows uniformly (C28's `Force::Gold` on an entry).
    pub fn span_weights(&self, picks: &[usize]) -> Vec<f32> {
        assert_eq!(picks.len(), self.batch());
        let mut w = vec![0.0f32; self.batch() * self.c];
        for (b, &j) in picks.iter().enumerate() {
            let s = self.items[b][j];
            for x in &mut w[b * self.c + s.lo..b * self.c + s.hi] { *x = 1.0 / (s.hi - s.lo) as f32; }
        }
        w
    }

    /// Read weights (`batch·c`, for [`Brain::read_with`]): one on each
    /// item's picked span's key row.
    pub fn key_weights(&self, picks: &[usize]) -> Vec<f32> {
        assert_eq!(picks.len(), self.batch());
        let mut w = vec![0.0f32; self.batch() * self.c];
        for (b, &j) in picks.iter().enumerate() { w[b * self.c + self.items[b][j].key_row()] = 1.0; }
        w
    }
}

/// What a picked span feeds into the next tick.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Feed {
    /// Its key row alone (C27f).
    Key,
    /// All its rows, uniformly (C28g's snap `entry`).
    Span,
}

/// How to chase.
#[derive(Debug, Clone, Copy)]
pub struct Chase {
    /// Ticks, one span picked per tick; at most the fewest spans of any item.
    pub hops: usize,
    /// Scale each item's fed key read to the norm of the tick's own read
    /// (the scale itself a constant).
    pub match_norm: bool,
    /// Feed the key read as a constant: no gradient into the values that
    /// read it, only into what reads the fed input.
    pub detach: bool,
    pub feed: Feed,
    /// Ticks per hop from hop 2 on (≥ 1), the feed and mask held; the hop's
    /// pick is its last tick's. Hop 1 is always one tick.
    pub dwell: usize,
}

impl Chase {
    /// C27f's recipe: key row fed, norm-matched, detached, one tick per hop.
    pub fn new(hops: usize) -> Self { Chase { hops, match_norm: true, detach: true, feed: Feed::Key, dwell: 1 } }

    /// C28g's reader: the picked span's rows fed as read (not norm-matched,
    /// not detached, as C28's `Force::Gold`), each hop after the first
    /// `dwell` ticks.
    pub fn held(hops: usize, dwell: usize) -> Self { Chase { hops, match_norm: false, detach: false, feed: Feed::Span, dwell } }

    /// Ticks the chase runs: 1 + (hops − 1)·dwell.
    pub fn ticks(&self) -> usize { 1 + (self.hops - 1) * self.dwell }

    /// The tick (0-based) whose attention gives hop `h`'s (0-based) pick.
    pub fn pick_tick(&self, h: usize) -> usize { h * self.dwell }
}

/// A chase's picks and per-tick outputs (for training losses).
pub struct ChaseOut<V> {
    /// `[hop][item]`: the span picked at each hop, distinct per item.
    pub picks: Vec<Vec<usize>>,
    /// `[hop][item][span]`: the span scores the hop picked from (its pick
    /// tick's attention, so 0 on spans already visited).
    pub scores: Vec<Vec<Vec<f32>>>,
    /// Per tick ([`Chase::ticks`]; one per hop at `dwell` 1): the pointer
    /// attention `[batch·M, c]` (masked from tick 2 on) and the block state
    /// z, as [`Brain::chunk_ticks`].
    pub ticks: Vec<(V, V)>,
    /// Per tick: the tick's own soft read `[batch, heads·d_head]`.
    pub reads: Vec<V>,
}

impl<M: WorkingMemory> Brain<M> {
    /// Chase `spans` through `percept` (`[batch·c, d_lm]`) from `st`, one
    /// span per tick for `chase.hops` ticks (see the module doc). Needs
    /// `pointer`. Works on any [`Ops`]: the picks come from the backend's
    /// own forward values, so a `Tape` run picks what an `Eager` run does.
    pub fn chase<O: Ops>(&self, o: &mut O, p: &[O::Val], st: &mut BrainState<O::Val, M>, percept: &O::Val,
                         spans: &Spans, chase: &Chase) -> ChaseOut<O::Val> {
        let (batch, c, m, hops) = (spans.batch(), spans.rows(), self.cfg.slots, chase.hops);
        assert!(hops >= 1 && chase.dwell >= 1);
        let fewest = (0..batch).map(|b| spans.item(b).len()).min().unwrap();
        assert!(hops <= fewest, "{hops} hops over as few as {fewest} spans: a later hop would have nothing left");
        let mut visited: Vec<Vec<usize>> = vec![Vec::with_capacity(hops); batch];
        let mut picks = Vec::with_capacity(hops);
        let mut scores = Vec::with_capacity(hops);
        let ticks = chase.ticks();
        // The steer of the hop being dwelt on (feed, mask), held between picks.
        let mut held: Option<(O::Val, O::Val)> = None;
        let (out, reads) = self.chunk_ticks_steered(o, p, st, percept, batch, c, ticks, true, &mut |o, t, att, own| {
            if t % chase.dwell != 0 {
                if t + 1 == ticks { return Steer { feed: None, mask: None }; }
                let (f, mk) = held.clone().expect("a held steer between picks");
                return Steer { feed: Some(f), mask: Some(mk) };
            }
            let a = o.to_tensor(att).data;
            let pick = spans.top(&a, m, &visited);
            scores.push(spans.scores(&a, m));
            for (v, &j) in visited.iter_mut().zip(&pick) { v.push(j); }
            picks.push(pick.clone());
            if t + 1 == ticks { return Steer { feed: None, mask: None }; }
            let w = match chase.feed { Feed::Key => spans.key_weights(&pick), Feed::Span => spans.span_weights(&pick) };
            let e = self.read_with(o, p, percept, batch, c, &w);
            let e = if chase.detach { let t = o.to_tensor(&e); o.constant(t) } else { e };
            let e = if chase.match_norm {
                let (r, et) = (o.to_tensor(own.unwrap()), o.to_tensor(&e));
                let w = r.data.len() / batch;
                let norm = |x: &[f32]| x.iter().map(|v| v * v).sum::<f32>().sqrt();
                let mut d = vec![0.0f32; batch * batch];
                for b in 0..batch { d[b * batch + b] = norm(&r.data[b * w..(b + 1) * w]) / norm(&et.data[b * w..(b + 1) * w]).max(1e-12); }
                let d = o.constant(Tensor::from_slice(&d, batch, batch));
                o.matmul(&d, &e)
            } else { e };
            let mask = o.constant(spans.visited_mask(&visited, m));
            held = Some((e.clone(), mask.clone()));
            Steer { feed: Some(e), mask: Some(mask) }
        });
        debug_assert_eq!(picks.len(), hops);
        ChaseOut { picks, scores, ticks: out, reads }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brain::tests::{liven, small_cfg_pointer};
    use crate::brain::BrainConfig;
    use modgrad_autograd::{Eager, Tape};
    use modgrad_compute::neuron::SimpleRng;
    use modgrad_ctm::cmm::{NoMemory, ParamStore};

    const C: usize = 9;
    const DL: usize = 6;

    /// Two items with different layouts: item 0 has a 1-row prefix and
    /// three spans (the last keyed on its second row), item 1 four spans.
    fn spans() -> Spans {
        Spans::new(C, vec![
            vec![Span::new(1, 3), Span::new(3, 6), Span::keyed(6, 9, 1)],
            vec![Span::new(0, 2), Span::new(2, 4), Span::new(4, 7), Span::new(7, 9)],
        ])
    }

    fn percept(batch: usize, seed: usize) -> Vec<f32> {
        (0..batch * C * DL).map(|i| ((i * 13 + seed * 101) as f32 * 0.29).sin() * 2.0).collect()
    }

    fn brain(store: &mut ParamStore) -> Brain<NoMemory> {
        let cfg = BrainConfig { persist: false, ..small_cfg_pointer(DL) };
        let b = Brain::<NoMemory>::build(cfg, &(), store, &mut SimpleRng::new(61))
            .with_feed_proj(store, &mut SimpleRng::new(62)).with_read_query(store, &mut SimpleRng::new(63));
        liven(store, 27);
        b
    }

    fn run<O: Ops>(o: &mut O, p: &[O::Val], b: &Brain<NoMemory>, sp: &Spans, ch: &Chase) -> ChaseOut<O::Val> {
        let mut st = b.init(o, p, sp.batch());
        let x = o.constant(Tensor::from_slice(&percept(sp.batch(), 3), sp.batch() * C, DL));
        b.chase(o, p, &mut st, &x, sp, ch)
    }

    #[test]
    fn mask_and_key_weights_follow_each_items_layout() {
        let sp = spans();
        let m = 2;
        let mk = sp.visited_mask(&[vec![2], vec![0, 3]], m);
        assert_eq!((mk.rows, mk.cols), (2 * m, C));
        let masked = [vec![6, 7, 8], vec![0, 1, 7, 8]];
        for b in 0..2 { for h in 0..m { for j in 0..C {
            let want = if masked[b].contains(&j) { VISITED } else { 0.0 };
            assert_eq!(mk.data[(b * m + h) * C + j], want, "item {b} slot {h} row {j}");
        } } }
        let w = sp.key_weights(&[2, 1]);
        let hot: Vec<usize> = (0..w.len()).filter(|&i| w[i] != 0.0).collect();
        assert_eq!(hot, [7, C + 2], "item 0's span 2 keys on its second row; item 1's span 1 on its first");
        assert_eq!(w.iter().sum::<f32>(), 2.0);
    }

    #[test]
    fn snap_picks_the_argmax_span() {
        let sp = spans();
        let m = 2;
        let mut att = vec![0.01f32; 2 * m * C];
        // Item 0: row 0 (outside every span) is largest but never picked;
        // span 1 (rows 3..6) wins on the sum over a single larger row in span 2.
        for h in 0..m { att[h * C] = 0.9; att[h * C + 4] = 0.3; att[h * C + 5] = 0.3; att[h * C + 7] = 0.5; }
        // Item 1: only slot 1 looks at span 3; slot 0 at span 0, less.
        att[(m) * C + 1] = 0.4;
        att[(m + 1) * C + 8] = 0.6;
        let s = sp.scores(&att, m);
        assert_eq!(s.len(), 2);
        assert_eq!((s[0].len(), s[1].len()), (3, 4));
        assert_eq!(sp.top(&att, m, &[vec![], vec![]]), [1, 3]);
        // Excluding the winners picks the runners-up.
        assert_eq!(sp.top(&att, m, &[vec![1], vec![3]]), [2, 0]);
    }

    /// A random brain chases as many hops as item 0 has spans: three
    /// distinct picks per item, every hop's attention on the spans picked
    /// before it exactly zero (in all of its item's slot rows), and the
    /// unvisited spans still looked at.
    #[test]
    fn chase_never_revisits_and_masks_exactly() {
        let mut store = ParamStore::new();
        let b = brain(&mut store);
        let mut e = Eager;
        let p = store.lift(&mut e);
        let sp = spans();
        let hops = 3;
        let out = run(&mut e, &p, &b, &sp, &Chase::new(hops));
        assert_eq!((out.picks.len(), out.ticks.len(), out.reads.len()), (hops, hops, hops));
        let m = b.cfg.slots;
        for item in 0..2 {
            let mut seen: Vec<usize> = out.picks.iter().map(|pk| pk[item]).collect();
            seen.sort();
            seen.dedup();
            assert_eq!(seen.len(), hops, "item {item}: picks {:?}", out.picks);
        }
        for t in 0..hops {
            let a = &out.ticks[t].0.data;
            // The pick is the snap of this tick's own attention.
            let prev: Vec<Vec<usize>> = (0..2).map(|i| out.picks[..t].iter().map(|pk| pk[i]).collect()).collect();
            assert_eq!(sp.top(a, m, &prev), out.picks[t]);
            for item in 0..2 { for (j, s) in sp.item(item).iter().enumerate() {
                let mass: Vec<f32> = (0..m).flat_map(|h| a[(item * m + h) * C + s.lo..(item * m + h) * C + s.hi].to_vec()).collect();
                if prev[item].contains(&j) {
                    assert!(mass.iter().all(|&x| x == 0.0), "hop {} item {item} span {j}: {mass:?}", t + 1);
                } else {
                    assert!(mass.iter().sum::<f32>() > 1e-4, "hop {} item {item} span {j} unvisited but unseen", t + 1);
                }
            } }
        }
        // Item 1 has a fourth span: one more hop still never repeats there.
        let one = Spans::new(C, vec![sp.item(1).to_vec()]);
        let out = run(&mut e, &p, &b, &one, &Chase::new(4));
        let mut all: Vec<usize> = out.picks.iter().map(|pk| pk[0]).collect();
        all.sort();
        assert_eq!(all, [0, 1, 2, 3]);
    }

    #[test]
    #[should_panic(expected = "nothing left")]
    fn more_hops_than_spans_is_refused() {
        let mut store = ParamStore::new();
        let b = brain(&mut store);
        let mut e = Eager;
        let p = store.lift(&mut e);
        run(&mut e, &p, &b, &spans(), &Chase::new(4));
    }

    /// The same parameters on `Eager` and `Tape`: the same picks and the
    /// same attention, with and without detach; and the tape backpropagates
    /// a loss on every hop's attention to finite, non-zero parameter
    /// gradients.
    #[test]
    fn tape_matches_eager() {
        let mut store = ParamStore::new();
        let b = brain(&mut store);
        let sp = spans();
        for detach in [true, false] {
            let ch = Chase { detach, ..Chase::new(3) };
            let mut e = Eager;
            let pe = store.lift(&mut e);
            let oe = run(&mut e, &pe, &b, &sp, &ch);
            let mut t = Tape::new();
            let leaves = store.lift_tape(&mut t);
            let ot = run(&mut t, &leaves, &b, &sp, &ch);
            assert_eq!(oe.picks, ot.picks, "detach {detach}");
            for (a, v) in oe.ticks.iter().zip(&ot.ticks) {
                let d = a.0.data.iter().zip(&t.vals[v.0.0].data).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
                assert!(d < 1e-6, "detach {detach}: attention differs by {d}");
            }
            let atts: Vec<_> = ot.ticks.iter().map(|(a, _)| *a).collect();
            let all = t.vcat(&atts);
            let n = t.vals[all.0].data.len();
            let flat = t.reshape(all, 1, n);
            let seed: Vec<f32> = (0..n).map(|i| ((i * 5 % 7) as f32) - 3.0).collect();
            let g = store.collect_grads(&t.backward_seeded(flat, &seed), &leaves);
            assert!(g.iter().all(|x| x.is_finite()));
            assert!(g.iter().any(|&x| x.abs() > 1e-6));
        }
    }

    /// `Chase::held(2, K − 1)` is C28g's eval of its CHAINN reader: tick 1's
    /// pick, its whole span read uniformly (`read_with`, not norm-matched),
    /// fed at every tick from 2 on with that span masked, hop 2 read at
    /// tick K. Scores per hop are the pick tick's span scores.
    #[test]
    fn held_chase_is_the_fixed_feed_loop() {
        let mut store = ParamStore::new();
        let b = brain(&mut store);
        let mut e = Eager;
        let p = store.lift(&mut e);
        let sp = spans();
        let m = b.cfg.slots;
        for dwell in [1usize, 3] {
            let ch = Chase::held(2, dwell);
            assert_eq!(ch.ticks(), 1 + dwell);
            let out = run(&mut e, &p, &b, &sp, &ch);
            assert_eq!((out.picks.len(), out.scores.len(), out.ticks.len()), (2, 2, 1 + dwell));
            let x = e.constant(Tensor::from_slice(&percept(2, 3), 2 * C, DL));
            let pick = out.picks[0].clone();
            let force = b.read_with(&mut e, &p, &x, 2, C, &sp.span_weights(&pick));
            let mk = sp.visited_mask(&pick.iter().map(|&j| vec![j]).collect::<Vec<_>>(), m);
            let mut st = b.init(&mut e, &p, 2);
            let (fixed, _) = b.chunk_ticks_masked(&mut e, &p, &mut st, &x, 2, C, 1 + dwell, true, Some(force), Some(&mk));
            for t in 0..=dwell {
                let d = out.ticks[t].0.data.iter().zip(&fixed[t].0.data).map(|(a, c)| (a - c).abs()).fold(0.0f32, f32::max);
                assert!(d < 1e-5, "dwell {dwell} tick {}: chase vs fixed-feed loop differ by {d}", t + 1);
            }
            let last = &fixed[dwell].0.data;
            assert_eq!(sp.top(last, m, &[vec![pick[0]], vec![pick[1]]]), out.picks[1]);
            assert_eq!(out.scores[1], sp.scores(&out.ticks[ch.pick_tick(1)].0.data, m));
            for i in 0..2 { assert_eq!(out.scores[1][i][pick[i]], 0.0, "visited span scores 0"); }
        }
        // Span weights: uniform over the span, one per item.
        let w = sp.span_weights(&[2, 0]);
        assert_eq!(&w[6..9], &[1.0 / 3.0; 3]);
        assert_eq!(&w[C..C + 2], &[0.5, 0.5]);
        assert!((w.iter().sum::<f32>() - 2.0).abs() < 1e-6);
    }

    /// Two hops is C27f's masked loop: tick 2 fed tick 1's snapped key
    /// read (norm-matched, constant) with tick 1's pick masked, through
    /// `chunk_ticks_masked`.
    #[test]
    fn two_hops_is_the_masked_loop() {
        let mut store = ParamStore::new();
        let b = brain(&mut store);
        let mut e = Eager;
        let p = store.lift(&mut e);
        let sp = spans();
        let m = b.cfg.slots;
        let out = run(&mut e, &p, &b, &sp, &Chase::new(2));
        let x = e.constant(Tensor::from_slice(&percept(2, 3), 2 * C, DL));
        let pick: Vec<usize> = out.picks[0].clone();
        let r1 = &out.reads[0].data;
        let k = b.read_with(&mut e, &p, &x, 2, C, &sp.key_weights(&pick));
        let w = r1.len() / 2;
        let norm = |v: &[f32]| v.iter().map(|a| a * a).sum::<f32>().sqrt();
        let f: Vec<f32> = (0..2).flat_map(|i| {
            let s = norm(&r1[i * w..(i + 1) * w]) / norm(&k.data[i * w..(i + 1) * w]);
            k.data[i * w..(i + 1) * w].iter().map(move |v| v * s).collect::<Vec<_>>()
        }).collect();
        let force = e.constant(Tensor::from_slice(&f, 2, w));
        let mk = sp.visited_mask(&pick.iter().map(|&j| vec![j]).collect::<Vec<_>>(), m);
        let mut st = b.init(&mut e, &p, 2);
        let (fixed, _) = b.chunk_ticks_masked(&mut e, &p, &mut st, &x, 2, C, 2, true, Some(force), Some(&mk));
        for t in 0..2 {
            let d = out.ticks[t].0.data.iter().zip(&fixed[t].0.data).map(|(a, c)| (a - c).abs()).fold(0.0f32, f32::max);
            assert!(d < 1e-5, "tick {}: chase vs masked loop differ by {d}", t + 1);
        }
        assert_eq!(sp.top(&fixed[1].0.data, m, &[vec![pick[0]], vec![pick[1]]]), out.picks[1]);
    }
}
