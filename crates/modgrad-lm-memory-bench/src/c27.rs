//! C27's synthetic two-hop world and its tick loop (ctm-lm.md §16; the
//! pre-registrations and results are in `src/bin/c27_synth_two_hop.rs`),
//! shared by the bench binary and the browser build (`modgrad-c27-wasm`),
//! so both run exactly the same code on a question.
//!
//! World (fixed per run): a vocabulary of random token vectors, N(0, 1) in
//! d = 128: 200 names, 400 attributes, 50 fillers, 4 question words. Every
//! occurrence of a token adds N(0, 0.3²) noise. Episode: 6 names, each in
//! exactly 2 of its 12 lines, each line [name, attr, attr, filler], lines
//! shuffled. Question: [qword, the hop-1 line's 2 attributes]; hop 2 is the
//! other line with the hop-1 line's name.

use modgrad_autograd::{Eager, Ops, Tensor};
use modgrad_compute::neuron::SimpleRng;
use modgrad_ctm::cmm::{CmmConfig, CmmMemory, CtmCoreConfig, ParamStore};
use modgrad_lm_memory::brain::{Brain, BrainConfig};
use modgrad_lm_memory::brain_file::Extension;
use serde::Serialize;

use crate::pointer::{cand_scores, top};

pub const D: usize = 128;
pub const NAMES: usize = 200;
pub const ATTRS: usize = 400;
pub const FILLERS: usize = 50;
pub const QWORDS: usize = 4;
pub const PER_EP: usize = 6;
pub const LINES: usize = 2 * PER_EP;
pub const NOISE: f32 = 0.3;
/// The world's vocabulary seed and the test set's episode seed.
pub const WORLD_SEED: u64 = 0xC27;
pub const TEST_SEED: u64 = 0xC27_7E57;
/// `SimpleRng` seed the brain is built from, per training seed.
pub fn build_seed(seed: u64) -> u64 { 0xC27 + seed }

/// The vocabulary's vectors: names, then attributes, fillers, question words.
pub struct World { pub vocab: Vec<Vec<f32>> }

/// A question's rows, its candidates' rows (12 lines × 4), hop 1 and hop 2.
/// `partner[i]`: the other line with line i's name. `qtok` / `tok`: the
/// vocabulary id of every row (names 0.., attributes from `NAMES`, fillers,
/// question words), for showing and editing the question.
#[derive(Clone, Debug)]
pub struct Item {
    pub q: Vec<f32>,
    pub lines: Vec<Vec<f32>>,
    pub hop1: usize,
    pub hop2: usize,
    pub partner: Vec<usize>,
    pub qtok: [usize; 3],
    pub tok: Vec<[usize; 4]>,
}

fn gauss(rng: &mut SimpleRng) -> f32 {
    let (u1, u2) = (rng.next_f32().max(1e-7), rng.next_f32());
    (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
}

/// What a vocabulary id is: `("name", 17)`, `("attr", 3)`, ….
pub fn token_kind(id: usize) -> (&'static str, usize) {
    if id < NAMES { ("name", id) }
    else if id < NAMES + ATTRS { ("attr", id - NAMES) }
    else if id < NAMES + ATTRS + FILLERS { ("filler", id - NAMES - ATTRS) }
    else { ("qword", id - NAMES - ATTRS - FILLERS) }
}

impl World {
    pub fn new(seed: u64) -> Self {
        let mut rng = SimpleRng::new(seed);
        let vocab = (0..NAMES + ATTRS + FILLERS + QWORDS).map(|_| (0..D).map(|_| gauss(&mut rng)).collect()).collect();
        Self { vocab }
    }
    fn row(&self, id: usize, rng: &mut SimpleRng, out: &mut Vec<f32>) {
        out.extend(self.vocab[id].iter().map(|&v| v + NOISE * gauss(rng)));
    }
    /// One episode and one question on it.
    pub fn item(&self, rng: &mut SimpleRng) -> Item {
        let pick = |rng: &mut SimpleRng, n: usize, k: usize| -> Vec<usize> {
            let mut v: Vec<usize> = (0..n).collect();
            for i in 0..k { let j = i + rng.below(n - i); v.swap(i, j); }
            v.truncate(k);
            v
        };
        let names = pick(rng, NAMES, PER_EP);
        let attrs = pick(rng, ATTRS, 4 * PER_EP);
        // Line l: name l / 2, attributes 2l and 2l + 1; then shuffled.
        let order = pick(rng, LINES, LINES);
        let mut lines = vec![Vec::new(); LINES];
        let mut tok = vec![[0usize; 4]; LINES];
        for (l, &slot) in order.iter().enumerate() {
            let mut r = Vec::with_capacity(4 * D);
            self.row(names[l / 2], rng, &mut r);
            self.row(NAMES + attrs[2 * l], rng, &mut r);
            self.row(NAMES + attrs[2 * l + 1], rng, &mut r);
            // The filler is drawn after the other rows' noise (rng order is the world).
            let f = NAMES + ATTRS + rng.below(FILLERS);
            self.row(f, rng, &mut r);
            lines[slot] = r;
            tok[slot] = [names[l / 2], NAMES + attrs[2 * l], NAMES + attrs[2 * l + 1], f];
        }
        let l1 = rng.below(LINES);
        let l2 = l1 ^ 1;
        let mut q = Vec::with_capacity(3 * D);
        let qw = NAMES + ATTRS + FILLERS + rng.below(QWORDS);
        self.row(qw, rng, &mut q);
        self.row(NAMES + attrs[2 * l1], rng, &mut q);
        self.row(NAMES + attrs[2 * l1 + 1], rng, &mut q);
        let mut partner = vec![0; LINES];
        for l in 0..LINES { partner[order[l]] = order[l ^ 1]; }
        Item { q, lines, hop1: order[l1], hop2: order[l2], partner, qtok: [qw, NAMES + attrs[2 * l1], NAMES + attrs[2 * l1 + 1]], tok }
    }
    /// The bench's test set: `n` questions from the fixed test seed (question
    /// i is the same for every n > i).
    pub fn test_set(&self, n: usize) -> Vec<Item> { self.items(TEST_SEED, n) }
    /// `n` questions from the episode rng seeded `seed`.
    pub fn items(&self, seed: u64, n: usize) -> Vec<Item> {
        let mut rng = SimpleRng::new(seed);
        (0..n).map(|_| self.item(&mut rng)).collect()
    }
}

impl Item {
    /// Hop 1 and hop 2 of a question on these lines, from the tokens alone:
    /// hop 1 the one line holding the most of the question's attributes (at
    /// least one; none on a tie), hop 2 the first other line with hop 1's
    /// name. On a generated item these are `hop1` / `hop2`.
    pub fn roles(qtok: &[usize; 3], tok: &[[usize; 4]]) -> (Option<usize>, Option<usize>) {
        let share: Vec<usize> = tok.iter().map(|t| qtok[1..].iter().filter(|a| t[1..3].contains(a)).count()).collect();
        let best = share.iter().copied().max().unwrap_or(0);
        let hop1 = (best > 0 && share.iter().filter(|&&s| s == best).count() == 1).then(|| share.iter().position(|&s| s == best).unwrap());
        let hop2 = hop1.and_then(|h| (0..tok.len()).find(|&j| j != h && tok[j][0] == tok[h][0]));
        (hop1, hop2)
    }

    /// The same episode with some rows' tokens changed (same number of lines,
    /// 4 rows each; a question of 3): a changed row is the new token's vector
    /// plus the noise its slot had (`row − vocab[old]`), an unchanged row is
    /// kept exactly. Hop 1 / hop 2 / partners are recomputed from the tokens
    /// ([`Self::roles`]; `usize::MAX` where there is none).
    pub fn edited(&self, world: &World, qtok: [usize; 3], tok: Vec<[usize; 4]>) -> Result<Item, String> {
        let nv = world.vocab.len();
        if tok.len() != self.tok.len() { return Err(format!("{} lines, the episode has {}", tok.len(), self.tok.len())); }
        if let Some(&bad) = qtok.iter().chain(tok.iter().flatten()).find(|&&t| t >= nv) { return Err(format!("token {bad} not in the vocabulary ({nv})")); }
        let swap = |rows: &[f32], old: &[usize], new: &[usize]| -> Vec<f32> {
            let mut out = rows.to_vec();
            for (j, (&o, &n)) in old.iter().zip(new).enumerate() {
                if o == n { continue; }
                for x in 0..D { out[j * D + x] = rows[j * D + x] - world.vocab[o][x] + world.vocab[n][x]; }
            }
            out
        };
        let lines = self.lines.iter().zip(self.tok.iter().zip(&tok)).map(|(r, (o, n))| swap(r, o, n)).collect();
        let q = swap(&self.q, &self.qtok, &qtok);
        let (h1, h2) = Self::roles(&qtok, &tok);
        let partner = (0..tok.len()).map(|i| (0..tok.len()).find(|&j| j != i && tok[j][0] == tok[i][0]).unwrap_or(i)).collect();
        Ok(Item { q, lines, hop1: h1.unwrap_or(usize::MAX), hop2: h2.unwrap_or(usize::MAX), partner, qtok, tok })
    }
}

/// C25's brain as C27 runs it.
pub fn brain_config() -> BrainConfig {
    BrainConfig {
        d_lm: D, heads: 4, d_head: 32, n_action: 64, slots: 4, pairs_per_slot: 16, slot_rank: 16,
        persist: false, gate_bias: 0.0, pointer: true, ptr_dim: 32, ptr_temp: 1.0, ptr_keep: false,
        core: CtmCoreConfig { d_in: 64, d: 256, m_s: 4, nlm_hidden: 8, n_sync: 8, out_dims: 1, syn_depth: 1 },
    }
}

pub fn cmm_config() -> CmmConfig { CmmConfig { m_l: 8, blocks: 1, heads: 4, ..Default::default() } }

/// The fed read's own projection always; C27b's read → query path with
/// `rq` (C27_RQ=1); C27d's inhibition of return with `inhibit`.
pub fn extensions(rq: bool, inhibit: bool) -> Vec<Extension> {
    let mut e = vec![Extension::FeedProj];
    if rq { e.push(Extension::ReadQuery); }
    if inhibit { e.push(Extension::ReturnInhibition); }
    e
}

/// A fresh C27 brain (C27's build seed for `seed`) and its parameters.
pub fn build_brain(seed: u64, ext: &[Extension]) -> (Brain<CmmMemory>, ParamStore) {
    let mut store = ParamStore::new();
    let b = Brain::<CmmMemory>::build_with(brain_config(), &cmm_config(), ext, &mut store, &mut SimpleRng::new(build_seed(seed)));
    (b, store)
}

/// `Read` (C27e): a precomputed read `[1, heads·d_head]`, fixed from tick 2 on.
pub enum Force { Own, Blank, Line(usize), Read(Vec<f32>) }

/// K ticks over [question; lines], after 2 ticks on the question alone; the
/// fed read replaced from tick 2 on per `force`; with `visited` (C27f) those
/// lines masked out of the pointer from tick 2 on. Also each tick's own read.
#[allow(clippy::type_complexity)]
pub fn ticks<O: Ops>(o: &mut O, p: &[O::Val], b: &Brain<CmmMemory>, it: &Item, k: usize, force: Force, visited: Option<&[usize]>)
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
pub fn visited_mask(visited: &[usize], spans: &[(usize, usize)], c: usize, m: usize) -> Vec<f32> {
    let mut row = vec![0.0f32; c];
    for &l in visited { let (lo, hi) = spans[l]; for x in &mut row[lo..hi] { *x = -1e4; } }
    row.repeat(m)
}

/// C27f: the lines this question's loop has visited by tick 2, the rule's
/// set: tick 1's own top line and the fed line (the same line for CHAINN
/// and hard-own; gold hop 1 for CHAING; none for own and blank).
pub fn visited_set(t1: usize, fed: Option<usize>) -> Vec<usize> {
    match fed { Some(l) if l != t1 => vec![t1, l], _ => vec![t1] }
}

/// C27e: what tick 1 decodes as the bridge (DiscoLoop's b_max), at three
/// granularities. `Line`: every row of the top line (= C27c's hard-own);
/// `Name`: the top line's name row (its first; the bridge token proper);
/// `Row`: the single line row with the most pointer attention (mean over
/// slots; question rows excluded), no structure assumed.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Bridge { Line, Name, Row }

impl Bridge {
    pub fn parse(s: &str) -> Self {
        match s { "line" => Bridge::Line, "name" => Bridge::Name, "row" => Bridge::Row, _ => panic!("C27_REALIGN: line, name or row, not {s:?}") }
    }
    pub fn tag(self) -> &'static str { match self { Bridge::Line => "line", Bridge::Name => "name", Bridge::Row => "row" } }
}

/// The decoded bridge as fixed read weights over the c rows (for
/// `Brain::read_with`), from tick 1's pointer attention `att` (`[M × c]`):
/// (its line, the row picked (`Line`: the span start), the weights).
pub fn bridge_weights(att: &[f32], spans: &[(usize, usize)], c: usize, bridge: Bridge) -> (usize, usize, Vec<f32>) {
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
pub fn realign(r1: &[f32], e: &[f32], alpha: f32, raw: bool) -> (Vec<f32>, f32) {
    let norm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
    let (n1, ne) = (norm(r1), norm(e).max(1e-12));
    let cos = r1.iter().zip(e).map(|(a, b)| a * b).sum::<f32>() / (n1.max(1e-12) * ne);
    let s = if raw { 1.0 } else { n1 / ne };
    (r1.iter().zip(e).map(|(a, b)| (1.0 - alpha) * a + alpha * s * b).collect(), cos)
}

/// Tick 1 with the current weights, then Eq. 3: the read to feed from tick 2
/// on, the decoded line, the picked row's place in it (0 = name), cos(r₁, e).
pub fn realigned(ea: &mut Eager, p: &[Tensor], b: &Brain<CmmMemory>, it: &Item, bridge: Bridge, alpha: f32, raw: bool) -> (Vec<f32>, usize, usize, f32) {
    let (a1, _, spans, c, r1) = ticks(ea, p, b, it, 1, Force::Own, None);
    let (line, row, w) = bridge_weights(&a1[0].data, &spans, c, bridge);
    let mut rows = it.q.clone();
    for l in &it.lines { rows.extend_from_slice(l); }
    let x = ea.constant(Tensor::from_slice(&rows, c, D));
    let e = b.read_with(ea, p, &x, 1, c, &w);
    let (f, cos) = realign(&r1[0].data, &e.data, alpha, raw);
    (f, line, row - spans[line].0, cos)
}

/// One question's realigned loop at every tick: what the bench's eval kind
/// `rl-<bridge>@<alpha>` computes (the bench reads ticks 1, 2, 4, 8, 16).
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct ChaseRun {
    /// Tick 1's own top line (the bench's `t1`).
    pub t1: usize,
    /// The decoded bridge's line (fed from tick 2 on) and its row in it.
    pub fed: usize,
    pub fed_row: usize,
    pub cos: f32,
    /// Masked from tick 2 on (empty without the visited rule).
    pub visited: Vec<usize>,
    /// `[tick][line]`: each line's pointer attention (`cand_scores`).
    pub scores: Vec<Vec<f32>>,
    /// `[tick][row]`: the attention on every percept row (the question's 3
    /// rows first, then 4 per line), mean over the slots.
    pub rows: Vec<Vec<f32>>,
    /// `[tick]`: the top line (last argmax on ties, as the bench counts).
    pub tops: Vec<usize>,
}

/// The bench's eval of kind `rl-<bridge>@<alpha>` on one question, `k`
/// ticks (Eager): tick 1 own, then tick 1's decoded bridge fed from tick 2
/// on; with `visited` (C27_VISITED) tick 1's top and the fed line masked.
#[allow(clippy::too_many_arguments)]
pub fn chase_rl(ea: &mut Eager, p: &[Tensor], b: &Brain<CmmMemory>, it: &Item, k: usize, bridge: Bridge, alpha: f32, raw: bool, visited: bool) -> ChaseRun {
    assert!(k >= 1);
    let (a1, _, spans, cn, _) = ticks(ea, p, b, it, 1, Force::Own, None);
    let t1 = top(&cand_scores(&a1[0].data, &spans, cn));
    let (r, line, row, cos) = realigned(ea, p, b, it, bridge, alpha, raw);
    let vis = visited.then(|| visited_set(t1, Some(line)));
    let (atts, _, spans, cn, _) = ticks(ea, p, b, it, k, Force::Read(r), vis.as_deref());
    let m = b.cfg.slots;
    let scores: Vec<Vec<f32>> = atts.iter().map(|a| cand_scores(&a.data, &spans, cn)).collect();
    let rows = atts.iter().map(|a| (0..cn).map(|j| (0..m).map(|h| a.data[h * cn + j]).sum::<f32>() / m as f32).collect()).collect();
    let tops = scores.iter().map(|s| top(s)).collect();
    ChaseRun { t1, fed: line, fed_row: row, cos, visited: vis.unwrap_or_default(), scores, rows, tops }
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

    /// The tokens describe the rows: each row is its token's vector plus
    /// noise of the world's scale, and the roles from tokens alone are the
    /// generator's hop 1 / hop 2 / partners.
    #[test]
    fn tokens_describe_the_generated_items() {
        let w = World::new(WORLD_SEED);
        for it in w.test_set(20) {
            assert_eq!(Item::roles(&it.qtok, &it.tok), (Some(it.hop1), Some(it.hop2)));
            for (l, t) in it.tok.iter().enumerate() {
                assert_eq!(it.tok[it.partner[l]][0], t[0], "partners share a name");
                for (j, &id) in t.iter().enumerate() {
                    let n = (0..D).map(|x| (it.lines[l][j * D + x] - w.vocab[id][x]).powi(2)).sum::<f32>() / D as f32;
                    assert!(n < 4.0 * NOISE * NOISE, "line {l} row {j}: residual variance {n}");
                }
            }
            for (j, &id) in it.qtok.iter().enumerate() {
                let n = (0..D).map(|x| (it.q[j * D + x] - w.vocab[id][x]).powi(2)).sum::<f32>() / D as f32;
                assert!(n < 4.0 * NOISE * NOISE, "question row {j}: residual variance {n}");
            }
            assert_eq!(token_kind(it.qtok[0]).0, "qword");
            assert_eq!(token_kind(it.tok[0][3]).0, "filler");
        }
    }

    /// An unchanged edit is the item exactly; moving hop 2's name onto
    /// another line moves hop 2 there.
    #[test]
    fn edits_keep_unchanged_rows_and_recompute_roles() {
        let w = World::new(WORLD_SEED);
        let it = w.test_set(3).pop().unwrap();
        let same = it.edited(&w, it.qtok, it.tok.clone()).unwrap();
        assert_eq!((&same.q, &same.lines, same.hop1, same.hop2), (&it.q, &it.lines, it.hop1, it.hop2));
        // Swap the names of hop 2 and a line that is neither hop.
        let other = (0..LINES).find(|&j| j != it.hop1 && j != it.hop2).unwrap();
        let mut tok = it.tok.clone();
        let (a, b) = (tok[it.hop2][0], tok[other][0]);
        tok[it.hop2][0] = b;
        tok[other][0] = a;
        let e = it.edited(&w, it.qtok, tok).unwrap();
        assert_eq!((e.hop1, e.hop2), (it.hop1, other));
        assert_eq!(e.lines[other][D..], it.lines[other][D..], "only the name row changes");
        assert!(it.edited(&w, it.qtok, vec![[0; 4]; 3]).is_err());
    }
}
