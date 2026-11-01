//! The trained board encoder of M3c (docs/design/carlsen-test.md §11): a small
//! MLP over the 768-dim piece-square one-hot whose 64-bit sign code is trained
//! contrastively, so positions of one game and of one player land close in
//! Hamming distance. It is a [`BoardCoder`], used by `SketchDecider::with_coder`
//! as arm `learned`.
//!
//! Trained on *training-split games only* (never a store's, a held-out or a
//! cue's game; the caller passes them). Manual backward on `crate::nn` (GEMMs,
//! `Param`, AdamW): the stack the other `modgrad-tasks` models train with. The
//! loss gradient is checked against finite differences in the tests.

use super::chess_recall::{
    anchor_plies, far_plies, hamming, held_anchor_plies, pack, piece_square_active, BoardCoder, RecallGame, SimHash,
    ANCHOR_FIRST, PIECE_SQUARE_DIM,
};
use crate::nn::{gelu, gelu_grad, gemm, linear_bwd, linear_fwd, AdamHyper, Param};
use modgrad_chess::parse_uci;
use modgrad_chess::shakmaty::{Chess, Position};
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::Path;

pub const IN: usize = PIECE_SQUARE_DIM;
/// Code length in bits (8 bytes, like `SimHash`).
pub const CODE_BITS: usize = 64;

// ---------------------------------------------------------------------------
// The encoder
// ---------------------------------------------------------------------------

/// `Linear(768 -> hidden)`, GELU, `Linear(hidden -> 64)`; the code is the sign
/// of the output (before `tanh`).
#[derive(Clone)]
pub struct RecallEncoder {
    pub hidden: usize,
    /// `[hidden x IN]`, `[hidden]`, `[CODE_BITS x hidden]`, `[CODE_BITS]`.
    w1: Vec<f32>,
    b1: Vec<f32>,
    w2: Vec<f32>,
    b2: Vec<f32>,
    /// `w1` transposed to `[IN x hidden]` for the sparse first layer.
    w1t: Vec<f32>,
}

impl RecallEncoder {
    fn from_parts(hidden: usize, w1: Vec<f32>, b1: Vec<f32>, w2: Vec<f32>, b2: Vec<f32>) -> Self {
        let mut w1t = vec![0.0f32; IN * hidden];
        for o in 0..hidden {
            for f in 0..IN {
                w1t[f * hidden + o] = w1[o * IN + f];
            }
        }
        Self { hidden, w1, b1, w2, b2, w1t }
    }

    pub fn n_params(&self) -> usize {
        self.w1.len() + self.b1.len() + self.w2.len() + self.b2.len()
    }

    /// The 64 outputs before `tanh`.
    pub fn pre_code(&self, board: &[u64; 4]) -> [f32; CODE_BITS] {
        let h = self.hidden;
        let mut a = self.b1.clone();
        for f in piece_square_active(board) {
            for (x, w) in a.iter_mut().zip(&self.w1t[f * h..(f + 1) * h]) {
                *x += w;
            }
        }
        a.iter_mut().for_each(|x| *x = gelu(*x));
        let mut u = [0.0f32; CODE_BITS];
        for (j, uj) in u.iter_mut().enumerate() {
            *uj = self.b2[j] + self.w2[j * h..(j + 1) * h].iter().zip(&a).map(|(w, x)| w * x).sum::<f32>();
        }
        u
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        let mut out = Vec::with_capacity(16 + 4 * self.n_params());
        out.extend_from_slice(b"RENC0001");
        out.extend_from_slice(&(self.hidden as u64).to_le_bytes());
        for v in [&self.w1, &self.b1, &self.w2, &self.b2] {
            for x in v.iter() {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        std::fs::write(path, out).map_err(|e| format!("{}: {e}", path.display()))
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let b = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        if b.len() < 16 || &b[..8] != b"RENC0001" {
            return Err(format!("{}: not an encoder file", path.display()));
        }
        let hidden = u64::from_le_bytes(b[8..16].try_into().unwrap()) as usize;
        let sizes = [hidden * IN, hidden, CODE_BITS * hidden, CODE_BITS];
        if hidden == 0 || hidden > 1 << 16 || b.len() != 16 + 4 * sizes.iter().sum::<usize>() {
            return Err(format!("{}: wrong size for hidden = {hidden}", path.display()));
        }
        let mut at = 16;
        let mut take = |n: usize| -> Vec<f32> {
            let v = b[at..at + 4 * n].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            at += 4 * n;
            v
        };
        let (w1, b1, w2, b2) = (take(sizes[0]), take(sizes[1]), take(sizes[2]), take(sizes[3]));
        Ok(Self::from_parts(hidden, w1, b1, w2, b2))
    }
}

impl BoardCoder for RecallEncoder {
    fn code(&self, board: &[u64; 4]) -> u64 {
        self.pre_code(board).iter().enumerate().fold(0u64, |c, (j, &u)| c | ((u > 0.0) as u64) << j)
    }
}

// ---------------------------------------------------------------------------
// Training data
// ---------------------------------------------------------------------------

/// A game as positions: `boards[q - ANCHOR_FIRST]` is the board after ply `q`
/// for `q` in `ANCHOR_FIRST..plies`; `players` are interned ids of white, black.
pub struct TrainGame {
    pub id: String,
    pub plies: usize,
    pub boards: Vec<[u64; 4]>,
    pub players: [u32; 2],
}

impl TrainGame {
    /// `None` if a move does not replay or the game is too short.
    pub fn new(g: &RecallGame, players: &mut HashMap<String, u32>) -> Option<Self> {
        let plies = g.plies();
        if plies <= ANCHOR_FIRST as usize + 1 {
            return None;
        }
        let mut pos = Chess::default();
        let mut boards = Vec::with_capacity(plies);
        for (i, u) in g.moves.split(' ').enumerate() {
            pos.play_unchecked(parse_uci(&pos, u)?);
            if i as u32 + 1 >= ANCHOR_FIRST && i + 1 < plies {
                boards.push(pack(pos.board()));
            }
        }
        let mut intern = |n: &String| {
            let k = players.len() as u32;
            *players.entry(n.clone()).or_insert(k)
        };
        Some(Self { id: g.id.clone(), plies, boards, players: [intern(&g.white), intern(&g.black)] })
    }
    fn board_at(&self, ply: u32) -> Option<&[u64; 4]> {
        self.boards.get(ply.checked_sub(ANCHOR_FIRST)? as usize)
    }
}

/// Labels of one training pair: its games and its players.
#[derive(Clone, Copy, Default)]
pub(crate) struct PairLabel {
    pub games: [u32; 2],
    pub players: [u32; 4],
}

fn conflict(a: &PairLabel, b: &PairLabel) -> bool {
    a.games.iter().any(|g| b.games.contains(g)) || a.players.iter().any(|p| b.players.contains(p))
}

// ---------------------------------------------------------------------------
// The trainer
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
pub struct TrainCfg {
    pub hidden: usize,
    pub steps: usize,
    /// Pairs per batch.
    pub batch: usize,
    pub lr: f32,
    pub warmup: usize,
    pub wd: f32,
    pub clip: f32,
    pub tau: f32,
    /// Weight of `mean(1 - z^2)`.
    pub lam_sat: f32,
    /// Weight of the bit-balance term.
    pub lam_bal: f32,
    /// Probability that a positive is a same-game position (else same player).
    pub p_same_game: f64,
    pub seed: u64,
}

impl Default for TrainCfg {
    fn default() -> Self {
        Self {
            hidden: 512,
            steps: 6000,
            batch: 1024,
            lr: 1e-3,
            warmup: 200,
            wd: 0.01,
            clip: 1.0,
            tau: 0.1,
            lam_sat: 0.05,
            lam_bal: 0.1,
            p_same_game: 0.5,
            seed: 0,
        }
    }
}

struct Net {
    w1: Param,
    b1: Param,
    w2: Param,
    b2: Param,
    hidden: usize,
}

/// Mean softmax cross-entropy of the diagonal over each row of `s` (`m x m`),
/// entries with `!ok` masked out. Returns (sum of row losses, row softmax).
fn row_softmax(s: &[f32], ok: &[bool], m: usize) -> (f64, Vec<f32>) {
    let mut p = vec![0.0f32; m * m];
    let loss: f64 = p
        .par_chunks_mut(m)
        .enumerate()
        .map(|(i, pr)| {
            let sr = &s[i * m..(i + 1) * m];
            let okr = &ok[i * m..(i + 1) * m];
            let mx = (0..m).filter(|&j| okr[j]).map(|j| sr[j]).fold(f32::NEG_INFINITY, f32::max);
            let mut den = 0.0f64;
            for j in 0..m {
                if okr[j] {
                    let e = ((sr[j] - mx) as f64).exp();
                    pr[j] = e as f32;
                    den += e;
                }
            }
            for x in pr.iter_mut() {
                *x = (*x as f64 / den) as f32;
            }
            -(sr[i] - mx) as f64 + den.ln()
        })
        .sum();
    (loss, p)
}

impl Net {
    fn new(hidden: usize, rng: &mut impl Rng) -> Self {
        Self {
            w1: Param::uniform(hidden * IN, IN, rng),
            b1: Param::zeros(hidden),
            w2: Param::uniform(CODE_BITS * hidden, hidden, rng),
            b2: Param::zeros(CODE_BITS),
            hidden,
        }
    }
    fn params(&mut self) -> [&mut Param; 4] {
        [&mut self.w1, &mut self.b1, &mut self.w2, &mut self.b2]
    }

    /// `(pre-activation, activation, z)` for `rows` one-hot rows `x`.
    fn forward(&self, x: &[f32], rows: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let hpre = linear_fwd(x, &self.w1.w, &self.b1.w, rows, IN, self.hidden);
        let h: Vec<f32> = hpre.iter().map(|&v| gelu(v)).collect();
        let u = linear_fwd(&h, &self.w2.w, &self.b2.w, rows, self.hidden, CODE_BITS);
        let z = u.iter().map(|&v| v.tanh()).collect();
        (hpre, h, z)
    }

    /// Loss of a batch of `m` pairs (anchors in rows `0..m` of `x`, positives
    /// in `m..2m`), adding its gradient to the params' `g`. Returns the total
    /// loss and its InfoNCE part.
    fn loss_grad(&mut self, x: &[f32], labels: &[PairLabel], cfg: &TrainCfg) -> (f32, f32) {
        let m = labels.len();
        let rows = 2 * m;
        let (hpre, h, z) = self.forward(x, rows);
        let (total, nce, dz) = contrastive_loss(&z, labels, cfg);
        // Through tanh, then the two linear layers.
        let du: Vec<f32> = dz.iter().zip(&z).map(|(d, zv)| d * (1.0 - zv * zv)).collect();
        let dh = linear_bwd(&du, &h, &self.w2.w, &mut self.w2.g, &mut self.b2.g, rows, self.hidden, CODE_BITS, true);
        let dhpre: Vec<f32> = dh.iter().zip(&hpre).map(|(d, p)| d * gelu_grad(*p)).collect();
        linear_bwd(&dhpre, x, &self.w1.w, &mut self.w1.g, &mut self.b1.g, rows, IN, self.hidden, false);
        (total, nce)
    }

    fn into_encoder(self) -> RecallEncoder {
        RecallEncoder::from_parts(self.hidden, self.w1.w, self.b1.w, self.w2.w, self.b2.w)
    }
}

/// The contrastive loss of `m` pairs on the `tanh` codes `z` (`2m x CODE_BITS`,
/// anchors then positives): symmetric InfoNCE with masking, plus the saturation
/// and bit-balance terms (§11.2). Returns (total, InfoNCE, dLoss/dz).
pub(crate) fn contrastive_loss(z: &[f32], labels: &[PairLabel], cfg: &TrainCfg) -> (f32, f32, Vec<f32>) {
    let m = labels.len();
    let (za, zp) = z.split_at(m * CODE_BITS);
        let scale = 1.0 / (CODE_BITS as f32 * cfg.tau);
        let mut s = vec![0.0f32; m * m];
        gemm(m, CODE_BITS, m, za, CODE_BITS as isize, 1, zp, 1, CODE_BITS as isize, &mut s, false);
        s.iter_mut().for_each(|v| *v *= scale);
        let mut ok = vec![true; m * m];
        ok.par_chunks_mut(m).enumerate().for_each(|(i, r)| {
            for (j, o) in r.iter_mut().enumerate() {
                *o = i == j || !conflict(&labels[i], &labels[j]);
            }
        });
        let (lr_sum, prow) = row_softmax(&s, &ok, m);
        let mut st = vec![0.0f32; m * m];
        for i in 0..m {
            for j in 0..m {
                st[j * m + i] = s[i * m + j];
            }
        }
        let (lc_sum, pcol) = row_softmax(&st, &ok, m);
        let nce = ((lr_sum + lc_sum) / (2.0 * m as f64)) as f32;

        // dS
        let mut ds = vec![0.0f32; m * m];
        let inv = 1.0 / (2.0 * m as f32);
        ds.par_chunks_mut(m).enumerate().for_each(|(i, r)| {
            for (j, d) in r.iter_mut().enumerate() {
                *d = (prow[i * m + j] + pcol[j * m + i] - if i == j { 2.0 } else { 0.0 }) * inv;
            }
        });
        let mut dz = vec![0.0f32; 2 * m * CODE_BITS];
        {
            let (dza, dzp) = dz.split_at_mut(m * CODE_BITS);
            // dZa = dS . Zp, dZp = dS^T . Za
            gemm(m, m, CODE_BITS, &ds, m as isize, 1, zp, CODE_BITS as isize, 1, dza, false);
            gemm(m, m, CODE_BITS, &ds, 1, m as isize, za, CODE_BITS as isize, 1, dzp, false);
            dza.iter_mut().chain(dzp.iter_mut()).for_each(|v| *v *= scale);
        }
        // Regularisers over all 2m rows.
        let rows = 2 * m;
        let mut mean = vec![0.0f32; CODE_BITS];
        for r in 0..rows {
            for j in 0..CODE_BITS {
                mean[j] += z[r * CODE_BITS + j] / rows as f32;
            }
        }
        let sat = z.iter().map(|v| 1.0 - v * v).sum::<f32>() / (rows * CODE_BITS) as f32;
        let bal = mean.iter().map(|v| v * v).sum::<f32>() / CODE_BITS as f32;
        for r in 0..rows {
            for j in 0..CODE_BITS {
                let zv = z[r * CODE_BITS + j];
                dz[r * CODE_BITS + j] += cfg.lam_sat * (-2.0 * zv) / (rows * CODE_BITS) as f32
                    + cfg.lam_bal * 2.0 * mean[j] / (CODE_BITS * rows) as f32;
            }
        }
    (nce + cfg.lam_sat * sat + cfg.lam_bal * bal, nce, dz)
}

fn fill_one_hot(x: &mut [f32], board: &[u64; 4]) {
    x.fill(0.0);
    for f in piece_square_active(board) {
        x[f] = 1.0;
    }
}

/// Players' games: player id to the games they played.
pub(crate) fn games_by_player(games: &[TrainGame]) -> HashMap<u32, Vec<u32>> {
    let mut by_player: HashMap<u32, Vec<u32>> = HashMap::new();
    for (i, g) in games.iter().enumerate() {
        for &p in &g.players {
            by_player.entry(p).or_default().push(i as u32);
        }
    }
    by_player
}

/// `m` training pairs (§11.2): an anchor position of a random game and its
/// positive, from the same game with probability `p_same_game`, else from
/// another game of a shared player.
pub(crate) fn sample_pairs(
    games: &[TrainGame],
    by_player: &HashMap<u32, Vec<u32>>,
    m: usize,
    p_same_game: f64,
    rng: &mut rand::rngs::StdRng,
) -> (Vec<PairLabel>, Vec<([u64; 4], [u64; 4])>) {
        let mut labels = Vec::with_capacity(m);
        let mut picks: Vec<([u64; 4], [u64; 4])> = Vec::with_capacity(m);
        for _ in 0..m {
            let gi = rng.random_range(0..games.len());
            let g = &games[gi];
            let a = rng.random_range(0..g.boards.len());
            let (pj, pb) = 'pos: {
                if !rng.random_bool(p_same_game) {
                    let who = g.players[rng.random_range(0..2)];
                    let others: &Vec<u32> = &by_player[&who];
                    if others.len() > 1 {
                        for _ in 0..8 {
                            let o = others[rng.random_range(0..others.len())] as usize;
                            if o != gi {
                                let og = &games[o];
                                break 'pos (o, og.boards[rng.random_range(0..og.boards.len())]);
                            }
                        }
                    }
                }
                let mut b = rng.random_range(0..g.boards.len());
                if b == a {
                    b = (b + 1 + rng.random_range(0..g.boards.len().saturating_sub(1).max(1))) % g.boards.len();
                }
                (gi, g.boards[b])
            };
            let pg = &games[pj];
            labels.push(PairLabel { games: [gi as u32, pj as u32], players: [g.players[0], g.players[1], pg.players[0], pg.players[1]] });
            picks.push((g.boards[a], pb));
        }
    (labels, picks)
}

/// Train an encoder on `games`. `log(step, total, infonce, grad norm)` is called every
/// 250 steps.
pub fn train(games: &[TrainGame], cfg: &TrainCfg, mut log: impl FnMut(usize, f32, f32, f32)) -> RecallEncoder {
    assert!(games.len() >= 2, "training needs games");
    let mut rng = rand::rngs::StdRng::seed_from_u64(cfg.seed ^ 0x454E_43);
    let mut net = Net::new(cfg.hidden, &mut rng);
    let by_player = games_by_player(games);
    let m = cfg.batch;
    let mut x = vec![0.0f32; 2 * m * IN];
    let mut h = AdamHyper::new(cfg.lr);
    h.wd = cfg.wd;
    for step in 0..cfg.steps {
        let (labels, picks) = sample_pairs(games, &by_player, m, cfg.p_same_game, &mut rng);
        for (i, (a, p)) in picks.iter().enumerate() {
            fill_one_hot(&mut x[i * IN..(i + 1) * IN], a);
            fill_one_hot(&mut x[(m + i) * IN..(m + i + 1) * IN], p);
        }
        for p in net.params() {
            p.zero_grad();
        }
        let (total, nce) = net.loss_grad(&x, &labels, cfg);
        let gn = net.params().iter().map(|p| p.grad_sq()).sum::<f64>().sqrt() as f32;
        let clip = if gn > cfg.clip { cfg.clip / gn } else { 1.0 };
        let t = (step as f32 + 1.0) / cfg.warmup.max(1) as f32;
        let cos = 0.5 * (1.0 + (std::f32::consts::PI * step as f32 / cfg.steps as f32).cos());
        h.lr = cfg.lr * t.min(1.0) * cos;
        h.t = step as u32 + 1;
        for p in net.params() {
            p.adamw(&h, clip);
        }
        if step % 250 == 0 || step + 1 == cfg.steps {
            log(step, total, nce, gn);
        }
    }
    net.into_encoder()
}

// ---------------------------------------------------------------------------
// Dev-set proxy
// ---------------------------------------------------------------------------

/// Top-1 game retrieval on a small store made of `dev` games, for `near-sub`,
/// `sketch` and the encoder, at B = 32 and 128: a proxy that the codes work,
/// never the verdict. Cues: 2 `near` and 2 `far` (§11.1 definition) per game.
pub fn dev_report(enc: &dyn BoardCoder, dev: &[TrainGame], seed: u64) -> Value {
    let sim = SimHash::new(0);
    let mut out = serde_json::Map::new();
    for budget in [32usize, 128] {
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed ^ budget as u64);
        // Entries per arm: (board or code, game).
        let mut packed: Vec<([u64; 4], usize)> = Vec::new();
        let mut e_codes: Vec<(u64, usize)> = Vec::new();
        let mut s_codes: Vec<(u64, usize)> = Vec::new();
        for (gi, g) in dev.iter().enumerate() {
            for q in held_anchor_plies(g.plies, budget / 32) {
                if let Some(b) = g.board_at(q) {
                    packed.push((*b, gi));
                }
            }
            for q in held_anchor_plies(g.plies, budget / 8) {
                if let Some(b) = g.board_at(q) {
                    e_codes.push((enc.code(b), gi));
                    s_codes.push((sim.code(b), gi));
                }
            }
        }
        let mut hits = HashMap::<&str, [(usize, usize); 2]>::new(); // arm -> [near, far] (right, n)
        for (gi, g) in dev.iter().enumerate() {
            for kind in 0..2usize {
                for _ in 0..2 {
                    let q = if kind == 0 {
                        let a = anchor_plies(g.plies);
                        if a.is_empty() {
                            continue;
                        }
                        let a = a[rng.random_range(0..a.len())];
                        let d = rng.random_range(1..=4u32);
                        let q = if rng.random_bool(0.5) { a + d } else { a.saturating_sub(d) };
                        if q < ANCHOR_FIRST || q as usize >= g.plies {
                            continue;
                        }
                        q
                    } else {
                        let f = far_plies(g.plies, budget);
                        if f.is_empty() {
                            continue;
                        }
                        f[rng.random_range(0..f.len())]
                    };
                    let Some(b) = g.board_at(q) else { continue };
                    let ns = packed.iter().min_by_key(|(p, _)| hamming(p, b)).map(|e| e.1);
                    let (ec, sc) = (enc.code(b), sim.code(b));
                    let es = e_codes.iter().min_by_key(|(c, _)| (c ^ ec).count_ones()).map(|e| e.1);
                    let ss = s_codes.iter().min_by_key(|(c, _)| (c ^ sc).count_ones()).map(|e| e.1);
                    for (arm, got) in [("near-sub", ns), ("sketch", ss), ("learned", es)] {
                        let e = hits.entry(arm).or_default();
                        e[kind].1 += 1;
                        e[kind].0 += (got == Some(gi)) as usize;
                    }
                }
            }
        }
        let mut b = serde_json::Map::new();
        for arm in ["near-sub", "sketch", "learned"] {
            let e = hits.get(arm).copied().unwrap_or_default();
            let acc = |(r, n): (usize, usize)| if n == 0 { Value::Null } else { json!(r as f64 / n as f64) };
            b.insert(arm.into(), json!({ "near_top1": acc(e[0]), "far_top1": acc(e[1]), "n_near": e[0].1, "n_far": e[1].1 }));
        }
        out.insert(format!("B{budget}"), Value::Object(b));
    }
    Value::Object(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn random_board(rng: &mut rand::rngs::StdRng) -> [u64; 4] {
        let mut w = [0u64; 4];
        for s in 0..64usize {
            if rng.random_bool(0.3) {
                w[s / 16] |= (rng.random_range(1..=12u64)) << (4 * (s % 16));
            }
        }
        w
    }

    #[test]
    fn gradient_matches_finite_differences() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(3);
        let cfg = TrainCfg { hidden: 7, batch: 6, lam_sat: 0.3, lam_bal: 0.5, ..Default::default() };
        let m = cfg.batch;
        let mut x = vec![0.0f32; 2 * m * IN];
        for r in 0..2 * m {
            fill_one_hot(&mut x[r * IN..(r + 1) * IN], &random_board(&mut rng));
        }
        // Pairs 0 and 1 share a player (masked as negatives), the rest are distinct.
        let labels: Vec<PairLabel> = (0..m as u32)
            .map(|i| PairLabel {
                games: [10 + 2 * i, 11 + 2 * i],
                players: if i < 2 { [0, 100 + i, 1, 200 + i] } else { [3 * i, 3 * i + 1, 3 * i + 2, 300 + i] },
            })
            .collect();
        let mut net = Net::new(cfg.hidden, &mut rng);
        // Larger weights: a non-degenerate tanh.
        net.w2.w.iter_mut().for_each(|v| *v *= 3.0);
        for p in net.params() {
            p.zero_grad();
        }
        net.loss_grad(&x, &labels, &cfg);
        let grads: Vec<Vec<f32>> = net.params().iter().map(|p| p.g.clone()).collect();
        let eps = 2e-3f32;
        let mut checked = 0;
        for pi in 0..4 {
            // The entries with the largest gradient.
            let mut idx: Vec<usize> = (0..grads[pi].len()).collect();
            idx.sort_by(|&a, &b| grads[pi][b].abs().total_cmp(&grads[pi][a].abs()));
            for &i in idx.iter().take(4) {
                let f = |d: f32| {
                    let mut n2 = Net { w1: net.w1.clone(), b1: net.b1.clone(), w2: net.w2.clone(), b2: net.b2.clone(), hidden: net.hidden };
                    n2.params()[pi].w[i] += d;
                    for p in n2.params() {
                        p.zero_grad();
                    }
                    n2.loss_grad(&x, &labels, &cfg).0
                };
                let fd = (f(eps) - f(-eps)) / (2.0 * eps);
                let g = grads[pi][i];
                assert!((fd - g).abs() <= 2e-3 + 0.05 * g.abs(), "param {pi}[{i}]: fd {fd} vs grad {g}");
                checked += 1;
            }
        }
        assert_eq!(checked, 16);
    }

    #[test]
    fn code_matches_a_dense_forward_and_round_trips() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(5);
        let net = Net::new(16, &mut rng);
        let enc = net.into_encoder();
        let b = random_board(&mut rng);
        let mut x = vec![0.0f32; IN];
        fill_one_hot(&mut x, &b);
        let h: Vec<f32> = linear_fwd(&x, &enc.w1, &enc.b1, 1, IN, 16).iter().map(|&v| gelu(v)).collect();
        let u = linear_fwd(&h, &enc.w2, &enc.b2, 1, 16, CODE_BITS);
        for (a, b) in u.iter().zip(enc.pre_code(&b)) {
            assert!((a - b).abs() < 1e-4);
        }
        let dir = std::env::temp_dir().join(format!("renc_{}.bin", std::process::id()));
        enc.save(&dir).unwrap();
        let back = RecallEncoder::load(&dir).unwrap();
        std::fs::remove_file(&dir).ok();
        assert_eq!(back.code(&b), enc.code(&b));
        assert_eq!(back.n_params(), 768 * 16 + 16 + 64 * 16 + 64);
    }

    #[test]
    fn default_encoder_has_the_registered_size() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(0);
        let enc = Net::new(TrainCfg::default().hidden, &mut rng).into_encoder();
        assert_eq!(enc.n_params(), 426_560);
    }
}
