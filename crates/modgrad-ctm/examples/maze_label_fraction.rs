//! Can a CTM learn mazes from 1% solved examples when the rest of its signal
//! comes from the maze itself (a free verifier)?
//!
//!   cargo build --release -p modgrad-ctm --example maze_label_fraction
//!   RAYON_NUM_THREADS=4 target/release/examples/maze_label_fraction run --arm SUP-100 --seed 0 --out runs/
//!   ... pilot | run | report DIR | attn CKPT OUT.json [N]
//!
//! PRE-REGISTRATION: see PREREG below (filled in after the throughput pilot,
//! committed before the first real run).

use std::collections::HashSet;
use std::io::Write as _;
use std::time::Instant;

use modgrad_autograd::{Eager, Ops, Tape, Tensor};
use modgrad_compute::neuron::SimpleRng;
use modgrad_ctm::cmm::{AttnCtm, AttnCtmConfig, CtmCoreConfig, ParamStore};
use modgrad_traits::optim::{adam_bias_correction, adamw_update};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

const PREREG: &str = r#"
PRE-REGISTRATION (written after the throughput pilot, committed before the first real run; 2026-10-10)

QUESTION. Can a CTM learn to solve mazes from 1% solved examples when the rest
of its training signal comes from the maze itself (a verifier: the route
reaches the goal without hitting a wall, or it doesn't)? Reference: the CMM
paper (arXiv 2610.07907, App. D.7) / CTM paper fully supervised maze recipe.

DATA. Randomized-DFS perfect mazes on k×k cells rendered as (2k+1)² pixels.
  Train size 11×11 px (k=5); OOD size 17×17 px (k=8, 1.55× the side).
  Endpoints: random start, goal uniform among cells at BFS distance ∈ [4, 16].
  OOD uses the SAME distance range: it tests board-size generalisation at a
  fixed route-length range, not longer routes (L is fixed by the output head).
  Pool 10,000 training mazes, 1,000 test (same size), 1,000 OOD. Every set is
  asserted to contain exactly that many distinct grids; test is disjoint from
  train by grid hash (endpoints excluded from the hash). Fixed data seeds.
  Moves are cell moves (one move = 2 px): up/down/left/right/wait; L = 16.

MODEL (cmm::AttnCtm, same for every arm). Pixel tokens from a 3-layer 3×3
  conv backbone (32 ch, ReLU), NO positional embedding; per tick the query
  from LN(action sync) cross-attends (4 heads × 16) to the tokens; the result
  is the input of a Ctm<NoMemory> block (d=256, M_S=8, NLM hidden 4, 256
  output sync pairs, 128 action sync pairs). 20 ticks. Output per tick:
  L×5 logits. Parameter count is logged per run (≈245k).

LOSS (all arms; the paper's). Per sample and tick, per-step CE over the
  first min(L, p+c) steps, p = longest fully-correct prefix (max over
  ticks), c = 4 (= the paper's 25/100 scaled to L=16). Average of the loss at
  the min-CE tick and at the most-certain (lowest mean entropy over L
  steps) tick. Prediction: argmax route at the most-certain tick.

TRAINING (all arms identical). 120,000 AdamW steps × batch 16, lr 1e-3,
  500 warmup, cosine to 0, global-norm clip 1.0, no weight decay. Every
  training (maze, route) pair gets a random dihedral transform (8 symmetries;
  the verifier is invariant, asserted). Seeds 0,1,2: the seed sets init,
  batch order and which mazes are labelled (the labelled subset is the same
  for SUP-x and SELF-x at a seed, and nested 1% ⊂ 10%).

ARMS.
  SUP-100: all 10,000 mazes labelled with BFS shortest routes.
  SUP-10 / SUP-1: only 1,000 / 100 labelled mazes; train on those only.
  SELF-10 / SELF-1: same labelled sets plus expert iteration on the rest:
    every 500 steps, decode 2,000 unlabelled mazes (rotating through the
    pool): the argmax route at the most-certain tick + 4 routes sampled at
    temperature 1.0 from that tick. Each route is simulated; one that
    reaches the goal with no wall hit becomes that maze's label (truncated
    at the goal, padded with wait), replacing an older one only if shorter.
    Batches are drawn uniformly from all mazes that have a label.
    NO solver/BFS/VIN ever touches an unlabelled maze; only the maze rules.
    The decode passes are extra forward compute, not optimizer steps; the
    equal budget is steps × batch.

METRIC. Full-solve rate on held-out mazes: follow the decoded moves until
  the first wait or step L; success iff the goal is reached before any
  wall/edge hit (any valid route counts). Also: optimal rate (solved with
  BFS length), optimality ratio (BFS length / used length, over solved),
  first-move accuracy (first move is on a shortest path). At 11×11 and 17×17.
  Final checkpoint only (no model selection; the 256-maze probe is a log).

DECISION RULES.
  GATE: SUP-100 must reach ≥ 50% mean held-out full-solve at 11×11. If not,
    stop: the baseline doesn't work at our scale; no fraction comparison is
    meaningful.
  PRIMARY: SELF-1 vs SUP-100. "1% SUFFICES" if SELF-1 is within 10 points of
    SUP-100 (mean over 3 seeds). Otherwise report the gap.
  SECONDARY: SELF-x beats SUP-x if the mean difference is > 10 points AND
    > 2× the pooled std across seeds; mirror for "hurts"; else "no
    difference". The 17×17 results are reported the same way.

DEVIATIONS FROM THE PAPER (with pilot evidence; pilot runs are discarded):
  1. LayerNorm on the action sync before the query projection (W_q/W_k grads
     1e-6 → 1e-4 at init; without it attention stayed unused for ~7k steps).
  2. Dihedral augmentation (a 10k-pool run without it memorised: train prefix
     12 while held-out first-move stayed at 70%).
  3. Cell moves with pixel tokens, 3-layer conv backbone (a 6-layer 64-ch
     backbone was not better at 10k steps and 2.5× slower), much smaller
     model and 20 ticks (CPU budget). Normalised (x,y) token features were
     tried and did not help; not used (paper: none).
  4. 11×11 boards: at 15×15 a d=128 model reached only 6% solve after 30k
     steps; at 11×11 d=128 reached 42.6% after 100k steps (seed-0 pilot), so
     the core is widened to d=256 and 120k steps (≈1 h/run) for the gate.
"#;

// ───────────────────────── experiment constants ─────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Exp {
    k_train: usize,     // cells per side (board = 2k+1 pixels)
    k_ood: usize,
    d_min: usize,       // min shortest-path length (cell moves) between endpoints
    route_len: usize,   // L: route steps output per tick (also max endpoint distance)
    lookahead: usize,   // curriculum c
    ticks: usize,
    n_train: usize,
    n_test: usize,
    batch: usize,
    steps: usize,
    lr: f32,
    warmup: usize,
    clip: f32,
    // self-labelling
    self_every: usize,
    self_chunk: usize,
    self_samples: usize,
    self_temp: f32,
    // model
    conv: Vec<usize>,
    heads: usize,
    d_head: usize,
    n_action: usize,
    d: usize,
    d_in: usize,
    m_s: usize,
    nlm_hidden: usize,
    n_sync: usize,
    pos_xy: bool,
    /// Random dihedral augmentation of each training (maze, route) pair.
    aug: bool,
}

fn env<T: std::str::FromStr>(k: &str, d: T) -> T { std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d) }

impl Exp {
    fn from_env() -> Self {
        let conv_s: String = env("CONV", "32,32,32".to_string());
        Exp {
            k_train: env("K_TRAIN", 5),
            k_ood: env("K_OOD", 8),
            d_min: env("D_MIN", 4),
            route_len: env("ROUTE_LEN", 16),
            lookahead: env("LOOKAHEAD", 4),
            ticks: env("TICKS", 20),
            n_train: env("N_TRAIN", 10_000),
            n_test: env("N_TEST", 1000),
            batch: env("BATCH", 16),
            steps: env("STEPS", 120_000),
            lr: env("LR", 1e-3),
            warmup: env("WARMUP", 500),
            clip: env("CLIP", 1.0),
            self_every: env("SELF_EVERY", 500),
            self_chunk: env("SELF_CHUNK", 2000),
            self_samples: env("SELF_SAMPLES", 4),
            self_temp: env("SELF_TEMP", 1.0),
            conv: conv_s.split(',').map(|x| x.trim().parse().unwrap()).collect(),
            heads: env("HEADS", 4),
            d_head: env("D_HEAD", 16),
            n_action: env("N_ACTION", 128),
            d: env("D", 256),
            d_in: env("D_IN", 64),
            m_s: env("M_S", 8),
            nlm_hidden: env("NLM_HIDDEN", 4),
            n_sync: env("N_SYNC", 256),
            pos_xy: env("POS_XY", 0usize) == 1,
            aug: env("AUG", 1usize) == 1,
        }
    }
    fn c_in(&self) -> usize { if self.pos_xy { 5 } else { 3 } }
    fn model_cfg(&self) -> AttnCtmConfig {
        AttnCtmConfig {
            c_in: self.c_in(), conv: self.conv.clone(), heads: self.heads, d_head: self.d_head, n_action: self.n_action,
            core: CtmCoreConfig { d_in: self.d_in, d: self.d, m_s: self.m_s, nlm_hidden: self.nlm_hidden, n_sync: self.n_sync, out_dims: self.route_len * 5 },
        }
    }
}

// ───────────────────────── mazes ─────────────────────────

/// Moves: 0 up, 1 down, 2 left, 3 right, 4 wait (= stop).
const DY: [i64; 4] = [-1, 1, 0, 0];
const DX: [i64; 4] = [0, 0, -1, 1];
const WAIT: u8 = 4;

#[derive(Clone, Serialize, Deserialize)]
struct Maze {
    k: usize,
    /// `(2k+1)²` pixels, true = open.
    open: Vec<bool>,
    start: (usize, usize), // cell coords
    goal: (usize, usize),
}

impl Maze {
    fn side(&self) -> usize { 2 * self.k + 1 }
    fn can_move(&self, c: (usize, usize), m: usize) -> Option<(usize, usize)> {
        let (ny, nx) = (c.0 as i64 + DY[m], c.1 as i64 + DX[m]);
        if ny < 0 || nx < 0 || ny >= self.k as i64 || nx >= self.k as i64 { return None; }
        let s = self.side();
        let (py, px) = ((2 * c.0 + 1) as i64 + DY[m], (2 * c.1 + 1) as i64 + DX[m]);
        if self.open[py as usize * s + px as usize] { Some((ny as usize, nx as usize)) } else { None }
    }
    /// Grid-only hash (endpoints excluded), for train/test disjointness.
    fn grid_hash(&self) -> u64 {
        let mut h: u64 = 0xcbf29ce484222325 ^ self.k as u64;
        for &b in &self.open { h ^= b as u64 + 1; h = h.wrapping_mul(0x100000001b3); }
        h
    }
    /// Pixel image `[side², c_in]`: wall ±1, start, goal (+ normalised y, x).
    fn image(&self, pos_xy: bool) -> Vec<f32> {
        let s = self.side();
        let c = if pos_xy { 5 } else { 3 };
        let mut v = vec![0.0f32; s * s * c];
        for y in 0..s { for x in 0..s {
            let i = (y * s + x) * c;
            v[i] = if self.open[y * s + x] { -1.0 } else { 1.0 };
            if (y, x) == (2 * self.start.0 + 1, 2 * self.start.1 + 1) { v[i + 1] = 1.0; }
            if (y, x) == (2 * self.goal.0 + 1, 2 * self.goal.1 + 1) { v[i + 2] = 1.0; }
            if pos_xy { v[i + 3] = y as f32 / (s - 1) as f32 * 2.0 - 1.0; v[i + 4] = x as f32 / (s - 1) as f32 * 2.0 - 1.0; }
        }}
        v
    }
}

/// Cell distances from `from` (BFS over the maze's open cells).
fn cell_dist(m: &Maze, from: (usize, usize)) -> Vec<usize> {
    let k = m.k;
    let mut d = vec![usize::MAX; k * k];
    d[from.0 * k + from.1] = 0;
    let mut q = std::collections::VecDeque::from([from]);
    while let Some(c) = q.pop_front() {
        for mv in 0..4 {
            if let Some(n) = m.can_move(c, mv) {
                if d[n.0 * k + n.1] == usize::MAX { d[n.0 * k + n.1] = d[c.0 * k + c.1] + 1; q.push_back(n); }
            }
        }
    }
    d
}

/// Randomized-DFS (recursive backtracker) perfect maze on k×k cells, then
/// endpoints: random start, goal uniform among cells at distance in [d_min, d_max].
fn gen_maze(k: usize, d_min: usize, d_max: usize, rng: &mut SimpleRng) -> Maze {
    let s = 2 * k + 1;
    loop {
        let mut open = vec![false; s * s];
        let mut seen = vec![false; k * k];
        let c0 = (rng.below(k), rng.below(k));
        let mut stack = vec![c0];
        seen[c0.0 * k + c0.1] = true;
        open[(2 * c0.0 + 1) * s + 2 * c0.1 + 1] = true;
        while let Some(&c) = stack.last() {
            let nbrs: Vec<usize> = (0..4).filter(|&m| {
                let (ny, nx) = (c.0 as i64 + DY[m], c.1 as i64 + DX[m]);
                ny >= 0 && nx >= 0 && ny < k as i64 && nx < k as i64 && !seen[ny as usize * k + nx as usize]
            }).collect();
            if nbrs.is_empty() { stack.pop(); continue; }
            let m = nbrs[rng.below(nbrs.len())];
            let n = ((c.0 as i64 + DY[m]) as usize, (c.1 as i64 + DX[m]) as usize);
            seen[n.0 * k + n.1] = true;
            open[(2 * n.0 + 1) * s + 2 * n.1 + 1] = true;
            open[((2 * c.0 + 1) as i64 + DY[m]) as usize * s + ((2 * c.1 + 1) as i64 + DX[m]) as usize] = true;
            stack.push(n);
        }
        let mut mz = Maze { k, open, start: (0, 0), goal: (0, 0) };
        for _ in 0..20 {
            let st = (rng.below(k), rng.below(k));
            let d = cell_dist(&mz, st);
            let cands: Vec<usize> = (0..k * k).filter(|&i| d[i] >= d_min && d[i] <= d_max).collect();
            if cands.is_empty() { continue; }
            let g = cands[rng.below(cands.len())];
            mz.start = st;
            mz.goal = (g / k, g % k);
            return mz;
        }
    }
}

/// `n` mazes with distinct grids, none of whose grid hash is in `exclude`.
fn gen_set(n: usize, k: usize, d_min: usize, d_max: usize, seed: u64, exclude: &HashSet<u64>) -> Vec<Maze> {
    let mut rng = SimpleRng::new(seed);
    let mut seen = HashSet::new();
    let mut out = Vec::with_capacity(n);
    let mut draws = 0usize;
    while out.len() < n {
        let m = gen_maze(k, d_min, d_max, &mut rng);
        draws += 1;
        assert!(draws < 20 * n + 1000, "maze generator cannot produce {n} distinct {k}x{k} grids");
        let h = m.grid_hash();
        if exclude.contains(&h) || !seen.insert(h) { continue; }
        out.push(m);
    }
    let distinct: HashSet<u64> = out.iter().map(|m| m.grid_hash()).collect();
    assert_eq!(distinct.len(), n, "distinct-grid count");
    assert!(distinct.is_disjoint(exclude), "set overlaps the excluded set");
    out
}

/// BFS shortest route padded with WAIT to `l`. Only ever called on labelled
/// training mazes and held-out eval mazes (see `TrainItem`).
fn bfs_route(m: &Maze, l: usize) -> Vec<u8> {
    let dg = cell_dist(m, m.goal);
    let k = m.k;
    let mut c = m.start;
    let mut r = Vec::new();
    while c != m.goal {
        let mv = (0..4).find(|&mv| m.can_move(c, mv).map_or(false, |n| dg[n.0 * k + n.1] + 1 == dg[c.0 * k + c.1])).unwrap();
        r.push(mv as u8);
        c = m.can_move(c, mv).unwrap();
    }
    assert!(r.len() <= l, "route {} longer than L={l}", r.len());
    r.resize(l, WAIT);
    r
}

/// The verifier (maze rules only): follow moves until the first WAIT or the
/// end; success iff the goal is reached before any wall/edge hit. Returns the
/// number of moves used on success.
fn verify(m: &Maze, route: &[u8]) -> Option<usize> {
    let mut c = m.start;
    if c == m.goal { return Some(0); }
    for (i, &mv) in route.iter().enumerate() {
        if mv == WAIT { return None; }
        c = m.can_move(c, mv as usize)?;
        if c == m.goal { return Some(i + 1); }
    }
    None
}

/// Truncate a verified route at the goal and pad with WAIT.
fn as_label(route: &[u8], used: usize) -> Vec<u8> {
    let mut r = route[..used].to_vec();
    r.resize(route.len(), WAIT);
    r
}

/// Dihedral transform `g ∈ 0..8` of a maze and a route: transpose if g&4,
/// then flip rows if g&1, then flip columns if g&2. The verifier is invariant
/// under these, so any valid (maze, route) maps to a valid pair.
fn dihedral(m: &Maze, r: &[u8], g: usize) -> (Maze, Vec<u8>) {
    let (s, k) = (m.side(), m.k);
    let map = |y: usize, x: usize, n: usize| {
        let (mut y, mut x) = if g & 4 != 0 { (x, y) } else { (y, x) };
        if g & 1 != 0 { y = n - 1 - y; }
        if g & 2 != 0 { x = n - 1 - x; }
        (y, x)
    };
    let mut open = vec![false; s * s];
    for y in 0..s { for x in 0..s { let (ny, nx) = map(y, x, s); open[ny * s + nx] = m.open[y * s + x]; } }
    let mv = |v: u8| -> u8 {
        if v == WAIT { return WAIT; }
        let mut v = if g & 4 != 0 { [2u8, 3, 0, 1][v as usize] } else { v };
        if g & 1 != 0 && v < 2 { v ^= 1; }
        if g & 2 != 0 && (v == 2 || v == 3) { v ^= 1; }
        v
    };
    (Maze { k, open, start: map(m.start.0, m.start.1, k), goal: map(m.goal.0, m.goal.1, k) }, r.iter().map(|&v| mv(v)).collect())
}

// ───────────────────────── model I/O ─────────────────────────

struct Out {
    /// per tick, `[batch, L*5]` logits (host copies)
    logits: Vec<Vec<f32>>,
}

/// Host-side per-sample/per-tick statistics.
fn log_softmax5(x: &[f32]) -> [f32; 5] {
    let m = x.iter().copied().fold(f32::MIN, f32::max);
    let s: f32 = x.iter().map(|v| (v - m).exp()).sum();
    let l = m + s.ln();
    [x[0] - l, x[1] - l, x[2] - l, x[3] - l, x[4] - l]
}

/// Mean entropy over all L steps at each tick for sample b → most-certain tick.
fn most_certain_tick(out: &Out, b: usize, l: usize) -> usize {
    let mut best = (f32::MAX, 0);
    for (t, lg) in out.logits.iter().enumerate() {
        let row = &lg[b * l * 5..(b + 1) * l * 5];
        let mut h = 0.0;
        for s in 0..l { let lp = log_softmax5(&row[s * 5..s * 5 + 5]); h -= lp.iter().map(|v| v.exp() * v).sum::<f32>(); }
        if h < best.0 { best = (h, t); }
    }
    best.1
}

fn argmax_route(out: &Out, b: usize, t: usize, l: usize) -> Vec<u8> {
    let row = &out.logits[t][b * l * 5..(b + 1) * l * 5];
    (0..l).map(|s| {
        let r = &row[s * 5..s * 5 + 5];
        (0..5).max_by(|&i, &j| r[i].partial_cmp(&r[j]).unwrap()).unwrap() as u8
    }).collect()
}

fn sample_route(out: &Out, b: usize, t: usize, l: usize, temp: f32, rng: &mut SimpleRng) -> Vec<u8> {
    let row = &out.logits[t][b * l * 5..(b + 1) * l * 5];
    (0..l).map(|s| {
        let r = &row[s * 5..s * 5 + 5];
        let m = r.iter().copied().fold(f32::MIN, f32::max);
        let p: Vec<f32> = r.iter().map(|v| ((v - m) / temp).exp()).collect();
        let z: f32 = p.iter().sum();
        let mut u = rng.next_f32() * z;
        for (i, pi) in p.iter().enumerate() { if u < *pi { return i as u8; } u -= pi; }
        4
    }).collect()
}

fn images(mazes: &[&Maze], pos_xy: bool) -> (Vec<f32>, usize) {
    let s = mazes[0].side();
    let mut v = Vec::with_capacity(mazes.len() * s * s * 5);
    for m in mazes { assert_eq!(m.side(), s); v.extend(m.image(pos_xy)); }
    (v, s)
}

/// Inference (Eager), parallel over chunks.
fn infer(model: &AttnCtm, store: &ParamStore, exp: &Exp, mazes: &[&Maze]) -> Out {
    let l = exp.route_len;
    let chunk = 8;
    let parts: Vec<Vec<Vec<f32>>> = mazes.par_chunks(chunk).map(|ms| {
        let (img, s) = images(ms, exp.pos_xy);
        let mut e = Eager;
        let p = store.lift(&mut e);
        let x = e.constant(Tensor::from_slice(&img, ms.len() * s * s, exp.c_in()));
        let ys = model.forward(&mut e, &p, &x, ms.len(), s, s, exp.ticks, None);
        ys.into_iter().map(|y| y.data).collect()
    }).collect();
    let mut logits = vec![Vec::with_capacity(mazes.len() * l * 5); exp.ticks];
    for part in parts { for (t, v) in part.into_iter().enumerate() { logits[t].extend(v); } }
    Out { logits }
}

// ───────────────────────── training ─────────────────────────


/// One shard: forward on a tape, the paper's dual-tick + curriculum loss
/// (selection on the host, exactly as in the reference: non-differentiable
/// argmins), gradient via the surrogate Σ_t sum(logits_t ⊙ G_t) where
/// G = d loss / d logits = w·(softmax − onehot). Returns (grads, loss sum, prefix sum).
fn shard_grad(model: &AttnCtm, store: &ParamStore, exp: &Exp, mazes: &[&Maze], labels: &[&Vec<u8>], global_batch: usize) -> (Vec<f32>, f32, f32) {
    let (l, nb, nt) = (exp.route_len, mazes.len(), exp.ticks);
    let (img, s) = images(mazes, exp.pos_xy);
    let mut t = Tape::new();
    let leaves = store.lift_tape(&mut t);
    let x = t.constant(Tensor::from_slice(&img, nb * s * s, exp.c_in()));
    let ys = model.forward(&mut t, &leaves, &x, nb, s, s, nt, None);
    let mut g: Vec<Vec<f32>> = (0..nt).map(|_| vec![0.0f32; nb * l * 5]).collect();
    let (mut loss_sum, mut prefix_sum) = (0.0f32, 0.0f32);
    for b in 0..nb {
        let tgt = labels[b];
        // per tick: log-probs, prefix, entropy
        let mut lps: Vec<Vec<[f32; 5]>> = Vec::with_capacity(nt);
        let mut upto = 0usize;
        let mut ent = vec![0.0f32; nt];
        for ti in 0..nt {
            let row = &t.vals[ys[ti].0].data[b * l * 5..(b + 1) * l * 5];
            let lp: Vec<[f32; 5]> = (0..l).map(|st| log_softmax5(&row[st * 5..st * 5 + 5])).collect();
            let mut pre = 0;
            while pre < l {
                let a = (0..5).max_by(|&i, &j| lp[pre][i].partial_cmp(&lp[pre][j]).unwrap()).unwrap();
                if a as u8 != tgt[pre] { break; }
                pre += 1;
            }
            upto = upto.max(pre);
            ent[ti] = lp.iter().map(|p| -p.iter().map(|v| v.exp() * v).sum::<f32>()).sum::<f32>() / l as f32;
            lps.push(lp);
        }
        prefix_sum += upto as f32;
        let horizon = (upto + exp.lookahead).min(l);
        let ce: Vec<f32> = lps.iter().map(|lp| (0..horizon).map(|st| -lp[st][tgt[st] as usize]).sum::<f32>() / horizon as f32).collect();
        let t1 = (0..nt).min_by(|&i, &j| ce[i].partial_cmp(&ce[j]).unwrap()).unwrap();
        let t2 = (0..nt).min_by(|&i, &j| ent[i].partial_cmp(&ent[j]).unwrap()).unwrap();
        loss_sum += 0.5 * (ce[t1] + ce[t2]);
        for &ti in &[t1, t2] {
            let w = 0.5 / (horizon as f32 * global_batch as f32);
            for st in 0..horizon {
                let lp = &lps[ti][st];
                for c in 0..5 {
                    let y = if c == tgt[st] as usize { 1.0 } else { 0.0 };
                    g[ti][(b * l + st) * 5 + c] += w * (lp[c].exp() - y);
                }
            }
        }
    }
    let mut root = None;
    for ti in 0..nt {
        let gc = t.constant(Tensor::from_slice(&g[ti], nb, l * 5));
        let pr = t.mul(ys[ti], gc);
        let sm = t.sum(pr);
        root = Some(match root { None => sm, Some(a) => t.add(a, sm) });
    }
    let grads = t.backward(root.unwrap());
    (store.collect_grads(&grads, &leaves), loss_sum, prefix_sum)
}

fn lr_at(exp: &Exp, step: usize) -> f32 {
    if step < exp.warmup { return exp.lr * (step + 1) as f32 / exp.warmup as f32; }
    let p = (step - exp.warmup) as f32 / (exp.steps - exp.warmup).max(1) as f32;
    exp.lr * 0.5 * (1.0 + (std::f32::consts::PI * p).cos())
}

struct TrainItem {
    maze: Maze,
    /// Labelled fraction: BFS label exists from the start. Unlabelled items
    /// never reach `bfs_route`; their `label` only ever comes from the verifier.
    labelled: bool,
    label: Option<Vec<u8>>,
}

#[derive(Serialize, Deserialize, Clone, Debug, Default)]
struct EvalRes { n: usize, solve: f64, optimal: f64, opt_ratio: f64, first_move: f64, mean_tick: f64 }

fn evaluate(model: &AttnCtm, store: &ParamStore, exp: &Exp, set: &[Maze]) -> EvalRes {
    let refs: Vec<&Maze> = set.iter().collect();
    let out = infer(model, store, exp, &refs);
    let l = exp.route_len;
    let (mut solved, mut optimal, mut ratio, mut first, mut tick) = (0usize, 0usize, 0.0f64, 0usize, 0.0f64);
    for (b, m) in set.iter().enumerate() {
        let t = most_certain_tick(&out, b, l);
        tick += t as f64;
        let r = argmax_route(&out, b, t, l);
        let bfs_len = cell_dist(m, m.goal)[m.start.0 * m.k + m.start.1];
        if let Some(used) = verify(m, &r) {
            solved += 1;
            ratio += bfs_len as f64 / used.max(1) as f64;
            if used == bfs_len { optimal += 1; }
        }
        let dg = cell_dist(m, m.goal);
        let here = dg[m.start.0 * m.k + m.start.1];
        if r[0] != WAIT {
            if let Some(n) = m.can_move(m.start, r[0] as usize) { if dg[n.0 * m.k + n.1] + 1 == here { first += 1; } }
        }
    }
    let n = set.len();
    EvalRes {
        n, solve: solved as f64 / n as f64, optimal: optimal as f64 / n as f64,
        opt_ratio: if solved > 0 { ratio / solved as f64 } else { 0.0 },
        first_move: first as f64 / n as f64, mean_tick: tick / n as f64,
    }
}

struct Data { train: Vec<Maze>, test: Vec<Maze>, ood: Vec<Maze> }

fn data(exp: &Exp) -> Data {
    let t0 = Instant::now();
    let train = gen_set(exp.n_train, exp.k_train, exp.d_min, exp.route_len, 0x7EA1_0001, &HashSet::new());
    let train_h: HashSet<u64> = train.iter().map(|m| m.grid_hash()).collect();
    let test = gen_set(exp.n_test, exp.k_train, exp.d_min, exp.route_len, 0x7E57_0002, &train_h);
    let ood = gen_set(exp.n_test, exp.k_ood, exp.d_min, exp.route_len, 0x00D0_0003, &HashSet::new());
    eprintln!("data: {} train / {} test ({}x{}) / {} ood ({}x{}) — every set asserted to have exactly that many DISTINCT grids, test ∩ train = ∅ by grid hash, {:.1}s",
        train.len(), test.len(), 2 * exp.k_train + 1, 2 * exp.k_train + 1, ood.len(), 2 * exp.k_ood + 1, 2 * exp.k_ood + 1, t0.elapsed().as_secs_f32());
    Data { train, test, ood }
}

fn arm_fraction(arm: &str) -> (f64, bool) {
    match arm {
        "SUP-100" => (1.0, false),
        "SUP-10" => (0.10, false),
        "SUP-1" => (0.01, false),
        "SELF-10" => (0.10, true),
        "SELF-1" => (0.01, true),
        _ => panic!("unknown arm {arm}"),
    }
}

#[derive(Serialize, Deserialize)]
struct Ckpt { exp: Exp, arm: String, seed: u64, params: Vec<(String, Vec<f32>)> }

#[derive(Serialize, Deserialize)]
struct RunResult {
    arm: String, seed: u64, params: usize, steps: usize, wall_s: f64,
    labelled: usize, self_labels: usize, self_label_mean_len: f64,
    test: EvalRes, ood: EvalRes, curve: Vec<(usize, f64)>,
}

fn build(exp: &Exp, seed: u64) -> (AttnCtm, ParamStore) {
    let mut rng = SimpleRng::new(0x1A17 ^ seed.wrapping_mul(0x9E3779B97F4A7C15));
    let mut store = ParamStore::new();
    let m = AttnCtm::build(exp.model_cfg(), &mut store, &mut rng);
    (m, store)
}

fn run(exp: &Exp, arm: &str, seed: u64, out_dir: &str) {
    let (frac, selfl) = arm_fraction(arm);
    let d = data(exp);
    let l = exp.route_len;
    // Labelled subset: a seed-derived permutation, the same for SUP-x and
    // SELF-x at one seed, nested across fractions.
    let mut perm: Vec<usize> = (0..d.train.len()).collect();
    let mut prng = SimpleRng::new(0x5EED_0000 + seed);
    for i in (1..perm.len()).rev() { let j = prng.below(i + 1); perm.swap(i, j); }
    let n_lab = ((d.train.len() as f64) * frac).round() as usize;
    let lab: HashSet<usize> = perm[..n_lab].iter().copied().collect();
    let mut items: Vec<TrainItem> = d.train.into_iter().enumerate().map(|(i, m)| {
        let labelled = lab.contains(&i);
        let label = if labelled { Some(bfs_route(&m, l)) } else { None };
        TrainItem { maze: m, labelled, label }
    }).collect();
    let unlabelled: Vec<usize> = (0..items.len()).filter(|&i| !items[i].labelled).collect();
    let (model, mut store) = build(exp, seed);
    let n = store.len();
    eprintln!("arm {arm} seed {seed}: params {n}, labelled {n_lab}, self-label {selfl}");
    let (mut mo, mut vo) = (vec![0.0f32; n], vec![0.0f32; n]);
    let mut brng = SimpleRng::new(0xBA7C_0000 + seed);
    let mut srng = SimpleRng::new(0x5A3B_0000 + seed);
    let probe: Vec<Maze> = d.test.iter().take(256).cloned().collect();
    let mut curve = Vec::new();
    let mut self_cursor = 0usize;
    let shards = env("SHARDS", 4usize);
    let t0 = Instant::now();
    let tag = format!("{arm}_s{seed}");
    let mut logf = std::fs::OpenOptions::new().create(true).append(true).open(format!("{out_dir}/{tag}.log")).unwrap();
    let (mut acc_loss, mut acc_pre, mut acc_n) = (0.0f32, 0.0f32, 0usize);
    for step in 0..exp.steps {
        // Expert iteration on unlabelled mazes (verifier only).
        if selfl && step > 0 && step % exp.self_every == 0 {
            let chunk: Vec<usize> = (0..exp.self_chunk.min(unlabelled.len())).map(|j| unlabelled[(self_cursor + j) % unlabelled.len()]).collect();
            self_cursor = (self_cursor + chunk.len()) % unlabelled.len();
            let refs: Vec<&Maze> = chunk.iter().map(|&i| &items[i].maze).collect();
            let out = infer(&model, &store, exp, &refs);
            let (mut found, mut improved) = (0, 0);
            for (b, &i) in chunk.iter().enumerate() {
                let t = most_certain_tick(&out, b, l);
                let mut cands = vec![argmax_route(&out, b, t, l)];
                for _ in 0..exp.self_samples { cands.push(sample_route(&out, b, t, l, exp.self_temp, &mut srng)); }
                let best = cands.iter().filter_map(|r| verify(&items[i].maze, r).map(|u| (u, r))).min_by_key(|(u, _)| *u);
                if let Some((used, r)) = best {
                    found += 1;
                    assert!(!items[i].labelled);
                    let better = match &items[i].label { None => true, Some(old) => used < old.iter().position(|&m| m == WAIT).unwrap_or(l) };
                    if better { items[i].label = Some(as_label(r, used)); improved += 1; }
                }
            }
            let total = unlabelled.iter().filter(|&&i| items[i].label.is_some()).count();
            let _ = writeln!(logf, "step {step} self: chunk {} verified {found} new/shorter {improved} total self-labels {total}", chunk.len());
        }
        let pool: Vec<usize> = (0..items.len()).filter(|&i| items[i].label.is_some()).collect();
        let idx: Vec<usize> = (0..exp.batch).map(|_| pool[brng.below(pool.len())]).collect();
        let per = exp.batch.div_ceil(shards);
        let batch: Vec<(Maze, Vec<u8>)> = idx.iter().map(|&i| {
            let (m, r) = (&items[i].maze, items[i].label.as_ref().unwrap());
            if exp.aug { dihedral(m, r, brng.below(8)) } else { (m.clone(), r.clone()) }
        }).collect();
        let parts: Vec<(Vec<f32>, f32, f32)> = batch.par_chunks(per).map(|ch| {
            let ms: Vec<&Maze> = ch.iter().map(|(m, _)| m).collect();
            let ls: Vec<&Vec<u8>> = ch.iter().map(|(_, r)| r).collect();
            shard_grad(&model, &store, exp, &ms, &ls, exp.batch)
        }).collect();
        let mut g = vec![0.0f32; n];
        for (pg, ls, ps) in &parts {
            for (a, b) in g.iter_mut().zip(pg) { *a += b; }
            acc_loss += ls; acc_pre += ps;
        }
        acc_n += exp.batch;
        let norm = g.iter().map(|x| x * x).sum::<f32>().sqrt();
        let scale = if norm > exp.clip { exp.clip / norm } else { 1.0 };
        let (c1, c2) = adam_bias_correction(0.9, 0.999, (step + 1) as u32);
        adamw_update(&mut store.data, &g, &mut mo, &mut vo, lr_at(exp, step), 0.9, 0.999, 1e-8, 0.0, c1, c2, scale);
        let every = env("LOG_EVERY", 5000usize);
        if (step + 1) % every == 0 || step + 1 == exp.steps {
            let pr = evaluate(&model, &store, exp, &probe);
            curve.push((step + 1, pr.solve));
            let line = format!("step {} loss {:.4} prefix {:.2} gnorm {:.3} lr {:.2e} | probe256 solve {:.3} first {:.3} tick {:.1} | {:.0}s",
                step + 1, acc_loss / acc_n as f32, acc_pre / acc_n as f32, norm, lr_at(exp, step), pr.solve, pr.first_move, pr.mean_tick, t0.elapsed().as_secs_f64());
            eprintln!("{tag} {line}");
            let _ = writeln!(logf, "{line}");
            acc_loss = 0.0; acc_pre = 0.0; acc_n = 0;
        }
    }
    let wall = t0.elapsed().as_secs_f64();
    let test = evaluate(&model, &store, exp, &d.test);
    let ood = evaluate(&model, &store, exp, &d.ood);
    let selfs: Vec<usize> = unlabelled.iter().filter_map(|&i| items[i].label.as_ref()).map(|r| r.iter().position(|&m| m == WAIT).unwrap_or(l)).collect();
    let res = RunResult {
        arm: arm.into(), seed, params: n, steps: exp.steps, wall_s: wall, labelled: n_lab,
        self_labels: selfs.len(), self_label_mean_len: if selfs.is_empty() { 0.0 } else { selfs.iter().sum::<usize>() as f64 / selfs.len() as f64 },
        test, ood, curve,
    };
    let _ = writeln!(logf, "FINAL test {:?} ood {:?}", res.test, res.ood);
    eprintln!("{tag} FINAL test {:?}\n{tag} FINAL ood {:?}", res.test, res.ood);
    std::fs::write(format!("{out_dir}/{tag}.json"), serde_json::to_string_pretty(&res).unwrap()).unwrap();
    let ck = Ckpt { exp: exp.clone(), arm: arm.into(), seed, params: store.to_named() };
    std::fs::write(format!("{out_dir}/{tag}.ckpt.json"), serde_json::to_string(&ck).unwrap()).unwrap();
}

// ───────────────────────── pilot / report / attention export ─────────────────────────

fn pilot(exp: &Exp) {
    let d = data(exp);
    let lens: Vec<usize> = d.test.iter().map(|m| cell_dist(m, m.goal)[m.start.0 * m.k + m.start.1]).collect();
    let mean = lens.iter().sum::<usize>() as f64 / lens.len() as f64;
    eprintln!("route length (test) mean {mean:.1} max {}", lens.iter().max().unwrap());
    for (i, m) in d.train.iter().take(200).enumerate() {
        let r = bfs_route(m, exp.route_len);
        let (tm, tr) = dihedral(m, &r, i % 8);
        assert_eq!(verify(&tm, &tr), verify(m, &r), "dihedral {} breaks the route", i % 8);
        assert_eq!(bfs_route(&tm, exp.route_len), tr, "dihedral {} is not the BFS route", i % 8);
    }
    eprintln!("dihedral augmentation: 200 routes stay valid and BFS-optimal");
    let (model, store) = build(exp, 0);
    eprintln!("params {}", store.len());
    let l = exp.route_len;
    let labels: Vec<Vec<u8>> = d.train.iter().take(64).map(|m| bfs_route(m, l)).collect();
    let shards = env("SHARDS", 4usize);
    let reps = env("REPS", 5usize);
    let t0 = Instant::now();
    for r in 0..reps {
        let idx: Vec<usize> = (0..exp.batch).map(|j| (r * exp.batch + j) % 64).collect();
        let per = exp.batch.div_ceil(shards);
        let _: Vec<_> = idx.par_chunks(per).map(|ch| {
            let ms: Vec<&Maze> = ch.iter().map(|&i| &d.train[i]).collect();
            let ls: Vec<&Vec<u8>> = ch.iter().map(|&i| &labels[i]).collect();
            shard_grad(&model, &store, exp, &ms, &ls, exp.batch)
        }).collect();
    }
    let step_s = t0.elapsed().as_secs_f64() / reps as f64;
    {
        let ms: Vec<&Maze> = d.train.iter().take(exp.batch).collect();
        let ls: Vec<&Vec<u8>> = labels.iter().take(exp.batch).collect();
        let (g, _, _) = shard_grad(&model, &store, exp, &ms, &ls, exp.batch);
        for e in &store.entries {
            let gs = &g[e.offset..e.offset + e.rows * e.cols];
            let ws = &store.data[e.offset..e.offset + e.rows * e.cols];
            let n = |v: &[f32]| (v.iter().map(|x| x * x).sum::<f32>() / v.len() as f32).sqrt();
            eprintln!("  {:<16} [{}x{}] w_rms {:.3e} g_rms {:.3e}", e.name, e.rows, e.cols, n(ws), n(gs));
        }
    }
    let t1 = Instant::now();
    let r = evaluate(&model, &store, exp, &d.test[..128]);
    let ev_s = t1.elapsed().as_secs_f64() / 128.0;
    let t2 = Instant::now();
    let _ = evaluate(&model, &store, exp, &d.ood[..64]);
    let ood_s = t2.elapsed().as_secs_f64() / 64.0;
    eprintln!("train step {step_s:.3}s (batch {}), eval {:.4}s/maze, ood eval {:.4}s/maze, untrained solve {:.3}", exp.batch, ev_s, ood_s, r.solve);
    eprintln!("=> {} steps ≈ {:.2} h (+ eval/self-label)", exp.steps, exp.steps as f64 * step_s / 3600.0);
}

fn report(dir: &str) {
    let mut rs: Vec<RunResult> = std::fs::read_dir(dir).unwrap().filter_map(|e| {
        let p = e.ok()?.path();
        let name = p.file_name()?.to_str()?.to_string();
        if name.ends_with(".json") && !name.ends_with(".ckpt.json") { serde_json::from_str(&std::fs::read_to_string(&p).ok()?).ok() } else { None }
    }).collect();
    rs.sort_by(|a, b| (a.arm.clone(), a.seed).cmp(&(b.arm.clone(), b.seed)));
    let arms = ["SUP-100", "SUP-10", "SUP-1", "SELF-10", "SELF-1"];
    let stat = |v: &[f64]| { let m = v.iter().sum::<f64>() / v.len() as f64; let s = if v.len() > 1 { (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (v.len() - 1) as f64).sqrt() } else { 0.0 }; (m, s) };
    println!("| arm | seeds | test solve % | test optimal % | test first-move % | ood solve % | ood optimal % | ood first-move % | self-labels | per-seed test solve | per-seed ood solve |");
    println!("|---|---|---|---|---|---|---|---|---|---|---|");
    let mut summary = std::collections::HashMap::new();
    for a in arms {
        let v: Vec<&RunResult> = rs.iter().filter(|r| r.arm == a).collect();
        if v.is_empty() { continue; }
        let f = |g: &dyn Fn(&RunResult) -> f64| stat(&v.iter().map(|r| 100.0 * g(r)).collect::<Vec<_>>());
        let (ts, tss) = f(&|r| r.test.solve);
        let (to, tos) = f(&|r| r.test.optimal);
        let (tf, tfs) = f(&|r| r.test.first_move);
        let (os, oss) = f(&|r| r.ood.solve);
        let (oo, oos) = f(&|r| r.ood.optimal);
        let (of, ofs) = f(&|r| r.ood.first_move);
        let sl = v.iter().map(|r| r.self_labels.to_string()).collect::<Vec<_>>().join("/");
        let ps = v.iter().map(|r| format!("{:.1}", 100.0 * r.test.solve)).collect::<Vec<_>>().join(", ");
        let po = v.iter().map(|r| format!("{:.1}", 100.0 * r.ood.solve)).collect::<Vec<_>>().join(", ");
        println!("| {a} | {} | {ts:.1} ± {tss:.1} | {to:.1} ± {tos:.1} | {tf:.1} ± {tfs:.1} | {os:.1} ± {oss:.1} | {oo:.1} ± {oos:.1} | {of:.1} ± {ofs:.1} | {sl} | {ps} | {po} |", v.len());
        summary.insert(a, (v.iter().map(|r| 100.0 * r.test.solve).collect::<Vec<_>>(), v.iter().map(|r| 100.0 * r.ood.solve).collect::<Vec<_>>()));
    }
    let pooled = |a: &[f64], b: &[f64]| { let (_, sa) = stat(a); let (_, sb) = stat(b); ((sa * sa + sb * sb) / 2.0).sqrt() };
    if let Some((t, _)) = summary.get("SUP-100") {
        let (m, _) = stat(t);
        println!("\nGATE: SUP-100 test solve {m:.1}% → {}", if m >= 50.0 { "PASS (≥ 50%)" } else { "FAIL (< 50%): baseline doesn't work at this scale; no fraction comparison is meaningful" });
    }
    for (which, sel) in [("test", 0usize), ("ood", 1)] {
        let get = |a: &str| summary.get(a).map(|p| if sel == 0 { p.0.clone() } else { p.1.clone() });
        if let (Some(s1), Some(s100)) = (get("SELF-1"), get("SUP-100")) {
            let gap = stat(&s100).0 - stat(&s1).0;
            println!("PRIMARY ({which}): SELF-1 {:.1} vs SUP-100 {:.1}, gap {gap:.1} → {}", stat(&s1).0, stat(&s100).0, if gap <= 10.0 { "1% SUFFICES" } else { "gap > 10 points" });
        }
        for x in ["10", "1"] {
            if let (Some(se), Some(su)) = (get(&format!("SELF-{x}")), get(&format!("SUP-{x}"))) {
                let diff = stat(&se).0 - stat(&su).0;
                let ps = pooled(&se, &su);
                let v = if diff > 10.0 && diff > 2.0 * ps { "SELF HELPS" } else if -diff > 10.0 && -diff > 2.0 * ps { "SELF HURTS" } else { "NO DIFFERENCE" };
                println!("SECONDARY ({which}): SELF-{x} − SUP-{x} = {diff:.1} (pooled std {ps:.1}) → {v}");
            }
        }
    }
}

/// Export per-tick cross-attention for `n` held-out mazes from a checkpoint:
/// JSON list of { side, open, start, goal, route (argmax at the most-certain
/// tick), solved, most_certain_tick, attention[tick][head][pixel] }.
fn export_attn(ckpt: &str, out: &str, n: usize, ood: bool) {
    let ck: Ckpt = serde_json::from_str(&std::fs::read_to_string(ckpt).unwrap()).unwrap();
    let exp = ck.exp;
    let (model, mut store) = build(&exp, ck.seed);
    store.load_named(&ck.params).unwrap();
    let d = data(&exp);
    let set = if ood { &d.ood } else { &d.test };
    let l = exp.route_len;
    let mut recs = Vec::new();
    for m in set.iter().take(n) {
        let s = m.side();
        let mut e = Eager;
        let p = store.lift(&mut e);
        let x = e.constant(Tensor::from_slice(&m.image(exp.pos_xy), s * s, exp.c_in()));
        let mut tr = Vec::new();
        let ys = model.forward(&mut e, &p, &x, 1, s, s, exp.ticks, Some(&mut tr));
        let o = Out { logits: ys.into_iter().map(|y| y.data).collect() };
        let t = most_certain_tick(&o, 0, l);
        let route = argmax_route(&o, 0, t, l);
        let att: Vec<Vec<Vec<f32>>> = tr.iter().map(|a| (0..exp.heads).map(|h| a.data[h * s * s..(h + 1) * s * s].to_vec()).collect()).collect();
        recs.push(serde_json::json!({
            "side": s, "open": m.open, "start": [m.start.0, m.start.1], "goal": [m.goal.0, m.goal.1],
            "route": route, "solved": verify(m, &route).is_some(), "most_certain_tick": t, "attention": att,
        }));
    }
    std::fs::write(out, serde_json::to_string(&recs).unwrap()).unwrap();
    eprintln!("wrote {} mazes' attention ({} ticks × {} heads) to {out}", recs.len(), exp.ticks, exp.heads);
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let exp = Exp::from_env();
    let get = |k: &str| a.iter().position(|x| x == k).map(|i| a[i + 1].clone());
    match a.get(1).map(|s| s.as_str()) {
        Some("pilot") => { eprintln!("{exp:?}"); pilot(&exp) }
        Some("run") => {
            let out = get("--out").unwrap_or("runs".into());
            std::fs::create_dir_all(&out).unwrap();
            let arm = get("--arm").expect("--arm");
            let seed: u64 = get("--seed").expect("--seed").parse().unwrap();
            std::fs::write(format!("{out}/PREREG.txt"), format!("{PREREG}\n\n{exp:#?}\n")).unwrap();
            run(&exp, &arm, seed, &out)
        }
        Some("report") => report(a.get(2).expect("dir")),
        Some("attn") => export_attn(a.get(2).expect("ckpt"), a.get(3).expect("out"), a.get(4).and_then(|x| x.parse().ok()).unwrap_or(8), get("--ood").is_some() || a.iter().any(|x| x == "--ood")),
        _ => eprintln!("usage: maze_label_fraction pilot | run --arm A --seed S --out DIR | report DIR | attn CKPT OUT.json [N] [--ood]"),
    }
}
