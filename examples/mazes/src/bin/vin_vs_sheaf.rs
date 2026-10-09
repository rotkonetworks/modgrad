//! Head-to-head: the deployed VIN planner (/play) vs the Sheaf-ADMM maze model,
//! on the SAME mazes — "can Sheaf-ADMM replace our VIN?".
//!
//! Eval sets (fixed; models are deterministic, so ± is eval-set sampling error):
//! - Sakana distribution (Sheaf's home): the paper's maze_std3_19px_10k test
//!   splits, 1000 mazes each — in-dist 19×19, OOD-2× 37×37, OOD-4× 73×73
//!   (`benchmarks/maze_vs_sakana_v1/eval10k_*.json`, see export_eval_sets.py).
//!   Random start/goal on open cells, shortest path ≥ 18.
//! - VIN distribution (VIN's home): `maze_gen::generate_maze_legacy` — start (1,1),
//!   goal (s-2,s-2) — sizes 9 (VIN train size), 11, 13, 19; 1000 mazes each,
//!   seeds 9_700_000 + 10_000·size + i (the first 200 are vin_finetune's
//!   eval_block mazes, so the 9×9 row anchors to its reported solve rate).
//!   CONTAMINATION: that generator (fixed corners, DFS from (1,1)) has only a
//!   few hundred distinct 9×9 mazes and the VIN trained on seeds 1..32000, so
//!   these rows are largely IN the VIN's training set. The harness measures
//!   the overlap (share of eval mazes identical — grid + start + goal — to a
//!   training maze from seeds 1..=32000 at sizes 9/11/13) and prints it.
//! - Held-out VIN-lattice sets (`vinR*`): same lattice generator, but start and
//!   goal drawn uniformly from open cells (own RNG), any maze identical to a
//!   training instance dropped — sizes 9, 11, 13, 15, 21 (21 is /play's max;
//!   15/21 put shortest paths beyond the VIN's fixed 20 iterations). The 9×9
//!   GRIDS are still ones the VIN has seen (only the endpoints are new).
//!
//! Encodings (exact conversions — both generators carve the same odd-lattice
//! perfect maze; only the start/goal placement differs):
//! - Sheaf tokens: wall 1, empty 2, start 3, goal 4; labels add path 5.
//! - VIN tokens (worker.ts / vin_train encode_tokens, raw_dim 3):
//!   [is_open, is_goal, 1]. Agent position is passed explicitly.
//!
//! Metrics (the two models emit different things — the mapping is a protocol,
//! not parity):
//! - exact solve: Sheaf = predicted path mask == label mask (paper metric);
//!   VIN = argmax rollout reaches the goal in exactly L steps with no wall hit
//!   (in a perfect maze that IS the unique shortest path).
//! - reach: Sheaf = the predicted path cells (∪ start, goal) contain an open,
//!   4-connected start→goal route; VIN = argmax rollout reaches the goal
//!   (vin_finetune closed_loop_solve: budget max(4L,40), wall = stay,
//!   3 visits within the last 6 cells = fail).
//! - VIN /play-style: sampled from softmax(T=1), wall = death, 4 rollouts per
//!   maze (seeded) — what the live page does.
//! - next move from the agent position, at EVERY cell of the true shortest
//!   path (goal excluded), vs the BFS-optimal move: VIN = argmax logits with
//!   the agent at that cell; Sheaf = one forward on the original maze, then
//!   "follow the predicted path from the agent cell": BFS toward the goal
//!   restricted to open cells predicted as path (∪ goal ∪ agent), step to the
//!   neighbor with the smaller restricted distance; no route = wrong.
//!   Optional (`--reencode N`): Sheaf re-run with the START token moved to the
//!   agent cell, at N evenly spaced path positions (same cells for VIN).
//!
//! Reported with Wilson 95% CIs for rates; move accuracy is per-maze mean ±
//! 1.96·SE across mazes (positions are clustered within mazes).
//!
//!   cargo run --release -p mazes --bin vin_vs_sheaf -- \
//!       [--sheaf ckpt.json] [--k 16,100] [--n 1000] [--reencode 0] [--sets all]

use std::collections::VecDeque;

use modgrad_ctm::graph::RegionalWeights;
use modgrad_ctm::vin::{DIR_OFFSETS, VinReadout};
use modgrad_sheaf::config::SheafConfig;
use modgrad_sheaf::forward::forward;
use modgrad_sheaf::maze::{patchify, reassemble_argmax, solved};
use modgrad_sheaf::train::{MazeGraph, MazeSplit, load_checkpoint, params_to_flat_map};
use modgrad_sheaf::weights::SheafWeights;
use rayon::prelude::*;

#[path = "../maze_gen.rs"]
#[allow(dead_code)]
mod maze_gen;
use maze_gen::{MazeRng, generate_maze_legacy};

const BENCH: &str = "/steam/rotko/modgrad/benchmarks/maze_vs_sakana_v1";
const PLANNER: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../crates/modgrad-wasm/testdata/planner_solver.json");
const SITE_BRAIN: &str = "/steam/rotko/modgrad.com/public/models/brain_solver_weights.json";

const WALL: u8 = 1;
const EMPTY: u8 = 2;
const START: u8 = 3;
const GOAL: u8 = 4;
const PATH: u8 = 5;

/// One evaluation maze in the shared (Sheaf token) encoding.
struct EMaze {
    s: usize,
    tokens: Vec<u8>, // 1..4
    labels: Vec<u8>, // + path 5
    start: (usize, usize),
    goal: (usize, usize),
    dist: Vec<u32>,             // BFS distance to goal over open cells
    path: Vec<(usize, usize)>,  // shortest path start..goal (inclusive)
}

fn open(t: u8) -> bool {
    t != WALL
}

fn bfs_to(s: usize, ok: impl Fn(usize) -> bool, goal: (usize, usize)) -> Vec<u32> {
    let mut d = vec![u32::MAX; s * s];
    let g = goal.0 * s + goal.1;
    d[g] = 0;
    let mut q = VecDeque::from([goal]);
    while let Some((r, c)) = q.pop_front() {
        let here = d[r * s + c];
        for (dr, dc) in DIR_OFFSETS {
            let (nr, nc) = (r as i32 + dr, c as i32 + dc);
            if nr < 0 || nc < 0 || nr >= s as i32 || nc >= s as i32 {
                continue;
            }
            let i = nr as usize * s + nc as usize;
            if ok(i) && d[i] == u32::MAX {
                d[i] = here + 1;
                q.push_back((nr as usize, nc as usize));
            }
        }
    }
    d
}

/// Step from `cell` to the 4-neighbor with the smallest `dist` (< dist[cell]).
fn best_move(s: usize, dist: &[u32], cell: (usize, usize)) -> Option<usize> {
    let here = dist[cell.0 * s + cell.1];
    let mut best = None;
    let mut bd = here;
    for (di, (dr, dc)) in DIR_OFFSETS.iter().enumerate() {
        let (nr, nc) = (cell.0 as i32 + dr, cell.1 as i32 + dc);
        if nr < 0 || nc < 0 || nr >= s as i32 || nc >= s as i32 {
            continue;
        }
        let d = dist[nr as usize * s + nc as usize];
        if d < bd {
            bd = d;
            best = Some(di);
        }
    }
    best
}

fn step(p: (usize, usize), di: usize) -> (i32, i32) {
    (p.0 as i32 + DIR_OFFSETS[di].0, p.1 as i32 + DIR_OFFSETS[di].1)
}

impl EMaze {
    fn finish(s: usize, tokens: Vec<u8>, labels: Vec<u8>) -> EMaze {
        let find = |t: u8| {
            let i = tokens.iter().position(|&x| x == t).expect("start/goal token");
            (i / s, i % s)
        };
        let (start, goal) = (find(START), find(GOAL));
        let dist = bfs_to(s, |i| open(tokens[i]), goal);
        let mut path = vec![start];
        let mut cur = start;
        while cur != goal {
            let di = best_move(s, &dist, cur).expect("goal reachable");
            let (r, c) = step(cur, di);
            cur = (r as usize, c as usize);
            path.push(cur);
        }
        EMaze { s, tokens, labels, start, goal, dist, path }
    }

    fn from_split(sp: &MazeSplit, i: usize) -> EMaze {
        let cells = sp.h * sp.w;
        let t = sp.tokens[i * cells..(i + 1) * cells].to_vec();
        let l = sp.labels[i * cells..(i + 1) * cells].to_vec();
        let m = EMaze::finish(sp.h, t, l);
        // the exported labels must be exactly the BFS shortest path
        let n_path = m.labels.iter().filter(|&&x| x == PATH).count();
        assert_eq!(n_path + 2, m.path.len(), "label path != BFS shortest path");
        m
    }

    fn from_vin_gen(size: usize, seed: u64) -> EMaze {
        let mut rng = MazeRng::new(seed);
        let mz = generate_maze_legacy(size, &mut rng);
        let s = mz.grid_size;
        let mut t: Vec<u8> = mz.grid.iter().map(|&w| if w { WALL } else { EMPTY }).collect();
        t[mz.start.0 * s + mz.start.1] = START;
        t[mz.end.0 * s + mz.end.1] = GOAL;
        let mut m = EMaze::finish(s, t.clone(), t);
        for &(r, c) in &m.path[1..m.path.len() - 1] {
            m.labels[r * s + c] = PATH;
        }
        assert_eq!(m.path.len(), mz.path_length + 1, "BFS path length mismatch vs generator");
        m
    }

    /// Same lattice generator, random start/goal over open cells.
    fn from_vin_gen_random(size: usize, seed: u64) -> EMaze {
        let mut rng = MazeRng::new(seed);
        let mz = generate_maze_legacy(size, &mut rng);
        let s = mz.grid_size;
        let open_cells: Vec<usize> = (0..s * s).filter(|&i| !mz.grid[i]).collect();
        let mut x = seed.wrapping_mul(0x9E3779B97F4A7C15) | 1;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 11) as usize
        };
        let a = open_cells[next() % open_cells.len()];
        let mut b = open_cells[next() % open_cells.len()];
        while b == a {
            b = open_cells[next() % open_cells.len()];
        }
        let mut t: Vec<u8> = mz.grid.iter().map(|&w| if w { WALL } else { EMPTY }).collect();
        t[a] = START;
        t[b] = GOAL;
        let mut m = EMaze::finish(s, t.clone(), t);
        for &(r, c) in &m.path[1..m.path.len() - 1] {
            m.labels[r * s + c] = PATH;
        }
        m
    }

    /// Identity key (tokens incl. start/goal) for training-overlap checks.
    fn key(&self) -> Vec<u8> {
        self.tokens.clone()
    }

    fn vin_tokens(&self) -> Vec<f32> {
        let mut v = vec![0.0f32; self.s * self.s * 3];
        for (i, &t) in self.tokens.iter().enumerate() {
            v[i * 3] = if open(t) { 1.0 } else { 0.0 };
            v[i * 3 + 1] = if t == GOAL { 1.0 } else { 0.0 };
            v[i * 3 + 2] = 1.0;
        }
        v
    }

    fn opt_move(&self, cell: (usize, usize)) -> usize {
        best_move(self.s, &self.dist, cell).expect("non-goal path cell")
    }
}

// ─────────────────────────── VIN ───────────────────────────

fn argmax(v: &[f32]) -> usize {
    let mut b = 0;
    for i in 1..v.len() {
        if v[i] > v[b] {
            b = i;
        }
    }
    b
}

/// The VIN's value iteration does not depend on the agent cell — only the
/// ego-centric readout does — so plan once per maze and read out per cell.
/// `logits(cell)` is bit-identical to `vin.forward(.., Some(cell)).move_logits`
/// (checked at startup).
struct VinPlan<'a> {
    vin: &'a VinReadout,
    s: usize,
    value: Vec<f32>,
    init: Vec<f32>,
    gate: Vec<f32>,
}

impl<'a> VinPlan<'a> {
    fn new(vin: &'a VinReadout, toks: &[f32], s: usize) -> Self {
        let out = vin.forward(toks, s, s, Some((0, 0)));
        let (_, init) = vin.bg_value(toks, s * s);
        VinPlan { vin, s, value: out.value_grid, init, gate: out.gate }
    }
    /// Mirror of `VinReadout::gather_agent_readout` + move head.
    fn logits(&self, (ar, ac): (usize, usize)) -> Vec<f32> {
        let (s, v) = (self.s, self.vin.config.value_dim.max(1));
        let a = ar * s + ac;
        let mut r = Vec::with_capacity(6 * v);
        r.extend_from_slice(&self.init[a * v..(a + 1) * v]);
        r.extend_from_slice(&self.value[a * v..(a + 1) * v]);
        for (dr, dc) in DIR_OFFSETS {
            let (nr, nc) = (ar as i32 + dr, ac as i32 + dc);
            if nr < 0 || nc < 0 || nr >= s as i32 || nc >= s as i32 {
                r.extend(std::iter::repeat_n(0.0f32, v));
                continue;
            }
            let n = nr as usize * s + nc as usize;
            r.extend(self.value[n * v..(n + 1) * v].iter().map(|&x| self.gate[n] * x));
        }
        self.vin.move_head.forward(&r)
    }
}

/// vin_finetune closed_loop_solve (argmax, wall = stay). Returns (reached, exact).
fn vin_rollout(plan: &VinPlan, m: &EMaze) -> (bool, bool) {
    let s = m.s;
    let l = m.path.len() - 1;
    let budget = (4 * l.max(1)).max(40) as u32;
    let mut pos = m.start;
    let (mut steps, mut hits) = (0u32, 0u32);
    let mut recent: VecDeque<(usize, usize)> = VecDeque::new();
    while steps < budget {
        if pos == m.goal {
            return (true, hits == 0 && steps as usize == l);
        }
        let (nr, nc) = step(pos, argmax(&plan.logits(pos)));
        steps += 1;
        if nr < 0 || nc < 0 || nr >= s as i32 || nc >= s as i32 || !open(m.tokens[nr as usize * s + nc as usize]) {
            hits += 1;
            continue;
        }
        pos = (nr as usize, nc as usize);
        recent.push_back(pos);
        if recent.len() > 6 {
            recent.pop_front();
        }
        if recent.iter().filter(|&&p| p == pos).count() >= 3 {
            return (false, false);
        }
    }
    (pos == m.goal, false)
}

/// /play-style rollout: sample from softmax(T=1), a wall kills the agent.
fn vin_rollout_sampled(plan: &VinPlan, m: &EMaze, seed: u64) -> bool {
    let s = m.s;
    let budget = (4 * (m.path.len() - 1).max(1)).max(40);
    let mut rng = seed.wrapping_mul(0x9E3779B97F4A7C15) | 1;
    let mut pos = m.start;
    for _ in 0..budget {
        if pos == m.goal {
            return true;
        }
        let lg = plan.logits(pos);
        let mx = lg.iter().cloned().fold(f32::MIN, f32::max);
        let e: Vec<f32> = lg.iter().map(|&x| (x - mx).exp()).collect();
        let z: f32 = e.iter().sum();
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        let u = (rng >> 40) as f32 / (1u64 << 24) as f32 * z;
        let mut acc = 0.0;
        let mut di = 3;
        for (i, &x) in e.iter().enumerate() {
            acc += x;
            if u < acc {
                di = i;
                break;
            }
        }
        let (nr, nc) = step(pos, di);
        if nr < 0 || nc < 0 || nr >= s as i32 || nc >= s as i32 || !open(m.tokens[nr as usize * s + nc as usize]) {
            return false; // wall = death on /play
        }
        pos = (nr as usize, nc as usize);
    }
    pos == m.goal
}

// ─────────────────────────── Sheaf ───────────────────────────

struct Sheaf {
    w: SheafWeights,
    cfg: SheafConfig,
}

impl Sheaf {
    fn predict(&self, tokens: &[u8], s: usize, graph: &MazeGraph, k: usize) -> Vec<usize> {
        let toks: Vec<usize> = tokens.iter().map(|&t| t as usize).collect();
        let patches = patchify(&self.cfg, &toks, 1, s, s, &graph.centers);
        let out = forward(&self.w, &patches, &graph.edges, &graph.node_pos, graph.n_agents, 1, k);
        reassemble_argmax(&self.cfg, &out.logits, 1, s, s, &graph.centers)
    }
}

/// Restricted distance-to-goal over open cells predicted as path (∪ goal ∪ extra).
fn pred_dist(m: &EMaze, pred: &[usize], extra: &[(usize, usize)]) -> Vec<u32> {
    let s = m.s;
    let mut allow: Vec<bool> = (0..s * s).map(|i| open(m.tokens[i]) && pred[i] == PATH as usize).collect();
    allow[m.goal.0 * s + m.goal.1] = true;
    for &(r, c) in extra {
        allow[r * s + c] = open(m.tokens[r * s + c]);
    }
    bfs_to(s, |i| allow[i], m.goal)
}

// ─────────────────────────── stats ───────────────────────────

fn wilson(k: usize, n: usize) -> (f64, f64, f64) {
    if n == 0 {
        return (0.0, 0.0, 0.0);
    }
    let (p, nf, z) = (k as f64 / n as f64, n as f64, 1.96f64);
    let den = 1.0 + z * z / nf;
    let c = (p + z * z / (2.0 * nf)) / den;
    let h = z * (p * (1.0 - p) / nf + z * z / (4.0 * nf * nf)).sqrt() / den;
    (100.0 * p, 100.0 * (c - h).max(0.0), 100.0 * (c + h).min(1.0))
}

fn rate(k: usize, n: usize) -> String {
    let (p, lo, hi) = wilson(k, n);
    format!("{p:5.1} [{lo:4.1},{hi:5.1}]")
}

/// Per-maze-mean accuracy ± 1.96·SE across mazes.
fn clustered(per: &[(usize, usize)]) -> String {
    let v: Vec<f64> = per.iter().filter(|(_, n)| *n > 0).map(|&(c, n)| c as f64 / n as f64).collect();
    if v.is_empty() {
        return "   n/a".into();
    }
    let nf = v.len() as f64;
    let mean = v.iter().sum::<f64>() / nf;
    let var = v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (nf - 1.0).max(1.0);
    format!("{:5.1} ±{:4.1}", 100.0 * mean, 100.0 * 1.96 * (var / nf).sqrt())
}

// ─────────────────────────── driver ───────────────────────────

fn arg<T: std::str::FromStr>(args: &[String], flag: &str, d: T) -> T {
    args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(d)
}

#[allow(clippy::type_complexity)]
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let ckpt: String = arg(&args, "--sheaf", format!("{BENCH}/sheaf_weights.json"));
    let ks: Vec<usize> = arg(&args, "--k", "16,100".to_string()).split(',').filter_map(|x| x.parse().ok()).collect();
    let n_max: usize = arg(&args, "--n", 1000);
    let reencode: usize = arg(&args, "--reencode", 0);
    let sets_arg: String = arg(&args, "--sets", "all".to_string());
    let vin_scaled = !args.iter().any(|a| a == "--no-vin-scaled");

    // ── models ──
    let vin: VinReadout = serde_json::from_str(&std::fs::read_to_string(PLANNER).expect("planner json")).expect("VinReadout");
    let cfg = SheafConfig::default();
    let params = load_checkpoint(&ckpt, &cfg).expect("sheaf ckpt");
    let sheaf = Sheaf { w: SheafWeights::from_flat(&params_to_flat_map(&params), cfg.clone()).expect("load sheaf weights"), cfg: cfg.clone() };
    println!("VIN: {PLANNER} (iters {} / max {})", vin.config.iters, vin.config.max_iters);
    println!("Sheaf: {ckpt} | K = {ks:?}");

    // ── deployed-planner check: the site's brain plans with these exact weights ──
    match std::fs::read_to_string(SITE_BRAIN)
        .ok()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        .and_then(|v| serde_json::from_value::<RegionalWeights>(v["regional"].clone()).ok())
    {
        Some(brain) => {
            let mut worst = 0.0f32;
            for i in 0..20u64 {
                let m = EMaze::from_vin_gen(11, 123 + i);
                let t = m.vin_tokens();
                for &cell in m.path.iter().take(m.path.len() - 1).step_by(3) {
                    let a = brain.plan(&t, m.s, m.s, Some(cell)).expect("brain planner circuit").move_logits;
                    let b = vin.forward(&t, m.s, m.s, Some(cell)).move_logits;
                    for (x, y) in a.iter().zip(&b) {
                        worst = worst.max((x - y).abs());
                    }
                }
            }
            println!("deployed check: site brain_solver_weights.json plan() vs planner_solver.json max |Δlogit| = {worst:.2e}");
        }
        None => println!("deployed check: could not load {SITE_BRAIN} (skipped)"),
    }

    // ── VinPlan readout == VinReadout::forward, exactly ──
    for i in 0..10u64 {
        let m = EMaze::from_vin_gen(13, 77 + i);
        let t = m.vin_tokens();
        let plan = VinPlan::new(&vin, &t, m.s);
        for &cell in &m.path {
            assert_eq!(plan.logits(cell), vin.forward(&t, m.s, m.s, Some(cell)).move_logits, "VinPlan readout drift");
        }
    }

    // ── the VIN's training instances (vin_train seeds 1..=32000; corner→corner) ──
    let train_keys: std::collections::HashSet<Vec<u8>> = [9usize, 11, 13]
        .par_iter()
        .flat_map(|&size| (1..=32000u64).into_par_iter().map(move |sd| EMaze::from_vin_gen(size, sd).key()))
        .collect();
    println!("VIN training instances (sizes 9/11/13, seeds 1..=32000): {} distinct", train_keys.len());

    // ── eval sets ──
    let mut sets: Vec<(String, Vec<EMaze>)> = Vec::new();
    let want = |name: &str| sets_arg == "all" || sets_arg.split(',').any(|x| x == name);
    for (name, file) in [("sak19", "eval10k_test"), ("sak37", "eval10k_ood_2x"), ("sak73", "eval10k_ood_4x")] {
        if want(name) {
            let sp = MazeSplit::load(&format!("{BENCH}/{file}.json")).expect("eval split");
            let n = sp.n.min(n_max);
            sets.push((format!("{name} (Sakana {}x{}, {})", sp.h, sp.w, file), (0..n).map(|i| EMaze::from_split(&sp, i)).collect()));
        }
    }
    for size in [9usize, 11, 13, 19] {
        let name = format!("vin{size}");
        if want(&name) {
            let base = 9_700_000 + size as u64 * 10_000;
            let ms: Vec<EMaze> = (0..n_max as u64).map(|i| EMaze::from_vin_gen(size, base + i)).collect();
            let seen = ms.iter().filter(|m| train_keys.contains(&m.key())).count();
            let tag = if seen * 2 > ms.len() { "IN-TRAIN" } else if seen > 0 { "partly in-train" } else { "held-out" };
            sets.push((format!("{name} corner {tag} {seen}/{}", ms.len()), ms));
        }
    }
    for size in [9usize, 11, 13, 15, 21] {
        let name = format!("vinR{size}");
        if want(&name) {
            let base = 8_100_000 + size as u64 * 100_000;
            let mut ms = Vec::new();
            let mut i = 0u64;
            let mut dropped = 0;
            while ms.len() < n_max {
                let m = EMaze::from_vin_gen_random(size, base + i);
                i += 1;
                if train_keys.contains(&m.key()) {
                    dropped += 1;
                    continue;
                }
                ms.push(m);
            }
            sets.push((format!("{name} rand-ends held-out (-{dropped})"), ms));
        }
    }

    // ── run ──
    let mut rows: Vec<String> = Vec::new();
    let header = format!(
        "{:<44} {:<20} | {:>19} {:>19} | {:>12} | {:>19}",
        "set", "model", "exact solve %", "reach %", "move acc %", "play-style reach %"
    );
    for (name, mazes) in &sets {
        let n = mazes.len();
        let s = mazes[0].s;
        let mean_l = mazes.iter().map(|m| m.path.len() - 1).sum::<usize>() as f64 / n as f64;
        println!("\n== {name}: n={n}, mean shortest path {mean_l:.1} ==");
        let t0 = std::time::Instant::now();

        // VIN: deployed fixed iters, and a scaled-iters fairness variant
        let mut vins: Vec<(String, VinReadout)> = vec![(format!("VIN iters {}", vin.config.effective_iters()), vin.clone())];
        if vin_scaled {
            let it = 2 * s + 2;
            if it != vin.config.effective_iters() {
                let mut v2 = vin.clone();
                v2.config.iters = it;
                v2.config.max_iters = v2.config.max_iters.max(it);
                vins.push((format!("VIN iters {it} (scaled)"), v2));
            }
        }
        for (label, v) in &vins {
            let per: Vec<(bool, bool, usize, usize, usize)> = mazes
                .par_iter()
                .enumerate()
                .map(|(i, m)| {
                    let plan = VinPlan::new(v, &m.vin_tokens(), m.s);
                    let (reach, exact) = vin_rollout(&plan, m);
                    let play = (0..4).filter(|&r| vin_rollout_sampled(&plan, m, 1000 * i as u64 + r)).count();
                    let mut ok = 0;
                    for &cell in &m.path[..m.path.len() - 1] {
                        ok += (argmax(&plan.logits(cell)) == m.opt_move(cell)) as usize;
                    }
                    (reach, exact, play, ok, m.path.len() - 1)
                })
                .collect();
            let exact = per.iter().filter(|p| p.1).count();
            let reach = per.iter().filter(|p| p.0).count();
            let play: usize = per.iter().map(|p| p.2).sum();
            let mv: Vec<(usize, usize)> = per.iter().map(|p| (p.3, p.4)).collect();
            let row = format!(
                "{:<44} {:<20} | {:>19} {:>19} | {:>12} | {:>19}",
                name, label, rate(exact, n), rate(reach, n), clustered(&mv), rate(play, 4 * n)
            );
            println!("{row}");
            rows.push(row);
        }

        // Sheaf at each K
        let graph = MazeGraph::build(&cfg, s, s, 2, 8);
        for &k in &ks {
            let per: Vec<(bool, bool, usize, usize, usize, usize)> = mazes
                .par_iter()
                .map(|m| {
                    let pred = sheaf.predict(&m.tokens, s, &graph, k);
                    let labs: Vec<usize> = m.labels.iter().map(|&x| x as usize).collect();
                    let exact = solved(&pred, &labs);
                    let d0 = pred_dist(m, &pred, &[m.start]);
                    let reach = d0[m.start.0 * s + m.start.1] != u32::MAX;
                    let mut ok = 0;
                    for &cell in &m.path[..m.path.len() - 1] {
                        let d = pred_dist(m, &pred, &[cell]);
                        ok += (best_move(s, &d, cell) == Some(m.opt_move(cell))) as usize;
                    }
                    // optional: re-encode the start token at the agent cell
                    let (mut rok, mut rn) = (0, 0);
                    if reencode > 0 {
                        let cand = &m.path[..m.path.len() - 1];
                        for j in 0..reencode.min(cand.len()) {
                            let cell = cand[j * cand.len() / reencode.min(cand.len())];
                            let mut t = m.tokens.clone();
                            t[m.start.0 * s + m.start.1] = EMPTY;
                            t[cell.0 * s + cell.1] = START;
                            let p2 = sheaf.predict(&t, s, &graph, k);
                            let d = pred_dist(m, &p2, &[cell]);
                            rok += (best_move(s, &d, cell) == Some(m.opt_move(cell))) as usize;
                            rn += 1;
                        }
                    }
                    (exact, reach, ok, m.path.len() - 1, rok, rn)
                })
                .collect();
            let exact = per.iter().filter(|p| p.0).count();
            let reach = per.iter().filter(|p| p.1).count();
            let mv: Vec<(usize, usize)> = per.iter().map(|p| (p.2, p.3)).collect();
            let row = format!(
                "{:<44} {:<20} | {:>19} {:>19} | {:>12} | {:>19}",
                name, format!("Sheaf K={k}"), rate(exact, n), rate(reach, n), clustered(&mv), "-"
            );
            println!("{row}");
            rows.push(row);
            if reencode > 0 {
                let rmv: Vec<(usize, usize)> = per.iter().map(|p| (p.4, p.5)).collect();
                let row = format!(
                    "{:<44} {:<20} | {:>19} {:>19} | {:>12} | {:>19}",
                    name, format!("  re-encoded, {reencode}/maze"), "-", "-", clustered(&rmv), "-"
                );
                println!("{row}");
                rows.push(row);
            }
        }
        println!("  [{:.0}s]", t0.elapsed().as_secs_f64());
    }

    println!("\n=== VIN vs Sheaf-ADMM (Wilson 95% CI; move acc = per-maze mean ± 1.96·SE) ===");
    println!("{header}");
    for r in &rows {
        println!("{r}");
    }
}
