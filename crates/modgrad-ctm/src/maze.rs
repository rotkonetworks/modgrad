//! Maze tasks: randomized-DFS perfect mazes on k×k cells rendered as
//! (2k+1)² pixels, BFS labels, the rule-only verifier and dihedral
//! augmentation. Shared by the maze experiments (examples/maze_label_fraction.rs)
//! and comparators, so every model is scored by the same generator and verifier.
//!
//! Moves are cell moves: 0 up, 1 down, 2 left, 3 right, 4 wait (= stop).

use std::collections::HashSet;

use modgrad_compute::neuron::SimpleRng;
use serde::{Deserialize, Serialize};

/// Moves: 0 up, 1 down, 2 left, 3 right, 4 wait (= stop).
pub const DY: [i64; 4] = [-1, 1, 0, 0];
pub const DX: [i64; 4] = [0, 0, -1, 1];
pub const WAIT: u8 = 4;

#[derive(Clone, Serialize, Deserialize)]
pub struct Maze {
    pub k: usize,
    /// `(2k+1)²` pixels, true = open.
    pub open: Vec<bool>,
    pub start: (usize, usize), // cell coords
    pub goal: (usize, usize),
}

impl Maze {
    pub fn side(&self) -> usize { 2 * self.k + 1 }
    pub fn can_move(&self, c: (usize, usize), m: usize) -> Option<(usize, usize)> {
        let (ny, nx) = (c.0 as i64 + DY[m], c.1 as i64 + DX[m]);
        if ny < 0 || nx < 0 || ny >= self.k as i64 || nx >= self.k as i64 { return None; }
        let s = self.side();
        let (py, px) = ((2 * c.0 + 1) as i64 + DY[m], (2 * c.1 + 1) as i64 + DX[m]);
        if self.open[py as usize * s + px as usize] { Some((ny as usize, nx as usize)) } else { None }
    }
    /// Grid-only hash (endpoints excluded), for train/test disjointness.
    pub fn grid_hash(&self) -> u64 {
        let mut h: u64 = 0xcbf29ce484222325 ^ self.k as u64;
        for &b in &self.open { h ^= b as u64 + 1; h = h.wrapping_mul(0x100000001b3); }
        h
    }
    /// Pixel image `[side², c_in]`: wall ±1, start, goal (+ normalised y, x).
    pub fn image(&self, pos_xy: bool) -> Vec<f32> {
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
pub fn cell_dist(m: &Maze, from: (usize, usize)) -> Vec<usize> {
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
pub fn gen_maze(k: usize, d_min: usize, d_max: usize, rng: &mut SimpleRng) -> Maze {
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
pub fn gen_set(n: usize, k: usize, d_min: usize, d_max: usize, seed: u64, exclude: &HashSet<u64>) -> Vec<Maze> {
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
pub fn bfs_route(m: &Maze, l: usize) -> Vec<u8> {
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
pub fn verify(m: &Maze, route: &[u8]) -> Option<usize> {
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
pub fn as_label(route: &[u8], used: usize) -> Vec<u8> {
    let mut r = route[..used].to_vec();
    r.resize(route.len(), WAIT);
    r
}

/// Dihedral transform `g ∈ 0..8` of a maze and a route: transpose if g&4,
/// then flip rows if g&1, then flip columns if g&2. The verifier is invariant
/// under these, so any valid (maze, route) maps to a valid pair.
pub fn dihedral(m: &Maze, r: &[u8], g: usize) -> (Maze, Vec<u8>) {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sets_are_distinct_disjoint_and_routes_verify_under_every_symmetry() {
        let train = gen_set(300, 5, 4, 16, 1, &HashSet::new());
        let th: HashSet<u64> = train.iter().map(|m| m.grid_hash()).collect();
        let test = gen_set(100, 5, 4, 16, 2, &th);
        assert!(test.iter().all(|m| !th.contains(&m.grid_hash())));
        for (i, m) in train.iter().enumerate() {
            let r = bfs_route(m, 16);
            let used = verify(m, &r).expect("BFS route verifies");
            assert_eq!(as_label(&r, used), r);
            let (tm, tr) = dihedral(m, &r, i % 8);
            assert_eq!(verify(&tm, &tr), Some(used));
            assert_eq!(bfs_route(&tm, 16), tr);
        }
        // A route into a wall fails.
        let m = &train[0];
        let bad: Vec<u8> = (0..16).map(|_| (0..4).find(|&mv| m.can_move(m.start, mv).is_none()).unwrap_or(0) as u8).collect();
        assert_eq!(verify(m, &bad), None);
    }
}
