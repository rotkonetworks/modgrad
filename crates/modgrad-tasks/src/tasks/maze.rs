//! Mazes: next move from start toward goal on a perfect maze.
//!
//! Generator: Wilson's algorithm (loop-erased random walks) on an `n × n`
//! cell lattice, which samples spanning trees UNIFORMLY, rendered to a
//! `(2n+1)²` wall/open grid. Start and goal are uniform random distinct
//! cells. For n = 5 there are 557,568,000 spanning trees × 600 start/goal
//! pairs, so the legacy "322 distinct mazes" collapse cannot recur; train
//! and eval are additionally hash-disjoint (see crate docs).
//!
//! Tokens: one per grid square, 0 wall, 1 open, 2 start, 3 goal.
//! Answer: the first move (0 up, 1 right, 2 down, 3 left) of a shortest path
//! from start to goal. `check` accepts any move that lowers the BFS distance
//! to the goal (unique in a perfect maze, but the checker does not assume it).

use crate::{hash_seq, split_of, Split, Tagged, Task, TaskSpec};
use rand::{Rng, RngCore};

#[derive(Clone, Debug)]
pub struct MazeProblem {
    pub g: usize,           // grid side = 2n+1
    pub open: Vec<bool>,    // g*g
    pub start: usize,       // grid index
    pub goal: usize,
}

pub struct MazeTask {
    /// Cells per side (difficulty knob). Grid side is `2n+1`.
    pub n: usize,
}

const DIRS: [(isize, isize); 4] = [(-1, 0), (0, 1), (1, 0), (0, -1)];

impl MazeTask {
    pub fn new(n: usize) -> Self { assert!(n >= 2); Self { n } }

    fn generate(&self, rng: &mut dyn RngCore) -> MazeProblem {
        let n = self.n;
        let g = 2 * n + 1;
        let mut open = vec![false; g * g];
        let cell = |r: usize, c: usize| (2 * r + 1) * g + (2 * c + 1);
        let mut in_tree = vec![false; n * n];
        let mut next = vec![usize::MAX; n * n];
        in_tree[rng.random_range(0..n * n)] = true;
        for u in 0..n * n {
            if in_tree[u] { continue; }
            // Random walk until hitting the tree, remembering the last exit.
            let mut cur = u;
            while !in_tree[cur] {
                let (r, c) = ((cur / n) as isize, (cur % n) as isize);
                loop {
                    let (dr, dc) = DIRS[rng.random_range(0..4)];
                    let (nr, nc) = (r + dr, c + dc);
                    if nr >= 0 && nc >= 0 && (nr as usize) < n && (nc as usize) < n {
                        let nb = nr as usize * n + nc as usize;
                        next[cur] = nb;
                        cur = nb;
                        break;
                    }
                }
            }
            // Retrace the loop-erased path, carving passages.
            let mut cur = u;
            while !in_tree[cur] {
                in_tree[cur] = true;
                let nb = next[cur];
                let (r1, c1, r2, c2) = (cur / n, cur % n, nb / n, nb % n);
                open[cell(r1, c1)] = true;
                open[cell(r2, c2)] = true;
                open[(r1 + r2 + 1) * g + (c1 + c2 + 1)] = true;
                cur = nb;
            }
        }
        for r in 0..n { for c in 0..n { open[cell(r, c)] = true; } }
        let s = rng.random_range(0..n * n);
        let mut t = rng.random_range(0..n * n - 1);
        if t >= s { t += 1; }
        MazeProblem { g, open, start: cell(s / n, s % n), goal: cell(t / n, t % n) }
    }

    /// BFS distance (in grid steps) from every square to the goal.
    pub fn dist_to_goal(p: &MazeProblem) -> Vec<u32> {
        let g = p.g;
        let mut dist = vec![u32::MAX; g * g];
        let mut q = std::collections::VecDeque::new();
        dist[p.goal] = 0;
        q.push_back(p.goal);
        while let Some(u) = q.pop_front() {
            let (r, c) = ((u / g) as isize, (u % g) as isize);
            for (dr, dc) in DIRS {
                let (nr, nc) = (r + dr, c + dc);
                if nr < 0 || nc < 0 || nr as usize >= g || nc as usize >= g { continue; }
                let v = nr as usize * g + nc as usize;
                if p.open[v] && dist[v] == u32::MAX { dist[v] = dist[u] + 1; q.push_back(v); }
            }
        }
        dist
    }

    fn neighbor(p: &MazeProblem, u: usize, a: u32) -> Option<usize> {
        let g = p.g as isize;
        let (dr, dc) = DIRS[a as usize];
        let (nr, nc) = (u as isize / g + dr, u as isize % g + dc);
        if nr < 0 || nc < 0 || nr >= g || nc >= g { return None; }
        let v = (nr * g + nc) as usize;
        if p.open[v] { Some(v) } else { None }
    }
}

impl Task for MazeTask {
    type Problem = MazeProblem;
    fn spec(&self) -> TaskSpec {
        let g = 2 * self.n + 1;
        TaskSpec { name: format!("maze{}", self.n), vocab: 4, seq_len: g * g, n_classes: 4 }
    }
    fn sample(&self, rng: &mut dyn RngCore, split: Split) -> MazeProblem {
        loop {
            let p = self.generate(rng);
            if split_of(self.key(&p)) == split { return p; }
        }
    }
    fn encode(&self, p: &MazeProblem) -> Vec<u32> {
        let mut t: Vec<u32> = p.open.iter().map(|&o| o as u32).collect();
        t[p.start] = 2;
        t[p.goal] = 3;
        t
    }
    fn target(&self, p: &MazeProblem) -> u32 {
        (0..4).find(|&a| self.check(p, a) > 0.5).expect("goal reachable in a perfect maze")
    }
    fn check(&self, p: &MazeProblem, answer: u32) -> f32 {
        if answer >= 4 { return 0.0; }
        let dist = Self::dist_to_goal(p);
        match Self::neighbor(p, p.start, answer) {
            Some(v) if dist[v] + 1 == dist[p.start] => 1.0,
            _ => 0.0,
        }
    }
    fn key(&self, p: &MazeProblem) -> u64 {
        let bits = p.open.chunks(64).map(|ch| ch.iter().enumerate().fold(0u64, |a, (i, &b)| a | ((b as u64) << i)));
        hash_seq(0x4d41_5a45 ^ p.g as u64, bits.chain([p.start as u64, p.goal as u64]))
    }
}

impl Tagged for MazeTask {
    /// Shortest-path length in CELLS (grid distance / 2).
    fn tag(&self, p: &MazeProblem) -> u32 { Self::dist_to_goal(p)[p.start] / 2 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    #[test]
    fn wilson_is_a_spanning_tree_and_answers_verify() {
        let t = MazeTask::new(5);
        let mut rng = rand::rngs::StdRng::seed_from_u64(1);
        for _ in 0..200 {
            let p = t.sample(&mut rng, Split::Train);
            // spanning tree on 25 cells -> 24 carved passages
            let g = p.g;
            let mut passages = 0;
            for r in 0..g { for c in 0..g {
                if p.open[r * g + c] && (r % 2 == 0) != (c % 2 == 0) { passages += 1; }
            }}
            assert_eq!(passages, 24);
            let d = MazeTask::dist_to_goal(&p);
            assert!(p.open.iter().zip(&d).all(|(&o, &x)| !o || x != u32::MAX), "connected");
            let ans = t.target(&p);
            assert_eq!(t.check(&p, ans), 1.0);
            assert_eq!((0..4).filter(|&a| t.check(&p, a) > 0.5).count(), 1, "perfect maze: unique move");
            assert_eq!(split_of(t.key(&p)), Split::Train);
        }
    }

    #[test]
    fn many_distinct_mazes() {
        let t = MazeTask::new(4);
        let mut rng = rand::rngs::StdRng::seed_from_u64(2);
        let keys: std::collections::HashSet<u64> =
            (0..5000).map(|_| t.key(&t.sample(&mut rng, Split::Train))).collect();
        assert!(keys.len() > 4950, "only {} distinct of 5000", keys.len());
    }
}
