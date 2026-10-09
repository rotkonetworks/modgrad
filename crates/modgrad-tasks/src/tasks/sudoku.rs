//! Sudoku cell fill with an exact checker.
//!
//! Puzzles: a random solved grid (canonical pattern under the validity-
//! preserving symmetry group: digit relabel, row/col permutations within
//! bands/stacks, band/stack permutations, transpose), then cells are removed
//! in random order while the puzzle keeps a UNIQUE solution, up to `blanks`
//! (difficulty knob). Pools are pre-generated in parallel at construction;
//! the train/eval partition is by hash of the givens (puzzle level), so no
//! eval puzzle is ever seen in training with any query cell.
//!
//! Tokens: 81 cells, 0 = blank, 1..=9 given, 10 = the queried blank.
//! Answer: the queried cell's digit minus one (9 classes). `check` compares
//! against the unique solution.

use crate::{hash_seq, mix64, split_of, Split, Tagged, Task, TaskSpec};
use rand::{Rng, RngCore, SeedableRng, seq::SliceRandom};
use rayon::prelude::*;

#[derive(Clone, Debug)]
pub struct SudokuPuzzle {
    pub givens: [u8; 81],   // 0 = blank
    pub solution: [u8; 81],
}

#[derive(Clone, Debug)]
pub struct SudokuProblem {
    pub puzzle: std::sync::Arc<SudokuPuzzle>,
    pub query: usize,
}

pub struct SudokuTask {
    pub blanks: usize,
    train: Vec<std::sync::Arc<SudokuPuzzle>>,
    eval: Vec<std::sync::Arc<SudokuPuzzle>>,
}

/// Count solutions up to `limit` (bitmask backtracking, MRV).
pub fn count_solutions(grid: &mut [u8; 81], limit: usize) -> usize {
    fn cands(g: &[u8; 81], i: usize) -> u16 {
        let (r, c) = (i / 9, i % 9);
        let (br, bc) = (r / 3 * 3, c / 3 * 3);
        let mut used = 0u16;
        for k in 0..9 {
            used |= 1 << g[r * 9 + k];
            used |= 1 << g[k * 9 + c];
            used |= 1 << g[(br + k / 3) * 9 + bc + k % 3];
        }
        !used & 0b11_1111_1110
    }
    fn rec(g: &mut [u8; 81], limit: usize, found: &mut usize) {
        let mut best = usize::MAX;
        let mut best_c = 0u16;
        let mut best_n = 10;
        for i in 0..81 {
            if g[i] == 0 {
                let c = cands(g, i);
                let n = c.count_ones();
                if n < best_n { best = i; best_c = c; best_n = n; if n <= 1 { break; } }
            }
        }
        if best == usize::MAX { *found += 1; return; }
        let mut c = best_c;
        while c != 0 {
            let d = c.trailing_zeros() as u8;
            c &= c - 1;
            g[best] = d;
            rec(g, limit, found);
            g[best] = 0;
            if *found >= limit { return; }
        }
    }
    let mut found = 0;
    rec(grid, limit, &mut found);
    found
}

fn random_solution(rng: &mut impl Rng) -> [u8; 81] {
    let mut digits: Vec<u8> = (1..=9).collect();
    digits.shuffle(rng);
    let perm3 = |rng: &mut dyn RngCore| { let mut p = [0usize, 1, 2]; p.shuffle(rng); p };
    let bands = perm3(rng);
    let stacks = perm3(rng);
    let rows: Vec<usize> = bands.iter().flat_map(|&b| { let p = perm3(rng); p.map(|r| b * 3 + r) }).collect();
    let cols: Vec<usize> = stacks.iter().flat_map(|&s| { let p = perm3(rng); p.map(|c| s * 3 + c) }).collect();
    let transpose = rng.random_bool(0.5);
    let mut g = [0u8; 81];
    for r in 0..9 {
        for c in 0..9 {
            let (rr, cc) = (rows[r], cols[c]);
            let v = (rr * 3 + rr / 3 + cc) % 9;
            let idx = if transpose { c * 9 + r } else { r * 9 + c };
            g[idx] = digits[v];
        }
    }
    g
}

fn make_puzzle(seed: u64, blanks: usize) -> SudokuPuzzle {
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let solution = random_solution(&mut rng);
    let mut givens = solution;
    let mut order: Vec<usize> = (0..81).collect();
    order.shuffle(&mut rng);
    let mut removed = 0;
    for &i in &order {
        if removed >= blanks { break; }
        let keep = givens[i];
        givens[i] = 0;
        let mut g = givens;
        if count_solutions(&mut g, 2) == 1 { removed += 1; } else { givens[i] = keep; }
    }
    SudokuPuzzle { givens, solution }
}

impl SudokuTask {
    /// Pre-generate `n_train` / `n_eval` unique-solution puzzles. Seeds are
    /// fixed (pool content is part of the task definition, not the run).
    pub fn new(blanks: usize, n_train: usize, n_eval: usize) -> Self {
        let generate = |want: usize, split: Split, salt: u64| -> Vec<std::sync::Arc<SudokuPuzzle>> {
            let mut out = Vec::with_capacity(want);
            let mut base = 0u64;
            while out.len() < want {
                let chunk: Vec<SudokuPuzzle> = (base..base + (want as u64) * 2).into_par_iter()
                    .map(|s| make_puzzle(mix64(s ^ salt), blanks))
                    .filter(|p| split_of(puzzle_key(p)) == split)
                    .collect();
                base += want as u64 * 2;
                let mut seen: std::collections::HashSet<u64> = out.iter().map(|p: &std::sync::Arc<SudokuPuzzle>| puzzle_key(p)).collect();
                for p in chunk {
                    if out.len() < want && seen.insert(puzzle_key(&p)) { out.push(std::sync::Arc::new(p)); }
                }
            }
            out
        };
        // Eval needs ~8x more draws per accepted puzzle (1/EVAL_MOD of hash space).
        let train = generate(n_train, Split::Train, 0x5D0C_0001);
        let eval = generate(n_eval, Split::Eval, 0x5D0C_0002);
        Self { blanks, train, eval }
    }
    pub fn pool_sizes(&self) -> (usize, usize) { (self.train.len(), self.eval.len()) }
}

fn puzzle_key(p: &SudokuPuzzle) -> u64 { hash_seq(0x5D0C, p.givens.iter().map(|&d| d as u64)) }

impl Task for SudokuTask {
    type Problem = SudokuProblem;
    fn spec(&self) -> TaskSpec {
        TaskSpec { name: format!("sudoku{}", self.blanks), vocab: 11, seq_len: 81, n_classes: 9 }
    }
    fn sample(&self, rng: &mut dyn RngCore, split: Split) -> SudokuProblem {
        let pool = match split { Split::Train => &self.train, Split::Eval => &self.eval };
        let puzzle = pool[rng.random_range(0..pool.len())].clone();
        let blanks: Vec<usize> = (0..81).filter(|&i| puzzle.givens[i] == 0).collect();
        let query = blanks[rng.random_range(0..blanks.len())];
        SudokuProblem { puzzle, query }
    }
    fn encode(&self, p: &SudokuProblem) -> Vec<u32> {
        let mut t: Vec<u32> = p.puzzle.givens.iter().map(|&d| d as u32).collect();
        t[p.query] = 10;
        t
    }
    fn target(&self, p: &SudokuProblem) -> u32 { p.puzzle.solution[p.query] as u32 - 1 }
    fn check(&self, p: &SudokuProblem, answer: u32) -> f32 {
        (answer + 1 == p.puzzle.solution[p.query] as u32) as u32 as f32
    }
    fn key(&self, p: &SudokuProblem) -> u64 {
        hash_seq(puzzle_key(&p.puzzle), [p.query as u64])
    }
}

impl Tagged for SudokuTask {
    /// Number of candidates of the queried cell given only its row/col/box
    /// (1 = a naked single; higher = needs more inference).
    fn tag(&self, p: &SudokuProblem) -> u32 {
        let g = &p.puzzle.givens;
        let (r, c) = (p.query / 9, p.query % 9);
        let (br, bc) = (r / 3 * 3, c / 3 * 3);
        let mut used = 0u16;
        for k in 0..9 {
            used |= 1 << g[r * 9 + k];
            used |= 1 << g[k * 9 + c];
            used |= 1 << g[(br + k / 3) * 9 + bc + k % 3];
        }
        (!used & 0b11_1111_1110).count_ones()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn puzzles_are_unique_and_consistent() {
        let t = SudokuTask::new(45, 40, 10);
        for p in t.train.iter().chain(&t.eval) {
            let mut g = p.givens;
            assert_eq!(count_solutions(&mut g, 2), 1);
            for i in 0..81 { assert!(p.givens[i] == 0 || p.givens[i] == p.solution[i]); }
            assert!(p.givens.iter().filter(|&&d| d == 0).count() >= 30);
        }
        let tk: std::collections::HashSet<u64> = t.train.iter().map(|p| puzzle_key(p)).collect();
        assert!(t.eval.iter().all(|p| !tk.contains(&puzzle_key(p))));
    }
}
