//! Arm-1 (task #56) — the EVAL INSTRUMENT, built and validated before any model.
//!
//! The whole experiment ("does adaptive test-time compute buy maze size/OOD
//! generalization") is scored by one thing: given a model's predicted
//! distance-to-goal field, does GREEDY ROLLOUT (argmax over the lowest-distance
//! open neighbour) reach the goal? This file builds that scorer and *validates
//! it against ground truth* so a metric bug can't silently poison the study:
//!   - fed the TRUE BFS field  → solve-rate must be ~100% (no local minima).
//!   - fed a RANDOM field       → solve-rate must be ~0%.
//!   - fed TRUE + noise         → degrades smoothly between the two.
//!
//! Size-agnostic by construction (operates on any H×W), so the same scorer runs
//! the in-dist (15×15) and OOD (21/31/45/61) evals unchanged.
//!
//! Run: `cargo test -p modgrad-ctm --test maze_reach_eval -- --nocapture`

// ── deterministic maze source (xorshift + randomized-DFS, true = open) ───────
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
}

fn gen_maze(size: usize, rng: &mut Rng) -> Vec<bool> {
    let mut grid = vec![false; size * size];
    let mut stack = vec![(0usize, 0usize)];
    grid[0] = true;
    while let Some(&(x, y)) = stack.last() {
        let mut dirs = [0usize, 1, 2, 3];
        for i in (1..4).rev() {
            dirs.swap(i, rng.below(i + 1));
        }
        let mut advanced = false;
        for &d in &dirs {
            let (dx, dy): (isize, isize) = match d {
                0 => (0, -1),
                1 => (0, 1),
                2 => (-1, 0),
                _ => (1, 0),
            };
            let nx = x as isize + dx * 2;
            let ny = y as isize + dy * 2;
            if nx >= 0 && ny >= 0 && (nx as usize) < size && (ny as usize) < size
                && !grid[ny as usize * size + nx as usize]
            {
                grid[(y as isize + dy) as usize * size + (x as isize + dx) as usize] = true;
                grid[ny as usize * size + nx as usize] = true;
                stack.push((nx as usize, ny as usize));
                advanced = true;
                break;
            }
        }
        if !advanced {
            stack.pop();
        }
    }
    grid
}

// BFS distance over open cells (4-connected) from a source. MAX = unreachable.
fn bfs_dist(grid: &[bool], size: usize, src: (usize, usize)) -> Vec<u32> {
    let mut dist = vec![u32::MAX; size * size];
    let mut q = std::collections::VecDeque::new();
    dist[src.1 * size + src.0] = 0;
    q.push_back(src);
    while let Some((x, y)) = q.pop_front() {
        let d = dist[y * size + x];
        for (dx, dy) in [(0isize, -1isize), (0, 1), (-1, 0), (1, 0)] {
            let nx = x as isize + dx;
            let ny = y as isize + dy;
            if nx >= 0 && ny >= 0 && (nx as usize) < size && (ny as usize) < size {
                let (nx, ny) = (nx as usize, ny as usize);
                if grid[ny * size + nx] && dist[ny * size + nx] == u32::MAX {
                    dist[ny * size + nx] = d + 1;
                    q.push_back((nx, ny));
                }
            }
        }
    }
    dist
}

/// A maze instance with a guaranteed start→goal path (goal = farthest reachable
/// open cell from start, so the task is nontrivial).
struct Maze {
    grid: Vec<bool>,
    size: usize,
    start: (usize, usize),
    goal: (usize, usize),
    opt_len: u32, // true shortest path length start→goal
}

fn make_maze(size: usize, rng: &mut Rng) -> Maze {
    let grid = gen_maze(size, rng);
    let start = (0usize, 0usize); // always carved open
    let from_start = bfs_dist(&grid, size, start);
    // goal = a RANDOM reachable open cell at least `min_len` away (varied,
    // moderate-length paths — not the brutal always-farthest choice, which
    // makes greedy rollout near-binary). Fall back to farthest if none qualify.
    let min_len = (size as u32).max(4);
    let cands: Vec<usize> = (0..size * size)
        .filter(|&i| from_start[i] != u32::MAX && from_start[i] >= min_len)
        .collect();
    let (goal, opt_len) = if cands.is_empty() {
        let (mut g, mut b) = (0usize, 0u32);
        for i in 0..size * size {
            if from_start[i] != u32::MAX && from_start[i] > b {
                b = from_start[i];
                g = i;
            }
        }
        ((g % size, g / size), b)
    } else {
        let i = cands[rng.below(cands.len())];
        ((i % size, i / size), from_start[i])
    };
    Maze { grid, size, start, goal, opt_len }
}

/// Graded field-quality metric: over every reachable open non-goal cell, does
/// the predicted field's argmin-neighbour actually move CLOSER to the goal
/// (true dist − 1)? Dense, deterministic, size-agnostic. true→100%,
/// random→chance, noisy→smoothly between. The workhorse for the OOD slope.
fn greedy_step_acc(pred: &[f32], m: &Maze) -> f32 {
    let size = m.size;
    let dg = bfs_dist(&m.grid, size, m.goal); // true distance-to-goal
    let (mut correct, mut total) = (0usize, 0usize);
    for y in 0..size {
        for x in 0..size {
            let c = y * size + x;
            if !m.grid[c] || dg[c] == u32::MAX || (x, y) == m.goal {
                continue;
            }
            let mut best: Option<((usize, usize), f32)> = None;
            for (dx, dy) in [(0isize, -1isize), (0, 1), (-1, 0), (1, 0)] {
                let nx = x as isize + dx;
                let ny = y as isize + dy;
                if nx >= 0 && ny >= 0 && (nx as usize) < size && (ny as usize) < size {
                    let (nx, ny) = (nx as usize, ny as usize);
                    if m.grid[ny * size + nx] {
                        let p = pred[ny * size + nx];
                        if best.map_or(true, |(_, bp)| p < bp) {
                            best = Some(((nx, ny), p));
                        }
                    }
                }
            }
            if let Some((nb, _)) = best {
                if dg[nb.1 * size + nb.0] + 1 == dg[c] {
                    correct += 1;
                }
            }
            total += 1;
        }
    }
    if total == 0 { 0.0 } else { correct as f32 / total as f32 }
}

/// Greedy rollout on a predicted distance-to-goal field (LOWER = closer). From
/// `start`, step to the open neighbour with the smallest predicted distance;
/// succeed on reaching `goal`; fail on a wall/revisit (loop) or on exceeding
/// 2× the optimal path length. Returns `true` iff solved.
fn greedy_solves(pred: &[f32], m: &Maze) -> bool {
    let size = m.size;
    let mut cur = m.start;
    let mut seen = vec![false; size * size];
    let budget = (2 * m.opt_len.max(1)) as usize;
    for _ in 0..=budget {
        if cur == m.goal {
            return true;
        }
        if seen[cur.1 * size + cur.0] {
            return false; // loop
        }
        seen[cur.1 * size + cur.0] = true;
        // pick open neighbour minimising predicted distance.
        let mut best: Option<((usize, usize), f32)> = None;
        for (dx, dy) in [(0isize, -1isize), (0, 1), (-1, 0), (1, 0)] {
            let nx = cur.0 as isize + dx;
            let ny = cur.1 as isize + dy;
            if nx >= 0 && ny >= 0 && (nx as usize) < size && (ny as usize) < size {
                let (nx, ny) = (nx as usize, ny as usize);
                if m.grid[ny * size + nx] {
                    let p = pred[ny * size + nx];
                    if best.map_or(true, |(_, bp)| p < bp) {
                        best = Some(((nx, ny), p));
                    }
                }
            }
        }
        match best {
            Some((nb, _)) => cur = nb,
            None => return false, // boxed in
        }
    }
    false
}

/// Solve-rate over `n` fresh mazes at a given size, using `field` to produce the
/// predicted distance-to-goal grid for each maze.
fn solve_rate(size: usize, n: usize, seed: u64, field: impl Fn(&Maze, &mut Rng) -> Vec<f32>) -> (f32, f32) {
    let mut rng = Rng(seed);
    let mut solved = 0usize;
    let mut acc_sum = 0.0f32;
    for _ in 0..n {
        let m = make_maze(size, &mut rng);
        let pred = field(&m, &mut rng);
        if greedy_solves(&pred, &m) {
            solved += 1;
        }
        acc_sum += greedy_step_acc(&pred, &m);
    }
    (solved as f32 / n as f32, acc_sum / n as f32)
}

#[test]
fn reach_scaling_across_sizes() {
    // The path length ≈ the number of iterations a LOCAL solver needs (signal
    // moves ~1 cell/iter). This is the empirical "how must K scale" curve — the
    // honest answer to "how massive is a 2× / 4× size jump?".
    println!("\n=== how K must scale: mean optimal path length by maze size ===");
    println!("{:<10} {:>10} {:>12} {:>14}", "size", "cells", "mean path", "×path vs 15");
    let mut base = 0.0f32;
    for &size in &[11usize, 15, 21, 23, 31, 45, 61] {
        let mut rng = Rng(0x5EED_1234);
        let n = 400;
        let mut sum = 0u64;
        for _ in 0..n {
            sum += make_maze(size, &mut rng).opt_len as u64;
        }
        let mean = sum as f32 / n as f32;
        if size == 15 {
            base = mean;
        }
        let rel = if base > 0.0 { mean / base } else { 1.0 };
        println!("{:<10} {:>10} {:>12.1} {:>13.2}x", format!("{size}x{size}"), size * size, mean, rel);
    }
    println!("(a local solver needs ~path-length iterations to propagate the goal signal)\n");
}

// true BFS distance-to-goal as the predicted field (walls → large sentinel).
fn true_field(m: &Maze) -> Vec<f32> {
    let d = bfs_dist(&m.grid, m.size, m.goal);
    d.iter().map(|&x| if x == u32::MAX { 1e9 } else { x as f32 }).collect()
}

#[test]
fn eval_instrument_is_correct() {
    let n = 500;
    let size = 15;

    // 1. TRUE field must solve ~100% (greedy on a true potential has no local minima).
    let (s_true, a_true) = solve_rate(size, n, 0xA11CE, |m, _| true_field(m));

    // 2. RANDOM field must solve ~0%.
    let (s_rand, a_rand) = solve_rate(size, n, 0xA11CE, |m, rng| {
        (0..m.size * m.size).map(|_| rng.unit()).collect()
    });

    // 3. TRUE + noise must degrade between the two (monotone sanity, and the
    //    step-accuracy metric must be GRADED where solve-rate saturates).
    let noisy = |scale: f32| move |m: &Maze, rng: &mut Rng| {
        let t = true_field(m);
        t.iter().map(|&x| x + (rng.unit() - 0.5) * 2.0 * scale).collect::<Vec<f32>>()
    };
    let (s_n1, a_n1) = solve_rate(size, n, 0xA11CE, noisy(1.0));
    let (s_n4, a_n4) = solve_rate(size, n, 0xA11CE, noisy(4.0));

    // report the mean optimal path length so we know the task is nontrivial.
    let mut rng = Rng(0xA11CE);
    let mut opt_sum = 0u64;
    for _ in 0..n {
        opt_sum += make_maze(size, &mut rng).opt_len as u64;
    }
    let opt_mean = opt_sum as f32 / n as f32;

    println!("\n=== MAZE REACH EVAL — instrument validation ({size}x{size}, n={n}) ===");
    println!("mean optimal path length: {opt_mean:.1} steps");
    println!("{:<16} {:>10} {:>12}", "field", "solve%", "step-acc%");
    println!("{:<16} {:>9.1} {:>11.1}", "TRUE", s_true * 100.0, a_true * 100.0);
    println!("{:<16} {:>9.1} {:>11.1}", "TRUE+noise1", s_n1 * 100.0, a_n1 * 100.0);
    println!("{:<16} {:>9.1} {:>11.1}", "TRUE+noise4", s_n4 * 100.0, a_n4 * 100.0);
    println!("{:<16} {:>9.1} {:>11.1}", "RANDOM", s_rand * 100.0, a_rand * 100.0);
    println!("=====================================================\n");

    // the instrument is trustworthy only if it separates ground truth from noise
    // AND the step-acc metric stays graded where solve-rate goes binary.
    assert!(s_true > 0.99, "true field must solve ~all: {s_true}");
    assert!(a_true > 0.999, "true field step-acc must be ~perfect: {a_true}");
    assert!(s_rand < 0.05, "random field must solve ~none: {s_rand}");
    assert!(a_n1 > a_n4 && a_n4 > a_rand, "step-acc must degrade monotonically & stay graded");
    assert!(opt_mean > 4.0, "task should be nontrivial");
}
