//! Quick GPU throughput + learning check: train the small 8-region brain on
//! real maze next-move prediction (BFS-optimal labels) on ROCm, logging
//! loss / first-move accuracy / wall-clock per step. Answers two questions
//! before committing to full training: (1) real ms/step on GPU, (2) does the
//! batched-resident path actually LEARN (loss down, acc up over baseline).
//!   HSA_OVERRIDE_GFX_VERSION=11.0.0 cargo test -p modgrad-ctm --release \
//!     --features rocm --test gpu_maze_train -- --ignored --nocapture

#![cfg(feature = "rocm")]

use modgrad_ctm::graph::{RegionalConfig, RegionalWeights, RegionalWeightsTyped,
    RegionalAdamWTyped, RegionalGradientsTyped};
use modgrad_device::backend::tensor::Rocm;
use std::time::Instant;

// ── tiny deterministic RNG (no Math.random in tests) ──
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 { self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17; self.0 }
    fn below(&mut self, n: usize) -> usize { (self.next() % n as u64) as usize }
}

// Randomized-DFS maze on a size×size grid. true = open.
fn gen_maze(size: usize, rng: &mut Rng) -> Vec<bool> {
    let mut grid = vec![false; size * size];
    let mut stack = vec![(0usize, 0usize)];
    grid[0] = true;
    while let Some(&(cx, cy)) = stack.last() {
        let mut nbrs = vec![];
        let dirs: [(i32, i32); 4] = [(0, -2), (0, 2), (-2, 0), (2, 0)];
        for (dx, dy) in dirs {
            let nx = cx as i32 + dx; let ny = cy as i32 + dy;
            if nx >= 0 && ny >= 0 && (nx as usize) < size && (ny as usize) < size
                && !grid[ny as usize * size + nx as usize] {
                nbrs.push((nx as usize, ny as usize, cx as i32 + dx / 2, cy as i32 + dy / 2));
            }
        }
        if nbrs.is_empty() { stack.pop(); continue; }
        let (nx, ny, wx, wy) = nbrs[rng.below(nbrs.len())];
        grid[wy as usize * size + wx as usize] = true;
        grid[ny * size + nx] = true;
        stack.push((nx, ny));
    }
    grid
}

// BFS distance-to-goal over open cells (4-connected).
fn bfs_dist(grid: &[bool], size: usize, goal: (usize, usize)) -> Vec<u32> {
    let mut dist = vec![u32::MAX; size * size];
    let mut q = std::collections::VecDeque::new();
    dist[goal.1 * size + goal.0] = 0;
    q.push_back(goal);
    while let Some((x, y)) = q.pop_front() {
        let d = dist[y * size + x];
        let dirs: [(i32, i32); 4] = [(0, -1), (0, 1), (-1, 0), (1, 0)];
        for (dx, dy) in dirs {
            let nx = x as i32 + dx; let ny = y as i32 + dy;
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

// Optimal move 0=up 1=down 2=left 3=right (neighbor with min dist).
fn optimal_move(dist: &[u32], size: usize, cell: (usize, usize)) -> Option<usize> {
    let (x, y) = cell;
    let dirs: [(i32, i32, usize); 4] = [(0, -1, 0), (0, 1, 1), (-1, 0, 2), (1, 0, 3)];
    let mut best: Option<(u32, usize)> = None;
    for (dx, dy, mv) in dirs {
        let nx = x as i32 + dx; let ny = y as i32 + dy;
        if nx >= 0 && ny >= 0 && (nx as usize) < size && (ny as usize) < size {
            let d = dist[ny as usize * size + nx as usize];
            if d != u32::MAX && best.map_or(true, |(bd, _)| d < bd) { best = Some((d, mv)); }
        }
    }
    best.map(|(_, mv)| mv)
}

// Flat encoding: [open-flags | agent-onehot | goal-onehot], length 3·size².
fn encode(grid: &[bool], size: usize, agent: (usize, usize), goal: (usize, usize)) -> Vec<f32> {
    let n = size * size;
    let mut v = vec![0.0f32; 3 * n];
    for i in 0..n { v[i] = if grid[i] { 1.0 } else { 0.0 }; }
    v[n + agent.1 * size + agent.0] = 1.0;
    v[2 * n + goal.1 * size + goal.0] = 1.0;
    v
}

#[test]
#[ignore = "gpu throughput+learning check; run with --ignored --nocapture"]
fn gpu_small_brain_maze_learns() {
    let size = 7usize;
    let obs_dim = 3 * size * size; // 147
    let out_dims = 4usize;
    let ticks = 6usize;
    let batch = 64usize;
    let steps = 300usize;

    let mut cfg = RegionalConfig::eight_region_small(obs_dim, out_dims, ticks);
    cfg.raw_obs_dim = obs_dim;
    let w = RegionalWeights::new(cfg);
    println!("small brain params: {}  obs_dim={obs_dim}  batch={batch}", w.n_params());

    let mut typed = RegionalWeightsTyped::<Rocm>::from_untyped(&w).expect("upload to ROCm");
    let mut opt = RegionalAdamWTyped::<Rocm>::new(&typed).unwrap().with_lr(2e-3);
    let mut grads = RegionalGradientsTyped::<Rocm>::zeros(&typed).unwrap();
    let mut rng = Rng(0x1234_5678_9abc_def1);

    // Sample a fresh batch of (obs, target) from random mazes each step.
    let mut sample_batch = |rng: &mut Rng| -> (Vec<f32>, Vec<usize>) {
        let mut obs = Vec::with_capacity(batch * obs_dim);
        let mut tgts = Vec::with_capacity(batch);
        while tgts.len() < batch {
            let grid = gen_maze(size, rng);
            let goal = (size - 1, size - 1);
            if !grid[goal.1 * size + goal.0] { continue; }
            let dist = bfs_dist(&grid, size, goal);
            // pick a random reachable non-goal open cell
            let open: Vec<usize> = (0..size * size)
                .filter(|&i| grid[i] && dist[i] != u32::MAX && i != goal.1 * size + goal.0)
                .collect();
            if open.is_empty() { continue; }
            let ci = open[rng.below(open.len())];
            let cell = (ci % size, ci / size);
            if let Some(t) = optimal_move(&dist, size, cell) {
                obs.extend_from_slice(&encode(&grid, size, cell, goal));
                tgts.push(t);
            }
        }
        (obs, tgts)
    };

    let mut first_loss = 0.0f32;
    let mut warm_done = false;
    let mut t0 = Instant::now();
    let mut acc_time = 0.0f64;
    let mut timed_steps = 0usize;
    for step in 0..steps {
        let (obs, tgts) = sample_batch(&mut rng);
        grads.zero().unwrap();
        let t = Instant::now();
        let (loss, correct) = typed.regional_train_step_batched(&obs, &tgts, batch, &mut grads).unwrap();
        opt.step(&mut typed, &mut grads).unwrap();
        let dt = t.elapsed().as_secs_f64() * 1e3;
        if !warm_done { first_loss = loss; warm_done = true; t0 = Instant::now(); }
        else { acc_time += dt; timed_steps += 1; }
        if step % 25 == 0 || step == steps - 1 {
            println!("step {step:4}  loss {loss:.4}  acc {:.1}%  {dt:.0} ms",
                100.0 * correct as f32 / batch as f32);
        }
    }
    let wall = t0.elapsed().as_secs_f64();
    println!("--- {} steps in {:.1}s  =  {:.0} ms/step (mean {:.0})  first_loss {:.3} ---",
        timed_steps, wall, wall * 1e3 / timed_steps as f64, acc_time / timed_steps as f64, first_loss);
}
