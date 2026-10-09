//! Measure the size of each maze generator's output space by sampling and
//! counting distinct canonical hashes (`maze_hash`).
//!
//!   cargo run -p mazes --release --bin maze_space -- [N_SAMPLES]
//!
//! For a uniform distribution over M items, N draws give an expected
//! N - M(1 - e^{-N/M}) duplicates; the birthday estimate M ≈ N²/(2·dups)
//! is printed when dups > 0. Ground truth for the UST generator at 9×9: the
//! 4×4 grid graph has 100,352 spanning trees (matrix-tree theorem), and in
//! every tree 16·15 − 2·15 = 210 ordered endpoint pairs have path ≥ 3 (only
//! the 15 tree edges join cells at path 2) → 21,073,920 distinct mazes.

#[path = "../maze_gen.rs"]
#[allow(dead_code)]
mod maze_gen;

use maze_gen::{generate, maze_hash, Generator, MazeRng, DEFAULT_MIN_PATH};
use std::collections::HashSet;

fn main() {
    let n: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(200_000);
    println!("samples per (generator,size) = {n}  (one stream, MazeRng::new(1))");
    println!("{:<20} {:>5} {:>10} {:>10} {:>16}", "generator", "size", "distinct", "dups", "birthday M≈");
    for generator in [Generator::Legacy, Generator::WilsonCorners, Generator::Wilson] {
        for size in [9usize, 11, 13, 15, 21] {
            let mut rng = MazeRng::new(1);
            let mut seen = HashSet::with_capacity(n);
            for _ in 0..n {
                seen.insert(maze_hash(&generate(generator, size, &mut rng, DEFAULT_MIN_PATH)));
            }
            let dups = n - seen.len();
            let est = if dups > 0 { format!("{:.3e}", (n as f64).powi(2) / (2.0 * dups as f64)) } else { "> sample²/2".into() };
            println!("{:<20} {:>5} {:>10} {:>10} {:>16}", generator.name(), size, seen.len(), dups, est);
        }
    }
    // Legacy per-seed protocol (vin_train: one maze per seed).
    for size in [9usize, 11, 13] {
        let s: HashSet<u64> = (1..=n as u64)
            .map(|sd| maze_hash(&generate(Generator::Legacy, size, &mut MazeRng::new(sd), 3)))
            .collect();
        println!("legacy per-seed (seeds 1..={n}) size {size}: {} distinct", s.len());
    }
}
