//! Evaluation hygiene: every held-out set is built hash-disjoint from the
//! training stream, and the disjointness is checked (and reported) before any
//! training happens.
//!
//! Why this exists: the legacy DFS generator can emit only 322 distinct 9×9
//! mazes, so the old fixed "held-out" set (`MazeRng(0xE7A1_5EED)`) was 100%
//! contained in every 9×9 training run. Every number produced here states the
//! generator, size and train∩eval overlap so that can't happen silently again.
//!
//! Included by `main.rs` as `mod hygiene;` and by bins via `#[path]`; it only
//! needs a sibling `maze_gen` module at the crate root.

#![allow(dead_code)]

use std::collections::HashSet;

use crate::maze_gen::{generate, maze_hash, Generator, Maze, MazeRng};

/// Process-wide measurement settings (set once in `main`, read by the
/// training/eval paths — same OnceLock pattern as the render toggles).
#[derive(Clone, Debug)]
pub struct MeasureCfg {
    /// Generator for the online training stream.
    pub generator: Generator,
    /// Generator for the held-out set (defaults to `generator`).
    pub eval_gen: Generator,
    /// Minimum start→goal path length for `Generator::Wilson`.
    pub min_path: usize,
    /// Reproduce an old contaminated eval instead of refusing to run. The
    /// overlap is still counted and printed.
    pub allow_contaminated: bool,
    /// Eval seed domain (the historical constant, now applied to whichever
    /// eval generator is selected).
    pub eval_seed: u64,
    /// Weight-init policy for the trained model.
    pub init: InitChoice,
}

/// `--init`: how the run seed reaches weight initialisation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InitChoice {
    /// Historical seed-independent init (reproduces old results).
    Legacy,
    /// Seed-dependent; identically-shaped regions stay clones (default).
    Symmetric,
    /// Seed-dependent; every region/connection distinct.
    Decorrelated,
}

impl InitChoice {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "legacy" => Some(Self::Legacy),
            "symmetric" | "seeded" => Some(Self::Symmetric),
            "decorrelated" => Some(Self::Decorrelated),
            _ => None,
        }
    }
}

impl Default for MeasureCfg {
    fn default() -> Self {
        Self {
            generator: Generator::Wilson,
            eval_gen: Generator::Wilson,
            min_path: crate::maze_gen::DEFAULT_MIN_PATH,
            allow_contaminated: false,
            eval_seed: 0xE7A1_5EED,
            init: InitChoice::Symmetric,
        }
    }
}

static MEASURE: std::sync::OnceLock<MeasureCfg> = std::sync::OnceLock::new();

pub fn set_measure_cfg(cfg: MeasureCfg) {
    let _ = MEASURE.set(cfg);
}

pub fn measure_cfg() -> MeasureCfg {
    MEASURE.get().cloned().unwrap_or_default()
}

/// The online training stream: a generator + its own RNG, refusing (and
/// counting) any maze whose hash belongs to the held-out set. The RNG is the
/// one the old code used (`MazeRng::new(seed)`), so with
/// `Generator::Legacy` and no collisions the stream is bit-identical to the
/// historical one.
pub struct TrainStream {
    pub generator: Generator,
    pub size: usize,
    pub min_path: usize,
    rng: MazeRng,
    exclude: HashSet<u64>,
    /// Training draws rejected because they were in the eval set.
    pub skipped: usize,
    pub drawn: usize,
}

impl TrainStream {
    pub fn new(generator: Generator, size: usize, min_path: usize, seed: u64, exclude: HashSet<u64>) -> Self {
        Self { generator, size, min_path, rng: MazeRng::new(seed), exclude, skipped: 0, drawn: 0 }
    }

    pub fn next_maze(&mut self) -> Maze {
        loop {
            let m = generate(self.generator, self.size, &mut self.rng, self.min_path);
            self.drawn += 1;
            if self.exclude.contains(&maze_hash(&m)) {
                self.skipped += 1;
                assert!(self.skipped < 1_000_000,
                    "TrainStream: eval set covers the generator's space ({} {}x{})",
                    self.generator.name(), self.size, self.size);
                continue;
            }
            return m;
        }
    }

    /// The stream's RNG, for the non-maze draws the old loop interleaved on
    /// the same generator (bank index, navigator offset) — kept shared so old
    /// data orders reproduce.
    pub fn rng(&mut self) -> &mut MazeRng { &mut self.rng }
}

/// Replay the first `n_draws` mazes of a training stream (same RNG the
/// trainer uses) and return their hashes.
pub fn stream_hashes(generator: Generator, size: usize, min_path: usize, seed: u64, n_draws: usize) -> HashSet<u64> {
    let mut rng = MazeRng::new(seed);
    (0..n_draws).map(|_| maze_hash(&generate(generator, size, &mut rng, min_path))).collect()
}

/// Hashes of the legacy per-seed streams used by `vin_train`
/// (`MazeRng::new(s)`, one maze per seed, s in `seeds`).
pub fn per_seed_hashes(generator: Generator, size: usize, min_path: usize, seeds: std::ops::Range<u64>) -> HashSet<u64> {
    seeds.map(|s| maze_hash(&generate(generator, size, &mut MazeRng::new(s), min_path))).collect()
}

pub fn hashes_of(mazes: &[Maze]) -> HashSet<u64> {
    mazes.iter().map(maze_hash).collect()
}

/// A held-out set plus the provenance every report line must carry.
pub struct EvalSet {
    pub mazes: Vec<Maze>,
    pub source: String,
    pub size: usize,
    pub seed: u64,
    /// Exact train∩eval overlap, recomputed after construction.
    pub overlap: usize,
    /// Number of distinct training hashes the set was checked against.
    pub n_train_hashes: usize,
    /// Candidates rejected during construction because they were training
    /// mazes (or duplicates within the eval set).
    pub rejected: usize,
}

impl EvalSet {
    pub fn hashes(&self) -> HashSet<u64> { hashes_of(&self.mazes) }

    pub fn report_line(&self) -> String {
        format!(
            "[eval-hygiene] generator={} size={} n={} eval_seed={:#x} train∩eval overlap={} \
             (vs {} training hashes; {} candidates rejected while building)",
            self.source, self.size, self.mazes.len(), self.seed, self.overlap,
            self.n_train_hashes, self.rejected,
        )
    }
}

/// Build `n` distinct held-out mazes from `MazeRng::new(eval_seed)` that are
/// NOT in `train`. Errors if the generator's space at this size can't supply
/// them (e.g. legacy 9×9, whose 322 mazes are all in any training stream).
pub fn build_clean_eval(
    generator: Generator, size: usize, min_path: usize, n: usize, eval_seed: u64,
    train: &HashSet<u64>,
) -> Result<EvalSet, String> {
    let mut rng = MazeRng::new(eval_seed);
    let mut seen = HashSet::new();
    let mut mazes = Vec::with_capacity(n);
    let mut rejected = 0usize;
    let max_attempts = 200 * n + 10_000;
    let mut attempts = 0usize;
    while mazes.len() < n {
        attempts += 1;
        if attempts > max_attempts {
            return Err(format!(
                "cannot build {n} clean held-out mazes with generator={} size={size}: only {} \
                 found after {attempts} draws ({rejected} rejected as training/duplicate). \
                 The generator's space at this size is (nearly) covered by training.",
                generator.name(), mazes.len()));
        }
        let m = generate(generator, size, &mut rng, min_path);
        if m.path_length < 3 { continue; }
        let h = maze_hash(&m);
        if train.contains(&h) || !seen.insert(h) { rejected += 1; continue; }
        mazes.push(m);
    }
    let overlap = mazes.iter().filter(|m| train.contains(&maze_hash(m))).count();
    Ok(EvalSet {
        mazes, source: generator.name().to_string(), size: size | 1, seed: eval_seed,
        overlap, n_train_hashes: train.len(), rejected,
    })
}

/// The OLD eval protocol, reproduced exactly: `n` draws from
/// `MazeRng::new(eval_seed)`, keep those with path ≥ 3, no exclusion, no
/// dedupe. Only for reproducing historical (contaminated) numbers; the
/// overlap is still measured.
pub fn build_raw_eval(
    generator: Generator, size: usize, min_path: usize, n: usize, eval_seed: u64,
    train: &HashSet<u64>,
) -> EvalSet {
    let mut rng = MazeRng::new(eval_seed);
    let mazes: Vec<Maze> = (0..n)
        .map(|_| generate(generator, size, &mut rng, min_path))
        .filter(|m| m.path_length >= 3)
        .collect();
    let overlap = mazes.iter().filter(|m| train.contains(&maze_hash(m))).count();
    EvalSet {
        mazes, source: format!("{}(RAW,contaminated-protocol)", generator.name()),
        size: size | 1, seed: eval_seed, overlap, n_train_hashes: train.len(), rejected: 0,
    }
}

/// Wrap a loaded bank as an eval set and measure its overlap with `train`.
pub fn bank_eval(mazes: Vec<Maze>, path: &str, train: &HashSet<u64>) -> EvalSet {
    let size = mazes.first().map(|m| m.grid_size).unwrap_or(0);
    let overlap = mazes.iter().filter(|m| train.contains(&maze_hash(m))).count();
    EvalSet {
        mazes, source: format!("bank:{path}"), size, seed: 0, overlap,
        n_train_hashes: train.len(), rejected: 0,
    }
}

/// Startup gate: print the report line; exit(2) if contaminated unless the
/// caller explicitly asked to reproduce a contaminated protocol.
pub fn enforce(set: &EvalSet, allow_contaminated: bool) {
    eprintln!("{}", set.report_line());
    if set.overlap > 0 {
        if allow_contaminated {
            eprintln!("[eval-hygiene] WARNING: {} / {} eval mazes are TRAINING mazes \
                       (--allow-contaminated). Numbers below are NOT held-out.",
                      set.overlap, set.mazes.len());
        } else {
            eprintln!("[eval-hygiene] FATAL: eval set is contaminated ({} / {} mazes are in the \
                       training stream). Refusing to run. Pass --allow-contaminated only to \
                       reproduce an old number.", set.overlap, set.mazes.len());
            std::process::exit(2);
        }
    }
}

/// 95% Wilson score interval for k successes in n trials, as (lo, hi).
pub fn wilson_ci(k: usize, n: usize) -> (f64, f64) {
    if n == 0 { return (0.0, 1.0); }
    let z = 1.959_963_984_540_054f64;
    let n_f = n as f64;
    let p = k as f64 / n_f;
    let denom = 1.0 + z * z / n_f;
    let centre = (p + z * z / (2.0 * n_f)) / denom;
    let half = z * ((p * (1.0 - p) / n_f) + z * z / (4.0 * n_f * n_f)).sqrt() / denom;
    ((centre - half).max(0.0), (centre + half).min(1.0))
}

/// "k/n (p% [lo–hi])" with a 95% Wilson interval.
pub fn fmt_rate(k: usize, n: usize) -> String {
    let (lo, hi) = wilson_ci(k, n);
    format!("{k}/{n} ({:.1}% [{:.1}–{:.1}])",
        100.0 * k as f64 / n.max(1) as f64, 100.0 * lo, 100.0 * hi)
}
