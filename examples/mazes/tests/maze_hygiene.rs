//! Measurement-hygiene tests: generator validity, distinctness, the
//! contamination gate, and seed → init dependence.

#[path = "../src/maze_gen.rs"]
#[allow(dead_code)]
mod maze_gen;
#[path = "../src/hygiene.rs"]
mod hygiene;

use maze_gen::*;
use std::collections::{HashSet, VecDeque};

fn open_reachable(m: &Maze) -> usize {
    let s = m.grid_size;
    let mut seen = vec![false; s * s];
    let mut q = VecDeque::from([m.start]);
    seen[m.start.0 * s + m.start.1] = true;
    let mut n = 0;
    while let Some((r, c)) = q.pop_front() {
        n += 1;
        for (dr, dc) in [(-1i32, 0i32), (1, 0), (0, -1), (0, 1)] {
            let (nr, nc) = (r as i32 + dr, c as i32 + dc);
            if nr < 0 || nc < 0 || nr >= s as i32 || nc >= s as i32 { continue; }
            let i = nr as usize * s + nc as usize;
            if !m.grid[i] && !seen[i] { seen[i] = true; q.push_back((nr as usize, nc as usize)); }
        }
    }
    n
}

#[test]
fn wilson_mazes_are_valid_perfect_mazes() {
    for size in [9usize, 11, 15, 21] {
        let n = (size - 1) / 2;
        let mut rng = MazeRng::new(7);
        for _ in 0..300 {
            for g in [Generator::Wilson, Generator::WilsonCorners] {
                let m = generate(g, size, &mut rng, DEFAULT_MIN_PATH);
                let s = m.grid_size;
                assert_eq!(s, size);
                // border is solid wall
                for k in 0..s {
                    assert!(m.grid[k] && m.grid[(s - 1) * s + k] && m.grid[k * s] && m.grid[k * s + s - 1]);
                }
                // perfect maze: n² cells + (n²−1) carved walls are open (a tree)…
                let open = m.grid.iter().filter(|w| !**w).count();
                assert_eq!(open, 2 * n * n - 1, "not a spanning tree");
                // …and all of them are connected.
                assert_eq!(open_reachable(&m), open, "maze not connected");
                assert_ne!(m.start, m.end);
                assert!(!m.grid[m.start.0 * s + m.start.1] && !m.grid[m.end.0 * s + m.end.1]);
                assert!(m.path_length >= DEFAULT_MIN_PATH);
                assert_eq!(m.route.len(), m.path_length);
                // the BFS route walks from start to end through open cells
                let (mut r, mut c) = m.start;
                for &d in &m.route {
                    match d { DIR_UP => r -= 1, DIR_DOWN => r += 1, DIR_LEFT => c -= 1, DIR_RIGHT => c += 1, _ => panic!() }
                    assert!(!m.grid[r * s + c], "route enters a wall");
                }
                assert_eq!((r, c), m.end);
            }
        }
    }
}

#[test]
fn wilson_9x9_is_distinct_and_legacy_is_not() {
    let n = 20_000;
    let mut rng = MazeRng::new(1);
    let w: HashSet<u64> = (0..n).map(|_| maze_hash(&generate(Generator::Wilson, 9, &mut rng, 3))).collect();
    // Space is 100352 trees × 210 endpoint pairs = 21,073,920 → E[dups] ≈ 9.5.
    assert!(n - w.len() < 40, "wilson 9x9: {} dups in {n}", n - w.len());
    let mut rng = MazeRng::new(1);
    let l: HashSet<u64> = (0..n).map(|_| maze_hash(&generate(Generator::Legacy, 9, &mut rng, 3))).collect();
    assert!(l.len() <= 322, "legacy 9x9 has {} distinct (expected ≤ 322)", l.len());
}

#[test]
fn contamination_check_trips_on_overlap() {
    let train = hygiene::stream_hashes(Generator::Legacy, 9, 3, 42, 5_000);
    // The old protocol at 9×9 is fully contaminated.
    let raw = hygiene::build_raw_eval(Generator::Legacy, 9, 3, 200, 0xE7A1_5EED, &train);
    assert_eq!(raw.overlap, raw.mazes.len());
    // A clean legacy 9×9 set is impossible…
    assert!(hygiene::build_clean_eval(Generator::Legacy, 9, 3, 200, 0xE7A1_5EED, &train).is_err());
    // …a clean Wilson set is built with zero overlap.
    let clean = hygiene::build_clean_eval(Generator::Wilson, 9, 3, 500, 0xE7A1_5EED, &train).unwrap();
    assert_eq!(clean.overlap, 0);
    // A deliberately overlapping set: half of it copied from training.
    let wtrain_mazes: Vec<Maze> = {
        let mut r = MazeRng::new(5);
        (0..1000).map(|_| generate(Generator::Wilson, 9, &mut r, 3)).collect()
    };
    let wtrain = hygiene::hashes_of(&wtrain_mazes);
    let mut mixed = clean.mazes[..50].to_vec();
    mixed.extend_from_slice(&wtrain_mazes[..50]);
    let set = hygiene::bank_eval(mixed, "mixed", &wtrain);
    assert_eq!(set.overlap, 50);
    // Clean Wilson set vs that training set: disjoint by construction.
    let clean2 = hygiene::build_clean_eval(Generator::Wilson, 9, 3, 500, 0xE7A1_5EED, &wtrain).unwrap();
    assert!(clean2.hashes().is_disjoint(&wtrain));
    // The training stream refuses eval mazes.
    let mut ts = hygiene::TrainStream::new(Generator::Legacy, 9, 3, 1, hygiene::hashes_of(&raw.mazes));
    for _ in 0..2000 { assert!(!raw.hashes().contains(&maze_hash(&ts.next_maze()))); }
    assert!(ts.skipped > 0);
}

#[test]
fn maze_hash_distinguishes_endpoints() {
    let m = generate(Generator::WilsonCorners, 9, &mut MazeRng::new(3), 3);
    let mut m2 = m.clone();
    m2.end = (1, 7);
    assert_ne!(maze_hash(&m), maze_hash(&m2));
    assert_eq!(maze_hash(&m), maze_hash(&m.clone()));
}

#[test]
fn seed_changes_regional_init() {
    use modgrad_ctm::graph::{RegionalConfig, RegionalInit, RegionalWeights};
    let cfg = RegionalConfig::eight_region_small(64, 100, 4);
    let v = |i: RegionalInit| serde_json::to_value(RegionalWeights::new_with_init(cfg.clone(), i)).unwrap();
    let legacy = v(RegionalInit::Legacy);
    assert_eq!(legacy, serde_json::to_value(RegionalWeights::new(cfg.clone())).unwrap(),
        "Legacy must be byte-identical to RegionalWeights::new");
    for (a, b) in [(RegionalInit::Symmetric(1), RegionalInit::Symmetric(2)),
                   (RegionalInit::Decorrelated(1), RegionalInit::Decorrelated(2))] {
        let (wa, wb) = (v(a), v(b));
        assert_eq!(wa, v(a), "init must be deterministic per seed");
        for field in ["output_proj", "obs_proj", "global_sync_left", "regions", "connection_synapses"] {
            assert_ne!(wa[field], wb[field], "{field} does not depend on the seed ({a:?})");
        }
        assert_ne!(wa["output_proj"], legacy["output_proj"]);
    }
    // Symmetric keeps identically-configured regions as clones; Decorrelated
    // breaks them.
    let names = &cfg.region_names;
    let pair = (0..cfg.regions.len()).flat_map(|i| (i + 1..cfg.regions.len()).map(move |j| (i, j)))
        .find(|&(i, j)| format!("{:?}", cfg.regions[i]) == format!("{:?}", cfg.regions[j]));
    let (i, j) = pair.expect("config has identically-configured regions");
    let s = v(RegionalInit::Symmetric(9));
    assert_eq!(s["regions"][i], s["regions"][j], "symmetric: {} vs {}", names[i], names[j]);
    let d = v(RegionalInit::Decorrelated(9));
    assert_ne!(d["regions"][i], d["regions"][j]);
}
