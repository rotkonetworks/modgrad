//! Export the S2 spatial-CTM maze demo (/demos/maze) and measure it on exactly the mazes
//! the page offers, with the code the page runs (`conv_maze::ConvMaze::forward`, compiled
//! natively here and to wasm32 for the page).
//!
//!   cargo run --release -p modgrad-wasm --example maze_demo_export -- CKPT.ckpt.json OUT_DIR [THREADS] [TAG]
//!
//! With TAG (e.g. `seed0`) the weights and results are `s2_<TAG>.bin` / `results_<TAG>.json`,
//! so several checkpoints can share one OUT_DIR (the mazes are the same for all).
//!
//! The mazes are `maze_spatial`'s own eval sets, regenerated with its seeds and exclusions
//! (examples/maze_spatial.rs `eval_specs` / `data`): 11s (1,000 mazes, 5×5 cells, distance
//! 4–16, disjoint from the 10,000 training mazes), 17a (1,000), 25a and 33a (300 each, any
//! distance ≥ 4). None was trained on. Every maze is run for `TICKS` ticks; the answer for
//! a budget T is the route walked on the most certain of the first T ticks (the forward is
//! causal in ticks, so one run gives every budget), as in `maze_spatial`.
//!
//! Writes to OUT_DIR:
//! * `s2[_TAG].bin` the weights (`pack_conv_ckpt`, bit-identical to the checkpoint);
//! * `mazes.bin`   the sets: "MZS1", u32 n_sets; per set: u8 name_len, name, u16 side,
//!                 u16 count, then per maze u8 sy, sx, gy, gx and side² bits (row-major,
//!                 LSB first) of open pixels;
//! * `results[_TAG].json` walk-solve per set and budget, and per maze the 160-tick verdict and
//!                 most-certain tick (the page checks its own run against these).

use modgrad_compute::neuron::SimpleRng;
use modgrad_ctm::maze::{bfs_route, gen_set, Maze, DX, DY, WAIT};
use modgrad_wasm::conv_maze::{pack_conv_ckpt, ConvMaze};
use serde_json::json;
use std::collections::{BTreeMap, HashSet};

const TICKS: usize = 160;
const BUDGETS: [usize; 9] = [20, 40, 44, 68, 80, 100, 120, 132, 160];
/// The sets the page offers (a subset of `eval_specs`, which must still be generated in
/// full order for the exclusions to match).
const SHIPPED: [&str; 4] = ["11s", "17a", "25a", "33a"];

fn eval_specs() -> Vec<(String, usize, usize, u64)> {
    let mut v = vec![("11s".to_string(), 5, 16, 0x7E57_0002u64), ("17s".to_string(), 8, 16, 0x00D0_0003)];
    for (i, &k) in [6usize, 7, 10].iter().enumerate() {
        v.push((format!("{}s", 2 * k + 1), k, 16, 0xE7A1_5E70 + i as u64));
    }
    for (i, &k) in [8usize, 12, 16, 20, 24].iter().enumerate() {
        v.push((format!("{}a", 2 * k + 1), k, 100_000, 0xA11D_0000 + i as u64));
    }
    v
}

/// `maze_spatial::data`'s eval sets (n_test = 1000), up to the last shipped one.
fn sets() -> Vec<(String, Vec<Maze>)> {
    let v1 = gen_set(10_000, 5, 4, 16, 0x7EA1_0001, &HashSet::new());
    let mut ex: BTreeMap<usize, HashSet<u64>> = BTreeMap::new();
    ex.insert(5, v1.iter().map(|m| m.grid_hash()).collect());
    let mut out = Vec::new();
    for (name, k, dmax, seed) in eval_specs() {
        if k > 16 {
            break;
        }
        let excl = if name == "17s" { HashSet::new() } else { ex.get(&k).cloned().unwrap_or_default() };
        let n = if k >= 12 { 300 } else { 1000 };
        let set = gen_set(n, k, 4, dmax, seed, &excl);
        ex.entry(k).or_default().extend(set.iter().map(|m| m.grid_hash()));
        out.push((name, set));
    }
    let _ = SimpleRng::new(0); // (the generator's rng type, for the reader)
    out
}

/// `maze_spatial::path_mask`: the BFS path's pixels (cells and the gaps between them).
fn path_mask(m: &Maze) -> Vec<u8> {
    let s = m.side();
    let mut mask = vec![0u8; s * s];
    let mut c = m.start;
    mask[(2 * c.0 + 1) * s + 2 * c.1 + 1] = 1;
    for &mv in bfs_route(m, 100_000).iter().take_while(|&&x| x != WAIT) {
        let (gy, gx) = ((2 * c.0 + 1) as i64 + DY[mv as usize], (2 * c.1 + 1) as i64 + DX[mv as usize]);
        mask[gy as usize * s + gx as usize] = 1;
        c = m.can_move(c, mv as usize).unwrap();
        mask[(2 * c.0 + 1) * s + 2 * c.1 + 1] = 1;
    }
    mask
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let ckpt = a.get(1).expect("CKPT.ckpt.json");
    let out = std::path::PathBuf::from(a.get(2).expect("OUT_DIR"));
    let threads: usize = a.get(3).and_then(|t| t.parse().ok()).unwrap_or(4);
    let tag = a.get(4).map(|t| format!("_{t}")).unwrap_or_default();
    std::fs::create_dir_all(&out).unwrap();
    let json_s = std::fs::read_to_string(ckpt).unwrap();
    let bin = pack_conv_ckpt(&json_s).unwrap();
    std::fs::write(out.join(format!("s2{tag}.bin")), &bin).unwrap();
    let model = ConvMaze::from_bytes(&bin).unwrap();
    assert_eq!(model.store.data, ConvMaze::from_ckpt_json(&json_s).unwrap().store.data);

    let all = sets();
    let mut mz = Vec::new();
    mz.extend_from_slice(b"MZS1");
    let shipped: Vec<&(String, Vec<Maze>)> = SHIPPED.iter().map(|n| all.iter().find(|(x, _)| x == n).unwrap()).collect();
    mz.extend_from_slice(&(shipped.len() as u32).to_le_bytes());
    let mut res_sets = serde_json::Map::new();
    for (name, set) in &shipped {
        let side = set[0].side();
        mz.push(name.len() as u8);
        mz.extend_from_slice(name.as_bytes());
        mz.extend_from_slice(&(side as u16).to_le_bytes());
        mz.extend_from_slice(&(set.len() as u16).to_le_bytes());
        for m in set.iter() {
            mz.extend_from_slice(&[m.start.0 as u8, m.start.1 as u8, m.goal.0 as u8, m.goal.1 as u8]);
            let mut bits = vec![0u8; (side * side).div_ceil(8)];
            for (i, &o) in m.open.iter().enumerate() {
                if o {
                    bits[i / 8] |= 1 << (i % 8);
                }
            }
            mz.extend_from_slice(&bits);
        }

        // run every maze, `threads` at a time
        let t0 = std::time::Instant::now();
        let per: Vec<(Vec<bool>, Vec<f32>, Vec<bool>)> = std::thread::scope(|s| {
            let chunk = set.len().div_ceil(threads);
            let hs: Vec<_> = set
                .chunks(chunk)
                .map(|c| {
                    let model = &model;
                    s.spawn(move || {
                        c.iter()
                            .map(|m| {
                                let open: Vec<u8> = m.open.iter().map(|&b| b as u8).collect();
                                let o = model.forward(m.side(), &open, m.start, m.goal, TICKS).unwrap();
                                // mask-exact per tick (maze_spatial's secondary metric)
                                let mask = path_mask(m);
                                let n = mask.len();
                                let exact = (0..TICKS)
                                    .map(|t| o.p_path[t * n..(t + 1) * n].iter().zip(&mask).all(|(q, &y)| (*q > 0.5) == (y == 1)))
                                    .collect();
                                (o.solved, o.entropy, exact)
                            })
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
        });
        let secs = t0.elapsed().as_secs_f64();
        // budget T: most certain of the first T ticks (first minimum), its verdict
        let best = |ent: &[f32], t: usize| -> usize {
            let mut b = 0;
            for i in 1..t {
                if ent[i] < ent[b] {
                    b = i;
                }
            }
            b
        };
        let mut budgets = serde_json::Map::new();
        let mut exacts = serde_json::Map::new();
        for &t in &BUDGETS {
            let solved = per.iter().filter(|(s, e, _)| s[best(e, t)]).count();
            budgets.insert(t.to_string(), json!(solved as f64 / set.len() as f64));
            let exact = per.iter().filter(|(_, e, x)| x[best(e, t)]).count();
            exacts.insert(t.to_string(), json!(exact as f64 / set.len() as f64));
        }
        let mazes: Vec<_> = per.iter().map(|(s, e, _)| { let b = best(e, TICKS); json!([s[b] as u8, b]) }).collect();
        eprintln!("{name}: side {side}, {} mazes, solve@160 {}, {:.1}s ({:.0} ms a maze on {threads} threads)",
            set.len(), budgets["160"], secs, 1000.0 * secs * threads as f64 / set.len() as f64);
        res_sets.insert(name.clone(), json!({
            "side": side, "cells": set[0].k, "n": set.len(), "solve": budgets, "exact": exacts,
            "mazes_solved_and_tick_at_160": mazes, "secs": secs, "threads": threads,
        }));
    }
    std::fs::write(out.join("mazes.bin"), &mz).unwrap();
    let res = json!({
        "model": { "checkpoint": std::path::Path::new(ckpt).file_name().unwrap().to_string_lossy(), "name": model.name,
                   "params": model.store.len(), "train_ticks": model.train_ticks },
        "ticks": TICKS,
        "what": "walk-solve: the route walked from the start on the model's path mask alone (never the walls), at the most certain tick within the budget, verified by the maze rules",
        "sets": res_sets,
    });
    std::fs::write(out.join(format!("results{tag}.json")), serde_json::to_string_pretty(&res).unwrap()).unwrap();
}
