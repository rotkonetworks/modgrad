//! `maze_cmp` — M-cmp (docs/design/maze-flat-vs-spatial.md): the flat-token CTM
//! (`ctm_core::CtmModel` + `FlatEncoder`) against the spatial CTM (S2) on S2's
//! exact mazes, scored by walk-solve.
//!
//!   maze_cmp params                                   # parameter counts, no training
//!   maze_cmp run --seed S [--steps N] [--out DIR]     # train + evaluate one seed
//!   maze_cmp report DIR                               # tables + verdict from DIR/maze_cmp_s*.json
//!
//! A run with `--steps` other than 4000 is a pilot (marked in its JSON; never
//! counted by `report`).
//!
//! PRE-REGISTRATION (2026-10-31, before any number of this comparison; the
//! arms, metric, decision rule and VOID conditions are the doc's and are not
//! restated here, only the details the doc left open and what the reference
//! says). Choices made before the timing pilot:
//! - Reference (read from the modgrad-maze worktree, branch
//!   `maze-label-fraction`, commit 0fa0e4e, `examples/maze_spatial.rs` and
//!   `runs/maze_spatial_s2/report.md`, result commit 4acbda7): S2_spatial_11,
//!   ConvCtm, 27,522 params (all of it: conv backbone, core, readout), ticks
//!   uniform in [20, 40] per batch, 4000 AdamW steps x batch 16 mazes
//!   (= 64,000 maze presentations), lr 1e-3, warmup 200, cosine, clip 1.0,
//!   seeds 0 1 2. TRAINING DATA IS THE 11x11 v1 POOL ONLY (10,000 mazes,
//!   distance 4-16, seed 0x7EA1_0001) with a random dihedral transform per
//!   draw. The doc calls 11x11 and 17x17 "the training sizes"; per S2's code
//!   only 11x11 is trained and 17x17 (17s, distance 4-16) is held out. "S2's
//!   exact training mazes (same sizes ...)" is followed as written: the flat
//!   arm trains on 11x11 only, so the position-embedding rows used by 17x17
//!   and larger boards (anything outside the top-left 11x11, other than the
//!   wall pad) are never trained. That is a property of the pre-registered
//!   arm and is why the doc's prediction (17x17 falls short) is not a surprise
//!   by construction; it is stated here so the result is not misread.
//! - Pools: `tasks::maze_pool::s2_pools` (copy of the reference generator;
//!   `pools_match_the_reference_hashes` pins them to hashes printed by the
//!   reference `maze_spatial::data` itself, built and run from the worktree
//!   via a throwaway crate in /tmp that include!s the reference file). Held-out
//!   sets: 11s (1000), 17s (1000), 25a (300), 33a (300).
//! - Parameters = total trainable count as `Model` reports it: core_params()
//!   (includes start_activated/start_trace, which the batched backward does
//!   not train) + task_params() (FlatEncoder table + bias + head). S2's 27,522
//!   is a total too. Band 24,770..=30,274. The encoder table is 1089 x 4 x
//!   d_obs, so d_obs is tiny; sizes are in `SIZE` below and `params` prints
//!   the counts. Fixed before the pilot.
//! - Canvas 33x33, top-left aligned, pixel (2y+1, 2x+1) is cell (y, x): token
//!   0 wall/pad, 1 open, 2 current cell, 3 goal. Moves use the reference
//!   convention (0 up, 1 down, 2 left, 3 right), for labels, walk and verifier.
//! - Training examples: each of the 16 mazes of a step (random pool index,
//!   random dihedral transform, as in S2) contributes ALL its shortest-path
//!   cells except the goal (cell -> BFS next move), so a step is 16 mazes
//!   (~200 cells) and 4000 steps present exactly 64,000 mazes, the same as S2;
//!   no wall-clock fallback. Loss: CE of the move at tick K = 8 only (ticks
//!   1..7 unsupervised; per-tick accuracy is reported). Optimiser: CtmModel's
//!   AdamW (clip 1.0), lr 1e-3, warmup 200, cosine to 0, same as S2.
//! - Walk (the doc's): from the start the model predicts a move at tick 8,
//!   the walker moves; fail on a wall/edge, a revisited cell, or more than 2x
//!   the BFS shortest length; success iff the goal is reached and `verify`
//!   accepts the moves. No solver, no fallback.
//! - Comparison numbers: S2's walk-solve at its primary budget 4*side ticks
//!   (11s: 44, 17s: 68, 25a: 100, 33a: 132), 3-seed means 99.4 / 96.6 / 88.8
//!   / 76.6; YES needs flat >= 94.4 at 11x11 and >= 91.6 at 17x17. maze_dt is
//!   an exact-mask metric (not walk-solve), shown for reference only.
//! - Size (chosen from `params` counts only, before any training): CtmSize
//!   { d_model 32, d_input 32, d_obs 4, d_feat 32, memory_length 4,
//!   synapse_depth 1 }: core 10,560 + encoder/head 17,560 = 28,120 params,
//!   +2.2% of S2's 27,522 (rejected for the band: d_model 32/d_input 16 =
//!   23,224, d_input 16 with memory 8 = 24,376, d_model 40 = 24,528; d_model 48
//!   d_input 32 = 31,368). The 17,424-weight encoder table is 62% of it.
//! - Compute gate: 3 seeds locally only if one seed (train + eval) is about 3
//!   hours or less on 4 threads, else the plan is reported and bkk07 is the
//!   user's to launch.
//! - TIMING PILOT (disclosed; seed 100, never counted): 300 steps = 2.5 s train
//!   (8.5 ms/step, ~200 cells per step) + 2.1 s eval on the four sets, 4 threads
//!   (`MODGRAD_BACKEND=cpu RAYON_NUM_THREADS=4 nice -n 19`). A seed is ~40 s,
//!   far inside the gate, so all 3 seeds run locally. I also ran seed 100 at
//!   the full 4000 steps as a pipeline check before seeds 0-2 (loss_ema 1.386
//!   -> 1.229, 11s walk-solve 1.9%); nothing in this header or the code was
//!   changed after seeing it except adding this paragraph.
//!
//! RESULT M-cmp (2026-10-31; results/maze_cmp.jsonl, seeds 0 1 2; 4000 steps x
//! 16 mazes = 64,000 mazes presented per seed, ~553k path cells; 28,120 params
//! against S2's 27,522, +2.2%, in band; pools match the reference hashes; all
//! seeds ran; ~40 s per seed): NO. Valid (no VOID condition).
//! Walk-solve %, mean (s0 s1 s2); S2 = spatial CTM at 4*side ticks; maze_dt is
//! an exact-mask metric, so only indicative:
//!   set   flat                    S2 spatial               maze_dt
//!   11s   2.7  (2.8 4.0 1.4)      99.4 (99.9 99.8 98.5)    100.0
//!   17s   0.3  (0.3 0.3 0.3)      96.6 (97.3 97.7 94.9)     99.7
//!   25a   0.0  (0 0 0)            88.8 (89.3 89.0 88.0)     66.6
//!   33a   0.0  (0 0 0)            76.6 (77.3 80.0 72.3)     37.2
//! - Rule: YES needs flat >= 94.4 at 11x11 and >= 91.6 at 17x17; flat is 2.7
//!   and 0.3, 92 and 96 points short.
//! - Next-move accuracy at tick 8 (seed mean; chance ~0.25): 11s 0.428, 17s
//!   0.289, 25a 0.262, 33a 0.254. Per tick 1..8 on 11s: 0.310 0.312 0.332
//!   0.344 0.345 0.368 0.406 0.428 (ticks 1..7 are unsupervised, yet accuracy
//!   rises monotonically with ticks, tick 1 already above chance).
//! - Prediction (NO; "close at 11x11, short at 17x17") was half wrong: the
//!   verdict held, but the flat arm is not close at 11x11 either (2.7%).
//! - Read this as "this recipe at this budget", not "a flat core cannot": the
//!   flat arm is far from converged (final loss_ema 1.12, 1.19, 1.31 against
//!   ln 4 = 1.386; 11s accuracy 0.34-0.49 across seeds) and 62% of its
//!   parameters are the position-embedding table. 17x17 and up are out of
//!   distribution by construction (see the training-sizes note above), so
//!   their near-zero is as the doc expected; the 11x11 collapse is the
//!   informative number. Per the rule none of that changes the verdict.

use modgrad_tasks::ctm_core::{CtmModel, CtmSize};
use modgrad_tasks::model::{eval_by_tick, Model};
use modgrad_tasks::nn::argmax;
use modgrad_tasks::tasks::maze_pool::{bfs_route, dihedral, s2_pools, verify, Maze, WAIT};
use modgrad_tasks::{Example, TaskSpec};
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use std::collections::BTreeMap;
use std::path::PathBuf;

const CANVAS: usize = 33;
const K: usize = 8;
const STEPS: usize = 4000;
const BATCH_MAZES: usize = 16;
const LR: f32 = 1e-3;
const WARMUP: usize = 200;
/// S2's total parameter count and the +-10% band.
const S2_PARAMS: usize = 27_522;
const BAND: (usize, usize) = (24_770, 30_274);
const SIZE: CtmSize = CtmSize { d_model: 32, d_input: 32, d_obs: 4, d_feat: 32, memory_length: 4, synapse_depth: 1 };

/// S2 walk-solve at 4*side ticks, 3 seeds (report.md): (set, mean, per seed).
const S2_WALK: [(&str, f64, [f64; 3]); 4] = [
    ("11s", 99.4, [99.9, 99.8, 98.5]),
    ("17s", 96.6, [97.3, 97.7, 94.9]),
    ("25a", 88.8, [89.3, 89.0, 88.0]),
    ("33a", 76.6, [77.3, 80.0, 72.3]),
];
/// maze_dt 3-seed EXACT-mask at 4*side iterations (runs/maze_dt/REPORT.md).
const DT_EXACT: [(&str, f64); 4] = [("11s", 100.0), ("17s", 99.7), ("25a", 66.6), ("33a", 37.2)];

fn usage() -> ! {
    eprintln!("usage:\n  maze_cmp params\n  maze_cmp run --seed S [--steps N] [--out DIR]\n  maze_cmp report DIR");
    std::process::exit(2)
}

fn spec() -> TaskSpec {
    TaskSpec { name: "maze_cmp".into(), vocab: 4, seq_len: CANVAS * CANVAS, n_classes: 4 }
}

/// The 33x33 token canvas for maze `m` with the walker at cell `cur`.
fn canvas(m: &Maze, cur: (usize, usize)) -> Vec<u32> {
    let s = m.side();
    let mut t = vec![0u32; CANVAS * CANVAS];
    for y in 0..s {
        for x in 0..s {
            t[y * CANVAS + x] = m.open[y * s + x] as u32;
        }
    }
    t[(2 * m.goal.0 + 1) * CANVAS + 2 * m.goal.1 + 1] = 3;
    t[(2 * cur.0 + 1) * CANVAS + 2 * cur.1 + 1] = 2;
    t
}

/// One example per shortest-path cell except the goal: (cell -> BFS next move).
fn path_examples(m: &Maze) -> Vec<Example> {
    let route = bfs_route(m, 100_000);
    let len = route.iter().take_while(|&&r| r != WAIT).count();
    let mut c = m.start;
    let mut out = Vec::with_capacity(len);
    for &mv in &route[..len] {
        out.push(Example { tokens: canvas(m, c), target: mv as u32, accept: vec![mv as u32], key: 0, tag: len as u32 });
        c = m.can_move(c, mv as usize).expect("BFS route is legal");
    }
    out
}

fn lr_at(step: usize, steps: usize) -> f32 {
    if step < WARMUP {
        return LR * (step + 1) as f32 / WARMUP as f32;
    }
    let p = (step - WARMUP) as f32 / (steps - WARMUP).max(1) as f32;
    LR * 0.5 * (1.0 + (std::f32::consts::PI * p).cos())
}

struct WalkStats {
    solved: usize,
    n: usize,
}

/// The doc's walk, all mazes of the set stepped together in batches.
fn walk_solve(model: &mut CtmModel, slot: usize, set: &[Maze]) -> WalkStats {
    let limit: Vec<usize> = set.iter().map(|m| 2 * bfs_route(m, 100_000).iter().take_while(|&&r| r != WAIT).count()).collect();
    let mut cur: Vec<(usize, usize)> = set.iter().map(|m| m.start).collect();
    let mut seen: Vec<Vec<bool>> = set.iter().map(|m| { let mut v = vec![false; m.k * m.k]; v[m.start.0 * m.k + m.start.1] = true; v }).collect();
    let mut route: Vec<Vec<u8>> = vec![Vec::new(); set.len()];
    let mut live: Vec<usize> = (0..set.len()).collect();
    let mut solved = 0;
    while !live.is_empty() {
        let mut next_live = Vec::new();
        for chunk in live.chunks(512) {
            let batch: Vec<Example> = chunk.iter().map(|&i| Example { tokens: canvas(&set[i], cur[i]), target: 0, accept: vec![], key: 0, tag: 0 }).collect();
            let logits = model.logits_at(slot, &batch, K);
            for (&i, l) in chunk.iter().zip(&logits) {
                let mv = argmax(l) as usize;
                route[i].push(mv as u8);
                let Some(n) = set[i].can_move(cur[i], mv) else { continue }; // wall / edge: failed
                let k = set[i].k;
                if seen[i][n.0 * k + n.1] { continue; } // revisit: failed
                seen[i][n.0 * k + n.1] = true;
                cur[i] = n;
                if n == set[i].goal {
                    if verify(&set[i], &route[i]).is_some() { solved += 1; }
                } else if route[i].len() < limit[i] {
                    next_live.push(i);
                }
            }
        }
        live = next_live;
    }
    WalkStats { solved, n: set.len() }
}

/// Next-move accuracy on every shortest-path cell of the set: (cells, acc per tick 1..=K).
fn cell_accuracy(model: &mut CtmModel, slot: usize, set: &[Maze]) -> (usize, Vec<f64>) {
    let ex: Vec<Example> = set.iter().flat_map(path_examples).collect();
    (ex.len(), eval_by_tick(model, slot, &ex, K, 256))
}

fn count(model: &CtmModel, slot: usize) -> (usize, usize, usize) {
    (model.core_params(), model.task_params(slot), model.core_params() + model.task_params(slot))
}

fn params() {
    let mut m = CtmModel::new(SIZE, 0);
    let slot = m.add_task(&spec(), 1);
    let (core, task, total) = count(&m, slot);
    let verdict = if (BAND.0..=BAND.1).contains(&total) { "in band" } else { "OUT OF BAND" };
    println!("{SIZE:?}\ncore {core} + task {task} (encoder table {} + bias {} + head) = {total} vs S2 {S2_PARAMS} ({:+.1}%), band {}..={}: {verdict}",
        1089 * 4 * SIZE.d_obs, SIZE.d_obs, 100.0 * (total as f64 / S2_PARAMS as f64 - 1.0), BAND.0, BAND.1);
}

fn run(flags: &BTreeMap<String, String>) {
    let seed: u64 = flags.get("seed").and_then(|v| v.parse().ok()).unwrap_or_else(|| usage());
    let steps: usize = flags.get("steps").map(|v| v.parse().unwrap_or_else(|_| usage())).unwrap_or(STEPS);
    let pilot = steps != STEPS;
    let t0 = std::time::Instant::now();
    let pools = s2_pools();
    let mut model = CtmModel::new(SIZE, seed);
    let slot = model.add_task(&spec(), seed ^ 1);
    let (core, task, total) = count(&model, slot);
    assert!((BAND.0..=BAND.1).contains(&total), "VOID: {total} params outside the +-10% band");
    eprintln!("maze_cmp: seed {seed} steps {steps}{} params core {core} + task {task} = {total}", if pilot { " (PILOT)" } else { "" });

    let mut rng = rand::rngs::StdRng::seed_from_u64(seed ^ 0xBA7C);
    let (mut ema, mut cells_seen) = (f32::NAN, 0usize);
    let t1 = std::time::Instant::now();
    for step in 0..steps {
        let mut batch: Vec<Example> = Vec::new();
        for _ in 0..BATCH_MAZES {
            let i = rng.random_range(0..pools.train.len());
            let (m, _) = dihedral(&pools.train[i], &[], rng.random_range(0..8));
            batch.extend(path_examples(&m));
        }
        batch.shuffle(&mut rng);
        cells_seen += batch.len();
        let loss = model.train_step(slot, &batch, K, lr_at(step, steps));
        ema = if ema.is_nan() { loss } else { 0.98 * ema + 0.02 * loss };
        if (step + 1) % 100 == 0 || step + 1 == steps {
            eprintln!("maze_cmp: step {}/{steps} loss_ema {ema:.4} ({:.0}s)", step + 1, t1.elapsed().as_secs_f64());
        }
    }
    let train_secs = t1.elapsed().as_secs_f64();

    let t2 = std::time::Instant::now();
    let mut evals = serde_json::Map::new();
    for (name, set) in &pools.evals {
        let w = walk_solve(&mut model, slot, set);
        let (cells, acc) = cell_accuracy(&mut model, slot, set);
        eprintln!("maze_cmp: {name} walk-solve {}/{} = {:.1}%  next-move acc@{K} {:.3}", w.solved, w.n, 100.0 * w.solved as f64 / w.n as f64, acc[K - 1]);
        evals.insert(name.to_string(), serde_json::json!({
            "n": w.n, "solved": w.solved, "walk_solve": 100.0 * w.solved as f64 / w.n as f64,
            "cells": cells, "next_move_acc": acc[K - 1], "acc_by_tick": acc,
        }));
    }
    let result = serde_json::json!({
        "seed": seed, "pilot": pilot, "steps": steps, "batch_mazes": BATCH_MAZES, "k": K, "size": format!("{SIZE:?}"),
        "params_core": core, "params_task": task, "params": total, "s2_params": S2_PARAMS,
        "mazes_presented": steps * BATCH_MAZES, "cells_seen": cells_seen, "loss_ema": ema,
        "train_secs": train_secs, "eval_secs": t2.elapsed().as_secs_f64(), "total_secs": t0.elapsed().as_secs_f64(), "evals": evals,
    });
    println!("{result}");
    if let Some(dir) = flags.get("out").map(PathBuf::from) {
        std::fs::create_dir_all(&dir).expect("create the output dir");
        let tag = if pilot { "pilot" } else { "s" };
        let path = dir.join(format!("maze_cmp_{tag}{seed}.json"));
        std::fs::write(&path, serde_json::to_string_pretty(&result).unwrap()).unwrap_or_else(|e| panic!("write {}: {e}", path.display()));
    }
}

fn report(dir: &str) {
    let mut runs: Vec<serde_json::Value> = Vec::new();
    for seed in 0..3 {
        let p = PathBuf::from(dir).join(format!("maze_cmp_s{seed}.json"));
        match std::fs::read_to_string(&p) {
            Ok(s) => runs.push(serde_json::from_str(&s).unwrap_or_else(|e| panic!("parse {}: {e}", p.display()))),
            Err(e) => println!("VOID: seed {seed} did not run ({}: {e})", p.display()),
        }
    }
    let params_ok = runs.iter().all(|r| (BAND.0..=BAND.1).contains(&(r["params"].as_u64().unwrap() as usize)));
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let mut flat_mean: BTreeMap<String, f64> = BTreeMap::new();
    for (i, (set, s2, s2_seeds)) in S2_WALK.iter().enumerate() {
        let walk: Vec<f64> = runs.iter().map(|r| r["evals"][*set]["walk_solve"].as_f64().unwrap()).collect();
        let acc: Vec<f64> = runs.iter().map(|r| 100.0 * r["evals"][*set]["next_move_acc"].as_f64().unwrap()).collect();
        let fm = mean(&walk);
        flat_mean.insert(set.to_string(), fm);
        println!("\n{set}: walk-solve % (mean, per seed)   next-move acc % @8");
        println!("| arm | mean | s0 | s1 | s2 |\n|---|---|---|---|---|");
        println!("| flat CtmModel | {fm:.1} | {} |", walk.iter().map(|x| format!("{x:.1}")).collect::<Vec<_>>().join(" | "));
        println!("| S2 spatial (4*side ticks) | {s2:.1} | {} |", s2_seeds.iter().map(|x| format!("{x:.1}")).collect::<Vec<_>>().join(" | "));
        println!("| maze_dt (exact-mask, not walk-solve) | {:.1} | | | |", DT_EXACT[i].1);
        println!("flat next-move acc %: mean {:.1}, per seed {}", mean(&acc), acc.iter().map(|x| format!("{x:.1}")).collect::<Vec<_>>().join(", "));
        let ticks: Vec<String> = (0..K).map(|t| format!("{:.3}", mean(&runs.iter().map(|r| r["evals"][*set]["acc_by_tick"][t].as_f64().unwrap()).collect::<Vec<_>>()))).collect();
        println!("flat next-move acc per tick 1..{K} (seed mean): {}", ticks.join(" "));
    }
    let params: Vec<String> = runs.iter().map(|r| r["params"].to_string()).collect();
    println!("\nparams flat {} vs S2 {S2_PARAMS} (band {}..={})", params.join("/"), BAND.0, BAND.1);
    let verdict = if runs.len() < 3 || !params_ok {
        "VOID".to_string()
    } else {
        let (a, b) = (flat_mean["11s"], flat_mean["17s"]);
        let yes = a >= 99.4 - 5.0 && b >= 96.6 - 5.0;
        format!("{} (11x11 {a:.1} vs {:.1}, 17x17 {b:.1} vs {:.1})", if yes { "YES" } else { "NO" }, 99.4 - 5.0, 96.6 - 5.0)
    };
    println!("VERDICT: {verdict}");
}

fn main() {
    let mut args = std::env::args().skip(1);
    let cmd = args.next().unwrap_or_else(|| usage());
    match cmd.as_str() {
        "params" => params(),
        "report" => report(&args.next().unwrap_or_else(|| usage())),
        "run" => {
            let mut flags = BTreeMap::new();
            while let Some(k) = args.next() {
                let Some(k) = k.strip_prefix("--") else { usage() };
                flags.insert(k.to_string(), args.next().unwrap_or_else(|| usage()));
            }
            run(&flags);
        }
        _ => usage(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The labels are right: following every example's target from the start
    /// walks the BFS route and `verify` accepts it; the canvas marks the
    /// current cell (2) and the goal (3) at the right pixels and pads with walls.
    #[test]
    fn labels_walk_to_the_goal_and_canvas_is_aligned() {
        let pools = s2_pools();
        for m in pools.evals[0].1.iter().take(50) {
            let ex = path_examples(m);
            let route: Vec<u8> = ex.iter().map(|e| e.target as u8).collect();
            assert!(verify(m, &route).is_some());
            let t = &ex[0].tokens;
            assert_eq!(t.len(), CANVAS * CANVAS);
            assert_eq!(t[(2 * m.start.0 + 1) * CANVAS + 2 * m.start.1 + 1], 2);
            assert_eq!(t[(2 * m.goal.0 + 1) * CANVAS + 2 * m.goal.1 + 1], 3);
            assert_eq!(t.iter().filter(|&&x| x == 2).count(), 1);
            assert!(t.iter().enumerate().all(|(i, &x)| x == 0 || (i / CANVAS < m.side() && i % CANVAS < m.side())));
        }
    }

    #[test]
    fn size_is_inside_the_band() {
        let mut m = CtmModel::new(SIZE, 0);
        let slot = m.add_task(&spec(), 1);
        let (_, _, total) = count(&m, slot);
        assert!((BAND.0..=BAND.1).contains(&total), "{total}");
    }
}
