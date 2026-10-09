//! Re-evaluate SHIPPED checkpoints on clean held-out sets, next to the old
//! (contaminated) protocol, so the two numbers can be compared directly.
//!
//!   cargo run -p mazes --release --bin brain_eval -- \
//!       [--models DIR] [--n 1000] [--sizes 9,11,13,15,21] [--train-seeds 2000000]
//!
//! Models (DIR, default the modgrad.com public/models): the `/play` brains
//! `brain_{small,solver,large,xl}_weights.json` ({cortex, regional} serde).
//!   * BRAIN = the 8-region CTM's own decision (first-move head), 9×9 only —
//!     its retina/obs dims are fixed to 9×9.
//!   * VIN = the folded planner (`regional.plan`, value-iteration), which is
//!     what actually moves the agent on /play. Size-agnostic.
//!
//! Exclusion set per size ("anything these models could have trained on"):
//! legacy per-seed mazes for seeds 1..=train-seeds (vin_train / vin_finetune
//! streams; at 9×9 this is all 322 legacy mazes, i.e. every brain training
//! maze too). Clean sets are built hash-disjoint from it; old protocols are
//! reproduced verbatim and their overlap with it is printed.

#[path = "../maze_gen.rs"]
#[allow(dead_code)]
mod maze_gen;
#[path = "../hygiene.rs"]
mod hygiene;

use maze_gen::*;
use modgrad_codec::retina::VisualCortex;
use modgrad_ctm::graph::{regional_forward, RegionalState, RegionalWeights};
use modgrad_ctm::vin::{VinReadout, DIR_OFFSETS};
use modgrad_traits::Encoder;
use rayon::prelude::*;
use serde::Deserialize;
use std::collections::VecDeque;

#[derive(Deserialize)]
struct BrainWeights {
    #[serde(default)]
    cortex: Option<VisualCortex>,
    regional: RegionalWeights,
}

fn arg<T: std::str::FromStr>(args: &[String], flag: &str) -> Option<T> {
    args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).and_then(|s| s.parse().ok())
}

// ── VIN helpers (identical protocol to vin_train / vin_finetune) ──────────
fn bfs_dist_to_goal(m: &Maze) -> Vec<u32> {
    let s = m.grid_size;
    let mut d = vec![u32::MAX; s * s];
    let mut q = VecDeque::new();
    d[m.end.0 * s + m.end.1] = 0;
    q.push_back(m.end);
    while let Some((r, c)) = q.pop_front() {
        for (dr, dc) in DIR_OFFSETS {
            let (nr, nc) = (r as i32 + dr, c as i32 + dc);
            if nr < 0 || nc < 0 || nr >= s as i32 || nc >= s as i32 { continue; }
            let i = nr as usize * s + nc as usize;
            if m.grid[i] || d[i] != u32::MAX { continue; }
            d[i] = d[r * s + c] + 1;
            q.push_back((nr as usize, nc as usize));
        }
    }
    d
}

fn optimal_move(m: &Maze, d: &[u32], (r, c): (usize, usize)) -> Option<usize> {
    let s = m.grid_size;
    let here = d[r * s + c];
    if here == 0 || here == u32::MAX { return None; }
    let mut best = (u32::MAX, None);
    for (k, (dr, dc)) in DIR_OFFSETS.iter().enumerate() {
        let (nr, nc) = (r as i32 + dr, c as i32 + dc);
        if nr < 0 || nc < 0 || nr >= s as i32 || nc >= s as i32 { continue; }
        let v = d[nr as usize * s + nc as usize];
        if v < best.0 { best = (v, Some(k)); }
    }
    if best.0 < here { best.1 } else { None }
}

fn vin_tokens(m: &Maze) -> Vec<f32> {
    let s = m.grid_size;
    let goal = m.end.0 * s + m.end.1;
    let mut t = vec![0.0f32; s * s * 3];
    for c in 0..s * s {
        t[c * 3] = if m.grid[c] { 0.0 } else { 1.0 };
        t[c * 3 + 1] = if c == goal { 1.0 } else { 0.0 };
        t[c * 3 + 2] = 1.0;
    }
    t
}

fn argmax(l: &[f32]) -> usize {
    let mut b = 0;
    for i in 1..l.len() { if l[i] > l[b] { b = i; } }
    b
}

/// (first move correct, solved) — closed-loop as in vin_train: budget
/// max(4·path, 40), wall/edge = stay, oscillation (3 visits in last 6) = fail.
fn vin_eval_maze(vin: &VinReadout, m: &Maze) -> (bool, bool) {
    let s = m.grid_size;
    let toks = vin_tokens(m);
    let d = bfs_dist_to_goal(m);
    let first = optimal_move(m, &d, m.start)
        .map(|lab| argmax(&vin.forward(&toks, s, s, Some(m.start)).move_logits) == lab)
        .unwrap_or(false);
    let mut pos = m.start;
    let budget = (4 * m.path_length.max(1)).max(40);
    let mut recent: VecDeque<(usize, usize)> = VecDeque::new();
    for _ in 0..budget {
        if pos == m.end { return (first, true); }
        let (dr, dc) = DIR_OFFSETS[argmax(&vin.forward(&toks, s, s, Some(pos)).move_logits)];
        let (nr, nc) = (pos.0 as i32 + dr, pos.1 as i32 + dc);
        if nr < 0 || nc < 0 || nr >= s as i32 || nc >= s as i32 || m.grid[nr as usize * s + nc as usize] {
            continue;
        }
        pos = (nr as usize, nc as usize);
        recent.push_back(pos);
        if recent.len() > 6 { recent.pop_front(); }
        if recent.iter().filter(|&&p| p == pos).count() >= 3 { return (first, false); }
    }
    (first, pos == m.end)
}

// ── Brain (CTM decision) — identical to run_brain's eval loop ────────────
/// (first move correct, open-loop solved, closed-loop solved)
fn brain_eval_maze(w: &RegionalWeights, enc: &VisualCortex, m: &Maze, route_len: usize) -> (bool, bool, bool) {
    let s = m.grid_size;
    let obs = enc.encode(&render_maze(m)).tokens;
    let mut st = RegionalState::new(w);
    let out = regional_forward(w, &mut st, &obs);
    let pred = out.predictions.last().unwrap();
    let first = argmax(&pred[0..N_DIRECTIONS]) == m.route[0];
    let step = |(r, c): (i32, i32), mv: usize| match mv {
        DIR_UP => (r - 1, c), DIR_DOWN => (r + 1, c), DIR_LEFT => (r, c - 1), DIR_RIGHT => (r, c + 1), _ => (r, c),
    };
    let blocked = |(r, c): (i32, i32)| r < 0 || c < 0 || r >= s as i32 || c >= s as i32 || m.grid[r as usize * s + c as usize];
    // open loop: execute the predicted route
    let mut p = (m.start.0 as i32, m.start.1 as i32);
    let mut open_ok = false;
    for k in 0..route_len {
        if k * N_DIRECTIONS + N_DIRECTIONS > pred.len() { break; }
        let n = step(p, argmax(&pred[k * N_DIRECTIONS..(k + 1) * N_DIRECTIONS]));
        if blocked(n) { break; }
        p = n;
        if (p.0 as usize, p.1 as usize) == m.end { open_ok = true; break; }
    }
    // closed loop: re-observe each step, take the first move; budget s²
    let mut p = (m.start.0 as i32, m.start.1 as i32);
    let mut closed_ok = false;
    for _ in 0..s * s {
        let obs = enc.encode(&render_maze_with_agent(m, (p.0 as usize, p.1 as usize))).tokens;
        let mut st = RegionalState::new(w);
        let o = regional_forward(w, &mut st, &obs);
        let n = step(p, argmax(&o.predictions.last().unwrap()[0..N_DIRECTIONS]));
        if !blocked(n) { p = n; }
        if (p.0 as usize, p.1 as usize) == m.end { closed_ok = true; break; }
    }
    (first, open_ok, closed_ok)
}

fn count<T: Sync, F: Fn(&T) -> Vec<bool> + Sync>(xs: &[T], f: F, k: usize) -> Vec<usize> {
    xs.par_iter().map(|x| f(x)).collect::<Vec<_>>().iter()
        .fold(vec![0usize; k], |mut acc, v| { for i in 0..k { acc[i] += v[i] as usize; } acc })
}

fn legacy_seed_set(size: usize, seeds: std::ops::Range<u64>) -> Vec<Maze> {
    seeds.into_par_iter().map(|sd| generate(Generator::Legacy, size, &mut MazeRng::new(sd), 3)).collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir: String = arg(&args, "--models").unwrap_or("/steam/rotko/modgrad.com/public/models".into());
    let n: usize = arg(&args, "--n").unwrap_or(1000);
    let train_seeds: u64 = arg(&args, "--train-seeds").unwrap_or(2_000_000);
    let sizes: Vec<usize> = arg::<String>(&args, "--sizes").unwrap_or("9,11,13,15,21".into())
        .split(',').map(|s| s.parse().unwrap()).collect();
    let skip_brain = args.iter().any(|a| a == "--vin-only");

    // ── load ──
    let names = ["small", "solver", "large", "xl"];
    let mut brains: Vec<(&str, BrainWeights)> = Vec::new();
    for nm in names {
        let p = format!("{dir}/brain_{nm}_weights.json");
        match std::fs::read_to_string(&p).map_err(|e| e.to_string())
            .and_then(|j| serde_json::from_str::<BrainWeights>(&j).map_err(|e| e.to_string())) {
            Ok(b) => brains.push((nm, b)),
            Err(e) => println!("skip {p}: {e}"),
        }
    }
    // Fidelity check: the reference samples' observations/predictions must
    // reproduce through the loaded weights.
    for (nm, b) in &brains {
        let rp = format!("{dir}/brain_{nm}_reference.json");
        let Ok(rj) = std::fs::read_to_string(&rp) else { continue };
        let r: serde_json::Value = serde_json::from_str(&rj).unwrap();
        let enc = b.cortex.as_ref().expect("cortex");
        let mut max_obs = 0f32; let mut max_pred = 0f32;
        for smp in r["samples"].as_array().unwrap() {
            let px: Vec<f32> = serde_json::from_value(smp["pixels"].clone()).unwrap();
            let ob_ref: Vec<f32> = serde_json::from_value(smp["observation"].clone()).unwrap();
            let ob = enc.encode(&px).tokens;
            for (a, b) in ob.iter().zip(&ob_ref) { max_obs = max_obs.max((a - b).abs()); }
            let mut st = RegionalState::new(&b.regional);
            let out = regional_forward(&b.regional, &mut st, &ob);
            let last = smp["ticks"].as_array().unwrap().last().unwrap();
            let pr: Vec<f32> = serde_json::from_value(last["prediction"].clone()).unwrap();
            for (a, b) in out.predictions.last().unwrap().iter().zip(&pr) { max_pred = max_pred.max((a - b).abs()); }
        }
        println!("load-check {nm}: max|Δobs|={max_obs:.2e} max|Δpred|={max_pred:.2e}  planner={}  ref heldout_first_move_acc={}",
            b.regional.has_planner(), r["heldout_first_move_acc"]);
    }
    let vin_src = brains.iter().find(|(_, b)| b.regional.has_planner()).map(|(nm, _)| *nm).expect("no brain carries a planner");
    let vin_base: VinReadout = {
        let b = &brains.iter().find(|(nm, _)| *nm == vin_src).unwrap().1;
        let (bg, hip, mo) = modgrad_ctm::planning::collect_heads(&b.regional.region_plugins).unwrap();
        modgrad_ctm::planning::assemble_vin(bg, hip, mo)
    };
    println!("VIN (folded planner from brain_{vin_src}): iters={} max_iters={} value_dim={}",
        vin_base.config.iters, vin_base.config.max_iters, vin_base.config.value_dim);

    for &size in &sizes {
        let t0 = std::time::Instant::now();
        let train = hygiene::hashes_of(&legacy_seed_set(size, 1..train_seeds + 1));
        println!("\n══ size {size}×{size}  (exclusion: {} distinct legacy mazes from seeds 1..={train_seeds}; {:.1}s) ══",
            train.len(), t0.elapsed().as_secs_f32());

        // Sets: old protocols (verbatim) + clean.
        let old_vin = {
            let base = 9_700_000 + size as u64 * 10_000;
            let mazes = legacy_seed_set(size, base..base + n as u64);
            let mut s = hygiene::bank_eval(mazes, &format!("legacy-dfs per-seed {base}+i (OLD vin protocol)"), &train);
            s.size = size; s
        };
        let mut sets: Vec<(String, hygiene::EvalSet)> = vec![("OLD".into(), old_vin)];
        if size == 9 {
            sets.push(("OLD-brain".into(),
                hygiene::build_raw_eval(Generator::Legacy, 9, 3, n, 0xE7A1_5EED, &train)));
        }
        for g in [Generator::WilsonCorners, Generator::Wilson] {
            let set = hygiene::build_clean_eval(g, size, 3, n, 0xC1EA_0000 ^ (size as u64) << 8 ^ g as u64, &train)
                .expect("clean set");
            sets.push(("CLEAN".into(), set));
        }

        let iters_scaled = (2 * size + 2).clamp(16, 48);
        for (tag, set) in &sets {
            println!("{}", set.report_line());
            let mazes = &set.mazes;
            let nn = mazes.len();
            let dists: Vec<f32> = mazes.iter().map(|m| m.path_length as f32).collect();
            let mut cls = [0usize; N_DIRECTIONS];
            for m in mazes { cls[m.route[0]] += 1; }
            let maj = *cls.iter().max().unwrap();
            println!("  [{tag}] mean path length {:.1}; majority-class first move {}",
                dists.iter().sum::<f32>() / nn as f32, hygiene::fmt_rate(maj, nn));
            for it in [vin_base.config.iters, iters_scaled] {
                let mut v = vin_base.clone();
                v.config.iters = it;
                v.config.max_iters = v.config.max_iters.max(it);
                let c = count(mazes, |m| { let (a, b) = vin_eval_maze(&v, m); vec![a, b] }, 2);
                println!("  [{tag}] VIN iters={it:<2}  first-move {}   full-solve {}",
                    hygiene::fmt_rate(c[0], nn), hygiene::fmt_rate(c[1], nn));
                if it == iters_scaled { break; }
            }
            if size == 9 && !skip_brain {
                for (nm, b) in &brains {
                    let enc = b.cortex.as_ref().unwrap();
                    let c = count(mazes, |m| { let (a, o, cl) = brain_eval_maze(&b.regional, enc, m, 20); vec![a, o, cl] }, 3);
                    println!("  [{tag}] BRAIN {nm:<6} first-move {}   open-loop {}   closed-loop {}",
                        hygiene::fmt_rate(c[0], nn), hygiene::fmt_rate(c[1], nn), hygiene::fmt_rate(c[2], nn));
                }
            }
        }
    }
}
