//! D1 (docs/design/chess-distill.md): train the CTM chess student on a
//! teacher's policy over cached BT5 states; report held-out CE / agreement
//! per tick; write the student's per-tick moves on the evaluation positions
//! for `reward_check --policy-file`.
//!
//!   d1_train --teacher T.jsonl --states DIR --eval-pos E.jsonl --eval-states DIR
//!            --out DIR [--ticks 8] [--size s] [--steps 3000] [--batch 32] [--lr 1e-3]
//!            [--seed 0] [--loss last|mean] [--val 500] [--every 250] [--standardize] [--skip]
//!
//! - `--skip`: add the per-square read `wf · x_from + wt · x_to` to every
//!   move's logit (zero-initialised; `Student::enable_skip`).
//!
//! - `--standardize`: per-feature z-score of the input states, with mean and
//!   std from the first 2,000 training rows (all 64 squares), std floored at
//!   1e-3 × the largest feature std. Applied to train, held-out and eval states.
//!
//! - `T.jsonl` rows {fen, moves, p} align with `DIR/states.bf16` rows.
//! - The last `--val` teacher rows are held out (never trained on).
//! - `E.jsonl` rows {fen, history} align with the eval states; outputs
//!   `OUT/moves_tick{k}.jsonl` ({fen, move}) for every tick k (1-based).

use std::io::Write;

use modgrad_tasks::ctm_core::CtmSize;
use modgrad_tasks::tasks::chess_student::{move_feat, LossTicks, Pos, Student, SQUARES};
use rand::seq::SliceRandom;
use rand::SeedableRng;
use modgrad_chess::shakmaty::{self, Position};

struct Cache { data: Vec<u16>, hidden: usize, n: usize }

fn load_cache(dir: &str) -> Cache {
    let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(format!("{dir}/meta.json")).expect("meta")).unwrap();
    let (n, hidden) = (meta["n"].as_u64().unwrap() as usize, meta["hidden"].as_u64().unwrap() as usize);
    let bytes = std::fs::read(format!("{dir}/states.bf16")).expect("states");
    assert_eq!(bytes.len(), n * SQUARES * hidden * 2, "{dir}: states size");
    Cache { data: bytes.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect(), hidden, n }
}

impl Cache {
    fn states(&self, i: usize) -> Vec<f32> {
        let per = SQUARES * self.hidden;
        self.data[i * per..(i + 1) * per].iter().map(|&h| f32::from_bits((h as u32) << 16)).collect()
    }
}

/// Per-feature (mean, 1/std) over rows `0..n` of `c`, std floored at 1e-3 × max std.
fn feature_stats(c: &Cache, n: usize) -> (Vec<f32>, Vec<f32>) {
    let h = c.hidden;
    let (mut s1, mut s2) = (vec![0f64; h], vec![0f64; h]);
    for i in 0..n {
        for tok in c.states(i).chunks_exact(h) {
            for (j, &x) in tok.iter().enumerate() { s1[j] += x as f64; s2[j] += (x as f64) * (x as f64); }
        }
    }
    let m = (n * SQUARES) as f64;
    let mean: Vec<f64> = s1.iter().map(|s| s / m).collect();
    let sd: Vec<f64> = s2.iter().zip(&mean).map(|(s, mu)| (s / m - mu * mu).max(0.0).sqrt()).collect();
    let floor = 1e-3 * sd.iter().cloned().fold(0.0, f64::max);
    (mean.iter().map(|&x| x as f32).collect(), sd.iter().map(|&x| (1.0 / x.max(floor)) as f32).collect())
}

fn standardize(x: &mut [f32], st: &(Vec<f32>, Vec<f32>)) {
    let h = st.0.len();
    for tok in x.chunks_exact_mut(h) { for j in 0..h { tok[j] = (tok[j] - st.0[j]) * st.1[j]; } }
}

/// (fen, black to move, legal moves as uci) of a row.
fn legal(fen: &str) -> (bool, Vec<String>) {
    let p: shakmaty::Chess = fen.parse::<shakmaty::fen::Fen>().unwrap().into_position(shakmaty::CastlingMode::Standard).unwrap();
    (p.turn() == shakmaty::Color::Black, p.legal_moves().into_iter().map(modgrad_chess::uci_str).collect())
}

fn main() {
    let v: Vec<String> = std::env::args().skip(1).collect();
    let val = |k: &str| v.iter().position(|a| a == k).and_then(|i| v.get(i + 1).cloned());
    let req = |k: &str| val(k).unwrap_or_else(|| panic!("{k} required"));
    let ticks: usize = val("--ticks").map_or(8, |x| x.parse().unwrap());
    let steps: usize = val("--steps").map_or(3000, |x| x.parse().unwrap());
    let bsz: usize = val("--batch").map_or(32, |x| x.parse().unwrap());
    let lr: f32 = val("--lr").map_or(1e-3, |x| x.parse().unwrap());
    let seed: u64 = val("--seed").map_or(0, |x| x.parse().unwrap());
    let n_val: usize = val("--val").map_or(500, |x| x.parse().unwrap());
    let every: usize = val("--every").map_or(250, |x| x.parse().unwrap());
    let loss_ticks = match val("--loss").as_deref() { None | Some("last") => LossTicks::Last, Some("mean") => LossTicks::Mean, Some(x) => panic!("--loss last|mean, got {x}") };
    let size_name = val("--size").unwrap_or_else(|| "s".into());
    let out = std::path::PathBuf::from(req("--out"));
    std::fs::create_dir_all(&out).unwrap();

    let teacher: Vec<serde_json::Value> = std::fs::read_to_string(req("--teacher")).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    let cache = load_cache(&req("--states"));
    assert_eq!(cache.n, teacher.len(), "teacher rows vs states rows");
    let eval_rows: Vec<serde_json::Value> = std::fs::read_to_string(req("--eval-pos")).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    let ecache = load_cache(&req("--eval-states"));
    assert_eq!(ecache.n, eval_rows.len(), "eval rows vs eval states rows");
    assert_eq!(ecache.hidden, cache.hidden);

    // Teacher labels: moves (POV features) + p, checked against the legal set.
    let labels: Vec<(Vec<(usize, usize, usize)>, Vec<f32>)> = teacher.iter().map(|r| {
        let (black, leg) = legal(r["fen"].as_str().unwrap());
        let mv: Vec<String> = r["moves"].as_array().unwrap().iter().map(|m| m.as_str().unwrap().to_string()).collect();
        let mut a = mv.clone(); a.sort(); let mut b = leg; b.sort();
        assert_eq!(a, b, "teacher moves != legal moves for {}", r["fen"]);
        let p: Vec<f32> = r["p"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect();
        (mv.iter().map(|m| move_feat(m, black)).collect(), p)
    }).collect();
    let n_train = teacher.len() - n_val;
    let stats = v.iter().any(|a| a == "--standardize").then(|| feature_stats(&cache, n_train.min(2000)));
    let load = |c: &Cache, i: usize| { let mut x = c.states(i); if let Some(st) = &stats { standardize(&mut x, st); } x };
    let pos_of = |i: usize| Pos { states: load(&cache, i), moves: labels[i].0.clone(), p: labels[i].1.clone() };
    let val_set: Vec<Pos> = (n_train..teacher.len()).map(pos_of).collect();
    let val_refs: Vec<&Pos> = val_set.iter().collect();

    let mut s = Student::new(CtmSize::preset(&size_name), cache.hidden, ticks, seed);
    let skip = v.iter().any(|a| a == "--skip");
    if skip { s.enable_skip(); }
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let mut order: Vec<usize> = (0..n_train).collect();
    let mut log = std::fs::File::create(out.join("log.jsonl")).unwrap();
    let t0 = std::time::Instant::now();
    let mut cursor = order.len();
    let mut run_loss = 0.0f32;
    for step in 1..=steps {
        if cursor + bsz > order.len() { order.shuffle(&mut rng); cursor = 0; }
        let batch: Vec<Pos> = order[cursor..cursor + bsz].iter().map(|&i| pos_of(i)).collect();
        cursor += bsz;
        let refs: Vec<&Pos> = batch.iter().collect();
        let l = s.train_step(&refs, lr, loss_ticks);
        run_loss = if step == 1 { l } else { 0.98 * run_loss + 0.02 * l };
        if step % every == 0 || step == steps {
            let (per_tick, _) = s.evaluate(&val_refs, 64);
            let last = per_tick[ticks - 1];
            eprintln!("step {step} train CE {run_loss:.3} | val CE last tick {:.3} top-1 agree {:.1}% | {:.2} s/step", last.0, 100.0 * last.1, t0.elapsed().as_secs_f32() / step as f32);
            serde_json::to_writer(&mut log, &serde_json::json!({"step": step, "train_ce": run_loss, "val": per_tick.iter().map(|(c, a)| [*c, *a]).collect::<Vec<_>>()})).unwrap();
            writeln!(log).unwrap();
        }
    }

    // Held-out summary and the eval positions' moves per tick.
    let (per_tick, _) = s.evaluate(&val_refs, 64);
    let eval_set: Vec<Pos> = eval_rows.iter().enumerate().map(|(i, r)| {
        let (black, leg) = legal(r["fen"].as_str().unwrap());
        Pos { states: load(&ecache, i), moves: leg.iter().map(|m| move_feat(m, black)).collect(), p: Vec::new() }
    }).collect();
    let eval_refs: Vec<&Pos> = eval_set.iter().collect();
    let (_, choice) = s.evaluate(&eval_refs, 64);
    for (k, ch) in choice.iter().enumerate() {
        let mut f = std::fs::File::create(out.join(format!("moves_tick{}.jsonl", k + 1))).unwrap();
        for (r, &c) in eval_rows.iter().zip(ch) {
            let (_, leg) = legal(r["fen"].as_str().unwrap());
            writeln!(f, "{}", serde_json::json!({"fen": r["fen"], "move": leg[c]})).unwrap();
        }
    }
    let summary = serde_json::json!({"ticks": ticks, "size": size_name, "steps": steps, "batch": bsz, "lr": lr, "seed": seed,
        "loss": format!("{loss_ticks:?}"), "standardize": stats.is_some(), "skip": skip, "n_train": n_train, "n_val": n_val, "core_params": s.w.n_params(),
        "val_per_tick": per_tick.iter().map(|(c, a)| serde_json::json!({"ce": c, "agree": a})).collect::<Vec<_>>(),
        "seconds": t0.elapsed().as_secs_f32()});
    std::fs::write(out.join("summary.json"), serde_json::to_string_pretty(&summary).unwrap()).unwrap();
    eprintln!("{}", serde_json::to_string(&summary).unwrap());
}
