//! `mt` — multi-task harness CLI.
//!
//!   mt params                         core/adapter parameter counts per preset
//!   mt bench <model> <task> [batch] [k] [steps]   train steps/sec
//!
//! Models: `ctm:s|m|l` (single CTM core) or `tf:<d>x<layers>` (transformer).
//! Tasks: maze, sudoku, add, chess_move, chess_value.

use modgrad_tasks::ctm_core::{CtmModel, CtmSize};
use modgrad_tasks::model::Model;
use modgrad_tasks::tasks::{addition::AdditionTask, chess::*, maze::MazeTask, sudoku::SudokuTask};
use modgrad_tasks::transformer::{TfSize, TransformerModel};
use modgrad_tasks::experiment::{eval_ticks, train, TaskRun, TrainCfg, EVAL_SEED, EVAL_TICKS};
use modgrad_tasks::{eval_set, AnyTask, Example, Split};
use rand::SeedableRng;
use std::sync::Arc;
use std::time::Instant;

pub const CHESS_PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/data/lichess_eval_3M.jsonl");

pub fn make_model(spec: &str, seed: u64) -> Box<dyn Model> {
    let (kind, arg) = spec.split_once(':').expect("model spec kind:arg");
    match kind {
        "ctm" => Box::new(CtmModel::new(CtmSize::preset(arg), seed)),
        "tf" => {
            let (d, l) = arg.split_once('x').unwrap();
            Box::new(TransformerModel::new(TfSize { d: d.parse().unwrap(), layers: l.parse().unwrap(), heads: 4, d_feat: 128 }, seed))
        }
        _ => panic!("unknown model {spec}"),
    }
}

pub fn make_task(name: &str, chess: &mut Option<Arc<ChessData>>) -> Box<dyn AnyTask> {
    let mut chess_data = || chess.get_or_insert_with(|| {
        let t = Instant::now();
        let d = ChessData::load(CHESS_PATH, usize::MAX).expect("chess data (see tasks/chess.rs for download)");
        eprintln!("chess: {} train / {} eval positions loaded in {:.1}s", d.train.len(), d.eval.len(), t.elapsed().as_secs_f64());
        Arc::new(d)
    }).clone();
    match name {
        "maze" => Box::new(MazeTask::new(5)),
        "sudoku" => Box::new(SudokuTask::new(45, 20_000, 2_000)),
        "add" => Box::new(AdditionTask::new(1, 8, 13)),
        "add_ood" => Box::new(AdditionTask::new(9, 12, 13)),
        "chess_move" => Box::new(ChessTask { data: chess_data(), head: ChessHead::Move }),
        "chess_value" => Box::new(ChessTask { data: chess_data(), head: ChessHead::Value }),
        _ => panic!("unknown task {name}"),
    }
}

fn batch(task: &dyn AnyTask, rng: &mut rand::rngs::StdRng, n: usize) -> Vec<Example> {
    (0..n).map(|_| task.sample_example(rng, Split::Train)).collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut chess = None;
    match args.get(1).map(String::as_str) {
        Some("params") => {
            let maze = make_task("maze", &mut chess);
            for spec in ["ctm:s", "ctm:m", "ctm:l", "tf:64x2", "tf:96x2", "tf:128x2", "tf:128x3", "tf:160x3", "tf:192x3", "tf:256x3", "tf:256x4"] {
                let mut m = make_model(spec, 0);
                let s = m.add_task(&maze.spec(), 0);
                println!("{spec:10} core {:>9}  maze-adapters {:>8}", m.core_params(), m.task_params(s));
            }
        }
        Some("baselines") => {
            // Majority-class accuracy (class frequencies from 20k train draws)
            // on each fixed eval set; mazes also: uniform over open neighbours.
            for name in args[2].split(',') {
                let t = make_task(name, &mut chess);
                let mut rng = rand::rngs::StdRng::seed_from_u64(7);
                let mut freq = vec![0usize; t.spec().n_classes];
                for _ in 0..20_000 { freq[t.sample_example(&mut rng, Split::Train).target as usize] += 1; }
                let maj = (0..freq.len()).max_by_key(|&c| freq[c]).unwrap() as u32;
                let ev = eval_set(&*t, 1000, EVAL_SEED);
                let acc = ev.iter().filter(|e| e.correct(maj)).count() as f64 / ev.len() as f64;
                let mut line = format!("{name:12} eval_n={} majority-class acc {acc:.3}", ev.len());
                if name == "maze" {
                    let g = 11usize;
                    let nb: f64 = ev.iter().map(|e| {
                        let s = e.tokens.iter().position(|&x| x == 2).unwrap();
                        let n_open = [s as isize - g as isize, s as isize + 1, s as isize + g as isize, s as isize - 1].iter()
                            .filter(|&&v| v >= 0 && (v as usize) < g * g && e.tokens[v as usize] != 0).count();
                        1.0 / n_open as f64
                    }).sum::<f64>() / ev.len() as f64;
                    line += &format!(" | random-open-neighbour acc {nb:.3}");
                }
                println!("{line}");
            }
        }
        Some("bench") => {
            let spec = &args[2];
            let tname = &args[3];
            let bs: usize = args.get(4).map(|s| s.parse().unwrap()).unwrap_or(64);
            let k: usize = args.get(5).map(|s| s.parse().unwrap()).unwrap_or(8);
            let steps: usize = args.get(6).map(|s| s.parse().unwrap()).unwrap_or(10);
            let task = make_task(tname, &mut chess);
            let mut m = make_model(spec, 1);
            let slot = m.add_task(&task.spec(), 1);
            let mut rng = rand::rngs::StdRng::seed_from_u64(1);
            let tg = Instant::now();
            let batches: Vec<Vec<Example>> = (0..steps + 2).map(|_| batch(&*task, &mut rng, bs)).collect();
            let gen_s = tg.elapsed().as_secs_f64() / (steps + 2) as f64;
            for b in &batches[..2] { m.train_step(slot, b, k, 1e-3); } // warm-up
            let t = Instant::now();
            let mut loss = 0.0;
            for b in &batches[2..] { loss = m.train_step(slot, b, k, 1e-3); }
            let dt = t.elapsed().as_secs_f64() / steps as f64;
            let te = Instant::now();
            let _ = m.predict_all_ticks(slot, &batches[0], k);
            let ev = te.elapsed().as_secs_f64();
            println!("{spec:10} {tname:11} bs={bs:3} k={k:2} core={:>8} | train {:7.1} ms/step = {:6.2} steps/s = {:7.0} ex/s | eval-fwd {:6.1} ms/batch | datagen {:5.1} ms/batch | loss {loss:.3}",
                m.core_params(), dt * 1e3, 1.0 / dt, bs as f64 / dt, ev * 1e3, gen_s * 1e3);
        }
        Some("train") => {
            // mt train <model> <task,task,..> <steps> <seed> [eval_every]
            let spec = &args[2];
            let names: Vec<&str> = args[3].split(',').collect();
            let steps: usize = args[4].parse().unwrap();
            let seed: u64 = args[5].parse().unwrap();
            let eval_every: usize = args.get(6).map(|s| s.parse().unwrap()).unwrap_or(0);
            let tasks: Vec<Box<dyn AnyTask>> = names.iter().map(|n| make_task(n, &mut chess)).collect();
            let mut m = make_model(spec, seed);
            let runs: Vec<TaskRun> = tasks.iter().enumerate().map(|(i, t)| TaskRun {
                task: &**t,
                slot: m.add_task(&t.spec(), seed.wrapping_mul(1000) + i as u64),
                eval: eval_set(&**t, 1000, EVAL_SEED),
            }).collect();
            let cfg = TrainCfg { steps, eval_every, ..Default::default() };
            let t0 = Instant::now();
            let wall = train(&mut *m, &runs, &cfg, seed, |step, i, accs, loss| {
                println!("{{\"model\":\"{spec}\",\"seed\":{seed},\"step\":{step},\"task\":\"{}\",\"loss\":{loss:.4},\"acc\":{:?},\"ticks\":{:?},\"wall\":{:.1}}}",
                    names[i], accs.iter().map(|a| (a * 1e4).round() / 1e4).collect::<Vec<_>>(), EVAL_TICKS, t0.elapsed().as_secs_f64());
            });
            eprintln!("done in {wall:.1}s");
        }
        Some("transfer") => {
            // mt transfer <model> <pre_tasks> <pre_steps> <ft_task> <ft_steps> <seed> <ft_eval_every>
            // Arm "multi": core pre-trained round-robin on <pre_tasks>, then a FRESH
            // <ft_task> encoder+head, optimiser reset, fine-tune everything on <ft_task>.
            // Arm "fresh": fresh init (same seed) + same fine-tune schedule.
            let spec = &args[2];
            let names: Vec<&str> = args[3].split(',').collect();
            let pre_steps: usize = args[4].parse().unwrap();
            let ft_name = &args[5];
            let ft_steps: usize = args[6].parse().unwrap();
            let seed: u64 = args[7].parse().unwrap();
            let ft_every: usize = args[8].parse().unwrap();
            let tasks: Vec<Box<dyn AnyTask>> = names.iter().map(|n| make_task(n, &mut chess)).collect();
            let ft_task = make_task(ft_name, &mut chess);
            let ft_eval = eval_set(&*ft_task, 1000, EVAL_SEED);
            let t0 = Instant::now();
            let emit = |arm: &str, phase: &str, task: &str, step: usize, accs: &[f64], loss: f32| {
                println!("{{\"model\":\"{spec}\",\"seed\":{seed},\"arm\":\"{arm}\",\"phase\":\"{phase}\",\"task\":\"{task}\",\"step\":{step},\"loss\":{loss:.4},\"acc\":{:?},\"ticks\":{:?},\"wall\":{:.1}}}",
                    accs.iter().map(|a| (a * 1e4).round() / 1e4).collect::<Vec<_>>(), EVAL_TICKS, t0.elapsed().as_secs_f64());
            };
            for arm in ["multi", "fresh"] {
                let mut m = make_model(spec, seed);
                if arm == "multi" {
                    let runs: Vec<TaskRun> = tasks.iter().enumerate().map(|(i, t)| TaskRun {
                        task: &**t,
                        slot: m.add_task(&t.spec(), seed.wrapping_mul(1000) + i as u64),
                        eval: eval_set(&**t, 1000, EVAL_SEED),
                    }).collect();
                    let cfg = TrainCfg { steps: pre_steps, ..Default::default() };
                    train(&mut *m, &runs, &cfg, seed, |step, i, accs, loss| emit(arm, "pre", names[i], step, accs, loss));
                    // Length generalisation probe on the addition slot (same encoder width).
                    if let Some(i) = names.iter().position(|n| *n == "add") {
                        let ood = make_task("add_ood", &mut chess);
                        let accs = eval_ticks(&mut *m, runs[i].slot, &eval_set(&*ood, 1000, EVAL_SEED));
                        emit(arm, "pre", "add_ood", pre_steps, &accs, f32::NAN);
                    }
                    m.reset_optimizer();
                }
                let slot = m.add_task(&ft_task.spec(), seed.wrapping_mul(1000) + 999);
                let runs = [TaskRun { task: &*ft_task, slot, eval: ft_eval.clone() }];
                let accs0 = eval_ticks(&mut *m, slot, &ft_eval);
                emit(arm, "ft", ft_name, 0, &accs0, f32::NAN);
                let cfg = TrainCfg { steps: ft_steps, eval_every: ft_every, ..Default::default() };
                train(&mut *m, &runs, &cfg, seed ^ 0xF7, |step, _, accs, loss| emit(arm, "ft", ft_name, step, accs, loss));
            }
        }
        _ => eprintln!("usage: mt params | mt bench <model> <task> [batch] [k] [steps] | mt train <model> <tasks> <steps> <seed> [eval_every]"),
    }
}
