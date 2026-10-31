//! `episodes` — write one JSONL trace per episode and print the outcome mean.
//!
//!   episodes chess-game --games N --out DIR [--opponent random|greedy]
//!                       [--decider random|greedy] [--seed S] [--split train|eval]
//!   episodes chess-qa   --n N --out DIR [--seed S] [--split train|eval]

use modgrad_tasks::episode::{run, Decider, Domain, Limits, Trace};
use modgrad_tasks::tasks::chess_game::{baseline_policy, ChessGame, PolicyDecider};
use modgrad_tasks::tasks::chess_qa::{ChessQa, OracleQaDecider};
use modgrad_tasks::Split;
use rand::SeedableRng;
use std::collections::HashMap;
use std::path::PathBuf;

fn usage() -> ! {
    eprintln!(
        "usage:\n  episodes chess-game --games N --out DIR [--opponent random|greedy] [--decider random|greedy] [--seed S] [--split train|eval]\n  episodes chess-qa --n N --out DIR [--seed S] [--split train|eval]"
    );
    std::process::exit(2)
}

fn main() {
    let mut args = std::env::args().skip(1);
    let cmd = args.next().unwrap_or_else(|| usage());
    let mut flags: HashMap<String, String> = HashMap::new();
    while let Some(k) = args.next() {
        let Some(k) = k.strip_prefix("--") else { usage() };
        flags.insert(k.to_string(), args.next().unwrap_or_else(|| usage()));
    }
    let num = |k: &str, default: Option<u64>| -> u64 {
        match flags.get(k) {
            Some(v) => v.parse().unwrap_or_else(|_| usage()),
            None => default.unwrap_or_else(|| usage()),
        }
    };
    let text = |k: &str, default: &str| flags.get(k).cloned().unwrap_or_else(|| default.to_string());
    let out = PathBuf::from(flags.get("out").cloned().unwrap_or_else(|| usage()));
    let seed = num("seed", Some(0));
    let split = match text("split", "train").as_str() {
        "train" => Split::Train,
        "eval" => Split::Eval,
        _ => usage(),
    };
    std::fs::create_dir_all(&out).expect("create the output dir");

    match cmd.as_str() {
        "chess-game" => {
            let games = num("games", None);
            let (opponent, decider) = (text("opponent", "random"), text("decider", "random"));
            let domain = ChessGame::default();
            let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
            let (mut sum, mut results) = (0.0f64, HashMap::<String, usize>::new());
            for i in 0..games {
                let mut case = domain.sample(&mut rng, split);
                case.opponent = opponent.clone();
                let policy = baseline_policy(&decider, seed ^ i).unwrap_or_else(|| usage());
                let mut d = PolicyDecider::new(policy);
                let mut trace = Trace::new();
                let r = run(&domain, &case, &mut d, Limits { steps: Some(case.max_plies as usize) }, &mut trace);
                write(&out, "game", i, &trace);
                sum += r.outcome.score as f64;
                *results.entry(r.outcome.facts["result"].as_str().unwrap_or("?").to_string()).or_default() += 1;
            }
            println!("chess_game decider={decider} opponent={opponent} games={games} outcome_mean={:.4} results={results:?}", sum / games.max(1) as f64);
        }
        "chess-qa" => {
            let n = num("n", None);
            let domain = ChessQa::new(((n as usize) * 4).max(400), seed);
            let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
            let mut sum = 0.0f64;
            let mut per_task: HashMap<String, (usize, f64)> = HashMap::new();
            for i in 0..n {
                let case = domain.sample(&mut rng, split);
                let mut d: Box<dyn Decider<_>> = Box::new(OracleQaDecider);
                let mut trace = Trace::new();
                let r = run(&domain, &case, d.as_mut(), Limits { steps: Some(4) }, &mut trace);
                write(&out, "qa", i, &trace);
                sum += r.outcome.score as f64;
                let e = per_task.entry(case.task.clone()).or_default();
                e.0 += 1;
                e.1 += r.outcome.score as f64;
            }
            let mut tasks: Vec<_> = per_task.into_iter().collect();
            tasks.sort_by(|a, b| a.0.cmp(&b.0));
            println!("chess_qa decider=oracle n={n} outcome_mean={:.4}", sum / n.max(1) as f64);
            for (t, (c, s)) in tasks {
                println!("  {t}: {c} items, mean {:.3}", s / c as f64);
            }
        }
        _ => usage(),
    }
}

fn write(dir: &std::path::Path, prefix: &str, i: u64, trace: &Trace) {
    let path = dir.join(format!("{prefix}_{i:05}.jsonl"));
    std::fs::write(&path, trace.to_jsonl()).unwrap_or_else(|e| panic!("write {}: {e}", path.display()));
}
