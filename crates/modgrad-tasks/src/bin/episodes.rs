//! `episodes` — write one JSONL trace per episode and print the outcome mean.
//!
//!   episodes chess-game --games N --out DIR [--opponent random|greedy]
//!                       [--decider random|greedy] [--seed S] [--split train|eval]
//!   episodes chess-qa   --n N --out DIR [--seed S] [--split train|eval]
//!   episodes bc --teacher greedy --games N --eval-games M --k K --steps S --size s|m|l
//!               [--seed X] [--train-k K] [--play-ticks 1,8] [--batch B] [--lr LR]
//!               [--max-plies P] [--out DIR]
//!
//! `bc` clones the teacher's moves (teacher vs a random opponent, train split)
//! into a CTM, reading out at tick `train-k` (default K); then reports, on
//! eval-split games, move-match accuracy per tick 1..=K and the mean outcome
//! of the CTM playing at each of `play-ticks` (default K) against the random
//! and greedy opponents, next to the teacher's and a random player's, as one
//! JSON line.
//!
//! E2 (episodes.md §9 item 3): do more ticks help a CTM that clones a teacher?
//!   for s in 0 1 2; do
//!     episodes bc --games 1500 --eval-games 200 --steps 4000 --size s --seed $s --k 8 --train-k 8 --play-ticks 1,8   # arm A
//!     episodes bc --games 1500 --eval-games 200 --steps 4000 --size s --seed $s --k 1 --train-k 1                    # arm B
//!   done
//! Everything else is the default (teacher greedy, opponent random in
//! training, batch 64, lr 1e-3, warmup 100, max_plies 200); one line of JSON
//! per run is kept in results/e2_ticks_bc.jsonl. Eval games are the eval split
//! of ChessGame with the same cases in every run (EVAL_SEED); `match` is
//! top-1 agreement with the teacher's move on the positions of the teacher's
//! eval games (chance there = mean 1/legal moves, about 0.034), `play` is the
//! mean outcome (1 win, 0.5 draw or unfinished, 0 loss) of the model's
//! eval games.
//!
//! PRE-REGISTERED (2026-10-31, before the first run of seeds 0, 1, 2; seed 100
//! was a pilot of 1500 games / 3000 steps / 100 eval games that only fixed
//! the sizes above; pilot, arm A: match 0.7% at K=1, 7.9% at K=8, chance 3.4%):
//! - Claim: a CTM trained by behaviour cloning from the greedy teacher and
//!   read out at K=8 plays better against `random` and matches the teacher
//!   more often on held-out positions than the same model read out at K=1.
//! - Caveat built in: arm A trains the readout at tick 8 only, so ticks 1..7
//!   are never supervised and "K=8 beats K=1" could be nothing but that.
//!   Arm B (same recipe, trained and read at K=1, one tick per step) is the
//!   fair K=1. Claim wording is kept, but YES needs both comparisons.
//! - Per seed: dMATCH = match(A@8) - match(A@1); dPLAY = play_vs_random(A@8) -
//!   play_vs_random(A@1); mMATCH = match(A@8) - match(B@1); mPLAY =
//!   play_vs_random(A@8) - play_vs_random(B@1). Means over the 3 seeds.
//! - YES if all four hold: mean dMATCH >= +0.02 and > 0 in all 3 seeds; mean
//!   dPLAY >= +0.05 and > 0 in >= 2 seeds; mean mMATCH >= +0.01 and > 0 in
//!   >= 2 seeds; mean mPLAY >= +0.03 and > 0 in >= 2 seeds.
//! - NO if the run is valid and YES fails. If dMATCH and dPLAY hold but
//!   mMATCH or mPLAY does not: NO, "read-out gap only" (ticks never
//!   supervised, not ticks that help).
//! - VOID if any of: a run fails; the teacher's mean outcome vs random on the
//!   eval games is < 0.75; mean match(A@8) < chance + 0.02 (the model did not
//!   learn to clone).
//! - Reported, not decisive: play vs greedy, wins/draws/losses, the teacher's
//!   and a random player's outcome on the same games, match per tick 1..8.
//!   200 games give a standard error of ~0.03 on a mean outcome per seed.
//! - Prediction: dMATCH and dPLAY hold (ticks 1..7 are untrained); the
//!   matched comparison is a toss-up, so YES about 40%.
//!
//! RESULT E2 (2026-10-31; results/e2_ticks_bc.jsonl, seeds 0 1 2; 4000 steps,
//! ~67k train positions, ~9k eval positions, 200 eval games per seed): NO.
//! Valid: the teacher scores 0.927 mean vs random (>= 0.75), match(A@8) is
//! 0.086 against chance 0.035 (+0.051 >= +0.02), no run failed.
//!   seed   match A@1  A@8   B@1  | play vs random A@1  A@8   B@1
//!   0        0.007  0.095  0.058 |                 0.503 0.558 0.575
//!   1        0.009  0.085  0.075 |                 0.500 0.555 0.550
//!   2        0.006  0.078  0.070 |                 0.483 0.535 0.578
//! - dMATCH +0.079 (all seeds > 0): holds. dPLAY +0.054 (3/3 > 0): holds.
//! - mMATCH +0.018 (3/3 > 0): holds. mPLAY -0.018 (1/3 > 0): FAILS (bar +0.03);
//!   the K=1-trained model played as well or better vs random (0.568 vs 0.549).
//! - So the claim as worded holds, but only because ticks 1..7 of arm A were
//!   never trained; against a K=1 model trained for K=1, 8 ticks match the
//!   teacher slightly more often (+1.8 points, same direction in every seed)
//!   and do not play better vs random. Not "read-out gap only" under the
//!   rule's wording (mMATCH holds); the verdict is NO because mPLAY fails.
//! - Reported: play vs greedy A@1 0.062, A@8 0.142, B@1 0.109 (teacher 0.506,
//!   a random player 0.092). Against random, A@8 wins 66 / draws 182 / loses 7
//!   of 600 games, B@1 wins 91 / draws 103 / loses 10; most games hit the
//!   200-ply cut as unfinished (score 0.5), so outcomes sit near 0.5 and the
//!   play comparison is coarse. Match per tick (A, seed means) rises only
//!   from tick 5 on (0.007, 0.009, 0.014, 0.020, 0.034, 0.043, 0.068, 0.086).
//!   Loss EMA at the end: A 4.93, B 5.41; targets are the greedy teacher's
//!   random tie-breaks, so top-1 match is capped far below 1.

use modgrad_tasks::ctm_core::{CtmModel, CtmSize};
use modgrad_tasks::episode::{
    run, step_examples, Decider, Domain, Entry, Limits, Question, TokenDomain, Trace,
};
use modgrad_tasks::episode_model::ModelDecider;
use modgrad_tasks::model::{eval_by_tick, Model};
use modgrad_tasks::tasks::chess_game::{baseline_policy, ChessGame, ChessGameCase, ChessView, PolicyDecider, MOVE_SPACE};
use modgrad_tasks::tasks::chess_qa::{ChessQa, OracleQaDecider};
use modgrad_tasks::{split_of, Example, Split};
use rand::seq::SliceRandom;
use modgrad_tasks::experiment::EVAL_SEED;
use rand::SeedableRng;
use std::collections::HashMap;
use std::path::PathBuf;

fn usage() -> ! {
    eprintln!(
        "usage:\n  episodes chess-game --games N --out DIR [--opponent random|greedy] [--decider random|greedy] [--seed S] [--split train|eval]\n  episodes chess-qa --n N --out DIR [--seed S] [--split train|eval]\n  episodes bc --teacher greedy --games N --eval-games M --k K --steps S --size s|m|l [--seed X] [--train-k K] [--play-ticks 1,8] [--batch B] [--lr LR] [--max-plies P] [--out DIR]"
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
    if cmd == "bc" {
        return bc(&flags);
    }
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

/// `n` cases of `split` against `opponent`, drawn from `seed`.
fn cases(domain: &ChessGame, seed: u64, split: Split, n: u64, opponent: &str) -> Vec<ChessGameCase> {
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let mut v = Vec::new();
    while (v.len() as u64) < n {
        let mut c = domain.sample(&mut rng, split);
        c.opponent = opponent.into();
        // The opponent is part of the key, so the split is checked again.
        if split_of(domain.key(&c)) == split {
            v.push(c);
        }
    }
    v
}

struct Played {
    mean: f64,
    results: HashMap<String, usize>,
    traces: Vec<Trace>,
    /// Outcome score of each game, in case order.
    scores: Vec<f64>,
}

fn play_all(domain: &ChessGame, cs: &[ChessGameCase], d: &mut dyn Decider<ChessView>) -> Played {
    let (mut sum, mut results, mut traces, mut scores) = (0.0f64, HashMap::<String, usize>::new(), Vec::new(), Vec::new());
    for c in cs {
        let mut trace = Trace::new();
        let r = run(domain, c, d, Limits { steps: Some(c.max_plies as usize) }, &mut trace);
        assert_eq!(r.error, None, "a legal-move decider cannot fail a game");
        sum += r.outcome.score as f64;
        scores.push(r.outcome.score as f64);
        *results.entry(r.outcome.facts["result"].as_str().unwrap_or("?").to_string()).or_default() += 1;
        traces.push(trace);
    }
    Played { mean: sum / cs.len().max(1) as f64, results, traces, scores }
}

fn play_json(p: &Played) -> serde_json::Value {
    serde_json::json!({ "outcome_mean": p.mean, "results": p.results })
}

/// Teacher games on `cs`: the traces and their move examples.
fn teacher_games(domain: &ChessGame, teacher: &str, seed: u64, cs: &[ChessGameCase]) -> (Played, Vec<Example>, Vec<usize>) {
    let mut ex = Vec::new();
    let mut n_legal = Vec::new();
    let mut all = Played { mean: 0.0, results: HashMap::new(), traces: Vec::new(), scores: Vec::new() };
    for (i, c) in cs.iter().enumerate() {
        let policy = baseline_policy(teacher, seed ^ i as u64).unwrap_or_else(|| usage());
        let p = play_all(domain, std::slice::from_ref(c), &mut PolicyDecider::new(policy));
        let t = p.traces.into_iter().next().unwrap();
        ex.extend(step_examples(domain, &t, MOVE_SPACE.name).expect("teacher trace replays"));
        for e in &t.entries {
            if let Entry::Questions { questions, .. } = e {
                for (_, q) in questions {
                    if let Question::Choice { space, options, .. } = q {
                        if space.name == MOVE_SPACE.name {
                            n_legal.push(options.len());
                        }
                    }
                }
            }
        }
        all.mean += p.mean;
        all.scores.extend(p.scores);
        for (k, v) in p.results {
            *all.results.entry(k).or_default() += v;
        }
        all.traces.push(t);
    }
    all.mean /= cs.len().max(1) as f64;
    (all, ex, n_legal)
}

fn bc(flags: &HashMap<String, String>) {
    let num = |k: &str, default: Option<u64>| -> u64 {
        match flags.get(k) {
            Some(v) => v.parse().unwrap_or_else(|_| usage()),
            None => default.unwrap_or_else(|| usage()),
        }
    };
    let text = |k: &str, default: &str| flags.get(k).cloned().unwrap_or_else(|| default.to_string());
    let (games, eval_games, k, steps) = (num("games", None), num("eval-games", None), num("k", None) as usize, num("steps", None) as usize);
    let (seed, batch) = (num("seed", Some(0)), num("batch", Some(64)) as usize);
    let train_k = num("train-k", Some(k as u64)) as usize;
    let lr: f32 = text("lr", "1e-3").parse().unwrap_or_else(|_| usage());
    let teacher = text("teacher", "greedy");
    let size = text("size", "s");
    let play_ticks: Vec<usize> = match flags.get("play-ticks") {
        Some(v) => v.split(',').map(|t| t.parse().unwrap_or_else(|_| usage())).collect(),
        None => vec![k],
    };
    if k == 0 || train_k == 0 || play_ticks.iter().any(|&t| t == 0 || t > k) || !["s", "m", "l"].contains(&size.as_str()) {
        usage();
    }
    let out = flags.get("out").map(PathBuf::from);
    let domain = ChessGame::new(num("max-plies", Some(200)) as u32);
    let spec = domain.token_spec(MOVE_SPACE.name).expect("chess_game declares the move space");

    // Data: the teacher on our side, a random opponent. Train and eval splits are
    // disjoint by case key.
    let t0 = std::time::Instant::now();
    let train_cases = cases(&domain, seed ^ 0x7EAC, Split::Train, games, "random");
    let (train_play, train_ex, _) = teacher_games(&domain, &teacher, seed, &train_cases);
    let eval_cases = cases(&domain, EVAL_SEED, Split::Eval, eval_games, "random");
    let (teacher_vs_random, eval_ex, n_legal) = teacher_games(&domain, &teacher, seed ^ 0xE7A1, &eval_cases);
    assert!(!train_ex.is_empty() && !eval_ex.is_empty(), "no examples");
    let chance = n_legal.iter().map(|&n| 1.0 / n as f64).sum::<f64>() / n_legal.len() as f64;
    eprintln!("bc: {} train / {} eval positions in {:.1}s", train_ex.len(), eval_ex.len(), t0.elapsed().as_secs_f64());

    // Model: one slot for the move space.
    let mut model = CtmModel::new(CtmSize::preset(&size), seed);
    let slot = model.add_task(&spec.task_spec(MOVE_SPACE.name), seed ^ 1);
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed ^ 0xB0C);
    let (mut order, mut pos) = (Vec::<usize>::new(), 0usize);
    let (mut ema, mut first) = (f32::NAN, f32::NAN);
    let t1 = std::time::Instant::now();
    for step in 1..=steps {
        let mut mb = Vec::with_capacity(batch);
        while mb.len() < batch {
            if pos == order.len() {
                order = (0..train_ex.len()).collect();
                order.shuffle(&mut rng);
                pos = 0;
            }
            mb.push(train_ex[order[pos]].clone());
            pos += 1;
        }
        let lr_now = lr * (step as f32 / 100.0).min(1.0);
        let loss = model.train_step(slot, &mb, train_k, lr_now);
        if step == 1 {
            first = loss;
        }
        ema = if ema.is_nan() { loss } else { 0.98 * ema + 0.02 * loss };
        if step % 100 == 0 {
            eprintln!("bc: step {step}/{steps} loss_ema {ema:.3} ({:.0}s)", t1.elapsed().as_secs_f64());
        }
    }
    let train_secs = t1.elapsed().as_secs_f64();

    // (a) move-match on held-out teacher positions, per tick.
    let match_by_tick = eval_by_tick(&mut model, slot, &eval_ex, k, 256);

    // (b) playing strength.
    let slots = HashMap::from([(MOVE_SPACE.name.to_string(), slot)]);
    let mut strength = serde_json::Map::new();
    let mut model_traces: Vec<(String, Trace)> = Vec::new();
    for opp in ["random", "greedy"] {
        let cs = cases(&domain, EVAL_SEED, Split::Eval, eval_games, opp);
        let teach = if opp == "random" { teacher_vs_random.mean } else {
            let p = cs.iter().enumerate().map(|(i, c)| {
                let policy = baseline_policy(&teacher, seed ^ 0xE7A1 ^ i as u64).unwrap_or_else(|| usage());
                play_all(&domain, std::slice::from_ref(c), &mut PolicyDecider::new(policy)).mean
            }).sum::<f64>();
            p / cs.len().max(1) as f64
        };
        let rnd = play_all(&domain, &cs, &mut PolicyDecider::new(baseline_policy("random", seed ^ 0x5EED).unwrap()));
        let mut entry = serde_json::json!({ "teacher": teach, "random_player": play_json(&rnd) });
        for &t in &play_ticks {
            let mut d = ModelDecider::new(&mut model, slots.clone(), t);
            let p = play_all(&domain, &cs, &mut d);
            entry[format!("model_k{t}")] = play_json(&p);
            // Per-game scores, in case order, for paired comparisons across read-outs.
            entry[format!("model_k{t}")]["per_game"] = p.scores.iter().map(|x| serde_json::json!(x)).collect();
            model_traces.extend(p.traces.into_iter().enumerate().map(|(i, tr)| (format!("model_{opp}_k{t}_{i:05}"), tr)));
        }
        strength.insert(format!("vs_{opp}"), entry);
    }

    let result = serde_json::json!({
        "teacher": teacher, "size": size, "seed": seed, "k": k, "train_k": train_k, "steps": steps, "batch": batch,
        "games": games, "eval_games": eval_games, "train_positions": train_ex.len(), "eval_positions": eval_ex.len(),
        "teacher_train_outcome_mean": train_play.mean, "loss_first": first, "loss_ema": ema, "train_secs": train_secs,
        "match_chance": chance, "match_by_tick": match_by_tick, "strength": strength,
    });
    println!("{result}");

    if let Some(dir) = out {
        std::fs::create_dir_all(&dir).expect("create the output dir");
        for (i, t) in teacher_vs_random.traces.iter().enumerate() {
            write(&dir, "teacher_random", i as u64, t);
        }
        for (name, t) in &model_traces {
            let path = dir.join(format!("{name}.jsonl"));
            std::fs::write(&path, t.to_jsonl()).unwrap_or_else(|e| panic!("write {}: {e}", path.display()));
        }
    }
}

fn write(dir: &std::path::Path, prefix: &str, i: u64, trace: &Trace) {
    let path = dir.join(format!("{prefix}_{i:05}.jsonl"));
    std::fs::write(&path, trace.to_jsonl()).unwrap_or_else(|e| panic!("write {}: {e}", path.display()));
}
