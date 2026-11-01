//! `episodes` — write one JSONL trace per episode and print the outcome mean.
//!
//!   episodes chess-game --games N --out DIR [--opponent random|greedy]
//!                       [--decider random|greedy] [--seed S] [--split train|eval]
//!   episodes chess-qa   --n N --out DIR [--seed S] [--split train|eval]
//!   episodes recall --pgn PATH --n N --cues C --seed S [--k K] [--out DIR]
//!                   --decider chance|oracle|exact|near|near-sub|sketch|episodic|chunks|learned
//!                   [--budget B] [--encoder PATH]
//!   episodes recall --pgn PATH --train-encoder OUT [--n N] [--seed S] [--steps T] [--lr LR] [--hidden H] [--ctm 1 [--size s|m|l] [--k K] [--batch M]] [--train-seed T] [--p-same-game P] [--players-out FILE]
//!   episodes bc --teacher greedy --games N --eval-games M --k K --steps S --size s|m|l
//!               [--seed X] [--train-k K] [--play-ticks 1,8] [--batch B] [--lr LR]
//!               [--max-plies P] [--out DIR] [--ckpt-dir DIR] [--ckpt-every N]
//!               [--state-norm none|ln]
//!   episodes inspect --ckpt A.ckpt[,B.ckpt,...] --eval-games M [--tick last|certain|N]
//!                    [--top-k K] [--bins B] [--readers R] [--out FILE.jsonl] [--shown N]
//!                    [--positions FILE.jsonl] [--format jsonl|bin|both]
//!
//! `recall` is the Carlsen test (docs/design/carlsen-test.md): a store of N
//! Lichess games (built from the plain PGN, cached next to it as
//! `recall_store_<n>_<seed>.jsonl`), C cues of each kind, one decider; prints
//! one JSON line with accuracy per (cue kind, question) and `seen` AUROC and
//! Brier per kind. `--out DIR` also writes one line per cue. The M3b deciders
//! (`near-sub`, `sketch`, `episodic`, `chunks`) need `--budget B`, the index
//! bytes allowed per game; the line then has `index` (measured bytes against
//! `B * N`) and the run exits 3 after printing it if the index is over budget
//! (VOID). With `--budget`, a fifth cue kind `far` (carlsen-test.md §11) is
//! added, and the line has `far` (share of games with a far ply, mean distance
//! of a far cue to near-sub's and to the decider's own nearest kept anchor).
//! `learned` (M3c) reads the encoder `--train-encoder` wrote; that mode trains
//! it on the training split (the games after the first `N + 4000` of the
//! seeded order, so none is a stored, held-out or cue game of a store of up
//! to N games), prints one JSON line and writes the encoder.
//!
//! `bc` clones the teacher's moves (teacher vs a random opponent, train split)
//! into a CTM, reading out at tick `train-k` (default K); then reports, on
//! eval-split games, move-match accuracy per tick 1..=K and the mean outcome
//! of the CTM playing at each of `play-ticks` (default K) against the random
//! and greedy opponents, next to the teacher's and a random player's, as one
//! JSON line.
//!
//! `--ckpt-dir DIR` makes `bc` write `DIR/step_<n>.ckpt` every `--ckpt-every`
//! steps (default: only the last) with `CtmModel::save`; each checkpoint's meta
//! (and stderr) carries `eval_match`, the held-out move match at tick `train-k`.
//!
//! `inspect` is D6/D7 of docs/design/grown-not-designed.md: it loads `bc`
//! checkpoints (in the order given, e.g. training order), regenerates the same
//! held-out teacher positions `bc` evaluates on (eval split, EVAL_SEED; the
//! teacher, seed and sizes come from the checkpoint), runs
//! `modgrad_ctm::inspect` on them at the chosen readout tick (default: the
//! last of the model's `train_k`), writes JSONL (one `checkpoint` line, then
//! one line per neuron, per checkpoint) to `--out` and prints a short summary.
//! Exemplar id = the example's key, label = the teacher's move (from-to in the
//! side-to-move frame, as the vocabulary has it), context = the move number
//! within the game. `--positions FILE` also writes a side file, one line per
//! held-out position in input order: `{id, fen, step, fullmove, side, label,
//! uci, repetitions}` (`step` = the exemplar's context, `uci` = the teacher's
//! move on the real board), so an analysis can compare exemplars by board;
//! the generic inspect schema stays task-neutral. The tier-0 health
//! scalars (`neurons/<state>/<metric>`, modgrad_ctm::health) are printed as
//! `health <name> <value>` lines. `--format bin|both` also writes one schema 2
//! sketch per checkpoint (obs-neurons §4) at `<out minus .jsonl>_step<S>.obsn`,
//! S = the checkpoint's training step; its exemplar pointers are input-order
//! indices (the same order as `--positions`) with the readout tick above them.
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
    run, step_examples_with_views, Decider, Domain, Entry, Limits, Question, StepExample, TokenDomain, Trace,
};
use modgrad_tasks::episode_model::ModelDecider;
use modgrad_tasks::model::{eval_by_tick, Model};
use modgrad_tasks::tasks::chess_game::{baseline_policy, ChessGame, ChessGameCase, ChessView, PolicyDecider, MOVE_SPACE};
use modgrad_tasks::tasks::chess_qa::{ChessQa, OracleQaDecider};
use modgrad_tasks::tasks::chess_recall::{
    tabulate, ChanceDecider, ChessRecall, ChunksDecider, EpisodicDecider, ExactDecider, Indexed, NearDecider,
    NearSubDecider, OracleDecider, PositionIndex, RecallStore, RecallView, SketchDecider, StoreSpec, DEFAULT_HELDOUT, KINDS, NEAR_K,
    held_anchor_plies,
};
use modgrad_tasks::tasks::recall_ctm::{train as train_ctm_key, CtmKey};
use modgrad_tasks::tasks::recall_encoder::{dev_report, train as train_recall_encoder, RecallEncoder, TrainCfg, TrainGame};
use modgrad_tasks::{split_of, Example, Split};
use rand::seq::SliceRandom;
use modgrad_tasks::experiment::EVAL_SEED;
use rand::SeedableRng;
use std::collections::HashMap;
use std::path::PathBuf;

fn usage() -> ! {
    eprintln!(
        "usage:\n  episodes chess-game --games N --out DIR [--opponent random|greedy] [--decider random|greedy] [--seed S] [--split train|eval]\n  episodes chess-qa --n N --out DIR [--seed S] [--split train|eval]\n  episodes recall --pgn PATH --n N --cues C --decider chance|oracle|exact|near|near-sub|sketch|episodic|chunks|learned --seed S [--k K] [--budget B] [--encoder PATH] [--out DIR]\n  episodes recall --pgn PATH --train-encoder OUT [--n 100000] [--seed S] [--steps T] [--lr LR] [--hidden H] [--ctm 1 [--size s|m|l] [--k K] [--batch M]] [--train-seed T] [--p-same-game P] [--players-out FILE]\n  episodes bc --teacher greedy --games N --eval-games M --k K --steps S --size s|m|l [--seed X] [--train-k K] [--play-ticks 1,8] [--batch B] [--lr LR] [--max-plies P] [--out DIR] [--ckpt-dir DIR] [--ckpt-every N] [--state-norm none|ln]\n  episodes inspect --ckpt A.ckpt[,B.ckpt,...] --eval-games M [--tick last|certain|N] [--top-k K] [--bins B] [--readers R] [--out FILE.jsonl] [--format jsonl|bin|both] [--shown N] [--positions FILE.jsonl] [--dump PREFIX]"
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
    if cmd == "inspect" {
        return inspect_cmd(&flags);
    }
    if cmd == "recall" {
        return recall(&flags);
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
    let (p, steps, n) = teacher_steps(domain, teacher, seed, cs);
    (p, steps.into_iter().map(|s| s.example).collect(), n)
}

/// [`teacher_games`], keeping each example's view (the board) and the teacher's move.
fn teacher_steps(domain: &ChessGame, teacher: &str, seed: u64, cs: &[ChessGameCase]) -> (Played, Vec<StepExample<ChessView>>, Vec<usize>) {
    let mut ex = Vec::new();
    let mut n_legal = Vec::new();
    let mut all = Played { mean: 0.0, results: HashMap::new(), traces: Vec::new(), scores: Vec::new() };
    for (i, c) in cs.iter().enumerate() {
        let policy = baseline_policy(teacher, seed ^ i as u64).unwrap_or_else(|| usage());
        let p = play_all(domain, std::slice::from_ref(c), &mut PolicyDecider::new(policy));
        let t = p.traces.into_iter().next().unwrap();
        ex.extend(step_examples_with_views(domain, &t, MOVE_SPACE.name).expect("teacher trace replays"));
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
    let ckpt_dir = flags.get("ckpt-dir").map(PathBuf::from);
    let ckpt_every = num("ckpt-every", Some(0)) as usize;
    if let Some(dir) = &ckpt_dir {
        std::fs::create_dir_all(dir).expect("create the checkpoint dir");
    }
    let max_plies = num("max-plies", Some(200));
    let domain = ChessGame::new(max_plies as u32);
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
    // T-sink (docs/design/grown-not-designed.md): parameter-free LayerNorm on the NLM output per tick.
    match text("state-norm", "none").as_str() {
        "none" => {}
        "ln" => model.set_state_ln(true),
        _ => usage(),
    }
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
        if let Some(dir) = &ckpt_dir {
            if step == steps || (ckpt_every > 0 && step % ckpt_every == 0) {
                // Held-out move match at the trained tick (forward only; training is unchanged).
                let eval_match = eval_by_tick(&mut model, slot, &eval_ex, train_k, 256)[train_k - 1];
                eprintln!("bc: checkpoint step {step} eval_match@{train_k} {eval_match:.4}");
                let meta = serde_json::json!({ "step": step, "teacher": teacher, "seed": seed, "k": k, "train_k": train_k,
                    "max_plies": max_plies, "loss_ema": ema, "eval_match": eval_match });
                model.save(&dir.join(format!("step_{step:06}.ckpt")), meta).expect("write the checkpoint");
            }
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

/// A vocabulary class as `from``to` squares in the side-to-move frame.
fn move_name(class: u32) -> String {
    let v = modgrad_chess::vocab::entry(class as u16);
    let sq = |s: u8| format!("{}{}", (b'a' + s % 8) as char, s / 8 + 1);
    let promo = v.underpromotion.map_or(String::new(), |r| format!("={r:?}").to_lowercase());
    format!("{}{}{}", sq(v.from), sq(v.to), promo)
}

/// One row of the `--positions` side file: what exemplar `id` shows. `step` is
/// the inspect exemplar's `context` (the mover's move index in the game, from
/// 1); `fullmove` is the FEN's; `label` is the teacher's move as the inspect
/// export has it (POV frame), `uci` the same move on the real board;
/// `repetitions` is the token's count of earlier occurrences (0..=2), the one
/// thing about the input the FEN does not hold.
fn position_row(s: &StepExample<ChessView>) -> serde_json::Value {
    let pos = modgrad_chess::encode::parse_fen(&s.view.fen).unwrap_or_else(|e| panic!("view fen {}: {e}", s.view.fen));
    use modgrad_chess::shakmaty::Position;
    let side = if pos.turn() == modgrad_chess::shakmaty::Color::White { "white" } else { "black" };
    serde_json::json!({
        "id": s.example.key, "fen": s.view.fen, "step": s.example.tag + 1, "fullmove": pos.fullmoves().get(),
        "side": side, "label": move_name(s.example.target), "uci": s.picked.key,
        "repetitions": s.example.tokens[68].saturating_sub(141),
    })
}

/// `--positions FILE`: one [`position_row`] per held-out example, in inspect's input order.
fn write_positions(path: &std::path::Path, steps: &[StepExample<ChessView>]) {
    use std::io::Write;
    let mut w = std::io::BufWriter::new(std::fs::File::create(path).unwrap_or_else(|e| panic!("create {}: {e}", path.display())));
    for s in steps {
        writeln!(w, "{}", position_row(s)).unwrap_or_else(|e| panic!("write {}: {e}", path.display()));
    }
    w.flush().unwrap_or_else(|e| panic!("write {}: {e}", path.display()));
}

/// `inspect` (see the module docs): the per-neuron export on `bc` checkpoints.
fn inspect_cmd(flags: &HashMap<String, String>) {
    use modgrad_ctm::inspect::{inspect, Config, TickSelect};
    use modgrad_tasks::ctm_inspect::{inputs, CtmProbe};
    let num = |k: &str, default: Option<u64>| -> u64 {
        match flags.get(k) {
            Some(v) => v.parse().unwrap_or_else(|_| usage()),
            None => default.unwrap_or_else(|| usage()),
        }
    };
    let ckpts: Vec<PathBuf> = flags.get("ckpt").unwrap_or_else(|| usage()).split(',').map(PathBuf::from).collect();
    let eval_games = num("eval-games", None);
    let readers = num("readers", Some(4)) as usize;
    let shown = num("shown", Some(12)) as usize;
    let mut cfg = Config { top_k: num("top-k", Some(16)) as usize, bins: num("bins", Some(32)) as usize, ..Config::default() };
    let tick = flags.get("tick").cloned();

    // The held-out positions are the ones `bc` evaluates on, rebuilt from the first checkpoint's meta.
    let (m0, meta0) = CtmModel::load(&ckpts[0]).unwrap_or_else(|e| panic!("{e}"));
    drop(m0);
    let teacher = meta0["teacher"].as_str().unwrap_or("greedy").to_string();
    let seed = meta0["seed"].as_u64().unwrap_or(0);
    let domain = ChessGame::new(meta0["max_plies"].as_u64().unwrap_or(200) as u32);
    let eval_cases = cases(&domain, EVAL_SEED, Split::Eval, eval_games, "random");
    let (_, eval_steps, _) = teacher_steps(&domain, &teacher, seed ^ 0xE7A1, &eval_cases);
    assert!(!eval_steps.is_empty(), "no eval positions");
    if let Some(p) = flags.get("positions") {
        write_positions(std::path::Path::new(p), &eval_steps);
    }
    let eval_ex: Vec<Example> = eval_steps.into_iter().map(|s| s.example).collect();
    let data = inputs(&eval_ex, |e| move_name(e.target), |e| e.tag + 1);
    eprintln!("inspect: {} held-out positions from {} eval games ({teacher} teacher, seed {seed})", data.len(), eval_cases.len());

    // --format: schema 1 JSONL at --out, and/or one schema 2 sketch per
    // checkpoint at `<out without .jsonl>_step<step>.obsn`.
    let format = flags.get("format").map_or("jsonl", |s| s.as_str());
    let (want_jsonl, want_bin) = match format { "jsonl" => (true, false), "bin" => (false, true), "both" => (true, true), _ => usage() };
    let out = flags.get("out").cloned();
    if want_bin && out.is_none() { usage(); }
    let mut sink: Option<std::io::BufWriter<std::fs::File>> = out.as_ref().filter(|_| want_jsonl).map(|p| {
        std::io::BufWriter::new(std::fs::File::create(p).unwrap_or_else(|e| panic!("create {p}: {e}")))
    });
    for path in &ckpts {
        let (mut model, meta) = CtmModel::load(path).unwrap_or_else(|e| panic!("{e}"));
        let k = meta["train_k"].as_u64().unwrap_or(model.w.config.iterations as u64) as usize;
        cfg.tick = match tick.as_deref() {
            None | Some("last") => TickSelect::Last,
            Some("certain") => TickSelect::MostCertain,
            Some(t) => TickSelect::At(t.parse().unwrap_or_else(|_| usage())),
        };
        let name = path.file_stem().map_or("ckpt".to_string(), |s| s.to_string_lossy().into_owned());
        let slot = 0;
        let mut probe = CtmProbe { model: &mut model, slot, k, readers };
        let ins = inspect(&mut probe, &data, &name, &cfg).unwrap_or_else(|e| panic!("{e}"));
        if let Some(w) = sink.as_mut() {
            ins.write_jsonl(w).unwrap_or_else(|e| panic!("{e}"));
        }
        if want_bin {
            let step = meta["step"].as_u64().unwrap_or(0);
            let base = out.as_deref().expect("checked");
            let path = format!("{}_step{step}.obsn", base.strip_suffix(".jsonl").unwrap_or(base));
            // No probe blob yet (obs-neurons slice 2): the hash is zero and
            // exemplar pointers index the held-out positions in input order.
            let bytes = ins.to_sketch(step, [0; 32], "z").and_then(|s| s.encode().map_err(|e| modgrad_ctm::inspect::InspectError::Io(e.to_string())))
                .unwrap_or_else(|e| panic!("{e}"));
            std::fs::write(&path, &bytes).unwrap_or_else(|e| panic!("write {path}: {e}"));
            println!("sketch: {path} {} B ({:.0} B/neuron)", bytes.len(), bytes.len() as f64 / ins.neurons.len().max(1) as f64);
        }
        // --dump PREFIX: every held-out input's neuron values (layer `z`) at the
        // selected tick, f32 [inputs x d] in input order, to PREFIX_<checkpoint>.f32
        // (what the per-neuron demo's near-miss check reads).
        if let Some(prefix) = flags.get("dump") {
            use modgrad_ctm::inspect::Inspectable;
            let mut bytes = Vec::new();
            for chunk in data.chunks(64) {
                let refs: Vec<&Example> = chunk.iter().map(|i| &i.data).collect();
                let bp = probe.probe(&refs).unwrap_or_else(|e| panic!("{e}"));
                let t = match cfg.tick {
                    TickSelect::At(t) => t.min(bp.ticks.len()) - 1,
                    _ => bp.ticks.len() - 1,
                };
                assert!(matches!(cfg.tick, TickSelect::Last | TickSelect::At(_)), "--dump reads a fixed tick");
                for v in &bp.ticks[t].z {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
            }
            let path = format!("{prefix}_{name}.f32");
            std::fs::write(&path, &bytes).unwrap_or_else(|e| panic!("write {path}: {e}"));
            eprintln!("dump: {path} ({} inputs x {} neurons)", data.len(), bytes.len() / 4 / data.len().max(1));
        }
        println!("{}", ins.summary(shown));
        for (k, v) in ins.health_metrics() { println!("health {k} {v:.6}"); }
        let c = &ins.cost;
        println!("cost: {} inputs x {} passes; {:.3} ms/input (forward {:.3}, collector {:.3}); collector state {} B ({:.0} B/neuron); probe {} B/input",
            c.inputs, c.passes, c.secs_per_input() * 1e3, c.probe_us as f64 * 1e-3 / c.inputs as f64, c.observe_us as f64 * 1e-3 / c.inputs as f64,
            c.state_bytes, c.state_bytes as f64 / ins.neurons.len() as f64, c.probe_bytes_per_input);
    }
}

/// The Carlsen test (see the module docs). The store key never leaves the
/// store file; the printed line holds counts only.
fn recall(flags: &HashMap<String, String>) {
    if let Some(out) = flags.get("train-encoder") {
        return train_encoder(flags, PathBuf::from(out));
    }
    let num = |k: &str, default: Option<u64>| -> u64 {
        match flags.get(k) {
            Some(v) => v.parse().unwrap_or_else(|_| usage()),
            None => default.unwrap_or_else(|| usage()),
        }
    };
    let pgn = PathBuf::from(flags.get("pgn").cloned().unwrap_or_else(|| usage()));
    let (n, cues, seed) = (num("n", None) as usize, num("cues", None) as usize, num("seed", Some(0)));
    let k = num("k", Some(NEAR_K as u64)) as usize;
    let budget = flags.get("budget").map(|v| v.parse::<usize>().unwrap_or_else(|_| usage()));
    let which = flags.get("decider").cloned().unwrap_or_else(|| usage());
    let t0 = std::time::Instant::now();

    let cache = pgn.with_file_name(format!("recall_store_{n}_{seed}.jsonl"));
    let mut build = serde_json::Value::Null;
    let store = if cache.exists() {
        RecallStore::load(&cache).unwrap_or_else(|e| panic!("{e}"))
    } else {
        let f = std::fs::File::open(&pgn).unwrap_or_else(|e| panic!("open {}: {e}", pgn.display()));
        if pgn.extension().is_some_and(|e| e == "zst") {
            panic!("{} is compressed; decompress it first (zstd -d)", pgn.display());
        }
        let spec = StoreSpec { n, heldout: DEFAULT_HELDOUT, seed, max_scan: None };
        let (store, stats) = RecallStore::from_pgn(std::io::BufReader::new(f), &spec).unwrap_or_else(|e| panic!("{e}"));
        store.save(&cache).unwrap_or_else(|e| panic!("{e}"));
        build = serde_json::json!(stats);
        store
    };
    assert_eq!(store.games.len(), n, "the cached store at {} holds {} games, not {n}", cache.display(), store.games.len());
    let store = std::sync::Arc::new(store);
    let t_store = t0.elapsed().as_secs_f64();

    let t1 = std::time::Instant::now();
    let index = std::sync::Arc::new(PositionIndex::build(&store));
    let domain = ChessRecall::new(store.clone(), index.clone());
    // (bytes, entries) of a budgeted index, measured on the built decider.
    let mut measured: Option<(usize, usize)> = None;
    let mut budgeted = |which: &str| -> Box<dyn Decider<RecallView>> {
        let b = budget.unwrap_or_else(|| {
            eprintln!("--decider {which} needs --budget B");
            usage()
        });
        macro_rules! build {
            ($d:expr) => {{
                let d = $d;
                measured = Some((d.index_bytes(), d.entries()));
                Box::new(d)
            }};
        }
        match which {
            "near-sub" => build!(NearSubDecider::new(store.clone(), &index, k, b, seed)),
            "sketch" => build!(SketchDecider::new(store.clone(), &index, k, b, seed)),
            "ctm-key" => {
                let path = flags.get("encoder").unwrap_or_else(|| {
                    eprintln!("--decider ctm-key needs --encoder PATH");
                    usage()
                });
                let mut m = CtmKey::load(std::path::Path::new(path)).unwrap_or_else(|e| panic!("{e}"));
                if let Some(t) = flags.get("read-tick") {
                    m.read_tick = t.parse().unwrap_or_else(|_| usage());
                    assert!((1..=m.k).contains(&m.read_tick), "--read-tick must be in 1..={}", m.k);
                }
                build!(SketchDecider::with_coder(store.clone(), &index, k, b, seed, Box::new(m), "ctm-key"))
            }
            "learned" => {
                let path = flags.get("encoder").unwrap_or_else(|| {
                    eprintln!("--decider learned needs --encoder PATH");
                    usage()
                });
                let enc = RecallEncoder::load(std::path::Path::new(path)).unwrap_or_else(|e| panic!("{e}"));
                build!(SketchDecider::with_coder(store.clone(), &index, k, b, seed, Box::new(enc), "learned"))
            }
            "episodic" => build!(EpisodicDecider::new(store.clone(), &index, k, b, seed)),
            _ => build!(ChunksDecider::new(store.clone(), &index, k, b, seed)),
        }
    };
    let mut decider: Box<dyn Decider<RecallView>> = match which.as_str() {
        "chance" => Box::new(ChanceDecider::new(store.clone(), seed)),
        "oracle" => Box::new(OracleDecider::new(store.clone(), seed)),
        "exact" => Box::new(ExactDecider::new(store.clone(), &index, seed)),
        "near" => Box::new(NearDecider::new(store.clone(), index.clone(), k, seed)),
        "near-sub" | "sketch" | "episodic" | "chunks" | "learned" | "ctm-key" => budgeted(&which),
        _ => usage(),
    };
    let t_index = t1.elapsed().as_secs_f64();

    // Cues depend on (store, seed, kind) only, so every decider sees the same ones.
    let mut cases = Vec::new();
    for (ki, kind) in KINDS.iter().enumerate() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(modgrad_tasks::mix64(seed ^ ((ki as u64 + 1) << 40)));
        for _ in 0..cues {
            cases.push(domain.cue(&mut rng, kind).unwrap_or_else(|| panic!("the store cannot cue {kind}")));
        }
    }
    // M3c: with a budget, 2,000 `far` cues of their own rng stream.
    let mut far = serde_json::Value::Null;
    if let Some(b) = budget {
        let mut rng = rand::rngs::StdRng::seed_from_u64(modgrad_tasks::mix64(seed ^ (5u64 << 40)));
        let far_cases: Vec<_> = (0..cues)
            .map(|_| domain.cue_far(&mut rng, b).unwrap_or_else(|| panic!("the store cannot cue far at B = {b}")))
            .collect();
        let mean_dist = |m: Option<usize>| -> serde_json::Value {
            let Some(m) = m else { return serde_json::Value::Null };
            let ds: Vec<f64> = far_cases
                .iter()
                .map(|c| {
                    let plies = c.game.as_deref().and_then(|id| store.game(id)).map_or(0, |g| g.plies());
                    held_anchor_plies(plies, m).iter().map(|a| a.abs_diff(c.ply)).min().unwrap_or(0) as f64
                })
                .collect();
            serde_json::json!(ds.iter().sum::<f64>() / ds.len().max(1) as f64)
        };
        let own = match which.as_str() {
            "near-sub" => Some(b / 32),
            "sketch" | "learned" | "ctm-key" => Some(b / 8),
            _ => None,
        };
        far = serde_json::json!({
            "share_of_games_with_a_far_ply": domain.far_share(b),
            "mean_dist_to_near_sub_anchor": mean_dist(Some(b / 32)),
            "mean_dist_to_own_anchor": mean_dist(own),
        });
        cases.extend(far_cases);
    }
    let t2 = std::time::Instant::now();
    let mut facts = Vec::new();
    let mut lines = String::new();
    for c in &cases {
        let mut trace = Trace::new();
        let r = run(&domain, c, decider.as_mut(), Limits { steps: Some(2) }, &mut trace);
        assert_eq!(r.error, None, "a baseline decider cannot fail a cue");
        let mut f = r.outcome.facts;
        f["score"] = serde_json::json!(r.outcome.score);
        lines.push_str(&format!("{f}\n"));
        facts.push(f);
    }
    let t_decide = t2.elapsed().as_secs_f64();

    let void = match (measured, budget) {
        (Some((bytes, _)), Some(b)) => bytes > b * n,
        _ => false,
    };
    let result = serde_json::json!({
        "decider": decider.name(), "n": n, "cues": cues, "seed": seed,
        "index": measured.map(|(bytes, entries)| serde_json::json!({
            "budget": budget, "limit": budget.map(|b| b * n), "bytes": bytes,
            "bytes_per_game": bytes as f64 / n as f64, "entries": entries, "void": void,
        })),
        "store": {
            "games": store.games.len(), "heldout": store.heldout.len(), "players": store.players.len(),
            "event_kinds": store.event_kinds.len(), "anchors": index.anchors.len(), "build": build,
        },
        "far": far,
        "report": tabulate(&facts),
        "secs": { "store": t_store, "index": t_index, "decide": t_decide, "cues_per_sec": facts.len() as f64 / t_decide.max(1e-9) },
    });
    println!("{result}");

    if let Some(dir) = flags.get("out").map(PathBuf::from) {
        std::fs::create_dir_all(&dir).expect("create the output dir");
        let stem = match budget {
            Some(b) if measured.is_some() => format!("recall_{which}_b{b}_n{n}_s{seed}"),
            _ => format!("recall_{which}_n{n}_s{seed}"),
        };
        std::fs::write(dir.join(format!("{stem}.jsonl")), lines).expect("write the per-cue lines");
        std::fs::write(dir.join(format!("{stem}.json")), format!("{result}\n")).expect("write the summary");
    }
    if void {
        eprintln!("VOID: the index is over budget");
        std::process::exit(3);
    }
}

fn write(dir: &std::path::Path, prefix: &str, i: u64, trace: &Trace) {
    let path = dir.join(format!("{prefix}_{i:05}.jsonl"));
    std::fs::write(&path, trace.to_jsonl()).unwrap_or_else(|e| panic!("write {}: {e}", path.display()));
}

/// Train the M3c encoder (carlsen-test.md §11.2) on the training split: the
/// games after the first `n + DEFAULT_HELDOUT` of the store's seeded order,
/// pseudonymised with the cached store's key. The last 500 are a dev set.
fn train_encoder(flags: &HashMap<String, String>, out: PathBuf) {
    let get = |k: &str| flags.get(k).map(|v| v.parse::<f64>().unwrap_or_else(|_| usage()));
    let pgn = PathBuf::from(flags.get("pgn").cloned().unwrap_or_else(|| usage()));
    let n = get("n").map_or(100_000, |v| v as usize);
    let seed = get("seed").map_or(0, |v| v as u64);
    let mut cfg = TrainCfg { seed, ..Default::default() };
    if let Some(v) = get("steps") {
        cfg.steps = v as usize;
    }
    if let Some(v) = get("lr") {
        cfg.lr = v as f32;
    }
    if let Some(v) = get("train-seed") {
        cfg.seed = v as u64;
    }
    if let Some(v) = get("p-same-game") {
        cfg.p_same_game = v;
    }
    if let Some(v) = get("hidden") {
        cfg.hidden = v as usize;
    }
    let t0 = std::time::Instant::now();
    let cache = pgn.with_file_name(format!("recall_store_{n}_{seed}.jsonl"));
    let big = RecallStore::load(&cache).unwrap_or_else(|e| panic!("{e}"));
    let f = std::fs::File::open(&pgn).unwrap_or_else(|e| panic!("open {}: {e}", pgn.display()));
    let spec = StoreSpec { n: n + DEFAULT_HELDOUT, heldout: 200_000, seed, max_scan: None };
    let (rest, stats) = RecallStore::from_pgn_keyed(std::io::BufReader::new(f), &spec, big.pseudonyms()).unwrap_or_else(|e| panic!("{e}"));
    // The order reproduces the store's: the first n are its games, the next its held-out games.
    assert!(rest.games.iter().zip(big.games.iter().chain(&big.heldout)).all(|(a, b)| a.id == b.id), "the seeded order does not reproduce the store's");
    let used: std::collections::HashSet<&str> = big.games.iter().chain(&big.heldout).map(|g| g.id.as_str()).collect();
    let mut ids = std::collections::HashSet::new();
    let mut intern = HashMap::new();
    let all: Vec<TrainGame> = rest
        .heldout
        .iter()
        .filter(|g| !used.contains(g.id.as_str()) && ids.insert(g.id.as_str()))
        .filter_map(|g| TrainGame::new(g, &mut intern))
        .collect();
    assert!(all.len() > 1000, "only {} training games", all.len());
    let (train_games, dev) = all.split_at(all.len() - 500);
    eprintln!("training split: {} games ({} dev), {} players, read in {:.1}s", all.len(), dev.len(), intern.len(), t0.elapsed().as_secs_f64());
    // Diagnostic: the pseudonyms of the players the encoder trains on (one per line).
    if let Some(path) = flags.get("players-out") {
        let seen: std::collections::HashSet<u32> = train_games.iter().flat_map(|g| g.players).collect();
        let mut names: Vec<&String> = intern.iter().filter(|(_, id)| seen.contains(id)).map(|(n, _)| n).collect();
        names.sort();
        std::fs::write(path, names.iter().map(|n| format!("{n}\n")).collect::<String>()).unwrap_or_else(|e| panic!("{path}: {e}"));
    }
    let t1 = std::time::Instant::now();
    if flags.contains_key("ctm") {
        // M3d: the CTM as the encoder (carlsen-test.md §13).
        let size = CtmSize::preset(flags.get("size").map_or("s", |s| s.as_str()));
        let ticks = get("k").map_or(4, |v| v as usize);
        if let Some(v) = get("batch") {
            cfg.batch = v as usize;
        }
        let mut m = train_ctm_key(train_games, size, ticks, &cfg, |step, total, nce, gn| {
            eprintln!("step {step:5}/{} loss {total:.4} infonce {nce:.4} gnorm {gn:.4} ({:.0}s)", cfg.steps, t1.elapsed().as_secs_f64());
        });
        let train_secs = t1.elapsed().as_secs_f64();
        let dev_rep = dev_report(&m, dev, seed);
        m.save(&out).unwrap_or_else(|e| panic!("{e}"));
        println!(
            "{}",
            serde_json::json!({
                "encoder": out.display().to_string(), "kind": "ctm-key", "params": m.n_params(), "size": format!("{:?}", m.size), "k": m.k,
                "cfg": format!("{cfg:?}"), "pairs_seen": cfg.steps * cfg.batch, "train_games": train_games.len(), "dev_games": dev.len(),
                "train_secs": train_secs, "dev": dev_rep,
            })
        );
        return;
    }
    let enc = train_recall_encoder(train_games, &cfg, |step, total, nce, gn| {
        eprintln!("step {step:5}/{} loss {total:.4} infonce {nce:.4} gnorm {gn:.4} ({:.0}s)", cfg.steps, t1.elapsed().as_secs_f64());
    });
    let train_secs = t1.elapsed().as_secs_f64();
    let dev_rep = dev_report(&enc, dev, seed);
    enc.save(&out).unwrap_or_else(|e| panic!("{e}"));
    println!(
        "{}",
        serde_json::json!({
            "encoder": out.display().to_string(), "params": enc.n_params(), "hidden": enc.hidden,
            "cfg": format!("{cfg:?}"), "train_games": train_games.len(), "dev_games": dev.len(),
            "positions_per_game": train_games.iter().map(|g| g.boards.len()).sum::<usize>() as f64 / train_games.len() as f64,
            "players": intern.len(), "build": stats, "train_secs": train_secs, "dev": dev_rep,
        })
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use modgrad_chess::encode::{encode, parse_fen};
    use modgrad_chess::shakmaty::{Color, Position};
    use modgrad_tasks::ctm_inspect::inputs;

    /// The `--positions` side file names the right board for every exemplar id:
    /// re-encoding the row's FEN gives exactly the tokens the model read under
    /// that id, the teacher's move is legal there and is the exemplar's label.
    #[test]
    fn positions_rows_map_ids_to_their_boards() {
        let domain = ChessGame::new(60);
        let cs = cases(&domain, EVAL_SEED, Split::Eval, 4, "random");
        let (_, steps, _) = teacher_steps(&domain, "greedy", 7, &cs);
        let (_, ex, _) = teacher_games(&domain, "greedy", 7, &cs);
        assert!(steps.len() > 40, "{} positions", steps.len());
        // Same examples in the same order as the inspect input.
        let data = inputs(&ex, |e| move_name(e.target), |e| e.tag + 1);
        assert_eq!(data.len(), steps.len());
        let mut ids = std::collections::HashSet::new();
        let mut sides = [0usize; 2];
        for (s, d) in steps.iter().zip(&data) {
            let row = position_row(s);
            assert_eq!(row["id"].as_u64(), Some(d.tag.id));
            assert!(ids.insert(d.tag.id), "duplicate id {}", d.tag.id);
            assert_eq!(row["label"].as_str(), Some(d.tag.label.as_str()));
            assert_eq!(row["step"].as_u64(), Some(d.tag.context as u64));
            let pos = parse_fen(row["fen"].as_str().unwrap()).unwrap();
            let rep = row["repetitions"].as_u64().unwrap() as u8;
            assert_eq!(encode(&pos, rep, true).to_tokens(), d.data.tokens, "id {}", d.tag.id);
            let white = pos.turn() == Color::White;
            assert_eq!(row["side"].as_str(), Some(if white { "white" } else { "black" }));
            sides[!white as usize] += 1;
            assert_eq!(row["fullmove"].as_u64(), Some(pos.fullmoves().get() as u64));
            let m = modgrad_chess::parse_uci(&pos, row["uci"].as_str().unwrap()).expect("the teacher's move is legal");
            assert_eq!(modgrad_chess::vocab::encode_move(pos.turn(), m) as u32, d.data.target);
        }
        // Both colours occur, so the POV mirror is exercised.
        assert!(sides[0] > 0 && sides[1] > 0, "{sides:?}");
    }
}
