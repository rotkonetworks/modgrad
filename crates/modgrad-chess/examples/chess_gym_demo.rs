//! End-to-end smoke run of the chess gym:
//!   1. self-play games (random + greedy baselines)
//!   2. a verified QA curriculum dump (JSONL)
//!   3. Elo of the baselines vs anchored opponents (+ optional SF ladder re-calibration)
//!   4. Stockfish rollout regret of the baselines
//!   5. trace faithfulness eval (stub policy)
//!   6. a search-distillation batch on on-policy roots with the greedy stand-in
//!
//! cargo run -p modgrad-chess --release --example chess_gym_demo -- \
//!     [--games 40] [--qa 1000] [--rounds 2] [--calibrate] [--out data/chess]
//! Needs Stockfish (STOCKFISH_BIN or tools/stockfish/...) for steps 3, 4, 6.

use modgrad_chess::curriculum::{self, PositionPool};
use modgrad_chess::distill::{DistillConfig, Outcome, mine_batch, on_policy_roots};
use modgrad_chess::elo::{self, Match, Player, PolicyFactory, QUEEN_SF_ANCHORS};
use modgrad_chess::engine::{EngineConfig, UciEngine, find_stockfish};
use modgrad_chess::eval::{EvalPool, Evaluator};
use modgrad_chess::faithfulness::trace_intervention_eval;
use modgrad_chess::judge::Judge;
use modgrad_chess::policy::{EnginePolicy, GreedyMaterial, Policy, RandomPolicy, TracedGreedy};
use std::collections::HashMap;
use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

fn arg<T: std::str::FromStr>(name: &str, default: T) -> T {
    let a: Vec<String> = std::env::args().collect();
    a.iter().position(|x| x == name).and_then(|i| a.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(default)
}
fn flag(name: &str) -> bool {
    std::env::args().any(|x| x == name)
}

fn sf_player(path: &PathBuf, nodes: u64) -> Player {
    let path = path.clone();
    let name = format!("stockfish_n{nodes}");
    let label = name.clone();
    Player::new(
        name,
        Arc::new(move |_| {
            let mut cfg = EngineConfig::new(path.clone());
            cfg.hash_mb = 64; // Queen eval/engines.py: Threads 1, Hash 64
            Box::new(EnginePolicy::new(Box::new(UciEngine::start(cfg).expect("start stockfish")), nodes, label.clone())) as Box<dyn Policy>
        }),
    )
}

fn print_ratings(title: &str, r: &std::collections::BTreeMap<String, elo::Rating>) {
    println!("  {title}");
    let mut v: Vec<_> = r.iter().collect();
    v.sort_by(|a, b| a.1.elo.partial_cmp(&b.1.elo).unwrap());
    for (n, x) in v {
        let ci = match (x.ci95_low, x.ci95_high) {
            (Some(l), Some(h)) => format!("[{l:.0}, {h:.0}]"),
            _ => String::new(),
        };
        let tag = if x.anchored { " (anchor)" } else if x.at_boundary { " (at grid boundary: bound only)" } else { "" };
        println!("    {n:<24} {:>7.1} {ci}{tag}", x.elo);
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Shared machine: cap parallelism (and thus Stockfish processes per pool) unless set explicitly.
    if std::env::var("RAYON_NUM_THREADS").is_err() {
        rayon::ThreadPoolBuilder::new().num_threads(6).build_global()?;
    }
    let n_games: usize = arg("--games", 40);
    let n_qa: usize = arg("--qa", 1000);
    let rounds: usize = arg("--rounds", 2);
    let out = PathBuf::from(arg("--out", String::from("data/chess")));
    std::fs::create_dir_all(&out)?;
    let t_all = Instant::now();

    let random: PolicyFactory = Arc::new(|s| Box::new(RandomPolicy::new(s)) as Box<dyn Policy>);
    let greedy: PolicyFactory = Arc::new(|s| Box::new(GreedyMaterial::new(s)) as Box<dyn Policy>);

    // 1. self-play
    let t = Instant::now();
    let mut games = curriculum::self_play_games(n_games / 2, &random, 300, 1);
    games.extend(curriculum::self_play_games(n_games - n_games / 2, &greedy, 300, 2));
    let plies: usize = games.iter().map(|g| g.moves.len()).sum();
    println!("[1] self-play: {} games, {} plies in {:.1} ms", games.len(), plies, t.elapsed().as_secs_f64() * 1e3);

    // 2. curriculum
    let t = Instant::now();
    let pool = PositionPool::new(games);
    let t_pool = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let items = curriculum::generate(&pool, n_qa, 42);
    let t_gen = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let ok = items.iter().filter(|i| curriculum::verify(i).unwrap_or(false)).count();
    let t_ver = t.elapsed().as_secs_f64();
    let path = out.join("curriculum.jsonl");
    let mut f = std::io::BufWriter::new(std::fs::File::create(&path)?);
    for it in &items {
        writeln!(f, "{}", serde_json::to_string(it)?)?;
    }
    f.flush()?;
    let mut by_stage: HashMap<String, usize> = HashMap::new();
    for it in &items {
        *by_stage.entry(format!("{:?}", it.stage)).or_default() += 1;
    }
    println!(
        "[2] curriculum: pool {} (built {:.2}s); generated {} items in {:.3}s ({:.0} items/s), verified {}/{} in {:.3}s -> {}",
        pool.stats(), t_pool, items.len(), t_gen, items.len() as f64 / t_gen, ok, items.len(), t_ver, path.display()
    );
    println!("    by stage: {by_stage:?}");
    let t = Instant::now();
    let big = curriculum::generate(&pool, 100_000, 7);
    let tg = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let nv = big.iter().filter(|i| curriculum::verify(i).unwrap_or(false)).count();
    let tv = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let bytes: usize = big.iter().map(|i| serde_json::to_string(i).unwrap().len() + 1).sum();
    let ts = t.elapsed().as_secs_f64();
    println!(
        "    throughput: 100k items generated in {tg:.2}s ({:.0}/s, rayon), verified {nv} single-threaded in {tv:.2}s, serialised {:.1} MB in {ts:.2}s",
        big.len() as f64 / tg,
        bytes as f64 / 1e6
    );

    // 5. faithfulness (no engine needed)
    let held: Vec<shakmaty::Chess> = pool.games.iter().flat_map(|g| g.positions().into_iter().skip(10).step_by(15)).take(200).collect();
    let fr = trace_intervention_eval(&mut TracedGreedy, &held);
    let fg = trace_intervention_eval(&mut GreedyMaterial::new(0), &held);
    println!("[5] faithfulness: {}", serde_json::to_string(&fr)?);
    println!("    {}", serde_json::to_string(&fg)?);

    let Some(sf_path) = find_stockfish() else {
        println!("Stockfish not found: skipping Elo, regret and distillation.");
        return Ok(());
    };
    println!("    stockfish: {}", sf_path.display());

    // 3. Elo
    let t = Instant::now();
    let p_random = Player::new("random_legal", random.clone());
    let p_greedy = Player::new("greedy_material_1ply", greedy.clone());
    let sf: HashMap<u64, Player> = [1u64, 10, 100, 1000, 3000].iter().map(|&n| (n, sf_player(&sf_path, n))).collect();
    let openings = elo::match_openings();
    let pair = |a: &Player, b: &Player| {
        let r = elo::play_match(a, b, &openings, rounds, elo::MAX_PLIES);
        println!("    {:<22} vs {:<18} {:>5.1}/{}", r.a, r.b, r.score_a, r.games);
        Match { a: r.a, b: r.b, score_a: r.score_a, games: r.games }
    };
    let matches = vec![
        pair(&p_greedy, &p_random),
        pair(&p_greedy, &sf[&10]),
        pair(&p_greedy, &sf[&100]),
        pair(&p_random, &sf[&10]),
    ];
    let mut anchors: HashMap<String, f64> = QUEEN_SF_ANCHORS.iter().map(|(n, _, e)| (n.to_string(), *e)).collect();
    anchors.insert("random_legal".into(), 0.0);
    let ratings = elo::fit_elos(&matches, &anchors);
    println!("[3] Elo ({} games/pairing, Queen anchors, random_legal = 0) in {:.1}s", openings.len() * 2 * rounds, t.elapsed().as_secs_f64());
    print_ratings("baselines vs fixed anchors:", &ratings);

    if flag("--calibrate") {
        let t = Instant::now();
        let ladder: Vec<&Player> = vec![&p_random, &p_greedy, &sf[&1], &sf[&10], &sf[&100], &sf[&1000], &sf[&3000]];
        let mut ms = vec![pair(&sf[&1], &p_random), pair(&sf[&10], &p_greedy)];
        for w in ladder.windows(2) {
            ms.push(pair(w[1], w[0]));
            w[0].release(); // last use of the lower rung: shut its engines down (as Queen's ladder does)
        }
        let r = elo::fit_elos(&ms, &HashMap::from([("random_legal".to_string(), 0.0)]));
        print_ratings(&format!("SF19 ladder re-fit (only random_legal anchored), {:.1}s:", t.elapsed().as_secs_f64()), &r);
        std::fs::write(out.join("ladder_sf19.json"), serde_json::to_string_pretty(&serde_json::json!({"matches": ms, "ratings": r}))?)?;
    }
    for p in sf.values() {
        p.release();
    }

    // Oracle pool for regret + distillation.
    let oracle_nodes: u64 = arg("--oracle-nodes", 20_000);
    let sfp = sf_path.clone();
    let epool = EvalPool::new(Arc::new(move || {
        let cfg = EngineConfig::new(sfp.clone());
        Ok(Box::new(UciEngine::start(cfg)?) as Box<dyn Evaluator>)
    }));
    let judge = Judge::new(oracle_nodes);

    // 4. rollout regret on held-out positions (from SF n100 self-play, a different source than the policies' own games)
    let t = Instant::now();
    let sfmake: PolicyFactory = {
        let p = sf_path.clone();
        Arc::new(move |_| {
            let cfg = EngineConfig::new(p.clone());
            Box::new(EnginePolicy::new(Box::new(UciEngine::start(cfg).unwrap()), 100, "sf100")) as Box<dyn Policy>
        })
    };
    let candidates = on_policy_roots(&sfmake, 16, 100, 8, 6, 77);
    let held_out: Vec<_> = elo::filter_balanced(&epool, &judge, &candidates, 0.25, 0.75)?.into_iter().take(64).collect();
    let n_moves: usize = arg("--regret-moves", 4);
    for p in [&p_random, &p_greedy] {
        let r = elo::rollout_regret(p, &epool, &judge, &held_out, n_moves)?;
        println!("[4] regret {}", serde_json::to_string(&r)?);
    }
    println!(
        "    ({} balanced held-out positions (engine wp in [0.25, 0.75]) of {} from SF n100 self-play, {} policy moves each, judge nodes {}, {:.1}s)",
        held_out.len(), candidates.len(), n_moves, oracle_nodes, t.elapsed().as_secs_f64()
    );

    // 6. distillation on on-policy roots
    let t = Instant::now();
    let n_roots: usize = arg("--roots", 24);
    let roots: Vec<_> = on_policy_roots(&greedy, 6, 160, 8, 6, 5).into_iter().take(n_roots).collect();
    let (outs, st) = mine_batch(&p_greedy, &epool, &judge, &DistillConfig::default(), &roots)?;
    let path = out.join("distill.jsonl");
    let mut f = std::io::BufWriter::new(std::fs::File::create(&path)?);
    for o in &outs {
        if let Outcome::Accepted(r) = o {
            writeln!(f, "{}", serde_json::to_string(r)?)?;
        }
    }
    f.flush()?;
    println!("[6] distillation ({} on-policy roots, oracle nodes {}) in {:.1}s -> {}", roots.len(), oracle_nodes, t.elapsed().as_secs_f64(), path.display());
    println!("{}", serde_json::to_string_pretty(&st)?);
    println!("total {:.1}s", t_all.elapsed().as_secs_f64());
    Ok(())
}
