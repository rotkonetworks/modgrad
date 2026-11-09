//! R0 (docs/design/chess-rl.md): the RL reward measured end to end.
//! Policies BEST / GREEDY / RANDOM on seeded random-playout positions,
//! audited by Stockfish (`Judge::audit`) at a fast and a deep node budget.
//!
//!   STOCKFISH_BIN=… reward_check [--positions 300] [--fast 20000] [--deep 1000000] [--pool 16]
//!                                [--fens FILE.jsonl --balanced]   # R0b: real positions ("fen" field), kept if
//!                                                                 # the fast verifier's best wp is in [0.2, 0.8]
//!                                [--uci-policy NAME=PATH[,Option=value...]]... [--uci-nodes 1]
//!                                # R1b: UCI engines as extra policies (one engine each, serial), e.g.
//!                                # LEELA-BT4=/path/lc0,WeightsFile=/path/net.pb.gz,Threads=8

use std::sync::Arc;
use std::time::Instant;

use modgrad_chess::engine::{find_stockfish, EngineConfig, UciEngine};
use modgrad_chess::eval::{EvalFactory, EvalPool, Evaluator, MaterialSearch, Query};
use modgrad_chess::judge::Judge;
use rand::{rngs::StdRng, Rng, SeedableRng};
use shakmaty::{Chess, Move, Position};

const DROP: f64 = 0.05;

fn positions(n: usize) -> Vec<Chess> {
    let mut rng = StdRng::seed_from_u64(20261109);
    let mut out = Vec::new();
    while out.len() < n {
        let plies = rng.random_range(8..=60);
        let mut p = Chess::default();
        let mut ok = true;
        for _ in 0..plies {
            let ms = p.legal_moves();
            if ms.is_empty() { ok = false; break; }
            let m = ms[rng.random_range(0..ms.len())];
            p = p.play(m).unwrap();
        }
        if ok && !p.is_game_over() { out.push(p); }
    }
    out
}

fn main() {
    let v: Vec<String> = std::env::args().skip(1).collect();
    let val = |k: &str, d: u64| v.iter().position(|a| a == k).and_then(|i| v.get(i + 1)).map_or(d, |x| x.parse().unwrap());
    let (n, fast, deep, pool_n) = (val("--positions", 300) as usize, val("--fast", 20_000), val("--deep", 1_000_000), val("--pool", 16) as usize);
    let sf = find_stockfish().expect("set STOCKFISH_BIN");
    let factory: EvalFactory = Arc::new(move || Ok(Box::new(UciEngine::start(EngineConfig::new(sf.clone()))?) as Box<dyn Evaluator>));
    // The pool grows to rayon's thread count: RAYON_NUM_THREADS = --pool.
    rayon::ThreadPoolBuilder::new().num_threads(pool_n).build_global().expect("rayon");
    let pool = EvalPool::new(factory.clone());
    let fens = v.iter().position(|a| a == "--fens").and_then(|i| v.get(i + 1)).cloned();
    let balanced = v.iter().any(|a| a == "--balanced");
    let mut pos: Vec<Chess> = match &fens {
        None => positions(n),
        Some(f) => std::fs::read_to_string(f).expect("fens").lines().filter_map(|l| {
            let j: serde_json::Value = serde_json::from_str(l).ok()?;
            let fen: shakmaty::fen::Fen = j["fen"].as_str()?.parse().ok()?;
            let p: Chess = fen.into_position(shakmaty::CastlingMode::Standard).ok()?;
            (!p.is_game_over()).then_some(p)
        }).collect(),
    };
    let mut rng = StdRng::seed_from_u64(7);
    let jf = Judge { mistake_drop: DROP, ..Judge::new(fast) };
    if balanced {
        let wp: Vec<f64> = pool.par_map(&pos, |ev, p| jf.suggestions(ev, p, 1).map(|s| s[0].wp)).expect("pool").into_iter().map(|r| r.expect("engine")).collect();
        let before = pos.len();
        pos = pos.into_iter().zip(wp).filter(|(_, w)| (0.2..=0.8).contains(w)).map(|(p, _)| p).collect();
        eprintln!("balanced filter: {} of {before} positions have best wp in [0.2, 0.8]", pos.len());
    }
    pos.truncate(n);
    let n = pos.len();
    let jd = Judge { mistake_drop: DROP, ..Judge::new(deep) };

    // Policies' moves. BEST = the fast verifier's own top move.
    let t0 = Instant::now();
    let best: Vec<Move> = pool.par_map(&pos, |ev, p| jf.suggestions(ev, p, 1).map(|s| s[0].mv)).expect("pool").into_iter().map(|r| r.expect("engine")).collect();
    let greedy: Vec<Move> = pos.iter().map(|p| { let mut ms = MaterialSearch { depth: 2 }; ms.analyse(p, &Query::nodes(1)).unwrap().bestmove.unwrap() }).collect();
    let random: Vec<Move> = pos.iter().map(|p| { let ms = p.legal_moves(); ms[rng.random_range(0..ms.len())] }).collect();
    eprintln!("moves chosen in {:.1}s", t0.elapsed().as_secs_f32());
    // R1b: extra UCI policies at --uci-nodes (1 = the network's policy argmax for lc0).
    let uci_nodes = val("--uci-nodes", 1);
    let mut extra: Vec<(String, Vec<Move>)> = Vec::new();
    for (i, a) in v.iter().enumerate() {
        if a != "--uci-policy" { continue; }
        let spec = v.get(i + 1).expect("--uci-policy NAME=PATH[,Option=value...]");
        let (name, rest) = spec.split_once('=').expect("NAME=PATH");
        let mut parts = rest.split(',');
        let mut cfg = EngineConfig::new(parts.next().unwrap());
        for o in parts { let (k, val) = o.split_once('=').expect("Option=value"); cfg = cfg.option(k, val); }
        let mut e = UciEngine::start(cfg).expect("uci policy engine");
        let t = Instant::now();
        let mv: Vec<Move> = pos.iter().map(|p| {
            let m = e.analyse(p, &Query::nodes(uci_nodes)).expect("uci policy").bestmove.expect("bestmove");
            assert!(p.is_legal(m), "{name} returned an illegal move");
            m
        }).collect();
        eprintln!("{name}: {} moves in {:.1}s", mv.len(), t.elapsed().as_secs_f32());
        extra.push((name.to_string(), mv));
    }

    let mut lines = vec![format!("R0 | {n} positions | fast {fast} nodes, deep {deep} nodes | reward = drop < {DROP} | pool {}", pool.size())];
    let mut policies: Vec<(&str, &Vec<Move>)> = vec![("BEST", &best), ("GREEDY", &greedy), ("RANDOM", &random)];
    policies.extend(extra.iter().map(|(n, m)| (n.as_str(), m)));
    for (name, mv) in policies {
        let pairs: Vec<(Chess, Move)> = pos.iter().cloned().zip(mv.iter().copied()).collect();
        let t = Instant::now();
        let f: Vec<f64> = pool.par_map(&pairs, |ev, (p, m)| jf.audit(ev, p, *m).map(|a| a.drop)).expect("pool").into_iter().map(|r| r.expect("audit")).collect();
        let tf = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let d: Vec<f64> = pool.par_map(&pairs, |ev, (p, m)| jd.audit(ev, p, *m).map(|a| a.drop)).expect("pool").into_iter().map(|r| r.expect("audit")).collect();
        let td = t.elapsed().as_secs_f64();
        let rate = |x: &[f64]| x.iter().filter(|&&y| y < DROP).count() as f64 / x.len() as f64;
        let mean = |x: &[f64]| x.iter().sum::<f64>() / x.len() as f64;
        let flips = f.iter().zip(&d).filter(|(a, b)| (**a < DROP) != (**b < DROP)).count() as f64 / n as f64;
        lines.push(format!("{name:10} reward fast {:.3} deep {:.3} | mean drop fast {:.3} deep {:.3} | label flips fast vs deep {:.1}% | audits/s pooled fast {:.1} deep {:.2}",
            rate(&f), rate(&d), mean(&f), mean(&d), 100.0 * flips, n as f64 / tf, n as f64 / td));
        eprintln!("{}", lines.last().unwrap());
    }

    // Determinism: the fast audit twice on 50 positions, fresh engine.
    let mut e = factory().expect("engine");
    let same = (0..50.min(n)).all(|i| {
        let a = jf.audit(e.as_mut(), &pos[i], random[i]).unwrap().drop;
        let b = jf.audit(e.as_mut(), &pos[i], random[i]).unwrap().drop;
        a == b
    });
    // Single-engine throughput.
    let t = Instant::now();
    for i in 0..20.min(n) { jf.audit(e.as_mut(), &pos[i], random[i]).unwrap(); }
    lines.push(format!("determinism (50 repeated fast audits identical): {same} | single engine fast audits/s {:.1}", 20.min(n) as f64 / t.elapsed().as_secs_f64()));
    let s = lines.join("\n");
    println!("{s}");
}
