//! R1 (docs/design/chess-rl.md): a frozen LM as a chess policy, before any
//! RL. It scores every legal move (" {SAN}") after a FEN prompt and plays
//! the argmax; Stockfish's `Judge` rewards it as in R0b.
//!
//!   STOCKFISH_BIN=… r1_lm_policy --fens FILE.jsonl [--model HuggingFaceTB/SmolLM2-360M] [--n 300] [--pool 8]

use std::sync::Arc;

use modgrad_chess::engine::{find_stockfish, EngineConfig, UciEngine};
use modgrad_chess::eval::{EvalFactory, EvalPool, Evaluator};
use modgrad_chess::judge::Judge;
use modgrad_lm_memory_bench::carried::{self, load_reader};
use shakmaty::san::San;
use shakmaty::{Chess, Color, Move, Position};

fn main() {
    let v: Vec<String> = std::env::args().skip(1).collect();
    let val = |k: &str| v.iter().position(|a| a == k).and_then(|i| v.get(i + 1).cloned());
    let fens = val("--fens").expect("--fens");
    let model = val("--model").unwrap_or_else(|| "HuggingFaceTB/SmolLM2-360M".into());
    let n: usize = val("--n").map_or(300, |x| x.parse().unwrap());
    let pool_n: usize = val("--pool").map_or(8, |x| x.parse().unwrap());
    rayon::ThreadPoolBuilder::new().num_threads(pool_n).build_global().expect("rayon");
    let sf = find_stockfish().expect("set STOCKFISH_BIN");
    let factory: EvalFactory = Arc::new(move || Ok(Box::new(UciEngine::start(EngineConfig::new(sf.clone()))?) as Box<dyn Evaluator>));
    let pool = EvalPool::new(factory);
    let jf = Judge { mistake_drop: 0.05, ..Judge::new(20_000) };
    let jd = Judge { mistake_drop: 0.05, ..Judge::new(1_000_000) };

    // R0b's selection: real positions, best wp in [0.2, 0.8], first n.
    let mut pos: Vec<(String, Chess)> = std::fs::read_to_string(&fens).expect("fens").lines().filter_map(|l| {
        let j: serde_json::Value = serde_json::from_str(l).ok()?;
        let f = j["fen"].as_str()?.to_string();
        let fen: shakmaty::fen::Fen = f.parse().ok()?;
        let p: Chess = fen.into_position(shakmaty::CastlingMode::Standard).ok()?;
        (!p.is_game_over()).then_some((f, p))
    }).collect();
    let wp: Vec<f64> = pool.par_map(&pos, |ev, (_, p)| jf.suggestions(ev, p, 1).map(|s| s[0].wp)).expect("pool").into_iter().map(|r| r.expect("engine")).collect();
    pos = pos.into_iter().zip(wp).filter(|(_, w)| (0.2..=0.8).contains(w)).map(|(p, _)| p).take(n).collect();
    eprintln!("{} balanced positions", pos.len());

    let (lm, _) = load_reader(&model, true);
    let mut moves: Vec<Move> = Vec::new();
    let mut ent = 0.0f64;
    for (i, (fen, p)) in pos.iter().enumerate() {
        if carried::user_playing() { eprintln!("dota2 is running: stopping"); std::process::exit(3); }
        let legal: Vec<Move> = p.legal_moves().into_iter().collect();
        let sans: Vec<String> = legal.iter().map(|m| San::from_move(p, *m).to_string()).collect();
        let side = if p.turn() == Color::White { "White" } else { "Black" };
        let ctx = format!("Chess position (FEN): {fen}\n");
        let sc = carried::score_context(&lm, &ctx, &[(format!("{side} to move. The best move is"), sans.clone())]).remove(0).sum;
        let m = sc.iter().copied().fold(f32::MIN, f32::max);
        let z: f64 = sc.iter().map(|x| ((x - m) as f64).exp()).sum();
        ent += -sc.iter().map(|x| { let q = ((x - m) as f64).exp() / z; if q > 0.0 { q * q.ln() } else { 0.0 } }).sum::<f64>() / (legal.len() as f64).ln().max(1e-9);
        moves.push(legal[carried::argmax(&sc)]);
        if i % 50 == 0 { eprintln!("{i}/{}: {} chose {}", pos.len(), fen, sans[carried::argmax(&sc)]); }
    }
    let pairs: Vec<(Chess, Move)> = pos.iter().map(|(_, p)| p.clone()).zip(moves.iter().copied()).collect();
    let f: Vec<f64> = pool.par_map(&pairs, |ev, (p, m)| jf.audit(ev, p, *m).map(|a| a.drop)).expect("pool").into_iter().map(|r| r.expect("audit")).collect();
    let d: Vec<f64> = pool.par_map(&pairs, |ev, (p, m)| jd.audit(ev, p, *m).map(|a| a.drop)).expect("pool").into_iter().map(|r| r.expect("audit")).collect();
    let rate = |x: &[f64]| x.iter().filter(|&&y| y < 0.05).count() as f64 / x.len() as f64;
    let mean = |x: &[f64]| x.iter().sum::<f64>() / x.len() as f64;
    println!("R1 | {model} | {} balanced real positions | reward fast {:.3} deep {:.3} | mean drop fast {:.3} deep {:.3} | normalised choice entropy {:.3} (1 = uniform over legal moves)",
        pos.len(), rate(&f), rate(&d), mean(&f), mean(&d), ent / pos.len() as f64);
}
