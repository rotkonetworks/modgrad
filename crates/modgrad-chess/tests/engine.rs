//! UCI wrapper tests: mock engine (always) + real Stockfish (skipped if absent).

use modgrad_chess::encode::parse_fen;
use modgrad_chess::engine::{EngineConfig, UciEngine, find_stockfish};
use modgrad_chess::eval::{Evaluator, Query, Score};
use modgrad_chess::judge::{Judge, Stop};
use modgrad_chess::{parse_uci, uci_str};
use shakmaty::Chess;
use std::time::{Duration, Instant};

fn mock(opts: &[(&str, &str)]) -> UciEngine {
    let mut cfg = EngineConfig::new(env!("CARGO_BIN_EXE_mock_uci"));
    cfg.timeout = Duration::from_millis(1500);
    for (k, v) in opts {
        cfg = cfg.option(k, v);
    }
    UciEngine::start(cfg).unwrap()
}

#[test]
fn mock_basic_multipv_searchmoves() {
    let mut e = mock(&[]);
    assert_eq!(e.name(), "mock-material");
    let pos = parse_fen("4k3/8/8/3q4/8/8/8/3RK3 w - - 0 1").unwrap();
    let a = e.analyse(&pos, &Query::nodes(10).multipv(3)).unwrap();
    assert_eq!(a.lines.len(), 3);
    assert_eq!(uci_str(a.bestmove.unwrap()), "d1d5");
    let idle = parse_uci(&pos, "e1f1").unwrap();
    let a = e.analyse(&pos, &Query::nodes(10).searchmoves(vec![idle])).unwrap();
    assert_eq!(a.bestmove, Some(idle));
    assert!(matches!(a.lines[0].score, Score::Cp(c) if c < -500));
}

#[test]
fn mock_crash_restarts() {
    let mut e = mock(&[("CrashOnGo", "2")]);
    let pos = Chess::default();
    e.analyse(&pos, &Query::nodes(10)).unwrap();
    // 2nd go crashes the process; the wrapper restarts and retries.
    let a = e.analyse(&pos, &Query::nodes(10)).unwrap();
    assert!(a.bestmove.is_some());
    assert_eq!(e.restarts, 1);
    // The restarted process has CrashOnGo=2 again (options re-sent), so the 2nd go after restart crashes too.
    e.analyse(&pos, &Query::nodes(10)).unwrap();
    assert_eq!(e.restarts, 2);
}

#[test]
fn mock_hang_times_out_and_restarts() {
    let mut e = mock(&[("HangOnGo", "1")]);
    let pos = Chess::default();
    let t = Instant::now();
    // 1st go hangs (ignores stop) -> timeout + grace -> kill/restart -> retry hangs again
    // on the fresh process's 1st go -> error surfaces.
    let r = e.analyse(&pos, &Query::nodes(10));
    assert!(r.is_err());
    assert!(t.elapsed() < Duration::from_secs(10));
    assert!(e.restarts >= 1);
}

#[test]
fn mock_judge_blundercheck() {
    let mut e = mock(&[]);
    let j = Judge::new(10);
    let pos = parse_fen("4k3/8/8/3q4/8/8/8/3RK3 w - - 0 1").unwrap();
    let bc = j.blundercheck(&mut e, &pos, &["d1d5".into(), "e8e7".into(), "e1f1".into(), "nonsense".into()]).unwrap();
    assert_eq!(bc.stop, Stop::Illegal { ply: 3 });
    assert_eq!(bc.accepted.len(), 3);
}

fn stockfish() -> Option<UciEngine> {
    let p = find_stockfish()?;
    let mut cfg = EngineConfig::new(p);
    cfg.threads = 1;
    cfg.hash_mb = 16;
    Some(UciEngine::start(cfg).expect("stockfish start"))
}

#[test]
fn stockfish_smoke_and_determinism() {
    let Some(mut sf) = stockfish() else {
        eprintln!("stockfish not found; skipping");
        return;
    };
    assert!(sf.id_name.starts_with("Stockfish"), "{}", sf.id_name);
    // Mate in one.
    let pos = parse_fen("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1").unwrap();
    let a = sf.analyse(&pos, &Query::nodes(2000)).unwrap();
    assert_eq!(uci_str(a.bestmove.unwrap()), "a1a8");
    assert_eq!(a.lines[0].score, Score::Mate(1));
    // Independent queries (hash cleared) at a fixed node budget are reproducible.
    let pos = Chess::default();
    let q = Query::nodes(5000).multipv(3);
    let a1 = sf.analyse(&pos, &q).unwrap();
    let _ = sf.analyse(&parse_fen("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3").unwrap(), &q).unwrap();
    let a2 = sf.analyse(&pos, &q).unwrap();
    assert_eq!(a1.lines.len(), 3);
    let s = |a: &modgrad_chess::eval::Analysis| a.lines.iter().map(|l| (l.score, l.pv_uci.clone())).collect::<Vec<_>>();
    assert_eq!(s(&a1), s(&a2));
    assert!(a1.lines[0].wdl.is_some(), "UCI_ShowWDL should be on");
}

#[test]
fn stockfish_judge() {
    let Some(mut sf) = stockfish() else {
        return;
    };
    let j = Judge::new(1000);
    let pos = parse_fen("4k3/8/8/3q4/8/8/8/3RK3 w - - 0 1").unwrap();
    let a = j.audit(&mut sf, &pos, parse_uci(&pos, "e1f1").unwrap()).unwrap();
    assert!(a.is_mistake, "{a:?}");
    assert!(!j.is_mistake(&mut sf, &pos, parse_uci(&pos, "d1d5").unwrap()).unwrap());
}
