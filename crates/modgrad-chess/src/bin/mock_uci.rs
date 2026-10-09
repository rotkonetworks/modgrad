//! Minimal UCI engine for tests: material negamax (depth 2) with MultiPV and
//! searchmoves. Fault injection via options:
//!   `setoption name CrashOnGo value N`  -> exit(3) on the N-th `go` (1-based)
//!   `setoption name HangOnGo value N`   -> on the N-th `go`, never reply (ignores `stop`)
//! Counters are per process, so a restarted process starts clean.

use modgrad_chess::eval::{Evaluator, MaterialSearch, Query, Score};
use modgrad_chess::{encode::parse_fen, parse_uci, uci_str};
use shakmaty::{Chess, Position};
use std::io::{BufRead, Write};

fn main() {
    let stdin = std::io::stdin();
    let mut out = std::io::stdout();
    let mut pos = Chess::default();
    let mut multipv = 1u32;
    let (mut crash_on, mut hang_on, mut gos) = (0u32, 0u32, 0u32);
    let mut hung = false;
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        let toks: Vec<&str> = line.split_whitespace().collect();
        if hung {
            if toks.first() == Some(&"quit") {
                return;
            }
            continue;
        }
        match toks.first().copied() {
            Some("uci") => {
                writeln!(out, "id name mock-material").unwrap();
                writeln!(out, "id author modgrad").unwrap();
                writeln!(out, "option name Hash type spin default 1 min 1 max 1024").unwrap();
                writeln!(out, "option name Threads type spin default 1 min 1 max 1").unwrap();
                writeln!(out, "option name MultiPV type spin default 1 min 1 max 256").unwrap();
                writeln!(out, "option name Clear Hash type button").unwrap();
                writeln!(out, "option name CrashOnGo type spin default 0 min 0 max 1000").unwrap();
                writeln!(out, "option name HangOnGo type spin default 0 min 0 max 1000").unwrap();
                writeln!(out, "uciok").unwrap();
            }
            Some("isready") => writeln!(out, "readyok").unwrap(),
            Some("setoption") => {
                let s = line.as_str();
                let name = s.split(" name ").nth(1).map(|r| r.split(" value").next().unwrap_or(r).trim().to_string());
                let val = s.split(" value ").nth(1).map(|v| v.trim().to_string());
                match (name.as_deref(), val) {
                    (Some("MultiPV"), Some(v)) => multipv = v.parse().unwrap_or(1),
                    (Some("CrashOnGo"), Some(v)) => crash_on = v.parse().unwrap_or(0),
                    (Some("HangOnGo"), Some(v)) => hang_on = v.parse().unwrap_or(0),
                    _ => {}
                }
            }
            Some("position") => {
                let rest = line.trim_start_matches("position").trim();
                let (base, moves) = match rest.split_once(" moves ") {
                    Some((b, m)) => (b, m.split_whitespace().collect::<Vec<_>>()),
                    None => (rest, vec![]),
                };
                pos = if base.starts_with("startpos") {
                    Chess::default()
                } else {
                    parse_fen(base.trim_start_matches("fen").trim()).unwrap_or_default()
                };
                for u in moves {
                    if let Some(m) = parse_uci(&pos, u) {
                        pos.play_unchecked(m);
                    }
                }
            }
            Some("go") => {
                gos += 1;
                if gos == crash_on {
                    std::process::exit(3);
                }
                if gos == hang_on {
                    hung = true;
                    continue;
                }
                let mut sm = vec![];
                if let Some(i) = toks.iter().position(|&t| t == "searchmoves") {
                    for u in &toks[i + 1..] {
                        if let Some(m) = parse_uci(&pos, u) {
                            sm.push(m);
                        } else {
                            break;
                        }
                    }
                }
                let mut s = MaterialSearch { depth: 2 };
                let q = Query::nodes(1).multipv(multipv).searchmoves(sm);
                let a = s.analyse(&pos, &q).unwrap();
                for (i, l) in a.lines.iter().enumerate() {
                    let sc = match l.score {
                        Score::Cp(c) => format!("cp {c}"),
                        Score::Mate(m) => format!("mate {m}"),
                    };
                    let pv: Vec<String> = l.pv.iter().map(|m| uci_str(*m)).collect();
                    writeln!(out, "info depth 2 multipv {} score {sc} nodes {} pv {}", i + 1, a.nodes, pv.join(" ")).unwrap();
                }
                match a.bestmove {
                    Some(m) => writeln!(out, "bestmove {}", uci_str(m)).unwrap(),
                    None => writeln!(out, "bestmove (none)").unwrap(),
                }
            }
            Some("quit") => return,
            _ => {}
        }
        out.flush().unwrap();
    }
}
