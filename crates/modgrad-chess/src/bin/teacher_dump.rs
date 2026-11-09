//! D1 teacher dump (docs/design/chess-distill.md, item 2): an lc0 net's raw
//! policy over every legal move, at one node, for each position of a jsonl
//! file (`fen` + `history` FENs, Queen's HCE format).
//!
//!   teacher_dump --fens train.jsonl --exclude eval.jsonl --lc0 PATH --weights NET.pb.gz
//!                [--threads 4] [--limit N] [--resume] --out teacher.jsonl
//!
//! Input rows are either Queen's HCE objects {fen, history} or Queen's Lichess
//! pool windows `[root_fen, [uci moves], final_fen]` (history = the root and
//! every position before the final one). Final positions are deduplicated
//! (first four FEN fields). The dump stops cleanly (output flushed, a note on
//! stderr) if `dota2` starts: the user's machine comes first. `--resume`
//! appends to an existing `--out`, skipping the positions already in it.
//!
//! - The history FENs are turned back into moves (the legal move from each FEN
//!   to the next), so lc0 sees the game history its input planes use.
//! - `PolicyTemperature 1`: the targets are the network's softmax (lc0's
//!   default is 1.36).
//! - Positions sharing any FEN (fen or history, start position aside) with an
//!   `--exclude` file are dropped: the reward check's positions and their games.
//! - Output line: {fen, history, moves: [uci], p: [prob]}; p sums to 1 over
//!   exactly the legal moves (checked).

use std::collections::HashSet;
use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};

use modgrad_chess::uci_str;
use shakmaty::fen::Fen;
use shakmaty::{CastlingMode, Chess, EnPassantMode, Position};

const START: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -";

fn key(fen: &str) -> String { fen.split_whitespace().take(4).collect::<Vec<_>>().join(" ") }

fn parse(fen: &str) -> Option<Chess> { fen.parse::<Fen>().ok()?.into_position(CastlingMode::Standard).ok() }

fn board_key(p: &Chess) -> String { key(&Fen::from_position(p, EnPassantMode::Legal).to_string()) }

/// Moves from `hist[0]` through `hist[1..]` to `fen`; `None` if any step has
/// no legal move reaching the next FEN.
fn history_moves(hist: &[String], fen: &str) -> Option<(String, Vec<String>)> {
    let chain: Vec<&str> = hist.iter().map(|s| s.as_str()).chain(std::iter::once(fen)).collect();
    let mut pos = parse(chain[0])?;
    let mut moves = Vec::new();
    for next in &chain[1..] {
        let want = key(next);
        let m = pos.legal_moves().into_iter().find(|m| { let mut p = pos.clone(); p.play_unchecked(*m); board_key(&p) == want })?;
        moves.push(uci_str(m));
        pos.play_unchecked(m);
    }
    Some((chain[0].to_string(), moves))
}

/// Verbose stats write castling as king-takes-own-rook (e8a8); UCI is e8c8.
/// Only remapped when a king stands on the from-square and its own rook on
/// the to-square, so a rook's real e1h1 stays e1h1.
fn castle_to_uci(pos: &Chess, u: &str) -> String {
    use shakmaty::{Role, Square};
    let sq = |s: &str| s.parse::<Square>().ok();
    if u.len() == 4 {
        if let (Some(from), Some(to)) = (sq(&u[..2]), sq(&u[2..4])) {
            let b = pos.board();
            if let (Some(k), Some(r)) = (b.piece_at(from), b.piece_at(to)) {
                if k.role == Role::King && r.role == Role::Rook && k.color == r.color {
                    let file = if to.file() > from.file() { 'g' } else { 'c' };
                    return format!("{}{}{}", &u[..2], file, &u[3..4]);
                }
            }
        }
    }
    u.to_string()
}

fn main() {
    let v: Vec<String> = std::env::args().skip(1).collect();
    let val = |k: &str| v.iter().position(|a| a == k).and_then(|i| v.get(i + 1).cloned());
    let fens = val("--fens").expect("--fens");
    let out = val("--out").expect("--out");
    let lc0 = val("--lc0").expect("--lc0");
    let weights = val("--weights").expect("--weights");
    let threads = val("--threads").unwrap_or_else(|| "4".into());
    let limit: usize = val("--limit").map_or(usize::MAX, |x| x.parse().unwrap());

    let rows = |p: &str| -> Vec<serde_json::Value> { std::fs::read_to_string(p).expect("read").lines().map(|l| serde_json::from_str(l).expect("json")).collect() };
    let mut excluded: HashSet<String> = HashSet::new();
    if let Some(ex) = val("--exclude") {
        for r in rows(&ex) {
            excluded.insert(key(r["fen"].as_str().unwrap()));
            for h in r["history"].as_array().into_iter().flatten() { excluded.insert(key(h.as_str().unwrap())); }
        }
        excluded.remove(START);
    }

    let mut child = Command::new(&lc0).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null()).spawn().expect("lc0");
    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = BufReader::new(child.stdout.take().unwrap());
    let mut send = |s: &str| { writeln!(stdin, "{s}").unwrap(); stdin.flush().unwrap(); };
    let mut read_until = |stop: &str| -> Vec<String> {
        let mut lines = Vec::new();
        loop {
            let mut l = String::new();
            if stdout.read_line(&mut l).unwrap() == 0 { panic!("lc0 exited"); }
            let l = l.trim_end().to_string();
            let done = l.starts_with(stop);
            lines.push(l);
            if done { return lines; }
        }
    };
    send("uci"); read_until("uciok");
    for (k, x) in [("WeightsFile", weights.as_str()), ("Threads", threads.as_str()), ("VerboseMoveStats", "true"), ("PolicyTemperature", "1.0")] {
        send(&format!("setoption name {k} value {x}"));
    }
    send("isready"); read_until("readyok");

    let resume = v.iter().any(|a| a == "--resume");
    let mut seen: HashSet<String> = HashSet::new();
    let mut kept = 0usize;
    if resume && std::path::Path::new(&out).exists() {
        for l in std::fs::read_to_string(&out).unwrap().lines() {
            let r: serde_json::Value = serde_json::from_str(l).expect("resume: bad line");
            seen.insert(key(r["fen"].as_str().unwrap()));
            kept += 1;
        }
        eprintln!("resume: {kept} positions already in {out}");
    }
    let mut f = std::fs::OpenOptions::new().create(true).append(resume).write(true).truncate(!resume).open(&out).expect("out");
    let (mut dropped_ex, mut dropped_hist, mut game_over) = (0usize, 0usize, 0usize);
    let t0 = std::time::Instant::now();
    let mut dup = 0usize;
    for (ri, r) in rows(&fens).into_iter().enumerate() {
        if kept >= limit { break; }
        if ri % 200 == 0 && Command::new("pgrep").args(["-x", "dota2"]).output().map(|o| o.status.success()).unwrap_or(false) {
            eprintln!("dota2 is running: stopping after {kept} positions (rerun with a fresh --out)");
            break;
        }
        let (fen, hist) = match r.as_array() {
            Some(w) => {
                let (root, final_fen) = (w[0].as_str().unwrap(), w[2].as_str().unwrap().to_string());
                let Some(mut p) = parse(root) else { dropped_hist += 1; continue };
                let mut h = vec![root.to_string()];
                let moves: Vec<&str> = w[1].as_array().unwrap().iter().map(|m| m.as_str().unwrap()).collect();
                let mut ok = true;
                for (i, m) in moves.iter().enumerate() {
                    let Some(mv) = modgrad_chess::parse_uci(&p, m) else { ok = false; break };
                    p.play_unchecked(mv);
                    if i + 1 < moves.len() { h.push(Fen::from_position(&p, EnPassantMode::Legal).to_string()); }
                }
                // Compare normalised (legal-only en passant) on both sides.
                if !ok || parse(&final_fen).map(|q| board_key(&q)) != Some(board_key(&p)) { dropped_hist += 1; continue; }
                (final_fen, h)
            }
            None => (r["fen"].as_str().unwrap().to_string(),
                     r["history"].as_array().into_iter().flatten().map(|h| h.as_str().unwrap().to_string()).collect::<Vec<String>>()),
        };
        if !seen.insert(key(&fen)) { dup += 1; continue; }
        let keys: Vec<String> = std::iter::once(key(&fen)).chain(hist.iter().map(|h| key(h))).filter(|k| k != START).collect();
        if keys.iter().any(|k| excluded.contains(k)) { dropped_ex += 1; continue; }
        let Some(pos) = parse(&fen) else { dropped_hist += 1; continue };
        if pos.is_game_over() { game_over += 1; continue; }
        let (root, moves) = if hist.is_empty() { (fen.clone(), Vec::new()) } else {
            match history_moves(&hist, &fen) { Some(x) => x, None => { dropped_hist += 1; continue } }
        };
        send(&format!("position fen {root}{}", if moves.is_empty() { String::new() } else { format!(" moves {}", moves.join(" ")) }));
        send("go nodes 1");
        let lines = read_until("bestmove");
        let legal: HashSet<String> = pos.legal_moves().into_iter().map(uci_str).collect();
        let mut mv = Vec::new();
        let mut p = Vec::new();
        for l in &lines {
            let Some(rest) = l.strip_prefix("info string ") else { continue };
            let Some(u) = rest.split_whitespace().next() else { continue };
            if u == "node" { continue; }
            let Some(i) = rest.find("(P:") else { continue };
            let pct: f32 = rest[i + 3..].trim_start().split('%').next().unwrap().trim().parse().expect("P");
            mv.push(castle_to_uci(&pos, u));
            p.push(pct / 100.0);
        }
        let got: HashSet<String> = mv.iter().cloned().collect();
        assert_eq!(got, legal, "{fen}: teacher moves differ from the legal moves");
        let z: f32 = p.iter().sum();
        assert!((z - 1.0).abs() < 0.02, "{fen}: P sums to {z}");
        let p: Vec<f32> = p.iter().map(|x| x / z).collect();
        serde_json::to_writer(&mut f, &serde_json::json!({"fen": fen, "history": hist, "moves": mv, "p": p})).unwrap();
        writeln!(f).unwrap();
        kept += 1;
        if kept % 500 == 0 { eprintln!("{kept} positions, {:.2} s each", t0.elapsed().as_secs_f32() / kept as f32); }
    }
    send("quit");
    let _ = child.wait();
    eprintln!("kept {kept} | dropped: duplicate final position {dup}, shares a position with --exclude {dropped_ex}, history not reconstructible {dropped_hist}, game over {game_over} | {:.1}s", t0.elapsed().as_secs_f32());
}
