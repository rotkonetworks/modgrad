//! BP-1 step 0 (docs/design/blindfold-chess.md, "## BP-1"): game and position
//! selection from the M3 recall store, for a per-ply teacher dump.
//!
//!   bp1_positions [--store data/lichess/recall_store_100000_0.jsonl]
//!                 [--exclude benchmarks/d1_distill/fresh_positions.jsonl]
//!                 [--out-dir benchmarks/bp1] [--plies 40] [--first 8]
//!                 [--train 2000] [--test 200]
//!
//! Selection: train = first `--train` `game` lines, test = first `--test`
//! `heldout` lines, each with >= `--plies` plies, all moves legal (shakmaty),
//! and no position (first four FEN fields, start position aside) after plies
//! 1..=plies shared with `--exclude` (its `fen` and `history` FENs). Rejected
//! games are skipped and the scan continues down the file.
//!
//! Writes, per split S in {train, test}:
//!   games_S.jsonl  {id, moves: [first `--plies` UCI plies]}
//!   pos_S.jsonl    teacher_dump input rows {fen, history} (history = up to the
//!                  7 preceding positions, oldest first), one per (game, k) for
//!                  k = first..=plies-1: the position after k plies; the side to
//!                  move plays ply k+1. Game-over positions are not written.
//!   idx_S.jsonl    {game, ply: k+1, key, row}: key = first four FEN fields of
//!                  the position (the join key: teacher_dump deduplicates final
//!                  positions by it and writes `fen` back), row = line in pos_S.

use std::collections::HashSet;
use std::io::{BufWriter, Write};

use modgrad_chess::shakmaty::fen::Fen;
use modgrad_chess::shakmaty::{CastlingMode, Chess, EnPassantMode, Position};
use modgrad_chess::parse_uci;

const START: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -";

fn key(fen: &str) -> String { fen.split_whitespace().take(4).collect::<Vec<_>>().join(" ") }

fn fen_of(p: &Chess) -> String { Fen::from_position(p, EnPassantMode::Legal).to_string() }

fn norm_key(fen: &str) -> Option<String> {
    let p: Chess = fen.parse::<Fen>().ok()?.into_position(CastlingMode::Standard).ok()?;
    Some(key(&fen_of(&p)))
}

struct Counts { selected: usize, short: usize, illegal: usize, dropped: usize, positions: usize, game_over: usize }

fn main() {
    let v: Vec<String> = std::env::args().skip(1).collect();
    let val = |k: &str| v.iter().position(|a| a == k).and_then(|i| v.get(i + 1).cloned());
    let store = val("--store").unwrap_or_else(|| "data/lichess/recall_store_100000_0.jsonl".into());
    let exclude = val("--exclude").unwrap_or_else(|| "benchmarks/d1_distill/fresh_positions.jsonl".into());
    let out_dir = val("--out-dir").unwrap_or_else(|| "benchmarks/bp1".into());
    let plies: usize = val("--plies").map_or(40, |x| x.parse().unwrap());
    let first: usize = val("--first").map_or(8, |x| x.parse().unwrap());
    let want = [("train", "game", val("--train").map_or(2000, |x| x.parse().unwrap())),
                ("test", "heldout", val("--test").map_or(200, |x| x.parse().unwrap()))];
    std::fs::create_dir_all(&out_dir).expect("out-dir");

    let mut excluded: HashSet<String> = HashSet::new();
    for l in std::fs::read_to_string(&exclude).expect("exclude").lines() {
        let r: serde_json::Value = serde_json::from_str(l).expect("json");
        excluded.insert(norm_key(r["fen"].as_str().unwrap()).expect("exclude fen"));
        for h in r["history"].as_array().into_iter().flatten() { excluded.insert(norm_key(h.as_str().unwrap()).expect("exclude history")); }
    }
    excluded.remove(&key(START));
    eprintln!("{} excluded position keys", excluded.len());

    let lines: Vec<serde_json::Value> = std::fs::read_to_string(&store).expect("store").lines().map(|l| serde_json::from_str(l).expect("json")).collect();

    for (split, role, n) in want {
        let mut c = Counts { selected: 0, short: 0, illegal: 0, dropped: 0, positions: 0, game_over: 0 };
        let w = |name: &str| BufWriter::new(std::fs::File::create(format!("{out_dir}/{name}_{split}.jsonl")).expect("create"));
        let (mut gw, mut pw, mut iw) = (w("games"), w("pos"), w("idx"));
        let mut distinct: HashSet<String> = HashSet::new();
        for r in lines.iter().filter(|r| r["role"] == role) {
            if c.selected >= n { break; }
            let id = r["id"].as_str().unwrap();
            let ucis: Vec<&str> = r["moves"].as_str().unwrap_or("").split_whitespace().collect();
            if ucis.len() < plies { c.short += 1; continue; }
            // Replay the first `plies` plies: FEN after each ply, all legal.
            let mut p = Chess::default();
            let mut fens: Vec<String> = vec![fen_of(&p)]; // fens[k] = after k plies
            let mut ok = true;
            for u in &ucis[..plies] {
                let Some(m) = parse_uci(&p, u) else { ok = false; break };
                p.play_unchecked(m);
                fens.push(fen_of(&p));
            }
            if !ok { c.illegal += 1; continue; }
            if fens[1..].iter().any(|f| excluded.contains(&key(f))) { c.dropped += 1; continue; }
            c.selected += 1;
            serde_json::to_writer(&mut gw, &serde_json::json!({"id": id, "moves": &ucis[..plies]})).unwrap();
            writeln!(gw).unwrap();
            for k in first..plies {
                let pos: Chess = fens[k].parse::<Fen>().unwrap().into_position(CastlingMode::Standard).unwrap();
                if pos.is_game_over() { c.game_over += 1; continue; }
                let hist: Vec<&String> = fens[k.saturating_sub(7).max(1)..k].iter().collect();
                // `history` never includes the start position (k >= 8 anyway).
                serde_json::to_writer(&mut pw, &serde_json::json!({"fen": fens[k], "history": hist})).unwrap();
                writeln!(pw).unwrap();
                serde_json::to_writer(&mut iw, &serde_json::json!({"game": id, "ply": k + 1, "key": key(&fens[k]), "row": c.positions})).unwrap();
                writeln!(iw).unwrap();
                distinct.insert(key(&fens[k]));
                c.positions += 1;
            }
        }
        for x in [&mut gw, &mut pw, &mut iw] { x.flush().unwrap(); }
        eprintln!("{split}: games selected {} | skipped: <{plies} plies {}, illegal/unparsable {}, shares a position with --exclude {} | positions {} (game over, skipped: {}), distinct {}",
            c.selected, c.short, c.illegal, c.dropped, c.positions, c.game_over, distinct.len());
        if c.selected < n { eprintln!("WARNING: only {} of {n} {split} games found", c.selected); }
        let dk = format!("{out_dir}/distinct_{split}.txt");
        let mut keys: Vec<&String> = distinct.iter().collect(); keys.sort();
        std::fs::write(&dk, keys.iter().map(|k| format!("{k}\n")).collect::<String>()).unwrap();
    }
    // Test positions that also occur in train.
    let rd = |s: &str| -> HashSet<String> { std::fs::read_to_string(format!("{out_dir}/distinct_{s}.txt")).unwrap().lines().map(String::from).collect() };
    let (tr, te) = (rd("train"), rd("test"));
    eprintln!("distinct test positions also in train: {}", te.intersection(&tr).count());
}
