//! D8 (docs/design/chess-distill.md): Stockfish reward labels for a teacher
//! file's candidate moves. For each row, every move whose teacher probability
//! is at least `--min-p` (and always the teacher's top move) is audited with
//! the same `Judge::audit` and node budget as `reward_check`'s fast verifier.
//!
//!   STOCKFISH_BIN=… reward_label --teacher FILE.jsonl --out LABELS.jsonl
//!                                [--rows N]      # label the first N rows (default: all)
//!                                [--min-p 0.02] [--nodes 20000] [--pool 8] [--chunk 1000]
//!
//! Output line: {i, fen, moves: [uci], drop: [f64], best: uci} (audited moves only).
//! The run is resumable: rows already in `--out` are skipped. It stops cleanly
//! between chunks if `dota2` starts.

use std::io::Write;
use std::sync::Arc;

use modgrad_chess::engine::{find_stockfish, EngineConfig, UciEngine};
use modgrad_chess::eval::{EvalFactory, EvalPool, Evaluator};
use modgrad_chess::judge::Judge;
use shakmaty::{Chess, Move};

fn main() {
    let v: Vec<String> = std::env::args().skip(1).collect();
    let val = |k: &str| v.iter().position(|a| a == k).and_then(|i| v.get(i + 1).cloned());
    let teacher = val("--teacher").expect("--teacher");
    let out = val("--out").expect("--out");
    let min_p: f64 = val("--min-p").map_or(0.02, |x| x.parse().unwrap());
    let nodes: u64 = val("--nodes").map_or(20_000, |x| x.parse().unwrap());
    let pool_n: usize = val("--pool").map_or(8, |x| x.parse().unwrap());
    let chunk: usize = val("--chunk").map_or(1000, |x| x.parse().unwrap());

    let rows: Vec<serde_json::Value> = std::fs::read_to_string(&teacher).expect("teacher").lines().map(|l| serde_json::from_str(l).expect("json")).collect();
    let n: usize = val("--rows").map_or(rows.len(), |x| x.parse().unwrap()).min(rows.len());
    let done = std::fs::read_to_string(&out).map_or(0, |s| s.lines().count());
    assert!(done % chunk == 0 || done >= n, "{out} holds {done} rows, not a whole number of chunks");
    eprintln!("{n} rows to label, {done} already done");

    let sf = find_stockfish().expect("set STOCKFISH_BIN");
    let factory: EvalFactory = Arc::new(move || Ok(Box::new(UciEngine::start(EngineConfig::new(sf.clone()))?) as Box<dyn Evaluator>));
    rayon::ThreadPoolBuilder::new().num_threads(pool_n).build_global().expect("rayon");
    let pool = EvalPool::new(factory);
    let judge = Judge { mistake_drop: 0.05, ..Judge::new(nodes) };
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(&out).expect("out");
    let t0 = std::time::Instant::now();
    let mut audits = 0usize;

    let mut start = done;
    while start < n {
        if std::process::Command::new("pgrep").args(["-x", "dota2"]).output().map_or(false, |o| o.status.success()) {
            eprintln!("GAME: stopped at row {start}");
            std::process::exit(3);
        }
        let end = (start + chunk).min(n);
        // (row, position, candidate moves)
        let items: Vec<(usize, Chess, Vec<Move>)> = (start..end).map(|i| {
            let r = &rows[i];
            let fen: shakmaty::fen::Fen = r["fen"].as_str().unwrap().parse().unwrap();
            let p: Chess = fen.into_position(shakmaty::CastlingMode::Standard).unwrap();
            let mv = r["moves"].as_array().unwrap();
            let pr: Vec<f64> = r["p"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect();
            let top = (0..pr.len()).max_by(|&a, &b| pr[a].total_cmp(&pr[b])).expect("no moves");
            let cand: Vec<Move> = (0..pr.len()).filter(|&j| j == top || pr[j] >= min_p)
                .map(|j| modgrad_chess::parse_uci(&p, mv[j].as_str().unwrap()).expect("teacher move is legal")).collect();
            (i, p, cand)
        }).collect();
        let res = pool.par_map(&items, |ev, (_, p, cand)| {
            cand.iter().map(|m| judge.audit(ev, p, *m)).collect::<Result<Vec<_>, _>>()
        }).expect("pool");
        for ((i, _, cand), a) in items.iter().zip(res) {
            let a = a.expect("audit");
            audits += a.len();
            writeln!(f, "{}", serde_json::json!({
                "i": i, "fen": rows[*i]["fen"],
                "moves": cand.iter().map(|m| modgrad_chess::uci_str(*m)).collect::<Vec<_>>(),
                "drop": a.iter().map(|x| x.drop).collect::<Vec<_>>(),
                "best": a[0].best,
            })).unwrap();
        }
        f.flush().unwrap();
        eprintln!("rows {end}/{n} | {audits} audits | {:.1} audits/s", audits as f64 / t0.elapsed().as_secs_f64());
        start = end;
    }
}
