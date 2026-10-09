//! UCI engine subprocess wrapper (Stockfish or any UCI engine).
//!
//! * One process per [`UciEngine`]; use [`crate::eval::EvalPool`] for parallelism
//!   (one engine per worker thread, `Threads` = 1 by default).
//! * Independent queries (`Query::independent = true`, the default) send
//!   `setoption name Clear Hash` + `ucinewgame` + `isready` first, so results do
//!   not depend on query order (Queen does `Clear Hash` before every oracle call).
//! * Every read has a deadline. On timeout the engine is sent `stop`; if no
//!   `bestmove` follows within a grace period, or the process died (EOF), the
//!   process is killed and restarted and the query retried once.
//! * Restricted comparisons (`searchmoves` with `multipv = n`) scale the node
//!   budget by `n`, like Queen's oracle (`nodes_per_move * multipv`), so each
//!   compared move gets roughly the same effort. Plain MultiPV queries do the same.

use crate::eval::{Analysis, EngineError, Evaluator, PvLine, Query, Score};
use shakmaty::{CastlingMode, Chess, Move, Position, uci::UciMove};
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{Receiver, RecvTimeoutError, channel};
use std::time::{Duration, Instant};

#[derive(Clone, Debug)]
pub struct EngineConfig {
    pub path: PathBuf,
    pub args: Vec<String>,
    pub threads: u32,
    pub hash_mb: u32,
    /// Extra `setoption` pairs sent after the handshake.
    pub options: Vec<(String, String)>,
    /// Deadline for a single search (and for the handshake).
    pub timeout: Duration,
    /// Request WDL output if the engine supports `UCI_ShowWDL`.
    pub show_wdl: bool,
    /// Multiply the node budget by the number of PV lines requested.
    pub scale_nodes_by_multipv: bool,
}

impl EngineConfig {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        EngineConfig {
            path: path.into(),
            args: vec![],
            threads: 1,
            hash_mb: 16,
            options: vec![],
            timeout: Duration::from_secs(30),
            show_wdl: true,
            scale_nodes_by_multipv: true,
        }
    }
    pub fn option(mut self, k: &str, v: &str) -> Self {
        self.options.push((k.into(), v.into()));
        self
    }
}

/// Locate the Stockfish binary: `$STOCKFISH_BIN`, else `<workspace>/tools/stockfish/stockfish-linux-x86-64-universal`.
pub fn find_stockfish() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("STOCKFISH_BIN") {
        let p = PathBuf::from(p);
        if p.exists() {
            return Some(p);
        }
    }
    let here = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let cand = here.join("../../tools/stockfish/stockfish-linux-x86-64-universal");
    cand.exists().then(|| cand.canonicalize().unwrap_or(cand))
}

pub struct UciEngine {
    cfg: EngineConfig,
    child: Child,
    stdin: ChildStdin,
    rx: Receiver<String>,
    pub id_name: String,
    pub options: Vec<String>,
    pub restarts: u32,
    multipv: u32,
}

const GRACE: Duration = Duration::from_millis(1500);

impl UciEngine {
    pub fn start(cfg: EngineConfig) -> Result<Self, EngineError> {
        let (child, stdin, rx) = Self::spawn(&cfg)?;
        let mut e = UciEngine { cfg, child, stdin, rx, id_name: String::new(), options: vec![], restarts: 0, multipv: 1 };
        e.handshake()?;
        Ok(e)
    }

    fn spawn(cfg: &EngineConfig) -> Result<(Child, ChildStdin, Receiver<String>), EngineError> {
        let mut child = Command::new(&cfg.path)
            .args(&cfg.args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| EngineError::Spawn(format!("{}: {e}", cfg.path.display())))?;
        let stdin = child.stdin.take().unwrap();
        let stdout = child.stdout.take().unwrap();
        let (tx, rx) = channel();
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                match line {
                    Ok(l) => {
                        if tx.send(l).is_err() {
                            break;
                        }
                    }
                    Err(_) => break,
                }
            }
        });
        Ok((child, stdin, rx))
    }

    fn handshake(&mut self) -> Result<(), EngineError> {
        self.send("uci")?;
        let lines = self.read_until(|l| l == "uciok", self.cfg.timeout)?;
        self.options.clear();
        for l in &lines {
            if let Some(n) = l.strip_prefix("id name ") {
                self.id_name = n.to_string();
            }
            if let Some(o) = l.strip_prefix("option name ") {
                let name = o.split(" type ").next().unwrap_or(o).to_string();
                self.options.push(name);
            }
        }
        let mut sets = vec![];
        if self.has_option("Threads") {
            sets.push(("Threads".to_string(), self.cfg.threads.to_string()));
        }
        if self.has_option("Hash") {
            sets.push(("Hash".to_string(), self.cfg.hash_mb.to_string()));
        }
        if self.cfg.show_wdl && self.has_option("UCI_ShowWDL") {
            sets.push(("UCI_ShowWDL".to_string(), "true".to_string()));
        }
        sets.extend(self.cfg.options.iter().cloned());
        for (k, v) in sets {
            self.send(&format!("setoption name {k} value {v}"))?;
        }
        self.multipv = 1;
        self.sync()
    }

    pub fn has_option(&self, name: &str) -> bool {
        self.options.iter().any(|o| o.eq_ignore_ascii_case(name))
    }

    fn send(&mut self, cmd: &str) -> Result<(), EngineError> {
        writeln!(self.stdin, "{cmd}").and_then(|_| self.stdin.flush()).map_err(|_| EngineError::Crashed)
    }

    /// Read lines until `pred` matches (inclusive). Errors on timeout or EOF.
    fn read_until(&mut self, pred: impl Fn(&str) -> bool, timeout: Duration) -> Result<Vec<String>, EngineError> {
        let deadline = Instant::now() + timeout;
        let mut out = vec![];
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            match self.rx.recv_timeout(left) {
                Ok(l) => {
                    let done = pred(l.trim());
                    out.push(l);
                    if done {
                        return Ok(out);
                    }
                }
                Err(RecvTimeoutError::Timeout) => return Err(EngineError::Timeout),
                Err(RecvTimeoutError::Disconnected) => return Err(EngineError::Crashed),
            }
        }
    }

    fn sync(&mut self) -> Result<(), EngineError> {
        self.send("isready")?;
        self.read_until(|l| l == "readyok", self.cfg.timeout).map(|_| ())
    }

    /// Kill and respawn the process (after a crash or hang).
    pub fn restart(&mut self) -> Result<(), EngineError> {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let (child, stdin, rx) = Self::spawn(&self.cfg)?;
        self.child = child;
        self.stdin = stdin;
        self.rx = rx;
        self.restarts += 1;
        self.handshake()
    }

    pub fn is_alive(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }

    fn analyse_once(&mut self, pos: &Chess, q: &Query) -> Result<Analysis, EngineError> {
        if q.independent {
            if self.has_option("Clear Hash") {
                self.send("setoption name Clear Hash")?;
            }
            self.send("ucinewgame")?;
        }
        if q.multipv != self.multipv {
            self.send(&format!("setoption name MultiPV value {}", q.multipv))?;
            self.multipv = q.multipv;
        }
        self.sync()?;
        let fen = crate::encode::to_fen(pos);
        self.send(&format!("position fen {fen}"))?;
        let mut go = String::from("go");
        let scale = if self.cfg.scale_nodes_by_multipv { q.multipv.max(1) as u64 } else { 1 };
        if let Some(n) = q.nodes {
            go += &format!(" nodes {}", n * scale);
        }
        if let Some(d) = q.depth {
            go += &format!(" depth {d}");
        }
        if let Some(t) = q.movetime_ms {
            go += &format!(" movetime {t}");
        }
        if q.nodes.is_none() && q.depth.is_none() && q.movetime_ms.is_none() {
            go += " depth 1";
        }
        if !q.searchmoves.is_empty() {
            go += " searchmoves";
            for m in &q.searchmoves {
                go += " ";
                go += &crate::uci_str(*m);
            }
        }
        self.send(&go)?;
        let lines = match self.read_until(|l| l.starts_with("bestmove"), self.cfg.timeout) {
            Ok(l) => l,
            Err(EngineError::Timeout) => {
                self.send("stop")?;
                self.read_until(|l| l.starts_with("bestmove"), GRACE)?
            }
            Err(e) => return Err(e),
        };
        Ok(parse_search_output(pos, &lines, q.multipv))
    }
}

/// Parse `info ... pv ...` lines and `bestmove` into an [`Analysis`].
pub fn parse_search_output(pos: &Chess, lines: &[String], multipv: u32) -> Analysis {
    let mut by_rank: Vec<Option<PvLine>> = vec![None; multipv.max(1) as usize];
    let mut nodes = 0u64;
    let mut bestmove = None;
    for l in lines {
        let toks: Vec<&str> = l.split_whitespace().collect();
        if toks.first() == Some(&"bestmove") {
            bestmove = toks.get(1).and_then(|u| parse_uci(pos, u));
            continue;
        }
        if toks.first() != Some(&"info") || toks.get(1) == Some(&"string") {
            continue;
        }
        let (mut rank, mut depth, mut score, mut wdl, mut pv, mut bound) = (1u32, 0u32, None, None, vec![], false);
        let mut i = 1;
        while i < toks.len() {
            match toks[i] {
                "multipv" => {
                    rank = toks.get(i + 1).and_then(|s| s.parse().ok()).unwrap_or(1);
                    i += 2;
                }
                "depth" => {
                    depth = toks.get(i + 1).and_then(|s| s.parse().ok()).unwrap_or(0);
                    i += 2;
                }
                "nodes" => {
                    nodes = toks.get(i + 1).and_then(|s| s.parse().ok()).unwrap_or(nodes);
                    i += 2;
                }
                "score" => {
                    let v: Option<i32> = toks.get(i + 2).and_then(|s| s.parse().ok());
                    score = match (toks.get(i + 1), v) {
                        (Some(&"cp"), Some(v)) => Some(Score::Cp(v)),
                        (Some(&"mate"), Some(v)) => Some(Score::Mate(v)),
                        _ => None,
                    };
                    i += 3;
                }
                "lowerbound" | "upperbound" => {
                    bound = true;
                    i += 1;
                }
                "wdl" => {
                    let p = |k: usize| toks.get(i + k).and_then(|s| s.parse::<u32>().ok());
                    if let (Some(w), Some(d), Some(lo)) = (p(1), p(2), p(3)) {
                        wdl = Some([w, d, lo]);
                    }
                    i += 4;
                }
                "pv" => {
                    pv = toks[i + 1..].iter().map(|s| s.to_string()).collect();
                    break;
                }
                _ => i += 1,
            }
        }
        let Some(score) = score else { continue };
        if rank == 0 || rank as usize > by_rank.len() {
            continue;
        }
        let slot = &mut by_rank[rank as usize - 1];
        // Prefer exact scores over bounds; later lines overwrite earlier ones.
        if bound && slot.is_some() && pv.is_empty() {
            continue;
        }
        let moves = legal_prefix(pos, &pv);
        *slot = Some(PvLine { score, wdl, depth, pv_uci: pv, pv: moves });
    }
    let lines: Vec<PvLine> = by_rank.into_iter().flatten().collect();
    Analysis { lines, bestmove, nodes }
}

fn parse_uci(pos: &Chess, s: &str) -> Option<Move> {
    s.parse::<UciMove>().ok()?.to_move(pos).ok()
}

/// Parse a UCI move list, stopping at the first illegal/unparsable move.
pub fn legal_prefix(pos: &Chess, ucis: &[String]) -> Vec<Move> {
    let mut p = pos.clone();
    let mut out = vec![];
    for u in ucis {
        match parse_uci(&p, u) {
            Some(m) => {
                p.play_unchecked(m);
                out.push(m);
            }
            None => break,
        }
    }
    out
}

impl Evaluator for UciEngine {
    fn analyse(&mut self, pos: &Chess, q: &Query) -> Result<Analysis, EngineError> {
        match self.analyse_once(pos, q) {
            Ok(a) => Ok(a),
            Err(EngineError::Timeout) | Err(EngineError::Crashed) | Err(EngineError::Io(_)) => {
                self.restart()?;
                self.analyse_once(pos, q)
            }
            Err(e) => Err(e),
        }
    }
    fn new_game(&mut self) -> Result<(), EngineError> {
        self.send("ucinewgame")?;
        self.sync()
    }
    fn name(&self) -> String {
        self.id_name.clone()
    }
}

impl Drop for UciEngine {
    fn drop(&mut self) {
        let _ = self.send("quit");
        let deadline = Instant::now() + Duration::from_millis(300);
        while Instant::now() < deadline {
            if let Ok(Some(_)) = self.child.try_wait() {
                return;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// UCI string of a move in standard (non-960) notation.
pub fn uci_string(m: Move) -> String {
    m.to_uci(CastlingMode::Standard).to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_info_lines() {
        let pos = Chess::default();
        let lines: Vec<String> = [
            "info string NNUE evaluation using nn.nnue",
            "info depth 1 seldepth 1 multipv 1 score cp 30 wdl 60 920 20 nodes 20 pv e2e4",
            "info depth 5 seldepth 6 multipv 1 score cp 35 wdl 70 910 20 nodes 400 pv e2e4 e7e5 g1f3",
            "info depth 5 seldepth 6 multipv 2 score cp 20 lowerbound nodes 400 pv d2d4",
            "info depth 5 seldepth 6 multipv 2 score cp 25 nodes 400 pv d2d4 d7d5 zz9z",
            "bestmove e2e4 ponder e7e5",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let a = parse_search_output(&pos, &lines, 2);
        assert_eq!(a.lines.len(), 2);
        assert_eq!(a.lines[0].score, Score::Cp(35));
        assert_eq!(a.lines[0].wdl, Some([70, 910, 20]));
        assert_eq!(a.lines[0].pv.len(), 3);
        assert_eq!(a.lines[1].score, Score::Cp(25));
        assert_eq!(a.lines[1].pv.len(), 2, "illegal PV tail must be cut");
        assert_eq!(a.lines[1].pv_uci.len(), 3);
        assert_eq!(uci_string(a.bestmove.unwrap()), "e2e4");
        assert_eq!(a.nodes, 400);
    }
}
