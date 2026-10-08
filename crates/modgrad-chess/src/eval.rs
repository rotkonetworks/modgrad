//! Engine-agnostic evaluation interface, win-probability conversion, a tiny
//! in-process material search (for tests / mock engine), and a pool.
//!
//! ## Win probability
//! All scores are from the side to move's point of view.
//! * Default ([`WinProbModel::LichessCp`]): centipawns are mapped with the
//!   Lichess logistic `p = 1 / (1 + exp(-0.00368208 * cp))`. This matches the
//!   Queen reference (`expected_winrate`), so the 10-point mistake threshold
//!   means the same thing as in the paper.
//! * Optional ([`WinProbModel::EngineWdl`]): if the engine reports WDL
//!   (Stockfish with `UCI_ShowWDL`), use the expected score `(w + d/2) / 1000`
//!   from Stockfish's own WDL model.
//! * Mate scores: `mate n` with n > 0 -> 1.0, n <= 0 -> 0.0 (mate 0 = side to
//!   move is mated). Queen maps mates to cp = +/-100000, equivalent here.

use rayon::prelude::*;
use shakmaty::{Chess, Move, Position, Role};
use std::sync::{Arc, Mutex};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Score {
    Cp(i32),
    Mate(i32),
}

pub const LICHESS_K: f64 = 0.00368208;

pub fn cp_to_win_prob(cp: i32) -> f64 {
    1.0 / (1.0 + (-LICHESS_K * cp as f64).exp())
}

impl Score {
    pub fn win_prob(self) -> f64 {
        match self {
            Score::Cp(cp) => cp_to_win_prob(cp),
            Score::Mate(n) => {
                if n > 0 {
                    1.0
                } else {
                    0.0
                }
            }
        }
    }
    pub fn negate(self) -> Score {
        match self {
            Score::Cp(c) => Score::Cp(-c),
            Score::Mate(n) => Score::Mate(-n),
        }
    }
}

#[derive(Clone, Debug)]
pub struct PvLine {
    pub score: Score,
    /// Stockfish WDL in permille (win, draw, loss) for the side to move.
    pub wdl: Option<[u32; 3]>,
    pub depth: u32,
    /// PV as UCI strings exactly as the engine sent them.
    pub pv_uci: Vec<String>,
    /// Legal prefix of the PV parsed into moves.
    pub pv: Vec<Move>,
}

/// How a [`PvLine`] is turned into a win probability.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum WinProbModel {
    /// Lichess logistic on centipawns. Default; this is what the Queen
    /// reference uses (`expected_winrate` in datagen/self_distill/analysis.py).
    #[default]
    LichessCp,
    /// Engine-reported WDL expected score when available, else LichessCp.
    EngineWdl,
}

impl PvLine {
    /// Win probability under the default model ([`WinProbModel::LichessCp`]).
    pub fn win_prob(&self) -> f64 {
        self.win_prob_with(WinProbModel::LichessCp)
    }
    pub fn win_prob_with(&self, model: WinProbModel) -> f64 {
        match (model, self.wdl, self.score) {
            (_, _, Score::Mate(_)) => self.score.win_prob(),
            (WinProbModel::EngineWdl, Some([w, d, _l]), _) => (w as f64 + 0.5 * d as f64) / 1000.0,
            (_, _, s) => s.win_prob(),
        }
    }
    pub fn best(&self) -> Option<Move> {
        self.pv.first().copied()
    }
}

#[derive(Clone, Debug, Default)]
pub struct Analysis {
    /// Sorted by multipv rank (best first).
    pub lines: Vec<PvLine>,
    pub bestmove: Option<Move>,
    pub nodes: u64,
}

impl Analysis {
    pub fn top(&self) -> Option<&PvLine> {
        self.lines.first()
    }
}

#[derive(Clone, Debug)]
pub struct Query {
    pub nodes: Option<u64>,
    pub depth: Option<u32>,
    pub movetime_ms: Option<u64>,
    pub multipv: u32,
    /// Restrict the root search to these moves (UCI `searchmoves`).
    pub searchmoves: Vec<Move>,
    /// Treat as an independent query: `ucinewgame` + hash clear first.
    pub independent: bool,
}

impl Query {
    pub fn nodes(n: u64) -> Query {
        Query { nodes: Some(n), depth: None, movetime_ms: None, multipv: 1, searchmoves: vec![], independent: true }
    }
    pub fn multipv(mut self, k: u32) -> Self {
        self.multipv = k.max(1);
        self
    }
    pub fn searchmoves(mut self, m: Vec<Move>) -> Self {
        self.searchmoves = m;
        self
    }
    pub fn independent(mut self, b: bool) -> Self {
        self.independent = b;
        self
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EngineError {
    Spawn(String),
    Io(String),
    Timeout,
    Crashed,
    Protocol(String),
}

impl std::fmt::Display for EngineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for EngineError {}

/// Anything that can analyse a position: a UCI subprocess or an in-process search.
pub trait Evaluator: Send {
    fn analyse(&mut self, pos: &Chess, q: &Query) -> Result<Analysis, EngineError>;
    /// Start of a new game (for game-play use where the hash may be kept between moves).
    fn new_game(&mut self) -> Result<(), EngineError> {
        Ok(())
    }
    fn name(&self) -> String;
}

// ---------------------------------------------------------------------------
// In-process material alpha-beta (deterministic). Used by tests and the mock
// UCI binary; NOT a substitute for a real engine.

pub fn piece_value(r: Role) -> i32 {
    match r {
        Role::Pawn => 100,
        Role::Knight => 300,
        Role::Bishop => 300,
        Role::Rook => 500,
        Role::Queen => 900,
        Role::King => 0,
    }
}

/// Material balance in centipawns from the side to move's view.
pub fn material_cp(pos: &Chess) -> i32 {
    let b = pos.board();
    let mut s = 0;
    for (_, p) in b.clone() {
        let v = piece_value(p.role);
        s += if p.color == pos.turn() { v } else { -v };
    }
    s
}

const MATE: i32 = 100_000;

fn negamax(pos: &Chess, depth: u32, mut alpha: i32, beta: i32, ply: i32, nodes: &mut u64) -> i32 {
    *nodes += 1;
    let moves = pos.legal_moves();
    if moves.is_empty() {
        return if pos.is_check() { -MATE + ply } else { 0 };
    }
    if pos.is_insufficient_material() {
        return 0;
    }
    if depth == 0 {
        return material_cp(pos);
    }
    let mut best = -MATE - 1;
    for m in moves {
        let mut c = pos.clone();
        c.play_unchecked(m);
        let v = -negamax(&c, depth - 1, -beta, -alpha, ply + 1, nodes);
        if v > best {
            best = v;
        }
        if v > alpha {
            alpha = v;
        }
        if alpha >= beta {
            break;
        }
    }
    best
}

fn to_score(v: i32) -> Score {
    if v >= MATE - 1000 {
        Score::Mate((MATE - v + 1) / 2)
    } else if v <= -MATE + 1000 {
        Score::Mate(-((MATE + v) / 2))
    } else {
        Score::Cp(v)
    }
}

/// Fixed-depth material negamax. `depth` plies; node limits are ignored.
#[derive(Clone)]
pub struct MaterialSearch {
    pub depth: u32,
}

impl MaterialSearch {
    /// Score every root move (side-to-move view), best first. Ties keep legal-move order.
    pub fn score_moves(&self, pos: &Chess, restrict: &[Move]) -> (Vec<(Move, i32)>, u64) {
        let mut nodes = 0;
        let mut v: Vec<(Move, i32)> = pos
            .legal_moves()
            .into_iter()
            .filter(|m| restrict.is_empty() || restrict.contains(m))
            .map(|m| {
                let mut c = pos.clone();
                c.play_unchecked(m);
                let s = -negamax(&c, self.depth.saturating_sub(1), -MATE - 1, MATE + 1, 1, &mut nodes);
                (m, s)
            })
            .collect();
        v.sort_by(|a, b| b.1.cmp(&a.1));
        (v, nodes)
    }

    /// Principal variation by repeatedly taking the best move at decreasing depth.
    fn pv_from(&self, pos: &Chess, first: Move) -> Vec<Move> {
        let mut pv = vec![first];
        let mut p = pos.clone();
        p.play_unchecked(first);
        for d in (1..self.depth).rev() {
            let s = MaterialSearch { depth: d };
            match s.score_moves(&p, &[]).0.first() {
                Some(&(m, _)) => {
                    pv.push(m);
                    p.play_unchecked(m);
                }
                None => break,
            }
        }
        pv
    }
}

impl Evaluator for MaterialSearch {
    fn analyse(&mut self, pos: &Chess, q: &Query) -> Result<Analysis, EngineError> {
        let (scored, nodes) = self.score_moves(pos, &q.searchmoves);
        if scored.is_empty() {
            let v = if pos.is_check() { Score::Mate(0) } else { Score::Cp(0) };
            return Ok(Analysis {
                lines: vec![PvLine { score: v, wdl: None, depth: self.depth, pv_uci: vec![], pv: vec![] }],
                bestmove: None,
                nodes,
            });
        }
        let lines = scored
            .iter()
            .take(q.multipv as usize)
            .map(|&(m, s)| {
                let pv = self.pv_from(pos, m);
                PvLine {
                    score: to_score(s),
                    wdl: None,
                    depth: self.depth,
                    pv_uci: pv.iter().map(|m| crate::uci_str(*m)).collect(),
                    pv,
                }
            })
            .collect();
        Ok(Analysis { lines, bestmove: Some(scored[0].0), nodes })
    }
    fn name(&self) -> String {
        format!("material-d{}", self.depth)
    }
}

// ---------------------------------------------------------------------------

pub type EvalFactory = Arc<dyn Fn() -> Result<Box<dyn Evaluator>, EngineError> + Send + Sync>;

/// Lazily-grown pool of evaluators. Each rayon task checks one out; the pool
/// grows to at most the number of concurrently running tasks.
#[derive(Clone)]
pub struct EvalPool {
    factory: EvalFactory,
    idle: Arc<Mutex<Vec<Box<dyn Evaluator>>>>,
}

impl EvalPool {
    pub fn new(factory: EvalFactory) -> Self {
        EvalPool { factory, idle: Arc::new(Mutex::new(vec![])) }
    }

    pub fn with<R>(&self, f: impl FnOnce(&mut dyn Evaluator) -> R) -> Result<R, EngineError> {
        let popped = self.idle.lock().unwrap().pop();
        let mut ev = match popped {
            Some(e) => e,
            None => (self.factory)()?,
        };
        let r = f(ev.as_mut());
        self.idle.lock().unwrap().push(ev);
        Ok(r)
    }

    /// Map `f` over items in parallel, each call holding one pooled evaluator.
    pub fn par_map<T: Sync, R: Send>(
        &self,
        items: &[T],
        f: impl Fn(&mut dyn Evaluator, &T) -> R + Sync + Send,
    ) -> Result<Vec<R>, EngineError> {
        items.par_iter().map(|it| self.with(|ev| f(ev, it))).collect()
    }

    pub fn size(&self) -> usize {
        self.idle.lock().unwrap().len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::parse_fen;

    #[test]
    fn win_prob_formula() {
        assert!((cp_to_win_prob(0) - 0.5).abs() < 1e-12);
        assert!(cp_to_win_prob(300) > 0.74 && cp_to_win_prob(300) < 0.76);
        assert!((cp_to_win_prob(-200) + cp_to_win_prob(200) - 1.0).abs() < 1e-12);
        assert_eq!(Score::Mate(3).win_prob(), 1.0);
        assert_eq!(Score::Mate(-2).win_prob(), 0.0);
        assert_eq!(Score::Mate(0).win_prob(), 0.0);
        let l = PvLine { score: Score::Cp(50), wdl: Some([300, 600, 100]), depth: 1, pv_uci: vec![], pv: vec![] };
        assert!((l.win_prob_with(WinProbModel::EngineWdl) - 0.6).abs() < 1e-12);
        assert!((l.win_prob() - cp_to_win_prob(50)).abs() < 1e-12);
    }

    #[test]
    fn material_search_finds_mate_and_capture() {
        let mut s = MaterialSearch { depth: 2 };
        // White mates in one: Qh5xf7#? Use back-rank: Ra8#.
        let pos = parse_fen("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1").unwrap();
        let a = s.analyse(&pos, &Query::nodes(1).multipv(3)).unwrap();
        assert_eq!(crate::uci_str(a.bestmove.unwrap()), "a1a8");
        assert_eq!(a.lines[0].score, Score::Mate(1));
        assert_eq!(a.lines.len(), 3);
        // Free queen.
        let pos = parse_fen("4k3/8/8/3q4/8/8/8/3RK3 w - - 0 1").unwrap();
        let a = s.analyse(&pos, &Query::nodes(1)).unwrap();
        assert_eq!(crate::uci_str(a.bestmove.unwrap()), "d1d5");
    }
}
