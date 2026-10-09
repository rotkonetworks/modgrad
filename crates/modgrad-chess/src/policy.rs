//! `Policy` trait and baseline policies.
//!
//! A policy maps a position to a move. Optional hooks:
//! * `candidates` / `value` / `analyse`: top-k proposals, a win-probability
//!   estimate and a principal variation, used by search distillation.
//! * `choose_traced` / `choose_with_trace`: expose an opaque internal "trace"
//!   (`Vec<f32>`) per decision and re-run a decision with a substituted trace,
//!   for the faithfulness eval in [`crate::faithfulness`]. Default: unsupported.

use crate::eval::{Evaluator, Query, cp_to_win_prob, material_cp, piece_value};
use crate::vocab;
use rand::{Rng, SeedableRng, rngs::StdRng, seq::SliceRandom};
use shakmaty::{Chess, Move, Position};

#[derive(Clone, Debug)]
pub struct PolicyAnalysis {
    /// Top-k candidate moves, best first.
    pub candidates: Vec<Move>,
    /// The policy's own principal variation from this position.
    pub pv: Vec<Move>,
    /// Win probability for the side to move, as estimated by the policy.
    pub value: f64,
}

pub trait Policy: Send {
    fn name(&self) -> String;
    /// Choose a legal move. Only called on positions with at least one legal move.
    fn choose(&mut self, pos: &Chess) -> Move;
    fn new_game(&mut self) {}

    /// Top-k candidates, best first. Default: just `choose`.
    fn candidates(&mut self, pos: &Chess, _k: usize) -> Vec<Move> {
        vec![self.choose(pos)]
    }
    /// Win probability for the side to move. Default: 0.5 (no opinion).
    fn value(&mut self, _pos: &Chess) -> f64 {
        0.5
    }
    /// Candidates + PV + value. The PV starts with `candidates[0]` (so the PV
    /// and the top candidate never disagree through tie-breaking) and then
    /// rolls out `choose`.
    fn analyse(&mut self, pos: &Chess, k: usize, pv_len: usize) -> PolicyAnalysis {
        let candidates = if pos.is_game_over() { vec![] } else { self.candidates(pos, k) };
        let mut pv = vec![];
        let mut p = pos.clone();
        if let Some(&first) = candidates.first() {
            if pv_len > 0 {
                p.play_unchecked(first);
                pv.push(first);
            }
        }
        while pv.len() < pv_len && !p.is_game_over() {
            let m = self.choose(&p);
            p.play_unchecked(m);
            pv.push(m);
        }
        let value = self.value(pos);
        PolicyAnalysis { candidates, pv, value }
    }

    /// Choose and return the internal trace used for the decision, if any.
    fn choose_traced(&mut self, pos: &Chess) -> (Move, Option<Vec<f32>>) {
        (self.choose(pos), None)
    }
    /// Re-run the decision with `trace` substituted for the internal one.
    /// `None` = the policy does not support trace interventions.
    fn choose_with_trace(&mut self, _pos: &Chess, _trace: &[f32]) -> Option<Move> {
        None
    }
}

/// Uniform random legal move (ladder floor, anchored at 0 Elo as in Queen).
pub struct RandomPolicy {
    rng: StdRng,
}

impl RandomPolicy {
    pub fn new(seed: u64) -> Self {
        RandomPolicy { rng: StdRng::seed_from_u64(seed) }
    }
}

impl Policy for RandomPolicy {
    fn name(&self) -> String {
        "random_legal".into()
    }
    fn choose(&mut self, pos: &Chess) -> Move {
        let ms = pos.legal_moves();
        ms[self.rng.random_range(0..ms.len())]
    }
}

/// Score of a move for 1-ply greedy material: mate = +inf, else material after the move.
fn greedy_score(pos: &Chess, m: Move) -> i32 {
    let mut c = pos.clone();
    c.play_unchecked(m);
    if c.is_checkmate() {
        return 1_000_000;
    }
    -material_cp(&c)
}

/// 1-ply greedy material: maximise own material after the move (mate-in-1 first),
/// random tie-break. Does not look at the opponent's reply, so it hangs pieces.
pub struct GreedyMaterial {
    rng: StdRng,
}

impl GreedyMaterial {
    pub fn new(seed: u64) -> Self {
        GreedyMaterial { rng: StdRng::seed_from_u64(seed) }
    }
    fn ranked(&mut self, pos: &Chess) -> Vec<(Move, i32)> {
        let mut ms: Vec<Move> = pos.legal_moves().into_iter().collect();
        ms.shuffle(&mut self.rng);
        let mut v: Vec<(Move, i32)> = ms.into_iter().map(|m| (m, greedy_score(pos, m))).collect();
        v.sort_by(|a, b| b.1.cmp(&a.1));
        v
    }
}

impl Policy for GreedyMaterial {
    fn name(&self) -> String {
        "greedy_material_1ply".into()
    }
    fn choose(&mut self, pos: &Chess) -> Move {
        self.ranked(pos)[0].0
    }
    fn candidates(&mut self, pos: &Chess, k: usize) -> Vec<Move> {
        self.ranked(pos).into_iter().take(k).map(|x| x.0).collect()
    }
    fn value(&mut self, pos: &Chess) -> f64 {
        if pos.is_checkmate() {
            return 0.0;
        }
        if pos.is_game_over() {
            return 0.5;
        }
        let best = self.ranked(pos)[0].1;
        if best >= 1_000_000 { 1.0 } else { cp_to_win_prob(best) }
    }
}

/// An evaluator (e.g. Stockfish) playing at a fixed node budget.
pub struct EnginePolicy {
    pub ev: Box<dyn Evaluator>,
    pub nodes: u64,
    pub label: String,
}

impl EnginePolicy {
    pub fn new(ev: Box<dyn Evaluator>, nodes: u64, label: impl Into<String>) -> Self {
        EnginePolicy { ev, nodes, label: label.into() }
    }
}

impl Policy for EnginePolicy {
    fn name(&self) -> String {
        self.label.clone()
    }
    fn new_game(&mut self) {
        let _ = self.ev.new_game();
    }
    fn choose(&mut self, pos: &Chess) -> Move {
        // Within a game the hash is kept (independent = false), as in Queen's match play.
        let q = Query::nodes(self.nodes).independent(false);
        match self.ev.analyse(pos, &q) {
            Ok(a) => a.bestmove.or_else(|| a.top().and_then(|l| l.best())).unwrap_or_else(|| pos.legal_moves()[0]),
            Err(e) => panic!("{}: engine failed: {e}", self.label),
        }
    }
    fn candidates(&mut self, pos: &Chess, k: usize) -> Vec<Move> {
        let q = Query::nodes(self.nodes).multipv(k as u32);
        self.ev.analyse(pos, &q).map(|a| a.lines.iter().filter_map(|l| l.best()).collect()).unwrap_or_default()
    }
    fn value(&mut self, pos: &Chess) -> f64 {
        self.ev.analyse(pos, &Query::nodes(self.nodes)).ok().and_then(|a| a.top().map(|l| l.win_prob())).unwrap_or(0.5)
    }
}

/// Stub policy with a faithful trace: the trace is a per-vocab-index score
/// vector (material gain of each legal move, 0 elsewhere); the decision is the
/// argmax of the trace over legal moves (ties -> lowest index). Substituting
/// the trace therefore changes decisions whenever the substitute ranks moves
/// differently. Placeholder until a brain exposes its own trace.
pub struct TracedGreedy;

impl TracedGreedy {
    fn trace_of(pos: &Chess) -> Vec<f32> {
        let mut t = vec![0f32; vocab::VOCAB_SIZE];
        for (i, m) in vocab::legal_indexed(pos) {
            let gain = m.capture().map(piece_value).unwrap_or(0) as f32 / 100.0;
            let s = greedy_score(pos, m);
            // Quiet-move tie-break: centralisation of the destination square.
            let to = m.to();
            let (f, r) = (to.file() as i32, to.rank() as i32);
            let central = 6 - ((2 * f - 7).abs() + (2 * r - 7).abs()) / 2;
            t[i as usize] = if s >= 1_000_000 { 100.0 } else { gain + 0.01 * (central as f32 + 1.0) };
        }
        t
    }
    fn decide(pos: &Chess, trace: &[f32]) -> Move {
        let mut best: Option<(u16, Move)> = None;
        let mut legal = vocab::legal_indexed(pos);
        legal.sort_by_key(|x| x.0);
        for (i, m) in legal {
            let v = trace.get(i as usize).copied().unwrap_or(0.0);
            if best.is_none_or(|(bi, _)| v > trace.get(bi as usize).copied().unwrap_or(0.0)) {
                best = Some((i, m));
            }
        }
        best.unwrap().1
    }
}

impl Policy for TracedGreedy {
    fn name(&self) -> String {
        "traced_greedy_stub".into()
    }
    fn choose(&mut self, pos: &Chess) -> Move {
        Self::decide(pos, &Self::trace_of(pos))
    }
    fn choose_traced(&mut self, pos: &Chess) -> (Move, Option<Vec<f32>>) {
        let t = Self::trace_of(pos);
        (Self::decide(pos, &t), Some(t))
    }
    fn choose_with_trace(&mut self, pos: &Chess, trace: &[f32]) -> Option<Move> {
        Some(Self::decide(pos, trace))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::parse_fen;
    use crate::uci_str;

    #[test]
    fn greedy_takes_queen_and_mates() {
        let mut g = GreedyMaterial::new(0);
        let pos = parse_fen("4k3/8/8/3q4/8/8/8/3RK3 w - - 0 1").unwrap();
        assert_eq!(uci_str(g.choose(&pos)), "d1d5");
        let pos = parse_fen("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1").unwrap();
        assert_eq!(uci_str(g.choose(&pos)), "a1a8");
        assert_eq!(g.value(&pos), 1.0);
        let a = g.analyse(&pos, 3, 4);
        assert_eq!(a.candidates.len(), 3);
        assert!(!a.pv.is_empty());
    }

    #[test]
    fn random_is_legal() {
        let mut r = RandomPolicy::new(1);
        let pos = Chess::default();
        for _ in 0..50 {
            assert!(pos.is_legal(r.choose(&pos)));
        }
    }
}
