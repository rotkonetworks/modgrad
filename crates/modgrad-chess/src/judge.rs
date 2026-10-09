//! Verifier / judge built on an [`Evaluator`] at a fixed node budget.
//!
//! Queen ref: `datagen/self_distill/oracle.py` (`move_audits`, `comparisons`)
//! and `analysis.py::finish_critical`.
//!
//! * A move's **win-rate drop** = `max(0, wp(best) - wp(move))`, where `best` is
//!   the engine's top move from an unrestricted search, and both win
//!   probabilities come from ONE restricted MultiPV search over `{best, move}`
//!   (`searchmoves`), so they share the same search and node budget.
//! * `is_mistake` = drop >= `mistake_drop` (default 0.10 = 10 percentage points).
//! * `blundercheck(line)` walks a PV and truncates it at the first illegal or
//!   mistake move (checking both sides' moves), returning the clean prefix.

use crate::eval::{EngineError, Evaluator, Query, WinProbModel};
use crate::{parse_uci, uci_str};
use serde::Serialize;
use shakmaty::{Chess, Move, Position};

#[derive(Clone, Debug)]
pub struct Judge {
    pub nodes: u64,
    pub mistake_drop: f64,
    pub model: WinProbModel,
}

impl Default for Judge {
    fn default() -> Self {
        Judge { nodes: 1000, mistake_drop: 0.10, model: WinProbModel::LichessCp }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct MoveAudit {
    pub played: String,
    pub best: String,
    pub best_wp: f64,
    pub played_wp: f64,
    pub drop: f64,
    pub is_mistake: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub enum Stop {
    Complete,
    /// 0-based ply index of the first illegal / unparsable move.
    Illegal { ply: usize },
    /// 0-based ply index of the first mistake.
    Mistake { ply: usize, drop: f64 },
}

#[derive(Clone, Debug, Serialize)]
pub struct BlunderCheck {
    #[serde(skip)]
    pub accepted: Vec<Move>,
    pub accepted_uci: Vec<String>,
    pub audits: Vec<MoveAudit>,
    pub stop: Stop,
}

/// One engine suggestion: move, its win probability (side to move), and PV.
#[derive(Clone, Debug)]
pub struct Suggestion {
    pub mv: Move,
    pub wp: f64,
    pub pv: Vec<Move>,
}

impl Judge {
    pub fn new(nodes: u64) -> Self {
        Judge { nodes, ..Default::default() }
    }

    /// Unrestricted MultiPV-k search: the engine's top-k moves.
    pub fn suggestions(&self, ev: &mut dyn Evaluator, pos: &Chess, k: u32) -> Result<Vec<Suggestion>, EngineError> {
        if pos.is_game_over() {
            return Ok(vec![]);
        }
        let a = ev.analyse(pos, &Query::nodes(self.nodes).multipv(k))?;
        let mut out: Vec<Suggestion> = a
            .lines
            .iter()
            .filter_map(|l| Some(Suggestion { mv: l.best()?, wp: l.win_prob_with(self.model), pv: l.pv.clone() }))
            .collect();
        if out.is_empty() {
            if let Some(m) = a.bestmove {
                out.push(Suggestion { mv: m, wp: 0.5, pv: vec![m] });
            }
        }
        Ok(out)
    }

    /// Win probability (side to move) of each move, from one restricted search.
    /// Moves the engine omits are re-searched individually (Queen ref: "recovery").
    pub fn compare(&self, ev: &mut dyn Evaluator, pos: &Chess, moves: &[Move]) -> Result<Vec<f64>, EngineError> {
        let mut uniq: Vec<Move> = vec![];
        for &m in moves {
            if !uniq.contains(&m) {
                uniq.push(m);
            }
        }
        let a = ev.analyse(pos, &Query::nodes(self.nodes).multipv(uniq.len() as u32).searchmoves(uniq.clone()))?;
        let mut wp: Vec<Option<f64>> = vec![None; uniq.len()];
        for l in &a.lines {
            if let Some(b) = l.best() {
                if let Some(i) = uniq.iter().position(|&m| m == b) {
                    wp[i].get_or_insert(l.win_prob_with(self.model));
                }
            }
        }
        for i in 0..uniq.len() {
            if wp[i].is_none() {
                let a = ev.analyse(pos, &Query::nodes(self.nodes).searchmoves(vec![uniq[i]]))?;
                wp[i] = Some(a.top().map(|l| l.win_prob_with(self.model)).unwrap_or(0.5));
            }
        }
        Ok(moves.iter().map(|m| wp[uniq.iter().position(|u| u == m).unwrap()].unwrap()).collect())
    }

    /// Audit one move: win-rate drop vs the engine's best.
    pub fn audit(&self, ev: &mut dyn Evaluator, pos: &Chess, played: Move) -> Result<MoveAudit, EngineError> {
        let top = self.suggestions(ev, pos, 1)?;
        let Some(best) = top.first() else {
            return Err(EngineError::Protocol("no legal moves to audit".into()));
        };
        let (best_wp, played_wp) = if best.mv == played {
            (best.wp, best.wp)
        } else {
            let w = self.compare(ev, pos, &[best.mv, played])?;
            (w[0], w[1])
        };
        let drop = (best_wp - played_wp).max(0.0);
        Ok(MoveAudit {
            played: uci_str(played),
            best: uci_str(best.mv),
            best_wp,
            played_wp,
            drop,
            is_mistake: drop >= self.mistake_drop,
        })
    }

    pub fn is_mistake(&self, ev: &mut dyn Evaluator, pos: &Chess, m: Move) -> Result<bool, EngineError> {
        Ok(self.audit(ev, pos, m)?.is_mistake)
    }

    /// Truncate a UCI line at the first illegal or mistake move.
    pub fn blundercheck(&self, ev: &mut dyn Evaluator, root: &Chess, line: &[String]) -> Result<BlunderCheck, EngineError> {
        let mut pos = root.clone();
        let mut accepted = vec![];
        let mut audits = vec![];
        for (ply, u) in line.iter().enumerate() {
            let Some(m) = parse_uci(&pos, u) else {
                return Ok(BlunderCheck { accepted_uci: accepted.iter().map(|m| uci_str(*m)).collect(), accepted, audits, stop: Stop::Illegal { ply } });
            };
            let a = self.audit(ev, &pos, m)?;
            let mistake = a.is_mistake;
            let drop = a.drop;
            audits.push(a);
            if mistake {
                return Ok(BlunderCheck { accepted_uci: accepted.iter().map(|m| uci_str(*m)).collect(), accepted, audits, stop: Stop::Mistake { ply, drop } });
            }
            pos.play_unchecked(m);
            accepted.push(m);
        }
        Ok(BlunderCheck { accepted_uci: accepted.iter().map(|m| uci_str(*m)).collect(), accepted, audits, stop: Stop::Complete })
    }

    /// Same as [`Judge::blundercheck`] on already-parsed moves.
    pub fn blundercheck_moves(&self, ev: &mut dyn Evaluator, root: &Chess, line: &[Move]) -> Result<BlunderCheck, EngineError> {
        let s: Vec<String> = line.iter().map(|m| uci_str(*m)).collect();
        self.blundercheck(ev, root, &s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::parse_fen;
    use crate::eval::MaterialSearch;

    #[test]
    fn mistake_and_blundercheck_with_material_search() {
        let mut ev = MaterialSearch { depth: 2 };
        let j = Judge::new(1);
        // White can win a free queen with Rxd5; Kf1 instead is a mistake.
        let pos = parse_fen("4k3/8/8/3q4/8/8/8/3RK3 w - - 0 1").unwrap();
        let take = parse_uci(&pos, "d1d5").unwrap();
        let idle = parse_uci(&pos, "e1f1").unwrap();
        assert!(!j.is_mistake(&mut ev, &pos, take).unwrap());
        let a = j.audit(&mut ev, &pos, idle).unwrap();
        assert!(a.is_mistake && a.drop > 0.5, "{a:?}");
        // Line: good move, then illegal.
        let bc = j.blundercheck(&mut ev, &pos, &["d1d5".into(), "e8e7".into(), "zzzz".into()]).unwrap();
        assert_eq!(bc.accepted.len(), 2);
        assert_eq!(bc.stop, Stop::Illegal { ply: 2 });
        // Line: mistake at ply 0.
        let bc = j.blundercheck(&mut ev, &pos, &["e1f1".into(), "d5d1".into()]).unwrap();
        assert!(bc.accepted.is_empty());
        assert!(matches!(bc.stop, Stop::Mistake { ply: 0, .. }));
    }
}
