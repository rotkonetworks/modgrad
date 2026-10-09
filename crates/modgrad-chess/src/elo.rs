//! Match play, maximum-likelihood Elo with anchors, and rollout regret.
//!
//! Queen ref: `eval/match.py` (fixed openings x both colours, 400-ply cap scored
//! as a draw, illegal move / error = forfeit), `eval/elo.py` (Bradley-Terry MLE
//! by coordinate ascent on an integer grid [-200, 3600], 95% CI = profile
//! likelihood within 1.92 of the max), `configs/eval/model_ladder.yaml`
//! (fixed opponent anchors on Queen's internal ladder, where `random_legal = 0`).
//!
//! Differences from the reference:
//! * Draws by repetition / 50 moves are applied automatically (Queen: python-chess
//!   `claim_draw=True`, which ends the game at the same points).
//! * Games run in parallel (rayon); each player keeps a pool of policy instances.
//! * Queen's anchor ratings were measured with a 2025-08 Stockfish dev build; we
//!   run Stockfish 19, so those anchors are approximate until re-fitted with
//!   [`fit_elos`] on our own ladder (see the example binary's `--calibrate`).

use crate::env::{ChessEnv, EnvConfig, Termination};
use crate::eval::{EngineError, EvalPool};
use crate::judge::Judge;
use crate::policy::Policy;
use crate::uci_str;
use rayon::prelude::*;
use serde::Serialize;
use shakmaty::{Chess, Position, san::San};
use std::collections::{BTreeMap, HashMap};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Mutex};

pub const MAX_PLIES: u32 = 400;

#[derive(Clone, Debug, Serialize)]
pub struct Opening {
    pub name: &'static str,
    pub moves_san: Vec<&'static str>,
}

/// The 5 match openings of Queen `eval/match.py`.
pub fn match_openings() -> Vec<Opening> {
    vec![
        Opening { name: "italian_setup", moves_san: vec!["e4", "e5", "Nf3", "Nc6"] },
        Opening { name: "open_sicilian_setup", moves_san: vec!["e4", "c5", "Nf3", "d6"] },
        Opening { name: "qgd_setup", moves_san: vec!["d4", "d5", "c4", "e6"] },
        Opening { name: "kings_indian_setup", moves_san: vec!["d4", "Nf6", "c4", "g6"] },
        Opening { name: "english_four_knights", moves_san: vec!["c4", "e5", "Nc3", "Nf6"] },
    ]
}

/// The 2 openings of Queen's model ladder (`configs/eval/model_ladder.yaml`).
pub fn ladder_openings() -> Vec<Opening> {
    match_openings().into_iter().filter(|o| o.name == "italian_setup" || o.name == "qgd_setup").collect()
}

/// Queen's fixed Stockfish ladder anchors: (name, nodes, Elo on Queen's internal scale, random_legal = 0).
pub const QUEEN_SF_ANCHORS: &[(&str, u64, f64)] = &[
    ("stockfish_n10", 10, 1313.8053715072067),
    ("stockfish_n100", 100, 1421.3434964242388),
    ("stockfish_n1000", 1000, 1932.8449368053703),
    ("stockfish_n3000", 3000, 2173.6689333365553),
];

pub type PolicyFactory = Arc<dyn Fn(u64) -> Box<dyn Policy> + Send + Sync>;

/// A named player with a pool of policy instances (engines are expensive to spawn).
#[derive(Clone)]
pub struct Player {
    pub name: String,
    make: PolicyFactory,
    idle: Arc<Mutex<Vec<Box<dyn Policy>>>>,
    counter: Arc<Mutex<u64>>,
}

impl Player {
    pub fn new(name: impl Into<String>, make: PolicyFactory) -> Self {
        Player { name: name.into(), make, idle: Arc::new(Mutex::new(vec![])), counter: Arc::new(Mutex::new(0)) }
    }
    fn checkout(&self) -> Box<dyn Policy> {
        if let Some(p) = self.idle.lock().unwrap().pop() {
            return p;
        }
        let seed = {
            let mut c = self.counter.lock().unwrap();
            *c += 1;
            *c
        };
        (self.make)(seed)
    }
    fn checkin(&self, p: Box<dyn Policy>) {
        self.idle.lock().unwrap().push(p);
    }
    /// Borrow a policy instance from the pool (return it with `checkin_pub`).
    pub fn checkout_pub(&self) -> Box<dyn Policy> {
        self.checkout()
    }
    pub fn checkin_pub(&self, p: Box<dyn Policy>) {
        self.checkin(p)
    }
    /// Drop pooled instances (e.g. to shut down engine processes).
    pub fn release(&self) {
        self.idle.lock().unwrap().clear();
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct GameRecord {
    pub opening: String,
    pub white: String,
    pub black: String,
    /// 1 / 0.5 / 0 from White's point of view.
    pub result_white: f64,
    pub termination: String,
    pub plies: u32,
    pub moves_uci: Vec<String>,
}

/// Play one game from an opening (SAN list). Illegal moves or panics forfeit.
pub fn play_game(white: &mut dyn Policy, black: &mut dyn Policy, opening: &Opening, max_plies: u32) -> GameRecord {
    let mut env = ChessEnv::new(EnvConfig { pov: true, max_plies });
    white.new_game();
    black.new_game();
    let mut rec = GameRecord {
        opening: opening.name.to_string(),
        white: white.name(),
        black: black.name(),
        result_white: 0.5,
        termination: String::new(),
        plies: 0,
        moves_uci: vec![],
    };
    for san in &opening.moves_san {
        let m = san.parse::<San>().unwrap().to_move(env.position()).expect("bad opening");
        rec.moves_uci.push(uci_str(m));
        env.step_move(m);
    }
    loop {
        let pos = env.position().clone();
        let white_to_move = pos.turn().is_white();
        let mover: &mut dyn Policy = if white_to_move { &mut *white } else { &mut *black };
        let chosen = catch_unwind(AssertUnwindSafe(|| mover.choose(&pos)));
        let m = match chosen {
            Ok(m) if pos.is_legal(m) => m,
            Ok(m) => {
                rec.result_white = if white_to_move { 0.0 } else { 1.0 };
                rec.termination = format!("forfeit_illegal:{}", uci_str(m));
                break;
            }
            Err(_) => {
                rec.result_white = if white_to_move { 0.0 } else { 1.0 };
                rec.termination = "forfeit_error".into();
                break;
            }
        };
        rec.moves_uci.push(uci_str(m));
        let r = env.step_move(m);
        if r.done {
            rec.result_white = (r.reward_white as f64 + 1.0) / 2.0;
            rec.termination = match r.info.termination.unwrap() {
                Termination::MaxPlies => format!("ply_cap_{max_plies}_drawn"),
                t => format!("{t:?}").to_lowercase(),
            };
            break;
        }
    }
    rec.plies = env.ply();
    rec
}

#[derive(Clone, Debug, Serialize)]
pub struct MatchResult {
    pub a: String,
    pub b: String,
    pub games: u32,
    pub score_a: f64,
    pub records: Vec<GameRecord>,
}

/// Play `rounds` x (each opening x both colours) between A and B, in parallel.
pub fn play_match(a: &Player, b: &Player, openings: &[Opening], rounds: usize, max_plies: u32) -> MatchResult {
    let schedule: Vec<(&Opening, bool)> = (0..rounds)
        .flat_map(|_| openings.iter().flat_map(|o| [(o, true), (o, false)]))
        .collect();
    let results: Vec<(GameRecord, f64)> = schedule
        .par_iter()
        .map(|&(op, a_white)| {
            let mut pa = a.checkout();
            let mut pb = b.checkout();
            let rec = if a_white {
                play_game(pa.as_mut(), pb.as_mut(), op, max_plies)
            } else {
                play_game(pb.as_mut(), pa.as_mut(), op, max_plies)
            };
            a.checkin(pa);
            b.checkin(pb);
            let s = if a_white { rec.result_white } else { 1.0 - rec.result_white };
            (rec, s)
        })
        .collect();
    let score_a = results.iter().map(|r| r.1).sum();
    MatchResult { a: a.name.clone(), b: b.name.clone(), games: results.len() as u32, score_a, records: results.into_iter().map(|r| r.0).collect() }
}

// ---------------------------------------------------------------------------
// Ratings (port of Queen eval/elo.py)

pub const RATING_LO: i32 = -200;
pub const RATING_HI: i32 = 3600;
const CHI2_95_HALF: f64 = 1.92;

#[derive(Clone, Debug, Serialize)]
pub struct Match {
    pub a: String,
    pub b: String,
    pub score_a: f64,
    pub games: u32,
}

#[derive(Clone, Debug, Serialize)]
pub struct Rating {
    pub elo: f64,
    pub ci95_low: Option<f64>,
    pub ci95_high: Option<f64>,
    pub anchored: bool,
    /// True if the estimate sits on the grid boundary (clean sweep / zero score):
    /// the true value is beyond it and only the bound is meaningful.
    pub at_boundary: bool,
}

pub fn expected_score(ra: f64, rb: f64) -> f64 {
    1.0 / (1.0 + 10f64.powf((rb - ra) / 400.0))
}

fn loglik(r: f64, opp: &[(f64, f64, u32)]) -> f64 {
    opp.iter()
        .map(|&(s, ro, g)| {
            let p = expected_score(r, ro).clamp(1e-12, 1.0 - 1e-12);
            s * p.ln() + (g as f64 - s) * (1.0 - p).ln()
        })
        .sum()
}

fn grid_lls(opp: &[(f64, f64, u32)]) -> Vec<f64> {
    (RATING_LO..=RATING_HI).map(|r| loglik(r as f64, opp)).collect()
}

fn argmax(v: &[f64]) -> usize {
    let mut bi = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[bi] {
            bi = i;
        }
    }
    bi
}

/// Fit Elo for every non-anchored player appearing in `matches`.
pub fn fit_elos(matches: &[Match], anchors: &HashMap<String, f64>) -> BTreeMap<String, Rating> {
    let mut names: Vec<String> = matches.iter().flat_map(|m| [m.a.clone(), m.b.clone()]).chain(anchors.keys().cloned()).collect();
    names.sort();
    names.dedup();
    let mut elo: HashMap<String, f64> = names.iter().map(|n| (n.clone(), anchors.get(n).copied().unwrap_or(1500.0))).collect();
    let mut played: HashMap<String, Vec<(f64, String, u32)>> = names.iter().map(|n| (n.clone(), vec![])).collect();
    for m in matches {
        played.get_mut(&m.a).unwrap().push((m.score_a, m.b.clone(), m.games));
        played.get_mut(&m.b).unwrap().push((m.games as f64 - m.score_a, m.a.clone(), m.games));
    }
    let free: Vec<String> = names.iter().filter(|n| !anchors.contains_key(*n)).cloned().collect();
    for _ in 0..100 {
        let mut moved = false;
        for n in &free {
            let opp: Vec<(f64, f64, u32)> = played[n].iter().map(|(s, o, g)| (*s, elo[o], *g)).collect();
            if opp.is_empty() {
                continue;
            }
            let best = (RATING_LO + argmax(&grid_lls(&opp)) as i32) as f64;
            if best != elo[n] {
                elo.insert(n.clone(), best);
                moved = true;
            }
        }
        if !moved {
            break;
        }
    }
    let mut out = BTreeMap::new();
    for n in &names {
        if anchors.contains_key(n) || played[n].is_empty() {
            out.insert(n.clone(), Rating { elo: elo[n], ci95_low: None, ci95_high: None, anchored: anchors.contains_key(n), at_boundary: false });
            continue;
        }
        let opp: Vec<(f64, f64, u32)> = played[n].iter().map(|(s, o, g)| (*s, elo[o], *g)).collect();
        let lls = grid_lls(&opp);
        let mx = lls[argmax(&lls)];
        let valid: Vec<i32> = lls.iter().enumerate().filter(|(_, l)| **l >= mx - CHI2_95_HALF).map(|(i, _)| RATING_LO + i as i32).collect();
        let e = elo[n];
        out.insert(
            n.clone(),
            Rating {
                elo: e,
                ci95_low: valid.first().map(|&x| x as f64),
                ci95_high: valid.last().map(|&x| x as f64),
                anchored: false,
                at_boundary: e <= RATING_LO as f64 || e >= RATING_HI as f64,
            },
        );
    }
    out
}

// ---------------------------------------------------------------------------
// Rollout regret: playing-strength proxy that does not need full games.

#[derive(Clone, Debug, Serialize)]
pub struct RegretReport {
    pub policy: String,
    pub positions: usize,
    pub policy_moves: usize,
    /// Sum over policy moves of the win-probability drop vs the engine's best.
    pub total_regret: f64,
    pub mean_regret_per_move: f64,
    /// Mean over positions of the summed regret of that rollout.
    pub mean_regret_per_position: f64,
    /// Fraction of policy moves with drop >= judge.mistake_drop.
    pub mistake_rate: f64,
    /// Fraction of policy moves equal to the engine's best.
    pub best_move_rate: f64,
    /// Mean regret of the i-th policy move of the rollouts (later moves saturate once a side is lost).
    pub mean_regret_by_move_index: Vec<f64>,
}

/// From each root the policy plays up to `n_moves` of its own moves; the
/// opponent replies with the engine's best move at `judge.nodes`. Each policy
/// move is audited against the engine's best at the same budget.
pub fn rollout_regret(
    policy: &Player,
    pool: &EvalPool,
    judge: &Judge,
    roots: &[Chess],
    n_moves: usize,
) -> Result<RegretReport, EngineError> {
    let per: Vec<Result<(usize, f64, usize, usize, Vec<f64>), EngineError>> = roots
        .par_iter()
        .map(|root| {
            let mut p = policy.checkout();
            p.new_game();
            let r = pool.with(|ev| -> Result<(usize, f64, usize, usize, Vec<f64>), EngineError> {
                let mut pos = root.clone();
                let (mut moves, mut regret, mut mistakes, mut best, mut drops) = (0, 0.0, 0, 0, vec![]);
                while moves < n_moves && !pos.is_game_over() {
                    let m = p.choose(&pos);
                    let a = judge.audit(ev, &pos, m)?;
                    regret += a.drop;
                    drops.push(a.drop);
                    mistakes += a.is_mistake as usize;
                    best += (a.played == a.best) as usize;
                    moves += 1;
                    pos.play_unchecked(m);
                    if pos.is_game_over() {
                        break;
                    }
                    let reply = judge.suggestions(ev, &pos, 1)?;
                    pos.play_unchecked(reply[0].mv);
                }
                Ok((moves, regret, mistakes, best, drops))
            });
            policy.checkin(p);
            r?
        })
        .collect();
    let mut rep = RegretReport {
        policy: policy.name.clone(),
        positions: roots.len(),
        policy_moves: 0,
        total_regret: 0.0,
        mean_regret_per_move: 0.0,
        mean_regret_per_position: 0.0,
        mistake_rate: 0.0,
        best_move_rate: 0.0,
        mean_regret_by_move_index: vec![],
    };
    let (mut mist, mut best) = (0, 0);
    let mut by_idx: Vec<(f64, usize)> = vec![];
    for r in per {
        let (m, g, mi, b, d) = r?;
        for (i, x) in d.into_iter().enumerate() {
            if by_idx.len() <= i {
                by_idx.resize(i + 1, (0.0, 0));
            }
            by_idx[i].0 += x;
            by_idx[i].1 += 1;
        }
        rep.policy_moves += m;
        rep.total_regret += g;
        mist += mi;
        best += b;
    }
    let n = rep.policy_moves.max(1) as f64;
    rep.mean_regret_per_move = rep.total_regret / n;
    rep.mean_regret_per_position = rep.total_regret / roots.len().max(1) as f64;
    rep.mistake_rate = mist as f64 / n;
    rep.best_move_rate = best as f64 / n;
    rep.mean_regret_by_move_index = by_idx.iter().map(|(s, c)| s / *c as f64).collect();
    Ok(rep)
}

/// Keep positions whose engine win probability (side to move) lies in [lo, hi].
/// Regret saturates in decided positions (every move keeps wp near 0 or 1), so
/// held-out regret sets should be restricted to roughly balanced positions.
pub fn filter_balanced(pool: &EvalPool, judge: &Judge, positions: &[Chess], lo: f64, hi: f64) -> Result<Vec<Chess>, EngineError> {
    let keep = pool.par_map(positions, |ev, p| -> Result<bool, EngineError> {
        if p.is_game_over() {
            return Ok(false);
        }
        let s = judge.suggestions(ev, p, 1)?;
        Ok(s.first().is_some_and(|s| s.wp >= lo && s.wp <= hi))
    })?;
    let mut out = vec![];
    for (p, k) in positions.iter().zip(keep) {
        if k? {
            out.push(p.clone());
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policy::{GreedyMaterial, RandomPolicy};

    #[test]
    fn fit_matches_closed_form_single_opponent() {
        // 75% vs a 1000 anchor -> 1000 + 400*log10(3) = 1190.8
        let m = vec![Match { a: "x".into(), b: "anchor".into(), score_a: 30.0, games: 40 }];
        let anchors = HashMap::from([("anchor".to_string(), 1000.0)]);
        let r = fit_elos(&m, &anchors);
        assert!((r["x"].elo - 1191.0).abs() <= 1.0, "{:?}", r["x"]);
        assert!(r["x"].ci95_low.unwrap() < 1191.0 && r["x"].ci95_high.unwrap() > 1191.0);
        assert!(r["anchor"].anchored);
        // Clean sweep pins to the boundary.
        let m = vec![Match { a: "x".into(), b: "anchor".into(), score_a: 0.0, games: 10 }];
        let r = fit_elos(&m, &anchors);
        assert!(r["x"].at_boundary && r["x"].elo == RATING_LO as f64);
    }

    #[test]
    fn chain_fit() {
        let m = vec![
            Match { a: "b".into(), b: "a".into(), score_a: 7.5, games: 10 },
            Match { a: "c".into(), b: "b".into(), score_a: 7.5, games: 10 },
        ];
        let r = fit_elos(&m, &HashMap::from([("a".to_string(), 0.0)]));
        assert!(r["b"].elo > 150.0 && r["c"].elo > r["b"].elo + 100.0, "{r:?}");
    }

    #[test]
    fn greedy_beats_random_short_match() {
        let g = Player::new("greedy", Arc::new(|s| Box::new(GreedyMaterial::new(s)) as Box<dyn Policy>));
        let r = Player::new("random", Arc::new(|s| Box::new(RandomPolicy::new(s + 100)) as Box<dyn Policy>));
        let res = play_match(&g, &r, &ladder_openings(), 2, 200);
        assert_eq!(res.games, 8);
        assert!(res.score_a >= 5.0, "greedy scored {} / 8", res.score_a);
    }
}
