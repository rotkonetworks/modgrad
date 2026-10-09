//! Search-distillation data mining (Queen Algorithm 1).
//!
//! Queen ref: `datagen/self_distill/recursion.py` (`RecursiveMiner`:
//! `_prepare_candidates`, `_sample_children`, `_prepare_divergences`, `_decide`)
//! with defaults `max_recursions = 5`, `inject_drop = 0.05`,
//! `mistake_drop = 0.10`, `eval_truth_limit = 0.10`, `min_clean_ply = 1`.
//!
//! Per node (starting at a root position):
//! 1. The policy analyses the node: top-k candidates, its own PV, its value.
//! 2. Oracle: engine MultiPV-k suggestions repair missing candidates; one
//!    restricted search scores {candidates} U {engine best}. If every policy
//!    candidate is >= `inject_drop` worse than the engine best, the engine move
//!    is injected (replacing the weakest). Candidates are ordered by true
//!    win-rate and labelled x, y, z.
//! 3. Children: for each candidate, the policy analyses the child; the child's
//!    PV is blunder-checked (truncated at the first illegal move or mistake).
//! 4. Consolidation: select the child with the best predicted root value
//!    (1 - child value). New line = [selected move] + its clean PV. Compare with
//!    the policy's own root PV at the first divergence (restricted search on
//!    both moves): accept iff the new move is better. With no divergence, accept
//!    iff the inferred value is closer to the engine's value than the policy's.
//! 5. Decision (order as in Queen `_decide`): recurse when the ordering is bad
//!    (selected != x and x is >= inject_drop better), when the inferred value is
//!    >= eval_truth_limit from the engine's, when a child produced no clean
//!    prefix, or when the divergence test rejects; otherwise accept. Recursion
//!    moves to ONE child (the offending / selected one), depth + 1, and gives up
//!    (discard) after `max_recursions`.
//!
//! An accepted node yields one training target: (fen, best move, PV, value).
//! Note the accepted node can be a descendant of the original root (as in Queen).
//!
//! Differences from the reference: the policy is any [`Policy`] (no LLM text
//! parsing, so "malformed output" branches do not exist), no child retries,
//! terminal roots are skipped instead of being emitted, no LLM
//! consolidation pass (the target is the structured line itself), and a
//! divergence at the root reuses the candidate comparison's win-probabilities
//! instead of a second restricted search (avoids contradictory verdicts).

use crate::curriculum::{GameLine, self_play_games};
use crate::elo::{Player, PolicyFactory};
use crate::encode::to_fen;
use crate::eval::{EngineError, EvalPool, Evaluator};
use crate::judge::{Judge, Stop};
use crate::uci_str;
use rand::{Rng, SeedableRng, rngs::StdRng};
use rayon::prelude::*;
use serde::Serialize;
use shakmaty::{Chess, Move, Position};
use std::collections::BTreeMap;
use std::time::Instant;

#[derive(Clone, Debug)]
pub struct DistillConfig {
    pub k: usize,
    pub max_recursions: usize,
    pub inject_drop: f64,
    pub eval_truth_limit: f64,
    pub min_clean_ply: usize,
    /// Length of the policy PVs requested (root and children).
    pub pv_len: usize,
}

impl Default for DistillConfig {
    fn default() -> Self {
        DistillConfig { k: 3, max_recursions: 5, inject_drop: 0.05, eval_truth_limit: 0.10, min_clean_ply: 1, pv_len: 6 }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Candidate {
    pub label: char,
    pub mv: String,
    pub true_wp: f64,
    pub predicted_wp: f64,
    pub child_clean_pv: Vec<String>,
    pub child_valid: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct StepLog {
    pub fen: String,
    pub depth: usize,
    pub action: String,
    pub reason: String,
    pub candidates: Vec<Candidate>,
    pub injected_engine_move: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct DistillRecord {
    pub root_fen: String,
    /// Position the target is for (root or a descendant reached by recursion).
    pub fen: String,
    pub depth: usize,
    pub best_move: String,
    pub pv: Vec<String>,
    /// Inferred value (side to move) from the consolidated children.
    pub value: f64,
    /// Engine win-probability of the engine's best move here.
    pub engine_value: f64,
    pub engine_best: String,
    /// Policy's own top move / PV / value at `fen`.
    pub policy_move: String,
    pub policy_pv: Vec<String>,
    pub policy_value: f64,
    pub reason: String,
    pub trajectory: Vec<StepLog>,
}

#[derive(Clone, Debug, Serialize)]
pub enum Outcome {
    Accepted(DistillRecord),
    Discarded { root_fen: String, reason: String, trajectory: Vec<StepLog> },
    Skipped { root_fen: String, reason: String },
}

struct ChildEval {
    predicted_root_wp: f64,
    clean: Vec<Move>,
    boundary: Option<Move>,
    valid: bool,
}

fn child_eval(policy: &mut dyn crate::policy::Policy, ev: &mut dyn Evaluator, judge: &Judge, cfg: &DistillConfig, child: &Chess) -> Result<ChildEval, EngineError> {
    if child.is_game_over() {
        let v = if child.is_checkmate() { 0.0 } else { 0.5 };
        return Ok(ChildEval { predicted_root_wp: 1.0 - v, clean: vec![], boundary: None, valid: true });
    }
    let a = policy.analyse(child, 1, cfg.pv_len);
    let bc = judge.blundercheck_moves(ev, child, &a.pv)?;
    let boundary = match bc.stop {
        Stop::Mistake { ply, .. } => a.pv.get(ply).copied(),
        _ => None,
    };
    // Terminal after the full clean PV counts as valid (Queen: parsed["terminal"]).
    let mut end = child.clone();
    for &m in &bc.accepted {
        end.play_unchecked(m);
    }
    let valid = bc.accepted.len() >= cfg.min_clean_ply || (end.is_game_over() && bc.stop == Stop::Complete);
    Ok(ChildEval { predicted_root_wp: 1.0 - a.value, clean: bc.accepted, boundary, valid })
}

/// Mine one root. Holds one policy instance and one evaluator for the whole walk.
pub fn mine_root(
    policy: &mut dyn crate::policy::Policy,
    ev: &mut dyn Evaluator,
    judge: &Judge,
    cfg: &DistillConfig,
    root: &Chess,
) -> Result<Outcome, EngineError> {
    let root_fen = to_fen(root);
    if root.is_game_over() {
        return Ok(Outcome::Skipped { root_fen, reason: "terminal root".into() });
    }
    let mut node = root.clone();
    let mut trajectory = vec![];
    for depth in 0..=cfg.max_recursions {
        let fen = to_fen(&node);
        // 1. policy root analysis
        let pa = policy.analyse(&node, cfg.k, cfg.pv_len);
        let n_legal = node.legal_moves().len();
        let required = cfg.k.min(n_legal);
        // 2. oracle: repair + compare + inject
        let sugg = judge.suggestions(ev, &node, required as u32)?;
        let best = sugg[0].mv;
        let mut repaired: Vec<Move> = vec![];
        for m in &pa.candidates {
            if !repaired.contains(m) && node.is_legal(*m) {
                repaired.push(*m);
            }
        }
        for s in &sugg {
            if repaired.len() >= required {
                break;
            }
            if !repaired.contains(&s.mv) {
                repaired.push(s.mv);
            }
        }
        repaired.truncate(required);
        let mut compared = repaired.clone();
        if !compared.contains(&best) {
            compared.push(best);
        }
        let wps = judge.compare(ev, &node, &compared)?;
        let wp_of = |m: Move| wps[compared.iter().position(|&c| c == m).unwrap()];
        let best_wp = wp_of(best);
        let mut predicted: Vec<(Move, f64)> = repaired.iter().map(|&m| (m, wp_of(m))).collect();
        predicted.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        let inject = !repaired.contains(&best) && best_wp - predicted[0].1 >= cfg.inject_drop;
        let mut chosen: Vec<(Move, f64)> = if inject {
            std::iter::once((best, best_wp)).chain(predicted.iter().take(required.saturating_sub(1)).copied()).collect()
        } else {
            predicted.iter().take(required).copied().collect()
        };
        chosen.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        // 3. children
        let mut kids = vec![];
        for &(m, _) in &chosen {
            let mut c = node.clone();
            c.play_unchecked(m);
            kids.push(child_eval(policy, ev, judge, cfg, &c)?);
        }
        let cands: Vec<Candidate> = chosen
            .iter()
            .zip(&kids)
            .enumerate()
            .map(|(i, (&(m, t), k))| Candidate {
                label: (b'x' + i as u8) as char,
                mv: uci_str(m),
                true_wp: t,
                predicted_wp: k.predicted_root_wp,
                child_clean_pv: k.clean.iter().map(|m| uci_str(*m)).collect(),
                child_valid: k.valid,
            })
            .collect();
        // 4. consolidation: select by predicted root value (ties -> earlier label)
        let mut sel = 0;
        for i in 1..kids.len() {
            if kids[i].predicted_root_wp > kids[sel].predicted_root_wp {
                sel = i;
            }
        }
        let selected_move = chosen[sel].0;
        let inferred = kids[sel].predicted_root_wp;
        let new_err = (inferred - best_wp).abs();
        let old_err = (pa.value - best_wp).abs();
        let mut new_line = vec![selected_move];
        new_line.extend(kids[sel].clean.iter().copied());
        let old_line = pa.pv.clone();

        let mut log = StepLog { fen: fen.clone(), depth, action: String::new(), reason: String::new(), candidates: cands, injected_engine_move: inject };
        let recurse_into = |i: usize| {
            let mut c = node.clone();
            c.play_unchecked(chosen[i].0);
            c
        };
        // 5. decision
        let ordering_bad = sel != 0 && chosen[0].1 - chosen[sel].1 >= cfg.inject_drop;
        let decision: Result<String, (String, Chess)> = if ordering_bad {
            let worst = (0..kids.len())
                .max_by(|&a, &b| {
                    (kids[a].predicted_root_wp - chosen[a].1).abs().partial_cmp(&(kids[b].predicted_root_wp - chosen[b].1).abs()).unwrap()
                })
                .unwrap();
            Err(("incorrect child ordering".into(), recurse_into(worst)))
        } else if new_err >= cfg.eval_truth_limit {
            Err(("inferred evaluation outside truth limit".into(), recurse_into(0)))
        } else if let Some(bad) = kids.iter().position(|k| !k.valid) {
            Err(("child has no clean prefix".into(), recurse_into(bad)))
        } else {
            // first divergence
            let mut p = node.clone();
            let mut verdict: Option<(bool, String)> = None;
            for i in 0..old_line.len().min(new_line.len()) {
                if old_line[i] != new_line[i] {
                    // At the root both moves were usually already scored by the
                    // candidate comparison; reuse those numbers so the two
                    // oracle calls cannot contradict each other (deviation from
                    // Queen, which re-searches with a separate cache key).
                    let w = if i == 0 && compared.contains(&old_line[0]) && compared.contains(&new_line[0]) {
                        vec![wp_of(old_line[0]), wp_of(new_line[0])]
                    } else {
                        judge.compare(ev, &p, &[old_line[i], new_line[i]])?
                    };
                    let ok = w[1] > w[0];
                    verdict = Some((ok, if ok { "new move is better at first divergence".into() } else { "new move is not better at first divergence".into() }));
                    break;
                }
                p.play_unchecked(old_line[i]);
            }
            if verdict.is_none() && new_line.len() < old_line.len() {
                // Hidden boundary: compare the truncated (mistake) move instead of
                // treating the shorter line as a clean prefix (Queen ref).
                if let Some(b) = kids[sel].boundary {
                    let i = new_line.len();
                    if b != old_line[i] && p.is_legal(b) {
                        let w = judge.compare(ev, &p, &[old_line[i], b])?;
                        let ok = w[1] > w[0];
                        verdict = Some((ok, if ok { "boundary move is better at divergence".into() } else { "new line is truncated by a worse move".into() }));
                    }
                }
            }
            let (ok, reason) = verdict.unwrap_or_else(|| {
                let ok = new_err < old_err;
                (ok, if ok { "prefix-equivalent line has a closer evaluation".into() } else { "prefix-equivalent line does not improve evaluation".into() })
            });
            if ok { Ok(reason) } else { Err((reason, recurse_into(sel))) }
        };
        match decision {
            Ok(reason) => {
                log.action = "accept".into();
                log.reason = reason.clone();
                trajectory.push(log);
                let rec = DistillRecord {
                    root_fen,
                    fen,
                    depth,
                    best_move: uci_str(selected_move),
                    pv: new_line.iter().map(|m| uci_str(*m)).collect(),
                    value: inferred,
                    engine_value: best_wp,
                    engine_best: uci_str(best),
                    policy_move: pa.candidates.first().map(|m| uci_str(*m)).unwrap_or_default(),
                    policy_pv: old_line.iter().map(|m| uci_str(*m)).collect(),
                    policy_value: pa.value,
                    reason,
                    trajectory,
                };
                return Ok(Outcome::Accepted(rec));
            }
            Err((reason, next)) => {
                log.action = "recurse".into();
                log.reason = reason;
                trajectory.push(log);
                if next.is_game_over() {
                    return Ok(Outcome::Discarded { root_fen, reason: "recursion reached a terminal position".into(), trajectory });
                }
                node = next;
            }
        }
    }
    Ok(Outcome::Discarded { root_fen, reason: format!("exceeded max_recursions={}", cfg.max_recursions), trajectory })
}

#[derive(Clone, Debug, Serialize, Default)]
pub struct BatchStats {
    pub roots: usize,
    pub accepted: usize,
    pub discarded: usize,
    pub skipped: usize,
    pub accepted_by_depth: BTreeMap<usize, usize>,
    pub reasons: BTreeMap<String, usize>,
    /// Over all non-skipped roots: policy's top move == engine best at the ROOT.
    pub root_oracle_agreement: f64,
    /// Over accepted targets: policy's own top move at the target node == engine best.
    pub target_policy_agreed_with_engine: f64,
    /// Over accepted targets: target move == engine best (oracle compression indicator).
    pub target_equals_engine_best: f64,
    /// Over accepted targets: target move == policy's own move (nothing new learned).
    pub target_equals_policy_move: f64,
    pub injected_steps: usize,
    pub seconds: f64,
}

/// Mine a batch of roots in parallel. Returns outcomes and per-batch stats.
pub fn mine_batch(
    policy: &Player,
    pool: &EvalPool,
    judge: &Judge,
    cfg: &DistillConfig,
    roots: &[Chess],
) -> Result<(Vec<Outcome>, BatchStats), EngineError> {
    let t0 = Instant::now();
    let results: Vec<Result<(Outcome, bool), EngineError>> = roots
        .par_iter()
        .map(|root| {
            let mut p = policy.checkout_pub();
            let r = pool.with(|ev| -> Result<(Outcome, bool), EngineError> {
                // Root agreement (policy top-1 vs engine best at the root).
                let agree = if root.is_game_over() {
                    false
                } else {
                    let pm = p.choose(root);
                    judge.suggestions(ev, root, 1)?.first().is_some_and(|s| s.mv == pm)
                };
                Ok((mine_root(p.as_mut(), ev, judge, cfg, root)?, agree))
            });
            policy.checkin_pub(p);
            r?
        })
        .collect();
    let mut outs = vec![];
    let mut st = BatchStats { roots: roots.len(), ..Default::default() };
    let (mut agree_root, mut counted, mut t_pol, mut t_eng, mut t_same) = (0, 0, 0, 0, 0);
    for r in results {
        let (o, agree) = r?;
        match &o {
            Outcome::Accepted(rec) => {
                st.accepted += 1;
                *st.accepted_by_depth.entry(rec.depth).or_default() += 1;
                *st.reasons.entry(format!("accept: {}", rec.reason)).or_default() += 1;
                t_pol += (rec.policy_move == rec.engine_best) as usize;
                t_eng += (rec.best_move == rec.engine_best) as usize;
                t_same += (rec.best_move == rec.policy_move) as usize;
                st.injected_steps += rec.trajectory.iter().filter(|s| s.injected_engine_move).count();
            }
            Outcome::Discarded { reason, trajectory, .. } => {
                st.discarded += 1;
                *st.reasons.entry(format!("discard: {reason}")).or_default() += 1;
                st.injected_steps += trajectory.iter().filter(|s| s.injected_engine_move).count();
            }
            Outcome::Skipped { .. } => st.skipped += 1,
        }
        if !matches!(o, Outcome::Skipped { .. }) {
            counted += 1;
            agree_root += agree as usize;
        }
        outs.push(o);
    }
    let a = st.accepted.max(1) as f64;
    st.root_oracle_agreement = agree_root as f64 / counted.max(1) as f64;
    st.target_policy_agreed_with_engine = t_pol as f64 / a;
    st.target_equals_engine_best = t_eng as f64 / a;
    st.target_equals_policy_move = t_same as f64 / a;
    st.seconds = t0.elapsed().as_secs_f64();
    Ok((outs, st))
}

/// On-policy root sampling: the current policy plays `n_games` self-play games;
/// sample non-terminal positions every `every` plies after `skip` plies.
pub fn on_policy_roots(make: &PolicyFactory, n_games: usize, max_plies: u32, skip: usize, every: usize, seed: u64) -> Vec<Chess> {
    let games: Vec<GameLine> = self_play_games(n_games, make, max_plies, seed);
    let mut rng = StdRng::seed_from_u64(seed);
    let mut out = vec![];
    for g in games {
        let ps = g.positions();
        let offset = rng.random_range(0..every.max(1));
        for (i, p) in ps.into_iter().enumerate() {
            if i >= skip && (i - skip) % every.max(1) == offset && !p.is_game_over() {
                out.push(p);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::MaterialSearch;
    use crate::policy::{GreedyMaterial, Policy};
    use std::sync::Arc;

    #[test]
    fn stand_in_policy_end_to_end_with_material_oracle() {
        let make: PolicyFactory = Arc::new(|s| Box::new(GreedyMaterial::new(s)) as Box<dyn Policy>);
        let roots = on_policy_roots(&make, 4, 120, 6, 7, 3);
        assert!(roots.len() >= 8);
        let player = Player::new("greedy", make);
        let pool = EvalPool::new(Arc::new(|| Ok(Box::new(MaterialSearch { depth: 3 }) as Box<dyn Evaluator>)));
        let judge = Judge::new(1);
        let (outs, st) = mine_batch(&player, &pool, &judge, &DistillConfig::default(), &roots[..8]).unwrap();
        assert_eq!(outs.len(), 8);
        assert_eq!(st.accepted + st.discarded + st.skipped, 8);
        for o in &outs {
            if let Outcome::Accepted(r) = o {
                let pos = crate::encode::parse_fen(&r.fen).unwrap();
                let legal = crate::engine::legal_prefix(&pos, &r.pv);
                assert_eq!(legal.len(), r.pv.len(), "target PV must be legal");
                assert_eq!(r.pv[0], r.best_move);
                assert!(r.depth <= 5);
            }
        }
        eprintln!("{}", serde_json::to_string_pretty(&st).unwrap());
    }
}
