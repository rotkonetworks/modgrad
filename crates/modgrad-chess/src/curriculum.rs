//! Verified QA curriculum generator (Queen App. A / Table 7).
//!
//! Four stages over the same 13 task types as the Queen reference
//! (`datagen/tasks/*.py`):
//!
//! | stage            | tasks |
//! |------------------|-------|
//! | `static_current` | piece_on_square, square_of_piece, piece_on_file, piece_on_rank, piece_on_diagonal, piece_count, material_count |
//! | `dynamic_current`| piece_moves, square_attackers, checking_moves, capture_moves, check_parries, is_checkmate |
//! | `static_future`  | static tasks asked about the position after a supplied 1-8 ply sequence |
//! | `dynamic_future` | dynamic tasks asked about the position after a supplied 1-8 ply sequence |
//!
//! Every item carries a structured `query` and a canonical JSON `answer` that is
//! computed from shakmaty and can be re-derived by [`verify`] from
//! `(fen, moves, task, query)` alone.
//!
//! Differences from the Queen reference: answers are canonical JSON (sorted
//! lists, absolute FEN-style piece letters and square names) rather than prose +
//! chain-of-thought + POV-token parse tags; line tasks list the occupied squares
//! rather than only per-piece counts; label/frequency balancing is simplified
//! (uniform entity choice, 50% empty squares for square tasks as in Queen).
//! Attack semantics follow Queen's `get_attackers_and_defenders`: control-based
//! (pinned pieces and kings count, pawns only diagonals); defenders are pieces of
//! the occupant's colour, everything else attacking the square is an attacker.

use crate::elo::PolicyFactory;
use crate::encode::{parse_fen, to_fen};
use crate::env::{ChessEnv, EnvConfig};
use crate::uci_str;
use rand::{Rng, SeedableRng, rngs::StdRng, seq::IndexedRandom};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use shakmaty::{Chess, Color, Move, Piece, Position, Role, Square, san::SanPlus};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Stage {
    StaticCurrent,
    DynamicCurrent,
    StaticFuture,
    DynamicFuture,
}

pub const STAGES: [Stage; 4] = [Stage::StaticCurrent, Stage::DynamicCurrent, Stage::StaticFuture, Stage::DynamicFuture];

pub const STATIC_TASKS: &[&str] =
    &["piece_on_square", "square_of_piece", "piece_on_file", "piece_on_rank", "piece_on_diagonal", "piece_count", "material_count"];
pub const DYNAMIC_TASKS: &[&str] =
    &["piece_moves", "square_attackers", "checking_moves", "capture_moves", "check_parries", "is_checkmate"];

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct QaItem {
    pub id: u64,
    pub stage: Stage,
    pub task: String,
    /// Presented position.
    pub fen: String,
    /// Future stages: UCI moves to apply to `fen` before answering (else empty).
    pub moves: Vec<String>,
    pub moves_san: Vec<String>,
    pub question: String,
    /// Structured query parameters (e.g. `{"square": "e4"}`).
    pub query: Value,
    /// Canonical machine-checkable answer.
    pub answer: Value,
    pub answer_type: String,
}

// --------------------------------------------------------------------------
// Board facts

fn sq_name(s: Square) -> String {
    s.to_string()
}

fn piece_char(p: Piece) -> char {
    p.char()
}

fn parse_piece(c: char) -> Option<Piece> {
    let role = Role::from_char(c)?;
    Some(Piece { color: Color::from_white(c.is_ascii_uppercase()), role })
}

fn sorted_ucis(ms: impl IntoIterator<Item = Move>) -> Vec<String> {
    let mut v: Vec<String> = ms.into_iter().map(uci_str).collect();
    v.sort();
    v
}

fn piece_sq(pos: &Chess, s: Square) -> String {
    format!("{}{}", piece_char(pos.board().piece_at(s).unwrap()), s)
}

/// The 26 diagonals with >= 2 squares, as bottom-to-top square lists:
/// 13 up-right (a/b..-file starts) then 13 up-left.
pub fn diagonals() -> Vec<Vec<Square>> {
    let mut out = vec![];
    for (df, starts) in [(1i32, true), (-1i32, false)] {
        let _ = starts;
        // Bottom-most square of each diagonal: rank 1 squares, plus edge-file squares above rank 1.
        let mut origins: Vec<(i32, i32)> = (0..8).map(|f| (f, 0)).collect();
        let edge = if df == 1 { 0 } else { 7 };
        origins.extend((1..8).map(|r| (edge, r)));
        for (f0, r0) in origins {
            let mut line = vec![];
            let (mut f, mut r) = (f0, r0);
            while (0..8).contains(&f) && (0..8).contains(&r) {
                line.push(Square::new((r * 8 + f) as u32));
                f += df;
                r += 1;
            }
            if line.len() >= 2 {
                out.push(line);
            }
        }
    }
    out
}

fn diagonal_id(line: &[Square]) -> String {
    format!("{}-{}", line[0], line[line.len() - 1])
}

fn line_contents(pos: &Chess, line: &[Square]) -> Value {
    json!(line.iter().filter(|s| pos.board().piece_at(**s).is_some()).map(|s| piece_sq(pos, *s)).collect::<Vec<_>>())
}

fn material(pos: &Chess, c: Color) -> u32 {
    let m = pos.board().material_side(c);
    m.pawn as u32 + 3 * m.knight as u32 + 3 * m.bishop as u32 + 5 * m.rook as u32 + 9 * m.queen as u32
}

/// Control-based attackers/defenders of a square (Queen semantics).
fn attackers_defenders(pos: &Chess, s: Square) -> (Vec<String>, Vec<String>) {
    let b = pos.board();
    let occ = b.piece_at(s);
    let (mut att, mut def) = (vec![], vec![]);
    for c in [Color::White, Color::Black] {
        for a in b.attacks_to(s, c, b.occupied()) {
            let ps = piece_sq(pos, a);
            if occ.is_some_and(|o| o.color == c) {
                def.push(ps);
            } else {
                att.push(ps);
            }
        }
    }
    att.sort();
    def.sort();
    (att, def)
}

/// Compute the canonical answer for `task` on `pos` with `query`.
pub fn answer(task: &str, pos: &Chess, query: &Value) -> Result<Value, String> {
    let qsq = || -> Result<Square, String> {
        query["square"].as_str().ok_or("missing square")?.parse::<Square>().map_err(|e| e.to_string())
    };
    let qpiece = || -> Result<Piece, String> {
        query["piece"].as_str().and_then(|s| s.chars().next()).and_then(parse_piece).ok_or_else(|| "bad piece".to_string())
    };
    let b = pos.board();
    Ok(match task {
        "piece_on_square" => {
            json!(b.piece_at(qsq()?).map(|p| piece_char(p).to_string()).unwrap_or_else(|| "empty".into()))
        }
        "square_of_piece" => {
            let mut v: Vec<String> = b.by_piece(qpiece()?).into_iter().map(sq_name).collect();
            v.sort();
            json!(v)
        }
        "piece_on_file" => {
            let f = query["file"].as_str().and_then(|s| s.chars().next()).ok_or("missing file")?;
            let fi = (f as u8).wrapping_sub(b'a') as u32;
            if fi >= 8 {
                return Err("bad file".into());
            }
            let line: Vec<Square> = (0..8).map(|r| Square::new(r * 8 + fi)).collect();
            line_contents(pos, &line)
        }
        "piece_on_rank" => {
            let r = query["rank"].as_str().and_then(|s| s.chars().next()).ok_or("missing rank")?;
            let ri = (r as u8).wrapping_sub(b'1') as u32;
            if ri >= 8 {
                return Err("bad rank".into());
            }
            let line: Vec<Square> = (0..8).map(|f| Square::new(ri * 8 + f)).collect();
            line_contents(pos, &line)
        }
        "piece_on_diagonal" => {
            let id = query["diagonal"].as_str().ok_or("missing diagonal")?;
            let d = diagonals().into_iter().find(|l| diagonal_id(l) == id).ok_or("unknown diagonal")?;
            line_contents(pos, &d)
        }
        "piece_count" => json!(b.by_piece(qpiece()?).count()),
        "material_count" => json!({"white": material(pos, Color::White), "black": material(pos, Color::Black)}),
        "piece_moves" => {
            let s = qsq()?;
            json!(sorted_ucis(pos.legal_moves().into_iter().filter(|m| m.from() == Some(s))))
        }
        "square_attackers" => {
            let s = qsq()?;
            let (att, def) = attackers_defenders(pos, s);
            json!({"occupant": b.piece_at(s).map(|p| piece_char(p).to_string()), "attackers": att, "defenders": def})
        }
        "checking_moves" => json!(sorted_ucis(pos.legal_moves().into_iter().filter(|m| {
            let mut c = pos.clone();
            c.play_unchecked(*m);
            c.is_check()
        }))),
        "capture_moves" => json!(sorted_ucis(pos.legal_moves().into_iter().filter(|m| m.is_capture()))),
        "check_parries" => {
            if !pos.is_check() {
                return Err("check_parries requires a position in check".into());
            }
            json!(sorted_ucis(pos.legal_moves()))
        }
        "is_checkmate" => json!(pos.is_checkmate()),
        _ => return Err(format!("unknown task {task}")),
    })
}

fn answer_type(task: &str) -> &'static str {
    match task {
        "piece_on_square" => "piece_or_empty",
        "square_of_piece" => "square_list",
        "piece_on_file" | "piece_on_rank" | "piece_on_diagonal" => "piece_square_list",
        "piece_count" => "int",
        "material_count" => "material_by_color",
        "piece_moves" | "checking_moves" | "capture_moves" | "check_parries" => "uci_move_list",
        "square_attackers" => "attackers_defenders",
        "is_checkmate" => "bool",
        _ => "unknown",
    }
}

fn piece_name(p: Piece) -> String {
    let c = if p.color == Color::White { "white" } else { "black" };
    let r = match p.role {
        Role::Pawn => "pawn",
        Role::Knight => "knight",
        Role::Bishop => "bishop",
        Role::Rook => "rook",
        Role::Queen => "queen",
        Role::King => "king",
    };
    format!("{c} {r}")
}

fn render_question(task: &str, q: &Value) -> String {
    let piece = || q["piece"].as_str().and_then(|s| s.chars().next()).and_then(parse_piece).map(piece_name).unwrap_or_default();
    let s = |k: &str| q[k].as_str().unwrap_or("").to_string();
    match task {
        "piece_on_square" => format!("What is on {}?", s("square")),
        "square_of_piece" => format!("On which squares is there a {}?", piece()),
        "piece_on_file" => format!("Which pieces are on the {}-file, from rank 1 to rank 8?", s("file")),
        "piece_on_rank" => format!("Which pieces are on rank {}, from the a-file to the h-file?", s("rank")),
        "piece_on_diagonal" => format!("Which pieces are on the {} diagonal?", s("diagonal")),
        "piece_count" => format!("How many {}s are on the board?", piece()),
        "material_count" => "What is each side's material in points (P=1, N=3, B=3, R=5, Q=9)?".into(),
        "piece_moves" => format!("List all legal moves of the piece on {}.", s("square")),
        "square_attackers" => format!("Which pieces attack or defend {} (or the piece on it)?", s("square")),
        "checking_moves" => "List all legal moves for the side to move that give check.".into(),
        "capture_moves" => "List all legal captures for the side to move.".into(),
        "check_parries" => "The side to move is in check. List every legal way out of check.".into(),
        "is_checkmate" => "Is the side to move checkmated?".into(),
        _ => task.into(),
    }
}

/// Sample a query for `task` on `pos` (the position the answer is about).
/// Returns None if the task does not apply (e.g. no own piece with a square query).
fn sample_query(task: &str, pos: &Chess, rng: &mut StdRng) -> Option<Value> {
    let b = pos.board();
    let any_piece = |rng: &mut StdRng| {
        let roles = [Role::Pawn, Role::Knight, Role::Bishop, Role::Rook, Role::Queen, Role::King];
        let p = Piece { color: if rng.random_bool(0.5) { Color::White } else { Color::Black }, role: *roles.choose(rng).unwrap() };
        piece_char(p).to_string()
    };
    let square_half_empty = |rng: &mut StdRng| {
        let occ: Vec<Square> = b.occupied().into_iter().collect();
        let empty: Vec<Square> = (!b.occupied()).into_iter().collect();
        let s = if (rng.random_bool(0.5) && !empty.is_empty()) || occ.is_empty() { *empty.choose(rng).unwrap() } else { *occ.choose(rng).unwrap() };
        sq_name(s)
    };
    Some(match task {
        "piece_on_square" | "square_attackers" => json!({"square": square_half_empty(rng)}),
        "square_of_piece" | "piece_count" => {
            // Bias toward pieces that exist (2/3), so answers are not mostly empty.
            if rng.random_bool(0.67) {
                let ps: Vec<Piece> = b.clone().into_iter().map(|x| x.1).collect();
                json!({"piece": piece_char(*ps.choose(rng)?).to_string()})
            } else {
                json!({"piece": any_piece(rng)})
            }
        }
        "piece_on_file" => json!({"file": ((b'a' + rng.random_range(0..8)) as char).to_string()}),
        "piece_on_rank" => json!({"rank": ((b'1' + rng.random_range(0..8)) as char).to_string()}),
        "piece_on_diagonal" => json!({"diagonal": diagonal_id(diagonals().choose(rng).unwrap())}),
        "piece_moves" => {
            let own: Vec<Square> = b.by_color(pos.turn()).into_iter().collect();
            json!({"square": sq_name(*own.choose(rng)?)})
        }
        "check_parries" => {
            if !pos.is_check() {
                return None;
            }
            json!({})
        }
        "material_count" | "checking_moves" | "capture_moves" | "is_checkmate" => json!({}),
        _ => return None,
    })
}

// --------------------------------------------------------------------------
// Position sources

/// A played game: start position + moves.
#[derive(Clone, Debug)]
pub struct GameLine {
    pub start: Chess,
    pub moves: Vec<Move>,
}

impl GameLine {
    pub fn positions(&self) -> Vec<Chess> {
        let mut p = self.start.clone();
        let mut out = vec![p.clone()];
        for &m in &self.moves {
            p.play_unchecked(m);
            out.push(p.clone());
        }
        out
    }
}

/// Self-play `n` games with a policy factory (seeded per game), in parallel.
pub fn self_play_games(n: usize, make: &PolicyFactory, max_plies: u32, seed: u64) -> Vec<GameLine> {
    (0..n)
        .into_par_iter()
        .map(|i| {
            let mut w = make(seed.wrapping_mul(1_000_003).wrapping_add(2 * i as u64));
            let mut bl = make(seed.wrapping_mul(1_000_003).wrapping_add(2 * i as u64 + 1));
            let mut env = ChessEnv::new(EnvConfig { pov: true, max_plies });
            loop {
                let pos = env.position().clone();
                let m = if pos.turn().is_white() { w.choose(&pos) } else { bl.choose(&pos) };
                if env.step_move(m).done {
                    break;
                }
            }
            GameLine { start: Chess::default(), moves: env.history().to_vec() }
        })
        .collect()
}

/// Indexed positions for sampling. Check-specific tasks draw from in-check
/// positions; `is_checkmate` uses Queen's intended mix (30% mates, 20% near-mate
/// checks, 10% random checks, 20% stalemates, 20% random positions), falling
/// back to random positions when a bucket is empty.
pub struct PositionPool {
    pub games: Vec<GameLine>,
    /// (game, ply) of every position.
    all: Vec<(usize, usize)>,
    checks: Vec<(usize, usize)>,
    /// Constructed terminal positions (found by probing legal moves).
    mates: Vec<Chess>,
    near_mate_checks: Vec<Chess>,
    stalemates: Vec<Chess>,
    /// Games that ended in checkmate.
    mated_games: Vec<usize>,
    cache: Vec<Vec<Chess>>,
}

impl PositionPool {
    pub fn new(games: Vec<GameLine>) -> Self {
        let cache: Vec<Vec<Chess>> = games.par_iter().map(|g| g.positions()).collect();
        let mut all = vec![];
        let mut checks = vec![];
        for (gi, ps) in cache.iter().enumerate() {
            for (pi, p) in ps.iter().enumerate() {
                all.push((gi, pi));
                if p.is_check() && !p.is_checkmate() {
                    checks.push((gi, pi));
                }
            }
        }
        // Probe for mates / stalemates reachable in one move (and the check that preceded them).
        let probes: Vec<(Vec<Chess>, Vec<Chess>, Vec<Chess>)> = cache
            .par_iter()
            .map(|ps| {
                let (mut m, mut nm, mut st) = (vec![], vec![], vec![]);
                for p in ps.iter() {
                    for mv in p.legal_moves() {
                        let mut c = p.clone();
                        c.play_unchecked(mv);
                        if c.is_checkmate() {
                            m.push(c);
                        } else if c.is_stalemate() {
                            st.push(c);
                        } else if c.is_check() && c.legal_moves().len() <= 2 {
                            nm.push(c);
                        }
                    }
                }
                (m, nm, st)
            })
            .collect();
        let (mut mates, mut near, mut stale) = (vec![], vec![], vec![]);
        for (m, n, s) in probes {
            mates.extend(m);
            near.extend(n);
            stale.extend(s);
        }
        let mated_games = (0..games.len()).filter(|&g| cache[g].last().unwrap().is_checkmate()).collect();
        PositionPool { games, all, checks, mates, near_mate_checks: near, stalemates: stale, mated_games, cache }
    }

    pub fn stats(&self) -> Value {
        json!({"games": self.games.len(), "positions": self.all.len(), "in_check": self.checks.len(),
               "mates": self.mates.len(), "near_mate_checks": self.near_mate_checks.len(), "stalemates": self.stalemates.len()})
    }

    fn at(&self, (g, p): (usize, usize)) -> &Chess {
        &self.cache[g][p]
    }

    /// A current-stage position suited to `task`.
    fn current_position(&self, task: &str, rng: &mut StdRng) -> Option<Chess> {
        match task {
            "check_parries" => self.checks.choose(rng).map(|&i| self.at(i).clone()),
            "is_checkmate" => {
                let x: f64 = rng.random();
                let pick = if x < 0.3 {
                    self.mates.choose(rng)
                } else if x < 0.5 {
                    self.near_mate_checks.choose(rng)
                } else if x < 0.6 {
                    self.checks.choose(rng).map(|&i| self.at(i))
                } else if x < 0.8 {
                    self.stalemates.choose(rng)
                } else {
                    None
                };
                Some(pick.cloned().unwrap_or_else(|| self.at(*self.all.choose(rng).unwrap()).clone()))
            }
            _ => {
                // Avoid terminal positions for tasks that query moves.
                for _ in 0..20 {
                    let p = self.at(*self.all.choose(rng)?);
                    if !p.is_game_over() || STATIC_TASKS.contains(&task) {
                        return Some(p.clone());
                    }
                }
                None
            }
        }
    }

    /// A future-stage (start, moves) pair: a game window of k in 1..=8 plies
    /// whose end position suits `task`.
    fn future_window(&self, task: &str, rng: &mut StdRng) -> Option<(Chess, Vec<Move>)> {
        let targets: &[(usize, usize)] = match task {
            "check_parries" => &self.checks,
            _ => &self.all,
        };
        for _ in 0..50 {
            let (g, end) = if task == "is_checkmate" && rng.random_bool(0.5) {
                // Game-ending mates when available.

                match self.mated_games.choose(rng) {
                    Some(&g) => (g, self.cache[g].len() - 1),
                    None => *targets.choose(rng)?,
                }
            } else {
                *targets.choose(rng)?
            };
            if end == 0 {
                continue;
            }
            let k = rng.random_range(1..=8usize.min(end));
            let endpos = &self.cache[g][end];
            if DYNAMIC_TASKS.contains(&task) && task != "is_checkmate" && endpos.is_game_over() {
                continue;
            }
            return Some((self.cache[g][end - k].clone(), self.games[g].moves[end - k..end].to_vec()));
        }
        None
    }
}

// --------------------------------------------------------------------------
// Generation + verification

fn make_item(id: u64, stage: Stage, task: &str, start: &Chess, moves: &[Move], rng: &mut StdRng) -> Option<QaItem> {
    let mut end = start.clone();
    let mut sans = vec![];
    for &m in moves {
        sans.push(SanPlus::from_move_and_play_unchecked(&mut end, m).to_string());
    }
    let query = sample_query(task, &end, rng)?;
    let ans = answer(task, &end, &query).ok()?;
    let base_q = render_question(task, &query);
    let question = if moves.is_empty() { base_q } else { format!("After the moves {}: {}", sans.join(" "), base_q) };
    Some(QaItem {
        id,
        stage,
        task: task.to_string(),
        fen: to_fen(start),
        moves: moves.iter().map(|m| uci_str(*m)).collect(),
        moves_san: sans,
        question,
        query,
        answer: ans,
        answer_type: answer_type(task).to_string(),
    })
}

/// Generate `n` items, split evenly over the 4 stages and round-robin over
/// each stage's tasks. Deterministic for a given pool and seed.
pub fn generate(pool: &PositionPool, n: usize, seed: u64) -> Vec<QaItem> {
    (0..n as u64)
        .into_par_iter()
        .filter_map(|i| {
            let mut rng = StdRng::seed_from_u64(seed ^ i.wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let stage = STAGES[(i % 4) as usize];
            let tasks = match stage {
                Stage::StaticCurrent | Stage::StaticFuture => STATIC_TASKS,
                _ => DYNAMIC_TASKS,
            };
            let task = tasks[((i / 4) as usize) % tasks.len()];
            for _ in 0..10 {
                let item = match stage {
                    Stage::StaticCurrent | Stage::DynamicCurrent => {
                        let p = pool.current_position(task, &mut rng)?;
                        make_item(i, stage, task, &p, &[], &mut rng)
                    }
                    _ => {
                        let (s, ms) = pool.future_window(task, &mut rng)?;
                        make_item(i, stage, task, &s, &ms, &mut rng)
                    }
                };
                if item.is_some() {
                    return item;
                }
            }
            None
        })
        .collect()
}

/// Re-derive the answer from `(fen, moves, task, query)` and compare.
pub fn verify(item: &QaItem) -> Result<bool, String> {
    let mut pos = parse_fen(&item.fen)?;
    for u in &item.moves {
        let m = crate::parse_uci(&pos, u).ok_or_else(|| format!("illegal move {u}"))?;
        pos.play_unchecked(m);
    }
    Ok(answer(&item.task, &pos, &item.query)? == item.answer)
}

/// Grade a predicted answer (exact match on canonical JSON; lists compared as sets).
pub fn grade(item: &QaItem, predicted: &Value) -> bool {
    fn norm(v: &Value) -> Value {
        match v {
            Value::Array(a) => {
                let mut s: Vec<String> = a.iter().map(|x| norm(x).to_string()).collect();
                s.sort();
                json!(s)
            }
            Value::Object(o) => Value::Object(o.iter().map(|(k, v)| (k.clone(), norm(v))).collect()),
            x => x.clone(),
        }
    }
    norm(&item.answer) == norm(predicted)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policy::{GreedyMaterial, Policy, RandomPolicy};
    use std::sync::Arc;

    fn pool() -> PositionPool {
        let rnd: PolicyFactory = Arc::new(|s| Box::new(RandomPolicy::new(s)) as Box<dyn Policy>);
        let grd: PolicyFactory = Arc::new(|s| Box::new(GreedyMaterial::new(s)) as Box<dyn Policy>);
        let mut g = self_play_games(10, &rnd, 200, 1);
        g.extend(self_play_games(10, &grd, 200, 2));
        PositionPool::new(g)
    }

    #[test]
    fn diagonals_count() {
        let d = diagonals();
        assert_eq!(d.len(), 26);
        assert!(d.iter().any(|l| diagonal_id(l) == "a1-h8"));
        assert!(d.iter().any(|l| diagonal_id(l) == "h1-a8"));
    }

    #[test]
    fn known_answers_startpos() {
        let p = Chess::default();
        assert_eq!(answer("piece_on_square", &p, &json!({"square":"e1"})).unwrap(), json!("K"));
        assert_eq!(answer("square_of_piece", &p, &json!({"piece":"n"})).unwrap(), json!(["b8", "g8"]));
        assert_eq!(answer("piece_count", &p, &json!({"piece":"P"})).unwrap(), json!(8));
        assert_eq!(answer("material_count", &p, &json!({})).unwrap(), json!({"white":39,"black":39}));
        assert_eq!(answer("piece_moves", &p, &json!({"square":"g1"})).unwrap(), json!(["g1f3", "g1h3"]));
        assert_eq!(answer("piece_on_file", &p, &json!({"file":"e"})).unwrap(), json!(["Ke1", "Pe2", "pe7", "ke8"]));
        // f3 attacked by white Ng1, Pe2, Pg2; empty square -> no defenders.
        let a = answer("square_attackers", &p, &json!({"square":"f3"})).unwrap();
        assert_eq!(a["attackers"], json!(["Ng1", "Pe2", "Pg2"]));
        assert_eq!(a["defenders"], json!([]));
        // e2 pawn defended by K, Q, B, N.
        let a = answer("square_attackers", &p, &json!({"square":"e2"})).unwrap();
        assert_eq!(a["defenders"], json!(["Bf1", "Ke1", "Ng1", "Qd1"]));
        assert_eq!(answer("capture_moves", &p, &json!({})).unwrap(), json!([]));
        assert!(answer("check_parries", &p, &json!({})).is_err());
        let fm = parse_fen("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3").unwrap();
        assert_eq!(answer("is_checkmate", &fm, &json!({})).unwrap(), json!(true));
    }

    #[test]
    fn generated_items_verify_and_cover_tasks() {
        let pool = pool();
        let items = generate(&pool, 400, 9);
        assert!(items.len() >= 380, "only {} items", items.len());
        let mut tasks = std::collections::HashSet::new();
        for it in &items {
            assert!(verify(it).unwrap(), "{it:?}");
            assert!(grade(it, &it.answer));
            tasks.insert((it.stage, it.task.clone()));
            if matches!(it.stage, Stage::StaticFuture | Stage::DynamicFuture) {
                assert!((1..=8).contains(&it.moves.len()));
            } else {
                assert!(it.moves.is_empty());
            }
            // JSONL round trip.
            let s = serde_json::to_string(it).unwrap();
            let back: QaItem = serde_json::from_str(&s).unwrap();
            assert_eq!(&back, it);
        }
        assert!(tasks.len() >= 24, "covered {} (stage, task) pairs", tasks.len());
        // Tampered answers fail verification.
        let mut bad = items[0].clone();
        bad.answer = json!("nonsense");
        assert!(!verify(&bad).unwrap());
    }

    /// Independent cross-check of the move-list tasks against brute force.
    #[test]
    fn cross_check_move_tasks() {
        let pool = pool();
        let mut rng = StdRng::seed_from_u64(4);
        for _ in 0..200 {
            let p = pool.current_position("capture_moves", &mut rng).unwrap();
            let all = p.legal_moves().len();
            let per_piece: usize = p
                .board()
                .by_color(p.turn())
                .into_iter()
                .map(|s| answer("piece_moves", &p, &json!({"square": s.to_string()})).unwrap().as_array().unwrap().len())
                .sum();
            assert_eq!(per_piece, all);
            // Captures: target occupied by opponent, or en passant.
            let caps = answer("capture_moves", &p, &json!({})).unwrap();
            let brute = p.legal_moves().into_iter().filter(|m| p.board().color_at(m.to()) == Some(!p.turn()) || m.is_en_passant()).count();
            assert_eq!(caps.as_array().unwrap().len(), brute);
        }
    }
}
