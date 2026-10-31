//! `chess_game`: a whole game against a scripted opponent, one `Choice` per
//! move of the domain's side.
//!
//! Every state where the domain's side is to move asks one `Choice` (id
//! [`MOVE_QUESTION`], space [`MOVE_SPACE`]) whose options are exactly the
//! legal moves: class = the POV vocabulary index, key = UCI, text = SAN,
//! sorted by class. A state with no legal move, or any other finished state,
//! asks nothing.
//!
//! Invariants:
//!
//! * The state is a pure function of the case and the answers: the opponent
//!   moves inside `transition` (and in `initial`, when it opens) with a policy
//!   built from `case.seed ^ ply.wrapping_mul(0x9E3779B97F4A7C15)` on every
//!   call, so replay is exact. `ply` is the number of plies played before the
//!   opponent's move.
//! * After `initial` and after every `transition`, the game is over or it is
//!   the domain's side to move.
//! * `state.moves` are UCI moves from `case.start_fen`; `state.fen` is the
//!   position they lead to; `state.ply == state.moves.len()`.
//! * Terminal checks, in order: checkmate, stalemate, insufficient material,
//!   fifty-move rule (halfmove clock >= 100), threefold repetition (all three
//!   are `"draw"`), then `ply >= max_plies` (`"max_plies"`).

use crate::episode::{
    Answer, Answers, Decider, Domain, Ending, EpisodeError, Opt, Outcome, Question, Questions, Space, TokenDomain,
    TokenSpec, TokenView,
};
use crate::{hash_seq, split_of, Split};
use modgrad_chess::encode::{encode, parse_fen, to_fen};
use modgrad_chess::policy::{GreedyMaterial, Policy, RandomPolicy};
use modgrad_chess::shakmaty::{
    san::SanPlus, zobrist::Zobrist64, Chess, Color, EnPassantMode, Position,
};
use modgrad_chess::{parse_uci, uci_str, vocab};
use rand::{Rng, RngCore};
use serde::{Deserialize, Serialize};
use serde_json::json;

/// The move space: the 1858-entry POV vocabulary.
pub const MOVE_SPACE: Space = Space { name: "chess_move", n: vocab::VOCAB_SIZE as u32 };
/// The id of the one question asked per move.
pub const MOVE_QUESTION: &str = "move";
/// Plies after which an unfinished game is cut, unless a [`ChessGame`] says otherwise.
pub const DEFAULT_MAX_PLIES: u32 = 200;
/// The most random plies [`ChessGame::sample`] plays before the game starts.
pub const MAX_OPENING_PLIES: usize = 4;

const SEED_MIX: u64 = 0x9E37_79B9_7F4A_7C15;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChessGameCase {
    pub start_fen: String,
    /// The side the deciders play: `"white"` or `"black"`.
    pub side: String,
    /// The scripted opponent: `"random"` or `"greedy"`.
    pub opponent: String,
    pub seed: u64,
    /// Total plies, counted from `start_fen`, after which the game is cut.
    pub max_plies: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChessGameState {
    pub fen: String,
    /// UCI moves from `start_fen`, both sides.
    pub moves: Vec<String>,
    /// `"playing"`, `"checkmate"`, `"stalemate"`, `"draw"` or `"max_plies"`.
    pub status: String,
    pub ply: u32,
}

/// What a decider reads. `tokens` (69, POV-encoded) is what the brain reads;
/// `fen` lets a policy decider see the board.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChessView {
    pub tokens: Vec<u32>,
    pub fen: String,
}

impl TokenView for ChessView {
    fn tokens(&self) -> &[u32] {
        &self.tokens
    }
}

/// The game domain. `max_plies` is the cut that [`Domain::sample`] gives its cases.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChessGame {
    pub max_plies: u32,
}

impl Default for ChessGame {
    fn default() -> Self {
        Self { max_plies: DEFAULT_MAX_PLIES }
    }
}

impl ChessGame {
    pub fn new(max_plies: u32) -> Self {
        Self { max_plies }
    }
}

/// The scripted opponent (or baseline decider) named `name`: `"random"` or
/// `"greedy"`, seeded with `seed`.
pub fn baseline_policy(name: &str, seed: u64) -> Option<Box<dyn Policy>> {
    match name {
        "random" => Some(Box::new(RandomPolicy::new(seed))),
        "greedy" => Some(Box::new(GreedyMaterial::new(seed))),
        _ => None,
    }
}

/// Names [`baseline_policy`] accepts.
pub const BASELINES: &[&str] = &["random", "greedy"];

fn side_color(side: &str) -> Option<Color> {
    match side {
        "white" => Some(Color::White),
        "black" => Some(Color::Black),
        _ => None,
    }
}

/// The game so far: the position, how often it has occurred (this time
/// included) and why the game ended, if it did.
struct Replayed {
    pos: Chess,
    seen: usize,
    status: &'static str,
    reason: &'static str,
}

fn replay_moves(case: &ChessGameCase, moves: &[String]) -> Result<Replayed, String> {
    let mut pos = parse_fen(&case.start_fen)?;
    let hash = |p: &Chess| p.zobrist_hash::<Zobrist64>(EnPassantMode::Legal);
    let mut hashes = vec![hash(&pos)];
    for u in moves {
        let m = parse_uci(&pos, u).ok_or_else(|| format!("illegal move {u}"))?;
        pos.play_unchecked(m);
        hashes.push(hash(&pos));
    }
    let seen = hashes.iter().filter(|h| **h == *hashes.last().unwrap()).count();
    let (status, reason) = if pos.is_checkmate() {
        ("checkmate", "checkmate")
    } else if pos.is_stalemate() {
        ("stalemate", "stalemate")
    } else if pos.is_insufficient_material() {
        ("draw", "insufficient_material")
    } else if pos.halfmoves() >= 100 {
        ("draw", "fifty_move")
    } else if seen >= 3 {
        ("draw", "threefold")
    } else if moves.len() as u32 >= case.max_plies {
        ("max_plies", "max_plies")
    } else {
        ("playing", "playing")
    };
    Ok(Replayed { pos, seen, status, reason })
}

fn state_of(case: &ChessGameCase, moves: Vec<String>) -> Result<(ChessGameState, Replayed), String> {
    let r = replay_moves(case, &moves)?;
    let state = ChessGameState {
        fen: to_fen(&r.pos),
        ply: moves.len() as u32,
        moves,
        status: r.status.to_string(),
    };
    Ok((state, r))
}

/// Play the opponent's moves until the game is over or the domain's side is
/// to move (at most one move, but the loop states the invariant).
fn settle(case: &ChessGameCase, mut moves: Vec<String>) -> Result<ChessGameState, String> {
    let me = side_color(&case.side).ok_or_else(|| format!("side {:?}", case.side))?;
    loop {
        let (state, r) = state_of(case, moves)?;
        if state.status != "playing" || r.pos.turn() == me {
            return Ok(state);
        }
        let seed = case.seed ^ (state.ply as u64).wrapping_mul(SEED_MIX);
        let mut opp = baseline_policy(&case.opponent, seed).ok_or_else(|| format!("opponent {:?}", case.opponent))?;
        let m = opp.choose(&r.pos);
        moves = state.moves;
        moves.push(uci_str(m));
    }
}

/// The legal moves of `pos` as options, sorted by class.
pub fn legal_options(pos: &Chess) -> Vec<Opt> {
    let mut v: Vec<(u16, Opt)> = vocab::legal_indexed(pos)
        .into_iter()
        .map(|(c, m)| {
            let text = SanPlus::from_move(pos.clone(), m).to_string();
            (c, Opt { key: uci_str(m), text, class: c as u32 })
        })
        .collect();
    v.sort_by_key(|(c, _)| *c);
    v.into_iter().map(|(_, o)| o).collect()
}

impl Domain for ChessGame {
    type Case = ChessGameCase;
    type State = ChessGameState;
    type View = ChessView;

    fn name(&self) -> &'static str {
        "chess_game"
    }
    fn version(&self) -> &'static str {
        "chess_game-1"
    }
    fn spaces(&self) -> Vec<Space> {
        vec![MOVE_SPACE]
    }

    /// The standard start after 0..=[`MAX_OPENING_PLIES`] random plies, a
    /// random side and opponent, and a fresh seed; redrawn until the case's
    /// key falls in `split`.
    fn sample(&self, rng: &mut dyn RngCore, split: Split) -> ChessGameCase {
        for _ in 0..100_000 {
            let mut pos = Chess::default();
            for _ in 0..rng.random_range(0..=MAX_OPENING_PLIES) {
                let ms = pos.legal_moves();
                pos.play_unchecked(ms[rng.random_range(0..ms.len())]);
            }
            let case = ChessGameCase {
                start_fen: to_fen(&pos),
                side: if rng.random_bool(0.5) { "white" } else { "black" }.into(),
                opponent: BASELINES[rng.random_range(0..BASELINES.len())].into(),
                seed: rng.next_u64(),
                max_plies: self.max_plies,
            };
            if split_of(self.key(&case)) == split {
                return case;
            }
        }
        unreachable!("no case fell in the requested split");
    }

    fn key(&self, c: &ChessGameCase) -> u64 {
        let tag = |s: &str| s.bytes().map(|b| b as u64).chain([0xFF]).collect::<Vec<_>>();
        let words = tag(&c.start_fen).into_iter().chain(tag(&c.side)).chain(tag(&c.opponent)).chain([c.seed]);
        hash_seq(0xC4E5_5647, words)
    }

    /// Panics if the case does not parse (a bad FEN, side or opponent); cases
    /// come from `sample` or a trace of this domain.
    fn initial(&self, case: &ChessGameCase) -> ChessGameState {
        settle(case, Vec::new()).unwrap_or_else(|e| panic!("chess_game: invalid case: {e}"))
    }

    fn questions(&self, case: &ChessGameCase, s: &ChessGameState) -> Questions {
        if s.status != "playing" {
            return Vec::new();
        }
        let (Ok(pos), Some(me)) = (parse_fen(&s.fen), side_color(&case.side)) else { return Vec::new() };
        if pos.turn() != me {
            return Vec::new();
        }
        let options = legal_options(&pos);
        if options.is_empty() {
            return Vec::new();
        }
        vec![(
            MOVE_QUESTION.into(),
            Question::Choice { prompt: format!("Your move as {}.", case.side), space: MOVE_SPACE, options },
        )]
    }

    fn transition(&self, case: &ChessGameCase, s: &ChessGameState, a: &Answers) -> Result<ChessGameState, EpisodeError> {
        let qs = self.questions(case, s);
        let (Some((_, Question::Choice { options, .. })), Some((_, Answer::Choice { pick, .. }))) = (qs.first(), a.first())
        else {
            return Err(EpisodeError::Domain("expected one Choice answer to a move".into()));
        };
        let mut moves = s.moves.clone();
        moves.push(options[*pick].key.clone());
        settle(case, moves).map_err(EpisodeError::Domain)
    }

    fn view(&self, case: &ChessGameCase, s: &ChessGameState) -> ChessView {
        let r = replay_moves(case, &s.moves).expect("a state's moves replay");
        ChessView { tokens: encode(&r.pos, (r.seen - 1).min(2) as u8, true).to_tokens(), fen: s.fen.clone() }
    }

    /// 1.0 win, 0.5 draw or unfinished, 0.0 loss for the domain's side; facts
    /// `{result, reason, plies, fen}` with `result` one of `win`, `draw`,
    /// `loss`, `unfinished`.
    fn outcome(&self, case: &ChessGameCase, s: &ChessGameState, _ended: Ending) -> Outcome {
        let me = side_color(&case.side);
        let (reason, pos) = match replay_moves(case, &s.moves) {
            Ok(r) => (r.reason, Some(r.pos)),
            Err(_) => ("unfinished", None),
        };
        let (result, score) = match (s.status.as_str(), &pos) {
            ("checkmate", Some(p)) => {
                if Some(p.turn()) == me { ("loss", 0.0) } else { ("win", 1.0) }
            }
            ("stalemate" | "draw", _) => ("draw", 0.5),
            _ => ("unfinished", 0.5),
        };
        let reason = if result == "unfinished" { "unfinished" } else { reason };
        Outcome { score, facts: json!({ "result": result, "reason": reason, "plies": s.ply, "fen": s.fen }) }
    }
}

impl TokenDomain for ChessGame {
    fn token_spec(&self, space: &str) -> Option<TokenSpec> {
        (space == MOVE_SPACE.name).then_some(TokenSpec {
            space: MOVE_SPACE,
            vocab: modgrad_chess::encode::TOKEN_VOCAB as usize,
            seq_len: modgrad_chess::encode::NUM_TOKENS,
        })
    }
}

/// A one-hot Choice answer.
pub fn one_hot_choice(pick: usize, n: usize) -> Answer {
    let mut probs = vec![0.0; n];
    probs[pick] = 1.0;
    Answer::Choice { pick, probs }
}

/// Answers a `chess_move` Choice with a [`Policy`]'s move.
pub struct PolicyDecider {
    policy: Box<dyn Policy>,
}

impl PolicyDecider {
    pub fn new(policy: Box<dyn Policy>) -> Self {
        Self { policy }
    }
}

impl Decider<ChessView> for PolicyDecider {
    fn name(&self) -> String {
        format!("policy:{}", self.policy.name())
    }
    fn decide(&mut self, view: &ChessView, q: &Questions) -> Result<Answers, EpisodeError> {
        let derr = |m: String| EpisodeError::Decider(m);
        let [(id, Question::Choice { space, options, .. })] = q.as_slice() else {
            return Err(derr("expected one Choice question".into()));
        };
        if *space != MOVE_SPACE {
            return Err(derr(format!("space {} is not {}", space.name, MOVE_SPACE.name)));
        }
        let pos = parse_fen(&view.fen).map_err(derr)?;
        if pos.legal_moves().is_empty() {
            return Err(derr("no legal move".into()));
        }
        let m = self.policy.choose(&pos);
        let class = vocab::encode_move(pos.turn(), m) as u32;
        let pick = options
            .iter()
            .position(|o| o.class == class)
            .ok_or_else(|| derr(format!("the policy's move {} is not among the options", uci_str(m))))?;
        Ok(vec![(id.clone(), one_hot_choice(pick, options.len()))])
    }
}
