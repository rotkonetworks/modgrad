//! Gym-style chess environment with a fixed action space ([`crate::vocab`]).
//!
//! Termination is checked after every step, in this priority order:
//! checkmate, stalemate, insufficient material, 50-move rule (halfmove clock
//! >= 100, applied automatically rather than on claim), threefold repetition
//! (third occurrence of a position, applied automatically), and finally the
//! `max_plies` truncation (scored as a draw, flagged `truncated`).
//!
//! Reward is given only on terminal steps, from the perspective of the side
//! that made the move: +1 win, 0 draw, -1 loss. `reward_white` gives the same
//! from White's perspective.

use crate::encode::{EncodedBoard, encode, parse_fen};
use crate::vocab;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use shakmaty::{Chess, Color, EnPassantMode, Move, Position, zobrist::Zobrist64};
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Termination {
    Checkmate,
    Stalemate,
    InsufficientMaterial,
    FiftyMove,
    Threefold,
    MaxPlies,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StepInfo {
    pub termination: Option<Termination>,
    pub truncated: bool,
    pub move_uci: String,
    pub ply: u32,
    /// Winner if decisive.
    pub winner: Option<char>,
}

#[derive(Clone, Debug)]
pub struct StepResult {
    pub obs: EncodedBoard,
    pub reward: f32,
    pub reward_white: f32,
    pub done: bool,
    pub info: StepInfo,
}

#[derive(Clone, Copy, Debug)]
pub struct EnvConfig {
    pub pov: bool,
    pub max_plies: u32,
}

impl Default for EnvConfig {
    fn default() -> Self {
        EnvConfig { pov: true, max_plies: 400 }
    }
}

#[derive(Clone)]
pub struct ChessEnv {
    pub cfg: EnvConfig,
    pos: Chess,
    counts: HashMap<u64, u8>,
    ply: u32,
    done: bool,
    moves: Vec<Move>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EnvError {
    BadFen(String),
    IllegalAction(u16),
    Finished,
}

impl std::fmt::Display for EnvError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for EnvError {}

fn hash(pos: &Chess) -> u64 {
    pos.zobrist_hash::<Zobrist64>(EnPassantMode::Legal).0
}

impl ChessEnv {
    pub fn new(cfg: EnvConfig) -> Self {
        let mut e = ChessEnv { cfg, pos: Chess::default(), counts: HashMap::new(), ply: 0, done: false, moves: vec![] };
        e.reset_pos(Chess::default());
        e
    }

    fn reset_pos(&mut self, pos: Chess) -> EncodedBoard {
        self.counts.clear();
        self.counts.insert(hash(&pos), 1);
        self.pos = pos;
        self.ply = 0;
        self.moves.clear();
        self.done = false;
        self.obs()
    }

    /// Reset to the start position (`None`) or a FEN.
    pub fn reset(&mut self, fen: Option<&str>) -> Result<EncodedBoard, EnvError> {
        let pos = match fen {
            None => Chess::default(),
            Some(f) => parse_fen(f).map_err(EnvError::BadFen)?,
        };
        Ok(self.reset_pos(pos))
    }

    pub fn reset_to(&mut self, pos: Chess) -> EncodedBoard {
        self.reset_pos(pos)
    }

    pub fn position(&self) -> &Chess {
        &self.pos
    }
    pub fn ply(&self) -> u32 {
        self.ply
    }
    pub fn is_done(&self) -> bool {
        self.done
    }
    pub fn history(&self) -> &[Move] {
        &self.moves
    }

    /// Prior occurrences of the current position (0 = first time).
    pub fn repetitions(&self) -> u8 {
        self.counts.get(&hash(&self.pos)).copied().unwrap_or(1).saturating_sub(1)
    }

    pub fn obs(&self) -> EncodedBoard {
        encode(&self.pos, self.repetitions(), self.cfg.pov)
    }

    /// Legal actions as sorted vocab indices.
    pub fn legal_actions(&self) -> Vec<u16> {
        if self.done {
            return vec![];
        }
        let mut v: Vec<u16> = vocab::legal_indexed(&self.pos).into_iter().map(|x| x.0).collect();
        v.sort_unstable();
        v
    }

    /// Legal-action mask over the full vocabulary.
    pub fn legal_mask(&self) -> Vec<bool> {
        let mut m = vec![false; vocab::VOCAB_SIZE];
        for a in self.legal_actions() {
            m[a as usize] = true;
        }
        m
    }

    pub fn step(&mut self, action: u16) -> Result<StepResult, EnvError> {
        if self.done {
            return Err(EnvError::Finished);
        }
        let m = vocab::decode_move(&self.pos, action).ok_or(EnvError::IllegalAction(action))?;
        Ok(self.step_move(m))
    }

    /// Step with an already-legal move (caller guarantees legality).
    pub fn step_move(&mut self, m: Move) -> StepResult {
        let mover = self.pos.turn();
        let uci = m.to_uci(shakmaty::CastlingMode::Standard).to_string();
        self.pos.play_unchecked(m);
        self.moves.push(m);
        self.ply += 1;
        let h = hash(&self.pos);
        let c = self.counts.entry(h).or_insert(0);
        *c += 1;
        let reps = *c;
        let term = if self.pos.is_checkmate() {
            Some(Termination::Checkmate)
        } else if self.pos.is_stalemate() {
            Some(Termination::Stalemate)
        } else if self.pos.is_insufficient_material() {
            Some(Termination::InsufficientMaterial)
        } else if self.pos.halfmoves() >= 100 {
            Some(Termination::FiftyMove)
        } else if reps >= 3 {
            Some(Termination::Threefold)
        } else if self.ply >= self.cfg.max_plies {
            Some(Termination::MaxPlies)
        } else {
            None
        };
        let done = term.is_some();
        self.done = done;
        let (reward, winner) = match term {
            Some(Termination::Checkmate) => (1.0, Some(mover)),
            _ => (0.0, None),
        };
        let reward_white = if mover == Color::White { reward } else { -reward };
        StepResult {
            obs: self.obs(),
            reward,
            reward_white,
            done,
            info: StepInfo {
                termination: term,
                truncated: term == Some(Termination::MaxPlies),
                move_uci: uci,
                ply: self.ply,
                winner: winner.map(|c| c.char()),
            },
        }
    }
}

/// Many environments stepped in parallel with rayon.
pub struct BatchEnv {
    pub envs: Vec<ChessEnv>,
}

impl BatchEnv {
    pub fn new(n: usize, cfg: EnvConfig) -> Self {
        BatchEnv { envs: (0..n).map(|_| ChessEnv::new(cfg)).collect() }
    }

    pub fn reset_all(&mut self) -> Vec<EncodedBoard> {
        self.envs.par_iter_mut().map(|e| e.reset(None).unwrap()).collect()
    }

    pub fn legal_actions(&self) -> Vec<Vec<u16>> {
        self.envs.par_iter().map(|e| e.legal_actions()).collect()
    }

    /// Step env i with actions[i]. Finished envs return `Err(Finished)`.
    pub fn step(&mut self, actions: &[u16]) -> Vec<Result<StepResult, EnvError>> {
        assert_eq!(actions.len(), self.envs.len());
        self.envs.par_iter_mut().zip(actions.par_iter()).map(|(e, &a)| e.step(a)).collect()
    }

    /// Encoded observations as a flat `[n, NUM_TOKENS]` token buffer.
    pub fn obs_tokens(&self) -> Vec<u32> {
        self.envs.par_iter().flat_map_iter(|e| e.obs().to_tokens()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use shakmaty::uci::UciMove;

    fn act(env: &ChessEnv, uci: &str) -> u16 {
        let m = uci.parse::<UciMove>().unwrap().to_move(env.position()).unwrap();
        vocab::encode_move(env.position().turn(), m)
    }

    fn play(env: &mut ChessEnv, ucis: &[&str]) -> StepResult {
        let mut last = None;
        for u in ucis {
            let a = act(env, u);
            last = Some(env.step(a).unwrap());
        }
        last.unwrap()
    }

    #[test]
    fn fools_mate() {
        let mut env = ChessEnv::new(EnvConfig::default());
        let r = play(&mut env, &["f2f3", "e7e5", "g2g4", "d8h4"]);
        assert!(r.done);
        assert_eq!(r.info.termination, Some(Termination::Checkmate));
        assert_eq!(r.reward, 1.0);
        assert_eq!(r.reward_white, -1.0);
        assert_eq!(env.step(0).unwrap_err(), EnvError::Finished);
    }

    #[test]
    fn stalemate() {
        let mut env = ChessEnv::new(EnvConfig::default());
        env.reset(Some("7k/8/6Q1/8/8/8/8/K7 w - - 0 1")).unwrap();
        let r = play(&mut env, &["g6f7"]);
        assert_eq!(r.info.termination, Some(Termination::Stalemate));
        assert_eq!(r.reward, 0.0);
    }

    #[test]
    fn threefold() {
        let mut env = ChessEnv::new(EnvConfig::default());
        let r = play(&mut env, &["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1"]);
        assert!(!r.done);
        assert_eq!(env.repetitions(), 1);
        let r = play(&mut env, &["f6g8"]);
        assert_eq!(r.info.termination, Some(Termination::Threefold));
    }

    #[test]
    fn fifty_move_and_insufficient() {
        let mut env = ChessEnv::new(EnvConfig::default());
        env.reset(Some("7k/8/8/8/8/8/8/K5R1 w - - 99 80")).unwrap();
        let r = play(&mut env, &["g1g2"]);
        assert_eq!(r.info.termination, Some(Termination::FiftyMove));
        env.reset(Some("7k/8/8/8/8/8/2r5/K3N3 w - - 0 1")).unwrap();
        let r = play(&mut env, &["e1c2"]);
        assert_eq!(r.info.termination, Some(Termination::InsufficientMaterial));
        assert_eq!(r.reward, 0.0);
    }

    #[test]
    fn illegal_action_and_mask() {
        let mut env = ChessEnv::new(EnvConfig::default());
        let legal = env.legal_actions();
        assert_eq!(legal.len(), 20);
        assert_eq!(env.legal_mask().iter().filter(|&&b| b).count(), 20);
        let bad = (0..vocab::VOCAB_SIZE as u16).find(|a| !legal.contains(a)).unwrap();
        assert_eq!(env.step(bad).unwrap_err(), EnvError::IllegalAction(bad));
    }

    #[test]
    fn batch_random_games_terminate() {
        use rand::{Rng, SeedableRng, rngs::StdRng};
        let mut b = BatchEnv::new(16, EnvConfig { pov: true, max_plies: 300 });
        b.reset_all();
        let mut rng = StdRng::seed_from_u64(1);
        for _ in 0..300 {
            let legal = b.legal_actions();
            if legal.iter().all(|l| l.is_empty()) {
                break;
            }
            let acts: Vec<u16> = legal.iter().map(|l| if l.is_empty() { 0 } else { l[rng.random_range(0..l.len())] }).collect();
            b.step(&acts);
        }
        assert!(b.envs.iter().all(|e| e.is_done()));
        assert_eq!(b.obs_tokens().len(), 16 * crate::encode::NUM_TOKENS);
    }
}
