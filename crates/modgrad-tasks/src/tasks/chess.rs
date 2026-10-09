//! Chess: best-move and value-bin prediction on Stockfish-labelled positions.
//!
//! Data: a capped prefix of the Lichess evaluation export
//! (`database.lichess.org/lichess_db_eval.jsonl.zst`, CC0), streamed with
//! `curl | zstd -dc | head -n N` into the untracked `data/` dir. Each row is a
//! FEN with one or more Stockfish analyses (depth / knodes / multi-PV); we take
//! the deepest analysis, its first PV's first move as the best-move label, and
//! its cp/mate score (White POV in the file) converted to the side to move's
//! win probability (Lichess logistic, 0.00368208/cp) binned into `VALUE_BINS`.
//!
//! Tokens: `modgrad_chess::encode::encode(pos, 0, pov=true).to_tokens()`
//! (69 tokens, vocab 144). Move classes: the 1858-entry POV vocabulary.
//! Split: by hash of the FEN (positions are unique in the export).

use crate::{hash_seq, split_of, Split, Tagged, Task, TaskSpec};
use modgrad_chess::{encode, vocab, shakmaty::Position};
use rand::{Rng, RngCore};
use rayon::prelude::*;
use std::sync::Arc;

pub const VALUE_BINS: usize = 16;

#[derive(Clone, Debug)]
pub struct ChessPos {
    pub tokens: Vec<u32>,
    pub best_move: u16,
    pub value_bin: u8,
    pub key: u64,
    pub depth: u16,
}

pub struct ChessData {
    pub train: Vec<ChessPos>,
    pub eval: Vec<ChessPos>,
}

fn win_prob_stm(cp_white: Option<i64>, mate_white: Option<i64>, white_to_move: bool) -> f64 {
    let p_white = match (cp_white, mate_white) {
        (_, Some(m)) => if m > 0 { 1.0 } else { 0.0 },
        (Some(cp), None) => 1.0 / (1.0 + (-0.003_682_08 * cp as f64).exp()),
        _ => 0.5,
    };
    if white_to_move { p_white } else { 1.0 - p_white }
}

fn parse_line(line: &str) -> Option<ChessPos> {
    let v: serde_json::Value = serde_json::from_str(line).ok()?;
    let fen = v.get("fen")?.as_str()?;
    let evals = v.get("evals")?.as_array()?;
    let best = evals.iter().max_by_key(|e| e.get("depth").and_then(|d| d.as_i64()).unwrap_or(0))?;
    let pv = best.get("pvs")?.as_array()?.first()?;
    let first = pv.get("line")?.as_str()?.split_whitespace().next()?;
    let full = format!("{fen} 0 1");
    let pos = encode::parse_fen(&full).ok()?;
    let mv = modgrad_chess::parse_uci(&pos, first)?;
    let white = pos.turn() == modgrad_chess::shakmaty::Color::White;
    let p = win_prob_stm(pv.get("cp").and_then(|x| x.as_i64()), pv.get("mate").and_then(|x| x.as_i64()), white);
    let bin = ((p * VALUE_BINS as f64) as usize).min(VALUE_BINS - 1) as u8;
    Some(ChessPos {
        tokens: encode::encode(&pos, 0, true).to_tokens(),
        best_move: vocab::encode_move(pos.turn(), mv),
        value_bin: bin,
        key: hash_seq(0xC4E55, fen.bytes().map(|b| b as u64)),
        depth: best.get("depth").and_then(|d| d.as_i64()).unwrap_or(0) as u16,
    })
}

impl ChessData {
    /// Load up to `max_rows` rows from a Lichess eval JSONL file.
    pub fn load(path: &str, max_rows: usize) -> std::io::Result<Self> {
        let text = std::fs::read_to_string(path)?;
        let lines: Vec<&str> = text.lines().take(max_rows).collect();
        let rows: Vec<ChessPos> = lines.par_iter().filter_map(|l| parse_line(l)).collect();
        let mut seen = std::collections::HashSet::new();
        let (mut train, mut eval) = (Vec::new(), Vec::new());
        for r in rows {
            if !seen.insert(r.key) { continue; }
            match split_of(r.key) { Split::Train => train.push(r), Split::Eval => eval.push(r) }
        }
        Ok(Self { train, eval })
    }
}

/// Which label a chess task predicts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChessHead { Move, Value }

pub struct ChessTask {
    pub data: Arc<ChessData>,
    pub head: ChessHead,
}

impl Task for ChessTask {
    type Problem = ChessPos;
    fn spec(&self) -> TaskSpec {
        let (name, n) = match self.head {
            ChessHead::Move => ("chess_move", vocab::VOCAB_SIZE),
            ChessHead::Value => ("chess_value", VALUE_BINS),
        };
        TaskSpec { name: name.into(), vocab: encode::TOKEN_VOCAB as usize, seq_len: encode::NUM_TOKENS, n_classes: n }
    }
    fn sample(&self, rng: &mut dyn RngCore, split: Split) -> ChessPos {
        let pool = match split { Split::Train => &self.data.train, Split::Eval => &self.data.eval };
        pool[rng.random_range(0..pool.len())].clone()
    }
    fn encode(&self, p: &ChessPos) -> Vec<u32> { p.tokens.clone() }
    fn target(&self, p: &ChessPos) -> u32 {
        match self.head { ChessHead::Move => p.best_move as u32, ChessHead::Value => p.value_bin as u32 }
    }
    fn check(&self, p: &ChessPos, answer: u32) -> f32 { (answer == self.target(p)) as u32 as f32 }
    fn key(&self, p: &ChessPos) -> u64 { p.key }
}

impl Tagged for ChessTask {}
