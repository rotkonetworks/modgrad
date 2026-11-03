//! Blindfold chess across contexts (docs/design/blindfold-chess.md): the
//! items. Games (held-out real games from the M3 store, or uniformly random
//! legal games), 10-ply SAN chunks, the questions at the cut with their
//! shakmaty truth and age bins, the reader contexts of the six conditions,
//! the WRONG-GAME derangements and the transposition-pair search. No model
//! here: `bin/bf_chess` does the NOTES loop and the scoring.

use std::collections::HashMap;

use serde::Serialize;
use shakmaty::attacks::{bishop_attacks, king_attacks, knight_attacks, queen_attacks, rook_attacks};
use shakmaty::fen::Fen;
use shakmaty::san::{San, SanPlus};
use shakmaty::uci::UciMove;
use shakmaty::zobrist::Zobrist64;
use shakmaty::{Bitboard, CastlingSide, Chess, Color, EnPassantMode, Move, Piece, Position, Rank, Role, Square};

/// Plies per chunk (spec §1).
pub const CHUNK: usize = 10;
/// Questions per game (spec §1).
pub const PER_GAME: usize = 20;
/// Per-game question mix: `on` (2 empty + 6 occupied = 25 / 75), `where`,
/// `legal` (2 legal + 2 illegal = 50 / 50), `castle`, `move`. Sums to 20.
pub const N_ON_EMPTY: usize = 2;
pub const N_ON_OCC: usize = 6;
pub const N_WHERE: usize = 4;
pub const N_LEGAL_PAIRS: usize = 2;
pub const N_CASTLE: usize = 3;
pub const N_MOVE: usize = 1;
/// The fixed first line of every reader context (and of the NOTES prompt).
pub const HEADER: &str = "A chess game.\n";
/// The NOTES writing instruction (spec §3).
pub const NOTES_PROMPT: &str = "Write the current position compactly.";

/// The 13-way answer space of `on`, in this fixed order.
pub const ON_SPACE: [&str; 13] = [
    "empty", "white pawn", "white knight", "white bishop", "white rook", "white queen", "white king",
    "black pawn", "black knight", "black bishop", "black rook", "black queen", "black king",
];
pub const YES_NO: [&str; 2] = ["yes", "no"];
pub const SIDES: [&str; 2] = ["white", "black"];

// ---------------------------------------------------------------- rng

/// SplitMix64: small, seeded, reproducible across platforms.
#[derive(Clone, Debug)]
pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Self { Rng(seed ^ 0x9E37_79B9_7F4A_7C15) }
    /// A child stream keyed by `(seed, a, b)`.
    pub fn keyed(seed: u64, a: u64, b: u64) -> Self {
        let mut r = Rng::new(seed);
        let x = r.next_u64() ^ a.wrapping_mul(0xD1B5_4A32_D192_ED03);
        let mut r = Rng::new(x);
        let y = r.next_u64() ^ b.wrapping_mul(0x8CB9_2BA7_2F3D_8DD7);
        Rng::new(y)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in `0..n` (`n > 0`).
    pub fn below(&mut self, n: usize) -> usize { (self.next_u64() % n as u64) as usize }
    pub fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() { let j = self.below(i + 1); v.swap(i, j); }
    }
}

// ---------------------------------------------------------------- games

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize)]
pub enum GameKind { Real, Random }
impl GameKind {
    pub fn label(self) -> &'static str { match self { GameKind::Real => "real", GameKind::Random => "random" } }
}

/// A game up to its cut: `moves[..cut]` are played, the questions are
/// asked of the position after them.
#[derive(Clone, Debug)]
pub struct Game {
    pub id: String,
    pub kind: GameKind,
    pub cut: usize,
    pub moves: Vec<Move>,
}

/// A store line, as `modgrad-tasks::chess_recall::RecallStore::save` writes
/// it (only the fields used here).
#[derive(serde::Deserialize)]
struct StoreLine { role: String, #[serde(default)] id: String, #[serde(default)] moves: String }

/// `(id, role, UCI moves)` of every `game` / `heldout` line of an M3 store
/// file (`data/lichess/recall_store_*.jsonl`).
pub fn read_store(path: &std::path::Path) -> Result<Vec<(String, String, String)>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate() {
        if line.is_empty() { continue; }
        let l: StoreLine = serde_json::from_str(line).map_err(|e| format!("line {}: {e}", i + 1))?;
        if l.role == "game" || l.role == "heldout" { out.push((l.id, l.role, l.moves)); }
    }
    Ok(out)
}

/// Replay UCI moves (space-separated) from the start position; stops at the
/// first move that does not replay.
pub fn replay_uci(uci: &str) -> Vec<Move> {
    let mut pos = Chess::default();
    let mut out = Vec::new();
    for u in uci.split(' ').filter(|s| !s.is_empty()) {
        let Ok(um) = UciMove::from_ascii(u.as_bytes()) else { break };
        let Ok(m) = um.to_move(&pos) else { break };
        pos.play_unchecked(m);
        out.push(m);
    }
    out
}

/// The position after the first `ply` moves.
pub fn position_after(moves: &[Move], ply: usize) -> Chess {
    let mut pos = Chess::default();
    for m in &moves[..ply] { pos.play_unchecked(*m); }
    pos
}

/// Does a game with these moves qualify for `cut`: it reaches the cut, and
/// neither it ended before nor is the cut position over (so `legal` has
/// legal moves to ask about).
pub fn reaches_cut(moves: &[Move], cut: usize) -> bool {
    if moves.len() < cut { return false; }
    let mut pos = Chess::default();
    for m in &moves[..cut] {
        if pos.is_game_over() { return false; }
        pos.play_unchecked(*m);
    }
    !pos.is_game_over()
}

/// Cut of the `i`-th game of a kind: base cuts in turn, so balanced (67/67/66
/// of 200 at three cuts), plus a 0/1-ply offset alternating per round of cuts,
/// so the side to move is balanced (amendment 3: an even ply always left White
/// to move, making the `move` control constant).
pub fn cut_of(i: usize, cuts: &[usize]) -> usize { cuts[i % cuts.len()] + (i / cuts.len()) % 2 }

/// `n` real games: the store's `heldout` games, in a seeded order, the
/// `i`-th taking the first unused game that reaches `cut_of(i)`.
pub fn real_games(store: &[(String, String, String)], n: usize, cuts: &[usize], seed: u64) -> Vec<Game> {
    let mut held: Vec<&(String, String, String)> = store.iter().filter(|g| g.1 == "heldout").collect();
    Rng::keyed(seed, 1, 0).shuffle(&mut held);
    let replayed: Vec<(String, Vec<Move>)> = held.iter().map(|g| (g.0.clone(), replay_uci(&g.2))).collect();
    let mut used = vec![false; replayed.len()];
    let mut out = Vec::new();
    for i in 0..n {
        let cut = cut_of(i, cuts);
        let Some(j) = (0..replayed.len()).find(|&j| !used[j] && reaches_cut(&replayed[j].1, cut)) else { break };
        used[j] = true;
        out.push(Game { id: replayed[j].0.clone(), kind: GameKind::Real, cut, moves: replayed[j].1[..cut].to_vec() });
    }
    out
}

/// One uniformly random legal game of `cut` plies, or `None` if it ended
/// before the cut (or at it).
pub fn random_game_attempt(rng: &mut Rng, cut: usize) -> Option<Vec<Move>> {
    let mut pos = Chess::default();
    let mut moves = Vec::with_capacity(cut);
    for _ in 0..cut {
        if pos.is_game_over() { return None; }
        let legal = pos.legal_moves();
        let m = legal[rng.below(legal.len())];
        pos.play_unchecked(m);
        moves.push(m);
    }
    (!pos.is_game_over()).then_some(moves)
}

/// `n` random legal games (seeded); games that end before the cut are
/// rejected and redrawn. Returns the games and the number rejected.
pub fn random_games(n: usize, cuts: &[usize], seed: u64) -> (Vec<Game>, usize) {
    let mut rejected = 0;
    let out = (0..n).map(|i| {
        let cut = cut_of(i, cuts);
        let mut attempt = 0u64;
        loop {
            let mut rng = Rng::keyed(seed, 2, (i as u64) << 20 | attempt);
            if let Some(moves) = random_game_attempt(&mut rng, cut) {
                return Game { id: format!("rnd-s{seed}-{i}"), kind: GameKind::Random, cut, moves };
            }
            rejected += 1;
            attempt += 1;
        }
    }).collect();
    (out, rejected)
}

// ---------------------------------------------------------------- chunks

/// SAN (with check suffix, as a human writes it) of every move.
pub fn san_moves(moves: &[Move]) -> Vec<String> {
    let mut pos = Chess::default();
    moves.iter().map(|m| SanPlus::from_move_and_play_unchecked(&mut pos, *m).to_string()).collect()
}

/// Plies `from..to` as "21. Nf3 Nc6 22. …" (a black move starting the span
/// gets "21... ").
pub fn render_plies(sans: &[String], from: usize, to: usize) -> String {
    let mut s = String::new();
    for p in from..to {
        if !s.is_empty() { s.push(' '); }
        if p % 2 == 0 { s.push_str(&format!("{}. ", p / 2 + 1)); } else if p == from { s.push_str(&format!("{}... ", p / 2 + 1)); }
        s.push_str(&sans[p]);
    }
    s
}

/// Chunks read for a cut: one per 10 plies; an odd cut's extra ply joins the
/// last chunk (11 plies), so every chunk boundary stays a multiple of 10.
pub fn n_chunks(cut: usize) -> usize { (cut / CHUNK).max(1) }

/// The chunk a ply (0-based) is read in.
pub fn chunk_of(ply: usize, cut: usize) -> usize { (ply / CHUNK).min(n_chunks(cut) - 1) }

/// The ply after chunk `k`'s last ply.
pub fn chunk_end(k: usize, cut: usize) -> usize { if k + 1 == n_chunks(cut) { cut } else { (k + 1) * CHUNK } }

/// The chunks up to the cut (see [`n_chunks`]).
pub fn chunks(sans: &[String], cut: usize) -> Vec<String> {
    (0..n_chunks(cut)).map(|k| render_plies(sans, k * CHUNK, chunk_end(k, cut))).collect()
}

pub fn fen_of(pos: &Chess) -> String { Fen::from_position(pos, EnPassantMode::Legal).to_string() }

// ---------------------------------------------------------------- ages

/// Age bins (spec §1). `Na` is the `move` control (no asked square).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize)]
pub enum Bin { A0, A1, A2, A3p, Untouched, Na }
pub const BINS: [Bin; 5] = [Bin::A0, Bin::A1, Bin::A2, Bin::A3p, Bin::Untouched];
impl Bin {
    pub fn label(self) -> &'static str {
        match self { Bin::A0 => "0", Bin::A1 => "1", Bin::A2 => "2", Bin::A3p => "3+", Bin::Untouched => "untouched", Bin::Na => "n/a" }
    }
    pub fn from_age(age: Option<usize>) -> Bin {
        match age { None => Bin::Untouched, Some(0) => Bin::A0, Some(1) => Bin::A1, Some(2) => Bin::A2, Some(_) => Bin::A3p }
    }
    pub fn index(self) -> usize { BINS.iter().position(|b| *b == self).unwrap_or(5) }
}

/// Per square, the last ply index (0-based move number) whose move changed
/// that square's content, by diffing the board before and after every move
/// (so castling rooks and en passant victims count).
pub fn last_changes(moves: &[Move]) -> [Option<usize>; 64] {
    let mut last = [None; 64];
    let mut pos = Chess::default();
    for (i, m) in moves.iter().enumerate() {
        let before = pos.board().clone();
        pos.play_unchecked(*m);
        for sq in Square::ALL {
            if before.piece_at(sq) != pos.board().piece_at(sq) { last[sq as usize] = Some(i); }
        }
    }
    last
}

/// Chunks ago (0 = the last chunk read) that `sq` last changed; `None` if
/// never. `cut` plies were read.
pub fn square_age(last: &[Option<usize>; 64], sq: Square, cut: usize) -> Option<usize> {
    last[sq as usize].map(|p| n_chunks(cut) - 1 - chunk_of(p, cut))
}

/// Age of a set of asked squares: the most recent change among them;
/// untouched only if none ever changed.
pub fn squares_age(last: &[Option<usize>; 64], sqs: &[Square], cut: usize) -> Option<usize> {
    sqs.iter().filter_map(|&s| square_age(last, s, cut)).min()
}

// ---------------------------------------------------------------- questions

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize)]
pub enum QKind { On, Where, Legal, Castle, Move }
pub const QKINDS: [QKind; 5] = [QKind::On, QKind::Where, QKind::Legal, QKind::Castle, QKind::Move];
impl QKind {
    pub fn label(self) -> &'static str {
        match self { QKind::On => "on", QKind::Where => "where", QKind::Legal => "legal", QKind::Castle => "castle", QKind::Move => "move" }
    }
}

/// What a question asks, enough to re-derive its answer from a position.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub enum Ask {
    On(String),
    Where { piece: String },
    Legal { san: String },
    Castle { color: String, side: String },
    Move,
}

#[derive(Clone, Debug, Serialize)]
pub struct Item {
    pub qkind: QKind,
    pub ask: Ask,
    pub question: String,
    pub candidates: Vec<String>,
    pub gold: usize,
    /// The asked squares (empty for `move`).
    pub squares: Vec<String>,
    pub age: Option<usize>,
    pub bin: Bin,
}
impl Item {
    pub fn answer(&self) -> &str { &self.candidates[self.gold] }
}

pub fn piece_name(p: Option<Piece>) -> &'static str {
    let Some(p) = p else { return ON_SPACE[0] };
    let r = match p.role { Role::Pawn => 0, Role::Knight => 1, Role::Bishop => 2, Role::Rook => 3, Role::Queen => 4, Role::King => 5 };
    ON_SPACE[1 + r + if p.color == Color::White { 0 } else { 6 }]
}

fn piece_of_name(name: &str) -> Option<Piece> {
    let i = ON_SPACE.iter().position(|x| *x == name)?;
    if i == 0 { return None; }
    let roles = [Role::Pawn, Role::Knight, Role::Bishop, Role::Rook, Role::Queen, Role::King];
    Some(Piece { color: if i <= 6 { Color::White } else { Color::Black }, role: roles[(i - 1) % 6] })
}

fn color_name(c: Color) -> &'static str { if c == Color::White { "white" } else { "black" } }
fn cap(s: &str) -> String { let mut c = s.chars(); c.next().map(|f| f.to_uppercase().collect::<String>() + c.as_str()).unwrap_or_default() }

/// SAN of a move in `pos` with no check suffix, the same renderer for legal
/// and illegal moves (no textual tell).
pub fn plain_san(pos: &Chess, m: Move) -> String { San::from_move(pos, m).to_string() }

/// Is `san` a legal move in `pos`?
pub fn san_is_legal(pos: &Chess, san: &str) -> bool {
    San::from_ascii(san.as_bytes()).ok().is_some_and(|s| s.to_move(pos).is_ok())
}

fn slider_attacks(role: Role, sq: Square, occ: Bitboard) -> Bitboard {
    match role {
        Role::Knight => knight_attacks(sq),
        Role::Bishop => bishop_attacks(sq, occ),
        Role::Rook => rook_attacks(sq, occ),
        Role::Queen => queen_attacks(sq, occ),
        Role::King => king_attacks(sq),
        Role::Pawn => Bitboard::EMPTY,
    }
}

/// Pseudo-legal moves of the side to move (piece movement and occupancy
/// obeyed, own king's safety ignored), no castling, no promotions.
pub fn pseudo_moves(pos: &Chess) -> Vec<Move> {
    pseudo_moves_occ(pos, pos.board().occupied())
}

/// As `pseudo_moves`, with sliders seeing `slide_occ` as the occupancy
/// (`Bitboard::EMPTY`: moves "through" pieces, the geometric fallback).
fn pseudo_moves_occ(pos: &Chess, slide_occ: Bitboard) -> Vec<Move> {
    let b = pos.board();
    let us = pos.turn();
    let own = b.by_color(us);
    let occ = b.occupied();
    let mut out = Vec::new();
    for from in own {
        let p = b.piece_at(from).unwrap();
        if p.role == Role::Pawn {
            let dir: i32 = if us == Color::White { 8 } else { -8 };
            let last = if us == Color::White { Rank::Eighth } else { Rank::First };
            let start = if us == Color::White { Rank::Second } else { Rank::Seventh };
            let one = Square::new((from as i32 + dir) as u32);
            if one.rank() != last && !occ.contains(one) {
                out.push(Move::Normal { role: Role::Pawn, from, capture: None, to: one, promotion: None });
                if from.rank() == start {
                    let two = Square::new((from as i32 + 2 * dir) as u32);
                    if !occ.contains(two) { out.push(Move::Normal { role: Role::Pawn, from, capture: None, to: two, promotion: None }); }
                }
            }
            for to in shakmaty::attacks::pawn_attacks(us, from) & b.by_color(!us) {
                if to.rank() != last { out.push(Move::Normal { role: Role::Pawn, from, capture: b.piece_at(to).map(|q| q.role), to, promotion: None }); }
            }
            continue;
        }
        for to in slider_attacks(p.role, from, slide_occ) & !own {
            out.push(Move::Normal { role: p.role, from, capture: b.piece_at(to).map(|q| q.role), to, promotion: None });
        }
    }
    out
}

/// Illegal-looking moves, as `(san, move, blocked)`, each SAN checked not
/// to parse as a legal move (so "Nd2" is never offered while the other
/// knight can legally go there). First the pseudo-legal but illegal moves
/// (pinned pieces, king into check, not answering a check: `blocked` =
/// false); then, as a fallback for positions with too few of those, blocked
/// moves that follow the piece's geometry (`blocked` = true): a slider
/// passing through a piece, a piece moving onto a square its own side
/// holds, a pawn pushing into an occupied square.
pub fn illegal_candidates(pos: &Chess) -> Vec<(String, Move, bool)> {
    let legal = pos.legal_moves();
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    let mut pick = |moves: Vec<Move>, blocked: bool, out: &mut Vec<(String, Move, bool)>| {
        for m in moves {
            if legal.contains(&m) { continue; }
            let s = plain_san(pos, m);
            if !san_is_legal(pos, &s) && seen.insert(s.clone()) { out.push((s, m, blocked)); }
        }
    };
    pick(pseudo_moves(pos), false, &mut out);
    pick(pseudo_moves_occ(pos, Bitboard::EMPTY), true, &mut out);
    pick(onto_occupied(pos), true, &mut out);
    out
}

/// Moves onto a square the mover's own side holds (not its king), and pawn
/// pushes into an occupied square: geometry right, board wrong.
fn onto_occupied(pos: &Chess) -> Vec<Move> {
    let b = pos.board();
    let us = pos.turn();
    let own = b.by_color(us);
    let targets = own & !b.by_piece(Piece { color: us, role: Role::King });
    let mut out = Vec::new();
    for from in own {
        let p = b.piece_at(from).unwrap();
        if p.role == Role::Pawn {
            let dir: i32 = if us == Color::White { 8 } else { -8 };
            let to = from as i32 + dir;
            let last = if us == Color::White { Rank::Eighth } else { Rank::First };
            if (0..64).contains(&to) {
                let to = Square::new(to as u32);
                if to.rank() != last && b.occupied().contains(to) {
                    out.push(Move::Normal { role: Role::Pawn, from, capture: None, to, promotion: None });
                }
            }
            continue;
        }
        for to in slider_attacks(p.role, from, b.occupied()) & targets {
            out.push(Move::Normal { role: p.role, from, capture: None, to, promotion: None });
        }
    }
    out
}

fn move_squares(m: &Move) -> Vec<Square> {
    match *m {
        Move::Normal { from, to, .. } | Move::EnPassant { from, to } => vec![from, to],
        Move::Castle { king, rook } => vec![king, rook],
        Move::Put { to, .. } => vec![to],
    }
}

/// Per-game-kind counters that keep bins (and the `on` empty share)
/// balanced while games are generated in order.
#[derive(Clone, Debug, Default)]
pub struct Balancer {
    /// `[slot][bin]` counts; slots: on-empty, on-occupied, where, legal-yes,
    /// legal-no, castle.
    counts: [[usize; 5]; 6],
    /// `on` items asked so far and how many of them about an empty square.
    pub on_total: usize,
    pub on_empty: usize,
}
const S_ON_E: usize = 0;
const S_ON_O: usize = 1;
const S_WHERE: usize = 2;
const S_LYES: usize = 3;
const S_LNO: usize = 4;
const S_CASTLE: usize = 5;

impl Balancer {
    /// Index of the candidate whose bin is least filled in `slot` (ties at
    /// random), counting it.
    fn take<T>(&mut self, slot: usize, cands: &[(Bin, T)], rng: &mut Rng) -> Option<usize> {
        if cands.is_empty() { return None; }
        let min = cands.iter().map(|c| self.counts[slot][c.0.index()]).min().unwrap();
        let best: Vec<usize> = (0..cands.len()).filter(|&i| self.counts[slot][cands[i].0.index()] == min).collect();
        let i = best[rng.below(best.len())];
        self.counts[slot][cands[i].0.index()] += 1;
        Some(i)
    }
}

/// What generation fell back on, for the report.
#[derive(Clone, Debug, Default, Serialize)]
pub struct GenStats {
    pub where_short: usize,
    pub legal_short: usize,
    /// Illegal `legal` items from the blocked-move fallback.
    pub illegal_blocked: usize,
    pub illegal_same_role: usize,
    /// `on` items whose empty / occupied side was flipped for lack of squares.
    pub on_flipped: usize,
}

/// The 20 questions of a game at its cut, stratified by `bal`.
pub fn questions(game: &Game, rng: &mut Rng, bal: &mut Balancer, stats: &mut GenStats) -> Vec<Item> {
    let pos = position_after(&game.moves, game.cut);
    let last = last_changes(&game.moves);
    let b = pos.board();
    let age = |sqs: &[Square]| squares_age(&last, sqs, game.cut);
    let mut items = Vec::new();

    // where: pieces present exactly once.
    let mut where_c: Vec<(Bin, (Piece, Square))> = Vec::new();
    for name in &ON_SPACE[1..] {
        let p = piece_of_name(name).unwrap();
        let bb = b.by_piece(p);
        if bb.count() == 1 {
            let sq = bb.first().unwrap();
            where_c.push((Bin::from_age(age(&[sq])), (p, sq)));
        }
    }
    let mut n_where = 0;
    while n_where < N_WHERE {
        let Some(i) = bal.take(S_WHERE, &where_c, rng) else { break };
        let (p, sq) = where_c.remove(i).1;
        let mut cands = vec![sq.to_string()];
        while cands.len() < 4 {
            let s = Square::new(rng.below(64) as u32);
            let ss = s.to_string();
            if b.piece_at(s) != Some(p) && !cands.contains(&ss) { cands.push(ss); }
        }
        rng.shuffle(&mut cands);
        let gold = cands.iter().position(|c| *c == sq.to_string()).unwrap();
        let a = age(&[sq]);
        items.push(Item {
            qkind: QKind::Where, ask: Ask::Where { piece: piece_name(Some(p)).into() },
            question: format!("Where is the {}?", piece_name(Some(p))), candidates: cands, gold,
            squares: vec![sq.to_string()], age: a, bin: Bin::from_age(a),
        });
        n_where += 1;
    }
    stats.where_short += N_WHERE - n_where;

    // legal: pairs of (illegal, legal of the same piece kind where possible).
    let legal_all: Vec<(String, Move)> = pos.legal_moves().iter().map(|m| (plain_san(&pos, *m), *m)).collect();
    let mut illegal = illegal_candidates(&pos);
    let mut legal_left = legal_all.clone();
    let mut n_pairs = 0;
    while n_pairs < N_LEGAL_PAIRS {
        if legal_left.is_empty() { break; }
        // The blocked fallback only when no pseudo-legal illegal move is left.
        let level = illegal.iter().all(|c| c.2);
        let ic: Vec<(Bin, usize)> = illegal.iter().enumerate().filter(|(_, c)| c.2 == level)
            .map(|(i, (_, m, _))| (Bin::from_age(age(&move_squares(m))), i)).collect();
        let Some(k) = bal.take(S_LNO, &ic, rng) else { break };
        let (isan, im, blocked) = illegal.remove(ic[k].1);
        stats.illegal_blocked += blocked as usize;
        let role = im.role();
        let same: Vec<usize> = (0..legal_left.len()).filter(|&j| legal_left[j].1.role() == role).collect();
        let pool: Vec<usize> = if same.is_empty() { (0..legal_left.len()).collect() } else { stats.illegal_same_role += 1; same };
        let lc: Vec<(Bin, usize)> = pool.iter().map(|&j| (Bin::from_age(age(&move_squares(&legal_left[j].1))), j)).collect();
        let Some(k2) = bal.take(S_LYES, &lc, rng) else { break };
        let (lsan, lm) = legal_left.remove(lc[k2].1);
        for (san, m, gold) in [(isan, im, 1usize), (lsan, lm, 0usize)] {
            let sqs = move_squares(&m);
            let a = age(&sqs);
            items.push(Item {
                qkind: QKind::Legal, ask: Ask::Legal { san: san.clone() }, question: format!("Is {san} legal now?"),
                candidates: YES_NO.iter().map(|s| s.to_string()).collect(), gold,
                squares: sqs.iter().map(|s| s.to_string()).collect(), age: a, bin: Bin::from_age(a),
            });
        }
        n_pairs += 1;
    }
    stats.legal_short += N_LEGAL_PAIRS - n_pairs;

    // castle: rights, of the 4 (colour, side) questions.
    let mut castle_c: Vec<(Bin, (Color, CastlingSide))> = Vec::new();
    for c in [Color::White, Color::Black] {
        for side in [CastlingSide::KingSide, CastlingSide::QueenSide] {
            castle_c.push((Bin::from_age(age(&castle_squares(c, side))), (c, side)));
        }
    }
    // A `where` / `legal` shortfall first asks the fourth castling right.
    let short = (N_WHERE - n_where) + 2 * (N_LEGAL_PAIRS - n_pairs);
    let n_castle = N_CASTLE + short.min(4 - N_CASTLE);
    // Amendment 4: alternate yes / no (a right still held, a right lost), so
    // always answering "no" scores 50%, not ≈ 97%. A game with no right left
    // asks none; its quota goes to `on` below.
    let has_yes = castle_c.iter().any(|(_, (c, sd))| pos.castles().has(*c, *sd));
    let mut asked_castle = 0;
    for k in 0..if has_yes { n_castle } else { 0 } {
        let want_yes = k % 2 == 0;
        let sub: Vec<(Bin, usize)> = castle_c.iter().enumerate()
            .filter(|(_, (_, (c, sd)))| pos.castles().has(*c, *sd) == want_yes)
            .map(|(j, (b, _))| (*b, j)).collect();
        let Some(i) = bal.take(S_CASTLE, &sub, rng) else { break };
        let (c, side) = castle_c.remove(sub[i].1).1;
        asked_castle += 1;
        let sqs = castle_squares(c, side);
        let a = age(&sqs);
        let s = if side == CastlingSide::KingSide { "kingside" } else { "queenside" };
        items.push(Item {
            qkind: QKind::Castle, ask: Ask::Castle { color: color_name(c).into(), side: s.into() },
            question: format!("Can {} still castle {s}?", cap(color_name(c))),
            candidates: YES_NO.iter().map(|s| s.to_string()).collect(),
            gold: if pos.castles().has(c, side) { 0 } else { 1 },
            squares: sqs.iter().map(|s| s.to_string()).collect(), age: a, bin: Bin::from_age(a),
        });
    }

    // on: 2 + 6, plus whatever `where` / `legal` could not fill, empty when
    // the running empty share is below 1/4.
    let n_on = N_ON_EMPTY + N_ON_OCC + short + N_CASTLE - asked_castle;
    let mut asked: Vec<Square> = Vec::new();
    for _ in 0..n_on {
        let cands = |empty: bool, asked: &[Square]| -> Vec<(Bin, Square)> {
            Square::ALL.iter().copied().filter(|s| b.piece_at(*s).is_none() == empty && !asked.contains(s))
                .map(|s| (Bin::from_age(age(&[s])), s)).collect()
        };
        let mut want_empty = bal.on_empty * 4 < (bal.on_total + 1);
        let mut oc = cands(want_empty, &asked);
        // Too few pieces left (a bare endgame): ask an empty square instead;
        // the running share corrects itself on later games.
        if oc.is_empty() { want_empty = !want_empty; oc = cands(want_empty, &asked); stats.on_flipped += 1; }
        let slot = if want_empty { S_ON_E } else { S_ON_O };
        let Some(i) = bal.take(slot, &oc, rng) else { continue };
        let sq = oc[i].1;
        asked.push(sq);
        bal.on_total += 1;
        bal.on_empty += want_empty as usize;
        let a = age(&[sq]);
        items.push(Item {
            qkind: QKind::On, ask: Ask::On(sq.to_string()), question: format!("What is on {sq}?"),
            candidates: ON_SPACE.iter().map(|s| s.to_string()).collect(), gold: ON_SPACE.iter().position(|x| *x == piece_name(b.piece_at(sq))).unwrap(),
            squares: vec![sq.to_string()], age: a, bin: Bin::from_age(a),
        });
    }

    // move: the control.
    for _ in 0..N_MOVE {
        items.push(Item {
            qkind: QKind::Move, ask: Ask::Move, question: "Whose move is it?".into(),
            candidates: SIDES.iter().map(|s| s.to_string()).collect(), gold: if pos.turn() == Color::White { 0 } else { 1 },
            squares: Vec::new(), age: None, bin: Bin::Na,
        });
    }
    items
}

/// King and rook home squares of a castling right.
pub fn castle_squares(c: Color, side: CastlingSide) -> Vec<Square> {
    let r = if c == Color::White { 0 } else { 56 };
    let rook = if side == CastlingSide::KingSide { 7 } else { 0 };
    vec![Square::new(r + 4), Square::new(r + rook)]
}

/// The gold answer re-derived from scratch for a position: what the test
/// compares every item against.
pub fn derive_answer(pos: &Chess, ask: &Ask) -> String {
    match ask {
        Ask::On(s) => piece_name(pos.board().piece_at(s.parse().unwrap())).into(),
        Ask::Where { piece } => pos.board().by_piece(piece_of_name(piece).unwrap()).first().unwrap().to_string(),
        Ask::Legal { san } => if san_is_legal(pos, san) { "yes" } else { "no" }.into(),
        Ask::Castle { color, side } => {
            let c = if color == "white" { Color::White } else { Color::Black };
            let sd = if side == "kingside" { CastlingSide::KingSide } else { CastlingSide::QueenSide };
            if pos.castles().has(c, sd) { "yes" } else { "no" }.into()
        }
        Ask::Move => color_name(pos.turn()).into(),
    }
}

// ---------------------------------------------------------------- the benchmark

/// Everything about one game the readers need.
#[derive(Clone, Debug)]
pub struct Prepared {
    pub game: Game,
    pub sans: Vec<String>,
    pub chunks: Vec<String>,
    /// FEN after each chunk (NOTES-ORACLE's notes); the last is the cut's.
    pub fens: Vec<String>,
    pub items: Vec<Item>,
}

pub fn prepare(game: Game, rng: &mut Rng, bal: &mut Balancer, stats: &mut GenStats) -> Prepared {
    let sans = san_moves(&game.moves);
    let ch = chunks(&sans, game.cut);
    let fens = (0..ch.len()).map(|k| fen_of(&position_after(&game.moves, chunk_end(k, game.cut)))).collect();
    let items = questions(&game, rng, bal, stats);
    Prepared { game, sans, chunks: ch, fens, items }
}

/// The benchmark's games and items: `n` games of each kind, cuts balanced,
/// one balancer per game kind.
pub fn build(store: Option<&[(String, String, String)]>, n: usize, cuts: &[usize], seed: u64) -> (Vec<Prepared>, GenStats, usize) {
    let mut out = Vec::new();
    let mut stats = GenStats::default();
    let (randoms, rejected) = random_games(n, cuts, seed);
    let reals = store.map(|s| real_games(s, n, cuts, seed)).unwrap_or_default();
    for (kind, games) in [(GameKind::Real, reals), (GameKind::Random, randoms)] {
        let mut bal = Balancer::default();
        for (i, g) in games.into_iter().enumerate() {
            let mut rng = Rng::keyed(seed, 3 + kind as u64, i as u64);
            out.push(prepare(g, &mut rng, &mut bal, &mut stats));
        }
    }
    (out, stats, rejected)
}

/// The six conditions (spec §2).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize)]
pub enum Condition { Memory, LastChunk, None, Full, Fen, WrongGame }
pub const CONDITIONS: [Condition; 6] = [Condition::Memory, Condition::LastChunk, Condition::None, Condition::Full, Condition::Fen, Condition::WrongGame];
impl Condition {
    pub fn label(self) -> &'static str {
        match self {
            Condition::Memory => "MEMORY", Condition::LastChunk => "LAST-CHUNK", Condition::None => "NONE",
            Condition::Full => "FULL", Condition::Fen => "FEN", Condition::WrongGame => "WRONG-GAME",
        }
    }
    /// Does the context depend on the carrying system?
    pub fn per_system(self) -> bool { matches!(self, Condition::Memory | Condition::WrongGame) }
}

/// The reader's context (before the question) for a condition. `memory` is
/// the carried note (this game's for MEMORY, the donor's for WRONG-GAME).
pub fn context(p: &Prepared, cond: Condition, memory: Option<&str>) -> String {
    match cond {
        Condition::None => HEADER.to_string(),
        Condition::Full => format!("{HEADER}Moves: {}\n", p.chunks.join(" ")),
        Condition::LastChunk => format!("{HEADER}Moves: {}\n", p.chunks.last().unwrap()),
        Condition::Fen => format!("{HEADER}Position (FEN): {}\n", p.fens.last().unwrap()),
        Condition::Memory | Condition::WrongGame => format!("{HEADER}Notes: {}\n", memory.expect("memory condition without a note")),
    }
}

/// The question part of the reader's prompt; candidates follow as " {c}".
pub fn question_prompt(item: &Item) -> String { format!("Q: {}\nA:", item.question) }

/// The NOTES writer's prompt after chunk `k`, with the previous note.
pub fn notes_prompt(prev: &str, chunk: &str) -> String {
    // Before the first chunk there are no notes: the line is left out (a
    // placeholder such as "(none)" is copied verbatim by a small base LM).
    let prev = prev.trim();
    let notes = if prev.is_empty() { String::new() } else { format!("Your notes so far: {prev}\n") };
    format!("{HEADER}{notes}New moves: {chunk}\n{NOTES_PROMPT}\nNotes:")
}

/// The WRONG-GAME donors: up to 3 fixed derangements within each
/// (game kind, cut) group. `donors[i]` lists game `i`'s donors, one per
/// derangement (fewer if the group is smaller than 4; none for a group of
/// one). Derangement `k` is a cyclic shift by `k` over a seeded order of
/// the group, so it never pairs a game with itself.
pub fn derangements(games: &[(GameKind, usize)], seed: u64) -> Vec<Vec<usize>> {
    let mut groups: HashMap<(GameKind, usize), Vec<usize>> = HashMap::new();
    for (i, g) in games.iter().enumerate() { groups.entry(*g).or_default().push(i); }
    let mut donors = vec![Vec::new(); games.len()];
    let mut keys: Vec<_> = groups.keys().copied().collect();
    keys.sort();
    for key in keys {
        let mut order = groups[&key].clone();
        Rng::keyed(seed, 7, key.1 as u64 * 2 + key.0 as u64).shuffle(&mut order);
        let m = order.len();
        for k in 1..=3.min(m.saturating_sub(1)) {
            for (j, &g) in order.iter().enumerate() { donors[g].push(order[(j + k) % m]); }
        }
    }
    donors
}

// ---------------------------------------------------------------- scoring

use modgrad_transformer::model::GptModel;
use modgrad_transformer::seq::LayerCache;

/// Run `toks` through the model on top of `caches` (in place); the
/// log-softmax of the last row's logits.
pub fn advance(model: &GptModel, caches: &mut [LayerCache], toks: &[u32]) -> Vec<f32> {
    assert!(!toks.is_empty(), "advance: no tokens");
    let d = model.config.model_dim.get();
    let vocab = model.config.vocab_size.get();
    let mut h = model.embed_seq(toks);
    for (i, blk) in model.blocks.iter().enumerate() {
        blk.forward_incremental(&mut h, &model.rope, &model.lambdas, &mut caches[i], None);
    }
    let (logits, _) = model.logits_rows(&h, &[h.len() / d - 1]);
    let row = &logits[..vocab];
    let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let lse = m + row.iter().map(|x| (x - m).exp()).sum::<f32>().ln();
    row.iter().map(|x| x - lse).collect()
}

/// Mean log-probability of each continuation after `prompt`, continuing
/// from the context's `caches` (left untouched). The same numbers as
/// `FrozenLm::score_cached`, but candidates sharing a token prefix share
/// its forward pass (a trie): " white pawn" … " white king" cost one pass
/// for " white", not six. Continuations must be non-empty.
pub fn score_trie(model: &GptModel, caches: &[LayerCache], prompt: &[u32], conts: &[Vec<u32>]) -> Vec<f32> {
    assert!(conts.iter().all(|c| !c.is_empty()), "score_trie: empty continuation");
    let mut cs = caches.to_vec();
    let dist = advance(model, &mut cs, prompt);
    let mut total = vec![0.0f32; conts.len()];
    let idx: Vec<usize> = (0..conts.len()).collect();
    trie(model, &cs, &dist, 0, &idx, conts, &mut total);
    total.iter().zip(conts).map(|(t, c)| t / c.len() as f32).collect()
}

fn trie(model: &GptModel, caches: &[LayerCache], dist: &[f32], depth: usize, idx: &[usize], conts: &[Vec<u32>], total: &mut [f32]) {
    for &i in idx { total[i] += dist[conts[i][depth] as usize]; }
    let mut groups: Vec<(u32, Vec<usize>)> = Vec::new();
    for &i in idx.iter().filter(|&&i| conts[i].len() > depth + 1) {
        let t = conts[i][depth];
        match groups.iter_mut().find(|g| g.0 == t) { Some(g) => g.1.push(i), None => groups.push((t, vec![i])) }
    }
    for (t, g) in groups {
        let mut cs = caches.to_vec();
        let next = advance(model, &mut cs, &[t]);
        trie(model, &cs, &next, depth + 1, &g, conts, total);
    }
}

// ---------------------------------------------------------------- transpositions

/// Zobrist key of a position (placement, side to move, castling, legal en
/// passant).
pub fn position_key(pos: &Chess) -> u64 { u64::from(pos.zobrist_hash::<Zobrist64>(EnPassantMode::Legal)) }

/// A transposition pair: two store games reaching the identical position
/// at `ply` by different move orders.
#[derive(Clone, Debug, Serialize)]
pub struct TransPair { pub a: usize, pub b: usize, pub ply: usize, pub key: u64 }

/// Search the store for pairs at the given plies: games whose positions at
/// `ply` hash equal, whose move lists up to `ply` differ, and whose
/// position is not over. One pair per distinct position (so no opening
/// line counts many times); returns at most `want`, in a seeded order, and
/// the count found per ply. `games[i]` are replayed moves.
pub fn transposition_pairs(games: &[Vec<Move>], plies: &[usize], want: usize, seed: u64) -> (Vec<TransPair>, Vec<(usize, usize)>) {
    let mut found = Vec::new();
    let mut per_ply = Vec::new();
    for &ply in plies {
        let mut by_key: HashMap<u64, Vec<usize>> = HashMap::new();
        for (i, mv) in games.iter().enumerate() {
            if !reaches_cut(mv, ply) { continue; }
            by_key.entry(position_key(&position_after(mv, ply))).or_default().push(i);
        }
        let mut keys: Vec<u64> = by_key.keys().copied().collect();
        keys.sort_unstable();
        let mut n = 0;
        for key in keys {
            let g = &by_key[&key];
            if g.len() < 2 { continue; }
            let a = g[0];
            if let Some(&b) = g[1..].iter().find(|&&b| games[b][..ply] != games[a][..ply]) {
                found.push(TransPair { a, b, ply, key });
                n += 1;
            }
        }
        per_ply.push((ply, n));
    }
    Rng::keyed(seed, 11, 0).shuffle(&mut found);
    found.truncate(want);
    (found, per_ply)
}

/// Re-age an item for another history reaching the same position (a
/// transposition partner): same question and answer, the partner's bin.
pub fn reaged(item: &Item, moves: &[Move], cut: usize) -> Item {
    let last = last_changes(moves);
    let sqs: Vec<Square> = item.squares.iter().map(|s| s.parse().unwrap()).collect();
    let a = squares_age(&last, &sqs, cut);
    Item { age: a, bin: if item.qkind == QKind::Move { Bin::Na } else { Bin::from_age(a) }, ..item.clone() }
}

// ---------------------------------------------------------------- tests

#[cfg(test)]
mod tests {
    use super::*;
    use shakmaty::Board;

    const STORE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data/lichess/recall_store_100000_0.jsonl");

    fn store() -> Option<Vec<(String, String, String)>> {
        let p = std::path::Path::new(STORE);
        if !p.exists() { eprintln!("no store at {STORE}: real-game checks skipped"); return None; }
        Some(read_store(p).unwrap())
    }

    /// Replay the chunk text itself (SAN parsed back) to the cut position.
    fn replay_chunks(chunks: &[String]) -> Chess {
        let mut pos = Chess::default();
        for c in chunks {
            for tok in c.split_whitespace() {
                if tok.ends_with('.') { continue; }
                let san = SanPlus::from_ascii(tok.as_bytes()).unwrap_or_else(|e| panic!("{tok}: {e}"));
                let m = san.san.to_move(&pos).unwrap_or_else(|e| panic!("{tok} illegal: {e}"));
                pos.play_unchecked(m);
            }
        }
        pos
    }

    fn sample(n: usize) -> Vec<Prepared> {
        let s = store();
        build(s.as_deref(), n, &[40, 60, 80], 0).0
    }

    #[test]
    fn every_answer_rederived_by_replaying_the_moves() {
        let ps = sample(30);
        assert!(ps.iter().any(|p| p.game.kind == GameKind::Random));
        let mut n = 0;
        for p in &ps {
            let pos = replay_chunks(&p.chunks);
            assert_eq!(fen_of(&pos), *p.fens.last().unwrap(), "{}", p.game.id);
            assert_eq!(p.chunks.len(), n_chunks(p.game.cut));
            assert_eq!(p.items.len(), PER_GAME, "{}", p.game.id);
            for it in &p.items {
                assert_eq!(derive_answer(&pos, &it.ask), it.answer(), "{} {:?}", p.game.id, it.ask);
                if let Ask::Legal { san } = &it.ask {
                    assert!(!san.contains('+') && !san.contains('#'));
                    // An illegal move is still a move of a piece the side to move has.
                    if it.gold == 1 { let s = San::from_ascii(san.as_bytes()).unwrap(); assert!(matches!(s, San::Normal { .. })); }
                }
                if let Ask::Where { piece } = &it.ask {
                    assert_eq!(pos.board().by_piece(piece_of_name(piece).unwrap()).count(), 1);
                    let distinct: std::collections::HashSet<_> = it.candidates.iter().collect();
                    assert_eq!(distinct.len(), 4);
                }
                n += 1;
            }
        }
        assert!(n >= 30 * 20);
    }

    /// Age from a brute-force replay per ply (a fresh replay for every
    /// ply), compared with the incremental `last_changes`.
    #[test]
    fn age_bins_match_the_move_history() {
        for p in sample(20) {
            let boards: Vec<Board> = (0..=p.game.cut).map(|k| position_after(&p.game.moves, k).board().clone()).collect();
            // independent of chunk_of: the last chunk holds every ply from (n-1)·10 on
            let n = (p.game.cut / CHUNK).max(1);
            let brute_age = |sq: Square| -> Option<usize> {
                (0..p.game.cut).rev().find(|&i| boards[i].piece_at(sq) != boards[i + 1].piece_at(sq))
                    .map(|i| n - 1 - if i >= (n - 1) * CHUNK { n - 1 } else { i / CHUNK })
            };
            for it in &p.items {
                if it.qkind == QKind::Move { assert_eq!(it.bin, Bin::Na); continue; }
                let want = it.squares.iter().filter_map(|s| brute_age(s.parse().unwrap())).min();
                assert_eq!(it.age, want, "{} {:?}", p.game.id, it.ask);
                assert_eq!(it.bin, Bin::from_age(want));
                if it.bin == Bin::Untouched {
                    for s in &it.squares {
                        let sq: Square = s.parse().unwrap();
                        assert!(boards.iter().all(|b| b.piece_at(sq) == boards[0].piece_at(sq)));
                    }
                }
            }
        }
        // A hand-checked game: 1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. O-O ... to ply 20.
        let uci = "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 e1g1 g8f6 d2d3 f8e7 c2c3 e8g8 b1d2 d7d6 f1e1 c8g4 h2h3 g4h5 b5a4 f6d7";
        let moves = replay_uci(uci);
        assert_eq!(moves.len(), 20);
        let last = last_changes(&moves);
        let sq = |s: &str| -> Square { s.parse().unwrap() };
        assert_eq!(square_age(&last, sq("e4"), 20), Some(1)); // ply 0, chunk 0
        assert_eq!(square_age(&last, sq("h1"), 20), Some(1)); // castling rook, ply 6
        assert_eq!(square_age(&last, sq("f1"), 20), Some(0)); // Re1 leaves f1 at ply 14
        assert_eq!(square_age(&last, sq("d7"), 20), Some(0)); // Nd7 at ply 19
        assert_eq!(square_age(&last, sq("a2"), 20), None);
    }

    #[test]
    fn no_answer_in_the_prompt_under_none_or_memory() {
        let words = |s: &str| -> Vec<String> {
            s.split(|c: char| !c.is_ascii_alphanumeric()).filter(|w| !w.is_empty()).map(|w| w.to_lowercase()).collect()
        };
        for p in sample(20) {
            let sans: std::collections::HashSet<&str> = p.sans.iter().map(|s| s.as_str()).collect();
            let none = context(&p, Condition::None, None);
            let oracle = context(&p, Condition::Memory, Some(p.fens.last().unwrap()));
            assert_eq!(none, HEADER);
            for it in &p.items {
                let prompt = question_prompt(it);
                let ans_words = words(it.answer());
                // The question and its frame (all a NONE reader sees besides
                // the header) never contain the gold answer…
                for text in [&none, &prompt] {
                    let w = words(text);
                    assert!(!ans_words.iter().all(|a| w.contains(a)), "answer {:?} in {text:?}", it.answer());
                }
                // …nor a move of the game, except the move a `legal` question asks about.
                for tok in none.split_whitespace().chain(prompt.split_whitespace()) {
                    let t = tok.trim_end_matches('?');
                    if let Ask::Legal { san } = &it.ask { if t == san { continue; } }
                    // A square named by the question is not a move, even if
                    // a pawn once moved there ("e4").
                    if t.parse::<Square>().is_ok() { continue; }
                    assert!(!sans.contains(t), "move {t} in {prompt:?}");
                }
                // The oracle memory (a FEN) carries the state but no move and
                // no answer word.
                // (The en passant field, a bare square, is not a move.)
                let fen = p.fens.last().unwrap();
                for (f, tok) in fen.split(' ').enumerate() { assert!(f == 3 || !sans.contains(tok), "move {tok} in the memory"); }
                let w = words(&oracle);
                assert!(!ans_words.iter().all(|a| w.contains(a)), "answer {:?} in {oracle:?}", it.answer());
            }
        }
    }

    #[test]
    fn derangements_never_pair_a_game_with_itself() {
        for m in 1..80 {
            let games: Vec<(GameKind, usize)> = (0..m).map(|i| (if i % 2 == 0 { GameKind::Real } else { GameKind::Random }, [40, 60, 80][i % 3])).collect();
            for seed in 0..3 {
                let d = derangements(&games, seed);
                for (i, ds) in d.iter().enumerate() {
                    let distinct: std::collections::HashSet<_> = ds.iter().collect();
                    assert_eq!(distinct.len(), ds.len(), "repeated donor");
                    for &j in ds { assert_ne!(i, j); assert_eq!(games[i], games[j], "donor of another kind or cut"); }
                    let group = games.iter().filter(|g| **g == games[i]).count();
                    assert_eq!(ds.len(), 3.min(group - 1));
                }
                // Each derangement is a permutation (every game donates once).
                for k in 0..3 {
                    let mut seen = vec![0; m];
                    for ds in &d { if let Some(&j) = ds.get(k) { seen[j] += 1; } }
                    assert!(seen.iter().all(|&c| c <= 1));
                }
            }
        }
        // The registered layout: 200 + 200 games, cuts 67/67/66: 3 donors each.
        let games: Vec<(GameKind, usize)> = [GameKind::Real, GameKind::Random].iter().flat_map(|&k| (0..200).map(move |i| (k, cut_of(i, &[40, 60, 80])))).collect();
        assert!(derangements(&games, 0).iter().all(|d| d.len() == 3));
    }

    #[test]
    fn on_sampling_ratio_holds_and_legal_is_balanced() {
        let (ps, stats, _) = build(None, 200, &[40, 60, 80], 0);
        let on: Vec<&Item> = ps.iter().flat_map(|p| &p.items).filter(|i| i.qkind == QKind::On).collect();
        let empty = on.iter().filter(|i| i.gold == 0).count();
        assert!(on.len() >= 200 * (N_ON_EMPTY + N_ON_OCC));
        assert!((empty as f64 - on.len() as f64 / 4.0).abs() <= 1.0, "{empty} empty of {}", on.len());
        let legal: Vec<&Item> = ps.iter().flat_map(|p| &p.items).filter(|i| i.qkind == QKind::Legal).collect();
        assert_eq!(legal.iter().filter(|i| i.gold == 0).count() * 2, legal.len());
        // amendment 3: the side to move is balanced across games
        let white = ps.iter().filter(|p| p.game.cut % 2 == 0).count();
        assert!((white as f64 / ps.len() as f64 - 0.5).abs() <= 0.05, "white to move in {white} of {}", ps.len());
        // amendment 4: castle answers are balanced where asked
        let castle: Vec<&Item> = ps.iter().flat_map(|p| &p.items).filter(|i| i.qkind == QKind::Castle).collect();
        let yes = castle.iter().filter(|i| i.gold == 0).count();
        assert!(!castle.is_empty() && (yes as f64 / castle.len() as f64 - 0.5).abs() <= 0.1, "castle yes {yes} of {}", castle.len());
        eprintln!("{stats:?}");
    }

    #[test]
    fn random_games_are_legal_and_balanced() {
        let (gs, rejected) = random_games(30, &[40, 60, 80], 5);
        eprintln!("rejected {rejected}");
        for (i, g) in gs.iter().enumerate() {
            assert_eq!(g.cut, cut_of(i, &[40, 60, 80]));
            assert_eq!(g.moves.len(), g.cut);
            assert!(reaches_cut(&g.moves, g.cut));
        }
        let (again, _) = random_games(30, &[40, 60, 80], 5);
        assert!(gs.iter().zip(&again).all(|(a, b)| a.moves == b.moves), "not reproducible");
    }

    #[test]
    fn bins_reach_400_per_game_kind_in_the_full_config() {
        let s = store();
        let (ps, _, _) = build(s.as_deref(), 200, &[40, 60, 80], 0);
        assert!(ps.iter().all(|p| p.items.len() == PER_GAME), "a game without {PER_GAME} items");
        for kind in [GameKind::Real, GameKind::Random] {
            if kind == GameKind::Real && s.is_none() { continue; }
            let items: Vec<&Item> = ps.iter().filter(|p| p.game.kind == kind).flat_map(|p| &p.items).collect();
            for b in BINS {
                let n = items.iter().filter(|i| i.bin == b).count();
                assert!(n >= 400, "{kind:?} bin {}: {n}", b.label());
            }
        }
    }

    #[test]
    fn real_games_are_heldout_and_balanced() {
        let Some(s) = store() else { return };
        let gs = real_games(&s, 200, &[40, 60, 80], 0);
        assert_eq!(gs.len(), 200);
        let held: std::collections::HashSet<&str> = s.iter().filter(|g| g.1 == "heldout").map(|g| g.0.as_str()).collect();
        let ids: std::collections::HashSet<&str> = gs.iter().map(|g| g.id.as_str()).collect();
        assert_eq!(ids.len(), 200);
        assert!(gs.iter().all(|g| held.contains(g.id.as_str())));
        // base cuts 67/67/66, each split between +0 and +1 ply (amendment 3)
        for (c, want) in [(40, 67), (60, 67), (80, 66)] { assert_eq!(gs.iter().filter(|g| g.cut - g.cut % 2 == c).count(), want); }
    }

    /// The trie scorer gives what a full forward over context + prompt +
    /// candidate gives (tiny model).
    #[test]
    fn trie_scoring_matches_full_forward() {
        use modgrad_transformer::seq::{tiny_llama_model, Segment};
        let model = tiny_llama_model(5);
        let vocab = model.config.vocab_size.get();
        let ctx: Vec<u32> = vec![3, 17, 42, 8, 1];
        let prompt: Vec<u32> = vec![22, 9, 4];
        let conts: Vec<Vec<u32>> = vec![vec![4], vec![11, 30], vec![11, 31], vec![11, 30, 7], vec![2, 7, 40], vec![2]];
        let mut caches = vec![LayerCache::default(); model.blocks.len()];
        advance(&model, &mut caches, &ctx);
        let got = score_trie(&model, &caches, &prompt, &conts);
        for (c, g) in conts.iter().zip(&got) {
            let toks: Vec<u32> = ctx.iter().chain(&prompt).chain(c).copied().collect();
            let mut h = model.embed_seq(&toks);
            for blk in &model.blocks { blk.forward_seq(&mut h, &[Segment { start: 0, len: toks.len() }], &model.rope, &model.lambdas, None); }
            let at = ctx.len() + prompt.len();
            let rows: Vec<usize> = (0..c.len()).map(|j| at + j - 1).collect();
            let (lg, _) = model.logits_rows(&h, &rows);
            let want = lg.chunks(vocab).zip(c).map(|(row, &t)| {
                let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                row[t as usize] - (m + row.iter().map(|x| (x - m).exp()).sum::<f32>().ln())
            }).sum::<f32>() / c.len() as f32;
            assert!((g - want).abs() < 1e-4, "{c:?}: {g} vs {want}");
        }
    }

    #[test]
    fn transposition_pairs_reach_one_position_by_different_orders() {
        // Two hand-made move orders of the same position, plus a third game.
        let a = replay_uci("g1f3 g8f6 b1c3 b8c6 e2e4 e7e5");
        let b = replay_uci("b1c3 b8c6 g1f3 g8f6 e2e4 e7e5");
        let c = replay_uci("e2e4 e7e5 g1f3 b8c6 f1c4 g8f6");
        let (pairs, per) = transposition_pairs(&[a.clone(), b.clone(), c], &[6], 10, 0);
        assert_eq!(per, vec![(6, 1)]);
        assert_eq!(pairs.len(), 1);
        let p = &pairs[0];
        assert_ne!(a[..6], b[..6]);
        assert_eq!(fen_of(&position_after(&a, 6)), fen_of(&position_after(&b, 6)));
        assert_eq!((p.a.min(p.b), p.a.max(p.b)), (0, 1));
    }
}
