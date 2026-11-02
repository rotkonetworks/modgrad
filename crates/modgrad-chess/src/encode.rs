//! Board encoder: position -> 64 square tokens + meta features.
//!
//! Two frames:
//! * **Absolute** (`pov = false`): square 0 = a1, White pieces are "first".
//! * **POV** (`pov = true`, Lc0/Queen style): the board is mirrored vertically
//!   and colours swapped when Black is to move, so the side to move always
//!   plays "up" the board and its pieces use the "own" token ids. Castling
//!   rights are reordered to (own K, own Q, opp K, opp Q). This matches the
//!   POV move vocabulary in [`crate::vocab`].
//!
//! Square token ids: 0 = empty, 1..=6 = first-colour P N B R Q K
//! (White in absolute frame, side-to-move in POV frame), 7..=12 = second colour.
//!
//! [`EncodedBoard::to_tokens`] produces one flat sequence of 69 tokens with
//! disjoint id ranges so a single embedding table of size [`TOKEN_VOCAB`] works:
//!
//! | slot  | content                        | id range        |
//! |-------|--------------------------------|-----------------|
//! | 0..64 | square tokens (a1..h8)         | 0..13           |
//! | 64    | side to move (abs: 0=W,1=B; POV: colour of the real mover) | 13..15 |
//! | 65    | castling bitmask (4 bits)      | 15..31          |
//! | 66    | en-passant file, 8 = none      | 31..40          |
//! | 67    | halfmove clock, clamped 0..100 | 40..141         |
//! | 68    | repetition count, clamped 0..2 | 141..144        |

use serde::{Deserialize, Serialize};
use shakmaty::{
    Bitboard, Board, CastlingMode, CastlingSide, Chess, Color, EnPassantMode, Piece, Position,
    Role, Setup, Square, fen::Fen,
};
use std::num::NonZeroU32;

pub const NUM_TOKENS: usize = 69;
pub const TOKEN_VOCAB: u32 = 144;
const OFF_STM: u32 = 13;
const OFF_CASTLE: u32 = 15;
const OFF_EP: u32 = 31;
const OFF_HALF: u32 = 40;
const OFF_REP: u32 = 141;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EncodedBoard {
    pub squares: Vec<u8>,
    /// Real colour to move (0 = White, 1 = Black), in both frames.
    pub side_to_move: u8,
    /// Absolute: [W-K, W-Q, B-K, B-Q]; POV: [own-K, own-Q, opp-K, opp-Q].
    pub castling: [bool; 4],
    /// En-passant target file (0..8), only when an en-passant capture is legal.
    pub ep_file: Option<u8>,
    pub halfmove: u32,
    pub fullmove: u32,
    /// How many times this position occurred before (0, 1, 2+); supplied by the caller (env tracks history).
    pub repetitions: u8,
    pub pov: bool,
}

fn piece_token(p: Piece, first: Color) -> u8 {
    let r = p.role as u8; // 1..=6
    if p.color == first { r } else { r + 6 }
}

fn token_piece(t: u8, first: Color) -> Option<Piece> {
    if t == 0 {
        return None;
    }
    let (color, r) = if t <= 6 { (first, t) } else { (!first, t - 6) };
    let role = match r {
        1 => Role::Pawn,
        2 => Role::Knight,
        3 => Role::Bishop,
        4 => Role::Rook,
        5 => Role::Queen,
        6 => Role::King,
        _ => return None,
    };
    Some(Piece { color, role })
}

/// Encode a position. `repetitions` = prior occurrences of this position.
pub fn encode(pos: &Chess, repetitions: u8, pov: bool) -> EncodedBoard {
    let mut setup = pos.to_setup(EnPassantMode::Legal);
    let stm = pos.turn();
    let flip = pov && stm == Color::Black;
    if flip {
        setup.mirror(); // mirrors board, swaps colours, turn, castling, ep
    }
    let first = Color::White; // after mirroring, the mover is White
    let mut squares = vec![0u8; 64];
    for (sq, p) in setup.board.clone() {
        squares[sq as usize] = piece_token(p, first);
    }
    let cr = setup.castling_rights;
    let castling = [
        cr.contains(Square::H1),
        cr.contains(Square::A1),
        cr.contains(Square::H8),
        cr.contains(Square::A8),
    ];
    EncodedBoard {
        squares,
        side_to_move: if stm == Color::White { 0 } else { 1 },
        castling,
        ep_file: setup.ep_square.map(|s| s.file() as u8),
        halfmove: pos.halfmoves(),
        fullmove: pos.fullmoves().get(),
        repetitions: repetitions.min(2),
        pov,
    }
}

/// Encode from a FEN string.
pub fn encode_fen(fen: &str, pov: bool) -> Result<EncodedBoard, String> {
    Ok(encode(&parse_fen(fen)?, 0, pov))
}

/// Parse a FEN (standard castling) into a position.
pub fn parse_fen(fen: &str) -> Result<Chess, String> {
    let f: Fen = fen.parse().map_err(|e| format!("{e}"))?;
    f.into_position(CastlingMode::Standard).map_err(|e| format!("{e}"))
}

/// FEN of a position (legal en-passant squares only).
pub fn to_fen(pos: &Chess) -> String {
    Fen::from_position(pos, EnPassantMode::Legal).to_string()
}

impl EncodedBoard {
    /// Flat token sequence (see module docs).
    pub fn to_tokens(&self) -> Vec<u32> {
        let mut t: Vec<u32> = self.squares.iter().map(|&s| s as u32).collect();
        t.push(OFF_STM + self.side_to_move as u32);
        let mask = self.castling.iter().enumerate().fold(0u32, |a, (i, &b)| a | ((b as u32) << i));
        t.push(OFF_CASTLE + mask);
        t.push(OFF_EP + self.ep_file.map(|f| f as u32).unwrap_or(8));
        t.push(OFF_HALF + self.halfmove.min(100));
        t.push(OFF_REP + self.repetitions.min(2) as u32);
        t
    }

    /// Reconstruct the position (inverse of [`encode`]).
    pub fn decode(&self) -> Result<Chess, String> {
        let flip = self.pov && self.side_to_move == 1;
        let mut board = Board::empty();
        for (i, &t) in self.squares.iter().enumerate() {
            if let Some(p) = token_piece(t, Color::White) {
                board.set_piece_at(Square::new(i as u32), p);
            }
        }
        let mut cr = Bitboard::EMPTY;
        for (i, sq) in [Square::H1, Square::A1, Square::H8, Square::A8].into_iter().enumerate() {
            if self.castling[i] {
                cr.add(sq);
            }
        }
        // In the (possibly mirrored) frame, the mover is White if flipped or real White.
        let turn_in_frame = if flip || self.side_to_move == 0 { Color::White } else { Color::Black };
        let ep_rank = if turn_in_frame == Color::White { 5 } else { 2 };
        let mut setup = Setup::empty();
        setup.board = board;
        setup.turn = turn_in_frame;
        setup.castling_rights = cr;
        setup.ep_square = self.ep_file.map(|f| Square::new(ep_rank * 8 + f as u32));
        setup.halfmoves = self.halfmove;
        setup.fullmoves = NonZeroU32::new(self.fullmove.max(1)).unwrap();
        if flip {
            setup.mirror();
        }
        setup.position::<Chess>(CastlingMode::Standard).map_err(|e| format!("{e}"))
    }

    /// Castling side helper for consumers of the POV frame.
    pub fn has_castle(&self, own: bool, side: CastlingSide) -> bool {
        let base = if own { 0 } else { 2 };
        self.castling[base + if side == CastlingSide::KingSide { 0 } else { 1 }]
    }
}

// ---------------------------------------------------------------------------
// Lc0 classical 112-plane input
// ---------------------------------------------------------------------------
//
// Mirrors `encode_classical_112_planes` / `_build_boards` in `utils/lc0_planes.py`
// of the Queen HCE-4 release (`princeton-nlp/queen_hce-4`), which is the same
// logic as `_encode_classical_112_planes` in its `lc0/hf_model.py`. The token
// encoder above is a different representation (69 tokens, no history); this
// builder is what Leela-style networks consume.
//
// Layout (`[112][64]`, row-major, square index in the POV frame: the board is
// mirrored vertically when Black is to move, `sq ^ 56`):
// * history slot `s` in 0..8 (0 = current position), base `13*s`:
//   `+0..6` side-to-move's P N B R Q K, `+6..12` opponent's, `+12` filled with
//   ones if that position occurred earlier in the supplied board list.
//   "Side to move" is the *current* position's mover for every slot.
// * When the list runs out: if its oldest board is the standard start position
//   the remaining slots stay zero; otherwise the oldest board is repeated in every
//   remaining slot, each with the en-passant "un-push" synthesis (the pawn that
//   just double-pushed is put back on its origin square).
// * 104 own queenside castling, 105 own kingside, 106 opponent queenside,
//   107 opponent kingside, 108 ones if Black to move, 109 the raw halfmove clock
//   (not normalised), 110 zero, 111 ones.

/// Number of Lc0 classical input planes.
pub const LC0_PLANES: usize = 112;
/// Length of one flattened `[112][64]` plane stack.
pub const LC0_PLANES_LEN: usize = LC0_PLANES * 64;

/// Repetition key: board, turn, castling, legal-only en passant (the first four
/// FEN fields, as `_position_key` with `en_passant="legal"`).
fn lc0_position_key(pos: &Chess) -> String {
    let fen = Fen::from_position(pos, EnPassantMode::Legal).to_string();
    fen.split(' ').take(4).collect::<Vec<_>>().join(" ")
}

fn lc0_oriented(sq: Square, pov: Color) -> usize {
    let s = sq as usize;
    if pov == Color::White { s } else { s ^ 56 }
}

/// Build the 112 Lc0 planes from a board list, oldest first, last = current
/// position. Repetition counts run over the whole list (not just the last 8).
///
/// The en-passant square used by the history synthesis is the *raw* one
/// (`EnPassantMode::Always`: set after every double push, or as given in a FEN),
/// matching python-chess's `Board.ep_square`.
pub fn lc0_planes(boards: &[Chess]) -> Vec<f32> {
    assert!(!boards.is_empty(), "lc0_planes: empty board list");
    let mut planes = vec![0.0f32; LC0_PLANES_LEN];
    // `_build_repetition_counts`: prior occurrences of each board's key.
    let mut seen: std::collections::HashMap<String, u32> = std::collections::HashMap::new();
    let reps: Vec<u32> = boards
        .iter()
        .map(|b| {
            let c = seen.entry(lc0_position_key(b)).or_insert(0);
            let r = *c;
            *c += 1;
            r
        })
        .collect();
    let current = boards.last().unwrap();
    let pov = current.turn();
    let start_key = lc0_position_key(&Chess::default());
    let roles = [Role::Pawn, Role::Knight, Role::Bishop, Role::Rook, Role::Queen, Role::King];

    for slot in 0..8usize {
        let n = boards.len() as isize;
        let idx = n - 1 - slot as isize;
        let (board, rep, synthetic) = if idx < 0 {
            if lc0_position_key(&boards[0]) == start_key {
                break;
            }
            (&boards[0], reps[0], true)
        } else {
            (&boards[idx as usize], reps[idx as usize], false)
        };
        let base = slot * 13;
        let b = board.board();
        for (off, &role) in roles.iter().enumerate() {
            for sq in b.by_piece(Piece { color: pov, role }) {
                planes[(base + off) * 64 + lc0_oriented(sq, pov)] = 1.0;
            }
            for sq in b.by_piece(Piece { color: !pov, role }) {
                planes[(base + 6 + off) * 64 + lc0_oriented(sq, pov)] = 1.0;
            }
        }
        if rep >= 1 {
            planes[(base + 12) * 64..(base + 13) * 64].fill(1.0);
        }
        if synthetic {
            // `_apply_fen_only_en_passant_synthesis`.
            if let Some(ep) = board.ep_square(EnPassantMode::Always) {
                let e = ep as i32;
                let (moved, cur, prev) = if board.turn() == Color::White {
                    (Color::Black, e - 8, e + 8)
                } else {
                    (Color::White, e + 8, e - 8)
                };
                let plane = base + if moved == pov { 0 } else { 6 };
                planes[plane * 64 + lc0_oriented(Square::new(cur as u32), pov)] = 0.0;
                planes[plane * 64 + lc0_oriented(Square::new(prev as u32), pov)] = 1.0;
            }
        }
    }

    let aux = 13 * 8;
    let cs = current.castles();
    let fill = |planes: &mut [f32], p: usize, v: f32| planes[p * 64..(p + 1) * 64].fill(v);
    if cs.has(pov, CastlingSide::QueenSide) {
        fill(&mut planes, aux, 1.0);
    }
    if cs.has(pov, CastlingSide::KingSide) {
        fill(&mut planes, aux + 1, 1.0);
    }
    if cs.has(!pov, CastlingSide::QueenSide) {
        fill(&mut planes, aux + 2, 1.0);
    }
    if cs.has(!pov, CastlingSide::KingSide) {
        fill(&mut planes, aux + 3, 1.0);
    }
    if pov == Color::Black {
        fill(&mut planes, aux + 4, 1.0);
    }
    fill(&mut planes, aux + 5, current.halfmoves() as f32);
    fill(&mut planes, aux + 7, 1.0);
    planes
}

/// Planes for `fen` with `history` = prior positions as FENs, oldest first,
/// excluding `fen` itself (the form Queen's runner passes; `_build_boards` with a
/// FEN list). An empty history synthesises the history planes from `fen`.
pub fn lc0_planes_fen(fen: &str, history: &[&str]) -> Result<Vec<f32>, String> {
    let mut boards = Vec::with_capacity(history.len() + 1);
    for h in history.iter().filter(|h| !h.is_empty()) {
        boards.push(parse_fen(h)?);
    }
    boards.push(parse_fen(fen)?);
    Ok(lc0_planes(&boards))
}

/// Planes after replaying UCI `plies` from `root_fen` (the `(start_fen, moves)`
/// form, `_build_history_boards`): the root and every intermediate position are
/// history, the position after the last ply is current.
pub fn lc0_planes_plies(root_fen: &str, plies: &[&str]) -> Result<Vec<f32>, String> {
    let mut pos = parse_fen(root_fen)?;
    let mut boards = vec![pos.clone()];
    for p in plies {
        let m = crate::parse_uci(&pos, p).ok_or_else(|| format!("illegal or bad UCI ply {p}"))?;
        pos.play_unchecked(m);
        boards.push(pos.clone());
    }
    Ok(lc0_planes(&boards))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vocab;
    use rand::{Rng, SeedableRng, rngs::StdRng};

    const FENS: &[&str] = &[
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
        "r3k2r/8/8/8/8/8/8/R3K2R b Kq - 5 20",
        "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
        "8/8/8/8/3pP3/8/8/4K2k b - e3 0 40",
    ];

    #[test]
    fn roundtrip_fixed() {
        for fen in FENS {
            for pov in [false, true] {
                let pos = parse_fen(fen).unwrap();
                let e = encode(&pos, 0, pov);
                assert_eq!(e.to_tokens().len(), NUM_TOKENS);
                assert!(e.to_tokens().iter().all(|&t| t < TOKEN_VOCAB));
                let back = e.decode().unwrap();
                assert_eq!(to_fen(&back), to_fen(&pos), "fen={fen} pov={pov}");
            }
        }
    }

    /// Start position with no history: slot 0 only (the start-position break),
    /// own pawns on rank 2, all-ones plane 111. After 1.e4 (Black to move) the
    /// board is mirrored, and the history slot holds the start position.
    #[test]
    fn lc0_planes_start_and_mirror() {
        let p = lc0_planes_fen(FENS[0], &[]).unwrap();
        let at = |p: &[f32], plane: usize, sq: usize| p[plane * 64 + sq];
        assert!((8..16).all(|s| at(&p, 0, s) == 1.0));
        assert!((48..56).all(|s| at(&p, 6, s) == 1.0));
        assert!(p[13 * 64..104 * 64].iter().all(|&x| x == 0.0));
        assert!((104..108).all(|pl| at(&p, pl, 0) == 1.0));
        assert_eq!(at(&p, 108, 0), 0.0);
        assert_eq!(at(&p, 111, 63), 1.0);
        let q = lc0_planes_plies(FENS[0], &["e2e4"]).unwrap();
        // Black to move: own (black) pawns appear on POV rank 2.
        assert!((8..16).all(|s| at(&q, 0, s) == 1.0));
        // Opponent's e-pawn on e4 -> POV square e5 (4*8+4 = 36).
        assert_eq!(at(&q, 6, 36), 1.0);
        // Slot 1 = start position from Black's view: opponent pawn back on e2 -> POV e7.
        assert_eq!(at(&q, 13 + 6, 52), 1.0);
        assert_eq!(at(&q, 108, 0), 1.0);
    }

    #[test]
    fn ep_legal_only() {
        let e = encode_fen(FENS[3], false).unwrap();
        assert_eq!(e.ep_file, Some(5));
        let e = encode_fen(FENS[4], true).unwrap();
        assert_eq!(e.ep_file, Some(4)); // d4xe3 legal for black
    }

    /// Black to move in POV == White to move in the colour-mirrored position.
    #[test]
    fn pov_mirror_consistency_and_moves() {
        let mut rng = StdRng::seed_from_u64(3);
        for _ in 0..100 {
            let mut pos = Chess::default();
            for _ in 0..rng.random_range(1..80) {
                let ms = pos.legal_moves();
                if ms.is_empty() {
                    break;
                }
                pos.play_unchecked(ms[rng.random_range(0..ms.len())]);
            }
            let e = encode(&pos, 0, true);
            assert_eq!(to_fen(&e.decode().unwrap()), to_fen(&pos));
            if pos.turn() == Color::Black {
                let mirrored: Chess = pos
                    .to_setup(EnPassantMode::Legal)
                    .into_mirrored()
                    .position(CastlingMode::Standard)
                    .unwrap();
                let em = encode(&mirrored, 0, true);
                assert_eq!(e.squares, em.squares);
                assert_eq!(e.castling, em.castling);
                assert_eq!(e.ep_file, em.ep_file);
                // Move indices agree under the mirror.
                let mut a: Vec<u16> = vocab::legal_indexed(&pos).into_iter().map(|x| x.0).collect();
                let mut b: Vec<u16> = vocab::legal_indexed(&mirrored).into_iter().map(|x| x.0).collect();
                a.sort();
                b.sort();
                assert_eq!(a, b);
            }
        }
    }
}
