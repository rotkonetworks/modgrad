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
