//! Fixed move vocabulary (policy index).
//!
//! Composition follows Lc0's 1858-entry policy space; the *ordering* is ours
//! and is NOT index-compatible with Lc0's table.
//!
//! * Moves are always expressed from the side to move's point of view: when
//!   Black is to move, both squares are mirrored vertically (rank r -> 7-r)
//!   before lookup, so "own pawns move up the board".
//! * Indices `0..1792`: every (from, to) pair reachable by a queen ray or a
//!   knight jump on an empty board, sorted by `(from, to)` square index
//!   (a1 = 0, b1 = 1, ..., h8 = 63).
//! * Indices `1792..1858`: under-promotions. For each pawn move from rank 7 to
//!   rank 8 (push or diagonal capture, 22 pairs) and promotion piece in
//!   (Knight, Bishop, Rook), sorted by `(from, to, piece)`.
//! * Queen promotions use the plain (from, to) index. Castling uses the king's
//!   from/to squares (`e1g1`, `e1c1`), i.e. standard UCI, not king-takes-rook.
//!
//! Decoding requires the position (to know whether a 7th->8th rank move is a
//! pawn promotion and to resolve castling).

use shakmaty::{CastlingMode, Chess, Color, Move, Position, Role, Square};
use std::sync::OnceLock;

/// Number of entries in the policy vocabulary.
pub const VOCAB_SIZE: usize = 1858;
/// Number of plain from-to entries.
pub const NUM_FROM_TO: usize = 1792;

/// A (from, to, under-promotion) triple in side-to-move-relative coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VocabMove {
    pub from: u8,
    pub to: u8,
    /// `None` for normal moves and queen promotions; Some(Knight|Bishop|Rook) otherwise.
    pub underpromotion: Option<Role>,
}

struct Tables {
    entries: Vec<VocabMove>,
    from_to: Vec<u16>, // 64*64, u16::MAX when absent
    under: Vec<u16>,   // 64*64*3
}

fn under_slot(r: Role) -> Option<usize> {
    match r {
        Role::Knight => Some(0),
        Role::Bishop => Some(1),
        Role::Rook => Some(2),
        _ => None,
    }
}

fn reachable(from: u8, to: u8) -> bool {
    if from == to {
        return false;
    }
    let (ff, fr) = ((from % 8) as i32, (from / 8) as i32);
    let (tf, tr) = ((to % 8) as i32, (to / 8) as i32);
    let (df, dr) = ((tf - ff).abs(), (tr - fr).abs());
    let queen = df == 0 || dr == 0 || df == dr;
    let knight = (df == 1 && dr == 2) || (df == 2 && dr == 1);
    queen || knight
}

fn tables() -> &'static Tables {
    static T: OnceLock<Tables> = OnceLock::new();
    T.get_or_init(|| {
        let mut entries = Vec::with_capacity(VOCAB_SIZE);
        let mut from_to = vec![u16::MAX; 64 * 64];
        let mut under = vec![u16::MAX; 64 * 64 * 3];
        for from in 0..64u8 {
            for to in 0..64u8 {
                if reachable(from, to) {
                    from_to[from as usize * 64 + to as usize] = entries.len() as u16;
                    entries.push(VocabMove { from, to, underpromotion: None });
                }
            }
        }
        assert_eq!(entries.len(), NUM_FROM_TO);
        for from in 48..56u8 {
            for to in 56..64u8 {
                let df = ((to % 8) as i32 - (from % 8) as i32).abs();
                if df > 1 {
                    continue;
                }
                for role in [Role::Knight, Role::Bishop, Role::Rook] {
                    let slot = under_slot(role).unwrap();
                    under[(from as usize * 64 + to as usize) * 3 + slot] = entries.len() as u16;
                    entries.push(VocabMove { from, to, underpromotion: Some(role) });
                }
            }
        }
        assert_eq!(entries.len(), VOCAB_SIZE);
        Tables { entries, from_to, under }
    })
}

/// Mirror a square index vertically (a1 <-> a8).
#[inline]
pub fn mirror_sq(sq: u8) -> u8 {
    sq ^ 56
}

/// The vocabulary entry for an index.
pub fn entry(idx: u16) -> VocabMove {
    tables().entries[idx as usize]
}

/// Index of a (from, to, underpromotion) triple given in side-to-move-relative coordinates.
pub fn index_of(v: VocabMove) -> Option<u16> {
    let t = tables();
    let k = v.from as usize * 64 + v.to as usize;
    let i = match v.underpromotion {
        None => t.from_to[k],
        Some(r) => t.under[k * 3 + under_slot(r)?],
    };
    (i != u16::MAX).then_some(i)
}

/// Absolute (from, to, promotion) of a move in standard UCI form.
fn uci_parts(m: Move) -> (Square, Square, Option<Role>) {
    match m.to_uci(CastlingMode::Standard) {
        shakmaty::uci::UciMove::Normal { from, to, promotion } => (from, to, promotion),
        other => panic!("unsupported move kind for chess vocab: {other:?}"),
    }
}

/// Encode a legal move for the side `turn` into the policy index.
pub fn encode_move(turn: Color, m: Move) -> u16 {
    let (from, to, promo) = uci_parts(m);
    let (mut f, mut t) = (from as u8, to as u8);
    if turn == Color::Black {
        f = mirror_sq(f);
        t = mirror_sq(t);
    }
    let underpromotion = match promo {
        Some(Role::Queen) | None => None,
        Some(r) => Some(r),
    };
    index_of(VocabMove { from: f, to: t, underpromotion })
        .unwrap_or_else(|| panic!("move {m:?} not representable in vocab"))
}

/// Decode a policy index into a legal move of `pos`, or `None` if the index
/// does not correspond to a legal move there.
pub fn decode_move(pos: &Chess, idx: u16) -> Option<Move> {
    if idx as usize >= VOCAB_SIZE {
        return None;
    }
    let turn = pos.turn();
    pos.legal_moves().into_iter().find(|&m| encode_move(turn, m) == idx)
}

/// Legal moves of `pos` paired with their policy indices.
pub fn legal_indexed(pos: &Chess) -> Vec<(u16, Move)> {
    let turn = pos.turn();
    pos.legal_moves().into_iter().map(|m| (encode_move(turn, m), m)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng, rngs::StdRng};
    use std::collections::HashSet;

    #[test]
    fn sizes() {
        assert_eq!(tables().entries.len(), 1858);
        let set: HashSet<_> = tables().entries.iter().collect();
        assert_eq!(set.len(), 1858);
        for i in 0..VOCAB_SIZE as u16 {
            assert_eq!(index_of(entry(i)), Some(i));
        }
    }

    #[test]
    fn startpos_moves_and_castling() {
        let pos = Chess::default();
        let idx = legal_indexed(&pos);
        assert_eq!(idx.len(), 20);
        // Black's e7e5 must map to the same index as White's e2e4 (POV-relative).
        let p2 = pos.clone().play(decode_move(&pos, encode_move(Color::White, "e2e4".parse::<shakmaty::uci::UciMove>().unwrap().to_move(&pos).unwrap())).unwrap()).unwrap();
        let e7e5 = "e7e5".parse::<shakmaty::uci::UciMove>().unwrap().to_move(&p2).unwrap();
        let e2e4 = "e2e4".parse::<shakmaty::uci::UciMove>().unwrap().to_move(&pos).unwrap();
        assert_eq!(encode_move(Color::Black, e7e5), encode_move(Color::White, e2e4));
        // Castling encoded as king e1g1.
        let fen: shakmaty::fen::Fen = "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1".parse().unwrap();
        let p: Chess = fen.into_position(CastlingMode::Standard).unwrap();
        let oo = p.legal_moves().into_iter().find(|m| m.is_castle() && m.to() == Square::H1).unwrap();
        let e = entry(encode_move(Color::White, oo));
        assert_eq!((e.from, e.to), (Square::E1 as u8, Square::G1 as u8));
    }

    #[test]
    fn random_positions_roundtrip_unique() {
        let mut rng = StdRng::seed_from_u64(7);
        let mut seen_under = 0;
        for _game in 0..300 {
            let mut pos = Chess::default();
            for _ply in 0..120 {
                let legal = legal_indexed(&pos);
                if legal.is_empty() {
                    break;
                }
                let idxs: HashSet<u16> = legal.iter().map(|x| x.0).collect();
                assert_eq!(idxs.len(), legal.len(), "collision in {pos:?}");
                for &(i, m) in &legal {
                    assert_eq!(decode_move(&pos, i), Some(m));
                    if matches!(m.promotion(), Some(r) if r != Role::Queen) {
                        seen_under += 1;
                        assert!(i as usize >= NUM_FROM_TO);
                    }
                }
                let (_, m) = legal[rng.random_range(0..legal.len())];
                pos.play_unchecked(m);
            }
        }
        assert!(seen_under > 0, "random games never produced an under-promotion");
    }
}
