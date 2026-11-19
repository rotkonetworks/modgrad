//! Convert lc0 V6 self-play training data (hourly `.tar` files of gzip chunks, one game per chunk) into
//! BP-1's training files, so `bp1_play --data DIR` trains on Leela's games unchanged (BP-2).
//!
//! ```text
//! leela_to_bp1 --tars A.tar B.tar … [--games 15000] --out DIR
//! ```
//! Writes `games_train`, `idx_train`, `pos_train`, `teacher_train` (`.jsonl`, BP-1's formats) and
//! `convert_report.json`. The lc0 sources are not used at build or run time: the 1858-entry policy move
//! table is generated here from the lc0 move-generation rule (queen and knight moves on an empty board
//! ordered by from-square then to-square, then the 66 rank-7 to rank-8 under-promotions q/r/b) and its
//! tests pin it to indices read from lc0's table. Only the V6 record with the classical input format
//! (`input_format` 1) is read; anything else is counted and skipped.
//!
//! Every game is checked ply by ply against its own records: the played policy index decodes to a move
//! that is legal in our shakmaty position, our piece placement equals the record's planes 0..12 (side to
//! move's perspective), the side-to-move and castling flags agree, and the stored policy is non-negative
//! exactly on the legal moves. A game that fails any check is dropped and counted by reason.

use std::collections::{BTreeMap, HashSet};
use std::io::{BufReader, BufWriter, Read, Write};

use modgrad_chess::shakmaty::fen::Fen;
use modgrad_chess::shakmaty::{
    Chess, Color, EnPassantMode, Move, Position, Role, Square,
};
use rayon::prelude::*;
use sha2::{Digest, Sha256};

const REC: usize = 8356;
const N_POLICY: usize = 1858;
const PLIES: usize = 40;
const FIRST_K: usize = 8; // positions after 8..=39 plies (the model moves at plies 9..=40)

// V6 record field offsets (packed, little endian): version u32, input_format u32, probabilities f32[1858],
// planes u64[104], castling_us_ooo, castling_us_oo, castling_them_ooo, castling_them_oo, side_to_move, ...
const OFF_PROB: usize = 8;
const OFF_PLANES: usize = OFF_PROB + 4 * N_POLICY; // 7440
const OFF_CASTLE: usize = OFF_PLANES + 8 * 104; // 8272
const OFF_STM: usize = OFF_CASTLE + 4;
// played_idx u16 sits after 18 f32 following the 8 flag bytes and visits u32:
// 8272 + 8 flags, then root_q..orig_m = 17 f32 (root_q best_q root_d best_d root_m best_m plies_left result_q
// result_d played_q played_d played_m orig_q orig_d orig_m) = 15 f32, visits u32, played_idx u16, best_idx u16.
const OFF_PLAYED: usize = OFF_CASTLE + 8 + 15 * 4 + 4;

// ───────────────────────────── policy move table ─────────────────────────────

/// (from, to, promotion) of every policy index; squares are `row * 8 + col`, a1 = 0 (side to move at the
/// bottom); promotion is q/r/b only (a plain move to the last rank is the knight under-promotion).
pub fn policy_table() -> Vec<(u8, u8, Option<Role>)> {
    let mut t = Vec::with_capacity(N_POLICY);
    for f in 0..64i32 {
        let (fr, fc) = (f / 8, f % 8);
        let mut tos = std::collections::BTreeSet::new();
        for (dr, dc) in [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)] {
            let (mut r, mut c) = (fr + dr, fc + dc);
            while (0..8).contains(&r) && (0..8).contains(&c) { tos.insert(r * 8 + c); r += dr; c += dc; }
        }
        for (dr, dc) in [(1, 2), (2, 1), (-1, 2), (-2, 1), (1, -2), (2, -1), (-1, -2), (-2, -1)] {
            let (r, c) = (fr + dr, fc + dc);
            if (0..8).contains(&r) && (0..8).contains(&c) { tos.insert(r * 8 + c); }
        }
        for to in tos { t.push((f as u8, to as u8, None)); }
    }
    for c in 0..8i32 {
        for dc in -1..=1 {
            if (0..8).contains(&(c + dc)) {
                for p in [Role::Queen, Role::Rook, Role::Bishop] { t.push(((48 + c) as u8, (56 + c + dc) as u8, Some(p))); }
            }
        }
    }
    t
}

fn promo_code(p: Option<Role>) -> usize {
    match p { None | Some(Role::Knight) => 0, Some(Role::Queen) => 1, Some(Role::Rook) => 2, Some(Role::Bishop) => 3, _ => panic!("promo") }
}

struct Policy { table: Vec<(u8, u8, Option<Role>)>, idx: Vec<u16> }
impl Policy {
    fn new() -> Self {
        let table = policy_table();
        let mut idx = vec![u16::MAX; 4 * 64 * 64];
        for (i, &(f, t, p)) in table.iter().enumerate() {
            let k = promo_code(p) * 4096 + f as usize * 64 + t as usize;
            assert_eq!(idx[k], u16::MAX, "duplicate table entry");
            idx[k] = i as u16;
        }
        assert_eq!(table.len(), N_POLICY);
        Policy { table, idx }
    }

    /// Policy index of `m` for the side to move (`black`: squares mirrored; castling is king-to-rook).
    fn index_of(&self, m: Move, black: bool) -> Option<u16> {
        let fl = |s: Square| if black { s.flip_vertical() } else { s };
        let (from, to, promo) = match m {
            Move::Normal { from, to, promotion, .. } => (from, to, promotion),
            Move::EnPassant { from, to } => (from, to, None),
            Move::Castle { king, rook } => (king, rook, None),
            Move::Put { .. } => return None,
        };
        let k = promo_code(promo) * 4096 + fl(from) as usize * 64 + fl(to) as usize;
        let i = self.idx[k];
        (i != u16::MAX).then_some(i)
    }

    /// The UCI string (standard castling, e.g. `e1g1`) a policy index stands for in `pos`, or `None` when the
    /// index is out of range or names no piece of the side to move.
    fn uci_of(&self, idx: usize, pos: &Chess) -> Option<String> {
        let black = pos.turn() == Color::Black;
        let &(f, t, p) = self.table.get(idx)?;
        let fl = |s: u8| if black { s ^ 56 } else { s };
        let (from, to) = (fl(f), fl(t));
        let piece = pos.board().piece_at(Square::new(from as u32))?;
        if piece.color != pos.turn() { return None; }
        let name = |s: u8| format!("{}{}", (b'a' + s % 8) as char, (b'1' + s / 8) as char);
        let (mut a, mut b) = (name(from), name(to));
        let mut suffix = match p { Some(Role::Queen) => "q", Some(Role::Rook) => "r", Some(Role::Bishop) => "b", _ => "" };
        if piece.role == Role::King && from % 8 == 4 && from / 8 == to / 8 && (to % 8 == 7 || to % 8 == 0) {
            // lc0 writes castling as king-takes-own-rook; UCI says e1g1 / e1c1
            b = name(if to % 8 == 7 { from + 2 } else { from - 2 });
        }
        if piece.role == Role::Pawn && p.is_none() && (to / 8 == 7 || to / 8 == 0) { suffix = "n"; }
        a.push_str(&b);
        a.push_str(suffix);
        Some(a)
    }
}

// ───────────────────────────── record checks ─────────────────────────────

fn u32_at(b: &[u8], o: usize) -> u32 { u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) }
fn f32_at(b: &[u8], o: usize) -> f32 { f32::from_le_bytes(b[o..o + 4].try_into().unwrap()) }
fn u16_at(b: &[u8], o: usize) -> u16 { u16::from_le_bytes(b[o..o + 2].try_into().unwrap()) }

/// The record's plane `i` as a bitboard with bit `row * 8 + col` (lc0 stores the bits of every byte reversed).
fn plane(rec: &[u8], i: usize) -> u64 {
    let raw = u64::from_le_bytes(rec[OFF_PLANES + 8 * i..OFF_PLANES + 8 * i + 8].try_into().unwrap());
    let mut out = 0u64;
    for byte in 0..8 { out |= ((((raw >> (8 * byte)) & 0xff) as u8).reverse_bits() as u64) << (8 * byte); }
    out
}

/// Our 12 piece bitboards in the record's layout: us P N B R Q K, then them (side to move at the bottom).
fn planes_of(pos: &Chess) -> [u64; 12] {
    let black = pos.turn() == Color::Black;
    let mut out = [0u64; 12];
    let roles = [Role::Pawn, Role::Knight, Role::Bishop, Role::Rook, Role::Queen, Role::King];
    for (i, &role) in roles.iter().enumerate() {
        for (j, color) in [pos.turn(), !pos.turn()].into_iter().enumerate() {
            for sq in pos.board().by_color(color) & pos.board().by_role(role) {
                let s = if black { sq.flip_vertical() } else { sq } as u32;
                out[6 * j + i] |= 1u64 << s;
            }
        }
    }
    out
}

fn castle_flags(pos: &Chess) -> [u8; 4] {
    let cr = pos.castles().castling_rights();
    let has = |s: Square| cr.contains(s) as u8;
    let (us_rank, them_rank) = if pos.turn() == Color::White { (0u32, 7u32) } else { (7, 0) };
    let sq = |r: u32, c: u32| Square::new(r * 8 + c);
    [has(sq(us_rank, 0)), has(sq(us_rank, 7)), has(sq(them_rank, 0)), has(sq(them_rank, 7))]
}

fn fen_of(p: &Chess) -> String { Fen::from_position(p, EnPassantMode::Legal).to_string() }
fn key4(fen: &str) -> String { fen.split_whitespace().take(4).collect::<Vec<_>>().join(" ") }

#[derive(Debug)]
enum Drop { BadSize, Format, Short, Planes, Side, Castling, IllegalPlayed, PolicyMismatch, PolicyLegal, PolicySum, GameOver, BadGzip }
impl Drop {
    fn name(&self) -> &'static str {
        match self {
            Drop::BadSize => "bad_chunk_size", Drop::Format => "unsupported_format", Drop::Short => "fewer_than_40_plies",
            Drop::Planes => "board_planes_mismatch", Drop::Side => "side_to_move_mismatch", Drop::Castling => "castling_flags_mismatch",
            Drop::IllegalPlayed => "played_move_illegal", Drop::PolicyMismatch => "policy_nonnegative_on_illegal_move",
            Drop::PolicyLegal => "legal_move_without_policy", Drop::PolicySum => "policy_not_normalised",
            Drop::GameOver => "game_over_in_first_40_plies", Drop::BadGzip => "bad_gzip",
        }
    }
}

struct PosRow { fen: String, history: Vec<String>, moves: Vec<String>, p: Vec<f32>, k: usize }
struct GameOut { moves: Vec<String>, rows: Vec<PosRow> }

/// Convert one decompressed chunk (a game); every check of the module doc.
fn convert_game(pol: &Policy, data: &[u8]) -> Result<GameOut, Drop> { convert_game_at(pol, data).map_err(|(d, _)| d) }

/// As `convert_game`, with the 0-based ply at which the check failed.
fn convert_game_at(pol: &Policy, data: &[u8]) -> Result<GameOut, (Drop, usize)> {
    let mut ply = 0usize;
    convert_inner(pol, data, &mut ply).map_err(|d| (d, ply))
}

fn convert_inner(pol: &Policy, data: &[u8], ply: &mut usize) -> Result<GameOut, Drop> {
    if data.len() % REC != 0 { return Err(Drop::BadSize); }
    let n = data.len() / REC;
    if n == 0 { return Err(Drop::BadSize); }
    if n < PLIES { return Err(Drop::Short); }
    let mut pos = Chess::default();
    let mut fens = vec![fen_of(&pos)]; // fens[k] = after k plies
    let mut moves = Vec::with_capacity(PLIES);
    let mut rows = Vec::new();
    for t in 0..PLIES {
        *ply = t;
        let rec = &data[t * REC..(t + 1) * REC];
        if u32_at(rec, 0) != 6 || u32_at(rec, 4) != 1 { return Err(Drop::Format); }
        let black = pos.turn() == Color::Black;
        if rec[OFF_STM] != black as u8 { return Err(Drop::Side); }
        if planes_of(&pos) != std::array::from_fn::<u64, 12, _>(|i| plane(rec, i)) { return Err(Drop::Planes); }
        if castle_flags(&pos) != rec[OFF_CASTLE..OFF_CASTLE + 4] { return Err(Drop::Castling); }
        let legal = pos.legal_moves();
        if t >= FIRST_K {
            // policy: non-negative exactly on the legal moves
            let probs: Vec<f32> = (0..N_POLICY).map(|i| f32_at(rec, OFF_PROB + 4 * i)).collect();
            let mut want = vec![false; N_POLICY];
            let (mut ms, mut ps) = (Vec::with_capacity(legal.len()), Vec::with_capacity(legal.len()));
            for m in legal.iter() {
                let Some(i) = pol.index_of(*m, black) else { return Err(Drop::PolicyLegal) };
                let p = probs[i as usize];
                if !(p >= 0.0) { return Err(Drop::PolicyLegal); }
                want[i as usize] = true;
                ms.push(modgrad_chess::uci_str(*m));
                ps.push(p);
            }
            if (0..N_POLICY).any(|i| probs[i] >= 0.0 && !want[i]) { return Err(Drop::PolicyMismatch); }
            let z: f32 = ps.iter().sum();
            if !(z > 0.0) || (z - 1.0).abs() > 1e-3 { return Err(Drop::PolicySum); }
            for p in ps.iter_mut() { *p /= z; }
            if legal.is_empty() { return Err(Drop::GameOver); }
            rows.push(PosRow { fen: fens[t].clone(), history: fens[t.saturating_sub(7).max(1)..t].to_vec(), moves: ms, p: ps, k: t });
        }
        let played = u16_at(rec, OFF_PLAYED) as usize;
        let uci = pol.uci_of(played, &pos).ok_or(Drop::IllegalPlayed)?;
        let m = modgrad_chess::parse_uci(&pos, &uci).ok_or(Drop::IllegalPlayed)?;
        if modgrad_chess::uci_str(m) != uci { return Err(Drop::IllegalPlayed); }
        pos.play_unchecked(m);
        fens.push(fen_of(&pos));
        moves.push(uci);
    }
    Ok(GameOut { moves, rows })
}

// ───────────────────────────── tar / gzip ─────────────────────────────

/// Next regular file of a tar stream: (name, bytes). Handles ustar prefixes and GNU long names; skips pax headers.
fn tar_next<R: Read>(r: &mut R, long_name: &mut Option<String>) -> std::io::Result<Option<(String, Vec<u8>)>> {
    loop {
        let mut h = [0u8; 512];
        match r.read_exact(&mut h) { Ok(()) => {}, Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None), Err(e) => return Err(e) }
        if h.iter().all(|&b| b == 0) { return Ok(None); }
        let cstr = |b: &[u8]| String::from_utf8_lossy(&b[..b.iter().position(|&x| x == 0).unwrap_or(b.len())]).to_string();
        let size_s = cstr(&h[124..136]);
        assert!(h[124] & 0x80 == 0, "base-256 tar sizes unsupported");
        let size = usize::from_str_radix(size_s.trim(), 8).expect("tar size");
        let mut body = vec![0u8; size];
        r.read_exact(&mut body)?;
        let pad = (512 - size % 512) % 512;
        std::io::copy(&mut r.by_ref().take(pad as u64), &mut std::io::sink())?;
        match h[156] {
            b'L' => { *long_name = Some(cstr(&body)); }
            b'0' | 0 => {
                let mut name = cstr(&h[0..100]);
                if &h[257..262] == b"ustar" { let p = cstr(&h[345..500]); if !p.is_empty() { name = format!("{p}/{name}"); } }
                if let Some(l) = long_name.take() { name = l; }
                return Ok(Some((name, body)));
            }
            _ => {} // directories, pax headers, links
        }
    }
}

fn sha256_file(path: &str) -> String {
    let mut f = std::fs::File::open(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop { let n = f.read(&mut buf).unwrap(); if n == 0 { break; } h.update(&buf[..n]); }
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut tars: Vec<String> = Vec::new();
    let (mut max_games, mut out) = (15000usize, None::<String>);
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--tars" => { i += 1; while i < args.len() && !args[i].starts_with("--") { tars.push(args[i].clone()); i += 1; } continue; }
            "--games" => { max_games = args[i + 1].parse().expect("--games N"); i += 1; }
            "--out" => { out = Some(args[i + 1].clone()); i += 1; }
            a => panic!("unknown argument {a}; usage: leela_to_bp1 --tars A.tar B.tar … [--games 15000] --out DIR"),
        }
        i += 1;
    }
    let out = out.expect("--out DIR");
    assert!(!tars.is_empty(), "--tars A.tar …");
    std::fs::create_dir_all(&out).unwrap();
    let t0 = std::time::Instant::now();
    let pol = Policy::new();

    let w = |name: &str| BufWriter::new(std::fs::File::create(format!("{out}/{name}.jsonl")).unwrap());
    let (mut gw, mut iw, mut pw, mut tw) = (w("games_train"), w("idx_train"), w("pos_train"), w("teacher_train"));

    let mut dropped: BTreeMap<&'static str, usize> = BTreeMap::new();
    let mut drop_ply: BTreeMap<String, usize> = BTreeMap::new();
    let mut fmt_counts: BTreeMap<String, usize> = BTreeMap::new();
    let (mut seen, mut kept, mut positions, mut teacher_rows, mut dup_keys) = (0usize, 0usize, 0usize, 0usize, 0usize);
    let mut teacher_keys: HashSet<String> = HashSet::new();
    let mut tar_info = Vec::new();

    'tars: for tp in &tars {
        let base = std::path::Path::new(tp).file_name().unwrap().to_string_lossy().to_string();
        tar_info.push(serde_json::json!({"file": base, "sha256": sha256_file(tp)}));
        let mut rd = BufReader::with_capacity(1 << 20, std::fs::File::open(tp).unwrap());
        let mut long = None;
        loop {
            // a batch of chunks, converted in parallel, merged in tar order
            let mut batch: Vec<(String, Vec<u8>)> = Vec::new();
            let mut eof = false;
            while batch.len() < 256 {
                match tar_next(&mut rd, &mut long).expect("tar read") { Some(x) => batch.push(x), None => { eof = true; break; } }
            }
            let results: Vec<(String, (Option<(u32, u32)>, Result<GameOut, (Drop, usize)>))> = batch.par_iter().map(|(name, gz)| {
                let mut data = Vec::new();
                if flate2::read::MultiGzDecoder::new(&gz[..]).read_to_end(&mut data).is_err() { return (name.clone(), (None, Err((Drop::BadGzip, 0)))); }
                let f = (data.len() >= 8).then(|| (u32_at(&data, 0), u32_at(&data, 4)));
                (name.clone(), (f, convert_game_at(&pol, &data)))
            }).collect();
            for (name, (f, res)) in results {
                if kept >= max_games { break 'tars; }
                seen += 1;
                *fmt_counts.entry(match f { Some((v, f)) => format!("v{v}_input_format_{f}"), None => "unreadable".into() }).or_default() += 1;
                let g = match res { Ok(g) => g, Err((d, t)) => { *dropped.entry(d.name()).or_default() += 1; *drop_ply.entry(format!("{}@ply{}", d.name(), t + 1)).or_default() += 1; continue; } };
                let id = format!("{}/{}", base, name.rsplit('/').next().unwrap());
                serde_json::to_writer(&mut gw, &serde_json::json!({"id": id, "moves": g.moves})).unwrap();
                writeln!(gw).unwrap();
                for r in g.rows {
                    serde_json::to_writer(&mut pw, &serde_json::json!({"fen": r.fen, "history": r.history})).unwrap();
                    writeln!(pw).unwrap();
                    let key = key4(&r.fen);
                    serde_json::to_writer(&mut iw, &serde_json::json!({"game": id, "ply": r.k + 1, "key": key, "row": positions})).unwrap();
                    writeln!(iw).unwrap();
                    positions += 1;
                    // one teacher row per position key (bp1_play joins by key); the first game to reach it wins
                    if teacher_keys.insert(key) {
                        serde_json::to_writer(&mut tw, &serde_json::json!({"fen": r.fen, "history": r.history, "moves": r.moves, "p": r.p})).unwrap();
                        writeln!(tw).unwrap();
                        teacher_rows += 1;
                    } else { dup_keys += 1; }
                }
                kept += 1;
            }
            if eof { break; }
        }
    }
    for x in [&mut gw, &mut iw, &mut pw, &mut tw] { x.flush().unwrap(); }
    let secs = t0.elapsed().as_secs_f64();
    let total_dropped: usize = dropped.values().sum();
    let short = dropped.get("fewer_than_40_plies").copied().unwrap_or(0);
    let checks_dropped = total_dropped - short;
    let check_pass = if seen > short { 1.0 - checks_dropped as f64 / (seen - short) as f64 } else { 0.0 };
    let report = serde_json::json!({
        "tars": tar_info, "games_seen": seen, "games_kept": kept, "games_dropped": total_dropped, "dropped_by_reason": dropped, "dropped_by_reason_and_ply": drop_ply,
        "dropped_checks_only": checks_dropped, "check_pass_fraction_of_games_with_40_plies": check_pass,
        "kept_fraction": if seen > 0 { kept as f64 / seen as f64 } else { 0.0 },
        "input_format_counts": fmt_counts, "positions": positions, "teacher_rows": teacher_rows, "duplicate_position_keys": dup_keys,
        "max_games": max_games, "seconds": secs, "games_seen_per_second": seen as f64 / secs.max(1e-9),
    });
    std::fs::write(format!("{out}/convert_report.json"), serde_json::to_string_pretty(&report).unwrap()).unwrap();
    eprintln!("{}", serde_json::to_string_pretty(&report).unwrap());
}

#[cfg(test)]
mod tests {
    use super::*;
    use modgrad_chess::shakmaty::CastlingMode;

    fn at(pol: &Policy, s: &str) -> usize {
        let from = (s.as_bytes()[0] - b'a') + 8 * (s.as_bytes()[1] - b'1');
        let to = (s.as_bytes()[2] - b'a') + 8 * (s.as_bytes()[3] - b'1');
        let pr = match s.as_bytes().get(4) { Some(b'q') => Some(Role::Queen), Some(b'r') => Some(Role::Rook), Some(b'b') => Some(Role::Bishop), _ => None };
        pol.table.iter().position(|&e| e == (from, to, pr)).unwrap()
    }

    #[test]
    fn table_count_unique_and_known_indices() {
        let pol = Policy::new();
        assert_eq!(pol.table.len(), 1858);
        let uniq: HashSet<_> = pol.table.iter().collect();
        assert_eq!(uniq.len(), 1858);
        // indices read from lc0's kIdxToMove
        for (m, i) in [("a1b1", 0), ("a1h8", 22), ("b1a1", 23), ("e1a1", 97), ("e1c1", 99), ("e1g1", 102), ("e1h1", 103),
                       ("g1f3", 159), ("e2e4", 322), ("h8h7", 1784), ("a7a8q", 1792), ("e7e8r", 1829), ("h7h8b", 1857)] {
            assert_eq!(at(&pol, m), i, "{m}");
        }
    }

    #[test]
    fn mirroring_and_castling() {
        let pol = Policy::new();
        // white O-O: king-to-rook index e1h1 = 103; UCI e1g1
        let p: Chess = "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1".parse::<Fen>().unwrap().into_position(CastlingMode::Standard).unwrap();
        assert_eq!(pol.uci_of(103, &p).as_deref(), Some("e1g1"));
        assert_eq!(pol.uci_of(97, &p).as_deref(), Some("e1c1"));
        // black to move: squares mirrored, so black O-O is also index 103, and decodes to e8g8
        let b: Chess = "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1".parse::<Fen>().unwrap().into_position(CastlingMode::Standard).unwrap();
        assert_eq!(pol.uci_of(103, &b).as_deref(), Some("e8g8"));
        assert_eq!(pol.uci_of(97, &b).as_deref(), Some("e8c8"));
        for m in b.legal_moves() {
            let i = pol.index_of(m, true).unwrap() as usize;
            assert_eq!(pol.uci_of(i, &b).unwrap(), modgrad_chess::uci_str(m), "{m:?}");
        }
        // black pawn e7e5 is e2e4 (322) from its own side
        let b0: Chess = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1".parse::<Fen>().unwrap().into_position(CastlingMode::Standard).unwrap();
        let e7e5 = modgrad_chess::parse_uci(&b0, "e7e5").unwrap();
        assert_eq!(pol.index_of(e7e5, true), Some(322));
        assert_eq!(pol.uci_of(322, &b0).as_deref(), Some("e7e5"));
    }

    #[test]
    fn promotions_round_trip() {
        let pol = Policy::new();
        let p: Chess = "4k3/P6P/8/8/8/8/p6p/4K3 w - - 0 1".parse::<Fen>().unwrap().into_position(CastlingMode::Standard).unwrap();
        for m in p.legal_moves() {
            let i = pol.index_of(m, false).unwrap() as usize;
            assert_eq!(pol.uci_of(i, &p).unwrap(), modgrad_chess::uci_str(m));
        }
        assert_eq!(pol.uci_of(at(&pol, "a7a8"), &p).as_deref(), Some("a7a8n"));
        let b: Chess = "4k3/P6P/8/8/8/8/p6p/4K3 b - - 0 1".parse::<Fen>().unwrap().into_position(CastlingMode::Standard).unwrap();
        for m in b.legal_moves() {
            let i = pol.index_of(m, true).unwrap() as usize;
            assert_eq!(pol.uci_of(i, &b).unwrap(), modgrad_chess::uci_str(m));
        }
        assert_eq!(pol.uci_of(at(&pol, "a7a8"), &b).as_deref(), Some("a2a1n"));
    }

    /// Build a V6 record by hand for `pos` and `played`, with the stored policy `probs` on the legal moves.
    fn record(pol: &Policy, pos: &Chess, played: &str, probs: &[(String, f32)]) -> Vec<u8> {
        let black = pos.turn() == Color::Black;
        let mut r = vec![0u8; REC];
        r[0..4].copy_from_slice(&6u32.to_le_bytes());
        r[4..8].copy_from_slice(&1u32.to_le_bytes());
        for i in 0..N_POLICY { r[OFF_PROB + 4 * i..OFF_PROB + 4 * i + 4].copy_from_slice(&(-1f32).to_le_bytes()); }
        for (u, p) in probs {
            let m = modgrad_chess::parse_uci(pos, u).unwrap();
            let i = pol.index_of(m, black).unwrap() as usize;
            r[OFF_PROB + 4 * i..OFF_PROB + 4 * i + 4].copy_from_slice(&p.to_le_bytes());
        }
        for (i, mask) in planes_of(pos).iter().enumerate() {
            let mut raw = 0u64;
            for byte in 0..8 { raw |= ((((mask >> (8 * byte)) & 0xff) as u8).reverse_bits() as u64) << (8 * byte); }
            r[OFF_PLANES + 8 * i..OFF_PLANES + 8 * i + 8].copy_from_slice(&raw.to_le_bytes());
        }
        r[OFF_CASTLE..OFF_CASTLE + 4].copy_from_slice(&castle_flags(pos));
        r[OFF_STM] = black as u8;
        let m = modgrad_chess::parse_uci(pos, played).unwrap();
        let pi = pol.index_of(m, black).unwrap();
        r[OFF_PLAYED..OFF_PLAYED + 2].copy_from_slice(&pi.to_le_bytes());
        r
    }

    #[test]
    fn record_layout_constants() {
        assert_eq!(OFF_PLANES, 7440);
        assert_eq!(OFF_CASTLE, 8272);
        // played_idx, best_idx, policy_kld, reserved close the record
        assert_eq!(OFF_PLAYED + 2 + 2 + 4 + 4, REC);
    }

    #[test]
    fn round_trip_hand_built_game() {
        let pol = Policy::new();
        // a 40-ply game with captures, castling and a promotion-free line: shuffle knights, castle early
        let line = ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6", "e1g1", "f8c5", "d2d3", "e8g8"]; // both castle
        let mut ucis: Vec<String> = line.iter().map(|s| s.to_string()).collect();
        let shuffle = ["f1e1", "f8e8", "e1f1", "e8f8"];
        while ucis.len() < 40 { ucis.push(shuffle[(ucis.len() - 10) % 4].into()); }
        // rook shuffles f1e1.. use rook after castling; fix legality by replaying
        let mut data = Vec::new();
        let mut pos = Chess::default();
        for u in &ucis {
            let legal: Vec<(String, f32)> = {
                let l = pos.legal_moves();
                let n = l.len() as f32;
                l.iter().map(|m| (modgrad_chess::uci_str(*m), 1.0 / n)).collect()
            };
            data.extend(record(&pol, &pos, u, &legal));
            let m = modgrad_chess::parse_uci(&pos, u).unwrap_or_else(|| panic!("hand-built line illegal at {u}"));
            pos.play_unchecked(m);
        }
        let g = convert_game(&pol, &data).unwrap_or_else(|d| panic!("{}", d.name()));
        assert_eq!(g.moves, ucis);
        assert_eq!(g.rows.len(), 32);
        assert_eq!(g.rows[0].history.len(), 7);
        let r = &g.rows[0];
        assert_eq!(r.moves.len(), r.p.len());
        assert!((r.p.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        // castling shows up as standard UCI in the game moves
        assert_eq!(g.moves[6], "e1g1");
        // corruptions are dropped with the right reason
        let mut bad = data.clone();
        bad[3 * REC + OFF_PLANES] ^= 0x01;
        assert!(matches!(convert_game(&pol, &bad), Err(Drop::Planes)));
        let mut bad = data.clone();
        let pi = u16_at(&bad, 5 * REC + OFF_PLAYED) ^ 1;
        bad[5 * REC + OFF_PLAYED..5 * REC + OFF_PLAYED + 2].copy_from_slice(&pi.to_le_bytes());
        assert!(convert_game(&pol, &bad).is_err());
        let mut bad = data.clone();
        bad[20 * REC + 4] = 2;
        assert!(matches!(convert_game(&pol, &bad), Err(Drop::Format)));
        assert!(matches!(convert_game(&pol, &data[..39 * REC]), Err(Drop::Short)));
        let mut bad = data.clone();
        bad[10 * REC + OFF_PROB..10 * REC + OFF_PROB + 4].copy_from_slice(&0f32.to_le_bytes()); // a1b1 is illegal at ply 11
        assert!(matches!(convert_game(&pol, &bad), Err(Drop::PolicyMismatch)));
    }
}
