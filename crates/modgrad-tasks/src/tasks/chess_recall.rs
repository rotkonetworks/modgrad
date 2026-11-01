//! `chess_recall`: the "Carlsen test" (docs/design/carlsen-test.md). Given one
//! position, recall who played it, when, where, what came next and how it
//! ended, from a store of real games (Lichess, pseudonymised).
//!
//! The pieces:
//!
//! * [`RecallStore`]: games from PGN with the §2 filters, players as keyed
//!   pseudonyms `p<16 hex>`, JSONL save/load, and held-out games that are
//!   never stored (they cue `novel`).
//! * [`PositionIndex`]: the positions a memory is shown. Every game of the
//!   store is *studied* at its anchor plies (10, 15, 20, ... up to the game's
//!   length minus 2, see [`ANCHOR_FIRST`] and [`ANCHOR_STRIDE`]); the index
//!   also keeps the key of every ply of every game, so that `novel` and
//!   `shuffled` cues can be checked against the whole store.
//! * Cues, four kinds ([`KINDS`]): `exact` is an anchor position, `near` is
//!   the same game 1..=4 plies away (never an anchor of that game), `novel` is
//!   a position of a held-out game that occurs in no stored game, `shuffled`
//!   is an `exact` cue with its pieces on random squares (same material, legal
//!   kings, a legal position that occurs in no stored game).
//! * [`ChessRecall`]: the one-step [`Domain`]. Question ids and types:
//!
//! | id | type | space | answer |
//! |---|---|---|---|
//! | `seen` | Bool | | the position is from a stored game (`exact`, `near`) |
//! | `white`, `black` | Choice | [`CAND_SPACE`] | the player, among 8 candidates |
//! | `day` | Choice | [`DAY_SPACE`] | day of the month |
//! | `hour` | Choice | [`HOUR_SPACE`] | four-hour bin of the UTC hour |
//! | `event` | Choice | [`EVENT_SPACE`] | the event kind |
//! | `next` | Choice | [`MOVE_SPACE`] | the move played next (options: the legal moves) |
//! | `result` | Choice | [`RESULT_SPACE`] | `1-0`, `0-1`, `1/2-1/2` |
//!
//! * Baseline deciders: [`ChanceDecider`], [`OracleDecider`], [`ExactDecider`]
//!   and [`NearDecider`]. M3b adds four memories with a measured index size
//!   ([`Indexed`]): [`NearSubDecider`], [`SketchDecider`], [`EpisodicDecider`]
//!   and [`ChunksDecider`].
//!
//! Invariants:
//!
//! * Every cue is asked all eight questions. Only `exact` and `near` cues
//!   grade the six game questions; `seen` is graded on every kind (true for
//!   `exact` and `near`, false for `novel` and `shuffled`).
//! * The outcome score is the share of graded questions answered correctly
//!   (a Bool is correct when `p > 0.5` agrees with the truth). The facts hold
//!   `kind`, `seen_p`, `seen_truth`, `graded`, `correct` (id to bool) and `k`
//!   (id to the number of options), which [`tabulate`] reads.
//! * The candidates of `white`/`black` are a function of the case's seed and
//!   the store: the true player plus 7 distinct store players, in a seeded
//!   order (8 distractors if the cue has no game).
//! * `view.oracle` carries the cue's game and ply for [`OracleDecider`] only;
//!   no other decider reads it.
//! * No path panics on a store or case it did not build: a case that does not
//!   parse asks no questions.

use super::chess_game::{legal_options, MOVE_SPACE};
use crate::episode::{
    Answer, Answers, Decider, Domain, Ending, EpisodeError, Opt, Outcome, Question, Questions, Space,
};
use crate::{hash_seq, mix64, split_of, Split};
use modgrad_chess::encode::{parse_fen, to_fen};
use modgrad_chess::parse_uci;
use modgrad_chess::pgn::{PgnReader, RawGame};
use modgrad_chess::shakmaty::{
    zobrist::Zobrist64, Board, CastlingMode, Chess, Color, EnPassantMode, FromSetup, Piece, Position, Rank, Role,
    Setup, Square,
};
use modgrad_memory::episode::IndexProjection;
use rand::seq::{index::sample, SliceRandom};
use rand::{Rng, RngCore, SeedableRng};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap};
use std::io::{BufRead, Write};
use std::path::Path;
use std::sync::Arc;

pub const CAND_SPACE: Space = Space { name: "recall_candidate", n: 8 };
pub const DAY_SPACE: Space = Space { name: "recall_day", n: 31 };
pub const HOUR_SPACE: Space = Space { name: "recall_hour", n: 6 };
pub const EVENT_SPACE: Space = Space { name: "recall_event", n: 16 };
pub const RESULT_SPACE: Space = Space { name: "recall_result", n: 3 };

/// Candidates per `white`/`black` question.
pub const CANDIDATES: usize = 8;
/// The cue kinds, in the order reports use.
pub const KINDS: [&str; 4] = ["exact", "near", "novel", "shuffled"];
/// [`KINDS`] and the M3c `far` kind (carlsen-test.md §11), the kinds
/// [`tabulate`] reports. `far` is not sampled by `Domain::sample`.
pub const ALL_KINDS: [&str; 5] = ["exact", "near", "far", "novel", "shuffled"];
/// A `far` cue is this many plies (inclusive) from the nearest kept anchor.
pub const FAR_MIN: u32 = 15;
pub const FAR_MAX: u32 = 30;
/// The Choice questions, in asking order after `seen`.
pub const CHOICE_IDS: [&str; 7] = ["white", "black", "day", "hour", "event", "next", "result"];
/// First anchor ply and spacing between anchors: the plies a memory studies.
pub const ANCHOR_FIRST: u32 = 10;
pub const ANCHOR_STRIDE: u32 = 5;
/// Fewest plies of a kept game.
pub const MIN_PLIES: usize = 20;
/// The farthest a `near` cue is from its anchor, in plies.
pub const NEAR_MAX: u32 = 4;
/// Held-out games a store keeps by default.
pub const DEFAULT_HELDOUT: usize = 4000;
/// `seen` probability of [`ExactDecider`] on a hit and on a miss.
pub const EXACT_HIT_P: f32 = 0.99;
pub const MISS_P: f32 = 0.25;
/// Default neighbours that vote in [`NearDecider`].
pub const NEAR_K: usize = 5;

const RESULTS: [&str; 3] = ["1-0", "0-1", "1/2-1/2"];
const STORE_VERSION: u64 = 1;

// ---------------------------------------------------------------------------
// Pseudonyms
// ---------------------------------------------------------------------------

/// A keyed hash from usernames to `p<16 hex>`. The key is random per store and
/// lives in the store file; [`Pseudonyms`] has no `Debug` and the key is never
/// printed. Usernames are case-folded first (Lichess names are
/// case-insensitive). The hash is a keyed splitmix chain, not a cryptographic
/// one: whoever holds the store file holds the key.
#[derive(Clone)]
pub struct Pseudonyms {
    key: [u64; 2],
}

impl Pseudonyms {
    /// A fresh random key from the OS.
    pub fn random() -> Self {
        let mut r = rand::rng();
        Self { key: [r.next_u64(), r.next_u64()] }
    }
    pub fn from_key(key: [u64; 2]) -> Self {
        Self { key }
    }
    pub fn apply(&self, name: &str) -> String {
        let bytes = name.to_lowercase().into_bytes();
        let h = hash_seq(self.key[0], bytes.into_iter().map(u64::from).chain([0xFF, self.key[1]]));
        format!("p{h:016x}")
    }
    fn to_hex(&self) -> String {
        format!("{:016x}{:016x}", self.key[0], self.key[1])
    }
    fn from_hex(s: &str) -> Option<Self> {
        if s.len() != 32 || !s.is_ascii() {
            return None;
        }
        Some(Self::from_key([u64::from_str_radix(&s[..16], 16).ok()?, u64::from_str_radix(&s[16..], 16).ok()?]))
    }
}

// ---------------------------------------------------------------------------
// Games and the store
// ---------------------------------------------------------------------------

/// One game. `moves` are UCI, space-separated (one string keeps a 100k-game
/// store small).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecallGame {
    pub id: String,
    pub white: String,
    pub black: String,
    pub white_elo: u32,
    pub black_elo: u32,
    pub utc_date: String,
    pub utc_time: String,
    pub event: String,
    pub time_control: String,
    pub result: String,
    pub moves: String,
}

/// Zobrist key of a position: piece placement, side to move, castling rights
/// and legal en passant.
pub fn position_key(pos: &Chess) -> u64 {
    u64::from(pos.zobrist_hash::<Zobrist64>(EnPassantMode::Legal))
}

impl RecallGame {
    pub fn plies(&self) -> usize {
        self.moves.split(' ').filter(|m| !m.is_empty()).count()
    }
    /// The `ply`-th move (0-based): the move played from the position after `ply` plies.
    pub fn move_at(&self, ply: usize) -> Option<&str> {
        self.moves.split(' ').nth(ply).filter(|m| !m.is_empty())
    }
    /// The position after `ply` plies; `None` if a move does not replay.
    pub fn position_at(&self, ply: usize) -> Option<Chess> {
        let mut pos = Chess::default();
        for u in self.moves.split(' ').take(ply) {
            pos.play_unchecked(parse_uci(&pos, u)?);
        }
        Some(pos)
    }
    /// Keys of the positions after plies 1..=n, and the anchors' boards.
    fn replay(&self) -> Vec<(u64, Option<[u64; 4]>)> {
        let mut pos = Chess::default();
        let last_anchor = self.plies().saturating_sub(2) as u32;
        let mut out = Vec::new();
        for (i, u) in self.moves.split(' ').enumerate() {
            let Some(m) = parse_uci(&pos, u) else { break };
            pos.play_unchecked(m);
            let ply = i as u32 + 1;
            let anchor = is_anchor(ply) && ply <= last_anchor;
            out.push((position_key(&pos), anchor.then(|| pack(pos.board()))));
        }
        out
    }
    /// Day of the month, 1..=31 (1 if the date does not parse).
    pub fn day(&self) -> u32 {
        self.utc_date.split('.').nth(2).and_then(|d| d.parse().ok()).filter(|d| (1..=31).contains(d)).unwrap_or(1)
    }
    /// Four-hour bin of the UTC hour, 0..=5.
    pub fn hour_bin(&self) -> u32 {
        self.utc_time.split(':').next().and_then(|h| h.parse::<u32>().ok()).map_or(0, |h| (h / 4).min(5))
    }
}

/// Anchor plies of a game of `plies` plies: `ANCHOR_FIRST`, `+ANCHOR_STRIDE`,
/// ... up to `plies - 2`.
pub fn anchor_plies(plies: usize) -> Vec<u32> {
    let last = plies.saturating_sub(2) as u32;
    (ANCHOR_FIRST..=last).step_by(ANCHOR_STRIDE as usize).collect()
}

fn is_anchor(ply: u32) -> bool {
    ply >= ANCHOR_FIRST && (ply - ANCHOR_FIRST) % ANCHOR_STRIDE == 0
}

/// The anchor plies `near-sub` keeps at byte budget `budget`: `floor(budget /
/// 32)` of a game's anchors, evenly spaced (carlsen-test.md §10, §11.1).
pub fn kept_anchor_plies(plies: usize, budget: usize) -> Vec<u32> {
    held_anchor_plies(plies, budget / 32)
}

/// The `m` anchor plies a memory that holds `m` anchors a game keeps (all of
/// them if fewer exist): what [`subsample`] picks.
pub fn held_anchor_plies(plies: usize, m: usize) -> Vec<u32> {
    let a = anchor_plies(plies);
    evenly(a.len(), m).into_iter().map(|i| a[i]).collect()
}

/// The plies a `far` cue of a game of `plies` plies at `budget` may take:
/// `ANCHOR_FIRST <= q <= plies - 1` and the distance to the nearest of
/// [`kept_anchor_plies`] in `[FAR_MIN, FAR_MAX]` (§11.1).
pub fn far_plies(plies: usize, budget: usize) -> Vec<u32> {
    let kept = kept_anchor_plies(plies, budget);
    if kept.is_empty() {
        return Vec::new();
    }
    (ANCHOR_FIRST..plies as u32)
        .filter(|&q| {
            let d = kept.iter().map(|&a| a.abs_diff(q)).min().unwrap_or(0);
            (FAR_MIN..=FAR_MAX).contains(&d)
        })
        .collect()
}

/// What building a store skipped, and why.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct BuildStats {
    /// Games read from the PGN.
    pub scanned: usize,
    /// Dropped before parsing: no result, too few plies, or a header missing.
    pub filtered: usize,
    /// Dropped because the PGN reader or the move legality check failed.
    pub bad: usize,
}

/// Which games a store takes from a PGN.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StoreSpec {
    pub n: usize,
    pub heldout: usize,
    pub seed: u64,
    /// Stop reading after this many games (tests).
    pub max_scan: Option<usize>,
}

pub struct RecallStore {
    pseudo: Pseudonyms,
    pub seed: u64,
    pub games: Vec<RecallGame>,
    /// Never stored in the index: the source of `novel` cues.
    pub heldout: Vec<RecallGame>,
    /// Distinct event kinds of the store (at most [`EVENT_SPACE`]`.n`), by count then name.
    pub event_kinds: Vec<String>,
    /// Distinct pseudonyms of the stored games, sorted.
    pub players: Vec<String>,
    by_id: HashMap<String, usize>,
}

impl std::fmt::Debug for RecallStore {
    /// Without the pseudonym key.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RecallStore")
            .field("games", &self.games.len())
            .field("heldout", &self.heldout.len())
            .field("players", &self.players.len())
            .finish()
    }
}

/// `Event` without URLs: "Rated Blitz tournament https://..." to "Rated Blitz tournament".
fn event_kind(e: &str) -> String {
    e.split_whitespace().filter(|w| !w.starts_with("http")).collect::<Vec<_>>().join(" ")
}

/// The header fields of a game the store keeps (the moves stay empty); `None`
/// if one is missing or the date or time does not parse.
fn game_meta(raw: &RawGame, ps: &Pseudonyms) -> Option<RecallGame> {
    let h = |k: &str| raw.header(k).filter(|v| !v.is_empty() && *v != "?");
    let result = raw.header("Result").filter(|r| RESULTS.contains(r))?;
    let elo = |k: &str| raw.header(k).and_then(|v| v.parse().ok()).unwrap_or(0);
    let date = h("UTCDate").or_else(|| h("Date"))?;
    let time = h("UTCTime")?;
    // `day` and `hour_bin` fall back silently; refuse what would hit the fallback.
    date.split('.').nth(2).and_then(|d| d.parse::<u32>().ok()).filter(|d| (1..=31).contains(d))?;
    time.split(':').next().and_then(|d| d.parse::<u32>().ok()).filter(|h| *h < 24)?;
    Some(RecallGame {
        id: h("Site")?.rsplit('/').next()?.to_string(),
        white: ps.apply(h("White")?),
        black: ps.apply(h("Black")?),
        white_elo: elo("WhiteElo"),
        black_elo: elo("BlackElo"),
        utc_date: date.into(),
        utc_time: time.into(),
        event: event_kind(h("Event")?),
        time_control: raw.header("TimeControl").unwrap_or("-").to_string(),
        result: result.to_string(),
        moves: String::new(),
    })
}

impl RecallStore {
    /// Games from a PGN stream, §2 filters: a result, at least [`MIN_PLIES`]
    /// plies, legal moves. Games are drawn at random by `spec.seed` (not the
    /// file's first), the first `spec.n` become the store and the next
    /// `spec.heldout` the held-out games. Players get a fresh random key.
    pub fn from_pgn<R: BufRead>(r: R, spec: &StoreSpec) -> Result<(Self, BuildStats), String> {
        Self::from_pgn_keyed(r, spec, Pseudonyms::random())
    }

    pub fn from_pgn_keyed<R: BufRead>(r: R, spec: &StoreSpec, ps: Pseudonyms) -> Result<(Self, BuildStats), String> {
        let mut rd = PgnReader::new(r);
        let mut stats = BuildStats::default();
        let mut cands: Vec<RawGame> = Vec::new();
        while let Some(g) = rd.next_raw() {
            if spec.max_scan.is_some_and(|m| stats.scanned >= m) {
                break;
            }
            stats.scanned += 1;
            let raw = g.map_err(|e| format!("reading the PGN: {e}"))?;
            if game_meta(&raw, &ps).is_none() || raw.san_tokens().len() < MIN_PLIES {
                stats.filtered += 1;
            } else {
                cands.push(raw);
            }
        }
        // A seeded order that does not depend on the file's order.
        let mut order: Vec<usize> = (0..cands.len()).collect();
        order.sort_by_key(|&i| mix64(spec.seed ^ mix64(i as u64)));
        let want = spec.n + spec.heldout;
        let mut games = Vec::with_capacity(want);
        for chunk in order.chunks(4096) {
            if games.len() >= want {
                break;
            }
            let parsed: Vec<Option<RecallGame>> = chunk
                .par_iter()
                .map(|&i| {
                    let raw = &cands[i];
                    let p = raw.parse().ok().filter(|g| g.moves.len() >= MIN_PLIES)?;
                    let mut g = game_meta(raw, &ps)?;
                    g.moves = p.moves.join(" ");
                    Some(g)
                })
                .collect();
            for p in parsed {
                match p {
                    Some(g) if games.len() < want => games.push(g),
                    Some(_) => {}
                    None => stats.bad += 1,
                }
            }
        }
        if games.len() < spec.n {
            return Err(format!("only {} usable games for a store of {}", games.len(), spec.n));
        }
        let heldout = games.split_off(spec.n);
        Ok((Self::assemble(ps, spec.seed, games, heldout), stats))
    }

    /// A store from games already pseudonymised with `ps`.
    pub fn from_games(ps: Pseudonyms, seed: u64, games: Vec<RecallGame>, heldout: Vec<RecallGame>) -> Self {
        Self::assemble(ps, seed, games, heldout)
    }

    fn assemble(ps: Pseudonyms, seed: u64, mut games: Vec<RecallGame>, mut heldout: Vec<RecallGame>) -> Self {
        let mut counts: HashMap<String, usize> = HashMap::new();
        for g in &games {
            *counts.entry(g.event.clone()).or_default() += 1;
        }
        let mut kinds: Vec<(String, usize)> = counts.into_iter().collect();
        kinds.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let cap = EVENT_SPACE.n as usize;
        let mut event_kinds: Vec<String> = kinds.iter().map(|(k, _)| k.clone()).collect();
        if event_kinds.len() > cap {
            event_kinds.truncate(cap - 1);
            event_kinds.push("other".into());
            for g in games.iter_mut().chain(heldout.iter_mut()) {
                if !event_kinds.contains(&g.event) {
                    g.event = "other".into();
                }
            }
        }
        let mut players: Vec<String> = games.iter().flat_map(|g| [g.white.clone(), g.black.clone()]).collect();
        players.sort();
        players.dedup();
        let by_id = games.iter().enumerate().map(|(i, g)| (g.id.clone(), i)).collect();
        Self { pseudo: ps, seed, games, heldout, event_kinds, players, by_id }
    }

    pub fn game(&self, id: &str) -> Option<&RecallGame> {
        self.by_id.get(id).map(|&i| &self.games[i])
    }

    /// The store's pseudonym key (to pseudonymise other games the same way).
    pub fn pseudonyms(&self) -> Pseudonyms {
        self.pseudo.clone()
    }

    /// The pseudonym of a username under this store's key.
    pub fn pseudonym(&self, name: &str) -> String {
        self.pseudo.apply(name)
    }

    /// JSONL: a `meta` line (with the key), then one `game` or `heldout` line
    /// per game. Written to a temporary file and renamed.
    pub fn save(&self, path: &Path) -> Result<(), String> {
        let tmp = path.with_extension("tmp");
        let io = |e: std::io::Error| format!("{}: {e}", path.display());
        let mut w = std::io::BufWriter::new(std::fs::File::create(&tmp).map_err(io)?);
        let meta = json!({
            "role": "meta", "version": STORE_VERSION, "key": self.pseudo.to_hex(), "seed": self.seed,
            "games": self.games.len(), "heldout": self.heldout.len(),
        });
        writeln!(w, "{meta}").map_err(io)?;
        for (role, gs) in [("game", &self.games), ("heldout", &self.heldout)] {
            for g in gs {
                let mut v = serde_json::to_value(g).map_err(|e| e.to_string())?;
                v["role"] = json!(role);
                writeln!(w, "{v}").map_err(io)?;
            }
        }
        w.flush().map_err(io)?;
        drop(w);
        std::fs::rename(&tmp, path).map_err(io)
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut lines = std::io::BufReader::new(f).lines();
        let bad = |m: &str| format!("{}: {m}", path.display());
        let meta: Value = serde_json::from_str(&lines.next().ok_or_else(|| bad("empty"))?.map_err(|e| e.to_string())?)
            .map_err(|e| bad(&format!("meta line: {e}")))?;
        if meta["role"] != "meta" || meta["version"] != STORE_VERSION {
            return Err(bad("not a version-1 recall store"));
        }
        let ps = meta["key"].as_str().and_then(Pseudonyms::from_hex).ok_or_else(|| bad("bad key"))?;
        let seed = meta["seed"].as_u64().ok_or_else(|| bad("bad seed"))?;
        let (mut games, mut heldout) = (Vec::new(), Vec::new());
        for (i, line) in lines.enumerate() {
            let line = line.map_err(|e| e.to_string())?;
            let mut v: Value = serde_json::from_str(&line).map_err(|e| bad(&format!("line {}: {e}", i + 2)))?;
            let role = v["role"].as_str().unwrap_or("").to_string();
            if let Some(o) = v.as_object_mut() {
                o.remove("role");
            }
            let g: RecallGame = serde_json::from_value(v).map_err(|e| bad(&format!("line {}: {e}", i + 2)))?;
            match role.as_str() {
                "game" => games.push(g),
                "heldout" => heldout.push(g),
                _ => return Err(bad(&format!("line {}: role {role:?}", i + 2))),
            }
        }
        Ok(Self::assemble(ps, seed, games, heldout))
    }
}

// ---------------------------------------------------------------------------
// Positions
// ---------------------------------------------------------------------------

/// 64 squares as 4-bit piece codes (0 empty, 1..=6 white PNBRQK, 7..=12 black),
/// 16 squares to a word.
pub fn pack(board: &Board) -> [u64; 4] {
    let mut w = [0u64; 4];
    for s in 0..64u32 {
        let code = match board.piece_at(Square::new(s)) {
            None => 0,
            Some(p) => p.role as u64 + if p.color == Color::White { 0 } else { 6 },
        };
        w[(s / 16) as usize] |= code << (4 * (s % 16));
    }
    w
}

/// Squares on which two packed boards differ.
pub fn hamming(a: &[u64; 4], b: &[u64; 4]) -> u32 {
    let mut d = 0;
    for i in 0..4 {
        let x = a[i] ^ b[i];
        d += ((x | x >> 1 | x >> 2 | x >> 3) & 0x1111_1111_1111_1111).count_ones();
    }
    d
}

#[derive(Clone, Copy, Debug)]
pub struct Anchor {
    pub key: u64,
    pub game: u32,
    pub ply: u16,
    pub board: [u64; 4],
}

/// The positions of a store: every ply's key (sorted, for membership) and the
/// anchor positions with their boards.
pub struct PositionIndex {
    all: Vec<u64>,
    pub anchors: Vec<Anchor>,
}

impl PositionIndex {
    /// Replays every game, in parallel.
    pub fn build(store: &RecallStore) -> Self {
        let per_game: Vec<Vec<(u64, Option<[u64; 4]>)>> = store.games.par_iter().map(|g| g.replay()).collect();
        let mut all = Vec::with_capacity(per_game.iter().map(Vec::len).sum());
        let mut anchors = Vec::new();
        for (gi, keys) in per_game.iter().enumerate() {
            for (i, (key, board)) in keys.iter().enumerate() {
                all.push(*key);
                if let Some(board) = board {
                    anchors.push(Anchor { key: *key, game: gi as u32, ply: i as u16 + 1, board: *board });
                }
            }
        }
        all.par_sort_unstable();
        all.dedup();
        Self { all, anchors }
    }
    /// Does `key` occur at any ply of any stored game?
    pub fn contains(&self, key: u64) -> bool {
        self.all.binary_search(&key).is_ok()
    }
}

// ---------------------------------------------------------------------------
// Cues
// ---------------------------------------------------------------------------

/// A fixed cue: one position, and where it came from.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecallCase {
    /// One of [`KINDS`].
    pub kind: String,
    pub fen: String,
    /// The stored game of an `exact` or `near` cue.
    pub game: Option<String>,
    /// Plies played in `game` before the cue position.
    pub ply: u32,
    /// Seeds the candidates.
    pub seed: u64,
}

impl RecallCase {
    /// Does the cue come from a stored game (`seen` is true)?
    pub fn from_store(&self) -> bool {
        matches!(self.kind.as_str(), "exact" | "near" | "far")
    }
}

/// `pos` with its pieces on random squares: same material, kings not adjacent,
/// pawns off the first and last ranks, no castling or en passant, the side to
/// move kept. `None` if no legal placement turns up in 1000 tries.
pub fn shuffle_position(pos: &Chess, rng: &mut dyn RngCore) -> Option<Chess> {
    let mut pieces: Vec<Piece> = pos.board().clone().into_iter().map(|(_, p)| p).collect();
    pieces.sort_by_key(|p| (p.role != Role::King, p.color as u8, p.role as u8));
    for _ in 0..1000 {
        let mut free: Vec<Square> = Square::ALL.to_vec();
        free.shuffle(rng);
        let mut board = Board::empty();
        let mut kings: Vec<Square> = Vec::new();
        let mut ok = true;
        for p in &pieces {
            let pick = free.iter().position(|&s| match p.role {
                Role::Pawn => !matches!(s.rank(), Rank::First | Rank::Eighth),
                Role::King => kings.iter().all(|&k| k.distance(s) > 1),
                _ => true,
            });
            let Some(i) = pick else {
                ok = false;
                break;
            };
            let s = free.swap_remove(i);
            board.set_piece_at(s, *p);
            if p.role == Role::King {
                kings.push(s);
            }
        }
        if !ok {
            continue;
        }
        let mut setup = Setup::empty();
        setup.board = board;
        setup.turn = pos.turn();
        if let Ok(shuffled) = Chess::from_setup(setup, CastlingMode::Standard) {
            if !shuffled.legal_moves().is_empty() && shuffled.board().material() == pos.board().material() {
                return Some(shuffled);
            }
        }
    }
    None
}

/// What a decider reads: the position, and for the oracle alone the answer key.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecallView {
    pub fen: String,
    /// The cue's stored game and ply. Only [`OracleDecider`] reads this.
    pub oracle: Option<(String, u32)>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RecallState {
    pub answered: bool,
    /// The `seen` answer's probability.
    pub seen_p: f32,
    /// `(id, correct)` of each graded question.
    pub correct: Vec<(String, bool)>,
    /// `(id, options)` of each Choice.
    pub k: Vec<(String, u32)>,
}

/// The answer of question `id` for a game at `ply`, as an option key.
pub fn game_key(g: &RecallGame, ply: u32, id: &str) -> Option<String> {
    match id {
        "white" => Some(g.white.clone()),
        "black" => Some(g.black.clone()),
        "day" => Some(format!("{:02}", g.day())),
        "hour" => Some(hour_key(g.hour_bin())),
        "event" => Some(g.event.clone()),
        "next" => g.move_at(ply as usize).map(String::from),
        "result" => Some(g.result.clone()),
        _ => None,
    }
}

fn hour_key(bin: u32) -> String {
    format!("{:02}-{:02}", bin * 4, bin * 4 + 3)
}

/// The domain. Holds the store and its position index.
pub struct ChessRecall {
    store: Arc<RecallStore>,
    index: Arc<PositionIndex>,
}

impl ChessRecall {
    pub fn new(store: Arc<RecallStore>, index: Arc<PositionIndex>) -> Self {
        Self { store, index }
    }
    pub fn store(&self) -> &Arc<RecallStore> {
        &self.store
    }

    /// A cue of `kind` (one of [`KINDS`]). `None` if the store cannot make
    /// one (no games, no held-out games for `novel`).
    pub fn cue(&self, rng: &mut dyn RngCore, kind: &str) -> Option<RecallCase> {
        let case = |kind: &str, pos: &Chess, game: Option<&RecallGame>, ply: u32, rng: &mut dyn RngCore| RecallCase {
            kind: kind.into(),
            fen: to_fen(pos),
            game: game.map(|g| g.id.clone()),
            ply,
            seed: rng.next_u64(),
        };
        match kind {
            "exact" => {
                let (g, p) = self.anchor(rng)?;
                Some(case(kind, &g.position_at(p as usize)?, Some(g), p, rng))
            }
            "near" => {
                for _ in 0..1000 {
                    let (g, p) = self.anchor(rng)?;
                    let d = rng.random_range(1..=NEAR_MAX);
                    let q = if rng.random_bool(0.5) { p + d } else { p - d };
                    // The cue needs a next move, so q < plies.
                    if q as usize >= g.plies() {
                        continue;
                    }
                    let keys = g.replay();
                    let key_at = |ply: u32| keys.get(ply as usize - 1).map(|k| k.0);
                    let cue = key_at(q)?;
                    if anchor_plies(g.plies()).into_iter().all(|a| key_at(a) != Some(cue)) {
                        return Some(case(kind, &g.position_at(q as usize)?, Some(g), q, rng));
                    }
                }
                None
            }
            "novel" => {
                for _ in 0..1000 {
                    let g = self.store.heldout.get(rng.random_range(0..self.store.heldout.len().max(1)))?;
                    let last = g.plies().saturating_sub(2) as u32;
                    if last < ANCHOR_FIRST {
                        continue;
                    }
                    let p = rng.random_range(ANCHOR_FIRST..=last);
                    let pos = g.position_at(p as usize)?;
                    if !self.index.contains(position_key(&pos)) {
                        return Some(case(kind, &pos, None, 0, rng));
                    }
                }
                None
            }
            "shuffled" => {
                for _ in 0..1000 {
                    let (g, p) = self.anchor(rng)?;
                    let pos = shuffle_position(&g.position_at(p as usize)?, rng)?;
                    if !self.index.contains(position_key(&pos)) {
                        return Some(case(kind, &pos, None, 0, rng));
                    }
                }
                None
            }
            _ => None,
        }
    }

    /// A `far` cue at byte budget `budget` (carlsen-test.md §11.1): a ply of a
    /// random stored game that is 15..=30 plies from the nearest anchor
    /// `near-sub` keeps, and whose position is no anchor position of the game.
    /// Games with no such ply are redrawn. `None` if none turns up in 100,000
    /// draws.
    pub fn cue_far(&self, rng: &mut dyn RngCore, budget: usize) -> Option<RecallCase> {
        let games = &self.store.games;
        for _ in 0..100_000 {
            let g = games.get(rng.random_range(0..games.len().max(1)))?;
            let ok = far_plies(g.plies(), budget);
            if ok.is_empty() {
                continue;
            }
            let q = ok[rng.random_range(0..ok.len())];
            let keys = g.replay();
            let key_at = |ply: u32| keys.get(ply as usize - 1).map(|k| k.0);
            let Some(cue) = key_at(q) else { continue };
            if anchor_plies(g.plies()).into_iter().any(|a| key_at(a) == Some(cue)) {
                continue;
            }
            let pos = g.position_at(q as usize)?;
            return Some(RecallCase { kind: "far".into(), fen: to_fen(&pos), game: Some(g.id.clone()), ply: q, seed: rng.next_u64() });
        }
        None
    }

    /// Share of stored games that have a `far` ply at `budget`.
    pub fn far_share(&self, budget: usize) -> f64 {
        let n = self.store.games.iter().filter(|g| !far_plies(g.plies(), budget).is_empty()).count();
        n as f64 / self.store.games.len().max(1) as f64
    }

    /// An anchor ply of a random stored game.
    fn anchor(&self, rng: &mut dyn RngCore) -> Option<(&RecallGame, u32)> {
        let games = &self.store.games;
        for _ in 0..1000 {
            let g = games.get(rng.random_range(0..games.len().max(1)))?;
            let a = anchor_plies(g.plies());
            if !a.is_empty() {
                return Some((g, a[rng.random_range(0..a.len())]));
            }
        }
        None
    }

    /// The candidates of a `white`/`black` question: the truth (if any) and
    /// distinct store players, in a seeded order.
    fn candidates(&self, case: &RecallCase, who: &str, truth: Option<&str>) -> Vec<Opt> {
        let players = &self.store.players;
        let mut rng = rand::rngs::StdRng::seed_from_u64(hash_seq(case.seed, who.bytes().map(u64::from)));
        let want = CANDIDATES - truth.is_some() as usize;
        let mut names: Vec<String> = sample(&mut rng, players.len(), (want + 1).min(players.len()))
            .into_iter()
            .map(|i| players[i].clone())
            .filter(|p| Some(p.as_str()) != truth)
            .take(want)
            .collect();
        if let Some(t) = truth {
            let at = rng.random_range(0..=names.len());
            names.insert(at, t.to_string());
        }
        names.into_iter().enumerate().map(|(i, n)| Opt { key: n.clone(), text: n, class: i as u32 }).collect()
    }

    fn game_of(&self, case: &RecallCase) -> Option<&RecallGame> {
        case.game.as_deref().and_then(|id| self.store.game(id))
    }

    /// The true option key of question `id`, for graded cases.
    fn truth(&self, case: &RecallCase, id: &str) -> Option<String> {
        game_key(self.game_of(case)?, case.ply, id)
    }
}

fn simple_opts(keys: impl IntoIterator<Item = String>) -> Vec<Opt> {
    keys.into_iter().enumerate().map(|(i, k)| Opt { text: k.clone(), key: k, class: i as u32 }).collect()
}

impl Domain for ChessRecall {
    type Case = RecallCase;
    type State = RecallState;
    type View = RecallView;

    fn name(&self) -> &'static str {
        "chess_recall"
    }
    fn version(&self) -> &'static str {
        "chess_recall-1"
    }
    fn spaces(&self) -> Vec<Space> {
        vec![CAND_SPACE, DAY_SPACE, HOUR_SPACE, EVENT_SPACE, MOVE_SPACE, RESULT_SPACE]
    }

    /// A cue of a random kind, redrawn until its key falls in `split`.
    /// Panics if the store cannot cue (see [`ChessRecall::cue`]).
    fn sample(&self, rng: &mut dyn RngCore, split: Split) -> RecallCase {
        for _ in 0..100_000 {
            let kind = KINDS[rng.random_range(0..KINDS.len())];
            let case = self.cue(rng, kind).unwrap_or_else(|| panic!("chess_recall: the store cannot cue {kind}"));
            if split_of(self.key(&case)) == split {
                return case;
            }
        }
        unreachable!("no case fell in the requested split");
    }

    fn key(&self, c: &RecallCase) -> u64 {
        let tag = |s: &str| s.bytes().map(u64::from).chain([0xFF]).collect::<Vec<_>>();
        let words = tag(&c.kind).into_iter().chain(tag(&c.fen)).chain(tag(c.game.as_deref().unwrap_or(""))).chain([c.ply as u64, c.seed]);
        hash_seq(0x7EC4_11C0, words)
    }

    fn initial(&self, _case: &RecallCase) -> RecallState {
        RecallState::default()
    }

    /// Empty once answered, or if the position does not parse.
    fn questions(&self, case: &RecallCase, s: &RecallState) -> Questions {
        if s.answered {
            return Vec::new();
        }
        let Ok(pos) = parse_fen(&case.fen) else { return Vec::new() };
        let moves = legal_options(&pos);
        if moves.is_empty() || self.store.players.is_empty() {
            return Vec::new();
        }
        let truth = |id: &str| self.truth(case, id);
        let choice = |prompt: &str, space: Space, options: Vec<Opt>| Question::Choice { prompt: prompt.into(), space, options };
        vec![
            ("seen".into(), Question::Bool { prompt: "Is this position from a game in the store?".into() }),
            (
                "white".into(),
                choice("Who played White?", CAND_SPACE, self.candidates(case, "white", truth("white").as_deref())),
            ),
            (
                "black".into(),
                choice("Who played Black?", CAND_SPACE, self.candidates(case, "black", truth("black").as_deref())),
            ),
            ("day".into(), choice("Which day of the month was it played?", DAY_SPACE, simple_opts((1..=31).map(|d| format!("{d:02}"))))),
            ("hour".into(), choice("In which four-hour UTC bin?", HOUR_SPACE, simple_opts((0..6).map(hour_key)))),
            ("event".into(), choice("What kind of event was it?", EVENT_SPACE, simple_opts(self.store.event_kinds.iter().cloned()))),
            ("next".into(), choice("Which move was played next?", MOVE_SPACE, moves)),
            ("result".into(), choice("How did the game end?", RESULT_SPACE, simple_opts(RESULTS.iter().map(|r| r.to_string())))),
        ]
    }

    fn transition(&self, case: &RecallCase, s: &RecallState, a: &Answers) -> Result<RecallState, EpisodeError> {
        let qs = self.questions(case, s);
        let graded_all = case.from_store();
        let mut st = RecallState { answered: true, ..Default::default() };
        for ((id, q), (_, ans)) in qs.iter().zip(a) {
            match (q, ans) {
                (Question::Bool { .. }, Answer::Bool { p }) => {
                    st.seen_p = *p;
                    st.correct.push((id.clone(), (*p > 0.5) == case.from_store()));
                }
                (Question::Choice { options, .. }, Answer::Choice { pick, .. }) => {
                    st.k.push((id.clone(), options.len() as u32));
                    if graded_all {
                        let truth = self.truth(case, id);
                        let ok = truth.is_some_and(|t| options.get(*pick).is_some_and(|o| o.key == t));
                        st.correct.push((id.clone(), ok));
                    }
                }
                _ => return Err(EpisodeError::Domain(format!("{id}: answer does not fit the question"))),
            }
        }
        Ok(st)
    }

    fn view(&self, case: &RecallCase, _s: &RecallState) -> RecallView {
        let oracle = case.from_store().then(|| case.game.clone().map(|g| (g, case.ply))).flatten();
        RecallView { fen: case.fen.clone(), oracle }
    }

    fn outcome(&self, case: &RecallCase, s: &RecallState, _ended: Ending) -> Outcome {
        if !s.answered || s.correct.is_empty() {
            return Outcome { score: 0.0, facts: json!({ "kind": case.kind, "answered": false }) };
        }
        let right = s.correct.iter().filter(|(_, ok)| *ok).count();
        let correct: BTreeMap<&str, bool> = s.correct.iter().map(|(i, ok)| (i.as_str(), *ok)).collect();
        let k: BTreeMap<&str, u32> = s.k.iter().map(|(i, k)| (i.as_str(), *k)).collect();
        Outcome {
            score: right as f32 / s.correct.len() as f32,
            facts: json!({
                "kind": case.kind, "answered": true, "game": case.game, "ply": case.ply,
                "seen_p": s.seen_p, "seen_truth": case.from_store(),
                "graded": s.correct.iter().map(|(i, _)| i).collect::<Vec<_>>(),
                "correct": correct, "k": k,
            }),
        }
    }
}

// ---------------------------------------------------------------------------
// Deciders
// ---------------------------------------------------------------------------

/// A Choice answer from per-option `votes`: probabilities are the vote shares,
/// the pick is a vote maximum (ties broken by `rng`); no votes is uniform and
/// a random pick.
fn vote_choice(votes: &[f32], rng: &mut dyn RngCore) -> Answer {
    let total: f32 = votes.iter().sum();
    let max = votes.iter().cloned().fold(0.0f32, f32::max);
    if total <= 0.0 || max <= 0.0 {
        let n = votes.len();
        return Answer::Choice { pick: rng.random_range(0..n), probs: vec![1.0 / n as f32; n] };
    }
    let ties: Vec<usize> = (0..votes.len()).filter(|&i| votes[i] >= max).collect();
    let pick = ties[rng.random_range(0..ties.len())];
    Answer::Choice { pick, probs: votes.iter().map(|v| v / total).collect() }
}

/// Answers from matched `(game, ply, weight)` entries: each Choice is voted by
/// the games' true answers; no match is uniform.
fn answer_from(
    store: &RecallStore,
    matches: &[(usize, u32, f32)],
    seen_p: f32,
    qs: &Questions,
    rng: &mut dyn RngCore,
) -> Result<Answers, EpisodeError> {
    let mut out = Vec::with_capacity(qs.len());
    for (id, q) in qs {
        let a = match q {
            Question::Bool { .. } => Answer::Bool { p: seen_p },
            Question::Choice { options, .. } => {
                let mut votes = vec![0.0f32; options.len()];
                for &(gi, ply, w) in matches {
                    if let Some(key) = store.games.get(gi).and_then(|g| game_key(g, ply, id)) {
                        if let Some(i) = options.iter().position(|o| o.key == key) {
                            votes[i] += w;
                        }
                    }
                }
                vote_choice(&votes, rng)
            }
            _ => return Err(EpisodeError::Decider(format!("{id}: only Bool and Choice questions are answered"))),
        };
        out.push((id.clone(), a));
    }
    Ok(out)
}

/// Uniform answers: `seen` at 0.5, a random pick everywhere.
pub struct ChanceDecider {
    store: Arc<RecallStore>,
    rng: rand::rngs::StdRng,
}

impl ChanceDecider {
    pub fn new(store: Arc<RecallStore>, seed: u64) -> Self {
        Self { store, rng: rand::rngs::StdRng::seed_from_u64(seed) }
    }
}

impl Decider<RecallView> for ChanceDecider {
    fn name(&self) -> String {
        "chance".into()
    }
    fn decide(&mut self, _view: &RecallView, q: &Questions) -> Result<Answers, EpisodeError> {
        answer_from(&self.store, &[], 0.5, q, &mut self.rng)
    }
}

/// The ceiling: reads the cue's game from the view. `seen` is 1 for a cue
/// with a game and 0 without; everything else is uniform when there is none.
pub struct OracleDecider {
    store: Arc<RecallStore>,
    rng: rand::rngs::StdRng,
}

impl OracleDecider {
    pub fn new(store: Arc<RecallStore>, seed: u64) -> Self {
        Self { store, rng: rand::rngs::StdRng::seed_from_u64(seed) }
    }
}

impl Decider<RecallView> for OracleDecider {
    fn name(&self) -> String {
        "oracle".into()
    }
    fn decide(&mut self, view: &RecallView, q: &Questions) -> Result<Answers, EpisodeError> {
        let hit = view.oracle.as_ref().and_then(|(id, ply)| {
            let gi = *self.store.by_id.get(id)?;
            Some((gi, *ply, 1.0))
        });
        let matches: Vec<_> = hit.into_iter().collect();
        answer_from(&self.store, &matches, if hit.is_some() { 1.0 } else { 0.0 }, q, &mut self.rng)
    }
}

/// A lookup of the anchor positions by key: perfect on `exact`, blind on `near`.
/// Games sharing the position vote.
pub struct ExactDecider {
    store: Arc<RecallStore>,
    map: HashMap<u64, Vec<(u32, u16)>>,
    rng: rand::rngs::StdRng,
}

impl ExactDecider {
    pub fn new(store: Arc<RecallStore>, index: &PositionIndex, seed: u64) -> Self {
        let mut map: HashMap<u64, Vec<(u32, u16)>> = HashMap::with_capacity(index.anchors.len());
        for a in &index.anchors {
            map.entry(a.key).or_default().push((a.game, a.ply));
        }
        Self { store, map, rng: rand::rngs::StdRng::seed_from_u64(seed) }
    }
}

impl Decider<RecallView> for ExactDecider {
    fn name(&self) -> String {
        "exact".into()
    }
    fn decide(&mut self, view: &RecallView, q: &Questions) -> Result<Answers, EpisodeError> {
        let pos = parse_fen(&view.fen).map_err(EpisodeError::Decider)?;
        let hits = self.map.get(&position_key(&pos));
        let matches: Vec<(usize, u32, f32)> =
            hits.into_iter().flatten().map(|&(g, p)| (g as usize, p as u32, 1.0)).collect();
        answer_from(&self.store, &matches, if hits.is_some() { EXACT_HIT_P } else { MISS_P }, q, &mut self.rng)
    }
}

/// Nearest anchors by square-wise Hamming distance on the 64 squares (raw
/// "pixel" similarity), `k` of them vote. `seen` is a fixed logistic of the
/// nearest distance `d`: `1 / (1 + exp((d - 4) / 1.5))`.
///
/// The scan is exhaustive over packed boards (32 bytes a position, a nibble
/// compare per word) in parallel chunks: no bucketing by material, because a
/// `near` cue crosses captures and promotions and would leave its bucket.
pub struct NearDecider {
    store: Arc<RecallStore>,
    index: Arc<PositionIndex>,
    k: usize,
    rng: rand::rngs::StdRng,
}

impl NearDecider {
    pub fn new(store: Arc<RecallStore>, index: Arc<PositionIndex>, k: usize, seed: u64) -> Self {
        Self { store, index, k: k.max(1), rng: rand::rngs::StdRng::seed_from_u64(seed) }
    }

    /// The `k` nearest anchors as `(distance, anchor index)`, nearest first,
    /// ties by anchor index.
    pub fn nearest(&self, board: &[u64; 4]) -> Vec<(u32, usize)> {
        let k = self.k;
        let push = |v: &mut Vec<(u32, usize)>, item: (u32, usize)| {
            if v.len() < k || item < *v.last().unwrap() {
                let at = v.partition_point(|x| *x < item);
                v.insert(at, item);
                v.truncate(k);
            }
        };
        const CHUNK: usize = 1 << 14;
        self.index
            .anchors
            .par_chunks(CHUNK)
            .enumerate()
            .map(|(c, chunk)| {
                let mut v = Vec::with_capacity(k + 1);
                for (i, a) in chunk.iter().enumerate() {
                    push(&mut v, (hamming(board, &a.board), c * CHUNK + i));
                }
                v
            })
            .reduce(Vec::new, |mut a, b| {
                for item in b {
                    push(&mut a, item);
                }
                a
            })
    }
}

impl Decider<RecallView> for NearDecider {
    fn name(&self) -> String {
        format!("near(k={})", self.k)
    }
    fn decide(&mut self, view: &RecallView, q: &Questions) -> Result<Answers, EpisodeError> {
        let pos = parse_fen(&view.fen).map_err(EpisodeError::Decider)?;
        let near = self.nearest(&pack(pos.board()));
        let seen_p = match near.first() {
            Some(&(d, _)) => 1.0 / (1.0 + ((d as f32 - 4.0) / 1.5).exp()),
            None => MISS_P,
        };
        let matches: Vec<(usize, u32, f32)> = near
            .iter()
            .map(|&(_, i)| {
                let a = &self.index.anchors[i];
                (a.game as usize, a.ply as u32, 1.0)
            })
            .collect();
        answer_from(&self.store, &matches, seen_p, q, &mut self.rng)
    }
}

// ---------------------------------------------------------------------------
// Memories at a fixed byte budget (M3b, docs/design/carlsen-test.md §9)
// ---------------------------------------------------------------------------
//
// Four systems, each a `Decider` that votes for games and reads their metadata
// like `NearDecider`. Each reports the bytes of its index with [`Indexed`]:
// the bytes of the codes (`near-sub`, `sketch`, `episodic`: the packed boards,
// 64-bit codes, u16 unit ids) or of the table (`chunks`: `4 x slots`), nothing
// else. Not counted, as §9 says: per-game metadata (the answers), and the
// side tables that attribute a code to its game and ply (per-game offsets;
// the ply follows from the anchor's ordinal), which every code system needs
// alike and `chunks` does not.

/// A decider with a measured index.
pub trait Indexed {
    /// Bytes of codes or table, as defined in the section comment.
    fn index_bytes(&self) -> usize;
    /// Codes (anchors) or table slots held.
    fn entries(&self) -> usize;
}

/// `m` of `n` indices, evenly spaced and centred: `(2i + 1) n / 2m`; all of
/// them when `m >= n`.
pub(crate) fn evenly(n: usize, m: usize) -> Vec<usize> {
    if m >= n {
        return (0..n).collect();
    }
    (0..m).map(|i| (2 * i + 1) * n / (2 * m)).collect()
}

/// At most `m` anchors per game, evenly spaced over the game's anchors, as
/// indices into `index.anchors` (which are grouped by game, in ply order).
fn subsample(index: &PositionIndex, m: usize) -> Vec<usize> {
    let a = &index.anchors;
    let mut out = Vec::new();
    let mut s = 0;
    while s < a.len() {
        let mut e = s;
        while e < a.len() && a[e].game == a[s].game {
            e += 1;
        }
        out.extend(evenly(e - s, m).into_iter().map(|i| s + i));
        s = e;
    }
    out
}

/// The `k` entries of `0..n` with the smallest `dist`, as `(dist, index)`,
/// nearest first, ties by index. In parallel chunks.
fn top_k(n: usize, k: usize, dist: impl Fn(usize) -> u32 + Sync) -> Vec<(u32, usize)> {
    let k = k.max(1);
    let push = |v: &mut Vec<(u32, usize)>, item: (u32, usize)| {
        if v.len() < k || item < *v.last().unwrap() {
            let at = v.partition_point(|x| *x < item);
            v.insert(at, item);
            v.truncate(k);
        }
    };
    const CHUNK: usize = 1 << 14;
    let chunks = n.div_ceil(CHUNK);
    (0..chunks)
        .into_par_iter()
        .map(|c| {
            let mut v = Vec::with_capacity(k + 1);
            for i in c * CHUNK..((c + 1) * CHUNK).min(n) {
                push(&mut v, (dist(i), i));
            }
            v
        })
        .reduce(Vec::new, |mut a, b| {
            for item in b {
                push(&mut a, item);
            }
            a
        })
}

/// A logistic squash `1 / (1 + exp((d - mid) / scale))` of a distance.
fn squash(d: f32, mid: f32, scale: f32) -> f32 {
    1.0 / (1.0 + ((d - mid) / scale).exp())
}

/// The piece codes of a packed board, by square (see [`pack`]).
pub(crate) fn squares_of(b: &[u64; 4]) -> [u8; 64] {
    let mut s = [0u8; 64];
    for (i, c) in s.iter_mut().enumerate() {
        *c = ((b[i / 16] >> (4 * (i % 16))) & 0xF) as u8;
    }
    s
}

/// `near`, subsampled: `floor(B / 32)` evenly spaced anchors per game (32 B
/// each, the packed board), then exactly [`NearDecider`] over them. With room
/// for every anchor it is `NearDecider`.
pub struct NearSubDecider {
    inner: NearDecider,
    budget: usize,
}

impl NearSubDecider {
    pub fn new(store: Arc<RecallStore>, index: &PositionIndex, k: usize, budget: usize, seed: u64) -> Self {
        let anchors = subsample(index, budget / 32).into_iter().map(|i| index.anchors[i]).collect();
        let sub = Arc::new(PositionIndex { all: Vec::new(), anchors });
        Self { inner: NearDecider::new(store, sub, k, seed), budget }
    }
}

impl Indexed for NearSubDecider {
    fn index_bytes(&self) -> usize {
        self.inner.index.anchors.len() * std::mem::size_of::<[u64; 4]>()
    }
    fn entries(&self) -> usize {
        self.inner.index.anchors.len()
    }
}

impl Decider<RecallView> for NearSubDecider {
    fn name(&self) -> String {
        format!("near-sub(B={},k={})", self.budget, self.inner.k)
    }
    fn decide(&mut self, view: &RecallView, q: &Questions) -> Result<Answers, EpisodeError> {
        self.inner.decide(view, q)
    }
}

/// Features of the piece-square one-hot: `(code - 1) * 64 + square`, 768 of them.
pub const PIECE_SQUARE_DIM: usize = 768;

pub(crate) fn piece_square_active(b: &[u64; 4]) -> Vec<usize> {
    squares_of(b).iter().enumerate().filter(|&(_, &c)| c != 0).map(|(s, &c)| (c as usize - 1) * 64 + s).collect()
}

/// Random-hyperplane code (SimHash) of the 768-dim piece-square one-hot:
/// bit `j` is the sign of `<h_j, x>`, hyperplanes Gaussian and seeded.
pub struct SimHash {
    /// `planes[f * 64 + j]`: component `f` of hyperplane `j`.
    planes: Vec<f32>,
}

impl SimHash {
    pub fn new(seed: u64) -> Self {
        let mut rng = rand::rngs::StdRng::seed_from_u64(mix64(seed ^ 0x51_4D_48_41_53_48));
        let mut gauss = || {
            let (u, v): (f32, f32) = (rng.random_range(f32::EPSILON..1.0), rng.random_range(0.0..1.0));
            (-2.0 * u.ln()).sqrt() * (std::f32::consts::TAU * v).cos()
        };
        Self { planes: (0..PIECE_SQUARE_DIM * 64).map(|_| gauss()).collect() }
    }
    /// The hyperplanes, `planes[f * 64 + j]`: component `f` of hyperplane `j`.
    pub fn planes(&self) -> &[f32] {
        &self.planes
    }
    pub fn code(&self, board: &[u64; 4]) -> u64 {
        let mut acc = [0.0f32; 64];
        for f in piece_square_active(board) {
            for (a, p) in acc.iter_mut().zip(&self.planes[f * 64..f * 64 + 64]) {
                *a += p;
            }
        }
        acc.iter().enumerate().fold(0u64, |c, (j, &a)| c | ((a > 0.0) as u64) << j)
    }
}

/// A map from a packed board to a 64-bit code (8 B), compared by Hamming
/// distance.
pub trait BoardCoder: Send + Sync {
    fn code(&self, board: &[u64; 4]) -> u64;
    /// Codes of many boards (a coder with a batched forward overrides this).
    fn codes(&self, boards: &[[u64; 4]]) -> Vec<u64> {
        boards.iter().map(|b| self.code(b)).collect()
    }
}

impl BoardCoder for SimHash {
    fn code(&self, board: &[u64; 4]) -> u64 {
        SimHash::code(self, board)
    }
}

/// Anchors as 64-bit codes, `B / 8` per game; the top `k` by Hamming
/// distance vote. `seen` is `squash(nearest distance, 12, 3)`. The code is a
/// SimHash ([`SketchDecider::new`], arm `sketch`) or any [`BoardCoder`]
/// ([`SketchDecider::with_coder`], arm `learned` of M3c).
pub struct SketchDecider {
    store: Arc<RecallStore>,
    hash: Box<dyn BoardCoder>,
    label: &'static str,
    codes: Vec<u64>,
    /// `(game, ply)` of each code (derivable, see the section comment).
    owner: Vec<(u32, u16)>,
    k: usize,
    budget: usize,
    rng: rand::rngs::StdRng,
}

impl SketchDecider {
    pub fn new(store: Arc<RecallStore>, index: &PositionIndex, k: usize, budget: usize, seed: u64) -> Self {
        Self::with_coder(store, index, k, budget, seed, Box::new(SimHash::new(seed)), "sketch")
    }

    pub fn with_coder(
        store: Arc<RecallStore>,
        index: &PositionIndex,
        k: usize,
        budget: usize,
        seed: u64,
        hash: Box<dyn BoardCoder>,
        label: &'static str,
    ) -> Self {
        let pick = subsample(index, budget / 8);
        let boards: Vec<[u64; 4]> = pick.iter().map(|&i| index.anchors[i].board).collect();
        let codes: Vec<u64> = boards.par_chunks(256).map(|c| hash.codes(c)).collect::<Vec<_>>().concat();
        let owner = pick.iter().map(|&i| (index.anchors[i].game, index.anchors[i].ply)).collect();
        Self { store, hash, label, codes, owner, k: k.max(1), budget, rng: rand::rngs::StdRng::seed_from_u64(seed) }
    }
}

impl Indexed for SketchDecider {
    fn index_bytes(&self) -> usize {
        self.codes.len() * std::mem::size_of::<u64>()
    }
    fn entries(&self) -> usize {
        self.codes.len()
    }
}

/// Votes of `(distance, entry)` hits, weight 1 each, to `(game, ply, weight)`.
fn hits_to_matches(owner: &[(u32, u16)], hits: &[(u32, usize)]) -> Vec<(usize, u32, f32)> {
    hits.iter().map(|&(_, i)| (owner[i].0 as usize, owner[i].1 as u32, 1.0)).collect()
}

impl Decider<RecallView> for SketchDecider {
    fn name(&self) -> String {
        format!("{}(B={},k={})", self.label, self.budget, self.k)
    }
    fn decide(&mut self, view: &RecallView, q: &Questions) -> Result<Answers, EpisodeError> {
        let pos = parse_fen(&view.fen).map_err(EpisodeError::Decider)?;
        let c = self.hash.code(&pack(pos.board()));
        let hits = top_k(self.codes.len(), self.k, |i| (self.codes[i] ^ c).count_ones());
        let seen_p = hits.first().map_or(MISS_P, |&(d, _)| squash(d as f32, 12.0, 3.0));
        answer_from(&self.store, &hits_to_matches(&self.owner, &hits), seen_p, q, &mut self.rng)
    }
}

/// kWTA code length of [`EpisodicDecider`] (u16 unit ids: 2 B each).
pub const EPISODIC_K: usize = 8;
/// Index units of [`EpisodicDecider`].
pub const EPISODIC_DIM: usize = 1024;

/// `modgrad-memory`'s episodic index code: `kWTA(P x)` of the piece-square
/// one-hot with a fixed random projection `P` ([`IndexProjection`], 768 to
/// [`EPISODIC_DIM`] units) and `k = EPISODIC_K` winners kept as u16 ids, 16 B
/// an anchor, `B / 16` anchors per game. Retrieval by code overlap (most
/// shared units first); `seen` is the best overlap over `k`.
pub struct EpisodicDecider {
    store: Arc<RecallStore>,
    proj: IndexProjection,
    /// `EPISODIC_K` unit ids per anchor, sorted.
    codes: Vec<u16>,
    owner: Vec<(u32, u16)>,
    top: usize,
    budget: usize,
    rng: rand::rngs::StdRng,
}

impl EpisodicDecider {
    pub fn new(store: Arc<RecallStore>, index: &PositionIndex, top: usize, budget: usize, seed: u64) -> Self {
        let proj = IndexProjection::new(PIECE_SQUARE_DIM, EPISODIC_DIM, mix64(seed ^ 0x45_50_49_53));
        let pick = subsample(index, budget / (2 * EPISODIC_K));
        let per: Vec<Vec<u32>> =
            pick.par_iter().map(|&i| proj.code_active(&piece_square_active(&index.anchors[i].board), EPISODIC_K)).collect();
        let codes = per.iter().flat_map(|c| c.iter().map(|&u| u as u16)).collect();
        let owner = pick.iter().map(|&i| (index.anchors[i].game, index.anchors[i].ply)).collect();
        Self { store, proj, codes, owner, top: top.max(1), budget, rng: rand::rngs::StdRng::seed_from_u64(seed) }
    }
}

impl Indexed for EpisodicDecider {
    fn index_bytes(&self) -> usize {
        self.codes.len() * std::mem::size_of::<u16>()
    }
    fn entries(&self) -> usize {
        self.owner.len()
    }
}

impl Decider<RecallView> for EpisodicDecider {
    fn name(&self) -> String {
        format!("episodic(B={},k={})", self.budget, EPISODIC_K)
    }
    fn decide(&mut self, view: &RecallView, q: &Questions) -> Result<Answers, EpisodeError> {
        let pos = parse_fen(&view.fen).map_err(EpisodeError::Decider)?;
        let cue = self.proj.code_active(&piece_square_active(&pack(pos.board())), EPISODIC_K);
        let mut bits = [0u64; EPISODIC_DIM / 64];
        for &u in &cue {
            bits[u as usize / 64] |= 1 << (u % 64);
        }
        let hits = top_k(self.owner.len(), self.top, |i| {
            let shared = self.codes[i * EPISODIC_K..(i + 1) * EPISODIC_K]
                .iter()
                .filter(|&&u| bits[u as usize / 64] >> (u % 64) & 1 == 1)
                .count();
            (EPISODIC_K - shared) as u32
        });
        let seen_p = hits.first().map_or(MISS_P, |&(d, _)| 1.0 - d as f32 / EPISODIC_K as f32);
        answer_from(&self.store, &hits_to_matches(&self.owner, &hits), seen_p, q, &mut self.rng)
    }
}

const CHUNK_PAWNS: u64 = 1;
const CHUNK_PIECE_KING: u64 = 2;
const CHUNK_TYPE_SET: u64 = 3;
/// An unwritten slot of the chunk table.
const NO_GAME: u32 = u32::MAX;

/// The chunks of a position (Chase and Simon, in their simplest form), as
/// distinct 64-bit hashes: each side's pawn structure (its pawn set); each
/// piece's square with its own king's square; each piece type's square set
/// (per colour). At most 2 + 32 + 12. A chunk depends on its own pieces only,
/// so moving one piece changes that piece's chunks and its type's set and
/// leaves the rest.
pub fn chunk_features(board: &[u64; 4]) -> Vec<u64> {
    let sq = squares_of(board);
    let mut sets = [0u64; 13];
    let mut king = [64u64; 2];
    for (s, &c) in sq.iter().enumerate() {
        if c != 0 {
            sets[c as usize] |= 1 << s;
            if c == 6 || c == 12 {
                king[(c == 12) as usize] = s as u64;
            }
        }
    }
    let mut out = Vec::with_capacity(46);
    for (c, tag) in [(1usize, 0u64), (7, 1)] {
        out.push(hash_seq(CHUNK_PAWNS, [tag, sets[c]]));
    }
    for (s, &c) in sq.iter().enumerate() {
        if c != 0 {
            out.push(hash_seq(CHUNK_PIECE_KING, [c as u64, s as u64, king[(c > 6) as usize]]));
        }
    }
    for c in 1..=12usize {
        if sets[c] != 0 {
            out.push(hash_seq(CHUNK_TYPE_SET, [c as u64, sets[c]]));
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// A hashed table of `N * B` bytes: `N * B / 4` slots of u32 game ids, keyed
/// by position chunks ([`chunk_features`]). A game writes `B / 4` chunks:
/// the chunks of its anchors seen in the most anchors (ties by a game-keyed
/// hash), to slot `mulhi(mix(chunk), slots)`; a later write overwrites an
/// earlier one (games in store order). No ply is stored.
///
/// A cue reads the slot of each of its chunks; each written slot votes for
/// its game. The `k` games with most votes (ties: lower id) are the matches,
/// weighted by their votes. The ply of a match is its anchor nearest to the
/// cue by square-wise distance, read by replaying the game's moves (game
/// metadata, not index). `seen` is `v / (v + 4)` for `v` the top game's votes.
pub struct ChunksDecider {
    store: Arc<RecallStore>,
    table: Vec<u32>,
    k: usize,
    budget: usize,
    rng: rand::rngs::StdRng,
}

fn slot_of(chunk: u64, slots: usize) -> usize {
    ((u128::from(mix64(chunk)) * slots as u128) >> 64) as usize
}

impl ChunksDecider {
    pub fn new(store: Arc<RecallStore>, index: &PositionIndex, k: usize, budget: usize, seed: u64) -> Self {
        let slots = store.games.len() * (budget / 4);
        let per_game = budget / 4;
        let key = mix64(seed ^ 0x43_48_55_4E_4B);
        let mut ranges = Vec::with_capacity(store.games.len());
        let a = &index.anchors;
        let mut s = 0;
        while s < a.len() {
            let mut e = s;
            while e < a.len() && a[e].game == a[s].game {
                e += 1;
            }
            ranges.push((a[s].game, s, e));
            s = e;
        }
        let picks: Vec<(u32, Vec<u64>)> = ranges
            .par_iter()
            .map(|&(g, s, e)| {
                let mut seen_in: HashMap<u64, u32> = HashMap::new();
                for an in &a[s..e] {
                    for c in chunk_features(&an.board) {
                        *seen_in.entry(c).or_insert(0) += 1;
                    }
                }
                let mut v: Vec<(u32, u64, u64)> =
                    seen_in.into_iter().map(|(c, n)| (u32::MAX - n, mix64(c ^ key ^ u64::from(g)), c)).collect();
                v.sort_unstable();
                v.truncate(per_game);
                (g, v.into_iter().map(|x| x.2).collect())
            })
            .collect();
        let mut table = vec![NO_GAME; slots];
        if slots > 0 {
            for (g, chunks) in &picks {
                for &c in chunks {
                    table[slot_of(c, slots)] = *g;
                }
            }
        }
        Self { store, table, k: k.max(1), budget, rng: rand::rngs::StdRng::seed_from_u64(seed) }
    }

    /// The `k` games most voted by a cue's chunks, as `(votes, game)`.
    pub fn vote(&self, board: &[u64; 4]) -> Vec<(u32, u32)> {
        if self.table.is_empty() {
            return Vec::new();
        }
        let mut games: Vec<u32> = chunk_features(board)
            .into_iter()
            .map(|c| self.table[slot_of(c, self.table.len())])
            .filter(|&g| g != NO_GAME)
            .collect();
        games.sort_unstable();
        let mut votes: Vec<(u32, u32)> = Vec::new();
        for g in games {
            match votes.last_mut() {
                Some(l) if l.1 == g => l.0 += 1,
                _ => votes.push((1, g)),
            }
        }
        votes.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        votes.truncate(self.k);
        votes
    }
}

impl Indexed for ChunksDecider {
    fn index_bytes(&self) -> usize {
        self.table.len() * std::mem::size_of::<u32>()
    }
    fn entries(&self) -> usize {
        self.table.len()
    }
}

impl Decider<RecallView> for ChunksDecider {
    fn name(&self) -> String {
        format!("chunks(B={},k={})", self.budget, self.k)
    }
    fn decide(&mut self, view: &RecallView, q: &Questions) -> Result<Answers, EpisodeError> {
        let pos = parse_fen(&view.fen).map_err(EpisodeError::Decider)?;
        let board = pack(pos.board());
        let votes = self.vote(&board);
        let seen_p = votes.first().map_or(0.0, |&(v, _)| v as f32 / (v as f32 + 4.0));
        let matches: Vec<(usize, u32, f32)> = votes
            .iter()
            .map(|&(v, g)| {
                // The game's anchor nearest to the cue gives the ply (none: no `next`).
                let ply = self.store.games.get(g as usize).and_then(|game| {
                    game.replay()
                        .iter()
                        .enumerate()
                        .filter_map(|(i, (_, b))| b.map(|b| (hamming(&board, &b), i as u32 + 1)))
                        .min()
                        .map(|(_, p)| p)
                });
                (g as usize, ply.unwrap_or(u32::MAX), v as f32)
            })
            .collect();
        answer_from(&self.store, &matches, seen_p, q, &mut self.rng)
    }
}

// ---------------------------------------------------------------------------
// Reports
// ---------------------------------------------------------------------------

/// Area under the ROC curve: the chance that a random positive scores above a
/// random negative (ties count half). `None` if either side is empty.
pub fn auroc(pos: &[f64], neg: &[f64]) -> Option<f64> {
    if pos.is_empty() || neg.is_empty() {
        return None;
    }
    let mut all: Vec<(f64, bool)> = pos.iter().map(|&x| (x, true)).chain(neg.iter().map(|&x| (x, false))).collect();
    all.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (mut rank_sum, mut i) = (0.0f64, 0usize);
    while i < all.len() {
        let mut j = i;
        while j < all.len() && all[j].0 == all[i].0 {
            j += 1;
        }
        let mid = (i + j + 1) as f64 / 2.0; // mean 1-based rank of the tie group
        rank_sum += mid * all[i..j].iter().filter(|x| x.1).count() as f64;
        i = j;
    }
    let (np, nn) = (pos.len() as f64, neg.len() as f64);
    Some((rank_sum - np * (np + 1.0) / 2.0) / (np * nn))
}

/// One JSON object from outcome `facts` of finished cues: per cue kind,
/// `n`, mean `score`, `acc` per graded question (`n`, `acc`, `chance` = mean
/// 1/k for a Choice), and `seen` (`mean_p`, `brier`, `acc`; `auroc_vs_novel`
/// and `auroc_vs_shuffled` for the kinds whose `seen` is true).
pub fn tabulate(facts: &[Value]) -> Value {
    let mut by_kind: BTreeMap<String, Vec<&Value>> = BTreeMap::new();
    for f in facts.iter().filter(|f| f["answered"] == true) {
        by_kind.entry(f["kind"].as_str().unwrap_or("?").to_string()).or_default().push(f);
    }
    let seen_ps = |kind: &str| -> Vec<f64> {
        by_kind.get(kind).map_or(Vec::new(), |v| v.iter().filter_map(|f| f["seen_p"].as_f64()).collect())
    };
    let mut out = serde_json::Map::new();
    for kind in ALL_KINDS {
        let Some(fs) = by_kind.get(kind) else { continue };
        let mut acc = BTreeMap::<String, (usize, usize, f64)>::new();
        for f in fs {
            if let Some(c) = f["correct"].as_object() {
                for (id, ok) in c {
                    let e = acc.entry(id.clone()).or_default();
                    e.0 += 1;
                    e.1 += ok.as_bool().unwrap_or(false) as usize;
                    e.2 += f["k"][id].as_f64().map_or(0.0, |k| 1.0 / k);
                }
            }
        }
        let accs: serde_json::Map<String, Value> = acc
            .iter()
            .map(|(id, &(n, ok, inv_k))| {
                let mut v = json!({ "n": n, "acc": ok as f64 / n as f64 });
                if id != "seen" {
                    v["chance"] = json!(inv_k / n as f64);
                }
                (id.clone(), v)
            })
            .collect();
        let ps = seen_ps(kind);
        let truth = fs[0]["seen_truth"] == true;
        let brier = ps.iter().map(|p| (p - truth as u8 as f64).powi(2)).sum::<f64>() / ps.len().max(1) as f64;
        let mut seen = json!({ "mean_p": ps.iter().sum::<f64>() / ps.len().max(1) as f64, "brier": brier });
        if truth {
            seen["auroc_vs_novel"] = json!(auroc(&ps, &seen_ps("novel")));
            seen["auroc_vs_shuffled"] = json!(auroc(&ps, &seen_ps("shuffled")));
        }
        out.insert(kind.to_string(), json!({ "n": fs.len(), "acc": accs, "seen": seen }));
    }
    Value::Object(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::episode::{run, Limits, Trace};

    /// Random legal game of at least `min` plies, as a RecallGame.
    fn random_game(rng: &mut rand::rngs::StdRng, i: usize, players: &[String]) -> RecallGame {
        loop {
            let mut pos = Chess::default();
            let mut moves = Vec::new();
            while moves.len() < 60 {
                let ms = pos.legal_moves();
                if ms.is_empty() {
                    break;
                }
                let m = ms[rng.random_range(0..ms.len())];
                moves.push(modgrad_chess::uci_str(m));
                pos.play_unchecked(m);
            }
            if moves.len() >= MIN_PLIES {
                return RecallGame {
                    id: format!("g{i:06}"),
                    white: players[rng.random_range(0..players.len())].clone(),
                    black: players[rng.random_range(0..players.len())].clone(),
                    white_elo: 1500,
                    black_elo: 1500,
                    utc_date: format!("2013.01.{:02}", 1 + rng.random_range(0..31)),
                    utc_time: format!("{:02}:10:00", rng.random_range(0..24)),
                    event: ["Rated Blitz game", "Rated Bullet game"][rng.random_range(0..2)].into(),
                    time_control: "300+0".into(),
                    result: RESULTS[rng.random_range(0..3)].into(),
                    moves: moves.join(" "),
                };
            }
        }
    }

    fn synthetic(n: usize, held: usize) -> (Arc<RecallStore>, Arc<PositionIndex>) {
        let ps = Pseudonyms::from_key([1, 2]);
        let players: Vec<String> = (0..30).map(|i| ps.apply(&format!("user{i}"))).collect();
        let mut rng = rand::rngs::StdRng::seed_from_u64(7);
        let games = (0..n).map(|i| random_game(&mut rng, i, &players)).collect();
        let heldout = (0..held).map(|i| random_game(&mut rng, 100_000 + i, &players)).collect();
        let store = Arc::new(RecallStore::from_games(ps, 0, games, heldout));
        let index = Arc::new(PositionIndex::build(&store));
        (store, index)
    }

    /// Cues of every kind, run with `decider`; the tabulated report.
    fn run_all(domain: &ChessRecall, d: &mut dyn Decider<RecallView>, per_kind: usize) -> Value {
        let mut rng = rand::rngs::StdRng::seed_from_u64(0);
        let mut facts = Vec::new();
        for kind in KINDS {
            for _ in 0..per_kind {
                let case = domain.cue(&mut rng, kind).expect("a cue");
                let mut tr = Trace::new();
                let r = run(domain, &case, d, Limits { steps: Some(2) }, &mut tr);
                assert_eq!(r.error, None);
                facts.push(r.outcome.facts);
            }
        }
        tabulate(&facts)
    }

    fn acc(rep: &Value, kind: &str, q: &str) -> f64 {
        rep[kind]["acc"][q]["acc"].as_f64().unwrap_or(f64::NAN)
    }

    #[test]
    fn pseudonyms_are_stable_keyed_and_case_folded() {
        let a = Pseudonyms::from_key([1, 2]);
        let b = Pseudonyms::from_key([1, 3]);
        assert_eq!(a.apply("Magnus"), a.apply("magnus"));
        assert_ne!(a.apply("magnus"), a.apply("hikaru"));
        assert_ne!(a.apply("magnus"), b.apply("magnus"));
        let p = a.apply("magnus");
        assert!(p.starts_with('p') && p.len() == 17 && p[1..].chars().all(|c| c.is_ascii_hexdigit()));
        assert_eq!(Pseudonyms::from_hex(&a.to_hex()).unwrap().apply("magnus"), p);
        assert_ne!(Pseudonyms::random().apply("magnus"), p);
    }

    #[test]
    fn store_round_trips_and_hides_the_key() {
        let (store, _) = synthetic(12, 3);
        let dir = std::env::temp_dir().join(format!("recall_store_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("s.jsonl");
        store.save(&path).unwrap();
        let back = RecallStore::load(&path).unwrap();
        assert_eq!(back.games, store.games);
        assert_eq!(back.heldout, store.heldout);
        assert_eq!(back.pseudonym("x"), store.pseudonym("x"), "the key is saved");
        assert!(!format!("{store:?}").contains("0000000000000001"));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn from_pgn_filters_and_pseudonymises() {
        let pgn = "[Event \"Rated Blitz game\"]\n[Site \"https://lichess.org/aaaaaaaa\"]\n[White \"Alice\"]\n[Black \"Bob\"]\n[Result \"1-0\"]\n[UTCDate \"2013.01.02\"]\n[UTCTime \"05:06:07\"]\n[WhiteElo \"1500\"]\n[BlackElo \"1400\"]\n[TimeControl \"300+0\"]\n\n1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 5. O-O Be7 6. Re1 b5 7. Bb3 d6 8. c3 O-O 9. h3 Nb8 10. d4 Nbd7 1-0\n\n[Event \"Rated Blitz game\"]\n[Site \"https://lichess.org/bbbbbbbb\"]\n[White \"Alice\"]\n[Black \"Bob\"]\n[Result \"1-0\"]\n[UTCDate \"2013.01.02\"]\n[UTCTime \"05:06:07\"]\n\n1. e4 e5 1-0\n\n[Event \"x\"]\n[Site \"https://lichess.org/cccccccc\"]\n[White \"Alice\"]\n[Black \"Bob\"]\n[Result \"1-0\"]\n[UTCDate \"2013.01.02\"]\n[UTCTime \"05:06:07\"]\n\n1. e4 e5 2. Ke3 Nc6 3. a3 a6 4. a4 a5 5. b3 b6 6. b4 b5 7. c3 c6 8. c4 c5 9. d3 d6 10. d4 d5 1-0\n";
        let spec = StoreSpec { n: 1, heldout: 0, seed: 0, max_scan: None };
        let (store, st) = RecallStore::from_pgn(pgn.as_bytes(), &spec).unwrap();
        assert_eq!(st, BuildStats { scanned: 3, filtered: 1, bad: 1 });
        let g = &store.games[0];
        assert_eq!((g.id.as_str(), g.white_elo, g.day(), g.hour_bin()), ("aaaaaaaa", 1500, 2, 1));
        assert_eq!(g.white, store.pseudonym("alice"));
        assert_ne!(g.white, g.black);
        assert_eq!(g.plies(), 20);
    }

    #[test]
    fn cue_kinds_behave() {
        let (store, index) = synthetic(60, 20);
        let domain = ChessRecall::new(store.clone(), index.clone());
        let mut rng = rand::rngs::StdRng::seed_from_u64(1);
        for _ in 0..40 {
            let exact = domain.cue(&mut rng, "exact").unwrap();
            let g = store.game(exact.game.as_ref().unwrap()).unwrap();
            assert!(is_anchor(exact.ply) && exact.ply as usize <= g.plies() - 2);
            assert_eq!(exact.fen, to_fen(&g.position_at(exact.ply as usize).unwrap()));

            let near = domain.cue(&mut rng, "near").unwrap();
            let g = store.game(near.game.as_ref().unwrap()).unwrap();
            assert!(!is_anchor(near.ply) || (near.ply as usize) < g.plies(), "near is off the anchor grid");
            let nearest_anchor = anchor_plies(g.plies()).into_iter().map(|a| a.abs_diff(near.ply)).min().unwrap();
            assert!((1..=NEAR_MAX).contains(&nearest_anchor));
            let keys: Vec<u64> = anchor_plies(g.plies()).iter().map(|&a| position_key(&g.position_at(a as usize).unwrap())).collect();
            assert!(!keys.contains(&position_key(&parse_fen(&near.fen).unwrap())), "near differs from every anchor of its game");

            let novel = domain.cue(&mut rng, "novel").unwrap();
            assert!(novel.game.is_none() && !index.contains(position_key(&parse_fen(&novel.fen).unwrap())));

            let sh = domain.cue(&mut rng, "shuffled").unwrap();
            let pos = parse_fen(&sh.fen).unwrap();
            assert!(!pos.legal_moves().is_empty() && !index.contains(position_key(&pos)));
        }
    }

    #[test]
    fn far_cues_are_15_to_30_plies_from_the_kept_anchors() {
        // 60 plies: anchors 10..=55; one kept at B = 32 (ply 35), four at B = 128.
        assert_eq!(kept_anchor_plies(60, 32), vec![35]);
        assert_eq!(kept_anchor_plies(60, 128).len(), 4);
        assert!(kept_anchor_plies(60, 31).is_empty() && far_plies(60, 31).is_empty());
        let f = far_plies(60, 32);
        assert!(!f.is_empty() && f.iter().all(|&q| (10..60).contains(&q) && (15..=30).contains(&q.abs_diff(35))));
        assert_eq!(f, (10..=20).chain(50..60).collect::<Vec<u32>>());
        // Four anchors 10 plies apart leave no ply 15 away in a 60-ply game.
        assert!(far_plies(60, 128).is_empty());
        // A long game has far plies past its last kept anchor.
        let anchors = held_anchor_plies(90, 4);
        assert!(far_plies(90, 128).iter().all(|&q| anchors.iter().map(|a| a.abs_diff(q)).min().unwrap() >= 15));

        let (store, index) = synthetic(60, 20);
        let domain = ChessRecall::new(store.clone(), index);
        let mut rng = rand::rngs::StdRng::seed_from_u64(2);
        for _ in 0..40 {
            let c = domain.cue_far(&mut rng, 32).unwrap();
            let g = store.game(c.game.as_ref().unwrap()).unwrap();
            assert_eq!(c.kind, "far");
            assert!(c.from_store() && far_plies(g.plies(), 32).contains(&c.ply));
            assert_eq!(c.fen, to_fen(&g.position_at(c.ply as usize).unwrap()));
            let keys: Vec<u64> = anchor_plies(g.plies()).iter().map(|&a| position_key(&g.position_at(a as usize).unwrap())).collect();
            assert!(!keys.contains(&position_key(&parse_fen(&c.fen).unwrap())));
        }
        assert!((domain.far_share(32) - 1.0).abs() < 1e-9 && domain.far_share(128) == 0.0);
    }

    #[test]
    fn shuffle_keeps_material_and_is_legal() {
        let (store, _) = synthetic(10, 0);
        let mut rng = rand::rngs::StdRng::seed_from_u64(3);
        for g in &store.games {
            let pos = g.position_at(g.plies() / 2).unwrap();
            let sh = shuffle_position(&pos, &mut rng).expect("a placement");
            assert_eq!(sh.board().material(), pos.board().material());
            assert_eq!(sh.turn(), pos.turn());
            assert_eq!(pos.board().occupied().count(), sh.board().occupied().count());
            assert_ne!(sh.board(), pos.board());
            // Legal in the strict sense: it survives a FEN round trip.
            assert!(parse_fen(&to_fen(&sh)).is_ok());
            let ks = sh.board().kings();
            assert!(ks.count() == 2);
        }
    }

    #[test]
    fn hamming_counts_squares() {
        let a = pack(Chess::default().board());
        assert_eq!(hamming(&a, &a), 0);
        let mut p = Chess::default();
        let m = parse_uci(&p, "e2e4").unwrap();
        p.play_unchecked(m);
        assert_eq!(hamming(&a, &pack(p.board())), 2);
    }

    #[test]
    fn auroc_known_values() {
        assert_eq!(auroc(&[0.9, 0.8], &[0.1, 0.2]), Some(1.0));
        assert_eq!(auroc(&[0.1], &[0.9]), Some(0.0));
        assert_eq!(auroc(&[0.5, 0.5], &[0.5]), Some(0.5));
        assert_eq!(auroc(&[], &[1.0]), None);
    }

    #[test]
    fn graders_score_answers() {
        let (store, index) = synthetic(40, 10);
        let domain = ChessRecall::new(store.clone(), index);
        let mut rng = rand::rngs::StdRng::seed_from_u64(5);
        let exact = domain.cue(&mut rng, "exact").unwrap();
        let qs = domain.questions(&exact, &domain.initial(&exact));
        assert_eq!(qs.iter().map(|(i, _)| i.as_str()).collect::<Vec<_>>(), ["seen", "white", "black", "day", "hour", "event", "next", "result"]);
        crate::episode::validate_questions(&domain.spaces(), &qs).unwrap();
        for (id, q) in &qs {
            if let Question::Choice { options, .. } = q {
                if id == "white" || id == "black" {
                    assert_eq!(options.len(), CANDIDATES);
                    assert!(options.iter().all(|o| o.key.starts_with('p')));
                }
            }
        }
        // Questions are a pure function of the case.
        assert_eq!(qs, domain.questions(&exact, &domain.initial(&exact)));

        // The oracle: everything right.
        let mut o = OracleDecider::new(store.clone(), 0);
        let r = run(&domain, &exact, &mut o, Limits { steps: Some(2) }, &mut Trace::new());
        assert_eq!((r.outcome.score, r.error), (1.0, None));
        assert_eq!(r.outcome.facts["graded"].as_array().unwrap().len(), 8);
        assert!(r.outcome.facts["correct"].as_object().unwrap().values().all(|v| v == true));

        // Wrong `white` pick and an unsure `seen`: 6 of 8.
        struct Wrong(Arc<RecallStore>);
        impl Decider<RecallView> for Wrong {
            fn name(&self) -> String {
                "wrong".into()
            }
            fn decide(&mut self, v: &RecallView, q: &Questions) -> Result<Answers, EpisodeError> {
                let mut a = OracleDecider::new(self.0.clone(), 0).decide(v, q)?;
                if let (Answer::Choice { pick, probs }, Question::Choice { options, .. }) = (&mut a[1].1, &q[1].1) {
                    *pick = (*pick + 1) % options.len();
                    *probs = vec![0.0; options.len()];
                    probs[*pick] = 1.0;
                }
                a[0].1 = Answer::Bool { p: 0.5 };
                Ok(a)
            }
        }
        let r = run(&domain, &exact, &mut Wrong(store.clone()), Limits { steps: Some(2) }, &mut Trace::new());
        assert_eq!(r.outcome.score, 6.0 / 8.0);
        assert_eq!(r.outcome.facts["correct"]["white"], false);
        assert_eq!(r.outcome.facts["correct"]["seen"], false);
        assert_eq!(r.outcome.facts["correct"]["next"], true);

        // Novel and shuffled grade `seen` only; the oracle says false.
        for kind in ["novel", "shuffled"] {
            let c = domain.cue(&mut rng, kind).unwrap();
            let r = run(&domain, &c, &mut OracleDecider::new(store.clone(), 0), Limits { steps: Some(2) }, &mut Trace::new());
            assert_eq!(r.outcome.score, 1.0);
            assert_eq!(r.outcome.facts["graded"], json!(["seen"]));
        }
    }

    /// The §6 validity conditions, on a synthetic store (always) and on a
    /// 500-game store from the real file (skipped when the file is missing).
    fn validity(store: Arc<RecallStore>, cues: usize) {
        let index = Arc::new(PositionIndex::build(&store));
        let domain = ChessRecall::new(store.clone(), index.clone());
        let oracle = run_all(&domain, &mut OracleDecider::new(store.clone(), 0), cues);
        let exact = run_all(&domain, &mut ExactDecider::new(store.clone(), &index, 0), cues);
        let chance = run_all(&domain, &mut ChanceDecider::new(store.clone(), 0), cues);
        // 1. oracle >= 0.99 on every graded question of exact and near cues.
        for kind in ["exact", "near"] {
            for q in ["seen", "white", "black", "day", "hour", "event", "next", "result"] {
                assert!(acc(&oracle, kind, q) >= 0.99, "oracle {kind} {q}: {}", acc(&oracle, kind, q));
            }
        }
        // 2. exact: >= 0.95 on white/black for exact cues, near chance on near cues.
        for q in ["white", "black"] {
            assert!(acc(&exact, "exact", q) >= 0.95, "exact {q}: {}", acc(&exact, "exact", q));
            let near = acc(&exact, "near", q);
            let c = 1.0 / CANDIDATES as f64;
            let tol = 0.05f64.max(4.0 * (c * (1.0 - c) / cues as f64).sqrt());
            assert!((near - c).abs() <= tol, "exact on near {q}: {near}");
        }
        // 3. chance within 0.03 of 1/k on every Choice.
        for kind in ["exact", "near"] {
            for q in CHOICE_IDS {
                let (a, c) = (acc(&chance, kind, q), chance[kind]["acc"][q]["chance"].as_f64().unwrap());
                // 0.03, or four standard errors when there are too few cues for that.
                let tol = 0.03f64.max(4.0 * (c * (1.0 - c) / cues as f64).sqrt());
                assert!((a - c).abs() <= tol, "chance {kind} {q}: {a} vs {c}");
            }
        }
        // 4. exact's seen: AUROC >= 0.99 on exact cues; shuffled never seen.
        let s = &exact["exact"]["seen"];
        assert!(s["auroc_vs_novel"].as_f64().unwrap() >= 0.99, "{s}");
        assert!(s["auroc_vs_shuffled"].as_f64().unwrap() >= 0.99, "{s}");
        assert!(exact["shuffled"]["seen"]["mean_p"].as_f64().unwrap() <= MISS_P as f64 + 1e-6);
    }

    #[test]
    fn validity_on_a_synthetic_store() {
        validity(synthetic(300, 100).0, 300);
    }

    #[test]
    fn near_decider_finds_neighbours() {
        let (store, index) = synthetic(80, 10);
        let domain = ChessRecall::new(store.clone(), index.clone());
        let rep = run_all(&domain, &mut NearDecider::new(store, index, NEAR_K, 0), 150);
        // Raw similarity recovers an exact cue's game (distance 0), and beats chance on near cues.
        assert!(acc(&rep, "exact", "white") >= 0.9, "{rep}");
        assert!(acc(&rep, "near", "white") > 0.3, "{rep}");
        let s = &rep["near"]["seen"];
        assert!(s["auroc_vs_novel"].as_f64().unwrap() > 0.8, "{s}");
    }

    /// All four budgeted memories over `store`, at budget `b`.
    fn budgeted(store: &Arc<RecallStore>, index: &PositionIndex, b: usize) -> Vec<(&'static str, Box<dyn Budgeted>)> {
        vec![
            ("near-sub", Box::new(NearSubDecider::new(store.clone(), index, NEAR_K, b, 0))),
            ("sketch", Box::new(SketchDecider::new(store.clone(), index, NEAR_K, b, 0))),
            ("episodic", Box::new(EpisodicDecider::new(store.clone(), index, NEAR_K, b, 0))),
            ("chunks", Box::new(ChunksDecider::new(store.clone(), index, NEAR_K, b, 0))),
        ]
    }

    trait Budgeted: Decider<RecallView> + Indexed {}
    impl<T: Decider<RecallView> + Indexed> Budgeted for T {}

    #[test]
    fn budgeted_indexes_fit_their_budget() {
        let (store, index) = synthetic(60, 10);
        for b in [32, 128] {
            for (name, d) in budgeted(&store, &index, b) {
                let (bytes, limit) = (d.index_bytes(), b * store.games.len());
                assert!(bytes <= limit, "{name} B={b}: {bytes} > {limit}");
                assert!(bytes > 0 && d.entries() > 0, "{name} B={b} holds nothing");
            }
        }
        // The chunk table is exactly N * B bytes; near-sub fills floor(B/32) anchors a game.
        assert_eq!(ChunksDecider::new(store.clone(), &index, NEAR_K, 128, 0).index_bytes(), 128 * 60);
        assert_eq!(NearSubDecider::new(store.clone(), &index, NEAR_K, 64, 0).entries(), 2 * 60);
        // A short game has fewer anchors than fit, so a code system can hold less than B a game.
        let ep = EpisodicDecider::new(store.clone(), &index, NEAR_K, 128, 0).index_bytes();
        assert!(ep <= 128 * 60 && ep * 10 >= 128 * 60 * 9, "{ep}");
        assert_eq!(SketchDecider::new(store.clone(), &index, NEAR_K, 32, 0).index_bytes(), 32 * 60);
        // Under a budget too small for one entry nothing is held, and nothing fails.
        for (name, mut d) in budgeted(&store, &index, 3) {
            assert_eq!(d.index_bytes(), 0, "{name}");
            let domain = ChessRecall::new(store.clone(), index.clone());
            let rep = run_all(&domain, &mut *d, 5);
            assert!(rep["exact"]["n"].as_u64().unwrap() == 5, "{name}");
        }
    }

    #[test]
    fn near_sub_with_room_for_every_anchor_is_near() {
        let (store, index) = synthetic(80, 10);
        let domain = ChessRecall::new(store.clone(), index.clone());
        let near = run_all(&domain, &mut NearDecider::new(store.clone(), index.clone(), NEAR_K, 0), 150);
        let sub = run_all(&domain, &mut NearSubDecider::new(store.clone(), &index, NEAR_K, 32 * 1000, 0), 150);
        assert_eq!(near, sub);
        // With room for one anchor a game, it is a different (smaller) index.
        let one = NearSubDecider::new(store.clone(), &index, NEAR_K, 32, 0);
        assert_eq!(one.entries(), 80);
    }

    #[test]
    fn evenly_spaces_and_clamps() {
        assert_eq!(evenly(10, 1), vec![5]);
        assert_eq!(evenly(10, 4), vec![1, 3, 6, 8]);
        assert_eq!(evenly(3, 8), vec![0, 1, 2]);
        assert!(evenly(5, 0).is_empty());
    }

    #[test]
    fn budgeted_deciders_answer_every_cue_kind() {
        let (store, index) = synthetic(80, 20);
        let domain = ChessRecall::new(store.clone(), index.clone());
        for (name, mut d) in budgeted(&store, &index, 128) {
            let rep = run_all(&domain, &mut *d, 40);
            for kind in KINDS {
                let s = &rep[kind]["seen"];
                let p = s["mean_p"].as_f64().unwrap();
                assert!((0.0..=1.0).contains(&p), "{name} {kind}: p {p}");
                assert_eq!(rep[kind]["n"], 40, "{name} {kind}");
            }
            for kind in ["exact", "near"] {
                for q in CHOICE_IDS {
                    let a = acc(&rep, kind, q);
                    assert!((0.0..=1.0).contains(&a), "{name} {kind} {q}: {a}");
                }
            }
            // Shapes only: a held anchor's own position finds its game for the code systems.
            if name == "sketch" || name == "episodic" {
                assert!(acc(&rep, "exact", "white") >= 0.8, "{name}: {}", acc(&rep, "exact", "white"));
            }
            if name == "chunks" {
                assert!(acc(&rep, "exact", "white") > 0.4, "chunks: {}", acc(&rep, "exact", "white"));
            }
        }
    }

    fn board_of(fen: &str) -> [u64; 4] {
        pack(parse_fen(fen).unwrap().board())
    }

    #[test]
    fn chunks_change_only_where_a_piece_moved() {
        use std::collections::HashSet;
        let set = |fen: &str| -> HashSet<u64> { chunk_features(&board_of(fen)).into_iter().collect() };
        let before = set("r1bqkb1r/pppp1ppp/2n2n2/4p3/4P3/2N2N2/PPPP1PPP/R1BQKB1R w KQkq - 0 1");
        // White's g1-knight (f3) goes to g5: its piece-king chunk and its type's set change, the rest stay.
        let after = set("r1bqkb1r/pppp1ppp/2n2n2/4p1N1/4P3/2N5/PPPP1PPP/R1BQKB1R w KQkq - 0 1");
        assert_eq!(before.difference(&after).count(), 2);
        assert_eq!(after.difference(&before).count(), 2);
        assert_eq!(before.intersection(&after).count(), before.len() - 2);
        // A pawn move changes its own chunk, its type's set and its side's pawn structure.
        let pawn = set("r1bqkb1r/pppp1ppp/2n2n2/4p3/3PP3/2N2N2/PPP2PPP/R1BQKB1R w KQkq - 0 1");
        assert_eq!(before.difference(&pawn).count(), 3);
        // Moving a king changes its own chunks and every same-colour piece's (they pair with it).
        let king = set("r1bqkb1r/pppp1ppp/2n2n2/4p3/4P3/2N2N2/PPPPKPPP/R1BQ1B1R w kq - 0 1");
        assert!(before.difference(&king).count() > 2);
        // Identical boards give identical chunks; the list is distinct.
        let v = chunk_features(&board_of("r1bqkb1r/pppp1ppp/2n2n2/4p3/4P3/2N2N2/PPPP1PPP/R1BQKB1R w KQkq - 0 1"));
        assert_eq!(v.len(), before.len());
    }

    #[test]
    fn validity_on_the_real_file() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/lichess/lichess_db_standard_rated_2013-01.pgn");
        let Ok(f) = std::fs::File::open(&path) else {
            eprintln!("skipped: {} is missing", path.display());
            return;
        };
        let spec = StoreSpec { n: 500, heldout: 200, seed: 0, max_scan: Some(4000) };
        let (store, stats) = RecallStore::from_pgn(std::io::BufReader::new(f), &spec).expect("a store");
        eprintln!("real store: {stats:?}, {} players, {} event kinds", store.players.len(), store.event_kinds.len());
        assert_eq!(store.games.len(), 500);
        validity(Arc::new(store), 300);
    }
}
