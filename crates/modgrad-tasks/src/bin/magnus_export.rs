//! Export the M3c "Carlsen test" store for the browser demo, and measure what
//! the demo shows on exactly what it ships.
//!
//!   magnus_export --store data/lichess/recall_store_10000_0.jsonl \
//!                 --encoder data/lichess/m3c/encoder.bin --out DIR [--cues 2000] [--seed 0]
//!
//! The store is `episodes recall`'s cached store (N = 10,000, seed 0) and the
//! byte budget is B = 32 per game (docs/design/carlsen-test.md §10-§12):
//!
//! * `near-sub`: one packed board (32 B) a game, `evenly(anchors, 1)`.
//! * `learned`: four 64-bit codes (8 B each) a game, `evenly(anchors, 4)`, from
//!   the trained encoder.
//! * `sketch`: the same four anchors, a random 64-bit projection (SimHash, seed 0).
//!
//! Retrieval as in the SDK deciders: the top 5 by distance (squares that
//! differ for `near-sub`, Hamming for the codes), ties by entry index. The
//! demo then names one game: the game with the most of the 5 votes, ties to
//! the game of the earlier (nearer) hit. That is what is measured here
//! (`right_game`, and White / Black of the named game); it is not §12's
//! protocol (an 8-way choice among candidates per question), so the numbers
//! differ from §12's.
//!
//! Cues: the `near` and `far` (B = 32) cues of `episodes recall` at the same
//! seed, from the same rng streams, so they are §12's cues.
//!
//! Written to DIR (nothing contains the pseudonym key, game ids or names):
//! * `moves.bin`   every stored game's moves (2 B a move), for replay in the page;
//! * `anchors.bin` the three arms' entries (owners, codes, boards);
//! * `encoder.bin` the encoder as trained (RENC0001), `sketch.bin` the SimHash planes;
//! * `meta.json`   per game: players (pseudonyms), date, time, event, time control, result, Elo;
//! * `cues.json`   the cues as `[game, ply]`;
//! * `parity.json` per cue (first 100 of each kind): board, codes, top 5 of each arm, named game;
//! * `results.json` the measured accuracy.

use modgrad_tasks::mix64;
use modgrad_tasks::tasks::chess_recall::{
    hamming, pack, BoardCoder, ChessRecall, PositionIndex, RecallStore, SimHash, PIECE_SQUARE_DIM,
};
use modgrad_tasks::tasks::recall_encoder::RecallEncoder;
use modgrad_chess::shakmaty::Position;
use rand::SeedableRng;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

const BUDGET: usize = 32;
const K: usize = 5;
const MAGIC_MOVES: &[u8; 4] = b"MGMV";
const MAGIC_ANCHORS: &[u8; 4] = b"MGA1";
const PROMO: [&str; 5] = ["", "n", "b", "r", "q"];

fn evenly(n: usize, m: usize) -> Vec<usize> {
    if m >= n {
        return (0..n).collect();
    }
    (0..m).map(|i| (2 * i + 1) * n / (2 * m)).collect()
}

/// `chess_recall::subsample`: at most `m` anchors a game, evenly spaced.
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

/// The `k` smallest `(dist, index)`, nearest first, ties by index.
fn top_k(n: usize, dist: impl Fn(usize) -> u32) -> Vec<(u32, usize)> {
    let mut v: Vec<(u32, usize)> = Vec::with_capacity(K + 1);
    for i in 0..n {
        let item = (dist(i), i);
        if v.len() < K || item < *v.last().unwrap() {
            let at = v.partition_point(|x| *x < item);
            v.insert(at, item);
            v.truncate(K);
        }
    }
    v
}

/// The game the hits name: most votes, ties to the game of the earlier hit.
fn named(hits: &[(u32, usize)], owner: &[(u32, u16)]) -> u32 {
    let mut count: HashMap<u32, usize> = HashMap::new();
    for &(_, i) in hits {
        *count.entry(owner[i].0).or_default() += 1;
    }
    let best = count.values().copied().max().unwrap_or(0);
    hits.iter().map(|&(_, i)| owner[i].0).find(|g| count[g] == best).expect("hits")
}

fn sq(s: &str) -> u16 {
    let b = s.as_bytes();
    (b[0] - b'a') as u16 + 8 * (b[1] - b'1') as u16
}

/// A UCI move as `from | to << 6 | promo << 12`.
fn enc_move(u: &str) -> u16 {
    let promo = PROMO.iter().position(|p| !p.is_empty() && u.len() == 5 && &u[4..] == *p).unwrap_or(0) as u16;
    sq(&u[0..2]) | sq(&u[2..4]) << 6 | promo << 12
}

fn hex4(b: &[u64; 4]) -> String {
    b.iter().map(|w| format!("{w:016x}")).collect()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut flags: HashMap<String, String> = HashMap::new();
    for w in args.chunks(2) {
        if w.len() == 2 {
            flags.insert(w[0].trim_start_matches("--").to_string(), w[1].clone());
        }
    }
    let get = |k: &str| flags.get(k).cloned().unwrap_or_else(|| panic!("--{k} is required"));
    let store_path = PathBuf::from(get("store"));
    let enc_path = PathBuf::from(get("encoder"));
    let out = PathBuf::from(get("out"));
    let cues: usize = flags.get("cues").map_or(2000, |v| v.parse().unwrap());
    let seed: u64 = flags.get("seed").map_or(0, |v| v.parse().unwrap());
    std::fs::create_dir_all(&out).unwrap();

    let store = Arc::new(RecallStore::load(&store_path).unwrap_or_else(|e| panic!("{e}")));
    let n = store.games.len();
    assert!(n < 1 << 16, "game indices are u16 in the export");
    let index = Arc::new(PositionIndex::build(&store));
    let domain = ChessRecall::new(store.clone(), index.clone());
    let enc = RecallEncoder::load(&enc_path).unwrap_or_else(|e| panic!("{e}"));
    let sketch = SimHash::new(seed);

    // --- the arms -----------------------------------------------------------
    let sub_pick = subsample(&index, BUDGET / 32);
    let code_pick = subsample(&index, BUDGET / 8);
    let owner_of = |pick: &[usize]| -> Vec<(u32, u16)> { pick.iter().map(|&i| (index.anchors[i].game, index.anchors[i].ply)).collect() };
    let sub_owner = owner_of(&sub_pick);
    let sub_boards: Vec<[u64; 4]> = sub_pick.iter().map(|&i| index.anchors[i].board).collect();
    let code_owner = owner_of(&code_pick);
    let code_boards: Vec<[u64; 4]> = code_pick.iter().map(|&i| index.anchors[i].board).collect();
    let learned: Vec<u64> = code_boards.iter().map(|b| enc.code(b)).collect();
    let sketched: Vec<u64> = code_boards.iter().map(|b| sketch.code(b)).collect();

    // --- files --------------------------------------------------------------
    let mut mv = Vec::new();
    mv.extend_from_slice(MAGIC_MOVES);
    mv.extend_from_slice(&(n as u32).to_le_bytes());
    let game_moves: Vec<Vec<&str>> = store.games.iter().map(|g| g.moves.split(' ').filter(|m| !m.is_empty()).collect()).collect();
    for m in &game_moves {
        mv.extend_from_slice(&(m.len() as u16).to_le_bytes());
    }
    for m in &game_moves {
        for u in m {
            mv.extend_from_slice(&enc_move(u).to_le_bytes());
        }
    }
    std::fs::write(out.join("moves.bin"), &mv).unwrap();

    let mut an = Vec::new();
    an.extend_from_slice(MAGIC_ANCHORS);
    an.extend_from_slice(&(code_owner.len() as u32).to_le_bytes());
    an.extend_from_slice(&(sub_owner.len() as u32).to_le_bytes());
    for &(g, p) in &code_owner {
        an.extend_from_slice(&(g as u16).to_le_bytes());
        an.extend_from_slice(&p.to_le_bytes());
    }
    for c in learned.iter().chain(&sketched) {
        an.extend_from_slice(&c.to_le_bytes());
    }
    for &(g, p) in &sub_owner {
        an.extend_from_slice(&(g as u16).to_le_bytes());
        an.extend_from_slice(&p.to_le_bytes());
    }
    for b in &sub_boards {
        for w in b {
            an.extend_from_slice(&w.to_le_bytes());
        }
    }
    std::fs::write(out.join("anchors.bin"), &an).unwrap();
    std::fs::copy(&enc_path, out.join("encoder.bin")).unwrap();
    let planes: Vec<u8> = sketch.planes().iter().flat_map(|x| x.to_le_bytes()).collect();
    assert_eq!(sketch.planes().len(), PIECE_SQUARE_DIM * 64);
    std::fs::write(out.join("sketch.bin"), planes).unwrap();

    // meta: interned players / events / time controls
    let intern = |v: &mut Vec<String>, m: &mut HashMap<String, usize>, s: &str| -> usize {
        *m.entry(s.to_string()).or_insert_with(|| {
            v.push(s.to_string());
            v.len() - 1
        })
    };
    let (mut players, mut pm) = (Vec::new(), HashMap::new());
    let (mut events, mut em) = (Vec::new(), HashMap::new());
    let (mut tcs, mut tm) = (Vec::new(), HashMap::new());
    let games: Vec<Value> = store
        .games
        .iter()
        .map(|g| {
            let w = intern(&mut players, &mut pm, &g.white);
            let b = intern(&mut players, &mut pm, &g.black);
            let e = intern(&mut events, &mut em, &g.event);
            let t = intern(&mut tcs, &mut tm, &g.time_control);
            // utc_time to the minute
            json!([w, b, g.utc_date, &g.utc_time[..g.utc_time.len().min(5)], e, t, g.result, g.white_elo, g.black_elo])
        })
        .collect();
    let meta = json!({
        "source": "Lichess open database, standard rated games, 2013-01 (CC0). Players are pseudonymised with a keyed hash; the key is not shipped.",
        "fields": ["white", "black", "utc_date", "utc_time", "event", "time_control", "result", "white_elo", "black_elo"],
        "players": players, "events": events, "time_controls": tcs, "games": games,
    });
    std::fs::write(out.join("meta.json"), meta.to_string()).unwrap();

    // --- cues: §12's near and far (B = 32) streams ------------------------------
    let gi: HashMap<&str, usize> = store.games.iter().enumerate().map(|(i, g)| (g.id.as_str(), i)).collect();
    let mut near = Vec::new();
    {
        // KINDS = [exact, near, novel, shuffled]; near is ki = 1.
        let mut rng = rand::rngs::StdRng::seed_from_u64(mix64(seed ^ (2u64 << 40)));
        for _ in 0..cues {
            near.push(domain.cue(&mut rng, "near").expect("near cue"));
        }
    }
    let mut far = Vec::new();
    {
        let mut rng = rand::rngs::StdRng::seed_from_u64(mix64(seed ^ (5u64 << 40)));
        for _ in 0..cues {
            far.push(domain.cue_far(&mut rng, BUDGET).expect("far cue"));
        }
    }
    let as_pairs = |v: &[modgrad_tasks::tasks::chess_recall::RecallCase]| -> Vec<Value> {
        v.iter().map(|c| json!([gi[c.game.as_deref().unwrap()], c.ply])).collect()
    };
    std::fs::write(out.join("cues.json"), json!({ "near": as_pairs(&near), "far": as_pairs(&far) }).to_string()).unwrap();

    // --- measure ----------------------------------------------------------------
    let mut parity = serde_json::Map::new();
    let mut results = serde_json::Map::new();
    for (kind, set) in [("near", &near), ("far", &far)] {
        let mut tally: HashMap<&str, [usize; 3]> = HashMap::new();
        let mut rows = Vec::new();
        for (ci, c) in set.iter().enumerate() {
            let g = gi[c.game.as_deref().unwrap()];
            let pos = store.games[g].position_at(c.ply as usize).expect("replay");
            let board = pack(pos.board());
            let lc = enc.code(&board);
            let sc = sketch.code(&board);
            let arms: [(&str, Vec<(u32, usize)>, &[(u32, u16)]); 3] = [
                ("near-sub", top_k(sub_boards.len(), |i| hamming(&board, &sub_boards[i])), &sub_owner),
                ("sketch", top_k(sketched.len(), |i| (sketched[i] ^ sc).count_ones()), &code_owner),
                ("learned", top_k(learned.len(), |i| (learned[i] ^ lc).count_ones()), &code_owner),
            ];
            let truth = &store.games[g];
            let mut row = json!({ "game": g, "ply": c.ply, "board": hex4(&board), "learned_code": format!("{lc:016x}"), "sketch_code": format!("{sc:016x}") });
            for (name, hits, owner) in &arms {
                let w = named(hits, owner);
                let pick = &store.games[w as usize];
                let t = tally.entry(name).or_default();
                t[0] += (w as usize == g) as usize;
                t[1] += (pick.white == truth.white) as usize;
                t[2] += (pick.black == truth.black) as usize;
                row[*name] = json!({ "hits": hits.iter().map(|&(d, i)| json!([d, i])).collect::<Vec<_>>(), "named": w });
            }
            if ci < 100 {
                rows.push(row);
            }
        }
        parity.insert(kind.into(), Value::Array(rows));
        let m = set.len() as f64;
        let per: serde_json::Map<String, Value> = tally
            .iter()
            .map(|(k, t)| {
                (k.to_string(), json!({ "right_game": t[0] as f64 / m, "right_white": t[1] as f64 / m, "right_black": t[2] as f64 / m }))
            })
            .collect();
        results.insert(kind.into(), json!({ "cues": set.len(), "arms": per }));
    }
    std::fs::write(out.join("parity.json"), Value::Object(parity).to_string()).unwrap();

    let mean_own = |m: usize| -> f64 {
        let ds: Vec<f64> = far
            .iter()
            .map(|c| {
                let g = &store.games[gi[c.game.as_deref().unwrap()]];
                let a = modgrad_tasks::tasks::chess_recall::held_anchor_plies(g.plies(), m);
                a.iter().map(|&p| p.abs_diff(c.ply)).min().unwrap_or(0) as f64
            })
            .collect();
        ds.iter().sum::<f64>() / ds.len() as f64
    };
    let res = json!({
        "what": "Top 5 nearest stored entries vote; the page names the game with the most votes (ties: the earlier hit). right_game: that game is the cue's game. right_white/right_black: the named game's White/Black is the cue game's.",
        "not_section_12": "carlsen-test.md section 12 grades an 8-way choice per question; this is the open recall the page shows, so the numbers differ.",
        "store": { "games": n, "budget_bytes_per_game": BUDGET, "near_sub_entries": sub_owner.len(), "code_entries": code_owner.len(),
                   "near_sub_bytes": sub_owner.len() * 32, "code_bytes": code_owner.len() * 8, "encoder_params": enc.n_params() },
        "far_mean_plies_to_nearest_kept": { "near-sub": mean_own(BUDGET / 32), "learned": mean_own(BUDGET / 8) },
        "seed": seed, "k": K,
        "results": Value::Object(results),
    });
    std::fs::write(out.join("results.json"), serde_json::to_string_pretty(&res).unwrap()).unwrap();
    println!("{}", serde_json::to_string_pretty(&res).unwrap());
}
