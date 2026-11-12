//! BP-1 (docs/design/blindfold-chess.md, "## BP-1: blindfold play"): choose a
//! move from the move stream alone. The model never sees a board: a carrier
//! (BT-1's routed slot cell, or a pooled GRU) runs over the game's moves from
//! the start position and hands 64 per-square states to one shared reader (two
//! pre-norm self-attention layers over the squares), whose D9 head scores the
//! legal moves: logit(m) = wf·x_from + wt·x_to + c[promo]. Trained by
//! distillation from the lc0 teacher policy (soft CE over the legal moves),
//! optionally with the D11 reward term, plus BT-1's per-square board readout
//! as an auxiliary loss on the blind arms.
//!
//!   bp1_play --arm blind-slot|blind-gru|seen --out DIR [--rl-weight 0|0.5] [--aux-weight 0.5]
//!            [--steps 30000] [--batch 16] [--lr 1e-3] [--seed 0] [--every 2000] [--d 64]
//!            [--hidden 128] [--gru 1024] [--allow-partial] [--gradcheck] [--gradcheck-plies 12]
//!            [--data benchmarks/bp1] [--labels DATA/labels_train.jsonl] [--smoke]
//!   bp1_play --arm random|teacher --out DIR      (no training: the validity-check policy files)
//!
//! `--smoke` redacts every test-side metric from stdout / stderr / log / summary
//! (only "finite" is reported), so a build-check run does not look at test results.
//!
//! Squares are absolute in every arm (a1 = 0 … h8 = 63); the promotion index is
//! 0 none, 1 n, 2 b, 3 r, 4 q. Piece codes: 0 empty, 1–6 white P N B R Q K, 7–12 black.

use std::collections::{HashMap, HashSet};
use std::io::Write;

use modgrad_autograd::{Tape, Tensor, Var};
use modgrad_chess::shakmaty::fen::Fen;
use modgrad_chess::shakmaty::{Chess, Color, EnPassantMode, Position, Role, Square};
use modgrad_tasks::nn::{AdamHyper, Param};
use modgrad_tasks::tasks::chess_student::move_feat;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};

const SQ: usize = 64;
const CODES: usize = 13;
const PE: usize = 16; // move embedding width (BT-1)
const PR: usize = 8; // promotion embedding width (BT-1)
const PLIES: usize = 40; // plies per game
const K0: usize = 8; // first position (after K0 plies) the model moves in
const UNROLL: usize = PLIES - 1; // the 40th ply is never an input
const HEADS: usize = 4;
const LN_EPS: f32 = 1e-5;
const NEG: f32 = -1e9;
const EVAL_SEED: u64 = 0xB91;
const EVAL_N: usize = 300;
const EVAL_QUICK: usize = 200;

// ───────────────────────────── data ─────────────────────────────

struct Game { moves: Vec<(usize, usize, usize)>, boards: Vec<[u8; SQ]> }

type Mv = (u8, u8, u8);

#[allow(dead_code)] // `key`: kept for debugging joins
struct Pos {
    game: usize,
    /// plies played; the side to move plays ply k + 1
    k: usize,
    moves: Vec<Mv>,
    key: String,
    row: usize,
    /// teacher policy aligned to `moves`
    teacher: Option<Vec<f32>>,
    /// reward per move (1 = passed the audit), aligned to `moves`; None = unlabelled
    reward: Option<Vec<f32>>,
}

#[allow(dead_code)]
struct Data { games: Vec<Game>, pos: Vec<Pos>, ids: Vec<String> }

fn board_codes(p: &Chess) -> [u8; SQ] {
    let mut b = [0u8; SQ];
    for sq in Square::ALL {
        if let Some(pc) = p.board().piece_at(sq) {
            let r = match pc.role { Role::Pawn => 1, Role::Knight => 2, Role::Bishop => 3, Role::Rook => 4, Role::Queen => 5, Role::King => 6 };
            b[sq as usize] = r + if pc.color == Color::Black { 6 } else { 0 };
        }
    }
    b
}

fn key4(fen: &str) -> String { fen.split_whitespace().take(4).collect::<Vec<_>>().join(" ") }

fn fen_of(p: &Chess) -> String { Fen::from_position(p, EnPassantMode::Legal).to_string() }

fn mv_of(u: &str) -> Mv { let (a, b, c) = move_feat(u, false); (a as u8, b as u8, c as u8) }

fn uci_of(m: Mv) -> String {
    let sq = |s: u8| format!("{}{}", (b'a' + s % 8) as char, (b'1' + s / 8) as char);
    let promo = match m.2 { 0 => "", 1 => "n", 2 => "b", 3 => "r", 4 => "q", _ => panic!("promo") };
    format!("{}{}{}", sq(m.0), sq(m.1), promo)
}

fn read_jsonl(path: &str, tolerate_tail: bool) -> Vec<serde_json::Value> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
    let n = lines.len();
    let mut out = Vec::with_capacity(n);
    for (i, l) in lines.iter().enumerate() {
        match serde_json::from_str(l) {
            Ok(v) => out.push(v),
            // a file being appended to may end in a half-written line
            Err(_) if tolerate_tail && i + 1 == n => eprintln!("{path}: ignoring unparsable last line"),
            Err(e) => panic!("{path}: line {}: {e}", i + 1),
        }
    }
    out
}

struct Teacher { by_key: HashMap<String, (Vec<String>, Vec<f32>)>, rewards: HashMap<String, Vec<(String, f32)>>, rows: usize }

/// Teacher rows (joined by position key) and, for train, reward labels (joined by teacher row index `i`,
/// as d9_probe: r(m) = 1 iff the audited move has drop < 0.05; when none passes, Stockfish's best move
/// gets 1; unaudited moves get 0).
fn load_teacher(path: &str, labels: Option<&str>, partial: bool) -> Teacher {
    // a teacher file the dump has not started yet counts as zero rows under --allow-partial
    let rows = if partial && !std::path::Path::new(path).exists() { eprintln!("{path}: absent, zero rows"); Vec::new() } else { read_jsonl(path, partial) };
    let mut by_key = HashMap::new();
    let mut fens = Vec::with_capacity(rows.len());
    for r in &rows {
        let fen = r["fen"].as_str().unwrap();
        let mv: Vec<String> = r["moves"].as_array().unwrap().iter().map(|m| m.as_str().unwrap().to_string()).collect();
        let p: Vec<f32> = r["p"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect();
        assert_eq!(mv.len(), p.len(), "{path}: moves/p length for {fen}");
        by_key.insert(key4(fen), (mv, p));
        fens.push(fen.to_string());
    }
    let mut rewards = HashMap::new();
    if let Some(lp) = labels {
        for j in read_jsonl(lp, partial) {
            let i = j["i"].as_u64().unwrap() as usize;
            assert_eq!(j["fen"].as_str().unwrap(), fens[i], "{lp}: label row {i}: fen differs from {path} row {i}");
            let ok: HashSet<&str> = j["moves"].as_array().unwrap().iter().zip(j["drop"].as_array().unwrap())
                .filter(|(_, d)| d.as_f64().unwrap() < 0.05).map(|(m, _)| m.as_str().unwrap()).collect();
            let tm = &by_key[&key4(&fens[i])].0;
            let mut r: Vec<(String, f32)> = tm.iter().map(|m| (m.clone(), if ok.contains(m.as_str()) { 1.0 } else { 0.0 })).collect();
            if ok.is_empty() { let b = j["best"].as_str().unwrap(); for (m, x) in r.iter_mut() { if m == b { *x = 1.0; } } }
            rewards.insert(key4(&fens[i]), r);
        }
    }
    Teacher { by_key, rewards, rows: rows.len() }
}

struct LoadStats { positions: usize, with_teacher: usize, with_labels: usize, zero_reward: usize }

/// Games, their boards and moves, and one `Pos` per idx row (legal moves from shakmaty; teacher / labels joined by key).
fn load_split(dir: &str, split: &str, teacher: Option<&Teacher>) -> (Data, LoadStats) {
    let games_raw = read_jsonl(&format!("{dir}/games_{split}.jsonl"), false);
    let idx = read_jsonl(&format!("{dir}/idx_{split}.jsonl"), false);
    let mut gid: HashMap<String, usize> = HashMap::new();
    let mut games = Vec::new();
    let mut ids = Vec::new();
    let mut need: Vec<Vec<(usize, String, usize)>> = Vec::new(); // per game: (k, key, row)
    for g in &games_raw {
        let id = g["id"].as_str().unwrap().to_string();
        let moves: Vec<(usize, usize, usize)> = g["moves"].as_array().unwrap().iter().map(|u| move_feat(u.as_str().unwrap(), false)).collect();
        assert_eq!(moves.len(), PLIES, "game {id}: {} plies", moves.len());
        gid.insert(id.clone(), games.len());
        ids.push(id);
        games.push(Game { moves, boards: Vec::new() });
        need.push(Vec::new());
    }
    for r in &idx {
        let g = *gid.get(r["game"].as_str().unwrap()).expect("idx game not in games file");
        need[g].push((r["ply"].as_u64().unwrap() as usize - 1, r["key"].as_str().unwrap().to_string(), r["row"].as_u64().unwrap() as usize));
    }
    let mut pos: Vec<Pos> = Vec::with_capacity(idx.len());
    let mut st = LoadStats { positions: 0, with_teacher: 0, with_labels: 0, zero_reward: 0 };
    for (gi, g) in games_raw.iter().enumerate() {
        let ucis: Vec<&str> = g["moves"].as_array().unwrap().iter().map(|u| u.as_str().unwrap()).collect();
        let want: HashMap<usize, (String, usize)> = need[gi].iter().map(|(k, key, row)| (*k, (key.clone(), *row))).collect();
        let mut p = Chess::default();
        let mut boards = Vec::with_capacity(PLIES);
        for t in 0..PLIES {
            if let Some((key, row)) = want.get(&t) {
                assert_eq!(&key4(&fen_of(&p)), key, "game {}: position after {t} plies differs from idx key", ids[gi]);
                let moves: Vec<Mv> = p.legal_moves().into_iter().map(|m| mv_of(&modgrad_chess::uci_str(m))).collect();
                let (mut tp, mut rw) = (None, None);
                if let Some(tc) = teacher {
                    if let Some((tm, probs)) = tc.by_key.get(key) {
                        let at: HashMap<String, usize> = moves.iter().enumerate().map(|(i, m)| (uci_of(*m), i)).collect();
                        assert_eq!(tm.len(), moves.len(), "teacher moves != legal moves at {key}");
                        let mut a = vec![0f32; moves.len()];
                        for (m, &pr) in tm.iter().zip(probs) { a[*at.get(m).unwrap_or_else(|| panic!("teacher move {m} illegal at {key}"))] = pr; }
                        tp = Some(a);
                        st.with_teacher += 1;
                        if let Some(rr) = tc.rewards.get(key) {
                            let mut b = vec![0f32; moves.len()];
                            for (m, x) in rr { b[at[m]] = *x; }
                            if b.iter().any(|&x| x > 0.0) { rw = Some(b); st.with_labels += 1; } else { st.zero_reward += 1; }
                        }
                    }
                }
                pos.push(Pos { game: gi, k: t, moves, key: key.clone(), row: *row, teacher: tp, reward: rw });
                st.positions += 1;
            }
            let m = modgrad_chess::parse_uci(&p, ucis[t]).unwrap_or_else(|| panic!("game {}: illegal move {} at ply {}", ids[gi], ucis[t], t + 1));
            p.play_unchecked(m);
            boards.push(board_codes(&p));
        }
        games[gi].boards = boards;
    }
    let _ = teacher.map(|t| t.rows);
    (Data { games, pos, ids }, st)
}

// ───────────────────────────── model ─────────────────────────────

#[derive(Clone, Copy, PartialEq, Debug)]
enum Arm { Slot, Gru, Seen }

struct Reg(Vec<(Param, usize, usize)>);
impl Reg {
    fn add(&mut self, p: Param, r: usize, c: usize) -> usize { assert_eq!(p.len(), r * c); self.0.push((p, r, c)); self.0.len() - 1 }
}

struct Lay { g1: usize, b1: usize, wqkv: usize, bqkv: usize, wo: usize, bo: usize, g2: usize, b2: usize, w1: usize, c1: usize, w2: usize, c2: usize }

#[allow(dead_code)]
struct Model {
    arm: Arm, d: usize, hidden: usize, gru: usize,
    par: Vec<(Param, usize, usize)>,
    // carrier (blind arms): S0 (initial slots / h0), POS (slot only), EF ET EP (move embeddings), W1 B1 WZ BZ WC BC (cell), WMAP BMAP (gru only)
    cell: Vec<usize>,
    ro_w: usize, ro_b: usize, // per-square 13-way readout over the d-wide square states
    // reader
    sq: usize, stm: usize, piece: usize,
    lay: Vec<Lay>,
    gf: usize, bf: usize, wf: usize, wt: usize, c: usize,
}

impl Model {
    fn new(arm: Arm, d: usize, hidden: usize, gru: usize, seed: u64) -> Self {
        assert!(d % HEADS == 0);
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed ^ 0xbb91);
        let mut reg = Reg(Vec::new());
        let mut mat = |reg: &mut Reg, r: usize, c: usize| reg.add(Param::uniform(r * c, c, &mut rng), r, c);
        let mut cell = Vec::new();
        let (mut ro_w, mut ro_b) = (usize::MAX, usize::MAX);
        match arm {
            Arm::Gru => {
                let x = 2 * PE + PR;
                cell.push(mat(&mut reg, 1, gru)); // h0
                cell.push(usize::MAX);
                for (r, c) in [(SQ, PE), (SQ, PE), (5, PR)] { cell.push(mat(&mut reg, r, c)); }
                for _ in 0..3 { cell.push(mat(&mut reg, gru, x + gru)); cell.push(reg.add(Param::zeros(gru), 1, gru)); }
                cell.push(mat(&mut reg, SQ * d, gru)); cell.push(reg.add(Param::zeros(SQ * d), 1, SQ * d)); // state -> 64 x d
                ro_w = mat(&mut reg, CODES, d); ro_b = reg.add(Param::zeros(CODES), 1, CODES);
            }
            Arm::Slot => {
                let x = d + PE + 2 + 2 * d + 2 * PE + PR;
                for (r, c) in [(SQ, d), (SQ, PE), (SQ, PE), (SQ, PE), (5, PR)] { cell.push(mat(&mut reg, r, c)); }
                cell.push(mat(&mut reg, hidden, x)); cell.push(reg.add(Param::zeros(hidden), 1, hidden));
                cell.push(mat(&mut reg, d, hidden)); cell.push(reg.add(Param::zeros(d), 1, d));
                cell.push(mat(&mut reg, d, hidden)); cell.push(reg.add(Param::zeros(d), 1, d));
                ro_w = mat(&mut reg, CODES, d); ro_b = reg.add(Param::zeros(CODES), 1, CODES);
            }
            Arm::Seen => {}
        }
        let sq = mat(&mut reg, SQ, d);
        let stm = mat(&mut reg, 2, d);
        let piece = if arm == Arm::Seen { mat(&mut reg, CODES, d) } else { usize::MAX };
        let mut lay = Vec::new();
        for _ in 0..2 {
            lay.push(Lay {
                g1: reg.add(Param::ones(d), 1, d), b1: reg.add(Param::zeros(d), 1, d),
                wqkv: mat(&mut reg, 3 * d, d), bqkv: reg.add(Param::zeros(3 * d), 1, 3 * d),
                wo: mat(&mut reg, d, d), bo: reg.add(Param::zeros(d), 1, d),
                g2: reg.add(Param::ones(d), 1, d), b2: reg.add(Param::zeros(d), 1, d),
                w1: mat(&mut reg, 4 * d, d), c1: reg.add(Param::zeros(4 * d), 1, 4 * d),
                w2: mat(&mut reg, d, 4 * d), c2: reg.add(Param::zeros(d), 1, d),
            });
        }
        let gf = reg.add(Param::ones(d), 1, d);
        let bf = reg.add(Param::zeros(d), 1, d);
        // D9 head: zero-initialised (as d9_probe), 5 promotion biases
        let wf = reg.add(Param::zeros(d), 1, d);
        let wt = reg.add(Param::zeros(d), 1, d);
        let c = reg.add(Param::zeros(5), 5, 1);
        Self { arm, d, hidden, gru, par: reg.0, cell, ro_w, ro_b, sq, stm, piece, lay, gf, bf, wf, wt, c }
    }
    fn n_params(&self) -> usize { self.par.iter().map(|p| p.0.len()).sum() }
    fn n_reader_params(&self) -> usize { self.par[self.sq..].iter().map(|p| p.0.len()).sum() }
    fn blind(&self) -> bool { self.arm != Arm::Seen }
}

fn tanh(tape: &mut Tape, u: Var) -> Var { let a = tape.scalar_mul(u, 2.0); let s = tape.sigmoid(a); let t = tape.scalar_mul(s, 2.0); tape.add_scalar(t, -1.0) }
fn blend(tape: &mut Tape, z: Var, new: Var, old: Var) -> Var {
    let nz = tape.scalar_mul(z, -1.0); let omz = tape.add_scalar(nz, 1.0);
    let a = tape.mul(omz, old); let c = tape.mul(z, new); tape.add(a, c)
}

struct Fwd {
    leaves: Vec<Var>,
    /// position ids in row order of `logits`
    order: Vec<usize>,
    /// padded legal-move logits `[N, m]` (padding = -1e9)
    logits: Option<Var>,
    m: usize,
    /// per-ply 13-way readout logits `[B·64, 13]` (blind arms, when requested)
    ro: Vec<Var>,
    /// slot of each game in the batch, for `ro` rows
    slot_of: HashMap<usize, usize>,
}

impl Model {
    /// Carrier unroll over `t_end` plies of `games`: the per-ply 64 × d square states `[B·64, d]` (index t = after ply t + 1).
    fn carry(&self, tape: &mut Tape, l: &[Var], games: &[&Game], t_end: usize) -> Vec<Var> {
        let b = games.len();
        let d = self.d;
        let c = &self.cell;
        let (s0, pos, ef, et, ep, w1, b1, wz, bz, wc, bc) = (c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9], c[10]);
        let mut out = Vec::with_capacity(t_end);
        let mut state = if self.arm == Arm::Gru { tape.repeat_rows(l[s0], b) } else { tape.vcat(&vec![l[s0]; b]) };
        let pos_t = if self.arm == Arm::Gru { None } else { Some(tape.vcat(&vec![l[pos]; b])) };
        for t in 0..t_end {
            let fr: Vec<usize> = games.iter().map(|g| g.moves[t].0).collect();
            let to: Vec<usize> = games.iter().map(|g| g.moves[t].1).collect();
            let pr: Vec<usize> = games.iter().map(|g| g.moves[t].2).collect();
            let ef_ = tape.gather_rows(l[ef], fr.clone());
            let et_ = tape.gather_rows(l[et], to.clone());
            let ep_ = tape.gather_rows(l[ep], pr);
            let e1 = tape.hcat(ef_, et_);
            let mv = tape.hcat(e1, ep_);
            if self.arm == Arm::Gru {
                let xh = tape.hcat(mv, state);
                let z0 = tape.linear(xh, l[w1], Some(l[b1])); let z = tape.sigmoid(z0);
                let r0 = tape.linear(xh, l[wz], Some(l[bz])); let r = tape.sigmoid(r0);
                let rh = tape.mul(r, state);
                let xr = tape.hcat(mv, rh);
                let n0 = tape.linear(xr, l[wc], Some(l[bc])); let n = tanh(tape, n0);
                state = blend(tape, z, state, n); // h' = (1 − z) ⊙ n + z ⊙ h
                let o = tape.linear(state, l[c[11]], Some(l[c[12]]));
                out.push(tape.reshape(o, b * SQ, d));
            } else {
                let mut flags = vec![0.0f32; b * SQ * 2];
                for g in 0..b { flags[(g * SQ + fr[g]) * 2] = 1.0; flags[(g * SQ + to[g]) * 2 + 1] = 1.0; }
                let sf = tape.gather_rows(state, (0..b).map(|g| g * SQ + fr[g]).collect());
                let st = tape.gather_rows(state, (0..b).map(|g| g * SQ + to[g]).collect());
                let ctx = tape.hcat(sf, st);
                let fl = tape.leaf(Tensor::from_slice(&flags, b * SQ, 2));
                let c1 = tape.hcat(ctx, mv);
                let cr = tape.repeat_rows(c1, SQ);
                let x0 = tape.hcat(state, pos_t.unwrap());
                let x1 = tape.hcat(x0, fl);
                let x = tape.hcat(x1, cr);
                let h0 = tape.linear(x, l[w1], Some(l[b1])); let h = tape.gelu(h0);
                let z0 = tape.linear(h, l[wz], Some(l[bz])); let z = tape.sigmoid(z0);
                let cc = tape.linear(h, l[wc], Some(l[bc]));
                state = blend(tape, z, cc, state); // S' = (1 − z) ⊙ S + z ⊙ c
                out.push(state);
            }
        }
        let _ = d;
        out
    }

    /// One pre-norm self-attention + MLP block over `[n·64, d]` square states.
    fn block(&self, tape: &mut Tape, l: &[Var], ly: &Lay, x: Var, n: usize) -> Var {
        let (d, dh) = (self.d, self.d / HEADS);
        let h = tape.layer_norm(x, l[ly.g1], l[ly.b1], LN_EPS);
        let qkv = tape.linear(h, l[ly.wqkv], Some(l[ly.bqkv]));
        let mut heads = Vec::with_capacity(3);
        for i in 0..3 {
            let s = tape.slice_cols(qkv, i * d, d);
            heads.push(tape.permute4(s, [n, SQ, HEADS, dh], [0, 2, 1, 3])); // [n·H·64, dh]
        }
        let e = n * HEADS;
        let sc0 = tape.bmm(heads[0], heads[1], e, SQ, dh, SQ, true);
        let sc = tape.scalar_mul(sc0, 1.0 / (dh as f32).sqrt());
        let p = tape.softmax_rows(sc);
        let o0 = tape.bmm(p, heads[2], e, SQ, SQ, dh, false); // [e·64, dh]
        let o1 = tape.permute4(o0, [n, HEADS, SQ, dh], [0, 2, 1, 3]); // [n·64·H, dh]
        let o = tape.reshape(o1, n * SQ, d);
        let pr = tape.linear(o, l[ly.wo], Some(l[ly.bo]));
        let x = tape.add(x, pr);
        let h2 = tape.layer_norm(x, l[ly.g2], l[ly.b2], LN_EPS);
        let m0 = tape.linear(h2, l[ly.w1], Some(l[ly.c1]));
        let m1 = tape.gelu(m0);
        let m2 = tape.linear(m1, l[ly.w2], Some(l[ly.c2]));
        tape.add(x, m2)
    }

    /// Everything up to the padded legal-move logits for `pos_ids` (all in `games`' games).
    /// `t_end`: plies to unroll (>= every position's k); `want_ro`: also build the per-ply board readout.
    fn forward(&self, tape: &mut Tape, data: &Data, game_ids: &[usize], pos_ids: &[usize], t_end: usize, want_ro: bool) -> Fwd {
        let d = self.d;
        let leaves: Vec<Var> = self.par.iter().map(|(p, r, c)| tape.leaf(Tensor::from_slice(&p.w, *r, *c))).collect();
        let l = &leaves;
        let slot_of: HashMap<usize, usize> = game_ids.iter().enumerate().map(|(s, &g)| (g, s)).collect();
        // rows ordered by (k, slot)
        let mut order: Vec<usize> = pos_ids.to_vec();
        order.sort_by_key(|&i| (data.pos[i].k, slot_of[&data.pos[i].game], i));
        let n = order.len();
        let games: Vec<&Game> = game_ids.iter().map(|&g| &data.games[g]).collect();
        let mut ro = Vec::new();
        let mut x: Option<Var> = None;
        if n > 0 {
            if self.blind() {
                let sts = self.carry(tape, l, &games, t_end);
                if want_ro {
                    for s in &sts { ro.push(tape.linear(*s, l[self.ro_w], Some(l[self.ro_b]))); }
                }
                let mut parts = Vec::new();
                let mut i = 0;
                while i < n {
                    let k = data.pos[order[i]].k;
                    let mut idx = Vec::new();
                    while i < n && data.pos[order[i]].k == k {
                        let s = slot_of[&data.pos[order[i]].game];
                        idx.extend(s * SQ..(s + 1) * SQ);
                        i += 1;
                    }
                    parts.push(tape.gather_rows(sts[k - 1], idx));
                }
                x = Some(tape.vcat(&parts));
            } else {
                let codes: Vec<usize> = order.iter().flat_map(|&i| data.games[data.pos[i].game].boards[data.pos[i].k - 1].iter().map(|&c| c as usize)).collect();
                x = Some(tape.gather_rows(l[self.piece], codes));
            }
        } else if want_ro && self.blind() {
            let sts = self.carry(tape, l, &games, t_end);
            for s in &sts { ro.push(tape.linear(*s, l[self.ro_w], Some(l[self.ro_b]))); }
        }
        let Some(x0) = x else { return Fwd { leaves, order, logits: None, m: 0, ro, slot_of } };
        // reader: + square embedding + side-to-move embedding
        let sqe = tape.vcat(&vec![l[self.sq]; n]);
        let stm_idx: Vec<usize> = order.iter().flat_map(|&i| std::iter::repeat_n(data.pos[i].k % 2, SQ)).collect();
        let ste = tape.gather_rows(l[self.stm], stm_idx);
        let x1 = tape.add(x0, sqe);
        let mut x = tape.add(x1, ste);
        for ly in &self.lay { x = self.block(tape, l, ly, x, n); }
        let xf = tape.layer_norm(x, l[self.gf], l[self.bf], LN_EPS);
        let lf = tape.linear(xf, l[self.wf], None);
        let lt = tape.linear(xf, l[self.wt], None);
        let m = order.iter().map(|&i| data.pos[i].moves.len()).max().unwrap();
        let (mut ifr, mut ito, mut ipr) = (Vec::with_capacity(n * m), Vec::with_capacity(n * m), Vec::with_capacity(n * m));
        let mut mask = vec![NEG; n * m];
        for (r, &i) in order.iter().enumerate() {
            let mv = &data.pos[i].moves;
            for j in 0..m {
                if let Some(&(a, b, c)) = mv.get(j) { ifr.push(r * SQ + a as usize); ito.push(r * SQ + b as usize); ipr.push(c as usize); mask[r * m + j] = 0.0; }
                else { ifr.push(r * SQ); ito.push(r * SQ); ipr.push(0); }
            }
        }
        let gf_ = tape.gather_rows(lf, ifr);
        let gt_ = tape.gather_rows(lt, ito);
        let gc_ = tape.gather_rows(l[self.c], ipr);
        let s1 = tape.add(gf_, gt_);
        let s2 = tape.add(s1, gc_);
        let lg = tape.reshape(s2, n, m);
        let mk = tape.leaf(Tensor::from_slice(&mask, n, m));
        let logits = tape.add(lg, mk);
        let _ = d;
        Fwd { leaves, order, logits: Some(logits), m, ro, slot_of }
    }

    /// Training loss for a batch of games over their teacher positions. Returns (total, main, aux) vars.
    fn loss(&self, tape: &mut Tape, data: &Data, game_ids: &[usize], pos_ids: &[usize], t_end: usize, lambda: f32, aux_w: f32) -> (Fwd, Option<Var>, Option<Var>, Option<Var>) {
        let want_aux = self.blind() && aux_w > 0.0;
        let f = self.forward(tape, data, game_ids, pos_ids, t_end, want_aux);
        let n = f.order.len();
        let mut main: Option<Var> = None;
        if let Some(lg) = f.logits {
            let m = f.m;
            // per-game weights: mean over a game's positions, then mean over games with positions
            let mut cnt: HashMap<usize, usize> = HashMap::new();
            for &i in &f.order { *cnt.entry(data.pos[i].game).or_insert(0) += 1; }
            let g_n = cnt.len() as f32;
            let lq = tape.log_softmax_rows(lg);
            let mut a = vec![0.0f32; n * m];
            let mut s = vec![0.0f32; n * m];
            let mut mr = vec![NEG; n * m];
            let mut any_rl = false;
            for (r, &i) in f.order.iter().enumerate() {
                let p = &data.pos[i];
                let w = 1.0 / (cnt[&p.game] as f32 * g_n);
                let t = p.teacher.as_ref().expect("training position without teacher row");
                let rl = lambda > 0.0 && p.reward.is_some();
                let cw = if rl { 1.0 - lambda } else { 1.0 };
                for j in 0..p.moves.len() { a[r * m + j] = -w * cw * t[j]; }
                if rl {
                    let rw = p.reward.as_ref().unwrap();
                    let js = rw.iter().position(|&x| x > 0.0).unwrap();
                    s[r * m + js] = -w * lambda;
                    for j in 0..p.moves.len() { if rw[j] > 0.0 { mr[r * m + j] = 0.0; } }
                    any_rl = true;
                }
            }
            let at = tape.leaf(Tensor::from_slice(&a, n, m));
            let pa = tape.mul(lq, at);
            let mut tot = tape.sum(pa);
            if any_rl {
                let mk = tape.leaf(Tensor::from_slice(&mr, n, m));
                let lg2 = tape.add(lg, mk);
                let lqr = tape.log_softmax_rows(lg2);
                let st = tape.leaf(Tensor::from_slice(&s, n, m));
                let d = tape.sub(lq, lqr);
                let pr = tape.mul(d, st);
                let rs = tape.sum(pr);
                tot = tape.add(tot, rs);
            }
            main = Some(tot);
        }
        let mut aux: Option<Var> = None;
        if want_aux {
            let games: Vec<&Game> = game_ids.iter().map(|&g| &data.games[g]).collect();
            let mut acc: Option<Var> = None;
            for t in 0..t_end {
                let tgt: Vec<usize> = games.iter().flat_map(|g| g.boards[t].iter().map(|&c| c as usize)).collect();
                let ce = tape.softmax_cross_entropy(f.ro[t], tgt);
                acc = Some(match acc { None => ce, Some(x) => tape.add(x, ce) });
            }
            aux = acc.map(|x| tape.scalar_mul(x, 1.0 / t_end as f32));
        }
        let total = match (main, aux) {
            (Some(a), Some(b)) => { let bb = tape.scalar_mul(b, aux_w); Some(tape.add(a, bb)) }
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(tape.scalar_mul(b, aux_w)),
            (None, None) => None,
        };
        (f, total, main, aux)
    }
}

// ───────────────────────────── evaluation ─────────────────────────────

#[derive(Clone)]
struct Rec { ply: usize, in_train: bool, top1: Option<bool>, kl: Option<f64>, board: Option<bool>, chosen: usize }

struct EvalSet { ids: Vec<usize>, in_train: Vec<bool> }

fn softmax(l: &[f32]) -> Vec<f64> {
    let m = l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f64> = l.iter().map(|&x| ((x - m) as f64).exp()).collect();
    let z: f64 = e.iter().sum();
    e.iter().map(|x| x / z).collect()
}

impl Model {
    /// Evaluate `eval.ids[..n]` (positions of the test `data`): chosen move, top-1 agreement and KL against the
    /// teacher where there is a teacher row, and the whole-board readout accuracy at the asked ply (blind arms).
    fn evaluate(&self, data: &Data, eval: &EvalSet, n: usize, batch: usize) -> Vec<Rec> {
        let mut by_game: Vec<(usize, Vec<usize>)> = Vec::new();
        let mut at: HashMap<usize, usize> = HashMap::new();
        for e in 0..n {
            let g = data.pos[eval.ids[e]].game;
            let s = *at.entry(g).or_insert_with(|| { by_game.push((g, Vec::new())); by_game.len() - 1 });
            by_game[s].1.push(e);
        }
        let mut recs: Vec<Option<Rec>> = vec![None; n];
        for chunk in by_game.chunks(batch) {
            let gids: Vec<usize> = chunk.iter().map(|c| c.0).collect();
            let es: Vec<usize> = chunk.iter().flat_map(|c| c.1.iter().copied()).collect();
            let pids: Vec<usize> = es.iter().map(|&e| eval.ids[e]).collect();
            let t_end = pids.iter().map(|&i| data.pos[i].k).max().unwrap();
            let mut tape = Tape::new();
            let f = self.forward(&mut tape, data, &gids, &pids, t_end, self.blind());
            let lg = tape.val(f.logits.unwrap()).data.clone();
            for (r, &pid) in f.order.iter().enumerate() {
                let e = es[pids.iter().position(|&x| x == pid).unwrap()];
                let p = &data.pos[pid];
                let row = &lg[r * f.m..r * f.m + p.moves.len()];
                let chosen = (0..row.len()).max_by(|&a, &b| row[a].total_cmp(&row[b])).unwrap();
                let (mut top1, mut kl) = (None, None);
                if let Some(t) = &p.teacher {
                    let top = (0..t.len()).max_by(|&a, &b| t[a].total_cmp(&t[b])).unwrap();
                    top1 = Some(top == chosen);
                    let q = softmax(row);
                    kl = Some(t.iter().zip(&q).filter(|(p, _)| **p > 1e-9).map(|(p, q)| *p as f64 * ((*p as f64).ln() - q.max(1e-12).ln())).sum());
                }
                let mut board = None;
                if self.blind() {
                    let s = f.slot_of[&p.game];
                    let v = &tape.val(f.ro[p.k - 1]).data;
                    let bd = &data.games[p.game].boards[p.k - 1];
                    board = Some((0..SQ).all(|q| {
                        let rr = &v[(s * SQ + q) * CODES..(s * SQ + q + 1) * CODES];
                        (0..CODES).max_by(|&a, &b| rr[a].total_cmp(&rr[b])).unwrap() == bd[q] as usize
                    }));
                }
                recs[e] = Some(Rec { ply: p.k + 1, in_train: eval.in_train[e], top1, kl, board, chosen });
            }
        }
        recs.into_iter().map(|r| r.unwrap()).collect()
    }
}

fn bin_of(ply: usize) -> usize { if ply <= 20 { 0 } else if ply <= 30 { 1 } else { 2 } }
const BINS: [&str; 3] = ["9-20", "21-30", "31-40"];

fn agg(recs: &[Rec], only_not_in_train: bool) -> serde_json::Value {
    let sel: Vec<&Rec> = recs.iter().filter(|r| !(only_not_in_train && r.in_train)).collect();
    let stat = |v: &[&Rec]| {
        let t: Vec<&&Rec> = v.iter().filter(|r| r.top1.is_some()).collect();
        let b: Vec<&&Rec> = v.iter().filter(|r| r.board.is_some()).collect();
        let nt = t.len().max(1) as f64;
        serde_json::json!({
            "n": v.len(), "n_teacher": t.len(),
            "top1": t.iter().filter(|r| r.top1 == Some(true)).count() as f64 / nt,
            "kl": t.iter().map(|r| r.kl.unwrap()).sum::<f64>() / nt,
            "board_exact": if b.is_empty() { serde_json::Value::Null } else { serde_json::json!(b.iter().filter(|r| r.board == Some(true)).count() as f64 / b.len() as f64) },
        })
    };
    let mut o = serde_json::Map::new();
    o.insert("all".into(), stat(&sel));
    for (i, name) in BINS.iter().enumerate() {
        let v: Vec<&Rec> = sel.iter().copied().filter(|r| bin_of(r.ply) == i).collect();
        o.insert((*name).into(), stat(&v));
    }
    serde_json::Value::Object(o)
}

fn all_finite(v: &serde_json::Value) -> bool {
    match v {
        serde_json::Value::Number(n) => n.as_f64().map_or(true, |x| x.is_finite()),
        serde_json::Value::Array(a) => a.iter().all(all_finite),
        serde_json::Value::Object(o) => o.values().all(all_finite),
        _ => true,
    }
}

fn eval_report(recs: &[Rec]) -> serde_json::Value {
    serde_json::json!({"all_positions": agg(recs, false), "not_in_train": agg(recs, true)})
}

// ───────────────────────────── main ─────────────────────────────

fn write_moves(path: &std::path::Path, rows: &[serde_json::Value], data: &Data, eval: &EvalSet, chosen: &[usize]) {
    let mut f = std::fs::File::create(path).unwrap();
    for ((row, &pid), &c) in rows.iter().zip(&eval.ids).zip(chosen) {
        writeln!(f, "{}", serde_json::json!({"fen": row["fen"], "move": uci_of(data.pos[pid].moves[c])})).unwrap();
    }
}

fn main() {
    let v: Vec<String> = std::env::args().skip(1).collect();
    let val = |k: &str| v.iter().position(|a| a == k).and_then(|i| v.get(i + 1).cloned());
    let num = |k: &str, d: usize| val(k).map_or(d, |x| x.parse().unwrap());
    let flag = |k: &str| v.iter().any(|a| a == k);
    let arm_name = val("--arm").expect("--arm blind-slot|blind-gru|seen|random|teacher");
    let out = std::path::PathBuf::from(val("--out").expect("--out"));
    std::fs::create_dir_all(&out).unwrap();
    let dir = val("--data").unwrap_or_else(|| "benchmarks/bp1".into());
    let partial = flag("--allow-partial");
    let smoke = flag("--smoke");
    let (steps, bsz, seed, every) = (num("--steps", 30000), num("--batch", 16), num("--seed", 0) as u64, num("--every", 2000));
    let lr: f32 = val("--lr").map_or(1e-3, |x| x.parse().unwrap());
    let lambda: f32 = val("--rl-weight").map_or(0.0, |x| x.parse().unwrap());
    let aux_w: f32 = val("--aux-weight").map_or(0.5, |x| x.parse().unwrap());
    assert!((0.0..1.0).contains(&lambda), "--rl-weight in [0, 1)");

    // ── test side: positions, teacher, eval set ──
    let labels_path = val("--labels").unwrap_or_else(|| format!("{dir}/labels_train.jsonl"));
    let teacher_test = load_teacher(&format!("{dir}/teacher_test.jsonl"), None, partial);
    let (test, tst) = load_split(&dir, "test", Some(&teacher_test));
    eprintln!("test: {} positions, {} with a teacher row ({} teacher rows)", tst.positions, tst.with_teacher, teacher_test.rows);
    if tst.with_teacher < tst.positions && !partial { panic!("teacher_test.jsonl covers {} of {} test positions; pass --allow-partial to proceed", tst.with_teacher, tst.positions); }
    let idx_test = read_jsonl(&format!("{dir}/idx_test.jsonl"), false);
    let in_train_keys: HashSet<String> = read_jsonl(&format!("{dir}/idx_train.jsonl"), false).iter().map(|r| r["key"].as_str().unwrap().to_string()).collect();
    let pos_rows = read_jsonl(&format!("{dir}/pos_test.jsonl"), false);
    let chosen_rows: Vec<usize> = {
        let mut rng = rand::rngs::StdRng::seed_from_u64(EVAL_SEED);
        rand::seq::index::sample(&mut rng, idx_test.len(), EVAL_N).into_vec()
    };
    // pos ids are in idx order (load_split pushes per game, so map via the idx row)
    let pid_of_row: HashMap<usize, usize> = test.pos.iter().enumerate().map(|(i, p)| (p.row, i)).collect();
    let eval = EvalSet {
        ids: chosen_rows.iter().map(|&r| pid_of_row[&(idx_test[r]["row"].as_u64().unwrap() as usize)]).collect(),
        in_train: chosen_rows.iter().map(|&r| in_train_keys.contains(idx_test[r]["key"].as_str().unwrap())).collect(),
    };
    let eval_rows: Vec<serde_json::Value> = chosen_rows.iter().zip(&eval.in_train).map(|(&r, &it)| {
        let ir = &idx_test[r];
        let pr = &pos_rows[ir["row"].as_u64().unwrap() as usize];
        assert_eq!(key4(pr["fen"].as_str().unwrap()), ir["key"].as_str().unwrap());
        serde_json::json!({"fen": pr["fen"], "history": pr["history"], "game": ir["game"], "ply": ir["ply"], "key": ir["key"], "row": ir["row"], "in_train": it})
    }).collect();
    let eval_path = out.parent().map(|p| p.to_path_buf()).unwrap_or_else(|| ".".into()).join("eval_positions.jsonl");
    let eval_text: String = eval_rows.iter().map(|r| r.to_string() + "\n").collect();
    if eval_path.exists() {
        assert_eq!(std::fs::read_to_string(&eval_path).unwrap(), eval_text, "{}: differs from the regenerated eval set", eval_path.display());
    } else {
        std::fs::write(&eval_path, &eval_text).unwrap();
        eprintln!("wrote {}", eval_path.display());
    }
    eprintln!("eval set: {} positions, {} also occur in train games", eval.ids.len(), eval.in_train.iter().filter(|&&x| x).count());

    // ── policy-file modes ──
    if arm_name == "random" || arm_name == "teacher" {
        let mut rng = rand::rngs::StdRng::seed_from_u64(EVAL_SEED ^ 0x5eed);
        let chosen: Vec<usize> = eval.ids.iter().map(|&i| {
            let p = &test.pos[i];
            if arm_name == "random" { rng.random_range(0..p.moves.len()) } else {
                let t = p.teacher.as_ref().expect("teacher policy needs a teacher row for every eval position");
                (0..t.len()).max_by(|&a, &b| t[a].total_cmp(&t[b])).unwrap()
            }
        }).collect();
        write_moves(&out.join("moves_tick1.jsonl"), &eval_rows, &test, &eval, &chosen);
        eprintln!("{arm_name}: wrote {}", out.join("moves_tick1.jsonl").display());
        return;
    }

    let arm = match arm_name.as_str() { "blind-slot" => Arm::Slot, "blind-gru" => Arm::Gru, "seen" => Arm::Seen, x => panic!("unknown arm {x}") };
    let (d, hidden, gru) = (num("--d", 64), num("--hidden", 128), num("--gru", 1024));
    let mut m = Model::new(arm, d, hidden, gru, seed);
    eprintln!("{arm_name}: {} parameters ({} in the reader+head), d {d}", m.n_params(), m.n_reader_params());

    // ── train side ──
    let use_labels = lambda > 0.0;
    let labels_ok = std::path::Path::new(&labels_path).exists();
    if use_labels && !labels_ok && !partial { panic!("--rl-weight {lambda} needs {labels_path} (or --allow-partial)"); }
    let teacher_train = load_teacher(&format!("{dir}/teacher_train.jsonl"), if use_labels && labels_ok { Some(labels_path.as_str()) } else { None }, partial);
    let (mut train, trs) = load_split(&dir, "train", Some(&teacher_train));
    eprintln!("train: {} positions, {} with a teacher row ({} teacher rows), {} with reward labels, {} labelled rows with no rewarded move (treated as unlabelled, CE only)", trs.positions, trs.with_teacher, teacher_train.rows, trs.with_labels, trs.zero_reward);
    if trs.with_teacher < trs.positions && !partial { panic!("teacher_train.jsonl covers {} of {} train positions; pass --allow-partial to proceed", trs.with_teacher, trs.positions); }
    if use_labels && !partial && trs.with_labels + trs.zero_reward < trs.with_teacher { panic!("labels cover {} of {} train positions; pass --allow-partial to proceed", trs.with_labels + trs.zero_reward, trs.with_teacher); }
    if use_labels { eprintln!("RL term: {} of {} teacher positions carry labels; the rest use CE only", trs.with_labels, trs.with_teacher); }
    if flag("--fake-teacher") {
        // Build-check only (needs --smoke): a synthetic, board-determined teacher and labels for train positions
        // without a real row, so a smoke run can train before the real dump exists. Never a registered input.
        assert!(smoke, "--fake-teacher is for --smoke runs only");
        for p in train.pos.iter_mut().filter(|p| p.teacher.is_none()) {
            let b = &train.games[p.game].boards[p.k - 1];
            let lg: Vec<f32> = p.moves.iter().map(|&(f, t, _)| 2.0 * (b[t as usize] != 0) as u8 as f32 + 1.0 * (b[f as usize] % 6 == 1) as u8 as f32).collect();
            let q = softmax(&lg);
            p.teacher = Some(q.iter().map(|&x| x as f32).collect());
            let mut r: Vec<f32> = p.moves.iter().map(|&(f, _, _)| (b[f as usize] % 6 == 1) as u8 as f32).collect();
            if r.iter().all(|&x| x == 0.0) { r.iter_mut().for_each(|x| *x = 1.0); }
            p.reward = Some(r);
        }
        eprintln!("--fake-teacher: synthetic teacher and labels filled in for train positions without a row");
    }
    let mut train_pos_of_game: Vec<Vec<usize>> = vec![Vec::new(); train.games.len()];
    for (i, p) in train.pos.iter().enumerate() { if p.teacher.is_some() { train_pos_of_game[p.game].push(i); } }
    let pool: Vec<usize> = (0..train.games.len()).filter(|&g| !train_pos_of_game[g].is_empty()).collect();
    eprintln!("training pool: {} of {} games have at least one teacher position", pool.len(), train.games.len());

    if flag("--gradcheck") {
        gradcheck(&mut m, &mut train, num("--gradcheck-plies", 12), aux_w.max(0.5));
        return;
    }
    assert!(!pool.is_empty(), "no training games with teacher rows");

    let mut rng = rand::rngs::StdRng::seed_from_u64(seed.wrapping_mul(0x9E37_79B9).wrapping_add(1));
    let mut hyper = AdamHyper::new(lr);
    let mut log = std::fs::File::create(out.join("log.jsonl")).unwrap();
    let t0 = std::time::Instant::now();
    let (mut run, mut run_main, mut run_aux) = (0.0f32, 0.0f32, 0.0f32);
    let mut order = pool.clone();
    let mut cursor = order.len();
    let quick_n = EVAL_QUICK.min(eval.ids.len());
    let redact = |j: serde_json::Value| if smoke { serde_json::json!({"finite": all_finite(&j)}) } else { j };
    let mut done = 0usize;
    for step in 1..=steps {
        if cursor + bsz > order.len() { order.shuffle(&mut rng); cursor = 0; }
        let gids: Vec<usize> = order[cursor..cursor + bsz].to_vec();
        cursor += bsz;
        let pids: Vec<usize> = gids.iter().flat_map(|&g| train_pos_of_game[g].iter().copied()).collect();
        let mut tape = Tape::new();
        let (f, total, main, aux) = m.loss(&mut tape, &train, &gids, &pids, UNROLL, lambda, aux_w);
        let Some(total) = total else { continue };
        let l = tape.val(total).data[0];
        let grads = tape.backward(total);
        let mut sq = 0.0f64;
        for ((p, _, _), lv) in m.par.iter_mut().zip(&f.leaves) { p.g.copy_from_slice(&grads.get(*lv).data); sq += p.grad_sq(); }
        let norm = sq.sqrt() as f32;
        let scale = if norm > 1.0 { 1.0 / norm } else { 1.0 };
        hyper.t += 1;
        for (p, _, _) in m.par.iter_mut() { p.adamw(&hyper, scale); }
        done += 1;
        let (lm, la) = (main.map_or(0.0, |x| tape.val(x).data[0]), aux.map_or(0.0, |x| tape.val(x).data[0]));
        if done == 1 { run = l; run_main = lm; run_aux = la; } else { run = 0.98 * run + 0.02 * l; run_main = 0.98 * run_main + 0.02 * lm; run_aux = 0.98 * run_aux + 0.02 * la; }
        let sps = t0.elapsed().as_secs_f32() / step as f32;
        if step % every == 0 || step == steps || (smoke && step % 10 == 0) {
            let mut j = serde_json::json!({"step": step, "train_loss": run, "train_main": run_main, "train_aux": run_aux, "s_per_step": sps});
            if step % every == 0 || step == steps {
                let recs = m.evaluate(&test, &eval, quick_n, bsz);
                j["eval200"] = redact(eval_report(&recs));
            }
            eprintln!("step {step} train loss {run:.4} (main {run_main:.4}, aux {run_aux:.4}) | {sps:.3} s/step{}", if j.get("eval200").is_some() { format!(" | eval200 {}", if smoke { j["eval200"].to_string() } else { j["eval200"]["all_positions"]["all"].to_string() }) } else { String::new() });
            writeln!(log, "{j}").unwrap();
        }
    }

    // ── final evaluation on the full eval set ──
    let recs = m.evaluate(&test, &eval, eval.ids.len(), bsz);
    let chosen: Vec<usize> = recs.iter().map(|r| r.chosen).collect();
    write_moves(&out.join("moves_tick1.jsonl"), &eval_rows, &test, &eval, &chosen);
    if !smoke {
        let mut f = std::fs::File::create(out.join("eval_detail.jsonl")).unwrap();
        for (i, r) in recs.iter().enumerate() {
            writeln!(f, "{}", serde_json::json!({"i": i, "ply": r.ply, "in_train": r.in_train, "top1": r.top1, "kl": r.kl, "board_exact": r.board})).unwrap();
        }
    }
    let rep = redact(eval_report(&recs));
    let summary = serde_json::json!({"arm": arm_name, "steps": steps, "steps_done": done, "batch": bsz, "lr": lr, "seed": seed, "d": d, "hidden": hidden, "gru": gru,
        "rl_weight": lambda, "aux_weight": if m.blind() { aux_w } else { 0.0 }, "params": m.n_params(), "reader_params": m.n_reader_params(),
        "allow_partial": partial, "train_positions": trs.positions, "train_with_teacher": trs.with_teacher, "train_with_labels": trs.with_labels,
        "eval_n": eval.ids.len(), "eval_in_train": eval.in_train.iter().filter(|&&x| x).count(), "seconds": t0.elapsed().as_secs_f32(),
        "s_per_step": t0.elapsed().as_secs_f32() / steps.max(1) as f32, "final_train_loss": run, "eval": rep});
    std::fs::write(out.join("summary.json"), serde_json::to_string_pretty(&summary).unwrap()).unwrap();
    if smoke { eprintln!("{arm_name} s{seed}: smoke done; test metrics redacted, finite {}", summary["eval"]["finite"]); }
    else { println!("{arm_name} s{seed}: {}", summary["eval"]["all_positions"]["all"]); }
}

/// Finite-difference check of the full loss (teacher CE + RL term + board readout, as configured) on two games.
/// Every parameter gets a small random perturbation first so that zero-initialised paths carry gradient; the
/// teacher and reward labels are synthetic, so this needs no teacher data.
fn gradcheck(m: &mut Model, data: &mut Data, plies: usize, aux_w: f32) {
    let mut rng = rand::rngs::StdRng::seed_from_u64(1);
    for (p, _, _) in m.par.iter_mut() { for w in p.w.iter_mut() { *w += rng.random_range(-0.1f32..0.1); } }
    let games: Vec<usize> = (0..2).collect();
    let mut pids = Vec::new();
    for (i, p) in data.pos.iter_mut().enumerate() {
        if games.contains(&p.game) && p.k >= K0 && p.k < plies {
            let n = p.moves.len();
            let raw: Vec<f32> = (0..n).map(|_| rng.random_range(0.0f32..1.0).powi(3) + 1e-3).collect();
            let z: f32 = raw.iter().sum();
            p.teacher = Some(raw.iter().map(|x| x / z).collect());
            let mut r: Vec<f32> = (0..n).map(|_| if rng.random_range(0.0f32..1.0) < 0.3 { 1.0 } else { 0.0 }).collect();
            r[rng.random_range(0..n)] = 1.0;
            p.reward = Some(r);
            pids.push(i);
        }
    }
    assert!(!pids.is_empty(), "gradcheck: no positions (--gradcheck-plies must exceed {K0})");
    let lambda = 0.5f32;
    let mut tape = Tape::new();
    let (f, total, _, _) = m.loss(&mut tape, data, &games, &pids, plies, lambda, aux_w);
    let total = total.unwrap();
    let l0 = tape.val(total).data[0];
    let grads = tape.backward(total);
    let g: Vec<Vec<f32>> = f.leaves.iter().map(|lv| grads.get(*lv).data.clone()).collect();
    let loss_at = |m: &Model| -> f32 {
        let mut t = Tape::new();
        let (_, tot, _, _) = m.loss(&mut t, data, &games, &pids, plies, lambda, aux_w);
        t.val(tot.unwrap()).data[0]
    };
    let (mut worst, mut worst_abs, mut checked, mut n_big) = (0.0f32, 0.0f32, 0, 0);
    for k in 0..m.par.len() {
        let n = m.par[k].0.len();
        let mut picks = vec![0usize, n / 3, 2 * n / 3, n - 1];
        // the largest-gradient entry too, so a dead path cannot hide behind zeros
        picks.push((0..n).max_by(|&a, &b| g[k][a].abs().total_cmp(&g[k][b].abs())).unwrap());
        picks.sort(); picks.dedup();
        for j in picks {
            let w0 = m.par[k].0.w[j];
            let eps = 1e-2f32;
            m.par[k].0.w[j] = w0 + eps; let lp = loss_at(m);
            m.par[k].0.w[j] = w0 - eps; let lm = loss_at(m);
            m.par[k].0.w[j] = w0;
            let fd = (lp - lm) / (2.0 * eps);
            // f32 loss resolution (~2e-7 at loss ~3) over 2·eps gives ~1e-5 of finite-difference noise: entries
            // below 2e-3 are judged by absolute difference only.
            let diff = (fd - g[k][j]).abs();
            worst_abs = worst_abs.max(diff);
            let big = fd.abs().max(g[k][j].abs()) >= 2e-3;
            let rel = if big { diff / fd.abs().max(g[k][j].abs()) } else { 0.0 };
            if big { worst = worst.max(rel); n_big += 1; }
            checked += 1;
            if (big && rel > 0.02) || diff > 1e-4 { println!("param {k} index {j}: analytic {:+.6} finite-difference {:+.6} rel {:.4}", g[k][j], fd, rel); }
        }
    }
    println!("gradcheck ({:?}, d {}, {} positions, {} plies, loss {l0:.4}): {checked} entries over {} tensors; worst relative error {worst:.4} over the {n_big} entries with |grad| >= 2e-3; worst absolute difference {worst_abs:.2e}", m.arm, m.d, pids.len(), plies, m.par.len());
}

