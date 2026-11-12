//! BT-1 (docs/design/blindfold-chess.md, "Trained carriers"): carry a chess
//! position from the move stream alone. Each ply the model receives one move
//! (from-square, to-square, promotion) and never a board; after every ply a
//! 13-way readout per square is trained against the true board.
//!
//!   bf_track --arm slot|slot-noaddr|gru --out DIR [--steps 3000] [--batch 16] [--train-plies 40]
//!            [--test-games 200] [--test-plies 80] [--lr 1e-3] [--seed 0] [--every 500]
//!            [--d 32] [--hidden 128] [--gru 512]
//!
//! Arms:
//! - `slot`: 64 per-square slots `[d]`. One cell, shared by every square,
//!   updates each slot from: its own state, its square embedding, two flags
//!   (is this the move's from-square / to-square), the states of the move's
//!   from- and to-slots, and the move's embeddings. Gated update.
//! - `slot-noaddr`: the same cell without the two flags and without the from-/
//!   to-slot states: every slot sees only its own state and the move's
//!   embeddings.
//! - `gru`: one pooled state `[gru]` (a GRU over move embeddings); the board is
//!   read from it by one linear map to 64 × 13.
//!
//! Also reported, with no learning: RULE (copy from → to, clear from, set the
//! promotion piece; no castling-rook or en-passant handling).
//!
//! Games are uniformly random legal games from the start position (train and
//! test from disjoint seeds), rejected if they end before the needed length.
//! Squares are absolute (a1 = 0 … h8 = 63). Piece codes: 0 empty, 1–6 white
//! P N B R Q K, 7–12 black.

use std::io::Write;

use modgrad_autograd::{Tape, Tensor, Var};
use modgrad_chess::shakmaty::{self, Chess, Color, Position, Role, Square};
use modgrad_tasks::nn::{AdamHyper, Param};
use rand::{Rng, SeedableRng};

const SQ: usize = 64;
const CODES: usize = 13;
const PE: usize = 16; // square / move embedding width
const PR: usize = 8; // promotion embedding width

struct Game { moves: Vec<(usize, usize, usize)>, boards: Vec<[u8; SQ]> }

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

/// One random legal game of exactly `plies` plies (`boards[t]` = the board after ply `t + 1`).
fn random_game(plies: usize, rng: &mut impl Rng) -> Game {
    loop {
        let mut p = Chess::default();
        let mut g = Game { moves: Vec::with_capacity(plies), boards: Vec::with_capacity(plies) };
        while g.moves.len() < plies {
            let ms = p.legal_moves();
            if ms.is_empty() || p.is_game_over() { break; }
            let m = ms[rng.random_range(0..ms.len())];
            let u = modgrad_chess::uci_str(m);
            let b = u.as_bytes();
            let sq = |f: u8, r: u8| (r - b'1') as usize * 8 + (f - b'a') as usize;
            let promo = match b.get(4) { None => 0, Some(b'n') => 1, Some(b'b') => 2, Some(b'r') => 3, Some(b'q') => 4, _ => panic!("promo") };
            g.moves.push((sq(b[0], b[1]), sq(b[2], b[3]), promo));
            p = p.play(m).unwrap();
            g.boards.push(board_codes(&p));
        }
        if g.moves.len() == plies { return g; }
    }
}

fn start_board() -> [u8; SQ] { board_codes(&Chess::default()) }

#[derive(Clone, Copy, PartialEq)]
enum Arm { Slot, SlotNoAddr, Gru }

struct Model { arm: Arm, d: usize, hidden: usize, gru: usize, par: Vec<(Param, usize, usize)> }

// Parameter indices (slot arms).
const S0: usize = 0; const POS: usize = 1; const EF: usize = 2; const ET: usize = 3; const EP: usize = 4;
const W1: usize = 5; const B1: usize = 6; const WZ: usize = 7; const BZ: usize = 8; const WC: usize = 9; const BC: usize = 10;
const WO: usize = 11; const BO: usize = 12;
// GRU arm reuses EF/ET/EP; S0 = h0; W1 = Wz, WZ = Wr, WC = Wn (biases alike); WO/BO the readout.

impl Model {
    fn new(arm: Arm, d: usize, hidden: usize, gru: usize, seed: u64) -> Self {
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed ^ 0xb7);
        let mut mat = |r: usize, c: usize| (Param::uniform(r * c, c, &mut rng), r, c);
        let bias = |n: usize| (Param::zeros(n), 1, n);
        let par = match arm {
            Arm::Gru => {
                let x = 2 * PE + PR;
                vec![mat(1, gru), bias(1), mat(SQ, PE), mat(SQ, PE), mat(5, PR),
                     mat(gru, x + gru), bias(gru), mat(gru, x + gru), bias(gru), mat(gru, x + gru), bias(gru),
                     mat(SQ * CODES, gru), bias(SQ * CODES)]
            }
            _ => {
                let x = d + PE + 2 + 2 * d + 2 * PE + PR;
                vec![mat(SQ, d), mat(SQ, PE), mat(SQ, PE), mat(SQ, PE), mat(5, PR),
                     mat(hidden, x), bias(hidden), mat(d, hidden), bias(d), mat(d, hidden), bias(d),
                     mat(CODES, d), bias(CODES)]
            }
        };
        Self { arm, d, hidden, gru, par }
    }
    fn n_params(&self) -> usize { self.par.iter().map(|p| p.0.len()).sum() }
    fn state_floats(&self) -> usize { if self.arm == Arm::Gru { self.gru } else { SQ * self.d } }

    /// Unroll over `plies` plies of `games`. Returns the parameter leaves, the
    /// per-ply logits (`[B·64, 13]`, game-major) and, when `train`, the mean loss.
    fn unroll(&self, tape: &mut Tape, games: &[&Game], plies: usize, train: bool) -> (Vec<Var>, Vec<Var>, Option<Var>) {
        let b = games.len();
        let leaves: Vec<Var> = self.par.iter().map(|(p, r, c)| tape.leaf(Tensor::from_slice(&p.w, *r, *c))).collect();
        let l = |i: usize| leaves[i];
        let mut logits = Vec::with_capacity(plies);
        let mut loss: Option<Var> = None;
        let tanh = |tape: &mut Tape, u: Var| { let a = tape.scalar_mul(u, 2.0); let s = tape.sigmoid(a); let t = tape.scalar_mul(s, 2.0); tape.add_scalar(t, -1.0) };
        let blend = |tape: &mut Tape, z: Var, new: Var, old: Var| {
            let nz = tape.scalar_mul(z, -1.0); let omz = tape.add_scalar(nz, 1.0);
            let a = tape.mul(omz, old); let c = tape.mul(z, new); tape.add(a, c)
        };
        let mut state = match self.arm {
            Arm::Gru => tape.repeat_rows(l(S0), b),
            _ => tape.vcat(&vec![l(S0); b]),
        };
        let pos_t = if self.arm == Arm::Gru { None } else { Some(tape.vcat(&vec![l(POS); b])) };
        for t in 0..plies {
            let (fr, to, pr): (Vec<usize>, Vec<usize>, Vec<usize>) = (games.iter().map(|g| g.moves[t].0).collect(), games.iter().map(|g| g.moves[t].1).collect(), games.iter().map(|g| g.moves[t].2).collect());
            let ef = tape.gather_rows(l(EF), fr.clone());
            let et = tape.gather_rows(l(ET), to.clone());
            let ep = tape.gather_rows(l(EP), pr);
            let e1 = tape.hcat(ef, et);
            let mv = tape.hcat(e1, ep);
            let lg = match self.arm {
                Arm::Gru => {
                    let xh = tape.hcat(mv, state);
                    let z0 = tape.linear(xh, l(W1), Some(l(B1))); let z = tape.sigmoid(z0);
                    let r0 = tape.linear(xh, l(WZ), Some(l(BZ))); let r = tape.sigmoid(r0);
                    let rh = tape.mul(r, state);
                    let xr = tape.hcat(mv, rh);
                    let n0 = tape.linear(xr, l(WC), Some(l(BC))); let n = tanh(tape, n0);
                    state = blend(tape, z, state, n); // h' = (1 − z) ⊙ n + z ⊙ h
                    let o = tape.linear(state, l(WO), Some(l(BO)));
                    tape.reshape(o, b * SQ, CODES)
                }
                _ => {
                    let addr = self.arm == Arm::Slot;
                    let mut flags = vec![0.0f32; b * SQ * 2];
                    let ctx = if addr {
                        for g in 0..b { flags[(g * SQ + fr[g]) * 2] = 1.0; flags[(g * SQ + to[g]) * 2 + 1] = 1.0; }
                        let sf = tape.gather_rows(state, (0..b).map(|g| g * SQ + fr[g]).collect());
                        let st = tape.gather_rows(state, (0..b).map(|g| g * SQ + to[g]).collect());
                        tape.hcat(sf, st)
                    } else {
                        tape.leaf(Tensor::zeros(b, 2 * self.d))
                    };
                    let fl = tape.leaf(Tensor::from_slice(&flags, b * SQ, 2));
                    let c1 = tape.hcat(ctx, mv);
                    let cr = tape.repeat_rows(c1, SQ);
                    let x0 = tape.hcat(state, pos_t.unwrap());
                    let x1 = tape.hcat(x0, fl);
                    let x = tape.hcat(x1, cr);
                    let h0 = tape.linear(x, l(W1), Some(l(B1))); let h = tape.gelu(h0);
                    let z0 = tape.linear(h, l(WZ), Some(l(BZ))); let z = tape.sigmoid(z0);
                    let c = tape.linear(h, l(WC), Some(l(BC)));
                    state = blend(tape, z, c, state); // S' = (1 − z) ⊙ S + z ⊙ c
                    tape.linear(state, l(WO), Some(l(BO)))
                }
            };
            if train {
                let tgt: Vec<usize> = games.iter().flat_map(|g| g.boards[t].iter().map(|&c| c as usize)).collect();
                let ce = tape.softmax_cross_entropy(lg, tgt);
                loss = Some(match loss { None => ce, Some(a) => tape.add(a, ce) });
            }
            logits.push(lg);
        }
        let loss = loss.map(|a| tape.scalar_mul(a, 1.0 / plies as f32));
        (leaves, logits, loss)
    }

    /// Predicted codes `[game][ply][square]`.
    fn predict(&self, games: &[Game], plies: usize, batch: usize) -> Vec<Vec<[u8; SQ]>> {
        let mut out = Vec::with_capacity(games.len());
        for chunk in games.chunks(batch) {
            let refs: Vec<&Game> = chunk.iter().collect();
            let mut tape = Tape::new();
            let (_, logits, _) = self.unroll(&mut tape, &refs, plies, false);
            let mut per: Vec<Vec<[u8; SQ]>> = vec![Vec::with_capacity(plies); chunk.len()];
            for lg in &logits {
                let v = tape.val(*lg);
                for (g, pg) in per.iter_mut().enumerate() {
                    let mut bd = [0u8; SQ];
                    for s in 0..SQ {
                        let row = &v.data[(g * SQ + s) * CODES..(g * SQ + s + 1) * CODES];
                        bd[s] = (0..CODES).max_by(|&a, &c| row[a].total_cmp(&row[c])).unwrap() as u8;
                    }
                    pg.push(bd);
                }
            }
            out.extend(per);
        }
        out
    }
}

/// RULE reference: copy from → to, clear from, set the promotion piece.
fn rule_predict(games: &[Game], plies: usize) -> Vec<Vec<[u8; SQ]>> {
    games.iter().map(|g| {
        let mut b = start_board();
        (0..plies).map(|t| {
            let (f, to, pr) = g.moves[t];
            let mut pc = b[f];
            if pr > 0 { pc = (pr as u8 + 1) + if pc > 6 { 6 } else { 0 }; }
            b[to] = pc; b[f] = 0;
            b
        }).collect()
    }).collect()
}

const AGE_BINS: [&str; 5] = ["0-9", "10-19", "20-29", "30+", "untouched"];

/// Per-game tallies at the scored plies: [phase][bin] (correct, total) and exact boards per phase.
/// Phase 0: plies 10..=train_plies; phase 1: plies beyond.
fn score(games: &[Game], pred: &[Vec<[u8; SQ]>], plies: usize, train_plies: usize) -> serde_json::Value {
    let start = start_board();
    // per game: changed-square accuracy and exact rate, per phase
    let mut per_game: Vec<[[f64; 2]; 2]> = Vec::new(); // [phase][changed acc, exact rate]
    let mut bins = [[(0u64, 0u64); 5]; 2];
    let mut by_ply: Vec<(usize, f64, f64)> = Vec::new();
    let scored: Vec<usize> = (1..=plies / 10).map(|k| k * 10).collect();
    let mut ply_tally = vec![(0u64, 0u64, 0u64, 0u64); scored.len()]; // changed correct, changed total, exact, games
    for (g, pg) in games.iter().zip(pred) {
        let mut last = [usize::MAX; SQ];
        let mut prev = start;
        let mut tal = [[0u64; 4]; 2]; // changed correct, changed total, exact, positions
        for t in 0..plies {
            for s in 0..SQ { if g.boards[t][s] != prev[s] { last[s] = t + 1; } }
            prev = g.boards[t];
            let ply = t + 1;
            let Some(k) = scored.iter().position(|&p| p == ply) else { continue };
            let ph = usize::from(ply > train_plies);
            let mut exact = true;
            for s in 0..SQ {
                let ok = pg[t][s] == g.boards[t][s];
                exact &= ok;
                let bin = if last[s] == usize::MAX { 4 } else { ((ply - last[s]) / 10).min(3) };
                bins[ph][bin].0 += ok as u64; bins[ph][bin].1 += 1;
                if bin < 4 { tal[ph][0] += ok as u64; tal[ph][1] += 1; ply_tally[k].0 += ok as u64; ply_tally[k].1 += 1; }
            }
            tal[ph][2] += exact as u64; tal[ph][3] += 1;
            ply_tally[k].2 += exact as u64; ply_tally[k].3 += 1;
        }
        let f = |a: u64, b: u64| if b == 0 { f64::NAN } else { a as f64 / b as f64 };
        per_game.push([[f(tal[0][0], tal[0][1]), f(tal[0][2], tal[0][3])], [f(tal[1][0], tal[1][1]), f(tal[1][2], tal[1][3])]]);
    }
    for (k, &p) in scored.iter().enumerate() { let t = ply_tally[k]; by_ply.push((p, t.0 as f64 / t.1.max(1) as f64, t.2 as f64 / t.3.max(1) as f64)); }
    let stat = |ph: usize, j: usize| {
        let v: Vec<f64> = per_game.iter().map(|x| x[ph][j]).filter(|x| !x.is_nan()).collect();
        let n = v.len().max(1) as f64; let m = v.iter().sum::<f64>() / n;
        let se = (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (n - 1.0).max(1.0)).sqrt() / n.sqrt();
        serde_json::json!({"mean": m, "se": se})
    };
    let binj = |ph: usize| serde_json::Value::Object(AGE_BINS.iter().enumerate().map(|(i, n)| (n.to_string(), serde_json::json!({"acc": bins[ph][i].0 as f64 / bins[ph][i].1.max(1) as f64, "n": bins[ph][i].1}))).collect());
    serde_json::json!({
        "in_length": {"changed_acc": stat(0, 0), "exact": stat(0, 1), "by_age": binj(0)},
        "beyond": {"changed_acc": stat(1, 0), "exact": stat(1, 1), "by_age": binj(1)},
        "by_ply": by_ply.iter().map(|(p, a, e)| serde_json::json!({"ply": p, "changed_acc": a, "exact": e})).collect::<Vec<_>>(),
        "per_game_changed_acc_in_length": per_game.iter().map(|x| x[0][0]).collect::<Vec<_>>(),
        "per_game_changed_acc_beyond": per_game.iter().map(|x| x[1][0]).collect::<Vec<_>>(),
    })
}

fn main() {
    let v: Vec<String> = std::env::args().skip(1).collect();
    let val = |k: &str| v.iter().position(|a| a == k).and_then(|i| v.get(i + 1).cloned());
    let num = |k: &str, d: usize| val(k).map_or(d, |x| x.parse().unwrap());
    let arm_name = val("--arm").expect("--arm slot|slot-noaddr|gru|rule");
    let out = std::path::PathBuf::from(val("--out").expect("--out"));
    std::fs::create_dir_all(&out).unwrap();
    let (steps, bsz, train_plies, test_games, test_plies, seed, every) = (num("--steps", 3000), num("--batch", 16), num("--train-plies", 40), num("--test-games", 200), num("--test-plies", 80), num("--seed", 0) as u64, num("--every", 500));
    let lr: f32 = val("--lr").map_or(1e-3, |x| x.parse().unwrap());

    // Test games: a fixed seed, disjoint from every training seed.
    let mut trng = rand::rngs::StdRng::seed_from_u64(0x7e57_0000);
    let test: Vec<Game> = (0..test_games).map(|_| random_game(test_plies, &mut trng)).collect();
    if arm_name == "rule" {
        let s = score(&test, &rule_predict(&test, test_plies), test_plies, train_plies);
        std::fs::write(out.join("summary.json"), serde_json::to_string_pretty(&serde_json::json!({"arm": "rule", "test": s})).unwrap()).unwrap();
        println!("rule: in-length changed acc {:.4} exact {:.4} | beyond {:.4} exact {:.4}", s["in_length"]["changed_acc"]["mean"], s["in_length"]["exact"]["mean"], s["beyond"]["changed_acc"]["mean"], s["beyond"]["exact"]["mean"]);
        return;
    }
    let arm = match arm_name.as_str() { "slot" => Arm::Slot, "slot-noaddr" => Arm::SlotNoAddr, "gru" => Arm::Gru, x => panic!("unknown arm {x}") };
    let mut m = Model::new(arm, num("--d", 32), num("--hidden", 128), num("--gru", 512), seed);
    eprintln!("{arm_name}: {} parameters, carried state {} floats", m.n_params(), m.state_floats());

    let mut rng = rand::rngs::StdRng::seed_from_u64(seed.wrapping_mul(0x9E37_79B9).wrapping_add(1));
    let mut hyper = AdamHyper::new(lr);
    let mut log = std::fs::File::create(out.join("log.jsonl")).unwrap();
    let t0 = std::time::Instant::now();
    let mut run = 0.0f32;
    for step in 1..=steps {
        let games: Vec<Game> = (0..bsz).map(|_| random_game(train_plies, &mut rng)).collect();
        let refs: Vec<&Game> = games.iter().collect();
        let mut tape = Tape::new();
        let (leaves, _, loss) = m.unroll(&mut tape, &refs, train_plies, true);
        let loss = loss.unwrap();
        let l = tape.val(loss).data[0];
        let grads = tape.backward(loss);
        let mut sq = 0.0f64;
        for ((p, _, _), lv) in m.par.iter_mut().zip(&leaves) { p.g.copy_from_slice(&grads.get(*lv).data); sq += p.grad_sq(); }
        let norm = sq.sqrt() as f32;
        let scale = if norm > 1.0 { 1.0 / norm } else { 1.0 };
        hyper.t += 1;
        for (p, _, _) in m.par.iter_mut() { p.adamw(&hyper, scale); }
        run = if step == 1 { l } else { 0.98 * run + 0.02 * l };
        if step % every == 0 || step == steps {
            let quick = score(&test[..test_games.min(40)], &m.predict(&test[..test_games.min(40)], test_plies, bsz), test_plies, train_plies);
            eprintln!("step {step} train CE {run:.4} | test(40 games) changed acc in-length {:.4} beyond {:.4} | {:.2} s/step", quick["in_length"]["changed_acc"]["mean"], quick["beyond"]["changed_acc"]["mean"], t0.elapsed().as_secs_f32() / step as f32);
            writeln!(log, "{}", serde_json::json!({"step": step, "train_ce": run, "in_length": quick["in_length"]["changed_acc"]["mean"], "beyond": quick["beyond"]["changed_acc"]["mean"]})).unwrap();
        }
    }
    let s = score(&test, &m.predict(&test, test_plies, bsz), test_plies, train_plies);
    let summary = serde_json::json!({"arm": arm_name, "steps": steps, "batch": bsz, "train_plies": train_plies, "test_games": test_games, "test_plies": test_plies,
        "lr": lr, "seed": seed, "params": m.n_params(), "state_floats": m.state_floats(), "d": m.d, "hidden": m.hidden, "gru": m.gru,
        "seconds": t0.elapsed().as_secs_f32(), "final_train_ce": run, "test": s});
    std::fs::write(out.join("summary.json"), serde_json::to_string_pretty(&summary).unwrap()).unwrap();
    println!("{arm_name} s{seed}: in-length changed acc {:.4} exact {:.4} | beyond {:.4} exact {:.4}", s["in_length"]["changed_acc"]["mean"], s["in_length"]["exact"]["mean"], s["beyond"]["changed_acc"]["mean"], s["beyond"]["exact"]["mean"]);
}
