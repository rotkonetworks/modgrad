//! D9 (docs/design/chess-distill.md): a per-square probe on cached encoder
//! states, with no CTM. A move's logit is read from its from-square and
//! to-square states directly:
//!
//!   logit(m) = (P x_from · Q x_to) / sqrt(rank) + wf · x_from + wt · x_to + c[promo]
//!
//! `--rank 0` drops the bilinear term (a linear per-square probe). Same data
//! format, held-out split, loss (CE to the teacher policy) and outputs as
//! `d1_train`, so `reward_check --policy-file` reads `OUT/moves_tick1.jsonl`.
//!
//!   d9_probe --teacher T.jsonl --states DIR --eval-pos E.jsonl --eval-states DIR --out DIR
//!            [--rank 64] [--steps 32000] [--batch 32] [--lr 1e-3] [--seed 0] [--val 500]
//!            [--every 4000] [--gradcheck] [--labels LABELS.jsonl --rl-weight 1.0]
//!
//! `--rl-weight λ` (D11): loss = (1 − λ)·CE(teacher) − λ·log Σ_m π(m) r(m), where r(m) = 1 for moves
//! that passed the Stockfish audit in `--labels` (`reward_label` output). The second term is the
//! log-probability that the policy's sampled move earns the reward: exact, no sampling.
//!
//! Inputs are z-scored per feature (mean and std from the first 2,000 training
//! rows, std floored at 1e-3 × the largest feature std).

use std::io::Write;

use modgrad_chess::shakmaty::{self, Position};
use modgrad_tasks::nn::{AdamHyper, Param};
use modgrad_tasks::tasks::chess_student::{move_feat, SQUARES};
use rand::seq::SliceRandom;
use rand::SeedableRng;
use rayon::prelude::*;

struct Cache { data: Vec<u16>, hidden: usize, n: usize }

fn load_cache(dir: &str) -> Cache {
    let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(format!("{dir}/meta.json")).expect("meta")).unwrap();
    let (n, hidden) = (meta["n"].as_u64().unwrap() as usize, meta["hidden"].as_u64().unwrap() as usize);
    let bytes = std::fs::read(format!("{dir}/states.bf16")).expect("states");
    assert_eq!(bytes.len(), n * SQUARES * hidden * 2, "{dir}: states size");
    Cache { data: bytes.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect(), hidden, n }
}

impl Cache {
    fn states(&self, i: usize, st: &(Vec<f32>, Vec<f32>)) -> Vec<f32> {
        let per = SQUARES * self.hidden;
        let mut x: Vec<f32> = self.data[i * per..(i + 1) * per].iter().map(|&h| f32::from_bits((h as u32) << 16)).collect();
        for tok in x.chunks_exact_mut(self.hidden) { for j in 0..self.hidden { tok[j] = (tok[j] - st.0[j]) * st.1[j]; } }
        x
    }
    fn stats(&self, n: usize) -> (Vec<f32>, Vec<f32>) {
        let h = self.hidden;
        let per = SQUARES * h;
        let (mut s1, mut s2) = (vec![0f64; h], vec![0f64; h]);
        for i in 0..n {
            for tok in self.data[i * per..(i + 1) * per].chunks_exact(h) {
                for (j, &b) in tok.iter().enumerate() { let x = f32::from_bits((b as u32) << 16) as f64; s1[j] += x; s2[j] += x * x; }
            }
        }
        let m = (n * SQUARES) as f64;
        let mean: Vec<f64> = s1.iter().map(|s| s / m).collect();
        let sd: Vec<f64> = s2.iter().zip(&mean).map(|(s, mu)| (s / m - mu * mu).max(0.0).sqrt()).collect();
        let floor = 1e-3 * sd.iter().cloned().fold(0.0, f64::max);
        (mean.iter().map(|&x| x as f32).collect(), sd.iter().map(|&x| (1.0 / x.max(floor)) as f32).collect())
    }
}

fn legal(fen: &str) -> (bool, Vec<String>) {
    let p: shakmaty::Chess = fen.parse::<shakmaty::fen::Fen>().unwrap().into_position(shakmaty::CastlingMode::Standard).unwrap();
    (p.turn() == shakmaty::Color::Black, p.legal_moves().into_iter().map(modgrad_chess::uci_str).collect())
}

/// `r`: per-move reward (1 = the move passed the Stockfish audit), empty when unlabelled.
struct Pos { x: Vec<f32>, moves: Vec<(usize, usize, usize)>, p: Vec<f32>, r: Vec<f32> }

/// Parameters, in order: P [rank × h], Q [rank × h], wf [h], wt [h], c [5].
struct Probe { h: usize, rank: usize, par: Vec<Param>, /// Weight of the reward term (D11): loss = (1 − λ)·CE(teacher) − λ·log Σ_m π(m) r(m).
    lambda: f32 }

fn dot(a: &[f32], b: &[f32]) -> f32 { a.iter().zip(b).map(|(x, y)| x * y).sum() }

impl Probe {
    fn new(h: usize, rank: usize, seed: u64) -> Self {
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed ^ 0xd9);
        let par = vec![Param::uniform(rank * h, h, &mut rng), Param::uniform(rank * h, h, &mut rng), Param::zeros(h), Param::zeros(h), Param::zeros(5)];
        Self { h, rank, par, lambda: 0.0 }
    }
    fn n_params(&self) -> usize { self.par.iter().map(|p| p.len()).sum() }

    /// Per-square projections of the squares that occur in `pos.moves`: (u = P x per from-square, v = Q x per to-square).
    fn project(&self, pos: &Pos) -> (Vec<Option<Vec<f32>>>, Vec<Option<Vec<f32>>>) {
        let (h, r) = (self.h, self.rank);
        let mut u: Vec<Option<Vec<f32>>> = vec![None; SQUARES];
        let mut v: Vec<Option<Vec<f32>>> = vec![None; SQUARES];
        for &(a, b, _) in &pos.moves {
            if u[a].is_none() { let x = &pos.x[a * h..(a + 1) * h]; u[a] = Some((0..r).map(|k| dot(&self.par[0].w[k * h..(k + 1) * h], x)).collect()); }
            if v[b].is_none() { let x = &pos.x[b * h..(b + 1) * h]; v[b] = Some((0..r).map(|k| dot(&self.par[1].w[k * h..(k + 1) * h], x)).collect()); }
        }
        (u, v)
    }

    fn logits(&self, pos: &Pos, u: &[Option<Vec<f32>>], v: &[Option<Vec<f32>>]) -> Vec<f32> {
        let h = self.h;
        let s = if self.rank > 0 { 1.0 / (self.rank as f32).sqrt() } else { 0.0 };
        let mut lf = [f32::NAN; SQUARES];
        let mut lt = [f32::NAN; SQUARES];
        pos.moves.iter().map(|&(a, b, c)| {
            if lf[a].is_nan() { lf[a] = dot(&self.par[2].w, &pos.x[a * h..(a + 1) * h]); }
            if lt[b].is_nan() { lt[b] = dot(&self.par[3].w, &pos.x[b * h..(b + 1) * h]); }
            s * dot(u[a].as_ref().unwrap(), v[b].as_ref().unwrap()) + lf[a] + lt[b] + self.par[4].w[c]
        }).collect()
    }

    fn softmax(l: &[f32]) -> Vec<f32> {
        let m = l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let e: Vec<f32> = l.iter().map(|x| (x - m).exp()).collect();
        let z: f32 = e.iter().sum();
        e.iter().map(|x| x / z).collect()
    }

    /// Mean CE to the teacher over the batch and its gradients (same order as `par`).
    fn loss_grads(&self, batch: &[&Pos]) -> (f32, Vec<Vec<f32>>) {
        let (h, r) = (self.h, self.rank);
        let s = if r > 0 { 1.0 / (r as f32).sqrt() } else { 0.0 };
        let wt = 1.0 / batch.len() as f32;
        let zero = || (0.0f32, vec![vec![0.0f32; r * h], vec![0.0f32; r * h], vec![0.0f32; h], vec![0.0f32; h], vec![0.0f32; 5]]);
        batch.par_iter().fold(zero, |(mut loss, mut g), pos| {
            let (u, v) = self.project(pos);
            let q = Self::softmax(&self.logits(pos, &u, &v));
            let mut du = vec![vec![0.0f32; r]; SQUARES];
            let mut dv = vec![vec![0.0f32; r]; SQUARES];
            let (mut da, mut db) = ([0.0f32; SQUARES], [0.0f32; SQUARES]);
            let (mut fu, mut tu) = ([false; SQUARES], [false; SQUARES]);
            // Reward term: −log of the probability that the policy's move passes the audit.
            let lam = if pos.r.is_empty() { 0.0 } else { self.lambda };
            let z: f32 = if lam > 0.0 { q.iter().zip(&pos.r).map(|(a, b)| a * b).sum::<f32>().max(1e-12) } else { 1.0 };
            if lam > 0.0 { loss -= wt * lam * z.ln(); }
            for (m, &(a, b, c)) in pos.moves.iter().enumerate() {
                loss -= wt * (1.0 - lam) * pos.p[m] * q[m].max(1e-12).ln();
                let mut dl = wt * (1.0 - lam) * (q[m] - pos.p[m]);
                if lam > 0.0 { dl += wt * lam * (q[m] - q[m] * pos.r[m] / z); }
                let (ua, vb) = (u[a].as_ref().unwrap(), v[b].as_ref().unwrap());
                for k in 0..r { du[a][k] += dl * s * vb[k]; dv[b][k] += dl * s * ua[k]; }
                da[a] += dl; db[b] += dl; g[4][c] += dl;
                fu[a] = true; tu[b] = true;
            }
            for sq in 0..SQUARES {
                let x = &pos.x[sq * h..(sq + 1) * h];
                if fu[sq] {
                    for k in 0..r { let d = du[sq][k]; for (gw, xv) in g[0][k * h..(k + 1) * h].iter_mut().zip(x) { *gw += d * xv; } }
                    for (gw, xv) in g[2].iter_mut().zip(x) { *gw += da[sq] * xv; }
                }
                if tu[sq] {
                    for k in 0..r { let d = dv[sq][k]; for (gw, xv) in g[1][k * h..(k + 1) * h].iter_mut().zip(x) { *gw += d * xv; } }
                    for (gw, xv) in g[3].iter_mut().zip(x) { *gw += db[sq] * xv; }
                }
            }
            (loss, g)
        }).reduce(zero, |(la, mut ga), (lb, gb)| {
            for (a, b) in ga.iter_mut().zip(&gb) { for (x, y) in a.iter_mut().zip(b) { *x += y; } }
            (la + lb, ga)
        })
    }

    /// (mean CE, top-1 agreement with the teacher, argmax index per position).
    fn evaluate(&self, set: &[Pos]) -> (f64, f64, Vec<usize>) {
        let res: Vec<(f64, bool, usize)> = set.par_iter().map(|pos| {
            let (u, v) = self.project(pos);
            let l = self.logits(pos, &u, &v);
            let best = (0..l.len()).max_by(|&a, &b| l[a].total_cmp(&l[b])).unwrap();
            if pos.p.is_empty() { return (0.0, false, best); }
            let q = Self::softmax(&l);
            let ce = -pos.p.iter().zip(&q).map(|(p, q)| (*p as f64) * (q.max(1e-12) as f64).ln()).sum::<f64>();
            let top = (0..pos.p.len()).max_by(|&a, &b| pos.p[a].total_cmp(&pos.p[b])).unwrap();
            (ce, best == top, best)
        }).collect();
        let n = set.len().max(1) as f64;
        (res.iter().map(|r| r.0).sum::<f64>() / n, res.iter().filter(|r| r.1).count() as f64 / n, res.iter().map(|r| r.2).collect())
    }
}

fn main() {
    let v: Vec<String> = std::env::args().skip(1).collect();
    let val = |k: &str| v.iter().position(|a| a == k).and_then(|i| v.get(i + 1).cloned());
    let req = |k: &str| val(k).unwrap_or_else(|| panic!("{k} required"));
    let rank: usize = val("--rank").map_or(64, |x| x.parse().unwrap());
    let steps: usize = val("--steps").map_or(32000, |x| x.parse().unwrap());
    let bsz: usize = val("--batch").map_or(32, |x| x.parse().unwrap());
    let lr: f32 = val("--lr").map_or(1e-3, |x| x.parse().unwrap());
    let seed: u64 = val("--seed").map_or(0, |x| x.parse().unwrap());
    let n_val: usize = val("--val").map_or(500, |x| x.parse().unwrap());
    let every: usize = val("--every").map_or(4000, |x| x.parse().unwrap());
    let out = std::path::PathBuf::from(req("--out"));
    std::fs::create_dir_all(&out).unwrap();

    let teacher: Vec<serde_json::Value> = std::fs::read_to_string(req("--teacher")).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    let cache = load_cache(&req("--states"));
    assert_eq!(cache.n, teacher.len(), "teacher rows vs states rows");
    let eval_rows: Vec<serde_json::Value> = std::fs::read_to_string(req("--eval-pos")).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    let ecache = load_cache(&req("--eval-states"));
    assert_eq!(ecache.n, eval_rows.len(), "eval rows vs eval states rows");
    assert_eq!(ecache.hidden, cache.hidden);
    let n_train = teacher.len() - n_val;
    let st = cache.stats(n_train.min(2000));

    let labels: Vec<(Vec<(usize, usize, usize)>, Vec<f32>)> = teacher.iter().map(|r| {
        let (black, leg) = legal(r["fen"].as_str().unwrap());
        let mv: Vec<String> = r["moves"].as_array().unwrap().iter().map(|m| m.as_str().unwrap().to_string()).collect();
        let mut a = mv.clone(); a.sort(); let mut b = leg; b.sort();
        assert_eq!(a, b, "teacher moves != legal moves for {}", r["fen"]);
        (mv.iter().map(|m| move_feat(m, black)).collect(), r["p"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect())
    }).collect();
    // D11: reward labels (`reward_label` output) for the training rows; a move's reward is 1 if it
    // was audited with drop < 0.05, else 0 (unaudited moves count as 0).
    let lambda: f32 = val("--rl-weight").map_or(0.0, |x| x.parse().unwrap());
    let mut rewards: Vec<Vec<f32>> = vec![Vec::new(); teacher.len()];
    if let Some(path) = val("--labels") {
        for l in std::fs::read_to_string(path).expect("labels").lines() {
            let j: serde_json::Value = serde_json::from_str(l).unwrap();
            let i = j["i"].as_u64().unwrap() as usize;
            assert_eq!(j["fen"], teacher[i]["fen"], "label row {i}: fen differs");
            let ok: std::collections::HashSet<&str> = j["moves"].as_array().unwrap().iter().zip(j["drop"].as_array().unwrap())
                .filter(|(_, d)| d.as_f64().unwrap() < 0.05).map(|(m, _)| m.as_str().unwrap()).collect();
            rewards[i] = teacher[i]["moves"].as_array().unwrap().iter().map(|m| if ok.contains(m.as_str().unwrap()) { 1.0 } else { 0.0 }).collect();
            // No audited move passes: reward Stockfish's own best move.
            if ok.is_empty() { let b = j["best"].as_str().unwrap(); for (r, m) in rewards[i].iter_mut().zip(teacher[i]["moves"].as_array().unwrap()) { if m.as_str().unwrap() == b { *r = 1.0; } } }
        }
        assert!(rewards[..n_train].iter().all(|r| !r.is_empty()), "--labels must cover every training row");
    }
    assert!(lambda == 0.0 || val("--labels").is_some(), "--rl-weight needs --labels");
    let pos_of = |i: usize| Pos { x: cache.states(i, &st), moves: labels[i].0.clone(), p: labels[i].1.clone(), r: if i < n_train { rewards[i].clone() } else { Vec::new() } };
    let val_set: Vec<Pos> = (n_train..teacher.len()).map(pos_of).collect();

    let mut m = Probe::new(cache.hidden, rank, seed);
    m.lambda = lambda;
    if v.iter().any(|a| a == "--gradcheck") {
        // Non-zero linear terms so every path carries gradient.
        let mut rng = rand::rngs::StdRng::seed_from_u64(1);
        for k in 2..5 { let n = m.par[k].len(); m.par[k] = Param::uniform(n, cache.hidden, &mut rng); }
        let batch: Vec<Pos> = (0..4).map(pos_of).collect();
        let refs: Vec<&Pos> = batch.iter().collect();
        let (_, g) = m.loss_grads(&refs);
        let mut worst = 0.0f32;
        for k in 0..5 {
            if m.par[k].is_empty() { continue; }
            for j in [0usize, m.par[k].len() / 3, m.par[k].len() - 1] {
                let w0 = m.par[k].w[j];
                let eps = 1e-2f32;
                m.par[k].w[j] = w0 + eps; let lp = m.loss_grads(&refs).0;
                m.par[k].w[j] = w0 - eps; let lm = m.loss_grads(&refs).0;
                m.par[k].w[j] = w0;
                let fd = (lp - lm) / (2.0 * eps);
                let rel = (fd - g[k][j]).abs() / (fd.abs() + g[k][j].abs() + 1e-6);
                worst = worst.max(rel);
                println!("param {k} index {j}: analytic {:+.6} finite-difference {:+.6} rel {:.4}", g[k][j], fd, rel);
            }
        }
        println!("gradcheck worst relative error {worst:.4}");
        return;
    }

    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let mut order: Vec<usize> = (0..n_train).collect();
    let mut log = std::fs::File::create(out.join("log.jsonl")).unwrap();
    let mut hyper = AdamHyper::new(lr);
    let t0 = std::time::Instant::now();
    let mut cursor = order.len();
    let mut run_loss = 0.0f32;
    for step in 1..=steps {
        if cursor + bsz > order.len() { order.shuffle(&mut rng); cursor = 0; }
        let batch: Vec<Pos> = order[cursor..cursor + bsz].iter().map(|&i| pos_of(i)).collect();
        cursor += bsz;
        let refs: Vec<&Pos> = batch.iter().collect();
        let (l, g) = m.loss_grads(&refs);
        let norm = g.iter().flatten().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt() as f32;
        let scale = if norm > 1.0 { 1.0 / norm } else { 1.0 };
        hyper.t += 1;
        for (p, gp) in m.par.iter_mut().zip(g) { p.g = gp; p.adamw(&hyper, scale); }
        run_loss = if step == 1 { l } else { 0.98 * run_loss + 0.02 * l };
        if step % every == 0 || step == steps {
            let (ce, ag, _) = m.evaluate(&val_set);
            eprintln!("step {step} train CE {run_loss:.3} | val CE last tick {ce:.3} top-1 agree {:.1}% | {:.3} s/step", 100.0 * ag, t0.elapsed().as_secs_f32() / step as f32);
            serde_json::to_writer(&mut log, &serde_json::json!({"step": step, "train_ce": run_loss, "val": [[ce, ag]]})).unwrap();
            writeln!(log).unwrap();
        }
    }

    let (ce, ag, _) = m.evaluate(&val_set);
    let mut legs: Vec<Vec<String>> = Vec::new();
    let eval_set: Vec<Pos> = eval_rows.iter().enumerate().map(|(i, r)| {
        let (black, leg) = legal(r["fen"].as_str().unwrap());
        let p = Pos { x: ecache.states(i, &st), moves: leg.iter().map(|m| move_feat(m, black)).collect(), p: Vec::new(), r: Vec::new() };
        legs.push(leg);
        p
    }).collect();
    let (_, _, choice) = m.evaluate(&eval_set);
    let mut f = std::fs::File::create(out.join("moves_tick1.jsonl")).unwrap();
    for ((r, leg), &c) in eval_rows.iter().zip(&legs).zip(&choice) {
        writeln!(f, "{}", serde_json::json!({"fen": r["fen"], "move": leg[c]})).unwrap();
    }
    let summary = serde_json::json!({"probe": "per-square", "rank": rank, "steps": steps, "batch": bsz, "lr": lr, "seed": seed,
        "standardize": true, "rl_weight": lambda, "n_train": n_train, "n_val": n_val, "params": m.n_params(),
        "val_per_tick": [{"ce": ce, "agree": ag}], "seconds": t0.elapsed().as_secs_f32()});
    std::fs::write(out.join("summary.json"), serde_json::to_string_pretty(&summary).unwrap()).unwrap();
    eprintln!("{}", serde_json::to_string(&summary).unwrap());
}
