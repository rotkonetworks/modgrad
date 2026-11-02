//! Getting the maze CTM (cmm::AttnCtm, the paper's route-output recipe) to a
//! decent level: more training, multi-size training, random-K ticks.
//!
//!   cargo build --release -p modgrad-ctm --example maze_scale
//!   CFG=<name> RAYON_NUM_THREADS=4 target/release/examples/maze_scale run --seed S --out DIR
//!   target/release/examples/maze_scale report DIR
//!   target/release/examples/maze_scale attn CKPT OUT.json SET [N]
//!
//! Each configuration is pre-registered as an entry in `PREREGS` (committed
//! before its 3-seed run); `run` refuses a CFG without an entry. Env vars
//! override preset values only for pilots (the run log records every value).
//!
//! TARGET (user, 2026-10-10): held-out full-solve, mean of 3 seeds, with the
//! CTM's own most-certain-tick route and no solver/fallback:
//!   ≥ 90% at 11×11 and ≥ 70% at 17×17 (distance range [4,16], as in v1).

use std::collections::{BTreeMap, HashSet};
use std::io::Write as _;
use std::time::Instant;

use modgrad_autograd::{Eager, Ops, Tape, Tensor};
use modgrad_compute::neuron::SimpleRng;
use modgrad_ctm::cmm::{AttnCtm, AttnCtmConfig, CtmCoreConfig, ParamStore};
use modgrad_ctm::maze::*;
use modgrad_traits::optim::{adam_bias_correction, adamw_update};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Pre-registrations, one per configuration: (name, preset "KEY=VAL ...", text).
const PREREGS: &[(&str, &str, &str)] = &[];

// ───────────────────────── configuration ─────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Cfg {
    name: String,
    train_ks: Vec<usize>,
    d_min: usize,
    /// Training distance cap per size: min(L, dmax_per_k · k).
    dmax_per_k: usize,
    route_len: usize,
    lookahead: usize,
    ticks_min: usize,
    ticks_max: usize,
    eval_ticks: Vec<usize>,
    /// Primary tick budget for the target metric.
    primary_ticks: usize,
    n_train_per_size: usize,
    n_test: usize,
    batch: usize,
    steps: usize,
    lr: f32,
    warmup: usize,
    clip: f32,
    conv: Vec<usize>,
    heads: usize,
    d_head: usize,
    n_action: usize,
    d: usize,
    d_in: usize,
    m_s: usize,
    nlm_hidden: usize,
    n_sync: usize,
    /// Warm start: a checkpoint (maze_label_fraction or maze_scale JSON with
    /// a "params" list of named tensors). Empty = fresh init.
    init_from: String,
}

fn preset_map() -> BTreeMap<String, String> {
    let name = std::env::var("CFG").unwrap_or_default();
    let mut m = BTreeMap::new();
    if let Some((_, p, _)) = PREREGS.iter().find(|(n, _, _)| *n == name) {
        for kv in p.split_whitespace() {
            let (k, v) = kv.split_once('=').unwrap();
            m.insert(k.to_string(), v.to_string());
        }
    }
    m
}

fn get<T: std::str::FromStr>(pm: &BTreeMap<String, String>, k: &str, d: T) -> T {
    std::env::var(k).ok().or_else(|| pm.get(k).cloned()).and_then(|v| v.parse().ok()).unwrap_or(d)
}
fn list(pm: &BTreeMap<String, String>, k: &str, d: &str) -> Vec<usize> {
    let s: String = get(pm, k, d.to_string());
    s.split(',').map(|x| x.trim().parse().unwrap()).collect()
}

impl Cfg {
    fn load() -> Self {
        let pm = preset_map();
        let route_len = get(&pm, "ROUTE_LEN", 16);
        let ticks_max = get(&pm, "TICKS_MAX", 20);
        Cfg {
            name: std::env::var("CFG").unwrap_or_else(|_| "pilot".into()),
            train_ks: list(&pm, "TRAIN_KS", "5"),
            d_min: get(&pm, "D_MIN", 4),
            dmax_per_k: get(&pm, "DMAX_PER_K", 100),
            route_len,
            lookahead: get(&pm, "LOOKAHEAD", route_len / 4),
            ticks_min: get(&pm, "TICKS_MIN", ticks_max),
            ticks_max,
            eval_ticks: list(&pm, "EVAL_TICKS", &ticks_max.to_string()),
            primary_ticks: get(&pm, "PRIMARY_TICKS", ticks_max),
            n_train_per_size: get(&pm, "N_TRAIN", 10_000),
            n_test: get(&pm, "N_TEST", 1000),
            batch: get(&pm, "BATCH", 16),
            steps: get(&pm, "STEPS", 120_000),
            lr: get(&pm, "LR", 1e-3),
            warmup: get(&pm, "WARMUP", 500),
            clip: get(&pm, "CLIP", 1.0),
            conv: list(&pm, "CONV", "32,32,32"),
            heads: get(&pm, "HEADS", 4),
            d_head: get(&pm, "D_HEAD", 16),
            n_action: get(&pm, "N_ACTION", 128),
            d: get(&pm, "D", 256),
            d_in: get(&pm, "D_IN", 64),
            m_s: get(&pm, "M_S", 8),
            nlm_hidden: get(&pm, "NLM_HIDDEN", 4),
            n_sync: get(&pm, "N_SYNC", 256),
            init_from: get(&pm, "INIT_FROM", String::new()),
        }
    }
    fn model_cfg(&self) -> AttnCtmConfig {
        AttnCtmConfig { c_tick: 0,
            c_in: 3, conv: self.conv.clone(), heads: self.heads, d_head: self.d_head, n_action: self.n_action,
            core: CtmCoreConfig { d_in: self.d_in, d: self.d, m_s: self.m_s, nlm_hidden: self.nlm_hidden, n_sync: self.n_sync, out_dims: self.route_len * 5, syn_depth: 1 },
        }
    }
    fn dmax(&self, k: usize) -> usize { (self.dmax_per_k * k).min(self.route_len) }
}

// ───────────────────────── data ─────────────────────────

/// Held-out evaluation sets. "11s" and "17s" are EXACTLY the v1 sets
/// (maze_label_fraction.rs: test seed 0x7E57_0002 disjoint from the v1 pool;
/// 17×17 seed 0x00D0_0003), distance [4,16] — the target's sets, also used by
/// the DeepThinking comparator. "13s"/"15s"/"21s": same range, new seeds.
/// "Nf": distance [4, L] (full route range), only when L > 16.
fn eval_specs(c: &Cfg) -> Vec<(String, usize, usize, u64)> {
    let mut v = vec![("11s".to_string(), 5, 16, 0x7E57_0002u64), ("17s".to_string(), 8, 16, 0x00D0_0003)];
    for (i, &k) in [6usize, 7, 10].iter().enumerate() { v.push((format!("{}s", 2 * k + 1), k, 16, 0xE7A1_5E70 + i as u64)); }
    if c.route_len > 16 {
        for (i, &k) in [7usize, 8, 10].iter().enumerate() { v.push((format!("{}f", 2 * k + 1), k, c.route_len, 0xE7A1_F000 + i as u64)); }
    }
    v
}

/// The v1 10k training pool (11×11, distance [4,16]).
fn v1_pool() -> Vec<Maze> { gen_set(10_000, 5, 4, 16, 0x7EA1_0001, &HashSet::new()) }

struct Data { train: BTreeMap<usize, Vec<Maze>>, evals: Vec<(String, Vec<Maze>)> }

fn data(c: &Cfg) -> Data {
    let t0 = Instant::now();
    let v1 = v1_pool();
    let v1h: HashSet<u64> = v1.iter().map(|m| m.grid_hash()).collect();
    let mut evals = Vec::new();
    let mut ex: BTreeMap<usize, HashSet<u64>> = BTreeMap::new();
    ex.insert(5, v1h.clone());
    for (name, k, dmax, seed) in eval_specs(c) {
        // v1 sets keep v1 exclusions exactly (11s excluded the v1 pool, 17s nothing).
        let excl = if name == "17s" { HashSet::new() } else { ex.get(&k).cloned().unwrap_or_default() };
        let set = gen_set(c.n_test, k, c.d_min, dmax, seed, &excl);
        ex.entry(k).or_default().extend(set.iter().map(|m| m.grid_hash()));
        evals.push((name, set));
    }
    let mut train = BTreeMap::new();
    for &k in &c.train_ks {
        // 11×11 trains on the v1 pool itself (comparable with v1 and the
        // comparator); other sizes get fresh pools excluding every eval grid.
        let set = if k == 5 { v1.clone() } else {
            let ev: HashSet<u64> = ex.get(&k).cloned().unwrap_or_default();
            gen_set(c.n_train_per_size, k, c.d_min, c.dmax(k), 0x7EA1_5CA1 + k as u64, &ev)
        };
        let h: HashSet<u64> = set.iter().map(|m| m.grid_hash()).collect();
        for (nm, es) in &evals { if es[0].k == k { assert!(es.iter().all(|m| !h.contains(&m.grid_hash())), "train {k} overlaps eval {nm}"); } }
        train.insert(k, set);
    }
    eprintln!("data: train {:?} (11x11 = v1 pool; others {} each, distance [{}, min(L,{}k)]), eval {:?}; all sets distinct, eval ∩ train = ∅ asserted, {:.1}s",
        c.train_ks.iter().map(|k| 2 * k + 1).collect::<Vec<_>>(), c.n_train_per_size, c.d_min, c.dmax_per_k,
        evals.iter().map(|(n, _)| n.clone()).collect::<Vec<_>>(), t0.elapsed().as_secs_f32());
    Data { train, evals }
}

// ───────────────────────── model I/O ─────────────────────────

struct Out { logits: Vec<Vec<f32>> }

fn log_softmax5(x: &[f32]) -> [f32; 5] {
    let m = x.iter().copied().fold(f32::MIN, f32::max);
    let s: f32 = x.iter().map(|v| (v - m).exp()).sum();
    let l = m + s.ln();
    [x[0] - l, x[1] - l, x[2] - l, x[3] - l, x[4] - l]
}

/// Most-certain tick (lowest mean entropy over the L steps) among the first `upto` ticks.
fn most_certain_tick(out: &Out, b: usize, l: usize, upto: usize) -> usize {
    let mut best = (f32::MAX, 0);
    for (t, lg) in out.logits.iter().enumerate().take(upto) {
        let row = &lg[b * l * 5..(b + 1) * l * 5];
        let mut h = 0.0;
        for s in 0..l { let lp = log_softmax5(&row[s * 5..s * 5 + 5]); h -= lp.iter().map(|v| v.exp() * v).sum::<f32>(); }
        if h < best.0 { best = (h, t); }
    }
    best.1
}

fn argmax_route(out: &Out, b: usize, t: usize, l: usize) -> Vec<u8> {
    let row = &out.logits[t][b * l * 5..(b + 1) * l * 5];
    (0..l).map(|s| {
        let r = &row[s * 5..s * 5 + 5];
        (0..5).max_by(|&i, &j| r[i].partial_cmp(&r[j]).unwrap()).unwrap() as u8
    }).collect()
}

fn images(mazes: &[&Maze]) -> (Vec<f32>, usize) {
    let s = mazes[0].side();
    let mut v = Vec::with_capacity(mazes.len() * s * s * 3);
    for m in mazes { assert_eq!(m.side(), s); v.extend(m.image(false)); }
    (v, s)
}

fn infer(model: &AttnCtm, store: &ParamStore, c: &Cfg, mazes: &[&Maze], ticks: usize) -> Out {
    let l = c.route_len;
    let parts: Vec<Vec<Vec<f32>>> = mazes.par_chunks(8).map(|ms| {
        let (img, s) = images(ms);
        let mut e = Eager;
        let p = store.lift(&mut e);
        let x = e.constant(Tensor::from_slice(&img, ms.len() * s * s, 3));
        model.forward(&mut e, &p, &x, ms.len(), s, s, ticks, None).into_iter().map(|y| y.data).collect()
    }).collect();
    let mut logits = vec![Vec::with_capacity(mazes.len() * l * 5); ticks];
    for part in parts { for (t, v) in part.into_iter().enumerate() { logits[t].extend(v); } }
    Out { logits }
}

#[derive(Serialize, Deserialize, Clone, Debug, Default)]
struct EvalRes { n: usize, solve: f64, first_move: f64, mean_tick: f64 }

/// Full-solve etc. at several tick budgets from ONE forward of max(budgets)
/// ticks (the forward is causal in ticks, so the first T ticks of a longer
/// run are exactly a T-tick run).
fn evaluate(model: &AttnCtm, store: &ParamStore, c: &Cfg, set: &[Maze], budgets: &[usize]) -> Vec<(usize, EvalRes)> {
    let refs: Vec<&Maze> = set.iter().collect();
    let tmax = *budgets.iter().max().unwrap();
    let out = infer(model, store, c, &refs, tmax);
    let l = c.route_len;
    budgets.iter().map(|&tb| {
        let (mut solved, mut first, mut tick) = (0usize, 0usize, 0.0f64);
        for (b, m) in set.iter().enumerate() {
            let t = most_certain_tick(&out, b, l, tb);
            tick += t as f64;
            let r = argmax_route(&out, b, t, l);
            if verify(m, &r).is_some() { solved += 1; }
            let dg = cell_dist(m, m.goal);
            if r[0] != WAIT {
                if let Some(nx) = m.can_move(m.start, r[0] as usize) { if dg[nx.0 * m.k + nx.1] + 1 == dg[m.start.0 * m.k + m.start.1] { first += 1; } }
            }
        }
        let n = set.len();
        (tb, EvalRes { n, solve: solved as f64 / n as f64, first_move: first as f64 / n as f64, mean_tick: tick / n as f64 })
    }).collect()
}

// ───────────────────────── training ─────────────────────────

/// The paper's dual-tick + curriculum loss over a `ticks`-tick run (see
/// maze_label_fraction.rs `shard_grad`; identical, with the tick count a parameter).
fn shard_grad(model: &AttnCtm, store: &ParamStore, c: &Cfg, mazes: &[&Maze], labels: &[&Vec<u8>], global_batch: usize, nt: usize) -> (Vec<f32>, f32, f32) {
    let (l, nb) = (c.route_len, mazes.len());
    let (img, s) = images(mazes);
    let mut t = Tape::new();
    let leaves = store.lift_tape(&mut t);
    let x = t.constant(Tensor::from_slice(&img, nb * s * s, 3));
    let ys = model.forward(&mut t, &leaves, &x, nb, s, s, nt, None);
    let mut g: Vec<Vec<f32>> = (0..nt).map(|_| vec![0.0f32; nb * l * 5]).collect();
    let (mut loss_sum, mut prefix_sum) = (0.0f32, 0.0f32);
    for b in 0..nb {
        let tgt = labels[b];
        let mut lps: Vec<Vec<[f32; 5]>> = Vec::with_capacity(nt);
        let mut upto = 0usize;
        let mut ent = vec![0.0f32; nt];
        for ti in 0..nt {
            let row = &t.vals[ys[ti].0].data[b * l * 5..(b + 1) * l * 5];
            let lp: Vec<[f32; 5]> = (0..l).map(|st| log_softmax5(&row[st * 5..st * 5 + 5])).collect();
            let mut pre = 0;
            while pre < l {
                let a = (0..5).max_by(|&i, &j| lp[pre][i].partial_cmp(&lp[pre][j]).unwrap()).unwrap();
                if a as u8 != tgt[pre] { break; }
                pre += 1;
            }
            upto = upto.max(pre);
            ent[ti] = lp.iter().map(|p| -p.iter().map(|v| v.exp() * v).sum::<f32>()).sum::<f32>() / l as f32;
            lps.push(lp);
        }
        prefix_sum += upto as f32;
        let horizon = (upto + c.lookahead).min(l);
        let ce: Vec<f32> = lps.iter().map(|lp| (0..horizon).map(|st| -lp[st][tgt[st] as usize]).sum::<f32>() / horizon as f32).collect();
        let t1 = (0..nt).min_by(|&i, &j| ce[i].partial_cmp(&ce[j]).unwrap()).unwrap();
        let t2 = (0..nt).min_by(|&i, &j| ent[i].partial_cmp(&ent[j]).unwrap()).unwrap();
        loss_sum += 0.5 * (ce[t1] + ce[t2]);
        for &ti in &[t1, t2] {
            let w = 0.5 / (horizon as f32 * global_batch as f32);
            for st in 0..horizon {
                let lp = &lps[ti][st];
                for k in 0..5 {
                    let y = if k == tgt[st] as usize { 1.0 } else { 0.0 };
                    g[ti][(b * l + st) * 5 + k] += w * (lp[k].exp() - y);
                }
            }
        }
    }
    let mut root = None;
    for ti in 0..nt {
        let gc = t.constant(Tensor::from_slice(&g[ti], nb, l * 5));
        let pr = t.mul(ys[ti], gc);
        let sm = t.sum(pr);
        root = Some(match root { None => sm, Some(a) => t.add(a, sm) });
    }
    let grads = t.backward(root.unwrap());
    (store.collect_grads(&grads, &leaves), loss_sum, prefix_sum)
}

fn lr_at(c: &Cfg, step: usize) -> f32 {
    if step < c.warmup { return c.lr * (step + 1) as f32 / c.warmup as f32; }
    let p = (step - c.warmup) as f32 / (c.steps - c.warmup).max(1) as f32;
    c.lr * 0.5 * (1.0 + (std::f32::consts::PI * p).cos())
}

fn build(c: &Cfg, seed: u64) -> (AttnCtm, ParamStore) {
    let mut rng = SimpleRng::new(0x1A17 ^ seed.wrapping_mul(0x9E3779B97F4A7C15));
    let mut store = ParamStore::new();
    let m = AttnCtm::build(c.model_cfg(), &mut store, &mut rng);
    (m, store)
}

#[derive(Serialize, Deserialize)]
pub struct Ckpt { cfg: Cfg, seed: u64, step: usize, params: Vec<(String, Vec<f32>)> }

#[derive(Serialize, Deserialize)]
struct RunResult {
    cfg: String, seed: u64, params: usize, steps: usize, wall_s: f64, step_s: f64,
    /// set name → [(tick budget, result)]
    evals: BTreeMap<String, Vec<(usize, EvalRes)>>,
    curve: Vec<(usize, f64, f64)>,
}

fn save_ckpt(c: &Cfg, seed: u64, step: usize, store: &ParamStore, path: &str) {
    let ck = Ckpt { cfg: c.clone(), seed, step, params: store.to_named() };
    let tmp = format!("{path}.tmp");
    std::fs::write(&tmp, serde_json::to_string(&ck).unwrap()).unwrap();
    std::fs::rename(&tmp, path).unwrap();
}

fn run(c: &Cfg, seed: u64, out_dir: &str) {
    let d = data(c);
    let l = c.route_len;
    let labels: BTreeMap<usize, Vec<Vec<u8>>> = d.train.iter().map(|(k, v)| (*k, v.iter().map(|m| bfs_route(m, l)).collect())).collect();
    let (model, mut store) = build(c, seed);
    if !c.init_from.is_empty() {
        let path = c.init_from.replace("{seed}", &seed.to_string());
        let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let named: Vec<(String, Vec<f32>)> = serde_json::from_value(v["params"].clone()).unwrap();
        store.load_named(&named).unwrap();
        eprintln!("warm start from {path}");
    }
    let n = store.len();
    let tag = format!("{}_s{seed}", c.name);
    let mut logf = std::fs::OpenOptions::new().create(true).append(true).open(format!("{out_dir}/{tag}.log")).unwrap();
    let _ = writeln!(logf, "{c:?}\nparams {n}");
    eprintln!("{tag}: params {n}");
    let (mut mo, mut vo) = (vec![0.0f32; n], vec![0.0f32; n]);
    let mut brng = SimpleRng::new(0xBA7C_0000 + seed);
    let probe_names = ["11s", "17s"];
    let probes: Vec<(&str, Vec<Maze>)> = probe_names.iter().filter_map(|nm| d.evals.iter().find(|(n2, _)| n2 == nm).map(|(_, s)| (*nm, s[..256.min(s.len())].to_vec()))).collect();
    let mut curve = Vec::new();
    let shards = get(&BTreeMap::new(), "SHARDS", 4usize);
    let every: usize = get(&BTreeMap::new(), "LOG_EVERY", 5000usize);
    let t0 = Instant::now();
    let mut train_s = 0.0f64;
    let (mut acc_loss, mut acc_pre, mut acc_n, mut acc_t) = (0.0f32, 0.0f32, 0usize, 0usize);
    let ks: Vec<usize> = c.train_ks.clone();
    for step in 0..c.steps {
        let ts = Instant::now();
        let k = ks[brng.below(ks.len())];
        let nt = c.ticks_min + brng.below(c.ticks_max - c.ticks_min + 1);
        let pool = &d.train[&k];
        let batch: Vec<(Maze, Vec<u8>)> = (0..c.batch).map(|_| {
            let i = brng.below(pool.len());
            dihedral(&pool[i], &labels[&k][i], brng.below(8))
        }).collect();
        let per = c.batch.div_ceil(shards);
        let parts: Vec<(Vec<f32>, f32, f32)> = batch.par_chunks(per).map(|ch| {
            let ms: Vec<&Maze> = ch.iter().map(|(m, _)| m).collect();
            let ls: Vec<&Vec<u8>> = ch.iter().map(|(_, r)| r).collect();
            shard_grad(&model, &store, c, &ms, &ls, c.batch, nt)
        }).collect();
        let mut g = vec![0.0f32; n];
        for (pg, ls, ps) in &parts {
            for (a, b) in g.iter_mut().zip(pg) { *a += b; }
            acc_loss += ls; acc_pre += ps;
        }
        acc_n += c.batch; acc_t += nt;
        let norm = g.iter().map(|x| x * x).sum::<f32>().sqrt();
        let scale = if norm > c.clip { c.clip / norm } else { 1.0 };
        let (c1, c2) = adam_bias_correction(0.9, 0.999, (step + 1) as u32);
        adamw_update(&mut store.data, &g, &mut mo, &mut vo, lr_at(c, step), 0.9, 0.999, 1e-8, 0.0, c1, c2, scale);
        train_s += ts.elapsed().as_secs_f64();
        if (step + 1) % every == 0 || step + 1 == c.steps {
            let mut line = format!("step {} loss {:.4} prefix {:.2} ticks {:.1} gnorm {:.3} lr {:.2e} |", step + 1, acc_loss / acc_n as f32, acc_pre / acc_n as f32, acc_t as f32 / (acc_n / c.batch) as f32, norm, lr_at(c, step));
            let mut pv = [0.0f64; 2];
            for (i, (nm, ps)) in probes.iter().enumerate() {
                let r = evaluate(&model, &store, c, ps, &[c.primary_ticks]);
                pv[i] = r[0].1.solve;
                line += &format!(" {nm} {:.3}/{:.3}", r[0].1.solve, r[0].1.first_move);
            }
            curve.push((step + 1, pv[0], pv[1]));
            line += &format!(" | {:.0}s ({:.4}s/step train)", t0.elapsed().as_secs_f64(), train_s / (step + 1) as f64);
            eprintln!("{tag} {line}");
            let _ = writeln!(logf, "{line}");
            acc_loss = 0.0; acc_pre = 0.0; acc_n = 0; acc_t = 0;
            if (step + 1) % (every * 5) == 0 { save_ckpt(c, seed, step + 1, &store, &format!("{out_dir}/{tag}.ckpt.json")); }
        }
    }
    let wall = t0.elapsed().as_secs_f64();
    let mut evals = BTreeMap::new();
    for (nm, set) in &d.evals {
        let r = evaluate(&model, &store, c, set, &c.eval_ticks);
        let _ = writeln!(logf, "FINAL {nm}: {}", r.iter().map(|(t, e)| format!("T{t} {:.3}/{:.3}", e.solve, e.first_move)).collect::<Vec<_>>().join("  "));
        eprintln!("{tag} FINAL {nm}: {}", r.iter().map(|(t, e)| format!("T{t} {:.3}", e.solve)).collect::<Vec<_>>().join("  "));
        evals.insert(nm.clone(), r);
    }
    save_ckpt(c, seed, c.steps, &store, &format!("{out_dir}/{tag}.ckpt.json"));
    let res = RunResult { cfg: c.name.clone(), seed, params: n, steps: c.steps, wall_s: wall, step_s: train_s / c.steps as f64, evals, curve };
    std::fs::write(format!("{out_dir}/{tag}.json"), serde_json::to_string_pretty(&res).unwrap()).unwrap();
}

// ───────────────────────── B: self-improvement from a trained model ─────────────────────────

const PREREG_SELFIMPROVE: &str = r#"
PRE-REGISTRATION B — self-improvement from a trained model (2026-10-10, before any B run)
Question: starting from a trained maze CTM, does expert iteration with ONLY the
maze verifier (no BFS/solver labels at all) raise held-out full-solve on board
sizes it was not trained on? Decides whether an in-browser "learns from its
own successes" demo is worth building.
Starts: the 3 SUP-100 checkpoints (v1 s0..s2, labelled v1, if v2 ones are not
ready; each start keeps its own seed).
Sizes: 13×13 (k=6) and 17×17 (k=8). Held-out: the "13s"/"17s" eval sets of
maze_scale (1,000 mazes, distance [4,16]; 17s = the v1 17×17 set).
Unlabelled pool: 4,000 mazes of that size, distance [4,16], disjoint from the
held-out set by grid hash. No BFS is ever run on the pool.
Loop: before optimizer step 0 and every 50 steps, decode the next 400 pool
mazes (rotating): argmax route at the most-certain tick + 4 routes sampled at
temperature 1.0 from that tick; a route that reaches the goal without a wall
hit becomes the maze's label (truncated at the goal), replacing an older
label only if shorter. Optimizer steps: batch 16 drawn uniformly from the
labelled pool, random dihedral transform, the paper's dual-tick + curriculum
loss at the checkpoint's tick count, AdamW lr 1e-4 constant, clip 1.0, fresh
optimizer state. (If the pool has no label yet, decode again without
counting a step.)
Report: held-out full-solve (most-certain-tick route, no fallback) at steps
0, 250, 500, 1000, 2000; mean ± std over the 3 starts.
Rule (per size): SELF-IMPROVES if solve@1000 − solve@0 > 10 points AND > 2×
the std (across starts) of that difference; DEGRADES if the mirror holds;
otherwise FLAT. Also recorded: native train-step and decode wall time at 1
and 4 threads.
"#;

#[derive(Serialize, Deserialize)]
struct SelfImpResult { ckpt: String, k: usize, curve: Vec<(usize, EvalRes, usize)>, wall_s: f64, train_step_s: f64, decode_s_per_maze: f64 }

fn self_improve(c: &Cfg, ckpt: &str, k: usize, out: &str) {
    let d = data(c);
    let set_name = format!("{}s", 2 * k + 1);
    let held = d.evals.iter().find(|(n, _)| *n == set_name).expect("held-out set").1.clone();
    let hh: HashSet<u64> = held.iter().map(|m| m.grid_hash()).collect();
    let pool = gen_set(4000, k, 4, 16, 0x5E1F_0000 + k as u64, &hh);
    let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(ckpt).unwrap()).unwrap();
    let seed = v["seed"].as_u64().unwrap_or(0);
    let (model, mut store) = build(c, seed);
    let named: Vec<(String, Vec<f32>)> = serde_json::from_value(v["params"].clone()).unwrap();
    store.load_named(&named).unwrap();
    let l = c.route_len;
    let nt = c.primary_ticks;
    let n = store.len();
    let (mut mo, mut vo) = (vec![0.0f32; n], vec![0.0f32; n]);
    let mut labels: Vec<Option<Vec<u8>>> = vec![None; pool.len()];
    let mut rng = SimpleRng::new(0x5E1F_5EED ^ seed ^ (k as u64) << 32);
    let mut cursor = 0usize;
    let marks = [0usize, 250, 500, 1000, 2000];
    let mut curve = Vec::new();
    let (mut train_s, mut dec_s, mut dec_n) = (0.0f64, 0.0f64, 0usize);
    let t0 = Instant::now();
    let mut step = 0usize;
    let decode = |store: &ParamStore, labels: &mut Vec<Option<Vec<u8>>>, cursor: &mut usize, rng: &mut SimpleRng| -> (f64, usize) {
        let idx: Vec<usize> = (0..400).map(|j| (*cursor + j) % pool.len()).collect();
        *cursor = (*cursor + 400) % pool.len();
        let refs: Vec<&Maze> = idx.iter().map(|&i| &pool[i]).collect();
        let td = Instant::now();
        let o = infer(&model, store, c, &refs, nt);
        for (b, &i) in idx.iter().enumerate() {
            let t = most_certain_tick(&o, b, l, nt);
            let row = &o.logits[t][b * l * 5..(b + 1) * l * 5];
            let mut cands = vec![argmax_route(&o, b, t, l)];
            for _ in 0..4 {
                cands.push((0..l).map(|st| {
                    let r = &row[st * 5..st * 5 + 5];
                    let m = r.iter().copied().fold(f32::MIN, f32::max);
                    let p: Vec<f32> = r.iter().map(|x| (x - m).exp()).collect();
                    let mut u = rng.next_f32() * p.iter().sum::<f32>();
                    for (j, pj) in p.iter().enumerate() { if u < *pj { return j as u8; } u -= pj; }
                    WAIT
                }).collect());
            }
            if let Some((used, r)) = cands.iter().filter_map(|r| verify(&pool[i], r).map(|u| (u, r))).min_by_key(|x| x.0) {
                let better = labels[i].as_ref().map_or(true, |old| used < old.iter().position(|&m| m == WAIT).unwrap_or(l));
                if better { labels[i] = Some(as_label(r, used)); }
            }
        }
        (td.elapsed().as_secs_f64(), idx.len())
    };
    loop {
        if marks.contains(&step) && curve.last().map_or(true, |x: &(usize, EvalRes, usize)| x.0 != step) {
            let r = evaluate(&model, &store, c, &held, &[nt]).remove(0).1;
            let nl = labels.iter().filter(|x| x.is_some()).count();
            eprintln!("selfimp k{k} {ckpt}: step {step} solve {:.3} first {:.3} labels {nl}", r.solve, r.first_move);
            curve.push((step, r, nl));
            if step == 2000 { break; }
        }
        if step % 50 == 0 || labels.iter().all(|x| x.is_none()) {
            let (s, m) = decode(&store, &mut labels, &mut cursor, &mut rng);
            dec_s += s; dec_n += m;
            if labels.iter().all(|x| x.is_none()) { continue; }
        }
        let ts = Instant::now();
        let have: Vec<usize> = (0..pool.len()).filter(|&i| labels[i].is_some()).collect();
        let batch: Vec<(Maze, Vec<u8>)> = (0..16).map(|_| { let i = have[rng.below(have.len())]; dihedral(&pool[i], labels[i].as_ref().unwrap(), rng.below(8)) }).collect();
        let parts: Vec<(Vec<f32>, f32, f32)> = batch.par_chunks(4).map(|ch| {
            let ms: Vec<&Maze> = ch.iter().map(|(m, _)| m).collect();
            let ls: Vec<&Vec<u8>> = ch.iter().map(|(_, r)| r).collect();
            shard_grad(&model, &store, c, &ms, &ls, 16, nt)
        }).collect();
        let mut g = vec![0.0f32; n];
        for (pg, _, _) in &parts { for (a, b) in g.iter_mut().zip(pg) { *a += b; } }
        let norm = g.iter().map(|x| x * x).sum::<f32>().sqrt();
        let scale = if norm > 1.0 { 1.0 / norm } else { 1.0 };
        let (c1, c2) = adam_bias_correction(0.9, 0.999, (step + 1) as u32);
        adamw_update(&mut store.data, &g, &mut mo, &mut vo, 1e-4, 0.9, 0.999, 1e-8, 0.0, c1, c2, scale);
        train_s += ts.elapsed().as_secs_f64();
        step += 1;
    }
    let res = SelfImpResult { ckpt: ckpt.into(), k, curve, wall_s: t0.elapsed().as_secs_f64(), train_step_s: train_s / 2000.0, decode_s_per_maze: dec_s / dec_n.max(1) as f64 };
    let base = std::path::Path::new(ckpt).file_name().unwrap().to_str().unwrap().replace(".ckpt.json", "");
    std::fs::write(format!("{out}/selfimp_{base}_k{k}.json"), serde_json::to_string_pretty(&res).unwrap()).unwrap();
}

fn selfimp_report(dir: &str) {
    let rs: Vec<SelfImpResult> = std::fs::read_dir(dir).unwrap().filter_map(|e| {
        let p = e.ok()?.path();
        let nm = p.file_name()?.to_str()?.to_string();
        if nm.starts_with("selfimp_") && nm.ends_with(".json") { serde_json::from_str(&std::fs::read_to_string(&p).ok()?).ok() } else { None }
    }).collect();
    let stat = |v: &[f64]| { let m = v.iter().sum::<f64>() / v.len() as f64; let s = if v.len() > 1 { (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (v.len() - 1) as f64).sqrt() } else { 0.0 }; (m, s) };
    for k in [6usize, 8] {
        let v: Vec<&SelfImpResult> = rs.iter().filter(|r| r.k == k).collect();
        if v.is_empty() { continue; }
        println!("\n### {0}x{0} ({1} starts)\n| step | full-solve % | first-move % | self-labels |\n|---|---|---|---|", 2 * k + 1, v.len());
        for i in 0..v[0].curve.len() {
            let (m, s) = stat(&v.iter().map(|r| 100.0 * r.curve[i].1.solve).collect::<Vec<_>>());
            let (fm, fs) = stat(&v.iter().map(|r| 100.0 * r.curve[i].1.first_move).collect::<Vec<_>>());
            let nl = v.iter().map(|r| r.curve[i].2.to_string()).collect::<Vec<_>>().join("/");
            println!("| {} | {m:.1} ± {s:.1} | {fm:.1} ± {fs:.1} | {nl} |", v[0].curve[i].0);
        }
        let i1000 = v[0].curve.iter().position(|x| x.0 == 1000).unwrap();
        let diffs: Vec<f64> = v.iter().map(|r| 100.0 * (r.curve[i1000].1.solve - r.curve[0].1.solve)).collect();
        let (dm, ds) = stat(&diffs);
        let verdict = if dm > 10.0 && dm > 2.0 * ds { "SELF-IMPROVES" } else if -dm > 10.0 && -dm > 2.0 * ds { "DEGRADES" } else { "FLAT" };
        println!("solve@1000 − solve@0 = {dm:.1} ± {ds:.1} → {verdict}; train step {:.4}s, decode {:.4}s/maze (4 threads)",
            v.iter().map(|r| r.train_step_s).sum::<f64>() / v.len() as f64, v.iter().map(|r| r.decode_s_per_maze).sum::<f64>() / v.len() as f64);
    }
}

// ───────────────────────── report / timing / attention ─────────────────────────

fn report(dir: &str) {
    let mut rs: Vec<RunResult> = std::fs::read_dir(dir).unwrap().filter_map(|e| {
        let p = e.ok()?.path();
        let name = p.file_name()?.to_str()?.to_string();
        if name.ends_with(".json") && !name.ends_with(".ckpt.json") && !name.contains("attn") { serde_json::from_str(&std::fs::read_to_string(&p).ok()?).ok() } else { None }
    }).collect();
    rs.sort_by(|a, b| (a.cfg.clone(), a.seed).cmp(&(b.cfg.clone(), b.seed)));
    let cfgs: Vec<String> = { let mut v: Vec<String> = rs.iter().map(|r| r.cfg.clone()).collect(); v.dedup(); v };
    let stat = |v: &[f64]| { let m = v.iter().sum::<f64>() / v.len() as f64; let s = if v.len() > 1 { (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (v.len() - 1) as f64).sqrt() } else { 0.0 }; (m, s) };
    for cf in cfgs {
        let v: Vec<&RunResult> = rs.iter().filter(|r| r.cfg == cf).collect();
        let primary = PREREGS.iter().find(|(n, _, _)| *n == cf).map(|_| ()).is_some();
        println!("\n### {cf} ({} seeds, {} params, {:.3} s/step){}", v.len(), v[0].params, v[0].step_s, if primary { "" } else { " [not pre-registered: pilot]" });
        println!("| set | ticks | full-solve % | first-move % | per seed |\n|---|---|---|---|---|");
        for (set, rows) in &v[0].evals {
            for (i, (tb, _)) in rows.iter().enumerate() {
                let sv: Vec<f64> = v.iter().map(|r| 100.0 * r.evals[set][i].1.solve).collect();
                let fv: Vec<f64> = v.iter().map(|r| 100.0 * r.evals[set][i].1.first_move).collect();
                let (m, s) = stat(&sv); let (fm, fs) = stat(&fv);
                println!("| {set} | {tb} | {m:.1} ± {s:.1} | {fm:.1} ± {fs:.1} | {} |", sv.iter().map(|x| format!("{x:.1}")).collect::<Vec<_>>().join(", "));
            }
        }
    }
}

fn steptime(c: &Cfg) {
    let d = data(c);
    let l = c.route_len;
    let (model, store) = build(c, 0);
    let reps = get(&BTreeMap::new(), "REPS", 10usize);
    for &k in &c.train_ks {
        let pool = &d.train[&k];
        let labels: Vec<Vec<u8>> = pool.iter().take(c.batch).map(|m| bfs_route(m, l)).collect();
        let ms: Vec<&Maze> = pool.iter().take(c.batch).collect();
        let ls: Vec<&Vec<u8>> = labels.iter().collect();
        let per = c.batch.div_ceil(rayon::current_num_threads().max(1));
        let t0 = Instant::now();
        for _ in 0..reps {
            let _: Vec<_> = ms.par_chunks(per).zip(ls.par_chunks(per)).map(|(a, b)| shard_grad(&model, &store, c, a, b, c.batch, c.ticks_max)).collect();
        }
        let st = t0.elapsed().as_secs_f64() / reps as f64;
        let t1 = Instant::now();
        let _ = infer(&model, &store, c, &ms, c.ticks_max);
        let inf = t1.elapsed().as_secs_f64() / ms.len() as f64;
        println!("threads {} size {}x{} ticks {}: train step (batch {}) {:.4}s, inference {:.4}s/maze",
            rayon::current_num_threads(), 2 * k + 1, 2 * k + 1, c.ticks_max, c.batch, st, inf);
    }
}

/// Per-tick cross-attention for `n` mazes of eval set `set`.
fn export_attn(ckpt: &str, out: &str, set: &str, n: usize) {
    let ck: Ckpt = serde_json::from_str(&std::fs::read_to_string(ckpt).unwrap()).unwrap();
    let c = ck.cfg;
    let (model, mut store) = build(&c, ck.seed);
    store.load_named(&ck.params).unwrap();
    let mut c2 = c.clone(); c2.n_test = c.n_test.max(n);
    let d = data(&c2);
    let mazes = &d.evals.iter().find(|(nm, _)| nm == set).expect("eval set name").1;
    let l = c.route_len;
    let mut recs = Vec::new();
    for m in mazes.iter().take(n) {
        let s = m.side();
        let mut e = Eager;
        let p = store.lift(&mut e);
        let x = e.constant(Tensor::from_slice(&m.image(false), s * s, 3));
        let mut tr = Vec::new();
        let ys = model.forward(&mut e, &p, &x, 1, s, s, c.primary_ticks, Some(&mut tr));
        let o = Out { logits: ys.into_iter().map(|y| y.data).collect() };
        let t = most_certain_tick(&o, 0, l, c.primary_ticks);
        let route = argmax_route(&o, 0, t, l);
        let att: Vec<Vec<Vec<f32>>> = tr.iter().map(|a| (0..c.heads).map(|h| a.data[h * s * s..(h + 1) * s * s].to_vec()).collect()).collect();
        recs.push(serde_json::json!({
            "side": s, "open": m.open, "start": [m.start.0, m.start.1], "goal": [m.goal.0, m.goal.1],
            "route": route, "solved": verify(m, &route).is_some(), "most_certain_tick": t, "attention": att,
        }));
    }
    std::fs::write(out, serde_json::to_string(&recs).unwrap()).unwrap();
    eprintln!("wrote {} mazes ({set}) attention ({} ticks × {} heads) to {out}", recs.len(), c.primary_ticks, c.heads);
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let c = Cfg::load();
    let arg = |k: &str| a.iter().position(|x| x == k).map(|i| a[i + 1].clone());
    match a.get(1).map(|s| s.as_str()) {
        Some("run") => {
            let out = arg("--out").unwrap_or("runs".into());
            std::fs::create_dir_all(&out).unwrap();
            let seed: u64 = arg("--seed").expect("--seed").parse().unwrap();
            let pre = PREREGS.iter().find(|(n, _, _)| *n == c.name);
            if pre.is_none() && std::env::var("PILOT").is_err() {
                panic!("CFG={} has no pre-registration entry; set PILOT=1 for a pilot", c.name);
            }
            let text = pre.map(|p| p.2).unwrap_or("PILOT (not pre-registered)");
            std::fs::write(format!("{out}/PREREG_{}.txt", c.name), format!("{text}\n\n{c:#?}\n")).unwrap();
            run(&c, seed, &out)
        }
        Some("report") => report(a.get(2).expect("dir")),
        Some("selfimprove") => {
            let out = arg("--out").unwrap_or("runs".into());
            std::fs::create_dir_all(&out).unwrap();
            std::fs::write(format!("{out}/PREREG_selfimprove.txt"), PREREG_SELFIMPROVE).unwrap();
            self_improve(&c, &arg("--ckpt").expect("--ckpt"), arg("--k").expect("--k").parse().unwrap(), &out)
        }
        Some("selfimp-report") => selfimp_report(a.get(2).expect("dir")),
        Some("steptime") => steptime(&c),
        Some("attn") => export_attn(a.get(2).expect("ckpt"), a.get(3).expect("out"), a.get(4).map(|s| s.as_str()).unwrap_or("11s"), a.get(5).and_then(|x| x.parse().ok()).unwrap_or(8)),
        _ => eprintln!("usage: maze_scale run --seed S --out DIR | report DIR | steptime | attn CKPT OUT.json [SET] [N]"),
    }
}
