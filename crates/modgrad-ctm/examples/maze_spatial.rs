//! Maze CTM with a SPATIAL readout (cmm::ConvCtm): the Ctm block runs on the
//! pixel lattice and every pixel outputs on-path / off-path from its own
//! synchronisation. Lever 6 of the "decent maze" push: is the fixed-length
//! route squeezed through one global sync vector the bottleneck?
//!
//!   cargo build --release -p modgrad-ctm --example maze_spatial
//!   CFG=<name> RAYON_NUM_THREADS=4 target/release/examples/maze_spatial run --seed S --out DIR
//!   target/release/examples/maze_spatial report DIR
//!   target/release/examples/maze_spatial trace CKPT OUT.json SET [N] [TICKS]
//!
//! Configurations are pre-registered in `PREREGS` before their 3-seed runs;
//! `run` refuses an unregistered CFG unless PILOT=1.
//!
//! Metrics on held-out mazes (prediction at the most-certain tick within the
//! tick budget; no solver, no fallback):
//!   - mask exact: the thresholded (p > 0.5) path mask equals the BFS path
//!     mask on every pixel (the DeepThinking comparator's metric);
//!   - walk solve: the route obtained by walking the predicted mask from the
//!     start (each move to the unvisited neighbouring cell whose gap and cell
//!     pixels have the highest min-probability > 0.5; stop when none) reaches
//!     the goal without a wall hit under the maze verifier. The walk reads only
//!     the model's mask, never the walls; a wrong mask fails verification.

use std::collections::{BTreeMap, HashSet};
use std::io::Write as _;
use std::time::Instant;

use modgrad_autograd::{Eager, Ops, Tape, Tensor};
use modgrad_compute::neuron::SimpleRng;
use modgrad_ctm::cmm::{ConvCtm, ConvCtmConfig, CtmCoreConfig, ParamStore};
use modgrad_ctm::maze::*;
use modgrad_traits::optim::{adam_bias_correction, adamw_update};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// (name, preset "KEY=VAL ...", pre-registration text)
const PREREGS: &[(&str, &str, &str)] = &[
    ("S2_spatial_11", "TRAIN_KS=5 TICKS_MIN=20 TICKS_MAX=40 EVAL_TICKS=40,80,160 STEPS=4000 LR=1e-3 WARMUP=200 BATCH=16 D=32 M_S=4 NLM_HIDDEN=4 N_SYNC=32 BACKBONE=32,32 Z_CONV=32", r#"
PRE-REGISTRATION S2 (2026-10-10, written after pilot S1, before any S2 run)
Question: with a spatial readout, does the CTM reach a decent maze level?
Model: cmm::ConvCtm — the unchanged Ctm block on the pixel lattice: d=32
neurons per pixel (shared weights), M_S=4, NLM hidden 4, 32 sync pairs, input
per tick = 2-layer 3×3 conv backbone features (32 ch, re-injected every
tick) + 3×3 conv (32 ch) of the previous tick's state; per-pixel on/off-path
logits from each pixel's sync. ≈27.5k params.
Training: ONLY the v1 pool (10,000 11×11 mazes, distance 4–16, seed
0x7EA1_0001) with random dihedral transforms — the same data as the DT
comparator. Target = BFS path mask. Loss: per-pixel CE, the paper's dual-tick
selection (min-CE tick + most-certain tick, averaged) per sample. Random tick
count per batch uniform in [20,40]. 4,000 AdamW steps × batch 16, lr 1e-3,
200 warmup, cosine, clip 1.0. Seeds 0,1,2 (seed 0 repeats pilot S1's config).
Eval (final checkpoint, prediction at the most-certain tick within the
budget, no solver/fallback): the exact v1 sets 11s (1,000, train-disjoint)
and 17s (1,000, distance 4–16); also 13s/15s/21s (distance 4–16), 17a (1,000)
and 25a/33a (300 each) any distance ≥ 4. Budgets: 40, 80, 160, 2·side, 4·side.
Metrics: PRIMARY walk-solve (route walked from the start on the model's mask
only, then verified by the maze rules); SECONDARY mask-exact.
DECISION (same as the DT comparator): DECENT if mean walk-solve at 4·side
ticks is ≥ 90% at 11×11 and ≥ 70% at 17×17 (v1 sets). Report 25a/33a at 2·side
and 4·side, the solve-vs-ticks curve, and where it beats or trails DT
(DT 3-seed exact-mask at 4·side: 11 100.0, 17s 99.7, 17a 93.6, 25a 66.6, 33a 37.2).
"#),
];

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Cfg {
    name: String,
    train_ks: Vec<usize>,
    /// Training endpoint distance range [d_min, d_max] for sizes other than
    /// 11×11 (11×11 uses the v1 pool, [4,16]).
    d_min: usize,
    d_max: usize,
    ticks_min: usize,
    ticks_max: usize,
    eval_ticks: Vec<usize>,
    n_train_per_size: usize,
    n_test: usize,
    batch: usize,
    steps: usize,
    lr: f32,
    warmup: usize,
    clip: f32,
    backbone: Vec<usize>,
    z_conv: usize,
    d: usize,
    m_s: usize,
    nlm_hidden: usize,
    n_sync: usize,
}

fn preset_map() -> BTreeMap<String, String> {
    let name = std::env::var("CFG").unwrap_or_default();
    let mut m = BTreeMap::new();
    if let Some((_, p, _)) = PREREGS.iter().find(|(n, _, _)| *n == name) {
        for kv in p.split_whitespace() { let (k, v) = kv.split_once('=').unwrap(); m.insert(k.into(), v.into()); }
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
        let ticks_max = get(&pm, "TICKS_MAX", 40);
        Cfg {
            name: std::env::var("CFG").unwrap_or_else(|_| "pilot".into()),
            train_ks: list(&pm, "TRAIN_KS", "5"),
            d_min: get(&pm, "D_MIN", 4),
            d_max: get(&pm, "D_MAX", 16),
            ticks_min: get(&pm, "TICKS_MIN", ticks_max),
            ticks_max,
            eval_ticks: list(&pm, "EVAL_TICKS", "40,80"),
            n_train_per_size: get(&pm, "N_TRAIN", 10_000),
            n_test: get(&pm, "N_TEST", 1000),
            batch: get(&pm, "BATCH", 16),
            steps: get(&pm, "STEPS", 10_000),
            lr: get(&pm, "LR", 1e-3),
            warmup: get(&pm, "WARMUP", 200),
            clip: get(&pm, "CLIP", 1.0),
            backbone: list(&pm, "BACKBONE", "32,32"),
            z_conv: get(&pm, "Z_CONV", 32),
            d: get(&pm, "D", 32),
            m_s: get(&pm, "M_S", 4),
            nlm_hidden: get(&pm, "NLM_HIDDEN", 4),
            n_sync: get(&pm, "N_SYNC", 32),
        }
    }
    fn model_cfg(&self) -> ConvCtmConfig {
        let c = *self.backbone.last().unwrap();
        ConvCtmConfig { c_tick: 0,
            c_in: 3, backbone: self.backbone.clone(), z_conv: self.z_conv,
            core: CtmCoreConfig { d_in: c + self.z_conv, d: self.d, m_s: self.m_s, nlm_hidden: self.nlm_hidden, n_sync: self.n_sync, out_dims: 2, syn_depth: 1 },
        }
    }
}

// ───────────────────────── data ─────────────────────────

/// Eval sets. "11s"/"17s" are EXACTLY the v1 sets (the target's, shared with
/// the DT comparator); "13s"/"15s"/"21s" are maze_scale's; "Na" = any distance
/// ≥ 4 at N×N (new seeds).
fn eval_specs() -> Vec<(String, usize, usize, u64)> {
    let mut v = vec![("11s".to_string(), 5, 16, 0x7E57_0002u64), ("17s".to_string(), 8, 16, 0x00D0_0003)];
    for (i, &k) in [6usize, 7, 10].iter().enumerate() { v.push((format!("{}s", 2 * k + 1), k, 16, 0xE7A1_5E70 + i as u64)); }
    for (i, &k) in [8usize, 12, 16, 20, 24].iter().enumerate() { v.push((format!("{}a", 2 * k + 1), k, 100_000, 0xA11D_0000 + i as u64)); }
    v
}

struct Data { train: BTreeMap<usize, Vec<Maze>>, evals: Vec<(String, Vec<Maze>)> }

fn data(c: &Cfg) -> Data {
    let t0 = Instant::now();
    let v1 = gen_set(10_000, 5, 4, 16, 0x7EA1_0001, &HashSet::new());
    let mut ex: BTreeMap<usize, HashSet<u64>> = BTreeMap::new();
    ex.insert(5, v1.iter().map(|m| m.grid_hash()).collect());
    let mut evals = Vec::new();
    for (name, k, dmax, seed) in eval_specs() {
        let excl = if name == "17s" { HashSet::new() } else { ex.get(&k).cloned().unwrap_or_default() };
        let n = if k >= 12 { c.n_test.min(300) } else { c.n_test };
        let set = gen_set(n, k, 4, dmax, seed, &excl);
        ex.entry(k).or_default().extend(set.iter().map(|m| m.grid_hash()));
        evals.push((name, set));
    }
    let mut train = BTreeMap::new();
    for &k in &c.train_ks {
        let set = if k == 5 { v1.clone() } else {
            let ev = ex.get(&k).cloned().unwrap_or_default();
            gen_set(c.n_train_per_size, k, c.d_min, c.d_max, 0x7EA1_5CA1 + k as u64, &ev)
        };
        let h: HashSet<u64> = set.iter().map(|m| m.grid_hash()).collect();
        for (nm, es) in &evals { if es[0].k == k { assert!(es.iter().all(|m| !h.contains(&m.grid_hash())), "train {k} overlaps {nm}"); } }
        train.insert(k, set);
    }
    eprintln!("data: train sizes {:?}, eval {:?}; distinct + disjoint asserted, {:.1}s",
        c.train_ks.iter().map(|k| 2 * k + 1).collect::<Vec<_>>(), evals.iter().map(|(n, s)| format!("{n}({})", s.len())).collect::<Vec<_>>(), t0.elapsed().as_secs_f32());
    Data { train, evals }
}

/// BFS path mask over pixels (start/goal cells, gaps and cells on the path).
fn path_mask(m: &Maze) -> Vec<u8> {
    let s = m.side();
    let mut mask = vec![0u8; s * s];
    let mut c = m.start;
    mask[(2 * c.0 + 1) * s + 2 * c.1 + 1] = 1;
    let route = bfs_route(m, 100_000);
    for &mv in route.iter().take_while(|&&x| x != WAIT) {
        let (gy, gx) = ((2 * c.0 + 1) as i64 + DY[mv as usize], (2 * c.1 + 1) as i64 + DX[mv as usize]);
        mask[gy as usize * s + gx as usize] = 1;
        c = m.can_move(c, mv as usize).unwrap();
        mask[(2 * c.0 + 1) * s + 2 * c.1 + 1] = 1;
    }
    mask
}

/// Walk the predicted mask from the start (reads only `p`, not the walls).
fn walk(m: &Maze, p: &[f32]) -> Vec<u8> {
    let (s, k) = (m.side(), m.k);
    let mut c = m.start;
    let mut seen = vec![false; k * k];
    seen[c.0 * k + c.1] = true;
    let mut r = Vec::new();
    while c != m.goal && r.len() < k * k {
        let mut best: Option<(f32, usize, (usize, usize))> = None;
        for mv in 0..4 {
            let (ny, nx) = (c.0 as i64 + DY[mv], c.1 as i64 + DX[mv]);
            if ny < 0 || nx < 0 || ny >= k as i64 || nx >= k as i64 || seen[ny as usize * k + nx as usize] { continue; }
            let gp = p[((2 * c.0 + 1) as i64 + DY[mv]) as usize * s + ((2 * c.1 + 1) as i64 + DX[mv]) as usize];
            let cp = p[(2 * ny as usize + 1) * s + 2 * nx as usize + 1];
            let q = gp.min(cp);
            if q > 0.5 && best.map_or(true, |b| q > b.0) { best = Some((q, mv, (ny as usize, nx as usize))); }
        }
        match best { None => break, Some((_, mv, n)) => { r.push(mv as u8); seen[n.0 * k + n.1] = true; c = n; } }
    }
    r.push(WAIT);
    r
}

// ───────────────────────── model I/O ─────────────────────────

fn images(mazes: &[&Maze]) -> (Vec<f32>, usize) {
    let s = mazes[0].side();
    let mut v = Vec::with_capacity(mazes.len() * s * s * 3);
    for m in mazes { assert_eq!(m.side(), s); v.extend(m.image(false)); }
    (v, s)
}

/// p(on-path) per tick per pixel: `[tick][maze][pixel]`.
fn infer(model: &ConvCtm, store: &ParamStore, mazes: &[&Maze], ticks: usize) -> Vec<Vec<Vec<f32>>> {
    let s = mazes[0].side();
    let parts: Vec<Vec<Vec<Vec<f32>>>> = mazes.par_chunks(4).map(|ms| {
        let (img, _) = images(ms);
        let mut e = Eager;
        let p = store.lift(&mut e);
        let x = e.constant(Tensor::from_slice(&img, ms.len() * s * s, 3));
        let ys = model.forward(&mut e, &p, &x, ms.len(), s, s, ticks, None);
        (0..ms.len()).map(|b| ys.iter().map(|y| (0..s * s).map(|i| { let r = &y.data[(b * s * s + i) * 2..(b * s * s + i) * 2 + 2]; 1.0 / (1.0 + (r[0] - r[1]).exp()) }).collect()).collect()).collect()
    }).collect();
    let per_maze: Vec<Vec<Vec<f32>>> = parts.into_iter().flatten().collect();
    (0..ticks).map(|t| per_maze.iter().map(|m| m[t].clone()).collect()).collect()
}

fn entropy(p: &[f32]) -> f32 {
    p.iter().map(|&q| { let q = q.clamp(1e-7, 1.0 - 1e-7); -(q * q.ln() + (1.0 - q) * (1.0 - q).ln()) }).sum::<f32>() / p.len() as f32
}

#[derive(Serialize, Deserialize, Clone, Debug, Default)]
struct EvalRes { n: usize, solve: f64, exact: f64, mean_tick: f64 }

fn evaluate(model: &ConvCtm, store: &ParamStore, set: &[Maze], budgets: &[usize]) -> Vec<(usize, EvalRes)> {
    let refs: Vec<&Maze> = set.iter().collect();
    let tmax = *budgets.iter().max().unwrap();
    // Chunk to bound memory on big boards.
    let mut probs: Vec<Vec<Vec<f32>>> = vec![Vec::new(); tmax];
    for ch in refs.chunks(64) { let p = infer(model, store, ch, tmax); for t in 0..tmax { probs[t].extend(p[t].iter().cloned()); } }
    let masks: Vec<Vec<u8>> = set.iter().map(path_mask).collect();
    budgets.iter().map(|&tb| {
        let (mut solve, mut exact, mut tick) = (0usize, 0usize, 0.0f64);
        for (b, m) in set.iter().enumerate() {
            let t = (0..tb).min_by(|&i, &j| entropy(&probs[i][b]).partial_cmp(&entropy(&probs[j][b])).unwrap()).unwrap();
            tick += t as f64;
            let p = &probs[t][b];
            if verify(m, &walk(m, p)).is_some() { solve += 1; }
            if p.iter().zip(&masks[b]).all(|(q, &y)| (*q > 0.5) == (y == 1)) { exact += 1; }
        }
        let n = set.len();
        (tb, EvalRes { n, solve: solve as f64 / n as f64, exact: exact as f64 / n as f64, mean_tick: tick / n as f64 })
    }).collect()
}

// ───────────────────────── training ─────────────────────────

/// Per sample: per-tick mean pixel CE; the paper's dual-tick selection
/// (min-CE tick + most-certain tick); gradient via the surrogate Σ_t
/// sum(logits_t ⊙ G_t).
/// The dual-tick loss and its gradient w.r.t. every tick's logits, from the
/// per-tick logits (host values).
fn dual_tick_grad(ys: &[&[f32]], masks: &[&Vec<u8>], nb: usize, np: usize, global_batch: usize) -> (Vec<Vec<f32>>, f32) {
    let nt = ys.len();
    let mut g: Vec<Vec<f32>> = (0..nt).map(|_| vec![0.0f32; nb * np * 2]).collect();
    let mut loss = 0.0f32;
    for b in 0..nb {
        let mut ce = vec![0.0f32; nt];
        let mut ent = vec![0.0f32; nt];
        for ti in 0..nt {
            let y = ys[ti];
            for i in 0..np {
                let r = &y[(b * np + i) * 2..(b * np + i) * 2 + 2];
                let m = r[0].max(r[1]);
                let lse = m + ((r[0] - m).exp() + (r[1] - m).exp()).ln();
                let (l0, l1) = (r[0] - lse, r[1] - lse);
                ce[ti] -= if masks[b][i] == 1 { l1 } else { l0 };
                ent[ti] -= l0.exp() * l0 + l1.exp() * l1;
            }
            ce[ti] /= np as f32; ent[ti] /= np as f32;
        }
        let t1 = (0..nt).min_by(|&i, &j| ce[i].partial_cmp(&ce[j]).unwrap()).unwrap();
        let t2 = (0..nt).min_by(|&i, &j| ent[i].partial_cmp(&ent[j]).unwrap()).unwrap();
        loss += 0.5 * (ce[t1] + ce[t2]);
        let w = 0.5 / (np as f32 * global_batch as f32);
        for &ti in &[t1, t2] {
            let y = ys[ti];
            for i in 0..np {
                let r = &y[(b * np + i) * 2..(b * np + i) * 2 + 2];
                let p1 = 1.0 / (1.0 + (r[0] - r[1]).exp());
                let tgt = masks[b][i] as f32;
                g[ti][(b * np + i) * 2] += w * ((1.0 - p1) - (1.0 - tgt));
                g[ti][(b * np + i) * 2 + 1] += w * (p1 - tgt);
            }
        }
    }
    (g, loss)
}

/// Per sample: per-tick mean pixel CE; the paper's dual-tick selection
/// (min-CE tick + most-certain tick). Full tape, or (env CKPT_K > 0)
/// gradient checkpointing every CKPT_K ticks (CKPT_BF16=1: bf16 checkpoints).
fn shard_grad(model: &ConvCtm, store: &ParamStore, mazes: &[&Maze], masks: &[&Vec<u8>], global_batch: usize, nt: usize) -> (Vec<f32>, f32) {
    let nb = mazes.len();
    let (img, s) = images(mazes);
    let np = s * s;
    let ck: usize = get(&BTreeMap::new(), "CKPT_K", 0usize);
    if ck > 0 {
        let bf16 = get(&BTreeMap::new(), "CKPT_BF16", 0usize) == 1;
        let mut loss = 0.0f32;
        let mut lg = |l: &[Tensor]| -> Vec<Tensor> {
            let ys: Vec<&[f32]> = l.iter().map(|t| t.data.as_slice()).collect();
            let (g, lo) = dual_tick_grad(&ys, masks, nb, np, global_batch);
            loss = lo;
            g.into_iter().map(|v| Tensor::from_slice(&v, nb * np, 2)).collect()
        };
        let (g, _) = model.grad_checkpointed(store, &Tensor::from_slice(&img, nb * np, 3), nb, s, s, nt, ck, bf16, &mut lg);
        return (g, loss);
    }
    let mut t = Tape::new();
    let leaves = store.lift_tape(&mut t);
    let x = t.constant(Tensor::from_slice(&img, nb * np, 3));
    let ys = model.forward(&mut t, &leaves, &x, nb, s, s, nt, None);
    let yv: Vec<&[f32]> = ys.iter().map(|y| t.vals[y.0].data.as_slice()).collect();
    let (g, loss) = dual_tick_grad(&yv, masks, nb, np, global_batch);
    let mut root = None;
    for ti in 0..nt {
        let gc = t.constant(Tensor::from_slice(&g[ti], nb * np, 2));
        let pr = t.mul(ys[ti], gc);
        let sm = t.sum(pr);
        root = Some(match root { None => sm, Some(a) => t.add(a, sm) });
    }
    let grads = t.backward(root.unwrap());
    (store.collect_grads(&grads, &leaves), loss)
}

/// Tick budgets evaluated on a set of side `s`: EVAL_TICKS ∪ {2s, 4s}.
/// The pre-registered primary budget is 4s (the DT comparator's iterations).
fn budgets(c: &Cfg, s: usize) -> Vec<usize> {
    let mut b = c.eval_ticks.clone();
    b.push(2 * s); b.push(4 * s);
    b.sort(); b.dedup();
    b
}

fn lr_at(c: &Cfg, step: usize) -> f32 {
    if step < c.warmup { return c.lr * (step + 1) as f32 / c.warmup as f32; }
    let p = (step - c.warmup) as f32 / (c.steps - c.warmup).max(1) as f32;
    c.lr * 0.5 * (1.0 + (std::f32::consts::PI * p).cos())
}

fn build(c: &Cfg, seed: u64) -> (ConvCtm, ParamStore) {
    let mut rng = SimpleRng::new(0x5BA7 ^ seed.wrapping_mul(0x9E3779B97F4A7C15));
    let mut store = ParamStore::new();
    let m = ConvCtm::build(c.model_cfg(), &mut store, &mut rng);
    (m, store)
}

#[derive(Serialize, Deserialize)]
struct Ckpt { cfg: Cfg, seed: u64, step: usize, params: Vec<(String, Vec<f32>)> }

#[derive(Serialize, Deserialize)]
struct RunResult { cfg: String, seed: u64, params: usize, steps: usize, wall_s: f64, step_s: f64, evals: BTreeMap<String, Vec<(usize, EvalRes)>>, curve: Vec<(usize, f64, f64)> }

fn save_ckpt(c: &Cfg, seed: u64, step: usize, store: &ParamStore, path: &str) {
    let ck = Ckpt { cfg: c.clone(), seed, step, params: store.to_named() };
    let tmp = format!("{path}.tmp");
    std::fs::write(&tmp, serde_json::to_string(&ck).unwrap()).unwrap();
    std::fs::rename(&tmp, path).unwrap();
}

fn run(c: &Cfg, seed: u64, out_dir: &str) {
    let d = data(c);
    let masks: BTreeMap<usize, Vec<Vec<u8>>> = d.train.iter().map(|(k, v)| (*k, v.iter().map(path_mask).collect())).collect();
    let (model, mut store) = build(c, seed);
    let n = store.len();
    let tag = format!("{}_s{seed}", c.name);
    let mut logf = std::fs::OpenOptions::new().create(true).append(true).open(format!("{out_dir}/{tag}.log")).unwrap();
    let _ = writeln!(logf, "{c:?}\nparams {n}");
    eprintln!("{tag}: params {n}");
    let (mut mo, mut vo) = (vec![0.0f32; n], vec![0.0f32; n]);
    let mut brng = SimpleRng::new(0xBA7C_0000 + seed);
    let probes: Vec<(String, Vec<Maze>)> = ["11s", "17s"].iter().map(|nm| (nm.to_string(), d.evals.iter().find(|(x, _)| x == nm).unwrap().1[..128].to_vec())).collect();
    let every: usize = get(&BTreeMap::new(), "LOG_EVERY", 1000usize);
    let shards: usize = get(&BTreeMap::new(), "SHARDS", 4usize);
    let probe_ticks = *c.eval_ticks.iter().max().unwrap();
    let mut curve = Vec::new();
    let t0 = Instant::now();
    let mut train_s = 0.0;
    let (mut acc_loss, mut acc_n) = (0.0f32, 0usize);
    for step in 0..c.steps {
        let ts = Instant::now();
        let k = c.train_ks[brng.below(c.train_ks.len())];
        let nt = c.ticks_min + brng.below(c.ticks_max - c.ticks_min + 1);
        let pool = &d.train[&k];
        let batch: Vec<(Maze, Vec<u8>)> = (0..c.batch).map(|_| {
            let i = brng.below(pool.len());
            let (m, _) = dihedral(&pool[i], &[], brng.below(8));
            let mk = path_mask(&m);
            debug_assert_eq!(mk.iter().map(|&x| x as usize).sum::<usize>(), masks[&k][i].iter().map(|&x| x as usize).sum::<usize>());
            (m, mk)
        }).collect();
        let per = c.batch.div_ceil(shards);
        let parts: Vec<(Vec<f32>, f32)> = batch.par_chunks(per).map(|ch| {
            let ms: Vec<&Maze> = ch.iter().map(|(m, _)| m).collect();
            let ls: Vec<&Vec<u8>> = ch.iter().map(|(_, r)| r).collect();
            shard_grad(&model, &store, &ms, &ls, c.batch, nt)
        }).collect();
        let mut g = vec![0.0f32; n];
        for (pg, l) in &parts { for (a, b) in g.iter_mut().zip(pg) { *a += b; } acc_loss += l; }
        acc_n += c.batch;
        let norm = g.iter().map(|x| x * x).sum::<f32>().sqrt();
        let scale = if norm > c.clip { c.clip / norm } else { 1.0 };
        let (c1, c2) = adam_bias_correction(0.9, 0.999, (step + 1) as u32);
        adamw_update(&mut store.data, &g, &mut mo, &mut vo, lr_at(c, step), 0.9, 0.999, 1e-8, 0.0, c1, c2, scale);
        train_s += ts.elapsed().as_secs_f64();
        if (step + 1) % every == 0 || step + 1 == c.steps {
            let mut line = format!("step {} loss {:.4} gnorm {:.3} lr {:.2e} |", step + 1, acc_loss / acc_n as f32, norm, lr_at(c, step));
            let mut pv = [0.0; 2];
            for (i, (nm, ps)) in probes.iter().enumerate() {
                let r = evaluate(&model, &store, ps, &[probe_ticks]).remove(0).1;
                pv[i] = r.solve;
                line += &format!(" {nm} solve {:.3} exact {:.3} t{:.0}", r.solve, r.exact, r.mean_tick);
            }
            curve.push((step + 1, pv[0], pv[1]));
            line += &format!(" | {:.0}s ({:.3}s/step)", t0.elapsed().as_secs_f64(), train_s / (step + 1) as f64);
            eprintln!("{tag} {line}");
            let _ = writeln!(logf, "{line}");
            acc_loss = 0.0; acc_n = 0;
            if (step + 1) % (every * 5) == 0 { save_ckpt(c, seed, step + 1, &store, &format!("{out_dir}/{tag}.ckpt.json")); }
        }
    }
    let wall = t0.elapsed().as_secs_f64();
    save_ckpt(c, seed, c.steps, &store, &format!("{out_dir}/{tag}.ckpt.json"));
    let mut evals = BTreeMap::new();
    for (nm, set) in &d.evals {
        let b = budgets(c, set[0].side());
        let r = evaluate(&model, &store, set, &b);
        let line = format!("FINAL {nm}: {}", r.iter().map(|(t, e)| format!("T{t} solve {:.3} exact {:.3}", e.solve, e.exact)).collect::<Vec<_>>().join("  "));
        eprintln!("{tag} {line}");
        let _ = writeln!(logf, "{line}");
        evals.insert(nm.clone(), r);
    }
    let res = RunResult { cfg: c.name.clone(), seed, params: n, steps: c.steps, wall_s: wall, step_s: train_s / c.steps as f64, evals, curve };
    std::fs::write(format!("{out_dir}/{tag}.json"), serde_json::to_string_pretty(&res).unwrap()).unwrap();
}

fn report(dir: &str) {
    let mut rs: Vec<RunResult> = std::fs::read_dir(dir).unwrap().filter_map(|e| {
        let p = e.ok()?.path();
        let name = p.file_name()?.to_str()?.to_string();
        if name.ends_with(".json") && !name.ends_with(".ckpt.json") && !name.contains("trace") { serde_json::from_str(&std::fs::read_to_string(&p).ok()?).ok() } else { None }
    }).collect();
    rs.sort_by(|a, b| (a.cfg.clone(), a.seed).cmp(&(b.cfg.clone(), b.seed)));
    let mut cfgs: Vec<String> = rs.iter().map(|r| r.cfg.clone()).collect();
    cfgs.dedup();
    let stat = |v: &[f64]| { let m = v.iter().sum::<f64>() / v.len() as f64; let s = if v.len() > 1 { (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (v.len() - 1) as f64).sqrt() } else { 0.0 }; (m, s) };
    for cf in cfgs {
        let v: Vec<&RunResult> = rs.iter().filter(|r| r.cfg == cf).collect();
        let reg = PREREGS.iter().any(|(n, _, _)| *n == cf);
        println!("\n### {cf} ({} seeds, {} params, {:.3} s/step){}", v.len(), v[0].params, v[0].step_s, if reg { "" } else { " [pilot]" });
        println!("| set | ticks | walk-solve % | mask-exact % | per-seed solve |\n|---|---|---|---|---|");
        for (set, rows) in &v[0].evals {
            for (i, (tb, _)) in rows.iter().enumerate() {
                let sv: Vec<f64> = v.iter().map(|r| 100.0 * r.evals[set][i].1.solve).collect();
                let ev: Vec<f64> = v.iter().map(|r| 100.0 * r.evals[set][i].1.exact).collect();
                let (m, s) = stat(&sv); let (em, es) = stat(&ev);
                println!("| {set} | {tb} | {m:.1} ± {s:.1} | {em:.1} ± {es:.1} | {} |", sv.iter().map(|x| format!("{x:.1}")).collect::<Vec<_>>().join(", "));
            }
        }
        // Decision (pre-registered): walk-solve at 4·side ticks.
        let prim = |set: &str, side: usize| -> Option<f64> {
            let rows = v[0].evals.get(set)?;
            let i = rows.iter().position(|(t, _)| *t == 4 * side)?;
            Some(stat(&v.iter().map(|r| 100.0 * r.evals[set][i].1.solve).collect::<Vec<_>>()).0)
        };
        if let (Some(a), Some(b)) = (prim("11s", 11), prim("17s", 17)) {
            println!("\nDECISION (walk-solve @ 4·side ticks): 11x11 {a:.1}% (≥90), 17x17 {b:.1}% (≥70) → {}", if a >= 90.0 && b >= 70.0 { "DECENT" } else { "NOT DECENT" });
        }
    }
}

/// Per-tick p(on-path) maps (and the per-pixel mean activation) for N mazes
/// of eval set SET — the spatial model's "where is it thinking" trace.
fn trace(ckpt: &str, out: &str, set: &str, n: usize, ticks: Option<usize>) {
    let ck: Ckpt = serde_json::from_str(&std::fs::read_to_string(ckpt).unwrap()).unwrap();
    let c = ck.cfg;
    let (model, mut store) = build(&c, ck.seed);
    store.load_named(&ck.params).unwrap();
    let d = data(&c);
    let mazes = &d.evals.iter().find(|(nm, _)| nm == set).expect("set").1;
    let nt = ticks.unwrap_or(*c.eval_ticks.iter().max().unwrap());
    let mut recs = Vec::new();
    for m in mazes.iter().take(n) {
        let s = m.side();
        let mut e = Eager;
        let p = store.lift(&mut e);
        let x = e.constant(Tensor::from_slice(&m.image(false), s * s, 3));
        let mut tr = Vec::new();
        let ys = model.forward(&mut e, &p, &x, 1, s, s, nt, Some(&mut tr));
        let probs: Vec<Vec<f32>> = ys.iter().map(|y| (0..s * s).map(|i| 1.0 / (1.0 + (y.data[2 * i] - y.data[2 * i + 1]).exp())).collect()).collect();
        let t = (0..nt).min_by(|&i, &j| entropy(&probs[i]).partial_cmp(&entropy(&probs[j])).unwrap()).unwrap();
        let route = walk(m, &probs[t]);
        recs.push(serde_json::json!({
            "side": s, "open": m.open, "start": [m.start.0, m.start.1], "goal": [m.goal.0, m.goal.1],
            "route": route, "solved": verify(m, &route).is_some(), "most_certain_tick": t,
            "p_path": probs, "activity": tr.iter().map(|a| a.data.clone()).collect::<Vec<_>>(),
        }));
    }
    std::fs::write(out, serde_json::to_string(&recs).unwrap()).unwrap();
    eprintln!("wrote {} mazes ({set}), {nt} ticks of p(on-path) + activity, to {out}", recs.len());
}


// ───────────────────────── B2: verifier-only self-improvement ─────────────────────────

const PREREG_B3: &str = r#"
PRE-REGISTRATION B3 (2026-10-11, before any B3 run). It replaces B2, which
was STOPPED EARLY with no verdict: fine-tuning at T=40 was below the ticks
25×25 paths need (runs/maze_spatial_b2/STOPPED.md).
Question: does the oracle-free verifier signal improve the spatial CTM beyond
its trained regime (trained on 11×11 only)?
Starts: the 3 S2 checkpoints (S2_spatial_11 s0, s1, s2).
Size: 41×41, any distance ≥ 4. Its start rate at 4·side ticks (s0) is 70.3%,
in or at the edge of the 20–70% band; 33×33 (77–80%) and 25×25 (89%) are
above the band.
Ticks: decode and eval at T = 164 (4·side). Training ticks per step are
uniform in [82, 164] = [2·side, 4·side]. Justification: the 25×25 pilot with
K∈[2s,4s] went 89.3 → 94.0 → 94.3 → 92.3 with no dip, against a dip to 39.0
with K∈[20,4s] (runs/maze_spatial_b3_pilot/PILOTS.md).
Held-out: the 41a set (300 mazes). Pool: 2,000 41×41 mazes, any distance,
disjoint from held-out by grid hash; no BFS on the pool.
Loop and labels: as B2. Every 50 steps (and before step 0), decode 400 pool
mazes: the greedy mask walk + 4 stochastic walks, at the most-certain tick
within T. A verified walk becomes a per-pixel path-mask label, replaced only
by a shorter one. Optimizer steps: batch 16, dihedral transforms, per-pixel
CE with dual-tick selection, AdamW lr 1e-4 constant, clip 1.0, fresh state,
1 maze per gradient shard (memory).
Report: walk-solve (primary) and mask-exact at steps 0, 50, 100, 150, 250;
mean ± std over the 3 starts.
DEVIATION from B/B2 (cost): the run stops at 250 steps and the rule is
evaluated at 250 instead of 1000. At 41×41 a training step costs ~13–15 s at
4 threads (49 s single-thread; one maze at 164 ticks peaks at 5.6 GB), so
1,000 steps × 3 starts would take ~12 h or more.
Rule: SELF-IMPROVES if solve@250 − solve@0 > 10 points AND > 2× the std
across starts of that difference; DEGRADES on the mirror; otherwise FLAT.
"#;

const PREREG_B4: &str = r#"
PRE-REGISTRATION B4 (2026-10-11, before any B4 run).
It is identical to B3 (see PREREG_B3: 41×41 any distance; T = 164 for decode
and eval; training ticks uniform in [82, 164]; 3 starts = S2 s0, s1, s2;
verifier-only labels on a 2,000-maze pool; AdamW lr 1e-4 constant, clip
1.0; steps 0, 50, 100, 150, 250; rule at 250) except for one change:
REPLAY: 8 of the 16 mazes in every batch are drawn from the ORIGINAL
supervised 11×11 pool (the v1 10k pool S2 was trained on, with its BFS path
masks and random dihedral transforms). The other 8 come from the
verifier-labelled 41×41 pool. No BFS is ever run on the 41×41 pool.
Justification (PILOTS, start s0, 150 steps; runs/maze_spatial_b3_pilot/PILOTS.md):
B3 as registered went 70.3 → 54.7 → 4.7 → 1.3. With lr 1e-5 + warmup it went
70.3 → 73.0 → 75.3 → 73.7. With lr 1e-4 + 50% replay it went
70.3 → 75.0 → 74.7 → 84.0.
B3 itself (3 starts) DEGRADED: −59.4 ± 14.0 at 250.
Rule (unchanged): SELF-IMPROVES if solve@250 − solve@0 > 10 points AND > 2×
the std across starts of that difference; DEGRADES on the mirror; else FLAT.
Report the per-start curves.
SECONDARY (no-forgetting check): after step 250, walk-solve and mask-exact
on the exact v1 11×11 and 17×17 sets (1,000 each) at 4·side ticks (44 and 68),
compared with each start's S2 numbers (11s @44: 99.9 / 99.8 / 98.5;
17s @68: 97.3 / 97.7 / 94.9). FORGETS if the mean drops by > 5 points on
either set; otherwise NO FORGETTING.
"#;

const PREREG_B2: &str = r#"
PRE-REGISTRATION B2 — self-improvement of the spatial CTM from its own
verified successes (2026-10-10, before any B2 run). B (route CTM, v1 starts)
was FLAT (+8.4 ± 1.9 at 13×13, +2.3 ± 1.1 at 17×17) and stays as recorded.
Starts: the 3 S2 checkpoints (S2_spatial_11 seeds 0,1,2; trained on 11×11 only).
Sizes and fixed tick budget: 25×25 and 33×33, any distance ≥ 4, T = 40 ticks
for decoding, training and evaluation (chosen from pilot S1 so the start
rate is in the 20–70% band: S1 at T40 solved 65.7% at 25×25, 45.3% at 33×33).
Held-out: the 25a/33a eval sets (300 mazes each). Unlabelled pool: 2,000
mazes per size, any distance ≥ 4, disjoint from held-out by grid hash. No BFS
on the pool, ever.
Loop (as B): before optimizer step 0 and every 50 steps, decode the next 400
pool mazes (rotating) at the most-certain tick: the greedy mask walk + 4
stochastic walks (each step picks an unvisited neighbour with probability
∝ min(p_gap, p_cell) among those with that value > 0.1). A walk that the
maze rules verify becomes the maze's label as a per-pixel path mask (cells
and gaps along the walked route), replacing an older label only if shorter.
Optimizer steps: batch 16 uniformly from labelled pool mazes, random dihedral
transform, per-pixel CE with the dual-tick selection at T = 40, AdamW lr
1e-4 constant, clip 1.0, fresh optimizer state.
Report: held-out walk-solve (primary) and mask-exact at steps 0, 50, 100,
150, 250, 500, 1000; mean ± std over the 3 starts. Deviation from B: the run
stops at 1,000 steps (B also went to 2,000) because a 33×33 step costs ~10×
an 11×11 one; the decision step (1,000) is unchanged.
Rule (per size): SELF-IMPROVES if solve@1000 − solve@0 > 10 points AND > 2×
the std across starts of that difference; DEGRADES if the mirror; else FLAT.
Also: native train-step and decode time at 1 and 4 threads at T = 40.
"#;

fn route_mask(m: &Maze, route: &[u8]) -> Vec<u8> {
    let s = m.side();
    let mut mask = vec![0u8; s * s];
    let mut c = m.start;
    mask[(2 * c.0 + 1) * s + 2 * c.1 + 1] = 1;
    for &mv in route.iter().take_while(|&&x| x != WAIT) {
        let (gy, gx) = ((2 * c.0 + 1) as i64 + DY[mv as usize], (2 * c.1 + 1) as i64 + DX[mv as usize]);
        mask[gy as usize * s + gx as usize] = 1;
        c = m.can_move(c, mv as usize).unwrap();
        mask[(2 * c.0 + 1) * s + 2 * c.1 + 1] = 1;
    }
    mask
}

fn stochastic_walk(m: &Maze, p: &[f32], rng: &mut SimpleRng) -> Vec<u8> {
    let (s, k) = (m.side(), m.k);
    let mut c = m.start;
    let mut seen = vec![false; k * k];
    seen[c.0 * k + c.1] = true;
    let mut r = Vec::new();
    while c != m.goal && r.len() < k * k {
        let mut cands: Vec<(f32, usize, (usize, usize))> = Vec::new();
        for mv in 0..4 {
            let (ny, nx) = (c.0 as i64 + DY[mv], c.1 as i64 + DX[mv]);
            if ny < 0 || nx < 0 || ny >= k as i64 || nx >= k as i64 || seen[ny as usize * k + nx as usize] { continue; }
            let gp = p[((2 * c.0 + 1) as i64 + DY[mv]) as usize * s + ((2 * c.1 + 1) as i64 + DX[mv]) as usize];
            let cp = p[(2 * ny as usize + 1) * s + 2 * nx as usize + 1];
            let q = gp.min(cp);
            if q > 0.1 { cands.push((q, mv, (ny as usize, nx as usize))); }
        }
        if cands.is_empty() { break; }
        let mut u = rng.next_f32() * cands.iter().map(|x| x.0).sum::<f32>();
        let mut pick = cands[cands.len() - 1];
        for x in &cands { if u < x.0 { pick = *x; break; } u -= x.0; }
        r.push(pick.1 as u8); seen[pick.2 .0 * k + pick.2 .1] = true; c = pick.2;
    }
    r.push(WAIT);
    r
}

#[derive(Serialize, Deserialize)]
struct B2Result { ckpt: String, side: usize, ticks: usize, curve: Vec<(usize, EvalRes, usize)>, wall_s: f64, train_step_s: f64, decode_s_per_maze: f64, #[serde(default)] after: Vec<(String, usize, EvalRes)> }

/// `nt`: decode + eval tick budget; training ticks per step uniform in
/// [train_lo, train_hi] (B2: both = nt). Runs to `last` (B2: 1000).
/// Pilot knobs (env): SI_LR (default 1e-4), SI_WARMUP steps (default 0),
/// SI_REPLAY fraction of each batch drawn from the original supervised
/// 11×11 pool with its BFS masks (default 0).
fn self_improve(c: &Cfg, ckpt: &str, k: usize, nt: usize, train_lo: usize, train_hi: usize, last: usize, tag: &str, out: &str) {
    let si_lr: f32 = get(&BTreeMap::new(), "SI_LR", 1e-4f32);
    let si_warm: usize = get(&BTreeMap::new(), "SI_WARMUP", 0usize);
    let si_replay: f64 = get(&BTreeMap::new(), "SI_REPLAY", 0.0f64);
    let n_replay = (16.0 * si_replay).round() as usize;
    let ck: Ckpt = serde_json::from_str(&std::fs::read_to_string(ckpt).unwrap()).unwrap();
    let cfg = ck.cfg.clone();
    let _ = c;
    let (model, mut store) = build(&cfg, ck.seed);
    store.load_named(&ck.params).unwrap();
    let d = data(&cfg);
    let set_name = format!("{}a", 2 * k + 1);
    let held = d.evals.iter().find(|(n, _)| *n == set_name).expect("held-out set").1.clone();
    let hh: HashSet<u64> = held.iter().map(|m| m.grid_hash()).collect();
    let pool = gen_set(2000, k, 4, 100_000, 0xB2B2_0000 + k as u64, &hh);
    let n = store.len();
    let (mut mo, mut vo) = (vec![0.0f32; n], vec![0.0f32; n]);
    let mut labels: Vec<Option<(usize, Vec<u8>)>> = vec![None; pool.len()];
    let mut rng = SimpleRng::new(0xB2_5EED ^ ck.seed ^ ((k as u64) << 32));
    let mut cursor = 0usize;
    let marks: Vec<usize> = [0usize, 50, 100, 150, 250, 500, 1000].into_iter().filter(|&m| m <= last).collect();
    let mut curve: Vec<(usize, EvalRes, usize)> = Vec::new();
    let (mut train_s, mut dec_s, mut dec_n) = (0.0f64, 0.0f64, 0usize);
    let t0 = Instant::now();
    let mut step = 0usize;
    let base = std::path::Path::new(ckpt).file_name().unwrap().to_str().unwrap().replace(".ckpt.json", "");
    loop {
        if marks.contains(&step) && curve.last().map_or(true, |x| x.0 != step) {
            let r = evaluate(&model, &store, &held, &[nt]).remove(0).1;
            let nl = labels.iter().filter(|x| x.is_some()).count();
            eprintln!("{tag} {base} {}x{}: step {step} solve {:.3} exact {:.3} labels {nl} ({:.0}s)", 2 * k + 1, 2 * k + 1, r.solve, r.exact, t0.elapsed().as_secs_f64());
            curve.push((step, r, nl));
            if step == last { break; }
        }
        let empty = labels.iter().all(|x| x.is_none());
        if step % 50 == 0 || empty {
            let idx: Vec<usize> = (0..400).map(|j| (cursor + j) % pool.len()).collect();
            cursor = (cursor + 400) % pool.len();
            let td = Instant::now();
            for ch in idx.chunks(32) {
                let refs: Vec<&Maze> = ch.iter().map(|&i| &pool[i]).collect();
                let pr = infer(&model, &store, &refs, nt);
                for (b, &i) in ch.iter().enumerate() {
                    let t = (0..nt).min_by(|&x, &y| entropy(&pr[x][b]).partial_cmp(&entropy(&pr[y][b])).unwrap()).unwrap();
                    let p = &pr[t][b];
                    let mut cands = vec![walk(&pool[i], p)];
                    for _ in 0..4 { cands.push(stochastic_walk(&pool[i], p, &mut rng)); }
                    if let Some((used, r)) = cands.iter().filter_map(|r| verify(&pool[i], r).map(|u| (u, r))).min_by_key(|x| x.0) {
                        if labels[i].as_ref().map_or(true, |(u, _)| used < *u) { labels[i] = Some((used, route_mask(&pool[i], r))); }
                    }
                }
            }
            dec_s += td.elapsed().as_secs_f64(); dec_n += idx.len();
            if labels.iter().all(|x| x.is_none()) { continue; }
        }
        let ts = Instant::now();
        let tk = train_lo + rng.below(train_hi - train_lo + 1);
        let have: Vec<usize> = (0..pool.len()).filter(|&i| labels[i].is_some()).collect();
        let replay_pool = &d.train[&5];
        let mut batch: Vec<(Maze, Vec<u8>)> = (0..n_replay).map(|_| {
            let (m, _) = dihedral(&replay_pool[rng.below(replay_pool.len())], &[], rng.below(8));
            let mk = path_mask(&m);
            (m, mk)
        }).collect();
        batch.extend((n_replay..16).map(|_| {
            let i = have[rng.below(have.len())];
            let g = rng.below(8);
            // Transform the maze and its mask together: re-derive the mask from the transformed route.
            let (_, route) = (labels[i].as_ref().unwrap().0, mask_route(&pool[i], &labels[i].as_ref().unwrap().1));
            let (tm, tr) = dihedral(&pool[i], &route, g);
            let mk = route_mask(&tm, &tr);
            (tm, mk)
        }));
        // Mazes per shard (B2: 4). Big boards use 1 to bound the live tapes
        // (one 41×41 maze at 164 ticks peaks at ~5.6 GB).
        let per: usize = get(&BTreeMap::new(), "SHARD_MAZES", 4usize);
        let parts: Vec<(Vec<f32>, f32)> = batch.par_chunks(per).map(|ch| {
            let ms: Vec<&Maze> = ch.iter().map(|(m, _)| m).collect();
            let ls: Vec<&Vec<u8>> = ch.iter().map(|(_, r)| r).collect();
            shard_grad(&model, &store, &ms, &ls, 16, tk)
        }).collect();
        let mut g = vec![0.0f32; n];
        for (pg, _) in &parts { for (a, b) in g.iter_mut().zip(pg) { *a += b; } }
        let norm = g.iter().map(|x| x * x).sum::<f32>().sqrt();
        let scale = if norm > 1.0 { 1.0 / norm } else { 1.0 };
        let (c1, c2) = adam_bias_correction(0.9, 0.999, (step + 1) as u32);
        let lr = if si_warm > 0 { si_lr * ((step + 1) as f32 / si_warm as f32).min(1.0) } else { si_lr };
        adamw_update(&mut store.data, &g, &mut mo, &mut vo, lr, 0.9, 0.999, 1e-8, 0.0, c1, c2, scale);
        train_s += ts.elapsed().as_secs_f64();
        step += 1;
    }
    // No-forgetting check (B4): the trained-regime sets at 4·side ticks.
    let mut after = Vec::new();
    if get(&BTreeMap::new(), "SI_AFTER", 0usize) == 1 {
        for nm in ["11s", "17s"] {
            let set = &d.evals.iter().find(|(x, _)| x == nm).unwrap().1;
            let tb = 4 * set[0].side();
            let r = evaluate(&model, &store, set, &[tb]).remove(0).1;
            eprintln!("{tag} {base} after: {nm} @T{tb} solve {:.3} exact {:.3}", r.solve, r.exact);
            after.push((nm.to_string(), tb, r));
        }
    }
    let res = B2Result { ckpt: ckpt.into(), side: 2 * k + 1, ticks: nt, curve, wall_s: t0.elapsed().as_secs_f64(), train_step_s: train_s / last as f64, decode_s_per_maze: dec_s / dec_n.max(1) as f64, after };
    std::fs::write(format!("{out}/{tag}_{base}_{}.json", 2 * k + 1), serde_json::to_string_pretty(&res).unwrap()).unwrap();
}

/// Recover the route (moves) from a path mask that is a simple path from start to goal.
fn mask_route(m: &Maze, mask: &[u8]) -> Vec<u8> {
    let (s, k) = (m.side(), m.k);
    let mut c = m.start;
    let mut prev: Option<(usize, usize)> = None;
    let mut r = Vec::new();
    while c != m.goal {
        let mv = (0..4).find(|&mv| {
            let (ny, nx) = (c.0 as i64 + DY[mv], c.1 as i64 + DX[mv]);
            if ny < 0 || nx < 0 || ny >= k as i64 || nx >= k as i64 { return false; }
            let n = (ny as usize, nx as usize);
            Some(n) != prev && mask[((2 * c.0 + 1) as i64 + DY[mv]) as usize * s + ((2 * c.1 + 1) as i64 + DX[mv]) as usize] == 1
        }).expect("label mask is a path");
        prev = Some(c);
        c = m.can_move(c, mv).expect("label path is wall-free");
        r.push(mv as u8);
    }
    r.push(WAIT);
    r
}

fn b2_report(dir: &str) {
    let rs: Vec<B2Result> = std::fs::read_dir(dir).unwrap().filter_map(|e| {
        let p = e.ok()?.path();
        let nm = p.file_name()?.to_str()?.to_string();
        if (nm.starts_with("b2_") || nm.starts_with("B3_") || nm.starts_with("B4_")) && nm.ends_with(".json") { serde_json::from_str(&std::fs::read_to_string(&p).ok()?).ok() } else { None }
    }).collect();
    let stat = |v: &[f64]| { let m = v.iter().sum::<f64>() / v.len() as f64; let s = if v.len() > 1 { (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (v.len() - 1) as f64).sqrt() } else { 0.0 }; (m, s) };
    let mut sides: Vec<usize> = rs.iter().map(|r| r.side).collect(); sides.sort(); sides.dedup();
    for side in sides {
        let v: Vec<&B2Result> = rs.iter().filter(|r| r.side == side).collect();
        println!("\n### {side}x{side} any distance, T = {} ({} starts)\n| step | walk-solve % | mask-exact % | self-labels |\n|---|---|---|---|", v[0].ticks, v.len());
        for i in 0..v[0].curve.len() {
            let (m, s) = stat(&v.iter().map(|r| 100.0 * r.curve[i].1.solve).collect::<Vec<_>>());
            let (em, es) = stat(&v.iter().map(|r| 100.0 * r.curve[i].1.exact).collect::<Vec<_>>());
            println!("| {} | {m:.1} ± {s:.1} | {em:.1} ± {es:.1} | {} |", v[0].curve[i].0, v.iter().map(|r| r.curve[i].2.to_string()).collect::<Vec<_>>().join("/"));
        }
        for r in &v {
            println!("per-start {}: walk-solve {}{}", r.ckpt.rsplit('/').next().unwrap_or(""),
                r.curve.iter().map(|(st, e, _)| format!("{st}:{:.1}", 100.0 * e.solve)).collect::<Vec<_>>().join(" "),
                if r.after.is_empty() { String::new() } else { format!(" | after: {}", r.after.iter().map(|(n, t, e)| format!("{n}@T{t} {:.1}/{:.1}", 100.0 * e.solve, 100.0 * e.exact)).collect::<Vec<_>>().join(", ")) });
        }
        let i1000 = v[0].curve.len() - 1; // decision at the last pre-registered step (B2: 1000, B3: 250)
        let (dm, ds) = stat(&v.iter().map(|r| 100.0 * (r.curve[i1000].1.solve - r.curve[0].1.solve)).collect::<Vec<_>>());
        let verdict = if dm > 10.0 && dm > 2.0 * ds { "SELF-IMPROVES" } else if -dm > 10.0 && -dm > 2.0 * ds { "DEGRADES" } else { "FLAT" };
        println!("solve@{} − solve@0 = {dm:.1} ± {ds:.1} → {verdict}; train step {:.3}s, decode {:.4}s/maze (4 threads)", v[0].curve[i1000].0,
            v.iter().map(|r| r.train_step_s).sum::<f64>() / v.len() as f64, v.iter().map(|r| r.decode_s_per_maze).sum::<f64>() / v.len() as f64);
    }
}

fn steptime(c: &Cfg) {
    let d = data(c);
    let (model, store) = build(c, 0);
    for &k in &c.train_ks {
        let ms: Vec<&Maze> = d.train[&k].iter().take(c.batch).collect();
        let mk: Vec<Vec<u8>> = ms.iter().map(|m| path_mask(m)).collect();
        let ls: Vec<&Vec<u8>> = mk.iter().collect();
        let per: usize = get(&BTreeMap::new(), "SHARD_MAZES", c.batch.div_ceil(rayon::current_num_threads()));
        let t0 = Instant::now();
        let reps: usize = get(&BTreeMap::new(), "REPS", 3usize);
        for _ in 0..reps { let _: Vec<_> = ms.par_chunks(per).zip(ls.par_chunks(per)).map(|(a, b)| shard_grad(&model, &store, a, b, c.batch, c.ticks_max)).collect(); }
        let st = t0.elapsed().as_secs_f64() / reps as f64;
        let t1 = Instant::now();
        if get(&BTreeMap::new(), "SKIP_INFER", 0usize) == 0 { let _ = infer(&model, &store, &ms, c.ticks_max); }
        println!("threads {} size {}x{} ticks {} ckpt_k {} bf16 {} params {}: train step (batch {}) {:.3}s, inference {:.4}s/maze",
            rayon::current_num_threads(), 2 * k + 1, 2 * k + 1, c.ticks_max, get(&BTreeMap::new(), "CKPT_K", 0usize), get(&BTreeMap::new(), "CKPT_BF16", 0usize), store.len(), c.batch, st, t1.elapsed().as_secs_f64() / ms.len() as f64);
    }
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
            if pre.is_none() && std::env::var("PILOT").is_err() { panic!("CFG={} not pre-registered; PILOT=1 for a pilot", c.name); }
            std::fs::write(format!("{out}/PREREG_{}.txt", c.name), format!("{}\n\n{c:#?}\n", pre.map(|p| p.2).unwrap_or("PILOT (not pre-registered)"))).unwrap();
            run(&c, seed, &out)
        }
        Some("report") => report(a.get(2).expect("dir")),
        Some("steptime") => steptime(&c),
        Some("selfimprove") => {
            let out = arg("--out").unwrap_or("runs".into());
            std::fs::create_dir_all(&out).unwrap();
            let k: usize = arg("--k").expect("--k").parse().unwrap();
            let nt: usize = arg("--ticks").map(|x| x.parse().unwrap()).unwrap_or(40);
            let lo: usize = arg("--train-lo").map(|x| x.parse().unwrap()).unwrap_or(nt);
            let hi: usize = arg("--train-hi").map(|x| x.parse().unwrap()).unwrap_or(nt);
            let last: usize = arg("--last").map(|x| x.parse().unwrap()).unwrap_or(1000);
            let tag = arg("--tag").unwrap_or("b2".into());
            if tag == "b2" { std::fs::write(format!("{out}/PREREG_B2.txt"), PREREG_B2).unwrap(); }
            if tag == "B3" { std::fs::write(format!("{out}/PREREG_B3.txt"), PREREG_B3).unwrap(); }
            if tag == "B4" { std::fs::write(format!("{out}/PREREG_B4.txt"), PREREG_B4).unwrap(); }
            self_improve(&c, &arg("--ckpt").expect("--ckpt"), k, nt, lo, hi, last, &tag, &out)
        }
        Some("b2-report") => b2_report(a.get(2).expect("dir")),
        Some("trace") => trace(a.get(2).expect("ckpt"), a.get(3).expect("out"), a.get(4).map(|s| s.as_str()).unwrap_or("11s"), a.get(5).and_then(|x| x.parse().ok()).unwrap_or(4), a.get(6).and_then(|x| x.parse().ok())),
        _ => eprintln!("usage: maze_spatial run --seed S --out DIR | report DIR | steptime | trace CKPT OUT.json [SET] [N] [TICKS]"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// B2 label pipeline: a verified route → mask → route → dihedral → mask
    /// equals the BFS path mask of the transformed maze.
    #[test]
    fn b2_labels_are_exact_path_masks() {
        let ms = gen_set(200, 12, 4, 100_000, 9, &HashSet::new());
        for (i, m) in ms.iter().enumerate() {
            let r = bfs_route(m, 100_000);
            let used = verify(m, &r).unwrap();
            let mk = route_mask(m, &as_label(&r, used));
            assert_eq!(mk, path_mask(m));
            let back = mask_route(m, &mk);
            assert_eq!(verify(m, &back), Some(used));
            let (tm, tr) = dihedral(m, &back, i % 8);
            assert_eq!(route_mask(&tm, &tr), path_mask(&tm));
            // The greedy walk on the true mask (as probabilities) solves it.
            let p: Vec<f32> = mk.iter().map(|&x| x as f32).collect();
            assert!(verify(m, &walk(m, &p)).is_some());
        }
    }
}
