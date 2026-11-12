//! FEEL-4 (docs/design/feel4-routine-variety.md): FEEL-3's procedure unchanged, retrained on Train
//! episodes rendered at a variety level (`--variety 1`: 12 event templates, 10 clauses per valence;
//! `routine::episode_v`), the same worlds as level 0 in other words. Test is FEEL-3's, byte-identical.
//!
//!   MODGRAD_BACKEND=cpu feel4 --out DIR [--variety 1] [--feel1-dir benchmarks/feel1] [--feel2-dir benchmarks/feel2]
//!       [--train-episodes 40] [--test-episodes 60] [--gv-steps 3000] [--select-episodes 10]
//!       [--probe-gens 40] [--probe-pop 64] [--probe-elite 16]      (RL-PROBE: FEEL-2's procedure)
//!       [--cem-gens 60] [--cem-pop 128] [--cem-elite 24]           (RL-ONLINE)
//!
//! Train LM passes: at `--variety 1` both are computed here, resumably, into `--out`:
//! `base_train_v1.bin` (FEEL-1's base pass: first-sentence latent, VAL-J, LM-SURP) and
//! `full_train_v1.bin` (FEEL-2's whole-text pass). At `--variety 0` they are read from
//! `--feel1-dir/base_train.bin` and `--feel2-dir/full_train.bin` (a harness check that reproduces
//! FEEL-3; computed into `--out` only if absent). Test caches (`base_test.bin` from `--feel1-dir`,
//! `full_test.bin` from `--feel2-dir`) are read-only and required. Nothing is written into either dir.
//!
//! Dropped from FEEL-1: nothing; the LAT-GV+OUT arm (VAL-ABS from VAL-J) is kept as in FEEL-3.
//!
//! Outputs in `--out`: rows.jsonl, signals.txt, rl_log.jsonl (RL-PROBE), rl_online_log.jsonl,
//! gv_log.jsonl, timing.txt. Analysis: benchmarks/feel4/primary_feel4.py.

use rayon::prelude::*;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use modgrad_autograd::{Tape, Tensor, Var};
use modgrad_compute::neuron::{mix_seed, SimpleRng};
use modgrad_ctm::cmm::{invariance, sigreg_sampled, EppsPulleyGrid, InvReduce};
use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::{FrozenLm, LmInputs};
use modgrad_lm_memory_bench::carried;
use modgrad_lm_memory_bench::routine::{self, has_clause, Episode, Split, EVENTS, STEPS};
use modgrad_lm_memory_bench::slots::LAYER;

const KS: [usize; 3] = [4, 8, 12];
const N_PAST: usize = 30;
const ENC_H: usize = 256;
const ENC_OUT: usize = 64;
const LAMBDA: f32 = 0.02;
const SLICES: usize = 1024;
const BATCH_ROWS: usize = 64;
const NF: usize = 5;

// ---- copied verbatim from feel1.rs ----

fn bail_if_playing() {
    if carried::user_playing() { eprintln!("dota2 is running: stopping (rerun resumes from the checkpoint)"); std::process::exit(3); }
}

fn read_f32(p: &Path, skip: usize) -> Option<Vec<f32>> {
    let b = std::fs::read(p).ok()?;
    let b = b.get(skip..)?;
    Some(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

/// A cached, per-unit-resumable pass: `compute(unit index, episode)` returns `EVENTS * w` floats.
fn cached_pass(eps: &[Episode], w: usize, out: &Path, label: &str, compute: &mut dyn FnMut(usize, &Episode) -> Vec<f32>) -> Vec<Vec<f32>> {
    let unit = EVENTS * w;
    let total = eps.len() * unit;
    let fin = out.join(format!("{label}.bin"));
    let header = format!("{{\"count\":{total}}}\n");
    let split = |flat: &[f32]| -> Vec<Vec<f32>> { flat.chunks_exact(unit).map(|c| c.to_vec()).collect() };
    if let Ok(b) = std::fs::read(&fin) {
        if b.starts_with(header.as_bytes()) && b.len() == header.len() + 4 * total {
            eprintln!("{label}: cache hit ({total} values)");
            return split(&read_f32(&fin, header.len()).unwrap());
        }
        eprintln!("{label}: cache present but count mismatch: recomputing");
    }
    let part = out.join(format!("{label}_{}.part", eps.len()));
    let have = read_f32(&part, 0).unwrap_or_default();
    let mut done: Vec<Vec<f32>> = (0..have.len() / unit).map(|u| have[u * unit..(u + 1) * unit].to_vec()).collect();
    done.truncate(eps.len());
    let mut pf = std::io::BufWriter::new(std::fs::File::create(&part).unwrap());
    for v in &done { for x in v { pf.write_all(&x.to_le_bytes()).unwrap(); } }
    pf.flush().unwrap();
    if !done.is_empty() { eprintln!("{label}: resuming at unit {}/{}", done.len(), eps.len()); }
    let t0 = Instant::now();
    let start = done.len();
    for ui in start..eps.len() {
        bail_if_playing();
        let v = compute(ui, &eps[ui]);
        for x in &v { pf.write_all(&x.to_le_bytes()).unwrap(); }
        pf.flush().unwrap();
        done.push(v);
        eprintln!("{label}: unit {}/{} | {:.3} s/event", ui + 1, eps.len(), t0.elapsed().as_secs_f32() / ((ui + 1 - start) * EVENTS) as f32);
    }
    let mut bytes = header.into_bytes();
    for v in &done { for x in v { bytes.extend_from_slice(&x.to_le_bytes()); } }
    let tmp = out.join(format!("{label}.bin.tmp"));
    std::fs::write(&tmp, &bytes).unwrap();
    std::fs::rename(&tmp, &fin).unwrap();
    std::fs::remove_file(&part).ok();
    done
}

/// The threshold on `score` maximising balanced accuracy for `label` (OUT > threshold), and that accuracy.
fn best_threshold(score: &[f32], label: &[bool]) -> (f32, f64) {
    let (np, nn) = (label.iter().filter(|&&l| l).count() as f64, label.iter().filter(|&&l| !l).count() as f64);
    let mut cand: Vec<f32> = score.to_vec();
    cand.sort_by(|a, b| a.total_cmp(b));
    cand.dedup();
    let mut best = (f32::NEG_INFINITY, -1.0f64);
    for &t in &cand {
        let tp = score.iter().zip(label).filter(|(s, l)| **l && **s > t).count() as f64;
        let tn = score.iter().zip(label).filter(|(s, l)| !**l && **s <= t).count() as f64;
        let ba = 0.5 * (tp / np.max(1.0) + tn / nn.max(1.0));
        if ba > best.1 { best = (t, ba); }
    }
    best
}

fn median(v: &[f32]) -> f32 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    if s.is_empty() { 0.0 } else if s.len() % 2 == 1 { s[s.len() / 2] } else { 0.5 * (s[s.len() / 2 - 1] + s[s.len() / 2]) }
}

// ------------------------------------------------------------------ encoder

/// MLP `din → 256 → 64` (GELU). Parameters `[w1, b1, w2, b2]`, with Adam state.
struct Enc { par: Vec<(Vec<f32>, usize, usize)>, m: Vec<Vec<f32>>, v: Vec<Vec<f32>> }

impl Enc {
    fn new(din: usize, seed: u64) -> Self {
        let mut rng = SimpleRng::new(mix_seed(seed, 0xE9C0));
        let mut mat = |r: usize, c: usize, bias: bool| -> (Vec<f32>, usize, usize) {
            let b = 1.0 / (c as f32).sqrt();
            if bias { (vec![0.0; r], 1, r) } else { ((0..r * c).map(|_| (rng.next_f32() * 2.0 - 1.0) * b).collect(), r, c) }
        };
        let par = vec![mat(ENC_H, din, false), mat(ENC_H, din, true), mat(ENC_OUT, ENC_H, false), mat(ENC_OUT, ENC_H, true)];
        let (m, v) = (par.iter().map(|p| vec![0.0; p.0.len()]).collect(), par.iter().map(|p| vec![0.0; p.0.len()]).collect());
        Enc { par, m, v }
    }
    fn leaves(&self, t: &mut Tape) -> Vec<Var> { self.par.iter().map(|(d, r, c)| t.leaf(Tensor::from_slice(d, *r, *c))).collect() }
    fn forward(t: &mut Tape, l: &[Var], x: Var) -> Var {
        let h = t.linear(x, l[0], Some(l[1]));
        let h = t.gelu(h);
        t.linear(h, l[2], Some(l[3]))
    }
    /// Encoder outputs of `n` rows of width `din`, in chunks.
    fn embed(&self, x: &[f32], din: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(x.len() / din * ENC_OUT);
        for chunk in x.chunks(1024 * din) {
            let mut t = Tape::new();
            let l = self.leaves(&mut t);
            let xv = t.leaf(Tensor::from_slice(chunk, chunk.len() / din, din));
            let z = Self::forward(&mut t, &l, xv);
            out.extend_from_slice(&t.val(z).data);
        }
        out
    }
    fn adam(&mut self, grads: &[Vec<f32>], lr: f32, step: usize) {
        let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
        let (c1, c2) = (1.0 - b1.powi(step as i32), 1.0 - b2.powi(step as i32));
        for (k, g) in grads.iter().enumerate() {
            for (i, &gi) in g.iter().enumerate() {
                self.m[k][i] = b1 * self.m[k][i] + (1.0 - b1) * gi;
                self.v[k][i] = b2 * self.v[k][i] + (1.0 - b2) * gi * gi;
                self.par[k].0[i] -= lr * (self.m[k][i] / c1) / ((self.v[k][i] / c2).sqrt() + eps);
            }
        }
    }
}

/// exp of the entropy of the normalised singular values of the centred `x [n × d]`
/// (singular values = square roots of the covariance eigenvalues, by cyclic Jacobi).
fn effective_rank(x: &[f32], d: usize) -> f64 {
    let n = x.len() / d;
    let mut mean = vec![0.0f64; d];
    for r in x.chunks_exact(d) { for j in 0..d { mean[j] += r[j] as f64 / n as f64; } }
    let mut a = vec![0.0f64; d * d];
    for r in x.chunks_exact(d) { for i in 0..d { let ci = r[i] as f64 - mean[i]; for j in 0..d { a[i * d + j] += ci * (r[j] as f64 - mean[j]); } } }
    for sweep in 0..60 {
        let off: f64 = (0..d).flat_map(|i| (0..d).filter(move |&j| j != i).map(move |j| (i, j))).map(|(i, j)| a[i * d + j].powi(2)).sum();
        if off < 1e-18 * (1.0 + (0..d).map(|i| a[i * d + i].powi(2)).sum::<f64>()) || sweep == 59 { break; }
        for p in 0..d - 1 { for q in p + 1..d {
            if a[p * d + q].abs() < 1e-300 { continue; }
            let th = (a[q * d + q] - a[p * d + p]) / (2.0 * a[p * d + q]);
            let t = th.signum() / (th.abs() + (th * th + 1.0).sqrt());
            let (c, s) = (1.0 / (t * t + 1.0).sqrt(), t / (t * t + 1.0).sqrt());
            for k in 0..d { let (akp, akq) = (a[k * d + p], a[k * d + q]); a[k * d + p] = c * akp - s * akq; a[k * d + q] = s * akp + c * akq; }
            for k in 0..d { let (apk, aqk) = (a[p * d + k], a[q * d + k]); a[p * d + k] = c * apk - s * aqk; a[q * d + k] = s * apk + c * aqk; }
        } }
    }
    let sv: Vec<f64> = (0..d).map(|i| a[i * d + i].max(0.0).sqrt()).collect();
    let tot: f64 = sv.iter().sum();
    if tot <= 0.0 { return 0.0; }
    (-sv.iter().map(|s| s / tot).filter(|&p| p > 0.0).map(|p| p * p.ln()).sum::<f64>()).exp()
}

/// Train the good-view encoder; `lat` is the z-scored Train latents `[n_events × din]`, units of
/// [`EVENTS`] events.
fn train_encoder(lat: &[f32], eps: &[Episode], din: usize, steps: usize, out: &Path) -> Enc {
    // Rows: (person, place) pairs of one episode with at least two events (global event indices).
    let mut rows: Vec<Vec<usize>> = Vec::new();
    for (ui, ep) in eps.iter().enumerate() {
        let mut g: std::collections::BTreeMap<(usize, usize), Vec<usize>> = Default::default();
        for (i, e) in ep.events.iter().enumerate() { g.entry((e.person, e.place)).or_default().push(ui * EVENTS + i); }
        rows.extend(g.into_values().filter(|v| v.len() >= 2));
    }
    let tpl = |g: usize| eps[g / EVENTS].events[g % EVENTS].template;
    eprintln!("good-view: {} rows ({} with two templates)", rows.len(), rows.iter().filter(|r| r.iter().any(|&g| tpl(g) != tpl(r[0]))).count());
    let mut enc = Enc::new(din, 0);
    let mut rng = SimpleRng::new(mix_seed(0, 0x5A3F));
    let mut srng = SimpleRng::new(mix_seed(0, 0x516));
    let grid = EppsPulleyGrid::lejepa();
    let n_all = lat.len() / din;
    let mut probe: Vec<usize> = (0..n_all).collect();
    for i in (1..probe.len()).rev() { let j = rng.below(i + 1); probe.swap(i, j); }
    probe.truncate(512);
    let probe_x: Vec<f32> = probe.iter().flat_map(|&g| lat[g * din..(g + 1) * din].iter().copied()).collect();
    let mut log = std::fs::File::create(out.join("gv_log.jsonl")).unwrap();
    let t0 = Instant::now();
    for step in 1..=steps {
        let mut x = vec![0.0f32; 2 * BATCH_ROWS * din];
        for r in 0..BATCH_ROWS {
            let row = &rows[rng.below(rows.len())];
            let a = row[rng.below(row.len())];
            let diff: Vec<usize> = row.iter().copied().filter(|&g| g != a && tpl(g) != tpl(a)).collect();
            let pool: Vec<usize> = if diff.is_empty() { row.iter().copied().filter(|&g| g != a).collect() } else { diff };
            let b = pool[rng.below(pool.len())];
            x[r * din..(r + 1) * din].copy_from_slice(&lat[a * din..(a + 1) * din]);
            x[(BATCH_ROWS + r) * din..(BATCH_ROWS + r + 1) * din].copy_from_slice(&lat[b * din..(b + 1) * din]);
        }
        let mut t = Tape::new();
        let l = enc.leaves(&mut t);
        let xv = t.leaf(Tensor::from_slice(&x, 2 * BATCH_ROWS, din));
        let z = Enc::forward(&mut t, &l, xv);
        let vs = [t.slice_reshape(z, 0, BATCH_ROWS, ENC_OUT), t.slice_reshape(z, BATCH_ROWS * ENC_OUT, BATCH_ROWS, ENC_OUT)];
        let inv = invariance(&mut t, &vs, 2, InvReduce::PerDim);
        let s0 = sigreg_sampled(&mut t, &vs[0], SLICES, &mut srng, &grid);
        let s1 = sigreg_sampled(&mut t, &vs[1], SLICES, &mut srng, &grid);
        let sg = t.add(s0, s1);
        let sg = t.scalar_mul(sg, 0.5);
        let lam = t.scalar_mul(sg, LAMBDA);
        let root = t.add(inv, lam);
        let (inv_v, sg_v, loss) = (t.vals[inv.0].data[0], t.vals[sg.0].data[0], t.vals[root.0].data[0]);
        assert!(loss.is_finite(), "non-finite good-view loss at step {step}");
        let g = t.backward(root);
        let grads: Vec<Vec<f32>> = l.iter().map(|v| g.get(*v).data.clone()).collect();
        enc.adam(&grads, 1e-3, step);
        if step == 1 || step % 500 == 0 || step == steps {
            let er = effective_rank(&enc.embed(&probe_x, din), ENC_OUT);
            eprintln!("good-view step {step}: inv {inv_v:.5} sigreg {sg_v:.5} eff_rank {er:.2} | {:.3} s/step", t0.elapsed().as_secs_f32() / step as f32);
            writeln!(log, "{}", serde_json::json!({"step": step, "inv": inv_v, "sigreg": sg_v, "eff_rank": er})).unwrap();
        }
    }
    enc
}


fn auroc(mut p: Vec<(f32, bool)>) -> f64 {
    let (np, nn) = (p.iter().filter(|x| x.1).count() as f64, p.iter().filter(|x| !x.1).count() as f64);
    if np == 0.0 || nn == 0.0 { return f64::NAN; }
    p.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    let (mut i, mut rank_sum) = (0, 0.0f64);
    while i < p.len() {
        let mut k = i;
        while k < p.len() && p[k].0 == p[i].0 { k += 1; }
        let avg = (i + 1 + k) as f64 / 2.0;
        rank_sum += avg * p[i..k].iter().filter(|x| x.1).count() as f64;
        i = k;
    }
    (rank_sum - np * (np + 1.0) / 2.0) / (np * nn)
}

fn mode(counts: &[u32; 6]) -> Option<usize> {
    let mut best: Option<usize> = None;
    for p in 0..6 { if counts[p] > 0 && best.map_or(true, |b| counts[p] > counts[b]) { best = Some(p); } }
    best
}

fn cos_dist(a: &[f32], sum: &[f64]) -> f32 {
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (x, s) in a.iter().zip(sum) { dot += *x as f64 * s; na += (*x as f64).powi(2); nb += s * s; }
    (1.0 - dot / (na.sqrt() * nb.sqrt()).max(1e-12)) as f32
}

fn stat(v: impl Iterator<Item = f32>) -> (f32, f32) {
    let v: Vec<f64> = v.map(|x| x as f64).collect();
    let n = v.len() as f64;
    let mu = v.iter().sum::<f64>() / n;
    let sd = (v.iter().map(|x| (x - mu).powi(2)).sum::<f64>() / n).sqrt().max(1e-6);
    (mu as f32, sd as f32)
}


// ------------------------------------------------------------------ new in FEEL-2

/// Per-event online signals (FEEL-1's, minus LAT-RAW which FEEL-2 does not use).
/// `out` = VAL-ABS (FEEL-1's selected OUT), `val_j` = VAL-J.
struct Sig { lat_gv: f32, mismatch: bool, out: f32, val_j: f32 }

fn signals(ep: &Episode, val_j: &[f32], out: &[f32], gv: &[f32]) -> Vec<Sig> {
    let mut gv_sum = vec![vec![0.0f64; ENC_OUT]; 6 * 3];
    let mut seen = [0usize; 18];
    let mut counts = [[[0u32; 6]; 3]; 6];
    let mut res = Vec::with_capacity(EVENTS);
    for (i, e) in ep.events.iter().enumerate() {
        let cell = e.person * 3 + e.tod;
        let g = &gv[i * ENC_OUT..(i + 1) * ENC_OUT];
        let lat_gv = if seen[cell] == 0 { 0.0 } else { cos_dist(g, &gv_sum[cell]) };
        let mismatch = mode(&counts[e.person][e.tod]).map_or(false, |m| m != e.place);
        res.push(Sig { lat_gv, mismatch, out: out[i], val_j: val_j[i] });
        for (s, x) in gv_sum[cell].iter_mut().zip(g) { *s += *x as f64; }
        seen[cell] += 1;
        counts[e.person][e.tod][e.place] += 1;
    }
    res
}

/// FEEL-1's learned tag (OUT > gate and VAL-J > 0 -> positive, < 0 -> negative).
fn tag_feel1(s: &Sig, thr: f32) -> Option<bool> {
    if s.out > thr && s.val_j > 0.0 { Some(true) } else if s.out > thr && s.val_j < 0.0 { Some(false) } else { None }
}

/// Logistic regression (L2 `l2` on the weights, not the bias; loss = mean BCE + l2/2 |w|^2),
/// full-batch Adam from zeros, step size halving every 500 steps, until |grad| < 1e-4 or 4000 steps.
/// Returns (w, b, final loss, final |grad|, steps).
fn fit_logistic(x: &[f32], y: &[bool], d: usize, l2: f64) -> (Vec<f32>, f32, f64, f64, usize) {
    let n = y.len();
    let (mut w, mut b) = (vec![0.0f64; d], 0.0f64);
    let (mut mw, mut vw, mut mb, mut vb) = (vec![0.0f64; d], vec![0.0f64; d], 0.0f64, 0.0f64);
    let (b1, b2, eps) = (0.9f64, 0.999f64, 1e-8f64);
    let (mut loss, mut gn, mut steps) = (0.0, 0.0, 0);
    let mut z = vec![0.0f64; n];
    for step in 1..=4000usize {
        steps = step;
        for i in 0..n {
            let r = &x[i * d..(i + 1) * d];
            let mut s = b;
            for j in 0..d { s += w[j] * r[j] as f64; }
            z[i] = s;
        }
        let mut gw = vec![0.0f64; d];
        let mut gb = 0.0f64;
        loss = 0.0;
        for i in 0..n {
            let p = 1.0 / (1.0 + (-z[i]).exp());
            let t = y[i] as u8 as f64;
            loss += if y[i] { (1.0 + (-z[i]).exp()).ln() } else { (1.0 + z[i].exp()).ln() };
            let e = (p - t) / n as f64;
            let r = &x[i * d..(i + 1) * d];
            for j in 0..d { gw[j] += e * r[j] as f64; }
            gb += e;
        }
        loss /= n as f64;
        loss += 0.5 * l2 * w.iter().map(|v| v * v).sum::<f64>();
        for j in 0..d { gw[j] += l2 * w[j]; }
        gn = (gw.iter().map(|g| g * g).sum::<f64>() + gb * gb).sqrt();
        if gn < 1e-4 { break; }
        let lr = 0.02 * 0.5f64.powf(step as f64 / 500.0);
        let (c1, c2) = (1.0 - b1.powi(step as i32), 1.0 - b2.powi(step as i32));
        for j in 0..d {
            mw[j] = b1 * mw[j] + (1.0 - b1) * gw[j];
            vw[j] = b2 * vw[j] + (1.0 - b2) * gw[j] * gw[j];
            w[j] -= lr * (mw[j] / c1) / ((vw[j] / c2).sqrt() + eps);
        }
        mb = b1 * mb + (1.0 - b1) * gb;
        vb = b2 * vb + (1.0 - b2) * gb * gb;
        b -= lr * (mb / c1) / ((vb / c2).sqrt() + eps);
    }
    (w.iter().map(|v| *v as f32).collect(), b as f32, loss, gn, steps)
}

fn logits(x: &[f32], d: usize, w: &[f32], b: f32) -> Vec<f32> {
    x.chunks_exact(d).map(|r| b + r.iter().zip(w).map(|(a, c)| a * c).sum::<f32>()).collect()
}

/// Cached FEEL-1 base features (`[latent | VAL-J | LM-SURP]` per event), the first `n` units.
/// Header `{"count":N}`; accepts a longer file when N is a multiple of the unit size (prefix read).
fn read_base_prefix(dir: &Path, label: &str, n: usize, w: usize) -> Vec<Vec<f32>> {
    let p = dir.join(format!("{label}.bin"));
    let b = std::fs::read(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
    let nl = b.iter().position(|&c| c == b'\n').expect("header") + 1;
    let hdr: serde_json::Value = serde_json::from_slice(&b[..nl]).expect("header json");
    let count = hdr["count"].as_u64().expect("count") as usize;
    let unit = EVENTS * w;
    assert!(b.len() == nl + 4 * count && count % unit == 0, "{}: malformed cache", p.display());
    assert!(count / unit >= n, "{}: holds {} units, need {n}", p.display(), count / unit);
    if count / unit != n { eprintln!("{label}: reading the first {n} of {} units (prefix)", count / unit); }
    (0..n).map(|u| b[nl + 4 * u * unit..nl + 4 * (u + 1) * unit].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()).collect()
}

// ---- copied verbatim from feel1.rs (the base pass) ----

const Q_VAL: &str = "Did it go well?";

#[derive(Default)]
struct Timers { latent: Duration, val_j: Duration, surp: Duration, base_events: usize }

/// j = log p(" Yes") − log p(" No") for `Sentence: {event}\nQuestion: {q}\nAnswer:`.
fn judge(lm: &FrozenLm, q: &str, text: &str, yes: u32, no: u32) -> f32 {
    let vocab = lm.model.config.vocab_size.get();
    let p = format!("Sentence: {text}\nQuestion: {q}\nAnswer:");
    let logits = lm.logits_tapped(&lm.encode(&p), &LmInputs::default(), &mut |_, _| {});
    let row = &logits[..vocab];
    let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let lse = m + row.iter().map(|x| (x - m).exp()).sum::<f32>().ln();
    (row[yes as usize] - lse) - (row[no as usize] - lse)
}

/// Base features of one unit, event-major: `[latent dim | VAL-J | LM-SURP]` per event.
fn base_unit(lm: &FrozenLm, ep: &Episode, dim: usize, yes: u32, no: u32, tm: &mut Timers, first: bool) -> Vec<f32> {
    let w = dim + 2;
    let mut out = vec![0.0f32; EVENTS * w];
    // latents, 36 events per packed pass
    let t0 = Instant::now();
    for (ci, chunk) in ep.events.chunks(36).enumerate() {
        let toks: Vec<Vec<u32>> = chunk.iter().map(|e| lm.encode(&e.text)).collect();
        let hid = lm.token_hidden_packed(&toks, LAYER);
        for (k, e) in chunk.iter().enumerate() {
            let t = toks[k].len();
            let idx = lm.encode(e.first_sentence()).len().saturating_sub(1).min(t - 1);
            let at = (ci * 36 + k) * w;
            out[at..at + dim].copy_from_slice(&hid[k][idx * dim..(idx + 1) * dim]);
        }
    }
    tm.latent += t0.elapsed();
    for (i, e) in ep.events.iter().enumerate() {
        let at = i * w + dim;
        let t = Instant::now();
        out[at] = judge(lm, Q_VAL, &e.text, yes, no);
        tm.val_j += t.elapsed();
        let t = Instant::now();
        let toks = lm.encode(&e.text);
        let lp = lm.score(&toks[..1], &[toks[1..].to_vec()], &LmInputs::default())[0];
        out[at + 1] = -lp;
        tm.surp += t.elapsed();
        if first && i % 72 == 0 { eprintln!("example event: {:?} | VAL-J {:.3} LM-SURP {:.3}", e.text, out[at], out[at + 1]); }
    }
    tm.base_events += EVENTS;
    out
}

// ---- end of copy ----

/// Hidden state after block 22 at the last token of the whole event text, per event.
fn full_unit(lm: &FrozenLm, ep: &Episode, dim: usize, tm: &mut Duration, n: &mut usize) -> Vec<f32> {
    let t0 = Instant::now();
    let mut out = vec![0.0f32; EVENTS * dim];
    for (ci, chunk) in ep.events.chunks(36).enumerate() {
        let toks: Vec<Vec<u32>> = chunk.iter().map(|e| lm.encode(&e.text)).collect();
        let hid = lm.token_hidden_packed(&toks, LAYER);
        for (k, _) in chunk.iter().enumerate() {
            let last = toks[k].len() - 1;
            let at = (ci * 36 + k) * dim;
            out[at..at + dim].copy_from_slice(&hid[k][last * dim..(last + 1) * dim]);
        }
    }
    *tm += t0.elapsed();
    *n += EVENTS;
    out
}

/// Questions of one episode, drawn as FEEL-1 draws Test's (salt 0xFE11 = FEEL-1's Test stream; Train uses 0xFE12).
struct Qs { past: Vec<(usize, usize, usize)>, felt: Vec<(usize, bool, usize)> }
fn make_qs(ep: &Episode, salt: u64) -> Qs {
    let mut qrng = SimpleRng::new(mix_seed(ep.seed, salt));
    let past = (0..N_PAST).map(|_| (qrng.below(6), qrng.below(routine::DAYS) + 1, qrng.below(3))).collect();
    let mut felt = Vec::new();
    for p in 0..6 { for valence in [true, false] {
        let gold = ep.events.iter().enumerate().filter(|(_, e)| e.person == p && e.outcome == Some(valence)).map(|(i, _)| i).last();
        if let Some(g) = gold { felt.push((p, valence, g)); }
    } }
    Qs { past, felt }
}

/// Everything needed to score an episode under any keep-policy.
struct Ctx {
    qs: Qs,
    schema: [[usize; 3]; 6],
    ev_at: Vec<Vec<usize>>,
    feat: Vec<[f32; NF]>,
    ptag: Vec<Option<bool>>,
    // FEEL-3: per-event raw logit, valence (VAL-J above its Train median), z(LAT-GV), z(logit), events of each person in step order.
    lg: Vec<f32>,
    pos: Vec<bool>,
    zg: Vec<f32>,
    zl: Vec<f32>,
    by_person: Vec<Vec<usize>>,
}

fn schema_of(ep: &Episode) -> [[usize; 3]; 6] {
    let mut counts = [[[0u32; 6]; 3]; 6];
    for e in &ep.events { counts[e.person][e.tod][e.place] += 1; }
    let mut s = [[0usize; 3]; 6];
    for p in 0..6 { for t in 0..3 { s[p][t] = mode(&counts[p][t]).unwrap(); } }
    s
}

/// `kept[person][step]` = event index if kept: K highest scores per person, ties to the more recent step.
fn keep(ep: &Episode, score: &[f32], k: usize) -> Vec<Vec<Option<usize>>> {
    let mut kept = vec![vec![None; STEPS]; 6];
    for p in 0..6 {
        let mut idx: Vec<usize> = (0..EVENTS).filter(|&i| ep.events[i].person == p).collect();
        idx.sort_by(|&a, &b| score[b].total_cmp(&score[a]).then(ep.events[b].step.cmp(&ep.events[a].step)));
        for &i in idx.iter().take(k) { kept[p][ep.events[i].step] = Some(i); }
    }
    kept
}

/// (past correct per question, felt correct per question) for a kept table and a tag per event.
fn answer(ep: &Episode, cx: &Ctx, kept: &[Vec<Option<usize>>], tags: &[Option<bool>]) -> (Vec<bool>, Vec<bool>) {
    let past = cx.qs.past.iter().map(|&(p, day, t)| {
        let step = (day - 1) * 3 + t;
        let ev = &ep.events[cx.ev_at[p][step]];
        kept[p][step].map_or(cx.schema[p][t], |i| ep.events[i].place) == ev.place
    }).collect();
    let felt = cx.qs.felt.iter().map(|&(p, valence, gold)| {
        (0..STEPS).rev().filter_map(|s| kept[p][s]).find(|&i| tags[i] == Some(valence)) == Some(gold)
    }).collect();
    (past, felt)
}

fn score_w(cx: &Ctx, w: &[f64; NF]) -> Vec<f32> {
    cx.feat.iter().map(|f| (0..NF).map(|j| w[j] as f32 * f[j]).sum()).collect()
}

/// Reward of weights `w` on episodes: mean of pooled PAST-STATE and pooled FELT accuracy at K = 8.
fn reward(eps: &[Episode], cxs: &[Ctx], w: &[f64; NF]) -> f64 {
    let (mut pc, mut pn, mut fc, mut fnn) = (0usize, 0usize, 0usize, 0usize);
    for (ep, cx) in eps.iter().zip(cxs) {
        let kept = keep(ep, &score_w(cx, w), 8);
        let (p, f) = answer(ep, cx, &kept, &cx.ptag);
        pc += p.iter().filter(|&&x| x).count(); pn += p.len();
        fc += f.iter().filter(|&&x| x).count(); fnn += f.len();
    }
    0.5 * (pc as f64 / pn.max(1) as f64 + fc as f64 / fnn.max(1) as f64)
}

fn gauss(rng: &mut SimpleRng) -> f64 {
    let u1 = (rng.next_f32() as f64).max(1e-12);
    let u2 = rng.next_f32() as f64;
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

/// Cross-entropy method over the five weights; diagonal Gaussian. Returns the final mean.
fn cem(eps: &[Episode], cxs: &[Ctx], seed: u64, gens: usize, pop: usize, elite: usize, log: &mut std::fs::File) -> [f64; NF] {
    let mut rng = SimpleRng::new(mix_seed(seed, 0xCE11));
    let (mut mean, mut sd) = ([1.0, 1.0, 0.0, 0.0, 0.0], [1.0f64; NF]);
    for g in 1..=gens {
        bail_if_playing();
        let samples: Vec<[f64; NF]> = (0..pop).map(|_| { let mut s = [0.0; NF]; for j in 0..NF { s[j] = mean[j] + sd[j] * gauss(&mut rng); } s }).collect();
        let rw: Vec<f64> = samples.iter().map(|s| reward(eps, cxs, s)).collect();
        let mut order: Vec<usize> = (0..pop).collect();
        order.sort_by(|&a, &b| rw[b].total_cmp(&rw[a]).then(a.cmp(&b)));
        let el: Vec<&[f64; NF]> = order.iter().take(elite).map(|&i| &samples[i]).collect();
        let (old_mean, old_sd) = (mean, sd);
        for j in 0..NF {
            let m = el.iter().map(|s| s[j]).sum::<f64>() / el.len() as f64;
            let v = el.iter().map(|s| (s[j] - m).powi(2)).sum::<f64>() / el.len() as f64;
            mean[j] = m; sd[j] = v.sqrt().max(1e-6);
        }
        let (best, avg) = (rw[order[0]], rw.iter().sum::<f64>() / pop as f64);
        let elite_avg = order.iter().take(elite).map(|&i| rw[i]).sum::<f64>() / elite as f64;
        writeln!(log, "{}", serde_json::json!({"seed": seed, "gen": g, "best": best, "mean": avg, "elite_mean": elite_avg,
            "sample_mean_w": old_mean, "sample_sd_w": old_sd, "new_mean_w": mean})).unwrap();
        if g == 1 || g % 5 == 0 || g == gens { eprintln!("CEM seed {seed} gen {g}: best {best:.4} mean {avg:.4} w {:?}", mean.map(|x| (x * 1000.0).round() / 1000.0)); }
    }
    mean
}

// ------------------------------------------------------------------ new in FEEL-3

/// Complete `{label}.bin` in the read-only `dir` holding at least `n` units: the first `n` (never written).
fn read_full_complete(dir: &Path, label: &str, n: usize, dim: usize) -> Option<Vec<Vec<f32>>> {
    let b = std::fs::read(dir.join(format!("{label}.bin"))).ok()?;
    let nl = b.iter().position(|&c| c == b'\n')? + 1;
    let hdr: serde_json::Value = serde_json::from_slice(&b[..nl]).ok()?;
    let count = hdr["count"].as_u64()? as usize;
    let unit = EVENTS * dim;
    if b.len() != nl + 4 * count || count % unit != 0 || count / unit < n { return None; }
    drop(b);
    eprintln!("{label}: read from {} (no LM pass)", dir.display());
    Some(read_base_prefix(dir, label, n, dim))
}

const NP: usize = 15; // w[7], u[7], theta
type OnP = [f64; NP];
const ONLINE_INIT: OnP = [1.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];

/// Tag of each event under threshold `theta`: logit > theta, valence from VAL-J.
fn tags_at(cx: &Ctx, theta: f64) -> Vec<Option<bool>> {
    cx.lg.iter().zip(&cx.pos).map(|(&l, &p)| if (l as f64) > theta { Some(p) } else { None }).collect()
}

/// RL-ONLINE's kept table: events arrive in step order; the chain of a person holds at most `k`; when a new
/// event makes it k + 1 the lowest-scoring entry (ties: the older) is dropped, scores over all k + 1 entries now.
fn online_keep(ep: &Episode, cx: &Ctx, k: usize, p: &OnP) -> Vec<Vec<Option<usize>>> {
    let coef: Vec<f64> = (0..7).map(|j| p[j] + (k as f64 - 8.0) / 8.0 * p[7 + j]).collect();
    let theta = p[14];
    let mut kept = vec![vec![None; STEPS]; 6];
    for person in 0..6 {
        let mut chain: Vec<usize> = Vec::with_capacity(k + 1);
        for &i in &cx.by_person[person] {
            chain.push(i);
            if chain.len() <= k { continue; }
            let now = ep.events[i].step;
            // latest negative / positive tagged entry (chain is in step order).
            let (mut ln, mut lp) = (usize::MAX, usize::MAX);
            for &e in &chain {
                if (cx.lg[e] as f64) > theta { if cx.pos[e] { lp = e } else { ln = e } }
            }
            let mut worst: Option<(usize, f64)> = None; // (position in chain, score)
            for (pos_in, &e) in chain.iter().enumerate() {
                let tagged = (cx.lg[e] as f64) > theta;
                let f = [cx.zg[e] as f64, cx.zl[e] as f64, (tagged && !cx.pos[e]) as u8 as f64, (tagged && cx.pos[e]) as u8 as f64,
                    (now - ep.events[e].step) as f64 / STEPS as f64, (e == ln) as u8 as f64, (e == lp) as u8 as f64];
                let sc: f64 = (0..7).map(|j| coef[j] * f[j]).sum();
                // strictly lower score replaces; on a tie the earlier (older) chain position is kept as the one to drop.
                if worst.map_or(true, |(_, w)| sc < w) { worst = Some((pos_in, sc)); }
            }
            chain.remove(worst.unwrap().0);
        }
        for &i in &chain { kept[person][ep.events[i].step] = Some(i); }
    }
    kept
}

/// Train/Test reward of RL-ONLINE parameters: mean over K of the combined score (pooled PAST-STATE and pooled FELT accuracy).
fn reward_online(eps: &[Episode], cxs: &[Ctx], p: &OnP) -> f64 {
    let mut tot = 0.0;
    for &k in &KS {
        let (mut pc, mut pn, mut fc, mut fnn) = (0usize, 0usize, 0usize, 0usize);
        for (ep, cx) in eps.iter().zip(cxs) {
            let kept = online_keep(ep, cx, k, p);
            let (a, f) = answer(ep, cx, &kept, &tags_at(cx, p[14]));
            pc += a.iter().filter(|&&x| x).count(); pn += a.len();
            fc += f.iter().filter(|&&x| x).count(); fnn += f.len();
        }
        tot += 0.5 * (pc as f64 / pn.max(1) as f64 + fc as f64 / fnn.max(1) as f64);
    }
    tot / KS.len() as f64
}

/// CEM over the 15 RL-ONLINE parameters; diagonal Gaussian; the population is evaluated in parallel
/// (sampling is sequential and results are collected in order, so the outcome does not depend on thread count).
fn cem_online(eps: &[Episode], cxs: &[Ctx], seed: u64, gens: usize, pop: usize, elite: usize, log: &mut std::fs::File) -> OnP {
    let mut rng = SimpleRng::new(mix_seed(seed, 0x0E11));
    let (mut mean, mut sd) = (ONLINE_INIT, [1.0f64; NP]);
    sd[14] = 5.0;
    for g in 1..=gens {
        bail_if_playing();
        let t0 = Instant::now();
        let samples: Vec<OnP> = (0..pop).map(|_| { let mut s = [0.0; NP]; for j in 0..NP { s[j] = mean[j] + sd[j] * gauss(&mut rng); } s }).collect();
        let rw: Vec<f64> = samples.par_iter().map(|s| reward_online(eps, cxs, s)).collect();
        let mut order: Vec<usize> = (0..pop).collect();
        order.sort_by(|&a, &b| rw[b].total_cmp(&rw[a]).then(a.cmp(&b)));
        let el: Vec<&OnP> = order.iter().take(elite).map(|&i| &samples[i]).collect();
        let (old_mean, old_sd) = (mean, sd);
        for j in 0..NP {
            let m = el.iter().map(|s| s[j]).sum::<f64>() / el.len() as f64;
            let v = el.iter().map(|s| (s[j] - m).powi(2)).sum::<f64>() / el.len() as f64;
            mean[j] = m; sd[j] = v.sqrt().max(1e-6);
        }
        let (best, avg) = (rw[order[0]], rw.iter().sum::<f64>() / pop as f64);
        let elite_avg = order.iter().take(elite).map(|&i| rw[i]).sum::<f64>() / elite as f64;
        let secs = t0.elapsed().as_secs_f64();
        writeln!(log, "{}", serde_json::json!({"seed": seed, "gen": g, "best": best, "mean": avg, "elite_mean": elite_avg, "secs": secs,
            "sample_mean": old_mean, "sample_sd": old_sd, "new_mean": mean})).unwrap();
        if g == 1 || g % 5 == 0 || g == gens { eprintln!("ONLINE CEM seed {seed} gen {g}: best {best:.4} mean {avg:.4} theta {:.3} | {secs:.2} s/gen", mean[14]); }
    }
    mean
}

/// Self-check of the online simulation: K >= 36 keeps every event; w = (0,0,0,0,-1,0,0), u = 0 keeps exactly
/// the K most recent per person (RECENT's kept set), at every K tried and any theta.
fn self_check(eps: &[Episode], cxs: &[Ctx]) -> String {
    let (mut n_all, mut n_recent, mut bad) = (0usize, 0usize, 0usize);
    let rec: OnP = { let mut r = [0.0; NP]; r[4] = -1.0; r };
    let mut rand_p = ONLINE_INIT;
    rand_p[0] = 0.7; rand_p[2] = -1.3; rand_p[7] = 0.5; rand_p[14] = 0.4;
    for (ep, cx) in eps.iter().zip(cxs) {
        let recent: Vec<f32> = ep.events.iter().map(|e| e.step as f32).collect();
        for k in [36usize, 40] {
            for p in [&ONLINE_INIT, &rec, &rand_p] {
                let kept = online_keep(ep, cx, k, p);
                n_all += 1;
                if kept.iter().flatten().filter(|x| x.is_some()).count() != EVENTS { bad += 1; }
            }
        }
        for k in [1usize, 4, 8, 12, 20] {
            for theta in [-3.0, 0.0, 2.5] {
                let mut p = rec; p[14] = theta;
                n_recent += 1;
                if online_keep(ep, cx, k, &p) != keep(ep, &recent, k) { bad += 1; }
            }
        }
        // Chain-size invariant at random parameters: never more than k per person, exactly min(k, 36).
        for k in [4usize, 8, 12] {
            let kept = online_keep(ep, cx, k, &rand_p);
            if kept.iter().any(|r| r.iter().flatten().count() != k) { bad += 1; }
        }
    }
    format!("SELF-CHECK online simulation: K>=36 keeps all ({n_all} cases) | w=(0,0,0,0,-1,0,0),u=0 equals RECENT's kept set ({n_recent} cases) | failures {bad} -> {}\n", if bad == 0 { "PASS" } else { "FAIL" })
}

fn main() {
    let v: Vec<String> = std::env::args().skip(1).collect();
    let val = |k: &str| v.iter().position(|a| a == k).and_then(|i| v.get(i + 1).cloned());
    let num = |k: &str, d: usize| val(k).map_or(d, |x| x.parse().unwrap());
    let out = PathBuf::from(val("--out").expect("--out"));
    let f2dir = PathBuf::from(val("--feel2-dir").unwrap_or_else(|| "benchmarks/feel2".into()));
    let f1dir = PathBuf::from(val("--feel1-dir").unwrap_or_else(|| "benchmarks/feel1".into()));
    std::fs::create_dir_all(&out).unwrap();
    for d in [&f1dir, &f2dir] { assert!(out.canonicalize().unwrap() != d.canonicalize().unwrap_or_default(), "--out must not be a read-only source dir"); }
    std::fs::create_dir_all(&out).unwrap();
    let (n_train, n_test, gv_steps, n_sel) = (num("--train-episodes", 40), num("--test-episodes", 60), num("--gv-steps", 3000), num("--select-episodes", 10));
    let variety = num("--variety", 1);
    assert!(variety <= routine::MAX_VARIETY, "--variety 0|1");
    let (gens, pop, elite) = (num("--probe-gens", 40), num("--probe-pop", 64), num("--probe-elite", 16));
    let (ogens, opop, oelite) = (num("--cem-gens", 60), num("--cem-pop", 128), num("--cem-elite", 24));

    let name = "HuggingFaceTB/SmolLM2-360M";
    let snap = hf_cache_snapshot(name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let lm = FrozenLm { model: load_hf_llama_family_bf16(&snap, 4096, None).unwrap(), tok, name: name.into() };
    let dim = lm.model.config.model_dim.get();
    let (yes, no) = (lm.encode(" Yes"), lm.encode(" No"));
    assert!(yes.len() == 1 && no.len() == 1, "\" Yes\"/\" No\" must be single tokens: {yes:?} {no:?}");
    let (yes, no) = (yes[0], no[0]);

    let train_eps = routine::build_split_v(n_train, 1, Split::Train, variety);
    let test_eps = routine::build_split(n_test, 0, Split::Test);
    let n_sel = n_sel.min(train_eps.len());

    // Train: level 0 reads FEEL-1/FEEL-2's caches; level 1 computes both passes here. Test: read only.
    let (mut tm, mut full_tm, mut full_n) = (Timers::default(), Duration::ZERO, 0usize);
    let (base_train, full_train) = if variety == 0 {
        let b = read_base_prefix(&f1dir, "base_train", n_train, dim + 2);
        let f = match read_full_complete(&f2dir, "full_train", n_train, dim) { Some(x) => x,
            None => { let mut c = |_: usize, ep: &Episode| full_unit(&lm, ep, dim, &mut full_tm, &mut full_n); cached_pass(&train_eps, dim, &out, "full_train", &mut c) } };
        (b, f)
    } else {
        let b = { let mut c = |ui: usize, ep: &Episode| base_unit(&lm, ep, dim, yes, no, &mut tm, ui == 0); cached_pass(&train_eps, dim + 2, &out, "base_train_v1", &mut c) };
        let f = { let mut c = |_: usize, ep: &Episode| full_unit(&lm, ep, dim, &mut full_tm, &mut full_n); cached_pass(&train_eps, dim, &out, "full_train_v1", &mut c) };
        (b, f)
    };
    let base_test = read_base_prefix(&f1dir, "base_test", n_test, dim + 2);
    let full_test = read_full_complete(&f2dir, "full_test", n_test, dim).expect("full_test.bin (read-only) is required in --feel2-dir");
    let m = |d: Duration, n: usize| d.as_secs_f64() / n.max(1) as f64;
    let timing = format!("variety {variety} | Train base-pass events computed this run: {} | s/event: latent {:.4} | VAL-J {:.4} | LM-SURP {:.4} | base total {:.4}\nTrain whole-text pass events computed this run: {full_n} | s/event {:.4}\n",
        tm.base_events, m(tm.latent, tm.base_events), m(tm.val_j, tm.base_events), m(tm.surp, tm.base_events), m(tm.latent + tm.val_j + tm.surp, tm.base_events), m(full_tm, full_n));
    std::fs::write(out.join("timing.txt"), &timing).unwrap();
    eprint!("{timing}");

    // Unpack base: latent (first-sentence, z-scored below), VAL-J.
    let unpack = |raw: &[f32]| -> (Vec<f32>, Vec<f32>) {
        let w = dim + 2;
        let (mut lat, mut vj) = (Vec::with_capacity(EVENTS * dim), Vec::new());
        for r in raw.chunks_exact(w) { lat.extend_from_slice(&r[..dim]); vj.push(r[dim]); }
        (lat, vj)
    };
    let mut tr: Vec<(Vec<f32>, Vec<f32>)> = base_train.iter().map(|r| unpack(r)).collect();
    let mut te: Vec<(Vec<f32>, Vec<f32>)> = base_test.iter().map(|r| unpack(r)).collect();

    // FEEL-1's OUT = VAL-ABS: |VAL-J - median over the selection episodes|, gate threshold on the same events.
    let sel_label: Vec<bool> = train_eps[..n_sel].iter().flat_map(|e| e.events.iter().map(|x| x.outcome.is_some())).collect();
    let sel_val: Vec<f32> = tr[..n_sel].iter().flat_map(|f| f.1.iter().copied()).collect();
    let val_median_sel = median(&sel_val);
    let sel_out: Vec<f32> = sel_val.iter().map(|v| (v - val_median_sel).abs()).collect();
    let (thr, thr_ba) = best_threshold(&sel_out, &sel_label);
    let au_sel = auroc(sel_out.iter().copied().zip(sel_label.iter().copied()).collect());
    eprintln!("VAL-ABS on {n_sel} selection episodes: AUROC {au_sel:.3}; gate OUT > {thr:.4} (balanced accuracy {thr_ba:.3})");
    let vabs = |vj: &[f32]| -> Vec<f32> { vj.iter().map(|v| (v - val_median_sel).abs()).collect() };
    // Valence tag of the probe arms: VAL-J against its median over ALL Train events.
    let val_median_train = median(&tr.iter().flat_map(|f| f.1.iter().copied()).collect::<Vec<_>>());

    // z-score first-sentence latents with Train statistics (as feel1), encoder, LAT-GV.
    let n_ev = (tr.len() * EVENTS) as f64;
    let (mut mu, mut sd) = (vec![0.0f64; dim], vec![0.0f64; dim]);
    for f in &tr { for r in f.0.chunks_exact(dim) { for j in 0..dim { mu[j] += r[j] as f64; sd[j] += (r[j] as f64).powi(2); } } }
    for j in 0..dim { mu[j] /= n_ev; sd[j] = (sd[j] / n_ev - mu[j] * mu[j]).max(0.0).sqrt(); }
    let floor = 1e-3 * sd.iter().cloned().fold(0.0, f64::max);
    for f in tr.iter_mut().chain(te.iter_mut()) { for r in f.0.chunks_exact_mut(dim) { for j in 0..dim { r[j] = ((r[j] as f64 - mu[j]) / sd[j].max(floor)) as f32; } } }
    let tr_lat: Vec<f32> = tr.iter().flat_map(|f| f.0.iter().copied()).collect();
    let enc = train_encoder(&tr_lat, &train_eps, dim, gv_steps, &out);
    let tr_gv: Vec<Vec<f32>> = tr.iter().map(|f| enc.embed(&f.0, dim)).collect();
    let te_gv: Vec<Vec<f32>> = te.iter().map(|f| enc.embed(&f.0, dim)).collect();
    let tr_sig: Vec<Vec<Sig>> = train_eps.iter().zip(&tr).zip(&tr_gv).map(|((e, f), g)| signals(e, &f.1, &vabs(&f.1), g)).collect();
    let te_sig: Vec<Vec<Sig>> = test_eps.iter().zip(&te).zip(&te_gv).map(|((e, f), g)| signals(e, &f.1, &vabs(&f.1), g)).collect();
    let st_gv = stat(tr_sig.iter().flatten().map(|s| s.lat_gv));
    let st_out = stat(tr_sig.iter().flatten().map(|s| s.out));
    eprintln!("Train signal stats (mean, std): LAT-GV {st_gv:?} VAL-ABS {st_out:?}");

    // OUT-PROBE: logistic regression on the whole-text hidden state, Train statistics, L2 1e-3.
    let (mut pmu, mut psd) = (vec![0.0f64; dim], vec![0.0f64; dim]);
    for u in &full_train { for r in u.chunks_exact(dim) { for j in 0..dim { pmu[j] += r[j] as f64; psd[j] += (r[j] as f64).powi(2); } } }
    for j in 0..dim { pmu[j] /= n_ev; psd[j] = (psd[j] / n_ev - pmu[j] * pmu[j]).max(0.0).sqrt(); }
    let pfloor = 1e-3 * psd.iter().cloned().fold(0.0, f64::max);
    let pz = |u: &[f32]| -> Vec<f32> { u.chunks_exact(dim).flat_map(|r| (0..dim).map(move |j| r[j])).enumerate().map(|(k, x)| ((x as f64 - pmu[k % dim]) / psd[k % dim].max(pfloor)) as f32).collect() };
    let xtr: Vec<Vec<f32>> = full_train.iter().map(|u| pz(u)).collect();
    let xte: Vec<Vec<f32>> = full_test.iter().map(|u| pz(u)).collect();
    let xall: Vec<f32> = xtr.iter().flatten().copied().collect();
    let yall: Vec<bool> = train_eps.iter().flat_map(|e| e.events.iter().map(|x| x.outcome.is_some())).collect();
    let t0 = Instant::now();
    let (pw, pb, ploss, pgn, psteps) = fit_logistic(&xall, &yall, dim, 1e-3);
    eprintln!("OUT-PROBE: {psteps} steps, loss {ploss:.5}, |grad| {pgn:.2e} ({:.1}s)", t0.elapsed().as_secs_f32());
    let lg_tr: Vec<Vec<f32>> = xtr.iter().map(|x| logits(x, dim, &pw, pb)).collect();
    let lg_te: Vec<Vec<f32>> = xte.iter().map(|x| logits(x, dim, &pw, pb)).collect();
    let st_lg = stat(lg_tr.iter().flatten().copied());

    // Contexts: features [z(LAT-GV), z(logit), p*neg, p*pos, step/36] and the probe's tags.
    let ctx = |eps: &[Episode], sg: &[Vec<Sig>], lg: &[Vec<f32>], salt: u64| -> Vec<Ctx> {
        eps.iter().enumerate().map(|(ui, ep)| {
            let mut ev_at = vec![vec![0usize; STEPS]; 6];
            for (i, e) in ep.events.iter().enumerate() { ev_at[e.person][e.step] = i; }
            let (mut feat, mut ptag) = (Vec::new(), Vec::new());
            let (mut pos_v, mut zg_v, mut zl_v) = (Vec::new(), Vec::new(), Vec::new());
            for (i, e) in ep.events.iter().enumerate() {
                let s = &sg[ui][i];
                let p = 1.0 / (1.0 + (-lg[ui][i]).exp());
                let pos = s.val_j > val_median_train;
                feat.push([(s.lat_gv - st_gv.0) / st_gv.1, (lg[ui][i] - st_lg.0) / st_lg.1, if pos { 0.0 } else { p }, if pos { p } else { 0.0 }, e.step as f32 / STEPS as f32]);
                ptag.push(if p > 0.5 { Some(pos) } else { None });
                pos_v.push(pos); zg_v.push(feat[i][0]); zl_v.push(feat[i][1]);
            }
            let by_person: Vec<Vec<usize>> = (0..6).map(|p| { let mut v: Vec<usize> = (0..EVENTS).filter(|&i| ep.events[i].person == p).collect(); v.sort_by_key(|&i| ep.events[i].step); v }).collect();
            Ctx { qs: make_qs(ep, salt), schema: schema_of(ep), ev_at, feat, ptag, lg: lg[ui].clone(), pos: pos_v, zg: zg_v, zl: zl_v, by_person }
        }).collect()
    };
    let cx_tr = ctx(&train_eps, &tr_sig, &lg_tr, 0xFE12);
    let cx_te = ctx(&test_eps, &te_sig, &lg_te, 0xFE11);

    // RL: CEM, three seeds.
    let hand = [1.0, 1.0, 0.0, 0.0, 0.0];
    let hand_reward = reward(&train_eps, &cx_tr, &hand);
    eprintln!("HAND-PROBE Train reward (K=8): {hand_reward:.4}");
    let mut rl_log = std::fs::File::create(out.join("rl_log.jsonl")).unwrap();
    let mut runs: Vec<(u64, [f64; NF], f64)> = Vec::new();
    for seed in 0..3u64 {
        let w = cem(&train_eps, &cx_tr, seed, gens, pop, elite, &mut rl_log);
        let r = reward(&train_eps, &cx_tr, &w);
        eprintln!("CEM seed {seed}: final weights {w:?} Train reward {r:.4}");
        runs.push((seed, w, r));
    }
    // Highest Train reward; ties to the lower seed.
    let best_run = runs.iter().fold(&runs[0], |b, r| if r.2 > b.2 { r } else { b }).clone();
    let rl_w = best_run.1;

    // RL-ONLINE: CEM, three seeds, on the same Train contexts.
    let sc_line = self_check(&test_eps, &cx_te);
    eprint!("{sc_line}");
    assert!(sc_line.contains("PASS"), "self-check failed");
    let online_init_reward = reward_online(&train_eps, &cx_tr, &ONLINE_INIT);
    eprintln!("RL-ONLINE init-mean Train reward: {online_init_reward:.4}");
    let mut on_log = std::fs::File::create(out.join("rl_online_log.jsonl")).unwrap();
    let mut on_runs: Vec<(u64, OnP, f64)> = Vec::new();
    let t_on = Instant::now();
    for seed in 0..3u64 {
        let w = cem_online(&train_eps, &cx_tr, seed, ogens, opop, oelite, &mut on_log);
        let r = reward_online(&train_eps, &cx_tr, &w);
        eprintln!("ONLINE CEM seed {seed}: final {w:?} Train reward {r:.4}");
        on_runs.push((seed, w, r));
    }
    let on_secs = t_on.elapsed().as_secs_f64();
    let on_best = on_runs.iter().fold(&on_runs[0], |b, r| if r.2 > b.2 { r } else { b }).clone();
    let on_p = on_best.1;

    // Evaluate on Test.
    let mut rows = std::fs::File::create(out.join("rows.jsonl")).unwrap();
    for (ui, ep) in test_eps.iter().enumerate() {
        let (cx, sg) = (&cx_te[ui], &te_sig[ui]);
        let truth: Vec<Option<bool>> = ep.events.iter().map(|e| e.outcome).collect();
        let f1tag: Vec<Option<bool>> = sg.iter().map(|s| tag_feel1(s, thr)).collect();
        let zs = |s: &Sig| (s.lat_gv - st_gv.0) / st_gv.1 + (s.out - st_out.0) / st_out.1;
        let scores: [(&str, Vec<f32>, &Vec<Option<bool>>); 6] = [
            ("RECENT", ep.events.iter().map(|e| e.step as f32).collect(), &truth),
            ("LAT-GV+OUT", sg.iter().map(zs).collect(), &f1tag),
            ("HAND-PROBE", score_w(cx, &hand), &cx.ptag),
            ("RL-PROBE", score_w(cx, &rl_w), &cx.ptag),
            ("SYM", ep.events.iter().zip(sg).map(|(e, s)| s.mismatch as u8 as f32 + has_clause(&e.text) as u8 as f32).collect(), &truth),
            ("ORACLE", ep.events.iter().map(|e| e.deviation as u8 as f32 + e.outcome.is_some() as u8 as f32).collect(), &truth),
        ];
        let mut arms: Vec<(String, (Vec<bool>, Vec<bool>))> = Vec::new();
        arms.push(("SCHEMA-ONLY".into(), answer(ep, cx, &vec![vec![None; STEPS]; 6], &truth)));
        arms.push(("ALL".into(), answer(ep, cx, &keep(ep, &scores[0].1, STEPS), &truth)));
        for (n, sc, tg) in &scores { for &k in &KS { arms.push((format!("{n}@K{k}"), answer(ep, cx, &keep(ep, sc, k), tg))); } }
        let on_tags = tags_at(cx, on_p[14]);
        for &k in &KS { arms.push((format!("RL-ONLINE@K{k}"), answer(ep, cx, &online_keep(ep, cx, k, &on_p), &on_tags))); }
        for (qi, &(p, day, t)) in cx.qs.past.iter().enumerate() {
            let ev = &ep.events[cx.ev_at[p][(day - 1) * 3 + t]];
            let correct: serde_json::Map<String, serde_json::Value> = arms.iter().map(|(n, a)| (n.clone(), serde_json::Value::Bool(a.0[qi]))).collect();
            writeln!(rows, "{}", serde_json::json!({"unit": ui, "kind": "PAST", "person": p, "day": day, "tod": t, "is_deviation": ev.deviation,
                "has_outcome": ev.outcome.is_some(), "heldout_template": ev.heldout_template(), "correct": correct})).unwrap();
        }
        for (qi, &(p, valence, gold)) in cx.qs.felt.iter().enumerate() {
            let correct: serde_json::Map<String, serde_json::Value> = arms.iter().map(|(n, a)| (n.clone(), serde_json::Value::Bool(a.1[qi]))).collect();
            writeln!(rows, "{}", serde_json::json!({"unit": ui, "kind": "FELT", "person": p, "valence": if valence { "positive" } else { "negative" },
                "heldout_clause": ep.events[gold].heldout_clause(), "correct": correct})).unwrap();
        }
    }

    // signals.txt
    let ev_sig: Vec<(&routine::Event, &Sig, f32)> = test_eps.iter().zip(&te_sig).zip(&lg_te).flat_map(|((e, s), l)| e.events.iter().zip(s).zip(l).map(|((e, s), l)| (e, s, *l))).collect();
    let mut s = format!("FEEL-4 signals | variety {variety} | Test seed 0 | {} units, {} events | train {} units (seed 1), {gv_steps} good-view steps\n", test_eps.len(), ev_sig.len(), train_eps.len());
    let sel = |f: &dyn Fn(&(&routine::Event, &Sig, f32)) -> bool, sc: &dyn Fn(&(&routine::Event, &Sig, f32)) -> f32, lab: &dyn Fn(&routine::Event) -> bool| -> (f64, usize) {
        let p: Vec<(f32, bool)> = ev_sig.iter().filter(|x| f(x)).map(|x| (sc(x), lab(x.0))).collect();
        (auroc(p.clone()), p.len())
    };
    let all = |_: &(&routine::Event, &Sig, f32)| true;
    let held_tpl = |x: &(&routine::Event, &Sig, f32)| x.0.heldout_template();
    let held_clause = |x: &(&routine::Event, &Sig, f32)| x.0.outcome.is_none() || x.0.heldout_clause();
    let held_clause_out = |x: &(&routine::Event, &Sig, f32)| x.0.heldout_clause();
    let dev = |e: &routine::Event| e.deviation;
    let has_out = |e: &routine::Event| e.outcome.is_some();
    let (a, na) = sel(&all, &|x| x.1.lat_gv, &dev);
    let (h, nh) = sel(&held_tpl, &|x| x.1.lat_gv, &dev);
    s += &format!("VALIDITY LAT-GV vs deviation: all events {a:.3} (n {na}) | held-out-template events {h:.3} (n {nh})  [FEEL-1: 0.862 / 0.713; need within 0.02 of 0.862]\n");
    let (a, na) = sel(&all, &|x| x.1.mismatch as u8 as f32, &dev);
    s += &format!("AUROC SYM mismatch vs deviation: all events {a:.3} (n {na})\n");
    let (a, na) = sel(&all, &|x| x.1.out, &has_out);
    s += &format!("AUROC VAL-ABS (FEEL-1's OUT, median over {n_sel} selection episodes {val_median_sel:.4}) vs has-outcome: Test all {a:.3} (n {na}); selection-episode Train {au_sel:.3}; gate > {thr:.4}\n");
    let oc = |x: &(&routine::Event, &Sig, f32)| x.0.outcome.is_some();
    let (a, na) = sel(&oc, &|x| x.1.val_j, &|e| e.outcome == Some(true));
    let (h, nh) = sel(&held_clause_out, &|x| x.1.val_j, &|e| e.outcome == Some(true));
    s += &format!("AUROC VAL-J vs valence (outcome events): all {a:.3} (n {na}) | held-out-clause events {h:.3} (n {nh}); Train median VAL-J {val_median_train:.4}\n");
    let tr_lab: Vec<(f32, bool)> = lg_tr.iter().flatten().copied().zip(yall.iter().copied()).collect();
    let (a, na) = sel(&all, &|x| x.2, &has_out);
    let (h, nh) = sel(&held_clause, &|x| x.2, &has_out);
    s += &format!("AUROC OUT-PROBE vs has-outcome: Train {:.3} (n {}, in-sample) | Test all events {a:.3} (n {na}) | Test no-outcome + held-out-clause events {h:.3} (n {nh})\n", auroc(tr_lab), yall.len());
    let (tp, tn, nn_, np_) = ev_sig.iter().fold((0, 0, 0, 0), |c, x| { let pr = x.2 > 0.0; if x.0.outcome.is_some() { (c.0 + pr as usize, c.1, c.2, c.3 + 1) } else { (c.0, c.1 + (!pr) as usize, c.2 + 1, c.3) } });
    s += &format!("OUT-PROBE Test accuracy at p > 0.5: has-outcome events {:.3} (n {np_}), no-outcome events {:.3} (n {nn_}); fit: {psteps} steps, loss {ploss:.5}, |grad| {pgn:.2e}\n", tp as f64 / np_.max(1) as f64, tn as f64 / nn_.max(1) as f64);
    s += &format!("features: [z(LAT-GV), z(OUT-PROBE logit), p*1[neg], p*1[pos], step/36]; Train stats LAT-GV {st_gv:?} logit {st_lg:?}\n");
    s += &format!("Train reward (mean of PAST-STATE and FELT accuracy, K=8, {} Train episodes): HAND-PROBE {:?} = {hand_reward:.4}\n", train_eps.len(), hand);
    for (seed, w, r) in &runs { s += &format!("CEM seed {seed}: weights {:?} Train reward {r:.4}{}\n", w.map(|x| (x * 10000.0).round() / 10000.0), if *seed == best_run.0 { "  <- RL-PROBE" } else { "" }); }
    s += &format!("CEM: population {pop}, elite {elite}, {gens} generations\n");
    s += "RL-PROBE above = FEEL-2's procedure (K = 8, 5 weights; must reproduce FEEL-2's Test table)\n";
    s += &format!("RL-ONLINE features: [z(LAT-GV), z(logit), tagged neg, tagged pos, age/36, latest neg-tagged in chain, latest pos-tagged in chain]; score = w.f + ((K-8)/8) u.f; drop lowest, ties drop older\n");
    s += &format!("RL-ONLINE Train reward (mean over K in {{4,8,12}} of combined) of the init mean w=(1,1,0,0,-1,0,0) u=0 theta=0: {online_init_reward:.4}\n");
    let r4 = |x: f64| (x * 10000.0).round() / 10000.0;
    for (seed, p, r) in &on_runs {
        s += &format!("RL-ONLINE CEM seed {seed}: w {:?} u {:?} theta {:.4} Train reward {r:.4}{}\n", p[..7].iter().map(|&x| r4(x)).collect::<Vec<_>>(), p[7..14].iter().map(|&x| r4(x)).collect::<Vec<_>>(), p[14], if *seed == on_best.0 { "  <- RL-ONLINE" } else { "" });
    }
    s += &format!("RL-ONLINE CEM: population {opop}, elite {oelite}, {ogens} generations, 3 seeds, {:.1}s total ({:.2} s/generation); RL-PROBE CEM: population {pop}, elite {elite}, {gens} generations\n", on_secs, on_secs / (3 * ogens).max(1) as f64);
    s += &format!("RL-ONLINE theta per seed: {:?} (spread {:.3})\n", on_runs.iter().map(|r| r4(r.1[14])).collect::<Vec<_>>(),
        on_runs.iter().map(|r| r.1[14]).fold(f64::NEG_INFINITY, f64::max) - on_runs.iter().map(|r| r.1[14]).fold(f64::INFINITY, f64::min));
    for (lab, th) in [("learned theta", on_p[14]), ("theta = 0", 0.0)] {
        let (mut ft, mut nn, mut ms, mut no, mut fth, mut nnh) = (0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
        for x in &ev_sig {
            let tagged = (x.2 as f64) > th;
            if x.0.outcome.is_some() { no += 1; ms += (!tagged) as usize; }
            else { nn += 1; ft += tagged as usize; if x.0.heldout_template() { nnh += 1; fth += tagged as usize; } }
        }
        s += &format!("RL-ONLINE tags at {lab} ({th:.4}): false-tag rate on Test no-outcome events {:.3} (n {nn}) | on held-out-template no-outcome events {:.3} (n {nnh}) | miss rate on Test outcome events {:.3} (n {no})  [FEEL-3 level 0: 0.119 overall]\n",
            ft as f64 / nn.max(1) as f64, fth as f64 / nnh.max(1) as f64, ms as f64 / no.max(1) as f64);
    }
    for (seed, p, _) in &on_runs {
        let (mut ft, mut nn, mut fth, mut nnh) = (0usize, 0usize, 0usize, 0usize);
        for x in ev_sig.iter().filter(|x| x.0.outcome.is_none()) { let t = (x.2 as f64) > p[14]; nn += 1; ft += t as usize; if x.0.heldout_template() { nnh += 1; fth += t as usize; } }
        s += &format!("RL-ONLINE seed {seed} (theta {:.4}): false-tag rate overall {:.3} | held-out template {:.3}\n", p[14], ft as f64 / nn.max(1) as f64, fth as f64 / nnh.max(1) as f64);
    }
    s += &sc_line;
    std::fs::write(out.join("signals.txt"), &s).unwrap();
    print!("{s}");
}
