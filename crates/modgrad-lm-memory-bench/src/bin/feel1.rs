//! FEEL-1 (docs/design/feel1-surprise.md): feeling-gated episodic retention in the
//! ROUTINE world. Reader-free: every arm answers from what it kept plus the schema.
//!
//!   MODGRAD_BACKEND=cpu feel1 --out DIR [--train-episodes 40] [--test-episodes 60] [--gv-steps 3000]
//!
//! World (`modgrad_lm_memory_bench::routine`): 6 people, 6 places, 12 days × 3 times of
//! day, one event per person per step (216 per episode); a usual place per (person, time of
//! day); 20% deviations; 25% outcome clauses. Train seed 1, Test seed 0, held-out event
//! template and clause in Test only.
//!
//! Memory: one chain per person (every event written, budget K of 36 entries kept) plus an
//! unbudgeted schema (counts per (person, time of day, place); answer = the mode, ties to the
//! lower place index). PAST-STATE answers with the kept entry's place for the step, else the
//! schema's mode (final counts); FELT answers with the latest kept entry carrying the asked
//! valence tag.
//!
//! LM pass (SmolLM2-360M, frozen, loaded as rw3b_judge), cached per unit in DIR (a JSON header
//! line `{"count":N}`, then N little-endian f32; per-unit checkpoint `*_{units}.part`; a stop
//! (dota2 running, exit 3) resumes on rerun):
//! - `base_{train,test}.bin`, event-major `[latent 960 | VAL-J | LM-SURP]`:
//!   latent = hidden state after block 22 (LAYER = 21) at the last token of the event's first
//!   sentence (text up to its first full stop; `token_hidden_packed`, 36 events per pass);
//!   VAL-J = j for `Sentence: {event}\nQuestion: Did it go well?\nAnswer:`, j = log p(" Yes") −
//!   log p(" No") (`logits_tapped`);
//!   LM-SURP = minus the mean per-token log-probability of the event text with no context, by one
//!   `FrozenLm::score(&toks[..1], &[toks[1..]])` call (the first token is the prompt, not scored; no BOS).
//! - Outcome-presence signal OUT, selected on Train only (amendment 1): candidates (a) OUT-J
//!   (q = "Does this sentence say how it went?"), (b) OUT-J2 (q = "Does this sentence say whether
//!   things went well or badly?"), (c) VAL-ABS = |VAL-J − median VAL-J of the selection events|.
//!   (a) and (b) are computed on the first `--select-episodes` (10) Train episodes only
//!   (`outa_sel.bin`, `outb_sel.bin`); the highest AUROC against "has an outcome" wins (ties: c,
//!   then b, then a); the winner, if a prompt, is then computed on the remaining Train and on the
//!   Test events (`out{a,b}_rest_train.bin`, `out{a,b}_test.bin`); (c) needs no more prompts.
//!   The FELT gate threshold maximises balanced accuracy for "has an outcome" on the selection events.
//!   `--force-out a|b|c` is a DEBUGGING flag for the plumbing smoke only (it overrides the pick so
//!   every path can be exercised); never used in a registered run.
//! Latents are z-scored per feature with Train statistics (std floored at 1e-3 × the largest).
//!
//! Good-view row encoder (MLP 960 → 256 → 64, GELU), LeJEPA on a `Tape`: 64 rows per step, a
//! row = a (person, place) pair of one Train episode with at least two events; its two global
//! views are two different events of it (different templates if the row has two); loss =
//! invariance (per-dimension) + 0.02 · SIGReg (1,024 slices) on the encoder output, Adam
//! lr 1e-3, seed 0. `gv_log.jsonl`: both terms and the effective rank (exp of the entropy of
//! the normalised singular values of the centred output, 512 Train events) at step 1, every
//! 500 steps and the last.
//!
//! Signals, per event, online (earlier events of the episode and Train statistics only):
//! LAT-RAW / LAT-GV: cosine distance of the event's latent (raw z-scored / encoder output) to
//! the mean of the same person's earlier events at the same time of day (0 if none); SYM's
//! mismatch: place ≠ the schema's mode so far (0 while the cell is empty); LM-SURP, OUT, VAL-J
//! as above. Arousal per arm: RECENT = step; RANDOM = seeded uniform; LM-SURP = z;
//! LAT-RAW+OUT = z + z; LAT-GV+OUT = z + z (z with the mean/std over Train events of that
//! signal); SYM = mismatch + 1 if the text contains any of the eight outcome clauses;
//! ORACLE = deviation + has-outcome. Each arm keeps per person the K highest arousals, ties
//! to the more recent step; K ∈ {4, 8, 12}; plus SCHEMA-ONLY (K = 0) and ALL (K = 36).
//!
//! Questions per Test unit (seeded by the unit seed): 30 PAST-STATE draws of (person, day,
//! time of day) with replacement; FELT for every (person, valence) with an outcome event,
//! gold = its latest. FELT's tag is the true valence for ORACLE, SYM, RECENT, RANDOM, ALL;
//! for LM-SURP and the LAT arms: OUT > gate and VAL-J > 0 → positive, OUT > gate and VAL-J < 0
//! → negative, else none.
//!
//! Outputs: `rows.jsonl` (one row per (unit, question); `correct`: arm name → bool, names
//! "SCHEMA-ONLY", "ALL", "{ARM}@K{4|8|12}"), `signals.txt` (AUROCs, encoder effective rank),
//! `gv_log.jsonl`, `timing.txt`. Analysis: benchmarks/feel1/primary_feel1.py.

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
use modgrad_lm_memory_bench::routine::{self, Episode, Split, EVENTS, NEGATIVE, POSITIVE, STEPS};
use modgrad_lm_memory_bench::slots::LAYER;

const ARMS: [&str; 7] = ["RECENT", "RANDOM", "LM-SURP", "LAT-RAW+OUT", "LAT-GV+OUT", "SYM", "ORACLE"];
/// Arms whose valence tag is read from OUT / VAL-J instead of the simulator.
const LEARNED_TAG: [bool; 7] = [false, false, true, true, true, false, false];
const KS: [usize; 3] = [4, 8, 12];
const N_PAST: usize = 30;
const ENC_H: usize = 256;
const ENC_OUT: usize = 64;
const LAMBDA: f32 = 0.02;
const SLICES: usize = 1024;
const BATCH_ROWS: usize = 64;

fn bail_if_playing() {
    if carried::user_playing() { eprintln!("dota2 is running: stopping (rerun resumes from the checkpoint)"); std::process::exit(3); }
}

fn read_f32(p: &Path, skip: usize) -> Option<Vec<f32>> {
    let b = std::fs::read(p).ok()?;
    let b = b.get(skip..)?;
    Some(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

// ------------------------------------------------------------------ LM pass

const Q_A: &str = "Does this sentence say how it went?";
const Q_B: &str = "Does this sentence say whether things went well or badly?";
const Q_VAL: &str = "Did it go well?";

#[derive(Default)]
struct Timers { latent: Duration, val_j: Duration, surp: Duration, out_a: Duration, out_b: Duration, base_events: usize, a_events: usize, b_events: usize }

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

/// One outcome-presence prompt's j for every event of `eps`, cached under `label` (one f32 per event).
fn out_pass(lm: &FrozenLm, eps: &[Episode], q: &str, out: &Path, label: &str, yes: u32, no: u32, dur: &mut Duration, n: &mut usize) -> Vec<Vec<f32>> {
    let mut compute = |_: usize, ep: &Episode| -> Vec<f32> {
        let t = Instant::now();
        let v: Vec<f32> = ep.events.iter().map(|e| judge(lm, q, &e.text, yes, no)).collect();
        *dur += t.elapsed();
        *n += EVENTS;
        v
    };
    cached_pass(eps, 1, out, label, &mut compute)
}

/// Split event-major base features into (latents `[216 × dim]`, VAL-J, LM-SURP); `out` is filled later.
struct Feat { lat: Vec<f32>, val_j: Vec<f32>, surp: Vec<f32>, out: Vec<f32> }
fn unpack(raw: &[f32], dim: usize) -> Feat {
    let w = dim + 2;
    let mut f = Feat { lat: Vec::with_capacity(EVENTS * dim), val_j: vec![], surp: vec![], out: vec![] };
    for r in raw.chunks_exact(w) { f.lat.extend_from_slice(&r[..dim]); f.val_j.push(r[dim]); f.surp.push(r[dim + 1]); }
    f
}

/// The selected outcome-presence signal: a/b read a prompt's j, c is |VAL-J − median|.
#[derive(Clone, Copy, PartialEq, Debug)]
enum OutKind { A, B, C }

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

// ------------------------------------------------------------------ signals

struct Sig { lat_raw: f32, lat_gv: f32, mismatch: bool, out: f32, val_j: f32, surp: f32 }

fn cos_dist(a: &[f32], sum: &[f64]) -> f32 {
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (x, s) in a.iter().zip(sum) { dot += *x as f64 * s; na += (*x as f64).powi(2); nb += s * s; }
    (1.0 - dot / (na.sqrt() * nb.sqrt()).max(1e-12)) as f32
}

fn mode(counts: &[u32; 6]) -> Option<usize> {
    let mut best: Option<usize> = None;
    for p in 0..6 { if counts[p] > 0 && best.map_or(true, |b| counts[p] > counts[b]) { best = Some(p); } }
    best
}

/// Every event's signals, each using only earlier events of the episode.
fn signals(ep: &Episode, f: &Feat, gv: &[f32], din: usize) -> Vec<Sig> {
    let mut raw_sum = vec![vec![0.0f64; din]; 6 * 3];
    let mut gv_sum = vec![vec![0.0f64; ENC_OUT]; 6 * 3];
    let mut seen = [0usize; 18];
    let mut counts = [[[0u32; 6]; 3]; 6];
    let mut out = Vec::with_capacity(EVENTS);
    for (i, e) in ep.events.iter().enumerate() {
        let cell = e.person * 3 + e.tod;
        let (lat, g) = (&f.lat[i * din..(i + 1) * din], &gv[i * ENC_OUT..(i + 1) * ENC_OUT]);
        let (lat_raw, lat_gv) = if seen[cell] == 0 { (0.0, 0.0) } else { (cos_dist(lat, &raw_sum[cell]), cos_dist(g, &gv_sum[cell])) };
        let mismatch = mode(&counts[e.person][e.tod]).map_or(false, |m| m != e.place);
        out.push(Sig { lat_raw, lat_gv, mismatch, out: f.out[i], val_j: f.val_j[i], surp: f.surp[i] });
        for (s, x) in raw_sum[cell].iter_mut().zip(lat) { *s += *x as f64; }
        for (s, x) in gv_sum[cell].iter_mut().zip(g) { *s += *x as f64; }
        seen[cell] += 1;
        counts[e.person][e.tod][e.place] += 1;
    }
    out
}

/// (mean, std) over all events.
fn stat(v: impl Iterator<Item = f32>) -> (f32, f32) {
    let v: Vec<f64> = v.map(|x| x as f64).collect();
    let n = v.len() as f64;
    let mu = v.iter().sum::<f64>() / n;
    let sd = (v.iter().map(|x| (x - mu).powi(2)).sum::<f64>() / n).sqrt().max(1e-6);
    (mu as f32, sd as f32)
}

fn has_clause(text: &str) -> bool { POSITIVE.iter().chain(NEGATIVE.iter()).any(|c| text.contains(c)) }

/// Arousal `[event][arm]` in [`ARMS`] order.
fn arousals(ep: &Episode, sg: &[Sig], st: &[(f32, f32); 4]) -> Vec<[f32; 7]> {
    let mut rng = SimpleRng::new(mix_seed(ep.seed, 0x4A4D));
    let z = |x: f32, s: (f32, f32)| (x - s.0) / s.1;
    ep.events.iter().zip(sg).map(|(e, s)| {
        let (zr, zg, zo, zs) = (z(s.lat_raw, st[0]), z(s.lat_gv, st[1]), z(s.out, st[2]), z(s.surp, st[3]));
        [e.step as f32, rng.next_f32(), zs, zr + zo, zg + zo,
         s.mismatch as u8 as f32 + has_clause(&e.text) as u8 as f32, e.deviation as u8 as f32 + e.outcome.is_some() as u8 as f32]
    }).collect()
}

/// `kept[person][step]` = the event index of the entry if kept; K highest arousals per person, ties to the more recent step.
fn keep(ep: &Episode, ar: &[[f32; 7]], arm: usize, k: usize) -> Vec<Vec<Option<usize>>> {
    let mut kept = vec![vec![None; STEPS]; 6];
    for p in 0..6 {
        let mut idx: Vec<usize> = (0..EVENTS).filter(|&i| ep.events[i].person == p).collect();
        idx.sort_by(|&a, &b| ar[b][arm].total_cmp(&ar[a][arm]).then(ep.events[b].step.cmp(&ep.events[a].step)));
        for &i in idx.iter().take(k) { kept[p][ep.events[i].step] = Some(i); }
    }
    kept
}

fn tag(ep: &Episode, sg: &[Sig], i: usize, learned: bool, thr: f32) -> Option<bool> {
    if !learned { return ep.events[i].outcome; }
    let s = &sg[i];
    if s.out > thr && s.val_j > 0.0 { Some(true) } else if s.out > thr && s.val_j < 0.0 { Some(false) } else { None }
}

// ------------------------------------------------------------------ analysis

/// AUROC of `score` against boolean `label` (ties averaged); NaN when a class is empty.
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

fn main() {
    let v: Vec<String> = std::env::args().skip(1).collect();
    let val = |k: &str| v.iter().position(|a| a == k).and_then(|i| v.get(i + 1).cloned());
    let num = |k: &str, d: usize| val(k).map_or(d, |x| x.parse().unwrap());
    let out = PathBuf::from(val("--out").expect("--out"));
    std::fs::create_dir_all(&out).unwrap();
    let (n_train, n_test, gv_steps, n_sel) = (num("--train-episodes", 40), num("--test-episodes", 60), num("--gv-steps", 3000), num("--select-episodes", 10));
    let force_out = val("--force-out");

    let name = "HuggingFaceTB/SmolLM2-360M";
    let snap = hf_cache_snapshot(name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let lm = FrozenLm { model: load_hf_llama_family_bf16(&snap, 4096, None).unwrap(), tok, name: name.into() };
    let dim = lm.model.config.model_dim.get();
    let (yes, no) = (lm.encode(" Yes"), lm.encode(" No"));
    assert!(yes.len() == 1 && no.len() == 1, "\" Yes\"/\" No\" must be single tokens: {yes:?} {no:?}");
    let (yes, no) = (yes[0], no[0]);

    let train_eps = routine::build_split(n_train, 1, Split::Train);
    let test_eps = routine::build_split(n_test, 0, Split::Test);
    let mut tm = Timers::default();
    let n_sel = n_sel.min(train_eps.len());
    let base_train = {
        let mut c = |ui: usize, ep: &Episode| base_unit(&lm, ep, dim, yes, no, &mut tm, ui == 0);
        cached_pass(&train_eps, dim + 2, &out, "base_train", &mut c)
    };
    let base_test = {
        let mut c = |ui: usize, ep: &Episode| base_unit(&lm, ep, dim, yes, no, &mut tm, ui == 0);
        cached_pass(&test_eps, dim + 2, &out, "base_test", &mut c)
    };
    let mut tr: Vec<Feat> = base_train.iter().map(|r| unpack(r, dim)).collect();
    let mut te: Vec<Feat> = base_test.iter().map(|r| unpack(r, dim)).collect();

    // Outcome-presence signal, selected on the first `n_sel` Train episodes (both prompts computed there only).
    let sel_eps = &train_eps[..n_sel];
    let outa_sel = out_pass(&lm, sel_eps, Q_A, &out, "outa_sel", yes, no, &mut tm.out_a, &mut tm.a_events);
    let outb_sel = out_pass(&lm, sel_eps, Q_B, &out, "outb_sel", yes, no, &mut tm.out_b, &mut tm.b_events);
    let sel_label: Vec<bool> = sel_eps.iter().flat_map(|e| e.events.iter().map(|x| x.outcome.is_some())).collect();
    let flat = |v: &[Vec<f32>]| -> Vec<f32> { v.iter().flatten().copied().collect() };
    let (sa, sb) = (flat(&outa_sel), flat(&outb_sel));
    let sel_val: Vec<f32> = tr[..n_sel].iter().flat_map(|f| f.val_j.iter().copied()).collect();
    let val_median = median(&sel_val);
    let sc: Vec<f32> = sel_val.iter().map(|v| (v - val_median).abs()).collect();
    let au = |s: &[f32]| auroc(s.iter().copied().zip(sel_label.iter().copied()).collect());
    let (au_a, au_b, au_c) = (au(&sa), au(&sb), au(&sc));
    // Highest AUROC; ties prefer c, then b, then a.
    let mut kind = OutKind::C;
    let mut best = au_c;
    if au_b > best { kind = OutKind::B; best = au_b; }
    if au_a > best { kind = OutKind::A; }
    if let Some(f) = &force_out {
        kind = match f.as_str() { "a" => OutKind::A, "b" => OutKind::B, "c" => OutKind::C, x => panic!("--force-out a|b|c, got {x}") };
        eprintln!("DEBUG: --force-out {f} overrides the selection (plumbing smoke only)");
    }
    let sel_name = match kind { OutKind::A => "a: OUT-J", OutKind::B => "b: OUT-J2", OutKind::C => "c: VAL-ABS" };
    eprintln!("outcome-presence selection on {n_sel} Train episodes: AUROC a {au_a:.3} b {au_b:.3} c {au_c:.3} -> {sel_name}");
    // Fill OUT for every Train and Test event.
    match kind {
        OutKind::C => {
            for f in tr.iter_mut().chain(te.iter_mut()) { f.out = f.val_j.iter().map(|v| (v - val_median).abs()).collect(); }
        }
        OutKind::A | OutKind::B => {
            let (q, label, dur, cnt) = if kind == OutKind::A { (Q_A, "outa", &mut tm.out_a, &mut tm.a_events) } else { (Q_B, "outb", &mut tm.out_b, &mut tm.b_events) };
            let head = if kind == OutKind::A { &outa_sel } else { &outb_sel };
            let rest_train = out_pass(&lm, &train_eps[n_sel..], q, &out, &format!("{label}_rest_train"), yes, no, dur, cnt);
            let test_out = out_pass(&lm, &test_eps, q, &out, &format!("{label}_test"), yes, no, dur, cnt);
            for (f, o) in tr.iter_mut().zip(head.iter().chain(&rest_train)) { f.out = o.clone(); }
            for (f, o) in te.iter_mut().zip(&test_out) { f.out = o.clone(); }
        }
    }
    let sel_out: Vec<f32> = tr[..n_sel].iter().flat_map(|f| f.out.iter().copied()).collect();
    let (thr, thr_ba) = best_threshold(&sel_out, &sel_label);
    eprintln!("tag gate: OUT > {thr:.4} (balanced accuracy {thr_ba:.3} on the selection events)");
    {
        let m = |d: Duration, n: usize| d.as_secs_f64() / n.max(1) as f64;
        let s = format!("base events computed this run: {} | outcome prompts computed this run: a {}, b {}\ns/event: latent {:.4} | VAL-J {:.4} | LM-SURP {:.4} | OUT-J (a) {:.4} | OUT-J2 (b) {:.4}\n",
            tm.base_events, tm.a_events, tm.b_events, m(tm.latent, tm.base_events), m(tm.val_j, tm.base_events), m(tm.surp, tm.base_events), m(tm.out_a, tm.a_events), m(tm.out_b, tm.b_events));
        std::fs::write(out.join("timing.txt"), &s).unwrap();
        eprint!("{s}");
    }

    // z-score the latents with Train statistics.
    let n_ev = (tr.len() * EVENTS) as f64;
    let (mut mu, mut sd) = (vec![0.0f64; dim], vec![0.0f64; dim]);
    for f in &tr { for r in f.lat.chunks_exact(dim) { for j in 0..dim { mu[j] += r[j] as f64; sd[j] += (r[j] as f64).powi(2); } } }
    for j in 0..dim { mu[j] /= n_ev; sd[j] = (sd[j] / n_ev - mu[j] * mu[j]).max(0.0).sqrt(); }
    let floor = 1e-3 * sd.iter().cloned().fold(0.0, f64::max);
    for f in tr.iter_mut().chain(te.iter_mut()) { for r in f.lat.chunks_exact_mut(dim) { for j in 0..dim { r[j] = ((r[j] as f64 - mu[j]) / sd[j].max(floor)) as f32; } } }

    // Good-view encoder on Train, then every event's row embedding.
    let tr_lat: Vec<f32> = tr.iter().flat_map(|f| f.lat.iter().copied()).collect();
    let enc = train_encoder(&tr_lat, &train_eps, dim, gv_steps, &out);
    let tr_gv: Vec<Vec<f32>> = tr.iter().map(|f| enc.embed(&f.lat, dim)).collect();
    let te_gv: Vec<Vec<f32>> = te.iter().map(|f| enc.embed(&f.lat, dim)).collect();
    let probe_rank = {
        let mut rng = SimpleRng::new(mix_seed(0, 0xA11));
        let mut all: Vec<usize> = (0..tr.len() * EVENTS).collect();
        for i in (1..all.len()).rev() { let j = rng.below(i + 1); all.swap(i, j); }
        let x: Vec<f32> = all.iter().take(512).flat_map(|&g| tr_gv[g / EVENTS][(g % EVENTS) * ENC_OUT..(g % EVENTS + 1) * ENC_OUT].iter().copied()).collect();
        effective_rank(&x, ENC_OUT)
    };

    // Signals and Train statistics (same online way).
    let tr_sig: Vec<Vec<Sig>> = train_eps.iter().zip(&tr).zip(&tr_gv).map(|((e, f), g)| signals(e, f, g, dim)).collect();
    let te_sig: Vec<Vec<Sig>> = test_eps.iter().zip(&te).zip(&te_gv).map(|((e, f), g)| signals(e, f, g, dim)).collect();
    let all_tr = || tr_sig.iter().flatten();
    let st = [stat(all_tr().map(|s| s.lat_raw)), stat(all_tr().map(|s| s.lat_gv)), stat(all_tr().map(|s| s.out)), stat(all_tr().map(|s| s.surp))];
    eprintln!("Train signal stats (mean, std): LAT-RAW {:?} LAT-GV {:?} OUT {:?} LM-SURP {:?}", st[0], st[1], st[2], st[3]);

    // Evaluate on Test.
    let mut rows = std::fs::File::create(out.join("rows.jsonl")).unwrap();
    for (ui, ep) in test_eps.iter().enumerate() {
        let sg = &te_sig[ui];
        let ar = arousals(ep, sg, &st);
        // Schema from the final counts; ties to the lower place index.
        let mut counts = [[[0u32; 6]; 3]; 6];
        for e in &ep.events { counts[e.person][e.tod][e.place] += 1; }
        let schema = |p: usize, t: usize| mode(&counts[p][t]).unwrap();
        let ev_at = |p: usize, s: usize| ep.events.iter().position(|e| e.person == p && e.step == s).unwrap();
        // Arms: (name, kept table, learned-tag flag).
        let mut arms: Vec<(String, Vec<Vec<Option<usize>>>, bool)> = Vec::new();
        arms.push(("SCHEMA-ONLY".into(), vec![vec![None; STEPS]; 6], false));
        arms.push(("ALL".into(), keep(ep, &ar, 0, STEPS), false));
        for (a, name) in ARMS.iter().enumerate() { for &k in &KS { arms.push((format!("{name}@K{k}"), keep(ep, &ar, a, k), LEARNED_TAG[a])); } }

        let mut qrng = SimpleRng::new(mix_seed(ep.seed, 0xFE11));
        for _ in 0..N_PAST {
            let (p, day, t) = (qrng.below(6), qrng.below(routine::DAYS) + 1, qrng.below(3));
            let step = (day - 1) * 3 + t;
            let ev = &ep.events[ev_at(p, step)];
            let correct: serde_json::Map<String, serde_json::Value> = arms.iter().map(|(n, kept, _)| {
                let ans = kept[p][step].map_or_else(|| schema(p, t), |i| ep.events[i].place);
                (n.clone(), serde_json::Value::Bool(ans == ev.place))
            }).collect();
            writeln!(rows, "{}", serde_json::json!({"unit": ui, "kind": "PAST", "person": p, "day": day, "tod": t, "is_deviation": ev.deviation,
                "has_outcome": ev.outcome.is_some(), "heldout_template": ev.heldout_template(), "correct": correct})).unwrap();
        }
        for p in 0..6 { for valence in [true, false] {
            let gold = ep.events.iter().enumerate().filter(|(_, e)| e.person == p && e.outcome == Some(valence)).map(|(i, _)| i).last();
            let Some(gold) = gold else { continue };
            let correct: serde_json::Map<String, serde_json::Value> = arms.iter().map(|(n, kept, learned)| {
                let ans = (0..STEPS).rev().filter_map(|s| kept[p][s]).find(|&i| tag(ep, sg, i, *learned, thr) == Some(valence));
                (n.clone(), serde_json::Value::Bool(ans == Some(gold)))
            }).collect();
            writeln!(rows, "{}", serde_json::json!({"unit": ui, "kind": "FELT", "person": p, "valence": if valence { "positive" } else { "negative" }, "correct": correct})).unwrap();
        } }
    }

    // signals.txt
    let ev_sig: Vec<(&routine::Event, &Sig)> = test_eps.iter().zip(&te_sig).flat_map(|(e, s)| e.events.iter().zip(s)).collect();
    let mut s = format!("FEEL-1 signals | Test seed 0 | {} units, {} events | train {} units, {gv_steps} good-view steps\n", test_eps.len(), ev_sig.len(), train_eps.len());
    s += &format!("outcome-presence selection on {n_sel} Train episodes ({} events), AUROC vs has-outcome: a OUT-J {au_a:.3} | b OUT-J2 {au_b:.3} | c VAL-ABS {au_c:.3} (median VAL-J {val_median:.4}) -> selected {sel_name}{}\n", sel_label.len(), if force_out.is_some() { " [FORCED, debugging]" } else { "" });
    s += &format!("tag gate: OUT > {thr:.4}, balanced accuracy {thr_ba:.3} on the selection events\n");
    let sel = |f: &dyn Fn(&(&routine::Event, &Sig)) -> bool, sc: &dyn Fn(&Sig) -> f32, lab: &dyn Fn(&routine::Event) -> bool| -> (f64, usize) {
        let p: Vec<(f32, bool)> = ev_sig.iter().filter(|x| f(x)).map(|x| (sc(x.1), lab(x.0))).collect();
        (auroc(p.clone()), p.len())
    };
    let all = |_: &(&routine::Event, &Sig)| true;
    let held_tpl = |x: &(&routine::Event, &Sig)| x.0.heldout_template();
    let dev = |e: &routine::Event| e.deviation;
    let scores: [(&str, Box<dyn Fn(&Sig) -> f32>); 4] = [("LAT-RAW", Box::new(|s| s.lat_raw)), ("LAT-GV", Box::new(|s| s.lat_gv)), ("LM-SURP", Box::new(|s| s.surp)), ("SYM mismatch", Box::new(|s| s.mismatch as u8 as f32))];
    for (n, f) in &scores {
        let (a, na) = sel(&all, f.as_ref(), &dev);
        let (h, nh) = sel(&held_tpl, f.as_ref(), &dev);
        s += &format!("AUROC {n} vs deviation: all events {a:.3} (n {na}) | held-out-template events {h:.3} (n {nh})\n");
    }
    // OUT-J vs has-outcome on all events / events without an outcome or with a held-out clause; VAL-J vs valence on outcome events.
    let outcome = |x: &(&routine::Event, &Sig)| x.0.outcome.is_some();
    let held_clause = |x: &(&routine::Event, &Sig)| x.0.outcome.is_none() || x.0.heldout_clause();
    let held_clause_out = |x: &(&routine::Event, &Sig)| x.0.heldout_clause();
    let (a, na) = sel(&all, &|s| s.out, &|e| e.outcome.is_some());
    let (h, nh) = sel(&held_clause, &|s| s.out, &|e| e.outcome.is_some());
    s += &format!("AUROC OUT ({sel_name}) vs has-outcome: all events {a:.3} (n {na}) | no-outcome + held-out-clause events {h:.3} (n {nh})\n");
    let (a, na) = sel(&outcome, &|s| s.val_j, &|e| e.outcome == Some(true));
    let (h, nh) = sel(&held_clause_out, &|s| s.val_j, &|e| e.outcome == Some(true));
    s += &format!("AUROC VAL-J vs valence (outcome events): all {a:.3} (n {na}) | held-out-clause events {h:.3} (n {nh})\n");
    s += &format!("encoder output effective rank (512 Train events, final): {probe_rank:.2} of {ENC_OUT}\n");
    std::fs::write(out.join("signals.txt"), &s).unwrap();
    print!("{s}");
}
