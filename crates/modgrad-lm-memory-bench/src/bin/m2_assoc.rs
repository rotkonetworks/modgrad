//! M2 (ctm-lm.md §15, mechanism tier, after ARC's AlgZoo): the memory read
//! at a size that can be fully explained. M1's toys (5.6k–21k parameters,
//! norms, MLPs, RoPE) are far past what anyone fully understands (AlgZoo:
//! 32 parameters understood, 432 not). Here the read is one attention head
//! over stored rows, exactly the shape of our K/V read, with 384 parameters.
//! "Understanding" is ARC's: a mechanistic estimate of the model's accuracy,
//! computed from its weights, judged by mean squared error against the true
//! accuracy over noisy copies of the model, versus random sampling at equal
//! compute.
//!   cargo run --release -p modgrad-lm-memory-bench --bin m2_assoc
//!
//! PRE-REGISTERED (written 2026-10-18, before the first run):
//! - Task: 8 keys, 8 values. A world: 4 stored facts (distinct keys, values
//!   uniform), one queried key; answer its value. A stored row is
//!   E[key] + E[value].
//! - Model (d 8): q = E[query]·W_Q; score_j = q · (row_j·W_K); out =
//!   Σ softmax(score)_j row_j·W_OV; logits = U·out over the 8 values.
//!   Parameters: E 16×8, W_Q, W_K, W_OV 8×8, U 8×8 = 384. Trained by Adam
//!   (lr 0.02, 3000 steps, batch 64) on central finite-difference gradients
//!   (f64; exact enough at this size).
//! - Truth: exact accuracy by enumerating every world (8 query keys × 8
//!   values × 35 distractor-key sets × 8³ distractor values = 1,146,880;
//!   the softmax is order-invariant).
//! - Compute unit: one row evaluation (its score and its 8 logit terms); a
//!   world costs 4.
//! - E0 (attention is perfect): accuracy = share of (key, value) pairs whose
//!   own row's output puts the value first. 64 units; matched sampling: 16
//!   worlds.
//! - E1 (independent distractors, Gaussian margins): for each (query key,
//!   value), the margin over each competitor value v is M_v = e^{s_c}Δo_c(v)
//!   + Σ_{3 distractors} e^{s_i}Δo_i(v); each distractor term's mean and
//!   variance are exact over its 56 (key ≠ query, value) choices; P(correct)
//!   ≈ Π_v Φ(E M_v / sd M_v). 64 × 57 = 3648 units; matched sampling: 912
//!   worlds.
//! - Noise: N(0, σ²) on every parameter, 20 noisy models; σ the largest of
//!   {0.01, 0.03, 0.1, 0.3} whose mean accuracy stays ≥ 80% (chosen on 5
//!   separate noisy models first).
//! - Reported: trained accuracy; the mechanism's tables (query–key score
//!   margin, value leakage into scores, OV diagonal dominance); MSE of E0,
//!   E1 and matched sampling over the 20 models.
//! - MECHANISTIC ESTIMATE BEATS SAMPLING if E1's MSE < matched sampling's.
//! - Predictions: trains to ≥ 99%; attention nearly one-hot on the queried
//!   key (margin ≫ value leakage); E0 is biased high under noise (ignores
//!   leakage) and loses to sampling; E1 beats matched sampling (its error is
//!   the independence approximation, small when attention is sharp).
//!
//! RESULT (2026-10-18): MECHANISTIC ESTIMATE BEATS SAMPLING: NO. The read
//! is learnt exactly (100.0000%; query–key margin 3.82, value leakage ≤
//! 1.73, OV diagonal margin 12.2). At σ 0.1 (20 models, 94.9–100%, mean
//! 98.1): E0 MSE 4.94 vs sampling-16 11.11 (×10⁻⁴; E0 wins), E1 18.59 vs
//! sampling-912 0.26 (E1 loses badly). Predictions: training and sharp
//! attention right; E0 "loses" wrong; E1 "wins" wrong. Errors are rare
//! events (one distractor whose value leaks into the score); a Gaussian sum
//! over distractors smears them.
//!
//! PRE-REGISTERED M2b (2026-10-18, before running; same seeds, so the same
//! model and noisy models): E2, one bad distractor at a time. For each
//! (query key, value), f = share of the 56 (key ≠ query, value) distractor
//! choices for which the two-row world (the answer's row and that
//! distractor) is answered wrong; P(correct) ≈ (1 − f)³. 64 × 56 two-row
//! worlds = 7168 units; matched sampling: 1792 worlds. Bar: E2's MSE <
//! sampling-1792's. Prediction: E2 wins (failures are single-distractor
//! events at this σ), by a factor of a few.
//!
//! RESULT M2b (2026-10-18): E2 BEATS SAMPLING: YES — MSE 0.021 vs 0.103
//! (×10⁻⁴) at equal compute, 5× better. The account "the read fails only
//! when a single stored row out-votes the queried one" predicts the noisy
//! models' accuracy better than looking at them. (Sampling numbers differ
//! from the first run's because the extra sampler shares the RNG stream:
//! sampling-16 5.72, sampling-912 0.165; E0, E1 are deterministic.)

use modgrad_compute::neuron::SimpleRng;

const K: usize = 8;
const V: usize = 8;
const D: usize = 8;
const F: usize = 4;
const NP: usize = (K + V) * D + 3 * D * D + V * D;

/// Parameter layout: E [(K+V)×D], WQ, WK, WOV [D×D], U [V×D].
struct P<'a>(&'a [f64]);
impl P<'_> {
    fn e(&self, t: usize) -> &[f64] { &self.0[t * D..(t + 1) * D] }
    fn m(&self, which: usize) -> &[f64] { let o = (K + V) * D + which * D * D; &self.0[o..o + D * D] }
    fn u(&self, v: usize) -> &[f64] { let o = (K + V) * D + 3 * D * D + v * D; &self.0[o..o + D] }
}
fn vecmat(x: &[f64], m: &[f64]) -> [f64; D] { let mut y = [0.0; D]; for i in 0..D { for j in 0..D { y[j] += x[i] * m[i * D + j]; } } y }
fn dot(a: &[f64], b: &[f64]) -> f64 { a.iter().zip(b).map(|(x, y)| x * y).sum() }

/// Tables of the mechanism: score A[q][k] + B[q][v]; output o(k, v)[v'] = OK[k][v'] + OV[v][v'].
struct Tables { a: [[f64; K]; K], b: [[f64; V]; K], ok: [[f64; V]; K], ov: [[f64; V]; V] }
fn tables(p: &[f64]) -> Tables {
    let p = P(p);
    let (wq, wk, wo) = (p.m(0), p.m(1), p.m(2));
    let mut t = Tables { a: [[0.0; K]; K], b: [[0.0; V]; K], ok: [[0.0; V]; K], ov: [[0.0; V]; V] };
    let qs: Vec<[f64; D]> = (0..K).map(|q| vecmat(p.e(q), wq)).collect();
    for q in 0..K {
        for k in 0..K { t.a[q][k] = dot(&qs[q], &vecmat(p.e(k), wk)); }
        for v in 0..V { t.b[q][v] = dot(&qs[q], &vecmat(p.e(K + v), wk)); }
    }
    for k in 0..K { let o = vecmat(p.e(k), wo); for w in 0..V { t.ok[k][w] = dot(&o, p.u(w)); } }
    for v in 0..V { let o = vecmat(p.e(K + v), wo); for w in 0..V { t.ov[v][w] = dot(&o, p.u(w)); } }
    t
}

/// Logits for query `q` over facts `(key, value)`.
fn logits(t: &Tables, q: usize, facts: &[(usize, usize)]) -> [f64; V] {
    let s: Vec<f64> = facts.iter().map(|&(k, v)| t.a[q][k] + t.b[q][v]).collect();
    let m = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let w: Vec<f64> = s.iter().map(|x| (x - m).exp()).collect();
    let z: f64 = w.iter().sum();
    let mut l = [0.0; V];
    for (&(k, v), wi) in facts.iter().zip(&w) { for x in 0..V { l[x] += wi / z * (t.ok[k][x] + t.ov[v][x]); } }
    l
}
fn correct(t: &Tables, q: usize, facts: &[(usize, usize)], ans: usize) -> bool {
    let l = logits(t, q, facts);
    (0..V).all(|x| x == ans || l[x] < l[ans])
}

fn random_world(rng: &mut SimpleRng) -> (usize, Vec<(usize, usize)>, usize) {
    let mut keys: Vec<usize> = (0..K).collect();
    for i in (1..K).rev() { let j = rng.below(i + 1); keys.swap(i, j); }
    let facts: Vec<(usize, usize)> = keys[..F].iter().map(|&k| (k, rng.below(V))).collect();
    let (q, ans) = facts[rng.below(F)];
    (q, facts, ans)
}

fn exact(t: &Tables) -> f64 {
    let (mut right, mut n) = (0u64, 0u64);
    for q in 0..K { for ans in 0..V {
        let others: Vec<usize> = (0..K).filter(|&k| k != q).collect();
        for a in 0..others.len() { for b in a + 1..others.len() { for c in b + 1..others.len() {
            for va in 0..V { for vb in 0..V { for vc in 0..V {
                let facts = [(q, ans), (others[a], va), (others[b], vb), (others[c], vc)];
                right += correct(t, q, &facts, ans) as u64;
                n += 1;
            } } }
        } } }
    } }
    right as f64 / n as f64
}

fn sample(t: &Tables, n: usize, rng: &mut SimpleRng) -> f64 {
    (0..n).filter(|_| { let (q, f, a) = random_world(rng); correct(t, q, &f, a) }).count() as f64 / n as f64
}

fn e0(t: &Tables) -> f64 {
    let mut r = 0;
    for k in 0..K { for v in 0..V { let o: Vec<f64> = (0..V).map(|x| t.ok[k][x] + t.ov[v][x]).collect(); r += (0..V).all(|x| x == v || o[x] < o[v]) as usize; } }
    r as f64 / (K * V) as f64
}

fn phi(x: f64) -> f64 { 0.5 * (1.0 + erf(x / std::f64::consts::SQRT_2)) }
fn erf(x: f64) -> f64 {
    // Abramowitz–Stegun 7.1.26.
    let s = x.signum();
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * (-x * x).exp();
    s * y
}

fn e1(t: &Tables) -> f64 {
    let mut total = 0.0;
    for q in 0..K { for ans in 0..V {
        let sc = t.a[q][q] + t.b[q][ans];
        let shift = sc; // scores relative to the correct row
        let oc = |x: usize| t.ok[q][x] + t.ov[ans][x];
        let mut p = 1.0;
        for x in (0..V).filter(|&x| x != ans) {
            let a = (oc(ans) - oc(x)) * 1.0; // e^{s_c - shift} = 1
            let (mut m1, mut m2, mut n) = (0.0, 0.0, 0.0);
            for k in (0..K).filter(|&k| k != q) { for v in 0..V {
                let w = (t.a[q][k] + t.b[q][v] - shift).exp();
                let term = w * ((t.ok[k][ans] + t.ov[v][ans]) - (t.ok[k][x] + t.ov[v][x]));
                m1 += term; m2 += term * term; n += 1.0;
            } }
            let (mean, var) = (m1 / n, (m2 / n - (m1 / n).powi(2)).max(0.0));
            let (mu, sd) = (a + 3.0 * mean, (3.0 * var).sqrt());
            p *= if sd < 1e-12 { (mu > 0.0) as u8 as f64 } else { phi(mu / sd) };
        }
        total += p;
    } }
    total / (K * V) as f64
}

fn e2(t: &Tables) -> f64 {
    let mut total = 0.0;
    for q in 0..K { for ans in 0..V {
        let mut bad = 0usize;
        for k in (0..K).filter(|&k| k != q) { for v in 0..V { bad += !correct(t, q, &[(q, ans), (k, v)], ans) as usize; } }
        total += (1.0 - bad as f64 / 56.0).powi(3);
    } }
    total / (K * V) as f64
}

fn loss_batch(p: &[f64], batch: &[(usize, Vec<(usize, usize)>, usize)]) -> f64 {
    let t = tables(p);
    batch.iter().map(|(q, f, a)| {
        let l = logits(&t, *q, f);
        let m = l.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let lse = m + l.iter().map(|x| (x - m).exp()).sum::<f64>().ln();
        lse - l[*a]
    }).sum::<f64>() / batch.len() as f64
}

fn main() {
    let mut rng = SimpleRng::new(0x32_0000);
    let mut p: Vec<f64> = (0..NP).map(|_| (rng.below(20001) as f64 / 10000.0 - 1.0) * 0.5).collect();
    let (lr, b1, b2) = (0.02f64, 0.9f64, 0.999f64);
    let (mut m1, mut m2) = (vec![0.0f64; NP], vec![0.0f64; NP]);
    let t0 = std::time::Instant::now();
    for step in 0..3000 {
        let batch: Vec<_> = (0..64).map(|_| random_world(&mut rng)).collect();
        let eps = 1e-5;
        let g: Vec<f64> = (0..NP).map(|i| {
            let mut a = p.clone(); a[i] += eps;
            let mut b = p.clone(); b[i] -= eps;
            (loss_batch(&a, &batch) - loss_batch(&b, &batch)) / (2.0 * eps)
        }).collect();
        let t = (step + 1) as i32;
        for i in 0..NP {
            m1[i] = b1 * m1[i] + (1.0 - b1) * g[i];
            m2[i] = b2 * m2[i] + (1.0 - b2) * g[i] * g[i];
            p[i] -= lr * (m1[i] / (1.0 - b1.powi(t))) / ((m2[i] / (1.0 - b2.powi(t))).sqrt() + 1e-8);
        }
        if step % 500 == 0 || step == 2999 { eprintln!("step {step}: loss {:.4} ({:.0}s)", loss_batch(&p, &batch), t0.elapsed().as_secs_f32()); }
    }
    let t = tables(&p);
    let acc = exact(&t);
    println!("M2 associative read, {NP} parameters (d {D}, {K} keys, {V} values, {F} facts): exact accuracy {:.4}%", 100.0 * acc);
    // The mechanism.
    let margin = (0..K).map(|q| t.a[q][q] - (0..K).filter(|&k| k != q).map(|k| t.a[q][k]).fold(f64::NEG_INFINITY, f64::max)).fold(f64::INFINITY, f64::min);
    let leak = (0..K).map(|q| { let r = &t.b[q]; r.iter().cloned().fold(f64::NEG_INFINITY, f64::max) - r.iter().cloned().fold(f64::INFINITY, f64::min) }).fold(0.0, f64::max);
    let ovdom = (0..V).map(|v| t.ov[v][v] - (0..V).filter(|&x| x != v).map(|x| t.ov[v][x]).fold(f64::NEG_INFINITY, f64::max)).fold(f64::INFINITY, f64::min);
    let okspread = (0..K).map(|k| { let r = &t.ok[k]; r.iter().cloned().fold(f64::NEG_INFINITY, f64::max) - r.iter().cloned().fold(f64::INFINITY, f64::min) }).fold(0.0, f64::max);
    println!("  mechanism: min query–key score margin {margin:.2} | max value leakage into scores {leak:.2} | min OV diagonal margin {ovdom:.2} | max key-to-logit spread {okspread:.2}");
    println!("  noise-free estimates: E0 {:.4}%, E1 {:.4}%", 100.0 * e0(&t), 100.0 * e1(&t));
    // Noise level.
    let mut nrng = SimpleRng::new(0x33_0000);
    let gauss = |r: &mut SimpleRng| { let u1 = (r.below(1_000_000) as f64 + 0.5) / 1e6; let u2 = r.below(1_000_000) as f64 / 1e6; (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos() };
    let noisy = |sigma: f64, r: &mut SimpleRng| -> Vec<f64> { p.iter().map(|x| x + sigma * gauss(r)).collect() };
    let mut sigma = 0.01;
    for s in [0.01, 0.03, 0.1, 0.3] {
        let m: f64 = (0..5).map(|_| exact(&tables(&noisy(s, &mut nrng)))).sum::<f64>() / 5.0;
        eprintln!("σ {s}: mean accuracy over 5 noisy models {:.2}%", 100.0 * m);
        if m >= 0.80 { sigma = s; }
    }
    let mut srng = SimpleRng::new(0x34_0000);
    let (mut se0, mut se1, mut ss16, mut ss912, mut accs) = (0.0, 0.0, 0.0, 0.0, Vec::new());
    let (mut se2, mut ss1792) = (0.0, 0.0);
    for _ in 0..20 {
        let tn = tables(&noisy(sigma, &mut nrng));
        let truth = exact(&tn);
        accs.push(truth);
        se0 += (e0(&tn) - truth).powi(2);
        se1 += (e1(&tn) - truth).powi(2);
        ss16 += (sample(&tn, 16, &mut srng) - truth).powi(2);
        ss912 += (sample(&tn, 912, &mut srng) - truth).powi(2);
        se2 += (e2(&tn) - truth).powi(2);
        ss1792 += (sample(&tn, 1792, &mut srng) - truth).powi(2);
    }
    let n = 20.0;
    println!("  σ {sigma}: 20 noisy models, accuracy {:.1}–{:.1}% (mean {:.1})", 100.0 * accs.iter().cloned().fold(1.0, f64::min), 100.0 * accs.iter().cloned().fold(0.0, f64::max), 100.0 * accs.iter().sum::<f64>() / n);
    println!("  MSE (×10⁴): E0 {:.3} vs sampling-16 {:.3} (64 units) | E1 {:.3} vs sampling-912 {:.3} (3648 units)", 1e4 * se0 / n, 1e4 * ss16 / n, 1e4 * se1 / n, 1e4 * ss912 / n);
    println!("MECHANISTIC ESTIMATE BEATS SAMPLING: {}", if se1 < ss912 { "YES" } else { "NO" });
    println!("  M2b: E2 {:.3} vs sampling-1792 {:.3} (7168 units) → E2 BEATS SAMPLING: {}", 1e4 * se2 / n, 1e4 * ss1792 / n, if se2 < ss1792 { "YES" } else { "NO" });
}
