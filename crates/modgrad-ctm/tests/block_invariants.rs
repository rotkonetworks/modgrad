//! Executable invariants of the single CTM block (`cmm::Ctm`), the smallest
//! object the brain is composed from (docs/design/brain-graph.md):
//!   (a) the output depends on the input;
//!   (b) gradients pass finite-difference checks — `cmm::ctm` unit test
//!       `gradients_match_finite_differences` (plain and CMM blocks);
//!   (c) sync pairs are distinct (no self-pairs, no repeated pairs);
//!   (d) running longer doesn't degrade the answer, and the tick map is
//!       contractive along the trajectory (measured);
//!   (e) exports reproduce: save by name, load, bit-identical outputs. (The
//!       deployed /play brains are covered by modgrad-wasm's golden test.)

use modgrad_autograd::{Eager, Tape};
use modgrad_compute::neuron::SimpleRng;
use modgrad_ctm::cmm::ctm::{distinct_pairs, settle_penalty};
use modgrad_ctm::cmm::{Ctm, CtmCoreConfig, NoMemory, ParamStore, Reset};
use modgrad_traits::optim::{adam_bias_correction, adamw_update};

fn cfg(d_in: usize, out: usize) -> CtmCoreConfig {
    CtmCoreConfig { d_in, d: 16, m_s: 4, nlm_hidden: 4, n_sync: 32, out_dims: out, syn_depth: 1 }
}

fn eager_logits(m: &Ctm<NoMemory>, store: &ParamStore, xs: &[Vec<f32>], batch: usize) -> Vec<Vec<f32>> {
    let mut e = Eager;
    let p = store.lift(&mut e);
    let xv: Vec<_> = xs.iter().map(|x| Ctm::<NoMemory>::input(&mut e, x, batch, m.cfg.d_in)).collect();
    m.forward(&mut e, &p, &xv, batch, &Reset::Learned).into_iter().map(|t| t.data).collect()
}

#[test]
fn a_output_depends_on_input() {
    let mut store = ParamStore::new();
    let m: Ctm<NoMemory> = Ctm::build(cfg(5, 3), &(), &mut store, &mut SimpleRng::new(1));
    let xa: Vec<Vec<f32>> = (0..6).map(|t| (0..5).map(|i| ((t * 5 + i) as f32 * 0.3).sin()).collect()).collect();
    let xb: Vec<Vec<f32>> = (0..6).map(|t| (0..5).map(|i| ((t * 5 + i) as f32 * 0.7).cos()).collect()).collect();
    let (a, b) = (eager_logits(&m, &store, &xa, 1), eager_logits(&m, &store, &xb, 1));
    for t in 0..6 {
        let diff: f32 = a[t].iter().zip(&b[t]).map(|(x, y)| (x - y).abs()).sum();
        assert!(diff > 1e-5, "tick {t}: logits independent of input");
    }
}

#[test]
fn c_sync_pairs_are_distinct() {
    let mut rng = SimpleRng::new(7);
    for &(d, n) in &[(2usize, 2usize), (4, 12), (16, 32), (64, 200), (512, 512)] {
        let (l, r) = distinct_pairs(d, n, &mut rng);
        assert_eq!(l.len(), n);
        assert!(l.iter().zip(&r).all(|(a, b)| a != b), "self-pair for d={d}");
        let set: std::collections::HashSet<_> = l.iter().zip(&r).collect();
        assert_eq!(set.len(), n, "repeated pair for d={d}");
        assert!(l.iter().chain(&r).all(|&i| i < d));
    }
    let mut store = ParamStore::new();
    let m: Ctm<NoMemory> = Ctm::build(cfg(3, 2), &(), &mut store, &mut SimpleRng::new(2));
    let (l, r) = m.pairs();
    assert!(l.iter().zip(r).all(|(a, b)| a != b));
}

#[test]
fn e_export_reproduces_bit_identically() {
    let mut store = ParamStore::new();
    let m: Ctm<NoMemory> = Ctm::build(cfg(4, 3), &(), &mut store, &mut SimpleRng::new(3));
    // Make the weights non-initial.
    for (i, v) in store.data.iter_mut().enumerate() { *v += ((i as f32) * 0.01).sin() * 0.05; }
    let named = store.to_named();
    let json = serde_json::to_string(&named).unwrap();
    let mut fresh = ParamStore::new();
    let m2: Ctm<NoMemory> = Ctm::build(cfg(4, 3), &(), &mut fresh, &mut SimpleRng::new(3));
    fresh.load_named(&serde_json::from_str::<Vec<(String, Vec<f32>)>>(&json).unwrap()).unwrap();
    let xs: Vec<Vec<f32>> = (0..5).map(|t| (0..8).map(|i| ((t + i) as f32 * 0.4).sin()).collect()).collect();
    let (a, b) = (eager_logits(&m, &store, &xs, 2), eager_logits(&m2, &fresh, &xs, 2));
    for (x, y) in a.iter().zip(&b) {
        assert_eq!(x.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), y.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
    }
}

// ── (d) run-longer + contraction ─────────────────────────────

const BITS: usize = 6;
const K_MIN: usize = 4;
const K_MAX: usize = 32;

/// Fixed input (repeated every tick): `BITS` ±1 bits; target = their parity.
fn parity_batch(rng: &mut SimpleRng, batch: usize) -> (Vec<f32>, Vec<usize>) {
    let mut x = vec![0.0f32; batch * BITS];
    let mut y = vec![0usize; batch];
    for b in 0..batch {
        let mut par = 0;
        for i in 0..BITS {
            let bit = rng.below(2);
            par ^= bit;
            x[b * BITS + i] = if bit == 1 { 1.0 } else { -1.0 };
        }
        y[b] = par;
    }
    (x, y)
}

fn accuracy_at(m: &Ctm<NoMemory>, store: &ParamStore, ticks: usize) -> f32 {
    let mut rng = SimpleRng::new(0xACC);
    let (x, y) = parity_batch(&mut rng, 512);
    let xs = vec![x; ticks];
    let logits = eager_logits(m, store, &xs, 512);
    let last = &logits[ticks - 1];
    let correct = (0..512).filter(|&b| (last[b * 2 + 1] > last[b * 2]) as usize == y[b]).count();
    correct as f32 / 512.0
}

#[test]
fn d_running_longer_does_not_degrade_and_ticks_contract() {
    for seed in [11u64, 21, 31] { run_longer(seed); }
}

fn run_longer(seed: u64) {
    let mut store = ParamStore::new();
    let m: Ctm<NoMemory> = Ctm::build(cfg(BITS, 2), &(), &mut store, &mut SimpleRng::new(seed));
    let n = store.len();
    let (mut mo, mut vo) = (vec![0.0f32; n], vec![0.0f32; n]);
    let mut data = SimpleRng::new(seed + 1);
    // Random-K training: the answer is read at a tick drawn from [K_MIN, K_MAX]
    // per batch, so no single depth is privileged (the random-K design law).
    // Measured: K ∈ [4, 8] → 100/70/55% at 1×/2×/4× K_MAX; [4, 16] → 100/92/86;
    // [4, 32] → 100/100/100 on one seed but not all. Supervising every tick
    // ≥ K_MIN was not better; a leaky state update was worse. The settle
    // penalty (μ = 1) makes all seeds contract and hold to 4×.
    for step in 1..=600u32 {
        let k = K_MIN + data.below(K_MAX - K_MIN + 1);
        let (x, y) = parity_batch(&mut data, 32);
        let mut t = Tape::new();
        let leaves = store.lift_tape(&mut t);
        let xv = Ctm::<NoMemory>::input(&mut t, &x, 32, BITS);
        let mut st = m.init(&mut t, &leaves, 32, &Reset::Learned);
        let mut y_last = None;
        let mut z_prev = None;
        for i in 0..k {
            if i + 1 == k { z_prev = Some(st.z); }
            y_last = Some(m.step(&mut t, &leaves, &mut st, &xv, 32));
        }
        let ce = t.softmax_cross_entropy(y_last.unwrap(), y);
        let pen = settle_penalty(&mut t, &z_prev.unwrap(), &st.z, 1.0);
        let loss = t.add(ce, pen);
        let g = store.collect_grads(&t.backward(loss), &leaves);
        let norm = g.iter().map(|v| v * v).sum::<f32>().sqrt();
        let (c1, c2) = adam_bias_correction(0.9, 0.999, step);
        // wd 0.01 helps contraction (seed 11: ρ_z 1.020 → 0.986) but alone
        // does not guarantee it (seed 21: 1.028); the settle penalty does.
        adamw_update(&mut store.data, &g, &mut mo, &mut vo, 3e-3, 0.9, 0.999, 1e-8, 0.01, c1, c2,
            if norm > 1.0 { 1.0 / norm } else { 1.0 });
    }
    // Contraction, measured in state space and in answer space: perturb z at
    // tick K_MAX and follow both trajectories for 3·K_MAX more ticks.
    let mut rng = SimpleRng::new(13);
    let (x, _) = parity_batch(&mut rng, 64);
    let mut e = Eager;
    let p = store.lift(&mut e);
    let xv = Ctm::<NoMemory>::input(&mut e, &x, 64, BITS);
    let mut sa = m.init(&mut e, &p, 64, &Reset::Learned);
    let mut sb = m.init(&mut e, &p, 64, &Reset::Learned);
    for _ in 0..K_MAX { m.step(&mut e, &p, &mut sa, &xv, 64); m.step(&mut e, &p, &mut sb, &xv, 64); }
    for (i, v) in sb.z.data.iter_mut().enumerate() { *v += 1e-3 * ((i as f32) * 1.3).sin(); }
    let dist = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum::<f32>().sqrt();
    let dz0 = dist(&sa.z.data, &sb.z.data);
    let (mut dz, mut dy) = (Vec::new(), Vec::new());
    for _ in 0..3 * K_MAX {
        let ya = m.step(&mut e, &p, &mut sa, &xv, 64);
        let yb = m.step(&mut e, &p, &mut sb, &xv, 64);
        dz.push(dist(&sa.z.data, &sb.z.data));
        dy.push(dist(&ya.data, &yb.data));
    }
    let n = dz.len() as f32;
    let rho_z = (dz[dz.len() - 1] / dz0).powf(1.0 / n);
    let (dy_first, dy_last) = (dy[0], dy[dy.len() - 1]);
    eprintln!("seed {seed} state:  |Δz| {dz0:.2e} → {:.2e} over {} ticks, per-tick ρ_z ≈ {rho_z:.3}", dz[dz.len() - 1], dz.len());
    eprintln!("seed {seed} answer: |Δlogits| {dy_first:.2e} (first tick after) → {dy_last:.2e} (last)");
    let accs: Vec<f32> = [K_MAX, 2 * K_MAX, 4 * K_MAX].iter().map(|&k| accuracy_at(&m, &store, k)).collect();
    eprintln!("parity accuracy at {K_MAX}/{}/{} ticks: {accs:?}", 2 * K_MAX, 4 * K_MAX);
    assert!(accs[0] > 0.8, "block did not learn the task ({:.2})", accs[0]);
    assert!(accs[1] >= accs[0] - 0.02 && accs[2] >= accs[0] - 0.02,
        "running longer degrades the answer: {accs:?}");
    assert!(rho_z < 1.0, "seed {seed}: tick map not contractive (ρ_z ≈ {rho_z:.3})");
    assert!(dy_last < dy_first, "seed {seed}: answer amplifies a state perturbation: {dy_first:.2e} → {dy_last:.2e}");
}
