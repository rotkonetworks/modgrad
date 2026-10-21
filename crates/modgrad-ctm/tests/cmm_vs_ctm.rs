#![allow(non_snake_case)]
//! Does the CMM long-term memory improve on the CTM? Delayed recall.
//!   cargo test --release -p modgrad-ctm --test cmm_vs_ctm -- --ignored --nocapture
//!
//! PRE-REGISTERED (written before the first run, 2026-10-10):
//! - Task: a stream of symbols from an alphabet of 8 (one-hot, one per tick),
//!   20 ticks. At tick t >= K (K = 10) the target is the symbol shown at t-K.
//!   K exceeds the STM window (M_S = 4), so the answer must be carried by
//!   something other than the window. Chance = 12.5%.
//! - Arms (same Ops-generic core, same training): CTM (d = 32), CTM+CMM
//!   (M_L = 4, 1 block, 2 heads, gated residual), CTM-wide (d chosen so its
//!   parameter count is >= the CMM arm's).
//! - Training: batch 32, STEPS steps, AdamW lr 3e-3, global-norm clip 1.0,
//!   loss = mean CE over the scored ticks. 3 seeds (seed changes init and
//!   data). Eval: 512 held-out sequences from a disjoint RNG stream,
//!   accuracy over scored ticks.
//! - Decision: CMM HELPS if mean(CMM) - max(mean(CTM), mean(CTM-wide))
//!   > 5 points AND > 2x the pooled seed std; HURTS if the mirror holds;
//!   otherwise NO DIFFERENCE.

use modgrad_autograd::{Eager, Tape};
use modgrad_compute::neuron::SimpleRng;
use modgrad_ctm::cmm::{CmmConfig, CmmMemory, Ctm, CtmCoreConfig, NoMemory, ParamStore, Reset, WorkingMemory};
use modgrad_traits::optim::{adam_bias_correction, adamw_update};

const N_SYM: usize = 8;
const BATCH: usize = 32;

fn steps() -> usize { std::env::var("STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(1500) }

/// `[T][batch·N_SYM]` one-hot inputs and `[T][batch]` symbols.
fn episode(rng: &mut SimpleRng, batch: usize, t_len: usize) -> (Vec<Vec<f32>>, Vec<Vec<usize>>) {
    let syms: Vec<Vec<usize>> = (0..t_len).map(|_| (0..batch).map(|_| rng.below(N_SYM)).collect()).collect();
    let xs = syms.iter().map(|row| {
        let mut x = vec![0.0f32; batch * N_SYM];
        for (b, &s) in row.iter().enumerate() { x[b * N_SYM + s] = 1.0; }
        x
    }).collect();
    (xs, syms)
}

fn core(d: usize) -> CtmCoreConfig {
    CtmCoreConfig { d_in: N_SYM, d, m_s: 4, nlm_hidden: 4, n_sync: 2 * d, out_dims: N_SYM, syn_depth: 1 }
}

fn train_eval<M: WorkingMemory>(cfg: CtmCoreConfig, mem: &M::Config, seed: u64, task: Task) -> (usize, f32) {
    let Task { t: T, k: K } = task;
    let mut rng = SimpleRng::new(seed);
    let mut store = ParamStore::new();
    let m: Ctm<M> = Ctm::build(cfg, mem, &mut store, &mut rng);
    let n = store.len();
    let (mut mo, mut vo) = (vec![0.0f32; n], vec![0.0f32; n]);
    let mut data = SimpleRng::new(seed.wrapping_mul(7919).wrapping_add(1));
    for step in 1..=steps() {
        let (xs, syms) = episode(&mut data, BATCH, T);
        let mut t = Tape::new();
        let leaves = store.lift_tape(&mut t);
        let xv: Vec<_> = xs.iter().map(|x| Ctm::<M>::input(&mut t, x, BATCH, N_SYM)).collect();
        let ys = m.forward(&mut t, &leaves, &xv, BATCH, &Reset::Learned);
        let mut total = None;
        for tick in K..T {
            let l = t.softmax_cross_entropy(ys[tick], syms[tick - K].clone());
            total = Some(match total { None => l, Some(a) => t.add(a, l) });
        }
        let root = t.scalar_mul(total.unwrap(), 1.0 / (T - K) as f32);
        let g = store.collect_grads(&t.backward(root), &leaves);
        let norm = g.iter().map(|x| x * x).sum::<f32>().sqrt();
        let scale = if norm > 1.0 { 1.0 / norm } else { 1.0 };
        let (c1, c2) = adam_bias_correction(0.9, 0.999, step as u32);
        adamw_update(&mut store.data, &g, &mut mo, &mut vo, 3e-3, 0.9, 0.999, 1e-8, 0.0, c1, c2, scale);
    }
    // Held-out: a disjoint stream (different seed domain).
    let mut eval = SimpleRng::new(0xE7A1_0000 ^ seed);
    let (mut correct, mut total) = (0usize, 0usize);
    for _ in 0..(512 / BATCH) {
        let (xs, syms) = episode(&mut eval, BATCH, T);
        let mut e = Eager;
        let p = store.lift(&mut e);
        let xv: Vec<_> = xs.iter().map(|x| Ctm::<M>::input(&mut e, x, BATCH, N_SYM)).collect();
        let ys = m.forward(&mut e, &p, &xv, BATCH, &Reset::Learned);
        for tick in K..T {
            for b in 0..BATCH {
                let row = &ys[tick].data[b * N_SYM..(b + 1) * N_SYM];
                let pred = (0..N_SYM).max_by(|&i, &j| row[i].total_cmp(&row[j])).unwrap();
                correct += (pred == syms[tick - K][b]) as usize;
                total += 1;
            }
        }
    }
    (n, correct as f32 / total as f32)
}

#[derive(Clone, Copy)]
struct Task { t: usize, k: usize }

fn mean_std(v: &[f32]) -> (f32, f32) {
    let m = v.iter().sum::<f32>() / v.len() as f32;
    let s = (v.iter().map(|x| (x - m).powi(2)).sum::<f32>() / (v.len() - 1).max(1) as f32).sqrt();
    (m, s)
}

/// v1 (K = 10, T = 20). RESULT 2026-10-10: CTM 99.6 ± 0.1, CTM+CMM 99.0 ± 1.3,
/// CTM-wide 99.9 ± 0.1 → rule says NO DIFFERENCE, but every arm is at
/// ceiling: the CTM's own recurrence carries a 10-tick delay, so this task
/// cannot discriminate. (Run before the sync-pair fix; its symbols and the
/// cmm core's pairs already used high bits.)
#[test]
#[ignore = "experiment; ~5 min on CPU"]
fn cmm_vs_ctm_delayed_recall() { compare(Task { t: 20, k: 10 }); }

/// v2, PRE-REGISTERED before running: K = 30, T = 40 (≈30 symbols ≈ 90 bits
/// in flight). Same arms, seeds, training, eval and decision rule as v1.
/// RESULT 2026-10-10 (after the sync-pair fix): CTM 29.6 ± 0.6, CTM+CMM
/// 30.8 ± 2.2, CTM-wide 30.0 ± 0.4; gap +0.9 vs pooled std 1.3 → NO
/// DIFFERENCE. All arms well above chance (12.5%) and far from ceiling,
/// i.e. the memory demand is real and none of the three meets it at this
/// size and budget (1500 steps, d = 32, M_L = 4, 1 block).
#[test]
#[ignore = "experiment; ~10 min on CPU"]
fn cmm_vs_ctm_delayed_recall_long() { compare(Task { t: 40, k: 30 }); }

fn compare(task: Task) {
    let Task { t: T, k: K } = task;
    let seeds = [1u64, 2, 3];
    let cmm_cfg = CmmConfig { m_l: 4, blocks: 1, heads: 2, ..Default::default() };
    let cmm_params = {
        let mut st = ParamStore::new();
        let _: Ctm<CmmMemory> = Ctm::build(core(32), &cmm_cfg, &mut st, &mut SimpleRng::new(0));
        st.len()
    };
    let wide_d = (32..512).step_by(4).find(|&d| {
        let mut st = ParamStore::new();
        let _: Ctm<NoMemory> = Ctm::build(core(d), &(), &mut st, &mut SimpleRng::new(0));
        st.len() >= cmm_params
    }).unwrap();

    let mut rows = Vec::new();
    for (name, run) in [
        ("CTM", Box::new(move |s| train_eval::<NoMemory>(core(32), &(), s, task)) as Box<dyn Fn(u64) -> (usize, f32)>),
        ("CTM+CMM", Box::new(move |s| train_eval::<CmmMemory>(core(32), &cmm_cfg, s, task))),
        ("CTM-wide", Box::new(move |s| train_eval::<NoMemory>(core(wide_d), &(), s, task))),
    ] {
        let res: Vec<(usize, f32)> = seeds.iter().map(|&s| run(s)).collect();
        let accs: Vec<f32> = res.iter().map(|r| r.1).collect();
        let (m, sd) = mean_std(&accs);
        eprintln!("{name:9} params {:6}  acc per seed {:?}  mean {:.1}% ± {:.1}", res[0].0,
            accs.iter().map(|a| (a * 1000.0).round() / 10.0).collect::<Vec<_>>(), m * 100.0, sd * 100.0);
        rows.push((name, m, sd));
    }
    let (ctm, cmm, wide) = (rows[0], rows[1], rows[2]);
    let best_base = ctm.1.max(wide.1);
    let pooled = ((ctm.2.powi(2) + cmm.2.powi(2) + wide.2.powi(2)) / 3.0).sqrt();
    let gap = cmm.1 - best_base;
    let verdict = if gap > 0.05 && gap > 2.0 * pooled { "CMM HELPS" }
        else if -gap > 0.05 && -gap > 2.0 * pooled { "CMM HURTS" }
        else { "NO DIFFERENCE" };
    eprintln!("T={T} K={K}: gap vs best baseline {:+.1} points, pooled seed std {:.1}: {verdict} (chance 12.5%, CTM-wide d={wide_d})",
        gap * 100.0, pooled * 100.0);
}
