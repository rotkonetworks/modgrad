#![allow(non_snake_case)]
//! Step 4 of docs/design/brain-graph.md: compose only on evidence.
//!   cargo test --release -p modgrad-ctm --test graph_vs_block -- --ignored --nocapture
//!
//! PRE-REGISTERED (written before the first run, 2026-10-10):
//! - Task (two-stream composition): every tick the observation is
//!   [6 fixed ±1 bits | one-hot symbol of 4]. The bits are the same every
//!   tick (a parity sub-problem that rewards settling); the symbols change
//!   every tick (a recall sub-problem). Target at the final tick T:
//!   class = 4·parity(bits) + symbol(T − 6). 8 classes, chance 12.5%.
//! - Arms (same cmm block code): GRAPH = 3 plain blocks (d = 16), edges
//!   obs→A, obs→B, A→R, B→R, R→A (fixed), readout R, min_ticks 8 ≥ diameter
//!   2; SINGLE = one block, obs→block, d chosen so params ≥ GRAPH's.
//! - Training: batch 32, STEPS (1500) steps, AdamW lr 3e-3 wd 0.01, clip 1.0;
//!   T drawn uniformly from [8, 16] per batch; CE on the final tick only.
//!   3 seeds. Eval: 512 held-out sequences (disjoint seed domain) at T = 16.
//! - Decision: GRAPH WINS if mean(GRAPH) − mean(SINGLE) > 5 points AND > 2×
//!   the pooled seed std; GRAPH LOSES on the mirror; otherwise NO DIFFERENCE
//!   → the single block is the brain.

use modgrad_autograd::{Eager, Ops, Tape, Tensor};
use modgrad_compute::neuron::SimpleRng;
use modgrad_ctm::cmm::{BlockKind, BlockSpec, Edge, EdgeKind, Graph, GraphSpec, ParamStore, Source};
use modgrad_traits::optim::{adam_bias_correction, adamw_update};

const SYM: usize = 4;
const OUT: usize = 2 * SYM;
const BATCH: usize = 32;

#[derive(Clone, Copy)]
struct Task { bits: usize, delay: usize, t_lo: usize, t_hi: usize }
impl Task { fn obs(&self) -> usize { self.bits + SYM } }

fn steps() -> usize { std::env::var("STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(1500) }

/// `[T][batch·OBS]` observations and `[batch]` targets.
fn episode(task: Task, rng: &mut SimpleRng, batch: usize, t_len: usize) -> (Vec<Vec<f32>>, Vec<usize>) {
    let (BITS, OBS, DELAY) = (task.bits, task.obs(), task.delay);
    let mut bits = vec![0.0f32; batch * BITS];
    let mut par = vec![0usize; batch];
    for b in 0..batch {
        for i in 0..BITS {
            let v = rng.below(2);
            par[b] ^= v;
            bits[b * BITS + i] = if v == 1 { 1.0 } else { -1.0 };
        }
    }
    let syms: Vec<Vec<usize>> = (0..t_len).map(|_| (0..batch).map(|_| rng.below(SYM)).collect()).collect();
    let xs = syms.iter().map(|row| {
        let mut x = vec![0.0f32; batch * OBS];
        for b in 0..batch {
            x[b * OBS..b * OBS + BITS].copy_from_slice(&bits[b * BITS..(b + 1) * BITS]);
            x[b * OBS + BITS + row[b]] = 1.0;
        }
        x
    }).collect();
    let y = (0..batch).map(|b| SYM * par[b] + syms[t_len - 1 - DELAY][b]).collect();
    (xs, y)
}

fn block(name: &str, d: usize) -> BlockSpec {
    BlockSpec { name: name.into(), kind: BlockKind::Plain, d, m_s: 4, nlm_hidden: 4, n_sync: 2 * d }
}

fn graph_spec(task: Task) -> GraphSpec {
    use Source::*;
    let f = |from, to| Edge { from, to, kind: EdgeKind::Fixed };
    GraphSpec {
        obs_dim: task.obs(), out_dims: OUT, block_in: 16,
        blocks: vec![block("A", 16), block("B", 16), block("R", 16)],
        edges: vec![f(Observation, 0), f(Observation, 1), f(Block(0), 2), f(Block(1), 2), f(Block(2), 0)],
        readout: 2, min_ticks: task.t_lo,
    }
}

fn single_spec(task: Task, d: usize) -> GraphSpec {
    GraphSpec {
        obs_dim: task.obs(), out_dims: OUT, block_in: 16,
        blocks: vec![block("S", d)],
        edges: vec![Edge { from: Source::Observation, to: 0, kind: EdgeKind::Fixed }],
        readout: 0, min_ticks: task.t_lo,
    }
}

fn params(spec: &GraphSpec) -> usize {
    let mut st = ParamStore::new();
    Graph::build(spec.clone(), &mut st, &mut SimpleRng::new(0)).unwrap();
    st.len()
}

fn train_eval(task: Task, spec: GraphSpec, seed: u64) -> f32 {
    let (OBS, T_LO, T_HI) = (task.obs(), task.t_lo, task.t_hi);
    let mut store = ParamStore::new();
    let g = Graph::build(spec, &mut store, &mut SimpleRng::new(seed)).unwrap();
    let n = store.len();
    let (mut mo, mut vo) = (vec![0.0f32; n], vec![0.0f32; n]);
    let mut data = SimpleRng::new(seed.wrapping_mul(7919).wrapping_add(1));
    for step in 1..=steps() as u32 {
        let t_len = T_LO + data.below(T_HI - T_LO + 1);
        let (xs, y) = episode(task, &mut data, BATCH, t_len);
        let mut t = Tape::new();
        let leaves = store.lift_tape(&mut t);
        let xv: Vec<_> = xs.iter().map(|x| t.constant(Tensor::from_slice(x, BATCH, OBS))).collect();
        let run = g.run(&mut t, &leaves, &xv, BATCH);
        let loss = t.softmax_cross_entropy(*run.logits.last().unwrap(), y);
        let grad = store.collect_grads(&t.backward(loss), &leaves);
        let norm = grad.iter().map(|v| v * v).sum::<f32>().sqrt();
        let (c1, c2) = adam_bias_correction(0.9, 0.999, step);
        adamw_update(&mut store.data, &grad, &mut mo, &mut vo, 3e-3, 0.9, 0.999, 1e-8, 0.01, c1, c2,
            if norm > 1.0 { 1.0 / norm } else { 1.0 });
    }
    let mut eval = SimpleRng::new(0xE7A1_0000 ^ seed);
    let mut correct = 0usize;
    for _ in 0..(512 / BATCH) {
        let (xs, y) = episode(task, &mut eval, BATCH, T_HI);
        let mut e = Eager;
        let p = store.lift(&mut e);
        let xv: Vec<_> = xs.iter().map(|x| e.constant(Tensor::from_slice(x, BATCH, OBS))).collect();
        let last = g.run(&mut e, &p, &xv, BATCH).logits.pop().unwrap();
        for b in 0..BATCH {
            let row = &last.data[b * OUT..(b + 1) * OUT];
            let pred = (0..OUT).max_by(|&i, &j| row[i].total_cmp(&row[j])).unwrap();
            correct += (pred == y[b]) as usize;
        }
    }
    correct as f32 / 512.0
}

fn mean_std(v: &[f32]) -> (f32, f32) {
    let m = v.iter().sum::<f32>() / v.len() as f32;
    let s = (v.iter().map(|x| (x - m).powi(2)).sum::<f32>() / (v.len() - 1).max(1) as f32).sqrt();
    (m, s)
}

/// v1 RESULT 2026-10-10: GRAPH 96.5 ± 4.5 (98.0/100/91.4), SINGLE 99.8 ± 0.3
/// (params 7498 vs 7744); gap −3.3, pooled std 3.2 → NO DIFFERENCE → the
/// single block is the brain. SINGLE is near ceiling, so v2 makes it harder.
#[test]
#[ignore = "experiment; ~1 min on CPU"]
fn graph_vs_single_block() { compare(Task { bits: 6, delay: 6, t_lo: 8, t_hi: 16 }); }

/// v2, PRE-REGISTERED before running (after v1 hit ceiling): 10 bits, delay
/// 12, T ∈ [16, 24], eval at 24. Same arms, seeds, training and rule.
/// RESULT 2026-10-10: GRAPH 23.4 ± 2.9 (26.6/20.7/23.0), SINGLE 20.5 ± 7.0
/// (17.6/15.4/28.5), params 7626 vs 7808; gap +2.9, pooled std 5.4 → NO
/// DIFFERENCE → the single block is the brain.
#[test]
#[ignore = "experiment; ~3 min on CPU"]
fn graph_vs_single_block_hard() { compare(Task { bits: 10, delay: 12, t_lo: 16, t_hi: 24 }); }

fn compare(task: Task) {
    let gp = params(&graph_spec(task));
    let single_d = (16..256).find(|&d| params(&single_spec(task, d)) >= gp).unwrap();
    let seeds = [1u64, 2, 3];
    let mut rows = Vec::new();
    for (name, spec) in [("GRAPH", graph_spec(task)), ("SINGLE", single_spec(task, single_d))] {
        let p = params(&spec);
        let accs: Vec<f32> = seeds.iter().map(|&s| train_eval(task, spec.clone(), s)).collect();
        let (m, sd) = mean_std(&accs);
        eprintln!("{name:6} params {p:6}  acc per seed {:?}  mean {:.1}% ± {:.1}",
            accs.iter().map(|a| (a * 1000.0).round() / 10.0).collect::<Vec<_>>(), m * 100.0, sd * 100.0);
        rows.push((m, sd));
    }
    let (g, s) = (rows[0], rows[1]);
    let gap = g.0 - s.0;
    let pooled = ((g.1.powi(2) + s.1.powi(2)) / 2.0).sqrt();
    let verdict = if gap > 0.05 && gap > 2.0 * pooled { "GRAPH WINS" }
        else if -gap > 0.05 && -gap > 2.0 * pooled { "GRAPH LOSES" }
        else { "NO DIFFERENCE → the single block is the brain" };
    eprintln!("gap {:+.1} points, pooled std {:.1}: {verdict} (chance 12.5%, SINGLE d={single_d})", gap * 100.0, pooled * 100.0);
}
