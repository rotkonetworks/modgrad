//! CMM reproduction harness (docs/design/cmm-repro.md): the Continuous
//! Memory Machine paper's (Regan et al., arXiv 2610.07907) associative-recall
//! and priority-sort length-generalisation tasks (App. D.2, D.3 "Length
//! generalization"), on the Ops-generic `cmm` core.
//!
//!   cargo run --release -p modgrad-ctm --example cmm_repro -- \
//!       --task recall --arm cmm --seed 0 --epochs 50 --out run.jsonl
//!
//! One process = one (task, arm, seed) run. Prints and appends JSON lines:
//! `{"kind":"config",..}`, `{"kind":"eval",..}` every `--eval-every` epochs,
//! `{"kind":"final",..}` at the end. `--probe N` times N training steps and
//! prints only the timing (no loss, no accuracy).
//!
//! Arms (all share the core code; only the memory and the paper's stated
//! per-model differences change):
//! - `cmm`: `CoreOptions::cmm_paper()` + `CmmMemory` (M_S, M_L, J from the
//!   paper's Table 7; Plain residual on recall and sort).
//! - `ctm`: `CoreOptions::ctm_paper()` + `NoMemory`, same M_S.
//! - `ctm-ext`: `ctm` with M_S = M_S + M_L (the paper's 26-slot arm on
//!   sort length-generalisation).
//! - `cmm-stm`: `cmm` with M_L = 0 and M_S = M_S + M_L.
//! Width `d` is the largest multiple of `heads` whose parameter count is
//! <= `--budget` (paper: 500K recall, 60K sort-lg), so arms are
//! parameter-matched from below. `--threads T` splits each batch into T
//! shards on T tapes and sums their gradients (same update as one tape, up
//! to float summation order).

use std::io::Write;
use std::time::Instant;

use modgrad_autograd::{Eager, Ops, Tape};
use modgrad_compute::neuron::SimpleRng;
use modgrad_ctm::cmm::{
    CmmConfig, CmmMemory, CoreOptions, Ctm, CtmCoreConfig, InitState, Nlm, NoMemory, Pairing, ParamStore, Reset,
    Residual, WorkingMemory,
};
use modgrad_traits::optim::{adam_bias_correction, adamw_update};

// ─── tasks ──────────────────────────────────────────────────

/// One batch of episodes: per step `[batch, d_in]` inputs, and for the
/// scored steps their `[batch, out]` binary targets.
struct Batch {
    xs: Vec<Vec<f32>>,
    /// `(step, targets [batch·out])`.
    scored: Vec<(usize, Vec<f32>)>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Task { Recall, SortLg }

impl Task {
    fn d_in(self) -> usize { match self { Task::Recall => 8, Task::SortLg => 6 } }
    fn out(self) -> usize { match self { Task::Recall => 6, Task::SortLg => 4 } }
    /// (M_S, M_L, J): Table 7 for recall; §4.1 / D.3 for sort-lg (M_S 4,
    /// M_L 22; J not stated, Table 7's Priority Sort J = 2 used).
    fn cmm_shape(self) -> (usize, usize, usize) { match self { Task::Recall => (10, 32, 1), Task::SortLg => (4, 22, 2) } }
    fn name(self) -> &'static str { match self { Task::Recall => "recall", Task::SortLg => "sort-lg" } }
    /// Training length for a batch (sort-lg: one N per batch, N ∈ 4..=16
    /// balanced over each epoch's 13 batches; recall: fixed layout).
    fn train_len(self, step_in_epoch: usize) -> usize { match self { Task::Recall => 0, Task::SortLg => 4 + step_in_epoch % 13 } }
    fn eval_lens(self) -> Vec<usize> { match self { Task::Recall => vec![0], Task::SortLg => vec![4, 8, 12, 16, 20, 30, 40, 50] } }

    /// Associative recall (App. D.2): N ∈ {2..6} items of 3 vectors × 6 bits,
    /// zero-padded to 18 steps, delimiter, 3-step query item, delimiter,
    /// 3 output steps; target = the item after the query (query drawn from
    /// the first N−1). Channels: 6 data bits, delimiter-1 flag, delimiter-2
    /// flag. 26 steps.
    ///
    /// Sort length-generalisation (App. D.3): `n` items (priority U[−1,1],
    /// W = 4 random bits), then K = 4 query steps; target at query step k =
    /// the bits of the item with the k-th lowest priority. Channels: 4 bits,
    /// priority, query flag. n + 4 steps.
    fn batch(self, rng: &mut SimpleRng, batch: usize, n: usize) -> Batch {
        let bit = |rng: &mut SimpleRng| rng.below(2) as f32;
        match self {
            Task::Recall => {
                let (di, w) = (8, 6);
                let mut xs = vec![vec![0.0f32; batch * di]; 26];
                let mut tg = vec![vec![0.0f32; batch * w]; 3];
                for b in 0..batch {
                    let n = 2 + rng.below(5);
                    let items: Vec<Vec<f32>> = (0..n).map(|_| (0..3 * w).map(|_| bit(rng)).collect()).collect();
                    for (k, it) in items.iter().enumerate() {
                        for v in 0..3 { xs[3 * k + v][b * di..b * di + w].copy_from_slice(&it[v * w..(v + 1) * w]); }
                    }
                    xs[18][b * di + 6] = 1.0;
                    let q = rng.below(n - 1);
                    for v in 0..3 { xs[19 + v][b * di..b * di + w].copy_from_slice(&items[q][v * w..(v + 1) * w]); }
                    xs[22][b * di + 7] = 1.0;
                    for v in 0..3 { tg[v][b * w..(b + 1) * w].copy_from_slice(&items[q + 1][v * w..(v + 1) * w]); }
                }
                Batch { xs, scored: tg.into_iter().enumerate().map(|(v, t)| (23 + v, t)).collect() }
            }
            Task::SortLg => {
                let (di, w, k) = (6, 4, 4);
                let mut xs = vec![vec![0.0f32; batch * di]; n + k];
                let mut tg = vec![vec![0.0f32; batch * w]; k];
                for b in 0..batch {
                    let items: Vec<(f32, Vec<f32>)> =
                        (0..n).map(|_| (rng.next_f32() * 2.0 - 1.0, (0..w).map(|_| bit(rng)).collect())).collect();
                    for (s, (p, v)) in items.iter().enumerate() {
                        xs[s][b * di..b * di + w].copy_from_slice(v);
                        xs[s][b * di + w] = *p;
                    }
                    let mut order: Vec<usize> = (0..n).collect();
                    order.sort_by(|&i, &j| items[i].0.total_cmp(&items[j].0));
                    for q in 0..k {
                        xs[n + q][b * di + w + 1] = 1.0;
                        tg[q][b * w..(b + 1) * w].copy_from_slice(&items[order[q]].1);
                    }
                }
                Batch { xs, scored: tg.into_iter().enumerate().map(|(q, t)| (n + q, t)).collect() }
            }
        }
    }
}

// ─── arms ───────────────────────────────────────────────────

#[derive(Clone, Debug)]
struct Arm {
    name: String,
    memory: bool,
    opts: CoreOptions,
    m_s: usize,
    cmm: CmmConfig,
    syn_depth: usize,
    nlm_hidden: usize,
}

fn parse_kv(args: &[String]) -> std::collections::HashMap<String, String> {
    let mut m = std::collections::HashMap::new();
    let mut i = 0;
    while i < args.len() {
        let k = args[i].trim_start_matches("--").to_string();
        let v = args.get(i + 1).cloned().unwrap_or_default();
        m.insert(k, v);
        i += 2;
    }
    m
}

fn build_arm(task: Task, name: &str, kv: &std::collections::HashMap<String, String>) -> Arm {
    let (m_s, m_l, j) = task.cmm_shape();
    let heads: usize = kv.get("heads").map(|v| v.parse().unwrap()).unwrap_or(4);
    let cmm = CmmConfig { m_l, blocks: j, heads, residual: Residual::Plain, ..Default::default() };
    let mut arm = match name {
        "cmm" => Arm { name: name.into(), memory: true, opts: CoreOptions::cmm_paper(), m_s, cmm, syn_depth: 8, nlm_hidden: 0 },
        "cmm-stm" => Arm { name: name.into(), memory: true, opts: CoreOptions::cmm_paper(), m_s: m_s + m_l, cmm: CmmConfig { m_l: 0, ..cmm }, syn_depth: 8, nlm_hidden: 0 },
        "ctm" => Arm { name: name.into(), memory: false, opts: CoreOptions::ctm_paper(), m_s, cmm, syn_depth: 8, nlm_hidden: 0 },
        "ctm-ext" => Arm { name: name.into(), memory: false, opts: CoreOptions::ctm_paper(), m_s: m_s + m_l, cmm, syn_depth: 8, nlm_hidden: 0 },
        _ => panic!("unknown arm {name}"),
    };
    // Ablation overrides (one difference at a time; docs/design/cmm-repro.md §4).
    if let Some(v) = kv.get("residual") { arm.cmm.residual = if v == "gated" { Residual::Gated } else { Residual::Plain }; }
    if let Some(v) = kv.get("init") { arm.opts.init_state = if v == "learned" { InitState::Learned } else { InitState::Zeros }; }
    if let Some(v) = kv.get("nlm") {
        arm.opts.nlm = match v.as_str() { "two" => Nlm::TwoStage, "glu" => Nlm::SuperGlu, "glu-ln" => Nlm::SuperGluLn, _ => panic!("nlm {v}") };
    }
    if let Some(v) = kv.get("pairs") { arm.opts.pairing = if v == "distinct" { Pairing::Distinct } else { Pairing::Ordered }; }
    if let Some(v) = kv.get("sync-rms") { arm.opts.sync_rmsnorm = v == "1"; }
    if let Some(v) = kv.get("syn-out-ln") { arm.opts.syn_out_ln = v == "1"; }
    if let Some(v) = kv.get("syn-depth") { arm.syn_depth = v.parse().unwrap(); }
    if let Some(v) = kv.get("nlm-hidden") { arm.nlm_hidden = v.parse().unwrap(); }
    if arm.opts.nlm == Nlm::TwoStage && arm.nlm_hidden == 0 { arm.nlm_hidden = 4; }
    if arm.nlm_hidden == 0 { arm.nlm_hidden = 1; } // unused by SuperGlu NLMs
    arm
}

fn core_cfg(task: Task, arm: &Arm, d: usize) -> CtmCoreConfig {
    // CMM App. A.3: d sync pairs.
    CtmCoreConfig { d_in: task.d_in(), d, m_s: arm.m_s, nlm_hidden: arm.nlm_hidden, n_sync: d, out_dims: task.out(), syn_depth: arm.syn_depth }
}

fn count<M: WorkingMemory>(task: Task, arm: &Arm, d: usize, mem: &M::Config) -> usize {
    let mut st = ParamStore::new();
    let _: Ctm<M> = Ctm::build_with("ctm", core_cfg(task, arm, d), arm.opts, mem, &mut st, &mut SimpleRng::new(0));
    st.len()
}

fn params_at(task: Task, arm: &Arm, d: usize) -> usize {
    if arm.memory { count::<CmmMemory>(task, arm, d, &arm.cmm) } else { count::<NoMemory>(task, arm, d, &()) }
}

fn width_for_budget(task: Task, arm: &Arm, budget: usize) -> usize {
    let step = if arm.memory { arm.cmm.heads } else { 1 };
    let mut d = 16usize.next_multiple_of(step);
    while params_at(task, arm, d + step) <= budget { d += step; }
    d
}

// ─── training ───────────────────────────────────────────────

struct Hyper { ckpt: Option<String>, lr: f32, wd: f32, threads: usize, batch: usize, clip: f32, epochs: usize, steps_per_epoch: usize, eval_every: usize, eval_n: usize, final_n: usize }

/// Mean BCE-with-logits over all scored bits: softplus(x) − y·x.
fn bce<O: Ops>(o: &mut O, logits: &O::Val, y: &[f32], batch: usize, w: usize) -> O::Val {
    let t = o.constant(modgrad_autograd::Tensor::from_slice(y, batch, w));
    let sp = o.softplus(logits);
    let yx = o.mul(&t, logits);
    let l = o.sub(&sp, &yx);
    o.sum(&l)
}

#[derive(Default, Clone, Copy)]
struct Eval { bce: f64, bit_acc: f64, item_acc: f64 }

fn evaluate<M: WorkingMemory>(m: &Ctm<M>, store: &ParamStore, task: Task, seed: u64, n: usize, batch: usize, len: usize) -> Eval {
    // Held-out: its own RNG domain, the same episodes for every arm at a seed.
    let mut rng = SimpleRng::new(0xE7A1_0000_0000 ^ seed ^ ((len as u64) << 20));
    let w = task.out();
    let (mut loss, mut bits, mut bits_ok, mut items, mut items_ok) = (0.0f64, 0usize, 0usize, 0usize, 0usize);
    let mut e = Eager;
    let p = store.lift(&mut e);
    for _ in 0..n.div_ceil(batch) {
        let bt = task.batch(&mut rng, batch, len);
        let xv: Vec<_> = bt.xs.iter().map(|x| Ctm::<M>::input(&mut e, x, batch, task.d_in())).collect();
        let ys = m.forward(&mut e, &p, &xv, batch, &Reset::Learned);
        let mut ok = vec![true; batch];
        for (s, y) in &bt.scored {
            let l = bce(&mut e, &ys[*s], y, batch, w);
            loss += l.data[0] as f64;
            for b in 0..batch {
                for i in 0..w {
                    let pred = (ys[*s].data[b * w + i] > 0.0) as u8 as f32;
                    let hit = pred == y[b * w + i];
                    bits += 1;
                    bits_ok += hit as usize;
                    ok[b] &= hit;
                }
            }
        }
        items += batch;
        items_ok += ok.iter().filter(|&&x| x).count();
    }
    Eval { bce: loss / bits as f64, bit_acc: bits_ok as f64 / bits as f64, item_acc: items_ok as f64 / items as f64 }
}

fn emit(out: &mut Option<std::fs::File>, line: String) {
    println!("{line}");
    if let Some(f) = out { writeln!(f, "{line}").unwrap(); f.flush().unwrap(); }
}

fn run<M: WorkingMemory + Sync>(task: Task, arm: &Arm, mem: &M::Config, d: usize, seed: u64, h: &Hyper, probe: usize, out: &mut Option<std::fs::File>) {
    let mut rng = SimpleRng::new(seed.wrapping_mul(0x9E37_79B9).wrapping_add(17));
    let mut store = ParamStore::new();
    let m: Ctm<M> = Ctm::build_with("ctm", core_cfg(task, arm, d), arm.opts, mem, &mut store, &mut rng);
    let n = store.len();
    emit(out, format!(
        "{{\"kind\":\"config\",\"task\":\"{}\",\"arm\":\"{}\",\"seed\":{seed},\"d\":{d},\"params\":{n},\"m_s\":{},\"m_l\":{},\"blocks\":{},\"heads\":{},\"memory\":{},\"opts\":{},\"residual\":\"{:?}\",\"syn_depth\":{},\"lr\":{},\"batch\":{},\"clip\":{},\"epochs\":{},\"steps_per_epoch\":{}}}",
        task.name(), arm.name, arm.m_s, if arm.memory { arm.cmm.m_l } else { 0 }, arm.cmm.blocks, arm.cmm.heads, arm.memory,
        serde_json::to_string(&arm.opts).unwrap(), arm.cmm.residual, arm.syn_depth, h.lr, h.batch, h.clip, h.epochs, h.steps_per_epoch));
    let (mut mo, mut vo) = (vec![0.0f32; n], vec![0.0f32; n]);
    // `--ckpt PATH`: training data are drawn from a per-epoch RNG
    // (`mix_seed(seed, epoch)`), and params + Adam moments + step are saved
    // after every eval epoch, so a killed run resumes exactly at the last
    // saved epoch. Without `--ckpt`: one RNG stream for the whole run (the
    // original behaviour, used by the sort-lg runs).
    let ckpt = h.ckpt.clone();
    let mut data = SimpleRng::new(seed.wrapping_mul(7919).wrapping_add(1));
    let mut start = 1usize;
    if let Some(path) = &ckpt {
        if let Ok(bytes) = std::fs::read(path) {
            let f: Vec<f32> = bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            assert_eq!(f.len(), 3 * n + 1, "checkpoint {path} does not match this model ({} vs {})", f.len(), 3 * n + 1);
            store.data.copy_from_slice(&f[..n]);
            mo.copy_from_slice(&f[n..2 * n]);
            vo.copy_from_slice(&f[2 * n..3 * n]);
            start = f[3 * n] as usize + 1;
            emit(out, format!("{{\"kind\":\"resume\",\"step\":{}}}", start - 1));
        }
    }
    let w = task.out();
    let total = if probe > 0 { probe } else { h.epochs * h.steps_per_epoch };
    let t0 = Instant::now();
    let mut run_loss = 0.0f64;
    let shards = h.threads.max(1);
    assert!(h.batch % shards == 0, "batch {} not divisible by threads {shards}", h.batch);
    let sb = h.batch / shards;
    for step in start..=total {
        if ckpt.is_some() && (step - 1) % h.steps_per_epoch == 0 {
            let epoch = ((step - 1) / h.steps_per_epoch) as u64;
            data = SimpleRng::new(modgrad_compute::neuron::mix_seed(seed.wrapping_mul(7919).wrapping_add(1), epoch));
        }
        let bt = task.batch(&mut data, h.batch, task.train_len((step - 1) % h.steps_per_epoch));
        let nbits = (bt.scored.len() * h.batch * w) as f32;
        // Shard s takes batch rows s·sb..(s+1)·sb of every step.
        let shard = |s: usize| -> (f32, Vec<f32>) {
            let rows = |v: &[f32], c: usize| v[s * sb * c..(s + 1) * sb * c].to_vec();
            let mut t = Tape::new();
            let leaves = store.lift_tape(&mut t);
            let xv: Vec<_> = bt.xs.iter().map(|x| Ctm::<M>::input(&mut t, &rows(x, task.d_in()), sb, task.d_in())).collect();
            let ys = m.forward(&mut t, &leaves, &xv, sb, &Reset::Learned);
            let mut tot = None;
            for (st, y) in &bt.scored {
                let l = bce(&mut t, &ys[*st], &rows(y, w), sb, w);
                tot = Some(match tot { None => l, Some(a) => t.add(a, l) });
            }
            let root = t.scalar_mul(tot.unwrap(), 1.0 / nbits);
            let loss = t.vals[root.0].data[0];
            let gr = t.backward(root);
            if std::env::var("CMM_DEBUG").is_ok() {
                // Highest-id node whose gradient is non-finite (closest to the root).
                let bad = (0..t.vals.len()).rev().find(|&i| gr.get(modgrad_autograd::Var(i)).data.iter().any(|x| !x.is_finite()));
                if let Some(i) = bad {
                    let fwd_bad = t.vals[i].data.iter().any(|x| !x.is_finite());
                    let gmax = gr.get(modgrad_autograd::Var(i)).data.iter().filter(|x| x.is_finite()).fold(0f32, |a, x| a.max(x.abs()));
                    eprintln!("shard {s}: first non-finite grad at var {i} of {} ({:?}); fwd non-finite {fwd_bad}; shape {}x{}; finite |g| max {gmax}",
                        t.vals.len(), format!("{:?}", t.nodes[i]).chars().take(160).collect::<String>(), t.vals[i].rows, t.vals[i].cols);
                    for j in i + 1..(i + 4).min(t.vals.len()) { eprintln!("   next {j}: {}", format!("{:?}", t.nodes[j]).chars().take(120).collect::<String>()); }
                    let (r, c) = (t.vals[i].rows, t.vals[i].cols);
                    for row in 0..r {
                        let gg = &gr.get(modgrad_autograd::Var(i)).data[row * c..(row + 1) * c];
                        if gg.iter().any(|x| !x.is_finite()) {
                            let xv = &t.vals[i].data[row * c..(row + 1) * c];
                            let mean = xv.iter().sum::<f32>() / c as f32;
                            let var = xv.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / c as f32;
                            eprintln!("   row {row}: x[0..4] {:?} mean {mean:e} var {var:e}; g[0..4] {:?}; next-grad row {:?}", &xv[..4], &gg[..4],
                                &gr.get(modgrad_autograd::Var(i + 1)).data[row * c..row * c + 4]);
                        }
                    }
                    for j in (i.saturating_sub(3))..=i { eprintln!("   node {j}: {}", format!("{:?}", t.nodes[j]).chars().take(120).collect::<String>()); }
                }
            }
            (loss, store.collect_grads(&gr, &leaves))
        };
        let parts: Vec<(f32, Vec<f32>)> = if shards == 1 { vec![shard(0)] } else {
            std::thread::scope(|sc| {
                let hs: Vec<_> = (0..shards).map(|s| { let f = &shard; sc.spawn(move || f(s)) }).collect();
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            })
        };
        let mut g = vec![0.0f32; n];
        for (l, gs) in &parts {
            run_loss += *l as f64;
            for (a, b) in g.iter_mut().zip(gs) { *a += b; }
        }
        let norm = g.iter().map(|x| x * x).sum::<f32>().sqrt();
        if std::env::var("CMM_DEBUG").is_ok() && step <= 30 { eprintln!("step {step} grad norm {norm:e}"); }
        if !norm.is_finite() {
            let bad: Vec<String> = store.entries.iter()
                .filter(|e| g[e.offset..e.offset + e.rows * e.cols].iter().any(|x| !x.is_finite()))
                .map(|e| e.name.clone()).collect();
            let losses: Vec<f32> = parts.iter().map(|p| p.0).collect();
            emit(out, format!("{{\"kind\":\"nonfinite\",\"step\":{step},\"shard_losses\":{losses:?},\"params\":{bad:?}}}"));
            std::process::exit(3);
        }
        let scale = if norm > h.clip { h.clip / norm } else { 1.0 };
        let (c1, c2) = adam_bias_correction(0.9, 0.999, step as u32);
        adamw_update(&mut store.data, &g, &mut mo, &mut vo, h.lr, 0.9, 0.999, 1e-8, h.wd, c1, c2, scale);
        if probe > 0 { continue; }
        if step % h.steps_per_epoch == 0 {
            let epoch = step / h.steps_per_epoch;
            if epoch % h.eval_every == 0 && epoch < h.epochs {
                let mut per = String::new();
                for len in task.eval_lens() {
                    let ev = evaluate(&m, &store, task, seed, h.eval_n, h.batch, len);
                    per += &format!("{}{{\"len\":{len},\"bce\":{:.6e},\"bit_acc\":{:.6},\"item_acc\":{:.6}}}", if per.is_empty() { "" } else { "," }, ev.bce, ev.bit_acc, ev.item_acc);
                }
                emit(out, format!("{{\"kind\":\"eval\",\"epoch\":{epoch},\"train_bce\":{:.6e},\"evals\":[{per}],\"secs\":{:.0}}}",
                    run_loss / (h.eval_every * h.steps_per_epoch) as f64, t0.elapsed().as_secs_f64()));
                run_loss = 0.0;
                if let Some(path) = &ckpt {
                    let mut b = Vec::with_capacity((3 * n + 1) * 4);
                    for v in store.data.iter().chain(&mo).chain(&vo).chain(std::iter::once(&(step as f32))) { b.extend_from_slice(&v.to_le_bytes()); }
                    let tmp = format!("{path}.tmp");
                    std::fs::write(&tmp, &b).unwrap();
                    std::fs::rename(&tmp, path).unwrap();
                }
            }
        }
    }
    if probe > 0 {
        let s = t0.elapsed().as_secs_f64();
        emit(out, format!("{{\"kind\":\"probe\",\"task\":\"{}\",\"arm\":\"{}\",\"d\":{d},\"params\":{n},\"steps\":{probe},\"secs_per_step\":{:.4}}}", task.name(), arm.name, s / probe as f64));
        return;
    }
    let mut per = String::new();
    for len in task.eval_lens() {
        let ev = evaluate(&m, &store, task, seed, h.final_n, h.batch, len);
        per += &format!("{}{{\"len\":{len},\"bce\":{:.6e},\"bit_acc\":{:.6},\"item_acc\":{:.6}}}", if per.is_empty() { "" } else { "," }, ev.bce, ev.bit_acc, ev.item_acc);
    }
    emit(out, format!("{{\"kind\":\"final\",\"task\":\"{}\",\"arm\":\"{}\",\"seed\":{seed},\"params\":{n},\"epochs\":{},\"evals\":[{per}],\"secs\":{:.0}}}",
        task.name(), arm.name, h.epochs, t0.elapsed().as_secs_f64()));
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let kv = parse_kv(&args);
    let get = |k: &str, d: &str| kv.get(k).cloned().unwrap_or_else(|| d.to_string());
    let task = match get("task", "recall").as_str() { "recall" => Task::Recall, "sort-lg" => Task::SortLg, t => panic!("task {t}") };
    let arm = build_arm(task, &get("arm", "cmm"), &kv);
    let budget: usize = get("budget", "500000").parse().unwrap();
    let d: usize = match kv.get("d") { Some(v) => v.parse().unwrap(), None => width_for_budget(task, &arm, budget) };
    let seed: u64 = get("seed", "0").parse().unwrap();
    let h = Hyper {
        ckpt: kv.get("ckpt").cloned(),
        lr: get("lr", "1e-4").parse().unwrap(),
        wd: get("wd", "0").parse().unwrap(),
        threads: get("threads", "1").parse().unwrap(),
        batch: get("batch", "32").parse().unwrap(),
        clip: get("clip", "50").parse().unwrap(),
        epochs: get("epochs", "1000").parse().unwrap(),
        steps_per_epoch: get("episodes-per-epoch", "6400").parse::<usize>().unwrap() / get("batch", "32").parse::<usize>().unwrap(),
        eval_every: get("eval-every", "10").parse().unwrap(),
        eval_n: get("eval-n", "1024").parse().unwrap(),
        final_n: get("final-n", "6400").parse().unwrap(),
    };
    let probe: usize = get("probe", "0").parse().unwrap();
    let mut out = kv.get("out").map(|p| std::fs::OpenOptions::new().create(true).append(true).open(p).unwrap());
    if arm.memory { run::<CmmMemory>(task, &arm, &arm.cmm, d, seed, &h, probe, &mut out) }
    else { run::<NoMemory>(task, &arm, &(), d, seed, &h, probe, &mut out) }
}
