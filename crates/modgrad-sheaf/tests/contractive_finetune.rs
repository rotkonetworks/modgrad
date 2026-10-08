//! PIECE-0 GO/NO-GO PROBE: can training pressure make the Sheaf-ADMM forward a
//! CONTRACTION (ρ(J)<1) — and does maze accuracy survive?
//!
//! We fine-tune the real checkpoint with `total = CE(task) + λ·‖Δs‖²_tail`, the
//! contractivity surrogate, and watch ρ(J) and solve-rate move TOGETHER. Three
//! decisive outcomes:
//!   • ρ drops < 1, accuracy holds → contractivity is free; implicit-diff applies,
//!     "run-longer" becomes usable. GO (scale up on a real train set).
//!   • ρ drops, accuracy craters     → expansion is load-bearing; this task is not
//!     a contraction. STOP the fixed-point program (deep negative result).
//!   • ρ won't drop under pressure    → architecture can't be made contractive.
//!
//! Report-only, `#[ignore]` (slow + mutates params in-memory). Run explicitly:
//!   MG_LAMBDA=1 MG_STEPS=60 cargo test -p modgrad-sheaf --test contractive_finetune -- --ignored --nocapture
//! Fine-tunes on a subset of the in-dist `test` split (this is a solver-dynamics
//! probe, NOT a generalization claim — overfitting the probe set is fine).

use std::collections::HashMap;

use modgrad_sheaf::config::SheafConfig;
use modgrad_sheaf::maze::{build_edges, grid_agent_centers, label_patches, patchify, reassemble_argmax, solved};
use modgrad_sheaf::ops::{inverse_softplus, softplus};
use modgrad_sheaf::traced::{admm_spectral_radius_params, build_topo, forward_logits, param_tensors, value_and_grad_logits_contractive, EdgeTopoV};
use modgrad_sheaf::weights::{FlatTensor, SheafWeights};
use modgrad_autograd::{Tape, Tensor, Var};
use serde_json::Value;

const BENCH: &str = "/steam/rotko/modgrad/benchmarks/maze_vs_sakana_v1";

fn tensor(v: &Value) -> FlatTensor {
    FlatTensor {
        shape: v["shape"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect(),
        data: v["data"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect(),
    }
}

/// One maze split reduced to its first `cap` elements (deterministic).
struct Split {
    n_agents: usize,
    batch: usize,
    h: usize,
    w: usize,
    edges: Vec<(usize, usize)>,
    node_pos: Vec<(f32, f32)>,
    centers: Vec<(usize, usize)>,
    patches: Vec<f32>,
    labels: Vec<usize>, // [batch*h*w] token grid labels (for solve-rate)
    targets: Vec<Vec<usize>>, // per-batch CE targets over [n_agents*ps*ps]
}

fn load_split(cfg: &SheafConfig, split: &str, cap: usize) -> Option<Split> {
    load_split_off(cfg, split, cap, 0)
}

/// Like `load_split` but takes elements `[off, off+cap)` — for a disjoint
/// held-out slice (is the trained contractivity general or memorized?).
fn load_split_off(cfg: &SheafConfig, split: &str, cap: usize, off: usize) -> Option<Split> {
    let path = format!("{BENCH}/mazes_{split}.json");
    if !std::path::Path::new(&path).exists() {
        return None;
    }
    let mz: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let (h, w) = (mz["h"].as_u64().unwrap() as usize, mz["w"].as_u64().unwrap() as usize);
    let (stride, conn) = (mz["stride"].as_u64().unwrap() as usize, mz["connectivity"].as_u64().unwrap() as usize);
    let full_batch = mz["batch"].as_u64().unwrap() as usize;
    let off = off.min(full_batch);
    let batch = cap.min(full_batch - off);
    let cells = h * w;
    let all_tokens: Vec<usize> = mz["tokens"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
    let all_labels: Vec<usize> = mz["labels"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
    let tokens = all_tokens[off * cells..(off + batch) * cells].to_vec();
    let labels = all_labels[off * cells..(off + batch) * cells].to_vec();

    let centers = grid_agent_centers(h, w, stride, cfg.patch);
    let edges = build_edges(&centers, stride, conn);
    let node_pos: Vec<(f32, f32)> = centers.iter().map(|&(r, c)| (r as f32, c as f32)).collect();
    let n_agents = centers.len();
    let patches = patchify(cfg, &tokens, batch, h, w, &centers);

    // per-batch CE targets: reshape decoder logits [n_agents, ps*ps*C] → rows
    // [n_agents*ps*ps]; label_patches is [N*B*ps*ps] at (n*batch+bi)*cells+cell.
    let ps_cells = cfg.patch * cfg.patch;
    let lp = label_patches(cfg, &labels, batch, h, w, &centers);
    let mut targets = Vec::with_capacity(batch);
    for bi in 0..batch {
        let mut t = Vec::with_capacity(n_agents * ps_cells);
        for n in 0..n_agents {
            let base = (n * batch + bi) * ps_cells;
            t.extend_from_slice(&lp[base..base + ps_cells]);
        }
        targets.push(t);
    }
    Some(Split { n_agents, batch, h, w, edges, node_pos, centers, patches, labels, targets })
}

/// CE loss over per-batch logit Vars ([n_agents, ps*ps*C]) vs class targets.
fn ce_loss(t: &mut Tape, logits: &[Var], targets: &[Vec<usize>], cfg: &SheafConfig, n_agents: usize) -> Var {
    let (ps_cells, c) = (cfg.patch * cfg.patch, cfg.num_classes);
    let mut acc: Option<Var> = None;
    for (bi, &lg) in logits.iter().enumerate() {
        let rows = t.reshape(lg, n_agents * ps_cells, c);
        let ce = t.softmax_cross_entropy(rows, targets[bi].clone());
        acc = Some(match acc {
            Some(a) => t.add(a, ce),
            None => ce,
        });
    }
    let s = acc.unwrap();
    t.scalar_mul(s, 1.0 / logits.len() as f32)
}

/// Solve-rate + cell-acc on a split via inference (forward_logits → reassemble).
fn eval_solve(params: &[Tensor], sp: &Split, topo: &EdgeTopoV, cfg: &SheafConfig, rho: f32, k: usize) -> (usize, f32) {
    let logits = forward_logits(params, &sp.patches, topo, cfg, rho, sp.n_agents, sp.batch, k);
    let pred = reassemble_argmax(cfg, &logits, sp.batch, sp.h, sp.w, &sp.centers);
    let cells = sp.h * sp.w;
    let mut solved_n = 0;
    let mut hits = 0usize;
    for b in 0..sp.batch {
        let p = &pred[b * cells..(b + 1) * cells];
        let l = &sp.labels[b * cells..(b + 1) * cells];
        if solved(p, l) {
            solved_n += 1;
        }
        hits += p.iter().zip(l).filter(|&(&a, &b)| a == b).count();
    }
    (solved_n, 100.0 * hits as f32 / (sp.batch * cells) as f32)
}

fn mean_rho(params: &[Tensor], sp: &Split, topo: &EdgeTopoV, cfg: &SheafConfig, rho: f32, k_warm: usize, nb: usize) -> f32 {
    let mut s = 0.0f32;
    let n = nb.min(sp.batch);
    for bi in 0..n {
        let rep = admm_spectral_radius_params(params, &sp.patches, topo, cfg, rho, sp.n_agents, sp.batch, bi, k_warm, 30);
        s += rep.rho;
    }
    s / n as f32
}

struct Adam {
    m: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    t: i32,
    lr: f32,
    wd: f32,
}
impl Adam {
    fn new(params: &[Tensor], lr: f32, wd: f32) -> Self {
        let m = params.iter().map(|p| vec![0.0f32; p.data.len()]).collect();
        let v = params.iter().map(|p| vec![0.0f32; p.data.len()]).collect();
        Adam { m, v, t: 0, lr, wd }
    }
    fn step(&mut self, params: &mut [Tensor], grads: &[Tensor]) {
        self.t += 1;
        let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
        let bc1 = 1.0 - b1.powi(self.t);
        let bc2 = 1.0 - b2.powi(self.t);
        for i in 0..params.len() {
            for j in 0..params[i].data.len() {
                let g = grads[i].data[j];
                self.m[i][j] = b1 * self.m[i][j] + (1.0 - b1) * g;
                self.v[i][j] = b2 * self.v[i][j] + (1.0 - b2) * g * g;
                let mh = self.m[i][j] / bc1;
                let vh = self.v[i][j] / bc2;
                params[i].data[j] -= self.lr * (mh / (vh.sqrt() + eps) + self.wd * params[i].data[j]);
            }
        }
    }
}

#[test]
#[ignore]
fn contractivity_finetune_probe() {
    let wpath = std::env::var("MG_WEIGHTS").unwrap_or_else(|_| format!("{BENCH}/sheaf_weights.json"));
    if !std::path::Path::new(&wpath).exists() {
        eprintln!("SKIP: {wpath} not present");
        return;
    }
    let j: Value = serde_json::from_str(&std::fs::read_to_string(&wpath).unwrap()).unwrap();
    let mut m: HashMap<String, FlatTensor> = HashMap::new();
    for (k, v) in j.get("params").unwrap_or(&j).as_object().unwrap() {
        m.insert(k.clone(), tensor(v));
    }
    let cfg = SheafConfig::default();
    let w = SheafWeights::from_flat(&m, cfg.clone());
    let rho = softplus(w.rho_raw + inverse_softplus(cfg.rho_init));

    let cap: usize = std::env::var("MG_BATCH").ok().and_then(|s| s.parse().ok()).unwrap_or(16);
    let Some(sp) = load_split(&cfg, "test", cap) else {
        eprintln!("SKIP: no test split");
        return;
    };
    let topo = build_topo(&sp.edges, &sp.node_pos, &cfg);

    let k: usize = std::env::var("MG_K").ok().and_then(|s| s.parse().ok()).unwrap_or(32);
    let lambda: f32 = std::env::var("MG_LAMBDA").ok().and_then(|s| s.parse().ok()).unwrap_or(1.0);
    let tail: usize = std::env::var("MG_TAIL").ok().and_then(|s| s.parse().ok()).unwrap_or(8);
    let lr: f32 = std::env::var("MG_LR").ok().and_then(|s| s.parse().ok()).unwrap_or(2e-4);
    let steps: usize = std::env::var("MG_STEPS").ok().and_then(|s| s.parse().ok()).unwrap_or(40);
    let every: usize = std::env::var("MG_EVERY").ok().and_then(|s| s.parse().ok()).unwrap_or(8);

    let mut params = param_tensors(&w);
    let mut opt = Adam::new(&params, lr, 0.0);

    println!("\n=== CONTRACTIVITY FINE-TUNE PROBE ===");
    println!("split=test  batch={}  n_agents={}  K={k}  λ={lambda}  tail={tail}  lr={lr}  steps={steps}", sp.batch, sp.n_agents);
    let (s0, c0) = eval_solve(&params, &sp, &topo, &cfg, rho, k);
    let r0 = mean_rho(&params, &sp, &topo, &cfg, rho, k, sp.batch.min(4));
    println!("step   0  |  solve {s0:>3}/{:<3} cell {c0:5.2}%  ρ(J) {r0:.4}", sp.batch);

    for step in 1..=steps {
        let (total, task, pen, grads) = value_and_grad_logits_contractive(
            &params, &sp.patches, &topo, &cfg, rho, sp.n_agents, sp.batch, k, lambda, tail,
            |t, logits| ce_loss(t, logits, &sp.targets, &cfg, sp.n_agents),
        );
        opt.step(&mut params, &grads);
        if step % every == 0 || step == steps {
            let (s, c) = eval_solve(&params, &sp, &topo, &cfg, rho, k);
            let r = mean_rho(&params, &sp, &topo, &cfg, rho, k, sp.batch.min(4));
            println!(
                "step {step:>3}  |  solve {s:>3}/{:<3} cell {c:5.2}%  ρ(J) {r:.4}  |  total {total:.4} task {task:.4} resid {pen:.4}",
                sp.batch
            );
        }
    }

    // ── post-training diagnostics: does contractivity GENERALIZE + PAY OFF? ──
    println!("\n--- post-training diagnostics (contractive params) ---");

    // (1) run-longer curve on the TRAINED in-dist set: a contractive map should
    //     STOP degrading as K grows (the whole point vs. the native ρ>1 model).
    println!("run-longer (trained in-dist set):");
    for kk in [k, k * 2, k * 4] {
        let (s, c) = eval_solve(&params, &sp, &topo, &cfg, rho, kk);
        let r = mean_rho(&params, &sp, &topo, &cfg, rho, kk, sp.batch.min(4));
        println!("  K={kk:<4} solve {s:>3}/{:<3} cell {c:5.2}%  ρ(J) {r:.4}", sp.batch);
    }

    // (2) held-out in-dist slice (never trained on): is ρ<1 general or memorized?
    if let Some(ho) = load_split_off(&cfg, "test", sp.batch, sp.batch) {
        let htopo = build_topo(&ho.edges, &ho.node_pos, &cfg);
        let (s, c) = eval_solve(&params, &ho, &htopo, &cfg, rho, k);
        let r = mean_rho(&params, &ho, &htopo, &cfg, rho, k, ho.batch.min(4));
        println!("held-out in-dist:  solve {s:>3}/{:<3} cell {c:5.2}%  ρ(J) {r:.4}", ho.batch);
    }

    // (3) OOD 2x: did forcing contractivity move OOD at all (and does run-longer
    //     help there now)? This is the first hint of the real generalization payoff.
    if let Some(ood) = load_split(&cfg, "test_ood_2x", 16) {
        let otopo = build_topo(&ood.edges, &ood.node_pos, &cfg);
        for kk in [k, k * 2] {
            let (s, c) = eval_solve(&params, &ood, &otopo, &cfg, rho, kk);
            let r = mean_rho(&params, &ood, &otopo, &cfg, rho, kk, ood.batch.min(4));
            println!("OOD 2x  K={kk:<4} solve {s:>3}/{:<3} cell {c:5.2}%  ρ(J) {r:.4}", ood.batch);
        }
    }
}
