//! Native training harness for the maze Sheaf-ADMM model.
//!
//! Mirrors the reference trainer (`sheaf-admm/src/sheaf_admm/training/loop.py`
//! + `optim.py`, config `configs/experiment/maze_sheaf.yaml`):
//!
//! - masked softmax-CE over per-agent label patches, averaged over the last
//!   `loss_window` ADMM iterates (windowed readout);
//! - AdamW (lr 3e-4, wd 1e-6), 200-step linear warmup → constant lr,
//!   global-norm gradient clip at 1.0 (across ALL params, like optax);
//! - parameter EMA (decay 0.999), used for evaluation;
//! - THE mechanism: per-step `K ~ U[k_min, k_max]` ADMM iteration sampling
//!   (`train_iters_dist: uniform`) — this is what trains the operator into a
//!   convergent contraction so K_eval=100 keeps improving instead of degrading.
//!   A fixed-K mode is kept as a knob strictly for A/B-ing the mechanism.
//!
//! Gradients come from the validated BPTT path (`traced::value_and_grad_logits
//! _window`); this module only wraps the loop around it. Batch elements are
//! independent tapes run in parallel (rayon); their per-element gradients are
//! averaged, which is linear-algebraically identical to the shared-tape batch
//! gradient (see `tests/train_grad_equiv.rs`).

use std::collections::HashMap;
use std::path::Path;

use modgrad_autograd::{Tape, Tensor, Var};
use modgrad_training::optim::{AdamW, AdamWState, Optimizer, OptimizerConfig};
use rayon::prelude::*;
use serde::Deserialize;

use crate::config::{DIR_NAMES, SheafConfig};
use crate::forward::forward;
use crate::maze::{build_edges, grid_agent_centers, label_patches, patchify, reassemble_argmax, solved};
use crate::ops::inverse_softplus;
use crate::traced::{EdgeTopoV, RHO_PARAM, build_topo, param_tensors, rho_from_params, value_and_grad_logits_window};
use crate::weights::{FlatTensor, SheafWeights};

// ─── data ──────────────────────────────────────────────────────────────────

/// A maze split as exported by `benchmarks/maze_vs_sakana_v1/export_mazes.py`:
/// token grids + path labels, all the same `h × w`.
#[derive(Deserialize)]
pub struct MazeSplit {
    pub h: usize,
    pub w: usize,
    pub stride: usize,
    pub connectivity: usize,
    /// Number of mazes in the split (JSON key `batch`).
    #[serde(rename = "batch")]
    pub n: usize,
    pub tokens: Vec<u8>,
    pub labels: Vec<u8>,
}

impl MazeSplit {
    pub fn load(path: &str) -> Result<Self, String> {
        let raw = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        let s: MazeSplit = serde_json::from_str(&raw).map_err(|e| format!("{path}: {e}"))?;
        let cells = s.h * s.w;
        if s.tokens.len() != s.n * cells || s.labels.len() != s.n * cells {
            return Err(format!("{path}: size mismatch (n={} h={} w={})", s.n, s.h, s.w));
        }
        Ok(s)
    }

    /// Truncate to the first `n` mazes (for smoke-scale runs).
    pub fn take(mut self, n: usize) -> Self {
        let n = n.min(self.n);
        let cells = self.h * self.w;
        self.tokens.truncate(n * cells);
        self.labels.truncate(n * cells);
        self.n = n;
        self
    }
}

/// The static per-split graph: agent centers, edges, topology.
pub struct MazeGraph {
    pub centers: Vec<(usize, usize)>,
    pub edges: Vec<(usize, usize)>,
    pub node_pos: Vec<(f32, f32)>,
    pub topo: EdgeTopoV,
    pub n_agents: usize,
    /// Whether every agent patch lies fully inside the grid. When true (all our
    /// odd-sized mazes), the reference's per-cell loss mask is all-ones and the
    /// unmasked fused CE below is EXACTLY the reference loss.
    pub full_coverage: bool,
}

impl MazeGraph {
    pub fn build(cfg: &SheafConfig, h: usize, w: usize, stride: usize, connectivity: usize) -> Self {
        let centers = grid_agent_centers(h, w, stride, cfg.patch);
        let edges = build_edges(&centers, stride, connectivity);
        let node_pos: Vec<(f32, f32)> = centers.iter().map(|&(r, c)| (r as f32, c as f32)).collect();
        let topo = build_topo(&edges, &node_pos, cfg);
        let n_agents = centers.len();
        let b = cfg.patch / 2;
        let full_coverage = centers
            .iter()
            .all(|&(cy, cx)| cy >= b && cx >= b && cy + b < h && cx + b < w);
        MazeGraph { centers, edges, node_pos, topo, n_agents, full_coverage }
    }
}

// ─── deterministic rng (no rand dep) ───────────────────────────────────────

/// xorshift64* — deterministic, seedable; used for shuffling, K-sampling, init.
pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E3779B97F4A7C15).max(1))
    }
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }
    /// Uniform in [0, n).
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
    /// Uniform f32 in [0, 1).
    pub fn uniform(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
    /// Standard normal (Box–Muller).
    pub fn normal(&mut self) -> f32 {
        let u1 = self.uniform().max(1e-7);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }
    pub fn shuffle(&mut self, v: &mut [usize]) {
        for i in (1..v.len()).rev() {
            let j = self.below(i + 1);
            v.swap(i, j);
        }
    }
}

// ─── config ────────────────────────────────────────────────────────────────

/// K-iteration schedule: THE mechanism under test.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum KSchedule {
    /// `K ~ U[min, max]` per training step (the paper's `train_iters_dist:
    /// uniform`, K ∈ [15, 40]). This is what makes K_eval=100 work.
    Uniform { min: usize, max: usize },
    /// Fixed K every step — reproduces our broken 92%/3% checkpoint. Kept only
    /// so the mechanism can be A/B-ed.
    Fixed(usize),
}

impl KSchedule {
    /// Sample K. A `Uniform` range given as `{min > max}` is treated as the
    /// ordered range (no underflow); K is at least 1.
    pub fn sample(&self, rng: &mut Rng) -> usize {
        match *self {
            KSchedule::Uniform { min, max } => {
                let (lo, hi) = (min.min(max), min.max(max));
                (lo + rng.below(hi - lo + 1)).max(1)
            }
            KSchedule::Fixed(k) => k.max(1),
        }
    }
}

/// Paper hyperparameters (maze_sheaf.yaml) as defaults.
#[derive(Clone, Debug)]
pub struct TrainConfig {
    pub lr: f32,
    pub weight_decay: f32,
    pub epochs: usize,
    pub batch_size: usize,
    pub warmup_steps: usize,
    pub grad_clip: f32,
    pub ema_decay: f32,
    pub k_schedule: KSchedule,
    pub k_eval: usize,
    pub loss_window: usize,
    pub seed: u64,
    /// Validate every N epochs (reference `val_interval: 5`). Also validates
    /// after the final epoch.
    pub val_every: usize,
    /// Cap on eval mazes per validation pass (0 = all).
    pub eval_n: usize,
    /// Stop after this many optimizer steps (0 = run all epochs). The
    /// truncated epoch is validated + checkpointed like a final epoch.
    pub max_steps: usize,
}

impl Default for TrainConfig {
    fn default() -> Self {
        TrainConfig {
            lr: 3e-4,
            weight_decay: 1e-6,
            epochs: 50,
            batch_size: 128,
            warmup_steps: 200,
            grad_clip: 1.0,
            ema_decay: 0.999,
            k_schedule: KSchedule::Uniform { min: 15, max: 40 },
            k_eval: 100,
            loss_window: 4,
            seed: 42,
            val_every: 5,
            eval_n: 0,
            max_steps: 0,
        }
    }
}

// ─── flat params <-> named checkpoint (native_solve.rs schema) ─────────────

/// Flax names for the flat params, in EXACTLY `traced::param_tensors` order.
pub fn param_names() -> Vec<String> {
    let e = "MLPEncoderV2_0";
    let d = "ConcatMLPDecoderV2_0";
    let mut v: Vec<String> = Vec::new();
    let dense = |v: &mut Vec<String>, p: String| {
        v.push(format!("{p}/kernel"));
        v.push(format!("{p}/bias"));
    };
    v.push(format!("{e}/input_norm/scale"));
    dense(&mut v, format!("{e}/dense"));
    dense(&mut v, format!("{e}/comm_head/comm_dense"));
    v.push(format!("{e}/comm_head/comm_norm/scale"));
    v.push(format!("{e}/comm_head/comm_norm/bias"));
    dense(&mut v, format!("{e}/objective_heads/q_diag_dense"));
    dense(&mut v, format!("{e}/objective_heads/q_dense"));
    dense(&mut v, format!("{e}/objective_heads/l1_weight_dense"));
    dense(&mut v, format!("{e}/objective_heads/upper_bound_dense"));
    v.push(format!("{e}/lora_pre_ln/scale"));
    v.push(format!("{e}/lora_pre_ln/bias"));
    dense(&mut v, format!("{e}/lora_A_dense"));
    dense(&mut v, format!("{e}/lora_B_dense"));
    v.push(format!("{d}/input_norm/scale"));
    dense(&mut v, format!("{d}/dense"));
    dense(&mut v, format!("{d}/output_dense"));
    for dir in DIR_NAMES {
        v.push(format!("rm/R_{dir}"));
    }
    v.push("rho_raw".to_string());
    v
}

/// Convert flat param tensors back to the named `FlatTensor` map that
/// `SheafWeights::from_flat` (and the JSON checkpoint schema) consume.
/// `param_tensors` already stores kernels `[in, out]` row-major — the Flax
/// layout — so this is a pure re-labelling. Row tensors (`[1, n]` biases /
/// norm scales) export as 1-D `[n]`, and `rho_raw` as a scalar `[]`, matching
/// the reference export.
pub fn params_to_flat_map(params: &[Tensor]) -> HashMap<String, FlatTensor> {
    let names = param_names();
    assert_eq!(names.len(), params.len(), "param/name count mismatch");
    let mut m = HashMap::new();
    for (name, p) in names.iter().zip(params) {
        let shape = if name == "rho_raw" {
            vec![]
        } else if p.rows == 1 && !name.starts_with("rm/") {
            vec![p.cols]
        } else {
            vec![p.rows, p.cols]
        };
        m.insert(name.clone(), FlatTensor { shape, data: p.data.clone() });
    }
    m
}

/// Write a checkpoint JSON `{"params": {name: {shape, data}}}` — the exact
/// schema `native_solve.rs` / `SheafWeights::from_flat` read.
pub fn save_checkpoint(path: &str, params: &[Tensor]) -> std::io::Result<()> {
    let m = params_to_flat_map(params);
    let mut obj = serde_json::Map::new();
    for (k, t) in m {
        obj.insert(
            k,
            serde_json::json!({
                "shape": t.shape,
                "data": t.data,
            }),
        );
    }
    let root = serde_json::json!({ "params": serde_json::Value::Object(obj) });
    if let Some(dir) = Path::new(path).parent() {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(path, serde_json::to_string(&root)?)
}

/// Load flat params (`param_tensors` order, `rho_raw` last) from a checkpoint
/// JSON (same schema). Shapes are checked against `cfg`; malformed JSON, a
/// missing tensor or a shape mismatch is an `Err`. Checkpoints written while
/// rho was frozen may lack `rho_raw`: it then loads as 0 (rho = `rho_init`).
pub fn load_checkpoint(path: &str, cfg: &SheafConfig) -> Result<Vec<Tensor>, String> {
    let raw = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let j: serde_json::Value = serde_json::from_str(&raw).map_err(|e| format!("{path}: {e}"))?;
    let obj = j.get("params").unwrap_or(&j).as_object().ok_or_else(|| format!("{path}: no params object"))?;
    let mut m: HashMap<String, FlatTensor> = HashMap::new();
    for (k, v) in obj {
        let bad = |what: &str| format!("{path}: tensor '{k}': bad {what}");
        let shape = v["shape"]
            .as_array()
            .ok_or_else(|| bad("shape"))?
            .iter()
            .map(|x| x.as_u64().map(|u| u as usize).ok_or_else(|| bad("shape entry")))
            .collect::<Result<Vec<usize>, String>>()?;
        let data = v["data"]
            .as_array()
            .ok_or_else(|| bad("data"))?
            .iter()
            .map(|x| x.as_f64().map(|f| f as f32).ok_or_else(|| bad("data entry")))
            .collect::<Result<Vec<f32>, String>>()?;
        m.insert(k.clone(), FlatTensor { shape, data });
    }
    let w = SheafWeights::from_flat(&m, cfg.clone()).map_err(|e| format!("{path}: {e}"))?;
    Ok(param_tensors(&w))
}

// ─── scratch init (Flax conventions) ───────────────────────────────────────

/// Random init matching the reference (maze_sheaf.yaml resolved):
/// - Dense: lecun-normal kernel (std = 1/sqrt(fan_in)), zero bias;
/// - l1 head: zero kernel, bias = inverse_softplus(0.01);
/// - upper head: zero kernel, bias = inverse_softplus(1.0);
/// - LoRA (`lora_init_style: standard`): A kernel = 0, B kernel = lecun-normal;
/// - norms: scale 1, bias 0 (`comm_norm_type: layernorm`);
/// - restriction maps: orthonormal rows (Gram–Schmidt on gaussian);
/// - rho_raw = 0 (softplus offset makes rho start at rho_init = 0.25), stored
///   as the last param (`RHO_PARAM`, learnable like the reference).
///
/// Divergence from Flax noted honestly: lecun_normal there is a TRUNCATED
/// normal and `orthogonal()` uses QR of a square gaussian; we use plain
/// normals + Gram–Schmidt. Same scale and structure, not bit-identical.
pub fn init_params(cfg: &SheafConfig, seed: u64) -> Vec<Tensor> {
    let mut rng = Rng::new(seed);
    let plen = cfg.patch_len();
    let (dv, de, r, kk, eh, dh) = (cfg.d_v, cfg.d_e, cfg.lora_rank, cfg.num_directions, cfg.enc_hidden, cfg.dec_hidden);

    let lecun = |rng: &mut Rng, fan_in: usize, fan_out: usize| -> Tensor {
        let std = (1.0 / fan_in as f32).sqrt();
        let data: Vec<f32> = (0..fan_in * fan_out).map(|_| rng.normal() * std).collect();
        Tensor::from_slice(&data, fan_in, fan_out)
    };
    let zeros = |r: usize, c: usize| Tensor::zeros(r, c);
    let fill = |v: f32, n: usize| Tensor::from_slice(&vec![v; n], 1, n);
    let ones = |n: usize| fill(1.0, n);

    let mut v: Vec<Tensor> = Vec::new();
    v.push(ones(plen)); // enc input_norm scale
    v.push(lecun(&mut rng, plen, eh));
    v.push(zeros(1, eh));
    v.push(lecun(&mut rng, eh, dv)); // comm_dense
    v.push(zeros(1, dv));
    v.push(ones(dv)); // comm_norm scale
    v.push(zeros(1, dv)); // comm_norm bias
    v.push(lecun(&mut rng, eh, dv)); // q_diag
    v.push(zeros(1, dv));
    v.push(lecun(&mut rng, eh, dv)); // q
    v.push(zeros(1, dv));
    v.push(zeros(eh, dv)); // l1: zero kernel
    v.push(fill(inverse_softplus(0.01), dv)); // l1 bias -> softplus = 0.01
    v.push(zeros(eh, dv)); // upper: zero kernel
    v.push(fill(inverse_softplus(1.0), dv)); // upper bias -> softplus = 1.0
    v.push(ones(eh)); // lora_pre_ln scale
    v.push(zeros(1, eh)); // lora_pre_ln bias
    v.push(zeros(eh, kk * de * r)); // lora_A: zero kernel (standard style)
    v.push(zeros(1, kk * de * r));
    v.push(lecun(&mut rng, eh, kk * dv * r)); // lora_B: lecun
    v.push(zeros(1, kk * dv * r));
    v.push(ones(plen + dv)); // dec input_norm scale
    v.push(lecun(&mut rng, plen + dv, dh));
    v.push(zeros(1, dh));
    v.push(lecun(&mut rng, dh, plen));
    v.push(zeros(1, plen));
    for _ in 0..kk {
        // orthonormal rows [d_e, d_v]: gaussian + Gram–Schmidt
        let mut rows: Vec<Vec<f32>> = (0..de).map(|_| (0..dv).map(|_| rng.normal()).collect()).collect();
        for i in 0..de {
            for j in 0..i {
                let dot: f32 = rows[i].iter().zip(&rows[j]).map(|(a, b)| a * b).sum();
                for d in 0..dv {
                    rows[i][d] -= dot * rows[j][d];
                }
            }
            let n: f32 = rows[i].iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
            for d in 0..dv {
                rows[i][d] /= n;
            }
        }
        let flat: Vec<f32> = rows.into_iter().flatten().collect();
        v.push(Tensor::from_slice(&flat, de, dv));
    }
    v.push(Tensor::zeros(1, 1)); // rho_raw
    debug_assert_eq!(v.len(), RHO_PARAM + 1);
    v
}

// ─── EMA ───────────────────────────────────────────────────────────────────

/// Parameter EMA (decay 0.999): `ema <- d*ema + (1-d)*p`, seeded as a copy.
pub struct Ema {
    pub decay: f32,
    pub shadow: Vec<Tensor>,
}

impl Ema {
    pub fn new(params: &[Tensor], decay: f32) -> Self {
        Ema { decay, shadow: params.to_vec() }
    }
    pub fn update(&mut self, params: &[Tensor]) {
        let d = self.decay;
        for (e, p) in self.shadow.iter_mut().zip(params) {
            for (ev, pv) in e.data.iter_mut().zip(&p.data) {
                *ev = d * *ev + (1.0 - d) * pv;
            }
        }
    }
}

// ─── training step ─────────────────────────────────────────────────────────

/// Global-norm gradient clip across ALL param tensors (optax
/// `clip_by_global_norm` semantics). Returns the pre-clip global norm.
pub fn clip_global_norm(grads: &mut [Tensor], max_norm: f32) -> f32 {
    let mut sq = 0.0f64;
    for g in grads.iter() {
        for &x in &g.data {
            sq += (x as f64) * (x as f64);
        }
    }
    let norm = sq.sqrt() as f32;
    if max_norm > 0.0 && norm > max_norm {
        let s = max_norm / norm;
        for g in grads.iter_mut() {
            for x in g.data.iter_mut() {
                *x *= s;
            }
        }
    }
    norm
}

/// One BPTT training step over a minibatch of maze indices: per-element tapes in
/// parallel, per-element windowed CE (mean over the loss window), gradients
/// averaged over the minibatch. Returns `(mean loss, grads)`.
///
/// Loss identity with the reference: JAX computes, per window iterate,
/// `sum(ce*mask)/sum(mask)` over the whole `[N,B]` block, then means over the
/// window. With full patch coverage (mask all-ones; asserted at graph build)
/// and equal cell counts per element, that equals the mean over elements of
/// the per-element window-mean fused CE computed here.
#[allow(clippy::too_many_arguments)]
pub fn train_step(
    params: &[Tensor],
    split: &MazeSplit,
    graph: &MazeGraph,
    cfg: &SheafConfig,
    idx: &[usize],
    k_iters: usize,
    loss_window: usize,
) -> (f32, Vec<Tensor>) {
    let cells = split.h * split.w;
    let (ps, nc) = (cfg.patch, cfg.num_classes);
    let rows = graph.n_agents * ps * ps;

    let (loss_sum, grads_sum) = idx
        .par_iter()
        .map(|&mi| {
            let toks: Vec<usize> = split.tokens[mi * cells..(mi + 1) * cells].iter().map(|&t| t as usize).collect();
            let labs: Vec<usize> = split.labels[mi * cells..(mi + 1) * cells].iter().map(|&t| t as usize).collect();
            let patches = patchify(cfg, &toks, 1, split.h, split.w, &graph.centers);
            let targets = label_patches(cfg, &labs, 1, split.h, split.w, &graph.centers);
            let loss_fn = |t: &mut Tape, logits: &[Vec<Var>]| -> Var {
                let window = &logits[0]; // batch = 1
                let mut acc: Option<Var> = None;
                for &lg in window {
                    let cells_v = t.reshape(lg, rows, nc);
                    let l = t.softmax_cross_entropy(cells_v, targets.clone());
                    acc = Some(match acc {
                        None => l,
                        Some(a) => t.add(a, l),
                    });
                }
                let a = acc.expect("non-empty window");
                t.scalar_mul(a, 1.0 / window.len() as f32)
            };
            value_and_grad_logits_window(
                params, &patches, &graph.topo, cfg, graph.n_agents, 1, k_iters, loss_window, loss_fn,
            )
        })
        .reduce(
            || (0.0f32, Vec::new()),
            |(la, mut ga), (lb, gb)| {
                if ga.is_empty() {
                    return (la + lb, gb);
                }
                for (a, b) in ga.iter_mut().zip(&gb) {
                    for (x, y) in a.data.iter_mut().zip(&b.data) {
                        *x += y;
                    }
                }
                (la + lb, ga)
            },
        );

    let inv = 1.0 / idx.len() as f32;
    let mut grads = grads_sum;
    for g in grads.iter_mut() {
        for x in g.data.iter_mut() {
            *x *= inv;
        }
    }
    (loss_sum * inv, grads)
}

// ─── evaluation ────────────────────────────────────────────────────────────

pub struct EvalOut {
    pub cell_acc: f32,
    pub solve_rate: f32,
    pub n: usize,
}

/// Evaluate flat params on a split at `k_eval` ADMM iterations: full pipeline
/// (patchify → eager forward → reassemble-argmax → `solved`), reporting cell
/// accuracy and exact-path solve rate (the paper's metrics). Uses the eager,
/// tape-free forward (parity-validated against the traced one) so K=100 over
/// hundreds of mazes stays cheap; mazes run in parallel.
pub fn evaluate(params: &[Tensor], split: &MazeSplit, cfg: &SheafConfig, k_eval: usize, max_n: usize) -> EvalOut {
    let m = params_to_flat_map(params);
    let w = SheafWeights::from_flat(&m, cfg.clone()).expect("flat params always carry every tensor at the config shapes");
    let graph = MazeGraph::build(cfg, split.h, split.w, split.stride, split.connectivity);
    let cells = split.h * split.w;
    let n = if max_n > 0 { max_n.min(split.n) } else { split.n };

    let (solves, hits) = (0..n)
        .into_par_iter()
        .map(|mi| {
            let toks: Vec<usize> = split.tokens[mi * cells..(mi + 1) * cells].iter().map(|&t| t as usize).collect();
            let labs: Vec<usize> = split.labels[mi * cells..(mi + 1) * cells].iter().map(|&t| t as usize).collect();
            let patches = patchify(&w.cfg, &toks, 1, split.h, split.w, &graph.centers);
            let out = forward(&w, &patches, &graph.edges, &graph.node_pos, graph.n_agents, 1, k_eval);
            let pred = reassemble_argmax(&w.cfg, &out.logits, 1, split.h, split.w, &graph.centers);
            let s = solved(&pred, &labs) as usize;
            let h = pred.iter().zip(&labs).filter(|&(&a, &b)| a == b).count();
            (s, h)
        })
        .reduce(|| (0, 0), |(a, b), (c, d)| (a + c, b + d));

    EvalOut {
        cell_acc: hits as f32 / (n * cells) as f32,
        solve_rate: solves as f32 / n as f32,
        n,
    }
}

// ─── fit driver ────────────────────────────────────────────────────────────

pub struct FitReport {
    pub epoch_losses: Vec<f32>,
    /// (epoch, cell_acc, solve_rate) at each validation, on EMA params @ k_eval.
    pub vals: Vec<(usize, f32, f32)>,
    pub best_solve: f32,
    pub best_epoch: usize,
}

/// Maze-major patches `[B·N, patch_len]` and label targets `[B·N·ps·ps]` for a
/// minibatch — the input layout of the fused / GPU training steps.
pub fn batch_inputs(split: &MazeSplit, graph: &MazeGraph, cfg: &SheafConfig, idx: &[usize]) -> (Vec<f32>, Vec<usize>) {
    let cells = split.h * split.w;
    let mut patches = Vec::with_capacity(idx.len() * graph.n_agents * cfg.patch_len());
    let mut targets = Vec::with_capacity(idx.len() * graph.n_agents * cfg.patch * cfg.patch);
    for &mi in idx {
        let toks: Vec<usize> = split.tokens[mi * cells..(mi + 1) * cells].iter().map(|&t| t as usize).collect();
        let labs: Vec<usize> = split.labels[mi * cells..(mi + 1) * cells].iter().map(|&t| t as usize).collect();
        patches.extend(patchify(cfg, &toks, 1, split.h, split.w, &graph.centers));
        targets.extend(label_patches(cfg, &labs, 1, split.h, split.w, &graph.centers));
    }
    (patches, targets)
}

/// One training step's gradient: `(params, minibatch maze indices, K) ->
/// (mean loss, grads)`. The default is the CPU tape (`train_step`);
/// `gpu::GpuTrainer` provides a ROCm one (see `examples/train_maze.rs`).
pub type StepFn<'a> = dyn FnMut(&[Tensor], &[usize], usize) -> (f32, Vec<Tensor>) + 'a;

/// The epoch loop. Trains `params` in place; checkpoints best-by-solve-rate
/// (raw + EMA) under `out_dir` and always leaves `..._last` checkpoints.
/// Gradients come from the validated CPU tape (`train_step`).
#[allow(clippy::too_many_arguments)]
pub fn fit(
    params: &mut Vec<Tensor>,
    train: &MazeSplit,
    val: &MazeSplit,
    cfg: &SheafConfig,
    tc: &TrainConfig,
    out_dir: &str,
) -> FitReport {
    let graph = MazeGraph::build(cfg, train.h, train.w, train.stride, train.connectivity);
    let mut step = |p: &[Tensor], idx: &[usize], k: usize| train_step(p, train, &graph, cfg, idx, k, tc.loss_window);
    fit_with(params, train, val, cfg, tc, out_dir, &mut step)
}

/// `fit` with a caller-supplied gradient step (e.g. the GPU trainer). The
/// step must compute the same loss as `train_step` (windowed CE, batch mean).
#[allow(clippy::too_many_arguments)]
pub fn fit_with(
    params: &mut Vec<Tensor>,
    train: &MazeSplit,
    val: &MazeSplit,
    cfg: &SheafConfig,
    tc: &TrainConfig,
    out_dir: &str,
    step_fn: &mut StepFn,
) -> FitReport {
    assert_eq!(params.len(), RHO_PARAM + 1, "params must be in param_tensors order with rho_raw last");
    let graph = MazeGraph::build(cfg, train.h, train.w, train.stride, train.connectivity);
    assert!(
        graph.full_coverage,
        "train grid has out-of-bounds patch cells; the unmasked CE would diverge from the reference loss"
    );

    let opt_cfg = OptimizerConfig {
        lr: tc.lr,
        weight_decay: tc.weight_decay,
        grad_clip: 0.0, // clip applied globally BEFORE the step (optax semantics)
        ..Default::default()
    };
    let mut opt_states: Vec<AdamWState> = params.iter().map(|p| AdamW::init(p.data.len(), &opt_cfg)).collect();
    let mut ema = Ema::new(params, tc.ema_decay);
    let mut rng = Rng::new(tc.seed);

    let n_train = train.n;
    let steps_per_epoch = n_train / tc.batch_size;
    assert!(steps_per_epoch > 0, "batch_size {} > train set {}", tc.batch_size, n_train);
    println!(
        "fit: {n_train} mazes, {} steps/epoch x {} epochs | k={:?} loss_window={} | lr {} warmup {} clip {} wd {} ema {} | agents={} edges={}",
        steps_per_epoch, tc.epochs, tc.k_schedule, tc.loss_window, tc.lr, tc.warmup_steps, tc.grad_clip,
        tc.weight_decay, tc.ema_decay, graph.n_agents, graph.edges.len()
    );

    let mut report = FitReport { epoch_losses: vec![], vals: vec![], best_solve: -1.0, best_epoch: 0 };
    let mut step = 0usize;
    let mut order: Vec<usize> = (0..n_train).collect();
    let t_start = std::time::Instant::now();

    for epoch in 0..tc.epochs {
        rng.shuffle(&mut order);
        let mut epoch_loss = 0.0f32;
        let mut done_steps = 0usize;
        for b in 0..steps_per_epoch {
            if tc.max_steps > 0 && step >= tc.max_steps {
                break;
            }
            let idx = &order[b * tc.batch_size..(b + 1) * tc.batch_size];
            let k = tc.k_schedule.sample(&mut rng);
            let (loss, mut grads) = step_fn(params, idx, k);
            let gnorm = clip_global_norm(&mut grads, tc.grad_clip);
            // linear warmup 0 -> lr over warmup_steps, then constant
            let lr = if step < tc.warmup_steps {
                tc.lr * (step + 1) as f32 / tc.warmup_steps as f32
            } else {
                tc.lr
            };
            for (pi, p) in params.iter_mut().enumerate() {
                let st = std::mem::replace(&mut opt_states[pi], AdamW::init(0, &opt_cfg));
                opt_states[pi] = AdamW::step(&mut p.data, &grads[pi].data, st, lr, 0.0);
            }
            ema.update(params);
            epoch_loss += loss;
            done_steps += 1;
            step += 1;
            if step <= 3 || step % 50 == 0 {
                println!(
                    "  step {step:5} (ep {epoch:2}) K={k:2} loss {loss:.4} gnorm {gnorm:.3} lr {lr:.2e} rho {:.5} [{:.0}s]",
                    rho_from_params(params, cfg),
                    t_start.elapsed().as_secs_f64()
                );
            }
        }
        epoch_loss /= done_steps.max(1) as f32;
        report.epoch_losses.push(epoch_loss);

        let capped = tc.max_steps > 0 && step >= tc.max_steps;
        let last = epoch + 1 == tc.epochs || capped;
        if (epoch + 1) % tc.val_every == 0 || last {
            let ev = evaluate(&ema.shadow, val, cfg, tc.k_eval, tc.eval_n);
            // raw-params read too: EMA@0.999 lags ~1k steps, so short runs would
            // otherwise look flat. The paper metric (and best-ckpt gate) stays EMA.
            let evr = evaluate(params, val, cfg, tc.k_eval, tc.eval_n);
            println!(
                "epoch {epoch:3} | train loss {epoch_loss:.4} | EMA@K{} val: cell_acc {:.2}% solve {:.1}% ({}/{}) | raw: cell_acc {:.2}% solve {:.1}% | rho {:.5} (EMA {:.5}) [{:.0}s]",
                tc.k_eval,
                100.0 * ev.cell_acc,
                100.0 * ev.solve_rate,
                (ev.solve_rate * ev.n as f32).round() as usize,
                ev.n,
                100.0 * evr.cell_acc,
                100.0 * evr.solve_rate,
                rho_from_params(params, cfg),
                rho_from_params(&ema.shadow, cfg),
                t_start.elapsed().as_secs_f64()
            );
            report.vals.push((epoch, ev.cell_acc, ev.solve_rate));
            if ev.solve_rate > report.best_solve {
                report.best_solve = ev.solve_rate;
                report.best_epoch = epoch;
                save_checkpoint(&format!("{out_dir}/sheaf_native_best.json"), params).expect("ckpt write");
                save_checkpoint(&format!("{out_dir}/sheaf_native_best_ema.json"), &ema.shadow)
                    .expect("ckpt write");
            }
        } else {
            println!(
                "epoch {epoch:3} | train loss {epoch_loss:.4} [{:.0}s]",
                t_start.elapsed().as_secs_f64()
            );
        }
        save_checkpoint(&format!("{out_dir}/sheaf_native_last.json"), params).expect("ckpt write");
        save_checkpoint(&format!("{out_dir}/sheaf_native_last_ema.json"), &ema.shadow).expect("ckpt write");
        if capped {
            break;
        }
    }
    report
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn k_schedule_reversed_range_does_not_underflow() {
        let mut rng = Rng::new(1);
        for _ in 0..1000 {
            let k = KSchedule::Uniform { min: 40, max: 15 }.sample(&mut rng);
            assert!((15..=40).contains(&k), "k={k}");
            assert_eq!(KSchedule::Uniform { min: 7, max: 7 }.sample(&mut rng), 7);
            assert!(KSchedule::Uniform { min: 0, max: 0 }.sample(&mut rng) >= 1);
        }
    }
}
