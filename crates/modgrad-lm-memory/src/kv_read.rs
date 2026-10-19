//! Moment K/V read (ctm-lm.md §14 step 2, after DeepSeek-V4.1's CED): the
//! stored rows of one layer (moments, taken after block `from`) feed every
//! upper block as a memory prefix. Each upper block `l` projects the rows
//! into its own keys and values, `K_l = rms(rows)·W_K^l`, `V_l = rms(rows)·W_V^l`
//! (`modgrad_transformer::seq::MemPrefix`), with `W_K^l`, `W_V^l` and the norm
//! initialised from block `l`'s own attention: untrained, the moments are read
//! as if they were real prefix tokens at every layer. Training adapts the
//! projections (the norm scales stay fixed).

use modgrad_transformer::model::GptModel;
use modgrad_transformer::seq::{gemm_nn, gemm_nt, BlockSaved, MemPrefix, Segment};
use modgrad_transformer::tensor::WeightView;
use serde::{Deserialize, Serialize};

use crate::distill::{loss_head, standardise_rows, DistillConfig, LossParts, StudentInput, Target};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MomentKvRead {
    /// Rows are hidden states after this block; memory enters blocks above it.
    pub from: usize,
    /// The blocks that read the memory (ascending, all above `from`).
    pub layers: Vec<usize>,
    pub d: usize,
    pub kvd: usize,
    /// Per read layer: `[kvd × d]` key and value projections (trained).
    pub wk: Vec<Vec<f32>>,
    pub wv: Vec<Vec<f32>>,
    /// Per read layer: RMS norm scale `[d]` and epsilon (fixed).
    pub norm: Vec<Vec<f32>>,
    pub eps: f32,
}

#[derive(Debug, Clone)]
pub struct KvReadGrads { pub wk: Vec<Vec<f32>>, pub wv: Vec<Vec<f32>> }

/// A learned gate on the read (D6, ctm-lm.md §15): per read layer, a logit
/// bias on every memory row, for every query. Kept beside the read (older
/// reads have none); `bias[i]` belongs to `read.layers[i]`. Negative turns
/// the memory down; the read's projections can learn to overcome it where
/// the cue asks for memory.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct KvGate { pub bias: Vec<f32> }

impl KvGate {
    /// The same bias at every read layer.
    pub fn uniform(read: &MomentKvRead, b: f32) -> Self { KvGate { bias: vec![b; read.layers.len()] } }
    /// `(layer, bias)` for `LmInputs::kv_layer_bias`.
    pub fn layer_bias(&self, read: &MomentKvRead) -> Vec<(usize, f32)> {
        assert_eq!(self.bias.len(), read.layers.len(), "gate for another read");
        read.layers.iter().copied().zip(self.bias.iter().copied()).collect()
    }
}

impl KvReadGrads {
    pub fn add(&mut self, o: &KvReadGrads) {
        for (a, b) in self.wk.iter_mut().zip(&o.wk).chain(self.wv.iter_mut().zip(&o.wv)) {
            for (x, y) in a.iter_mut().zip(b) { *x += y; }
        }
    }
    pub fn scale(&mut self, s: f32) {
        for a in self.wk.iter_mut().chain(self.wv.iter_mut()) { a.iter_mut().for_each(|x| *x *= s); }
    }
}

fn rms(row: &[f32], g: &[f32], eps: f32, out: &mut [f32]) {
    let ms = row.iter().map(|x| x * x).sum::<f32>() / row.len() as f32;
    let inv = 1.0 / (ms + eps).sqrt();
    for ((o, x), s) in out.iter_mut().zip(row).zip(g) { *o = x * inv * s; }
}

impl MomentKvRead {
    /// Read into every block above `from`, projections copied from each
    /// block's own attention (either weight precision; the copies are f32).
    pub fn from_model(model: &GptModel, from: usize) -> Self {
        let d = model.config.model_dim.get();
        let layers: Vec<usize> = (from + 1..model.blocks.len()).collect();
        let (mut wk, mut wv, mut norm) = (Vec::new(), Vec::new(), Vec::new());
        let mut kvd = 0;
        let mut eps = 1e-6;
        for &l in &layers {
            let b = &model.blocks[l];
            let (_, nkv, hd) = b.attn.head_dims();
            kvd = nkv * hd;
            wk.push(b.attn.weights.wk.to_f32().into_owned());
            wv.push(b.attn.weights.wv.to_f32().into_owned());
            norm.push(b.attn_norm_scale.clone().expect("llama block"));
            eps = b.norm_eps();
        }
        MomentKvRead { from, layers, d, kvd, wk, wv, norm, eps }
    }

    /// Normalised rows and this read layer's (pre-RoPE) keys and values.
    fn kv(&self, i: usize, rows: &[f32]) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let n = rows.len() / self.d;
        let mut n1 = vec![0.0f32; rows.len()];
        for (o, r) in n1.chunks_mut(self.d).zip(rows.chunks(self.d)) { rms(r, &self.norm[i], self.eps, o); }
        let (mut k, mut v) = (vec![0.0f32; n * self.kvd], vec![0.0f32; n * self.kvd]);
        if n > 0 {
            gemm_nt(&n1, WeightView::F32(&self.wk[i]), &mut k, n, self.d, self.kvd);
            gemm_nt(&n1, WeightView::F32(&self.wv[i]), &mut v, n, self.d, self.kvd);
        }
        (n1, k, v)
    }

    /// Per read layer, the memory keys and values for `rows` (for inference).
    pub fn prepare(&self, rows: &[f32]) -> Vec<(usize, Vec<f32>, Vec<f32>)> {
        (0..self.layers.len()).map(|i| { let (_, k, v) = self.kv(i, rows); (self.layers[i], k, v) }).collect()
    }

    pub fn zero_grads(&self) -> KvReadGrads {
        KvReadGrads { wk: self.wk.iter().map(|w| vec![0.0; w.len()]).collect(), wv: self.wv.iter().map(|w| vec![0.0; w.len()]).collect() }
    }

    pub fn params_mut(&mut self) -> Vec<&mut Vec<f32>> { self.wk.iter_mut().chain(self.wv.iter_mut()).collect() }
}

struct Pass { parts: LossParts, h: Vec<f32>, saved: Vec<BlockSaved>, mem: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)>,
              dlogits: Vec<f32>, dz: Vec<f32>, rows: Vec<usize>, segs: [Segment; 1] }

fn pass(model: &GptModel, read: &MomentKvRead, gate: Option<&KvGate>, rows: &[f32], inp: &StudentInput, target: &Target, cfg: &DistillConfig) -> Pass {
    let d = model.config.model_dim.get();
    let nb = model.blocks.len();
    assert_eq!(inp.layer, read.from, "input computed for another read layer");
    assert!(read.from < cfg.latent.layer && cfg.latent.layer < nb, "latent layer must be above the read");
    assert_eq!(inp.len - inp.start, target.cue_len, "cue doesn't match its target");
    if let Some(g) = gate { assert_eq!(g.bias.len(), read.layers.len(), "gate for another read"); }
    let n_mem = rows.len() / d;
    let segs = [Segment { start: 0, len: inp.len }];
    let mut h = inp.h.clone();
    let mut saved: Vec<BlockSaved> = vec![BlockSaved::default(); nb];
    let mut mem = Vec::with_capacity(read.layers.len());
    let mut zs = Vec::new();
    for li in read.from + 1..nb {
        match read.layers.iter().position(|&l| l == li) {
            Some(i) if n_mem > 0 => {
                let (n1, k, v) = read.kv(i, rows);
                model.blocks[li].forward_seq_prefix(&mut h, &segs, &model.rope, &model.lambdas,
                    MemPrefix { keys: &k, values: &v, n: n_mem, bias: gate.map_or(0.0, |g| g.bias[i]) }, Some(&mut saved[li]));
                mem.push((n1, k, v));
            }
            _ => {
                model.blocks[li].forward_seq(&mut h, &segs, &model.rope, &model.lambdas, Some(&mut saved[li]));
                mem.push((Vec::new(), Vec::new(), Vec::new()));
            }
        }
        if li == cfg.latent.layer { zs = standardise_rows(&cfg.latent, &h[inp.start * d..]); }
    }
    let (parts, dlogits, dz, rows_idx) = loss_head(model, &h, &zs, inp.start, inp.len, target, cfg);
    Pass { parts, h, saved, mem, dlogits, dz, rows: rows_idx, segs }
}

/// The student's loss with the moment K/V read over `rows` (raw states after
/// block `read.from`, `[n × d]`).
pub fn kv_student_loss(model: &GptModel, read: &MomentKvRead, rows: &[f32], inp: &StudentInput, target: &Target, cfg: &DistillConfig) -> LossParts {
    pass(model, read, None, rows, inp, target, cfg).parts
}

/// [`kv_student_loss`] through a gated read.
pub fn kv_gated_loss(model: &GptModel, read: &MomentKvRead, gate: &KvGate, rows: &[f32], inp: &StudentInput, target: &Target, cfg: &DistillConfig) -> LossParts {
    pass(model, read, Some(gate), rows, inp, target, cfg).parts
}

/// Loss and the gradients of the read's projections.
pub fn kv_student_grads(model: &GptModel, read: &MomentKvRead, rows: &[f32], inp: &StudentInput, target: &Target, cfg: &DistillConfig) -> (LossParts, KvReadGrads) {
    let (parts, g, _) = grads_impl(model, read, None, rows, inp, target, cfg);
    (parts, g)
}

/// [`kv_student_grads`] through a gated read; also the gate's gradient.
pub fn kv_gated_grads(model: &GptModel, read: &MomentKvRead, gate: &KvGate, rows: &[f32], inp: &StudentInput, target: &Target, cfg: &DistillConfig) -> (LossParts, KvReadGrads, Vec<f32>) {
    grads_impl(model, read, Some(gate), rows, inp, target, cfg)
}

/// Loss and its gradient w.r.t. the memory rows themselves (`[n × d]`, the
/// read fixed): what a writer upstream of the read (a brain) learns from.
pub fn kv_student_row_grads(model: &GptModel, read: &MomentKvRead, rows: &[f32], inp: &StudentInput, target: &Target, cfg: &DistillConfig) -> (LossParts, Vec<f32>) {
    let (parts, _, _, drows) = grads_all(model, read, None, rows, inp, target, cfg);
    (parts, drows)
}

fn grads_impl(model: &GptModel, read: &MomentKvRead, gate: Option<&KvGate>, rows: &[f32], inp: &StudentInput, target: &Target, cfg: &DistillConfig) -> (LossParts, KvReadGrads, Vec<f32>) {
    let (parts, g, dgate, _) = grads_all(model, read, gate, rows, inp, target, cfg);
    (parts, g, dgate)
}

/// `dx += ∂/∂x` of `y = x / rms(x) ⊙ g` given `dy`.
fn rms_backward(dy: &[f32], x: &[f32], g: &[f32], eps: f32, dx: &mut [f32]) {
    let d = x.len() as f32;
    let ms = x.iter().map(|v| v * v).sum::<f32>() / d;
    let inv = 1.0 / (ms + eps).sqrt();
    let dot: f32 = dy.iter().zip(g).zip(x).map(|((a, b), c)| a * b * c).sum();
    let k = inv * inv * inv * dot / d;
    for (((o, a), b), c) in dx.iter_mut().zip(dy).zip(g).zip(x) { *o += inv * a * b - k * c; }
}

fn grads_all(model: &GptModel, read: &MomentKvRead, gate: Option<&KvGate>, rows: &[f32], inp: &StudentInput, target: &Target, cfg: &DistillConfig) -> (LossParts, KvReadGrads, Vec<f32>, Vec<f32>) {
    let p = pass(model, read, gate, rows, inp, target, cfg);
    let mut drows = vec![0.0f32; rows.len()];
    let mut dgate = vec![0.0f32; read.layers.len()];
    let d = model.config.model_dim.get();
    let n_mem = rows.len() / d;
    let mut g = read.zero_grads();
    let mut dh = vec![0.0f32; p.h.len()];
    model.backward_logits_rows(&p.h, &p.rows, &p.dlogits, &mut dh);
    let nb = model.blocks.len();
    for li in (read.from + 1..nb).rev() {
        if li == cfg.latent.layer {
            for (gr, dzi) in dh[inp.start * d..].iter_mut().zip(&p.dz) { *gr += dzi; }
        }
        let slot = li - read.from - 1;
        match read.layers.iter().position(|&l| l == li) {
            Some(i) if n_mem > 0 => {
                let (n1, _, v) = &p.mem[slot];
                let (dk, dv, db) = model.blocks[li].backward_seq_input_prefix_bias(&mut dh, &p.saved[li], &p.segs, &model.rope, &model.lambdas, v);
                dgate[i] += db;
                // Rows: dn1 = dK·wk + dV·wv, then back through the RMS norm.
                let mut dn1 = vec![0.0f32; n_mem * d];
                gemm_nn(&dk, WeightView::F32(&read.wk[i]), &mut dn1, n_mem, read.kvd, d, false);
                gemm_nn(&dv, WeightView::F32(&read.wv[i]), &mut dn1, n_mem, read.kvd, d, true);
                for r in 0..n_mem {
                    rms_backward(&dn1[r * d..(r + 1) * d], &rows[r * d..(r + 1) * d], &read.norm[i], read.eps, &mut drows[r * d..(r + 1) * d]);
                }
                // dW[o, c] = Σ_rows d(K|V)[row, o] · n1[row, c]
                for (dw, dm) in [(&mut g.wk[i], &dk), (&mut g.wv[i], &dv)] {
                    for r in 0..n_mem {
                        let nr = &n1[r * d..(r + 1) * d];
                        for o in 0..read.kvd {
                            let s = dm[r * read.kvd + o];
                            if s != 0.0 { for (w, x) in dw[o * d..(o + 1) * d].iter_mut().zip(nr) { *w += s * x; } }
                        }
                    }
                }
            }
            _ => model.blocks[li].backward_seq_input(&mut dh, &p.saved[li], &p.segs, &model.rope, &model.lambdas),
        }
    }
    (p.parts, g, dgate, drows)
}

/// Adam over the read's projections.
pub struct KvReadAdam { m: Vec<Vec<f32>>, v: Vec<Vec<f32>>, t: i32, pub lr: f32 }

impl KvReadAdam {
    pub fn new(read: &MomentKvRead, lr: f32) -> Self {
        let z: Vec<Vec<f32>> = read.wk.iter().chain(&read.wv).map(|w| vec![0.0; w.len()]).collect();
        KvReadAdam { m: z.clone(), v: z, t: 0, lr }
    }
    pub fn step(&mut self, read: &mut MomentKvRead, g: &KvReadGrads) {
        self.t += 1;
        let (b1, b2) = (0.9f32, 0.999f32);
        let (c1, c2) = (1.0 - b1.powi(self.t), 1.0 - b2.powi(self.t));
        let grads: Vec<&Vec<f32>> = g.wk.iter().chain(&g.wv).collect();
        for (((p, gr), m), v) in read.params_mut().into_iter().zip(grads).zip(&mut self.m).zip(&mut self.v) {
            for i in 0..p.len() {
                m[i] = b1 * m[i] + (1.0 - b1) * gr[i];
                v[i] = b2 * v[i] + (1.0 - b2) * gr[i] * gr[i];
                p[i] -= self.lr * (m[i] / c1) / ((v[i] / c2).sqrt() + 1e-8);
            }
        }
    }
}

/// Adam over a gate's biases.
pub struct GateAdam { m: Vec<f32>, v: Vec<f32>, t: i32, pub lr: f32 }

impl GateAdam {
    pub fn new(gate: &KvGate, lr: f32) -> Self { GateAdam { m: vec![0.0; gate.bias.len()], v: vec![0.0; gate.bias.len()], t: 0, lr } }
    pub fn step(&mut self, gate: &mut KvGate, g: &[f32]) {
        assert_eq!(g.len(), gate.bias.len());
        self.t += 1;
        let (b1, b2) = (0.9f32, 0.999f32);
        let (c1, c2) = (1.0 - b1.powi(self.t), 1.0 - b2.powi(self.t));
        for i in 0..g.len() {
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * g[i];
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * g[i] * g[i];
            gate.bias[i] -= self.lr * (self.m[i] / c1) / ((self.v[i] / c2).sqrt() + 1e-8);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distill::{student_input, teacher};
    use crate::keys::LayerStats;
    use modgrad_compute::neuron::SimpleRng;
    use modgrad_transformer::seq::tiny_llama_model;

    fn setup() -> (GptModel, DistillConfig, Target, StudentInput, Vec<f32>) {
        let model = tiny_llama_model(21);
        let d = model.config.model_dim.get();
        let mut rng = SimpleRng::new(5);
        let latent = LayerStats { layer: 1, mu: (0..d).map(|_| rng.next_normal() * 0.1).collect(),
                                  inv_sd: (0..d).map(|_| 0.5 + rng.next_f32()).collect() };
        let cfg = DistillConfig { latent, w_latent: 1.0, w_kl: 0.5 };
        let target = teacher(&model, &[3, 14, 15, 9, 2], &[6, 5, 35], &cfg.latent);
        let inp = student_input(&model, 0, &[7], &[6, 5, 35]);
        let rows: Vec<f32> = (0..4 * d).map(|_| rng.next_normal()).collect();
        (model, cfg, target, inp, rows)
    }

    /// Full chain (teacher target → loss → upper blocks with the prefix →
    /// per-layer projections), directional finite differences per layer.
    #[test]
    fn kv_read_gradients_match_fd() {
        let (model, cfg, target, inp, rows) = setup();
        let read = MomentKvRead::from_model(&model, 0);
        let (parts, g) = kv_student_grads(&model, &read, &rows, &inp, &target, &cfg);
        assert!(parts.total() > 0.0);
        let mut rng = SimpleRng::new(9);
        let eps = 3e-3f32;
        for i in 0..read.layers.len() {
            for which in 0..2 {
                let an_g = if which == 0 { &g.wk[i] } else { &g.wv[i] };
                let dir: Vec<f32> = (0..an_g.len()).map(|_| rng.next_normal()).collect();
                let analytic: f64 = dir.iter().zip(an_g).map(|(a, b)| (a * b) as f64).sum();
                let shift = |s: f32| { let mut r = read.clone(); let w = if which == 0 { &mut r.wk[i] } else { &mut r.wv[i] };
                    for (x, dd) in w.iter_mut().zip(&dir) { *x += s * dd; } r };
                let fd = (kv_student_loss(&model, &shift(eps), &rows, &inp, &target, &cfg).total()
                    - kv_student_loss(&model, &shift(-eps), &rows, &inp, &target, &cfg).total()) as f64 / (2.0 * eps as f64);
                assert!((fd - analytic).abs() < 2e-2 * (fd.abs() + 1e-3) + 2e-4, "layer {i} {}: fd {fd} vs analytic {analytic}", ["wk", "wv"][which]);
            }
        }
    }

    /// The gate's gradient, per layer, against finite differences (gate
    /// away from zero, so the bias path is exercised), and the projections'
    /// gradients through the gated read.
    #[test]
    fn gate_gradients_match_fd() {
        let (model, cfg, target, inp, rows) = setup();
        let read = MomentKvRead::from_model(&model, 0);
        let gate = KvGate { bias: (0..read.layers.len()).map(|i| -0.7 + 0.3 * i as f32).collect() };
        let (_, g, dgate) = kv_gated_grads(&model, &read, &gate, &rows, &inp, &target, &cfg);
        let eps = 3e-3f32;
        for i in 0..read.layers.len() {
            let shift = |s: f32| { let mut x = gate.clone(); x.bias[i] += s; x };
            let fd = (kv_gated_loss(&model, &read, &shift(eps), &rows, &inp, &target, &cfg).total()
                - kv_gated_loss(&model, &read, &shift(-eps), &rows, &inp, &target, &cfg).total()) as f64 / (2.0 * eps as f64);
            assert!(fd.abs() > 1e-5, "layer {i}: gate has no effect");
            assert!((fd - dgate[i] as f64).abs() < 2e-2 * (fd.abs() + 1e-3) + 2e-4, "layer {i}: fd {fd} vs analytic {}", dgate[i]);
        }
        let mut rng = SimpleRng::new(10);
        let dir: Vec<f32> = (0..g.wv[0].len()).map(|_| rng.next_normal()).collect();
        let analytic: f64 = dir.iter().zip(&g.wv[0]).map(|(a, b)| (a * b) as f64).sum();
        let shift = |s: f32| { let mut r = read.clone(); for (x, d) in r.wv[0].iter_mut().zip(&dir) { *x += s * d; } r };
        let fd = (kv_gated_loss(&model, &shift(eps), &gate, &rows, &inp, &target, &cfg).total()
            - kv_gated_loss(&model, &shift(-eps), &gate, &rows, &inp, &target, &cfg).total()) as f64 / (2.0 * eps as f64);
        assert!((fd - analytic).abs() < 2e-2 * (fd.abs() + 1e-3) + 2e-4, "gated wv: fd {fd} vs analytic {analytic}");
    }

    /// The rows' gradient (what a brain writing the rows learns from),
    /// directional finite differences.
    #[test]
    fn row_gradients_match_fd() {
        let (model, cfg, target, inp, rows) = setup();
        let read = MomentKvRead::from_model(&model, 0);
        let (_, dr) = kv_student_row_grads(&model, &read, &rows, &inp, &target, &cfg);
        let mut rng = SimpleRng::new(12);
        let eps = 3e-3f32;
        for _ in 0..3 {
            let dir: Vec<f32> = (0..rows.len()).map(|_| rng.next_normal()).collect();
            let analytic: f64 = dir.iter().zip(&dr).map(|(a, b)| (a * b) as f64).sum();
            let shift = |s: f32| rows.iter().zip(&dir).map(|(x, d)| x + s * d).collect::<Vec<f32>>();
            let fd = (kv_student_loss(&model, &read, &shift(eps), &inp, &target, &cfg).total()
                - kv_student_loss(&model, &read, &shift(-eps), &inp, &target, &cfg).total()) as f64 / (2.0 * eps as f64);
            assert!((fd - analytic).abs() < 2e-2 * (fd.abs() + 1e-3) + 2e-4, "rows: fd {fd} vs analytic {analytic}");
        }
    }

    /// A zero gate is the ungated read; a shut gate is the plain model.
    #[test]
    fn zero_gate_is_ungated_and_shut_gate_is_plain() {
        let (model, cfg, target, inp, rows) = setup();
        let read = MomentKvRead::from_model(&model, 0);
        let open = kv_gated_loss(&model, &read, &KvGate::uniform(&read, 0.0), &rows, &inp, &target, &cfg);
        assert_eq!(open, kv_student_loss(&model, &read, &rows, &inp, &target, &cfg));
        let shut = kv_gated_loss(&model, &read, &KvGate::uniform(&read, -1e4), &rows, &inp, &target, &cfg);
        let plain = kv_student_loss(&model, &read, &[], &inp, &target, &cfg);
        assert!((shut.total() - plain.total()).abs() < 1e-4, "{shut:?} vs {plain:?}");
    }

    /// No memory rows: the read is the plain upper blocks.
    #[test]
    fn empty_memory_is_the_plain_model() {
        let (model, cfg, target, inp, _) = setup();
        let read = MomentKvRead::from_model(&model, 0);
        let with = kv_student_loss(&model, &read, &[], &inp, &target, &cfg);
        let ad = crate::adapter::MemoryAdapter::from_heads(&model, 0, &[0], -1e9);
        let plain = crate::distill::student_loss(&model, &ad, &[], &inp, &target, &cfg);
        assert!((with.total() - plain.total()).abs() < 1e-5, "{with:?} vs {plain:?}");
    }
}
