//! Parameter-matched baseline: a small pre-LN bidirectional transformer
//! encoder over the task's token sequence (manual backward, FD-checked in
//! the tests below).
//!
//! Per task: token embedding [vocab × d] + learned position embedding
//! [seq × d] (encoder) and a linear head (d_feat -> classes).
//! Shared core: L blocks (LN -> MHA -> residual, LN -> GELU MLP(4d) ->
//! residual), final LN, mean-pool over tokens, Linear d -> d_feat.
//! Fixed depth: `k` is ignored.

use crate::model::Model;
use crate::nn::{self, AdamHyper, Head, Param};
use crate::{Example, TaskSpec};
use rand::SeedableRng;
use rayon::prelude::*;

#[derive(Clone, Copy, Debug)]
pub struct TfSize { pub d: usize, pub layers: usize, pub heads: usize, pub d_feat: usize }

struct Block {
    ln1_g: Param, ln1_b: Param,
    wqkv: Param, bqkv: Param, // [3d × d]
    wo: Param, bo: Param,     // [d × d]
    ln2_g: Param, ln2_b: Param,
    w1: Param, b1: Param,     // [4d × d]
    w2: Param, b2: Param,     // [d × 4d]
}

impl Block {
    fn new(d: usize, rng: &mut impl rand::Rng) -> Self {
        Self {
            ln1_g: Param::ones(d), ln1_b: Param::zeros(d),
            wqkv: Param::uniform(3 * d * d, d, rng), bqkv: Param::zeros(3 * d),
            wo: Param::uniform(d * d, d, rng), bo: Param::zeros(d),
            ln2_g: Param::ones(d), ln2_b: Param::zeros(d),
            w1: Param::uniform(4 * d * d, d, rng), b1: Param::zeros(4 * d),
            w2: Param::uniform(4 * d * d, 4 * d, rng), b2: Param::zeros(d),
        }
    }
    fn params(&mut self) -> Vec<&mut Param> {
        vec![&mut self.ln1_g, &mut self.ln1_b, &mut self.wqkv, &mut self.bqkv, &mut self.wo, &mut self.bo,
             &mut self.ln2_g, &mut self.ln2_b, &mut self.w1, &mut self.b1, &mut self.w2, &mut self.b2]
    }
}

struct BlockCache {
    x_in: Vec<f32>, xhat1: Vec<f32>, rstd1: Vec<f32>, h1: Vec<f32>,
    qkv: Vec<f32>, probs: Vec<f32>, attn: Vec<f32>,
    xhat2: Vec<f32>, rstd2: Vec<f32>, h2: Vec<f32>, u: Vec<f32>, gl: Vec<f32>,
}

struct TaskSlot { tok: Param, pos: Param, vocab: usize, seq: usize, head: Head }

pub struct TransformerModel {
    pub size: TfSize,
    blocks: Vec<Block>,
    lnf_g: Param, lnf_b: Param,
    wout: Param, bout: Param,
    tasks: Vec<TaskSlot>,
    hyper: AdamHyper,
    pub clip: f32,
}

impl TransformerModel {
    pub fn new(size: TfSize, seed: u64) -> Self {
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        let d = size.d;
        let blocks = (0..size.layers).map(|_| Block::new(d, &mut rng)).collect();
        Self {
            size, blocks,
            lnf_g: Param::ones(d), lnf_b: Param::zeros(d),
            wout: Param::uniform(size.d_feat * d, d, &mut rng), bout: Param::zeros(size.d_feat),
            tasks: Vec::new(), hyper: AdamHyper::new(1e-3), clip: 1.0,
        }
    }

    fn core_params_mut(&mut self) -> Vec<&mut Param> {
        let mut v: Vec<&mut Param> = Vec::new();
        for b in &mut self.blocks { v.extend(b.params()); }
        v.extend([&mut self.lnf_g, &mut self.lnf_b, &mut self.wout, &mut self.bout]);
        v
    }

    /// Flat `[batch × classes]` logits of the head on the pooled features.
    fn logits_flat(&self, slot: usize, batch: &[Example]) -> Vec<f32> {
        let (feat, ..) = self.forward(slot, batch, false);
        let head = &self.tasks[slot].head;
        nn::linear_fwd(&feat, &head.w.w, &head.b.w, batch.len(), self.size.d_feat, head.dout)
    }

    /// Forward to pooled features; returns (feat [B × d_feat], caches).
    fn forward(&self, slot: usize, batch: &[Example], keep: bool)
        -> (Vec<f32>, Vec<BlockCache>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let d = self.size.d;
        let t = &self.tasks[slot];
        let s = t.seq;
        let bsz = batch.len();
        let rows = bsz * s;
        let mut x = vec![0.0f32; rows * d];
        for (b, ex) in batch.iter().enumerate() {
            for (p, &tk) in ex.tokens.iter().enumerate() {
                let o = &mut x[(b * s + p) * d..][..d];
                let te = &t.tok.w[tk as usize * d..][..d];
                let pe = &t.pos.w[p * d..][..d];
                for j in 0..d { o[j] = te[j] + pe[j]; }
            }
        }
        let mut caches = Vec::new();
        for blk in &self.blocks {
            let x_in = x.clone();
            let (h1, xhat1, rstd1) = nn::ln_fwd(&x, &blk.ln1_g.w, &blk.ln1_b.w, d);
            let qkv = nn::linear_fwd(&h1, &blk.wqkv.w, &blk.bqkv.w, rows, d, 3 * d);
            let (probs, attn) = attn_fwd(d, self.size.heads, &qkv, bsz, s);
            let a = nn::linear_fwd(&attn, &blk.wo.w, &blk.bo.w, rows, d, d);
            for i in 0..x.len() { x[i] += a[i]; }
            let (h2, xhat2, rstd2) = nn::ln_fwd(&x, &blk.ln2_g.w, &blk.ln2_b.w, d);
            let u = nn::linear_fwd(&h2, &blk.w1.w, &blk.b1.w, rows, d, 4 * d);
            let gl: Vec<f32> = u.iter().map(|&v| nn::gelu(v)).collect();
            let m = nn::linear_fwd(&gl, &blk.w2.w, &blk.b2.w, rows, 4 * d, d);
            for i in 0..x.len() { x[i] += m[i]; }
            if keep {
                caches.push(BlockCache { x_in, xhat1, rstd1, h1, qkv, probs, attn, xhat2, rstd2, h2, u, gl });
            }
        }
        let (xf, xhatf, rstdf) = nn::ln_fwd(&x, &self.lnf_g.w, &self.lnf_b.w, d);
        let mut pooled = vec![0.0f32; bsz * d];
        for b in 0..bsz { for p in 0..s { for j in 0..d { pooled[b * d + j] += xf[(b * s + p) * d + j] / s as f32; } } }
        let feat = nn::linear_fwd(&pooled, &self.wout.w, &self.bout.w, bsz, d, self.size.d_feat);
        (feat, caches, xhatf, rstdf, pooled, x)
    }

    pub fn loss_and_grads(&mut self, slot: usize, batch: &[Example]) -> f32 {
        let d = self.size.d;
        let df = self.size.d_feat;
        let bsz = batch.len();
        let s = self.tasks[slot].seq;
        let rows = bsz * s;
        let (feat, caches, xhatf, rstdf, pooled, _) = self.forward(slot, batch, true);
        let targets: Vec<u32> = batch.iter().map(|e| e.target).collect();
        let head = &mut self.tasks[slot].head;
        let logits = nn::linear_fwd(&feat, &head.w.w, &head.b.w, bsz, df, head.dout);
        let (loss, dlog, _) = nn::softmax_ce(&logits, &targets, head.dout);
        let d_feat = nn::linear_bwd(&dlog, &feat, &head.w.w, &mut head.w.g, &mut head.b.g, bsz, df, head.dout, true);
        let d_pooled = nn::linear_bwd(&d_feat, &pooled, &self.wout.w, &mut self.wout.g, &mut self.bout.g, bsz, d, df, true);
        let mut d_xf = vec![0.0f32; rows * d];
        for b in 0..bsz { for p in 0..s { for j in 0..d { d_xf[(b * s + p) * d + j] = d_pooled[b * d + j] / s as f32; } } }
        let mut dx = nn::ln_bwd(&d_xf, &xhatf, &rstdf, &self.lnf_g.w, &mut self.lnf_g.g, &mut self.lnf_b.g, d);
        for (li, c) in caches.iter().enumerate().rev() {
            let blk = &mut self.blocks[li];
            // MLP branch.
            let d_gl = nn::linear_bwd(&dx, &c.gl, &blk.w2.w, &mut blk.w2.g, &mut blk.b2.g, rows, 4 * d, d, true);
            let d_u: Vec<f32> = d_gl.iter().zip(&c.u).map(|(g, &u)| g * nn::gelu_grad(u)).collect();
            let d_h2 = nn::linear_bwd(&d_u, &c.h2, &blk.w1.w, &mut blk.w1.g, &mut blk.b1.g, rows, d, 4 * d, true);
            let d_x2 = nn::ln_bwd(&d_h2, &c.xhat2, &c.rstd2, &blk.ln2_g.w, &mut blk.ln2_g.g, &mut blk.ln2_b.g, d);
            for i in 0..dx.len() { dx[i] += d_x2[i]; }
            // Attention branch.
            let d_attn = nn::linear_bwd(&dx, &c.attn, &blk.wo.w, &mut blk.wo.g, &mut blk.bo.g, rows, d, d, true);
            let d_qkv = attn_bwd(d, self.size.heads, &d_attn, &c.qkv, &c.probs, bsz, s);
            let d_h1 = nn::linear_bwd(&d_qkv, &c.h1, &blk.wqkv.w, &mut blk.wqkv.g, &mut blk.bqkv.g, rows, d, 3 * d, true);
            let d_x1 = nn::ln_bwd(&d_h1, &c.xhat1, &c.rstd1, &blk.ln1_g.w, &mut blk.ln1_g.g, &mut blk.ln1_b.g, d);
            for i in 0..dx.len() { dx[i] += d_x1[i]; }
            let _ = &c.x_in;
        }
        let t = &mut self.tasks[slot];
        for (b, ex) in batch.iter().enumerate() {
            for (p, &tk) in ex.tokens.iter().enumerate() {
                let g = &dx[(b * s + p) * d..][..d];
                for j in 0..d { t.tok.g[tk as usize * d + j] += g[j]; t.pos.g[p * d + j] += g[j]; }
            }
        }
        loss
    }
}

/// Serial C[m×n] = A[m×k]·B (B given by strides), dense row-major C.
fn mm(m: usize, k: usize, n: usize, a: &[f32], rsa: isize, csa: isize, b: &[f32], rsb: isize, csb: isize, c: &mut [f32], acc: bool) {
    unsafe {
        matrixmultiply::sgemm(m, k, n, 1.0, a.as_ptr(), rsa, csa, b.as_ptr(), rsb, csb,
            if acc { 1.0 } else { 0.0 }, c.as_mut_ptr(), n as isize, 1);
    }
}

/// Multi-head attention forward for all (example, head) pairs, parallel over
/// examples; per head Q·Kᵀ and P·V are small GEMMs read straight out of the
/// packed qkv rows (strided views, no gathers).
/// qkv: [B·S × 3d]. Returns (probs [B·H·S·S], out [B·S × d]).
fn attn_fwd(d: usize, h: usize, qkv: &[f32], bsz: usize, s: usize) -> (Vec<f32>, Vec<f32>) {
    let dh = d / h;
    let scale = 1.0 / (dh as f32).sqrt();
    let rs = (3 * d) as isize;
    let mut probs = vec![0.0f32; bsz * h * s * s];
    let mut out = vec![0.0f32; bsz * s * d];
    probs.par_chunks_mut(h * s * s).zip(out.par_chunks_mut(s * d)).enumerate().for_each(|(b, (pb, ob))| {
        let base = &qkv[b * s * 3 * d..(b + 1) * s * 3 * d];
        let mut o_h = vec![0.0f32; s * dh];
        for hh in 0..h {
            let p = &mut pb[hh * s * s..(hh + 1) * s * s];
            // scores[i][j] = q_i · k_j
            mm(s, dh, s, &base[hh * dh..], rs, 1, &base[d + hh * dh..], 1, rs, p, false);
            for i in 0..s {
                let row = &mut p[i * s..(i + 1) * s];
                let mut mx = f32::NEG_INFINITY;
                for v in row.iter_mut() { *v *= scale; mx = mx.max(*v); }
                let mut z = 0.0;
                for v in row.iter_mut() { *v = (*v - mx).exp(); z += *v; }
                let inv = 1.0 / z;
                for v in row.iter_mut() { *v *= inv; }
            }
            // o = P · V
            mm(s, s, dh, p, s as isize, 1, &base[2 * d + hh * dh..], rs, 1, &mut o_h, false);
            for i in 0..s { ob[i * d + hh * dh..i * d + (hh + 1) * dh].copy_from_slice(&o_h[i * dh..(i + 1) * dh]); }
        }
    });
    (probs, out)
}

fn attn_bwd(d: usize, h: usize, d_out: &[f32], qkv: &[f32], probs: &[f32], bsz: usize, s: usize) -> Vec<f32> {
    let dh = d / h;
    let scale = 1.0 / (dh as f32).sqrt();
    let rs = (3 * d) as isize;
    let mut dqkv = vec![0.0f32; bsz * s * 3 * d];
    dqkv.par_chunks_mut(s * 3 * d).enumerate().for_each(|(b, dq)| {
        let base = &qkv[b * s * 3 * d..(b + 1) * s * 3 * d];
        let dob = &d_out[b * s * d..(b + 1) * s * d];
        let mut dp = vec![0.0f32; s * s];
        let mut tmp = vec![0.0f32; s * dh];
        for hh in 0..h {
            let p = &probs[(b * h + hh) * s * s..][..s * s];
            // dV = Pᵀ · dO
            mm(s, s, dh, p, 1, s as isize, &dob[hh * dh..], d as isize, 1, &mut tmp, false);
            for j in 0..s { for t in 0..dh { dq[j * 3 * d + 2 * d + hh * dh + t] += tmp[j * dh + t]; } }
            // dP = dO · Vᵀ
            mm(s, dh, s, &dob[hh * dh..], d as isize, 1, &base[2 * d + hh * dh..], 1, rs, &mut dp, false);
            // dS = P ∘ (dP − rowsum(P∘dP)) · scale
            for i in 0..s {
                let (pr, dr) = (&p[i * s..(i + 1) * s], &mut dp[i * s..(i + 1) * s]);
                let dot: f32 = pr.iter().zip(dr.iter()).map(|(a, b)| a * b).sum();
                for j in 0..s { dr[j] = pr[j] * (dr[j] - dot) * scale; }
            }
            // dQ = dS · K
            mm(s, s, dh, &dp, s as isize, 1, &base[d + hh * dh..], rs, 1, &mut tmp, false);
            for i in 0..s { for t in 0..dh { dq[i * 3 * d + hh * dh + t] += tmp[i * dh + t]; } }
            // dK = dSᵀ · Q
            mm(s, s, dh, &dp, 1, s as isize, &base[hh * dh..], rs, 1, &mut tmp, false);
            for j in 0..s { for t in 0..dh { dq[j * 3 * d + d + hh * dh + t] += tmp[j * dh + t]; } }
        }
    });
    dqkv
}

impl Model for TransformerModel {
    fn name(&self) -> String { format!("tf-d{}-L{}", self.size.d, self.size.layers) }

    fn add_task(&mut self, spec: &TaskSpec, seed: u64) -> usize {
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        let d = self.size.d;
        let tok = Param::new((0..spec.vocab * d).map(|_| rand::Rng::random_range(&mut rng, -0.1f32..0.1)).collect(), false);
        let pos = Param::new((0..spec.seq_len * d).map(|_| rand::Rng::random_range(&mut rng, -0.1f32..0.1)).collect(), false);
        let head = Head::new(self.size.d_feat, spec.n_classes, &mut rng);
        self.tasks.push(TaskSlot { tok, pos, vocab: spec.vocab, seq: spec.seq_len, head });
        self.tasks.len() - 1
    }

    fn reset_task(&mut self, slot: usize, seed: u64) {
        let t = &self.tasks[slot];
        let spec = TaskSpec { name: String::new(), vocab: t.vocab, seq_len: t.seq, n_classes: t.head.dout };
        let fresh = {
            let mut tmp = TransformerModel::new(TfSize { layers: 0, ..self.size }, 0);
            tmp.add_task(&spec, seed);
            tmp.tasks.pop().unwrap()
        };
        self.tasks[slot] = fresh;
    }

    fn reset_optimizer(&mut self) {
        for p in self.core_params_mut() { p.reset_moments(); }
        for t in &mut self.tasks {
            for p in [&mut t.tok, &mut t.pos, &mut t.head.w, &mut t.head.b] { p.reset_moments(); }
        }
        self.hyper.t = 0;
    }

    fn train_step(&mut self, slot: usize, batch: &[Example], _k: usize, lr: f32) -> f32 {
        for p in self.core_params_mut() { p.zero_grad(); }
        {
            let t = &mut self.tasks[slot];
            for p in [&mut t.tok, &mut t.pos, &mut t.head.w, &mut t.head.b] { p.zero_grad(); }
        }
        let loss = self.loss_and_grads(slot, batch);
        let mut sq: f64 = self.core_params_mut().iter().map(|p| p.grad_sq()).sum();
        {
            let t = &mut self.tasks[slot];
            for p in [&t.tok, &t.pos, &t.head.w, &t.head.b] { sq += p.grad_sq(); }
        }
        let norm = sq.sqrt() as f32;
        let scale = if norm > self.clip { self.clip / norm } else { 1.0 };
        self.hyper.t += 1;
        self.hyper.lr = lr;
        let h = self.hyper;
        for p in self.core_params_mut() { p.adamw(&h, scale); }
        let t = &mut self.tasks[slot];
        for p in [&mut t.tok, &mut t.pos, &mut t.head.w, &mut t.head.b] { p.adamw(&h, scale); }
        loss
    }

    fn predict_all_ticks(&mut self, slot: usize, batch: &[Example], _k_max: usize) -> Vec<Vec<u32>> {
        let dout = self.tasks[slot].head.dout;
        let logits = self.logits_flat(slot, batch);
        vec![logits.chunks(dout).map(nn::argmax).collect()]
    }

    fn logits_at(&mut self, slot: usize, batch: &[Example], _k: usize) -> Vec<Vec<f32>> {
        let dout = self.tasks[slot].head.dout;
        self.logits_flat(slot, batch).chunks(dout).map(<[f32]>::to_vec).collect()
    }

    fn core_params(&self) -> usize {
        let d = self.size.d;
        self.size.layers * (4 * d + 3 * d * d + 3 * d + d * d + d + 4 * d * d + 4 * d + 4 * d * d + d)
            + 2 * d + self.size.d_feat * d + self.size.d_feat
    }
    fn task_params(&self, slot: usize) -> usize {
        let t = &self.tasks[slot];
        t.tok.len() + t.pos.len() + t.head.n_params()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny() -> (TransformerModel, Vec<Example>) {
        let mut m = TransformerModel::new(TfSize { d: 8, layers: 2, heads: 2, d_feat: 6 }, 7);
        m.add_task(&TaskSpec { name: "t".into(), vocab: 5, seq_len: 4, n_classes: 3 }, 9);
        let batch = vec![
            Example { tokens: vec![0, 1, 2, 3], target: 1, accept: vec![1], key: 0, tag: 0 },
            Example { tokens: vec![4, 4, 1, 0], target: 2, accept: vec![2], key: 1, tag: 0 },
        ];
        (m, batch)
    }

    fn loss_only(m: &TransformerModel, batch: &[Example]) -> f64 {
        let (feat, ..) = m.forward(0, batch, false);
        let h = &m.tasks[0].head;
        let logits = nn::linear_fwd(&feat, &h.w.w, &h.b.w, batch.len(), m.size.d_feat, h.dout);
        let t: Vec<u32> = batch.iter().map(|e| e.target).collect();
        nn::softmax_ce(&logits, &t, h.dout).0 as f64
    }

    #[test]
    fn transformer_backward_matches_finite_differences() {
        let (mut m, batch) = tiny();
        for p in m.core_params_mut() { p.zero_grad(); }
        m.loss_and_grads(0, &batch);
        let eps = 1e-3f32;
        let mut worst = 0.0f64;
        // Probe a few entries in every core tensor + the encoder tables.
        let n_core = m.core_params_mut().len();
        for pi in 0..n_core + 2 {
            let len = if pi < n_core { m.core_params_mut()[pi].len() } else if pi == n_core { m.tasks[0].tok.len() } else { m.tasks[0].pos.len() };
            for probe in 0..3usize {
                let idx = (probe * 7919 + pi * 31) % len;
                fn pm(m: &mut TransformerModel, pi: usize, n_core: usize) -> &mut Param {
                    if pi < n_core { m.core_params_mut().swap_remove(pi) } else if pi == n_core { &mut m.tasks[0].tok } else { &mut m.tasks[0].pos }
                }
                let (orig, analytic) = { let p = pm(&mut m, pi, n_core); (p.w[idx], p.g[idx] as f64) };
                pm(&mut m, pi, n_core).w[idx] = orig + eps;
                let lp = loss_only(&m, &batch);
                pm(&mut m, pi, n_core).w[idx] = orig - eps;
                let lm = loss_only(&m, &batch);
                pm(&mut m, pi, n_core).w[idx] = orig;
                let num = (lp - lm) / (2.0 * eps as f64);
                let err = (num - analytic).abs() / (1e-2 + num.abs().max(analytic.abs()));
                worst = worst.max(err);
                assert!(err < 2e-2, "param {pi} idx {idx}: analytic {analytic:.6} vs fd {num:.6}");
            }
        }
        eprintln!("worst rel err {worst:.2e}");
    }
}
