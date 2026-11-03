//! The trained interface between the frozen LM and its episodes (llm-memory.md
//! §0e): a multi-head low-rank read after block `layer` over stored episode
//! token states, with a null slot per head so "no memory applies" is a
//! choice. The LM stays frozen; this adapter learns (or borrows) the LM's
//! representation (E4/E5 showed raw cosine keys and raw stored states don't
//! line up with it).
//!
//! For each token row `h_t` and memory rows `m_j`, both normalised by `norm`:
//!   per head e: q = Wq_e h̃, k_j = Wk_e m̃_j, v_j = Wv_e m̃_j,
//!   s_j = q·k_j/√r, s_0 = b_e (null, v_0 = 0), a = softmax(s), o_e = Σ a_j v_j
//!   Δh_t = Σ_e Wo_e o_e
//! Two initialisations: `new` (random Wq/Wk/Wv, Wo = 0, so Δh = 0) and
//! `from_heads` (Wq/Wk/Wv/Wo copied from the model's own attention heads that
//! retrieve in context, with content-only scores: no RoPE on memory).

use serde::{Deserialize, Serialize};

use modgrad_transformer::model::GptModel;
use modgrad_transformer::seq::query_scale;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum InNorm {
    /// Per-dimension standardisation with fixed calibration statistics.
    Standardise { mu: Vec<f32>, inv_sigma: Vec<f32> },
    /// The block's own RMSNorm (as its attention sees its input).
    Rms { gamma: Vec<f32>, eps: f32 },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryAdapter {
    pub layer: usize,
    pub d: usize,
    /// Per-head rank.
    pub r: usize,
    pub heads: usize,
    pub norm: InNorm,
    /// `[heads·r × d]` each.
    pub wq: Vec<f32>,
    pub wk: Vec<f32>,
    pub wv: Vec<f32>,
    /// `[d × heads·r]`.
    pub wo: Vec<f32>,
    /// Null-slot score per head.
    pub b: Vec<f32>,
}

/// Gradients, same shapes as the parameters.
#[derive(Debug, Clone)]
pub struct AdapterGrads { pub wq: Vec<f32>, pub wk: Vec<f32>, pub wv: Vec<f32>, pub wo: Vec<f32>, pub b: Vec<f32> }

impl AdapterGrads {
    pub fn add(&mut self, o: &AdapterGrads) {
        for (a, b) in [(&mut self.wq, &o.wq), (&mut self.wk, &o.wk), (&mut self.wv, &o.wv), (&mut self.wo, &o.wo), (&mut self.b, &o.b)] {
            for (x, y) in a.iter_mut().zip(b) { *x += y; }
        }
    }
    pub fn scale(&mut self, s: f32) {
        for a in [&mut self.wq, &mut self.wk, &mut self.wv, &mut self.wo, &mut self.b] { a.iter_mut().for_each(|x| *x *= s); }
    }
}

/// Memory prepared for reading: normalised rows and their keys/values.
#[derive(Debug, Clone)]
pub struct PreparedMemory { pub n: usize, pub m: Vec<f32>, pub k: Vec<f32>, pub v: Vec<f32> }

/// What [`MemoryAdapter::forward`] keeps for the backward pass.
pub struct ReadCache { x: Vec<f32>, q: Vec<f32>, a: Vec<f32>, o: Vec<f32> }

fn matvec(w: &[f32], x: &[f32], rows: usize) -> Vec<f32> {
    let cols = x.len();
    (0..rows).map(|i| w[i * cols..(i + 1) * cols].iter().zip(x).map(|(a, b)| a * b).sum()).collect()
}

impl MemoryAdapter {
    /// One random head over standardised states: N(0, 1/d) Wq/Wk/Wv, Wo = 0.
    pub fn new(layer: usize, mu: Vec<f32>, sigma: &[f32], r: usize, seed: u64) -> Self {
        Self::random(layer, InNorm::Standardise { inv_sigma: sigma.iter().map(|s| 1.0 / s.max(1e-6)).collect(), mu }, 1, r, seed)
    }

    pub fn random(layer: usize, norm: InNorm, heads: usize, r: usize, seed: u64) -> Self {
        let d = match &norm { InNorm::Standardise { mu, .. } => mu.len(), InNorm::Rms { gamma, .. } => gamma.len() };
        let mut rng = modgrad_compute::neuron::SimpleRng::new(seed);
        let s = (1.0 / d as f32).sqrt();
        let mut init = |n: usize| -> Vec<f32> { (0..n).map(|_| rng.next_normal() * s).collect() };
        let hr = heads * r;
        let (wq, wk, wv) = (init(hr * d), init(hr * d), init(hr * d));
        MemoryAdapter { layer, d, r, heads, norm, wq, wk, wv, wo: vec![0.0; d * hr], b: vec![0.0; heads] }
    }

    /// Copy query heads `heads` of block `layer + 1` (which reads the state
    /// after block `layer`): its RMSNorm, Q/K/V rows (K/V from the head's
    /// KV group) and its slice of the output projection. Scores are
    /// content-only (no RoPE). Null scores start at `null_b`.
    pub fn from_heads(model: &GptModel, layer: usize, heads: &[usize], null_b: f32) -> Self {
        let blk = &model.blocks[layer + 1];
        let (nh, nkv, hd) = blk.attn.head_dims();
        let d = model.config.model_dim.get();
        let w = &blk.attn.weights;
        // Either precision: the read's own copies are f32 (they train).
        let (wq_all, wk_all, wv_all, wo_all) = (w.wq.to_f32(), w.wk.to_f32(), w.wv.to_f32(), w.wo.to_f32());
        let group = nh / nkv;
        // Our score divides by √r; the model scales q by query_scale(hd).
        let qs = query_scale(hd) * (hd as f32).sqrt();
        let (mut wq, mut wk, mut wv) = (Vec::new(), Vec::new(), Vec::new());
        for &h in heads {
            wq.extend(wq_all[h * hd * d..(h + 1) * hd * d].iter().map(|x| x * qs));
            let g = h / group;
            wk.extend_from_slice(&wk_all[g * hd * d..(g + 1) * hd * d]);
            wv.extend_from_slice(&wv_all[g * hd * d..(g + 1) * hd * d]);
        }
        let qd = nh * hd;
        let hr = heads.len() * hd;
        let mut wo = vec![0.0f32; d * hr];
        for i in 0..d {
            for (e, &h) in heads.iter().enumerate() {
                wo[i * hr + e * hd..i * hr + (e + 1) * hd].copy_from_slice(&wo_all[i * qd + h * hd..i * qd + (h + 1) * hd]);
            }
        }
        MemoryAdapter { layer, d, r: hd, heads: heads.len(),
            norm: InNorm::Rms { gamma: blk.attn_norm_scale.clone().expect("llama block"), eps: blk.norm_eps() },
            wq, wk, wv, wo, b: vec![null_b; heads.len()] }
    }

    pub fn normalise(&self, row: &[f32]) -> Vec<f32> {
        match &self.norm {
            InNorm::Standardise { mu, inv_sigma } => row.iter().zip(mu).zip(inv_sigma).map(|((x, m), s)| (x - m) * s).collect(),
            InNorm::Rms { gamma, eps } => {
                let inv = 1.0 / (row.iter().map(|x| x * x).sum::<f32>() / row.len() as f32 + eps).sqrt();
                row.iter().zip(gamma).map(|(x, g)| x * inv * g).collect()
            }
        }
    }

    pub fn prepare(&self, states: &[f32]) -> PreparedMemory {
        let n = states.len() / self.d;
        let hr = self.heads * self.r;
        let mut p = PreparedMemory { n, m: Vec::with_capacity(states.len()), k: Vec::with_capacity(n * hr), v: Vec::with_capacity(n * hr) };
        for row in states.chunks(self.d) {
            let m = self.normalise(row);
            p.k.extend(matvec(&self.wk, &m, hr));
            p.v.extend(matvec(&self.wv, &m, hr));
            p.m.extend(m);
        }
        p
    }

    /// Memory from rows already in the normalised space (a learned bank):
    /// no `normalise`, so [`Self::backward_rows`]'s row gradient is the
    /// gradient of the rows themselves.
    pub fn prepare_rows(&self, rows: &[f32]) -> PreparedMemory {
        assert_eq!(rows.len() % self.d, 0, "rows must be [n × d]");
        let n = rows.len() / self.d;
        let hr = self.heads * self.r;
        let mut p = PreparedMemory { n, m: rows.to_vec(), k: Vec::with_capacity(n * hr), v: Vec::with_capacity(n * hr) };
        for m in rows.chunks(self.d) {
            p.k.extend(matvec(&self.wk, m, hr));
            p.v.extend(matvec(&self.wv, m, hr));
        }
        p
    }

    /// Δh for every row of `h` (`[T × d]`), and the cache for backward.
    pub fn forward(&self, h: &[f32], mem: &PreparedMemory) -> (Vec<f32>, ReadCache) {
        let (d, r, nh, n) = (self.d, self.r, self.heads, mem.n);
        let hr = nh * r;
        let scale = 1.0 / (r as f32).sqrt();
        let t = h.len() / d;
        let mut cache = ReadCache { x: Vec::with_capacity(h.len()), q: Vec::with_capacity(t * hr), a: Vec::with_capacity(t * nh * (n + 1)), o: Vec::with_capacity(t * hr) };
        let mut delta = vec![0.0f32; h.len()];
        for (ti, row) in h.chunks(d).enumerate() {
            let x = self.normalise(row);
            let q = matvec(&self.wq, &x, hr);
            let mut o = vec![0.0f32; hr];
            for e in 0..nh {
                let qe = &q[e * r..(e + 1) * r];
                let mut s = Vec::with_capacity(n + 1);
                s.push(self.b[e]);
                for j in 0..n {
                    let kj = &mem.k[j * hr + e * r..j * hr + (e + 1) * r];
                    s.push(qe.iter().zip(kj).map(|(a, b)| a * b).sum::<f32>() * scale);
                }
                let mx = s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut a: Vec<f32> = s.iter().map(|v| (v - mx).exp()).collect();
                let z: f32 = a.iter().sum();
                a.iter_mut().for_each(|v| *v /= z);
                let oe = &mut o[e * r..(e + 1) * r];
                for j in 0..n {
                    let vj = &mem.v[j * hr + e * r..j * hr + (e + 1) * r];
                    for (oo, vv) in oe.iter_mut().zip(vj) { *oo += a[j + 1] * vv; }
                }
                cache.a.extend(a);
            }
            let dh = &mut delta[ti * d..(ti + 1) * d];
            for (i, out) in dh.iter_mut().enumerate() { *out = self.wo[i * hr..(i + 1) * hr].iter().zip(&o).map(|(w, x)| w * x).sum(); }
            cache.x.extend(x); cache.q.extend(q); cache.o.extend(o);
        }
        (delta, cache)
    }

    /// Gradients of the parameters given `g = dL/dΔh` (`[T × d]`).
    pub fn backward(&self, mem: &PreparedMemory, cache: &ReadCache, g: &[f32]) -> AdapterGrads {
        self.backward_kv(mem, cache, g).0
    }

    /// [`Self::backward`] plus the gradient w.r.t. the memory rows `mem.m`
    /// (`[n × d]`, in the normalised space): `Wkᵀ dk_j + Wvᵀ dv_j`. For
    /// memory from [`Self::prepare_rows`] that is the gradient of the bank.
    pub fn backward_rows(&self, mem: &PreparedMemory, cache: &ReadCache, g: &[f32]) -> (AdapterGrads, Vec<f32>) {
        let (gr, dk, dv) = self.backward_kv(mem, cache, g);
        let (d, hr) = (self.d, self.heads * self.r);
        let mut dm = vec![0.0f32; mem.n * d];
        for j in 0..mem.n {
            let row = &mut dm[j * d..(j + 1) * d];
            for k in 0..hr {
                let (ck, cv) = (dk[j * hr + k], dv[j * hr + k]);
                if ck == 0.0 && cv == 0.0 { continue; }
                let (wk, wv) = (&self.wk[k * d..(k + 1) * d], &self.wv[k * d..(k + 1) * d]);
                for i in 0..d { row[i] += ck * wk[i] + cv * wv[i]; }
            }
        }
        (gr, dm)
    }

    /// Parameter gradients and the gradients w.r.t. the memory keys/values.
    fn backward_kv(&self, mem: &PreparedMemory, cache: &ReadCache, g: &[f32]) -> (AdapterGrads, Vec<f32>, Vec<f32>) {
        let (d, r, nh, n) = (self.d, self.r, self.heads, mem.n);
        let hr = nh * r;
        let scale = 1.0 / (r as f32).sqrt();
        let mut gr = AdapterGrads { wq: vec![0.0; hr * d], wk: vec![0.0; hr * d], wv: vec![0.0; hr * d], wo: vec![0.0; d * hr], b: vec![0.0; nh] };
        let mut dk = vec![0.0f32; n * hr];
        let mut dv = vec![0.0f32; n * hr];
        for (ti, gt) in g.chunks(d).enumerate() {
            let o = &cache.o[ti * hr..(ti + 1) * hr];
            let q = &cache.q[ti * hr..(ti + 1) * hr];
            let x = &cache.x[ti * d..(ti + 1) * d];
            let mut dout = vec![0.0f32; hr];
            for (i, gi) in gt.iter().enumerate() {
                if *gi == 0.0 { continue; }
                let wrow = &self.wo[i * hr..(i + 1) * hr];
                let grow = &mut gr.wo[i * hr..(i + 1) * hr];
                for k in 0..hr { grow[k] += gi * o[k]; dout[k] += gi * wrow[k]; }
            }
            let mut dq = vec![0.0f32; hr];
            for e in 0..nh {
                let a = &cache.a[(ti * nh + e) * (n + 1)..(ti * nh + e + 1) * (n + 1)];
                let de = &dout[e * r..(e + 1) * r];
                let mut da = vec![0.0f32; n + 1];
                for j in 0..n {
                    let vj = &mem.v[j * hr + e * r..j * hr + (e + 1) * r];
                    da[j + 1] = de.iter().zip(vj).map(|(x, y)| x * y).sum();
                    for k in 0..r { dv[j * hr + e * r + k] += a[j + 1] * de[k]; }
                }
                let dot: f32 = a.iter().zip(&da).map(|(x, y)| x * y).sum();
                gr.b[e] += a[0] * (da[0] - dot);
                let qe = &q[e * r..(e + 1) * r];
                for j in 0..n {
                    let c = a[j + 1] * (da[j + 1] - dot) * scale;
                    let kj = &mem.k[j * hr + e * r..j * hr + (e + 1) * r];
                    for k in 0..r { dq[e * r + k] += c * kj[k]; dk[j * hr + e * r + k] += c * qe[k]; }
                }
            }
            for k in 0..hr { if dq[k] != 0.0 { for i in 0..d { gr.wq[k * d + i] += dq[k] * x[i]; } } }
        }
        for j in 0..n {
            let m = &mem.m[j * d..(j + 1) * d];
            for k in 0..hr {
                let (ck, cv) = (dk[j * hr + k], dv[j * hr + k]);
                for i in 0..d { gr.wk[k * d + i] += ck * m[i]; gr.wv[k * d + i] += cv * m[i]; }
            }
        }
        (gr, dk, dv)
    }

    /// Attention weights `[T × heads × (1 + n)]` (null slot first), for diagnostics.
    pub fn attention(&self, h: &[f32], mem: &PreparedMemory) -> Vec<f32> { self.forward(h, mem).1.a }

    pub fn params_mut(&mut self) -> [&mut Vec<f32>; 5] { [&mut self.wq, &mut self.wk, &mut self.wv, &mut self.wo, &mut self.b] }
}

/// Adam over the adapter's parameters. Serialisable so a run can checkpoint
/// and resume its optimiser state exactly.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdapterAdam { m: Vec<Vec<f32>>, v: Vec<Vec<f32>>, t: i32, pub lr: f32 }

impl AdapterAdam {
    pub fn new(a: &MemoryAdapter, lr: f32) -> Self {
        let z = |n: usize| vec![0.0f32; n];
        let sizes = [a.wq.len(), a.wk.len(), a.wv.len(), a.wo.len(), a.b.len()];
        AdapterAdam { m: sizes.iter().map(|&n| z(n)).collect(), v: sizes.iter().map(|&n| z(n)).collect(), t: 0, lr }
    }

    pub fn step(&mut self, a: &mut MemoryAdapter, g: &AdapterGrads) {
        let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
        self.t += 1;
        let (c1, c2) = (1.0 - b1.powi(self.t), 1.0 - b2.powi(self.t));
        let lr = self.lr;
        let grads = [&g.wq, &g.wk, &g.wv, &g.wo, &g.b];
        for (pi, p) in a.params_mut().into_iter().enumerate() {
            let (m, v) = (&mut self.m[pi], &mut self.v[pi]);
            for i in 0..p.len() {
                let gi = grads[pi][i];
                m[i] = b1 * m[i] + (1.0 - b1) * gi;
                v[i] = b2 * v[i] + (1.0 - b2) * gi * gi;
                p[i] -= lr * (m[i] / c1) / ((v[i] / c2).sqrt() + eps);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Finite differences on L = Σ w ⊙ Δh, for one and for two heads.
    #[test]
    fn backward_matches_finite_differences() {
        for (heads, norm) in [(1usize, InNorm::Standardise { mu: vec![0.1; 6], inv_sigma: vec![1.4; 6] }),
                              (2, InNorm::Rms { gamma: vec![0.9; 6], eps: 1e-5 })] {
            let (d, r) = (6usize, 3usize);
            let mut ad = MemoryAdapter::random(0, norm, heads, r, 7);
            let mut rng = modgrad_compute::neuron::SimpleRng::new(3);
            ad.wo.iter_mut().for_each(|w| *w = rng.next_normal() * 0.5);
            ad.b.iter_mut().for_each(|b| *b = rng.next_normal() * 0.3);
            let h: Vec<f32> = (0..2 * d).map(|_| rng.next_normal()).collect();
            let mem: Vec<f32> = (0..4 * d).map(|_| rng.next_normal()).collect();
            let w: Vec<f32> = (0..2 * d).map(|_| rng.next_normal()).collect();
            let loss = |a: &MemoryAdapter| -> f64 {
                let (dh, _) = a.forward(&h, &a.prepare(&mem));
                dh.iter().zip(&w).map(|(x, y)| (*x as f64) * (*y as f64)).sum()
            };
            let p = ad.prepare(&mem);
            let (_, cache) = ad.forward(&h, &p);
            let g = ad.backward(&p, &cache, &w);
            let eps = 1e-3f32;
            for (which, analytic) in [&g.wq, &g.wk, &g.wv, &g.wo, &g.b].into_iter().enumerate() {
                for i in 0..analytic.len() {
                    let (mut a1, mut a2) = (ad.clone(), ad.clone());
                    a1.params_mut()[which][i] += eps;
                    a2.params_mut()[which][i] -= eps;
                    let fd = (loss(&a1) - loss(&a2)) / (2.0 * eps as f64);
                    assert!((fd - analytic[i] as f64).abs() < 2e-3 * (1.0 + fd.abs()), "heads {heads} param {which}[{i}]: fd {fd} vs {}", analytic[i]);
                }
            }
        }
    }

    /// Finite differences on the bank rows of L = Σ w ⊙ Δh.
    #[test]
    fn row_gradient_matches_finite_differences() {
        let (d, r, n) = (6usize, 3usize, 4usize);
        let mut ad = MemoryAdapter::random(0, InNorm::Rms { gamma: vec![1.1; 6], eps: 1e-5 }, 2, r, 11);
        let mut rng = modgrad_compute::neuron::SimpleRng::new(5);
        ad.wo.iter_mut().for_each(|w| *w = rng.next_normal() * 0.5);
        let h: Vec<f32> = (0..3 * d).map(|_| rng.next_normal()).collect();
        let rows: Vec<f32> = (0..n * d).map(|_| rng.next_normal()).collect();
        let w: Vec<f32> = (0..3 * d).map(|_| rng.next_normal()).collect();
        let loss = |rows: &[f32]| -> f64 {
            let (dh, _) = ad.forward(&h, &ad.prepare_rows(rows));
            dh.iter().zip(&w).map(|(x, y)| (*x as f64) * (*y as f64)).sum()
        };
        let p = ad.prepare_rows(&rows);
        let (_, cache) = ad.forward(&h, &p);
        let (g, dm) = ad.backward_rows(&p, &cache, &w);
        assert_eq!(g.wq, ad.backward(&p, &cache, &w).wq);
        let eps = 1e-3f32;
        for i in 0..rows.len() {
            let (mut a, mut b) = (rows.clone(), rows.clone());
            a[i] += eps;
            b[i] -= eps;
            let fd = (loss(&a) - loss(&b)) / (2.0 * eps as f64);
            assert!((fd - dm[i] as f64).abs() < 2e-3 * (1.0 + fd.abs()), "row {i}: fd {fd} vs {}", dm[i]);
        }
    }

    #[test]
    fn zero_output_projection_reads_nothing() {
        let ad = MemoryAdapter::new(0, vec![0.0; 4], &[1.0; 4], 2, 1);
        let (dh, _) = ad.forward(&[1.0, 2.0, 3.0, 4.0], &ad.prepare(&[0.5; 8]));
        assert!(dh.iter().all(|x| *x == 0.0));
    }
}
