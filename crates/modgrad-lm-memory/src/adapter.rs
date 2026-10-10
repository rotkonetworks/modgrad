//! The trained interface between the frozen LM and its episodes (llm-memory.md
//! §0e): a low-rank read after block `layer` over stored episode token
//! states, with a null slot so "no memory applies" is a choice. The LM stays
//! frozen; this adapter learns the LM's representation (E4/E5 showed raw
//! cosine keys and raw stored states don't line up with it).
//!
//! For each token row `h_t` and memory rows `m_j` (both standardised per
//! dimension with fixed calibration statistics, which removes the massive
//! outlier dimensions that made raw cosines all ≈ 1):
//!   q = Wq h̃, k_j = Wk m̃_j, v_j = Wv m̃_j, s_j = q·k_j/√r, s_0 = b (null, v_0 = 0)
//!   a = softmax(s), Δh_t = Wo Σ_j a_j v_j     (Wo starts at zero: Δh = 0)

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryAdapter {
    pub layer: usize,
    pub d: usize,
    pub r: usize,
    pub mu: Vec<f32>,
    pub inv_sigma: Vec<f32>,
    /// `[r × d]` each.
    pub wq: Vec<f32>,
    pub wk: Vec<f32>,
    pub wv: Vec<f32>,
    /// `[d × r]`.
    pub wo: Vec<f32>,
    /// Null-slot score.
    pub b: f32,
}

/// Gradients, same shapes as the parameters.
#[derive(Debug, Clone)]
pub struct AdapterGrads { pub wq: Vec<f32>, pub wk: Vec<f32>, pub wv: Vec<f32>, pub wo: Vec<f32>, pub b: f32 }

/// Memory prepared for reading: standardised rows and their keys/values.
#[derive(Debug, Clone)]
pub struct PreparedMemory { pub n: usize, pub m: Vec<f32>, pub k: Vec<f32>, pub v: Vec<f32> }

/// What [`MemoryAdapter::forward`] keeps for the backward pass.
pub struct ReadCache { x: Vec<f32>, q: Vec<f32>, a: Vec<f32>, o: Vec<f32> }

fn matvec(w: &[f32], x: &[f32], rows: usize) -> Vec<f32> {
    let cols = x.len();
    (0..rows).map(|i| w[i * cols..(i + 1) * cols].iter().zip(x).map(|(a, b)| a * b).sum()).collect()
}

impl MemoryAdapter {
    /// Random Wq/Wk/Wv (N(0, 1/d) via a fixed-seed LCG), zero Wo, b = 0.
    pub fn new(layer: usize, mu: Vec<f32>, sigma: &[f32], r: usize, seed: u64) -> Self {
        let d = mu.len();
        let mut rng = modgrad_compute::neuron::SimpleRng::new(seed);
        let s = (1.0 / d as f32).sqrt();
        let mut init = |n: usize| -> Vec<f32> { (0..n).map(|_| rng.next_normal() * s).collect() };
        let (wq, wk, wv) = (init(r * d), init(r * d), init(r * d));
        MemoryAdapter { layer, d, r, inv_sigma: sigma.iter().map(|s| 1.0 / s.max(1e-6)).collect(), mu,
            wq, wk, wv, wo: vec![0.0; d * r], b: 0.0 }
    }

    pub fn standardise(&self, row: &[f32]) -> Vec<f32> {
        row.iter().zip(&self.mu).zip(&self.inv_sigma).map(|((x, m), s)| (x - m) * s).collect()
    }

    pub fn prepare(&self, states: &[f32]) -> PreparedMemory {
        let n = states.len() / self.d;
        let mut p = PreparedMemory { n, m: Vec::with_capacity(states.len()), k: Vec::with_capacity(n * self.r), v: Vec::with_capacity(n * self.r) };
        for row in states.chunks(self.d) {
            let m = self.standardise(row);
            p.k.extend(matvec(&self.wk, &m, self.r));
            p.v.extend(matvec(&self.wv, &m, self.r));
            p.m.extend(m);
        }
        p
    }

    /// Δh for every row of `h` (`[T × d]`), and the cache for backward.
    pub fn forward(&self, h: &[f32], mem: &PreparedMemory) -> (Vec<f32>, ReadCache) {
        let (d, r) = (self.d, self.r);
        let scale = 1.0 / (r as f32).sqrt();
        let t = h.len() / d;
        let mut cache = ReadCache { x: Vec::with_capacity(h.len()), q: Vec::with_capacity(t * r), a: Vec::with_capacity(t * (mem.n + 1)), o: Vec::with_capacity(t * r) };
        let mut delta = vec![0.0f32; h.len()];
        for (ti, row) in h.chunks(d).enumerate() {
            let x = self.standardise(row);
            let q = matvec(&self.wq, &x, r);
            let mut s = Vec::with_capacity(mem.n + 1);
            s.push(self.b);
            for kj in mem.k.chunks(r) { s.push(q.iter().zip(kj).map(|(a, b)| a * b).sum::<f32>() * scale); }
            let mx = s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut a: Vec<f32> = s.iter().map(|v| (v - mx).exp()).collect();
            let z: f32 = a.iter().sum();
            a.iter_mut().for_each(|v| *v /= z);
            let mut o = vec![0.0f32; r];
            for (aj, vj) in a[1..].iter().zip(mem.v.chunks(r)) { for (oo, vv) in o.iter_mut().zip(vj) { *oo += aj * vv; } }
            let dh = &mut delta[ti * d..(ti + 1) * d];
            for (i, out) in dh.iter_mut().enumerate() { *out = self.wo[i * r..(i + 1) * r].iter().zip(&o).map(|(w, x)| w * x).sum(); }
            cache.x.extend(x); cache.q.extend(q); cache.a.extend(a); cache.o.extend(o);
        }
        (delta, cache)
    }

    /// Gradients of the parameters given `g = dL/dΔh` (`[T × d]`).
    pub fn backward(&self, mem: &PreparedMemory, cache: &ReadCache, g: &[f32]) -> AdapterGrads {
        let (d, r, n) = (self.d, self.r, mem.n);
        let scale = 1.0 / (r as f32).sqrt();
        let mut gr = AdapterGrads { wq: vec![0.0; r * d], wk: vec![0.0; r * d], wv: vec![0.0; r * d], wo: vec![0.0; d * r], b: 0.0 };
        let mut dk = vec![0.0f32; n * r];
        let mut dv = vec![0.0f32; n * r];
        for (ti, gt) in g.chunks(d).enumerate() {
            let o = &cache.o[ti * r..(ti + 1) * r];
            let q = &cache.q[ti * r..(ti + 1) * r];
            let a = &cache.a[ti * (n + 1)..(ti + 1) * (n + 1)];
            let x = &cache.x[ti * d..(ti + 1) * d];
            let mut dout = vec![0.0f32; r];
            for (i, gi) in gt.iter().enumerate() {
                if *gi == 0.0 { continue; }
                for k in 0..r { gr.wo[i * r + k] += gi * o[k]; dout[k] += gi * self.wo[i * r + k]; }
            }
            let mut da = vec![0.0f32; n + 1];
            for j in 0..n {
                let vj = &mem.v[j * r..(j + 1) * r];
                da[j + 1] = dout.iter().zip(vj).map(|(x, y)| x * y).sum();
                for k in 0..r { dv[j * r + k] += a[j + 1] * dout[k]; }
            }
            let dot: f32 = a.iter().zip(&da).map(|(x, y)| x * y).sum();
            let ds: Vec<f32> = a.iter().zip(&da).map(|(aj, dj)| aj * (dj - dot)).collect();
            gr.b += ds[0];
            let mut dq = vec![0.0f32; r];
            for j in 0..n {
                let kj = &mem.k[j * r..(j + 1) * r];
                let c = ds[j + 1] * scale;
                for k in 0..r { dq[k] += c * kj[k]; dk[j * r + k] += c * q[k]; }
            }
            for k in 0..r { for i in 0..d { gr.wq[k * d + i] += dq[k] * x[i]; } }
        }
        for j in 0..n {
            let m = &mem.m[j * d..(j + 1) * d];
            for k in 0..r {
                let (ck, cv) = (dk[j * r + k], dv[j * r + k]);
                for i in 0..d { gr.wk[k * d + i] += ck * m[i]; gr.wv[k * d + i] += cv * m[i]; }
            }
        }
        gr
    }

    /// Attention weights `[T × (1 + n)]` (null slot first), for diagnostics.
    pub fn attention(&self, h: &[f32], mem: &PreparedMemory) -> Vec<f32> { self.forward(h, mem).1.a }

    pub fn params_mut(&mut self) -> [&mut Vec<f32>; 4] { [&mut self.wq, &mut self.wk, &mut self.wv, &mut self.wo] }
}

/// Adam over the adapter's parameters.
pub struct AdapterAdam { m: Vec<Vec<f32>>, v: Vec<Vec<f32>>, mb: (f32, f32), t: i32, pub lr: f32 }

impl AdapterAdam {
    pub fn new(a: &MemoryAdapter, lr: f32) -> Self {
        let z = |n: usize| vec![0.0f32; n];
        AdapterAdam { m: vec![z(a.wq.len()), z(a.wk.len()), z(a.wv.len()), z(a.wo.len())],
            v: vec![z(a.wq.len()), z(a.wk.len()), z(a.wv.len()), z(a.wo.len())], mb: (0.0, 0.0), t: 0, lr }
    }

    pub fn step(&mut self, a: &mut MemoryAdapter, g: &AdapterGrads) {
        let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
        self.t += 1;
        let (c1, c2) = (1.0 - b1.powi(self.t), 1.0 - b2.powi(self.t));
        let lr = self.lr;
        let grads = [&g.wq, &g.wk, &g.wv, &g.wo];
        for (pi, p) in a.params_mut().into_iter().enumerate() {
            let (m, v) = (&mut self.m[pi], &mut self.v[pi]);
            for i in 0..p.len() {
                let gi = grads[pi][i];
                m[i] = b1 * m[i] + (1.0 - b1) * gi;
                v[i] = b2 * v[i] + (1.0 - b2) * gi * gi;
                p[i] -= lr * (m[i] / c1) / ((v[i] / c2).sqrt() + eps);
            }
        }
        self.mb.0 = b1 * self.mb.0 + (1.0 - b1) * g.b;
        self.mb.1 = b2 * self.mb.1 + (1.0 - b2) * g.b * g.b;
        a.b -= lr * (self.mb.0 / c1) / ((self.mb.1 / c2).sqrt() + eps);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Finite differences on L = Σ w ⊙ Δh, in f64-sized steps on f32 params.
    #[test]
    fn backward_matches_finite_differences() {
        let (d, r) = (6usize, 3usize);
        let mut ad = MemoryAdapter::new(0, vec![0.1; d], &vec![0.7; d], r, 7);
        let mut rng = modgrad_compute::neuron::SimpleRng::new(3);
        ad.wo.iter_mut().for_each(|w| *w = rng.next_normal() * 0.5);
        ad.b = 0.3;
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
        let check = |name: &str, analytic: &[f32], which: usize| {
            for i in 0..analytic.len() {
                let mut a1 = ad.clone();
                let mut a2 = ad.clone();
                a1.params_mut()[which][i] += eps;
                a2.params_mut()[which][i] -= eps;
                let fd = (loss(&a1) - loss(&a2)) / (2.0 * eps as f64);
                assert!((fd - analytic[i] as f64).abs() < 2e-3 * (1.0 + fd.abs()), "{name}[{i}]: fd {fd} vs {}", analytic[i]);
            }
        };
        check("wq", &g.wq, 0);
        check("wk", &g.wk, 1);
        check("wv", &g.wv, 2);
        check("wo", &g.wo, 3);
        let (mut a1, mut a2) = (ad.clone(), ad.clone());
        a1.b += eps; a2.b -= eps;
        let fd = (loss(&a1) - loss(&a2)) / (2.0 * eps as f64);
        assert!((fd - g.b as f64).abs() < 2e-3 * (1.0 + fd.abs()), "b: fd {fd} vs {}", g.b);
    }

    #[test]
    fn zero_output_projection_reads_nothing() {
        let ad = MemoryAdapter::new(0, vec![0.0; 4], &vec![1.0; 4], 2, 1);
        let (dh, _) = ad.forward(&[1.0, 2.0, 3.0, 4.0], &ad.prepare(&[0.5; 8]));
        assert!(dh.iter().all(|x| *x == 0.0));
    }
}
