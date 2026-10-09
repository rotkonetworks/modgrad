//! Minimal dense NN helpers with manual backward (row-major, f32).
//!
//! GEMMs go through `matrixmultiply::sgemm`, split over row blocks with rayon
//! (so `RAYON_NUM_THREADS` bounds the thread count for every model here).

use rayon::prelude::*;

/// C[m×n] (+)= A[m×k] · B[k×n] with arbitrary strides on A and B.
/// `acc = false` overwrites C. C is dense row-major (row stride n).
#[allow(clippy::too_many_arguments)]
pub fn gemm(m: usize, k: usize, n: usize,
            a: &[f32], rsa: isize, csa: isize,
            b: &[f32], rsb: isize, csb: isize,
            c: &mut [f32], acc: bool) {
    sgemm_par(m, k, n, a, rsa, csa, b, rsb, csb, c, acc, rayon::current_num_threads());
}

/// Raw output pointer shared across rayon tasks that write DISJOINT blocks.
#[derive(Clone, Copy)]
struct SyncPtr(*mut f32);
unsafe impl Send for SyncPtr {}
unsafe impl Sync for SyncPtr {}

/// C[m×n] = A·B (+ C if `acc`) with arbitrary A/B strides, C dense row-major.
/// Splits over rows when there are many, else over column blocks (so B is
/// packed once per block rather than once per tiny row chunk).
#[allow(clippy::too_many_arguments)]
fn sgemm_par(m: usize, k: usize, n: usize, a: &[f32], rsa: isize, csa: isize,
             b: &[f32], rsb: isize, csb: isize, c: &mut [f32], acc: bool, threads: usize) {
    if m == 0 || n == 0 { return; }
    if k == 0 { if !acc { c[..m * n].fill(0.0); } return; }
    let beta = if acc { 1.0 } else { 0.0 };
    let cp = SyncPtr(c.as_mut_ptr());
    let call = |r0: usize, mm: usize, c0: usize, nn: usize| {
        let cp = cp;
        // SAFETY: (r0..r0+mm, c0..c0+nn) is in bounds and disjoint per task.
        unsafe {
            matrixmultiply::sgemm(mm, k, nn, 1.0,
                a.as_ptr().offset(r0 as isize * rsa), rsa, csa,
                b.as_ptr().offset(c0 as isize * csb), rsb, csb,
                beta, cp.0.add(r0 * n + c0), n as isize, 1);
        }
    };
    if threads <= 1 || m * k * n < (1 << 17) {
        call(0, m, 0, n);
    } else if m >= 32 * threads {
        let rp = m.div_ceil(threads * 2);
        (0..m.div_ceil(rp)).into_par_iter().for_each(|i| { let r0 = i * rp; call(r0, rp.min(m - r0), 0, n); });
    } else {
        let cpb = n.div_ceil(threads).div_ceil(16).max(1) * 16;
        (0..n.div_ceil(cpb)).into_par_iter().for_each(|j| { let c0 = j * cpb; call(0, m, c0, cpb.min(n - c0)); });
    }
}

/// y[B×out] = x[B×in] · Wᵀ + b, W is [out×in].
pub fn linear_fwd(x: &[f32], w: &[f32], b: &[f32], batch: usize, din: usize, dout: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; batch * dout];
    for r in 0..batch { y[r * dout..(r + 1) * dout].copy_from_slice(b); }
    gemm(batch, din, dout, x, din as isize, 1, w, 1, din as isize, &mut y, true);
    y
}

/// Accumulates dW += dyᵀx, db += Σ dy; returns dx = dy·W.
pub fn linear_bwd(dy: &[f32], x: &[f32], w: &[f32], dw: &mut [f32], db: &mut [f32],
                  batch: usize, din: usize, dout: usize, need_dx: bool) -> Vec<f32> {
    // dW[out×in] += dyᵀ[out×B] · x[B×in]
    gemm(dout, batch, din, dy, 1, dout as isize, x, din as isize, 1, dw, true);
    for r in 0..batch { for j in 0..dout { db[j] += dy[r * dout + j]; } }
    if !need_dx { return Vec::new(); }
    let mut dx = vec![0.0f32; batch * din];
    gemm(batch, dout, din, dy, dout as isize, 1, w, din as isize, 1, &mut dx, false);
    dx
}

/// LayerNorm over rows of width `d`. Returns (y, xhat, rstd).
pub fn ln_fwd(x: &[f32], g: &[f32], b: &[f32], d: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let rows = x.len() / d;
    let mut y = vec![0.0f32; x.len()];
    let mut xhat = vec![0.0f32; x.len()];
    let mut rstd = vec![0.0f32; rows];
    for r in 0..rows {
        let xr = &x[r * d..(r + 1) * d];
        let mu = xr.iter().sum::<f32>() / d as f32;
        let var = xr.iter().map(|v| (v - mu) * (v - mu)).sum::<f32>() / d as f32;
        let rs = 1.0 / (var + 1e-5).sqrt();
        rstd[r] = rs;
        for j in 0..d {
            let h = (xr[j] - mu) * rs;
            xhat[r * d + j] = h;
            y[r * d + j] = h * g[j] + b[j];
        }
    }
    (y, xhat, rstd)
}

pub fn ln_bwd(dy: &[f32], xhat: &[f32], rstd: &[f32], g: &[f32], dg: &mut [f32], db: &mut [f32], d: usize) -> Vec<f32> {
    let rows = dy.len() / d;
    let mut dx = vec![0.0f32; dy.len()];
    for r in 0..rows {
        let (dyr, hr) = (&dy[r * d..(r + 1) * d], &xhat[r * d..(r + 1) * d]);
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        for j in 0..d {
            dg[j] += dyr[j] * hr[j];
            db[j] += dyr[j];
            let dh = dyr[j] * g[j];
            s1 += dh;
            s2 += dh * hr[j];
        }
        for j in 0..d {
            let dh = dyr[j] * g[j];
            dx[r * d + j] = rstd[r] * (dh - s1 / d as f32 - hr[j] * s2 / d as f32);
        }
    }
    dx
}

const GC: f32 = 0.797_884_6; // sqrt(2/pi)
pub fn gelu(x: f32) -> f32 { 0.5 * x * (1.0 + (GC * (x + 0.044715 * x * x * x)).tanh()) }
pub fn gelu_grad(x: f32) -> f32 {
    let u = GC * (x + 0.044715 * x * x * x);
    let t = u.tanh();
    0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * GC * (1.0 + 3.0 * 0.044715 * x * x)
}

/// Mean softmax cross-entropy over rows. Returns (loss, dlogits, argmax).
pub fn softmax_ce(logits: &[f32], targets: &[u32], c: usize) -> (f32, Vec<f32>, Vec<u32>) {
    let b = targets.len();
    let mut d = vec![0.0f32; logits.len()];
    let mut loss = 0.0f32;
    let mut am = Vec::with_capacity(b);
    for r in 0..b {
        let l = &logits[r * c..(r + 1) * c];
        let mx = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let z: f32 = l.iter().map(|v| (v - mx).exp()).sum();
        let t = targets[r] as usize;
        loss += -(l[t] - mx - z.ln());
        for j in 0..c { d[r * c + j] = (l[j] - mx).exp() / z / b as f32; }
        d[r * c + t] -= 1.0 / b as f32;
        am.push(argmax(l));
    }
    (loss / b as f32, d, am)
}

pub fn argmax(l: &[f32]) -> u32 {
    let mut best = 0;
    for j in 1..l.len() { if l[j] > l[best] { best = j; } }
    best as u32
}

/// A trainable buffer with its gradient and AdamW moments.
#[derive(Clone)]
pub struct Param {
    pub w: Vec<f32>,
    pub g: Vec<f32>,
    m: Vec<f32>,
    v: Vec<f32>,
    /// Apply weight decay (matrices yes, biases/norms no).
    pub decay: bool,
}

impl Param {
    pub fn new(w: Vec<f32>, decay: bool) -> Self {
        let n = w.len();
        Self { w, g: vec![0.0; n], m: vec![0.0; n], v: vec![0.0; n], decay }
    }
    pub fn zeros(n: usize) -> Self { Self::new(vec![0.0; n], false) }
    pub fn ones(n: usize) -> Self { Self::new(vec![1.0; n], false) }
    /// Uniform(-1/sqrt(fan_in), 1/sqrt(fan_in)) matrix.
    pub fn uniform(n: usize, fan_in: usize, rng: &mut impl rand::Rng) -> Self {
        let bound = 1.0 / (fan_in as f32).sqrt();
        Self::new((0..n).map(|_| rng.random_range(-bound..bound)).collect(), true)
    }
    pub fn len(&self) -> usize { self.w.len() }
    pub fn is_empty(&self) -> bool { self.w.is_empty() }
    pub fn zero_grad(&mut self) { self.g.iter_mut().for_each(|x| *x = 0.0); }
    pub fn reset_moments(&mut self) {
        self.m.iter_mut().for_each(|x| *x = 0.0);
        self.v.iter_mut().for_each(|x| *x = 0.0);
    }
    pub fn grad_sq(&self) -> f64 { self.g.iter().map(|&x| (x as f64) * (x as f64)).sum() }
    pub fn adamw(&mut self, h: &AdamHyper, scale: f32) {
        adamw_slice(&mut self.w, &self.g, &mut self.m, &mut self.v, h, scale, self.decay);
    }
}

#[derive(Clone, Copy, Debug)]
pub struct AdamHyper { pub lr: f32, pub b1: f32, pub b2: f32, pub eps: f32, pub wd: f32, pub t: u32 }

impl AdamHyper {
    pub fn new(lr: f32) -> Self { Self { lr, b1: 0.9, b2: 0.999, eps: 1e-8, wd: 0.0, t: 0 } }
}

/// One AdamW update of `w` with gradient `g·scale` (scale = clip factor).
pub fn adamw_slice(w: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], h: &AdamHyper, scale: f32, decay: bool) {
    let bc1 = 1.0 - h.b1.powi(h.t as i32);
    let bc2 = 1.0 - h.b2.powi(h.t as i32);
    let wd = if decay { h.wd } else { 0.0 };
    for i in 0..w.len() {
        let gi = g[i] * scale;
        m[i] = h.b1 * m[i] + (1.0 - h.b1) * gi;
        v[i] = h.b2 * v[i] + (1.0 - h.b2) * gi * gi;
        let upd = (m[i] / bc1) / ((v[i] / bc2).sqrt() + h.eps);
        w[i] -= h.lr * (upd + wd * w[i]);
    }
}

/// Per-task linear head `d_feat -> n_classes`.
#[derive(Clone)]
pub struct Head { pub w: Param, pub b: Param, pub din: usize, pub dout: usize }

impl Head {
    pub fn new(din: usize, dout: usize, rng: &mut impl rand::Rng) -> Self {
        Self { w: Param::uniform(din * dout, din, rng), b: Param::zeros(dout), din, dout }
    }
    pub fn params(&mut self) -> Vec<&mut Param> { vec![&mut self.w, &mut self.b] }
    pub fn n_params(&self) -> usize { self.w.len() + self.b.len() }
}
