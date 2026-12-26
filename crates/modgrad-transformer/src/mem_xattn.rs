//! General-purpose native in-layer episodic memory module (`EMEM1`).
//!
//! Pure Rust, `f32`, zero GPU dependencies (fully CPU unit-testable with finite-difference
//! gradchecks). Designed to sit *inside* a frozen or mid-trained transformer:
//!
//! - [`EpisodicCompressor`]: Perceiver-style cross-attention writer that compresses a sequence
//!   of mid-layer hidden states `H_ep [T_ep, model_dim]` into `num_slots` latent memory vectors
//!   `M [num_slots, model_dim]` — zero raw text retained after compression.
//! - [`GatedMemXAttn`]: Flamingo-style gated cross-attention reader inserted after chosen
//!   transformer blocks, upstream of the model's reasoning layers. Initialized with
//!   `alpha_attn = 0.0` (exact base-model identity at step 0) and non-zero random projections
//!   (`std = 0.02`) so `dL/d(alpha_attn) != 0` immediately on step 0.
//! - [`EpisodicMemoryBank`]: bundles config, compressor, readers, and AdamW state with
//!   `"EMEM1"` binary persistence (`bincode`).

use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;

use serde::{Deserialize, Serialize};

// ─── Deterministic PRNG ─────────────────────────────────────────────────────

#[inline]
fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

/// Box-Muller standard normal scaled by `std`.
fn rand_normal_vec(n: usize, std: f32, seed: &mut u64) -> Vec<f32> {
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let u1 = ((xorshift64(seed) >> 11) as f64 + 1.0) / ((1u64 << 53) as f64 + 1.0);
        let u2 = ((xorshift64(seed) >> 11) as f64) / ((1u64 << 53) as f64);
        let mag = (-2.0 * u1.ln()).sqrt() as f32 * std;
        let ang = (2.0 * std::f64::consts::PI * u2) as f32;
        out.push(mag * ang.cos());
        if out.len() < n {
            out.push(mag * ang.sin());
        }
    }
    out
}

// ─── Linear / LayerNorm / Attention Helpers ─────────────────────────────────

/// `y = x @ w^T`, where `x` is `[rows, in_dim]`, `w` is `[out_dim, in_dim]`, `y` is `[rows, out_dim]`.
fn linear_fwd(x: &[f32], w: &[f32], rows: usize, in_dim: usize, out_dim: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; rows * out_dim];
    for r in 0..rows {
        let xr = &x[r * in_dim..(r + 1) * in_dim];
        let yr = &mut y[r * out_dim..(r + 1) * out_dim];
        for o in 0..out_dim {
            let wo = &w[o * in_dim..(o + 1) * in_dim];
            let mut acc = 0.0f32;
            for i in 0..in_dim {
                acc += xr[i] * wo[i];
            }
            yr[o] = acc;
        }
    }
    y
}

/// Backward of `y = x @ w^T`: returns `(dx [rows, in_dim], dw [out_dim, in_dim])`.
fn linear_bwd(
    x: &[f32],
    w: &[f32],
    dy: &[f32],
    rows: usize,
    in_dim: usize,
    out_dim: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut dx = vec![0.0f32; rows * in_dim];
    let mut dw = vec![0.0f32; out_dim * in_dim];
    for r in 0..rows {
        let xr = &x[r * in_dim..(r + 1) * in_dim];
        let dyr = &dy[r * out_dim..(r + 1) * out_dim];
        let dxr = &mut dx[r * in_dim..(r + 1) * in_dim];
        for o in 0..out_dim {
            let g = dyr[o];
            if g == 0.0 {
                continue;
            }
            let wo = &w[o * in_dim..(o + 1) * in_dim];
            let dwo = &mut dw[o * in_dim..(o + 1) * in_dim];
            for i in 0..in_dim {
                dxr[i] += g * wo[i];
                dwo[i] += g * xr[i];
            }
        }
    }
    (dx, dw)
}

#[derive(Clone)]
struct LnCache {
    x_hat: Vec<f32>,
    inv_std: Vec<f32>,
    rows: usize,
    dim: usize,
}

fn layer_norm_fwd(x: &[f32], w: &[f32], b: &[f32], rows: usize, dim: usize, eps: f32) -> (Vec<f32>, LnCache) {
    let mut y = vec![0.0f32; rows * dim];
    let mut x_hat = vec![0.0f32; rows * dim];
    let mut inv_std = vec![0.0f32; rows];
    let inv_d = 1.0 / dim as f32;
    for r in 0..rows {
        let off = r * dim;
        let xr = &x[off..off + dim];
        let mean: f32 = xr.iter().sum::<f32>() * inv_d;
        let var: f32 = xr.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() * inv_d;
        let istd = 1.0 / (var + eps).sqrt();
        inv_std[r] = istd;
        for c in 0..dim {
            let xh = (xr[c] - mean) * istd;
            x_hat[off + c] = xh;
            y[off + c] = xh * w[c] + b[c];
        }
    }
    (y, LnCache { x_hat, inv_std, rows, dim })
}

fn layer_norm_bwd(dy: &[f32], w: &[f32], cache: &LnCache) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let (rows, dim) = (cache.rows, cache.dim);
    let mut dx = vec![0.0f32; rows * dim];
    let mut dw = vec![0.0f32; dim];
    let mut db = vec![0.0f32; dim];
    let inv_d = 1.0 / dim as f32;
    for r in 0..rows {
        let off = r * dim;
        let dyr = &dy[off..off + dim];
        let xhr = &cache.x_hat[off..off + dim];
        let istd = cache.inv_std[r];
        let mut sum_dy_w = 0.0f32;
        let mut sum_dy_w_xh = 0.0f32;
        for c in 0..dim {
            let g = dyr[c];
            dw[c] += g * xhr[c];
            db[c] += g;
            let dyw = g * w[c];
            sum_dy_w += dyw;
            sum_dy_w_xh += dyw * xhr[c];
        }
        let mean_dyw = sum_dy_w * inv_d;
        let mean_dyw_xh = sum_dy_w_xh * inv_d;
        for c in 0..dim {
            dx[off + c] = istd * (dyr[c] * w[c] - mean_dyw - xhr[c] * mean_dyw_xh);
        }
    }
    (dx, dw, db)
}

/// Multi-head cross-attention forward (`q: [nq, mem_dim]`, `k,v: [nk, mem_dim]`).
/// Returns `(ctx [nq, mem_dim], probs [n_heads, nq, nk])`.
fn mh_attn_fwd(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    nq: usize,
    nk: usize,
    n_heads: usize,
    head_dim: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mem_dim = n_heads * head_dim;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut ctx = vec![0.0f32; nq * mem_dim];
    let mut probs = vec![0.0f32; n_heads * nq * nk];
    let mut scores = vec![0.0f32; nk];

    for h in 0..n_heads {
        let h_off = h * head_dim;
        for qi in 0..nq {
            let qs = &q[qi * mem_dim + h_off..qi * mem_dim + h_off + head_dim];
            let mut max_s = f32::NEG_INFINITY;
            for ki in 0..nk {
                let ks = &k[ki * mem_dim + h_off..ki * mem_dim + h_off + head_dim];
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += qs[d] * ks[d];
                }
                let s = dot * scale;
                scores[ki] = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut sum_e = 0.0f32;
            let p_row = &mut probs[(h * nq + qi) * nk..(h * nq + qi + 1) * nk];
            for ki in 0..nk {
                let e = (scores[ki] - max_s).exp();
                p_row[ki] = e;
                sum_e += e;
            }
            let inv_s = 1.0 / sum_e.max(1e-20);
            for ki in 0..nk {
                p_row[ki] *= inv_s;
            }
            let out_s = &mut ctx[qi * mem_dim + h_off..qi * mem_dim + h_off + head_dim];
            for ki in 0..nk {
                let p = p_row[ki];
                let vs = &v[ki * mem_dim + h_off..ki * mem_dim + h_off + head_dim];
                for d in 0..head_dim {
                    out_s[d] += p * vs[d];
                }
            }
        }
    }
    (ctx, probs)
}

/// Multi-head cross-attention backward. Returns `(dq, dk, dv)`.
fn mh_attn_bwd(
    d_ctx: &[f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    probs: &[f32],
    nq: usize,
    nk: usize,
    n_heads: usize,
    head_dim: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mem_dim = n_heads * head_dim;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut dq = vec![0.0f32; nq * mem_dim];
    let mut dk = vec![0.0f32; nk * mem_dim];
    let mut dv = vec![0.0f32; nk * mem_dim];
    let mut dp = vec![0.0f32; nk];

    for h in 0..n_heads {
        let h_off = h * head_dim;
        for qi in 0..nq {
            let dc = &d_ctx[qi * mem_dim + h_off..qi * mem_dim + h_off + head_dim];
            let p_row = &probs[(h * nq + qi) * nk..(h * nq + qi + 1) * nk];
            let mut dot_p_dp = 0.0f32;
            for ki in 0..nk {
                let vs = &v[ki * mem_dim + h_off..ki * mem_dim + h_off + head_dim];
                let dvs = &mut dv[ki * mem_dim + h_off..ki * mem_dim + h_off + head_dim];
                let p = p_row[ki];
                let mut dpk = 0.0f32;
                for d in 0..head_dim {
                    dvs[d] += p * dc[d];
                    dpk += dc[d] * vs[d];
                }
                dp[ki] = dpk;
                dot_p_dp += p * dpk;
            }
            let qs = &q[qi * mem_dim + h_off..qi * mem_dim + h_off + head_dim];
            let dqs = &mut dq[qi * mem_dim + h_off..qi * mem_dim + h_off + head_dim];
            for ki in 0..nk {
                let ds = p_row[ki] * (dp[ki] - dot_p_dp) * scale;
                let ks = &k[ki * mem_dim + h_off..ki * mem_dim + h_off + head_dim];
                let dks = &mut dk[ki * mem_dim + h_off..ki * mem_dim + h_off + head_dim];
                for d in 0..head_dim {
                    dqs[d] += ds * ks[d];
                    dks[d] += ds * qs[d];
                }
            }
        }
    }
    (dq, dk, dv)
}

// ─── Minimal AdamW Helper ───────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
struct AdamState {
    m: Vec<f32>,
    v: Vec<f32>,
}

impl AdamState {
    fn new(len: usize) -> Self {
        Self { m: vec![0.0; len], v: vec![0.0; len] }
    }

    fn step_slice(&mut self, param: &mut [f32], grad: &[f32], lr: f32, wd: f32, bc1: f32, bc2: f32, scale: f32) {
        const B1: f32 = 0.9;
        const B2: f32 = 0.999;
        const EPS: f32 = 1e-8;
        for i in 0..param.len() {
            let g = grad[i] * scale;
            let m = B1 * self.m[i] + (1.0 - B1) * g;
            let v = B2 * self.v[i] + (1.0 - B2) * g * g;
            self.m[i] = m;
            self.v[i] = v;
            let m_hat = m / bc1;
            let v_hat = v / bc2;
            param[i] = param[i] * (1.0 - lr * wd) - lr * m_hat / (v_hat.sqrt() + EPS);
        }
    }
}

fn sq_norm(xs: &[f32]) -> f64 {
    xs.iter().map(|&x| (x as f64) * (x as f64)).sum()
}

fn add_inplace(dst: &mut [f32], src: &[f32]) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d += s;
    }
}

// ─── Public Config ──────────────────────────────────────────────────────────

/// Shape and placement configuration for native in-layer episodic memory (`EMEM1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemXAttnConfig {
    pub model_dim: usize,
    pub mem_dim: usize,
    pub n_heads: usize,
    pub num_slots: usize,
    /// Transformer layer whose hidden states `[T_ep, model_dim]` feed the compressor.
    pub tap_layer: usize,
    /// Layer indices after which a [`GatedMemXAttn`] reader is applied.
    pub mem_layers: Vec<usize>,
    pub ln_eps: f32,
}

impl MemXAttnConfig {
    pub fn head_dim(&self) -> usize {
        self.mem_dim / self.n_heads.max(1)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.model_dim == 0 || self.mem_dim == 0 || self.n_heads == 0 || self.num_slots == 0 {
            return Err("MemXAttnConfig: dimensions must be > 0".into());
        }
        if self.mem_dim % self.n_heads != 0 {
            return Err(format!("MemXAttnConfig: mem_dim {} not divisible by n_heads {}", self.mem_dim, self.n_heads));
        }
        if self.mem_layers.is_empty() {
            return Err("MemXAttnConfig: mem_layers must be non-empty".into());
        }
        if !(self.ln_eps > 0.0 && self.ln_eps.is_finite()) {
            return Err("MemXAttnConfig: ln_eps must be finite and > 0".into());
        }
        Ok(())
    }
}

// ─── Episodic Compressor (Writer) ───────────────────────────────────────────

/// Perceiver-style cross-attention writer compressing `H_ep [T_ep, d]` into `[M, d]`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EpisodicCompressor {
    pub d: usize,
    pub mem_dim: usize,
    pub n_heads: usize,
    pub num_slots: usize,
    pub ln_eps: f32,
    pub queries: Vec<f32>, // [num_slots, d]
    pub ln_w: Vec<f32>,    // [d]
    pub ln_b: Vec<f32>,    // [d]
    pub w_q: Vec<f32>,     // [mem_dim, d]
    pub w_k: Vec<f32>,     // [mem_dim, d]
    pub w_v: Vec<f32>,     // [mem_dim, d]
    pub w_o: Vec<f32>,     // [d, mem_dim]
}

#[derive(Debug, Clone)]
pub struct CompressorGrads {
    pub queries: Vec<f32>,
    pub ln_w: Vec<f32>,
    pub ln_b: Vec<f32>,
    pub w_q: Vec<f32>,
    pub w_k: Vec<f32>,
    pub w_v: Vec<f32>,
    pub w_o: Vec<f32>,
}

impl CompressorGrads {
    pub fn zero_like(c: &EpisodicCompressor) -> Self {
        Self {
            queries: vec![0.0; c.queries.len()],
            ln_w: vec![0.0; c.ln_w.len()],
            ln_b: vec![0.0; c.ln_b.len()],
            w_q: vec![0.0; c.w_q.len()],
            w_k: vec![0.0; c.w_k.len()],
            w_v: vec![0.0; c.w_v.len()],
            w_o: vec![0.0; c.w_o.len()],
        }
    }

    pub fn add_assign(&mut self, other: &Self) {
        add_inplace(&mut self.queries, &other.queries);
        add_inplace(&mut self.ln_w, &other.ln_w);
        add_inplace(&mut self.ln_b, &other.ln_b);
        add_inplace(&mut self.w_q, &other.w_q);
        add_inplace(&mut self.w_k, &other.w_k);
        add_inplace(&mut self.w_v, &other.w_v);
        add_inplace(&mut self.w_o, &other.w_o);
    }

    pub fn scale(&mut self, s: f32) {
        for v in [
            &mut self.queries,
            &mut self.ln_w,
            &mut self.ln_b,
            &mut self.w_q,
            &mut self.w_k,
            &mut self.w_v,
            &mut self.w_o,
        ] {
            for x in v.iter_mut() {
                *x *= s;
            }
        }
    }

    pub fn sq_norm(&self) -> f64 {
        sq_norm(&self.queries)
            + sq_norm(&self.ln_w)
            + sq_norm(&self.ln_b)
            + sq_norm(&self.w_q)
            + sq_norm(&self.w_k)
            + sq_norm(&self.w_v)
            + sq_norm(&self.w_o)
    }
}

pub struct CompressorCache {
    t_ep: usize,
    ln: LnCache,
    xn: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    probs: Vec<f32>,
    ctx: Vec<f32>,
}

impl EpisodicCompressor {
    pub fn new(cfg: &MemXAttnConfig, seed: &mut u64) -> Self {
        let (d, md, m) = (cfg.model_dim, cfg.mem_dim, cfg.num_slots);
        Self {
            d,
            mem_dim: md,
            n_heads: cfg.n_heads,
            num_slots: m,
            ln_eps: cfg.ln_eps,
            queries: rand_normal_vec(m * d, 0.02, seed),
            ln_w: vec![1.0; d],
            ln_b: vec![0.0; d],
            w_q: rand_normal_vec(md * d, 0.02, seed),
            w_k: rand_normal_vec(md * d, 0.02, seed),
            w_v: rand_normal_vec(md * d, 0.02, seed),
            w_o: rand_normal_vec(d * md, 0.02, seed),
        }
    }

    /// Compress episode hidden states `h_ep [t_ep, d]` into `[num_slots, d]` latent memory vectors.
    pub fn forward(&self, h_ep: &[f32], t_ep: usize) -> (Vec<f32>, CompressorCache) {
        assert_eq!(h_ep.len(), t_ep * self.d);
        let head_dim = self.mem_dim / self.n_heads;
        let (xn, ln) = layer_norm_fwd(h_ep, &self.ln_w, &self.ln_b, t_ep, self.d, self.ln_eps);
        let q = linear_fwd(&self.queries, &self.w_q, self.num_slots, self.d, self.mem_dim);
        let k = linear_fwd(&xn, &self.w_k, t_ep, self.d, self.mem_dim);
        let v = linear_fwd(&xn, &self.w_v, t_ep, self.d, self.mem_dim);
        let (ctx, probs) = mh_attn_fwd(&q, &k, &v, self.num_slots, t_ep, self.n_heads, head_dim);
        let proj = linear_fwd(&ctx, &self.w_o, self.num_slots, self.mem_dim, self.d);
        let mut mem_slots = self.queries.clone();
        add_inplace(&mut mem_slots, &proj);
        (mem_slots, CompressorCache { t_ep, ln, xn, q, k, v, probs, ctx })
    }

    /// Backward from `d_mem [num_slots, d]`. Returns `(param_grads, d_h_ep [t_ep, d])`.
    pub fn backward(&self, d_mem: &[f32], cache: &CompressorCache) -> (CompressorGrads, Vec<f32>) {
        let head_dim = self.mem_dim / self.n_heads;
        let (d_ctx, dw_o) = linear_bwd(&cache.ctx, &self.w_o, d_mem, self.num_slots, self.mem_dim, self.d);
        let (dq, dk, dv) = mh_attn_bwd(
            &d_ctx,
            &cache.q,
            &cache.k,
            &cache.v,
            &cache.probs,
            self.num_slots,
            cache.t_ep,
            self.n_heads,
            head_dim,
        );
        let (d_queries_proj, dw_q) = linear_bwd(&self.queries, &self.w_q, &dq, self.num_slots, self.d, self.mem_dim);
        let (d_xn_k, dw_k) = linear_bwd(&cache.xn, &self.w_k, &dk, cache.t_ep, self.d, self.mem_dim);
        let (d_xn_v, dw_v) = linear_bwd(&cache.xn, &self.w_v, &dv, cache.t_ep, self.d, self.mem_dim);
        let mut d_xn = d_xn_k;
        add_inplace(&mut d_xn, &d_xn_v);
        let (d_h_ep, d_ln_w, d_ln_b) = layer_norm_bwd(&d_xn, &self.ln_w, &cache.ln);
        let mut d_queries = d_mem.to_vec();
        add_inplace(&mut d_queries, &d_queries_proj);
        (
            CompressorGrads {
                queries: d_queries,
                ln_w: d_ln_w,
                ln_b: d_ln_b,
                w_q: dw_q,
                w_k: dw_k,
                w_v: dw_v,
                w_o: dw_o,
            },
            d_h_ep,
        )
    }

    pub fn param_count(&self) -> usize {
        self.queries.len()
            + self.ln_w.len()
            + self.ln_b.len()
            + self.w_q.len()
            + self.w_k.len()
            + self.w_v.len()
            + self.w_o.len()
    }
}

// ─── Gated Cross-Attention Reader (Flamingo-style) ──────────────────────────

/// Zero-gate-initialized cross-attention reader inserted inside a transformer block stack.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GatedMemXAttn {
    pub d: usize,
    pub mem_dim: usize,
    pub n_heads: usize,
    pub ln_eps: f32,
    pub ln_y_w: Vec<f32>, // [d]
    pub ln_y_b: Vec<f32>, // [d]
    pub ln_m_w: Vec<f32>, // [d]
    pub ln_m_b: Vec<f32>, // [d]
    pub w_q: Vec<f32>,    // [mem_dim, d]
    pub w_k: Vec<f32>,    // [mem_dim, d]
    pub w_v: Vec<f32>,    // [mem_dim, d]
    pub w_o: Vec<f32>,    // [d, mem_dim]
    /// Gate scalar passed through `tanh(alpha_attn)`. Initialized to `0.0` (exact base identity).
    pub alpha_attn: f32,
}

#[derive(Debug, Clone)]
pub struct GatedMemXAttnGrads {
    pub ln_y_w: Vec<f32>,
    pub ln_y_b: Vec<f32>,
    pub ln_m_w: Vec<f32>,
    pub ln_m_b: Vec<f32>,
    pub w_q: Vec<f32>,
    pub w_k: Vec<f32>,
    pub w_v: Vec<f32>,
    pub w_o: Vec<f32>,
    pub alpha_attn: f32,
}

impl GatedMemXAttnGrads {
    pub fn zero_like(r: &GatedMemXAttn) -> Self {
        Self {
            ln_y_w: vec![0.0; r.ln_y_w.len()],
            ln_y_b: vec![0.0; r.ln_y_b.len()],
            ln_m_w: vec![0.0; r.ln_m_w.len()],
            ln_m_b: vec![0.0; r.ln_m_b.len()],
            w_q: vec![0.0; r.w_q.len()],
            w_k: vec![0.0; r.w_k.len()],
            w_v: vec![0.0; r.w_v.len()],
            w_o: vec![0.0; r.w_o.len()],
            alpha_attn: 0.0,
        }
    }

    pub fn add_assign(&mut self, other: &Self) {
        add_inplace(&mut self.ln_y_w, &other.ln_y_w);
        add_inplace(&mut self.ln_y_b, &other.ln_y_b);
        add_inplace(&mut self.ln_m_w, &other.ln_m_w);
        add_inplace(&mut self.ln_m_b, &other.ln_m_b);
        add_inplace(&mut self.w_q, &other.w_q);
        add_inplace(&mut self.w_k, &other.w_k);
        add_inplace(&mut self.w_v, &other.w_v);
        add_inplace(&mut self.w_o, &other.w_o);
        self.alpha_attn += other.alpha_attn;
    }

    pub fn scale(&mut self, s: f32) {
        for v in [
            &mut self.ln_y_w,
            &mut self.ln_y_b,
            &mut self.ln_m_w,
            &mut self.ln_m_b,
            &mut self.w_q,
            &mut self.w_k,
            &mut self.w_v,
            &mut self.w_o,
        ] {
            for x in v.iter_mut() {
                *x *= s;
            }
        }
        self.alpha_attn *= s;
    }

    pub fn sq_norm(&self) -> f64 {
        sq_norm(&self.ln_y_w)
            + sq_norm(&self.ln_y_b)
            + sq_norm(&self.ln_m_w)
            + sq_norm(&self.ln_m_b)
            + sq_norm(&self.w_q)
            + sq_norm(&self.w_k)
            + sq_norm(&self.w_v)
            + sq_norm(&self.w_o)
            + (self.alpha_attn as f64) * (self.alpha_attn as f64)
    }
}

pub struct GatedMemXAttnCache {
    empty: bool,
    t_q: usize,
    m_slots: usize,
    ln_y: LnCache,
    ln_m: LnCache,
    yn: Vec<f32>,
    mn: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    probs: Vec<f32>,
    ctx: Vec<f32>,
    proj: Vec<f32>,
    gate: f32,
}

impl GatedMemXAttn {
    pub fn new(cfg: &MemXAttnConfig, seed: &mut u64) -> Self {
        let (d, md) = (cfg.model_dim, cfg.mem_dim);
        Self {
            d,
            mem_dim: md,
            n_heads: cfg.n_heads,
            ln_eps: cfg.ln_eps,
            ln_y_w: vec![1.0; d],
            ln_y_b: vec![0.0; d],
            ln_m_w: vec![1.0; d],
            ln_m_b: vec![0.0; d],
            w_q: rand_normal_vec(md * d, 0.02, seed),
            w_k: rand_normal_vec(md * d, 0.02, seed),
            w_v: rand_normal_vec(md * d, 0.02, seed),
            w_o: rand_normal_vec(d * md, 0.02, seed),
            alpha_attn: 0.0,
        }
    }

    /// Forward `y_out = y + tanh(alpha_attn) * CrossAttn(LN_y(y), LN_m(mem))`.
    /// When `m_slots == 0`, returns `y` unmodified (bit-for-bit identity).
    pub fn forward(&self, y: &[f32], t_q: usize, mem: &[f32], m_slots: usize) -> (Vec<f32>, GatedMemXAttnCache) {
        assert_eq!(y.len(), t_q * self.d);
        if m_slots == 0 {
            return (
                y.to_vec(),
                GatedMemXAttnCache {
                    empty: true,
                    t_q,
                    m_slots: 0,
                    ln_y: LnCache { x_hat: Vec::new(), inv_std: Vec::new(), rows: 0, dim: 0 },
                    ln_m: LnCache { x_hat: Vec::new(), inv_std: Vec::new(), rows: 0, dim: 0 },
                    yn: Vec::new(),
                    mn: Vec::new(),
                    q: Vec::new(),
                    k: Vec::new(),
                    v: Vec::new(),
                    probs: Vec::new(),
                    ctx: Vec::new(),
                    proj: Vec::new(),
                    gate: 0.0,
                },
            );
        }
        assert_eq!(mem.len(), m_slots * self.d);
        let head_dim = self.mem_dim / self.n_heads;
        let (yn, ln_y) = layer_norm_fwd(y, &self.ln_y_w, &self.ln_y_b, t_q, self.d, self.ln_eps);
        let (mn, ln_m) = layer_norm_fwd(mem, &self.ln_m_w, &self.ln_m_b, m_slots, self.d, self.ln_eps);
        let q = linear_fwd(&yn, &self.w_q, t_q, self.d, self.mem_dim);
        let k = linear_fwd(&mn, &self.w_k, m_slots, self.d, self.mem_dim);
        let v = linear_fwd(&mn, &self.w_v, m_slots, self.d, self.mem_dim);
        let (ctx, probs) = mh_attn_fwd(&q, &k, &v, t_q, m_slots, self.n_heads, head_dim);
        let proj = linear_fwd(&ctx, &self.w_o, t_q, self.mem_dim, self.d);
        let gate = self.alpha_attn.tanh();
        let mut y_out = y.to_vec();
        if gate != 0.0 {
            for (o, &p) in y_out.iter_mut().zip(&proj) {
                *o += gate * p;
            }
        }
        (
            y_out,
            GatedMemXAttnCache { empty: false, t_q, m_slots, ln_y, ln_m, yn, mn, q, k, v, probs, ctx, proj, gate },
        )
    }

    /// Backward from `d_y_out [t_q, d]`. Returns `(d_y_in [t_q, d], d_mem [m_slots, d], grads)`.
    pub fn backward(&self, d_y_out: &[f32], cache: &GatedMemXAttnCache) -> (Vec<f32>, Vec<f32>, GatedMemXAttnGrads) {
        if cache.empty {
            return (d_y_out.to_vec(), Vec::new(), GatedMemXAttnGrads::zero_like(self));
        }
        let head_dim = self.mem_dim / self.n_heads;
        let mut d_gate = 0.0f32;
        for (&g, &p) in d_y_out.iter().zip(&cache.proj) {
            d_gate += g * p;
        }
        let d_alpha = d_gate * (1.0 - cache.gate * cache.gate);
        let d_proj: Vec<f32> = d_y_out.iter().map(|&g| g * cache.gate).collect();

        let (d_ctx, dw_o) = linear_bwd(&cache.ctx, &self.w_o, &d_proj, cache.t_q, self.mem_dim, self.d);
        let (dq, dk, dv) = mh_attn_bwd(
            &d_ctx,
            &cache.q,
            &cache.k,
            &cache.v,
            &cache.probs,
            cache.t_q,
            cache.m_slots,
            self.n_heads,
            head_dim,
        );
        let (d_yn, dw_q) = linear_bwd(&cache.yn, &self.w_q, &dq, cache.t_q, self.d, self.mem_dim);
        let (d_mn_k, dw_k) = linear_bwd(&cache.mn, &self.w_k, &dk, cache.m_slots, self.d, self.mem_dim);
        let (d_mn_v, dw_v) = linear_bwd(&cache.mn, &self.w_v, &dv, cache.m_slots, self.d, self.mem_dim);
        let mut d_mn = d_mn_k;
        add_inplace(&mut d_mn, &d_mn_v);
        let (d_y_ln, d_ln_y_w, d_ln_y_b) = layer_norm_bwd(&d_yn, &self.ln_y_w, &cache.ln_y);
        let (d_mem, d_ln_m_w, d_ln_m_b) = layer_norm_bwd(&d_mn, &self.ln_m_w, &cache.ln_m);

        let mut d_y_in = d_y_out.to_vec();
        add_inplace(&mut d_y_in, &d_y_ln);

        (
            d_y_in,
            d_mem,
            GatedMemXAttnGrads {
                ln_y_w: d_ln_y_w,
                ln_y_b: d_ln_y_b,
                ln_m_w: d_ln_m_w,
                ln_m_b: d_ln_m_b,
                w_q: dw_q,
                w_k: dw_k,
                w_v: dw_v,
                w_o: dw_o,
                alpha_attn: d_alpha,
            },
        )
    }

    pub fn param_count(&self) -> usize {
        self.ln_y_w.len()
            + self.ln_y_b.len()
            + self.ln_m_w.len()
            + self.ln_m_b.len()
            + self.w_q.len()
            + self.w_k.len()
            + self.w_v.len()
            + self.w_o.len()
            + 1
    }
}

// ─── Full Memory Bank + Optimizer + EMEM1 Persistence ───────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CompressorAdam {
    queries: AdamState,
    ln_w: AdamState,
    ln_b: AdamState,
    w_q: AdamState,
    w_k: AdamState,
    w_v: AdamState,
    w_o: AdamState,
}

impl CompressorAdam {
    fn new(c: &EpisodicCompressor) -> Self {
        Self {
            queries: AdamState::new(c.queries.len()),
            ln_w: AdamState::new(c.ln_w.len()),
            ln_b: AdamState::new(c.ln_b.len()),
            w_q: AdamState::new(c.w_q.len()),
            w_k: AdamState::new(c.w_k.len()),
            w_v: AdamState::new(c.w_v.len()),
            w_o: AdamState::new(c.w_o.len()),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ReaderAdam {
    ln_y_w: AdamState,
    ln_y_b: AdamState,
    ln_m_w: AdamState,
    ln_m_b: AdamState,
    w_q: AdamState,
    w_k: AdamState,
    w_v: AdamState,
    w_o: AdamState,
    alpha_attn: AdamState,
}

impl ReaderAdam {
    fn new(r: &GatedMemXAttn) -> Self {
        Self {
            ln_y_w: AdamState::new(r.ln_y_w.len()),
            ln_y_b: AdamState::new(r.ln_y_b.len()),
            ln_m_w: AdamState::new(r.ln_m_w.len()),
            ln_m_b: AdamState::new(r.ln_m_b.len()),
            w_q: AdamState::new(r.w_q.len()),
            w_k: AdamState::new(r.w_k.len()),
            w_v: AdamState::new(r.w_v.len()),
            w_o: AdamState::new(r.w_o.len()),
            alpha_attn: AdamState::new(1),
        }
    }
}

/// Complete trainable episodic memory bank (`"EMEM1"` checkpoint format).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EpisodicMemoryBank {
    pub cfg: MemXAttnConfig,
    pub compressor: EpisodicCompressor,
    pub readers: Vec<GatedMemXAttn>,
    step: u64,
    comp_adam: CompressorAdam,
    reader_adam: Vec<ReaderAdam>,
}

impl EpisodicMemoryBank {
    pub fn new(cfg: MemXAttnConfig, seed: u64) -> Result<Self, String> {
        cfg.validate()?;
        let mut s = if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed };
        let compressor = EpisodicCompressor::new(&cfg, &mut s);
        let readers: Vec<GatedMemXAttn> = (0..cfg.mem_layers.len())
            .map(|_| GatedMemXAttn::new(&cfg, &mut s))
            .collect();
        let comp_adam = CompressorAdam::new(&compressor);
        let reader_adam = readers.iter().map(ReaderAdam::new).collect();
        Ok(Self { cfg, compressor, readers, step: 0, comp_adam, reader_adam })
    }

    pub fn reader_index_for_layer(&self, layer_idx: usize) -> Option<usize> {
        self.cfg.mem_layers.iter().position(|&l| l == layer_idx)
    }

    pub fn param_count(&self) -> usize {
        self.compressor.param_count() + self.readers.iter().map(GatedMemXAttn::param_count).sum::<usize>()
    }

    pub fn zero_grads(&self) -> (CompressorGrads, Vec<GatedMemXAttnGrads>) {
        (
            CompressorGrads::zero_like(&self.compressor),
            self.readers.iter().map(GatedMemXAttnGrads::zero_like).collect(),
        )
    }

    /// Global-norm-clipped AdamW step with separate `alpha_lr` (and zero weight decay on norms/gates).
    /// Returns the pre-clip global gradient L2 norm.
    pub fn step_adamw(
        &mut self,
        comp_g: &CompressorGrads,
        reader_g: &[GatedMemXAttnGrads],
        lr: f32,
        alpha_lr: f32,
        wd: f32,
        max_grad_norm: f32,
    ) -> f32 {
        assert_eq!(reader_g.len(), self.readers.len());
        let mut gsq = comp_g.sq_norm();
        for rg in reader_g {
            gsq += rg.sq_norm();
        }
        let gnorm = gsq.sqrt() as f32;
        let clip_scale = if max_grad_norm > 0.0 && gnorm > max_grad_norm {
            max_grad_norm / gnorm.max(1e-12)
        } else {
            1.0
        };

        self.step += 1;
        let t = self.step as f32;
        let bc1 = 1.0 - 0.9f32.powf(t);
        let bc2 = 1.0 - 0.999f32.powf(t);

        let c = &mut self.compressor;
        let ca = &mut self.comp_adam;
        ca.queries.step_slice(&mut c.queries, &comp_g.queries, lr, 0.0, bc1, bc2, clip_scale);
        ca.ln_w.step_slice(&mut c.ln_w, &comp_g.ln_w, lr, 0.0, bc1, bc2, clip_scale);
        ca.ln_b.step_slice(&mut c.ln_b, &comp_g.ln_b, lr, 0.0, bc1, bc2, clip_scale);
        ca.w_q.step_slice(&mut c.w_q, &comp_g.w_q, lr, wd, bc1, bc2, clip_scale);
        ca.w_k.step_slice(&mut c.w_k, &comp_g.w_k, lr, wd, bc1, bc2, clip_scale);
        ca.w_v.step_slice(&mut c.w_v, &comp_g.w_v, lr, wd, bc1, bc2, clip_scale);
        ca.w_o.step_slice(&mut c.w_o, &comp_g.w_o, lr, wd, bc1, bc2, clip_scale);

        for ((r, ra), rg) in self.readers.iter_mut().zip(&mut self.reader_adam).zip(reader_g) {
            ra.ln_y_w.step_slice(&mut r.ln_y_w, &rg.ln_y_w, lr, 0.0, bc1, bc2, clip_scale);
            ra.ln_y_b.step_slice(&mut r.ln_y_b, &rg.ln_y_b, lr, 0.0, bc1, bc2, clip_scale);
            ra.ln_m_w.step_slice(&mut r.ln_m_w, &rg.ln_m_w, lr, 0.0, bc1, bc2, clip_scale);
            ra.ln_m_b.step_slice(&mut r.ln_m_b, &rg.ln_m_b, lr, 0.0, bc1, bc2, clip_scale);
            ra.w_q.step_slice(&mut r.w_q, &rg.w_q, lr, wd, bc1, bc2, clip_scale);
            ra.w_k.step_slice(&mut r.w_k, &rg.w_k, lr, wd, bc1, bc2, clip_scale);
            ra.w_v.step_slice(&mut r.w_v, &rg.w_v, lr, wd, bc1, bc2, clip_scale);
            ra.w_o.step_slice(&mut r.w_o, &rg.w_o, lr, wd, bc1, bc2, clip_scale);
            let mut a_arr = [r.alpha_attn];
            ra.alpha_attn.step_slice(&mut a_arr, &[rg.alpha_attn], alpha_lr, 0.0, bc1, bc2, clip_scale);
            r.alpha_attn = a_arr[0].clamp(-4.0, 4.0);
        }
        gnorm
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), String> {
        let payload = bincode::serialize(self).map_err(|e| format!("serialize EMEM1: {e}"))?;
        let mut f = File::create(path.as_ref()).map_err(|e| format!("create EMEM1: {e}"))?;
        f.write_all(b"EMEM1").map_err(|e| e.to_string())?;
        f.write_all(&payload).map_err(|e| e.to_string())?;
        Ok(())
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self, String> {
        let mut f = File::open(path.as_ref()).map_err(|e| format!("open EMEM1: {e}"))?;
        let mut buf = Vec::new();
        f.read_to_end(&mut buf).map_err(|e| e.to_string())?;
        if buf.len() < 5 || &buf[..5] != b"EMEM1" {
            return Err("invalid EMEM1 magic header".into());
        }
        bincode::deserialize(&buf[5..]).map_err(|e| format!("deserialize EMEM1: {e}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_cfg() -> MemXAttnConfig {
        MemXAttnConfig {
            model_dim: 12,
            mem_dim: 8,
            n_heads: 2,
            num_slots: 3,
            tap_layer: 1,
            mem_layers: vec![0, 2],
            ln_eps: 1e-5,
        }
    }

    fn loss_fn(y_out: &[f32], target: &[f32]) -> f64 {
        let mut acc = 0.0f64;
        for (&a, &b) in y_out.iter().zip(target) {
            let diff = a as f64 - b as f64;
            acc += 0.5 * diff * diff;
        }
        acc
    }

    #[test]
    fn zero_init_alpha_is_exact_identity_with_nonzero_grad() {
        let cfg = mk_cfg();
        let bank = EpisodicMemoryBank::new(cfg.clone(), 42).unwrap();
        let mut seed = 7u64;
        let h_ep = rand_normal_vec(4 * cfg.model_dim, 0.5, &mut seed);
        let y = rand_normal_vec(5 * cfg.model_dim, 0.5, &mut seed);
        let target = rand_normal_vec(5 * cfg.model_dim, 0.5, &mut seed);

        let (mem, _cc) = bank.compressor.forward(&h_ep, 4);
        let (y_out, rc) = bank.readers[0].forward(&y, 5, &mem, cfg.num_slots);
        assert_eq!(y_out, y, "alpha=0 must be exact identity");

        let dy: Vec<f32> = y_out.iter().zip(&target).map(|(a, b)| a - b).collect();
        let (_dy_in, _d_mem, rg) = bank.readers[0].backward(&dy, &rc);
        assert!(rg.alpha_attn.abs() > 1e-6, "d_alpha_attn must be non-zero at step 0, got {}", rg.alpha_attn);
    }

    #[test]
    fn empty_memory_is_exact_identity() {
        let cfg = mk_cfg();
        let mut bank = EpisodicMemoryBank::new(cfg.clone(), 99).unwrap();
        bank.readers[0].alpha_attn = 0.7;
        let mut seed = 13u64;
        let y = rand_normal_vec(3 * cfg.model_dim, 0.5, &mut seed);
        let (y_out, rc) = bank.readers[0].forward(&y, 3, &[], 0);
        assert_eq!(y_out, y);
        let dy = vec![1.0f32; y.len()];
        let (dy_in, d_mem, rg) = bank.readers[0].backward(&dy, &rc);
        assert_eq!(dy_in, dy);
        assert!(d_mem.is_empty());
        assert_eq!(rg.alpha_attn, 0.0);
    }

    #[test]
    fn compressor_and_reader_gradcheck() {
        let cfg = mk_cfg();
        let mut bank = EpisodicMemoryBank::new(cfg.clone(), 123).unwrap();
        // Scale projections in the unit test so every gradient sits well above f32 rounding noise.
        {
            let r0 = &mut bank.readers[0];
            for x in r0.w_q.iter_mut()
                .chain(r0.w_k.iter_mut())
                .chain(r0.w_v.iter_mut())
                .chain(r0.w_o.iter_mut())
            {
                *x *= 8.0;
            }
            let c = &mut bank.compressor;
            for x in c.queries.iter_mut()
                .chain(c.w_q.iter_mut())
                .chain(c.w_k.iter_mut())
                .chain(c.w_v.iter_mut())
                .chain(c.w_o.iter_mut())
            {
                *x *= 8.0;
            }
        }
        bank.readers[0].alpha_attn = 0.45;

        let mut seed = 456u64;
        let t_ep = 4usize;
        let t_q = 3usize;
        let h_ep = rand_normal_vec(t_ep * cfg.model_dim, 0.6, &mut seed);
        let y = rand_normal_vec(t_q * cfg.model_dim, 0.6, &mut seed);
        let target = rand_normal_vec(t_q * cfg.model_dim, 0.6, &mut seed);

        let (mem, cc) = bank.compressor.forward(&h_ep, t_ep);
        let (y_out, rc) = bank.readers[0].forward(&y, t_q, &mem, cfg.num_slots);
        let dy_out: Vec<f32> = y_out.iter().zip(&target).map(|(a, b)| a - b).collect();
        let (dy_in, d_mem, rg) = bank.readers[0].backward(&dy_out, &rc);
        let (cg, _dh_ep) = bank.compressor.backward(&d_mem, &cc);

        let eps = 5e-3f32;
        let eval = |b: &EpisodicMemoryBank, y_in: &[f32]| -> f64 {
            let (m, _) = b.compressor.forward(&h_ep, t_ep);
            let (yo, _) = b.readers[0].forward(y_in, t_q, &m, cfg.num_slots);
            loss_fn(&yo, &target)
        };
        let check = |name: &str, ana: f32, num: f64| {
            let abs_err = (ana as f64 - num).abs();
            let denom = (ana.abs() as f64).max(num.abs()).max(1e-5);
            let rel = abs_err / denom;
            eprintln!("  {name:18} ana={ana:+.6e} num={num:+.6e} rel={rel:.3e} abs={abs_err:.3e}");
            assert!(
                abs_err < 5e-5 || rel < 2e-3,
                "{name}: ana={ana:.6e} num={num:.6e} rel={rel:.3e} abs={abs_err:.3e}"
            );
        };

        // Reader alpha_attn
        let mut bp = bank.clone(); bp.readers[0].alpha_attn += eps;
        let mut bm = bank.clone(); bm.readers[0].alpha_attn -= eps;
        check("reader.alpha_attn", rg.alpha_attn, (eval(&bp, &y) - eval(&bm, &y)) / (2.0 * eps as f64));

        // Reader weights + norms
        for i in [0usize, 5, 19] {
            let mut bp = bank.clone(); bp.readers[0].w_q[i] += eps;
            let mut bm = bank.clone(); bm.readers[0].w_q[i] -= eps;
            check("reader.w_q", rg.w_q[i], (eval(&bp, &y) - eval(&bm, &y)) / (2.0 * eps as f64));

            let mut bp = bank.clone(); bp.readers[0].w_k[i] += eps;
            let mut bm = bank.clone(); bm.readers[0].w_k[i] -= eps;
            check("reader.w_k", rg.w_k[i], (eval(&bp, &y) - eval(&bm, &y)) / (2.0 * eps as f64));

            let mut bp = bank.clone(); bp.readers[0].w_v[i] += eps;
            let mut bm = bank.clone(); bm.readers[0].w_v[i] -= eps;
            check("reader.w_v", rg.w_v[i], (eval(&bp, &y) - eval(&bm, &y)) / (2.0 * eps as f64));

            let mut bp = bank.clone(); bp.readers[0].w_o[i] += eps;
            let mut bm = bank.clone(); bm.readers[0].w_o[i] -= eps;
            check("reader.w_o", rg.w_o[i], (eval(&bp, &y) - eval(&bm, &y)) / (2.0 * eps as f64));
        }
        for i in [0usize, 3, 11] {
            let mut bp = bank.clone(); bp.readers[0].ln_y_w[i] += eps;
            let mut bm = bank.clone(); bm.readers[0].ln_y_w[i] -= eps;
            check("reader.ln_y_w", rg.ln_y_w[i], (eval(&bp, &y) - eval(&bm, &y)) / (2.0 * eps as f64));

            let mut bp = bank.clone(); bp.readers[0].ln_m_w[i] += eps;
            let mut bm = bank.clone(); bm.readers[0].ln_m_w[i] -= eps;
            check("reader.ln_m_w", rg.ln_m_w[i], (eval(&bp, &y) - eval(&bm, &y)) / (2.0 * eps as f64));

            let mut yp = y.clone(); yp[i] += eps;
            let mut ym = y.clone(); ym[i] -= eps;
            check("reader.d_y_in", dy_in[i], (eval(&bank, &yp) - eval(&bank, &ym)) / (2.0 * eps as f64));
        }

        // Compressor queries + w_q/w_k/w_v/w_o + ln_w
        for i in [0usize, 4, 15] {
            let mut bp = bank.clone(); bp.compressor.queries[i] += eps;
            let mut bm = bank.clone(); bm.compressor.queries[i] -= eps;
            check("comp.queries", cg.queries[i], (eval(&bp, &y) - eval(&bm, &y)) / (2.0 * eps as f64));

            let mut bp = bank.clone(); bp.compressor.w_q[i] += eps;
            let mut bm = bank.clone(); bm.compressor.w_q[i] -= eps;
            check("comp.w_q", cg.w_q[i], (eval(&bp, &y) - eval(&bm, &y)) / (2.0 * eps as f64));

            let mut bp = bank.clone(); bp.compressor.w_k[i] += eps;
            let mut bm = bank.clone(); bm.compressor.w_k[i] -= eps;
            check("comp.w_k", cg.w_k[i], (eval(&bp, &y) - eval(&bm, &y)) / (2.0 * eps as f64));

            let mut bp = bank.clone(); bp.compressor.w_v[i] += eps;
            let mut bm = bank.clone(); bm.compressor.w_v[i] -= eps;
            check("comp.w_v", cg.w_v[i], (eval(&bp, &y) - eval(&bm, &y)) / (2.0 * eps as f64));

            let mut bp = bank.clone(); bp.compressor.w_o[i] += eps;
            let mut bm = bank.clone(); bm.compressor.w_o[i] -= eps;
            check("comp.w_o", cg.w_o[i], (eval(&bp, &y) - eval(&bm, &y)) / (2.0 * eps as f64));
        }
        for i in [0usize, 5] {
            let mut bp = bank.clone(); bp.compressor.ln_w[i] += eps;
            let mut bm = bank.clone(); bm.compressor.ln_w[i] -= eps;
            check("comp.ln_w", cg.ln_w[i], (eval(&bp, &y) - eval(&bm, &y)) / (2.0 * eps as f64));
        }
    }
}
