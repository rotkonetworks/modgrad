//! Dense gated cross-attention block (Flamingo "GATED XATTN-DENSE"), CPU f32.
//!
//! A decoder residual stream `y [rows, dec_dim]` reads a set of context states
//! `x [n_ctx, ctx_dim]` (for example one encoder layer's tokens):
//!
//! ```text
//!   q   = W_Q · LN_y(y)                       (n_heads × head_dim)
//!   k,v = W_K · LN_x(x), W_V · LN_x(x)        (n_kv_heads × head_dim, cacheable per x)
//!   a   = softmax(q·kᵀ / √head_dim) · v       per head, no mask, no positions
//!   y   = y + tanh(α_attn) · W_O · a
//!   y   = y + tanh(α_ffn)  · fc2(relu(fc1(LN_ffn(y)))²)
//! ```
//!
//! LayerNorms are affine (weight + bias), biased variance, `eps` inside the sqrt.
//! All projections are bias-free and stored `[out, in]` (PyTorch `nn.Linear`
//! layout). Heads are grouped (`n_kv_heads` divides `n_heads`; head `h` reads kv
//! head `h / (n_heads / n_kv_heads)`, i.e. `repeat_interleave`).
//!
//! Every row attends to every context state: there is no causal or padding mask,
//! so rows are independent and the block can be applied to any subset of rows
//! (prefill or a single decode step) with identical results.
//!
//! This is the host reference path: plain f32, deterministic, no device calls.
//! [`DenseXAttnStack::load_safetensors`] loads `N` blocks stored as
//! `{i}.W_Q.weight, {i}.alpha_attn, …, {i}.ffn.fc1.weight` with exact shape and
//! dtype checks.

use std::path::Path;

use rayon::prelude::*;

/// Shape of one dense gated cross-attention block.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DenseXAttnConfig {
    /// Residual width of the stream being updated.
    pub dec_dim: usize,
    /// Width of the context states attended to.
    pub ctx_dim: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    /// FFN hidden width.
    pub ffn_hidden: usize,
    /// LayerNorm epsilon.
    pub ln_eps: f32,
}

impl DenseXAttnConfig {
    /// `head_dim = dec_dim / n_heads`, `ffn_hidden = 2 · dec_dim`, `ln_eps = 1e-5`
    /// (PyTorch `nn.LayerNorm` default).
    pub fn new(dec_dim: usize, ctx_dim: usize, n_heads: usize, n_kv_heads: usize) -> Self {
        Self { dec_dim, ctx_dim, n_heads, n_kv_heads, head_dim: dec_dim / n_heads.max(1), ffn_hidden: 2 * dec_dim, ln_eps: 1e-5 }
    }

    pub fn q_dim(&self) -> usize { self.n_heads * self.head_dim }
    pub fn kv_dim(&self) -> usize { self.n_kv_heads * self.head_dim }

    pub fn validate(&self) -> Result<(), String> {
        let c = self;
        if c.dec_dim == 0 || c.ctx_dim == 0 || c.n_heads == 0 || c.n_kv_heads == 0 || c.head_dim == 0 || c.ffn_hidden == 0 {
            return Err(format!("DenseXAttnConfig: zero dimension in {c:?}"));
        }
        if c.n_heads % c.n_kv_heads != 0 {
            return Err(format!("DenseXAttnConfig: n_heads {} not divisible by n_kv_heads {}", c.n_heads, c.n_kv_heads));
        }
        if !(c.ln_eps > 0.0 && c.ln_eps.is_finite()) {
            return Err(format!("DenseXAttnConfig: bad ln_eps {}", c.ln_eps));
        }
        Ok(())
    }

    /// `(name, shape)` of every tensor of one block, in a fixed order.
    pub fn tensor_shapes(&self) -> [(&'static str, Vec<usize>); 14] {
        let (d, e, q, kv, h) = (self.dec_dim, self.ctx_dim, self.q_dim(), self.kv_dim(), self.ffn_hidden);
        [
            ("W_Q.weight", vec![q, d]),
            ("W_K.weight", vec![kv, e]),
            ("W_V.weight", vec![kv, e]),
            ("W_O.weight", vec![d, q]),
            ("alpha_attn", vec![1]),
            ("alpha_ffn", vec![1]),
            ("norm_y.weight", vec![d]),
            ("norm_y.bias", vec![d]),
            ("norm_x.weight", vec![e]),
            ("norm_x.bias", vec![e]),
            ("norm_ffn.weight", vec![d]),
            ("norm_ffn.bias", vec![d]),
            ("ffn.fc1.weight", vec![h, d]),
            ("ffn.fc2.weight", vec![d, h]),
        ]
    }

    pub fn param_count(&self) -> usize {
        self.tensor_shapes().iter().map(|(_, s)| s.iter().product::<usize>()).sum()
    }
}

/// One block's parameters. Matrices are `[out, in]` row-major.
#[derive(Clone)]
pub struct DenseXAttn {
    pub cfg: DenseXAttnConfig,
    pub w_q: Vec<f32>,
    pub w_k: Vec<f32>,
    pub w_v: Vec<f32>,
    pub w_o: Vec<f32>,
    pub alpha_attn: f32,
    pub alpha_ffn: f32,
    pub norm_y: (Vec<f32>, Vec<f32>),
    pub norm_x: (Vec<f32>, Vec<f32>),
    pub norm_ffn: (Vec<f32>, Vec<f32>),
    pub fc1: Vec<f32>,
    pub fc2: Vec<f32>,
}

/// Projected context for one block: `k, v [n_ctx, kv_dim]`. Depends only on the
/// context states, so it can be computed once and reused for every row and step.
#[derive(Clone)]
pub struct EncodedKv {
    pub n_ctx: usize,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
}

/// Pre-gate branch outputs of one forward, `[rows, dec_dim]` each (diagnostics).
pub struct DenseXAttnBranches {
    /// `W_O · attention`, before `tanh(α_attn)`.
    pub attn: Vec<f32>,
    /// `fc2(relu(fc1(LN_ffn(y)))²)`, before `tanh(α_ffn)`.
    pub ffn: Vec<f32>,
}

impl DenseXAttn {
    /// Build from a tensor source. `get(name)` returns `(shape, data)` for names
    /// as in [`DenseXAttnConfig::tensor_shapes`]; every shape is checked exactly.
    pub fn from_tensors(
        cfg: DenseXAttnConfig,
        mut get: impl FnMut(&str) -> Result<(Vec<usize>, Vec<f32>), String>,
    ) -> Result<Self, String> {
        cfg.validate()?;
        let shapes = cfg.tensor_shapes();
        let mut t: Vec<Vec<f32>> = Vec::with_capacity(shapes.len());
        for (name, want) in shapes.iter() {
            let (shape, data) = get(name)?;
            if &shape != want {
                return Err(format!("{name}: shape {shape:?}, expected {want:?}"));
            }
            if data.len() != want.iter().product::<usize>() {
                return Err(format!("{name}: {} values for shape {want:?}", data.len()));
            }
            if let Some(i) = data.iter().position(|x| !x.is_finite()) {
                return Err(format!("{name}: non-finite value at {i}"));
            }
            t.push(data);
        }
        let mut it = t.into_iter();
        let mut n = || it.next().unwrap();
        Ok(Self {
            cfg,
            w_q: n(),
            w_k: n(),
            w_v: n(),
            w_o: n(),
            alpha_attn: n()[0],
            alpha_ffn: n()[0],
            norm_y: (n(), n()),
            norm_x: (n(), n()),
            norm_ffn: (n(), n()),
            fc1: n(),
            fc2: n(),
        })
    }

    /// `ctx [n_ctx, ctx_dim]` → `LN_x`, then `K, V`.
    pub fn encode_kv(&self, ctx: &[f32], n_ctx: usize) -> EncodedKv {
        let c = &self.cfg;
        assert!(n_ctx > 0, "encode_kv: empty context");
        assert_eq!(ctx.len(), n_ctx * c.ctx_dim, "encode_kv: ctx len");
        let mut xn = ctx.to_vec();
        layer_norm(&mut xn, &self.norm_x.0, &self.norm_x.1, c.ln_eps, c.ctx_dim);
        let mut k = vec![0.0; n_ctx * c.kv_dim()];
        let mut v = vec![0.0; n_ctx * c.kv_dim()];
        matmul_nt(&xn, &self.w_k, &mut k, n_ctx, c.ctx_dim, c.kv_dim());
        matmul_nt(&xn, &self.w_v, &mut v, n_ctx, c.ctx_dim, c.kv_dim());
        EncodedKv { n_ctx, k, v }
    }

    /// In-place `y [rows, dec_dim]` update.
    pub fn forward(&self, y: &mut [f32], rows: usize, kv: &EncodedKv) {
        self.forward_impl(y, rows, kv, false);
    }

    /// As [`forward`](Self::forward), also returning the pre-gate branch outputs.
    pub fn forward_with_branches(&self, y: &mut [f32], rows: usize, kv: &EncodedKv) -> DenseXAttnBranches {
        self.forward_impl(y, rows, kv, true).expect("branches requested")
    }

    fn forward_impl(&self, y: &mut [f32], rows: usize, kv: &EncodedKv, keep: bool) -> Option<DenseXAttnBranches> {
        let c = &self.cfg;
        let (d, qd, kvd, hd) = (c.dec_dim, c.q_dim(), c.kv_dim(), c.head_dim);
        assert_eq!(y.len(), rows * d, "forward: y len");
        assert_eq!(kv.k.len(), kv.n_ctx * kvd, "forward: k len");
        assert_eq!(kv.v.len(), kv.n_ctx * kvd, "forward: v len");
        if rows == 0 {
            return keep.then(|| DenseXAttnBranches { attn: vec![], ffn: vec![] });
        }

        // q = W_Q · LN_y(y)
        let mut yn = y.to_vec();
        layer_norm(&mut yn, &self.norm_y.0, &self.norm_y.1, c.ln_eps, d);
        let mut q = vec![0.0; rows * qd];
        matmul_nt(&yn, &self.w_q, &mut q, rows, d, qd);

        // Per-row, per-head softmax attention over all n_ctx states.
        let n_rep = c.n_heads / c.n_kv_heads;
        let scale = 1.0 / (hd as f32).sqrt();
        let n_ctx = kv.n_ctx;
        let mut att = vec![0.0f32; rows * qd];
        att.par_chunks_mut(qd).zip(q.par_chunks(qd)).for_each(|(out, qr)| {
            let mut s = vec![0.0f32; n_ctx];
            for h in 0..c.n_heads {
                let qh = &qr[h * hd..(h + 1) * hd];
                let kvh = h / n_rep;
                let mut mx = f32::NEG_INFINITY;
                for (j, sj) in s.iter_mut().enumerate() {
                    let kj = &kv.k[j * kvd + kvh * hd..j * kvd + (kvh + 1) * hd];
                    *sj = qh.iter().zip(kj).map(|(a, b)| a * b).sum::<f32>() * scale;
                    mx = mx.max(*sj);
                }
                let mut z = 0.0f32;
                for sj in s.iter_mut() {
                    *sj = (*sj - mx).exp();
                    z += *sj;
                }
                let oh = &mut out[h * hd..(h + 1) * hd];
                oh.fill(0.0);
                for (j, &p) in s.iter().enumerate() {
                    let vj = &kv.v[j * kvd + kvh * hd..j * kvd + (kvh + 1) * hd];
                    for (o, &vv) in oh.iter_mut().zip(vj) {
                        *o += p * vv;
                    }
                }
                let inv = 1.0 / z;
                oh.iter_mut().for_each(|o| *o *= inv);
            }
        });

        // y += tanh(α_attn) · W_O · att
        let mut a_out = vec![0.0; rows * d];
        matmul_nt(&att, &self.w_o, &mut a_out, rows, qd, d);
        let ga = self.alpha_attn.tanh();
        y.iter_mut().zip(&a_out).for_each(|(yy, a)| *yy += ga * a);

        // y += tanh(α_ffn) · fc2(relu(fc1(LN_ffn(y)))²)
        let mut yn = y.to_vec();
        layer_norm(&mut yn, &self.norm_ffn.0, &self.norm_ffn.1, c.ln_eps, d);
        let mut hid = vec![0.0; rows * c.ffn_hidden];
        matmul_nt(&yn, &self.fc1, &mut hid, rows, d, c.ffn_hidden);
        hid.iter_mut().for_each(|x| {
            let r = x.max(0.0);
            *x = r * r;
        });
        let mut f_out = vec![0.0; rows * d];
        matmul_nt(&hid, &self.fc2, &mut f_out, rows, c.ffn_hidden, d);
        let gf = self.alpha_ffn.tanh();
        y.iter_mut().zip(&f_out).for_each(|(yy, f)| *yy += gf * f);

        keep.then(|| DenseXAttnBranches { attn: a_out, ffn: f_out })
    }
}

/// `N` blocks loaded from one safetensors file with `{i}.`-prefixed names.
pub struct DenseXAttnStack {
    pub blocks: Vec<DenseXAttn>,
}

impl DenseXAttnStack {
    /// Load exactly `n_blocks` blocks of shape `cfg`. The file must hold f32
    /// tensors named `{i}.<name>` for `i < n_blocks` and nothing else.
    pub fn load_safetensors(path: impl AsRef<Path>, cfg: DenseXAttnConfig, n_blocks: usize) -> Result<Self, String> {
        use safetensors::{Dtype, SafeTensors};
        let path = path.as_ref();
        let file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        // SAFETY: read-only map of a file we do not modify while it is mapped.
        let mmap = unsafe { memmap2::Mmap::map(&file) }.map_err(|e| format!("mmap {}: {e}", path.display()))?;
        let st = SafeTensors::deserialize(&mmap).map_err(|e| format!("safetensors {}: {e}", path.display()))?;
        let want = n_blocks * cfg.tensor_shapes().len();
        if st.len() != want {
            return Err(format!("{}: {} tensors, expected {want} ({n_blocks} blocks x 14)", path.display(), st.len()));
        }
        let mut blocks = Vec::with_capacity(n_blocks);
        for i in 0..n_blocks {
            blocks.push(DenseXAttn::from_tensors(cfg, |name| {
                let key = format!("{i}.{name}");
                let t = st.tensor(&key).map_err(|e| format!("{key}: {e}"))?;
                if t.dtype() != Dtype::F32 {
                    return Err(format!("{key}: dtype {:?}, expected F32", t.dtype()));
                }
                let data = t.data().chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
                Ok((t.shape().to_vec(), data))
            })?);
        }
        Ok(Self { blocks })
    }
}

/// Row-wise affine LayerNorm over `width`, biased variance, f64 accumulation.
pub fn layer_norm(x: &mut [f32], w: &[f32], b: &[f32], eps: f32, width: usize) {
    assert!(width > 0 && x.len() % width == 0 && w.len() == width && b.len() == width, "layer_norm: shapes");
    x.par_chunks_mut(width).for_each(|r| {
        let mean = r.iter().map(|&v| v as f64).sum::<f64>() / width as f64;
        let var = r.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / width as f64;
        let inv = 1.0 / (var + eps as f64).sqrt();
        for ((v, &g), &bb) in r.iter_mut().zip(w).zip(b) {
            *v = ((*v as f64 - mean) * inv) as f32 * g + bb;
        }
    });
}

/// `y[m×n] = x[m×k] · wᵀ` with `w [n×k]` row-major; parallel over column chunks.
fn matmul_nt(x: &[f32], w: &[f32], y: &mut [f32], m: usize, k: usize, n: usize) {
    assert!(x.len() == m * k && w.len() == n * k && y.len() == m * n, "matmul_nt: shapes");
    const CHUNK: usize = 256;
    struct P(*mut f32);
    unsafe impl Send for P {}
    unsafe impl Sync for P {}
    let yp = P(y.as_mut_ptr());
    (0..n.div_ceil(CHUNK)).into_par_iter().for_each(|c| {
        let j0 = c * CHUNK;
        let nj = CHUNK.min(n - j0);
        let yp = &yp;
        // SAFETY: each task writes the disjoint column range j0..j0+nj of y.
        unsafe {
            matrixmultiply::sgemm(
                m, k, nj, 1.0,
                x.as_ptr(), k as isize, 1,
                w.as_ptr().add(j0 * k), 1, k as isize,
                0.0,
                yp.0.add(j0), n as isize, 1,
            );
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny(n_heads: usize, n_kv: usize) -> DenseXAttn {
        let cfg = DenseXAttnConfig { dec_dim: 8, ctx_dim: 6, n_heads, n_kv_heads: n_kv, head_dim: 8 / n_heads, ffn_hidden: 16, ln_eps: 1e-5 };
        let mut s = 1u64;
        let mut rnd = move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) as f32 / (1u64 << 31) as f32) - 0.5
        };
        DenseXAttn::from_tensors(cfg, |name| {
            let shape = cfg.tensor_shapes().into_iter().find(|(n, _)| *n == name).unwrap().1;
            let n: usize = shape.iter().product();
            Ok((shape, (0..n).map(|_| rnd()).collect()))
        })
        .unwrap()
    }

    /// Naive scalar re-statement of the block (independent of matmul_nt / layout).
    fn naive(b: &DenseXAttn, y: &[f32], rows: usize, x: &[f32], n_ctx: usize) -> Vec<f32> {
        let c = b.cfg;
        let lin = |inp: &[f32], w: &[f32], i: usize, o: usize| -> Vec<f32> {
            (0..o).map(|r| (0..i).map(|j| w[r * i + j] * inp[j]).sum()).collect()
        };
        let ln = |v: &[f32], g: &[f32], bb: &[f32]| -> Vec<f32> {
            let n = v.len() as f32;
            let m = v.iter().sum::<f32>() / n;
            let var = v.iter().map(|a| (a - m) * (a - m)).sum::<f32>() / n;
            v.iter().zip(g).zip(bb).map(|((a, g), bb)| (a - m) / (var + c.ln_eps).sqrt() * g + bb).collect()
        };
        let ks: Vec<Vec<f32>> = (0..n_ctx).map(|j| lin(&ln(&x[j * c.ctx_dim..(j + 1) * c.ctx_dim], &b.norm_x.0, &b.norm_x.1), &b.w_k, c.ctx_dim, c.kv_dim())).collect();
        let vs: Vec<Vec<f32>> = (0..n_ctx).map(|j| lin(&ln(&x[j * c.ctx_dim..(j + 1) * c.ctx_dim], &b.norm_x.0, &b.norm_x.1), &b.w_v, c.ctx_dim, c.kv_dim())).collect();
        let mut out = Vec::new();
        for r in 0..rows {
            let mut yr = y[r * c.dec_dim..(r + 1) * c.dec_dim].to_vec();
            let q = lin(&ln(&yr, &b.norm_y.0, &b.norm_y.1), &b.w_q, c.dec_dim, c.q_dim());
            let mut a = vec![0.0; c.q_dim()];
            for h in 0..c.n_heads {
                let g = h / (c.n_heads / c.n_kv_heads);
                let sc: Vec<f32> = (0..n_ctx).map(|j| (0..c.head_dim).map(|t| q[h * c.head_dim + t] * ks[j][g * c.head_dim + t]).sum::<f32>() / (c.head_dim as f32).sqrt()).collect();
                let m = sc.iter().cloned().fold(f32::MIN, f32::max);
                let z: f32 = sc.iter().map(|s| (s - m).exp()).sum();
                for j in 0..n_ctx {
                    for t in 0..c.head_dim {
                        a[h * c.head_dim + t] += (sc[j] - m).exp() / z * vs[j][g * c.head_dim + t];
                    }
                }
            }
            let o = lin(&a, &b.w_o, c.q_dim(), c.dec_dim);
            yr.iter_mut().zip(&o).for_each(|(v, o)| *v += b.alpha_attn.tanh() * o);
            let hid: Vec<f32> = lin(&ln(&yr, &b.norm_ffn.0, &b.norm_ffn.1), &b.fc1, c.dec_dim, c.ffn_hidden).into_iter().map(|v| v.max(0.0).powi(2)).collect();
            let f = lin(&hid, &b.fc2, c.ffn_hidden, c.dec_dim);
            yr.iter_mut().zip(&f).for_each(|(v, f)| *v += b.alpha_ffn.tanh() * f);
            out.extend(yr);
        }
        out
    }

    #[test]
    fn matches_naive_mha_and_gqa() {
        for (nh, nkv) in [(2, 2), (4, 2), (4, 1)] {
            let b = tiny(nh, nkv);
            let (rows, n_ctx) = (3, 5);
            let y: Vec<f32> = (0..rows * 8).map(|i| ((i * 7 % 11) as f32 - 5.0) * 0.3).collect();
            let x: Vec<f32> = (0..n_ctx * 6).map(|i| ((i * 5 % 13) as f32 - 6.0) * 0.2).collect();
            let want = naive(&b, &y, rows, &x, n_ctx);
            let mut got = y.clone();
            b.forward(&mut got, rows, &b.encode_kv(&x, n_ctx));
            for (g, w) in got.iter().zip(&want) {
                assert!((g - w).abs() <= 1e-5 * (1.0 + w.abs()), "heads {nh}/{nkv}: {g} vs {w}");
            }
        }
    }

    #[test]
    fn rows_are_independent() {
        let b = tiny(2, 2);
        let x: Vec<f32> = (0..4 * 6).map(|i| (i as f32 * 0.37).sin()).collect();
        let kv = b.encode_kv(&x, 4);
        let y: Vec<f32> = (0..3 * 8).map(|i| (i as f32 * 0.11).cos()).collect();
        let mut all = y.clone();
        b.forward(&mut all, 3, &kv);
        for r in 0..3 {
            let mut one = y[r * 8..(r + 1) * 8].to_vec();
            b.forward(&mut one, 1, &kv);
            for (a, b) in one.iter().zip(&all[r * 8..(r + 1) * 8]) {
                assert!((a - b).abs() <= 1e-6 * (1.0 + b.abs()), "{a} vs {b}");
            }
        }
    }

    #[test]
    fn rejects_bad_shape() {
        let cfg = DenseXAttnConfig::new(8, 6, 2, 2);
        let r = DenseXAttn::from_tensors(cfg, |name| {
            let mut s = cfg.tensor_shapes().into_iter().find(|(n, _)| *n == name).unwrap().1;
            if name == "W_K.weight" { s = vec![8, 7]; }
            let n = s.iter().product();
            Ok((s, vec![0.0; n]))
        });
        match r {
            Err(e) => assert!(e.contains("W_K.weight"), "{e}"),
            Ok(_) => panic!("bad shape accepted"),
        }
    }
}
