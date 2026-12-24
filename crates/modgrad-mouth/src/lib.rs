//! Frozen-LM "mouth": a silent expert encoder talks through a frozen
//! decoder (SmolLM3-3B) via gated cross-attention, in the Queen /
//! Flamingo pattern (arXiv 2610.03695).
//!
//! ```text
//!   for decoder layer l = 0..L:
//!       if a bridge block b sits before l:
//!           y += tanh(α_b) · XAttn_b(q = y, kv = encoder_states[enc_layer(b)])
//!       y = FrozenBlock_l(y)
//! ```
//!
//! * The cross-attention is the existing, gradchecked BLT decoder-direction
//!   [`CrossAttention`] (pre-RMSNorm on both sides, multi-head Q/K/V/O, no
//!   positions). Every LM row attends to *all* encoder states: we give it
//!   `n_enc` "patches" whose boundaries put every token in the last patch.
//! * The gate is a scalar `α` per block, initialised to 0, so at init the
//!   frozen LM is bit-identical (`y + 0·out == y`). O-proj is random-init
//!   (original Flamingo), so `∂L/∂α ≠ 0` at α = 0 and the gate opens by
//!   gradient. (Queen instead uses α = 1 with zero-init O-proj.)
//! * The decoder runs on the host (`modgrad_transformer::seq`, CPU f32);
//!   the bridge runs on the GPU when `--features rocm` is enabled (BLT
//!   resident cross-attn) or in pure CPU f32 otherwise.
//! * Backward reaches bridge params through the frozen layers above them
//!   using input gradients only.
//!
//! Pairing (`Bridge::pairs`) is configurable; [`queen_pairs`] gives Queen's
//! "block i before decoder layer 2i, reading encoder layer i".

pub mod facet;

#[cfg(feature = "rocm")]
use modgrad_blt::cross_attn::{
    cross_attn_decoder_backward, CrossAttention, CrossAttnBwdCache, CrossAttnConfig,
    CrossAttnDirection, CrossAttnGrads, CrossAttnScratch,
};
#[cfg(feature = "rocm")]
use modgrad_compute::backend::GpuVec;
use modgrad_compute::neuron::{Linear, SimpleRng};
#[cfg(feature = "rocm")]
use modgrad_device::backend::HipBatch;
use modgrad_transformer::model::GptModel;
use modgrad_transformer::optim::adamw::AdamW;
use modgrad_transformer::seq::{cross_entropy_rows, BlockSaved, Segment};

pub type Err = Box<dyn std::error::Error>;

#[cfg(feature = "rocm")]
fn e<E: std::fmt::Debug>(x: E) -> Err { format!("{x:?}").into() }

// ─── Gated cross-attention block ────────────────────────────

/// Shape of one gated cross-attention block.
#[derive(Debug, Clone, Copy)]
pub struct GatedXAttnConfig {
    /// LM residual width (SmolLM3: 2048).
    pub lm_dim: usize,
    /// Encoder state width.
    pub enc_dim: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub norm_eps: f32,
}

impl GatedXAttnConfig {
    #[cfg(feature = "rocm")]
    fn blt(&self) -> CrossAttnConfig {
        CrossAttnConfig {
            byte_dim: self.lm_dim,
            patch_dim: self.enc_dim,
            num_heads: self.num_heads,
            head_dim: self.head_dim,
            norm_eps: self.norm_eps,
            direction: CrossAttnDirection::Decoder,
        }
    }
    /// Trainable parameters per block (Q/K/V/O weights + biases + α).
    pub fn param_count(&self) -> usize {
        let a = self.num_heads * self.head_dim;
        (a * self.lm_dim + a) + 2 * (a * self.enc_dim + a) + (self.lm_dim * a + self.lm_dim) + 1
    }
}

/// `y ← y + tanh(α) · CrossAttention(y, enc)`.
pub struct GatedXAttn {
    pub cfg: GatedXAttnConfig,
    #[cfg(feature = "rocm")]
    pub attn: CrossAttention,
    pub alpha: f32,
    /// Host master copies of Q/K/V/O (the optimizer updates these, then syncs).
    pub host: [Linear; 4],
    #[cfg(feature = "rocm")]
    grads: CrossAttnGrads,
    #[cfg(not(feature = "rocm"))]
    cpu_grads: [(Vec<f32>, Vec<f32>); 4],
    pub d_alpha: f32,
    /// Learning-rate multiplier for α (a lone scalar gate moves slowly at the
    /// projection LR; Flamingo-style setups often give it a larger step).
    pub alpha_lr_mult: f32,
    opt: Option<[AdamW; 9]>,
}

/// What [`GatedXAttn::backward`] needs from one forward call.
#[cfg(feature = "rocm")]
pub struct XAttnSaved {
    cache: CrossAttnBwdCache,
    out: Vec<f32>,
    y_in: GpuVec,
    enc: GpuVec,
    n_enc: usize,
    rows: usize,
}

/// What [`GatedXAttn::backward`] needs from one forward call (pure CPU).
#[cfg(not(feature = "rocm"))]
pub struct XAttnSaved {
    out: Vec<f32>,
    y_norm: Vec<f32>,
    y_inv: Vec<f32>,
    enc_norm: Vec<f32>,
    enc_inv: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    probs: Vec<f32>, // [num_heads * rows * n_enc]
    ctx: Vec<f32>,   // [rows * inner]
    n_enc: usize,
    rows: usize,
}

#[cfg(feature = "rocm")]
fn boundaries(n_enc: usize, rows: usize) -> Vec<usize> {
    // n_enc empty-but-last patches: every row's owning patch is the last
    // one, so it attends to all n_enc encoder states.
    let mut b = vec![0usize; n_enc];
    b.push(rows);
    b
}

#[cfg(not(feature = "rocm"))]
fn rms_norm_rows(x: &[f32], rows: usize, dim: usize, eps: f32) -> (Vec<f32>, Vec<f32>) {
    let mut out = vec![0.0f32; rows * dim];
    let mut inv = vec![0.0f32; rows];
    let inv_d = 1.0f32 / dim as f32;
    for r in 0..rows {
        let row = &x[r * dim..(r + 1) * dim];
        let ms: f32 = row.iter().map(|&v| v * v).sum::<f32>() * inv_d;
        let s = 1.0f32 / (ms + eps).sqrt();
        inv[r] = s;
        let o = &mut out[r * dim..(r + 1) * dim];
        for (dst, &src) in o.iter_mut().zip(row) {
            *dst = src * s;
        }
    }
    (out, inv)
}

#[cfg(not(feature = "rocm"))]
fn rms_norm_bwd_add(dx: &mut [f32], dy: &[f32], y_norm: &[f32], inv: &[f32], rows: usize, dim: usize) {
    let inv_d = 1.0f32 / dim as f32;
    for r in 0..rows {
        let off = r * dim;
        let s = inv[r];
        let mut dot = 0.0f32;
        for j in 0..dim {
            dot += dy[off + j] * y_norm[off + j];
        }
        dot *= inv_d;
        for j in 0..dim {
            dx[off + j] += s * (dy[off + j] - y_norm[off + j] * dot);
        }
    }
}

#[cfg(not(feature = "rocm"))]
fn linear_fwd(l: &Linear, x: &[f32], rows: usize) -> Vec<f32> {
    let (inp, out_d) = (l.in_dim, l.out_dim);
    let mut y = vec![0.0f32; rows * out_d];
    for r in 0..rows {
        let xr = &x[r * inp..(r + 1) * inp];
        let yr = &mut y[r * out_d..(r + 1) * out_d];
        for o in 0..out_d {
            let wr = &l.weight[o * inp..(o + 1) * inp];
            let mut acc = l.bias[o];
            for i in 0..inp {
                acc += xr[i] * wr[i];
            }
            yr[o] = acc;
        }
    }
    y
}

#[cfg(not(feature = "rocm"))]
fn linear_bwd(l: &Linear, x: &[f32], dy: &[f32], rows: usize, dx: &mut [f32], gw: &mut [f32], gb: &mut [f32]) {
    let (inp, out_d) = (l.in_dim, l.out_dim);
    for r in 0..rows {
        let xr = &x[r * inp..(r + 1) * inp];
        let dyr = &dy[r * out_d..(r + 1) * out_d];
        let dxr = &mut dx[r * inp..(r + 1) * inp];
        for o in 0..out_d {
            let g = dyr[o];
            gb[o] += g;
            let wr = &l.weight[o * inp..(o + 1) * inp];
            let gwr = &mut gw[o * inp..(o + 1) * inp];
            for i in 0..inp {
                gwr[i] += g * xr[i];
                dxr[i] += g * wr[i];
            }
        }
    }
}

impl GatedXAttn {
    pub fn new(cfg: GatedXAttnConfig, seed: u64, alpha_init: f32) -> Result<Self, Err> {
        let inner = cfg.num_heads * cfg.head_dim;
        let mut rng = SimpleRng::new(seed ^ 0x9e37_79b9_7f4a_7c15);
        let mk = |rng: &mut SimpleRng, i: usize, o: usize, scale: f32| Linear {
            weight: (0..o * i).map(|_| rng.next_normal() * scale).collect(),
            bias: vec![0.0; o],
            in_dim: i,
            out_dim: o,
        };
        // Fan-in scaled init; O-proj scaled down so tanh(α)·out starts small
        // relative to the LM residual once α moves off zero.
        let q = mk(&mut rng, cfg.lm_dim, inner, (1.0 / cfg.lm_dim as f32).sqrt());
        let k = mk(&mut rng, cfg.enc_dim, inner, (1.0 / cfg.enc_dim as f32).sqrt());
        let v = mk(&mut rng, cfg.enc_dim, inner, (1.0 / cfg.enc_dim as f32).sqrt());
        let o = mk(&mut rng, inner, cfg.lm_dim, (1.0 / inner as f32).sqrt());
        #[cfg(feature = "rocm")]
        {
            let bc = cfg.blt();
            let mut attn = CrossAttention::new(&bc, seed).map_err(e)?;
            attn.q_proj.sync_weights_from(&q).map_err(e)?;
            attn.k_proj.sync_weights_from(&k).map_err(e)?;
            attn.v_proj.sync_weights_from(&v).map_err(e)?;
            attn.o_proj.sync_weights_from(&o).map_err(e)?;
            Ok(Self {
                cfg,
                attn,
                alpha: alpha_init,
                host: [q, k, v, o],
                grads: CrossAttnGrads::new(&bc).map_err(e)?,
                d_alpha: 0.0,
                alpha_lr_mult: 1.0,
                opt: None,
            })
        }
        #[cfg(not(feature = "rocm"))]
        {
            let cpu_grads = [
                (vec![0.0f32; q.weight.len()], vec![0.0f32; q.bias.len()]),
                (vec![0.0f32; k.weight.len()], vec![0.0f32; k.bias.len()]),
                (vec![0.0f32; v.weight.len()], vec![0.0f32; v.bias.len()]),
                (vec![0.0f32; o.weight.len()], vec![0.0f32; o.bias.len()]),
            ];
            Ok(Self {
                cfg,
                alpha: alpha_init,
                host: [q, k, v, o],
                cpu_grads,
                d_alpha: 0.0,
                alpha_lr_mult: 1.0,
                opt: None,
            })
        }
    }

    /// Push host masters to the device copy (after editing `host` directly).
    pub fn sync(&mut self) -> Result<(), Err> {
        #[cfg(feature = "rocm")]
        {
            self.attn.q_proj.sync_weights_from(&self.host[0]).map_err(e)?;
            self.attn.k_proj.sync_weights_from(&self.host[1]).map_err(e)?;
            self.attn.v_proj.sync_weights_from(&self.host[2]).map_err(e)?;
            self.attn.o_proj.sync_weights_from(&self.host[3]).map_err(e)?;
        }
        Ok(())
    }

    /// Gated forward over one segment: `y` is `[rows × lm_dim]` (in place),
    /// `enc` is `[n_enc × enc_dim]`.
    pub fn forward(&self, y: &mut [f32], enc: &[f32], save: bool) -> Result<Option<XAttnSaved>, Err> {
        let (d, ed) = (self.cfg.lm_dim, self.cfg.enc_dim);
        let rows = y.len() / d;
        let n_enc = enc.len() / ed;
        #[cfg(feature = "rocm")]
        {
            let bc = self.cfg.blt();
            let batch = HipBatch::new();
            let mut y_in = GpuVec::try_hip(rows * d).map_err(e)?;
            y_in.copy_from(y);
            let mut enc_dev = GpuVec::try_hip(n_enc * ed).map_err(e)?;
            enc_dev.copy_from(enc);
            let mut out_dev = GpuVec::try_hip(rows * d).map_err(e)?;
            let mut scratch = CrossAttnScratch::new(&bc, n_enc, rows, n_enc).map_err(e)?;
            let mut cache = CrossAttnBwdCache::new(&bc, rows, n_enc).map_err(e)?;
            self.attn.forward_decoder_for_backward(&batch, &y_in, &enc_dev, &boundaries(n_enc, rows),
                &mut scratch, &mut cache, &mut out_dev).map_err(e)?;
            batch.flush().map_err(e)?;
            let mut out = vec![0.0f32; rows * d];
            out_dev.copy_to_host(&mut out);
            let g = self.alpha.tanh();
            for (yv, o) in y.iter_mut().zip(&out) { *yv += g * o; }
            Ok(save.then_some(XAttnSaved { cache, out, y_in, enc: enc_dev, n_enc, rows }))
        }
        #[cfg(not(feature = "rocm"))]
        {
            let (nh, hd) = (self.cfg.num_heads, self.cfg.head_dim);
            let inner = nh * hd;
            let scale = 1.0f32 / (hd as f32).sqrt();
            let (y_norm, y_inv) = rms_norm_rows(y, rows, d, self.cfg.norm_eps);
            let (enc_norm, enc_inv) = rms_norm_rows(enc, n_enc, ed, self.cfg.norm_eps);
            let q = linear_fwd(&self.host[0], &y_norm, rows);
            let k = linear_fwd(&self.host[1], &enc_norm, n_enc);
            let v = linear_fwd(&self.host[2], &enc_norm, n_enc);
            let mut probs = vec![0.0f32; nh * rows * n_enc];
            let mut ctx = vec![0.0f32; rows * inner];
            let mut scores = vec![0.0f32; n_enc];
            for h in 0..nh {
                let h_off = h * hd;
                for r in 0..rows {
                    let qr = &q[r * inner + h_off..r * inner + h_off + hd];
                    let mut mx = f32::NEG_INFINITY;
                    for ei in 0..n_enc {
                        let ke = &k[ei * inner + h_off..ei * inner + h_off + hd];
                        let mut dot = 0.0f32;
                        for kk in 0..hd {
                            dot += qr[kk] * ke[kk];
                        }
                        let s = dot * scale;
                        scores[ei] = s;
                        if s > mx { mx = s; }
                    }
                    let mut sum_exp = 0.0f32;
                    let pr = &mut probs[(h * rows + r) * n_enc..(h * rows + r + 1) * n_enc];
                    for ei in 0..n_enc {
                        let w = (scores[ei] - mx).exp();
                        pr[ei] = w;
                        sum_exp += w;
                    }
                    let inv_s = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
                    for w in pr.iter_mut() { *w *= inv_s; }
                    let cr = &mut ctx[r * inner + h_off..r * inner + h_off + hd];
                    for ei in 0..n_enc {
                        let w = pr[ei];
                        let ve = &v[ei * inner + h_off..ei * inner + h_off + hd];
                        for kk in 0..hd {
                            cr[kk] += w * ve[kk];
                        }
                    }
                }
            }
            let out = linear_fwd(&self.host[3], &ctx, rows);
            let g = self.alpha.tanh();
            for (yv, o) in y.iter_mut().zip(&out) { *yv += g * o; }
            Ok(save.then_some(XAttnSaved {
                out, y_norm, y_inv, enc_norm, enc_inv, q, k, v, probs, ctx, n_enc, rows,
            }))
        }
    }

    /// Backward of one gated forward. `dy` (`[rows × lm_dim]`) is the
    /// gradient w.r.t. the block output; on return it holds the gradient
    /// w.r.t. the block input. Param grads and `d_alpha` accumulate.
    /// `d_enc` (`[n_enc × enc_dim]`) accumulates the encoder-state gradient.
    pub fn backward(&mut self, dy: &mut [f32], s: &XAttnSaved, d_enc: Option<&mut [f32]>) -> Result<(), Err> {
        let (d, ed) = (self.cfg.lm_dim, self.cfg.enc_dim);
        let g = self.alpha.tanh();
        let dot: f64 = dy.iter().zip(&s.out).map(|(a, b)| (*a as f64) * (*b as f64)).sum();
        self.d_alpha += ((1.0 - g * g) as f64 * dot) as f32;
        if g == 0.0 {
            return Ok(()); // closed gate: nothing reaches Q/K/V/O or the input
        }
        let d_out: Vec<f32> = dy.iter().map(|v| g * v).collect();
        #[cfg(feature = "rocm")]
        {
            let bc = self.cfg.blt();
            let batch = HipBatch::new();
            let mut d_out_dev = GpuVec::try_hip(s.rows * d).map_err(e)?;
            d_out_dev.copy_from(&d_out);
            let mut dq_dev = GpuVec::try_hip(s.rows * d).map_err(e)?;
            dq_dev.copy_from(&vec![0.0f32; s.rows * d]);
            let mut denc_dev = GpuVec::try_hip(s.n_enc * ed).map_err(e)?;
            denc_dev.copy_from(&vec![0.0f32; s.n_enc * ed]);
            let mut scratch = CrossAttnScratch::new(&bc, s.n_enc, s.rows, s.n_enc).map_err(e)?;
            cross_attn_decoder_backward(&batch, &self.attn, &s.y_in, &s.enc, &boundaries(s.n_enc, s.rows),
                &s.cache, &d_out_dev, &mut self.grads, &mut dq_dev, &mut denc_dev, &mut scratch).map_err(e)?;
            batch.flush().map_err(e)?;
            let mut dq = vec![0.0f32; s.rows * d];
            dq_dev.copy_to_host(&mut dq);
            for (a, b) in dy.iter_mut().zip(&dq) { *a += b; }
            if let Some(de) = d_enc {
                let mut tmp = vec![0.0f32; s.n_enc * ed];
                denc_dev.copy_to_host(&mut tmp);
                for (a, b) in de.iter_mut().zip(&tmp) { *a += b; }
            }
            Ok(())
        }
        #[cfg(not(feature = "rocm"))]
        {
            let (nh, hd) = (self.cfg.num_heads, self.cfg.head_dim);
            let inner = nh * hd;
            let scale = 1.0f32 / (hd as f32).sqrt();
            let (rows, n_enc) = (s.rows, s.n_enc);
            let mut d_ctx = vec![0.0f32; rows * inner];
            {
                let (gw, gb) = &mut self.cpu_grads[3];
                linear_bwd(&self.host[3], &s.ctx, &d_out, rows, &mut d_ctx, gw, gb);
            }
            let mut d_q = vec![0.0f32; rows * inner];
            let mut d_k = vec![0.0f32; n_enc * inner];
            let mut d_v = vec![0.0f32; n_enc * inner];
            let mut dp = vec![0.0f32; n_enc];
            for h in 0..nh {
                let h_off = h * hd;
                for r in 0..rows {
                    let pr = &s.probs[(h * rows + r) * n_enc..(h * rows + r + 1) * n_enc];
                    let dcr = &d_ctx[r * inner + h_off..r * inner + h_off + hd];
                    let mut dot_p = 0.0f32;
                    for ei in 0..n_enc {
                        let w = pr[ei];
                        let ve = &s.v[ei * inner + h_off..ei * inner + h_off + hd];
                        let dve = &mut d_v[ei * inner + h_off..ei * inner + h_off + hd];
                        let mut acc = 0.0f32;
                        for kk in 0..hd {
                            acc += dcr[kk] * ve[kk];
                            dve[kk] += w * dcr[kk];
                        }
                        dp[ei] = acc;
                        dot_p += w * acc;
                    }
                    let qr = &s.q[r * inner + h_off..r * inner + h_off + hd];
                    for ei in 0..n_enc {
                        let ds = pr[ei] * (dp[ei] - dot_p) * scale;
                        let ke = &s.k[ei * inner + h_off..ei * inner + h_off + hd];
                        let dqr = &mut d_q[r * inner + h_off..r * inner + h_off + hd];
                        let dke = &mut d_k[ei * inner + h_off..ei * inner + h_off + hd];
                        for kk in 0..hd {
                            dqr[kk] += ds * ke[kk];
                            dke[kk] += ds * qr[kk];
                        }
                    }
                }
            }
            let mut d_y_norm = vec![0.0f32; rows * d];
            {
                let (gw, gb) = &mut self.cpu_grads[0];
                linear_bwd(&self.host[0], &s.y_norm, &d_q, rows, &mut d_y_norm, gw, gb);
            }
            rms_norm_bwd_add(dy, &d_y_norm, &s.y_norm, &s.y_inv, rows, d);

            let mut d_enc_norm = vec![0.0f32; n_enc * ed];
            {
                let (gw, gb) = &mut self.cpu_grads[1];
                linear_bwd(&self.host[1], &s.enc_norm, &d_k, n_enc, &mut d_enc_norm, gw, gb);
            }
            {
                let (gw, gb) = &mut self.cpu_grads[2];
                linear_bwd(&self.host[2], &s.enc_norm, &d_v, n_enc, &mut d_enc_norm, gw, gb);
            }
            if let Some(de) = d_enc {
                rms_norm_bwd_add(de, &d_enc_norm, &s.enc_norm, &s.enc_inv, n_enc, ed);
            }
            Ok(())
        }
    }

    pub fn zero_grads(&mut self) -> Result<(), Err> {
        self.d_alpha = 0.0;
        #[cfg(feature = "rocm")]
        {
            self.grads.zero_resident(&HipBatch::new()).map_err(e)
        }
        #[cfg(not(feature = "rocm"))]
        {
            for (gw, gb) in &mut self.cpu_grads {
                gw.fill(0.0);
                gb.fill(0.0);
            }
            Ok(())
        }
    }

    /// Download accumulated grads in the layout of `host`:
    /// `[(dW_q, db_q), (dW_k, db_k), (dW_v, db_v), (dW_o, db_o)]`.
    pub fn grads_host(&self) -> [(Vec<f32>, Vec<f32>); 4] {
        #[cfg(feature = "rocm")]
        {
            let dl = |gw: &GpuVec, gb: &GpuVec, l: &Linear| {
                let mut w = vec![0.0f32; l.weight.len()];
                let mut b = vec![0.0f32; l.bias.len()];
                gw.copy_to_host(&mut w);
                gb.copy_to_host(&mut b);
                (w, b)
            };
            let g = &self.grads;
            [
                dl(&g.dweight_q, &g.dbias_q, &self.host[0]),
                dl(&g.dweight_k, &g.dbias_k, &self.host[1]),
                dl(&g.dweight_v, &g.dbias_v, &self.host[2]),
                dl(&g.dweight_o, &g.dbias_o, &self.host[3]),
            ]
        }
        #[cfg(not(feature = "rocm"))]
        {
            self.cpu_grads.clone()
        }
    }

    /// AdamW step on all block params (grads scaled by `gscale`), then sync.
    pub fn adamw_step(&mut self, lr: f32, gscale: f32) -> Result<(), Err> {
        let grads = self.grads_host();
        if self.opt.is_none() {
            let mk = |n: usize| AdamW::new(n, lr).with_weight_decay(0.0);
            let h = &self.host;
            self.opt = Some([
                mk(h[0].weight.len()), mk(h[0].bias.len()), mk(h[1].weight.len()), mk(h[1].bias.len()),
                mk(h[2].weight.len()), mk(h[2].bias.len()), mk(h[3].weight.len()), mk(h[3].bias.len()), mk(1),
            ]);
        }
        let opt = self.opt.as_mut().unwrap();
        for (i, (gw, gb)) in grads.iter().enumerate() {
            let gw: Vec<f32> = gw.iter().map(|v| v * gscale).collect();
            let gb: Vec<f32> = gb.iter().map(|v| v * gscale).collect();
            opt[2 * i].lr = lr;
            opt[2 * i + 1].lr = lr;
            opt[2 * i].step(&mut self.host[i].weight, &gw);
            opt[2 * i + 1].step(&mut self.host[i].bias, &gb);
        }
        let mut a = [self.alpha];
        opt[8].lr = lr * self.alpha_lr_mult;
        opt[8].step(&mut a, &[self.d_alpha * gscale]);
        self.alpha = a[0];
        self.sync()
    }
}

// ─── Expert memory ──────────────────────────────────────────

/// One token an expert exposes to the bridge.
#[derive(Debug, Clone)]
pub struct MemToken {
    /// What kind of state this is (e.g. input/spatial, late tick, motor, affect).
    pub role: u16,
    /// Iteration index (CTM tick); 0 for single-shot encoders.
    pub tick: u16,
    /// Position within the expert's own layout (square, slot). Not embedded
    /// by the bridge — the expert encodes position into `vec` if it matters.
    pub pos: u32,
    /// State vector, `enc_dim` wide.
    pub vec: Vec<f32>,
}

/// Anything that can talk through the mouth: the CTM brain, an Lc0 net, a
/// domain encoder. The bridge sees only this.
pub trait ExpertMemory {
    fn memory_tokens(&self) -> Vec<MemToken>;
}

impl ExpertMemory for modgrad_memory::experience::ExperienceSnapshot {
    fn memory_tokens(&self) -> Vec<MemToken> {
        self.tokens
            .iter()
            .map(|t| MemToken {
                role: t.role,
                tick: t.tick,
                pos: t.pos,
                vec: t.vec.clone(),
            })
            .collect()
    }
}

/// Learned tick + role embeddings added to every memory vector before the
/// bridge reads it (zero-init, so they start as no-ops). Shared by all blocks.
pub struct MemEmbed {
    pub enc_dim: usize,
    pub tick: Vec<f32>,
    pub role: Vec<f32>,
    pub d_tick: Vec<f32>,
    pub d_role: Vec<f32>,
    opt: Option<[AdamW; 2]>,
}

impl MemEmbed {
    pub fn new(enc_dim: usize, max_ticks: usize, n_roles: usize) -> Self {
        Self {
            enc_dim,
            tick: vec![0.0; max_ticks * enc_dim],
            role: vec![0.0; n_roles * enc_dim],
            d_tick: vec![0.0; max_ticks * enc_dim],
            d_role: vec![0.0; n_roles * enc_dim],
            opt: None,
        }
    }
    pub fn param_count(&self) -> usize { self.tick.len() + self.role.len() }

    /// `[n × enc_dim]` bridge K/V input. `mask` zeroes the expert vectors
    /// (tick/role embeddings stay) — the "memory masked" ablation.
    pub fn matrix(&self, toks: &[MemToken], mask: bool) -> Vec<f32> {
        let e = self.enc_dim;
        let mut m = vec![0.0f32; toks.len() * e];
        for (i, t) in toks.iter().enumerate() {
            assert_eq!(t.vec.len(), e, "MemToken width != enc_dim");
            let (tk, rl) = (t.tick as usize * e, t.role as usize * e);
            for j in 0..e {
                let v = if mask { 0.0 } else { t.vec[j] };
                m[i * e + j] = v + self.tick[tk + j] + self.role[rl + j];
            }
        }
        m
    }

    fn accumulate(&mut self, toks: &[MemToken], d: &[f32]) {
        let e = self.enc_dim;
        for (i, t) in toks.iter().enumerate() {
            let (tk, rl) = (t.tick as usize * e, t.role as usize * e);
            for j in 0..e {
                self.d_tick[tk + j] += d[i * e + j];
                self.d_role[rl + j] += d[i * e + j];
            }
        }
    }

    fn step(&mut self, lr: f32, gscale: f32) {
        let opt = self.opt.get_or_insert_with(|| [
            AdamW::new(self.tick.len(), lr).with_weight_decay(0.0),
            AdamW::new(self.role.len(), lr).with_weight_decay(0.0),
        ]);
        opt[0].lr = lr;
        opt[1].lr = lr;
        let gt: Vec<f32> = self.d_tick.iter().map(|v| v * gscale).collect();
        let gr: Vec<f32> = self.d_role.iter().map(|v| v * gscale).collect();
        opt[0].step(&mut self.tick, &gt);
        opt[1].step(&mut self.role, &gr);
    }
}

// ─── Bridge + walk through the frozen LM ───────────────────

/// Queen-like placement: block `i` before decoder layer `2i`.
pub fn every_other_front(n_blocks: usize) -> Vec<usize> {
    (0..n_blocks).map(|i| 2 * i).collect()
}

/// K gated blocks inserted before decoder layers `layers[b]`. Every block
/// attends to ALL memory tokens (no encoder-layer ↔ decoder-layer pairing).
pub struct Bridge {
    pub blocks: Vec<GatedXAttn>,
    pub layers: Vec<usize>,
    pub mem: MemEmbed,
}

impl Bridge {
    pub fn new(cfg: GatedXAttnConfig, layers: Vec<usize>, max_ticks: usize, n_roles: usize,
               seed: u64, alpha_init: f32) -> Result<Self, Err> {
        let blocks = (0..layers.len())
            .map(|i| GatedXAttn::new(cfg, seed.wrapping_add(1000 * i as u64), alpha_init))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self { blocks, layers, mem: MemEmbed::new(cfg.enc_dim, max_ticks, n_roles) })
    }
    pub fn param_count(&self) -> usize {
        self.blocks.iter().map(|b| b.cfg.param_count()).sum::<usize>() + self.mem.param_count()
    }
    /// Lowest decoder layer a block sits before (frozen prefix below it).
    pub fn first_layer(&self) -> usize {
        self.layers.iter().copied().min().unwrap_or(usize::MAX)
    }
    /// Force every gate closed / to a value (ablation).
    pub fn set_alpha(&mut self, a: f32) {
        for b in &mut self.blocks { b.alpha = a; }
    }
    pub fn zero_grads(&mut self) -> Result<(), Err> {
        for b in &mut self.blocks { b.zero_grads()?; }
        self.mem.d_tick.iter_mut().for_each(|v| *v = 0.0);
        self.mem.d_role.iter_mut().for_each(|v| *v = 0.0);
        Ok(())
    }
    pub fn adamw_step(&mut self, lr: f32, gscale: f32) -> Result<(), Err> {
        for b in &mut self.blocks { b.adamw_step(lr, gscale)?; }
        self.mem.step(lr, gscale);
        Ok(())
    }
}

/// Activations of a bridged forward, for [`backward`].
pub struct WalkSaved {
    from: usize,
    blocks: Vec<BlockSaved>,
    xattn: Vec<Vec<XAttnSaved>>, // [bridge block][segment]
    pub h: Vec<f32>,
}

fn seg_rows<'a>(h: &'a mut [f32], s: &Segment, d: usize) -> &'a mut [f32] {
    &mut h[s.start * d..(s.start + s.len) * d]
}

/// Bridged forward from decoder layer `from` (with `h` the hidden state
/// entering layer `from`, e.g. a cached frozen prefix) to the final hidden
/// state. `mems[seg]` are that segment's memory tokens; `mask` zeroes them.
pub fn forward(
    lm: &GptModel, bridge: &Bridge, mut h: Vec<f32>, from: usize,
    segs: &[Segment], mems: &[&[MemToken]], mask: bool, save: bool,
) -> Result<WalkSaved, Err> {
    assert!(from <= bridge.first_layer(), "a bridge block sits below `from`");
    assert_eq!(segs.len(), mems.len());
    let d = lm.config.model_dim.get();
    let nl = lm.blocks.len();
    let kv: Vec<Vec<f32>> = mems.iter().map(|m| bridge.mem.matrix(m, mask)).collect();
    let mut blocks = Vec::new();
    let mut xattn: Vec<Vec<XAttnSaved>> = (0..bridge.blocks.len()).map(|_| Vec::new()).collect();
    for li in from..nl {
        for (bi, &dl) in bridge.layers.iter().enumerate() {
            if dl != li { continue; }
            for (si, s) in segs.iter().enumerate() {
                let sv = bridge.blocks[bi].forward(seg_rows(&mut h, s, d), &kv[si], save)?;
                if let Some(sv) = sv { xattn[bi].push(sv); }
            }
        }
        if save {
            let mut sv = BlockSaved::default();
            lm.blocks[li].forward_seq(&mut h, segs, &lm.rope, &lm.lambdas, Some(&mut sv));
            blocks.push(sv);
        } else {
            lm.blocks[li].forward_seq(&mut h, segs, &lm.rope, &lm.lambdas, None);
        }
    }
    Ok(WalkSaved { from, blocks, xattn, h })
}

/// Backward of [`forward`] (call with the same `mems`/`mask`): `dh` is
/// d loss / d final hidden. Accumulates bridge + tick/role grads and returns
/// d loss / d `MemToken::vec` per segment (`[n × enc_dim]`, zero if masked) —
/// the gradient an expert would train on.
pub fn backward(
    lm: &GptModel, bridge: &mut Bridge, saved: &WalkSaved, mut dh: Vec<f32>,
    segs: &[Segment], mems: &[&[MemToken]], mask: bool,
) -> Result<Vec<Vec<f32>>, Err> {
    let d = lm.config.model_dim.get();
    let nl = lm.blocks.len();
    let lowest = bridge.first_layer();
    let e = bridge.mem.enc_dim;
    let mut d_kv: Vec<Vec<f32>> = mems.iter().map(|m| vec![0.0f32; m.len() * e]).collect();
    for li in (saved.from..nl).rev() {
        if li < lowest { break; } // nothing trainable below: stop
        lm.blocks[li].backward_seq_input(&mut dh, &saved.blocks[li - saved.from], segs, &lm.rope, &lm.lambdas);
        for bi in (0..bridge.layers.len()).rev() {
            if bridge.layers[bi] != li { continue; }
            for (si, s) in segs.iter().enumerate() {
                bridge.blocks[bi].backward(seg_rows(&mut dh, s, d), &saved.xattn[bi][si], Some(&mut d_kv[si][..]))?;
            }
        }
    }
    for (si, m) in mems.iter().enumerate() {
        bridge.mem.accumulate(m, &d_kv[si]);
        if mask { d_kv[si].iter_mut().for_each(|v| *v = 0.0); }
    }
    Ok(d_kv)
}

// ─── Gradcheck ──────────────────────────────────────────────

/// Mean CE of the bridged LM at `rows` (no saving). Used by the gradcheck.
pub fn bridged_loss(lm: &GptModel, br: &Bridge, toks: &[u32], segs: &[Segment], mems: &[&[MemToken]],
        rows: &[usize], tg: &[u32]) -> f64 {
    let h = lm.embed_seq(toks);
    let w = forward(lm, br, h, 0, segs, mems, false, false).unwrap();
    let (lg, _) = lm.logits_rows(&w.h, rows);
    cross_entropy_rows(&lg, tg, lm.config.vocab_size.get()).0 as f64
}

fn rel_err(a: f64, fd: f64) -> f64 { (fd - a).abs() / fd.abs().max(a.abs()).max(1e-2) }

/// End-to-end directional finite-difference check through all frozen LM
/// layers above the bridge, the final norm and the LM head: every bridge
/// param tensor (projected on a random direction), every α, the tick/role
/// tables, and the memory-vector gradient returned to the expert.
/// Returns `(name, analytic, fd, rel_err)`; rel uses a 1e-2 floor.
#[allow(clippy::too_many_arguments)]
pub fn directional_gradcheck(lm: &GptModel, br: &mut Bridge, toks: &[u32], segs: &[Segment], mems: &[&[MemToken]],
             rows: &[usize], tg: &[u32], eps: f32) -> Vec<(String, f64, f64, f64)> {
    let vocab = lm.config.vocab_size.get();
    br.zero_grads().unwrap();
    let w = forward(lm, br, lm.embed_seq(toks), 0, segs, mems, false, true).unwrap();
    let (lg, _) = lm.logits_rows(&w.h, rows);
    let (_, dl) = cross_entropy_rows(&lg, tg, vocab);
    let mut dh = vec![0.0f32; w.h.len()];
    lm.backward_logits_rows(&w.h, rows, &dl, &mut dh);
    let d_mem = backward(lm, br, &w, dh, segs, mems, false).unwrap();
    let mut out = Vec::new();
    let mut rng = SimpleRng::new(77);
    let loss_at = |br: &Bridge, mems: &[&[MemToken]]| bridged_loss(lm, br, toks, segs, mems, rows, tg);
    for bi in 0..br.blocks.len() {
        let grads = br.blocks[bi].grads_host();
        for (pi, pname) in ["q", "k", "v", "o"].iter().enumerate() {
            for (is_bias, g) in [(false, &grads[pi].0), (true, &grads[pi].1)] {
                let u: Vec<f32> = (0..g.len()).map(|_| rng.next_normal()).collect();
                let analytic: f64 = g.iter().zip(&u).map(|(a, b)| (*a as f64) * (*b as f64)).sum();
                let mut lp = [0.0f64; 2];
                for (k, sgn) in [1.0f32, -1.0].iter().enumerate() {
                    let orig = { let l = &br.blocks[bi].host[pi]; if is_bias { l.bias.clone() } else { l.weight.clone() } };
                    {
                        let l = &mut br.blocks[bi].host[pi];
                        let p = if is_bias { &mut l.bias } else { &mut l.weight };
                        for (x, du) in p.iter_mut().zip(&u) { *x += sgn * eps * du; }
                    }
                    br.blocks[bi].sync().unwrap();
                    lp[k] = loss_at(br, mems);
                    let l = &mut br.blocks[bi].host[pi];
                    if is_bias { l.bias = orig; } else { l.weight = orig; }
                    br.blocks[bi].sync().unwrap();
                }
                let fd = (lp[0] - lp[1]) / (2.0 * eps as f64);
                out.push((format!("b{bi}.{pname}.{}", if is_bias { "b" } else { "W" }), analytic, fd, rel_err(analytic, fd)));
            }
        }
        let a0 = br.blocks[bi].alpha;
        br.blocks[bi].alpha = a0 + eps;
        let lp = loss_at(br, mems);
        br.blocks[bi].alpha = a0 - eps;
        let lm_ = loss_at(br, mems);
        br.blocks[bi].alpha = a0;
        let fd = (lp - lm_) / (2.0 * eps as f64);
        let an = br.blocks[bi].d_alpha as f64;
        out.push((format!("b{bi}.alpha"), an, fd, rel_err(an, fd)));
    }
    // tick / role tables
    for which in ["tick", "role"] {
        let g = if which == "tick" { br.mem.d_tick.clone() } else { br.mem.d_role.clone() };
        let u: Vec<f32> = (0..g.len()).map(|_| rng.next_normal()).collect();
        let an: f64 = g.iter().zip(&u).map(|(a, b)| (*a as f64) * (*b as f64)).sum();
        let orig = if which == "tick" { br.mem.tick.clone() } else { br.mem.role.clone() };
        let mut lp = [0.0f64; 2];
        for (k, sgn) in [1.0f32, -1.0].iter().enumerate() {
            let t = if which == "tick" { &mut br.mem.tick } else { &mut br.mem.role };
            for (x, (o, du)) in t.iter_mut().zip(orig.iter().zip(&u)) { *x = o + sgn * eps * du; }
            lp[k] = loss_at(br, mems);
        }
        if which == "tick" { br.mem.tick = orig; } else { br.mem.role = orig; }
        let fd = (lp[0] - lp[1]) / (2.0 * eps as f64);
        out.push((format!("mem.{which}"), an, fd, rel_err(an, fd)));
    }
    // gradient handed back to the expert (d loss / d MemToken::vec)
    let u: Vec<Vec<f32>> = d_mem.iter().map(|g| (0..g.len()).map(|_| rng.next_normal()).collect()).collect();
    let an: f64 = d_mem.iter().zip(&u).flat_map(|(g, u)| g.iter().zip(u)).map(|(a, b)| (*a as f64) * (*b as f64)).sum();
    let mut lp = [0.0f64; 2];
    for (k, sgn) in [1.0f32, -1.0].iter().enumerate() {
        let pert: Vec<Vec<MemToken>> = mems.iter().zip(&u).map(|(m, uu)| {
            let e = br.mem.enc_dim;
            m.iter().enumerate().map(|(i, t)| {
                let mut t = t.clone();
                for j in 0..e { t.vec[j] += sgn * eps * uu[i * e + j]; }
                t
            }).collect()
        }).collect();
        let pr: Vec<&[MemToken]> = pert.iter().map(|v| &v[..]).collect();
        lp[k] = loss_at(br, &pr);
    }
    let fd = (lp[0] - lp[1]) / (2.0 * eps as f64);
    out.push(("mem.vec(expert)".into(), an, fd, rel_err(an, fd)));
    out
}

#[cfg(all(test, not(feature = "rocm")))]
mod tests {
    use super::*;
    use modgrad_transformer::seq::tiny_llama_model;

    fn sample_mem(enc_dim: usize) -> Vec<MemToken> {
        let mut rng = SimpleRng::new(123);
        (0..3)
            .map(|i| MemToken {
                role: (i % 2) as u16,
                tick: i as u16,
                pos: i as u32,
                vec: (0..enc_dim).map(|_| rng.next_normal() * 0.5).collect(),
            })
            .collect()
    }

    #[test]
    fn cpu_bridge_alpha_zero_is_bit_identical() {
        let lm = tiny_llama_model(3);
        let d = lm.config.model_dim.get();
        let cfg = GatedXAttnConfig { lm_dim: d, enc_dim: 12, num_heads: 2, head_dim: 4, norm_eps: 1e-5 };
        let br = Bridge::new(cfg, vec![0, 2], 4, 2, 7, 0.0).unwrap();
        let toks = [1u32, 4, 9, 2, 6];
        let segs = [Segment { start: 0, len: toks.len() }];
        let mem = sample_mem(12);
        let h0 = lm.embed_seq(&toks);
        let base = forward(&lm, &br, h0.clone(), 0, &segs, &[&mem], true, false).unwrap();
        let gated = forward(&lm, &br, h0, 0, &segs, &[&mem], false, false).unwrap();
        let max_diff = base.h.iter().zip(&gated.h).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert_eq!(max_diff, 0.0, "alpha=0 must be bit-identical, got max_diff={max_diff}");
    }

    #[test]
    fn cpu_bridge_directional_gradcheck() {
        let lm = tiny_llama_model(3);
        let d = lm.config.model_dim.get();
        let cfg = GatedXAttnConfig { lm_dim: d, enc_dim: 12, num_heads: 2, head_dim: 4, norm_eps: 1e-5 };
        let mut br = Bridge::new(cfg, vec![0, 2], 4, 2, 11, 0.35).unwrap();
        // Move tick/role embeddings off zero so gradients are exercised cleanly.
        let mut rng = SimpleRng::new(99);
        for v in br.mem.tick.iter_mut().chain(br.mem.role.iter_mut()) {
            *v = rng.next_normal() * 0.1;
        }
        let toks = [3u32, 7, 2, 11, 5, 8];
        let segs = [Segment { start: 0, len: toks.len() }];
        let mem = sample_mem(12);
        let rows = [1usize, 3, 5];
        let tg = [4u32, 9, 2];
        let res = directional_gradcheck(&lm, &mut br, &toks, &segs, &[&mem], &rows, &tg, 3e-3);
        for (name, an, fd, rel) in &res {
            eprintln!("  {name:18} analytic={an:+.6e} fd={fd:+.6e} rel={rel:.4e}");
        }
        for (name, an, fd, rel) in &res {
            assert!(*rel < 2e-2, "gradcheck failed for {name}: analytic={an:.6e}, fd={fd:.6e}, rel={rel:.4e}");
        }
    }
}
