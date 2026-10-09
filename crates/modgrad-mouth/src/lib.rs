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
//!   the bridge runs on the GPU (BLT cross-attn is resident-only). Rows
//!   bounce host↔device per block call; they are small (`T × 2048`).
//! * Backward reaches bridge params through the frozen layers above them
//!   using input gradients only.
//!
//! Pairing (`Bridge::pairs`) is configurable; [`queen_pairs`] gives Queen's
//! "block i before decoder layer 2i, reading encoder layer i".

use modgrad_blt::cross_attn::{
    cross_attn_decoder_backward, CrossAttention, CrossAttnBwdCache, CrossAttnConfig,
    CrossAttnDirection, CrossAttnGrads, CrossAttnScratch,
};
use modgrad_compute::backend::GpuVec;
use modgrad_compute::neuron::{Linear, SimpleRng};
use modgrad_device::backend::HipBatch;
use modgrad_transformer::model::GptModel;
use modgrad_transformer::optim::adamw::AdamW;
use modgrad_transformer::seq::{cross_entropy_rows, BlockSaved, Segment};

pub type Err = Box<dyn std::error::Error>;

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
    pub attn: CrossAttention,
    pub alpha: f32,
    /// Host master copies of Q/K/V/O (the optimizer updates these, then syncs).
    pub host: [Linear; 4],
    grads: CrossAttnGrads,
    pub d_alpha: f32,
    /// Learning-rate multiplier for α (a lone scalar gate moves slowly at the
    /// projection LR; Flamingo-style setups often give it a larger step).
    pub alpha_lr_mult: f32,
    opt: Option<[AdamW; 9]>,
}

/// What [`GatedXAttn::backward`] needs from one forward call.
pub struct XAttnSaved {
    cache: CrossAttnBwdCache,
    out: Vec<f32>,
    y_in: GpuVec,
    enc: GpuVec,
    n_enc: usize,
    rows: usize,
}

fn boundaries(n_enc: usize, rows: usize) -> Vec<usize> {
    // n_enc empty-but-last patches: every row's owning patch is the last
    // one, so it attends to all n_enc encoder states.
    let mut b = vec![0usize; n_enc];
    b.push(rows);
    b
}

impl GatedXAttn {
    pub fn new(cfg: GatedXAttnConfig, seed: u64, alpha_init: f32) -> Result<Self, Err> {
        let bc = cfg.blt();
        let mut attn = CrossAttention::new(&bc, seed).map_err(e)?;
        let inner = bc.inner_dim();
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

    /// Push host masters to the device copy (after editing `host` directly).
    pub fn sync(&mut self) -> Result<(), Err> {
        self.attn.q_proj.sync_weights_from(&self.host[0]).map_err(e)?;
        self.attn.k_proj.sync_weights_from(&self.host[1]).map_err(e)?;
        self.attn.v_proj.sync_weights_from(&self.host[2]).map_err(e)?;
        self.attn.o_proj.sync_weights_from(&self.host[3]).map_err(e)?;
        Ok(())
    }

    /// Gated forward over one segment: `y` is `[rows × lm_dim]` (in place),
    /// `enc` is `[n_enc × enc_dim]`.
    pub fn forward(&self, y: &mut [f32], enc: &[f32], save: bool) -> Result<Option<XAttnSaved>, Err> {
        let (d, ed) = (self.cfg.lm_dim, self.cfg.enc_dim);
        let rows = y.len() / d;
        let n_enc = enc.len() / ed;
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
        let bc = self.cfg.blt();
        let batch = HipBatch::new();
        let d_out: Vec<f32> = dy.iter().map(|v| g * v).collect();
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

    pub fn zero_grads(&mut self) -> Result<(), Err> {
        self.d_alpha = 0.0;
        self.grads.zero_resident(&HipBatch::new()).map_err(e)
    }

    /// Download accumulated grads in the layout of `host`:
    /// `[(dW_q, db_q), (dW_k, db_k), (dW_v, db_v), (dW_o, db_o)]`.
    pub fn grads_host(&self) -> [(Vec<f32>, Vec<f32>); 4] {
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

// ─── Bridge + walk through the frozen LM ───────────────────

/// Queen's pairing: block `i` before decoder layer `2i`, reading encoder layer `i`.
pub fn queen_pairs(n_blocks: usize) -> Vec<(usize, usize)> {
    (0..n_blocks).map(|i| (2 * i, i)).collect()
}

/// K gated blocks; `pairs[b] = (decoder_layer, encoder_layer)`.
pub struct Bridge {
    pub blocks: Vec<GatedXAttn>,
    pub pairs: Vec<(usize, usize)>,
}

impl Bridge {
    pub fn new(cfg: GatedXAttnConfig, pairs: Vec<(usize, usize)>, seed: u64, alpha_init: f32) -> Result<Self, Err> {
        let blocks = (0..pairs.len())
            .map(|i| GatedXAttn::new(cfg, seed.wrapping_add(1000 * i as u64), alpha_init))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self { blocks, pairs })
    }
    pub fn param_count(&self) -> usize {
        self.blocks.iter().map(|b| b.cfg.param_count()).sum()
    }
    /// Lowest decoder layer a block sits before (frozen prefix below it).
    pub fn first_layer(&self) -> usize {
        self.pairs.iter().map(|p| p.0).min().unwrap_or(usize::MAX)
    }
    pub fn zero_grads(&mut self) -> Result<(), Err> {
        for b in &mut self.blocks { b.zero_grads()?; }
        Ok(())
    }
    pub fn adamw_step(&mut self, lr: f32, gscale: f32) -> Result<(), Err> {
        for b in &mut self.blocks { b.adamw_step(lr, gscale)?; }
        Ok(())
    }
}

/// Per-segment encoder input: one `[n_enc × enc_dim]` matrix per encoder layer.
pub type EncStates = Vec<Vec<f32>>;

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
/// state. `encs[seg]` holds that segment's encoder states.
pub fn forward(
    lm: &GptModel, bridge: &Bridge, mut h: Vec<f32>, from: usize,
    segs: &[Segment], encs: &[&EncStates], save: bool,
) -> Result<WalkSaved, Err> {
    assert!(from <= bridge.first_layer(), "a bridge block sits below `from`");
    let d = lm.config.model_dim.get();
    let nl = lm.blocks.len();
    let mut blocks = Vec::new();
    let mut xattn: Vec<Vec<XAttnSaved>> = (0..bridge.blocks.len()).map(|_| Vec::new()).collect();
    for li in from..nl {
        for (bi, &(dl, el)) in bridge.pairs.iter().enumerate() {
            if dl != li { continue; }
            for (si, s) in segs.iter().enumerate() {
                let sv = bridge.blocks[bi].forward(seg_rows(&mut h, s, d), &encs[si][el], save)?;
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

/// Backward of [`forward`]: `dh` is d loss / d final hidden. Accumulates
/// bridge grads. Returns d loss / d encoder states (same layout as `encs`)
/// when `want_enc_grad`.
pub fn backward(
    lm: &GptModel, bridge: &mut Bridge, saved: &WalkSaved, mut dh: Vec<f32>,
    segs: &[Segment], encs: &[&EncStates], want_enc_grad: bool,
) -> Result<Vec<EncStates>, Err> {
    let d = lm.config.model_dim.get();
    let nl = lm.blocks.len();
    let lowest = bridge.first_layer();
    let mut d_enc: Vec<EncStates> = if want_enc_grad {
        encs.iter().map(|es| es.iter().map(|m| vec![0.0f32; m.len()]).collect()).collect()
    } else { Vec::new() };
    for li in (saved.from..nl).rev() {
        if li < lowest { break; } // nothing trainable below: stop
        lm.blocks[li].backward_seq_input(&mut dh, &saved.blocks[li - saved.from], segs, &lm.rope, &lm.lambdas);
        for bi in (0..bridge.pairs.len()).rev() {
            let (dl, el) = bridge.pairs[bi];
            if dl != li { continue; }
            for (si, s) in segs.iter().enumerate() {
                let de = if want_enc_grad { Some(&mut d_enc[si][el][..]) } else { None };
                bridge.blocks[bi].backward(seg_rows(&mut dh, s, d), &saved.xattn[bi][si], de)?;
            }
        }
    }
    Ok(d_enc)
}

// ─── Gradcheck ──────────────────────────────────────────────

/// Mean CE of the bridged LM at `rows` (no saving). Used by the gradcheck.
pub fn bridged_loss(lm: &GptModel, br: &Bridge, toks: &[u32], segs: &[Segment], encs: &[&EncStates],
        rows: &[usize], tg: &[u32]) -> f64 {
    let h = lm.embed_seq(toks);
    let w = forward(lm, br, h, 0, segs, encs, false).unwrap();
    let (lg, _) = lm.logits_rows(&w.h, rows);
    cross_entropy_rows(&lg, tg, lm.config.vocab_size.get()).0 as f64
}

/// End-to-end directional finite-difference check of every bridge param
/// tensor (projected on a random direction) and every α, through all
/// frozen LM layers above the bridge, the final norm and the LM head.
/// Returns `(name, analytic, fd, rel_err)`; rel uses a 1e-2 floor.
#[allow(clippy::too_many_arguments)]
pub fn directional_gradcheck(lm: &GptModel, br: &mut Bridge, toks: &[u32], segs: &[Segment], encs: &[&EncStates],
             rows: &[usize], tg: &[u32], eps: f32) -> Vec<(String, f64, f64, f64)> {
    let vocab = lm.config.vocab_size.get();
    br.zero_grads().unwrap();
    let w = forward(lm, br, lm.embed_seq(toks), 0, segs, encs, true).unwrap();
    let (lg, _) = lm.logits_rows(&w.h, rows);
    let (_, dl) = cross_entropy_rows(&lg, tg, vocab);
    let mut dh = vec![0.0f32; w.h.len()];
    lm.backward_logits_rows(&w.h, rows, &dl, &mut dh);
    backward(lm, br, &w, dh, segs, encs, false).unwrap();
    let mut out = Vec::new();
    let mut rng = SimpleRng::new(77);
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
                    lp[k] = bridged_loss(lm, br, toks, segs, encs, rows, tg);
                    let l = &mut br.blocks[bi].host[pi];
                    if is_bias { l.bias = orig; } else { l.weight = orig; }
                    br.blocks[bi].sync().unwrap();
                }
                let fd = (lp[0] - lp[1]) / (2.0 * eps as f64);
                let rel = (fd - analytic).abs() / fd.abs().max(analytic.abs()).max(1e-2);
                out.push((format!("b{bi}.{pname}.{}", if is_bias { "b" } else { "W" }), analytic, fd, rel));
            }
        }
        let a0 = br.blocks[bi].alpha;
        br.blocks[bi].alpha = a0 + eps;
        let lp = bridged_loss(lm, br, toks, segs, encs, rows, tg);
        br.blocks[bi].alpha = a0 - eps;
        let lm_ = bridged_loss(lm, br, toks, segs, encs, rows, tg);
        br.blocks[bi].alpha = a0;
        let fd = (lp - lm_) / (2.0 * eps as f64);
        let an = br.blocks[bi].d_alpha as f64;
        out.push((format!("b{bi}.alpha"), an, fd, (fd - an).abs() / fd.abs().max(an.abs()).max(1e-2)));
    }
    out
}
