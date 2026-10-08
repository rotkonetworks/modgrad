//! Shared training machinery for the retina geometric heads.
//!
//! Consolidates what was duplicated across the train bins:
//!   - `encode_or_load`: frozen-encoder V4 features, DISK-CACHED. The encoder
//!     (`preserve_spatial`) is deterministic (Conv2d seeds from dims), so once
//!     encoded the features are byte-stable — cache them and reruns skip the
//!     ~140s encode entirely. `NN_NOCACHE=1` forces re-encode.
//!   - `TrainSel`: which modules train this run (head / encoder). One unified
//!     step trains the selected set — "everything at once, or selectively."
//!   - `HeadOpt` / `train_step` / `mse` / `px_err` / `gather`: reusable, so
//!     waking, dreaming, and any new head call the same code.

use modgrad_codec::boundary::{BoundaryHead, HeadGrads};
use modgrad_codec::mlp::{MlpGrads, MlpHead};
use modgrad_codec::retina::VisualCortex;
use modgrad_training::optim::{AdamW, AdamWState, Optimizer, OptimizerConfig};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};

pub const H: usize = 64;
pub const W: usize = 64;

pub fn to_rgb(m: &[f32]) -> Vec<f32> {
    let mut v = Vec::with_capacity(3 * m.len());
    for _ in 0..3 {
        v.extend_from_slice(m);
    }
    v
}

/// Which modules are trainable this run. The head is the default; encoder
/// fine-tuning (via `HeadGrads::d_pooled` → Conv2d backward) is the next slot.
#[derive(Clone, Copy, Debug)]
pub struct TrainSel {
    pub head: bool,
    pub encoder: bool,
}
impl Default for TrainSel {
    fn default() -> Self {
        // Env-selectable: TRAIN=head | encoder | all
        let sel = std::env::var("TRAIN").unwrap_or_else(|_| "head".into());
        Self {
            head: sel == "head" || sel == "all",
            encoder: sel == "encoder" || sel == "all",
        }
    }
}

/// Encode masks → pooled V4 features `[n][dim]`, cached to `cache_path`.
/// Returns (dim, features). Cache is keyed by sample count; a mismatch (or
/// `NN_NOCACHE`) forces a fresh encode. Assumes a FROZEN deterministic encoder.
pub fn encode_or_load(cortex: &VisualCortex, masks: &[Vec<f32>], cache_path: &str) -> (usize, Vec<Vec<f32>>) {
    let nocache = std::env::var("NN_NOCACHE").is_ok();
    if !nocache {
        if let Ok(f) = File::open(cache_path) {
            let mut r = BufReader::new(f);
            let mut hdr = [0u8; 8];
            if r.read_exact(&mut hdr).is_ok() {
                let count = u32::from_le_bytes(hdr[0..4].try_into().unwrap()) as usize;
                let dim = u32::from_le_bytes(hdr[4..8].try_into().unwrap()) as usize;
                if count == masks.len() {
                    let mut feats = Vec::with_capacity(count);
                    let mut buf = vec![0u8; dim * 4];
                    let mut ok = true;
                    for _ in 0..count {
                        if r.read_exact(&mut buf).is_err() {
                            ok = false;
                            break;
                        }
                        feats.push(buf.chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect());
                    }
                    if ok {
                        println!("[cache] loaded {count} × {dim} features from {cache_path}");
                        return (dim, feats);
                    }
                }
            }
        }
    }
    // fresh encode
    let t0 = std::time::Instant::now();
    let mut feats = Vec::with_capacity(masks.len());
    let mut dim = 0;
    for m in masks {
        let (tokens, n_tokens, channels) = cortex.spatial_tokens(&to_rgb(m));
        dim = channels;
        feats.push(BoundaryHead::pool_tokens(&tokens, n_tokens, channels));
    }
    println!("[cache] encoded {} × {dim} features in {:.1}s → {cache_path}", feats.len(), t0.elapsed().as_secs_f32());
    if !nocache {
        if let Ok(f) = File::create(cache_path) {
            let mut w = BufWriter::new(f);
            let _ = w.write_all(&(feats.len() as u32).to_le_bytes());
            let _ = w.write_all(&(dim as u32).to_le_bytes());
            for fv in &feats {
                for &v in fv {
                    let _ = w.write_all(&v.to_le_bytes());
                }
            }
        }
    }
    (dim, feats)
}

/// MSE over flat `[n × out]` slices → (loss, d_pred).
pub fn mse(pred: &[f32], gt: &[f32]) -> (f32, Vec<f32>) {
    let n = pred.len();
    let mut d = vec![0.0f32; n];
    let mut loss = 0.0f32;
    for i in 0..n {
        let e = pred[i] - gt[i];
        loss += e * e;
        d[i] = 2.0 * e / n as f32;
    }
    (loss / n as f32, d)
}

pub fn px_err(pred: &[f32], gt: &[f32]) -> f32 {
    let mut l1 = 0.0f32;
    for i in 0..pred.len() {
        l1 += (pred[i] - gt[i]).abs();
    }
    l1 / pred.len() as f32 * W as f32
}

/// Concatenate per-sample rows into one flat `[k × dim]` batch.
pub fn gather(rows: &[&[f32]]) -> Vec<f32> {
    let mut v = Vec::new();
    for r in rows {
        v.extend_from_slice(r);
    }
    v
}

/// AdamW state bundle for the head's four parameter groups. Optimizer lives
/// here (mechanism), never inside the pure `Vjp` head (semantics).
pub struct HeadOpt {
    sw1: AdamWState,
    sb1: AdamWState,
    sw2: AdamWState,
    sb2: AdamWState,
    cfg: OptimizerConfig,
}
impl HeadOpt {
    pub fn new(h: &BoundaryHead, cfg: OptimizerConfig) -> Self {
        Self {
            sw1: AdamW::init(h.w1.len(), &cfg),
            sb1: AdamW::init(h.b1.len(), &cfg),
            sw2: AdamW::init(h.w2.len(), &cfg),
            sb2: AdamW::init(h.b2.len(), &cfg),
            cfg,
        }
    }
    pub fn apply(&mut self, h: &mut BoundaryHead, g: &HeadGrads) {
        macro_rules! upd { ($w:expr,$grad:expr,$st:expr) => {{
            let st = std::mem::replace(&mut $st, AdamW::init(0, &self.cfg));
            $st = AdamW::step(&mut $w, &$grad, st, self.cfg.lr, self.cfg.grad_clip);
        }};}
        upd!(h.w1, g.dw1, self.sw1);
        upd!(h.b1, g.db1, self.sb1);
        upd!(h.w2, g.dw2, self.sw2);
        upd!(h.b2, g.db2, self.sb2);
    }
}

/// AdamW bundle for a generic `MlpHead` (the reconstruction field decoder and
/// any other head reuse this). Same pattern as `HeadOpt`, generic head.
pub struct MlpOpt {
    sw1: AdamWState,
    sb1: AdamWState,
    sw2: AdamWState,
    sb2: AdamWState,
    cfg: OptimizerConfig,
}
impl MlpOpt {
    /// Set the learning rate for subsequent `apply` calls (LR schedules).
    pub fn set_lr(&mut self, lr: f32) {
        self.cfg.lr = lr;
    }
    pub fn new(h: &MlpHead, cfg: OptimizerConfig) -> Self {
        Self {
            sw1: AdamW::init(h.w1.len(), &cfg),
            sb1: AdamW::init(h.b1.len(), &cfg),
            sw2: AdamW::init(h.w2.len(), &cfg),
            sb2: AdamW::init(h.b2.len(), &cfg),
            cfg,
        }
    }
    pub fn apply(&mut self, h: &mut MlpHead, g: &MlpGrads) {
        macro_rules! upd { ($w:expr,$grad:expr,$st:expr) => {{
            let st = std::mem::replace(&mut $st, AdamW::init(0, &self.cfg));
            $st = AdamW::step(&mut $w, &$grad, st, self.cfg.lr, self.cfg.grad_clip);
        }};}
        upd!(h.w1, g.dw1, self.sw1);
        upd!(h.b1, g.db1, self.sb1);
        upd!(h.w2, g.dw2, self.sw2);
        upd!(h.b2, g.db2, self.sb2);
    }
}

/// One reconstruction step: field decoder over pixel features `[n × in]` →
/// field `[n]` → sigmoid → MSE vs `target [n]`. Backprop through sigmoid+MLP.
/// Returns loss. Same modular shape as `train_step` — waking or dreaming.
pub fn recon_step(dec: &mut MlpHead, opt: &mut MlpOpt, feats: &[f32], target: &[f32], n: usize) -> f32 {
    let (field, cache) = dec.forward(feats, n);
    let recon: Vec<f32> = field.iter().map(|&x| 1.0 / (1.0 + (-x).exp())).collect();
    let mut d_field = vec![0.0f32; n];
    let mut loss = 0.0f32;
    for i in 0..n {
        let e = recon[i] - target[i];
        loss += e * e;
        let s = recon[i];
        d_field[i] = 2.0 * e / n as f32 * s * (1.0 - s);
    }
    let g = dec.backward(&d_field, &cache);
    opt.apply(dec, &g);
    loss / n as f32
}

/// THE reusable train step. Waking and dream-replay both call this — same code,
/// different batch. Returns the batch loss.
pub fn train_step(head: &mut BoundaryHead, opt: &mut HeadOpt, feats: &[f32], targets: &[f32], n: usize) -> f32 {
    let (pred, cache) = head.forward(feats, n);
    let (loss, d_pred) = mse(&pred, targets);
    let g = head.backward(&d_pred, &cache);
    opt.apply(head, &g);
    loss
}

pub fn eval(head: &BoundaryHead, feats: &[Vec<f32>], anch: &[Vec<f32>]) -> (f32, f32) {
    let x = gather(&feats.iter().map(|f| f.as_slice()).collect::<Vec<_>>());
    let gt = gather(&anch.iter().map(|a| a.as_slice()).collect::<Vec<_>>());
    let (pred, _) = head.forward(&x, feats.len());
    (mse(&pred, &gt).0, px_err(&pred, &gt))
}

// ─── selective / joint ENCODER training ───────────────────────
// The frozen path caches pooled features. When the encoder is trainable it
// changes every step, so we re-encode per batch keeping the V4 im2col cache,
// and push the head's `d_pooled` back through V4 (Conv2d::backward). Fine-tunes
// the last cortical layer jointly with the head — "everything trained at once."

const LEAK: f32 = 0.1;
fn leaky(v: &mut [f32]) {
    for x in v.iter_mut() {
        if *x < 0.0 {
            *x *= LEAK;
        }
    }
}
fn leaky_bwd(d: &mut [f32], post: &[f32]) {
    for (g, &p) in d.iter_mut().zip(post) {
        if p < 0.0 {
            *g *= LEAK;
        }
    }
}

/// Everything V4-backward needs for one glyph.
pub struct V4Cache {
    col: Vec<f32>,
    post4: Vec<f32>, // [ch × np] post-leaky V4 activations
    h2: usize,
    w2: usize,
    h4: usize,
    w4: usize,
    ch: usize,
}

/// Encode one mask through retina→V1→V2→V4 (V4 with patches kept), returning
/// pooled V4 features + the cache for a V4 backward.
pub fn encode_v4(cortex: &VisualCortex, mask: &[f32]) -> (Vec<f32>, V4Cache) {
    let rgb = to_rgb(mask);
    let (rh, rw, h1, w1, h2, w2, _h4, _w4) = cortex.stage_dims();
    let (mut r, _, _) = cortex.retina.forward(&rgb, 1, H, W);
    leaky(&mut r);
    let (mut a, _, _) = cortex.v1.forward(&r, 1, rh, rw);
    leaky(&mut a);
    let (mut b, _, _) = cortex.v2.forward(&a, 1, h1, w1);
    leaky(&mut b);
    let (y4, h4, w4, col) = cortex.v4.forward_with_patches(&b, 1, h2, w2);
    let mut post4 = y4;
    leaky(&mut post4);
    let ch = cortex.v4.out_channels;
    let np = h4 * w4;
    let mut pooled = vec![0.0f32; ch];
    for c in 0..ch {
        let base = c * np;
        let s: f32 = post4[base..base + np].iter().sum();
        pooled[c] = s / np as f32;
    }
    (pooled, V4Cache { col, post4, h2, w2, h4, w4, ch })
}

/// Backprop the head's `d_pooled` (for one glyph) through the avg-pool and V4.
/// Returns (dw4, db4) for `cortex.v4`.
pub fn v4_grads(cortex: &VisualCortex, cache: &V4Cache, d_pooled: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let np = cache.h4 * cache.w4;
    let mut d_post4 = vec![0.0f32; cache.ch * np];
    let inv = 1.0 / np as f32;
    for c in 0..cache.ch {
        let g = d_pooled[c] * inv;
        let base = c * np;
        for t in 0..np {
            d_post4[base + t] = g;
        }
    }
    leaky_bwd(&mut d_post4, &cache.post4);
    let (dw4, db4, _d_in) = cortex.v4.backward(&d_post4, &cache.col, 1, cache.h2, cache.w2, cache.h4, cache.w4);
    (dw4, db4)
}

/// Encode one mask → V4 SPATIAL tokens `[np × ch]` (token-major, the decoder's
/// per-pixel input) + the V4 cache for end-to-end backward. Unlike `encode_v4`
/// (which pools), this keeps spatial layout — for the reconstruction field.
pub fn encode_v4_spatial(cortex: &VisualCortex, mask: &[f32]) -> (Vec<f32>, usize, V4Cache) {
    let (pooled_ignored, cache) = encode_v4(cortex, mask);
    let _ = pooled_ignored;
    let np = cache.h4 * cache.w4;
    let ch = cache.ch;
    let mut tokens = vec![0.0f32; np * ch];
    for t in 0..np {
        for c in 0..ch {
            tokens[t * ch + c] = cache.post4[c * np + t];
        }
    }
    (tokens, np, cache)
}

/// Backprop per-pixel V4 token gradients `d_tokens [np × ch]` through V4.
/// Returns (dw4, db4).
pub fn v4_grads_spatial(cortex: &VisualCortex, cache: &V4Cache, d_tokens: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let np = cache.h4 * cache.w4;
    let ch = cache.ch;
    let mut d_post4 = vec![0.0f32; ch * np];
    for t in 0..np {
        for c in 0..ch {
            d_post4[c * np + t] = d_tokens[t * ch + c];
        }
    }
    leaky_bwd(&mut d_post4, &cache.post4);
    let (dw4, db4, _d_in) = cortex.v4.backward(&d_post4, &cache.col, 1, cache.h2, cache.w2, cache.h4, cache.w4);
    (dw4, db4)
}

/// AdamW for the V4 conv weights + bias (encoder fine-tuning).
pub struct EncOpt {
    sw: AdamWState,
    sb: AdamWState,
    cfg: OptimizerConfig,
}
impl EncOpt {
    pub fn new(cortex: &VisualCortex, cfg: OptimizerConfig) -> Self {
        Self {
            sw: AdamW::init(cortex.v4.weight.len(), &cfg),
            sb: AdamW::init(cortex.v4.bias.len(), &cfg),
            cfg,
        }
    }
    pub fn apply(&mut self, cortex: &mut VisualCortex, dw: &[f32], db: &[f32]) {
        let sw = std::mem::replace(&mut self.sw, AdamW::init(0, &self.cfg));
        self.sw = AdamW::step(&mut cortex.v4.weight, dw, sw, self.cfg.lr, self.cfg.grad_clip);
        let sb = std::mem::replace(&mut self.sb, AdamW::init(0, &self.cfg));
        self.sb = AdamW::step(&mut cortex.v4.bias, db, sb, self.cfg.lr, self.cfg.grad_clip);
    }
}

/// One JOINT train step: re-encode the batch through a (trainable) V4, run the
/// head, and update whichever of {head, encoder} `sel` selects. Returns loss.
#[allow(clippy::too_many_arguments)]
pub fn train_step_joint(
    cortex: &mut VisualCortex,
    head: &mut BoundaryHead,
    hopt: &mut HeadOpt,
    eopt: &mut EncOpt,
    masks: &[&[f32]],
    targets: &[f32],
    sel: TrainSel,
) -> f32 {
    let n = masks.len();
    let ch = cortex.v4.out_channels;
    let mut pooled = Vec::with_capacity(n * ch);
    let mut caches = Vec::with_capacity(n);
    for m in masks {
        let (p, c) = encode_v4(cortex, m);
        pooled.extend_from_slice(&p);
        caches.push(c);
    }
    let (pred, hcache) = head.forward(&pooled, n);
    let (loss, d_pred) = mse(&pred, targets);
    let hg = head.backward(&d_pred, &hcache);
    if sel.encoder {
        let mut dw = vec![0.0f32; cortex.v4.weight.len()];
        let mut db = vec![0.0f32; cortex.v4.bias.len()];
        for i in 0..n {
            let (dwi, dbi) = v4_grads(cortex, &caches[i], &hg.d_pooled[i * ch..(i + 1) * ch]);
            for k in 0..dw.len() { dw[k] += dwi[k] / n as f32; }
            for k in 0..db.len() { db[k] += dbi[k] / n as f32; }
        }
        eopt.apply(cortex, &dw, &db);
    }
    if sel.head {
        hopt.apply(head, &hg);
    }
    loss
}
