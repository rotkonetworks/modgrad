//! `ConvCtm`: the [`Ctm`] block run on a spatial lattice. Every pixel holds
//! its own `d` neurons with the block's full machinery (synapse, STM window,
//! private-per-neuron NLMs, decayed synchronisation readout); the weights are
//! shared across pixels. The only spatial coupling is the block's input:
//!
//!   x_t(p) = [ feat(p) ; relu(conv3×3(z_{t-1})(p)) ]
//!
//! where `feat` are conv-backbone features of the image, re-injected every
//! tick ("recall"), and the 3×3 conv over the previous tick's post-activations
//! lets information travel one pixel per tick. The output is per pixel
//! (`out_dims` logits each, e.g. on-path / off-path), from that pixel's sync.
//!
//! Optionally a per-tick input `u_t [batch, c_tick]` (e.g. a command bit) is
//! broadcast to every pixel of its image and placed between the two:
//! `x_t(p) = [ feat(p) ; u_t ; relu(conv3×3(z_{t-1})(p)) ]`
//! ([`ConvCtm::forward_driven`]); with `c_tick = 0` (the default) nothing changes.
//!
//! Implemented by running the unchanged `Ctm::step` with batch = batch·h·w,
//! so every CTM invariant and FD test applies; the conv is the same gather
//! formulation as `attn.rs`. Ops-generic; FD-tested below. Size-agnostic.

use modgrad_autograd::{Eager, Ops, Tape, Tensor};
use modgrad_compute::neuron::SimpleRng;
use serde::{Deserialize, Serialize};

use super::ctm::{BlockState, Ctm, CtmCoreConfig};
use super::memory::{NoMemory, Reset};
use super::params::{Init, ParamStore, P};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConvCtmConfig {
    pub c_in: usize,
    /// Backbone 3×3 conv channels (ReLU), applied once per episode.
    pub backbone: Vec<usize>,
    /// Channels of the per-tick 3×3 conv over the previous state z.
    pub z_conv: usize,
    /// The per-pixel block. `core.d_in` must equal
    /// `backbone.last() (or c_in) + c_tick + z_conv`.
    pub core: CtmCoreConfig,
    /// Width of the optional per-tick input broadcast to every pixel (0: none).
    #[serde(default)]
    pub c_tick: usize,
}

struct ConvLayer { w: P, b: P, c_in: usize }

pub struct ConvCtm {
    pub cfg: ConvCtmConfig,
    pub ctm: Ctm<NoMemory>,
    backbone: Vec<ConvLayer>,
    zconv: ConvLayer,
}

/// 3×3 zero-padded conv gather indices (see `attn.rs`).
fn conv3_index(batch: usize, h: usize, w: usize) -> Vec<usize> {
    let n = batch * h * w;
    let mut idx = Vec::with_capacity(9 * n);
    for dy in -1i64..=1 {
        for dx in -1i64..=1 {
            for b in 0..batch {
                for y in 0..h as i64 {
                    for x in 0..w as i64 {
                        let (yy, xx) = (y + dy, x + dx);
                        idx.push(if yy < 0 || xx < 0 || yy >= h as i64 || xx >= w as i64 { n } else { b * h * w + (yy as usize) * w + xx as usize });
                    }
                }
            }
        }
    }
    idx
}

fn conv3<O: Ops>(o: &mut O, x: &O::Val, w: &O::Val, b: &O::Val, c: usize, n: usize, idx: &[usize]) -> O::Val {
    let xt = o.permute4(x, [1, n, c, 1], [0, 2, 1, 3]);
    let xt = o.reshape(&xt, c, n);
    let zero = o.constant(Tensor::zeros(c, 1));
    let xt = o.hcat(&xt, &zero);
    let g = o.gather_cols(&xt, idx);
    let g = o.permute4(&g, [c, 9, n, 1], [2, 1, 0, 3]);
    let g = o.reshape(&g, n, 9 * c);
    let y = o.linear(&g, w, Some(b));
    o.relu(&y)
}

impl ConvCtm {
    pub fn build(cfg: ConvCtmConfig, store: &mut ParamStore, rng: &mut SimpleRng) -> Self {
        let mut backbone = Vec::new();
        let mut c = cfg.c_in;
        for (i, &co) in cfg.backbone.iter().enumerate() {
            let w = store.add(format!("bb.conv{i}.w"), co, 9 * c, Init::Normal((2.0 / (9 * c) as f32).sqrt()), rng);
            let b = store.add(format!("bb.conv{i}.b"), 1, co, Init::Zeros, rng);
            backbone.push(ConvLayer { w, b, c_in: c });
            c = co;
        }
        assert_eq!(cfg.core.d_in, c + cfg.c_tick + cfg.z_conv, "core.d_in must be backbone out + c_tick + z_conv");
        let d = cfg.core.d;
        let zw = store.add("zconv.w", cfg.z_conv, 9 * d, Init::Normal((2.0 / (9 * d) as f32).sqrt()), rng);
        let zb = store.add("zconv.b", 1, cfg.z_conv, Init::Zeros, rng);
        let ctm = Ctm::<NoMemory>::build(cfg.core.clone(), &(), store, rng);
        ConvCtm { cfg, ctm, backbone, zconv: ConvLayer { w: zw, b: zb, c_in: d } }
    }

    /// Run `ticks` ticks on `img [batch·h·w, c_in]` (pixel-major rows).
    /// Returns per-tick logits `[batch·h·w, out_dims]`. `trace` (if given)
    /// receives each tick's post-activations' mean over neurons `[batch·h·w, 1]`
    /// — a cheap per-pixel activity map for visualisation.
    pub fn forward<O: Ops>(
        &self, o: &mut O, p: &[O::Val], img: &O::Val, batch: usize, h: usize, w: usize, ticks: usize,
        trace: Option<&mut Vec<Tensor>>,
    ) -> Vec<O::Val> {
        assert_eq!(self.cfg.c_tick, 0, "ConvCtm::forward: c_tick > 0 needs forward_driven");
        self.forward_driven(o, p, img, batch, h, w, &vec![None; ticks], trace).into_iter().map(|(y, _)| y).collect()
    }

    /// [`Self::forward`] with a per-tick input: `tick_in[t]` is `[batch, c_tick]`
    /// (None = zeros), broadcast to every pixel of its image. Runs
    /// `tick_in.len()` ticks; returns per tick the logits `[batch·h·w, out_dims]`
    /// and the post-activations `z [batch·h·w, d]` after it.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_driven<O: Ops>(
        &self, o: &mut O, p: &[O::Val], img: &O::Val, batch: usize, h: usize, w: usize, tick_in: &[Option<O::Val>],
        mut trace: Option<&mut Vec<Tensor>>,
    ) -> Vec<(O::Val, O::Val)> {
        let ticks = tick_in.len();
        let n = batch * h * w;
        let idx = conv3_index(batch, h, w);
        let mut feat = img.clone();
        for l in &self.backbone { feat = conv3(o, &feat, &p[l.w.0], &p[l.b.0], l.c_in, n, &idx); }
        let mut st: BlockState<O::Val, ()> = self.ctm.init(o, p, n, &Reset::Learned);
        let mut out = Vec::with_capacity(ticks);
        for u in tick_in {
            let zc = conv3(o, &st.z, &p[self.zconv.w.0], &p[self.zconv.b.0], self.zconv.c_in, n, &idx);
            let x = if self.cfg.c_tick == 0 { o.hcat(&feat, &zc) } else {
                let u = match u { Some(v) => v.clone(), None => o.constant(Tensor::zeros(batch, self.cfg.c_tick)) };
                // Row b repeated h·w times: pixel j of image b reads row b.
                let ub = o.repeat_rows(&u, h * w);
                let fu = o.hcat(&feat, &ub);
                o.hcat(&fu, &zc)
            };
            let y = self.ctm.step(o, p, &mut st, &x, n);
            out.push((y, st.z.clone()));
            if let Some(tr) = trace.as_deref_mut() {
                let z = o.to_tensor(&st.z);
                let d = z.cols;
                tr.push(Tensor::from_slice(&(0..z.rows).map(|r| z.data[r * d..(r + 1) * d].iter().sum::<f32>() / d as f32).collect::<Vec<_>>(), z.rows, 1));
            }
        }
        out
    }
}

// Gradient checkpointing over ticks (from maze-label-fraction 7f21586; the undriven path only).
/// Round a tensor to bf16 precision (storage format for checkpoints).
fn to_bf16(t: &Tensor) -> Tensor {
    Tensor::from_slice(&t.data.iter().map(|&x| half::bf16::from_f32(x).to_f32()).collect::<Vec<_>>(), t.rows, t.cols)
}

impl ConvCtm {
    /// Loss gradient w.r.t. every parameter with GRADIENT CHECKPOINTING over
    /// ticks. A tape-free forward keeps the block state every `k` ticks (and
    /// every tick's logits, which the loss needs); the backward pass then
    /// re-runs each `k`-tick segment on a fresh tape, last segment first,
    /// seeding it with the loss gradient of its logits and the adjoint of its
    /// end state, and hands the adjoint of its start state to the previous
    /// segment. Peak tape memory is one segment instead of all ticks.
    ///
    /// `loss_grad(logits)` returns dL/dlogits per tick (same shapes). With
    /// `bf16 = false` the result equals the full-tape gradient up to fp32
    /// summation order; with `bf16 = true` the checkpoints are stored rounded
    /// to bf16 (tolerance-tested). Returns (flat grads, per-tick logits).
    pub fn grad_checkpointed(
        &self, store: &ParamStore, img: &Tensor, batch: usize, h: usize, w: usize, ticks: usize, k: usize, bf16: bool,
        loss_grad: &mut dyn FnMut(&[Tensor]) -> Vec<Tensor>,
    ) -> (Vec<f32>, Vec<Tensor>) {
        assert!(k >= 1);
        assert_eq!(self.cfg.c_tick, 0, "ConvCtm::grad_checkpointed: c_tick > 0 is not supported");
        let n = batch * h * w;
        let idx = conv3_index(batch, h, w);
        // 1. Tape-free forward with checkpoints at ticks 0, k, 2k, ...
        let mut e = Eager;
        let pe = store.lift(&mut e);
        let mut feat = img.clone();
        for l in &self.backbone { feat = conv3(&mut e, &feat, &pe[l.w.0], &pe[l.b.0], l.c_in, n, &idx); }
        let mut st: BlockState<Tensor, ()> = self.ctm.init(&mut e, &pe, n, &Reset::Learned);
        let mut ckpts: Vec<(Vec<Tensor>, usize)> = Vec::new();
        let mut logits = Vec::with_capacity(ticks);
        for t in 0..ticks {
            if t % k == 0 {
                let (parts, tt) = Ctm::<NoMemory>::state_parts(&st);
                ckpts.push((if bf16 && t > 0 { parts.iter().map(to_bf16).collect() } else { parts }, tt));
            }
            let zc = conv3(&mut e, &st.z, &pe[self.zconv.w.0], &pe[self.zconv.b.0], self.zconv.c_in, n, &idx);
            let x = e.hcat(&feat, &zc);
            logits.push(self.ctm.step(&mut e, &pe, &mut st, &x, n));
        }
        drop(st);
        let g_logits = loss_grad(&logits);
        assert_eq!(g_logits.len(), ticks);
        // 2. Segments, last first.
        let mut grads = vec![0.0f32; store.len()];
        let mut dfeat = vec![0.0f32; feat.data.len()];
        let mut adj: Option<Vec<Tensor>> = None; // adjoint of the state at the current segment's end
        for (si, (parts, t0)) in ckpts.iter().enumerate().rev() {
            let t_end = (t0 + k).min(ticks);
            let mut tp = Tape::new();
            let leaves = store.lift_tape(&mut tp);
            let fv = tp.constant(feat.clone());
            let (mut st, start_leaves) = if si == 0 {
                (self.ctm.init(&mut tp, &leaves, n, &Reset::Learned), Vec::new())
            } else {
                let sl: Vec<_> = parts.iter().map(|t| tp.constant(t.clone())).collect();
                (self.ctm.state_from_parts(&mut tp, &leaves, sl.clone(), *t0), sl)
            };
            let mut root = None;
            for t in *t0..t_end {
                let zc = conv3(&mut tp, &st.z, &leaves[self.zconv.w.0], &leaves[self.zconv.b.0], self.zconv.c_in, n, &idx);
                let x = tp.hcat(fv, zc);
                let y = self.ctm.step(&mut tp, &leaves, &mut st, &x, n);
                let gc = tp.constant(g_logits[t].clone());
                let pr = tp.mul(y, gc);
                let sm = tp.sum(pr);
                root = Some(match root { None => sm, Some(a) => tp.add(a, sm) });
            }
            if let Some(a) = &adj {
                let (end_parts, _) = Ctm::<NoMemory>::state_parts(&st);
                assert_eq!(end_parts.len(), a.len());
                for (v, g) in end_parts.iter().zip(a) {
                    let gc = tp.constant(g.clone());
                    let pr = tp.mul(*v, gc);
                    let sm = tp.sum(pr);
                    root = Some(tp.add(root.unwrap(), sm));
                }
            }
            let gr = tp.backward(root.unwrap());
            for (acc, v) in grads.iter_mut().zip(store.collect_grads(&gr, &leaves)) { *acc += v; }
            for (acc, v) in dfeat.iter_mut().zip(&gr.get(fv).data) { *acc += v; }
            adj = if si == 0 { None } else { Some(start_leaves.iter().map(|v| gr.get(*v).clone()).collect()) };
        }
        // 3. Backbone, seeded with the accumulated feature gradient.
        if !self.backbone.is_empty() {
            let mut tp = Tape::new();
            let leaves = store.lift_tape(&mut tp);
            let mut f = tp.constant(img.clone());
            for l in &self.backbone { f = conv3(&mut tp, &f, &leaves[l.w.0], &leaves[l.b.0], l.c_in, n, &idx); }
            let gc = tp.constant(Tensor::from_slice(&dfeat, feat.rows, feat.cols));
            let pr = tp.mul(f, gc);
            let root = tp.sum(pr);
            let gr = tp.backward(root);
            for (acc, v) in grads.iter_mut().zip(store.collect_grads(&gr, &leaves)) { *acc += v; }
        }
        (grads, logits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use modgrad_autograd::{Eager, Tape};

    fn cfg() -> ConvCtmConfig {
        ConvCtmConfig { c_in: 2, backbone: vec![3], z_conv: 2, core: CtmCoreConfig { d_in: 5, d: 4, m_s: 2, nlm_hidden: 2, n_sync: 5, out_dims: 2, syn_depth: 1 }, c_tick: 0 }
    }
    fn image(n: usize) -> Vec<f32> { (0..n * 2).map(|i| ((i * 17) as f32 * 0.31).sin()).collect() }

    fn loss_and_grads(m: &ConvCtm, store: &ParamStore, img: &[f32], b: usize, h: usize, w: usize) -> (f32, Vec<f32>) {
        let mut t = Tape::new();
        let leaves = store.lift_tape(&mut t);
        let x = t.constant(Tensor::from_slice(img, b * h * w, 2));
        let ys = m.forward(&mut t, &leaves, &x, b, h, w, 4, None);
        let mut total = None;
        for (k, y) in ys.iter().enumerate() {
            let tg: Vec<usize> = (0..b * h * w).map(|i| (i * 3 + k) % 2).collect();
            let l = t.softmax_cross_entropy(*y, tg);
            total = Some(match total { None => l, Some(a) => t.add(a, l) });
        }
        let root = t.scalar_mul(total.unwrap(), 1.0 / ys.len() as f32);
        let loss = t.vals[root.0].data[0];
        let g = t.backward(root);
        (loss, store.collect_grads(&g, &leaves))
    }

    #[test]
    fn eager_tape_parity_and_spatial_coupling() {
        let mut rng = SimpleRng::new(1);
        let mut store = ParamStore::new();
        let m = ConvCtm::build(cfg(), &mut store, &mut rng);
        // Positive conv biases keep the ReLUs open, so a perturbation can travel.
        for e in &store.entries.clone() {
            if e.name.ends_with("conv0.b") || e.name == "zconv.b" { for v in &mut store.data[e.offset..e.offset + e.rows * e.cols] { *v = 0.5; } }
        }
        let (b, h, w) = (2, 3, 4);
        let img = image(b * h * w);
        let mut e = Eager;
        let pe = store.lift(&mut e);
        let xe = e.constant(Tensor::from_slice(&img, b * h * w, 2));
        let ye = m.forward(&mut e, &pe, &xe, b, h, w, 4, None);
        let mut t = Tape::new();
        let pt = store.lift_tape(&mut t);
        let xt = t.constant(Tensor::from_slice(&img, b * h * w, 2));
        let yt = m.forward(&mut t, &pt, &xt, b, h, w, 4, None);
        for (a, bb) in ye.iter().zip(&yt) { assert_eq!(a.data, t.vals[bb.0].data); }
        // A change at pixel (0,0) of image 0 reaches pixel (0,3) only after
        // enough ticks (backbone RF 1 px + 1 px per tick), and never image 1.
        let mut img2 = img.clone();
        img2[0] += 1.0;
        let x2 = e.constant(Tensor::from_slice(&img2, b * h * w, 2));
        let y2 = m.forward(&mut e, &pe, &x2, b, h, w, 4, None);
        let far = 3; // pixel (0,3) of image 0
        assert_eq!(ye[0].data[far * 2], y2[0].data[far * 2], "tick 0 must not see 3 px away");
        assert_ne!(ye[3].data[far * 2], y2[3].data[far * 2], "tick 3 must see 3 px away");
        let other = h * w; // image 1, pixel 0
        assert_eq!(ye[3].data[other * 2], y2[3].data[other * 2], "images must not mix");
    }

    #[test]
    fn gradients_match_finite_differences() {
        let mut rng = SimpleRng::new(2);
        let mut store = ParamStore::new();
        let m = ConvCtm::build(cfg(), &mut store, &mut rng);
        for e in &store.entries.clone() {
            let s = &mut store.data[e.offset..e.offset + e.rows * e.cols];
            if e.name.ends_with("decay") { for v in s.iter_mut() { *v = 0.3; } }
            if e.name.ends_with("conv0.b") || e.name == "zconv.b" { for (i, v) in s.iter_mut().enumerate() { *v = 0.1 * ((i % 3) as f32 - 0.5); } }
        }
        let (b, h, w) = (1, 3, 3);
        let img = image(b * h * w);
        let (_, g) = loss_and_grads(&m, &store, &img, b, h, w);
        let mut probe = SimpleRng::new(3);
        let mut idxs: Vec<usize> = store.entries.iter().map(|e| e.offset + probe.below(e.rows * e.cols)).collect();
        for _ in 0..30 { idxs.push(probe.below(store.data.len())); }
        let mut worst = 0.0f32;
        for i in idxs {
            let eps = 1e-3f32;
            let orig = store.data[i];
            store.data[i] = orig + eps;
            let (lp, _) = loss_and_grads(&m, &store, &img, b, h, w);
            store.data[i] = orig - eps;
            let (lm, _) = loss_and_grads(&m, &store, &img, b, h, w);
            store.data[i] = orig;
            let fd = (lp - lm) / (2.0 * eps);
            let err = (fd - g[i]).abs() / fd.abs().max(g[i].abs()).max(1e-2);
            if err > 5e-2 {
                let e = store.entries.iter().find(|e| i >= e.offset && i < e.offset + e.rows * e.cols).unwrap();
                eprintln!("FD MISMATCH {} [{}]: analytic {} fd {}", e.name, i - e.offset, g[i], fd);
            }
            worst = worst.max(err);
        }
        assert!(worst < 5e-2, "worst relative FD error {worst}");
    }

    fn cfg_driven() -> ConvCtmConfig {
        ConvCtmConfig { c_in: 2, backbone: vec![], z_conv: 2, c_tick: 1, core: CtmCoreConfig { d_in: 5, d: 4, m_s: 2, nlm_hidden: 2, n_sync: 5, out_dims: 1, syn_depth: 1 } }
    }

    /// Per-image softmax over pixels at the last two ticks, targets fixed;
    /// the per-tick input is a leaf-free constant. Mean CE.
    fn driven_loss(m: &ConvCtm, store: &ParamStore, img: &[f32], u: &[f32], b: usize, h: usize, w: usize) -> (f32, Vec<f32>) {
        let mut t = Tape::new();
        let leaves = store.lift_tape(&mut t);
        let x = t.constant(Tensor::from_slice(img, b * h * w, 2));
        let ticks = u.len() / b;
        let tin: Vec<Option<_>> = (0..ticks).map(|k| Some(t.constant(Tensor::from_slice(&u[k * b..(k + 1) * b], b, 1)))).collect();
        let ys = m.forward_driven(&mut t, &leaves, &x, b, h, w, &tin, None);
        let mut total = None;
        for (k, (y, _)) in ys.iter().enumerate().skip(ticks - 2) {
            let r = t.reshape(*y, b, h * w);
            let tg: Vec<usize> = (0..b).map(|bi| (bi * 5 + k) % (h * w)).collect();
            let l = t.softmax_cross_entropy(r, tg);
            total = Some(match total { None => l, Some(a) => t.add(a, l) });
        }
        let root = t.scalar_mul(total.unwrap(), 0.5);
        let loss = t.vals[root.0].data[0];
        let g = t.backward(root);
        (loss, store.collect_grads(&g, &leaves))
    }

    /// The per-tick input reaches every pixel of its own image at that tick
    /// and no other image; `forward` is `forward_driven` with no input.
    #[test]
    fn tick_input_is_broadcast_per_image() {
        let mut rng = SimpleRng::new(4);
        let mut store = ParamStore::new();
        let m = ConvCtm::build(cfg_driven(), &mut store, &mut rng);
        let (b, h, w) = (2, 3, 3);
        let img = image(b * h * w);
        let mut e = Eager;
        let pe = store.lift(&mut e);
        let x = e.constant(Tensor::from_slice(&img, b * h * w, 2));
        let run = |e: &mut Eager, u0: f32| {
            let tin = vec![Some(e.constant(Tensor::from_slice(&[u0, 0.0], b, 1))), None];
            m.forward_driven(e, &pe, &x, b, h, w, &tin, None)
        };
        let (y0, y1) = (run(&mut e, 0.0), run(&mut e, 1.0));
        for j in 0..h * w { assert_ne!(y0[0].0.data[j], y1[0].0.data[j], "pixel {j} of image 0 must see its tick input"); }
        for j in h * w..2 * h * w { assert_eq!(y0[1].0.data[j], y1[1].0.data[j], "image 1 must not see image 0's input"); }
        // No input = zeros.
        let zin = vec![None, None];
        let yz = m.forward_driven(&mut e, &pe, &x, b, h, w, &zin, None);
        assert_eq!(yz[1].0.data, y0[1].0.data);
    }

    #[test]
    fn driven_gradients_match_finite_differences() {
        let mut rng = SimpleRng::new(6);
        let mut store = ParamStore::new();
        let m = ConvCtm::build(cfg_driven(), &mut store, &mut rng);
        for e in &store.entries.clone() {
            let s = &mut store.data[e.offset..e.offset + e.rows * e.cols];
            if e.name.ends_with("decay") { for v in s.iter_mut() { *v = 0.3; } }
            if e.name == "zconv.b" { for (i, v) in s.iter_mut().enumerate() { *v = 0.1 * ((i % 3) as f32 - 0.5) + 0.2; } }
        }
        let (b, h, w) = (2, 3, 3);
        let img = image(b * h * w);
        let u = [1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0];
        let (_, g) = driven_loss(&m, &store, &img, &u, b, h, w);
        let mut probe = SimpleRng::new(8);
        let mut idxs: Vec<usize> = store.entries.iter().map(|e| e.offset + probe.below(e.rows * e.cols)).collect();
        // Every column of the synapse weight that reads the tick input.
        let syn = store.entries.iter().find(|e| e.name == "ctm.syn.w").unwrap();
        for r in 0..syn.rows { idxs.push(syn.offset + r * syn.cols + syn.cols - 1 - m.cfg.z_conv); }
        let mut worst = 0.0f32;
        for i in idxs {
            let eps = 1e-3f32;
            let orig = store.data[i];
            store.data[i] = orig + eps;
            let (lp, _) = driven_loss(&m, &store, &img, &u, b, h, w);
            store.data[i] = orig - eps;
            let (lm, _) = driven_loss(&m, &store, &img, &u, b, h, w);
            store.data[i] = orig;
            let fd = (lp - lm) / (2.0 * eps);
            let err = (fd - g[i]).abs() / fd.abs().max(g[i].abs()).max(1e-2);
            if err > 5e-2 {
                let e = store.entries.iter().find(|e| i >= e.offset && i < e.offset + e.rows * e.cols).unwrap();
                eprintln!("FD MISMATCH {} [{}]: analytic {} fd {}", e.name, i - e.offset, g[i], fd);
            }
            worst = worst.max(err);
        }
        assert!(worst < 5e-2, "worst relative FD error {worst}");
    }

    /// Checkpointed gradients equal the full-tape gradients (fp32: up to
    /// summation order; bf16 checkpoints: within tolerance), for several k,
    /// including k that does not divide the tick count.
    #[test]
    fn checkpointed_gradients_match_full_tape() {
        let mut rng = SimpleRng::new(7);
        let mut store = ParamStore::new();
        let m = ConvCtm::build(cfg(), &mut store, &mut rng);
        for e in &store.entries.clone() {
            let s = &mut store.data[e.offset..e.offset + e.rows * e.cols];
            if e.name.ends_with("decay") { for v in s.iter_mut() { *v = 0.3; } }
            if e.name.ends_with("conv0.b") || e.name == "zconv.b" { for (i, v) in s.iter_mut().enumerate() { *v = 0.1 * ((i % 3) as f32 - 0.5) + 0.2; } }
        }
        let (b, h, w, ticks) = (2, 3, 4, 7);
        let n = b * h * w;
        let img = image(n);
        let gfor = |t: usize| -> Tensor { Tensor::from_slice(&(0..n * 2).map(|i| (((i * 7 + t * 13) % 11) as f32 - 5.0) * 0.01).collect::<Vec<_>>(), n, 2) };
        // Full tape reference: root = Σ_t sum(y_t ⊙ G_t).
        let mut tp = Tape::new();
        let leaves = store.lift_tape(&mut tp);
        let x = tp.constant(Tensor::from_slice(&img, n, 2));
        let ys = m.forward(&mut tp, &leaves, &x, b, h, w, ticks, None);
        let mut root = None;
        for (t, y) in ys.iter().enumerate() {
            let gc = tp.constant(gfor(t));
            let pr = tp.mul(*y, gc);
            let sm = tp.sum(pr);
            root = Some(match root { None => sm, Some(a) => tp.add(a, sm) });
        }
        let gr = tp.backward(root.unwrap());
        let reference = store.collect_grads(&gr, &leaves);
        let scale = reference.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        for (k, bf16, tol) in [(1, false, 1e-5f32), (2, false, 1e-5), (3, false, 1e-5), (7, false, 1e-5), (16, false, 1e-5), (3, true, 2e-2)] {
            let mut lg = |l: &[Tensor]| -> Vec<Tensor> { (0..l.len()).map(gfor).collect() };
            let (g, logits) = m.grad_checkpointed(&store, &Tensor::from_slice(&img, n, 2), b, h, w, ticks, k, bf16, &mut lg);
            for (t, y) in ys.iter().enumerate() { assert_eq!(logits[t].data, tp.vals[y.0].data, "forward logits differ at tick {t}"); }
            let worst = g.iter().zip(&reference).map(|(a, r)| (a - r).abs()).fold(0.0f32, f32::max) / scale;
            eprintln!("checkpoint k={k} bf16={bf16}: worst rel diff {worst:e}");
            assert!(worst < tol, "k={k} bf16={bf16}: worst |Δg|/max|g| = {worst}");
        }
    }
}
