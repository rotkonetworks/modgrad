//! `AttnCtm`: a [`Ctm`] block that reads a spatial observation by
//! cross-attention, the CTM paper's image-task layout (Darlow et al.; the
//! CMM paper arXiv 2610.07907 App. D.7 uses the same one for mazes).
//!
//! Per episode (once): a small conv backbone turns the `[h × w × c_in]` image
//! into `h·w` tokens; keys and values are projected from the layer-normed
//! tokens. No positional embedding is added.
//!
//! Per tick `t`:
//!   s_a   = action synchronisation of the previous state z_{t-1}
//!           (its own sync pairs and decays, α/β weighted mean like the output sync)
//!   q     = W_q · LN(s_a)                              [batch, heads·d_head]
//!   a_t   = softmax(q·Kᵀ / √d_head)  per head      [batch·heads, h·w]   ← the attention trace
//!   x_t   = W_o · (a_t · V)                        [batch, d_in]
//!   y_t   = Ctm::step(x_t)                         logits
//!
//! The block itself ([`Ctm`]) is untouched: attention only produces its
//! per-tick input. Everything is written over [`Ops`], so `Eager` runs
//! inference and `Tape` trains; `tests` checks gradients by finite differences.
//! The conv is size-agnostic (same weights on any `h × w`).

use modgrad_autograd::{Ops, Tensor};
use modgrad_compute::neuron::SimpleRng;
use serde::{Deserialize, Serialize};

use super::ctm::{distinct_pairs, BlockState, Ctm, CtmCoreConfig};
use super::memory::{NoMemory, Reset};
use super::params::{Init, ParamStore, P};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AttnCtmConfig {
    /// Input channels per pixel.
    pub c_in: usize,
    /// Output channels of each 3×3 conv layer (zero padding, stride 1, ReLU).
    pub conv: Vec<usize>,
    pub heads: usize,
    pub d_head: usize,
    /// Action sync pairs (attention query source).
    pub n_action: usize,
    /// The block. `core.d_in` is the attention output width plus `c_tick`.
    pub core: CtmCoreConfig,
    /// Width of an optional per-tick input `[batch, c_tick]` concatenated
    /// after the attention read (see [`AttnCtm::forward_driven`]). 0: none,
    /// and the block is exactly the attention-only CTM.
    #[serde(default)]
    pub c_tick: usize,
}

struct ConvLayer { w: P, b: P, c_in: usize, c_out: usize }

pub struct AttnCtm {
    pub cfg: AttnCtmConfig,
    pub ctm: Ctm<NoMemory>,
    conv: Vec<ConvLayer>,
    kv_ln_g: P, kv_ln_b: P,
    wk: P, wv: P, wq: P, bq: P, wo: P, bo: P,
    q_ln_g: P, q_ln_b: P,
    act_decay: P,
    act_l: Vec<usize>,
    act_r: Vec<usize>,
}

/// Gather indices for a 3×3 zero-padded conv over `batch` images of `h × w`
/// laid out as columns `b·h·w + y·w + x`; index `batch·h·w` is the zero column.
/// Offset-major: column `k·(batch·h·w) + j` reads the k-th neighbour of pixel j.
fn conv3_index(batch: usize, h: usize, w: usize) -> Vec<usize> {
    let n = batch * h * w;
    let mut idx = Vec::with_capacity(9 * n);
    for dy in -1i64..=1 {
        for dx in -1i64..=1 {
            for b in 0..batch {
                for y in 0..h as i64 {
                    for x in 0..w as i64 {
                        let (yy, xx) = (y + dy, x + dx);
                        idx.push(if yy < 0 || xx < 0 || yy >= h as i64 || xx >= w as i64 {
                            n
                        } else {
                            b * h * w + (yy as usize) * w + xx as usize
                        });
                    }
                }
            }
        }
    }
    idx
}

/// Per-episode precomputation: projected keys/values, `[batch·heads·N, d_head]`.
pub struct AttnEpisode<V> {
    k: V,
    v: V,
    n_tok: usize,
}

/// Action-sync accumulators carried across ticks.
pub struct ActSync<V> { alpha: Option<V>, beta: Option<V>, r: V }

impl AttnCtm {
    pub fn build(cfg: AttnCtmConfig, store: &mut ParamStore, rng: &mut SimpleRng) -> Self {
        let mut conv = Vec::new();
        let mut c = cfg.c_in;
        for (i, &co) in cfg.conv.iter().enumerate() {
            let w = store.add(format!("bb.conv{i}.w"), co, 9 * c, Init::Normal((2.0 / (9 * c) as f32).sqrt()), rng);
            let b = store.add(format!("bb.conv{i}.b"), 1, co, Init::Zeros, rng);
            conv.push(ConvLayer { w, b, c_in: c, c_out: co });
            c = co;
        }
        assert!(cfg.core.d_in > cfg.c_tick, "core.d_in must exceed c_tick");
        let (hd, di, na) = (cfg.heads * cfg.d_head, cfg.core.d_in - cfg.c_tick, cfg.n_action);
        let kv_ln_g = store.add("att.kv_ln.g", 1, c, Init::Ones, rng);
        let kv_ln_b = store.add("att.kv_ln.b", 1, c, Init::Zeros, rng);
        let s = 1.0 / (c as f32).sqrt();
        let wk = store.add("att.wk", hd, c, Init::Normal(s), rng);
        let wv = store.add("att.wv", hd, c, Init::Normal(s), rng);
        let wq = store.add("att.wq", hd, na, Init::Normal(1.0 / (na as f32).sqrt()), rng);
        let bq = store.add("att.bq", 1, hd, Init::Zeros, rng);
        let wo = store.add("att.wo", di, hd, Init::Normal(1.0 / (hd as f32).sqrt()), rng);
        let bo = store.add("att.bo", 1, di, Init::Zeros, rng);
        let act_decay = store.add("att.act_decay", 1, na, Init::Zeros, rng);
        // Layer norm on the action sync before the query projection: the raw
        // pair products are O(z²) ≈ 1e-2 at init, which leaves the attention
        // uniform with ~1e-6 gradients on W_q/W_k (measured), so it never
        // starts to select tokens.
        let q_ln_g = store.add("att.q_ln.g", 1, na, Init::Ones, rng);
        let q_ln_b = store.add("att.q_ln.b", 1, na, Init::Zeros, rng);
        let (act_l, act_r) = distinct_pairs(cfg.core.d, na, rng);
        let ctm = Ctm::<NoMemory>::build(cfg.core.clone(), &(), store, rng);
        AttnCtm { cfg, ctm, conv, kv_ln_g, kv_ln_b, wk, wv, wq, bq, wo, bo, q_ln_g, q_ln_b, act_decay, act_l, act_r }
    }

    /// Conv backbone: `img [batch·h·w, c_in]` (pixel-major rows) → tokens `[batch·h·w, c]`.
    pub fn backbone<O: Ops>(&self, o: &mut O, p: &[O::Val], img: &O::Val, batch: usize, h: usize, w: usize) -> O::Val {
        let n = batch * h * w;
        let idx = conv3_index(batch, h, w);
        let mut x = img.clone();
        for l in &self.conv {
            let c = l.c_in;
            // [n, c] → [c, n], append a zero column (padding), gather 9 shifts.
            let xt = o.permute4(&x, [1, n, c, 1], [0, 2, 1, 3]);
            let xt = o.reshape(&xt, c, n);
            let zero = o.constant(Tensor::zeros(c, 1));
            let xt = o.hcat(&xt, &zero);
            let g = o.gather_cols(&xt, &idx); // [c, 9·n], offset-major
            // [c, 9, n] → [n, 9, c] → [n, 9c] (column = k·c + ci).
            let g = o.permute4(&g, [c, 9, n, 1], [2, 1, 0, 3]);
            let g = o.reshape(&g, n, 9 * c);
            let y = o.linear(&g, &p[l.w.0], Some(&p[l.b.0]));
            x = o.relu(&y);
            let _ = l.c_out;
        }
        x
    }

    /// Keys/values for one episode from the image.
    pub fn encode<O: Ops>(&self, o: &mut O, p: &[O::Val], img: &O::Val, batch: usize, h: usize, w: usize) -> AttnEpisode<O::Val> {
        let tok = self.backbone(o, p, img, batch, h, w);
        let tok = o.layer_norm(&tok, &p[self.kv_ln_g.0], &p[self.kv_ln_b.0], 1e-5);
        let (nh, dh, nt) = (self.cfg.heads, self.cfg.d_head, h * w);
        let k = o.linear(&tok, &p[self.wk.0], None);
        let v = o.linear(&tok, &p[self.wv.0], None);
        // [batch, N, heads, dh] → [batch, heads, N, dh]
        let k = o.permute4(&k, [batch, nt, nh, dh], [0, 2, 1, 3]);
        let v = o.permute4(&v, [batch, nt, nh, dh], [0, 2, 1, 3]);
        AttnEpisode { k, v, n_tok: nt }
    }

    pub fn act_init<O: Ops>(&self, o: &mut O, p: &[O::Val]) -> ActSync<O::Val> {
        ActSync { alpha: None, beta: None, r: o.exp_neg_clamp(&p[self.act_decay.0], 0.0, 15.0) }
    }

    /// Attention read for this tick from state `z [batch, d]`. Returns
    /// `(x [batch, d_in − c_tick], weights [batch·heads, N])`.
    pub fn attend<O: Ops>(&self, o: &mut O, p: &[O::Val], ep: &AttnEpisode<O::Val>, sa: &mut ActSync<O::Val>, z: &O::Val, batch: usize) -> (O::Val, O::Val) {
        let (nh, dh) = (self.cfg.heads, self.cfg.d_head);
        let zl = o.gather_cols(z, &self.act_l);
        let zr = o.gather_cols(z, &self.act_r);
        let prod = o.mul(&zl, &zr);
        sa.alpha = Some(match sa.alpha.take() {
            None => prod,
            Some(a) => { let ra = o.mul_row(&a, &sa.r); o.add(&ra, &prod) }
        });
        sa.beta = Some(match sa.beta.take() {
            None => { let z = o.scalar_mul(&sa.r, 0.0); o.add_scalar(&z, 1.0) }
            Some(b) => { let rb = o.mul(&b, &sa.r); o.add_scalar(&rb, 1.0) }
        });
        let inv = o.recip(sa.beta.as_ref().unwrap());
        let s_a = o.mul_row(sa.alpha.as_ref().unwrap(), &inv);
        let s_a = o.layer_norm(&s_a, &p[self.q_ln_g.0], &p[self.q_ln_b.0], 1e-5);
        let q = o.linear(&s_a, &p[self.wq.0], Some(&p[self.bq.0]));
        let q = o.reshape(&q, batch * nh, dh);
        let sc = o.bmm(&q, &ep.k, batch * nh, 1, dh, ep.n_tok, true);
        let sc = o.scalar_mul(&sc, 1.0 / (dh as f32).sqrt());
        let att = o.softmax_rows(&sc);
        let r = o.bmm(&att, &ep.v, batch * nh, 1, ep.n_tok, dh, false);
        let r = o.reshape(&r, batch, nh * dh);
        (o.linear(&r, &p[self.wo.0], Some(&p[self.bo.0])), att)
    }

    /// Run `ticks` ticks on images `img [batch·h·w, c_in]`. Returns logits per
    /// tick `[batch, out_dims]`. If `trace` is given, the per-tick attention
    /// weights `[batch·heads, h·w]` (row `b·heads + head`) are pushed into it.
    pub fn forward<O: Ops>(
        &self, o: &mut O, p: &[O::Val], img: &O::Val, batch: usize, h: usize, w: usize, ticks: usize,
        trace: Option<&mut Vec<Tensor>>,
    ) -> Vec<O::Val> {
        assert_eq!(self.cfg.c_tick, 0, "AttnCtm::forward: c_tick > 0 needs forward_driven");
        self.forward_driven(o, p, img, batch, h, w, &vec![None; ticks], trace).into_iter().map(|(y, _)| y).collect()
    }

    /// [`Self::forward`] with a per-tick input: tick `t` feeds the CTM
    /// `[read_t ; tick_in[t]]`, `tick_in[t]` of shape `[batch, c_tick]`
    /// (None = zeros). Runs `tick_in.len()` ticks; returns per tick the
    /// logits and the final post-activations `z [batch, d]` after it.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_driven<O: Ops>(
        &self, o: &mut O, p: &[O::Val], img: &O::Val, batch: usize, h: usize, w: usize, tick_in: &[Option<O::Val>],
        mut trace: Option<&mut Vec<Tensor>>,
    ) -> Vec<(O::Val, O::Val)> {
        let ticks = tick_in.len();
        let ep = self.encode(o, p, img, batch, h, w);
        let mut st: BlockState<O::Val, ()> = self.ctm.init(o, p, batch, &Reset::Learned);
        let mut sa = self.act_init(o, p);
        let mut out = Vec::with_capacity(ticks);
        for _ in 0..ticks {
            let (x, att) = self.attend(o, p, &ep, &mut sa, &st.z, batch);
            if let Some(tr) = trace.as_deref_mut() { tr.push(o.to_tensor(&att)); }
            let x = if self.cfg.c_tick == 0 { x } else {
                let e = match &tick_in[out.len()] { Some(v) => v.clone(), None => o.constant(Tensor::zeros(batch, self.cfg.c_tick)) };
                o.hcat(&x, &e)
            };
            let y = self.ctm.step(o, p, &mut st, &x, batch);
            out.push((y, st.z.clone()));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use modgrad_autograd::{Eager, Tape};

    fn cfg() -> AttnCtmConfig {
        AttnCtmConfig {
            c_in: 2, conv: vec![3, 4], heads: 2, d_head: 3, n_action: 6,
            core: CtmCoreConfig { d_in: 5, d: 8, m_s: 3, nlm_hidden: 2, n_sync: 10, out_dims: 6, syn_depth: 1 },
            c_tick: 0,
        }
    }

    fn image(batch: usize, h: usize, w: usize, c: usize) -> Vec<f32> {
        (0..batch * h * w * c).map(|i| ((i * 13) as f32 * 0.29).sin()).collect()
    }

    fn loss_and_grads(m: &AttnCtm, store: &ParamStore, img: &[f32], batch: usize, h: usize, w: usize) -> (f32, Vec<f32>) {
        let mut t = Tape::new();
        let leaves = store.lift_tape(&mut t);
        let x = t.constant(Tensor::from_slice(img, batch * h * w, m.cfg.c_in));
        let ys = m.forward(&mut t, &leaves, &x, batch, h, w, 4, None);
        let mut total = None;
        for (k, y) in ys.iter().enumerate() {
            let tg: Vec<usize> = (0..batch).map(|b| (b + 2 * k) % m.cfg.core.out_dims).collect();
            let l = t.softmax_cross_entropy(*y, tg);
            total = Some(match total { None => l, Some(a) => t.add(a, l) });
        }
        // Mean over ticks keeps the loss O(1), so f32 rounding in the
        // central difference stays well under the tolerance floor.
        let root = t.scalar_mul(total.unwrap(), 1.0 / ys.len() as f32);
        let loss = t.vals[root.0].data[0];
        let g = t.backward(root);
        (loss, store.collect_grads(&g, &leaves))
    }

    #[test]
    fn conv_matches_direct_convolution() {
        let mut rng = SimpleRng::new(5);
        let mut store = ParamStore::new();
        let m = AttnCtm::build(cfg(), &mut store, &mut rng);
        for v in store.data.iter_mut() { if *v == 0.0 { *v = 0.05; } }
        let (b, h, w) = (2, 4, 5);
        let img = image(b, h, w, 2);
        let mut e = Eager;
        let p = store.lift(&mut e);
        let x = e.constant(Tensor::from_slice(&img, b * h * w, 2));
        let got = m.backbone(&mut e, &p, &x, b, h, w);
        // Direct loops.
        let mut cur = img.clone();
        let mut c = 2;
        for l in &m.conv {
            let (wt, bs) = (store.slice(l.w).to_vec(), store.slice(l.b).to_vec());
            let mut nx = vec![0.0f32; b * h * w * l.c_out];
            for bi in 0..b { for y in 0..h { for xx in 0..w { for co in 0..l.c_out {
                let mut acc = bs[co];
                for k in 0..9 {
                    let (yy, xs) = (y as i64 + k as i64 / 3 - 1, xx as i64 + k as i64 % 3 - 1);
                    if yy < 0 || xs < 0 || yy >= h as i64 || xs >= w as i64 { continue; }
                    let src = bi * h * w + yy as usize * w + xs as usize;
                    for ci in 0..c { acc += wt[co * 9 * c + k * c + ci] * cur[src * c + ci]; }
                }
                nx[(bi * h * w + y * w + xx) * l.c_out + co] = acc.max(0.0);
            }}}}
            cur = nx; c = l.c_out;
        }
        for (a, bb) in got.data.iter().zip(&cur) { assert!((a - bb).abs() < 1e-5, "{a} vs {bb}"); }
    }

    #[test]
    fn eager_and_tape_agree_and_trace_is_a_distribution() {
        let mut rng = SimpleRng::new(1);
        let mut store = ParamStore::new();
        let m = AttnCtm::build(cfg(), &mut store, &mut rng);
        let (b, h, w) = (2, 3, 4);
        let img = image(b, h, w, 2);
        let mut e = Eager;
        let pe = store.lift(&mut e);
        let xe = e.constant(Tensor::from_slice(&img, b * h * w, 2));
        let mut tr = Vec::new();
        let ye = m.forward(&mut e, &pe, &xe, b, h, w, 5, Some(&mut tr));
        let mut t = Tape::new();
        let pt = store.lift_tape(&mut t);
        let xt = t.constant(Tensor::from_slice(&img, b * h * w, 2));
        let yt = m.forward(&mut t, &pt, &xt, b, h, w, 5, None);
        for (a, bb) in ye.iter().zip(&yt) { assert_eq!(a.data, t.vals[bb.0].data); }
        assert_eq!(tr.len(), 5);
        for a in &tr {
            assert_eq!((a.rows, a.cols), (b * 2, h * w));
            for r in 0..a.rows { let s: f32 = a.data[r * a.cols..(r + 1) * a.cols].iter().sum(); assert!((s - 1.0).abs() < 1e-5); }
        }
        // Size-agnostic: the same weights run on another board size.
        let img2 = image(1, 5, 6, 2);
        let x2 = e.constant(Tensor::from_slice(&img2, 30, 2));
        let y2 = m.forward(&mut e, &pe, &x2, 1, 5, 6, 3, None);
        assert_eq!(y2[2].cols, 6);
    }

    #[test]
    fn gradients_match_finite_differences() {
        let mut rng = SimpleRng::new(2);
        let mut store = ParamStore::new();
        let m = AttnCtm::build(cfg(), &mut store, &mut rng);
        // Decays away from the clamp kink at 0 (see cmm::ctm tests); biases
        // off zero so ReLU/conv paths are exercised.
        for e in &store.entries.clone() {
            let s = &mut store.data[e.offset..e.offset + e.rows * e.cols];
            if e.name.ends_with("decay") { for v in s.iter_mut() { *v = 0.3; } }
            if e.name.starts_with("bb.") && e.name.ends_with(".b") { for (i, v) in s.iter_mut().enumerate() { *v = 0.1 * ((i % 3) as f32 - 0.5); } }
        }
        let (b, h, w) = (2, 3, 4);
        let img = image(b, h, w, 2);
        let (_, g) = loss_and_grads(&m, &store, &img, b, h, w);
        let mut probe = SimpleRng::new(3);
        let mut worst = 0.0f32;
        // Every attention/backbone tensor gets probed, plus random others.
        let mut idxs: Vec<usize> = store.entries.iter()
            .filter(|e| e.name.starts_with("att.") || e.name.starts_with("bb."))
            .map(|e| e.offset + probe.below(e.rows * e.cols)).collect();
        for _ in 0..30 { idxs.push(probe.below(store.data.len())); }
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

    /// The per-tick input path: FD gradcheck with `c_tick = 1`, and the
    /// input changes that tick's logits for its own batch row only.
    #[test]
    fn driven_gradients_match_finite_differences() {
        let mut c = cfg();
        c.conv = vec![];
        c.c_tick = 1;
        c.core.d_in = 6;
        let mut rng = SimpleRng::new(9);
        let mut store = ParamStore::new();
        let m = AttnCtm::build(c, &mut store, &mut rng);
        for e in &store.entries.clone() {
            let s = &mut store.data[e.offset..e.offset + e.rows * e.cols];
            if e.name.ends_with("decay") { for v in s.iter_mut() { *v = 0.3; } }
        }
        let (b, h, w) = (2, 1, 5);
        let img = image(b, h, w, 2);
        let u = [1.0f32, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0];
        let loss = |store: &ParamStore| -> (f32, Vec<f32>) {
            let mut t = Tape::new();
            let leaves = store.lift_tape(&mut t);
            let x = t.constant(Tensor::from_slice(&img, b * h * w, 2));
            let tin: Vec<Option<_>> = (0..4).map(|k| Some(t.constant(Tensor::from_slice(&u[k * b..(k + 1) * b], b, 1)))).collect();
            let ys = m.forward_driven(&mut t, &leaves, &x, b, h, w, &tin, None);
            let mut total = None;
            for (k, (y, _)) in ys.iter().enumerate() {
                let tg: Vec<usize> = (0..b).map(|bi| (bi + 2 * k) % 6).collect();
                let l = t.softmax_cross_entropy(*y, tg);
                total = Some(match total { None => l, Some(a) => t.add(a, l) });
            }
            let root = t.scalar_mul(total.unwrap(), 0.25);
            let lv = t.vals[root.0].data[0];
            let g = t.backward(root);
            (lv, store.collect_grads(&g, &leaves))
        };
        let (_, g) = loss(&store);
        let mut probe = SimpleRng::new(10);
        let mut idxs: Vec<usize> = store.entries.iter().map(|e| e.offset + probe.below(e.rows * e.cols)).collect();
        let syn = store.entries.iter().find(|e| e.name == "ctm.syn.w").unwrap();
        for r in 0..syn.rows { idxs.push(syn.offset + r * syn.cols + syn.cols - 1); }
        let mut worst = 0.0f32;
        for i in idxs {
            let eps = 1e-3f32;
            let orig = store.data[i];
            store.data[i] = orig + eps;
            let (lp, _) = loss(&store);
            store.data[i] = orig - eps;
            let (lm, _) = loss(&store);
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
        // The input reaches its own row at that tick, not the other row.
        let mut e = Eager;
        let pe = store.lift(&mut e);
        let x = e.constant(Tensor::from_slice(&img, b * h * w, 2));
        let run = |e: &mut Eager, v: f32| { let tin = vec![Some(e.constant(Tensor::from_slice(&[v, 0.0], b, 1)))]; m.forward_driven(e, &pe, &x, b, h, w, &tin, None) };
        let (y0, y1) = (run(&mut e, 0.0), run(&mut e, 1.0));
        let oc = 6;
        assert_ne!(y0[0].0.data[..oc], y1[0].0.data[..oc]);
        assert_eq!(y0[0].0.data[oc..], y1[0].0.data[oc..]);
    }
}
