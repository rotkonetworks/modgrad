//! `Ctm<M>`: a compact CTM written once over [`Ops`], parameterised by its
//! [`WorkingMemory`]. `Ctm<NoMemory>` is the CTM; `Ctm<CmmMemory>` is the
//! Continuous Memory Machine. Everything except the memory is shared code,
//! so a comparison between the two measures the memory and nothing else.
//!
//! Per inner tick `t` (one input row `x_t [batch, d_in]` per tick):
//!   pre_t = GLU(W_s · [z_{t-1}; x_t] + b_s)            synapse  → [batch, d]
//!   A     ← push(pre_t), keep the last `M_S`            STM window
//!   Ã     = memory.update(A)  (every `cadence` ticks; else Ã = A)
//!   z_t   = NLM(Ã)   per-neuron 2-stage grouped GLU MLP over the window
//!   α     ← r ⊙ α + z[l] ⊙ z[r]                         sync, `SyncNorm::Linear`
//!   y_t   = W_o · α + b_o                                logits for tick t
//!
//! The synapse is a single gated linear layer rather than the U-Net of the
//! main CTM: both arms share it, and the question here is the memory.

use modgrad_autograd::{Ops, Tensor};
use modgrad_compute::neuron::SimpleRng;
use serde::{Deserialize, Serialize};

use super::memory::{Reset, WorkingMemory};
use super::params::{Init, ParamStore, P};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CtmCoreConfig {
    /// Input width per tick.
    pub d_in: usize,
    /// Neurons.
    pub d: usize,
    /// STM window length `M_S`.
    pub m_s: usize,
    /// NLM hidden width per neuron.
    pub nlm_hidden: usize,
    /// Sync pairs read out.
    pub n_sync: usize,
    pub out_dims: usize,
}

pub struct Ctm<M: WorkingMemory> {
    pub cfg: CtmCoreConfig,
    pub mem: M,
    syn_w: P, syn_b: P,
    z0: P, a0: P,
    nlm1_w: P, nlm1_b: P,
    nlm2_w: P, nlm2_b: P,
    decay: P,
    out_w: P, out_b: P,
    pairs_l: Vec<usize>,
    pairs_r: Vec<usize>,
}

impl<M: WorkingMemory> Ctm<M> {
    /// Register every parameter (core + memory) into `store`.
    pub fn build(cfg: CtmCoreConfig, mem_cfg: &M::Config, store: &mut ParamStore, rng: &mut SimpleRng) -> Self {
        let (d, di, ms, h, ns) = (cfg.d, cfg.d_in, cfg.m_s, cfg.nlm_hidden, cfg.n_sync);
        let syn_w = store.add("ctm.syn.w", 2 * d, d + di, Init::Normal(1.0 / ((d + di) as f32).sqrt()), rng);
        let syn_b = store.add("ctm.syn.b", 1, 2 * d, Init::Zeros, rng);
        let z0 = store.add("ctm.z0", 1, d, Init::Normal(0.1), rng);
        let a0 = store.add("ctm.a0", ms, d, Init::Normal(0.1), rng);
        let nlm1_w = store.add("ctm.nlm1.w", d, 2 * h * ms, Init::Normal(1.0 / (ms as f32).sqrt()), rng);
        let nlm1_b = store.add("ctm.nlm1.b", 1, d * 2 * h, Init::Zeros, rng);
        let nlm2_w = store.add("ctm.nlm2.w", d, 2 * h, Init::Normal(1.0 / (h as f32).sqrt()), rng);
        let nlm2_b = store.add("ctm.nlm2.b", 1, d * 2, Init::Zeros, rng);
        let decay = store.add("ctm.sync.decay", 1, ns, Init::Zeros, rng);
        let out_w = store.add("ctm.out.w", cfg.out_dims, ns, Init::Normal(1.0 / (ns as f32).sqrt()), rng);
        let out_b = store.add("ctm.out.b", 1, cfg.out_dims, Init::Zeros, rng);
        let pairs_l = (0..ns).map(|_| (rng.next_u64() % d as u64) as usize).collect();
        let pairs_r = (0..ns).map(|_| (rng.next_u64() % d as u64) as usize).collect();
        let mem = M::build(mem_cfg, d, ms, store, rng);
        Ctm { cfg, mem, syn_w, syn_b, z0, a0, nlm1_w, nlm1_b, nlm2_w, nlm2_b, decay, out_w, out_b, pairs_l, pairs_r }
    }

    /// Run one episode. `xs[t]` is the input at tick `t` (`[batch, d_in]`);
    /// returns logits per tick (`[batch, out_dims]`).
    pub fn forward<O: Ops>(&self, o: &mut O, p: &[O::Val], xs: &[O::Val], batch: usize, reset: &Reset<'_>) -> Vec<O::Val> {
        let (d, ms, h) = (self.cfg.d, self.cfg.m_s, self.cfg.nlm_hidden);
        let mut mstate = self.mem.init(o, p, batch, reset);
        let mut z = o.repeat_rows(&p[self.z0.0], batch);
        let mut stm: Vec<O::Val> = (0..ms)
            .map(|t| { let row = o.slice_rows(&p[self.a0.0], t, 1); o.repeat_rows(&row, batch) })
            .collect();
        let r = o.exp_neg_clamp(&p[self.decay.0], 0.0, 15.0);
        let mut alpha: Option<O::Val> = None;
        let cadence = self.mem.cadence().get() as usize;
        let mut out = Vec::with_capacity(xs.len());
        for (t, x) in xs.iter().enumerate() {
            let zx = o.hcat(&z, x);
            let s = o.linear(&zx, &p[self.syn_w.0], None);
            let s = o.bias_add(&s, &p[self.syn_b.0]);
            let pre = o.grouped_glu(&s, 1, d);
            stm.remove(0);
            stm.push(pre);
            let read = if t % cadence == 0 {
                self.mem.update(o, p, &mut mstate, &stm, batch, None)
            } else {
                stm.clone()
            };
            // [batch, M_S·d] time-major → [batch, d·M_S] neuron-major.
            let mut win = read[0].clone();
            for v in &read[1..] { win = o.hcat(&win, v); }
            let win = o.permute4(&win, [batch, ms, d, 1], [0, 2, 1, 3]);
            let win = o.reshape(&win, batch, d * ms);
            let h1 = o.grouped_linear(&win, &p[self.nlm1_w.0], &p[self.nlm1_b.0], d, ms, 2 * h);
            let h1 = o.grouped_glu(&h1, d, h);
            let h2 = o.grouped_linear(&h1, &p[self.nlm2_w.0], &p[self.nlm2_b.0], d, h, 2);
            z = o.grouped_glu(&h2, d, 1);
            let zl = o.gather_cols(&z, &self.pairs_l);
            let zr = o.gather_cols(&z, &self.pairs_r);
            let prod = o.mul(&zl, &zr);
            alpha = Some(match alpha {
                None => prod,
                Some(a) => { let ra = o.mul_row(&a, &r); o.add(&ra, &prod) }
            });
            let y = o.linear(alpha.as_ref().unwrap(), &p[self.out_w.0], Some(&p[self.out_b.0]));
            out.push(y);
        }
        out
    }

    /// Convenience: lift a `[batch, d_in]` host slice as a constant input.
    pub fn input<O: Ops>(o: &mut O, data: &[f32], batch: usize, d_in: usize) -> O::Val {
        o.constant(Tensor::from_slice(data, batch, d_in))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cmm::memory::{CmmConfig, CmmMemory, NoMemory};
    use modgrad_autograd::{Eager, Tape};

    fn cfg() -> CtmCoreConfig {
        CtmCoreConfig { d_in: 3, d: 8, m_s: 3, nlm_hidden: 2, n_sync: 12, out_dims: 3 }
    }

    fn inputs(batch: usize, ticks: usize, d_in: usize) -> Vec<Vec<f32>> {
        (0..ticks).map(|t| (0..batch * d_in).map(|i| ((t * 31 + i * 7) as f32 * 0.37).sin()).collect()).collect()
    }

    /// Loss = mean CE of every tick against fixed targets, on a tape.
    fn loss_and_grads<M: WorkingMemory>(m: &Ctm<M>, store: &ParamStore, xs: &[Vec<f32>], batch: usize)
        -> (f32, Vec<f32>)
    {
        let mut t = Tape::new();
        let leaves = store.lift_tape(&mut t);
        let xv: Vec<_> = xs.iter().map(|x| Ctm::<M>::input(&mut t, x, batch, m.cfg.d_in)).collect();
        let ys = m.forward(&mut t, &leaves, &xv, batch, &Reset::Learned);
        let mut total = None;
        for (k, y) in ys.iter().enumerate() {
            let tg: Vec<usize> = (0..batch).map(|b| (b + k) % m.cfg.out_dims).collect();
            let l = t.softmax_cross_entropy(*y, tg);
            total = Some(match total { None => l, Some(a) => t.add(a, l) });
        }
        let root = total.unwrap();
        let loss = t.vals[root.0].data[0];
        let g = t.backward(root);
        (loss, store.collect_grads(&g, &leaves))
    }

    #[test]
    fn eager_and_tape_forward_agree() {
        let mut rng = SimpleRng::new(1);
        let mut store = ParamStore::new();
        let m: Ctm<CmmMemory> = Ctm::build(cfg(), &CmmConfig { m_l: 2, blocks: 1, heads: 2, ..Default::default() }, &mut store, &mut rng);
        // Give the zero-init residual gates a value so the memory actually acts.
        for e in &store.entries.clone() { if e.name.ends_with("gamma") { store.data[e.offset] = 0.5; } }
        let xs = inputs(2, 5, 3);
        let mut ea = Eager;
        let pe = store.lift(&mut ea);
        let xe: Vec<_> = xs.iter().map(|x| Ctm::<CmmMemory>::input(&mut ea, x, 2, 3)).collect();
        let ye = m.forward(&mut ea, &pe, &xe, 2, &Reset::Learned);
        let mut t = Tape::new();
        let pt = store.lift_tape(&mut t);
        let xt: Vec<_> = xs.iter().map(|x| Ctm::<CmmMemory>::input(&mut t, x, 2, 3)).collect();
        let yt = m.forward(&mut t, &pt, &xt, 2, &Reset::Learned);
        for (a, b) in ye.iter().zip(&yt) {
            assert_eq!(a.data, t.vals[b.0].data);
        }
    }

    /// Finite-difference check through the whole episode, CTM and CMM params.
    #[test]
    fn gradients_match_finite_differences() {
        fn check<M: WorkingMemory>(mem_cfg: &M::Config, gate: bool) {
            let mut rng = SimpleRng::new(2);
            let mut store = ParamStore::new();
            let m: Ctm<M> = Ctm::build(cfg(), mem_cfg, &mut store, &mut rng);
            if gate { for e in &store.entries.clone() { if e.name.ends_with("gamma") { store.data[e.offset] = 0.5; } } }
            let xs = inputs(2, 4, 3);
            let (_, g) = loss_and_grads(&m, &store, &xs, 2);
            let mut probe = SimpleRng::new(3);
            let mut worst = 0.0f32;
            for _ in 0..40 {
                let i = (probe.next_u64() % store.data.len() as u64) as usize;
                // 1e-3: `cmm.b0` (~0.01) and the zero-init sink pass through
                // layer norm near zero variance, so 1e-2 is all curvature
                // (b0[6]: fd 0.26 at 1e-2, 0.80 at 3e-3, matches 0.86 at 1e-3).
                let eps = 1e-3f32;
                let orig = store.data[i];
                store.data[i] = orig + eps;
                let (lp, _) = loss_and_grads(&m, &store, &xs, 2);
                store.data[i] = orig - eps;
                let (lm, _) = loss_and_grads(&m, &store, &xs, 2);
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
        check::<NoMemory>(&(), false);
        check::<CmmMemory>(&CmmConfig { m_l: 2, blocks: 1, heads: 2, ..Default::default() }, true);
    }
}
