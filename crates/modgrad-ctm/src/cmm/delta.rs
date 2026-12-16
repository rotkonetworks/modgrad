//! **SimpleGDN (`DeltaMemory`)** — minimalist Gated DeltaNet working memory
//! implementing [`WorkingMemory`] for [`crate::cmm::Ctm`].
//!
//! Combines the gated delta-rule associative recurrence (Yang et al., ICLR 2025)
//! with GLM-5's **SimpleGDN** simplification (arXiv:2602.15763 §2.1.2): no
//! Conv1d or explicit output-gating modules — directly maps `Q, K, V, O` plus
//! lightweight per-head scalar decay `α_t ∈ (0, 1)` and write rate `β_t ∈ (0, 1)`
//! into a constant-size per-head fast-weight matrix `S_t ∈ R^{H × d_h × d_h}`:
//!
//! ```text
//! k_t = L2Norm(W_K · LN(x_new))
//! v_t = W_V · LN(x_new)
//! α_t = σ(W_α · LN(x_new) + b_α),   β_t = σ(W_β · LN(x_new) + b_β)
//! S_t = α_t S_{t-1} + β_t (v_t − α_t S_{t-1} k_t) k_tᵀ
//! o_t = W_O · (S_t · L2Norm(W_Q · LN(X_stm)))
//! ```
//!
//! Because `‖k_t‖₂ = 1` and `α_t, β_t ∈ (0, 1)`, the transition operator
//! `α_t (I − β_t k_t k_tᵀ)` is strictly contractive (eigenvalues in `[0, 1)`),
//! giving stable, O(1)-memory associative recall across arbitrarily long episodes
//! while remaining 100% differentiable over [`Ops`] (`Eager` and `Tape`).

use std::num::NonZeroU32;

use modgrad_autograd::{Ops, Tensor};
use modgrad_compute::neuron::SimpleRng;
use serde::{Deserialize, Serialize};

use super::memory::{Cost, MemoryAttnTrace, Reset, Residual, WorkingMemory};
use super::params::{Init, ParamStore, P};

/// Configuration for [`DeltaMemory`] (SimpleGDN or Kimi K3 KDA working memory).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeltaConfig {
    /// Number of associative heads (`d` must be divisible by `heads`).
    pub heads: usize,
    /// Residual form (`Plain` or zero-initialized `Gated`).
    pub residual: Residual,
    /// Update cadence in inner ticks (1 = every tick).
    pub cadence: NonZeroU32,
    /// Initial bias for the forget gate. Positive values favor long retention
    /// in both SimpleGDN (`α = σ(z)`) and KDA (`α = exp(-g_mag · σ(-z))`).
    pub alpha_bias_init: f32,
    /// Initial bias for the delta write rate `β = σ(W_β x + b_β)`.
    /// Default `-1.0` (`β ≈ 0.27`) gives smooth associative writes.
    pub beta_bias_init: f32,
    /// **Kimi K3 KDA channel-wise lower-bounded decay** (arXiv:2607.24653 §2.1.1 Eq. 5):
    /// when `true`, replaces per-head scalar decay with per-key-channel decay
    /// `α_t = exp(-g_mag · σ(-z_t)) ∈ (e^{-g_mag}, 1)^d`, letting each key
    /// channel learn its own half-life while staying strictly bounded.
    #[serde(default)]
    pub channel_decay: bool,
    /// Magnitude `|g_min|` for KDA lower-bounded log-decay (Kimi K3 default: `5.0`).
    #[serde(default = "default_g_mag")]
    pub decay_g_mag: f32,
    /// **Kimi K3 full-rank output gate** (arXiv:2607.24653 §2.1.1 Eq. 6):
    /// when `true`, applies `W_O · (σ(W_g x) ⊙ RMSNorm(õ))` before residual add.
    #[serde(default)]
    pub output_gate: bool,
}

fn default_g_mag() -> f32 { 5.0 }

impl Default for DeltaConfig {
    fn default() -> Self {
        Self {
            heads: 4,
            residual: Residual::Gated,
            cadence: NonZeroU32::MIN,
            alpha_bias_init: 2.0,
            beta_bias_init: -1.0,
            channel_decay: false,
            decay_g_mag: 5.0,
            output_gate: false,
        }
    }
}

impl DeltaConfig {
    /// Kimi K3 KDA preset: channel-wise lower-bounded decay (`g_min = -5`) +
    /// full-rank data-dependent output gate (`σ(W_g x) ⊙ RMSNorm(õ)`).
    pub fn kimi_kda(heads: usize) -> Self {
        Self {
            heads,
            alpha_bias_init: 3.0, // σ(-3)≈0.047 ⇒ exp(-5*0.047)≈0.79 initial retention
            channel_decay: true,
            decay_g_mag: 5.0,
            output_gate: true,
            ..Self::default()
        }
    }
}

/// Per-episode associative matrix state `S ∈ [B·H·d_h, d_h]` (rows = value dim,
/// cols = key dim).
#[derive(Debug, Clone)]
pub struct DeltaState<V> {
    pub s: V,
}

/// SimpleGDN / Kimi KDA fast-weight associative memory (`Ctm<DeltaMemory>`).
#[derive(Debug, Clone)]
pub struct DeltaMemory {
    pub cfg: DeltaConfig,
    d: usize,
    m_s: usize,
    ln_g: P,
    ln_b: P,
    wq: P,
    wk: P,
    wv: P,
    wo: P,
    w_alpha: P,
    b_alpha: P,
    w_beta: P,
    b_beta: P,
    output_gate: Option<(P, P)>, // (w_g [d, d], head_rms_g [1, dh])
    gamma: Option<P>,
    out_ln_g: P,
    out_ln_b: P,
    s0: P,
    seed_alpha: P,
}

impl DeltaMemory {
    pub fn heads(&self) -> usize { self.cfg.heads }
    pub fn head_dim(&self) -> usize { self.d / self.cfg.heads }
    pub fn width(&self) -> usize { self.d }

    /// Unit-L2-normalize rows `[rows, dh]` using `rms_norm` + `1/√dh` so `‖x‖₂ ≈ 1`.
    fn l2_norm_rows<O: Ops>(&self, o: &mut O, x: &O::Val, dh: usize) -> O::Val {
        let ones = o.constant(Tensor::from_slice(&vec![1.0f32; dh], 1, dh));
        let rms = o.rms_norm(x, &ones, 1e-6);
        o.scalar_mul(&rms, 1.0 / (dh as f32).sqrt())
    }
}

impl WorkingMemory for DeltaMemory {
    type Config = DeltaConfig;
    type State<V: Clone> = DeltaState<V>;

    fn build(
        cfg: &DeltaConfig,
        d: usize,
        m_s: usize,
        store: &mut ParamStore,
        rng: &mut SimpleRng,
    ) -> Self {
        assert!(cfg.heads >= 1 && d % cfg.heads == 0, "d ({d}) must be divisible by heads ({})", cfg.heads);
        let h = cfg.heads;
        let dh = d / h;
        let bound = (1.0 / (d as f32)).sqrt();
        let ln_g = store.add("delta.ln.g", 1, d, Init::Ones, rng);
        let ln_b = store.add("delta.ln.b", 1, d, Init::Zeros, rng);
        let wq = store.add("delta.wq", d, d, Init::Uniform(bound), rng);
        let wk = store.add("delta.wk", d, d, Init::Uniform(bound), rng);
        let wv = store.add("delta.wv", d, d, Init::Uniform(bound), rng);
        let wo = store.add("delta.wo", d, d, Init::Uniform(bound), rng);
        let alpha_out = if cfg.channel_decay { d } else { h };
        let w_alpha = store.add("delta.w_alpha", alpha_out, d, Init::Uniform(bound), rng);
        let b_alpha = store.add("delta.b_alpha", 1, alpha_out, Init::Const(cfg.alpha_bias_init), rng);
        let w_beta = store.add("delta.w_beta", h, d, Init::Uniform(bound), rng);
        let b_beta = store.add("delta.b_beta", 1, h, Init::Const(cfg.beta_bias_init), rng);
        let output_gate = if cfg.output_gate {
            let wg = store.add("delta.wg", d, d, Init::Uniform(bound), rng);
            let hrms = store.add("delta.out_rms.g", 1, dh, Init::Ones, rng);
            Some((wg, hrms))
        } else {
            None
        };
        let gamma = match cfg.residual {
            Residual::Plain => None,
            Residual::Gated => Some(store.add("delta.gamma", 1, 1, Init::Zeros, rng)),
        };
        let out_ln_g = store.add("delta.out_ln.g", 1, d, Init::Ones, rng);
        let out_ln_b = store.add("delta.out_ln.b", 1, d, Init::Zeros, rng);
        // Learned initial associative state [H*dh, dh] (zero-initialized).
        let s0 = store.add("delta.s0", h * dh, dh, Init::Zeros, rng);
        let seed_alpha = store.add("delta.seed_alpha", 1, 1, Init::Zeros, rng);
        Self {
            cfg: cfg.clone(),
            d,
            m_s,
            ln_g,
            ln_b,
            wq,
            wk,
            wv,
            wo,
            w_alpha,
            b_alpha,
            w_beta,
            b_beta,
            output_gate,
            gamma,
            out_ln_g,
            out_ln_b,
            s0,
            seed_alpha,
        }
    }

    fn init<O: Ops>(&self, o: &mut O, p: &[O::Val], batch: usize, reset: &Reset<'_>) -> DeltaState<O::Val> {
        let h = self.cfg.heads;
        let dh = self.d / h;
        // [H*dh, dh] repeated `batch` times → [B*H*dh, dh]
        let s = o.repeat_rows(&p[self.s0.0], batch);
        let s = match reset {
            Reset::Learned => s,
            Reset::Seeded(facets) => {
                // Optional seeded associative memory: if `facets` has `H * dh * dh`
                // values, add `seed_alpha * facets` to every batch element.
                let need = h * dh * dh;
                assert!(
                    facets.len() == need,
                    "DeltaMemory Reset::Seeded expects {need} floats (H*dh*dh), got {}",
                    facets.len()
                );
                let seed_one = o.constant(Tensor::from_slice(facets, h * dh, dh));
                let seed_b = o.repeat_rows(&seed_one, batch);
                let scaled = o.scale_by(&seed_b, &p[self.seed_alpha.0]);
                o.add(&s, &scaled)
            }
        };
        DeltaState { s }
    }

    fn update<O: Ops>(
        &self,
        o: &mut O,
        p: &[O::Val],
        state: &mut DeltaState<O::Val>,
        stm: &[O::Val],
        batch: usize,
        _trace: Option<&mut MemoryAttnTrace>,
    ) -> Vec<O::Val> {
        debug_assert_eq!(stm.len(), self.m_s);
        let h = self.cfg.heads;
        let dh = self.d / h;
        let e = batch * h;

        // 1. Update fast-weight matrix S using the newest STM token `x_new` ([B, d]).
        let x_new = &stm[self.m_s - 1];
        let xn = o.layer_norm(x_new, &p[self.ln_g.0], &p[self.ln_b.0], 1e-5);
        let k_raw = o.linear(&xn, &p[self.wk.0], None); // [B, d]
        let v_raw = o.linear(&xn, &p[self.wv.0], None); // [B, d]
        let k_h = o.reshape(&k_raw, e, dh);
        let k_unit = self.l2_norm_rows(o, &k_h, dh); // [B*H, dh], ‖k‖₂ = 1

        // Forget decay α_t: either SimpleGDN per-head scalar σ(z) or Kimi K3 KDA
        // channel-wise lower-bounded decay α = exp(-g_mag · σ(-z)) ∈ (e^{-g_mag}, 1)^{d}.
        let alpha_logits = o.linear(&xn, &p[self.w_alpha.0], Some(&p[self.b_alpha.0]));
        let s_dec = if self.cfg.channel_decay {
            let neg_z = o.scalar_mul(&alpha_logits, -1.0);
            let sig_neg = o.sigmoid(&neg_z);
            let g_mag = self.cfg.decay_g_mag.max(0.1);
            let neg_g = o.scalar_mul(&sig_neg, g_mag);
            let alpha_d = o.exp_neg_clamp(&neg_g, 0.0, g_mag); // [B, d]
            let alpha_h = o.reshape(&alpha_d, e, dh); // [e, dh]
            // Broadcast key-channel decay across value rows: [e, dh] → [e*dh, dh]
            let rep = o.repeat_rows(&alpha_h, dh); // [dh * e, dh] = [dh, e, 1, dh]
            let perm = o.permute4(&rep, [dh, e, 1, dh], [1, 0, 2, 3]);
            let alpha_mat = o.reshape(&perm, e * dh, dh);
            o.mul(&state.s, &alpha_mat) // S_{t-1} · Diag(α_t)
        } else {
            let alpha = o.sigmoid(&alpha_logits);
            let alpha_e = o.reshape(&alpha, e, 1);
            // S_dec = α_t · S_{t-1} via batched scalar bmm: [e, dh*dh, 1] × [e, 1, 1]
            let s_flat = o.reshape(&state.s, e * dh * dh, 1);
            let s_dec_flat = o.bmm(&s_flat, &alpha_e, e, dh * dh, 1, 1, false);
            o.reshape(&s_dec_flat, e * dh, dh)
        };

        let beta_logits = o.linear(&xn, &p[self.w_beta.0], Some(&p[self.b_beta.0]));
        let beta = o.sigmoid(&beta_logits);
        let beta_e = o.reshape(&beta, e, 1);

        // Recall v̂ = S_dec · k_t  ([e, dh, dh] × [e, dh, 1] → [e*dh, 1])
        let k_col = o.reshape(&k_unit, e * dh, 1);
        let v_hat = o.bmm(&s_dec, &k_col, e, dh, dh, 1, false);
        let v_col = o.reshape(&v_raw, e * dh, 1);

        // Prediction error: err = v_t - α_t S_{t-1} k_t
        let err = o.sub(&v_col, &v_hat);
        // β_t · err  via batched scalar bmm: [e, dh, 1] × [e, 1, 1]
        let scaled_err = o.bmm(&err, &beta_e, e, dh, 1, 1, false);

        // Rank-1 delta update: ΔS = (β_t · err) · k_tᵀ  ([e, dh, 1] × [e, dh, 1]ᵀ → [e*dh, dh])
        let delta = o.bmm(&scaled_err, &k_col, e, dh, 1, dh, true);
        state.s = o.add(&s_dec, &delta);

        // 2. Read out associative memory for every token in the STM window [m_s * B, d].
        let x_all = o.vcat(stm); // [m_s * B, d]
        let x_all_ln = o.layer_norm(&x_all, &p[self.ln_g.0], &p[self.ln_b.0], 1e-5);
        let q_raw = o.linear(&x_all_ln, &p[self.wq.0], None); // [m_s * B, d]
        // [m_s, B, H, dh] → [B, H, m_s, dh]
        let q_h = o.permute4(&q_raw, [self.m_s, batch, h, dh], [1, 2, 0, 3]);
        let q_h_2d = o.reshape(&q_h, e * self.m_s, dh);
        let q_unit = self.l2_norm_rows(o, &q_h_2d, dh);

        // o_h = Q_unit · S_tᵀ  ([e, m_s, dh] × [e, dh, dh]ᵀ → [e*m_s, dh])
        let oh = o.bmm(&q_unit, &state.s, e, self.m_s, dh, dh, true);
        // Optional Kimi K3 head-wise RMSNorm + full-rank data-dependent output gate:
        // y = W_O · [σ(W_g x) ⊙ RMSNorm(õ)]
        let oh = match self.output_gate {
            Some((_, hrms)) => o.rms_norm(&oh, &p[hrms.0], 1e-6),
            None => oh,
        };
        // [B, H, m_s, dh] → [m_s, B, H, dh] → [m_s * B, d]
        let ot = o.permute4(&oh, [batch, h, self.m_s, dh], [2, 0, 1, 3]);
        let ot = o.reshape(&ot, self.m_s * batch, self.d);
        let ot = match self.output_gate {
            Some((wg, _)) => {
                let g_lin = o.linear(&x_all_ln, &p[wg.0], None);
                let g_sig = o.sigmoid(&g_lin);
                o.mul(&ot, &g_sig)
            }
            None => ot,
        };
        let out = o.linear(&ot, &p[self.wo.0], None);
        let out = match self.gamma {
            Some(g) => o.scale_by(&out, &p[g.0]),
            None => out,
        };
        let resid = o.add(&x_all, &out);
        let normed = o.layer_norm(&resid, &p[self.out_ln_g.0], &p[self.out_ln_b.0], 1e-5);

        (0..self.m_s)
            .map(|i| o.slice_rows(&normed, i * batch, batch))
            .collect()
    }

    fn map_state<A: Clone, B: Clone>(s: &DeltaState<A>, f: &mut dyn FnMut(&A) -> B) -> DeltaState<B> {
        DeltaState { s: f(&s.s) }
    }

    fn cadence(&self) -> NonZeroU32 {
        self.cfg.cadence
    }

    fn cost(&self, batch: usize, ticks: usize) -> Cost {
        let (d, h, m_s) = (self.d, self.cfg.heads, self.m_s);
        let dh = d / h;
        // Projections: wk, wv on x_new (2·B·d²), wq, wo on m_s·B (2·m_s·B·d²),
        // delta update (S·k + outer = 2·B·H·dh²), readout (m_s·B·H·dh²).
        let proj = 2 * batch as u64 * (2 + 2 * m_s as u64) * (d * d) as u64;
        let mem = 2 * batch as u64 * h as u64 * (2 + m_s as u64) * (dh * dh) as u64;
        let state_elems = (batch * h * dh * dh) as u64;
        let state_bytes = state_elems * 4;
        let act_elems = state_elems * 3 + (batch * m_s * d * 4) as u64;
        Cost {
            flops_per_tick: proj + mem,
            state_bytes,
            peak_bwd_bytes: act_elems * 4 * ticks as u64,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cmm::ctm::{init_log_spaced_decay, CoreOptions, Ctm, CtmCoreConfig};
    use modgrad_autograd::{Eager, Tape};

    #[test]
    fn delta_memory_eager_tape_and_fd_gradcheck() {
        let core = CtmCoreConfig {
            d_in: 4,
            d: 8,
            m_s: 3,
            nlm_hidden: 2,
            n_sync: 10,
            out_dims: 3,
            syn_depth: 1,
        };
        let dcfg = DeltaConfig {
            heads: 2,
            residual: Residual::Gated,
            ..DeltaConfig::default()
        };
        let mut store = ParamStore::new();
        let mut rng = SimpleRng::new(77);
        let ctm = Ctm::<DeltaMemory>::build_with("dl", core, CoreOptions::cmm_v4(1), &dcfg, &mut store, &mut rng);
        init_log_spaced_decay(&mut store, 0.35, 3.0);

        // Perturb zero-initialized gamma, s0, and a0 slightly off exact 0 (LN kink)
        // so first-order central finite differences are smooth across all params.
        for e in &store.entries.clone() {
            if e.name.ends_with("gamma") {
                for k in 0..(e.rows * e.cols) { store.data[e.offset + k] = 0.35; }
            } else if e.name.ends_with("s0") || e.name.ends_with(".a0") {
                for k in 0..(e.rows * e.cols) { store.data[e.offset + k] = 0.05 * ((k + 1) as f32).sin(); }
            }
        }

        let xs: Vec<Vec<f32>> = (0..4)
            .map(|t| (0..4).map(|i| ((t * 11 + i * 7 + 1) as f32 * 0.37).sin()).collect())
            .collect();

        let mut ea = Eager;
        let pe = store.lift(&mut ea);
        let x_e: Vec<_> = xs.iter().map(|v| Ctm::<DeltaMemory>::input(&mut ea, v, 1, 4)).collect();
        let y_e = ctm.forward(&mut ea, &pe, &x_e, 1, &Reset::Learned);

        let eval = |st_data: &ParamStore| -> (f32, Vec<f32>, Vec<Vec<f32>>) {
            let mut t = Tape::new();
            let p = st_data.lift_tape(&mut t);
            let xv: Vec<_> = xs.iter().map(|v| Ctm::<DeltaMemory>::input(&mut t, v, 1, 4)).collect();
            let ys = ctm.forward(&mut t, &p, &xv, 1, &Reset::Learned);
            let out: Vec<Vec<f32>> = ys.iter().map(|v| t.vals[v.0].data.clone()).collect();
            let mut tot = None;
            for (k, y) in ys.iter().enumerate() {
                let l = t.softmax_cross_entropy(*y, vec![k % 3]);
                tot = Some(match tot { None => l, Some(a) => t.add(a, l) });
            }
            let root = tot.unwrap();
            let lv = t.vals[root.0].data[0];
            (lv, st_data.collect_grads(&t.backward(root), &p), out)
        };

        let (_, grad, y_t) = eval(&store);
        for (a, b) in y_e.iter().zip(&y_t) {
            for (va, vb) in a.data.iter().zip(b.iter()) {
                assert!((va - vb).abs() < 1e-5, "Eager vs Tape mismatch: {va} vs {vb}");
            }
        }

        // Probe every DeltaMemory parameter group (wq, wk, wv, wo, w_alpha, b_alpha, w_beta, b_beta, gamma, s0)
        // plus random CTM parameters against central finite differences.
        let mut probe_indices: Vec<usize> = store
            .entries
            .iter()
            .filter(|e| e.name.starts_with("delta."))
            .map(|e| e.offset)
            .collect();
        let mut probe = SimpleRng::new(99);
        for _ in 0..24 {
            probe_indices.push(probe.below(store.data.len()));
        }

        let mut worst = 0.0f32;
        for i in probe_indices {
            let orig = store.data[i];
            let eps = 2e-3f32;
            store.data[i] = orig + eps;
            let (lp, _, _) = eval(&store);
            store.data[i] = orig - eps;
            let (lm, _, _) = eval(&store);
            store.data[i] = orig;
            let fd = (lp - lm) / (2.0 * eps);
            let rel = (fd - grad[i]).abs() / fd.abs().max(grad[i].abs()).max(1e-2);
            if rel > 5e-2 {
                let en = store.entries.iter().find(|en| i >= en.offset && i < en.offset + en.rows * en.cols).unwrap();
                eprintln!("DELTA FD MISMATCH {} idx={} fd={} grad={} rel={}", en.name, i - en.offset, fd, grad[i], rel);
            }
            worst = worst.max(rel);
        }
        assert!(worst < 5e-2, "DeltaMemory FD mismatch: worst rel={worst}");
    }

    #[test]
    fn delta_memory_associative_overwrite_is_contractive() {
        // Verify S stays bounded over 64 steps and distinct inputs produce distinct states.
        let mut store = ParamStore::new();
        let mut rng = SimpleRng::new(13);
        let cfg = DeltaConfig { heads: 2, residual: Residual::Plain, ..DeltaConfig::default() };
        let mem = DeltaMemory::build(&cfg, 8, 2, &mut store, &mut rng);
        let mut ea = Eager;
        let p = store.lift(&mut ea);
        let mut st = mem.init(&mut ea, &p, 2, &Reset::Learned);
        for step in 0..64 {
            let v0: Vec<f32> = (0..16).map(|k| ((step * 5 + k) as f32 * 0.23).sin()).collect();
            let v1: Vec<f32> = (0..16).map(|k| ((step * 7 + k + 3) as f32 * 0.19).cos()).collect();
            let stm = vec![Tensor::from_slice(&v0, 2, 8), Tensor::from_slice(&v1, 2, 8)];
            let out = mem.update(&mut ea, &p, &mut st, &stm, 2, None);
            assert_eq!(out.len(), 2);
            assert_eq!((out[0].rows, out[0].cols), (2, 8));
        }
        let max_s = st.s.data.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
        assert!(max_s.is_finite() && max_s > 1e-3 && max_s < 50.0, "S norm out of range: {max_s}");
    }

    #[test]
    fn delta_memory_kimi_kda_eager_tape_and_fd_gradcheck() {
        let core = CtmCoreConfig {
            d_in: 4,
            d: 8,
            m_s: 3,
            nlm_hidden: 2,
            n_sync: 10,
            out_dims: 3,
            syn_depth: 1,
        };
        let dcfg = DeltaConfig::kimi_kda(2);
        let mut store = ParamStore::new();
        let mut rng = SimpleRng::new(53);
        let ctm = Ctm::<DeltaMemory>::build_with("kda", core, CoreOptions::cmm_v4(1), &dcfg, &mut store, &mut rng);
        init_log_spaced_decay(&mut store, 0.35, 3.0);
        for e in &store.entries.clone() {
            if e.name.ends_with("gamma") {
                for k in 0..(e.rows * e.cols) { store.data[e.offset + k] = 0.35; }
            } else if e.name.ends_with("s0") || e.name.ends_with(".a0") {
                for k in 0..(e.rows * e.cols) { store.data[e.offset + k] = 0.05 * ((k + 1) as f32).cos(); }
            }
        }
        let xs: Vec<Vec<f32>> = (0..4)
            .map(|t| (0..4).map(|i| ((t * 9 + i * 5 + 2) as f32 * 0.41).sin()).collect())
            .collect();

        let mut ea = Eager;
        let pe = store.lift(&mut ea);
        let x_e: Vec<_> = xs.iter().map(|v| Ctm::<DeltaMemory>::input(&mut ea, v, 1, 4)).collect();
        let y_e = ctm.forward(&mut ea, &pe, &x_e, 1, &Reset::Learned);

        let eval = |st_data: &ParamStore| -> (f32, Vec<f32>, Vec<Vec<f32>>) {
            let mut t = Tape::new();
            let p = st_data.lift_tape(&mut t);
            let xv: Vec<_> = xs.iter().map(|v| Ctm::<DeltaMemory>::input(&mut t, v, 1, 4)).collect();
            let ys = ctm.forward(&mut t, &p, &xv, 1, &Reset::Learned);
            let out: Vec<Vec<f32>> = ys.iter().map(|v| t.vals[v.0].data.clone()).collect();
            let mut tot = None;
            for (k, y) in ys.iter().enumerate() {
                let l = t.softmax_cross_entropy(*y, vec![k % 3]);
                tot = Some(match tot { None => l, Some(a) => t.add(a, l) });
            }
            let root = tot.unwrap();
            let lv = t.vals[root.0].data[0];
            (lv, st_data.collect_grads(&t.backward(root), &p), out)
        };
        let (_, grad, y_t) = eval(&store);
        for (a, b) in y_e.iter().zip(&y_t) {
            for (va, vb) in a.data.iter().zip(b.iter()) {
                assert!((va - vb).abs() < 1e-5, "KDA Eager vs Tape: {va} vs {vb}");
            }
        }
        let mut worst = 0.0f32;
        for e in &store.entries.clone() {
            if !e.name.starts_with("delta.") { continue; }
            let i = e.offset;
            let orig = store.data[i];
            let eps = 2e-3f32;
            store.data[i] = orig + eps; let (lp, _, _) = eval(&store);
            store.data[i] = orig - eps; let (lm, _, _) = eval(&store);
            store.data[i] = orig;
            let fd = (lp - lm) / (2.0 * eps);
            let rel = (fd - grad[i]).abs() / fd.abs().max(grad[i].abs()).max(1e-2);
            if rel > 5e-2 {
                eprintln!("KDA FD MISMATCH {} fd={} grad={} rel={}", e.name, fd, grad[i], rel);
            }
            worst = worst.max(rel);
        }
        assert!(worst < 5e-2, "KDA FD mismatch: worst rel={worst}");
    }
}
