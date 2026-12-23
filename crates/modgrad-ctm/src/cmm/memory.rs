//! Working memory: what runs between the CTM's STM write and its NLM read.
//!
//! [`WorkingMemory`] is the composition point: `Ctm<M>` calls `update` once
//! per inner tick (subject to the cadence) with the raw STM window and feeds
//! the NLMs whatever it returns. [`NoMemory`] returns the window unchanged,
//! so `Ctm<NoMemory>` IS the CTM. [`CmmMemory`] is the Continuous Memory
//! Machine's long-term store (Regan et al., arXiv 2610.07907, §3.2 and
//! App. A.1): a matrix LTM `B` jointly updated with the STM by `J` pre-norm,
//! bias-free transformer blocks over `[sink; B; A]`.
//!
//! The LTM bank lives in the per-episode `State`, never in the weights;
//! [`Reset`] is the explicit episode-start policy.

use std::num::NonZeroU32;

use modgrad_autograd::{Ops, Tensor};
use modgrad_compute::neuron::SimpleRng;
use serde::{Deserialize, Serialize};

use super::attn_res::{situ_glu, AttnRes};
use super::episodic::{pack, Episode, EpisodicStore};
use super::params::{Init, ParamStore, P};

/// Episode-start policy for the LTM bank.
#[derive(Debug, Clone)]
pub enum Reset<'a> {
    /// `B ← B0` (learned initial bank).
    Learned,
    /// `B ← B0 + α · facets`, `α` a learned scalar initialised to 0, so a
    /// seeded reset starts out identical to [`Reset::Learned`]. `facets` is
    /// `[k × d]`, `k ≤ M_L` rows (the hook for `EpisodeStore` recall).
    Seeded(&'a [f32]),
}

/// Analytic cost of one inner tick (see `Ctm::cost`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Cost {
    /// Multiply-adds ×2 per inner tick, for the whole batch.
    pub flops_per_tick: u64,
    /// Bytes of recurrent state carried between ticks, whole batch.
    pub state_bytes: u64,
    /// Bytes of activations retained for backward over `ticks` ticks
    /// (tape values; gradient buffers double it at the peak).
    pub peak_bwd_bytes: u64,
}

impl std::ops::Add for Cost {
    type Output = Cost;
    fn add(self, o: Cost) -> Cost {
        Cost {
            flops_per_tick: self.flops_per_tick + o.flops_per_tick,
            state_bytes: self.state_bytes + o.state_bytes,
            peak_bwd_bytes: self.peak_bwd_bytes + o.peak_bwd_bytes,
        }
    }
}

/// Per-block attention probabilities of one memory update, recorded when a
/// trace is requested: each entry is `[batch·heads·S, S]` (rows = queries).
#[derive(Debug, Clone, Default)]
pub struct MemoryAttnTrace {
    pub blocks: Vec<Tensor>,
    pub batch: usize,
    pub heads: usize,
    pub m_l: usize,
    pub m_s: usize,
}

/// A memory that reads and rewrites the CTM's short-term window.
///
/// Token layout everywhere: token-major, `[tokens·batch, d]`; the STM is a
/// `Vec` of `M_S` values `[batch, d]`, oldest first.
pub trait WorkingMemory {
    /// Construction-time configuration.
    type Config: Clone;
    /// Per-episode state, generic over the backend value type.
    type State<V: Clone>: Clone;

    /// Register parameters into `store` and return the memory.
    fn build(cfg: &Self::Config, d: usize, m_s: usize, store: &mut ParamStore, rng: &mut SimpleRng) -> Self;

    /// Fresh episode state.
    fn init<O: Ops>(&self, o: &mut O, p: &[O::Val], batch: usize, reset: &Reset<'_>) -> Self::State<O::Val>;

    /// One update. Returns the STM the NLMs read (`M_S` values `[batch, d]`).
    fn update<O: Ops>(
        &self, o: &mut O, p: &[O::Val], state: &mut Self::State<O::Val>, stm: &[O::Val], batch: usize,
        trace: Option<&mut MemoryAttnTrace>,
    ) -> Vec<O::Val>;

    /// Map every value of a state through `f` (e.g. off a tape and back).
    fn map_state<A: Clone, B: Clone>(s: &Self::State<A>, f: &mut dyn FnMut(&A) -> B) -> Self::State<B>;

    /// Update cadence in inner ticks.
    fn cadence(&self) -> NonZeroU32;

    /// Cost of one update for `batch` examples, retained over `ticks` ticks.
    fn cost(&self, batch: usize, ticks: usize) -> Cost;
}

// ─── NoMemory: the identity ─────────────────────────────────

/// No working memory: the NLMs read the raw STM. `Ctm<NoMemory>` is the CTM.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoMemory;

impl WorkingMemory for NoMemory {
    type Config = ();
    type State<V: Clone> = ();
    fn build(_: &(), _: usize, _: usize, _: &mut ParamStore, _: &mut SimpleRng) -> Self { NoMemory }
    fn init<O: Ops>(&self, _: &mut O, _: &[O::Val], _: usize, _: &Reset<'_>) {}
    fn update<O: Ops>(
        &self, _: &mut O, _: &[O::Val], _: &mut (), stm: &[O::Val], _: usize, _: Option<&mut MemoryAttnTrace>,
    ) -> Vec<O::Val> {
        stm.to_vec()
    }
    fn map_state<A: Clone, B: Clone>(_: &(), _: &mut dyn FnMut(&A) -> B) {}
    fn cadence(&self) -> NonZeroU32 { NonZeroU32::MIN }
    fn cost(&self, _: usize, _: usize) -> Cost { Cost::default() }
}

// ─── CMM long-term memory ───────────────────────────────────

/// Residual form of each block (CMM App. A.1, "Residual Gate").
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Residual {
    /// `γ_j = 1` fixed (CMM's default).
    Plain,
    /// Learned scalar `γ_j` per block, zero-initialised: every block starts as
    /// the identity (CMM's Maze/Parity setting).
    Gated,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CmmConfig {
    /// LTM tokens `M_L`.
    pub m_l: usize,
    /// Transformer blocks `J`.
    pub blocks: usize,
    pub heads: usize,
    pub residual: Residual,
    /// Update every `cadence` inner ticks (1 = every tick, as in CMM).
    pub cadence: NonZeroU32,
    /// Apply per-head RMSNorm to `Q` and `K` before dot-product attention
    /// (`QK-Norm`, Gemma-2 / Qwen3), preventing attention-logit explosion in
    /// long-horizon RL and deeper memory stacks.
    #[serde(default)]
    pub qk_norm: bool,
    /// **Kimi K3 Gated Attention** (arXiv:2607.24653 §2.1.2 Eq. 7; Qiu et al. 2025):
    /// applies a full-rank data-dependent output gate `σ(W_g · LN(x)) ⊙ õ` before
    /// `W_O`, suppressing noisy LTM writes and stabilizing attention.
    #[serde(default)]
    pub attn_gate: bool,
    /// **Kimi K3 SiTU-GLU FFN** (arXiv:2607.24653 §2.3.2 Eq. 12):
    /// replaces `W2 · SiLU(W1 · x)` with bounded `W2 · SiTU-GLU(W1 · x, W_up · x)`
    /// (`β₁=4, β₂=25`, `|act| ≤ 100`) to eliminate activation spikes in RL.
    #[serde(default)]
    pub situ_glu: bool,
    /// **Kimi K3 Attention Residuals (`AttnRes`)** (arXiv:2607.24653 §2.2 Eq. 8–9):
    /// replaces uniform additive residuals across CMM sublayers with learned
    /// softmax depth attention `w_lᵀ · RMSNorm(v_i)` over `[x_0, a_0, f_0, ...]`.
    #[serde(default)]
    pub attn_res: bool,
    /// **Ouro LoopLM recurrent depth** (arXiv:2510.25741 §3.1): apply the
    /// weight-tied CMM block stack this many times per memory update. `1` =
    /// standard single-pass CMM.
    #[serde(default = "one_step")]
    pub recurrent_steps: usize,
    /// **Ouro LoopLM sandwich normalization** (arXiv:2510.25741 §4.1): apply a
    /// post-sublayer LayerNorm after both attention output projection (`W_O`)
    /// and FFN down projection (`W_2`) before the residual gate / add.
    #[serde(default)]
    pub sandwich_norm: bool,
    /// Recalled episode slots `K` (0 = off).
    #[serde(default)]
    pub recall_k: usize,
}

fn one_step() -> usize { 1 }

impl Default for CmmConfig {
    fn default() -> Self {
        Self {
            m_l: 4,
            blocks: 1,
            heads: 1,
            residual: Residual::Gated,
            cadence: NonZeroU32::MIN,
            qk_norm: false,
            attn_gate: false,
            situ_glu: false,
            attn_res: false,
            recurrent_steps: 1,
            sandwich_norm: false,
            recall_k: 0,
        }
    }
}

#[derive(Debug, Clone)]
struct Block {
    ln1_g: P, ln1_b: P,
    post_ln1: Option<(P, P)>,
    wq: P, wk: P, wv: P, wo: P,
    wg: Option<P>,
    qk_norm: Option<(P, P)>,
    ln2_g: P, ln2_b: P,
    post_ln2: Option<(P, P)>,
    w1: P,
    w_up: Option<P>,
    w2: P,
    gamma: Option<P>,
    res_attn: Option<AttnRes>,
    res_ffn: Option<AttnRes>,
}

/// The CMM memory-update transformer and its LTM bank.
#[derive(Debug, Clone)]
pub struct CmmMemory {
    pub cfg: CmmConfig,
    d: usize,
    m_s: usize,
    b0: P,
    sink: P,
    pos: P,
    blocks: Vec<Block>,
    res_out: Option<AttnRes>,
    out_ln_g: P, out_ln_b: P,
    seed_alpha: P,
    pos_e: Option<P>,
}

/// LTM bank, token-major `[M_L·batch, d]`.
#[derive(Debug, Clone)]
pub struct CmmState<V> {
    pub b: V,
    pub recalled: Option<Recall<V>>,
}

/// Recalled episodes: read by the blocks, never written back to the store.
#[derive(Debug, Clone)]
pub struct Recall<V> {
    /// `[K·batch, d]`, token-major, constants.
    pub tokens: V,
    /// `[K·batch]`; empty slots are masked out of attention.
    pub filled: Vec<bool>,
}

impl CmmMemory {
    pub fn tokens(&self) -> usize { 1 + self.cfg.m_l + self.m_s }

    /// Value mask: zero on the sink token's rows (`[S·batch, d]`). The sink
    /// has no value parameter; this is what makes its value 0 in every block.
    fn value_mask(&self, s: usize, batch: usize) -> Tensor {
        let mut m = vec![1.0f32; s * batch * self.d];
        for v in m[..batch * self.d].iter_mut() { *v = 0.0; }
        Tensor::from_slice(&m, s * batch, self.d)
    }

    /// Score bias `[batch·heads·S, S]`: no query can attend to an empty slot.
    fn slot_mask(&self, s: usize, batch: usize, filled: &[bool]) -> Tensor {
        let (h, first) = (self.cfg.heads, 1 + self.cfg.m_l);
        let mut m = vec![0.0f32; batch * h * s * s];
        for (i, row) in m.chunks_exact_mut(s).enumerate() {
            let b = i / (h * s);
            for k in 0..self.cfg.recall_k {
                if !filled[k * batch + b] { row[first + k] = -1e9; }
            }
        }
        Tensor::from_slice(&m, batch * h * s, s)
    }

    /// Recall from one store per batch member, cued by the newest STM entry,
    /// and attach the result to `st`. Call once per observation.
    pub fn recall_from<O: Ops>(
        &self, o: &mut O, st: &mut CmmState<O::Val>, stores: &[&EpisodicStore], stm: &[O::Val],
        model_hash: u64,
    ) {
        let k = self.cfg.recall_k;
        st.recalled = None;
        if k == 0 || stores.is_empty() { return; }
        assert!(stores.iter().all(|s| s.d == self.d), "CMM: store width != d");
        let keys = o.to_tensor(&stm[self.m_s - 1]);
        let (tokens, filled) = pack(stores, &keys.data, k, model_hash);
        // Nothing to recall: leave the token layout untouched.
        if !filled.iter().any(|f| *f) { return; }
        let t = o.constant(Tensor::from_slice(&tokens, filled.len(), self.d));
        st.recalled = Some(Recall { tokens: t, filled });
    }

    /// Snapshot one batch member after a tick, ready for `EpisodicStore::write`.
    /// `key` is the newest STM entry, `facets` the mean LTM row, so each
    /// episode fills one recall slot.
    #[allow(clippy::too_many_arguments)]
    pub fn episode<O: Ops>(
        &self, o: &mut O, st: &CmmState<O::Val>, stm: &[O::Val], batch: usize, member: usize,
        obs: &[f32], surprise: f32, t: u64, model_hash: u64,
    ) -> Episode {
        let (m_l, d) = (self.cfg.m_l, self.d);
        assert!(member < batch && m_l >= 1);
        let newest = o.to_tensor(&stm[self.m_s - 1]);
        let bank = o.to_tensor(&st.b);
        let mut facets = vec![0.0f32; d];
        for m in 0..m_l {
            let at = (m * batch + member) * d;
            for (f, v) in facets.iter_mut().zip(&bank.data[at..at + d]) { *f += *v / m_l as f32; }
        }
        let key = newest.data[member * d..(member + 1) * d].to_vec();
        Episode { key, facets, obs: obs.to_vec(), surprise, t, model_hash }
    }

    /// One pre-norm, bias-free block (CMM eqs. 7–12, with optional Kimi K3
    /// Gated Attention, SiTU-GLU, and Attention Residuals) on token-major `x`.
    fn block<O: Ops>(
        &self, o: &mut O, p: &[O::Val], blk: &Block, x: &O::Val, history: &mut Vec<O::Val>,
        pos: &O::Val, vmask: &O::Val, smask: Option<&O::Val>, s: usize, batch: usize, trace: Option<&mut MemoryAttnTrace>,
    ) -> O::Val {
        let (d, h) = (self.d, self.cfg.heads);
        let dh = d / h;
        let sb = s * batch;
        // Attention sublayer input: either standard residual x or AttnRes mix over history.
        let h_in = match &blk.res_attn {
            Some(ar) => ar.mix(o, p, history, sb),
            None => x.clone(),
        };
        // X̄ = LN(X); Q,K see X̄ + P; V sees X̄ only; sink value zeroed.
        let xb = o.layer_norm(&h_in, &p[blk.ln1_g.0], &p[blk.ln1_b.0], 1e-5);
        let xp = o.add(&xb, pos);
        let q = o.linear(&xp, &p[blk.wq.0], None);
        let k = o.linear(&xp, &p[blk.wk.0], None);
        let v = o.linear(&xb, &p[blk.wv.0], None);
        let v = o.mul(&v, vmask);
        // [S, B, H, dh] → [B, H, S, dh]
        let to_heads = [1, 2, 0, 3];
        let dims = [s, batch, h, dh];
        let qh = o.permute4(&q, dims, to_heads);
        let kh = o.permute4(&k, dims, to_heads);
        let vh = o.permute4(&v, dims, to_heads);
        let (qh, kh) = match blk.qk_norm {
            Some((qg, kg)) => (
                o.rms_norm(&qh, &p[qg.0], 1e-6),
                o.rms_norm(&kh, &p[kg.0], 1e-6),
            ),
            None => (qh, kh),
        };
        let e = batch * h;
        let sc = o.bmm(&qh, &kh, e, s, dh, s, true);
        let sc = o.scalar_mul(&sc, 1.0 / (dh as f32).sqrt());
        let sc = match smask { Some(m) => o.add(&sc, m), None => sc };
        let att = o.softmax_rows(&sc);
        if let Some(t) = trace { t.blocks.push(o.to_tensor(&att)); }
        let oh = o.bmm(&att, &vh, e, s, s, dh, false); // [B·H·S, dh]
        // [B, H, S, dh] → [S, B, H, dh]
        let ot = o.permute4(&oh, [batch, h, s, dh], [2, 0, 1, 3]);
        let ot = o.reshape(&ot, sb, d);
        let ot = match blk.wg {
            Some(wg) => {
                let g_lin = o.linear(&xb, &p[wg.0], None);
                let g = o.sigmoid(&g_lin);
                o.mul(&ot, &g)
            }
            None => ot,
        };
        let a = o.linear(&ot, &p[blk.wo.0], None);
        let a = match blk.post_ln1 {
            Some((g, b)) => o.layer_norm(&a, &p[g.0], &p[b.0], 1e-5),
            None => a,
        };
        let a = match blk.gamma { Some(g) => o.scale_by(&a, &p[g.0]), None => a };
        let x1 = if let Some(ar) = &blk.res_ffn {
            history.push(a);
            ar.mix(o, p, history, sb)
        } else {
            o.add(&h_in, &a)
        };
        // FFN: either CMM W2 · SiLU(W1 · LN(X')) or Kimi K3 W2 · SiTU-GLU(W1 · X', W_up · X')
        let xn = o.layer_norm(&x1, &p[blk.ln2_g.0], &p[blk.ln2_b.0], 1e-5);
        let f = match blk.w_up {
            Some(w_up) => {
                let g = o.linear(&xn, &p[blk.w1.0], None);
                let u = o.linear(&xn, &p[w_up.0], None);
                situ_glu(o, &g, &u, 4.0, 25.0)
            }
            None => {
                let f = o.linear(&xn, &p[blk.w1.0], None);
                let sg = o.sigmoid(&f);
                o.mul(&f, &sg)
            }
        };
        let f = o.linear(&f, &p[blk.w2.0], None);
        let f = match blk.post_ln2 {
            Some((g, b)) => o.layer_norm(&f, &p[g.0], &p[b.0], 1e-5),
            None => f,
        };
        let f = match blk.gamma { Some(g) => o.scale_by(&f, &p[g.0]), None => f };
        if blk.res_ffn.is_some() {
            history.push(f.clone());
            f
        } else {
            o.add(&x1, &f)
        }
    }
}

impl CmmMemory {
    /// LTM tokens `M_L`.
    pub fn m_l(&self) -> usize { self.cfg.m_l }
    /// Token width `d`.
    pub fn width(&self) -> usize { self.d }

    /// The LTM bank of every batch member, batch-major: `[batch·M_L, d]`,
    /// rows `b·M_L .. (b+1)·M_L` belong to member `b` (the state itself is
    /// token-major, row `m·batch + b`).
    pub fn ltm_rows<O: Ops>(&self, o: &mut O, st: &CmmState<O::Val>, batch: usize) -> O::Val {
        let (m_l, d) = (self.cfg.m_l, self.d);
        let x = o.permute4(&st.b, [m_l, batch, d, 1], [1, 0, 2, 3]);
        o.reshape(&x, batch * m_l, d)
    }

    /// Mean of the `M_L` LTM rows per batch member: `[batch, d]`. A
    /// parameter-free memory embedding; differentiable in the bank.
    pub fn ltm_mean<O: Ops>(&self, o: &mut O, st: &CmmState<O::Val>, batch: usize) -> O::Val {
        let m_l = self.cfg.m_l;
        assert!(m_l >= 1, "ltm_mean: M_L = 0");
        let mut a = vec![0.0f32; batch * m_l * batch];
        for b in 0..batch { for m in 0..m_l { a[b * m_l * batch + m * batch + b] = 1.0 / m_l as f32; } }
        let a = o.constant(Tensor::from_slice(&a, batch, m_l * batch));
        o.matmul(&a, &st.b)
    }
}

impl WorkingMemory for CmmMemory {
    type Config = CmmConfig;
    type State<V: Clone> = CmmState<V>;

    fn build(cfg: &CmmConfig, d: usize, m_s: usize, st: &mut ParamStore, rng: &mut SimpleRng) -> Self {
        assert!(cfg.heads >= 1 && d % cfg.heads == 0, "CMM: d={d} not divisible by heads={}", cfg.heads);
        let s = 1 + cfg.m_l + m_s;
        // App. A.1: B0 ~ N(0, 0.01²); sink token zero-init; P ~ N(0, 0.02²).
        let b0 = st.add("cmm.b0", cfg.m_l, d, Init::Normal(0.01), rng);
        let sink = st.add("cmm.sink", 1, d, Init::Zeros, rng);
        let pos = st.add("cmm.pos", s, d, Init::Normal(0.02), rng);
        let std = 1.0 / (d as f32).sqrt();
        let dh = d / cfg.heads;
        let blocks = (0..cfg.blocks).map(|j| {
            let n = |x: &str| format!("cmm.block{j}.{x}");
            Block {
                ln1_g: st.add(n("ln1.g"), 1, d, Init::Ones, rng),
                ln1_b: st.add(n("ln1.b"), 1, d, Init::Zeros, rng),
                post_ln1: cfg.sandwich_norm.then(|| (
                    st.add(n("post_ln1.g"), 1, d, Init::Ones, rng),
                    st.add(n("post_ln1.b"), 1, d, Init::Zeros, rng),
                )),
                wq: st.add(n("wq"), d, d, Init::Normal(std), rng),
                wk: st.add(n("wk"), d, d, Init::Normal(std), rng),
                wv: st.add(n("wv"), d, d, Init::Normal(std), rng),
                wo: st.add(n("wo"), d, d, Init::Normal(std), rng),
                wg: cfg.attn_gate.then(|| st.add(n("wg"), d, d, Init::Normal(std), rng)),
                qk_norm: cfg.qk_norm.then(|| (
                    st.add(n("q_norm.g"), 1, dh, Init::Ones, rng),
                    st.add(n("k_norm.g"), 1, dh, Init::Ones, rng),
                )),
                ln2_g: st.add(n("ln2.g"), 1, d, Init::Ones, rng),
                ln2_b: st.add(n("ln2.b"), 1, d, Init::Zeros, rng),
                post_ln2: cfg.sandwich_norm.then(|| (
                    st.add(n("post_ln2.g"), 1, d, Init::Ones, rng),
                    st.add(n("post_ln2.b"), 1, d, Init::Zeros, rng),
                )),
                w1: st.add(n("w1"), d, d, Init::Normal(std), rng),
                w_up: cfg.situ_glu.then(|| st.add(n("w_up"), d, d, Init::Normal(std), rng)),
                w2: st.add(n("w2"), d, d, Init::Normal(std), rng),
                gamma: match cfg.residual {
                    Residual::Gated => Some(st.add(n("gamma"), 1, 1, Init::Zeros, rng)),
                    Residual::Plain => None,
                },
                res_attn: cfg.attn_res.then(|| AttnRes::build(&n("res_a"), d, st, rng)),
                res_ffn: cfg.attn_res.then(|| AttnRes::build(&n("res_f"), d, st, rng)),
            }
        }).collect();
        let res_out = cfg.attn_res.then(|| AttnRes::build("cmm.res_out", d, st, rng));
        let out_ln_g = st.add("cmm.out_ln.g", 1, d, Init::Ones, rng);
        let out_ln_b = st.add("cmm.out_ln.b", 1, d, Init::Zeros, rng);
        let seed_alpha = st.add("cmm.seed_alpha", 1, 1, Init::Zeros, rng);
        let pos_e = (cfg.recall_k > 0).then(|| st.add("cmm.pos_e", 1, d, Init::Normal(0.02), rng));
        CmmMemory { cfg: cfg.clone(), d, m_s, b0, sink, pos, blocks, res_out, out_ln_g, out_ln_b, seed_alpha, pos_e }
    }

    fn init<O: Ops>(&self, o: &mut O, p: &[O::Val], batch: usize, reset: &Reset<'_>) -> CmmState<O::Val> {
        let b0 = match reset {
            Reset::Learned => p[self.b0.0].clone(),
            Reset::Seeded(f) => {
                let (m_l, d) = (self.cfg.m_l, self.d);
                assert!(f.len() % d == 0 && f.len() / d <= m_l, "facets must be [k ≤ M_L, d]");
                let mut padded = vec![0.0f32; m_l * d];
                padded[..f.len()].copy_from_slice(f);
                let fac = o.constant(Tensor::from_slice(&padded, m_l, d));
                let s = o.scale_by(&fac, &p[self.seed_alpha.0]);
                o.add(&p[self.b0.0], &s)
            }
        };
        CmmState { b: o.repeat_rows(&b0, batch), recalled: None }
    }

    fn update<O: Ops>(
        &self, o: &mut O, p: &[O::Val], state: &mut CmmState<O::Val>, stm: &[O::Val], batch: usize,
        mut trace: Option<&mut MemoryAttnTrace>,
    ) -> Vec<O::Val> {
        let (m_l, m_s, d) = (self.cfg.m_l, self.m_s, self.d);
        assert_eq!(stm.len(), m_s);
        if let Some(t) = trace.as_deref_mut() {
            t.batch = batch; t.heads = self.cfg.heads; t.m_l = m_l; t.m_s = m_s;
        }
        // X = [sink; B; A], token-major.
        let sink = o.repeat_rows(&p[self.sink.0], batch);
        let mut parts = vec![sink, state.b.clone()];
        // X = [sink; B; E; A], token-major. E only when a recall is attached.
        let k = if state.recalled.is_some() { self.cfg.recall_k } else { 0 };
        let s = self.tokens() + k;
        let base_pos = o.repeat_rows(&p[self.pos.0], batch);
        let mut smask = None;
        let pos = match (&state.recalled, self.pos_e) {
            (Some(r), Some(pos_e)) => {
                assert_eq!(r.filled.len(), k * batch, "recall packed for another K or batch");
                parts.push(r.tokens.clone());
                smask = Some(o.constant(self.slot_mask(s, batch, &r.filled)));
                let head = o.slice_rows(&base_pos, 0, (1 + m_l) * batch);
                let ty = o.repeat_rows(&p[pos_e.0], k * batch);
                let tail = o.slice_rows(&base_pos, (1 + m_l) * batch, m_s * batch);
                o.vcat(&[head, ty, tail])
            }
            _ => base_pos,
        };
        parts.extend(stm.iter().cloned());
        let mut x = o.vcat(&parts);
        let vmask = o.constant(self.value_mask(s, batch));
        let mut history = if self.res_out.is_some() { vec![x.clone()] } else { Vec::new() };
        for _step in 0..self.cfg.recurrent_steps.max(1) {
            for blk in &self.blocks {
                x = self.block(o, p, blk, &x, &mut history, &pos, &vmask, smask.as_ref(), s, batch, trace.as_deref_mut());
            }
        }
        if let Some(ar) = &self.res_out {
            x = ar.mix(o, p, &history, s * batch);
        }
        // B ← LN(B̃); Ã → NLMs (discarded after).
        let bt = o.slice_rows(&x, batch, m_l * batch);
        state.b = o.layer_norm(&bt, &p[self.out_ln_g.0], &p[self.out_ln_b.0], 1e-5);
        let _ = d;
        (0..m_s).map(|t| o.slice_rows(&x, (1 + m_l + k + t) * batch, batch)).collect()
    }

    fn map_state<A: Clone, B: Clone>(s: &CmmState<A>, f: &mut dyn FnMut(&A) -> B) -> CmmState<B> {
        let b = f(&s.b);
        let recalled = s.recalled.as_ref().map(|r| Recall { tokens: f(&r.tokens), filled: r.filled.clone() });
        CmmState { b, recalled }
    }

    fn cadence(&self) -> NonZeroU32 { self.cfg.cadence }

    fn cost(&self, batch: usize, ticks: usize) -> Cost {
        let (s, d, j) = ((self.tokens() + self.cfg.recall_k) as u64, self.d as u64, self.cfg.blocks as u64);
        let r = self.cfg.recurrent_steps.max(1) as u64;
        let b = batch as u64;
        // per block: 6 d×d projections on S tokens (q,k,v,o,w1,w2) + 2·S²·d attention
        let macs = r * j * (6 * s * d * d + 2 * s * s * d) * b;
        let state = ((self.cfg.m_l + self.cfg.recall_k) as u64) * d * b * 4;
        // retained per block: ~14 [S·B, d] tensors + H·S² probabilities
        let act = r * j * (14 * s * d + 2 * self.cfg.heads as u64 * s * s) * b * 4;
        Cost { flops_per_tick: 2 * macs, state_bytes: state, peak_bwd_bytes: act * ticks as u64 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cmm::ctm::{init_log_spaced_decay, CoreOptions, Ctm, CtmCoreConfig};
    use modgrad_autograd::{Eager, Tape};

    #[test]
    fn qk_norm_eager_tape_and_fd() {
        let mut store = ParamStore::new();
        let mut rng = SimpleRng::new(11);
        let cfg = CtmCoreConfig { d_in: 4, d: 8, m_s: 3, nlm_hidden: 2, n_sync: 10, out_dims: 3, syn_depth: 1 };
        let mem = CmmConfig { m_l: 3, blocks: 1, heads: 2, residual: Residual::Gated, cadence: NonZeroU32::MIN, qk_norm: true, ..Default::default() };
        let ctm = Ctm::<CmmMemory>::build_with("qk", cfg, CoreOptions::cmm_v4(1), &mem, &mut store, &mut rng);
        init_log_spaced_decay(&mut store, 0.35, 3.0);
        for e in &store.entries.clone() {
            if e.name.ends_with("gamma") {
                for k in 0..(e.rows * e.cols) { store.data[e.offset + k] = 0.3; }
            } else if e.name.ends_with("sink") {
                for k in 0..(e.rows * e.cols) { store.data[e.offset + k] = 0.1 * (k as f32 + 1.0).sin(); }
            }
        }
        let xs: Vec<Vec<f32>> = (0..3).map(|t| (0..4).map(|i| ((t * 13 + i * 5) as f32 * 0.4).sin()).collect()).collect();

        let mut ea = Eager;
        let pe = store.lift(&mut ea);
        let x_e: Vec<_> = xs.iter().map(|v| Ctm::<CmmMemory>::input(&mut ea, v, 1, 4)).collect();
        let y_e = ctm.forward(&mut ea, &pe, &x_e, 1, &Reset::Learned);

        let eval = |st_data: &ParamStore| -> (f32, Vec<f32>, Vec<Vec<f32>>) {
            let mut t = Tape::new();
            let p = st_data.lift_tape(&mut t);
            let xv: Vec<_> = xs.iter().map(|v| Ctm::<CmmMemory>::input(&mut t, v, 1, 4)).collect();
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
        for (a, b) in y_e.iter().zip(&y_t) { assert_eq!(a.data, *b); }
        let mut probe = SimpleRng::new(31);
        let mut worst = 0.0f32;
        for _ in 0..32 {
            let i = probe.below(store.data.len());
            let orig = store.data[i];
            let eps = 2e-3f32;
            store.data[i] = orig + eps; let (lp, _, _) = eval(&store);
            store.data[i] = orig - eps; let (lm, _, _) = eval(&store);
            store.data[i] = orig;
            let fd = (lp - lm) / (2.0 * eps);
            let rel = (fd - grad[i]).abs() / fd.abs().max(grad[i].abs()).max(1e-2);
            if rel > 5e-2 {
                let en = store.entries.iter().find(|en| i >= en.offset && i < en.offset + en.rows * en.cols).unwrap();
                eprintln!("QK FD MISMATCH {} idx={} orig={} fd={} grad={} rel={}", en.name, i - en.offset, orig, fd, grad[i], rel);
            }
            worst = worst.max(rel);
        }
        assert!(worst < 5e-2, "qk_norm FD mismatch: worst rel={worst}");
    }

    #[test]
    fn kimi_k3_cmm_gate_situ_attnres_eager_tape_and_fd() {
        let mut store = ParamStore::new();
        let mut rng = SimpleRng::new(29);
        let cfg = CtmCoreConfig { d_in: 4, d: 8, m_s: 3, nlm_hidden: 2, n_sync: 10, out_dims: 3, syn_depth: 1 };
        let mem = CmmConfig {
            m_l: 3,
            blocks: 2,
            heads: 2,
            residual: Residual::Gated,
            cadence: NonZeroU32::MIN,
            qk_norm: false,
            attn_gate: true,
            situ_glu: true,
            attn_res: true,
            recurrent_steps: 1,
            sandwich_norm: false,
            recall_k: 0,
        };
        let ctm = Ctm::<CmmMemory>::build_with("k3", cfg, CoreOptions::cmm_v4(1), &mem, &mut store, &mut rng);
        init_log_spaced_decay(&mut store, 0.35, 3.0);
        // Perturb zero-init params off LN/zero kinks so FD probes every new parameter cleanly.
        for e in &store.entries.clone() {
            if e.name.ends_with("gamma") {
                for k in 0..(e.rows * e.cols) { store.data[e.offset + k] = 0.35; }
            } else if e.name.ends_with("sink") || e.name.ends_with(".a0") || e.name.ends_with(".attnres.q") {
                for k in 0..(e.rows * e.cols) { store.data[e.offset + k] = 0.12 * (k as f32 + 1.0).sin(); }
            }
        }
        let xs: Vec<Vec<f32>> = (0..3).map(|t| (0..4).map(|i| ((t * 11 + i * 7 + 1) as f32 * 0.35).sin()).collect()).collect();

        let mut ea = Eager;
        let pe = store.lift(&mut ea);
        let x_e: Vec<_> = xs.iter().map(|v| Ctm::<CmmMemory>::input(&mut ea, v, 1, 4)).collect();
        let y_e = ctm.forward(&mut ea, &pe, &x_e, 1, &Reset::Learned);

        let eval = |st_data: &ParamStore| -> (f32, Vec<f32>, Vec<Vec<f32>>) {
            let mut t = Tape::new();
            let p = st_data.lift_tape(&mut t);
            let xv: Vec<_> = xs.iter().map(|v| Ctm::<CmmMemory>::input(&mut t, v, 1, 4)).collect();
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
                assert!((va - vb).abs() < 1e-5, "CMM K3 Eager vs Tape: {va} vs {vb}");
            }
        }
        // Probe every new K3 parameter (wg, w_up, attnres.q, attnres.kn) + random params.
        let mut indices: Vec<usize> = store.entries.iter()
            .filter(|e| e.name.contains("wg") || e.name.contains("w_up") || e.name.contains("attnres"))
            .map(|e| e.offset)
            .collect();
        let mut probe = SimpleRng::new(71);
        for _ in 0..20 { indices.push(probe.below(store.data.len())); }

        let mut worst = 0.0f32;
        for i in indices {
            let orig = store.data[i];
            let eps = 2e-3f32;
            store.data[i] = orig + eps; let (lp, _, _) = eval(&store);
            store.data[i] = orig - eps; let (lm, _, _) = eval(&store);
            store.data[i] = orig;
            let fd = (lp - lm) / (2.0 * eps);
            let rel = (fd - grad[i]).abs() / fd.abs().max(grad[i].abs()).max(1e-2);
            if rel > 5e-2 {
                let en = store.entries.iter().find(|en| i >= en.offset && i < en.offset + en.rows * en.cols).unwrap();
                eprintln!("CMM K3 FD MISMATCH {} idx={} fd={} grad={} rel={}", en.name, i - en.offset, fd, grad[i], rel);
            }
            worst = worst.max(rel);
        }
        assert!(worst < 5e-2, "CMM K3 FD mismatch: worst rel={worst}");
    }

    #[test]
    fn looped_cmm_sandwich_norm_eager_tape_and_fd() {
        let mut store = ParamStore::new();
        let mut rng = SimpleRng::new(83);
        let cfg = CtmCoreConfig { d_in: 4, d: 8, m_s: 3, nlm_hidden: 2, n_sync: 10, out_dims: 3, syn_depth: 1 };
        let mem = CmmConfig {
            m_l: 3,
            blocks: 1,
            heads: 2,
            residual: Residual::Gated,
            cadence: NonZeroU32::MIN,
            recurrent_steps: 3,
            sandwich_norm: true,
            ..Default::default()
        };
        let ctm = Ctm::<CmmMemory>::build_with("lcs", cfg, CoreOptions::cmm_v4(1), &mem, &mut store, &mut rng);
        init_log_spaced_decay(&mut store, 0.35, 3.0);
        for e in &store.entries.clone() {
            if e.name.ends_with("gamma") {
                for k in 0..(e.rows * e.cols) { store.data[e.offset + k] = 0.3; }
            } else if e.name.ends_with("sink") || e.name.ends_with(".a0") {
                for k in 0..(e.rows * e.cols) { store.data[e.offset + k] = 0.1 * (k as f32 + 1.0).sin(); }
            }
        }
        let xs: Vec<Vec<f32>> = (0..2).map(|t| (0..4).map(|i| ((t * 9 + i * 5 + 2) as f32 * 0.37).sin()).collect()).collect();

        let mut ea = Eager;
        let pe = store.lift(&mut ea);
        let x_e: Vec<_> = xs.iter().map(|v| Ctm::<CmmMemory>::input(&mut ea, v, 1, 4)).collect();
        let y_e = ctm.forward(&mut ea, &pe, &x_e, 1, &Reset::Learned);

        let eval = |st_data: &ParamStore| -> (f32, Vec<f32>, Vec<Vec<f32>>) {
            let mut t = Tape::new();
            let p = st_data.lift_tape(&mut t);
            let xv: Vec<_> = xs.iter().map(|v| Ctm::<CmmMemory>::input(&mut t, v, 1, 4)).collect();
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
                assert!((va - vb).abs() < 1e-5, "Looped CMM Eager vs Tape: {va} vs {vb}");
            }
        }
        let mut indices: Vec<usize> = store.entries.iter()
            .filter(|e| e.name.contains("post_ln1") || e.name.contains("post_ln2"))
            .map(|e| e.offset)
            .collect();
        let mut probe = SimpleRng::new(97);
        for _ in 0..32 { indices.push(probe.below(store.data.len())); }

        let mut worst = 0.0f32;
        for i in indices {
            let orig = store.data[i];
            let eps = 1e-3f32;
            store.data[i] = orig + eps; let (lp, _, _) = eval(&store);
            store.data[i] = orig - eps; let (lm, _, _) = eval(&store);
            store.data[i] = orig;
            let fd = (lp - lm) / (2.0 * eps);
            let rel = (fd - grad[i]).abs() / fd.abs().max(grad[i].abs()).max(1e-2);
            if rel > 5e-2 {
                let en = store.entries.iter().find(|en| i >= en.offset && i < en.offset + en.rows * en.cols).unwrap();
                eprintln!("LOOPED CMM FD MISMATCH {} idx={} fd={} grad={} rel={}", en.name, i - en.offset, fd, grad[i], rel);
            }
            worst = worst.max(rel);
        }
        assert!(worst < 5e-2, "Looped CMM FD mismatch: worst rel={worst}");
    }
}

#[cfg(test)]
mod recall_tests {
    use super::*;
    use modgrad_autograd::Eager;

    /// One update for two batch members that see the same observation.
    fn run(rows: [Option<usize>; 2]) -> Vec<Vec<f32>> {
        let (mut params, mut rng, mut o) = (ParamStore::new(), SimpleRng::new(5), Eager);
        // Plain residual: a zero-init gate would hide the recall entirely.
        let cfg = CmmConfig { m_l: 3, heads: 2, residual: Residual::Plain, recall_k: 2, ..Default::default() };
        let mem = CmmMemory::build(&cfg, 8, 3, &mut params, &mut rng);
        let p = params.lift(&mut o);
        let mut st = mem.init(&mut o, &p, 2, &Reset::Learned);
        let stm: Vec<_> = (0..3).map(|t| {
            let v: Vec<f32> = (0..16).map(|i| ((t * 8 + i % 8) as f32 * 0.3).sin()).collect();
            o.constant(Tensor::from_slice(&v, 2, 8))
        }).collect();
        let stores: Vec<EpisodicStore> = rows.iter().map(|seed| {
            let mut store = EpisodicStore::new(8, 4, 0.0);
            if let Some(seed) = seed {
                let facets: Vec<f32> = (0..8).map(|i| ((seed * 7 + i) as f32).cos()).collect();
                assert!(store.write(Episode { key: vec![1.0; 8], facets, obs: vec![], surprise: 1.0, t: 0, model_hash: 1 }));
            }
            store
        }).collect();
        let refs: Vec<&EpisodicStore> = stores.iter().collect();
        mem.recall_from(&mut o, &mut st, &refs, &stm, 1);
        mem.update(&mut o, &p, &mut st, &stm, 2, None).iter().map(|v| v.data.clone()).collect()
    }

    fn close(a: &[f32], b: &[f32]) -> bool { a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-5) }

    #[test]
    fn empty_slots_are_invisible() {
        // Member 1 has nothing: it must match a run with no recall at all.
        for (a, b) in run([Some(1), None]).iter().zip(&run([None, None])) {
            assert!(close(&a[8..], &b[8..]));
        }
    }

    #[test]
    fn output_follows_the_store_not_the_batch_slot() {
        let (x, y) = (run([Some(1), Some(2)]), run([Some(2), Some(1)]));
        for (a, b) in x.iter().zip(&y) {
            assert!(close(&a[..8], &b[8..]) && close(&a[8..], &b[..8]));
        }
        assert!(x.iter().any(|a| !close(&a[..8], &a[8..])), "recall had no effect");
    }
}
