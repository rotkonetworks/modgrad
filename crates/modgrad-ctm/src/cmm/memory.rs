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

    /// Read-only memory lookup on non-write ticks (`t % cadence != 0`).
    /// Defaults to identity (returning `stm` unchanged).
    fn read<O: Ops>(
        &self, _o: &mut O, _p: &[O::Val], _state: &Self::State<O::Val>, stm: &[O::Val], _batch: usize,
    ) -> Vec<O::Val> {
        stm.to_vec()
    }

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
    /// Maximum number of read-only episodic recall token slots `E` injected
    /// into `[sink; B; E; A]` when `CmmState::recalled` is `Some`. `0` keeps
    /// exact baseline parameter layout (no `cmm.pos_e` registered).
    #[serde(default)]
    pub recall_k: usize,
    /// On non-write ticks (`t % cadence != 0`), run read-only cross-attention
    /// from `STM` into frozen `[sink; B; (E)]` reusing `blocks[0]`'s attention
    /// weights (zero extra params, zero LTM overwrite).
    #[serde(default)]
    pub read_every_tick: bool,
    /// Gate each Matrix LTM slot write with a learned multi-timescale gate
    /// `B <- LN((1 - g) * B_old + g * LN(B_tilde))` initialized with linearly
    /// spaced negative biases `-0.5 .. -4.5` across `0..M_L`.
    #[serde(default)]
    pub ltm_slot_gate: bool,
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
            read_every_tick: false,
            ltm_slot_gate: false,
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
    ltm_gate: Option<(P, P)>,
}

/// Read-only episodic recall tokens attached to `[sink; B; E; A]`.
#[derive(Debug, Clone)]
pub struct Recall<V> {
    /// Token-major `[K * batch, d]` recalled episodic tokens.
    pub tokens: V,
    /// `[K * batch]` mask; `false` slots have their attention value zeroed (like `sink`).
    pub filled: Vec<bool>,
}

/// LTM bank, token-major `[M_L·batch, d]`, plus optional read-only episodic recall.
#[derive(Debug, Clone)]
pub struct CmmState<V> {
    pub b: V,
    pub recalled: Option<Recall<V>>,
}

impl CmmMemory {
    pub fn tokens(&self) -> usize { 1 + self.cfg.m_l + self.m_s }

    /// Maximum episodic recall slots configured for this memory.
    pub fn recall_k(&self) -> usize { self.cfg.recall_k }

    /// Value mask: zero on the sink token's rows and any unfilled recall slots
    /// (`[(1 + M_L + k_act + M_S)·batch, d]`). The sink has no value parameter;
    /// this makes its value (and empty recall slot values) 0 in every block.
    fn value_mask(&self, batch: usize, k_act: usize, filled: &[bool]) -> Tensor {
        let s = self.tokens() + k_act;
        let mut m = vec![1.0f32; s * batch * self.d];
        for v in m[..batch * self.d].iter_mut() { *v = 0.0; }
        if k_act > 0 {
            let e_base = (1 + self.cfg.m_l) * batch;
            for (i, &ok) in filled.iter().enumerate() {
                if !ok {
                    let row = e_base + i;
                    for v in m[row * self.d..(row + 1) * self.d].iter_mut() { *v = 0.0; }
                }
            }
        }
        Tensor::from_slice(&m, s * batch, self.d)
    }

    /// Attention-logit mask for unfilled recall slots (`[batch·heads·S, S]`).
    /// Returns `None` when no recall slots are unfilled (zero overhead on baseline).
    /// Unfilled recall slots are padding, NOT attention sinks, so masking their
    /// keys prevents both content leakage and softmax dilution.
    fn attn_mask(&self, batch: usize, k_act: usize, filled: &[bool]) -> Option<Tensor> {
        if k_act == 0 || filled.iter().all(|&ok| ok) {
            return None;
        }
        let s = self.tokens() + k_act;
        let h = self.cfg.heads;
        let mut m = vec![0.0f32; batch * h * s * s];
        for b in 0..batch {
            for slot in 0..k_act {
                if !filled[slot * batch + b] {
                    let ki = 1 + self.cfg.m_l + slot;
                    for hd in 0..h {
                        let bh = (b * h + hd) * s;
                        for qi in 0..s {
                            m[(bh + qi) * s + ki] = -1e4;
                        }
                    }
                }
            }
        }
        Some(Tensor::from_slice(&m, batch * h * s, s))
    }

    /// One pre-norm, bias-free block (CMM eqs. 7–12, with optional Kimi K3
    /// Gated Attention, SiTU-GLU, and Attention Residuals) on token-major `x`.
    #[allow(clippy::too_many_arguments)]
    fn block<O: Ops>(
        &self, o: &mut O, p: &[O::Val], blk: &Block, x: &O::Val, history: &mut Vec<O::Val>,
        pos: &O::Val, vmask: &O::Val, attn_mask: Option<&O::Val>, s_tok: usize, batch: usize, trace: Option<&mut MemoryAttnTrace>,
    ) -> O::Val {
        let (s, d, h) = (s_tok, self.d, self.cfg.heads);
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
        let sc = match attn_mask {
            Some(m) => o.add(&sc, m),
            None => sc,
        };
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
        let ltm_gate = cfg.ltm_slot_gate.then(|| {
            let gw = st.add("cmm.ltm_gate.w", 1, d, Init::Normal(0.02), rng);
            let gb = st.add("cmm.ltm_gate.b", cfg.m_l, 1, Init::Zeros, rng);
            let gb_off = st.entries[gb.0].offset;
            let denom = cfg.m_l.saturating_sub(1).max(1) as f32;
            for i in 0..cfg.m_l {
                st.data[gb_off + i] = -0.5 - 4.0 * (i as f32 / denom);
            }
            (gw, gb)
        });
        CmmMemory { cfg: cfg.clone(), d, m_s, b0, sink, pos, blocks, res_out, out_ln_g, out_ln_b, seed_alpha, pos_e, ltm_gate }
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
        let sink = o.repeat_rows(&p[self.sink.0], batch);
        let (mut x, pos, vmask, attn_mask, k_act) = match state.recalled.as_ref().filter(|_| self.cfg.recall_k > 0) {
            None => {
                // Baseline path: X = [sink; B; A], token-major.
                let mut parts = vec![sink, state.b.clone()];
                parts.extend(stm.iter().cloned());
                let x = o.vcat(&parts);
                let pos = o.repeat_rows(&p[self.pos.0], batch);
                let vmask = o.constant(self.value_mask(batch, 0, &[]));
                (x, pos, vmask, None, 0usize)
            }
            Some(rec) => {
                let pe_idx = self.pos_e.expect("CmmMemory: recall_k > 0 requires cmm.pos_e");
                assert!(batch >= 1, "CmmMemory::update: batch must be >= 1");
                assert_eq!(rec.filled.len() % batch, 0, "CmmMemory::update: filled len not divisible by batch");
                let k_act = rec.filled.len() / batch;
                assert!(k_act >= 1 && k_act <= self.cfg.recall_k, "CmmMemory::update: k_act={k_act} out of 1..={}", self.cfg.recall_k);
                assert_eq!(o.shape(&rec.tokens), (k_act * batch, d), "CmmMemory::update: recall tokens shape mismatch");
                // Recall path: X = [sink; B; E; A], token-major; E is read-only.
                let mut parts = vec![sink, state.b.clone(), rec.tokens.clone()];
                parts.extend(stm.iter().cloned());
                let x = o.vcat(&parts);
                let pos_sb_base = o.slice_rows(&p[self.pos.0], 0, 1 + m_l);
                let pos_sb = o.repeat_rows(&pos_sb_base, batch);
                let pos_e = o.repeat_rows(&p[pe_idx.0], k_act * batch);
                let pos_a_base = o.slice_rows(&p[self.pos.0], 1 + m_l, m_s);
                let pos_a = o.repeat_rows(&pos_a_base, batch);
                let pos = o.vcat(&[pos_sb, pos_e, pos_a]);
                let vmask = o.constant(self.value_mask(batch, k_act, &rec.filled));
                let amask = self.attn_mask(batch, k_act, &rec.filled).map(|t| o.constant(t));
                (x, pos, vmask, amask, k_act)
            }
        };
        let s_tok = self.tokens() + k_act;
        let mut history = if self.res_out.is_some() { vec![x.clone()] } else { Vec::new() };
        for _step in 0..self.cfg.recurrent_steps.max(1) {
            for blk in &self.blocks {
                x = self.block(o, p, blk, &x, &mut history, &pos, &vmask, attn_mask.as_ref(), s_tok, batch, trace.as_deref_mut());
            }
        }
        if let Some(ar) = &self.res_out {
            x = ar.mix(o, p, &history, s_tok * batch);
        }
        // B ← LN(B̃) (or per-slot multi-timescale gated blend); E discarded (read-only); Ã → NLMs.
        let bt = o.slice_rows(&x, batch, m_l * batch);
        let bt_ln = o.layer_norm(&bt, &p[self.out_ln_g.0], &p[self.out_ln_b.0], 1e-5);
        state.b = if let Some((gw, gb)) = self.ltm_gate {
            let g_lin = o.linear(&bt_ln, &p[gw.0], None);
            let gb_rep = o.repeat_rows(&p[gb.0], batch);
            let g_pre = o.add(&g_lin, &gb_rep);
            let g = o.sigmoid(&g_pre);
            let ones_d = o.constant(Tensor::from_slice(&vec![1.0f32; d], 1, d));
            let g_mat = o.matmul(&g, &ones_d);
            let neg_g = o.scalar_mul(&g_mat, -1.0);
            let one_minus_g = o.add_scalar(&neg_g, 1.0);
            let keep = o.mul(&one_minus_g, &state.b);
            let write = o.mul(&g_mat, &bt_ln);
            let blended = o.add(&keep, &write);
            o.layer_norm(&blended, &p[self.out_ln_g.0], &p[self.out_ln_b.0], 1e-5)
        } else {
            bt_ln
        };
        (0..m_s).map(|t| o.slice_rows(&x, (1 + m_l + k_act + t) * batch, batch)).collect()
    }

    fn read<O: Ops>(
        &self, o: &mut O, p: &[O::Val], state: &CmmState<O::Val>, stm: &[O::Val], batch: usize,
    ) -> Vec<O::Val> {
        if !self.cfg.read_every_tick || self.blocks.is_empty() {
            return stm.to_vec();
        }
        let (m_l, m_s, d, h) = (self.cfg.m_l, self.m_s, self.d, self.cfg.heads);
        let dh = d / h;
        let blk = &self.blocks[0];
        let sink = o.repeat_rows(&p[self.sink.0], batch);
        let (kv_x, kv_pos, kv_vmask, kv_amask, kv_tok) = match state.recalled.as_ref().filter(|_| self.cfg.recall_k > 0) {
            None => {
                let kv_tok = 1 + m_l;
                let kv_x = o.vcat(&[sink, state.b.clone()]);
                let pos_sb = o.slice_rows(&p[self.pos.0], 0, kv_tok);
                let kv_pos = o.repeat_rows(&pos_sb, batch);
                let mut vm = vec![1.0f32; kv_tok * batch * d];
                for v in vm[..batch * d].iter_mut() { *v = 0.0; }
                let kv_vmask = o.constant(Tensor::from_slice(&vm, kv_tok * batch, d));
                (kv_x, kv_pos, kv_vmask, None, kv_tok)
            }
            Some(rec) => {
                let pe_idx = self.pos_e.expect("CmmMemory::read: recall_k > 0 requires cmm.pos_e");
                assert!(batch >= 1, "CmmMemory::read: batch must be >= 1");
                let k_act = rec.filled.len() / batch;
                let kv_tok = 1 + m_l + k_act;
                let kv_x = o.vcat(&[sink, state.b.clone(), rec.tokens.clone()]);
                let pos_sb_base = o.slice_rows(&p[self.pos.0], 0, 1 + m_l);
                let pos_sb = o.repeat_rows(&pos_sb_base, batch);
                let pos_e = o.repeat_rows(&p[pe_idx.0], k_act * batch);
                let kv_pos = o.vcat(&[pos_sb, pos_e]);
                let mut vm = vec![1.0f32; kv_tok * batch * d];
                for v in vm[..batch * d].iter_mut() { *v = 0.0; }
                let e_base = (1 + m_l) * batch;
                for (i, &ok) in rec.filled.iter().enumerate() {
                    if !ok {
                        let row = e_base + i;
                        for v in vm[row * d..(row + 1) * d].iter_mut() { *v = 0.0; }
                    }
                }
                let kv_vmask = o.constant(Tensor::from_slice(&vm, kv_tok * batch, d));
                let amask = if rec.filled.iter().all(|&ok| ok) {
                    None
                } else {
                    let mut m = vec![0.0f32; batch * h * m_s * kv_tok];
                    for b in 0..batch {
                        for slot in 0..k_act {
                            if !rec.filled[slot * batch + b] {
                                let ki = 1 + m_l + slot;
                                for hd in 0..h {
                                    let bh = (b * h + hd) * m_s;
                                    for qi in 0..m_s {
                                        m[(bh + qi) * kv_tok + ki] = -1e4;
                                    }
                                }
                            }
                        }
                    }
                    Some(o.constant(Tensor::from_slice(&m, batch * h * m_s, kv_tok)))
                };
                (kv_x, kv_pos, kv_vmask, amask, kv_tok)
            }
        };

        let q_x = o.vcat(stm);
        let q_pos_base = o.slice_rows(&p[self.pos.0], 1 + m_l, m_s);
        let q_pos = o.repeat_rows(&q_pos_base, batch);
        let q_xb = o.layer_norm(&q_x, &p[blk.ln1_g.0], &p[blk.ln1_b.0], 1e-5);
        let kv_xb = o.layer_norm(&kv_x, &p[blk.ln1_g.0], &p[blk.ln1_b.0], 1e-5);
        let q_xp = o.add(&q_xb, &q_pos);
        let kv_xp = o.add(&kv_xb, &kv_pos);
        let q = o.linear(&q_xp, &p[blk.wq.0], None);
        let k = o.linear(&kv_xp, &p[blk.wk.0], None);
        let v_lin = o.linear(&kv_xb, &p[blk.wv.0], None);
        let v = o.mul(&v_lin, &kv_vmask);

        let to_heads = [1, 2, 0, 3];
        let qh = o.permute4(&q, [m_s, batch, h, dh], to_heads);
        let kh = o.permute4(&k, [kv_tok, batch, h, dh], to_heads);
        let vh = o.permute4(&v, [kv_tok, batch, h, dh], to_heads);
        let (qh, kh) = match blk.qk_norm {
            Some((qg, kg)) => (
                o.rms_norm(&qh, &p[qg.0], 1e-6),
                o.rms_norm(&kh, &p[kg.0], 1e-6),
            ),
            None => (qh, kh),
        };
        let e = batch * h;
        let sc_raw = o.bmm(&qh, &kh, e, m_s, dh, kv_tok, true);
        let sc = o.scalar_mul(&sc_raw, 1.0 / (dh as f32).sqrt());
        let sc = match kv_amask.as_ref() {
            Some(m) => o.add(&sc, m),
            None => sc,
        };
        let att = o.softmax_rows(&sc);
        let oh = o.bmm(&att, &vh, e, m_s, kv_tok, dh, false);
        let ot_p = o.permute4(&oh, [batch, h, m_s, dh], [2, 0, 1, 3]);
        let ot = o.reshape(&ot_p, m_s * batch, d);
        let ot = match blk.wg {
            Some(wg) => {
                let g_lin = o.linear(&q_xb, &p[wg.0], None);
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
        let out = o.add(&q_x, &a);
        (0..m_s).map(|t| o.slice_rows(&out, t * batch, batch)).collect()
    }

    fn map_state<A: Clone, B: Clone>(s: &CmmState<A>, f: &mut dyn FnMut(&A) -> B) -> CmmState<B> {
        CmmState {
            b: f(&s.b),
            recalled: s.recalled.as_ref().map(|r| Recall {
                tokens: f(&r.tokens),
                filled: r.filled.clone(),
            }),
        }
    }

    fn cadence(&self) -> NonZeroU32 { self.cfg.cadence }

    fn cost(&self, batch: usize, ticks: usize) -> Cost {
        let (s, d, j) = ((self.tokens() + self.cfg.recall_k) as u64, self.d as u64, self.cfg.blocks as u64);
        let r = self.cfg.recurrent_steps.max(1) as u64;
        let b = batch as u64;
        // per block: 6 d×d projections on S tokens (q,k,v,o,w1,w2) + 2·S²·d attention
        let macs = r * j * (6 * s * d * d + 2 * s * s * d) * b;
        let state = (self.cfg.m_l as u64) * d * b * 4;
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
            ..Default::default()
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

    #[test]
    fn recall_none_is_bit_identical_to_baseline() {
        let cfg = CtmCoreConfig { d_in: 4, d: 8, m_s: 3, nlm_hidden: 2, n_sync: 10, out_dims: 3, syn_depth: 1 };
        let mem0 = CmmConfig { m_l: 3, blocks: 1, heads: 2, residual: Residual::Gated, cadence: NonZeroU32::MIN, ..Default::default() };
        let mem2 = CmmConfig { recall_k: 2, ..mem0.clone() };
        let mut s0 = ParamStore::new();
        let mut s2 = ParamStore::new();
        let c0 = Ctm::<CmmMemory>::build_with("r", cfg.clone(), CoreOptions::cmm_v4(1), &mem0, &mut s0, &mut SimpleRng::new(42));
        let c2 = Ctm::<CmmMemory>::build_with("r", cfg, CoreOptions::cmm_v4(1), &mem2, &mut s2, &mut SimpleRng::new(42));
        // Parameter layout must match identically up to the trailing cmm.pos_e entry.
        assert_eq!(s0.entries.len() + 1, s2.entries.len());
        assert_eq!(s2.entries.last().unwrap().name, "cmm.pos_e");
        for i in 0..s0.entries.len() {
            assert_eq!(s0.entries[i].name, s2.entries[i].name);
            assert_eq!(s0.entries[i].offset, s2.entries[i].offset);
        }
        assert_eq!(&s0.data[..], &s2.data[..s0.data.len()]);

        let mut ea = Eager;
        let p0 = s0.lift(&mut ea);
        let p2 = s2.lift(&mut ea);
        let x = Ctm::<CmmMemory>::input(&mut ea, &[0.2, -0.5, 0.7, 0.1], 1, 4);
        let y0 = c0.forward(&mut ea, &p0, &[x.clone(), x.clone()], 1, &Reset::Learned);
        let y2 = c2.forward(&mut ea, &p2, &[x.clone(), x], 1, &Reset::Learned);
        for (a, b) in y0.iter().zip(&y2) {
            assert_eq!(a.data, b.data, "recall_k=2 with recalled=None diverged from baseline");
        }
    }

    #[test]
    fn recall_attached_eager_tape_empty_mask_and_fd() {
        let mut store = ParamStore::new();
        let mut rng = SimpleRng::new(101);
        let cfg = CtmCoreConfig { d_in: 4, d: 8, m_s: 3, nlm_hidden: 2, n_sync: 10, out_dims: 3, syn_depth: 1 };
        let mem = CmmConfig {
            m_l: 3,
            blocks: 1,
            heads: 2,
            residual: Residual::Gated,
            cadence: NonZeroU32::MIN,
            recurrent_steps: 2,
            sandwich_norm: true,
            recall_k: 2,
            ..Default::default()
        };
        let ctm = Ctm::<CmmMemory>::build_with("rc", cfg, CoreOptions::cmm_v4(1), &mem, &mut store, &mut rng);
        init_log_spaced_decay(&mut store, 0.35, 3.0);
        for e in &store.entries.clone() {
            if e.name.ends_with("gamma") {
                for k in 0..(e.rows * e.cols) { store.data[e.offset + k] = 0.35; }
            } else if e.name.ends_with("sink") || e.name.ends_with(".a0") {
                for k in 0..(e.rows * e.cols) { store.data[e.offset + k] = 0.1 * (k as f32 + 1.0).sin(); }
            }
        }
        let batch = 2usize;
        let k_act = 2usize;
        // Token-major [k_act * batch, d] = [4, 8]; member 0 has both slots filled, member 1 only slot 0.
        let tok_data: Vec<f32> = (0..k_act * batch * 8).map(|i| ((i * 7 + 3) as f32 * 0.29).cos()).collect();
        let filled = vec![true, true, true, false];
        let mut tok_mut_empty = tok_data.clone();
        // Mutate the unfilled slot (slot=1, member=1 -> row 3).
        for v in &mut tok_mut_empty[3 * 8..4 * 8] { *v = 999.0; }
        let xs: Vec<Vec<f32>> = (0..2)
            .map(|t| (0..batch * 4).map(|i| ((t * 11 + i * 5 + 1) as f32 * 0.33).sin()).collect())
            .collect();

        let mut ea = Eager;
        let pe = store.lift(&mut ea);
        let run_eager = |td: &[f32]| -> (Vec<Tensor>, bool) {
            let mut ea = Eager;
            let mut st = ctm.init(&mut ea, &pe, batch, &Reset::Learned);
            st.set_recall(Some(Recall {
                tokens: Tensor::from_slice(td, k_act * batch, 8),
                filled: filled.clone(),
            }));
            let mut ys = Vec::new();
            for xv in &xs {
                let x = Ctm::<CmmMemory>::input(&mut ea, xv, batch, 4);
                ys.push(ctm.step(&mut ea, &pe, &mut st, &x, batch));
            }
            let still_same = st.memory().recalled.as_ref().unwrap().filled == filled
                && st.memory().recalled.as_ref().unwrap().tokens.data == td;
            (ys, still_same)
        };
        let (y_e, unmodified) = run_eager(&tok_data);
        let (y_e_empty, _) = run_eager(&tok_mut_empty);
        assert!(unmodified, "state.recalled must remain read-only/unmodified");
        for (a, b) in y_e.iter().zip(&y_e_empty) {
            for (va, vb) in a.data.iter().zip(&b.data) {
                assert!((va - vb).abs() < 1e-6, "unfilled recall slot leaked into output: {va} vs {vb}");
            }
        }

        let eval = |st_data: &ParamStore| -> (f32, Vec<f32>, Vec<Vec<f32>>) {
            let mut t = Tape::new();
            let p = st_data.lift_tape(&mut t);
            let mut st = ctm.init(&mut t, &p, batch, &Reset::Learned);
            st.set_recall(Some(Recall {
                tokens: Ops::constant(&mut t, Tensor::from_slice(&tok_data, k_act * batch, 8)),
                filled: filled.clone(),
            }));
            let mut out = Vec::new();
            let mut tot = None;
            for (k, xv) in xs.iter().enumerate() {
                let x = Ctm::<CmmMemory>::input(&mut t, xv, batch, 4);
                let y = ctm.step(&mut t, &p, &mut st, &x, batch);
                out.push(t.vals[y.0].data.clone());
                let l = t.softmax_cross_entropy(y, vec![k % 3, (k + 1) % 3]);
                tot = Some(match tot { None => l, Some(a) => t.add(a, l) });
            }
            let root = tot.unwrap();
            let lv = t.vals[root.0].data[0];
            (lv, st_data.collect_grads(&t.backward(root), &p), out)
        };
        let (_, grad, y_t) = eval(&store);
        for (a, b) in y_e.iter().zip(&y_t) {
            for (va, vb) in a.data.iter().zip(b.iter()) {
                assert!((va - vb).abs() < 1e-5, "Recall Eager vs Tape mismatch: {va} vs {vb}");
            }
        }

        let mut indices: Vec<usize> = Vec::new();
        let pe_entry = store.entries.iter().find(|e| e.name == "cmm.pos_e").unwrap();
        for off in 0..(pe_entry.rows * pe_entry.cols) {
            indices.push(pe_entry.offset + off);
        }
        let mut probe = SimpleRng::new(131);
        for _ in 0..24 { indices.push(probe.below(store.data.len())); }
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
                eprintln!("RECALL CMM FD MISMATCH {} idx={} fd={} grad={} rel={}", en.name, i - en.offset, fd, grad[i], rel);
            }
            worst = worst.max(rel);
        }
        assert!(worst < 5e-2, "Recall CMM FD mismatch: worst rel={worst}");
    }

    #[test]
    fn read_every_tick_reads_ltm_without_overwriting_and_slot_gate_is_multitimescale() {
        use super::super::ctm::{CoreOptions, Ctm, CtmCoreConfig};
        let cfg = CtmCoreConfig { d_in: 4, d: 8, m_s: 3, nlm_hidden: 4, n_sync: 6, out_dims: 3, syn_depth: 1 };

        // 1. read_every_tick: odd tick changes with state.b while leaving state.b bit-identical
        let mut store = ParamStore::new();
        let mut rng = SimpleRng::new(71);
        let mem = CmmConfig {
            m_l: 4,
            blocks: 1,
            heads: 2,
            residual: Residual::Gated,
            cadence: NonZeroU32::new(2).unwrap(),
            read_every_tick: true,
            ..Default::default()
        };
        let ctm = Ctm::<CmmMemory>::build_with("ret", cfg.clone(), CoreOptions::cmm_v4(1), &mem, &mut store, &mut rng);
        for e in &store.entries.clone() {
            if e.name.ends_with("gamma") {
                for k in 0..(e.rows * e.cols) { store.data[e.offset + k] = 0.4; }
            }
        }
        let pe = store.lift(&mut Eager);
        let x0 = Ctm::<CmmMemory>::input(&mut Eager, &[0.2, -0.3, 0.5, 0.1], 1, 4);
        let x1 = Ctm::<CmmMemory>::input(&mut Eager, &[-0.1, 0.4, -0.2, 0.6], 1, 4);
        let mut st_a = ctm.init(&mut Eager, &pe, 1, &Reset::Learned);
        let _ = ctm.step(&mut Eager, &pe, &mut st_a, &x0, 1); // t=0 -> write tick
        assert_eq!(st_a.ticks(), 1);
        let mut st_b = st_a.clone();
        let perturbed: Vec<f32> = st_b.memory().b.data.iter().enumerate().map(|(i, v)| v + (i as f32 * 0.9).sin() * 0.7).collect();
        st_b.memory_mut().b = Tensor::from_slice(&perturbed, 4, 8);
        let b_before_a = st_a.memory().b.data.clone();
        let b_before_b = st_b.memory().b.data.clone();
        let ya = ctm.step(&mut Eager, &pe, &mut st_a, &x1, 1); // t=1 -> read-only tick
        let yb = ctm.step(&mut Eager, &pe, &mut st_b, &x1, 1);
        assert_eq!(st_a.memory().b.data, b_before_a, "odd tick must not overwrite LTM");
        assert_eq!(st_b.memory().b.data, b_before_b, "odd tick must not overwrite LTM");
        let diff: f32 = ya.data.iter().zip(&yb.data).map(|(a, b)| (a - b).abs()).sum();
        assert!(diff > 1e-4, "odd tick with read_every_tick must depend on LTM state.b (diff={diff})");

        // Backward check through read-only tick
        let mut tape = Tape::new();
        let pt = store.lift_tape(&mut tape);
        let mut st_t = ctm.init(&mut tape, &pt, 1, &Reset::Learned);
        let xt0 = Ctm::<CmmMemory>::input(&mut tape, &[0.2, -0.3, 0.5, 0.1], 1, 4);
        let xt1 = Ctm::<CmmMemory>::input(&mut tape, &[-0.1, 0.4, -0.2, 0.6], 1, 4);
        let _ = ctm.step(&mut tape, &pt, &mut st_t, &xt0, 1);
        let y1 = ctm.step(&mut tape, &pt, &mut st_t, &xt1, 1);
        let loss = tape.softmax_cross_entropy(y1, vec![1]);
        let g = store.collect_grads(&tape.backward(loss), &pt);
        assert!(g.iter().all(|v| v.is_finite()), "read_every_tick produced non-finite grad");

        // 2. ltm_slot_gate: monotonic biases -0.5..-4.5, slot 0 updates faster than last slot, finite non-zero grads
        let mut store2 = ParamStore::new();
        let mut rng2 = SimpleRng::new(97);
        let mem_g = CmmConfig {
            m_l: 4,
            blocks: 1,
            heads: 2,
            residual: Residual::Gated,
            cadence: NonZeroU32::MIN,
            ltm_slot_gate: true,
            ..Default::default()
        };
        let ctm_g = Ctm::<CmmMemory>::build_with("sg", cfg, CoreOptions::cmm_v4(1), &mem_g, &mut store2, &mut rng2);
        let gb_e = store2.entries.iter().find(|e| e.name == "cmm.ltm_gate.b").unwrap();
        let gb_vals = &store2.data[gb_e.offset..gb_e.offset + 4];
        assert!((gb_vals[0] - (-0.5)).abs() < 1e-6);
        assert!((gb_vals[3] - (-4.5)).abs() < 1e-6);
        assert!(gb_vals[0] > gb_vals[1] && gb_vals[1] > gb_vals[2] && gb_vals[2] > gb_vals[3]);
        for e in &store2.entries.clone() {
            if e.name.ends_with("gamma") {
                for k in 0..(e.rows * e.cols) { store2.data[e.offset + k] = 0.5; }
            }
        }
        let mut t2 = Tape::new();
        let p2 = store2.lift_tape(&mut t2);
        let mut st2 = ctm_g.init(&mut t2, &p2, 1, &Reset::Learned);
        let x2_0 = Ctm::<CmmMemory>::input(&mut t2, &[0.3, -0.5, 0.7, 0.2], 1, 4);
        let x2_1 = Ctm::<CmmMemory>::input(&mut t2, &[-0.4, 0.2, 0.8, -0.1], 1, 4);
        let _ = ctm_g.step(&mut t2, &p2, &mut st2, &x2_0, 1);
        let y2 = ctm_g.step(&mut t2, &p2, &mut st2, &x2_1, 1);
        let l2 = t2.softmax_cross_entropy(y2, vec![0]);
        let g2 = store2.collect_grads(&t2.backward(l2), &p2);
        assert!(g2.iter().all(|v| v.is_finite()), "ltm_slot_gate produced non-finite grad");
        for pname in ["cmm.ltm_gate.w", "cmm.ltm_gate.b"] {
            let e = store2.entries.iter().find(|e| e.name == pname).unwrap();
            let norm: f32 = g2[e.offset..e.offset + e.rows * e.cols].iter().map(|v| v * v).sum::<f32>().sqrt();
            assert!(norm > 0.0 && norm.is_finite(), "{pname} grad norm={norm}");
        }
    }
}
