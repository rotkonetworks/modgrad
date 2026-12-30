//! `Ctm<M>`: a compact CTM written once over [`Ops`], parameterised by its
//! [`WorkingMemory`]. `Ctm<NoMemory>` is the CTM; `Ctm<CmmMemory>` is the
//! Continuous Memory Machine. Everything except the memory is shared code,
//! so a comparison between the two measures the memory and nothing else.
//!
//! Per inner tick `t` (one input row `x_t [batch, d_in]` per tick):
//!   pre_t = LN(GLU(W_s · [z_{t-1}; x_t] + b_s))        synapse  → [batch, d]
//!   A     ← push(pre_t), keep the last `M_S`            STM window
//!   Ã     = memory.update(A)  (every `cadence` ticks; else Ã = A)
//!   z_t   = NLM(Ã)   per-neuron 2-stage grouped GLU MLP over the window
//!   α     ← r ⊙ α + z[l] ⊙ z[r],  β ← r ⊙ β + 1        sync accumulators
//!   y_t   = W_o · (α / β) + b_o                         logits (`SyncNorm::Linear`)
//!
//! The synapse is a single gated linear layer rather than the U-Net of the
//! main CTM: both arms share it, and the question here is the memory.

use modgrad_autograd::{Ops, Tensor};
use modgrad_compute::neuron::SimpleRng;
use serde::{Deserialize, Serialize};

use super::memory::{CmmState, Recall, Reset, WorkingMemory};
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
    /// Synapse depth. 1: one gated linear layer. D > 1: the CTM paper's
    /// U-Net (`SynapseUNET`; depth 8 on mazes and ImageNet): widths
    /// linspace(d, 16, D), D − 1 down and up blocks of Linear → LN → SiLU,
    /// each up block's output added to its level's down output, then LN.
    #[serde(default = "one")]
    pub syn_depth: usize,
}

fn one() -> usize { 1 }

impl CtmCoreConfig {
    /// Empirically optimal `SynapseUNET` depth as a function of neuron width `d`
    /// (from controlled 31-arm real-time RL ablations: optimal depth scales with width;
    /// `syn_depth = 6` at `d = 128` matched `syn_depth = 4` latency while adding +5.7 pts
    /// vs strong opponents and +7.8% cross-round adaptation).
    pub fn recommended_syn_depth(d: usize) -> usize {
        if d <= 112 {
            4
        } else if d <= 144 {
            6
        } else {
            8
        }
    }
}

/// Initial recurrent state of the core.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum InitState {
    /// Learned `z0 [1, d]` and STM `a0 [M_S, d]` (CTM paper; our default).
    Learned,
    /// Zero buffers, not parameters (CMM App. A.1: `B⁰` is the CMM's only
    /// learned initial state).
    Zeros,
}

/// Neuron-level model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Nlm {
    /// Window → 2h → GLU → 2 → GLU per neuron (CTM paper's depth-1 NLM of
    /// width `nlm_hidden`; our default).
    TwoStage,
    /// One per-neuron SuperLinear `M_S → 2`, then GLU (CMM's description of
    /// the CTM NLM, its eq. 2).
    SuperGlu,
    /// `SuperGlu` followed by a LayerNorm over the `d` neurons (CMM eq. 14).
    SuperGluLn,
}

/// Which neuron pairs the synchronisation reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Pairing {
    /// `n_sync` distinct ordered pairs with `l != r` (our default).
    Distinct,
    /// `n_sync` pairs drawn uniformly without replacement from all `d²`
    /// ordered pairs, self-pairs allowed (CMM App. A.3).
    Ordered,
}

/// Construction options that are not part of the serialized shape config:
/// the knobs that move the core between our defaults and the CMM paper's
/// description (Regan et al., arXiv 2610.07907, App. A). `Default` is our
/// historical behaviour, bit for bit; [`CoreOptions::cmm_paper`] is the
/// paper's CMM core.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoreOptions {
    pub init_state: InitState,
    pub nlm: Nlm,
    pub pairing: Pairing,
    /// After the linear-normalised sync ratio: `+1e-8`, then RMSNorm with a
    /// learned per-pair scale (CMM App. A.3).
    pub sync_rmsnorm: bool,
    /// LayerNorm on the synapse output before it enters the STM. Our
    /// default (on) keeps it for every synapse; the paper's U-Net already
    /// ends in a LayerNorm, so the faithful U-Net config turns it off.
    pub syn_out_ln: bool,
    /// Synapse linear biases drawn `U(−1/√fan_in, 1/√fan_in)` (PyTorch's
    /// `nn.Linear` default, what the papers' code uses) instead of zeros.
    /// Needed with `InitState::Zeros`: an all-zero input row (z = 0 at tick 0
    /// and an all-zero observation) stays exactly zero through zero-bias
    /// linears, every LayerNorm on it scales the gradient by 1/√eps ≈ 316,
    /// and through a depth-8 U-Net that overflows f32 (seen: −inf on the
    /// first step of recall seed 0).
    #[serde(default)]
    pub syn_bias_uniform: bool,
    /// Learned Ouro-style exit gate over the sync readout (`λ_t = σ(w · s_t + b)`).
    /// When `false` (default), no exit-gate parameters are allocated or drawn from RNG.
    #[serde(default)]
    pub exit_gate: bool,
}

impl Default for CoreOptions {
    fn default() -> Self {
        Self { init_state: InitState::Learned, nlm: Nlm::TwoStage, pairing: Pairing::Distinct, sync_rmsnorm: false, syn_out_ln: true, syn_bias_uniform: false, exit_gate: false }
    }
}

impl CoreOptions {
    /// The CMM paper's core (App. A.1, A.3): zero initial z and STM, SuperGLU
    /// NLM + LayerNorm, ordered pairs with self-pairs, RMSNorm sync tail, no
    /// extra LayerNorm after the (U-Net) synapse, PyTorch-default synapse
    /// biases.
    pub fn cmm_paper() -> Self {
        Self { init_state: InitState::Zeros, nlm: Nlm::SuperGluLn, pairing: Pairing::Ordered, sync_rmsnorm: true, syn_out_ln: false, syn_bias_uniform: true, exit_gate: false }
    }

    /// The CTM baseline as the CMM paper describes it: learned initial state
    /// (§3.1, App. A.1 "Unlike the CTM ..."), SuperGLU NLM without the CMM's
    /// added LayerNorm (eq. 14), and the same sync readout as the CMM
    /// (App. A.3 describes "our implementation", shared by both).
    pub fn ctm_paper() -> Self {
        Self { init_state: InitState::Learned, nlm: Nlm::SuperGlu, ..Self::cmm_paper() }
    }

    /// Empirically recommended CMM configuration for real-time control / RL
    /// (validated across 31 controlled ablations): learned initial state,
    /// `Nlm::TwoStage` private MLPs, `Pairing::Distinct`, RMS-normalised sync,
    /// uniform synapse biases, and `syn_out_ln` enabled only when `syn_depth <= 1`
    /// (since `SynapseUNET` already ends in a LayerNorm).
    pub fn cmm_v4(syn_depth: usize) -> Self {
        Self {
            init_state: InitState::Learned,
            nlm: Nlm::TwoStage,
            pairing: Pairing::Distinct,
            sync_rmsnorm: true,
            syn_out_ln: syn_depth <= 1,
            syn_bias_uniform: true,
            exit_gate: false,
        }
    }

    /// Enable or disable the learned Ouro-style exit gate (`exit.w`, `exit.b`).
    pub fn with_exit_gate(mut self, on: bool) -> Self {
        self.exit_gate = on;
        self
    }
}

/// Initialise every `*.sync.decay` parameter in `store` with log-spaced values
/// in `[min_decay, max_decay]` (e.g. `0.35..4.5`), avoiding the initial kink at
/// `0.0` where `exp(-clamp(0))` has a one-sided derivative and giving the sync
/// bank immediate multi-timescale coverage from tick 0.
pub fn init_log_spaced_decay(store: &mut ParamStore, min_decay: f32, max_decay: f32) {
    let lo = min_decay.max(1e-4);
    let hi = max_decay.max(lo);
    let ratio = hi / lo;
    let ranges: Vec<(usize, usize)> = store
        .entries
        .iter()
        .filter(|e| e.name.ends_with("sync.decay"))
        .map(|e| (e.offset, e.rows * e.cols))
        .collect();
    for (offset, n) in ranges {
        let denom = n.saturating_sub(1).max(1) as f32;
        for k in 0..n {
            let frac = k as f32 / denom;
            store.data[offset + k] = lo * ratio.powf(frac);
        }
    }
}

pub struct Ctm<M: WorkingMemory> {
    pub cfg: CtmCoreConfig,
    pub mem: M,
    syn_w: P, syn_b: P,
    syn_ln_g: P, syn_ln_b: P,
    /// U-Net synapse (`syn_depth` > 1): the first projection, then per level
    /// the down, up and skip-LN parameters, `(w, b, ln g, ln b)` each.
    unet: Vec<[P; 4]>,
    pub opts: CoreOptions,
    /// `None` under [`InitState::Zeros`].
    z0: Option<P>, a0: Option<P>,
    nlm1_w: P, nlm1_b: P,
    /// Second NLM stage (`Nlm::TwoStage`) or the NLM LayerNorm (`SuperGluLn`).
    nlm2_w: Option<P>, nlm2_b: Option<P>,
    decay: P,
    /// RMSNorm scale on the sync vector (`sync_rmsnorm`).
    sync_g: Option<P>,
    out_w: P, out_b: P,
    exit_w: Option<P>, exit_b: Option<P>,
    pairs_l: Vec<usize>,
    pairs_r: Vec<usize>,
}

/// Per-episode state of one block, carried from tick to tick.
#[derive(Clone)]
pub struct BlockState<V: Clone, MS> {
    /// Post-activations `[batch, d]` after the last tick (what other blocks read).
    pub z: V,
    stm: Vec<V>,
    alpha: Option<V>,
    /// Decay-weighted count `β ← r ⊙ β + 1`, so the readout α/β is a
    /// weighted MEAN of the pair products (`SyncNorm::Linear`), bounded in
    /// the number of ticks. (A raw sum grows with ticks and broke
    /// run-longer: parity 99% at the trained 8 ticks, 51% at 32.)
    beta: Option<V>,
    r: V,
    mem: MS,
    t: usize,
}

impl<V: Clone, MS> BlockState<V, MS> {
    /// The working memory's per-episode state (e.g. the CMM's LTM bank,
    /// `CmmState::b`). Read-only.
    pub fn memory(&self) -> &MS { &self.mem }
    /// Mutable access to the working memory's per-episode state.
    pub fn memory_mut(&mut self) -> &mut MS { &mut self.mem }
    /// Ticks taken since `init`.
    pub fn ticks(&self) -> usize { self.t }
    /// Whether the sync accumulators `(alpha, beta)` have been initialised
    /// (true after at least one tick).
    pub fn has_sync_accum(&self) -> bool { self.alpha.is_some() }
    /// Short-term memory window slices (oldest to newest), each `[batch, d]`.
    pub fn stm(&self) -> &[V] { &self.stm }
    /// Exponentially decayed pair-product accumulator `[batch, n_sync]`.
    pub fn alpha(&self) -> Option<&V> { self.alpha.as_ref() }
    /// Exponentially decayed weight accumulator `[batch, n_sync]`.
    pub fn beta(&self) -> Option<&V> { self.beta.as_ref() }
    /// Bucket key for batching independent host states into a single batched
    /// `Tape` / `Eager` forward-backward pass. States with the same bucket key
    /// share `(has_sync_accum, t % cadence)`, so `Ctm::step` takes the exact
    /// same branch on every tick across all rows of the batch.
    pub fn batch_bucket_key(&self, cadence: usize) -> usize {
        let c = cadence.max(1);
        (if self.alpha.is_some() { c } else { 0 }) + (self.t % c)
    }
}

impl<MS> BlockState<Tensor, MS> {
    /// Stack `B` single-sample (`batch == 1`) host states into one `[B, ...]`
    /// batched host state using `stack_mem` for the working-memory state.
    /// All input states must share the same `batch_bucket_key(cadence)`.
    pub fn stack_host(
        states: &[&Self],
        stack_mem: impl FnOnce(&[&MS]) -> MS,
    ) -> Self {
        assert!(!states.is_empty(), "stack_host: empty states slice");
        let b = states.len();
        let d = states[0].z.cols;
        let ms = states[0].stm.len();
        let mut z = Vec::with_capacity(b * d);
        for st in states {
            debug_assert_eq!(st.z.rows, 1);
            debug_assert_eq!(st.z.cols, d);
            z.extend_from_slice(&st.z.data);
        }
        let mut stm = Vec::with_capacity(ms);
        for m in 0..ms {
            let mut s = Vec::with_capacity(b * d);
            for st in states {
                s.extend_from_slice(&st.stm[m].data);
            }
            stm.push(Tensor { data: s, rows: b, cols: d });
        }
        let (alpha, beta) = if let Some(a0) = &states[0].alpha {
            let ns = a0.cols;
            let mut a = Vec::with_capacity(b * ns);
            let mut be = Vec::with_capacity(b * ns);
            for st in states {
                a.extend_from_slice(&st.alpha.as_ref().expect("mismatched alpha presence").data);
                be.extend_from_slice(&st.beta.as_ref().expect("mismatched beta presence").data);
            }
            (Some(Tensor { data: a, rows: b, cols: ns }), Some(Tensor { data: be, rows: b, cols: ns }))
        } else {
            (None, None)
        };
        let mem_refs: Vec<&MS> = states.iter().map(|s| &s.mem).collect();
        let mem = stack_mem(&mem_refs);
        Self {
            z: Tensor { data: z, rows: b, cols: d },
            stm,
            alpha,
            beta,
            r: states[0].r.clone(),
            mem,
            t: states[0].t,
        }
    }
}

impl<V: Clone> BlockState<V, CmmState<V>> {
    /// Construct a CMM block state from raw components (e.g. from a GPU rollout pool).
    pub fn from_cmm_parts(
        z: V,
        stm: Vec<V>,
        alpha: Option<V>,
        beta: Option<V>,
        r: V,
        mem_b: V,
        t: usize,
    ) -> Self {
        Self { z, stm, alpha, beta, r, mem: CmmState { b: mem_b, recalled: None }, t }
    }

    /// Attach read-only episodic recall tokens for subsequent memory updates.
    pub fn set_recall(&mut self, recall: Option<Recall<V>>) {
        self.mem.recalled = recall;
    }

    /// Clear any attached episodic recall tokens.
    pub fn clear_recall(&mut self) {
        self.mem.recalled = None;
    }
}

impl BlockState<Tensor, CmmState<Tensor>> {
    /// Stack `B` single-sample CMM host states into one `[B, ...]` batched host
    /// state (`mem.b` is token-major `[M_L * B, d]` matching `CmmMemory`).
    /// Also stacks optional `mem.recalled` tokens into `[K * B, d]` with `None`
    /// members marked unfilled.
    pub fn stack_cmm(states: &[&Self]) -> Self {
        assert!(!states.is_empty(), "stack_cmm: empty states slice");
        let b = states.len();
        let d = states[0].z.cols;
        let m_l = states[0].mem.b.rows;
        Self::stack_host(states, |mems| {
            let mut mb = Vec::with_capacity(m_l * b * d);
            for tok in 0..m_l {
                for m in mems {
                    mb.extend_from_slice(&m.b.data[tok * d..(tok + 1) * d]);
                }
            }
            let recalled = if mems.iter().all(|m| m.recalled.is_none()) {
                None
            } else {
                let first = mems.iter().find_map(|m| m.recalled.as_ref()).unwrap();
                let k = first.filled.len();
                assert!(k >= 1 && first.tokens.rows == k && first.tokens.cols == d, "stack_cmm: invalid recall shape");
                let mut tok_data = vec![0.0f32; k * b * d];
                let mut filled = vec![false; k * b];
                for (bi, m) in mems.iter().enumerate() {
                    if let Some(r) = &m.recalled {
                        assert_eq!(r.filled.len(), k, "stack_cmm: mismatched recall slot count");
                        assert_eq!((r.tokens.rows, r.tokens.cols), (k, d), "stack_cmm: mismatched recall tensor shape");
                        for slot in 0..k {
                            let dst = slot * b + bi;
                            filled[dst] = r.filled[slot];
                            tok_data[dst * d..(dst + 1) * d]
                                .copy_from_slice(&r.tokens.data[slot * d..(slot + 1) * d]);
                        }
                    }
                }
                Some(Recall {
                    tokens: Tensor { data: tok_data, rows: k * b, cols: d },
                    filled,
                })
            };
            CmmState { b: Tensor { data: mb, rows: m_l * b, cols: d }, recalled }
        })
    }

    /// Split a `[B, ...]` batched CMM host state back into `B` single-sample
    /// (`batch == 1`) host states. Inverse of [`Self::stack_cmm`].
    pub fn unstack_cmm(&self) -> Vec<Self> {
        let b = self.z.rows;
        let d = self.z.cols;
        assert!(b >= 1, "unstack_cmm: batch must be >= 1");
        assert_eq!(self.mem.b.rows % b, 0, "unstack_cmm: mem.b rows not divisible by batch");
        let m_l = self.mem.b.rows / b;
        let mut out = Vec::with_capacity(b);
        for row in 0..b {
            let z = Tensor {
                data: self.z.data[row * d..(row + 1) * d].to_vec(),
                rows: 1,
                cols: d,
            };
            let stm = self.stm.iter().map(|s| Tensor {
                data: s.data[row * d..(row + 1) * d].to_vec(),
                rows: 1,
                cols: d,
            }).collect();
            let alpha = self.alpha.as_ref().map(|a| {
                let r = if a.rows == 1 { 0 } else { row };
                Tensor {
                    data: a.data[r * a.cols..(r + 1) * a.cols].to_vec(),
                    rows: 1,
                    cols: a.cols,
                }
            });
            let beta = self.beta.as_ref().map(|be| {
                let r = if be.rows == 1 { 0 } else { row };
                Tensor {
                    data: be.data[r * be.cols..(r + 1) * be.cols].to_vec(),
                    rows: 1,
                    cols: be.cols,
                }
            });
            let mut mb = Vec::with_capacity(m_l * d);
            for tok in 0..m_l {
                let off = (tok * b + row) * d;
                mb.extend_from_slice(&self.mem.b.data[off..off + d]);
            }
            let recalled = self.mem.recalled.as_ref().and_then(|rec| {
                assert_eq!(rec.filled.len() % b, 0, "unstack_cmm: recall filled len not divisible by batch");
                let k = rec.filled.len() / b;
                let mut tok_data = Vec::with_capacity(k * d);
                let mut filled = Vec::with_capacity(k);
                for slot in 0..k {
                    let src = slot * b + row;
                    filled.push(rec.filled[src]);
                    tok_data.extend_from_slice(&rec.tokens.data[src * d..(src + 1) * d]);
                }
                if filled.iter().any(|&ok| ok) {
                    Some(Recall {
                        tokens: Tensor { data: tok_data, rows: k, cols: d },
                        filled,
                    })
                } else {
                    None
                }
            });
            out.push(Self {
                z,
                stm,
                alpha,
                beta,
                r: self.r.clone(),
                mem: CmmState {
                    b: Tensor { data: mb, rows: m_l, cols: d },
                    recalled,
                },
                t: self.t,
            });
        }
        out
    }

    /// Extract strictly pure internal CMM state tokens for batch row `row`,
    /// returned as `(role, tick, pos, vec)` tuples of width `d = self.z.cols`.
    ///
    /// Layout (zero raw observations, zero external labels):
    /// - `role = 0, pos = 0`: live neuron activation `z[row]`
    /// - `role = 1, pos = m`: short-term memory slot `stm[m][row]`
    /// - `role = 2, pos = s`: persistent Matrix LTM slot `mem.b[s * batch + row]`
    /// - `role = 3, pos = c`: normalized sync `alpha / sqrt(|beta| + 1e-4)` chunked into `d`-wide vectors
    pub fn extract_latent_tokens(&self, row: usize) -> Vec<(u16, u16, u32, Vec<f32>)> {
        let batch = self.z.rows;
        let d = self.z.cols;
        assert!(row < batch, "extract_latent_tokens: row {row} >= batch {batch}");
        let mut out = Vec::with_capacity(1 + self.stm.len() + self.mem.b.rows / batch + 2);

        // role 0: live activation z
        out.push((0, 0, 0, self.z.data[row * d..(row + 1) * d].to_vec()));

        // role 1: STM slots
        for (m, s) in self.stm.iter().enumerate() {
            debug_assert_eq!(s.rows, batch);
            debug_assert_eq!(s.cols, d);
            out.push((1, 0, m as u32, s.data[row * d..(row + 1) * d].to_vec()));
        }

        // role 2: persistent Matrix LTM slots (token-major [m_l * batch, d])
        debug_assert_eq!(self.mem.b.cols, d);
        let m_l = self.mem.b.rows / batch;
        for slot in 0..m_l {
            let r = slot * batch + row;
            out.push((2, 0, slot as u32, self.mem.b.data[r * d..(r + 1) * d].to_vec()));
        }

        // role 3: normalized neural synchronization, chunked to width d (zero-padded)
        if let (Some(alpha), Some(beta)) = (&self.alpha, &self.beta) {
            let ns = alpha.cols;
            let mut sync = vec![0.0f32; ns];
            let a_base = if alpha.rows == 1 { 0 } else { row * ns };
            let b_base = if beta.rows == 1 { 0 } else { row * ns };
            for k in 0..ns {
                sync[k] = alpha.data[a_base + k] / (beta.data[b_base + k].abs() + 1e-4).sqrt();
            }
            for (c, chunk) in sync.chunks(d).enumerate() {
                let mut v = vec![0.0f32; d];
                v[..chunk.len()].copy_from_slice(chunk);
                out.push((3, 0, c as u32, v));
            }
        }
        out
    }
}

/// `n` pairs drawn uniformly without replacement from all `d²` ordered
/// pairs `(l, r)`, self-pairs allowed (CMM App. A.3).
pub fn ordered_pairs(d: usize, n: usize, rng: &mut SimpleRng) -> (Vec<usize>, Vec<usize>) {
    assert!(n <= d * d, "{n} ordered pairs requested from {d} neurons");
    let mut seen = std::collections::HashSet::with_capacity(n);
    let (mut l, mut r) = (Vec::with_capacity(n), Vec::with_capacity(n));
    while l.len() < n {
        let (a, b) = (rng.below(d), rng.below(d));
        if seen.insert((a, b)) { l.push(a); r.push(b); }
    }
    (l, r)
}

/// `n` distinct sync pairs `(l, r)` over `d` neurons with `l != r`.
/// Invariant (tested): no self-pairs and no repeated pair. Self-pairs make
/// the readout a squared activation rather than a synchronisation.
pub fn distinct_pairs(d: usize, n: usize, rng: &mut SimpleRng) -> (Vec<usize>, Vec<usize>) {
    assert!(d >= 2, "sync pairs need d >= 2 neurons, got {d}");
    assert!(n <= d * (d - 1), "{n} distinct ordered pairs requested from {d} neurons");
    let mut seen = std::collections::HashSet::with_capacity(n);
    let (mut l, mut r) = (Vec::with_capacity(n), Vec::with_capacity(n));
    while l.len() < n {
        let (a, b) = (rng.below(d), rng.below(d));
        if a != b && seen.insert((a, b)) { l.push(a); r.push(b); }
    }
    (l, r)
}

/// Fixed-point ("settle") penalty `μ · mean((z_k − z_{k−1})²)` on the last
/// tick's state change. Training with it plus a random answer tick makes the
/// tick map contractive, so running longer does not change the answer
/// (tests/block_invariants.rs: without it 1 of 3 seeds expands, ρ_z 1.028,
/// and another loses 3 points at 4× the trained horizon; with μ = 1 all
/// three contract, ρ_z 0.92–0.98, and stay at 100% to 4×).
pub fn settle_penalty<O: Ops>(o: &mut O, z_prev: &O::Val, z_last: &O::Val, mu: f32) -> O::Val {
    let (r, c) = o.shape(z_last);
    let dz = o.sub(z_last, z_prev);
    let sq = o.mul(&dz, &dz);
    let s = o.sum(&sq);
    o.scalar_mul(&s, mu / (r * c) as f32)
}

impl<M: WorkingMemory> Ctm<M> {
    /// Register every parameter (core + memory) into `store` under `ctm.*`.
    pub fn build(cfg: CtmCoreConfig, mem_cfg: &M::Config, store: &mut ParamStore, rng: &mut SimpleRng) -> Self {
        Self::build_prefixed("ctm", cfg, mem_cfg, store, rng)
    }

    /// Like [`Self::build`] with parameter names under `{prefix}.*`, so several
    /// blocks can share one [`ParamStore`].
    pub fn build_prefixed(prefix: &str, cfg: CtmCoreConfig, mem_cfg: &M::Config, store: &mut ParamStore, rng: &mut SimpleRng) -> Self {
        Self::build_with(prefix, cfg, CoreOptions::default(), mem_cfg, store, rng)
    }

    /// Like [`Self::build_prefixed`] with explicit [`CoreOptions`]. With
    /// `CoreOptions::default()` the parameters, their order and the RNG draws
    /// are exactly those of `build_prefixed`.
    pub fn build_with(prefix: &str, cfg: CtmCoreConfig, opts: CoreOptions, mem_cfg: &M::Config, store: &mut ParamStore, rng: &mut SimpleRng) -> Self {
        let (d, di, ms, h, ns) = (cfg.d, cfg.d_in, cfg.m_s, cfg.nlm_hidden, cfg.n_sync);
        let n = |x: &str| format!("{prefix}.{x}");
        let syn_w = store.add(n("syn.w"), 2 * d, d + di, Init::Normal(1.0 / ((d + di) as f32).sqrt()), rng);
        let bias = |fan_in: usize| if opts.syn_bias_uniform { Init::Uniform(1.0 / (fan_in as f32).sqrt()) } else { Init::Zeros };
        let syn_b = store.add(n("syn.b"), 1, 2 * d, bias(d + di), rng);
        let syn_ln_g = store.add(n("syn.ln.g"), 1, d, Init::Ones, rng);
        let syn_ln_b = store.add(n("syn.ln.b"), 1, d, Init::Zeros, rng);
        let mut unet = Vec::new();
        if cfg.syn_depth > 1 {
            let nd = cfg.syn_depth;
            let w: Vec<usize> = (0..nd).map(|i| (d as f32 + (16.0f32.min(d as f32) - d as f32) * i as f32 / (nd - 1) as f32).round() as usize).collect();
            let layer = |name: String, out: usize, inp: usize, store: &mut ParamStore, rng: &mut SimpleRng| -> [P; 4] {
                [store.add(format!("{name}.w"), out, inp, Init::Normal(1.0 / (inp as f32).sqrt()), rng),
                 store.add(format!("{name}.b"), 1, out, bias(inp), rng),
                 store.add(format!("{name}.ln.g"), 1, out, Init::Ones, rng),
                 store.add(format!("{name}.ln.b"), 1, out, Init::Zeros, rng)]
            };
            unet.push(layer(n("syn.u.first"), w[0], d + di, store, rng));
            for i in 0..nd - 1 {
                unet.push(layer(n(&format!("syn.u.down{i}")), w[i + 1], w[i], store, rng));
                unet.push(layer(n(&format!("syn.u.up{i}")), w[i], w[i + 1], store, rng));
                let g = store.add(n(&format!("syn.u.skip{i}.g")), 1, w[i], Init::Ones, rng);
                let b = store.add(n(&format!("syn.u.skip{i}.b")), 1, w[i], Init::Zeros, rng);
                unet.push([g, b, g, b]);
            }
        }
        let (z0, a0) = match opts.init_state {
            InitState::Learned => (
                Some(store.add(n("z0"), 1, d, Init::Normal(0.1), rng)),
                Some(store.add(n("a0"), ms, d, Init::Normal(0.1), rng)),
            ),
            InitState::Zeros => (None, None),
        };
        let (nlm1_w, nlm1_b, nlm2_w, nlm2_b) = match opts.nlm {
            Nlm::TwoStage => (
                store.add(n("nlm1.w"), d, 2 * h * ms, Init::Normal(1.0 / (ms as f32).sqrt()), rng),
                store.add(n("nlm1.b"), 1, d * 2 * h, Init::Zeros, rng),
                Some(store.add(n("nlm2.w"), d, 2 * h, Init::Normal(1.0 / (h as f32).sqrt()), rng)),
                Some(store.add(n("nlm2.b"), 1, d * 2, Init::Zeros, rng)),
            ),
            Nlm::SuperGlu | Nlm::SuperGluLn => {
                let w = store.add(n("nlm1.w"), d, 2 * ms, Init::Normal(1.0 / (ms as f32).sqrt()), rng);
                let b = store.add(n("nlm1.b"), 1, d * 2, Init::Zeros, rng);
                let (g, beta) = if opts.nlm == Nlm::SuperGluLn {
                    (Some(store.add(n("nlm.ln.g"), 1, d, Init::Ones, rng)), Some(store.add(n("nlm.ln.b"), 1, d, Init::Zeros, rng)))
                } else { (None, None) };
                (w, b, g, beta)
            }
        };
        let decay = store.add(n("sync.decay"), 1, ns, Init::Zeros, rng);
        let sync_g = opts.sync_rmsnorm.then(|| store.add(n("sync.rms.g"), 1, ns, Init::Ones, rng));
        let out_w = store.add(n("out.w"), cfg.out_dims, ns, Init::Normal(1.0 / (ns as f32).sqrt()), rng);
        let out_b = store.add(n("out.b"), 1, cfg.out_dims, Init::Zeros, rng);
        let (pairs_l, pairs_r) = match opts.pairing {
            Pairing::Distinct => distinct_pairs(d, ns, rng),
            Pairing::Ordered => ordered_pairs(d, ns, rng),
        };
        let mem = M::build(mem_cfg, d, ms, store, rng);
        let (exit_w, exit_b) = if opts.exit_gate {
            (
                Some(store.add(n("exit.w"), 1, ns, Init::Normal(1.0 / (ns as f32).sqrt()), rng)),
                Some(store.add(n("exit.b"), 1, 1, Init::Zeros, rng)),
            )
        } else {
            (None, None)
        };
        Ctm { cfg, mem, syn_w, syn_b, syn_ln_g, syn_ln_b, unet, opts, z0, a0, nlm1_w, nlm1_b, nlm2_w, nlm2_b, decay, sync_g, out_w, out_b, exit_w, exit_b, pairs_l, pairs_r }
    }

    /// Exit-gate parameter handles `(exit.w, exit.b)` if built with `CoreOptions::with_exit_gate(true)`.
    pub fn exit_params(&self) -> Option<(P, P)> {
        Some((self.exit_w?, self.exit_b?))
    }

    /// The sync pairs `(left, right)`.
    pub fn pairs(&self) -> (&[usize], &[usize]) { (&self.pairs_l, &self.pairs_r) }

    /// Fresh episode state.
    pub fn init<O: Ops>(&self, o: &mut O, p: &[O::Val], batch: usize, reset: &Reset<'_>) -> BlockState<O::Val, M::State<O::Val>> {
        let ms = self.cfg.m_s;
        let mem = self.mem.init(o, p, batch, reset);
        let d = self.cfg.d;
        let (z, stm) = match (self.z0, self.a0) {
            (Some(z0), Some(a0)) => (
                o.repeat_rows(&p[z0.0], batch),
                (0..ms).map(|t| { let row = o.slice_rows(&p[a0.0], t, 1); o.repeat_rows(&row, batch) }).collect(),
            ),
            _ => (
                o.constant(Tensor::zeros(batch, d)),
                (0..ms).map(|_| o.constant(Tensor::zeros(batch, d))).collect(),
            ),
        };
        let r = o.exp_neg_clamp(&p[self.decay.0], 0.0, 15.0);
        BlockState { z, stm, alpha: None, beta: None, r, mem, t: 0 }
    }

    /// Checkpoint support (memory-free block): the carried state as values
    /// `[z, stm_0..stm_{M_S-1}, alpha, beta]` (alpha/beta absent before the
    /// first tick) and the tick count. `r` is not included: it is a function
    /// of the parameters and is recomputed by [`Self::state_from_parts`].
    pub fn state_parts<V: Clone>(st: &BlockState<V, ()>) -> (Vec<V>, usize) {
        let mut v = vec![st.z.clone()];
        v.extend(st.stm.iter().cloned());
        if let (Some(a), Some(b)) = (&st.alpha, &st.beta) { v.push(a.clone()); v.push(b.clone()); }
        (v, st.t)
    }

    /// Rebuild a state from [`Self::state_parts`] values (e.g. tape leaves),
    /// recomputing `r` from the parameters `p` so its gradient flows.
    pub fn state_from_parts<O: Ops>(&self, o: &mut O, p: &[O::Val], parts: Vec<O::Val>, t: usize) -> BlockState<O::Val, ()> {
        let ms = self.cfg.m_s;
        let has_ab = parts.len() == 1 + ms + 2;
        assert!(has_ab || parts.len() == 1 + ms, "state_from_parts: {} parts", parts.len());
        let mut it = parts.into_iter();
        let z = it.next().unwrap();
        let stm: Vec<O::Val> = (0..ms).map(|_| it.next().unwrap()).collect();
        let (alpha, beta) = if has_ab { (it.next(), it.next()) } else { (None, None) };
        let r = o.exp_neg_clamp(&p[self.decay.0], 0.0, 15.0);
        BlockState { z, stm, alpha, beta, r, mem: (), t }
    }

    /// One tick with input `x [batch, d_in]`; returns this tick's logits.
    pub fn step<O: Ops>(&self, o: &mut O, p: &[O::Val], st: &mut BlockState<O::Val, M::State<O::Val>>, x: &O::Val, batch: usize) -> O::Val {
        self.tick(o, p, st, x, batch);
        self.readout(o, p, st)
    }

    /// The tick without the readout: synapse, STM, memory, NLM → `st.z`.
    /// For callers that read the state their own way (CTM-LM's grouped
    /// slot readout); `step` is `tick` then the sync readout.
    pub fn tick<O: Ops>(&self, o: &mut O, p: &[O::Val], st: &mut BlockState<O::Val, M::State<O::Val>>, x: &O::Val, batch: usize) {
        let (d, ms, h) = (self.cfg.d, self.cfg.m_s, self.cfg.nlm_hidden);
        let zx = o.hcat(&st.z, x);
        let pre = if self.unet.is_empty() {
            let s = o.linear(&zx, &p[self.syn_w.0], None);
            let s = o.bias_add(&s, &p[self.syn_b.0]);
            o.grouped_glu(&s, 1, d)
        } else {
            self.unet_synapse(o, p, &zx)
        };
        // Normalise what enters the recurrence. Without it z grew without
        // bound (×~1.5 every two ticks) and nothing survived past the
        // trained horizon; the main CTM's U-Net synapse has the same LNs.
        let pre = if self.opts.syn_out_ln { o.layer_norm(&pre, &p[self.syn_ln_g.0], &p[self.syn_ln_b.0], 1e-5) } else { pre };
        st.stm.remove(0);
        st.stm.push(pre);
        let read = if st.t % self.mem.cadence().get() as usize == 0 {
            self.mem.update(o, p, &mut st.mem, &st.stm, batch, None)
        } else {
            self.mem.read(o, p, &st.mem, &st.stm, batch)
        };
        st.t += 1;
        // [batch, M_S·d] time-major → [batch, d·M_S] neuron-major.
        let mut win = read[0].clone();
        for v in &read[1..] { win = o.hcat(&win, v); }
        let win = o.permute4(&win, [batch, ms, d, 1], [0, 2, 1, 3]);
        let win = o.reshape(&win, batch, d * ms);
        st.z = match self.opts.nlm {
            Nlm::TwoStage => {
                let (w2, b2) = (self.nlm2_w.unwrap(), self.nlm2_b.unwrap());
                let h1 = o.grouped_linear(&win, &p[self.nlm1_w.0], &p[self.nlm1_b.0], d, ms, 2 * h);
                let h1 = o.grouped_glu(&h1, d, h);
                let h2 = o.grouped_linear(&h1, &p[w2.0], &p[b2.0], d, h, 2);
                o.grouped_glu(&h2, d, 1)
            }
            Nlm::SuperGlu | Nlm::SuperGluLn => {
                let h1 = o.grouped_linear(&win, &p[self.nlm1_w.0], &p[self.nlm1_b.0], d, ms, 2);
                let z = o.grouped_glu(&h1, d, 1);
                match (self.nlm2_w, self.nlm2_b) {
                    (Some(g), Some(b)) => o.layer_norm(&z, &p[g.0], &p[b.0], 1e-5),
                    _ => z,
                }
            }
        };
    }

    /// The paper's U-Net synapse over `[z; x]` → `[batch, d]`.
    fn unet_synapse<O: Ops>(&self, o: &mut O, p: &[O::Val], zx: &O::Val) -> O::Val {
        let block = |o: &mut O, l: &[P; 4], x: &O::Val| -> O::Val {
            let h = o.linear(x, &p[l[0].0], Some(&p[l[1].0]));
            let h = o.layer_norm(&h, &p[l[2].0], &p[l[3].0], 1e-5);
            let g = o.sigmoid(&h);
            o.mul(&h, &g)
        };
        let levels = (self.unet.len() - 1) / 3;
        let mut down = vec![block(o, &self.unet[0], zx)];
        for i in 0..levels { let x = down[i].clone(); down.push(block(o, &self.unet[1 + 3 * i], &x)); }
        let mut up = down[levels].clone();
        for i in (0..levels).rev() {
            let u = block(o, &self.unet[2 + 3 * i], &up);
            let s = o.add(&u, &down[i]);
            let ln = &self.unet[3 + 3 * i];
            up = o.layer_norm(&s, &p[ln[0].0], &p[ln[1].0], 1e-5);
        }
        up
    }

    /// Output sync accumulation for this tick's `st.z` and the logits.
    fn readout<O: Ops>(&self, o: &mut O, p: &[O::Val], st: &mut BlockState<O::Val, M::State<O::Val>>) -> O::Val {
        let sync = self.accumulate_sync(o, p, st);
        o.linear(&sync, &p[self.out_w.0], Some(&p[self.out_b.0]))
    }

    /// One tick returning `(logits, optional_exit_lambda)`.
    pub fn step_with_exit<O: Ops>(
        &self,
        o: &mut O,
        p: &[O::Val],
        st: &mut BlockState<O::Val, M::State<O::Val>>,
        x: &O::Val,
        batch: usize,
    ) -> (O::Val, Option<O::Val>) {
        self.tick(o, p, st, x, batch);
        let sync = self.accumulate_sync(o, p, st);
        let logits = o.linear(&sync, &p[self.out_w.0], Some(&p[self.out_b.0]));
        let lam = match (self.exit_w, self.exit_b) {
            (Some(ew), Some(eb)) => {
                let z = o.linear(&sync, &p[ew.0], Some(&p[eb.0]));
                Some(o.sigmoid(&z))
            }
            _ => None,
        };
        (logits, lam)
    }

    /// Run `max_ticks` looped deliberation ticks on the same input `x`, returning
    /// `(step_logits, step_lambdas)` for Ouro Stage I / Stage II training.
    pub fn step_looped<O: Ops>(
        &self,
        o: &mut O,
        p: &[O::Val],
        st: &mut BlockState<O::Val, M::State<O::Val>>,
        x: &O::Val,
        batch: usize,
        max_ticks: usize,
    ) -> (Vec<O::Val>, Vec<O::Val>) {
        assert!(self.exit_w.is_some(), "step_looped requires CoreOptions::with_exit_gate(true)");
        let k = max_ticks.max(1);
        let mut ys = Vec::with_capacity(k);
        let mut ls = Vec::with_capacity(k);
        for _ in 0..k {
            let (y, lam) = self.step_with_exit(o, p, st, x, batch);
            ys.push(y);
            ls.push(lam.expect("exit gate lambda"));
        }
        (ys, ls)
    }

    /// Deterministic Q-exit adaptive halting on [`modgrad_autograd::Eager`] (`batch == 1`):
    /// runs `1..=max_ticks` ticks on `x` and exits early when the cumulative
    /// halting probability `CDF(k) >= q`. Returns `(logits, ticks_used, cdf)`.
    pub fn step_q_exit(
        &self,
        p: &[Tensor],
        st: &mut BlockState<Tensor, M::State<Tensor>>,
        x: &Tensor,
        max_ticks: usize,
        q: f32,
    ) -> (Tensor, usize, f32) {
        let mut ea = modgrad_autograd::Eager;
        let max_k = max_ticks.max(1);
        let mut surv = 1.0f32;
        let mut cdf = 0.0f32;
        let mut last = Tensor::zeros(1, self.cfg.out_dims);
        for k in 1..=max_k {
            let (y, lam_opt) = self.step_with_exit(&mut ea, p, st, x, 1);
            if k < max_k {
                if let Some(lam_t) = lam_opt {
                    let lam = lam_t.data[0].clamp(0.0, 1.0);
                    cdf += lam * surv;
                    surv *= 1.0 - lam;
                    if cdf >= q {
                        return (y, k, cdf);
                    }
                }
            }
            last = y;
        }
        (last, max_k, 1.0)
    }

    /// Project a precomputed sync vector `[batch, n_sync]` through the readout head.
    pub fn project_sync<O: Ops>(&self, o: &mut O, p: &[O::Val], sync: &O::Val) -> O::Val {
        o.linear(sync, &p[self.out_w.0], Some(&p[self.out_b.0]))
    }

    /// One tick, then the sync accumulation; returns the (normalised) sync
    /// vector `[batch, n_sync]` the readout reads, without the output
    /// projection. Same state update as [`Self::step`].
    pub fn step_sync<O: Ops>(&self, o: &mut O, p: &[O::Val], st: &mut BlockState<O::Val, M::State<O::Val>>, x: &O::Val, batch: usize) -> O::Val {
        self.tick(o, p, st, x, batch);
        self.accumulate_sync(o, p, st)
    }

    /// Run `inner_ticks` internal CTM deliberation ticks on the same observation
    /// `x`, accumulating synchronisation on every tick and computing the output
    /// projection only on the final tick. Adds zero extra parameters; for
    /// `inner_ticks <= 1` this is identical to [`Self::step`].
    pub fn step_ticks<O: Ops>(
        &self,
        o: &mut O,
        p: &[O::Val],
        st: &mut BlockState<O::Val, M::State<O::Val>>,
        x: &O::Val,
        batch: usize,
        inner_ticks: usize,
    ) -> O::Val {
        let k = inner_ticks.max(1);
        for _ in 1..k {
            let _ = self.step_sync(o, p, st, x, batch);
        }
        self.step(o, p, st, x, batch)
    }

    /// Certainty-gated adaptive compute on [`modgrad_autograd::Eager`] (`batch == 1`):
    /// runs `1..=max_ticks` internal ticks on `x` and exits early as soon as the
    /// normalised Shannon entropy `H(softmax(logits[logit_range])) / ln(K)` drops
    /// at or below `entropy_thresh` (`0.0..=1.0`). Returns `(logits, ticks_used)`.
    pub fn step_adaptive(
        &self,
        p: &[Tensor],
        st: &mut BlockState<Tensor, M::State<Tensor>>,
        x: &Tensor,
        max_ticks: usize,
        logit_range: std::ops::Range<usize>,
        entropy_thresh: f32,
    ) -> (Tensor, usize) {
        let mut ea = modgrad_autograd::Eager;
        let max_k = max_ticks.max(1);
        let lo = logit_range.start.min(self.cfg.out_dims);
        let hi = logit_range.end.min(self.cfg.out_dims);
        let n = hi.saturating_sub(lo);
        let max_h = (n as f32).ln().max(1e-6);
        let mut last = Tensor::zeros(1, self.cfg.out_dims);
        for k in 1..=max_k {
            let y = self.step(&mut ea, p, st, x, 1);
            if k < max_k && n >= 2 {
                let sl = &y.data[lo..hi];
                let m = sl.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                for &v in sl { sum += (v - m).exp(); }
                let inv = 1.0 / sum.max(1e-12);
                let mut h = 0.0f32;
                for &v in sl {
                    let pr = (v - m).exp() * inv;
                    if pr > 1e-12 { h -= pr * pr.ln(); }
                }
                if h / max_h <= entropy_thresh {
                    return (y, k);
                }
            }
            last = y;
        }
        (last, max_k)
    }

    /// Update α, β with this tick's `st.z`; return α/β (RMS-normed when
    /// `sync_rmsnorm`).
    fn accumulate_sync<O: Ops>(&self, o: &mut O, p: &[O::Val], st: &mut BlockState<O::Val, M::State<O::Val>>) -> O::Val {
        let zl = o.gather_cols(&st.z, &self.pairs_l);
        let zr = o.gather_cols(&st.z, &self.pairs_r);
        let prod = o.mul(&zl, &zr);
        st.alpha = Some(match st.alpha.take() {
            None => prod,
            Some(a) => { let ra = o.mul_row(&a, &st.r); o.add(&ra, &prod) }
        });
        st.beta = Some(match st.beta.take() {
            None => { let z = o.scalar_mul(&st.r, 0.0); o.add_scalar(&z, 1.0) }
            Some(b) => { let rb = o.mul_row(&b, &st.r); o.add_scalar(&rb, 1.0) }
        });
        let inv = o.recip(st.beta.as_ref().unwrap());
        let alpha = st.alpha.as_ref().unwrap();
        let sync = if o.shape(&inv).0 == 1 {
            o.mul_row(alpha, &inv)
        } else {
            o.mul(alpha, &inv)
        };
        match self.sync_g {
            Some(g) => { let s = o.add_scalar(&sync, 1e-8); o.rms_norm(&s, &p[g.0], 1e-6) }
            None => sync,
        }
    }

    /// Map every value of a state (z, STM, sync accumulators, memory) through
    /// `f`. With `f = to_tensor` it moves a state off a tape; see
    /// [`Self::lift_state`] for the way back.
    pub fn map_state<A: Clone, B: Clone>(&self, st: &BlockState<A, M::State<A>>, f: &mut dyn FnMut(&A) -> B) -> BlockState<B, M::State<B>> {
        BlockState {
            z: f(&st.z),
            stm: st.stm.iter().map(&mut *f).collect(),
            alpha: st.alpha.as_ref().map(&mut *f),
            beta: st.beta.as_ref().map(&mut *f),
            r: f(&st.r),
            mem: M::map_state(&st.mem, f),
            t: st.t,
        }
    }

    /// Lift a host state onto `o` as constants (a truncated-BPTT boundary:
    /// no gradient flows into the past). The decay `r` is recomputed from
    /// `p`, so it keeps learning in the new window.
    pub fn lift_state<O: Ops>(&self, o: &mut O, p: &[O::Val], st: &BlockState<Tensor, M::State<Tensor>>) -> BlockState<O::Val, M::State<O::Val>> {
        let mut s = self.map_state(st, &mut |t: &Tensor| o.constant(t.clone()));
        s.r = o.exp_neg_clamp(&p[self.decay.0], 0.0, 15.0);
        s
    }

    /// Recompute `st.r` from `p[self.decay]` on backend `o`.
    pub fn recompute_decay<O: Ops>(&self, o: &mut O, p: &[O::Val], st: &mut BlockState<O::Val, M::State<O::Val>>) {
        st.r = o.exp_neg_clamp(&p[self.decay.0], 0.0, 15.0);
    }

    /// Number of f32 values in a state (invariant: constant over time).
    pub fn state_len(&self, st: &BlockState<Tensor, M::State<Tensor>>) -> usize {
        let mut n = 0;
        let _ = self.map_state(st, &mut |t: &Tensor| { n += t.data.len(); });
        n
    }

    /// Run one episode. `xs[t]` is the input at tick `t` (`[batch, d_in]`);
    /// returns logits per tick (`[batch, out_dims]`).
    pub fn forward<O: Ops>(&self, o: &mut O, p: &[O::Val], xs: &[O::Val], batch: usize, reset: &Reset<'_>) -> Vec<O::Val> {
        let mut st = self.init(o, p, batch, reset);
        xs.iter().map(|x| self.step(o, p, &mut st, x, batch)).collect()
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
        CtmCoreConfig { d_in: 3, d: 8, m_s: 3, nlm_hidden: 2, n_sync: 12, out_dims: 3, syn_depth: 1 }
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

    /// Moving a state off the backend and back (a truncated-BPTT boundary)
    /// changes nothing in the forward: ticks 0..5 straight through equal
    /// ticks 0..3, `map_state(to_tensor)`, `lift_state`, ticks 3..5.
    #[test]
    fn state_round_trip_continues_identically() {
        fn check<M: WorkingMemory>(mem_cfg: &M::Config) {
            let mut rng = SimpleRng::new(4);
            let mut store = ParamStore::new();
            let m: Ctm<M> = Ctm::build(cfg(), mem_cfg, &mut store, &mut rng);
            for e in &store.entries.clone() { if e.name.ends_with("gamma") { store.data[e.offset] = 0.5; } }
            let xs = inputs(2, 5, 3);
            let mut e = Eager;
            let p = store.lift(&mut e);
            let xv: Vec<_> = xs.iter().map(|x| Ctm::<M>::input(&mut e, x, 2, 3)).collect();
            let straight = m.forward(&mut e, &p, &xv, 2, &Reset::Learned);
            let mut st = m.init(&mut e, &p, 2, &Reset::Learned);
            let mut ys: Vec<Tensor> = xv[..3].iter().map(|x| m.step(&mut e, &p, &mut st, x, 2)).collect();
            let host = m.map_state(&st, &mut |v: &Tensor| e.to_tensor(v));
            let n = m.state_len(&host);
            let mut t = Tape::new();
            let pt = store.lift_tape(&mut t);
            let mut st2 = m.lift_state(&mut t, &pt, &host);
            for x in &xs[3..] {
                let xv = Ctm::<M>::input(&mut t, x, 2, 3);
                let y = m.step(&mut t, &pt, &mut st2, &xv, 2);
                ys.push(t.vals[y.0].clone());
            }
            for (a, b) in straight.iter().zip(&ys) { assert_eq!(a.data, b.data); }
            let host2 = m.map_state(&st2, &mut |v| t.vals[v.0].clone());
            assert_eq!(m.state_len(&host2), n);
        }
        check::<NoMemory>(&());
        check::<CmmMemory>(&CmmConfig { m_l: 2, blocks: 1, heads: 2, ..Default::default() });
    }

    /// Finite-difference check through the whole episode, CTM and CMM params.
    #[test]
    fn gradients_match_finite_differences() {
        fn check<M: WorkingMemory>(mem_cfg: &M::Config, gate: bool) {
            let mut rng = SimpleRng::new(2);
            let mut store = ParamStore::new();
            let m: Ctm<M> = Ctm::build(cfg(), mem_cfg, &mut store, &mut rng);
            if gate { for e in &store.entries.clone() { if e.name.ends_with("gamma") { store.data[e.offset] = 0.5; } } }
            // Sync decay starts AT the clamp bound 0 (the gradient there is
            // the inclusive one-sided slope; a central difference straddles
            // the kink). Check away from it.
            for e in &store.entries.clone() {
                if e.name.ends_with("sync.decay") { for v in &mut store.data[e.offset..e.offset + e.rows * e.cols] { *v = 0.3; } }
            }
            let xs = inputs(2, 4, 3);
            let (_, g) = loss_and_grads(&m, &store, &xs, 2);
            let mut probe = SimpleRng::new(3);
            let mut worst = 0.0f32;
            for _ in 0..40 {
                let i = probe.below(store.data.len());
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

    /// The U-Net synapse (`syn_depth` 3, widths 20 → 18 → 16): its own
    /// parameters and the rest agree with finite differences, and every
    /// level gets gradient.
    #[test]
    fn unet_synapse_gradients_match_finite_differences() {
        let mut rng = SimpleRng::new(5);
        let mut store = ParamStore::new();
        let c = CtmCoreConfig { d_in: 3, d: 20, m_s: 3, nlm_hidden: 2, n_sync: 12, out_dims: 3, syn_depth: 3 };
        let m: Ctm<NoMemory> = Ctm::build(c, &(), &mut store, &mut rng);
        assert_eq!(m.unet.len(), 1 + 3 * 2);
        for e in &store.entries.clone() {
            if e.name.ends_with("sync.decay") { for v in &mut store.data[e.offset..e.offset + e.rows * e.cols] { *v = 0.3; } }
        }
        let xs = inputs(2, 4, 3);
        let (_, g) = loss_and_grads(&m, &store, &xs, 2);
        let unet: Vec<_> = store.entries.iter().filter(|e| e.name.contains("syn.u.")).cloned().collect();
        for e in &unet {
            let n: f32 = g[e.offset..e.offset + e.rows * e.cols].iter().map(|x| x.abs()).sum();
            assert!(n > 0.0, "{} gets no gradient", e.name);
        }
        let mut probe = SimpleRng::new(6);
        let mut worst = 0.0f32;
        for k in 0..60 {
            let i = if k % 3 == 2 { probe.below(store.data.len()) } else {
                let e = &unet[probe.below(unet.len())];
                e.offset + probe.below(e.rows * e.cols)
            };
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

    /// Default construction is unchanged by the `CoreOptions` knobs: the
    /// parameter count and a forward checksum (CTM and CMM) equal the values
    /// recorded from the pre-`CoreOptions` code (commit a2f2485). Tolerance
    /// 1e-5 relative: the GEMM-backed `bmm` reassociates sums (CMM moved by
    /// 5e-7 relative); a structural change moves it by orders more.
    #[test]
    fn default_build_is_unchanged() {
        fn sig<M: WorkingMemory>(mem_cfg: &M::Config) -> (usize, f64) {
            let mut rng = SimpleRng::new(11);
            let mut store = ParamStore::new();
            let m: Ctm<M> = Ctm::build(cfg(), mem_cfg, &mut store, &mut rng);
            for e in &store.entries.clone() { if e.name.ends_with("gamma") { store.data[e.offset] = 0.5; } }
            let xs = inputs(2, 5, 3);
            let mut e = Eager;
            let p = store.lift(&mut e);
            let xv: Vec<_> = xs.iter().map(|x| Ctm::<M>::input(&mut e, x, 2, 3)).collect();
            let ys = m.forward(&mut e, &p, &xv, 2, &Reset::Learned);
            let s: f64 = ys.iter().enumerate().flat_map(|(t, y)| y.data.iter().enumerate().map(move |(i, v)| (*v as f64) * ((t * 7 + i) as f64 + 1.0))).sum();
            (store.len(), s)
        }
        let a = sig::<NoMemory>(&());
        let b = sig::<CmmMemory>(&CmmConfig { m_l: 2, blocks: 1, heads: 2, ..Default::default() });
        assert_eq!(a.0, GOLDEN_CTM.0);
        assert_eq!(b.0, GOLDEN_CMM.0);
        assert!((a.1 - GOLDEN_CTM.1).abs() < 1e-5 * GOLDEN_CTM.1.abs().max(1.0), "CTM forward changed: {} vs {}", a.1, GOLDEN_CTM.1);
        assert!((b.1 - GOLDEN_CMM.1).abs() < 1e-5 * GOLDEN_CMM.1.abs().max(1.0), "CMM forward changed: {} vs {}", b.1, GOLDEN_CMM.1);
    }
    /// The CMM-paper options (zero initial state, SuperGLU NLM + LN, ordered
    /// pairs with self-pairs, RMSNorm sync tail, U-Net synapse without the
    /// extra LN) and the CTM-paper options agree with finite differences,
    /// through a Plain-residual CMM and a NoMemory core.
    #[test]
    fn paper_options_gradients_match_finite_differences() {
        fn check<M: WorkingMemory>(opts: CoreOptions, mem_cfg: &M::Config) {
            let mut rng = SimpleRng::new(7);
            let mut store = ParamStore::new();
            let c = CtmCoreConfig { d_in: 3, d: 20, m_s: 3, nlm_hidden: 2, n_sync: 20, out_dims: 3, syn_depth: 3 };
            let m: Ctm<M> = Ctm::build_with("ctm", c, opts, mem_cfg, &mut store, &mut rng);
            assert_eq!(m.z0.is_none(), opts.init_state == InitState::Zeros);
            if opts.pairing == Pairing::Ordered {
                let (l, r) = m.pairs();
                let mut seen = std::collections::HashSet::new();
                assert!(l.iter().zip(r).all(|p| seen.insert(p)), "ordered pairs repeat");
            }
            for e in &store.entries.clone() {
                if e.name.ends_with("sync.decay") { for v in &mut store.data[e.offset..e.offset + e.rows * e.cols] { *v = 0.3; } }
            }
            let xs = inputs(2, 4, 3);
            let (_, g) = loss_and_grads(&m, &store, &xs, 2);
            for name in ["ctm.nlm1.w", "ctm.sync.rms.g", "ctm.nlm.ln.g", "cmm.block0.wq"] {
                if let Some(p) = store.find(name) {
                    let e = &store.entries[p.0];
                    let n: f32 = g[e.offset..e.offset + e.rows * e.cols].iter().map(|x| x.abs()).sum();
                    assert!(n > 0.0, "{name} gets no gradient");
                }
            }
            // f32 loss ~8: at eps 1e-3 the difference quotient carries ~5e-4
            // of rounding (cmm.block0.w2[288]: fd -0.0038 at 1e-3, -0.0030 at
            // 3e-3, -0.0032 at 1e-2 vs analytic -0.0032), while near-zero LN
            // inputs (b0, sink) need the small step. Each probe takes the
            // best of three steps.
            let mut probe = SimpleRng::new(8);
            let mut worst = 0.0f32;
            for _ in 0..80 {
                let i = probe.below(store.data.len());
                let orig = store.data[i];
                let mut best = f32::INFINITY;
                let mut fds = vec![];
                for eps in [1e-3f32, 3e-3, 1e-2] {
                    store.data[i] = orig + eps;
                    let (lp, _) = loss_and_grads(&m, &store, &xs, 2);
                    store.data[i] = orig - eps;
                    let (lm, _) = loss_and_grads(&m, &store, &xs, 2);
                    store.data[i] = orig;
                    let fd = (lp - lm) / (2.0 * eps);
                    fds.push(fd);
                    best = best.min((fd - g[i]).abs() / fd.abs().max(g[i].abs()).max(1e-2));
                }
                if best > 5e-2 {
                    let e = store.entries.iter().find(|e| i >= e.offset && i < e.offset + e.rows * e.cols).unwrap();
                    eprintln!("FD MISMATCH {} [{}]: analytic {} fd {:?}", e.name, i - e.offset, g[i], fds);
                }
                worst = worst.max(best);
            }
            assert!(worst < 5e-2, "worst relative FD error {worst}");
        }
        use crate::cmm::memory::Residual;
        check::<CmmMemory>(CoreOptions::cmm_paper(), &CmmConfig { m_l: 2, blocks: 2, heads: 2, residual: Residual::Plain, ..Default::default() });
        check::<NoMemory>(CoreOptions::ctm_paper(), &());
    }

    const GOLDEN_CTM: (usize, f64) = (467, -0.2754039450373966);
    const GOLDEN_CMM: (usize, f64) = (973, -0.2118478073971346);

    /// Stacking independent single-sample CMM host states from DIFFERENT
    /// timesteps (with matching `batch_bucket_key(cadence)`) into one batched
    /// `Tape` must produce identical forward logits AND identical summed
    /// parameter gradients to running each trajectory independently at B=1.
    #[test]
    fn stack_cmm_batched_bptt_matches_unbatched() {
        let mut rng = SimpleRng::new(42);
        let mut store = ParamStore::new();
        let c = CtmCoreConfig { d_in: 4, d: 16, m_s: 3, nlm_hidden: 2, n_sync: 12, out_dims: 5, syn_depth: 3 };
        let mem_cfg = CmmConfig { m_l: 3, blocks: 1, heads: 2, cadence: std::num::NonZeroU32::new(2).unwrap(), ..Default::default() };
        let m: Ctm<CmmMemory> = Ctm::build_with("ctm", c, CoreOptions::cmm_v4(3), &mem_cfg, &mut store, &mut rng);
        init_log_spaced_decay(&mut store, 0.35, 3.0);
        for e in &store.entries.clone() {
            if e.name.ends_with("gamma") { store.data[e.offset] = 0.25; }
        }

        // Roll out 4 independent single-sample trajectories to DIFFERENT lengths
        // that share the same bucket key (has_sync=true, t % 2 == 1): t = 1, 3, 5, 7!
        let p_eager = store.lift(&mut Eager);
        let lengths = [1usize, 3, 5, 7];
        let mut host_states = Vec::new();
        for (bi, &len) in lengths.iter().enumerate() {
            let mut st = m.init(&mut Eager, &p_eager, 1, &Reset::Learned);
            for t in 0..len {
                let x_data: Vec<f32> = (0..4).map(|k| (((bi * 17 + t * 7 + k) % 11) as f32 - 5.0) * 0.2).collect();
                let x = Ctm::<CmmMemory>::input(&mut Eager, &x_data, 1, 4);
                let _ = m.step(&mut Eager, &p_eager, &mut st, &x, 1);
            }
            assert_eq!(st.batch_bucket_key(2), host_states.first().map(|s: &BlockState<Tensor, CmmState<Tensor>>| s.batch_bucket_key(2)).unwrap_or(st.batch_bucket_key(2)));
            host_states.push(st);
        }

        // Run 4 chunk steps: first unbatched (4 separate tapes), then 1 batched tape.
        let k_steps = 4;
        let chunk_xs: Vec<Vec<Vec<f32>>> = (0..4).map(|bi| {
            (0..k_steps).map(|t| (0..4).map(|k| (((bi * 23 + t * 13 + k * 3) % 13) as f32 - 6.0) * 0.15).collect()).collect()
        }).collect();

        let mut unbatched_loss = 0.0f32;
        let mut unbatched_grads = vec![0.0f32; store.len()];
        for bi in 0..4 {
            let mut tape = Tape::new();
            let p = store.lift_tape(&mut tape);
            let mut st = m.lift_state(&mut tape, &p, &host_states[bi]);
            let mut acc = None;
            for t in 0..k_steps {
                let x = tape.leaf(Tensor::from_slice(&chunk_xs[bi][t], 1, 4));
                let y = m.step_ticks(&mut tape, &p, &mut st, &x, 1, 1);
                let sq = tape.mul(y, y);
                let l = tape.sum(sq);
                acc = Some(match acc { None => l, Some(prev) => tape.add(prev, l) });
            }
            let loss = acc.unwrap();
            unbatched_loss += tape.val(loss).data[0];
            let g = tape.backward(loss);
            store.accumulate_grads(&g, &p, &mut unbatched_grads);
        }

        let refs: Vec<&_> = host_states.iter().collect();
        let stacked = BlockState::stack_cmm(&refs);
        let mut tape = Tape::new();
        let p = store.lift_tape(&mut tape);
        let mut st = m.lift_state(&mut tape, &p, &stacked);
        let mut acc = None;
        for t in 0..k_steps {
            let mut x_data = Vec::with_capacity(4 * 4);
            for bi in 0..4 { x_data.extend_from_slice(&chunk_xs[bi][t]); }
            let x = tape.leaf(Tensor { data: x_data, rows: 4, cols: 4 });
            let y = m.step_ticks(&mut tape, &p, &mut st, &x, 4, 1);
            let sq = tape.mul(y, y);
            let l = tape.sum(sq);
            acc = Some(match acc { None => l, Some(prev) => tape.add(prev, l) });
        }
        let loss = acc.unwrap();
        let batched_loss = tape.val(loss).data[0];
        let g = tape.backward(loss);
        let mut batched_grads = vec![0.0f32; store.len()];
        store.accumulate_grads(&g, &p, &mut batched_grads);

        assert!((batched_loss - unbatched_loss).abs() < 1e-4 * unbatched_loss.abs().max(1.0),
            "loss mismatch: batched={batched_loss} vs unbatched={unbatched_loss}");
        let mut max_err = 0.0f32;
        for i in 0..store.len() {
            let err = (batched_grads[i] - unbatched_grads[i]).abs() / unbatched_grads[i].abs().max(1e-2);
            if err > max_err { max_err = err; }
        }
        assert!(max_err < 1e-3, "batched vs unbatched grad mismatch: max_rel_err={max_err}");
    }

    #[test]
    fn extract_latent_tokens_pure_cmm_layout() {
        use std::num::NonZeroU32;
        use super::super::memory::{CmmConfig, CmmMemory, Reset, Residual};
        let cfg = CtmCoreConfig {
            d_in: 4,
            d: 8,
            m_s: 3,
            nlm_hidden: 4,
            n_sync: 12,
            out_dims: 2,
            syn_depth: 1,
        };
        let mem_cfg = CmmConfig {
            m_l: 4,
            blocks: 1,
            heads: 2,
            residual: Residual::Gated,
            cadence: NonZeroU32::new(1).unwrap(),
            qk_norm: false,
            attn_gate: false,
            situ_glu: false,
            attn_res: false,
            recurrent_steps: 1,
            sandwich_norm: false,
            recall_k: 0,
            ..Default::default()
        };
        let mut store = ParamStore::new();
        let mut rng = SimpleRng::new(7);
        let ctm: Ctm<CmmMemory> = Ctm::build(cfg, &mem_cfg, &mut store, &mut rng);
        let p = store.lift(&mut Eager);
        let mut st = ctm.init(&mut Eager, &p, 2, &Reset::Learned);
        let x = Tensor::from_slice(&[0.5f32; 8], 2, 4);
        for _ in 0..3 {
            let _ = ctm.step_ticks(&mut Eager, &p, &mut st, &x, 2, 1);
        }
        let toks = st.extract_latent_tokens(1);
        let expected = 1 + 3 + 4 + 12usize.div_ceil(8); // z + m_s + m_l + ceil(n_sync / d)
        assert_eq!(toks.len(), expected);
        for (role, tick, _pos, v) in &toks {
            assert_eq!(*tick, 0);
            assert!(*role <= 3);
            assert_eq!(v.len(), 8);
            assert!(v.iter().all(|f| f.is_finite()));
        }
        assert_eq!(toks.iter().filter(|t| t.0 == 0).count(), 1);
        assert_eq!(toks.iter().filter(|t| t.0 == 1).count(), 3);
        assert_eq!(toks.iter().filter(|t| t.0 == 2).count(), 4);
        assert_eq!(toks.iter().filter(|t| t.0 == 3).count(), 2);
        // Second sync chunk (12 - 8 = 4 elements) must be zero-padded in the tail.
        assert!(toks.last().unwrap().3[4..].iter().all(|&f| f == 0.0));
    }

    #[test]
    fn stack_cmm_preserves_mixed_recall() {
        use std::num::NonZeroU32;
        use super::super::memory::{CmmConfig, CmmMemory, Reset, Residual};
        let cfg = CtmCoreConfig { d_in: 4, d: 8, m_s: 2, nlm_hidden: 2, n_sync: 8, out_dims: 3, syn_depth: 1 };
        let mem_cfg = CmmConfig {
            m_l: 3,
            blocks: 1,
            heads: 2,
            residual: Residual::Gated,
            cadence: NonZeroU32::MIN,
            recall_k: 2,
            ..Default::default()
        };
        let mut store = ParamStore::new();
        let mut rng = SimpleRng::new(23);
        let ctm: Ctm<CmmMemory> = Ctm::build_with("sm", cfg, CoreOptions::cmm_v4(1), &mem_cfg, &mut store, &mut rng);
        for e in &store.entries.clone() {
            if e.name.ends_with("gamma") {
                for k in 0..(e.rows * e.cols) { store.data[e.offset + k] = 0.4; }
            }
        }
        let mut ea = Eager;
        let p = store.lift(&mut ea);
        let mut s0 = ctm.init(&mut ea, &p, 1, &Reset::Learned);
        let mut s1 = ctm.init(&mut ea, &p, 1, &Reset::Learned);
        let r0_data: Vec<f32> = (0..16).map(|i| (i as f32 * 0.41).sin()).collect();
        s0.set_recall(Some(Recall {
            tokens: Tensor::from_slice(&r0_data, 2, 8),
            filled: vec![true, false],
        }));
        s1.clear_recall();

        let mut sb = BlockState::stack_cmm(&[&s0, &s1]);
        let x0 = Tensor::from_slice(&[0.2, -0.3, 0.5, 0.1], 1, 4);
        let x1 = Tensor::from_slice(&[-0.4, 0.6, -0.1, 0.3], 1, 4);
        let xb = Tensor::from_slice(&[0.2, -0.3, 0.5, 0.1, -0.4, 0.6, -0.1, 0.3], 2, 4);

        let y0 = ctm.step(&mut ea, &p, &mut s0, &x0, 1);
        let y1 = ctm.step(&mut ea, &p, &mut s1, &x1, 1);
        let yb = ctm.step(&mut ea, &p, &mut sb, &xb, 2);

        for i in 0..3 {
            assert!((y0.data[i] - yb.data[i]).abs() < 1e-5, "row 0 mismatch: {} vs {}", y0.data[i], yb.data[i]);
            assert!((y1.data[i] - yb.data[3 + i]).abs() < 1e-5, "row 1 mismatch: {} vs {}", y1.data[i], yb.data[3 + i]);
        }
    }

    #[test]
    fn unstack_cmm_matches_single_sample_steps() {
        use std::num::NonZeroU32;
        use super::super::memory::{CmmConfig, CmmMemory, Reset, Residual};
        let cfg = CtmCoreConfig { d_in: 4, d: 8, m_s: 2, nlm_hidden: 2, n_sync: 8, out_dims: 3, syn_depth: 1 };
        let mem_cfg = CmmConfig {
            m_l: 3,
            blocks: 1,
            heads: 2,
            residual: Residual::Gated,
            cadence: NonZeroU32::new(2).unwrap(),
            recurrent_steps: 2,
            sandwich_norm: true,
            read_every_tick: true,
            ltm_slot_gate: true,
            ..Default::default()
        };
        let mut store = ParamStore::new();
        let mut rng = SimpleRng::new(99);
        let ctm: Ctm<CmmMemory> = Ctm::build_with("ust", cfg, CoreOptions::cmm_v4(1), &mem_cfg, &mut store, &mut rng);
        for e in &store.entries.clone() {
            if e.name.ends_with("gamma") {
                for k in 0..(e.rows * e.cols) { store.data[e.offset + k] = 0.35; }
            }
        }
        let mut ea = Eager;
        let p = store.lift(&mut ea);
        let mut singles: Vec<BlockState<Tensor, CmmState<Tensor>>> =
            (0..3).map(|_| ctm.init(&mut ea, &p, 1, &Reset::Learned)).collect();
        let mut via_batch: Vec<BlockState<Tensor, CmmState<Tensor>>> =
            singles.iter().cloned().collect();

        let mut max_y = 0.0f32;
        let mut max_z = 0.0f32;
        let mut max_b = 0.0f32;
        for tick in 0..5 {
            let mut xb_data = Vec::with_capacity(3 * 4);
            let mut ys = Vec::with_capacity(3);
            for row in 0..3 {
                let x_row: Vec<f32> = (0..4).map(|j| ((tick * 11 + row * 7 + j * 3) as f32 * 0.29).sin()).collect();
                xb_data.extend_from_slice(&x_row);
                let x1 = Tensor::from_slice(&x_row, 1, 4);
                ys.push(ctm.step(&mut ea, &p, &mut singles[row], &x1, 1));
            }
            let refs: Vec<&BlockState<Tensor, CmmState<Tensor>>> = via_batch.iter().collect();
            let mut sb = BlockState::stack_cmm(&refs);
            let xb = Tensor::from_slice(&xb_data, 3, 4);
            let yb = ctm.step(&mut ea, &p, &mut sb, &xb, 3);
            via_batch = sb.unstack_cmm();
            assert_eq!(via_batch.len(), 3);

            for row in 0..3 {
                for k in 0..3 {
                    max_y = max_y.max((ys[row].data[k] - yb.data[row * 3 + k]).abs());
                }
                for (&a, &b) in singles[row].z.data.iter().zip(via_batch[row].z.data.iter()) {
                    max_z = max_z.max((a - b).abs());
                }
                for (&a, &b) in singles[row].memory().b.data.iter().zip(via_batch[row].memory().b.data.iter()) {
                    max_b = max_b.max((a - b).abs());
                }
            }
        }
        assert!(max_y < 1e-5, "max_y diff = {max_y}");
        assert!(max_z < 1e-5, "max_z diff = {max_z}");
        assert!(max_b < 1e-5, "max_b diff = {max_b}");
    }

    #[cfg(all(feature = "rocm", not(target_arch = "wasm32")))]
    #[test]
    fn rocm_tape_ctm_cmm_bptt_matches_cpu_tape() {
        use std::num::NonZeroU32;
        use modgrad_autograd::{GpuGradBuf, GpuParamSlab, RocmCtx, RocmTape, Var};
        use super::super::lejepa::{self, EppsPulleyGrid};
        use super::super::memory::{CmmConfig, CmmMemory, Reset, Residual};

        let mut ctx = match RocmCtx::new(64 * 1024 * 1024, 32 * 1024 * 1024) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("skipping rocm_tape_ctm_cmm_bptt_matches_cpu_tape: {e}");
                return;
            }
        };
        let cfg = CtmCoreConfig { d_in: 12, d: 64, m_s: 4, nlm_hidden: 4, n_sync: 32, out_dims: 10, syn_depth: 4 };
        let mem_cfg = CmmConfig {
            m_l: 4,
            blocks: 1,
            heads: 4,
            residual: Residual::Gated,
            cadence: NonZeroU32::new(2).unwrap(),
            recurrent_steps: 2,
            sandwich_norm: true,
            read_every_tick: true,
            ltm_slot_gate: true,
            ..Default::default()
        };
        let mut store = ParamStore::new();
        let mut rng = SimpleRng::new(777);
        let ctm: Ctm<CmmMemory> = Ctm::build_with("rcm", cfg, CoreOptions::cmm_v4(4), &mem_cfg, &mut store, &mut rng);
        for e in &store.entries.clone() {
            if e.name.ends_with("gamma") {
                for k in 0..(e.rows * e.cols) { store.data[e.offset + k] = 0.25; }
            }
        }
        init_log_spaced_decay(&mut store, 0.35, 4.5);
        let batch = 8usize;
        let ticks = 6usize;
        let xs: Vec<Tensor> = (0..ticks).map(|t| {
            Tensor {
                data: (0..batch * 12).map(|i| ((t * 31 + i * 7) as f32 * 0.17).sin() * 0.4).collect(),
                rows: batch,
                cols: 12,
            }
        }).collect();
        let mut drng = SimpleRng::new(999);
        let dirs = lejepa::random_directions(64, 8, &mut drng);
        let grid = EppsPulleyGrid::lejepa();

        // CPU reference
        let mut cpu_tape = Tape::new();
        let cp = store.lift_tape(&mut cpu_tape);
        let mut cst = ctm.init(&mut cpu_tape, &cp, batch, &Reset::Learned);
        let mut czs = Vec::with_capacity(ticks);
        let mut cacc: Option<Var> = None;
        for t in 0..ticks {
            let x = cpu_tape.leaf(xs[t].clone());
            let y = ctm.step(&mut cpu_tape, &cp, &mut cst, &x, batch);
            let l = cpu_tape.sum(y);
            cacc = Some(match cacc { None => l, Some(prev) => cpu_tape.add(prev, l) });
            if t > 0 {
                let sp = settle_penalty(&mut cpu_tape, &czs[t - 1], &cst.z, 0.01);
                cacc = Some(cpu_tape.add(cacc.unwrap(), sp));
            }
            czs.push(cst.z);
        }
        let czmat = cpu_tape.vcat(&czs);
        let csig = lejepa::sigreg(&mut cpu_tape, &czmat, &dirs, &grid);
        let csig_s = cpu_tape.scalar_mul(csig, 0.02);
        let closs = cpu_tape.add(cacc.unwrap(), csig_s);
        let closs_val = cpu_tape.val(closs).data[0];
        let cgrads = store.collect_grads(&cpu_tape.backward(closs), &cp);

        // GPU RocmTape
        let slab = GpuParamSlab::new(&store.data).expect("GpuParamSlab::new");
        let mut gacc_buf = GpuGradBuf::new(store.len()).expect("GpuGradBuf::new");
        let gloss_val = {
            let mut gtape = RocmTape::new(&mut ctx);
            let gp = store.lift_gpu_slab_tape(&mut gtape, &slab);
            let mut gst = ctm.init(&mut gtape, &gp, batch, &Reset::Learned);
            let mut gzs = Vec::with_capacity(ticks);
            let mut gacc: Option<Var> = None;
            for t in 0..ticks {
                let x = gtape.leaf(xs[t].clone());
                let y = ctm.step(&mut gtape, &gp, &mut gst, &x, batch);
                let l = gtape.sum(&y);
                gacc = Some(match gacc { None => l, Some(prev) => gtape.add(&prev, &l) });
                if t > 0 {
                    let sp = settle_penalty(&mut gtape, &gzs[t - 1], &gst.z, 0.01);
                    let prev = gacc.unwrap();
                    gacc = Some(gtape.add(&prev, &sp));
                }
                gzs.push(gst.z);
            }
            let gzmat = gtape.vcat(&gzs);
            let gsig = lejepa::sigreg(&mut gtape, &gzmat, &dirs, &grid);
            let g_sig_s = gtape.scalar_mul(&gsig, 0.02);
            let prev = gacc.unwrap();
            let gloss = gtape.add(&prev, &g_sig_s);
            let lv = gtape.val(gloss).data[0];
            let targets = store.leaf_targets(&gp);
            gtape.backward_into(gloss, &targets, &mut gacc_buf);
            lv
        };
        let mut ggrads = vec![0.0f32; store.len()];
        gacc_buf.download(&mut ggrads).expect("download gpu grads");

        assert!((closs_val - gloss_val).abs() < 1e-2, "loss diff: cpu={closs_val} gpu={gloss_val}");
        let mut max_d = 0.0f32;
        let mut worst = String::new();
        for e in &store.entries {
            let mut ed = 0.0f32;
            for k in 0..(e.rows * e.cols) {
                ed = ed.max((cgrads[e.offset + k] - ggrads[e.offset + k]).abs());
            }
            if ed > max_d { max_d = ed; worst = e.name.clone(); }
        }
        assert!(max_d < 5e-3, "CMM BPTT grad mismatch: max_d={max_d} in {worst}");
    }
}
