//! The CTM-LM brain (docs/design/ctm-lm.md §3–4, §8 step 2): once per chunk
//! it perceives the chunk's percept rows, thinks for K ticks, and writes M
//! memory slots for the next chunk to read.
//!
//! Per chunk (`percept [batch·C, d_lm]`, rows doc-major):
//!   K_i, V_i = W_k/W_v · LN(percept rows)                   once per chunk
//!   per tick t = 1..K:
//!     s_a   = action sync of z_{t-1} (own pairs, α/β mean, reset per chunk)
//!     x_t   = W_o · softmax(W_q·LN(s_a) · Kᵀ/√d_h) V          perceive
//!     z_t   = Ctm::tick(x_t)                                think (`cmm::Ctm<M>`)
//!     s_w  += write sync of z_t (M groups of pairs, pairs of slot m drawn
//!             only among neuron group m)
//!   slot_m = W_out · (R_m · LN(s_w,m) + c_m) + b_out          write, [M × d_lm]
//!
//! The perceive is the `AttnCtm` read (`cmm::attn` on branch
//! `maze-label-fraction`, commits e0ab01a and 97a4ba4, including the layer
//! norm on the action sync), ported here without the conv backbone: the
//! percept rows are already tokens. The write is local: slot m reads only
//! its own group's sync through its own `R_m` (`grouped_linear`), never one
//! pooled vector. `W_out` and `b_out` start at zero, so at init every slot
//! is exactly zero and the LM reads nothing (invariant 4).
//!
//! The state carried across chunks is the `Ctm`'s [`BlockState`] (z, STM
//! window, working memory); the sync accumulators restart every chunk, so
//! the state's size never depends on how many chunks were seen.

use modgrad_autograd::{Ops, Tensor};
use modgrad_compute::neuron::SimpleRng;
use modgrad_ctm::cmm::ctm::distinct_pairs;
use modgrad_ctm::cmm::{BlockState, Ctm, CtmCoreConfig, Init, ParamStore, Reset, WorkingMemory, P};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BrainConfig {
    /// Percept and slot width (the LM's model dim).
    pub d_lm: usize,
    pub heads: usize,
    pub d_head: usize,
    /// Action sync pairs (the attention query's source).
    pub n_action: usize,
    /// Memory slots `M`.
    pub slots: usize,
    /// Write sync pairs per slot, drawn within that slot's neuron group.
    pub pairs_per_slot: usize,
    /// Width of each slot's local readout before the shared projection to `d_lm`.
    pub slot_rank: usize,
    /// Gated persistent slots: `slots_i = g_i ⊙ new_i + (1 − g_i) ⊙ slots_{i−1}`
    /// with a per-slot gate `g = σ(u_m · LN(s_w,m) + c_m)` from the slot's own
    /// sync group, `c_m` initialised to `gate_bias` (−2: hold by default).
    /// Off: every chunk's slots are written from scratch.
    #[serde(default)]
    pub persist: bool,
    #[serde(default)]
    pub gate_bias: f32,
    /// Pointer write: each slot is a softmax blend of this chunk's percept
    /// rows (the LM's own states), chosen by a query from the slot's sync
    /// group, plus the learned write as a correction (zero at init). At
    /// init the slots are already states the LM can read. `ptr_dim` is the
    /// query/key width. Off: slots are the learned write alone.
    #[serde(default)]
    pub pointer: bool,
    #[serde(default)]
    pub ptr_dim: usize,
    /// Pointer temperature: scores are divided by it. Small (0.1) starts
    /// each slot near one row, the only blends the LM reads well (C0);
    /// 0 means 1.
    #[serde(default)]
    pub ptr_temp: f32,
    /// Keep (`pointer` + `persist`): from the second chunk on, each slot's
    /// own previous content is one more candidate in its pointer softmax,
    /// scored by the same query against its key (plus a learned per-slot
    /// bias, zero at init), and the softmax replaces the gate. A slot then
    /// holds or takes a row near-wholly instead of fading between two LM
    /// states, which the LM does not read (C0).
    #[serde(default)]
    pub ptr_keep: bool,
    /// The thinking block. `core.d_in` is the perceive output width;
    /// `core.d` must be divisible by `slots`. Its own sync readout
    /// (`n_sync`, `out_dims`) is unused here: keep them minimal.
    pub core: CtmCoreConfig,
}

/// Sync accumulators α/β over one chunk's ticks (the `SyncNorm::Linear`
/// weighted mean of pair products).
struct Sync<V> { alpha: Option<V>, beta: Option<V>, r: V }

fn sync_push<O: Ops>(o: &mut O, s: &mut Sync<O::Val>, z: &O::Val, l: &[usize], r: &[usize]) -> O::Val {
    let zl = o.gather_cols(z, l);
    let zr = o.gather_cols(z, r);
    let prod = o.mul(&zl, &zr);
    s.alpha = Some(match s.alpha.take() {
        None => prod,
        Some(a) => { let ra = o.mul_row(&a, &s.r); o.add(&ra, &prod) }
    });
    s.beta = Some(match s.beta.take() {
        None => { let z = o.scalar_mul(&s.r, 0.0); o.add_scalar(&z, 1.0) }
        Some(b) => { let rb = o.mul(&b, &s.r); o.add_scalar(&rb, 1.0) }
    });
    let inv = o.recip(s.beta.as_ref().unwrap());
    o.mul_row(s.alpha.as_ref().unwrap(), &inv)
}

/// What [`Brain::chunk_ticks_steered`]'s steer returns after a tick: the
/// read fed into the next tick in place of the tick's own read
/// (`[batch, heads·d_head]`, None = the own read) and an additive mask on
/// the next tick's pointer logits (`[batch·M, c]`, None = no mask).
pub struct Steer<V> {
    pub feed: Option<V>,
    pub mask: Option<V>,
}

/// One chunk's output with its intermediates.
pub struct ChunkOut<V> {
    /// What the LM reads, `[batch·M, d_lm]`.
    pub slots: V,
    /// The write before the persistence gate, `[batch·M, d_lm]`.
    pub new: V,
    /// The persistence gate, `[batch, M]` (`persist` only; with `ptr_keep`
    /// the share not kept, `[batch·M, 1]`).
    pub gate: Option<V>,
    /// Pointer attention over the chunk's rows, `[batch·M, c]` (`pointer` only).
    pub ptr_att: Option<V>,
}

pub struct Brain<M: WorkingMemory> {
    pub cfg: BrainConfig,
    pub ctm: Ctm<M>,
    kv_ln_g: P, kv_ln_b: P,
    wk: P, wv: P, wq: P, bq: P, wo: P, bo: P,
    q_ln_g: P, q_ln_b: P,
    act_decay: P,
    act_l: Vec<usize>, act_r: Vec<usize>,
    w_decay: P,
    w_l: Vec<usize>, w_r: Vec<usize>,
    w_ln_g: P, w_ln_b: P,
    rd_w: P, rd_b: P,
    out_w: P, out_b: P,
    /// Persistent-slot gate (`persist`): per-slot readout of the slot's
    /// normalised sync group, `[M × pairs_per_slot]` and `[1 × M]`.
    gate: Option<(P, P)>,
    /// Pointer write (`pointer`): per-slot query `[M·ptr_dim × pairs]`,
    /// `[1 × M·ptr_dim]`, and the percept key projection `[ptr_dim × d_lm]`.
    ptr: Option<(P, P, P)>,
    /// Keep score bias (`ptr_keep`), `[1 × M]`.
    keep_b: Option<P>,
    /// Own projection of the fed read (`with_feed_proj`), `[d_in × heads·d_head]`
    /// and `[1 × d_in]`; without it the fed read shares the input read's `wo`/`bo`.
    feed_proj: Option<(P, P)>,
    /// The fed read straight into the next pointer query (`with_read_query`),
    /// `[slots·ptr_dim × heads·d_head]`: a second hop keyed by what the first
    /// found, past the core and its sync. Also the path of the key read in
    /// [`Self::chunk_out_keyed`].
    read_query: Option<P>,
    /// Inhibition of return (`with_return_inhibition`), `[1 × 1]`: from tick
    /// 2 on, the pointer logits lose `λ · c · Σ_{s<t} att_s` (attention so
    /// far, in units of uniform), so a row already looked at must win by
    /// more to be looked at again. Zero at init (no change).
    inhibit: Option<P>,
}

/// The state carried from chunk to chunk: the block's state and, with
/// `persist`, the slots written so far (`[batch·M × d_lm]`).
pub struct BrainState<V: Clone, M: WorkingMemory> {
    pub core: BlockState<V, M::State<V>>,
    pub slots: Option<V>,
}

impl<M: WorkingMemory> Brain<M> {
    /// Register every parameter: perceive under `brain.att.*`, write under
    /// `brain.write.*`, the block under `ctm.*` (and its memory's names).
    pub fn build(cfg: BrainConfig, mem_cfg: &M::Config, store: &mut ParamStore, rng: &mut SimpleRng) -> Self {
        let (dl, hd, di, na) = (cfg.d_lm, cfg.heads * cfg.d_head, cfg.core.d_in, cfg.n_action);
        let (m, pp, rk, d) = (cfg.slots, cfg.pairs_per_slot, cfg.slot_rank, cfg.core.d);
        assert!(m >= 1 && d % m == 0, "core.d = {d} must be divisible by slots = {m}");
        let kv_ln_g = store.add("brain.att.kv_ln.g", 1, dl, Init::Ones, rng);
        let kv_ln_b = store.add("brain.att.kv_ln.b", 1, dl, Init::Zeros, rng);
        let s = 1.0 / (dl as f32).sqrt();
        let wk = store.add("brain.att.wk", hd, dl, Init::Normal(s), rng);
        let wv = store.add("brain.att.wv", hd, dl, Init::Normal(s), rng);
        let wq = store.add("brain.att.wq", hd, na, Init::Normal(1.0 / (na as f32).sqrt()), rng);
        let bq = store.add("brain.att.bq", 1, hd, Init::Zeros, rng);
        let wo = store.add("brain.att.wo", di, hd, Init::Normal(1.0 / (hd as f32).sqrt()), rng);
        let bo = store.add("brain.att.bo", 1, di, Init::Zeros, rng);
        let act_decay = store.add("brain.att.act_decay", 1, na, Init::Zeros, rng);
        let q_ln_g = store.add("brain.att.q_ln.g", 1, na, Init::Ones, rng);
        let q_ln_b = store.add("brain.att.q_ln.b", 1, na, Init::Zeros, rng);
        let (act_l, act_r) = distinct_pairs(d, na, rng);
        let gs = d / m;
        let (mut w_l, mut w_r) = (Vec::with_capacity(m * pp), Vec::with_capacity(m * pp));
        for g in 0..m {
            let (l, r) = distinct_pairs(gs, pp, rng);
            w_l.extend(l.iter().map(|i| g * gs + i));
            w_r.extend(r.iter().map(|i| g * gs + i));
        }
        let w_decay = store.add("brain.write.decay", 1, m * pp, Init::Zeros, rng);
        let w_ln_g = store.add("brain.write.ln.g", 1, pp, Init::Ones, rng);
        let w_ln_b = store.add("brain.write.ln.b", 1, pp, Init::Zeros, rng);
        let rd_w = store.add("brain.write.rd.w", m * rk, pp, Init::Normal(1.0 / (pp as f32).sqrt()), rng);
        let rd_b = store.add("brain.write.rd.b", 1, m * rk, Init::Zeros, rng);
        let out_w = store.add("brain.write.out.w", dl, rk, Init::Zeros, rng);
        let out_b = store.add("brain.write.out.b", 1, dl, Init::Zeros, rng);
        let gate = cfg.persist.then(|| (
            store.add("brain.write.gate.w", m, pp, Init::Normal(0.1 / (pp as f32).sqrt()), rng),
            store.add("brain.write.gate.b", 1, m, Init::Const(cfg.gate_bias), rng),
        ));
        let ptr = cfg.pointer.then(|| {
            let dp = cfg.ptr_dim.max(1);
            (store.add("brain.write.ptr.q.w", m * dp, pp, Init::Normal(1.0 / (pp as f32).sqrt()), rng),
             store.add("brain.write.ptr.q.b", 1, m * dp, Init::Zeros, rng),
             store.add("brain.write.ptr.k", dp, dl, Init::Normal(s), rng))
        });
        let keep_b = (cfg.ptr_keep && cfg.pointer && cfg.persist).then(|| store.add("brain.write.keep.b", 1, m, Init::Zeros, rng));
        let ctm = Ctm::<M>::build(cfg.core.clone(), mem_cfg, store, rng);
        Brain { cfg, ctm, kv_ln_g, kv_ln_b, wk, wv, wq, bq, wo, bo, q_ln_g, q_ln_b, act_decay, act_l, act_r,
            w_decay, w_l, w_r, w_ln_g, w_ln_b, rd_w, rd_b, out_w, out_b, gate, ptr, keep_b, feed_proj: None, read_query: None, inhibit: None }
    }

    /// Give the closed loop's fed read its own projection (registered under
    /// `brain.att.feed.*`), so the core can tell what it read from what the
    /// pointer found.
    /// Add the fed read's path into the next tick's pointer query (see
    /// `read_query`); used with `feed` and by [`Self::chunk_out_keyed`].
    pub fn with_read_query(mut self, store: &mut ParamStore, rng: &mut SimpleRng) -> Self {
        let hd = self.cfg.heads * self.cfg.d_head;
        let out = self.cfg.slots * self.cfg.ptr_dim.max(1);
        self.read_query = Some(store.add("brain.ptr.read_q", out, hd, Init::Normal(1.0 / (hd as f32).sqrt()), rng));
        self
    }

    /// Add inhibition of return to the tick loop's pointer (see `inhibit`).
    /// C27c: fed the right hop-1 line, the loop followed its name but kept
    /// returning to it; with that line masked hop 2 went from ~30 to 85.
    pub fn with_return_inhibition(mut self, store: &mut ParamStore, rng: &mut SimpleRng) -> Self {
        self.inhibit = Some(store.add("brain.ptr.inhibit", 1, 1, Init::Zeros, rng));
        self
    }

    pub fn with_feed_proj(mut self, store: &mut ParamStore, rng: &mut SimpleRng) -> Self {
        let (hd, di) = (self.cfg.heads * self.cfg.d_head, self.cfg.core.d_in);
        self.feed_proj = Some((store.add("brain.att.feed.w", di, hd, Init::Normal(1.0 / (hd as f32).sqrt()), rng),
                               store.add("brain.att.feed.b", 1, di, Init::Zeros, rng)));
        self
    }

    /// The percept read through the input read's values with a fixed
    /// attention `w` (`batch·c`, each item's row shared by every head):
    /// `[batch, heads·d_head]`, the shape of [`Self::chunk_ticks_swap`]'s reads.
    pub fn read_with<O: Ops>(&self, o: &mut O, p: &[O::Val], percept: &O::Val, batch: usize, c: usize, w: &[f32]) -> O::Val {
        assert_eq!(w.len(), batch * c);
        let (nh, dh) = (self.cfg.heads, self.cfg.d_head);
        let tok = o.layer_norm(percept, &p[self.kv_ln_g.0], &p[self.kv_ln_b.0], 1e-5);
        let v = o.linear(&tok, &p[self.wv.0], None);
        let v = o.permute4(&v, [batch, c, nh, dh], [0, 2, 1, 3]);
        let att: Vec<f32> = (0..batch).flat_map(|b| (0..nh).flat_map(move |_| w[b * c..(b + 1) * c].iter().copied())).collect();
        let att = o.constant(Tensor::from_slice(&att, batch * nh, c));
        let r = o.bmm(&att, &v, batch * nh, 1, c, dh, false);
        o.reshape(&r, batch, nh * dh)
    }

    /// Fresh state for `batch` documents.
    pub fn init<O: Ops>(&self, o: &mut O, p: &[O::Val], batch: usize) -> BrainState<O::Val, M> {
        // Pointer slots start empty and are set by the first chunk (zeros
        // are not a state the LM ever produced); learned slots start at zero.
        let slots = (self.cfg.persist && !self.cfg.pointer).then(|| o.constant(Tensor::zeros(batch * self.cfg.slots, self.cfg.d_lm)));
        BrainState { core: self.ctm.init(o, p, batch, &Reset::Learned), slots }
    }

    /// One chunk: perceive `percept [batch·c, d_lm]`, think `ticks` ticks,
    /// write. Returns the slots `[batch·M, d_lm]` (doc-major).
    pub fn chunk<O: Ops>(&self, o: &mut O, p: &[O::Val], st: &mut BrainState<O::Val, M>, percept: &O::Val,
                         batch: usize, c: usize, ticks: usize) -> O::Val {
        self.chunk_out(o, p, st, percept, batch, c, ticks).slots
    }

    /// [`Self::chunk`] with its intermediates, for diagnostics: the write
    /// before the gate and the gate (`[batch, M]`, persistent slots only).
    pub fn chunk_out<O: Ops>(&self, o: &mut O, p: &[O::Val], st: &mut BrainState<O::Val, M>, percept: &O::Val,
                             batch: usize, c: usize, ticks: usize) -> ChunkOut<O::Val> {
        self.chunk_out_keyed(o, p, st, percept, batch, c, ticks, None)
    }

    /// [`Self::chunk_out`] with a key read `[batch, heads·d_head]` (e.g.
    /// [`Self::read_with`] on some of the percept's rows) added straight into
    /// the write's pointer queries through `read_query`, past the core and
    /// its sync (C27b's path, used at write time). With `key` None or no
    /// `read_query` it is [`Self::chunk_out`].
    pub fn chunk_out_keyed<O: Ops>(&self, o: &mut O, p: &[O::Val], st: &mut BrainState<O::Val, M>, percept: &O::Val,
                                   batch: usize, c: usize, ticks: usize, key: Option<&O::Val>) -> ChunkOut<O::Val> {
        assert!(ticks >= 1);
        let (nh, dh) = (self.cfg.heads, self.cfg.d_head);
        let (m, pp, rk) = (self.cfg.slots, self.cfg.pairs_per_slot, self.cfg.slot_rank);
        // Perceive: keys/values of this chunk's rows.
        let tok = o.layer_norm(percept, &p[self.kv_ln_g.0], &p[self.kv_ln_b.0], 1e-5);
        let k = o.linear(&tok, &p[self.wk.0], None);
        let v = o.linear(&tok, &p[self.wv.0], None);
        let k = o.permute4(&k, [batch, c, nh, dh], [0, 2, 1, 3]);
        let v = o.permute4(&v, [batch, c, nh, dh], [0, 2, 1, 3]);
        let mut act = Sync { alpha: None, beta: None, r: o.exp_neg_clamp(&p[self.act_decay.0], 0.0, 15.0) };
        let mut wr = Sync { alpha: None, beta: None, r: o.exp_neg_clamp(&p[self.w_decay.0], 0.0, 15.0) };
        let mut s_w = None;
        for _ in 0..ticks {
            let s_a = sync_push(o, &mut act, &st.core.z, &self.act_l, &self.act_r);
            let s_a = o.layer_norm(&s_a, &p[self.q_ln_g.0], &p[self.q_ln_b.0], 1e-5);
            let q = o.linear(&s_a, &p[self.wq.0], Some(&p[self.bq.0]));
            let q = o.reshape(&q, batch * nh, dh);
            let sc = o.bmm(&q, &k, batch * nh, 1, dh, c, true);
            let sc = o.scalar_mul(&sc, 1.0 / (dh as f32).sqrt());
            let att = o.softmax_rows(&sc);
            let r = o.bmm(&att, &v, batch * nh, 1, c, dh, false);
            let r = o.reshape(&r, batch, nh * dh);
            let x = o.linear(&r, &p[self.wo.0], Some(&p[self.bo.0]));
            self.ctm.tick(o, p, &mut st.core, &x, batch);
            s_w = Some(sync_push(o, &mut wr, &st.core.z, &self.w_l, &self.w_r));
        }
        // Write: per-slot layer norm and local readout, shared projection.
        let s = self.write_sync(o, p, &s_w.unwrap(), batch);
        let r = o.grouped_linear(&s, &p[self.rd_w.0], &p[self.rd_b.0], m, pp, rk);
        let r = o.reshape(&r, batch * m, rk);
        let mut new = o.linear(&r, &p[self.out_w.0], Some(&p[self.out_b.0]));
        let mut ptr_att = None;
        if let Some((qw, qb, kw)) = self.ptr {
            // Each slot's query (from its own sync group) over this chunk's
            // rows; the slot is the attention-weighted blend of the raw rows.
            let dp = self.cfg.ptr_dim.max(1);
            let q = o.grouped_linear(&s, &p[qw.0], &p[qb.0], m, pp, dp);
            let q = match (self.read_query, key) {
                (Some(rq), Some(kr)) => { let e = o.linear(kr, &p[rq.0], None); o.add(&q, &e) }
                _ => q,
            };
            let q = o.reshape(&q, batch * m, dp);
            let sc = self.pointer_scores(o, p, &q, &tok, kw, batch, c);
            let temp = if self.cfg.ptr_temp > 0.0 { self.cfg.ptr_temp } else { 1.0 };
            let kept = if self.keep_b.is_some() { st.slots.take() } else { None };
            if let (Some(kb), Some(prev)) = (self.keep_b, kept) {
                // Keep: the slot's previous content as candidate c + 1.
                let pn = o.layer_norm(&prev, &p[self.kv_ln_g.0], &p[self.kv_ln_b.0], 1e-5);
                let kprev = o.linear(&pn, &p[kw.0], None);
                let qk = o.mul(&q, &kprev);
                let ones_dp = o.constant(Tensor::from_slice(&vec![1.0; dp], 1, dp));
                let sk = o.linear(&qk, &ones_dp, None);
                let sk = o.scalar_mul(&sk, 1.0 / ((dp as f32).sqrt() * temp));
                let kb = o.reshape(&p[kb.0], m, 1);
                let kb = if batch > 1 {
                    let ones_b = o.constant(Tensor::from_slice(&vec![1.0; batch], batch, 1));
                    let t = o.linear(&ones_b, &kb, None);
                    o.reshape(&t, batch * m, 1)
                } else { kb };
                let sk = o.add(&sk, &kb);
                let sc = o.reshape(&sc, batch * m, c);
                let all = o.hcat(&sc, &sk);
                let att = o.softmax_rows(&all);
                let a_rows = o.slice_cols(&att, 0, c);
                let a_keep = o.slice_cols(&att, c, 1);
                let blend = o.bmm(&a_rows, percept, batch, m, c, self.cfg.d_lm, false);
                let ones = o.constant(Tensor::from_slice(&vec![1.0; self.cfg.d_lm], self.cfg.d_lm, 1));
                let kd = o.linear(&a_keep, &ones, None);
                let held = o.mul(&kd, &prev);
                // The correction enters with the part of the slot rewritten.
                let fresh = o.scalar_mul(&a_keep, -1.0);
                let fresh = o.add_scalar(&fresh, 1.0);
                let fd = o.linear(&fresh, &ones, None);
                let corr = o.mul(&fd, &new);
                let out = o.add(&blend, &held);
                let out = o.add(&out, &corr);
                st.slots = Some(out.clone());
                return ChunkOut { slots: out, new: corr, gate: Some(fresh), ptr_att: Some(a_rows) };
            }
            let att = o.softmax_rows(&sc);
            let blend = o.bmm(&att, percept, batch, m, c, self.cfg.d_lm, false);
            ptr_att = Some(att);
            new = o.add(&blend, &new);
        }
        let Some((gw, gb)) = self.gate else { return ChunkOut { slots: new.clone(), new, gate: None, ptr_att } };
        // slots = prev + g ⊙ (new − prev); g [batch·M, 1] broadcast over d_lm
        // by a product with a constant ones row.
        let g = o.grouped_linear(&s, &p[gw.0], &p[gb.0], m, pp, 1);
        let g = o.sigmoid(&g);
        let gate = g.clone();
        let g = o.reshape(&g, batch * m, 1);
        let ones = o.constant(Tensor::from_slice(&vec![1.0; self.cfg.d_lm], self.cfg.d_lm, 1));
        let g = o.linear(&g, &ones, None);
        let Some(prev) = st.slots.take() else {
            // First chunk with pointer slots: the write itself.
            st.slots = Some(new.clone());
            return ChunkOut { slots: new.clone(), new, gate: Some(gate), ptr_att };
        };
        let dn = o.sub(&new, &prev);
        let gd = o.mul(&g, &dn);
        let out = o.add(&prev, &gd);
        st.slots = Some(out.clone());
        ChunkOut { slots: out, new, gate: Some(gate), ptr_att }
    }

    /// The write sync, per-slot layer-normed, `[batch, M·pairs_per_slot]`.
    fn write_sync<O: Ops>(&self, o: &mut O, p: &[O::Val], s_w: &O::Val, batch: usize) -> O::Val {
        let (m, pp) = (self.cfg.slots, self.cfg.pairs_per_slot);
        let s = o.reshape(s_w, batch * m, pp);
        let s = o.layer_norm(&s, &p[self.w_ln_g.0], &p[self.w_ln_b.0], 1e-5);
        o.reshape(&s, batch, m * pp)
    }

    /// Pointer logits `[batch·M, c]`: each slot's query against the keys of
    /// the chunk's normalised rows, scaled by √ptr_dim and the temperature.
    fn pointer_scores<O: Ops>(&self, o: &mut O, p: &[O::Val], q: &O::Val, tok: &O::Val, kw: P, batch: usize, c: usize) -> O::Val {
        let (m, dp) = (self.cfg.slots, self.cfg.ptr_dim.max(1));
        let kp = o.linear(tok, &p[kw.0], None);
        let sc = o.bmm(q, &kp, batch, m, dp, c, true);
        let temp = if self.cfg.ptr_temp > 0.0 { self.cfg.ptr_temp } else { 1.0 };
        o.scalar_mul(&sc, 1.0 / ((dp as f32).sqrt() * temp))
    }

    /// Recall over one chunk, read at every tick: `ticks` ticks in one loop
    /// (the sync accumulators carried across them, as in [`Self::chunk_out`]),
    /// after each tick the pointer attention over the chunk's rows from the
    /// write sync so far, `[batch·M, c]`, and the block state z. For
    /// per-tick supervision and a settle penalty on the last z change. Needs
    /// `pointer`; writes no slots.
    pub fn chunk_ticks<O: Ops>(&self, o: &mut O, p: &[O::Val], st: &mut BrainState<O::Val, M>, percept: &O::Val,
                               batch: usize, c: usize, ticks: usize) -> Vec<(O::Val, O::Val)> {
        self.chunk_ticks_fed(o, p, st, percept, batch, c, ticks, false)
    }

    /// [`Self::chunk_ticks`], and with `feed` the loop is closed: each tick's
    /// pointer attention (mean over slots) reads the percept's values through
    /// the input read's own `wv`/`wo`, and that read is added to the next
    /// tick's input. Without it, what the pointer finds at tick t never
    /// reaches tick t + 1 (the input read is a separate attention).
    pub fn chunk_ticks_fed<O: Ops>(&self, o: &mut O, p: &[O::Val], st: &mut BrainState<O::Val, M>, percept: &O::Val,
                                   batch: usize, c: usize, ticks: usize, feed: bool) -> Vec<(O::Val, O::Val)> {
        self.chunk_ticks_swap(o, p, st, percept, batch, c, ticks, feed, None).0
    }

    /// [`Self::chunk_ticks_fed`] with an intervention for causal tests and
    /// teacher forcing: with `feed` and `force` (a read `[batch, heads·d_head]`:
    /// another percept's read, a blank, or [`Self::read_with`] on the right
    /// rows), every tick from 2 on is fed `force` in place of the previous
    /// tick's own read. Also returns each tick's own read (before projection).
    pub fn chunk_ticks_swap<O: Ops>(&self, o: &mut O, p: &[O::Val], st: &mut BrainState<O::Val, M>, percept: &O::Val,
                                    batch: usize, c: usize, ticks: usize, feed: bool, force: Option<O::Val>)
                                    -> (Vec<(O::Val, O::Val)>, Vec<O::Val>) {
        self.chunk_ticks_masked(o, p, st, percept, batch, c, ticks, feed, force, None)
    }

    /// [`Self::chunk_ticks_swap`] with a constant additive `mask`
    /// (`[batch·M, c]`) on the pointer logits from tick 2 on, after
    /// inhibition and before the softmax; no parameter. A large negative
    /// entry (e.g. −1e4: exp underflows to exactly 0) takes that row out of
    /// the pointer: zero attention and zero gradient through it. Tick 1 is
    /// never masked. C27f: the rows of lines already visited.
    pub fn chunk_ticks_masked<O: Ops>(&self, o: &mut O, p: &[O::Val], st: &mut BrainState<O::Val, M>, percept: &O::Val,
                                      batch: usize, c: usize, ticks: usize, feed: bool, force: Option<O::Val>, mask: Option<&O::Val>)
                                      -> (Vec<(O::Val, O::Val)>, Vec<O::Val>) {
        assert!(force.is_none() || feed, "force needs feed");
        let mask = mask.cloned();
        self.chunk_ticks_steered(o, p, st, percept, batch, c, ticks, feed,
                                 &mut |_, _, _, _| Steer { feed: force.clone(), mask: mask.clone() })
    }

    /// The tick loop of [`Self::chunk_ticks_masked`], steered tick by tick:
    /// after each tick t (0-based) `steer(o, t, att_t, own_t)` sees that
    /// tick's pointer attention `[batch·M, c]` and, with `feed`, its own read
    /// `[batch, heads·d_head]` (None without), and returns what tick t + 1
    /// is fed in place of its own read (`feed` only) and the additive mask
    /// on tick t + 1's pointer logits. Tick 1 is never fed nor masked. A
    /// constant steer is [`Self::chunk_ticks_masked`]; one that follows each
    /// tick's own pick is [`crate::chase`].
    pub fn chunk_ticks_steered<O: Ops>(&self, o: &mut O, p: &[O::Val], st: &mut BrainState<O::Val, M>, percept: &O::Val,
                                       batch: usize, c: usize, ticks: usize, feed: bool,
                                       steer: &mut dyn FnMut(&mut O, usize, &O::Val, Option<&O::Val>) -> Steer<O::Val>)
                                       -> (Vec<(O::Val, O::Val)>, Vec<O::Val>) {
        assert!(ticks >= 1);
        let (fw, fb) = self.feed_proj.unwrap_or((self.wo, self.bo));
        let mut reads = Vec::new();
        let (qw, qb, kw) = self.ptr.expect("chunk_ticks needs the pointer");
        let (nh, dh) = (self.cfg.heads, self.cfg.d_head);
        let (m, pp, dp) = (self.cfg.slots, self.cfg.pairs_per_slot, self.cfg.ptr_dim.max(1));
        let tok = o.layer_norm(percept, &p[self.kv_ln_g.0], &p[self.kv_ln_b.0], 1e-5);
        let k = o.linear(&tok, &p[self.wk.0], None);
        let v = o.linear(&tok, &p[self.wv.0], None);
        let k = o.permute4(&k, [batch, c, nh, dh], [0, 2, 1, 3]);
        let v = o.permute4(&v, [batch, c, nh, dh], [0, 2, 1, 3]);
        let mut act = Sync { alpha: None, beta: None, r: o.exp_neg_clamp(&p[self.act_decay.0], 0.0, 15.0) };
        let mut wr = Sync { alpha: None, beta: None, r: o.exp_neg_clamp(&p[self.w_decay.0], 0.0, 15.0) };
        let mut out = Vec::with_capacity(ticks);
        // [batch·heads, batch·M]: row (b, h) averages batch b's M slot rows.
        let avg = feed.then(|| {
            let mut a = vec![0.0f32; batch * nh * batch * m];
            for b in 0..batch { for h in 0..nh { for j in 0..m { a[(b * nh + h) * batch * m + b * m + j] = 1.0 / m as f32; } } }
            o.constant(Tensor::from_slice(&a, batch * nh, batch * m))
        });
        let mut fed: Option<O::Val> = None;
        // The previous tick's fed read (before projection), for `read_query`.
        let mut prev: Option<O::Val> = None;
        // Pointer attention so far × c, for `inhibit`.
        let mut seen: Option<O::Val> = None;
        // The steer's mask for this tick (none at tick 1).
        let mut mask: Option<O::Val> = None;
        for tick in 0..ticks {
            let s_a = sync_push(o, &mut act, &st.core.z, &self.act_l, &self.act_r);
            let s_a = o.layer_norm(&s_a, &p[self.q_ln_g.0], &p[self.q_ln_b.0], 1e-5);
            let q = o.linear(&s_a, &p[self.wq.0], Some(&p[self.bq.0]));
            let q = o.reshape(&q, batch * nh, dh);
            let sc = o.bmm(&q, &k, batch * nh, 1, dh, c, true);
            let sc = o.scalar_mul(&sc, 1.0 / (dh as f32).sqrt());
            let att = o.softmax_rows(&sc);
            let r = o.bmm(&att, &v, batch * nh, 1, c, dh, false);
            let r = o.reshape(&r, batch, nh * dh);
            let x = o.linear(&r, &p[self.wo.0], Some(&p[self.bo.0]));
            let x = match fed.take() { Some(f) => o.add(&x, &f), None => x };
            self.ctm.tick(o, p, &mut st.core, &x, batch);
            let s_w = sync_push(o, &mut wr, &st.core.z, &self.w_l, &self.w_r);
            let s = self.write_sync(o, p, &s_w, batch);
            let pq = o.grouped_linear(&s, &p[qw.0], &p[qb.0], m, pp, dp);
            let pq = match (self.read_query, prev.take()) {
                (Some(rq), Some(r)) => { let e = o.linear(&r, &p[rq.0], None); o.add(&pq, &e) }
                _ => pq,
            };
            let pq = o.reshape(&pq, batch * m, dp);
            let sc = self.pointer_scores(o, p, &pq, &tok, kw, batch, c);
            let sc = match (self.inhibit, &seen) {
                (Some(l), Some(h)) => {
                    let ones = o.constant(Tensor::from_slice(&vec![1.0; c], 1, c));
                    let lam = o.matmul(&p[l.0], &ones);
                    let d = o.mul_row(h, &lam);
                    o.sub(&sc, &d)
                }
                _ => sc,
            };
            let sc = match mask.take() { Some(mk) => o.add(&sc, &mk), None => sc };
            let att = o.softmax_rows(&sc);
            if self.inhibit.is_some() {
                let a = o.scalar_mul(&att, c as f32);
                seen = Some(match seen.take() { Some(h) => o.add(&h, &a), None => a });
            }
            let own = avg.as_ref().map(|avg| {
                let ph = o.bmm(avg, &att, 1, batch * nh, batch * m, c, false);
                let r = o.bmm(&ph, &v, batch * nh, 1, c, dh, false);
                o.reshape(&r, batch, nh * dh)
            });
            let s = steer(o, tick, &att, own.as_ref());
            mask = s.mask;
            match own {
                Some(r) => {
                    let rf = s.feed.unwrap_or_else(|| r.clone());
                    reads.push(r);
                    fed = Some(o.linear(&rf, &p[fw.0], Some(&p[fb.0])));
                    prev = Some(rf);
                }
                None => assert!(s.feed.is_none(), "a fed read needs feed"),
            }
            out.push((att, st.core.z.clone()));
        }
        (out, reads)
    }

    /// Move a state off its backend (`f = to_tensor`) and back
    /// ([`Self::lift_state`]): a truncated-BPTT boundary.
    pub fn to_host<O: Ops>(&self, o: &O, st: &BrainState<O::Val, M>) -> BrainState<Tensor, M> {
        BrainState { core: self.ctm.map_state(&st.core, &mut |v| o.to_tensor(v)), slots: st.slots.as_ref().map(|v| o.to_tensor(v)) }
    }

    pub fn lift_state<O: Ops>(&self, o: &mut O, p: &[O::Val], st: &BrainState<Tensor, M>) -> BrainState<O::Val, M> {
        let core = self.ctm.lift_state(o, p, &st.core);
        BrainState { core, slots: st.slots.as_ref().map(|t| o.constant(t.clone())) }
    }

    /// Bytes of the carried state (invariant 2: constant over time).
    pub fn state_bytes(&self, st: &BrainState<Tensor, M>) -> usize {
        (self.ctm.state_len(&st.core) + st.slots.as_ref().map_or(0, |t| t.data.len())) * std::mem::size_of::<f32>()
    }

    /// Parameter handles of the write's output projection (zero at init).
    pub fn write_out(&self) -> (P, P) { (self.out_w, self.out_b) }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use modgrad_autograd::{Eager, Tape};
    use modgrad_ctm::cmm::{CmmConfig, CmmMemory, NoMemory};

    pub(crate) fn small_cfg_pointer(d_lm: usize) -> BrainConfig {
        BrainConfig { pointer: true, ptr_dim: 3, ..small_cfg_persist(d_lm) }
    }

    pub(crate) fn small_cfg_persist(d_lm: usize) -> BrainConfig {
        BrainConfig { persist: true, gate_bias: -2.0, ..small_cfg(d_lm) }
    }

    pub(crate) fn small_cfg(d_lm: usize) -> BrainConfig {
        BrainConfig {
            d_lm, heads: 2, d_head: 3, n_action: 6, slots: 2, pairs_per_slot: 4, slot_rank: 3, persist: false, gate_bias: 0.0, pointer: false, ptr_dim: 0, ptr_temp: 0.0, ptr_keep: false,
            core: CtmCoreConfig { d_in: 5, d: 8, m_s: 3, nlm_hidden: 2, n_sync: 2, out_dims: 1, syn_depth: 1 },
        }
    }

    fn percept(batch: usize, c: usize, d: usize, seed: usize) -> Vec<f32> {
        (0..batch * c * d).map(|i| ((i * 13 + seed * 101) as f32 * 0.29).sin() * 2.0).collect()
    }

    /// A well-conditioned point for finite differences: decays off the
    /// clamp kink at 0 (see `cmm::ctm` tests), CMM gates open, the write
    /// projection non-zero so every upstream path carries gradient, and the
    /// initial states (z0, a0, b0, sink) at unit scale. At their init scale
    /// (0.1, 0.01, 0) they feed layer norms of near-zero variance (gain
    /// ~100), where a central difference is mostly curvature (cmm.b0: fd
    /// −281 vs analytic 28 at 1e-3).
    pub(crate) fn liven(store: &mut ParamStore, seed: u64) {
        let mut rng = SimpleRng::new(seed);
        for e in &store.entries.clone() {
            let s = &mut store.data[e.offset..e.offset + e.rows * e.cols];
            let n = &e.name;
            if n.ends_with("decay") { for v in s.iter_mut() { *v = 0.3; } }
            if n.ends_with("gamma") { for v in s.iter_mut() { *v = 0.5; } }
            if n.starts_with("brain.write.out") { for v in s.iter_mut() { *v = rng.next_normal() * 0.5; } }
            if n.ends_with(".z0") || n.ends_with(".a0") || n == "cmm.b0" || n == "cmm.sink" {
                for v in s.iter_mut() { *v = rng.next_normal(); }
            }
        }
    }

    /// Invariant 2: the carried state has the same size after 1 and after
    /// 10,000 chunks.
    #[test]
    fn state_is_constant_size() {
        fn check<M: WorkingMemory>(mem_cfg: &M::Config) {
          for cfg in [small_cfg(6), small_cfg_persist(6)] {
            let mut rng = SimpleRng::new(1);
            let mut store = ParamStore::new();
            let b: Brain<M> = Brain::build(cfg, mem_cfg, &mut store, &mut rng);
            let mut e = Eager;
            let p = store.lift(&mut e);
            let mut st = b.init(&mut e, &p, 2);
            let x = e.constant(Tensor::from_slice(&percept(2, 4, 6, 0), 8, 6));
            let mut after_one = 0;
            for i in 0..10_000 {
                let slots = b.chunk(&mut e, &p, &mut st, &x, 2, 4, 2);
                assert_eq!((slots.rows, slots.cols), (4, 6));
                if i == 0 { after_one = b.state_bytes(&b.to_host(&e, &st)); }
            }
            let host = b.to_host(&e, &st);
            assert_eq!(b.state_bytes(&host), after_one);
            assert!(host.core.z.data.iter().all(|v| v.is_finite()));
          }
        }
        check::<NoMemory>(&());
        check::<CmmMemory>(&CmmConfig { m_l: 2, blocks: 1, heads: 2, ..Default::default() });
    }

    /// Persistent slots hold: with the gate shut (bias −30) the slots after
    /// chunk 2 equal those after chunk 1 wherever chunk 2 would write
    /// something else; with it open (bias +30) they are chunk 2's write.
    #[test]
    fn persistent_gate_holds_and_overwrites() {
        for (bias, holds) in [(-30.0f32, true), (30.0, false)] {
            let mut rng = SimpleRng::new(9);
            let mut store = ParamStore::new();
            let b: Brain<NoMemory> = Brain::build(BrainConfig { gate_bias: bias, ..small_cfg_persist(6) }, &(), &mut store, &mut rng);
            liven(&mut store, 10);
            let gb = store.find("brain.write.gate.b").unwrap();
            store.slice_mut(gb).iter_mut().for_each(|v| *v = bias);
            let mut e = Eager;
            let p = store.lift(&mut e);
            let mut st = b.init(&mut e, &p, 1);
            let x1 = e.constant(Tensor::from_slice(&percept(1, 4, 6, 1), 4, 6));
            let x2 = e.constant(Tensor::from_slice(&percept(1, 4, 6, 2), 4, 6));
            let s1 = b.chunk(&mut e, &p, &mut st, &x1, 1, 4, 2);
            let s2 = b.chunk(&mut e, &p, &mut st, &x2, 1, 4, 2);
            let close = s1.data.iter().zip(&s2.data).all(|(a, c)| (a - c).abs() < 1e-6);
            assert_eq!(close, holds, "bias {bias}");
        }
    }

    /// Keep write: with the keep bias high the slots after chunk 2 are
    /// those after chunk 1; with it low they change.
    #[test]
    fn keep_write_holds_or_replaces() {
        for (bias, holds) in [(30.0f32, true), (-30.0, false)] {
            let mut rng = SimpleRng::new(9);
            let mut store = ParamStore::new();
            let b: Brain<NoMemory> = Brain::build(BrainConfig { ptr_keep: true, ..small_cfg_pointer(6) }, &(), &mut store, &mut rng);
            liven(&mut store, 10);
            let kb = store.find("brain.write.keep.b").unwrap();
            store.slice_mut(kb).iter_mut().for_each(|v| *v = bias);
            let mut e = Eager;
            let p = store.lift(&mut e);
            let x1 = e.constant(Tensor::from_slice(&percept(1, 4, 6, 1), 4, 6));
            let x2 = e.constant(Tensor::from_slice(&percept(1, 4, 6, 2), 4, 6));
            let mut st = b.init(&mut e, &p, 1);
            let s1 = b.chunk(&mut e, &p, &mut st, &x1, 1, 4, 2);
            let s2 = b.chunk(&mut e, &p, &mut st, &x2, 1, 4, 2);
            let same = |a: &Tensor, c: &Tensor| a.data.iter().zip(&c.data).all(|(x, y)| (x - y).abs() < 1e-4);
            assert_eq!(same(&s1, &s2), holds, "bias {bias}");
        }
    }

    /// `chunk_ticks` is `chunk_out` read at every tick: its last read equals
    /// `chunk_out`'s pointer attention over the same ticks (the sync carried,
    /// not restarted per tick), and earlier reads differ from it.
    #[test]
    fn chunk_ticks_last_read_is_chunk_out() {
        let mut rng = SimpleRng::new(21);
        let mut store = ParamStore::new();
        let b: Brain<NoMemory> = Brain::build(BrainConfig { persist: false, ..small_cfg_pointer(6) }, &(), &mut store, &mut rng);
        liven(&mut store, 22);
        let mut e = Eager;
        let p = store.lift(&mut e);
        let x = e.constant(Tensor::from_slice(&percept(1, 5, 6, 3), 5, 6));
        let mut st = b.init(&mut e, &p, 1);
        let att = b.chunk_out(&mut e, &p, &mut st, &x, 1, 5, 4).ptr_att.unwrap();
        let mut st2 = b.init(&mut e, &p, 1);
        let reads = b.chunk_ticks(&mut e, &p, &mut st2, &x, 1, 5, 4);
        assert_eq!(reads.len(), 4);
        let diff = |a: &Tensor, c: &Tensor| a.data.iter().zip(&c.data).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert!(diff(&reads[3].0, &att) < 1e-5, "last read {:?} vs chunk_out {:?}", reads[3].0.data, att.data);
        assert!(diff(&reads[0].0, &att) > 1e-4, "the first read should differ from the fourth");
        assert!(diff(&st2.core.z, &st.core.z) < 1e-5, "same state after the same ticks");
    }

    /// The closed loop: tick 1 is the open loop's (nothing fed yet), later
    /// ticks differ, and with batch 2 each item is fed only its own read
    /// (item 0 alone gives item 0's batched reads).
    #[test]
    fn chunk_ticks_fed_feeds_each_item_its_own_read() {
        let mut rng = SimpleRng::new(23);
        let mut store = ParamStore::new();
        let b: Brain<NoMemory> = Brain::build(BrainConfig { persist: false, ..small_cfg_pointer(6) }, &(), &mut store, &mut rng);
        liven(&mut store, 24);
        let mut e = Eager;
        let p = store.lift(&mut e);
        let diff = |a: &[f32], c: &[f32]| a.iter().zip(c).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        let x1 = e.constant(Tensor::from_slice(&percept(1, 5, 6, 3), 5, 6));
        let mut st = b.init(&mut e, &p, 1);
        let open = b.chunk_ticks(&mut e, &p, &mut st, &x1, 1, 5, 3);
        let mut st = b.init(&mut e, &p, 1);
        let fed = b.chunk_ticks_fed(&mut e, &p, &mut st, &x1, 1, 5, 3, true);
        assert!(diff(&open[0].0.data, &fed[0].0.data) < 1e-6, "tick 1 has nothing fed");
        assert!(diff(&open[2].0.data, &fed[2].0.data) > 1e-5, "tick 3 should see the fed read");
        let x2 = e.constant(Tensor::from_slice(&percept(2, 5, 6, 3), 10, 6));
        let mut st = b.init(&mut e, &p, 2);
        let both = b.chunk_ticks_fed(&mut e, &p, &mut st, &x2, 2, 5, 3, true);
        let m = both[2].0.data.len() / 2;
        let first = &percept(2, 5, 6, 3)[..30];
        let xa = e.constant(Tensor::from_slice(first, 5, 6));
        let mut st = b.init(&mut e, &p, 1);
        let alone = b.chunk_ticks_fed(&mut e, &p, &mut st, &xa, 1, 5, 3, true);
        assert!(diff(&both[2].0.data[..m], &alone[2].0.data) < 1e-5, "item 0 got another item's read");
        // Swapping in another percept's tick-1 read changes tick 2, and
        // swapping in its own read changes nothing.
        let mut st = b.init(&mut e, &p, 1);
        let (own, reads) = b.chunk_ticks_swap(&mut e, &p, &mut st, &x1, 1, 5, 3, true, None);
        let mut st = b.init(&mut e, &p, 1);
        let (same, _) = b.chunk_ticks_swap(&mut e, &p, &mut st, &x1, 1, 5, 3, true, Some(reads[0].clone()));
        assert!(diff(&own[1].0.data, &same[1].0.data) < 1e-6, "its own read swapped in");
        let xo = e.constant(Tensor::from_slice(&percept(1, 5, 6, 7), 5, 6));
        let mut st = b.init(&mut e, &p, 1);
        let (_, other) = b.chunk_ticks_swap(&mut e, &p, &mut st, &xo, 1, 5, 3, true, None);
        let mut st = b.init(&mut e, &p, 1);
        let (swapped, _) = b.chunk_ticks_swap(&mut e, &p, &mut st, &x1, 1, 5, 3, true, Some(other[0].clone()));
        assert!(diff(&own[0].0.data, &swapped[0].0.data) < 1e-6, "tick 1 is before any swap");
        assert!(diff(&own[1].0.data, &swapped[1].0.data) > 1e-5, "tick 2 should see the swapped read");
        // read_with on the pointer's own tick-1 attention (mean over slots)
        // is tick 1's read.
        let wmean: Vec<f32> = (0..5).map(|j| (0..own[0].0.data.len() / 5).map(|h| own[0].0.data[h * 5 + j]).sum::<f32>() / (own[0].0.data.len() / 5) as f32).collect();
        let rw = b.read_with(&mut e, &p, &x1, 1, 5, &wmean);
        assert!(diff(&rw.data, &reads[0].data) < 1e-5, "read_with vs the loop's read");
    }

    /// The fed read's own projection: tick 1 unchanged, later ticks differ.
    #[test]
    fn feed_proj_changes_only_fed_ticks() {
        let cfg = || BrainConfig { persist: false, ..small_cfg_pointer(6) };
        let mut store = ParamStore::new();
        let b: Brain<NoMemory> = Brain::build(cfg(), &(), &mut store, &mut SimpleRng::new(29));
        let mut s2 = ParamStore::new();
        let bf = Brain::<NoMemory>::build(cfg(), &(), &mut s2, &mut SimpleRng::new(29)).with_feed_proj(&mut s2, &mut SimpleRng::new(30));
        liven(&mut store, 24);
        liven(&mut s2, 24);
        let mut e = Eager;
        let (p, p2) = (store.lift(&mut e), s2.lift(&mut e));
        let diff = |a: &[f32], c: &[f32]| a.iter().zip(c).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        let x1 = e.constant(Tensor::from_slice(&percept(1, 5, 6, 3), 5, 6));
        let mut st = b.init(&mut e, &p, 1);
        let a = b.chunk_ticks_fed(&mut e, &p, &mut st, &x1, 1, 5, 3, true);
        let mut st = bf.init(&mut e, &p2, 1);
        let f = bf.chunk_ticks_fed(&mut e, &p2, &mut st, &x1, 1, 5, 3, true);
        assert!(diff(&a[0].0.data, &f[0].0.data) < 1e-6, "tick 1 has nothing fed");
        assert!(diff(&a[1].0.data, &f[1].0.data) > 1e-5, "tick 2 is fed through the new projection");
    }

    #[test]
    fn read_query_changes_only_fed_ticks() {
        let cfg = || BrainConfig { persist: false, ..small_cfg_pointer(6) };
        let mut store = ParamStore::new();
        let b: Brain<NoMemory> = Brain::build(cfg(), &(), &mut store, &mut SimpleRng::new(31));
        let mut s2 = ParamStore::new();
        let br = Brain::<NoMemory>::build(cfg(), &(), &mut s2, &mut SimpleRng::new(31)).with_read_query(&mut s2, &mut SimpleRng::new(32));
        liven(&mut store, 24);
        liven(&mut s2, 24);
        let mut e = Eager;
        let (p, p2) = (store.lift(&mut e), s2.lift(&mut e));
        let diff = |a: &[f32], c: &[f32]| a.iter().zip(c).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        let x1 = e.constant(Tensor::from_slice(&percept(1, 5, 6, 3), 5, 6));
        let mut st = b.init(&mut e, &p, 1);
        let a = b.chunk_ticks_fed(&mut e, &p, &mut st, &x1, 1, 5, 3, true);
        let mut st = br.init(&mut e, &p2, 1);
        let f = br.chunk_ticks_fed(&mut e, &p2, &mut st, &x1, 1, 5, 3, true);
        assert!(diff(&a[0].0.data, &f[0].0.data) < 1e-6, "tick 1 has no read before it");
        assert!(diff(&a[1].0.data, &f[1].0.data) > 1e-5, "tick 2's pointer sees tick 1's read");
        let mut st = br.init(&mut e, &p2, 1);
        let g = br.chunk_ticks_fed(&mut e, &p2, &mut st, &x1, 1, 5, 3, false);
        let mut st = b.init(&mut e, &p, 1);
        let h = b.chunk_ticks_fed(&mut e, &p, &mut st, &x1, 1, 5, 3, false);
        assert!(diff(&h[1].0.data, &g[1].0.data) < 1e-6, "without feed the path is off");
    }

    /// The write-time key read: None (or no `read_query`) is `chunk_out`; a
    /// key moves the write's pointer, and its gradient reaches `read_q`.
    #[test]
    fn keyed_write_moves_only_with_a_key() {
        let cfg = || BrainConfig { persist: false, ..small_cfg_pointer(6) };
        let mut s2 = ParamStore::new();
        let br = Brain::<NoMemory>::build(cfg(), &(), &mut s2, &mut SimpleRng::new(51)).with_read_query(&mut s2, &mut SimpleRng::new(52));
        liven(&mut s2, 24);
        let mut e = Eager;
        let p2 = s2.lift(&mut e);
        let diff = |a: &[f32], c: &[f32]| a.iter().zip(c).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        let x1 = e.constant(Tensor::from_slice(&percept(1, 5, 6, 3), 5, 6));
        let mut st = br.init(&mut e, &p2, 1);
        let a = br.chunk_out(&mut e, &p2, &mut st, &x1, 1, 5, 2).ptr_att.unwrap();
        let mut st = br.init(&mut e, &p2, 1);
        let n = br.chunk_out_keyed(&mut e, &p2, &mut st, &x1, 1, 5, 2, None).ptr_att.unwrap();
        assert!(diff(&a.data, &n.data) < 1e-7, "no key is chunk_out");
        let kr = br.read_with(&mut e, &p2, &x1, 1, 5, &[0.5, 0.5, 0.0, 0.0, 0.0]);
        let mut st = br.init(&mut e, &p2, 1);
        let k = br.chunk_out_keyed(&mut e, &p2, &mut st, &x1, 1, 5, 2, Some(&kr)).ptr_att.unwrap();
        assert!(diff(&a.data, &k.data) > 1e-4, "a key moves the pointer");
        let mut t = Tape::new();
        let lv = s2.lift_tape(&mut t);
        let x = t.constant(Tensor::from_slice(&percept(1, 5, 6, 3), 5, 6));
        let kr = br.read_with(&mut t, &lv, &x, 1, 5, &[0.5, 0.5, 0.0, 0.0, 0.0]);
        let mut st = br.init(&mut t, &lv, 1);
        let att = br.chunk_out_keyed(&mut t, &lv, &mut st, &x, 1, 5, 2, Some(&kr)).ptr_att.unwrap();
        let n = t.vals[att.0].data.len();
        let seed: Vec<f32> = (0..n).map(|i| ((i * 5 % 7) as f32) - 3.0).collect();
        let flat = t.reshape(att, 1, n);
        let g = s2.collect_grads(&t.backward_seeded(flat, &seed), &lv);
        let rq = s2.entries.iter().find(|en| en.name == "brain.ptr.read_q").unwrap();
        assert!(g[rq.offset..rq.offset + rq.rows * rq.cols].iter().any(|&v| v.abs() > 1e-6), "read_q gets gradient");
    }

    /// Inhibition of return: at λ = 0 the loop is unchanged; at λ > 0 tick 1
    /// is unchanged and tick 2 looks less at the row tick 1 looked at most.
    #[test]
    fn return_inhibition_is_zero_at_init_and_lowers_return() {
        let cfg = || BrainConfig { persist: false, ..small_cfg_pointer(6) };
        let mut store = ParamStore::new();
        let b: Brain<NoMemory> = Brain::build(cfg(), &(), &mut store, &mut SimpleRng::new(41));
        let mut s2 = ParamStore::new();
        let bi = Brain::<NoMemory>::build(cfg(), &(), &mut s2, &mut SimpleRng::new(41)).with_return_inhibition(&mut s2, &mut SimpleRng::new(42));
        liven(&mut store, 24);
        liven(&mut s2, 24);
        let mut e = Eager;
        let diff = |a: &[f32], c: &[f32]| a.iter().zip(c).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        let c = 5;
        let x1 = e.constant(Tensor::from_slice(&percept(1, c, 6, 3), c, 6));
        let run = |br: &Brain<NoMemory>, st: &ParamStore, e: &mut Eager| {
            let p = st.lift(e);
            let mut s = br.init(e, &p, 1);
            br.chunk_ticks_fed(e, &p, &mut s, &x1, 1, c, 3, true)
        };
        let a = run(&b, &store, &mut e);
        let z = run(&bi, &s2, &mut e);
        for t in 0..3 { assert!(diff(&a[t].0.data, &z[t].0.data) < 1e-6, "λ = 0 changes tick {}", t + 1); }
        let li = s2.entries.iter().find(|en| en.name == "brain.ptr.inhibit").unwrap().offset;
        s2.data[li] = 2.0;
        let f = run(&bi, &s2, &mut e);
        assert!(diff(&a[0].0.data, &f[0].0.data) < 1e-6, "tick 1 has nothing to inhibit");
        // Row tick 1 attended most (mean over slots), and its share at tick 2.
        let m = a[0].0.data.len() / c;
        let mean = |v: &[f32], j: usize| (0..m).map(|h| v[h * c + j]).sum::<f32>() / m as f32;
        let r = (0..c).max_by(|&i, &j| mean(&a[0].0.data, i).total_cmp(&mean(&a[0].0.data, j))).unwrap();
        assert!(mean(&f[1].0.data, r) < mean(&a[1].0.data, r) - 1e-3,
            "tick 2 on tick 1's top row: {} with inhibition vs {} without", mean(&f[1].0.data, r), mean(&a[1].0.data, r));
    }

    /// FD through the fed tick loop with inhibition of return: loss = Σ w ⊙
    /// every tick's pointer attention; λ and a sample of every other tensor.
    #[test]
    fn return_inhibition_gradients_match_finite_differences() {
        let cfg = BrainConfig { persist: false, ..small_cfg_pointer(6) };
        let (c, dl, ticks) = (5, 6, 3);
        let mut store = ParamStore::new();
        let b = Brain::<NoMemory>::build(cfg, &(), &mut store, &mut SimpleRng::new(43)).with_return_inhibition(&mut store, &mut SimpleRng::new(44));
        liven(&mut store, 25);
        let li = store.entries.iter().find(|en| en.name == "brain.ptr.inhibit").unwrap().offset;
        store.data[li] = 0.7;
        let x = percept(1, c, dl, 4);
        let loss_and_grads = |store: &ParamStore| -> (f32, Vec<f32>) {
            let mut t = Tape::new();
            let leaves = store.lift_tape(&mut t);
            let mut st = b.init(&mut t, &leaves, 1);
            let xv = t.constant(Tensor::from_slice(&x, c, dl));
            let out = b.chunk_ticks_fed(&mut t, &leaves, &mut st, &xv, 1, c, ticks, true);
            let mut total = None;
            for (k, (att, _)) in out.iter().enumerate() {
                let n = t.vals[att.0].data.len();
                let w: Vec<f32> = (0..n).map(|i| ((i * 7 + k * 3) as f32 * 0.37).cos()).collect();
                let w = t.constant(Tensor::from_slice(&w, n / c, c));
                let l = t.mul(*att, w);
                let l = t.sum(l);
                total = Some(match total { None => l, Some(a) => t.add(a, l) });
            }
            let root = total.unwrap();
            let loss = t.vals[root.0].data[0];
            let g = t.backward(root);
            (loss, store.collect_grads(&g, &leaves))
        };
        let (_, g) = loss_and_grads(&store);
        let mut probe = SimpleRng::new(6);
        let mut idxs = vec![li];
        for e in &store.entries { idxs.push(e.offset + probe.below(e.rows * e.cols)); }
        let mut worst = 0.0f32;
        let mut s2 = store.clone();
        for i in idxs {
            let orig = s2.data[i];
            let mut err = f32::INFINITY;
            let mut fd = 0.0;
            for eps in [1e-3f32, 3e-3] {
                s2.data[i] = orig + eps;
                let (lp, _) = loss_and_grads(&s2);
                s2.data[i] = orig - eps;
                let (lm, _) = loss_and_grads(&s2);
                s2.data[i] = orig;
                let f = (lp - lm) / (2.0 * eps);
                let e = (f - g[i]).abs() / f.abs().max(g[i].abs()).max(2e-2);
                if e < err { err = e; fd = f; }
            }
            if err > 5e-2 {
                let e = store.entries.iter().find(|e| i >= e.offset && i < e.offset + e.rows * e.cols).unwrap();
                eprintln!("FD MISMATCH {} [{}]: analytic {} fd {}", e.name, i - e.offset, g[i], fd);
            }
            worst = worst.max(err);
        }
        assert!(worst < 5e-2, "worst relative FD error {worst}");
        assert!(g[li].abs() > 1e-4, "λ gets gradient: {}", g[li]);
    }

    /// A constant mask on the tick loop's pointer (C27f's visited set):
    /// tick 1 is untouched; from tick 2 on the masked rows get exactly zero
    /// attention, and a loss on them alone sends exactly zero gradient to
    /// every parameter. Without the mask the same loss does not (the test
    /// discriminates).
    #[test]
    fn visited_mask_zeroes_attention_and_gradient() {
        let cfg = BrainConfig { persist: false, ..small_cfg_pointer(6) };
        let (c, dl, ticks) = (5, 6, 3);
        let mut store = ParamStore::new();
        let b = Brain::<NoMemory>::build(cfg, &(), &mut store, &mut SimpleRng::new(47)).with_read_query(&mut store, &mut SimpleRng::new(48));
        liven(&mut store, 26);
        let m = b.cfg.slots;
        let masked = [1usize, 2];
        let x = percept(1, c, dl, 5);
        // (each tick's attention, the parameter gradients of Σ w ⊙ att over
        // the masked rows at ticks ≥ 2).
        let run = |on: bool| -> (Vec<Vec<f32>>, Vec<f32>) {
            let mut t = Tape::new();
            let leaves = store.lift_tape(&mut t);
            let mut st = b.init(&mut t, &leaves, 1);
            let xv = t.constant(Tensor::from_slice(&x, c, dl));
            let mk: Vec<f32> = (0..m * c).map(|i| if masked.contains(&(i % c)) { -1e4 } else { 0.0 }).collect();
            let mk = t.constant(Tensor::from_slice(&mk, m, c));
            let (out, _) = b.chunk_ticks_masked(&mut t, &leaves, &mut st, &xv, 1, c, ticks, true, None, on.then_some(&mk));
            let mut total = None;
            for (k, (att, _)) in out.iter().enumerate().skip(1) {
                let w: Vec<f32> = (0..m * c).map(|i| if masked.contains(&(i % c)) { 1.0 + 0.3 * ((i + k) as f32).sin() } else { 0.0 }).collect();
                let w = t.constant(Tensor::from_slice(&w, m, c));
                let l = t.mul(*att, w);
                let l = t.sum(l);
                total = Some(match total { None => l, Some(a) => t.add(a, l) });
            }
            let atts = out.iter().map(|(a, _)| t.vals[a.0].data.clone()).collect();
            let g = t.backward(total.unwrap());
            (atts, store.collect_grads(&g, &leaves))
        };
        let (a_on, g_on) = run(true);
        let (a_off, g_off) = run(false);
        assert_eq!(a_on[0], a_off[0], "tick 1 is never masked");
        for t in 1..ticks {
            for i in 0..m * c {
                if masked.contains(&(i % c)) {
                    assert_eq!(a_on[t][i], 0.0, "tick {} row {}: masked attention {}", t + 1, i % c, a_on[t][i]);
                    assert!(a_off[t][i] > 1e-4, "unmasked control looks at row {}", i % c);
                }
            }
            for h in 0..m { assert!((a_on[t][h * c..(h + 1) * c].iter().sum::<f32>() - 1.0).abs() < 1e-5); }
        }
        assert!(g_on.iter().all(|&v| v == 0.0), "masked rows pass gradient: max {}", g_on.iter().fold(0.0f32, |a, &v| a.max(v.abs())));
        assert!(g_off.iter().any(|&v| v.abs() > 1e-6), "control: the same loss unmasked has gradient");
    }

    /// Pointer write at init: each slot is a convex blend of the chunk's
    /// rows (the learned correction is zero), so every slot coordinate lies
    /// between that coordinate's min and max over the rows.
    #[test]
    fn pointer_slots_start_as_blends_of_rows() {
        let mut rng = SimpleRng::new(4);
        let mut store = ParamStore::new();
        let cfg = BrainConfig { persist: false, ..small_cfg_pointer(6) };
        let b: Brain<NoMemory> = Brain::build(cfg, &(), &mut store, &mut rng);
        let mut e = Eager;
        let p = store.lift(&mut e);
        let mut st = b.init(&mut e, &p, 2);
        let (c, d) = (5, 6);
        let raw = percept(2, c, d, 7);
        let x = e.constant(Tensor::from_slice(&raw, 2 * c, d));
        let s = b.chunk(&mut e, &p, &mut st, &x, 2, c, 3);
        for bi in 0..2 { for m in 0..2 { for j in 0..d {
            let col: Vec<f32> = (0..c).map(|r| raw[(bi * c + r) * d + j]).collect();
            let (lo, hi) = col.iter().fold((f32::MAX, f32::MIN), |(a, z), &v| (a.min(v), z.max(v)));
            let v = s.data[(bi * 2 + m) * d + j];
            assert!(v >= lo - 1e-5 && v <= hi + 1e-5, "slot outside the rows' hull: {v} not in [{lo}, {hi}]");
        } } }
    }

    /// Zero-initialised write: every slot is exactly zero at init.
    #[test]
    fn slots_start_at_zero() {
        let mut rng = SimpleRng::new(2);
        for cfg in [small_cfg(6), small_cfg_persist(6)] {
            let mut store = ParamStore::new();
            let b: Brain<NoMemory> = Brain::build(cfg, &(), &mut store, &mut rng);
            let mut e = Eager;
            let p = store.lift(&mut e);
            let mut st = b.init(&mut e, &p, 1);
            let x = e.constant(Tensor::from_slice(&percept(1, 5, 6, 1), 5, 6));
            for _ in 0..3 {
                let s = b.chunk(&mut e, &p, &mut st, &x, 1, 5, 3);
                assert!(s.data.iter().all(|v| *v == 0.0));
            }
        }
    }

    /// FD through perceive, think and write over two chunks (state carried),
    /// loss = Σ w ⊙ slots. Every tensor of each part is probed.
    #[test]
    fn gradients_match_finite_differences() {
        fn check<M: WorkingMemory>(mem_cfg: &M::Config) {
          for cfg in [small_cfg(6), small_cfg_persist(6), small_cfg_pointer(6), BrainConfig { ptr_keep: true, ..small_cfg_pointer(6) }] {
            let (batch, c, dl) = (2, 4, 6);
            let mut rng = SimpleRng::new(3);
            let mut store = ParamStore::new();
            let b: Brain<M> = Brain::build(cfg, mem_cfg, &mut store, &mut rng);
            liven(&mut store, 4);
            let xs = [percept(batch, c, dl, 0), percept(batch, c, dl, 1)];
            let wts: Vec<f32> = (0..batch * 2 * dl).map(|i| ((i * 7) as f32 * 0.41).cos()).collect();
            let loss_and_grads = |store: &ParamStore| -> (f32, Vec<f32>) {
                let mut t = Tape::new();
                let leaves = store.lift_tape(&mut t);
                let mut st = b.init(&mut t, &leaves, batch);
                let w = t.constant(Tensor::from_slice(&wts, batch * 2, dl));
                let mut total = None;
                for x in &xs {
                    let xv = t.constant(Tensor::from_slice(x, batch * c, dl));
                    let s = b.chunk(&mut t, &leaves, &mut st, &xv, batch, c, 3);
                    let l = t.mul(s, w);
                    let l = t.sum(l);
                    total = Some(match total { None => l, Some(a) => t.add(a, l) });
                }
                let root = total.unwrap();
                let loss = t.vals[root.0].data[0];
                let g = t.backward(root);
                (loss, store.collect_grads(&g, &leaves))
            };
            let (_, g) = loss_and_grads(&store);
            let mut probe = SimpleRng::new(5);
            let mut idxs: Vec<usize> = store.entries.iter()
                .flat_map(|e| { let n = e.rows * e.cols; [e.offset + probe.below(n), e.offset + probe.below(n)] })
                .collect();
            for _ in 0..20 { idxs.push(probe.below(store.data.len())); }
            let mut worst = 0.0f32;
            let mut s2 = store.clone();
            for i in idxs {
                // Two step sizes, keep the better: the loss is O(4) and many
                // gradients are O(0.03), so at 1e-3 f32 rounding alone is
                // ~10% (kv_ln.g: fd 0.019 at 3e-4, 0.031 at 1e-3, 0.0275 at
                // 3e-3 vs analytic 0.0278); while z0 sits behind the action
                // sync's layer norm with gain ~100 at init (products of
                // N(0, 0.1²) values), so 3e-3 is mostly curvature there
                // (fd −203 vs analytic −232; 1e-3 agrees). Gradients under
                // 0.02 are judged on absolute error: rounding alone misses
                // cmm.sink by 5e-4 on the keep write (fd 0.0018 vs 0.0024;
                // keep.b and ptr.* agree).
                let orig = s2.data[i];
                let mut err = f32::INFINITY;
                let mut fd = 0.0;
                for eps in [1e-3f32, 3e-3] {
                    s2.data[i] = orig + eps;
                    let (lp, _) = loss_and_grads(&s2);
                    s2.data[i] = orig - eps;
                    let (lm, _) = loss_and_grads(&s2);
                    s2.data[i] = orig;
                    let f = (lp - lm) / (2.0 * eps);
                    let e = (f - g[i]).abs() / f.abs().max(g[i].abs()).max(2e-2);
                    if e < err { err = e; fd = f; }
                }
                if err > 5e-2 {
                    let e = store.entries.iter().find(|e| i >= e.offset && i < e.offset + e.rows * e.cols).unwrap();
                    eprintln!("FD MISMATCH {} [{}]: analytic {} fd {} (persist {} pointer {} keep {})", e.name, i - e.offset, g[i], fd, b.cfg.persist, b.cfg.pointer, b.cfg.ptr_keep);
                }
                worst = worst.max(err);
            }
            assert!(worst < 5e-2, "worst relative FD error {worst}");
          }
        }
        check::<NoMemory>(&());
        check::<CmmMemory>(&CmmConfig { m_l: 2, blocks: 1, heads: 2, ..Default::default() });
    }
}
