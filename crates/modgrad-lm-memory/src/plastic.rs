//! The plastic tier (ctm-lm.md §15; memory-tiers.md "Plastic weights"): what
//! was experienced, kept as a persistent change of weights, a
//! [`WeightOverlay`] over the frozen slow weights. Day writes it on every
//! experience; Night drains it into the slow weights. One writer per weight
//! set, by borrows: [`Day`] holds the tier `&mut` and the slow weights `&`,
//! [`Night`] holds both `&mut`.
//!
//! The tiers are the write arms of ctm-lm.md §15, bit for bit:
//! [`MainWrite`], [`LoraWrite`], [`FullDelta`], and the [`NullSpace`] layer
//! over any of them (the null-space arm is `NullSpace<FullDelta>`). Recall is a forward
//! pass of the overlaid model: a tier keeps no index of what it was written,
//! `EpisodeStore` stays the only indexed store.

use modgrad_compute::neuron::SimpleRng;
use modgrad_memory::episode::{EncoderId, Stamp};
use modgrad_transformer::model::GptModel;
use modgrad_transformer::overlay::{Proj, WeightOverlay};
use modgrad_transformer::seq::{gemm_nn, gemm_nt, Segment};
use modgrad_transformer::tensor::WeightView;

/// One experience: `tokens`, and the `rows` whose next token is a target
/// (the write's loss is `tokens[r + 1]` predicted at row `r`), stamped with
/// when/where and keyed by the encoder that produced it.
#[derive(Debug, Clone)]
pub struct Experience { pub tokens: Vec<u32>, pub rows: Vec<usize>, pub stamp: Stamp, pub enc: EncoderId }

/// How one write runs.
#[derive(Debug, Clone, Copy)]
pub struct WriteOpts {
    pub lr: f32,
    /// SGD steps at most.
    pub max_steps: usize,
    /// Stop once the target loss is below this.
    pub stop_loss: f32,
    /// Seeds the write's randomness (the null-space basis).
    pub seed: u64,
}

/// What a write reads besides the experience: the slow weights it overlays.
pub struct WriteCtx<'a> { pub slow: &'a GptModel, pub opts: WriteOpts }

/// `steps` taken (`max_steps` if the loss never got below `stop_loss`) and
/// the last target loss seen.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Receipt { pub steps: usize, pub loss: f32, pub version: u64 }

/// A write refused: the experience was keyed by another encoder.
#[derive(Debug, Clone, PartialEq)]
pub struct StaleEncoder { pub expected: EncoderId, pub got: EncoderId }

/// Read the overlaid model's hidden state at the last of `tokens`, after block `layer`.
#[derive(Debug, Clone)]
pub struct Cue { pub tokens: Vec<u32>, pub layer: usize }

/// A recalled state (`[d]`), for `Reset::Seeded` facets of the CMM bank.
/// `enc` is the tier's encoder at the cue's layer; the state is a function
/// of both weight sets, so it carries both versions.
#[derive(Debug, Clone, PartialEq)]
pub struct Seed { pub enc: EncoderId, pub tier_version: u64, pub model_version: u64, pub v: Vec<f32> }

/// What Night takes from the tier: the overlay as it stood and the stamps
/// of the experiences in it. The tier is left empty.
#[derive(Debug, Clone)]
pub struct Consolidation { pub overlay: WeightOverlay, pub stamps: Vec<Stamp>, pub enc: EncoderId, pub version: u64 }

pub trait PlasticTier {
    fn encoder_id(&self) -> &EncoderId;
    /// Bumped by every write and every drain.
    fn version(&self) -> u64;
    fn overlay(&self) -> &WeightOverlay;
    /// Day only (through [`Day`]).
    fn write(&mut self, exp: &Experience, ctx: &WriteCtx<'_>) -> Result<Receipt, StaleEncoder>;
    /// A function of the weights only: the overlaid forward on the cue.
    fn recall(&self, slow: &SlowWeights, cue: &Cue) -> Seed {
        let m = &slow.model;
        let d = m.config.model_dim.get();
        let n = cue.tokens.len();
        let mut h = m.embed_seq(&cue.tokens);
        m.forward_blocks_seq_overlaid(&mut h, &[Segment { start: 0, len: n }], 0..cue.layer + 1, Some(self.overlay()));
        let enc = EncoderId { layer: cue.layer as u16, ..self.encoder_id().clone() };
        Seed { enc, tier_version: self.version(), model_version: slow.version(), v: h[(n - 1) * d..].to_vec() }
    }
    /// Night only (through [`Night`]).
    fn drain_for_night(&mut self) -> Consolidation;
}

// ─── Gradient-written tiers ─────────────────────────────────

/// State every gradient-written tier keeps: its overlay over the site
/// projections (one entry per site, in site order) and the stamps written.
#[derive(Debug, Clone)]
pub struct Core { enc: EncoderId, overlay: WeightOverlay, dims: Vec<(usize, usize)>, version: u64, stamps: Vec<Stamp> }

impl Core {
    pub fn new(slow: &GptModel, sites: &[(usize, Proj)], enc: EncoderId) -> Self {
        let dims = sites.iter().map(|&(b, p)| p.dims(&slow.blocks[b])).collect();
        Core { enc, overlay: WeightOverlay::zeros(slow, sites), dims, version: 0, stamps: Vec::new() }
    }
    /// `(rows, cols)` of site `m`.
    pub fn dims(&self, m: usize) -> (usize, usize) { self.dims[m] }
    pub fn sites(&self) -> usize { self.dims.len() }
    fn delta_mut(&mut self, m: usize) -> &mut Vec<f32> { &mut self.overlay.entries[m].delta }
}

/// A tier written by SGD on the experience's target loss, one step per site
/// per iteration. Every `GradTier` is a [`PlasticTier`].
pub trait GradTier {
    fn core(&self) -> &Core;
    fn core_mut(&mut self) -> &mut Core;
    /// Apply site `m`'s gradient wrt `W + ΔW` (laid out as the weight). A
    /// wrapping layer may edit `gw` before passing it on.
    fn step(&mut self, m: usize, gw: &mut [f32], lr: f32);
    /// Whether [`Self::end_write`] wants the write's summed raw gradients.
    fn keeps_sum(&self) -> bool { false }
    fn end_write(&mut self, _sum: &[Vec<f32>], _seed: u64) {}
    /// Empty the pathway (ΔW = 0) once Night has its overlay.
    fn clear(&mut self);
}

impl<T: GradTier> PlasticTier for T {
    fn encoder_id(&self) -> &EncoderId { &self.core().enc }
    fn version(&self) -> u64 { self.core().version }
    fn overlay(&self) -> &WeightOverlay { &self.core().overlay }

    fn write(&mut self, exp: &Experience, ctx: &WriteCtx<'_>) -> Result<Receipt, StaleEncoder> {
        if exp.enc != self.core().enc { return Err(StaleEncoder { expected: self.core().enc.clone(), got: exp.enc.clone() }); }
        let o = ctx.opts;
        let segs = [Segment { start: 0, len: exp.tokens.len() }];
        let targets: Vec<u32> = exp.rows.iter().map(|&r| exp.tokens[r + 1]).collect();
        let n = self.core().sites();
        let mut sum: Option<Vec<Vec<f32>>> = self.keeps_sum().then(|| (0..n).map(|m| { let (r, c) = self.core().dims(m); vec![0.0; r * c] }).collect());
        let (mut steps, mut loss) = (o.max_steps, f32::NAN);
        for step in 0..o.max_steps {
            let (l, g) = ctx.slow.lm_grads_overlaid(&exp.tokens, &segs, &exp.rows, &targets, Some(self.overlay()));
            loss = l;
            if l < o.stop_loss { steps = step; break; }
            for m in 0..n {
                let e = &self.core().overlay.entries[m];
                let mut gw = g.blocks[e.block].proj(e.proj).to_vec();
                if let Some(s) = sum.as_mut() { for (a, x) in s[m].iter_mut().zip(&gw) { *a += x; } }
                self.step(m, &mut gw, o.lr);
            }
        }
        if let Some(s) = sum { self.end_write(&s, o.seed); }
        let c = self.core_mut();
        c.version += 1;
        c.stamps.push(exp.stamp.clone());
        Ok(Receipt { steps, loss, version: c.version })
    }

    fn drain_for_night(&mut self) -> Consolidation {
        let overlay = self.core().overlay.clone();
        self.clear();
        let c = self.core_mut();
        c.version += 1;
        Consolidation { overlay, stamps: std::mem::take(&mut c.stamps), enc: c.enc.clone(), version: c.version }
    }
}

/// A full-rank ΔW per site, plain SGD.
#[derive(Debug, Clone)]
pub struct FullDelta { core: Core }

impl FullDelta {
    pub fn new(slow: &GptModel, sites: &[(usize, Proj)], enc: EncoderId) -> Self { FullDelta { core: Core::new(slow, sites, enc) } }
}

impl GradTier for FullDelta {
    fn core(&self) -> &Core { &self.core }
    fn core_mut(&mut self) -> &mut Core { &mut self.core }
    fn step(&mut self, m: usize, gw: &mut [f32], lr: f32) {
        for (x, dx) in self.core.delta_mut(m).iter_mut().zip(gw.iter()) { *x -= lr * dx; }
    }
    fn clear(&mut self) { for e in &mut self.core.overlay.entries { e.delta.fill(0.0); } }
}

/// The baseline: writes go straight into the site weights (nanoctm's
/// failure). Kept as ΔW over W₀, the arithmetic of §15's main-weights arm, which makes
/// it the same update as [`FullDelta`].
#[derive(Debug, Clone)]
pub struct MainWrite(FullDelta);

impl MainWrite {
    pub fn new(slow: &GptModel, sites: &[(usize, Proj)], enc: EncoderId) -> Self { MainWrite(FullDelta::new(slow, sites, enc)) }
}

impl GradTier for MainWrite {
    fn core(&self) -> &Core { self.0.core() }
    fn core_mut(&mut self) -> &mut Core { self.0.core_mut() }
    fn step(&mut self, m: usize, gw: &mut [f32], lr: f32) { self.0.step(m, gw, lr) }
    fn clear(&mut self) { self.0.clear() }
}

/// A persistent rank-`rank` pathway per site, `ΔW = B·A`: A ~ N(0, 1/cols),
/// B = 0 (so B gets a gradient at once and A from then on), SGD on both.
#[derive(Debug, Clone)]
pub struct LoraWrite { core: Core, rank: usize, a: Vec<Vec<f32>>, b: Vec<Vec<f32>> }

impl LoraWrite {
    pub fn new(slow: &GptModel, sites: &[(usize, Proj)], enc: EncoderId, rank: usize, seed: u64) -> Self {
        let core = Core::new(slow, sites, enc);
        let mut rng = SimpleRng::new(seed);
        let a = (0..core.sites()).map(|m| {
            let cols = core.dims(m).1;
            let sd = (1.0 / cols as f32).sqrt();
            (0..rank * cols).map(|_| rng.next_normal() * sd).collect()
        }).collect();
        let b = (0..core.sites()).map(|m| vec![0.0; core.dims(m).0 * rank]).collect();
        LoraWrite { core, rank, a, b }
    }
    pub fn rank(&self) -> usize { self.rank }
}

impl GradTier for LoraWrite {
    fn core(&self) -> &Core { &self.core }
    fn core_mut(&mut self) -> &mut Core { &mut self.core }
    fn step(&mut self, m: usize, gw: &mut [f32], lr: f32) {
        let ((d, dff), r) = (self.core.dims(m), self.rank);
        let (a, b) = (&mut self.a[m], &mut self.b[m]);
        // gA = Bᵀ gw [r×dff]; gB = gw Aᵀ [d×r], both from the old factors.
        let mut ga = vec![0.0f32; r * dff];
        for i in 0..d { for k in 0..r { let bik = b[i * r + k]; if bik == 0.0 { continue; }
            for (o, x) in ga[k * dff..(k + 1) * dff].iter_mut().zip(&gw[i * dff..(i + 1) * dff]) { *o += bik * x; } } }
        let mut gb = vec![0.0f32; d * r];
        gemm_nt(gw, WeightView::F32(a), &mut gb, d, dff, r);
        for (x, dx) in a.iter_mut().zip(&ga) { *x -= lr * dx; }
        for (x, dx) in b.iter_mut().zip(&gb) { *x -= lr * dx; }
        let delta = &mut self.core.overlay.entries[m].delta;
        gemm_nn(b, WeightView::F32(a), delta, d, r, dff, false);
    }
    fn clear(&mut self) {
        for b in &mut self.b { b.fill(0.0); }
        for e in &mut self.core.overlay.entries { e.delta.fill(0.0); }
    }
}

// ─── Null-space layer ───────────────────────────────────────

/// Input directions protected per write and site.
const BASIS_PER_WRITE: usize = 4;
const POWER_ITERS: usize = 20;

/// Projects every step's gradient off the input directions of earlier
/// writes before the inner tier sees it. After each write, the top 4 right
/// singular vectors of the write's summed raw gradient (power iteration),
/// made orthogonal to Q, are appended to Q; one Q per site. The inner tier
/// gets the projected full gradient (for [`LoraWrite`], before gA/gB).
/// Night's drain leaves Q in place.
#[derive(Debug, Clone)]
pub struct NullSpace<T> { inner: T, q: Vec<Vec<f32>>, nq: Vec<usize> }

impl<T: GradTier> NullSpace<T> {
    pub fn new(inner: T) -> Self {
        let n = inner.core().sites();
        NullSpace { inner, q: vec![Vec::new(); n], nq: vec![0; n] }
    }
    pub fn inner(&self) -> &T { &self.inner }
    /// Basis vectors (rows of Q, each `cols` long) at site `m`.
    pub fn basis(&self, m: usize) -> &[f32] { &self.q[m] }
    pub fn basis_len(&self, m: usize) -> usize { self.nq[m] }

    fn extend_basis(&mut self, sum: &[Vec<f32>], seed: u64) {
        let mut rng = SimpleRng::new(seed);
        for (m, g) in sum.iter().enumerate() {
            let (d, dff) = self.inner.core().dims(m);
            let mut vs: Vec<Vec<f32>> = (0..BASIS_PER_WRITE).map(|_| (0..dff).map(|_| rng.next_normal()).collect()).collect();
            for _ in 0..POWER_ITERS {
                for v in vs.iter_mut() {
                    let mut gv = vec![0.0f32; d];
                    gemm_nt(v.as_slice(), WeightView::F32(g), &mut gv, 1, dff, d);
                    gemm_nn(&gv, WeightView::F32(g), v.as_mut_slice(), 1, d, dff, false);
                }
                orthonormalise(&mut vs, &[]);
            }
            let q = std::mem::take(&mut self.q[m]);
            let prev: Vec<&[f32]> = q.chunks(dff).collect();
            orthonormalise(&mut vs, &prev);
            let mut q = q;
            for v in vs.iter().filter(|v| v.iter().any(|x| x.is_finite() && *x != 0.0)) { q.extend_from_slice(v); self.nq[m] += 1; }
            self.q[m] = q;
        }
    }
}

impl<T: GradTier> GradTier for NullSpace<T> {
    fn core(&self) -> &Core { self.inner.core() }
    fn core_mut(&mut self) -> &mut Core { self.inner.core_mut() }
    fn step(&mut self, m: usize, gw: &mut [f32], lr: f32) {
        let k = self.nq[m];
        if k > 0 {
            // gw −= (gw Qᵀ) Q, Q rows = basis vectors in the input space.
            let (d, dff) = self.inner.core().dims(m);
            let mut c = vec![0.0f32; d * k];
            gemm_nt(gw, WeightView::F32(&self.q[m]), &mut c, d, dff, k);
            for x in c.iter_mut() { *x = -*x; }
            gemm_nn(&c, WeightView::F32(&self.q[m]), gw, d, k, dff, true);
        }
        self.inner.step(m, gw, lr)
    }
    fn keeps_sum(&self) -> bool { true }
    fn end_write(&mut self, sum: &[Vec<f32>], seed: u64) {
        self.extend_basis(sum, seed);
        if self.inner.keeps_sum() { self.inner.end_write(sum, seed); }
    }
    fn clear(&mut self) { self.inner.clear() }
}

/// Gram–Schmidt (twice) of `vs` against `against` and each other; a vector
/// with nothing left becomes zero.
fn orthonormalise(vs: &mut [Vec<f32>], against: &[&[f32]]) {
    for i in 0..vs.len() {
        for _ in 0..2 {
            for a in against { let c: f32 = vs[i].iter().zip(*a).map(|(x, y)| x * y).sum(); for (x, y) in vs[i].iter_mut().zip(*a) { *x -= c * y; } }
            for j in 0..i { let c: f32 = vs[i].iter().zip(&vs[j]).map(|(x, y)| x * y).sum(); let vj = vs[j].clone(); for (x, y) in vs[i].iter_mut().zip(&vj) { *x -= c * y; } }
        }
        let n = vs[i].iter().map(|x| x * x).sum::<f32>().sqrt();
        if n > 1e-6 { for x in vs[i].iter_mut() { *x /= n; } } else { for x in vs[i].iter_mut() { *x = 0.0; } }
    }
}

// ─── Day and Night ──────────────────────────────────────────

/// The weights only Night writes, and how many times Night has written them.
pub struct SlowWeights { pub model: GptModel, version: u64 }

impl SlowWeights {
    pub fn new(model: GptModel) -> Self { SlowWeights { model, version: 0 } }
    /// Bumped by every [`Night::consolidate`].
    pub fn version(&self) -> u64 { self.version }
}

/// The day clock: writes the plastic tier, reads the slow weights. While a
/// `Day` lives, nothing else can write either; a [`Night`] cannot start.
///
/// ```compile_fail,E0499
/// # use modgrad_lm_memory::plastic::*;
/// fn overlap<T: PlasticTier>(fast: &mut T, slow: &mut SlowWeights) {
///     let day = Day::new(fast, slow);
///     let night = Night::new(fast, slow);
///     drop(day);
/// }
/// ```
pub struct Day<'a, T> { fast: &'a mut T, slow: &'a SlowWeights }

impl<'a, T: PlasticTier> Day<'a, T> {
    pub fn new(fast: &'a mut T, slow: &'a SlowWeights) -> Self { Day { fast, slow } }
    pub fn write(&mut self, exp: &Experience, opts: WriteOpts) -> Result<Receipt, StaleEncoder> {
        self.fast.write(exp, &WriteCtx { slow: &self.slow.model, opts })
    }
    pub fn recall(&self, cue: &Cue) -> Seed { self.fast.recall(self.slow, cue) }
    pub fn fast(&self) -> &T { self.fast }
    pub fn slow(&self) -> &SlowWeights { self.slow }
}

/// The night clock: the only writer of the slow weights, and the tier's consolidator.
pub struct Night<'a, T> { fast: &'a mut T, slow: &'a mut SlowWeights }

impl<'a, T: PlasticTier> Night<'a, T> {
    pub fn new(fast: &'a mut T, slow: &'a mut SlowWeights) -> Self { Night { fast, slow } }
    /// The replay-free baseline: drain the tier and add its ΔW into the slow
    /// weights, so the model after equals the overlaid model before.
    pub fn consolidate(self) -> Consolidation {
        let c = self.fast.drain_for_night();
        c.overlay.add_into(&mut self.slow.model);
        self.slow.version += 1;
        c
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use modgrad_memory::episode::Precision;
    use modgrad_transformer::seq::tiny_llama_model;

    fn enc() -> EncoderId { EncoderId { model: "tiny".into(), layer: 0, precision: Precision::F32, version: 1 } }
    fn sites() -> Vec<(usize, Proj)> { (0..3).map(|b| (b, Proj::Down)).collect() }
    fn exp(tokens: &[u32]) -> Experience {
        Experience { tokens: tokens.to_vec(), rows: vec![tokens.len() - 3, tokens.len() - 2], stamp: Stamp { time: 1, place: "here".into() }, enc: enc() }
    }
    fn opts(seed: u64) -> WriteOpts { WriteOpts { lr: 0.3, max_steps: 40, stop_loss: 0.05, seed } }
    fn hidden(m: &GptModel, toks: &[u32], layer: usize) -> Vec<f32> {
        let d = m.config.model_dim.get();
        let mut h = m.embed_seq(toks);
        m.forward_blocks_seq(&mut h, &[Segment { start: 0, len: toks.len() }], 0..layer + 1);
        h[(toks.len() - 1) * d..].to_vec()
    }
    fn logits(m: &GptModel, toks: &[u32], ov: Option<&WeightOverlay>) -> Vec<f32> {
        let mut h = m.embed_seq(toks);
        m.forward_blocks_seq_overlaid(&mut h, &[Segment { start: 0, len: toks.len() }], 0..m.blocks.len(), ov);
        m.logits_rows(&h, &[toks.len() - 1]).0
    }

    /// LoraWrite materialises ΔW = B·A and the forward adds it to W₀; the
    /// in-place form accumulates B·A into W₀ in one GEMM. Same bits, at a
    /// SmolLM2-360M MLP-down shape.
    #[test]
    fn lora_delta_plus_w0_is_the_accumulated_gemm() {
        let (d, r, dff) = (960, 8, 2560);
        let mut rng = SimpleRng::new(3);
        let mut v = |n: usize, s: f32| (0..n).map(|_| rng.next_normal() * s).collect::<Vec<f32>>();
        let (w0, b, a) = (v(d * dff, 0.05), v(d * r, 0.01), v(r * dff, 0.02));
        let mut inplace = w0.clone();
        gemm_nn(&b, WeightView::F32(&a), &mut inplace, d, r, dff, true);
        let mut delta = vec![0.0f32; d * dff];
        gemm_nn(&b, WeightView::F32(&a), &mut delta, d, r, dff, false);
        let ours: Vec<f32> = w0.iter().zip(&delta).map(|(x, dx)| x + dx).collect();
        assert!(inplace.iter().zip(&ours).all(|(x, y)| x.to_bits() == y.to_bits()));
    }

    fn writes_and_leaves_slow_untouched<T: PlasticTier>(mut t: T) -> T {
        let slow = SlowWeights::new(tiny_llama_model(4));
        let before = slow.model.forward_seq_logits(&[3, 17, 42, 8, 9]);
        let r = Day::new(&mut t, &slow).write(&exp(&[3, 17, 42, 8, 9]), opts(1)).unwrap();
        assert!(r.steps > 0 && r.loss < 0.05, "{r:?}");
        assert_eq!(r.version, 1);
        assert_eq!(slow.model.forward_seq_logits(&[3, 17, 42, 8, 9]), before, "Day never writes the slow weights");
        t
    }

    #[test]
    fn every_tier_writes() {
        let m = tiny_llama_model(4);
        writes_and_leaves_slow_untouched(MainWrite::new(&m, &sites(), enc()));
        writes_and_leaves_slow_untouched(FullDelta::new(&m, &sites(), enc()));
        writes_and_leaves_slow_untouched(LoraWrite::new(&m, &sites(), enc(), 4, 1));
        let n = writes_and_leaves_slow_untouched(NullSpace::new(FullDelta::new(&m, &sites(), enc())));
        assert!((0..3).all(|s| n.basis_len(s) == BASIS_PER_WRITE));
        writes_and_leaves_slow_untouched(NullSpace::new(LoraWrite::new(&m, &sites(), enc(), 4, 1)));
    }

    #[test]
    fn stale_encoder_is_refused() {
        let slow = SlowWeights::new(tiny_llama_model(4));
        let mut t = FullDelta::new(&slow.model, &sites(), enc());
        let mut e = exp(&[3, 17, 42, 8, 9]);
        e.enc.version = 2;
        assert!(Day::new(&mut t, &slow).write(&e, opts(1)).is_err());
        assert_eq!(t.version(), 0);
        assert!(t.overlay().entries.iter().all(|e| e.delta.iter().all(|&x| x == 0.0)));
    }

    /// Recall is the overlaid forward: the same state as the slow weights
    /// with ΔW written in, and it moves when a write does.
    #[test]
    fn recall_is_a_function_of_the_weights() {
        let slow = SlowWeights::new(tiny_llama_model(4));
        let mut t = FullDelta::new(&slow.model, &sites(), enc());
        let cue = Cue { tokens: vec![3, 17, 42], layer: 2 };
        let s0 = Day::new(&mut t, &slow).recall(&cue);
        assert_eq!(s0.v, hidden(&slow.model, &cue.tokens, 2));
        Day::new(&mut t, &slow).write(&exp(&[3, 17, 42, 8, 9]), opts(1)).unwrap();
        let s2 = Day::new(&mut t, &slow).recall(&cue);
        assert_ne!(s0.v, s2.v);
        let mut mutated = tiny_llama_model(4);
        t.overlay().add_into(&mut mutated);
        assert_eq!(s2.v, hidden(&mutated, &cue.tokens, 2));
        assert_eq!((s2.tier_version, s2.model_version, s2.enc.layer), (1, 0, 2));
    }

    /// The second write moves ΔW only off the first write's protected input
    /// directions: (ΔW₂ − ΔW₁) Qᵀ ≈ 0 at every site.
    #[test]
    fn null_space_protects_earlier_writes() {
        let slow = SlowWeights::new(tiny_llama_model(4));
        let mut t = NullSpace::new(FullDelta::new(&slow.model, &sites(), enc()));
        Day::new(&mut t, &slow).write(&exp(&[3, 17, 42, 8, 9]), opts(1)).unwrap();
        let first = t.overlay().clone();
        let q1: Vec<(Vec<f32>, usize)> = (0..3).map(|m| (t.basis(m).to_vec(), t.basis_len(m))).collect();
        Day::new(&mut t, &slow).write(&exp(&[5, 30, 22, 1, 11, 7]), opts(2)).unwrap();
        for m in 0..3 {
            let (d, dff) = t.core().dims(m);
            let (q, k) = &q1[m];
            let k = *k;
            let moved: Vec<f32> = t.overlay().entries[m].delta.iter().zip(&first.entries[m].delta).map(|(a, b)| a - b).collect();
            assert!(moved.iter().any(|&x| x != 0.0));
            let mut c = vec![0.0f32; d * k];
            gemm_nt(&moved, WeightView::F32(q), &mut c, d, dff, k);
            let rel = c.iter().map(|x| x.abs()).fold(0.0f32, f32::max) / moved.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
            assert!(rel < 1e-4, "site {m}: {rel}");
        }
    }

    /// Night folds the tier into the slow weights: the model after equals
    /// the overlaid model before, and the tier is empty.
    #[test]
    fn night_consolidates_and_empties() {
        let mut slow = SlowWeights::new(tiny_llama_model(4));
        let mut t = LoraWrite::new(&slow.model, &sites(), enc(), 4, 1);
        Day::new(&mut t, &slow).write(&exp(&[3, 17, 42, 8, 9]), opts(1)).unwrap();
        let probe = [5u32, 30, 22, 1];
        let before = logits(&slow.model, &probe, Some(t.overlay()));
        let c = Night::new(&mut t, &mut slow).consolidate();
        assert_eq!((c.stamps.len(), c.version, t.version(), slow.version()), (1, 2, 2, 1));
        let s = Day::new(&mut t, &slow).recall(&Cue { tokens: probe.to_vec(), layer: 2 });
        assert_eq!((s.tier_version, s.model_version), (2, 1));
        assert!(t.overlay().entries.iter().all(|e| e.delta.iter().all(|&x| x == 0.0)));
        let after = logits(&slow.model, &probe, Some(t.overlay()));
        assert!(before.iter().zip(&after).all(|(a, b)| (a - b).abs() < 1e-5));
    }
}
