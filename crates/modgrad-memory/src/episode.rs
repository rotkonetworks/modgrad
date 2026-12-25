//! Episodic store: episodes are bound facets; the index is not the content.
//!
//! Spec: docs/AFFECT_AND_EPISODIC.md §4–§6, docs/design/memory-tiers.md
//! (row "Episodic"). This module replaces `episodic.rs` once its consumers
//! migrate.
//!
//! - An [`Episode`] binds four facets: `what` (pooled frozen-encoder state),
//!   `where_` (context), `when` (temporal context at encoding) and
//!   `feeling` ([`Affect`]).
//! - The index is `kWTA(Σ_f P_f · facet_f)` with a **fixed** random
//!   projection `P` drawn once and persisted with the store, so the code is
//!   a function of content and a partial cue can reach it.
//! - A cue carries any non-empty subset of facets. Matching uses only the
//!   facets the cue has: the stored episode's code is recomputed over the
//!   same subset before comparing.
//! - Recall is best match with a margin, never a soft average:
//!   [`Recall::Hit`], [`Recall::Ambiguous`] or [`Recall::Miss`].
//! - `what`/`where_` facets carry an [`EncoderId`]; a facet whose encoder
//!   differs from the store's is refused, never matched.
//! - Eviction reuses dead slots first, then the lowest `strength × recency`.

use modgrad_compute::neuron::SimpleRng;
use serde::{Deserialize, Serialize};

/// Numeric precision of the encoder that produced a facet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Precision { F32, Bf16, F16, Q8, Q4 }

/// Identity of the frozen encoder behind a facet. Two facets are comparable
/// only if their `EncoderId`s are equal.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EncoderId {
    pub model: String,
    pub layer: u16,
    pub precision: Precision,
    pub version: u32,
}

/// A vector produced by a known encoder.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Facet {
    pub enc: EncoderId,
    pub v: Vec<f32>,
}

/// Per-sample affect (§2): relative to running baselines, bounded.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct Affect {
    /// Signed, in [-1, 1].
    pub valence: f32,
    /// >= 0, nominally in [0, 1].
    pub arousal: f32,
    /// In [0, 1].
    pub confidence: f32,
}

impl Affect {
    fn as_vec(&self) -> [f32; 3] { [self.valence, self.arousal, self.confidence] }
}

/// Logical clock value (one per stored sample).
pub type Sample = u64;

/// Stable handle to a stored episode. Slot reuse bumps `generation`, so a
/// stale id never aliases a newer episode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct EpisodeId { pub slot: u32, pub generation: u32 }

/// When and where an episode happened, as the environment reports it (a
/// clock reading in the caller's units, a place label). Data the caller
/// supplies; the store never reads a clock itself, and its own ordering
/// stays the logical [`Sample`] clock.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Stamp { pub time: u64, pub place: String }

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Episode {
    pub what: Facet,
    pub where_: Facet,
    pub when: Vec<f32>,
    pub feeling: Affect,
    /// What happened next; written later with [`EpisodeStore::set_outcome`].
    pub outcome: Option<Vec<f32>>,
    pub at: Sample,
    /// The environment's time and place, if it supplied them.
    pub stamp: Option<Stamp>,
    pub strength: f32,
    pub retrievals: u32,
}

/// A partial cue: any non-empty subset of facets.
#[derive(Debug, Clone, Default)]
pub struct Cue {
    pub what: Option<Facet>,
    pub where_: Option<Facet>,
    pub when: Option<Vec<f32>>,
    pub feeling: Option<Affect>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Recall {
    /// Best match, with `margin` = best − second-best similarity.
    Hit { id: EpisodeId, sim: f32, margin: f32 },
    /// Two candidates too close to tell apart. Consumers treat it as a miss.
    Ambiguous { top2: [EpisodeId; 2] },
    Miss,
}

#[derive(Debug, Clone, PartialEq)]
pub enum StoreError {
    /// A facet's encoder differs from the store's for that facet slot.
    EncoderMismatch { facet: &'static str, expected: EncoderId, got: EncoderId },
    /// A facet vector has the wrong length.
    DimMismatch { facet: &'static str, expected: usize, got: usize },
    EmptyCue,
    UnknownEpisode(EpisodeId),
    /// Persisted bytes have an unsupported format version or do not decode.
    Format(String),
}

impl std::fmt::Display for StoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { write!(f, "{self:?}") }
}
impl std::error::Error for StoreError {}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoreConfig {
    pub capacity: usize,
    pub what_enc: EncoderId,
    pub what_dim: usize,
    pub where_enc: EncoderId,
    pub where_dim: usize,
    /// Temporal-context dimension.
    pub when_dim: usize,
    /// Drift rate of the temporal context: `c ← normalize(ρ·c + (1−ρ)·noise)`
    /// with unit-norm noise. Lag-1 correlation ≈ ρ/√(ρ² + (1−ρ)²), lag-n ≈
    /// that to the n-th power: ρ = 0.6 gives ≈0.83 at lag 1 and ≈0.4 at
    /// lag 5. (ρ = 0.9 gives 0.99 / 0.97: too slow to tell neighbours apart.)
    pub when_rho: f32,
    /// Index (sparse code) width and number of active units.
    pub index_dim: usize,
    pub index_k: usize,
    /// Below this similarity (overlap fraction in [0, 1]) recall is a miss.
    pub min_sim: f32,
    /// Best − second-best similarity below this is ambiguous.
    pub min_margin: f32,
    /// Strength at or below this marks a slot dead (reusable first).
    pub dead_strength: f32,
    /// Recency time constant (in samples) for eviction.
    pub recency_tau: f32,
    pub seed: u64,
}

impl StoreConfig {
    /// Reasonable defaults for the given encoders and facet sizes.
    pub fn new(capacity: usize, what_enc: EncoderId, what_dim: usize,
               where_enc: EncoderId, where_dim: usize) -> Self {
        Self {
            capacity, what_enc, what_dim, where_enc, where_dim,
            when_dim: 32, when_rho: 0.6,
            index_dim: 1024, index_k: 32,
            min_sim: 0.2, min_margin: 0.05,
            dead_strength: 1e-3, recency_tau: 1000.0,
            seed: 0x5EED_E915,
        }
    }
}

const N_FACETS: usize = 4; // what, where, when, feeling
const FEELING_DIM: usize = 3;

/// Fixed random projections, one block per facet: `P_f` is `[index_dim × dim_f]`.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct Projection { blocks: [Vec<f32>; N_FACETS], dims: [usize; N_FACETS], index_dim: usize }

impl Projection {
    fn new(dims: [usize; N_FACETS], index_dim: usize, seed: u64) -> Self {
        let mut rng = SimpleRng::new(seed);
        let blocks = dims.map(|d| {
            let scale = 1.0 / (d.max(1) as f32).sqrt();
            (0..index_dim * d).map(|_| rng.next_normal() * scale).collect()
        });
        Self { blocks, dims, index_dim }
    }

    /// `P_f · x`, added into `out`.
    fn add_into(&self, f: usize, x: &[f32], out: &mut [f32]) {
        let d = self.dims[f];
        let p = &self.blocks[f];
        for (r, o) in out.iter_mut().enumerate() {
            let row = &p[r * d..(r + 1) * d];
            *o += row.iter().zip(x).map(|(a, b)| a * b).sum::<f32>();
        }
    }
}

/// Per-episode dense pre-activations, one per facet (`P_f · facet_f`).
/// Kept so a cue over any facet subset can be compared against the same
/// subset of each stored episode.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct Slot { episode: Episode, pre: [Vec<f32>; N_FACETS], generation: u32 }

/// Persistent episodic store. See the module docs for the invariants.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EpisodeStore {
    config: StoreConfig,
    proj: Projection,
    slots: Vec<Option<Slot>>,
    /// Generation of the next episode written to each slot.
    generations: Vec<u32>,
    clock: Sample,
    context: Vec<f32>,
    rng_state: u64,
}

/// 2: episodes carry an optional [`Stamp`].
const FORMAT_VERSION: u32 = 2;
const MAGIC: &[u8; 4] = b"EPST";

fn unit(v: &[f32]) -> Vec<f32> {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n > 1e-12 { v.iter().map(|x| x / n).collect() } else { v.to_vec() }
}

/// Indices of the `k` largest entries, sorted ascending: the kWTA code.
pub fn kwta(x: &[f32], k: usize) -> Vec<u32> {
    let mut idx: Vec<u32> = (0..x.len() as u32).collect();
    let k = k.min(x.len());
    if k == 0 { return Vec::new(); }
    idx.select_nth_unstable_by(k - 1, |&a, &b| x[b as usize].total_cmp(&x[a as usize]));
    idx.truncate(k);
    idx.sort_unstable();
    idx
}

/// |a ∩ b| for sorted index sets.
pub fn overlap(a: &[u32], b: &[u32]) -> usize {
    let (mut i, mut j, mut n) = (0, 0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => { n += 1; i += 1; j += 1; }
        }
    }
    n
}

/// The store's index code on its own: a fixed random projection `P`
/// (`[index_dim x in_dim]`, same construction as the store's facet blocks)
/// and `kWTA(P x)`, for callers that index a vector by content without an
/// [`EpisodeStore`] (no slots, no pre-activations kept).
#[derive(Debug, Clone)]
pub struct IndexProjection { proj: Projection }

impl IndexProjection {
    pub fn new(in_dim: usize, index_dim: usize, seed: u64) -> Self {
        Self { proj: Projection::new([in_dim, 0, 0, 0], index_dim, seed) }
    }
    pub fn index_dim(&self) -> usize { self.proj.index_dim }
    /// `kWTA(P x)`: the `k` strongest units, sorted. `x` must have `in_dim` entries.
    pub fn code(&self, x: &[f32], k: usize) -> Vec<u32> {
        assert_eq!(x.len(), self.proj.dims[0], "IndexProjection::code: input length");
        let mut pre = vec![0.0f32; self.proj.index_dim];
        self.proj.add_into(0, x, &mut pre);
        kwta(&pre, k)
    }
    /// `code` of the 0/1 vector that is 1 at `active` (each `< in_dim`), without
    /// materialising it. Panics on an index out of range.
    pub fn code_active(&self, active: &[usize], k: usize) -> Vec<u32> {
        let d = self.proj.dims[0];
        assert!(active.iter().all(|&j| j < d), "IndexProjection::code_active: index out of range");
        let p = &self.proj.blocks[0];
        let pre: Vec<f32> = (0..self.proj.index_dim)
            .map(|r| active.iter().map(|&j| p[r * d + j]).sum::<f32>())
            .collect();
        kwta(&pre, k)
    }
}

impl EpisodeStore {
    /// Panics on an unusable config (zero capacity or index, `index_k`
    /// outside `1..=index_dim`, `when_rho` outside `[0, 1)`).
    pub fn new(config: StoreConfig) -> Self {
        assert!(config.capacity > 0, "EpisodeStore: capacity must be > 0");
        assert!(config.index_k >= 1 && config.index_k <= config.index_dim,
            "EpisodeStore: index_k ({}) must be in 1..=index_dim ({})", config.index_k, config.index_dim);
        assert!((0.0..1.0).contains(&config.when_rho), "EpisodeStore: when_rho must be in [0, 1)");
        let dims = [config.what_dim, config.where_dim, config.when_dim, FEELING_DIM];
        let proj = Projection::new(dims, config.index_dim, config.seed);
        let mut rng = SimpleRng::new(config.seed ^ 0xC0_7E87);
        let context = unit(&(0..config.when_dim).map(|_| rng.next_normal()).collect::<Vec<_>>());
        Self {
            slots: (0..config.capacity).map(|_| None).collect(),
            generations: vec![0; config.capacity],
            clock: 0,
            context,
            rng_state: rng.next_u64(),
            proj,
            config,
        }
    }

    pub fn config(&self) -> &StoreConfig { &self.config }
    pub fn clock(&self) -> Sample { self.clock }
    pub fn len(&self) -> usize { self.slots.iter().filter(|s| s.is_some()).count() }
    pub fn is_empty(&self) -> bool { self.len() == 0 }

    /// The current temporal context (what `when` would be if stored now).
    pub fn context(&self) -> &[f32] { &self.context }

    pub fn get(&self, id: EpisodeId) -> Option<&Episode> {
        match self.slots.get(id.slot as usize)? {
            Some(s) if s.generation == id.generation => Some(&s.episode),
            _ => None,
        }
    }

    fn check(&self, facet: &'static str, f: &Facet, enc: &EncoderId, dim: usize) -> Result<(), StoreError> {
        if &f.enc != enc {
            return Err(StoreError::EncoderMismatch { facet, expected: enc.clone(), got: f.enc.clone() });
        }
        if f.v.len() != dim {
            return Err(StoreError::DimMismatch { facet, expected: dim, got: f.v.len() });
        }
        Ok(())
    }

    fn pre(&self, f: usize, x: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; self.config.index_dim];
        self.proj.add_into(f, x, &mut out);
        out
    }

    /// Advance the logical clock and drift the temporal context.
    fn advance(&mut self) {
        let mut rng = SimpleRng::new(self.rng_state);
        let rho = self.config.when_rho;
        let noise = unit(&(0..self.config.when_dim).map(|_| rng.next_normal()).collect::<Vec<_>>());
        let next: Vec<f32> = self.context.iter().zip(&noise).map(|(c, n)| rho * c + (1.0 - rho) * n).collect();
        self.context = unit(&next);
        self.rng_state = rng.next_u64();
        self.clock += 1;
    }

    /// Store one episode at the current temporal context, then advance the
    /// clock. Encoding strength is a rule consumer of affect:
    /// `1 + arousal`.
    pub fn store(&mut self, what: Facet, where_: Facet, feeling: Affect) -> Result<EpisodeId, StoreError> {
        self.store_at(what, where_, feeling, None)
    }

    /// [`store`](Self::store) with the environment's time and place.
    pub fn store_at(&mut self, what: Facet, where_: Facet, feeling: Affect, stamp: Option<Stamp>) -> Result<EpisodeId, StoreError> {
        self.check("what", &what, &self.config.what_enc, self.config.what_dim)?;
        self.check("where", &where_, &self.config.where_enc, self.config.where_dim)?;
        let when = self.context.clone();
        let pre = [
            self.pre(0, &unit(&what.v)),
            self.pre(1, &unit(&where_.v)),
            self.pre(2, &when),
            self.pre(3, &feeling.as_vec()),
        ];
        let episode = Episode {
            what, where_, when, feeling, outcome: None,
            at: self.clock,
            stamp,
            strength: 1.0 + feeling.arousal.max(0.0),
            retrievals: 0,
        };
        let slot = self.victim();
        let generation = self.generations[slot];
        self.generations[slot] = generation.wrapping_add(1);
        self.slots[slot] = Some(Slot { episode, pre, generation });
        self.advance();
        Ok(EpisodeId { slot: slot as u32, generation })
    }

    /// Slot to write: a free slot, else a dead one, else the lowest
    /// `strength × recency`. Never the write pointer.
    fn victim(&self) -> usize {
        if let Some(i) = self.slots.iter().position(|s| s.is_none()) { return i; }
        let dead = self.config.dead_strength;
        if let Some(i) = self.slots.iter().position(|s| s.as_ref().is_some_and(|s| s.episode.strength <= dead)) {
            return i;
        }
        let score = |s: &Slot| {
            let age = self.clock.saturating_sub(s.episode.at) as f32;
            s.episode.strength / (1.0 + age / self.config.recency_tau)
        };
        (0..self.slots.len())
            .min_by(|&a, &b| {
                let sa = score(self.slots[a].as_ref().unwrap());
                let sb = score(self.slots[b].as_ref().unwrap());
                sa.total_cmp(&sb)
            })
            .expect("capacity > 0")
    }

    /// Record what happened after an episode (the cross-sample write).
    pub fn set_outcome(&mut self, id: EpisodeId, outcome: Vec<f32>) -> Result<(), StoreError> {
        match self.slots.get_mut(id.slot as usize) {
            Some(Some(s)) if s.generation == id.generation => { s.episode.outcome = Some(outcome); Ok(()) }
            _ => Err(StoreError::UnknownEpisode(id)),
        }
    }

    /// Multiply every strength by `factor` (e.g. once per sleep).
    pub fn decay(&mut self, factor: f32) {
        for s in self.slots.iter_mut().flatten() { s.episode.strength *= factor; }
    }

    /// Retroactive emotional tagging (Frey & Morris synaptic tag-and-capture):
    /// for every live episode written within `window_samples` of the current
    /// logical clock (`self.clock - s.episode.at <= window_samples`), boost
    /// its arousal and strength, optionally overwrite valence, and recompute
    /// its feeling projection block (`pre[3]`). Returns the number of episodes
    /// updated.
    pub fn boost_window(
        &mut self,
        window_samples: u64,
        arousal_boost: f32,
        new_valence: Option<f32>,
    ) -> usize {
        let mut updated = 0usize;
        for s in self.slots.iter_mut().flatten() {
            if self.clock.saturating_sub(s.episode.at) <= window_samples {
                s.episode.feeling.arousal =
                    (s.episode.feeling.arousal + arousal_boost).clamp(0.0, 1.0);
                if let Some(v) = new_valence {
                    s.episode.feeling.valence = v.clamp(-1.0, 1.0);
                }
                s.episode.strength = (s.episode.strength + arousal_boost).clamp(0.0, 4.0);
                let mut fpre = vec![0.0f32; self.config.index_dim];
                self.proj.add_into(3, &s.episode.feeling.as_vec(), &mut fpre);
                s.pre[3] = fpre;
                updated += 1;
            }
        }
        updated
    }

    /// Reconsolidation / reappraisal: update a single live episode's `feeling`
    /// facet, scale its `strength` by `strength_mult`, and recompute its
    /// feeling projection block (`pre[3]`), leaving all other episodes
    /// bit-identical. Returns `UnknownEpisode` if the handle is stale or missing.
    pub fn reappraise(
        &mut self,
        id: EpisodeId,
        new_feeling: Affect,
        strength_mult: f32,
    ) -> Result<(), StoreError> {
        let mut fpre = vec![0.0f32; self.config.index_dim];
        self.proj.add_into(3, &new_feeling.as_vec(), &mut fpre);
        match self.slots.get_mut(id.slot as usize) {
            Some(Some(s)) if s.generation == id.generation => {
                s.episode.feeling = new_feeling;
                s.episode.strength = (s.episode.strength * strength_mult).clamp(0.0, 4.0);
                s.pre[3] = fpre;
                Ok(())
            }
            _ => Err(StoreError::UnknownEpisode(id)),
        }
    }

    /// Which facets a cue has, and their pre-activations.
    fn cue_parts(&self, cue: &Cue) -> Result<([bool; N_FACETS], Vec<f32>), StoreError> {
        let mut mask = [false; N_FACETS];
        let mut acc = vec![0.0f32; self.config.index_dim];
        if let Some(f) = &cue.what {
            self.check("what", f, &self.config.what_enc, self.config.what_dim)?;
            self.proj.add_into(0, &unit(&f.v), &mut acc);
            mask[0] = true;
        }
        if let Some(f) = &cue.where_ {
            self.check("where", f, &self.config.where_enc, self.config.where_dim)?;
            self.proj.add_into(1, &unit(&f.v), &mut acc);
            mask[1] = true;
        }
        if let Some(w) = &cue.when {
            if w.len() != self.config.when_dim {
                return Err(StoreError::DimMismatch { facet: "when", expected: self.config.when_dim, got: w.len() });
            }
            self.proj.add_into(2, w, &mut acc);
            mask[2] = true;
        }
        if let Some(a) = &cue.feeling {
            self.proj.add_into(3, &a.as_vec(), &mut acc);
            mask[3] = true;
        }
        if !mask.iter().any(|&m| m) { return Err(StoreError::EmptyCue); }
        Ok((mask, acc))
    }

    /// Similarity of every live episode to the cue, over the cue's facets.
    /// `exclude` skips one episode (used for "what comes next" queries).
    fn scores(&self, cue: &Cue, exclude: Option<EpisodeId>) -> Result<Vec<(EpisodeId, f32)>, StoreError> {
        let (mask, cue_pre) = self.cue_parts(cue)?;
        let k = self.config.index_k;
        let cue_code = kwta(&cue_pre, k);
        let mut buf = vec![0.0f32; self.config.index_dim];
        let mut out = Vec::new();
        for (i, s) in self.slots.iter().enumerate() {
            let Some(s) = s else { continue };
            let id = EpisodeId { slot: i as u32, generation: s.generation };
            if Some(id) == exclude { continue; }
            buf.iter_mut().for_each(|x| *x = 0.0);
            for f in 0..N_FACETS {
                if mask[f] { buf.iter_mut().zip(&s.pre[f]).for_each(|(b, p)| *b += p); }
            }
            let code = kwta(&buf, k);
            out.push((id, overlap(&cue_code, &code) as f32 / k.max(1) as f32));
        }
        Ok(out)
    }

    fn classify(&self, mut scored: Vec<(EpisodeId, f32)>) -> Recall {
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        match scored.as_slice() {
            [] => Recall::Miss,
            [(id, s)] => if *s >= self.config.min_sim { Recall::Hit { id: *id, sim: *s, margin: *s } } else { Recall::Miss },
            [(a, sa), (b, sb), ..] => {
                if *sa < self.config.min_sim { Recall::Miss }
                else if sa - sb < self.config.min_margin { Recall::Ambiguous { top2: [*a, *b] } }
                else { Recall::Hit { id: *a, sim: *sa, margin: sa - sb } }
            }
        }
    }

    /// Recall by partial cue without side effects.
    pub fn peek(&self, cue: &Cue) -> Result<Recall, StoreError> {
        Ok(self.classify(self.scores(cue, None)?))
    }

    /// Recall by partial cue. A hit counts as a retrieval and strengthens
    /// the episode slightly (reconsolidation).
    pub fn recall(&mut self, cue: &Cue) -> Result<Recall, StoreError> {
        let r = self.peek(cue)?;
        if let Recall::Hit { id, .. } = r {
            if let Some(Some(s)) = self.slots.get_mut(id.slot as usize) {
                s.episode.retrievals += 1;
                s.episode.strength = (s.episode.strength * 1.05).min(4.0);
            }
        }
        Ok(r)
    }

    /// The `n` most similar live episodes to a cue, best first, with no
    /// margin test and no side effects. For consumers that want candidates
    /// (e.g. temporal neighbours, where t−1 and t+1 tie by design).
    pub fn nearest(&self, cue: &Cue, n: usize) -> Result<Vec<(EpisodeId, f32)>, StoreError> {
        let mut scored = self.scores(cue, None)?;
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        scored.truncate(n);
        Ok(scored)
    }

    /// The `n` live episodes most similar to a cue by **dense** cosine over
    /// the cue's `what` and `where` facets (summed), best first, no side
    /// effects. The kWTA index ([`nearest`](Self::nearest)) separates
    /// patterns and keeps little graded similarity: on SmolLM2-360M sentence
    /// keys it found a reworded question's episode 13% of the time where
    /// dense cosine found it 78% (e24-episodic.md amendment 1). Encoder and
    /// size checks as for every cue; `when`/`feeling` are ignored here.
    pub fn nearest_dense(&self, cue: &Cue, n: usize) -> Result<Vec<(EpisodeId, f32)>, StoreError> {
        let what = cue.what.as_ref().map(|f| self.check("what", f, &self.config.what_enc, self.config.what_dim).map(|_| unit(&f.v))).transpose()?;
        let where_ = cue.where_.as_ref().map(|f| self.check("where", f, &self.config.where_enc, self.config.where_dim).map(|_| unit(&f.v))).transpose()?;
        if what.is_none() && where_.is_none() { return Err(StoreError::EmptyCue); }
        let cos = |a: &[f32], b: &[f32]| unit(b).iter().zip(a).map(|(x, y)| x * y).sum::<f32>();
        let mut scored: Vec<(EpisodeId, f32)> = self.slots.iter().enumerate().filter_map(|(i, s)| s.as_ref().map(|s| {
            let sim = what.as_ref().map_or(0.0, |q| cos(q, &s.episode.what.v)) + where_.as_ref().map_or(0.0, |q| cos(q, &s.episode.where_.v));
            (EpisodeId { slot: i as u32, generation: s.generation }, sim)
        })).collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        scored.truncate(n);
        Ok(scored)
    }

    /// Recall cued by a stored episode's `when`, excluding that episode:
    /// "what happened around then". Drives temporal contiguity.
    pub fn recall_near(&self, id: EpisodeId) -> Result<Recall, StoreError> {
        let when = self.get(id).ok_or(StoreError::UnknownEpisode(id))?.when.clone();
        let cue = Cue { when: Some(when), ..Default::default() };
        Ok(self.classify(self.scores(&cue, Some(id))?))
    }

    /// Serialize with a magic + format version. The `EncoderId`s are part
    /// of the config, so a reader can refuse a mismatched store.
    pub fn to_bytes(&self) -> Result<Vec<u8>, StoreError> {
        let mut out = Vec::from(&MAGIC[..]);
        out.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        out.extend(bincode::serialize(self).map_err(|e| StoreError::Format(e.to_string()))?);
        Ok(out)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, StoreError> {
        if bytes.len() < 8 || &bytes[..4] != MAGIC {
            return Err(StoreError::Format("not an episode store".into()));
        }
        let v = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        if v != FORMAT_VERSION {
            return Err(StoreError::Format(format!("unsupported format version {v}")));
        }
        bincode::deserialize(&bytes[8..]).map_err(|e| StoreError::Format(e.to_string()))
    }

    /// Load a store that must use the given encoders. On a mismatch or an
    /// unreadable file, the file is moved aside to `<path>.rejected` (never
    /// overwritten) and the error is returned.
    pub fn load_expecting(path: &std::path::Path, what_enc: &EncoderId, where_enc: &EncoderId)
        -> Result<Self, StoreError>
    {
        let bytes = std::fs::read(path).map_err(|e| StoreError::Format(e.to_string()))?;
        let result = Self::from_bytes(&bytes).and_then(|s| {
            if &s.config.what_enc != what_enc {
                Err(StoreError::EncoderMismatch { facet: "what", expected: what_enc.clone(), got: s.config.what_enc.clone() })
            } else if &s.config.where_enc != where_enc {
                Err(StoreError::EncoderMismatch { facet: "where", expected: where_enc.clone(), got: s.config.where_enc.clone() })
            } else {
                Ok(s)
            }
        });
        if result.is_err() {
            let mut aside = path.as_os_str().to_owned();
            aside.push(".rejected");
            let _ = std::fs::rename(path, &aside);
        }
        result
    }

    /// Write atomically: temp file in the same directory, then rename.
    pub fn save(&self, path: &std::path::Path) -> Result<(), StoreError> {
        let bytes = self.to_bytes()?;
        let mut tmp = path.as_os_str().to_owned();
        tmp.push(".tmp");
        std::fs::write(&tmp, &bytes).map_err(|e| StoreError::Format(e.to_string()))?;
        std::fs::rename(&tmp, path).map_err(|e| StoreError::Format(e.to_string()))
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn nearest_dense_ranks_by_graded_similarity() {
        let enc = EncoderId { model: "t".into(), layer: 0, precision: Precision::F32, version: 1 };
        let mut st = EpisodeStore::new(StoreConfig::new(8, enc.clone(), 4, enc.clone(), 1));
        let f = |v: Vec<f32>| Facet { enc: enc.clone(), v };
        // A shared component dominates every key (as in sentence embeddings).
        let ids: Vec<EpisodeId> = [[10.0, 1.0, 0.0, 0.0], [10.0, 0.0, 1.0, 0.0], [10.0, 0.0, 0.0, 1.0]].iter()
            .map(|v| st.store(f(v.to_vec()), f(vec![1.0]), Affect::default()).unwrap()).collect();
        for (k, id) in ids.iter().enumerate() {
            let mut q = vec![10.0, 0.0, 0.0, 0.0];
            q[1 + k] = 0.8;
            let r = st.nearest_dense(&Cue { what: Some(f(q)), ..Default::default() }, 3).unwrap();
            assert_eq!(r[0].0, *id);
            assert!(r[0].1 > r[1].1);
        }
        let bad = EncoderId { version: 2, ..enc.clone() };
        assert!(matches!(st.nearest_dense(&Cue { what: Some(Facet { enc: bad, v: vec![0.0; 4] }), ..Default::default() }, 1), Err(StoreError::EncoderMismatch { .. })));
        assert!(matches!(st.nearest_dense(&Cue::default(), 1), Err(StoreError::EmptyCue)));
    }

    use super::*;

    fn enc(model: &str) -> EncoderId {
        EncoderId { model: model.into(), layer: 12, precision: Precision::Bf16, version: 1 }
    }

    fn rand_vec(rng: &mut SimpleRng, d: usize) -> Vec<f32> { (0..d).map(|_| rng.next_normal()).collect() }

    fn store_with(capacity: usize) -> EpisodeStore {
        EpisodeStore::new(StoreConfig::new(capacity, enc("what"), 64, enc("where"), 16))
    }

    /// Store `n` random episodes; return their ids and the raw facets.
    fn fill(st: &mut EpisodeStore, n: usize, seed: u64) -> Vec<(EpisodeId, Facet, Facet, Affect)> {
        let mut rng = SimpleRng::new(seed);
        (0..n).map(|_| {
            let what = Facet { enc: enc("what"), v: rand_vec(&mut rng, 64) };
            let where_ = Facet { enc: enc("where"), v: rand_vec(&mut rng, 16) };
            let feeling = Affect { valence: rng.next_f32() * 2.0 - 1.0, arousal: rng.next_f32(), confidence: rng.next_f32() };
            let id = st.store(what.clone(), where_.clone(), feeling).unwrap();
            (id, what, where_, feeling)
        }).collect()
    }

    fn hits(st: &EpisodeStore, eps: &[(EpisodeId, Facet, Facet, Affect)], cue: impl Fn(&(EpisodeId, Facet, Facet, Affect)) -> Cue) -> usize {
        eps.iter().filter(|e| matches!(st.peek(&cue(e)).unwrap(), Recall::Hit { id, .. } if id == e.0)).count()
    }

    /// §7.1 single-facet recall: `where_` alone, and `feeling` alone among
    /// distinct feelings, retrieve the episode.
    #[test]
    fn single_facet_recall() {
        let mut st = store_with(256);
        let eps = fill(&mut st, 200, 1);
        let h = hits(&st, &eps, |e| Cue { where_: Some(e.2.clone()), ..Default::default() });
        assert!(h >= 190, "where_-only recall {h}/200");

        let mut st = store_with(16);
        let eps = fill(&mut st, 8, 2);
        let h = hits(&st, &eps, |e| Cue { feeling: Some(e.3), ..Default::default() });
        assert!(h >= 6, "feeling-only recall {h}/8");
    }

    /// §7.4 pattern separation: near-duplicate `what`, same `where_`,
    /// stored at different times. The full cue of each returns that one.
    #[test]
    fn near_duplicates_stay_distinct() {
        let mut st = store_with(64);
        fill(&mut st, 20, 3);
        let mut rng = SimpleRng::new(4);
        let base = rand_vec(&mut rng, 64);
        let near: Vec<f32> = base.iter().map(|x| x + 0.05 * rng.next_normal()).collect();
        let place = Facet { enc: enc("where"), v: rand_vec(&mut rng, 16) };
        let feel = Affect { valence: 0.2, arousal: 0.5, confidence: 0.5 };
        let a = st.store(Facet { enc: enc("what"), v: base.clone() }, place.clone(), feel).unwrap();
        fill(&mut st, 10, 5); // time passes between the two
        let b = st.store(Facet { enc: enc("what"), v: near.clone() }, place.clone(), feel).unwrap();
        for (id, v) in [(a, base), (b, near)] {
            let when = st.get(id).unwrap().when.clone();
            let cue = Cue { what: Some(Facet { enc: enc("what"), v }), where_: Some(place.clone()), when: Some(when), feeling: Some(feel) };
            match st.peek(&cue).unwrap() {
                Recall::Hit { id: got, margin, .. } => {
                    assert_eq!(got, id);
                    assert!(margin > st.config().min_margin);
                }
                other => panic!("expected a hit for {id:?}, got {other:?}"),
            }
        }
    }

    /// §7.5 encoding specificity: a noisy `what` cue is recalled more often
    /// when the matching `where_` is present.
    #[test]
    fn matching_context_improves_recall() {
        let mut st = store_with(256);
        let eps = fill(&mut st, 200, 6);
        let mut rng = SimpleRng::new(7);
        let noisy: Vec<Vec<f32>> = eps.iter()
            .map(|e| e.1.v.iter().map(|x| x + 1.2 * rng.next_normal()).collect()).collect();
        let without = eps.iter().zip(&noisy).filter(|(e, v)| {
            let cue = Cue { what: Some(Facet { enc: enc("what"), v: (*v).clone() }), ..Default::default() };
            matches!(st.peek(&cue).unwrap(), Recall::Hit { id, .. } if id == e.0)
        }).count();
        let with = eps.iter().zip(&noisy).filter(|(e, v)| {
            let cue = Cue { what: Some(Facet { enc: enc("what"), v: (*v).clone() }), where_: Some(e.2.clone()), ..Default::default() };
            matches!(st.peek(&cue).unwrap(), Recall::Hit { id, .. } if id == e.0)
        }).count();
        assert!(with > without + 10, "with where_ {with}/200, without {without}/200");
    }

    /// §7.2 temporal contiguity: cueing with an episode's `when`, the t±1
    /// neighbours rank above the t±5 ones.
    #[test]
    fn temporal_neighbours_rank_above_distant_ones() {
        let mut st = store_with(128);
        let eps = fill(&mut st, 100, 8);
        let sim_at = |ranked: &[(EpisodeId, f32)], id: EpisodeId| ranked.iter().find(|r| r.0 == id).map_or(0.0, |r| r.1);
        let (mut near, mut far) = (0.0f32, 0.0f32);
        for t in 10..90 {
            let cue = Cue { when: Some(st.get(eps[t].0).unwrap().when.clone()), ..Default::default() };
            let ranked = st.nearest(&cue, 100).unwrap();
            near += sim_at(&ranked, eps[t - 1].0) + sim_at(&ranked, eps[t + 1].0);
            far += sim_at(&ranked, eps[t - 5].0) + sim_at(&ranked, eps[t + 5].0);
        }
        assert!(near > far * 1.3, "near {near:.1} vs far {far:.1}");
    }

    #[test]
    fn mismatched_encoder_is_refused() {
        let mut st = store_with(8);
        let what = Facet { enc: enc("other-model"), v: vec![0.0; 64] };
        let where_ = Facet { enc: enc("where"), v: vec![0.0; 16] };
        assert!(matches!(st.store(what.clone(), where_.clone(), Affect::default()),
            Err(StoreError::EncoderMismatch { facet: "what", .. })));
        assert!(matches!(st.peek(&Cue { what: Some(what), ..Default::default() }),
            Err(StoreError::EncoderMismatch { .. })));
        assert!(matches!(st.peek(&Cue::default()), Err(StoreError::EmptyCue)));
    }

    /// Eviction: dead slots first, then lowest strength × recency; stale
    /// ids never alias the new occupant.
    #[test]
    fn eviction_order_and_stale_ids() {
        let mut st = store_with(4);
        let eps = fill(&mut st, 4, 9);
        // Kill one episode; the next store must reuse its slot.
        let victim = eps[2].0;
        st.slots[victim.slot as usize].as_mut().unwrap().episode.strength = 0.0;
        let new = fill(&mut st, 1, 10)[0].0;
        assert_eq!(new.slot, victim.slot);
        assert!(st.get(victim).is_none(), "stale id must not see the new episode");
        assert!(st.get(new).is_some());
        // No dead slots: the weakest-and-oldest goes.
        for (i, s) in st.slots.iter_mut().enumerate() {
            s.as_mut().unwrap().episode.strength = if i == 0 { 0.5 } else { 2.0 };
        }
        let newer = fill(&mut st, 1, 11)[0].0;
        assert_eq!(newer.slot, 0);
    }

    #[test]
    fn persistence_round_trip_and_rejection() {
        let mut st = store_with(32);
        let eps = fill(&mut st, 20, 12);
        let dir = std::env::temp_dir().join(format!("episode_store_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("store.bin");
        st.save(&path).unwrap();
        let back = EpisodeStore::load_expecting(&path, &enc("what"), &enc("where")).unwrap();
        assert_eq!(back.clock(), st.clock());
        for e in &eps {
            let cue = Cue { where_: Some(e.2.clone()), ..Default::default() };
            assert_eq!(back.peek(&cue).unwrap(), st.peek(&cue).unwrap());
        }
        // Wrong encoder: refused and moved aside, never overwritten.
        let err = EpisodeStore::load_expecting(&path, &enc("smollm3-v2"), &enc("where"));
        assert!(matches!(err, Err(StoreError::EncoderMismatch { .. })));
        assert!(!path.exists());
        assert!(dir.join("store.bin.rejected").exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Stamps are kept and persisted; a store written in format 1 (before
    /// stamps) is refused rather than misread.
    #[test]
    fn stamps_persist_and_old_format_is_refused() {
        let mut st = store_with(8);
        let mut rng = SimpleRng::new(14);
        let stamp = Stamp { time: 1_760_000_000, place: "kitchen".into() };
        let id = st.store_at(Facet { enc: enc("what"), v: rand_vec(&mut rng, 64) }, Facet { enc: enc("where"), v: rand_vec(&mut rng, 16) },
                             Affect::default(), Some(stamp.clone())).unwrap();
        let plain = st.store(Facet { enc: enc("what"), v: rand_vec(&mut rng, 64) }, Facet { enc: enc("where"), v: rand_vec(&mut rng, 16) },
                             Affect::default()).unwrap();
        let mut bytes = st.to_bytes().unwrap();
        let back = EpisodeStore::from_bytes(&bytes).unwrap();
        assert_eq!(back.get(id).unwrap().stamp.as_ref(), Some(&stamp));
        assert_eq!(back.get(plain).unwrap().stamp, None);
        bytes[4..8].copy_from_slice(&1u32.to_le_bytes());
        assert!(matches!(EpisodeStore::from_bytes(&bytes), Err(StoreError::Format(_))));
    }

    /// Affect is consumed: arousal sets encoding strength (§2 rule consumer).
    #[test]
    fn arousal_sets_encoding_strength() {
        let mut st = store_with(4);
        let mut rng = SimpleRng::new(13);
        let mut put = |a: f32| {
            let id = st.store(Facet { enc: enc("what"), v: rand_vec(&mut rng, 64) },
                              Facet { enc: enc("where"), v: rand_vec(&mut rng, 16) },
                              Affect { valence: 0.0, arousal: a, confidence: 0.5 }).unwrap();
            st.get(id).unwrap().strength
        };
        assert!(put(0.9) > put(0.0));
    }

    #[test]
    fn retroactive_boost_protects_preceding_episodes() {
        let mut st = store_with(4);
        let mut rng = SimpleRng::new(15);
        let put = |s: &mut EpisodeStore, r: &mut SimpleRng, a: f32, v: f32| {
            s.store(
                Facet { enc: enc("what"), v: rand_vec(r, 64) },
                Facet { enc: enc("where"), v: rand_vec(r, 16) },
                Affect { valence: v, arousal: a, confidence: 0.5 },
            ).unwrap()
        };
        let early = put(&mut st, &mut rng, 0.0, 0.0); // at=0 (outside window=2 after clock=3)
        let prev1 = put(&mut st, &mut rng, 0.0, 0.0); // at=1 (inside window)
        let prev2 = put(&mut st, &mut rng, 0.0, 0.0); // at=2 (inside window), clock is now 3
        let boosted = st.boost_window(2, 0.9, Some(-0.9));
        assert_eq!(boosted, 2);
        assert!((st.get(early).unwrap().feeling.arousal - 0.0).abs() < 1e-6);
        assert!((st.get(prev1).unwrap().feeling.arousal - 0.9).abs() < 1e-6);
        assert!((st.get(prev1).unwrap().feeling.valence - (-0.9)).abs() < 1e-6);
        assert!(st.get(prev2).unwrap().strength > 1.8);
        // Flood with 2 neutral episodes so the store must evict 1 (early should go, prev1/prev2 survive)
        let _d1 = put(&mut st, &mut rng, 0.0, 0.0);
        let _d2 = put(&mut st, &mut rng, 0.0, 0.0);
        assert!(st.get(early).is_none(), "unboosted old episode should be evicted first");
        assert!(st.get(prev1).is_some(), "retroactively boosted episode must survive");
        assert!(st.get(prev2).is_some(), "retroactively boosted episode must survive");
    }

    #[test]
    fn reappraise_updates_only_target_episode() {
        let mut st = store_with(8);
        let mut rng = SimpleRng::new(16);
        let painful = Affect { valence: -0.9, arousal: 0.95, confidence: 0.8 };
        let relieved = Affect { valence: 0.7, arousal: 0.4, confidence: 0.9 };
        let a = st.store(
            Facet { enc: enc("what"), v: rand_vec(&mut rng, 64) },
            Facet { enc: enc("where"), v: rand_vec(&mut rng, 16) },
            painful,
        ).unwrap();
        let b = st.store(
            Facet { enc: enc("what"), v: rand_vec(&mut rng, 64) },
            Facet { enc: enc("where"), v: rand_vec(&mut rng, 16) },
            painful,
        ).unwrap();
        let b_before = st.get(b).unwrap().clone();
        let b_pre_before = st.slots[b.slot as usize].as_ref().unwrap().pre.clone();
        st.reappraise(a, relieved, 0.8).unwrap();
        assert_eq!(st.get(a).unwrap().feeling, relieved);
        assert_eq!(st.get(b).unwrap(), &b_before);
        assert_eq!(st.slots[b.slot as usize].as_ref().unwrap().pre, b_pre_before);
        // Cueing with relieved feeling now retrieves `a`, not `b`
        match st.peek(&Cue { feeling: Some(relieved), ..Default::default() }).unwrap() {
            Recall::Hit { id, .. } => assert_eq!(id, a),
            other => panic!("expected Hit(a) after reappraisal, got {other:?}"),
        }
        // Stale/unknown handle returns UnknownEpisode
        let stale = EpisodeId { slot: a.slot, generation: a.generation + 99 };
        assert_eq!(st.reappraise(stale, relieved, 1.0), Err(StoreError::UnknownEpisode(stale)));
    }

    #[test]
    fn index_projection_codes_agree_and_are_fixed() {
        let p = IndexProjection::new(40, 256, 3);
        let mut x = vec![0.0f32; 40];
        for j in [2, 9, 31] { x[j] = 1.0; }
        let c = p.code(&x, 8);
        assert_eq!(c.len(), 8);
        assert!(c.windows(2).all(|w| w[0] < w[1]) && c.iter().all(|&u| (u as usize) < p.index_dim()));
        assert_eq!(c, p.code_active(&[2, 9, 31], 8));
        assert_eq!(c, IndexProjection::new(40, 256, 3).code(&x, 8));
        assert_ne!(c, IndexProjection::new(40, 256, 4).code(&x, 8));
    }
}
