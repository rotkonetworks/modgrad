//! Generator → buffer → trainer loop for weighted-MLE training.
//!
//! The system half of Song, Zhang, Tajwar et al., "Training Foundation Models
//! with a Single Algorithm", arXiv:2610.40564 (§4, App. D.6). The math half is
//! [`crate::weighted_mle`], [`crate::rl_weights`] and [`crate::mixture`].
//!
//! ## What the paper does
//!
//! - **Generators** run asynchronously. Each one repeatedly loads the most
//!   recently published weights, generates a batch (e.g. `N` completions per
//!   prompt), scores it with a reward, turns rewards into weights (MaxRL etc.)
//!   and appends the batch to a shared buffer.
//! - **The buffer** holds the static sources (pretraining / replay data) and
//!   the newest completed round from each generator, kept even when that
//!   round's policy is older than the publish interval.
//! - **The trainer** samples each update from the buffer according to the
//!   mixture, takes one optimisation step and publishes its weights every `k`
//!   updates. Generators pick the new weights up between batches.
//! - A generated round may be used by more than one update until it is
//!   replaced (App. D.6); [`Consumption::Reuse`] is that behaviour.
//!
//! The paper does not report the staleness of the data it consumed and says it
//! should have. This loop records it on every generated item and aggregates it
//! ([`StalenessStats`]). The optional maximum staleness (drop items older than
//! a bound, as in AReaL and StaleFlow) is not in the paper; `None` gives the
//! paper's behaviour.
//!
//! ## Versions and staleness (exactly as implemented)
//!
//! - A *version* counts publishes. The initial weights are version 0, published
//!   when the loop starts. After update `t` (0-based) the trainer publishes iff
//!   `(t + 1) % publish_every == 0`, so before update `t` the published version
//!   is `⌊t / k⌋` and after `U` updates it is `⌊U / k⌋`.
//! - The trainer's *current version* is the latest published version (not the
//!   update count).
//! - A round carries the version of the weights its generator loaded.
//!   `staleness = current version − round version`, evaluated when the item is
//!   drawn into a batch and stored on the item ([`ItemMeta::staleness`]).
//! - With `max_staleness = Some(m)`, a round with staleness `> m` is dropped
//!   (a) on arrival, if it is already too old, and (b) at the start of each
//!   update, if it aged past `m` while waiting. Both are counted separately,
//!   in rounds and in items never drawn ([`BufferCounters`]). Every consumed
//!   item therefore has `staleness ≤ m`.
//! - A round replaced by a newer round from the same generator is counted as
//!   *superseded* (its never-drawn items too); that is the other way generated
//!   data is lost.
//!
//! ## Modes
//!
//! [`Mode::Sync`] runs every generator inline before each update, in index
//! order, each with its own RNG, then performs the same trainer update as
//! async mode. It is deterministic: the same seeds reproduce a run bit for bit.
//! It is the reference distribution for [`Mode::Async`], which runs one
//! `std::thread` per generator (scoped, all joined before [`run`] returns)
//! with the trainer on the calling thread. On targets without OS threads only
//! sync mode works.
//!
//! Task-neutral: a generator is any [`Generator`]; what it generates and how it
//! scores is the caller's.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::Duration;

use crate::mixture::{MixtureSampler, Schedule, Source};
use crate::rl_weights::{RlObjective, completion_seqs, rl_weights};
use crate::weighted_mle::WeightedSeq;

// ─── RNG ────────────────────────────────────────────────────────────────────

/// The one RNG operation the loop needs. Every RNG is owned by the caller and
/// passed in explicitly; there is no global state.
pub trait NextU64 {
    fn next_u64(&mut self) -> u64;
}

/// SplitMix64 (Steele, Lea, Flood 2014): a small seedable PRNG.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SplitMix64(pub u64);

impl NextU64 for SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

impl SplitMix64 {
    /// Uniform in `[0, 1)` with 53 bits.
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Uniform index in `[0, n)` (Lemire multiply-shift; `n > 0`).
fn below<R: NextU64 + ?Sized>(rng: &mut R, n: usize) -> usize {
    ((rng.next_u64() as u128 * n as u128) >> 64) as usize
}

// ─── Weight store ───────────────────────────────────────────────────────────

/// Versioned weight snapshots: the trainer publishes, generators read the
/// latest. A publish swaps an `Arc` under a mutex; the clone of `W` happens
/// outside the lock, so readers wait at most for a pointer swap.
pub struct WeightStore<W> {
    latest: Mutex<(u64, Arc<W>)>,
    version: AtomicU64,
}

impl<W> WeightStore<W> {
    /// Store holding `initial` as version 0.
    pub fn new(initial: W) -> Self {
        Self { latest: Mutex::new((0, Arc::new(initial))), version: AtomicU64::new(0) }
    }

    /// Publish `weights` as the next version; returns that version.
    pub fn publish(&self, weights: W) -> u64 {
        self.publish_arc(Arc::new(weights))
    }

    /// [`WeightStore::publish`] for an existing `Arc`.
    pub fn publish_arc(&self, weights: Arc<W>) -> u64 {
        let mut g = self.latest.lock().unwrap_or_else(PoisonError::into_inner);
        let v = g.0 + 1;
        *g = (v, weights);
        self.version.store(v, Ordering::Release);
        v
    }

    /// Latest version and its weights.
    pub fn latest(&self) -> (u64, Arc<W>) {
        let g = self.latest.lock().unwrap_or_else(PoisonError::into_inner);
        (g.0, Arc::clone(&g.1))
    }

    /// Latest version number (lock-free).
    pub fn version(&self) -> u64 {
        self.version.load(Ordering::Acquire)
    }
}

// ─── Generator ──────────────────────────────────────────────────────────────

/// Error a generator may return; it stops the loop like a panic does.
pub type GeneratorError = Box<dyn std::error::Error + Send + Sync>;

/// What one call of [`Generator::generate`] produces: weighted sequences and,
/// for logging, the per-prompt pass rate `p̂`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GeneratedBatch {
    pub seqs: Vec<WeightedSeq>,
    /// One entry per prompt: the mean reward of its completions (`p̂` for
    /// binary rewards).
    pub pass_rates: Vec<f32>,
}

impl GeneratedBatch {
    /// Score one prompt's completions: weights from `objective`
    /// ([`crate::rl_weights::rl_weights`]), sequences from
    /// [`crate::rl_weights::completion_seqs`], pass rate = mean reward.
    pub fn push_prompt(
        &mut self,
        prompt: &[u32],
        completions: &[Vec<u32>],
        rewards: &[f32],
        objective: RlObjective,
    ) -> Result<(), GeneratorError> {
        let w = rl_weights(objective, rewards)?;
        self.seqs.extend(completion_seqs(prompt, completions, &w)?);
        let p = if rewards.is_empty() { 0.0 } else { rewards.iter().sum::<f32>() / rewards.len() as f32 };
        self.pass_rates.push(p);
        Ok(())
    }
}

/// A source of generated training data. `generate` gets a snapshot of the
/// latest published weights and its version, and the generator's own RNG.
pub trait Generator<W, R> {
    fn generate(&mut self, weights: Arc<W>, version: u64, rng: &mut R) -> Result<GeneratedBatch, GeneratorError>;
}

impl<W, R, F> Generator<W, R> for F
where
    F: FnMut(Arc<W>, u64, &mut R) -> Result<GeneratedBatch, GeneratorError>,
{
    fn generate(&mut self, weights: Arc<W>, version: u64, rng: &mut R) -> Result<GeneratedBatch, GeneratorError> {
        self(weights, version, rng)
    }
}

/// One generator call with its metadata, stamped by the loop (a generator
/// cannot misreport its version or id).
#[derive(Clone, Debug, PartialEq)]
pub struct Round {
    pub generator: usize,
    /// Per-generator round counter, from 0.
    pub index: u64,
    /// Version of the weights the round was generated with.
    pub version: u64,
    pub seqs: Vec<WeightedSeq>,
    pub pass_rates: Vec<f32>,
}

impl Round {
    /// Mean of the per-prompt pass rates, `None` if there are none.
    pub fn mean_pass_rate(&self) -> Option<f64> {
        if self.pass_rates.is_empty() {
            None
        } else {
            Some(self.pass_rates.iter().map(|&p| p as f64).sum::<f64>() / self.pass_rates.len() as f64)
        }
    }
}

// ─── Round buffer ───────────────────────────────────────────────────────────

/// How a generated round is consumed by updates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Consumption {
    /// A round stays drawable by every update until a newer round from the
    /// same generator replaces it (or it exceeds the maximum staleness). This
    /// is what the paper does: reuse is allowed (arXiv:2610.40564, App. D.6).
    Reuse,
    /// A round feeds at most one update and is retired after it. Items of a
    /// retired round that the update did not draw are counted as
    /// [`BufferCounters::retired_unused_items`].
    Once,
}

/// Where generated data went.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BufferCounters {
    pub rounds_received: u64,
    pub items_received: u64,
    /// Rounds dropped on arrival because their staleness exceeded the maximum.
    pub stale_on_arrival_rounds: u64,
    pub stale_on_arrival_items: u64,
    /// Rounds dropped while buffered because they aged past the maximum;
    /// items counts the ones never drawn.
    pub stale_in_buffer_rounds: u64,
    pub stale_in_buffer_unused_items: u64,
    /// Rounds replaced by a newer round from the same generator before any
    /// update used them; items counts the never-drawn items of every replaced
    /// round.
    pub superseded_unused_rounds: u64,
    pub superseded_unused_items: u64,
    /// [`Consumption::Once`]: never-drawn items of rounds retired after use.
    pub retired_unused_items: u64,
}

impl BufferCounters {
    /// Rounds dropped for staleness, at arrival or in the buffer.
    pub fn stale_rounds(&self) -> u64 {
        self.stale_on_arrival_rounds + self.stale_in_buffer_rounds
    }
    /// Items dropped for staleness without ever being drawn.
    pub fn stale_items(&self) -> u64 {
        self.stale_on_arrival_items + self.stale_in_buffer_unused_items
    }
}

/// Metadata of one drawn generated item.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ItemMeta {
    pub generator: usize,
    pub round: u64,
    pub version: u64,
    /// Current version at draw time minus `version`.
    pub staleness: u64,
    pub round_pass_rate: Option<f64>,
}

struct Slot {
    round: Round,
    draws: Vec<u32>,
    used: bool,
}

impl Slot {
    fn unused_items(&self) -> u64 {
        self.draws.iter().filter(|&&d| d == 0).count() as u64
    }
}

/// The newest round from each generator.
///
/// One update is `begin_batch` → `draw`* → `end_batch`. `begin_batch` drops
/// rounds past the maximum staleness and fixes the pool of drawable items for
/// the update; `draw` samples the pool without replacement, reshuffling when
/// it runs out.
pub struct RoundBuffer {
    slots: Vec<Option<Slot>>,
    consumption: Consumption,
    max_staleness: Option<u64>,
    counters: BufferCounters,
    current_version: u64,
    pool: Vec<(u32, u32)>,
    cursor: usize,
    in_batch: bool,
    log: Vec<ItemMeta>,
}

impl RoundBuffer {
    pub fn new(num_generators: usize, consumption: Consumption, max_staleness: Option<u64>) -> Self {
        Self {
            slots: (0..num_generators).map(|_| None).collect(),
            consumption,
            max_staleness,
            counters: BufferCounters::default(),
            current_version: 0,
            pool: Vec::new(),
            cursor: 0,
            in_batch: false,
            log: Vec::new(),
        }
    }

    pub fn counters(&self) -> &BufferCounters {
        &self.counters
    }

    fn too_stale(&self, version: u64, current: u64) -> bool {
        self.max_staleness.is_some_and(|m| current.saturating_sub(version) > m)
    }

    /// Insert `round`, replacing the generator's previous round. `current` is
    /// the trainer's current version; a round already past the maximum
    /// staleness is dropped and counted. Returns whether it was kept.
    pub fn insert(&mut self, round: Round, current: u64) -> bool {
        let g = round.generator;
        assert!(g < self.slots.len(), "generator {g} out of range");
        self.counters.rounds_received += 1;
        self.counters.items_received += round.seqs.len() as u64;
        if self.too_stale(round.version, current) {
            self.counters.stale_on_arrival_rounds += 1;
            self.counters.stale_on_arrival_items += round.seqs.len() as u64;
            return false;
        }
        let draws = vec![0; round.seqs.len()];
        if let Some(old) = self.slots[g].replace(Slot { round, draws, used: false }) {
            if !old.used {
                self.counters.superseded_unused_rounds += 1;
            }
            self.counters.superseded_unused_items += old.unused_items();
        }
        true
    }

    /// Drop rounds whose staleness at `current` exceeds the maximum.
    pub fn evict_stale(&mut self, current: u64) {
        for i in 0..self.slots.len() {
            let stale = self.slots[i].as_ref().is_some_and(|s| self.too_stale(s.round.version, current));
            if stale {
                let s = self.slots[i].take().unwrap();
                self.counters.stale_in_buffer_rounds += 1;
                self.counters.stale_in_buffer_unused_items += s.unused_items();
            }
        }
    }

    fn eligible(&self, s: &Slot) -> bool {
        !s.round.seqs.is_empty() && (self.consumption == Consumption::Reuse || !s.used)
    }

    /// Items an update could draw from right now (before eviction).
    pub fn eligible_items(&self) -> usize {
        self.slots.iter().flatten().filter(|s| self.eligible(s)).map(|s| s.round.seqs.len()).sum()
    }

    /// Start an update at trainer version `current`: evict stale rounds and
    /// fix the drawable pool.
    pub fn begin_batch(&mut self, current: u64) {
        self.evict_stale(current);
        self.current_version = current;
        self.pool.clear();
        for (i, s) in self.slots.iter().enumerate() {
            if let Some(s) = s.as_ref().filter(|s| self.eligible(s)) {
                self.pool.extend((0..s.round.seqs.len() as u32).map(|j| (i as u32, j)));
            }
        }
        self.cursor = 0;
        self.in_batch = true;
        self.log.clear();
    }

    /// Mean loss-bearing tokens per item of the current pool.
    pub fn mean_loss_tokens(&self) -> Option<f64> {
        if self.pool.is_empty() {
            return None;
        }
        let t: usize = self
            .pool
            .iter()
            .map(|&(i, j)| self.slots[i as usize].as_ref().unwrap().round.seqs[j as usize].num_loss_tokens())
            .sum();
        Some(t as f64 / self.pool.len() as f64)
    }

    /// Draw one item from the pool (without replacement until the pool is
    /// exhausted, then a fresh pass). `None` if the pool is empty.
    pub fn draw<R: NextU64 + ?Sized>(&mut self, rng: &mut R) -> Option<(WeightedSeq, ItemMeta)> {
        assert!(self.in_batch, "draw outside begin_batch/end_batch");
        let n = self.pool.len();
        if n == 0 {
            return None;
        }
        if self.cursor == n {
            self.cursor = 0;
        }
        let k = self.cursor + below(rng, n - self.cursor);
        self.pool.swap(self.cursor, k);
        let (i, j) = self.pool[self.cursor];
        self.cursor += 1;
        let slot = self.slots[i as usize].as_mut().unwrap();
        slot.draws[j as usize] += 1;
        slot.used = true;
        let r = &slot.round;
        let meta = ItemMeta {
            generator: r.generator,
            round: r.index,
            version: r.version,
            staleness: self.current_version.saturating_sub(r.version),
            round_pass_rate: r.mean_pass_rate(),
        };
        self.log.push(meta);
        Some((r.seqs[j as usize].clone(), meta))
    }

    /// Metadata of the items drawn since `begin_batch`, in draw order.
    pub fn take_draw_log(&mut self) -> Vec<ItemMeta> {
        std::mem::take(&mut self.log)
    }

    /// Finish the update; under [`Consumption::Once`] retire used rounds.
    pub fn end_batch(&mut self) {
        self.in_batch = false;
        self.pool.clear();
        if self.consumption == Consumption::Once {
            for slot in self.slots.iter_mut() {
                if slot.as_ref().is_some_and(|s| s.used) {
                    let s = slot.take().unwrap();
                    self.counters.retired_unused_items += s.unused_items();
                }
            }
        }
    }
}

/// [`RoundBuffer`] as a mixture [`Source`], so [`MixtureSampler`] mixes
/// generated rounds with static sources. Call
/// [`RoundBuffer::begin_batch`] first; `mean_loss_tokens` falls back to
/// `prior_mean_tokens` when the pool is empty; `draw` panics on an empty pool.
/// Item metadata accumulates in [`RoundBuffer::take_draw_log`].
pub struct GeneratedSource<'a> {
    pub name: String,
    pub schedule: Schedule,
    pub prior_mean_tokens: f64,
    pub buffer: &'a mut RoundBuffer,
}

impl<R: NextU64> Source<R> for GeneratedSource<'_> {
    fn name(&self) -> &str {
        &self.name
    }
    fn schedule(&self) -> Schedule {
        self.schedule
    }
    fn mean_loss_tokens(&self) -> f64 {
        self.buffer.mean_loss_tokens().unwrap_or(self.prior_mean_tokens)
    }
    fn draw(&mut self, rng: &mut R) -> WeightedSeq {
        self.buffer.draw(rng).expect("GeneratedSource::draw on an empty pool").0
    }
}

// ─── Loop ───────────────────────────────────────────────────────────────────

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Generators run inline before each update, in index order.
    Sync,
    /// One thread per generator; the trainer runs on the calling thread.
    Async,
}

#[derive(Clone, Debug)]
pub struct LoopConfig {
    pub mode: Mode,
    /// Number of updates `U`.
    pub updates: u64,
    /// Publish every `k` updates (`k ≥ 1`).
    pub publish_every: u64,
    /// Loss-bearing token budget per update, `B` ([`MixtureSampler`]).
    pub tokens_per_update: f64,
    /// Mixture schedule of the generated source (index = number of static
    /// sources, i.e. last).
    pub generated_schedule: Schedule,
    /// `T̄` of generated data used when no round is drawable.
    pub generated_prior_mean_tokens: f64,
    pub consumption: Consumption,
    /// `None`: keep the newest round whatever its age (the paper).
    pub max_staleness: Option<u64>,
    /// Checked before every update; when set the loop stops cleanly.
    pub stop: Option<Arc<AtomicBool>>,
    /// How often a waiting trainer re-checks stop / failure flags.
    pub poll: Duration,
}

impl LoopConfig {
    pub fn new(mode: Mode, updates: u64, publish_every: u64, tokens_per_update: f64, generated_schedule: Schedule) -> Self {
        Self {
            mode,
            updates,
            publish_every,
            tokens_per_update,
            generated_schedule,
            generated_prior_mean_tokens: 1.0,
            consumption: Consumption::Reuse,
            max_staleness: None,
            stop: None,
            poll: Duration::from_millis(10),
        }
    }
}

/// Where a batch item came from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Origin {
    Static,
    Generated(ItemMeta),
}

#[derive(Clone, Debug, PartialEq)]
pub struct BatchItem {
    /// Mixture source index: static sources `0..S`, generated `S`.
    pub source: usize,
    pub seq: WeightedSeq,
    pub origin: Origin,
}

/// One update's data, passed to the step closure.
#[derive(Clone, Debug, PartialEq)]
pub struct Batch {
    pub update: u64,
    /// Training progress `u = t / (U − 1)`.
    pub progress: f64,
    /// Trainer's current (latest published) version.
    pub version: u64,
    pub items: Vec<BatchItem>,
}

impl Batch {
    pub fn seqs(&self) -> Vec<&WeightedSeq> {
        self.items.iter().map(|i| &i.seq).collect()
    }
    pub fn sources(&self) -> Vec<usize> {
        self.items.iter().map(|i| i.source).collect()
    }
}

/// Per-update log entry.
#[derive(Clone, Debug, PartialEq)]
pub struct UpdateRecord<M> {
    pub update: u64,
    pub version: u64,
    pub n_static: usize,
    pub n_generated: usize,
    /// Over this update's generated items.
    pub staleness_min: Option<u64>,
    pub staleness_max: Option<u64>,
    pub staleness_mean: Option<f64>,
    /// Mean of the contributing rounds' mean pass rates.
    pub mean_pass_rate: Option<f64>,
    pub metrics: M,
}

/// Staleness of consumed generated items over the run.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StalenessStats {
    /// `histogram[s]` = items consumed with staleness `s`.
    pub histogram: Vec<u64>,
    pub consumed: u64,
}

impl StalenessStats {
    fn record(&mut self, s: u64) {
        let s = s as usize;
        if self.histogram.len() <= s {
            self.histogram.resize(s + 1, 0);
        }
        self.histogram[s] += 1;
        self.consumed += 1;
    }
    pub fn mean(&self) -> Option<f64> {
        (self.consumed > 0).then(|| {
            self.histogram.iter().enumerate().map(|(s, &c)| s as f64 * c as f64).sum::<f64>() / self.consumed as f64
        })
    }
    pub fn max(&self) -> Option<u64> {
        self.histogram.iter().rposition(|&c| c > 0).map(|s| s as u64)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct LoopReport<M> {
    pub updates: u64,
    pub final_version: u64,
    pub stopped_early: bool,
    pub records: Vec<UpdateRecord<M>>,
    pub staleness: StalenessStats,
    pub buffer: BufferCounters,
    /// Rounds produced per generator.
    pub rounds_per_generator: Vec<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LoopError {
    GeneratorPanicked { generator: usize, message: String },
    GeneratorFailed { generator: usize, message: String },
    Config(String),
    /// Sync mode: the generated fraction is positive but the generators
    /// produced no drawable items for this update.
    NoGeneratedData { update: u64 },
}

impl std::fmt::Display for LoopError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for LoopError {}

struct Shared<W> {
    store: WeightStore<W>,
    buffer: Mutex<RoundBuffer>,
    arrived: Condvar,
    halt: AtomicBool,
    failure: Mutex<Option<LoopError>>,
    rounds: Vec<AtomicU64>,
}

impl<W> Shared<W> {
    fn fail(&self, e: LoopError) {
        let mut f = self.failure.lock().unwrap_or_else(PoisonError::into_inner);
        if f.is_none() {
            *f = Some(e);
        }
        drop(f);
        self.halt.store(true, Ordering::Release);
        let _g = self.buffer.lock().unwrap_or_else(PoisonError::into_inner);
        self.arrived.notify_all();
    }
    fn failure(&self) -> Option<LoopError> {
        self.failure.lock().unwrap_or_else(PoisonError::into_inner).clone()
    }
}

/// Sets the halt flag on drop, so generator threads stop even if the trainer
/// (the caller's step closure) panics.
struct HaltGuard<'a, W>(&'a Shared<W>);

impl<W> Drop for HaltGuard<'_, W> {
    fn drop(&mut self) {
        self.0.halt.store(true, Ordering::Release);
        let _g = self.0.buffer.lock().unwrap_or_else(PoisonError::into_inner);
        self.0.arrived.notify_all();
    }
}

fn panic_message(p: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = p.downcast_ref::<&str>() {
        s.to_string()
    } else if let Some(s) = p.downcast_ref::<String>() {
        s.clone()
    } else {
        "non-string panic payload".into()
    }
}

/// Run one generator call and insert the round. `Err` on panic or error.
fn generate_once<W, R>(
    g: usize,
    generator: &mut (dyn Generator<W, R> + Send + '_),
    rng: &mut R,
    shared: &Shared<W>,
) -> Result<(), LoopError> {
    let (version, weights) = shared.store.latest();
    let out = catch_unwind(AssertUnwindSafe(|| generator.generate(weights, version, rng)));
    let batch = match out {
        Ok(Ok(b)) => b,
        Ok(Err(e)) => return Err(LoopError::GeneratorFailed { generator: g, message: e.to_string() }),
        Err(p) => return Err(LoopError::GeneratorPanicked { generator: g, message: panic_message(p) }),
    };
    let index = shared.rounds[g].fetch_add(1, Ordering::AcqRel);
    let round = Round { generator: g, index, version, seqs: batch.seqs, pass_rates: batch.pass_rates };
    let mut buf = shared.buffer.lock().unwrap_or_else(PoisonError::into_inner);
    buf.insert(round, shared.store.version());
    drop(buf);
    shared.arrived.notify_all();
    Ok(())
}

/// Run the generator → buffer → trainer loop.
///
/// - `weights`: the trainer's working copy, published as version 0 at start
///   and every `publish_every` updates; holds the final weights on return.
/// - `generators[g]` uses `generator_rngs[g]`; `static_sources` and the
///   generated-item draws use `trainer_rng`.
/// - `step(&mut weights, &batch)` performs one optimisation step.
///
/// Stops after `updates` updates or when `cfg.stop` is set (checked before
/// each update); every generator thread is joined before returning. A
/// generator panic or error becomes `Err`; a panic in `step` propagates after
/// the generator threads have been stopped and joined.
pub fn run<W, R, M, F>(
    cfg: &LoopConfig,
    weights: &mut W,
    generators: &mut [Box<dyn Generator<W, R> + Send + '_>],
    generator_rngs: &mut [R],
    static_sources: &mut [&mut dyn Source<R>],
    trainer_rng: &mut R,
    mut step: F,
) -> Result<LoopReport<M>, LoopError>
where
    W: Clone + Send + Sync,
    R: NextU64 + Send,
    F: FnMut(&mut W, &Batch) -> M,
{
    if cfg.publish_every == 0 {
        return Err(LoopError::Config("publish_every must be ≥ 1".into()));
    }
    if generator_rngs.len() != generators.len() {
        return Err(LoopError::Config(format!(
            "{} generators but {} generator RNGs",
            generators.len(),
            generator_rngs.len()
        )));
    }
    if !(cfg.tokens_per_update.is_finite() && cfg.tokens_per_update >= 0.0) {
        return Err(LoopError::Config("tokens_per_update must be finite and ≥ 0".into()));
    }
    let n_gen = generators.len();
    let shared = Shared {
        store: WeightStore::new(weights.clone()),
        buffer: Mutex::new(RoundBuffer::new(n_gen, cfg.consumption, cfg.max_staleness)),
        arrived: Condvar::new(),
        halt: AtomicBool::new(false),
        failure: Mutex::new(None),
        rounds: (0..n_gen).map(|_| AtomicU64::new(0)).collect(),
    };
    let mut trainer = Trainer {
        cfg,
        sampler: MixtureSampler::new(static_sources.len() + 1, cfg.tokens_per_update),
        records: Vec::new(),
        staleness: StalenessStats::default(),
    };

    let result = match cfg.mode {
        Mode::Sync => {
            let mut fill = |s: &Shared<W>| -> Result<(), LoopError> {
                for (g, (gen_, rng)) in generators.iter_mut().zip(generator_rngs.iter_mut()).enumerate() {
                    generate_once(g, gen_.as_mut(), rng, s)?;
                }
                Ok(())
            };
            trainer.run(&shared, weights, static_sources, trainer_rng, &mut step, &mut fill)
        }
        Mode::Async => std::thread::scope(|scope| {
            let _guard = HaltGuard(&shared);
            let sh = &shared;
            for (g, (gen_, rng)) in generators.iter_mut().zip(generator_rngs.iter_mut()).enumerate() {
                scope.spawn(move || {
                    while !sh.halt.load(Ordering::Acquire) {
                        if let Err(e) = generate_once(g, gen_.as_mut(), rng, sh) {
                            sh.fail(e);
                            return;
                        }
                    }
                });
            }
            let mut fill = |_: &Shared<W>| Ok(());
            trainer.run(sh, weights, static_sources, trainer_rng, &mut step, &mut fill)
        }),
    };
    let (updates, stopped_early) = result?;
    let buffer = shared.buffer.lock().unwrap_or_else(PoisonError::into_inner).counters().clone();
    Ok(LoopReport {
        updates,
        final_version: shared.store.version(),
        stopped_early,
        records: trainer.records,
        staleness: trainer.staleness,
        buffer,
        rounds_per_generator: shared.rounds.iter().map(|r| r.load(Ordering::Acquire)).collect(),
    })
}

struct Trainer<'c, M> {
    cfg: &'c LoopConfig,
    sampler: MixtureSampler,
    records: Vec<UpdateRecord<M>>,
    staleness: StalenessStats,
}

impl<M> Trainer<'_, M> {
    /// The update loop shared by both modes; `fill` is the sync-mode inline
    /// generation (a no-op in async mode). Returns `(updates, stopped_early)`.
    fn run<W: Clone, R: NextU64, F: FnMut(&mut W, &Batch) -> M>(
        &mut self,
        shared: &Shared<W>,
        weights: &mut W,
        statics: &mut [&mut dyn Source<R>],
        rng: &mut R,
        step: &mut F,
        fill: &mut dyn FnMut(&Shared<W>) -> Result<(), LoopError>,
    ) -> Result<(u64, bool), LoopError> {
        let cfg = self.cfg;
        let n_static = statics.len();
        for t in 0..cfg.updates {
            if cfg.stop.as_ref().is_some_and(|s| s.load(Ordering::Acquire)) {
                return Ok((t, true));
            }
            if let Some(e) = shared.failure() {
                return Err(e);
            }
            fill(shared)?;
            let version = shared.store.version();
            let u = if cfg.updates > 1 { t as f64 / (cfg.updates - 1) as f64 } else { 0.0 };
            let f_gen = cfg.generated_schedule.fraction(u);

            let mut buf = shared.buffer.lock().unwrap_or_else(PoisonError::into_inner);
            buf.evict_stale(version);
            if f_gen > 0.0 {
                while buf.eligible_items() == 0 {
                    if cfg.mode == Mode::Sync {
                        return Err(LoopError::NoGeneratedData { update: t });
                    }
                    if let Some(e) = shared.failure() {
                        return Err(e);
                    }
                    if cfg.stop.as_ref().is_some_and(|s| s.load(Ordering::Acquire)) {
                        return Ok((t, true));
                    }
                    buf = shared.arrived.wait_timeout(buf, cfg.poll).unwrap_or_else(PoisonError::into_inner).0;
                    buf.evict_stale(version);
                }
            }
            buf.begin_batch(version);
            let mut fractions: Vec<f64> = statics.iter().map(|s| s.schedule().fraction(u)).collect();
            let mut means: Vec<f64> = statics.iter().map(|s| s.mean_loss_tokens()).collect();
            fractions.push(f_gen);
            means.push(buf.mean_loss_tokens().unwrap_or(cfg.generated_prior_mean_tokens));
            let counts = self.sampler.counts(&fractions, &means);
            let mut items = Vec::with_capacity(counts.iter().sum());
            for (s, src) in statics.iter_mut().enumerate() {
                for _ in 0..counts[s] {
                    items.push(BatchItem { source: s, seq: src.draw(rng), origin: Origin::Static });
                }
            }
            {
                // The generated source goes through the same `Source` adapter
                // downstream callers use with `MixtureSampler::next_batch`.
                let mut gs = GeneratedSource {
                    name: "generated".into(),
                    schedule: cfg.generated_schedule,
                    prior_mean_tokens: cfg.generated_prior_mean_tokens,
                    buffer: &mut buf,
                };
                for _ in 0..counts[n_static] {
                    let seq = Source::<R>::draw(&mut gs, rng);
                    items.push(BatchItem { source: n_static, seq, origin: Origin::Static });
                }
            }
            let log = buf.take_draw_log();
            buf.end_batch();
            drop(buf);

            let first_gen = items.len() - log.len();
            for (item, meta) in items[first_gen..].iter_mut().zip(&log) {
                item.origin = Origin::Generated(*meta);
            }
            let mut rec_rounds: Vec<(usize, u64, Option<f64>)> = Vec::new();
            for m in &log {
                self.staleness.record(m.staleness);
                if !rec_rounds.iter().any(|&(g, r, _)| g == m.generator && r == m.round) {
                    rec_rounds.push((m.generator, m.round, m.round_pass_rate));
                }
            }
            let rates: Vec<f64> = rec_rounds.iter().filter_map(|r| r.2).collect();
            let batch = Batch { update: t, progress: u, version, items };
            let metrics = step(weights, &batch);
            let n_generated = log.len();
            self.records.push(UpdateRecord {
                update: t,
                version,
                n_static: batch.items.len() - n_generated,
                n_generated,
                staleness_min: log.iter().map(|m| m.staleness).min(),
                staleness_max: log.iter().map(|m| m.staleness).max(),
                staleness_mean: (n_generated > 0)
                    .then(|| log.iter().map(|m| m.staleness as f64).sum::<f64>() / n_generated as f64),
                mean_pass_rate: (!rates.is_empty()).then(|| rates.iter().sum::<f64>() / rates.len() as f64),
                metrics,
            });
            if (t + 1) % cfg.publish_every == 0 {
                shared.store.publish(weights.clone());
            }
        }
        Ok((cfg.updates, false))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weighted_mle::{Normalization, weighted_mle_loss};
    use std::sync::mpsc;
    use std::time::Instant;

    fn with_timeout<T: Send + 'static>(secs: u64, f: impl FnOnce() -> T + Send + 'static) -> T {
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(catch_unwind(AssertUnwindSafe(f)));
        });
        match rx.recv_timeout(Duration::from_secs(secs)) {
            Ok(Ok(v)) => v,
            Ok(Err(p)) => std::panic::resume_unwind(p),
            Err(_) => panic!("test timed out after {secs}s (deadlock?)"),
        }
    }

    const V: usize = 4;
    const CORRECT: u32 = 0;
    const STATIC_TOK: u32 = 2;

    fn softmax(theta: &[f32]) -> Vec<f64> {
        let mx = theta.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
        let e: Vec<f64> = theta.iter().map(|&x| (x as f64 - mx).exp()).collect();
        let s: f64 = e.iter().sum();
        e.iter().map(|x| x / s).collect()
    }

    /// Context-free softmax policy over `V` tokens; `prompts` prompts of
    /// `n` completions each, reward 1 iff the token is `CORRECT`, MaxRL.
    struct ToyGen {
        prompts: usize,
        n: usize,
        sleep: Duration,
        seen_versions: Arc<Mutex<Vec<u64>>>,
        panic_at: Option<usize>,
        calls: usize,
    }

    impl ToyGen {
        fn new(prompts: usize, n: usize) -> Self {
            Self { prompts, n, sleep: Duration::ZERO, seen_versions: Arc::default(), panic_at: None, calls: 0 }
        }
    }

    impl Generator<Vec<f32>, SplitMix64> for ToyGen {
        fn generate(&mut self, w: Arc<Vec<f32>>, version: u64, rng: &mut SplitMix64) -> Result<GeneratedBatch, GeneratorError> {
            self.calls += 1;
            if self.panic_at == Some(self.calls) {
                panic!("toy generator exploded");
            }
            self.seen_versions.lock().unwrap().push(version);
            if !self.sleep.is_zero() {
                std::thread::sleep(self.sleep);
            }
            let p = softmax(&w);
            let mut b = GeneratedBatch::default();
            for _ in 0..self.prompts {
                let comps: Vec<Vec<u32>> = (0..self.n)
                    .map(|_| {
                        let x = rng.next_f64();
                        let mut acc = 0.0;
                        let mut y = V - 1;
                        for (k, &pk) in p.iter().enumerate() {
                            acc += pk;
                            if x < acc {
                                y = k;
                                break;
                            }
                        }
                        vec![y as u32]
                    })
                    .collect();
                let rewards: Vec<f32> = comps.iter().map(|c| if c[0] == CORRECT { 1.0 } else { 0.0 }).collect();
                b.push_prompt(&[0], &comps, &rewards, RlObjective::MaxRl)?;
            }
            Ok(b)
        }
    }

    /// Static source: `[0, STATIC_TOK]`, one loss token.
    struct StaticText(Schedule);

    impl Source<SplitMix64> for StaticText {
        fn name(&self) -> &str {
            "static"
        }
        fn schedule(&self) -> Schedule {
            self.0
        }
        fn mean_loss_tokens(&self) -> f64 {
            1.0
        }
        fn draw(&mut self, _: &mut SplitMix64) -> WeightedSeq {
            WeightedSeq::masked_prompt(vec![0, STATIC_TOK], 1).unwrap()
        }
    }

    /// One SGD step of the unified weighted-MLE loss; logits rows `[θ; θ]`,
    /// row 0 predicts token 1. Returns the loss.
    fn sgd_step(theta: &mut Vec<f32>, batch: &Batch, lr: f32) -> f32 {
        let seqs = batch.seqs();
        let rows: Vec<f32> = theta.iter().chain(theta.iter()).cloned().collect();
        let logits: Vec<&[f32]> = seqs.iter().map(|_| rows.as_slice()).collect();
        let (loss, grads) = weighted_mle_loss(&seqs, &batch.sources(), &logits, V, &Normalization::Unified).unwrap();
        for g in &grads {
            for k in 0..V {
                theta[k] -= lr * (g[k] + g[V + k]);
            }
        }
        loss
    }

    struct Setup {
        gens: Vec<Box<dyn Generator<Vec<f32>, SplitMix64> + Send>>,
        rngs: Vec<SplitMix64>,
    }

    fn toy_gens(seed: u64, n: usize) -> Setup {
        Setup {
            gens: (0..n).map(|_| Box::new(ToyGen::new(2, 8)) as Box<dyn Generator<_, _> + Send>).collect(),
            rngs: (0..n as u64).map(|g| SplitMix64(seed ^ (g + 1).wrapping_mul(0xA24B_AED4_963E_E407))).collect(),
        }
    }

    fn sync_run(seed: u64, updates: u64) -> (Vec<f32>, LoopReport<f32>) {
        let (fg, fs) = (0.75, 0.25);
        let mut cfg = LoopConfig::new(Mode::Sync, updates, 2, 32.0, Schedule::Constant { a: fg });
        cfg.consumption = Consumption::Reuse;
        let mut s = toy_gens(seed, 2);
        let mut st = StaticText(Schedule::Constant { a: fs });
        let mut statics: [&mut dyn Source<SplitMix64>; 1] = [&mut st];
        let mut theta = vec![0.0f32; V];
        let mut trng = SplitMix64(seed);
        let rep = run(&cfg, &mut theta, &mut s.gens, &mut s.rngs, &mut statics, &mut trng, |w, b| sgd_step(w, b, 0.5))
            .unwrap();
        (theta, rep)
    }

    #[test]
    fn sync_maxrl_with_static_mixture_reaches_mixture_optimum() {
        // Expected gradient (unified norm, T̄ = 1 for both sources, Σ_i A_i = N
        // when p̂ > 0): f_g(π − e_correct) + f_s(π − e_static) → stationary
        // π_correct = 0.75, π_static = 0.25, others 0.
        let cfg = LoopConfig::new(Mode::Sync, 1500, 2, 32.0, Schedule::Constant { a: 0.75 });
        let mut s = toy_gens(7, 2);
        let mut st = StaticText(Schedule::Constant { a: 0.25 });
        let mut statics: [&mut dyn Source<SplitMix64>; 1] = [&mut st];
        let mut theta = vec![0.0f32; V];
        let mut trng = SplitMix64(7);
        let mut avg = vec![0.0f64; V];
        let mut tail = 0usize;
        let rep = run(&cfg, &mut theta, &mut s.gens, &mut s.rngs, &mut statics, &mut trng, |w, b| {
            assert_eq!(b.items.len(), 32);
            let l = sgd_step(w, b, 0.5);
            if b.update >= 1000 {
                for (a, p) in avg.iter_mut().zip(softmax(w)) {
                    *a += p;
                }
                tail += 1;
            }
            l
        })
        .unwrap();
        assert_eq!(rep.updates, 1500);
        let avg: Vec<f64> = avg.iter().map(|a| a / tail as f64).collect();
        assert!((avg[CORRECT as usize] - 0.75).abs() < 0.04, "{avg:?}");
        assert!((avg[STATIC_TOK as usize] - 0.25).abs() < 0.04, "{avg:?}");
        assert!(avg[1] < 0.03 && avg[3] < 0.03, "{avg:?}");
        // Sync mode: every item is fresh.
        assert_eq!(rep.staleness.max(), Some(0));
        assert_eq!(rep.records[0].n_static, 8);
        assert_eq!(rep.records[0].n_generated, 24);
        assert!(rep.records.last().unwrap().mean_pass_rate.unwrap() > 0.6);
    }

    #[test]
    fn sync_mode_is_bit_reproducible() {
        let (a, ra) = sync_run(123, 200);
        let (b, rb) = sync_run(123, 200);
        assert_eq!(a.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), b.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
        assert_eq!(ra, rb);
        let (c, _) = sync_run(124, 200);
        assert_ne!(a, c);
    }

    #[test]
    fn sync_publish_interval_versions_step_by_k() {
        for k in [1u64, 3, 4] {
            let updates = 13;
            let cfg = LoopConfig::new(Mode::Sync, updates, k, 8.0, Schedule::Constant { a: 1.0 });
            let g = ToyGen::new(1, 4);
            let seen = Arc::clone(&g.seen_versions);
            let mut gens: Vec<Box<dyn Generator<Vec<f32>, SplitMix64> + Send>> = vec![Box::new(g)];
            let mut rngs = vec![SplitMix64(1)];
            let mut theta = vec![0.0f32; V];
            let rep = run(&cfg, &mut theta, &mut gens, &mut rngs, &mut [], &mut SplitMix64(2), |w, b| {
                assert_eq!(b.version, b.update / k);
                sgd_step(w, b, 0.1)
            })
            .unwrap();
            let seen = seen.lock().unwrap().clone();
            assert_eq!(seen, (0..updates).map(|t| t / k).collect::<Vec<_>>());
            assert_eq!(rep.final_version, updates / k);
        }
    }

    #[test]
    fn async_completes_joins_and_bounds_staleness() {
        let rep = with_timeout(20, || {
            let mut fast = ToyGen::new(1, 8);
            fast.sleep = Duration::from_millis(1);
            let mut slow = ToyGen::new(1, 8);
            slow.sleep = Duration::from_millis(40);
            let fast_seen = Arc::clone(&fast.seen_versions);
            let mut gens: Vec<Box<dyn Generator<Vec<f32>, SplitMix64> + Send>> = vec![Box::new(fast), Box::new(slow)];
            let mut rngs = vec![SplitMix64(1), SplitMix64(2)];
            let mut cfg = LoopConfig::new(Mode::Async, 150, 1, 16.0, Schedule::Constant { a: 0.75 });
            cfg.max_staleness = Some(2);
            let mut st = StaticText(Schedule::Constant { a: 0.25 });
            let mut statics: [&mut dyn Source<SplitMix64>; 1] = [&mut st];
            let mut theta = vec![0.0f32; V];
            let rep = run(&cfg, &mut theta, &mut gens, &mut rngs, &mut statics, &mut SplitMix64(3), |w, b| {
                std::thread::sleep(Duration::from_millis(1));
                for it in &b.items {
                    if let Origin::Generated(m) = it.origin {
                        assert!(m.staleness <= 2);
                        assert_eq!(m.staleness, b.version - m.version);
                    }
                }
                sgd_step(w, b, 0.1)
            })
            .unwrap();
            let seen = fast_seen.lock().unwrap().clone();
            assert!(seen.windows(2).all(|w| w[0] <= w[1]), "versions went backwards");
            assert!(*seen.last().unwrap() <= 150);
            rep
        });
        assert_eq!(rep.updates, 150);
        assert!(!rep.stopped_early);
        assert_eq!(rep.final_version, 150);
        assert!(rep.staleness.max().unwrap() <= 2);
        assert!(rep.staleness.consumed > 0);
        assert!(rep.buffer.stale_rounds() > 0, "slow generator rounds should be dropped: {:?}", rep.buffer);
        assert!(rep.buffer.stale_items() > 0);
        assert!(rep.rounds_per_generator.iter().all(|&r| r > 0));
        assert!(rep.records.iter().all(|r| r.staleness_max.is_none_or(|s| s <= 2)));
    }

    #[test]
    fn async_publish_interval_and_consume_once() {
        let rep = with_timeout(20, || {
            let mut gens: Vec<Box<dyn Generator<Vec<f32>, SplitMix64> + Send>> =
                (0..3).map(|_| Box::new(ToyGen::new(1, 4)) as Box<dyn Generator<_, _> + Send>).collect();
            let mut rngs: Vec<SplitMix64> = (0..3).map(SplitMix64).collect();
            let mut cfg = LoopConfig::new(Mode::Async, 60, 4, 8.0, Schedule::Constant { a: 1.0 });
            cfg.consumption = Consumption::Once;
            let mut theta = vec![0.0f32; V];
            run(&cfg, &mut theta, &mut gens, &mut rngs, &mut [], &mut SplitMix64(9), |w, b| {
                assert_eq!(b.version, b.update / 4);
                sgd_step(w, b, 0.1)
            })
            .unwrap()
        });
        assert_eq!(rep.final_version, 15);
        assert!(rep.records.iter().all(|r| r.n_generated == 8));
    }

    #[test]
    fn generator_panic_is_an_error() {
        for mode in [Mode::Async, Mode::Sync] {
            let err = with_timeout(10, move || {
                let mut bad = ToyGen::new(1, 4);
                bad.panic_at = Some(3);
                let mut gens: Vec<Box<dyn Generator<Vec<f32>, SplitMix64> + Send>> =
                    vec![Box::new(ToyGen::new(1, 4)), Box::new(bad)];
                let mut rngs = vec![SplitMix64(1), SplitMix64(2)];
                let cfg = LoopConfig::new(mode, 1_000_000, 1, 8.0, Schedule::Constant { a: 1.0 });
                let mut theta = vec![0.0f32; V];
                run(&cfg, &mut theta, &mut gens, &mut rngs, &mut [], &mut SplitMix64(3), |w, b| sgd_step(w, b, 0.1))
                    .unwrap_err()
            });
            assert_eq!(err, LoopError::GeneratorPanicked { generator: 1, message: "toy generator exploded".into() });
        }
        // A returned error too, via a closure generator.
        let err = with_timeout(10, || {
            let g = |_: Arc<Vec<f32>>, _: u64, _: &mut SplitMix64| -> Result<GeneratedBatch, GeneratorError> {
                Err("no data".into())
            };
            let mut gens: Vec<Box<dyn Generator<Vec<f32>, SplitMix64> + Send>> = vec![Box::new(g)];
            let cfg = LoopConfig::new(Mode::Async, 10, 1, 8.0, Schedule::Constant { a: 1.0 });
            run(&cfg, &mut vec![0.0f32; V], &mut gens, &mut [SplitMix64(1)], &mut [], &mut SplitMix64(3), |_, _| ())
                .unwrap_err()
        });
        assert_eq!(err, LoopError::GeneratorFailed { generator: 0, message: "no data".into() });
    }

    #[test]
    fn stop_flag_stops_cleanly() {
        let rep = with_timeout(10, || {
            let stop = Arc::new(AtomicBool::new(false));
            let mut cfg = LoopConfig::new(Mode::Async, 1_000_000, 1, 8.0, Schedule::Constant { a: 1.0 });
            cfg.stop = Some(Arc::clone(&stop));
            let mut gens: Vec<Box<dyn Generator<Vec<f32>, SplitMix64> + Send>> = vec![Box::new(ToyGen::new(1, 4))];
            let t0 = Instant::now();
            let rep = run(&cfg, &mut vec![0.0f32; V], &mut gens, &mut [SplitMix64(1)], &mut [], &mut SplitMix64(3), |w, b| {
                if b.update == 4 {
                    stop.store(true, Ordering::Release);
                }
                sgd_step(w, b, 0.1)
            })
            .unwrap();
            assert!(t0.elapsed() < Duration::from_secs(5));
            rep
        });
        assert!(rep.stopped_early);
        assert_eq!(rep.updates, 5);
        assert_eq!(rep.records.len(), 5);
    }

    #[test]
    fn buffer_keeps_newest_round_and_counts_losses() {
        let seq = || WeightedSeq::masked_prompt(vec![0, 1], 1).unwrap();
        let round = |g, index, version, n| Round { generator: g, index, version, seqs: vec![seq(); n], pass_rates: vec![0.5] };
        let mut b = RoundBuffer::new(2, Consumption::Reuse, Some(1));
        assert!(b.insert(round(0, 0, 0, 3), 0));
        assert!(b.insert(round(0, 1, 0, 2), 0)); // supersedes an unused round
        assert_eq!(b.counters().superseded_unused_rounds, 1);
        assert_eq!(b.counters().superseded_unused_items, 3);
        assert!(!b.insert(round(1, 0, 0, 4), 5)); // stale on arrival
        assert_eq!(b.counters().stale_on_arrival_items, 4);
        let mut rng = SplitMix64(0);
        b.begin_batch(1);
        assert_eq!(b.mean_loss_tokens(), Some(1.0));
        let (_, m) = b.draw(&mut rng).unwrap();
        assert_eq!((m.generator, m.round, m.staleness), (0, 1, 1));
        b.end_batch();
        b.begin_batch(2); // round 0/1 has staleness 2 > 1
        assert!(b.draw(&mut rng).is_none());
        assert_eq!(b.counters().stale_in_buffer_rounds, 1);
        assert_eq!(b.counters().stale_in_buffer_unused_items, 1);
        b.end_batch();
    }

    #[test]
    fn generated_source_mixes_with_static_in_next_batch() {
        let mut buf = RoundBuffer::new(1, Consumption::Reuse, None);
        let seqs: Vec<WeightedSeq> = (0..5).map(|i| WeightedSeq::completion(vec![0, 1, i], 1, 1.0).unwrap()).collect();
        buf.insert(Round { generator: 0, index: 0, version: 0, seqs, pass_rates: vec![1.0] }, 3);
        buf.begin_batch(3);
        let mut st = StaticText(Schedule::Constant { a: 0.5 });
        let mut gs = GeneratedSource {
            name: "generated".into(),
            schedule: Schedule::Constant { a: 0.5 },
            prior_mean_tokens: 1.0,
            buffer: &mut buf,
        };
        assert_eq!(Source::<SplitMix64>::mean_loss_tokens(&gs), 2.0);
        assert_eq!(Source::<SplitMix64>::name(&gs), "generated");
        let mut sampler = MixtureSampler::new(2, 8.0);
        let mut rng = SplitMix64(5);
        let batch = {
            let mut srcs: [&mut dyn Source<SplitMix64>; 2] = [&mut st, &mut gs];
            sampler.next_batch(&mut srcs, 0.0, &mut rng)
        };
        // 4 tokens each: 4 static items (1 token), 2 generated (2 tokens).
        assert_eq!(batch.iter().filter(|b| b.0 == 0).count(), 4);
        assert_eq!(batch.iter().filter(|b| b.0 == 1).count(), 2);
        let log = buf.take_draw_log();
        assert_eq!(log.len(), 2);
        assert!(log.iter().all(|m| m.staleness == 3 && m.generator == 0));
        buf.end_batch();
    }
}
