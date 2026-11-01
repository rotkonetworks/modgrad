//! Read the brain's own units (docs/design/grown-not-designed.md, D6 and D7).
//!
//! A per-neuron export of a trained CTM: for every neuron, the inputs that
//! drive it up and down, the raw distribution of its activation, and the
//! readers that consume it, plus the hygiene checks that say whether the
//! microscope is honest. Task-neutral: inputs are caller-supplied ids,
//! labels and context lengths; nothing here knows what they mean.
//!
//! Definitions (the records mean exactly this):
//! - **activation**: the neuron's post-activation state `z[n]` (the output of
//!   the NLM's last GLU) at the *readout tick* of an input, chosen by
//!   [`TickSelect`]: the last tick, a fixed 1-based tick, or the tick where
//!   the block's own certainty ([`crate::forward::compute_certainty_pub`] of
//!   its prediction) is highest. For `CtmModel` that prediction is the `d_feat`
//!   feature vector, not class logits, so "most certain" is a property of the
//!   features; prefer `Last` or `At(k)` when that matters.
//! - **exemplar**: `(input id, label, tick, value, context)`. Positive poles
//!   are the K largest values, negative poles the K smallest; ties go to the
//!   earlier input, so the order is deterministic.
//! - **histogram**: `bins` equal-width bins over the *observed* range
//!   `[min, max]` of the neuron over the whole dataset (not percentiles). The
//!   range needs the data first, so collection is two passes over the inputs
//!   ([`RangePass`] then [`FillPass`], a type-state so the order cannot be
//!   gotten wrong). Bin of `v`: `floor((v - min) / (max - min) * bins)`
//!   clamped to `bins - 1`; all in bin 0 when `max == min`.
//! - **readers**: the output sync pairs `(l, r)` that contain the neuron, each
//!   weighted by the L2 norm of its column of `output_proj.weight`
//!   (`[out_dims x n_pairs]`): how strongly that pair moves the outputs. The
//!   strongest `readers` are kept, with the partner neuron.
//! - **sink share, per neuron**: the mean over inputs of `z[n]^2 / sum_j z[j]^2`
//!   (0 for an all-zero state). **Sink coordinates, per state**
//!   ([`LayerSink`]): over the dataset, the share of total squared value
//!   carried by the single largest coordinate of that state, and which one.
//! - **sign regimes** (only where a GLU `v * sigmoid(g)` is in the path): the
//!   readout-tick `(g > 0, v > 0)` counts per neuron, in the order
//!   `[g+v+, g+v-, g-v+, g-v-]`; non-positive counts as negative. They sum to
//!   the number of inputs. `None` when the path has no GLU (a no-op).
//! - **context**: every exemplar carries the caller's context length (episode
//!   or position length), so short-context artifacts show; the record also
//!   keeps the dataset's mean context.
//!
//! - **per-neuron moments**: `mean`, `mean_sq` (mean of `z[n]^2`) and
//!   `zero_frac` (share of inputs with `|z[n]| < dead_eps`, see
//!   [`crate::health`]) over the dataset.
//! - **health** (tier 0 of obs-neurons §4a): one [`StateHealth`] per recorded
//!   state (the probe's [`Layer`]s, plus `glu_gate`, the gate pre-activation,
//!   with saturation at `|g| >= 4` when the path has a GLU), as defined in
//!   [`crate::health`]; [`Inspection::health_metrics`] flattens them to
//!   `neurons/<state>/<metric>` scalars for an ordinary metrics log.
//!   [`crate::health::HealthAcc`] also works alone, one pass, on any batch.
//! - **index**: each exemplar's 0-based position in the inspected data, the
//!   probe index of the schema 2 sketch ([`Inspection::to_sketch`]).
//!
//! Memory is O(neurons x (K + bins)) plus, per recorded state of width w,
//! O(w^2) up to 1024 and O(w) beyond (see [`crate::health`]), whatever
//! the dataset size; [`Cost`] reports bytes and time per input.

use crate::health::{HealthAcc, HealthConfig, StateHealth};
use crate::sketch::{f16_bits, pack_idx, Sketch, SketchLayer, SketchSink, EMPTY};
use crate::weights::CtmWeightsTyped;
use modgrad_device::backend::tensor::{Device as TensorDevice, Tensor};
use serde::{Deserialize, Serialize};
use std::io::{BufRead, Write};
use std::time::Instant;

/// Version of the JSONL schema; bump on any change that removes or
/// redefines a line's field. Fields added later carry `#[serde(default)]`
/// so older lines still read (`index`, `mean_sq`, `zero_frac`, `health`).
pub const SCHEMA: u32 = 1;

/// Index of a `(gate, value)` sign regime in [`NeuronRecord::regimes`].
pub const G_POS_V_POS: usize = 0;
pub const G_POS_V_NEG: usize = 1;
pub const G_NEG_V_POS: usize = 2;
pub const G_NEG_V_NEG: usize = 3;

#[derive(Debug, Clone, PartialEq)]
pub enum InspectError {
    /// A probe or layout disagrees with the configuration or an earlier probe.
    Shape(String),
    /// A non-finite activation; the records would be meaningless.
    NonFinite { neuron: usize },
    /// The model failed to produce a probe.
    Source(String),
    Io(String),
    Schema(String),
}

impl std::fmt::Display for InspectError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Shape(s) => write!(f, "inspect: shape: {s}"),
            Self::NonFinite { neuron } => write!(f, "inspect: non-finite activation at neuron {neuron}"),
            Self::Source(s) => write!(f, "inspect: source: {s}"),
            Self::Io(s) => write!(f, "inspect: io: {s}"),
            Self::Schema(s) => write!(f, "inspect: schema: {s}"),
        }
    }
}
impl std::error::Error for InspectError {}

/// Which tick of an input is its readout tick.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TickSelect {
    Last,
    /// 1-based, as everywhere else.
    At(usize),
    /// The tick with the highest certainty (`1 - normalised entropy` of the
    /// prediction); the earliest on ties. Needs [`TickProbe::certainty`].
    MostCertain,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Config {
    /// Exemplars kept per pole per neuron.
    pub top_k: usize,
    pub bins: usize,
    pub tick: TickSelect,
    /// Inputs per probe.
    pub batch: usize,
}

impl Default for Config {
    fn default() -> Self { Self { top_k: 16, bins: 32, tick: TickSelect::Last, batch: 64 } }
}

impl Config {
    fn check(&self) -> Result<(), InspectError> {
        if self.top_k == 0 || self.bins == 0 || self.batch == 0 {
            return Err(InspectError::Shape(format!("top_k, bins and batch must be >= 1: {self:?}")));
        }
        Ok(())
    }
}

/// What the caller knows about one input.
#[derive(Debug, Clone, PartialEq)]
pub struct Tag {
    pub id: u64,
    pub label: String,
    /// Length of the episode / position this input sits in.
    pub context: u32,
}

/// An input with its tag; `data` is whatever the model needs.
#[derive(Debug, Clone)]
pub struct Input<I> {
    pub tag: Tag,
    pub data: I,
}

/// A reader of a neuron: an output sync pair containing it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Reader {
    pub pair: u32,
    pub partner: u32,
    pub weight: f32,
}

/// The static facts about a model the collector needs.
#[derive(Debug, Clone)]
pub struct Layout {
    pub d: usize,
    pub ticks: usize,
    /// Per neuron: all pairs it is in, and its strongest `top` readers.
    pub readers: Vec<(u32, Vec<Reader>)>,
}

/// A named state (layer) at one tick, for the sink check: `[batch x width]`.
#[derive(Debug, Clone)]
pub struct Layer {
    pub name: &'static str,
    pub width: usize,
    pub data: Vec<f32>,
}

/// Everything recorded at one tick for a batch.
#[derive(Debug, Clone)]
pub struct TickProbe {
    /// Post-activation state `[batch x d]`.
    pub z: Vec<f32>,
    /// The GLU behind `z`, `(value, gate pre-sigmoid)`, each `[batch x d]`,
    /// when the path has one.
    pub glu: Option<(Vec<f32>, Vec<f32>)>,
    pub layers: Vec<Layer>,
    /// Certainty of the block's prediction per input `[batch]`.
    pub certainty: Option<Vec<f32>>,
}

#[derive(Debug, Clone)]
pub struct BatchProbe {
    pub batch: usize,
    pub d: usize,
    pub ticks: Vec<TickProbe>,
}

impl BatchProbe {
    pub fn bytes(&self) -> usize {
        let f = std::mem::size_of::<f32>();
        self.ticks.iter().map(|t| {
            f * (t.z.len()
                + t.glu.as_ref().map_or(0, |(v, g)| v.len() + g.len())
                + t.layers.iter().map(|l| l.data.len()).sum::<usize>()
                + t.certainty.as_ref().map_or(0, |c| c.len()))
        }).sum()
    }
}

/// A model that can be probed. `I` is the caller's input type.
pub trait Inspectable<I> {
    fn layout(&self) -> Result<Layout, InspectError>;
    /// Run the batch and record every tick.
    fn probe(&mut self, batch: &[&I]) -> Result<BatchProbe, InspectError>;
}

// ─── records ───────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Exemplar {
    pub id: u64,
    /// 0-based position of the input in the inspected data.
    #[serde(default)]
    pub index: u64,
    pub label: String,
    /// 1-based readout tick.
    pub tick: u32,
    pub value: f32,
    pub context: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Histogram {
    pub min: f32,
    pub max: f32,
    pub counts: Vec<u64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NeuronRecord {
    pub neuron: u32,
    pub pos: Vec<Exemplar>,
    pub neg: Vec<Exemplar>,
    pub hist: Histogram,
    pub mean: f32,
    #[serde(default)]
    pub mean_sq: f32,
    #[serde(default)]
    pub zero_frac: f32,
    pub readers: Vec<Reader>,
    /// All output pairs the neuron is in (>= `readers.len()`).
    pub n_pairs: u32,
    pub sink_share: f32,
    pub regimes: Option<[u64; 4]>,
}

impl NeuronRecord {
    /// Share of inputs in the (gate -, value -) regime; `None` without a GLU.
    pub fn double_negative_share(&self) -> Option<f32> {
        let r = self.regimes?;
        let n: u64 = r.iter().sum();
        Some(if n == 0 { 0.0 } else { r[G_NEG_V_NEG] as f32 / n as f32 })
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayerSink {
    pub name: String,
    pub width: u32,
    /// Share of total squared value in the largest coordinate.
    pub share: f32,
    pub coord: u32,
}

/// Cost of one inspection (README rule 6).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Cost {
    pub inputs: u64,
    pub passes: u32,
    /// Microseconds in the model's forward (both passes).
    pub probe_us: u64,
    /// Microseconds in the collector (both passes).
    pub observe_us: u64,
    /// Bytes held by the collector at the end (independent of `inputs`).
    pub state_bytes: u64,
    /// Bytes of one input's probe (transient, per batch slot).
    pub probe_bytes_per_input: u64,
}

impl Cost {
    /// Seconds per input over both passes, forward and collector.
    pub fn secs_per_input(&self) -> f64 { (self.probe_us + self.observe_us) as f64 * 1e-6 / self.inputs.max(1) as f64 }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Inspection {
    pub checkpoint: String,
    pub config: Config,
    pub n_inputs: u64,
    /// Sum of the inputs' contexts (exact; see [`Inspection::context_mean`]).
    pub context_sum: u64,
    pub neurons: Vec<NeuronRecord>,
    pub layers: Vec<LayerSink>,
    /// Tier-0 health per recorded state, in first-seen order.
    pub health: Vec<StateHealth>,
    pub cost: Cost,
}

// ─── the collector ─────────────────────────────────────────

fn select_tick(cfg: &Config, probe: &BatchProbe, b: usize) -> Result<usize, InspectError> {
    let k = probe.ticks.len();
    if k == 0 {
        return Err(InspectError::Shape("probe has no ticks".into()));
    }
    match cfg.tick {
        TickSelect::Last => Ok(k - 1),
        TickSelect::At(t) if (1..=k).contains(&t) => Ok(t - 1),
        TickSelect::At(t) => Err(InspectError::Shape(format!("tick {t} not in 1..={k}"))),
        TickSelect::MostCertain => {
            let mut best = (0usize, f32::NEG_INFINITY);
            for (t, tp) in probe.ticks.iter().enumerate() {
                let c = tp.certainty.as_ref().ok_or_else(|| InspectError::Shape("MostCertain needs certainty".into()))?[b];
                if c > best.1 { best = (t, c); }
            }
            Ok(best.0)
        }
    }
}

fn check_probe(layout_d: usize, tags: &[&Tag], probe: &BatchProbe) -> Result<(), InspectError> {
    if probe.d != layout_d || probe.batch != tags.len() {
        return Err(InspectError::Shape(format!("probe d={} batch={} vs layout d={layout_d}, {} tags", probe.d, probe.batch, tags.len())));
    }
    for t in &probe.ticks {
        if t.z.len() != probe.batch * probe.d {
            return Err(InspectError::Shape("z is not [batch x d]".into()));
        }
        if let Some((v, g)) = &t.glu {
            if v.len() != t.z.len() || g.len() != t.z.len() { return Err(InspectError::Shape("glu is not [batch x d]".into())); }
        }
    }
    Ok(())
}

/// Pass 1: the observed range of every neuron.
pub struct RangePass {
    cfg: Config,
    health: HealthConfig,
    layout: Layout,
    min: Vec<f32>,
    max: Vec<f32>,
    n: u64,
    probe_secs: f64,
    observe_secs: f64,
    probe_bytes: usize,
}

impl RangePass {
    pub fn new(cfg: Config, layout: Layout) -> Result<Self, InspectError> {
        Self::with_health(cfg, HealthConfig::default(), layout)
    }

    pub fn with_health(cfg: Config, health: HealthConfig, layout: Layout) -> Result<Self, InspectError> {
        cfg.check()?;
        if layout.readers.len() != layout.d {
            return Err(InspectError::Shape("layout.readers must have one entry per neuron".into()));
        }
        let d = layout.d;
        Ok(Self { cfg, health, layout, min: vec![f32::INFINITY; d], max: vec![f32::NEG_INFINITY; d], n: 0, probe_secs: 0.0, observe_secs: 0.0, probe_bytes: 0 })
    }

    /// Account the time the caller spent producing `probe`.
    pub fn note_probe(&mut self, secs: f64, probe: &BatchProbe) {
        self.probe_secs += secs;
        self.probe_bytes = self.probe_bytes.max(probe.bytes() / probe.batch.max(1));
    }

    pub fn observe(&mut self, tags: &[&Tag], probe: &BatchProbe) -> Result<(), InspectError> {
        let t0 = Instant::now();
        let d = self.layout.d;
        check_probe(d, tags, probe)?;
        for b in 0..probe.batch {
            let z = &probe.ticks[select_tick(&self.cfg, probe, b)?].z[b * d..(b + 1) * d];
            for (n, &v) in z.iter().enumerate() {
                if !v.is_finite() { return Err(InspectError::NonFinite { neuron: n }); }
                self.min[n] = self.min[n].min(v);
                self.max[n] = self.max[n].max(v);
            }
            self.n += 1;
        }
        self.observe_secs += t0.elapsed().as_secs_f64();
        Ok(())
    }

    /// Fix the histogram edges and start the second pass.
    pub fn finish(self) -> Result<FillPass, InspectError> {
        if self.n == 0 {
            return Err(InspectError::Shape("no inputs observed".into()));
        }
        let d = self.layout.d;
        let k = self.cfg.top_k;
        Ok(FillPass {
            pos: (0..d).map(|_| TopK::new(k, 1.0)).collect(),
            neg: (0..d).map(|_| TopK::new(k, -1.0)).collect(),
            counts: vec![0; d * self.cfg.bins],
            sum: vec![0.0; d],
            sumsq: vec![0.0; d],
            zero: vec![0; d],
            sink: vec![0.0; d],
            regimes: vec![[0; 4]; d],
            glu: None,
            states: Vec::new(),
            health: self.health,
            ctx_sum: 0,
            seq: 0,
            clipped: 0,
            range: (self.min, self.max),
            n_range: self.n,
            cfg: self.cfg,
            layout: self.layout,
            probe_secs: self.probe_secs,
            observe_secs: self.observe_secs,
            probe_bytes: self.probe_bytes,
        })
    }
}

/// The K best `(key, exemplar)` of a stream, best first. `key = sign * value`
/// so one type serves both poles; a new item never displaces an equal one.
struct TopK {
    k: usize,
    sign: f32,
    items: Vec<(f32, Exemplar)>,
}

impl TopK {
    fn new(k: usize, sign: f32) -> Self { Self { k, sign, items: Vec::with_capacity(k) } }

    fn offer(&mut self, value: f32, make: impl FnOnce() -> Exemplar) {
        let key = self.sign * value;
        if self.items.len() == self.k {
            if !(key > self.items[self.k - 1].0) { return; }
            self.items.pop();
        }
        let at = self.items.partition_point(|(k0, _)| *k0 >= key);
        self.items.insert(at, (key, make()));
    }

    fn bytes(&self) -> usize {
        self.items.capacity() * std::mem::size_of::<(f32, Exemplar)>() + self.items.iter().map(|(_, e)| e.label.capacity()).sum::<usize>()
    }
}

/// Pass 2: histograms, exemplars, sink shares and sign regimes.
pub struct FillPass {
    cfg: Config,
    layout: Layout,
    range: (Vec<f32>, Vec<f32>),
    n_range: u64,
    pos: Vec<TopK>,
    neg: Vec<TopK>,
    counts: Vec<u64>,
    sum: Vec<f64>,
    sumsq: Vec<f64>,
    zero: Vec<u64>,
    sink: Vec<f64>,
    regimes: Vec<[u64; 4]>,
    /// Whether the first probe had a GLU; every later one must agree.
    glu: Option<bool>,
    /// Health per recorded state (the sink check reads their energies).
    states: Vec<HealthAcc>,
    health: HealthConfig,
    ctx_sum: u64,
    seq: u64,
    /// Values outside the pass-1 range (nonzero only if the data changed).
    clipped: u64,
    probe_secs: f64,
    observe_secs: f64,
    probe_bytes: usize,
}

impl FillPass {
    pub fn note_probe(&mut self, secs: f64, probe: &BatchProbe) {
        self.probe_secs += secs;
        self.probe_bytes = self.probe_bytes.max(probe.bytes() / probe.batch.max(1));
    }

    pub fn observe(&mut self, tags: &[&Tag], probe: &BatchProbe) -> Result<(), InspectError> {
        let t0 = Instant::now();
        let d = self.layout.d;
        let bins = self.cfg.bins;
        check_probe(d, tags, probe)?;
        for (b, tag) in tags.iter().enumerate() {
            let t = select_tick(&self.cfg, probe, b)?;
            let tp = &probe.ticks[t];
            let z = &tp.z[b * d..(b + 1) * d];
            let has_glu = tp.glu.is_some();
            if *self.glu.get_or_insert(has_glu) != has_glu {
                return Err(InspectError::Shape("some probes have a GLU and some do not".into()));
            }
            let energy: f64 = z.iter().map(|&v| (v as f64) * (v as f64)).sum();
            let index = self.seq;
            for n in 0..d {
                let v = z[n];
                if !v.is_finite() { return Err(InspectError::NonFinite { neuron: n }); }
                let (lo, hi) = (self.range.0[n], self.range.1[n]);
                if v < lo || v > hi { self.clipped += 1; }
                self.counts[n * bins + bin_of(v, lo, hi, bins)] += 1;
                self.sum[n] += v as f64;
                self.sumsq[n] += (v as f64) * (v as f64);
                if v.abs() < self.health.dead_eps { self.zero[n] += 1; }
                if energy > 0.0 { self.sink[n] += (v as f64) * (v as f64) / energy; }
                let make = || Exemplar { id: tag.id, index, label: tag.label.clone(), tick: t as u32 + 1, value: v, context: tag.context };
                self.pos[n].offer(v, make);
                self.neg[n].offer(v, make);
                if let Some((val, gate)) = &tp.glu {
                    let r = match (gate[b * d + n] > 0.0, val[b * d + n] > 0.0) {
                        (true, true) => G_POS_V_POS,
                        (true, false) => G_POS_V_NEG,
                        (false, true) => G_NEG_V_POS,
                        (false, false) => G_NEG_V_NEG,
                    };
                    self.regimes[n][r] += 1;
                }
            }
            for l in &tp.layers {
                if l.data.len() != probe.batch * l.width {
                    return Err(InspectError::Shape(format!("layer {} is not [batch x {}]", l.name, l.width)));
                }
                self.state(l.name, l.width, None)?.observe_row(&l.data[b * l.width..(b + 1) * l.width]);
            }
            if let Some((_, gate)) = &tp.glu {
                self.state(GATE_STATE, d, Some(GATE_SATURATION))?.observe_row(&gate[b * d..(b + 1) * d]);
            }
            self.ctx_sum += tag.context as u64;
            self.seq += 1;
        }
        self.observe_secs += t0.elapsed().as_secs_f64();
        Ok(())
    }

    /// The health accumulator of state `name`, made on first sight.
    fn state(&mut self, name: &str, width: usize, saturation: Option<f32>) -> Result<&mut HealthAcc, InspectError> {
        let at = match self.states.iter().position(|s| s.name() == name) {
            Some(i) => i,
            None => {
                self.states.push(HealthAcc::new(name, width, HealthConfig { saturation, ..self.health }));
                self.states.len() - 1
            }
        };
        let s = &mut self.states[at];
        if s.width() != width { return Err(InspectError::Shape(format!("layer {name} changed width"))); }
        Ok(s)
    }

    /// Bytes held by the collector now. O(neurons x (K + bins)) plus the
    /// health accumulators, whatever the number of inputs seen.
    pub fn bytes(&self) -> usize {
        let d = self.layout.d;
        self.pos.iter().chain(&self.neg).map(TopK::bytes).sum::<usize>()
            + self.counts.len() * 8
            + d * (8 + 8 + 8 + 8 + 4 + 4 + 32)
            + self.states.iter().map(HealthAcc::bytes).sum::<usize>()
    }

    pub fn finish(self, checkpoint: &str) -> Result<Inspection, InspectError> {
        if self.seq != self.n_range {
            return Err(InspectError::Shape(format!("pass 2 saw {} inputs, pass 1 saw {}", self.seq, self.n_range)));
        }
        let (d, bins, n) = (self.layout.d, self.cfg.bins, self.seq);
        let state_bytes = self.bytes() as u64;
        let glu = self.glu == Some(true);
        let mut neurons = Vec::with_capacity(d);
        let (pos, neg) = (self.pos.into_iter(), self.neg.into_iter());
        for (i, (p, g)) in pos.zip(neg).enumerate() {
            let (total, readers) = &self.layout.readers[i];
            neurons.push(NeuronRecord {
                neuron: i as u32,
                pos: p.items.into_iter().map(|(_, e)| e).collect(),
                neg: g.items.into_iter().map(|(_, e)| e).collect(),
                hist: Histogram { min: self.range.0[i], max: self.range.1[i], counts: self.counts[i * bins..(i + 1) * bins].to_vec() },
                mean: (self.sum[i] / n as f64) as f32,
                mean_sq: (self.sumsq[i] / n as f64) as f32,
                zero_frac: (self.zero[i] as f64 / n as f64) as f32,
                readers: readers.clone(),
                n_pairs: *total,
                sink_share: (self.sink[i] / n as f64) as f32,
                regimes: glu.then_some(self.regimes[i]),
            });
        }
        let health: Vec<StateHealth> = self.states.iter().map(HealthAcc::finish).collect();
        let layers = health.iter().filter(|h| h.name != GATE_STATE)
            .map(|h| LayerSink { name: h.name.clone(), width: h.width, share: h.sink_share, coord: h.sink_coord }).collect();
        Ok(Inspection {
            checkpoint: checkpoint.to_string(),
            config: self.cfg,
            n_inputs: n,
            context_sum: self.ctx_sum,
            neurons,
            layers,
            health,
            cost: Cost {
                inputs: n,
                passes: 2,
                probe_us: (self.probe_secs * 1e6) as u64,
                observe_us: (self.observe_secs * 1e6) as u64,
                state_bytes,
                probe_bytes_per_input: self.probe_bytes as u64,
            },
        })
    }
}

/// Name of the GLU gate pre-activation's health state.
pub const GATE_STATE: &str = "glu_gate";
/// `|g| >= 4` is a saturated gate (sigmoid within 0.018 of 0 or 1).
pub const GATE_SATURATION: f32 = 4.0;

/// The histogram bin of `v` (see the module docs).
pub fn bin_of(v: f32, min: f32, max: f32, bins: usize) -> usize {
    if max <= min { return 0; }
    let x = (v - min) / (max - min) * bins as f32;
    if x <= 0.0 { 0 } else { (x as usize).min(bins - 1) }
}

/// Inspect one model over `data`: two passes, bounded memory.
pub fn inspect<I, M: Inspectable<I>>(m: &mut M, data: &[Input<I>], checkpoint: &str, cfg: &Config) -> Result<Inspection, InspectError> {
    inspect_with_health(m, data, checkpoint, cfg, &HealthConfig::default())
}

/// [`inspect`] with a chosen health configuration (dead `eps`, covariance budget).
pub fn inspect_with_health<I, M: Inspectable<I>>(m: &mut M, data: &[Input<I>], checkpoint: &str, cfg: &Config, health: &HealthConfig) -> Result<Inspection, InspectError> {
    cfg.check()?;
    let mut range = RangePass::with_health(*cfg, *health, m.layout()?)?;
    for chunk in data.chunks(cfg.batch) {
        let (tags, refs): (Vec<&Tag>, Vec<&I>) = chunk.iter().map(|x| (&x.tag, &x.data)).unzip();
        let t0 = Instant::now();
        let probe = m.probe(&refs)?;
        range.note_probe(t0.elapsed().as_secs_f64(), &probe);
        range.observe(&tags, &probe)?;
    }
    let mut fill = range.finish()?;
    for chunk in data.chunks(cfg.batch) {
        let (tags, refs): (Vec<&Tag>, Vec<&I>) = chunk.iter().map(|x| (&x.tag, &x.data)).unzip();
        let t0 = Instant::now();
        let probe = m.probe(&refs)?;
        fill.note_probe(t0.elapsed().as_secs_f64(), &probe);
        fill.observe(&tags, &probe)?;
    }
    fill.finish(checkpoint)
}

/// Inspect a sequence of checkpoints (saved weights, or whatever `load`
/// builds from `C`): one [`Inspection`] per checkpoint, in order. `load`
/// returns the checkpoint's name and the model. A training hook just calls
/// [`inspect`] at its own steps.
pub fn inspect_checkpoints<I, M: Inspectable<I>, C>(
    checkpoints: impl IntoIterator<Item = C>,
    mut load: impl FnMut(&C) -> Result<(String, M), InspectError>,
    data: &[Input<I>],
    cfg: &Config,
) -> Result<Vec<Inspection>, InspectError> {
    let mut out = Vec::new();
    for c in checkpoints {
        let (name, mut m) = load(&c)?;
        out.push(inspect(&mut m, data, &name, cfg)?);
    }
    Ok(out)
}

// ─── the typed CTM ─────────────────────────────────────────

/// Layout of a typed CTM: neurons, ticks and the strongest `top` readers of
/// each (see the module docs). Pairs with `left == right` are kept as readers
/// of that neuron (partner itself).
pub fn typed_layout<D: TensorDevice>(w: &CtmWeightsTyped<D>, top: usize) -> Result<Layout, InspectError> {
    let src = |e: modgrad_device::backend::BackendError| InspectError::Source(format!("{e:?}"));
    let d = w.config.d_model;
    let (l, r) = (&w.sync_out_left, &w.sync_out_right);
    let np = l.len();
    let ow = w.output_proj.weight.to_vec().map_err(src)?;
    let od = w.output_proj.out_dim;
    if w.output_proj.in_dim != np || ow.len() != od * np || r.len() != np {
        return Err(InspectError::Shape("output_proj is not [out_dims x n_pairs]".into()));
    }
    let mut per: Vec<(u32, Vec<Reader>)> = vec![(0, Vec::new()); d];
    for i in 0..np {
        let weight = (0..od).map(|o| ow[o * np + i] * ow[o * np + i]).sum::<f32>().sqrt();
        // The topology is random with replacement, so a pair can be (n, n)
        // (the readout is then z[n]^2); it is one reader of n, partner n.
        let sides: &[(usize, usize)] = if l[i] == r[i] { &[(l[i], r[i])] } else { &[(l[i], r[i]), (r[i], l[i])] };
        for &(a, b) in sides {
            per[a].0 += 1;
            per[a].1.push(Reader { pair: i as u32, partner: b as u32, weight });
        }
    }
    for (_, rs) in &mut per {
        rs.sort_by(|x, y| y.weight.total_cmp(&x.weight).then(x.pair.cmp(&y.pair)));
        rs.truncate(top);
    }
    Ok(Layout { d, ticks: w.config.iterations, readers: per })
}

/// Run a typed CTM from its start state on `obs` (`[batch x raw_input_dim]`)
/// for `w.config.iterations` ticks and record every tick: `z`, the last NLM
/// stage's GLU when it is a plain `(value, gate)` pair, the states `synapse`
/// (the synapse output entering the trace), `sync_out` and `pred`, and the
/// certainty of the prediction.
pub fn typed_probe<D: TensorDevice>(w: &CtmWeightsTyped<D>, obs: &[f32], batch: usize) -> Result<BatchProbe, InspectError> {
    let src = |e: modgrad_device::backend::BackendError| InspectError::Source(format!("{e:?}"));
    let (d, m, od) = (w.config.d_model, w.config.memory_length, w.config.out_dims);
    let mut act = w.start_activated.to_vec().map_err(src)?.repeat(batch);
    let mut trace = w.start_trace.to_vec().map_err(src)?.repeat(batch);
    let (preds, cache) = crate::forward::ctm_forward_typed_batched_with_cache(w, &mut act, &mut trace, obs, batch).map_err(src)?;
    let last_out_per = w.nlm_stage2.as_ref().map_or(w.nlm_stage1.out_per, |s| s.out_per);
    let mut ticks = Vec::with_capacity(preds.len());
    for (tc, pred) in cache.ticks.iter().zip(&preds) {
        let glu = if last_out_per == 2 {
            let pre: &Tensor<D> = tc.nlm.s2.as_ref().unwrap_or(&tc.nlm.s1);
            let pre = pre.to_vec().map_err(src)?;
            if pre.len() != batch * d * 2 { return Err(InspectError::Shape("NLM pre-GLU is not [batch x d x 2]".into())); }
            Some((pre.iter().step_by(2).copied().collect(), pre.iter().skip(1).step_by(2).copied().collect()))
        } else {
            None
        };
        let syn: Vec<f32> = (0..batch * d).map(|i| tc.trace_post_shift[i * m + m - 1]).collect();
        let np = w.sync_out_left.len();
        ticks.push(TickProbe {
            z: tc.activated_post.clone(),
            glu,
            layers: vec![
                Layer { name: "z", width: d, data: tc.activated_post.clone() },
                Layer { name: "synapse", width: d, data: syn },
                Layer { name: "sync_out", width: np, data: tc.sync_out_for_pred.clone() },
                Layer { name: "pred", width: od, data: pred.clone() },
            ],
            certainty: Some((0..batch).map(|b| crate::forward::compute_certainty_pub(&pred[b * od..(b + 1) * od])[1]).collect()),
        });
    }
    Ok(BatchProbe { batch, d, ticks })
}

// ─── JSONL ─────────────────────────────────────────────────

/// One line of the export. A `checkpoint` line carries the per-checkpoint
/// facts (sink shares per state, cost, config); one `neuron` line per neuron
/// follows. Plain values: ids, labels, numbers, arrays.
#[derive(Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum Line {
    Checkpoint {
        schema: u32,
        checkpoint: String,
        config: Config,
        n_inputs: u64,
        context_sum: u64,
        neurons: u32,
        layers: Vec<LayerSink>,
        #[serde(default)]
        health: Vec<StateHealth>,
        cost: Cost,
    },
    Neuron {
        schema: u32,
        checkpoint: String,
        #[serde(flatten)]
        record: NeuronRecord,
    },
}

impl Inspection {
    pub fn context_mean(&self) -> f64 { self.context_sum as f64 / self.n_inputs.max(1) as f64 }

    /// Tier-0 health as flat scalars, `neurons/<state>/<metric>` (see
    /// [`crate::health::StateHealth::metrics_into`]).
    pub fn health_metrics(&self) -> std::collections::BTreeMap<String, f64> {
        let mut m = std::collections::BTreeMap::new();
        for h in &self.health { h.metrics_into(&mut m); }
        m
    }

    /// The schema 2 sketch of this inspection: one layer `layer` of all
    /// neurons (not sampled). Exemplar pointers are `index | tick << bits`
    /// (probe index = position in the inspected data, position = 1-based
    /// readout tick), with `bits` the fewest that leave room for the
    /// largest tick. Readers keep partner and weight (f16); labels, context,
    /// pair ids and cost stay in the JSONL. Counts saturate at `u32::MAX`.
    pub fn to_sketch(&self, step: u64, probe_hash: [u8; 32], layer: &str) -> Result<Sketch, InspectError> {
        let sch = |e: String| InspectError::Schema(e);
        let k = self.config.top_k;
        let bins = self.config.bins;
        let r = self.neurons.iter().map(|n| n.readers.len()).max().unwrap_or(0);
        let max_tick = self.neurons.iter().flat_map(|n| n.pos.iter().chain(&n.neg)).map(|e| e.tick).max().unwrap_or(0);
        let index_bits = 32 - (32 - max_tick.leading_zeros());
        if index_bits == 0 || (index_bits < 32 && self.n_inputs > 1u64 << index_bits) {
            return Err(sch(format!("{} inputs and tick {max_tick} do not fit a 32-bit pointer", self.n_inputs)));
        }
        let sat = |v: u64| v.min(u32::MAX as u64) as u32;
        let n = self.neurons.len();
        let mut l = SketchLayer { name: layer.to_string(), total_units: n as u32, ..Default::default() };
        for rec in &self.neurons {
            for (poles, idx, val) in [(&rec.pos, &mut l.pos_idx, &mut l.pos_val), (&rec.neg, &mut l.neg_idx, &mut l.neg_val)] {
                if poles.len() > k { return Err(sch(format!("neuron {} has {} exemplars > top_k {k}", rec.neuron, poles.len()))); }
                for e in poles {
                    idx.push(pack_idx(e.index, e.tick as u64, index_bits).ok_or_else(|| sch(format!("exemplar index {} tick {} does not fit", e.index, e.tick)))?);
                    val.push(f16_bits(e.value));
                }
                for _ in poles.len()..k { idx.push(EMPTY); val.push(0); }
            }
            l.hist_lo.push(rec.hist.min);
            l.hist_hi.push(rec.hist.max);
            if rec.hist.counts.len() != bins { return Err(sch(format!("neuron {} has {} bins, config {bins}", rec.neuron, rec.hist.counts.len()))); }
            l.hist.extend(rec.hist.counts.iter().map(|&c| sat(c)));
            l.stats.extend([rec.mean, rec.mean_sq, rec.sink_share, rec.zero_frac]);
            for rd in &rec.readers { l.r_partner.push(rd.partner); l.r_weight.push(f16_bits(rd.weight)); }
            for _ in rec.readers.len()..r { l.r_partner.push(EMPTY); l.r_weight.push(0); }
            if let Some(g) = rec.regimes { l.regimes.extend(g.map(sat)); }
        }
        let has_regimes = n > 0 && self.neurons.iter().all(|x| x.regimes.is_some());
        if !has_regimes { l.regimes.clear(); }
        let s = Sketch {
            step, n_inputs: self.n_inputs, k: k as u32, bins: bins as u32, r: r as u32, index_bits, has_regimes, probe_hash,
            layers: vec![l],
            sinks: self.layers.iter().map(|x| SketchSink { name: x.name.clone(), coord: x.coord, width: x.width, share: x.share }).collect(),
        };
        s.encoded_len().ok_or_else(|| sch("sketch size overflows".into()))?;
        Ok(s)
    }

    /// `1 + neurons` lines: the checkpoint line, then one per neuron.
    pub fn write_jsonl(&self, w: &mut impl Write) -> Result<(), InspectError> {
        let io = |e: std::io::Error| InspectError::Io(e.to_string());
        let js = |e: serde_json::Error| InspectError::Io(e.to_string());
        let head = Line::Checkpoint {
            schema: SCHEMA, checkpoint: self.checkpoint.clone(), config: self.config, n_inputs: self.n_inputs,
            context_sum: self.context_sum, neurons: self.neurons.len() as u32, layers: self.layers.clone(), health: self.health.clone(), cost: self.cost.clone(),
        };
        writeln!(w, "{}", serde_json::to_string(&head).map_err(js)?).map_err(io)?;
        for r in &self.neurons {
            let line = Line::Neuron { schema: SCHEMA, checkpoint: self.checkpoint.clone(), record: r.clone() };
            writeln!(w, "{}", serde_json::to_string(&line).map_err(js)?).map_err(io)?;
        }
        Ok(())
    }

    /// Every inspection in a JSONL stream, in order.
    pub fn read_jsonl(r: impl BufRead) -> Result<Vec<Inspection>, InspectError> {
        let mut out: Vec<Inspection> = Vec::new();
        for line in r.lines() {
            let line = line.map_err(|e| InspectError::Io(e.to_string()))?;
            if line.trim().is_empty() { continue; }
            match serde_json::from_str::<Line>(&line).map_err(|e| InspectError::Schema(e.to_string()))? {
                Line::Checkpoint { schema, checkpoint, config, n_inputs, context_sum, neurons, layers, health, cost } => {
                    if schema != SCHEMA { return Err(InspectError::Schema(format!("schema {schema}, expected {SCHEMA}"))); }
                    out.push(Inspection { checkpoint, config, n_inputs, context_sum, neurons: Vec::with_capacity((neurons as usize).min(1 << 20)), layers, health, cost });
                }
                Line::Neuron { schema, checkpoint, record } => {
                    if schema != SCHEMA { return Err(InspectError::Schema(format!("schema {schema}, expected {SCHEMA}"))); }
                    match out.last_mut() {
                        Some(c) if c.checkpoint == checkpoint => c.neurons.push(record),
                        _ => return Err(InspectError::Schema(format!("neuron line before its checkpoint line: {checkpoint}"))),
                    }
                }
            }
        }
        Ok(out)
    }

    /// A short human summary: the sink share of every state, then up to
    /// `max_neurons` neurons (widest activation range first) with their top-3
    /// positive and negative labels, sink share, double-negative share and
    /// the mean context of their exemplars against the dataset's.
    pub fn summary(&self, max_neurons: usize) -> String {
        use std::fmt::Write as _;
        let mut s = String::new();
        let _ = writeln!(s, "checkpoint {}: {} inputs, {} neurons, context mean {:.1}, cost {:.2} ms/input, {} B state",
            self.checkpoint, self.n_inputs, self.neurons.len(), self.context_mean(), self.cost.secs_per_input() * 1e3, self.cost.state_bytes);
        for l in &self.layers {
            let _ = writeln!(s, "  sink {:<9} width {:>4}: coordinate {:>4} carries {:.1}% of squared value", l.name, l.width, l.coord, l.share * 100.0);
        }
        for h in &self.health {
            let _ = writeln!(s, "  health {:<9} width {:>4}: dead {:.1}%{} erank {:.1} ({:.1}% of width{}) rms {:.3} std p10/p50/p90 {:.3}/{:.3}/{:.3}",
                h.name, h.width, h.dead_frac * 100.0, h.sat_frac.map_or(String::new(), |x| format!(" saturated {:.1}%", x * 100.0)),
                h.erank, h.erank / h.width.max(1) as f32 * 100.0, if h.erank_exact { "" } else { ", sketched" }, h.rms, h.std_q[0], h.std_q[1], h.std_q[2]);
        }
        let glu = self.neurons.first().is_some_and(|n| n.regimes.is_some());
        if !glu { let _ = writeln!(s, "  no GLU in the path: sign regimes not reported"); }
        let mut order: Vec<&NeuronRecord> = self.neurons.iter().collect();
        order.sort_by(|a, b| (b.hist.max - b.hist.min).total_cmp(&(a.hist.max - a.hist.min)).then(a.neuron.cmp(&b.neuron)));
        let labels = |v: &[Exemplar]| v.iter().take(3).map(|e| format!("{}({:+.2})", e.label, e.value)).collect::<Vec<_>>().join(" ");
        let ctx = |v: &[Exemplar]| if v.is_empty() { 0.0 } else { v.iter().map(|e| e.context as f64).sum::<f64>() / v.len() as f64 };
        for n in order.into_iter().take(max_neurons) {
            let dn = n.double_negative_share().map_or("n/a".to_string(), |x| format!("{:.1}%", x * 100.0));
            let _ = writeln!(s, "  n{:<4} range [{:+.2}, {:+.2}] sink {:.1}% dneg {} ctx pos {:.1} neg {:.1}\n        + {}\n        - {}",
                n.neuron, n.hist.min, n.hist.max, n.sink_share * 100.0, dn, ctx(&n.pos), ctx(&n.neg), labels(&n.pos), labels(&n.neg));
        }
        s
    }
}

// ─── tests ─────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic pseudo-random f32 in [-1, 1).
    fn rnd(seed: u64, i: u64) -> f32 {
        let mut z = seed.wrapping_add(i.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }

    /// A synthetic "model": input `i` has a fixed `[ticks x d]` state and,
    /// when `glu`, a gate and a value with `z = value * sigmoid(gate)`.
    struct Synth { d: usize, ticks: usize, glu: bool, seed: u64, sink_coord: Option<usize> }

    impl Synth {
        fn state(&self, i: u64, t: usize, n: usize) -> (f32, f32, f32) {
            let v = rnd(self.seed, i * 1000 + t as u64 * 100 + n as u64);
            let g = rnd(self.seed ^ 77, i * 1000 + t as u64 * 100 + n as u64) * 3.0;
            let mut z = if self.glu { v / (1.0 + (-g).exp()) } else { v };
            if self.sink_coord == Some(n) { z *= 40.0; }
            (z, v, g)
        }
    }

    impl Inspectable<u64> for Synth {
        fn layout(&self) -> Result<Layout, InspectError> {
            Ok(Layout { d: self.d, ticks: self.ticks, readers: vec![(0, Vec::new()); self.d] })
        }
        fn probe(&mut self, batch: &[&u64]) -> Result<BatchProbe, InspectError> {
            let ticks = (0..self.ticks).map(|t| {
                let mut z = Vec::new();
                let (mut val, mut gate) = (Vec::new(), Vec::new());
                for &&i in batch { for n in 0..self.d { let (a, v, g) = self.state(i, t, n); z.push(a); val.push(v); gate.push(g); } }
                TickProbe {
                    layers: vec![Layer { name: "z", width: self.d, data: z.clone() }],
                    glu: self.glu.then_some((val, gate)),
                    certainty: Some(batch.iter().map(|&&i| rnd(5, i * 31 + t as u64)).collect()),
                    z,
                }
            }).collect();
            Ok(BatchProbe { batch: batch.len(), d: self.d, ticks })
        }
    }

    fn data(n: u64) -> Vec<Input<u64>> {
        (0..n).map(|i| Input { tag: Tag { id: 1000 + i, label: format!("L{:03}", i % 7), context: (i % 13) as u32 + 1 }, data: i }).collect()
    }

    fn cfg(tick: TickSelect) -> Config { Config { top_k: 4, bins: 8, tick, batch: 5 } }

    #[test]
    fn topk_and_histograms_match_brute_force() {
        for tick in [TickSelect::Last, TickSelect::At(2), TickSelect::MostCertain] {
            let mut m = Synth { d: 6, ticks: 3, glu: true, seed: 1, sink_coord: None };
            let ds = data(57);
            let c = cfg(tick);
            let ins = inspect(&mut m, &ds, "t", &c).unwrap();
            // Brute force: the readout tick, then sort everything.
            let tick_of = |i: u64| match tick {
                TickSelect::Last => 2,
                TickSelect::At(t) => t - 1,
                TickSelect::MostCertain => {
                    let mut best = (0, f32::NEG_INFINITY);
                    for t in 0..3 { let c = rnd(5, i * 31 + t as u64); if c > best.1 { best = (t, c); } }
                    best.0
                }
            };
            for n in 0..6 {
                let vals: Vec<(f32, u64)> = (0..57u64).map(|i| (m.state(i, tick_of(i), n).0, i)).collect();
                let mut by = vals.clone();
                by.sort_by(|a, b| b.0.total_cmp(&a.0)); // stable: earlier first on ties
                let want_pos: Vec<u64> = by.iter().take(4).map(|x| 1000 + x.1).collect();
                by.sort_by(|a, b| a.0.total_cmp(&b.0));
                let want_neg: Vec<u64> = by.iter().take(4).map(|x| 1000 + x.1).collect();
                let rec = &ins.neurons[n];
                assert_eq!(rec.pos.iter().map(|e| e.id).collect::<Vec<_>>(), want_pos, "pos n{n} {tick:?}");
                assert_eq!(rec.neg.iter().map(|e| e.id).collect::<Vec<_>>(), want_neg, "neg n{n} {tick:?}");
                for e in rec.pos.iter().chain(&rec.neg) {
                    let i = e.id - 1000;
                    assert_eq!(e.value, m.state(i, tick_of(i), n).0);
                    assert_eq!(e.tick as usize, tick_of(i) + 1);
                    assert_eq!(e.context, (i % 13) as u32 + 1);
                    assert_eq!(e.label, format!("L{:03}", i % 7));
                }
                let (lo, hi) = vals.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |a, v| (a.0.min(v.0), a.1.max(v.0)));
                assert_eq!((rec.hist.min, rec.hist.max), (lo, hi));
                let mut counts = vec![0u64; 8];
                for v in &vals { counts[bin_of(v.0, lo, hi, 8)] += 1; }
                assert_eq!(rec.hist.counts, counts);
                assert_eq!(rec.hist.counts.iter().sum::<u64>(), 57);
            }
        }
    }

    #[test]
    fn records_are_deterministic_and_batch_size_free() {
        let ds = data(40);
        let run = |batch| {
            let mut m = Synth { d: 5, ticks: 2, glu: true, seed: 9, sink_coord: None };
            let ins = inspect(&mut m, &ds, "t", &Config { batch, ..cfg(TickSelect::Last) }).unwrap();
            ins.neurons
        };
        assert_eq!(run(5), run(5));
        assert_eq!(run(5), run(40));
    }

    #[test]
    fn sink_check_flags_a_dominant_coordinate() {
        let ds = data(50);
        let mut m = Synth { d: 8, ticks: 2, glu: false, seed: 3, sink_coord: Some(5) };
        let ins = inspect(&mut m, &ds, "t", &cfg(TickSelect::Last)).unwrap();
        let z = ins.layers.iter().find(|l| l.name == "z").unwrap();
        assert_eq!(z.coord, 5);
        assert!(z.share > 0.9, "share {}", z.share);
        // Without the sink the share is near 1/8.
        let mut m = Synth { d: 8, ticks: 2, glu: false, seed: 3, sink_coord: None };
        let ins = inspect(&mut m, &ds, "t", &cfg(TickSelect::Last)).unwrap();
        assert!(ins.layers[0].share < 0.3, "share {}", ins.layers[0].share);
        // Per-neuron sink shares sum to 1 over neurons.
        let total: f32 = ins.neurons.iter().map(|n| n.sink_share).sum();
        assert!((total - 1.0).abs() < 1e-4, "{total}");
    }

    #[test]
    fn sign_regimes_sum_to_the_total_and_follow_the_glu() {
        let ds = data(60);
        let mut m = Synth { d: 4, ticks: 3, glu: true, seed: 4, sink_coord: None };
        let ins = inspect(&mut m, &ds, "t", &cfg(TickSelect::Last)).unwrap();
        for (n, r) in ins.neurons.iter().enumerate() {
            let reg = r.regimes.unwrap();
            assert_eq!(reg.iter().sum::<u64>(), 60);
            let mut want = [0u64; 4];
            for i in 0..60u64 {
                let (_, v, g) = m.state(i, 2, n);
                want[match (g > 0.0, v > 0.0) { (true, true) => 0, (true, false) => 1, (false, true) => 2, (false, false) => 3 }] += 1;
            }
            assert_eq!(reg, want);
            assert_eq!(r.double_negative_share().unwrap(), want[3] as f32 / 60.0);
        }
    }

    #[test]
    fn no_glu_means_no_regimes() {
        let ds = data(20);
        let mut m = Synth { d: 4, ticks: 2, glu: false, seed: 4, sink_coord: None };
        let ins = inspect(&mut m, &ds, "t", &cfg(TickSelect::Last)).unwrap();
        assert!(ins.neurons.iter().all(|n| n.regimes.is_none() && n.double_negative_share().is_none()));
        assert!(ins.summary(2).contains("no GLU in the path"));
    }

    #[test]
    fn jsonl_round_trips() {
        let ds = data(33);
        let mut m = Synth { d: 4, ticks: 2, glu: true, seed: 6, sink_coord: Some(1) };
        let a = inspect(&mut m, &ds, "step-100", &cfg(TickSelect::Last)).unwrap();
        let b = inspect(&mut m, &ds, "step-200", &cfg(TickSelect::MostCertain)).unwrap();
        let mut buf = Vec::new();
        a.write_jsonl(&mut buf).unwrap();
        b.write_jsonl(&mut buf).unwrap();
        let text = String::from_utf8(buf.clone()).unwrap();
        assert_eq!(text.lines().count(), 2 * (1 + 4));
        assert!(text.lines().all(|l| l.contains("\"schema\":1")));
        let back = Inspection::read_jsonl(std::io::Cursor::new(buf)).unwrap();
        assert_eq!(back, vec![a, b]);
        assert!(Inspection::read_jsonl(std::io::Cursor::new(text.replace("\"schema\":1", "\"schema\":2"))).is_err());
    }

    #[test]
    fn collector_bytes_do_not_grow_with_the_dataset() {
        let state = |n| {
            let mut m = Synth { d: 6, ticks: 2, glu: true, seed: 2, sink_coord: None };
            let ds: Vec<_> = data(n).into_iter().map(|mut x| { x.tag.label = "label".into(); x }).collect();
            inspect(&mut m, &ds, "t", &cfg(TickSelect::Last)).unwrap().cost
        };
        let (small, big) = (state(50), state(2000));
        assert_eq!(small.state_bytes, big.state_bytes);
        // README rule 6: a budget, not just a comparison.
        let (d, k, bins) = (6u64, 4u64, 8u64);
        // Health of the `z` layer and the GLU gate: fixed by the width.
        let health = 2 * HealthAcc::new("z", 6, HealthConfig::default()).bytes() as u64;
        let budget = d * (2 * k * (std::mem::size_of::<(f32, Exemplar)>() as u64 + 32) + bins * 8 + 80) + health;
        assert!(big.state_bytes <= budget, "{} > {budget}", big.state_bytes);
    }

    #[test]
    fn exemplar_index_moments_and_health_match_brute_force() {
        let ds = data(45);
        let mut m = Synth { d: 5, ticks: 2, glu: true, seed: 8, sink_coord: Some(2) };
        let ins = inspect(&mut m, &ds, "t", &cfg(TickSelect::Last)).unwrap();
        for (n, rec) in ins.neurons.iter().enumerate() {
            for e in rec.pos.iter().chain(&rec.neg) { assert_eq!(e.index + 1000, e.id); }
            let vals: Vec<f64> = (0..45u64).map(|i| m.state(i, 1, n).0 as f64).collect();
            let ms = vals.iter().map(|v| v * v).sum::<f64>() / 45.0;
            assert!((rec.mean_sq as f64 - ms).abs() < 1e-5 * ms.max(1.0));
            assert_eq!(rec.zero_frac, 0.0);
        }
        // States in first-seen order: the probe's layer, then the gate.
        let names: Vec<&str> = ins.health.iter().map(|h| h.name.as_str()).collect();
        assert_eq!(names, ["z", GATE_STATE]);
        let z = &ins.health[0];
        assert_eq!((z.sink_coord, z.rows, z.width), (2, 45, 5));
        assert_eq!((ins.layers[0].coord, ins.layers[0].share), (z.sink_coord, z.sink_share));
        let gate = &ins.health[1];
        assert!(gate.sat_frac.is_some() && z.sat_frac.is_none());
        // The same z rows through a standalone accumulator give the same health.
        let mut acc = HealthAcc::new("z", 5, HealthConfig::default());
        for i in 0..45u64 { acc.observe_row(&(0..5).map(|n| m.state(i, 1, n).0).collect::<Vec<_>>()); }
        assert_eq!(&acc.finish(), z);
        let hm = ins.health_metrics();
        assert_eq!(hm["neurons/z/sink_coord"], 2.0);
        assert!(hm.contains_key("neurons/glu_gate/sat_frac") && hm.contains_key("neurons/z/erank"));
        assert!(ins.summary(1).contains("health z"));
    }

    #[test]
    fn sketch_round_trips_an_inspection() {
        let ds = data(39);
        let mut m = Synth { d: 4, ticks: 3, glu: true, seed: 12, sink_coord: Some(1) };
        let mut c = cfg(TickSelect::MostCertain);
        c.top_k = 50; // more slots than inputs: empty slots at the end
        let ins = inspect(&mut m, &ds, "t", &c).unwrap();
        let sk = ins.to_sketch(500, [7; 32], "z").unwrap();
        assert_eq!(sk.index_bits, 30, "ticks up to 3 need 2 position bits");
        let bytes = sk.encode().unwrap();
        let back = crate::sketch::Sketch::decode(&bytes).unwrap();
        assert_eq!(back, sk);
        let l = &back.layers[0];
        assert_eq!(l.n_units(), 4);
        for (u, rec) in ins.neurons.iter().enumerate() {
            for (j, e) in rec.pos.iter().enumerate() {
                assert_eq!(crate::sketch::unpack_idx(l.pos_idx[u * 50 + j], 30), Some((e.index as u32, e.tick)));
                let v = crate::sketch::f16_value(l.pos_val[u * 50 + j]);
                assert!((v - e.value).abs() <= 1e-3 * e.value.abs().max(1e-2), "{v} vs {}", e.value);
            }
            assert_eq!(rec.pos.len(), 39);
            assert_eq!(l.pos_idx[u * 50 + 49], crate::sketch::EMPTY);
            assert_eq!(&l.stats[u * 4..u * 4 + 4], &[rec.mean, rec.mean_sq, rec.sink_share, rec.zero_frac]);
            assert_eq!(l.hist[u * 8..u * 8 + 8].iter().map(|&x| x as u64).collect::<Vec<_>>(), rec.hist.counts);
            assert_eq!(&l.regimes[u * 4..u * 4 + 4], &rec.regimes.unwrap().map(|x| x as u32));
        }
        assert_eq!(back.sinks.len(), ins.layers.len());
        assert_eq!(back.r, 0, "the synthetic layout has no readers");
    }

    #[test]
    fn bad_input_is_an_error_not_a_record() {
        let mut m = Synth { d: 3, ticks: 2, glu: false, seed: 1, sink_coord: None };
        assert!(inspect(&mut m, &data(10), "t", &cfg(TickSelect::At(3))).is_err());
        assert!(inspect(&mut m, &data(10), "t", &Config { top_k: 0, ..cfg(TickSelect::Last) }).is_err());
        assert!(inspect(&mut m, &[], "t", &cfg(TickSelect::Last)).is_err());
    }
}
