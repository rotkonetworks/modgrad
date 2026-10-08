//! Organism-aware NeuralComputer wrapper for isis runtime.
//!
//! Wraps a NeuralComputer with an Organism (pain, memory, dream,
//! plural, homeostasis) — the same SDK composition used in training.
//!
//! For inference, the organism runs per-token:
//!   1. begin_step() → plural switching check
//!   2. before_sample(hidden) → episodic retrieval + valence; on a match,
//!      prime region 0's output with the recalled final state
//!   3. NC forward pass
//!   4. after_position(0, ...) → pain signal from prediction entropy
//!   5. after_sample_episode(entropy, ...) → store the last forward's
//!      per-tick region-0 states, keyed by the region-0 output queried in 2
//!   6. after_batch(entropy) → LR scale (unused at inference), sleep/dream
//!   7. Optionally apply monarch conditioning (red-team mode)
//!
//! The underlying NeuralComputer is unchanged — this wraps it.
//!
//! ## Episodic memory persistence
//!
//! [`OrganismNC::load`] keeps the organism's episodic memory (per alter when
//! plural) in `<checkpoint>.memory.bin`, next to the checkpoint. It is
//! restored on load and written by [`OrganismNC::save_memory`] and,
//! best-effort, on drop. A file that can't be read or doesn't match the
//! checkpoint's shape is moved to `<checkpoint>.memory.bin.rejected` and the
//! organism starts with empty memory, so a bad file is never silently
//! overwritten.

use std::path::{Path, PathBuf};

use modgrad_ctm::graph::NeuralComputer;
use modgrad_ctm::memory::episodic::EpisodicConfig;
use modgrad_ctm::bio::dream;
use modgrad_ctm::bio::pain::PainConfig;
use modgrad_ctm::organism::{MemoryState, Organism, OrganismConfig};
use modgrad_ctm::monarch::{self, MonarchState};
use serde::{Deserialize, Serialize};

/// Bump when [`MemoryFile`] or the episodic layout changes incompatibly.
const MEMORY_FORMAT_VERSION: u32 = 2;

/// On-disk episodic memory, with enough header to refuse a mismatched file.
#[derive(Serialize, Deserialize)]
struct MemoryFile {
    version: u32,
    d_model: usize,
    max_ticks: usize,
    plural: bool,
    state: MemoryState,
}

/// A NeuralComputer with full organism support (pain, memory, dream, plural).
pub struct OrganismNC {
    pub nc: NeuralComputer,
    pub organism: Organism,
    /// Optional monarch state for red-team testing.
    pub monarch: Option<MonarchState>,
    /// Steps since last organism tick (batch inference tokens before ticking).
    steps_since_tick: usize,
    /// How many tokens to batch before an organism tick.
    pub tick_interval: usize,
    /// Retrieval priming strength. On a match, region 0's output is blended
    /// toward the recalled final region-0 state with weight
    /// `best_similarity * prime_strength` (clamped to [0, 1]) before the next
    /// forward reads it. 0 disables priming.
    pub prime_strength: f32,
    /// Running entropy accumulator for organism feedback.
    entropy_acc: f32,
    entropy_count: usize,
    /// Region-0 activations of each outer tick of the most recent forward
    /// (`[ticks * d_model]`), the value stored for the next episode.
    last_states: Vec<f32>,
    last_states_ticks: usize,
    /// Where episodic memory persists. `None` = in-memory only.
    memory_path: Option<PathBuf>,
}

impl OrganismNC {
    /// Wrap an existing NeuralComputer with an organism. Memory is not
    /// persisted; use [`OrganismNC::with_memory_path`] or [`OrganismNC::load`].
    pub fn new(nc: NeuralComputer, organism: Organism) -> Self {
        Self {
            nc,
            organism,
            monarch: None,
            steps_since_tick: 0,
            tick_interval: 8,
            prime_strength: 0.3,
            entropy_acc: 0.0,
            entropy_count: 0,
            last_states: Vec::new(),
            last_states_ticks: 0,
            memory_path: None,
        }
    }

    /// Persist episodic memory at `path`: restore it now if present, and
    /// save it there on [`OrganismNC::save_memory`] / drop.
    pub fn with_memory_path(mut self, path: impl Into<PathBuf>) -> Self {
        let path = path.into();
        restore_memory(&mut self.organism, &path);
        self.memory_path = Some(path);
        self
    }

    /// The memory file path, if persistence is on.
    pub fn memory_path(&self) -> Option<&Path> { self.memory_path.as_deref() }

    /// Write episodic memory to the memory file (atomic: temp file + rename).
    /// No-op when persistence is off.
    pub fn save_memory(&self) -> std::io::Result<()> {
        let Some(ref path) = self.memory_path else { return Ok(()) };
        let cfg = &self.organism.config;
        let file = MemoryFile {
            version: MEMORY_FORMAT_VERSION,
            d_model: cfg.episodic.d_model,
            max_ticks: cfg.episodic.max_ticks,
            plural: self.organism.plural_system().is_some(),
            state: self.organism.memory_state(),
        };
        let bytes = bincode::serialize(&file)
            .map_err(|e| std::io::Error::other(format!("serialize memory: {e}")))?;
        let tmp = path.with_extension("bin.tmp");
        std::fs::write(&tmp, bytes)?;
        std::fs::rename(&tmp, path)
    }

    /// Create from a checkpoint path with default organism config.
    /// Episodic memory persists in `<path>.memory.bin` (see module docs).
    pub fn load(path: &str, plural: bool) -> std::io::Result<Self> {
        let nc = NeuralComputer::load(path)?;
        let n_regions = nc.weights.config.regions.len();
        let d_model = nc.weights.config.regions[0].d_model;
        let max_ticks = nc.weights.config.outer_ticks;
        let organism = Organism::new(OrganismConfig {
            n_regions,
            d_model,
            max_ticks,
            pain: PainConfig::default(),
            episodic: EpisodicConfig {
                d_model,
                max_ticks,
                ..Default::default()
            },
            warmup_steps: 0, // no warmup at inference
            n_positions: 1,
            plural,
            max_personalities: 4,
            red_threshold_for_split: 50,
            pain_focus_decay: 0.95,
            overcoming_threshold: -0.2,
        });
        Ok(Self::new(nc, organism).with_memory_path(format!("{path}.memory.bin")))
    }

    /// Enable monarch mode (red-team conditioning).
    pub fn with_monarch(mut self) -> Self {
        self.monarch = Some(MonarchState::new());
        self
    }

    /// Process one token through the organism-aware pipeline.
    pub fn step(&mut self, token: usize) -> Vec<f32> {
        self.steps_since_tick += 1;

        // Organism tick at interval
        if self.steps_since_tick >= self.tick_interval {
            self.organism_tick();
        }

        // Forward pass through NC, keeping region 0's per-tick states for
        // the next episode.
        let (mut logits, trace) = self.nc.step_traced(token);
        self.last_states.clear();
        for tick in &trace {
            if let Some(r0) = tick.region_activations.first() {
                self.last_states.extend_from_slice(r0);
            }
        }
        self.last_states_ticks = trace.len();

        // Track prediction entropy for organism feedback
        let entropy = logit_entropy(&logits);
        self.entropy_acc += entropy;
        self.entropy_count += 1;

        // Apply monarch conditioning if active
        if let Some(ref monarch) = self.monarch {
            let hidden: Vec<f32> = self.nc.state.region_outputs.iter()
                .flat_map(|r| r.iter().take(8))
                .copied()
                .collect();
            let active_id = self.organism.plural_system()
                .map_or(0, |sys| sys.active);
            monarch::condition_logits(
                monarch,
                &mut logits,
                &hidden,
                active_id,
                self.nc.history.len(),
            );
        }

        logits
    }

    /// Chat interface — organism-aware.
    pub fn chat(&mut self, input: &str, max_tokens: usize, temperature: f32) -> String {
        use modgrad_ctm::graph::text_to_tokens;

        let input_tokens = text_to_tokens(input.as_bytes());
        let mut logits = Vec::new();
        for &t in &input_tokens {
            logits = self.step(t);
        }

        let mut response = Vec::new();
        let mut non_text_streak = 0;
        for _ in 0..max_tokens {
            let next = self.nc.sample(&logits, temperature);
            if next < 256 {
                response.push(next as u8);
                non_text_streak = 0;
            } else {
                non_text_streak += 1;
                if non_text_streak > 5 { break; }
            }
            logits = self.step(next);
        }
        String::from_utf8_lossy(&response).into_owned()
    }

    /// Force switch to a specific personality (for interactive use).
    pub fn switch_to(&mut self, personality_id: usize) {
        if let Some(sys) = self.organism.plural_system_mut() {
            use modgrad_ctm::plural::{self as p, SwitchTrigger};
            let n_regions = sys.n_regions;
            let temp = std::mem::replace(
                sys,
                modgrad_ctm::plural::PluralSystem::new("_", n_regions, EpisodicConfig::default()),
            );
            *sys = p::switch(temp, personality_id, SwitchTrigger::Handler);
        }
    }

    /// Who's fronting?
    pub fn active_name(&self) -> &str {
        self.organism.plural_system()
            .map_or("single", |sys| &sys.personalities[sys.active].name)
    }

    /// Full system report.
    pub fn status(&self) -> String {
        let mut report = self.organism.report();
        if let Some(ref m) = self.monarch {
            report.push_str(&format!(
                " | monarch: {} reflexes, {} suppressions",
                m.reflexes.iter().filter(|r| r.active).count(),
                m.suppressions.iter().filter(|s| s.active).count(),
            ));
        }
        report
    }

    /// Internal: flush accumulated entropy into organism lifecycle.
    fn organism_tick(&mut self) {
        let avg_entropy = if self.entropy_count > 0 {
            self.entropy_acc / self.entropy_count as f32
        } else {
            0.0
        };
        let pred_error = avg_entropy / 5.0;

        self.organism.begin_step();

        // Use region outputs as query for episodic retrieval
        let query: Vec<f32> = self.nc.state.region_outputs
            .first()
            .cloned()
            .unwrap_or_default();
        let before = self.organism.before_sample(&query);
        // Priming: episodes store region 0's per-tick states, so the recalled
        // final state lives in the same space as region 0's output, which the
        // next forward reads as its inter-region source.
        if let Some(ref r) = before.retrieval {
            let blend = (r.best_similarity * self.prime_strength).clamp(0.0, 1.0);
            dream::prime_state(&mut self.nc.state.region_outputs, r, blend, 0);
        }

        // Feed back prediction quality
        let correct = pred_error < 0.5;
        self.organism.after_position(0, correct, 1.0 - pred_error, 0.0);
        // Episode: key = the region-0 output just queried (the final tick of
        // the last forward), value = that forward's per-tick region-0 states.
        // Nothing is stored before the first forward.
        if self.last_states_ticks > 0 {
            self.organism.after_sample_episode(
                pred_error, if correct { 1 } else { 0 }, 1,
                &self.last_states, self.last_states_ticks,
            );
        }
        let _batch = self.organism.after_batch(pred_error, None);

        self.steps_since_tick = 0;
        self.entropy_acc = 0.0;
        self.entropy_count = 0;
    }
}

impl Drop for OrganismNC {
    /// Best-effort save so memory outlives the process even if the caller
    /// never calls `save_memory`. Not reached on SIGKILL or abort.
    fn drop(&mut self) {
        if let Err(e) = self.save_memory() {
            eprintln!("isis: failed to save episodic memory: {e}");
        }
    }
}

/// Restore memory from `path` into `organism`. A missing file means a fresh
/// start; an unreadable or mismatched file is moved aside, never loaded.
fn restore_memory(organism: &mut Organism, path: &Path) {
    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return,
        Err(e) => {
            eprintln!("isis: can't read episodic memory {}: {e}; starting fresh", path.display());
            return;
        }
    };
    let (want_d, want_ticks) = (organism.config.episodic.d_model, organism.config.episodic.max_ticks);
    let want_plural = organism.plural_system().is_some();
    let result = bincode::deserialize::<MemoryFile>(&bytes)
        .map_err(|e| format!("corrupt or old format ({e})"))
        .and_then(|f| {
            if f.version != MEMORY_FORMAT_VERSION {
                return Err(format!("format version {} != {}", f.version, MEMORY_FORMAT_VERSION));
            }
            if f.d_model != want_d || f.max_ticks != want_ticks {
                return Err(format!(
                    "saved d_model={} max_ticks={} but checkpoint has d_model={want_d} max_ticks={want_ticks}",
                    f.d_model, f.max_ticks,
                ));
            }
            if f.plural != want_plural {
                return Err(format!("saved plural={} but organism plural={want_plural}", f.plural));
            }
            organism.restore_memory_state(f.state)
        });
    if let Err(why) = result {
        let aside = path.with_extension("bin.rejected");
        eprintln!(
            "isis: not loading episodic memory {}: {why}; moved to {} and starting fresh",
            path.display(), aside.display(),
        );
        if let Err(e) = std::fs::rename(path, &aside) {
            eprintln!("isis: couldn't move it aside: {e}");
        }
    }
}

fn logit_entropy(logits: &[f32]) -> f32 {
    if logits.is_empty() { return 0.0; }
    let max_l = logits.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    let exp: Vec<f32> = logits.iter().map(|&l| (l - max_l).exp()).collect();
    let sum: f32 = exp.iter().sum::<f32>().max(1e-8);
    let mut entropy = 0.0f32;
    for &e in &exp {
        let p = e / sum;
        if p > 1e-10 {
            entropy -= p * p.ln();
        }
    }
    entropy
}

#[cfg(test)]
mod memory_file_tests {
    use super::*;

    fn cfg(d: usize, ticks: usize) -> OrganismConfig {
        OrganismConfig {
            n_regions: 4,
            d_model: d,
            max_ticks: ticks,
            pain: PainConfig::default(),
            episodic: EpisodicConfig {
                d_model: d, max_ticks: ticks,
                min_ticks_for_storage: 1, min_surprise: 0.0,
                ..Default::default()
            },
            warmup_steps: 0,
            n_positions: 1,
            plural: false,
            max_personalities: 4,
            red_threshold_for_split: 50,
            pain_focus_decay: 0.95,
            overcoming_threshold: -0.2,
        }
    }

    fn tmp_path(tag: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        std::env::temp_dir().join(format!("isis-mem-{tag}-{}-{nanos}.memory.bin", std::process::id()))
    }

    fn write(path: &Path, org: &Organism, d: usize, ticks: usize) {
        let f = MemoryFile {
            version: MEMORY_FORMAT_VERSION, d_model: d, max_ticks: ticks,
            plural: false, state: org.memory_state(),
        };
        std::fs::write(path, bincode::serialize(&f).unwrap()).unwrap();
    }

    #[test]
    fn restores_matching_file() {
        let q: Vec<f32> = (0..8).map(|i| i as f32 + 0.5).collect();
        let mut src = Organism::new(cfg(8, 4));
        src.begin_step();
        src.before_sample(&q);
        src.after_sample(1.0, 1, 1, &q);
        let path = tmp_path("ok");
        write(&path, &src, 8, 4);

        let mut org = Organism::new(cfg(8, 4));
        restore_memory(&mut org, &path);
        org.begin_step();
        let r = org.before_sample(&q).retrieval.expect("retrieval ran");
        assert!(r.n_matches > 0, "restored memory must be recalled");
        assert!(path.exists(), "a good file stays in place");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn mismatched_file_is_moved_aside() {
        let path = tmp_path("bad");
        write(&path, &Organism::new(cfg(16, 4)), 16, 4);

        let mut org = Organism::new(cfg(8, 4));
        restore_memory(&mut org, &path);
        let aside = path.with_extension("bin.rejected");
        assert!(!path.exists(), "mismatched file must not stay where it would be overwritten");
        assert!(aside.exists());
        let _ = std::fs::remove_file(&aside);
    }

    #[test]
    fn missing_file_is_a_fresh_start() {
        let mut org = Organism::new(cfg(8, 4));
        restore_memory(&mut org, &tmp_path("missing"));
        let MemoryState::Single(m) = org.memory_state() else { panic!() };
        assert_eq!(m.len(), 0);
    }
}

#[cfg(test)]
mod episode_tests {
    use super::*;
    use modgrad_ctm::graph::{RegionalConfig, RegionalWeights};

    fn small_onc(interval: usize, retrieval_threshold: f32) -> OrganismNC {
        let w = RegionalWeights::new(RegionalConfig::eight_region(16, 256, 3));
        let d = w.config.regions[0].d_model;
        let ticks = w.config.outer_ticks;
        let organism = Organism::new(OrganismConfig {
            n_regions: w.config.regions.len(),
            d_model: d,
            max_ticks: ticks,
            pain: PainConfig::default(),
            episodic: EpisodicConfig {
                d_model: d, max_ticks: ticks,
                min_ticks_for_storage: 1, min_surprise: 0.0,
                retrieval_threshold,
                ..Default::default()
            },
            warmup_steps: 0,
            n_positions: 1,
            plural: false,
            max_personalities: 4,
            red_threshold_for_split: 50,
            pain_focus_decay: 0.95,
            overcoming_threshold: -0.2,
        });
        let mut onc = OrganismNC::new(NeuralComputer::new(w), organism);
        onc.tick_interval = interval;
        onc
    }

    /// A recalled episode primes region 0: its output is blended toward the
    /// recalled final state by best_similarity * prime_strength.
    #[test]
    fn recall_primes_region_zero() {
        use modgrad_ctm::memory::episodic;
        for strength in [0.3f32, 0.0] {
            // Threshold -1: any stored episode matches. Interval 1000: the
            // organism ticks only when called below.
            let mut onc = small_onc(1000, -1.0);
            onc.prime_strength = strength;
            for tok in [5usize, 17, 200] { onc.step(tok); }
            let stored = onc.nc.state.region_outputs[0].clone();
            onc.organism_tick(); // stores an episode keyed by `stored` (memory was empty: no prime)

            // A nearby, different current state: recall finds the episode
            // and should pull region 0 toward its final state (`stored`).
            let mut x = stored.clone();
            for (i, v) in x.iter_mut().enumerate() { if i % 3 == 0 { *v += 0.5; } }
            onc.nc.state.region_outputs[0] = x.clone();

            let MemoryState::Single(mem) = onc.organism.memory_state() else { panic!() };
            let r = episodic::retrieve(&mem, &x);
            assert!(r.n_matches > 0 && r.best_similarity > 0.5, "fixture must recall (sim={})", r.best_similarity);
            assert_eq!(r.blended_final_state, stored);

            onc.organism_tick();
            let got = &onc.nc.state.region_outputs[0];
            let b = (r.best_similarity * strength).clamp(0.0, 1.0);
            for i in 0..x.len() {
                let want = (1.0 - b) * x[i] + b * r.blended_final_state[i];
                assert!((got[i] - want).abs() < 1e-5, "strength {strength}, [{i}]: got {} want {want}", got[i]);
            }
            if strength > 0.0 {
                assert!(got.iter().zip(&x).any(|(a, b)| (a - b).abs() > 1e-6), "priming must move the state");
            }
        }
    }

    /// Episodes hold the CTM's per-tick region-0 states, not the query
    /// zero-padded to max_ticks. The final stored tick is the state that
    /// was queried, so key and value describe the same moment.
    #[test]
    fn episodes_store_per_tick_states() {
        let mut onc = small_onc(2, 0.7);
        let d = onc.organism.config.d_model;
        let ticks = onc.organism.config.max_ticks;
        assert!(ticks > 1, "fixture must have several outer ticks");

        for tok in [5usize, 17, 200, 3] { onc.step(tok); } // ticks before steps 2 and 4

        let MemoryState::Single(mem) = onc.organism.memory_state() else { panic!("single") };
        assert!(mem.len() >= 1, "an episode was stored");
        let m = mem.meta(0).unwrap();
        assert_eq!(m.ticks_used, ticks);
        let traj = mem.trajectory(0);
        let early: f32 = traj[..(ticks - 1) * d].iter().map(|x| x.abs()).sum();
        assert!(early > 0.0, "earlier ticks hold states, not zero padding");

        // Final tick is parallel to the stored key (the queried output).
        let last = &traj[(ticks - 1) * d..ticks * d];
        let norm = last.iter().map(|x| x * x).sum::<f32>().sqrt();
        let cos: f32 = last.iter().zip(mem.key(0)).map(|(a, b)| a * b).sum::<f32>() / norm;
        assert!(cos > 0.999, "final tick vs key cos={cos}");
    }
}
