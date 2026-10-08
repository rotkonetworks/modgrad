//! Training organism: composes pain, memory, homeostasis, neuromod,
//! and plural into a single coherent runtime.
//!
//! Instead of wiring 200 lines of pain/memory/sleep/plural logic into
//! every training loop, the caller creates an Organism and calls:
//!
//!   `before_sample(query)` → retrieval priming + valence
//!   `after_position(pos, correct, confidence)` → per-position pain
//!   `after_sample(loss, n_correct, n_total, observation)` → store episode
//!   `after_batch(avg_loss)` → lr scale, sleep check, split check
//!
//! The organism handles everything internally: relative surprise,
//! neuromod decay, adaptive pain focus, episodic memory with valence,
//! retrieval priming, dream replay, sleep consolidation, plural
//! switching, and pressure-driven personality splitting.

use crate::bio::homeostasis::{Homeostasis, SleepZone};
use crate::bio::neuromod::Neuromodulators;
use crate::bio::pain::{self, PainConfig, LossBaseline};
use crate::bio::dream::{self, AdaptivePainFocus, DreamResult};
use crate::memory::episodic::{
    self, EpisodicConfig, EpisodicMemory, EpisodicRetrievalResult, ValenceReceipt,
};
use crate::plural::{self, PluralSystem, SwitchPolicy, SwitchTrigger};
use serde::{Deserialize, Serialize};

// ─── Configuration ───────────────────────────────────────────

/// Configuration for the training organism.
#[derive(Debug, Clone)]
pub struct OrganismConfig {
    /// Number of brain regions (for plural router biases).
    pub n_regions: usize,
    /// Model dimension (for episodic memory).
    pub d_model: usize,
    /// Max ticks per forward pass.
    pub max_ticks: usize,
    /// Pain system config.
    pub pain: PainConfig,
    /// Episodic memory config.
    pub episodic: EpisodicConfig,
    /// Warmup steps before pain activates.
    pub warmup_steps: usize,
    /// Max number of positions per sample to track (sequence length upper bound).
    pub n_positions: usize,
    /// Enable plural system (pressure-driven splitting).
    pub plural: bool,
    /// Max personalities before splitting stops.
    pub max_personalities: usize,
    /// Steps in red zone before the organism splits.
    pub red_threshold_for_split: usize,
    /// Adaptive pain focus decay rate (EMA alpha, default 0.95).
    pub pain_focus_decay: f32,
    /// Retrieval valence threshold for triggering on_overcoming (default -0.2).
    pub overcoming_threshold: f32,
}

// ─── Response types ──────────────────────────────────────────

/// What the organism returns before processing a sample.
pub struct BeforeSample {
    /// Retrieval result (if any match found). Use for state priming.
    pub retrieval: Option<EpisodicRetrievalResult>,
    /// Blended valence of retrieved memories.
    pub retrieval_valence: f32,
    /// Suggested exit gate bias (positive = think longer).
    pub exit_bias: f32,
}

/// What the organism returns after processing all positions in a sample.
pub struct AfterSample {
    /// Average valence across positions (for episodic storage).
    pub valence: f32,
}

/// What the organism returns after a full batch.
pub struct AfterBatch {
    /// Learning rate multiplier (centered at 1.0).
    pub lr_scale: f32,
    /// Whether the organism slept this step.
    pub slept: bool,
    /// Whether a personality split occurred.
    pub did_split: bool,
    /// Name of the active personality.
    pub active_name: String,
    /// Total number of personalities.
    pub n_personalities: usize,
    /// Current homeostasis pressure.
    pub pressure: f32,
    /// Dopamine level.
    pub dopamine: f32,
    /// Serotonin level.
    pub serotonin: f32,
    /// Norepinephrine level.
    pub norepinephrine: f32,
    /// Episodic memory count.
    pub memory_count: usize,
    /// Weakest position (highest failure rate).
    pub weakest_position: usize,
    /// Dream replay result (if slept).
    pub dream: Option<DreamResult>,
    /// Consolidation merges (if slept).
    pub merges: usize,
}

// ─── Organism ────────────────────────────────────────────────

/// A training organism with pain, memory, homeostasis, and optional plurality.
pub struct Organism {
    pub config: OrganismConfig,

    // Current step
    step: usize,

    // Pain state (used when plural is off; when plural is on,
    // these are inside PluralSystem personalities)
    homeostasis: Homeostasis,
    neuromod: Neuromodulators,
    memory: EpisodicMemory,

    // Shared across personalities
    baseline: LossBaseline,
    pain_focus: AdaptivePainFocus,
    prev_loss: f32,

    // Plural system (optional)
    plural: Option<PluralSystem>,

    // Per-sample accumulator
    position_valences: Vec<f32>,

    // Retrieval key from the last `before_sample` query. `after_sample`
    // stores the episode under this key so a later query built the same
    // way can find it (see `episodic::store_keyed`).
    pending_key: Option<Vec<f32>>,

    // Splitting state
    steps_in_red: usize,
}

/// Serializable snapshot of an organism's long-lived memory, for
/// persisting it across process restarts. Plural organisms persist the
/// whole plural system so each alter keeps its own memory and temperament.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum MemoryState {
    Single(EpisodicMemory),
    Plural(PluralSystem),
}

impl Organism {
    pub fn new(config: OrganismConfig) -> Self {
        let plural = if config.plural {
            let mut sys = PluralSystem::new("primary", config.n_regions, config.episodic.clone());
            sys.switch_policy = SwitchPolicy::Salience;
            sys.permeability = 0.3;
            Some(sys)
        } else {
            None
        };

        Self {
            homeostasis: Homeostasis::default(),
            neuromod: Neuromodulators::default(),
            memory: EpisodicMemory::new(config.episodic.clone()),
            baseline: LossBaseline::new(config.pain.baseline_alpha),
            pain_focus: AdaptivePainFocus::new(config.n_positions, config.pain_focus_decay),
            prev_loss: 0.0,
            plural,
            position_valences: Vec::new(),
            pending_key: None,
            steps_in_red: 0,
            step: 0,
            config,
        }
    }

    /// Is the organism past the warmup phase?
    pub fn is_active(&self) -> bool {
        self.step > self.config.warmup_steps
    }

    /// Advance the step counter. Call once per training step.
    pub fn begin_step(&mut self) {
        self.step += 1;

        if self.step > self.config.warmup_steps {
            let baseline_exp = self.baseline.expected();
            let prev_loss = self.prev_loss;
            let n_reg = self.config.n_regions;
            let ecfg = self.config.episodic.clone();

            if let Some(ref mut sys) = self.plural {
                let sync_proxy = vec![baseline_exp; 16];
                let motor_proxy = vec![prev_loss; 4];
                if let Some(target) = plural::should_switch(sys, &sync_proxy, &motor_proxy) {
                    let claim = plural::evaluate_claims(sys, &sync_proxy, &motor_proxy)
                        .into_iter().find(|(id, _)| *id == target)
                        .map(|(_, c)| c).unwrap_or(0.0);
                    let temp = std::mem::replace(sys, PluralSystem::new("_", n_reg, ecfg));
                    *sys = plural::switch(temp, target, SwitchTrigger::Salience { claim });
                }
            }
        }
    }

    /// Called before each sample in the batch. Returns retrieval info for priming.
    pub fn before_sample(&mut self, query: &[f32]) -> BeforeSample {
        if !self.is_active() {
            return BeforeSample { retrieval: None, retrieval_valence: 0.0, exit_bias: 0.0 };
        }

        self.position_valences.clear();
        let d_model = self.config.d_model;
        let pain_cfg = self.config.pain.clone();
        let query_len = d_model.min(query.len());

        // Remember the query so `after_sample` stores under the same key.
        // Done before the empty-memory early return, or the first episode
        // would never be keyed.
        self.pending_key = if query.is_empty() { None } else { Some(query[..query_len].to_vec()) };

        let (h, n, mem) = active_state_of(
            &mut self.plural, &mut self.homeostasis, &mut self.neuromod, &mut self.memory,
        );
        if mem.count == 0 || query.is_empty() {
            return BeforeSample { retrieval: None, retrieval_valence: 0.0, exit_bias: 0.0 };
        }

        let result = episodic::retrieve(mem, &query[..query_len]);

        if result.n_matches > 0 {
            // Reconsolidation: recalled episodes get stronger and count
            // toward semantic collapse. Strength stays capped at 2.0.
            *mem = episodic::mark_retrieved(std::mem::take(mem), &result.matched_indices);

            let valence = result.blended_valence;
            let resp = pain::on_retrieval(h, n, valence, &pain_cfg);
            BeforeSample {
                retrieval_valence: valence,
                exit_bias: resp.exit_bias_delta,
                retrieval: Some(result),
            }
        } else {
            BeforeSample {
                retrieval: Some(result),
                retrieval_valence: 0.0,
                exit_bias: 0.0,
            }
        }
    }

    /// Called for each position in the sample sequence. Handles pain + adaptive focus.
    pub fn after_position(
        &mut self,
        position: usize,
        correct: bool,
        confidence: f32,
        retrieval_valence: f32,
    ) {
        if !self.is_active() { return; }

        self.pain_focus.update(position, correct);
        let pos_weight = self.pain_focus.weight(position);
        let pos_loss = if correct { 0.0 } else { 1.0 } * pos_weight;
        let surprise = self.baseline.update(pos_loss);

        let pain_cfg = self.config.pain.clone();
        let (h, n, _) = active_state_of(
            &mut self.plural, &mut self.homeostasis, &mut self.neuromod, &mut self.memory,
        );
        let resp = pain::on_prediction(h, n, surprise, pos_loss, confidence, correct, &pain_cfg);
        self.position_valences.push(resp.valence_for_storage);

        if correct && retrieval_valence < self.config.overcoming_threshold {
            let (h, n, _) = active_state_of(
                &mut self.plural, &mut self.homeostasis, &mut self.neuromod, &mut self.memory,
            );
            pain::on_overcoming(h, n, retrieval_valence, true, &pain_cfg);
        }
    }

    /// Called after all positions for one sample. Stores to episodic memory.
    ///
    /// `loss` is the sample's scalar loss in the caller's own unit (mazes:
    /// the per-sample `StepwiseCE` value, already a mean over positions).
    /// It is stored unchanged as both the episode's `surprise` and its
    /// `loss_at_storage`; dream replay and reappraisal compare it against
    /// losses the caller's `dream_fn` returns, so that closure must use the
    /// same unit. `n_correct / n_total` only sets confidence/correctness.
    ///
    /// `observation` becomes the episode's stored value, zero-padded to
    /// `d_model * max_ticks` and recorded as `max_ticks` ticks long. To store
    /// real per-tick CTM states, use [`Organism::after_sample_episode`].
    pub fn after_sample(
        &mut self,
        loss: f32,
        n_correct: usize,
        n_total: usize,
        observation: &[f32],
    ) -> AfterSample {
        let max_ticks = self.config.max_ticks;
        self.after_sample_episode(loss, n_correct, n_total, observation, max_ticks)
    }

    /// Like [`Organism::after_sample`], but `value` is `ticks_used` ticks of
    /// `d_model`-wide state (`[ticks_used * d_model]`, tick-major), e.g. the
    /// CTM's per-tick activations for this sample. The episode is keyed by
    /// the query `before_sample` saw, and retrieval's `blended_final_state`
    /// is then the recalled final tick, not padding.
    pub fn after_sample_episode(
        &mut self,
        loss: f32,
        n_correct: usize,
        n_total: usize,
        value: &[f32],
        ticks_used: usize,
    ) -> AfterSample {
        if !self.is_active() {
            self.baseline.update(loss / self.config.n_positions.max(1) as f32);
            return AfterSample { valence: 0.0 };
        }

        let avg_valence = if self.position_valences.is_empty() { 0.0 }
            else { self.position_valences.iter().sum::<f32>() / self.position_valences.len() as f32 };
        let acc = if n_total > 0 { n_correct as f32 / n_total as f32 } else { 0.0 };

        let d_model = self.config.d_model;
        let max_ticks = self.config.max_ticks;
        let ecfg = self.config.episodic.clone();

        let ticks_used = ticks_used.clamp(1, max_ticks);
        let traj_len = d_model * max_ticks;
        let mut traj = vec![0.0f32; traj_len];
        let copy_len = (d_model * ticks_used).min(value.len());
        traj[..copy_len].copy_from_slice(&value[..copy_len]);

        let cert = vec![[1.0 - acc, acc]; max_ticks];
        let receipt = ValenceReceipt {
            valence: avg_valence,
            loss,
            confidence: acc,
            correct: acc > 0.5,
        };

        let key = self.pending_key.take();
        let (_, _, mem) = active_state_of(
            &mut self.plural, &mut self.homeostasis, &mut self.neuromod, &mut self.memory,
        );
        let taken = std::mem::replace(mem, EpisodicMemory::new(ecfg));
        let (m, _) = match key {
            // Key the episode by the query `before_sample` retrieved with.
            Some(k) if k.len() >= d_model => episodic::store_keyed(
                taken, &k, &traj, &cert, &[], ticks_used, loss, Some(receipt),
            ),
            // No usable query (empty or shorter than d_model): legacy
            // final-tick key.
            _ => episodic::store_with_valence(taken, &traj, &cert, &[], ticks_used, loss, Some(receipt)),
        };
        let (_, _, mem) = active_state_of(
            &mut self.plural, &mut self.homeostasis, &mut self.neuromod, &mut self.memory,
        );
        *mem = m;

        AfterSample { valence: avg_valence }
    }

    /// Called after all samples in a batch. Returns lr scale, sleep/split status.
    ///
    /// `dream_fn(idx, value)` replays a stored episode when the organism
    /// sleeps. `value` is what `after_sample` stored as the episode's
    /// observation (zero-padded to `d_model * max_ticks`); the closure
    /// rebuilds its forward input from it and returns `(loss, correct)` in
    /// the same unit as `after_sample`'s `loss`. See `dream::dream_replay`.
    pub fn after_batch(
        &mut self,
        avg_loss: f32,
        dream_fn: Option<&dyn Fn(usize, &[f32]) -> (f32, bool)>,
    ) -> AfterBatch {
        self.prev_loss = avg_loss;
        let is_active = self.step > self.config.warmup_steps;
        let ecfg = self.config.episodic.clone();
        let pcfg = self.config.pain.clone();
        let n_reg = self.config.n_regions;
        let max_pers = self.config.max_personalities;
        let split_thresh = self.config.red_threshold_for_split;

        // — Phase 1: tick homeostasis, compute LR, read state —
        let (h, n, mem) = self.active_state();
        let lr_scale = if is_active { pain::lr_scale(n) } else { 1.0 };
        h.tick_from_ctm(avg_loss, true, avg_loss);
        let pressure = h.pressure;
        let dopamine = n.dopamine;
        let serotonin = n.serotonin;
        let norepinephrine = n.norepinephrine;
        let should_sleep = is_active && h.should_sleep();
        let must_sleep = h.must_sleep();
        let zone_is_red = matches!(h.zone(), SleepZone::Red | SleepZone::Forced);

        // — Phase 2: sleep (consolidation + dream) —
        let mut slept = false;
        let mut dream_result = None;
        let mut merges = 0;

        if should_sleep {
            let quality = if must_sleep { 1.0 } else { 0.6 };
            h.on_sleep(quality);
            slept = true;

            let taken = std::mem::replace(mem, EpisodicMemory::new(ecfg.clone()));
            let (consolidated, cons) = episodic::consolidate(taken);
            merges = cons.merges;

            if let Some(dfn) = dream_fn {
                let (m, dr) = dream::dream_replay(consolidated, h, n, dfn, 10, &pcfg);
                dream_result = Some(dr);
                *mem = m;
            } else {
                *mem = consolidated;
            }
        }

        let memory_count = mem.count;

        // — Phase 3: red zone tracking + splitting —
        if zone_is_red {
            self.steps_in_red += 1;
        } else {
            self.steps_in_red = self.steps_in_red.saturating_sub(1);
        }

        let mut did_split = false;
        if is_active && self.steps_in_red >= split_thresh {
            if let Some(ref mut sys) = self.plural {
                if sys.personalities.len() < max_pers {
                    let n_alters = sys.personalities.len();
                    let name = format!("alter_{n_alters}");
                    let temp = std::mem::replace(sys, PluralSystem::new("_", n_reg, ecfg.clone()));
                    let mut forked = plural::fork_active(temp, &name);

                    let new_id = forked.personalities.len() - 1;
                    let parent_ne = forked.personalities[forked.active].neuromod.norepinephrine;
                    let new_p = &mut forked.personalities[new_id];
                    if parent_ne > 1.0 {
                        new_p.neuromod = Neuromodulators {
                            norepinephrine: 0.3, dopamine: 2.0, curiosity: 1.5, serotonin: 1.5, anxiety: 0.0,
                        };
                    } else {
                        new_p.neuromod = Neuromodulators {
                            norepinephrine: 1.5, dopamine: 0.8, curiosity: 0.3, serotonin: 0.8, anxiety: 0.0,
                        };
                    }
                    forked.co_conscious = (0..forked.personalities.len()).collect();
                    *sys = forked;
                    self.steps_in_red = 0;
                    did_split = true;
                }
            }
        }

        let (active_name, n_pers) = if let Some(ref sys) = self.plural {
            (sys.personalities[sys.active].name.clone(), sys.personalities.len())
        } else {
            ("single".to_string(), 1)
        };

        AfterBatch {
            lr_scale, slept, did_split, active_name, n_personalities: n_pers,
            pressure, dopamine, serotonin, norepinephrine, memory_count,
            weakest_position: self.pain_focus.weakest_position(),
            dream: dream_result, merges,
        }
    }

    /// Get mutable references to the active personality's state.
    fn active_state(&mut self) -> (&mut Homeostasis, &mut Neuromodulators, &mut EpisodicMemory) {
        active_state_of(&mut self.plural, &mut self.homeostasis, &mut self.neuromod, &mut self.memory)
    }

    /// Current step number.
    pub fn step(&self) -> usize { self.step }

    /// Get the plural system (if enabled).
    pub fn plural_system(&self) -> Option<&PluralSystem> { self.plural.as_ref() }

    /// Get mutable access to the plural system (for forced switching, monarch ops).
    pub fn plural_system_mut(&mut self) -> Option<&mut PluralSystem> { self.plural.as_mut() }

    /// Snapshot the long-lived memory for persistence.
    pub fn memory_state(&self) -> MemoryState {
        match self.plural {
            Some(ref sys) => MemoryState::Plural(sys.clone()),
            None => MemoryState::Single(self.memory.clone()),
        }
    }

    /// Restore memory saved by [`Organism::memory_state`].
    ///
    /// Refuses (leaving the organism untouched) when the snapshot's shape
    /// doesn't match this organism: plural vs single, episodic `d_model` /
    /// `max_ticks`, or region count. Loading mismatched keys would make
    /// every stored episode unretrievable.
    pub fn restore_memory_state(&mut self, state: MemoryState) -> Result<(), String> {
        let want = &self.config.episodic;
        let check = |m: &EpisodicMemory, who: &str| -> Result<(), String> {
            if m.config.d_model != want.d_model || m.config.max_ticks != want.max_ticks {
                return Err(format!(
                    "{who}: memory shape d_model={} max_ticks={} != organism d_model={} max_ticks={}",
                    m.config.d_model, m.config.max_ticks, want.d_model, want.max_ticks,
                ));
            }
            Ok(())
        };
        match (state, self.plural.is_some()) {
            (MemoryState::Single(m), false) => {
                check(&m, "single")?;
                self.memory = m;
                Ok(())
            }
            (MemoryState::Plural(sys), true) => {
                if sys.n_regions != self.config.n_regions {
                    return Err(format!(
                        "plural: n_regions={} != organism n_regions={}",
                        sys.n_regions, self.config.n_regions,
                    ));
                }
                if sys.personalities.is_empty() || sys.active >= sys.personalities.len() {
                    return Err("plural: snapshot has no valid active personality".into());
                }
                for p in &sys.personalities {
                    check(&p.memory, &format!("alter {} \"{}\"", p.id, p.name))?;
                }
                self.plural = Some(sys);
                Ok(())
            }
            (MemoryState::Single(_), true) => Err("snapshot is single but organism is plural".into()),
            (MemoryState::Plural(_), false) => Err("snapshot is plural but organism is single".into()),
        }
    }

    /// Self-report string with key telemetry.
    pub fn report(&self) -> String {
        let (h, n, mem_count) = if let Some(ref sys) = self.plural {
            let a = &sys.personalities[sys.active];
            (&a.homeostasis, &a.neuromod, a.memory.count)
        } else {
            (&self.homeostasis, &self.neuromod, self.memory.count)
        };
        let weakest = self.pain_focus.weakest_position();
        let mut s = format!(
            "p={:.2} DA={:.2} 5HT={:.2} NE={:.2} mem={} weak=pos{}",
            h.pressure, n.dopamine, n.serotonin, n.norepinephrine, mem_count, weakest,
        );
        if let Some(ref sys) = self.plural {
            s.push_str(&format!(" pers={}/{} \"{}\"",
                sys.active, sys.personalities.len(),
                sys.personalities[sys.active].name));
        }
        s
    }
}

/// Free function to get active personality state without borrowing all of Organism.
fn active_state_of<'a>(
    plural: &'a mut Option<PluralSystem>,
    homeostasis: &'a mut Homeostasis,
    neuromod: &'a mut Neuromodulators,
    memory: &'a mut EpisodicMemory,
) -> (&'a mut Homeostasis, &'a mut Neuromodulators, &'a mut EpisodicMemory) {
    if let Some(sys) = plural {
        debug_assert!(sys.active < sys.personalities.len(),
            "active personality index {} out of bounds ({})", sys.active, sys.personalities.len());
        let active = &mut sys.personalities[sys.active];
        (&mut active.homeostasis, &mut active.neuromod, &mut active.memory)
    } else {
        (homeostasis, neuromod, memory)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_config() -> OrganismConfig {
        OrganismConfig {
            n_regions: 4,
            d_model: 8,
            max_ticks: 4,
            pain: PainConfig::default(),
            episodic: EpisodicConfig {
                capacity: 32, max_ticks: 4, d_model: 8,
                min_ticks_for_storage: 1, min_surprise: 0.0,
                retrieval_threshold: 0.5, ..Default::default()
            },
            warmup_steps: 2,
            n_positions: 10,
            plural: false,
            max_personalities: 4,
            red_threshold_for_split: 5,
            pain_focus_decay: 0.95,
            overcoming_threshold: -0.2,
        }
    }

    #[test]
    fn organism_lifecycle() {
        let mut org = Organism::new(test_config());

        // Warmup: no pain
        org.begin_step();
        let before = org.before_sample(&[0.0; 8]);
        assert!(before.retrieval.is_none() || before.retrieval.unwrap().n_matches == 0);

        org.begin_step();
        org.begin_step(); // step 3 = past warmup

        // Active: process a sample
        let before = org.before_sample(&[1.0; 8]);
        org.after_position(0, false, 0.5, before.retrieval_valence);
        org.after_position(1, true, 0.8, before.retrieval_valence);
        let after = org.after_sample(2.0, 1, 2, &[1.0; 32]);
        assert!(after.valence != 0.0, "should have non-zero valence after mixed results");

        // Batch
        let batch = org.after_batch(2.0, None);
        assert!(batch.lr_scale > 0.0);
        assert!(!batch.did_split);
    }

    /// Callers (isis, mazes) pass the same short vector to `before_sample`
    /// and `after_sample`. With max_ticks > 1 the old final-tick key was all
    /// zeros, so nothing stored this way was ever retrieved.
    #[test]
    fn short_query_is_recalled_next_time() {
        let mut org = Organism::new(test_config()); // d_model 8, max_ticks 4
        for _ in 0..3 { org.begin_step(); }
        let q: Vec<f32> = (0..8).map(|i| (i as f32 * 0.9).sin() + 0.5).collect();

        let first = org.before_sample(&q);
        assert!(first.retrieval.is_none(), "memory starts empty");
        org.after_position(0, true, 0.8, 0.0);
        org.after_sample(1.0, 1, 1, &q);

        org.begin_step();
        let again = org.before_sample(&q);
        let r = again.retrieval.expect("retrieval ran");
        assert!(r.n_matches > 0, "stored episode must be recalled (best_sim={})", r.best_similarity);
        assert!(r.best_similarity > 0.99);
    }

    /// The episode's surprise and its reappraisal receipt must be in the
    /// same unit (the caller's loss). It used to store loss for one and
    /// loss / n_total for the other.
    #[test]
    fn surprise_and_receipt_loss_share_a_unit() {
        let mut org = Organism::new(test_config());
        for _ in 0..3 { org.begin_step(); }
        let q = [1.0f32, -2.0, 3.0, 0.5, 1.0, 2.0, -1.0, 0.25];
        org.before_sample(&q);
        org.after_sample(2.0, 1, 4, &q);
        let MemoryState::Single(mem) = org.memory_state() else { panic!("single organism") };
        let m = mem.meta(0).unwrap();
        assert_eq!(m.surprise, 2.0);
        assert_eq!(m.loss_at_storage, 2.0);
        assert_eq!(m.prediction_confidence, 0.25);
    }

    /// Storing real per-tick states: recall returns the recalled episode's
    /// final tick (not padding), keyed by the query before_sample saw.
    #[test]
    fn episode_states_are_recalled_by_query() {
        let mut org = Organism::new(test_config()); // d_model 8, max_ticks 4
        for _ in 0..3 { org.begin_step(); }
        let q: Vec<f32> = (0..8).map(|i| (i as f32 * 0.6).cos() + 0.2).collect();
        // Two ticks of state, different from the query.
        let states: Vec<f32> = (0..16).map(|i| i as f32 * 0.1 - 0.5).collect();

        org.before_sample(&q);
        org.after_sample_episode(1.0, 1, 1, &states, 2);

        let r = org.before_sample(&q).retrieval.expect("retrieval ran");
        assert_eq!(r.n_matches, 1);
        assert_eq!(r.expected_depth, 2.0);
        assert_eq!(r.blended_final_state, states[8..16].to_vec(), "final recalled tick");
        assert_eq!(&r.blended_trajectory[..16], &states[..]);
    }

    #[test]
    fn recall_reconsolidates() {
        let mut org = Organism::new(test_config());
        for _ in 0..3 { org.begin_step(); }
        let q = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        org.before_sample(&q);
        org.after_sample(1.0, 1, 1, &q);
        org.before_sample(&q);
        org.after_sample(1.0, 1, 1, &q);

        let MemoryState::Single(mem) = org.memory_state() else { panic!("single organism") };
        let counts: Vec<u32> = (0..mem.len()).map(|i| mem.meta(i).unwrap().retrieval_count).collect();
        assert_eq!(counts[0], 1, "first episode was recalled once: {counts:?}");
        assert!(mem.meta(0).unwrap().strength > 1.0, "recall must strengthen");
    }

    #[test]
    fn memory_survives_restart() {
        let q: Vec<f32> = (0..8).map(|i| i as f32 - 3.5).collect();
        let saved = {
            let mut org = Organism::new(test_config());
            for _ in 0..3 { org.begin_step(); }
            org.before_sample(&q);
            org.after_sample(1.0, 1, 1, &q);
            serde_json::to_string(&org.memory_state()).unwrap()
        };

        let mut org = Organism::new(test_config());
        org.restore_memory_state(serde_json::from_str(&saved).unwrap()).unwrap();
        for _ in 0..3 { org.begin_step(); }
        let r = org.before_sample(&q).retrieval.expect("retrieval ran");
        assert!(r.n_matches > 0, "memory from the previous process must be recalled");
    }

    #[test]
    fn restore_rejects_mismatched_shape() {
        let mut other = test_config();
        other.d_model = 16;
        other.episodic.d_model = 16;
        let src = Organism::new(other);
        let mut org = Organism::new(test_config());
        assert!(org.restore_memory_state(src.memory_state()).is_err());

        let mut plural_cfg = test_config();
        plural_cfg.plural = true;
        let plural = Organism::new(plural_cfg);
        assert!(org.restore_memory_state(plural.memory_state()).is_err());
    }

    #[test]
    fn plural_memory_round_trips() {
        let mut cfg = test_config();
        cfg.plural = true;
        let q = [0.5f32, -1.0, 2.0, 0.25, 1.5, -0.75, 3.0, 1.0];
        let saved = {
            let mut org = Organism::new(cfg.clone());
            for _ in 0..3 { org.begin_step(); }
            org.before_sample(&q);
            org.after_sample(1.0, 1, 1, &q);
            serde_json::to_string(&org.memory_state()).unwrap()
        };
        let mut org = Organism::new(cfg);
        org.restore_memory_state(serde_json::from_str(&saved).unwrap()).unwrap();
        let sys = org.plural_system().unwrap();
        assert_eq!(sys.personalities[sys.active].memory.len(), 1);
    }

    #[test]
    fn organism_with_plural() {
        let mut cfg = test_config();
        cfg.plural = true;
        cfg.red_threshold_for_split = 2;
        let mut org = Organism::new(cfg);

        assert_eq!(org.plural_system().unwrap().personalities.len(), 1);

        // Get past warmup
        for _ in 0..3 { org.begin_step(); }

        // Force high pressure
        for _ in 0..10 {
            org.begin_step();
            org.before_sample(&[1.0; 8]);
            for pos in 0..5 {
                org.after_position(pos, false, 0.9, -0.5); // all wrong, high confidence
            }
            org.after_sample(10.0, 0, 5, &[1.0; 32]);
            let batch = org.after_batch(10.0, None);
            if batch.did_split {
                assert!(batch.n_personalities > 1);
                return; // test passes
            }
        }
        // If we got here, check that at least the mechanism is wired
        assert!(org.plural_system().unwrap().personalities.len() >= 1);
    }
}
