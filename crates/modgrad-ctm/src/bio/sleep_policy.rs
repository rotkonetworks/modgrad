//! Reusable bio-inspired sleep consolidation policy for `EpisodeStore` + `Ctm<CmmMemory>`.
//!
//! Composes existing `modgrad_ctm::bio::*` primitives (`AdaptivePainFocus`,
//! `LossBaseline`, `Homeostasis`, `Neuromodulators`, `pain`) with
//! `modgrad_memory::episode::EpisodeStore` (retroactive emotional tagging via
//! `boost_window` and single-episode reconsolidation via `reappraise`).

use modgrad_memory::episode::{Affect as EpAffect, EpisodeId, EpisodeStore};

use super::dream::AdaptivePainFocus;
use super::homeostasis::Homeostasis;
use super::neuromod::Neuromodulators;
use super::pain::{self, LossBaseline, PainConfig};

/// Mutable state & rules governing one organism's wake-tagging and sleep
/// consolidation cycles. Zero benchmark-specific constants live here.
#[derive(Debug, Clone)]
pub struct BioSleepPolicy {
    pub focus: AdaptivePainFocus,
    pub loss_bl: LossBaseline,
    pub homeo: Homeostasis,
    pub nm: Neuromodulators,
    pub pcfg: PainConfig,
    pub base_lr: f32,
    pub replay_w: f32,
    pub neuromod_gain: f32,
    pub retro_boost: f32,
    pub pareto_slack: f32,
    pub reappraise_strength_mult: f32,
    pub sleep_steps: usize,
    pub cultural_ticks: usize,
    pub cultural_steps: usize,
    pub cultural_lr: f32,
    pub cultural_replay_w: f32,
}

impl BioSleepPolicy {
    /// Default bio-consolidation baseline matching `HAND-BIO` in `EM-4`.
    pub fn new(n_slots: usize) -> Self {
        Self {
            focus: AdaptivePainFocus::new(n_slots.max(1), 0.7),
            loss_bl: LossBaseline::new(0.85),
            homeo: Homeostasis::default(),
            nm: Neuromodulators::default(),
            pcfg: PainConfig::default(),
            base_lr: 4.5e-3,
            replay_w: 1.2,
            neuromod_gain: 0.6,
            retro_boost: 0.9,
            pareto_slack: 0.15,
            reappraise_strength_mult: 0.95,
            sleep_steps: 35,
            cultural_ticks: 1,
            cultural_steps: 70,
            cultural_lr: 4.0e-3,
            cultural_replay_w: 1.0,
        }
    }

    /// Called after encoding a painful/surprising experience during waking.
    /// Applies retroactive emotional tagging (`boost_window`) and raises
    /// homeostatic sleep pressure.
    pub fn on_wake_encode(&mut self, store: &mut EpisodeStore) {
        if self.retro_boost > 0.0 {
            let _ = store.boost_window(2, self.retro_boost, Some(-0.9));
        }
        self.homeo.emotional_pressure = (self.homeo.emotional_pressure + 0.35).min(1.0);
        self.homeo.buffer_pressure = (store.len() as f32 / store.config().capacity.max(1) as f32).min(1.0);
        self.homeo.recompute_pressure();
    }

    /// Choose which index inside `live_slots` to rehearse next given uniform `u01 ∈ [0, 1)`.
    pub fn select_rehearsal(&self, live_slots: &[usize], u01: f32) -> usize {
        if live_slots.len() <= 1 {
            return 0;
        }
        let weights: Vec<f32> = live_slots.iter().map(|&s| self.focus.weight(s).max(0.05)).collect();
        let sum: f32 = weights.iter().sum();
        let mut target = u01.clamp(0.0, 0.99999) * sum;
        for (i, &w) in weights.iter().enumerate() {
            if target <= w {
                return i;
            }
            target -= w;
        }
        live_slots.len() - 1
    }

    /// Neuromodulated learning rate for sleep step `step` of `total_steps`.
    pub fn step_lr(&self, _step: usize, _total_steps: usize) -> f32 {
        let raw_scale = pain::lr_scale(&self.nm);
        let mult = (1.0 + self.neuromod_gain * (raw_scale - 1.0)).clamp(0.5, 2.0);
        (self.base_lr * mult).clamp(1.0e-4, 2.0e-2)
    }

    /// Static/base-skill replay loss weight during sleep.
    pub fn replay_weight(&self, _day: usize, _total_days: usize, _live_count: usize) -> f32 {
        self.replay_w.clamp(0.0, 4.0)
    }

    /// Number of gradient steps to run in one sleep cycle (clamped `15..=60`).
    pub fn sleep_steps_for_day(&self, _day: usize, _live_count: usize) -> usize {
        self.sleep_steps.clamp(15, 60)
    }

    /// Update bio trackers after rehearsing one episode slot and reappraise
    /// painful episodes once overcome.
    pub fn on_outcome(
        &mut self,
        slot: usize,
        loss: f32,
        correct: bool,
        store: &mut EpisodeStore,
        eid: EpisodeId,
    ) {
        self.focus.update(slot, correct);
        let surp = self.loss_bl.update(loss);
        let _ = pain::on_prediction(&mut self.homeo, &mut self.nm, surp, loss, 0.7, correct, &self.pcfg);
        if correct {
            if let Some(ep) = store.get(eid) {
                if ep.feeling.valence < 0.0 {
                    let resp = pain::on_overcoming(&mut self.homeo, &mut self.nm, ep.feeling.valence, true, &self.pcfg);
                    let _ = store.reappraise(
                        eid,
                        EpAffect {
                            valence: resp.valence_for_storage,
                            arousal: 0.4,
                            confidence: 0.9,
                        },
                        self.reappraise_strength_mult,
                    );
                }
            }
        }
    }

    /// Pareto synaptic capture at the end of one sleep cycle. Returns `true`
    /// if the cycle's update was accepted without soft rollback.
    pub fn pareto_capture(
        &mut self,
        weights: &mut [f32],
        snapshot: &[f32],
        base_loss_before: f32,
        base_loss_after: f32,
    ) -> bool {
        let accepted = base_loss_after <= base_loss_before + self.pareto_slack;
        if !accepted {
            for (dst, &old) in weights.iter_mut().zip(snapshot) {
                *dst = old + 0.35 * (*dst - old);
            }
        }
        self.homeo.on_sleep(0.9);
        accepted
    }

    /// Recurrent ticks run during cultural-teaching sleep distillation (clamped `1..=4`).
    pub fn cultural_sleep_ticks(&self) -> usize {
        self.cultural_ticks.clamp(1, 4)
    }

    /// Optimizer steps run during cultural-teaching sleep absorption (clamped `20..=120`).
    pub fn cultural_sleep_steps(&self) -> usize {
        self.cultural_steps.clamp(20, 120)
    }

    /// Learning rate for cultural-teaching sleep absorption (clamped `1e-4..=2e-2`).
    pub fn cultural_sleep_lr(&self) -> f32 {
        self.cultural_lr.clamp(1.0e-4, 2.0e-2)
    }

    /// Replay loss weight during cultural-teaching sleep absorption (clamped `0.1..=4.0`).
    pub fn cultural_replay_weight(&self) -> f32 {
        self.cultural_replay_w.clamp(0.1, 4.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use modgrad_memory::episode::{EncoderId, Facet, Precision, StoreConfig};

    #[test]
    fn lr_stays_bounded() {
        let mut pol = BioSleepPolicy::new(8);
        pol.nm.dopamine = 10.0;
        let hi = pol.step_lr(0, 35);
        pol.nm.dopamine = 0.0;
        pol.nm.anxiety = 10.0;
        let lo = pol.step_lr(34, 35);
        assert!(hi.is_finite() && hi <= 2.0e-2 && hi >= 1.0e-4);
        assert!(lo.is_finite() && lo <= 2.0e-2 && lo >= 1.0e-4);
        assert!(hi >= lo);
    }

    #[test]
    fn pareto_capture_rolls_back_on_regression() {
        let mut pol = BioSleepPolicy::new(8);
        let snap = vec![1.0f32, 2.0, 3.0];
        let mut w = vec![2.0f32, 4.0, 6.0];
        assert!(!pol.pareto_capture(&mut w, &snap, 0.1, 0.9));
        assert!(w[0] > 1.0 && w[0] < 2.0);
        let mut w2 = vec![1.1f32, 2.1, 3.1];
        assert!(pol.pareto_capture(&mut w2, &snap, 0.1, 0.12));
        assert_eq!(w2, vec![1.1, 2.1, 3.1]);
    }

    #[test]
    fn on_outcome_reappraises_overcome_episode() {
        let enc = EncoderId { model: "t".into(), layer: 0, precision: Precision::F32, version: 1 };
        let mut store = EpisodeStore::new(StoreConfig::new(8, enc.clone(), 4, enc.clone(), 1));
        let id = store
            .store(
                Facet { enc: enc.clone(), v: vec![1.0, 0.0, 0.0, 0.0] },
                Facet { enc, v: vec![1.0] },
                EpAffect { valence: -0.9, arousal: 0.9, confidence: 0.8 },
            )
            .unwrap();
        let mut pol = BioSleepPolicy::new(8);
        pol.on_outcome(0, 0.05, true, &mut store, id);
        assert!(store.get(id).unwrap().feeling.valence > 0.0);
    }
}
