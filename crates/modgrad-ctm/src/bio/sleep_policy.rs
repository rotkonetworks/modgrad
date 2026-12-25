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
    pub rehearsal_counts: Vec<u32>,
}

impl BioSleepPolicy {
    /// Default bio-consolidation baseline matching `HAND-BIO` in `EM-4`.
    pub fn new(n_slots: usize) -> Self {
        Self {
            focus: AdaptivePainFocus::new(n_slots.max(1), 0.6),
            loss_bl: LossBaseline::new(0.85),
            homeo: Homeostasis::default(),
            nm: Neuromodulators::default(),
            pcfg: PainConfig::default(),
            base_lr: 7.5e-3,
            replay_w: 0.75,
            neuromod_gain: 0.5,
            retro_boost: 0.9,
            pareto_slack: 0.18,
            reappraise_strength_mult: 0.50,
            sleep_steps: 60,
            cultural_ticks: 4,
            cultural_steps: 110,
            cultural_lr: 5.5e-3,
            cultural_replay_w: 1.0,
            rehearsal_counts: vec![0; n_slots.max(1)],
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

    pub fn select_rehearsal(&self, live_slots: &[usize], u01: f32) -> usize {
        if live_slots.len() <= 1 { return 0; }
        let weights: Vec<f32> = live_slots.iter().map(|&s| {
            let cnt = self.rehearsal_counts.get(s).copied().unwrap_or(0);
            let boost = if cnt == 0 { 4.0 } else { 1.0 };
            (self.focus.weight(s) * boost).max(0.05)
        }).collect();
        let sum: f32 = weights.iter().sum();
        let mut target = u01.clamp(0.0, 0.99999) * sum;
        for (i, &w) in weights.iter().enumerate() {
            if target <= w { return i; }
            target -= w;
        }
        live_slots.len() - 1
    }

    /// Two-cycle warm-restart cosine LR schedule inside sleep consolidation.
    pub fn step_lr(&self, step: usize, total_steps: usize) -> f32 {
        let frac = ((step as f32 * 2.0) / total_steps.max(1) as f32) % 1.0;
        let cosine = 0.35 + 0.85 * 0.5 * (1.0 + (std::f32::consts::PI * frac).cos());
        let raw_scale = pain::lr_scale(&self.nm);
        let mult = (1.0 + self.neuromod_gain * (raw_scale - 1.0)).clamp(0.5, 2.0);
        (self.base_lr * cosine * mult).clamp(1.0e-4, 2.0e-2)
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
        if let Some(c) = self.rehearsal_counts.get_mut(slot) { *c = c.saturating_add(1); }
        pain::decay_neuromod(&mut self.nm, &self.pcfg);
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

/// Primal–dual Lagrangian shadow price `λ >= 0` regulating anchor NLL drift
/// across long multi-cycle sleep horizons without brittle hard rollbacks.
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct DualShadowPrice {
    pub lambda: f32,
    pub nll_budget: f32,
    pub dual_lr: f32,
    pub lambda_max: f32,
}

impl Default for DualShadowPrice {
    fn default() -> Self {
        Self::new(0.08, 2.0, 6.0)
    }
}

impl DualShadowPrice {
    pub fn new(nll_budget: f32, dual_lr: f32, lambda_max: f32) -> Self {
        Self {
            lambda: 0.0,
            nll_budget,
            dual_lr,
            lambda_max,
        }
    }

    /// Projected dual ascent step on `cur_nll - (anchor_nll + nll_budget)`.
    pub fn update(&mut self, cur_nll: f32, anchor_nll: f32) -> f32 {
        let violation = cur_nll - (anchor_nll + self.nll_budget);
        self.lambda = (self.lambda + self.dual_lr * violation).clamp(0.0, self.lambda_max);
        self.lambda
    }

    /// Effective off-cue replay sample weight scaled by `(1 + λ)`.
    pub fn replay_weight(&self, base_replay_w: f32) -> f32 {
        (base_replay_w * (1.0 + self.lambda)).clamp(0.0, 8.0)
    }

    /// Smooth learning-rate damping factor `1 / (1 + 0.5 λ)`.
    pub fn lr_damp(&self) -> f32 {
        1.0 / (1.0 + 0.5 * self.lambda)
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

    #[test]
    fn dual_shadow_price_rises_on_nll_drift_and_relaxes_below_budget() {
        let mut d = DualShadowPrice::default();
        assert_eq!(d.lambda, 0.0);
        let l1 = d.update(4.28, 4.0); // violation = 0.20 -> λ = 0.40
        assert!(l1 > 0.35 && l1 < 0.45, "l1={l1}");
        let l2 = d.update(4.48, 4.0); // violation = 0.40 -> λ = 1.20
        assert!(l2 > l1, "expected λ to rise: {l1} -> {l2}");
        let l3 = d.update(4.00, 4.0); // violation = -0.08 -> relaxes downward
        assert!(l3 < l2, "expected λ to relax: {l2} -> {l3}");
        for _ in 0..20 {
            d.update(3.5, 4.0);
        }
        assert_eq!(d.lambda, 0.0);
    }

    #[test]
    fn dual_shadow_price_bounds_replay_and_lr_damp() {
        let mut d = DualShadowPrice::new(0.05, 5.0, 6.0);
        assert_eq!(d.replay_weight(1.0), 1.0);
        assert_eq!(d.lr_damp(), 1.0);
        for _ in 0..10 {
            d.update(9.0, 4.0);
        }
        assert_eq!(d.lambda, 6.0);
        assert_eq!(d.replay_weight(2.0), 8.0);
        assert!((d.lr_damp() - 0.25).abs() < 1e-6);
    }
}
