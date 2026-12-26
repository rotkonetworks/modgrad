//! Continuous J-space CMM waking hippocampus (`CMM1`) for frozen residual-stream LLMs.
//!
//! Operates directly on the compact L2-normalized J-space routing keys emitted by
//! [`crate::workspace_lora::JldSubspaceProjector`] (`JLD1`), sitting in front of
//! [`crate::workspace_lora::RoutedPlasticMemory`] (`RPM1`) as the fast waking stage:
//! - `s_fast` (`[d_key, d_key]`): Gated DeltaNet auto-associative trace for immediate
//!   within-session familiarity; decays strongly on sleep.
//! - `s_slow` (`[d_key, d_key]`): Slow surprise-gated felt-experience resonance matrix;
//!   persists across sleep cycles and restarts.
//! - `s_wake` (`[d_h, d_key]`): Fast-weight waking associative delta matrix enabling
//!   instantaneous single-turn recall *before* sleep; cleared once handed off to `RPM1`.
//! - `slots` (`[m_slots]`): Compact LTM vectors tagged with [`Affect`] from
//!   `modgrad_memory::experience` for salience-aware retention.
//!
//! Pure Rust, zero `unsafe`, zero GPU dependencies (CPU-unit-testable).

use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;

use modgrad_memory::experience::Affect;
use serde::{Deserialize, Serialize};

use crate::workspace_lora::{cosine, normalize_l2};

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[inline]
fn norm_l2(a: &[f32]) -> f32 {
    dot(a, a).sqrt()
}

#[inline]
fn matvec(m: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; rows];
    for r in 0..rows {
        let base = r * cols;
        out[r] = dot(&m[base..base + cols], x);
    }
    out
}

/// Live familiarity and surprise readout returned by [`JSpaceCmm::probe`].
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FamiliarityReport {
    /// Max of `fast_resonance`, `slow_resonance`, and `slot_resonance`, in `[0, 1]`.
    pub familiarity: f32,
    /// Auto-associative resonance in the fast waking trace `s_fast`.
    pub fast_resonance: f32,
    /// Auto-associative resonance in the slow lifelong trace `s_slow`.
    pub slow_resonance: f32,
    /// Highest cosine match against filled LTM slots.
    pub slot_resonance: f32,
    /// Prediction-error surprise `1 - familiarity`, in `[0, 1]`.
    pub surprise: f32,
    /// Index of the best-matching filled LTM slot, if any.
    pub best_slot: Option<usize>,
    /// Mean-centered cosine resonance against filled LTM slots (removes shared cone bias).
    #[serde(default)]
    pub centered_familiarity: f32,
    /// Mean-centered surprise `1 - centered_familiarity`, in `[0, 1]`.
    #[serde(default)]
    pub centered_surprise: f32,
}

/// One recalled episodic trace retrieved from `JSpaceCmm` via mean-centered J-space matching.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecalledEpisode {
    pub slot: usize,
    pub raw_sim: f32,
    pub centered_sim: f32,
    pub surprise: f32,
    pub trace: String,
}

/// Multi-timescale J-space CMM waking memory (`"CMM1"` checkpoint format).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JSpaceCmm {
    pub d_key: usize,
    pub d_h: usize,
    pub m_slots: usize,
    pub s_fast: Vec<f32>,
    pub s_slow: Vec<f32>,
    pub s_wake: Vec<f32>,
    pub slots: Vec<Vec<f32>>,
    #[serde(default)]
    pub slot_deltas: Vec<Option<Vec<f32>>>,
    #[serde(default)]
    pub slot_chains: Vec<Option<Vec<Vec<f32>>>>,
    #[serde(default)]
    pub slot_traces: Vec<Option<String>>,
    pub slot_affect: Vec<Affect>,
    pub slot_filled: Vec<bool>,
    pub writes: u64,
    pub wake_writes: u64,
    pub alpha_fast: f32,
    pub beta_fast: f32,
    pub alpha_slow: f32,
    pub beta_slow: f32,
    pub wake_thresh: f32,
}

impl JSpaceCmm {
    /// Create a fresh zero-initialized J-space CMM waking hippocampus.
    pub fn new(d_key: usize, d_h: usize, m_slots: usize) -> Self {
        Self {
            d_key,
            d_h,
            m_slots,
            s_fast: vec![0.0f32; d_key * d_key],
            s_slow: vec![0.0f32; d_key * d_key],
            s_wake: vec![0.0f32; d_h * d_key],
            slots: vec![Vec::new(); m_slots],
            slot_deltas: vec![None; m_slots],
            slot_chains: vec![None; m_slots],
            slot_traces: vec![None; m_slots],
            slot_affect: vec![Affect::default(); m_slots],
            slot_filled: vec![false; m_slots],
            writes: 0,
            wake_writes: 0,
            alpha_fast: 0.98,
            beta_fast: 0.85,
            alpha_slow: 0.998,
            beta_slow: 0.60,
            wake_thresh: 0.85,
        }
    }

    fn slot_centroid(&self) -> Option<Vec<f32>> {
        let mut mu = vec![0.0f32; self.d_key];
        let mut count = 0usize;
        for (i, filled) in self.slot_filled.iter().copied().enumerate() {
            if !filled || self.slots[i].len() != self.d_key {
                continue;
            }
            for (m, &x) in mu.iter_mut().zip(&self.slots[i]) {
                *m += x;
            }
            count += 1;
        }
        if count < 3 {
            return None;
        }
        let inv = 1.0 / count as f32;
        for m in &mut mu {
            *m *= inv;
        }
        Some(mu)
    }

    /// Measure live familiarity, surprise, and best LTM slot for `key` without mutating state.
    pub fn probe(&self, key: &[f32]) -> FamiliarityReport {
        if key.len() != self.d_key || self.d_key == 0 {
            return FamiliarityReport {
                surprise: 1.0,
                centered_surprise: 1.0,
                ..FamiliarityReport::default()
            };
        }
        let k = normalize_l2(key.to_vec());
        if norm_l2(&k) < 1e-6 {
            return FamiliarityReport {
                surprise: 1.0,
                centered_surprise: 1.0,
                ..FamiliarityReport::default()
            };
        }

        let f_pred = matvec(&self.s_fast, self.d_key, self.d_key, &k);
        let fast_resonance = if norm_l2(&f_pred) < 1e-6 {
            0.0
        } else {
            cosine(&k, &f_pred).clamp(0.0, 1.0)
        };

        let s_pred = matvec(&self.s_slow, self.d_key, self.d_key, &k);
        let slow_resonance = if norm_l2(&s_pred) < 1e-6 {
            0.0
        } else {
            cosine(&k, &s_pred).clamp(0.0, 1.0)
        };

        let mut slot_resonance = 0.0f32;
        let mut best_slot = None;
        for (i, filled) in self.slot_filled.iter().copied().enumerate() {
            if !filled || self.slots[i].len() != self.d_key {
                continue;
            }
            let c = cosine(&k, &self.slots[i]).clamp(0.0, 1.0);
            if best_slot.is_none() || c > slot_resonance {
                slot_resonance = c;
                best_slot = Some(i);
            }
        }

        let familiarity = fast_resonance.max(slow_resonance).max(slot_resonance).clamp(0.0, 1.0);
        let surprise = (1.0 - familiarity).clamp(0.0, 1.0);

        let (centered_familiarity, centered_surprise) = if let Some(mu) = self.slot_centroid() {
            let kc_raw: Vec<f32> = k.iter().zip(&mu).map(|(a, m)| a - m).collect();
            let kc_norm = norm_l2(&kc_raw);
            let mut best_c = 0.0f32;
            if kc_norm >= 1e-6 {
                let kc = normalize_l2(kc_raw);
                for (i, filled) in self.slot_filled.iter().copied().enumerate() {
                    if !filled || self.slots[i].len() != self.d_key {
                        continue;
                    }
                    let sc_raw: Vec<f32> = self.slots[i].iter().zip(&mu).map(|(a, m)| a - m).collect();
                    if norm_l2(&sc_raw) < 1e-6 {
                        continue;
                    }
                    let sc = normalize_l2(sc_raw);
                    let c = cosine(&kc, &sc).clamp(0.0, 1.0);
                    if c > best_c {
                        best_c = c;
                    }
                }
            }
            (best_c, (1.0 - best_c).clamp(0.0, 1.0))
        } else {
            (familiarity, surprise)
        };

        FamiliarityReport {
            familiarity,
            fast_resonance,
            slow_resonance,
            slot_resonance,
            surprise,
            best_slot,
            centered_familiarity,
            centered_surprise,
        }
    }

    /// Observe a J-space key online, updating fast/slow DeltaNet traces and LTM slots.
    ///
    /// Returns the *pre-write* [`FamiliarityReport`] so callers can see how surprising
    /// the episode was when it first arrived.
    pub fn observe_key(&mut self, key: &[f32], valence: f32, arousal: f32) -> FamiliarityReport {
        let rep = self.probe(key);
        if key.len() != self.d_key || self.d_key == 0 {
            return rep;
        }
        let k = normalize_l2(key.to_vec());
        if norm_l2(&k) < 1e-6 {
            return rep;
        }

        // Fast trace: alpha_fast * S_fast + beta_fast * (k - alpha_fast * S_fast k) k^T
        let f_pred = matvec(&self.s_fast, self.d_key, self.d_key, &k);
        for r in 0..self.d_key {
            let pred_r = self.alpha_fast * f_pred[r];
            let err_r = k[r] - pred_r;
            let row = &mut self.s_fast[r * self.d_key..(r + 1) * self.d_key];
            for c in 0..self.d_key {
                row[c] = self.alpha_fast * row[c] + self.beta_fast * err_r * k[c];
            }
        }

        // Slow felt-experience trace: surprise-modulated write into S_slow.
        let beta_s = self.beta_slow * (0.35 + 0.65 * rep.surprise);
        let s_pred = matvec(&self.s_slow, self.d_key, self.d_key, &k);
        for r in 0..self.d_key {
            let pred_r = self.alpha_slow * s_pred[r];
            let err_r = k[r] - pred_r;
            let row = &mut self.s_slow[r * self.d_key..(r + 1) * self.d_key];
            for c in 0..self.d_key {
                row[c] = self.alpha_slow * row[c] + beta_s * err_r * k[c];
            }
        }

        // Update CMM LTM slots.
        if self.m_slots > 0 {
            let aff = Affect {
                valence,
                arousal,
                surprise: rep.surprise,
            };
            if let Some(empty_idx) = self.slot_filled.iter().position(|&f| !f) {
                self.slots[empty_idx] = k;
                self.slot_affect[empty_idx] = aff;
                self.slot_filled[empty_idx] = true;
            } else if let Some(bi) = rep.best_slot.filter(|_| rep.slot_resonance >= 0.96) {
                let g = 0.25 + 0.5 * rep.surprise;
                let blended: Vec<f32> = self.slots[bi]
                    .iter()
                    .zip(&k)
                    .map(|(old, cur)| (1.0 - g) * old + g * cur)
                    .collect();
                self.slots[bi] = normalize_l2(blended);
                self.slot_affect[bi] = aff;
            } else {
                let evict_idx = self
                    .slot_affect
                    .iter()
                    .enumerate()
                    .min_by(|a, b| a.1.salience().total_cmp(&b.1.salience()))
                    .map(|(i, _)| i)
                    .unwrap_or(0);
                self.slots[evict_idx] = k;
                self.slot_affect[evict_idx] = aff;
                self.slot_filled[evict_idx] = true;
            }
        }

        self.writes += 1;
        rep
    }

    /// Observe a J-space key together with a compact human-readable episodic trace string.
    /// Attaches `trace` to the matching LTM slot so pre-loop interoception can recall it cleanly.
    pub fn observe_episode(
        &mut self,
        key: &[f32],
        trace: impl Into<String>,
        valence: f32,
        arousal: f32,
    ) -> FamiliarityReport {
        let rep = self.observe_key(key, valence, arousal);
        if key.len() != self.d_key || self.d_key == 0 {
            return rep;
        }
        let k = normalize_l2(key.to_vec());
        if norm_l2(&k) < 1e-6 {
            return rep;
        }
        if self.slot_traces.len() < self.m_slots {
            self.slot_traces.resize(self.m_slots, None);
        }
        let post = self.probe(&k);
        if let Some(si) = post.best_slot {
            if si < self.slot_traces.len() {
                self.slot_traces[si] = Some(trace.into());
            }
        }
        rep
    }

    /// Retrieve top-`k` stored episodic traces whose mean-centered cosine similarity
    /// against `key` clears `min_centered_sim`, deduplicated by trace text.
    pub fn recall_episodes(
        &self,
        key: &[f32],
        top_k: usize,
        min_centered_sim: f32,
    ) -> Vec<RecalledEpisode> {
        if top_k == 0 || key.len() != self.d_key || self.d_key == 0 {
            return Vec::new();
        }
        let k = normalize_l2(key.to_vec());
        if norm_l2(&k) < 1e-6 {
            return Vec::new();
        }
        let mu = self.slot_centroid();
        let kc = mu.as_ref().and_then(|m| {
            let raw: Vec<f32> = k.iter().zip(m).map(|(a, b)| a - b).collect();
            if norm_l2(&raw) < 1e-6 {
                None
            } else {
                Some(normalize_l2(raw))
            }
        });

        let mut hits: Vec<RecalledEpisode> = Vec::new();
        for (i, filled) in self.slot_filled.iter().copied().enumerate() {
            if !filled || self.slots[i].len() != self.d_key {
                continue;
            }
            let Some(Some(trace)) = self.slot_traces.get(i) else {
                continue;
            };
            let raw_sim = cosine(&k, &self.slots[i]).clamp(0.0, 1.0);
            let centered_sim = if let Some(ref m) = mu {
                let Some(ref kcv) = kc else {
                    continue;
                };
                let sc_raw: Vec<f32> = self.slots[i].iter().zip(m).map(|(a, b)| a - b).collect();
                if norm_l2(&sc_raw) < 1e-6 {
                    continue;
                }
                let sc = normalize_l2(sc_raw);
                cosine(kcv, &sc).clamp(0.0, 1.0)
            } else {
                raw_sim
            };
            if centered_sim >= min_centered_sim {
                hits.push(RecalledEpisode {
                    slot: i,
                    raw_sim,
                    centered_sim,
                    surprise: (1.0 - centered_sim).clamp(0.0, 1.0),
                    trace: trace.clone(),
                });
            }
        }
        hits.sort_by(|a, b| b.centered_sim.total_cmp(&a.centered_sim));
        let mut deduped: Vec<RecalledEpisode> = Vec::with_capacity(top_k.min(hits.len()));
        for h in hits {
            if deduped.iter().any(|d| d.trace == h.trace) {
                continue;
            }
            deduped.push(h);
            if deduped.len() >= top_k {
                break;
            }
        }
        deduped
    }

    /// Write an associative waking delta `key -> delta_h` into `s_wake` using the Delta rule,
    /// and attach it directly to the matching LTM slot (`slot_deltas`) for interference-free recall.
    pub fn write_waking_delta(&mut self, key: &[f32], delta_h: &[f32]) {
        if key.len() != self.d_key || delta_h.len() != self.d_h || self.d_key == 0 {
            return;
        }
        let k = normalize_l2(key.to_vec());
        if norm_l2(&k) < 1e-6 {
            return;
        }
        let beta_w = 0.95f32;
        for r in 0..self.d_h {
            let base = r * self.d_key;
            let row = &mut self.s_wake[base..base + self.d_key];
            let pred = dot(row, &k);
            let err = delta_h[r] - pred;
            for c in 0..self.d_key {
                row[c] += beta_w * err * k[c];
            }
        }
        if self.slot_deltas.len() < self.m_slots {
            self.slot_deltas.resize(self.m_slots, None);
        }
        let post = self.probe(&k);
        if let Some(si) = post.best_slot {
            if si < self.slot_deltas.len() {
                self.slot_deltas[si] = Some(delta_h.to_vec());
            }
        }
        self.wake_writes += 1;
    }

    /// Read the interference-free waking delta for `key` using **mean-centered**
    /// cosine similarity against filled slots (when `>= 3` slots exist), rejecting
    /// tight-cone decoys that only share generic prompt phrasing.
    pub fn read_waking_delta_centered(
        &self,
        key: &[f32],
        min_centered_sim: f32,
    ) -> Option<(FamiliarityReport, Vec<f32>)> {
        if self.wake_writes == 0 || key.len() != self.d_key || self.d_key == 0 {
            return None;
        }
        let rep = self.probe(key);
        if rep.centered_familiarity < min_centered_sim {
            return None;
        }
        let k = normalize_l2(key.to_vec());
        if norm_l2(&k) < 1e-6 {
            return None;
        }
        let mu = self.slot_centroid();
        let kc = mu.as_ref().and_then(|m| {
            let raw: Vec<f32> = k.iter().zip(m).map(|(a, b)| a - b).collect();
            if norm_l2(&raw) < 1e-6 {
                None
            } else {
                Some(normalize_l2(raw))
            }
        });
        let mut best: Option<(f32, &Vec<f32>)> = None;
        for (i, filled) in self.slot_filled.iter().copied().enumerate() {
            if !filled || self.slots[i].len() != self.d_key {
                continue;
            }
            let Some(Some(dh)) = self.slot_deltas.get(i) else {
                continue;
            };
            if norm_l2(dh) < 1e-6 {
                continue;
            }
            let sc = if let Some(ref m) = mu {
                let Some(ref kcv) = kc else {
                    continue;
                };
                let sc_raw: Vec<f32> = self.slots[i].iter().zip(m).map(|(a, b)| a - b).collect();
                if norm_l2(&sc_raw) < 1e-6 {
                    continue;
                }
                cosine(kcv, &normalize_l2(sc_raw)).clamp(0.0, 1.0)
            } else {
                cosine(&k, &self.slots[i]).clamp(0.0, 1.0)
            };
            if sc >= min_centered_sim && best.map_or(true, |(bs, _)| sc > bs) {
                best = Some((sc, dh));
            }
        }
        best.map(|(_, dh)| (rep, dh.clone()))
    }

    /// Attach a multi-step waking residual delta chain `key -> [dh_0, dh_1, ...]`
    /// to the matching LTM slot for interference-free pure-neural chain recall.
    pub fn write_waking_chain(&mut self, key: &[f32], chain: Vec<Vec<f32>>) {
        if key.len() != self.d_key || self.d_key == 0 || chain.is_empty() {
            return;
        }
        if !chain.iter().all(|v| v.len() == self.d_h) {
            return;
        }
        let k = normalize_l2(key.to_vec());
        if norm_l2(&k) < 1e-6 {
            return;
        }
        if self.slot_chains.len() < self.m_slots {
            self.slot_chains.resize(self.m_slots, None);
        }
        let post = self.probe(&k);
        if let Some(si) = post.best_slot {
            if si < self.slot_chains.len() {
                self.slot_chains[si] = Some(chain);
                self.wake_writes += 1;
            }
        }
    }

    /// Read the interference-free multi-step waking delta chain for `key` using
    /// mean-centered cosine similarity against filled slots (when `>= 3` slots exist).
    pub fn read_waking_chain_centered(
        &self,
        key: &[f32],
        min_centered_sim: f32,
    ) -> Option<(FamiliarityReport, Vec<Vec<f32>>)> {
        if self.wake_writes == 0 || key.len() != self.d_key || self.d_key == 0 {
            return None;
        }
        let rep = self.probe(key);
        if rep.centered_familiarity < min_centered_sim {
            return None;
        }
        let k = normalize_l2(key.to_vec());
        if norm_l2(&k) < 1e-6 {
            return None;
        }
        let mu = self.slot_centroid();
        let kc = mu.as_ref().and_then(|m| {
            let raw: Vec<f32> = k.iter().zip(m).map(|(a, b)| a - b).collect();
            if norm_l2(&raw) < 1e-6 {
                None
            } else {
                Some(normalize_l2(raw))
            }
        });
        let mut best: Option<(f32, &Vec<Vec<f32>>)> = None;
        for (i, filled) in self.slot_filled.iter().copied().enumerate() {
            if !filled || self.slots[i].len() != self.d_key {
                continue;
            }
            let Some(Some(chain)) = self.slot_chains.get(i) else {
                continue;
            };
            if chain.is_empty() {
                continue;
            }
            let sc = if let Some(ref m) = mu {
                let Some(ref kcv) = kc else {
                    continue;
                };
                let sc_raw: Vec<f32> = self.slots[i].iter().zip(m).map(|(a, b)| a - b).collect();
                if norm_l2(&sc_raw) < 1e-6 {
                    continue;
                }
                cosine(kcv, &normalize_l2(sc_raw)).clamp(0.0, 1.0)
            } else {
                cosine(&k, &self.slots[i]).clamp(0.0, 1.0)
            };
            if sc >= min_centered_sim && best.map_or(true, |(bs, _)| sc > bs) {
                best = Some((sc, chain));
            }
        }
        best.map(|(_, ch)| (rep, ch.clone()))
    }

    /// Read the fast waking residual delta for `key` when familiarity clears `wake_thresh`.
    /// Prefers the interference-free matching LTM slot delta, falling back to `s_wake @ k`.
    pub fn read_waking_delta(&self, key: &[f32]) -> Option<(FamiliarityReport, Vec<f32>)> {
        if self.wake_writes == 0 || key.len() != self.d_key || self.d_key == 0 {
            return None;
        }
        let rep = self.probe(key);
        if let Some(si) = rep.best_slot {
            if rep.slot_resonance >= self.wake_thresh {
                if let Some(Some(dh)) = self.slot_deltas.get(si) {
                    if norm_l2(dh) >= 1e-6 {
                        return Some((rep, dh.clone()));
                    }
                }
            }
        }
        if rep.fast_resonance < self.wake_thresh {
            return None;
        }
        let k = normalize_l2(key.to_vec());
        let dh = matvec(&self.s_wake, self.d_h, self.d_key, &k);
        if norm_l2(&dh) < 1e-6 {
            return None;
        }
        Some((rep, dh))
    }

    /// Handoff from waking hippocampus to sleeping neocortex (`RPM1`):
    /// decay `s_fast`, clear `s_wake` and volatile `slot_deltas`, and preserve `s_slow` + LTM `slots`.
    pub fn consolidate_sleep_decay(&mut self, fast_decay: f32) {
        let d = fast_decay.clamp(0.0, 1.0);
        for x in &mut self.s_fast {
            *x *= d;
        }
        self.s_wake.fill(0.0);
        for sd in &mut self.slot_deltas {
            *sd = None;
        }
        for sc in &mut self.slot_chains {
            *sc = None;
        }
        self.wake_writes = 0;
    }

    /// Count filled LTM slots.
    pub fn active_slots(&self) -> usize {
        self.slot_filled.iter().filter(|&&f| f).count()
    }

    /// Mean L2 norm of `s_slow` rows as a lightweight consolidation-energy diagnostic.
    pub fn slot_energy(&self) -> f32 {
        if self.d_key == 0 {
            return 0.0;
        }
        let mut sum = 0.0f32;
        for r in 0..self.d_key {
            sum += norm_l2(&self.s_slow[r * self.d_key..(r + 1) * self.d_key]);
        }
        sum / self.d_key as f32
    }

    /// Persist this J-space CMM checkpoint (`"CMM1"` magic + bincode payload).
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), String> {
        let payload = bincode::serialize(self).map_err(|e| format!("serialize CMM1: {e}"))?;
        let mut f = File::create(path.as_ref()).map_err(|e| format!("create CMM1: {e}"))?;
        f.write_all(b"CMM1").map_err(|e| e.to_string())?;
        f.write_all(&payload).map_err(|e| e.to_string())?;
        Ok(())
    }

    /// Load a persisted J-space CMM checkpoint (`"CMM1"` magic + bincode payload).
    pub fn load(path: impl AsRef<Path>) -> Result<Self, String> {
        let mut f = File::open(path.as_ref()).map_err(|e| format!("open CMM1: {e}"))?;
        let mut magic = [0u8; 4];
        f.read_exact(&mut magic).map_err(|e| e.to_string())?;
        if &magic != b"CMM1" {
            return Err(format!("bad CMM1 magic: {:?}", magic));
        }
        let mut buf = Vec::new();
        f.read_to_end(&mut buf).map_err(|e| e.to_string())?;
        bincode::deserialize(&buf).map_err(|e| format!("deserialize CMM1: {e}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit_vec(dim: usize, hot: usize) -> Vec<f32> {
        let mut v = vec![0.0f32; dim];
        v[hot] = 1.0;
        v
    }

    #[test]
    fn familiarity_rises_and_surprise_drops_after_observe() {
        let mut cmm = JSpaceCmm::new(8, 16, 4);
        let k1 = unit_vec(8, 0);
        let k_orth = unit_vec(8, 5);

        let before = cmm.probe(&k1);
        assert_eq!(before.familiarity, 0.0);
        assert_eq!(before.surprise, 1.0);
        assert_eq!(before.best_slot, None);

        let obs = cmm.observe_key(&k1, 0.2, 1.0);
        assert_eq!(obs.familiarity, 0.0);
        assert_eq!(cmm.writes, 1);
        assert_eq!(cmm.active_slots(), 1);

        let after = cmm.probe(&k1);
        assert!(after.familiarity > 0.85, "expected >0.85, got {}", after.familiarity);
        assert!(after.surprise < 0.15, "expected <0.15, got {}", after.surprise);

        let orth = cmm.probe(&k_orth);
        assert!(orth.familiarity < 0.1, "expected <0.1, got {}", orth.familiarity);
    }

    #[test]
    fn waking_delta_recalls_immediately_and_clears_after_sleep_decay() {
        let mut cmm = JSpaceCmm::new(8, 16, 4);
        let k1 = unit_vec(8, 2);
        let k_orth = unit_vec(8, 6);
        let delta: Vec<f32> = (0..16).map(|i| (i as f32 + 1.0) * 0.25).collect();

        cmm.observe_key(&k1, 0.0, 1.0);
        cmm.write_waking_delta(&k1, &delta);

        let (rep, recalled) = cmm.read_waking_delta(&k1).expect("should recall waking delta");
        assert!(rep.familiarity > 0.85);
        assert!(cosine(&delta, &recalled) > 0.99);
        assert!(cmm.read_waking_delta(&k_orth).is_none());

        // Two non-orthogonal keys (cos ~ 0.6) each recall their exact own delta without cross-talk.
        let ka = normalize_l2(vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        let kb = normalize_l2(vec![0.6, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        let da: Vec<f32> = (0..16).map(|i| if i % 2 == 0 { 3.0 } else { -1.0 }).collect();
        let db: Vec<f32> = (0..16).map(|i| if i % 2 == 0 { -2.0 } else { 4.0 }).collect();
        let mut cmm_nt = JSpaceCmm::new(8, 16, 8);
        cmm_nt.observe_key(&ka, 0.0, 1.0);
        cmm_nt.write_waking_delta(&ka, &da);
        cmm_nt.observe_key(&kb, 0.0, 1.0);
        cmm_nt.write_waking_delta(&kb, &db);
        let (_, rec_a) = cmm_nt.read_waking_delta(&ka).expect("ka should recall");
        let (_, rec_b) = cmm_nt.read_waking_delta(&kb).expect("kb should recall");
        assert!(cosine(&da, &rec_a) > 0.999);
        assert!(cosine(&db, &rec_b) > 0.999);
        cmm_nt.consolidate_sleep_decay(0.35);
        assert!(cmm_nt.read_waking_delta(&ka).is_none());
        assert!(cmm_nt.read_waking_delta(&kb).is_none());

        cmm.consolidate_sleep_decay(0.35);
        assert_eq!(cmm.wake_writes, 0);
        assert!(cmm.read_waking_delta(&k1).is_none());

        let post_sleep = cmm.probe(&k1);
        assert!(
            post_sleep.slow_resonance > 0.5,
            "expected slow_resonance > 0.5, got {}",
            post_sleep.slow_resonance
        );
    }

    #[test]
    fn cmm1_save_load_roundtrip() {
        let mut cmm = JSpaceCmm::new(8, 16, 4);
        let k1 = unit_vec(8, 1);
        let k2 = unit_vec(8, 3);
        cmm.observe_key(&k1, 0.5, 1.0);
        cmm.observe_key(&k2, -0.2, 0.8);
        cmm.write_waking_delta(&k1, &vec![1.0f32; 16]);

        let path = std::env::temp_dir().join(format!("modgrad_cmm1_test_{}.cmm1", std::process::id()));
        cmm.save(&path).expect("save CMM1");
        let loaded = JSpaceCmm::load(&path).expect("load CMM1");
        let _ = std::fs::remove_file(&path);

        assert_eq!(loaded.writes, cmm.writes);
        assert_eq!(loaded.active_slots(), cmm.active_slots());
        assert_eq!(loaded.wake_writes, cmm.wake_writes);
        assert!((loaded.probe(&k1).familiarity - cmm.probe(&k1).familiarity).abs() < 1e-6);
        assert!(loaded.slot_energy() > 0.0);
    }

    #[test]
    fn centered_cmm_separates_tight_cone_episodes_from_decoys() {
        let d = 16usize;
        let mut cmm = JSpaceCmm::new(d, d, 16);
        let shared = unit_vec(d, 0);
        let make_cone_key = |idx: usize| -> Vec<f32> {
            let mut v: Vec<f32> = shared.iter().map(|x| 0.85 * x).collect();
            v[idx] += 0.52;
            normalize_l2(v)
        };

        for i in 1..=4 {
            let k = make_cone_key(i);
            cmm.observe_episode(&k, format!("episode-{i}"), 0.0, 1.0);
        }

        let k2 = make_cone_key(2);
        let k_decoy = make_cone_key(5);

        // Raw similarity is still high inside the shared cone (the decoy trap).
        let decoy_rep = cmm.probe(&k_decoy);
        assert!(decoy_rep.familiarity > 0.70, "expected high raw cone sim, got {}", decoy_rep.familiarity);
        // Mean-centering strips the shared cone direction and cleanly rejects the decoy.
        assert!(
            decoy_rep.centered_familiarity < 0.25,
            "expected centered_familiarity < 0.25, got {}",
            decoy_rep.centered_familiarity
        );
        assert!(cmm.recall_episodes(&k_decoy, 3, 0.45).is_empty());

        // Real stored episode stands sharply above the cone.
        let hit_rep = cmm.probe(&k2);
        assert!(
            hit_rep.centered_familiarity > 0.90,
            "expected centered_familiarity > 0.90, got {}",
            hit_rep.centered_familiarity
        );
        let recalled = cmm.recall_episodes(&k2, 3, 0.45);
        assert_eq!(recalled.len(), 1);
        assert_eq!(recalled[0].trace, "episode-2");
    }

    #[test]
    fn centered_waking_delta_recalls_cone_facts_and_rejects_decoy() {
        let d = 16usize;
        let mut cmm = JSpaceCmm::new(d, d, 16);
        let shared = unit_vec(d, 0);
        let make_cone_key = |idx: usize| -> Vec<f32> {
            let mut v: Vec<f32> = shared.iter().map(|x| 0.85 * x).collect();
            v[idx] += 0.52;
            normalize_l2(v)
        };

        for i in 1..=4 {
            let k = make_cone_key(i);
            let mut delta = vec![0.0f32; d];
            delta[i] = i as f32 * 2.0;
            cmm.observe_key(&k, 0.0, 1.0);
            cmm.write_waking_delta(&k, &delta);
        }

        let k3 = make_cone_key(3);
        let k_decoy = make_cone_key(5);
        assert!(cmm.read_waking_delta_centered(&k_decoy, 0.55).is_none());

        let (rep, got) = cmm
            .read_waking_delta_centered(&k3, 0.55)
            .expect("should recall cone fact 3");
        assert!(rep.centered_familiarity > 0.90);
        assert!((got[3] - 6.0).abs() < 1e-5);
    }

    #[test]
    fn centered_cmm_waking_chain_recalls_and_rejects_decoy() {
        let d = 16usize;
        let mut cmm = JSpaceCmm::new(d, d, 16);
        let shared = unit_vec(d, 0);
        let make_cone_key = |idx: usize| -> Vec<f32> {
            let mut v: Vec<f32> = shared.iter().map(|x| 0.85 * x).collect();
            v[idx] += 0.52;
            normalize_l2(v)
        };

        for i in 1..=4 {
            let k = make_cone_key(i);
            let mut d0 = vec![0.0f32; d];
            let mut d1 = vec![0.0f32; d];
            d0[i] = i as f32;
            d1[i] = -(i as f32 * 0.5);
            cmm.observe_key(&k, 0.0, 1.0);
            cmm.write_waking_chain(&k, vec![d0, d1]);
        }

        // Exact cue recalls full multi-step chain.
        let k2 = make_cone_key(2);
        let (rep_exact, ch_exact) = cmm
            .read_waking_chain_centered(&k2, 0.55)
            .expect("exact cone key should recall chain 2");
        assert!(rep_exact.centered_familiarity > 0.90);
        assert_eq!(ch_exact.len(), 2);
        assert!((ch_exact[0][2] - 2.0).abs() < 1e-5);
        assert!((ch_exact[1][2] + 1.0).abs() < 1e-5);

        // Slightly perturbed key in the same direction also recalls chain 2.
        let mut k2_pert = k2.clone();
        k2_pert[9] += 0.15;
        let k2_pert = normalize_l2(k2_pert);
        let (_rep_p, ch_p) = cmm
            .read_waking_chain_centered(&k2_pert, 0.55)
            .expect("perturbed cone key should recall chain 2");
        assert_eq!(ch_p.len(), 2);
        assert!((ch_p[0][2] - 2.0).abs() < 1e-5);

        // Off-topic decoy inside the same shared cone is rejected.
        let k_decoy = make_cone_key(5);
        assert!(cmm.read_waking_chain_centered(&k_decoy, 0.55).is_none());

        // Sleep handoff clears volatile waking chains.
        cmm.consolidate_sleep_decay(0.2);
        assert!(cmm.read_waking_chain_centered(&k2, 0.55).is_none());
    }
}
