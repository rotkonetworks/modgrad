//! Two-layer episode keys (ctm-lm.md §10.1): a *trigger* ("have I
//! experienced this?") from an early layer's per-token states compared by
//! MaxSim, and an *index* ("which episode?") from a late layer's mean state,
//! both standardised per dimension with fixed calibration statistics.
//!
//! Measured (bin/key_sweep, no training): SmolLM2-360M trigger layer 7 AUC
//! 0.940 stored-vs-never-seen; index layer 27 named recall@1 96.7%. Centring
//! alone instead of standardising drops the index to 21%.

use serde::{Deserialize, Serialize};

use crate::lm::FrozenLm;
use modgrad_transformer::seq::Segment;

/// Per-dimension mean and inverse standard deviation of one layer's token
/// states over calibration text. Part of a key's identity: changing it means
/// re-keying every stored episode.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LayerStats { pub layer: usize, pub mu: Vec<f32>, pub inv_sd: Vec<f32> }

impl LayerStats {
    pub fn from_rows(layer: usize, rows: &[f32], d: usize) -> Self {
        let n = (rows.len() / d) as f32;
        let mut mu = vec![0.0f32; d];
        for r in rows.chunks(d) { for (a, x) in mu.iter_mut().zip(r) { *a += x / n; } }
        let mut var = vec![0.0f32; d];
        for r in rows.chunks(d) { for ((v, x), m) in var.iter_mut().zip(r).zip(&mu) { *v += (x - m).powi(2) / n; } }
        LayerStats { layer, mu, inv_sd: var.iter().map(|v| 1.0 / v.sqrt().max(1e-6)).collect() }
    }

    /// Standardise each row and scale it to unit length.
    pub fn standardise(&self, rows: &[f32]) -> Vec<f32> {
        let d = self.mu.len();
        let mut v = rows.to_vec();
        for r in v.chunks_mut(d) {
            for ((x, m), s) in r.iter_mut().zip(&self.mu).zip(&self.inv_sd) { *x = (*x - m) * s; }
            let n = r.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-8);
            r.iter_mut().for_each(|x| *x /= n);
        }
        v
    }
}

/// Which layers produce the trigger and the index, with their statistics.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct KeyConfig { pub trigger: LayerStats, pub index: LayerStats }

/// An episode's two keys.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct EpisodeKeys {
    /// Standardised unit token rows at the trigger layer, `[T × d]`.
    pub trigger: Vec<f32>,
    /// Standardised unit mean of the index layer's standardised rows, `[d]`.
    pub index: Vec<f32>,
}

/// Token states after each block in `layers` for `toks`, in one pass.
fn states_at(lm: &FrozenLm, toks: &[u32], layers: &[usize]) -> Vec<Vec<f32>> {
    let m = &lm.model;
    let segs = [Segment { start: 0, len: toks.len() }];
    let mut h = m.embed_seq(toks);
    let last = *layers.iter().max().expect("a layer");
    let mut out = vec![Vec::new(); layers.len()];
    for (i, blk) in m.blocks.iter().enumerate().take(last + 1) {
        blk.forward_seq(&mut h, &segs, &m.rope, &m.lambdas, None);
        for (j, &l) in layers.iter().enumerate() { if l == i { out[j] = h.clone(); } }
    }
    out
}

fn unit_mean(rows: &[f32], d: usize) -> Vec<f32> {
    let t = (rows.len() / d) as f32;
    let mut m = vec![0.0f32; d];
    for r in rows.chunks(d) { for (a, x) in m.iter_mut().zip(r) { *a += x / t; } }
    let n = m.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-8);
    m.iter_mut().for_each(|x| *x /= n);
    m
}

impl KeyConfig {
    /// Statistics from calibration texts (disjoint from anything stored).
    pub fn calibrate(lm: &FrozenLm, trigger_layer: usize, index_layer: usize, calibration: &[&str]) -> Self {
        let d = lm.model.config.model_dim.get();
        let (mut tr, mut ix) = (Vec::new(), Vec::new());
        for t in calibration {
            let s = states_at(lm, &lm.encode(t), &[trigger_layer, index_layer]);
            tr.extend_from_slice(&s[0]);
            ix.extend_from_slice(&s[1]);
        }
        KeyConfig { trigger: LayerStats::from_rows(trigger_layer, &tr, d), index: LayerStats::from_rows(index_layer, &ix, d) }
    }

    pub fn dim(&self) -> usize { self.index.mu.len() }

    /// Both keys of a text, from one forward pass.
    pub fn keys(&self, lm: &FrozenLm, toks: &[u32]) -> EpisodeKeys {
        let s = states_at(lm, toks, &[self.trigger.layer, self.index.layer]);
        EpisodeKeys { trigger: self.trigger.standardise(&s[0]), index: unit_mean(&self.index.standardise(&s[1]), self.dim()) }
    }

    /// Trigger score: mean over query tokens of the best cosine against the
    /// episode's tokens (MaxSim).
    pub fn trigger_score(&self, query: &EpisodeKeys, episode: &EpisodeKeys) -> f32 {
        let d = self.dim();
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
        let q = query.trigger.chunks(d);
        let n = query.trigger.len() / d;
        q.map(|qr| episode.trigger.chunks(d).map(|er| dot(qr, er)).fold(f32::NEG_INFINITY, f32::max)).sum::<f32>() / n as f32
    }

    /// Index score: cosine of the mean keys.
    pub fn index_score(&self, query: &EpisodeKeys, episode: &EpisodeKeys) -> f32 {
        query.index.iter().zip(&episode.index).map(|(a, b)| a * b).sum()
    }
}

/// Recall with the two keys: if the best trigger score clears `threshold`,
/// return episodes ranked by the index; otherwise nothing ("never seen").
pub fn recall<'a>(cfg: &KeyConfig, query: &EpisodeKeys, store: &'a [EpisodeKeys], threshold: f32, k: usize) -> Option<Vec<(usize, f32)>> {
    let best = store.iter().map(|e| cfg.trigger_score(query, e)).fold(f32::NEG_INFINITY, f32::max);
    if best < threshold { return None; }
    let mut ranked: Vec<(usize, f32)> = store.iter().enumerate().map(|(i, e)| (i, cfg.index_score(query, e))).collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    ranked.truncate(k);
    Some(ranked)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn standardise_removes_a_dominant_dimension() {
        // Dimension 0 is huge and constant across rows (an outlier dim);
        // raw rows are near-collinear, standardised ones are not.
        let d = 3;
        let rows = vec![100.0, 1.0, 0.0, 100.0, 0.0, 1.0, 100.0, -1.0, 0.0, 100.0, 0.0, -1.0];
        let mut st = LayerStats::from_rows(0, &rows, d);
        st.inv_sd[0] = 1.0; // zero variance → keep finite
        let a = st.standardise(&rows[0..3]);
        let b = st.standardise(&rows[3..6]);
        let cos: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
        let raw_cos = (100.0f32 * 100.0) / (100.0f32.powi(2) + 1.0);
        assert!(raw_cos > 0.99);
        assert!(cos.abs() < 0.1, "standardised rows should be near-orthogonal, got {cos}");
    }

    #[test]
    fn recall_is_gated_by_the_trigger() {
        let d = 2;
        let st = LayerStats { layer: 0, mu: vec![0.0; d], inv_sd: vec![1.0; d] };
        let cfg = KeyConfig { trigger: st.clone(), index: st };
        let e = |t: &[f32], i: &[f32]| EpisodeKeys { trigger: t.to_vec(), index: i.to_vec() };
        let store = vec![e(&[1.0, 0.0], &[1.0, 0.0]), e(&[0.0, 1.0], &[0.0, 1.0])];
        let seen = e(&[1.0, 0.0], &[1.0, 0.0]);
        let unseen = e(&[-1.0, 0.0], &[1.0, 0.0]);
        assert_eq!(recall(&cfg, &seen, &store, 0.5, 1).unwrap()[0].0, 0);
        assert!(recall(&cfg, &unseen, &store, 0.5, 1).is_none());
    }
}
