//! Frozen-LM encoder for episodic `what` / `where_` facets
//! (docs/AFFECT_AND_EPISODIC.md §4).
//!
//! Runs the frozen LM up to a fixed layer and mean-pools the hidden states
//! over the tokens: the facet is never the final-token state alone (CRI:
//! final-token states are dominated by local context). The result carries an
//! [`EncoderId`] naming the model, layer, precision and version, so the
//! episode store refuses facets from any other encoder.

use modgrad_memory::episode::{EncoderId, Facet, Precision};
use modgrad_transformer::model::GptModel;
use modgrad_transformer::seq::Segment;

/// Pooled hidden state of a frozen LM at one layer.
pub struct LmFacetEncoder<'a> {
    lm: &'a GptModel,
    /// Number of decoder blocks run before pooling (`1..=n_blocks`).
    layer: usize,
    id: EncoderId,
    /// Subtracted from every pooled state (see [`Self::calibrated`]).
    center: Option<Vec<f32>>,
}

impl<'a> LmFacetEncoder<'a> {
    /// `layer` = blocks run before pooling. `model`/`precision`/`version`
    /// name the weights; bump `version` whenever the weights or the pooling
    /// change, so old stores are refused instead of silently mismatched.
    pub fn new(lm: &'a GptModel, layer: usize, model: &str, precision: Precision, version: u32) -> Self {
        assert!(layer >= 1 && layer <= lm.blocks.len(),
            "LmFacetEncoder: layer {layer} not in 1..={}", lm.blocks.len());
        let id = EncoderId { model: model.to_string(), layer: layer as u16, precision, version };
        Self { lm, layer, id, center: None }
    }

    /// Subtract the mean pooled state of `calibration` texts from every
    /// facet. Pooled LM states share a large common direction (anisotropy),
    /// which makes all episodes look alike to the index; centering removes
    /// it. The calibration set is part of the encoder: bump `version` when
    /// it changes. Use text disjoint from anything stored or cued.
    pub fn calibrated(mut self, calibration: &[&[u32]]) -> Self {
        assert!(!calibration.is_empty(), "LmFacetEncoder::calibrated: empty calibration set");
        let mut mean = vec![0.0f32; self.dim()];
        for t in calibration {
            for (m, x) in mean.iter_mut().zip(self.pooled(t)) { *m += x; }
        }
        let inv = 1.0 / calibration.len() as f32;
        mean.iter_mut().for_each(|m| *m *= inv);
        self.center = Some(mean);
        self
    }

    pub fn id(&self) -> &EncoderId { &self.id }
    pub fn dim(&self) -> usize { self.lm.config.model_dim.get() }

    /// Mean-pooled hidden state after `layer` blocks over `tokens`, minus the
    /// calibration center if one is set.
    pub fn facet(&self, tokens: &[u32]) -> Facet {
        let mut v = self.pooled(tokens);
        if let Some(c) = &self.center {
            v.iter_mut().zip(c).for_each(|(x, m)| *x -= m);
        }
        Facet { enc: self.id.clone(), v }
    }

    fn pooled(&self, tokens: &[u32]) -> Vec<f32> {
        assert!(!tokens.is_empty(), "LmFacetEncoder::facet: empty token sequence");
        let d = self.dim();
        let mut h = self.lm.embed_seq(tokens);
        let segs = [Segment { start: 0, len: tokens.len() }];
        for block in &self.lm.blocks[..self.layer] {
            block.forward_seq(&mut h, &segs, &self.lm.rope, &self.lm.lambdas, None);
        }
        let mut v = vec![0.0f32; d];
        for row in h.chunks(d) {
            for (a, x) in v.iter_mut().zip(row) { *a += x; }
        }
        let inv = 1.0 / tokens.len() as f32;
        v.iter_mut().for_each(|a| *a *= inv);
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use modgrad_memory::episode::{Affect, Cue, EpisodeStore, Recall, StoreConfig};
    use modgrad_transformer::seq::tiny_llama_model;

    /// End-to-end: episodes keyed by a (tiny, frozen) LM are recalled from a
    /// cue made by the same encoder over the same text, and a different
    /// layer's encoder is refused.
    #[test]
    fn lm_facets_drive_episode_recall() {
        let lm = tiny_llama_model(3);
        let enc = LmFacetEncoder::new(&lm, 2, "tiny-llama", Precision::F32, 1);
        let place = LmFacetEncoder::new(&lm, 1, "tiny-llama", Precision::F32, 1);
        let mut cfg = StoreConfig::new(32, enc.id().clone(), enc.dim(), place.id().clone(), place.dim());
        cfg.index_dim = 512;
        let mut st = EpisodeStore::new(cfg);
        let texts: Vec<Vec<u32>> = (0..12u32).map(|i| (0..6).map(|j| (i * 7 + j * 3 + 1) % 50).collect()).collect();
        let ids: Vec<_> = texts.iter().map(|t| {
            st.store(enc.facet(t), place.facet(&t[..3]), Affect::default()).unwrap()
        }).collect();
        for (t, id) in texts.iter().zip(&ids) {
            let cue = Cue { what: Some(enc.facet(t)), ..Default::default() };
            assert!(matches!(st.peek(&cue).unwrap(), Recall::Hit { id: got, .. } if got == *id));
        }
        // Layer-1 facets are a different encoder for the `what` slot.
        let wrong = Cue { what: Some(place.facet(&texts[0])), ..Default::default() };
        assert!(st.peek(&wrong).is_err());
    }

    #[test]
    fn facet_is_pooled_not_last_token() {
        let lm = tiny_llama_model(2);
        let enc = LmFacetEncoder::new(&lm, 2, "tiny-llama", Precision::F32, 1);
        let a = enc.facet(&[5, 9, 13, 2]);
        let b = enc.facet(&[40, 41, 42, 2]); // same last token, different context
        let diff: f32 = a.v.iter().zip(&b.v).map(|(x, y)| (x - y).abs()).sum();
        assert!(diff > 1e-3, "facets of different texts must differ");
        assert_eq!(a.v.len(), enc.dim());
    }
}
