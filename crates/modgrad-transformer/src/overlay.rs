//! An additive per-block ΔW over frozen f32 weights (ctm-lm.md §15, the
//! plastic tier). The seq path ([`crate::seq`]) runs each listed projection
//! as one GEMM on `W + ΔW`, materialised by the same elementwise add as
//! writing ΔW into W, so an overlaid forward has the bits of the mutated
//! model while W itself is never touched. Weight gradients from
//! [`GptModel::lm_grads_overlaid`] are wrt `W + ΔW`, which equal those wrt ΔW.
//!
//! Seq path only: the per-token host path (`forward_prefill` / `forward_one`)
//! and `forward_incremental` ignore overlays.

use crate::block::TransformerBlock;
use crate::model::GptModel;

/// A Llama block's projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Proj { Wq, Wk, Wv, Wo, Gate, Up, Down }

impl Proj {
    /// `(rows, cols)` of this projection in `b` (PyTorch Linear layout: out × in).
    pub fn dims(self, b: &TransformerBlock) -> (usize, usize) {
        let w = &b.attn.weights;
        let m = &b.swiglu.as_ref().expect("llama block").weights;
        match self {
            Proj::Wq => (w.wq.rows, w.wq.cols), Proj::Wk => (w.wk.rows, w.wk.cols),
            Proj::Wv => (w.wv.rows, w.wv.cols), Proj::Wo => (w.wo.rows, w.wo.cols),
            Proj::Gate => (m.gate.rows, m.gate.cols), Proj::Up => (m.up.rows, m.up.cols),
            Proj::Down => (m.down.rows, m.down.cols),
        }
    }

    /// The f32 weights of this projection in `b`, mutably (drops a device copy).
    pub fn weights_mut(self, b: &mut TransformerBlock) -> &mut [f32] {
        let w = &mut b.attn.weights;
        let m = &mut b.swiglu.as_mut().expect("llama block").weights;
        match self {
            Proj::Wq => w.wq.as_mut_slice(), Proj::Wk => w.wk.as_mut_slice(),
            Proj::Wv => w.wv.as_mut_slice(), Proj::Wo => w.wo.as_mut_slice(),
            Proj::Gate => m.gate.as_mut_slice(), Proj::Up => m.up.as_mut_slice(),
            Proj::Down => m.down.as_mut_slice(),
        }
    }
}

/// One overlaid projection: `delta` is `rows × cols`, laid out as the weight.
#[derive(Debug, Clone, PartialEq)]
pub struct OverlayEntry { pub block: usize, pub proj: Proj, pub delta: Vec<f32> }

/// Additive ΔW on any set of block projections, at most one entry each.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct WeightOverlay { pub entries: Vec<OverlayEntry> }

impl WeightOverlay {
    /// Zero ΔW on each `(block, proj)` of `model`, in the given order.
    pub fn zeros(model: &GptModel, sites: &[(usize, Proj)]) -> Self {
        let entries = sites.iter().map(|&(block, proj)| {
            let (r, c) = proj.dims(&model.blocks[block]);
            OverlayEntry { block, proj, delta: vec![0.0; r * c] }
        }).collect();
        let o = WeightOverlay { entries };
        assert!(o.entries.iter().enumerate().all(|(i, e)| !o.entries[..i].iter().any(|x| (x.block, x.proj) == (e.block, e.proj))), "duplicate overlay site");
        o
    }

    pub fn get(&self, block: usize, proj: Proj) -> Option<&[f32]> {
        self.entries.iter().find(|e| e.block == block && e.proj == proj).map(|e| e.delta.as_slice())
    }

    /// `W += ΔW` in place: what the overlay stands for, made permanent.
    pub fn add_into(&self, model: &mut GptModel) {
        for e in &self.entries {
            let w = e.proj.weights_mut(&mut model.blocks[e.block]);
            assert_eq!(w.len(), e.delta.len(), "overlay shape, block {} {:?}", e.block, e.proj);
            for (x, dx) in w.iter_mut().zip(&e.delta) { *x += dx; }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::seq::{single_segment, tiny_llama_model, Segment};

    const ALL: [Proj; 7] = [Proj::Wq, Proj::Wk, Proj::Wv, Proj::Wo, Proj::Gate, Proj::Up, Proj::Down];
    const TOKS: [u32; 9] = [3, 17, 42, 8, 9, 1, 30, 22, 5];

    fn logits(m: &GptModel, ov: Option<&WeightOverlay>) -> Vec<f32> {
        let mut h = m.embed_seq(&TOKS);
        m.forward_blocks_seq_overlaid(&mut h, &single_segment(TOKS.len()), 0..m.blocks.len(), ov);
        m.logits_rows(&h, &(0..TOKS.len()).collect::<Vec<_>>()).0
    }

    fn grads(m: &GptModel, ov: Option<&WeightOverlay>) -> (f32, Vec<Vec<f32>>) {
        let segs = [Segment { start: 0, len: 5 }, Segment { start: 5, len: 4 }];
        let (l, g) = m.lm_grads_overlaid(&TOKS, &segs, &[0, 1, 2, 3, 5, 6, 7], &[17, 42, 8, 9, 1, 30, 22], ov);
        (l, g.parts().into_iter().cloned().collect())
    }

    fn random(m: &GptModel, sites: &[(usize, Proj)], seed: u64) -> WeightOverlay {
        let mut o = WeightOverlay::zeros(m, sites);
        let mut s = seed;
        for e in &mut o.entries {
            for x in &mut e.delta {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                *x = ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.1;
            }
        }
        o
    }

    /// (a) No overlay and a zero overlay on every projection are today's forward and gradients, bit for bit.
    #[test]
    fn none_and_zero_overlay_are_bit_identical() {
        let m = tiny_llama_model(11);
        let today = m.forward_seq_logits(&TOKS);
        let sites: Vec<(usize, Proj)> = (0..m.blocks.len()).flat_map(|b| ALL.map(|p| (b, p))).collect();
        let zero = WeightOverlay::zeros(&m, &sites);
        assert_eq!(logits(&m, None), today);
        assert_eq!(logits(&m, Some(&zero)), today);
        let segs = [Segment { start: 0, len: 5 }, Segment { start: 5, len: 4 }];
        let (l0, g0) = m.lm_grads(&TOKS, &segs, &[0, 1, 2, 3, 5, 6, 7], &[17, 42, 8, 9, 1, 30, 22]);
        let g0: Vec<Vec<f32>> = g0.parts().into_iter().cloned().collect();
        assert_eq!(grads(&m, None), (l0, g0.clone()));
        assert_eq!(grads(&m, Some(&zero)), (l0, g0));
    }

    /// (b) An overlaid forward equals the base weights with ΔW written in
    /// place, and so do its gradients (the gradient wrt ΔW is the one wrt W).
    #[test]
    fn overlay_equals_weights_mutated_in_place() {
        let base = tiny_llama_model(11);
        let ov = random(&base, &[(0, Proj::Down), (1, Proj::Wq), (1, Proj::Gate), (2, Proj::Wo), (2, Proj::Wv), (2, Proj::Up), (0, Proj::Wk)], 5);
        let mut mutated = tiny_llama_model(11);
        ov.add_into(&mut mutated);
        let (a, b) = (logits(&base, Some(&ov)), logits(&mutated, None));
        assert_ne!(a, logits(&base, None), "the overlay must change the logits");
        let max = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert!(max < 1e-5, "max |Δlogit| {max}");
        assert_eq!(a, b, "same arithmetic as the in-place write");
        assert_eq!(grads(&base, Some(&ov)), grads(&mutated, None));
    }
}
