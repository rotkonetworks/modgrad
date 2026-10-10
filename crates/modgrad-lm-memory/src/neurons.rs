//! Episodic FFN neurons (docs/design/llm-memory.md §0d): CRI moved from the
//! logits into the residual stream. An FFN layer is a key → value memory;
//! episodes add neurons after block `layer` without touching frozen weights.
//!
//! - Keys: the episode's own centred, unit-norm token states after `layer`.
//! - Gate (pattern separation): for each token, every episode scores the max
//!   cosine over its keys; the best episode fires only if it beats the
//!   runner-up by more than `margin` (calibrated on unrelated text), so
//!   generic tokens that resemble many episodes fire nothing.
//! - Value: one residual write per episode, *solved* (not copied): Adam on
//!   `V_e` alone so that, with the neuron on, the frozen model predicts the
//!   episode's own tokens from their prefixes. The model's own loss, no
//!   oracle.

use modgrad_transformer::seq::{cross_entropy_rows, BlockSaved, Segment};

use crate::lm::FrozenLm;

#[derive(Debug, Clone)]
pub struct EpisodicLayer {
    /// Neurons are added to the residual stream after this block.
    pub layer: usize,
    /// Anisotropy centre of the token states (from calibration text).
    pub center: Vec<f32>,
    /// Firing threshold on (best − runner-up) episode similarity.
    pub margin: f32,
    /// Per episode: centred unit-norm key rows `[n × d]` flat.
    pub keys: Vec<Vec<f32>>,
    /// Per episode: the residual write (zero until solved).
    pub values: Vec<Vec<f32>>,
    /// Per episode: multiplies the gate (0 = ablated).
    pub strength: Vec<f32>,
}

/// Which episode fires on one token, and how strongly.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Firing { pub episode: usize, pub gate: f32 }

impl EpisodicLayer {
    pub fn new(layer: usize, center: Vec<f32>) -> Self {
        EpisodicLayer { layer, center, margin: f32::INFINITY, keys: Vec::new(), values: Vec::new(), strength: Vec::new() }
    }

    pub fn dim(&self) -> usize { self.center.len() }
    pub fn len(&self) -> usize { self.keys.len() }

    fn unit(&self, row: &[f32]) -> Vec<f32> {
        let mut u: Vec<f32> = row.iter().zip(&self.center).map(|(x, c)| x - c).collect();
        let n = u.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-8);
        u.iter_mut().for_each(|x| *x /= n);
        u
    }

    /// Store an episode's token states (`[n × d]`, after `layer`) as keys;
    /// its value starts at zero. Returns the episode index.
    pub fn add(&mut self, states: &[f32]) -> usize {
        let d = self.dim();
        self.keys.push(states.chunks(d).flat_map(|r| self.unit(r)).collect());
        self.values.push(vec![0.0; d]);
        self.strength.push(1.0);
        self.keys.len() - 1
    }

    /// (best, runner-up) similarity and the best episode for one state row.
    fn scores(&self, row: &[f32]) -> (usize, f32, f32) {
        let d = self.dim();
        let u = self.unit(row);
        let (mut best, mut s1, mut s2) = (0usize, f32::NEG_INFINITY, f32::NEG_INFINITY);
        for (e, k) in self.keys.iter().enumerate() {
            let s = k.chunks(d).map(|kr| kr.iter().zip(&u).map(|(a, b)| a * b).sum::<f32>()).fold(f32::NEG_INFINITY, f32::max);
            if s > s1 { s2 = s1; s1 = s; best = e; } else if s > s2 { s2 = s; }
        }
        (best, s1, s2)
    }

    /// Distinctiveness (best − runner-up) of each row; for calibration.
    pub fn distinctiveness(&self, states: &[f32]) -> Vec<f32> {
        states.chunks(self.dim()).map(|r| { let (_, a, b) = self.scores(r); a - b }).collect()
    }

    /// Gate: 0 at `margin`, 1 at `2·margin`, times the episode's strength.
    pub fn fire(&self, row: &[f32]) -> Option<Firing> {
        if self.keys.len() < 2 { return None; }
        let (e, s1, s2) = self.scores(row);
        let g = ((s1 - s2) / self.margin - 1.0).clamp(0.0, 1.0) * self.strength[e];
        (g > 0.0).then_some(Firing { episode: e, gate: g })
    }

    /// Add the fired neurons' values to every row of `h` (`[T × d]`).
    /// Gates are read from `h` before any value is added.
    pub fn apply(&self, h: &mut [f32]) -> Vec<Option<Firing>> {
        let d = self.dim();
        let fired: Vec<Option<Firing>> = h.chunks(d).map(|r| self.fire(r)).collect();
        for (row, f) in h.chunks_mut(d).zip(&fired) {
            if let Some(f) = f {
                for (x, v) in row.iter_mut().zip(&self.values[f.episode]) { *x += f.gate * v; }
            }
        }
        fired
    }
}

/// Settings for solving one episode's value.
#[derive(Debug, Clone, Copy)]
pub struct Solve { pub steps: usize, pub lr: f32, pub max_norm: f32 }

/// Solve episode `e`'s value: Adam on `V_e` only (frozen model), minimising
/// the mean NLL of `toks[1..]` given their prefixes when `V_e` is added after
/// `layer.layer` at the rows where episode `e` fires (gates from the full
/// key set, other neurons off). Returns (NLL before, NLL after).
pub fn solve_value(lm: &FrozenLm, layer: &mut EpisodicLayer, e: usize, toks: &[u32], s: Solve) -> (f32, f32) {
    let m = &lm.model;
    let d = layer.dim();
    let vocab = m.config.vocab_size.get();
    let n = toks.len();
    assert!(n >= 2, "need a prefix and a target");
    let segs = [Segment { start: 0, len: n }];
    let base = lm.token_hidden(toks, layer.layer);
    let gates: Vec<f32> = base.chunks(d).map(|r| match layer.fire(r) { Some(f) if f.episode == e => f.gate, _ => 0.0 }).collect();
    let rows: Vec<usize> = (0..n - 1).collect();
    let targets = &toks[1..];
    let above = layer.layer + 1..m.blocks.len();
    let mut v = layer.values[e].clone();
    let (mut m1, mut m2) = (vec![0.0f32; d], vec![0.0f32; d]);
    let (b1, b2) = (0.9f32, 0.999f32);
    let mut first = f32::NAN;
    let mut last = f32::NAN;
    for step in 0..=s.steps {
        let mut h = base.clone();
        for (row, g) in h.chunks_mut(d).zip(&gates) { for (x, a) in row.iter_mut().zip(&v) { *x += g * a; } }
        let mut saved: Vec<BlockSaved> = vec![BlockSaved::default(); m.blocks.len()];
        for li in above.clone() { m.blocks[li].forward_seq(&mut h, &segs, &m.rope, &m.lambdas, Some(&mut saved[li])); }
        let (logits, _) = m.logits_rows(&h, &rows);
        let (loss, dlogits) = cross_entropy_rows(&logits, targets, vocab);
        if step == 0 { first = loss; }
        last = loss;
        if step == s.steps || gates.iter().all(|g| *g == 0.0) { break; }
        let mut dh = vec![0.0f32; n * d];
        m.backward_logits_rows(&h, &rows, &dlogits, &mut dh);
        for li in above.clone().rev() { m.blocks[li].backward_seq_input(&mut dh, &saved[li], &segs, &m.rope, &m.lambdas); }
        let mut grad = vec![0.0f32; d];
        for (row, g) in dh.chunks(d).zip(&gates) { for (a, x) in grad.iter_mut().zip(row) { *a += g * x; } }
        let t = (step + 1) as i32;
        for i in 0..d {
            m1[i] = b1 * m1[i] + (1.0 - b1) * grad[i];
            m2[i] = b2 * m2[i] + (1.0 - b2) * grad[i] * grad[i];
            let mh = m1[i] / (1.0 - b1.powi(t));
            let vh = m2[i] / (1.0 - b2.powi(t));
            v[i] -= s.lr * mh / (vh.sqrt() + 1e-8);
        }
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > s.max_norm { v.iter_mut().for_each(|x| *x *= s.max_norm / norm); }
    }
    layer.values[e] = v;
    (first, last)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layer_with(keys: &[&[f32]]) -> EpisodicLayer {
        let mut l = EpisodicLayer::new(0, vec![0.0; 3]);
        for k in keys { l.add(k); }
        l.margin = 0.1;
        l
    }

    #[test]
    fn distinct_token_fires_its_episode_and_shared_token_fires_nothing() {
        // Episode 0 has a distinctive token [1,0,0]; both share [0,0,1].
        let l = layer_with(&[&[1.0, 0.0, 0.0, 0.0, 0.0, 1.0], &[0.0, 1.0, 0.0, 0.0, 0.0, 1.0]]);
        assert_eq!(l.fire(&[1.0, 0.0, 0.0]).map(|f| f.episode), Some(0));
        assert_eq!(l.fire(&[0.0, 1.0, 0.0]).map(|f| f.episode), Some(1));
        assert_eq!(l.fire(&[0.0, 0.0, 1.0]), None, "a token both episodes contain is not distinctive");
    }

    #[test]
    fn ablated_episode_never_fires_and_apply_adds_gated_value() {
        let mut l = layer_with(&[&[1.0, 0.0, 0.0], &[0.0, 1.0, 0.0]]);
        l.values[0] = vec![0.0, 0.0, 2.0];
        let mut h = vec![1.0, 0.0, 0.0];
        let f = l.apply(&mut h);
        assert_eq!(f[0].unwrap().gate, 1.0);
        assert_eq!(h, vec![1.0, 0.0, 2.0]);
        l.strength[0] = 0.0;
        assert_eq!(l.fire(&[1.0, 0.0, 0.0]), None);
    }
}
