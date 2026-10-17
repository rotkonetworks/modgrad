//! Jacobian lens (Anthropic, "Verbalizable Representations Form a Global
//! Workspace in Language Models"; reference: github.com/anthropics/jacobian-lens):
//! read what a hidden vector at layer `l` is disposed to make the model say,
//! `lens_l(v) = unembed(J_l v)`, with `J_l = E[∂h_final / ∂h_l]` averaged
//! over a corpus: over prompts and source positions, summed over the
//! current and later target positions.
//!
//! This module applies `J_l` to given vectors without forming the matrix
//! (a `d × d` fit costs `d` backward passes per prompt): `J_l v` by central
//! finite differences, perturbing the source row by `±ε v` in packed copies
//! of each prompt and differencing the final-layer rows. Cheap for a few
//! vectors; the full fitted lens is the alternative when many are needed.

use super::model::GptModel;
use super::seq::Segment;

/// Hidden states after block `layer` for each corpus prompt.
pub struct LensCorpus { pub layer: usize, pub states: Vec<Vec<f32>>, pub lens: Vec<usize> }

impl LensCorpus {
    /// Run `prompts` through blocks `0..=layer` once (reused for every
    /// vector transported).
    pub fn new(model: &GptModel, layer: usize, prompts: &[Vec<u32>]) -> Self {
        assert!(layer + 1 < model.blocks.len(), "lens layer {layer} must be below the last block");
        let mut states = Vec::new();
        let mut lens = Vec::new();
        for p in prompts.iter().filter(|p| p.len() >= 2) {
            let mut h = model.embed_seq(p);
            model.forward_blocks_seq(&mut h, &[Segment { start: 0, len: p.len() }], 0..layer + 1);
            states.push(h);
            lens.push(p.len());
        }
        assert!(!states.is_empty(), "lens corpus has no prompt of length ≥ 2");
        LensCorpus { layer, states, lens }
    }
}

/// `J_l v` for each `v` (`[d]`), by central differences with step `eps`
/// times the vector's own norm. Every prompt and every source position is a
/// packed segment: `2 × Σ prompt lengths` copies per vector.
pub fn transport(model: &GptModel, corpus: &LensCorpus, vs: &[Vec<f32>], eps: f32) -> Vec<Vec<f32>> {
    transport_sampled(model, corpus, vs, eps, usize::MAX)
}

/// [`transport`] averaging over at most `max_sources` evenly spaced source
/// positions per prompt (all of them if the prompt is shorter): the same
/// expectation, estimated with fewer packed copies.
pub fn transport_sampled(model: &GptModel, corpus: &LensCorpus, vs: &[Vec<f32>], eps: f32, max_sources: usize) -> Vec<Vec<f32>> {
    let d = model.config.model_dim.get();
    let range = corpus.layer + 1..model.blocks.len();
    vs.iter().map(|v| {
        assert_eq!(v.len(), d, "lens vector must be model_dim long");
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
        let step = eps / norm;
        let mut acc = vec![0.0f64; d];
        let mut n_src = 0usize;
        for (h0, &n) in corpus.states.iter().zip(&corpus.lens) {
            // Copies: (source s, sign) for each sampled source.
            let srcs: Vec<usize> = if n <= max_sources { (0..n).collect() } else { (0..max_sources).map(|i| i * n / max_sources).collect() };
            let mut h = Vec::with_capacity(2 * srcs.len() * n * d);
            let mut segs = Vec::with_capacity(2 * srcs.len());
            for &s in &srcs {
                for sign in [1.0f32, -1.0] {
                    let start = h.len() / d;
                    h.extend_from_slice(h0);
                    for (x, dv) in h[(start + s) * d..(start + s + 1) * d].iter_mut().zip(v) { *x += sign * step * dv; }
                    segs.push(Segment { start, len: n });
                }
            }
            model.forward_blocks_seq(&mut h, &segs, range.clone());
            for (si, &s) in srcs.iter().enumerate() {
                let (p, m) = (segs[2 * si].start, segs[2 * si + 1].start);
                for t in s..n {
                    for j in 0..d {
                        acc[j] += (h[(p + t) * d + j] - h[(m + t) * d + j]) as f64 / (2.0 * step as f64);
                    }
                }
                n_src += 1;
            }
        }
        acc.iter().map(|x| (x / n_src as f64) as f32).collect()
    }).collect()
}

/// Decode a final-layer vector with the model's own head (final norm, then
/// unembedding): logits over the vocabulary.
pub fn unembed(model: &GptModel, v: &[f32]) -> Vec<f32> { model.logits_rows(v, &[0]).0 }

/// `lens_l(v)` for each vector: transport, then unembed.
pub fn lens(model: &GptModel, corpus: &LensCorpus, vs: &[Vec<f32>], eps: f32) -> Vec<Vec<f32>> {
    transport(model, corpus, vs, eps).iter().map(|t| unembed(model, t)).collect()
}

/// Rank (0 = top) of token `t` in `logits`.
pub fn rank_of(logits: &[f32], t: u32) -> usize {
    let x = logits[t as usize];
    logits.iter().filter(|&&y| y > x).count()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::seq::tiny_llama_model;

    /// Transport is linear in the vector (J(a·u + b·w) = a·Ju + b·Jw), and
    /// the finite-difference step doesn't matter at small ε.
    #[test]
    fn transport_is_linear_and_step_stable() {
        let model = tiny_llama_model(3);
        let d = model.config.model_dim.get();
        let corpus = LensCorpus::new(&model, 0, &[vec![3, 17, 42, 8], vec![9, 1, 30]]);
        let u: Vec<f32> = (0..d).map(|i| ((i * 7 % 11) as f32 - 5.0) * 0.1).collect();
        let w: Vec<f32> = (0..d).map(|i| ((i * 3 % 13) as f32 - 6.0) * 0.1).collect();
        let mix: Vec<f32> = u.iter().zip(&w).map(|(a, b)| 2.0 * a - 0.5 * b).collect();
        let t = transport(&model, &corpus, &[u.clone(), w.clone(), mix], 1e-2);
        let rel = |a: &[f32], b: &[f32]| {
            let num: f32 = a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum::<f32>().sqrt();
            num / b.iter().map(|y| y * y).sum::<f32>().sqrt().max(1e-12)
        };
        let want: Vec<f32> = t[0].iter().zip(&t[1]).map(|(a, b)| 2.0 * a - 0.5 * b).collect();
        assert!(rel(&t[2], &want) < 2e-2, "nonlinear: {}", rel(&t[2], &want));
        let t2 = transport(&model, &corpus, &[u], 3e-3);
        assert!(rel(&t2[0], &t[0]) < 2e-2, "step-sensitive: {}", rel(&t2[0], &t[0]));
    }

    /// On a model whose upper blocks are the identity (zero output weights),
    /// h_final = h_l, so J_l v sums v over its own and later positions: the
    /// average number of targets per source times v.
    #[test]
    fn identity_upper_blocks_transport_scales_v() {
        let mut model = tiny_llama_model(4);
        for b in model.blocks.iter_mut().skip(1) {
            b.attn.weights.wo.data.iter_mut().for_each(|x| *x = 0.0);
            b.swiglu.as_mut().unwrap().weights.down.data.iter_mut().for_each(|x| *x = 0.0);
        }
        let d = model.config.model_dim.get();
        let corpus = LensCorpus::new(&model, 0, &[vec![3, 17, 42, 8]]);
        let v: Vec<f32> = (0..d).map(|i| (i as f32 * 0.37).sin()).collect();
        let t = transport(&model, &corpus, &[v.clone()], 1e-2);
        // Sources 0..4 have 4,3,2,1 targets that include themselves; only the
        // source row changes, so Σ_t Δh_t = Δh_s: J v = v (each source counts once).
        for (a, b) in t[0].iter().zip(&v) { assert!((a - b).abs() < 1e-2 * (1.0 + b.abs()), "{a} vs {b}"); }
    }
}
