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
//! vectors. When many are needed (the whole vocabulary, for sparse
//! decomposition), [`jacobian`] forms the matrix by reverse mode and
//! [`lens_vectors`] gives every token's J-lens vector.

use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;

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

/// Reverse mode: `Jᵀ u` for final-layer cotangents `us` (`[d]` each), with
/// the same `J` as [`transport`] (mean over prompts and sources, sum over
/// targets at and after the source). One backward per (cotangent, prompt):
/// seeding `u` at every final row gives every source's sum over its targets
/// at once (causality zeroes targets before the source). Exact, no step.
pub fn cotransport(model: &GptModel, corpus: &LensCorpus, us: &[Vec<f32>]) -> Vec<Vec<f32>> {
    use super::seq::BlockSaved;
    let d = model.config.model_dim.get();
    let range = corpus.layer + 1..model.blocks.len();
    // Forward once per prompt, keeping what backward needs.
    let saved: Vec<Vec<BlockSaved>> = corpus.states.iter().zip(&corpus.lens).map(|(h0, &n)| {
        let segs = [Segment { start: 0, len: n }];
        let mut h = h0.clone();
        range.clone().map(|li| { let mut sv = BlockSaved::default(); model.blocks[li].forward_seq(&mut h, &segs, &model.rope, &model.lambdas, Some(&mut sv)); sv }).collect()
    }).collect();
    let n_src: usize = corpus.lens.iter().sum();
    us.iter().map(|u| {
        assert_eq!(u.len(), d, "cotangent must be model_dim long");
        let mut acc = vec![0.0f64; d];
        for (sv, &n) in saved.iter().zip(&corpus.lens) {
            let segs = [Segment { start: 0, len: n }];
            let mut dh: Vec<f32> = (0..n).flat_map(|_| u.iter().copied()).collect();
            for (k, li) in range.clone().enumerate().rev() {
                model.blocks[li].backward_seq_input(&mut dh, &sv[k], &segs, &model.rope, &model.lambdas);
            }
            for row in dh.chunks(d) { for (a, x) in acc.iter_mut().zip(row) { *a += *x as f64; } }
        }
        acc.iter().map(|x| (x / n_src as f64) as f32).collect()
    }).collect()
}

/// The whole lens map at `corpus.layer`, by reverse mode: row `i` is
/// `Jᵀ e_i`, so `(J v)_i = row_i · v`. `[d × d]` flat; `d` backward passes
/// per prompt, `batch` of them at once as packed copies of the prompt (one
/// segment per output dimension, so the GEMMs see `batch × n` rows).
pub fn jacobian(model: &GptModel, corpus: &LensCorpus, batch: usize) -> Vec<f32> {
    use super::seq::BlockSaved;
    let d = model.config.model_dim.get();
    let range = corpus.layer + 1..model.blocks.len();
    let n_src: usize = corpus.lens.iter().sum();
    let mut out = vec![0.0f64; d * d];
    for i0 in (0..d).step_by(batch.max(1)) {
        let b = batch.max(1).min(d - i0);
        for (h0, &n) in corpus.states.iter().zip(&corpus.lens) {
            let segs: Vec<Segment> = (0..b).map(|c| Segment { start: c * n, len: n }).collect();
            let mut h: Vec<f32> = (0..b).flat_map(|_| h0.iter().copied()).collect();
            let saved: Vec<BlockSaved> = range.clone().map(|li| {
                let mut sv = BlockSaved::default();
                model.blocks[li].forward_seq(&mut h, &segs, &model.rope, &model.lambdas, Some(&mut sv));
                sv
            }).collect();
            let mut dh = vec![0.0f32; b * n * d];
            for c in 0..b { for t in 0..n { dh[(c * n + t) * d + i0 + c] = 1.0; } }
            for (k, li) in range.clone().enumerate().rev() {
                model.blocks[li].backward_seq_input(&mut dh, &saved[k], &segs, &model.rope, &model.lambdas);
            }
            for c in 0..b {
                let row = &mut out[(i0 + c) * d..(i0 + c + 1) * d];
                for t in 0..n { for (a, x) in row.iter_mut().zip(&dh[(c * n + t) * d..(c * n + t + 1) * d]) { *a += *x as f64; } }
            }
        }
    }
    out.iter().map(|x| (x / n_src as f64) as f32).collect()
}

/// [`jacobian`] for every source layer at once: `out[l]` is J for the
/// state after block `l` (`l` in `0..n_blocks - 1`), `[d × d]` rows `Jᵀ e_i`,
/// from one reverse sweep per batch (the gradient is read at each block
/// boundary on the way down). Sources are positions `skip_first..` of each
/// prompt (early positions carry start-of-text artifacts); targets are all
/// positions at and after the source. Prompts start from the embeddings.
pub fn jacobian_all(model: &GptModel, prompts: &[Vec<u32>], skip_first: usize, batch: usize) -> Vec<Vec<f32>> {
    use super::seq::BlockSaved;
    let d = model.config.model_dim.get();
    let nb = model.blocks.len();
    let mut out = vec![vec![0.0f64; d * d]; nb - 1];
    let n_src: usize = prompts.iter().map(|p| p.len().saturating_sub(skip_first)).sum();
    assert!(n_src > 0, "no source positions");
    for i0 in (0..d).step_by(batch.max(1)) {
        let b = batch.max(1).min(d - i0);
        for p in prompts {
            let n = p.len();
            let segs: Vec<Segment> = (0..b).map(|c| Segment { start: c * n, len: n }).collect();
            let toks: Vec<u32> = (0..b).flat_map(|_| p.iter().copied()).collect();
            let mut h = model.embed_seq(&toks);
            let saved: Vec<BlockSaved> = model.blocks.iter().map(|blk| {
                let mut sv = BlockSaved::default();
                blk.forward_seq(&mut h, &segs, &model.rope, &model.lambdas, Some(&mut sv));
                sv
            }).collect();
            let mut dh = vec![0.0f32; b * n * d];
            for c in 0..b { for t in 0..n { dh[(c * n + t) * d + i0 + c] = 1.0; } }
            for li in (1..nb).rev() {
                model.blocks[li].backward_seq_input(&mut dh, &saved[li], &segs, &model.rope, &model.lambdas);
                // dh is now ∂/∂(state after block li − 1).
                let acc = &mut out[li - 1];
                for c in 0..b {
                    let row = &mut acc[(i0 + c) * d..(i0 + c + 1) * d];
                    for t in skip_first..n { for (a, x) in row.iter_mut().zip(&dh[(c * n + t) * d..(c * n + t + 1) * d]) { *a += *x as f64; } }
                }
            }
        }
    }
    out.into_iter().map(|j| j.iter().map(|x| (x / n_src as f64) as f32).collect()).collect()
}

/// Every token's J-lens vector at the layer `jac` was fitted for: `v_t =
/// Jᵀ u_t` with `u_t` the token's final-layer cotangent, so `v_t · h` ranks
/// tokens as the lens does. `[vocab × d]` flat.
pub fn lens_vectors(model: &GptModel, jac: &[f32]) -> Vec<f32> {
    let d = model.config.model_dim.get();
    let vocab = model.config.vocab_size.get();
    assert_eq!(jac.len(), d * d, "jacobian must be d × d");
    let u: Vec<f32> = (0..vocab).flat_map(|t| token_cotangent(model, t as u32)).collect();
    // V = U · Jrows, i.e. U · (Jrowsᵀ)ᵀ for gemm_nt.
    let mut jt = vec![0.0f32; d * d];
    for i in 0..d { for j in 0..d { jt[j * d + i] = jac[i * d + j]; } }
    let mut v = vec![0.0f32; vocab * d];
    super::seq::gemm_nt(&u, super::tensor::WeightView::F32(&jt), &mut v, vocab, d, d);
    v
}

/// Sparse non-negative decomposition (the J-space component, §2.3 of the
/// workspace paper): for each of the `m` rows of `xs` (`[m × d]`), at most
/// `k` atoms of `dict` (`[n × d]`, rows) with non-negative coefficients,
/// chosen greedily by correlation with the residual against unit-normalised
/// atoms (non-negative orthogonal matching pursuit), refitting all chosen
/// coefficients each step by projected gradient. Returns `(atom, coef)` per
/// row, coefficients on the unit-normalised atoms.
pub fn sparse_nonneg(dict: &[f32], n: usize, d: usize, xs: &[f32], m: usize, k: usize) -> Vec<Vec<(u32, f32)>> {
    use rayon::prelude::*;
    assert!(dict.len() == n * d && xs.len() == m * d);
    let unit: Vec<f32> = dict.par_chunks(d).flat_map_iter(|a| {
        let nn = a.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
        a.iter().map(move |x| x / nn)
    }).collect();
    let mut resid = xs.to_vec();
    let mut chosen: Vec<Vec<u32>> = vec![Vec::new(); m];
    let mut coefs: Vec<Vec<f32>> = vec![Vec::new(); m];
    let mut corr = vec![0.0f32; m * n];
    for _ in 0..k {
        super::seq::gemm_nt(&resid, super::tensor::WeightView::F32(&unit), &mut corr, m, d, n);
        let picks: Vec<Option<u32>> = corr.par_chunks(n).zip(chosen.par_iter()).map(|(c, ch)| {
            let mut best: Option<(u32, f32)> = None;
            for (j, &v) in c.iter().enumerate() {
                if v > 1e-9 && best.is_none_or(|b| v > b.1) && !ch.contains(&(j as u32)) { best = Some((j as u32, v)); }
            }
            best.map(|b| b.0)
        }).collect();
        if picks.iter().all(Option::is_none) { break; }
        resid.par_chunks_mut(d).zip(chosen.par_iter_mut()).zip(coefs.par_iter_mut()).zip(picks.par_iter()).enumerate()
            .for_each(|(r, (((res, ch), cf), p))| {
                let Some(p) = p else { return };
                ch.push(*p);
                let s = ch.len();
                let atom = |j: usize| &unit[ch[j] as usize * d..(ch[j] as usize + 1) * d];
                let x = &xs[r * d..(r + 1) * d];
                let g: Vec<f32> = (0..s * s).map(|ij| atom(ij / s).iter().zip(atom(ij % s)).map(|(a, b)| a * b).sum()).collect();
                let b: Vec<f32> = (0..s).map(|j| atom(j).iter().zip(x).map(|(a, b)| a * b).sum()).collect();
                // Step 1 / (Gershgorin bound on G's largest eigenvalue).
                let lmax = (0..s).map(|i| (0..s).map(|j| g[i * s + j].abs()).sum::<f32>()).fold(0.0f32, f32::max).max(1e-6);
                let mut c: Vec<f32> = cf.iter().copied().chain(std::iter::once(b[s - 1].max(0.0))).collect();
                for _ in 0..200 {
                    let grad: Vec<f32> = (0..s).map(|i| (0..s).map(|j| g[i * s + j] * c[j]).sum::<f32>() - b[i]).collect();
                    for (ci, gi) in c.iter_mut().zip(&grad) { *ci = (*ci - gi / lmax).max(0.0); }
                }
                res.copy_from_slice(x);
                for (j, cj) in c.iter().enumerate() { for (rr, a) in res.iter_mut().zip(atom(j)) { *rr -= cj * a; } }
                *cf = c;
            });
    }
    chosen.into_iter().zip(coefs).map(|(ch, cf)| ch.into_iter().zip(cf).filter(|(_, c)| *c > 0.0).collect()).collect()
}

/// The reconstruction `Σ c · unit(atom)` of one sparse code.
pub fn reconstruct(dict: &[f32], d: usize, code: &[(u32, f32)]) -> Vec<f32> {
    let mut out = vec![0.0f32; d];
    for &(a, c) in code {
        let row = &dict[a as usize * d..(a as usize + 1) * d];
        let nn = row.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
        for (o, x) in out.iter_mut().zip(row) { *o += c * x / nn; }
    }
    out
}

/// The final-layer cotangent of token `t`'s logit, up to a positive scale
/// per row: the unembedding row times the final norm's gain. `uᵀ(J v)` then
/// ranks tokens as the lens does, without forming `J v`.
pub fn token_cotangent(model: &GptModel, t: u32) -> Vec<f32> {
    let g = model.final_norm.scale.as_slice();
    model.lm_head.row_f32(t as usize).iter().zip(g).map(|(w, s)| w * s).collect()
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

/// Second-moment pullback metric `M = E[J^T J]` estimated with Gaussian
/// Hutchinson probes (JLD, Saini et al. 2026, arXiv:2610.05967), plus
/// per-prompt per-position Jacobian energies `E[||J_{t} v||^2]` (Yan et al.
/// 2026, arXiv:2608.25347).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct JldMetric {
    pub d: usize,
    pub n_src: usize,
    pub n_probes: usize,
    /// Symmetric `[d × d]` row-major pullback metric tensor `E[J^T J]`.
    pub metric: Vec<f32>,
    /// Per-prompt `[len]` token-position squared Jacobian sensitivity energies.
    pub energies: Vec<Vec<f32>>,
}

/// Flat orthonormal top-`k` eigenspace `U_k` of a [`JldMetric`] (`[k × d]`,
/// row-major). Distance `||U_k (a - b)||_2` measures sensitivity-weighted
/// proximity in the output-facing subspace without needing a vocab head.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct JldBasis {
    pub k: usize,
    pub d: usize,
    /// Orthonormal eigenvector rows `[k × d]`, sorted by descending eigenvalue.
    pub basis: Vec<f32>,
    /// Top-`k` eigenvalues sorted descending.
    pub eigenvalues: Vec<f32>,
    /// Trace of the full metric tensor (`sum_i M_{ii}`).
    pub trace: f32,
}

impl JldBasis {
    /// Project `x` (`[d]`) into the `k`-dimensional JLD subspace.
    pub fn project(&self, x: &[f32]) -> Vec<f32> {
        assert_eq!(x.len(), self.d, "JldBasis::project input len mismatch");
        self.basis
            .chunks_exact(self.d)
            .map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum())
            .collect()
    }

    /// Project `x` (`[d]`) into the `k`-dimensional JLD subspace and L2-normalize.
    pub fn project_norm(&self, x: &[f32]) -> Vec<f32> {
        let mut p = self.project(x);
        let norm = p.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
        for v in &mut p {
            *v /= norm;
        }
        p
    }

    /// Pullback distance `||U_k (a - b)||_2`.
    pub fn distance(&self, a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), self.d, "JldBasis::distance len mismatch");
        assert_eq!(b.len(), self.d, "JldBasis::distance len mismatch");
        self.basis
            .chunks_exact(self.d)
            .map(|row| {
                let dot: f32 = row.iter().zip(a).zip(b).map(|((r, x), y)| r * (x - y)).sum();
                dot * dot
            })
            .sum::<f32>()
            .sqrt()
    }

    /// Fraction of total metric trace captured by the top-`k` eigendirections.
    pub fn explained_trace_frac(&self) -> f32 {
        if self.trace <= 1e-12 {
            return 0.0;
        }
        let sum_k: f32 = self.eigenvalues.iter().map(|&e| e.max(0.0)).sum();
        (sum_k / self.trace).clamp(0.0, 1.0)
    }
}

/// Whitened orthogonal Procrustes map between two representation/J-spaces
/// (Murphy & Brostow 2026, arXiv:2611.33304): `x_dst = mean_dst + L (x - mean_src)`.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ProcrustesMap {
    pub d_src: usize,
    pub d_dst: usize,
    pub rank: usize,
    pub mean_src: Vec<f32>,
    pub mean_dst: Vec<f32>,
    /// Linear operator `[d_dst × d_src]` row-major.
    pub linear: Vec<f32>,
}

impl ProcrustesMap {
    /// Map a vector from source space (`[d_src]`) to target space (`[d_dst]`).
    pub fn map(&self, x: &[f32]) -> Vec<f32> {
        assert_eq!(x.len(), self.d_src, "ProcrustesMap::map input len mismatch");
        let mut out = self.mean_dst.clone();
        for (i, o) in out.iter_mut().enumerate() {
            let row = &self.linear[i * self.d_src..(i + 1) * self.d_src];
            let dot: f32 = row
                .iter()
                .zip(x)
                .zip(&self.mean_src)
                .map(|((l, xi), mi)| l * (xi - mi))
                .sum();
            *o += dot;
        }
        out
    }
}

/// Estimate `M = E[J^T J]` and per-position Jacobian energies using Gaussian
/// Hutchinson probes (`g_t = J_t^T v`, `v ~ N(0, I_d)`). Unlike `jacobian`,
/// this avoids sign cancellation across contexts and scales with `n_probes`
/// rather than `d`.
pub fn pullback_metric_hutchinson(
    model: &GptModel,
    corpus: &LensCorpus,
    n_probes: usize,
    skip_first: usize,
    batch: usize,
    seed: u64,
) -> JldMetric {
    use super::seq::BlockSaved;
    use modgrad_compute::neuron::SimpleRng;

    let d = model.config.model_dim.get();
    let range = corpus.layer + 1..model.blocks.len();
    let n_probes = n_probes.max(1);
    let batch = batch.max(1);
    let mut rng = SimpleRng::new(seed);
    let probes: Vec<Vec<f32>> = (0..n_probes)
        .map(|_| (0..d).map(|_| rng.next_normal()).collect())
        .collect();

    let n_src: usize = corpus
        .lens
        .iter()
        .map(|&n| n.saturating_sub(skip_first))
        .sum();
    assert!(n_src > 0, "no source positions after skip_first={skip_first}");

    let mut metric_f64 = vec![0.0f64; d * d];
    let mut energies: Vec<Vec<f32>> = corpus.lens.iter().map(|&n| vec![0.0f32; n]).collect();

    for p0 in (0..n_probes).step_by(batch) {
        let b = batch.min(n_probes - p0);
        for (pi, (h0, &n)) in corpus.states.iter().zip(&corpus.lens).enumerate() {
            if n <= skip_first {
                continue;
            }
            let segs: Vec<Segment> = (0..b).map(|c| Segment { start: c * n, len: n }).collect();
            let mut h: Vec<f32> = (0..b).flat_map(|_| h0.iter().copied()).collect();
            let saved: Vec<BlockSaved> = range
                .clone()
                .map(|li| {
                    let mut sv = BlockSaved::default();
                    model.blocks[li].forward_seq(&mut h, &segs, &model.rope, &model.lambdas, Some(&mut sv));
                    sv
                })
                .collect();

            let mut dh = vec![0.0f32; b * n * d];
            for c in 0..b {
                let probe = &probes[p0 + c];
                for t in 0..n {
                    dh[(c * n + t) * d..(c * n + t + 1) * d].copy_from_slice(probe);
                }
            }
            for (k, li) in range.clone().enumerate().rev() {
                model.blocks[li].backward_seq_input(&mut dh, &saved[k], &segs, &model.rope, &model.lambdas);
            }

            let inv_p = 1.0 / n_probes as f32;
            for c in 0..b {
                for t in skip_first..n {
                    let g = &dh[(c * n + t) * d..(c * n + t + 1) * d];
                    let e2: f32 = g.iter().map(|&x| x * x).sum();
                    energies[pi][t] += e2 * inv_p;
                    for i in 0..d {
                        let gi = g[i] as f64;
                        if gi == 0.0 {
                            continue;
                        }
                        let row = &mut metric_f64[i * d..i * d + d];
                        for j in i..d {
                            row[j] += gi * g[j] as f64;
                        }
                    }
                }
            }
        }
    }

    let inv_norm = 1.0 / (n_src as f64 * n_probes as f64);
    let mut metric = vec![0.0f32; d * d];
    for i in 0..d {
        for j in i..d {
            let v = (metric_f64[i * d + j] * inv_norm) as f32;
            metric[i * d + j] = v;
            metric[j * d + i] = v;
        }
    }

    JldMetric {
        d,
        n_src,
        n_probes,
        metric,
        energies,
    }
}

/// Select the top `keep_frac` fraction of positions in `skip_first..energies.len()`
/// by descending Jacobian energy, returned sorted in ascending position order.
pub fn top_energy_positions(energies: &[f32], skip_first: usize, keep_frac: f32) -> Vec<usize> {
    if energies.len() <= skip_first {
        return Vec::new();
    }
    let count = energies.len() - skip_first;
    let take = ((count as f32 * keep_frac.clamp(0.01, 1.0)).ceil() as usize).clamp(1, count);
    let mut idxs: Vec<usize> = (skip_first..energies.len()).collect();
    idxs.sort_by(|&a, &b| energies[b].total_cmp(&energies[a]).then_with(|| a.cmp(&b)));
    idxs.truncate(take);
    idxs.sort_unstable();
    idxs
}

/// Pure-Rust cyclic Jacobi eigensolver for symmetric `m × m` matrices.
/// Returns `(eigenvalues, eigenvectors)` sorted descending, where eigenvector
/// `i` is row `i` (`vecs[i * m..(i + 1) * m]`).
fn jacobi_sym_eigen(a_in: &[f64], m: usize, max_sweeps: usize) -> (Vec<f64>, Vec<f64>) {
    assert_eq!(a_in.len(), m * m);
    let mut a = a_in.to_vec();
    // Columns of v are eigenvectors during sweeps; transposed to rows at return.
    let mut v = vec![0.0f64; m * m];
    for i in 0..m {
        v[i * m + i] = 1.0;
    }
    let eps = 1e-12;
    for _ in 0..max_sweeps {
        let mut max_off = 0.0f64;
        for p in 0..m {
            for q in (p + 1)..m {
                let apq = a[p * m + q];
                if apq.abs() > max_off {
                    max_off = apq.abs();
                }
                if apq.abs() <= eps {
                    continue;
                }
                let app = a[p * m + p];
                let aqq = a[q * m + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * m + p] = app - t * apq;
                a[q * m + q] = aqq + t * apq;
                a[p * m + q] = 0.0;
                a[q * m + p] = 0.0;

                for k in 0..m {
                    if k != p && k != q {
                        let akp = a[k * m + p];
                        let akq = a[k * m + q];
                        let np = c * akp - s * akq;
                        let nq = s * akp + c * akq;
                        a[k * m + p] = np;
                        a[p * m + k] = np;
                        a[k * m + q] = nq;
                        a[q * m + k] = nq;
                    }
                }
                for k in 0..m {
                    let vkp = v[k * m + p];
                    let vkq = v[k * m + q];
                    v[k * m + p] = c * vkp - s * vkq;
                    v[k * m + q] = s * vkp + c * vkq;
                }
            }
        }
        if max_off <= eps {
            break;
        }
    }

    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&i, &j| a[j * m + j].total_cmp(&a[i * m + i]));
    let eigenvalues: Vec<f64> = order.iter().map(|&i| a[i * m + i]).collect();
    let mut eigenvectors = vec![0.0f64; m * m];
    for (row, &col) in order.iter().enumerate() {
        for r in 0..m {
            eigenvectors[row * m + r] = v[r * m + col];
        }
    }
    (eigenvalues, eigenvectors)
}

/// Twice-iterated Modified Gram-Schmidt orthonormalization on columns of `q`
/// stored row-major as `[d × r]`.
fn orthonormalize_cols(q: &mut [f64], d: usize, r: usize) {
    for j in 0..r {
        for _pass in 0..2 {
            for i in 0..j {
                let mut dot = 0.0f64;
                for row in 0..d {
                    dot += q[row * r + i] * q[row * r + j];
                }
                for row in 0..d {
                    q[row * r + j] -= dot * q[row * r + i];
                }
            }
        }
        let mut norm2 = 0.0f64;
        for row in 0..d {
            let x = q[row * r + j];
            norm2 += x * x;
        }
        let norm = norm2.sqrt();
        if norm > 1e-12 {
            let inv = 1.0 / norm;
            for row in 0..d {
                q[row * r + j] *= inv;
            }
        } else {
            // Degenerate column: replace with canonical fallback direction.
            let idx = j % d;
            for row in 0..d {
                q[row * r + j] = 0.0;
            }
            q[idx * r + j] = 1.0;
            for i in 0..j {
                let mut dot = 0.0f64;
                for row in 0..d {
                    dot += q[row * r + i] * q[row * r + j];
                }
                for row in 0..d {
                    q[row * r + j] -= dot * q[row * r + i];
                }
            }
            let n2: f64 = (0..d).map(|row| q[row * r + j] * q[row * r + j]).sum();
            let nn = n2.sqrt().max(1e-12);
            for row in 0..d {
                q[row * r + j] /= nn;
            }
        }
    }
}

/// Extract the top-`k` orthonormal eigenvectors of a symmetric `[d × d]` metric
/// tensor into a flat [`JldBasis`].
pub fn fit_jld_basis(metric: &[f32], d: usize, k: usize, n_iters: usize) -> JldBasis {
    use modgrad_compute::neuron::SimpleRng;

    assert_eq!(metric.len(), d * d, "metric must be d × d");
    let k = k.clamp(1, d);
    let trace: f32 = (0..d).map(|i| metric[i * d + i]).sum();

    if d <= 128 && k == d {
        let a: Vec<f64> = metric.iter().map(|&x| x as f64).collect();
        let (evals, evecs) = jacobi_sym_eigen(&a, d, 80);
        return JldBasis {
            k,
            d,
            basis: evecs.iter().map(|&x| x as f32).collect(),
            eigenvalues: evals.iter().map(|&x| x as f32).collect(),
            trace,
        };
    }

    let r = (k + 8).min(d);
    let mut rng = SimpleRng::new(0x4A4C_4442_4153_4953u64);
    let mut q = vec![0.0f64; d * r];
    for x in &mut q {
        *x = rng.next_normal() as f64;
    }
    orthonormalize_cols(&mut q, d, r);

    let mut y = vec![0.0f64; d * r];
    let iters = n_iters.max(6);
    for _ in 0..iters {
        // Y = M * Q
        for i in 0..d {
            let mrow = &metric[i * d..(i + 1) * d];
            let yrow = &mut y[i * r..(i + 1) * r];
            yrow.fill(0.0);
            for l in 0..d {
                let ml = mrow[l] as f64;
                let qrow = &q[l * r..(l + 1) * r];
                for c in 0..r {
                    yrow[c] += ml * qrow[c];
                }
            }
        }
        orthonormalize_cols(&mut y, d, r);
        q.copy_from_slice(&y);
    }

    // Y = M * Q for Rayleigh matrix B = Q^T M Q = Q^T Y
    for i in 0..d {
        let mrow = &metric[i * d..(i + 1) * d];
        let yrow = &mut y[i * r..(i + 1) * r];
        yrow.fill(0.0);
        for l in 0..d {
            let ml = mrow[l] as f64;
            let qrow = &q[l * r..(l + 1) * r];
            for c in 0..r {
                yrow[c] += ml * qrow[c];
            }
        }
    }
    let mut b = vec![0.0f64; r * r];
    for i in 0..r {
        for j in i..r {
            let mut s = 0.0f64;
            for row in 0..d {
                s += q[row * r + i] * y[row * r + j];
            }
            b[i * r + j] = s;
            b[j * r + i] = s;
        }
    }
    let (evals, v_rows) = jacobi_sym_eigen(&b, r, 60);
    let mut basis = vec![0.0f32; k * d];
    for ki in 0..k {
        let vrow = &v_rows[ki * r..(ki + 1) * r];
        for row in 0..d {
            let mut val = 0.0f64;
            let qrow = &q[row * r..(row + 1) * r];
            for c in 0..r {
                val += qrow[c] * vrow[c];
            }
            basis[ki * d + row] = val as f32;
        }
    }
    JldBasis {
        k,
        d,
        basis,
        eigenvalues: evals[..k].iter().map(|&x| x as f32).collect(),
        trace,
    }
}

/// Fit a whitened orthogonal Procrustes map `x_dst = mean_dst + L (x - mean_src)`
/// across paired J-space (or hidden-state) vectors of possibly different widths.
pub fn fit_whitened_procrustes(
    src: &[Vec<f32>],
    dst: &[Vec<f32>],
    rank: usize,
    reg: f32,
) -> ProcrustesMap {
    assert!(!src.is_empty() && src.len() == dst.len(), "paired sets must be non-empty and equal length");
    let n = src.len();
    let d_src = src[0].len();
    let d_dst = dst[0].len();
    let r = rank.clamp(1, d_src.min(d_dst).min(n));
    let reg_f64 = reg.max(1e-8) as f64;

    let mut mean_src = vec![0.0f64; d_src];
    let mut mean_dst = vec![0.0f64; d_dst];
    for (a, b) in src.iter().zip(dst) {
        assert_eq!(a.len(), d_src);
        assert_eq!(b.len(), d_dst);
        for (m, &x) in mean_src.iter_mut().zip(a) {
            *m += x as f64;
        }
        for (m, &x) in mean_dst.iter_mut().zip(b) {
            *m += x as f64;
        }
    }
    let inv_n = 1.0 / n as f64;
    for m in &mut mean_src {
        *m *= inv_n;
    }
    for m in &mut mean_dst {
        *m *= inv_n;
    }

    let mut xa = vec![0.0f64; n * d_src];
    let mut xb = vec![0.0f64; n * d_dst];
    for i in 0..n {
        for j in 0..d_src {
            xa[i * d_src + j] = src[i][j] as f64 - mean_src[j];
        }
        for j in 0..d_dst {
            xb[i * d_dst + j] = dst[i][j] as f64 - mean_dst[j];
        }
    }

    let cov = |x: &[f64], d: usize| -> Vec<f32> {
        let mut c = vec![0.0f64; d * d];
        for i in 0..n {
            let row = &x[i * d..(i + 1) * d];
            for p in 0..d {
                let rp = row[p];
                for q in p..d {
                    c[p * d + q] += rp * row[q];
                }
            }
        }
        let mut out = vec![0.0f32; d * d];
        for p in 0..d {
            for q in p..d {
                let mut val = c[p * d + q] * inv_n;
                if p == q {
                    val += reg_f64;
                }
                out[p * d + q] = val as f32;
                out[q * d + p] = val as f32;
            }
        }
        out
    };

    let ca = cov(&xa, d_src);
    let cb = cov(&xb, d_dst);
    let ba = fit_jld_basis(&ca, d_src, r, 12);
    let bb = fit_jld_basis(&cb, d_dst, r, 12);

    let inv_sqrt_a: Vec<f64> = ba
        .eigenvalues
        .iter()
        .map(|&lam| 1.0 / (lam as f64).max(reg_f64).sqrt())
        .collect();
    let sqrt_b: Vec<f64> = bb
        .eigenvalues
        .iter()
        .map(|&lam| (lam as f64).max(reg_f64).sqrt())
        .collect();
    let inv_sqrt_b: Vec<f64> = sqrt_b.iter().map(|&s| 1.0 / s).collect();

    // Whiten paired samples: wa = xa U_A^T Λ_A^{-1/2}, wb = xb U_B^T Λ_B^{-1/2}.
    let mut wa = vec![0.0f64; n * r];
    let mut wb = vec![0.0f64; n * r];
    for i in 0..n {
        let ra = &xa[i * d_src..(i + 1) * d_src];
        let rb = &xb[i * d_dst..(i + 1) * d_dst];
        for c in 0..r {
            let ua = &ba.basis[c * d_src..(c + 1) * d_src];
            let ub = &bb.basis[c * d_dst..(c + 1) * d_dst];
            let da: f64 = ua.iter().zip(ra).map(|(&u, &x)| u as f64 * x).sum();
            let db: f64 = ub.iter().zip(rb).map(|(&u, &x)| u as f64 * x).sum();
            wa[i * r + c] = da * inv_sqrt_a[c];
            wb[i * r + c] = db * inv_sqrt_b[c];
        }
    }

    // Cross-covariance H = W_B^T W_A (`r × r`).
    let mut h = vec![0.0f64; r * r];
    for p in 0..r {
        for q in 0..r {
            let mut s = 0.0f64;
            for i in 0..n {
                s += wb[i * r + p] * wa[i * r + q];
            }
            h[p * r + q] = s;
        }
    }

    // Polar factor R = U V^T from eigendecomposition of H^T H = V Σ^2 V^T.
    let mut hth = vec![0.0f64; r * r];
    for p in 0..r {
        for q in p..r {
            let mut s = 0.0f64;
            for k in 0..r {
                s += h[k * r + p] * h[k * r + q];
            }
            hth[p * r + q] = s;
            hth[q * r + p] = s;
        }
    }
    let (s2, v_rows) = jacobi_sym_eigen(&hth, r, 80);
    let mut rot = vec![0.0f64; r * r];
    for j in 0..r {
        let sj = s2[j].max(0.0).sqrt();
        if sj <= 1e-8 {
            continue;
        }
        let vj = &v_rows[j * r..(j + 1) * r];
        let mut uj = vec![0.0f64; r];
        for p in 0..r {
            let mut s = 0.0f64;
            for q in 0..r {
                s += h[p * r + q] * vj[q];
            }
            uj[p] = s / sj;
        }
        for p in 0..r {
            for q in 0..r {
                rot[p * r + q] += uj[p] * vj[q];
            }
        }
    }

    // Fold L = U_B^T * (diag(sqrt_b) * R * diag(inv_sqrt_a)) * U_A (`d_dst × d_src`).
    let mut mid = vec![0.0f64; r * r];
    for p in 0..r {
        for q in 0..r {
            mid[p * r + q] = sqrt_b[p] * rot[p * r + q] * inv_sqrt_a[q];
        }
    }
    // tmp = mid * U_A (`r × d_src`)
    let mut tmp = vec![0.0f64; r * d_src];
    for p in 0..r {
        for col in 0..d_src {
            let mut s = 0.0f64;
            for q in 0..r {
                s += mid[p * r + q] * ba.basis[q * d_src + col] as f64;
            }
            tmp[p * d_src + col] = s;
        }
    }
    let mut linear = vec![0.0f32; d_dst * d_src];
    for row in 0..d_dst {
        for col in 0..d_src {
            let mut s = 0.0f64;
            for p in 0..r {
                s += bb.basis[p * d_dst + row] as f64 * tmp[p * d_src + col];
            }
            linear[row * d_src + col] = s as f32;
        }
    }

    ProcrustesMap {
        d_src,
        d_dst,
        rank: r,
        mean_src: mean_src.iter().map(|&x| x as f32).collect(),
        mean_dst: mean_dst.iter().map(|&x| x as f32).collect(),
        linear,
    }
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

    /// Reverse mode agrees with forward mode: uᵀ(J v) = (Jᵀu)ᵀ v.
    #[test]
    fn cotransport_is_the_adjoint_of_transport() {
        let model = tiny_llama_model(5);
        let d = model.config.model_dim.get();
        let corpus = LensCorpus::new(&model, 0, &[vec![3, 17, 42, 8], vec![9, 1, 30]]);
        let v: Vec<f32> = (0..d).map(|i| ((i * 7 % 11) as f32 - 5.0) * 0.1).collect();
        let u: Vec<f32> = (0..d).map(|i| ((i * 3 % 13) as f32 - 6.0) * 0.1).collect();
        let jv = &transport(&model, &corpus, &[v.clone()], 1e-2)[0];
        let jtu = &cotransport(&model, &corpus, &[u.clone()])[0];
        let (a, b): (f32, f32) = (u.iter().zip(jv).map(|(x, y)| x * y).sum(), jtu.iter().zip(&v).map(|(x, y)| x * y).sum());
        assert!((a - b).abs() < 2e-2 * (a.abs() + b.abs() + 1e-3), "uᵀJv {a} vs (Jᵀu)ᵀv {b}");
    }

    /// The formed matrix applies J exactly as forward mode does.
    #[test]
    fn jacobian_rows_apply_j() {
        let model = tiny_llama_model(6);
        let d = model.config.model_dim.get();
        let corpus = LensCorpus::new(&model, 0, &[vec![3, 17, 42, 8], vec![9, 1, 30]]);
        let jac = jacobian(&model, &corpus, 3);
        let v: Vec<f32> = (0..d).map(|i| ((i * 5 % 9) as f32 - 4.0) * 0.1).collect();
        let jv = &transport(&model, &corpus, &[v.clone()], 1e-2)[0];
        for i in 0..d {
            let a: f32 = jac[i * d..(i + 1) * d].iter().zip(&v).map(|(x, y)| x * y).sum();
            assert!((a - jv[i]).abs() < 2e-2 * (1.0 + jv[i].abs()), "row {i}: {a} vs {}", jv[i]);
        }
        let lv = lens_vectors(&model, &jac);
        let t = 5u32;
        let want = &cotransport(&model, &corpus, &[token_cotangent(&model, t)])[0];
        for (a, b) in lv[t as usize * d..(t as usize + 1) * d].iter().zip(want) { assert!((a - b).abs() < 1e-3 * (1.0 + b.abs()), "{a} vs {b}"); }
    }

    /// The all-layers sweep applies each layer's J exactly as forward-mode
    /// differences do (sources from position 1).
    #[test]
    fn jacobian_all_matches_per_layer() {
        let model = tiny_llama_model(8);
        let d = model.config.model_dim.get();
        let prompts = vec![vec![3u32, 17, 42, 8, 9], vec![9, 1, 30, 4]];
        let all = jacobian_all(&model, &prompts, 1, 5);
        for l in 0..model.blocks.len() - 1 {
            // Against central differences on a probe vector, sources from position 1.
            let v: Vec<f32> = (0..d).map(|i| ((i * 3 % 7) as f32 - 3.0) * 0.2).collect();
            let jv: Vec<f32> = (0..d).map(|i| all[l][i * d..(i + 1) * d].iter().zip(&v).map(|(a, b)| a * b).sum()).collect();
            // FD with sources from position 1: perturb each source row in turn.
            let mut fd = vec![0.0f64; d];
            let eps = 1e-2f32;
            let mut n_src = 0usize;
            for p in &prompts {
                let segs = [Segment { start: 0, len: p.len() }];
                let run = |delta: f32, src: usize| -> Vec<f32> {
                    let mut h = model.embed_seq(p);
                    for (li, blk) in model.blocks.iter().enumerate() {
                        blk.forward_seq(&mut h, &segs, &model.rope, &model.lambdas, None);
                        if li == l { for (x, vv) in h[src * d..(src + 1) * d].iter_mut().zip(&v) { *x += delta * vv; } }
                    }
                    h
                };
                for src in 1..p.len() {
                    let (hp, hm) = (run(eps, src), run(-eps, src));
                    for t in src..p.len() { for i in 0..d { fd[i] += ((hp[t * d + i] - hm[t * d + i]) / (2.0 * eps)) as f64; } }
                    n_src += 1;
                }
            }
            for i in 0..d {
                let f = fd[i] / n_src as f64;
                assert!((jv[i] as f64 - f).abs() < 2e-2 * (1.0 + f.abs()), "layer {l} row {i}: {} vs {f}", jv[i]);
            }
        }
    }

    /// A planted sparse non-negative combination is recovered.
    #[test]
    fn sparse_nonneg_recovers_a_planted_code() {
        let (n, d) = (300, 48);
        let mut s = 1u64;
        let mut rnd = || { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((s >> 33) as f32 / (1u64 << 31) as f32) - 0.5 };
        let dict: Vec<f32> = (0..n * d).map(|_| rnd()).collect();
        let truth = [(7u32, 2.0f32), (120, 1.0), (250, 0.5)];
        let x = reconstruct(&dict, d, &truth);
        let code = &sparse_nonneg(&dict, n, d, &x, 1, 5)[0];
        let mut got: Vec<u32> = code.iter().filter(|(_, c)| *c > 0.05).map(|(a, _)| *a).collect();
        got.sort_unstable();
        assert_eq!(got, vec![7, 120, 250], "{code:?}");
        let r = reconstruct(&dict, d, code);
        let err: f32 = r.iter().zip(&x).map(|(a, b)| (a - b).powi(2)).sum::<f32>() / x.iter().map(|b| b * b).sum::<f32>();
        assert!(err < 1e-3, "relative error {err}");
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

    /// Hutchinson pullback `E[J^T J]` agrees with the exact per-position
    /// second moment `(1/n_src) Σ_t G_t^T G_t`, and `fit_jld_basis` returns
    /// orthonormal eigenvectors matching the exact top eigenvalues.
    #[test]
    fn hutchinson_pullback_matches_exact_second_moment() {
        use super::super::seq::BlockSaved;
        let model = tiny_llama_model(7);
        let d = model.config.model_dim.get();
        let prompt = vec![3u32, 17, 42, 8];
        let skip_first = 1;
        let n = prompt.len();
        let n_src = n - skip_first;
        let corpus = LensCorpus::new(&model, 0, &[prompt]);
        let range = corpus.layer + 1..model.blocks.len();

        let segs = [Segment { start: 0, len: n }];
        let mut h = corpus.states[0].clone();
        let saved: Vec<BlockSaved> = range
            .clone()
            .map(|li| {
                let mut sv = BlockSaved::default();
                model.blocks[li].forward_seq(&mut h, &segs, &model.rope, &model.lambdas, Some(&mut sv));
                sv
            })
            .collect();

        // Exact M = (1/n_src) Σ_{t >= skip_first} Σ_i (G_t^T e_i)(G_t^T e_i)^T
        let mut m_exact = vec![0.0f64; d * d];
        for i in 0..d {
            let mut dh = vec![0.0f32; n * d];
            for t in 0..n {
                dh[t * d + i] = 1.0;
            }
            for (k, li) in range.clone().enumerate().rev() {
                model.blocks[li].backward_seq_input(&mut dh, &saved[k], &segs, &model.rope, &model.lambdas);
            }
            for t in skip_first..n {
                let g = &dh[t * d..(t + 1) * d];
                for p in 0..d {
                    for q in 0..d {
                        m_exact[p * d + q] += g[p] as f64 * g[q] as f64;
                    }
                }
            }
        }
        let m_exact_f32: Vec<f32> = m_exact.iter().map(|&x| (x / n_src as f64) as f32).collect();

        let jld = pullback_metric_hutchinson(&model, &corpus, 128, skip_first, 8, 42);
        assert_eq!(jld.d, d);
        assert_eq!(jld.n_src, n_src);

        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for (&a, &b) in jld.metric.iter().zip(&m_exact_f32) {
            let diff = a as f64 - b as f64;
            num += diff * diff;
            den += (b as f64) * (b as f64);
        }
        let rel_frob = (num / den.max(1e-12)).sqrt();
        assert!(rel_frob < 0.25, "Hutchinson rel_frob={rel_frob} >= 0.25");

        let k = 4.min(d);
        let basis = fit_jld_basis(&jld.metric, d, k, 16);
        let exact_basis = fit_jld_basis(&m_exact_f32, d, d, 16);
        // Orthonormality ||U_k U_k^T - I||_F < 1e-4
        let mut ortho_err2 = 0.0f64;
        for i in 0..k {
            for j in 0..k {
                let dot: f64 = basis.basis[i * d..(i + 1) * d]
                    .iter()
                    .zip(&basis.basis[j * d..(j + 1) * d])
                    .map(|(&a, &b)| a as f64 * b as f64)
                    .sum();
                let target = if i == j { 1.0 } else { 0.0 };
                ortho_err2 += (dot - target) * (dot - target);
            }
        }
        assert!(ortho_err2.sqrt() < 1e-4, "ortho_err={}", ortho_err2.sqrt());
        for i in 0..k {
            let e = basis.eigenvalues[i];
            let ex = exact_basis.eigenvalues[i];
            assert!(
                (e - ex).abs() < 0.30 * ex.abs().max(1e-4),
                "eig[{i}]: hutch={e} vs exact={ex}"
            );
        }
    }

    #[test]
    fn top_energy_positions_selects_highest_fraction() {
        let energies = [999.0f32, 0.5, 4.2, 1.1, 8.8, 0.2, 3.0, 0.9, 6.5, 0.1, 2.0];
        let pos = top_energy_positions(&energies, 1, 0.2);
        // 10 positions after skip_first=1 -> ceil(2.0) = 2: idx 4 (8.8) and idx 8 (6.5)
        assert_eq!(pos, vec![4, 8]);
        assert!(top_energy_positions(&energies, 11, 0.5).is_empty());
    }

    #[test]
    fn procrustes_recovers_exact_rotation_and_cross_width() {
        use modgrad_compute::neuron::SimpleRng;
        let mut rng = SimpleRng::new(123);

        // Random orthogonal matrix Q (12 × 12) via Gram-Schmidt.
        let d = 12;
        let mut q = vec![0.0f64; d * d];
        for x in &mut q {
            *x = rng.next_normal() as f64;
        }
        orthonormalize_cols(&mut q, d, d);

        let n = 64;
        let make_vec = |rng: &mut SimpleRng, len: usize| -> Vec<f32> {
            (0..len).map(|_| rng.next_normal()).collect()
        };
        let mul_q = |x: &[f32]| -> Vec<f32> {
            (0..d)
                .map(|r| (0..d).map(|c| q[r * d + c] * x[c] as f64).sum::<f64>() as f32)
                .collect()
        };

        let src: Vec<Vec<f32>> = (0..n).map(|_| make_vec(&mut rng, d)).collect();
        let dst: Vec<Vec<f32>> = src.iter().map(|x| mul_q(x)).collect();
        let pmap = fit_whitened_procrustes(&src, &dst, d, 1e-6);

        let test_x = make_vec(&mut rng, d);
        let want = mul_q(&test_x);
        let got = pmap.map(&test_x);
        let err: f32 = got.iter().zip(&want).map(|(a, b)| (a - b).powi(2)).sum::<f32>().sqrt();
        let norm: f32 = want.iter().map(|b| b * b).sum::<f32>().sqrt().max(1e-6);
        assert!(err / norm < 1e-3, "rotation rel_err={}", err / norm);

        // Cross-width isometric embedding E (18 × 12).
        let d_dst = 18;
        let mut emb = vec![0.0f64; d_dst * d];
        for x in &mut emb {
            *x = rng.next_normal() as f64;
        }
        orthonormalize_cols(&mut emb, d_dst, d);
        let mul_e = |x: &[f32]| -> Vec<f32> {
            (0..d_dst)
                .map(|r| (0..d).map(|c| emb[r * d + c] * x[c] as f64).sum::<f64>() as f32)
                .collect()
        };
        let dst2: Vec<Vec<f32>> = src.iter().map(|x| mul_e(x)).collect();
        let pmap2 = fit_whitened_procrustes(&src, &dst2, d, 1e-6);
        let want2 = mul_e(&test_x);
        let got2 = pmap2.map(&test_x);
        let err2: f32 = got2.iter().zip(&want2).map(|(a, b)| (a - b).powi(2)).sum::<f32>().sqrt();
        let norm2: f32 = want2.iter().map(|b| b * b).sum::<f32>().sqrt().max(1e-6);
        assert!(err2 / norm2 < 1e-3, "cross-width rel_err={}", err2 / norm2);
    }

    #[test]
    fn dual_ridge_map_and_jld1_roundtrip() {
        use modgrad_compute::neuron::SimpleRng;
        let mut rng = SimpleRng::new(77);
        let d = 12usize;
        let n = 48usize;
        let k = 4usize;

        // Low-rank linear map Y = W X + noise so top singular vectors are well-conditioned.
        let xs: Vec<Vec<f32>> = (0..n)
            .map(|_| (0..d).map(|_| rng.next_normal()).collect())
            .collect();
        let ys: Vec<Vec<f32>> = xs
            .iter()
            .map(|x| {
                let mut y = vec![0.0f32; d];
                for i in 0..k {
                    y[i] = (k - i + 1) as f32 * x[i];
                }
                y
            })
            .collect();

        let map = DualRidgeMap::fit(&xs, &ys, 1e-2);
        let pred = map.apply(&xs[0]);
        let cos = dot_f32(&pred, &ys[0]) / (norm_f32(&pred) * norm_f32(&ys[0])).max(1e-12);
        assert!(cos > 0.99, "expected high ridge fit cosine, got {cos}");

        let lb = map.to_layer_basis(41, k);
        assert_eq!(lb.d, d);
        assert_eq!(lb.k, k);
        // Check basis orthonormality.
        for i in 0..lb.k {
            let bi = &lb.basis[i * d..(i + 1) * d];
            assert!((norm_f32(bi) - 1.0).abs() < 1e-4, "basis row {i} norm={}", norm_f32(bi));
            for j in (i + 1)..lb.k {
                let bj = &lb.basis[j * d..(j + 1) * d];
                assert!(dot_f32(bi, bj).abs() < 1e-4, "basis<{i},{j}>={}", dot_f32(bi, bj));
            }
        }

        let proj = JldSubspaceProjector { layers: vec![lb] };
        let path = std::env::temp_dir().join(format!(
            "modgrad_jld1_test_{}_{}.bin",
            std::process::id(),
            n
        ));
        proj.save(&path).expect("save JLD1");
        let loaded = JldSubspaceProjector::load(&path).expect("load JLD1");
        let _ = std::fs::remove_file(&path);

        let p0 = proj.layer(41).unwrap().project_weighted(&xs[3]);
        let p1 = loaded.layer(41).unwrap().project_weighted(&xs[3]);
        assert_eq!(p0.len(), p1.len());
        for (a, b) in p0.iter().zip(&p1) {
            assert_eq!(a.to_bits(), b.to_bits(), "bit-for-bit JLD1 mismatch");
        }
        let rk = loaded.routing_key_layers(&[(41, &xs[3], 1.0)]);
        assert!((norm_f32(&rk) - 1.0).abs() < 1e-5);
    }
}

// ─── Dual Ridge J-Lens & JLD1 Subspace Projector ──────────

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[inline]
fn norm_f32(a: &[f32]) -> f32 {
    dot_f32(a, a).sqrt()
}

#[inline]
fn normalize_l2_f32(mut v: Vec<f32>) -> Vec<f32> {
    let n = norm_f32(&v);
    if n > 1e-8 {
        let inv = 1.0 / n;
        for x in &mut v {
            *x *= inv;
        }
    }
    v
}

fn cholesky_solve_f64(a: &[f64], b: &[f64], n: usize, m_cols: usize) -> Vec<f64> {
    let mut l = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut s = a[i * n + j];
            for k in 0..j {
                s -= l[i * n + k] * l[j * n + k];
            }
            l[i * n + j] = if i == j { s.max(1e-12).sqrt() } else { s / l[j * n + j] };
        }
    }
    let mut x = vec![0.0f64; n * m_cols];
    for col in 0..m_cols {
        let mut y = vec![0.0f64; n];
        for i in 0..n {
            let mut s = b[i * m_cols + col];
            for k in 0..i {
                s -= l[i * n + k] * y[k];
            }
            y[i] = s / l[i * n + i];
        }
        for i in (0..n).rev() {
            let mut s = y[i];
            for k in (i + 1)..n {
                s -= l[k * n + i] * x[k * m_cols + col];
            }
            x[i * m_cols + col] = s / l[i * n + i];
        }
    }
    x
}

fn top_eigenvalues_f64(a: &[f64], n: usize, k: usize) -> (Vec<f64>, f64) {
    let trace: f64 = (0..n).map(|i| a[i * n + i]).sum();
    let mut work = a.to_vec();
    let mut eigs = Vec::with_capacity(k.min(n));
    for _ in 0..k.min(n) {
        let mut v: Vec<f64> = (0..n).map(|i| ((i as f64 + 1.0) * 0.731).sin() + 0.1).collect();
        let mut nv = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        for x in &mut v {
            *x /= nv.max(1e-12);
        }
        let mut lam = 0.0f64;
        for _ in 0..50 {
            let mut w = vec![0.0f64; n];
            for i in 0..n {
                let row = &work[i * n..(i + 1) * n];
                w[i] = row.iter().zip(&v).map(|(r, vv)| r * vv).sum();
            }
            lam = w.iter().zip(&v).map(|(ww, vv)| ww * vv).sum();
            nv = w.iter().map(|x| x * x).sum::<f64>().sqrt();
            if nv < 1e-12 {
                break;
            }
            for i in 0..n {
                v[i] = w[i] / nv;
            }
        }
        if lam <= 0.0 {
            break;
        }
        eigs.push(lam);
        for i in 0..n {
            for j in 0..n {
                work[i * n + j] -= lam * v[i] * v[j];
            }
        }
    }
    (eigs, trace.max(1e-12))
}

/// One layer's orthonormal top-`k` JLD pullback subspace basis (`JLD1` record).
#[derive(Debug, Clone)]
pub struct JldLayerBasis {
    pub layer_id: u32,
    pub d: usize,
    pub k: usize,
    pub mu_x: Vec<f32>,    // [d]
    pub eigvals: Vec<f32>, // [k]
    pub basis: Vec<f32>,   // [k, d] row-major orthonormal
}

impl JldLayerBasis {
    /// Project a raw hidden state `h` into the centered, eigenvalue-weighted J-space vector `[k]`.
    pub fn project_weighted(&self, h: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; self.k];
        for r in 0..self.k {
            let row = &self.basis[r * self.d..(r + 1) * self.d];
            let mut s = 0.0f32;
            for j in 0..self.d {
                s += row[j] * (h[j] - self.mu_x[j]);
            }
            // Mild sqrt-eigenvalue weighting keeps leading modes dominant without collapsing tail modes.
            let w = self.eigvals[r].max(1e-6).powf(0.25);
            out[r] = s * w;
        }
        normalize_l2_f32(out)
    }

    /// Project an already-centered vector `h - mu` into unweighted orthonormal coords `[k]`.
    pub fn project_centered(&self, hc: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; self.k];
        for r in 0..self.k {
            out[r] = dot_f32(&self.basis[r * self.d..(r + 1) * self.d], hc);
        }
        out
    }
}

/// Loaded or freshly fitted `JLD1` subspace projector bundle.
#[derive(Debug, Clone)]
pub struct JldSubspaceProjector {
    pub layers: Vec<JldLayerBasis>,
}

impl JldSubspaceProjector {
    /// Serialize this projector bundle in the `JLD1` binary format.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), String> {
        let mut f = File::create(path.as_ref()).map_err(|e| format!("create JLD1: {e}"))?;
        f.write_all(b"JLD1").map_err(|e| e.to_string())?;
        f.write_all(&(self.layers.len() as u32).to_le_bytes()).map_err(|e| e.to_string())?;
        for lb in &self.layers {
            f.write_all(&lb.layer_id.to_le_bytes()).map_err(|e| e.to_string())?;
            f.write_all(&(lb.d as u32).to_le_bytes()).map_err(|e| e.to_string())?;
            f.write_all(&(lb.k as u32).to_le_bytes()).map_err(|e| e.to_string())?;
            for &v in &lb.mu_x {
                f.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?;
            }
            for &v in &lb.eigvals {
                f.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?;
            }
            for &v in &lb.basis {
                f.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?;
            }
        }
        Ok(())
    }

    /// Load a `JLD1` subspace projector bundle from disk.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, String> {
        let mut f = File::open(path.as_ref()).map_err(|e| format!("open JLD1: {e}"))?;
        let mut magic = [0u8; 4];
        f.read_exact(&mut magic).map_err(|e| e.to_string())?;
        if &magic != b"JLD1" {
            return Err(format!("bad JLD magic: {:?}", magic));
        }
        let mut b4 = [0u8; 4];
        f.read_exact(&mut b4).map_err(|e| e.to_string())?;
        let n_layers = u32::from_le_bytes(b4) as usize;
        let read_vec = |f: &mut File, n: usize| -> Result<Vec<f32>, String> {
            let mut raw = vec![0u8; n * 4];
            f.read_exact(&mut raw).map_err(|e| e.to_string())?;
            Ok(raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        };
        let mut layers = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            f.read_exact(&mut b4).map_err(|e| e.to_string())?;
            let layer_id = u32::from_le_bytes(b4);
            f.read_exact(&mut b4).map_err(|e| e.to_string())?;
            let d = u32::from_le_bytes(b4) as usize;
            f.read_exact(&mut b4).map_err(|e| e.to_string())?;
            let k = u32::from_le_bytes(b4) as usize;
            let mu_x = read_vec(&mut f, d)?;
            let eigvals = read_vec(&mut f, k)?;
            let basis = read_vec(&mut f, k * d)?;
            layers.push(JldLayerBasis { layer_id, d, k, mu_x, eigvals, basis });
        }
        Ok(Self { layers })
    }

    pub fn layer(&self, layer_id: u32) -> Option<&JldLayerBasis> {
        self.layers.iter().find(|l| l.layer_id == layer_id)
    }

    /// Build a compact L2-normalized J-space routing key from arbitrary `(layer_id, h, weight)` taps.
    pub fn routing_key_layers(&self, taps: &[(u32, &[f32], f32)]) -> Vec<f32> {
        let mut key = Vec::new();
        for &(layer_id, h, weight) in taps {
            if let Some(lb) = self.layer(layer_id) {
                for v in lb.project_weighted(h) {
                    key.push(v * weight);
                }
            }
        }
        normalize_l2_f32(key)
    }

    /// Build a compact L2-normalized J-space routing key from `(h_23, h_41, h_48_centered)`
    /// (backwards-compatible `Inkling-2-Mini` layout).
    pub fn routing_key(&self, h23: &[f32], h41: &[f32], h48_centered: Option<&[f32]>) -> Vec<f32> {
        let mut key = self.routing_key_layers(&[(23, h23, 0.7), (41, h41, 1.0)]);
        // routing_key_layers normalizes, so re-combine unnormalized when c48 is present.
        if let Some(c48) = h48_centered {
            key.clear();
            if let Some(l23) = self.layer(23) {
                for v in l23.project_weighted(h23) {
                    key.push(v * 0.7);
                }
            }
            if let Some(l41) = self.layer(41) {
                for v in l41.project_weighted(h41) {
                    key.push(v * 1.0);
                }
                let p = normalize_l2_f32(l41.project_centered(c48));
                for v in p {
                    key.push(v * 0.8);
                }
            }
            return normalize_l2_f32(key);
        }
        key
    }
}

/// Centered dual ridge regression map `W_l : h_l -> h_final` for large-`d`,
/// moderate-`n` Jacobian-lens estimation and exact pullback spectrum analysis.
pub struct DualRidgeMap {
    pub mu_x: Vec<f32>,
    pub mu_y: Vec<f32>,
    xc: Vec<Vec<f32>>,
    yc: Vec<Vec<f32>>,
    k_inv: Vec<f64>,
    n: usize,
    pub d: usize,
}

impl DualRidgeMap {
    pub fn fit(xs: &[Vec<f32>], ys: &[Vec<f32>], lambda_frac: f64) -> Self {
        let n = xs.len();
        let d = xs[0].len();
        let mut mu_x = vec![0.0f32; d];
        let mut mu_y = vec![0.0f32; d];
        for i in 0..n {
            for j in 0..d {
                mu_x[j] += xs[i][j];
                mu_y[j] += ys[i][j];
            }
        }
        let inv_n = 1.0 / n as f32;
        for j in 0..d {
            mu_x[j] *= inv_n;
            mu_y[j] *= inv_n;
        }
        let xc: Vec<Vec<f32>> = xs
            .iter()
            .map(|x| x.iter().zip(&mu_x).map(|(a, b)| a - b).collect())
            .collect();
        let yc: Vec<Vec<f32>> = ys
            .iter()
            .map(|y| y.iter().zip(&mu_y).map(|(a, b)| a - b).collect())
            .collect();

        let mut k = vec![0.0f64; n * n];
        let mut tr = 0.0f64;
        for i in 0..n {
            for j in 0..=i {
                let v: f64 = xc[i].iter().zip(&xc[j]).map(|(&a, &b)| a as f64 * b as f64).sum();
                k[i * n + j] = v;
                k[j * n + i] = v;
            }
            tr += k[i * n + i];
        }
        let lam = (tr / n as f64) * lambda_frac;
        for i in 0..n {
            k[i * n + i] += lam;
        }
        let mut eye = vec![0.0f64; n * n];
        for i in 0..n {
            eye[i * n + i] = 1.0;
        }
        let k_inv = cholesky_solve_f64(&k, &eye, n, n);
        Self { mu_x, mu_y, xc, yc, k_inv, n, d }
    }

    /// Centered linear map `W_l (h - mu_l)` without adding back the mean `mu_y`.
    pub fn apply_centered(&self, h: &[f32]) -> Vec<f32> {
        let hc: Vec<f32> = h.iter().zip(&self.mu_x).map(|(a, b)| a - b).collect();
        let mut g = vec![0.0f64; self.n];
        for i in 0..self.n {
            g[i] = self.xc[i].iter().zip(&hc).map(|(&a, &b)| a as f64 * b as f64).sum();
        }
        let mut coeff = vec![0.0f64; self.n];
        for i in 0..self.n {
            let row = &self.k_inv[i * self.n..(i + 1) * self.n];
            coeff[i] = row.iter().zip(&g).map(|(a, b)| a * b).sum();
        }
        let mut out = vec![0.0f32; self.d];
        for i in 0..self.n {
            let ci = coeff[i] as f32;
            let yi = &self.yc[i];
            for j in 0..self.d {
                out[j] += ci * yi[j];
            }
        }
        out
    }

    /// Full affine prediction `W_l (h - mu_x) + mu_y`.
    pub fn apply(&self, h: &[f32]) -> Vec<f32> {
        let mut out = self.apply_centered(h);
        for j in 0..self.d {
            out[j] += self.mu_y[j];
        }
        out
    }

    /// Exact non-zero spectrum of `M = W^T W` via symmetric dual Gram (using at most `cap` samples).
    pub fn metric_spectrum(&self, top_k: usize, cap: usize) -> (Vec<f64>, f64, f64, usize) {
        let n = self.n.min(cap);
        let mut kx = vec![0.0f64; n * n];
        let mut ky = vec![0.0f64; n * n];
        let mut k = vec![0.0f64; n * n];
        let mut tr = 0.0f64;
        for i in 0..n {
            for j in 0..=i {
                let vx: f64 = self.xc[i].iter().zip(&self.xc[j]).map(|(&a, &b)| a as f64 * b as f64).sum();
                let vy: f64 = self.yc[i].iter().zip(&self.yc[j]).map(|(&a, &b)| a as f64 * b as f64).sum();
                kx[i * n + j] = vx;
                kx[j * n + i] = vx;
                ky[i * n + j] = vy;
                ky[j * n + i] = vy;
                k[i * n + j] = vx;
                k[j * n + i] = vx;
            }
            tr += kx[i * n + i];
        }
        let lam = (tr / n as f64) * 5e-2;
        for i in 0..n {
            k[i * n + i] += lam;
        }
        let mut eye = vec![0.0f64; n * n];
        for i in 0..n {
            eye[i * n + i] = 1.0;
        }
        let a_mat = if n == self.n {
            self.k_inv.clone()
        } else {
            cholesky_solve_f64(&k, &eye, n, n)
        };

        let mut lx = vec![0.0f64; n * n];
        for i in 0..n {
            for j in 0..=i {
                let mut s = kx[i * n + j] + if i == j { 1e-6 } else { 0.0 };
                for kk in 0..j {
                    s -= lx[i * n + kk] * lx[j * n + kk];
                }
                lx[i * n + j] = if i == j { s.max(1e-12).sqrt() } else { s / lx[j * n + j] };
            }
        }
        let mut z = vec![0.0f64; n * n];
        for i in 0..n {
            for j in 0..n {
                let mut s = 0.0f64;
                for kk in j..n {
                    s += a_mat[i * n + kk] * lx[kk * n + j];
                }
                z[i * n + j] = s;
            }
        }
        let mut kz = vec![0.0f64; n * n];
        for i in 0..n {
            for j in 0..n {
                let mut s = 0.0f64;
                for kk in 0..n {
                    s += ky[i * n + kk] * z[kk * n + j];
                }
                kz[i * n + j] = s;
            }
        }
        let mut s_mat = vec![0.0f64; n * n];
        for i in 0..n {
            for j in 0..=i {
                let mut s = 0.0f64;
                for kk in 0..n {
                    s += z[kk * n + i] * kz[kk * n + j];
                }
                s_mat[i * n + j] = s;
                s_mat[j * n + i] = s;
            }
        }
        let (eigs, trace) = top_eigenvalues_f64(&s_mat, n, top_k);
        let sum_l2: f64 = (0..n)
            .map(|i| {
                let mut r2 = 0.0f64;
                for j in 0..n {
                    r2 += s_mat[i * n + j] * s_mat[i * n + j];
                }
                r2
            })
            .sum();
        let eff_rank = (trace * trace) / sum_l2.max(1e-12);
        (eigs, trace, eff_rank, n)
    }

    /// Extract top-`k` orthonormal right-singular vectors of `W_l` (`M_l = W_l^T W_l`)
    /// directly in `d`-dim space (`[k, d]`) via deflated power iteration on `v -> W^T (W v)`.
    pub fn top_right_singular_vectors(&self, k: usize) -> (Vec<f32>, Vec<f32>) {
        let mut basis: Vec<Vec<f32>> = Vec::with_capacity(k);
        let mut eigs: Vec<f32> = Vec::with_capacity(k);
        let d = self.d;
        let apply_wt = |u: &[f32]| -> Vec<f32> {
            let mut g = vec![0.0f64; self.n];
            for i in 0..self.n {
                g[i] = self.yc[i].iter().zip(u).map(|(&a, &b)| a as f64 * b as f64).sum();
            }
            let mut coeff = vec![0.0f64; self.n];
            for i in 0..self.n {
                let row = &self.k_inv[i * self.n..(i + 1) * self.n];
                coeff[i] = row.iter().zip(&g).map(|(a, b)| a * b).sum();
            }
            let mut out = vec![0.0f32; d];
            for i in 0..self.n {
                let ci = coeff[i] as f32;
                let xi = &self.xc[i];
                for j in 0..d {
                    out[j] += ci * xi[j];
                }
            }
            out
        };
        for m in 0..k {
            let mut v: Vec<f32> = (0..d)
                .map(|j| ((j as f32 + m as f32 * 13.7 + 1.0) * 0.618).sin())
                .collect();
            for prev in &basis {
                let proj = dot_f32(&v, prev);
                for j in 0..d {
                    v[j] -= proj * prev[j];
                }
            }
            let mut nv = norm_f32(&v).max(1e-12);
            for x in &mut v {
                *x /= nv;
            }
            let mut lam = 0.0f32;
            for _ in 0..24 {
                let wv = self.apply_centered(&v);
                let mut z = apply_wt(&wv);
                for prev in &basis {
                    let proj = dot_f32(&z, prev);
                    for j in 0..d {
                        z[j] -= proj * prev[j];
                    }
                }
                lam = dot_f32(&z, &v);
                nv = norm_f32(&z).max(1e-12);
                for j in 0..d {
                    v[j] = z[j] / nv;
                }
            }
            if lam <= 1e-8 {
                break;
            }
            eigs.push(lam);
            basis.push(v);
        }
        let mut flat = Vec::with_capacity(basis.len() * d);
        for b in basis {
            flat.extend_from_slice(&b);
        }
        (eigs, flat)
    }

    /// Extract a [`JldLayerBasis`] ready for serialization inside [`JldSubspaceProjector`].
    pub fn to_layer_basis(&self, layer_id: u32, top_k: usize) -> JldLayerBasis {
        let (eigvals, basis) = self.top_right_singular_vectors(top_k);
        JldLayerBasis {
            layer_id,
            d: self.d,
            k: eigvals.len(),
            mu_x: self.mu_x.clone(),
            eigvals,
            basis,
        }
    }
}
