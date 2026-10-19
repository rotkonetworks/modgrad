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
}
