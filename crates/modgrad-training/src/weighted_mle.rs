//! Weighted maximum-likelihood: one loss for pretraining, SFT and RL.
//!
//! Song, Zhang, Tajwar et al., "Training Foundation Models with a Single
//! Algorithm", arXiv:2610.40564. Every training stage becomes the same loss
//! over a mixture of data sources; only the mixture changes over training.
//!
//! Each example is a token sequence `z` with a per-token weight `w`:
//!
//! - plain text: `w = 1` on every token ([`WeightedSeq::uniform`]);
//! - prompt/response: `w = 0` on the prompt, `1` on the response
//!   ([`WeightedSeq::masked_prompt`]);
//! - scored completion: prompt masked, every completion token carries the
//!   completion's weight `A` ([`WeightedSeq::completion`], weights from
//!   [`crate::rl_weights`]).
//!
//! Loss (Eq. 2 of the paper), over a batch `B`:
//!
//! ```text
//! L = -(1/T_B) Σ_{(z,w)∈B} Σ_ℓ w_ℓ log π(z_ℓ | z_<ℓ)
//! ```
//!
//! `T_B` counts every loss-bearing (non-prompt) token in the batch whatever
//! its weight, including the tokens of zero-weight completions, so the
//! relative weight of the sources follows their token share in the batch
//! ([`Normalization::Unified`]). The paper's baseline, "separate losses",
//! takes each source's token mean and adds them with fixed coefficients
//! ([`Normalization::Separate`]).
//!
//! ## Shift convention
//!
//! A causal LM run over `tokens` yields one logits row per position; row `r`
//! predicts `tokens[r + 1]`, so token 0 is never a target and the last row has
//! no target. The loss-bearing positions are `ℓ ∈ [max(prompt_len, 1), len)`;
//! [`WeightedSeq::num_loss_tokens`] counts them and is the one counter used
//! for both `T_B` and the mixture sampler's per-source token means.
//!
//! Pure math, no dependencies: compiles without the crate's `full` feature.

use std::fmt;

/// One training example: tokens, a weight per token, and the prompt length.
///
/// `weights[ℓ]` scales `log π(tokens[ℓ] | tokens[..ℓ])`. Positions
/// `ℓ < prompt_len` are context only: their weights must be zero and they are
/// not counted in `T_B`. The paper's weights are `≥ 0`; negative weights are
/// accepted (finite only) so that baseline-subtracted advantages
/// ([`crate::rl_weights::maxrl_baselined_weights`]) can be fed in.
#[derive(Clone, Debug, PartialEq)]
pub struct WeightedSeq {
    pub tokens: Vec<u32>,
    pub weights: Vec<f32>,
    pub prompt_len: usize,
}

/// Why a [`WeightedSeq`] or batch was rejected.
#[derive(Clone, Debug, PartialEq)]
pub enum WeightedSeqError {
    /// `weights.len() != tokens.len()`.
    LengthMismatch { tokens: usize, weights: usize },
    /// `prompt_len > tokens.len()`.
    PromptTooLong { prompt_len: usize, len: usize },
    /// A weight is NaN or infinite.
    NonFiniteWeight { position: usize },
    /// A prompt position carries a non-zero weight.
    WeightedPrompt { position: usize },
    /// A logits slice has the wrong length for its sequence.
    LogitsShape { seq: usize, expected: usize, got: usize },
    /// A source index has no coefficient in [`Normalization::Separate`].
    UnknownSource { seq: usize, source: usize },
    /// A token id is `>= vocab`.
    TokenOutOfVocab { seq: usize, position: usize },
}

impl fmt::Display for WeightedSeqError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for WeightedSeqError {}

impl WeightedSeq {
    /// Validated constructor.
    pub fn new(tokens: Vec<u32>, weights: Vec<f32>, prompt_len: usize) -> Result<Self, WeightedSeqError> {
        let s = Self { tokens, weights, prompt_len };
        s.validate()?;
        Ok(s)
    }

    /// Plain text: weight 1 on every token, no prompt.
    pub fn uniform(tokens: Vec<u32>) -> Self {
        let weights = vec![1.0; tokens.len()];
        Self { tokens, weights, prompt_len: 0 }
    }

    /// Prompt/response: weight 0 on the first `prompt_len` tokens, 1 after.
    pub fn masked_prompt(tokens: Vec<u32>, prompt_len: usize) -> Result<Self, WeightedSeqError> {
        Self::completion(tokens, prompt_len, 1.0)
    }

    /// Scored completion: weight 0 on the prompt, `weight` on every
    /// completion token.
    pub fn completion(tokens: Vec<u32>, prompt_len: usize, weight: f32) -> Result<Self, WeightedSeqError> {
        let n = tokens.len();
        let weights = (0..n).map(|i| if i < prompt_len { 0.0 } else { weight }).collect();
        Self::new(tokens, weights, prompt_len)
    }

    /// Check the invariants documented on the type.
    pub fn validate(&self) -> Result<(), WeightedSeqError> {
        let len = self.tokens.len();
        if self.weights.len() != len {
            return Err(WeightedSeqError::LengthMismatch { tokens: len, weights: self.weights.len() });
        }
        if self.prompt_len > len {
            return Err(WeightedSeqError::PromptTooLong { prompt_len: self.prompt_len, len });
        }
        for (i, &w) in self.weights.iter().enumerate() {
            if !w.is_finite() {
                return Err(WeightedSeqError::NonFiniteWeight { position: i });
            }
            if i < self.prompt_len && w != 0.0 {
                return Err(WeightedSeqError::WeightedPrompt { position: i });
            }
        }
        Ok(())
    }

    /// First loss-bearing position: `max(prompt_len, 1)`.
    pub fn first_loss_position(&self) -> usize {
        self.prompt_len.max(1)
    }

    /// Number of loss-bearing tokens, `|[max(prompt_len, 1), len)|`, counted
    /// regardless of weight. This sequence's contribution to `T_B`.
    pub fn num_loss_tokens(&self) -> usize {
        self.tokens.len().saturating_sub(self.first_loss_position())
    }

    /// Per-logits-row targets and weights under the shift convention: row
    /// `r ∈ [0, len)` predicts `tokens[r + 1]` with weight `weights[r + 1]`
    /// when `r + 1` is loss-bearing, else weight 0 (target 0, unused). The
    /// last row never has a target.
    pub fn row_targets(&self) -> (Vec<u32>, Vec<f32>) {
        let n = self.tokens.len();
        let first = self.first_loss_position();
        let mut targets = vec![0u32; n];
        let mut weights = vec![0.0f32; n];
        for r in 0..n.saturating_sub(1) {
            if r + 1 >= first {
                targets[r] = self.tokens[r + 1];
                weights[r] = self.weights[r + 1];
            }
        }
        (targets, weights)
    }
}

/// Weighted cross-entropy over logits rows and its gradient w.r.t. the logits.
///
/// ```text
/// loss      = (1/denom) Σ_i w_i (lse_i − x_{i,t_i}),   lse_i = log Σ_j exp x_{i,j}
/// dloss/dx  = (w_i/denom) (softmax(x_i) − onehot(t_i))
/// ```
///
/// Same arithmetic as `modgrad_transformer::seq::cross_entropy_rows` (f64
/// accumulation, max-shifted log-sum-exp); with `w ≡ 1` and `denom = n` the
/// two agree. Rows with `w_i = 0` are skipped: their gradient is exactly zero
/// and their targets are not read. `denom` is supplied by the caller (`T_B`
/// for Eq. 2 of arXiv:2610.40564); `denom = 0` returns zero loss and gradient.
pub fn weighted_cross_entropy_rows(
    logits: &[f32],
    targets: &[u32],
    weights: &[f32],
    vocab: usize,
    denom: f64,
) -> (f32, Vec<f32>) {
    let n = targets.len();
    assert_eq!(logits.len(), n * vocab, "logits must be [targets.len(), vocab]");
    assert_eq!(weights.len(), n, "one weight per row");
    let mut d = vec![0.0f32; logits.len()];
    if denom == 0.0 {
        return (0.0, d);
    }
    let mut loss = 0.0f64;
    for (i, (&tg, &w)) in targets.iter().zip(weights).enumerate() {
        if w == 0.0 {
            continue;
        }
        let tg = tg as usize;
        assert!(tg < vocab, "target {tg} out of vocab {vocab}");
        let row = &logits[i * vocab..(i + 1) * vocab];
        let mx = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f64;
        for &v in row {
            sum += ((v - mx) as f64).exp();
        }
        let lse = mx as f64 + sum.ln();
        let c = w as f64 / denom;
        loss += c * (lse - row[tg] as f64);
        let dr = &mut d[i * vocab..(i + 1) * vocab];
        for (j, &v) in row.iter().enumerate() {
            dr[j] = (((v as f64) - lse).exp() * c) as f32;
        }
        dr[tg] -= c as f32;
    }
    (loss as f32, d)
}

/// How the per-token terms of a batch are normalised.
#[derive(Clone, Debug, PartialEq)]
pub enum Normalization {
    /// Eq. 2: one denominator `T_B` = loss-bearing tokens in the whole batch
    /// (zero-weight tokens included). Source weights follow the token mixture.
    Unified,
    /// "Separate losses": `L = Σ_s coeffs[s] · (Σ_{seq∈s} Σ_ℓ −w_ℓ log π)/T_s`,
    /// with `T_s` the loss-bearing tokens of source `s` in the batch. The
    /// paper's two-source form is `coeffs = [1, α]`. A source absent from the
    /// batch contributes nothing.
    Separate { coeffs: Vec<f64> },
}

/// Per-sequence multiplier `c_k` such that the batch loss is
/// `L = −Σ_k c_k Σ_ℓ w_{k,ℓ} log π(z_{k,ℓ} | z_{k,<ℓ})`.
///
/// `Unified`: `c_k = 1/T_B`. `Separate`: `c_k = coeffs[s_k]/T_{s_k}`.
/// A zero denominator gives `c_k = 0`. `sources[k]` is the source index of
/// `seqs[k]`; it is only read by `Separate`.
pub fn sequence_scales(
    seqs: &[&WeightedSeq],
    sources: &[usize],
    norm: &Normalization,
) -> Result<Vec<f64>, WeightedSeqError> {
    assert_eq!(seqs.len(), sources.len(), "one source index per sequence");
    match norm {
        Normalization::Unified => {
            let t_b: usize = seqs.iter().map(|s| s.num_loss_tokens()).sum();
            let c = if t_b == 0 { 0.0 } else { 1.0 / t_b as f64 };
            Ok(vec![c; seqs.len()])
        }
        Normalization::Separate { coeffs } => {
            let mut t_s = vec![0usize; coeffs.len()];
            for (k, (s, &src)) in seqs.iter().zip(sources).enumerate() {
                let slot = t_s.get_mut(src).ok_or(WeightedSeqError::UnknownSource { seq: k, source: src })?;
                *slot += s.num_loss_tokens();
            }
            Ok(sources
                .iter()
                .map(|&src| if t_s[src] == 0 { 0.0 } else { coeffs[src] / t_s[src] as f64 })
                .collect())
        }
    }
}

/// Weighted-MLE loss of a batch and its gradient w.r.t. each sequence's logits.
///
/// `logits[k]` is `[seqs[k].tokens.len(), vocab]` row-major, row `r`
/// predicting `tokens[r + 1]` (see the module docs). Returns the loss
/// (Eq. 2 of arXiv:2610.40564 under [`Normalization::Unified`]) and one
/// gradient buffer per sequence, same shape as its logits. Rows that are not
/// loss-bearing, or have weight 0, get a zero gradient.
pub fn weighted_mle_loss(
    seqs: &[&WeightedSeq],
    sources: &[usize],
    logits: &[&[f32]],
    vocab: usize,
    norm: &Normalization,
) -> Result<(f32, Vec<Vec<f32>>), WeightedSeqError> {
    assert_eq!(seqs.len(), logits.len(), "one logits slice per sequence");
    for (k, s) in seqs.iter().enumerate() {
        s.validate()?;
        let expected = s.tokens.len() * vocab;
        if logits[k].len() != expected {
            return Err(WeightedSeqError::LogitsShape { seq: k, expected, got: logits[k].len() });
        }
        if let Some(p) = s.tokens.iter().position(|&t| t as usize >= vocab) {
            return Err(WeightedSeqError::TokenOutOfVocab { seq: k, position: p });
        }
    }
    let scales = sequence_scales(seqs, sources, norm)?;
    let mut loss = 0.0f64;
    let mut grads = Vec::with_capacity(seqs.len());
    for (k, s) in seqs.iter().enumerate() {
        let (targets, mut w) = s.row_targets();
        let c = scales[k];
        for x in w.iter_mut() {
            *x = (*x as f64 * c) as f32;
        }
        let (l, g) = weighted_cross_entropy_rows(logits[k], &targets, &w, vocab, 1.0);
        loss += l as f64;
        grads.push(g);
    }
    Ok((loss as f32, grads))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg_vec(seed: u64, n: usize, scale: f32) -> Vec<f32> {
        let mut rng = seed;
        (0..n)
            .map(|_| {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((rng >> 32) as i32 as f32) / (i32::MAX as f32) * scale
            })
            .collect()
    }

    fn log_softmax_at(row: &[f32], t: usize) -> f64 {
        let mx = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
        let s: f64 = row.iter().map(|&v| (v as f64 - mx).exp()).sum();
        row[t] as f64 - mx - s.ln()
    }

    #[test]
    fn all_ones_matches_existing_cross_entropy() {
        let (n, v) = (7, 11);
        let logits = lcg_vec(1, n * v, 3.0);
        let targets: Vec<u32> = (0..n as u32).map(|i| (i * 5 + 2) % v as u32).collect();
        let (l_ref, g_ref) = modgrad_transformer::seq::cross_entropy_rows(&logits, &targets, v);
        let (l, g) = weighted_cross_entropy_rows(&logits, &targets, &vec![1.0; n], v, n as f64);
        assert!((l - l_ref).abs() <= 1e-6 * l_ref.abs().max(1.0), "{l} vs {l_ref}");
        for (a, b) in g.iter().zip(&g_ref) {
            assert!((a - b).abs() <= 1e-7, "{a} vs {b}");
        }
    }

    #[test]
    fn prompt_tokens_are_masked() {
        let v = 6;
        let s = WeightedSeq::masked_prompt(vec![1, 2, 3, 4, 5], 3).unwrap();
        assert_eq!(s.weights, vec![0.0, 0.0, 0.0, 1.0, 1.0]);
        assert_eq!(s.num_loss_tokens(), 2);
        let logits = lcg_vec(7, 5 * v, 2.0);
        let (loss, g) = weighted_mle_loss(&[&s], &[0], &[&logits], v, &Normalization::Unified).unwrap();
        // Only rows 2 (→ token 4) and 3 (→ token 5) carry loss.
        let want = -(log_softmax_at(&logits[2 * v..3 * v], 4) + log_softmax_at(&logits[3 * v..4 * v], 5)) / 2.0;
        assert!((loss as f64 - want).abs() < 1e-6, "{loss} vs {want}");
        for r in [0, 1, 4] {
            assert!(g[0][r * v..(r + 1) * v].iter().all(|&x| x == 0.0), "row {r} not masked");
        }
        // Changing prompt-predicting logits leaves the loss unchanged.
        let mut l2 = logits.clone();
        for x in &mut l2[..2 * v] {
            *x += 5.0;
        }
        let (loss2, _) = weighted_mle_loss(&[&s], &[0], &[&l2], v, &Normalization::Unified).unwrap();
        assert_eq!(loss, loss2);
        // Non-zero prompt weight is rejected.
        assert_eq!(
            WeightedSeq::new(vec![1, 2, 3], vec![1.0, 1.0, 1.0], 2),
            Err(WeightedSeqError::WeightedPrompt { position: 0 })
        );
    }

    #[test]
    fn t_b_counts_zero_weight_failure_tokens() {
        let v = 5;
        // Success: prompt 2, completion 3 tokens, weight 2.
        let ok = WeightedSeq::completion(vec![1, 2, 3, 4, 0], 2, 2.0).unwrap();
        // Failure: prompt 2, completion 4 tokens, weight 0.
        let bad = WeightedSeq::completion(vec![1, 2, 4, 4, 1, 3], 2, 0.0).unwrap();
        let scales = sequence_scales(&[&ok, &bad], &[0, 0], &Normalization::Unified).unwrap();
        assert_eq!(scales, vec![1.0 / 7.0; 2]);
        let lo = lcg_vec(3, 5 * v, 2.0);
        let lb = lcg_vec(4, 6 * v, 2.0);
        let (loss, gs) = weighted_mle_loss(&[&ok, &bad], &[0, 0], &[&lo, &lb], v, &Normalization::Unified).unwrap();
        let num: f64 = (1..4).map(|r| -2.0 * log_softmax_at(&lo[r * v..(r + 1) * v], ok.tokens[r + 1] as usize)).sum();
        assert!((loss as f64 - num / 7.0).abs() < 1e-6, "{loss} vs {}", num / 7.0);
        assert!(gs[1].iter().all(|&x| x == 0.0));
        // Without the failure, T_B shrinks to 3 and the loss grows.
        let (loss_alone, _) = weighted_mle_loss(&[&ok], &[0], &[&lo], v, &Normalization::Unified).unwrap();
        assert!((loss_alone as f64 - num / 3.0).abs() < 1e-6);
    }

    #[test]
    fn unified_vs_separate_hand_computed() {
        // Uniform logits over V = 4: every token costs −log π = ln 4.
        let v = 4;
        let ln4 = (4.0f64).ln();
        // Source 0: one text seq, 5 tokens → 4 loss tokens, weight 1.
        let a = WeightedSeq::uniform(vec![0, 1, 2, 3, 0]);
        // Source 1: two completions, prompt 1, 2 loss tokens each;
        // weights 3 and 0.
        let b1 = WeightedSeq::completion(vec![0, 1, 2], 1, 3.0).unwrap();
        let b2 = WeightedSeq::completion(vec![0, 3, 3], 1, 0.0).unwrap();
        let seqs = [&a, &b1, &b2];
        let src = [0, 1, 1];
        let la = vec![0.0f32; 5 * v];
        let lb = vec![0.0f32; 3 * v];
        let logits: [&[f32]; 3] = [&la, &lb, &lb];
        // Unified: (4·1 + 2·3 + 2·0)·ln4 / 8 = 10/8 ln4.
        let (u, _) = weighted_mle_loss(&seqs, &src, &logits, v, &Normalization::Unified).unwrap();
        assert!((u as f64 - 10.0 / 8.0 * ln4).abs() < 1e-6);
        // Separate, α = 0.5: 4 ln4/4 + 0.5 · (6 ln4)/4 = 1.75 ln4.
        let norm = Normalization::Separate { coeffs: vec![1.0, 0.5] };
        let (s, _) = weighted_mle_loss(&seqs, &src, &logits, v, &norm).unwrap();
        assert!((s as f64 - 1.75 * ln4).abs() < 1e-6);
        assert_eq!(
            sequence_scales(&seqs, &[0, 2, 1], &norm),
            Err(WeightedSeqError::UnknownSource { seq: 1, source: 2 })
        );
    }

    #[test]
    fn weighted_ce_gradcheck() {
        let (n, v) = (5, 6);
        let logits = lcg_vec(0xC0FFEE, n * v, 2.0);
        let targets = vec![1u32, 0, 5, 3, 2];
        let weights = vec![1.0f32, 0.0, 2.5, 0.25, 0.0];
        let denom = 7.0;
        let (_, grad) = weighted_cross_entropy_rows(&logits, &targets, &weights, v, denom);
        // The loss is returned as f32, so roundoff in (f(x+h) − f(x−h)) is ~1e-7·L;
        // with weighted rows the gradients are small (w/denom ≈ 0.04), so use
        // h = 1e-2: central-difference truncation error O(h²) stays below it.
        let eps = 1e-2f32;
        let mut max_err = 0.0f32;
        for i in 0..n * v {
            let mut lp = logits.clone();
            let mut lm = logits.clone();
            lp[i] += eps;
            lm[i] -= eps;
            let fp = weighted_cross_entropy_rows(&lp, &targets, &weights, v, denom).0;
            let fm = weighted_cross_entropy_rows(&lm, &targets, &weights, v, denom).0;
            let fd = (fp - fm) / (2.0 * eps);
            let an = grad[i];
            let err = (fd - an).abs() / (fd.abs().max(an.abs()).max(1e-3));
            max_err = max_err.max(err);
        }
        assert!(max_err < 1.5e-2, "max relative grad error {max_err}");
        for r in [1, 4] {
            assert!(grad[r * v..(r + 1) * v].iter().all(|&x| x == 0.0));
        }
    }

    #[test]
    fn batch_loss_gradcheck() {
        let v = 5;
        let a = WeightedSeq::uniform(vec![0, 4, 2, 1]);
        let b = WeightedSeq::completion(vec![3, 1, 2, 4, 0], 2, 1.5).unwrap();
        let seqs = [&a, &b];
        let src = [0, 1];
        let norm = Normalization::Separate { coeffs: vec![1.0, 0.7] };
        let mut flat = lcg_vec(99, 9 * v, 2.0);
        let f = |flat: &[f32]| {
            let (x, y) = flat.split_at(4 * v);
            weighted_mle_loss(&seqs, &src, &[x, y], v, &norm).unwrap()
        };
        let (_, g) = f(&flat);
        let grad: Vec<f32> = g.concat();
        let eps = 1e-2f32;
        let mut max_err = 0.0f32;
        for i in 0..flat.len() {
            let x0 = flat[i];
            flat[i] = x0 + eps;
            let fp = f(&flat).0;
            flat[i] = x0 - eps;
            let fm = f(&flat).0;
            flat[i] = x0;
            let fd = (fp - fm) / (2.0 * eps);
            let err = (fd - grad[i]).abs() / (fd.abs().max(grad[i].abs()).max(1e-3));
            max_err = max_err.max(err);
        }
        assert!(max_err < 1.5e-2, "max relative grad error {max_err}");
    }
}
