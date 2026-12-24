//! GptModel: full transformer forward pass.
//! TransformerService: wraps GptModel as a Service (drop-in for InferenceService).
//!
//! Forward: embed → smear → (resid_scale → block) * n → backout → norm → lm_head
//!
//! Two paths:
//!   - Prefill: batch-process prompt tokens (fills KV cache)
//!   - Decode:  single-token autoregressive generation

// Service integration types — provided by the main modgrad crate at runtime.
// In standalone mode, TransformerService is not available.
#[cfg(feature = "__service_integration")]
use modgrad_io_types::{LogitMods, Request, Response, Service};
use super::block::TransformerBlock;
use super::config::GptConfig;
use super::dims::*;
use super::kv_cache::*;
use super::norm::ScaledRmsNorm;
use super::ops::TransformerOps;
use super::position::PositionEncoding;
use super::residual::{ForwardCtx, ResidualLambdas};
use super::rope::RotaryEmbedding;
use super::smear::{Inference, Smear, Training};
use super::tensor::Tensor2;

/// The full GPT model.
pub struct GptModel {
    /// Token embedding table: [vocab_size, model_dim].
    pub embed: Tensor2<VocabSize, ModelDim>,
    /// LM head (output projection): [vocab_size, model_dim].
    pub lm_head: Tensor2<VocabSize, ModelDim>,
    /// Final RMS norm with learned scale.
    pub final_norm: ScaledRmsNorm,
    /// Smear (previous-token mixing) in inference mode.
    pub smear_inference: Smear<Inference>,
    /// Smear in training mode (for prefill sequence processing).
    pub smear_training: Smear<Training>,
    /// Transformer blocks.
    pub blocks: Vec<TransformerBlock>,
    /// Residual lambdas.
    pub lambdas: ResidualLambdas,
    /// RoPE embeddings.
    pub rope: RotaryEmbedding,
    /// Position encoding strategy.
    pub position: Box<dyn PositionEncoding>,
    /// Config (kept for runtime queries).
    pub config: GptConfig,
}

impl GptModel {
    /// Prefill: process all prompt tokens in batch.
    ///
    /// Takes an Empty cache, fills K/V for all layers, returns Prefilled cache.
    /// Returns the last token's logits (needed for the first decode step).
    pub fn forward_prefill(
        &self,
        token_ids: &[i64],
        mut cache: KvCache<Empty>,
        ctx: &mut ForwardCtx,
        backend: &dyn TransformerOps,
    ) -> (Vec<f32>, KvCache<Prefilled>) {
        let md = self.config.model_dim.get();
        let vocab = self.config.vocab_size.get();
        let seq_len = token_ids.len();

        // Embed all tokens: [seq_len, model_dim]
        let mut hidden = vec![0.0f32; seq_len * md];
        for (t, &tid) in token_ids.iter().enumerate() {
            let row = self.embed.row(tid as usize);
            hidden[t * md..(t + 1) * md].copy_from_slice(row);
        }

        // Smear (training mode — processes whole sequence)
        self.smear_training.forward(&mut hidden, seq_len);

        // Save x0 for residual shortcuts
        ctx.set_x0_batch(&hidden, seq_len);
        ctx.midpoint_cached = false;

        // Token IDs as usize for VE lookup
        let tids: Vec<usize> = token_ids.iter().map(|&t| t as usize).collect();

        // Run through all blocks
        for block in &self.blocks {
            let window = self.config.window_size(block.layer_idx);
            block.forward_prefill(
                &mut hidden,
                &mut cache,
                &self.rope,
                ctx,
                &self.lambdas,
                seq_len,
                &tids,
                window,
                backend,
            );
        }

        // Mid-layer backout (applied to all tokens)
        ctx.apply_backout_batch(&mut hidden, seq_len, self.lambdas.backout_lambda);

        // Store last token's embedding for smear in decode mode
        cache.set_prev_embedding(&hidden[(seq_len - 1) * md..seq_len * md]);

        // Compute logits for last token only
        let last_hidden = &hidden[(seq_len - 1) * md..seq_len * md];
        let mut normed = vec![0.0f32; md];
        self.final_norm.forward(last_hidden, &mut normed);

        let mut logits = vec![0.0f32; vocab];
        backend.matvec_nobias(
            self.lm_head.as_slice(), &normed, &mut logits,
            vocab, md,
        );

        let prefilled = cache.prefill(seq_len);
        (logits, prefilled)
    }

    /// Decode: forward pass for a single token.
    ///
    /// Returns logits `[vocab_size]`.
    pub fn forward_one(
        &self,
        token_id: usize,
        cache: &mut KvCache<Decoding>,
        ctx: &mut ForwardCtx,
        backend: &dyn TransformerOps,
    ) -> Vec<f32> {
        let md = self.config.model_dim.get();
        let vocab = self.config.vocab_size.get();

        // Token embedding
        let mut hidden = self.embed.row(token_id).to_vec();

        // Smear: mix with previous token
        self.smear_inference.forward_one(&mut hidden, &cache.prev_embedding);

        // Save x0 for residual shortcuts
        ctx.set_x0_one(&hidden);
        ctx.midpoint_cached = false;

        let position = cache.seq_len();

        // Run through all blocks
        for block in &self.blocks {
            let window = self.config.window_size(block.layer_idx);
            block.forward_one(
                &mut hidden,
                cache,
                &self.rope,
                ctx,
                &self.lambdas,
                position,
                token_id,
                window,
                backend,
            );
        }

        // Mid-layer backout
        ctx.apply_backout(&mut hidden, self.lambdas.backout_lambda);

        // Update prev_embedding for next token's smear
        cache.set_prev_embedding(&hidden);
        cache.advance();

        // Final norm
        let mut normed = vec![0.0f32; md];
        self.final_norm.forward(&hidden, &mut normed);

        // LM head: logits = lm_head @ normed
        let mut logits = vec![0.0f32; vocab];
        backend.matvec_nobias(
            self.lm_head.as_slice(), &normed, &mut logits,
            vocab, md,
        );

        logits
    }

    /// Looped prefill (`arXiv:2510.25741 §3.1–§3.2, §5.4.2`): applies the
    /// weight-tied block stack `self.config.recurrent_steps.max(1)` times,
    /// populating `cache.steps[r]` for every recurrent step `r`.
    ///
    /// If `exit_gate` is provided, tracks Q-exit CDF on the last prompt token
    /// and returns `(logits_at_exit_step, prefilled_cache, exit_step)` where
    /// `exit_step ∈ 1..=R` (still populates all `R` prefill caches so
    /// [`LoopKvMode::LastStepOnly`] has the final-step cache ready).
    pub fn forward_prefill_looped(
        &self,
        token_ids: &[i64],
        mut cache: LoopedKvCache<Empty>,
        exit_gate: Option<&ExitGate>,
        q_threshold: f32,
        ctx: &mut ForwardCtx,
        backend: &dyn TransformerOps,
    ) -> (Vec<f32>, LoopedKvCache<Prefilled>, usize) {
        let md = self.config.model_dim.get();
        let vocab = self.config.vocab_size.get();
        let seq_len = token_ids.len();
        let r_steps = self.config.recurrent_steps.max(1);
        assert_eq!(cache.steps.len(), r_steps, "LoopedKvCache step count mismatch");

        // Embed + smear once.
        let mut hidden = vec![0.0f32; seq_len * md];
        for (t, &tid) in token_ids.iter().enumerate() {
            let row = self.embed.row(tid as usize);
            hidden[t * md..(t + 1) * md].copy_from_slice(row);
        }
        self.smear_training.forward(&mut hidden, seq_len);
        ctx.set_x0_batch(&hidden, seq_len);

        let tids: Vec<usize> = token_ids.iter().map(|&t| t as usize).collect();
        let mut surv = 1.0f32;
        let mut cdf = 0.0f32;
        let mut exit_step: Option<usize> = None;
        let mut exit_normed = vec![0.0f32; md];
        let mut normed = vec![0.0f32; md];

        for r in 0..r_steps {
            ctx.midpoint_cached = false;
            for block in &self.blocks {
                let window = self.config.window_size(block.layer_idx);
                block.forward_prefill(
                    &mut hidden,
                    &mut cache.steps[r],
                    &self.rope,
                    ctx,
                    &self.lambdas,
                    seq_len,
                    &tids,
                    window,
                    backend,
                );
            }
            ctx.apply_backout_batch(&mut hidden, seq_len, self.lambdas.backout_lambda);
            let last_hidden = &hidden[(seq_len - 1) * md..seq_len * md];
            cache.steps[r].set_prev_embedding(last_hidden);

            self.final_norm.forward(last_hidden, &mut normed);
            if exit_step.is_none() {
                let mut should_exit = r + 1 == r_steps;
                if let Some(gate) = exit_gate {
                    if r + 1 < r_steps {
                        let lam = gate.lambda(&normed);
                        cdf += lam * surv;
                        surv *= 1.0 - lam;
                        if cdf >= q_threshold {
                            should_exit = true;
                        }
                    }
                }
                if should_exit {
                    exit_step = Some(r + 1);
                    exit_normed.copy_from_slice(&normed);
                }
            }
        }

        let mut logits = vec![0.0f32; vocab];
        backend.matvec_nobias(self.lm_head.as_slice(), &exit_normed, &mut logits, vocab, md);
        let prefilled = cache.prefill(seq_len);
        (logits, prefilled, exit_step.unwrap_or(r_steps))
    }

    /// Looped single-token decode supporting both [`LoopKvMode::Full`] and
    /// [`LoopKvMode::LastStepOnly`] plus deterministic Q-exit halting.
    ///
    /// Returns `(logits, steps_used)`.
    pub fn forward_one_looped(
        &self,
        token_id: usize,
        cache: &mut LoopedKvCache<Decoding>,
        exit_gate: Option<&ExitGate>,
        q_threshold: f32,
        ctx: &mut ForwardCtx,
        backend: &dyn TransformerOps,
    ) -> (Vec<f32>, usize) {
        let md = self.config.model_dim.get();
        let vocab = self.config.vocab_size.get();
        let r_steps = self.config.recurrent_steps.max(1);
        assert!(
            !cache.steps.is_empty(),
            "LoopedKvCache must have at least one cache"
        );
        if cache.mode == LoopKvMode::Full {
            assert_eq!(cache.steps.len(), r_steps, "Full LoopedKvCache step count mismatch");
        }

        // Token embedding + smear from step 0's previous embedding.
        let mut hidden = self.embed.row(token_id).to_vec();
        self.smear_inference.forward_one(&mut hidden, &cache.steps[0].prev_embedding);
        ctx.set_x0_one(&hidden);

        let position = cache.seq_len();
        let mut surv = 1.0f32;
        let mut cdf = 0.0f32;
        let mut normed = vec![0.0f32; md];
        let mut steps_used = r_steps;

        for r in 0..r_steps {
            ctx.midpoint_cached = false;
            let cache_idx = match cache.mode {
                LoopKvMode::Full => r,
                // In LastStepOnly mode, every step reads 0..position and writes
                // slot `position`, so whichever step exits last leaves the final
                // executed step's K/V in slot `position`.
                LoopKvMode::LastStepOnly => 0,
            };
            for block in &self.blocks {
                let window = self.config.window_size(block.layer_idx);
                block.forward_one_kv(
                    &mut hidden,
                    &mut cache.steps[cache_idx],
                    &self.rope,
                    ctx,
                    &self.lambdas,
                    position,
                    token_id,
                    window,
                    backend,
                    true,
                );
            }
            ctx.apply_backout(&mut hidden, self.lambdas.backout_lambda);
            self.final_norm.forward(&hidden, &mut normed);

            if let Some(gate) = exit_gate {
                if r + 1 < r_steps {
                    let lam = gate.lambda(&normed);
                    cdf += lam * surv;
                    surv *= 1.0 - lam;
                    if cdf >= q_threshold {
                        steps_used = r + 1;
                        break;
                    }
                }
            }
        }

        for c in &mut cache.steps {
            c.set_prev_embedding(&hidden);
        }
        cache.advance();

        let mut logits = vec![0.0f32; vocab];
        backend.matvec_nobias(self.lm_head.as_slice(), &normed, &mut logits, vocab, md);
        (logits, steps_used)
    }
}

/// Ouro-style exit gate parameters (`λ = σ(w · h + b)`) passed to looped
/// inference methods without changing [`GptModel`]'s struct layout.
#[derive(Debug, Clone)]
pub struct ExitGate {
    pub weight: Vec<f32>,
    pub bias: f32,
}

impl ExitGate {
    pub fn lambda(&self, hidden: &[f32]) -> f32 {
        debug_assert_eq!(self.weight.len(), hidden.len());
        let mut z = self.bias;
        for (&w, &h) in self.weight.iter().zip(hidden.iter()) {
            z += w * h;
        }
        if z >= 0.0 {
            1.0 / (1.0 + (-z).exp())
        } else {
            let e = z.exp();
            e / (1.0 + e)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builder::TransformerBuilder;
    use crate::config::*;
    use modgrad_compute::backend::CpuBackend;
    use crate::weights::{BlockWeights, GptWeights};
    use modgrad_compute::neuron::SimpleRng;

    #[test]
    fn looped_inference_q_exit_and_kv_modes() {
        let (hd, nh) = (4usize, 2usize);
        let md = hd * nh;
        let vocab = 8usize;
        let mlp = md * 2;
        let config = GptConfig {
            model_dim: ModelDim::new(md),
            num_heads: NumHeads::new(nh),
            num_kv_heads: NumKvHeads::new(nh),
            head_dim: HeadDim::new(hd),
            num_layers: NumLayers::new(2),
            vocab_size: VocabSize::new(vocab),
            mlp_dim: MlpDim::new(mlp),
            max_seq_len: SeqLen::new(16),
            rope_base: 10000.0,
            qk_norm_scale: 1.0,
            use_qk_norm: false,
            window_pattern: WindowPattern::Full,
            mlp_activation: MlpActivation::ReluSquared,
            layer_overrides: Vec::new(),
            tie_embeddings: false,
            logit_cap: 0.0,
            recurrent_steps: 4,
            has_exit_gate: true,
            value_embed: ValueEmbedConfig { gate_channels: md, ..Default::default() },
            residual: ResidualConfig {
                resid_start: 1.0,
                resid_end: 1.0,
                x0_start: 0.0,
                x0_end: 0.0,
                backout_lambda: 0.0,
            },
            smear: SmearConfig { gate_channels: md, lambda: 0.0 },
            precision: Precision::F32,
            norm_eps: 1e-5,
        };
        let mut rng = SimpleRng::new(77);
        let mut randn = |n: usize| -> Vec<f32> { (0..n).map(|_| rng.next_normal() * 0.25).collect() };
        let blocks = (0..2)
            .map(|i| {
                let has_ve = config.has_value_embed(LayerIdx::new_unchecked(i, config.num_layers));
                let kv_dim = config.num_kv_heads.get() * config.head_dim.get();
                BlockWeights {
                    wq: randn(md * md),
                    wk: randn(md * md),
                    wv: randn(md * md),
                    wo: randn(md * md),
                    mlp_fc: randn(mlp * md),
                    mlp_proj: randn(md * mlp),
                    ve_table: has_ve.then(|| randn(vocab * kv_dim)),
                    ve_gate: has_ve.then(|| randn(kv_dim * config.value_embed.gate_channels)),
                }
            })
            .collect();
        let weights = GptWeights {
            token_embed: randn(vocab * md),
            lm_head: randn(vocab * md),
            final_norm_scale: vec![1.0; md],
            smear_gate: vec![0.0; md * config.smear.gate_channels],
            blocks,
        };
        let model = TransformerBuilder::new(config.clone())
            .with_weights(weights)
            .with_backend(CpuBackend::new())
            .build()
            .expect("build looped model");
        let backend = CpuBackend::new();
        let prompt = vec![1i64, 3, 2];

        let early_gate = ExitGate { weight: vec![0.0; md], bias: 6.0 };
        let full_gate = ExitGate { weight: vec![0.0; md], bias: -6.0 };

        // Full KV mode retains all 4 caches.
        let kv_full = LoopedKvCache::new(
            4, config.num_layers, config.num_kv_heads, config.head_dim,
            config.model_dim, config.max_seq_len, LoopKvMode::Full,
        );
        let mut ctx = ForwardCtx::new(config.model_dim.get());
        let (logits_early, pf_full, step_early) = model.forward_prefill_looped(
            &prompt, kv_full, Some(&early_gate), 0.5, &mut ctx, &backend,
        );
        assert_eq!(step_early, 1);
        assert_eq!(logits_early.len(), vocab);
        let mut dec_full = pf_full.start_decode();
        assert_eq!(dec_full.cache_count(), 4);
        let (_, dec_step_full) = model.forward_one_looped(
            4, &mut dec_full, Some(&full_gate), 0.99, &mut ctx, &backend,
        );
        assert_eq!(dec_step_full, 4);
        assert_eq!(dec_full.seq_len(), prompt.len() + 1);

        // LastStepOnly KV mode keeps all 4 caches during prefill, drops to 1 for decode.
        let kv_last = LoopedKvCache::new(
            4, config.num_layers, config.num_kv_heads, config.head_dim,
            config.model_dim, config.max_seq_len, LoopKvMode::LastStepOnly,
        );
        let (logits_full, pf_last, step_full) = model.forward_prefill_looped(
            &prompt, kv_last, Some(&full_gate), 0.99, &mut ctx, &backend,
        );
        assert_eq!(step_full, 4);
        assert_eq!(pf_last.cache_count(), 4);
        assert!(logits_early.iter().zip(&logits_full).any(|(a, b)| (a - b).abs() > 1e-4));
        let mut dec_last = pf_last.start_decode();
        assert_eq!(dec_last.cache_count(), 1);
        let (dl, dec_step_early) = model.forward_one_looped(
            4, &mut dec_last, Some(&early_gate), 0.5, &mut ctx, &backend,
        );
        assert_eq!(dec_step_early, 1);
        assert_eq!(dl.len(), vocab);
        assert!(dl.iter().all(|v| v.is_finite()));
        assert_eq!(dec_last.seq_len(), prompt.len() + 1);
    }
}

