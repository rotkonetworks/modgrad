//! TransformerBlock: a single layer implementing Filter.
//!
//! Forward: norm → attn (+VE) → residual → norm → mlp → residual
//!
//! Each block is composable via the Filter trait, enabling per-layer
//! telemetry, interception, or replacement.
//!
//! Two paths: `forward_prefill` (batch prompt) and `forward_one` (single token decode).

use super::attention::CausalSelfAttention;
use super::config::GptConfig;
use super::dims::*;
use super::kv_cache::*;
use super::mlp::{Mlp, SwigluMlp};
use super::norm::RmsNorm;
use super::ops::TransformerOps;
use super::residual::{ForwardCtx, ResidualLambdas};
use super::rope::RotaryEmbedding;
use super::value_embed::ValueEmbedding;

/// A single transformer block.
pub struct TransformerBlock {
    pub attn: CausalSelfAttention,
    pub mlp: Mlp,
    pub attn_norm: RmsNorm,
    pub mlp_norm: RmsNorm,
    pub value_embed: Option<ValueEmbedding>,
    pub layer_idx: LayerIdx,
    /// Learnable pre-attention RMSNorm scale (HF `input_layernorm`).
    /// `None` = unscaled norm (original modgrad blocks).
    pub attn_norm_scale: Option<Vec<f32>>,
    /// Learnable pre-MLP RMSNorm scale (HF `post_attention_layernorm`).
    pub mlp_norm_scale: Option<Vec<f32>>,
    /// SwiGLU MLP (Llama-family). When `Some`, used instead of `mlp`.
    pub swiglu: Option<SwigluMlp>,
    norm_eps: f32,
    model_dim: usize,
    kv_dim: usize,
}

impl TransformerBlock {
    pub fn new(
        attn: CausalSelfAttention,
        mlp: Mlp,
        value_embed: Option<ValueEmbedding>,
        layer_idx: LayerIdx,
        config: &GptConfig,
    ) -> Self {
        let mut attn = attn;
        attn.use_rope = config.layer_uses_rope(layer_idx.get());
        Self {
            attn,
            mlp,
            attn_norm_scale: None,
            mlp_norm_scale: None,
            swiglu: None,
            norm_eps: config.norm_eps,
            attn_norm: RmsNorm::new(config.norm_eps),
            mlp_norm: RmsNorm::new(config.norm_eps),
            value_embed,
            layer_idx,
            model_dim: config.model_dim.get(),
            kv_dim: config.num_kv_heads.get() * config.head_dim.get(),
        }
    }

    /// Llama-family block: learnable norm scales + SwiGLU MLP.
    pub fn with_llama_parts(
        mut self,
        attn_norm_scale: Vec<f32>,
        mlp_norm_scale: Vec<f32>,
        swiglu: SwigluMlp,
    ) -> Self {
        debug_assert_eq!(attn_norm_scale.len(), self.model_dim);
        debug_assert_eq!(mlp_norm_scale.len(), self.model_dim);
        self.attn_norm_scale = Some(attn_norm_scale);
        self.mlp_norm_scale = Some(mlp_norm_scale);
        self.swiglu = Some(swiglu);
        self
    }

    /// RMS norm epsilon used by this block's norms.
    pub fn norm_eps(&self) -> f32 { self.norm_eps }

    #[inline]
    fn norm_attn(&self, src: &[f32], dst: &mut [f32]) {
        match &self.attn_norm_scale {
            Some(g) => scaled_rms(src, g, dst, self.norm_eps),
            None => self.attn_norm.forward(src, dst),
        }
    }

    #[inline]
    fn norm_mlp(&self, src: &[f32], dst: &mut [f32]) {
        match &self.mlp_norm_scale {
            Some(g) => scaled_rms(src, g, dst, self.norm_eps),
            None => self.mlp_norm.forward(src, dst),
        }
    }

    #[inline]
    fn run_mlp(&self, x: &[f32], out: &mut [f32], backend: &dyn TransformerOps) {
        match &self.swiglu {
            Some(m) => m.forward(x, out, backend),
            None => self.mlp.forward(x, out, backend),
        }
    }

    /// Prefill forward pass for a full prompt sequence.
    ///
    /// `hidden`: `[seq_len, model_dim]` row-major — modified in-place.
    /// `cache`: KV cache (Empty state — layer K/V written directly).
    /// `rope`: rotary embeddings.
    /// `ctx`: cross-block context (x0 is per-token, midpoint cached at midpoint layer).
    /// `lambdas`: per-layer residual lambdas.
    /// `token_ids`: token IDs for value embedding lookup.
    /// `window`: optional sliding window size.
    /// `backend`: compute backend.
    pub fn forward_prefill(
        &self,
        hidden: &mut [f32],
        cache: &mut KvCache<Empty>,
        rope: &RotaryEmbedding,
        ctx: &mut ForwardCtx,
        lambdas: &ResidualLambdas,
        seq_len: usize,
        token_ids: &[usize],
        window: Option<usize>,
        backend: &dyn TransformerOps,
    ) {
        let li = self.layer_idx.get();
        let md = self.model_dim;
        let kv_dim = self.kv_dim;

        // Cache midpoint using first token's hidden (representative for the layer)
        ctx.maybe_cache_midpoint(&hidden[..md], self.layer_idx, lambdas.midpoint);

        // ─── Attention sub-layer ────────────────────────────
        // Norm all tokens
        let mut normed = vec![0.0f32; seq_len * md];
        for t in 0..seq_len {
            self.norm_attn(
                &hidden[t * md..(t + 1) * md],
                &mut normed[t * md..(t + 1) * md],
            );
        }

        // Run prefill attention — populates K/V in k_out/v_out
        let mut k_out = vec![0.0f32; seq_len * kv_dim];
        let mut v_out = vec![0.0f32; seq_len * kv_dim];
        let mut attn_out = vec![0.0f32; seq_len * md];

        self.attn.forward_prefill(
            &normed, rope, 0, seq_len, window, backend,
            &mut k_out, &mut v_out, &mut attn_out,
        );

        // Apply value embeddings to V before writing to cache
        if let Some(ref ve) = self.value_embed {
            for t in 0..seq_len {
                ve.apply(
                    &mut v_out[t * kv_dim..(t + 1) * kv_dim],
                    &normed[t * md..(t + 1) * md],
                    token_ids[t],
                );
            }
        }

        // Write K/V to cache
        cache.layer_mut(li).write(&k_out, &v_out, 0, seq_len);

        // Residual connection (attention) — per-token
        for t in 0..seq_len {
            let h = &mut hidden[t * md..(t + 1) * md];
            let a = &attn_out[t * md..(t + 1) * md];
            lambdas.apply(h, a, &ctx.x0[t * md..(t + 1) * md], self.layer_idx);
        }

        // ─── MLP sub-layer ──────────────────────────────────
        for t in 0..seq_len {
            self.norm_mlp(
                &hidden[t * md..(t + 1) * md],
                &mut normed[t * md..(t + 1) * md],
            );
        }

        let mut mlp_out = vec![0.0f32; md];
        for t in 0..seq_len {
            self.run_mlp(
                &normed[t * md..(t + 1) * md],
                &mut mlp_out,
                backend,
            );
            let h = &mut hidden[t * md..(t + 1) * md];
            lambdas.apply(h, &mlp_out, &ctx.x0[t * md..(t + 1) * md], self.layer_idx);
        }
    }

    /// Forward pass for a single token (decode mode).
    pub fn forward_one(
        &self,
        hidden: &mut [f32],
        cache: &mut KvCache<Decoding>,
        rope: &RotaryEmbedding,
        ctx: &mut ForwardCtx,
        lambdas: &ResidualLambdas,
        position: usize,
        token_id: usize,
        window: Option<usize>,
        backend: &dyn TransformerOps,
    ) {
        self.forward_one_kv(
            hidden, cache, rope, ctx, lambdas, position, token_id, window, backend, true,
        );
    }

    /// Forward pass for a single token with explicit KV-cache write control
    /// (used by looped decoding).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_one_kv(
        &self,
        hidden: &mut [f32],
        cache: &mut KvCache<Decoding>,
        rope: &RotaryEmbedding,
        ctx: &mut ForwardCtx,
        lambdas: &ResidualLambdas,
        position: usize,
        token_id: usize,
        window: Option<usize>,
        backend: &dyn TransformerOps,
        write_kv: bool,
    ) {
        let li = self.layer_idx.get();
        let md = self.model_dim;
        let kv_dim = self.kv_dim;

        // Cache midpoint if needed
        ctx.maybe_cache_midpoint(hidden, self.layer_idx, lambdas.midpoint);

        // ─── Attention sub-layer ────────────────────────────
        let mut normed = vec![0.0f32; md];
        self.norm_attn(hidden, &mut normed);

        let mut attn_out = vec![0.0f32; md];
        let mut cur_k = vec![0.0f32; kv_dim];
        let mut cur_v = vec![0.0f32; kv_dim];

        let kv = cache.layer(li);
        let kv_k = kv.k_slice(position).to_vec();
        let kv_v = kv.v_slice(position).to_vec();

        self.attn.forward_one(
            &normed,
            &kv_k, &kv_v,
            &mut cur_k, &mut cur_v,
            rope, position,
            position + 1,
            window,
            backend,
            &mut attn_out,
        );

        // Apply value embedding if this layer has it
        if let Some(ref ve) = self.value_embed {
            ve.apply(&mut cur_v, &normed, token_id);
        }

        // Write K/V to cache
        if write_kv {
            cache.layer_mut(li).write(&cur_k, &cur_v, position, 1);
        }

        // Residual connection (attention)
        lambdas.apply(hidden, &attn_out, &ctx.x0, self.layer_idx);

        // ─── MLP sub-layer ──────────────────────────────────
        self.norm_mlp(hidden, &mut normed);

        let mut mlp_out = vec![0.0f32; md];
        self.run_mlp(&normed, &mut mlp_out, backend);

        // Residual connection (MLP)
        lambdas.apply(hidden, &mlp_out, &ctx.x0, self.layer_idx);
    }
}

/// `dst = scale * src / sqrt(mean(src^2) + eps)` (HF LlamaRMSNorm, f32).
#[inline]
pub(crate) fn scaled_rms(src: &[f32], scale: &[f32], dst: &mut [f32], eps: f32) {
    let n = src.len() as f32;
    let ss: f32 = src.iter().map(|x| x * x).sum();
    let inv_rms = 1.0 / (ss / n + eps).sqrt();
    for i in 0..src.len() {
        dst[i] = scale[i] * (src[i] * inv_rms);
    }
}
