//! Causal self-attention with QK norm, sliding window, and GQA.
//!
//! Single-head computation: Q/K/V projection → QK RmsNorm → RoPE → dot-product
//! attention → optional sliding window mask → softmax → V aggregation → output proj.

use super::config::GptConfig;
use super::dims::*;
use super::norm::RmsNorm;
use super::rope::RotaryEmbedding;
use super::tensor::WeightMatrix;
use super::ops::TransformerOps;
use super::attn_gate::AttnOutGate;

/// Per-layer attention weights (bias-free).
pub struct AttentionWeights {
    /// Q projection: [model_dim, model_dim] (all heads packed).
    pub wq: WeightMatrix<ModelDim, ModelDim>,
    /// K projection: [model_dim, kv_dim].
    pub wk: WeightMatrix<ModelDim, NumKvHeads>,
    /// V projection: [model_dim, kv_dim].
    pub wv: WeightMatrix<ModelDim, NumKvHeads>,
    /// Output projection: [model_dim, model_dim].
    pub wo: WeightMatrix<ModelDim, ModelDim>,
}

/// Causal self-attention module.
pub struct CausalSelfAttention {
    pub weights: AttentionWeights,
    qk_norm: RmsNorm,
    qk_scale: f32,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    gqa_ratio: usize,
    /// Optional learnable per-head attention sink bias (length = num_heads).
    /// When `Some`, the softmax over each head's scores is extended by one
    /// "drain" slot whose pre-softmax score equals `sink_bias[h]`. The slot
    /// has no associated V row, so it acts as a normalisation sponge: mass
    /// the model would otherwise dump into legitimate tokens flows there
    /// instead. Composes additively with sliding-window attention.
    /// Default `None` (no sink — vanilla softmax).
    pub sink_bias: Option<Vec<f32>>,
    /// Per-head RMSNorm on Q/K (Gemma-style). When false (Llama / Qwen2 /
    /// SmolLM3), Q/K are used raw and Q is scaled by `1/sqrt(head_dim)`,
    /// mirroring `AttentionResident` (fix 2573898).
    use_qk_norm: bool,
    /// Apply RoPE to Q/K. False on NoPE layers (`LayerOverride::no_rope`).
    /// `TransformerBlock::new` sets this from the config's layer index.
    pub use_rope: bool,
    /// Optional per-head output gate applied to the head outputs before
    /// `wo` (see `attn_gate`). Default `None`.
    pub out_gate: Option<AttnOutGate>,
}

impl CausalSelfAttention {
    pub fn new(weights: AttentionWeights, config: &GptConfig) -> Self {
        Self {
            weights,
            qk_norm: RmsNorm::new(config.norm_eps),
            qk_scale: config.qk_norm_scale,
            num_heads: config.num_heads.get(),
            num_kv_heads: config.num_kv_heads.get(),
            head_dim: config.head_dim.get(),
            gqa_ratio: config.gqa_ratio(),
            sink_bias: None,
            use_qk_norm: config.use_qk_norm,
            use_rope: true,
            out_gate: None,
        }
    }

    /// Q head → scoring-ready query (pre-RoPE): QK-norm·scale, or the
    /// standard `1/sqrt(head_dim)` scale when QK-norm is off.
    #[inline]
    fn prep_q(&self, src: &[f32], dst: &mut [f32]) {
        if self.use_qk_norm {
            self.qk_norm.forward(src, dst);
            for v in dst.iter_mut() { *v *= self.qk_scale; }
        } else {
            let s = 1.0 / (self.head_dim as f32).sqrt();
            for (d, x) in dst.iter_mut().zip(src) { *d = x * s; }
        }
    }

    /// K head (post-RoPE, as cached) → scoring-ready key.
    #[inline]
    fn prep_k(&self, src: &[f32], dst: &mut [f32]) {
        if self.use_qk_norm {
            self.qk_norm.forward(src, dst);
            for v in dst.iter_mut() { *v *= self.qk_scale; }
        } else {
            dst.copy_from_slice(src);
        }
    }

    /// `(num_heads, num_kv_heads, head_dim)`.
    pub fn head_dims(&self) -> (usize, usize, usize) {
        (self.num_heads, self.num_kv_heads, self.head_dim)
    }

    /// Whether per-head QK RMSNorm is applied.
    pub fn uses_qk_norm(&self) -> bool { self.use_qk_norm }

    /// Install a learnable per-head attention sink bias (length must equal
    /// `num_heads`). The bias enters the softmax as one extra "drain" slot
    /// per head that has no V contribution. Returns `Self` for builder-style
    /// chaining. See the `sink_bias` field doc for semantics.
    pub fn with_sink_bias(mut self, bias: Vec<f32>) -> Self {
        debug_assert_eq!(bias.len(), self.num_heads,
            "sink_bias length must equal num_heads");
        self.sink_bias = Some(bias);
        self
    }

    /// Install a per-head output gate (`num_heads` must match). Returns
    /// `Self` for builder-style chaining.
    pub fn with_out_gate(mut self, gate: AttnOutGate) -> Self {
        assert_eq!(gate.num_heads, self.num_heads, "out_gate heads must equal num_heads");
        self.out_gate = Some(gate);
        self
    }

    /// Forward pass for a single token position (decode mode).
    ///
    /// `x`: input hidden state `[model_dim]`.
    /// `kv_k`, `kv_v`: existing K/V cache slices for this layer `[seq_len, kv_dim]`.
    /// `rope`: rotary embeddings.
    /// `position`: absolute position of this token.
    /// `window`: optional sliding window size.
    /// `backend`: compute backend.
    ///
    /// Returns: output `[model_dim]`.
    pub fn forward_one(
        &self,
        x: &[f32],
        kv_k: &[f32],
        kv_v: &[f32],
        cur_k: &mut [f32],
        cur_v: &mut [f32],
        rope: &RotaryEmbedding,
        position: usize,
        seq_len: usize,
        window: Option<usize>,
        backend: &dyn TransformerOps,
        output: &mut [f32],
    ) {
        let d = self.head_dim;
        let n_heads = self.num_heads;
        let n_kv = self.num_kv_heads;
        let model_dim = n_heads * d;
        let kv_dim = n_kv * d;

        // Allocate projections
        let mut q = vec![0.0f32; model_dim];
        let mut k_proj = vec![0.0f32; kv_dim];
        let mut v_proj = vec![0.0f32; kv_dim];

        // Project Q, K, V (bias-free)
        backend.matvec_nobias(self.weights.wq.as_slice(), x, &mut q, model_dim, model_dim);
        backend.matvec_nobias(self.weights.wk.as_slice(), x, &mut k_proj, kv_dim, model_dim);
        backend.matvec_nobias(self.weights.wv.as_slice(), x, &mut v_proj, kv_dim, model_dim);

        // QK RmsNorm per head, then scale
        let mut q_normed = vec![0.0f32; d];
        let mut k_normed = vec![0.0f32; d];

        // Copy current K/V to cache output
        cur_k.copy_from_slice(&k_proj);
        cur_v.copy_from_slice(&v_proj);

        // Apply RoPE to K (skipped on NoPE layers)
        if self.use_rope {
            for h in 0..n_kv {
                rope.apply(&mut cur_k[h * d..(h + 1) * d], position);
            }
        }

        // Per-head attention
        output.fill(0.0);
        let mut head_out = vec![0.0f32; d];

        // Determine attention window
        let start = match window {
            Some(w) => position.saturating_sub(w) + 1,
            None => 0,
        };
        let attn_len = seq_len; // total cached length (including current)

        for h in 0..n_heads {
            let kv_h = h / self.gqa_ratio;

            // Extract and normalize Q head
            let q_head = &q[h * d..(h + 1) * d];
            self.prep_q(q_head, &mut q_normed);

            // Apply RoPE to Q
            if self.use_rope { rope.apply(&mut q_normed, position); }

            // Compute attention scores. With a sink installed we tack one
            // extra slot onto the end of each head's score vector containing
            // sink_bias[h]; softmax includes it but the V-sum doesn't —
            // the sink has no associated V row, so its softmax weight just
            // normalises out (the "drain" semantics).
            let sink_slot = self.sink_bias.is_some() as usize;
            let mut scores = vec![f32::NEG_INFINITY; attn_len + sink_slot];

            for t in start..attn_len {
                // Get cached K for this KV head at position t
                let k_offset = t * kv_dim + kv_h * d;
                let k_t = if t == position {
                    // Current token — use just-projected K
                    &cur_k[kv_h * d..(kv_h + 1) * d]
                } else {
                    &kv_k[k_offset..k_offset + d]
                };

                // Normalize K (or pass through when QK-norm is off)
                self.prep_k(k_t, &mut k_normed);

                // Dot product
                let mut dot = 0.0f32;
                for i in 0..d {
                    dot += q_normed[i] * k_normed[i];
                }
                scores[t] = dot;
            }
            if let Some(sink) = &self.sink_bias {
                scores[attn_len] = sink[h];
            }

            // Causal mask: positions > current are already NEG_INFINITY.
            // Softmax over the (windowed range + sink slot if present).
            let sm_end = attn_len + sink_slot;
            backend.softmax_inplace(&mut scores[start..sm_end]);

            // Weighted sum of V — only over real positions [start, attn_len).
            // The sink slot at index `attn_len` has no V row; its softmax
            // weight simply doesn't contribute.
            head_out.fill(0.0);
            for t in start..attn_len {
                let v_offset = t * kv_dim + kv_h * d;
                let v_t = if t == position {
                    &cur_v[kv_h * d..(kv_h + 1) * d]
                } else {
                    &kv_v[v_offset..v_offset + d]
                };

                let w = scores[t];
                for i in 0..d {
                    head_out[i] += w * v_t[i];
                }
            }

            // Write to concatenated output position
            output[h * d..(h + 1) * d].copy_from_slice(&head_out);
        }

        if let Some(g) = &self.out_gate {
            g.apply(x, &mut output[..model_dim]);
        }

        // Output projection: [model_dim] → [model_dim]
        let concat = output.to_vec();
        backend.matvec_nobias(self.weights.wo.as_slice(), &concat, output, model_dim, model_dim);
    }

    /// Prefill forward pass for a full sequence.
    ///
    /// `xs`: `[seq_len, model_dim]` row-major.
    /// `rope`: rotary embeddings.
    /// `start_pos`: starting position (usually 0 for fresh prefill).
    /// `window`: optional sliding window size.
    /// `backend`: compute backend.
    /// `k_out`, `v_out`: KV cache to populate `[seq_len, kv_dim]`.
    /// `output`: `[seq_len, model_dim]` row-major.
    pub fn forward_prefill(
        &self,
        xs: &[f32],
        rope: &RotaryEmbedding,
        start_pos: usize,
        seq_len: usize,
        window: Option<usize>,
        backend: &dyn TransformerOps,
        k_out: &mut [f32],
        v_out: &mut [f32],
        output: &mut [f32],
    ) {
        let d = self.head_dim;
        let n_heads = self.num_heads;
        let n_kv = self.num_kv_heads;
        let model_dim = n_heads * d;
        let kv_dim = n_kv * d;

        // Project all Q, K, V at once
        let mut all_q = vec![0.0f32; seq_len * model_dim];
        let mut all_k = vec![0.0f32; seq_len * kv_dim];
        let mut all_v = vec![0.0f32; seq_len * kv_dim];

        for t in 0..seq_len {
            let x = &xs[t * model_dim..(t + 1) * model_dim];
            backend.matvec_nobias(self.weights.wq.as_slice(), x,
                &mut all_q[t * model_dim..(t + 1) * model_dim], model_dim, model_dim);
            backend.matvec_nobias(self.weights.wk.as_slice(), x,
                &mut all_k[t * kv_dim..(t + 1) * kv_dim], kv_dim, model_dim);
            backend.matvec_nobias(self.weights.wv.as_slice(), x,
                &mut all_v[t * kv_dim..(t + 1) * kv_dim], kv_dim, model_dim);
        }

        // Apply RoPE to K (skipped on NoPE layers)
        if self.use_rope {
            for t in 0..seq_len {
                for h in 0..n_kv {
                    rope.apply(&mut all_k[t * kv_dim + h * d..t * kv_dim + (h + 1) * d], start_pos + t);
                }
            }
        }

        // Write K/V to cache
        k_out[..seq_len * kv_dim].copy_from_slice(&all_k);
        v_out[..seq_len * kv_dim].copy_from_slice(&all_v);

        // Per-token, per-head attention
        let mut q_normed = vec![0.0f32; d];
        let mut k_normed = vec![0.0f32; d];
        let mut head_out = vec![0.0f32; d];
        let mut scores_buf = vec![0.0f32; seq_len];

        for t in 0..seq_len {
            let pos = start_pos + t;
            let mut concat = vec![0.0f32; model_dim];

            for h in 0..n_heads {
                let kv_h = h / self.gqa_ratio;

                // Normalize Q
                let q_head = &all_q[t * model_dim + h * d..t * model_dim + (h + 1) * d];
                self.prep_q(q_head, &mut q_normed);
                if self.use_rope { rope.apply(&mut q_normed, pos); }

                // Attention scores
                let start = match window {
                    Some(w) => pos.saturating_sub(w) + 1,
                    None => 0,
                };
                // Only attend to positions 0..=t (causal)
                let end = t + 1;

                scores_buf[..end].fill(f32::NEG_INFINITY);
                for s in start.min(end)..end {
                    let k_s = &all_k[s * kv_dim + kv_h * d..s * kv_dim + (kv_h + 1) * d];
                    self.prep_k(k_s, &mut k_normed);

                    let mut dot = 0.0f32;
                    for i in 0..d { dot += q_normed[i] * k_normed[i]; }
                    scores_buf[s] = dot;
                }

                let score_slice = &mut scores_buf[start.min(end)..end];
                if !score_slice.is_empty() {
                    backend.softmax_inplace(score_slice);
                }

                // Weighted V sum
                head_out.fill(0.0);
                for s in start.min(end)..end {
                    let v_s = &all_v[s * kv_dim + kv_h * d..s * kv_dim + (kv_h + 1) * d];
                    let w = scores_buf[s];
                    for i in 0..d { head_out[i] += w * v_s[i]; }
                }

                concat[h * d..(h + 1) * d].copy_from_slice(&head_out);
            }

            if let Some(g) = &self.out_gate {
                g.apply(&xs[t * model_dim..(t + 1) * model_dim], &mut concat);
            }

            // Output projection
            backend.matvec_nobias(self.weights.wo.as_slice(), &concat,
                &mut output[t * model_dim..(t + 1) * model_dim], model_dim, model_dim);
        }
    }
}
