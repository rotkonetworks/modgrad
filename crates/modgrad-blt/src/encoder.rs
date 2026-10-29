//! Local encoder: bytes → patch representations.
//!
//! Per BLT paper §3.2 (Pagnoni et al. 2024): a lightweight transformer
//! with `lE` byte-level layers (typically 1, paper §4.8). Each layer is
//! a transformer block followed by an encoder cross-attention block;
//! the cross-attention pools byte representations within each patch
//! into a patch query (paper §3.2.2).
//!
//! Initial patch query pooling + linear projection is part of the
//! cross-attention bridge owned by `crate::cross_attn` — by the time
//! the bridge produces `patch_reps_out` the byte→patch projection is
//! already applied (BLT §4.8 max-pool then linear).
//!
//! Owner: agent sasha (with [`crate::decoder`] and [`crate::model`]).
//!
//! Only available with `--features rocm`.

#![cfg(feature = "rocm")]
#![allow(clippy::too_many_arguments)]

use modgrad_codec::ngram_hash::NgramHashEmbeddings;
use modgrad_compute::backend::{GpuVec, ResidencyError};
use modgrad_compute::neuron::SimpleRng;
use modgrad_device::backend::{HipBatch, HipBuffer};
use modgrad_transformer::attention::{AttentionWeights, CausalSelfAttention};
use modgrad_transformer::block::TransformerBlock;
use modgrad_transformer::config::{
    GptConfig, MlpActivation, Precision, ResidualConfig, SmearConfig,
    ValueEmbedConfig, WindowPattern,
};
use modgrad_transformer::dims::*;
use modgrad_transformer::kv_cache_resident::KvCacheResident;
use modgrad_transformer::mlp::{Mlp, MlpWeights, SwigluMlp, SwigluWeights};
use modgrad_transformer::residual::ResidualLambdas;
use modgrad_transformer::resident::{
    AttentionBackwardScratch, AttentionResidentGrads, AttentionScratch,
    KvGradAccumulator,
    SwigluBackwardScratch, SwigluResidentGrads, SwigluScratch,
    TransformerBlockResident, TransformerBlockScratch,
};
use modgrad_transformer::rope::RotaryEmbedding;
use modgrad_transformer::tensor::Tensor2;

use crate::cross_attn::{
    cross_attn_encoder_backward, CrossAttention, CrossAttnBwdCache,
    CrossAttnConfig, CrossAttnDirection, CrossAttnGrads, CrossAttnScratch,
};

// ─── Config ──────────────────────────────────────────────────

/// Hyperparameters for [`LocalEncoder`].
///
/// Field meanings track BLT paper §3.2 / §4.8 verbatim where possible.
#[derive(Debug, Clone)]
pub struct LocalEncoderConfig {
    /// Number of byte-level transformer layers (`lE`). Paper §4.8 uses 1.
    pub n_layers: usize,
    /// Residual stream width on the byte side.
    pub byte_dim: usize,
    /// Residual stream width on the patch side. Cross-attention bridges
    /// `byte_dim → patch_dim`.
    pub patch_dim: usize,
    /// Number of attention heads in the byte transformer.
    pub n_heads: usize,
    /// Per-head dimension. `n_heads * head_dim == byte_dim`.
    pub head_dim: usize,
    /// FFN inner dimension (SwiGLU intermediate width).
    pub mlp_dim: usize,
    /// RMSNorm epsilon for both pre-norm sites in the byte block.
    pub norm_eps: f32,
    /// RoPE base frequency.
    pub rope_base: f32,
    /// Maximum byte sequence length (sizes the byte KV cache).
    pub max_seq_len: usize,
    /// Smallest n-gram size for the hash embedding augmentation.
    /// Paper §3.2.1 uses 3.
    pub ngram_min_n: usize,
    /// Largest n-gram size. Paper §3.2.1 uses 8.
    pub ngram_max_n: usize,
    /// Per-n hash table size. Paper §3.2.1 uses ~500K.
    pub ngram_vocab_per_n: usize,
    /// Sliding-window attention pattern for the byte-level layers.
    /// Defaults to `WindowPattern::Full` (no SWA) to match BLT's typical
    /// byte-side configuration. Set to ::Sssl or ::Custom to enable SWA
    /// per-layer; the encoder derives `byte_windows[]` from this at
    /// construction and threads it through forward.
    pub window_pattern: WindowPattern,
}

impl LocalEncoderConfig {
    /// Validate dimensional consistency. Returns `Err` on a misconfigured
    /// shape so construction fails loudly rather than silently producing
    /// shape-mismatched buffers.
    pub fn validate(&self) -> Result<(), ResidencyError> {
        if self.n_heads == 0 || self.head_dim == 0 {
            return Err(ResidencyError::WrongVariant {
                expected: "n_heads > 0 and head_dim > 0",
                got: "zero head config",
            });
        }
        if self.n_heads * self.head_dim != self.byte_dim {
            return Err(ResidencyError::WrongVariant {
                expected: "n_heads * head_dim == byte_dim",
                got: "encoder dim mismatch",
            });
        }
        if self.ngram_max_n < self.ngram_min_n {
            return Err(ResidencyError::WrongVariant {
                expected: "ngram_max_n >= ngram_min_n",
                got: "invalid ngram range",
            });
        }
        Ok(())
    }

    /// Project the byte-level config into a [`GptConfig`] suitable for
    /// constructing host [`TransformerBlock`]s. We reuse the existing
    /// transformer machinery rather than reimplementing the byte
    /// transformer.
    pub(crate) fn to_gpt_config(&self, num_layers: usize) -> GptConfig {
        GptConfig {
            model_dim: ModelDim::new(self.byte_dim),
            num_heads: NumHeads::new(self.n_heads),
            num_kv_heads: NumKvHeads::new(self.n_heads),
            head_dim: HeadDim::new(self.head_dim),
            num_layers: NumLayers::new(num_layers.max(1)),
            // The host-side block knows nothing about a byte vocab — vocab
            // is consumed by the embedding table the encoder owns directly.
            // 256 keeps the validator happy.
            vocab_size: VocabSize::new(256),
            mlp_dim: MlpDim::new(self.mlp_dim),
            max_seq_len: SeqLen::new(self.max_seq_len),
            rope_base: self.rope_base,
            qk_norm_scale: 1.0,
            use_qk_norm: false,
            window_pattern: self.window_pattern.clone(),
            mlp_activation: MlpActivation::SwiGlu,
            layer_overrides: Vec::new(),
            tie_embeddings: false,
            logit_cap: 0.0,
            recurrent_steps: 1,
            has_exit_gate: false,
            value_embed: ValueEmbedConfig::default(),
            // x_lambda = 0 throughout collapses the residual stream to
            // the standard pre-norm transformer the resident path is
            // tuned for; matches `tiny_config` in `modgrad-transformer`.
            residual: ResidualConfig {
                resid_start: 1.0,
                resid_end: 1.0,
                x0_start: 0.0,
                x0_end: 0.0,
                backout_lambda: 0.0,
            },
            smear: SmearConfig::default(),
            precision: Precision::F32,
            norm_eps: self.norm_eps,
        }
    }
}

// ─── Encoder ─────────────────────────────────────────────────

/// Local byte-side encoder. See module docs.
pub struct LocalEncoder {
    /// Byte embedding table `[256 × byte_dim]` row-major on device.
    pub byte_embed_dev: HipBuffer,
    /// Hash n-gram embedding tables (paper §3.2.1). Host-side because
    /// augmentation is a sparse table lookup with `O(N · n_gram_sizes)`
    /// host cost — small relative to the resident matvec budget. This is
    /// the **source of truth for the forward** (`embed_bytes` reads it).
    pub ngram: NgramHashEmbeddings,
    /// Device mirror of `ngram.flat_tables()` (`[n_params]` row-major,
    /// table-major). The resident AdamW updates *this* buffer in place;
    /// [`sync_ngram_tables_from_dev`](Self::sync_ngram_tables_from_dev)
    /// then copies it back into the host `ngram` so the next forward sees
    /// the trained values. Kept in lockstep with `ngram` at construction.
    pub ngram_tables_dev: HipBuffer,
    /// `lE` byte-level transformer blocks.
    pub byte_layers: Vec<TransformerBlockResident>,
    /// Per-byte-layer attention window (`None` = full attention). Derived
    /// from `LocalEncoderConfig::window_pattern` at construction so the
    /// pattern lives at the right scope: the encoder owns the byte-side
    /// windowing decision; individual blocks stay config-agnostic.
    pub byte_windows: Vec<Option<usize>>,
    /// One cross-attention bridge per byte layer.
    pub cross_attns: Vec<CrossAttention>,
    /// Byte-level KV cache. One slab per byte layer.
    pub byte_kv_cache: KvCacheResident,
    /// Byte-level RoPE (`head_dim` × `max_seq_len`).
    pub rope: RotaryEmbedding,
    /// Configuration carried alongside for shape introspection.
    pub config: LocalEncoderConfig,
}

impl LocalEncoder {
    /// Allocate device buffers, upload deterministic random weights,
    /// and build the byte transformer + cross-attention bridges.
    ///
    /// Random weights are seeded from the config so two `new` calls with
    /// the same config produce the same model — useful for the smoke
    /// test's deterministic assertions.
    pub fn new(config: LocalEncoderConfig) -> Result<Self, ResidencyError> {
        config.validate()?;
        let byte_dim = config.byte_dim;
        let n_layers = config.n_layers.max(1);

        // ── Byte embedding table ──
        let mut rng = SimpleRng::new(
            ((byte_dim * config.patch_dim).max(1) * n_layers.max(1)) as u64 ^ 0xB17E_B17E,
        );
        // Scale chosen to give ~unit variance on the augmented embedding
        // (BLT divides by `n_gram_sizes + 1` after the table sum).
        let embed_scale = 0.05_f32;
        let byte_embed: Vec<f32> = (0..256 * byte_dim)
            .map(|_| rng.next_normal() * embed_scale)
            .collect();
        let byte_embed_dev = HipBuffer::new(byte_embed.len() * 4)?;
        byte_embed_dev.copy_from_host(&byte_embed)?;

        // ── N-gram hash augmentation ──
        let ngram = NgramHashEmbeddings::new(
            byte_dim,
            config.ngram_vocab_per_n,
            config.ngram_min_n,
            config.ngram_max_n,
        );
        // Device mirror of the hash tables — the AdamW-trainable copy.
        // Seeded from the host tables so the two start identical.
        let ngram_tables_dev = HipBuffer::new(ngram.n_params() * 4)?;
        ngram_tables_dev.copy_from_host(&ngram.flat_tables())?;

        // ── Byte transformer blocks ──
        let gpt_config = config.to_gpt_config(n_layers);
        let lambdas = ResidualLambdas::from_config(&gpt_config.residual, gpt_config.num_layers);
        let kv_dim = gpt_config.num_kv_heads.get() * gpt_config.head_dim.get();

        let mut byte_layers = Vec::with_capacity(n_layers);
        for li in 0..n_layers {
            let attn_w = AttentionWeights {
                wq: Tensor2::new(randn(&mut rng, byte_dim * byte_dim, embed_scale), byte_dim, byte_dim).unwrap(),
                wk: Tensor2::new(randn(&mut rng, kv_dim * byte_dim, embed_scale), kv_dim, byte_dim).unwrap(),
                wv: Tensor2::new(randn(&mut rng, kv_dim * byte_dim, embed_scale), kv_dim, byte_dim).unwrap(),
                wo: Tensor2::new(randn(&mut rng, byte_dim * byte_dim, embed_scale), byte_dim, byte_dim).unwrap(),
            };
            let attn = CausalSelfAttention::new(attn_w, &gpt_config);

            let swiglu_w = SwigluWeights {
                gate: Tensor2::new(randn(&mut rng, config.mlp_dim * byte_dim, embed_scale), config.mlp_dim, byte_dim).unwrap(),
                up: Tensor2::new(randn(&mut rng, config.mlp_dim * byte_dim, embed_scale), config.mlp_dim, byte_dim).unwrap(),
                down: Tensor2::new(randn(&mut rng, byte_dim * config.mlp_dim, embed_scale), byte_dim, config.mlp_dim).unwrap(),
            };
            let swiglu = SwigluMlp::new(swiglu_w, gpt_config.model_dim, gpt_config.mlp_dim);

            // Build a host TransformerBlock with a placeholder ReLU² Mlp
            // that the resident path never invokes (it requires SwiGLU).
            let placeholder_mlp = Mlp::new(
                MlpWeights {
                    fc: Tensor2::zeros(config.mlp_dim, byte_dim),
                    proj: Tensor2::zeros(byte_dim, config.mlp_dim),
                },
                gpt_config.model_dim,
                gpt_config.mlp_dim,
            );
            let layer_idx = LayerIdx::new(li, gpt_config.num_layers).unwrap();
            let block = TransformerBlock::new(attn, placeholder_mlp, None, layer_idx, &gpt_config);

            let resident = TransformerBlockResident::from_block(&block, &swiglu, &lambdas, &gpt_config)?;
            byte_layers.push(resident);
        }

        // ── Per-layer windows from gpt_config (mirrors GptModelResident) ──
        let byte_windows: Vec<Option<usize>> = (0..n_layers)
            .map(|li| gpt_config.window_size(
                LayerIdx::new(li, gpt_config.num_layers).unwrap()
            ))
            .collect();

        // ── Cross-attention bridges ──
        let cross_cfg = CrossAttnConfig {
            byte_dim,
            patch_dim: config.patch_dim,
            num_heads: config.n_heads.max(1),
            head_dim: (config.patch_dim / config.n_heads.max(1)).max(1),
            norm_eps: config.norm_eps,
            direction: CrossAttnDirection::Encoder,
        };
        let mut cross_attns = Vec::with_capacity(n_layers);
        for li in 0..n_layers {
            // Per-layer deterministic seed so the cross-attn weights are
            // reproducible across reconstructions of the encoder.
            let seed = 0xC0FF_EE00_u64 ^ ((li as u64) << 16) ^ (byte_dim as u64);
            cross_attns.push(CrossAttention::new(&cross_cfg, seed)?);
        }

        // ── Byte KV cache ──
        let byte_kv_cache = KvCacheResident::new(
            n_layers,
            gpt_config.num_kv_heads.get(),
            gpt_config.head_dim.get(),
            gpt_config.max_seq_len.get(),
            byte_dim,
        )?;

        let rope = RotaryEmbedding::new(
            gpt_config.head_dim,
            gpt_config.max_seq_len,
            gpt_config.rope_base,
        );

        Ok(Self {
            byte_embed_dev,
            ngram,
            ngram_tables_dev,
            byte_layers,
            byte_windows,
            cross_attns,
            byte_kv_cache,
            rope,
            config,
        })
    }

    /// Download the AdamW-updated device mirror of the n-gram tables back
    /// into the host `ngram.tables`, so the next host-side `embed_bytes`
    /// forward observes the trained values. The trainer calls this once
    /// per step, after the resident AdamW dispatch for
    /// `encoder.ngram_tables`. No-op-cheap relative to the matvec budget
    /// (one D2H of `n_params` floats).
    pub fn sync_ngram_tables_from_dev(&mut self) -> Result<(), ResidencyError> {
        let mut flat = vec![0.0f32; self.ngram.n_params()];
        self.ngram_tables_dev.copy_to_host(&mut flat)?;
        self.ngram.load_flat_tables(&flat);
        Ok(())
    }

    /// Number of byte-level layers (`lE`).
    #[inline]
    pub fn n_layers(&self) -> usize { self.byte_layers.len() }

    /// Byte-side residual width.
    #[inline]
    pub fn byte_dim(&self) -> usize { self.config.byte_dim }

    /// Patch-side residual width.
    #[inline]
    pub fn patch_dim(&self) -> usize { self.config.patch_dim }

    /// Forward bytes → patch reps.
    ///
    /// `bytes`: input byte sequence `[N]`.
    /// `boundaries`: patch boundaries `[0, b_1, b_2, …, N]`. The number
    /// of patches is `boundaries.len() - 1`. Bytes in `[boundaries[p],
    /// boundaries[p+1])` are pooled into patch `p`.
    /// `scratch`: caller-owned scratch reused across calls.
    /// `patch_reps_out`: `[n_patches × patch_dim]` row-major device
    /// buffer; written in-place.
    ///
    /// Caller must reset `byte_kv_cache` between calls if reusing the
    /// encoder for a fresh sequence (the cache `seq_len` accumulates
    /// across calls). For the smoke test we allocate per-call.
    pub fn forward(
        &mut self,
        batch: &HipBatch,
        bytes: &[u8],
        boundaries: &[usize],
        scratch: &mut LocalEncoderScratch,
        patch_reps_out: &mut GpuVec,
    ) -> Result<(), ResidencyError> {
        let n_bytes = bytes.len();
        let n_patches = boundaries.len().saturating_sub(1);
        let byte_dim = self.config.byte_dim;
        let patch_dim = self.config.patch_dim;

        debug_assert_eq!(scratch.byte_reps.len(), self.config.max_seq_len * byte_dim);
        debug_assert_eq!(patch_reps_out.len(), n_patches * patch_dim);
        debug_assert!(n_bytes <= self.config.max_seq_len);
        debug_assert!(n_patches > 0);
        debug_assert_eq!(boundaries[0], 0);
        debug_assert_eq!(boundaries[boundaries.len() - 1], n_bytes);

        // ── Stage 1: byte embedding + n-gram hash augmentation (host) ──
        //
        // Embedding lookup + n-gram augmentation is sparse; we do it on
        // the host then upload `[n_bytes × byte_dim]` once. The cost is
        // O(N · byte_dim · n_gram_sizes) host work, which is dominated
        // by the device-side block forward for any non-trivial N.
        let mut byte_embed_table = vec![0.0f32; 256 * byte_dim];
        self.byte_embed_dev.copy_to_host(&mut byte_embed_table)?;
        let augmented = self.ngram.embed_bytes(bytes, &byte_embed_table, byte_dim);
        debug_assert_eq!(augmented.len(), n_bytes * byte_dim);

        // ── Stage 2: byte transformer ──
        //
        // Loop bytes through each block as a per-token decode. The byte
        // KV cache must be reset by the caller between sequences;
        // positions run 0..n_bytes for this call.
        let mut hidden_dev = GpuVec::try_hip(byte_dim)?;
        let x0_dev = GpuVec::try_hip(byte_dim)?;

        // Initial byte_reps = augmented embeddings.
        upload_byte_reps(&augmented, n_bytes, byte_dim, &mut scratch.byte_reps)?;
        let mut layer_patch: Option<GpuVec> = None;

        for (li, (block, cross)) in self.byte_layers.iter().zip(self.cross_attns.iter()).enumerate() {
            let window = self.byte_windows[li];
            // Per-byte forward through this block. We reload `hidden_dev`
            // from the current byte_reps slab so each token sees the
            // post-previous-layer state.
            for t in 0..n_bytes {
                copy_byte_rep_to_hidden(
                    &scratch.byte_reps, t, byte_dim, &mut hidden_dev,
                )?;
                batch.note_dispatch()?;

                block.forward(
                    batch,
                    &mut hidden_dev,
                    &x0_dev,
                    &mut self.byte_kv_cache,
                    t,
                    window,
                    &self.rope,
                    &mut scratch.attn_scratch,
                    &mut scratch.mlp_scratch,
                    &mut scratch.block_scratch,
                )?;

                copy_hidden_to_byte_rep(
                    &hidden_dev, t, byte_dim, &mut scratch.byte_reps,
                )?;
                batch.note_dispatch()?;
            }

            // Encoder cross-attn: pool byte reps within each patch and
            // project to `patch_dim`. The patch side is a residual
            // stream, P_l = P_{l-1} + CA_l(H_l) with P_0 = 0: layer 0
            // writes `patch_reps_out`, later layers add onto it.
            if li == 0 {
                cross.forward_encoder(
                    batch,
                    &scratch.byte_reps,
                    boundaries,
                    &mut scratch.cross_scratch,
                    patch_reps_out,
                )?;
            } else {
                if layer_patch.is_none() {
                    layer_patch = Some(GpuVec::try_hip(patch_reps_out.len())?);
                }
                let layer_patch = layer_patch.as_mut().expect("allocated above");
                cross.forward_encoder(
                    batch,
                    &scratch.byte_reps,
                    boundaries,
                    &mut scratch.cross_scratch,
                    layer_patch,
                )?;
                accumulate_pair(batch, layer_patch, patch_reps_out)?;
            }
        }

        let _ = patch_dim;
        Ok(())
    }
}

// ─── Scratch ─────────────────────────────────────────────────

/// Caller-owned scratch buffers for [`LocalEncoder::forward`].
///
/// One allocation up front, reused across forward passes. Sized to
/// fit `max_seq_len` bytes through the byte transformer.
pub struct LocalEncoderScratch {
    /// `[max_seq_len × byte_dim]` row-major; rolling per-byte
    /// representations after the most-recent byte layer.
    pub byte_reps: GpuVec,
    /// Per-block forward scratch reused across the byte stack.
    pub block_scratch: TransformerBlockScratch,
    /// Per-block attention scratch.
    pub attn_scratch: AttentionScratch,
    /// Per-block SwiGLU scratch.
    pub mlp_scratch: SwigluScratch,
    /// Per-call cross-attn scratch.
    pub cross_scratch: CrossAttnScratch,
}

impl LocalEncoderScratch {
    /// Allocate scratch sized for the given encoder config.
    pub fn new(config: &LocalEncoderConfig) -> Result<Self, ResidencyError> {
        let byte_dim = config.byte_dim;
        let n_heads = config.n_heads.max(1);
        let head_dim = config.head_dim.max(1);
        let kv_dim = n_heads * head_dim;
        let mlp_dim = config.mlp_dim;
        let max_seq = config.max_seq_len;

        Ok(Self {
            byte_reps: GpuVec::try_hip(max_seq * byte_dim)?,
            block_scratch: TransformerBlockScratch::with_dims(
                byte_dim, kv_dim, mlp_dim, n_heads * max_seq,
            )?,
            attn_scratch: AttentionScratch::new(n_heads, head_dim, kv_dim, max_seq)?,
            mlp_scratch: SwigluScratch::new(byte_dim, mlp_dim)?,
            cross_scratch: CrossAttnScratch::new(
                &CrossAttnConfig {
                    byte_dim: config.byte_dim,
                    patch_dim: config.patch_dim,
                    num_heads: config.n_heads.max(1),
                    head_dim: (config.patch_dim / config.n_heads.max(1)).max(1),
                    norm_eps: config.norm_eps,
                    direction: CrossAttnDirection::Encoder,
                },
                /* max_kv_len = */ max_seq,
                /* max_n_bytes = */ max_seq,
                /* max_n_patches = */ max_seq,
            )?,
        })
    }
}

// ─── Helpers ─────────────────────────────────────────────────

/// Sample `n` floats from a `N(0, scale²)` distribution.
fn randn(rng: &mut SimpleRng, n: usize, scale: f32) -> Vec<f32> {
    (0..n).map(|_| rng.next_normal() * scale).collect()
}

/// Upload `augmented[0..n_bytes * byte_dim]` into the leading rows of
/// `byte_reps`. Tail rows (`n_bytes..max_seq`) are left untouched —
/// the per-byte forward only reads positions `0..n_bytes`.
fn upload_byte_reps(
    augmented: &[f32],
    n_bytes: usize,
    byte_dim: usize,
    byte_reps: &mut GpuVec,
) -> Result<(), ResidencyError> {
    let buf = match byte_reps {
        GpuVec::Hip(b) => b,
        other => return Err(ResidencyError::WrongVariant {
            expected: "Hip", got: other.variant_name(),
        }),
    };
    // copy_from_host length-checks against the buffer's allocated size,
    // not the f32 count we want — use the slice length directly.
    let n = n_bytes * byte_dim;
    buf.copy_from_host(&augmented[..n])?;
    Ok(())
}

/// D2D copy one byte rep `byte_reps[t * byte_dim..(t+1) * byte_dim]` →
/// `hidden_dev[..byte_dim]`.
fn copy_byte_rep_to_hidden(
    byte_reps: &GpuVec,
    t: usize,
    byte_dim: usize,
    hidden_dev: &mut GpuVec,
) -> Result<(), ResidencyError> {
    use modgrad_device::backend::rocm::ffi;
    let src = match byte_reps {
        GpuVec::Hip(b) => b,
        other => return Err(ResidencyError::WrongVariant {
            expected: "Hip", got: other.variant_name(),
        }),
    };
    let dst = match hidden_dev {
        GpuVec::Hip(b) => b,
        other => return Err(ResidencyError::WrongVariant {
            expected: "Hip", got: other.variant_name(),
        }),
    };
    let off_bytes = t * byte_dim * 4;
    let n_bytes = byte_dim * 4;
    const HIP_D2D: std::os::raw::c_int = 3;
    let err = unsafe {
        ffi::hipMemcpy(
            dst.device_ptr(),
            (src.device_ptr() as *const u8).add(off_bytes) as *const std::os::raw::c_void,
            n_bytes,
            HIP_D2D,
        )
    };
    if err != 0 {
        return Err(ResidencyError::Backend(
            modgrad_device::backend::BackendError::Runtime(format!(
                "byte_rep → hidden D2D: {}", ffi::hip_err_str(err),
            )),
        ));
    }
    Ok(())
}

// ─── Backward — grads, cache, forward_for_backward, backward ────

/// Per-layer device-resident weight gradient bundle for [`LocalEncoder`].
///
/// Mirrors the model: each byte transformer layer has the standard
/// attention + SwiGLU resident grad pair (re-used from
/// `modgrad-transformer`), plus a [`CrossAttnGrads`] for the per-layer
/// cross-attention bridge. The byte embedding gradient is sparse —
/// only the rows corresponding to bytes seen in the call get non-zero
/// values — but we hold the full `[256 × byte_dim]` slab for parity
/// with `GptBackwardState::d_embed`.
pub struct LocalEncoderGrads {
    /// One per byte transformer layer.
    pub attn_grads: Vec<AttentionResidentGrads>,
    /// One per byte transformer layer (SwiGLU MLP).
    pub mlp_grads: Vec<SwigluResidentGrads>,
    /// One per byte layer (each layer has its own cross-attn bridge).
    pub cross_attn_grads: Vec<CrossAttnGrads>,
    /// `[256 × byte_dim]` row-major. Sparse: row `b` accumulates the
    /// gradient for byte id `b`.
    pub d_byte_embed: GpuVec,
    /// `[n_params]` flat (table-major, matching
    /// [`NgramHashEmbeddings::flat_tables`]). Gradient for the n-gram hash
    /// tables; scattered host-side in `LocalEncoder::backward`'s layer-0
    /// branch, consumed by the trainer under key `encoder.ngram_tables`.
    pub d_ngram_tables: GpuVec,
    byte_dim: usize,
}

impl LocalEncoderGrads {
    /// Allocate fresh zero grads for the given encoder.
    pub fn zeros_for(encoder: &LocalEncoder) -> Result<Self, ResidencyError> {
        let n_layers = encoder.n_layers();
        let byte_dim = encoder.byte_dim();
        let n_heads = encoder.config.n_heads.max(1);
        let head_dim = encoder.config.head_dim.max(1);
        let kv_dim = n_heads * head_dim;
        let mlp_dim = encoder.config.mlp_dim;

        let mut attn_grads = Vec::with_capacity(n_layers);
        let mut mlp_grads = Vec::with_capacity(n_layers);
        let mut cross_attn_grads = Vec::with_capacity(n_layers);
        let cross_cfg = CrossAttnConfig {
            byte_dim,
            patch_dim: encoder.patch_dim(),
            num_heads: n_heads,
            head_dim: (encoder.patch_dim() / n_heads).max(1),
            norm_eps: encoder.config.norm_eps,
            direction: CrossAttnDirection::Encoder,
        };
        for _ in 0..n_layers {
            attn_grads.push(AttentionResidentGrads::new(byte_dim, kv_dim)?);
            mlp_grads.push(SwigluResidentGrads::new(byte_dim, mlp_dim)?);
            cross_attn_grads.push(CrossAttnGrads::zeros_for_config(&cross_cfg)?);
        }
        let d_byte_embed = GpuVec::try_hip(256 * byte_dim)?;
        let d_ngram_tables = GpuVec::try_hip(encoder.ngram.n_params().max(1))?;
        Ok(Self {
            attn_grads, mlp_grads, cross_attn_grads,
            d_byte_embed, d_ngram_tables, byte_dim,
        })
    }

    /// Reset every accumulator to zero.
    pub fn zero_resident(&mut self, batch: &HipBatch) -> Result<(), ResidencyError> {
        // Attn / MLP grads: re-allocate-style zero via H2D upload.
        // TODO(blt-bwd): replace with `memset_resident` once exposed.
        for g in &mut self.attn_grads {
            zero_gpuvec(&mut g.dweight_q)?;
            zero_gpuvec(&mut g.dbias_q)?;
            zero_gpuvec(&mut g.dweight_k)?;
            zero_gpuvec(&mut g.dbias_k)?;
            zero_gpuvec(&mut g.dweight_v)?;
            zero_gpuvec(&mut g.dbias_v)?;
            zero_gpuvec(&mut g.dweight_o)?;
            zero_gpuvec(&mut g.dbias_o)?;
        }
        for g in &mut self.mlp_grads {
            zero_gpuvec(&mut g.dweight_gate)?;
            zero_gpuvec(&mut g.dbias_gate)?;
            zero_gpuvec(&mut g.dweight_up)?;
            zero_gpuvec(&mut g.dbias_up)?;
            zero_gpuvec(&mut g.dweight_down)?;
            zero_gpuvec(&mut g.dbias_down)?;
        }
        for g in &mut self.cross_attn_grads {
            g.zero_resident(batch)?;
        }
        let zeros = vec![0.0f32; 256 * self.byte_dim];
        self.d_byte_embed.copy_from(&zeros);
        let ngram_zeros = vec![0.0f32; self.d_ngram_tables.len()];
        self.d_ngram_tables.copy_from(&ngram_zeros);
        Ok(())
    }
}

/// Per-call backward cache for [`LocalEncoder::forward_for_backward`].
///
/// Holds one [`TransformerBlockScratch`] per (layer, byte position) so
/// each token's per-layer activations are recoverable in backward.
/// (The reference `GptBackwardState` reuses one scratch per layer
/// because it processes one token; the encoder iterates over many
/// bytes per layer so we need per-byte scratch.) It also retains a
/// [`CrossAttnBwdCache`] per layer for the cross-attention bridge.
pub struct LocalEncoderBwdCache {
    /// `[n_layers][n_bytes]` block scratch (per-byte forward
    /// activations: attn_input, attn_normed, attn_out, mlp_input,
    /// mlp_normed, mlp_out, plus the saved q/k/v/scores/head/silu
    /// snapshots).
    pub block_scratches: Vec<Vec<TransformerBlockScratch>>,
    /// One cross-attn cache per layer.
    pub cross_caches: Vec<CrossAttnBwdCache>,
    /// `[n_bytes × byte_dim]` host snapshot of the augmented embedding
    /// after stage 1 (byte embed + n-gram). Used by backward to know
    /// what the input to layer 0's attention was so the byte-embed
    /// gradient can be scattered correctly.
    pub augmented_input_host: Vec<f32>,
    /// `[n_bytes]` byte ids for the current call (for scattering the
    /// embedding gradient).
    pub byte_ids: Vec<u8>,
    /// `[n_layers][n_bytes × byte_dim]` host snapshot of the byte_reps
    /// at each layer's *output*. Layer 0 reads `augmented_input_host`,
    /// layer 1 reads `layer_outputs[0]`, etc.
    pub layer_outputs_host: Vec<Vec<f32>>,
    cap_n_bytes: usize,
}

impl LocalEncoderBwdCache {
    pub fn new(
        encoder: &LocalEncoder,
        max_n_patches: usize,
    ) -> Result<Self, ResidencyError> {
        let n_layers = encoder.n_layers();
        let byte_dim = encoder.byte_dim();
        let n_heads = encoder.config.n_heads.max(1);
        let head_dim = encoder.config.head_dim.max(1);
        let kv_dim = n_heads * head_dim;
        let mlp_dim = encoder.config.mlp_dim;
        let max_seq = encoder.config.max_seq_len;
        let cross_cfg = CrossAttnConfig {
            byte_dim,
            patch_dim: encoder.patch_dim(),
            num_heads: n_heads,
            head_dim: (encoder.patch_dim() / n_heads).max(1),
            norm_eps: encoder.config.norm_eps,
            direction: CrossAttnDirection::Encoder,
        };

        let mut block_scratches = Vec::with_capacity(n_layers);
        let mut cross_caches = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            let mut layer_scratches = Vec::with_capacity(max_seq);
            for _ in 0..max_seq {
                layer_scratches.push(TransformerBlockScratch::with_dims(
                    byte_dim, kv_dim, mlp_dim, n_heads * max_seq,
                )?);
            }
            block_scratches.push(layer_scratches);
            cross_caches.push(CrossAttnBwdCache::new(
                &cross_cfg,
                /* max_n_queries = */ max_n_patches,
                /* max_kv_len    = */ max_seq,
            )?);
        }
        Ok(Self {
            block_scratches,
            cross_caches,
            augmented_input_host: vec![0.0; max_seq * byte_dim],
            byte_ids: vec![0u8; max_seq],
            layer_outputs_host: vec![vec![0.0; max_seq * byte_dim]; n_layers],
            cap_n_bytes: max_seq,
        })
    }
}

impl LocalEncoder {
    /// Forward pass that additionally populates `cache` for backward.
    ///
    /// Same semantics as [`LocalEncoder::forward`]; the only differences
    /// are (a) per-byte block forward uses `forward_for_backward` so
    /// activations are saved into `cache.block_scratches[li][t]`, and
    /// (b) the cross-attention bridge uses
    /// [`CrossAttention::forward_encoder_for_backward`] so the cross-
    /// attn cache is populated for the per-layer backward call.
    pub fn forward_for_backward(
        &mut self,
        batch: &HipBatch,
        bytes: &[u8],
        boundaries: &[usize],
        scratch: &mut LocalEncoderScratch,
        cache: &mut LocalEncoderBwdCache,
        patch_reps_out: &mut GpuVec,
    ) -> Result<(), ResidencyError> {
        let n_bytes = bytes.len();
        let n_patches = boundaries.len().saturating_sub(1);
        let byte_dim = self.config.byte_dim;
        let patch_dim = self.config.patch_dim;
        debug_assert!(n_bytes <= cache.cap_n_bytes);
        debug_assert_eq!(patch_reps_out.len(), n_patches * patch_dim);

        // Stage 1: byte embed + n-gram augmentation (host).
        let mut byte_embed_table = vec![0.0f32; 256 * byte_dim];
        self.byte_embed_dev.copy_to_host(&mut byte_embed_table)?;
        let augmented = self.ngram.embed_bytes(bytes, &byte_embed_table, byte_dim);
        cache.augmented_input_host[..n_bytes * byte_dim]
            .copy_from_slice(&augmented[..n_bytes * byte_dim]);
        cache.byte_ids[..n_bytes].copy_from_slice(bytes);

        // Stage 2: byte transformer with per-byte forward_for_backward.
        let mut hidden_dev = GpuVec::try_hip(byte_dim)?;
        let x0_dev = GpuVec::try_hip(byte_dim)?;
        upload_byte_reps(&augmented, n_bytes, byte_dim, &mut scratch.byte_reps)?;
        let mut layer_patch: Option<GpuVec> = None;

        for (li, (block, cross)) in self.byte_layers.iter()
            .zip(self.cross_attns.iter()).enumerate() {
            let window = self.byte_windows[li];
            for t in 0..n_bytes {
                copy_byte_rep_to_hidden(
                    &scratch.byte_reps, t, byte_dim, &mut hidden_dev,
                )?;
                batch.note_dispatch()?;

                block.forward_for_backward(
                    batch,
                    &mut hidden_dev,
                    &x0_dev,
                    &mut self.byte_kv_cache,
                    t,
                    window,
                    &self.rope,
                    &mut scratch.attn_scratch,
                    &mut scratch.mlp_scratch,
                    &mut cache.block_scratches[li][t],
                )?;

                copy_hidden_to_byte_rep(
                    &hidden_dev, t, byte_dim, &mut scratch.byte_reps,
                )?;
                batch.note_dispatch()?;
            }

            // Snapshot this layer's byte_reps to the host cache so
            // backward can stage the upstream gradient against the
            // matching forward state.
            let layer_out = &mut cache.layer_outputs_host[li][..n_bytes * byte_dim];
            scratch.byte_reps.copy_to_host(layer_out);

            // Patch-side residual stream, as in `forward`.
            if li == 0 {
                cross.forward_encoder_for_backward(
                    batch,
                    &scratch.byte_reps,
                    boundaries,
                    &mut scratch.cross_scratch,
                    &mut cache.cross_caches[li],
                    patch_reps_out,
                )?;
            } else {
                if layer_patch.is_none() {
                    layer_patch = Some(GpuVec::try_hip(patch_reps_out.len())?);
                }
                let layer_patch = layer_patch.as_mut().expect("allocated above");
                cross.forward_encoder_for_backward(
                    batch,
                    &scratch.byte_reps,
                    boundaries,
                    &mut scratch.cross_scratch,
                    &mut cache.cross_caches[li],
                    layer_patch,
                )?;
                accumulate_pair(batch, layer_patch, patch_reps_out)?;
            }
        }
        Ok(())
    }

    /// Backward pass.
    ///
    /// `d_patch_reps`: upstream gradient on the encoder's output
    /// `[n_patches × patch_dim]`.
    ///
    /// Walks every layer's cross-attention backward (accumulating into
    /// `grads.cross_attn_grads[li]`), folds the result with the
    /// upstream byte-side gradient, then walks each transformer block
    /// backward in reverse byte order, accumulating per-layer attn /
    /// mlp grads. The byte-embed gradient (sparse, per-byte-id) is
    /// scattered into `grads.d_byte_embed` row-by-row.
    ///
    /// Note on shape contracts: per-layer cross-attn backward writes
    /// `+=` into the byte-side gradient buffer. Across layers we
    /// process the cross-attn back-prop first (using each layer's
    /// snapshotted `byte_reps`), accumulate into a single per-layer
    /// `d_byte_in` buffer, then the block backward extends that with
    /// the gradient flowing through the transformer block.
    pub fn backward(
        &mut self,
        batch: &HipBatch,
        bytes: &[u8],
        boundaries: &[usize],
        scratch: &mut LocalEncoderScratch,
        bwd_scratch: &mut LocalEncoderBackwardScratch,
        // `&mut` (not `&`) because the per-byte block backward path —
        // FIXME(blt-bwd-bug-1) fix — drives off
        // `cache.block_scratches[li][t]`, the same `&mut` cache slot the
        // matched forward populated. Decoder uses the same shape.
        cache: &mut LocalEncoderBwdCache,
        d_patch_reps: &GpuVec,
        d_seed_byte_reps_extra: Option<&GpuVec>,
        grads: &mut LocalEncoderGrads,
    ) -> Result<(), ResidencyError> {
        let n_bytes = bytes.len();
        let n_patches = boundaries.len().saturating_sub(1);
        let byte_dim = self.config.byte_dim;
        let patch_dim = self.config.patch_dim;

        debug_assert_eq!(d_patch_reps.len(), n_patches * patch_dim);

        // Per-layer running gradient w.r.t. byte_reps at this layer's
        // input. Initialised to zero each time.
        let zero_byte_reps = vec![0.0f32; n_bytes * byte_dim];

        // Walk layers in reverse so the gradient flowing into each
        // layer's input becomes the upstream for the next-shallower
        // layer.
        let n_layers = self.byte_layers.len();
        let mut d_layer_input = GpuVec::try_hip(n_bytes * byte_dim)?;
        // The patch side is a residual stream (P = Σ_l CA_l(H_l)), so
        // every layer's cross-attn sees the same upstream d_patch_reps,
        // and its byte-side gradient adds onto that layer's block-output
        // gradient.
        // Gradient on the current layer's block *output*, carried across
        // the reverse layer walk. The deepest layer starts from the
        // optional decoder→encoder seed; every shallower layer inherits
        // the `d/d(block-input)` the layer above left here; each layer
        // then adds its own cross-attn's byte-side gradient.
        //
        // bug-4 fix: this buffer used to be re-zeroed at the top of every
        // iteration (and the real carry written into a `d_byte_carry` field
        // nothing ever read), so for l_E ≥ 2 each non-deepest layer received
        // a zero upstream and contributed no gradient at all — attn, mlp,
        // AND the layer-0 byte-embed scatter. Latent today (every shipping
        // config runs a 1-layer encoder) but a correctness landmine the
        // instant the encoder goes multi-layer.
        let mut d_layer_input_host = vec![0.0f32; n_bytes * byte_dim];
        let mut d_cross_host = vec![0.0f32; n_bytes * byte_dim];
        for li in (0..n_layers).rev() {
            let last_layer = li == n_layers - 1;
            if last_layer {
                // Nothing carried from above the deepest layer; the
                // decoder→encoder seed lands on its byte output.
                match d_seed_byte_reps_extra {
                    Some(d_seed) => d_seed.copy_to_host(&mut d_layer_input_host),
                    None => d_layer_input_host.fill(0.0),
                }
            }
            d_layer_input.copy_from(&zero_byte_reps);
            cross_attn_encoder_backward(
                batch,
                &self.cross_attns[li],
                /* byte_reps */ &scratch.byte_reps, // unused: cache holds the values
                boundaries,
                &cache.cross_caches[li],
                d_patch_reps,
                &mut grads.cross_attn_grads[li],
                &mut d_layer_input,
                &mut scratch.cross_scratch,
            )?;
            d_layer_input.copy_to_host(&mut d_cross_host);
            for (acc, g) in d_layer_input_host.iter_mut().zip(&d_cross_host) {
                *acc += g;
            }
            // `d_layer_input_host` now holds the full upstream gradient on
            // this layer's block output. The per-byte block backward
            // below reads it as `dy` and overwrites it in place with `dx`.

            // ── bug-A fix: cross-step KV gradient accumulation. ──
            //
            // Set up the per-layer kv_acc: zero its host buffers, populate
            // per-position X[s] and K_proj[s] from the saved per-byte
            // block scratches.  Then iterate REVERSE byte order calling
            // `block.backward_full_sequence_step` (which routes attention
            // through `AttentionResident::backward_full_sequence_step` —
            // accumulates d_K[s] / d_V[s] for ALL s ≤ t).  Finally call
            // `AttentionResident::finalize_kv_grads` to overwrite this
            // layer's `attn_grads.dweight_k / dweight_v / dbias_k / dbias_v`
            // with Σ_s d_K_proj[s] · X[s]^T  /  Σ_s d_V[s] · X[s]^T.
            //
            // The *per-step* dW_q (and dW_o for o_proj) accumulate via
            // their existing per-step path — `LinearResident::backward`
            // overwrites — so we *temporary* per-byte attn/mlp grads and
            // accumulate via op_tensor Add into the layer accumulator,
            // exactly mirroring `LocalDecoder::backward`'s bug-2 fix.
            // (Cross-step bug-A and clobber-on-write bug-2 are
            // independent — fixing one doesn't fix the other.)
            let kv_acc = &mut bwd_scratch.kv_accs[li];
            kv_acc.zero_resident(batch)?;
            // X[s] = attn_normed[s] for each byte position; K_proj[s] from
            // the saved block scratch.
            for s in 0..n_bytes {
                let bs = &cache.block_scratches[li][s];
                let mut x_host = vec![0.0f32; byte_dim];
                bs.attn_normed.copy_to_host(&mut x_host);
                kv_acc.store_x_at(s, &x_host);
                let attn = &self.byte_layers[li].attn;
                let kv_dim = attn.kv_dim;
                let mut k_proj_host = vec![0.0f32; kv_dim];
                bs.saved_k_proj.copy_to_host(&mut k_proj_host);
                bwd_scratch.k_proj_per_position_host
                    [s * kv_dim..(s + 1) * kv_dim]
                    .copy_from_slice(&k_proj_host);
            }

            // Per-byte temp grad bundles — accumulated into layer total
            // (mirrors decoder bug-2 fix; LinearResident::backward
            // overwrites so we add manually).
            let attn_kv_dim = self.byte_layers[li].attn.kv_dim;
            let mlp_dim_l = self.byte_layers[li].mlp.mlp_dim();
            let mut tmp_attn_grads = AttentionResidentGrads::new(byte_dim, attn_kv_dim)?;
            let mut tmp_mlp_grads = SwigluResidentGrads::new(byte_dim, mlp_dim_l)?;

            for t in (0..n_bytes).rev() {
                bwd_scratch.dy_per_byte.copy_from(
                    &d_layer_input_host[t * byte_dim..(t + 1) * byte_dim],
                );

                self.byte_layers[li].backward_full_sequence_step(
                    batch,
                    &mut bwd_scratch.dy_per_byte,
                    &mut self.byte_kv_cache,
                    t,
                    &self.rope,
                    &mut scratch.attn_scratch,
                    &mut bwd_scratch.attn_bwd,
                    &mut scratch.mlp_scratch,
                    &mut bwd_scratch.mlp_bwd,
                    &mut cache.block_scratches[li][t],
                    &mut tmp_attn_grads,
                    &mut tmp_mlp_grads,
                    &mut bwd_scratch.kv_accs[li],
                )?;

                // Accumulate per-byte dW_q / dW_o / db_q / db_o (from
                // attn) and full SwiGLU grads into the layer total.
                accumulate_attn_qo_grads(
                    batch, &tmp_attn_grads, &mut grads.attn_grads[li],
                )?;
                accumulate_mlp_grads(
                    batch, &tmp_mlp_grads, &mut grads.mlp_grads[li],
                )?;

                // After backward, dy_per_byte holds dx for this byte.
                let mut dx_host = vec![0.0f32; byte_dim];
                bwd_scratch.dy_per_byte.copy_to_host(&mut dx_host);
                d_layer_input_host[t * byte_dim..(t + 1) * byte_dim]
                    .copy_from_slice(&dx_host);
            }

            // Finalize cross-step dW_k / dW_v / db_k / db_v for this layer.
            self.byte_layers[li].attn.finalize_kv_grads(
                batch,
                &bwd_scratch.kv_accs[li],
                &self.rope,
                &bwd_scratch.k_proj_per_position_host
                    [..n_bytes * attn_kv_dim],
                &mut grads.attn_grads[li],
            )?;
            // `d_layer_input_host` now holds d/d(this layer's input) =
            // d/d(layer li-1's block output). It carries unchanged into the
            // next (shallower) iteration as that layer's block-output
            // gradient — no re-zero, no dead `d_byte_carry` hand-off
            // (bug-4 fix). At layer 0 it is the byte-embed gradient.
            if li == 0 {
                // Scatter into d_byte_embed by byte id.
                //
                // bug-3 (fixed): forward `embed_bytes` (in
                // `modgrad-codec/src/ngram_hash.rs`) computes
                // `augmented[t] = (byte_embed[id] + Σ_n ngram_n[hash])
                // * (1 / (n_tables + 1))`. The `* norm` factor means
                // ∂augmented/∂byte_embed = norm, so the scattered
                // byte-embed gradient carries the same factor.
                let n_tables = self.ngram.tables.len();
                let ngram_norm = 1.0_f32 / (n_tables + 1) as f32;
                scatter_byte_embed_grad(
                    &d_layer_input_host, &cache.byte_ids[..n_bytes],
                    n_bytes, byte_dim, ngram_norm,
                    &mut grads.d_byte_embed,
                )?;
                // Same layer-0 input gradient also flows into the n-gram
                // hash tables (the other summand of the augmented embedding).
                // The `* norm` factor is applied inside `accumulate_table_grads`.
                scatter_ngram_table_grad(
                    &self.ngram, &d_layer_input_host, &cache.byte_ids[..n_bytes],
                    n_bytes, byte_dim, &mut grads.d_ngram_tables,
                )?;
            }
        }
        Ok(())
    }
}

/// Per-call backward scratch for [`LocalEncoder::backward`]. Holds the
/// transient per-byte gradient buffers, one block-scratch replay slot
/// (used in the activation-checkpointing path), and the shared
/// attention / MLP backward scratches.
pub struct LocalEncoderBackwardScratch {
    /// `[byte_dim]` — per-byte rolling gradient (in-and-out of block.backward).
    pub dy_per_byte: GpuVec,
    /// `[byte_dim]` — per-byte dx output of `backward_full_sequence_step`.
    pub dx_per_byte: GpuVec,
    /// Vestigial replay slot. The per-byte block backward no longer uses
    /// recompute mode — it restores the full saved activations from
    /// `cache.block_scratches[li][t]` (the bug-1 fix, commit `dd63d4d`),
    /// so this buffer is never read. Kept only to avoid churning the
    /// scratch ctor; safe to delete once the gradcheck note at
    /// `tests/gradcheck.rs:40` is updated.
    pub block_scratch_replay: TransformerBlockScratch,
    pub attn_bwd: AttentionBackwardScratch,
    pub mlp_bwd: SwigluBackwardScratch,
    /// Per-layer cross-step KV gradient accumulator. Holds the host-side
    /// d_K[s] / d_V[s] sums plus per-position X[s]. One per encoder
    /// transformer layer; sized at `max_seq_len`. Zeroed once per layer
    /// at the start of that layer's reverse-iteration backward loop.
    /// See [`KvGradAccumulator`] for the algorithm.
    pub kv_accs: Vec<KvGradAccumulator>,
    /// Per-layer host buffer of K_proj[s] for s in 0..n_bytes; passed to
    /// `AttentionResident::finalize_kv_grads`. Filled per-layer per-call
    /// by D2H'ing each (li, t)'s `block_scratch.saved_k_proj`. Sized
    /// `[max_seq × kv_dim]`.
    pub k_proj_per_position_host: Vec<f32>,
}

impl LocalEncoderBackwardScratch {
    pub fn new(config: &LocalEncoderConfig) -> Result<Self, ResidencyError> {
        let byte_dim = config.byte_dim;
        let n_heads = config.n_heads.max(1);
        let head_dim = config.head_dim.max(1);
        let kv_dim = n_heads * head_dim;
        let mlp_dim = config.mlp_dim;
        let max_seq = config.max_seq_len;
        let mut kv_accs = Vec::with_capacity(config.n_layers);
        for _ in 0..config.n_layers {
            kv_accs.push(KvGradAccumulator::new(
                max_seq, n_heads, head_dim, byte_dim,
            )?);
        }
        Ok(Self {
            dy_per_byte: GpuVec::try_hip(byte_dim)?,
            dx_per_byte: GpuVec::try_hip(byte_dim)?,
            block_scratch_replay: TransformerBlockScratch::with_dims(
                byte_dim, kv_dim, mlp_dim, n_heads * max_seq,
            )?,
            attn_bwd: AttentionBackwardScratch::new(n_heads, head_dim, kv_dim, max_seq)?,
            mlp_bwd: SwigluBackwardScratch::new(byte_dim, mlp_dim)?,
            kv_accs,
            k_proj_per_position_host: vec![0.0f32; max_seq * kv_dim],
        })
    }
}

/// Scatter `d_input[t, :] * scale` into `d_byte_embed[byte_ids[t], :]`
/// for each byte position `t`. Multiple positions sharing the same byte
/// id sum into the same row.
///
/// The `scale` mirrors the forward-time `(1 / (n_tables + 1))`
/// multiplier in `NgramHashEmbeddings::embed_bytes` — without it the
/// scatter over-shoots by a factor of `n_tables + 1`.
fn scatter_byte_embed_grad(
    d_input_host: &[f32],
    byte_ids: &[u8],
    n_bytes: usize,
    byte_dim: usize,
    scale: f32,
    d_byte_embed: &mut GpuVec,
) -> Result<(), ResidencyError> {
    let mut d_embed_host = vec![0.0f32; 256 * byte_dim];
    d_byte_embed.copy_to_host(&mut d_embed_host);
    for t in 0..n_bytes {
        let id = byte_ids[t] as usize;
        let src = &d_input_host[t * byte_dim..(t + 1) * byte_dim];
        let dst = &mut d_embed_host[id * byte_dim..(id + 1) * byte_dim];
        for i in 0..byte_dim {
            dst[i] += src[i] * scale;
        }
    }
    d_byte_embed.copy_from(&d_embed_host);
    Ok(())
}

/// Scatter the layer-0 input gradient into the n-gram hash-table grad
/// slab `d_ngram_tables` (`[n_params]` flat, table-major — matching
/// [`NgramHashEmbeddings::flat_tables`]). For each byte position the
/// upstream `d_input_host[t]` is added (× `1/(n_tables+1)`, applied
/// inside [`NgramHashEmbeddings::accumulate_table_grads`]) into every
/// hash row that position hit.
///
/// Host round-trip (download → accumulate → upload-add), mirroring
/// [`scatter_byte_embed_grad`]; the augmentation hashing is host code, so
/// there is no resident path to scatter into directly.
fn scatter_ngram_table_grad(
    ngram: &NgramHashEmbeddings,
    d_input_host: &[f32],
    byte_ids: &[u8],
    n_bytes: usize,
    byte_dim: usize,
    d_ngram_tables: &mut GpuVec,
) -> Result<(), ResidencyError> {
    // Accumulate this call's contribution into a host table-grad bundle.
    let mut table_grads: Vec<Vec<f32>> =
        ngram.tables.iter().map(|t| vec![0.0f32; t.len()]).collect();
    for t in 0..n_bytes {
        let d_emb = &d_input_host[t * byte_dim..(t + 1) * byte_dim];
        ngram.accumulate_table_grads(d_emb, byte_ids, t, &mut table_grads);
    }
    // Flatten (table-major) and add into the device grad slab.
    let mut flat = Vec::with_capacity(ngram.n_params());
    for g in &table_grads {
        flat.extend_from_slice(g);
    }
    debug_assert_eq!(flat.len(), d_ngram_tables.len());
    let mut cur = vec![0.0f32; d_ngram_tables.len()];
    d_ngram_tables.copy_to_host(&mut cur);
    for i in 0..cur.len() {
        cur[i] += flat[i];
    }
    d_ngram_tables.copy_from(&cur);
    Ok(())
}

/// Zero a `GpuVec::Hip` slab. Uses a host upload until a resident
/// memset op is exposed.
fn zero_gpuvec(g: &mut GpuVec) -> Result<(), ResidencyError> {
    let n = g.len();
    let zeros = vec![0.0f32; n];
    g.copy_from(&zeros);
    Ok(())
}

/// `acc += src` for the per-step Q + O grads only — dW_k / dW_v / db_k /
/// db_v are written by `AttentionResident::finalize_kv_grads` in one
/// shot from the cross-step accumulator. (Adding the per-step Q/O,
/// then having finalize *overwrite* K/V rather than accumulate, is what
/// keeps bug-A's fix from double-counting.)
fn accumulate_attn_qo_grads(
    batch: &HipBatch,
    src: &AttentionResidentGrads,
    acc: &mut AttentionResidentGrads,
) -> Result<(), ResidencyError> {
    accumulate_pair(batch, &src.dweight_q, &mut acc.dweight_q)?;
    accumulate_pair(batch, &src.dbias_q,   &mut acc.dbias_q)?;
    accumulate_pair(batch, &src.dweight_o, &mut acc.dweight_o)?;
    accumulate_pair(batch, &src.dbias_o,   &mut acc.dbias_o)?;
    Ok(())
}

/// `acc += src` for every dweight/dbias buffer in `SwigluResidentGrads`.
fn accumulate_mlp_grads(
    batch: &HipBatch,
    src: &SwigluResidentGrads,
    acc: &mut SwigluResidentGrads,
) -> Result<(), ResidencyError> {
    accumulate_pair(batch, &src.dweight_gate, &mut acc.dweight_gate)?;
    accumulate_pair(batch, &src.dbias_gate,   &mut acc.dbias_gate)?;
    accumulate_pair(batch, &src.dweight_up,   &mut acc.dweight_up)?;
    accumulate_pair(batch, &src.dbias_up,     &mut acc.dbias_up)?;
    accumulate_pair(batch, &src.dweight_down, &mut acc.dweight_down)?;
    accumulate_pair(batch, &src.dbias_down,   &mut acc.dbias_down)?;
    Ok(())
}

/// `acc += src` over the full length of `acc` (= `src.len()`).
fn accumulate_pair(
    batch: &HipBatch,
    src: &GpuVec,
    acc: &mut GpuVec,
) -> Result<(), ResidencyError> {
    use modgrad_device::backend::op::BinaryOpKind;
    use modgrad_device::backend::ops::op_tensor_resident;
    let n = acc.len();
    debug_assert_eq!(n, src.len());
    let acc_buf = match acc {
        GpuVec::Hip(b) => b,
        other => return Err(ResidencyError::WrongVariant {
            expected: "Hip", got: other.variant_name(),
        }),
    };
    let src_buf = match src {
        GpuVec::Hip(b) => b,
        other => return Err(ResidencyError::WrongVariant {
            expected: "Hip", got: other.variant_name(),
        }),
    };
    unsafe {
        op_tensor_resident(
            acc_buf.device_ptr() as *const f32,
            src_buf.device_ptr() as *const f32,
            acc_buf.device_ptr() as *mut f32,
            n,
            1.0, 1.0, 0.0, BinaryOpKind::Add,
        )?;
    }
    batch.note_dispatch()?;
    Ok(())
}

/// D2D copy `hidden_dev[..byte_dim]` → `byte_reps[t * byte_dim..]`.
fn copy_hidden_to_byte_rep(
    hidden_dev: &GpuVec,
    t: usize,
    byte_dim: usize,
    byte_reps: &mut GpuVec,
) -> Result<(), ResidencyError> {
    use modgrad_device::backend::rocm::ffi;
    let src = match hidden_dev {
        GpuVec::Hip(b) => b,
        other => return Err(ResidencyError::WrongVariant {
            expected: "Hip", got: other.variant_name(),
        }),
    };
    let dst = match byte_reps {
        GpuVec::Hip(b) => b,
        other => return Err(ResidencyError::WrongVariant {
            expected: "Hip", got: other.variant_name(),
        }),
    };
    let off_bytes = t * byte_dim * 4;
    let n_bytes = byte_dim * 4;
    const HIP_D2D: std::os::raw::c_int = 3;
    let err = unsafe {
        ffi::hipMemcpy(
            (dst.device_ptr() as *mut u8).add(off_bytes) as *mut std::os::raw::c_void,
            src.device_ptr() as *const std::os::raw::c_void,
            n_bytes,
            HIP_D2D,
        )
    };
    if err != 0 {
        return Err(ResidencyError::Backend(
            modgrad_device::backend::BackendError::Runtime(format!(
                "hidden → byte_rep D2D: {}", ffi::hip_err_str(err),
            )),
        ));
    }
    Ok(())
}

// ─── Tests ──────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    /// Smoke test for the local encoder backward path. Builds a tiny
    /// encoder, drives `forward_for_backward` then `backward`, and
    /// asserts the gradient buffers are finite and non-zero.
    ///
    /// Skipped without a real HIP device — the `try_hip` allocator
    /// returns Err which the test treats as "no device, skip".
    #[test]
    fn local_encoder_backward_smoke() {
        if std::env::var("MODGRAD_SKIP_HIP_TESTS").is_ok() { return; }

        const BYTE_DIM: usize = 8;
        const PATCH_DIM: usize = 8;
        const N_HEADS: usize = 2;
        const HEAD_DIM: usize = 4;
        const MLP_DIM: usize = 16;
        const N_BYTES: usize = 8;
        const N_PATCHES: usize = 2;
        const MAX_SEQ: usize = 16;

        let cfg = LocalEncoderConfig {
            n_layers: 1,
            byte_dim: BYTE_DIM,
            patch_dim: PATCH_DIM,
            n_heads: N_HEADS,
            head_dim: HEAD_DIM,
            mlp_dim: MLP_DIM,
            norm_eps: 1e-5,
            rope_base: 10000.0,
            max_seq_len: MAX_SEQ,
            ngram_min_n: 3,
            ngram_max_n: 4,
            ngram_vocab_per_n: 16,
            window_pattern: WindowPattern::Full,
        };

        let mut encoder = match LocalEncoder::new(cfg.clone()) {
            Ok(e) => e, Err(_) => return,
        };
        let mut scratch = match LocalEncoderScratch::new(&cfg) {
            Ok(s) => s, Err(_) => return,
        };
        let mut bwd_scratch = match LocalEncoderBackwardScratch::new(&cfg) {
            Ok(s) => s, Err(_) => return,
        };
        let mut cache = match LocalEncoderBwdCache::new(&encoder, N_PATCHES) {
            Ok(c) => c, Err(_) => return,
        };
        let mut grads = match LocalEncoderGrads::zeros_for(&encoder) {
            Ok(g) => g, Err(_) => return,
        };

        let batch = HipBatch::new();
        let _ = grads.zero_resident(&batch);

        let bytes: Vec<u8> = (0..N_BYTES as u8).collect();
        let boundaries = vec![0, 4, N_BYTES];
        let mut patch_reps_out = match GpuVec::try_hip(N_PATCHES * PATCH_DIM) {
            Ok(v) => v, Err(_) => return,
        };

        encoder.byte_kv_cache.reset();
        encoder.forward_for_backward(
            &batch, &bytes, &boundaries, &mut scratch, &mut cache, &mut patch_reps_out,
        ).expect("forward_for_backward");

        // Synthetic upstream gradient.
        let d_patch_host: Vec<f32> = (0..N_PATCHES * PATCH_DIM)
            .map(|i| ((i as f32) * 0.01) - 0.05).collect();
        let mut d_patch_reps = match GpuVec::try_hip(N_PATCHES * PATCH_DIM) {
            Ok(v) => v, Err(_) => return,
        };
        d_patch_reps.copy_from(&d_patch_host);

        encoder.backward(
            &batch, &bytes, &boundaries, &mut scratch, &mut bwd_scratch,
            &mut cache, &d_patch_reps, None, &mut grads,
        ).expect("encoder backward");
        batch.flush().expect("flush");

        // Spot-check finiteness on the cross-attn weight grads + byte
        // embed grad. Non-zero on at least one of them is enough — the
        // exact magnitude is the integration-test territory.
        let inner = N_HEADS * HEAD_DIM;
        let mut dwq = vec![0.0f32; inner * BYTE_DIM];
        grads.cross_attn_grads[0].dweight_q.copy_to_host(&mut dwq);
        let mut sumsq = 0.0f32;
        for &v in &dwq {
            assert!(v.is_finite(), "cross-attn dweight_q non-finite");
            sumsq += v * v;
        }
        assert!(sumsq > 0.0, "cross-attn dweight_q should be non-zero");

        let mut d_embed = vec![0.0f32; 256 * BYTE_DIM];
        grads.d_byte_embed.copy_to_host(&mut d_embed);
        for &v in &d_embed { assert!(v.is_finite(), "d_byte_embed non-finite"); }
    }

    #[test]
    fn encoder_seed_byte_gradient_flows() {
        if std::env::var("MODGRAD_SKIP_HIP_TESTS").is_ok() { return; }

        const BYTE_DIM: usize = 8;
        const PATCH_DIM: usize = 8;
        const N_HEADS: usize = 2;
        const HEAD_DIM: usize = 4;
        const MLP_DIM: usize = 16;
        const N_BYTES: usize = 8;
        const N_PATCHES: usize = 2;
        const MAX_SEQ: usize = 16;

        let cfg = LocalEncoderConfig {
            n_layers: 1,
            byte_dim: BYTE_DIM,
            patch_dim: PATCH_DIM,
            n_heads: N_HEADS,
            head_dim: HEAD_DIM,
            mlp_dim: MLP_DIM,
            norm_eps: 1e-5,
            rope_base: 10000.0,
            max_seq_len: MAX_SEQ,
            ngram_min_n: 3,
            ngram_max_n: 4,
            ngram_vocab_per_n: 16,
            window_pattern: WindowPattern::Full,
        };

        let mut encoder = match LocalEncoder::new(cfg.clone()) {
            Ok(e) => e, Err(_) => return,
        };
        let mut scratch = match LocalEncoderScratch::new(&cfg) {
            Ok(s) => s, Err(_) => return,
        };
        let mut bwd_scratch = match LocalEncoderBackwardScratch::new(&cfg) {
            Ok(s) => s, Err(_) => return,
        };
        let mut cache = match LocalEncoderBwdCache::new(&encoder, N_PATCHES) {
            Ok(c) => c, Err(_) => return,
        };
        let mut grads = match LocalEncoderGrads::zeros_for(&encoder) {
            Ok(g) => g, Err(_) => return,
        };

        let batch = HipBatch::new();
        let _ = grads.zero_resident(&batch);

        let bytes: Vec<u8> = (0..N_BYTES as u8).collect();
        let boundaries = vec![0, 4, N_BYTES];
        let mut patch_reps_out = match GpuVec::try_hip(N_PATCHES * PATCH_DIM) {
            Ok(v) => v, Err(_) => return,
        };

        encoder.byte_kv_cache.reset();
        encoder.forward_for_backward(
            &batch, &bytes, &boundaries, &mut scratch, &mut cache, &mut patch_reps_out,
        ).expect("forward_for_backward");

        // Path #1 gradient (d_patch_reps): all zeros — no gradient via cross-attn.
        let d_patch_host = vec![0.0f32; N_PATCHES * PATCH_DIM];
        let mut d_patch_reps = match GpuVec::try_hip(N_PATCHES * PATCH_DIM) {
            Ok(v) => v, Err(_) => return,
        };
        d_patch_reps.copy_from(&d_patch_host);

        // Path #2 gradient (d_seed_byte_reps_extra): non-zero everywhere.
        let d_seed_host: Vec<f32> = (0..N_BYTES * BYTE_DIM)
            .map(|i| 0.01 + (i as f32) * 0.003).collect();
        let mut d_seed = match GpuVec::try_hip(N_BYTES * BYTE_DIM) {
            Ok(v) => v, Err(_) => return,
        };
        d_seed.copy_from(&d_seed_host);

        encoder.backward(
            &batch, &bytes, &boundaries, &mut scratch, &mut bwd_scratch,
            &mut cache, &d_patch_reps, Some(&d_seed), &mut grads,
        ).expect("encoder backward with seed extra");
        batch.flush().expect("flush");

        // The byte-embed grad can ONLY be non-zero if gradient propagated
        // all the way through the block stack, which requires the seed
        // path to be honoured.
        let mut d_embed = vec![0.0f32; 256 * BYTE_DIM];
        grads.d_byte_embed.copy_to_host(&mut d_embed);
        let mut sumsq = 0.0f32;
        for &v in &d_embed {
            assert!(v.is_finite(), "d_byte_embed non-finite");
            sumsq += v * v;
        }
        assert!(sumsq > 0.0,
            "d_byte_embed must be non-zero — seed-path gradient was dropped");
    }
}
