//! Native Rust transformer forward pass.
//!
//! Replaces InferenceService (ONNX wrapper) with a composable pipeline
//! of TransformerBlocks, each implementing Filter. Design follows:
//!   - composable pure-function pipelines

pub mod arch;
pub mod dims;
pub mod config;
pub mod error;
pub mod norm;
pub mod rope;
pub mod attention;
pub mod attn_res;
pub mod kv_cache;
pub mod loop_ctrl;
pub mod lora;
pub mod quant;
pub mod short_conv;
pub mod value_embed;
pub mod attn_gate;
pub mod smear;
pub mod residual;
pub mod mlp;
pub mod block;
pub mod model;
pub mod weights;
pub mod builder;
pub mod tensor;
pub mod ops;
pub mod position;
pub mod optim;
pub mod offload;
pub mod train;
/// Sequence-batched CPU f32 forward + input-gradient backward over the host blocks.
pub mod seq;
pub mod overlay;
pub mod lens;
pub mod loss;
/// DiffusionBlocks noise-side primitives: EDM schedule + preconditioning +
/// equi-probability block partitioning. Model-agnostic; consumed by the
/// (forthcoming) block-wise denoising trainer.
pub mod diffusion;
/// AdaLN noise conditioning (conditional RMS norm) for DiffusionBlocks — fwd+bwd,
/// finite-difference gradchecked. The intrusive bit of converting a block.
pub mod adaln;
/// A self-contained conditioned residual block (AdaLN + MLP + residual), fwd+bwd
/// gradchecked — the denoiser block for the DiffusionBlocks convergence experiment.
pub mod dblock;
/// Minimal DiffusionBlocks denoiser + EDM denoising training step. Its smoke test
/// is the decisive convergence experiment: does block-wise denoising loss drop?
pub mod denoiser;
/// Dense gated cross-attention block (Flamingo GATED XATTN-DENSE: LayerNorms,
/// grouped-head cross-attention, tanh gates, relu² FFN), CPU f32 + safetensors loader.
pub mod dense_xattn;
/// General-purpose native in-layer episodic memory module (`EMEM1`: Perceiver
/// compressor + zero-gate-initialized gated cross-attention readers).
pub mod mem_xattn;

// Re-exports
pub use config::GptConfig;
pub use dims::*;
pub use error::TransformerError;
pub use builder::TransformerBuilder;
pub use ops::TransformerOps;
pub use attn_res::{attn_res_mix, l2_clip_vec, rms_norm_vec};
pub use loop_ctrl::loop_control;
pub use lora::{LoraAdapter, LoraBankSet, LoraCache};
pub use mem_xattn::{
    CompressorCache, CompressorGrads, EpisodicCompressor, EpisodicMemoryBank,
    GatedMemXAttn, GatedMemXAttnCache, GatedMemXAttnGrads, MemXAttnConfig,
};
pub use quant::QuantView;
pub use short_conv::causal_short_conv_step;
pub use lens::{DualRidgeMap, JldBasis, JldLayerBasis, JldSubspaceProjector, ProcrustesMap};

// ─── Resident path (--features rocm) ────────────────────────
//
// Device-resident wrappers over the host transformer types. Kept in
// separate modules so the host crate compiles on every host (no
// `rocm` link dependencies pulled in by default), and the resident
// path opts in by enabling the `rocm` feature.

#[cfg(feature = "rocm")]
pub mod kv_cache_resident;
#[cfg(feature = "rocm")]
pub mod resident;
#[cfg(feature = "rocm")]
pub mod resident_seq;
#[cfg(feature = "rocm")]
pub use kv_cache_resident::KvCacheResident;
#[cfg(feature = "rocm")]
pub use resident::{
    AttentionResident, GptModelResident, SwigluResident, TransformerBlockResident,
};
#[cfg(feature = "rocm")]
pub use resident_seq::{ResidentSeqEngine, SeqForwardCache};
