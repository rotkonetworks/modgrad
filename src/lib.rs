//! modgrad — real-time recurrent brains, persistent memory, and autograd in Rust
//! for robotics, embodied agents, and real-time bots.
//!
//! # Quick start (20–60 Hz `Ctm<CmmMemory>` + `FeltEpisodicMemory`)
//! ```no_run
//! use std::num::NonZeroU32;
//! use modgrad::prelude::*;
//! use modgrad::compute::neuron::SimpleRng;
//!
//! let mut store = ParamStore::new();
//! let mut rng = SimpleRng::new(0);
//! let cfg = CtmCoreConfig { d_in: 16, d: 96, m_s: 6, nlm_hidden: 8, n_sync: 96, out_dims: 4, syn_depth: 4 };
//! let mem = CmmConfig { m_l: 6, blocks: 1, heads: 4, residual: Residual::Gated, cadence: NonZeroU32::new(2).unwrap(), ..Default::default() };
//! let brain = CmmCtm::<CmmMemory>::build_with("bot", cfg, CoreOptions::cmm_v4(4), &mem, &mut store, &mut rng);
//! init_log_spaced_decay(&mut store, 0.35, 4.5);
//!
//! let mut ea = Eager;
//! let params = store.lift(&mut ea);
//! let mut state = brain.init(&mut ea, &params, 1, &Reset::Learned);
//! let obs = CmmCtm::<CmmMemory>::input(&mut ea, &[0.0f32; 16], 1, 16);
//! let action_logits = brain.step(&mut ea, &params, &mut state, &obs, 1);
//! let _ = action_logits;
//! ```
//!
//! Run the self-contained CPU robotics/bot demo and latency benchmark:
//! ```bash
//! cargo run -p bot_controller --release
//! ```
//!
//! # Two layers
//!   - **SDK crates**: generic ML infrastructure (CTM/CMM, autograd tape,
//!     episodic memory, optimizers, backends) you compose freely.
//!   - **Runtimes**: optional compositions built on the SDK (`isis`, WASM).
//!
//! # Platform
//! Everything builds on pure CPU by default with zero GPU toolkits.
//! GPU backends are opt-in (`--features cuda` or `--features rocm`).

// ─── SDK re-exports ────────────────────────────────────────

// Core
pub use modgrad_traits as traits;
pub use modgrad_autograd as autograd;
pub use modgrad_compute as compute;
pub use modgrad_compute::neuron;

// CTM + CMM (the main architectures)
pub use modgrad_ctm as ctm;
pub use modgrad_ctm::cmm;
pub use modgrad_ctm::graph;
pub use modgrad_memory as memory;
pub use modgrad_transformer as transformer;

// Training + Inference
pub use modgrad_training::optim;
pub use modgrad_training::rl;
pub use modgrad_training::inference;
pub use modgrad_training::dream;
pub use modgrad_training::trainer;

// Data
pub use modgrad_data::tokenize;
pub use modgrad_data::tokens;
pub use modgrad_data::stream;
// Codec
pub use modgrad_codec::vqvae;
pub use modgrad_codec::audio_codec;
pub use modgrad_codec::retina;
pub use modgrad_codec::cifar;

// Device
pub use modgrad_device::device;

// Persistence
pub use modgrad_persist::persist;

// IO
pub use modgrad_io::backend;
pub use modgrad_io::telemetry;
#[cfg(not(target_arch = "wasm32"))]
pub use modgrad_io::obs;

// ─── Runtime detection + init ─────────────────────────────

/// Which compute backend `init()` turned on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Platform {
    /// CPU only — rayon parallelism + matrixmultiply SIMD GEMM.
    Cpu,
    /// AMD GPU via direct KFD. Currently only gfx1102 kernels shipped.
    AmdKfd,
    /// NVIDIA GPU via cudarc. Not yet wired; returned here for future use.
    NvidiaCuda,
}

/// Runtime config tweaks — arena size, CPU/GPU preference.
/// `Default` is "auto-detect GPU, 1 GiB VRAM arena".
#[derive(Debug, Clone)]
pub struct RuntimeConfig {
    /// Try to enable GPU if available. Fall back to CPU silently otherwise.
    pub prefer_gpu: bool,
    /// VRAM arena size in MiB. Activations allocated from this arena bypass
    /// PCIe during dispatch. Ignored on CPU-only platforms.
    pub vram_arena_mb: usize,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self { prefer_gpu: true, vram_arena_mb: 1024 }
    }
}

/// One-call runtime init. Detects /dev/kfd (AMD) and enables GPU automatically,
/// else CPU. Returns which platform was selected so callers can log it.
///
/// Call once at program start. Safe to skip if you don't care about GPU.
/// Equivalent to `init_with(RuntimeConfig::default())`.
pub fn init() -> Result<Platform, std::io::Error> {
    init_with(RuntimeConfig::default())
}

/// `init` with an explicit config. Use when you want a non-default arena
/// size or to force CPU. Backend selection is handled by modgrad-device's
/// registry (via detection + MODGRAD_BACKEND env var); `prefer_gpu` here
/// only controls the KFD VRAM arena sizing.
pub fn init_with(cfg: RuntimeConfig) -> Result<Platform, std::io::Error> {
    if cfg.prefer_gpu && std::path::Path::new("/dev/kfd").exists() {
        modgrad_device::kfd::accel::init_arena(cfg.vram_arena_mb);
        return Ok(Platform::AmdKfd);
    }
    // Fallback: CPU. Nothing to init.
    Ok(Platform::Cpu)
}

// ─── Prelude ──────────────────────────────────────────────

/// Re-exports the 90% of types a runtime builder wants. Use with
/// `use modgrad::prelude::*;` — one line instead of a dozen.
///
/// Keep this curated: only types that a model-builder / trainer actually
/// touches. Internals (device singletons, kernel dispatch primitives, etc.)
/// are deliberately NOT here; reach into the sub-crates for those.
pub mod prelude {
    // ─── Runtime setup ───
    pub use crate::{init, init_with, Platform, RuntimeConfig};

    // ─── Architectures ───
    pub use modgrad_ctm::cmm::{
        bc_multihead_loss, cmm_sigreg_loss, consolidate_reverse, extract_recall_vectors,
        init_log_spaced_decay, loop_stage1_loss, loop_stage2_loss, pack_multi_snapshots,
        pack_snapshots, per_row_ce, ppo_multihead_loss, q_exit_step, settle_penalty,
        snapshot_from_state, BlockState, CmmConfig, CmmMemory, CoreOptions, Ctm as CmmCtm,
        CtmCoreConfig, HeadSpec, LoopStage1Output, ParamStore, PpoStepMetrics, Recall, Reset,
        Residual, SalienceBuffer, Stage2GateConfig, TemporalJepa,
    };
    pub use modgrad_training::optim::ParamOptimizer;
    pub use modgrad_training::rl::{
        compute_gae, normalize_advantages, ppo_clip_coeff, sample_masked_categorical,
    };
    pub use modgrad_autograd::{Eager, Tape};
    pub use modgrad_ffn::{FfnConfig, FfnWeights, FfnBlock, FfnAdamW,
                          FfnGradients, FfnCache, ffn_train_step,
                          ffn_forward, ffn_backward, ffn_loss,
                          GateAct, FfnTrainOpts, DeadReinit, ActStats,
                          SparsityWindow, ffn_train_step_with};
    pub use modgrad_ctm::{CtmConfig, CtmWeights, Ctm,
                          CtmCache, CtmGradients, train_step, ctm_forward};
    pub use modgrad_ctm::{RegionalBrain, RegionalCache};

    // ─── Tensors and typed ops (device-dispatched) ───
    pub use modgrad_compute::tensor_device::{
        CpuTensor, VramTensor, DeviceElem,
        Matmul, LayerNorm, SwiGLU, AddInPlace, Numeric, matmul_checked,
    };

    // ─── Core traits ───
    pub use modgrad_traits::{ParamIter, Vjp};

    // ─── Optimizer state (device-agnostic, AMD/CUDA-portable) ───
    pub use modgrad_compute::optimizer_state::OptimizerState;
    pub use modgrad_compute::make_optimizer_state;

    // ─── Memory primitives ───
    pub use modgrad_memory::episodic::{EpisodicMemory, EpisodicConfig};
    pub use modgrad_memory::experience::{
        Affect, ExperienceSnapshot, ExperienceToken, FeltEpisodicMemory, KeepHeadsAndLatestFelt,
        TAG_NEGATIVE, TAG_POSITIVE,
    };

    // ─── Observability ───
    #[cfg(not(target_arch = "wasm32"))]
    pub use modgrad_io::obs::{ObsClient, ObsRow};
}
