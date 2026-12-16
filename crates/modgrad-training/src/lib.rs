//! Training and inference infrastructure.
//!
//! Training: optimizer, scheduler, checkpointing, metrics, dream/sleep.
//! Inference: generate, speculative decoding, sampling.
//!
//! `optim` is pure math (serde only) and always compiles — including on wasm32.
//! Everything else needs the native-only surface (ctrlc SIGINT, fs/bincode
//! checkpointing, the compute/data/persist crates) and lives behind the default
//! `full` feature. Build with `default-features = false` to get just `optim`.

pub mod optim;
// HL-Gauss distributional value regression (Farebrother et al., ICML 2024): pure std, wasm-safe.
pub mod hl_gauss;
// Cross-entropy-method optimiser: pure std, wasm-safe, caller supplies RNG and evaluation.
pub mod cem;
// Weighted-MLE training (arXiv:2610.40564): no external deps, always built
// (gen_loop uses std threads; its sync mode needs none).
pub mod weighted_mle;
pub mod rl_weights;
pub mod mixture;
pub mod gen_loop;

#[cfg(feature = "full")]
pub mod trainer;
#[cfg(feature = "full")]
pub mod trainer_loop;
#[cfg(feature = "full")]
pub use trainer_loop::{TrainerLoop, TrainerConfig, StepReport, TrainerReport};
#[cfg(feature = "full")]
pub mod dream;
#[cfg(feature = "full")]
pub mod replay;
#[cfg(feature = "full")]
pub use replay::{mistake_states, prioritized_replay, ReplayStep, Trajectory};
#[cfg(feature = "full")]
pub mod inference;
#[cfg(feature = "full")]
pub mod checkpoint;
#[cfg(feature = "full")]
pub mod checkpoint_bundle;
#[cfg(feature = "full")]
pub use checkpoint_bundle::{CheckpointBundle, BasicMeta, CheckpointError, CURRENT_SCHEMA, save_training_checkpoint};
#[cfg(feature = "full")]
pub mod autoresearch;
#[cfg(feature = "full")]
pub use autoresearch::AutoresearchSummary;
#[cfg(feature = "full")]
pub mod outer_optimizer;
#[cfg(feature = "full")]
pub use outer_optimizer::{OuterOptimizer, NoOpOuter};
#[cfg(feature = "full")]
pub mod metrics;
#[cfg(feature = "full")]
pub mod grad_accum;
#[cfg(feature = "full")]
pub mod grad_ckpt;
#[cfg(feature = "full")]
pub mod ctc;
