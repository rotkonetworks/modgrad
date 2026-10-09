//! Sheaf-ADMM: a learned, unrolled convex optimizer for multi-agent coordination
//! on a cellular sheaf, ported into modgrad.
//!
//! An input is decomposed into overlapping local views (agents on a grid graph).
//! Each agent solves a small convex subproblem (closed-form x-update); a sheaf
//! diffusion enforces consensus between overlapping agents (unrolled-CG z-update);
//! a dual accumulator closes the ADMM loop. The K-iteration loop is the forward
//! pass. Restriction maps (the sheaf geometry) are learned, per-direction, and
//! LoRA-modulated per agent — which is what lets one trained model generalize to
//! larger grids (more agents, same weights).
//!
//! This crate currently implements the maze forward pass with numeric parity to
//! the JAX/Flax reference (see `tests/parity.rs`).

pub mod config;
pub mod forward;
// Hand-differentiated batched ADMM core (CPU reference for the GPU kernel);
// rayon-parallel, so native-only like `train`.
#[cfg(not(target_arch = "wasm32"))]
pub mod fused;
pub mod geometry;
// ROCm training path (fused ADMM core + device-resident encoder/decoder).
#[cfg(all(feature = "rocm", not(target_arch = "wasm32")))]
pub mod gpu;
pub mod maze;
pub mod multigrid;
pub mod ops;
pub mod traced;
// The training harness needs rayon + fs; the wasm build (modgrad-wasm) only
// consumes the forward/traced paths, so keep it native-only.
#[cfg(not(target_arch = "wasm32"))]
pub mod train;
pub mod weights;

pub use config::SheafConfig;
pub use forward::{ForwardOut, forward};
pub use multigrid::{LevelOps, VCycle};
pub use weights::{FlatTensor, SheafWeights};
