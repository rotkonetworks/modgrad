//! Memory primitives for CTM systems.
//!
//! - `hippocampus`: Content-addressable episodic memory (cosine retrieval, ring buffer)
//! - `replay`: Prioritized experience buffer (surprise-gated)
//! - `sleep`: Offline consolidation via least-squares (REM sleep analogue)

// Threading prelude shim: rayon on native, serial fallback on wasm32.
pub mod rayon_shim;

pub mod hippocampus;
pub mod episodic;
pub mod replay;
pub mod sleep;

// Family B: learned, differentiable, test-time-written memory (Gated DeltaNet).
// `gated_delta` is the autograd-tape reference (Phase 1); `gated_delta_device`
// is the `Tensor<D>` port with a hand-derived BPTT backward, on the same
// substrate as the CTM tick loop (Phase 2). See LEARNED_WRITE_DESIGN.md.
pub mod gated_delta;
pub mod gated_delta_device;
