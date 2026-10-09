//! Memory primitives for CTM systems. One implementation per tier
//! (docs/design/memory-tiers.md):
//!
//! - `episodic`: long-lived episode store (one-shot write, evict by strength)
//! - `gated_delta`, `gated_delta_device`: fast weights (gated delta rule)

// Threading prelude shim: rayon on native, serial fallback on wasm32.
pub mod rayon_shim;

pub mod episodic;

// Family B: learned, differentiable, test-time-written memory (Gated DeltaNet).
// `gated_delta` is the autograd-tape reference (Phase 1); `gated_delta_device`
// is the `Tensor<D>` port with a hand-derived BPTT backward, on the same
// substrate as the CTM tick loop (Phase 2). See LEARNED_WRITE_DESIGN.md.
pub mod gated_delta;
pub mod gated_delta_device;
