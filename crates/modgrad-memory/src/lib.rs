//! Memory primitives for CTM systems. One implementation per tier
//! (docs/design/memory-tiers.md):
//!
//! - `episode`: the episodic store (bound facets, sparse index, partial-cue
//!   recall). Replaces `episodic` once its consumers migrate.
//! - `entity`: who episodes are about, across contexts (names, aliases,
//!   linked episodes).
//! - `topic`: what episodes are about (content keys, inverted index).
//! - `episodic`: legacy slot store, still used by ctm organism/plural/dream
//! - `gated_delta`, `gated_delta_device`: fast weights (gated delta rule)
//! - `engram`: conditional memory, hashed n-gram tables read by a backbone
//!   layer (static, parametric; trained with the model)

// Threading prelude shim: rayon on native, serial fallback on wasm32.
pub mod rayon_shim;

pub mod episode;
pub mod entity;
pub mod topic;
pub mod episodic;

// Family B: learned, differentiable, test-time-written memory (Gated DeltaNet).
// `gated_delta` is the autograd-tape reference (Phase 1); `gated_delta_device`
// is the `Tensor<D>` port with a hand-derived BPTT backward, on the same
// substrate as the CTM tick loop (Phase 2). See LEARNED_WRITE_DESIGN.md.
pub mod gated_delta;
pub mod gated_delta_device;

// Conditional memory (Engram): O(1) hashed n-gram lookup fused into a
// backbone layer; tables stay off the tape and update sparsely.
pub mod engram;
