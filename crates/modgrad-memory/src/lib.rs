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
//! - `ngram_hints`: exact n-gram → next-token counts (non-parametric), read
//!   as hints through the backbone's embedding with learned trust
//! - `chains`: ordered writes per key under a fixed budget (every write
//!   kept, read by time), with a pluggable drop decision at overflow
//!   (oldest, keep-heads, linear keep-score over per-entry features)
//! - `slot_index`: corpus-scale approximate n-gram index returning candidate
//!   rows (token, count) per position, and its causal streaming twin

// Threading prelude shim: rayon on native, serial fallback on wasm32.
pub mod rayon_shim;

pub mod episode;
pub mod entity;
pub mod topic;
pub mod episodic;
pub mod chains;
pub mod probe;

// Family B: learned, differentiable, test-time-written memory (Gated DeltaNet).
// `gated_delta` is the autograd-tape reference (Phase 1); `gated_delta_device`
// is the `Tensor<D>` port with a hand-derived BPTT backward, on the same
// substrate as the CTM tick loop (Phase 2). See LEARNED_WRITE_DESIGN.md.
pub mod gated_delta;
pub mod routed_slots;
pub mod gated_delta_device;

// Conditional memory (Engram): O(1) hashed n-gram lookup fused into a
// backbone layer; tables stay off the tape and update sparsely.
pub mod engram;

// N-gram hints: an exact count-based next-token store (not trained), read by
// a backbone through its own embedding with a learned per-bucket trust.
pub mod ngram_hints;

// Slot index: the corpus-scale n-gram row index (6/10/20-gram, two-choice
// buckets) and the causal stream index. Native only (rayon, std::arch).
#[cfg(not(target_arch = "wasm32"))]
pub mod slot_index;
