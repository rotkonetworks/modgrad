//! Ops-generic CTM core with a pluggable working memory (CMM, Regan et al.,
//! arXiv 2610.07907). See `docs/AFFECT_AND_EPISODIC.md` §11.

pub mod attn;
pub mod conv_ctm;
pub mod ctm;
pub mod graph;
pub mod memory;
pub mod params;

pub use attn::{AttnCtm, AttnCtmConfig};
pub use conv_ctm::{ConvCtm, ConvCtmConfig};
pub use ctm::{settle_penalty, BlockState, CoreOptions, Ctm, CtmCoreConfig, InitState, Nlm, Pairing};
pub use graph::{BlockKind, BlockSpec, Edge, EdgeKind, Graph, GraphError, GraphRun, GraphSpec, Source};
pub use memory::{CmmConfig, CmmMemory, NoMemory, Reset, Residual, WorkingMemory};
pub use params::{Init, ParamStore, P};
