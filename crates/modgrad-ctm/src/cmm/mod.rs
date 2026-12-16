//! Ops-generic CTM core with a pluggable working memory (CMM, Regan et al.,
//! arXiv 2610.07907). See `docs/AFFECT_AND_EPISODIC.md` §11.

pub mod attn;
pub mod attn_res;
pub mod consolidation;
pub mod conv_ctm;
pub mod ctm;
pub mod delta;
pub mod graph;
pub mod lejepa;
pub mod memory;
pub mod params;

pub use attn::{AttnCtm, AttnCtmConfig};
pub use attn_res::{situ_glu, situ_glu_scalar, softcap, AttnRes, BlockAttnRes};
pub use consolidation::{consolidate_reverse, SalienceBuffer};
pub use conv_ctm::{ConvCtm, ConvCtmConfig};
pub use ctm::{init_log_spaced_decay, settle_penalty, BlockState, CoreOptions, Ctm, CtmCoreConfig, InitState, Nlm, Pairing};
pub use delta::{DeltaConfig, DeltaMemory, DeltaState};
pub use graph::{BlockKind, BlockSpec, Edge, EdgeKind, Graph, GraphError, GraphRun, GraphSpec, GraphState, Source};
pub use lejepa::{invariance, random_directions, sigreg, sigreg_sampled, EppsPulleyGrid, InvReduce, Projector, Views};
pub use memory::{CmmConfig, CmmMemory, CmmState, NoMemory, Reset, Residual, WorkingMemory};
pub use params::{Init, ParamStore, P};
