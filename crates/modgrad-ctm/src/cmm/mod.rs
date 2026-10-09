//! Ops-generic CTM core with a pluggable working memory (CMM, Regan et al.,
//! arXiv 2610.07907). See `docs/AFFECT_AND_EPISODIC.md` §11.

pub mod ctm;
pub mod memory;
pub mod params;

pub use ctm::{Ctm, CtmCoreConfig};
pub use memory::{CmmConfig, CmmMemory, NoMemory, Reset, Residual, WorkingMemory};
pub use params::{Init, ParamStore, P};
