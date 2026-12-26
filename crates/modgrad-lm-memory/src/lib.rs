//! Memory for a frozen LLM (docs/design/llm-memory.md): a persistent agent
//! that stores episodes (key facet + text + NoPE K/V), recalls them by cue,
//! and lets the frozen model read them through a swappable `ReadPath`.
//! Benchmarks and experiment harnesses live in `modgrad-lm-memory-bench`.

pub mod agent;
pub mod keys;
pub mod lm;
pub mod adapter;
pub mod neurons;
pub mod read;
pub mod rehearse;
pub mod distill;
pub mod mentions;
pub mod time;
pub mod topics;
pub mod supersede;
pub mod moments;
pub mod kv_read;
pub mod coref;
pub mod recall;
pub mod budget;
pub mod model;
pub mod plastic;
pub mod chat;
pub mod brain;
pub mod brain_file;
pub mod chase;
pub mod rider;
pub mod rerank;
pub mod notes;
pub mod stream_cache;
pub mod workspace_lora;
pub mod jspace_cmm;

pub use agent::{Agent, AgentConfig, Manifest};
pub use lm::{CachePolicy, FrozenLm, LayerKv, LmInputs, NopeLayer, TapError};
pub use model::MemoryModel;
pub use chat::{plain_template, MemoryChat};
pub use recall::{AboveStore, AdmitAll, MinScore, Relevance};
pub use adapter::{AdapterAdam, MemoryAdapter, PreparedMemory};
pub use neurons::{solve_value, EpisodicLayer, Firing, Solve};
pub use read::{resolved_note, AsksWhenWhere, KvRead, MomentRead, NoRead, NoStamp, ReadPath, Recalled, StampPolicy, TextRead};
pub use stream_cache::{NvmeShardCache, SparseTarget};
pub use workspace_lora::{uncertainty_gate, JldLayerBasis, JldSubspaceProjector, RoutedPlasticMemory, WorkspaceLoraBank, WorkspaceLoraCache};
pub use jspace_cmm::{FamiliarityReport, JSpaceCmm};
