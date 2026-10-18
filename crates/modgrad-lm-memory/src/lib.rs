//! Memory for a frozen LLM (docs/design/llm-memory.md): a persistent agent
//! that stores episodes (key facet + text + NoPE K/V), recalls them by cue,
//! and lets the frozen model read them through a swappable `ReadPath`.

pub mod agent;
pub mod bench;
pub mod keys;
pub mod lm;
pub mod adapter;
pub mod neurons;
pub mod read;
pub mod rehearse;
pub mod distill;
pub mod timeline;
pub mod mentions;
pub mod supersede;
pub mod moments;
pub mod moment_read;
pub mod contextual;
pub mod kv_read;
pub mod coref;
pub mod salience;
pub mod recall;

pub use agent::{Agent, AgentConfig, Manifest};
pub use lm::{CachePolicy, FrozenLm, LayerKv, LmInputs, NopeLayer, TapError};
pub use adapter::{AdapterAdam, MemoryAdapter, PreparedMemory};
pub use neurons::{solve_value, EpisodicLayer, Firing, Solve};
pub use read::{resolved_note, KvRead, NoRead, ReadPath, Recalled, TextRead};
