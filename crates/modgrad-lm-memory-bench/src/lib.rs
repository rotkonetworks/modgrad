//! Benchmark worlds for modgrad-lm-memory (docs/design/ctm-lm.md): who /
//! when / where timelines, contextual (pronoun, ellipsis) worlds, salience
//! worlds, fact sets, and the moment-read harness helpers. Task-specific by
//! design; the library crate stays task-neutral. The experiment binaries
//! live in `src/bin`, each with its pre-registration in its doc comment.

pub mod bench;
pub mod timeline;
pub mod contextual;
pub mod salience;
pub mod moment_read;
pub mod locomo;
pub mod pointer;
pub mod c27;
pub mod jg0;
pub mod state_track;
pub mod keys25;
pub mod carried;
pub mod bf_chess;
pub mod wsp;
pub mod fc1;
pub mod e21;
pub mod slots;
pub mod routine;
