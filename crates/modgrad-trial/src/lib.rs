//! Trials: pure logic for verifying that a change improves a fixed task.
//!
//! A *task* fixes an evaluator, a metric, a budget and a statistical
//! protocol. An *attempt* claims that a patch to a small declared surface
//! improves the metric. A *check* is an independent re-run that decides the
//! claim by a fixed rule, on seeds the author did not have. Attempts whose
//! checks hold form a chain (the *frontier*) that later attempts build on.
//!
//! This crate contains only deterministic, side-effect-light logic:
//!
//! - [`record`]: serde types for the three record kinds, strict parsing and
//!   validation.
//! - [`rule`]: paired-difference statistics, the verdict table, attempt
//!   status and the frontier walk.
//! - [`digest`]: canonical digest of result rows, so two runs can be
//!   compared for bit-exact agreement rather than by a number alone.
//! - [`surface`]: which files a unified diff touches, whether that stays
//!   inside the allowed surface, and whether sealed files are unchanged.
//! - [`weights`]: weight attempts (schema 2): content hash, LoRA / sparse /
//!   dense reconstruction from safetensors, dtype casting.
//! - [`compare`]: item-paired bootstrap comparison (exploratory screen) and
//!   the tie band between verified gains.
//!
//! No network, no process spawning; the only filesystem access is
//! [`surface::sealed_ok`] reading files under a given root and (feature `fs`, default) [`weights::reconstruct`].

pub mod compare;
pub mod digest;
pub mod record;
pub mod rule;
pub mod surface;
pub mod weights;

pub use record::{
    Attempt, Baseline, Budget, Check, DevScores, HiddenScores, Kind, Metric, Package, Protocol,
    RecordError, Sealed, Source,
    Artifact, WeightFormat, WeightsAttempt, WeightsSpec, Status, Task, Verdict, is_attempt_run_name, is_check_run_name,
    parse_attempt, parse_check, parse_task, task_run_name,
};
