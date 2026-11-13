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
//!
//! No network, no process spawning; the only filesystem access is
//! [`surface::sealed_ok`] reading files under a given root.

pub mod digest;
pub mod record;
pub mod rule;
pub mod surface;

pub use record::{
    Attempt, Baseline, Budget, Check, DevScores, HiddenScores, Kind, Metric, Package, Protocol,
    RecordError, Sealed, Source, Status, Task, Verdict, is_attempt_run_name, is_check_run_name,
    parse_attempt, parse_check, parse_task, task_run_name,
};
