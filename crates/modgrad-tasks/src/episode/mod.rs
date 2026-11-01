//! Episodes: multi-step domains that ask typed questions.
//!
//! A [`Domain`] is a pure state machine: `initial`, `questions`, `transition`,
//! `view` and `outcome` are functions of `(case, state, answers)` only. Any
//! randomness (an opponent's move) comes from a seed in the case mixed with
//! the step, never from a live RNG; that is what makes [`replay`] and forks
//! exact. A [`Decider`] answers the questions of each state. [`run`] loops
//! `questions -> decide -> validate -> transition` and records a [`Trace`] in
//! switch's JSONL schema.
//!
//! Invariants (enforced here, not trusted from the domain):
//!
//! * Answers fit questions: same ids in the same order, same variants,
//!   matching option counts, finite probabilities in `[0, 1]`, a Choice's
//!   probabilities summing to 1 within [`SUM_TOL`], `pick` in range. A
//!   violation ends the run with [`Ending::Failed`]; the domain never sees
//!   malformed answers.
//! * Options are a set: keys unique, classes unique and `< space.n`, at least
//!   one option, and the space is one the domain declares. A violation is a
//!   domain bug: `debug_assert!` in debug, [`Ending::Failed`] in release.
//! * This module names no task, encoder or model.
//! * Every [`crate::Task`] is a one-step domain via [`OneShot`].

mod examples;
mod oneshot;
mod replay;
mod run;
mod trace;

pub use examples::{step_examples, step_examples_with_views, StepExample, TokenDomain, TokenSpec, TokenView};
pub use oneshot::{CaseSplit, OneShot, OneShotCase, OneShotState};
pub use replay::replay;
pub use run::{definition_hash, run, Limits, RunResult};
pub use trace::{Entry, Start, Trace};

use crate::Split;
use rand::RngCore;
use serde::{de::DeserializeOwned, Serialize};
use std::collections::HashSet;
use std::fmt;

/// Tolerance on the sum of a Choice's probabilities.
pub const SUM_TOL: f32 = 1e-3;

/// A named answer space of fixed size: what a model's head is sized by.
/// Options of a question are classes of one space, so a head over the space
/// scores them with a mask (no pointer network in v1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Space {
    pub name: &'static str,
    pub n: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Opt {
    /// Unique among a question's options; stable across runs (e.g. a UCI move).
    pub key: String,
    /// What a text model reads; ignored by the brain.
    pub text: String,
    /// Index in the question's space: what the brain reads.
    pub class: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Question {
    /// p(true).
    Bool { prompt: String },
    /// Exactly one of `options`.
    Choice { prompt: String, space: Space, options: Vec<Opt> },
    /// Any subset of `options` (set-valued answers: squares, move lists).
    Subset { prompt: String, space: Space, options: Vec<Opt> },
    /// A level `0..levels`, lowest first (counts, binned values).
    Score { prompt: String, levels: u32 },
}

#[derive(Clone, Debug, PartialEq)]
pub enum Answer {
    Bool { p: f32 },
    /// `probs[i]` belongs to `options[i]`; `pick` indexes `options`.
    Choice { pick: usize, probs: Vec<f32> },
    /// Independent p(in) per option.
    Subset { probs: Vec<f32> },
    /// `probs[l]` is p(level l); `level` is the one chosen.
    Score { level: u32, probs: Vec<f32> },
}

/// Questions of one state, in order; an empty list ends the episode.
pub type Questions = Vec<(String, Question)>;
/// Answers to a [`Questions`], same ids in the same order.
pub type Answers = Vec<(String, Answer)>;

/// How a run stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ending {
    Done,
    StepLimit,
    Failed,
}

impl Ending {
    /// switch's spelling.
    pub fn as_str(self) -> &'static str {
        match self {
            Ending::Done => "done",
            Ending::StepLimit => "step limit",
            Ending::Failed => "failed",
        }
    }
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "done" => Some(Ending::Done),
            "step limit" => Some(Ending::StepLimit),
            "failed" => Some(Ending::Failed),
            _ => None,
        }
    }
}

/// The verifier's verdict: `score` in `[0, 1]`, plus domain facts.
#[derive(Clone, Debug, PartialEq)]
pub struct Outcome {
    pub score: f32,
    pub facts: serde_json::Value,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EpisodeError {
    /// Answers do not fit their questions.
    BadAnswers(String),
    /// Questions break the option contract (a domain bug).
    BadQuestions(String),
    /// A decider could not answer.
    Decider(String),
    /// A domain refused a transition.
    Domain(String),
    /// A trace is malformed, or replay found a mismatch.
    Trace(String),
    /// An error taken from a recorded trace; shown verbatim.
    Recorded(String),
}

impl fmt::Display for EpisodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EpisodeError::BadAnswers(m) => write!(f, "answers do not fit the questions: {m}"),
            EpisodeError::BadQuestions(m) => write!(f, "questions break the option contract: {m}"),
            EpisodeError::Decider(m) => write!(f, "decider: {m}"),
            EpisodeError::Domain(m) => write!(f, "domain: {m}"),
            EpisodeError::Trace(m) => write!(f, "trace: {m}"),
            EpisodeError::Recorded(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for EpisodeError {}

/// An episode family. All methods are pure (see the module docs).
pub trait Domain: Send + Sync {
    /// Fixed data of one episode (start position, opponent, seed).
    type Case: Clone + Send + Sync + Serialize + DeserializeOwned;
    /// Everything that changes. JSON, so a trace keeps every one.
    type State: Clone + Send + Sync + Serialize + DeserializeOwned;
    /// What a model reads (tokens for the brain; the domain decides).
    type View;

    fn name(&self) -> &'static str;
    fn version(&self) -> &'static str;
    /// The spaces this domain's questions draw from (heads are sized by them).
    fn spaces(&self) -> Vec<Space>;

    /// A case from `split`; train/eval disjoint by `key`, as `Task::sample`.
    fn sample(&self, rng: &mut dyn RngCore, split: Split) -> Self::Case;
    fn key(&self, case: &Self::Case) -> u64;

    fn initial(&self, case: &Self::Case) -> Self::State;
    fn questions(&self, case: &Self::Case, s: &Self::State) -> Questions;
    /// Only called with answers that fit `questions(case, s)`.
    fn transition(
        &self,
        case: &Self::Case,
        s: &Self::State,
        a: &Answers,
    ) -> Result<Self::State, EpisodeError>;
    fn view(&self, case: &Self::Case, s: &Self::State) -> Self::View;
    /// The verifier: how the episode ended, in `[0, 1]`, plus domain facts.
    fn outcome(&self, case: &Self::Case, s: &Self::State, ended: Ending) -> Outcome;
}

pub trait Decider<V> {
    fn name(&self) -> String;
    fn decide(&mut self, view: &V, q: &Questions) -> Result<Answers, EpisodeError>;
}

/// Check the option contract of one state's questions: unique ids, and for
/// Choice/Subset a declared space and a non-empty option set with unique keys
/// and unique classes `< space.n`; Score needs at least one level.
pub fn validate_questions(spaces: &[Space], qs: &Questions) -> Result<(), EpisodeError> {
    let bad = |m: String| Err(EpisodeError::BadQuestions(m));
    let mut ids = HashSet::new();
    for (id, q) in qs {
        if !ids.insert(id.as_str()) {
            return bad(format!("question id {id:?} repeated"));
        }
        match q {
            Question::Bool { .. } => {}
            Question::Score { levels, .. } => {
                if *levels == 0 {
                    return bad(format!("{id}: score with no levels"));
                }
            }
            Question::Choice { space, options, .. } | Question::Subset { space, options, .. } => {
                if !spaces.contains(space) {
                    return bad(format!("{id}: space {}[{}] is not declared by the domain", space.name, space.n));
                }
                if options.is_empty() {
                    return bad(format!("{id}: no options"));
                }
                let mut keys = HashSet::new();
                let mut classes = HashSet::new();
                for o in options {
                    if o.class >= space.n {
                        return bad(format!("{id}: class {} >= space size {}", o.class, space.n));
                    }
                    if !keys.insert(o.key.as_str()) {
                        return bad(format!("{id}: option key {:?} repeated", o.key));
                    }
                    if !classes.insert(o.class) {
                        return bad(format!("{id}: option class {} repeated", o.class));
                    }
                }
            }
        }
    }
    Ok(())
}

/// Check that `answers` fit `qs` (invariant 2): same ids in the same order,
/// same variants, option counts, probabilities finite in `[0, 1]`, a Choice's
/// probabilities summing to 1 within [`SUM_TOL`], `pick` and `level` in range.
pub fn validate_answers(qs: &Questions, answers: &Answers) -> Result<(), EpisodeError> {
    let bad = |m: String| Err(EpisodeError::BadAnswers(m));
    if qs.len() != answers.len() {
        return bad(format!("{} answers for {} questions", answers.len(), qs.len()));
    }
    for ((qid, q), (aid, a)) in qs.iter().zip(answers) {
        if qid != aid {
            return bad(format!("answer id {aid:?} where {qid:?} was asked"));
        }
        let probs_ok = |ps: &[f32]| ps.iter().all(|p| p.is_finite() && (0.0..=1.0).contains(p));
        match (q, a) {
            (Question::Bool { .. }, Answer::Bool { p }) => {
                if !probs_ok(&[*p]) {
                    return bad(format!("{qid}: p = {p} is not in [0, 1]"));
                }
            }
            (Question::Choice { options, .. }, Answer::Choice { pick, probs }) => {
                if probs.len() != options.len() {
                    return bad(format!("{qid}: {} probs for {} options", probs.len(), options.len()));
                }
                if !probs_ok(probs) {
                    return bad(format!("{qid}: a probability is not in [0, 1]"));
                }
                let sum: f32 = probs.iter().sum();
                if (sum - 1.0).abs() > SUM_TOL {
                    return bad(format!("{qid}: probabilities sum to {sum}"));
                }
                if *pick >= options.len() {
                    return bad(format!("{qid}: pick {pick} of {} options", options.len()));
                }
            }
            (Question::Subset { options, .. }, Answer::Subset { probs }) => {
                if probs.len() != options.len() {
                    return bad(format!("{qid}: {} probs for {} options", probs.len(), options.len()));
                }
                if !probs_ok(probs) {
                    return bad(format!("{qid}: a probability is not in [0, 1]"));
                }
            }
            (Question::Score { levels, .. }, Answer::Score { level, probs }) => {
                if probs.len() != *levels as usize {
                    return bad(format!("{qid}: {} probs for {levels} levels", probs.len()));
                }
                if !probs_ok(probs) {
                    return bad(format!("{qid}: a probability is not in [0, 1]"));
                }
                if level >= levels {
                    return bad(format!("{qid}: level {level} of {levels}"));
                }
            }
            _ => return bad(format!("{qid}: answer variant does not match the question")),
        }
    }
    Ok(())
}
