//! Replay and fork of a recorded trace.

use super::run::{definition_hash, drive, Source};
use super::trace::{Entry, Trace};
use super::{Answers, Decider, Domain, EpisodeError, Questions, RunResult};
use serde_json::Value;
use std::collections::HashMap;

struct Replayer<'a, V> {
    model: String,
    states: HashMap<usize, Value>,
    questions: HashMap<usize, Questions>,
    answers: HashMap<usize, Answers>,
    /// The recorded error, shown when the recording ends before the replay.
    recorded_error: Option<String>,
    fork: Option<(usize, &'a mut dyn Decider<V>)>,
    fatal: Option<EpisodeError>,
}

impl<V> Replayer<'_, V> {
    /// Steps up to and including the fork step are determined by the record.
    fn checked(&self, step: usize) -> bool {
        self.fork.as_ref().is_none_or(|(n, _)| step <= *n)
    }
    fn fail(&mut self, m: String) {
        self.fatal.get_or_insert(EpisodeError::Trace(m));
    }
}

impl<V> Source<V> for Replayer<'_, V> {
    fn model(&self) -> String {
        self.model.clone()
    }
    fn check_state(&mut self, step: usize, state: &Value) {
        if !self.checked(step) {
            return;
        }
        if let Some(rec) = self.states.get(&step) {
            if rec != state {
                self.fail(format!("state of step {step} differs from the record (the domain is not deterministic)"));
            }
        }
    }
    fn check_questions(&mut self, step: usize, qs: &Questions) {
        if !self.checked(step) {
            return;
        }
        if let Some(rec) = self.questions.get(&step) {
            if rec != qs {
                self.fail(format!("questions of step {step} differ from the record"));
            }
        }
    }
    fn aborted(&self) -> bool {
        self.fatal.is_some()
    }
    fn answer(&mut self, step: usize, view: &V, qs: &Questions) -> Result<(Answers, bool), EpisodeError> {
        if let Some((n, d)) = self.fork.as_mut() {
            if step >= *n {
                return d.decide(view, qs).map(|a| (a, false));
            }
        }
        match self.answers.get(&step) {
            Some(a) => Ok((a.clone(), true)),
            None => Err(EpisodeError::Recorded(
                self.recorded_error.clone().unwrap_or_else(|| format!("the record has no answers for step {step}")),
            )),
        }
    }
}

/// Re-run the recorded case of `trace` in `domain`. Answers of steps below
/// the fork step come from the record (marked `repeated`); from step `n` on,
/// the fork decider answers. With `fork: None` the whole record is repeated.
/// The `start` entry must match the domain (name, version, definition), and
/// every recomputed state (and questions) up to the fork step must equal the
/// recorded one: a mismatch is an `Err` and means the domain broke
/// determinism. Returns the new run and its trace.
pub fn replay<D: Domain>(
    domain: &D,
    trace: &Trace,
    fork: Option<(usize, &mut dyn Decider<D::View>)>,
) -> Result<(RunResult<D::State>, Trace), EpisodeError> {
    let terr = |m: String| EpisodeError::Trace(m);
    let start = trace.start().ok_or_else(|| terr("a trace starts with its start entry".into()))?;
    if start.domain != domain.name() || start.version != domain.version() {
        return Err(terr(format!(
            "trace is of {} {}, domain is {} {}",
            start.domain, start.version, domain.name(), domain.version()
        )));
    }
    if start.definition != definition_hash(domain.name(), domain.version(), &domain.spaces()) {
        return Err(terr("the domain's definition differs from the trace's".into()));
    }
    let case: D::Case = serde_json::from_value(start.case.clone()).map_err(|e| terr(format!("case: {e}")))?;

    let mut rep = Replayer {
        model: match &fork {
            Some((_, d)) => d.name(),
            None => start.model.clone(),
        },
        states: HashMap::new(),
        questions: HashMap::new(),
        answers: HashMap::new(),
        recorded_error: None,
        fork,
        fatal: None,
    };
    for e in &trace.entries {
        match e {
            Entry::State { step, state } => {
                rep.states.insert(*step, state.clone());
            }
            Entry::Questions { step, questions } => {
                rep.questions.insert(*step, questions.clone());
            }
            Entry::Answers { step, answers, .. } => {
                rep.answers.insert(*step, answers.clone());
            }
            Entry::Ended { error, .. } => rep.recorded_error = error.clone(),
            Entry::Start(_) | Entry::Note { .. } => {}
        }
    }

    let mut out = Trace::new();
    let result = drive(domain, &case, start.limits, &mut rep, &mut out);
    match rep.fatal {
        Some(e) => Err(e),
        None => Ok((result, out)),
    }
}
