//! The episode loop, shared by [`run`] and [`super::replay`].

use super::trace::{Entry, Start, Trace};
use super::{
    validate_answers, validate_questions, Answers, Decider, Domain, Ending, EpisodeError, Outcome,
    Questions, Space,
};
use serde_json::{json, Value};

/// Bounds on one run. `steps: None` runs until the domain asks nothing more.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Limits {
    /// The most steps taken: a safety net against a run that never ends.
    pub steps: Option<usize>,
}

#[derive(Clone, Debug)]
pub struct RunResult<S> {
    /// Steps taken (answered question lists).
    pub steps: usize,
    pub ended: Ending,
    /// Why the run failed; `None` unless `ended` is `Failed`.
    pub error: Option<String>,
    /// The last state.
    pub state: S,
    pub outcome: Outcome,
}

/// Where answers come from, and what is checked on the way.
pub(crate) trait Source<V> {
    /// Named in the trace's `start` entry.
    fn model(&self) -> String;
    /// Called with each state's JSON, step 0 first. Default: nothing.
    fn check_state(&mut self, _step: usize, _state: &Value) {}
    /// Called with each step's questions. Default: nothing.
    fn check_questions(&mut self, _step: usize, _qs: &Questions) {}
    /// True once a check failed: the loop stops with `Failed`.
    fn aborted(&self) -> bool {
        false
    }
    /// Answers for `step`, and whether they were repeated from a record.
    fn answer(&mut self, step: usize, view: &V, qs: &Questions) -> Result<(Answers, bool), EpisodeError>;
}

struct Live<'a, V>(&'a mut dyn Decider<V>);

impl<V> Source<V> for Live<'_, V> {
    fn model(&self) -> String {
        self.0.name()
    }
    fn answer(&mut self, _step: usize, view: &V, qs: &Questions) -> Result<(Answers, bool), EpisodeError> {
        self.0.decide(view, qs).map(|a| (a, false))
    }
}

/// Run `case` of `domain` with `decider`, appending every step to `trace`.
/// Never panics on a decider's output; a violation of the domain's own
/// contract panics in debug builds (see the module docs).
pub fn run<D: Domain>(
    domain: &D,
    case: &D::Case,
    decider: &mut dyn Decider<D::View>,
    limits: Limits,
    trace: &mut Trace,
) -> RunResult<D::State> {
    drive(domain, case, limits, &mut Live(decider), trace)
}

fn to_json<T: serde::Serialize>(what: &str, v: &T, trace: &mut Trace) -> Value {
    serde_json::to_value(v).unwrap_or_else(|e| {
        trace.push(Entry::Note { message: format!("{what} does not serialize: {e}") });
        Value::Null
    })
}

pub(crate) fn drive<D: Domain>(
    domain: &D,
    case: &D::Case,
    limits: Limits,
    src: &mut dyn Source<D::View>,
    trace: &mut Trace,
) -> RunResult<D::State> {
    let spaces = domain.spaces();
    let case_json = to_json("case", case, trace);
    trace.push(Entry::Start(Start {
        domain: domain.name().to_string(),
        version: domain.version().to_string(),
        definition: definition_hash(domain.name(), domain.version(), &spaces),
        case: case_json,
        model: src.model(),
        limits,
    }));

    let mut state = domain.initial(case);
    let sj = to_json("state", &state, trace);
    trace.push(Entry::State { step: 0, state: sj.clone() });
    src.check_state(0, &sj);

    let mut steps = 0usize;
    let mut error: Option<String> = None;
    let ended = loop {
        if src.aborted() {
            error = Some("aborted by a failed check".into());
            break Ending::Failed;
        }
        let qs = domain.questions(case, &state);
        if qs.is_empty() {
            break Ending::Done;
        }
        if limits.steps.is_some_and(|l| steps >= l) {
            break Ending::StepLimit;
        }
        if let Err(e) = validate_questions(&spaces, &qs) {
            debug_assert!(false, "domain {} broke the option contract: {e}", domain.name());
            error = Some(e.to_string());
            break Ending::Failed;
        }
        trace.push(Entry::Questions { step: steps, questions: qs.clone() });
        src.check_questions(steps, &qs);
        let view = domain.view(case, &state);
        let (answers, repeated) = match src.answer(steps, &view, &qs) {
            Ok(a) => a,
            Err(e) => {
                error = Some(e.to_string());
                break Ending::Failed;
            }
        };
        if let Err(e) = validate_answers(&qs, &answers) {
            error = Some(e.to_string());
            break Ending::Failed;
        }
        let next = domain.transition(case, &state, &answers);
        // The answers are recorded even if the transition then fails.
        trace.push(Entry::Answers { step: steps, answers, repeated });
        match next {
            Ok(s) => state = s,
            Err(e) => {
                error = Some(e.to_string());
                break Ending::Failed;
            }
        }
        steps += 1;
        let sj = to_json("state", &state, trace);
        trace.push(Entry::State { step: steps, state: sj.clone() });
        src.check_state(steps, &sj);
    };
    trace.push(Entry::Ended { ended, steps, error: error.clone() });
    let outcome = domain.outcome(case, &state, ended);
    RunResult { steps, ended, error, state, outcome }
}

/// Hex of a stable 64-bit hash (FNV-1a) of the domain's name, version and
/// spaces as JSON. switch uses SHA-256 here; sha2 is not a dependency of this
/// crate, and the field is only compared for equality.
pub fn definition_hash(name: &str, version: &str, spaces: &[Space]) -> String {
    let content = json!({
        "name": name,
        "version": version,
        "spaces": spaces.iter().map(|s| json!({"name": s.name, "n": s.n})).collect::<Vec<_>>(),
    });
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in content.to_string().bytes() {
        h = (h ^ b as u64).wrapping_mul(0x100_0000_01b3);
    }
    format!("{h:016x}")
}
