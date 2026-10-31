//! [`OneShot`]: any [`Task`] as a one-step [`Domain`].

use super::{
    Answers, Domain, Ending, EpisodeError, Opt, Outcome, Question, Questions, Space,
};
use crate::{Split, Task};
use rand::{RngCore, SeedableRng};
use serde::{Deserialize, Serialize};
use serde_json::json;

/// Serializable [`Split`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CaseSplit {
    Train,
    Eval,
}

impl From<Split> for CaseSplit {
    fn from(s: Split) -> Self {
        match s {
            Split::Train => CaseSplit::Train,
            Split::Eval => CaseSplit::Eval,
        }
    }
}

impl From<CaseSplit> for Split {
    fn from(s: CaseSplit) -> Self {
        match s {
            CaseSplit::Train => Split::Train,
            CaseSplit::Eval => Split::Eval,
        }
    }
}

/// `Task::Problem` need not be serializable, so a case is the seed and split
/// the problem is re-sampled from: `task.sample(StdRng::seed_from_u64(seed), split)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OneShotCase {
    pub seed: u64,
    pub split: CaseSplit,
}

/// The answer class once given.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OneShotState {
    pub answered: Option<u32>,
}

/// One `Choice` over all of the task's classes, in a space named after the
/// task; view = `encode`; outcome = `check`.
pub struct OneShot<T: Task> {
    task: T,
    space: Space,
}

/// The question id of the single question.
pub const ONESHOT_QUESTION: &str = "answer";

impl<T: Task> OneShot<T> {
    /// The task's name is leaked once to give the space its `&'static str`.
    pub fn new(task: T) -> Self {
        let spec = task.spec();
        let name: &'static str = Box::leak(spec.name.into_boxed_str());
        Self { task, space: Space { name, n: spec.n_classes as u32 } }
    }
    pub fn task(&self) -> &T {
        &self.task
    }
    pub fn space(&self) -> Space {
        self.space
    }
    /// The problem a case stands for (deterministic).
    pub fn problem(&self, case: &OneShotCase) -> T::Problem {
        let mut rng = rand::rngs::StdRng::seed_from_u64(case.seed);
        self.task.sample(&mut rng, case.split.into())
    }
}

impl<T: Task> Domain for OneShot<T> {
    type Case = OneShotCase;
    type State = OneShotState;
    type View = Vec<u32>;

    fn name(&self) -> &'static str {
        self.space.name
    }
    fn version(&self) -> &'static str {
        "oneshot-1"
    }
    fn spaces(&self) -> Vec<Space> {
        vec![self.space]
    }
    fn sample(&self, rng: &mut dyn RngCore, split: Split) -> OneShotCase {
        OneShotCase { seed: rng.next_u64(), split: split.into() }
    }
    fn key(&self, case: &OneShotCase) -> u64 {
        self.task.key(&self.problem(case))
    }
    fn initial(&self, _case: &OneShotCase) -> OneShotState {
        OneShotState::default()
    }
    fn questions(&self, _case: &OneShotCase, s: &OneShotState) -> Questions {
        if s.answered.is_some() {
            return Vec::new();
        }
        let options = (0..self.space.n)
            .map(|c| Opt { key: c.to_string(), text: c.to_string(), class: c })
            .collect();
        vec![(ONESHOT_QUESTION.into(), Question::Choice {
            prompt: format!("{}: the answer class", self.space.name),
            space: self.space,
            options,
        })]
    }
    fn transition(&self, _case: &OneShotCase, _s: &OneShotState, a: &Answers) -> Result<OneShotState, EpisodeError> {
        match a.first() {
            // Option `i` is class `i`, so the pick is the class.
            Some((_, super::Answer::Choice { pick, .. })) => Ok(OneShotState { answered: Some(*pick as u32) }),
            _ => Err(EpisodeError::Domain("expected one Choice answer".into())),
        }
    }
    fn view(&self, case: &OneShotCase, _s: &OneShotState) -> Vec<u32> {
        self.task.encode(&self.problem(case))
    }
    fn outcome(&self, case: &OneShotCase, s: &OneShotState, _ended: Ending) -> Outcome {
        let p = self.problem(case);
        let target = self.task.target(&p);
        let score = s.answered.map_or(0.0, |c| self.task.check(&p, c));
        Outcome { score, facts: json!({ "answer": s.answered, "target": target }) }
    }
}
