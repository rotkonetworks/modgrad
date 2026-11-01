//! Token views and training examples taken from recorded episodes.
//!
//! A view that is a fixed-length token sequence says so with [`TokenView`];
//! a domain names the encoding of each of its spaces with [`TokenDomain`].
//! [`step_examples`] turns the recorded answers of one space into
//! [`Example`]s: behaviour cloning from a trace. Neither names a task or a model.

use super::{replay, Answer, Domain, Entry, EpisodeError, Opt, Question, Space, Trace};
use crate::{hash_seq, Example, TaskSpec};
use std::collections::HashMap;

/// A view a token model can read.
pub trait TokenView {
    fn tokens(&self) -> &[u32];
}

/// What a head over one space reads and answers: tokens `0..vocab`, exactly
/// `seq_len` of them, and `space.n` classes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TokenSpec {
    pub space: Space,
    pub vocab: usize,
    pub seq_len: usize,
}

impl TokenSpec {
    /// The same as a [`TaskSpec`], to register the space on a model.
    pub fn task_spec(&self, name: &str) -> TaskSpec {
        TaskSpec { name: name.to_string(), vocab: self.vocab, seq_len: self.seq_len, n_classes: self.space.n as usize }
    }
}

/// A domain whose views are token sequences.
pub trait TokenDomain: Domain
where
    Self::View: TokenView,
{
    /// The encoding of the space called `space`, if the domain declares it.
    fn token_spec(&self, space: &str) -> Option<TokenSpec>;
}

/// One [`Example`] per `Choice` question of `space` in the recorded episode:
/// the view's tokens, the picked option's class as target (and as the only
/// accepted class: teacher answers are one-hot), `key` = hash of the case key
/// and the step, `tag` = the step. The trace is replayed first, so a trace the
/// domain no longer reproduces is an error rather than wrong data.
pub fn step_examples<D: Domain>(domain: &D, trace: &Trace, space: &str) -> Result<Vec<Example>, EpisodeError>
where
    D::View: TokenView,
{
    Ok(step_examples_with_views(domain, trace, space)?.into_iter().map(|s| s.example).collect())
}

/// One recorded step of [`step_examples_with_views`]: the example, the view
/// it was read from and the option the trace picked.
#[derive(Clone, Debug)]
pub struct StepExample<V> {
    pub example: Example,
    pub view: V,
    pub picked: Opt,
}

/// [`step_examples`], keeping each example's view and picked option, so a
/// caller can describe an example (e.g. export what the view shows) under the
/// same `key`. Same examples, same order.
pub fn step_examples_with_views<D: Domain>(domain: &D, trace: &Trace, space: &str) -> Result<Vec<StepExample<D::View>>, EpisodeError>
where
    D::View: TokenView,
{
    let terr = |m: String| EpisodeError::Trace(m);
    replay(domain, trace, None)?;
    let start = trace.start().ok_or_else(|| terr("a trace starts with its start entry".into()))?;
    let case: D::Case = serde_json::from_value(start.case.clone()).map_err(|e| terr(format!("case: {e}")))?;
    let case_key = domain.key(&case);
    let recorded: HashMap<usize, &Vec<(String, Answer)>> = trace
        .entries
        .iter()
        .filter_map(|e| match e {
            Entry::Answers { step, answers, .. } => Some((*step, answers)),
            _ => None,
        })
        .collect();

    let mut out = Vec::new();
    let mut state = domain.initial(&case);
    for step in 0.. {
        let qs = domain.questions(&case, &state);
        let Some(answers) = recorded.get(&step).filter(|_| !qs.is_empty()) else { break };
        let mut view = Some(domain.view(&case, &state));
        let tokens = view.as_ref().map(|v| v.tokens().to_vec()).unwrap_or_default();
        for ((id, q), (_, a)) in qs.iter().zip(answers.iter()) {
            let (Question::Choice { space: sp, options, .. }, Answer::Choice { pick, .. }) = (q, a) else { continue };
            if sp.name != space {
                continue;
            }
            let picked = options.get(*pick).ok_or_else(|| terr(format!("{id}: pick {pick} of {}", options.len())))?.clone();
            let class = picked.class;
            let example = Example {
                tokens: tokens.clone(),
                target: class,
                accept: vec![class],
                key: hash_seq(case_key, [step as u64]),
                tag: step as u32,
            };
            // The view need not be `Clone`: a second example of the same step asks the domain again.
            let view = view.take().unwrap_or_else(|| domain.view(&case, &state));
            out.push(StepExample { example, view, picked });
        }
        state = domain.transition(&case, &state, answers)?;
    }
    Ok(out)
}
