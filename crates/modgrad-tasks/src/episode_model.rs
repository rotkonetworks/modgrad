//! A [`Model`] as a [`Decider`]: the brain answers an episode's questions.
//!
//! v1 answers `Choice` questions only. A question's options are classes of
//! one space; the model's logits over that space are masked to the offered
//! classes and softmaxed over them. Each space has one model slot (a head of
//! `space.n` classes); several question types sharing a space share its slot.
//! A separate slot per question type (e.g. per question id) is v2, as are
//! `Bool`, `Score` and `Subset`.

use crate::episode::{Answer, Answers, Decider, EpisodeError, Question, Questions, TokenView};
use crate::model::Model;
use crate::Example;
use std::collections::HashMap;

pub struct ModelDecider<'a> {
    model: &'a mut dyn Model,
    /// Space name -> the model slot trained on that space.
    slots: HashMap<String, usize>,
    /// Ticks to think before reading out (1-based).
    k: usize,
}

impl<'a> ModelDecider<'a> {
    pub fn new(model: &'a mut dyn Model, slots: HashMap<String, usize>, k: usize) -> Self {
        assert!(k >= 1, "ticks are 1-based");
        Self { model, slots, k }
    }
}

/// Softmax of `logits` over the entries at `classes`, in that order.
fn masked_softmax(logits: &[f32], classes: impl Iterator<Item = u32>) -> Vec<f32> {
    let l: Vec<f32> = classes.map(|c| logits[c as usize]).collect();
    let max = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f32> = l.iter().map(|x| (x - max).exp()).collect();
    let sum: f32 = e.iter().sum();
    e.iter().map(|x| x / sum).collect()
}

impl<V: TokenView> Decider<V> for ModelDecider<'_> {
    fn name(&self) -> String {
        format!("model:{}:k{}", self.model.name(), self.k)
    }

    fn decide(&mut self, view: &V, q: &Questions) -> Result<Answers, EpisodeError> {
        let derr = |m: String| EpisodeError::Decider(m);
        let mut out = Answers::new();
        for (id, question) in q {
            let Question::Choice { space, options, .. } = question else {
                return Err(derr(format!("{id}: Bool, Score and Subset questions are not supported yet")));
            };
            let slot = *self.slots.get(space.name).ok_or_else(|| derr(format!("{id}: no model slot for space {}", space.name)))?;
            let ex = Example { tokens: view.tokens().to_vec(), target: 0, accept: Vec::new(), key: 0, tag: 0 };
            let logits = self.model.logits_at(slot, std::slice::from_ref(&ex), self.k).swap_remove(0);
            if logits.len() != space.n as usize {
                return Err(derr(format!("{id}: model has {} classes, space {} has {}", logits.len(), space.name, space.n)));
            }
            let probs = masked_softmax(&logits, options.iter().map(|o| o.class));
            if probs.iter().any(|p| !p.is_finite()) {
                return Err(derr(format!("{id}: non-finite logits")));
            }
            let pick = (0..probs.len()).fold(0, |b, i| if probs[i] > probs[b] { i } else { b });
            out.push((id.clone(), Answer::Choice { pick, probs }));
        }
        Ok(out)
    }
}
