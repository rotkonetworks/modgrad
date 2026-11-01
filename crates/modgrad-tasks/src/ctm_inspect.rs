//! `CtmModel` as an [`Inspectable`]: the per-neuron export
//! (`modgrad_ctm::inspect`, docs/design/grown-not-designed.md D6/D7) on a
//! model the tasks crate trained. Task-neutral: the caller supplies each
//! example's id, label and context.

use crate::ctm_core::CtmModel;
use crate::Example;
use modgrad_ctm::inspect::{typed_layout, typed_probe, BatchProbe, InspectError, Inspectable, Input, Layout, Tag};

/// A [`CtmModel`] read out for task `slot` after `k` ticks, reporting the
/// `readers` strongest output sync pairs of each neuron.
pub struct CtmProbe<'a> {
    pub model: &'a mut CtmModel,
    pub slot: usize,
    pub k: usize,
    pub readers: usize,
}

impl Inspectable<Example> for CtmProbe<'_> {
    fn layout(&self) -> Result<Layout, InspectError> {
        let mut l = typed_layout(&self.model.w, self.readers)?;
        l.ticks = self.k;
        Ok(l)
    }

    fn probe(&mut self, batch: &[&Example]) -> Result<BatchProbe, InspectError> {
        let owned: Vec<Example> = batch.iter().map(|e| (*e).clone()).collect();
        let obs = self.model.encode(self.slot, &owned);
        // The forward reads the tick count from the weights' config.
        self.model.w.config.iterations = self.k;
        typed_probe(&self.model.w, &obs, batch.len())
    }
}

/// Wrap examples as inspector inputs. `label` and `context` are the
/// caller's: e.g. the target class's name and the position's depth.
pub fn inputs(examples: &[Example], mut label: impl FnMut(&Example) -> String, mut context: impl FnMut(&Example) -> u32) -> Vec<Input<Example>> {
    examples.iter().map(|e| Input { tag: Tag { id: e.key, label: label(e), context: context(e) }, data: e.clone() }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ctm_core::CtmSize;
    use crate::model::Model;
    use crate::TaskSpec;
    use modgrad_ctm::inspect::{inspect, Config, TickSelect};

    fn model() -> (CtmModel, Vec<Example>) {
        let size = CtmSize { d_model: 8, d_input: 8, d_obs: 6, d_feat: 5, memory_length: 3, synapse_depth: 2 };
        let mut m = CtmModel::new(size, 3);
        m.add_task(&TaskSpec { name: "t".into(), vocab: 4, seq_len: 3, n_classes: 3 }, 5);
        let ex: Vec<Example> = (0..21u32).map(|i| Example { tokens: vec![i % 4, (i / 4) % 4, (i * 3) % 4], target: i % 3, accept: vec![i % 3], key: 500 + i as u64, tag: i % 5 }).collect();
        for _ in 0..5 { m.train_step(0, &ex[..8], 4, 1e-2); }
        (m, ex)
    }

    #[test]
    fn ctm_model_records_are_deterministic_and_leave_the_model_alone() {
        let (mut m, ex) = model();
        let data = inputs(&ex, |e| format!("c{}", e.target), |e| e.tag + 1);
        let cfg = Config { top_k: 3, bins: 8, tick: TickSelect::Last, batch: 6 };
        let before = m.logits_at(0, &ex, 4);
        let a = inspect(&mut CtmProbe { model: &mut m, slot: 0, k: 4, readers: 2 }, &data, "a", &cfg).unwrap();
        let b = inspect(&mut CtmProbe { model: &mut m, slot: 0, k: 4, readers: 2 }, &data, "a", &cfg).unwrap();
        assert_eq!(a.neurons, b.neurons);
        assert_eq!(a.neurons.len(), 8);
        assert_eq!(m.logits_at(0, &ex, 4), before);
        // Inspecting at a different k does not leak into later predictions.
        inspect(&mut CtmProbe { model: &mut m, slot: 0, k: 2, readers: 2 }, &data, "k2", &Config { tick: TickSelect::At(2), ..cfg }).unwrap();
        assert_eq!(m.logits_at(0, &ex, 4), before);
        assert!(a.neurons.iter().all(|n| n.pos.iter().all(|e| e.tick == 4) && n.hist.counts.iter().sum::<u64>() == 21));
    }
}
