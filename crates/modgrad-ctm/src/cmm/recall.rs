//! Episodic recall for `Ctm<CmmMemory>`. A child of `ctm`, so it can reach the
//! private memory state without changing `tick`.

use super::*;
use crate::cmm::episodic::{Episode, EpisodicStore};
use crate::cmm::memory::CmmMemory;

impl Ctm<CmmMemory> {
    /// [`Ctm::step`] with recall cued by this input. The recall lasts for this
    /// tick only.
    ///
    /// The cue is the STM entry this tick will push, so a throwaway tick on a
    /// copy of the state produces it first. That costs one extra tick (and its
    /// tape nodes) per call.
    #[allow(clippy::too_many_arguments)]
    pub fn step_recall<O: Ops>(
        &self, o: &mut O, p: &[O::Val], st: &mut BlockState<O::Val, CmmState<O::Val>>, x: &O::Val, batch: usize,
        stores: &[&EpisodicStore], model_hash: u64,
    ) -> O::Val {
        let mut probe = st.clone();
        self.tick(o, p, &mut probe, x, batch);
        self.mem.recall_from(o, &mut st.mem, stores, &probe.stm, model_hash);
        let y = self.step(o, p, st, x, batch);
        st.mem.recalled = None;
        y
    }

    /// Snapshot batch member `member` after a tick, for `EpisodicStore::write`.
    #[allow(clippy::too_many_arguments)]
    pub fn episode<O: Ops>(
        &self, o: &mut O, st: &BlockState<O::Val, CmmState<O::Val>>, batch: usize, member: usize,
        obs: &[f32], surprise: f32, t: u64, model_hash: u64,
    ) -> Episode {
        self.mem.episode(o, &st.mem, &st.stm, batch, member, obs, surprise, t, model_hash)
    }
}

#[cfg(test)]
mod recall_step_tests {
    use super::*;
    use crate::cmm::memory::{CmmConfig, Residual};
    use modgrad_autograd::Eager;

    #[test]
    fn step_recall_uses_the_store_and_leaves_nothing_behind() {
        let (mut params, mut rng, mut o) = (ParamStore::new(), SimpleRng::new(9), Eager);
        let cfg = CtmCoreConfig { d_in: 3, d: 8, m_s: 3, nlm_hidden: 2, n_sync: 12, out_dims: 3, syn_depth: 1 };
        let mem = CmmConfig { m_l: 2, heads: 2, residual: Residual::Plain, recall_k: 2, ..Default::default() };
        let m: Ctm<CmmMemory> = Ctm::build(cfg, &mem, &mut params, &mut rng);
        let p = params.lift(&mut o);
        let x = Tensor::from_slice(&[0.5, -0.2, 0.9], 1, 3);

        let mut st = m.init(&mut o, &p, 1, &Reset::Learned);
        let plain = m.step(&mut o, &p, &mut st, &x, 1);
        let mut ep = m.episode(&mut o, &st, 1, 0, &x.data, 1.0, 0, 1);

        let mut store = EpisodicStore::new(8, 4, 0.0);
        let mut st = m.init(&mut o, &p, 1, &Reset::Learned);
        let empty = m.step_recall(&mut o, &p, &mut st, &x, 1, &[&store], 1);
        assert_eq!(plain.data, empty.data);

        ep.facets = (0..8).map(|i| (i as f32).cos()).collect();
        assert!(store.write(ep));
        let mut st = m.init(&mut o, &p, 1, &Reset::Learned);
        let recalled = m.step_recall(&mut o, &p, &mut st, &x, 1, &[&store], 1);
        assert!(plain.data.iter().zip(&recalled.data).any(|(a, b)| (a - b).abs() > 1e-6));
        assert!(st.memory().recalled.is_none());
        assert_eq!(st.ticks(), 1);
    }
}
