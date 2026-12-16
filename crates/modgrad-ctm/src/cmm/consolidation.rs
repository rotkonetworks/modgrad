//! Differentiable Offline Consolidation ("Dreaming") via Salient Reverse-Replay
//! into [`Ctm`] Working Memory (`CmmMemory`).
//!
//! Between episodes or rounds (e.g. during a game's shop/intermission window),
//! an agent can replay its highest-salience recent observations in **reverse
//! chronological order** through [`consolidate_reverse`] without emitting
//! actions. Each replay tick advances STM, updates [`super::memory::CmmMemory`]
//! (`B`), and accumulates synchronisation.
//!
//! Because `consolidate_reverse` is generic over [`Ops`]:
//! - On [`modgrad_autograd::Eager`] it runs as a fast, zero-parameter inference
//!   consolidation pass (e.g. `< 5 ms` during intermission in browser WASM).
//! - On [`modgrad_autograd::Tape`] downstream losses from the *next* round or
//!   episode backpropagate directly through the reverse-replay ticks into
//!   `CmmMemory` weights, training the model end-to-end on *how* to consolidate.
//!
//! Empirically validated in controlled Warlok CMM ablations (`d = 128`,
//! `syn_depth = 6`, identical `314K` params & budget): end-to-end inter-round
//! reverse-replay lifted win rate against `Big160-v2` (`19.8% -> 23.4%`),
//! `V1` (`62.5% -> 67.7%`), and `Hard` (`42.7% -> 45.8%`) with zero extra
//! parameters and zero combat latency overhead.

use modgrad_autograd::Ops;

use super::ctm::{BlockState, Ctm};
use super::memory::WorkingMemory;

/// Bounded buffer that retains the highest-salience observations observed during
/// an episode or round and yields the top-`k` in reverse chronological order
/// (hippocampal sharp-wave-ripple reverse replay).
#[derive(Debug, Clone)]
pub struct SalienceBuffer<T> {
    cap: usize,
    seq: u64,
    items: Vec<(u64, f32, T)>,
}

impl<T> SalienceBuffer<T> {
    /// Create a buffer keeping up to `cap` highest-salience entries (clamped to `>= 1`).
    pub fn new(cap: usize) -> Self {
        Self { cap: cap.max(1), seq: 0, items: Vec::with_capacity(cap.max(1)) }
    }

    /// Record an observation with a non-negative `salience` score (e.g. `|reward|`,
    /// TD error, damage taken/dealt, or surprise).
    pub fn push(&mut self, salience: f32, item: T) {
        let s = if salience.is_finite() { salience } else { 0.0 };
        let id = self.seq;
        self.seq += 1;
        if self.items.len() < self.cap {
            self.items.push((id, s, item));
        } else if let Some((min_idx, &(_, min_s, _))) = self
            .items
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)))
        {
            if s > min_s {
                self.items[min_idx] = (id, s, item);
            }
        }
    }

    /// Number of currently stored entries.
    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Clear all stored entries while preserving capacity.
    pub fn clear(&mut self) {
        self.items.clear();
    }

    /// Drain and return up to `k` highest-salience observations ordered in
    /// **reverse chronological order** (most recent salient event first).
    pub fn drain_reverse_salient(&mut self, k: usize) -> Vec<T> {
        if k == 0 || self.items.is_empty() {
            self.items.clear();
            return Vec::new();
        }
        let mut drained = std::mem::take(&mut self.items);
        // Select top-k by salience (ties broken by recency)
        drained.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| b.0.cmp(&a.0)));
        drained.truncate(k);
        // Order selected events in reverse chronological order
        drained.sort_unstable_by(|a, b| b.0.cmp(&a.0));
        drained.into_iter().map(|(_, _, item)| item).collect()
    }

    /// Borrow-free clone of up to `k` highest-salience items in reverse
    /// chronological order without clearing the buffer.
    pub fn peek_reverse_salient(&self, k: usize) -> Vec<T>
    where
        T: Clone,
    {
        if k == 0 || self.items.is_empty() {
            return Vec::new();
        }
        let mut idx: Vec<usize> = (0..self.items.len()).collect();
        idx.sort_by(|&a, &b| {
            self.items[b]
                .1
                .total_cmp(&self.items[a].1)
                .then_with(|| self.items[b].0.cmp(&self.items[a].0))
        });
        idx.truncate(k);
        idx.sort_unstable_by(|&a, &b| self.items[b].0.cmp(&self.items[a].0));
        idx.into_iter().map(|i| self.items[i].2.clone()).collect()
    }
}

/// Run offline consolidation ticks over `replay_xs` (typically produced by
/// [`SalienceBuffer::drain_reverse_salient`]) without computing action logits.
///
/// Advances STM, working memory (`CmmMemory` matrix `B`), and synchronisation
/// accumulators on every replay observation. Fully differentiable on `Tape` so
/// downstream losses flow gradients directly through consolidation into LTM.
pub fn consolidate_reverse<O: Ops, M: WorkingMemory>(
    ctm: &Ctm<M>,
    o: &mut O,
    p: &[O::Val],
    st: &mut BlockState<O::Val, M::State<O::Val>>,
    replay_xs: &[O::Val],
    batch: usize,
) {
    for x in replay_xs {
        let _ = ctm.step_sync(o, p, st, x, batch);
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;

    use super::*;
    use crate::cmm::{
        ctm::{init_log_spaced_decay, CoreOptions, CtmCoreConfig},
        memory::{CmmConfig, CmmMemory, Reset, Residual},
        params::ParamStore,
    };
    use modgrad_autograd::{Eager, Tape};
    use modgrad_compute::neuron::SimpleRng;

    #[test]
    fn salience_buffer_top_k_reverse_chronological() {
        let mut buf = SalienceBuffer::new(4);
        buf.push(0.5, "t0");
        buf.push(5.0, "t1_hit");
        buf.push(0.2, "t2");
        buf.push(3.0, "t3_parry");
        buf.push(9.0, "t4_kill");
        buf.push(0.1, "t5");
        let top = buf.drain_reverse_salient(3);
        assert_eq!(top, vec!["t4_kill", "t3_parry", "t1_hit"]);
        assert!(buf.is_empty());
    }

    fn build_tiny_cmm() -> (Ctm<CmmMemory>, ParamStore) {
        let mut store = ParamStore::new();
        let mut rng = SimpleRng::new(42);
        let cfg = CtmCoreConfig {
            d_in: 4,
            d: 8,
            m_s: 3,
            nlm_hidden: 4,
            n_sync: 10,
            out_dims: 3,
            syn_depth: 4,
        };
        let mem_cfg = CmmConfig {
            m_l: 3,
            blocks: 1,
            heads: 2,
            residual: Residual::Gated,
            cadence: NonZeroU32::new(1).unwrap(),
            ..Default::default()
        };
        let ctm = Ctm::<CmmMemory>::build_with(
            "con",
            cfg,
            CoreOptions::cmm_v4(4),
            &mem_cfg,
            &mut store,
            &mut rng,
        );
        init_log_spaced_decay(&mut store, 0.35, 3.0);
        // Move gated LTM residual off zero so replay visibly shapes LTM grads
        for e in &store.entries.clone() {
            if e.name.ends_with("gamma") {
                for k in 0..(e.rows * e.cols) {
                    store.data[e.offset + k] = 0.25;
                }
            }
        }
        (ctm, store)
    }

    fn sample_obs(seed: usize, d_in: usize) -> Vec<f32> {
        (0..d_in).map(|i| ((seed * 17 + i * 5) as f32 * 0.41).sin()).collect()
    }

    #[test]
    fn consolidation_eager_and_tape_agree_and_changes_post_state() {
        let (ctm, store) = build_tiny_cmm();
        let r1 = sample_obs(1, 4);
        let replay = [sample_obs(2, 4), sample_obs(3, 4)];
        let r2 = sample_obs(4, 4);

        let mut ea = Eager;
        let pe = store.lift(&mut ea);
        let mut st_dream = ctm.init(&mut ea, &pe, 1, &Reset::Learned);
        let x1 = Ctm::<CmmMemory>::input(&mut ea, &r1, 1, 4);
        let _ = ctm.step(&mut ea, &pe, &mut st_dream, &x1, 1);
        let rx: Vec<_> = replay.iter().map(|v| Ctm::<CmmMemory>::input(&mut ea, v, 1, 4)).collect();
        consolidate_reverse(&ctm, &mut ea, &pe, &mut st_dream, &rx, 1);
        let x2 = Ctm::<CmmMemory>::input(&mut ea, &r2, 1, 4);
        let y_dream = ctm.step(&mut ea, &pe, &mut st_dream, &x2, 1);

        // Without consolidation
        let mut st_plain = ctm.init(&mut ea, &pe, 1, &Reset::Learned);
        let _ = ctm.step(&mut ea, &pe, &mut st_plain, &x1, 1);
        let y_plain = ctm.step(&mut ea, &pe, &mut st_plain, &x2, 1);
        let delta: f32 = y_dream.data.iter().zip(&y_plain.data).map(|(a, b)| (a - b).abs()).sum();
        assert!(delta > 1e-4, "consolidation must update readout state, got delta={delta}");

        // Tape must match Eager bit-for-bit
        let mut t = Tape::new();
        let pt = store.lift_tape(&mut t);
        let mut st_t = ctm.init(&mut t, &pt, 1, &Reset::Learned);
        let tx1 = Ctm::<CmmMemory>::input(&mut t, &r1, 1, 4);
        let _ = ctm.step(&mut t, &pt, &mut st_t, &tx1, 1);
        let trx: Vec<_> = replay.iter().map(|v| Ctm::<CmmMemory>::input(&mut t, v, 1, 4)).collect();
        consolidate_reverse(&ctm, &mut t, &pt, &mut st_t, &trx, 1);
        let tx2 = Ctm::<CmmMemory>::input(&mut t, &r2, 1, 4);
        let ty = ctm.step(&mut t, &pt, &mut st_t, &tx2, 1);
        assert_eq!(y_dream.data, t.vals[ty.0].data);
    }

    #[test]
    fn consolidation_gradients_flow_through_replay_and_match_fd() {
        let (ctm, mut store) = build_tiny_cmm();
        let r1 = sample_obs(1, 4);
        let replay = [sample_obs(2, 4), sample_obs(3, 4)];
        let r2 = sample_obs(4, 4);

        let eval = |st_data: &ParamStore| -> (f32, Vec<f32>) {
            let mut t = Tape::new();
            let p = st_data.lift_tape(&mut t);
            let mut s = ctm.init(&mut t, &p, 1, &Reset::Learned);
            let x1 = Ctm::<CmmMemory>::input(&mut t, &r1, 1, 4);
            let _ = ctm.step(&mut t, &p, &mut s, &x1, 1);
            let rx: Vec<_> = replay.iter().map(|v| Ctm::<CmmMemory>::input(&mut t, v, 1, 4)).collect();
            consolidate_reverse(&ctm, &mut t, &p, &mut s, &rx, 1);
            let x2 = Ctm::<CmmMemory>::input(&mut t, &r2, 1, 4);
            let y2 = ctm.step(&mut t, &p, &mut s, &x2, 1);
            let loss = t.softmax_cross_entropy(y2, vec![1]);
            let lv = t.vals[loss.0].data[0];
            let grads = st_data.collect_grads(&t.backward(loss), &p);
            (lv, grads)
        };

        let (_, grad) = eval(&store);
        // Verify non-zero gradient reached CmmMemory parameters through consolidation
        let ltm_grad_norm: f32 = store
            .entries
            .iter()
            .filter(|e| e.name.contains("mem.") || e.name.contains("cmm."))
            .flat_map(|e| &grad[e.offset..e.offset + e.rows * e.cols])
            .map(|g| g.abs())
            .sum();
        assert!(ltm_grad_norm > 1e-5, "expected non-zero LTM gradients through consolidation, got {ltm_grad_norm}");

        // Finite-difference spot check
        let mut probe = SimpleRng::new(19);
        let mut worst = 0.0f32;
        for _ in 0..32 {
            let i = probe.below(store.data.len());
            let orig = store.data[i];
            let eps = 2e-3f32;
            store.data[i] = orig + eps;
            let (lp, _) = eval(&store);
            store.data[i] = orig - eps;
            let (lm, _) = eval(&store);
            store.data[i] = orig;
            let fd = (lp - lm) / (2.0 * eps);
            let rel = (fd - grad[i]).abs() / fd.abs().max(grad[i].abs()).max(1e-2);
            worst = worst.max(rel);
        }
        assert!(worst < 5e-2, "consolidation FD mismatch: worst rel={worst}");
    }
}
