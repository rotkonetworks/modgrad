//! Prompting a frozen LM through a CTM (ctm-lm.md §16). What is said is
//! perceived chunk by chunk: the LM's lower blocks turn a chunk into its own
//! states at `layer`, the [`Brain`] ticks over them and carries its state
//! (and CMM bank) from chunk to chunk, and its slots enter the LM's upper
//! blocks as a K/V prefix through each block's own wk/wv (the moment K/V read
//! that the LM reads untrained, E11). The LM's own context holds only the
//! current prompt; everything earlier reaches it through the brain.
//!
//! With the pointer write the slots are blends of states the LM produced,
//! so an untrained brain already hands the LM something it can read.

use std::sync::Arc;

use modgrad_autograd::{Eager, Ops, Tensor};
use modgrad_compute::neuron::SimpleRng;
use modgrad_ctm::cmm::{ParamStore, WorkingMemory};

use crate::brain::{Brain, BrainConfig, BrainState};
use crate::kv_read::MomentKvRead;
use crate::lm::{FrozenLm, LmInputs};

#[derive(Debug, Clone, Copy)]
pub struct RiderConfig {
    /// The LM block whose output the brain perceives (and whose upper
    /// blocks read the slots).
    pub layer: usize,
    /// Tokens per perceived chunk.
    pub chunk: usize,
    /// CTM ticks per chunk.
    pub ticks: usize,
}

/// The brain the C1–C4 rider runs were trained with (bench
/// `c1_rider_train`): pointer + persistent slots, gate bias −2, temperature
/// 0.1, core width growing with the slot count. A saved parameter store only
/// loads into this config (and the build seed it was trained with).
pub fn chat_brain(d_lm: usize, slots: usize) -> BrainConfig {
    BrainConfig {
        d_lm, heads: 4, d_head: 32, n_action: 64, slots, pairs_per_slot: 16, slot_rank: 16,
        persist: true, gate_bias: -2.0, pointer: true, ptr_dim: 32, ptr_temp: 0.1, ptr_keep: false,
        core: modgrad_ctm::cmm::CtmCoreConfig { d_in: 64, d: (8 * slots).max(128), m_s: 4, nlm_hidden: 8, n_sync: 8, out_dims: 1, syn_depth: 1 },
    }
}

/// Everything that rebuilds a trained rider around its saved parameter
/// store (`rider.json` beside `brain.bin`): the store holds values only,
/// and the build seed fixes the sync pairings, which are not parameters.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RiderSpec {
    pub model: String,
    pub layer: usize,
    pub chunk: usize,
    pub ticks: usize,
    pub slots: usize,
    /// CTM core width.
    pub core: usize,
    /// CMM bank rows (`m_l`).
    pub bank: usize,
    pub seed: u64,
    /// The keep write ([`BrainConfig::ptr_keep`]; C11).
    #[serde(default)]
    pub keep: bool,
}

impl RiderSpec {
    /// C4's brain (bench `c1_rider_train`, 32 slots, seed 0).
    pub fn c4() -> Self {
        RiderSpec { model: "HuggingFaceTB/SmolLM2-360M".into(), layer: 22, chunk: 32, ticks: 4, slots: 32, core: 256, bank: 8, seed: 0xC1, keep: false }
    }
    pub fn brain(&self, d_lm: usize) -> BrainConfig {
        let mut b = chat_brain(d_lm, self.slots);
        b.core.d = self.core;
        b.ptr_keep = self.keep;
        b
    }
    pub fn memory(&self) -> modgrad_ctm::cmm::CmmConfig {
        modgrad_ctm::cmm::CmmConfig { m_l: self.bank, blocks: 1, heads: 4, ..Default::default() }
    }
    pub fn rider(&self) -> RiderConfig { RiderConfig { layer: self.layer, chunk: self.chunk, ticks: self.ticks } }
}

/// What one perceived chunk did: its tokens and, per slot, the pointer
/// attention over the chunk's rows (empty without the pointer write).
#[derive(Debug, Clone)]
pub struct ChunkTrace { pub tokens: Vec<u32>, pub ptr_att: Vec<Vec<f32>>, pub gate: Vec<f32> }

pub struct Rider<'a, M: WorkingMemory> {
    pub lm: &'a FrozenLm,
    pub brain: Brain<M>,
    pub store: ParamStore,
    pub cfg: RiderConfig,
    /// Off: the LM runs exactly as without the brain (no prefix).
    pub enabled: bool,
    read: MomentKvRead,
    state: BrainState<Tensor, M>,
    slots: Vec<f32>,
    /// Heard tokens not yet a whole chunk ([`Rider::hear`]).
    pending: Vec<u32>,
}

impl<'a, M: WorkingMemory> Rider<'a, M> {
    pub fn new(lm: &'a FrozenLm, brain_cfg: BrainConfig, mem_cfg: &M::Config, cfg: RiderConfig, seed: u64) -> Self {
        assert_eq!(brain_cfg.d_lm, lm.model.config.model_dim.get(), "brain width must be the LM's model dim");
        assert!(cfg.layer + 1 < lm.model.blocks.len(), "no upper blocks above layer {}", cfg.layer);
        let mut rng = SimpleRng::new(seed);
        let mut store = ParamStore::new();
        let brain = Brain::<M>::build(brain_cfg, mem_cfg, &mut store, &mut rng);
        let read = MomentKvRead::from_model(&lm.model, cfg.layer);
        let mut e = Eager;
        let p = store.lift(&mut e);
        let st = brain.init(&mut e, &p, 1);
        let state = brain.to_host(&e, &st);
        Rider { lm, brain, store, cfg, enabled: true, read, state, slots: Vec::new(), pending: Vec::new() }
    }

    /// Forget everything: fresh brain state, no slots.
    pub fn reset(&mut self) {
        let mut e = Eager;
        let p = self.store.lift(&mut e);
        let st = self.brain.init(&mut e, &p, 1);
        self.state = self.brain.to_host(&e, &st);
        self.slots.clear();
        self.pending.clear();
    }

    /// Perceive `toks`, chunk by chunk.
    pub fn perceive(&mut self, toks: &[u32]) -> Vec<ChunkTrace> {
        let d = self.brain.cfg.d_lm;
        let m = self.brain.cfg.slots;
        let mut out = Vec::new();
        for chunk in toks.chunks(self.cfg.chunk.max(1)) {
            let h = self.lm.token_hidden(chunk, self.cfg.layer);
            let n = chunk.len();
            let mut e = Eager;
            let p = self.store.lift(&mut e);
            let mut st = self.brain.lift_state(&mut e, &p, &self.state);
            let x = e.constant(Tensor::from_slice(&h, n, d));
            let co = self.brain.chunk_out(&mut e, &p, &mut st, &x, 1, n, self.cfg.ticks);
            self.slots = e.to_tensor(&co.slots).data;
            self.state = self.brain.to_host(&e, &st);
            let ptr_att: Vec<Vec<f32>> = co.ptr_att.map(|a| e.to_tensor(&a).data.chunks(n).map(|r| r.to_vec()).collect()).unwrap_or_default();
            let gate = co.gate.map(|g| e.to_tensor(&g).data).unwrap_or_default();
            debug_assert!(ptr_att.is_empty() || ptr_att.len() == m);
            out.push(ChunkTrace { tokens: chunk.to_vec(), ptr_att, gate });
        }
        out
    }

    /// Hear `toks` as part of one stream: the brain perceives whole chunks
    /// wherever they fall, so lines and replies of any length reach it in
    /// the chunks it was trained on (a persistent slot is set by the first
    /// chunk, so a lone short first line would otherwise fill every slot).
    /// The rest waits in [`Rider::pending`] for more or for [`Rider::flush`].
    pub fn hear(&mut self, toks: &[u32]) -> Vec<ChunkTrace> {
        self.pending.extend_from_slice(toks);
        let c = self.cfg.chunk.max(1);
        let whole = self.pending.len() / c * c;
        if whole == 0 { return Vec::new(); }
        let ready: Vec<u32> = self.pending.drain(..whole).collect();
        self.perceive(&ready)
    }

    /// Perceive what is pending as a last, shorter chunk.
    pub fn flush(&mut self) -> Vec<ChunkTrace> {
        let rest = std::mem::take(&mut self.pending);
        if rest.is_empty() { Vec::new() } else { self.perceive(&rest) }
    }

    /// Heard tokens the brain has not perceived yet (less than a chunk).
    pub fn pending(&self) -> &[u32] { &self.pending }

    /// The current slots, `[M × d_lm]` (empty before anything is perceived).
    pub fn slots(&self) -> &[f32] { &self.slots }

    /// What the LM reads from the brain now: the slots as a K/V prefix of
    /// its upper blocks, or nothing when disabled or empty.
    pub fn inputs(&self) -> LmInputs {
        if !self.enabled || self.slots.is_empty() { return LmInputs::default(); }
        LmInputs { kv_prefix: Some(Arc::new(self.read.prepare(&self.slots))), ..Default::default() }
    }

    /// One exchange: the LM answers the prompt from the slots plus the
    /// heard tail the brain has not perceived yet (under a chunk, so the
    /// LM's own context never holds more than the last few words), then
    /// the prompt and the answer are heard.
    pub fn respond(&mut self, prompt: &str, max_new: usize, stop: &str) -> (String, Vec<ChunkTrace>) {
        let p = self.lm.encode(prompt);
        let ctx: Vec<u32> = self.pending.iter().chain(&p).copied().collect();
        let answer = self.lm.generate(&ctx, &self.inputs(), max_new, &self.lm.encode(stop));
        let mut trace = self.hear(&p);
        let a = self.lm.encode(&format!(" {}\n", answer.trim()));
        trace.extend(self.hear(&a));
        (answer, trace)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use modgrad_ctm::cmm::{CtmCoreConfig, NoMemory};

    fn tiny_lm() -> FrozenLm { crate::lm::tiny_lm(7) }

    fn cfg(d_lm: usize) -> BrainConfig {
        BrainConfig {
            d_lm, heads: 2, d_head: 4, n_action: 8, slots: 2, pairs_per_slot: 4, slot_rank: 3,
            persist: false, gate_bias: 0.0, pointer: true, ptr_dim: 4, ptr_temp: 0.0, ptr_keep: false,
            core: CtmCoreConfig { d_in: 6, d: 8, m_s: 3, nlm_hidden: 2, n_sync: 2, out_dims: 1, syn_depth: 1 },
        }
    }

    /// Heard text reaches the brain in whole chunks however it is split,
    /// and a flush perceives the rest: the same slots as perceiving it whole.
    #[test]
    fn hearing_in_pieces_is_perceiving_whole() {
        let lm = tiny_lm();
        let d = lm.model.config.model_dim.get();
        let toks: Vec<u32> = (0..11).map(|i| (i * 7 + 3) % 50).collect();
        let mut whole: Rider<NoMemory> = Rider::new(&lm, cfg(d), &(), RiderConfig { layer: 0, chunk: 4, ticks: 2 }, 3);
        whole.perceive(&toks);
        let mut heard: Rider<NoMemory> = Rider::new(&lm, cfg(d), &(), RiderConfig { layer: 0, chunk: 4, ticks: 2 }, 3);
        for piece in [&toks[..1], &toks[1..6], &toks[6..7], &toks[7..]] { heard.hear(piece); }
        assert_eq!(heard.pending().len(), 3);
        heard.flush();
        assert!(heard.pending().is_empty());
        assert_eq!(whole.slots(), heard.slots());
    }

    /// Disabled, the LM reads nothing from the brain: identical inputs.
    #[test]
    fn disabled_rider_is_the_plain_model() {
        let lm = tiny_lm();
        let d = lm.model.config.model_dim.get();
        let mut r: Rider<NoMemory> = Rider::new(&lm, cfg(d), &(), RiderConfig { layer: 0, chunk: 4, ticks: 2 }, 1);
        r.perceive(&[1, 2, 3, 4, 5, 6, 7]);
        r.enabled = false;
        let i = r.inputs();
        assert!(i.kv_prefix.is_none() && i.prefix.is_empty());
    }

    /// Enabled, every upper block gets M prefix rows; the state stays the
    /// same size however much is perceived.
    #[test]
    fn slots_reach_every_upper_block() {
        let lm = tiny_lm();
        let d = lm.model.config.model_dim.get();
        let mut r: Rider<NoMemory> = Rider::new(&lm, cfg(d), &(), RiderConfig { layer: 0, chunk: 3, ticks: 2 }, 2);
        let t = r.perceive(&[3, 1, 4, 1, 5, 9, 2, 6]);
        assert_eq!(t.len(), 3);
        assert!(t.iter().all(|c| c.ptr_att.len() == 2 && c.ptr_att.iter().all(|a| (a.iter().sum::<f32>() - 1.0).abs() < 1e-4)));
        let pre = r.inputs().kv_prefix.unwrap();
        assert_eq!(pre.len(), lm.model.blocks.len() - 1);
        assert!(r.slots().iter().all(|v| v.is_finite()) && r.slots().len() == 2 * d);
    }
}
