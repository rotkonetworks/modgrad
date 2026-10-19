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
        Rider { lm, brain, store, cfg, enabled: true, read, state, slots: Vec::new() }
    }

    /// Forget everything: fresh brain state, no slots.
    pub fn reset(&mut self) {
        let mut e = Eager;
        let p = self.store.lift(&mut e);
        let st = self.brain.init(&mut e, &p, 1);
        self.state = self.brain.to_host(&e, &st);
        self.slots.clear();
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

    /// The current slots, `[M × d_lm]` (empty before anything is perceived).
    pub fn slots(&self) -> &[f32] { &self.slots }

    /// What the LM reads from the brain now: the slots as a K/V prefix of
    /// its upper blocks, or nothing when disabled or empty.
    pub fn inputs(&self) -> LmInputs {
        if !self.enabled || self.slots.is_empty() { return LmInputs::default(); }
        LmInputs { kv_prefix: Some(Arc::new(self.read.prepare(&self.slots))), ..Default::default() }
    }

    /// One exchange: perceive the prompt, let the LM answer it with the
    /// brain's slots, then perceive the answer too (it is lived as well).
    pub fn respond(&mut self, prompt: &str, max_new: usize, stop: &str) -> (String, Vec<ChunkTrace>) {
        let p = self.lm.encode(prompt);
        let mut trace = self.perceive(&p);
        let answer = self.lm.generate(&p, &self.inputs(), max_new, &self.lm.encode(stop));
        let a = self.lm.encode(answer.trim());
        if !a.is_empty() { trace.extend(self.perceive(&a)); }
        (answer, trace)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use modgrad_ctm::cmm::{CtmCoreConfig, NoMemory};
    use modgrad_transformer::seq::tiny_llama_model;

    /// The tiny model with a word-level tokenizer; these tests feed token
    /// ids directly, the tokenizer only completes the type.
    fn tiny_lm() -> FrozenLm {
        let model = tiny_llama_model(7);
        let json = r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,
            "pre_tokenizer":{"type":"Whitespace"},"post_processor":null,"decoder":null,
            "model":{"type":"WordLevel","vocab":{"[UNK]":0,"a":1,"b":2},"unk_token":"[UNK]"}}"#;
        static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n = N.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let path = std::env::temp_dir().join(format!("rider_tok_{}_{n}.json", std::process::id()));
        std::fs::write(&path, json).unwrap();
        let tok = modgrad_io::tokenizer::HfTokenizer::from_file(path.to_str().unwrap()).unwrap();
        FrozenLm { model, tok, name: "tiny".into() }
    }

    fn cfg(d_lm: usize) -> BrainConfig {
        BrainConfig {
            d_lm, heads: 2, d_head: 4, n_action: 8, slots: 2, pairs_per_slot: 4, slot_rank: 3,
            persist: false, gate_bias: 0.0, pointer: true, ptr_dim: 4, ptr_temp: 0.0,
            core: CtmCoreConfig { d_in: 6, d: 8, m_s: 3, nlm_hidden: 2, n_sync: 2, out_dims: 1 },
        }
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
