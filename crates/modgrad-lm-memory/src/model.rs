//! What the memory needs from a frozen model: white-box access to its own
//! states (hidden rows, pooled facets, per-layer K/V, moments in a live
//! conversation) and the ability to score and generate with memory inputs.
//! The agent and its stages take `&dyn MemoryModel`, so any backend that
//! can expose these plugs in; [`FrozenLm`] (a `GptModel` + tokenizer) is the
//! implementation every benchmark so far has used. A chat-level server
//! (`modgrad-serve::LanguageModel`) sits on top of an agent, not under it.

use crate::lm::{FrozenLm, LayerKv, LmInputs, NopeLayer};
use crate::moments::Moment;

pub trait MemoryModel {
    /// Names the weights (episode stores and moments refuse other models).
    fn name(&self) -> &str;
    fn model_dim(&self) -> usize;
    fn num_layers(&self) -> usize;
    fn encode(&self, text: &str) -> Vec<u32>;
    fn decode(&self, toks: &[u32]) -> String;
    /// Mean hidden state after block `layer` (`layer + 1` blocks run).
    fn pooled_hidden(&self, toks: &[u32], layer: usize) -> Vec<f32>;
    /// Per-token hidden states after block `layer`, `[toks × d]` flat.
    fn token_hidden(&self, toks: &[u32], layer: usize) -> Vec<f32>;
    /// K/V of `toks` at NoPE `layers`.
    fn capture_kv(&self, toks: &[u32], layers: &[NopeLayer]) -> Vec<LayerKv>;
    /// The moments (rows after block `layer`) of a conversation's turns,
    /// each taken in its live context after `header`.
    fn capture_moments(&self, layer: usize, header: &str, turns: &[String]) -> Vec<Moment>;
    /// Mean log-probability of each continuation after `prompt`, with memory.
    fn score(&self, prompt: &[u32], continuations: &[Vec<u32>], inputs: &LmInputs) -> Vec<f32>;
    /// Greedy continuation of `prompt` with memory, up to `max_new` tokens or `stop`.
    fn generate(&self, prompt: &[u32], inputs: &LmInputs, max_new: usize, stop: &[u32]) -> String;
}

impl MemoryModel for FrozenLm {
    fn name(&self) -> &str { &self.name }
    fn model_dim(&self) -> usize { self.model.config.model_dim.get() }
    fn num_layers(&self) -> usize { self.model.blocks.len() }
    fn encode(&self, text: &str) -> Vec<u32> { FrozenLm::encode(self, text) }
    fn decode(&self, toks: &[u32]) -> String { self.tok.decode(toks).unwrap_or_default() }
    fn pooled_hidden(&self, toks: &[u32], layer: usize) -> Vec<f32> { FrozenLm::pooled_hidden(self, toks, layer) }
    fn token_hidden(&self, toks: &[u32], layer: usize) -> Vec<f32> { FrozenLm::token_hidden(self, toks, layer) }
    fn capture_kv(&self, toks: &[u32], layers: &[NopeLayer]) -> Vec<LayerKv> { FrozenLm::capture_kv(self, toks, layers) }
    fn capture_moments(&self, layer: usize, header: &str, turns: &[String]) -> Vec<Moment> { crate::moments::capture_session(self, layer, header, turns) }
    fn score(&self, prompt: &[u32], continuations: &[Vec<u32>], inputs: &LmInputs) -> Vec<f32> { FrozenLm::score(self, prompt, continuations, inputs) }
    fn generate(&self, prompt: &[u32], inputs: &LmInputs, max_new: usize, stop: &[u32]) -> String { FrozenLm::generate(self, prompt, inputs, max_new, stop) }
}
