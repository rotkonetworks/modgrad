//! The memory behind a chat server: [`MemoryChat`] implements
//! `modgrad_serve::LanguageModel`, so any frontend the server speaks (REST,
//! the Anthropic Messages API, MCP) talks to a model that remembers. Each
//! reply recalls for the newest user message ([`Agent::recall_relevant`]),
//! what the [`Relevance`] gate admits reaches the model through a
//! [`ReadPath`] (nothing admitted: no memory at all), and the exchange is then
//! stored with the environment's stamp and persisted.

use modgrad_memory::episode::Stamp;
use modgrad_serve::{ChatMessage, Generation, LanguageModel, Role};

use crate::agent::Agent;
use crate::model::MemoryModel;
use crate::read::ReadPath;
use crate::recall::Relevance;

pub struct MemoryChat<'a> {
    pub agent: Agent<'a>,
    pub lm: &'a dyn MemoryModel,
    pub read: Box<dyn ReadPath + 'a>,
    /// Episodes recalled per reply.
    pub k: usize,
    /// Which recalled episodes are relevant enough to inject.
    pub relevance: Box<dyn Relevance + 'a>,
    /// The environment's time and place for what is observed now.
    pub now: Box<dyn Fn() -> Stamp + 'a>,
    /// Messages → prompt text (the model's chat template).
    pub template: Box<dyn Fn(&[ChatMessage]) -> String + 'a>,
    /// Stop generation at this text (encoded once per reply).
    pub stop: String,
    pub context_len: usize,
}

/// A plain template: "User: …\nAssistant: …\n", ending with "Assistant:".
pub fn plain_template(messages: &[ChatMessage]) -> String {
    let mut s = String::new();
    for m in messages {
        let who = match m.role { Role::System => "System", Role::User => "User", Role::Assistant => "Assistant" };
        s.push_str(&format!("{who}: {}\n", m.content));
    }
    s.push_str("Assistant:");
    s
}

impl LanguageModel for MemoryChat<'_> {
    fn name(&self) -> &str { self.lm.name() }
    fn context_len(&self) -> usize { self.context_len }
    fn generate(&mut self, messages: &[ChatMessage], max_tokens: usize, wrap: bool,
                on_delta: &mut dyn FnMut(&str)) -> Result<Generation, String> {
        let query = messages.iter().rev().find(|m| m.role == Role::User).map(|m| m.content.clone()).ok_or("no user message")?;
        let t0 = std::time::Instant::now();
        let ids = self.agent.recall_relevant(&query, self.k, self.relevance.as_ref());
        let inputs = self.read.inputs_for(self.lm, &self.agent.recalled(&ids), &query);
        let prompt_text = if wrap { (self.template)(messages) } else { query.clone() };
        let prompt = self.lm.encode(&prompt_text);
        let answer = self.lm.generate(&prompt, &inputs, max_tokens, &self.lm.encode(&self.stop));
        on_delta(&answer);
        let stamp = (self.now)();
        self.agent.observe_at(&query, stamp.clone());
        if !answer.trim().is_empty() { self.agent.observe_at(answer.trim(), stamp); }
        self.agent.save()?;
        let output_tokens = self.lm.encode(&answer).len();
        Ok(Generation { answer, thinking: String::new(), prompt_tokens: prompt.len(), output_tokens,
            tok_per_s: output_tokens as f64 / t0.elapsed().as_secs_f64().max(1e-9) })
    }
}
