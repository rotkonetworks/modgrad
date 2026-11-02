//! Queen HCE-4 (`princeton-nlp/queen_hce-4`, arXiv 2610.03695) as one model in
//! our stack, CPU f32: Lc0 planes → BT5 encoder ([`crate::bt5`]) → 16 bridge
//! blocks ([`DenseXAttn`]) → their fine-tuned SmolLM3-3B decoder
//! ([`GptModel`], loaded by `modgrad_io::hf_llama`).
//!
//! Wiring, as in the release's `models/vllm/flamingo.py`:
//! * BT5 state `i` (state 0 = embedding output, 1..=15 = layer outputs, the
//!   side-to-move square order, i.e. `pov=True`) is projected once per position
//!   to the K/V of bridge block `i` ([`BoardContext`]).
//! * Bridge block `i` rewrites the residual stream right before decoder layer
//!   `2i` ([`bridge_layer`]), on every row: the whole prompt at prefill and each
//!   new row while decoding. It runs as a [`BlockPreHook`] of the decoder.
//! * The board enters only through the bridge; the prompt text is the same for
//!   every position ([`render_chat_prompt`] of `inference_config.json`'s prompt).
//!
//! Release files used: `config.json`, `model.safetensors` (bf16, widened to f32
//! exactly), `tokenizer.json`, `chat_template.jinja` (checked, then rendered by
//! [`render_chat_prompt`]), `inference_config.json`, `xattn.safetensors` (the
//! bridge, converted from `xattn.pt` without executing it), `lc0/config.json`,
//! `lc0/model.safetensors`.

use std::path::Path;

use modgrad_io::tokenizer::HfTokenizer;
use modgrad_transformer::dense_xattn::{DenseXAttnConfig, DenseXAttnStack, EncodedKv};
use modgrad_transformer::model::GptModel;
use modgrad_transformer::seq::{single_segment, BlockPreHook, LayerCache};

use crate::bt5::{Bt5Encoder, SQUARES};
use crate::encode::{lc0_planes_fen, LC0_PLANES_LEN};

/// Bridge blocks (one per BT5 state).
pub const N_BRIDGE: usize = 16;
/// Bridge attention heads (full MHA, 16 × 128).
pub const BRIDGE_HEADS: usize = 16;
/// The release's default maximum context (`inference_config.json` `max_model_len`).
pub const MAX_MODEL_LEN: usize = 2304;

/// Decoder layer that bridge block `i` runs before (`xattn_positions`:
/// "every_other_front", layers 0, 2, …, 30).
pub fn bridge_layer(block: usize) -> usize {
    2 * block
}

/// Inverse of [`bridge_layer`]: the bridge block that runs before decoder layer
/// `layer`, if any.
pub fn bridge_block_at(layer: usize) -> Option<usize> {
    (layer % 2 == 0 && layer / 2 < N_BRIDGE).then_some(layer / 2)
}

// ─── Prompt ─────────────────────────────────────────────────

/// A chat message for [`render_chat_prompt`].
#[derive(Clone, Copy, Debug)]
pub enum Message<'a> {
    User(&'a str),
    Assistant(&'a str),
}

/// Fragments of the release's `chat_template.jinja` that [`render_chat_prompt`]
/// reproduces. [`check_chat_template`] requires every one to be present, so a
/// different template is refused instead of silently mis-rendered.
const TEMPLATE_FRAGMENTS: &[&str] = &[
    r###"{{- "<|im_start|>system\n" -}}"###,
    r###"{{- "## Metadata\n\n" -}}"###,
    r###"{{- "Knowledge Cutoff Date: June 2025\n" -}}"###,
    r###"{%- set today = "14 June 2026" -%}"###,
    r###"{{- "Today Date: " ~ today ~ "\n" -}}"###,
    r###"{{- "Reasoning Mode: " + reasoning_mode + "\n\n" -}}"###,
    r###"{{- "## Custom Instructions\n\n" -}}"###,
    r###"{{- "You are a helpful AI assistant named SmolLM, trained by Hugging Face.\n\n" -}}"###,
    r###"{{ "<|im_start|>" + message.role + "\n"  + content + "<|im_end|>\n" }}"###,
    r###"{{ "<|im_start|>assistant\n" + "<think>\n\n</think>\n" + content.lstrip("\n") + "<|im_end|>\n" }}"###,
    r###"{{ "<|im_start|>assistant\n" + content.lstrip("\n") + "<|im_end|>\n" }}"###,
    r###"{{ "<|im_start|>assistant\n" + "<think>\n\n</think>\n"  }}"###,
    r###"{{ "<|im_start|>assistant\n" }}"###,
];

/// Refuse a `chat_template.jinja` that is not the one [`render_chat_prompt`]
/// implements (SmolLM3's template with the date fixed at "14 June 2026").
pub fn check_chat_template(template: &str) -> Result<(), String> {
    for f in TEMPLATE_FRAGMENTS {
        if !template.contains(f) {
            return Err(format!("chat_template.jinja: expected fragment not found: {f}"));
        }
    }
    Ok(())
}

/// The long default system text of the template's `/think` mode.
const THINK_SYSTEM: &str = "You are a helpful AI assistant named SmolLM, trained by Hugging Face. Your role as an assistant involves thoroughly exploring questions through a systematic thinking process before providing the final precise and accurate solutions. This requires engaging in a comprehensive cycle of analysis, summarizing, exploration, reassessment, reflection, backtracking, and iteration to develop well-considered thinking process. Please structure your response into two main sections: Thought and Solution using the specified format: <think> Thought section </think> Solution section. In the Thought section, detail your reasoning process in steps. Each step should include detailed considerations such as analysing questions, summarizing relevant findings, brainstorming new ideas, verifying the accuracy of the current steps, refining any errors, and revisiting previous steps. In the Solution section, based on various attempts, explorations, and reflections from the Thought section, systematically present the final solution that you deem correct. The Solution section should be logical, accurate, and concise and detail necessary steps needed to reach the conclusion.\n\n";

/// Render the release's `chat_template.jinja` (as HF `apply_chat_template`
/// does) for conversations with no system message and no tools: the branch
/// Queen's runner takes (`[{"role": "user", ...}]`, `enable_thinking=False`,
/// `add_generation_prompt=True`).
///
/// In that branch the template writes the metadata header and the default
/// custom instructions, and (as written) closes the system turn with
/// `<|im_end|>` only when tools are given, so no `<|im_end|>` follows it.
pub fn render_chat_prompt(messages: &[Message<'_>], enable_thinking: bool, add_generation_prompt: bool) -> String {
    let think = enable_thinking;
    let mut s = String::from("<|im_start|>system\n## Metadata\n\nKnowledge Cutoff Date: June 2025\nToday Date: 14 June 2026\n");
    s.push_str(if think { "Reasoning Mode: /think\n\n" } else { "Reasoning Mode: /no_think\n\n" });
    s.push_str("## Custom Instructions\n\n");
    s.push_str(if think { THINK_SYSTEM } else { "You are a helpful AI assistant named SmolLM, trained by Hugging Face.\n\n" });
    for m in messages {
        match *m {
            Message::User(c) => {
                s.push_str("<|im_start|>user\n");
                s.push_str(c);
                s.push_str("<|im_end|>\n");
            }
            Message::Assistant(c) => {
                s.push_str("<|im_start|>assistant\n");
                if !think { s.push_str("<think>\n\n</think>\n"); }
                s.push_str(c.trim_start_matches('\n'));
                s.push_str("<|im_end|>\n");
            }
        }
    }
    if add_generation_prompt {
        s.push_str("<|im_start|>assistant\n");
        if !think { s.push_str("<think>\n\n</think>\n"); }
    }
    s
}

// ─── Model ──────────────────────────────────────────────────

/// One position's bridge context: K/V of every bridge block, from BT5 state `i`.
pub struct BoardContext {
    pub kv: Vec<EncodedKv>,
}

/// The assembled model. Host RAM ≈ 12.3 GB (decoder) + 1.9 GB (bridge) +
/// 0.95 GB (BT5) in f32.
pub struct Queen {
    pub encoder: Bt5Encoder,
    pub bridge: DenseXAttnStack,
    pub decoder: GptModel,
    pub tokenizer: HfTokenizer,
    /// `inference_config.json` `prompt` (the user message for every position).
    pub prompt: String,
    /// `<|im_end|>`: the stop token.
    pub im_end: u32,
}

impl Queen {
    /// Load a release directory (`queen_hce-4/`). `max_seq` bounds prompt +
    /// generation (RoPE tables); the release uses [`MAX_MODEL_LEN`].
    pub fn load(dir: impl AsRef<Path>, max_seq: usize) -> Result<Self, String> {
        let dir = dir.as_ref();
        let read = |name: &str| std::fs::read_to_string(dir.join(name)).map_err(|e| format!("{name}: {e}"));
        check_chat_template(&read("chat_template.jinja")?)?;
        let icfg: serde_json::Value = serde_json::from_str(&read("inference_config.json")?).map_err(|e| format!("inference_config.json: {e}"))?;
        let prompt = icfg["prompt"].as_str().ok_or("inference_config.json: no prompt")?.to_string();
        let tokenizer = HfTokenizer::from_file(dir.join("tokenizer.json").to_str().ok_or("path")?).map_err(|e| e.to_string())?;
        let im_end = tokenizer.inner().token_to_id("<|im_end|>").ok_or("tokenizer: no <|im_end|>")?;
        let encoder = Bt5Encoder::load_dir(dir.join("lc0"))?;
        let decoder = modgrad_io::hf_llama::load_hf_llama_family(dir, max_seq, None).map_err(|e| e.to_string())?;
        let dec_dim = decoder.config.model_dim.get();
        if decoder.blocks.len() < bridge_layer(N_BRIDGE - 1) + 1 {
            return Err(format!("decoder has {} layers, bridge needs {}", decoder.blocks.len(), bridge_layer(N_BRIDGE - 1) + 1));
        }
        let cfg = DenseXAttnConfig::new(dec_dim, encoder.cfg.hidden, BRIDGE_HEADS, BRIDGE_HEADS);
        let bridge = DenseXAttnStack::load_safetensors(dir.join("xattn.safetensors"), cfg, N_BRIDGE)?;
        if encoder.cfg.num_states() != N_BRIDGE {
            return Err(format!("BT5 gives {} states, bridge has {N_BRIDGE} blocks", encoder.cfg.num_states()));
        }
        Ok(Self { encoder, bridge, decoder, tokenizer, prompt, im_end })
    }

    /// Token ids of the runner's prompt for `user` (no BOS: the template has
    /// none and `apply_chat_template` adds no special tokens).
    pub fn prompt_ids(&self, user: &str) -> Result<Vec<u32>, String> {
        let text = render_chat_prompt(&[Message::User(user)], false, true);
        self.tokenizer.encode(&text).map_err(|e| e.to_string())
    }

    /// BT5 states for positions given as (FEN, prior FENs oldest first, current
    /// excluded): Queen's `--history` form. `[n][16][64][1024]`.
    pub fn board_states(&self, positions: &[(&str, &[&str])]) -> Result<Vec<f32>, String> {
        let mut planes = Vec::with_capacity(positions.len() * LC0_PLANES_LEN);
        for (fen, hist) in positions {
            planes.extend(lc0_planes_fen(fen, hist)?);
        }
        Ok(self.encoder.forward_states(&planes, positions.len()))
    }

    /// Bridge K/V for one position's states (`[16][64][1024]`).
    pub fn board_context(&self, states: &[f32]) -> BoardContext {
        let per = SQUARES * self.encoder.cfg.hidden;
        assert_eq!(states.len(), N_BRIDGE * per, "board_context: states shape");
        BoardContext {
            kv: self.bridge.blocks.iter().enumerate().map(|(i, b)| b.encode_kv(&states[i * per..(i + 1) * per], SQUARES)).collect(),
        }
    }

    /// The bridge as a decoder pre-hook for `ctx`: before layer `2i`, block `i`
    /// updates every row passed in.
    pub fn bridge_hook<'a>(&'a self, ctx: &'a BoardContext) -> impl FnMut(usize, &mut [f32]) + 'a {
        let d = self.decoder.config.model_dim.get();
        move |layer: usize, h: &mut [f32]| {
            if let Some(i) = bridge_block_at(layer) {
                self.bridge.blocks[i].forward(h, h.len() / d, &ctx.kv[i]);
            }
        }
    }

    /// Full forward of `tokens` (one sequence, positions from 0) conditioned on
    /// `ctx`; logits `[rows.len() × vocab]` at `rows`.
    pub fn forward_logits(&self, ctx: &BoardContext, tokens: &[u32], rows: &[usize]) -> Vec<f32> {
        let m = &self.decoder;
        let mut h = m.embed_seq(tokens);
        let mut hook = self.bridge_hook(ctx);
        m.forward_blocks_seq_hooked(&mut h, &single_segment(tokens.len()), 0..m.blocks.len(), None,
            Some(&mut hook as &mut BlockPreHook<'_>));
        m.logits_rows(&h, rows).0
    }

    /// Empty per-layer KV caches for [`Self::extend`].
    pub fn new_cache(&self) -> Vec<LayerCache> {
        vec![LayerCache::default(); self.decoder.blocks.len()]
    }

    /// Incremental forward: append `tokens` after what `cache` holds (prefill
    /// with an empty cache, then one token per decode step) and return the
    /// logits at the last new row (`[vocab]`). Equals [`Self::forward_logits`]
    /// over the whole sequence (the bridge is row-wise, so applying it to the
    /// new rows only is exact).
    pub fn extend(&self, ctx: &BoardContext, cache: &mut [LayerCache], tokens: &[u32]) -> Vec<f32> {
        assert!(!tokens.is_empty(), "extend: no tokens");
        let m = &self.decoder;
        assert_eq!(cache.len(), m.blocks.len(), "extend: cache per layer");
        let mut h = m.embed_seq(tokens);
        let mut hook = self.bridge_hook(ctx);
        for (li, b) in m.blocks.iter().enumerate() {
            hook(li, &mut h);
            b.forward_incremental(&mut h, &m.rope, &m.lambdas, &mut cache[li], None);
        }
        m.logits_rows(&h, &[tokens.len() - 1]).0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bridge_schedule() {
        let layers: Vec<usize> = (0..36).filter(|&l| bridge_block_at(l).is_some()).collect();
        assert_eq!(layers, (0..16).map(bridge_layer).collect::<Vec<_>>());
        assert_eq!(bridge_block_at(30), Some(15));
        assert_eq!(bridge_block_at(32), None);
        assert_eq!(bridge_block_at(3), None);
    }

    /// The runner's form. The expected string is HF `apply_chat_template`'s
    /// output for the release template with content "hi" (transformers 5.7,
    /// `enable_thinking=False`, `add_generation_prompt=True`).
    #[test]
    fn render_runner_prompt() {
        let s = render_chat_prompt(&[Message::User("hi")], false, true);
        assert_eq!(s, "<|im_start|>system\n## Metadata\n\nKnowledge Cutoff Date: June 2025\nToday Date: 14 June 2026\nReasoning Mode: /no_think\n\n## Custom Instructions\n\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face.\n\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n");
    }

    #[test]
    fn release_template_accepted() {
        let p = std::path::PathBuf::from(std::env::var("HOME").unwrap_or_default()).join("rotko/queen-work/hf/queen_hce-4/chat_template.jinja");
        let Ok(t) = std::fs::read_to_string(&p) else { eprintln!("SKIP: {} not found", p.display()); return };
        check_chat_template(&t).unwrap();
        assert!(check_chat_template(&t.replace("14 June 2026", "1 May 2026")).is_err());
    }
}
