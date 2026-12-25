//! KV cache with typestate enforcement.
//!
//! State machine: Empty → Prefilled → Decoding
//! Transitions are compile-time enforced — no runtime Option guards.
//!
//! Also stores previous-token embedding for smear mixing.

use std::marker::PhantomData;
use super::dims::*;

// ─── Typestate markers ──────────────────────────────────────

/// Cache is empty, no tokens processed.
pub struct Empty;
/// Prefill complete, KV entries populated for prompt.
pub struct Prefilled;
/// Autoregressive decoding in progress.
pub struct Decoding;

/// Per-layer KV storage.
#[derive(Debug, Clone)]
pub struct LayerKv {
    /// Key cache: [max_seq_len, kv_dim] row-major.
    pub k: Vec<f32>,
    /// Value cache: [max_seq_len, kv_dim] row-major.
    pub v: Vec<f32>,
    /// KV head dimension (num_kv_heads * head_dim).
    kv_dim: usize,
    /// Maximum sequence length.
    max_len: usize,
}

impl LayerKv {
    fn new(max_seq_len: usize, kv_dim: usize) -> Self {
        Self {
            k: vec![0.0; max_seq_len * kv_dim],
            v: vec![0.0; max_seq_len * kv_dim],
            kv_dim,
            max_len: max_seq_len,
        }
    }

    /// Write K/V for positions `start..start+seq_len`.
    pub fn write(&mut self, k_data: &[f32], v_data: &[f32], start: usize, seq_len: usize) {
        debug_assert!(start + seq_len <= self.max_len);
        let size = seq_len * self.kv_dim;
        let offset = start * self.kv_dim;
        self.k[offset..offset + size].copy_from_slice(&k_data[..size]);
        self.v[offset..offset + size].copy_from_slice(&v_data[..size]);
    }

    /// Read K for positions `0..len`.
    #[inline]
    pub fn k_slice(&self, len: usize) -> &[f32] {
        &self.k[..len * self.kv_dim]
    }

    /// Read V for positions `0..len`.
    #[inline]
    pub fn v_slice(&self, len: usize) -> &[f32] {
        &self.v[..len * self.kv_dim]
    }

    #[inline]
    pub fn kv_dim(&self) -> usize { self.kv_dim }
}

/// The KV cache, parameterized by typestate.
pub struct KvCache<State> {
    /// Per-layer K/V storage.
    pub layers: Vec<LayerKv>,
    /// Previous token's embedding (for smear). `[model_dim]`.
    pub prev_embedding: Vec<f32>,
    /// Current sequence length (number of tokens in cache).
    seq_len: usize,
    /// Max sequence length.
    max_seq_len: usize,
    _state: PhantomData<State>,
}

impl KvCache<Empty> {
    /// Allocate a new empty cache.
    pub fn new(
        num_layers: NumLayers,
        num_kv_heads: NumKvHeads,
        head_dim: HeadDim,
        model_dim: ModelDim,
        max_seq_len: SeqLen,
    ) -> Self {
        let kv_dim = num_kv_heads.get() * head_dim.get();
        let max_len = max_seq_len.get();
        let layers = (0..num_layers.get())
            .map(|_| LayerKv::new(max_len, kv_dim))
            .collect();

        Self {
            layers,
            prev_embedding: vec![0.0; model_dim.get()],
            seq_len: 0,
            max_seq_len: max_len,
            _state: PhantomData,
        }
    }

    /// Allocate cache with per-layer KV dimensions.
    /// `kv_dims[i]` = kv_dim for layer i. Supports varying head sizes.
    /// `kv_source[i]` = which layer to source KV from (for sharing).
    pub fn new_per_layer(
        kv_dims: &[usize],
        model_dim: ModelDim,
        max_seq_len: SeqLen,
    ) -> Self {
        let max_len = max_seq_len.get();
        let layers = kv_dims.iter()
            .map(|&kv_dim| LayerKv::new(max_len, kv_dim))
            .collect();

        Self {
            layers,
            prev_embedding: vec![0.0; model_dim.get()],
            seq_len: 0,
            max_seq_len: max_len,
            _state: PhantomData,
        }
    }

    /// Transition to Prefilled after processing the prompt.
    pub fn prefill(mut self, prompt_len: usize) -> KvCache<Prefilled> {
        self.seq_len = prompt_len;
        KvCache {
            layers: self.layers,
            prev_embedding: self.prev_embedding,
            seq_len: self.seq_len,
            max_seq_len: self.max_seq_len,
            _state: PhantomData,
        }
    }
}

impl KvCache<Prefilled> {
    /// Transition to Decoding mode.
    pub fn start_decode(self) -> KvCache<Decoding> {
        KvCache {
            layers: self.layers,
            prev_embedding: self.prev_embedding,
            seq_len: self.seq_len,
            max_seq_len: self.max_seq_len,
            _state: PhantomData,
        }
    }
}

impl KvCache<Decoding> {
    /// Advance by one token. Returns the position to write to.
    pub fn advance(&mut self) -> usize {
        let pos = self.seq_len;
        self.seq_len += 1;
        pos
    }

    /// Reset to empty for a new conversation.
    pub fn reset(self) -> KvCache<Empty> {
        let mut cache = KvCache {
            layers: self.layers,
            prev_embedding: self.prev_embedding,
            seq_len: 0,
            max_seq_len: self.max_seq_len,
            _state: PhantomData,
        };
        // Zero out for safety
        for layer in &mut cache.layers {
            layer.k.fill(0.0);
            layer.v.fill(0.0);
        }
        cache.prev_embedding.fill(0.0);
        cache
    }
}

/// Methods available in any state.
impl<S> KvCache<S> {
    #[inline]
    pub fn seq_len(&self) -> usize { self.seq_len }

    #[inline]
    pub fn max_seq_len(&self) -> usize { self.max_seq_len }

    /// Mutable access to a layer's KV storage.
    #[inline]
    pub fn layer_mut(&mut self, layer: usize) -> &mut LayerKv {
        &mut self.layers[layer]
    }

    /// Immutable access to a layer's KV storage.
    #[inline]
    pub fn layer(&self, layer: usize) -> &LayerKv {
        &self.layers[layer]
    }

    /// Update the previous embedding (for smear).
    pub fn set_prev_embedding(&mut self, emb: &[f32]) {
        self.prev_embedding.copy_from_slice(emb);
    }
}

/// KV-cache retention policy during LoopLM autoregressive decoding
/// (`arXiv:2510.25741 §5.4.2`, Table 14).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoopKvMode {
    /// Keep one KV cache per recurrent step (`R×` cache memory).
    Full,
    /// Keep all `R` caches during prefill, then retain only the final step's
    /// cache for decoding (`1×` cache memory, `R×` reduction).
    LastStepOnly,
}

/// Typestate-enforced KV cache across LoopLM recurrent steps.
pub struct LoopedKvCache<State> {
    pub steps: Vec<KvCache<State>>,
    pub mode: LoopKvMode,
}

impl LoopedKvCache<Empty> {
    /// Allocate `recurrent_steps.max(1)` empty per-step caches for prefill.
    pub fn new(
        recurrent_steps: usize,
        num_layers: NumLayers,
        num_kv_heads: NumKvHeads,
        head_dim: HeadDim,
        model_dim: ModelDim,
        max_seq_len: SeqLen,
        mode: LoopKvMode,
    ) -> Self {
        let r = recurrent_steps.max(1);
        let steps = (0..r)
            .map(|_| KvCache::new(num_layers, num_kv_heads, head_dim, model_dim, max_seq_len))
            .collect();
        Self { steps, mode }
    }

    /// Transition all step caches to `Prefilled` after prompt processing.
    pub fn prefill(self, prompt_len: usize) -> LoopedKvCache<Prefilled> {
        LoopedKvCache {
            steps: self.steps.into_iter().map(|c| c.prefill(prompt_len)).collect(),
            mode: self.mode,
        }
    }
}

impl LoopedKvCache<Prefilled> {
    /// Transition to `Decoding`. Under [`LoopKvMode::LastStepOnly`], drops
    /// caches `0..R-1` and retains only the final step's cache.
    pub fn start_decode(mut self) -> LoopedKvCache<Decoding> {
        let steps = match self.mode {
            LoopKvMode::Full => self.steps.into_iter().map(|c| c.start_decode()).collect(),
            LoopKvMode::LastStepOnly => {
                let last = self
                    .steps
                    .pop()
                    .expect("LoopedKvCache must contain at least one step");
                vec![last.start_decode()]
            }
        };
        LoopedKvCache {
            steps,
            mode: self.mode,
        }
    }
}

impl LoopedKvCache<Decoding> {
    /// Advance all retained caches by one token. Returns the written position.
    pub fn advance(&mut self) -> usize {
        let mut pos = 0;
        for c in &mut self.steps {
            pos = c.advance();
        }
        pos
    }
}

impl<S> LoopedKvCache<S> {
    #[inline]
    pub fn seq_len(&self) -> usize {
        self.steps.first().map_or(0, |c| c.seq_len())
    }

    #[inline]
    pub fn cache_count(&self) -> usize {
        self.steps.len()
    }
}

// ─── Hybrid KV budget & warm prefix cache ───────────────────

/// Memory budget calculator for hybrid global + sliding-window attention models.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HybridKvBudget {
    pub total_layers: usize,
    pub global_layers: usize,
    pub sliding_layers: usize,
    pub sliding_window: usize,
    pub q_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
}

impl HybridKvBudget {
    /// Bytes per token across all global attention layers (K + V).
    pub fn global_kv_bytes_per_token(&self, kv_bits: usize) -> f64 {
        let elements_per_token = (self.global_layers * self.kv_heads * self.head_dim * 2) as f64;
        elements_per_token * (kv_bits as f64 / 8.0)
    }

    /// Fixed ring-buffer bytes for all sliding-window layers at `kv_bits`.
    pub fn sliding_kv_bytes(&self, kv_bits: usize) -> f64 {
        let elements =
            (self.sliding_layers * self.sliding_window * self.kv_heads * self.head_dim * 2) as f64;
        elements * (kv_bits as f64 / 8.0)
    }

    /// Total KV cache bytes for `ctx` tokens across `slots` concurrent sequences.
    pub fn total_kv_bytes(&self, ctx: usize, kv_bits: usize, slots: usize) -> f64 {
        let global = self.global_kv_bytes_per_token(kv_bits) * (ctx as f64);
        let sliding = self.sliding_kv_bytes(kv_bits) * (slots as f64);
        global + sliding
    }
}

/// One warm KV prefix slot tracking the token prefix currently cached in that slot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefixSlot {
    pub slot_id: usize,
    pub tokens: Vec<u32>,
}

/// Warm KV prefix slot matcher for skipping static system-prompt prefill across turns.
#[derive(Debug, Default, Clone)]
pub struct PrefixCache {
    slots: Vec<PrefixSlot>,
}

impl PrefixCache {
    pub fn with_slots(num_slots: usize) -> Self {
        let slots = (0..num_slots)
            .map(|slot_id| PrefixSlot {
                slot_id,
                tokens: Vec::new(),
            })
            .collect();
        Self { slots }
    }

    /// Returns `(slot_id, matched_prefix_tokens)` for the best warm KV slot.
    pub fn best_match(&self, prompt: &[u32]) -> (usize, usize) {
        let mut best = (0, 0);
        for slot in &self.slots {
            let shared = slot
                .tokens
                .iter()
                .zip(prompt.iter())
                .take_while(|(a, b)| a == b)
                .count();
            if shared > best.1 {
                best = (slot.slot_id, shared);
            }
        }
        best
    }

    pub fn update_slot(&mut self, slot_id: usize, tokens: Vec<u32>) {
        if let Some(slot) = self.slots.iter_mut().find(|s| s.slot_id == slot_id) {
            slot.tokens = tokens;
        }
    }

    pub fn slots(&self) -> &[PrefixSlot] {
        &self.slots
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hybrid_kv_budget_matches_expected_bytes() {
        let b = HybridKvBudget {
            total_layers: 52,
            global_layers: 13,
            sliding_layers: 39,
            sliding_window: 2_048,
            q_heads: 32,
            kv_heads: 2,
            head_dim: 128,
        };
        // 13 * 2 * 128 * 2 = 6656 elements/token; at 4-bit = 3328 bytes/token
        assert_eq!(b.global_kv_bytes_per_token(4), 3328.0);
        // 39 * 2048 * 2 * 128 * 2 = 40,894,464 elements; at 4-bit = 20,447,232 bytes
        assert_eq!(b.sliding_kv_bytes(4), 20_447_232.0);
        assert_eq!(
            b.total_kv_bytes(131_072, 4, 2),
            3328.0 * 131_072.0 + 2.0 * 20_447_232.0
        );
    }

    #[test]
    fn prefix_cache_matches_longest_prefix() {
        let mut cache = PrefixCache::with_slots(2);
        assert_eq!(cache.slots().len(), 2);
        assert_eq!(cache.best_match(&[1, 2, 3]), (0, 0));
        cache.update_slot(0, vec![1, 2, 9, 9]);
        cache.update_slot(1, vec![1, 2, 3, 4, 5]);
        assert_eq!(cache.best_match(&[1, 2, 3, 4, 9]), (1, 4));
        assert_eq!(cache.best_match(&[1, 2, 9, 0]), (0, 3));
    }
}
