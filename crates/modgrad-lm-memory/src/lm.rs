//! The frozen language model and the tap points memory uses.

use modgrad_io::tokenizer::HfTokenizer;
use modgrad_transformer::model::GptModel;
use modgrad_transformer::overlay::WeightOverlay;
use modgrad_transformer::seq::{KvCapture, LayerCache, MemKv, MemPrefix, Segment};

/// A layer without positional encoding: the only kind of layer stored keys
/// may be injected into (they carry no position). Constructed only after
/// checking the model's config, so a RoPE layer can't be named here.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct NopeLayer(usize);

#[derive(Debug, Clone, PartialEq)]
pub enum TapError { OutOfRange { layer: usize, layers: usize }, UsesRope(usize) }

impl std::fmt::Display for TapError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { write!(f, "{self:?}") }
}
impl std::error::Error for TapError {}

impl NopeLayer {
    pub fn new(model: &GptModel, layer: usize) -> Result<Self, TapError> {
        let n = model.blocks.len();
        if layer >= n { return Err(TapError::OutOfRange { layer, layers: n }); }
        if model.blocks[layer].attn.use_rope { return Err(TapError::UsesRope(layer)); }
        Ok(NopeLayer(layer))
    }

    /// Every NoPE layer at or above `from`.
    pub fn all_from(model: &GptModel, from: usize) -> Vec<NopeLayer> {
        (from..model.blocks.len()).filter_map(|l| NopeLayer::new(model, l).ok()).collect()
    }

    pub fn index(self) -> usize { self.0 }
}

/// How much past the KV cache keeps (docs/design/llm-memory.md §0b).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CachePolicy {
    /// Keep everything (upper bound).
    Full,
    /// Keep the last `W` rows in every layer (lower bound).
    Window(usize),
    /// Last `window` rows everywhere, plus the `heavy` most-attended older
    /// rows at NoPE layers (training-free compressed past, H2O-style, read by
    /// the model's own attention).
    WindowHeavy { window: usize, heavy: usize },
}

/// Stored K/V for one piece of text at one NoPE layer.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct LayerKv { pub layer: usize, pub keys: Vec<f32>, pub values: Vec<f32>, pub rows: usize }

/// What the frozen model reads besides its prompt.
#[derive(Debug, Clone, Default)]
pub struct LmInputs {
    /// Tokens prepended to every scored sequence (text read).
    pub prefix: Vec<u32>,
    /// Memory K/V per NoPE layer (K/V read). Rows of all recalled items are
    /// concatenated per layer.
    pub kv: Vec<LayerKv>,
    /// Residual-stream reinstatement: `(layer, vector)` added to every row
    /// after block `layer` (a stored past state blended into the present).
    pub steer: Vec<(usize, Vec<f32>)>,
    /// Episodic FFN neurons, applied after their block (§0d).
    pub episodic: Option<std::sync::Arc<crate::neurons::EpisodicLayer>>,
    /// Trained memory read (§0e) over prepared episode states.
    pub adapter: Option<std::sync::Arc<(crate::adapter::MemoryAdapter, crate::adapter::PreparedMemory)>>,
    /// Moment K/V read (§14): per read layer, (layer, keys, values) of the
    /// memory prefix, from `MomentKvRead::prepare`.
    pub kv_prefix: Option<std::sync::Arc<Vec<(usize, Vec<f32>, Vec<f32>)>>>,
    /// Logit bias on the `kv_prefix` rows (a gate; 0 = none). Scoring only.
    pub kv_bias: f32,
    /// Per read layer, a further logit bias on its `kv_prefix` rows (a
    /// learned gate, `kv_read::KvGate`); layers not listed get none.
    /// Scoring only.
    pub kv_layer_bias: Vec<(usize, f32)>,
    /// Additive ΔW on block projections (the plastic tier). Seq path only:
    /// scoring and taps; generation asserts it absent.
    pub overlay: Option<std::sync::Arc<WeightOverlay>>,
}

pub struct FrozenLm {
    pub model: GptModel,
    pub tok: HfTokenizer,
    pub name: String,
}

impl FrozenLm {
    pub fn encode(&self, text: &str) -> Vec<u32> { self.tok.encode(text).expect("tokenize") }

    fn kv_dim(&self) -> usize {
        let (_, nkv, hd) = self.model.blocks[0].attn.head_dims();
        nkv * hd
    }

    /// Run the blocks `0..=last` over `segs` of `h`, injecting `inputs.kv` at
    /// its layers and capturing K/V at `capture_at` layers; `tap` sees (and may
    /// edit) `h` after each block, memory applied.
    #[allow(clippy::too_many_arguments)]
    fn run(&self, h: &mut [f32], segs: &[Segment], last: usize, inputs: &LmInputs,
           capture_at: &[NopeLayer], captured: &mut Vec<LayerKv>, tap: &mut dyn FnMut(usize, &mut [f32])) {
        let kvd = self.kv_dim();
        let ov = inputs.overlay.as_deref();
        for (i, blk) in self.model.blocks.iter().enumerate().take(last + 1) {
            let mem = inputs.kv.iter().find(|m| m.layer == i)
                .map(|m| { debug_assert_eq!(m.keys.len(), m.rows * kvd); MemKv { keys: &m.keys, values: &m.values, n: m.rows } });
            let prefix = inputs.kv_prefix.as_ref().and_then(|p| p.iter().find(|(l, _, _)| *l == i));
            if let Some((_, k, v)) = prefix.filter(|(_, k, _)| !k.is_empty()) {
                assert!(mem.is_none() && !capture_at.iter().any(|c| c.index() == i), "kv prefix and NoPE memory/capture on one layer");
                blk.forward_seq_prefix_overlaid(h, segs, &self.model.rope, &self.model.lambdas,
                    MemPrefix { keys: k, values: v, n: k.len() / kvd,
                        bias: inputs.kv_bias + inputs.kv_layer_bias.iter().find(|(l, _)| *l == i).map_or(0.0, |x| x.1) }, ov, None);
            } else if capture_at.iter().any(|c| c.index() == i) {
                let mut cap = KvCapture::default();
                blk.forward_seq_mem_overlaid(h, segs, &self.model.rope, &self.model.lambdas, mem, Some(&mut cap), ov, None);
                captured.push(LayerKv { layer: i, keys: cap.keys, values: cap.values, rows: cap.rows });
            } else {
                blk.forward_seq_mem_overlaid(h, segs, &self.model.rope, &self.model.lambdas, mem, None, ov, None);
            }
            if let Some(ep) = inputs.episodic.as_ref().filter(|ep| ep.layer == i) { ep.apply(h); }
            if let Some(ad) = inputs.adapter.as_ref().filter(|ad| ad.0.layer == i) {
                let (delta, _) = ad.0.forward(h, &ad.1);
                for (x, dx) in h.iter_mut().zip(&delta) { *x += dx; }
            }
            for (_, v) in inputs.steer.iter().filter(|(l, _)| *l == i) {
                for seg in segs {
                    for row in h[seg.start * v.len()..(seg.start + seg.len) * v.len()].chunks_mut(v.len()) {
                        for (x, a) in row.iter_mut().zip(v) { *x += a; }
                    }
                }
            }
            tap(i, h);
        }
    }

    /// The last token's logits after all blocks, with `inputs` (memory)
    /// applied and `tap` called on `h` (`[toks × d]`, editable) after each
    /// block: for lenses and interventions.
    pub fn logits_tapped(&self, toks: &[u32], inputs: &LmInputs, tap: &mut dyn FnMut(usize, &mut [f32])) -> Vec<f32> {
        let n = toks.len();
        let mut h = self.model.embed_seq(toks);
        let mut sink = Vec::new();
        self.run(&mut h, &[Segment { start: 0, len: n }], self.model.blocks.len() - 1, inputs, &[], &mut sink, tap);
        self.model.logits_rows(&h, &[n - 1]).0
    }

    /// Mean hidden state after `layer + 1` blocks over `toks`.
    pub fn pooled_hidden(&self, toks: &[u32], layer: usize) -> Vec<f32> {
        let d = self.model.config.model_dim.get();
        let mut h = self.model.embed_seq(toks);
        let mut sink = Vec::new();
        self.run(&mut h, &[Segment { start: 0, len: toks.len() }], layer, &LmInputs::default(), &[], &mut sink, &mut |_, _| {});
        let mut v = vec![0.0f32; d];
        for row in h.chunks(d) { for (a, x) in v.iter_mut().zip(row) { *a += x; } }
        let inv = 1.0 / toks.len() as f32;
        v.iter_mut().for_each(|a| *a *= inv);
        v
    }

    /// Per-token hidden states after `layer + 1` blocks, `[toks × d]` flat.
    pub fn token_hidden(&self, toks: &[u32], layer: usize) -> Vec<f32> {
        let mut h = self.model.embed_seq(toks);
        let mut sink = Vec::new();
        self.run(&mut h, &[Segment { start: 0, len: toks.len() }], layer, &LmInputs::default(), &[], &mut sink, &mut |_, _| {});
        h
    }

    /// Per-token hidden states after `layer + 1` blocks for several texts,
    /// each processed alone but packed into one pass (segments).
    pub fn token_hidden_packed(&self, texts: &[Vec<u32>], layer: usize) -> Vec<Vec<f32>> {
        let d = self.model.config.model_dim.get();
        let mut toks = Vec::new();
        let mut segs = Vec::new();
        for t in texts { segs.push(Segment { start: toks.len(), len: t.len() }); toks.extend_from_slice(t); }
        let mut h = self.model.embed_seq(&toks);
        let mut sink = Vec::new();
        self.run(&mut h, &segs, layer, &LmInputs::default(), &[], &mut sink, &mut |_, _| {});
        segs.iter().map(|s| h[s.start * d..(s.start + s.len) * d].to_vec()).collect()
    }

    /// K/V of `toks` (processed alone) at each of `layers` (none for a
    /// model without NoPE layers).
    pub fn capture_kv(&self, toks: &[u32], layers: &[NopeLayer]) -> Vec<LayerKv> {
        let Some(last) = layers.iter().map(|l| l.index()).max() else { return Vec::new() };
        let mut h = self.model.embed_seq(toks);
        let mut out = Vec::new();
        self.run(&mut h, &[Segment { start: 0, len: toks.len() }], last, &LmInputs::default(), layers, &mut out, &mut |_, _| {});
        out
    }

    /// Greedy generation after `prompt` (with `inputs.prefix` prepended and
    /// `inputs.kv` injected at its NoPE layers), using a per-layer KV cache.
    /// Stops at a newline, `max_new` tokens, or `stop` token ids.
    pub fn generate(&self, prompt: &[u32], inputs: &LmInputs, max_new: usize, stop: &[u32]) -> String {
        assert!(inputs.steer.is_empty() && inputs.episodic.is_none() && inputs.adapter.is_none(), "residual reinstatement is not wired into generate yet");
        assert!(inputs.kv_bias == 0.0 && inputs.kv_layer_bias.is_empty(), "kv_bias is not wired into generate yet");
        assert!(inputs.overlay.is_none(), "overlay is not wired into generate yet");
        let d = self.model.config.model_dim.get();
        let vocab = self.model.config.vocab_size.get();
        let mut caches: Vec<LayerCache> = match &inputs.kv_prefix {
            Some(p) => self.model.prefix_caches(p),
            None => vec![LayerCache::default(); self.model.blocks.len()],
        };
        let mut toks: Vec<u32> = inputs.prefix.iter().chain(prompt).copied().collect();
        let mut h = self.model.embed_seq(&toks);
        let mut out: Vec<u32> = Vec::new();
        for _ in 0..max_new {
            for (i, blk) in self.model.blocks.iter().enumerate() {
                let mem = inputs.kv.iter().find(|m| m.layer == i)
                    .map(|m| MemKv { keys: &m.keys, values: &m.values, n: m.rows });
                blk.forward_incremental(&mut h, &self.model.rope, &self.model.lambdas, &mut caches[i], mem);
            }
            let last = h.len() / d - 1;
            let (logits, _) = self.model.logits_rows(&h, &[last]);
            let next = (0..vocab).max_by(|&a, &b| logits[a].total_cmp(&logits[b])).unwrap() as u32;
            if stop.contains(&next) { break; }
            out.push(next);
            toks.push(next);
            let text = self.tok.decode(&out).unwrap_or_default();
            if text.contains('\n') { break; }
            h = self.model.embed_seq(&[next]);
        }
        self.tok.decode(&out).unwrap_or_default().trim().to_string()
    }

    /// Like [`Self::generate`] but sampling from the softmax at temperature
    /// `temp` restricted to the smallest set of tokens with mass ≥ `top_p`
    /// (nucleus). Deterministic for a given `seed`.
    pub fn generate_sampled(&self, prompt: &[u32], inputs: &LmInputs, max_new: usize, stop: &[u32], temp: f32, top_p: f32, seed: u64) -> String {
        assert!(inputs.steer.is_empty() && inputs.episodic.is_none() && inputs.adapter.is_none(), "residual reinstatement is not wired into generate yet");
        assert!(inputs.kv_bias == 0.0 && inputs.kv_layer_bias.is_empty(), "kv_bias is not wired into generate yet");
        assert!(inputs.overlay.is_none(), "overlay is not wired into generate yet");
        let d = self.model.config.model_dim.get();
        let mut rng = modgrad_compute::neuron::SimpleRng::new(seed);
        let mut caches: Vec<LayerCache> = match &inputs.kv_prefix {
            Some(p) => self.model.prefix_caches(p),
            None => vec![LayerCache::default(); self.model.blocks.len()],
        };
        let toks: Vec<u32> = inputs.prefix.iter().chain(prompt).copied().collect();
        let mut h = self.model.embed_seq(&toks);
        let mut out: Vec<u32> = Vec::new();
        for _ in 0..max_new {
            for (i, blk) in self.model.blocks.iter().enumerate() {
                let mem = inputs.kv.iter().find(|m| m.layer == i)
                    .map(|m| MemKv { keys: &m.keys, values: &m.values, n: m.rows });
                blk.forward_incremental(&mut h, &self.model.rope, &self.model.lambdas, &mut caches[i], mem);
            }
            let last = h.len() / d - 1;
            let (logits, _) = self.model.logits_rows(&h, &[last]);
            let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut p: Vec<(usize, f32)> = logits.iter().enumerate().map(|(i, &l)| (i, ((l - mx) / temp.max(1e-4)).exp())).collect();
            p.sort_by(|a, b| b.1.total_cmp(&a.1));
            let z: f32 = p.iter().map(|x| x.1).sum();
            let mut cum = 0.0f32;
            let mut keep = 0;
            for (k, x) in p.iter().enumerate() { cum += x.1 / z; keep = k + 1; if cum >= top_p { break; } }
            let zk: f32 = p[..keep].iter().map(|x| x.1).sum();
            let mut r = rng.next_f32() * zk;
            let mut next = p[0].0;
            for x in &p[..keep] { if r < x.1 { next = x.0; break; } r -= x.1; }
            let next = next as u32;
            if stop.contains(&next) { break; }
            out.push(next);
            let text = self.tok.decode(&out).unwrap_or_default();
            if text.contains('\n') { break; }
            h = self.model.embed_seq(&[next]);
        }
        self.tok.decode(&out).unwrap_or_default().trim().to_string()
    }

    /// Stream `toks` through the model in chunks of `chunk` rows, applying
    /// `policy` between chunks. Returns the per-layer caches.
    pub fn stream(&self, toks: &[u32], chunk: usize, policy: CachePolicy) -> Vec<LayerCache> {
        let mut caches: Vec<LayerCache> = vec![LayerCache::default(); self.model.blocks.len()];
        for part in toks.chunks(chunk) {
            let mut h = self.model.embed_seq(part);
            for (i, blk) in self.model.blocks.iter().enumerate() {
                blk.forward_incremental(&mut h, &self.model.rope, &self.model.lambdas, &mut caches[i], None);
            }
            self.enforce(&mut caches, policy);
        }
        caches
    }

    /// Apply a cache policy to every layer.
    pub fn enforce(&self, caches: &mut [LayerCache], policy: CachePolicy) {
        let kvd = self.kv_dim();
        for (i, c) in caches.iter_mut().enumerate() {
            let nope = !self.model.blocks[i].attn.use_rope;
            let keep: Vec<usize> = match policy {
                CachePolicy::Full => continue,
                CachePolicy::Window(w) => (c.rows.saturating_sub(w)..c.rows).collect(),
                CachePolicy::WindowHeavy { window, heavy } => {
                    let start = c.rows.saturating_sub(window);
                    let mut keep: Vec<usize> = if nope && heavy > 0 {
                        let mut old: Vec<usize> = (0..start).collect();
                        old.sort_by(|&a, &b| c.mass[b].total_cmp(&c.mass[a]));
                        old.truncate(heavy);
                        old
                    } else { Vec::new() };
                    keep.extend(start..c.rows);
                    keep.sort_unstable();
                    keep
                }
            };
            if keep.len() < c.rows { c.retain_rows(&keep, kvd); }
        }
    }

    /// Mean log-probability of each continuation after `prompt`, continuing
    /// from streamed `caches` (each candidate on its own copy).
    pub fn score_cached(&self, caches: &[LayerCache], prompt: &[u32], continuations: &[Vec<u32>]) -> Vec<f32> {
        let d = self.model.config.model_dim.get();
        let vocab = self.model.config.vocab_size.get();
        continuations.iter().map(|c| {
            let mut cs = caches.to_vec();
            let toks: Vec<u32> = prompt.iter().chain(c).copied().collect();
            let mut h = self.model.embed_seq(&toks);
            for (i, blk) in self.model.blocks.iter().enumerate() {
                blk.forward_incremental(&mut h, &self.model.rope, &self.model.lambdas, &mut cs[i], None);
            }
            let rows: Vec<usize> = (0..c.len()).map(|j| prompt.len() + j - 1).collect();
            let (logits, _) = self.model.logits_rows(&h, &rows);
            let _ = d;
            let mut total = 0.0f32;
            for (j, row) in logits.chunks(vocab).enumerate() {
                let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let lse = m + row.iter().map(|x| (x - m).exp()).sum::<f32>().ln();
                total += row[c[j] as usize] - lse;
            }
            total / c.len() as f32
        }).collect()
    }

    /// Log-probabilities of `targets` as the token after `toks`, continuing
    /// from streamed `caches` (on a copy; `toks` non-empty). One pass.
    pub fn next_logprobs_cached(&self, caches: &[LayerCache], toks: &[u32], targets: &[u32]) -> Vec<f32> {
        assert!(!toks.is_empty(), "next_logprobs_cached: empty toks");
        let vocab = self.model.config.vocab_size.get();
        let mut cs = caches.to_vec();
        let mut h = self.model.embed_seq(toks);
        for (i, blk) in self.model.blocks.iter().enumerate() {
            blk.forward_incremental(&mut h, &self.model.rope, &self.model.lambdas, &mut cs[i], None);
        }
        let (logits, _) = self.model.logits_rows(&h, &[toks.len() - 1]);
        let row = &logits[..vocab];
        let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let lse = m + row.iter().map(|x| (x - m).exp()).sum::<f32>().ln();
        targets.iter().map(|&t| row[t as usize] - lse).collect()
    }

    /// Mean log-probability of each continuation after `prompt`. With only a
    /// text prefix (or nothing) as input, the shared prefix + prompt runs
    /// once and each candidate continues from its K/V cache
    /// ([`score_shared`](Self::score_shared)); otherwise all candidates run
    /// in one packed pass, each with its own copy of the prefix.
    pub fn score(&self, prompt: &[u32], continuations: &[Vec<u32>], inputs: &LmInputs) -> Vec<f32> {
        let plain = inputs.kv.is_empty() && inputs.steer.is_empty() && inputs.episodic.is_none() && inputs.adapter.is_none() && inputs.kv_prefix.is_none() && inputs.overlay.is_none();
        // Measured (benchmarks/prefix_reuse): reuse is 7% faster on SmolLM3-3B
        // but 13% slower on SmolLM2-360M at E8's ~50-token prefixes, where the
        // packed pass parallelises better than per-candidate continuations.
        // So reuse only for wide models or long prefixes, until continuations
        // are batched over one shared cache.
        let shared_len = inputs.prefix.len() + prompt.len();
        let worth = self.model.config.model_dim.get() >= 1536 || shared_len >= 256;
        if plain && worth && continuations.iter().all(|c| !c.is_empty()) && std::env::var("MODGRAD_NO_PREFIX_REUSE").is_err() {
            let shared: Vec<u32> = inputs.prefix.iter().chain(prompt).copied().collect();
            return self.score_shared(&shared, continuations);
        }
        self.score_packed(prompt, continuations, inputs)
    }

    /// Prefix reuse (ctm-lm.md §14): `shared` runs once, filling every
    /// layer's K/V cache and giving the first candidate token's
    /// distribution; each continuation then runs only its own tokens
    /// against a copy of that cache. Same numbers as the packed pass
    /// (`incremental_equals_full`), without recomputing the prefix per
    /// candidate.
    pub fn score_shared(&self, shared: &[u32], continuations: &[Vec<u32>]) -> Vec<f32> {
        score_shared(&self.model, shared, continuations)
    }

    /// All candidates in one packed pass (one segment per candidate, each
    /// with its own copy of the prefix).
    pub fn score_packed(&self, prompt: &[u32], continuations: &[Vec<u32>], inputs: &LmInputs) -> Vec<f32> {
        let d = self.model.config.model_dim.get();
        let vocab = self.model.config.vocab_size.get();
        let mut toks = Vec::new();
        let mut segs = Vec::new();
        let mut spans = Vec::new(); // (first predicting row, n target tokens, target offset)
        for c in continuations {
            let start = toks.len();
            toks.extend_from_slice(&inputs.prefix);
            toks.extend_from_slice(prompt);
            let cont_at = toks.len();
            toks.extend_from_slice(c);
            segs.push(Segment { start, len: toks.len() - start });
            spans.push((cont_at, c.len()));
        }
        let mut h = self.model.embed_seq(&toks);
        let mut sink = Vec::new();
        self.run(&mut h, &segs, self.model.blocks.len() - 1, inputs, &[], &mut sink, &mut |_, _| {});
        spans.iter().map(|&(at, n)| {
            let rows: Vec<usize> = (0..n).map(|j| at + j - 1).collect();
            let (logits, _) = self.model.logits_rows(&h, &rows);
            let mut total = 0.0f32;
            for (j, row) in logits.chunks(vocab).enumerate() {
                let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let lse = m + row.iter().map(|x| (x - m).exp()).sum::<f32>().ln();
                total += row[toks[at + j] as usize] - lse;
            }
            let _ = d;
            total / n as f32
        }).collect()
    }
}

/// [`FrozenLm::score_shared`] on a bare model.
pub fn score_shared(model: &GptModel, shared: &[u32], continuations: &[Vec<u32>]) -> Vec<f32> {
    assert!(!shared.is_empty(), "score_shared: empty prefix");
    let vocab = model.config.vocab_size.get();
    let lsm = |row: &[f32], t: u32| -> f32 {
        let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        row[t as usize] - (m + row.iter().map(|x| (x - m).exp()).sum::<f32>().ln())
    };
    let mut caches: Vec<LayerCache> = vec![LayerCache::default(); model.blocks.len()];
    let mut h = model.embed_seq(shared);
    for (i, blk) in model.blocks.iter().enumerate() {
        blk.forward_incremental(&mut h, &model.rope, &model.lambdas, &mut caches[i], None);
    }
    let (first, _) = model.logits_rows(&h, &[shared.len() - 1]);
    continuations.iter().map(|c| {
        let mut total = lsm(&first[..vocab], c[0]);
        if c.len() > 1 {
            let mut cs = caches.clone();
            let mut hc = model.embed_seq(&c[..c.len() - 1]);
            for (i, blk) in model.blocks.iter().enumerate() {
                blk.forward_incremental(&mut hc, &model.rope, &model.lambdas, &mut cs[i], None);
            }
            let rows: Vec<usize> = (0..c.len() - 1).collect();
            let (logits, _) = model.logits_rows(&hc, &rows);
            for (j, row) in logits.chunks(vocab).enumerate() { total += lsm(row, c[j + 1]); }
        }
        total / c.len() as f32
    }).collect()
}

/// The tiny model with a word-level tokenizer, for tests that feed token
/// ids directly (the tokenizer only completes the type).
#[cfg(test)]
pub(crate) fn tiny_lm(seed: u64) -> FrozenLm {
    let model = modgrad_transformer::seq::tiny_llama_model(seed);
    let json = r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,
        "pre_tokenizer":{"type":"Whitespace"},"post_processor":null,"decoder":null,
        "model":{"type":"WordLevel","vocab":{"[UNK]":0,"a":1,"b":2},"unk_token":"[UNK]"}}"#;
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    let path = std::env::temp_dir().join(format!("tiny_lm_tok_{}_{n}.json", std::process::id()));
    std::fs::write(&path, json).unwrap();
    let tok = HfTokenizer::from_file(path.to_str().unwrap()).unwrap();
    FrozenLm { model, tok, name: "tiny".into() }
}

#[cfg(test)]
mod overlay_tests {
    use super::*;
    use modgrad_transformer::dims::{HeadDim, SeqLen};
    use modgrad_transformer::overlay::Proj;
    use modgrad_transformer::rope::RotaryEmbedding;
    use std::sync::Arc;

    /// The tiny model with room for a prefix long enough that `score`
    /// would take the shared-prefix (incremental) path.
    fn long_lm() -> FrozenLm {
        let mut lm = tiny_lm(5);
        lm.model.config.max_seq_len = SeqLen::new(320);
        lm.model.rope = RotaryEmbedding::new(HeadDim::new(8), SeqLen::new(320), lm.model.config.rope_base);
        lm
    }

    fn random(m: &GptModel) -> WeightOverlay {
        let mut o = WeightOverlay::zeros(m, &[(0, Proj::Down), (1, Proj::Wq), (1, Proj::Gate), (2, Proj::Wv), (2, Proj::Up)]);
        let mut s = 9u64;
        for e in &mut o.entries {
            for x in &mut e.delta {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                *x = ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.1;
            }
        }
        o
    }

    /// `score` with an overlay is `score` of the model with ΔW written in
    /// place, on the packed path, with a K/V prefix, and with a text prefix
    /// long enough that the overlay-free call would reuse it incrementally.
    #[test]
    fn score_with_overlay_equals_weights_mutated_in_place() {
        let base = long_lm();
        let ov = Arc::new(random(&base.model));
        let mut mutated = long_lm();
        ov.add_into(&mut mutated.model);
        let prompt = [3u32, 17, 42, 8];
        let conts = vec![vec![4u32], vec![11, 30], vec![2, 7, 40]];
        let kvd = base.kv_dim();
        let kv_prefix = Arc::new(vec![(1, (0..2 * kvd).map(|i| (i as f32 * 0.37).sin()).collect(), (0..2 * kvd).map(|i| (i as f32 * 0.11).cos()).collect())]);
        let long: Vec<u32> = (0..260).map(|i| (i * 7 % 50) as u32).collect();
        let arms = [
            LmInputs::default(),
            LmInputs { kv_prefix: Some(kv_prefix), kv_bias: 0.5, ..Default::default() },
            LmInputs { prefix: long, ..Default::default() },
        ];
        for inp in arms {
            let got = base.score(&prompt, &conts, &LmInputs { overlay: Some(ov.clone()), ..inp.clone() });
            assert_ne!(got, base.score(&prompt, &conts, &inp), "the overlay must change the scores");
            assert_eq!(got, mutated.score_packed(&prompt, &conts, &inp));
            let max = got.iter().zip(mutated.score(&prompt, &conts, &inp)).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max < 1e-5, "max |Δscore| {max}");
        }
    }

    #[test]
    #[should_panic(expected = "overlay is not wired into generate")]
    fn generate_refuses_an_overlay() {
        let lm = tiny_lm(5);
        let ov = Arc::new(random(&lm.model));
        lm.generate(&[3, 17, 42], &LmInputs { overlay: Some(ov), ..Default::default() }, 4, &[]);
    }
}

#[cfg(test)]
mod prefix_reuse_tests {
    use super::*;
    use modgrad_transformer::seq::{tiny_llama_model, Segment};

    /// Prefix reuse gives what a full forward over prefix + candidate gives.
    #[test]
    fn shared_prefix_scoring_matches_full_forward() {
        let model = tiny_llama_model(5);
        let vocab = model.config.vocab_size.get();
        let shared: Vec<u32> = vec![3, 17, 42, 8, 1, 22, 9];
        let conts: Vec<Vec<u32>> = vec![vec![4], vec![11, 30], vec![2, 7, 40]];
        let got = score_shared(&model, &shared, &conts);
        for (c, g) in conts.iter().zip(&got) {
            let toks: Vec<u32> = shared.iter().chain(c).copied().collect();
            let mut h = model.embed_seq(&toks);
            for blk in &model.blocks { blk.forward_seq(&mut h, &[Segment { start: 0, len: toks.len() }], &model.rope, &model.lambdas, None); }
            let rows: Vec<usize> = (0..c.len()).map(|j| shared.len() + j - 1).collect();
            let (lg, _) = model.logits_rows(&h, &rows);
            let want = lg.chunks(vocab).zip(c).map(|(row, &t)| {
                let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                row[t as usize] - (m + row.iter().map(|x| (x - m).exp()).sum::<f32>().ln())
            }).sum::<f32>() / c.len() as f32;
            assert!((g - want).abs() < 1e-4, "{g} vs {want}");
        }
    }
}
