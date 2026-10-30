//! G1: CPU-only GPT pretraining on modded-nanogpt FineWeb shards (GPT-2
//! tokens), at small scale, on the seq path (`modgrad_transformer::seq`):
//! Llama-family blocks (RMSNorm, RoPE, SwiGLU, tied embeddings), AdamW with
//! warmup + cosine (or WSD), global-norm clipping, gradient accumulation,
//! document masking at BOS, chunked LM head, checkpoints, and samples.
//!
//!   g1_cpu_gpt            train (env below); resumes from G1_OUT/ckpt.bin
//!   g1_cpu_gpt sample [prompt ...]   load a checkpoint and speak
//!
//! Resume takes the model shape, optimizer, schedule, batch, docmask and
//! seed from the checkpoint; only G1_STEPS / G1_TOKENS, G1_EVAL, G1_CKPT,
//! G1_VAL_TOKENS, G1_MICRO_TOKENS, G1_HEAD_CHUNK, G1_SAMPLE_TOKENS come from
//! env (a larger G1_STEPS reshapes the cosine). G1_RESUME=0 starts fresh.
//!
//! Output: `step N: loss X val Y | Zs/step tok/s T` per step (`val -` when
//! not measured that step), and at every eval `SAMPLE i: <text>` lines
//! (newlines escaped as `\n`).
//!
//! Model: G1_LAYERS (8), G1_D (512), G1_HEADS (8; head_dim = D/heads),
//! G1_KV_HEADS (= heads), G1_MLP (8D/3 rounded to 64), G1_SEQ (1024).
//! Batch: G1_BATCH_TOKENS (65536) per optimizer step, G1_MICRO_TOKENS (8192)
//! per forward/backward (memory scales with this one). Length: G1_STEPS, or
//! G1_TOKENS / batch (default 2000 steps). Optimizer: G1_LR (1e-3),
//! G1_MIN_LR_FRAC (0.1), G1_WARMUP (200), G1_SCHED (cos | wsd; wsd uses
//! G1_COOLDOWN_FRAC 0.4), G1_WD (0.1, matrices only), G1_BETA2 (0.95),
//! G1_CLIP (1.0). Data: G1_DATA dir with fineweb_train_%06d.bin /
//! fineweb_val_000000.bin, G1_DOCMASK (1), G1_VAL_TOKENS (10485760),
//! G1_EVAL (250), G1_CKPT (500), G1_OUT (g1_out), G1_SEED (0),
//! G1_TOKENIZER (G1_DATA/tokenizer.json), G1_SAMPLE_TOKENS (48),
//! G1_HEAD_CHUNK (512). Sampling: G1_CKPT_PATH, G1_TEMP (0.8), G1_TOP_P
//! (0.95), G1_MAX_NEW (128).
//!
//! Hint hook: [`make_hook`] is where an extra `[rows × D]` residual
//! addition (e.g. n-gram hints) plugs in, after the embedding
//! (`HookSite::BeforeBlock(0)`), before block G1_MID (default layers/2) and
//! before the final norm; the gradient w.r.t. each addition comes back
//! through `ResidualHook::grad`. Unimplemented here: it returns `None`.
//!
//! PRE-REGISTERED G1a (2026-10-30, before running): the no-hint baseline
//! at the speedrun record's scale, CPU only (bkk07 build-node-07, 24
//! threads). The record (#367, n-gram hinted LM) trains 11 layers × d 512
//! on ~70.8M FineWeb GPT-2 tokens to val 3.274 with hints, 3.7454 without;
//! it adds Muon, value embeddings, hashed bigram tables and other tuning
//! that this plain llama-family model (RMSNorm, RoPE, SwiGLU 1408, tied
//! embeddings, AdamW) lacks. G1a: 11 layers, d 512, 4 heads (head dim
//! 128), seq 1024, 65536 tokens/step, 1100 steps (72.1M tokens), AdamW lr
//! 2e-3, warmup 100, cosine, wd 0.1, clip 1.0, seed 0; val on the first
//! 10,485,760 tokens of fineweb_val_000000 (the record's val) every 275
//! steps; samples of the fixed prompts at each eval.
//! - STACK SOUND if the final val loss ≤ 4.20 and the val curve falls at
//!   every eval (the stack trains a GPT-2-scale LM correctly on CPU).
//! - Reported: the gap to the record's no-hint 3.7454 (the tuning we
//!   lack), tok/s, the samples verbatim.
//! - Prediction: val 4.05; tok/s ≈ 2000; samples grammatical fragments,
//!   not facts.

use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::time::Instant;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use modgrad_io::tokenizer::HfTokenizer;
use modgrad_training::optim::{AdamWState, Scheduler, WarmupCosine, WarmupStableDecay};
use modgrad_traits::optim::{adam_bias_correction, adamw_update};
use modgrad_transformer::config::*;
use modgrad_transformer::dims::*;
use modgrad_transformer::model::GptModel;
use modgrad_transformer::seq::{llama_family_model, LayerCache, LlamaLayerWeights, ResidualHook, Segment};

const BOS: u32 = 50256;
const VOCAB: usize = 50257;
const MAGIC: i32 = 20240520;
const HEADER_BYTES: usize = 256 * 4;
const PROMPTS: [&str; 8] = [
    "The capital of France is",
    "Once upon a time",
    "In 1969, the first",
    "The best way to learn",
    "Scientists have discovered that",
    "My favorite food is",
    "The president said",
    "Water boils at",
];

// ─── Config ─────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
struct Cfg {
    layers: usize, d: usize, heads: usize, kv_heads: usize, mlp: usize, seq: usize,
    batch_tokens: usize, micro_tokens: usize, steps: usize,
    lr: f32, min_lr_frac: f32, warmup: usize, sched: String, cooldown_frac: f32,
    wd: f32, beta2: f32, clip: f32,
    docmask: bool, val_tokens: usize, eval: usize, ckpt: usize, seed: u64,
    sample_tokens: usize, head_chunk: usize, mid: usize,
}

fn env<T: std::str::FromStr>(k: &str, v: T) -> T { std::env::var(k).ok().and_then(|s| s.parse().ok()).unwrap_or(v) }

impl Cfg {
    fn from_env() -> Self {
        let layers = env("G1_LAYERS", 8usize);
        let d = env("G1_D", 512usize);
        let heads = env("G1_HEADS", 8usize);
        let seq = env("G1_SEQ", 1024usize);
        let batch_tokens = env("G1_BATCH_TOKENS", 65536usize);
        let steps = match std::env::var("G1_STEPS").ok().and_then(|s| s.parse().ok()) {
            Some(s) => s,
            None => std::env::var("G1_TOKENS").ok().and_then(|s| s.parse::<usize>().ok()).map_or(2000, |t| t.div_ceil(batch_tokens)),
        };
        Cfg {
            layers, d, heads, kv_heads: env("G1_KV_HEADS", heads), mlp: env("G1_MLP", (8 * d / 3).div_ceil(64) * 64), seq,
            batch_tokens, micro_tokens: env("G1_MICRO_TOKENS", 8192usize), steps,
            lr: env("G1_LR", 1e-3f32), min_lr_frac: env("G1_MIN_LR_FRAC", 0.1f32), warmup: env("G1_WARMUP", 200usize),
            sched: env("G1_SCHED", "cos".to_string()), cooldown_frac: env("G1_COOLDOWN_FRAC", 0.4f32),
            wd: env("G1_WD", 0.1f32), beta2: env("G1_BETA2", 0.95f32), clip: env("G1_CLIP", 1.0f32),
            docmask: env("G1_DOCMASK", 1u8) != 0, val_tokens: env("G1_VAL_TOKENS", 10_485_760usize),
            eval: env("G1_EVAL", 250usize), ckpt: env("G1_CKPT", 500usize), seed: env("G1_SEED", 0u64),
            sample_tokens: env("G1_SAMPLE_TOKENS", 48usize), head_chunk: env("G1_HEAD_CHUNK", 512usize),
            mid: env("G1_MID", layers / 2),
        }
    }

    /// Windows of `seq` tokens per micro-batch and micro-batches per step.
    fn batching(&self) -> (usize, usize) {
        let micro = (self.micro_tokens.min(self.batch_tokens) / self.seq).max(1);
        let batch = (self.batch_tokens / self.seq).max(micro);
        (micro, batch.div_ceil(micro))
    }

    fn gpt_config(&self) -> GptConfig {
        assert_eq!(self.d % self.heads, 0, "G1_D must be divisible by G1_HEADS");
        GptConfig {
            model_dim: ModelDim::new(self.d), num_heads: NumHeads::new(self.heads), num_kv_heads: NumKvHeads::new(self.kv_heads),
            head_dim: HeadDim::new(self.d / self.heads), num_layers: NumLayers::new(self.layers), vocab_size: VocabSize::new(VOCAB),
            mlp_dim: MlpDim::new(self.mlp), max_seq_len: SeqLen::new(self.seq), rope_base: 10_000.0,
            qk_norm_scale: 1.0, use_qk_norm: false, window_pattern: WindowPattern::Full,
            mlp_activation: MlpActivation::SwiGlu, layer_overrides: vec![LayerOverride::default(); self.layers], tie_embeddings: true,
            logit_cap: 0.0, recurrent_steps: 1, has_exit_gate: false, value_embed: ValueEmbedConfig::default(),
            residual: ResidualConfig { resid_start: 1.0, resid_end: 1.0, x0_start: 0.0, x0_end: 0.0, backout_lambda: 0.0 },
            smear: SmearConfig::default(), precision: Precision::F32, norm_eps: 1e-6,
        }
    }

    fn lr_at(&self, step: usize) -> f32 {
        if self.sched == "wsd" {
            let base = WarmupStableDecay { base_lr: self.lr, warmup_steps: self.warmup, total_steps: self.steps,
                cooldown_frac: self.cooldown_frac, floor_frac: self.min_lr_frac };
            base.get_lr(step)
        } else {
            WarmupCosine { base_lr: self.lr, min_lr: self.lr * self.min_lr_frac, warmup_steps: self.warmup, total_steps: self.steps }.get_lr(step)
        }
    }

    /// Rough peak resident bytes: weights, accumulated + per-micro grads,
    /// Adam moments; saved activations and attention probs of one
    /// micro-batch (probs at the no-document-break upper bound); the head
    /// chunk's logits.
    fn memory_estimate(&self, n_params: usize) -> String {
        let (micro, _) = self.batching();
        let rows = (micro * self.seq) as f64;
        let hd = self.d / self.heads;
        let (qd, kvd) = ((self.heads * hd) as f64, (self.kv_heads * hd) as f64);
        let (d, f, l) = (self.d as f64, self.mlp as f64, self.layers as f64);
        let state = n_params as f64 * 4.0 * 5.0;
        let saved = rows * l * (2.0 * d + 2.0 * qd + 2.0 * kvd + 2.0 * f) * 4.0;
        let probs = rows * l * self.heads as f64 * self.seq as f64 * 4.0;
        let transient = rows * (4.0 * f + 6.0 * d) * 4.0 + (self.head_chunk * VOCAB) as f64 * 4.0;
        let gb = |x: f64| x / 1e9;
        format!("~{:.1} GB (params+grads+adam {:.1}, saved activations {:.1}, attention probs ≤ {:.1}, transient {:.1})",
            gb(state + saved + probs + transient), gb(state), gb(saved), gb(probs), gb(transient))
    }
}

// ─── RNG ────────────────────────────────────────────────────

/// SplitMix64 (state is one u64: checkpointable).
#[derive(Clone)]
struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn uniform(&mut self) -> f64 { (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64 }
    fn below(&mut self, n: usize) -> usize { ((self.next_u64() as u128 * n as u128) >> 64) as usize }
    fn normal(&mut self) -> f32 {
        let (u1, u2) = (self.uniform().max(1e-300), self.uniform());
        ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
    }
}

// ─── Model ──────────────────────────────────────────────────

/// GPT-2-style init: N(0, 0.02) everywhere, output projections (wo, down)
/// scaled by 1/sqrt(2·layers); norm gains 1.
fn init_model(cfg: &Cfg, seed: u64) -> GptModel {
    let config = cfg.gpt_config();
    let (d, f, nl) = (cfg.d, cfg.mlp, cfg.layers);
    let hd = d / cfg.heads;
    let (qd, kvd) = (cfg.heads * hd, cfg.kv_heads * hd);
    let mut rng = Rng(seed ^ 0x6731_0000);
    let mut v = |n: usize, s: f32| -> Vec<f32> { (0..n).map(|_| rng.normal() * s).collect() };
    let (s, so) = (0.02f32, 0.02 / (2.0 * nl as f32).sqrt());
    let layers = (0..nl).map(|_| LlamaLayerWeights {
        wq: v(qd * d, s), wk: v(kvd * d, s), wv: v(kvd * d, s), wo: v(d * qd, so),
        gate: v(f * d, s), up: v(f * d, s), down: v(d * f, so),
        attn_norm: vec![1.0; d], mlp_norm: vec![1.0; d],
    }).collect();
    let embed = v(VOCAB * d, s);
    llama_family_model(config, embed, vec![1.0; d], None, layers).expect("model")
}

// ─── Shards ─────────────────────────────────────────────────

/// Token count from a modded-nanogpt shard header (256 little-endian i32:
/// magic 20240520, version 1, n_tokens).
fn parse_header(h: &[u8]) -> Result<usize, String> {
    if h.len() < HEADER_BYTES { return Err(format!("header: {} bytes, need {HEADER_BYTES}", h.len())); }
    let w = |i: usize| i32::from_le_bytes(h[4 * i..4 * i + 4].try_into().unwrap());
    if w(0) != MAGIC { return Err(format!("bad magic {}", w(0))); }
    if w(1) != 1 { return Err(format!("unsupported version {}", w(1))); }
    if w(2) < 0 { return Err(format!("negative token count {}", w(2))); }
    Ok(w(2) as usize)
}

struct Shard { file: File, n: usize }

impl Shard {
    fn open(path: &Path) -> Result<Shard, String> {
        let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut h = vec![0u8; HEADER_BYTES];
        file.read_exact_at(&mut h, 0).map_err(|e| format!("{}: {e}", path.display()))?;
        let n = parse_header(&h).map_err(|e| format!("{}: {e}", path.display()))?;
        let len = file.metadata().map_err(|e| e.to_string())?.len() as usize;
        if len != HEADER_BYTES + 2 * n { return Err(format!("{}: {len} bytes, header says {n} tokens", path.display())); }
        Ok(Shard { file, n })
    }
    fn read(&self, start: usize, len: usize) -> Vec<u32> {
        assert!(start + len <= self.n);
        let mut b = vec![0u8; 2 * len];
        self.file.read_exact_at(&mut b, (HEADER_BYTES + 2 * start) as u64).expect("shard read");
        b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]]) as u32).collect()
    }
}

/// Training windows drawn uniformly over all train shards (by token).
struct Loader { shards: Vec<Shard>, total: usize }

impl Loader {
    fn open(dir: &Path) -> Result<Loader, String> {
        let mut paths: Vec<PathBuf> = std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("fineweb_train_") && n.ends_with(".bin")))
            .collect();
        paths.sort();
        if paths.is_empty() { return Err(format!("no fineweb_train_*.bin in {}", dir.display())); }
        let shards = paths.iter().map(|p| Shard::open(p)).collect::<Result<Vec<_>, _>>()?;
        let total = shards.iter().map(|s| s.n).sum();
        Ok(Loader { shards, total })
    }
    /// `len` consecutive tokens from a random place.
    fn window(&self, len: usize, rng: &mut Rng) -> Vec<u32> {
        let usable: Vec<usize> = self.shards.iter().map(|s| s.n.saturating_sub(len - 1)).collect();
        let mut r = rng.below(usable.iter().sum::<usize>().max(1));
        for (s, &u) in self.shards.iter().zip(&usable) {
            if r < u { return s.read(r, len); }
            r -= u;
        }
        panic!("no shard holds a window of {len} tokens");
    }
}

/// Segments of rows `base..base+tokens.len()`: a new one starts at every
/// BOS after the first row (each document attends only to itself and its
/// positions restart). Without `docmask`, one segment.
fn segments(tokens: &[u32], base: usize, docmask: bool) -> Vec<Segment> {
    let mut out = Vec::new();
    let mut start = 0;
    for i in 1..tokens.len() {
        if docmask && tokens[i] == BOS { out.push(Segment { start: base + start, len: i - start }); start = i; }
    }
    out.push(Segment { start: base + start, len: tokens.len() - start });
    out
}

/// A packed batch: `windows` of `seq + 1` tokens → inputs, segments, every
/// row a loss row, next-token targets.
struct Batch { tokens: Vec<u32>, segs: Vec<Segment>, rows: Vec<usize>, targets: Vec<u32> }

fn pack(windows: &[Vec<u32>], docmask: bool) -> Batch {
    let mut b = Batch { tokens: vec![], segs: vec![], rows: vec![], targets: vec![] };
    for w in windows {
        let n = w.len() - 1;
        let base = b.tokens.len();
        b.segs.extend(segments(&w[..n], base, docmask));
        b.rows.extend(base..base + n);
        b.targets.extend_from_slice(&w[1..]);
        b.tokens.extend_from_slice(&w[..n]);
    }
    b
}

// ─── Hint hook ──────────────────────────────────────────────

/// The hint hook point. Return a [`ResidualHook`] for this micro-batch
/// (`tokens` packed as `segs`) to add `[rows × D]` residuals at
/// `HookSite::BeforeBlock(0)` (after the embedding), `BeforeBlock(cfg.mid)`
/// and `BeforeFinalNorm`; `ResidualHook::grad` then receives dL/d(addition)
/// at each site that injected. `None` = plain LM (the default).
fn make_hook(_cfg: &Cfg, _tokens: &[u32], _segs: &[Segment]) -> Option<Box<dyn ResidualHook>> { None }

fn hook_ref(h: &mut Option<Box<dyn ResidualHook>>) -> Option<&mut dyn ResidualHook> {
    h.as_mut().map(|b| b.as_mut() as &mut dyn ResidualHook)
}

// ─── Checkpoints ────────────────────────────────────────────

#[derive(Serialize, Deserialize)]
struct Ckpt { cfg: Cfg, step: usize, rng: u64, params: Vec<Vec<f32>>, opt: Vec<AdamWState> }

fn save_ckpt(path: &Path, ck: &Ckpt) -> Result<(), String> {
    let tmp = path.with_extension("tmp");
    let f = File::create(&tmp).map_err(|e| format!("{}: {e}", tmp.display()))?;
    bincode::serialize_into(std::io::BufWriter::new(f), ck).map_err(|e| e.to_string())?;
    std::fs::rename(&tmp, path).map_err(|e| e.to_string())
}

fn load_ckpt(path: &Path) -> Result<Ckpt, String> {
    let f = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    bincode::deserialize_from(std::io::BufReader::new(f)).map_err(|e| format!("{}: {e}", path.display()))
}

fn load_params(model: &mut GptModel, params: &[Vec<f32>]) {
    let mut ps = model.params_mut();
    assert_eq!(ps.len(), params.len(), "checkpoint parameter count");
    for (p, s) in ps.iter_mut().zip(params) { assert_eq!(p.len(), s.len(), "checkpoint tensor shape"); p.copy_from_slice(s); }
    drop(ps);
    model.retie();
}

// ─── Speaking ───────────────────────────────────────────────

/// Sample up to `max_new` tokens after `prompt` with the KV cache
/// (temperature `temp`, 0 = greedy; nucleus `top_p`), stopping at BOS or
/// at the RoPE table's length.
fn generate(model: &GptModel, prompt: &[u32], max_new: usize, temp: f32, top_p: f32, rng: &mut Rng) -> Vec<u32> {
    let d = model.config.model_dim.get();
    let limit = model.rope.max_seq_len();
    let prompt = &prompt[prompt.len().saturating_sub(limit - 1)..];
    let mut caches = vec![LayerCache::default(); model.blocks.len()];
    let mut out = Vec::new();
    let mut h = model.embed_seq(prompt);
    let mut pos = prompt.len();
    loop {
        for (b, c) in model.blocks.iter().zip(caches.iter_mut()) { b.forward_incremental(&mut h, &model.rope, &model.lambdas, c, None); }
        let n = h.len() / d;
        let logits = model.logits_rows(&h, &[n - 1]).0;
        let tok = sample(&logits, temp, top_p, rng);
        if tok == BOS { break; }
        out.push(tok);
        if out.len() >= max_new || pos >= limit { break; }
        h = model.embed_seq(&[tok]);
        pos += 1;
    }
    out
}

fn sample(logits: &[f32], temp: f32, top_p: f32, rng: &mut Rng) -> u32 {
    if temp <= 0.0 { return (0..logits.len()).max_by(|&a, &b| logits[a].total_cmp(&logits[b])).unwrap() as u32; }
    let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut p: Vec<(f32, u32)> = logits.iter().enumerate().map(|(i, &l)| (((l - mx) / temp).exp(), i as u32)).collect();
    let z: f32 = p.iter().map(|x| x.0).sum();
    p.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let mut keep = 0;
    let mut cum = 0.0;
    while keep < p.len() { cum += p[keep].0 / z; keep += 1; if cum >= top_p { break; } }
    let mut r = rng.uniform() as f32 * cum * z;
    for &(w, i) in &p[..keep] { if r < w { return i; } r -= w; }
    p[keep - 1].1
}

fn escape(s: &str) -> String { s.replace('\\', "\\\\").replace('\n', "\\n").replace('\r', "\\r") }

/// One line per prompt: `SAMPLE i: <prompt + continuation>`; fixed seed so
/// samples are comparable across evals. Prompts start with BOS, as
/// training documents do.
fn speak(model: &GptModel, tok: Option<&HfTokenizer>, prompts: &[String], max_new: usize, temp: f32, top_p: f32, seed: u64) {
    let Some(tok) = tok else { return };
    let mut rng = Rng(seed);
    for (i, p) in prompts.iter().enumerate() {
        let ids: Vec<u32> = std::iter::once(BOS).chain(tok.encode(p).expect("encode")).collect();
        let cont = generate(model, &ids, max_new, temp, top_p, &mut rng);
        let text = tok.decode(&cont).unwrap_or_else(|e| format!("<decode error: {e}>"));
        println!("SAMPLE {i}: {}", escape(&format!("{p}{text}")));
    }
}

fn tokenizer(data: &Path) -> Option<HfTokenizer> {
    let path = std::env::var("G1_TOKENIZER").map(PathBuf::from).unwrap_or_else(|_| data.join("tokenizer.json"));
    match HfTokenizer::from_file(&path.to_string_lossy()) {
        Ok(t) => Some(t),
        Err(e) => { eprintln!("warning: no tokenizer at {} ({e}); samples disabled", path.display()); None }
    }
}

// ─── Eval ───────────────────────────────────────────────────

/// Mean loss over the fixed val prefix, in `seq`-token windows, `micro`
/// windows per forward.
fn val_loss(model: &GptModel, cfg: &Cfg, val: &[u32], micro: usize) -> f32 {
    let wins: Vec<Vec<u32>> = (0..(val.len() - 1) / cfg.seq).map(|i| val[i * cfg.seq..(i + 1) * cfg.seq + 1].to_vec()).collect();
    let (mut sum, mut n) = (0.0f64, 0usize);
    for chunk in wins.chunks(micro) {
        let b = pack(chunk, cfg.docmask);
        let mut hook = make_hook(cfg, &b.tokens, &b.segs);
        let l = model.lm_loss(&b.tokens, &b.segs, &b.rows, &b.targets, hook_ref(&mut hook), cfg.head_chunk);
        sum += l as f64 * b.rows.len() as f64;
        n += b.rows.len();
    }
    (sum / n.max(1) as f64) as f32
}

// ─── Training ───────────────────────────────────────────────

fn train() {
    let mut cfg = Cfg::from_env();
    let data = PathBuf::from(std::env::var("G1_DATA").unwrap_or_else(|_| "data/fineweb10B".into()));
    let out = PathBuf::from(std::env::var("G1_OUT").unwrap_or_else(|_| "g1_out".into()));
    std::fs::create_dir_all(&out).expect("G1_OUT");
    let ck_path = out.join("ckpt.bin");
    let resume = if ck_path.exists() && env("G1_RESUME", 1u8) != 0 { Some(load_ckpt(&ck_path).expect("resume")) } else { None };
    if let Some(ck) = &resume {
        // The model shape comes from the checkpoint; schedule / data knobs from env.
        let env_cfg = cfg.clone();
        cfg = Cfg { steps: env_cfg.steps, eval: env_cfg.eval, ckpt: env_cfg.ckpt, val_tokens: env_cfg.val_tokens,
                    micro_tokens: env_cfg.micro_tokens, head_chunk: env_cfg.head_chunk, sample_tokens: env_cfg.sample_tokens, ..ck.cfg.clone() };
        eprintln!("resuming {} at step {}", ck_path.display(), ck.step);
    }
    let mut model = init_model(&cfg, cfg.seed);
    let sizes: Vec<usize> = model.params_mut().iter().map(|p| p.len()).collect();
    let n_params: usize = sizes.iter().sum();
    let mut opt: Vec<AdamWState> = sizes.iter().map(|&n| AdamWState {
        m: vec![0.0; n], v: vec![0.0; n], t: 0, beta1: 0.9, beta2: cfg.beta2, eps: 1e-8,
        weight_decay: 0.0, // set per tensor below
    }).collect();
    let d = cfg.d;
    for (st, &n) in opt.iter_mut().zip(&sizes) { st.weight_decay = if n == d { 0.0 } else { cfg.wd }; }
    let mut rng = Rng(cfg.seed ^ 0xDA7A);
    let mut step0 = 0;
    if let Some(ck) = resume {
        load_params(&mut model, &ck.params);
        assert_eq!(ck.opt.len(), opt.len(), "checkpoint optimizer state");
        opt = ck.opt;
        rng = Rng(ck.rng);
        step0 = ck.step;
    }
    let loader = Loader::open(&data).expect("train shards");
    let val_shard = Shard::open(&data.join("fineweb_val_000000.bin")).expect("val shard");
    let val = val_shard.read(0, (cfg.val_tokens + 1).min(val_shard.n));
    let tok = tokenizer(&data);
    let prompts: Vec<String> = PROMPTS.iter().map(|s| s.to_string()).collect();
    let (micro, accum) = cfg.batching();
    let step_tokens = micro * accum * cfg.seq;
    println!("G1 CPU GPT: {} layers, d {}, {} heads ({} kv), mlp {}, seq {}, {:.2}M params ({:.2}M non-embedding)",
        cfg.layers, cfg.d, cfg.heads, cfg.kv_heads, cfg.mlp, cfg.seq, n_params as f64 / 1e6, (n_params - VOCAB * d) as f64 / 1e6);
    println!("  batch {step_tokens} tokens = {accum} × {micro} windows; {} steps ({:.1}M tokens); lr {} {} warmup {} wd {} clip {}; {} rayon threads",
        cfg.steps, (cfg.steps * step_tokens) as f64 / 1e6, cfg.lr, cfg.sched, cfg.warmup, cfg.wd, cfg.clip, rayon::current_num_threads());
    println!("  train {:.1}M tokens in {} shards, val {} tokens; memory {}", loader.total as f64 / 1e6, loader.shards.len(), val.len() - 1, cfg.memory_estimate(n_params));

    for step in step0..cfg.steps {
        let t0 = Instant::now();
        let mut total: Option<modgrad_transformer::seq::ModelGrads> = None;
        let mut loss_sum = 0.0f64;
        for _ in 0..accum {
            let wins: Vec<Vec<u32>> = (0..micro).map(|_| loader.window(cfg.seq + 1, &mut rng)).collect();
            let b = pack(&wins, cfg.docmask);
            let mut hook = make_hook(&cfg, &b.tokens, &b.segs);
            let (l, g) = model.lm_grads_hooked(&b.tokens, &b.segs, &b.rows, &b.targets, None, hook_ref(&mut hook), cfg.head_chunk);
            loss_sum += l as f64;
            match &mut total { None => total = Some(g), Some(t) => t.add(&g) }
        }
        let g = total.unwrap();
        let parts = g.parts();
        let inv = 1.0 / accum as f32;
        let norm = (parts.par_iter().map(|p| p.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>()).sum::<f64>()).sqrt() as f32 * inv;
        let scale = inv * if cfg.clip > 0.0 && norm > cfg.clip { cfg.clip / norm } else { 1.0 };
        let lr = cfg.lr_at(step);
        for ((w, gp), st) in model.params_mut().into_iter().zip(parts).zip(opt.iter_mut()) {
            st.t += 1;
            let (bc1, bc2) = adam_bias_correction(st.beta1, st.beta2, st.t as u32);
            let (b1, b2, eps, wd) = (st.beta1, st.beta2, st.eps, st.weight_decay);
            const C: usize = 1 << 15;
            w.par_chunks_mut(C).zip(gp.par_chunks(C)).zip(st.m.par_chunks_mut(C).zip(st.v.par_chunks_mut(C)))
                .for_each(|((w, g), (m, v))| adamw_update(w, g, m, v, lr, b1, b2, eps, wd, bc1, bc2, scale));
        }
        model.retie();
        let loss = loss_sum / accum as f64;
        let done = step + 1;
        let eval_now = (cfg.eval > 0 && done % cfg.eval == 0) || done == cfg.steps;
        let train_s = t0.elapsed().as_secs_f64();
        let val_s = if eval_now { format!("{:.4}", val_loss(&model, &cfg, &val, micro)) } else { "-".into() };
        println!("step {done}: loss {loss:.4} val {val_s} | {train_s:.2}s/step tok/s {:.0} | lr {lr:.2e} gnorm {norm:.3}", step_tokens as f64 / train_s);
        if eval_now {
            speak(&model, tok.as_ref(), &prompts, cfg.sample_tokens, 0.8, 0.95, 0x5A_3B1E);
        }
        if (cfg.ckpt > 0 && done % cfg.ckpt == 0) || done == cfg.steps {
            let ck = Ckpt { cfg: cfg.clone(), step: done, rng: rng.0, params: model.params_mut().iter().map(|p| p.to_vec()).collect(), opt: opt.clone() };
            match save_ckpt(&ck_path, &ck) { Ok(()) => eprintln!("checkpoint {} at step {done}", ck_path.display()), Err(e) => eprintln!("checkpoint failed: {e}") }
        }
    }
}

fn sample_main(args: &[String]) {
    let out = PathBuf::from(std::env::var("G1_OUT").unwrap_or_else(|_| "g1_out".into()));
    let path = std::env::var("G1_CKPT_PATH").map(PathBuf::from).unwrap_or_else(|_| out.join("ckpt.bin"));
    let ck = load_ckpt(&path).expect("checkpoint");
    let mut model = init_model(&ck.cfg, ck.cfg.seed);
    load_params(&mut model, &ck.params);
    let data = PathBuf::from(std::env::var("G1_DATA").unwrap_or_else(|_| "data/fineweb10B".into()));
    let tok = tokenizer(&data).expect("G1_TOKENIZER");
    let prompts: Vec<String> = if args.is_empty() { PROMPTS.iter().map(|s| s.to_string()).collect() } else { vec![args.join(" ")] };
    eprintln!("{} (step {})", path.display(), ck.step);
    speak(&model, Some(&tok), &prompts, env("G1_MAX_NEW", 128usize), env("G1_TEMP", 0.8f32), env("G1_TOP_P", 0.95f32), env("G1_SEED", 0u64));
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("sample") => sample_main(&args[1..]),
        None | Some("train") => train(),
        Some(o) => { eprintln!("usage: g1_cpu_gpt [train | sample [prompt ...]] (got {o})"); std::process::exit(2) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header(magic: i32, version: i32, n: i32) -> Vec<u8> {
        let mut h = vec![0u8; HEADER_BYTES];
        for (i, w) in [magic, version, n].iter().enumerate() { h[4 * i..4 * i + 4].copy_from_slice(&w.to_le_bytes()); }
        h
    }

    fn tmpdir(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("g1_test_{tag}_{}", std::process::id()));
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn header_parsing() {
        assert_eq!(parse_header(&header(MAGIC, 1, 12345)), Ok(12345));
        assert!(parse_header(&header(MAGIC + 1, 1, 5)).unwrap_err().contains("magic"));
        assert!(parse_header(&header(MAGIC, 2, 5)).unwrap_err().contains("version"));
        assert!(parse_header(&header(MAGIC, 1, 5)[..100]).is_err());
    }

    #[test]
    fn shard_reads_tokens_and_checks_length() {
        let dir = tmpdir("shard");
        let toks: Vec<u16> = vec![50256, 7, 65535, 3, 50256, 9];
        let mut bytes = header(MAGIC, 1, toks.len() as i32);
        for t in &toks { bytes.extend_from_slice(&t.to_le_bytes()); }
        std::fs::write(dir.join("fineweb_train_000001.bin"), &bytes).unwrap();
        let s = Shard::open(&dir.join("fineweb_train_000001.bin")).unwrap();
        assert_eq!(s.n, 6);
        assert_eq!(s.read(1, 3), vec![7, 65535, 3]);
        bytes.push(0);
        std::fs::write(dir.join("bad.bin"), &bytes).unwrap();
        assert!(Shard::open(&dir.join("bad.bin")).is_err());
        let l = Loader::open(&dir).unwrap();
        let w = l.window(4, &mut Rng(1));
        assert!(w == toks[..4].iter().map(|&t| t as u32).collect::<Vec<_>>() || w == toks[2..].iter().map(|&t| t as u32).collect::<Vec<_>>()
            || w == toks[1..5].iter().map(|&t| t as u32).collect::<Vec<_>>());
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn segments_split_at_bos() {
        let s = segments(&[BOS, 1, 2, BOS, 4, BOS], 10, true);
        let got: Vec<(usize, usize)> = s.iter().map(|s| (s.start, s.len)).collect();
        assert_eq!(got, vec![(10, 3), (13, 2), (15, 1)]);
        assert_eq!(segments(&[5, BOS, 6], 0, true).len(), 2);
        assert_eq!(segments(&[5, BOS, 6], 0, false).len(), 1);
        let b = pack(&[vec![BOS, 1, 2, 3], vec![4, BOS, 5, 6]], true);
        assert_eq!(b.tokens, vec![BOS, 1, 2, 4, BOS, 5]);
        assert_eq!(b.targets, vec![1, 2, 3, BOS, 5, 6]);
        assert_eq!(b.segs.iter().map(|s| (s.start, s.len)).collect::<Vec<_>>(), vec![(0, 3), (3, 1), (4, 2)]);
    }

    fn tiny_cfg() -> Cfg {
        Cfg { layers: 2, d: 32, heads: 4, kv_heads: 2, mlp: 64, seq: 16, batch_tokens: 32, micro_tokens: 16, steps: 3,
              lr: 1e-3, min_lr_frac: 0.1, warmup: 1, sched: "cos".into(), cooldown_frac: 0.4, wd: 0.1, beta2: 0.95, clip: 1.0,
              docmask: true, val_tokens: 64, eval: 1, ckpt: 1, seed: 3, sample_tokens: 4, head_chunk: 8, mid: 1 }
    }

    #[test]
    fn checkpoint_round_trip() {
        let cfg = tiny_cfg();
        let mut model = init_model(&cfg, 9);
        let params: Vec<Vec<f32>> = model.params_mut().iter().map(|p| p.to_vec()).collect();
        let opt: Vec<AdamWState> = params.iter().map(|p| AdamWState { m: vec![0.5; p.len()], v: vec![0.25; p.len()], t: 7, beta1: 0.9, beta2: 0.95, eps: 1e-8, weight_decay: 0.1 }).collect();
        let dir = tmpdir("ckpt");
        let path = dir.join("ckpt.bin");
        save_ckpt(&path, &Ckpt { cfg: cfg.clone(), step: 42, rng: 77, params: params.clone(), opt }).unwrap();
        let ck = load_ckpt(&path).unwrap();
        assert_eq!((ck.cfg, ck.step, ck.rng), (cfg.clone(), 42, 77));
        assert_eq!(ck.params, params);
        assert_eq!((ck.opt[0].t, ck.opt[1].m[0]), (7, 0.5));
        let mut other = init_model(&cfg, 10);
        load_params(&mut other, &ck.params);
        let toks: Vec<u32> = vec![BOS, 5, 900, 50000, 7, 7];
        assert_eq!(other.forward_seq_logits(&toks), model.forward_seq_logits(&toks));
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn sampling_respects_greedy_and_top_p() {
        let logits = vec![0.0, 5.0, 1.0, 4.9];
        assert_eq!(sample(&logits, 0.0, 1.0, &mut Rng(0)), 1);
        // A tiny nucleus keeps only the argmax.
        for s in 0..20 { assert_eq!(sample(&logits, 1.0, 1e-3, &mut Rng(s)), 1); }
        let mut seen = [0usize; 4];
        for s in 0..400 { seen[sample(&logits, 1.0, 0.9, &mut Rng(s)) as usize] += 1; }
        assert!(seen[1] > 0 && seen[3] > 0 && seen[0] == 0 && seen[2] == 0, "{seen:?}");
    }

    #[test]
    fn generation_stays_in_rope_range() {
        let cfg = tiny_cfg();
        let model = init_model(&cfg, 1);
        let out = generate(&model, &[BOS, 1, 2], 100, 1.0, 1.0, &mut Rng(4));
        assert!(out.len() <= cfg.seq - 2);
    }
}
