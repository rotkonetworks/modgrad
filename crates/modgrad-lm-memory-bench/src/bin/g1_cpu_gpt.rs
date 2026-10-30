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
//! N-gram hints (record #367, brunborg.com/n-gram-hinted-lm; its
//! `track_1_short/model/gpt.py` and `retrieval.py`), on with
//! G1_HINT_SHARDS > 0 (default 0: none of this runs, output as before).
//! A position's row (cell + candidate next tokens with counts) gives the
//! hint `mean · next_scale[cell] + bucket[cell]` (zero where cell 0), with
//! `mean` the count-weighted mean of the candidates' embeddings read as
//! constants (no gradient reaches the embedding through a hint). The hint
//! is added, times a learned scalar per site, after the embedding (init
//! 0.1), before block G1_MID (8; the record: block 7 of 11) and before the
//! final norm (8); next_scale starts at 4, bucket at 0. Hint params: AdamW
//! betas (0.9, 0.99), no decay, lr × 10 for the scales (next_scale and the
//! three sites), × 1 for bucket; their gradients come from the hook's site
//! gradients ([`HintHook`]), clipped by the model's factor (the clip norm
//! is the model's alone). Training rows: a causal [`StreamIndex`] over the
//! training windows, each step's rows from earlier steps only (replayed on
//! resume). Val rows and sample rows: a [`SlotIndex`] over the first
//! G1_HINT_SHARDS train shards, built at startup before any training state
//! (build peak ≈ table + G1_HINT_ARENA_GB (8) + the corpus as u16; the
//! corpus is dropped after); the val prefix is queried once as one
//! BOS-segmented stream (as H3), so a row near a window start may use up to
//! 19 tokens from before the window. G1_HINT_PART_BITS / G1_HINT_BUCKET_BITS
//! (14 / 14, the record's table; smaller for tests only). Entries per batch
//! are checked against the record's capacities (2 per position in training,
//! 8 at val; the record fails the run past them) and reported, not dropped.
//! With hints: `step N: loss X val Y valnohint Z | ... | hinted F scales
//! in mid out` (F = training positions with a row) and samples come in
//! pairs, `SAMPLE i nohint:` and `SAMPLE i hint:` (same random stream; the
//! hinted one queries the index at every new token). Checkpoints append the
//! hint params and their Adam state after the model's (G1a checkpoints
//! load; their hint params start fresh). `sample` mode uses hints when
//! G1_HINT_SHARDS is set.
//!
//! Deviations from the record's hints: the in site is added to an
//! un-normed residual (the record adds it before smear + norm, so the
//! hint's ratio to the embedding is kept, not to the normed stream; at the
//! mid and out sites the record adds 32·mean(embed std 0.005) to a stream
//! of norm ≈ √d, here embed std is 0.02 into an un-normed stream, so the
//! hint is relatively several times stronger at init: watch the `scales`
//! column early); f32
//! hints (the record casts to bf16); Adam eps 1e-8 (record 1e-10); the
//! gradient clip (which the record lacks) uses the model's norm and scales
//! the hint gradients alike; capacity overflow is a warning (the record
//! fails); training windows are random, not the record's document stream;
//! val rows come from one query of the whole val prefix, not per batch.
//! Memory with hints, beyond G1a's: the table (51.5 GB at 40 shards),
//! briefly + 8 GB corpus + 8 GB arena at build; the stream index ≤ 167 B
//! per training token (measured worst case: all 6-grams distinct; 12 GB at
//! 72M tokens). Each eval runs the val set twice (val, valnohint).
//!
//! PRE-REGISTERED G1b (2026-10-30, reviewed by the lead, before running;
//! G1a at step ~3, nothing of it seen past loss 10.7): G1a's
//! exact config (11 × 512, 4 heads, seq 1024, 65536 tokens/step, 1100
//! steps, lr 2e-3, warmup 100, cosine, wd 0.1, clip 1.0, seed 0, val = the
//! first 10,485,760 val tokens every 275 steps) plus hints:
//! G1_HINT_SHARDS=40 (the 4B-token table of H3) and G1_MID=7 (the record's
//! mid site). Compared with G1a at the same evals. The record: no-hint
//! 3.7454 → hinted 3.274 (−0.47), with a 37B-token val index on a heavily
//! tuned model; H3 at 4B: rows on 17.8% of val positions (d6 13.6, d10
//! 1.7, d20 2.5%), top-candidate precision 32 / 73 / 95% by depth; the
//! post's corpus scaling (1.2B → 3.656, 4.8B → 3.583 for the record).
//! - HINTS HELP if the final `val` (hinted) is ≥ 0.05 below G1a's final
//!   val, and `val` < `valnohint` at every eval after the first.
//! - Reported: val, valnohint, G1a's val at each eval; the val hint
//!   coverage (startup line; H3 says 17.8%) and the hinted training
//!   fraction (from a 72M-token causal stream, far below val's: the
//!   record has the same train/val asymmetry); the final site scales;
//!   tok/s vs G1a; peak RSS; the paired samples verbatim (does the hinted
//!   sample copy corpus text?).
//! - Prediction: the record's 4.8B index gave it 3.7454 → 3.583 (−0.16);
//!   a weaker base with a 4B index: hinted −0.12 vs G1a (HELP YES),
//!   valnohint ≈ G1a's val + 0.02 (the model leans on hints it lacks
//!   there); hinted samples copy corpus phrases more often than nohint.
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
//!
//! RESULT G1a (2026-10-31; result_g1a_seed0; bkk07, 24 threads): STACK
//! SOUND NO. val 5.486 / 4.821 / 4.499 / 4.369 at steps 275 / 550 / 825 /
//! 1100: it falls at every eval but ends 0.17 over the 4.20 bar (predicted
//! 4.05), 0.62 over the record's tuned no-hint 3.7454. ~1970 tok/s when
//! bkk07 was not contended (1600 when it was). Samples at 1100 are fluent
//! web-text fragments with no facts ("The capital of France is usually
//! called the Enaphne, a small town…"). The stack trains, but this plain
//! AdamW recipe at 72M tokens does not reach GPT-2-small quality; the
//! bar measured the recipe as much as the code.
//!
//! RESULT G1b (2026-10-31; result_g1b_seed0; bkk07, 16 threads): HINTS
//! HELP YES. Final val (hinted) 4.154 vs G1a 4.369: −0.215 (bar −0.05,
//! predicted −0.12). val < valnohint at every eval after the first:
//!   step   G1a    val    valnohint
//!   275    5.486  5.194  5.446
//!   550    4.821  4.553  4.759
//!   825    4.499  4.269  4.455
//!   1100   4.369  4.154  4.332
//! valnohint ends 0.04 under G1a (predicted +0.02 over): training with
//! hints did not make the model lean on them; it is slightly better
//! without them too. Val hint coverage 17.77% (0.98 entries/position, as
//! H3); training hinted fraction ~0.06 at the end; final site scales
//! −0.109 / 12.155 / 5.883. ~1700 tok/s on 16 threads (G1a 24); hint table
//! 51.5 GB RSS, peak 67.5 GB. Samples: hinted and no-hint continuations
//! share prefixes and diverge; neither is factual, and no verbatim corpus
//! copying was checked beyond reading them. One seed each.

use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::time::Instant;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use modgrad_io::tokenizer::HfTokenizer;
use modgrad_memory::slot_index::{HintRows, SlotConfig, SlotIndex, StreamIndex, CELLS};
use modgrad_training::optim::{AdamWState, Scheduler, WarmupCosine, WarmupStableDecay};
use modgrad_traits::optim::{adam_bias_correction, adamw_update};
use modgrad_transformer::config::*;
use modgrad_transformer::dims::*;
use modgrad_transformer::model::GptModel;
use modgrad_transformer::seq::{llama_family_model, HookSite, LayerCache, LlamaLayerWeights, ResidualHook, Segment};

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
    /// Every token as u16, read straight into the result (no second copy).
    fn read_all_u16(&self) -> Vec<u16> {
        let mut t = vec![0u16; self.n];
        // SAFETY: u16 has no invalid bit patterns; the byte view covers exactly t's buffer.
        let bytes = unsafe { std::slice::from_raw_parts_mut(t.as_mut_ptr().cast::<u8>(), 2 * self.n) };
        self.file.read_exact_at(bytes, HEADER_BYTES as u64).expect("shard read");
        if cfg!(target_endian = "big") { for x in &mut t { *x = u16::from_le(*x); } }
        t
    }
}

/// The `fineweb_train_*.bin` files of `dir`, sorted.
fn train_paths(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let mut paths: Vec<PathBuf> = std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("fineweb_train_") && n.ends_with(".bin")))
        .collect();
    paths.sort();
    if paths.is_empty() { return Err(format!("no fineweb_train_*.bin in {}", dir.display())); }
    Ok(paths)
}

/// Training windows drawn uniformly over all train shards (by token).
struct Loader { shards: Vec<Shard>, total: usize }

impl Loader {
    fn open(dir: &Path) -> Result<Loader, String> {
        let paths = train_paths(dir)?;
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

// ─── Hints ──────────────────────────────────────────────────

/// Candidate entries a batch may hold, per position of the batch (the
/// record's `TRAIN_ENTRIES` / `VAL_ENTRIES`): a capacity of the whole
/// batch, not a cap per position. Past it the record fails the run; here
/// it is reported and nothing is dropped.
const TRAIN_ENTRIES: usize = 2;
const VAL_ENTRIES: usize = 8;
/// Learning-rate multipliers of [`HintParams::parts`] (next_scale, bucket,
/// site): the record's 10× for every `ret_*scale*`, 1× for the bucket.
const HINT_LR_MUL: [f32; 3] = [10.0, 1.0, 10.0];
/// The record's Adam betas for the hint params.
const HINT_BETAS: (f32, f32) = (0.9, 0.99);

/// Hint settings (env only: not in [`Cfg`], so checkpoints keep G1a's format).
#[derive(Debug, Clone)]
struct HintCfg { shards: usize, slot: SlotConfig }

impl HintCfg {
    /// `None` unless G1_HINT_SHARDS > 0.
    fn from_env() -> Option<HintCfg> {
        let shards = env("G1_HINT_SHARDS", 0usize);
        (shards > 0).then(|| HintCfg { shards, slot: SlotConfig {
            part_bits: env("G1_HINT_PART_BITS", 14u32), bucket_bits: env("G1_HINT_BUCKET_BITS", 14u32), slots: None,
            arena_bytes: (env("G1_HINT_ARENA_GB", 8.0f64) * (1u64 << 30) as f64) as usize,
        } })
    }
}

/// The record's `ret_next_scale [CELLS]`, `ret_bucket_embed [CELLS × D]`
/// and `ret_site_scale_{in, mid, out}` (here `site`, in that order).
#[derive(Debug, Clone, PartialEq)]
struct HintParams { next_scale: Vec<f32>, bucket: Vec<f32>, site: Vec<f32> }

impl HintParams {
    /// The record's warm init.
    fn new(d: usize) -> Self { HintParams { next_scale: vec![4.0; CELLS], bucket: vec![0.0; CELLS * d], site: vec![0.1, 8.0, 8.0] } }
    fn zeros(d: usize) -> Self { HintParams { next_scale: vec![0.0; CELLS], bucket: vec![0.0; CELLS * d], site: vec![0.0; 3] } }
    fn parts(&self) -> [&Vec<f32>; 3] { [&self.next_scale, &self.bucket, &self.site] }
    fn parts_mut(&mut self) -> [&mut Vec<f32>; 3] { [&mut self.next_scale, &mut self.bucket, &mut self.site] }
    /// From checkpoint tensors in [`Self::parts`] order, if they have its shapes.
    fn from_parts(p: &[Vec<f32>], d: usize) -> Option<Self> {
        let ok = p.len() == 3 && p[0].len() == CELLS && p[1].len() == CELLS * d && p[2].len() == 3;
        ok.then(|| HintParams { next_scale: p[0].clone(), bucket: p[1].clone(), site: p[2].clone() })
    }
    fn add(&mut self, o: &HintParams) {
        for (a, b) in self.parts_mut().into_iter().zip(o.parts()) { for (x, y) in a.iter_mut().zip(b) { *x += y; } }
    }
}

/// Rows of a run of positions as the model reads them: a cell per
/// position (0 = no match) and its candidates' tokens, each weighted by its
/// count over the position's total count.
#[derive(Debug, Clone, PartialEq)]
struct Hints { cell: Vec<u16>, off: Vec<u32>, tok: Vec<u32>, w: Vec<f32> }

impl Hints {
    fn new() -> Self { Hints { cell: vec![], off: vec![0], tok: vec![], w: vec![] } }
    /// Append positions `range` of `r`.
    fn extend(&mut self, r: &HintRows, range: std::ops::Range<usize>) {
        for i in range {
            let c = r.cell(i);
            self.cell.push(c as u16);
            if c > 0 {
                let total = r.total(i).max(1) as f32;
                for cand in r.candidates(i) { self.tok.push(cand.token); self.w.push(cand.count as f32 / total); }
            }
            self.off.push(self.tok.len() as u32);
        }
    }
    fn from_rows(r: &HintRows) -> Self { let mut h = Hints::new(); h.extend(r, 0..r.len()); h }
    /// Positions `range` alone.
    fn slice(&self, range: std::ops::Range<usize>) -> Hints {
        let (a, b) = (self.off[range.start] as usize, self.off[range.end] as usize);
        Hints { cell: self.cell[range.clone()].to_vec(), off: self.off[range.start..=range.end].iter().map(|&o| o - a as u32).collect(),
                tok: self.tok[a..b].to_vec(), w: self.w[a..b].to_vec() }
    }
    fn len(&self) -> usize { self.cell.len() }
    fn matched(&self) -> usize { self.cell.iter().filter(|&&c| c > 0).count() }
    fn entries(&self) -> usize { self.tok.len() }
}

/// Per position (`[n × D]` each): the count-weighted mean of its
/// candidates' embeddings, read as constants (no gradient reaches the
/// embedding through a hint), and the hint `mean · next_scale[cell] +
/// bucket[cell]`; both zero at cell 0.
fn hint_vectors(model: &GptModel, hp: &HintParams, hs: &Hints) -> (Vec<f32>, Vec<f32>) {
    let d = model.config.model_dim.get();
    let n = hs.len();
    let (mut mean, mut hint) = (vec![0.0f32; n * d], vec![0.0f32; n * d]);
    let embed = &model.embed;
    mean.par_chunks_mut(d).zip(hint.par_chunks_mut(d)).enumerate().for_each(|(p, (m, h))| {
        let c = hs.cell[p] as usize;
        if c == 0 { return; }
        for j in hs.off[p] as usize..hs.off[p + 1] as usize {
            let w = hs.w[j];
            for (a, e) in m.iter_mut().zip(embed.row_f32(hs.tok[j] as usize)) { *a += w * e; }
        }
        let (s, be) = (hp.next_scale[c], &hp.bucket[c * d..(c + 1) * d]);
        for ((h, m), b) in h.iter_mut().zip(m.iter()).zip(be) { *h = m * s + b; }
    });
    (mean, hint)
}

/// The three injection sites, in [`HintParams::site`] order.
fn hint_sites(mid: usize) -> [HookSite; 3] { [HookSite::BeforeBlock(0), HookSite::BeforeBlock(mid), HookSite::BeforeFinalNorm] }

/// The hints of one batch as a [`ResidualHook`]: adds `site_k · hint` at
/// each site and turns the site gradients back into [`HintParams`]
/// gradients ([`Self::grads`]). If `mid` is 0 the first two sites coincide
/// and their scales add.
struct HintHook<'a> {
    hp: &'a HintParams,
    cell: &'a [u16],
    d: usize,
    sites: [HookSite; 3],
    mean: Vec<f32>,
    hint: Vec<f32>,
    any: bool,
    /// dL/d(hint) summed over sites, and dL/d(site scale).
    dhint: Vec<f32>,
    dsite: [f64; 3],
    /// Test-only mutation: leave site k out of `dhint`.
    #[cfg(test)]
    drop_site: Option<usize>,
}

impl<'a> HintHook<'a> {
    fn new(model: &GptModel, hp: &'a HintParams, hs: &'a Hints, mid: usize) -> Self {
        assert!(mid < model.blocks.len(), "G1_MID {mid} must be a block index (< {})", model.blocks.len());
        let d = model.config.model_dim.get();
        let (mean, hint) = hint_vectors(model, hp, hs);
        HintHook { hp, cell: &hs.cell, d, sites: hint_sites(mid), mean, hint, any: hs.cell.iter().any(|&c| c > 0),
                   dhint: vec![0.0; hs.len() * d], dsite: [0.0; 3], #[cfg(test)] drop_site: None }
    }

    /// Gradients of the hint params from the site gradients received.
    fn grads(&self) -> HintParams {
        let d = self.d;
        let mut g = HintParams::zeros(d);
        for k in 0..3 { g.site[k] = self.dsite[k] as f32; }
        for (p, &c) in self.cell.iter().enumerate() {
            let c = c as usize;
            if c == 0 { continue; }
            let (m, dh) = (&self.mean[p * d..(p + 1) * d], &self.dhint[p * d..(p + 1) * d]);
            g.next_scale[c] += m.iter().zip(dh).map(|(a, b)| a * b).sum::<f32>();
            for (a, b) in g.bucket[c * d..(c + 1) * d].iter_mut().zip(dh) { *a += b; }
        }
        g
    }
}

impl ResidualHook for HintHook<'_> {
    fn inject(&mut self, site: HookSite, _h: &[f32]) -> Option<Vec<f32>> {
        if !self.any || !self.sites.contains(&site) { return None; }
        let s: f32 = (0..3).filter(|&k| self.sites[k] == site).map(|k| self.hp.site[k]).sum();
        Some(self.hint.par_iter().map(|x| x * s).collect())
    }

    fn grad(&mut self, site: HookSite, dh: &[f32]) {
        let d = self.d;
        for k in (0..3).filter(|&k| self.sites[k] == site) {
            let cell = self.cell;
            self.dsite[k] += self.hint.par_chunks(d).zip(dh.par_chunks(d)).zip(cell.par_iter())
                .filter(|(_, c)| **c > 0)
                .map(|((h, g), _)| h.iter().zip(g).map(|(a, b)| (a * b) as f64).sum::<f64>()).sum::<f64>();
            #[cfg(test)]
            if self.drop_site == Some(k) { continue; }
            let s = self.hp.site[k];
            self.dhint.par_chunks_mut(d).zip(dh.par_chunks(d)).zip(cell.par_iter()).filter(|(_, c)| **c > 0)
                .for_each(|((a, g), _)| for (x, y) in a.iter_mut().zip(g) { *x += s * y; });
        }
    }
}

/// What generation needs to hint: the index, the params and the mid site.
struct HintCtx<'a> { idx: &'a SlotIndex, hp: &'a HintParams, mid: usize }

impl HintCtx<'_> {
    /// Hints `[range.len() × D]` of positions `range` of `ctx`.
    fn vectors(&self, model: &GptModel, ctx: &[u16], range: std::ops::Range<usize>) -> Vec<f32> {
        let rows = self.idx.query_range(ctx, Some(BOS as u16), range);
        hint_vectors(model, self.hp, &Hints::from_rows(&rows)).1
    }
}

/// `/proc/self/status` field in bytes (0 if unavailable).
fn status_bytes(field: &str) -> u64 {
    let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    s.lines().find(|l| l.starts_with(field)).and_then(|l| l.split_whitespace().nth(1)?.parse::<u64>().ok()).map_or(0, |kb| kb * 1024)
}

/// The [`SlotIndex`] over the first `hc.shards` train shards of `data`,
/// each shard one stream (the build hashes across BOS, as the record's);
/// the corpus is dropped before returning.
fn build_slot_index(data: &Path, hc: &HintCfg) -> SlotIndex {
    let paths = train_paths(data).expect("train shards");
    assert!(paths.len() >= hc.shards, "G1_HINT_SHARDS {} but {} train shards in {}", hc.shards, paths.len(), data.display());
    let t0 = Instant::now();
    let corpus: Vec<Vec<u16>> = paths[..hc.shards].par_iter().map(|p| Shard::open(p).expect("hint shard").read_all_u16()).collect();
    let tokens: usize = corpus.iter().map(|s| s.len()).sum();
    let read_s = t0.elapsed().as_secs_f64();
    eprintln!("hint index: {} shards, {tokens} tokens read in {read_s:.1}s; table {:.1} GB planned", hc.shards, hc.slot.table_bytes(tokens) as f64 / 1e9);
    let t0 = Instant::now();
    let refs: Vec<&[u16]> = corpus.iter().map(|s| s.as_slice()).collect();
    let idx = SlotIndex::build(&refs, &hc.slot);
    drop(refs);
    drop(corpus);
    let st = idx.stats();
    println!("  hints: slot index over {} train shards ({:.1}M tokens): {:.2} GB table, {} slots, {:.2}% dropped, read {read_s:.1}s build {:.1}s; rss {:.2} GB (peak {:.2})",
        hc.shards, tokens as f64 / 1e6, idx.table_bytes() as f64 / 1e9, st.slots, 100.0 * st.dropped as f64 / st.entries.max(1) as f64,
        t0.elapsed().as_secs_f64(), status_bytes("VmRSS:") as f64 / 1e9, status_bytes("VmHWM:") as f64 / 1e9);
    idx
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
/// at the RoPE table's length. With `hint`, every position's hint (the
/// prompt's at once, then each new token's from the context so far) is
/// added at the three sites, as in training.
fn generate(model: &GptModel, prompt: &[u32], max_new: usize, temp: f32, top_p: f32, rng: &mut Rng, hint: Option<&HintCtx>) -> Vec<u32> {
    let d = model.config.model_dim.get();
    let limit = model.rope.max_seq_len();
    let prompt = &prompt[prompt.len().saturating_sub(limit - 1)..];
    let mut caches = vec![LayerCache::default(); model.blocks.len()];
    let mut out = Vec::new();
    let mut h = model.embed_seq(prompt);
    let mut ctx: Vec<u16> = if hint.is_some() { prompt.iter().map(|&t| t as u16).collect() } else { vec![] };
    let mut add = hint.map(|hc| hc.vectors(model, &ctx, 0..ctx.len()));
    let mut pos = prompt.len();
    loop {
        forward_new(model, &mut caches, &mut h, hint.zip(add.as_deref()));
        let n = h.len() / d;
        let logits = model.logits_rows(&h, &[n - 1]).0;
        let tok = sample(&logits, temp, top_p, rng);
        if tok == BOS { break; }
        out.push(tok);
        if out.len() >= max_new || pos >= limit { break; }
        h = model.embed_seq(&[tok]);
        if let Some(hc) = hint {
            ctx.push(tok as u16);
            add = Some(hc.vectors(model, &ctx, ctx.len() - 1..ctx.len()));
        }
        pos += 1;
    }
    out
}

/// New rows `h` through every block with the KV caches; with `hint`
/// (`[rows × D]` hints for these rows), `site_k · hint` is added before
/// block 0, before block `mid` and after the last block.
fn forward_new(model: &GptModel, caches: &mut [LayerCache], h: &mut [f32], hint: Option<(&HintCtx, &[f32])>) {
    let axpy = |h: &mut [f32], s: f32, x: &[f32]| for (a, b) in h.iter_mut().zip(x) { *a += s * b; };
    for (li, (b, c)) in model.blocks.iter().zip(caches.iter_mut()).enumerate() {
        if let Some((hc, x)) = hint {
            if li == 0 { axpy(h, hc.hp.site[0], x); }
            if li == hc.mid { axpy(h, hc.hp.site[1], x); }
        }
        b.forward_incremental(h, &model.rope, &model.lambdas, c, None);
    }
    if let Some((hc, x)) = hint { axpy(h, hc.hp.site[2], x); }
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
/// training documents do. With `hint`, two lines per prompt, `SAMPLE i
/// nohint:` and `SAMPLE i hint:`, from two copies of the same random
/// stream (the nohint lines equal the lines without `hint`).
#[allow(clippy::too_many_arguments)]
fn speak(model: &GptModel, tok: Option<&HfTokenizer>, prompts: &[String], max_new: usize, temp: f32, top_p: f32, seed: u64, hint: Option<&HintCtx>) {
    let Some(tok) = tok else { return };
    let (mut rng, mut rng_h) = (Rng(seed), Rng(seed));
    let text = |ids: &[u32]| tok.decode(ids).unwrap_or_else(|e| format!("<decode error: {e}>"));
    for (i, p) in prompts.iter().enumerate() {
        let ids: Vec<u32> = std::iter::once(BOS).chain(tok.encode(p).expect("encode")).collect();
        let cont = generate(model, &ids, max_new, temp, top_p, &mut rng, None);
        match hint {
            None => println!("SAMPLE {i}: {}", escape(&format!("{p}{}", text(&cont)))),
            Some(hc) => {
                println!("SAMPLE {i} nohint: {}", escape(&format!("{p}{}", text(&cont))));
                let cont = generate(model, &ids, max_new, temp, top_p, &mut rng_h, Some(hc));
                println!("SAMPLE {i} hint: {}", escape(&format!("{p}{}", text(&cont))));
            }
        }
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
/// windows per forward. With `hint`: the hint params and the rows of val
/// positions `0..windows · seq` (one row per input position).
fn val_loss(model: &GptModel, cfg: &Cfg, val: &[u32], micro: usize, hint: Option<(&HintParams, &Hints)>) -> f32 {
    let wins: Vec<Vec<u32>> = (0..(val.len() - 1) / cfg.seq).map(|i| val[i * cfg.seq..(i + 1) * cfg.seq + 1].to_vec()).collect();
    let (mut sum, mut n) = (0.0f64, 0usize);
    for (ci, chunk) in wins.chunks(micro).enumerate() {
        let b = pack(chunk, cfg.docmask);
        let l = match hint {
            None => model.lm_loss(&b.tokens, &b.segs, &b.rows, &b.targets, None, cfg.head_chunk),
            Some((hp, all)) => {
                let a = ci * micro * cfg.seq;
                let hs = all.slice(a..a + b.tokens.len());
                if hs.entries() > VAL_ENTRIES * hs.len() {
                    eprintln!("warning: val batch {ci} holds {} hint entries, past the record's capacity {}", hs.entries(), VAL_ENTRIES * hs.len());
                }
                let mut hk = HintHook::new(model, hp, &hs, cfg.mid);
                model.lm_loss(&b.tokens, &b.segs, &b.rows, &b.targets, Some(&mut hk), cfg.head_chunk)
            }
        };
        sum += l as f64 * b.rows.len() as f64;
        n += b.rows.len();
    }
    (sum / n.max(1) as f64) as f32
}

// ─── Training ───────────────────────────────────────────────

/// Adam state of the hint params (record betas, no decay).
fn hint_opt(hp: &HintParams) -> Vec<AdamWState> {
    hp.parts().iter().map(|p| AdamWState { m: vec![0.0; p.len()], v: vec![0.0; p.len()], t: 0, beta1: HINT_BETAS.0, beta2: HINT_BETAS.1,
        eps: 1e-8, weight_decay: 0.0 }).collect()
}

/// Hint params (and their Adam state) stored after the model's `n`
/// tensors of a checkpoint, if it has them.
fn ckpt_hints(params: &[Vec<f32>], opt: Option<&[AdamWState]>, n: usize, d: usize) -> Option<(HintParams, Option<Vec<AdamWState>>)> {
    let hp = HintParams::from_parts(params.get(n..)?, d)?;
    Some((hp, opt.and_then(|o| o.get(n..)).filter(|o| o.len() == 3).map(|o| o.to_vec())))
}

fn train() {
    let mut cfg = Cfg::from_env();
    let hcfg = HintCfg::from_env();
    let data = PathBuf::from(std::env::var("G1_DATA").unwrap_or_else(|_| "data/fineweb10B".into()));
    // The hint table first: its build peak (table + arena + corpus) comes before any training state.
    let slot = hcfg.as_ref().map(|hc| build_slot_index(&data, hc));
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
    if hcfg.is_some() { assert!(cfg.mid < cfg.layers, "G1_MID {} must be < G1_LAYERS {}", cfg.mid, cfg.layers); }
    let mut model = init_model(&cfg, cfg.seed);
    let sizes: Vec<usize> = model.params_mut().iter().map(|p| p.len()).collect();
    let n_params: usize = sizes.iter().sum();
    let mut opt: Vec<AdamWState> = sizes.iter().map(|&n| AdamWState {
        m: vec![0.0; n], v: vec![0.0; n], t: 0, beta1: 0.9, beta2: cfg.beta2, eps: 1e-8,
        weight_decay: 0.0, // set per tensor below
    }).collect();
    let d = cfg.d;
    for (st, &n) in opt.iter_mut().zip(&sizes) { st.weight_decay = if n == d { 0.0 } else { cfg.wd }; }
    let mut hp = HintParams::new(d);
    let mut hopt = hint_opt(&hp);
    let mut rng = Rng(cfg.seed ^ 0xDA7A);
    let mut step0 = 0;
    if let Some(ck) = resume {
        let n = sizes.len();
        assert!(ck.params.len() == n || ck.params.len() == n + 3, "checkpoint parameter count");
        load_params(&mut model, &ck.params[..n]);
        let stored = ckpt_hints(&ck.params, Some(&ck.opt), n, d);
        if hcfg.is_some() {
            match stored {
                Some((p, Some(o))) => { hp = p; hopt = o; }
                _ => eprintln!("checkpoint has no hint params: they start fresh"),
            }
        } else if stored.is_some() {
            eprintln!("warning: checkpoint has hint params but G1_HINT_SHARDS is off: they are dropped");
        }
        let mut ck_opt = ck.opt;
        ck_opt.truncate(n);
        assert_eq!(ck_opt.len(), opt.len(), "checkpoint optimizer state");
        opt = ck_opt;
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

    // Val rows: the val prefix as one BOS-segmented stream, queried once.
    let val_hints = slot.as_ref().map(|idx| {
        let t0 = Instant::now();
        let v16: Vec<u16> = val.iter().map(|&t| t as u16).collect();
        let n = (val.len() - 1) / cfg.seq * cfg.seq;
        let hs = Hints::from_rows(&idx.query_range(&v16, Some(BOS as u16), 0..n));
        println!("  hints: val rows on {:.2}% of {n} positions ({:.2} entries/position), queried in {:.1}s; mid site before block {}; training rows causal (stream index)",
            100.0 * hs.matched() as f64 / n.max(1) as f64, hs.entries() as f64 / n.max(1) as f64, t0.elapsed().as_secs_f64(), cfg.mid);
        hs
    });
    let mut stream = hcfg.as_ref().map(|_| StreamIndex::new(Some(BOS)));
    let draw = |rng: &mut Rng| -> Vec<Vec<u32>> { (0..accum * micro).map(|_| loader.window(cfg.seq + 1, rng)).collect() };
    if let Some(s) = stream.as_mut().filter(|_| step0 > 0) {
        // The stream index isn't checkpointed: replay the windows of the steps done.
        let t0 = Instant::now();
        let mut r = Rng(cfg.seed ^ 0xDA7A);
        for _ in 0..step0 { let w = draw(&mut r); s.step(&w.iter().map(Vec::as_slice).collect::<Vec<_>>()); }
        assert_eq!(r.0, rng.0, "replayed windows do not reach the checkpoint's data position");
        eprintln!("hint stream index: replayed {step0} steps ({} tokens) in {:.1}s", s.len(), t0.elapsed().as_secs_f64());
    }
    let hint_ctx = slot.as_ref().map(|idx| (idx, cfg.mid));

    for step in step0..cfg.steps {
        let t0 = Instant::now();
        let mut total: Option<modgrad_transformer::seq::ModelGrads> = None;
        let mut loss_sum = 0.0f64;
        // The step's windows in the order the micro-batches use them (the rng's only use).
        let wins = draw(&mut rng);
        let rows = stream.as_mut().map(|s| s.step(&wins.iter().map(Vec::as_slice).collect::<Vec<_>>()));
        let mut hgrad = rows.as_ref().map(|_| HintParams::zeros(d));
        let (mut matched, mut entries) = (0usize, 0usize);
        for (mi, chunk) in wins.chunks(micro).enumerate() {
            let b = pack(chunk, cfg.docmask);
            let (l, g) = match (&rows, hgrad.as_mut()) {
                (Some(rows), Some(hg)) => {
                    let mut hs = Hints::new();
                    for r in &rows[mi * micro..mi * micro + chunk.len()] { hs.extend(r, 0..cfg.seq); }
                    (matched, entries) = (matched + hs.matched(), entries + hs.entries());
                    let mut hk = HintHook::new(&model, &hp, &hs, cfg.mid);
                    let out = model.lm_grads_hooked(&b.tokens, &b.segs, &b.rows, &b.targets, None, Some(&mut hk), cfg.head_chunk);
                    hg.add(&hk.grads());
                    out
                }
                _ => model.lm_grads_hooked(&b.tokens, &b.segs, &b.rows, &b.targets, None, None, cfg.head_chunk),
            };
            loss_sum += l as f64;
            match &mut total { None => total = Some(g), Some(t) => t.add(&g) }
        }
        if entries > TRAIN_ENTRIES * step_tokens {
            eprintln!("warning: step {} holds {entries} hint entries, past the record's capacity {}", step + 1, TRAIN_ENTRIES * step_tokens);
        }
        let g = total.unwrap();
        let parts = g.parts();
        let inv = 1.0 / accum as f32;
        let norm = (parts.par_iter().map(|p| p.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>()).sum::<f64>()).sqrt() as f32 * inv;
        let scale = inv * if cfg.clip > 0.0 && norm > cfg.clip { cfg.clip / norm } else { 1.0 };
        let lr = cfg.lr_at(step);
        const C: usize = 1 << 15;
        for ((w, gp), st) in model.params_mut().into_iter().zip(parts).zip(opt.iter_mut()) {
            st.t += 1;
            let (bc1, bc2) = adam_bias_correction(st.beta1, st.beta2, st.t as u32);
            let (b1, b2, eps, wd) = (st.beta1, st.beta2, st.eps, st.weight_decay);
            w.par_chunks_mut(C).zip(gp.par_chunks(C)).zip(st.m.par_chunks_mut(C).zip(st.v.par_chunks_mut(C)))
                .for_each(|((w, g), (m, v))| adamw_update(w, g, m, v, lr, b1, b2, eps, wd, bc1, bc2, scale));
        }
        if let Some(hg) = &hgrad {
            for (k, ((w, gp), st)) in hp.parts_mut().into_iter().zip(hg.parts()).zip(hopt.iter_mut()).enumerate() {
                st.t += 1;
                let (bc1, bc2) = adam_bias_correction(st.beta1, st.beta2, st.t as u32);
                adamw_update(w, gp, &mut st.m, &mut st.v, lr * HINT_LR_MUL[k], st.beta1, st.beta2, st.eps, st.weight_decay, bc1, bc2, scale);
            }
        }
        model.retie();
        let loss = loss_sum / accum as f64;
        let done = step + 1;
        let eval_now = (cfg.eval > 0 && done % cfg.eval == 0) || done == cfg.steps;
        let train_s = t0.elapsed().as_secs_f64();
        let val_s = if eval_now { format!("{:.4}", val_loss(&model, &cfg, &val, micro, val_hints.as_ref().map(|h| (&hp, h)))) } else { "-".into() };
        if val_hints.is_some() {
            let vn = if eval_now { format!("{:.4}", val_loss(&model, &cfg, &val, micro, None)) } else { "-".into() };
            println!("step {done}: loss {loss:.4} val {val_s} valnohint {vn} | {train_s:.2}s/step tok/s {:.0} | lr {lr:.2e} gnorm {norm:.3} | hinted {:.4} scales {:.3} {:.3} {:.3}",
                step_tokens as f64 / train_s, matched as f64 / step_tokens as f64, hp.site[0], hp.site[1], hp.site[2]);
        } else {
            println!("step {done}: loss {loss:.4} val {val_s} | {train_s:.2}s/step tok/s {:.0} | lr {lr:.2e} gnorm {norm:.3}", step_tokens as f64 / train_s);
        }
        if eval_now {
            let hc = hint_ctx.map(|(idx, mid)| HintCtx { idx, hp: &hp, mid });
            speak(&model, tok.as_ref(), &prompts, cfg.sample_tokens, 0.8, 0.95, 0x5A_3B1E, hc.as_ref());
        }
        if (cfg.ckpt > 0 && done % cfg.ckpt == 0) || done == cfg.steps {
            let mut params: Vec<Vec<f32>> = model.params_mut().iter().map(|p| p.to_vec()).collect();
            let mut opts = opt.clone();
            if hcfg.is_some() { params.extend(hp.parts().iter().map(|p| p.to_vec())); opts.extend(hopt.iter().cloned()); }
            let ck = Ckpt { cfg: cfg.clone(), step: done, rng: rng.0, params, opt: opts };
            match save_ckpt(&ck_path, &ck) { Ok(()) => eprintln!("checkpoint {} at step {done}", ck_path.display()), Err(e) => eprintln!("checkpoint failed: {e}") }
        }
    }
}

fn sample_main(args: &[String]) {
    let hcfg = HintCfg::from_env();
    let data = PathBuf::from(std::env::var("G1_DATA").unwrap_or_else(|_| "data/fineweb10B".into()));
    let slot = hcfg.as_ref().map(|hc| build_slot_index(&data, hc));
    let out = PathBuf::from(std::env::var("G1_OUT").unwrap_or_else(|_| "g1_out".into()));
    let path = std::env::var("G1_CKPT_PATH").map(PathBuf::from).unwrap_or_else(|_| out.join("ckpt.bin"));
    let ck = load_ckpt(&path).expect("checkpoint");
    let mut model = init_model(&ck.cfg, ck.cfg.seed);
    let n = model.params_mut().len();
    assert!(ck.params.len() == n || ck.params.len() == n + 3, "checkpoint parameter count");
    load_params(&mut model, &ck.params[..n]);
    let hp = match ckpt_hints(&ck.params, None, n, ck.cfg.d) {
        Some((p, _)) => p,
        None => {
            if slot.is_some() { eprintln!("checkpoint has no hint params: hinted samples use the initial ones"); }
            HintParams::new(ck.cfg.d)
        }
    };
    let tok = tokenizer(&data).expect("G1_TOKENIZER");
    let prompts: Vec<String> = if args.is_empty() { PROMPTS.iter().map(|s| s.to_string()).collect() } else { vec![args.join(" ")] };
    eprintln!("{} (step {})", path.display(), ck.step);
    if slot.is_some() { assert!(ck.cfg.mid < ck.cfg.layers, "checkpoint mid {} ≥ layers {}", ck.cfg.mid, ck.cfg.layers); }
    let hc = slot.as_ref().map(|idx| HintCtx { idx, hp: &hp, mid: ck.cfg.mid });
    speak(&model, Some(&tok), &prompts, env("G1_MAX_NEW", 128usize), env("G1_TEMP", 0.8f32), env("G1_TOP_P", 0.95f32), env("G1_SEED", 0u64), hc.as_ref());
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
        let out = generate(&model, &[BOS, 1, 2], 100, 1.0, 1.0, &mut Rng(4), None);
        assert!(out.len() <= cfg.seq - 2);
    }

    // ─── Hints ───

    /// Phrases of a small bank, so 6/10/20-grams repeat with varied continuations.
    fn phrase_stream(seed: u64, n: usize) -> Vec<u16> {
        let mut r = Rng(7);
        let bank: Vec<Vec<u16>> = (0..6).map(|_| (0..8 + r.below(14)).map(|_| 100 + r.below(40) as u16).collect()).collect();
        let mut r = Rng(seed);
        let mut t = vec![BOS as u16];
        while t.len() < n {
            t.extend_from_slice(&bank[r.below(bank.len())]);
            if r.below(3) == 0 { t.push(100 + r.below(40) as u16); }
        }
        t.truncate(n);
        t
    }

    fn tiny_index() -> SlotIndex {
        let corpus = [phrase_stream(1, 3000), phrase_stream(2, 3000)];
        let refs: Vec<&[u16]> = corpus.iter().map(|s| s.as_slice()).collect();
        SlotIndex::build(&refs, &SlotConfig { part_bits: 4, bucket_bits: 4, slots: None, arena_bytes: 1 << 20 })
    }

    /// A 2-layer model, a 40-token sequence with hints on most positions,
    /// and hint params away from their init (so every gradient term shows).
    fn hint_setup() -> (GptModel, Vec<u32>, Hints, HintParams) {
        let cfg = Cfg { seq: 64, ..tiny_cfg() };
        let model = init_model(&cfg, 5);
        let t16 = phrase_stream(9, 40);
        let hs = Hints::from_rows(&tiny_index().query(&t16, Some(BOS as u16)));
        assert!(hs.matched() > 20 && hs.cell.iter().collect::<std::collections::HashSet<_>>().len() >= 3, "too few hints: {:?}", hs.cell);
        let mut hp = HintParams::new(cfg.d);
        let mut r = Rng(11);
        for x in hp.bucket.iter_mut() { *x = r.normal() * 0.1; }
        for x in hp.next_scale.iter_mut() { *x = 2.0 + r.normal(); }
        hp.site = vec![0.7, 1.5, 2.0];
        (model, t16.iter().map(|&t| t as u32).collect(), hs, hp)
    }

    /// Worst violation of the FD tolerance (> 1 fails) over every used
    /// next_scale, some bucket entries and the three sites, with the hook's
    /// gradients (`drop_site`: the mutation); asserts unused cells get 0.
    fn hint_fd_violation(mid: usize, drop_site: Option<usize>) -> f32 {
        let (model, toks, hs, hp) = hint_setup();
        let d = model.config.model_dim.get();
        let n = toks.len() - 1;
        let (inp, targets) = (&toks[..n], &toks[1..]);
        let hs = hs.slice(0..n);
        let segs = segments(inp, 0, true);
        let rows: Vec<usize> = (0..n).collect();
        let mut hk = HintHook::new(&model, &hp, &hs, mid);
        hk.drop_site = drop_site;
        model.lm_grads_hooked(inp, &segs, &rows, targets, None, Some(&mut hk), 7);
        let g = hk.grads();
        let used: std::collections::BTreeSet<usize> = hs.cell.iter().map(|&c| c as usize).filter(|&c| c > 0).collect();
        for c in 0..CELLS {
            if !used.contains(&c) {
                assert_eq!(g.next_scale[c], 0.0, "unused cell {c}");
                assert!(g.bucket[c * d..(c + 1) * d].iter().all(|&x| x == 0.0), "unused cell {c}");
            }
        }
        let loss = |p: &HintParams| model.lm_loss(inp, &segs, &rows, targets, Some(&mut HintHook::new(&model, p, &hs, mid)), 7);
        let mut probes: Vec<(usize, usize)> = used.iter().map(|&c| (0, c)).collect();
        for &c in used.iter().take(3) { for i in [0, 7, d - 1] { probes.push((1, c * d + i)); } }
        probes.extend((0..3).map(|k| (2, k)));
        let eps = 1e-2f32;
        let mut worst = 0.0f32;
        for (part, i) in probes {
            let (mut p, mut m) = (hp.clone(), hp.clone());
            p.parts_mut()[part][i] += eps;
            m.parts_mut()[part][i] -= eps;
            let fd = (loss(&p) - loss(&m)) / (2.0 * eps);
            let an = g.parts()[part][i];
            worst = worst.max((fd - an).abs() / (2e-2 * (fd.abs() + an.abs()) + 2e-4));
        }
        worst
    }

    /// The hint params' hand-written gradients match finite differences,
    /// with distinct sites and with the in and mid sites coinciding.
    #[test]
    fn hint_grads_match_fd() {
        for mid in [1, 0] {
            let v = hint_fd_violation(mid, None);
            eprintln!("mid {mid}: FD violation {v}");
            assert!(v < 1.0, "mid {mid}: FD violation {v}");
        }
    }

    /// The FD check catches a gradient that leaves out one site's term.
    #[test]
    fn hint_fd_catches_a_dropped_site() {
        for k in 0..3 {
            let v = hint_fd_violation(1, Some(k));
            eprintln!("dropped site {k}: FD violation {v}");
            assert!(v > 1.0, "dropping site {k} went unnoticed (violation {v})");
        }
    }

    /// Hinted incremental decoding (prompt at once, and token by token
    /// with each new token's hint from the context so far) equals a
    /// full-sequence forward with the hints added at the three sites, whose
    /// loss equals `lm_loss` with the training hook.
    #[test]
    fn hinted_decoding_matches_full_forward() {
        let (model, toks, _, hp) = hint_setup();
        let idx = tiny_index();
        let d = model.config.model_dim.get();
        let nl = model.blocks.len();
        let t16: Vec<u16> = toks.iter().map(|&t| t as u16).collect();
        let n = toks.len();
        for mid in [1, 0] {
            let hc = HintCtx { idx: &idx, hp: &hp, mid };
            let hint = hc.vectors(&model, &t16, 0..n);
            assert!(hint.iter().any(|&x| x != 0.0));
            let axpy = |h: &mut [f32], s: f32| for (a, b) in h.iter_mut().zip(&hint) { *a += s * b; };
            let segs = modgrad_transformer::seq::single_segment(n);
            let mut full = model.embed_seq(&toks);
            axpy(&mut full, hp.site[0]);
            model.forward_blocks_seq(&mut full, &segs, 0..mid);
            axpy(&mut full, hp.site[1]);
            model.forward_blocks_seq(&mut full, &segs, mid..nl);
            axpy(&mut full, hp.site[2]);

            let close = |a: &[f32], b: &[f32], what: &str| {
                let m = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
                assert!(m < 1e-3, "mid {mid} {what}: max diff {m}");
            };
            let mut caches = vec![LayerCache::default(); nl];
            let mut h = model.embed_seq(&toks);
            forward_new(&model, &mut caches, &mut h, Some((&hc, &hint)));
            close(&h, &full, "all at once");

            let mut caches = vec![LayerCache::default(); nl];
            for t in 0..n {
                let mut h = model.embed_seq(&toks[t..t + 1]);
                let x = hc.vectors(&model, &t16[..t + 1], t..t + 1);
                forward_new(&model, &mut caches, &mut h, Some((&hc, &x)));
                close(&h, &full[t * d..(t + 1) * d], "token by token");
            }

            let rows: Vec<usize> = (0..n - 1).collect();
            let (logits, _) = model.logits_rows(&full, &rows);
            let (ce, _) = modgrad_transformer::seq::cross_entropy_rows(&logits, &toks[1..], VOCAB);
            let hs = Hints::from_rows(&idx.query(&t16, Some(BOS as u16)));
            let l = model.lm_loss(&toks, &segs, &rows, &toks[1..], Some(&mut HintHook::new(&model, &hp, &hs, mid)), 5);
            assert!((ce - l).abs() < 1e-4, "mid {mid}: decode CE {ce} vs hooked lm_loss {l}");
        }
    }

    /// Positions queried on their own equal the same positions of a whole
    /// query (full context either way); slices re-base offsets.
    #[test]
    fn hint_rows_slice_like_a_range_query() {
        let idx = tiny_index();
        let t = phrase_stream(4, 300);
        let all = Hints::from_rows(&idx.query(&t, Some(BOS as u16)));
        assert_eq!(all.len(), 300);
        for (a, b) in [(0, 300), (17, 140), (250, 300), (60, 60)] {
            assert_eq!(all.slice(a..b), Hints::from_rows(&idx.query_range(&t, Some(BOS as u16), a..b)), "{a}..{b}");
        }
        for p in 0..all.len() {
            let w: f32 = all.w[all.off[p] as usize..all.off[p + 1] as usize].iter().sum();
            assert!(if all.cell[p] == 0 { w == 0.0 } else { (w - 1.0).abs() < 1e-5 }, "position {p}: weights sum {w}");
        }
    }

    /// Hint params ride after the model's tensors in a checkpoint; a
    /// G1a checkpoint (model tensors only) has none.
    #[test]
    fn checkpoint_hint_params() {
        let d = 32;
        let model_parts = vec![vec![1.0f32; 5], vec![2.0; 3]];
        assert!(ckpt_hints(&model_parts, None, 2, d).is_none());
        let mut hp = HintParams::new(d);
        hp.site[1] = 3.5;
        let mut with = model_parts.clone();
        with.extend(hp.parts().iter().map(|p| p.to_vec()));
        let mut opt: Vec<AdamWState> = (0..2).map(|_| AdamWState { m: vec![], v: vec![], t: 1, beta1: 0.9, beta2: 0.95, eps: 1e-8, weight_decay: 0.1 }).collect();
        opt.extend(hint_opt(&hp));
        let (got, o) = ckpt_hints(&with, Some(&opt), 2, d).unwrap();
        assert_eq!(got, hp);
        assert_eq!(o.unwrap().iter().map(|s| (s.beta2, s.weight_decay)).collect::<Vec<_>>(), vec![(0.99, 0.0); 3]);
        assert!(ckpt_hints(&with, None, 2, d + 1).is_none(), "wrong width");
    }
}
