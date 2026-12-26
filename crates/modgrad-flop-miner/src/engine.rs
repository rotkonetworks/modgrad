//! Serialized single-request inference + same-pass TOPLOC final-norm capture engine.
//!
//! Backends:
//! - `ResidentRocm` (`--features rocm`): zero-overhead GPU-resident Qwen2.5 via
//!   `GptModelResident::forward_last_with_hidden`.
//! - `CpuQwen`: pure-Rust `f32` engine supporting both Qwen2.5 and Qwen3 (`q_norm`/`k_norm`).
//! - `MockReference`: deterministic `reference_hidden` mode for CI & loopback self-tests.

use std::collections::VecDeque;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use modgrad_io::hf_qwen::CpuQwenEngine;
use modgrad_io::obs::{ObsClient, ObsRow};
use modgrad_io::tokenizer::HfTokenizer;
use serde_json::{json, Value};

use crate::decode_policy::{decode_policy_hash, resolve_sampling, SamplingError};
use crate::modelpack::{hex_decode_32, hex_encode, pack_dir};
use crate::toploc::{
    flatten_messages, produce_lanes, reference_hidden, FINAL_NORM_WIRE_INDEX,
};

#[derive(Debug, Clone)]
pub struct EngineConfig {
    pub model_name: String,
    pub model_dir: Option<String>,
    pub model_hash: Option<String>,
    pub precision: String,
    pub decode_policy_json: Option<String>,
    pub decode_policy_hash: Option<String>,
    pub max_model_len: usize,
    pub max_new_tokens: usize,
    pub mock_reference: bool,
    pub obs_url: Option<String>,
    pub obs_token: Option<String>,
    pub obs_run: Option<String>,
}

/// Live telemetry shared between the HTTP server thread and the CLI / GUI.
pub struct MinerMetrics {
    pub requests_served: AtomicU64,
    pub requests_failed: AtomicU64,
    pub prompt_tokens: AtomicU64,
    pub completion_tokens: AtomicU64,
    pub toploc_captures: AtomicU64,
    inner: Mutex<MetricsInner>,
}

#[derive(Default, Clone)]
pub struct MetricsSnapshot {
    pub last_tok_per_s: f64,
    pub last_ttft_ms: f64,
    pub last_lanes: Vec<i16>,
    pub last_producer: String,
    pub logs: Vec<String>,
}

struct MetricsInner {
    last_tok_per_s: f64,
    last_ttft_ms: f64,
    last_lanes: Vec<i16>,
    last_producer: String,
    logs: VecDeque<String>,
}

impl MinerMetrics {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            requests_served: AtomicU64::new(0),
            requests_failed: AtomicU64::new(0),
            prompt_tokens: AtomicU64::new(0),
            completion_tokens: AtomicU64::new(0),
            toploc_captures: AtomicU64::new(0),
            inner: Mutex::new(MetricsInner {
                last_tok_per_s: 0.0,
                last_ttft_ms: 0.0,
                last_lanes: Vec::new(),
                last_producer: String::new(),
                logs: VecDeque::with_capacity(200),
            }),
        })
    }

    pub fn push_log(&self, line: impl Into<String>) {
        let mut g = self.inner.lock().unwrap();
        if g.logs.len() >= 200 {
            g.logs.pop_front();
        }
        g.logs.push_back(line.into());
    }

    pub fn record_turn(
        &self,
        prompt_toks: usize,
        completion_toks: usize,
        ttft_ms: f64,
        tok_per_s: f64,
        producer: &str,
        lanes: &[i16],
    ) {
        self.requests_served.fetch_add(1, Ordering::Relaxed);
        self.prompt_tokens.fetch_add(prompt_toks as u64, Ordering::Relaxed);
        self.completion_tokens.fetch_add(completion_toks as u64, Ordering::Relaxed);
        self.toploc_captures.fetch_add(1, Ordering::Relaxed);
        let mut g = self.inner.lock().unwrap();
        g.last_ttft_ms = ttft_ms;
        g.last_tok_per_s = tok_per_s;
        g.last_producer = producer.to_string();
        g.last_lanes = lanes.to_vec();
    }

    pub fn snapshot(&self) -> MetricsSnapshot {
        let g = self.inner.lock().unwrap();
        MetricsSnapshot {
            last_tok_per_s: g.last_tok_per_s,
            last_ttft_ms: g.last_ttft_ms,
            last_lanes: g.last_lanes.clone(),
            last_producer: g.last_producer.clone(),
            logs: g.logs.iter().cloned().collect(),
        }
    }
}

pub enum InferError {
    BadRequest(String),
    Internal(String),
}

enum Backend {
    MockReference,
    CpuQwen {
        engine: CpuQwenEngine,
        tok: HfTokenizer,
    },
    #[cfg(feature = "rocm")]
    ResidentRocm {
        model: modgrad_transformer::resident::GptModelResident,
        tok: HfTokenizer,
        hidden_dim: usize,
        n_kv_heads: usize,
        head_dim: usize,
    },
}

pub struct FlopInferenceEngine {
    pub model_name: String,
    pub model_hash: String,
    pub model_identity: String,
    pub precision: String,
    pub decode_policy_hash: Option<String>,
    pub serving_profile: Option<Value>,
    pub max_model_len: usize,
    pub max_new_tokens: usize,
    policy_sampling: Option<Value>,
    backend_label: String,
    backend: Mutex<Backend>,
    pub metrics: Arc<MinerMetrics>,
    obs: Option<ObsClient>,
}

impl FlopInferenceEngine {
    pub fn load(cfg: EngineConfig, metrics: Arc<MinerMetrics>) -> Result<Self, String> {
        let precision = cfg.precision.to_ascii_lowercase();
        if !matches!(precision.as_str(), "bf16" | "fp16" | "fp32" | "fp8") {
            return Err(format!("unsupported TOPLOC_PRECISION: {precision}"));
        }

        // Verify MODEL_HASH against MODEL_DIR when provided.
        let (model_hash, model_identity) = if let Some(claimed) = cfg.model_hash.as_deref().filter(|s| !s.is_empty()) {
            let claimed_bytes = hex_decode_32(claimed, "MODEL_HASH")?;
            let claimed_hex = hex_encode(&claimed_bytes);
            if cfg.mock_reference {
                (claimed_hex, "reference".to_string())
            } else {
                let dir = cfg
                    .model_dir
                    .as_deref()
                    .filter(|s| !s.is_empty())
                    .ok_or("MODEL_HASH requires MODEL_DIR")?;
                metrics.push_log(format!("verifying checkpoint {dir} ..."));
                let pack = pack_dir(Path::new(dir))?;
                let scheme = pack.scheme_of(&claimed_hex).ok_or_else(|| {
                    format!(
                        "MODEL_DIR {dir} measures content_root={} verity_root={}, neither matches MODEL_HASH={claimed_hex}",
                        pack.content_root, pack.verity_root
                    )
                })?;
                metrics.push_log(format!("checkpoint verified ({scheme}): {claimed_hex}"));
                (claimed_hex, "measured".to_string())
            }
        } else {
            use sha2::{Digest, Sha256};
            let d: [u8; 32] = Sha256::digest(cfg.model_name.as_bytes()).into();
            (hex_encode(&d), "name-hash".to_string())
        };

        // Verify DECODE_POLICY preimage matches DECODE_POLICY_HASH.
        let (dp_hash, policy_sampling, serving_profile) = match (&cfg.decode_policy_hash, &cfg.decode_policy_json) {
            (Some(h), Some(j)) if !h.is_empty() && !j.is_empty() => {
                let want = hex_encode(&hex_decode_32(h, "DECODE_POLICY_HASH")?);
                let val: Value = serde_json::from_str(j)
                    .map_err(|e| format!("parse DECODE_POLICY JSON: {e}"))?;
                let measured = decode_policy_hash(&val)?;
                if measured != want {
                    return Err(format!(
                        "DECODE_POLICY hashes to {measured}, not pinned DECODE_POLICY_HASH {want}"
                    ));
                }
                let samp = val.get("sampling").cloned();
                let sp = val.get("serving").cloned();
                (Some(want), samp, sp)
            }
            (Some(h), _) if !h.is_empty() => {
                return Err("DECODE_POLICY_HASH requires DECODE_POLICY JSON preimage".into());
            }
            (_, Some(j)) if !j.is_empty() => {
                return Err("DECODE_POLICY requires DECODE_POLICY_HASH".into());
            }
            _ => (None, None, None),
        };

        let mut max_model_len = cfg.max_model_len;
        let mut max_new_tokens = cfg.max_new_tokens;
        if let Some(sp) = &serving_profile {
            if let Some(m) = sp["max_model_len"].as_u64() {
                max_model_len = m as usize;
            }
            if let Some(m) = sp["max_output_tokens"].as_u64() {
                max_new_tokens = m as usize;
            }
        }

        let (backend, backend_label) = if cfg.mock_reference {
            metrics.push_log("backend: mock-reference (no weights loaded)");
            (Backend::MockReference, "mock-reference".to_string())
        } else {
            let dir_s = cfg
                .model_dir
                .as_deref()
                .filter(|s| !s.is_empty())
                .ok_or("MODEL_DIR is required unless --mock-reference is set")?;
            let dir = Path::new(dir_s);
            let tok_path = dir.join("tokenizer.json");
            let tok_str = tok_path
                .to_str()
                .ok_or_else(|| format!("non-UTF-8 tokenizer path: {}", tok_path.display()))?;
            let tok = HfTokenizer::from_file(tok_str)
                .map_err(|e| format!("load tokenizer {}: {e}", tok_path.display()))?;

            #[cfg(feature = "rocm")]
            {
                if modgrad_device::backend::rocm::ffi::runtime_available() {
                    let cap_seq = max_model_len.min(2048);
                    match modgrad_io::hf_qwen::load_qwen_resident_dir(dir, cap_seq) {
                        Ok((model, qcfg)) => {
                            let label = format!("rocm-resident ({}L d={})", qcfg.num_hidden_layers, qcfg.hidden_size);
                            metrics.push_log(format!("backend: {label}"));
                            let b = Backend::ResidentRocm {
                                model,
                                tok,
                                hidden_dim: qcfg.hidden_size,
                                n_kv_heads: qcfg.num_key_value_heads,
                                head_dim: qcfg.head_dim,
                            };
                            (b, label)
                        }
                        Err(e) => {
                            metrics.push_log(format!("ROCm loader fallback to CPU ({e})"));
                            let cpu = CpuQwenEngine::load_dir(dir).map_err(|e2| e2.to_string())?;
                            let label = format!("cpu-f32 ({}L d={})", cpu.config.num_hidden_layers, cpu.config.hidden_size);
                            (Backend::CpuQwen { engine: cpu, tok }, label)
                        }
                    }
                } else {
                    let cpu = CpuQwenEngine::load_dir(dir).map_err(|e| e.to_string())?;
                    let label = format!("cpu-f32 ({}L d={})", cpu.config.num_hidden_layers, cpu.config.hidden_size);
                    metrics.push_log(format!("backend: {label}"));
                    (Backend::CpuQwen { engine: cpu, tok }, label)
                }
            }
            #[cfg(not(feature = "rocm"))]
            {
                let cpu = CpuQwenEngine::load_dir(dir).map_err(|e| e.to_string())?;
                let label = format!("cpu-f32 ({}L d={})", cpu.config.num_hidden_layers, cpu.config.hidden_size);
                metrics.push_log(format!("backend: {label}"));
                (Backend::CpuQwen { engine: cpu, tok }, label)
            }
        };

        let obs = match (&cfg.obs_url, &cfg.obs_run) {
            (Some(u), Some(r)) if !u.is_empty() && !r.is_empty() => {
                let mut c = ObsClient::new(u, r);
                if let Some(tok) = &cfg.obs_token {
                    c = c.with_token(tok);
                }
                let _ = c.log_config(json!({
                    "role": "flop-miner",
                    "model": cfg.model_name,
                    "model_hash": model_hash,
                    "backend": backend_label,
                    "precision": precision,
                }));
                Some(c)
            }
            _ => None,
        };

        Ok(Self {
            model_name: cfg.model_name,
            model_hash,
            model_identity,
            precision,
            decode_policy_hash: dp_hash,
            serving_profile,
            max_model_len,
            max_new_tokens,
            policy_sampling,
            backend_label,
            backend: Mutex::new(backend),
            metrics,
            obs,
        })
    }

    pub fn backend_label(&self) -> &str {
        &self.backend_label
    }

    pub fn health_json(&self) -> Value {
        json!({
            "ok": true,
            "engine": "modgrad",
            "backend": self.backend_label,
            "model": self.model_name,
            "model_hash": self.model_hash,
            "model_identity": self.model_identity,
            "decode_policy_hash": self.decode_policy_hash,
            "serving_profile": self.serving_profile,
            "precision": self.precision,
            "tensor_parallel_size": 1,
            "expert_parallel": false,
            "toploc": "final-norm",
            "calibration": { "available": false, "refusal": "not enabled" },
            "image": { "version": env!("CARGO_PKG_VERSION"), "revision": null },
        })
    }

    pub fn chat_completions(&self, body: &Value) -> Result<Value, InferError> {
        let prompt = extract_prompt(body).map_err(InferError::BadRequest)?;
        let requested = body
            .get("toploc")
            .and_then(Value::as_object)
            .ok_or_else(|| InferError::BadRequest("toploc binding required".into()))?;

        let get_hex = |k: &str| -> Result<(String, [u8; 32]), InferError> {
            let s = requested
                .get(k)
                .and_then(Value::as_str)
                .ok_or_else(|| InferError::BadRequest(format!("missing toploc.{k}")))?;
            let bytes = hex_decode_32(s, k).map_err(InferError::BadRequest)?;
            Ok((hex_encode(&bytes), bytes))
        };

        let (task_hash, _) = get_hex("task_hash")?;
        let (model_hash, model_hash_bytes) = get_hex("model_hash")?;
        let (prompt_hash, _) = get_hex("prompt_hash")?;
        let (policy_hash, _) = get_hex("decode_policy_hash")?;
        let (seed_hex, seed_bytes) = get_hex("seed")?;

        if model_hash != self.model_hash {
            return Err(InferError::BadRequest(
                "toploc.model_hash does not match loaded model".into(),
            ));
        }
        if let Some(pinned) = &self.decode_policy_hash {
            if &policy_hash != pinned {
                return Err(InferError::BadRequest(
                    "toploc.decode_policy_hash does not match loaded policy".into(),
                ));
            }
        }
        use sha2::{Digest, Sha256};
        let actual_ph = hex_encode(&Sha256::digest(prompt.as_bytes()));
        if prompt_hash != actual_ph {
            return Err(InferError::BadRequest(
                "toploc.prompt_hash does not match prompt".into(),
            ));
        }
        let req_prec = requested
            .get("precision")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_ascii_lowercase();
        if req_prec != self.precision {
            return Err(InferError::BadRequest(
                "toploc.precision does not match loaded model".into(),
            ));
        }
        let layer_idx = requested
            .get("layer_index")
            .and_then(Value::as_i64)
            .unwrap_or(FINAL_NORM_WIRE_INDEX as i64);
        if layer_idx != -1 && layer_idx != FINAL_NORM_WIRE_INDEX as i64 {
            return Err(InferError::BadRequest(
                "generic miner captures final norm (layer_index=0xffffffff)".into(),
            ));
        }
        let turn = requested.get("turn").and_then(Value::as_u64).unwrap_or(0) as u32;
        let producer = requested
            .get("producer")
            .and_then(Value::as_str)
            .unwrap_or("topk")
            .to_ascii_lowercase();
        let k = requested.get("k").and_then(Value::as_u64).unwrap_or(8) as usize;

        let sampling = resolve_sampling(self.policy_sampling.as_ref(), body).map_err(|e| match e {
            SamplingError::Conflict(m) => InferError::BadRequest(m),
        })?;
        let req_max_tokens = body
            .get("max_tokens")
            .and_then(Value::as_u64)
            .map(|x| x as usize)
            .unwrap_or(self.max_new_tokens.min(256));

        let mut rng_state = u64::from_le_bytes(seed_bytes[..8].try_into().unwrap());
        let t0 = Instant::now();
        let mut guard = self.backend.lock().unwrap();
        let (output_text, token_ids, prompt_tokens, hidden, source, ttft_ms, capture_meta) =
            match &mut *guard {
                Backend::MockReference => {
                    let h = reference_hidden(&prompt, &model_hash_bytes, FINAL_NORM_WIRE_INDEX, turn, &seed_bytes, 32);
                    let text = format!("modgrad-mock ok (seed={})", &seed_hex[..8]);
                    let meta = json!({ "precision": self.precision, "shape": [1, 32] });
                    (text, vec![1u32, 2u32, 3u32], 1usize, h, "reference", t0.elapsed().as_secs_f64() * 1000.0, meta)
                }
                Backend::CpuQwen { engine, tok } => {
                    let p_ids_u32 = tok.encode(&prompt).map_err(|e| InferError::Internal(e.to_string()))?;
                    if p_ids_u32.is_empty() {
                        return Err(InferError::BadRequest("prompt tokenized to empty sequence".into()));
                    }
                    let budget = self.max_model_len.saturating_sub(p_ids_u32.len()).max(1);
                    let max_new = req_max_tokens.max(1).min(self.max_new_tokens).min(budget);
                    let (mut kc, mut vc) = engine.new_kv_cache();
                    let mut prefill_hidden = Vec::new();
                    let mut last_logits = Vec::new();
                    for (pos, &tid) in p_ids_u32.iter().enumerate() {
                        let (h, l) = engine.forward_token(tid as usize, pos, &mut kc, &mut vc);
                        if pos + 1 == p_ids_u32.len() {
                            prefill_hidden = h;
                            last_logits = l;
                        }
                    }
                    let ttft = t0.elapsed().as_secs_f64() * 1000.0;
                    let mut gen_ids = Vec::with_capacity(max_new);
                    let mut pos = p_ids_u32.len();
                    for _ in 0..max_new {
                        let next = sample_logits(&last_logits, sampling.temperature, sampling.top_p, sampling.top_k, &mut rng_state);
                        if next == 151643 || next == 151645 {
                            break;
                        }
                        gen_ids.push(next as u32);
                        if gen_ids.len() >= max_new {
                            break;
                        }
                        let (_, l) = engine.forward_token(next, pos, &mut kc, &mut vc);
                        last_logits = l;
                        pos += 1;
                    }
                    let txt = tok.decode(&gen_ids).unwrap_or_default();
                    let meta = json!({ "precision": self.precision, "shape": [p_ids_u32.len(), engine.config.hidden_size] });
                    (txt, gen_ids, p_ids_u32.len(), prefill_hidden, "captured", ttft, meta)
                }
                #[cfg(feature = "rocm")]
                Backend::ResidentRocm { model, tok, hidden_dim, n_kv_heads, head_dim } => {
                    use modgrad_compute::backend::GpuVec;
                    use modgrad_device::backend::HipBatch;
                    use modgrad_transformer::kv_cache_resident::KvCacheResident;

                    let p_ids_u32 = tok.encode(&prompt).map_err(|e| InferError::Internal(e.to_string()))?;
                    if p_ids_u32.is_empty() {
                        return Err(InferError::BadRequest("prompt tokenized to empty sequence".into()));
                    }
                    let max_seq = self.max_model_len.min(2048);
                    let p_ids: Vec<i64> = p_ids_u32.iter().map(|&x| x as i64).collect();
                    let budget = max_seq.saturating_sub(p_ids.len()).max(1);
                    let max_new = req_max_tokens.max(1).min(self.max_new_tokens).min(budget);

                    let batch = HipBatch::new();
                    let mut kv = KvCacheResident::new(model.num_layers(), *n_kv_heads, *head_dim, max_seq, *hidden_dim)
                        .map_err(|e| InferError::Internal(e.to_string()))?;
                    let mut prefill_hidden = vec![0.0f32; *hidden_dim];
                    let v = model.vocab_size();
                    let mut logits_dev = GpuVec::try_hip(v).map_err(|e| InferError::Internal(e.to_string()))?;
                    let pos: Vec<usize> = (0..p_ids.len()).collect();
                    model
                        .forward_last_with_hidden(&batch, &p_ids, &pos, &mut kv, &mut prefill_hidden, &mut logits_dev)
                        .map_err(|e| InferError::Internal(e.to_string()))?;
                    let mut last_logits = vec![0.0f32; v];
                    logits_dev.copy_to_host(&mut last_logits);
                    let ttft = t0.elapsed().as_secs_f64() * 1000.0;

                    let mut gen_ids = Vec::with_capacity(max_new);
                    let mut cur_pos = p_ids.len();
                    let mut tmp_h = vec![0.0f32; *hidden_dim];
                    for _ in 0..max_new {
                        let next = sample_logits(&last_logits, sampling.temperature, sampling.top_p, sampling.top_k, &mut rng_state);
                        if next == 151643 || next == 151645 {
                            break;
                        }
                        gen_ids.push(next as u32);
                        if gen_ids.len() >= max_new || cur_pos >= max_seq {
                            break;
                        }
                        model
                            .forward_last_with_hidden(&batch, &[next as i64], &[cur_pos], &mut kv, &mut tmp_h, &mut logits_dev)
                            .map_err(|e| InferError::Internal(e.to_string()))?;
                        logits_dev.copy_to_host(&mut last_logits);
                        cur_pos += 1;
                    }
                    let txt = tok.decode(&gen_ids).unwrap_or_default();
                    let meta = json!({ "precision": self.precision, "shape": [p_ids.len(), *hidden_dim] });
                    (txt, gen_ids, p_ids.len(), prefill_hidden, "captured", ttft, meta)
                }
            };
        drop(guard);

        let total_secs = t0.elapsed().as_secs_f64().max(1e-6);
        let tok_per_s = token_ids.len() as f64 / total_secs;
        let lanes = produce_lanes(&hidden, &producer, &seed_bytes, k).map_err(InferError::BadRequest)?;
        let done_reason = if token_ids.len() >= req_max_tokens.max(1) { "length" } else { "stop" };

        self.metrics.record_turn(prompt_tokens, token_ids.len(), ttft_ms, tok_per_s, &producer, &lanes);
        self.metrics.push_log(format!(
            "turn={} prompt={} gen={} {:.1} tok/s ttft={:.0}ms {} k={} lanes={:?}",
            turn, prompt_tokens, token_ids.len(), tok_per_s, ttft_ms, producer, k, &lanes[..lanes.len().min(4)]
        ));
        if let Some(obs) = &self.obs {
            let step = self.metrics.requests_served.load(Ordering::Relaxed);
            let lanes_f32: Vec<f32> = lanes.iter().map(|&x| x as f32 / 1000.0).collect();
            obs.log_row(
                ObsRow::new(step)
                    .metric_f64("miner/tok_per_s", tok_per_s)
                    .metric_f64("miner/ttft_ms", ttft_ms)
                    .metric_u64("miner/prompt_tokens", self.metrics.prompt_tokens.load(Ordering::Relaxed))
                    .metric_u64("miner/completion_tokens", self.metrics.completion_tokens.load(Ordering::Relaxed))
                    .tensor1d("toploc/lanes", &lanes_f32),
            );
        }

        let binding = json!({
            "task_hash": task_hash,
            "turn": turn,
            "layer_index": FINAL_NORM_WIRE_INDEX,
            "model_hash": model_hash,
            "precision": self.precision,
            "prompt_hash": prompt_hash,
            "decode_policy_hash": policy_hash,
            "seed": seed_hex,
        });

        Ok(json!({
            "model": self.model_name,
            "choices": [{
                "index": 0,
                "message": { "role": "assistant", "content": output_text },
                "finish_reason": done_reason,
            }],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": token_ids.len(),
            },
            "toploc": {
                "source": source,
                "lanes": lanes,
                "producer": producer,
                "precision": self.precision,
                "capture": capture_meta,
                "binding": binding,
                "sampling": {
                    "seed": seed_hex,
                    "temperature": sampling.temperature,
                    "top_p": sampling.top_p,
                    "top_k": sampling.top_k,
                    "token_ids": token_ids,
                }
            }
        }))
    }
}

fn extract_prompt(body: &Value) -> Result<String, String> {
    if let Some(p) = body.get("prompt").and_then(Value::as_str) {
        if !p.is_empty() {
            return Ok(p.to_string());
        }
    }
    if let Some(msgs) = body.get("messages").and_then(Value::as_array) {
        let joined = flatten_messages(msgs);
        if !joined.trim().is_empty() {
            return Ok(joined);
        }
    }
    Err("prompt or messages must contain non-empty text".into())
}

fn next_u64(state: &mut u64) -> u64 {
    let mut x = if *state == 0 { 0x9E37_79B9_7F4A_7C15 } else { *state };
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

fn sample_logits(
    logits: &[f32],
    temperature: f64,
    top_p: Option<f64>,
    top_k: Option<usize>,
    rng: &mut u64,
) -> usize {
    if temperature <= 0.0 {
        return logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap_or(0);
    }
    let mut idxs: Vec<(usize, f64)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i, v as f64 / temperature))
        .collect();
    idxs.sort_by(|a, b| b.1.total_cmp(&a.1));
    if let Some(k) = top_k {
        if k > 0 && k < idxs.len() {
            idxs.truncate(k);
        }
    }
    let max_l = idxs.first().map(|x| x.1).unwrap_or(0.0);
    let mut probs: Vec<(usize, f64)> = idxs.iter().map(|&(i, l)| (i, (l - max_l).exp())).collect();
    let sum: f64 = probs.iter().map(|x| x.1).sum();
    if sum <= 0.0 {
        return idxs[0].0;
    }
    for p in &mut probs {
        p.1 /= sum;
    }
    if let Some(tp) = top_p {
        if tp > 0.0 && tp < 1.0 {
            let mut acc = 0.0;
            let mut cut = probs.len();
            for (pos, p) in probs.iter().enumerate() {
                acc += p.1;
                if acc >= tp {
                    cut = pos + 1;
                    break;
                }
            }
            probs.truncate(cut);
        }
    }
    let total: f64 = probs.iter().map(|x| x.1).sum();
    let r = ((next_u64(rng) >> 11) as f64 / (1u64 << 53) as f64) * total;
    let mut acc = 0.0;
    for (idx, p) in &probs {
        acc += p;
        if acc >= r {
            return *idx;
        }
    }
    probs.last().map(|x| x.0).unwrap_or(0)
}
