//! HF Llama-family checkpoint (safetensors + config.json) → host [`GptModel`].
//!
//! Tested on SmolLM3-3B. Weight bytes are read by the existing
//! `modgrad_device::kfd::safetensors_loader` (sharded, bf16/f16 → f32, HF →
//! GGUF names); this module only maps `config.json` onto [`GptConfig`]
//! and moves the f32 tensors into the host blocks via
//! [`modgrad_transformer::seq::llama_family_model`] — no copies.
//!
//! Handled config knobs: GQA (`num_key_value_heads`), `head_dim`,
//! `rope_theta`, `rms_norm_eps`, tied embeddings (no `lm_head.weight` →
//! `output.weight` absent → tied), SmolLM3 `no_rope_layers` (1 = RoPE,
//! 0 = NoPE) → `LayerOverride::no_rope`. Rejected: `attention_bias`,
//! `mlp_bias`, `rope_scaling`, sliding-window attention.

use std::path::{Path, PathBuf};

use modgrad_device::kfd::llm::Weight;
use modgrad_device::kfd::safetensors_loader::load_from_safetensors;
use modgrad_transformer::config::{
    GptConfig, LayerOverride, MlpActivation, Precision, ResidualConfig, SmearConfig,
    ValueEmbedConfig, WindowPattern,
};
use modgrad_transformer::dims::*;
use modgrad_transformer::model::GptModel;
use modgrad_transformer::seq::{llama_family_model, LlamaLayerWeights};
use serde_json::Value;

use crate::backend::BoxErr;

/// Map an HF Llama-family `config.json` onto a [`GptConfig`].
pub fn config_from_hf_json(cfg: &Value, max_seq: usize) -> Result<GptConfig, BoxErr> {
    let u = |k: &str| cfg.get(k).and_then(Value::as_u64).map(|v| v as usize)
        .ok_or_else(|| format!("config.json: missing {k}"));
    let f = |k: &str| cfg.get(k).and_then(Value::as_f64);
    let b = |k: &str| cfg.get(k).and_then(Value::as_bool).unwrap_or(false);
    for k in ["attention_bias", "mlp_bias", "use_sliding_window"] {
        if b(k) { return Err(format!("config.json: {k}=true not supported").into()); }
    }
    if cfg.get("rope_scaling").is_some_and(|v| !v.is_null()) {
        return Err("config.json: rope_scaling not supported".into());
    }
    if let Some(act) = cfg.get("hidden_act").and_then(Value::as_str) {
        if act != "silu" { return Err(format!("hidden_act {act} not supported").into()); }
    }
    let d = u("hidden_size")?;
    let nh = u("num_attention_heads")?;
    let nkv = cfg.get("num_key_value_heads").and_then(Value::as_u64).map(|v| v as usize).unwrap_or(nh);
    let hd = cfg.get("head_dim").and_then(Value::as_u64).map(|v| v as usize).unwrap_or(d / nh);
    let nl = u("num_hidden_layers")?;
    let mut overrides = vec![LayerOverride::default(); nl];
    if let Some(mask) = cfg.get("no_rope_layers").and_then(Value::as_array) {
        if mask.len() != nl { return Err("no_rope_layers length != num_hidden_layers".into()); }
        for (li, m) in mask.iter().enumerate() {
            // HF SmolLM3: `use_rope = no_rope_layers[layer_idx]` (1 = RoPE).
            overrides[li].no_rope = m.as_u64() == Some(0);
        }
    }
    Ok(GptConfig {
        model_dim: ModelDim::new(d),
        num_heads: NumHeads::new(nh),
        num_kv_heads: NumKvHeads::new(nkv),
        head_dim: HeadDim::new(hd),
        num_layers: NumLayers::new(nl),
        vocab_size: VocabSize::new(u("vocab_size")?),
        mlp_dim: MlpDim::new(u("intermediate_size")?),
        max_seq_len: SeqLen::new(max_seq),
        rope_base: f("rope_theta").unwrap_or(10_000.0) as f32,
        qk_norm_scale: 1.0,
        use_qk_norm: false,
        window_pattern: WindowPattern::Full,
        mlp_activation: MlpActivation::SwiGlu,
        layer_overrides: overrides,
        tie_embeddings: b("tie_word_embeddings"),
        logit_cap: 0.0,
        recurrent_steps: 1,
        has_exit_gate: false,
        value_embed: ValueEmbedConfig::default(),
        residual: ResidualConfig {
            resid_start: 1.0, resid_end: 1.0, x0_start: 0.0, x0_end: 0.0, backout_lambda: 0.0,
        },
        smear: SmearConfig { lambda: 0.0, ..SmearConfig::default() },
        precision: Precision::F32,
        norm_eps: f("rms_norm_eps").unwrap_or(1e-6) as f32,
    })
}

/// Safetensors shard paths of an HF snapshot directory (index-aware).
pub fn shard_paths(dir: &Path) -> Result<Vec<PathBuf>, BoxErr> {
    let idx = dir.join("model.safetensors.index.json");
    if idx.exists() {
        let v: Value = serde_json::from_str(&std::fs::read_to_string(&idx)?)?;
        let mut files: Vec<String> = v["weight_map"].as_object().ok_or("index: no weight_map")?
            .values().filter_map(|s| s.as_str().map(String::from)).collect();
        files.sort();
        files.dedup();
        Ok(files.into_iter().map(|f| dir.join(f)).collect())
    } else {
        Ok(vec![dir.join("model.safetensors")])
    }
}

/// Load an HF Llama-family snapshot directory into a host f32 [`GptModel`].
///
/// `n_layers`: load only the first `n` decoder layers (tests / gradcheck);
/// `None` = all. Host RAM ≈ 4 bytes × params (12.3 GB for SmolLM3-3B).
pub fn load_hf_llama_family(dir: &Path, max_seq: usize, n_layers: Option<usize>) -> Result<GptModel, BoxErr> {
    let cfg: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json"))?)?;
    let mut config = config_from_hf_json(&cfg, max_seq)?;
    let full_layers = config.num_layers.get();
    let keep = n_layers.unwrap_or(full_layers).min(full_layers);
    if keep != full_layers {
        config.num_layers = NumLayers::new(keep);
        config.layer_overrides.truncate(keep);
    }
    let shards = shard_paths(dir)?;
    let t0 = std::time::Instant::now();
    let mut w = load_from_safetensors(&shards)?;
    eprintln!("hf_llama: safetensors → f32 in {:.1}s", t0.elapsed().as_secs_f32());

    let mut take = |name: &str| -> Result<Vec<f32>, BoxErr> {
        match w.by_name.remove(name) {
            Some(Weight::CpuF32(v)) => Ok(v),
            Some(Weight::CpuF32Mat { data, .. }) => Ok(data),
            Some(_) => Err(format!("{name}: unexpected storage").into()),
            None => Err(format!("missing tensor {name}").into()),
        }
    };
    let embed = take("token_embd.weight")?;
    let final_norm = take("output_norm.weight")?;
    let lm_head = if config.tie_embeddings { None } else { Some(take("output.weight")?) };
    let mut layers = Vec::with_capacity(keep);
    for li in 0..keep {
        let p = |s: &str| format!("blk.{li}.{s}");
        layers.push(LlamaLayerWeights {
            wq: take(&p("attn_q.weight"))?,
            wk: take(&p("attn_k.weight"))?,
            wv: take(&p("attn_v.weight"))?,
            wo: take(&p("attn_output.weight"))?,
            gate: take(&p("ffn_gate.weight"))?,
            up: take(&p("ffn_up.weight"))?,
            down: take(&p("ffn_down.weight"))?,
            attn_norm: take(&p("attn_norm.weight"))?,
            mlp_norm: take(&p("ffn_norm.weight"))?,
        });
    }
    drop(w); // frees any skipped upper layers
    Ok(llama_family_model(config, embed, final_norm, lm_head, layers)?)
}

/// [`load_hf_llama_family`] with every weight matrix stored as bf16 (half
/// the memory; exact for checkpoints released in bf16). Norm scales stay
/// f32. Peak RAM during loading is still the f32 size.
pub fn load_hf_llama_family_bf16(dir: &Path, max_seq: usize, n_layers: Option<usize>) -> Result<GptModel, BoxErr> {
    Ok(load_hf_llama_family(dir, max_seq, n_layers)?.into_bf16_weights())
}

/// Locate a snapshot dir in the default HF cache: `models--{org}--{name}/snapshots/*`.
pub fn hf_cache_snapshot(repo: &str) -> Option<PathBuf> {
    let home = std::env::var("HF_HOME").map(PathBuf::from).ok()
        .unwrap_or_else(|| PathBuf::from(std::env::var("HOME").unwrap_or_default()).join(".cache/huggingface"));
    let d = home.join("hub").join(format!("models--{}", repo.replace('/', "--"))).join("snapshots");
    std::fs::read_dir(d).ok()?.filter_map(Result::ok).map(|e| e.path()).find(|p| p.join("config.json").exists())
}
