//! HF Llama-family checkpoint (safetensors + config.json) → host [`GptModel`].
//!
//! Tested on SmolLM3-3B. Weight bytes are read by the existing
//! `modgrad_device::kfd::safetensors_loader` (sharded, bf16/f16 → f32, HF →
//! GGUF names); this module only maps `config.json` onto [`GptConfig`]
//! and moves the f32 tensors into the host blocks via
//! [`modgrad_transformer::seq::llama_family_model`] — no copies.
//!
//! Handled config knobs: GQA (`num_key_value_heads`), `head_dim`,
//! `rope_theta` (top level, or transformers-5 `rope_parameters.rope_theta`
//! with `rope_type = "default"`), `rms_norm_eps`, tied embeddings (no `lm_head.weight` →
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
    // transformers >= 5 nests RoPE settings: `rope_parameters: {rope_theta,
    // rope_type}`. Only plain RoPE is supported; a top-level `rope_theta`
    // (older format) is also accepted, and the two must agree if both exist.
    let rope_params = cfg.get("rope_parameters").filter(|v| !v.is_null());
    if let Some(rp) = rope_params {
        let ty = rp.get("rope_type").and_then(Value::as_str).unwrap_or("default");
        if ty != "default" { return Err(format!("config.json: rope_type {ty} not supported").into()); }
    }
    let nested_theta = rope_params.and_then(|rp| rp.get("rope_theta")).and_then(Value::as_f64);
    let rope_theta = match (f("rope_theta"), nested_theta) {
        (Some(a), Some(b)) if a != b => return Err(format!("config.json: rope_theta {a} != rope_parameters.rope_theta {b}").into()),
        (Some(a), _) => a,
        (None, Some(b)) => b,
        (None, None) => 10_000.0,
    };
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
        rope_base: rope_theta as f32,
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
/// the memory; exact for checkpoints released in bf16), streamed from the
/// mmapped shards: no f32 copy of the model is ever built, so peak RAM is
/// about the bf16 size. f32 / f16 tensors are rounded to bf16 (nearest
/// even); norm scales stay f32.
pub fn load_hf_llama_family_bf16(dir: &Path, max_seq: usize, n_layers: Option<usize>) -> Result<GptModel, BoxErr> {
    use modgrad_transformer::seq::{llama_family_model_from, LlamaLayerT};
    use modgrad_transformer::tensor::f32_to_bf16;
    use safetensors::{Dtype, SafeTensors};
    let cfg: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json"))?)?;
    let mut config = config_from_hf_json(&cfg, max_seq)?;
    let full_layers = config.num_layers.get();
    let keep = n_layers.unwrap_or(full_layers).min(full_layers);
    if keep != full_layers {
        config.num_layers = NumLayers::new(keep);
        config.layer_overrides.truncate(keep);
    }
    let t0 = std::time::Instant::now();
    let shards = shard_paths(dir)?;
    let maps: Vec<memmap2::Mmap> = shards.iter().map(|p| -> Result<memmap2::Mmap, BoxErr> {
        let f = std::fs::File::open(p)?;
        Ok(unsafe { memmap2::Mmap::map(&f)? })
    }).collect::<Result<_, _>>()?;
    let sts: Vec<SafeTensors> = maps.iter().map(|m| SafeTensors::deserialize(m).map_err(|e| -> BoxErr { format!("safetensors: {e}").into() }))
        .collect::<Result<_, _>>()?;
    let find = |name: &str| sts.iter().find_map(|st| st.tensor(name).ok());
    let as_f32 = |dt: Dtype, b: &[u8]| -> Result<Vec<f32>, BoxErr> {
        Ok(match dt {
            Dtype::BF16 => b.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect(),
            Dtype::F16 => b.chunks_exact(2).map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
            Dtype::F32 => b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
            other => return Err(format!("unsupported dtype {other:?}").into()),
        })
    };
    let mat = |name: &str| -> Result<Vec<u16>, BoxErr> {
        let t = find(name).ok_or_else(|| format!("missing tensor {name}"))?;
        Ok(match t.dtype() {
            Dtype::BF16 => t.data().chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect(),
            dt => as_f32(dt, t.data())?.into_iter().map(f32_to_bf16).collect(),
        })
    };
    let vec32 = |name: &str| -> Result<Vec<f32>, BoxErr> {
        let t = find(name).ok_or_else(|| format!("missing tensor {name}"))?;
        as_f32(t.dtype(), t.data())
    };
    let embed = mat("model.embed_tokens.weight")?;
    let final_norm = vec32("model.norm.weight")?;
    let lm_head = if config.tie_embeddings { None } else { Some(mat("lm_head.weight")?) };
    let mut layers = Vec::with_capacity(keep);
    for li in 0..keep {
        let p = |s: &str| format!("model.layers.{li}.{s}");
        layers.push(LlamaLayerT {
            wq: mat(&p("self_attn.q_proj.weight"))?, wk: mat(&p("self_attn.k_proj.weight"))?,
            wv: mat(&p("self_attn.v_proj.weight"))?, wo: mat(&p("self_attn.o_proj.weight"))?,
            gate: mat(&p("mlp.gate_proj.weight"))?, up: mat(&p("mlp.up_proj.weight"))?, down: mat(&p("mlp.down_proj.weight"))?,
            attn_norm: vec32(&p("input_layernorm.weight"))?, mlp_norm: vec32(&p("post_attention_layernorm.weight"))?,
        });
    }
    eprintln!("hf_llama: safetensors → bf16 (streamed) in {:.1}s", t0.elapsed().as_secs_f32());
    Ok(llama_family_model_from(config, embed, final_norm, lm_head, layers)?)
}

/// The f32 load then converted (kept to check the streamed loader against).
pub fn load_hf_llama_family_bf16_via_f32(dir: &Path, max_seq: usize, n_layers: Option<usize>) -> Result<GptModel, BoxErr> {
    Ok(load_hf_llama_family(dir, max_seq, n_layers)?.into_bf16_weights())
}

/// Locate a snapshot dir in the default HF cache: `models--{org}--{name}/snapshots/*`.
pub fn hf_cache_snapshot(repo: &str) -> Option<PathBuf> {
    let home = std::env::var("HF_HOME").map(PathBuf::from).ok()
        .unwrap_or_else(|| PathBuf::from(std::env::var("HOME").unwrap_or_default()).join(".cache/huggingface"));
    let d = home.join("hub").join(format!("models--{}", repo.replace('/', "--"))).join("snapshots");
    std::fs::read_dir(d).ok()?.filter_map(Result::ok).map(|e| e.path()).find(|p| p.join("config.json").exists())
}

#[cfg(test)]
mod config_tests {
    use super::*;

    fn base() -> Value {
        serde_json::json!({"hidden_size": 64, "num_attention_heads": 4, "num_key_value_heads": 2,
            "num_hidden_layers": 2, "vocab_size": 100, "intermediate_size": 128})
    }

    #[test]
    fn rope_theta_formats() {
        let theta = |extra: Value| -> Result<f32, String> {
            let mut c = base();
            for (k, v) in extra.as_object().unwrap() { c[k] = v.clone(); }
            config_from_hf_json(&c, 16).map(|g| g.rope_base).map_err(|e| e.to_string())
        };
        assert_eq!(theta(serde_json::json!({})).unwrap(), 10_000.0);
        assert_eq!(theta(serde_json::json!({"rope_theta": 2e6})).unwrap(), 2e6);
        // transformers-5 layout (Queen HCE-4 / SmolLM3 config.json).
        assert_eq!(theta(serde_json::json!({"rope_parameters": {"rope_theta": 5e6, "rope_type": "default"}})).unwrap(), 5e6);
        assert_eq!(theta(serde_json::json!({"rope_theta": 5e6, "rope_parameters": {"rope_theta": 5e6}})).unwrap(), 5e6);
        assert!(theta(serde_json::json!({"rope_theta": 1e4, "rope_parameters": {"rope_theta": 5e6}})).is_err());
        assert!(theta(serde_json::json!({"rope_parameters": {"rope_theta": 5e6, "rope_type": "yarn"}})).is_err());
    }
}

#[cfg(test)]
mod bf16_stream_tests {
    use super::*;

    /// The streamed bf16 loader gives bit-identical weights to the f32 load
    /// rounded afterwards (first 2 layers of SmolLM2-360M, if cached).
    #[test]
    fn streamed_bf16_equals_f32_then_rounded() {
        let Some(dir) = hf_cache_snapshot("HuggingFaceTB/SmolLM2-360M") else { eprintln!("no snapshot: skipped"); return };
        let a = load_hf_llama_family_bf16(&dir, 64, Some(2)).unwrap();
        let b = load_hf_llama_family_bf16_via_f32(&dir, 64, Some(2)).unwrap();
        assert_eq!(a.embed.bf16, b.embed.bf16);
        assert_eq!(a.lm_head.bf16, b.lm_head.bf16);
        assert_eq!(a.final_norm.scale.as_slice(), b.final_norm.scale.as_slice());
        for (x, y) in a.blocks.iter().zip(&b.blocks) {
            let (wx, wy) = (&x.attn.weights, &y.attn.weights);
            for (p, q) in [(&wx.wq.bf16, &wy.wq.bf16), (&wx.wk.bf16, &wy.wk.bf16), (&wx.wv.bf16, &wy.wv.bf16), (&wx.wo.bf16, &wy.wo.bf16)] { assert!(!p.is_empty()); assert_eq!(p, q); }
            let (mx, my) = (x.swiglu.as_ref().unwrap(), y.swiglu.as_ref().unwrap());
            for (p, q) in [(&mx.weights.gate.bf16, &my.weights.gate.bf16), (&mx.weights.up.bf16, &my.weights.up.bf16), (&mx.weights.down.bf16, &my.weights.down.bf16)] { assert!(!p.is_empty()); assert_eq!(p, q); }
            assert_eq!(x.attn_norm_scale, y.attn_norm_scale);
            assert_eq!(x.mlp_norm_scale, y.mlp_norm_scale);
        }
    }
}
