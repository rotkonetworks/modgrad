//! General-purpose multi-shard Dense Qwen2.5 & Qwen3 checkpoint loader.
//!
//! Supports both single-file (`model.safetensors`) and sharded
//! (`model.safetensors.index.json`) Hugging Face safetensors directories with
//! `BF16` / `F16` / `F32` weights, tied or untied `lm_head.weight`, optional
//! `q_proj`/`k_proj`/`v_proj` biases (Qwen2.5), and optional per-head
//! `q_norm`/`k_norm` RMSNorm (Qwen3).
//!
//! Provides:
//! - [`HfQwenConfig`]: parsed architecture metadata and VRAM estimates.
//! - [`CpuQwenEngine`]: pure-Rust `f32` inference engine returning both logits
//!   and the exact post-final-RMSNorm hidden state (for activation capture).
//! - [`load_qwen_resident_dir`] (`--features rocm`): uploads dense Qwen2.5
//!   checkpoints directly to GPU-resident [`GptModelResident`].

#![cfg(not(target_arch = "wasm32"))]

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
#[cfg(feature = "rocm")]
use std::time::Instant;

use serde_json::Value;

use crate::backend::BoxErr;
use crate::safetensors::SafetensorsFile;

/// Parsed dense Qwen2 / Qwen2.5 / Qwen3 architecture configuration.
#[derive(Debug, Clone)]
pub struct HfQwenConfig {
    pub model_type: String,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub tie_word_embeddings: bool,
    pub has_qkv_bias: bool,
    pub has_qk_norm: bool,
}

impl HfQwenConfig {
    pub fn from_dir(dir: &Path) -> Result<Self, BoxErr> {
        let cfg_path = dir.join("config.json");
        let text = fs::read_to_string(&cfg_path)
            .map_err(|e| format!("read {}: {e}", cfg_path.display()))?;
        let val: Value = serde_json::from_str(&text)
            .map_err(|e| format!("parse {}: {e}", cfg_path.display()))?;
        Self::from_json(&val)
    }

    pub fn from_json(val: &Value) -> Result<Self, BoxErr> {
        let src = val.get("text_config").filter(|v| v.is_object()).unwrap_or(val);
        let u = |k: &str| {
            src.get(k)
                .and_then(Value::as_u64)
                .map(|v| v as usize)
                .ok_or_else(|| format!("config.json: missing {k}"))
        };
        let model_type = val
            .get("model_type")
            .and_then(Value::as_str)
            .unwrap_or("qwen2")
            .to_string();
        let hidden_size = u("hidden_size")?;
        let num_hidden_layers = u("num_hidden_layers")?;
        let num_attention_heads = u("num_attention_heads")?;
        let num_key_value_heads = src
            .get("num_key_value_heads")
            .and_then(Value::as_u64)
            .map(|v| v as usize)
            .unwrap_or(num_attention_heads);
        let head_dim = src
            .get("head_dim")
            .and_then(Value::as_u64)
            .map(|v| v as usize)
            .unwrap_or(hidden_size / num_attention_heads.max(1));
        let intermediate_size = u("intermediate_size")?;
        let vocab_size = u("vocab_size")?;
        let max_position_embeddings = src
            .get("max_position_embeddings")
            .and_then(Value::as_u64)
            .map(|v| v as usize)
            .unwrap_or(32_768);
        let rms_norm_eps = src
            .get("rms_norm_eps")
            .and_then(Value::as_f64)
            .unwrap_or(1e-6) as f32;
        let rope_theta = src
            .get("rope_theta")
            .and_then(Value::as_f64)
            .or_else(|| {
                src.get("rope_parameters")
                    .and_then(|rp| rp.get("rope_theta"))
                    .and_then(Value::as_f64)
            })
            .unwrap_or(1_000_000.0) as f32;
        let tie_word_embeddings = val
            .get("tie_word_embeddings")
            .or_else(|| src.get("tie_word_embeddings"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let is_qwen3 = model_type.contains("qwen3");
        let has_qkv_bias = src
            .get("attention_bias")
            .and_then(Value::as_bool)
            .unwrap_or(!is_qwen3);
        let has_qk_norm = is_qwen3;

        Ok(Self {
            model_type,
            hidden_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            intermediate_size,
            vocab_size,
            max_position_embeddings,
            rms_norm_eps,
            rope_theta,
            tie_word_embeddings,
            has_qkv_bias,
            has_qk_norm,
        })
    }

    pub fn q_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }

    pub fn estimated_params(&self) -> u64 {
        let d = self.hidden_size as u64;
        let qd = self.q_dim() as u64;
        let kvd = self.kv_dim() as u64;
        let mlp = self.intermediate_size as u64;
        let v = self.vocab_size as u64;
        let per_layer = qd * d + kvd * d * 2 + d * qd + mlp * d * 3 + d * 2;
        let embed = v * d * if self.tie_word_embeddings { 1 } else { 2 };
        embed + self.num_hidden_layers as u64 * per_layer + d
    }

    pub fn estimated_bf16_bytes(&self) -> u64 {
        self.estimated_params() * 2
    }
}

/// Multi-shard safetensors reader over a local Hugging Face model directory.
pub struct ShardedSafetensors {
    shards: Vec<SafetensorsFile>,
    index: HashMap<String, usize>,
}

impl ShardedSafetensors {
    pub fn open(dir: &Path) -> Result<Self, BoxErr> {
        let idx_path = dir.join("model.safetensors.index.json");
        let files: Vec<PathBuf> = if idx_path.is_file() {
            let v: Value = serde_json::from_str(&fs::read_to_string(&idx_path)?)?;
            let map = v
                .get("weight_map")
                .and_then(Value::as_object)
                .ok_or("model.safetensors.index.json missing weight_map")?;
            let mut names: Vec<String> = map
                .values()
                .filter_map(|x| x.as_str().map(String::from))
                .collect();
            names.sort();
            names.dedup();
            names.into_iter().map(|n| dir.join(n)).collect()
        } else {
            let single = dir.join("model.safetensors");
            if !single.is_file() {
                return Err(format!("no model.safetensors found in {}", dir.display()).into());
            }
            vec![single]
        };

        let mut shards = Vec::with_capacity(files.len());
        let mut index = HashMap::new();
        for (si, path) in files.iter().enumerate() {
            let sf = SafetensorsFile::load(path)?;
            for name in sf.tensor_names() {
                index.insert(name.to_string(), si);
            }
            shards.push(sf);
        }
        Ok(Self { shards, index })
    }

    pub fn contains(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    pub fn tensor_count(&self) -> usize {
        self.index.len()
    }

    pub fn read_tensor(&mut self, name: &str) -> Result<Vec<f32>, BoxErr> {
        let &si = self
            .index
            .get(name)
            .ok_or_else(|| format!("missing tensor `{name}`"))?;
        self.shards[si].read_tensor(name)
    }

    pub fn read_tensor_opt(&mut self, name: &str) -> Result<Option<Vec<f32>>, BoxErr> {
        match self.index.get(name).copied() {
            Some(si) => Ok(Some(self.shards[si].read_tensor(name)?)),
            None => Ok(None),
        }
    }

    pub fn shard_map(&self) -> BTreeMap<&str, usize> {
        self.index.iter().map(|(k, &v)| (k.as_str(), v)).collect()
    }
}

struct CpuLayer {
    attn_norm: Vec<f32>,
    mlp_norm: Vec<f32>,
    wq: Vec<f32>,
    wk: Vec<f32>,
    wv: Vec<f32>,
    wo: Vec<f32>,
    bq: Option<Vec<f32>>,
    bk: Option<Vec<f32>>,
    bv: Option<Vec<f32>>,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    w_gate: Vec<f32>,
    w_up: Vec<f32>,
    w_down: Vec<f32>,
}

/// Pure-Rust `f32` inference engine for dense Qwen2.5 & Qwen3 checkpoints.
/// Returns both next-token logits and the exact post-final-RMSNorm hidden vector.
pub struct CpuQwenEngine {
    pub config: HfQwenConfig,
    embed: Vec<f32>,
    lm_head: Option<Vec<f32>>,
    final_norm: Vec<f32>,
    layers: Vec<CpuLayer>,
    inv_freq: Vec<f32>,
}

impl CpuQwenEngine {
    pub fn load_dir(dir: &Path) -> Result<Self, BoxErr> {
        let cfg = HfQwenConfig::from_dir(dir)?;
        let mut st = ShardedSafetensors::open(dir)?;
        let embed = st.read_tensor("model.embed_tokens.weight")?;
        let lm_head = st.read_tensor_opt("lm_head.weight")?;
        let final_norm = st.read_tensor("model.norm.weight")?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for li in 0..cfg.num_hidden_layers {
            let p = format!("model.layers.{li}");
            layers.push(CpuLayer {
                attn_norm: st.read_tensor(&format!("{p}.input_layernorm.weight"))?,
                mlp_norm: st.read_tensor(&format!("{p}.post_attention_layernorm.weight"))?,
                wq: st.read_tensor(&format!("{p}.self_attn.q_proj.weight"))?,
                wk: st.read_tensor(&format!("{p}.self_attn.k_proj.weight"))?,
                wv: st.read_tensor(&format!("{p}.self_attn.v_proj.weight"))?,
                wo: st.read_tensor(&format!("{p}.self_attn.o_proj.weight"))?,
                bq: st.read_tensor_opt(&format!("{p}.self_attn.q_proj.bias"))?,
                bk: st.read_tensor_opt(&format!("{p}.self_attn.k_proj.bias"))?,
                bv: st.read_tensor_opt(&format!("{p}.self_attn.v_proj.bias"))?,
                q_norm: st.read_tensor_opt(&format!("{p}.self_attn.q_norm.weight"))?,
                k_norm: st.read_tensor_opt(&format!("{p}.self_attn.k_norm.weight"))?,
                w_gate: st.read_tensor(&format!("{p}.mlp.gate_proj.weight"))?,
                w_up: st.read_tensor(&format!("{p}.mlp.up_proj.weight"))?,
                w_down: st.read_tensor(&format!("{p}.mlp.down_proj.weight"))?,
            });
        }

        let half = cfg.head_dim / 2;
        let inv_freq: Vec<f32> = (0..half)
            .map(|i| 1.0 / cfg.rope_theta.powf(2.0 * i as f32 / cfg.head_dim as f32))
            .collect();

        Ok(Self { config: cfg, embed, lm_head, final_norm, layers, inv_freq })
    }

    pub fn new_kv_cache(&self) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
        let nl = self.config.num_hidden_layers;
        (vec![Vec::new(); nl], vec![Vec::new(); nl])
    }

    /// Process a single token at `pos`, updating the KV cache and returning
    /// `(final_norm_hidden [hidden_size], logits [vocab_size])`.
    pub fn forward_token(
        &self,
        token_id: usize,
        pos: usize,
        k_cache: &mut [Vec<f32>],
        v_cache: &mut [Vec<f32>],
    ) -> (Vec<f32>, Vec<f32>) {
        let d = self.config.hidden_size;
        let qd = self.config.q_dim();
        let kvd = self.config.kv_dim();
        let hd = self.config.head_dim;
        let nh = self.config.num_attention_heads;
        let nkv = self.config.num_key_value_heads;
        let gqa = (nh / nkv.max(1)).max(1);
        let mlp = self.config.intermediate_size;
        let eps = self.config.rms_norm_eps;
        let scale = 1.0 / (hd as f32).sqrt();

        let tid = token_id.min(self.config.vocab_size - 1);
        let mut h = self.embed[tid * d..(tid + 1) * d].to_vec();

        for (li, l) in self.layers.iter().enumerate() {
            let xn = rms_norm(&h, &l.attn_norm, eps);
            let mut q = matvec_bias(&l.wq, &xn, qd, d, l.bq.as_deref());
            let mut k = matvec_bias(&l.wk, &xn, kvd, d, l.bk.as_deref());
            let v = matvec_bias(&l.wv, &xn, kvd, d, l.bv.as_deref());

            if let Some(qn) = &l.q_norm {
                for hi in 0..nh {
                    let s = &mut q[hi * hd..(hi + 1) * hd];
                    rms_norm_inplace(s, qn, eps);
                }
            }
            if let Some(kn) = &l.k_norm {
                for hi in 0..nkv {
                    let s = &mut k[hi * hd..(hi + 1) * hd];
                    rms_norm_inplace(s, kn, eps);
                }
            }
            rope_inplace(&mut q, nh, hd, pos, &self.inv_freq);
            rope_inplace(&mut k, nkv, hd, pos, &self.inv_freq);

            k_cache[li].extend_from_slice(&k);
            v_cache[li].extend_from_slice(&v);
            let seq_len = k_cache[li].len() / kvd;

            let mut ctx = vec![0.0f32; qd];
            let mut scores = vec![0.0f32; seq_len];
            for hi in 0..nh {
                let kvh = hi / gqa;
                let qs = &q[hi * hd..(hi + 1) * hd];
                let mut max_s = f32::NEG_INFINITY;
                for s in 0..seq_len {
                    let ks = &k_cache[li][s * kvd + kvh * hd..s * kvd + (kvh + 1) * hd];
                    let dot: f32 = qs.iter().zip(ks).map(|(a, b)| a * b).sum();
                    let sc = dot * scale;
                    scores[s] = sc;
                    if sc > max_s {
                        max_s = sc;
                    }
                }
                let mut sum_e = 0.0f32;
                for sc in &mut scores {
                    *sc = (*sc - max_s).exp();
                    sum_e += *sc;
                }
                let inv_s = 1.0 / sum_e.max(1e-20);
                let out_s = &mut ctx[hi * hd..(hi + 1) * hd];
                for s in 0..seq_len {
                    let p = scores[s] * inv_s;
                    let vs = &v_cache[li][s * kvd + kvh * hd..s * kvd + (kvh + 1) * hd];
                    for c in 0..hd {
                        out_s[c] += p * vs[c];
                    }
                }
            }

            let ao = matvec_bias(&l.wo, &ctx, d, qd, None);
            for (dst, src) in h.iter_mut().zip(&ao) {
                *dst += src;
            }

            let mn = rms_norm(&h, &l.mlp_norm, eps);
            let mut gate = matvec_bias(&l.w_gate, &mn, mlp, d, None);
            let up = matvec_bias(&l.w_up, &mn, mlp, d, None);
            for (g, &u) in gate.iter_mut().zip(&up) {
                let s = *g / (1.0 + (-*g).exp());
                *g = s * u;
            }
            let mo = matvec_bias(&l.w_down, &gate, d, mlp, None);
            for (dst, src) in h.iter_mut().zip(&mo) {
                *dst += src;
            }
        }

        let hidden = rms_norm(&h, &self.final_norm, eps);
        let head = self.lm_head.as_deref().unwrap_or(&self.embed);
        let logits = matvec_bias(head, &hidden, self.config.vocab_size, d, None);
        (hidden, logits)
    }
}

#[inline]
fn rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let msq: f32 = x.iter().map(|&v| v * v).sum::<f32>() / x.len().max(1) as f32;
    let ir = 1.0 / (msq + eps).sqrt();
    x.iter().zip(w).map(|(&a, &b)| a * ir * b).collect()
}

#[inline]
fn rms_norm_inplace(x: &mut [f32], w: &[f32], eps: f32) {
    let msq: f32 = x.iter().map(|&v| v * v).sum::<f32>() / x.len().max(1) as f32;
    let ir = 1.0 / (msq + eps).sqrt();
    for (a, &b) in x.iter_mut().zip(w) {
        *a = *a * ir * b;
    }
}

#[inline]
fn rope_inplace(buf: &mut [f32], n_heads: usize, hd: usize, pos: usize, inv_freq: &[f32]) {
    let half = hd / 2;
    for hi in 0..n_heads {
        let head = &mut buf[hi * hd..(hi + 1) * hd];
        let (left, right) = head.split_at_mut(half);
        for i in 0..half {
            let ang = pos as f32 * inv_freq[i];
            let (s, c) = ang.sin_cos();
            let x0 = left[i];
            let x1 = right[i];
            left[i] = x0 * c - x1 * s;
            right[i] = x0 * s + x1 * c;
        }
    }
}

#[inline]
fn matvec_bias(w: &[f32], x: &[f32], out_dim: usize, in_dim: usize, bias: Option<&[f32]>) -> Vec<f32> {
    let mut y = vec![0.0f32; out_dim];
    for o in 0..out_dim {
        let row = &w[o * in_dim..(o + 1) * in_dim];
        let mut acc = bias.map_or(0.0, |b| b[o]);
        for i in 0..in_dim {
            acc += row[i] * x[i];
        }
        y[o] = acc;
    }
    y
}

/// Load any dense Qwen2 / Qwen2.5 checkpoint directory (single-file or multi-shard,
/// tied or untied `lm_head.weight`) into a GPU-resident [`GptModelResident`].
#[cfg(feature = "rocm")]
pub fn load_qwen_resident_dir(
    dir: &Path,
    max_seq: usize,
) -> Result<(modgrad_transformer::resident::GptModelResident, HfQwenConfig), BoxErr> {
    use modgrad_transformer::attention::{AttentionWeights, CausalSelfAttention};
    use modgrad_transformer::block::TransformerBlock;
    use modgrad_transformer::config::{
        GptConfig, MlpActivation, Precision, ResidualConfig, SmearConfig, ValueEmbedConfig,
        WindowPattern,
    };
    use modgrad_transformer::dims::{
        HeadDim, LayerIdx, MlpDim, ModelDim, NumHeads, NumKvHeads, NumLayers, SeqLen, VocabSize,
    };
    use modgrad_transformer::mlp::{Mlp, MlpWeights, SwigluMlp, SwigluWeights};
    use modgrad_transformer::model::GptModel;
    use modgrad_transformer::norm::ScaledRmsNorm;
    use modgrad_transformer::position::fixed::FixedPositioning;
    use modgrad_transformer::resident::GptModelResident;
    use modgrad_transformer::residual::ResidualLambdas;
    use modgrad_transformer::rope::RotaryEmbedding;
    use modgrad_transformer::smear::{Inference, Smear, SmearWeights, Training};
    use modgrad_transformer::tensor::Tensor2;

    let started = Instant::now();
    let cfg = HfQwenConfig::from_dir(dir)?;
    if cfg.has_qk_norm {
        return Err(
            "Qwen3 resident GPU path requires QK-norm support in GptModelResident; use CPU engine for Qwen3 until enabled"
                .into(),
        );
    }
    if cfg.q_dim() != cfg.hidden_size {
        return Err(format!(
            "resident loader expects q_dim ({}) == hidden_size ({})",
            cfg.q_dim(),
            cfg.hidden_size
        )
        .into());
    }

    let mut st = ShardedSafetensors::open(dir)?;
    let d = cfg.hidden_size;
    let kvd = cfg.kv_dim();
    let mlp = cfg.intermediate_size;
    let v = cfg.vocab_size;
    let nl = cfg.num_hidden_layers;

    let config = GptConfig {
        model_dim: ModelDim::new(d),
        num_heads: NumHeads::new(cfg.num_attention_heads),
        num_kv_heads: NumKvHeads::new(cfg.num_key_value_heads),
        head_dim: HeadDim::new(cfg.head_dim),
        num_layers: NumLayers::new(nl),
        vocab_size: VocabSize::new(v),
        mlp_dim: MlpDim::new(mlp),
        max_seq_len: SeqLen::new(max_seq),
        rope_base: cfg.rope_theta,
        qk_norm_scale: 1.0,
        use_qk_norm: false,
        window_pattern: WindowPattern::Full,
        mlp_activation: MlpActivation::SwiGlu,
        layer_overrides: Vec::new(),
        tie_embeddings: cfg.tie_word_embeddings,
        logit_cap: 0.0,
        recurrent_steps: 1,
        has_exit_gate: false,
        value_embed: ValueEmbedConfig::default(),
        residual: ResidualConfig {
            resid_start: 1.0,
            resid_end: 1.0,
            x0_start: 0.0,
            x0_end: 0.0,
            backout_lambda: 0.0,
        },
        smear: SmearConfig::default(),
        precision: Precision::F32,
        norm_eps: cfg.rms_norm_eps,
    };
    config.validate().map_err(|e| format!("qwen config validate: {e:?}"))?;

    let embed_data = st.read_tensor("model.embed_tokens.weight")?;
    let lm_head_data = match st.read_tensor_opt("lm_head.weight")? {
        Some(w) => w,
        None => embed_data.clone(),
    };
    let final_norm_scale = st.read_tensor("model.norm.weight")?;

    let mut blocks_host = Vec::with_capacity(nl);
    let mut swiglu_mlps = Vec::with_capacity(nl);
    let mut q_biases = Vec::with_capacity(nl);
    let mut k_biases = Vec::with_capacity(nl);
    let mut v_biases = Vec::with_capacity(nl);
    let mut attn_norm_scales = Vec::with_capacity(nl);
    let mut mlp_norm_scales = Vec::with_capacity(nl);

    for li in 0..nl {
        let p = format!("model.layers.{li}");
        let wq = st.read_tensor(&format!("{p}.self_attn.q_proj.weight"))?;
        let wk = st.read_tensor(&format!("{p}.self_attn.k_proj.weight"))?;
        let wv = st.read_tensor(&format!("{p}.self_attn.v_proj.weight"))?;
        let wo = st.read_tensor(&format!("{p}.self_attn.o_proj.weight"))?;
        let bq = st.read_tensor_opt(&format!("{p}.self_attn.q_proj.bias"))?.unwrap_or_else(|| vec![0.0; d]);
        let bk = st.read_tensor_opt(&format!("{p}.self_attn.k_proj.bias"))?.unwrap_or_else(|| vec![0.0; kvd]);
        let bv = st.read_tensor_opt(&format!("{p}.self_attn.v_proj.bias"))?.unwrap_or_else(|| vec![0.0; kvd]);
        let gate = st.read_tensor(&format!("{p}.mlp.gate_proj.weight"))?;
        let up = st.read_tensor(&format!("{p}.mlp.up_proj.weight"))?;
        let down = st.read_tensor(&format!("{p}.mlp.down_proj.weight"))?;
        let an = st.read_tensor(&format!("{p}.input_layernorm.weight"))?;
        let mn = st.read_tensor(&format!("{p}.post_attention_layernorm.weight"))?;

        let attn = CausalSelfAttention::new(
            AttentionWeights {
                wq: Tensor2::new(wq, d, d).ok_or("wq shape")?,
                wk: Tensor2::new(wk, kvd, d).ok_or("wk shape")?,
                wv: Tensor2::new(wv, kvd, d).ok_or("wv shape")?,
                wo: Tensor2::new(wo, d, d).ok_or("wo shape")?,
            },
            &config,
        );
        let placeholder_mlp = Mlp::new(
            MlpWeights { fc: Tensor2::zeros(mlp, d), proj: Tensor2::zeros(d, mlp) },
            config.model_dim,
            config.mlp_dim,
        );
        let lidx = LayerIdx::new(li, config.num_layers).ok_or("layer idx")?;
        blocks_host.push(TransformerBlock::new(attn, placeholder_mlp, None, lidx, &config));
        swiglu_mlps.push(SwigluMlp::new(
            SwigluWeights {
                gate: Tensor2::new(gate, mlp, d).ok_or("gate shape")?,
                up: Tensor2::new(up, mlp, d).ok_or("up shape")?,
                down: Tensor2::new(down, d, mlp).ok_or("down shape")?,
            },
            config.model_dim,
            config.mlp_dim,
        ));
        q_biases.push(bq);
        k_biases.push(bk);
        v_biases.push(bv);
        attn_norm_scales.push(an);
        mlp_norm_scales.push(mn);
    }

    let smear_gate = vec![0.0f32; d * config.smear.gate_channels];
    let model = GptModel {
        embed: Tensor2::new(embed_data, v, d).ok_or("embed shape")?,
        lm_head: Tensor2::new(lm_head_data, v, d).ok_or("lm_head shape")?,
        final_norm: ScaledRmsNorm::new(final_norm_scale, config.norm_eps),
        smear_inference: Smear::<Inference>::new(SmearWeights::new(smear_gate.clone(), config.model_dim, &config.smear)),
        smear_training: Smear::<Training>::new(SmearWeights::new(smear_gate, config.model_dim, &config.smear)),
        blocks: blocks_host,
        lambdas: ResidualLambdas::from_config(&config.residual, config.num_layers),
        rope: RotaryEmbedding::new(config.head_dim, config.max_seq_len, config.rope_base),
        position: Box::new(FixedPositioning),
        config: config.clone(),
    };

    let mut resident = GptModelResident::from_model(&model, &swiglu_mlps)
        .map_err(|e| format!("resident upload: {e:?}"))?;
    for (li, block) in resident.blocks.iter_mut().enumerate() {
        block.attn.q_proj.bias_dev.copy_from_host(&q_biases[li]).map_err(|e| format!("{e:?}"))?;
        block.attn.k_proj.bias_dev.copy_from_host(&k_biases[li]).map_err(|e| format!("{e:?}"))?;
        block.attn.v_proj.bias_dev.copy_from_host(&v_biases[li]).map_err(|e| format!("{e:?}"))?;
        block.attn_norm_weight_dev.copy_from_host(&attn_norm_scales[li]).map_err(|e| format!("{e:?}"))?;
        block.mlp_norm_weight_dev.copy_from_host(&mlp_norm_scales[li]).map_err(|e| format!("{e:?}"))?;
    }
    eprintln!(
        "hf_qwen: loaded {} ({}L d={} v={} shards={}) onto GPU in {} ms",
        cfg.model_type,
        nl,
        d,
        v,
        st.shards.len(),
        started.elapsed().as_millis()
    );
    Ok((resident, cfg))
}
