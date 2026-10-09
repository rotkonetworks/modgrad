//! Sheaf-ADMM maze model parameters, plus a loader from a flat `name -> tensor`
//! map (the layout the JAX fixture / checkpoint exports).

use std::collections::HashMap;

use crate::config::{DIR_NAMES, SheafConfig};
use crate::ops::Dense;

/// A raw tensor as exported from JAX: shape + row-major data.
#[derive(Clone)]
pub struct FlatTensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

/// LayerNorm parameters (learnable scale + bias).
#[derive(Debug, Clone)]
pub struct LnParams {
    pub scale: Vec<f32>,
    pub bias: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct Encoder {
    pub input_norm_scale: Vec<f32>, // RMSNorm over flattened patch
    pub dense: Dense,               // -> enc_hidden
    pub comm_dense: Dense,          // hidden -> d_v (consensus seed h)
    pub comm_norm: LnParams,        // LayerNorm on h
    pub q_diag: Dense,              // hidden -> d_v
    pub q: Dense,                   // hidden -> d_v
    pub l1: Dense,                  // hidden -> d_v
    pub upper: Dense,               // hidden -> d_v
    pub lora_pre_ln: LnParams,      // LayerNorm before LoRA heads
    pub lora_a: Dense,              // hidden -> K*d_e*r
    pub lora_b: Dense,              // hidden -> K*d_v*r
}

#[derive(Debug, Clone)]
pub struct Decoder {
    pub input_norm_scale: Vec<f32>, // RMSNorm on concat(patch, x)
    pub dense: Dense,               // -> dec_hidden
    pub output_dense: Dense,        // -> patch*patch*num_classes
}

#[derive(Debug, Clone)]
pub struct SheafWeights {
    pub cfg: SheafConfig,
    pub encoder: Encoder,
    pub decoder: Decoder,
    pub rho_raw: f32,
    /// 8 base restriction maps, each row-major `[d_e, d_v]`, in `DIR_NAMES` order.
    pub rm: Vec<Vec<f32>>,
}

type Flat = HashMap<String, FlatTensor>;

fn get<'a>(m: &'a Flat, key: &str) -> Result<&'a FlatTensor, String> {
    m.get(key).ok_or_else(|| format!("missing param tensor '{key}'"))
}

/// A 1-D (or `[1, n]`) vector of exactly `n` values.
fn vec_n(m: &Flat, key: &str, n: usize) -> Result<Vec<f32>, String> {
    let t = get(m, key)?;
    let numel: usize = t.shape.iter().product();
    if t.data.len() != n || numel != n {
        return Err(format!("'{key}': expected {n} values, got shape {:?} ({} values)", t.shape, t.data.len()));
    }
    Ok(t.data.clone())
}

/// Load a Flax `Dense` whose kernel is stored `[in, out]` row-major, transposing
/// it to modgrad's `[out, in]` layout. Checks the shape against `(in_dim, out_dim)`.
fn dense(m: &Flat, prefix: &str, in_dim: usize, out_dim: usize) -> Result<Dense, String> {
    let k = get(m, &format!("{prefix}/kernel"))?;
    if k.shape != [in_dim, out_dim] || k.data.len() != in_dim * out_dim {
        return Err(format!(
            "'{prefix}/kernel': expected shape [{in_dim}, {out_dim}], got {:?} ({} values)",
            k.shape,
            k.data.len()
        ));
    }
    let b = vec_n(m, &format!("{prefix}/bias"), out_dim)?;
    let mut w = vec![0.0f32; in_dim * out_dim];
    for i in 0..in_dim {
        for o in 0..out_dim {
            w[o * in_dim + i] = k.data[i * out_dim + o];
        }
    }
    Ok(Dense { w, b, in_dim, out_dim })
}

fn ln(m: &Flat, prefix: &str, n: usize) -> Result<LnParams, String> {
    Ok(LnParams { scale: vec_n(m, &format!("{prefix}/scale"), n)?, bias: vec_n(m, &format!("{prefix}/bias"), n)? })
}

impl SheafWeights {
    /// Build from a flat param map (keys are `/`-joined Flax paths). Every
    /// tensor's shape is checked against `cfg`; a missing tensor or a shape
    /// mismatch is an error. A missing `rho_raw` (checkpoints written while rho
    /// was frozen) loads as 0, i.e. rho at its init `rho_init`.
    pub fn from_flat(m: &Flat, cfg: SheafConfig) -> Result<Self, String> {
        let enc = "MLPEncoderV2_0";
        let dec = "ConcatMLPDecoderV2_0";
        let (plen, dv, de, r, kk) = (cfg.patch_len(), cfg.d_v, cfg.d_e, cfg.lora_rank, cfg.num_directions);
        let (eh, dh) = (cfg.enc_hidden, cfg.dec_hidden);
        if kk != DIR_NAMES.len() {
            return Err(format!("num_directions={kk} unsupported (restriction maps are named for {} directions)", DIR_NAMES.len()));
        }
        let encoder = Encoder {
            input_norm_scale: vec_n(m, &format!("{enc}/input_norm/scale"), plen)?,
            dense: dense(m, &format!("{enc}/dense"), plen, eh)?,
            comm_dense: dense(m, &format!("{enc}/comm_head/comm_dense"), eh, dv)?,
            comm_norm: ln(m, &format!("{enc}/comm_head/comm_norm"), dv)?,
            q_diag: dense(m, &format!("{enc}/objective_heads/q_diag_dense"), eh, dv)?,
            q: dense(m, &format!("{enc}/objective_heads/q_dense"), eh, dv)?,
            l1: dense(m, &format!("{enc}/objective_heads/l1_weight_dense"), eh, dv)?,
            upper: dense(m, &format!("{enc}/objective_heads/upper_bound_dense"), eh, dv)?,
            lora_pre_ln: ln(m, &format!("{enc}/lora_pre_ln"), eh)?,
            lora_a: dense(m, &format!("{enc}/lora_A_dense"), eh, kk * de * r)?,
            lora_b: dense(m, &format!("{enc}/lora_B_dense"), eh, kk * dv * r)?,
        };
        let decoder = Decoder {
            input_norm_scale: vec_n(m, &format!("{dec}/input_norm/scale"), cfg.dec_in())?,
            dense: dense(m, &format!("{dec}/dense"), cfg.dec_in(), dh)?,
            output_dense: dense(m, &format!("{dec}/output_dense"), dh, plen)?,
        };
        let rho_raw = match m.get("rho_raw") {
            None => 0.0,
            Some(t) if t.data.len() == 1 => t.data[0],
            Some(t) => return Err(format!("'rho_raw': expected a scalar, got {} values", t.data.len())),
        };
        let mut rm = Vec::with_capacity(kk);
        for d in DIR_NAMES {
            let key = format!("rm/R_{d}");
            let t = get(m, &key)?;
            if t.shape != [de, dv] || t.data.len() != de * dv {
                return Err(format!("'{key}': expected shape [{de}, {dv}], got {:?}", t.shape));
            }
            rm.push(t.data.clone());
        }
        Ok(SheafWeights { cfg, encoder, decoder, rho_raw, rm })
    }
}
