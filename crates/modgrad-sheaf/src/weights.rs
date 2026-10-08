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

fn get<'a>(m: &'a Flat, key: &str) -> &'a FlatTensor {
    m.get(key)
        .unwrap_or_else(|| panic!("missing param tensor '{key}'"))
}

/// Load a Flax `Dense` whose kernel is stored `[in, out]` row-major, transposing
/// it to modgrad's `[out, in]` layout.
fn dense(m: &Flat, prefix: &str) -> Dense {
    let k = get(m, &format!("{prefix}/kernel"));
    let b = get(m, &format!("{prefix}/bias"));
    assert_eq!(k.shape.len(), 2, "{prefix}/kernel not 2-D");
    let (in_dim, out_dim) = (k.shape[0], k.shape[1]);
    assert_eq!(b.shape, vec![out_dim], "{prefix}/bias mismatch");
    let mut w = vec![0.0f32; in_dim * out_dim];
    for i in 0..in_dim {
        for o in 0..out_dim {
            w[o * in_dim + i] = k.data[i * out_dim + o];
        }
    }
    Dense { w, b: b.data.clone(), in_dim, out_dim }
}

fn ln(m: &Flat, prefix: &str) -> LnParams {
    LnParams {
        scale: get(m, &format!("{prefix}/scale")).data.clone(),
        bias: get(m, &format!("{prefix}/bias")).data.clone(),
    }
}

impl SheafWeights {
    /// Build from a flat param map (keys are `/`-joined Flax paths).
    pub fn from_flat(m: &Flat, cfg: SheafConfig) -> Self {
        let enc = "MLPEncoderV2_0";
        let dec = "ConcatMLPDecoderV2_0";
        let encoder = Encoder {
            input_norm_scale: get(m, &format!("{enc}/input_norm/scale")).data.clone(),
            dense: dense(m, &format!("{enc}/dense")),
            comm_dense: dense(m, &format!("{enc}/comm_head/comm_dense")),
            comm_norm: ln(m, &format!("{enc}/comm_head/comm_norm")),
            q_diag: dense(m, &format!("{enc}/objective_heads/q_diag_dense")),
            q: dense(m, &format!("{enc}/objective_heads/q_dense")),
            l1: dense(m, &format!("{enc}/objective_heads/l1_weight_dense")),
            upper: dense(m, &format!("{enc}/objective_heads/upper_bound_dense")),
            lora_pre_ln: ln(m, &format!("{enc}/lora_pre_ln")),
            lora_a: dense(m, &format!("{enc}/lora_A_dense")),
            lora_b: dense(m, &format!("{enc}/lora_B_dense")),
        };
        let decoder = Decoder {
            input_norm_scale: get(m, &format!("{dec}/input_norm/scale")).data.clone(),
            dense: dense(m, &format!("{dec}/dense")),
            output_dense: dense(m, &format!("{dec}/output_dense")),
        };
        let rho_raw = get(m, "rho_raw").data[0];
        let rm = DIR_NAMES
            .iter()
            .map(|d| get(m, &format!("rm/R_{d}")).data.clone())
            .collect();
        SheafWeights { cfg, encoder, decoder, rho_raw, rm }
    }
}
