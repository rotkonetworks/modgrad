//! Exact Rust port of FLOP `lane_producer.py` and `flatten.py`.
//!
//! Emits quantized `i16` TOPLOC2 lanes matching Python byte-for-byte (including
//! round-half-to-even quantization, SHA-256 counter-mode expansion, and Box-Muller
//! DiFR projections).

use serde_json::Value;
use sha2::{Digest, Sha256};

pub const DEFAULT_SCALE: f64 = 1000.0;
pub const DEFAULT_DIM: usize = 32;
pub const DEFAULT_K: usize = 8;
pub const FINAL_NORM_WIRE_INDEX: u32 = 0xFFFF_FFFF;
const DOMAIN: &[u8] = b"FLOP_TOPLOC_LANE_V1";

#[inline]
pub fn quantize_i16(value: f64, scale: f64) -> i16 {
    let rounded = (value * scale).round_ties_even();
    if rounded > 32767.0 {
        32767
    } else if rounded < -32768.0 {
        -32768
    } else {
        rounded as i16
    }
}

fn expand_bytes(seed: &[u8], n: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(n + 32);
    let mut counter = 0u32;
    while out.len() < n {
        let mut h = Sha256::new();
        h.update(seed);
        h.update(counter.to_le_bytes());
        out.extend_from_slice(&h.finalize());
        counter += 1;
    }
    out.truncate(n);
    out
}

fn bytes_to_unit_floats(raw: &[u8]) -> Vec<f64> {
    let mut floats = Vec::with_capacity(raw.len() / 4);
    for chunk in raw.chunks_exact(4) {
        let u = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        floats.push((u as f64 / 4294967295.0) * 2.0 - 1.0);
    }
    floats
}

fn seeded_gaussians(seed: &[u8], n: usize) -> Vec<f64> {
    let mut s = Vec::with_capacity(seed.len() + 7);
    s.extend_from_slice(seed);
    s.extend_from_slice(b"|gauss|");
    let raw = expand_bytes(&s, (n + 1) * 8);
    let uniforms = bytes_to_unit_floats(&raw);
    let u: Vec<f64> = uniforms
        .into_iter()
        .map(|x| ((x + 1.0) * 0.5).clamp(1e-12, 1.0 - 1e-12))
        .collect();
    let mut out = Vec::with_capacity(n);
    let mut i = 0;
    while out.len() < n {
        let u1 = u[i];
        let u2 = u[i + 1];
        i += 2;
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        out.push(r * theta.cos());
        if out.len() < n {
            out.push(r * theta.sin());
        }
    }
    out.truncate(n);
    out
}

/// Deterministic reference hidden state (used only when `--mock-reference` is selected).
pub fn reference_hidden(
    prompt: &str,
    model_hash: &[u8; 32],
    layer_index: u32,
    turn: u32,
    seed: &[u8; 32],
    dim: usize,
) -> Vec<f32> {
    let pb = prompt.as_bytes();
    let mut h = Sha256::new();
    h.update(DOMAIN);
    h.update(b"|ref|");
    h.update(model_hash);
    h.update(layer_index.to_le_bytes());
    h.update(turn.to_le_bytes());
    h.update(seed);
    h.update((pb.len() as u32).to_le_bytes());
    h.update(pb);
    let mat_hash = h.finalize();
    let raw = expand_bytes(&mat_hash, dim * 4);
    bytes_to_unit_floats(&raw)
        .into_iter()
        .take(dim)
        .map(|x| x as f32)
        .collect()
}

/// Option A: top-`k` activations by `|a_i|`, ties broken by ascending index.
pub fn topk_lanes(hidden: &[f32], k: usize, scale: f64) -> Result<Vec<i16>, String> {
    if k < 1 {
        return Err("k must be >= 1".into());
    }
    if hidden.len() < k {
        return Err(format!("hidden dim {} < k {k}", hidden.len()));
    }
    let mut ranked: Vec<(usize, f64)> = hidden.iter().enumerate().map(|(i, &v)| (i, v as f64)).collect();
    ranked.sort_by(|a, b| {
        b.1.abs()
            .total_cmp(&a.1.abs())
            .then_with(|| a.0.cmp(&b.0))
    });
    Ok(ranked
        .into_iter()
        .take(k)
        .map(|(_, v)| quantize_i16(v, scale))
        .collect())
}

/// Option B (DiFR): seeded random Gaussian projection `P · a`, quantized `i16`.
pub fn difr_lanes(hidden: &[f32], seed: &[u8; 32], k: usize, scale: f64) -> Result<Vec<i16>, String> {
    let dim = hidden.len();
    if dim < 1 {
        return Err("hidden must be non-empty".into());
    }
    if k < 1 {
        return Err("k must be >= 1".into());
    }
    let inv_sqrt_k = 1.0 / (k as f64).sqrt();
    let mut h = Sha256::new();
    h.update(DOMAIN);
    h.update(b"|difr|");
    h.update(seed);
    h.update((dim as u32).to_le_bytes());
    h.update((k as u32).to_le_bytes());
    let g_seed = h.finalize();
    let g = seeded_gaussians(&g_seed, dim * k);
    let mut projected = vec![0.0f64; k];
    for (i, &a) in hidden.iter().enumerate() {
        let af = a as f64;
        let row = &g[i * k..(i + 1) * k];
        for j in 0..k {
            projected[j] += af * (row[j] * inv_sqrt_k);
        }
    }
    Ok(projected.into_iter().map(|v| quantize_i16(v, scale)).collect())
}

/// Dispatch TOPLOC lane producer (`"topk"` or `"difr"`).
pub fn produce_lanes(
    hidden: &[f32],
    producer: &str,
    seed: &[u8; 32],
    k: usize,
) -> Result<Vec<i16>, String> {
    match producer.to_ascii_lowercase().as_str() {
        "topk" => topk_lanes(hidden, k, DEFAULT_SCALE),
        "difr" => difr_lanes(hidden, seed, k, DEFAULT_SCALE),
        other => Err(format!("unknown producer: {other}")),
    }
}

/// Mirror of `flatten.py`: canonical chat message flattening matching `hashPromptUtf8`.
pub fn flatten_message(message: &Value) -> String {
    let Some(obj) = message.as_object() else {
        return String::new();
    };
    let Some(content) = obj.get("content") else {
        return String::new();
    };
    if let Some(s) = content.as_str() {
        return s.to_string();
    }
    if let Some(arr) = content.as_array() {
        let parts: Vec<String> = arr
            .iter()
            .filter_map(|p| {
                let po = p.as_object()?;
                let ty = po.get("type")?.as_str()?;
                if ty == "text" || ty == "input_text" {
                    Some(match po.get("text") {
                        Some(Value::String(s)) => s.clone(),
                        Some(v) => v.to_string(),
                        None => String::new(),
                    })
                } else {
                    None
                }
            })
            .collect();
        return parts.join("\n");
    }
    String::new()
}

pub fn flatten_messages(messages: &[Value]) -> String {
    messages.iter().map(flatten_message).collect::<Vec<_>>().join("\n")
}
