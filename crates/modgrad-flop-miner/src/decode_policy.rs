//! Exact Rust port of FLOP `decode_policy.py` and `serving_profile.py`.
//!
//! `decode_policy_hash = sha256(b"FLOP_DECODE_POLICY_HASH_V1" || SCALE(policy))`
//! `serving_class_hash = sha256(b"FLOP_TEXT_SERVING_PROFILE_V1" || root_32B || canonical_json)`

use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use crate::modelpack::{hex_decode_32, hex_encode};

const DECODE_POLICY_DOMAIN: &[u8] = b"FLOP_DECODE_POLICY_HASH_V1";
const SERVING_PROFILE_DOMAIN: &[u8] = b"FLOP_TEXT_SERVING_PROFILE_V1";
const POLICY_CLASSES: [&str; 4] = ["TextGeneration", "ImageDenoise", "Rollout", "ControlLoop"];

#[derive(Debug, Clone)]
pub struct ResolvedSampling {
    pub temperature: f64,
    pub top_p: Option<f64>,
    pub top_k: Option<usize>,
    pub repetition_penalty: f64,
}

#[derive(Debug, Clone)]
pub enum SamplingError {
    Conflict(String),
}

impl std::fmt::Display for SamplingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SamplingError::Conflict(m) => f.write_str(m),
        }
    }
}

fn get_u64(v: &Value, name: &str) -> Result<u64, String> {
    if v.is_boolean() {
        return Err(format!("decode policy {name} must be an integer"));
    }
    v.as_u64().ok_or_else(|| format!("decode policy {name} must be a non-negative integer"))
}

fn encode_class(v: &Value) -> Result<Vec<u8>, String> {
    if let Some(obj) = v.as_object() {
        if obj.len() != 1 {
            return Err("decode policy class object must be {'Other': <u16>}".into());
        }
        let other = obj
            .get("Other")
            .ok_or_else(|| "decode policy class object must be {'Other': <u16>}".to_string())?;
        let idx = get_u64(other, "class.Other")?;
        if idx > u16::MAX as u64 {
            return Err("decode policy class.Other out of range for u16".into());
        }
        let mut out = Vec::with_capacity(3);
        out.push(POLICY_CLASSES.len() as u8);
        out.extend_from_slice(&(idx as u16).to_le_bytes());
        return Ok(out);
    }
    let s = v.as_str().ok_or_else(|| format!("unknown decode policy class {v}"))?;
    let pos = POLICY_CLASSES
        .iter()
        .position(|&c| c == s)
        .ok_or_else(|| format!("unknown decode policy class {s:?}"))?;
    Ok(vec![pos as u8])
}

fn encode_output_transform(v: &Value) -> Result<Vec<u8>, String> {
    if let Some(obj) = v.as_object() {
        if obj.len() != 1 {
            return Err("output_transform object must be {'TransformId': <hash>}".into());
        }
        let h = obj
            .get("TransformId")
            .and_then(Value::as_str)
            .ok_or_else(|| "output_transform object must be {'TransformId': <hash>}".to_string())?;
        let bytes = hex_decode_32(h, "output_transform.TransformId")?;
        let mut out = Vec::with_capacity(33);
        out.push(1);
        out.extend_from_slice(&bytes);
        return Ok(out);
    }
    if v.as_str() == Some("Identity") {
        return Ok(vec![0]);
    }
    Err(format!("unknown output_transform {v}"))
}

pub fn encode_decode_policy(policy: &Value) -> Result<Vec<u8>, String> {
    let obj = policy.as_object().ok_or("decode policy must be a JSON object")?;
    let sampling = obj
        .get("sampling")
        .and_then(Value::as_object)
        .ok_or("decode policy needs a sampling object")?;

    let mut out = Vec::with_capacity(140);
    let version = match obj.get("version") {
        Some(v) => get_u64(v, "version")?,
        None => 1,
    };
    if version > u16::MAX as u64 {
        return Err("decode policy version out of range for u16".into());
    }
    out.extend_from_slice(&(version as u16).to_le_bytes());

    let class_v = obj.get("class").cloned().unwrap_or_else(|| Value::String("TextGeneration".into()));
    out.extend_from_slice(&encode_class(&class_v)?);

    let tok_h = obj
        .get("tokenizer_hash")
        .and_then(Value::as_str)
        .ok_or("decode policy missing tokenizer_hash")?;
    out.extend_from_slice(&hex_decode_32(tok_h, "tokenizer_hash")?);

    let s_u32 = |k: &str| -> Result<u32, String> {
        let v = sampling.get(k).ok_or_else(|| format!("decode policy sampling missing {k}"))?;
        let n = get_u64(v, k)?;
        u32::try_from(n).map_err(|_| format!("decode policy sampling.{k} out of range for u32"))
    };
    out.extend_from_slice(&s_u32("temperature_milli")?.to_le_bytes());
    out.extend_from_slice(&s_u32("top_p_ppm")?.to_le_bytes());
    out.extend_from_slice(&s_u32("top_k")?.to_le_bytes());
    out.extend_from_slice(&s_u32("repetition_penalty_ppm")?.to_le_bytes());

    let bw_v = sampling
        .get("beam_width")
        .ok_or("decode policy sampling missing beam_width")?;
    let bw = u16::try_from(get_u64(bw_v, "beam_width")?)
        .map_err(|_| "decode policy sampling.beam_width out of range for u16".to_string())?;
    out.extend_from_slice(&bw.to_le_bytes());

    let seed_v = sampling.get("seed").ok_or("decode policy sampling missing seed")?;
    let seed = get_u64(seed_v, "seed")?;
    out.extend_from_slice(&seed.to_le_bytes());

    let stop_h = obj
        .get("stop_conditions_hash")
        .and_then(Value::as_str)
        .ok_or("decode policy missing stop_conditions_hash")?;
    out.extend_from_slice(&hex_decode_32(stop_h, "stop_conditions_hash")?);

    let ot = obj.get("output_transform").cloned().unwrap_or_else(|| Value::String("Identity".into()));
    out.extend_from_slice(&encode_output_transform(&ot)?);

    let cp_h = obj
        .get("class_policy_hash")
        .and_then(Value::as_str)
        .ok_or("decode policy missing class_policy_hash")?;
    out.extend_from_slice(&hex_decode_32(cp_h, "class_policy_hash")?);

    Ok(out)
}

/// Hex digest (64 lowercase chars, no `0x`) matching `hp_poui::DecodePolicy::hash()`.
pub fn decode_policy_hash(policy: &Value) -> Result<String, String> {
    let encoded = encode_decode_policy(policy)?;
    let mut h = Sha256::new();
    h.update(DECODE_POLICY_DOMAIN);
    h.update(&encoded);
    Ok(hex_encode(&h.finalize()))
}

fn canonical_sorted_value(v: &Value) -> Value {
    match v {
        Value::Object(m) => {
            let mut sorted: Vec<_> = m.iter().collect();
            sorted.sort_by(|a, b| a.0.cmp(b.0));
            let mut out = Map::new();
            for (k, val) in sorted {
                out.insert(k.clone(), canonical_sorted_value(val));
            }
            Value::Object(out)
        }
        Value::Array(arr) => Value::Array(arr.iter().map(canonical_sorted_value).collect()),
        other => other.clone(),
    }
}

/// Compute `0x`-prefixed serving profile class hash matching `serving_profile.py`.
pub fn serving_class_hash(root_hex: &str, profile: &Value) -> Result<String, String> {
    let root = hex_decode_32(root_hex, "root")?;
    let canon = serde_json::to_vec(&canonical_sorted_value(profile))
        .map_err(|e| format!("canonicalize serving profile: {e}"))?;
    let mut h = Sha256::new();
    h.update(SERVING_PROFILE_DOMAIN);
    h.update(root);
    h.update(&canon);
    Ok(format!("0x{}", hex_encode(&h.finalize())))
}

/// Mirror of `decode_policy.resolve_sampling`: under a pinned policy, the policy fixes
/// sampling and any conflicting request parameter is rejected as HTTP 400.
pub fn resolve_sampling(
    policy_sampling: Option<&Value>,
    request: &Value,
) -> Result<ResolvedSampling, SamplingError> {
    match policy_sampling {
        None => {
            let temperature = request.get("temperature").and_then(Value::as_f64).unwrap_or(0.0);
            let top_p = request.get("top_p").and_then(Value::as_f64);
            let top_k = request.get("top_k").and_then(Value::as_u64).map(|x| x as usize);
            let repetition_penalty = request
                .get("repetition_penalty")
                .and_then(Value::as_f64)
                .unwrap_or(1.0);
            Ok(ResolvedSampling { temperature, top_p, top_k, repetition_penalty })
        }
        Some(ps) => {
            let temperature = ps.get("temperature_milli").and_then(Value::as_u64).unwrap_or(0) as f64 / 1000.0;
            let top_p = ps.get("top_p_ppm").and_then(Value::as_u64).unwrap_or(1_000_000) as f64 / 1_000_000.0;
            let top_k = ps.get("top_k").and_then(Value::as_u64).unwrap_or(0) as usize;
            let rep = ps
                .get("repetition_penalty_ppm")
                .and_then(Value::as_u64)
                .unwrap_or(1_000_000) as f64
                / 1_000_000.0;
            for (field, served) in [("temperature", temperature), ("top_p", top_p), ("top_k", top_k as f64)] {
                if let Some(req_v) = request.get(field).and_then(Value::as_f64) {
                    if (req_v - served).abs() > 0.0 {
                        return Err(SamplingError::Conflict(format!(
                            "{field} {req_v} conflicts with the pinned decode policy (serves {served}); the receipted decode_policy_hash fixes it"
                        )));
                    }
                }
            }
            Ok(ResolvedSampling {
                temperature,
                top_p: Some(top_p),
                top_k: if top_k > 0 { Some(top_k) } else { None },
                repetition_penalty: rep,
            })
        }
    }
}
