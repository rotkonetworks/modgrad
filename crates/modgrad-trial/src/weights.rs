//! Weight attempts: content hash, reconstruction of a child model from a
//! parent and an artifact, dtype casting.
//!
//! Safetensors only; no pickle is ever read. Arithmetic is f32 with a fixed
//! summation order (no fused multiply-add), then cast to the parent's dtype
//! (round to nearest even), so every verifier gets the same bytes.
//!
//! # Artifact layout (one safetensors file)
//!
//! Tensors are addressed by the parent tensor's name `T`:
//!
//! - `lora`: `T.lora_A` `[r, in]`, `T.lora_B` `[out, r]`, `T.lora_alpha`
//!   one f32 element (shape `[]` or `[1]`). Child `W + (alpha/r) * B * A`.
//! - `sparse-diff`: `T.indices` (I64, flat, strictly increasing, in bounds)
//!   and `T.values` (float, same count); the file's safetensors metadata
//!   holds `sparse_op` = `add` or `replace` for the whole file.
//! - `dense-diff`: a tensor named `T` with the parent's full shape, added.
//!
//! Every artifact tensor must be consumed by exactly one rule; anything
//! else is an error. Parent tensors not addressed keep their bytes. Values
//! that are not finite, in the artifact or in a result, are rejected.

use crate::digest::{sha256_hex, to_hex};
use crate::record::WeightsAttempt;
use half::{bf16, f16};
use safetensors::{Dtype, SafeTensors};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fmt;

/// `(name, shape, dtype string, raw little-endian bytes)`.
pub type Tensor = (String, Vec<usize>, String, Vec<u8>);

const CONTENT_MAGIC: &[u8] = b"modgrad-content-v1\n";

/// Why a weight operation was rejected.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WeightsError {
    Io(String),
    Format(String),
    Shape(String),
    Index(String),
    Value(String),
    Dtype(String),
    Frozen(String),
    Hash(String),
}
impl fmt::Display for WeightsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (k, m) = match self {
            WeightsError::Io(m) => ("io", m),
            WeightsError::Format(m) => ("format", m),
            WeightsError::Shape(m) => ("shape", m),
            WeightsError::Index(m) => ("index", m),
            WeightsError::Value(m) => ("value", m),
            WeightsError::Dtype(m) => ("dtype", m),
            WeightsError::Frozen(m) => ("frozen", m),
            WeightsError::Hash(m) => ("hash", m),
        };
        write!(f, "weights {k}: {m}")
    }
}
impl std::error::Error for WeightsError {}

type R<T> = Result<T, WeightsError>;

// ---------- content hash ----------

/// `modgrad-content-v1` hash: SHA-256 over `modgrad-content-v1\n`, then for
/// each tensor in byte order of its name: u64-LE header length, the JSON
/// header `{"name":..,"shape":[..],"dtype":".."}` (no spaces), u64-LE data
/// length, the data. Input order does not matter; duplicate names are an
/// error. Returns 64 lower-case hex characters.
pub fn content_hash<'a, I>(tensors: I) -> R<String>
where
    I: IntoIterator<Item = (&'a str, &'a [usize], &'a str, &'a [u8])>,
{
    let mut v: Vec<_> = tensors.into_iter().collect();
    v.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
    if let Some(w) = v.windows(2).find(|w| w[0].0 == w[1].0) {
        return Err(WeightsError::Hash(format!("duplicate tensor name {:?}", w[0].0)));
    }
    let mut h = Sha256::new();
    h.update(CONTENT_MAGIC);
    for (name, shape, dtype, data) in v {
        let shape_s: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
        let header = format!(
            "{{\"name\":{},\"shape\":[{}],\"dtype\":{}}}",
            serde_json::to_string(name).expect("string"),
            shape_s.join(","),
            serde_json::to_string(dtype).expect("string"),
        );
        h.update((header.len() as u64).to_le_bytes());
        h.update(header.as_bytes());
        h.update((data.len() as u64).to_le_bytes());
        h.update(data);
    }
    Ok(to_hex(&h.finalize()))
}

/// [`content_hash`] over owned [`Tensor`]s.
pub fn content_hash_tensors(tensors: &[Tensor]) -> R<String> {
    content_hash(tensors.iter().map(|(n, s, d, b)| (n.as_str(), s.as_slice(), d.as_str(), b.as_slice())))
}

/// The fifth check flag: does the reconstructed child hash to the value the
/// attempt claims?
pub fn content_ok(reconstructed: &[Tensor], attempt: &WeightsAttempt) -> bool {
    content_hash_tensors(reconstructed).map(|h| h == attempt.content_hash).unwrap_or(false)
}

// ---------- dtype casting ----------

/// Decode little-endian `F32`, `BF16` or `F16` bytes to f32 (exact).
pub fn decode(dtype: &str, bytes: &[u8]) -> R<Vec<f32>> {
    let (w, f): (usize, fn(&[u8]) -> f32) = match dtype {
        "F32" => (4, |c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])),
        "BF16" => (2, |c| bf16::from_le_bytes([c[0], c[1]]).to_f32()),
        "F16" => (2, |c| f16::from_le_bytes([c[0], c[1]]).to_f32()),
        d => return Err(WeightsError::Dtype(format!("unsupported dtype {d}"))),
    };
    if bytes.len() % w != 0 {
        return Err(WeightsError::Shape(format!("{} bytes is not a multiple of {w}", bytes.len())));
    }
    Ok(bytes.chunks_exact(w).map(f).collect())
}

/// Encode f32 values as `F32`, `BF16` or `F16` (round to nearest even).
pub fn encode(dtype: &str, vals: &[f32]) -> R<Vec<u8>> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    match dtype {
        "F32" => vals.iter().for_each(|v| out.extend_from_slice(&v.to_le_bytes())),
        "BF16" => vals.iter().for_each(|v| out.extend_from_slice(&bf16::from_f32(*v).to_le_bytes())),
        "F16" => vals.iter().for_each(|v| out.extend_from_slice(&f16::from_f32(*v).to_le_bytes())),
        d => return Err(WeightsError::Dtype(format!("unsupported dtype {d}"))),
    }
    Ok(out)
}

// ---------- operations on f32 data ----------

/// How a sparse diff combines with the parent value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SparseOp {
    Add,
    Replace,
}

fn finite(what: &str, v: &[f32]) -> R<()> {
    if v.iter().all(|x| x.is_finite()) { Ok(()) } else { Err(WeightsError::Value(format!("{what} has a non-finite value"))) }
}

/// `w += (alpha / r) * (B * A)` with `w` `[out, in_]`, `a` `[r, in_]`, `b`
/// `[out, r]`, row-major. 1 <= r <= 256, alpha finite. Each delta element is
/// summed over k in increasing order in f32, scaled, then added.
pub fn apply_lora(
    w: &mut [f32],
    out: usize,
    in_: usize,
    a: &[f32],
    b: &[f32],
    r: usize,
    alpha: f32,
) -> R<()> {
    if !(1..=256).contains(&r) {
        return Err(WeightsError::Shape(format!("rank {r} outside 1..=256")));
    }
    if !alpha.is_finite() {
        return Err(WeightsError::Value("alpha must be finite".into()));
    }
    if out.checked_mul(in_) != Some(w.len()) || a.len() != r * in_ || b.len() != out * r {
        return Err(WeightsError::Shape("lora shapes do not match [out,in], [r,in], [out,r]".into()));
    }
    finite("lora A", a)?;
    finite("lora B", b)?;
    let scale = alpha / r as f32;
    for o in 0..out {
        for i in 0..in_ {
            let mut acc = 0.0f32;
            for k in 0..r {
                acc += b[o * r + k] * a[k * in_ + i];
            }
            w[o * in_ + i] += scale * acc;
        }
    }
    finite("result", w)
}

/// Sparse update at flat `indices` (strictly increasing, in bounds).
pub fn apply_sparse(w: &mut [f32], indices: &[i64], values: &[f32], op: SparseOp) -> R<()> {
    if indices.len() != values.len() {
        return Err(WeightsError::Shape("indices and values differ in length".into()));
    }
    let mut prev: i64 = -1;
    for &i in indices {
        if i < 0 || i as u64 >= w.len() as u64 {
            return Err(WeightsError::Index(format!("index {i} out of bounds for {} elements", w.len())));
        }
        if i <= prev {
            return Err(WeightsError::Index(format!("indices must be strictly increasing ({prev} then {i})")));
        }
        prev = i;
    }
    finite("sparse values", values)?;
    for (&i, &v) in indices.iter().zip(values) {
        let p = &mut w[i as usize];
        match op {
            SparseOp::Add => *p += v,
            SparseOp::Replace => *p = v,
        }
    }
    finite("result", w)
}

/// `w += delta` over the full shape.
pub fn apply_dense(w: &mut [f32], delta: &[f32]) -> R<()> {
    if w.len() != delta.len() {
        return Err(WeightsError::Shape("dense delta has a different element count".into()));
    }
    finite("dense delta", delta)?;
    w.iter_mut().zip(delta).for_each(|(p, d)| *p += d);
    finite("result", w)
}

/// Err if any target name starts with a frozen prefix.
pub fn frozen_check<'a>(targets: impl IntoIterator<Item = &'a str>, frozen: &[String]) -> R<()> {
    for t in targets {
        if let Some(p) = frozen.iter().find(|p| t.starts_with(p.as_str())) {
            return Err(WeightsError::Frozen(format!("{t} starts with frozen prefix {p:?}")));
        }
    }
    Ok(())
}

// ---------- reconstruction ----------

fn dtype_name(d: Dtype) -> String {
    format!("{d:?}")
}

fn load(bytes: &[u8]) -> R<BTreeMap<String, (Vec<usize>, String, Dtype, Vec<u8>)>> {
    let st = SafeTensors::deserialize(bytes).map_err(|e| WeightsError::Format(e.to_string()))?;
    let mut m = BTreeMap::new();
    for (name, v) in st.tensors() {
        m.insert(name, (v.shape().to_vec(), dtype_name(v.dtype()), v.dtype(), v.data().to_vec()));
    }
    Ok(m)
}

type Map = BTreeMap<String, (Vec<usize>, String, Dtype, Vec<u8>)>;

fn take<'a>(m: &'a Map, name: &str) -> R<&'a (Vec<usize>, String, Dtype, Vec<u8>)> {
    m.get(name).ok_or_else(|| WeightsError::Format(format!("artifact is missing tensor {name}")))
}

fn floats(t: &(Vec<usize>, String, Dtype, Vec<u8>)) -> R<Vec<f32>> {
    decode(&t.1, &t.3)
}

fn i64s(t: &(Vec<usize>, String, Dtype, Vec<u8>)) -> R<Vec<i64>> {
    if t.2 != Dtype::I64 || t.3.len() % 8 != 0 {
        return Err(WeightsError::Dtype("indices must be I64".into()));
    }
    Ok(t.3.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect())
}

/// Reconstruct the child from parent safetensors files (their tensors are
/// unioned; a name in two files is an error), one artifact, and the
/// attempt's `weights` record. Checks, in order: the artifact's name, size
/// and sha256 against `weights.artifacts`; the parent's content hash against
/// `weights.parent_content_hash`; the frozen prefixes; then applies the
/// format. The result is sorted by name; compare it with [`content_ok`].
/// (Takes the task's `frozen` list explicitly because the attempt record
/// does not carry it.)
pub fn reconstruct_bytes(
    parents: &[&[u8]],
    artifact_name: &str,
    artifact: &[u8],
    weights: &WeightsAttempt,
    frozen: &[String],
) -> R<Vec<Tensor>> {
    use crate::record::WeightFormat as F;
    let listed = weights
        .artifacts
        .iter()
        .find(|a| a.name == artifact_name)
        .ok_or_else(|| WeightsError::Hash(format!("artifact {artifact_name} is not listed")))?;
    if listed.size_bytes != artifact.len() as u64 || listed.sha256 != sha256_hex(artifact) {
        return Err(WeightsError::Hash(format!("artifact {artifact_name} size or sha256 differs")));
    }
    let mut parent: Map = BTreeMap::new();
    for p in parents {
        for (k, v) in load(p)? {
            if parent.insert(k.clone(), v).is_some() {
                return Err(WeightsError::Format(format!("parent tensor {k} appears twice")));
            }
        }
    }
    let ph = content_hash(parent.iter().map(|(n, t)| (n.as_str(), t.0.as_slice(), t.1.as_str(), t.3.as_slice())))?;
    if ph != weights.parent_content_hash {
        return Err(WeightsError::Hash("parent content hash differs from parent_content_hash".into()));
    }
    let art = load(artifact)?;
    // target name -> artifact tensor names it consumes
    let mut targets: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let suffixes: &[&str] = match weights.format {
        F::Lora => &[".lora_A", ".lora_B", ".lora_alpha"],
        F::SparseDiff => &[".indices", ".values"],
        F::DenseDiff => &[""],
    };
    for name in art.keys() {
        let hit = suffixes.iter().find_map(|s| name.strip_suffix(s).filter(|t| !t.is_empty() || s.is_empty()));
        match hit {
            Some(t) => targets.entry(t.to_string()).or_default().push(name.clone()),
            None => return Err(WeightsError::Format(format!("unexpected artifact tensor {name}"))),
        }
    }
    if targets.is_empty() {
        return Err(WeightsError::Format("artifact changes nothing".into()));
    }
    frozen_check(targets.keys().map(|s| s.as_str()), frozen)?;
    let op = if weights.format == F::SparseDiff {
        let md = SafeTensors::read_metadata(artifact).map_err(|e| WeightsError::Format(e.to_string()))?.1;
        match md.metadata().as_ref().and_then(|m| m.get("sparse_op")).map(|s| s.as_str()) {
            Some("add") => Some(SparseOp::Add),
            Some("replace") => Some(SparseOp::Replace),
            _ => return Err(WeightsError::Format("metadata sparse_op must be add or replace".into())),
        }
    } else {
        None
    };
    for (t, used) in &targets {
        if used.len() != suffixes.len() {
            return Err(WeightsError::Format(format!("artifact tensors for {t} are incomplete")));
        }
        let p = parent.get_mut(t).ok_or_else(|| WeightsError::Format(format!("parent has no tensor {t}")))?;
        let mut w = decode(&p.1, &p.3)?;
        match weights.format {
            F::Lora => {
                let (a, b, al) = (take(&art, &format!("{t}.lora_A"))?, take(&art, &format!("{t}.lora_B"))?, take(&art, &format!("{t}.lora_alpha"))?);
                if p.0.len() != 2 || a.0.len() != 2 || b.0.len() != 2 || a.0[1] != p.0[1] || b.0[0] != p.0[0] || a.0[0] != b.0[1] {
                    return Err(WeightsError::Shape(format!("lora shapes for {t} do not fit")));
                }
                let alpha = floats(al)?;
                if al.2 != Dtype::F32 || alpha.len() != 1 || al.0.len() > 1 {
                    return Err(WeightsError::Shape("lora_alpha must be one f32".into()));
                }
                apply_lora(&mut w, p.0[0], p.0[1], &floats(a)?, &floats(b)?, a.0[0], alpha[0])?;
            }
            F::SparseDiff => {
                let (i, v) = (take(&art, &format!("{t}.indices"))?, take(&art, &format!("{t}.values"))?);
                apply_sparse(&mut w, &i64s(i)?, &floats(v)?, op.expect("set"))?;
            }
            F::DenseDiff => {
                let d = take(&art, t)?;
                if d.0 != p.0 {
                    return Err(WeightsError::Shape(format!("dense delta for {t} has a different shape")));
                }
                apply_dense(&mut w, &floats(d)?)?;
            }
        }
        p.3 = encode(&p.1, &w)?;
        if !decode(&p.1, &p.3)?.iter().all(|x| x.is_finite()) {
            return Err(WeightsError::Value(format!("{t} overflows its dtype")));
        }
    }
    Ok(parent.into_iter().map(|(n, (s, d, _, b))| (n, s, d, b)).collect())
}

/// [`reconstruct_bytes`] reading files: `parent` is one `.safetensors` file
/// or a directory whose `*.safetensors` files (sorted by name) are the
/// parent; `artifact_file`'s file name must be listed in the manifest.
#[cfg(feature = "fs")]
pub fn reconstruct(
    parent: &std::path::Path,
    artifact_file: &std::path::Path,
    weights: &WeightsAttempt,
    frozen: &[String],
) -> R<Vec<Tensor>> {
    let io = |e: std::io::Error| WeightsError::Io(e.to_string());
    let mut files = Vec::new();
    if parent.is_dir() {
        for e in std::fs::read_dir(parent).map_err(io)? {
            let p = e.map_err(io)?.path();
            if p.is_file() && p.extension().is_some_and(|x| x == "safetensors") {
                files.push(p);
            }
        }
        files.sort();
    } else {
        files.push(parent.to_path_buf());
    }
    if files.is_empty() {
        return Err(WeightsError::Io("no .safetensors files in parent".into()));
    }
    let data: Vec<Vec<u8>> = files.iter().map(|f| std::fs::read(f).map_err(io)).collect::<R<_>>()?;
    let refs: Vec<&[u8]> = data.iter().map(|d| d.as_slice()).collect();
    let name = artifact_file
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| WeightsError::Io("artifact path has no file name".into()))?;
    let art = std::fs::read(artifact_file).map_err(io)?;
    reconstruct_bytes(&refs, name, &art, weights, frozen)
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::record::{Artifact, WeightFormat};

    fn le(v: &[f32]) -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() }

    #[test]
    fn hash_matches_spec_bytes() {
        let a = le(&[1.0, 2.0]);
        let mut h = Sha256::new();
        h.update(b"modgrad-content-v1\n");
        let hd = br#"{"name":"a","shape":[2],"dtype":"F32"}"#;
        h.update((hd.len() as u64).to_le_bytes());
        h.update(hd);
        h.update(8u64.to_le_bytes());
        h.update(&a);
        let want = to_hex(&h.finalize());
        assert_eq!(content_hash([("a", &[2usize][..], "F32", &a[..])]).unwrap(), want);
    }

    #[test]
    fn hash_order_independent_and_sensitive() {
        let a = le(&[1.0, 2.0]);
        let b = le(&[3.0]);
        let h1 = content_hash([("a", &[2usize][..], "F32", &a[..]), ("b", &[1][..], "F32", &b[..])]).unwrap();
        let h2 = content_hash([("b", &[1usize][..], "F32", &b[..]), ("a", &[2][..], "F32", &a[..])]).unwrap();
        assert_eq!(h1, h2);
        assert_eq!(h1.len(), 64);
        let mut a2 = a.clone();
        a2[0] ^= 1;
        assert_ne!(h1, content_hash([("a", &[2usize][..], "F32", &a2[..]), ("b", &[1][..], "F32", &b[..])]).unwrap());
        // name, shape, dtype each matter
        assert_ne!(h1, content_hash([("a2", &[2usize][..], "F32", &a[..]), ("b", &[1][..], "F32", &b[..])]).unwrap());
        assert_ne!(h1, content_hash([("a", &[1usize, 2][..], "F32", &a[..]), ("b", &[1][..], "F32", &b[..])]).unwrap());
        assert_ne!(h1, content_hash([("a", &[2usize][..], "BF16", &a[..]), ("b", &[1][..], "F32", &b[..])]).unwrap());
        // duplicate names rejected
        assert!(content_hash([("a", &[2usize][..], "F32", &a[..]), ("a", &[2][..], "F32", &a[..])]).is_err());
    }

    #[test]
    fn lora_hand_computed() {
        // W 2x2 zeros, r=1, A=[1,2], B=[3,4]^T, alpha=2 -> scale 2
        // BA = [[3,6],[4,8]] -> delta [[6,12],[8,16]]
        let mut w = vec![1.0f32, 1.0, 1.0, 1.0];
        apply_lora(&mut w, 2, 2, &[1.0, 2.0], &[3.0, 4.0], 1, 2.0).unwrap();
        assert_eq!(w, vec![7.0, 13.0, 9.0, 17.0]);
        // r=2, in=1, out=1: A=[[2],[3]], B=[[1,1]], alpha=1 -> scale .5, BA=5 -> +2.5
        let mut w = vec![0.0f32];
        apply_lora(&mut w, 1, 1, &[2.0, 3.0], &[1.0, 1.0], 2, 1.0).unwrap();
        assert_eq!(w, vec![2.5]);
    }

    #[test]
    fn lora_rejects() {
        let mut w = vec![0.0f32; 4];
        assert!(apply_lora(&mut w, 2, 2, &[], &[], 0, 1.0).is_err());
        assert!(apply_lora(&mut w, 2, 2, &[1.0, 2.0], &[3.0, 4.0], 1, f32::NAN).is_err());
        assert!(apply_lora(&mut w, 2, 2, &[1.0], &[3.0, 4.0], 1, 1.0).is_err());
        assert!(apply_lora(&mut w, 2, 3, &[1.0, 2.0, 3.0], &[3.0, 4.0], 1, 1.0).is_err());
        let big = vec![0.0f32; 257 * 2];
        let mut w1 = vec![0.0f32; 2];
        assert!(apply_lora(&mut w1, 1, 2, &big, &vec![0.0; 257], 257, 1.0).is_err());
    }

    #[test]
    fn sparse_cases() {
        let mut w = vec![1.0f32, 2.0, 3.0, 4.0];
        apply_sparse(&mut w, &[1, 3], &[10.0, 20.0], SparseOp::Add).unwrap();
        assert_eq!(w, vec![1.0, 12.0, 3.0, 24.0]);
        apply_sparse(&mut w, &[0, 3], &[9.0, 8.0], SparseOp::Replace).unwrap();
        assert_eq!(w, vec![9.0, 12.0, 3.0, 8.0]);
        let before = w.clone();
        assert!(apply_sparse(&mut w, &[2, 2], &[1.0, 1.0], SparseOp::Add).is_err());
        assert!(apply_sparse(&mut w, &[3, 1], &[1.0, 1.0], SparseOp::Add).is_err());
        assert!(apply_sparse(&mut w, &[4], &[1.0], SparseOp::Add).is_err());
        assert!(apply_sparse(&mut w, &[-1], &[1.0], SparseOp::Add).is_err());
        assert!(apply_sparse(&mut w, &[0], &[1.0, 2.0], SparseOp::Add).is_err());
        assert!(apply_sparse(&mut w, &[0], &[f32::NAN], SparseOp::Add).is_err());
        assert_eq!(w, before); // failed validations leave w untouched
        apply_sparse(&mut w, &[], &[], SparseOp::Add).unwrap();
    }

    #[test]
    fn dense_cases() {
        let mut w = vec![1.0f32, 2.0];
        apply_dense(&mut w, &[0.5, -2.0]).unwrap();
        assert_eq!(w, vec![1.5, 0.0]);
        assert!(apply_dense(&mut w, &[1.0]).is_err());
        assert!(apply_dense(&mut w, &[f32::INFINITY, 0.0]).is_err());
    }

    #[test]
    fn casts() {
        // exactly representable round trips
        for d in ["F32", "BF16", "F16"] {
            let v = [0.0f32, 1.0, -2.5, 0.15625];
            assert_eq!(decode(d, &encode(d, &v).unwrap()).unwrap(), v);
        }
        // bf16 round to nearest even: 1 + 2^-8 is a tie between 1.0 and 1+2^-7 -> even (1.0)
        let tie = 1.0f32 + 2f32.powi(-8);
        assert_eq!(decode("BF16", &encode("BF16", &[tie]).unwrap()).unwrap(), vec![1.0]);
        let tie2 = 1.0f32 + 3.0 * 2f32.powi(-8); // between 1+2^-7 and 1+2^-6 -> even is 1+2^-6
        assert_eq!(decode("BF16", &encode("BF16", &[tie2]).unwrap()).unwrap(), vec![1.0 + 2f32.powi(-6)]);
        assert_eq!(encode("BF16", &[1.0]).unwrap(), vec![0x80, 0x3f]);
        assert_eq!(encode("F16", &[1.0]).unwrap(), vec![0x00, 0x3c]);
        assert!(decode("F32", &[0, 0, 0]).is_err());
        assert!(decode("I8", &[0]).is_err());
    }

    #[test]
    fn frozen_prefix() {
        let fr = vec!["embed.".to_string()];
        assert!(frozen_check(["layer.0.w", "head"], &fr).is_ok());
        assert!(matches!(frozen_check(["layer.0.w", "embed.tok"], &fr), Err(WeightsError::Frozen(_))));
    }

    // ---- end to end through safetensors bytes ----

    fn st(tensors: &[(&str, Dtype, Vec<usize>, Vec<u8>)], meta: Option<(&str, &str)>) -> Vec<u8> {
        use safetensors::tensor::TensorView;
        let views: Vec<(String, TensorView)> = tensors
            .iter()
            .map(|(n, d, s, b)| (n.to_string(), TensorView::new(*d, s.clone(), b).unwrap()))
            .collect();
        let md = meta.map(|(k, v)| std::collections::HashMap::from([(k.to_string(), v.to_string())]));
        safetensors::tensor::serialize(views, &md).unwrap()
    }

    struct Fx {
        parent: Vec<u8>,
        ph: String,
    }
    fn fixture() -> Fx {
        let parent = st(
            &[
                ("w", Dtype::F32, vec![2, 2], le(&[1.0, 1.0, 1.0, 1.0])),
                ("embed.t", Dtype::F32, vec![2], le(&[5.0, 6.0])),
            ],
            None,
        );
        let ph = content_hash([
            ("w", &[2usize, 2][..], "F32", &le(&[1.0, 1.0, 1.0, 1.0])[..]),
            ("embed.t", &[2][..], "F32", &le(&[5.0, 6.0])[..]),
        ])
        .unwrap();
        Fx { parent, ph }
    }
    fn manifest(f: &Fx, format: WeightFormat, art: &[u8]) -> WeightsAttempt {
        WeightsAttempt {
            format,
            parent_content_hash: f.ph.clone(),
            content_hash: "0".repeat(64),
            artifacts: vec![Artifact { name: "weights.safetensors".into(), sha256: sha256_hex(art), size_bytes: art.len() as u64 }],
        }
    }
    fn f32_of(t: &Tensor) -> Vec<f32> { decode(&t.2, &t.3).unwrap() }

    #[test]
    fn reconstruct_lora_and_content_ok() {
        let f = fixture();
        let art = st(
            &[
                ("w.lora_A", Dtype::F32, vec![1, 2], le(&[1.0, 2.0])),
                ("w.lora_B", Dtype::F32, vec![2, 1], le(&[3.0, 4.0])),
                ("w.lora_alpha", Dtype::F32, vec![1], le(&[2.0])),
            ],
            None,
        );
        let mut m = manifest(&f, WeightFormat::Lora, &art);
        let out = reconstruct_bytes(&[&f.parent], "weights.safetensors", &art, &m, &["embed.".into()]).unwrap();
        assert_eq!(out.len(), 2);
        let w = out.iter().find(|t| t.0 == "w").unwrap();
        assert_eq!(f32_of(w), vec![7.0, 13.0, 9.0, 17.0]);
        let e = out.iter().find(|t| t.0 == "embed.t").unwrap();
        assert_eq!(f32_of(e), vec![5.0, 6.0]);
        assert!(!content_ok(&out, &m));
        m.content_hash = content_hash_tensors(&out).unwrap();
        assert!(content_ok(&out, &m));
    }

    #[test]
    fn reconstruct_sparse_dense_and_rejections() {
        let f = fixture();
        let idx: Vec<u8> = [0i64, 3].iter().flat_map(|x| x.to_le_bytes()).collect();
        let art = st(
            &[("w.indices", Dtype::I64, vec![2], idx.clone()), ("w.values", Dtype::F32, vec![2], le(&[9.0, 8.0]))],
            Some(("sparse_op", "replace")),
        );
        let m = manifest(&f, WeightFormat::SparseDiff, &art);
        let out = reconstruct_bytes(&[&f.parent], "weights.safetensors", &art, &m, &[]).unwrap();
        assert_eq!(f32_of(out.iter().find(|t| t.0 == "w").unwrap()), vec![9.0, 1.0, 1.0, 8.0]);
        // missing sparse_op
        let art2 = st(&[("w.indices", Dtype::I64, vec![2], idx), ("w.values", Dtype::F32, vec![2], le(&[9.0, 8.0]))], None);
        let m2 = manifest(&f, WeightFormat::SparseDiff, &art2);
        assert!(reconstruct_bytes(&[&f.parent], "weights.safetensors", &art2, &m2, &[]).is_err());
        // dense
        let art3 = st(&[("w", Dtype::F32, vec![2, 2], le(&[1.0, 0.0, 0.0, -1.0]))], None);
        let m3 = manifest(&f, WeightFormat::DenseDiff, &art3);
        let out = reconstruct_bytes(&[&f.parent], "weights.safetensors", &art3, &m3, &[]).unwrap();
        assert_eq!(f32_of(out.iter().find(|t| t.0 == "w").unwrap()), vec![2.0, 1.0, 1.0, 0.0]);
        // frozen target
        let art4 = st(&[("embed.t", Dtype::F32, vec![2], le(&[1.0, 1.0]))], None);
        let m4 = manifest(&f, WeightFormat::DenseDiff, &art4);
        assert!(matches!(
            reconstruct_bytes(&[&f.parent], "weights.safetensors", &art4, &m4, &["embed.".into()]),
            Err(WeightsError::Frozen(_))
        ));
        // wrong artifact hash, wrong parent hash, unknown name, unknown target
        let mut bad = m3.clone();
        bad.artifacts[0].sha256 = "1".repeat(64);
        assert!(reconstruct_bytes(&[&f.parent], "weights.safetensors", &art3, &bad, &[]).is_err());
        let mut bad = m3.clone();
        bad.parent_content_hash = "1".repeat(64);
        assert!(matches!(reconstruct_bytes(&[&f.parent], "weights.safetensors", &art3, &bad, &[]), Err(WeightsError::Hash(_))));
        assert!(reconstruct_bytes(&[&f.parent], "other.safetensors", &art3, &m3, &[]).is_err());
        let art5 = st(&[("nope", Dtype::F32, vec![1], le(&[1.0]))], None);
        let m5 = manifest(&f, WeightFormat::DenseDiff, &art5);
        assert!(reconstruct_bytes(&[&f.parent], "weights.safetensors", &art5, &m5, &[]).is_err());
    }

    #[test]
    fn reconstruct_casts_to_parent_dtype() {
        let pw = encode("BF16", &[1.0, 1.0]).unwrap();
        let parent = st(&[("w", Dtype::BF16, vec![2], pw.clone())], None);
        let ph = content_hash([("w", &[2usize][..], "BF16", &pw[..])]).unwrap();
        let art = st(&[("w", Dtype::F32, vec![2], le(&[0.001, 1.0]))], None);
        let m = WeightsAttempt {
            format: WeightFormat::DenseDiff,
            parent_content_hash: ph,
            content_hash: "0".repeat(64),
            artifacts: vec![Artifact { name: "a".into(), sha256: sha256_hex(&art), size_bytes: art.len() as u64 }],
        };
        let out = reconstruct_bytes(&[&parent], "a", &art, &m, &[]).unwrap();
        assert_eq!(out[0].2, "BF16");
        // 1.001 rounds to 1.0 in bf16; 2.0 is exact
        assert_eq!(decode("BF16", &out[0].3).unwrap(), vec![1.0, 2.0]);
    }

    #[cfg(feature = "fs")]
    #[test]
    fn reconstruct_from_files() {
        let f = fixture();
        let art = st(&[("w", Dtype::F32, vec![2, 2], le(&[1.0, 0.0, 0.0, -1.0]))], None);
        let m = manifest(&f, WeightFormat::DenseDiff, &art);
        let dir = std::env::temp_dir().join(format!("modgrad-trial-w-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("p.safetensors"), &f.parent).unwrap();
        let ad = dir.join("art");
        std::fs::create_dir_all(&ad).unwrap();
        std::fs::write(ad.join("weights.safetensors"), &art).unwrap();
        let a = reconstruct(&dir, &ad.join("weights.safetensors"), &m, &[]).unwrap();
        let b = reconstruct(&dir.join("p.safetensors"), &ad.join("weights.safetensors"), &m, &[]).unwrap();
        assert_eq!(a, b);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
