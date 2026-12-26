//! Exact Penumbra-2 `GF(2^32)` ZODA Data Availability + 1-Layer SwiGLU MLP Quality Auditor.
//!
//! Wire-compatible with `/home/alice/rotko/penumbra/crates/pq/consensus-simplex/src/zoda.rs`:
//! - Systematic MDS Reed-Solomon over `ligerito_binary_fields::BinaryElem32` (eval points `0..n`).
//! - BLAKE3 sponge Merkle commitments using domains `penumbra2-zoda-{shard,node,empty}`.
//! - Audits **token-independent SwiGLU MLP blocks** (`H_post_attn -> H_mlp_out`), requiring
//!   **zero KV cache** so an 8 GB consumer GPU can spot-check any single layer of a 70B+ model.

use std::collections::BTreeSet;

use ligerito_binary_fields::{BinaryElem32, BinaryFieldElement};
use serde::{Deserialize, Serialize};

use crate::crypto::{penumbra_blake3_hash, Hash32, SplitMix64};

const TRACE_MAGIC: &[u8; 8] = b"MZODA1\0\0";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ZodaConfig {
    pub k: usize,
    pub n: usize,
}

impl ZodaConfig {
    /// Default 7-validator configuration (`f = 2`): any 3 of 7 shards reconstruct.
    pub const fn validators_7() -> Self {
        Self { k: 3, n: 7 }
    }

    /// 11-validator configuration (`f = 3`): any 4 of 11 shards reconstruct.
    pub const fn validators_11() -> Self {
        Self { k: 4, n: 11 }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.k == 0 || self.k > self.n || self.n > u32::MAX as usize {
            return Err(format!("invalid ZODA params k={}, n={}", self.k, self.n));
        }
        Ok(())
    }
}

/// One ZODA DA shard + Merkle inclusion proof against `zoda_root`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ZodaShard {
    pub index: usize,
    pub original_len: usize,
    pub k: usize,
    pub n: usize,
    pub words: Vec<u32>,
    pub merkle_proof: Vec<(Hash32, bool)>,
}

/// Complete ZODA-encoded DA block.
#[derive(Clone, Debug)]
pub struct ZodaEncodedBlock {
    pub config: ZodaConfig,
    pub original_len: usize,
    pub zoda_root: Hash32,
    pub shards: Vec<ZodaShard>,
}

#[inline]
fn eval_point(idx: usize) -> BinaryElem32 {
    BinaryElem32::from(idx as u32)
}

fn lagrange_weights(xs: &[BinaryElem32], x: BinaryElem32) -> Vec<BinaryElem32> {
    let k = xs.len();
    let mut weights = Vec::with_capacity(k);
    for j in 0..k {
        let mut num = BinaryElem32::one();
        let mut den = BinaryElem32::one();
        for m in 0..k {
            if m != j {
                num = num.mul(&x.add(&xs[m]));
                den = den.mul(&xs[j].add(&xs[m]));
            }
        }
        weights.push(num.mul(&den.inv()));
    }
    weights
}

fn shard_leaf_hash(index: usize, original_len: usize, k: usize, n: usize, words: &[u32]) -> Hash32 {
    let mut buf = Vec::with_capacity(32 + words.len() * 4);
    buf.extend_from_slice(&(index as u64).to_le_bytes());
    buf.extend_from_slice(&(original_len as u64).to_le_bytes());
    buf.extend_from_slice(&(k as u64).to_le_bytes());
    buf.extend_from_slice(&(n as u64).to_le_bytes());
    for &w in words {
        buf.extend_from_slice(&w.to_le_bytes());
    }
    penumbra_blake3_hash(b"penumbra2-zoda-shard", &buf)
}

fn hash_node(left: &Hash32, right: &Hash32) -> Hash32 {
    let mut buf = [0u8; 64];
    buf[..32].copy_from_slice(left);
    buf[32..].copy_from_slice(right);
    penumbra_blake3_hash(b"penumbra2-zoda-node", &buf)
}

fn build_shard_merkle(leaves: &[Hash32]) -> (Hash32, Vec<Vec<(Hash32, bool)>>) {
    let n = leaves.len();
    let padded = n.next_power_of_two();
    let mut layers: Vec<Vec<Hash32>> = Vec::new();
    let mut base = leaves.to_vec();
    let empty = penumbra_blake3_hash(b"penumbra2-zoda-empty", &[]);
    base.resize(padded, empty);
    layers.push(base);

    while layers.last().unwrap().len() > 1 {
        let prev = layers.last().unwrap();
        let mut next = Vec::with_capacity(prev.len() / 2);
        for pair in prev.chunks_exact(2) {
            next.push(hash_node(&pair[0], &pair[1]));
        }
        layers.push(next);
    }

    let root = layers.last().unwrap()[0];
    let mut proofs = Vec::with_capacity(n);
    for i in 0..n {
        let mut proof = Vec::with_capacity(layers.len() - 1);
        let mut idx = i;
        for layer in &layers[..layers.len() - 1] {
            let sib_is_right = idx & 1 == 0;
            let sib = layer[idx ^ 1];
            proof.push((sib, sib_is_right));
            idx >>= 1;
        }
        proofs.push(proof);
    }
    (root, proofs)
}

/// Systematic MDS Reed-Solomon encode `payload` into `n` ZODA shards over `GF(2^32)`.
pub fn encode_block_da(payload: &[u8], cfg: ZodaConfig) -> Result<ZodaEncodedBlock, String> {
    cfg.validate()?;
    let original_len = payload.len();
    let total_words = original_len.div_ceil(4).max(cfg.k);
    let shard_words = total_words.div_ceil(cfg.k);

    let mut data_rows: Vec<Vec<BinaryElem32>> =
        vec![vec![BinaryElem32::zero(); shard_words]; cfg.k];
    for w_idx in 0..total_words {
        let off = w_idx * 4;
        let mut b = [0u8; 4];
        for j in 0..4 {
            if off + j < original_len {
                b[j] = payload[off + j];
            }
        }
        let row = w_idx / shard_words;
        let col = w_idx % shard_words;
        data_rows[row][col] = BinaryElem32::from(u32::from_le_bytes(b));
    }

    let sys_points: Vec<BinaryElem32> = (0..cfg.k).map(eval_point).collect();
    let mut raw_shards: Vec<Vec<u32>> = Vec::with_capacity(cfg.n);
    for row in &data_rows {
        raw_shards.push(row.iter().map(|e| e.poly().value()).collect());
    }
    for i in cfg.k..cfg.n {
        let w = lagrange_weights(&sys_points, eval_point(i));
        let mut parity = vec![0u32; shard_words];
        for col in 0..shard_words {
            let mut acc = BinaryElem32::zero();
            for j in 0..cfg.k {
                acc = acc.add(&w[j].mul(&data_rows[j][col]));
            }
            parity[col] = acc.poly().value();
        }
        raw_shards.push(parity);
    }

    let leaves: Vec<Hash32> = raw_shards
        .iter()
        .enumerate()
        .map(|(i, words)| shard_leaf_hash(i, original_len, cfg.k, cfg.n, words))
        .collect();
    let (zoda_root, proofs) = build_shard_merkle(&leaves);

    let shards = raw_shards
        .into_iter()
        .zip(proofs)
        .enumerate()
        .map(|(index, (words, merkle_proof))| ZodaShard {
            index,
            original_len,
            k: cfg.k,
            n: cfg.n,
            words,
            merkle_proof,
        })
        .collect();

    Ok(ZodaEncodedBlock {
        config: cfg,
        original_len,
        zoda_root,
        shards,
    })
}

/// Verify a single shard's Merkle inclusion proof against `zoda_root`.
pub fn verify_shard(zoda_root: &Hash32, shard: &ZodaShard) -> bool {
    if shard.k == 0 || shard.k > shard.n || shard.index >= shard.n {
        return false;
    }
    let expected_depth = shard.n.next_power_of_two().trailing_zeros() as usize;
    if shard.merkle_proof.len() != expected_depth {
        return false;
    }
    let mut cur = shard_leaf_hash(
        shard.index,
        shard.original_len,
        shard.k,
        shard.n,
        &shard.words,
    );
    let mut idx = shard.index;
    for &(ref sib, sib_is_right) in &shard.merkle_proof {
        if sib_is_right != (idx & 1 == 0) {
            return false;
        }
        cur = if sib_is_right {
            hash_node(&cur, sib)
        } else {
            hash_node(sib, &cur)
        };
        idx >>= 1;
    }
    cur == *zoda_root
}

/// Verify at least `k` distinct shards against `zoda_root`, Lagrange-reconstruct the payload
/// over `GF(2^32)`, and confirm the re-encoded root equals `zoda_root`.
pub fn reconstruct_block_da(zoda_root: &Hash32, shards: &[ZodaShard]) -> Result<Vec<u8>, String> {
    if shards.is_empty() {
        return Err("no shards provided".into());
    }
    let mut seen = BTreeSet::new();
    let mut valid: Vec<&ZodaShard> = Vec::new();
    let ref_k = shards[0].k;
    let ref_n = shards[0].n;
    let ref_orig = shards[0].original_len;
    let ref_words = shards[0].words.len();

    for s in shards {
        if s.k != ref_k || s.n != ref_n || s.original_len != ref_orig || s.words.len() != ref_words {
            continue;
        }
        if !seen.insert(s.index) {
            continue;
        }
        if !verify_shard(zoda_root, s) {
            continue;
        }
        valid.push(s);
        if valid.len() == ref_k {
            break;
        }
    }
    if valid.len() < ref_k {
        return Err(format!(
            "insufficient valid ZODA shards: need {ref_k}, got {}",
            valid.len()
        ));
    }

    let xs: Vec<BinaryElem32> = valid.iter().map(|s| eval_point(s.index)).collect();
    let mut out_bytes = Vec::with_capacity(ref_k * ref_words * 4);
    for row in 0..ref_k {
        let w = lagrange_weights(&xs, eval_point(row));
        for col in 0..ref_words {
            let mut acc = BinaryElem32::zero();
            for j in 0..ref_k {
                let elem = BinaryElem32::from(valid[j].words[col]);
                acc = acc.add(&w[j].mul(&elem));
            }
            out_bytes.extend_from_slice(&acc.poly().value().to_le_bytes());
        }
    }
    out_bytes.truncate(ref_orig);

    // Cross-verify reconstructed payload produces the exact committed zoda_root.
    let check = encode_block_da(&out_bytes, ZodaConfig { k: ref_k, n: ref_n })?;
    if check.zoda_root != *zoda_root {
        return Err("reconstructed payload failed zoda_root integrity check".into());
    }
    Ok(out_bytes)
}

// ============================================================================
// BF16 / FP8-E4M3 / Q4_0 Quantization Tiers & 1-Layer SwiGLU MLP Drift Auditor
// ============================================================================

/// Declared serving precision tier with objective per-layer relative L2 drift tolerance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PrecisionTier {
    Bf16,
    Fp8,
    Q4,
}

impl PrecisionTier {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "bf16" => Ok(Self::Bf16),
            "fp8" | "fp8-e4m3" => Ok(Self::Fp8),
            "q4" | "int4" | "q4_0" => Ok(Self::Q4),
            other => Err(format!("unknown precision tier `{other}` (expected bf16, fp8, or q4)")),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Fp8 => "fp8",
            Self::Q4 => "q4",
        }
    }

    /// Quality rank (higher can serve lower-tier requests if cheaper, never the reverse).
    pub fn rank(&self) -> u8 {
        match self {
            Self::Bf16 => 3,
            Self::Fp8 => 2,
            Self::Q4 => 1,
        }
    }

    /// Maximum allowable relative L2 drift `||y_claimed - y_bf16||_2 / ||y_bf16||_2`.
    pub fn max_drift_eps(&self) -> f32 {
        match self {
            Self::Bf16 => 0.015,
            Self::Fp8 => 0.090,
            Self::Q4 => 0.250,
        }
    }
}

/// Exact IEEE-754 BF16 round-to-nearest-even conversion.
#[inline]
pub fn f32_to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounding = 0x7FFF + lsb;
    (bits.wrapping_add(rounding) >> 16) as u16
}

#[inline]
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Single token-independent SwiGLU MLP boundary activation pair (needs ZERO KV cache).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MlpTraceEntry {
    pub layer_idx: u32,
    pub token_pos: u32,
    pub input_bf16: Vec<u16>,
    pub output_bf16: Vec<u16>,
}

/// Batch of MLP boundary activations committed under one ZODA `GF(2^32)` root.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MlpTraceBatch {
    pub model_id: Hash32,
    pub session_id: Hash32,
    pub entries: Vec<MlpTraceEntry>,
}

impl MlpTraceBatch {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(TRACE_MAGIC);
        out.extend_from_slice(&self.model_id);
        out.extend_from_slice(&self.session_id);
        out.extend_from_slice(&(self.entries.len() as u32).to_le_bytes());
        for e in &self.entries {
            out.extend_from_slice(&e.layer_idx.to_le_bytes());
            out.extend_from_slice(&e.token_pos.to_le_bytes());
            out.extend_from_slice(&(e.input_bf16.len() as u32).to_le_bytes());
            out.extend_from_slice(&(e.output_bf16.len() as u32).to_le_bytes());
            for &v in &e.input_bf16 {
                out.extend_from_slice(&v.to_le_bytes());
            }
            for &v in &e.output_bf16 {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 8 + 32 + 32 + 4 || &bytes[..8] != TRACE_MAGIC {
            return Err("invalid MlpTraceBatch magic/header".into());
        }
        let mut model_id = [0u8; 32];
        let mut session_id = [0u8; 32];
        model_id.copy_from_slice(&bytes[8..40]);
        session_id.copy_from_slice(&bytes[40..72]);
        let count = u32::from_le_bytes(bytes[72..76].try_into().unwrap()) as usize;
        let mut off = 76;
        let mut entries = Vec::with_capacity(count);
        for _ in 0..count {
            if off + 16 > bytes.len() {
                return Err("truncated MlpTraceEntry header".into());
            }
            let layer_idx = u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
            let token_pos = u32::from_le_bytes(bytes[off + 4..off + 8].try_into().unwrap());
            let in_len = u32::from_le_bytes(bytes[off + 8..off + 12].try_into().unwrap()) as usize;
            let out_len = u32::from_le_bytes(bytes[off + 12..off + 16].try_into().unwrap()) as usize;
            off += 16;
            let byte_need = (in_len + out_len) * 2;
            if off + byte_need > bytes.len() {
                return Err("truncated MlpTraceEntry payload".into());
            }
            let mut input_bf16 = Vec::with_capacity(in_len);
            for _ in 0..in_len {
                input_bf16.push(u16::from_le_bytes(bytes[off..off + 2].try_into().unwrap()));
                off += 2;
            }
            let mut output_bf16 = Vec::with_capacity(out_len);
            for _ in 0..out_len {
                output_bf16.push(u16::from_le_bytes(bytes[off..off + 2].try_into().unwrap()));
                off += 2;
            }
            entries.push(MlpTraceEntry {
                layer_idx,
                token_pos,
                input_bf16,
                output_bf16,
            });
        }
        Ok(Self {
            model_id,
            session_id,
            entries,
        })
    }

    pub fn commit_zoda(&self, cfg: ZodaConfig) -> Result<ZodaEncodedBlock, String> {
        let bytes = self.to_bytes();
        encode_block_da(&bytes, cfg)
    }
}

/// Weights for one transformer SwiGLU MLP block (`RMSNorm -> gate/up -> SiLU*up -> down`).
#[derive(Clone, Debug)]
pub struct SwiGluLayerWeights {
    pub hidden: usize,
    pub intermediate: usize,
    pub rms_weight: Vec<f32>,
    pub w_gate: Vec<f32>, // [intermediate, hidden]
    pub w_up: Vec<f32>,   // [intermediate, hidden]
    pub w_down: Vec<f32>, // [hidden, intermediate]
    pub rms_eps: f32,
}

fn quantize_fp8_e4m3_val(v: f32, scale: f32) -> f32 {
    if scale == 0.0 || v == 0.0 {
        return 0.0;
    }
    let s = (v / scale).clamp(-448.0, 448.0);
    let sign = if s < 0.0 { -1.0 } else { 1.0 };
    let a = s.abs();
    // E4M3FN has 3 mantissa bits (8 steps per octave) and bias 7 (min normal 2^-6 = 0.015625).
    if a < 0.015625 {
        let step = 0.015625 / 8.0; // subnormal step 2^-9
        return sign * (a / step).round() * step * scale;
    }
    let exp = a.log2().floor();
    let base = exp.exp2();
    let mant = ((a / base - 1.0) * 8.0).round() / 8.0;
    sign * base * (1.0 + mant) * scale
}

fn quantize_row_fp8_e4m3(row: &[f32]) -> Vec<f32> {
    let max_abs = row.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    let scale = if max_abs == 0.0 { 1.0 } else { max_abs / 448.0 };
    row.iter().map(|&v| quantize_fp8_e4m3_val(v, scale)).collect()
}

fn quantize_row_q4_0(row: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; row.len()];
    for (g_idx, chunk) in row.chunks(32).enumerate() {
        let max_abs = chunk.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let scale = if max_abs == 0.0 { 1.0 } else { max_abs / 7.0 };
        let base = g_idx * 32;
        for (i, &v) in chunk.iter().enumerate() {
            let q = (v / scale).round().clamp(-7.0, 7.0);
            out[base + i] = q * scale;
        }
    }
    out
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

impl SwiGluLayerWeights {
    /// Generate deterministic Xavier-scaled SwiGLU weights matching Qwen-style variance.
    pub fn deterministic(seed: u64, hidden: usize, intermediate: usize) -> Self {
        let mut rng = SplitMix64(seed);
        let rms_weight = (0..hidden)
            .map(|_| 1.0 + 0.1 * rng.next_f32_signed())
            .collect();
        let s_gu = (1.0 / (hidden as f32).sqrt()) * 1.4;
        let s_dn = (1.0 / (intermediate as f32).sqrt()) * 1.4;
        let w_gate = (0..intermediate * hidden)
            .map(|_| rng.next_f32_signed() * s_gu)
            .collect();
        let w_up = (0..intermediate * hidden)
            .map(|_| rng.next_f32_signed() * s_gu)
            .collect();
        let w_down = (0..hidden * intermediate)
            .map(|_| rng.next_f32_signed() * s_dn)
            .collect();
        Self {
            hidden,
            intermediate,
            rms_weight,
            w_gate,
            w_up,
            w_down,
            rms_eps: 1e-6,
        }
    }

    fn rms_norm(&self, x: &[f32]) -> Vec<f32> {
        let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len().max(1) as f32;
        let inv = 1.0 / (ms + self.rms_eps).sqrt();
        x.iter()
            .zip(&self.rms_weight)
            .map(|(&v, &w)| v * inv * w)
            .collect()
    }

    fn forward_with_mode(&self, x_bf16: &[u16], tier: PrecisionTier) -> Vec<u16> {
        let x: Vec<f32> = x_bf16.iter().map(|&b| bf16_to_f32(b)).collect();
        let xn = self.rms_norm(&x);
        let x_use: Vec<f32> = match tier {
            PrecisionTier::Bf16 => xn.iter().map(|&v| bf16_to_f32(f32_to_bf16(v))).collect(),
            PrecisionTier::Fp8 => quantize_row_fp8_e4m3(&xn),
            PrecisionTier::Q4 => quantize_row_q4_0(&xn),
        };

        let mut mid = vec![0.0f32; self.intermediate];
        for r in 0..self.intermediate {
            let row_g = &self.w_gate[r * self.hidden..(r + 1) * self.hidden];
            let row_u = &self.w_up[r * self.hidden..(r + 1) * self.hidden];
            let (mut dg, mut du) = (0.0f32, 0.0f32);
            match tier {
                PrecisionTier::Bf16 => {
                    for c in 0..self.hidden {
                        let wg = bf16_to_f32(f32_to_bf16(row_g[c]));
                        let wu = bf16_to_f32(f32_to_bf16(row_u[c]));
                        dg += wg * x_use[c];
                        du += wu * x_use[c];
                    }
                }
                PrecisionTier::Fp8 => {
                    let qg = quantize_row_fp8_e4m3(row_g);
                    let qu = quantize_row_fp8_e4m3(row_u);
                    for c in 0..self.hidden {
                        dg += qg[c] * x_use[c];
                        du += qu[c] * x_use[c];
                    }
                }
                PrecisionTier::Q4 => {
                    let qg = quantize_row_q4_0(row_g);
                    let qu = quantize_row_q4_0(row_u);
                    for c in 0..self.hidden {
                        dg += qg[c] * x_use[c];
                        du += qu[c] * x_use[c];
                    }
                }
            }
            mid[r] = silu(dg) * du;
        }

        let mid_use: Vec<f32> = match tier {
            PrecisionTier::Bf16 => mid.iter().map(|&v| bf16_to_f32(f32_to_bf16(v))).collect(),
            PrecisionTier::Fp8 => quantize_row_fp8_e4m3(&mid),
            PrecisionTier::Q4 => quantize_row_q4_0(&mid),
        };

        let mut out = vec![0u16; self.hidden];
        for r in 0..self.hidden {
            let row_d = &self.w_down[r * self.intermediate..(r + 1) * self.intermediate];
            let mut acc = 0.0f32;
            match tier {
                PrecisionTier::Bf16 => {
                    for c in 0..self.intermediate {
                        let wd = bf16_to_f32(f32_to_bf16(row_d[c]));
                        acc += wd * mid_use[c];
                    }
                }
                PrecisionTier::Fp8 => {
                    let qd = quantize_row_fp8_e4m3(row_d);
                    for c in 0..self.intermediate {
                        acc += qd[c] * mid_use[c];
                    }
                }
                PrecisionTier::Q4 => {
                    let qd = quantize_row_q4_0(row_d);
                    for c in 0..self.intermediate {
                        acc += qd[c] * mid_use[c];
                    }
                }
            }
            out[r] = f32_to_bf16(acc);
        }
        out
    }

    pub fn forward_bf16(&self, x_bf16: &[u16]) -> Vec<u16> {
        self.forward_with_mode(x_bf16, PrecisionTier::Bf16)
    }

    pub fn forward_fp8_e4m3(&self, x_bf16: &[u16]) -> Vec<u16> {
        self.forward_with_mode(x_bf16, PrecisionTier::Fp8)
    }

    pub fn forward_q4_0(&self, x_bf16: &[u16]) -> Vec<u16> {
        self.forward_with_mode(x_bf16, PrecisionTier::Q4)
    }

    pub fn forward_tier(&self, x_bf16: &[u16], tier: PrecisionTier) -> Vec<u16> {
        self.forward_with_mode(x_bf16, tier)
    }
}

/// Output of a ZODA 1-layer SwiGLU MLP spot-check audit.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ZodaAuditReport {
    pub zoda_root: Hash32,
    pub batch_session_id: Hash32,
    pub shards_verified: usize,
    pub sampled_layer: u32,
    pub sampled_token: u32,
    pub declared_tier: PrecisionTier,
    pub rel_l2_drift: f32,
    pub max_abs_err: f32,
    pub max_allowed_eps: f32,
    pub passed: bool,
}

/// Verify sampled ZODA shards, reconstruct the committed `MlpTraceBatch`, deterministically
/// pick one challenged `(layer, token)` entry from `sample_seed`, re-run ONLY that single
/// layer's SwiGLU MLP in exact BF16, and check relative L2 drift against `declared_tier`.
pub fn audit_zoda_mlp_trace(
    zoda_root: &Hash32,
    sampled_shards: &[ZodaShard],
    layers: &[SwiGluLayerWeights],
    declared_tier: PrecisionTier,
    sample_seed: &Hash32,
) -> Result<ZodaAuditReport, String> {
    let raw = reconstruct_block_da(zoda_root, sampled_shards)?;
    let batch = MlpTraceBatch::from_bytes(&raw)?;
    if batch.entries.is_empty() {
        return Err("empty MlpTraceBatch".into());
    }

    // Fiat-Shamir deterministic challenge index from (zoda_root, sample_seed).
    let mut challenge_in = [0u8; 64];
    challenge_in[..32].copy_from_slice(zoda_root);
    challenge_in[32..].copy_from_slice(sample_seed);
    let ch = penumbra_blake3_hash(b"penumbra2-zoda-audit-challenge", &challenge_in);
    let idx = u64::from_le_bytes(ch[..8].try_into().unwrap()) as usize % batch.entries.len();
    let entry = &batch.entries[idx];

    let lw = layers
        .get(entry.layer_idx as usize)
        .ok_or_else(|| format!("missing weights for challenged layer {}", entry.layer_idx))?;
    if entry.input_bf16.len() != lw.hidden || entry.output_bf16.len() != lw.hidden {
        return Err("trace activation width does not match layer hidden size".into());
    }

    // Single-layer exact BF16 spot check (zero KV cache!).
    let y_ref_bf16 = lw.forward_bf16(&entry.input_bf16);
    let mut diff_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    let mut max_abs = 0.0f32;
    for (&yc_b, &yr_b) in entry.output_bf16.iter().zip(&y_ref_bf16) {
        let yc = bf16_to_f32(yc_b);
        let yr = bf16_to_f32(yr_b);
        let d = yc - yr;
        diff_sq += (d as f64) * (d as f64);
        ref_sq += (yr as f64) * (yr as f64);
        let ad = d.abs();
        if ad > max_abs {
            max_abs = ad;
        }
    }
    let rel_l2 = if ref_sq > 0.0 {
        (diff_sq.sqrt() / ref_sq.sqrt()) as f32
    } else {
        diff_sq.sqrt() as f32
    };
    let eps = declared_tier.max_drift_eps();
    Ok(ZodaAuditReport {
        zoda_root: *zoda_root,
        batch_session_id: batch.session_id,
        shards_verified: sampled_shards.len().min(sampled_shards[0].k),
        sampled_layer: entry.layer_idx,
        sampled_token: entry.token_pos,
        declared_tier,
        rel_l2_drift: rel_l2,
        max_abs_err: max_abs,
        max_allowed_eps: eps,
        passed: rel_l2 <= eps,
    })
}

/// Produce a deterministic synthetic `MlpTraceBatch` across `layers` for a given `actual_tier`.
pub fn generate_mlp_trace(
    model_id: Hash32,
    session_id: Hash32,
    layers: &[SwiGluLayerWeights],
    tokens: usize,
    actual_tier: PrecisionTier,
    seed: u64,
) -> MlpTraceBatch {
    let mut rng = SplitMix64(seed);
    let mut entries = Vec::with_capacity(layers.len() * tokens);
    for tok in 0..tokens {
        for (l_idx, lw) in layers.iter().enumerate() {
            let input_bf16: Vec<u16> = (0..lw.hidden)
                .map(|_| f32_to_bf16(rng.next_f32_signed()))
                .collect();
            let output_bf16 = lw.forward_tier(&input_bf16, actual_tier);
            entries.push(MlpTraceEntry {
                layer_idx: l_idx as u32,
                token_pos: tok as u32,
                input_bf16,
                output_bf16,
            });
        }
    }
    MlpTraceBatch {
        model_id,
        session_id,
        entries,
    }
}
