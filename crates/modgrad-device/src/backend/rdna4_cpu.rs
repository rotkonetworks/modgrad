//! Portable CPU fallback implementations for the RDNA 4 / Wave32 Glimmer kernels.
//!
//! Always compiled (no ROCm or GPU required) so `modgrad-device` delivers
//! identical semantics on CPU-only machines and serves as the reference oracle
//! for `rdna4_hip` parity checks.

use std::cmp::Ordering;

#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

const PAR_WORK_THRESHOLD: usize = 32_768;

#[inline]
fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1F) as i32;
    let mant = (h & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = -14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        return f32::from_bits(sign | (((e + 127) as u32) << 23) | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    f32::from_bits(sign | (((exp - 15 + 127) as u32) << 23) | (mant << 13))
}

#[inline]
fn unpack_nibble(row: &[u8], k: usize) -> u8 {
    let b = row[k >> 1];
    if (k & 1) == 0 {
        b & 0x0F
    } else {
        (b >> 4) & 0x0F
    }
}

#[inline]
fn q4k_dot_row(
    w_row: &[u8],
    s_row: &[u16],
    m_row: &[u16],
    x_row: &[u16],
    k: usize,
    nblk: usize,
) -> f32 {
    let mut acc = 0.0_f32;
    for blk in 0..nblk {
        let d = f16_bits_to_f32(s_row[blk]);
        let mn = f16_bits_to_f32(m_row[blk]);
        let k0 = blk * 32;
        let k1 = (k0 + 32).min(k);
        let mut ki = k0;
        while ki + 1 < k1 {
            let b = w_row[ki >> 1];
            let w0 = d * (b & 0x0F) as f32 - mn;
            let w1 = d * ((b >> 4) & 0x0F) as f32 - mn;
            acc = w0.mul_add(f16_bits_to_f32(x_row[ki]), acc);
            acc = w1.mul_add(f16_bits_to_f32(x_row[ki + 1]), acc);
            ki += 2;
        }
    }
    acc
}

#[inline]
fn iq4_dot_row(
    w_row: &[u8],
    s_row: &[u16],
    lut16: &[f32; 16],
    x_row: &[u16],
    k: usize,
    nblk: usize,
) -> f32 {
    let mut acc = 0.0_f32;
    for blk in 0..nblk {
        let d = f16_bits_to_f32(s_row[blk]);
        let k0 = blk * 32;
        let k1 = (k0 + 32).min(k);
        let mut ki = k0;
        while ki + 1 < k1 {
            let b = w_row[ki >> 1];
            let w0 = d * lut16[(b & 0x0F) as usize];
            let w1 = d * lut16[((b >> 4) & 0x0F) as usize];
            acc = w0.mul_add(f16_bits_to_f32(x_row[ki]), acc);
            acc = w1.mul_add(f16_bits_to_f32(x_row[ki + 1]), acc);
            ki += 2;
        }
    }
    acc
}

/// Compute packed 4-bit Q4_K GEMV/GEMM (`y = x * W^T`) on CPU.
///
/// `w_qs` holds `[n, k / 2]` packed nibbles; `w_scales_f16` and `w_mins_f16` hold
/// `[n, (k + 31) / 32]` IEEE-754 half-precision block scales and mins; `x_f16`
/// holds `[m, k]` activations; `y_f32` receives `[m, n]` outputs.
pub fn q4k_gemv_f16(
    w_qs: &[u8],
    w_scales_f16: &[u16],
    w_mins_f16: &[u16],
    x_f16: &[u16],
    y_f32: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
) -> Result<(), String> {
    if (k & 1) != 0 {
        return Err("q4k_gemv_f16: k must be even".into());
    }
    let row_bytes = k / 2;
    let nblk = (k + 31) / 32;
    if w_qs.len() < n * row_bytes
        || w_scales_f16.len() < n * nblk
        || w_mins_f16.len() < n * nblk
        || x_f16.len() < m * k
        || y_f32.len() < m * n
    {
        return Err("q4k_gemv_f16: buffer length mismatch".into());
    }

    let use_par = n >= 64 && n.saturating_mul(k) >= PAR_WORK_THRESHOLD;
    for mi in 0..m {
        let x_row = &x_f16[mi * k..(mi + 1) * k];
        let y_row = &mut y_f32[mi * n..(mi + 1) * n];
        #[cfg(not(target_arch = "wasm32"))]
        if use_par {
            y_row.par_iter_mut().enumerate().for_each(|(ni, out)| {
                let w_row = &w_qs[ni * row_bytes..(ni + 1) * row_bytes];
                let s_row = &w_scales_f16[ni * nblk..(ni + 1) * nblk];
                let m_row = &w_mins_f16[ni * nblk..(ni + 1) * nblk];
                *out = q4k_dot_row(w_row, s_row, m_row, x_row, k, nblk);
            });
            continue;
        }
        let _ = use_par;
        for (ni, out) in y_row.iter_mut().enumerate() {
            let w_row = &w_qs[ni * row_bytes..(ni + 1) * row_bytes];
            let s_row = &w_scales_f16[ni * nblk..(ni + 1) * nblk];
            let m_row = &w_mins_f16[ni * nblk..(ni + 1) * nblk];
            *out = q4k_dot_row(w_row, s_row, m_row, x_row, k, nblk);
        }
    }
    Ok(())
}

/// Compute packed 4-bit IQ4-LUT GEMV/GEMM (`y = x * W^T`) on CPU.
///
/// `lut16` holds the 16-entry float lookup table indexed by each 4-bit weight nibble.
pub fn iq4_gemv_f16(
    w_qs: &[u8],
    w_scales_f16: &[u16],
    lut16: &[f32; 16],
    x_f16: &[u16],
    y_f32: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
) -> Result<(), String> {
    if (k & 1) != 0 {
        return Err("iq4_gemv_f16: k must be even".into());
    }
    let row_bytes = k / 2;
    let nblk = (k + 31) / 32;
    if w_qs.len() < n * row_bytes
        || w_scales_f16.len() < n * nblk
        || x_f16.len() < m * k
        || y_f32.len() < m * n
    {
        return Err("iq4_gemv_f16: buffer length mismatch".into());
    }

    let use_par = n >= 64 && n.saturating_mul(k) >= PAR_WORK_THRESHOLD;
    for mi in 0..m {
        let x_row = &x_f16[mi * k..(mi + 1) * k];
        let y_row = &mut y_f32[mi * n..(mi + 1) * n];
        #[cfg(not(target_arch = "wasm32"))]
        if use_par {
            y_row.par_iter_mut().enumerate().for_each(|(ni, out)| {
                let w_row = &w_qs[ni * row_bytes..(ni + 1) * row_bytes];
                let s_row = &w_scales_f16[ni * nblk..(ni + 1) * nblk];
                *out = iq4_dot_row(w_row, s_row, lut16, x_row, k, nblk);
            });
            continue;
        }
        let _ = use_par;
        for (ni, out) in y_row.iter_mut().enumerate() {
            let w_row = &w_qs[ni * row_bytes..(ni + 1) * row_bytes];
            let s_row = &w_scales_f16[ni * nblk..(ni + 1) * nblk];
            *out = iq4_dot_row(w_row, s_row, lut16, x_row, k, nblk);
        }
    }
    Ok(())
}

/// Compute INT8 KV cache Flash-Decoding attention on CPU.
///
/// Supports grouped-query attention (`num_q_heads % num_kv_heads == 0`), causal
/// masking aligned at `kv_len - q_len`, and optional sliding window (`0` = full).
pub fn q8_kv_flash_decode_f16(
    q_f16: &[u16],
    k_q8: &[i8],
    k_scale_f16: &[u16],
    v_q8: &[i8],
    v_scale_f16: &[u16],
    out_f32: &mut [f32],
    q_len: usize,
    kv_len: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    sliding_window: usize,
    sm_scale: f32,
) -> Result<(), String> {
    if q_len == 0
        || kv_len < q_len
        || num_q_heads == 0
        || num_kv_heads == 0
        || num_q_heads % num_kv_heads != 0
        || head_dim == 0
    {
        return Err("q8_kv_flash_decode_f16: invalid dimensions".into());
    }
    if q_f16.len() < q_len * num_q_heads * head_dim
        || k_q8.len() < kv_len * num_kv_heads * head_dim
        || v_q8.len() < kv_len * num_kv_heads * head_dim
        || k_scale_f16.len() < kv_len * num_kv_heads
        || v_scale_f16.len() < kv_len * num_kv_heads
        || out_f32.len() < q_len * num_q_heads * head_dim
    {
        return Err("q8_kv_flash_decode_f16: buffer length mismatch".into());
    }

    let gqa = num_q_heads / num_kv_heads;
    let mut scores = vec![0.0_f32; kv_len];

    for qi in 0..q_len {
        let q_pos = kv_len - q_len + qi;
        let t0 = if sliding_window > 0 && q_pos + 1 > sliding_window {
            q_pos + 1 - sliding_window
        } else {
            0
        };
        let t1 = q_pos + 1;
        for qh in 0..num_q_heads {
            let kvh = qh / gqa;
            let q_base = (qi * num_q_heads + qh) * head_dim;
            let mut max_s = f32::NEG_INFINITY;
            for t in t0..t1 {
                let k_base = (t * num_kv_heads + kvh) * head_dim;
                let ks = f16_bits_to_f32(k_scale_f16[t * num_kv_heads + kvh]);
                let mut dot = 0.0_f32;
                for d in 0..head_dim {
                    dot = f16_bits_to_f32(q_f16[q_base + d])
                        .mul_add(k_q8[k_base + d] as f32 * ks, dot);
                }
                let s = dot * sm_scale;
                scores[t] = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut sum = 0.0_f32;
            for score in &mut scores[t0..t1] {
                let p = (*score - max_s).exp();
                *score = p;
                sum += p;
            }
            let inv_sum = if sum > 0.0 { 1.0 / sum } else { 0.0 };
            for d in 0..head_dim {
                let mut acc = 0.0_f32;
                for t in t0..t1 {
                    let v_base = (t * num_kv_heads + kvh) * head_dim;
                    let vs = f16_bits_to_f32(v_scale_f16[t * num_kv_heads + kvh]);
                    acc = (scores[t] * inv_sum).mul_add(v_q8[v_base + d] as f32 * vs, acc);
                }
                out_f32[q_base + d] = acc;
            }
        }
    }
    Ok(())
}

/// Compute packed 4-bit KV cache Flash-Decoding attention on CPU.
///
/// Uses per-(token, kv_head) affine dequantization `scale * nibble - min`.
pub fn q4_kv_flash_decode_f16(
    q_f16: &[u16],
    k_q4: &[u8],
    k_scale_f16: &[u16],
    k_min_f16: &[u16],
    v_q4: &[u8],
    v_scale_f16: &[u16],
    v_min_f16: &[u16],
    out_f32: &mut [f32],
    q_len: usize,
    kv_len: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    sliding_window: usize,
    sm_scale: f32,
) -> Result<(), String> {
    if q_len == 0
        || kv_len < q_len
        || num_q_heads == 0
        || num_kv_heads == 0
        || num_q_heads % num_kv_heads != 0
        || head_dim == 0
        || (head_dim & 1) != 0
    {
        return Err("q4_kv_flash_decode_f16: invalid dimensions".into());
    }
    let d_stride = head_dim / 2;
    if q_f16.len() < q_len * num_q_heads * head_dim
        || k_q4.len() < kv_len * num_kv_heads * d_stride
        || v_q4.len() < kv_len * num_kv_heads * d_stride
        || k_scale_f16.len() < kv_len * num_kv_heads
        || k_min_f16.len() < kv_len * num_kv_heads
        || v_scale_f16.len() < kv_len * num_kv_heads
        || v_min_f16.len() < kv_len * num_kv_heads
        || out_f32.len() < q_len * num_q_heads * head_dim
    {
        return Err("q4_kv_flash_decode_f16: buffer length mismatch".into());
    }

    let gqa = num_q_heads / num_kv_heads;
    let mut scores = vec![0.0_f32; kv_len];

    for qi in 0..q_len {
        let q_pos = kv_len - q_len + qi;
        let t0 = if sliding_window > 0 && q_pos + 1 > sliding_window {
            q_pos + 1 - sliding_window
        } else {
            0
        };
        let t1 = q_pos + 1;
        for qh in 0..num_q_heads {
            let kvh = qh / gqa;
            let q_base = (qi * num_q_heads + qh) * head_dim;
            let mut max_s = f32::NEG_INFINITY;
            for t in t0..t1 {
                let si = t * num_kv_heads + kvh;
                let k_row = &k_q4[si * d_stride..(si + 1) * d_stride];
                let ks = f16_bits_to_f32(k_scale_f16[si]);
                let km = f16_bits_to_f32(k_min_f16[si]);
                let mut dot = 0.0_f32;
                for d in 0..head_dim {
                    let kv = ks * unpack_nibble(k_row, d) as f32 - km;
                    dot = f16_bits_to_f32(q_f16[q_base + d]).mul_add(kv, dot);
                }
                let s = dot * sm_scale;
                scores[t] = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut sum = 0.0_f32;
            for score in &mut scores[t0..t1] {
                let p = (*score - max_s).exp();
                *score = p;
                sum += p;
            }
            let inv_sum = if sum > 0.0 { 1.0 / sum } else { 0.0 };
            for d in 0..head_dim {
                let mut acc = 0.0_f32;
                for t in t0..t1 {
                    let si = t * num_kv_heads + kvh;
                    let v_row = &v_q4[si * d_stride..(si + 1) * d_stride];
                    let vs = f16_bits_to_f32(v_scale_f16[si]);
                    let vm = f16_bits_to_f32(v_min_f16[si]);
                    let vv = vs * unpack_nibble(v_row, d) as f32 - vm;
                    acc = (scores[t] * inv_sum).mul_add(vv, acc);
                }
                out_f32[q_base + d] = acc;
            }
        }
    }
    Ok(())
}

/// Update Gated DeltaNet recurrent state across `chunk_len` tokens on CPU.
///
/// `state` is `[num_heads, head_dim, head_dim]` updated in place.
pub fn deltanet_chunk_f32(
    state: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    gate: &[f32],
    beta: &[f32],
    out: &mut [f32],
    chunk_len: usize,
    num_heads: usize,
    head_dim: usize,
) -> Result<(), String> {
    let vec_len = chunk_len * num_heads * head_dim;
    let state_len = num_heads * head_dim * head_dim;
    if chunk_len == 0
        || num_heads == 0
        || head_dim == 0
        || state.len() < state_len
        || q.len() < vec_len
        || k.len() < vec_len
        || v.len() < vec_len
        || gate.len() < chunk_len * num_heads
        || beta.len() < chunk_len * num_heads
        || out.len() < vec_len
    {
        return Err("deltanet_chunk_f32: invalid dimensions or buffer length".into());
    }

    let head_stride = num_heads * head_dim;
    for t in 0..chunk_len {
        for h in 0..num_heads {
            let gt = gate[t * num_heads + h];
            let bt = beta[t * num_heads + h];
            let s_base = h * head_dim * head_dim;
            let v_base = t * head_stride + h * head_dim;
            for i in 0..head_dim {
                let row = s_base + i * head_dim;
                let mut vp = 0.0_f32;
                for j in 0..head_dim {
                    let s = state[row + j] * gt;
                    state[row + j] = s;
                    vp = s.mul_add(k[v_base + j], vp);
                }
                let delta = bt * (v[v_base + i] - vp);
                let mut o = 0.0_f32;
                for j in 0..head_dim {
                    let s = delta.mul_add(k[v_base + j], state[row + j]);
                    state[row + j] = s;
                    o = s.mul_add(q[v_base + j], o);
                }
                out[v_base + i] = o;
            }
        }
    }
    Ok(())
}

/// Update Gated DeltaNet recurrent state for a single token (`chunk_len = 1`) on CPU.
pub fn deltanet_step_f32(
    state: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    gate: &[f32],
    beta: &[f32],
    out: &mut [f32],
    num_heads: usize,
    head_dim: usize,
) -> Result<(), String> {
    deltanet_chunk_f32(state, q, k, v, gate, beta, out, 1, num_heads, head_dim)
}

/// Compute INT8 `lm_head` logits and return the descending `top_k` IDs and logits on CPU.
///
/// Ties break toward the smaller token index, matching `rdna4_lm_head_stage2_topk`.
pub fn lm_head_q8_topk(
    w_q8: &[i8],
    w_scale_f16: &[u16],
    x_f16: &[u16],
    out_ids: &mut [i32],
    out_logits: &mut [f32],
    vocab_size: usize,
    hidden_dim: usize,
    top_k: usize,
) -> Result<(), String> {
    if vocab_size == 0
        || hidden_dim == 0
        || top_k == 0
        || top_k > vocab_size
        || w_q8.len() < vocab_size * hidden_dim
        || w_scale_f16.len() < vocab_size
        || x_f16.len() < hidden_dim
        || out_ids.len() < top_k
        || out_logits.len() < top_k
    {
        return Err("lm_head_q8_topk: invalid dimensions or buffer length".into());
    }

    #[inline]
    fn better_cand(va: f32, ia: i32, vb: f32, ib: i32) -> bool {
        if ib < 0 {
            return ia >= 0;
        }
        if ia < 0 {
            return false;
        }
        match va.total_cmp(&vb) {
            Ordering::Greater => true,
            Ordering::Equal => ia < ib,
            Ordering::Less => false,
        }
    }

    #[inline]
    fn insert_topk<const K: usize>(ids: &mut [i32; K], vals: &mut [f32; K], top_k: usize, id: i32, val: f32) {
        if id < 0 || !better_cand(val, id, vals[top_k - 1], ids[top_k - 1]) {
            return;
        }
        let mut pos = top_k - 1;
        while pos > 0 && better_cand(val, id, vals[pos - 1], ids[pos - 1]) {
            ids[pos] = ids[pos - 1];
            vals[pos] = vals[pos - 1];
            pos -= 1;
        }
        ids[pos] = id;
        vals[pos] = val;
    }

    if top_k <= 64 {
        let dot_row = |v: usize| -> (i32, f32) {
            let row = &w_q8[v * hidden_dim..(v + 1) * hidden_dim];
            let mut dot = 0.0_f32;
            for c in 0..hidden_dim {
                dot = (row[c] as f32).mul_add(f16_bits_to_f32(x_f16[c]), dot);
            }
            (v as i32, dot * f16_bits_to_f32(w_scale_f16[v]))
        };

        let mut best_ids = [-1_i32; 64];
        let mut best_vals = [f32::NEG_INFINITY; 64];

        let use_par = vocab_size >= 64 && vocab_size.saturating_mul(hidden_dim) >= PAR_WORK_THRESHOLD;
        #[cfg(not(target_arch = "wasm32"))]
        if use_par {
            let (ids, vals) = (0..vocab_size)
                .into_par_iter()
                .fold(
                    || ([-1_i32; 64], [f32::NEG_INFINITY; 64]),
                    |(mut ids, mut vals), v| {
                        let (id, val) = dot_row(v);
                        insert_topk(&mut ids, &mut vals, top_k, id, val);
                        (ids, vals)
                    },
                )
                .reduce(
                    || ([-1_i32; 64], [f32::NEG_INFINITY; 64]),
                    |(mut a_ids, mut a_vals), (b_ids, b_vals)| {
                        for i in 0..top_k {
                            if b_ids[i] >= 0 {
                                insert_topk(&mut a_ids, &mut a_vals, top_k, b_ids[i], b_vals[i]);
                            }
                        }
                        (a_ids, a_vals)
                    },
                );
            best_ids = ids;
            best_vals = vals;
        } else {
            for v in 0..vocab_size {
                let (id, val) = dot_row(v);
                insert_topk(&mut best_ids, &mut best_vals, top_k, id, val);
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            let _ = use_par;
            for v in 0..vocab_size {
                let (id, val) = dot_row(v);
                insert_topk(&mut best_ids, &mut best_vals, top_k, id, val);
            }
        }

        out_ids[..top_k].copy_from_slice(&best_ids[..top_k]);
        out_logits[..top_k].copy_from_slice(&best_vals[..top_k]);
        return Ok(());
    }

    let mut scores: Vec<(i32, f32)> = (0..vocab_size)
        .map(|v| {
            let row = &w_q8[v * hidden_dim..(v + 1) * hidden_dim];
            let mut dot = 0.0_f32;
            for c in 0..hidden_dim {
                dot = (row[c] as f32).mul_add(f16_bits_to_f32(x_f16[c]), dot);
            }
            (v as i32, dot * f16_bits_to_f32(w_scale_f16[v]))
        })
        .collect();

    scores.sort_by(|a, b| match b.1.total_cmp(&a.1) {
        Ordering::Equal => a.0.cmp(&b.0),
        other => other,
    });

    for i in 0..top_k {
        out_ids[i] = scores[i].0;
        out_logits[i] = scores[i].1;
    }
    Ok(())
}

/// Verify a DFlash-2 speculative draft tree on CPU and emit the longest accepted path plus bonus token.
pub fn dflash2_verify_tree(
    draft_tokens: &[i32],
    parent_idx: &[i32],
    target_argmax: &[i32],
    target_probs: Option<&[f32]>,
    draft_probs: Option<&[f32]>,
    rand_u: Option<&[f32]>,
    out_accepted_tokens: &mut [i32],
    greedy: bool,
) -> Result<usize, String> {
    let num_nodes = draft_tokens.len();
    if num_nodes == 0
        || parent_idx.len() < num_nodes
        || target_argmax.len() < num_nodes
        || out_accepted_tokens.len() < num_nodes
    {
        return Err("dflash2_verify_tree: invalid buffer lengths".into());
    }
    if !greedy && (target_probs.is_none() || draft_probs.is_none() || rand_u.is_none()) {
        return Err("dflash2_verify_tree: stochastic verify requires probs and rand_u".into());
    }

    let mut ok = vec![false; num_nodes];
    ok[0] = true;
    for i in 1..num_nodes {
        let p = parent_idx[i];
        if p < 0 || (p as usize) >= num_nodes || (p as usize) == i {
            ok[i] = false;
        } else if greedy {
            ok[i] = draft_tokens[i] == target_argmax[p as usize];
        } else {
            let tp = target_probs.unwrap()[i];
            let dp = draft_probs.unwrap()[i].max(1e-12);
            let u = rand_u.unwrap()[i];
            ok[i] = u <= (tp / dp).min(1.0);
        }
    }

    let mut best = 0usize;
    let mut best_depth = 0usize;
    for i in 1..num_nodes {
        let mut cur = i;
        let mut depth = 0usize;
        let mut reach = true;
        for _ in 0..num_nodes {
            if cur == 0 {
                break;
            }
            if !ok[cur] {
                reach = false;
                break;
            }
            let p = parent_idx[cur];
            if p < 0 || (p as usize) >= num_nodes || (p as usize) == cur {
                reach = false;
                break;
            }
            cur = p as usize;
            depth += 1;
        }
        if reach && cur == 0 && depth > best_depth {
            best = i;
            best_depth = depth;
        }
    }

    let mut cur = best;
    for k in (0..best_depth).rev() {
        out_accepted_tokens[k] = draft_tokens[cur];
        cur = parent_idx[cur] as usize;
    }
    out_accepted_tokens[best_depth] = target_argmax[best];
    Ok(best_depth + 1)
}

/// Apply FP64-precision NeoX RoPE in place on `[num_tokens, num_heads, head_dim]` on CPU.
pub fn rope_fp64(
    qk: &mut [f32],
    positions: &[i32],
    num_tokens: usize,
    num_heads: usize,
    head_dim: usize,
    rope_theta: f64,
    freq_scale: f64,
) -> Result<(), String> {
    if (head_dim & 1) != 0 {
        return Err("rope_fp64: head_dim must be even".into());
    }
    if positions.len() < num_tokens || qk.len() < num_tokens * num_heads * head_dim {
        return Err("rope_fp64: buffer length mismatch".into());
    }
    if num_tokens == 0 || num_heads == 0 || head_dim == 0 {
        return Ok(());
    }

    let half = head_dim / 2;
    let inv_hd = 1.0_f64 / head_dim as f64;
    for t in 0..num_tokens {
        let pos = positions[t] as f64 * freq_scale;
        for h in 0..num_heads {
            let base = (t * num_heads + h) * head_dim;
            for d in 0..half {
                let inv_freq = 1.0_f64 / rope_theta.powf((2.0 * d as f64) * inv_hd);
                let (s, c) = (pos * inv_freq).sin_cos();
                let x0 = qk[base + d] as f64;
                let x1 = qk[base + d + half] as f64;
                qk[base + d] = (x0 * c - x1 * s) as f32;
                qk[base + d + half] = (x0 * s + x1 * c) as f32;
            }
        }
    }
    Ok(())
}

#[inline]
fn sandwich_rmsnorm_quant_i8_row(
    x_row: &[f32],
    res_row: &mut [f32],
    w_post: &[f32],
    w_norm: &[f32],
    q_row: &mut [i8],
    scales_row: &mut [f32],
    eps_post: f32,
    eps_norm: f32,
) {
    let n = x_row.len();

    // Pass 1: sum_sq(x) with 8-wide autovec lanes.
    let mut acc_x = [0.0_f32; 8];
    let mut i = 0;
    while i + 8 <= n {
        for k in 0..8 {
            let v = x_row[i + k];
            acc_x[k] = v.mul_add(v, acc_x[k]);
        }
        i += 8;
    }
    let mut sum_sq_x =
        (acc_x[0] + acc_x[1]) + (acc_x[2] + acc_x[3]) + (acc_x[4] + acc_x[5]) + (acc_x[6] + acc_x[7]);
    while i < n {
        let v = x_row[i];
        sum_sq_x = v.mul_add(v, sum_sq_x);
        i += 1;
    }
    let inv_rms_post = 1.0_f32 / (sum_sq_x / (n as f32) + eps_post).sqrt();

    // Pass 2: in-place h = residual + rmsnorm(x, w_post, eps_post) and sum_sq(h).
    let mut acc_h = [0.0_f32; 8];
    let mut i = 0;
    while i + 8 <= n {
        for k in 0..8 {
            let h = (x_row[i + k] * inv_rms_post).mul_add(w_post[i + k], res_row[i + k]);
            res_row[i + k] = h;
            acc_h[k] = h.mul_add(h, acc_h[k]);
        }
        i += 8;
    }
    let mut sum_sq_h =
        (acc_h[0] + acc_h[1]) + (acc_h[2] + acc_h[3]) + (acc_h[4] + acc_h[5]) + (acc_h[6] + acc_h[7]);
    while i < n {
        let h = (x_row[i] * inv_rms_post).mul_add(w_post[i], res_row[i]);
        res_row[i] = h;
        sum_sq_h = h.mul_add(h, sum_sq_h);
        i += 1;
    }
    let inv_rms_norm = 1.0_f32 / (sum_sq_h / (n as f32) + eps_norm).sqrt();

    // Pass 3: y = rmsnorm(h, w_norm, eps_norm) + per-128 symmetric int8 quant.
    let mut y_buf = [0.0_f32; 128];
    for (g, scale_slot) in scales_row.iter_mut().enumerate() {
        let start = g * 128;
        let end = (start + 128).min(n);
        let len = end - start;

        let mut max_v = [0.0_f32; 8];
        let mut j = 0;
        while j + 8 <= len {
            for k in 0..8 {
                let y = (res_row[start + j + k] * inv_rms_norm) * w_norm[start + j + k];
                y_buf[j + k] = y;
                max_v[k] = max_v[k].max(y.abs());
            }
            j += 8;
        }
        let mut max_abs = max_v[0]
            .max(max_v[1])
            .max(max_v[2].max(max_v[3]))
            .max(max_v[4].max(max_v[5]).max(max_v[6].max(max_v[7])));
        while j < len {
            let y = (res_row[start + j] * inv_rms_norm) * w_norm[start + j];
            y_buf[j] = y;
            max_abs = max_abs.max(y.abs());
            j += 1;
        }

        let scale = max_abs / 127.0_f32;
        *scale_slot = scale;
        let inv_scale = if scale > 0.0_f32 { 1.0_f32 / scale } else { 0.0_f32 };
        let q_grp = &mut q_row[start..end];
        let mut j = 0;
        while j + 8 <= len {
            for k in 0..8 {
                q_grp[j + k] = (y_buf[j + k] * inv_scale)
                    .round()
                    .clamp(-127.0_f32, 127.0_f32) as i8;
            }
            j += 8;
        }
        while j < len {
            q_grp[j] = (y_buf[j] * inv_scale)
                .round()
                .clamp(-127.0_f32, 127.0_f32) as i8;
            j += 1;
        }
    }
}

/// Fused sandwich RMSNorm + in-place residual add + per-128 symmetric INT8 quantization on CPU.
#[allow(clippy::too_many_arguments)]
pub fn sandwich_rmsnorm_quant_i8(
    x: &[f32],
    residual: &mut [f32],
    w_post: &[f32],
    w_norm: &[f32],
    q_out: &mut [i8],
    scales_out: &mut [f32],
    rows: usize,
    hidden: usize,
    eps_post: f32,
    eps_norm: f32,
) -> Result<(), String> {
    if rows == 0 || hidden == 0 {
        return Ok(());
    }
    let num_groups = hidden.div_ceil(128);
    if x.len() < rows * hidden
        || residual.len() < rows * hidden
        || w_post.len() < hidden
        || w_norm.len() < hidden
        || q_out.len() < rows * hidden
        || scales_out.len() < rows * num_groups
    {
        return Err("sandwich_rmsnorm_quant_i8: buffer length mismatch".into());
    }

    #[cfg(not(target_arch = "wasm32"))]
    if rows >= 4 {
        residual[..rows * hidden]
            .par_chunks_mut(hidden)
            .zip(q_out[..rows * hidden].par_chunks_mut(hidden))
            .zip(scales_out[..rows * num_groups].par_chunks_mut(num_groups))
            .enumerate()
            .for_each(|(r, ((res_row, q_row), scales_row))| {
                let x_row = &x[r * hidden..(r + 1) * hidden];
                sandwich_rmsnorm_quant_i8_row(
                    x_row,
                    res_row,
                    w_post,
                    w_norm,
                    q_row,
                    scales_row,
                    eps_post,
                    eps_norm,
                );
            });
        return Ok(());
    }

    for r in 0..rows {
        let x_row = &x[r * hidden..(r + 1) * hidden];
        let res_row = &mut residual[r * hidden..(r + 1) * hidden];
        let q_row = &mut q_out[r * hidden..(r + 1) * hidden];
        let scales_row = &mut scales_out[r * num_groups..(r + 1) * num_groups];
        sandwich_rmsnorm_quant_i8_row(
            x_row,
            res_row,
            w_post,
            w_norm,
            q_row,
            scales_row,
            eps_post,
            eps_norm,
        );
    }
    Ok(())
}

#[inline]
fn swiglu_quant_i8_row(
    gate_row: &[f32],
    up_row: &[f32],
    q_row: &mut [i8],
    scales_row: &mut [f32],
) {
    let n = gate_row.len();
    let mut y_buf = [0.0_f32; 128];
    for (g, scale_slot) in scales_row.iter_mut().enumerate() {
        let start = g * 128;
        let end = (start + 128).min(n);
        let len = end - start;

        let mut max_v = [0.0_f32; 8];
        let mut j = 0;
        while j + 8 <= len {
            for k in 0..8 {
                let gv = gate_row[start + j + k];
                let sig = 1.0_f32 / (1.0_f32 + (-gv).exp());
                let y = (gv * sig) * up_row[start + j + k];
                y_buf[j + k] = y;
                max_v[k] = max_v[k].max(y.abs());
            }
            j += 8;
        }
        let mut max_abs = max_v[0]
            .max(max_v[1])
            .max(max_v[2].max(max_v[3]))
            .max(max_v[4].max(max_v[5]).max(max_v[6].max(max_v[7])));
        while j < len {
            let gv = gate_row[start + j];
            let sig = 1.0_f32 / (1.0_f32 + (-gv).exp());
            let y = (gv * sig) * up_row[start + j];
            y_buf[j] = y;
            max_abs = max_abs.max(y.abs());
            j += 1;
        }

        let scale = max_abs / 127.0_f32;
        *scale_slot = scale;
        let inv_scale = if scale > 0.0_f32 { 1.0_f32 / scale } else { 0.0_f32 };
        let q_grp = &mut q_row[start..end];
        let mut j = 0;
        while j + 8 <= len {
            for k in 0..8 {
                q_grp[j + k] = (y_buf[j + k] * inv_scale)
                    .round()
                    .clamp(-127.0_f32, 127.0_f32) as i8;
            }
            j += 8;
        }
        while j < len {
            q_grp[j] = (y_buf[j] * inv_scale)
                .round()
                .clamp(-127.0_f32, 127.0_f32) as i8;
            j += 1;
        }
    }
}

/// Fused single-pass SwiGLU (`silu(gate) * up`) + per-128 symmetric INT8 quantization on CPU.
pub fn swiglu_quant_i8(
    gate: &[f32],
    up: &[f32],
    q_out: &mut [i8],
    scales_out: &mut [f32],
    rows: usize,
    inter: usize,
) -> Result<(), String> {
    if rows == 0 || inter == 0 {
        return Ok(());
    }
    let num_groups = inter.div_ceil(128);
    if gate.len() < rows * inter
        || up.len() < rows * inter
        || q_out.len() < rows * inter
        || scales_out.len() < rows * num_groups
    {
        return Err("swiglu_quant_i8: buffer length mismatch".into());
    }

    #[cfg(not(target_arch = "wasm32"))]
    if rows >= 4 {
        q_out[..rows * inter]
            .par_chunks_mut(inter)
            .zip(scales_out[..rows * num_groups].par_chunks_mut(num_groups))
            .enumerate()
            .for_each(|(r, (q_row, scales_row))| {
                let gate_row = &gate[r * inter..(r + 1) * inter];
                let up_row = &up[r * inter..(r + 1) * inter];
                swiglu_quant_i8_row(gate_row, up_row, q_row, scales_row);
            });
        return Ok(());
    }

    for r in 0..rows {
        let gate_row = &gate[r * inter..(r + 1) * inter];
        let up_row = &up[r * inter..(r + 1) * inter];
        let q_row = &mut q_out[r * inter..(r + 1) * inter];
        let scales_row = &mut scales_out[r * num_groups..(r + 1) * num_groups];
        swiglu_quant_i8_row(gate_row, up_row, q_row, scales_row);
    }
    Ok(())
}

#[inline]
fn w8a8_dot_row(
    w_row: &[i8],
    ws_row: &[f32],
    x_row: &[i8],
    xs_row: &[f32],
    k: usize,
) -> f32 {
    let num_groups = k.div_ceil(128);
    let mut acc = 0.0_f32;
    for g in 0..num_groups {
        let start = g * 128;
        let end = (start + 128).min(k);
        let w_grp = &w_row[start..end];
        let x_grp = &x_row[start..end];
        let len = w_grp.len();
        let mut s = [0_i32; 8];
        let mut j = 0;
        while j + 8 <= len {
            s[0] += (w_grp[j] as i32) * (x_grp[j] as i32);
            s[1] += (w_grp[j + 1] as i32) * (x_grp[j + 1] as i32);
            s[2] += (w_grp[j + 2] as i32) * (x_grp[j + 2] as i32);
            s[3] += (w_grp[j + 3] as i32) * (x_grp[j + 3] as i32);
            s[4] += (w_grp[j + 4] as i32) * (x_grp[j + 4] as i32);
            s[5] += (w_grp[j + 5] as i32) * (x_grp[j + 5] as i32);
            s[6] += (w_grp[j + 6] as i32) * (x_grp[j + 6] as i32);
            s[7] += (w_grp[j + 7] as i32) * (x_grp[j + 7] as i32);
            j += 8;
        }
        let mut idot = ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
        while j < len {
            idot += (w_grp[j] as i32) * (x_grp[j] as i32);
            j += 1;
        }
        acc = (idot as f32).mul_add(ws_row[g] * xs_row[g], acc);
    }
    acc
}

/// W8A8 per-128 symmetric INT8 GEMV/GEMM (`y = x * W^T`) on CPU.
#[allow(clippy::too_many_arguments)]
pub fn w8a8_gemv_i8(
    w_q8: &[i8],
    w_scales: &[f32],
    x_q8: &[i8],
    x_scales: &[f32],
    y_out: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
) -> Result<(), String> {
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    let num_groups = k.div_ceil(128);
    if w_q8.len() < n * k
        || w_scales.len() < n * num_groups
        || x_q8.len() < m * k
        || x_scales.len() < m * num_groups
        || y_out.len() < m * n
    {
        return Err("w8a8_gemv_i8: buffer length mismatch".into());
    }

    #[cfg(not(target_arch = "wasm32"))]
    if m * n >= 64 {
        for mi in 0..m {
            let x_row = &x_q8[mi * k..(mi + 1) * k];
            let xs_row = &x_scales[mi * num_groups..(mi + 1) * num_groups];
            let y_row = &mut y_out[mi * n..(mi + 1) * n];
            y_row.par_iter_mut().enumerate().for_each(|(ni, out)| {
                let w_row = &w_q8[ni * k..(ni + 1) * k];
                let ws_row = &w_scales[ni * num_groups..(ni + 1) * num_groups];
                *out = w8a8_dot_row(w_row, ws_row, x_row, xs_row, k);
            });
        }
        return Ok(());
    }

    for mi in 0..m {
        let x_row = &x_q8[mi * k..(mi + 1) * k];
        let xs_row = &x_scales[mi * num_groups..(mi + 1) * num_groups];
        let y_row = &mut y_out[mi * n..(mi + 1) * n];
        for (ni, out) in y_row.iter_mut().enumerate() {
            let w_row = &w_q8[ni * k..(ni + 1) * k];
            let ws_row = &w_scales[ni * num_groups..(ni + 1) * num_groups];
            *out = w8a8_dot_row(w_row, ws_row, x_row, xs_row, k);
        }
    }
    Ok(())
}

#[cfg(test)]

mod tests {
    use super::*;

    fn f32_to_f16_bits(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32;
        let mant = bits & 0x007F_FFFF;
        if exp == 0 {
            return sign;
        }
        if exp == 0xFF {
            return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
        }
        let e = exp - 127 + 15;
        if e >= 31 {
            return sign | 0x7C00;
        }
        if e <= 0 {
            return sign;
        }
        sign | ((e as u16) << 10) | ((mant >> 13) as u16)
    }

    #[test]
    fn cpu_q4k_and_iq4_gemv_smoke() {
        let m = 2;
        let n = 4;
        let k = 64;
        let nblk = k / 32;
        let w_qs: Vec<u8> = (0..n * (k / 2)).map(|i| ((i * 19 + 5) & 0xFF) as u8).collect();
        let scales = vec![f32_to_f16_bits(0.1); n * nblk];
        let mins = vec![f32_to_f16_bits(0.5); n * nblk];
        let x: Vec<u16> = (0..m * k).map(|i| f32_to_f16_bits((i % 5) as f32 * 0.25)).collect();
        let mut y_q4k = vec![0.0; m * n];
        let mut y_iq4 = vec![0.0; m * n];
        let lut: [f32; 16] = std::array::from_fn(|i| i as f32 - 7.5);
        q4k_gemv_f16(&w_qs, &scales, &mins, &x, &mut y_q4k, m, n, k).unwrap();
        iq4_gemv_f16(&w_qs, &scales, &lut, &x, &mut y_iq4, m, n, k).unwrap();
        assert!(y_q4k.iter().all(|v| v.is_finite()));
        assert!(y_iq4.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn cpu_q8_and_q4_kv_flash_decode_smoke() {
        let q_len = 2;
        let kv_len = 8;
        let nqh = 4;
        let nkvh = 2;
        let hd = 16;
        let q = vec![f32_to_f16_bits(0.25); q_len * nqh * hd];
        let k_q8 = vec![3_i8; kv_len * nkvh * hd];
        let v_q8 = vec![5_i8; kv_len * nkvh * hd];
        let k_q4 = vec![0x32_u8; kv_len * nkvh * (hd / 2)];
        let v_q4 = vec![0x41_u8; kv_len * nkvh * (hd / 2)];
        let scales = vec![f32_to_f16_bits(0.1); kv_len * nkvh];
        let mins = vec![f32_to_f16_bits(0.05); kv_len * nkvh];
        let mut out8 = vec![0.0; q_len * nqh * hd];
        let mut out4 = vec![0.0; q_len * nqh * hd];
        let sm = 1.0 / (hd as f32).sqrt();
        q8_kv_flash_decode_f16(&q, &k_q8, &scales, &v_q8, &scales, &mut out8, q_len, kv_len, nqh, nkvh, hd, 4, sm).unwrap();
        q4_kv_flash_decode_f16(&q, &k_q4, &scales, &mins, &v_q4, &scales, &mins, &mut out4, q_len, kv_len, nqh, nkvh, hd, 4, sm).unwrap();
        assert!(out8.iter().all(|v| (*v - 0.5).abs() < 1e-3));
        assert!(out4.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn cpu_deltanet_lm_head_dflash2_rope_smoke() {
        let mut state = vec![0.0_f32; 2 * 4 * 4];
        let q = vec![0.5_f32; 2 * 4];
        let k = vec![0.5_f32; 2 * 4];
        let v = vec![1.0_f32; 2 * 4];
        let gate = vec![0.9_f32; 2];
        let beta = vec![0.5_f32; 2];
        let mut out = vec![0.0_f32; 2 * 4];
        deltanet_step_f32(&mut state, &q, &k, &v, &gate, &beta, &mut out, 2, 4).unwrap();
        assert!(out.iter().all(|x| (*x - 0.5).abs() < 1e-5));

        let w_q8 = vec![1_i8, 1, 2, 2, 3, 3, 0, 0];
        let w_scale = vec![f32_to_f16_bits(1.0); 4];
        let x = vec![f32_to_f16_bits(1.0); 2];
        let mut ids = [0_i32; 2];
        let mut logits = [0.0_f32; 2];
        lm_head_q8_topk(&w_q8, &w_scale, &x, &mut ids, &mut logits, 4, 2, 2).unwrap();
        assert_eq!(ids, [2, 1]);
        assert!((logits[0] - 6.0).abs() < 1e-4);

        let parent = [-1, 0, 0, 0, 2];
        let draft = [10, 11, 12, 13, 14];
        let mut target = [99_i32; 5];
        target[0] = 12;
        target[2] = 14;
        target[4] = 42;
        let mut accepted = [0_i32; 5];
        let len = dflash2_verify_tree(&draft, &parent, &target, None, None, None, &mut accepted, true).unwrap();
        assert_eq!(len, 3);
        assert_eq!(&accepted[..len], &[12, 14, 42]);

        let mut qk = vec![1.0_f32, 0.0, 0.0, 1.0];
        rope_fp64(&mut qk, &[500_000], 1, 1, 4, 500_000.0, 1.0).unwrap();
        assert!(qk.iter().all(|x| x.is_finite()));
        assert!(((qk[0] * qk[0] + qk[2] * qk[2]) - 1.0).abs() < 1e-6);
    }
    #[test]
    fn cpu_w8a8_gemv_i8_smoke() {
        let (m, n, k) = (2, 4, 256);
        let ngrp = k / 128;
        let w_q8: Vec<i8> = (0..n * k).map(|i| ((i % 7) as i8) - 3).collect();
        let w_scales = vec![0.05_f32; n * ngrp];
        let x_q8: Vec<i8> = (0..m * k).map(|i| ((i % 5) as i8) - 2).collect();
        let x_scales = vec![0.1_f32; m * ngrp];
        let mut y = vec![0.0_f32; m * n];
        w8a8_gemv_i8(&w_q8, &w_scales, &x_q8, &x_scales, &mut y, m, n, k).unwrap();
        assert!(y.iter().all(|v| v.is_finite()));
        for mi in 0..m {
            for ni in 0..n {
                let mut ref_v = 0.0_f32;
                for g in 0..ngrp {
                    let mut idot = 0_i32;
                    for j in 0..128 {
                        idot += (w_q8[ni * k + g * 128 + j] as i32) * (x_q8[mi * k + g * 128 + j] as i32);
                    }
                    ref_v += (idot as f32) * w_scales[ni * ngrp + g] * x_scales[mi * ngrp + g];
                }
                assert!((y[mi * n + ni] - ref_v).abs() < 1e-4);
            }
        }
    }
}
