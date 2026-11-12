//! Forward value math for the sequence-model ops (attention, grouped
//! "SuperLinear" layers, sync-pair gathers, norms). Each function is the ONE
//! definition of its op's value: the tape builder (`Tape::*`, records a node)
//! and the eager backend (`Eager`, inference / wasm, no tape) both call it, so
//! the two backends cannot drift. GEMMs go through `modgrad_device::backend::ops`
//! (dispatched CPU/GPU kernels); the rest are small loops.

use modgrad_device::backend::ops as dops;

use crate::tensor::{Tensor, owned};

/// `y = x · wᵀ (+ b)`, `x [n,k]`, `w [m,k]` (row-major `[out × in]`, the
/// `Linear` storage), optional `b [m]`. One `matmul_nt` dispatch.
pub fn linear(x: &Tensor, w: &Tensor, b: Option<&Tensor>) -> Tensor {
    let (n, k) = (x.rows, x.cols);
    let m = w.rows;
    assert_eq!(w.cols, k, "linear: x cols {} vs w cols {}", k, w.cols);
    if let Some(b) = b { assert_eq!(b.data.len(), m, "linear: bias length"); }
    let mut out = vec![0.0f32; n * m];
    dops::matmul_nt(&x.data, &w.data, &mut out, b.map(|b| b.data.as_slice()), n, k, m)
        .expect("matmul_nt");
    owned(out, n, m)
}

/// Numerically stable softmax over each row.
pub fn softmax_rows(x: &Tensor) -> Tensor {
    let (r, c) = (x.rows, x.cols);
    let mut out = vec![0.0f32; r * c];
    for i in 0..r {
        let row = &x.data[i * c..(i + 1) * c];
        let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut s = 0.0f32;
        for j in 0..c {
            let e = (row[j] - m).exp();
            out[i * c + j] = e;
            s += e;
        }
        let inv = 1.0 / s;
        for j in 0..c { out[i * c + j] *= inv; }
    }
    owned(out, r, c)
}

/// Numerically stable log-softmax over each row: `x − logsumexp(x)`.
pub fn log_softmax_rows(x: &Tensor) -> Tensor {
    let (r, c) = (x.rows, x.cols);
    let mut out = vec![0.0f32; r * c];
    for i in 0..r {
        let row = &x.data[i * c..(i + 1) * c];
        let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let lse = m + row.iter().map(|v| (v - m).exp()).sum::<f32>().ln();
        for j in 0..c { out[i * c + j] = row[j] - lse; }
    }
    owned(out, r, c)
}

/// Batched matmul. `a` holds `e` blocks `[n,k]`; `b` holds `e` blocks `[k,m]`
/// (or `[m,k]` when `trans_b`). Output: `e` blocks `[n,m]` as `[e·n, m]`.
pub fn bmm(a: &Tensor, b: &Tensor, e: usize, n: usize, k: usize, m: usize, trans_b: bool) -> Tensor {
    assert_eq!(a.data.len(), e * n * k, "bmm: a size");
    assert_eq!(b.data.len(), e * k * m, "bmm: b size");
    let mut out = vec![0.0f32; e * n * m];
    for p in 0..e {
        let ab = &a.data[p * n * k..(p + 1) * n * k];
        let bb = &b.data[p * k * m..(p + 1) * k * m];
        let ob = &mut out[p * n * m..(p + 1) * n * m];
        if trans_b {
            dops::matmul_nt(ab, bb, ob, None, n, k, m).expect("bmm: matmul_nt");
        } else {
            dops::matmul_nn(ab, bb, ob, None, n, k, m).expect("bmm: matmul_nn");
        }
    }
    owned(out, e * n, m)
}

/// Strides of a row-major 4-D shape.
#[inline]
pub(crate) fn strides4(d: [usize; 4]) -> [usize; 4] {
    [d[1] * d[2] * d[3], d[2] * d[3], d[3], 1]
}

/// Out shape of `permute4`.
#[inline]
pub(crate) fn permuted_dims(d: [usize; 4], perm: [usize; 4]) -> [usize; 4] {
    [d[perm[0]], d[perm[1]], d[perm[2]], d[perm[3]]]
}

/// View `x` as a row-major 4-D array `dims` and permute its axes:
/// `out[i0,i1,i2,i3] = x[...]` with out axis `a` = in axis `perm[a]`.
/// Returned as `[od0·od1·od2, od3]`.
pub fn permute4(x: &Tensor, dims: [usize; 4], perm: [usize; 4]) -> Tensor {
    let total = dims.iter().product::<usize>();
    assert_eq!(x.data.len(), total, "permute4: size");
    let od = permuted_dims(dims, perm);
    let is = strides4(dims);
    let mut out = vec![0.0f32; total];
    let mut o = 0usize;
    for i0 in 0..od[0] {
        for i1 in 0..od[1] {
            for i2 in 0..od[2] {
                let base = i0 * is[perm[0]] + i1 * is[perm[1]] + i2 * is[perm[2]];
                let s3 = is[perm[3]];
                for i3 in 0..od[3] {
                    out[o] = x.data[base + i3 * s3];
                    o += 1;
                }
            }
        }
    }
    owned(out, od[0] * od[1] * od[2], od[3])
}

/// Gather columns: `out[r, j] = x[r, idx[j]]`.
pub fn gather_cols(x: &Tensor, idx: &[usize]) -> Tensor {
    let (r, c) = (x.rows, x.cols);
    let p = idx.len();
    let mut out = vec![0.0f32; r * p];
    for i in 0..r {
        for (j, &s) in idx.iter().enumerate() {
            debug_assert!(s < c);
            out[i * p + j] = x.data[i * c + s];
        }
    }
    owned(out, r, p)
}

/// Grouped ("SuperLinear") linear: `g` independent linear maps, one per group
/// (per neuron). `x [n, g·ki]`, `w` flat `[g, ko, ki]` (the `SuperLinear`
/// layout), `b` flat `[g, ko]`. Output `[n, g·ko]`.
pub fn grouped_linear(x: &Tensor, w: &Tensor, b: &Tensor, g: usize, ki: usize, ko: usize) -> Tensor {
    let n = x.rows;
    assert_eq!(x.cols, g * ki, "grouped_linear: x cols");
    assert_eq!(w.data.len(), g * ko * ki, "grouped_linear: w size");
    assert_eq!(b.data.len(), g * ko, "grouped_linear: b size");
    let mut out = vec![0.0f32; n * g * ko];
    for r in 0..n {
        for q in 0..g {
            let xr = &x.data[r * g * ki + q * ki..r * g * ki + (q + 1) * ki];
            for o in 0..ko {
                let wr = &w.data[(q * ko + o) * ki..(q * ko + o + 1) * ki];
                let mut acc = b.data[q * ko + o];
                for t in 0..ki { acc += xr[t] * wr[t]; }
                out[r * g * ko + q * ko + o] = acc;
            }
        }
    }
    owned(out, n, g * ko)
}

#[inline]
pub(crate) fn sigmoid_scalar(x: f32) -> f32 {
    if x >= 0.0 { 1.0 / (1.0 + (-x).exp()) } else { let e = x.exp(); e / (1.0 + e) }
}

/// Grouped GLU: per group of width `2h`, `out = x[..h] · σ(x[h..])` → `[n, g·h]`
/// (the CTM NLM's per-neuron GLU).
pub fn grouped_glu(x: &Tensor, g: usize, h: usize) -> Tensor {
    let n = x.rows;
    assert_eq!(x.cols, g * 2 * h, "grouped_glu: x cols");
    let mut out = vec![0.0f32; n * g * h];
    for r in 0..n {
        for q in 0..g {
            let base = r * g * 2 * h + q * 2 * h;
            for j in 0..h {
                out[r * g * h + q * h + j] = x.data[base + j] * sigmoid_scalar(x.data[base + h + j]);
            }
        }
    }
    owned(out, n, g * h)
}

/// Row-broadcast multiply `x[n,m] ⊙ r[1,m]`.
pub fn mul_row(x: &Tensor, r: &Tensor) -> Tensor {
    let (n, m) = (x.rows, x.cols);
    assert_eq!(r.data.len(), m, "mul_row: r length");
    let mut out = x.data.clone();
    for i in 0..n { for j in 0..m { out[i * m + j] *= r.data[j]; } }
    owned(out, n, m)
}

pub fn sqrt(x: &Tensor) -> Tensor {
    owned(x.data.iter().map(|v| v.sqrt()).collect(), x.rows, x.cols)
}

/// `exp(-clamp(x, lo, hi))` — the CTM sync decay rate `r = e^{-decay}`.
pub fn exp_neg_clamp(x: &Tensor, lo: f32, hi: f32) -> Tensor {
    owned(x.data.iter().map(|v| (-v.clamp(lo, hi)).exp()).collect(), x.rows, x.cols)
}

/// Stack row blocks with equal column count.
pub fn vcat(parts: &[&Tensor]) -> Tensor {
    assert!(!parts.is_empty(), "vcat: empty");
    let c = parts[0].cols;
    let mut data = Vec::with_capacity(parts.iter().map(|p| p.data.len()).sum());
    let mut rows = 0;
    for p in parts {
        assert_eq!(p.cols, c, "vcat: column mismatch");
        data.extend_from_slice(&p.data);
        rows += p.rows;
    }
    owned(data, rows, c)
}

/// Repeat each row `times` times consecutively: `out[r·times + t] = x[r]`.
pub fn repeat_rows(x: &Tensor, times: usize) -> Tensor {
    let (r, c) = (x.rows, x.cols);
    let mut data = Vec::with_capacity(r * times * c);
    for i in 0..r {
        let row = &x.data[i * c..(i + 1) * c];
        for _ in 0..times { data.extend_from_slice(row); }
    }
    owned(data, r * times, c)
}

pub fn sigmoid(x: &Tensor) -> Tensor {
    owned(x.data.iter().map(|&v| sigmoid_scalar(v)).collect(), x.rows, x.cols)
}

/// Row-wise RMSNorm with per-channel scale.
pub fn rms_norm(x: &Tensor, scale: &Tensor, eps: f32) -> Tensor {
    let (n, d) = (x.rows, x.cols);
    assert_eq!(scale.data.len(), d, "rms_norm scale length");
    let mut data = vec![0.0f32; n * d];
    for r in 0..n {
        let xr = &x.data[r * d..(r + 1) * d];
        let ms = xr.iter().map(|v| v * v).sum::<f32>() / d as f32;
        let inv = 1.0 / (ms + eps).sqrt();
        for i in 0..d { data[r * d + i] = xr[i] * inv * scale.data[i]; }
    }
    owned(data, n, d)
}

/// Row-wise LayerNorm (population variance) with scale + bias.
pub fn layer_norm(x: &Tensor, scale: &Tensor, bias: &Tensor, eps: f32) -> Tensor {
    let (n, d) = (x.rows, x.cols);
    assert_eq!(scale.data.len(), d, "layer_norm scale length");
    assert_eq!(bias.data.len(), d, "layer_norm bias length");
    let mut data = vec![0.0f32; n * d];
    for r in 0..n {
        let xr = &x.data[r * d..(r + 1) * d];
        let mean = xr.iter().sum::<f32>() / d as f32;
        let var = xr.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
        let inv = 1.0 / (var + eps).sqrt();
        for i in 0..d { data[r * d + i] = (xr[i] - mean) * inv * scale.data[i] + bias.data[i]; }
    }
    owned(data, n, d)
}

/// Columns `[start, start+len)` of every row.
pub fn slice_cols(x: &Tensor, start: usize, len: usize) -> Tensor {
    let (r, c) = (x.rows, x.cols);
    assert!(start + len <= c, "slice_cols out of range");
    let mut data = Vec::with_capacity(r * len);
    for i in 0..r { data.extend_from_slice(&x.data[i * c + start..i * c + start + len]); }
    owned(data, r, len)
}

pub fn softplus(x: &Tensor) -> Tensor {
    owned(x.data.iter().map(|&v| v.max(0.0) + (-v.abs()).exp().ln_1p()).collect(), x.rows, x.cols)
}
