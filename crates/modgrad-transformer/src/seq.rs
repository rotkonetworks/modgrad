//! Sequence-batched CPU f32 execution of the existing [`GptModel`] /
//! [`TransformerBlock`] weights, with an input-gradient backward.
//!
//! The per-token host path (`forward_prefill` / `forward_one`) runs one
//! matvec per token per weight — fine for decode, far too slow for a 3B
//! model over a whole prompt, and it has no backward. This module runs the
//! *same* blocks over `[tokens × dim]` row-major activations with blocked
//! GEMMs (`matrixmultiply`, split across rayon), records the activations a
//! backward needs, and back-propagates **input gradients only** through
//! frozen blocks (no weight grads are formed or stored). That is what a
//! frozen-LM bridge needs: gradients must reach adapter params that sit
//! below frozen layers.
//!
//! Scope (asserted): Llama-family blocks — `use_qk_norm == false`, learnable
//! norm scales + SwiGLU attached via [`TransformerBlock::with_llama_parts`],
//! plain residual (`x0` lambda = 0, no smear/backout/value-embeds, no sinks,
//! no sliding window). NoPE layers are honoured via `attn.use_rope`.
//!
//! Several independent sequences may be packed into one call ("segments");
//! attention never crosses a segment and positions restart at 0 in each.

use rayon::prelude::*;

use super::block::{scaled_rms, TransformerBlock};
use super::model::GptModel;
use super::overlay::{Proj, WeightOverlay};
use super::residual::ResidualLambdas;
use super::rope::RotaryEmbedding;
use super::train::{backward_rope, backward_scaled_rms_norm};
use super::tensor::{bf16_to_f32, Tensor2, WeightView};

// ─── GEMM helpers ───────────────────────────────────────────

#[derive(Clone, Copy)]
struct SendPtr(*mut f32);
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}

fn col_chunk(n: usize) -> usize {
    let threads = rayon::current_num_threads().max(1);
    let c = n.div_ceil(threads * 4);
    c.clamp(32, 1024)
}

/// Output tiling `(row_chunk, col_chunk)` for an `m × n` GEMM result split
/// across the rayon pool: halve the larger side (never below 64) until there
/// are ≥ 3 tiles per thread. Chunks are multiples of 16 (the sgemm kernel
/// width) except a ragged last one. Tiles are disjoint, so each runs its own
/// sgemm with no reduction.
fn tiles(m: usize, n: usize) -> (usize, usize) {
    const MIN: usize = 64;
    let want = 3 * rayon::current_num_threads().max(1);
    let r16 = |x: usize| x.div_ceil(16) * 16;
    let (mut mc, mut nc) = (m.max(1), n.max(1));
    while m.div_ceil(mc) * n.div_ceil(nc) < want {
        if nc >= 2 * MIN && (nc >= mc || mc < 2 * MIN) { nc = r16(nc.div_ceil(2)); }
        else if mc >= 2 * MIN { mc = r16(mc.div_ceil(2)); }
        else { break; }
    }
    (mc, nc)
}

/// Run `f(i0, ni, j0, nj)` over the [`tiles`] of an `m × n` output in parallel.
fn par_tiles(m: usize, n: usize, f: impl Fn(usize, usize, usize, usize) + Sync) {
    if m == 0 || n == 0 { return; }
    let (mc, nc) = tiles(m, n);
    let (tm, tn) = (m.div_ceil(mc), n.div_ceil(nc));
    (0..tm * tn).into_par_iter().for_each(|t| {
        let (i0, j0) = ((t / tn) * mc, (t % tn) * nc);
        f(i0, mc.min(m - i0), j0, nc.min(n - j0));
    });
}

static DEVICE_GEMM: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Route forward GEMMs ([`gemm_nt`], m ≥ 64) through the backend registry
/// (`modgrad_device::backend::ops::matmul_nt`). With `--features rocm` that is
/// hipBLAS with per-call upload of the f32 weight — i.e. layer-streamed
/// weights, nothing resident, so it works for models larger than VRAM.
/// Backward GEMMs always stay on the CPU.
pub fn set_device_gemm(on: bool) {
    DEVICE_GEMM.store(on, std::sync::atomic::Ordering::Relaxed);
}

thread_local! {
    // Read on the calling thread of forward_seq/backward_seq_input (outside
    // any rayon closure), so a thread-local override cannot leak into tests
    // running concurrently on other threads.
    static QUERY_SCALE_MULT: std::cell::Cell<f32> = const { std::cell::Cell::new(1.0) };
}

/// Multiply the attention query scale (`1/sqrt(head_dim)`) by `m` in both the
/// seq forward and backward. Regression-test hook only: proves that HF parity
/// is sensitive to the scale (×√2 must break it). Leave at 1.0.
#[doc(hidden)]
pub fn set_query_scale_mult_for_test(m: f32) {
    QUERY_SCALE_MULT.with(|c| c.set(m));
}

/// The query scale every seq-path layer uses (RoPE and NoPE alike):
/// `1/sqrt(head_dim)` — HF `self.scaling = head_dim**-0.5`; 1/sqrt(128) for
/// SmolLM3. Same constant as `AttentionResident::q_scale` and the host
/// per-token `CausalSelfAttention::prep_q` when `use_qk_norm == false`.
pub fn query_scale(head_dim: usize) -> f32 {
    let m = QUERY_SCALE_MULT.with(|c| c.get());
    m / (head_dim as f32).sqrt()
}

/// [`gemm_nt`] on a weight tensor: on its device copy if it has one (see
/// [`GptModel::upload_weights_to_device`]), else on the host.
pub fn gemm_nt_w<R, C>(x: &[f32], w: &Tensor2<R, C>, y: &mut [f32], m: usize, k: usize, n: usize) {
    #[cfg(feature = "rocm")]
    if let Some(dw) = &w.dev {
        device_gemm::nt(x, dw, y, m, k, n).expect("device gemm_nt");
        return;
    }
    gemm_nt(x, w.view(), y, m, k, n)
}

/// [`gemm_nn`] on a weight tensor, device copy first (as [`gemm_nt_w`]).
pub fn gemm_nn_w<R, C>(dy: &[f32], w: &Tensor2<R, C>, dx: &mut [f32], m: usize, n: usize, k: usize, accumulate: bool) {
    #[cfg(feature = "rocm")]
    if let Some(dw) = &w.dev {
        device_gemm::nn(dy, dw, dx, m, n, k, accumulate).expect("device gemm_nn");
        return;
    }
    gemm_nn(dy, w.view(), dx, m, n, k, accumulate)
}

/// Frozen weights resident in device memory (ctm-lm.md §14, "GPU"): each
/// weight is uploaded once; a matmul uploads only its activations and
/// downloads its result (which also synchronises the device every call, so
/// no queue builds up). f32 weights compute in f32; bf16 weights compute
/// with bf16 activations and output, f32 accumulation.
#[cfg(feature = "rocm")]
mod device_gemm {
    use super::super::tensor::{bf16_to_f32, f32_to_bf16, DeviceWeight, Tensor2};
    use modgrad_device::backend::ops;
    use modgrad_device::backend::rocm::HipBuffer;

    fn err<E: std::fmt::Debug>(e: E) -> String { format!("{e:?}") }

    pub fn upload<R, C>(t: &Tensor2<R, C>) -> Result<DeviceWeight, String> {
        let (rows, cols) = (t.rows, t.cols);
        if t.is_bf16() {
            let buf = HipBuffer::new((rows * cols * 2).div_ceil(4) * 4).map_err(err)?;
            let bytes: Vec<u8> = t.bf16.iter().flat_map(|b| b.to_le_bytes()).collect();
            buf.copy_from_host_bytes(&bytes).map_err(err)?;
            Ok(DeviceWeight { handle: Box::new(buf), bf16: true, rows, cols })
        } else {
            let buf = HipBuffer::new(rows * cols * 4).map_err(err)?;
            buf.copy_from_host(&t.data).map_err(err)?;
            Ok(DeviceWeight { handle: Box::new(buf), bf16: false, rows, cols })
        }
    }

    fn weight(dw: &DeviceWeight) -> Result<&HipBuffer, String> {
        dw.handle.downcast_ref::<HipBuffer>().ok_or_else(|| "device weight from another backend".to_string())
    }

    /// Upload `x` as f32 or bf16; returns the device buffer.
    fn put(x: &[f32], bf16: bool) -> Result<HipBuffer, String> {
        if bf16 {
            let buf = HipBuffer::new((x.len() * 2).div_ceil(4) * 4).map_err(err)?;
            let bytes: Vec<u8> = x.iter().flat_map(|&v| f32_to_bf16(v).to_le_bytes()).collect();
            buf.copy_from_host_bytes(&bytes).map_err(err)?;
            Ok(buf)
        } else {
            let buf = HipBuffer::new(x.len() * 4).map_err(err)?;
            buf.copy_from_host(x).map_err(err)?;
            Ok(buf)
        }
    }

    /// Download `n` values (f32, or bf16 widened) from `buf` (synchronises).
    fn get(buf: &HipBuffer, n: usize, bf16: bool) -> Result<Vec<f32>, String> {
        if bf16 {
            let mut raw = vec![0.0f32; n.div_ceil(2)];
            buf.copy_to_host(&mut raw).map_err(err)?;
            Ok(raw.iter().flat_map(|w| { let b = w.to_bits(); [(b & 0xFFFF) as u16, (b >> 16) as u16] }).take(n).map(bf16_to_f32).collect())
        } else {
            let mut out = vec![0.0f32; n];
            buf.copy_to_host(&mut out).map_err(err)?;
            Ok(out)
        }
    }

    /// `y[m×n] = x[m×k] · Wᵀ` with `W` `[n×k]` resident.
    pub fn nt(x: &[f32], dw: &DeviceWeight, y: &mut [f32], m: usize, k: usize, n: usize) -> Result<(), String> {
        if dw.rows != n || dw.cols != k || x.len() < m * k || y.len() < m * n || m == 0 {
            return Err(format!("device gemm_nt shape: W {}×{} vs n {n} k {k}, x {} y {} m {m}", dw.rows, dw.cols, x.len(), y.len()));
        }
        let w = weight(dw)?;
        let a = put(&x[..m * k], dw.bf16)?;
        let c = HipBuffer::new(if dw.bf16 { (m * n * 2).div_ceil(4) * 4 } else { m * n * 4 }).map_err(err)?;
        unsafe {
            if dw.bf16 {
                ops::matmul_resident_bf16_nt(a.device_ptr() as *const u16, w.device_ptr() as *const u16, c.device_ptr() as *mut u16, m, k, n, 1.0, 0.0).map_err(err)?;
            } else {
                ops::matmul_resident_nt(a.device_ptr() as *const f32, w.device_ptr() as *const f32, c.device_ptr() as *mut f32, m, k, n).map_err(err)?;
            }
        }
        y[..m * n].copy_from_slice(&get(&c, m * n, dw.bf16)?);
        Ok(())
    }

    /// `dx[m×k] (+)= dy[m×n] · W` with `W` `[n×k]` resident.
    pub fn nn(dy: &[f32], dw: &DeviceWeight, dx: &mut [f32], m: usize, n: usize, k: usize, accumulate: bool) -> Result<(), String> {
        if dw.rows != n || dw.cols != k || dy.len() < m * n || dx.len() < m * k || m == 0 {
            return Err(format!("device gemm_nn shape: W {}×{} vs n {n} k {k}, dy {} dx {} m {m}", dw.rows, dw.cols, dy.len(), dx.len()));
        }
        let w = weight(dw)?;
        let a = put(&dy[..m * n], dw.bf16)?;
        let c = HipBuffer::new(if dw.bf16 { (m * k * 2).div_ceil(4) * 4 } else { m * k * 4 }).map_err(err)?;
        unsafe {
            if dw.bf16 {
                ops::matmul_resident_bf16_nn(a.device_ptr() as *const u16, w.device_ptr() as *const u16, c.device_ptr() as *mut u16, m, n, k, 1.0, 0.0).map_err(err)?;
            } else {
                ops::matmul_resident_nn(a.device_ptr() as *const f32, w.device_ptr() as *const f32, c.device_ptr() as *mut f32, m, n, k).map_err(err)?;
            }
        }
        let out = get(&c, m * k, dw.bf16)?;
        if accumulate { for (d, o) in dx[..m * k].iter_mut().zip(&out) { *d += o; } } else { dx[..m * k].copy_from_slice(&out); }
        Ok(())
    }
}

/// Rows (or columns) of a bf16 weight widened to f32 at a time: the tile a
/// thread converts before handing it to sgemm (≤ 64 × K floats).
/// `W + ΔW` of an overlaid projection, by the elementwise add that writing
/// ΔW into W would do (so an overlaid GEMM has the mutated model's bits).
fn with_delta<R, C>(w: &Tensor2<R, C>, delta: Option<&[f32]>) -> Option<Vec<f32>> {
    delta.map(|d| {
        let mut e = w.as_slice().to_vec();
        assert_eq!(e.len(), d.len(), "overlay shape");
        for (x, dx) in e.iter_mut().zip(d) { *x += dx; }
        e
    })
}

/// [`gemm_nt_w`] on `W + ΔW` when the projection is overlaid.
fn gemm_nt_ov<R, C>(x: &[f32], w: &Tensor2<R, C>, delta: Option<&[f32]>, y: &mut [f32], m: usize, k: usize, n: usize) {
    match with_delta(w, delta) {
        Some(e) => gemm_nt(x, WeightView::F32(&e), y, m, k, n),
        None => gemm_nt_w(x, w, y, m, k, n),
    }
}

/// [`gemm_nn_w`] on `W + ΔW` when the projection is overlaid.
#[allow(clippy::too_many_arguments)]
fn gemm_nn_ov<R, C>(dy: &[f32], w: &Tensor2<R, C>, delta: Option<&[f32]>, dx: &mut [f32], m: usize, n: usize, k: usize, accumulate: bool) {
    match with_delta(w, delta) {
        Some(e) => gemm_nn(dy, WeightView::F32(&e), dx, m, n, k, accumulate),
        None => gemm_nn_w(dy, w, dx, m, n, k, accumulate),
    }
}

const BF16_TILE: usize = 64;

/// `y[m×n] = x[m×k] @ w[n×k]^T` (row-major; `w` is a PyTorch-layout Linear
/// weight, f32 or bf16; bf16 is widened per tile, accumulation is f32).
pub fn gemm_nt(x: &[f32], w: WeightView<'_>, y: &mut [f32], m: usize, k: usize, n: usize) {
    match w {
        WeightView::F32(w) => gemm_nt_f32(x, w, y, m, k, n),
        WeightView::Bf16(w) => gemm_nt_bf16(x, w, y, m, k, n),
    }
}

fn gemm_nt_bf16(x: &[f32], w: &[u16], y: &mut [f32], m: usize, k: usize, n: usize) {
    assert!(x.len() >= m * k && w.len() >= n * k && y.len() >= m * n);
    let chunk = col_chunk(n);
    let yp = SendPtr(y.as_mut_ptr());
    (0..n.div_ceil(chunk)).into_par_iter().for_each(|c| {
        let j0 = c * chunk;
        let nj = chunk.min(n - j0);
        let yp = yp;
        let mut buf = vec![0.0f32; BF16_TILE.min(nj) * k];
        let mut s0 = 0;
        while s0 < nj {
            let ns = BF16_TILE.min(nj - s0);
            for (b, &v) in buf[..ns * k].iter_mut().zip(&w[(j0 + s0) * k..(j0 + s0 + ns) * k]) { *b = bf16_to_f32(v); }
            unsafe {
                matrixmultiply::sgemm(
                    m, k, ns, 1.0,
                    x.as_ptr(), k as isize, 1,
                    buf.as_ptr(), 1, k as isize,
                    0.0,
                    yp.0.add(j0 + s0), n as isize, 1,
                );
            }
            s0 += ns;
        }
    });
}

fn gemm_nt_f32(x: &[f32], w: &[f32], y: &mut [f32], m: usize, k: usize, n: usize) {
    assert!(x.len() >= m * k && w.len() >= n * k && y.len() >= m * n);
    if m >= 64 && DEVICE_GEMM.load(std::sync::atomic::Ordering::Relaxed) {
        modgrad_device::backend::ops::matmul_nt(&x[..m * k], &w[..n * k], &mut y[..m * n], None, m, k, n)
            .expect("device matmul_nt");
        return;
    }
    let yp = SendPtr(y.as_mut_ptr());
    par_tiles(m, n, |i0, mi, j0, nj| {
        let yp = yp;
        // B = w^T restricted to rows j0..j0+nj of w: B[p, j] = w[(j0+j)*k + p].
        unsafe {
            matrixmultiply::sgemm(
                mi, k, nj, 1.0,
                x.as_ptr().add(i0 * k), k as isize, 1,
                w.as_ptr().add(j0 * k), 1, k as isize,
                0.0,
                yp.0.add(i0 * n + j0), n as isize, 1,
            );
        }
    });
}

/// `dx[m×k] (+)= dy[m×n] @ w[n×k]` — the input gradient of `y = x @ w^T`.
/// `accumulate = true` adds into `dx`. `w` f32 or bf16 (widened per tile).
pub fn gemm_nn(dy: &[f32], w: WeightView<'_>, dx: &mut [f32], m: usize, n: usize, k: usize, accumulate: bool) {
    match w {
        WeightView::F32(w) => gemm_nn_f32(dy, w, dx, m, n, k, accumulate),
        WeightView::Bf16(w) => gemm_nn_bf16(dy, w, dx, m, n, k, accumulate),
    }
}

fn gemm_nn_bf16(dy: &[f32], w: &[u16], dx: &mut [f32], m: usize, n: usize, k: usize, accumulate: bool) {
    assert!(dy.len() >= m * n && w.len() >= n * k && dx.len() >= m * k);
    let chunk = col_chunk(k);
    let xp = SendPtr(dx.as_mut_ptr());
    let beta = if accumulate { 1.0 } else { 0.0 };
    (0..k.div_ceil(chunk)).into_par_iter().for_each(|c| {
        let p0 = c * chunk;
        let np = chunk.min(k - p0);
        let xp = xp;
        let mut buf = vec![0.0f32; n * BF16_TILE.min(np)];
        let mut s0 = 0;
        while s0 < np {
            let ns = BF16_TILE.min(np - s0);
            // buf[r × ns] = w[r, p0+s0 .. p0+s0+ns], widened.
            for r in 0..n {
                let src = &w[r * k + p0 + s0..r * k + p0 + s0 + ns];
                for (b, &v) in buf[r * ns..(r + 1) * ns].iter_mut().zip(src) { *b = bf16_to_f32(v); }
            }
            unsafe {
                matrixmultiply::sgemm(
                    m, n, ns, 1.0,
                    dy.as_ptr(), n as isize, 1,
                    buf.as_ptr(), ns as isize, 1,
                    beta,
                    xp.0.add(p0 + s0), k as isize, 1,
                );
            }
            s0 += ns;
        }
    });
}

fn gemm_nn_f32(dy: &[f32], w: &[f32], dx: &mut [f32], m: usize, n: usize, k: usize, accumulate: bool) {
    assert!(dy.len() >= m * n && w.len() >= n * k && dx.len() >= m * k);
    let xp = SendPtr(dx.as_mut_ptr());
    let beta = if accumulate { 1.0 } else { 0.0 };
    par_tiles(m, k, |i0, mi, p0, np| {
        let xp = xp;
        unsafe {
            matrixmultiply::sgemm(
                mi, n, np, 1.0,
                dy.as_ptr().add(i0 * n), n as isize, 1,
                w.as_ptr().add(p0), k as isize, 1,
                beta,
                xp.0.add(i0 * k + p0), k as isize, 1,
            );
        }
    });
}

// ─── Segments ───────────────────────────────────────────────

/// A packed sequence: rows `[start, start+len)` of the activation matrix,
/// positions `0..len`.
#[derive(Debug, Clone, Copy)]
pub struct Segment {
    pub start: usize,
    pub len: usize,
}

/// One segment covering all `n` rows.
pub fn single_segment(n: usize) -> Vec<Segment> {
    vec![Segment { start: 0, len: n }]
}

/// Position of every row (`t + off` for row `start + t` of a segment),
/// `usize::MAX` for rows outside every segment.
fn row_positions(segs: &[Segment], t_rows: usize, off: usize) -> Vec<usize> {
    let mut pos = vec![usize::MAX; t_rows];
    for s in segs { for t in 0..s.len { pos[s.start + t] = t + off; } }
    pos
}

// ─── Saved activations ─────────────────────────────────────

/// Activations of one block forward, kept for [`TransformerBlock::backward_seq_input`].
#[derive(Default, Clone)]
pub struct BlockSaved {
    /// Block input `[T × D]`.
    pub x: Vec<f32>,
    /// Scaled (1/sqrt(hd)), RoPE'd queries `[T × Hq·hd]`.
    pub q: Vec<f32>,
    /// RoPE'd keys `[T × Hkv·hd]`.
    pub k: Vec<f32>,
    /// Values `[T × Hkv·hd]`.
    pub v: Vec<f32>,
    /// Softmax probabilities, per segment, per head, `[len × len]` lower-triangular.
    pub probs: Vec<Vec<f32>>,
    /// Hidden after the attention residual `[T × D]`.
    pub h_mid: Vec<f32>,
    /// MLP gate / up pre-activations `[T × F]`.
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    /// Memory-prefix keys after RoPE `[mem_n × Hkv·hd]` (empty without one).
    pub mem_k: Vec<f32>,
    /// Attention output before the output projection `[T × Hq·hd]` (for
    /// weight gradients).
    pub ctx: Vec<f32>,
    /// Memory-prefix rows (0 without one); probs rows are then `mem_n + len` wide.
    pub mem_n: usize,
}

fn check_llama_block(b: &TransformerBlock, lambdas: &ResidualLambdas) {
    assert!(!b.attn.uses_qk_norm(), "seq path: QK-norm models not supported");
    assert!(b.swiglu.is_some() && b.attn_norm_scale.is_some() && b.mlp_norm_scale.is_some(),
        "seq path: block needs with_llama_parts()");
    assert!(b.value_embed.is_none() && b.attn.sink_bias.is_none(),
        "seq path: value embeds / sinks not supported");
    assert_eq!(lambdas.x0[b.layer_idx.get()], 0.0, "seq path: x0 lambda must be 0");
}

/// Memory keys/values prepended to one layer's attention: every query row
/// attends to all `n` memory rows (no causal mask over memory) and to its
/// own causal context, under one softmax. Shapes `[n × n_kv_heads·head_dim]`.
/// Inference only; valid only on a NoPE layer (stored keys carry no position).
#[derive(Clone, Copy)]
pub struct MemKv<'a> { pub keys: &'a [f32], pub values: &'a [f32], pub n: usize }

/// Per-layer memory K/V placed as a virtual prefix (ctm-lm.md §14): its rows
/// sit at positions `0..n` (RoPE layers rotate the keys there) and every
/// segment's rows shift to positions `n..`; all memory rows are visible to
/// every query, the segment's own rows causally, under one softmax. Keys
/// before RoPE, `[n × n_kv_heads·head_dim]`. Works on RoPE and NoPE layers
/// and has a backward ([`TransformerBlock::backward_seq_input_prefix`]).
#[derive(Clone, Copy)]
pub struct MemPrefix<'a> {
    pub keys: &'a [f32], pub values: &'a [f32], pub n: usize,
    /// Added to every query's attention logit for the memory rows (a gate:
    /// negative values make the memory quieter; 0 = plain prefix).
    pub bias: f32,
}

#[derive(Clone, Copy)]
enum Mem<'a> { None, Kv(MemKv<'a>), Prefix(MemPrefix<'a>) }

/// A layer's K/V for the processed rows (`[rows × n_kv_heads·head_dim]`),
/// after RoPE where the layer applies it.
#[derive(Default, Clone)]
pub struct KvCapture { pub keys: Vec<f32>, pub values: Vec<f32>, pub rows: usize }

impl TransformerBlock {
    /// Forward this block over packed rows `h` (`[T × D]`, in place).
    /// When `save` is `Some`, records what [`Self::backward_seq_input`] needs.
    pub fn forward_seq(
        &self,
        h: &mut [f32],
        segs: &[Segment],
        rope: &RotaryEmbedding,
        lambdas: &ResidualLambdas,
        save: Option<&mut BlockSaved>,
    ) {
        self.forward_seq_mem(h, segs, rope, lambdas, None, None, save)
    }

    /// [`Self::forward_seq`] with this block's entries of `ov` added to its
    /// weights. `ov = None` is exactly `forward_seq`.
    pub fn forward_seq_overlaid(
        &self,
        h: &mut [f32],
        segs: &[Segment],
        rope: &RotaryEmbedding,
        lambdas: &ResidualLambdas,
        ov: Option<&WeightOverlay>,
        save: Option<&mut BlockSaved>,
    ) {
        self.forward_impl(h, segs, rope, lambdas, Mem::None, None, save, ov)
    }

    /// [`Self::forward_seq`] with optional memory K/V prepended to attention
    /// and optional capture of this layer's K/V. `mem = None, capture = None`
    /// is exactly `forward_seq`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_seq_mem(
        &self,
        h: &mut [f32],
        segs: &[Segment],
        rope: &RotaryEmbedding,
        lambdas: &ResidualLambdas,
        mem: Option<MemKv<'_>>,
        capture: Option<&mut KvCapture>,
        save: Option<&mut BlockSaved>,
    ) {
        self.forward_seq_mem_overlaid(h, segs, rope, lambdas, mem, capture, None, save)
    }

    /// [`Self::forward_seq_mem`] with this block's entries of `ov` added to
    /// its weights.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_seq_mem_overlaid(
        &self,
        h: &mut [f32],
        segs: &[Segment],
        rope: &RotaryEmbedding,
        lambdas: &ResidualLambdas,
        mem: Option<MemKv<'_>>,
        capture: Option<&mut KvCapture>,
        ov: Option<&WeightOverlay>,
        save: Option<&mut BlockSaved>,
    ) {
        if let Some(m) = &mem {
            assert!(!self.attn.use_rope, "memory K/V injected into a RoPE layer (layer {}): \
                stored keys carry no position; use a NoPE layer", self.layer_idx.get());
            assert!(save.is_none(), "memory K/V is inference-only (no backward)");
            let kvd = self.attn.head_dims().1 * self.attn.head_dims().2;
            assert_eq!(m.keys.len(), m.n * kvd, "MemKv keys shape");
            assert_eq!(m.values.len(), m.n * kvd, "MemKv values shape");
        }
        let m = match mem { Some(m) => Mem::Kv(m), None => Mem::None };
        self.forward_impl(h, segs, rope, lambdas, m, capture, save, ov)
    }

    /// [`Self::forward_seq`] with a memory prefix ([`MemPrefix`]). `save`
    /// records what [`Self::backward_seq_input_prefix`] needs.
    pub fn forward_seq_prefix(
        &self,
        h: &mut [f32],
        segs: &[Segment],
        rope: &RotaryEmbedding,
        lambdas: &ResidualLambdas,
        mem: MemPrefix<'_>,
        save: Option<&mut BlockSaved>,
    ) {
        self.forward_seq_prefix_overlaid(h, segs, rope, lambdas, mem, None, save)
    }

    /// [`Self::forward_seq_prefix`] with this block's entries of `ov` added
    /// to its weights.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_seq_prefix_overlaid(
        &self,
        h: &mut [f32],
        segs: &[Segment],
        rope: &RotaryEmbedding,
        lambdas: &ResidualLambdas,
        mem: MemPrefix<'_>,
        ov: Option<&WeightOverlay>,
        save: Option<&mut BlockSaved>,
    ) {
        assert!(ov.is_none() || save.is_none(), "an overlaid memory-prefix forward has no backward");
        let kvd = self.attn.head_dims().1 * self.attn.head_dims().2;
        assert_eq!(mem.keys.len(), mem.n * kvd, "MemPrefix keys shape");
        assert_eq!(mem.values.len(), mem.n * kvd, "MemPrefix values shape");
        assert!(segs.iter().all(|s| mem.n + s.len <= rope.max_seq_len()), "memory prefix + segment exceed max_seq_len");
        self.forward_impl(h, segs, rope, lambdas, if mem.n == 0 { Mem::None } else { Mem::Prefix(mem) }, None, save, ov)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_impl(
        &self,
        h: &mut [f32],
        segs: &[Segment],
        rope: &RotaryEmbedding,
        lambdas: &ResidualLambdas,
        mem: Mem<'_>,
        capture: Option<&mut KvCapture>,
        save: Option<&mut BlockSaved>,
        ov: Option<&WeightOverlay>,
    ) {
        check_llama_block(self, lambdas);
        let off = match mem { Mem::Prefix(m) => m.n, _ => 0 };
        let li = self.layer_idx.get();
        let r = lambdas.resid[li];
        let (nh, nkv, hd) = self.attn.head_dims();
        let d = self.attn.weights.wq.cols;
        let t_rows = h.len() / d;
        let qd = nh * hd;
        let kvd = nkv * hd;
        let eps = self.norm_eps();
        let g1 = self.attn_norm_scale.as_ref().unwrap();
        let g2 = self.mlp_norm_scale.as_ref().unwrap();
        let mlp = self.swiglu.as_ref().unwrap();
        let f = mlp.weights.gate.rows;
        let w = &self.attn.weights;
        let dw = |p: Proj| ov.and_then(|o| o.get(li, p));

        // ── attention ──
        let x_in = if save.is_some() { h.to_vec() } else { Vec::new() };
        let mut n1 = vec![0.0f32; t_rows * d];
        n1.par_chunks_mut(d).zip(h.par_chunks(d)).for_each(|(o, x)| scaled_rms(x, g1, o, eps));
        let mut q = vec![0.0f32; t_rows * qd];
        let mut k = vec![0.0f32; t_rows * kvd];
        let mut v = vec![0.0f32; t_rows * kvd];
        gemm_nt_ov(&n1, &w.wq, dw(Proj::Wq), &mut q, t_rows, d, qd);
        gemm_nt_ov(&n1, &w.wk, dw(Proj::Wk), &mut k, t_rows, d, kvd);
        gemm_nt_ov(&n1, &w.wv, dw(Proj::Wv), &mut v, t_rows, d, kvd);
        drop(n1);
        // Applied on every layer, before RoPE (a rotation, so it commutes).
        let scale = query_scale(hd);
        let pos = row_positions(segs, t_rows, off);
        let use_rope = self.attn.use_rope;
        q.par_chunks_mut(qd).zip(pos.par_iter()).for_each(|(qr, &p)| {
            for v in qr.iter_mut() { *v *= scale; }
            if use_rope && p != usize::MAX { for hh in 0..nh { rope.apply(&mut qr[hh * hd..(hh + 1) * hd], p); } }
        });
        if use_rope {
            k.par_chunks_mut(kvd).zip(pos.par_iter()).for_each(|(kr, &p)| {
                if p != usize::MAX { for hh in 0..nkv { rope.apply(&mut kr[hh * hd..(hh + 1) * hd], p); } }
            });
        }
        if let Some(c) = capture {
            *c = KvCapture { keys: k.clone(), values: v.clone(), rows: t_rows };
        }
        // Memory-prefix keys at positions 0..n.
        let mem_k: Vec<f32> = match mem {
            Mem::Prefix(m) => {
                let mut mk = m.keys.to_vec();
                if self.attn.use_rope {
                    for j in 0..m.n { for hh in 0..nkv { rope.apply(&mut mk[j * kvd + hh * hd..j * kvd + (hh + 1) * hd], j); } }
                }
                mk
            }
            _ => Vec::new(),
        };
        let mut ctx = vec![0.0f32; t_rows * qd];
        let probs = match mem {
            Mem::None => attn_forward(&q, &k, &v, &mut ctx, segs, nh, nkv, hd),
            Mem::Kv(m) => { attn_forward_mem(&q, &k, &v, &mut ctx, segs, nh, nkv, hd, m); Vec::new() }
            Mem::Prefix(m) => attn_forward_prefix(&q, &k, &v, &mem_k, m.values, m.n, m.bias, &mut ctx, segs, nh, nkv, hd),
        };
        let mut attn_out = vec![0.0f32; t_rows * d];
        gemm_nt_ov(&ctx, &w.wo, dw(Proj::Wo), &mut attn_out, t_rows, qd, d);
        let ctx = if save.is_some() { ctx } else { Vec::new() };
        h.par_iter_mut().zip(attn_out.par_iter()).for_each(|(hv, a)| *hv += r * a);
        drop(attn_out);

        // ── MLP ──
        let h_mid = if save.is_some() { h.to_vec() } else { Vec::new() };
        let mut n2 = vec![0.0f32; t_rows * d];
        n2.par_chunks_mut(d).zip(h.par_chunks(d)).for_each(|(o, x)| scaled_rms(x, g2, o, eps));
        let mut gate = vec![0.0f32; t_rows * f];
        let mut up = vec![0.0f32; t_rows * f];
        gemm_nt_ov(&n2, &mlp.weights.gate, dw(Proj::Gate), &mut gate, t_rows, d, f);
        gemm_nt_ov(&n2, &mlp.weights.up, dw(Proj::Up), &mut up, t_rows, d, f);
        drop(n2);
        let mut act = vec![0.0f32; t_rows * f];
        act.par_iter_mut().zip(gate.par_iter().zip(up.par_iter()))
            .for_each(|(a, (&g, &u))| *a = (g / (1.0 + (-g).exp())) * u);
        let mut mlp_out = vec![0.0f32; t_rows * d];
        gemm_nt_ov(&act, &mlp.weights.down, dw(Proj::Down), &mut mlp_out, t_rows, f, d);
        h.par_iter_mut().zip(mlp_out.par_iter()).for_each(|(hv, m)| *hv += r * m);

        if let Some(sv) = save {
            *sv = BlockSaved { x: x_in, q, k, v, probs, h_mid, gate, up, mem_n: off, mem_k, ctx };
        }
    }

    /// Back-propagate `dh` (gradient w.r.t. this block's output, `[T × D]`)
    /// to the gradient w.r.t. its input, in place. Frozen weights: no weight
    /// gradients are computed.
    pub fn backward_seq_input(
        &self,
        dh: &mut [f32],
        saved: &BlockSaved,
        segs: &[Segment],
        rope: &RotaryEmbedding,
        lambdas: &ResidualLambdas,
    ) {
        assert_eq!(saved.mem_n, 0, "saved with a memory prefix: use backward_seq_input_prefix");
        self.backward_impl(dh, saved, segs, rope, lambdas, None, None, None);
    }

    /// [`Self::backward_seq_input`] that also accumulates this block's
    /// weight gradients into `grads` (no memory prefix).
    pub fn backward_seq_weights(
        &self,
        dh: &mut [f32],
        saved: &BlockSaved,
        segs: &[Segment],
        rope: &RotaryEmbedding,
        lambdas: &ResidualLambdas,
        grads: &mut BlockGrads,
    ) {
        self.backward_seq_weights_overlaid(dh, saved, segs, rope, lambdas, None, grads)
    }

    /// [`Self::backward_seq_weights`] through `W + ΔW` for a forward run with
    /// [`Self::forward_seq_overlaid`] and the same `ov`. The weight gradients
    /// are wrt `W + ΔW`, hence also wrt ΔW.
    #[allow(clippy::too_many_arguments)]
    pub fn backward_seq_weights_overlaid(
        &self,
        dh: &mut [f32],
        saved: &BlockSaved,
        segs: &[Segment],
        rope: &RotaryEmbedding,
        lambdas: &ResidualLambdas,
        ov: Option<&WeightOverlay>,
        grads: &mut BlockGrads,
    ) {
        assert_eq!(saved.mem_n, 0, "weight gradients with a memory prefix are not supported");
        self.backward_impl(dh, saved, segs, rope, lambdas, None, Some(grads), ov);
    }

    /// [`Self::backward_seq_input`] for a forward with a memory prefix:
    /// also returns the gradient w.r.t. the prefix keys (before RoPE) and
    /// values, summed over segments. `mem_values` are the forward's values.
    pub fn backward_seq_input_prefix(
        &self,
        dh: &mut [f32],
        saved: &BlockSaved,
        segs: &[Segment],
        rope: &RotaryEmbedding,
        lambdas: &ResidualLambdas,
        mem_values: &[f32],
    ) -> (Vec<f32>, Vec<f32>) {
        assert!(saved.mem_n > 0, "saved without a memory prefix");
        let (dk, dv, _) = self.backward_impl(dh, saved, segs, rope, lambdas, Some(mem_values), None, None).expect("prefix grads");
        (dk, dv)
    }

    /// [`Self::backward_seq_input_prefix`] that also returns the gradient
    /// w.r.t. the forward's memory logit bias (`MemPrefix::bias`).
    pub fn backward_seq_input_prefix_bias(
        &self,
        dh: &mut [f32],
        saved: &BlockSaved,
        segs: &[Segment],
        rope: &RotaryEmbedding,
        lambdas: &ResidualLambdas,
        mem_values: &[f32],
    ) -> (Vec<f32>, Vec<f32>, f32) {
        assert!(saved.mem_n > 0, "saved without a memory prefix");
        self.backward_impl(dh, saved, segs, rope, lambdas, Some(mem_values), None, None).expect("prefix grads")
    }

    fn backward_impl(
        &self,
        dh: &mut [f32],
        saved: &BlockSaved,
        segs: &[Segment],
        rope: &RotaryEmbedding,
        lambdas: &ResidualLambdas,
        mem_values: Option<&[f32]>,
        mut grads: Option<&mut BlockGrads>,
        ov: Option<&WeightOverlay>,
    ) -> Option<(Vec<f32>, Vec<f32>, f32)> {
        check_llama_block(self, lambdas);
        let off = saved.mem_n;
        let li = self.layer_idx.get();
        let r = lambdas.resid[li];
        let (nh, nkv, hd) = self.attn.head_dims();
        let d = self.attn.weights.wq.cols;
        let t_rows = saved.x.len() / d;
        let qd = nh * hd;
        let kvd = nkv * hd;
        let eps = self.norm_eps();
        let g1 = self.attn_norm_scale.as_ref().unwrap();
        let g2 = self.mlp_norm_scale.as_ref().unwrap();
        let mlp = self.swiglu.as_ref().unwrap();
        let f = mlp.weights.gate.rows;
        let w = &self.attn.weights;
        let dw = |p: Proj| ov.and_then(|o| o.get(li, p));

        // ── MLP backward: h2 = h1 + r * down(silu(gate) * up) ──
        let d_out: Vec<f32> = dh.par_iter().map(|v| r * v).collect();
        let mut d_act = vec![0.0f32; t_rows * f];
        gemm_nn_ov(&d_out, &mlp.weights.down, dw(Proj::Down), &mut d_act, t_rows, d, f, false);
        if let Some(g) = grads.as_deref_mut() {
            let act: Vec<f32> = saved.gate.par_iter().zip(saved.up.par_iter()).map(|(&gv, &u)| gv / (1.0 + (-gv).exp()) * u).collect();
            gemm_tn_acc(&d_out, &act, &mut g.down, t_rows, d, f);
        }
        drop(d_out);
        let mut d_gate = vec![0.0f32; t_rows * f];
        // d_act becomes d_up in place.
        d_gate.par_iter_mut().zip(d_act.par_iter_mut())
            .zip(saved.gate.par_iter().zip(saved.up.par_iter()))
            .for_each(|((dg, da), (&g, &u))| {
                let sg = 1.0 / (1.0 + (-g).exp());
                let silu = g * sg;
                *dg = *da * u * sg * (1.0 + g * (1.0 - sg));
                *da *= silu;
            });
        let mut d_n2 = vec![0.0f32; t_rows * d];
        gemm_nn_ov(&d_gate, &mlp.weights.gate, dw(Proj::Gate), &mut d_n2, t_rows, f, d, false);
        gemm_nn_ov(&d_act, &mlp.weights.up, dw(Proj::Up), &mut d_n2, t_rows, f, d, true);
        if let Some(g) = grads.as_deref_mut() {
            let mut n2 = vec![0.0f32; t_rows * d];
            n2.par_chunks_mut(d).zip(saved.h_mid.par_chunks(d)).for_each(|(o, x)| scaled_rms(x, g2, o, eps));
            gemm_tn_acc(&d_gate, &n2, &mut g.gate, t_rows, f, d);
            gemm_tn_acc(&d_act, &n2, &mut g.up, t_rows, f, d);
        }
        drop(d_gate);
        drop(d_act);
        rms_backward_add(&d_n2, &saved.h_mid, g2, dh, d, eps, grads.as_deref_mut().map(|g| &mut g.mlp_norm[..]));

        // ── attention backward: h1 = x + r * o_proj(attn(rms(x))) ──
        let d_attn_out: Vec<f32> = dh.par_iter().map(|v| r * v).collect();
        let mut d_ctx = vec![0.0f32; t_rows * qd];
        gemm_nn_ov(&d_attn_out, &w.wo, dw(Proj::Wo), &mut d_ctx, t_rows, d, qd, false);
        if let Some(g) = grads.as_deref_mut() {
            assert_eq!(saved.ctx.len(), t_rows * qd, "weight gradients need a forward that saved ctx");
            gemm_tn_acc(&d_attn_out, &saved.ctx, &mut g.wo, t_rows, d, qd);
        }
        drop(d_attn_out);
        let mut dq = vec![0.0f32; t_rows * qd];
        let mut dk = vec![0.0f32; t_rows * kvd];
        let mut dv = vec![0.0f32; t_rows * kvd];
        let mut mem_grads = None;
        match mem_values {
            None => attn_backward(&saved.q, &saved.k, &saved.v, &saved.probs, &d_ctx,
                &mut dq, &mut dk, &mut dv, segs, nh, nkv, hd),
            Some(mv) => {
                let (mut dmk, dmv, dbias) = attn_backward_prefix(&saved.q, &saved.k, &saved.v, &saved.mem_k, mv, off,
                    &saved.probs, &d_ctx, &mut dq, &mut dk, &mut dv, segs, nh, nkv, hd);
                if self.attn.use_rope {
                    let half = hd / 2;
                    let mut tmp = vec![0.0f32; hd];
                    for j in 0..off {
                        let (cos, sin) = (rope.cos_at(j), rope.sin_at(j));
                        for hh in 0..nkv {
                            let sl = &mut dmk[j * kvd + hh * hd..j * kvd + (hh + 1) * hd];
                            backward_rope(sl, cos, sin, &mut tmp, half);
                            sl.copy_from_slice(&tmp);
                        }
                    }
                }
                mem_grads = Some((dmk, dmv, dbias));
            }
        }
        drop(d_ctx);
        // Undo RoPE (orthogonal → transpose) and the 1/sqrt(hd) query scale.
        let scale = query_scale(hd); // same constant as the forward
        let pos = row_positions(segs, t_rows, off);
        let use_rope = self.attn.use_rope;
        let unrope = |x: &mut [f32], heads: usize, p: usize| {
            let half = hd / 2;
            let (cos, sin) = (rope.cos_at(p), rope.sin_at(p));
            let mut tmp = vec![0.0f32; hd];
            for hh in 0..heads {
                let sl = &mut x[hh * hd..(hh + 1) * hd];
                backward_rope(sl, cos, sin, &mut tmp, half);
                sl.copy_from_slice(&tmp);
            }
        };
        dq.par_chunks_mut(qd).zip(pos.par_iter()).for_each(|(x, &p)| {
            if use_rope && p != usize::MAX { unrope(x, nh, p); }
            for v in x.iter_mut() { *v *= scale; }
        });
        if use_rope {
            dk.par_chunks_mut(kvd).zip(pos.par_iter()).for_each(|(x, &p)| if p != usize::MAX { unrope(x, nkv, p) });
        }
        if let Some(g) = grads.as_deref_mut() {
            let mut n1 = vec![0.0f32; t_rows * d];
            n1.par_chunks_mut(d).zip(saved.x.par_chunks(d)).for_each(|(o, x)| scaled_rms(x, g1, o, eps));
            gemm_tn_acc(&dq, &n1, &mut g.wq, t_rows, qd, d);
            gemm_tn_acc(&dk, &n1, &mut g.wk, t_rows, kvd, d);
            gemm_tn_acc(&dv, &n1, &mut g.wv, t_rows, kvd, d);
        }
        let mut d_n1 = vec![0.0f32; t_rows * d];
        gemm_nn_ov(&dq, &w.wq, dw(Proj::Wq), &mut d_n1, t_rows, qd, d, false);
        gemm_nn_ov(&dk, &w.wk, dw(Proj::Wk), &mut d_n1, t_rows, kvd, d, true);
        gemm_nn_ov(&dv, &w.wv, dw(Proj::Wv), &mut d_n1, t_rows, kvd, d, true);
        rms_backward_add(&d_n1, &saved.x, g1, dh, d, eps, grads.map(|g| &mut g.attn_norm[..]));
        mem_grads
    }
}

/// `dx += rms_backward(d_n, x; g)` row by row (reuses
/// `train::backward_scaled_rms_norm`); the gain's gradient is added to
/// `d_gain` when given.
fn rms_backward_add(d_n: &[f32], x: &[f32], g: &[f32], dx: &mut [f32], d: usize, eps: f32, d_gain: Option<&mut [f32]>) {
    let dg: Vec<f32> = dx.par_chunks_mut(d).zip(d_n.par_chunks(d).zip(x.par_chunks(d)))
        .fold(|| (vec![0.0f32; d], vec![0.0f32; d]), |(mut tmp, mut d_scale), (dxr, (dnr, xr))| {
            backward_scaled_rms_norm(dnr, xr, g, &mut tmp, &mut d_scale, eps);
            for (a, b) in dxr.iter_mut().zip(&tmp) { *a += b; }
            (tmp, d_scale)
        })
        .map(|(_, d_scale)| d_scale)
        .reduce(|| vec![0.0f32; d], |mut a, b| { for (x, y) in a.iter_mut().zip(&b) { *x += y; } a });
    if let Some(out) = d_gain { for (o, v) in out.iter_mut().zip(&dg) { *o += v; } }
}

/// `dw[n × k] += dyᵀ x` for `dy [m × n]`, `x [m × k]` (weight gradient of
/// `y = x · wᵀ`). Parallel over disjoint tiles of `dw`; each tile sums over
/// all `m` rows itself, so no cross-thread reduction.
pub fn gemm_tn_acc(dy: &[f32], x: &[f32], dw: &mut [f32], m: usize, n: usize, k: usize) {
    assert!(dy.len() >= m * n && x.len() >= m * k && dw.len() >= n * k);
    let wp = SendPtr(dw.as_mut_ptr());
    par_tiles(n, k, |j0, nj, p0, np| {
        let wp = wp;
        unsafe {
            matrixmultiply::sgemm(
                nj, m, np, 1.0,
                dy.as_ptr().add(j0), 1, n as isize,
                x.as_ptr().add(p0), k as isize, 1,
                1.0,
                wp.0.add(j0 * k + p0), k as isize, 1,
            );
        }
    });
}

/// Serial reference for [`gemm_tn_acc`] (one sgemm call).
#[doc(hidden)]
pub fn gemm_tn_acc_serial(dy: &[f32], x: &[f32], dw: &mut [f32], m: usize, n: usize, k: usize) {
    assert!(dy.len() >= m * n && x.len() >= m * k && dw.len() >= n * k);
    unsafe {
        matrixmultiply::sgemm(
            n, m, k, 1.0,
            dy.as_ptr(), 1, n as isize,
            x.as_ptr(), k as isize, 1,
            1.0,
            dw.as_mut_ptr(), k as isize, 1,
        );
    }
}

/// Weight gradients of one Llama-family block, laid out as its weights.
#[derive(Debug, Clone, Default)]
pub struct BlockGrads {
    pub wq: Vec<f32>, pub wk: Vec<f32>, pub wv: Vec<f32>, pub wo: Vec<f32>,
    pub gate: Vec<f32>, pub up: Vec<f32>, pub down: Vec<f32>,
    pub attn_norm: Vec<f32>, pub mlp_norm: Vec<f32>,
}

impl BlockGrads {
    pub fn zeros(b: &TransformerBlock) -> Self {
        let w = &b.attn.weights;
        let m = &b.swiglu.as_ref().expect("llama block").weights;
        let z = |n: usize| vec![0.0f32; n];
        BlockGrads {
            wq: z(w.wq.rows * w.wq.cols), wk: z(w.wk.rows * w.wk.cols), wv: z(w.wv.rows * w.wv.cols), wo: z(w.wo.rows * w.wo.cols),
            gate: z(m.gate.rows * m.gate.cols), up: z(m.up.rows * m.up.cols), down: z(m.down.rows * m.down.cols),
            attn_norm: z(w.wq.cols), mlp_norm: z(w.wq.cols),
        }
    }
    /// The gradient of projection `p`, laid out as its weight.
    pub fn proj(&self, p: Proj) -> &[f32] {
        match p {
            Proj::Wq => &self.wq, Proj::Wk => &self.wk, Proj::Wv => &self.wv, Proj::Wo => &self.wo,
            Proj::Gate => &self.gate, Proj::Up => &self.up, Proj::Down => &self.down,
        }
    }
    fn parts(&self) -> [&Vec<f32>; 9] { [&self.wq, &self.wk, &self.wv, &self.wo, &self.gate, &self.up, &self.down, &self.attn_norm, &self.mlp_norm] }
}

/// Gradients of every trainable weight of a Llama-family model. With tied
/// embeddings the LM head's gradient is folded into `embed`.
#[derive(Debug, Clone)]
pub struct ModelGrads { pub embed: Vec<f32>, pub lm_head: Option<Vec<f32>>, pub final_norm: Vec<f32>, pub blocks: Vec<BlockGrads> }

impl ModelGrads {
    /// Every gradient buffer, in [`GptModel::params_mut`] order.
    pub fn parts(&self) -> Vec<&Vec<f32>> {
        let mut v: Vec<&Vec<f32>> = vec![&self.embed];
        if let Some(h) = &self.lm_head { v.push(h); }
        v.push(&self.final_norm);
        for b in &self.blocks { v.extend(b.parts()); }
        v
    }
    fn parts_mut(&mut self) -> Vec<&mut Vec<f32>> {
        let mut v: Vec<&mut Vec<f32>> = vec![&mut self.embed];
        if let Some(h) = &mut self.lm_head { v.push(h); }
        v.push(&mut self.final_norm);
        for b in &mut self.blocks {
            v.extend([&mut b.wq, &mut b.wk, &mut b.wv, &mut b.wo, &mut b.gate, &mut b.up, &mut b.down, &mut b.attn_norm, &mut b.mlp_norm]);
        }
        v
    }
    pub fn add(&mut self, o: &ModelGrads) {
        for (a, b) in self.parts_mut().into_iter().zip(o.parts()) { a.par_iter_mut().zip(b.par_iter()).for_each(|(x, y)| *x += y); }
    }
}

/// Causal GQA attention over packed segments. `q` is pre-scaled.
/// Returns softmax probs per (segment, head) as `[len × len]`.
/// One layer's cache of past keys/values (`[rows × n_kv_heads·head_dim]`,
/// keys post-RoPE at their own positions) for incremental decoding.
#[derive(Default, Clone)]
pub struct LayerCache {
    pub keys: Vec<f32>,
    pub values: Vec<f32>,
    pub rows: usize,
    /// Absolute position of the next token. Equals `rows` until rows are
    /// evicted; RoPE positions keep counting from here.
    pub next_pos: usize,
    /// Attention mass each cached row has received (summed over heads and
    /// queries), for heavy-hitter retention.
    pub mass: Vec<f32>,
}

impl LayerCache {
    /// Keep only rows `keep` (ascending), dropping the rest. Positions of
    /// later tokens are unaffected (`next_pos` doesn't move).
    pub fn retain_rows(&mut self, keep: &[usize], kvd: usize) {
        debug_assert!(keep.windows(2).all(|w| w[0] < w[1]) && keep.last().map_or(true, |&l| l < self.rows));
        let pick = |src: &[f32]| keep.iter().flat_map(|&r| src[r * kvd..(r + 1) * kvd].iter().copied()).collect::<Vec<f32>>();
        self.keys = pick(&self.keys);
        self.values = pick(&self.values);
        self.mass = keep.iter().map(|&r| self.mass[r]).collect();
        self.rows = keep.len();
    }
}

impl TransformerBlock {
    /// Incremental forward of new rows `h` (`[n × D]`, in place) that follow
    /// `cache.rows` earlier tokens of one sequence: new row `t` (absolute
    /// position `cache.rows + t`) attends to optional `mem` rows, every cached
    /// row and new rows `≤ t`. Appends the new K/V to `cache`. Inference only.
    /// Equals `forward_seq` over the whole sequence (tested).
    pub fn forward_incremental(&self, h: &mut [f32], rope: &RotaryEmbedding, lambdas: &ResidualLambdas,
                               cache: &mut LayerCache, mem: Option<MemKv<'_>>) {
        check_llama_block(self, lambdas);
        if mem.is_some() {
            assert!(!self.attn.use_rope, "memory K/V injected into a RoPE layer (layer {})", self.layer_idx.get());
        }
        let li = self.layer_idx.get();
        let r = lambdas.resid[li];
        let (nh, nkv, hd) = self.attn.head_dims();
        let d = self.attn.weights.wq.cols;
        let n = h.len() / d;
        let (qd, kvd) = (nh * hd, nkv * hd);
        let eps = self.norm_eps();
        let g1 = self.attn_norm_scale.as_ref().unwrap();
        let g2 = self.mlp_norm_scale.as_ref().unwrap();
        let mlp = self.swiglu.as_ref().unwrap();
        let f = mlp.weights.gate.rows;
        let w = &self.attn.weights;
        let mut n1 = vec![0.0f32; n * d];
        n1.par_chunks_mut(d).zip(h.par_chunks(d)).for_each(|(o, x)| scaled_rms(x, g1, o, eps));
        let mut q = vec![0.0f32; n * qd];
        let mut k = vec![0.0f32; n * kvd];
        let mut v = vec![0.0f32; n * kvd];
        gemm_nt_w(&n1, &w.wq, &mut q, n, d, qd);
        gemm_nt_w(&n1, &w.wk, &mut k, n, d, kvd);
        gemm_nt_w(&n1, &w.wv, &mut v, n, d, kvd);
        let scale = query_scale(hd);
        for x in q.iter_mut() { *x *= scale; }
        let p0 = cache.next_pos;
        let r0 = cache.rows;
        if self.attn.use_rope {
            for t in 0..n {
                for hh in 0..nh { rope.apply(&mut q[t * qd + hh * hd..t * qd + (hh + 1) * hd], p0 + t); }
                for hh in 0..nkv { rope.apply(&mut k[t * kvd + hh * hd..t * kvd + (hh + 1) * hd], p0 + t); }
            }
        }
        cache.keys.extend_from_slice(&k);
        cache.values.extend_from_slice(&v);
        cache.rows += n;
        cache.next_pos += n;
        cache.mass.resize(cache.rows, 0.0);
        let (mk, mv, mn) = match mem { Some(m) => (m.keys, m.values, m.n), None => (&[][..], &[][..], 0) };
        let mut ctx = vec![0.0f32; n * qd];
        let masses: Vec<Vec<f32>> = ctx.par_chunks_mut(qd).enumerate().map(|(t, crow)| {
            let visible = r0 + t + 1;
            let mut mass = vec![0.0f32; visible];
            let mut row = vec![0.0f32; mn + visible];
            for hq in 0..nh {
                let kvh = hq / (nh / nkv);
                let qr = &q[t * qd + hq * hd..][..hd];
                let mut mx = f32::NEG_INFINITY;
                for j in 0..mn {
                    let dot: f32 = qr.iter().zip(&mk[j * kvd + kvh * hd..][..hd]).map(|(a, b)| a * b).sum();
                    row[j] = dot; mx = mx.max(dot);
                }
                for u in 0..visible {
                    let dot: f32 = qr.iter().zip(&cache.keys[u * kvd + kvh * hd..][..hd]).map(|(a, b)| a * b).sum();
                    row[mn + u] = dot; mx = mx.max(dot);
                }
                let mut sum = 0.0f32;
                for x in row.iter_mut() { *x = (*x - mx).exp(); sum += *x; }
                let inv = 1.0 / sum;
                let o = &mut crow[hq * hd..(hq + 1) * hd];
                o.iter_mut().for_each(|x| *x = 0.0);
                for j in 0..mn {
                    let pw = row[j] * inv;
                    for (oi, vi) in o.iter_mut().zip(&mv[j * kvd + kvh * hd..][..hd]) { *oi += pw * vi; }
                }
                for u in 0..visible {
                    let pw = row[mn + u] * inv;
                    mass[u] += pw;
                    for (oi, vi) in o.iter_mut().zip(&cache.values[u * kvd + kvh * hd..][..hd]) { *oi += pw * vi; }
                }
            }
            mass
        }).collect();
        for m in masses { for (acc, x) in cache.mass.iter_mut().zip(m) { *acc += x; } }
        let mut attn_out = vec![0.0f32; n * d];
        gemm_nt_w(&ctx, &w.wo, &mut attn_out, n, qd, d);
        for (hv, a) in h.iter_mut().zip(&attn_out) { *hv += r * a; }
        let mut n2 = vec![0.0f32; n * d];
        n2.par_chunks_mut(d).zip(h.par_chunks(d)).for_each(|(o, x)| scaled_rms(x, g2, o, eps));
        let mut gate = vec![0.0f32; n * f];
        let mut up = vec![0.0f32; n * f];
        gemm_nt_w(&n2, &mlp.weights.gate, &mut gate, n, d, f);
        gemm_nt_w(&n2, &mlp.weights.up, &mut up, n, d, f);
        let act: Vec<f32> = gate.par_iter().zip(up.par_iter()).map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u).collect();
        let mut mlp_out = vec![0.0f32; n * d];
        gemm_nt_w(&act, &mlp.weights.down, &mut mlp_out, n, f, d);
        for (hv, m) in h.iter_mut().zip(&mlp_out) { *hv += r * m; }
    }
}

/// Causal attention with `mem` rows visible to every query (one softmax over
/// memory ∪ causal context). No probabilities kept: inference only.
#[allow(clippy::too_many_arguments)]
fn attn_forward_mem(
    q: &[f32], k: &[f32], v: &[f32], ctx: &mut [f32], segs: &[Segment],
    nh: usize, nkv: usize, hd: usize, mem: MemKv<'_>,
) {
    let qd = nh * hd;
    let kvd = nkv * hd;
    let jobs: Vec<(usize, usize)> = (0..segs.len()).flat_map(|si| (0..nh).map(move |h| (si, h))).collect();
    let results: Vec<Vec<f32>> = jobs.par_iter().map(|&(si, h)| {
        let s = segs[si];
        let kvh = h / (nh / nkv);
        let mut out = vec![0.0f32; s.len * hd];
        let mut row = vec![0.0f32; mem.n + s.len];
        for t in 0..s.len {
            let qr = &q[(s.start + t) * qd + h * hd..][..hd];
            let mut mx = f32::NEG_INFINITY;
            for j in 0..mem.n {
                let kr = &mem.keys[j * kvd + kvh * hd..][..hd];
                let dot: f32 = qr.iter().zip(kr).map(|(a, b)| a * b).sum();
                row[j] = dot;
                mx = mx.max(dot);
            }
            for u in 0..=t {
                let kr = &k[(s.start + u) * kvd + kvh * hd..][..hd];
                let dot: f32 = qr.iter().zip(kr).map(|(a, b)| a * b).sum();
                row[mem.n + u] = dot;
                mx = mx.max(dot);
            }
            let used = mem.n + t + 1;
            let mut sum = 0.0f32;
            for x in row[..used].iter_mut() { *x = (*x - mx).exp(); sum += *x; }
            let inv = 1.0 / sum;
            let o = &mut out[t * hd..(t + 1) * hd];
            for j in 0..mem.n {
                let vr = &mem.values[j * kvd + kvh * hd..][..hd];
                let pw = row[j] * inv;
                for i in 0..hd { o[i] += pw * vr[i]; }
            }
            for u in 0..=t {
                let vr = &v[(s.start + u) * kvd + kvh * hd..][..hd];
                let pw = row[mem.n + u] * inv;
                for i in 0..hd { o[i] += pw * vr[i]; }
            }
        }
        out
    }).collect();
    for (&(si, h), out) in jobs.iter().zip(results) {
        let s = segs[si];
        for t in 0..s.len {
            ctx[(s.start + t) * qd + h * hd..][..hd].copy_from_slice(&out[t * hd..(t + 1) * hd]);
        }
    }
}

/// Query rows per attention job: each (segment, head, row block) runs two
/// sgemms over the causal triangle up to its last row.
const ATT_BLOCK: usize = 128;

fn attn_forward(
    q: &[f32], k: &[f32], v: &[f32], ctx: &mut [f32], segs: &[Segment],
    nh: usize, nkv: usize, hd: usize,
) -> Vec<Vec<f32>> {
    let qd = nh * hd;
    let kvd = nkv * hd;
    let mut probs: Vec<Vec<f32>> = (0..segs.len() * nh).map(|i| vec![0.0f32; segs[i / nh].len * segs[i / nh].len]).collect();
    let pptr: Vec<SendPtr> = probs.iter_mut().map(|p| SendPtr(p.as_mut_ptr())).collect();
    let cp = SendPtr(ctx.as_mut_ptr());
    let jobs: Vec<(usize, usize, usize)> = (0..segs.len())
        .flat_map(|si| (0..nh).flat_map(move |h| (0..segs[si].len.div_ceil(ATT_BLOCK)).map(move |b| (si, h, b * ATT_BLOCK))))
        .collect();
    jobs.par_iter().for_each(|&(si, h, r0)| {
        let s = segs[si];
        let kvh = h / (nh / nkv);
        let n = s.len;
        let r1 = (r0 + ATT_BLOCK).min(n);
        let nr = r1 - r0;
        let (pp, cp) = (pptr[si * nh + h], cp);
        // Rows r0..r1 of this (segment, head)'s probs, columns 0..r1, are
        // this job's alone (as are the matching ctx rows).
        unsafe {
            let p = pp.0.add(r0 * n);
            // S = Q[r0..r1] · K[0..r1]ᵀ
            matrixmultiply::sgemm(
                nr, hd, r1, 1.0,
                q.as_ptr().add((s.start + r0) * qd + h * hd), qd as isize, 1,
                k.as_ptr().add(s.start * kvd + kvh * hd), 1, kvd as isize,
                0.0,
                p, n as isize, 1,
            );
            for i in 0..nr {
                let t = r0 + i;
                let row = std::slice::from_raw_parts_mut(p.add(i * n), r1);
                let mx = row[..=t].iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                for x in row[..=t].iter_mut() { *x = (*x - mx).exp(); sum += *x; }
                let inv = 1.0 / sum;
                for x in row[..=t].iter_mut() { *x *= inv; }
                for x in row[t + 1..].iter_mut() { *x = 0.0; }
            }
            // O[r0..r1] = P[r0..r1, 0..r1] · V[0..r1]
            matrixmultiply::sgemm(
                nr, r1, hd, 1.0,
                p, n as isize, 1,
                v.as_ptr().add(s.start * kvd + kvh * hd), kvd as isize, 1,
                0.0,
                cp.0.add((s.start + r0) * qd + h * hd), qd as isize, 1,
            );
        }
    });
    probs
}

/// Causal attention over a memory prefix (`nm` rows, visible to every
/// query) and each segment's own rows. Probabilities kept per (segment,
/// head) as `[len × (nm + len)]` rows: columns `0..nm` memory, `nm + u` the
/// segment's row `u`.
#[allow(clippy::too_many_arguments)]
fn attn_forward_prefix(
    q: &[f32], k: &[f32], v: &[f32], mk: &[f32], mv: &[f32], nm: usize, bias: f32, ctx: &mut [f32], segs: &[Segment],
    nh: usize, nkv: usize, hd: usize,
) -> Vec<Vec<f32>> {
    let qd = nh * hd;
    let kvd = nkv * hd;
    let jobs: Vec<(usize, usize)> = (0..segs.len()).flat_map(|si| (0..nh).map(move |h| (si, h))).collect();
    let results: Vec<(Vec<f32>, Vec<f32>)> = jobs.par_iter().map(|&(si, h)| {
        let s = segs[si];
        let kvh = h / (nh / nkv);
        let (n, w) = (s.len, nm + s.len);
        let mut p = vec![0.0f32; n * w];
        let mut out = vec![0.0f32; n * hd];
        for t in 0..n {
            let qr = &q[(s.start + t) * qd + h * hd..][..hd];
            let row = &mut p[t * w..(t + 1) * w];
            let mut mx = f32::NEG_INFINITY;
            for j in 0..nm {
                let kr = &mk[j * kvd + kvh * hd..][..hd];
                let dot: f32 = qr.iter().zip(kr).map(|(a, b)| a * b).sum::<f32>() + bias;
                row[j] = dot;
                mx = mx.max(dot);
            }
            for u in 0..=t {
                let kr = &k[(s.start + u) * kvd + kvh * hd..][..hd];
                let dot: f32 = qr.iter().zip(kr).map(|(a, b)| a * b).sum();
                row[nm + u] = dot;
                mx = mx.max(dot);
            }
            let used = nm + t + 1;
            let mut sum = 0.0f32;
            for x in row[..used].iter_mut() { *x = (*x - mx).exp(); sum += *x; }
            let inv = 1.0 / sum;
            for x in row[..used].iter_mut() { *x *= inv; }
            let o = &mut out[t * hd..(t + 1) * hd];
            for j in 0..nm {
                let vr = &mv[j * kvd + kvh * hd..][..hd];
                for i in 0..hd { o[i] += row[j] * vr[i]; }
            }
            for u in 0..=t {
                let vr = &v[(s.start + u) * kvd + kvh * hd..][..hd];
                for i in 0..hd { o[i] += row[nm + u] * vr[i]; }
            }
        }
        (p, out)
    }).collect();
    let mut probs = Vec::with_capacity(jobs.len());
    for (&(si, h), (p, out)) in jobs.iter().zip(results) {
        let s = segs[si];
        for t in 0..s.len {
            ctx[(s.start + t) * qd + h * hd..][..hd].copy_from_slice(&out[t * hd..(t + 1) * hd]);
        }
        probs.push(p);
    }
    probs
}

/// Backward of [`attn_forward_prefix`]: dq, dk, dv for the segments' rows,
/// and the memory prefix's (RoPE'd) key and value gradients, summed over
/// segments.
#[allow(clippy::too_many_arguments)]
fn attn_backward_prefix(
    q: &[f32], k: &[f32], v: &[f32], mk: &[f32], mv: &[f32], nm: usize, probs: &[Vec<f32>], d_ctx: &[f32],
    dq: &mut [f32], dk: &mut [f32], dv: &mut [f32], segs: &[Segment],
    nh: usize, nkv: usize, hd: usize,
) -> (Vec<f32>, Vec<f32>, f32) {
    let qd = nh * hd;
    let kvd = nkv * hd;
    let rep = nh / nkv;
    let jobs: Vec<(usize, usize)> = (0..segs.len()).flat_map(|si| (0..nkv).map(move |g| (si, g))).collect();
    let results: Vec<([Vec<f32>; 5], f32)> = jobs.par_iter().map(|&(si, g)| {
        let s = segs[si];
        let (n, w) = (s.len, nm + s.len);
        let mut dq_l = vec![0.0f32; n * rep * hd];
        let mut dk_l = vec![0.0f32; n * hd];
        let mut dv_l = vec![0.0f32; n * hd];
        let mut dmk_l = vec![0.0f32; nm * hd];
        let mut dmv_l = vec![0.0f32; nm * hd];
        let mut ds = vec![0.0f32; w];
        // d loss / d bias: the bias is added to every memory column's logit.
        let mut dbias = 0.0f32;
        for hr in 0..rep {
            let h = g * rep + hr;
            let p = &probs[si * nh + h];
            for t in 0..n {
                let dor = &d_ctx[(s.start + t) * qd + h * hd..][..hd];
                let prow = &p[t * w..(t + 1) * w];
                let mut dot_pdp = 0.0f32;
                for j in 0..nm + t + 1 {
                    let (vr, dvr) = if j < nm { (&mv[j * kvd + g * hd..][..hd], &mut dmv_l[j * hd..(j + 1) * hd]) }
                        else { let u = j - nm; (&v[(s.start + u) * kvd + g * hd..][..hd], &mut dv_l[u * hd..(u + 1) * hd]) };
                    let mut dp = 0.0f32;
                    for i in 0..hd { dp += dor[i] * vr[i]; }
                    ds[j] = dp;
                    dot_pdp += prow[j] * dp;
                    for i in 0..hd { dvr[i] += prow[j] * dor[i]; }
                }
                let qr = &q[(s.start + t) * qd + h * hd..][..hd];
                let dqr = &mut dq_l[(t * rep + hr) * hd..(t * rep + hr + 1) * hd];
                for j in 0..nm + t + 1 {
                    let dsj = prow[j] * (ds[j] - dot_pdp);
                    if j < nm { dbias += dsj; }
                    let (kr, dkr) = if j < nm { (&mk[j * kvd + g * hd..][..hd], &mut dmk_l[j * hd..(j + 1) * hd]) }
                        else { let u = j - nm; (&k[(s.start + u) * kvd + g * hd..][..hd], &mut dk_l[u * hd..(u + 1) * hd]) };
                    for i in 0..hd { dqr[i] += dsj * kr[i]; }
                    for i in 0..hd { dkr[i] += dsj * qr[i]; }
                }
            }
        }
        ([dq_l, dk_l, dv_l, dmk_l, dmv_l], dbias)
    }).collect();
    let mut dmk = vec![0.0f32; nm * kvd];
    let mut dmv = vec![0.0f32; nm * kvd];
    let mut dbias = 0.0f32;
    for (&(si, g), ([dq_l, dk_l, dv_l, dmk_l, dmv_l], db)) in jobs.iter().zip(results) {
        dbias += db;
        let s = segs[si];
        for t in 0..s.len {
            let row = s.start + t;
            for hr in 0..rep {
                let h = g * rep + hr;
                dq[row * qd + h * hd..][..hd].copy_from_slice(&dq_l[(t * rep + hr) * hd..][..hd]);
            }
            dk[row * kvd + g * hd..][..hd].copy_from_slice(&dk_l[t * hd..(t + 1) * hd]);
            dv[row * kvd + g * hd..][..hd].copy_from_slice(&dv_l[t * hd..(t + 1) * hd]);
        }
        for j in 0..nm {
            for i in 0..hd {
                dmk[j * kvd + g * hd + i] += dmk_l[j * hd + i];
                dmv[j * kvd + g * hd + i] += dmv_l[j * hd + i];
            }
        }
    }
    (dmk, dmv, dbias)
}

/// Backward of [`attn_forward`] w.r.t. the (scaled, RoPE'd) q, k and v.
/// Overwrites the rows of `dq`, `dk`, `dv` covered by `segs`.
#[allow(clippy::too_many_arguments)]
fn attn_backward(
    q: &[f32], k: &[f32], v: &[f32], probs: &[Vec<f32>], d_ctx: &[f32],
    dq: &mut [f32], dk: &mut [f32], dv: &mut [f32], segs: &[Segment],
    nh: usize, nkv: usize, hd: usize,
) {
    let qd = nh * hd;
    let kvd = nkv * hd;
    let rep = nh / nkv;
    let (qp, kp, vp) = (SendPtr(dq.as_mut_ptr()), SendPtr(dk.as_mut_ptr()), SendPtr(dv.as_mut_ptr()));
    // Parallel over (segment, kv-head): each job owns its dk/dv slice and
    // the dq slices of its `rep` query heads — no write conflicts. Within a
    // job, query-row blocks only touch the causal triangle.
    let jobs: Vec<(usize, usize)> = (0..segs.len()).flat_map(|si| (0..nkv).map(move |g| (si, g))).collect();
    jobs.par_iter().for_each(|&(si, g)| {
        let s = segs[si];
        let n = s.len;
        let (qp, kp, vp) = (qp, kp, vp);
        let mut dp = vec![0.0f32; ATT_BLOCK.min(n) * n];
        unsafe {
            let dkb = kp.0.add(s.start * kvd + g * hd);
            let dvb = vp.0.add(s.start * kvd + g * hd);
            for t in 0..n {
                std::ptr::write_bytes(dkb.add(t * kvd), 0, hd);
                std::ptr::write_bytes(dvb.add(t * kvd), 0, hd);
            }
            let kb = k.as_ptr().add(s.start * kvd + g * hd);
            let vb = v.as_ptr().add(s.start * kvd + g * hd);
            for hr in 0..rep {
                let h = g * rep + hr;
                let p = probs[si * nh + h].as_ptr();
                let mut r0 = 0;
                while r0 < n {
                    let r1 = (r0 + ATT_BLOCK).min(n);
                    let nr = r1 - r0;
                    let dob = d_ctx.as_ptr().add((s.start + r0) * qd + h * hd);
                    let qb = q.as_ptr().add((s.start + r0) * qd + h * hd);
                    let pb = p.add(r0 * n);
                    // dP = dO · Vᵀ   [nr × r1], row stride r1
                    matrixmultiply::sgemm(
                        nr, hd, r1, 1.0,
                        dob, qd as isize, 1,
                        vb, 1, kvd as isize,
                        0.0,
                        dp.as_mut_ptr(), r1 as isize, 1,
                    );
                    // dV[0..r1] += Pᵀ · dO
                    matrixmultiply::sgemm(
                        r1, nr, hd, 1.0,
                        pb, 1, n as isize,
                        dob, qd as isize, 1,
                        1.0,
                        dvb, kvd as isize, 1,
                    );
                    // dS = P ⊙ (dP − Σ P dP), zero above the diagonal.
                    for i in 0..nr {
                        let t = r0 + i;
                        let prow = std::slice::from_raw_parts(pb.add(i * n), r1);
                        let drow = &mut dp[i * r1..(i + 1) * r1];
                        let dot: f32 = prow[..=t].iter().zip(&drow[..=t]).map(|(a, b)| a * b).sum();
                        for (d, &pv) in drow[..=t].iter_mut().zip(&prow[..=t]) { *d = pv * (*d - dot); }
                        for d in drow[t + 1..].iter_mut() { *d = 0.0; }
                    }
                    // dQ[r0..r1] = dS · K[0..r1]
                    matrixmultiply::sgemm(
                        nr, r1, hd, 1.0,
                        dp.as_ptr(), r1 as isize, 1,
                        kb, kvd as isize, 1,
                        0.0,
                        qp.0.add((s.start + r0) * qd + h * hd), qd as isize, 1,
                    );
                    // dK[0..r1] += dSᵀ · Q[r0..r1]
                    matrixmultiply::sgemm(
                        r1, nr, hd, 1.0,
                        dp.as_ptr(), 1, r1 as isize,
                        qb, qd as isize, 1,
                        1.0,
                        dkb, kvd as isize, 1,
                    );
                    r0 = r1;
                }
            }
        }
    });
}

// ─── Model-level helpers ────────────────────────────────────

impl GptModel {
    /// Store every weight matrix (embedding, LM head, attention and MLP
    /// projections) as bf16, freeing the f32 copies. Norm scales stay f32.
    /// Exact for checkpoints released in bf16. The seq path (forward, input
    /// gradients, generation) reads either precision; paths that need f32
    /// weights (training them, uploading to the resident GPU model) refuse a
    /// bf16 model loudly.
    pub fn into_bf16_weights(mut self) -> Self {
        self.embed.make_bf16();
        self.lm_head.make_bf16();
        for b in &mut self.blocks {
            let w = &mut b.attn.weights;
            w.wq.make_bf16(); w.wk.make_bf16(); w.wv.make_bf16(); w.wo.make_bf16();
            if let Some(m) = b.swiglu.as_mut() { m.weights.gate.make_bf16(); m.weights.up.make_bf16(); m.weights.down.make_bf16(); }
        }
        self
    }

    /// Add N(0, sigma²) noise to every weight matrix (embedding, attention
    /// and MLP projections, LM head; norm gains untouched), one seeded
    /// stream per matrix. A tied LM head gets the embedding's noise. Before
    /// any device upload: the noisy weights are host-side.
    pub fn perturb_weights(&mut self, sigma: f32, seed: u64) {
        let tied = self.lm_head.view() == self.embed.view();
        self.embed.add_gaussian(sigma, seed);
        if tied { self.lm_head = self.embed.clone(); } else { self.lm_head.add_gaussian(sigma, seed ^ 1); }
        for (i, b) in self.blocks.iter_mut().enumerate() {
            let k = seed.wrapping_add(16 * (i as u64 + 1));
            let w = &mut b.attn.weights;
            w.wq.add_gaussian(sigma, k); w.wk.add_gaussian(sigma, k + 1); w.wv.add_gaussian(sigma, k + 2); w.wo.add_gaussian(sigma, k + 3);
            if let Some(m) = b.swiglu.as_mut() { m.weights.gate.add_gaussian(sigma, k + 4); m.weights.up.add_gaussian(sigma, k + 5); m.weights.down.add_gaussian(sigma, k + 6); }
        }
    }

    /// Upload every weight matrix (attention and MLP projections, LM head)
    /// to device memory once; matmuls then run there (`gemm_nt_w`). For a
    /// frozen model only: any later f32 mutation through the accessors drops
    /// the copy. Returns the bytes uploaded.
    #[cfg(feature = "rocm")]
    pub fn upload_weights_to_device(&mut self) -> Result<usize, String> {
        let mut bytes = 0usize;
        fn up<R, C>(t: &mut Tensor2<R, C>, bytes: &mut usize) -> Result<(), String> {
            let dw = device_gemm::upload(t)?;
            *bytes += t.rows * t.cols * if dw.bf16 { 2 } else { 4 };
            t.dev = Some(std::sync::Arc::new(dw));
            Ok(())
        }
        up(&mut self.lm_head, &mut bytes)?;
        for b in &mut self.blocks {
            let w = &mut b.attn.weights;
            up(&mut w.wq, &mut bytes)?; up(&mut w.wk, &mut bytes)?; up(&mut w.wv, &mut bytes)?; up(&mut w.wo, &mut bytes)?;
            if let Some(m) = b.swiglu.as_mut() { up(&mut m.weights.gate, &mut bytes)?; up(&mut m.weights.up, &mut bytes)?; up(&mut m.weights.down, &mut bytes)?; }
        }
        Ok(bytes)
    }

    /// Per-layer K/V caches pre-filled with memory prefixes
    /// (`(layer, keys before RoPE, values)`, as for [`MemPrefix`]): the
    /// prefix rows sit at positions `0..n` of their layer, so incremental
    /// decoding (`forward_incremental`) attends to them exactly as
    /// `forward_seq_prefix` does. Layers without a prefix start empty.
    pub fn prefix_caches(&self, prefix: &[(usize, Vec<f32>, Vec<f32>)]) -> Vec<LayerCache> {
        let mut caches: Vec<LayerCache> = vec![LayerCache::default(); self.blocks.len()];
        for (layer, keys, values) in prefix {
            let b = &self.blocks[*layer];
            let (_, nkv, hd) = b.attn.head_dims();
            let kvd = nkv * hd;
            assert_eq!(keys.len(), values.len(), "prefix keys / values");
            let n = keys.len() / kvd;
            let mut k = keys.clone();
            if b.attn.use_rope {
                for j in 0..n { for hh in 0..nkv { self.rope.apply(&mut k[j * kvd + hh * hd..j * kvd + (hh + 1) * hd], j); } }
            }
            caches[*layer] = LayerCache { keys: k, values: values.clone(), rows: n, next_pos: n, mass: vec![0.0; n] };
        }
        caches
    }

    /// Embedding rows for `tokens` → `[T × D]`.
    pub fn embed_seq(&self, tokens: &[u32]) -> Vec<f32> {
        let d = self.config.model_dim.get();
        let mut h = vec![0.0f32; tokens.len() * d];
        for (t, &id) in tokens.iter().enumerate() {
            h[t * d..(t + 1) * d].copy_from_slice(&self.embed.row_f32(id as usize));
        }
        h
    }

    /// Run blocks `range` over `h` in place (no activation saving).
    pub fn forward_blocks_seq(&self, h: &mut [f32], segs: &[Segment], range: std::ops::Range<usize>) {
        self.forward_blocks_seq_overlaid(h, segs, range, None)
    }

    /// [`Self::forward_blocks_seq`] with `ov` added to the weights.
    pub fn forward_blocks_seq_overlaid(&self, h: &mut [f32], segs: &[Segment], range: std::ops::Range<usize>, ov: Option<&WeightOverlay>) {
        self.forward_blocks_seq_hooked(h, segs, range, ov, None)
    }

    /// [`Self::forward_blocks_seq_overlaid`] with an optional [`BlockPreHook`]:
    /// before block `li` runs, `pre_hook(li, h)` may rewrite the whole residual
    /// stream `h` (`[T × D]`, all rows) in place. Inference only (nothing is
    /// saved for a backward). `pre_hook = None` is exactly the plain forward.
    pub fn forward_blocks_seq_hooked(&self, h: &mut [f32], segs: &[Segment], range: std::ops::Range<usize>,
                                     ov: Option<&WeightOverlay>, mut pre_hook: Option<&mut BlockPreHook<'_>>) {
        for li in range {
            if let Some(f) = pre_hook.as_deref_mut() { f(li, h); }
            self.blocks[li].forward_seq_overlaid(h, segs, &self.rope, &self.lambdas, ov, None);
        }
    }

    /// Final RMSNorm + LM head for the selected `rows` of `h` →
    /// `[rows.len() × vocab]` logits. Also returns the normed rows.
    pub fn logits_rows(&self, h: &[f32], rows: &[usize]) -> (Vec<f32>, Vec<f32>) {
        let d = self.config.model_dim.get();
        let vocab = self.config.vocab_size.get();
        let mut normed = vec![0.0f32; rows.len() * d];
        for (i, &r) in rows.iter().enumerate() {
            self.final_norm.forward(&h[r * d..(r + 1) * d], &mut normed[i * d..(i + 1) * d]);
        }
        let mut logits = vec![0.0f32; rows.len() * vocab];
        gemm_nt_w(&normed, &self.lm_head, &mut logits, rows.len(), d, vocab);
        if self.config.logit_cap > 0.0 {
            let c = self.config.logit_cap;
            for v in logits.iter_mut() { *v = c * (*v / c).tanh(); }
        }
        (logits, normed)
    }

    /// Full forward → logits for every row `[T × vocab]` (parity helper).
    pub fn forward_seq_logits(&self, tokens: &[u32]) -> Vec<f32> {
        let segs = single_segment(tokens.len());
        let mut h = self.embed_seq(tokens);
        self.forward_blocks_seq(&mut h, &segs, 0..self.blocks.len());
        let rows: Vec<usize> = (0..tokens.len()).collect();
        self.logits_rows(&h, &rows).0
    }

    /// Backward of [`Self::logits_rows`] (frozen head, no softcap): given
    /// `d_logits` for `rows`, write the hidden-state gradient into `dh`
    /// (`[T × D]`, accumulated at those rows).
    pub fn backward_logits_rows(&self, h: &[f32], rows: &[usize], d_logits: &[f32], dh: &mut [f32]) {
        assert!(self.config.logit_cap == 0.0, "softcap backward not implemented");
        let d = self.config.model_dim.get();
        let vocab = self.config.vocab_size.get();
        let mut d_normed = vec![0.0f32; rows.len() * d];
        gemm_nn_w(d_logits, &self.lm_head, &mut d_normed, rows.len(), vocab, d, false);
        let g = self.final_norm.scale.as_slice();
        let eps = self.config.norm_eps;
        let mut tmp = vec![0.0f32; d];
        let mut sink = vec![0.0f32; d];
        for (i, &r) in rows.iter().enumerate() {
            backward_scaled_rms_norm(&d_normed[i * d..(i + 1) * d], &h[r * d..(r + 1) * d], g,
                &mut tmp, &mut sink, eps);
            for (a, b) in dh[r * d..(r + 1) * d].iter_mut().zip(&tmp) { *a += b; }
        }
    }
}

impl GptModel {
    /// Mean cross-entropy of `targets` predicted at `rows` of the packed
    /// sequence `tokens` (`segs`), and the gradient of every weight
    /// (f32 weights, no softcap, Llama-family blocks).
    pub fn lm_grads(&self, tokens: &[u32], segs: &[Segment], rows: &[usize], targets: &[u32]) -> (f32, ModelGrads) {
        self.lm_grads_overlaid(tokens, segs, rows, targets, None)
    }

    /// [`Self::lm_grads`] of the model with `ov` added to its weights. Block
    /// gradients are wrt `W + ΔW`, which equal those wrt each entry's ΔW.
    pub fn lm_grads_overlaid(&self, tokens: &[u32], segs: &[Segment], rows: &[usize], targets: &[u32], ov: Option<&WeightOverlay>) -> (f32, ModelGrads) {
        self.lm_grads_hooked(tokens, segs, rows, targets, ov, None, HEAD_CHUNK)
    }

    /// [`Self::lm_grads_overlaid`] with an optional [`ResidualHook`] adding
    /// to the residual stream (its gradients are handed back to it), and
    /// the LM head + cross-entropy run `head_chunk` rows at a time (never
    /// more than `head_chunk × vocab` logits live).
    #[allow(clippy::too_many_arguments)]
    pub fn lm_grads_hooked(&self, tokens: &[u32], segs: &[Segment], rows: &[usize], targets: &[u32],
                           ov: Option<&WeightOverlay>, mut hook: Option<&mut dyn ResidualHook>, head_chunk: usize) -> (f32, ModelGrads) {
        assert!(self.config.logit_cap == 0.0, "softcap backward not implemented");
        assert_eq!(rows.len(), targets.len());
        let d = self.config.model_dim.get();
        let vocab = self.config.vocab_size.get();
        let nl = self.blocks.len();
        let site = |li: usize| if li == nl { HookSite::BeforeFinalNorm } else { HookSite::BeforeBlock(li) };
        let mut h = self.embed_seq(tokens);
        let mut injected = vec![false; nl + 1];
        let mut saved: Vec<BlockSaved> = Vec::with_capacity(nl);
        for li in 0..=nl {
            if let Some(add) = hook.as_deref_mut().and_then(|hk| hk.inject(site(li), &h)) {
                assert_eq!(add.len(), h.len(), "hook addition shape");
                h.par_iter_mut().zip(add.par_iter()).for_each(|(x, a)| *x += a);
                injected[li] = true;
            }
            if li == nl { break; }
            let mut sv = BlockSaved::default();
            self.blocks[li].forward_seq_overlaid(&mut h, segs, &self.rope, &self.lambdas, ov, Some(&mut sv));
            saved.push(sv);
        }
        let mut head = vec![0.0f32; vocab * d];
        let mut final_norm = vec![0.0f32; d];
        let mut dh = vec![0.0f32; h.len()];
        let loss = self.head_loss(&h, rows, targets, head_chunk,
            Some(HeadBack { d_head: &mut head, d_norm: &mut final_norm, dh: &mut dh }));
        drop(h);
        let mut blocks: Vec<BlockGrads> = self.blocks.iter().map(BlockGrads::zeros).collect();
        for li in (0..=nl).rev() {
            if li < nl {
                self.blocks[li].backward_seq_weights_overlaid(&mut dh, &saved[li], segs, &self.rope, &self.lambdas, ov, &mut blocks[li]);
            }
            if injected[li] {
                hook.as_deref_mut().expect("injected without a hook").grad(site(li), &dh);
            }
        }
        let tied = self.config.tie_embeddings;
        let (mut embed, lm_head) = if tied { (head, None) } else { (vec![0.0f32; vocab * d], Some(head)) };
        for (t, &id) in tokens.iter().enumerate() {
            for (a, b) in embed[id as usize * d..(id as usize + 1) * d].iter_mut().zip(&dh[t * d..(t + 1) * d]) { *a += b; }
        }
        (loss, ModelGrads { embed, lm_head, final_norm, blocks })
    }

    /// Mean cross-entropy of `targets` at `rows` (forward only, no saved
    /// activations; head chunked as in [`Self::lm_grads_hooked`]). The hook,
    /// if any, is asked for its additions; its `grad` is never called.
    pub fn lm_loss(&self, tokens: &[u32], segs: &[Segment], rows: &[usize], targets: &[u32],
                   mut hook: Option<&mut dyn ResidualHook>, head_chunk: usize) -> f32 {
        let nl = self.blocks.len();
        let mut h = self.embed_seq(tokens);
        for li in 0..=nl {
            let site = if li == nl { HookSite::BeforeFinalNorm } else { HookSite::BeforeBlock(li) };
            if let Some(add) = hook.as_deref_mut().and_then(|hk| hk.inject(site, &h)) {
                assert_eq!(add.len(), h.len(), "hook addition shape");
                h.par_iter_mut().zip(add.par_iter()).for_each(|(x, a)| *x += a);
            }
            if li < nl { self.blocks[li].forward_seq(&mut h, segs, &self.rope, &self.lambdas, None); }
        }
        self.head_loss(&h, rows, targets, head_chunk, None)
    }

    /// Final norm + LM head + mean cross-entropy over `rows` of `h`
    /// (`[T × D]`) against `targets`, `chunk` rows at a time: only
    /// `chunk × vocab` logits are ever live. With `back`, accumulates the
    /// head's weight gradient, the final norm gain's gradient and the
    /// hidden-state gradient (at `rows` of `back.dh`). Equals
    /// [`Self::logits_rows`] + [`cross_entropy_rows`] + their backward.
    pub fn head_loss(&self, h: &[f32], rows: &[usize], targets: &[u32], chunk: usize, mut back: Option<HeadBack<'_>>) -> f32 {
        assert!(self.config.logit_cap == 0.0, "softcap not supported in head_loss");
        assert_eq!(rows.len(), targets.len());
        let d = self.config.model_dim.get();
        let vocab = self.config.vocab_size.get();
        let n = rows.len();
        if n == 0 { return 0.0; }
        let chunk = chunk.max(1).min(n);
        let fnorm = &self.final_norm;
        let g = self.final_norm.scale.as_slice();
        let eps = self.config.norm_eps;
        let mut logits = vec![0.0f32; chunk * vocab];
        let mut normed = vec![0.0f32; chunk * d];
        let mut d_normed = vec![0.0f32; chunk * d];
        let mut loss = 0.0f64;
        for c0 in (0..n).step_by(chunk) {
            let c = chunk.min(n - c0);
            let rs = &rows[c0..c0 + c];
            normed[..c * d].par_chunks_mut(d).zip(rs.par_iter())
                .for_each(|(o, &r)| fnorm.forward(&h[r * d..(r + 1) * d], o));
            let lg = &mut logits[..c * vocab];
            gemm_nt_w(&normed[..c * d], &self.lm_head, lg, c, d, vocab);
            loss += cross_entropy_rows_into(lg, &targets[c0..c0 + c], vocab, 1.0 / n as f32);
            if let Some(b) = back.as_mut() {
                gemm_tn_acc(lg, &normed[..c * d], b.d_head, c, vocab, d);
                gemm_nn_w(lg, &self.lm_head, &mut d_normed[..c * d], c, vocab, d, false);
                let mut tmp = vec![0.0f32; d];
                for (i, &r) in rs.iter().enumerate() {
                    backward_scaled_rms_norm(&d_normed[i * d..(i + 1) * d], &h[r * d..(r + 1) * d], g, &mut tmp, b.d_norm, eps);
                    for (a, x) in b.dh[r * d..(r + 1) * d].iter_mut().zip(&tmp) { *a += x; }
                }
            }
        }
        (loss / n as f64) as f32
    }

    /// Every trainable weight buffer, mutably, in [`ModelGrads::parts`]
    /// order (f32 weights; drops device copies). With tied embeddings the
    /// LM head is not listed: call [`Self::retie`] after updating `embed`.
    pub fn params_mut(&mut self) -> Vec<&mut [f32]> {
        let tied = self.config.tie_embeddings;
        let mut v: Vec<&mut [f32]> = vec![self.embed.as_mut_slice()];
        if !tied { v.push(self.lm_head.as_mut_slice()); }
        v.push(self.final_norm.scale.as_mut_slice());
        for b in &mut self.blocks {
            let w = &mut b.attn.weights;
            v.push(w.wq.as_mut_slice()); v.push(w.wk.as_mut_slice()); v.push(w.wv.as_mut_slice()); v.push(w.wo.as_mut_slice());
            let m = &mut b.swiglu.as_mut().expect("llama block").weights;
            v.push(m.gate.as_mut_slice()); v.push(m.up.as_mut_slice()); v.push(m.down.as_mut_slice());
            v.push(b.attn_norm_scale.as_mut().expect("llama block").as_mut_slice());
            v.push(b.mlp_norm_scale.as_mut().expect("llama block").as_mut_slice());
        }
        v
    }

    /// Copy `embed` into a tied LM head after an update.
    pub fn retie(&mut self) {
        if self.config.tie_embeddings { self.lm_head = self.embed.clone(); }
    }
}

/// Rows per LM-head chunk in [`GptModel::lm_grads`]: bounds the live
/// logits to `HEAD_CHUNK × vocab` floats (100 MB at a 50k vocab).
pub const HEAD_CHUNK: usize = 512;

/// Gradient sinks of [`GptModel::head_loss`] (all accumulated into).
pub struct HeadBack<'a> {
    /// `[vocab × D]` LM-head weight gradient.
    pub d_head: &'a mut [f32],
    /// `[D]` final-norm gain gradient.
    pub d_norm: &'a mut [f32],
    /// `[T × D]` hidden-state gradient.
    pub dh: &'a mut [f32],
}

/// An in-place rewrite of the residual stream before a block:
/// `(layer index, h [rows × D])`. Used by
/// [`GptModel::forward_blocks_seq_hooked`] (all rows of the packed sequence)
/// and callable the same way between [`TransformerBlock::forward_incremental`]
/// calls (the new rows only). Unlike [`ResidualHook`] it may apply any
/// function, not only an addition, and has no backward.
pub type BlockPreHook<'a> = dyn FnMut(usize, &mut [f32]) + 'a;

/// A point in the residual stream where a [`ResidualHook`] may add to it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HookSite {
    /// Input of block `i` (`BeforeBlock(0)` = right after the embedding).
    BeforeBlock(usize),
    /// Input of the final norm (after the last block).
    BeforeFinalNorm,
}

/// An extra `[T × D]` residual addition at chosen [`HookSite`]s of
/// [`GptModel::lm_grads_hooked`] / [`GptModel::lm_loss`]. The loss gradient
/// w.r.t. each addition (= w.r.t. the residual stream at that site) is
/// handed back, so whatever produced the addition can be trained.
pub trait ResidualHook {
    /// The addition at `site` given the stream `h` there (`[T × D]`), or
    /// `None` to leave it alone. Called once per site, in forward order.
    fn inject(&mut self, site: HookSite, h: &[f32]) -> Option<Vec<f32>>;
    /// `dL/d(addition)` at `site` (`[T × D]`), in backward order, only for
    /// sites that injected.
    fn grad(&mut self, site: HookSite, dh: &[f32]);
}

/// [`cross_entropy_rows`] in place: replaces `logits` by
/// `scale · (softmax − one-hot)` per row (*not* divided by the row count)
/// and returns the **summed** row losses. Pass `scale = 1/N_total` for the
/// mean-loss gradient when rows arrive in chunks. Parallel over rows.
pub fn cross_entropy_rows_into(logits: &mut [f32], targets: &[u32], vocab: usize, scale: f32) -> f64 {
    assert_eq!(logits.len(), targets.len() * vocab);
    logits.par_chunks_mut(vocab).zip(targets.par_iter()).map(|(row, &tg)| {
        let mx = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let x_t = row[tg as usize];
        let mut sum = 0.0f64;
        for v in row.iter_mut() { *v = (*v - mx).exp(); sum += *v as f64; }
        let inv = (scale as f64 / sum) as f32;
        for v in row.iter_mut() { *v *= inv; }
        row[tg as usize] -= scale;
        mx as f64 + sum.ln() - x_t as f64
    }).sum()
}

/// Mean cross-entropy over rows and its gradient w.r.t. the logits.
pub fn cross_entropy_rows(logits: &[f32], targets: &[u32], vocab: usize) -> (f32, Vec<f32>) {
    let n = targets.len();
    let mut d = vec![0.0f32; logits.len()];
    let mut loss = 0.0f64;
    for (i, &tg) in targets.iter().enumerate() {
        let row = &logits[i * vocab..(i + 1) * vocab];
        let mx = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f64;
        for &v in row { sum += ((v - mx) as f64).exp(); }
        let lse = mx as f64 + sum.ln();
        loss += lse - row[tg as usize] as f64;
        let dr = &mut d[i * vocab..(i + 1) * vocab];
        for (j, &v) in row.iter().enumerate() {
            dr[j] = (((v as f64) - lse).exp() / n as f64) as f32;
        }
        dr[tg as usize] -= 1.0 / n as f32;
    }
    ((loss / n as f64) as f32, d)
}

// ─── Llama-family GptModel assembly ─────────────────────────

/// Raw weights of one Llama-family decoder layer (PyTorch `[out, in]` layout).
pub struct LlamaLayerT<M> {
    pub wq: M, pub wk: M, pub wv: M, pub wo: M,
    pub gate: M, pub up: M, pub down: M,
    pub attn_norm: Vec<f32>, pub mlp_norm: Vec<f32>,
}

/// One decoder layer's weights, matrices in f32.
pub type LlamaLayerWeights = LlamaLayerT<Vec<f32>>;

/// Weight-matrix storage a Llama-family model can be built from: f32
/// (`Vec<f32>`) or raw bf16 bits (`Vec<u16>`, kept as is: no f32 copy).
pub trait MatrixStorage: Clone {
    fn into_tensor<R, C>(self, rows: usize, cols: usize) -> Option<super::tensor::Tensor2<R, C>>;
}
impl MatrixStorage for Vec<f32> {
    fn into_tensor<R, C>(self, rows: usize, cols: usize) -> Option<super::tensor::Tensor2<R, C>> { super::tensor::Tensor2::new(self, rows, cols) }
}
impl MatrixStorage for Vec<u16> {
    fn into_tensor<R, C>(self, rows: usize, cols: usize) -> Option<super::tensor::Tensor2<R, C>> { super::tensor::Tensor2::new_bf16(self, rows, cols) }
}

/// Build a host [`GptModel`] for a Llama-family checkpoint (Llama / Qwen2-
/// without-bias / SmolLM3). `config` must have `use_qk_norm = false`, SwiGLU,
/// identity residual lambdas (resid 1, x0 0, backout 0); smear is forced off
/// (`lambda = 0`). `lm_head = None` ties it to the embedding.
pub fn llama_family_model(
    config: super::config::GptConfig,
    embed: Vec<f32>,
    final_norm: Vec<f32>,
    lm_head: Option<Vec<f32>>,
    layers: Vec<LlamaLayerWeights>,
) -> Result<GptModel, String> {
    llama_family_model_from(config, embed, final_norm, lm_head, layers)
}

/// [`llama_family_model`] over either matrix storage (f32 or bf16 bits).
pub fn llama_family_model_from<M: MatrixStorage>(
    config: super::config::GptConfig,
    embed: M,
    final_norm: Vec<f32>,
    lm_head: Option<M>,
    layers: Vec<LlamaLayerT<M>>,
) -> Result<GptModel, String> {
    use super::attention::{AttentionWeights, CausalSelfAttention};
    use super::dims::LayerIdx;
    use super::mlp::{Mlp, MlpWeights, SwigluMlp, SwigluWeights};
    use super::norm::ScaledRmsNorm;
    use super::position::fixed::FixedPositioning;
    use super::smear::{Inference, Smear, SmearWeights, Training};
    use super::tensor::Tensor2;

    config.validate().map_err(|e| format!("config: {e:?}"))?;
    if config.use_qk_norm { return Err("llama_family_model: use_qk_norm must be false".into()); }
    let mut config = config;
    config.smear.lambda = 0.0;
    let d = config.model_dim.get();
    let nl = config.num_layers.get();
    let vocab = config.vocab_size.get();
    let f = config.mlp_dim.get();
    if layers.len() != nl { return Err(format!("{} layers given, config says {nl}", layers.len())); }
    let mut blocks = Vec::with_capacity(nl);
    for (li, lw) in layers.into_iter().enumerate() {
        let qd = config.layer_q_dim(li);
        let kvd = config.layer_kv_dim(li);
        fn sh<R, C, M: MatrixStorage>(v: M, r: usize, c: usize, what: &str) -> Result<Tensor2<R, C>, String> {
            v.into_tensor(r, c).ok_or_else(|| format!("{what}: bad shape"))
        }
        let attn = CausalSelfAttention::new(AttentionWeights {
            wq: sh(lw.wq, qd, d, "wq")?, wk: sh(lw.wk, kvd, d, "wk")?,
            wv: sh(lw.wv, kvd, d, "wv")?, wo: sh(lw.wo, d, qd, "wo")?,
        }, &config);
        let swiglu = SwigluMlp::new(SwigluWeights {
            gate: sh(lw.gate, f, d, "gate")?, up: sh(lw.up, f, d, "up")?, down: sh(lw.down, d, f, "down")?,
        }, config.model_dim, config.mlp_dim);
        // Placeholder (never run: `swiglu` takes precedence). Zero-sized.
        let placeholder = Mlp::new(MlpWeights { fc: Tensor2::zeros(0, 0), proj: Tensor2::zeros(0, 0) },
            config.model_dim, config.mlp_dim);
        let idx = LayerIdx::new(li, config.num_layers).ok_or("layer idx")?;
        blocks.push(TransformerBlock::new(attn, placeholder, None, idx, &config)
            .with_llama_parts(lw.attn_norm, lw.mlp_norm, swiglu));
    }
    let gate = vec![0.0f32; d * config.smear.gate_channels];
    let lambdas = ResidualLambdas::from_config(&config.residual, config.num_layers);
    let rope = RotaryEmbedding::new(config.head_dim, config.max_seq_len, config.rope_base);
    let lm_head = lm_head.unwrap_or_else(|| embed.clone());
    Ok(GptModel {
        embed: embed.into_tensor(vocab, d).ok_or("embed shape")?,
        lm_head: lm_head.into_tensor(vocab, d).ok_or("lm_head shape")?,
        final_norm: ScaledRmsNorm::new(final_norm, config.norm_eps),
        smear_inference: Smear::<Inference>::new(SmearWeights::new(gate.clone(), config.model_dim, &config.smear)),
        smear_training: Smear::<Training>::new(SmearWeights::new(gate, config.model_dim, &config.smear)),
        blocks,
        lambdas,
        rope,
        position: Box::new(FixedPositioning),
        config,
    })
}


struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    fn vec(&mut self, n: usize, s: f32) -> Vec<f32> { (0..n).map(|_| self.next() * s).collect() }
}

/// Tiny Llama-family model (D=32, GQA 4/2, 3 layers, layer 2 NoPE, vocab 50)
/// with random weights — for tests of code built on this module.
pub fn tiny_llama_model(seed: u64) -> GptModel {
    use super::config::*;
    use super::dims::*;
    let (d, nh, nkv, hd, f, vocab, nl) = (32, 4, 2, 8, 48, 50, 3);
    let mut overrides = vec![LayerOverride::default(); nl];
    overrides[2].no_rope = true;
    let config = GptConfig {
        model_dim: ModelDim::new(d), num_heads: NumHeads::new(nh), num_kv_heads: NumKvHeads::new(nkv),
        head_dim: HeadDim::new(hd), num_layers: NumLayers::new(nl), vocab_size: VocabSize::new(vocab),
        mlp_dim: MlpDim::new(f), max_seq_len: SeqLen::new(64), rope_base: 10_000.0,
        qk_norm_scale: 1.0, use_qk_norm: false, window_pattern: WindowPattern::Full,
        mlp_activation: MlpActivation::SwiGlu, layer_overrides: overrides, tie_embeddings: true,
        logit_cap: 0.0, recurrent_steps: 1, has_exit_gate: false,
        value_embed: ValueEmbedConfig::default(),
        residual: ResidualConfig { resid_start: 1.0, resid_end: 1.0, x0_start: 0.0, x0_end: 0.0, backout_lambda: 0.0 },
        smear: SmearConfig::default(), precision: Precision::F32, norm_eps: 1e-6,
    };
    let mut r = Rng(seed);
    let layers = (0..nl).map(|_| LlamaLayerWeights {
        wq: r.vec(d * d, 0.4), wk: r.vec(nkv * hd * d, 0.4), wv: r.vec(nkv * hd * d, 0.4),
        wo: r.vec(d * d, 0.2), gate: r.vec(f * d, 0.3), up: r.vec(f * d, 0.3), down: r.vec(d * f, 0.2),
        attn_norm: (0..d).map(|_| 1.0 + 0.3 * r.next()).collect(),
        mlp_norm: (0..d).map(|_| 1.0 + 0.3 * r.next()).collect(),
    }).collect();
    let embed = r.vec(vocab * d, 1.0);
    let fnorm = (0..d).map(|_| 1.0 + 0.3 * r.next()).collect();
    llama_family_model(config, embed, fnorm, None, layers).unwrap()
}


#[cfg(test)]
mod tests {
    use super::*;

    pub(crate) use super::tiny_llama_model as tiny_model;

    /// Pre-RoPE K and V of rows `x` at block `b` (what a prefix would store).
    fn kv_pre_rope(b: &TransformerBlock, x: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let d = b.attn.weights.wq.cols;
        let (_, nkv, hd) = b.attn.head_dims();
        let n = x.len() / d;
        let mut n1 = vec![0.0f32; n * d];
        for (o, r) in n1.chunks_mut(d).zip(x.chunks(d)) { scaled_rms(r, b.attn_norm_scale.as_ref().unwrap(), o, b.norm_eps()); }
        let (mut k, mut v) = (vec![0.0f32; n * nkv * hd], vec![0.0f32; n * nkv * hd]);
        gemm_nt(&n1, b.attn.weights.wk.view(), &mut k, n, d, nkv * hd);
        gemm_nt(&n1, b.attn.weights.wv.view(), &mut v, n, d, nkv * hd);
        (k, v)
    }

    /// On a RoPE layer, B run with A's K/V as a memory prefix equals B's rows
    /// of the joint [A; B] pass: the prefix is exactly a cached prefix.
    #[test]
    fn memory_prefix_equals_real_prefix_on_rope_layer() {
        let m = tiny_model(7);
        let d = m.config.model_dim.get();
        let blk = &m.blocks[0];
        assert!(blk.attn.use_rope);
        let a: Vec<u32> = vec![3, 17, 42];
        let b: Vec<u32> = vec![8, 1, 30, 22];
        let ab: Vec<u32> = a.iter().chain(&b).copied().collect();
        let mut joint = m.embed_seq(&ab);
        blk.forward_seq(&mut joint, &[Segment { start: 0, len: ab.len() }], &m.rope, &m.lambdas, None);
        let xa = m.embed_seq(&a);
        let (k, v) = kv_pre_rope(blk, &xa);
        let mut hb = m.embed_seq(&b);
        blk.forward_seq_prefix(&mut hb, &[Segment { start: 0, len: b.len() }], &m.rope, &m.lambdas,
            MemPrefix { keys: &k, values: &v, n: a.len(), bias: 0.0 }, None);
        for (x, y) in hb.iter().zip(&joint[a.len() * d..]) { assert!((x - y).abs() < 1e-5, "{x} vs {y}"); }
    }

    /// Decoding token by token from pre-filled prefix caches equals the
    /// packed forward with the same memory prefixes.
    #[test]
    fn prefix_caches_match_prefix_forward() {
        let m = tiny_model(17);
        let d = m.config.model_dim.get();
        let toks: Vec<u32> = vec![4, 19, 33, 7, 12];
        let mut prefix = Vec::new();
        for li in [1usize, 2] {
            let (_, nkv, hd) = m.blocks[li].attn.head_dims();
            let kvd = nkv * hd;
            let k: Vec<f32> = (0..3 * kvd).map(|i| ((i * 7 % 17) as f32 - 8.0) * 0.07).collect();
            let v: Vec<f32> = (0..3 * kvd).map(|i| ((i * 5 % 13) as f32 - 6.0) * 0.08).collect();
            prefix.push((li, k, v));
        }
        let segs = [Segment { start: 0, len: toks.len() }];
        let mut packed = m.embed_seq(&toks);
        for (li, b) in m.blocks.iter().enumerate() {
            match prefix.iter().find(|p| p.0 == li) {
                Some((_, k, v)) => b.forward_seq_prefix(&mut packed, &segs, &m.rope, &m.lambdas, MemPrefix { keys: k, values: v, n: 3, bias: 0.0 }, None),
                None => b.forward_seq(&mut packed, &segs, &m.rope, &m.lambdas, None),
            }
        }
        let mut caches = m.prefix_caches(&prefix);
        for (t, &tok) in toks.iter().enumerate() {
            let mut h = m.embed_seq(&[tok]);
            for (li, b) in m.blocks.iter().enumerate() { b.forward_incremental(&mut h, &m.rope, &m.lambdas, &mut caches[li], None); }
            for (x, y) in h.iter().zip(&packed[t * d..(t + 1) * d]) { assert!((x - y).abs() < 1e-5, "token {t}: {x} vs {y}"); }
        }
    }

    /// Weights resident on the GPU give what the host path gives: forward
    /// and input-gradient backward, f32 (exact up to summation order) and
    /// bf16 (activations rounded on the device, within bf16 tolerance).
    #[cfg(feature = "rocm")]
    #[test]
    fn device_weights_match_host() {
        if !modgrad_device::backend::rocm::ffi::runtime_available() { eprintln!("no HIP runtime: skipped"); return; }
        let _g = modgrad_device::test_lock::hip_test_lock();
        let toks: Vec<u32> = vec![3, 17, 42, 8, 8, 1, 49];
        let segs = vec![Segment { start: 0, len: 4 }, Segment { start: 4, len: 3 }];
        let rows = vec![1usize, 3, 5, 6];
        let targets = vec![5u32, 9, 0, 33];
        let run = |m: &GptModel| -> (Vec<f32>, Vec<f32>) {
            let vocab = m.config.vocab_size.get();
            let mut h = m.embed_seq(&toks);
            let mut saved: Vec<BlockSaved> = vec![BlockSaved::default(); m.blocks.len()];
            for (li, blk) in m.blocks.iter().enumerate() { blk.forward_seq(&mut h, &segs, &m.rope, &m.lambdas, Some(&mut saved[li])); }
            let (lg, _) = m.logits_rows(&h, &rows);
            let (_, dl) = cross_entropy_rows(&lg, &targets, vocab);
            let mut dh = vec![0.0f32; h.len()];
            m.backward_logits_rows(&h, &rows, &dl, &mut dh);
            for li in (0..m.blocks.len()).rev() { m.blocks[li].backward_seq_input(&mut dh, &saved[li], &segs, &m.rope, &m.lambdas); }
            (lg, dh)
        };
        for bf16 in [false, true] {
            let host = if bf16 { tiny_model(11).into_bf16_weights() } else { tiny_model(11) };
            let mut dev = if bf16 { tiny_model(11).into_bf16_weights() } else { tiny_model(11) };
            let bytes = dev.upload_weights_to_device().expect("upload");
            assert!(bytes > 0);
            let ((lh, gh), (ld, gd)) = (run(&host), run(&dev));
            let tol = if bf16 { 3e-2 } else { 1e-4 };
            let scale = lh.iter().chain(&gh).map(|x| x.abs()).fold(0.0f32, f32::max).max(1e-6);
            for (x, y) in lh.iter().zip(&ld).chain(gh.iter().zip(&gd)) {
                assert!((x - y).abs() <= tol * scale, "bf16 {bf16}: host {x} vs device {y} (scale {scale})");
            }
            eprintln!("device weights ({}): {bytes} bytes, matches host", if bf16 { "bf16" } else { "f32" });
        }
    }

    /// FD gradcheck of the memory-prefix backward: input rows, prefix keys
    /// and prefix values, two segments sharing the prefix, RoPE and NoPE
    /// layers.
    #[test]
    fn memory_prefix_backward_matches_fd() {
        let m = tiny_model(13);
        let d = m.config.model_dim.get();
        for li in [0usize, 2] {
            let blk = &m.blocks[li];
            let (_, nkv, hd) = blk.attn.head_dims();
            let kvd = nkv * hd;
            let nm = 3;
            let mk: Vec<f32> = (0..nm * kvd).map(|i| ((i * 7 % 17) as f32 - 8.0) * 0.08).collect();
            let mv: Vec<f32> = (0..nm * kvd).map(|i| ((i * 5 % 13) as f32 - 6.0) * 0.09).collect();
            let segs = vec![Segment { start: 0, len: 3 }, Segment { start: 3, len: 2 }];
            let h0 = m.embed_seq(&[5, 9, 2, 40, 11]);
            let wout: Vec<f32> = (0..h0.len()).map(|i| ((i * 3 % 11) as f32 - 5.0) * 0.1).collect();
            let loss = |h: &[f32], k: &[f32], v: &[f32]| -> f64 {
                let mut x = h.to_vec();
                blk.forward_seq_prefix(&mut x, &segs, &m.rope, &m.lambdas, MemPrefix { keys: k, values: v, n: nm, bias: 0.0 }, None);
                x.iter().zip(&wout).map(|(a, b)| (a * b) as f64).sum()
            };
            let mut x = h0.clone();
            let mut saved = BlockSaved::default();
            blk.forward_seq_prefix(&mut x, &segs, &m.rope, &m.lambdas, MemPrefix { keys: &mk, values: &mv, n: nm, bias: 0.0 }, Some(&mut saved));
            let mut dh = wout.clone();
            let (dmk, dmv) = blk.backward_seq_input_prefix(&mut dh, &saved, &segs, &m.rope, &m.lambdas, &mv);
            // Error relative to the gradient's own scale (f32 FD on a nonlinear
            // block is noisy for elements ≪ the largest one), at two steps:
            // a real bug doesn't shrink with the step, FD noise does.
            let check = |what: &str, analytic: &[f32], f: &dyn Fn(usize, f32) -> f64, n: usize| {
                let scale = analytic.iter().map(|x| x.abs() as f64).fold(0.0, f64::max).max(1e-6);
                let worst = |eps: f32| (0..n).step_by(3).map(|i| {
                    let fd = (f(i, eps) - f(i, -eps)) / (2.0 * eps as f64);
                    (fd - analytic[i] as f64).abs() / scale
                }).fold(0.0, f64::max);
                let (w1, w2) = (worst(1e-2), worst(3e-3));
                eprintln!("layer {li} {what}: worst error / max|g| {w1:.2e} (ε 1e-2), {w2:.2e} (ε 3e-3)");
                assert!(w1.min(w2) < 1e-2, "layer {li} {what}: error {w1:.2e} / {w2:.2e} of the gradient scale");
            };
            check("dh", &dh, &|i, e| { let mut h = h0.clone(); h[i] += e; loss(&h, &mk, &mv) }, h0.len());
            check("dmk", &dmk, &|i, e| { let mut k = mk.clone(); k[i] += e; loss(&h0, &k, &mv) }, mk.len());
            check("dmv", &dmv, &|i, e| { let mut v = mv.clone(); v[i] += e; loss(&h0, &mk, &v) }, mv.len());
            let _ = d;
        }
    }

    /// The batched seq path and the existing per-token host decode path
    /// (forward_one, now honouring use_qk_norm=false + NoPE + norm scales +
    /// SwiGLU) must agree on every position.
    #[test]
    fn seq_forward_matches_host_decode_path() {
        use crate::kv_cache::KvCache;
        use crate::residual::ForwardCtx;
        use modgrad_compute::backend::CpuBackend;
        let m = tiny_model(7);
        let toks: Vec<u32> = vec![3, 17, 42, 8, 8, 1, 49, 20, 11];
        let seq = m.forward_seq_logits(&toks);
        let c = &m.config;
        let kv = KvCache::new(c.num_layers, c.num_kv_heads, c.head_dim, c.model_dim, c.max_seq_len);
        let mut kv = kv.prefill(0).start_decode();
        let mut ctx = ForwardCtx::new(c.model_dim.get());
        let be = CpuBackend::new();
        let vocab = c.vocab_size.get();
        let mut maxd = 0.0f32;
        for (t, &id) in toks.iter().enumerate() {
            let lg = m.forward_one(id as usize, &mut kv, &mut ctx, &be);
            for j in 0..vocab { maxd = maxd.max((lg[j] - seq[t * vocab + j]).abs()); }
        }
        assert!(maxd < 1e-4, "seq vs host decode max diff {maxd}");
    }

    /// FD gradcheck of the input-gradient backward: d CE / d embeddings
    /// through 3 blocks (GQA, RoPE + NoPE) + final norm + tied head, with
    /// two packed segments.
    #[test]
    fn seq_backward_input_grad_matches_fd() {
        let m = tiny_model(11);
        let toks: Vec<u32> = vec![3, 17, 42, 8, 8, 1, 49];
        let segs = vec![Segment { start: 0, len: 4 }, Segment { start: 4, len: 3 }];
        let rows = vec![1usize, 3, 5, 6];
        let targets = vec![5u32, 9, 0, 33];
        let vocab = m.config.vocab_size.get();
        let d = m.config.model_dim.get();
        let loss_of = |h0: &[f32]| -> f64 {
            let mut h = h0.to_vec();
            m.forward_blocks_seq(&mut h, &segs, 0..m.blocks.len());
            let (lg, _) = m.logits_rows(&h, &rows);
            cross_entropy_rows(&lg, &targets, vocab).0 as f64
        };
        let h0 = m.embed_seq(&toks);
        // analytic
        let mut h = h0.clone();
        let mut saved: Vec<BlockSaved> = vec![BlockSaved::default(); m.blocks.len()];
        for (li, b) in m.blocks.iter().enumerate() {
            b.forward_seq(&mut h, &segs, &m.rope, &m.lambdas, Some(&mut saved[li]));
        }
        let (lg, _) = m.logits_rows(&h, &rows);
        let (_, dl) = cross_entropy_rows(&lg, &targets, vocab);
        let mut dh = vec![0.0f32; h.len()];
        m.backward_logits_rows(&h, &rows, &dl, &mut dh);
        for li in (0..m.blocks.len()).rev() {
            m.blocks[li].backward_seq_input(&mut dh, &saved[li], &segs, &m.rope, &m.lambdas);
        }
        let mut worst = 0.0f64;
        let eps = 1e-2f32;
        for idx in (0..toks.len() * d).step_by(5) {
            let mut hp = h0.clone(); hp[idx] += eps;
            let mut hm = h0.clone(); hm[idx] -= eps;
            let fd = (loss_of(&hp) - loss_of(&hm)) / (2.0 * eps as f64);
            let a = dh[idx] as f64;
            let rel = (fd - a).abs() / (fd.abs().max(a.abs()).max(1e-3));
            worst = worst.max(rel);
            assert!(rel < 3e-2, "idx {idx}: fd {fd:.6} vs analytic {a:.6} (rel {rel:.3})");
        }
        eprintln!("seq input-grad gradcheck: worst rel err {worst:.2e}");
    }

    /// Backward-path scale guard: an analytic gradient whose backward uses a
    /// query scale √2 off from the forward's must FAIL the FD check (the
    /// passing check above uses the same `query_scale()` in both).
    #[test]
    fn backward_with_wrong_query_scale_fails_fd() {
        let m = tiny_model(11);
        let toks: Vec<u32> = vec![3, 17, 42, 8, 8, 1, 49];
        let segs = single_segment(toks.len());
        let rows = vec![2usize, 4, 6];
        let targets = vec![5u32, 9, 33];
        let vocab = m.config.vocab_size.get();
        let h0 = m.embed_seq(&toks);
        let loss_of = |h0: &[f32]| -> f64 {
            let mut h = h0.to_vec();
            m.forward_blocks_seq(&mut h, &segs, 0..m.blocks.len());
            cross_entropy_rows(&m.logits_rows(&h, &rows).0, &targets, vocab).0 as f64
        };
        let grad = |bwd_mult: f32| -> Vec<f32> {
            let mut h = h0.clone();
            let mut saved = vec![BlockSaved::default(); m.blocks.len()];
            for (li, b) in m.blocks.iter().enumerate() {
                b.forward_seq(&mut h, &segs, &m.rope, &m.lambdas, Some(&mut saved[li]));
            }
            let (_, dl) = cross_entropy_rows(&m.logits_rows(&h, &rows).0, &targets, vocab);
            let mut dh = vec![0.0f32; h.len()];
            m.backward_logits_rows(&h, &rows, &dl, &mut dh);
            set_query_scale_mult_for_test(bwd_mult);
            for li in (0..m.blocks.len()).rev() {
                m.blocks[li].backward_seq_input(&mut dh, &saved[li], &segs, &m.rope, &m.lambdas);
            }
            set_query_scale_mult_for_test(1.0);
            dh
        };
        // Directional derivative along a fixed random direction.
        let mut r = Rng(5);
        let u: Vec<f32> = (0..h0.len()).map(|_| r.next()).collect();
        let eps = 1e-2f32;
        let hp: Vec<f32> = h0.iter().zip(&u).map(|(a, b)| a + eps * b).collect();
        let hm: Vec<f32> = h0.iter().zip(&u).map(|(a, b)| a - eps * b).collect();
        let fd = (loss_of(&hp) - loss_of(&hm)) / (2.0 * eps as f64);
        let dot = |g: &[f32]| g.iter().zip(&u).map(|(a, b)| (*a as f64) * (*b as f64)).sum::<f64>();
        let rel = |a: f64| (a - fd).abs() / a.abs().max(fd.abs());
        let (good, bad) = (dot(&grad(1.0)), dot(&grad(std::f32::consts::SQRT_2)));
        eprintln!("fd {fd:.5} | consistent scale {good:.5} (rel {:.1e}) | bwd scale x√2 {bad:.5} (rel {:.1e})", rel(good), rel(bad));
        assert!(rel(good) < 1e-2);
        assert!(rel(bad) > 5e-2, "backward scale error not detected by the FD check");
    }

    #[test]
    fn gemm_helpers_match_naive() {
        let (m, k, n) = (5, 37, 70);
        let x: Vec<f32> = (0..m * k).map(|i| ((i * 7 % 13) as f32 - 6.0) * 0.1).collect();
        let w: Vec<f32> = (0..n * k).map(|i| ((i * 5 % 11) as f32 - 5.0) * 0.1).collect();
        let mut y = vec![0.0f32; m * n];
        gemm_nt(&x, WeightView::F32(&w), &mut y, m, k, n);
        for i in 0..m { for j in 0..n {
            let r: f32 = (0..k).map(|p| x[i * k + p] * w[j * k + p]).sum();
            assert!((r - y[i * n + j]).abs() < 1e-4);
        }}
        let mut dx = vec![1.0f32; m * k];
        gemm_nn(&y, WeightView::F32(&w), &mut dx, m, n, k, true);
        for i in 0..m { for p in 0..k {
            let r: f32 = 1.0 + (0..n).map(|j| y[i * n + j] * w[j * k + p]).sum::<f32>();
            assert!((r - dx[i * k + p]).abs() < 1e-3 * (1.0 + r.abs()));
        }}
    }

    /// bf16 kernels equal the f32 kernels run on the same values widened,
    /// across tile boundaries (n, k > the 64-row tile).
    #[test]
    fn bf16_gemms_match_f32_on_widened_weights() {
        use super::super::tensor::f32_to_bf16;
        let (m, k, n) = (7, 150, 203);
        let x: Vec<f32> = (0..m * k).map(|i| ((i * 7 % 13) as f32 - 6.0) * 0.1).collect();
        let wb: Vec<u16> = (0..n * k).map(|i| f32_to_bf16(((i * 5 % 11) as f32 - 5.0) * 0.037)).collect();
        let wf: Vec<f32> = wb.iter().map(|&b| bf16_to_f32(b)).collect();
        let (mut yf, mut yb) = (vec![0.0f32; m * n], vec![0.0f32; m * n]);
        gemm_nt(&x, WeightView::F32(&wf), &mut yf, m, k, n);
        gemm_nt(&x, WeightView::Bf16(&wb), &mut yb, m, k, n);
        for (a, b) in yf.iter().zip(&yb) { assert!((a - b).abs() <= 1e-5 * (1.0 + a.abs()), "{a} vs {b}"); }
        let (mut df, mut db) = (vec![0.5f32; m * k], vec![0.5f32; m * k]);
        gemm_nn(&yf, WeightView::F32(&wf), &mut df, m, n, k, true);
        gemm_nn(&yf, WeightView::Bf16(&wb), &mut db, m, n, k, true);
        for (a, b) in df.iter().zip(&db) { assert!((a - b).abs() <= 1e-5 * (1.0 + a.abs()), "{a} vs {b}"); }
    }

    /// A model stored in bf16 computes what its f32 twin (same weights,
    /// rounded to bf16 but stored as f32) computes: logits and input
    /// gradients, so generation, scoring and training a read all carry over.
    #[test]
    fn bf16_model_matches_its_rounded_f32_twin() {
        use super::super::tensor::f32_to_bf16;
        let round = |v: &mut Vec<f32>| v.iter_mut().for_each(|x| *x = bf16_to_f32(f32_to_bf16(*x)));
        let mut a = tiny_model(11);
        round(&mut a.embed.data);
        round(&mut a.lm_head.data);
        for b in &mut a.blocks {
            let w = &mut b.attn.weights;
            round(&mut w.wq.data); round(&mut w.wk.data); round(&mut w.wv.data); round(&mut w.wo.data);
            let m = b.swiglu.as_mut().unwrap();
            round(&mut m.weights.gate.data); round(&mut m.weights.up.data); round(&mut m.weights.down.data);
        }
        let b = tiny_model(11).into_bf16_weights();
        assert!(b.blocks[0].attn.weights.wq.is_bf16() && b.embed.is_bf16());
        let toks: Vec<u32> = vec![3, 17, 42, 8, 8, 1, 49];
        let segs = vec![Segment { start: 0, len: 4 }, Segment { start: 4, len: 3 }];
        let rows = vec![1usize, 3, 5, 6];
        let targets = vec![5u32, 9, 0, 33];
        let vocab = a.config.vocab_size.get();
        let run = |m: &GptModel| -> (Vec<f32>, Vec<f32>) {
            let mut h = m.embed_seq(&toks);
            let mut saved: Vec<BlockSaved> = vec![BlockSaved::default(); m.blocks.len()];
            for (li, blk) in m.blocks.iter().enumerate() { blk.forward_seq(&mut h, &segs, &m.rope, &m.lambdas, Some(&mut saved[li])); }
            let (lg, _) = m.logits_rows(&h, &rows);
            let (_, dl) = cross_entropy_rows(&lg, &targets, vocab);
            let mut dh = vec![0.0f32; h.len()];
            m.backward_logits_rows(&h, &rows, &dl, &mut dh);
            for li in (0..m.blocks.len()).rev() { m.blocks[li].backward_seq_input(&mut dh, &saved[li], &segs, &m.rope, &m.lambdas); }
            (lg, dh)
        };
        let ((la, ga), (lb, gb)) = (run(&a), run(&b));
        for (x, y) in la.iter().zip(&lb).chain(ga.iter().zip(&gb)) {
            assert!((x - y).abs() <= 1e-5 * (1.0 + x.abs()), "{x} vs {y}");
        }
    }
}

#[cfg(test)]
mod mem_kv_tests {
    use super::*;

    fn rows(n: usize, d: usize, s: f32) -> Vec<f32> {
        (0..n * d).map(|i| ((i as f32) * s).sin()).collect()
    }

    /// On a NoPE layer, B's rows in a joint [A; B] pass equal B alone with
    /// A's captured K/V injected as memory. (One block: A's K/V depend only
    /// on A; no positions to disagree.)
    #[test]
    fn nope_prefix_equivalence() {
        let lm = tiny_llama_model(7);
        let blk = &lm.blocks[2];
        assert!(!blk.attn.use_rope);
        let d = lm.config.model_dim.get();
        let (na, nb) = (5usize, 4usize);
        let a = rows(na, d, 0.37);
        let b = rows(nb, d, 0.91);
        let mut joint: Vec<f32> = a.iter().chain(&b).copied().collect();
        blk.forward_seq(&mut joint, &[Segment { start: 0, len: na + nb }], &lm.rope, &lm.lambdas, None);
        let mut a_h = a.clone();
        let mut cap = KvCapture::default();
        blk.forward_seq_mem(&mut a_h, &[Segment { start: 0, len: na }], &lm.rope, &lm.lambdas, None, Some(&mut cap), None);
        assert_eq!(cap.rows, na);
        let mut b_h = b.clone();
        let mem = MemKv { keys: &cap.keys, values: &cap.values, n: na };
        blk.forward_seq_mem(&mut b_h, &[Segment { start: 0, len: nb }], &lm.rope, &lm.lambdas, Some(mem), None, None);
        let max = joint[na * d..].iter().zip(&b_h).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert!(max < 1e-5, "joint vs injected max |Δ| {max}");
        // And memory matters: without it B's output differs.
        let mut b_plain = b.clone();
        blk.forward_seq(&mut b_plain, &[Segment { start: 0, len: nb }], &lm.rope, &lm.lambdas, None);
        let diff = joint[na * d..].iter().zip(&b_plain).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert!(diff > 1e-3, "memory had no effect");
    }

    #[test]
    fn no_memory_is_forward_seq() {
        let lm = tiny_llama_model(3);
        let d = lm.config.model_dim.get();
        for blk in &lm.blocks {
            let x = rows(6, d, 0.23);
            let (mut p, mut q) = (x.clone(), x.clone());
            blk.forward_seq(&mut p, &[Segment { start: 0, len: 6 }], &lm.rope, &lm.lambdas, None);
            blk.forward_seq_mem(&mut q, &[Segment { start: 0, len: 6 }], &lm.rope, &lm.lambdas, None, None, None);
            assert_eq!(p, q);
        }
    }

    #[test]
    #[should_panic(expected = "RoPE layer")]
    fn memory_on_rope_layer_is_refused() {
        let lm = tiny_llama_model(3);
        let blk = &lm.blocks[0];
        assert!(blk.attn.use_rope);
        let d = lm.config.model_dim.get();
        let kvd = 2 * 8;
        let (k, v) = (vec![0.1f32; kvd], vec![0.2f32; kvd]);
        let mut h = rows(2, d, 0.5);
        blk.forward_seq_mem(&mut h, &[Segment { start: 0, len: 2 }], &lm.rope, &lm.lambdas,
            Some(MemKv { keys: &k, values: &v, n: 1 }), None, None);
    }
}

#[cfg(test)]
mod incremental_tests {
    use super::*;

    /// Prefill + token-by-token decoding equals one full forward, per block,
    /// on RoPE and NoPE layers.
    #[test]
    fn incremental_equals_full() {
        let lm = tiny_llama_model(11);
        let d = lm.config.model_dim.get();
        let x: Vec<f32> = (0..9 * d).map(|i| ((i as f32) * 0.31).sin()).collect();
        for blk in &lm.blocks {
            let mut full = x.clone();
            blk.forward_seq(&mut full, &[Segment { start: 0, len: 9 }], &lm.rope, &lm.lambdas, None);
            let mut cache = LayerCache::default();
            let mut pre = x[..5 * d].to_vec();
            blk.forward_incremental(&mut pre, &lm.rope, &lm.lambdas, &mut cache, None);
            let mut got = pre;
            for t in 5..9 {
                let mut row = x[t * d..(t + 1) * d].to_vec();
                blk.forward_incremental(&mut row, &lm.rope, &lm.lambdas, &mut cache, None);
                got.extend(row);
            }
            let max = full.iter().zip(&got).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max < 1e-4, "layer {}: max |Δ| {max}", blk.layer_idx.get());
            assert_eq!(cache.rows, 9);
        }
    }

    #[test]
    fn cache_mass_and_eviction_bookkeeping() {
        let lm = tiny_llama_model(5);
        let d = lm.config.model_dim.get();
        let blk = &lm.blocks[0];
        let (nh, nkv, hd) = blk.attn.head_dims();
        let x: Vec<f32> = (0..7 * d).map(|i| ((i as f32) * 0.17).cos()).collect();
        // Total mass = one unit per head per query (no memory).
        let mut c = LayerCache::default();
        let mut h = x[..4 * d].to_vec();
        blk.forward_incremental(&mut h, &lm.rope, &lm.lambdas, &mut c, None);
        let total: f32 = c.mass.iter().sum();
        assert!((total - (4 * nh) as f32).abs() < 1e-3, "mass {total}");
        // Retaining every row changes nothing.
        let mut a = c.clone();
        let mut b = c.clone();
        a.retain_rows(&[0, 1, 2, 3], nkv * hd);
        let (mut ya, mut yb) = (x[4 * d..5 * d].to_vec(), x[4 * d..5 * d].to_vec());
        blk.forward_incremental(&mut ya, &lm.rope, &lm.lambdas, &mut a, None);
        blk.forward_incremental(&mut yb, &lm.rope, &lm.lambdas, &mut b, None);
        assert_eq!(ya, yb);
        // After eviction, positions keep counting (next_pos), rows shrink.
        let mut e = c.clone();
        e.retain_rows(&[0, 3], nkv * hd);
        assert_eq!((e.rows, e.next_pos), (2, 4));
        let mut y = x[4 * d..5 * d].to_vec();
        blk.forward_incremental(&mut y, &lm.rope, &lm.lambdas, &mut e, None);
        assert_eq!((e.rows, e.next_pos), (3, 5));
    }
}

#[cfg(test)]
mod weight_grad_tests {
    use super::*;

    /// Every weight's analytic gradient matches central differences on a
    /// tiny model (GQA, RoPE and a NoPE layer, tied embeddings).
    #[test]
    fn lm_grads_match_finite_differences() {
        let mut model = tiny_llama_model(11);
        let toks: Vec<u32> = vec![3, 17, 42, 8, 9, 1, 30, 22, 5];
        let segs = [Segment { start: 0, len: 5 }, Segment { start: 5, len: 4 }];
        let rows: Vec<usize> = vec![0, 1, 2, 3, 5, 6, 7];
        let targets: Vec<u32> = vec![17, 42, 8, 9, 1, 30, 22];
        let (_, g) = model.lm_grads(&toks, &segs, &rows, &targets);
        let parts: Vec<Vec<f32>> = g.parts().into_iter().cloned().collect();
        let loss = |m: &GptModel| m.lm_grads(&toks, &segs, &rows, &targets).0 as f64;
        let n_parts = parts.len();
        for pi in 0..n_parts {
            let len = parts[pi].len();
            for probe in [0usize, len / 3, len - 1] {
                let eps = 1e-2f32;
                let orig = { let p = &mut model.params_mut()[pi]; let o = p[probe]; p[probe] = o + eps; o };
                model.retie();
                let lp = loss(&model);
                model.params_mut()[pi][probe] = orig - eps;
                model.retie();
                let lm = loss(&model);
                model.params_mut()[pi][probe] = orig;
                model.retie();
                let fd = (lp - lm) / (2.0 * eps as f64);
                let an = parts[pi][probe] as f64;
                assert!((fd - an).abs() < 2e-2 * (fd.abs() + an.abs()) + 2e-4, "part {pi} index {probe}: fd {fd} vs analytic {an}");
            }
        }
    }
}

#[cfg(test)]
mod prefix_bias_tests {
    use super::*;

    /// A very negative memory bias shuts the memory out: the text rows equal
    /// a forward without any prefix (RoPE is relative, so the offset alone
    /// changes nothing).
    #[test]
    fn closed_gate_equals_no_memory() {
        let m = tiny_llama_model(21);
        let d = m.config.model_dim.get();
        let (_, nkv, hd) = m.blocks[0].attn.head_dims();
        let kvd = nkv * hd;
        let toks = [3u32, 17, 42, 8, 9];
        let segs = [Segment { start: 0, len: toks.len() }];
        let mk: Vec<f32> = (0..4 * kvd).map(|i| ((i * 7 % 13) as f32 - 6.0) * 0.3).collect();
        let mv: Vec<f32> = (0..4 * kvd).map(|i| ((i * 5 % 11) as f32 - 5.0) * 0.3).collect();
        let b = &m.blocks[0];
        let mut plain = m.embed_seq(&toks);
        b.forward_seq(&mut plain, &segs, &m.rope, &m.lambdas, None);
        let mut shut = m.embed_seq(&toks);
        b.forward_seq_prefix(&mut shut, &segs, &m.rope, &m.lambdas, MemPrefix { keys: &mk, values: &mv, n: 4, bias: -1e4 }, None);
        for (a, c) in plain.iter().zip(&shut) { assert!((a - c).abs() < 1e-4, "{a} vs {c}"); }
        let mut open = m.embed_seq(&toks);
        b.forward_seq_prefix(&mut open, &segs, &m.rope, &m.lambdas, MemPrefix { keys: &mk, values: &mv, n: 4, bias: 0.0 }, None);
        assert!(plain.iter().zip(&open).any(|(a, c)| (a - c).abs() > 1e-3), "an open memory must change something");
        let _ = d;
    }
}

#[cfg(test)]
mod head_hook_tests {
    use super::*;

    fn hidden(model: &GptModel, toks: &[u32]) -> Vec<f32> {
        let mut h = model.embed_seq(toks);
        model.forward_blocks_seq(&mut h, &single_segment(toks.len()), 0..model.blocks.len());
        h
    }

    /// Parallel tiled `gemm_tn_acc` equals the one-call serial sgemm,
    /// accumulating into a nonzero `dw`, on ragged shapes.
    #[test]
    fn gemm_tn_acc_parallel_matches_serial() {
        for &(m, n, k) in &[(37, 203, 150), (300, 1000, 70), (5, 3, 2)] {
            let dy: Vec<f32> = (0..m * n).map(|i| ((i * 7 % 13) as f32 - 6.0) * 0.1).collect();
            let x: Vec<f32> = (0..m * k).map(|i| ((i * 5 % 11) as f32 - 5.0) * 0.1).collect();
            let init: Vec<f32> = (0..n * k).map(|i| ((i * 3 % 7) as f32 - 3.0) * 0.5).collect();
            let (mut a, mut b) = (init.clone(), init.clone());
            gemm_tn_acc(&dy, &x, &mut a, m, n, k);
            gemm_tn_acc_serial(&dy, &x, &mut b, m, n, k);
            for (u, v) in a.iter().zip(&b) { assert!((u - v).abs() < 1e-4 * (1.0 + v.abs()), "{u} vs {v} at {m}x{n}x{k}"); }
            assert!(a.iter().zip(&init).any(|(u, v)| u != v));
        }
    }

    /// The tiled nt / nn GEMMs match naive sums on shapes that split rows.
    #[test]
    fn tiled_gemms_match_naive() {
        let (m, k, n) = (300, 37, 150);
        let x: Vec<f32> = (0..m * k).map(|i| ((i * 7 % 13) as f32 - 6.0) * 0.1).collect();
        let w: Vec<f32> = (0..n * k).map(|i| ((i * 5 % 11) as f32 - 5.0) * 0.1).collect();
        let mut y = vec![0.0f32; m * n];
        gemm_nt(&x, WeightView::F32(&w), &mut y, m, k, n);
        for i in (0..m).step_by(7) { for j in 0..n {
            let r: f32 = (0..k).map(|p| x[i * k + p] * w[j * k + p]).sum();
            assert!((r - y[i * n + j]).abs() < 1e-4 * (1.0 + r.abs()));
        }}
        let mut dx = vec![1.0f32; m * k];
        gemm_nn(&y, WeightView::F32(&w), &mut dx, m, n, k, true);
        for i in (0..m).step_by(7) { for p in 0..k {
            let r: f32 = 1.0 + (0..n).map(|j| y[i * n + j] * w[j * k + p]).sum::<f32>();
            assert!((r - dx[i * k + p]).abs() < 1e-3 * (1.0 + r.abs()));
        }}
    }

    /// The chunked head (ragged chunks of 3 over 7 rows) equals the
    /// unchunked logits → `cross_entropy_rows` → backward composition, and
    /// its gradients match central differences.
    #[test]
    fn chunked_head_matches_unchunked_and_fd() {
        let mut model = tiny_llama_model(5);
        let (d, vocab) = (model.config.model_dim.get(), model.config.vocab_size.get());
        let toks: Vec<u32> = vec![3, 17, 42, 8, 9, 1, 30, 22, 5];
        let h = hidden(&model, &toks);
        let rows: Vec<usize> = vec![0, 2, 3, 4, 5, 7, 8];
        let targets: Vec<u32> = vec![4, 41, 8, 0, 49, 30, 2];
        // Reference: whole-batch logits.
        let (logits, normed) = model.logits_rows(&h, &rows);
        let (ref_loss, d_logits) = cross_entropy_rows(&logits, &targets, vocab);
        let mut ref_head = vec![0.0f32; vocab * d];
        gemm_tn_acc_serial(&d_logits, &normed, &mut ref_head, rows.len(), vocab, d);
        let mut ref_dh = vec![0.0f32; h.len()];
        model.backward_logits_rows(&h, &rows, &d_logits, &mut ref_dh);
        // Chunked.
        let (mut head, mut dn, mut dh) = (vec![0.0f32; vocab * d], vec![0.0f32; d], vec![0.0f32; h.len()]);
        let loss = model.head_loss(&h, &rows, &targets, 3, Some(HeadBack { d_head: &mut head, d_norm: &mut dn, dh: &mut dh }));
        assert!((loss - ref_loss).abs() < 1e-5, "loss {loss} vs {ref_loss}");
        let close = |a: &[f32], b: &[f32], what: &str| for (i, (u, v)) in a.iter().zip(b).enumerate() {
            assert!((u - v).abs() < 1e-5 + 1e-4 * v.abs(), "{what}[{i}]: {u} vs {v}");
        };
        close(&head, &ref_head, "d_head");
        close(&dh, &ref_dh, "dh");
        // Forward-only path gives the same loss.
        assert!((model.head_loss(&h, &rows, &targets, 2, None) - ref_loss).abs() < 1e-5);
        // Finite differences on h, the head weight and the final-norm gain.
        let eps = 1e-2f32;
        let check = |fd: f32, an: f32, what: String| assert!((fd - an).abs() < 2e-2 * (fd.abs() + an.abs()) + 2e-4, "{what}: fd {fd} vs analytic {an}");
        for &i in &[0usize, d + 3, 3 * d + 7, 8 * d + d - 1] {
            let mut hp = h.clone(); hp[i] += eps;
            let mut hm = h.clone(); hm[i] -= eps;
            let fd = (model.head_loss(&hp, &rows, &targets, 3, None) - model.head_loss(&hm, &rows, &targets, 3, None)) / (2.0 * eps);
            check(fd, dh[i], format!("dh[{i}]"));
        }
        for &i in &[0usize, 41 * d + 2, 8 * d + 5, vocab * d - 1] {
            let o = model.lm_head.as_slice()[i];
            model.lm_head.as_mut_slice()[i] = o + eps;
            let lp = model.head_loss(&h, &rows, &targets, 3, None);
            model.lm_head.as_mut_slice()[i] = o - eps;
            let lm = model.head_loss(&h, &rows, &targets, 3, None);
            model.lm_head.as_mut_slice()[i] = o;
            check((lp - lm) / (2.0 * eps), head[i], format!("d_head[{i}]"));
        }
        for &j in &[0usize, d / 2, d - 1] {
            let o = model.final_norm.scale.as_slice()[j];
            model.final_norm.scale.as_mut_slice()[j] = o + eps;
            let lp = model.head_loss(&h, &rows, &targets, 3, None);
            model.final_norm.scale.as_mut_slice()[j] = o - eps;
            let lm = model.head_loss(&h, &rows, &targets, 3, None);
            model.final_norm.scale.as_mut_slice()[j] = o;
            check((lp - lm) / (2.0 * eps), dn[j], format!("d_norm[{j}]"));
        }
    }

    struct Fixed { add: Vec<(HookSite, Vec<f32>)>, grads: Vec<(HookSite, Vec<f32>)> }
    impl ResidualHook for Fixed {
        fn inject(&mut self, site: HookSite, _h: &[f32]) -> Option<Vec<f32>> {
            self.add.iter().find(|(s, _)| *s == site).map(|(_, a)| a.clone())
        }
        fn grad(&mut self, site: HookSite, dh: &[f32]) { self.grads.push((site, dh.to_vec())); }
    }

    fn setup() -> (GptModel, Vec<u32>, [Segment; 2], Vec<usize>, Vec<u32>) {
        (tiny_llama_model(11), vec![3, 17, 42, 8, 9, 1, 30, 22, 5],
         [Segment { start: 0, len: 5 }, Segment { start: 5, len: 4 }],
         vec![0, 1, 2, 3, 5, 6, 7], vec![17, 42, 8, 9, 1, 30, 22])
    }

    /// A zero addition at hook sites leaves loss and gradients exactly as
    /// without a hook, and hands back a gradient for each site, in backward
    /// order.
    #[test]
    fn zero_hint_changes_nothing() {
        let (model, toks, segs, rows, targets) = setup();
        let d = model.config.model_dim.get();
        let (l0, g0) = model.lm_grads(&toks, &segs, &rows, &targets);
        let sites = [HookSite::BeforeBlock(0), HookSite::BeforeBlock(2), HookSite::BeforeFinalNorm];
        let mut hk = Fixed { add: sites.iter().map(|&s| (s, vec![0.0; toks.len() * d])).collect(), grads: vec![] };
        let (l1, g1) = model.lm_grads_hooked(&toks, &segs, &rows, &targets, None, Some(&mut hk), HEAD_CHUNK);
        assert_eq!(l0, l1);
        for (a, b) in g0.parts().iter().zip(g1.parts()) { assert_eq!(*a, b); }
        let got: Vec<HookSite> = hk.grads.iter().map(|(s, _)| *s).collect();
        assert_eq!(got, vec![HookSite::BeforeFinalNorm, HookSite::BeforeBlock(2), HookSite::BeforeBlock(0)]);
        assert!((model.lm_loss(&toks, &segs, &rows, &targets, Some(&mut hk), 4) - l0).abs() < 1e-6);
    }

    /// The gradient handed back at a site matches finite differences of
    /// the loss w.r.t. that site's addition.
    #[test]
    fn hook_grad_matches_fd() {
        let (model, toks, segs, rows, targets) = setup();
        let d = model.config.model_dim.get();
        for site in [HookSite::BeforeBlock(0), HookSite::BeforeBlock(1), HookSite::BeforeFinalNorm] {
            let base: Vec<f32> = (0..toks.len() * d).map(|i| ((i * 7 % 13) as f32 - 6.0) * 0.05).collect();
            let mut hk = Fixed { add: vec![(site, base.clone())], grads: vec![] };
            model.lm_grads_hooked(&toks, &segs, &rows, &targets, None, Some(&mut hk), 3);
            let g = hk.grads[0].1.clone();
            let eps = 1e-2f32;
            for &i in &[1usize, 2 * d + 5, 6 * d + 9] {
                let mut p = base.clone(); p[i] += eps;
                let mut m = base.clone(); m[i] -= eps;
                let lp = model.lm_loss(&toks, &segs, &rows, &targets, Some(&mut Fixed { add: vec![(site, p)], grads: vec![] }), 3);
                let lm = model.lm_loss(&toks, &segs, &rows, &targets, Some(&mut Fixed { add: vec![(site, m)], grads: vec![] }), 3);
                let fd = (lp - lm) / (2.0 * eps);
                assert!((fd - g[i]).abs() < 2e-2 * (fd.abs() + g[i].abs()) + 2e-4, "{site:?}[{i}]: fd {fd} vs {}", g[i]);
            }
        }
    }

    /// The scalar per-row attention the GEMM version replaced.
    fn naive_attn(q: &[f32], k: &[f32], v: &[f32], s: Segment, nh: usize, nkv: usize, hd: usize) -> (Vec<Vec<f32>>, Vec<f32>) {
        let (qd, kvd, n) = (nh * hd, nkv * hd, s.len);
        let mut ctx = vec![0.0f32; (s.start + n) * qd];
        let mut probs = Vec::new();
        for h in 0..nh {
            let g = h / (nh / nkv);
            let mut p = vec![0.0f32; n * n];
            for t in 0..n {
                let qr = &q[(s.start + t) * qd + h * hd..][..hd];
                let row = &mut p[t * n..t * n + n];
                for u in 0..=t { row[u] = (0..hd).map(|i| qr[i] * k[(s.start + u) * kvd + g * hd + i]).sum(); }
                let mx = row[..=t].iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let sum: f32 = row[..=t].iter_mut().map(|x| { *x = (*x - mx).exp(); *x }).sum();
                for x in row[..=t].iter_mut() { *x /= sum; }
                for u in 0..=t { for i in 0..hd { ctx[(s.start + t) * qd + h * hd + i] += row[u] * v[(s.start + u) * kvd + g * hd + i]; } }
            }
            probs.push(p);
        }
        (probs, ctx)
    }

    /// GEMM attention over a segment spanning several row blocks matches
    /// the scalar reference; its backward matches FD of a random readout.
    #[test]
    fn blocked_attention_matches_reference() {
        let (nh, nkv, hd) = (4, 2, 8);
        let (qd, kvd) = (nh * hd, nkv * hd);
        let s = Segment { start: 3, len: 2 * ATT_BLOCK + 19 };
        let segs = [Segment { start: 0, len: 3 }, s];
        let rows = s.start + s.len;
        let r = |n: usize, seed: usize| -> Vec<f32> { (0..n).map(|i| (((i * 2654435761usize + seed) >> 7) % 1000) as f32 / 500.0 - 1.0).collect() };
        let (q, k, v) = (r(rows * qd, 1), r(rows * kvd, 2), r(rows * kvd, 3));
        let mut ctx = vec![0.0f32; rows * qd];
        let probs = attn_forward(&q, &k, &v, &mut ctx, &segs, nh, nkv, hd);
        let (rp, rc) = naive_attn(&q, &k, &v, s, nh, nkv, hd);
        for h in 0..nh { for (a, b) in probs[nh + h].iter().zip(&rp[h]) { assert!((a - b).abs() < 1e-5); } }
        for i in s.start * qd..rows * qd { assert!((ctx[i] - rc[i]).abs() < 1e-4, "ctx[{i}] {} vs {}", ctx[i], rc[i]); }
        // Backward vs FD of L = Σ ctx ⊙ w.
        let wsum = r(rows * qd, 9);
        let loss = |q: &[f32], k: &[f32], v: &[f32]| -> f64 {
            let mut c = vec![0.0f32; rows * qd];
            attn_forward(q, k, v, &mut c, &segs, nh, nkv, hd);
            c.iter().zip(&wsum).map(|(a, b)| (*a as f64) * (*b as f64)).sum()
        };
        let (mut dq, mut dk, mut dv) = (vec![9.0f32; rows * qd], vec![9.0f32; rows * kvd], vec![9.0f32; rows * kvd]);
        attn_backward(&q, &k, &v, &probs, &wsum, &mut dq, &mut dk, &mut dv, &segs, nh, nkv, hd);
        let eps = 1e-2f32;
        let fd = |which: usize, i: usize| -> f64 {
            let (mut a, mut b) = ([q.clone(), k.clone(), v.clone()], [q.clone(), k.clone(), v.clone()]);
            a[which][i] += eps; b[which][i] -= eps;
            (loss(&a[0], &a[1], &a[2]) - loss(&b[0], &b[1], &b[2])) / (2.0 * eps as f64)
        };
        for (which, an, len) in [(0usize, &dq, rows * qd), (1, &dk, rows * kvd), (2, &dv, rows * kvd)] {
            for i in [0, 5, len / 2, len - 3, (s.start + ATT_BLOCK + 1) * (len / rows) + 2] {
                let f = fd(which, i);
                assert!((f - an[i] as f64).abs() < 2e-2 * (f.abs() + an[i].abs() as f64) + 1e-3, "grad {which}[{i}]: fd {f} vs {}", an[i]);
            }
        }
    }
}

#[cfg(test)]
mod pre_hook_tests {
    use super::*;

    fn input(lm: &GptModel, t: usize) -> Vec<f32> {
        let d = lm.config.model_dim.get();
        (0..t * d).map(|i| ((i as f32) * 0.23).sin()).collect()
    }

    /// No hook: bit-identical to running the blocks one by one (the body
    /// `forward_blocks_seq` had before the hook existed).
    #[test]
    fn no_hook_is_bit_identical() {
        let lm = tiny_llama_model(21);
        let segs = single_segment(7);
        let mut want = input(&lm, 7);
        for b in &lm.blocks { b.forward_seq(&mut want, &segs, &lm.rope, &lm.lambdas, None); }
        let mut a = input(&lm, 7);
        lm.forward_blocks_seq(&mut a, &segs, 0..lm.blocks.len());
        let mut b = input(&lm, 7);
        lm.forward_blocks_seq_hooked(&mut b, &segs, 0..lm.blocks.len(), None, None);
        let mut c = input(&lm, 7);
        let mut noop = |_: usize, _: &mut [f32]| {};
        lm.forward_blocks_seq_hooked(&mut c, &segs, 0..lm.blocks.len(), None, Some(&mut noop));
        assert_eq!(a, want);
        assert_eq!(b, want);
        assert_eq!(c, want);
    }

    /// A row-wise, layer-dependent rewrite before blocks 0 and 2.
    fn rewrite(li: usize, h: &mut [f32]) {
        if li % 2 == 0 {
            for (i, x) in h.iter_mut().enumerate() { *x = 1.1 * *x + 0.01 * ((li + i % 32) as f32); }
        }
    }

    /// The hook runs before its block, on every row, and equals inserting the
    /// rewrite by hand; between `forward_incremental` calls (new rows only) it
    /// gives the same rows as the hooked sequence forward.
    #[test]
    fn hook_runs_before_each_block_and_matches_incremental() {
        let lm = tiny_llama_model(22);
        let d = lm.config.model_dim.get();
        let t = 9;
        let segs = single_segment(t);
        let mut want = input(&lm, t);
        for (li, b) in lm.blocks.iter().enumerate() {
            rewrite(li, &mut want);
            b.forward_seq(&mut want, &segs, &lm.rope, &lm.lambdas, None);
        }
        let mut seen = Vec::new();
        let mut got = input(&lm, t);
        let mut hook = |li: usize, h: &mut [f32]| { seen.push((li, h.len())); rewrite(li, h); };
        lm.forward_blocks_seq_hooked(&mut got, &segs, 0..lm.blocks.len(), None, Some(&mut hook));
        assert_eq!(got, want);
        assert_eq!(seen, (0..lm.blocks.len()).map(|li| (li, t * d)).collect::<Vec<_>>());

        let x = input(&lm, t);
        let mut caches = vec![LayerCache::default(); lm.blocks.len()];
        let mut inc = Vec::new();
        for (r0, r1) in [(0, 5), (5, 6), (6, 7), (7, 9)] {
            let mut h = x[r0 * d..r1 * d].to_vec();
            for (li, b) in lm.blocks.iter().enumerate() {
                rewrite(li, &mut h);
                b.forward_incremental(&mut h, &lm.rope, &lm.lambdas, &mut caches[li], None);
            }
            inc.extend(h);
        }
        let max = want.iter().zip(&inc).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max < 1e-4, "incremental vs hooked seq: max |Δ| {max}");
    }
}
