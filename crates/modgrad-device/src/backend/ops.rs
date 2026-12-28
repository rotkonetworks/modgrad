//! Function façade over the [`Op`] IR + [`registry`] dispatcher.
//!
//! Callers write `ops::matmul_nt(a, w, y, Some(bias), m, k, n)?` instead
//! of the longer `registry().dispatch(&mut Op::MatmulNT { .. })?`
//! boilerplate. Each function builds the corresponding `Op` variant
//! internally and routes through the process-wide backend registry.
//!
//! This is the JAX-style "server as a function" UX surface: each op is a
//! plain function call, not an IR term the caller assembles. The
//! underlying [`Op`] enum, [`registry`], and [`Backend`](super::Backend)
//! trait remain the extension surface for SDK authors — parity tests and
//! new backends still speak to the IR directly.
//!
//! Function signatures mirror the [`Op`] variant fields verbatim
//! (same order, same types, same `'a` lifetime behavior) so migrating
//! between the two forms is mechanical. Variants that already carry an
//! args struct ([`AdamWArgs`], [`SyncBackwardScatterArgs`]) take that
//! struct directly.
//!
//! # Error propagation
//!
//! Every façade fn returns `Result<(), BackendError>` — dispatch failures
//! (hipBLAS non-zero, KFD kernel crash, `Unsupported` slipping past a
//! backend's `supports()` check) surface as an error the caller owns.
//!
//! This matters because a `.expect(...)` *inside* a façade fn would
//! unwind directly through the live hipBLAS / cudarc C FFI frame below
//! it — UB-adjacent on most toolchains, and the exact hazard cudarc's
//! own `OnceLock` panic-propagation workaround was built to avoid.
//! Pushing the panic point up to caller code (training loops, optimiser
//! steps) keeps unwinds on pure-Rust stacks.
//!
//! Callers that truly cannot recover still write `.expect("<op> dispatch")`
//! at the call site — the failure mode is identical, but it now lives
//! one frame above the FFI boundary.
//!
//! [`Op`]: super::Op
//! [`registry`]: super::registry
//! [`AdamWArgs`]: super::AdamWArgs
//! [`SyncBackwardScatterArgs`]: super::SyncBackwardScatterArgs

use super::op::{ActivationMode, AdamWArgs, BinaryOpKind, Op, QuantKind, SyncBackwardScatterArgs};
use super::BackendError;

// ─── dense linear algebra ────────────────────────────────

/// `C = A @ B`. See [`Op::MatmulNN`](super::Op::MatmulNN).
#[inline]
pub fn matmul_nn(
    a: &[f32], b: &[f32], out: &mut [f32], bias: Option<&[f32]>,
    m: usize, k: usize, n: usize,
) -> Result<(), BackendError> {
    let mut op = Op::MatmulNN { a, b, out, bias, m, k, n };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

/// `C = A @ B^T`. See [`Op::MatmulNT`](super::Op::MatmulNT).
#[inline]
pub fn matmul_nt(
    a: &[f32], b: &[f32], out: &mut [f32], bias: Option<&[f32]>,
    m: usize, k: usize, n: usize,
) -> Result<(), BackendError> {
    let mut op = Op::MatmulNT { a, b, out, bias, m, k, n };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

/// `C = A^T @ B`. See [`Op::MatmulTN`](super::Op::MatmulTN).
#[inline]
pub fn matmul_tn(
    a: &[f32], b: &[f32], out: &mut [f32], bias: Option<&[f32]>,
    m: usize, k: usize, n: usize,
) -> Result<(), BackendError> {
    let mut op = Op::MatmulTN { a, b, out, bias, m, k, n };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

/// Forward matvec. See [`Op::Matvec`](super::Op::Matvec).
#[inline]
pub fn matvec(
    x: &[f32], weight: &[f32], bias: &[f32], out: &mut [f32],
    out_dim: usize, in_dim: usize, quant: QuantKind,
) -> Result<(), BackendError> {
    let mut op = Op::Matvec { x, weight, bias, out, out_dim, in_dim, quant };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

/// Transposed matvec. See [`Op::MatvecT`](super::Op::MatvecT).
#[inline]
pub fn matvec_t(
    d_out: &[f32], weight: &[f32], d_input: &mut [f32],
    out_dim: usize, in_dim: usize,
) -> Result<(), BackendError> {
    let mut op = Op::MatvecT { d_out, weight, d_input, out_dim, in_dim };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

/// Device-resident matvec: `out = weight @ x + bias` where all
/// operands are hip device pointers. Caller must guarantee the
/// pointers stay valid for the duration of this call (typically
/// they come from owned `HipBuffer`s).
///
/// # Safety
/// Caller is responsible for:
/// - All pointers are valid hip-device pointers from the same context.
/// - `out_dev` has at least `out_dim * 4` bytes allocated.
/// - `weight_dev` has `out_dim * in_dim * 4` bytes laid out row-major.
/// - `bias_dev` has `out_dim * 4` bytes.
/// - `x_dev` has at least `in_dim * 4` bytes.
///
/// Backends that don't support resident dispatch (CPU, KFD, others)
/// return `Unsupported` and the caller must fall back to the
/// host-slice `matvec` path.
#[inline]
pub unsafe fn matvec_resident(
    x_dev: *const f32,
    weight_dev: *const f32,
    bias_dev: *const f32,
    out_dev: *mut f32,
    out_dim: usize,
    in_dim: usize,
) -> Result<(), BackendError> {
    let mut op = Op::MatvecResident {
        x_dev, weight_dev, bias_dev, out_dev, out_dim, in_dim,
    };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

/// Device-resident transposed matvec: `d_input = W^T · d_out`.
/// See [`Op::MatvecTResident`](super::Op::MatvecTResident).
///
/// First backward primitive on the Path C cascade — lets
/// `Linear<D>::backward` compute the input gradient without leaving
/// the device.
///
/// # Safety
/// Caller is responsible for:
/// - All pointers are valid hip-device pointers from the same context.
/// - `d_out_dev` covers at least `out_dim * 4` bytes.
/// - `weight_dev` covers at least `out_dim * in_dim * 4` bytes (row-major).
/// - `d_input_dev` covers at least `in_dim * 4` bytes (writable).
/// - **`d_input_dev` does not alias `weight_dev` or `d_out_dev`.** rocBLAS
///   `hipblasSgemv` reads the input vector and matrix while writing the
///   output; aliased pointers produce undefined output.
/// - The output is **overwritten** (β=0); pre-existing contents of
///   `d_input_dev` are discarded, not accumulated.
/// - The pointers stay valid for the duration of this call.
#[inline]
pub unsafe fn matvec_t_resident(
    d_out_dev: *const f32,
    weight_dev: *const f32,
    d_input_dev: *mut f32,
    out_dim: usize,
    in_dim: usize,
) -> Result<(), BackendError> {
    let mut op = Op::MatvecTResident {
        d_out_dev, weight_dev, d_input_dev, out_dim, in_dim,
    };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

/// Device-resident accumulating outer product: `accum += a ⊗ b`.
/// See [`Op::OuterProductAccResident`](super::Op::OuterProductAccResident).
///
/// # Safety
/// Caller is responsible for:
/// - Pointers valid + same context.
/// - `a_dev` ≥ `m * 4` bytes, `b_dev` ≥ `n * 4` bytes, `accum_dev` ≥ `m * n * 4` bytes.
/// - **`accum_dev` does not alias `a_dev` or `b_dev`.** Implemented as
///   `hipblasSgemm` with `β=1`, which reads both inputs while writing
///   the output.
/// - The output **accumulates** (β=1) — caller must zero `accum_dev`
///   before the first call if a fresh gradient is desired.
/// - Lifetime ≥ this call.
#[inline]
pub unsafe fn outer_product_acc_resident(
    a_dev: *const f32,
    b_dev: *const f32,
    accum_dev: *mut f32,
    m: usize,
    n: usize,
) -> Result<(), BackendError> {
    let mut op = Op::OuterProductAccResident { a_dev, b_dev, accum_dev, m, n };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

/// Device-resident SAXPY: `y = alpha * x + y` over `n` f32s.
/// See [`Op::AxpyResident`](super::Op::AxpyResident).
///
/// The general linear-combination primitive that subsumes both
/// `sgd_update_resident` (alpha = -lr) and the in-place sum that
/// `Tensor::add_assign` needs (alpha = 1). New callers should prefer
/// this; `sgd_update_resident` is retained as a named alias.
///
/// # Safety
/// Caller is responsible for:
/// - Pointers valid + same context.
/// - `y_dev` and `x_dev` ≥ `n * 4` bytes.
/// - **`y_dev` does not alias `x_dev`.** `hipblasSaxpy` does not support
///   `x == y` aliasing.
/// - Lifetime ≥ this call.
#[inline]
pub unsafe fn axpy_resident(
    y_dev: *mut f32,
    x_dev: *const f32,
    n: usize,
    alpha: f32,
) -> Result<(), BackendError> {
    let mut op = Op::AxpyResident { y_dev, x_dev, n, alpha };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

/// Device-resident SGD step: `w -= lr · g`.
/// See [`Op::SgdUpdateResident`](super::Op::SgdUpdateResident).
///
/// # Safety
/// Caller is responsible for:
/// - Pointers valid + same context.
/// - `w_dev` and `g_dev` ≥ `n * 4` bytes.
/// - **`w_dev` does not alias `g_dev`.** Implemented as `hipblasSaxpy`
///   which does not support `x == y` aliasing.
/// - Lifetime ≥ this call.
#[inline]
pub unsafe fn sgd_update_resident(
    w_dev: *mut f32,
    g_dev: *const f32,
    n: usize,
    lr: f32,
) -> Result<(), BackendError> {
    let mut op = Op::SgdUpdateResident { w_dev, g_dev, n, lr };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

/// Device-resident batched per-neuron matvec.
/// See [`Op::SuperLinearFwdResident`](super::Op::SuperLinearFwdResident).
///
/// # Safety
/// Caller is responsible for:
/// - All pointers are valid hip-device pointers from the same context.
/// - `x_dev`     covers at least `n_neurons * in_per * 4` bytes.
/// - `weight_dev` covers at least `n_neurons * out_per * in_per * 4` bytes.
/// - `bias_dev`   covers at least `n_neurons * out_per * 4` bytes.
/// - `out_dev`    covers at least `n_neurons * out_per * 4` bytes (writable).
/// - The pointers stay valid for the duration of this call.
#[inline]
pub unsafe fn super_linear_fwd_resident(
    x_dev: *const f32,
    weight_dev: *const f32,
    bias_dev: *const f32,
    out_dev: *mut f32,
    n_neurons: usize,
    in_per: usize,
    out_per: usize,
) -> Result<(), BackendError> {
    let mut op = Op::SuperLinearFwdResident {
        x_dev, weight_dev, bias_dev, out_dev,
        n_neurons, in_per, out_per,
    };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

/// Device-resident batched per-neuron SuperLinear backward — gradient w.r.t. weights.
/// See [`Op::SuperLinearBwdDwResident`](super::Op::SuperLinearBwdDwResident).
///
/// # Safety
/// Caller is responsible for:
/// - All pointers are valid hip-device pointers from the same context.
/// - `d_out_dev`    covers at least `n_neurons * out_per * 4` bytes.
/// - `trace_dev`    covers at least `n_neurons * in_per * 4` bytes.
/// - `d_weight_dev` covers at least `n_neurons * out_per * in_per * 4` bytes (writable, accumulated).
/// - The pointers stay valid for the duration of this call.
#[inline]
pub unsafe fn super_linear_bwd_dw_resident(
    d_out_dev: *const f32,
    trace_dev: *const f32,
    d_weight_dev: *mut f32,
    n_neurons: usize,
    in_per: usize,
    out_per: usize,
) -> Result<(), BackendError> {
    let mut op = Op::SuperLinearBwdDwResident {
        d_out_dev, trace_dev, d_weight_dev,
        n_neurons, in_per, out_per,
    };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

/// Device-resident batched per-neuron SuperLinear backward — gradient w.r.t. input trace.
/// See [`Op::SuperLinearBwdDxResident`](super::Op::SuperLinearBwdDxResident).
///
/// # Safety
/// Caller is responsible for:
/// - All pointers are valid hip-device pointers from the same context.
/// - `d_out_dev`   covers at least `n_neurons * out_per * 4` bytes.
/// - `weight_dev`  covers at least `n_neurons * out_per * in_per * 4` bytes.
/// - `d_trace_dev` covers at least `n_neurons * in_per * 4` bytes (writable, overwritten).
/// - The pointers stay valid for the duration of this call.
#[inline]
pub unsafe fn super_linear_bwd_dx_resident(
    d_out_dev: *const f32,
    weight_dev: *const f32,
    d_trace_dev: *mut f32,
    n_neurons: usize,
    in_per: usize,
    out_per: usize,
) -> Result<(), BackendError> {
    let mut op = Op::SuperLinearBwdDxResident {
        d_out_dev, weight_dev, d_trace_dev,
        n_neurons, in_per, out_per,
    };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

/// Device-resident matmul `C = A @ B`.
/// See [`Op::MatmulResidentNN`](super::Op::MatmulResidentNN).
///
/// # Safety
/// Caller is responsible for:
/// - All pointers are valid hip-device pointers from the same context.
/// - `a_dev` covers at least `m * k * 4` bytes (row-major).
/// - `b_dev` covers at least `k * n * 4` bytes (row-major).
/// - `out_dev` covers at least `m * n * 4` bytes (row-major).
/// - The pointers stay valid for the duration of this call.
#[inline]
pub unsafe fn matmul_resident_nn(
    a_dev: *const f32,
    b_dev: *const f32,
    out_dev: *mut f32,
    m: usize,
    k: usize,
    n: usize,
) -> Result<(), BackendError> {
    let mut op = Op::MatmulResidentNN { a_dev, b_dev, out_dev, m, k, n };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

/// Device-resident matmul `C = A @ B^T`.
/// See [`Op::MatmulResidentNT`](super::Op::MatmulResidentNT).
///
/// # Safety
/// Caller is responsible for:
/// - All pointers are valid hip-device pointers from the same context.
/// - `a_dev` covers at least `m * k * 4` bytes (row-major).
/// - `b_dev` covers at least `n * k * 4` bytes (row-major; transposed
///   on the fly).
/// - `out_dev` covers at least `m * n * 4` bytes (row-major).
/// - The pointers stay valid for the duration of this call.
#[inline]
pub unsafe fn matmul_resident_nt(
    a_dev: *const f32,
    b_dev: *const f32,
    out_dev: *mut f32,
    m: usize,
    k: usize,
    n: usize,
) -> Result<(), BackendError> {
    let mut op = Op::MatmulResidentNT { a_dev, b_dev, out_dev, m, k, n };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

/// Device-resident matmul `C = A^T @ B`.
/// See [`Op::MatmulResidentTN`](super::Op::MatmulResidentTN).
///
/// # Safety
/// Caller is responsible for:
/// - All pointers are valid hip-device pointers from the same context.
/// - `a_dev` covers at least `k * m * 4` bytes (row-major; transposed
///   on the fly).
/// - `b_dev` covers at least `k * n * 4` bytes (row-major).
/// - `out_dev` covers at least `m * n * 4` bytes (row-major).
/// - The pointers stay valid for the duration of this call.
#[inline]
pub unsafe fn matmul_resident_tn(
    a_dev: *const f32,
    b_dev: *const f32,
    out_dev: *mut f32,
    m: usize,
    k: usize,
    n: usize,
) -> Result<(), BackendError> {
    let mut op = Op::MatmulResidentTN { a_dev, b_dev, out_dev, m, k, n };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

/// Device-resident bf16 matmul `C = A @ B` (fp32 accumulate).
/// See [`Op::MatmulResidentBf16Nn`](super::Op::MatmulResidentBf16Nn).
///
/// # Safety
/// Caller is responsible for:
/// - All pointers are valid hip-device pointers from the same context.
/// - `a_dev` covers at least `m * k * 2` bytes (bf16 row-major).
/// - `b_dev` covers at least `k * n * 2` bytes (bf16 row-major).
/// - `c_dev` covers at least `m * n * 2` bytes (bf16 row-major).
/// - The pointers stay valid for the duration of this call.
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn matmul_resident_bf16_nn(
    a_dev: *const u16,
    b_dev: *const u16,
    c_dev: *mut u16,
    m: usize,
    k: usize,
    n: usize,
    alpha: f32,
    beta: f32,
) -> Result<(), BackendError> {
    let mut op = Op::MatmulResidentBf16Nn {
        a_dev, b_dev, c_dev, m, k, n, alpha, beta,
    };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

/// Device-resident bf16 matmul `C = A @ B^T` (fp32 accumulate).
/// See [`Op::MatmulResidentBf16Nt`](super::Op::MatmulResidentBf16Nt).
///
/// # Safety
/// Caller is responsible for:
/// - All pointers are valid hip-device pointers from the same context.
/// - `a_dev` covers at least `m * k * 2` bytes (bf16 row-major).
/// - `b_dev` covers at least `n * k * 2` bytes (bf16 row-major;
///   transposed on the fly).
/// - `c_dev` covers at least `m * n * 2` bytes (bf16 row-major).
/// - The pointers stay valid for the duration of this call.
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn matmul_resident_bf16_nt(
    a_dev: *const u16,
    b_dev: *const u16,
    c_dev: *mut u16,
    m: usize,
    k: usize,
    n: usize,
    alpha: f32,
    beta: f32,
) -> Result<(), BackendError> {
    let mut op = Op::MatmulResidentBf16Nt {
        a_dev, b_dev, c_dev, m, k, n, alpha, beta,
    };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

/// Device-resident bf16 matmul `C = A^T @ B` (fp32 accumulate).
/// See [`Op::MatmulResidentBf16Tn`](super::Op::MatmulResidentBf16Tn).
///
/// # Safety
/// Caller is responsible for:
/// - All pointers are valid hip-device pointers from the same context.
/// - `a_dev` covers at least `k * m * 2` bytes (bf16 row-major;
///   transposed on the fly).
/// - `b_dev` covers at least `k * n * 2` bytes (bf16 row-major).
/// - `c_dev` covers at least `m * n * 2` bytes (bf16 row-major).
/// - The pointers stay valid for the duration of this call.
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn matmul_resident_bf16_tn(
    a_dev: *const u16,
    b_dev: *const u16,
    c_dev: *mut u16,
    m: usize,
    k: usize,
    n: usize,
    alpha: f32,
    beta: f32,
) -> Result<(), BackendError> {
    let mut op = Op::MatmulResidentBf16Tn {
        a_dev, b_dev, c_dev, m, k, n, alpha, beta,
    };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

/// Device-resident bf16 matvec: `out = weight @ x + bias`. All operands
/// are bf16 stored as `u16`. Dispatched via `hipblasGemmEx` with fp32
/// accumulate (the standard mixed-precision recipe).
///
/// # Safety
/// Caller is responsible for:
/// - All pointers are valid hip-device pointers from the same context.
/// - `out_dev` has at least `out_dim * 2` bytes allocated.
/// - `weight_dev` has `out_dim * in_dim * 2` bytes laid out row-major.
/// - `bias_dev` has `out_dim * 2` bytes.
/// - `x_dev` has at least `in_dim * 2` bytes.
#[inline]
pub unsafe fn matvec_resident_bf16(
    x_dev: *const u16,
    weight_dev: *const u16,
    bias_dev: *const u16,
    out_dev: *mut u16,
    out_dim: usize,
    in_dim: usize,
) -> Result<(), BackendError> {
    let mut op = Op::MatvecResidentBf16 {
        x_dev, weight_dev, bias_dev, out_dev, out_dim, in_dim,
    };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

/// Device-resident Q4_K_M dequantize.
/// See [`Op::DequantQ4KResident`](super::Op::DequantQ4KResident).
///
/// # Safety
/// Caller is responsible for:
/// - `q4k_dev` is a valid hip-device pointer covering at least
///   `n_blocks * 144` bytes of Q4_K_M-formatted weight data.
/// - `fp32_dev` is a valid hip-device pointer with at least
///   `n_blocks * 256 * 4` bytes allocated.
/// - The pointers stay valid for the duration of this call.
///
/// Backends without a hipcc-built Q4_K kernel (CPU, hip without
/// hipcc) return `Unsupported`; callers must dequantise on host
/// (`kfd::gguf::dequantize_row_q4_k`) and upload fp32 instead.
#[inline]
pub unsafe fn dequant_q4k_resident(
    q4k_dev: *const u8,
    fp32_dev: *mut f32,
    n_blocks: usize,
) -> Result<(), BackendError> {
    let mut op = Op::DequantQ4KResident { q4k_dev, fp32_dev, n_blocks };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

/// Device-resident RMSNorm forward.
/// See [`Op::RmsNormResident`](super::Op::RmsNormResident).
///
/// # Safety
/// Caller is responsible for:
/// - All pointers are valid hip-device pointers from the same context.
/// - `x_dev` and `y_dev` cover at least `n * hidden * 4` bytes.
/// - `weight_dev` covers at least `hidden * 4` bytes.
/// - The pointers stay valid for the duration of this call.
#[inline]
pub unsafe fn rms_norm_resident(
    x_dev: *const f32,
    weight_dev: *const f32,
    y_dev: *mut f32,
    n: usize,
    hidden: usize,
    eps: f32,
) -> Result<(), BackendError> {
    let mut op = Op::RmsNormResident { x_dev, weight_dev, y_dev, n, hidden, eps };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

/// Device-resident RMSNorm backward.
/// See [`Op::RmsNormBackwardResident`](super::Op::RmsNormBackwardResident).
///
/// # Safety
/// Caller is responsible for:
/// - All pointers are valid hip-device pointers from the same context.
/// - `x_dev`, `dy_dev`, `dx_dev` each cover at least `n * hidden * 4` bytes.
/// - `weight_dev` covers at least `hidden * 4` bytes.
/// - `dweight_dev` is either NULL (skip dweight) or covers at least
///   `hidden * 4` bytes.
/// - The pointers stay valid for the duration of this call.
///
/// `dweight_dev` is **accumulated into** when non-NULL; caller zeros
/// before the call if a fresh gradient is desired.
#[inline]
pub unsafe fn rms_norm_backward_resident(
    x_dev: *const f32,
    dy_dev: *const f32,
    weight_dev: *const f32,
    dx_dev: *mut f32,
    dweight_dev: *mut f32,
    n: usize,
    hidden: usize,
    eps: f32,
) -> Result<(), BackendError> {
    let mut op = Op::RmsNormBackwardResident {
        x_dev, dy_dev, weight_dev, dx_dev, dweight_dev, n, hidden, eps,
    };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

/// Device-resident RoPE backward (rotary-embedding adjoint).
/// See [`Op::RopeBackwardResident`](super::Op::RopeBackwardResident).
///
/// # Safety
/// Caller is responsible for:
/// - All pointers are valid hip-device pointers from the same context.
/// - `dx_post_dev` and `dx_pre_dev` each cover at least
///   `num_heads * head_dim * 4` bytes (row-major `[num_heads, head_dim]`).
/// - `cos_dev` and `sin_dev` each cover at least `(head_dim / 2) * 4`
///   bytes — the cos/sin lookup for the matched forward's position.
/// - `head_dim` is even.
/// - In-place dispatch is permitted (`dx_post_dev == dx_pre_dev`); the
///   kernel reads both halves of each pair before writing either.
/// - The pointers stay valid for the duration of this call.
#[inline]
pub unsafe fn rope_backward_resident(
    dx_post_dev: *const f32,
    cos_dev: *const f32,
    sin_dev: *const f32,
    dx_pre_dev: *mut f32,
    num_heads: usize,
    head_dim: usize,
) -> Result<(), BackendError> {
    let mut op = Op::RopeBackwardResident {
        dx_post_dev, cos_dev, sin_dev, dx_pre_dev, num_heads, head_dim,
    };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

/// Device-resident LayerNorm forward.
/// See [`Op::LayerNormResident`](super::Op::LayerNormResident).
///
/// # Safety
/// Caller is responsible for:
/// - All pointers are valid hip-device pointers from the same context.
/// - `x_dev` and `y_dev` cover at least `n * normalized_size * 4` bytes.
/// - `weight_dev` and `bias_dev` each cover `normalized_size * 4` bytes.
/// - The pointers stay valid for the duration of this call.
///
/// CPU and other non-resident backends return `Unsupported`; callers
/// must fall back to the host-slice [`layer_norm_fwd`] when only CPU
/// dispatch is available.
#[inline]
pub unsafe fn layer_norm_resident(
    x_dev: *const f32,
    weight_dev: *const f32,
    bias_dev: *const f32,
    y_dev: *mut f32,
    n: usize,
    normalized_size: usize,
    epsilon: f32,
) -> Result<(), BackendError> {
    let mut op = Op::LayerNormResident {
        x_dev, weight_dev, bias_dev, y_dev, n, normalized_size, epsilon,
    };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

/// Device-resident row-wise softmax (or log-softmax).
/// See [`Op::SoftmaxResident`](super::Op::SoftmaxResident).
///
/// # Safety
/// Caller is responsible for:
/// - All pointers are valid hip-device pointers from the same context.
/// - `x_dev` and `y_dev` cover at least `n_rows * row_len * 4` bytes.
/// - `x_dev` and `y_dev` may alias (in-place softmax is permitted).
/// - The pointers stay valid for the duration of this call.
#[inline]
pub unsafe fn softmax_resident(
    x_dev: *const f32,
    y_dev: *mut f32,
    n_rows: usize,
    row_len: usize,
    log: bool,
) -> Result<(), BackendError> {
    let mut op = Op::SoftmaxResident { x_dev, y_dev, n_rows, row_len, log };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

/// Device-resident element-wise activation forward.
/// See [`Op::ActivationResident`](super::Op::ActivationResident) and
/// [`ActivationMode`].
///
/// # Safety
/// Caller is responsible for:
/// - All pointers are valid hip-device pointers from the same context.
/// - `x_dev` and `y_dev` cover at least `n * 4` bytes.
/// - `x_dev` and `y_dev` may alias for non-`Silu` modes; `Silu` reads
///   `x_dev` after writing `y_dev`, so they MUST be distinct buffers
///   (or the alias is harmless because the read-after-write reads the
///   original input that was just transformed in-place — the caller
///   should not assume that's the case across MIOpen versions).
/// - The pointers stay valid for the duration of this call.
#[inline]
pub unsafe fn activation_resident(
    x_dev: *const f32,
    y_dev: *mut f32,
    n: usize,
    mode: ActivationMode,
) -> Result<(), BackendError> {
    let mut op = Op::ActivationResident { x_dev, y_dev, n, mode };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

/// Device-resident GLU forward.
/// See [`Op::GluResident`](super::Op::GluResident).
///
/// # Safety
/// Caller is responsible for:
/// - All pointers are valid hip-device pointers from the same context.
/// - `x_dev` covers at least `n_rows * 2 * half_size * 4` bytes.
/// - `y_dev` covers at least `n_rows * half_size * 4` bytes.
/// - `x_dev` and `y_dev` are distinct buffers (GLU is not in-place).
/// - The pointers stay valid for the duration of this call.
#[inline]
pub unsafe fn glu_resident(
    x_dev: *const f32,
    y_dev: *mut f32,
    n_rows: usize,
    half_size: usize,
) -> Result<(), BackendError> {
    let mut op = Op::GluResident { x_dev, y_dev, n_rows, half_size };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

/// Device-resident per-neuron batched GLU forward.
/// See [`Op::PerNeuronGluBatchedResident`](super::Op::PerNeuronGluBatchedResident).
///
/// One launch covering `n_neurons` neurons whose per-neuron layout
/// is value-then-gate interleaved WITHIN each neuron. Replaces the
/// per-neuron `glu_resident` loop in `crates/modgrad-ctm/src/forward.rs`
/// with a single dispatch.
///
/// # Safety
/// Caller is responsible for:
/// - All pointers are valid hip-device pointers from the same context.
/// - `x_dev` covers at least `n_neurons * 2 * half_size * 4` bytes
///   (per-neuron `[v_0..v_half, g_0..g_half]` layout).
/// - `y_dev` covers at least `n_neurons * half_size * 4` bytes.
/// - `x_dev` and `y_dev` are distinct buffers (GLU is not in-place).
/// - The pointers stay valid for the duration of this call.
#[inline]
pub unsafe fn per_neuron_glu_batched_resident(
    x_dev: *const f32,
    y_dev: *mut f32,
    n_neurons: usize,
    half_size: usize,
) -> Result<(), BackendError> {
    let mut op = Op::PerNeuronGluBatchedResident {
        x_dev, y_dev, n_neurons, half_size,
    };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

/// Device-resident per-neuron batched GLU backward.
/// See [`Op::PerNeuronGluBwdBatchedResident`](super::Op::PerNeuronGluBwdBatchedResident).
///
/// # Safety
/// - All pointers are valid hip-device pointers from the same context.
/// - `x_dev` and `dx_dev` cover `n_neurons * 2 * half_size` floats,
///   `dy_dev` covers `n_neurons * half_size` floats.
/// - `dx_dev` does not alias `x_dev` or `dy_dev`.
#[inline]
pub unsafe fn per_neuron_glu_bwd_batched_resident(
    x_dev: *const f32,
    dy_dev: *const f32,
    dx_dev: *mut f32,
    n_neurons: usize,
    half_size: usize,
) -> Result<(), BackendError> {
    let mut op = Op::PerNeuronGluBwdBatchedResident {
        x_dev, dy_dev, dx_dev, n_neurons, half_size,
    };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

/// Device-resident binary element-wise op:
/// `c = op(alpha1 * a, alpha2 * b) + beta * c`.
/// See [`Op::OpTensorResident`](super::Op::OpTensorResident) and
/// [`BinaryOpKind`].
///
/// # Safety
/// Caller is responsible for:
/// - All pointers are valid hip-device pointers from the same context.
/// - `a_dev`, `b_dev`, `c_dev` each cover at least `n * 4` bytes.
/// - `c_dev` may alias `a_dev` or `b_dev` (read-modify-write is
///   permitted by MIOpen; the dispatch is read-then-write per element).
/// - The pointers stay valid for the duration of this call.
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn op_tensor_resident(
    a_dev: *const f32,
    b_dev: *const f32,
    c_dev: *mut f32,
    n: usize,
    alpha1: f32,
    alpha2: f32,
    beta: f32,
    op: BinaryOpKind,
) -> Result<(), BackendError> {
    let mut variant = Op::OpTensorResident {
        a_dev, b_dev, c_dev, n, alpha1, alpha2, beta, op,
    };
    super::registry().dispatch(&mut variant)?;
    Ok(())
}

/// Device-resident LayerNorm backward.
/// See [`Op::LayerNormBackwardResident`](super::Op::LayerNormBackwardResident).
///
/// # Safety
/// Caller is responsible for:
/// - All pointers are valid hip-device pointers from the same context.
/// - `x_dev`, `dy_dev`, `dx_dev` each cover at least `n * normalized_size * 4` bytes.
/// - `weight_dev`, `dweight_dev`, `dbias_dev` each cover `normalized_size * 4` bytes.
/// - `mean_dev`, `rstd_dev` each cover `n * 4` bytes (per-row stats from forward).
/// - The pointers stay valid for the duration of this call.
///
/// `dweight_dev` and `dbias_dev` are accumulated into; caller zeros
/// before the call if a fresh gradient is desired.
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn layer_norm_backward_resident(
    x_dev: *const f32,
    dy_dev: *const f32,
    weight_dev: *const f32,
    mean_dev: *const f32,
    rstd_dev: *const f32,
    dx_dev: *mut f32,
    dweight_dev: *mut f32,
    dbias_dev: *mut f32,
    n: usize,
    normalized_size: usize,
) -> Result<(), BackendError> {
    let mut op = Op::LayerNormBackwardResident {
        x_dev, dy_dev, weight_dev, mean_dev, rstd_dev,
        dx_dev, dweight_dev, dbias_dev,
        n, normalized_size,
    };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

/// Device-resident row-wise softmax (or log-softmax) backward.
/// See [`Op::SoftmaxBackwardResident`](super::Op::SoftmaxBackwardResident).
///
/// # Safety
/// Caller is responsible for:
/// - All pointers are valid hip-device pointers from the same context.
/// - `y_dev`, `dy_dev`, `dx_dev` each cover at least `n_rows * row_len * 4` bytes.
/// - `dx_dev` may alias `dy_dev` (in-place backward is permitted).
/// - The pointers stay valid for the duration of this call.
#[inline]
pub unsafe fn softmax_backward_resident(
    y_dev: *const f32,
    dy_dev: *const f32,
    dx_dev: *mut f32,
    n_rows: usize,
    row_len: usize,
    log: bool,
) -> Result<(), BackendError> {
    let mut op = Op::SoftmaxBackwardResident { y_dev, dy_dev, dx_dev, n_rows, row_len, log };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

/// Device-resident element-wise activation backward.
/// See [`Op::ActivationBackwardResident`](super::Op::ActivationBackwardResident)
/// and [`ActivationMode`].
///
/// # Safety
/// Caller is responsible for:
/// - All pointers are valid hip-device pointers from the same context.
/// - `x_dev`, `y_dev`, `dy_dev`, `dx_dev` each cover at least `n * 4` bytes.
/// - The pointers stay valid for the duration of this call.
#[inline]
pub unsafe fn activation_backward_resident(
    x_dev: *const f32,
    y_dev: *const f32,
    dy_dev: *const f32,
    dx_dev: *mut f32,
    n: usize,
    mode: ActivationMode,
) -> Result<(), BackendError> {
    let mut op = Op::ActivationBackwardResident { x_dev, y_dev, dy_dev, dx_dev, n, mode };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

/// Device-resident GLU backward.
/// See [`Op::GluBackwardResident`](super::Op::GluBackwardResident).
///
/// # Safety
/// Caller is responsible for:
/// - All pointers are valid hip-device pointers from the same context.
/// - `x_dev` covers at least `n_rows * 2 * half_size * 4` bytes.
/// - `dy_dev` covers at least `n_rows * half_size * 4` bytes.
/// - `dx_dev` covers at least `n_rows * 2 * half_size * 4` bytes (matches `x_dev`).
/// - The pointers stay valid for the duration of this call.
#[inline]
pub unsafe fn glu_backward_resident(
    x_dev: *const f32,
    dy_dev: *const f32,
    dx_dev: *mut f32,
    n_rows: usize,
    half_size: usize,
) -> Result<(), BackendError> {
    let mut op = Op::GluBackwardResident { x_dev, dy_dev, dx_dev, n_rows, half_size };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

/// Accumulating outer product. See [`Op::OuterProductAcc`](super::Op::OuterProductAcc).
#[inline]
pub fn outer_product_acc(
    a: &[f32], b: &[f32], accum: &mut [f32], m: usize, n: usize,
) -> Result<(), BackendError> {
    let mut op = Op::OuterProductAcc { a, b, accum, m, n };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

// ─── normalization and activations ───────────────────────

/// LayerNorm forward. See [`Op::LayerNormFwd`](super::Op::LayerNormFwd).
#[inline]
pub fn layer_norm_fwd(
    x: &[f32], gamma: &[f32], beta: &[f32], out: &mut [f32],
    cache: Option<&mut [f32]>, n_rows: usize, n_cols: usize,
) -> Result<(), BackendError> {
    let mut op = Op::LayerNormFwd { x, gamma, beta, out, cache, n_rows, n_cols };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

/// LayerNorm backward. See [`Op::LayerNormBwd`](super::Op::LayerNormBwd).
#[inline]
pub fn layer_norm_bwd(
    d_out: &[f32], x: &[f32], gamma: &[f32], cache: &[f32],
    d_x: &mut [f32], d_gamma: &mut [f32], d_beta: &mut [f32],
    n_rows: usize, n_cols: usize,
) -> Result<(), BackendError> {
    let mut op = Op::LayerNormBwd {
        d_out, x, gamma, cache, d_x, d_gamma, d_beta, n_rows, n_cols,
    };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

/// Fused LayerNorm + SiLU forward. See [`Op::LnSiluFwd`](super::Op::LnSiluFwd).
#[inline]
pub fn ln_silu_fwd(
    x: &[f32], gamma: &[f32], beta: &[f32], out: &mut [f32],
    cache: Option<&mut [f32]>, n_rows: usize, n_cols: usize,
) -> Result<(), BackendError> {
    let mut op = Op::LnSiluFwd { x, gamma, beta, out, cache, n_rows, n_cols };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

/// SiLU forward. See [`Op::SiluFwd`](super::Op::SiluFwd).
#[inline]
pub fn silu_fwd(x: &[f32], out: &mut [f32]) -> Result<(), BackendError> {
    let mut op = Op::SiluFwd { x, out };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

/// SiLU forward, in-place. See [`Op::SiluFwdInplace`](super::Op::SiluFwdInplace).
#[inline]
pub fn silu_fwd_inplace(x: &mut [f32]) -> Result<(), BackendError> {
    let mut op = Op::SiluFwdInplace { x };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

/// SiLU backward. See [`Op::SiluBwd`](super::Op::SiluBwd).
#[inline]
pub fn silu_bwd(d_out: &[f32], x: &[f32], d_x: &mut [f32]) -> Result<(), BackendError> {
    let mut op = Op::SiluBwd { d_out, x, d_x };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

/// GLU forward. See [`Op::GluFwd`](super::Op::GluFwd).
#[inline]
pub fn glu_fwd(x: &[f32], out: &mut [f32]) -> Result<(), BackendError> {
    let mut op = Op::GluFwd { x, out };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

/// GLU backward. See [`Op::GluBwd`](super::Op::GluBwd).
#[inline]
pub fn glu_bwd(d_out: &[f32], x: &[f32], d_x: &mut [f32]) -> Result<(), BackendError> {
    let mut op = Op::GluBwd { d_out, x, d_x };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

/// GLU backward, per-neuron. See [`Op::PerNeuronGluBwd`](super::Op::PerNeuronGluBwd).
#[inline]
pub fn per_neuron_glu_bwd(
    d_out: &[f32], x: &[f32], d_x: &mut [f32],
    n_neurons: usize, feat_per_neuron: usize,
) -> Result<(), BackendError> {
    let mut op = Op::PerNeuronGluBwd { d_out, x, d_x, n_neurons, feat_per_neuron };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

// ─── reductions and optimizer steps ───────────────────────

/// Reduce sum of squares. See [`Op::ReduceL2Sq`](super::Op::ReduceL2Sq).
#[inline]
pub fn reduce_l2_sq(x: &[f32], out: &mut [f32]) -> Result<(), BackendError> {
    let mut op = Op::ReduceL2Sq { x, out };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

/// SGD update: `w -= lr * g`. See [`Op::SgdUpdate`](super::Op::SgdUpdate).
#[inline]
pub fn sgd_update(w: &mut [f32], g: &[f32], lr: f32) -> Result<(), BackendError> {
    let mut op = Op::SgdUpdate { w, g, lr };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

/// AdamW update. See [`Op::AdamW`](super::Op::AdamW) and [`AdamWArgs`].
#[inline]
pub fn adamw(args: AdamWArgs<'_>) -> Result<(), BackendError> {
    let mut op = Op::AdamW(args);
    super::registry().dispatch(&mut op)?;
    Ok(())
}

/// Device-resident AdamW update.
/// See [`Op::AdamWResident`](super::Op::AdamWResident).
///
/// All four buffers (`w_dev`, `g_dev`, `m_dev`, `v_dev`) are length-`n`
/// fp32 device pointers. `w_dev`, `m_dev`, `v_dev` are updated in
/// place; `g_dev` is read-only. `bc1_inv` / `bc2_inv` are the
/// bias-correction reciprocals `1/(1 - beta^t)` (caller-computed once
/// per step).
///
/// # Safety
/// Caller is responsible for:
/// - All pointers are valid hip-device pointers from the same context.
/// - Each of `w_dev`, `g_dev`, `m_dev`, `v_dev` covers at least `n * 4` bytes.
/// - `w_dev`, `m_dev`, `v_dev` may not alias `g_dev` (read/write hazard).
/// - The pointers stay valid for the duration of this call.
///
/// Backends without a hipcc-built AdamW kernel return `Unsupported`;
/// callers must fall back to the host-slice [`adamw`] when only CPU
/// dispatch is available.
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn adamw_resident(
    w_dev: *mut f32,
    g_dev: *const f32,
    m_dev: *mut f32,
    v_dev: *mut f32,
    n: usize,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    bc1_inv: f32,
    bc2_inv: f32,
) -> Result<(), BackendError> {
    let mut op = Op::AdamWResident {
        w_dev, g_dev, m_dev, v_dev, n,
        lr, beta1, beta2, eps, weight_decay, bc1_inv, bc2_inv,
    };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

// ─── CTM-specific ─────────────────────────────────────────

/// SuperLinear forward. See [`Op::SuperLinearFwd`](super::Op::SuperLinearFwd).
#[inline]
pub fn super_linear_fwd(
    trace: &[f32], weights: &[f32], biases: &[f32], out: &mut [f32],
    cache: Option<&mut [f32]>,
    d_model: usize, memory_length: usize, out_per: usize,
) -> Result<(), BackendError> {
    let mut op = Op::SuperLinearFwd {
        trace, weights, biases, out, cache, d_model, memory_length, out_per,
    };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

/// SuperLinear backward — gradient w.r.t. weights.
/// See [`Op::SuperLinearBwdDw`](super::Op::SuperLinearBwdDw).
#[inline]
pub fn super_linear_bwd_dw(
    d_out: &[f32], trace: &[f32], d_weights: &mut [f32],
    d_model: usize, memory_length: usize, out_per: usize,
) -> Result<(), BackendError> {
    let mut op = Op::SuperLinearBwdDw {
        d_out, trace, d_weights, d_model, memory_length, out_per,
    };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

/// SuperLinear backward — gradient w.r.t. input trace.
/// See [`Op::SuperLinearBwdDx`](super::Op::SuperLinearBwdDx).
#[inline]
pub fn super_linear_bwd_dx(
    d_out: &[f32], weights: &[f32], d_trace: &mut [f32],
    d_model: usize, memory_length: usize, out_per: usize,
) -> Result<(), BackendError> {
    let mut op = Op::SuperLinearBwdDx {
        d_out, weights, d_trace, d_model, memory_length, out_per,
    };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

/// CTM neuron-pair synchronization forward.
/// See [`Op::SyncUpdateFwd`](super::Op::SyncUpdateFwd).
#[inline]
pub fn sync_update_fwd(
    h: &[f32], pairs_left: &[u32], pairs_right: &[u32], decay: &[f32],
    sync_state: &mut [f32], sync_out: &mut [f32], n_pairs: usize,
) -> Result<(), BackendError> {
    let mut op = Op::SyncUpdateFwd {
        h, pairs_left, pairs_right, decay, sync_state, sync_out, n_pairs,
    };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

/// CTM synchronization backward scatter.
/// See [`Op::SyncBackwardScatter`](super::Op::SyncBackwardScatter) and
/// [`SyncBackwardScatterArgs`].
#[inline]
pub fn sync_backward_scatter(args: SyncBackwardScatterArgs<'_>) -> Result<(), BackendError> {
    let mut op = Op::SyncBackwardScatter(args);
    super::registry().dispatch(&mut op)?;
    Ok(())
}

/// Rotate trace memory in-place.
/// See [`Op::TraceRotateInplace`](super::Op::TraceRotateInplace).
#[inline]
pub fn trace_rotate_inplace(
    trace: &mut [f32], new_val: &[f32],
    d_model: usize, memory_length: usize,
) -> Result<(), BackendError> {
    let mut op = Op::TraceRotateInplace { trace, new_val, d_model, memory_length };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

// ─── fused (Stage 1) ──────────────────────────────────────

/// Fused synapse forward (matvec → GLU → SiLU → LayerNorm).
/// See [`Op::SynapseForward`](super::Op::SynapseForward).
#[inline]
pub fn synapse_forward(
    weight: &[f32], bias: &[f32], x: &[f32], out: &mut [f32],
    out_dim: usize, in_dim: usize,
) -> Result<(), BackendError> {
    let mut op = Op::SynapseForward { weight, bias, x, out, out_dim, in_dim };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

/// In-place row-wise LayerNorm (no affine).
/// See [`Op::LayerNormInplace`](super::Op::LayerNormInplace).
#[inline]
pub fn layer_norm_inplace(x: &mut [f32], n_rows: usize, n_cols: usize) -> Result<(), BackendError> {
    let mut op = Op::LayerNormInplace { x, n_rows, n_cols };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

// ─── graph ops (sheaf Laplacian) ─────────────────────────

/// `out[k,:] = x[idx[k],:]`. See [`Op::GatherRows`](super::Op::GatherRows).
#[inline]
pub fn gather_rows(x: &[f32], idx: &[u32], out: &mut [f32], e: usize, d: usize) -> Result<(), BackendError> {
    let mut op = Op::GatherRows { x, idx, out, e, d };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

/// Accumulating `out[idx[k],:] += src[k,:]`. See [`Op::ScatterAddRows`](super::Op::ScatterAddRows).
#[inline]
pub fn scatter_add_rows(src: &[f32], idx: &[u32], out: &mut [f32], e: usize, d: usize) -> Result<(), BackendError> {
    let mut op = Op::ScatterAddRows { src, idx, out, e, d };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

/// `out[b,i] = Σ_j x[b,j] w[b,i,j]`. See [`Op::BmvMm`](super::Op::BmvMm).
#[inline]
pub fn bmv_mm(x: &[f32], w: &[f32], out: &mut [f32], e: usize, m: usize, k: usize) -> Result<(), BackendError> {
    let mut op = Op::BmvMm { x, w, out, e, m, k };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

/// Accumulating backward of [`bmv_mm`]. See [`Op::BmvMmBackward`](super::Op::BmvMmBackward).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn bmv_mm_backward(
    x: &[f32], w: &[f32], g: &[f32], dx: &mut [f32], dw: &mut [f32],
    e: usize, m: usize, k: usize,
) -> Result<(), BackendError> {
    let mut op = Op::BmvMmBackward { x, w, g, dx, dw, e, m, k };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

/// Batched GEMM over `e` row-major blocks. See [`Op::Bmm`](super::Op::Bmm).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn bmm(
    a: &[f32], b: &[f32], out: &mut [f32],
    e: usize, n: usize, k: usize, m: usize,
    trans_a: bool, trans_b: bool,
) -> Result<(), BackendError> {
    let mut op = Op::Bmm { a, b, out, e, n, k, m, trans_a, trans_b };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

/// Batched grouped linear forward. See [`Op::GroupedLinearFwd`](super::Op::GroupedLinearFwd).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn grouped_linear_fwd(
    x: &[f32], w: &[f32], b: &[f32], out: &mut [f32],
    n: usize, g: usize, ki: usize, ko: usize,
) -> Result<(), BackendError> {
    let mut op = Op::GroupedLinearFwd { x, w, b, out, n, g, ki, ko };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

/// Accumulating batched grouped linear backward. See [`Op::GroupedLinearBwd`](super::Op::GroupedLinearBwd).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn grouped_linear_bwd(
    dy: &[f32], x: &[f32], w: &[f32],
    dx: &mut [f32], dw: &mut [f32], db: &mut [f32],
    n: usize, g: usize, ki: usize, ko: usize,
) -> Result<(), BackendError> {
    let mut op = Op::GroupedLinearBwd { dy, x, w, dx, dw, db, n, g, ki, ko };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

/// Batched grouped GLU forward. See [`Op::GroupedGluFwd`](super::Op::GroupedGluFwd).
#[inline]
pub fn grouped_glu_fwd(
    x: &[f32], out: &mut [f32],
    n: usize, g: usize, h: usize,
) -> Result<(), BackendError> {
    let mut op = Op::GroupedGluFwd { x, out, n, g, h };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

/// Accumulating batched grouped GLU backward. See [`Op::GroupedGluBwd`](super::Op::GroupedGluBwd).
#[inline]
pub fn grouped_glu_bwd(
    x: &[f32], dy: &[f32], dx: &mut [f32],
    n: usize, g: usize, h: usize,
) -> Result<(), BackendError> {
    let mut op = Op::GroupedGluBwd { x, dy, dx, n, g, h };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

/// Device-resident [`gather_rows`].
///
/// # Safety
/// Valid hip-device pointers: `x_dev` ≥ `max(idx)+1` rows of `d`, `idx_dev` `e`
/// u32s, `out_dev` `e·d` floats.
#[inline]
pub unsafe fn gather_rows_resident(
    x_dev: *const f32, idx_dev: *const u32, out_dev: *mut f32, e: usize, d: usize,
) -> Result<(), BackendError> {
    let mut op = Op::GatherRowsResident { x_dev, idx_dev, out_dev, e, d };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

/// Device-resident accumulating [`scatter_add_rows`] (float atomics).
///
/// # Safety
/// Valid hip-device pointers of the documented sizes.
#[inline]
pub unsafe fn scatter_add_rows_resident(
    src_dev: *const f32, idx_dev: *const u32, out_dev: *mut f32, e: usize, d: usize,
) -> Result<(), BackendError> {
    let mut op = Op::ScatterAddRowsResident { src_dev, idx_dev, out_dev, e, d };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

/// Device-resident [`bmv_mm`].
///
/// # Safety
/// Valid hip-device pointers: `x_dev` `e·k`, `w_dev` `e·m·k`, `out_dev` `e·m`.
#[inline]
pub unsafe fn bmv_mm_resident(
    x_dev: *const f32, w_dev: *const f32, out_dev: *mut f32, e: usize, m: usize, k: usize,
) -> Result<(), BackendError> {
    let mut op = Op::BmvMmResident { x_dev, w_dev, out_dev, e, m, k };
    super::registry().dispatch(&mut op)?;
    Ok(())
}

/// Device-resident accumulating [`bmv_mm_backward`].
///
/// # Safety
/// Valid hip-device pointers of the documented sizes.
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn bmv_mm_backward_resident(
    x_dev: *const f32, w_dev: *const f32, g_dev: *const f32, dx_dev: *mut f32, dw_dev: *mut f32,
    e: usize, m: usize, k: usize,
) -> Result<(), BackendError> {
    let mut op = Op::BmvMmBackwardResident { x_dev, w_dev, g_dev, dx_dev, dw_dev, e, m, k };
    super::registry().dispatch(&mut op)?;
    Ok(())
}
