//! ROCm runtime-loaded VRAM-resident `modgrad_autograd::Ops` kernels (`kernels/ops_tape.hip`).
//!
//! Loaded once from an embedded code object (`hipcc --genco`, see `build.rs`)
//! via `hipModuleLoadData`. All launches run stream-ordered on the default stream
//! with zero intermediate host synchronization.

#![allow(clippy::too_many_arguments)]

use std::ffi::CString;
use std::os::raw::{c_int, c_uint, c_void};
use std::sync::OnceLock;

use super::rocm::ffi;
use super::BackendError;

type HipModule = *mut c_void;
type HipFunction = *mut c_void;

#[link(name = "amdhip64")]
unsafe extern "C" {
    fn hipModuleLoadData(module: *mut HipModule, image: *const c_void) -> ffi::hipError_t;
    fn hipModuleGetFunction(
        f: *mut HipFunction,
        module: HipModule,
        name: *const std::os::raw::c_char,
    ) -> ffi::hipError_t;
    fn hipModuleLaunchKernel(
        f: HipFunction,
        gx: c_uint,
        gy: c_uint,
        gz: c_uint,
        bx: c_uint,
        by: c_uint,
        bz: c_uint,
        shared_bytes: c_uint,
        stream: ffi::hipStream_t,
        params: *mut *mut c_void,
        extra: *mut *mut c_void,
    ) -> ffi::hipError_t;
}

#[cfg(modgrad_ops_co)]
static CODE_OBJECT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/ops_tape.co"));
#[cfg(not(modgrad_ops_co))]
static CODE_OBJECT: &[u8] = &[];

pub fn kernels_present() -> bool {
    cfg!(modgrad_ops_co)
}

const KERNELS: &[&str] = &[
    "ops_fill_f32",
    "ops_add_fwd",
    "ops_sub_fwd",
    "ops_mul_fwd",
    "ops_mul_bwd_acc",
    "ops_add_inplace",
    "ops_sub_inplace",
    "ops_add_scaled_inplace",
    "ops_scalar_mul_fwd",
    "ops_add_scalar_fwd",
    "ops_scale_by_fwd",
    "ops_scale_by_bwd_acc",
    "ops_bias_add_fwd",
    "ops_col_sum_acc",
    "ops_mul_row_fwd",
    "ops_mul_row_bwd_dx_acc",
    "ops_mul_row_bwd_dr_acc",
    "ops_minimum_fwd",
    "ops_minimum_bwd_acc",
    "ops_clamp_fwd",
    "ops_clamp_bwd_acc",
    "ops_gelu_fwd",
    "ops_gelu_bwd_acc",
    "ops_relu_fwd",
    "ops_relu_bwd_acc",
    "ops_sigmoid_fwd",
    "ops_sigmoid_bwd_acc",
    "ops_softplus_fwd",
    "ops_softplus_bwd_acc",
    "ops_sqrt_fwd",
    "ops_sqrt_bwd_acc",
    "ops_cos_fwd",
    "ops_cos_bwd_acc",
    "ops_sin_fwd",
    "ops_sin_bwd_acc",
    "ops_ln_fwd",
    "ops_ln_bwd_acc",
    "ops_recip_fwd",
    "ops_recip_bwd_acc",
    "ops_exp_neg_clamp_fwd",
    "ops_exp_neg_clamp_bwd_acc",
    "ops_sum_fwd",
    "ops_sum_bwd_acc",
    "ops_softmax_rows_fwd",
    "ops_softmax_rows_bwd_acc",
    "ops_log_softmax_rows_fwd",
    "ops_log_softmax_rows_bwd_acc",
    "ops_layernorm_fwd",
    "ops_layernorm_bwd_acc",
    "ops_rmsnorm_fwd",
    "ops_rmsnorm_bwd_acc",
    "ops_grouped_linear_fwd",
    "ops_grouped_linear_bwd_dx_acc",
    "ops_grouped_linear_bwd_dw_acc",
    "ops_grouped_linear_bwd_db_acc",
    "ops_grouped_glu_fwd",
    "ops_grouped_glu_bwd_acc",
    "ops_permute4_fwd",
    "ops_permute4_bwd_acc",
    "ops_gather_cols_fwd",
    "ops_gather_cols_bwd_acc",
    "ops_gather_rows_batched",
    "ops_scatter_rows_batched",
    "ops_slice_cols_fwd",
    "ops_slice_cols_bwd_acc",
    "ops_hcat_fwd",
    "ops_hcat_bwd_acc",
    "ops_repeat_rows_fwd",
    "ops_repeat_rows_bwd_acc",
];

pub struct OpsKernels {
    funcs: Vec<(&'static str, HipFunction)>,
}

unsafe impl Send for OpsKernels {}
unsafe impl Sync for OpsKernels {}

impl OpsKernels {
    fn get(&self, name: &str) -> Result<HipFunction, BackendError> {
        self.funcs
            .iter()
            .find(|(n, _)| *n == name)
            .map(|(_, f)| *f)
            .ok_or_else(|| BackendError::Runtime(format!("ops_tape kernel missing: {name}")))
    }
}

#[inline]
fn chk(e: ffi::hipError_t, what: &str) -> Result<(), BackendError> {
    if e == 0 {
        Ok(())
    } else {
        Err(BackendError::Runtime(format!("{what}: {}", ffi::hip_err_str(e))))
    }
}

pub fn kernels() -> Result<&'static OpsKernels, BackendError> {
    static K: OnceLock<Result<OpsKernels, String>> = OnceLock::new();
    let r = K.get_or_init(|| {
        if !kernels_present() {
            return Err("ops_tape code object not built (needs --features rocm + hipcc)".into());
        }
        let mut module: HipModule = std::ptr::null_mut();
        let e = unsafe { hipModuleLoadData(&mut module, CODE_OBJECT.as_ptr() as *const c_void) };
        if e != 0 {
            return Err(format!("hipModuleLoadData(ops_tape.co): {}", ffi::hip_err_str(e)));
        }
        let mut funcs = Vec::with_capacity(KERNELS.len());
        for &name in KERNELS {
            let cname = CString::new(name).unwrap();
            let mut f: HipFunction = std::ptr::null_mut();
            let e = unsafe { hipModuleGetFunction(&mut f, module, cname.as_ptr()) };
            if e != 0 {
                return Err(format!("hipModuleGetFunction({name}): {}", ffi::hip_err_str(e)));
            }
            funcs.push((name, f));
        }
        Ok(OpsKernels { funcs })
    });
    match r {
        Ok(k) => Ok(k),
        Err(e) => Err(BackendError::Runtime(e.clone())),
    }
}

#[inline]
unsafe fn launch(
    name: &str,
    gx: c_uint,
    bx: c_uint,
    params: &mut [*mut c_void],
) -> Result<(), BackendError> {
    let f = kernels()?.get(name)?;
    let e = unsafe {
        hipModuleLaunchKernel(
            f, gx, 1, 1, bx, 1, 1, 0,
            std::ptr::null_mut(),
            params.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    chk(e, name)
}

#[inline]
fn g1d(n: usize) -> c_uint {
    n.div_ceil(256).max(1) as c_uint
}

/// Row-major GEMM via column-major `hipblasSgemm`:
/// `C[m, n] = beta * C[m, n] + alpha * op(A) @ op(B)`
/// where `op(A)` is `[m, k]` and `op(B)` is `[k, n]`.
/// Because row-major `M` is column-major `M^T`, compute `C^T[n, m] = op(B)^T @ op(A)^T`.
pub unsafe fn gemm_f32(
    handle: ffi::hipblasHandle_t,
    a: *const f32,
    b: *const f32,
    c: *mut f32,
    m: usize,
    k: usize,
    n: usize,
    trans_a: bool,
    trans_b: bool,
    alpha: f32,
    beta: f32,
) -> Result<(), BackendError> {
    if m == 0 || k == 0 || n == 0 {
        return Ok(());
    }
    let op_b = if trans_b { ffi::HIPBLAS_OP_T } else { ffi::HIPBLAS_OP_N };
    let op_a = if trans_a { ffi::HIPBLAS_OP_T } else { ffi::HIPBLAS_OP_N };
    let ldb = if trans_b { k } else { n } as c_int;
    let lda = if trans_a { m } else { k } as c_int;
    let st = unsafe {
        ffi::hipblasSgemm(
            handle,
            op_b,
            op_a,
            n as c_int,
            m as c_int,
            k as c_int,
            &alpha,
            b,
            ldb,
            a,
            lda,
            &beta,
            c,
            n as c_int,
        )
    };
    if st == 0 {
        Ok(())
    } else {
        Err(BackendError::Runtime(format!("hipblasSgemm status={st}")))
    }
}

/// Row-major strided-batched GEMM over `e` blocks via `hipblasSgemmStridedBatched`.
pub unsafe fn bmm_f32(
    handle: ffi::hipblasHandle_t,
    a: *const f32,
    b: *const f32,
    c: *mut f32,
    e: usize,
    m: usize,
    k: usize,
    n: usize,
    trans_a: bool,
    trans_b: bool,
    alpha: f32,
    beta: f32,
) -> Result<(), BackendError> {
    if e == 0 || m == 0 || k == 0 || n == 0 {
        return Ok(());
    }
    let op_b = if trans_b { ffi::HIPBLAS_OP_T } else { ffi::HIPBLAS_OP_N };
    let op_a = if trans_a { ffi::HIPBLAS_OP_T } else { ffi::HIPBLAS_OP_N };
    let ldb = if trans_b { k } else { n } as c_int;
    let lda = if trans_a { m } else { k } as c_int;
    let st = unsafe {
        ffi::hipblasSgemmStridedBatched(
            handle,
            op_b,
            op_a,
            n as c_int,
            m as c_int,
            k as c_int,
            &alpha,
            b,
            ldb,
            (k * n) as i64,
            a,
            lda,
            (m * k) as i64,
            &beta,
            c,
            n as c_int,
            (m * n) as i64,
            e as c_int,
        )
    };
    if st == 0 {
        Ok(())
    } else {
        Err(BackendError::Runtime(format!("hipblasSgemmStridedBatched status={st}")))
    }
}

// ───────────────────────── safe launch wrappers ───────────────────────────────

macro_rules! p_arg {
    ($v:expr) => { &mut $v as *mut _ as *mut c_void };
}

pub unsafe fn fill_f32(mut out: *mut f32, mut val: f32, n: usize) -> Result<(), BackendError> {
    if n == 0 { return Ok(()); }
    let mut ni = n as c_int;
    unsafe { launch("ops_fill_f32", g1d(n), 256, &mut [p_arg!(out), p_arg!(val), p_arg!(ni)]) }
}

pub unsafe fn bin_fwd(name: &str, mut a: *const f32, mut b: *const f32, mut out: *mut f32, n: usize) -> Result<(), BackendError> {
    if n == 0 { return Ok(()); }
    let mut ni = n as c_int;
    unsafe { launch(name, g1d(n), 256, &mut [p_arg!(a), p_arg!(b), p_arg!(out), p_arg!(ni)]) }
}

pub unsafe fn inplace_bin(name: &str, mut dst: *mut f32, mut src: *const f32, n: usize) -> Result<(), BackendError> {
    if n == 0 { return Ok(()); }
    let mut ni = n as c_int;
    unsafe { launch(name, g1d(n), 256, &mut [p_arg!(dst), p_arg!(src), p_arg!(ni)]) }
}

pub unsafe fn add_scaled_inplace(mut dst: *mut f32, mut src: *const f32, mut s: f32, n: usize) -> Result<(), BackendError> {
    if n == 0 { return Ok(()); }
    let mut ni = n as c_int;
    unsafe { launch("ops_add_scaled_inplace", g1d(n), 256, &mut [p_arg!(dst), p_arg!(src), p_arg!(s), p_arg!(ni)]) }
}

pub unsafe fn mul_bwd_acc(
    mut g: *const f32, mut a: *const f32, mut b: *const f32,
    mut da: *mut f32, mut db: *mut f32, n: usize,
) -> Result<(), BackendError> {
    if n == 0 { return Ok(()); }
    let mut ni = n as c_int;
    unsafe { launch("ops_mul_bwd_acc", g1d(n), 256, &mut [p_arg!(g), p_arg!(a), p_arg!(b), p_arg!(da), p_arg!(db), p_arg!(ni)]) }
}

pub unsafe fn minimum_bwd_acc(
    mut g: *const f32, mut a: *const f32, mut b: *const f32,
    mut da: *mut f32, mut db: *mut f32, n: usize,
) -> Result<(), BackendError> {
    if n == 0 { return Ok(()); }
    let mut ni = n as c_int;
    unsafe { launch("ops_minimum_bwd_acc", g1d(n), 256, &mut [p_arg!(g), p_arg!(a), p_arg!(b), p_arg!(da), p_arg!(db), p_arg!(ni)]) }
}

pub unsafe fn scalar_fwd(name: &str, mut a: *const f32, mut out: *mut f32, mut s: f32, n: usize) -> Result<(), BackendError> {
    if n == 0 { return Ok(()); }
    let mut ni = n as c_int;
    unsafe { launch(name, g1d(n), 256, &mut [p_arg!(a), p_arg!(out), p_arg!(s), p_arg!(ni)]) }
}

pub unsafe fn scale_by_fwd(mut x: *const f32, mut s: *const f32, mut out: *mut f32, n: usize) -> Result<(), BackendError> {
    if n == 0 { return Ok(()); }
    let mut ni = n as c_int;
    unsafe { launch("ops_scale_by_fwd", g1d(n), 256, &mut [p_arg!(x), p_arg!(s), p_arg!(out), p_arg!(ni)]) }
}

pub unsafe fn scale_by_bwd_acc(
    mut g: *const f32, mut x: *const f32, mut s: *const f32,
    mut dx: *mut f32, mut ds: *mut f32, n: usize,
) -> Result<(), BackendError> {
    if n == 0 { return Ok(()); }
    let mut ni = n as c_int;
    let gx = g1d(n).min(64);
    unsafe { launch("ops_scale_by_bwd_acc", gx, 256, &mut [p_arg!(g), p_arg!(x), p_arg!(s), p_arg!(dx), p_arg!(ds), p_arg!(ni)]) }
}

pub unsafe fn bias_add_fwd(mut x: *const f32, mut b: *const f32, mut out: *mut f32, rows: usize, cols: usize) -> Result<(), BackendError> {
    let n = rows * cols;
    if n == 0 { return Ok(()); }
    let (mut r, mut c) = (rows as c_int, cols as c_int);
    unsafe { launch("ops_bias_add_fwd", g1d(n), 256, &mut [p_arg!(x), p_arg!(b), p_arg!(out), p_arg!(r), p_arg!(c)]) }
}

pub unsafe fn col_sum_acc(mut g: *const f32, mut db: *mut f32, rows: usize, cols: usize) -> Result<(), BackendError> {
    if rows == 0 || cols == 0 { return Ok(()); }
    let (mut r, mut c) = (rows as c_int, cols as c_int);
    unsafe { launch("ops_col_sum_acc", g1d(cols), 256, &mut [p_arg!(g), p_arg!(db), p_arg!(r), p_arg!(c)]) }
}

pub unsafe fn mul_row_fwd(mut x: *const f32, mut rv: *const f32, mut out: *mut f32, rows: usize, cols: usize) -> Result<(), BackendError> {
    let n = rows * cols;
    if n == 0 { return Ok(()); }
    let (mut r, mut c) = (rows as c_int, cols as c_int);
    unsafe { launch("ops_mul_row_fwd", g1d(n), 256, &mut [p_arg!(x), p_arg!(rv), p_arg!(out), p_arg!(r), p_arg!(c)]) }
}

pub unsafe fn mul_row_bwd_acc(
    mut g: *const f32, mut x: *const f32, mut rv: *const f32,
    mut dx: *mut f32, mut dr: *mut f32, rows: usize, cols: usize,
) -> Result<(), BackendError> {
    let n = rows * cols;
    if n == 0 { return Ok(()); }
    let (mut r, mut c) = (rows as c_int, cols as c_int);
    unsafe {
        launch("ops_mul_row_bwd_dx_acc", g1d(n), 256, &mut [p_arg!(g), p_arg!(rv), p_arg!(dx), p_arg!(r), p_arg!(c)])?;
        launch("ops_mul_row_bwd_dr_acc", g1d(cols), 256, &mut [p_arg!(g), p_arg!(x), p_arg!(dr), p_arg!(r), p_arg!(c)])
    }
}

pub unsafe fn clamp_fwd(mut x: *const f32, mut out: *mut f32, mut lo: f32, mut hi: f32, n: usize) -> Result<(), BackendError> {
    if n == 0 { return Ok(()); }
    let mut ni = n as c_int;
    unsafe { launch("ops_clamp_fwd", g1d(n), 256, &mut [p_arg!(x), p_arg!(out), p_arg!(lo), p_arg!(hi), p_arg!(ni)]) }
}

pub unsafe fn clamp_bwd_acc(mut g: *const f32, mut x: *const f32, mut dx: *mut f32, mut lo: f32, mut hi: f32, n: usize) -> Result<(), BackendError> {
    if n == 0 { return Ok(()); }
    let mut ni = n as c_int;
    unsafe { launch("ops_clamp_bwd_acc", g1d(n), 256, &mut [p_arg!(g), p_arg!(x), p_arg!(dx), p_arg!(lo), p_arg!(hi), p_arg!(ni)]) }
}

pub unsafe fn unary_fwd(name: &str, mut x: *const f32, mut out: *mut f32, n: usize) -> Result<(), BackendError> {
    if n == 0 { return Ok(()); }
    let mut ni = n as c_int;
    unsafe { launch(name, g1d(n), 256, &mut [p_arg!(x), p_arg!(out), p_arg!(ni)]) }
}

pub unsafe fn unary_bwd_acc(name: &str, mut g: *const f32, mut ref_buf: *const f32, mut dx: *mut f32, n: usize) -> Result<(), BackendError> {
    if n == 0 { return Ok(()); }
    let mut ni = n as c_int;
    unsafe { launch(name, g1d(n), 256, &mut [p_arg!(g), p_arg!(ref_buf), p_arg!(dx), p_arg!(ni)]) }
}

pub unsafe fn exp_neg_clamp_fwd(mut x: *const f32, mut out: *mut f32, mut lo: f32, mut hi: f32, n: usize) -> Result<(), BackendError> {
    if n == 0 { return Ok(()); }
    let mut ni = n as c_int;
    unsafe { launch("ops_exp_neg_clamp_fwd", g1d(n), 256, &mut [p_arg!(x), p_arg!(out), p_arg!(lo), p_arg!(hi), p_arg!(ni)]) }
}

pub unsafe fn exp_neg_clamp_bwd_acc(
    mut g: *const f32, mut x: *const f32, mut out: *const f32,
    mut dx: *mut f32, mut lo: f32, mut hi: f32, n: usize,
) -> Result<(), BackendError> {
    if n == 0 { return Ok(()); }
    let mut ni = n as c_int;
    unsafe { launch("ops_exp_neg_clamp_bwd_acc", g1d(n), 256, &mut [p_arg!(g), p_arg!(x), p_arg!(out), p_arg!(dx), p_arg!(lo), p_arg!(hi), p_arg!(ni)]) }
}

pub unsafe fn sum_fwd(mut x: *const f32, mut out: *mut f32, n: usize) -> Result<(), BackendError> {
    unsafe {
        let e = ffi::hipMemsetAsync(out as *mut c_void, 0, 4, std::ptr::null_mut());
        chk(e, "hipMemsetAsync(sum)")?;
    }
    if n == 0 { return Ok(()); }
    let mut ni = n as c_int;
    let gx = g1d(n).min(64);
    unsafe { launch("ops_sum_fwd", gx, 256, &mut [p_arg!(x), p_arg!(out), p_arg!(ni)]) }
}

pub unsafe fn sum_bwd_acc(mut g: *const f32, mut dx: *mut f32, n: usize) -> Result<(), BackendError> {
    if n == 0 { return Ok(()); }
    let mut ni = n as c_int;
    unsafe { launch("ops_sum_bwd_acc", g1d(n), 256, &mut [p_arg!(g), p_arg!(dx), p_arg!(ni)]) }
}

pub unsafe fn row_op_fwd(name: &str, mut x: *const f32, mut out: *mut f32, rows: usize, cols: usize) -> Result<(), BackendError> {
    if rows == 0 || cols == 0 { return Ok(()); }
    let (mut r, mut c) = (rows as c_int, cols as c_int);
    unsafe { launch(name, rows as c_uint, 256, &mut [p_arg!(x), p_arg!(out), p_arg!(r), p_arg!(c)]) }
}

pub unsafe fn row_op_bwd_acc(name: &str, mut g: *const f32, mut y: *const f32, mut dx: *mut f32, rows: usize, cols: usize) -> Result<(), BackendError> {
    if rows == 0 || cols == 0 { return Ok(()); }
    let (mut r, mut c) = (rows as c_int, cols as c_int);
    unsafe { launch(name, rows as c_uint, 256, &mut [p_arg!(g), p_arg!(y), p_arg!(dx), p_arg!(r), p_arg!(c)]) }
}

pub unsafe fn layernorm_fwd(
    mut x: *const f32, mut scale: *const f32, mut bias: *const f32,
    mut out: *mut f32, rows: usize, d: usize, mut eps: f32,
) -> Result<(), BackendError> {
    if rows == 0 || d == 0 { return Ok(()); }
    let (mut r, mut di) = (rows as c_int, d as c_int);
    unsafe { launch("ops_layernorm_fwd", rows as c_uint, 256, &mut [p_arg!(x), p_arg!(scale), p_arg!(bias), p_arg!(out), p_arg!(r), p_arg!(di), p_arg!(eps)]) }
}

pub unsafe fn layernorm_bwd_acc(
    mut g: *const f32, mut x: *const f32, mut scale: *const f32,
    mut dx: *mut f32, mut dscale: *mut f32, mut dbias: *mut f32,
    rows: usize, d: usize, mut eps: f32,
) -> Result<(), BackendError> {
    if rows == 0 || d == 0 { return Ok(()); }
    let (mut r, mut di) = (rows as c_int, d as c_int);
    unsafe { launch("ops_layernorm_bwd_acc", rows as c_uint, 256, &mut [p_arg!(g), p_arg!(x), p_arg!(scale), p_arg!(dx), p_arg!(dscale), p_arg!(dbias), p_arg!(r), p_arg!(di), p_arg!(eps)]) }
}

pub unsafe fn rmsnorm_fwd(
    mut x: *const f32, mut scale: *const f32, mut out: *mut f32,
    rows: usize, d: usize, mut eps: f32,
) -> Result<(), BackendError> {
    if rows == 0 || d == 0 { return Ok(()); }
    let (mut r, mut di) = (rows as c_int, d as c_int);
    unsafe { launch("ops_rmsnorm_fwd", rows as c_uint, 256, &mut [p_arg!(x), p_arg!(scale), p_arg!(out), p_arg!(r), p_arg!(di), p_arg!(eps)]) }
}

pub unsafe fn rmsnorm_bwd_acc(
    mut g: *const f32, mut x: *const f32, mut scale: *const f32,
    mut dx: *mut f32, mut dscale: *mut f32,
    rows: usize, d: usize, mut eps: f32,
) -> Result<(), BackendError> {
    if rows == 0 || d == 0 { return Ok(()); }
    let (mut r, mut di) = (rows as c_int, d as c_int);
    unsafe { launch("ops_rmsnorm_bwd_acc", rows as c_uint, 256, &mut [p_arg!(g), p_arg!(x), p_arg!(scale), p_arg!(dx), p_arg!(dscale), p_arg!(r), p_arg!(di), p_arg!(eps)]) }
}

pub unsafe fn grouped_linear_fwd(
    mut x: *const f32, mut w: *const f32, mut b: *const f32, mut out: *mut f32,
    n: usize, g: usize, ki: usize, ko: usize,
) -> Result<(), BackendError> {
    let total = n * g * ko;
    if total == 0 { return Ok(()); }
    let (mut ni, mut gi, mut kii, mut koi) = (n as c_int, g as c_int, ki as c_int, ko as c_int);
    unsafe { launch("ops_grouped_linear_fwd", g1d(total), 256, &mut [p_arg!(x), p_arg!(w), p_arg!(b), p_arg!(out), p_arg!(ni), p_arg!(gi), p_arg!(kii), p_arg!(koi)]) }
}

pub unsafe fn grouped_linear_bwd_acc(
    mut dy: *const f32, mut x: *const f32, mut w: *const f32,
    mut dx: *mut f32, mut dw: *mut f32, mut db: *mut f32,
    n: usize, g: usize, ki: usize, ko: usize,
) -> Result<(), BackendError> {
    let (mut ni, mut gi, mut kii, mut koi) = (n as c_int, g as c_int, ki as c_int, ko as c_int);
    unsafe {
        if n * g * ki > 0 {
            launch("ops_grouped_linear_bwd_dx_acc", g1d(n * g * ki), 256, &mut [p_arg!(dy), p_arg!(w), p_arg!(dx), p_arg!(ni), p_arg!(gi), p_arg!(kii), p_arg!(koi)])?;
        }
        if g * ko * ki > 0 {
            launch("ops_grouped_linear_bwd_dw_acc", g1d(g * ko * ki), 256, &mut [p_arg!(dy), p_arg!(x), p_arg!(dw), p_arg!(ni), p_arg!(gi), p_arg!(kii), p_arg!(koi)])?;
        }
        if g * ko > 0 {
            launch("ops_grouped_linear_bwd_db_acc", g1d(g * ko), 256, &mut [p_arg!(dy), p_arg!(db), p_arg!(ni), p_arg!(gi), p_arg!(koi)])?;
        }
    }
    Ok(())
}

pub unsafe fn grouped_glu_fwd(mut x: *const f32, mut out: *mut f32, n: usize, g: usize, h: usize) -> Result<(), BackendError> {
    let total = n * g * h;
    if total == 0 { return Ok(()); }
    let (mut ni, mut gi, mut hi) = (n as c_int, g as c_int, h as c_int);
    unsafe { launch("ops_grouped_glu_fwd", g1d(total), 256, &mut [p_arg!(x), p_arg!(out), p_arg!(ni), p_arg!(gi), p_arg!(hi)]) }
}

pub unsafe fn grouped_glu_bwd_acc(mut dy: *const f32, mut x: *const f32, mut dx: *mut f32, n: usize, g: usize, h: usize) -> Result<(), BackendError> {
    let total = n * g * h;
    if total == 0 { return Ok(()); }
    let (mut ni, mut gi, mut hi) = (n as c_int, g as c_int, h as c_int);
    unsafe { launch("ops_grouped_glu_bwd_acc", g1d(total), 256, &mut [p_arg!(dy), p_arg!(x), p_arg!(dx), p_arg!(ni), p_arg!(gi), p_arg!(hi)]) }
}

pub unsafe fn permute4_fwd(
    mut x: *const f32, mut out: *mut f32,
    od: [usize; 4], ps: [usize; 4],
) -> Result<(), BackendError> {
    let total: usize = od.iter().product();
    if total == 0 { return Ok(()); }
    let (mut od0, mut od1, mut od2, mut od3) = (od[0] as c_int, od[1] as c_int, od[2] as c_int, od[3] as c_int);
    let (mut s0, mut s1, mut s2, mut s3) = (ps[0] as c_int, ps[1] as c_int, ps[2] as c_int, ps[3] as c_int);
    unsafe {
        launch("ops_permute4_fwd", g1d(total), 256, &mut [
            p_arg!(x), p_arg!(out),
            p_arg!(od0), p_arg!(od1), p_arg!(od2), p_arg!(od3),
            p_arg!(s0), p_arg!(s1), p_arg!(s2), p_arg!(s3),
        ])
    }
}

pub unsafe fn permute4_bwd_acc(
    mut dy: *const f32, mut dx: *mut f32,
    od: [usize; 4], ps: [usize; 4],
) -> Result<(), BackendError> {
    let total: usize = od.iter().product();
    if total == 0 { return Ok(()); }
    let (mut od0, mut od1, mut od2, mut od3) = (od[0] as c_int, od[1] as c_int, od[2] as c_int, od[3] as c_int);
    let (mut s0, mut s1, mut s2, mut s3) = (ps[0] as c_int, ps[1] as c_int, ps[2] as c_int, ps[3] as c_int);
    unsafe {
        launch("ops_permute4_bwd_acc", g1d(total), 256, &mut [
            p_arg!(dy), p_arg!(dx),
            p_arg!(od0), p_arg!(od1), p_arg!(od2), p_arg!(od3),
            p_arg!(s0), p_arg!(s1), p_arg!(s2), p_arg!(s3),
        ])
    }
}

pub unsafe fn gather_cols_fwd(
    mut x: *const f32, mut idx_col: *const i32, mut out: *mut f32,
    rows: usize, in_cols: usize, p: usize,
) -> Result<(), BackendError> {
    let total = rows * p;
    if total == 0 { return Ok(()); }
    let (mut r, mut ic, mut pi) = (rows as c_int, in_cols as c_int, p as c_int);
    unsafe { launch("ops_gather_cols_fwd", g1d(total), 256, &mut [p_arg!(x), p_arg!(idx_col), p_arg!(out), p_arg!(r), p_arg!(ic), p_arg!(pi)]) }
}

pub unsafe fn gather_cols_bwd_acc(
    mut dy: *const f32, mut idx_col: *const i32, mut dx: *mut f32,
    rows: usize, in_cols: usize, p: usize,
) -> Result<(), BackendError> {
    let total = rows * p;
    if total == 0 { return Ok(()); }
    let (mut r, mut ic, mut pi) = (rows as c_int, in_cols as c_int, p as c_int);
    unsafe { launch("ops_gather_cols_bwd_acc", g1d(total), 256, &mut [p_arg!(dy), p_arg!(idx_col), p_arg!(dx), p_arg!(r), p_arg!(ic), p_arg!(pi)]) }
}

pub unsafe fn gather_rows_batched(
    mut src: *const f32, mut idx_row: *const i32, mut out: *mut f32,
    planes: usize, src_rows: usize, sb: usize, cols: usize,
) -> Result<(), BackendError> {
    let total = planes * sb * cols;
    if total == 0 { return Ok(()); }
    let (mut pl, mut sr, mut sbi, mut ci) = (planes as c_int, src_rows as c_int, sb as c_int, cols as c_int);
    unsafe {
        launch("ops_gather_rows_batched", g1d(total), 256, &mut [
            p_arg!(src), p_arg!(idx_row), p_arg!(out),
            p_arg!(pl), p_arg!(sr), p_arg!(sbi), p_arg!(ci),
        ])
    }
}

pub unsafe fn scatter_rows_batched(
    mut src: *const f32, mut idx_row: *const i32, mut dst: *mut f32,
    planes: usize, src_rows: usize, dst_rows: usize, sb: usize, cols: usize,
) -> Result<(), BackendError> {
    let total = planes * sb * cols;
    if total == 0 { return Ok(()); }
    let (mut pl, mut sr, mut dr, mut sbi, mut ci) = (
        planes as c_int, src_rows as c_int, dst_rows as c_int, sb as c_int, cols as c_int,
    );
    unsafe {
        launch("ops_scatter_rows_batched", g1d(total), 256, &mut [
            p_arg!(src), p_arg!(idx_row), p_arg!(dst),
            p_arg!(pl), p_arg!(sr), p_arg!(dr), p_arg!(sbi), p_arg!(ci),
        ])
    }
}

pub unsafe fn slice_cols_fwd(
    mut x: *const f32, mut out: *mut f32,
    rows: usize, in_cols: usize, start: usize, len: usize,
) -> Result<(), BackendError> {
    let total = rows * len;
    if total == 0 { return Ok(()); }
    let (mut r, mut ic, mut st, mut l) = (rows as c_int, in_cols as c_int, start as c_int, len as c_int);
    unsafe { launch("ops_slice_cols_fwd", g1d(total), 256, &mut [p_arg!(x), p_arg!(out), p_arg!(r), p_arg!(ic), p_arg!(st), p_arg!(l)]) }
}

pub unsafe fn slice_cols_bwd_acc(
    mut dy: *const f32, mut dx: *mut f32,
    rows: usize, in_cols: usize, start: usize, len: usize,
) -> Result<(), BackendError> {
    let total = rows * len;
    if total == 0 { return Ok(()); }
    let (mut r, mut ic, mut st, mut l) = (rows as c_int, in_cols as c_int, start as c_int, len as c_int);
    unsafe { launch("ops_slice_cols_bwd_acc", g1d(total), 256, &mut [p_arg!(dy), p_arg!(dx), p_arg!(r), p_arg!(ic), p_arg!(st), p_arg!(l)]) }
}

pub unsafe fn hcat_fwd(
    mut a: *const f32, mut b: *const f32, mut out: *mut f32,
    rows: usize, ca: usize, cb: usize,
) -> Result<(), BackendError> {
    let total = rows * (ca + cb);
    if total == 0 { return Ok(()); }
    let (mut r, mut cai, mut cbi) = (rows as c_int, ca as c_int, cb as c_int);
    unsafe { launch("ops_hcat_fwd", g1d(total), 256, &mut [p_arg!(a), p_arg!(b), p_arg!(out), p_arg!(r), p_arg!(cai), p_arg!(cbi)]) }
}

pub unsafe fn hcat_bwd_acc(
    mut dy: *const f32, mut da: *mut f32, mut db: *mut f32,
    rows: usize, ca: usize, cb: usize,
) -> Result<(), BackendError> {
    let total = rows * (ca + cb);
    if total == 0 { return Ok(()); }
    let (mut r, mut cai, mut cbi) = (rows as c_int, ca as c_int, cb as c_int);
    unsafe { launch("ops_hcat_bwd_acc", g1d(total), 256, &mut [p_arg!(dy), p_arg!(da), p_arg!(db), p_arg!(r), p_arg!(cai), p_arg!(cbi)]) }
}

pub unsafe fn repeat_rows_fwd(
    mut x: *const f32, mut out: *mut f32, rows: usize, cols: usize, times: usize,
) -> Result<(), BackendError> {
    let total = rows * times * cols;
    if total == 0 { return Ok(()); }
    let (mut r, mut c, mut t) = (rows as c_int, cols as c_int, times as c_int);
    unsafe { launch("ops_repeat_rows_fwd", g1d(total), 256, &mut [p_arg!(x), p_arg!(out), p_arg!(r), p_arg!(c), p_arg!(t)]) }
}

pub unsafe fn repeat_rows_bwd_acc(
    mut dy: *const f32, mut dx: *mut f32, rows: usize, cols: usize, times: usize,
) -> Result<(), BackendError> {
    let total = rows * cols;
    if total == 0 { return Ok(()); }
    let (mut r, mut c, mut t) = (rows as c_int, cols as c_int, times as c_int);
    unsafe { launch("ops_repeat_rows_bwd_acc", g1d(total), 256, &mut [p_arg!(dy), p_arg!(dx), p_arg!(r), p_arg!(c), p_arg!(t)]) }
}
