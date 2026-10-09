//! ROCm kernels for the Sheaf-ADMM model (`kernels/sheaf.hip`).
//!
//! Loaded at runtime from an embedded code object (`hipcc --genco`, see
//! build.rs) with `hipModuleLoadData` — NOT through the static hipcc archive
//! the other custom kernels use, whose fatbin registration has been seen to
//! drop kernels (adamw.hip). Every launch goes to the null stream, in order
//! with hipBLAS calls on a default-stream handle, so a sequence of launches
//! and GEMMs needs no explicit synchronization until the host reads back.
//!
//! Surface:
//! - generic graph ops — gather rows / scatter-add rows / batched mat-vec and
//!   its backward — backing `Op::{GatherRows,ScatterAddRows,BmvMm,
//!   BmvMmBackward}Resident` in the ROCm backend;
//! - the fused ADMM core (`core_fwd` / `core_bwd`, one workgroup per maze);
//! - dense helpers + a row-major `sgemm` for a device-resident encoder /
//!   decoder.
//!
//! All `unsafe fn`s take raw device pointers: the caller guarantees they are
//! valid hipMalloc'd regions of the documented sizes for the call's duration.

#![allow(clippy::too_many_arguments)]

use std::ffi::CString;
use std::os::raw::{c_int, c_uint, c_void};
use std::sync::OnceLock;

use super::rocm::ffi;
use super::rocm::HipBuffer;
use super::BackendError;

type HipModule = *mut c_void;
type HipFunction = *mut c_void;

#[link(name = "amdhip64")]
unsafe extern "C" {
    fn hipModuleLoadData(module: *mut HipModule, image: *const c_void) -> ffi::hipError_t;
    fn hipModuleGetFunction(f: *mut HipFunction, module: HipModule, name: *const std::os::raw::c_char) -> ffi::hipError_t;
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
    fn hipMemset(dst: *mut c_void, value: c_int, bytes: usize) -> ffi::hipError_t;
}

#[cfg(modgrad_sheaf_co)]
static CODE_OBJECT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/sheaf.co"));
#[cfg(not(modgrad_sheaf_co))]
static CODE_OBJECT: &[u8] = &[];

/// Whether the sheaf code object was compiled into this build.
pub fn kernels_present() -> bool {
    cfg!(modgrad_sheaf_co)
}

const KERNELS: &[&str] = &[
    "gather_rows_f32",
    "scatter_add_rows_f32",
    "bmv_f32",
    "bmv_bwd_dx_f32",
    "bmv_bwd_dw_f32",
    "sheaf_core_fwd",
    "sheaf_core_bwd",
    "rmsnorm_fwd_f32",
    "rmsnorm_bwd_f32",
    "layernorm_fwd_f32",
    "layernorm_bwd_f32",
    "bias_add_f32",
    "act_fwd_f32",
    "act_bwd_f32",
    "colsum_f32",
    "add_inplace_f32",
    "dec_cat_f32",
    "dec_cat_grad_x_f32",
    "softmax_ce_f32",
];

/// The loaded module and its kernel handles.
pub struct SheafKernels {
    funcs: Vec<(&'static str, HipFunction)>,
}

// Function handles are plain device-side identifiers; the HIP runtime is
// internally synchronized.
unsafe impl Send for SheafKernels {}
unsafe impl Sync for SheafKernels {}

fn chk(e: ffi::hipError_t, what: &str) -> Result<(), BackendError> {
    if e == 0 {
        Ok(())
    } else {
        Err(BackendError::Runtime(format!("{what}: {}", ffi::hip_err_str(e))))
    }
}

/// Load (once) and return the sheaf kernels.
pub fn kernels() -> Result<&'static SheafKernels, BackendError> {
    static K: OnceLock<Result<SheafKernels, String>> = OnceLock::new();
    let r = K.get_or_init(|| {
        if !kernels_present() {
            return Err("sheaf code object not built (needs --features rocm + hipcc)".into());
        }
        let mut module: HipModule = std::ptr::null_mut();
        let e = unsafe { hipModuleLoadData(&mut module, CODE_OBJECT.as_ptr() as *const c_void) };
        if e != 0 {
            return Err(format!("hipModuleLoadData(sheaf.co): {}", ffi::hip_err_str(e)));
        }
        let mut funcs = Vec::new();
        for &name in KERNELS.iter() {
            let cname = CString::new(name).unwrap();
            let mut f: HipFunction = std::ptr::null_mut();
            let e = unsafe { hipModuleGetFunction(&mut f, module, cname.as_ptr()) };
            if e != 0 {
                return Err(format!("hipModuleGetFunction({name}): {}", ffi::hip_err_str(e)));
            }
            funcs.push((name, f));
        }
        Ok(SheafKernels { funcs })
    });
    r.as_ref().map_err(|e| BackendError::Runtime(e.clone()))
}

impl SheafKernels {
    fn func(&self, name: &str) -> HipFunction {
        self.funcs.iter().find(|(n, _)| *n == name).map(|(_, f)| *f).expect("unknown sheaf kernel")
    }

    /// Launch `name` on the null stream. `params` are pointers to each kernel
    /// argument, in order.
    pub unsafe fn launch(
        &self,
        name: &str,
        grid: u32,
        block: u32,
        shared_bytes: u32,
        params: &mut [*mut c_void],
    ) -> Result<(), BackendError> {
        let e = unsafe {
            hipModuleLaunchKernel(
                self.func(name),
                grid,
                1,
                1,
                block,
                1,
                1,
                shared_bytes,
                std::ptr::null_mut(),
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        chk(e, name)
    }
}

/// Number of 256-thread blocks covering `n` items.
#[inline]
pub fn blocks(n: usize) -> u32 {
    n.div_ceil(256).max(1) as u32
}

macro_rules! p {
    ($x:expr) => {
        &mut $x as *mut _ as *mut c_void
    };
}

// ─── generic graph ops ──────────────────────────────────────────────────────

/// `out[k,:] = x[idx[k],:]`.
pub unsafe fn gather_rows(x: *const f32, idx: *const u32, out: *mut f32, e: usize, d: usize) -> Result<(), BackendError> {
    let k = kernels()?;
    let (mut x, mut idx, mut out, mut e_, mut d_) = (x, idx, out, e as c_int, d as c_int);
    unsafe { k.launch("gather_rows_f32", blocks(e * d), 256, 0, &mut [p!(x), p!(idx), p!(out), p!(e_), p!(d_)]) }
}

/// `out[idx[k],:] += src[k,:]` (float atomics).
pub unsafe fn scatter_add_rows(src: *const f32, idx: *const u32, out: *mut f32, e: usize, d: usize) -> Result<(), BackendError> {
    let k = kernels()?;
    let (mut s, mut idx, mut out, mut e_, mut d_) = (src, idx, out, e as c_int, d as c_int);
    unsafe { k.launch("scatter_add_rows_f32", blocks(e * d), 256, 0, &mut [p!(s), p!(idx), p!(out), p!(e_), p!(d_)]) }
}

/// `out[b,i] = Σ_j x[b,j] w[b,i,j]`.
pub unsafe fn bmv(x: *const f32, w: *const f32, out: *mut f32, e: usize, m: usize, kk: usize) -> Result<(), BackendError> {
    let k = kernels()?;
    let (mut x, mut w, mut out) = (x, w, out);
    let (mut e_, mut m_, mut k_) = (e as c_int, m as c_int, kk as c_int);
    unsafe { k.launch("bmv_f32", blocks(e * m), 256, 0, &mut [p!(x), p!(w), p!(out), p!(e_), p!(m_), p!(k_)]) }
}

/// Accumulating backward of [`bmv`].
pub unsafe fn bmv_bwd(
    x: *const f32,
    w: *const f32,
    g: *const f32,
    dx: *mut f32,
    dw: *mut f32,
    e: usize,
    m: usize,
    kk: usize,
) -> Result<(), BackendError> {
    let k = kernels()?;
    let (mut x, mut w, mut g, mut dx, mut dw) = (x, w, g, dx, dw);
    let (mut e_, mut m_, mut k_) = (e as c_int, m as c_int, kk as c_int);
    unsafe {
        k.launch("bmv_bwd_dx_f32", blocks(e * kk), 256, 0, &mut [p!(g), p!(w), p!(dx), p!(e_), p!(m_), p!(k_)])?;
        k.launch("bmv_bwd_dw_f32", blocks(e * m * kk), 256, 0, &mut [p!(g), p!(x), p!(dw), p!(e_), p!(m_), p!(k_)])
    }
}

// ─── fused ADMM core ────────────────────────────────────────────────────────

/// Compile-time stalk sizes the kernel is built for (`#define`s in sheaf.hip).
pub const CORE_DV: usize = 10;
pub const CORE_DE: usize = 5;
pub const CORE_RANK: usize = 4;
pub const CORE_NDIR: usize = 8;
pub const CORE_MAXC: usize = 8;
/// Threads per core workgroup (`NT` in sheaf.hip). 288 = 9 wave32s: one pass
/// over the 272 edges of the 19×19 training graph.
pub const CORE_THREADS: u32 = 288;

/// Kernel argument block — layout must match `struct CoreArgs` in sheaf.hip.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CoreArgs {
    pub h: *const f32,
    pub qd: *const f32,
    pub q: *const f32,
    pub l1: *const f32,
    pub up: *const f32,
    pub la: *const f32,
    pub lb: *const f32,
    pub rm: *const f32,
    pub eu: *const u32,
    pub ev: *const u32,
    pub esu: *const u32,
    pub esv: *const u32,
    pub inc_ptr: *const u32,
    pub inc: *const u32,
    pub zs: *mut f32,
    pub ys: *mut f32,
    pub xw: *mut f32,
    pub gxw: *const f32,
    pub g_h: *mut f32,
    pub g_qd: *mut f32,
    pub g_q: *mut f32,
    pub g_l1: *mut f32,
    pub g_up: *mut f32,
    pub g_la: *mut f32,
    pub g_lb: *mut f32,
    pub g_rm: *mut f32,
    /// `[B]` per-maze `d loss / d rho` partials (backward only).
    pub g_rho: *mut f32,
    pub hist: *mut f32,
    pub n_agents: c_int,
    pub n_edges: c_int,
    pub k_iters: c_int,
    pub window: c_int,
    pub cg_iters: c_int,
    pub rho: f32,
    pub gamma: f32,
    pub scale: f32,
    pub eps: f32,
}

const RMN: usize = CORE_NDIR * CORE_DE * CORE_DV;

/// Dynamic LDS bytes for the forward / backward core kernels.
pub fn core_shared_bytes(n_agents: usize, n_edges: usize, backward: bool) -> usize {
    let nv = n_agents * CORE_DV;
    let header = 2 * RMN + 64 + 4 * (CORE_MAXC + 1);
    let vecs = if backward { 10 } else { 8 };
    4 * (header + vecs * nv + n_edges * 2 * CORE_DV)
}

/// Max dynamic LDS per workgroup on gfx11.
pub const MAX_SHARED_BYTES: usize = 65536;

/// Forward K sweeps for `batch` mazes (one workgroup each).
pub unsafe fn core_fwd(args: &CoreArgs, batch: usize) -> Result<(), BackendError> {
    let k = kernels()?;
    let sh = core_shared_bytes(args.n_agents as usize, args.n_edges as usize, false);
    let mut a = *args;
    unsafe { k.launch("sheaf_core_fwd", batch as u32, CORE_THREADS, sh as u32, &mut [p!(a)]) }
}

/// Reverse K sweeps. The host must zero `g_qd/g_q/g_l1/g_up/g_la/g_lb` first.
pub unsafe fn core_bwd(args: &CoreArgs, batch: usize) -> Result<(), BackendError> {
    let k = kernels()?;
    let sh = core_shared_bytes(args.n_agents as usize, args.n_edges as usize, true);
    let mut a = *args;
    unsafe { k.launch("sheaf_core_bwd", batch as u32, CORE_THREADS, sh as u32, &mut [p!(a)]) }
}

// ─── dense helpers (encoder / decoder) ──────────────────────────────────────

pub unsafe fn rmsnorm_fwd(x: *const f32, s: *const f32, y: *mut f32, rinv: *mut f32, r: usize, d: usize, eps: f32) -> Result<(), BackendError> {
    let k = kernels()?;
    let (mut x, mut s, mut y, mut ri, mut r_, mut d_, mut eps) = (x, s, y, rinv, r as c_int, d as c_int, eps);
    unsafe { k.launch("rmsnorm_fwd_f32", blocks(r), 256, 0, &mut [p!(x), p!(s), p!(y), p!(ri), p!(r_), p!(d_), p!(eps)]) }
}

/// `gx` may be null (only the scale-grad rows are wanted).
pub unsafe fn rmsnorm_bwd(
    x: *const f32,
    s: *const f32,
    rinv: *const f32,
    gy: *const f32,
    gx: *mut f32,
    gs_rows: *mut f32,
    r: usize,
    d: usize,
) -> Result<(), BackendError> {
    let k = kernels()?;
    let (mut x, mut s, mut ri, mut gy, mut gx, mut gs) = (x, s, rinv, gy, gx, gs_rows);
    let (mut r_, mut d_) = (r as c_int, d as c_int);
    unsafe {
        k.launch("rmsnorm_bwd_f32", blocks(r), 256, 0, &mut [p!(x), p!(s), p!(ri), p!(gy), p!(gx), p!(gs), p!(r_), p!(d_)])
    }
}

pub unsafe fn layernorm_fwd(
    x: *const f32,
    s: *const f32,
    b: *const f32,
    y: *mut f32,
    mean: *mut f32,
    rstd: *mut f32,
    r: usize,
    d: usize,
    eps: f32,
) -> Result<(), BackendError> {
    let k = kernels()?;
    let (mut x, mut s, mut b, mut y, mut mu, mut rs) = (x, s, b, y, mean, rstd);
    let (mut r_, mut d_, mut eps) = (r as c_int, d as c_int, eps);
    unsafe {
        k.launch(
            "layernorm_fwd_f32",
            blocks(r),
            256,
            0,
            &mut [p!(x), p!(s), p!(b), p!(y), p!(mu), p!(rs), p!(r_), p!(d_), p!(eps)],
        )
    }
}

/// `gx` overwritten (`acc=false`) or accumulated (`acc=true`).
pub unsafe fn layernorm_bwd(
    x: *const f32,
    s: *const f32,
    mean: *const f32,
    rstd: *const f32,
    gy: *const f32,
    gx: *mut f32,
    gs_rows: *mut f32,
    r: usize,
    d: usize,
    acc: bool,
) -> Result<(), BackendError> {
    let k = kernels()?;
    let (mut x, mut s, mut mu, mut rs, mut gy, mut gx, mut gs) = (x, s, mean, rstd, gy, gx, gs_rows);
    let (mut r_, mut d_, mut a_) = (r as c_int, d as c_int, acc as c_int);
    unsafe {
        k.launch(
            "layernorm_bwd_f32",
            blocks(r),
            256,
            0,
            &mut [p!(x), p!(s), p!(mu), p!(rs), p!(gy), p!(gx), p!(gs), p!(r_), p!(d_), p!(a_)],
        )
    }
}

pub unsafe fn bias_add(y: *mut f32, b: *const f32, r: usize, m: usize) -> Result<(), BackendError> {
    let k = kernels()?;
    let (mut y, mut b, mut r_, mut m_) = (y, b, r as c_int, m as c_int);
    unsafe { k.launch("bias_add_f32", blocks(r * m), 256, 0, &mut [p!(y), p!(b), p!(r_), p!(m_)]) }
}

/// Activation modes for [`act_fwd`] / [`act_bwd`].
#[derive(Clone, Copy)]
pub enum Act {
    Gelu = 0,
    Softplus = 1,
    SoftplusAdd = 2,
}

pub unsafe fn act_fwd(x: *const f32, y: *mut f32, n: usize, act: Act, add: f32) -> Result<(), BackendError> {
    let k = kernels()?;
    let (mut x, mut y, mut n_, mut mode, mut add) = (x, y, n as c_int, act as c_int, add);
    unsafe { k.launch("act_fwd_f32", blocks(n), 256, 0, &mut [p!(x), p!(y), p!(n_), p!(mode), p!(add)]) }
}

/// `gpre = g · act'(pre)` (softplus' = sigmoid). In-place (`gpre == g`) is fine.
pub unsafe fn act_bwd(pre: *const f32, g: *const f32, gpre: *mut f32, n: usize, act: Act) -> Result<(), BackendError> {
    let k = kernels()?;
    let mode = match act {
        Act::Gelu => 0,
        _ => 1,
    };
    let (mut pre, mut g, mut gp, mut n_, mut mode) = (pre, g, gpre, n as c_int, mode as c_int);
    unsafe { k.launch("act_bwd_f32", blocks(n), 256, 0, &mut [p!(pre), p!(g), p!(gp), p!(n_), p!(mode)]) }
}

/// `out[c] (+)= Σ_r x[r,c]` — deterministic block-per-column reduction.
pub unsafe fn colsum(x: *const f32, out: *mut f32, r: usize, m: usize, acc: bool) -> Result<(), BackendError> {
    let k = kernels()?;
    let (mut x, mut out, mut r_, mut m_, mut a_) = (x, out, r as c_int, m as c_int, acc as c_int);
    unsafe { k.launch("colsum_f32", m as u32, 256, 0, &mut [p!(x), p!(out), p!(r_), p!(m_), p!(a_)]) }
}

pub unsafe fn add_inplace(y: *mut f32, x: *const f32, n: usize) -> Result<(), BackendError> {
    let k = kernels()?;
    let (mut y, mut x, mut n_) = (y, x, n as c_int);
    unsafe { k.launch("add_inplace_f32", blocks(n), 256, 0, &mut [p!(y), p!(x), p!(n_)]) }
}

pub unsafe fn dec_cat(patch: *const f32, xw: *const f32, cat: *mut f32, b: usize, w: usize, n: usize, pl: usize, d: usize) -> Result<(), BackendError> {
    let k = kernels()?;
    let (mut pa, mut xw, mut cat) = (patch, xw, cat);
    let (mut b_, mut w_, mut n_, mut p_, mut d_) = (b as c_int, w as c_int, n as c_int, pl as c_int, d as c_int);
    unsafe {
        k.launch(
            "dec_cat_f32",
            blocks(b * w * n * (pl + d)),
            256,
            0,
            &mut [p!(pa), p!(xw), p!(cat), p!(b_), p!(w_), p!(n_), p!(p_), p!(d_)],
        )
    }
}

pub unsafe fn dec_cat_grad_x(gcat: *const f32, gx: *mut f32, rows: usize, pl: usize, d: usize) -> Result<(), BackendError> {
    let k = kernels()?;
    let (mut gc, mut gx, mut r_, mut p_, mut d_) = (gcat, gx, rows as c_int, pl as c_int, d as c_int);
    unsafe { k.launch("dec_cat_grad_x_f32", blocks(rows * d), 256, 0, &mut [p!(gc), p!(gx), p!(r_), p!(p_), p!(d_)]) }
}

pub unsafe fn softmax_ce(logits: *const f32, tgt: *const i32, glog: *mut f32, loss_rows: *mut f32, r: usize, c: usize, scale: f32) -> Result<(), BackendError> {
    let k = kernels()?;
    let (mut lg, mut tg, mut gl, mut lr) = (logits, tgt, glog, loss_rows);
    let (mut r_, mut c_, mut sc) = (r as c_int, c as c_int, scale);
    unsafe { k.launch("softmax_ce_f32", blocks(r), 256, 0, &mut [p!(lg), p!(tg), p!(gl), p!(lr), p!(r_), p!(c_), p!(sc)]) }
}

// ─── memory helpers ─────────────────────────────────────────────────────────

/// `hipMemset(ptr, 0, n·4)`.
pub unsafe fn zero(ptr: *mut f32, n: usize) -> Result<(), BackendError> {
    chk(unsafe { hipMemset(ptr as *mut c_void, 0, n * 4) }, "hipMemset")
}

/// Allocate a device buffer of `n` f32 (at least 1 element).
pub fn alloc(n: usize) -> Result<HipBuffer, BackendError> {
    HipBuffer::new(n.max(1) * 4)
}

/// Upload a `u32`/`i32` array into a fresh device buffer.
pub fn upload_u32(v: &[u32]) -> Result<HipBuffer, BackendError> {
    let b = HipBuffer::new(v.len().max(1) * 4)?;
    let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
    b.copy_from_host_bytes(bytes)?;
    Ok(b)
}

/// Block until all queued device work is done (surfaces async kernel faults).
pub fn sync() -> Result<(), BackendError> {
    chk(unsafe { ffi::hipDeviceSynchronize() }, "hipDeviceSynchronize")
}

// ─── row-major SGEMM on a private hipBLAS handle (null stream) ──────────────

/// A hipBLAS handle for row-major `C = α·op(A)·op(B) + β·C`.
pub struct Blas {
    h: ffi::hipblasHandle_t,
}
unsafe impl Send for Blas {}

impl Blas {
    pub fn new() -> Result<Self, BackendError> {
        let mut h: ffi::hipblasHandle_t = std::ptr::null_mut();
        let st = unsafe { ffi::hipblasCreate(&mut h) };
        if st != 0 {
            return Err(BackendError::Runtime(format!("hipblasCreate: status {st}")));
        }
        Ok(Blas { h })
    }

    /// Row-major `C[m,n] = α·op(A)·op(B) + β·C`, `op(A)` `[m,k]`, `op(B)` `[k,n]`.
    /// `ta`/`tb`: whether A / B are stored transposed (A stored `[k,m]`, B `[n,k]`).
    pub unsafe fn sgemm(
        &self,
        ta: bool,
        tb: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: *const f32,
        b: *const f32,
        beta: f32,
        c: *mut f32,
    ) -> Result<(), BackendError> {
        // Row-major C = op(A) op(B)  ⇔  column-major Cᵀ = op(B)ᵀ op(A)ᵀ.
        let lda = if ta { m } else { k } as c_int;
        let ldb = if tb { k } else { n } as c_int;
        let opb = if tb { ffi::HIPBLAS_OP_T } else { ffi::HIPBLAS_OP_N };
        let opa = if ta { ffi::HIPBLAS_OP_T } else { ffi::HIPBLAS_OP_N };
        let st = unsafe {
            ffi::hipblasSgemm(
                self.h,
                opb,
                opa,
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
        if st != 0 {
            return Err(BackendError::Runtime(format!("hipblasSgemm: status {st}")));
        }
        Ok(())
    }
}

impl Drop for Blas {
    fn drop(&mut self) {
        unsafe { ffi::hipblasDestroy(self.h) };
    }
}
