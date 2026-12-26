//! ROCm runtime-loaded sequence transformer kernels (`kernels/seq_ops.hip`).
//!
//! Loaded once from an embedded code object (`hipcc --genco`, see `build.rs`)
//! via `hipModuleLoadData`. All launches run on the null (default) stream so
//! they chain stream-ordered with `hipblasSgemm` without intermediate syncs.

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

#[cfg(modgrad_seq_co)]
static CODE_OBJECT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/seq_ops.co"));
#[cfg(not(modgrad_seq_co))]
static CODE_OBJECT: &[u8] = &[];

pub fn kernels_present() -> bool {
    cfg!(modgrad_seq_co)
}

const KERNELS: &[&str] = &[
    "gather_embed_f32",
    "add_bias_rows_f32",
    "add_vec_f32",
    "add_inplace_f32",
    "rms_norm_fwd_f32",
    "rms_norm_bwd_dx_f32",
    "rope_seq_f32",
    "swiglu_fwd_f32",
    "swiglu_bwd_f32",
    "causal_gqa_fwd_f32",
    "causal_gqa_bwd_dq_f32",
    "causal_gqa_bwd_dkv_f32",
    "ce_loss_grad_f32",
    "argmax_row_f32",
];

pub struct SeqKernels {
    funcs: Vec<(&'static str, HipFunction)>,
}

unsafe impl Send for SeqKernels {}
unsafe impl Sync for SeqKernels {}

impl SeqKernels {
    fn get(&self, name: &str) -> Result<HipFunction, BackendError> {
        self.funcs
            .iter()
            .find(|(n, _)| *n == name)
            .map(|(_, f)| *f)
            .ok_or_else(|| BackendError::Runtime(format!("seq_ops kernel missing: {name}")))
    }
}

fn chk(e: ffi::hipError_t, what: &str) -> Result<(), BackendError> {
    if e == 0 {
        Ok(())
    } else {
        Err(BackendError::Runtime(format!("{what}: {}", ffi::hip_err_str(e))))
    }
}

pub fn kernels() -> Result<&'static SeqKernels, BackendError> {
    static K: OnceLock<Result<SeqKernels, String>> = OnceLock::new();
    let r = K.get_or_init(|| {
        if !kernels_present() {
            return Err("seq_ops code object not built (needs --features rocm + hipcc)".into());
        }
        let mut module: HipModule = std::ptr::null_mut();
        let e = unsafe { hipModuleLoadData(&mut module, CODE_OBJECT.as_ptr() as *const c_void) };
        if e != 0 {
            return Err(format!("hipModuleLoadData(seq_ops.co): {}", ffi::hip_err_str(e)));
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
        Ok(SeqKernels { funcs })
    });
    match r {
        Ok(k) => Ok(k),
        Err(e) => Err(BackendError::Runtime(e.clone())),
    }
}

unsafe fn launch(
    name: &str,
    grid: (c_uint, c_uint, c_uint),
    block: (c_uint, c_uint, c_uint),
    params: &mut [*mut c_void],
) -> Result<(), BackendError> {
    let f = kernels()?.get(name)?;
    let e = unsafe {
        hipModuleLaunchKernel(
            f,
            grid.0,
            grid.1,
            grid.2,
            block.0,
            block.1,
            block.2,
            0,
            std::ptr::null_mut(),
            params.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    chk(e, name)
}

#[inline]
fn grid_1d(n: usize, block: usize) -> c_uint {
    ((n + block - 1) / block).max(1) as c_uint
}

pub unsafe fn gather_embed_f32(
    embed: *const f32,
    ids: *const i32,
    out: *mut f32,
    t: usize,
    d: usize,
    v: usize,
) -> Result<(), BackendError> {
    let (mut t_i, mut d_i, mut v_i) = (t as c_int, d as c_int, v as c_int);
    let (mut e_p, mut i_p, mut o_p) = (embed, ids, out);
    let mut params = [
        &mut e_p as *mut _ as *mut c_void,
        &mut i_p as *mut _ as *mut c_void,
        &mut o_p as *mut _ as *mut c_void,
        &mut t_i as *mut _ as *mut c_void,
        &mut d_i as *mut _ as *mut c_void,
        &mut v_i as *mut _ as *mut c_void,
    ];
    unsafe { launch("gather_embed_f32", (t as c_uint, 1, 1), (256, 1, 1), &mut params) }
}

pub unsafe fn add_bias_rows_f32(
    y: *mut f32,
    bias: *const f32,
    t: usize,
    d: usize,
) -> Result<(), BackendError> {
    let (mut t_i, mut d_i) = (t as c_int, d as c_int);
    let (mut y_p, mut b_p) = (y, bias);
    let mut params = [
        &mut y_p as *mut _ as *mut c_void,
        &mut b_p as *mut _ as *mut c_void,
        &mut t_i as *mut _ as *mut c_void,
        &mut d_i as *mut _ as *mut c_void,
    ];
    unsafe { launch("add_bias_rows_f32", (grid_1d(t * d, 256), 1, 1), (256, 1, 1), &mut params) }
}

pub unsafe fn add_vec_f32(
    a: *const f32,
    b: *const f32,
    out: *mut f32,
    n: usize,
) -> Result<(), BackendError> {
    let mut n_i = n as c_int;
    let (mut a_p, mut b_p, mut o_p) = (a, b, out);
    let mut params = [
        &mut a_p as *mut _ as *mut c_void,
        &mut b_p as *mut _ as *mut c_void,
        &mut o_p as *mut _ as *mut c_void,
        &mut n_i as *mut _ as *mut c_void,
    ];
    unsafe { launch("add_vec_f32", (grid_1d(n, 256), 1, 1), (256, 1, 1), &mut params) }
}

pub unsafe fn add_inplace_f32(
    dst: *mut f32,
    src: *const f32,
    n: usize,
) -> Result<(), BackendError> {
    let mut n_i = n as c_int;
    let (mut d_p, mut s_p) = (dst, src);
    let mut params = [
        &mut d_p as *mut _ as *mut c_void,
        &mut s_p as *mut _ as *mut c_void,
        &mut n_i as *mut _ as *mut c_void,
    ];
    unsafe { launch("add_inplace_f32", (grid_1d(n, 256), 1, 1), (256, 1, 1), &mut params) }
}

pub unsafe fn rms_norm_fwd_f32(
    x: *const f32,
    w: *const f32,
    y: *mut f32,
    inv_rms: *mut f32,
    t: usize,
    d: usize,
    eps: f32,
) -> Result<(), BackendError> {
    let (mut t_i, mut d_i, mut eps_f) = (t as c_int, d as c_int, eps);
    let (mut x_p, mut w_p, mut y_p, mut ir_p) = (x, w, y, inv_rms);
    let mut params = [
        &mut x_p as *mut _ as *mut c_void,
        &mut w_p as *mut _ as *mut c_void,
        &mut y_p as *mut _ as *mut c_void,
        &mut ir_p as *mut _ as *mut c_void,
        &mut t_i as *mut _ as *mut c_void,
        &mut d_i as *mut _ as *mut c_void,
        &mut eps_f as *mut _ as *mut c_void,
    ];
    unsafe { launch("rms_norm_fwd_f32", (t as c_uint, 1, 1), (256, 1, 1), &mut params) }
}

pub unsafe fn rms_norm_bwd_dx_f32(
    x: *const f32,
    w: *const f32,
    inv_rms: *const f32,
    dy: *const f32,
    dx: *mut f32,
    t: usize,
    d: usize,
) -> Result<(), BackendError> {
    let (mut t_i, mut d_i) = (t as c_int, d as c_int);
    let (mut x_p, mut w_p, mut ir_p, mut dy_p, mut dx_p) = (x, w, inv_rms, dy, dx);
    let mut params = [
        &mut x_p as *mut _ as *mut c_void,
        &mut w_p as *mut _ as *mut c_void,
        &mut ir_p as *mut _ as *mut c_void,
        &mut dy_p as *mut _ as *mut c_void,
        &mut dx_p as *mut _ as *mut c_void,
        &mut t_i as *mut _ as *mut c_void,
        &mut d_i as *mut _ as *mut c_void,
    ];
    unsafe { launch("rms_norm_bwd_dx_f32", (t as c_uint, 1, 1), (256, 1, 1), &mut params) }
}

pub unsafe fn rope_seq_f32(
    data: *mut f32,
    cos_tab: *const f32,
    sin_tab: *const f32,
    t: usize,
    n_heads: usize,
    head_dim: usize,
    inverse: bool,
) -> Result<(), BackendError> {
    let (mut t_i, mut nh_i, mut hd_i, mut inv_i) =
        (t as c_int, n_heads as c_int, head_dim as c_int, if inverse { 1 } else { 0 } as c_int);
    let (mut d_p, mut c_p, mut s_p) = (data, cos_tab, sin_tab);
    let total = t * n_heads * (head_dim / 2);
    let mut params = [
        &mut d_p as *mut _ as *mut c_void,
        &mut c_p as *mut _ as *mut c_void,
        &mut s_p as *mut _ as *mut c_void,
        &mut t_i as *mut _ as *mut c_void,
        &mut nh_i as *mut _ as *mut c_void,
        &mut hd_i as *mut _ as *mut c_void,
        &mut inv_i as *mut _ as *mut c_void,
    ];
    unsafe { launch("rope_seq_f32", (grid_1d(total, 256), 1, 1), (256, 1, 1), &mut params) }
}

pub unsafe fn swiglu_fwd_f32(
    gate: *const f32,
    up: *const f32,
    out: *mut f32,
    n: usize,
) -> Result<(), BackendError> {
    let mut n_i = n as c_int;
    let (mut g_p, mut u_p, mut o_p) = (gate, up, out);
    let mut params = [
        &mut g_p as *mut _ as *mut c_void,
        &mut u_p as *mut _ as *mut c_void,
        &mut o_p as *mut _ as *mut c_void,
        &mut n_i as *mut _ as *mut c_void,
    ];
    unsafe { launch("swiglu_fwd_f32", (grid_1d(n, 256), 1, 1), (256, 1, 1), &mut params) }
}

pub unsafe fn swiglu_bwd_f32(
    d_out: *const f32,
    gate: *const f32,
    up: *const f32,
    d_gate: *mut f32,
    d_up: *mut f32,
    n: usize,
) -> Result<(), BackendError> {
    let mut n_i = n as c_int;
    let (mut dy_p, mut g_p, mut u_p, mut dg_p, mut du_p) = (d_out, gate, up, d_gate, d_up);
    let mut params = [
        &mut dy_p as *mut _ as *mut c_void,
        &mut g_p as *mut _ as *mut c_void,
        &mut u_p as *mut _ as *mut c_void,
        &mut dg_p as *mut _ as *mut c_void,
        &mut du_p as *mut _ as *mut c_void,
        &mut n_i as *mut _ as *mut c_void,
    ];
    unsafe { launch("swiglu_bwd_f32", (grid_1d(n, 256), 1, 1), (256, 1, 1), &mut params) }
}

pub unsafe fn causal_gqa_fwd_f32(
    q: *const f32,
    k: *const f32,
    v: *const f32,
    ctx: *mut f32,
    probs: *mut f32,
    t: usize,
    nh: usize,
    n_kv: usize,
    hd: usize,
    q_scale: f32,
) -> Result<(), BackendError> {
    debug_assert!(hd <= 256);
    let (mut t_i, mut nh_i, mut nkv_i, mut hd_i, mut qs_f) =
        (t as c_int, nh as c_int, n_kv as c_int, hd as c_int, q_scale);
    let (mut q_p, mut k_p, mut v_p, mut c_p, mut pr_p) = (q, k, v, ctx, probs);
    let mut params = [
        &mut q_p as *mut _ as *mut c_void,
        &mut k_p as *mut _ as *mut c_void,
        &mut v_p as *mut _ as *mut c_void,
        &mut c_p as *mut _ as *mut c_void,
        &mut pr_p as *mut _ as *mut c_void,
        &mut t_i as *mut _ as *mut c_void,
        &mut nh_i as *mut _ as *mut c_void,
        &mut nkv_i as *mut _ as *mut c_void,
        &mut hd_i as *mut _ as *mut c_void,
        &mut qs_f as *mut _ as *mut c_void,
    ];
    unsafe { launch("causal_gqa_fwd_f32", (t as c_uint, nh as c_uint, 1), (64, 1, 1), &mut params) }
}

pub unsafe fn causal_gqa_bwd_dq_f32(
    d_ctx: *const f32,
    k: *const f32,
    v: *const f32,
    probs: *const f32,
    dq: *mut f32,
    ds_buf: *mut f32,
    t: usize,
    nh: usize,
    n_kv: usize,
    hd: usize,
    q_scale: f32,
) -> Result<(), BackendError> {
    debug_assert!(hd <= 256);
    let (mut t_i, mut nh_i, mut nkv_i, mut hd_i, mut qs_f) =
        (t as c_int, nh as c_int, n_kv as c_int, hd as c_int, q_scale);
    let (mut dc_p, mut k_p, mut v_p, mut pr_p, mut dq_p, mut ds_p) =
        (d_ctx, k, v, probs, dq, ds_buf);
    let mut params = [
        &mut dc_p as *mut _ as *mut c_void,
        &mut k_p as *mut _ as *mut c_void,
        &mut v_p as *mut _ as *mut c_void,
        &mut pr_p as *mut _ as *mut c_void,
        &mut dq_p as *mut _ as *mut c_void,
        &mut ds_p as *mut _ as *mut c_void,
        &mut t_i as *mut _ as *mut c_void,
        &mut nh_i as *mut _ as *mut c_void,
        &mut nkv_i as *mut _ as *mut c_void,
        &mut hd_i as *mut _ as *mut c_void,
        &mut qs_f as *mut _ as *mut c_void,
    ];
    unsafe { launch("causal_gqa_bwd_dq_f32", (t as c_uint, nh as c_uint, 1), (64, 1, 1), &mut params) }
}

pub unsafe fn causal_gqa_bwd_dkv_f32(
    d_ctx: *const f32,
    q: *const f32,
    probs: *const f32,
    ds_buf: *const f32,
    dk: *mut f32,
    dv: *mut f32,
    t: usize,
    nh: usize,
    n_kv: usize,
    hd: usize,
) -> Result<(), BackendError> {
    let (mut t_i, mut nh_i, mut nkv_i, mut hd_i) =
        (t as c_int, nh as c_int, n_kv as c_int, hd as c_int);
    let (mut dc_p, mut q_p, mut pr_p, mut ds_p, mut dk_p, mut dv_p) =
        (d_ctx, q, probs, ds_buf, dk, dv);
    let mut params = [
        &mut dc_p as *mut _ as *mut c_void,
        &mut q_p as *mut _ as *mut c_void,
        &mut pr_p as *mut _ as *mut c_void,
        &mut ds_p as *mut _ as *mut c_void,
        &mut dk_p as *mut _ as *mut c_void,
        &mut dv_p as *mut _ as *mut c_void,
        &mut t_i as *mut _ as *mut c_void,
        &mut nh_i as *mut _ as *mut c_void,
        &mut nkv_i as *mut _ as *mut c_void,
        &mut hd_i as *mut _ as *mut c_void,
    ];
    unsafe {
        launch(
            "causal_gqa_bwd_dkv_f32",
            (t as c_uint, n_kv as c_uint, 1),
            (64, 1, 1),
            &mut params,
        )
    }
}

pub unsafe fn ce_loss_grad_f32(
    logits: *mut f32,
    targets: *const i32,
    row_losses: *mut f32,
    t: usize,
    v: usize,
    loss_start: usize,
    inv_n: f32,
    write_grad: bool,
) -> Result<(), BackendError> {
    let (mut t_i, mut v_i, mut ls_i, mut inv_f, mut wg_i) = (
        t as c_int,
        v as c_int,
        loss_start as c_int,
        inv_n,
        if write_grad { 1 } else { 0 } as c_int,
    );
    let (mut l_p, mut tg_p, mut rl_p) = (logits, targets, row_losses);
    let mut params = [
        &mut l_p as *mut _ as *mut c_void,
        &mut tg_p as *mut _ as *mut c_void,
        &mut rl_p as *mut _ as *mut c_void,
        &mut t_i as *mut _ as *mut c_void,
        &mut v_i as *mut _ as *mut c_void,
        &mut ls_i as *mut _ as *mut c_void,
        &mut inv_f as *mut _ as *mut c_void,
        &mut wg_i as *mut _ as *mut c_void,
    ];
    unsafe { launch("ce_loss_grad_f32", (t as c_uint, 1, 1), (256, 1, 1), &mut params) }
}

pub unsafe fn argmax_row_f32(
    row: *const f32,
    out_idx: *mut i32,
    v: usize,
) -> Result<(), BackendError> {
    let mut v_i = v as c_int;
    let (mut r_p, mut o_p) = (row, out_idx);
    let mut params = [
        &mut r_p as *mut _ as *mut c_void,
        &mut o_p as *mut _ as *mut c_void,
        &mut v_i as *mut _ as *mut c_void,
    ];
    unsafe { launch("argmax_row_f32", (1, 1, 1), (256, 1, 1), &mut params) }
}
