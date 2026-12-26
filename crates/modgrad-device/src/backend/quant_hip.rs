//! Runtime-loaded wave32 HIP quantized matvec kernels (`kernels/quant_matvec.hip`).
//!
//! Loaded once via `hipModuleLoadData` (matching `sheaf_hip.rs`) to avoid static
//! fatbin registration issues across ROCm versions. Covers all 13 GGML quant
//! formats used by `Inkling-2-Mini-UD-Q3_K_XL.gguf`, parallel batched MoE
//! (`grid.y = top_k`), `moe_reduce_f32`, `situ_act_f32`, `rms_norm_batch_f32`,
//! and `loop_blend_f32`.

#![allow(clippy::too_many_arguments)]

use std::ffi::CString;
use std::os::raw::{c_int, c_uint, c_void};
use std::sync::OnceLock;

use crate::kfd::gguf::GgmlType;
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
    fn hipMemset(dst: *mut c_void, value: c_int, bytes: usize) -> ffi::hipError_t;
    fn hipMemsetAsync(
        dst: *mut c_void,
        value: c_int,
        bytes: usize,
        stream: ffi::hipStream_t,
    ) -> ffi::hipError_t;
    fn hipMemcpyAsync(
        dst: *mut c_void,
        src: *const c_void,
        size: usize,
        kind: c_int,
        stream: ffi::hipStream_t,
    ) -> ffi::hipError_t;
}

thread_local! {
    static LAUNCH_STREAM: std::cell::Cell<ffi::hipStream_t> = const { std::cell::Cell::new(std::ptr::null_mut()) };
}

#[inline]
fn current_stream() -> ffi::hipStream_t {
    LAUNCH_STREAM.with(|c| c.get())
}

struct LaunchStreamGuard(ffi::hipStream_t);
impl Drop for LaunchStreamGuard {
    fn drop(&mut self) {
        LAUNCH_STREAM.with(|c| c.set(self.0));
    }
}

/// Reusable HIP Graph runner that captures any sequence of `quant_hip::launch_*` calls
/// on a dedicated stream and replays them in a single `hipGraphLaunch`.
pub struct HipGraphRunner {
    stream: ffi::hipStream_t,
    graph: ffi::hipGraph_t,
    exec: ffi::hipGraphExec_t,
}

unsafe impl Send for HipGraphRunner {}
unsafe impl Sync for HipGraphRunner {}

impl HipGraphRunner {
    /// Capture all `quant_hip::launch_*` calls executed inside `f` into an instantiated HIP graph.
    pub fn capture<F>(f: F) -> Result<Self, BackendError>
    where
        F: FnOnce() -> Result<(), BackendError>,
    {
        let mut stream: ffi::hipStream_t = std::ptr::null_mut();
        chk(unsafe { ffi::hipStreamCreate(&mut stream) }, "hipStreamCreate")?;
        chk(unsafe { ffi::hipDeviceSynchronize() }, "hipDeviceSynchronize(pre-capture)")?;
        let e_beg = unsafe { ffi::hipStreamBeginCapture(stream, 1) };
        if e_beg != 0 {
            unsafe { ffi::hipStreamDestroy(stream); }
            return Err(BackendError::Runtime(format!("hipStreamBeginCapture: {}", ffi::hip_err_str(e_beg))));
        }
        let prev = LAUNCH_STREAM.with(|c| {
            let p = c.get();
            c.set(stream);
            p
        });
        let body_res = {
            let _guard = LaunchStreamGuard(prev);
            f()
        };
        let mut graph: ffi::hipGraph_t = std::ptr::null_mut();
        let e_end = unsafe { ffi::hipStreamEndCapture(stream, &mut graph) };
        if let Err(err) = body_res {
            unsafe {
                if !graph.is_null() { ffi::hipGraphDestroy(graph); }
                ffi::hipStreamDestroy(stream);
            }
            return Err(err);
        }
        if e_end != 0 {
            unsafe { ffi::hipStreamDestroy(stream); }
            return Err(BackendError::Runtime(format!("hipStreamEndCapture: {}", ffi::hip_err_str(e_end))));
        }
        let mut exec: ffi::hipGraphExec_t = std::ptr::null_mut();
        let e_inst = unsafe { ffi::hipGraphInstantiate(&mut exec, graph, std::ptr::null_mut(), std::ptr::null_mut(), 0) };
        if e_inst != 0 {
            unsafe {
                ffi::hipGraphDestroy(graph);
                ffi::hipStreamDestroy(stream);
            }
            return Err(BackendError::Runtime(format!("hipGraphInstantiate: {}", ffi::hip_err_str(e_inst))));
        }
        Ok(Self { stream, graph, exec })
    }

    /// Enqueue a single graph replay on the runner's stream.
    pub fn launch(&self) -> Result<(), BackendError> {
        chk(unsafe { ffi::hipGraphLaunch(self.exec, self.stream) }, "hipGraphLaunch")
    }

    /// Async host-to-device byte copy on the runner's stream.
    pub unsafe fn copy_h2d_bytes_async(&self, dst: *mut c_void, src: &[u8]) -> Result<(), BackendError> {
        let e = unsafe {
            hipMemcpyAsync(dst, src.as_ptr() as *const c_void, src.len(), ffi::HIP_MEMCPY_HOST_TO_DEVICE, self.stream)
        };
        chk(e, "hipMemcpyAsync H2D")
    }

    /// Async host-to-device `f32` slice copy on the runner's stream.
    pub unsafe fn copy_h2d_f32_async(&self, dst: *mut c_void, src: &[f32]) -> Result<(), BackendError> {
        let e = unsafe {
            hipMemcpyAsync(dst, src.as_ptr() as *const c_void, src.len() * 4, ffi::HIP_MEMCPY_HOST_TO_DEVICE, self.stream)
        };
        chk(e, "hipMemcpyAsync H2D f32")
    }

    /// Async device-to-host `f32` slice copy on the runner's stream.
    pub unsafe fn copy_d2h_f32_async(&self, dst: &mut [f32], src: *const c_void) -> Result<(), BackendError> {
        let e = unsafe {
            hipMemcpyAsync(dst.as_mut_ptr() as *mut c_void, src, dst.len() * 4, ffi::HIP_MEMCPY_DEVICE_TO_HOST, self.stream)
        };
        chk(e, "hipMemcpyAsync D2H f32")
    }

    /// Synchronize the runner's stream.
    pub fn sync(&self) -> Result<(), BackendError> {
        chk(unsafe { ffi::hipStreamSynchronize(self.stream) }, "hipStreamSynchronize")
    }
}

impl Drop for HipGraphRunner {
    fn drop(&mut self) {
        unsafe {
            if !self.exec.is_null() { ffi::hipGraphExecDestroy(self.exec); }
            if !self.graph.is_null() { ffi::hipGraphDestroy(self.graph); }
            if !self.stream.is_null() { ffi::hipStreamDestroy(self.stream); }
        }
    }
}

#[cfg(modgrad_quant_co)]
static CODE_OBJECT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/quant_matvec.co"));
#[cfg(not(modgrad_quant_co))]
static CODE_OBJECT: &[u8] = &[];

/// Whether `quant_matvec.co` was compiled into this build.
pub fn kernels_present() -> bool {
    cfg!(modgrad_quant_co)
}

const KERNELS: &[&str] = &[
    "matvec_f32", "matvec_bf16", "matvec_q8_0", "matvec_iq4_nl", "matvec_nvfp4",
    "matvec_iq2_xs", "matvec_iq2_s", "matvec_iq3_xxs", "matvec_iq3_s",
    "matvec_q3_k", "matvec_q4_k", "matvec_q5_k", "matvec_q6_k",
    "matvec_moe_f32", "matvec_moe_bf16", "matvec_moe_q8_0", "matvec_moe_iq4_nl", "matvec_moe_nvfp4",
    "matvec_moe_iq2_xs", "matvec_moe_iq2_s", "matvec_moe_iq3_xxs", "matvec_moe_iq3_s",
    "matvec_moe_q3_k", "matvec_moe_q4_k", "matvec_moe_q5_k", "matvec_moe_q6_k",
    "matvec_t_f32", "matvec_t_bf16", "matvec_t_q8_0", "matvec_t_iq4_nl", "matvec_t_nvfp4",
    "matvec_t_iq2_xs", "matvec_t_iq2_s", "matvec_t_iq3_xxs", "matvec_t_iq3_s",
    "matvec_t_q3_k", "matvec_t_q4_k", "matvec_t_q5_k", "matvec_t_q6_k",
    "situ_act_f32",
    "moe_reduce_f32",
    "rms_norm_batch_f32",
    "loop_blend_f32",
    "router_topk_warp_f32",
    "short_conv_step_f32",
    "attn_res_mix_f32",
    "kv_append_f32",
    "kv_append_dpos_f32",
    "gqa_rel_sink_decode_f32",
    "gqa_rel_sink_decode_dpos_f32",
    "vec_add_f32",
    "vec_axpy_f32",
    "vec_copy_f32",
    "softcap_f32",
];

pub struct QuantKernels {
    funcs: Vec<(&'static str, HipFunction)>,
}

unsafe impl Send for QuantKernels {}
unsafe impl Sync for QuantKernels {}

fn chk(e: ffi::hipError_t, what: &str) -> Result<(), BackendError> {
    if e == 0 {
        Ok(())
    } else {
        Err(BackendError::Runtime(format!("{what}: {}", ffi::hip_err_str(e))))
    }
}

impl QuantKernels {
    pub fn get() -> Result<&'static QuantKernels, BackendError> {
        static K: OnceLock<Result<QuantKernels, String>> = OnceLock::new();
        let r = K.get_or_init(|| {
            if !kernels_present() {
                return Err("quant_matvec.co not built (needs --features rocm + hipcc)".into());
            }
            let mut module: HipModule = std::ptr::null_mut();
            let e = unsafe { hipModuleLoadData(&mut module, CODE_OBJECT.as_ptr() as *const c_void) };
            if e != 0 {
                return Err(format!("hipModuleLoadData(quant_matvec.co): {}", ffi::hip_err_str(e)));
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
            Ok(QuantKernels { funcs })
        });
        r.as_ref().map_err(|e| BackendError::Runtime(e.clone()))
    }

    fn func(&self, name: &str) -> Result<HipFunction, BackendError> {
        self.funcs
            .iter()
            .find(|(n, _)| *n == name)
            .map(|(_, f)| *f)
            .ok_or_else(|| BackendError::Runtime(format!("unknown quant kernel {name}")))
    }
}

pub fn kernel_name_for_dtype(dtype: GgmlType) -> Result<&'static str, BackendError> {
    match dtype {
        GgmlType::F32 => Ok("matvec_f32"),
        GgmlType::BF16 => Ok("matvec_bf16"),
        GgmlType::Q8_0 => Ok("matvec_q8_0"),
        GgmlType::IQ4_NL => Ok("matvec_iq4_nl"),
        GgmlType::NVFP4 => Ok("matvec_nvfp4"),
        GgmlType::IQ2_XS => Ok("matvec_iq2_xs"),
        GgmlType::IQ2_S => Ok("matvec_iq2_s"),
        GgmlType::IQ3_XXS => Ok("matvec_iq3_xxs"),
        GgmlType::IQ3_S => Ok("matvec_iq3_s"),
        GgmlType::Q3_K => Ok("matvec_q3_k"),
        GgmlType::Q4_K => Ok("matvec_q4_k"),
        GgmlType::Q5_K => Ok("matvec_q5_k"),
        GgmlType::Q6_K => Ok("matvec_q6_k"),
        other => Err(BackendError::Runtime(format!("unsupported quant_hip dtype {other:?}"))),
    }
}

pub fn moe_kernel_name_for_dtype(dtype: GgmlType) -> Result<&'static str, BackendError> {
    match dtype {
        GgmlType::F32 => Ok("matvec_moe_f32"),
        GgmlType::BF16 => Ok("matvec_moe_bf16"),
        GgmlType::Q8_0 => Ok("matvec_moe_q8_0"),
        GgmlType::IQ4_NL => Ok("matvec_moe_iq4_nl"),
        GgmlType::NVFP4 => Ok("matvec_moe_nvfp4"),
        GgmlType::IQ2_XS => Ok("matvec_moe_iq2_xs"),
        GgmlType::IQ2_S => Ok("matvec_moe_iq2_s"),
        GgmlType::IQ3_XXS => Ok("matvec_moe_iq3_xxs"),
        GgmlType::IQ3_S => Ok("matvec_moe_iq3_s"),
        GgmlType::Q3_K => Ok("matvec_moe_q3_k"),
        GgmlType::Q4_K => Ok("matvec_moe_q4_k"),
        GgmlType::Q5_K => Ok("matvec_moe_q5_k"),
        GgmlType::Q6_K => Ok("matvec_moe_q6_k"),
        other => Err(BackendError::Runtime(format!("unsupported quant_hip moe dtype {other:?}"))),
    }
}

pub fn transpose_kernel_name_for_dtype(dtype: GgmlType) -> Result<&'static str, BackendError> {
    match dtype {
        GgmlType::F32 => Ok("matvec_t_f32"),
        GgmlType::BF16 => Ok("matvec_t_bf16"),
        GgmlType::Q8_0 => Ok("matvec_t_q8_0"),
        GgmlType::IQ4_NL => Ok("matvec_t_iq4_nl"),
        GgmlType::NVFP4 => Ok("matvec_t_nvfp4"),
        GgmlType::IQ2_XS => Ok("matvec_t_iq2_xs"),
        GgmlType::IQ2_S => Ok("matvec_t_iq2_s"),
        GgmlType::IQ3_XXS => Ok("matvec_t_iq3_xxs"),
        GgmlType::IQ3_S => Ok("matvec_t_iq3_s"),
        GgmlType::Q3_K => Ok("matvec_t_q3_k"),
        GgmlType::Q4_K => Ok("matvec_t_q4_k"),
        GgmlType::Q5_K => Ok("matvec_t_q5_k"),
        GgmlType::Q6_K => Ok("matvec_t_q6_k"),
        other => Err(BackendError::Runtime(format!("unsupported quant_hip transpose dtype {other:?}"))),
    }
}

/// Launch transposed quantized matvec `dx = (accumulate ? dx : 0) + scale * (W^T @ dy)`.
pub unsafe fn launch_matvec_t(
    dtype: GgmlType,
    w_ptr: *const c_void,
    byte_off: u64,
    dy_ptr: *const c_void,
    dx_ptr: *mut c_void,
    n_rows: usize,
    n_cols: usize,
    scale: f32,
    accumulate: bool,
) -> Result<(), BackendError> {
    let k = QuantKernels::get()?;
    let name = transpose_kernel_name_for_dtype(dtype)?;
    let f = k.func(name)?;
    let gy: c_uint = if n_rows >= 512 {
        8
    } else if n_rows >= 128 {
        4
    } else {
        1
    };
    let gx: c_uint = ((n_cols + 255) / 256) as c_uint;
    if gy > 1 && !accumulate {
        let e_z = unsafe { hipMemsetAsync(dx_ptr, 0, n_cols * 4, current_stream()) };
        chk(e_z, "hipMemsetAsync(matvec_t)")?;
    }
    let mut w_arg = w_ptr;
    let mut off_arg = byte_off;
    let mut dy_arg = dy_ptr;
    let mut dx_arg = dx_ptr;
    let mut rows_arg = n_rows as c_int;
    let mut cols_arg = n_cols as c_int;
    let mut scale_arg = scale;
    let mut acc_arg: c_int = if accumulate { 1 } else { 0 };
    let mut params: [*mut c_void; 8] = [
        &mut w_arg as *mut _ as *mut c_void,
        &mut off_arg as *mut _ as *mut c_void,
        &mut dy_arg as *mut _ as *mut c_void,
        &mut dx_arg as *mut _ as *mut c_void,
        &mut rows_arg as *mut _ as *mut c_void,
        &mut cols_arg as *mut _ as *mut c_void,
        &mut scale_arg as *mut _ as *mut c_void,
        &mut acc_arg as *mut _ as *mut c_void,
    ];
    let e = unsafe {
        hipModuleLaunchKernel(f, gx, gy, 1, 256, 1, 1, 0, current_stream(), params.as_mut_ptr(), std::ptr::null_mut())
    };
    chk(e, name)
}

/// Launch quantized matvec `y = (accumulate ? y : 0) + scale * (W @ x)` on the default HIP stream.
pub unsafe fn launch_matvec(
    dtype: GgmlType,
    w_ptr: *const c_void,
    byte_off: u64,
    x_ptr: *const c_void,
    y_ptr: *mut c_void,
    n_rows: usize,
    n_cols: usize,
    scale: f32,
    accumulate: bool,
) -> Result<(), BackendError> {
    let k = QuantKernels::get()?;
    let name = kernel_name_for_dtype(dtype)?;
    let f = k.func(name)?;
    let mut w_arg = w_ptr;
    let mut off_arg = byte_off;
    let mut x_arg = x_ptr;
    let mut y_arg = y_ptr;
    let mut rows_arg = n_rows as c_int;
    let mut cols_arg = n_cols as c_int;
    let mut scale_arg = scale;
    let mut acc_arg: c_int = if accumulate { 1 } else { 0 };
    let mut wpr_arg: c_int = if n_cols >= 512 && n_rows <= 64 {
        8
    } else if n_cols >= 512 && n_rows <= 256 {
        4
    } else {
        1
    };
    let mut use_lds_arg: c_int = if n_cols <= 4096 { 1 } else { 0 };
    let shared_bytes: c_uint = if use_lds_arg != 0 { (n_cols * 4) as c_uint } else { 0 };
    let mut params: [*mut c_void; 10] = [
        &mut w_arg as *mut _ as *mut c_void,
        &mut off_arg as *mut _ as *mut c_void,
        &mut x_arg as *mut _ as *mut c_void,
        &mut y_arg as *mut _ as *mut c_void,
        &mut rows_arg as *mut _ as *mut c_void,
        &mut cols_arg as *mut _ as *mut c_void,
        &mut scale_arg as *mut _ as *mut c_void,
        &mut acc_arg as *mut _ as *mut c_void,
        &mut wpr_arg as *mut _ as *mut c_void,
        &mut use_lds_arg as *mut _ as *mut c_void,
    ];
    let rpb = 8 / (wpr_arg as usize);
    let grid = ((n_rows + rpb - 1) / rpb) as c_uint;
    let e = unsafe {
        hipModuleLaunchKernel(f, grid, 1, 1, 256, 1, 1, shared_bytes, current_stream(), params.as_mut_ptr(), std::ptr::null_mut())
    };
    chk(e, name)
}

/// Launch parallel batched MoE matvec across `top_k` active experts (`grid.y = top_k`).
/// Writes `y[k, :] = exp_scales[k] * (W[exp_ids[k]] @ x[k * x_stride_elems..])`.
pub unsafe fn launch_matvec_moe(
    dtype: GgmlType,
    w_ptr: *const c_void,
    exp_stride: u64,
    exp_ids_ptr: *const c_void,
    exp_scales_ptr: *const c_void,
    x_ptr: *const c_void,
    x_stride_elems: usize,
    y_ptr: *mut c_void,
    top_k: usize,
    n_rows: usize,
    n_cols: usize,
) -> Result<(), BackendError> {
    let k = QuantKernels::get()?;
    let name = moe_kernel_name_for_dtype(dtype)?;
    let f = k.func(name)?;
    let mut w_arg = w_ptr;
    let mut stride_arg = exp_stride;
    let mut ids_arg = exp_ids_ptr;
    let mut sc_arg = exp_scales_ptr;
    let mut x_arg = x_ptr;
    let mut xs_arg = x_stride_elems as c_int;
    let mut y_arg = y_ptr;
    let mut rows_arg = n_rows as c_int;
    let mut cols_arg = n_cols as c_int;
    let mut use_lds_arg: c_int = if n_cols <= 4096 { 1 } else { 0 };
    let shared_bytes: c_uint = if use_lds_arg != 0 { (n_cols * 4) as c_uint } else { 0 };
    let mut params: [*mut c_void; 10] = [
        &mut w_arg as *mut _ as *mut c_void,
        &mut stride_arg as *mut _ as *mut c_void,
        &mut ids_arg as *mut _ as *mut c_void,
        &mut sc_arg as *mut _ as *mut c_void,
        &mut x_arg as *mut _ as *mut c_void,
        &mut xs_arg as *mut _ as *mut c_void,
        &mut y_arg as *mut _ as *mut c_void,
        &mut rows_arg as *mut _ as *mut c_void,
        &mut cols_arg as *mut _ as *mut c_void,
        &mut use_lds_arg as *mut _ as *mut c_void,
    ];
    let gx = ((n_rows + 7) / 8) as c_uint;
    let gy = top_k as c_uint;
    let e = unsafe {
        hipModuleLaunchKernel(f, gx, gy, 1, 256, 1, 1, shared_bytes, current_stream(), params.as_mut_ptr(), std::ptr::null_mut())
    };
    chk(e, name)
}

/// Sum `parts[0..top_k, d]` into `out[d]`.
pub unsafe fn launch_moe_reduce(
    parts_ptr: *const c_void,
    out_ptr: *mut c_void,
    top_k: usize,
    d: usize,
) -> Result<(), BackendError> {
    let k = QuantKernels::get()?;
    let f = k.func("moe_reduce_f32")?;
    let mut p_arg = parts_ptr;
    let mut o_arg = out_ptr;
    let mut tk_arg = top_k as c_int;
    let mut d_arg = d as c_int;
    let mut params: [*mut c_void; 4] = [
        &mut p_arg as *mut _ as *mut c_void,
        &mut o_arg as *mut _ as *mut c_void,
        &mut tk_arg as *mut _ as *mut c_void,
        &mut d_arg as *mut _ as *mut c_void,
    ];
    let grid = ((d + 255) / 256) as c_uint;
    let e = unsafe {
        hipModuleLaunchKernel(f, grid, 1, 1, 256, 1, 1, 0, current_stream(), params.as_mut_ptr(), std::ptr::null_mut())
    };
    chk(e, "moe_reduce_f32")
}

/// Normalize `n_vecs` vectors of length `d` in place or into `out`, with optional weight `w_ptr` (null for unweighted).
pub unsafe fn launch_rms_norm_batch(
    x_ptr: *const c_void,
    w_ptr: *const c_void,
    out_ptr: *mut c_void,
    n_vecs: usize,
    d: usize,
    eps: f32,
) -> Result<(), BackendError> {
    let k = QuantKernels::get()?;
    let f = k.func("rms_norm_batch_f32")?;
    let mut x_arg = x_ptr;
    let mut w_arg = w_ptr;
    let mut o_arg = out_ptr;
    let mut nv_arg = n_vecs as c_int;
    let mut d_arg = d as c_int;
    let mut eps_arg = eps;
    let mut params: [*mut c_void; 6] = [
        &mut x_arg as *mut _ as *mut c_void,
        &mut w_arg as *mut _ as *mut c_void,
        &mut o_arg as *mut _ as *mut c_void,
        &mut nv_arg as *mut _ as *mut c_void,
        &mut d_arg as *mut _ as *mut c_void,
        &mut eps_arg as *mut _ as *mut c_void,
    ];
    let e = unsafe {
        hipModuleLaunchKernel(f, n_vecs as c_uint, 1, 1, 256, 1, 1, 0, current_stream(), params.as_mut_ptr(), std::ptr::null_mut())
    };
    chk(e, "rms_norm_batch_f32")
}

/// Compute `out[i] = (1 - tanh(f_proj[i])) * cur[i] + tanh(g_proj[i]) * msg[i]`.
pub unsafe fn launch_loop_blend(
    cur_ptr: *const c_void,
    msg_ptr: *const c_void,
    g_proj_ptr: *const c_void,
    f_proj_ptr: *const c_void,
    out_ptr: *mut c_void,
    d: usize,
) -> Result<(), BackendError> {
    let k = QuantKernels::get()?;
    let f = k.func("loop_blend_f32")?;
    let mut c_arg = cur_ptr;
    let mut m_arg = msg_ptr;
    let mut g_arg = g_proj_ptr;
    let mut fg_arg = f_proj_ptr;
    let mut o_arg = out_ptr;
    let mut d_arg = d as c_int;
    let mut params: [*mut c_void; 6] = [
        &mut c_arg as *mut _ as *mut c_void,
        &mut m_arg as *mut _ as *mut c_void,
        &mut g_arg as *mut _ as *mut c_void,
        &mut fg_arg as *mut _ as *mut c_void,
        &mut o_arg as *mut _ as *mut c_void,
        &mut d_arg as *mut _ as *mut c_void,
    ];
    let grid = ((d + 255) / 256) as c_uint;
    let e = unsafe {
        hipModuleLaunchKernel(f, grid, 1, 1, 256, 1, 1, 0, current_stream(), params.as_mut_ptr(), std::ptr::null_mut())
    };
    chk(e, "loop_blend_f32")
}

/// Launch Inkling-2 soft-capped SiTU activation: `gu [n_exp, 2*inter]` → `h [n_exp, inter]`.
pub unsafe fn launch_situ_act(
    gu_ptr: *const c_void,
    h_ptr: *mut c_void,
    n_exp: usize,
    inter: usize,
    gate_cap: f32,
    up_cap: f32,
) -> Result<(), BackendError> {
    let k = QuantKernels::get()?;
    let f = k.func("situ_act_f32")?;
    let mut gu_arg = gu_ptr;
    let mut h_arg = h_ptr;
    let mut n_exp_arg = n_exp as c_int;
    let mut inter_arg = inter as c_int;
    let mut gcap_arg = gate_cap;
    let mut ucap_arg = up_cap;
    let mut params: [*mut c_void; 6] = [
        &mut gu_arg as *mut _ as *mut c_void,
        &mut h_arg as *mut _ as *mut c_void,
        &mut n_exp_arg as *mut _ as *mut c_void,
        &mut inter_arg as *mut _ as *mut c_void,
        &mut gcap_arg as *mut _ as *mut c_void,
        &mut ucap_arg as *mut _ as *mut c_void,
    ];
    let total = n_exp * inter;
    let grid = ((total + 255) / 256) as c_uint;
    let e = unsafe {
        hipModuleLaunchKernel(f, grid, 1, 1, 256, 1, 1, 0, current_stream(), params.as_mut_ptr(), std::ptr::null_mut())
    };
    chk(e, "situ_act_f32")
}

/// 1-warp parallel top-k MoE router (`n_exp <= 256`, `top_k <= 16`).
pub unsafe fn launch_router_topk_warp(
    raw_ptr: *const c_void,
    bias_ptr: *const c_void,
    gu_scale_ptr: *const c_void,
    dn_scale_ptr: *const c_void,
    out_ids_ptr: *mut c_void,
    out_sc_gu_ptr: *mut c_void,
    out_sc_dn_ptr: *mut c_void,
    n_exp: usize,
    top_k: usize,
    route_scale: f32,
) -> Result<(), BackendError> {
    let k = QuantKernels::get()?;
    let f = k.func("router_topk_warp_f32")?;
    let mut r_arg = raw_ptr;
    let mut b_arg = bias_ptr;
    let mut gu_arg = gu_scale_ptr;
    let mut dn_arg = dn_scale_ptr;
    let mut ids_arg = out_ids_ptr;
    let mut sc_gu_arg = out_sc_gu_ptr;
    let mut sc_dn_arg = out_sc_dn_ptr;
    let mut ne_arg = n_exp as c_int;
    let mut tk_arg = top_k as c_int;
    let mut rs_arg = route_scale;
    let mut params: [*mut c_void; 10] = [
        &mut r_arg as *mut _ as *mut c_void,
        &mut b_arg as *mut _ as *mut c_void,
        &mut gu_arg as *mut _ as *mut c_void,
        &mut dn_arg as *mut _ as *mut c_void,
        &mut ids_arg as *mut _ as *mut c_void,
        &mut sc_gu_arg as *mut _ as *mut c_void,
        &mut sc_dn_arg as *mut _ as *mut c_void,
        &mut ne_arg as *mut _ as *mut c_void,
        &mut tk_arg as *mut _ as *mut c_void,
        &mut rs_arg as *mut _ as *mut c_void,
    ];
    let e = unsafe {
        hipModuleLaunchKernel(f, 1, 1, 1, 32, 1, 1, 0, current_stream(), params.as_mut_ptr(), std::ptr::null_mut())
    };
    chk(e, "router_topk_warp_f32")
}

/// Single-token causal depthwise short convolution; updates `hist_ptr [k_conv-1, ch]` in place.
pub unsafe fn launch_short_conv_step(
    cur_ptr: *const c_void,
    static_w_ptr: *const c_void,
    dyn_taps_ptr: *const c_void,
    hist_ptr: *mut c_void,
    out_ptr: *mut c_void,
    ch: usize,
    k_conv: usize,
    n_heads: usize,
) -> Result<(), BackendError> {
    let k = QuantKernels::get()?;
    let f = k.func("short_conv_step_f32")?;
    let mut c_arg = cur_ptr;
    let mut sw_arg = static_w_ptr;
    let mut dt_arg = dyn_taps_ptr;
    let mut h_arg = hist_ptr;
    let mut o_arg = out_ptr;
    let mut ch_arg = ch as c_int;
    let mut kc_arg = k_conv as c_int;
    let mut nh_arg = n_heads as c_int;
    let mut params: [*mut c_void; 8] = [
        &mut c_arg as *mut _ as *mut c_void,
        &mut sw_arg as *mut _ as *mut c_void,
        &mut dt_arg as *mut _ as *mut c_void,
        &mut h_arg as *mut _ as *mut c_void,
        &mut o_arg as *mut _ as *mut c_void,
        &mut ch_arg as *mut _ as *mut c_void,
        &mut kc_arg as *mut _ as *mut c_void,
        &mut nh_arg as *mut _ as *mut c_void,
    ];
    let grid = ((ch + 255) / 256) as c_uint;
    let e = unsafe {
        hipModuleLaunchKernel(f, grid, 1, 1, 256, 1, 1, 0, current_stream(), params.as_mut_ptr(), std::ptr::null_mut())
    };
    chk(e, "short_conv_step_f32")
}

/// Attention Residuals depth mixer (`n_queries <= 4`, `n_blocks + 1 <= 64`).
pub unsafe fn launch_attn_res_mix(
    blocks_ptr: *const c_void,
    n_blocks: usize,
    cur_ptr: *const c_void,
    queries_ptr: *const c_void,
    out_ptr: *mut c_void,
    n_queries: usize,
    d: usize,
    eps: f32,
) -> Result<(), BackendError> {
    let k = QuantKernels::get()?;
    let f = k.func("attn_res_mix_f32")?;
    let mut b_arg = blocks_ptr;
    let mut nb_arg = n_blocks as c_int;
    let mut c_arg = cur_ptr;
    let mut q_arg = queries_ptr;
    let mut o_arg = out_ptr;
    let mut nq_arg = n_queries as c_int;
    let mut d_arg = d as c_int;
    let mut eps_arg = eps;
    let mut params: [*mut c_void; 8] = [
        &mut b_arg as *mut _ as *mut c_void,
        &mut nb_arg as *mut _ as *mut c_void,
        &mut c_arg as *mut _ as *mut c_void,
        &mut q_arg as *mut _ as *mut c_void,
        &mut o_arg as *mut _ as *mut c_void,
        &mut nq_arg as *mut _ as *mut c_void,
        &mut d_arg as *mut _ as *mut c_void,
        &mut eps_arg as *mut _ as *mut c_void,
    ];
    let e = unsafe {
        hipModuleLaunchKernel(f, 1, 1, 1, 256, 1, 1, 0, current_stream(), params.as_mut_ptr(), std::ptr::null_mut())
    };
    chk(e, "attn_res_mix_f32")
}

/// Append L2-clipped K and unweighted RMSNormed V into device KV cache at `write_slot`.
pub unsafe fn launch_kv_append(
    k_raw_ptr: *const c_void,
    v_raw_ptr: *const c_void,
    k_cache_ptr: *mut c_void,
    v_cache_ptr: *mut c_void,
    write_slot: usize,
    n_kv_heads: usize,
    head_dim: usize,
    qk_l2_clip: f32,
    eps: f32,
) -> Result<(), BackendError> {
    let k = QuantKernels::get()?;
    let f = k.func("kv_append_f32")?;
    let mut kr_arg = k_raw_ptr;
    let mut vr_arg = v_raw_ptr;
    let mut kc_arg = k_cache_ptr;
    let mut vc_arg = v_cache_ptr;
    let mut ws_arg = write_slot as c_int;
    let mut kvd_arg = (n_kv_heads * head_dim) as c_int;
    let mut hd_arg = head_dim as c_int;
    let mut cl_arg = qk_l2_clip;
    let mut eps_arg = eps;
    let mut params: [*mut c_void; 9] = [
        &mut kr_arg as *mut _ as *mut c_void,
        &mut vr_arg as *mut _ as *mut c_void,
        &mut kc_arg as *mut _ as *mut c_void,
        &mut vc_arg as *mut _ as *mut c_void,
        &mut ws_arg as *mut _ as *mut c_void,
        &mut kvd_arg as *mut _ as *mut c_void,
        &mut hd_arg as *mut _ as *mut c_void,
        &mut cl_arg as *mut _ as *mut c_void,
        &mut eps_arg as *mut _ as *mut c_void,
    ];
    let e = unsafe {
        hipModuleLaunchKernel(f, n_kv_heads as c_uint, 1, 1, head_dim as c_uint, 1, 1, 0, current_stream(), params.as_mut_ptr(), std::ptr::null_mut())
    };
    chk(e, "kv_append_f32")
}

/// Graph-capturable `kv_append` reading `pos` from device pointer `d_pos`.
pub unsafe fn launch_kv_append_dpos(
    k_raw_ptr: *const c_void,
    v_raw_ptr: *const c_void,
    k_cache_ptr: *mut c_void,
    v_cache_ptr: *mut c_void,
    d_pos_ptr: *const c_void,
    cache_cap: usize,
    n_kv_heads: usize,
    head_dim: usize,
    qk_l2_clip: f32,
    eps: f32,
) -> Result<(), BackendError> {
    let k = QuantKernels::get()?;
    let f = k.func("kv_append_dpos_f32")?;
    let mut kr_arg = k_raw_ptr;
    let mut vr_arg = v_raw_ptr;
    let mut kc_arg = k_cache_ptr;
    let mut vc_arg = v_cache_ptr;
    let mut dp_arg = d_pos_ptr;
    let mut cap_arg = cache_cap as c_int;
    let mut kvd_arg = (n_kv_heads * head_dim) as c_int;
    let mut hd_arg = head_dim as c_int;
    let mut cl_arg = qk_l2_clip;
    let mut eps_arg = eps;
    let mut params: [*mut c_void; 10] = [
        &mut kr_arg as *mut _ as *mut c_void,
        &mut vr_arg as *mut _ as *mut c_void,
        &mut kc_arg as *mut _ as *mut c_void,
        &mut vc_arg as *mut _ as *mut c_void,
        &mut dp_arg as *mut _ as *mut c_void,
        &mut cap_arg as *mut _ as *mut c_void,
        &mut kvd_arg as *mut _ as *mut c_void,
        &mut hd_arg as *mut _ as *mut c_void,
        &mut cl_arg as *mut _ as *mut c_void,
        &mut eps_arg as *mut _ as *mut c_void,
    ];
    let e = unsafe {
        hipModuleLaunchKernel(f, n_kv_heads as c_uint, 1, 1, head_dim as c_uint, 1, 1, 0, current_stream(), params.as_mut_ptr(), std::ptr::null_mut())
    };
    chk(e, "kv_append_dpos_f32")
}

/// Graph-capturable `gqa_rel_sink_decode` reading `pos` from device pointer `d_pos`.
pub unsafe fn launch_gqa_rel_sink_decode_dpos(
    q_raw_ptr: *const c_void,
    q_clip_ptr: *const c_void,
    r_raw_ptr: *const c_void,
    rel_clip_ptr: *const c_void,
    rel_bias_ptr: *const c_void,
    sinks_ptr: *const c_void,
    gate_ptr: *const c_void,
    k_cache_ptr: *const c_void,
    v_cache_ptr: *const c_void,
    out_ptr: *mut c_void,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    d_rel: usize,
    rel_rows: usize,
    d_pos_ptr: *const c_void,
    is_swa: bool,
    swa_window: usize,
    cache_cap: usize,
    log_scale_floor: usize,
    log_scale_alpha: f32,
    qk_l2_clip: f32,
    rel_l2_clip: f32,
) -> Result<(), BackendError> {
    let k = QuantKernels::get()?;
    let f = k.func("gqa_rel_sink_decode_dpos_f32")?;
    let mut qr_arg = q_raw_ptr;
    let mut qc_arg = q_clip_ptr;
    let mut rr_arg = r_raw_ptr;
    let mut rc_arg = rel_clip_ptr;
    let mut rb_arg = rel_bias_ptr;
    let mut sk_arg = sinks_ptr;
    let mut gt_arg = gate_ptr;
    let mut kc_arg = k_cache_ptr;
    let mut vc_arg = v_cache_ptr;
    let mut o_arg = out_ptr;
    let mut nh_arg = n_heads as c_int;
    let mut nk_arg = n_kv_heads as c_int;
    let mut hd_arg = head_dim as c_int;
    let mut dr_arg = d_rel as c_int;
    let mut rrows_arg = rel_rows as c_int;
    let mut dp_arg = d_pos_ptr;
    let mut swa_arg: c_int = if is_swa { 1 } else { 0 };
    let mut win_arg = swa_window as c_int;
    let mut cap_arg = cache_cap as c_int;
    let mut lsf_arg = log_scale_floor as c_int;
    let mut lsa_arg = log_scale_alpha;
    let mut qcl_arg = qk_l2_clip;
    let mut rcl_arg = rel_l2_clip;
    let mut params: [*mut c_void; 23] = [
        &mut qr_arg as *mut _ as *mut c_void,
        &mut qc_arg as *mut _ as *mut c_void,
        &mut rr_arg as *mut _ as *mut c_void,
        &mut rc_arg as *mut _ as *mut c_void,
        &mut rb_arg as *mut _ as *mut c_void,
        &mut sk_arg as *mut _ as *mut c_void,
        &mut gt_arg as *mut _ as *mut c_void,
        &mut kc_arg as *mut _ as *mut c_void,
        &mut vc_arg as *mut _ as *mut c_void,
        &mut o_arg as *mut _ as *mut c_void,
        &mut nh_arg as *mut _ as *mut c_void,
        &mut nk_arg as *mut _ as *mut c_void,
        &mut hd_arg as *mut _ as *mut c_void,
        &mut dr_arg as *mut _ as *mut c_void,
        &mut rrows_arg as *mut _ as *mut c_void,
        &mut dp_arg as *mut _ as *mut c_void,
        &mut swa_arg as *mut _ as *mut c_void,
        &mut win_arg as *mut _ as *mut c_void,
        &mut cap_arg as *mut _ as *mut c_void,
        &mut lsf_arg as *mut _ as *mut c_void,
        &mut lsa_arg as *mut _ as *mut c_void,
        &mut qcl_arg as *mut _ as *mut c_void,
        &mut rcl_arg as *mut _ as *mut c_void,
    ];
    let e = unsafe {
        hipModuleLaunchKernel(f, n_heads as c_uint, 1, 1, head_dim as c_uint, 1, 1, 0, current_stream(), params.as_mut_ptr(), std::ptr::null_mut())
    };
    chk(e, "gqa_rel_sink_decode_dpos_f32")
}

/// Single-token GQA decode with L2-clipped Q/R, learned relative bias, sink logit, and sigmoid gate.
pub unsafe fn launch_gqa_rel_sink_decode(
    q_raw_ptr: *const c_void,
    q_clip_ptr: *const c_void,
    r_raw_ptr: *const c_void,
    rel_clip_ptr: *const c_void,
    rel_bias_ptr: *const c_void,
    sinks_ptr: *const c_void,
    gate_ptr: *const c_void,
    k_cache_ptr: *const c_void,
    v_cache_ptr: *const c_void,
    out_ptr: *mut c_void,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    d_rel: usize,
    rel_rows: usize,
    t_start: usize,
    t_end: usize,
    cache_cap: usize,
    qk_l2_clip: f32,
    rel_l2_clip: f32,
    tau: f32,
) -> Result<(), BackendError> {
    let k = QuantKernels::get()?;
    let f = k.func("gqa_rel_sink_decode_f32")?;
    let mut qr_arg = q_raw_ptr;
    let mut qc_arg = q_clip_ptr;
    let mut rr_arg = r_raw_ptr;
    let mut rc_arg = rel_clip_ptr;
    let mut rb_arg = rel_bias_ptr;
    let mut sk_arg = sinks_ptr;
    let mut gt_arg = gate_ptr;
    let mut kc_arg = k_cache_ptr;
    let mut vc_arg = v_cache_ptr;
    let mut o_arg = out_ptr;
    let mut nh_arg = n_heads as c_int;
    let mut nk_arg = n_kv_heads as c_int;
    let mut hd_arg = head_dim as c_int;
    let mut dr_arg = d_rel as c_int;
    let mut rrows_arg = rel_rows as c_int;
    let mut ts_arg = t_start as c_int;
    let mut te_arg = t_end as c_int;
    let mut cap_arg = cache_cap as c_int;
    let mut qcl_arg = qk_l2_clip;
    let mut rcl_arg = rel_l2_clip;
    let mut tau_arg = tau;
    let mut params: [*mut c_void; 21] = [
        &mut qr_arg as *mut _ as *mut c_void,
        &mut qc_arg as *mut _ as *mut c_void,
        &mut rr_arg as *mut _ as *mut c_void,
        &mut rc_arg as *mut _ as *mut c_void,
        &mut rb_arg as *mut _ as *mut c_void,
        &mut sk_arg as *mut _ as *mut c_void,
        &mut gt_arg as *mut _ as *mut c_void,
        &mut kc_arg as *mut _ as *mut c_void,
        &mut vc_arg as *mut _ as *mut c_void,
        &mut o_arg as *mut _ as *mut c_void,
        &mut nh_arg as *mut _ as *mut c_void,
        &mut nk_arg as *mut _ as *mut c_void,
        &mut hd_arg as *mut _ as *mut c_void,
        &mut dr_arg as *mut _ as *mut c_void,
        &mut rrows_arg as *mut _ as *mut c_void,
        &mut ts_arg as *mut _ as *mut c_void,
        &mut te_arg as *mut _ as *mut c_void,
        &mut cap_arg as *mut _ as *mut c_void,
        &mut qcl_arg as *mut _ as *mut c_void,
        &mut rcl_arg as *mut _ as *mut c_void,
        &mut tau_arg as *mut _ as *mut c_void,
    ];
    let e = unsafe {
        hipModuleLaunchKernel(f, n_heads as c_uint, 1, 1, head_dim as c_uint, 1, 1, 0, current_stream(), params.as_mut_ptr(), std::ptr::null_mut())
    };
    chk(e, "gqa_rel_sink_decode_f32")
}

/// Elementwise `out[i] = a[i] + b[i]`.
pub unsafe fn launch_vec_add(
    a_ptr: *const c_void,
    b_ptr: *const c_void,
    out_ptr: *mut c_void,
    n: usize,
) -> Result<(), BackendError> {
    let k = QuantKernels::get()?;
    let f = k.func("vec_add_f32")?;
    let mut a_arg = a_ptr;
    let mut b_arg = b_ptr;
    let mut o_arg = out_ptr;
    let mut n_arg = n as c_int;
    let mut params: [*mut c_void; 4] = [
        &mut a_arg as *mut _ as *mut c_void,
        &mut b_arg as *mut _ as *mut c_void,
        &mut o_arg as *mut _ as *mut c_void,
        &mut n_arg as *mut _ as *mut c_void,
    ];
    let grid = ((n + 255) / 256) as c_uint;
    let e = unsafe {
        hipModuleLaunchKernel(f, grid, 1, 1, 256, 1, 1, 0, current_stream(), params.as_mut_ptr(), std::ptr::null_mut())
    };
    chk(e, "vec_add_f32")
}

/// Elementwise `y[i] += alpha * x[i]`.
pub unsafe fn launch_vec_axpy(
    y_ptr: *mut c_void,
    x_ptr: *const c_void,
    alpha: f32,
    n: usize,
) -> Result<(), BackendError> {
    let k = QuantKernels::get()?;
    let f = k.func("vec_axpy_f32")?;
    let mut y_arg = y_ptr;
    let mut x_arg = x_ptr;
    let mut a_arg = alpha;
    let mut n_arg = n as c_int;
    let mut params: [*mut c_void; 4] = [
        &mut y_arg as *mut _ as *mut c_void,
        &mut x_arg as *mut _ as *mut c_void,
        &mut a_arg as *mut _ as *mut c_void,
        &mut n_arg as *mut _ as *mut c_void,
    ];
    let grid = ((n + 255) / 256) as c_uint;
    let e = unsafe {
        hipModuleLaunchKernel(f, grid, 1, 1, 256, 1, 1, 0, current_stream(), params.as_mut_ptr(), std::ptr::null_mut())
    };
    chk(e, "vec_axpy_f32")
}

/// Device-to-device copy of `n` f32 elements on the default stream.
pub unsafe fn launch_vec_copy(
    src_ptr: *const c_void,
    dst_ptr: *mut c_void,
    n: usize,
) -> Result<(), BackendError> {
    let k = QuantKernels::get()?;
    let f = k.func("vec_copy_f32")?;
    let mut s_arg = src_ptr;
    let mut d_arg = dst_ptr;
    let mut n_arg = n as c_int;
    let mut params: [*mut c_void; 3] = [
        &mut s_arg as *mut _ as *mut c_void,
        &mut d_arg as *mut _ as *mut c_void,
        &mut n_arg as *mut _ as *mut c_void,
    ];
    let grid = ((n + 255) / 256) as c_uint;
    let e = unsafe {
        hipModuleLaunchKernel(f, grid, 1, 1, 256, 1, 1, 0, current_stream(), params.as_mut_ptr(), std::ptr::null_mut())
    };
    chk(e, "vec_copy_f32")
}

/// In-place `x[i] = cap * tanh(x[i] / cap)`.
pub unsafe fn launch_softcap(
    x_ptr: *mut c_void,
    cap: f32,
    n: usize,
) -> Result<(), BackendError> {
    let k = QuantKernels::get()?;
    let f = k.func("softcap_f32")?;
    let mut x_arg = x_ptr;
    let mut c_arg = cap;
    let mut n_arg = n as c_int;
    let mut params: [*mut c_void; 3] = [
        &mut x_arg as *mut _ as *mut c_void,
        &mut c_arg as *mut _ as *mut c_void,
        &mut n_arg as *mut _ as *mut c_void,
    ];
    let grid = ((n + 255) / 256) as c_uint;
    let e = unsafe {
        hipModuleLaunchKernel(f, grid, 1, 1, 256, 1, 1, 0, current_stream(), params.as_mut_ptr(), std::ptr::null_mut())
    };
    chk(e, "softcap_f32")
}

/// Zero `bytes` of device memory on the default HIP stream.
pub unsafe fn memset_zero(ptr: *mut c_void, bytes: usize) -> Result<(), BackendError> {
    let e = unsafe { hipMemset(ptr, 0, bytes) };
    chk(e, "hipMemset")
}

/// Synchronize the default HIP stream.
pub fn stream_sync() -> Result<(), BackendError> {
    let e = unsafe { ffi::hipDeviceSynchronize() };
    chk(e, "hipDeviceSynchronize")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::rocm::HipBuffer;
    use crate::kfd::gguf::{dequantize_row_into, f32_to_f16};

    fn rng_bytes(len: usize, seed: u64) -> Vec<u8> {
        let mut s = seed;
        let mut out = vec![0u8; len];
        for b in &mut out {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *b = (s >> 33) as u8;
        }
        out
    }

    fn make_valid_tensor(dt: GgmlType, n_rows: usize, n_cols: usize, seed: u64) -> Vec<u8> {
        let (bb, be) = dt.block_size();
        let n_blocks = n_rows * (n_cols / be);
        let mut buf = rng_bytes(n_blocks * bb, seed);
        let f16_small = f32_to_f16(0.0625).to_le_bytes();
        let f16_min = f32_to_f16(0.03125).to_le_bytes();
        match dt {
            GgmlType::F32 => {
                for i in 0..(n_rows * n_cols) {
                    let v = (((i as f32 + seed as f32) * 0.13).sin()) * 0.5;
                    buf[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
            GgmlType::BF16 => {
                for i in 0..(n_rows * n_cols) {
                    let v = (((i as f32 + seed as f32) * 0.17).cos()) * 0.5;
                    let hi = (v.to_bits() >> 16) as u16;
                    buf[i * 2..i * 2 + 2].copy_from_slice(&hi.to_le_bytes());
                }
            }
            GgmlType::Q8_0 | GgmlType::IQ4_NL | GgmlType::IQ2_XS | GgmlType::IQ2_S | GgmlType::IQ3_XXS | GgmlType::IQ3_S => {
                for blk in 0..n_blocks {
                    buf[blk * bb..blk * bb + 2].copy_from_slice(&f16_small);
                }
            }
            GgmlType::Q3_K => {
                for blk in 0..n_blocks {
                    buf[blk * bb + 108..blk * bb + 110].copy_from_slice(&f16_small);
                }
            }
            GgmlType::Q4_K | GgmlType::Q5_K => {
                for blk in 0..n_blocks {
                    buf[blk * bb..blk * bb + 2].copy_from_slice(&f16_small);
                    buf[blk * bb + 2..blk * bb + 4].copy_from_slice(&f16_min);
                }
            }
            GgmlType::Q6_K => {
                for blk in 0..n_blocks {
                    buf[blk * bb + 208..blk * bb + 210].copy_from_slice(&f16_small);
                }
            }
            GgmlType::NVFP4 => {
                for blk in 0..n_blocks {
                    for s in 0..4 {
                        buf[blk * bb + s] = 0x38 + ((blk + s) % 8) as u8;
                    }
                }
            }
            _ => {}
        }
        buf
    }

    #[test]
    fn quant_hip_matches_cpu_all_13_dtypes() {
        let dtypes = [
            GgmlType::F32, GgmlType::BF16, GgmlType::Q8_0, GgmlType::IQ4_NL, GgmlType::NVFP4,
            GgmlType::IQ2_XS, GgmlType::IQ2_S, GgmlType::IQ3_XXS, GgmlType::IQ3_S,
            GgmlType::Q3_K, GgmlType::Q4_K, GgmlType::Q5_K, GgmlType::Q6_K,
        ];
        // Cover all split-K branches (wpr=8, wpr=4, wpr=1) and non-multiple-of-4 NVFP4/Q8_0 block counts (1152/64=18).
        for &(n_rows, n_cols) in &[(16usize, 512usize), (128usize, 1024usize), (264usize, 768usize), (128usize, 1152usize)] {
            let scale = 0.37f32;
            let x: Vec<f32> = (0..n_cols).map(|i| ((i as f32) * 0.113).sin() * 0.8 + ((i as f32) * 0.031).cos() * 0.3).collect();
            let d_x = HipBuffer::new(n_cols * 4).unwrap();
            d_x.copy_from_host(&x).unwrap();
            let d_y = HipBuffer::new(n_rows * 4).unwrap();
            let mut scratch = vec![0.0f32; n_cols];
            let mut gpu_y = vec![0.0f32; n_rows];

            for (di, &dt) in dtypes.iter().enumerate() {
                let (bb, be) = dt.block_size();
                if n_cols % be != 0 {
                    continue;
                }
                let row_bytes = (n_cols / be) * bb;
                let raw = make_valid_tensor(dt, n_rows, n_cols, 100 + di as u64 * 17 + n_rows as u64);
                let d_w = HipBuffer::new(raw.len()).unwrap();
                d_w.copy_from_host_bytes(&raw).unwrap();
                unsafe {
                    launch_matvec(dt, d_w.device_ptr(), 0, d_x.device_ptr(), d_y.device_ptr(), n_rows, n_cols, scale, false).unwrap();
                }
                stream_sync().unwrap();
                d_y.copy_to_host(&mut gpu_y).unwrap();
                let mut max_err = 0.0f32;
                for r in 0..n_rows {
                    dequantize_row_into(dt, &raw[r * row_bytes..(r + 1) * row_bytes], &mut scratch);
                    let ref_dot: f32 = scratch.iter().zip(&x).map(|(a, b)| a * b).sum::<f32>() * scale;
                    let diff = (gpu_y[r] - ref_dot).abs();
                    let tol = 1e-3 * (1.0 + ref_dot.abs());
                    assert!(diff < tol, "{dt:?} ({n_rows}x{n_cols}) row={r}: gpu={} cpu={ref_dot} diff={diff}", gpu_y[r]);
                    max_err = max_err.max(diff);
                }
                if n_rows == 16 {
                    println!("  PASS {dt:?}: max_abs_diff={max_err:.3e}");
                }
            }
            println!("  PASS shape {n_rows}x{n_cols} all 13 dtypes");
        }
    }

    #[test]
    fn quant_hip_batched_moe_and_loop_ops_match_cpu() {
        let dt = GgmlType::NVFP4;
        let n_exp = 16usize;
        let top_k = 8usize;
        let n_rows = 12usize;
        let n_cols = 256usize;
        let (bb, be) = dt.block_size();
        let row_bytes = (n_cols / be) * bb;
        let exp_stride = n_rows * row_bytes;
        let raw = make_valid_tensor(dt, n_exp * n_rows, n_cols, 777);
        let d_w = HipBuffer::new(raw.len()).unwrap();
        d_w.copy_from_host_bytes(&raw).unwrap();

        let exp_ids: [i32; 8] = [15, 2, 9, 0, 11, 5, 7, 13];
        let exp_scales: [f32; 8] = [0.4, 0.25, 0.8, 0.15, 0.6, 0.35, 0.5, 0.9];
        let id_bytes: Vec<u8> = exp_ids.iter().flat_map(|i| i.to_le_bytes()).collect();
        let d_ids = HipBuffer::new(top_k * 4).unwrap();
        d_ids.copy_from_host_bytes(&id_bytes).unwrap();
        let d_sc = HipBuffer::new(top_k * 4).unwrap();
        d_sc.copy_from_host(&exp_scales).unwrap();

        let x: Vec<f32> = (0..n_cols).map(|i| ((i as f32) * 0.21).sin() * 0.7).collect();
        let d_x = HipBuffer::new(n_cols * 4).unwrap();
        d_x.copy_from_host(&x).unwrap();
        let d_parts = HipBuffer::new(top_k * n_rows * 4).unwrap();
        let d_out = HipBuffer::new(n_rows * 4).unwrap();

        unsafe {
            launch_matvec_moe(dt, d_w.device_ptr(), exp_stride as u64, d_ids.device_ptr(), d_sc.device_ptr(), d_x.device_ptr(), 0, d_parts.device_ptr(), top_k, n_rows, n_cols).unwrap();
            launch_moe_reduce(d_parts.device_ptr(), d_out.device_ptr(), top_k, n_rows).unwrap();
        }
        stream_sync().unwrap();
        let mut gpu_out = vec![0.0f32; n_rows];
        d_out.copy_to_host(&mut gpu_out).unwrap();

        let mut scratch = vec![0.0f32; n_cols];
        for r in 0..n_rows {
            let mut ref_sum = 0.0f32;
            for (k, &e) in exp_ids.iter().enumerate() {
                let off = e as usize * exp_stride + r * row_bytes;
                dequantize_row_into(dt, &raw[off..off + row_bytes], &mut scratch);
                ref_sum += scratch.iter().zip(&x).map(|(a, b)| a * b).sum::<f32>() * exp_scales[k];
            }
            let diff = (gpu_out[r] - ref_sum).abs();
            assert!(diff < 1e-3 * (1.0 + ref_sum.abs()), "moe row={r}: gpu={} cpu={ref_sum} diff={diff}", gpu_out[r]);
        }

        // Test rms_norm_batch_f32 + loop_blend_f32
        let d = 64usize;
        let cur: Vec<f32> = (0..d).map(|i| (i as f32 * 0.3).sin() * 2.0).collect();
        let msg: Vec<f32> = (0..d).map(|i| (i as f32 * 0.5).cos() * 1.5).collect();
        let gp: Vec<f32> = (0..d).map(|i| (i as f32 * 0.1).sin()).collect();
        let fp: Vec<f32> = (0..d).map(|i| (i as f32 * 0.2).cos()).collect();
        let mut cat = cur.clone();
        cat.extend_from_slice(&msg);
        let d_cat = HipBuffer::new(2 * d * 4).unwrap();
        d_cat.copy_from_host(&cat).unwrap();
        let d_norm = HipBuffer::new(2 * d * 4).unwrap();
        let d_cur = HipBuffer::new(d * 4).unwrap(); d_cur.copy_from_host(&cur).unwrap();
        let d_msg = HipBuffer::new(d * 4).unwrap(); d_msg.copy_from_host(&msg).unwrap();
        let d_gp = HipBuffer::new(d * 4).unwrap(); d_gp.copy_from_host(&gp).unwrap();
        let d_fp = HipBuffer::new(d * 4).unwrap(); d_fp.copy_from_host(&fp).unwrap();
        let d_bl = HipBuffer::new(d * 4).unwrap();
        unsafe {
            launch_rms_norm_batch(d_cat.device_ptr(), std::ptr::null(), d_norm.device_ptr(), 2, d, 1e-6).unwrap();
            launch_loop_blend(d_cur.device_ptr(), d_msg.device_ptr(), d_gp.device_ptr(), d_fp.device_ptr(), d_bl.device_ptr(), d).unwrap();
        }
        stream_sync().unwrap();
        let mut gn = vec![0.0f32; 2 * d];
        let mut gb = vec![0.0f32; d];
        d_norm.copy_to_host(&mut gn).unwrap();
        d_bl.copy_to_host(&mut gb).unwrap();
        for v in 0..2 {
            let src = &cat[v * d..(v + 1) * d];
            let inv = 1.0 / (src.iter().map(|x| x * x).sum::<f32>() / d as f32 + 1e-6).sqrt();
            for i in 0..d {
                let r = src[i] * inv;
                assert!((gn[v * d + i] - r).abs() < 1e-5, "rms v={v} i={i}");
            }
        }
        for i in 0..d {
            let r = (1.0 - fp[i].tanh()) * cur[i] + gp[i].tanh() * msg[i];
            assert!((gb[i] - r).abs() < 1e-5, "blend i={i}");
        }
        println!("  PASS batched_moe (top_k=8 NVFP4) + rms_norm_batch + loop_blend");
    }

    #[test]
    fn quant_hip_decode_ops_match_cpu() {
        // 1. router_topk_warp_f32
        let n_exp = 128usize;
        let top_k = 8usize;
        let route_scale = 8.0f32;
        let raw: Vec<f32> = (0..n_exp).map(|i| ((i as f32 * 0.37).sin()) * 3.0).collect();
        let bias: Vec<f32> = (0..n_exp).map(|i| ((i as f32 * 0.19).cos()) * 0.5).collect();
        let gu_sc: Vec<f32> = (0..n_exp).map(|i| 0.5 + (i as f32 * 0.01)).collect();
        let dn_sc: Vec<f32> = (0..n_exp).map(|i| 0.8 + (i as f32 * 0.005)).collect();
        let d_raw = HipBuffer::new(n_exp * 4).unwrap(); d_raw.copy_from_host(&raw).unwrap();
        let d_bias = HipBuffer::new(n_exp * 4).unwrap(); d_bias.copy_from_host(&bias).unwrap();
        let d_gu = HipBuffer::new(n_exp * 4).unwrap(); d_gu.copy_from_host(&gu_sc).unwrap();
        let d_dn = HipBuffer::new(n_exp * 4).unwrap(); d_dn.copy_from_host(&dn_sc).unwrap();
        let d_ids = HipBuffer::new(top_k * 4).unwrap();
        let d_sc_gu = HipBuffer::new(top_k * 4).unwrap();
        let d_sc_dn = HipBuffer::new(top_k * 4).unwrap();
        unsafe {
            launch_router_topk_warp(
                d_raw.device_ptr(), d_bias.device_ptr(), d_gu.device_ptr(), d_dn.device_ptr(),
                d_ids.device_ptr(), d_sc_gu.device_ptr(), d_sc_dn.device_ptr(),
                n_exp, top_k, route_scale,
            ).unwrap();
        }
        stream_sync().unwrap();
        let mut g_ids = vec![0.0f32; top_k];
        let mut g_gu = vec![0.0f32; top_k];
        let mut g_dn = vec![0.0f32; top_k];
        d_ids.copy_to_host(&mut g_ids).unwrap();
        d_sc_gu.copy_to_host(&mut g_gu).unwrap();
        d_sc_dn.copy_to_host(&mut g_dn).unwrap();
        let sig = |x: f32| 1.0f32 / (1.0 + (-x).exp());
        let mut order: Vec<usize> = (0..n_exp).collect();
        order.sort_by(|&a, &b| sig(raw[b] + bias[b]).total_cmp(&sig(raw[a] + bias[a])));
        order.truncate(top_k);
        let w_sum: f32 = order.iter().map(|&e| sig(raw[e])).sum::<f32>().max(1e-20);
        for (k, &e) in order.iter().enumerate() {
            assert_eq!(g_ids[k].to_bits() as usize, e, "router id mismatch at k={k}");
            assert!((g_gu[k] - gu_sc[e]).abs() < 1e-6);
            assert!((g_dn[k] - (sig(raw[e]) / w_sum) * route_scale * dn_sc[e]).abs() < 1e-5);
        }

        // 2. short_conv_step_f32 (with dynamic taps)
        let ch = 64usize; let k_conv = 4usize; let n_heads = 4usize;
        let cur: Vec<f32> = (0..ch).map(|i| (i as f32 * 0.21).sin()).collect();
        let sw: Vec<f32> = (0..k_conv * ch).map(|i| (i as f32 * 0.13).cos() * 0.4).collect();
        let dt: Vec<f32> = (0..n_heads * k_conv).map(|i| (i as f32 * 0.29).sin() * 0.3).collect();
        let d_cur = HipBuffer::new(ch * 4).unwrap(); d_cur.copy_from_host(&cur).unwrap();
        let d_sw = HipBuffer::new(k_conv * ch * 4).unwrap(); d_sw.copy_from_host(&sw).unwrap();
        let d_dt = HipBuffer::new(n_heads * k_conv * 4).unwrap(); d_dt.copy_from_host(&dt).unwrap();
        let d_hist = HipBuffer::new((k_conv - 1) * ch * 4).unwrap();
        unsafe { memset_zero(d_hist.device_ptr(), (k_conv - 1) * ch * 4).unwrap(); }
        let d_out = HipBuffer::new(ch * 4).unwrap();
        let mut h_cpu = vec![vec![0.0f32; ch]; k_conv - 1];
        for step in 0..3 {
            let inp: Vec<f32> = cur.iter().map(|v| v * (1.0 + step as f32 * 0.3)).collect();
            d_cur.copy_from_host(&inp).unwrap();
            unsafe {
                launch_short_conv_step(d_cur.device_ptr(), d_sw.device_ptr(), d_dt.device_ptr(), d_hist.device_ptr(), d_out.device_ptr(), ch, k_conv, n_heads).unwrap();
            }
            stream_sync().unwrap();
            let mut go = vec![0.0f32; ch];
            d_out.copy_to_host(&mut go).unwrap();
            let mut co = vec![0.0f32; ch];
            for tap in 0..k_conv {
                let src = if tap == k_conv - 1 { &inp } else { &h_cpu[tap] };
                for c in 0..ch { co[c] += src[c] * sw[tap * ch + c]; }
            }
            let hc = ch / n_heads;
            for lag in 0..k_conv {
                let src = if lag == 0 { &inp } else { &h_cpu[k_conv - 1 - lag] };
                for c in 0..ch { co[c] += src[c] * dt[(c / hc) * k_conv + lag]; }
            }
            let scale = 1.0f32 / ((2 * k_conv + 1) as f32).sqrt();
            for c in 0..ch { co[c] = (inp[c] + co[c]) * scale; }
            h_cpu.remove(0); h_cpu.push(inp);
            for c in 0..ch {
                assert!((go[c] - co[c]).abs() < 1e-5, "sconv step={step} c={c}: {} vs {}", go[c], co[c]);
            }
        }

        // 3. attn_res_mix_f32 (3 blocks + cur, 4 queries)
        let d = 64usize; let n_blocks = 3usize; let n_q = 4usize; let eps = 1e-6f32;
        let blocks: Vec<f32> = (0..n_blocks * d).map(|i| (i as f32 * 0.17).sin() * 2.0).collect();
        let acur: Vec<f32> = (0..d).map(|i| (i as f32 * 0.31).cos() * 1.7).collect();
        let aq: Vec<f32> = (0..n_q * d).map(|i| (i as f32 * 0.11).sin()).collect();
        let d_bl = HipBuffer::new(n_blocks * d * 4).unwrap(); d_bl.copy_from_host(&blocks).unwrap();
        let d_ac = HipBuffer::new(d * 4).unwrap(); d_ac.copy_from_host(&acur).unwrap();
        let d_aq = HipBuffer::new(n_q * d * 4).unwrap(); d_aq.copy_from_host(&aq).unwrap();
        let d_ao = HipBuffer::new(n_q * d * 4).unwrap();
        unsafe { launch_attn_res_mix(d_bl.device_ptr(), n_blocks, d_ac.device_ptr(), d_aq.device_ptr(), d_ao.device_ptr(), n_q, d, eps).unwrap(); }
        stream_sync().unwrap();
        let mut g_ao = vec![0.0f32; n_q * d];
        d_ao.copy_to_host(&mut g_ao).unwrap();
        let rms = |v: &[f32]| {
            let inv = 1.0 / (v.iter().map(|x| x * x).sum::<f32>() / v.len() as f32 + eps).sqrt();
            v.iter().map(|x| x * inv).collect::<Vec<f32>>()
        };
        let mut states: Vec<Vec<f32>> = (0..n_blocks).map(|b| rms(&blocks[b * d..(b + 1) * d])).collect();
        states.push(rms(&acur));
        let isqd = 1.0 / (d as f32).sqrt();
        for q in 0..n_q {
            let qv = &aq[q * d..(q + 1) * d];
            let mut sc: Vec<f32> = states.iter().map(|st| st.iter().zip(qv).map(|(a, b)| a * b).sum::<f32>() * isqd).collect();
            let mx = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let s: f32 = sc.iter_mut().map(|x| { *x = (*x - mx).exp(); *x }).sum();
            for i in 0..d {
                let r: f32 = states.iter().zip(&sc).map(|(st, &w)| st[i] * w / s).sum();
                assert!((g_ao[q * d + i] - r).abs() < 1e-5, "attn_res q={q} i={i}: {} vs {r}", g_ao[q * d + i]);
            }
        }

        // 4. kv_append_f32 + gqa_rel_sink_decode_f32 (ring wrap-around test)
        let nh = 6usize; let nkh = 2usize; let hd = 128usize; let dr = 16usize; let rr = 8usize; let cap = 4usize;
        let kv_dim = nkh * hd; let q_dim = nh * hd;
        let qclip = vec![1.0f32; q_dim];
        let rclip = vec![1.0f32; nh * dr];
        let rbias: Vec<f32> = (0..rr * dr).map(|i| (i as f32 * 0.07).sin() * 0.2).collect();
        let sinks: Vec<f32> = (0..nh).map(|i| 0.3 * i as f32 - 0.5).collect();
        let gate: Vec<f32> = (0..q_dim).map(|i| (i as f32 * 0.05).cos()).collect();
        let d_kc = HipBuffer::new(cap * kv_dim * 4).unwrap();
        let d_vc = HipBuffer::new(cap * kv_dim * 4).unwrap();
        let d_qc = HipBuffer::new(q_dim * 4).unwrap(); d_qc.copy_from_host(&qclip).unwrap();
        let d_rc = HipBuffer::new(nh * dr * 4).unwrap(); d_rc.copy_from_host(&rclip).unwrap();
        let d_rb = HipBuffer::new(rr * dr * 4).unwrap(); d_rb.copy_from_host(&rbias).unwrap();
        let d_sk = HipBuffer::new(nh * 4).unwrap(); d_sk.copy_from_host(&sinks).unwrap();
        let d_gt = HipBuffer::new(q_dim * 4).unwrap(); d_gt.copy_from_host(&gate).unwrap();
        let d_go = HipBuffer::new(q_dim * 4).unwrap();
        let mut kc_cpu: Vec<Vec<f32>> = Vec::new();
        let mut vc_cpu: Vec<Vec<f32>> = Vec::new();
        let qk_clip = 5.0f32; let rl_clip = 2.0f32; let tau = 1.15f32;
        for pos in 0..6usize {
            let kr: Vec<f32> = (0..kv_dim).map(|i| ((i + pos * 17) as f32 * 0.13).sin() * 2.0).collect();
            let vr: Vec<f32> = (0..kv_dim).map(|i| ((i + pos * 23) as f32 * 0.19).cos() * 1.5).collect();
            let d_kr = HipBuffer::new(kv_dim * 4).unwrap(); d_kr.copy_from_host(&kr).unwrap();
            let d_vr = HipBuffer::new(kv_dim * 4).unwrap(); d_vr.copy_from_host(&vr).unwrap();
            unsafe {
                launch_kv_append(d_kr.device_ptr(), d_vr.device_ptr(), d_kc.device_ptr(), d_vc.device_ptr(), pos % cap, nkh, hd, qk_clip, eps).unwrap();
            }
            let mut kh_v = vec![0.0f32; kv_dim];
            let mut vh_v = vec![0.0f32; kv_dim];
            for kh in 0..nkh {
                let ksl = &kr[kh * hd..(kh + 1) * hd];
                let kn = ksl.iter().map(|x| x * x).sum::<f32>().sqrt();
                let kf = if kn > qk_clip { qk_clip / kn } else { 1.0 };
                for j in 0..hd { kh_v[kh * hd + j] = ksl[j] * kf; }
                let vrn = rms(&vr[kh * hd..(kh + 1) * hd]);
                vh_v[kh * hd..(kh + 1) * hd].copy_from_slice(&vrn);
            }
            kc_cpu.push(kh_v); vc_cpu.push(vh_v);
            if pos == 5 {
                let qr: Vec<f32> = (0..q_dim).map(|i| (i as f32 * 0.09).sin() * 1.3).collect();
                let rrw: Vec<f32> = (0..nh * dr).map(|i| (i as f32 * 0.17).cos() * 1.1).collect();
                let d_qr = HipBuffer::new(q_dim * 4).unwrap(); d_qr.copy_from_host(&qr).unwrap();
                let d_rr = HipBuffer::new(nh * dr * 4).unwrap(); d_rr.copy_from_host(&rrw).unwrap();
                let t_end = pos + 1;
                let t_start = t_end - cap;
                unsafe {
                    launch_gqa_rel_sink_decode(
                        d_qr.device_ptr(), d_qc.device_ptr(), d_rr.device_ptr(), d_rc.device_ptr(),
                        d_rb.device_ptr(), d_sk.device_ptr(), d_gt.device_ptr(),
                        d_kc.device_ptr(), d_vc.device_ptr(), d_go.device_ptr(),
                        nh, nkh, hd, dr, rr, t_start, t_end, cap, qk_clip, rl_clip, tau,
                    ).unwrap();
                }
                stream_sync().unwrap();
                let mut g_attn = vec![0.0f32; q_dim];
                d_go.copy_to_host(&mut g_attn).unwrap();
                let isq = 1.0 / (hd as f32).sqrt();
                for h in 0..nh {
                    let kh = h / (nh / nkh);
                    let qsl = &qr[h * hd..(h + 1) * hd];
                    let qn = qsl.iter().map(|x| x * x).sum::<f32>().sqrt();
                    let qf = (if qn > qk_clip { qk_clip / qn } else { 1.0 }) * tau;
                    let qh: Vec<f32> = qsl.iter().map(|x| x * qf).collect();
                    let rsl = &rrw[h * dr..(h + 1) * dr];
                    let rn = rsl.iter().map(|x| x * x).sum::<f32>().sqrt();
                    let rf = (if rn > rl_clip { rl_clip / rn } else { 1.0 }) * tau;
                    let rh: Vec<f32> = rsl.iter().map(|x| x * rf).collect();
                    let mut lg = Vec::new();
                    for t in t_start..t_end {
                        let kv = &kc_cpu[t][kh * hd..(kh + 1) * hd];
                        let dist = (t_end - 1 - t).min(rr - 1);
                        let rb: f32 = rbias[dist * dr..(dist + 1) * dr].iter().zip(&rh).map(|(a, b)| a * b).sum();
                        lg.push(qh.iter().zip(kv).map(|(a, b)| a * b).sum::<f32>() * isq + rb - sinks[h]);
                    }
                    lg.push(0.0);
                    let mx = lg.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let es: Vec<f32> = lg.iter().map(|x| (x - mx).exp()).collect();
                    let sum: f32 = es.iter().sum();
                    for j in 0..hd {
                        let mut acc = 0.0f32;
                        for (idx, t) in (t_start..t_end).enumerate() {
                            acc += (es[idx] / sum) * vc_cpu[t][kh * hd + j];
                        }
                        let ref_v = acc * sig(gate[h * hd + j]);
                        assert!((g_attn[h * hd + j] - ref_v).abs() < 1e-4, "gqa h={h} j={j}: {} vs {ref_v}", g_attn[h * hd + j]);
                    }
                }
            }
        }
        println!("  PASS router_topk_warp + short_conv_step + attn_res_mix + kv_append + gqa_rel_sink_decode (ring wrap)");
    }

    #[test]
    fn quant_hip_dpos_graph_replay() {
        let n = 256usize;
        let d_a = HipBuffer::new(n * 4).unwrap();
        let d_b = HipBuffer::new(n * 4).unwrap();
        let d_out = HipBuffer::new(n * 4).unwrap();
        let d_pos = HipBuffer::new(4).unwrap();
        let runner = HipGraphRunner::capture(|| unsafe {
            launch_vec_add(d_a.device_ptr(), d_b.device_ptr(), d_out.device_ptr(), n)?;
            launch_softcap(d_out.device_ptr(), 30.0, n)?;
            Ok(())
        }).unwrap();
        for p in 0..3i32 {
            let a: Vec<f32> = (0..n).map(|i| (i + p as usize) as f32 * 0.1).collect();
            let b: Vec<f32> = (0..n).map(|i| (i as f32) * 0.05).collect();
            let mut out = vec![0.0f32; n];
            unsafe {
                runner.copy_h2d_f32_async(d_a.device_ptr(), &a).unwrap();
                runner.copy_h2d_f32_async(d_b.device_ptr(), &b).unwrap();
                runner.copy_h2d_bytes_async(d_pos.device_ptr(), &p.to_le_bytes()).unwrap();
                runner.launch().unwrap();
                runner.copy_d2h_f32_async(&mut out, d_out.device_ptr()).unwrap();
                runner.sync().unwrap();
            }
            for i in 0..n {
                let want = 30.0 * ((a[i] + b[i]) / 30.0).tanh();
                assert!((out[i] - want).abs() < 1e-5, "graph p={p} i={i}: {} vs {want}", out[i]);
            }
        }
        println!("  PASS HipGraphRunner capture + multi-step replay");
    }

    #[test]
    fn quant_matvec_t_parity_all_13_dtypes() {
        let dtypes = [
            GgmlType::F32, GgmlType::BF16, GgmlType::Q8_0, GgmlType::IQ4_NL, GgmlType::NVFP4,
            GgmlType::IQ2_XS, GgmlType::IQ2_S, GgmlType::IQ3_XXS, GgmlType::IQ3_S,
            GgmlType::Q3_K, GgmlType::Q4_K, GgmlType::Q5_K, GgmlType::Q6_K,
        ];
        // Test both non-split (n_rows=64 -> gy=1) and split-R atomic (n_rows=512 -> gy=8) paths.
        for &(n_rows, n_cols) in &[(64usize, 512usize), (512usize, 256usize)] {
            let scale = 0.43f32;
            let dy: Vec<f32> = (0..n_rows)
                .map(|r| ((r as f32) * 0.137).sin() * 0.7 + ((r as f32) * 0.041).cos() * 0.25)
                .collect();
            let init_dx: Vec<f32> = (0..n_cols)
                .map(|c| ((c as f32) * 0.091).cos() * 0.3)
                .collect();
            let d_dy = HipBuffer::new(n_rows * 4).unwrap();
            d_dy.copy_from_host(&dy).unwrap();
            let d_dx = HipBuffer::new(n_cols * 4).unwrap();
            let mut scratch = vec![0.0f32; n_cols];
            let mut gpu_dx = vec![0.0f32; n_cols];
            let mut cpu_ref = vec![0.0f32; n_cols];

            for (di, &dt) in dtypes.iter().enumerate() {
                let (bb, be) = dt.block_size();
                if n_cols % be != 0 {
                    continue;
                }
                let row_bytes = (n_cols / be) * bb;
                let raw = make_valid_tensor(dt, n_rows, n_cols, 300 + di as u64 * 23 + n_rows as u64);
                let d_w = HipBuffer::new(raw.len()).unwrap();
                d_w.copy_from_host_bytes(&raw).unwrap();

                cpu_ref.fill(0.0);
                for r in 0..n_rows {
                    dequantize_row_into(dt, &raw[r * row_bytes..(r + 1) * row_bytes], &mut scratch);
                    let g = dy[r] * scale;
                    for c in 0..n_cols {
                        cpu_ref[c] += scratch[c] * g;
                    }
                }

                // accumulate = false
                unsafe {
                    launch_matvec_t(dt, d_w.device_ptr(), 0, d_dy.device_ptr(), d_dx.device_ptr(), n_rows, n_cols, scale, false).unwrap();
                }
                stream_sync().unwrap();
                d_dx.copy_to_host(&mut gpu_dx).unwrap();
                for c in 0..n_cols {
                    let diff = (gpu_dx[c] - cpu_ref[c]).abs();
                    let tol = 1e-3 * (1.0 + cpu_ref[c].abs());
                    assert!(diff < tol, "matvec_t {dt:?} ({n_rows}x{n_cols}) acc=false c={c}: gpu={} cpu={} diff={diff}", gpu_dx[c], cpu_ref[c]);
                }

                // accumulate = true
                d_dx.copy_from_host(&init_dx).unwrap();
                unsafe {
                    launch_matvec_t(dt, d_w.device_ptr(), 0, d_dy.device_ptr(), d_dx.device_ptr(), n_rows, n_cols, scale, true).unwrap();
                }
                stream_sync().unwrap();
                d_dx.copy_to_host(&mut gpu_dx).unwrap();
                for c in 0..n_cols {
                    let want = init_dx[c] + cpu_ref[c];
                    let diff = (gpu_dx[c] - want).abs();
                    let tol = 1e-3 * (1.0 + want.abs());
                    assert!(diff < tol, "matvec_t {dt:?} ({n_rows}x{n_cols}) acc=true c={c}: gpu={} cpu={want} diff={diff}", gpu_dx[c]);
                }
            }
            println!("  PASS matvec_t shape {n_rows}x{n_cols} all 13 dtypes (acc=false & acc=true)");
        }
    }
}
