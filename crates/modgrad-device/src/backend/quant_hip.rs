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
    "situ_act_f32",
    "moe_reduce_f32",
    "rms_norm_batch_f32",
    "loop_blend_f32",
    "router_topk_f32",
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
    let mut params: [*mut c_void; 8] = [
        &mut w_arg as *mut _ as *mut c_void,
        &mut off_arg as *mut _ as *mut c_void,
        &mut x_arg as *mut _ as *mut c_void,
        &mut y_arg as *mut _ as *mut c_void,
        &mut rows_arg as *mut _ as *mut c_void,
        &mut cols_arg as *mut _ as *mut c_void,
        &mut scale_arg as *mut _ as *mut c_void,
        &mut acc_arg as *mut _ as *mut c_void,
    ];
    let grid = ((n_rows + 3) / 4) as c_uint;
    let e = unsafe {
        hipModuleLaunchKernel(f, grid, 1, 1, 128, 1, 1, 0, std::ptr::null_mut(), params.as_mut_ptr(), std::ptr::null_mut())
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
    let mut params: [*mut c_void; 9] = [
        &mut w_arg as *mut _ as *mut c_void,
        &mut stride_arg as *mut _ as *mut c_void,
        &mut ids_arg as *mut _ as *mut c_void,
        &mut sc_arg as *mut _ as *mut c_void,
        &mut x_arg as *mut _ as *mut c_void,
        &mut xs_arg as *mut _ as *mut c_void,
        &mut y_arg as *mut _ as *mut c_void,
        &mut rows_arg as *mut _ as *mut c_void,
        &mut cols_arg as *mut _ as *mut c_void,
    ];
    let gx = ((n_rows + 3) / 4) as c_uint;
    let gy = top_k as c_uint;
    let e = unsafe {
        hipModuleLaunchKernel(f, gx, gy, 1, 128, 1, 1, 0, std::ptr::null_mut(), params.as_mut_ptr(), std::ptr::null_mut())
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
        hipModuleLaunchKernel(f, grid, 1, 1, 256, 1, 1, 0, std::ptr::null_mut(), params.as_mut_ptr(), std::ptr::null_mut())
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
        hipModuleLaunchKernel(f, n_vecs as c_uint, 1, 1, 256, 1, 1, 0, std::ptr::null_mut(), params.as_mut_ptr(), std::ptr::null_mut())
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
        hipModuleLaunchKernel(f, grid, 1, 1, 256, 1, 1, 0, std::ptr::null_mut(), params.as_mut_ptr(), std::ptr::null_mut())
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
        hipModuleLaunchKernel(f, grid, 1, 1, 256, 1, 1, 0, std::ptr::null_mut(), params.as_mut_ptr(), std::ptr::null_mut())
    };
    chk(e, "situ_act_f32")
}

/// Select `top_k` MoE experts on GPU using sigmoid routing with optional bias and expert scales.
pub unsafe fn launch_router_topk(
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
    let f = k.func("router_topk_f32")?;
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
        hipModuleLaunchKernel(f, 1, 1, 1, 128, 1, 1, 0, std::ptr::null_mut(), params.as_mut_ptr(), std::ptr::null_mut())
    };
    chk(e, "router_topk_f32")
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
        let n_rows = 16usize;
        let n_cols = 512usize;
        let scale = 0.37f32;
        let x: Vec<f32> = (0..n_cols).map(|i| ((i as f32) * 0.113).sin() * 0.8 + ((i as f32) * 0.031).cos() * 0.3).collect();
        let d_x = HipBuffer::new(n_cols * 4).unwrap();
        d_x.copy_from_host(&x).unwrap();
        let d_y = HipBuffer::new(n_rows * 4).unwrap();
        let mut scratch = vec![0.0f32; n_cols];
        let mut gpu_y = vec![0.0f32; n_rows];

        for (di, &dt) in dtypes.iter().enumerate() {
            let (bb, be) = dt.block_size();
            let row_bytes = (n_cols / be) * bb;
            let raw = make_valid_tensor(dt, n_rows, n_cols, 100 + di as u64 * 17);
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
                assert!(diff < tol, "{dt:?} row={r}: gpu={} cpu={ref_dot} diff={diff}", gpu_y[r]);
                max_err = max_err.max(diff);
            }
            println!("  PASS {dt:?}: max_abs_diff={max_err:.3e}");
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
    fn test_router_topk_parity() {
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
            launch_router_topk(
                d_raw.device_ptr(), d_bias.device_ptr(), d_gu.device_ptr(), d_dn.device_ptr(),
                d_ids.device_ptr(), d_sc_gu.device_ptr(), d_sc_dn.device_ptr(),
                n_exp, top_k, route_scale,
            ).unwrap();
        }
        stream_sync().unwrap();

        let mut id_bytes = vec![0u8; top_k * 4];
        let mut g_gu = vec![0.0f32; top_k];
        let mut g_dn = vec![0.0f32; top_k];
        d_ids.copy_to_host_bytes(&mut id_bytes).unwrap();
        d_sc_gu.copy_to_host(&mut g_gu).unwrap();
        d_sc_dn.copy_to_host(&mut g_dn).unwrap();

        let sig = |x: f32| 1.0f32 / (1.0 + (-x).exp());
        let mut order: Vec<usize> = (0..n_exp).collect();
        order.sort_by(|&a, &b| sig(raw[b] + bias[b]).total_cmp(&sig(raw[a] + bias[a])));
        order.truncate(top_k);
        let w_sum: f32 = order.iter().map(|&e| sig(raw[e])).sum::<f32>().max(1e-20);
        for (k, &e) in order.iter().enumerate() {
            let gid = i32::from_le_bytes([id_bytes[k * 4], id_bytes[k * 4 + 1], id_bytes[k * 4 + 2], id_bytes[k * 4 + 3]]) as usize;
            assert_eq!(gid, e, "k={k} id mismatch");
            assert!((g_gu[k] - gu_sc[e]).abs() < 1e-6, "k={k} gu_scale mismatch");
            let ref_dn = (sig(raw[e]) / w_sum) * route_scale * dn_sc[e];
            assert!((g_dn[k] - ref_dn).abs() < 1e-5, "k={k} dn_scale mismatch: {} vs {ref_dn}", g_dn[k]);
        }
        println!("  PASS router_topk_f32 parity (n_exp=128, top_k=8)");
    }
}
