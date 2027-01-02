//! Runtime-loaded RDNA 4 (`gfx1201`) Wave32 Glimmer inference kernels (`kernels/rdna4_glimmer.hip`).
//!
//! Loaded once from an embedded `--genco` code object via `hipModuleLoadData`
//! (matching `seq_hip.rs` / `quant_hip.rs` to avoid static fatbin registration
//! drops across ROCm versions). All launch functions accept an explicit
//! `hipStream_t` (`null` for the default stream or a captured HIP Graph stream)
//! and keep zero static device globals.

#![allow(clippy::too_many_arguments)]

use std::ffi::CString;
use std::os::raw::{c_char, c_int, c_uint, c_void};
use std::sync::OnceLock;

use super::rocm::ffi;
use super::BackendError;

type HipModule = *mut c_void;
type HipFunction = *mut c_void;
type HipEvent = *mut c_void;

/// Maximum `top_k` supported by `launch_lm_head_q8_topk`.
pub const MAX_TOP_K: i32 = 64;

/// Maximum blocks launched by `rdna4_lm_head_stage1_q8`.
pub const LM_HEAD_MAX_BLOCKS: i32 = 256;

/// Maximum speculative tree nodes supported by `launch_dflash2_verify_tree`.
pub const MAX_TREE_NODES: i32 = 16;

/// Maximum chunk length supported by `launch_deltanet_chunk_f32`.
pub const MAX_DELTANET_CHUNK: i32 = 16;

#[link(name = "amdhip64")]
unsafe extern "C" {
    fn hipModuleLoadData(module: *mut HipModule, image: *const c_void) -> ffi::hipError_t;
    fn hipModuleGetFunction(
        f: *mut HipFunction,
        module: HipModule,
        name: *const c_char,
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
    fn hipEventCreate(event: *mut HipEvent) -> ffi::hipError_t;
    fn hipEventRecord(event: HipEvent, stream: ffi::hipStream_t) -> ffi::hipError_t;
    fn hipEventSynchronize(event: HipEvent) -> ffi::hipError_t;
    fn hipEventElapsedTime(ms: *mut f32, start: HipEvent, stop: HipEvent) -> ffi::hipError_t;
    fn hipEventDestroy(event: HipEvent) -> ffi::hipError_t;
}

#[cfg(modgrad_rdna4_co)]
static CODE_OBJECT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rdna4_glimmer.co"));
#[cfg(not(modgrad_rdna4_co))]
static CODE_OBJECT: &[u8] = &[];

/// Report whether the `rdna4_glimmer.co` HIP code object was embedded at build time.
pub fn kernels_present() -> bool {
    cfg!(modgrad_rdna4_co)
}

/// Loaded HIP kernel handles for `rdna4_glimmer.co`.
pub struct Rdna4Kernels {
    q4k_gemv_fma: HipFunction,
    iq4_gemv_fma: HipFunction,
    q8_kv_fma: HipFunction,
    q4_kv_fma: HipFunction,
    q4k_gemm_wmma: Option<HipFunction>,
    iq4_gemm_wmma: Option<HipFunction>,
    q8_kv_wmma: Option<HipFunction>,
    q4_kv_wmma: Option<HipFunction>,
    deltanet_d128: HipFunction,
    deltanet_generic: HipFunction,
    lm_head_stage1: HipFunction,
    lm_head_stage2: HipFunction,
    dflash2_verify: HipFunction,
    rope_fp64: HipFunction,
    sandwich_rmsnorm_quant_i8: HipFunction,
    swiglu_quant_i8: HipFunction,
    w8a8_gemv_i8: HipFunction,
}

unsafe impl Send for Rdna4Kernels {}
unsafe impl Sync for Rdna4Kernels {}

/// Report whether `gfx1201` WMMA 16x16x16 kernel variants are loaded.
pub fn has_wmma_kernels() -> bool {
    kernels()
        .map(|k| k.q4k_gemm_wmma.is_some() && k.q8_kv_wmma.is_some())
        .unwrap_or(false)
}

fn chk(e: ffi::hipError_t, what: &str) -> Result<(), BackendError> {
    if e == 0 {
        Ok(())
    } else {
        Err(BackendError::Runtime(format!(
            "{what}: {}",
            ffi::hip_err_str(e)
        )))
    }
}

fn load_req(module: HipModule, name: &str) -> Result<HipFunction, String> {
    let cname = CString::new(name).map_err(|_| format!("bad kernel name: {name}"))?;
    let mut f: HipFunction = std::ptr::null_mut();
    let e = unsafe { hipModuleGetFunction(&mut f, module, cname.as_ptr()) };
    if e != 0 {
        Err(format!(
            "hipModuleGetFunction({name}): {}",
            ffi::hip_err_str(e)
        ))
    } else {
        Ok(f)
    }
}

fn load_opt(module: HipModule, name: &str) -> Option<HipFunction> {
    load_req(module, name).ok()
}

/// Load and cache all `rdna4_glimmer.co` kernel function handles.
pub fn kernels() -> Result<&'static Rdna4Kernels, BackendError> {
    static K: OnceLock<Result<Rdna4Kernels, String>> = OnceLock::new();
    let r = K.get_or_init(|| {
        if !kernels_present() {
            return Err("rdna4_glimmer code object not built (needs --features rocm + hipcc)".into());
        }
        let mut module: HipModule = std::ptr::null_mut();
        let e = unsafe { hipModuleLoadData(&mut module, CODE_OBJECT.as_ptr() as *const c_void) };
        if e != 0 {
            return Err(format!(
                "hipModuleLoadData(rdna4_glimmer.co): {}",
                ffi::hip_err_str(e)
            ));
        }
        Ok(Rdna4Kernels {
            q4k_gemv_fma: load_req(module, "rdna4_q4k_gemv_fma_f16")?,
            iq4_gemv_fma: load_req(module, "rdna4_iq4_gemv_fma_f16")?,
            q8_kv_fma: load_req(module, "rdna4_q8_kv_flash_decode_fma_f16")?,
            q4_kv_fma: load_req(module, "rdna4_q4_kv_flash_decode_fma_f16")?,
            q4k_gemm_wmma: load_opt(module, "rdna4_q4k_gemm_wmma_f16"),
            iq4_gemm_wmma: load_opt(module, "rdna4_iq4_gemm_wmma_f16"),
            q8_kv_wmma: load_opt(module, "rdna4_q8_kv_flash_decode_wmma_f16"),
            q4_kv_wmma: load_opt(module, "rdna4_q4_kv_flash_decode_wmma_f16"),
            deltanet_d128: load_req(module, "rdna4_deltanet_chunk_d128_f32")?,
            deltanet_generic: load_req(module, "rdna4_deltanet_chunk_generic_f32")?,
            lm_head_stage1: load_req(module, "rdna4_lm_head_stage1_q8")?,
            lm_head_stage2: load_req(module, "rdna4_lm_head_stage2_topk")?,
            dflash2_verify: load_req(module, "rdna4_dflash2_verify_tree_kernel")?,
            rope_fp64: load_req(module, "rdna4_rope_fp64_kernel")?,
            sandwich_rmsnorm_quant_i8: load_req(module, "rdna4_sandwich_rmsnorm_quant_i8")?,
            swiglu_quant_i8: load_req(module, "rdna4_swiglu_quant_i8")?,
            w8a8_gemv_i8: load_req(module, "rdna4_w8a8_gemv_i8")?,
        })
    });
    match r {
        Ok(k) => Ok(k),
        Err(msg) => Err(BackendError::Runtime(msg.clone())),
    }
}

/// Reusable device scratch buffer for stateless two-stage `lm_head` Top-K launches.
pub struct LmHeadScratch {
    cand_ids: *mut c_void,
    cand_vals: *mut c_void,
    capacity_cands: usize,
}

unsafe impl Send for LmHeadScratch {}
unsafe impl Sync for LmHeadScratch {}

impl LmHeadScratch {
    /// Allocate scratch space for `LM_HEAD_MAX_BLOCKS * max_top_k` candidate entries.
    pub fn new(max_top_k: i32) -> Result<Self, BackendError> {
        if !(1..=MAX_TOP_K).contains(&max_top_k) {
            return Err(BackendError::Runtime(format!(
                "invalid max_top_k {max_top_k} (must be 1..={MAX_TOP_K})"
            )));
        }
        let capacity_cands = (LM_HEAD_MAX_BLOCKS as usize) * (max_top_k as usize);
        let mut cand_ids: *mut c_void = std::ptr::null_mut();
        let mut cand_vals: *mut c_void = std::ptr::null_mut();
        chk(
            unsafe { ffi::hipMalloc(&mut cand_ids, capacity_cands * std::mem::size_of::<i32>()) },
            "hipMalloc(cand_ids)",
        )?;
        if let Err(e) = chk(
            unsafe { ffi::hipMalloc(&mut cand_vals, capacity_cands * std::mem::size_of::<f32>()) },
            "hipMalloc(cand_vals)",
        ) {
            unsafe {
                let _ = ffi::hipFree(cand_ids);
            }
            return Err(e);
        }
        Ok(Self {
            cand_ids,
            cand_vals,
            capacity_cands,
        })
    }

    /// Return the raw device pointer for candidate token IDs.
    pub fn cand_ids_ptr(&self) -> *mut c_void {
        self.cand_ids
    }

    /// Return the raw device pointer for candidate logit values.
    pub fn cand_vals_ptr(&self) -> *mut c_void {
        self.cand_vals
    }

    /// Return the candidate slot capacity.
    pub fn capacity(&self) -> usize {
        self.capacity_cands
    }
}

impl Drop for LmHeadScratch {
    fn drop(&mut self) {
        unsafe {
            if !self.cand_ids.is_null() {
                let _ = ffi::hipFree(self.cand_ids);
            }
            if !self.cand_vals.is_null() {
                let _ = ffi::hipFree(self.cand_vals);
            }
        }
    }
}

/// Safe RAII wrapper around a captured and instantiated HIP Graph plus its stream.
pub struct Rdna4HipGraph {
    stream: ffi::hipStream_t,
    graph: ffi::hipGraph_t,
    exec: ffi::hipGraphExec_t,
}

unsafe impl Send for Rdna4HipGraph {}
unsafe impl Sync for Rdna4HipGraph {}

impl Rdna4HipGraph {
    /// Create a dedicated HIP stream, capture all launches emitted by `f(stream)`,
    /// and instantiate an executable HIP Graph for low-overhead replay.
    pub fn capture<F>(f: F) -> Result<Self, BackendError>
    where
        F: FnOnce(ffi::hipStream_t) -> Result<(), BackendError>,
    {
        let mut stream: ffi::hipStream_t = std::ptr::null_mut();
        chk(unsafe { ffi::hipStreamCreate(&mut stream) }, "hipStreamCreate")?;

        // hipStreamCaptureModeGlobal = 0
        if let Err(e) = chk(
            unsafe { ffi::hipStreamBeginCapture(stream, 0) },
            "hipStreamBeginCapture",
        ) {
            unsafe {
                let _ = ffi::hipStreamDestroy(stream);
            }
            return Err(e);
        }

        let body_res = f(stream);

        let mut graph: ffi::hipGraph_t = std::ptr::null_mut();
        let end_err = unsafe { ffi::hipStreamEndCapture(stream, &mut graph) };
        if let Err(e) = body_res {
            unsafe {
                if !graph.is_null() {
                    let _ = ffi::hipGraphDestroy(graph);
                }
                let _ = ffi::hipStreamDestroy(stream);
            }
            return Err(e);
        }
        if let Err(e) = chk(end_err, "hipStreamEndCapture") {
            unsafe {
                if !graph.is_null() {
                    let _ = ffi::hipGraphDestroy(graph);
                }
                let _ = ffi::hipStreamDestroy(stream);
            }
            return Err(e);
        }

        let mut exec: ffi::hipGraphExec_t = std::ptr::null_mut();
        if let Err(e) = chk(
            unsafe {
                ffi::hipGraphInstantiate(
                    &mut exec,
                    graph,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    0,
                )
            },
            "hipGraphInstantiate",
        ) {
            unsafe {
                let _ = ffi::hipGraphDestroy(graph);
                let _ = ffi::hipStreamDestroy(stream);
            }
            return Err(e);
        }

        Ok(Self {
            stream,
            graph,
            exec,
        })
    }

    /// Return the stream associated with this captured graph.
    pub fn stream(&self) -> ffi::hipStream_t {
        self.stream
    }

    /// Replay the captured graph on its owned stream.
    pub fn launch(&self) -> Result<(), BackendError> {
        self.launch_on(self.stream)
    }

    /// Replay the captured graph on an explicit stream.
    pub fn launch_on(&self, stream: ffi::hipStream_t) -> Result<(), BackendError> {
        chk(unsafe { ffi::hipGraphLaunch(self.exec, stream) }, "hipGraphLaunch")
    }

    /// Synchronize the graph's owned stream.
    pub fn synchronize(&self) -> Result<(), BackendError> {
        chk(
            unsafe { ffi::hipStreamSynchronize(self.stream) },
            "hipStreamSynchronize",
        )
    }
}

impl Drop for Rdna4HipGraph {
    fn drop(&mut self) {
        unsafe {
            if !self.exec.is_null() {
                let _ = ffi::hipGraphExecDestroy(self.exec);
            }
            if !self.graph.is_null() {
                let _ = ffi::hipGraphDestroy(self.graph);
            }
            if !self.stream.is_null() {
                let _ = ffi::hipStreamDestroy(self.stream);
            }
        }
    }
}

/// Safe RAII HIP event timer usable on the default stream or a graph stream.
pub(crate) struct HipEventTimer {
    start: HipEvent,
    stop: HipEvent,
}

impl HipEventTimer {
    pub(crate) fn new() -> Result<Self, BackendError> {
        let mut start: HipEvent = std::ptr::null_mut();
        let mut stop: HipEvent = std::ptr::null_mut();
        chk(unsafe { hipEventCreate(&mut start) }, "hipEventCreate(start)")?;
        if let Err(e) = chk(unsafe { hipEventCreate(&mut stop) }, "hipEventCreate(stop)") {
            unsafe {
                let _ = hipEventDestroy(start);
            }
            return Err(e);
        }
        Ok(Self { start, stop })
    }

    pub(crate) fn time_stream_ms<F: FnMut() -> Result<(), BackendError>>(
        &self,
        stream: ffi::hipStream_t,
        warmup: usize,
        iters: usize,
        mut f: F,
    ) -> Result<f64, BackendError> {
        let iters = iters.max(1);
        for _ in 0..warmup {
            f()?;
        }
        if stream.is_null() {
            chk(unsafe { ffi::hipDeviceSynchronize() }, "hipDeviceSynchronize(warmup)")?;
        } else {
            chk(unsafe { ffi::hipStreamSynchronize(stream) }, "hipStreamSynchronize(warmup)")?;
        }
        chk(unsafe { hipEventRecord(self.start, stream) }, "hipEventRecord(start)")?;
        for _ in 0..iters {
            f()?;
        }
        chk(unsafe { hipEventRecord(self.stop, stream) }, "hipEventRecord(stop)")?;
        chk(unsafe { hipEventSynchronize(self.stop) }, "hipEventSynchronize(stop)")?;
        let mut ms: f32 = 0.0;
        chk(unsafe { hipEventElapsedTime(&mut ms, self.start, self.stop) }, "hipEventElapsedTime")?;
        Ok((ms as f64) / (iters as f64))
    }
}

impl Drop for HipEventTimer {
    fn drop(&mut self) {
        unsafe {
            if !self.start.is_null() {
                let _ = hipEventDestroy(self.start);
            }
            if !self.stop.is_null() {
                let _ = hipEventDestroy(self.stop);
            }
        }
    }
}

unsafe fn launch(

    f: HipFunction,
    gx: u32,
    gy: u32,
    bx: u32,
    shared_bytes: u32,
    stream: ffi::hipStream_t,
    params: &mut [*mut c_void],
    what: &str,
) -> Result<(), BackendError> {
    chk(
        unsafe {
            hipModuleLaunchKernel(
                f,
                gx as c_uint,
                gy as c_uint,
                1,
                bx as c_uint,
                1,
                1,
                shared_bytes as c_uint,
                stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        },
        what,
    )
}

/// Launch packed 4-bit Q4_K GEMV/GEMM (`y = x * W^T`) using WMMA on `gfx1201` when eligible.
pub unsafe fn launch_q4k_gemv_f16(
    w_qs: *const c_void,
    w_scales_f16: *const c_void,
    w_mins_f16: *const c_void,
    x_f16: *const c_void,
    y_f32: *mut c_void,
    mut m: c_int,
    mut n: c_int,
    mut k: c_int,
    stream: ffi::hipStream_t,
) -> Result<(), BackendError> {
    if w_qs.is_null()
        || w_scales_f16.is_null()
        || w_mins_f16.is_null()
        || x_f16.is_null()
        || y_f32.is_null()
        || m <= 0
        || n <= 0
        || k <= 0
        || (k & 1) != 0
    {
        return Err(BackendError::Runtime("invalid args for launch_q4k_gemv_f16".into()));
    }
    let ks = kernels()?;
    if m >= 2 && (n % 16 == 0) && (k % 16 == 0) {
        if let Some(wmma) = ks.q4k_gemm_wmma {
            let mut w_qs = w_qs;
            let mut w_scales_f16 = w_scales_f16;
            let mut w_mins_f16 = w_mins_f16;
            let mut x_f16 = x_f16;
            let mut y_f32 = y_f32;
            let mut args = [
                &mut w_qs as *mut _ as *mut c_void,
                &mut w_scales_f16 as *mut _ as *mut c_void,
                &mut w_mins_f16 as *mut _ as *mut c_void,
                &mut x_f16 as *mut _ as *mut c_void,
                &mut y_f32 as *mut _ as *mut c_void,
                &mut m as *mut _ as *mut c_void,
                &mut n as *mut _ as *mut c_void,
                &mut k as *mut _ as *mut c_void,
            ];
            return unsafe {
                launch(
                    wmma,
                    (n / 16) as u32,
                    ((m + 15) / 16) as u32,
                    32,
                    0,
                    stream,
                    &mut args,
                    "rdna4_q4k_gemm_wmma_f16",
                )
            };
        }
    }
    let mut use_vec16: c_int =
        if ((w_qs as usize) & 15) == 0 && (k & 31) == 0 {
            1
        } else {
            0
        };
    let mut w_qs = w_qs;
    let mut w_scales_f16 = w_scales_f16;
    let mut w_mins_f16 = w_mins_f16;
    let mut x_f16 = x_f16;
    let mut y_f32 = y_f32;
    let mut args = [
        &mut w_qs as *mut _ as *mut c_void,
        &mut w_scales_f16 as *mut _ as *mut c_void,
        &mut w_mins_f16 as *mut _ as *mut c_void,
        &mut x_f16 as *mut _ as *mut c_void,
        &mut y_f32 as *mut _ as *mut c_void,
        &mut m as *mut _ as *mut c_void,
        &mut n as *mut _ as *mut c_void,
        &mut k as *mut _ as *mut c_void,
        &mut use_vec16 as *mut _ as *mut c_void,
    ];
    unsafe {
        launch(
            ks.q4k_gemv_fma,
            ((n + 3) / 4) as u32,
            1,
            128,
            0,
            stream,
            &mut args,
            "rdna4_q4k_gemv_fma_f16",
        )
    }
}

/// Launch packed 4-bit IQ4-LUT GEMV/GEMM (`y = x * W^T`) using WMMA on `gfx1201` when eligible.
pub unsafe fn launch_iq4_gemv_f16(
    w_qs: *const c_void,
    w_scales_f16: *const c_void,
    lut16: *const c_void,
    x_f16: *const c_void,
    y_f32: *mut c_void,
    mut m: c_int,
    mut n: c_int,
    mut k: c_int,
    stream: ffi::hipStream_t,
) -> Result<(), BackendError> {
    if w_qs.is_null()
        || w_scales_f16.is_null()
        || lut16.is_null()
        || x_f16.is_null()
        || y_f32.is_null()
        || m <= 0
        || n <= 0
        || k <= 0
        || (k & 1) != 0
    {
        return Err(BackendError::Runtime("invalid args for launch_iq4_gemv_f16".into()));
    }
    let ks = kernels()?;
    if m >= 2 && (n % 16 == 0) && (k % 16 == 0) {
        if let Some(wmma) = ks.iq4_gemm_wmma {
            let mut w_qs = w_qs;
            let mut w_scales_f16 = w_scales_f16;
            let mut lut16 = lut16;
            let mut x_f16 = x_f16;
            let mut y_f32 = y_f32;
            let mut args = [
                &mut w_qs as *mut _ as *mut c_void,
                &mut w_scales_f16 as *mut _ as *mut c_void,
                &mut lut16 as *mut _ as *mut c_void,
                &mut x_f16 as *mut _ as *mut c_void,
                &mut y_f32 as *mut _ as *mut c_void,
                &mut m as *mut _ as *mut c_void,
                &mut n as *mut _ as *mut c_void,
                &mut k as *mut _ as *mut c_void,
            ];
            return unsafe {
                launch(
                    wmma,
                    (n / 16) as u32,
                    ((m + 15) / 16) as u32,
                    32,
                    0,
                    stream,
                    &mut args,
                    "rdna4_iq4_gemm_wmma_f16",
                )
            };
        }
    }
    let mut use_vec16: c_int =
        if ((w_qs as usize) & 15) == 0 && (k & 31) == 0 {
            1
        } else {
            0
        };
    let mut w_qs = w_qs;
    let mut w_scales_f16 = w_scales_f16;
    let mut lut16 = lut16;
    let mut x_f16 = x_f16;
    let mut y_f32 = y_f32;
    let mut args = [
        &mut w_qs as *mut _ as *mut c_void,
        &mut w_scales_f16 as *mut _ as *mut c_void,
        &mut lut16 as *mut _ as *mut c_void,
        &mut x_f16 as *mut _ as *mut c_void,
        &mut y_f32 as *mut _ as *mut c_void,
        &mut m as *mut _ as *mut c_void,
        &mut n as *mut _ as *mut c_void,
        &mut k as *mut _ as *mut c_void,
        &mut use_vec16 as *mut _ as *mut c_void,
    ];
    unsafe {
        launch(
            ks.iq4_gemv_fma,
            ((n + 3) / 4) as u32,
            1,
            128,
            0,
            stream,
            &mut args,
            "rdna4_iq4_gemv_fma_f16",
        )
    }
}

/// Launch INT8 KV cache Flash-Decoding attention using WMMA on `gfx1201` when eligible.
pub unsafe fn launch_q8_kv_flash_decode_f16(
    q_f16: *const c_void,
    k_q8: *const c_void,
    k_scale_f16: *const c_void,
    v_q8: *const c_void,
    v_scale_f16: *const c_void,
    out_f32: *mut c_void,
    mut q_len: c_int,
    mut kv_len: c_int,
    mut num_q_heads: c_int,
    mut num_kv_heads: c_int,
    mut head_dim: c_int,
    mut sliding_window: c_int,
    mut sm_scale: f32,
    stream: ffi::hipStream_t,
) -> Result<(), BackendError> {
    if q_f16.is_null()
        || k_q8.is_null()
        || k_scale_f16.is_null()
        || v_q8.is_null()
        || v_scale_f16.is_null()
        || out_f32.is_null()
        || q_len <= 0
        || kv_len < q_len
        || num_q_heads <= 0
        || num_kv_heads <= 0
        || (num_q_heads % num_kv_heads) != 0
        || head_dim <= 0
        || head_dim > 256
    {
        return Err(BackendError::Runtime(
            "invalid args for launch_q8_kv_flash_decode_f16".into(),
        ));
    }
    let ks = kernels()?;
    let mut q_f16 = q_f16;
    let mut k_q8 = k_q8;
    let mut k_scale_f16 = k_scale_f16;
    let mut v_q8 = v_q8;
    let mut v_scale_f16 = v_scale_f16;
    let mut out_f32 = out_f32;
    let mut args = [
        &mut q_f16 as *mut _ as *mut c_void,
        &mut k_q8 as *mut _ as *mut c_void,
        &mut k_scale_f16 as *mut _ as *mut c_void,
        &mut v_q8 as *mut _ as *mut c_void,
        &mut v_scale_f16 as *mut _ as *mut c_void,
        &mut out_f32 as *mut _ as *mut c_void,
        &mut q_len as *mut _ as *mut c_void,
        &mut kv_len as *mut _ as *mut c_void,
        &mut num_q_heads as *mut _ as *mut c_void,
        &mut num_kv_heads as *mut _ as *mut c_void,
        &mut head_dim as *mut _ as *mut c_void,
        &mut sliding_window as *mut _ as *mut c_void,
        &mut sm_scale as *mut _ as *mut c_void,
    ];
    if (2..=16).contains(&q_len) && (head_dim % 16 == 0) && head_dim <= 128 {
        if let Some(wmma) = ks.q8_kv_wmma {
            return unsafe {
                launch(
                    wmma,
                    num_q_heads as u32,
                    1,
                    32,
                    0,
                    stream,
                    &mut args,
                    "rdna4_q8_kv_flash_decode_wmma_f16",
                )
            };
        }
    }
    unsafe {
        launch(
            ks.q8_kv_fma,
            num_q_heads as u32,
            q_len as u32,
            32,
            0,
            stream,
            &mut args,
            "rdna4_q8_kv_flash_decode_fma_f16",
        )
    }
}

/// Launch 4-bit KV cache Flash-Decoding attention using WMMA on `gfx1201` when eligible.
pub unsafe fn launch_q4_kv_flash_decode_f16(
    q_f16: *const c_void,
    k_q4: *const c_void,
    k_scale_f16: *const c_void,
    k_min_f16: *const c_void,
    v_q4: *const c_void,
    v_scale_f16: *const c_void,
    v_min_f16: *const c_void,
    out_f32: *mut c_void,
    mut q_len: c_int,
    mut kv_len: c_int,
    mut num_q_heads: c_int,
    mut num_kv_heads: c_int,
    mut head_dim: c_int,
    mut sliding_window: c_int,
    mut sm_scale: f32,
    stream: ffi::hipStream_t,
) -> Result<(), BackendError> {
    if q_f16.is_null()
        || k_q4.is_null()
        || k_scale_f16.is_null()
        || k_min_f16.is_null()
        || v_q4.is_null()
        || v_scale_f16.is_null()
        || v_min_f16.is_null()
        || out_f32.is_null()
        || q_len <= 0
        || kv_len < q_len
        || num_q_heads <= 0
        || num_kv_heads <= 0
        || (num_q_heads % num_kv_heads) != 0
        || head_dim <= 0
        || (head_dim & 1) != 0
        || head_dim > 256
    {
        return Err(BackendError::Runtime(
            "invalid args for launch_q4_kv_flash_decode_f16".into(),
        ));
    }
    let ks = kernels()?;
    let mut q_f16 = q_f16;
    let mut k_q4 = k_q4;
    let mut k_scale_f16 = k_scale_f16;
    let mut k_min_f16 = k_min_f16;
    let mut v_q4 = v_q4;
    let mut v_scale_f16 = v_scale_f16;
    let mut v_min_f16 = v_min_f16;
    let mut out_f32 = out_f32;
    let mut args = [
        &mut q_f16 as *mut _ as *mut c_void,
        &mut k_q4 as *mut _ as *mut c_void,
        &mut k_scale_f16 as *mut _ as *mut c_void,
        &mut k_min_f16 as *mut _ as *mut c_void,
        &mut v_q4 as *mut _ as *mut c_void,
        &mut v_scale_f16 as *mut _ as *mut c_void,
        &mut v_min_f16 as *mut _ as *mut c_void,
        &mut out_f32 as *mut _ as *mut c_void,
        &mut q_len as *mut _ as *mut c_void,
        &mut kv_len as *mut _ as *mut c_void,
        &mut num_q_heads as *mut _ as *mut c_void,
        &mut num_kv_heads as *mut _ as *mut c_void,
        &mut head_dim as *mut _ as *mut c_void,
        &mut sliding_window as *mut _ as *mut c_void,
        &mut sm_scale as *mut _ as *mut c_void,
    ];
    if (2..=16).contains(&q_len) && (head_dim % 16 == 0) && head_dim <= 128 {
        if let Some(wmma) = ks.q4_kv_wmma {
            return unsafe {
                launch(
                    wmma,
                    num_q_heads as u32,
                    1,
                    32,
                    0,
                    stream,
                    &mut args,
                    "rdna4_q4_kv_flash_decode_wmma_f16",
                )
            };
        }
    }
    unsafe {
        launch(
            ks.q4_kv_fma,
            num_q_heads as u32,
            q_len as u32,
            32,
            0,
            stream,
            &mut args,
            "rdna4_q4_kv_flash_decode_fma_f16",
        )
    }
}

/// Launch fused Wave32 Gated DeltaNet chunkwise recurrence (`chunk_len` in `1..=16`).
pub unsafe fn launch_deltanet_chunk_f32(
    state: *mut c_void,
    q: *const c_void,
    k: *const c_void,
    v: *const c_void,
    gate: *const c_void,
    beta: *const c_void,
    out: *mut c_void,
    mut chunk_len: c_int,
    mut num_heads: c_int,
    mut head_dim: c_int,
    stream: ffi::hipStream_t,
) -> Result<(), BackendError> {
    if state.is_null()
        || q.is_null()
        || k.is_null()
        || v.is_null()
        || gate.is_null()
        || beta.is_null()
        || out.is_null()
        || !(1..=MAX_DELTANET_CHUNK).contains(&chunk_len)
        || num_heads <= 0
        || head_dim <= 0
        || (head_dim & 31) != 0
    {
        return Err(BackendError::Runtime(
            "invalid args for launch_deltanet_chunk_f32".into(),
        ));
    }
    let ks = kernels()?;
    let mut state = state;
    let mut q = q;
    let mut k = k;
    let mut v = v;
    let mut gate = gate;
    let mut beta = beta;
    let mut out = out;
    if head_dim == 128 {
        let mut args = [
            &mut state as *mut _ as *mut c_void,
            &mut q as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut v as *mut _ as *mut c_void,
            &mut gate as *mut _ as *mut c_void,
            &mut beta as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut chunk_len as *mut _ as *mut c_void,
            &mut num_heads as *mut _ as *mut c_void,
        ];
        unsafe {
            launch(
                ks.deltanet_d128,
                num_heads as u32,
                1,
                256,
                0,
                stream,
                &mut args,
                "rdna4_deltanet_chunk_d128_f32",
            )
        }
    } else {
        let smem = (3 * (head_dim as usize) * std::mem::size_of::<f32>()) as u32;
        let mut args = [
            &mut state as *mut _ as *mut c_void,
            &mut q as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut v as *mut _ as *mut c_void,
            &mut gate as *mut _ as *mut c_void,
            &mut beta as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut chunk_len as *mut _ as *mut c_void,
            &mut num_heads as *mut _ as *mut c_void,
            &mut head_dim as *mut _ as *mut c_void,
        ];
        unsafe {
            launch(
                ks.deltanet_generic,
                num_heads as u32,
                1,
                128,
                smem,
                stream,
                &mut args,
                "rdna4_deltanet_chunk_generic_f32",
            )
        }
    }
}

/// Launch single-token Gated DeltaNet recurrence update (`chunk_len = 1`).
pub unsafe fn launch_deltanet_step_f32(
    state: *mut c_void,
    q: *const c_void,
    k: *const c_void,
    v: *const c_void,
    gate: *const c_void,
    beta: *const c_void,
    out: *mut c_void,
    num_heads: c_int,
    head_dim: c_int,
    stream: ffi::hipStream_t,
) -> Result<(), BackendError> {
    unsafe {
        launch_deltanet_chunk_f32(
            state, q, k, v, gate, beta, out, 1, num_heads, head_dim, stream,
        )
    }
}

/// Launch fused two-stage INT8 `lm_head` GEMV + Top-K selection using explicit scratch buffers.
pub unsafe fn launch_lm_head_q8_topk(
    w_q8: *const c_void,
    w_scale_f16: *const c_void,
    x_f16: *const c_void,
    cand_ids_scratch: *mut c_void,
    cand_vals_scratch: *mut c_void,
    out_ids: *mut c_void,
    out_logits: *mut c_void,
    mut vocab_size: c_int,
    mut hidden_dim: c_int,
    mut top_k: c_int,
    stream: ffi::hipStream_t,
) -> Result<(), BackendError> {
    if w_q8.is_null()
        || w_scale_f16.is_null()
        || x_f16.is_null()
        || cand_ids_scratch.is_null()
        || cand_vals_scratch.is_null()
        || out_ids.is_null()
        || out_logits.is_null()
        || vocab_size <= 0
        || hidden_dim <= 0
        || !(1..=MAX_TOP_K).contains(&top_k)
    {
        return Err(BackendError::Runtime(
            "invalid args for launch_lm_head_q8_topk".into(),
        ));
    }
    let ks = kernels()?;
    let nblk = ((vocab_size + 7) / 8).clamp(1, LM_HEAD_MAX_BLOCKS);
    let mut total_cands: c_int = nblk * top_k;
    let mut w_q8 = w_q8;
    let mut w_scale_f16 = w_scale_f16;
    let mut x_f16 = x_f16;
    let mut cand_ids_s1 = cand_ids_scratch;
    let mut cand_vals_s1 = cand_vals_scratch;
    let mut args1 = [
        &mut w_q8 as *mut _ as *mut c_void,
        &mut w_scale_f16 as *mut _ as *mut c_void,
        &mut x_f16 as *mut _ as *mut c_void,
        &mut cand_ids_s1 as *mut _ as *mut c_void,
        &mut cand_vals_s1 as *mut _ as *mut c_void,
        &mut vocab_size as *mut _ as *mut c_void,
        &mut hidden_dim as *mut _ as *mut c_void,
        &mut top_k as *mut _ as *mut c_void,
    ];
    unsafe {
        launch(
            ks.lm_head_stage1,
            nblk as u32,
            1,
            256,
            0,
            stream,
            &mut args1,
            "rdna4_lm_head_stage1_q8",
        )?;
    }

    let mut cand_ids_s2: *const c_void = cand_ids_scratch;
    let mut cand_vals_s2: *const c_void = cand_vals_scratch;
    let mut out_ids = out_ids;
    let mut out_logits = out_logits;
    let mut args2 = [
        &mut cand_ids_s2 as *mut _ as *mut c_void,
        &mut cand_vals_s2 as *mut _ as *mut c_void,
        &mut out_ids as *mut _ as *mut c_void,
        &mut out_logits as *mut _ as *mut c_void,
        &mut total_cands as *mut _ as *mut c_void,
        &mut top_k as *mut _ as *mut c_void,
    ];
    unsafe {
        launch(
            ks.lm_head_stage2,
            1,
            1,
            256,
            0,
            stream,
            &mut args2,
            "rdna4_lm_head_stage2_topk",
        )
    }
}

/// Launch DFlash-2 masked tree rejection verification on the GPU (`num_nodes` in `1..=16`).
pub unsafe fn launch_dflash2_verify_tree(
    draft_tokens: *const c_void,
    parent_idx: *const c_void,
    target_argmax: *const c_void,
    target_probs: *const c_void,
    draft_probs: *const c_void,
    rand_u: *const c_void,
    out_accepted_tokens: *mut c_void,
    out_accepted_len: *mut c_void,
    mut num_nodes: c_int,
    mut greedy: c_int,
    stream: ffi::hipStream_t,
) -> Result<(), BackendError> {
    if draft_tokens.is_null()
        || parent_idx.is_null()
        || target_argmax.is_null()
        || out_accepted_tokens.is_null()
        || out_accepted_len.is_null()
        || (greedy == 0 && (target_probs.is_null() || draft_probs.is_null() || rand_u.is_null()))
        || !(1..=MAX_TREE_NODES).contains(&num_nodes)
    {
        return Err(BackendError::Runtime(
            "invalid args for launch_dflash2_verify_tree".into(),
        ));
    }
    let ks = kernels()?;
    let mut draft_tokens = draft_tokens;
    let mut parent_idx = parent_idx;
    let mut target_argmax = target_argmax;
    let mut target_probs = target_probs;
    let mut draft_probs = draft_probs;
    let mut rand_u = rand_u;
    let mut out_accepted_tokens = out_accepted_tokens;
    let mut out_accepted_len = out_accepted_len;
    let mut args = [
        &mut draft_tokens as *mut _ as *mut c_void,
        &mut parent_idx as *mut _ as *mut c_void,
        &mut target_argmax as *mut _ as *mut c_void,
        &mut target_probs as *mut _ as *mut c_void,
        &mut draft_probs as *mut _ as *mut c_void,
        &mut rand_u as *mut _ as *mut c_void,
        &mut out_accepted_tokens as *mut _ as *mut c_void,
        &mut out_accepted_len as *mut _ as *mut c_void,
        &mut num_nodes as *mut _ as *mut c_void,
        &mut greedy as *mut _ as *mut c_void,
    ];
    unsafe {
        launch(
            ks.dflash2_verify,
            1,
            1,
            32,
            0,
            stream,
            &mut args,
            "rdna4_dflash2_verify_tree_kernel",
        )
    }
}

/// Launch Cody-Waite FP64 range-reduced NeoX RoPE in place on `[num_tokens, num_heads, head_dim]`.
pub unsafe fn launch_rope_fp64(
    qk: *mut c_void,
    positions: *const c_void,
    mut num_tokens: c_int,
    mut num_heads: c_int,
    mut head_dim: c_int,
    mut rope_theta: f64,
    mut freq_scale: f64,
    stream: ffi::hipStream_t,
) -> Result<(), BackendError> {
    if qk.is_null() || positions.is_null() || num_tokens < 0 || num_heads < 0 || head_dim < 0 || (head_dim & 1) != 0 {
        return Err(BackendError::Runtime("invalid args for launch_rope_fp64".into()));
    }
    if num_tokens == 0 || num_heads == 0 || head_dim == 0 {
        return Ok(());
    }
    let ks = kernels()?;
    let total = (num_tokens as i64) * (num_heads as i64) * ((head_dim >> 1) as i64);
    let blks = ((total + 255) / 256).clamp(1, 65535) as u32;
    let mut qk = qk;
    let mut positions = positions;
    let mut args = [
        &mut qk as *mut _ as *mut c_void,
        &mut positions as *mut _ as *mut c_void,
        &mut num_tokens as *mut _ as *mut c_void,
        &mut num_heads as *mut _ as *mut c_void,
        &mut head_dim as *mut _ as *mut c_void,
        &mut rope_theta as *mut _ as *mut c_void,
        &mut freq_scale as *mut _ as *mut c_void,
    ];
    unsafe {
        launch(
            ks.rope_fp64,
            blks,
            1,
            256,
            0,
            stream,
            &mut args,
            "rdna4_rope_fp64_kernel",
        )
    }
}

/// Launch fused sandwich RMSNorm + in-place residual add + per-128 symmetric INT8 quant.
pub unsafe fn launch_sandwich_rmsnorm_quant_i8(
    x: *const c_void,
    residual: *mut c_void,
    w_post: *const c_void,
    w_norm: *const c_void,
    q_out: *mut c_void,
    scales_out: *mut c_void,
    mut rows: c_int,
    mut hidden: c_int,
    mut eps_post: f32,
    mut eps_norm: f32,
    stream: ffi::hipStream_t,
) -> Result<(), BackendError> {
    if x.is_null()
        || residual.is_null()
        || w_post.is_null()
        || w_norm.is_null()
        || q_out.is_null()
        || scales_out.is_null()
        || rows < 0
        || hidden < 0
    {
        return Err(BackendError::Runtime(
            "invalid args for launch_sandwich_rmsnorm_quant_i8".into(),
        ));
    }
    if rows == 0 || hidden == 0 {
        return Ok(());
    }
    let ks = kernels()?;
    let mut x = x;
    let mut residual = residual;
    let mut w_post = w_post;
    let mut w_norm = w_norm;
    let mut q_out = q_out;
    let mut scales_out = scales_out;
    let mut args = [
        &mut x as *mut _ as *mut c_void,
        &mut residual as *mut _ as *mut c_void,
        &mut w_post as *mut _ as *mut c_void,
        &mut w_norm as *mut _ as *mut c_void,
        &mut q_out as *mut _ as *mut c_void,
        &mut scales_out as *mut _ as *mut c_void,
        &mut rows as *mut _ as *mut c_void,
        &mut hidden as *mut _ as *mut c_void,
        &mut eps_post as *mut _ as *mut c_void,
        &mut eps_norm as *mut _ as *mut c_void,
    ];
    unsafe {
        launch(
            ks.sandwich_rmsnorm_quant_i8,
            rows as u32,
            1,
            256,
            0,
            stream,
            &mut args,
            "rdna4_sandwich_rmsnorm_quant_i8",
        )
    }
}

/// Launch single-pass fused SwiGLU + per-128 symmetric INT8 quant.
pub unsafe fn launch_swiglu_quant_i8(
    gate: *const c_void,
    up: *const c_void,
    q_out: *mut c_void,
    scales_out: *mut c_void,
    mut rows: c_int,
    mut inter: c_int,
    stream: ffi::hipStream_t,
) -> Result<(), BackendError> {
    if gate.is_null()
        || up.is_null()
        || q_out.is_null()
        || scales_out.is_null()
        || rows < 0
        || inter < 0
    {
        return Err(BackendError::Runtime(
            "invalid args for launch_swiglu_quant_i8".into(),
        ));
    }
    if rows == 0 || inter == 0 {
        return Ok(());
    }
    let ks = kernels()?;
    let num_groups = (inter + 127) / 128;
    let gx = ((num_groups + 7) / 8).max(1) as u32;
    let mut gate = gate;
    let mut up = up;
    let mut q_out = q_out;
    let mut scales_out = scales_out;
    let mut args = [
        &mut gate as *mut _ as *mut c_void,
        &mut up as *mut _ as *mut c_void,
        &mut q_out as *mut _ as *mut c_void,
        &mut scales_out as *mut _ as *mut c_void,
        &mut rows as *mut _ as *mut c_void,
        &mut inter as *mut _ as *mut c_void,
    ];
    unsafe {
        launch(
            ks.swiglu_quant_i8,
            gx,
            rows as u32,
            256,
            0,
            stream,
            &mut args,
            "rdna4_swiglu_quant_i8",
        )
    }
}


/// Launch stateless Wave32 W8A8 DOT4 GEMV/small-M GEMM (`y = x * W^T`, per-128 int8 groups).
pub unsafe fn launch_w8a8_gemv_i8(
    w_q8: *const c_void,
    w_scales: *const c_void,
    x_q8: *const c_void,
    x_scales: *const c_void,
    y_out: *mut c_void,
    mut m: c_int,
    mut n: c_int,
    mut k: c_int,
    stream: ffi::hipStream_t,
) -> Result<(), BackendError> {
    if w_q8.is_null()
        || w_scales.is_null()
        || x_q8.is_null()
        || x_scales.is_null()
        || y_out.is_null()
        || m < 0
        || n < 0
        || k < 0
    {
        return Err(BackendError::Runtime(
            "invalid args for launch_w8a8_gemv_i8".into(),
        ));
    }
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    let ks = kernels()?;
    let gx = ((n + 15) / 16).max(1) as u32;
    let gy = m as u32;
    let mut w_q8 = w_q8;
    let mut w_scales = w_scales;
    let mut x_q8 = x_q8;
    let mut x_scales = x_scales;
    let mut y_out = y_out;
    let mut args = [
        &mut w_q8 as *mut _ as *mut c_void,
        &mut w_scales as *mut _ as *mut c_void,
        &mut x_q8 as *mut _ as *mut c_void,
        &mut x_scales as *mut _ as *mut c_void,
        &mut y_out as *mut _ as *mut c_void,
        &mut m as *mut _ as *mut c_void,
        &mut n as *mut _ as *mut c_void,
        &mut k as *mut _ as *mut c_void,
    ];
    unsafe {
        launch(
            ks.w8a8_gemv_i8,
            gx,
            gy,
            256,
            0,
            stream,
            &mut args,
            "rdna4_w8a8_gemv_i8",
        )
    }
}


#[cfg(test)]

mod tests {
    use super::*;
    use std::sync::Mutex;

    static GPU_LOCK: Mutex<()> = Mutex::new(());

    struct DevBuf {
        ptr: *mut c_void,
        bytes: usize,
    }

    impl DevBuf {
        fn upload<T>(slice: &[T]) -> Result<Self, BackendError> {
            let bytes = std::mem::size_of_val(slice);
            let mut ptr: *mut c_void = std::ptr::null_mut();
            chk(unsafe { ffi::hipMalloc(&mut ptr, bytes.max(1)) }, "hipMalloc")?;
            if bytes > 0 {
                chk(
                    unsafe {
                        ffi::hipMemcpy(
                            ptr,
                            slice.as_ptr() as *const c_void,
                            bytes,
                            ffi::HIP_MEMCPY_HOST_TO_DEVICE,
                        )
                    },
                    "hipMemcpy(H2D)",
                )?;
            }
            Ok(Self { ptr, bytes })
        }

        fn zeros(bytes: usize) -> Result<Self, BackendError> {
            let mut ptr: *mut c_void = std::ptr::null_mut();
            chk(unsafe { ffi::hipMalloc(&mut ptr, bytes.max(1)) }, "hipMalloc")?;
            Ok(Self { ptr, bytes })
        }

        fn download<T: Copy + Default>(&self, count: usize) -> Result<Vec<T>, BackendError> {
            let mut out = vec![T::default(); count];
            let bytes = count * std::mem::size_of::<T>();
            assert!(bytes <= self.bytes);
            if bytes > 0 {
                chk(
                    unsafe {
                        ffi::hipMemcpy(
                            out.as_mut_ptr() as *mut c_void,
                            self.ptr,
                            bytes,
                            ffi::HIP_MEMCPY_DEVICE_TO_HOST,
                        )
                    },
                    "hipMemcpy(D2H)",
                )?;
            }
            Ok(out)
        }
    }

    impl Drop for DevBuf {
        fn drop(&mut self) {
            unsafe {
                if !self.ptr.is_null() {
                    let _ = ffi::hipFree(self.ptr);
                }
            }
        }
    }

    fn has_gpu() -> bool {
        if !kernels_present() {
            return false;
        }
        let mut count: c_int = 0;
        let e = unsafe { ffi::hipGetDeviceCount(&mut count) };
        e == 0 && count > 0
    }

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

    fn sync_gpu() {
        chk(unsafe { ffi::hipDeviceSynchronize() }, "hipDeviceSynchronize").unwrap();
    }

    #[test]
    fn deltanet_step_d128_parity() {
        let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if !has_gpu() {
            eprintln!("skipping deltanet_step_d128_parity: no GPU/code object");
            return;
        }
        let num_heads = 4usize;
        let head_dim = 128usize;
        let mut state: Vec<f32> = (0..num_heads * head_dim * head_dim)
            .map(|i| (((i * 13 + 7) % 97) as f32 - 48.0) * 0.002)
            .collect();
        let q: Vec<f32> = (0..num_heads * head_dim)
            .map(|i| (((i * 17 + 3) % 53) as f32 - 26.0) * 0.01)
            .collect();
        let k: Vec<f32> = (0..num_heads * head_dim)
            .map(|i| (((i * 23 + 11) % 61) as f32 - 30.0) * 0.01)
            .collect();
        let v: Vec<f32> = (0..num_heads * head_dim)
            .map(|i| (((i * 29 + 5) % 47) as f32 - 23.0) * 0.01)
            .collect();
        let gate = vec![0.95_f32; num_heads];
        let beta = vec![0.35_f32; num_heads];

        // CPU reference
        let mut ref_state = state.clone();
        let mut ref_out = vec![0.0_f32; num_heads * head_dim];
        for h in 0..num_heads {
            let sbase = h * head_dim * head_dim;
            let vbase = h * head_dim;
            for i in 0..head_dim {
                let mut vp = 0.0_f32;
                for j in 0..head_dim {
                    let s = ref_state[sbase + i * head_dim + j] * gate[h];
                    ref_state[sbase + i * head_dim + j] = s;
                    vp += s * k[vbase + j];
                }
                let delta = beta[h] * (v[vbase + i] - vp);
                let mut o = 0.0_f32;
                for j in 0..head_dim {
                    let s = ref_state[sbase + i * head_dim + j] + delta * k[vbase + j];
                    ref_state[sbase + i * head_dim + j] = s;
                    o += s * q[vbase + j];
                }
                ref_out[vbase + i] = o;
            }
        }

        let d_state = DevBuf::upload(&state).unwrap();
        let d_q = DevBuf::upload(&q).unwrap();
        let d_k = DevBuf::upload(&k).unwrap();
        let d_v = DevBuf::upload(&v).unwrap();
        let d_g = DevBuf::upload(&gate).unwrap();
        let d_b = DevBuf::upload(&beta).unwrap();
        let d_out = DevBuf::zeros(ref_out.len() * 4).unwrap();
        unsafe {
            launch_deltanet_step_f32(
                d_state.ptr,
                d_q.ptr,
                d_k.ptr,
                d_v.ptr,
                d_g.ptr,
                d_b.ptr,
                d_out.ptr,
                num_heads as c_int,
                head_dim as c_int,
                std::ptr::null_mut(),
            )
            .unwrap();
        }
        sync_gpu();
        let got_out: Vec<f32> = d_out.download(ref_out.len()).unwrap();
        let got_state: Vec<f32> = d_state.download(state.len()).unwrap();
        let max_o = ref_out
            .iter()
            .zip(&got_out)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let max_s = ref_state
            .iter()
            .zip(&got_state)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        state.clear();
        println!("deltanet_step_d128_parity: max_out_err={max_o:.3e} max_state_err={max_s:.3e}");
        assert!(max_o < 1e-4, "max_out_err={max_o}");
        assert!(max_s < 1e-4, "max_state_err={max_s}");
    }

    #[test]
    fn rope_fp64_500k_parity() {
        let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if !has_gpu() {
            eprintln!("skipping rope_fp64_500k_parity: no GPU/code object");
            return;
        }
        let num_tokens = 2usize;
        let num_heads = 4usize;
        let head_dim = 128usize;
        let positions = vec![500_000_i32, 500_001_i32];
        let theta = 500_000.0_f64;
        let scale = 1.0_f64;
        let qk: Vec<f32> = (0..num_tokens * num_heads * head_dim)
            .map(|i| (((i * 31 + 13) % 101) as f32 - 50.0) * 0.02)
            .collect();

        let mut ref_qk = qk.clone();
        let half = head_dim / 2;
        for t in 0..num_tokens {
            for h in 0..num_heads {
                let base = (t * num_heads + h) * head_dim;
                for d in 0..half {
                    let inv_freq = 1.0_f64 / theta.powf((2.0 * d as f64) / head_dim as f64);
                    let angle = (positions[t] as f64 * scale) * inv_freq;
                    let (s, c) = angle.sin_cos();
                    let x0 = ref_qk[base + d] as f64;
                    let x1 = ref_qk[base + d + half] as f64;
                    ref_qk[base + d] = (x0 * c - x1 * s) as f32;
                    ref_qk[base + d + half] = (x0 * s + x1 * c) as f32;
                }
            }
        }

        let d_qk = DevBuf::upload(&qk).unwrap();
        let d_pos = DevBuf::upload(&positions).unwrap();
        unsafe {
            launch_rope_fp64(
                d_qk.ptr,
                d_pos.ptr,
                num_tokens as c_int,
                num_heads as c_int,
                head_dim as c_int,
                theta,
                scale,
                std::ptr::null_mut(),
            )
            .unwrap();
        }
        sync_gpu();
        let got: Vec<f32> = d_qk.download(qk.len()).unwrap();
        let max_err = ref_qk
            .iter()
            .zip(&got)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        println!("rope_fp64_500k_parity: max_err={max_err:.3e}");
        assert!(max_err < 1e-5, "max_err={max_err}");
    }

    #[test]
    fn q4k_gemv_f16_parity() {
        let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if !has_gpu() {
            eprintln!("skipping q4k_gemv_f16_parity: no GPU/code object");
            return;
        }
        let n = 32usize;
        let k = 128usize;
        let nblk = k / 32;
        let w_qs: Vec<u8> = (0..n * (k / 2)).map(|i| ((i * 37 + 19) & 0xFF) as u8).collect();
        let w_scales: Vec<u16> = (0..n * nblk)
            .map(|i| f32_to_f16_bits(0.05 + (i % 7) as f32 * 0.01))
            .collect();
        let w_mins: Vec<u16> = (0..n * nblk)
            .map(|i| f32_to_f16_bits(0.2 + (i % 5) as f32 * 0.02))
            .collect();

        for &m in &[1usize, 4usize] {
            let x: Vec<u16> = (0..m * k)
                .map(|i| f32_to_f16_bits((((i * 19 + 3) % 41) as f32 - 20.0) * 0.05))
                .collect();
            let mut ref_y = vec![0.0_f32; m * n];
            for mi in 0..m {
                for ni in 0..n {
                    let mut acc = 0.0_f32;
                    for ki in 0..k {
                        let b = w_qs[ni * (k / 2) + (ki / 2)];
                        let nib = if (ki & 1) == 0 { b & 0x0F } else { (b >> 4) & 0x0F };
                        let s = f16_bits_to_f32(w_scales[ni * nblk + ki / 32]);
                        let mn = f16_bits_to_f32(w_mins[ni * nblk + ki / 32]);
                        let w = s * (nib as f32) - mn;
                        acc += w * f16_bits_to_f32(x[mi * k + ki]);
                    }
                    ref_y[mi * n + ni] = acc;
                }
            }

            let d_w = DevBuf::upload(&w_qs).unwrap();
            let d_s = DevBuf::upload(&w_scales).unwrap();
            let d_m = DevBuf::upload(&w_mins).unwrap();
            let d_x = DevBuf::upload(&x).unwrap();
            let d_y = DevBuf::zeros(m * n * 4).unwrap();
            unsafe {
                launch_q4k_gemv_f16(
                    d_w.ptr,
                    d_s.ptr,
                    d_m.ptr,
                    d_x.ptr,
                    d_y.ptr,
                    m as c_int,
                    n as c_int,
                    k as c_int,
                    std::ptr::null_mut(),
                )
                .unwrap();
            }
            sync_gpu();
            let got: Vec<f32> = d_y.download(m * n).unwrap();
            let max_err = ref_y
                .iter()
                .zip(&got)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            println!("q4k_gemv_f16_parity(M={m}, wmma={}): max_err={max_err:.3e}", has_wmma_kernels() && m >= 2);
            assert!(max_err < 1e-2, "M={m} max_err={max_err}");
        }
    }

    #[test]
    fn q8_kv_flash_decode_f16_parity() {
        let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if !has_gpu() {
            eprintln!("skipping q8_kv_flash_decode_f16_parity: no GPU/code object");
            return;
        }
        let kv_len = 48usize;
        let num_q_heads = 4usize;
        let num_kv_heads = 2usize;
        let head_dim = 64usize;
        let sm_scale = 1.0_f32 / (head_dim as f32).sqrt();
        let k_q8: Vec<i8> = (0..kv_len * num_kv_heads * head_dim)
            .map(|i| (((i * 17 + 5) % 63) as i32 - 31) as i8)
            .collect();
        let v_q8: Vec<i8> = (0..kv_len * num_kv_heads * head_dim)
            .map(|i| (((i * 23 + 9) % 63) as i32 - 31) as i8)
            .collect();
        let k_scale: Vec<u16> = vec![f32_to_f16_bits(0.02); kv_len * num_kv_heads];
        let v_scale: Vec<u16> = vec![f32_to_f16_bits(0.025); kv_len * num_kv_heads];

        for &q_len in &[1usize, 4usize] {
            let q_f16: Vec<u16> = (0..q_len * num_q_heads * head_dim)
                .map(|i| f32_to_f16_bits((((i * 13 + 1) % 31) as f32 - 15.0) * 0.05))
                .collect();
            let mut ref_out = vec![0.0_f32; q_len * num_q_heads * head_dim];
            for qi in 0..q_len {
                let q_pos = kv_len - q_len + qi;
                for qh in 0..num_q_heads {
                    let kvh = qh / (num_q_heads / num_kv_heads);
                    let qbase = (qi * num_q_heads + qh) * head_dim;
                    let mut scores = Vec::with_capacity(q_pos + 1);
                    let mut max_s = f32::NEG_INFINITY;
                    for t in 0..=q_pos {
                        let kbase = (t * num_kv_heads + kvh) * head_dim;
                        let ks = f16_bits_to_f32(k_scale[t * num_kv_heads + kvh]);
                        let mut dot = 0.0_f32;
                        for d in 0..head_dim {
                            dot += f16_bits_to_f32(q_f16[qbase + d]) * (k_q8[kbase + d] as f32 * ks);
                        }
                        let sc = dot * sm_scale;
                        max_s = max_s.max(sc);
                        scores.push(sc);
                    }
                    let exps: Vec<f32> = scores.iter().map(|s| (s - max_s).exp()).collect();
                    let sum: f32 = exps.iter().sum();
                    for d in 0..head_dim {
                        let mut acc = 0.0_f32;
                        for t in 0..=q_pos {
                            let vbase = (t * num_kv_heads + kvh) * head_dim;
                            let vs = f16_bits_to_f32(v_scale[t * num_kv_heads + kvh]);
                            acc += (exps[t] / sum) * (v_q8[vbase + d] as f32 * vs);
                        }
                        ref_out[qbase + d] = acc;
                    }
                }
            }

            let d_q = DevBuf::upload(&q_f16).unwrap();
            let d_k = DevBuf::upload(&k_q8).unwrap();
            let d_ks = DevBuf::upload(&k_scale).unwrap();
            let d_v = DevBuf::upload(&v_q8).unwrap();
            let d_vs = DevBuf::upload(&v_scale).unwrap();
            let d_o = DevBuf::zeros(ref_out.len() * 4).unwrap();
            unsafe {
                launch_q8_kv_flash_decode_f16(
                    d_q.ptr,
                    d_k.ptr,
                    d_ks.ptr,
                    d_v.ptr,
                    d_vs.ptr,
                    d_o.ptr,
                    q_len as c_int,
                    kv_len as c_int,
                    num_q_heads as c_int,
                    num_kv_heads as c_int,
                    head_dim as c_int,
                    0,
                    sm_scale,
                    std::ptr::null_mut(),
                )
                .unwrap();
            }
            sync_gpu();
            let got: Vec<f32> = d_o.download(ref_out.len()).unwrap();
            let max_err = ref_out
                .iter()
                .zip(&got)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            println!("q8_kv_flash_decode_f16_parity(q_len={q_len}, wmma={}): max_err={max_err:.3e}", has_wmma_kernels() && q_len >= 2);
            assert!(max_err < 1e-2, "q_len={q_len} max_err={max_err}");
        }
    }

    #[test]
    fn dflash2_verify_tree_parity() {
        let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if !has_gpu() {
            eprintln!("skipping dflash2_verify_tree_parity: no GPU/code object");
            return;
        }
        // 1 + 10 + 4 = 15-node tree with deepest valid chain: 0 -> 3 -> 12
        let parent_idx: Vec<i32> = vec![-1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 3, 3, 5];
        let draft_tokens: Vec<i32> = vec![100, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24];
        let mut target_argmax = vec![999_i32; 15];
        target_argmax[0] = 13; // accepts node 3
        target_argmax[3] = 22; // accepts node 12
        target_argmax[12] = 777; // bonus token

        let d_draft = DevBuf::upload(&draft_tokens).unwrap();
        let d_par = DevBuf::upload(&parent_idx).unwrap();
        let d_arg = DevBuf::upload(&target_argmax).unwrap();
        let d_out_toks = DevBuf::zeros(16 * 4).unwrap();
        let d_out_len = DevBuf::zeros(4).unwrap();
        unsafe {
            launch_dflash2_verify_tree(
                d_draft.ptr,
                d_par.ptr,
                d_arg.ptr,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                d_out_toks.ptr,
                d_out_len.ptr,
                15,
                1,
                std::ptr::null_mut(),
            )
            .unwrap();
        }
        sync_gpu();
        let got_len: Vec<i32> = d_out_len.download(1).unwrap();
        let got_toks: Vec<i32> = d_out_toks.download(got_len[0] as usize).unwrap();
        println!("dflash2_verify_tree_parity: len={} toks={got_toks:?}", got_len[0]);
        assert_eq!(got_len[0], 3);
        assert_eq!(got_toks, vec![13, 22, 777]);
    }

    #[test]
    fn lm_head_q8_topk_parity() {
        let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if !has_gpu() {
            eprintln!("skipping lm_head_q8_topk_parity: no GPU/code object");
            return;
        }
        let vocab = 128usize;
        let hidden = 64usize;
        let top_k = 5usize;
        let w_q8: Vec<i8> = (0..vocab * hidden)
            .map(|i| (((i * 29 + 7) % 127) as i32 - 63) as i8)
            .collect();
        let w_scale: Vec<u16> = (0..vocab)
            .map(|v| f32_to_f16_bits(0.01 + (v % 11) as f32 * 0.002))
            .collect();
        let x_f16: Vec<u16> = (0..hidden)
            .map(|i| f32_to_f16_bits((((i * 11 + 3) % 29) as f32 - 14.0) * 0.05))
            .collect();

        let mut logits: Vec<(i32, f32)> = (0..vocab)
            .map(|v| {
                let mut dot = 0.0_f32;
                for c in 0..hidden {
                    dot += (w_q8[v * hidden + c] as f32) * f16_bits_to_f32(x_f16[c]);
                }
                (v as i32, dot * f16_bits_to_f32(w_scale[v]))
            })
            .collect();
        logits.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let expected = &logits[..top_k];

        let scratch = LmHeadScratch::new(top_k as i32).unwrap();
        let d_w = DevBuf::upload(&w_q8).unwrap();
        let d_s = DevBuf::upload(&w_scale).unwrap();
        let d_x = DevBuf::upload(&x_f16).unwrap();
        let d_out_ids = DevBuf::zeros(top_k * 4).unwrap();
        let d_out_vals = DevBuf::zeros(top_k * 4).unwrap();
        unsafe {
            launch_lm_head_q8_topk(
                d_w.ptr,
                d_s.ptr,
                d_x.ptr,
                scratch.cand_ids_ptr(),
                scratch.cand_vals_ptr(),
                d_out_ids.ptr,
                d_out_vals.ptr,
                vocab as c_int,
                hidden as c_int,
                top_k as c_int,
                std::ptr::null_mut(),
            )
            .unwrap();
        }
        sync_gpu();
        let got_ids: Vec<i32> = d_out_ids.download(top_k).unwrap();
        let got_vals: Vec<f32> = d_out_vals.download(top_k).unwrap();
        for i in 0..top_k {
            assert_eq!(got_ids[i], expected[i].0, "rank {i} id mismatch");
            let err = (got_vals[i] - expected[i].1).abs();
            assert!(err < 1e-2, "rank {i} logit err={err}");
        }
        println!("lm_head_q8_topk_parity: exact top-{top_k} match ids={got_ids:?}");
    }

    #[test]
    fn sandwich_rmsnorm_quant_i8_parity() {
        let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if !has_gpu() {
            eprintln!("skipping sandwich_rmsnorm_quant_i8_parity: no GPU/code object");
            return;
        }
        for &(rows, hidden) in &[(4usize, 256usize), (2usize, 130usize)] {
            let ngrp = (hidden + 127) / 128;
            let x: Vec<f32> = (0..rows * hidden)
                .map(|i| (((i * 29 + 7) % 101) as f32 - 50.0) * 0.03)
                .collect();
            let residual_init: Vec<f32> = (0..rows * hidden)
                .map(|i| (((i * 17 + 3) % 83) as f32 - 41.0) * 0.02)
                .collect();
            let w_post: Vec<f32> = (0..hidden)
                .map(|i| 0.8 + ((i % 13) as f32) * 0.04)
                .collect();
            let w_norm: Vec<f32> = (0..hidden)
                .map(|i| 0.9 + ((i % 11) as f32) * 0.03)
                .collect();
            let eps_post = 1e-6_f32;
            let eps_norm = 1e-5_f32;

            let mut ref_res = residual_init.clone();
            let mut ref_q = vec![0_i8; rows * hidden];
            let mut ref_s = vec![0.0_f32; rows * ngrp];
            super::super::rdna4_cpu::sandwich_rmsnorm_quant_i8(
                &x,
                &mut ref_res,
                &w_post,
                &w_norm,
                &mut ref_q,
                &mut ref_s,
                rows,
                hidden,
                eps_post,
                eps_norm,
            )
            .unwrap();

            let d_x = DevBuf::upload(&x).unwrap();
            let d_res = DevBuf::upload(&residual_init).unwrap();
            let d_wp = DevBuf::upload(&w_post).unwrap();
            let d_wn = DevBuf::upload(&w_norm).unwrap();
            let d_q = DevBuf::zeros(rows * hidden).unwrap();
            let d_s = DevBuf::zeros(rows * ngrp * 4).unwrap();
            unsafe {
                launch_sandwich_rmsnorm_quant_i8(
                    d_x.ptr,
                    d_res.ptr,
                    d_wp.ptr,
                    d_wn.ptr,
                    d_q.ptr,
                    d_s.ptr,
                    rows as c_int,
                    hidden as c_int,
                    eps_post,
                    eps_norm,
                    std::ptr::null_mut(),
                )
                .unwrap();
            }
            sync_gpu();
            let got_res: Vec<f32> = d_res.download(rows * hidden).unwrap();
            let got_q: Vec<i8> = d_q.download(rows * hidden).unwrap();
            let got_s: Vec<f32> = d_s.download(rows * ngrp).unwrap();

            let res_err = ref_res
                .iter()
                .zip(&got_res)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            let scale_err = ref_s
                .iter()
                .zip(&got_s)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            let q_diff = ref_q
                .iter()
                .zip(&got_q)
                .map(|(&a, &b)| (a as i32 - b as i32).abs())
                .max()
                .unwrap_or(0);
            println!("sandwich_rmsnorm_quant_i8_parity({rows}x{hidden}): res_err={res_err:.3e} scale_err={scale_err:.3e} q_diff={q_diff}");
            assert!(res_err < 1e-4, "res_err={res_err}");
            assert!(scale_err < 1e-5, "scale_err={scale_err}");
            assert!(q_diff <= 1, "q_diff={q_diff}");
        }
    }

    #[test]
    fn swiglu_quant_i8_parity() {
        let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if !has_gpu() {
            eprintln!("skipping swiglu_quant_i8_parity: no GPU/code object");
            return;
        }
        for &(rows, inter) in &[(4usize, 512usize), (2usize, 260usize)] {
            let ngrp = (inter + 127) / 128;
            let gate: Vec<f32> = (0..rows * inter)
                .map(|i| (((i * 31 + 5) % 97) as f32 - 48.0) * 0.06)
                .collect();
            let up: Vec<f32> = (0..rows * inter)
                .map(|i| (((i * 19 + 11) % 89) as f32 - 44.0) * 0.05)
                .collect();

            let mut ref_q = vec![0_i8; rows * inter];
            let mut ref_s = vec![0.0_f32; rows * ngrp];
            super::super::rdna4_cpu::swiglu_quant_i8(
                &gate,
                &up,
                &mut ref_q,
                &mut ref_s,
                rows,
                inter,
            )
            .unwrap();

            let d_g = DevBuf::upload(&gate).unwrap();
            let d_u = DevBuf::upload(&up).unwrap();
            let d_q = DevBuf::zeros(rows * inter).unwrap();
            let d_s = DevBuf::zeros(rows * ngrp * 4).unwrap();
            unsafe {
                launch_swiglu_quant_i8(
                    d_g.ptr,
                    d_u.ptr,
                    d_q.ptr,
                    d_s.ptr,
                    rows as c_int,
                    inter as c_int,
                    std::ptr::null_mut(),
                )
                .unwrap();
            }
            sync_gpu();
            let got_q: Vec<i8> = d_q.download(rows * inter).unwrap();
            let got_s: Vec<f32> = d_s.download(rows * ngrp).unwrap();

            let scale_err = ref_s
                .iter()
                .zip(&got_s)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            let q_diff = ref_q
                .iter()
                .zip(&got_q)
                .map(|(&a, &b)| (a as i32 - b as i32).abs())
                .max()
                .unwrap_or(0);
            println!("swiglu_quant_i8_parity({rows}x{inter}): scale_err={scale_err:.3e} q_diff={q_diff}");
            assert!(scale_err < 1e-5, "scale_err={scale_err}");
            assert!(q_diff <= 1, "q_diff={q_diff}");
        }
    }


    #[test]
    fn w8a8_gemv_i8_parity() {
        let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if !has_gpu() {
            return;
        }
        for &(m, n, k) in &[(1usize, 64usize, 128usize), (1, 256, 512), (4, 130, 384), (2, 33, 200)] {
            let ngrp = k.div_ceil(128);
            let w_q8: Vec<i8> = (0..n * k)
                .map(|i| (((i * 37 + 11) % 251) as i32 - 125) as i8)
                .collect();
            let w_scales: Vec<f32> = (0..n * ngrp)
                .map(|i| 0.01 + ((i * 17) % 100) as f32 * 0.001)
                .collect();
            let x_q8: Vec<i8> = (0..m * k)
                .map(|i| (((i * 29 + 7) % 251) as i32 - 125) as i8)
                .collect();
            let x_scales: Vec<f32> = (0..m * ngrp)
                .map(|i| 0.02 + ((i * 13) % 100) as f32 * 0.001)
                .collect();

            let mut cpu_y = vec![0.0_f32; m * n];
            super::super::rdna4_cpu::w8a8_gemv_i8(
                &w_q8,
                &w_scales,
                &x_q8,
                &x_scales,
                &mut cpu_y,
                m,
                n,
                k,
            )
            .unwrap();

            let d_w = DevBuf::upload(&w_q8).unwrap();
            let d_ws = DevBuf::upload(&w_scales).unwrap();
            let d_x = DevBuf::upload(&x_q8).unwrap();
            let d_xs = DevBuf::upload(&x_scales).unwrap();
            let d_y = DevBuf::zeros(m * n * 4).unwrap();
            unsafe {
                launch_w8a8_gemv_i8(
                    d_w.ptr,
                    d_ws.ptr,
                    d_x.ptr,
                    d_xs.ptr,
                    d_y.ptr,
                    m as c_int,
                    n as c_int,
                    k as c_int,
                    std::ptr::null_mut(),
                )
                .unwrap();
            }
            chk(unsafe { ffi::hipDeviceSynchronize() }, "sync").unwrap();
            let gpu_y: Vec<f32> = d_y.download(m * n).unwrap();

            let max_rel_err = gpu_y
                .iter()
                .zip(cpu_y.iter())
                .map(|(g, c)| (g - c).abs() / c.abs().max(1.0))
                .fold(0.0_f32, f32::max);
            println!("w8a8_gemv_i8_parity({m}x{n}x{k}): max_rel_err={max_rel_err:.3e}");
            assert!(max_rel_err <= 1e-4, "max_rel_err={max_rel_err}");
        }
    }

    #[test]
    fn rdna4_hip_graph_capture_replay_matches_direct() {
        let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if !has_gpu() {
            return;
        }
        let (rows, inter, out_n) = (1usize, 512usize, 256usize);
        let ngrp = inter / 128;
        let gate: Vec<f32> = (0..rows * inter)
            .map(|i| ((i % 31) as f32 - 15.0) * 0.1)
            .collect();
        let up: Vec<f32> = (0..rows * inter)
            .map(|i| ((i % 23) as f32 - 11.0) * 0.1)
            .collect();
        let w_q8: Vec<i8> = (0..out_n * inter)
            .map(|i| (((i * 19 + 3) % 127) as i32 - 63) as i8)
            .collect();
        let w_scales = vec![0.02_f32; out_n * ngrp];

        let d_g = DevBuf::upload(&gate).unwrap();
        let d_u = DevBuf::upload(&up).unwrap();
        let d_w = DevBuf::upload(&w_q8).unwrap();
        let d_ws = DevBuf::upload(&w_scales).unwrap();
        let d_q_dir = DevBuf::zeros(rows * inter).unwrap();
        let d_s_dir = DevBuf::zeros(rows * ngrp * 4).unwrap();
        let d_y_dir = DevBuf::zeros(rows * out_n * 4).unwrap();
        let d_q_grp = DevBuf::zeros(rows * inter).unwrap();
        let d_s_grp = DevBuf::zeros(rows * ngrp * 4).unwrap();
        let d_y_grp = DevBuf::zeros(rows * out_n * 4).unwrap();

        unsafe {
            launch_swiglu_quant_i8(
                d_g.ptr,
                d_u.ptr,
                d_q_dir.ptr,
                d_s_dir.ptr,
                rows as c_int,
                inter as c_int,
                std::ptr::null_mut(),
            )
            .unwrap();
            launch_w8a8_gemv_i8(
                d_w.ptr,
                d_ws.ptr,
                d_q_dir.ptr,
                d_s_dir.ptr,
                d_y_dir.ptr,
                rows as c_int,
                out_n as c_int,
                inter as c_int,
                std::ptr::null_mut(),
            )
            .unwrap();
        }
        chk(unsafe { ffi::hipDeviceSynchronize() }, "sync direct").unwrap();

        let graph = Rdna4HipGraph::capture(|stream| unsafe {
            launch_swiglu_quant_i8(
                d_g.ptr,
                d_u.ptr,
                d_q_grp.ptr,
                d_s_grp.ptr,
                rows as c_int,
                inter as c_int,
                stream,
            )?;
            launch_w8a8_gemv_i8(
                d_w.ptr,
                d_ws.ptr,
                d_q_grp.ptr,
                d_s_grp.ptr,
                d_y_grp.ptr,
                rows as c_int,
                out_n as c_int,
                inter as c_int,
                stream,
            )
        })
        .unwrap();
        graph.launch().unwrap();
        graph.synchronize().unwrap();

        let y_dir: Vec<f32> = d_y_dir.download(rows * out_n).unwrap();
        let y_grp: Vec<f32> = d_y_grp.download(rows * out_n).unwrap();
        assert_eq!(y_dir, y_grp, "HIP graph replay diverged from direct launch");
    }



    struct HipTimer {
        start: HipEvent,
        stop: HipEvent,
    }

    impl HipTimer {
        fn new() -> Result<Self, BackendError> {
            let mut start: HipEvent = std::ptr::null_mut();
            let mut stop: HipEvent = std::ptr::null_mut();
            chk(unsafe { hipEventCreate(&mut start) }, "hipEventCreate(start)")?;
            if let Err(e) = chk(unsafe { hipEventCreate(&mut stop) }, "hipEventCreate(stop)") {
                unsafe {
                    let _ = hipEventDestroy(start);
                }
                return Err(e);
            }
            Ok(Self { start, stop })
        }

        fn time_ms<F: FnMut()>(&self, warmup: usize, iters: usize, mut f: F) -> Result<f32, BackendError> {
            for _ in 0..warmup {
                f();
            }
            chk(unsafe { ffi::hipDeviceSynchronize() }, "hipDeviceSynchronize(warmup)")?;
            chk(unsafe { hipEventRecord(self.start, std::ptr::null_mut()) }, "hipEventRecord(start)")?;
            for _ in 0..iters {
                f();
            }
            chk(unsafe { hipEventRecord(self.stop, std::ptr::null_mut()) }, "hipEventRecord(stop)")?;
            chk(unsafe { hipEventSynchronize(self.stop) }, "hipEventSynchronize(stop)")?;
            let mut ms: f32 = 0.0;
            chk(unsafe { hipEventElapsedTime(&mut ms, self.start, self.stop) }, "hipEventElapsedTime")?;
            Ok(ms / (iters as f32))
        }
    }

    impl Drop for HipTimer {
        fn drop(&mut self) {
            unsafe {
                if !self.start.is_null() {
                    let _ = hipEventDestroy(self.start);
                }
                if !self.stop.is_null() {
                    let _ = hipEventDestroy(self.stop);
                }
            }
        }
    }

    #[test]
    #[ignore]
    fn bench_rdna4_bandwidth() {
        let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if !has_gpu() {
            eprintln!("skipping bench_rdna4_bandwidth: no GPU/code object");
            return;
        }
        let timer = HipTimer::new().unwrap();

        // 1. q4k_gemv_m1 (M=1, N=6656, K=6656)
        {
            let (m, n, k) = (1usize, 6656usize, 6656usize);
            let nblk = (k + 31) / 32;
            let w_qs = vec![0x53_u8; n * (k / 2)];
            let w_scales = vec![f32_to_f16_bits(0.05); n * nblk];
            let w_mins = vec![f32_to_f16_bits(0.1); n * nblk];
            let x = vec![f32_to_f16_bits(0.25); m * k];
            let d_w = DevBuf::upload(&w_qs).unwrap();
            let d_s = DevBuf::upload(&w_scales).unwrap();
            let d_m = DevBuf::upload(&w_mins).unwrap();
            let d_x = DevBuf::upload(&x).unwrap();
            let d_y = DevBuf::zeros(m * n * 4).unwrap();
            let bytes = (w_qs.len() + (w_scales.len() + w_mins.len() + x.len()) * 2 + m * n * 4) as f64;
            let avg_ms = timer
                .time_ms(5, 50, || unsafe {
                    launch_q4k_gemv_f16(
                        d_w.ptr,
                        d_s.ptr,
                        d_m.ptr,
                        d_x.ptr,
                        d_y.ptr,
                        m as c_int,
                        n as c_int,
                        k as c_int,
                        std::ptr::null_mut(),
                    )
                    .unwrap();
                })
                .unwrap();
            let gbps = bytes / (avg_ms as f64 * 1e6);
            println!("bench_rdna4_bandwidth q4k_gemv_m1 (M=1,N=6656,K=6656): {avg_ms:.4} ms, {gbps:.1} GB/s");
        }

        // 2. deltanet_step_52x128
        {
            let (num_heads, head_dim) = (52usize, 128usize);
            let state = vec![0.01_f32; num_heads * head_dim * head_dim];
            let q = vec![0.1_f32; num_heads * head_dim];
            let k = vec![0.1_f32; num_heads * head_dim];
            let v = vec![0.1_f32; num_heads * head_dim];
            let gate = vec![0.95_f32; num_heads];
            let beta = vec![0.35_f32; num_heads];
            let d_state = DevBuf::upload(&state).unwrap();
            let d_q = DevBuf::upload(&q).unwrap();
            let d_k = DevBuf::upload(&k).unwrap();
            let d_v = DevBuf::upload(&v).unwrap();
            let d_g = DevBuf::upload(&gate).unwrap();
            let d_b = DevBuf::upload(&beta).unwrap();
            let d_out = DevBuf::zeros(num_heads * head_dim * 4).unwrap();
            let bytes = ((2 * state.len() + q.len() + k.len() + v.len() + num_heads * head_dim + gate.len() + beta.len()) * 4) as f64;
            let avg_ms = timer
                .time_ms(5, 50, || unsafe {
                    launch_deltanet_step_f32(
                        d_state.ptr,
                        d_q.ptr,
                        d_k.ptr,
                        d_v.ptr,
                        d_g.ptr,
                        d_b.ptr,
                        d_out.ptr,
                        num_heads as c_int,
                        head_dim as c_int,
                        std::ptr::null_mut(),
                    )
                    .unwrap();
                })
                .unwrap();
            let gbps = bytes / (avg_ms as f64 * 1e6);
            println!("bench_rdna4_bandwidth deltanet_step_52x128: {avg_ms:.4} ms, {gbps:.1} GB/s");
        }

        // 3. lm_head_q8_topk (V=32768, H=4096, K=16)
        {
            let (vocab, hidden, top_k) = (32_768usize, 4096usize, 16usize);
            let w_q8 = vec![1_i8; vocab * hidden];
            let w_scale = vec![f32_to_f16_bits(0.02); vocab];
            let x_f16 = vec![f32_to_f16_bits(0.1); hidden];
            let scratch = LmHeadScratch::new(top_k as i32).unwrap();
            let d_w = DevBuf::upload(&w_q8).unwrap();
            let d_s = DevBuf::upload(&w_scale).unwrap();
            let d_x = DevBuf::upload(&x_f16).unwrap();
            let d_out_ids = DevBuf::zeros(top_k * 4).unwrap();
            let d_out_vals = DevBuf::zeros(top_k * 4).unwrap();
            let bytes = (w_q8.len() + (w_scale.len() + x_f16.len()) * 2 + top_k * 8) as f64;
            let avg_ms = timer
                .time_ms(3, 20, || unsafe {
                    launch_lm_head_q8_topk(
                        d_w.ptr,
                        d_s.ptr,
                        d_x.ptr,
                        scratch.cand_ids_ptr(),
                        scratch.cand_vals_ptr(),
                        d_out_ids.ptr,
                        d_out_vals.ptr,
                        vocab as c_int,
                        hidden as c_int,
                        top_k as c_int,
                        std::ptr::null_mut(),
                    )
                    .unwrap();
                })
                .unwrap();
            let gbps = bytes / (avg_ms as f64 * 1e6);
            println!("bench_rdna4_bandwidth lm_head_q8_topk (V=32768,H=4096,K=16): {avg_ms:.4} ms, {gbps:.1} GB/s");
        }

        // 4. sandwich_rmsnorm_quant_i8 (rows=16, hidden=6656)
        {
            let (rows, hidden) = (16usize, 6656usize);
            let ngrp = (hidden + 127) / 128;
            let x = vec![0.25_f32; rows * hidden];
            let residual = vec![0.1_f32; rows * hidden];
            let w_post = vec![1.0_f32; hidden];
            let w_norm = vec![1.0_f32; hidden];
            let d_x = DevBuf::upload(&x).unwrap();
            let d_res = DevBuf::upload(&residual).unwrap();
            let d_wp = DevBuf::upload(&w_post).unwrap();
            let d_wn = DevBuf::upload(&w_norm).unwrap();
            let d_q = DevBuf::zeros(rows * hidden).unwrap();
            let d_s = DevBuf::zeros(rows * ngrp * 4).unwrap();
            let bytes = ((3 * rows * hidden + 2 * hidden + rows * ngrp) * 4 + rows * hidden) as f64;
            let avg_ms = timer
                .time_ms(5, 50, || unsafe {
                    launch_sandwich_rmsnorm_quant_i8(
                        d_x.ptr,
                        d_res.ptr,
                        d_wp.ptr,
                        d_wn.ptr,
                        d_q.ptr,
                        d_s.ptr,
                        rows as c_int,
                        hidden as c_int,
                        1e-6_f32,
                        1e-6_f32,
                        std::ptr::null_mut(),
                    )
                    .unwrap();
                })
                .unwrap();
            let gbps = bytes / (avg_ms as f64 * 1e6);
            println!("bench_rdna4_bandwidth sandwich_rmsnorm_quant_i8 (rows=16,hidden=6656): {avg_ms:.4} ms, {gbps:.1} GB/s");
        }

        // 5. swiglu_quant_i8 (rows=16, inter=17408)
        {
            let (rows, inter) = (16usize, 17_408usize);
            let ngrp = (inter + 127) / 128;
            let gate = vec![0.5_f32; rows * inter];
            let up = vec![0.25_f32; rows * inter];
            let d_g = DevBuf::upload(&gate).unwrap();
            let d_u = DevBuf::upload(&up).unwrap();
            let d_q = DevBuf::zeros(rows * inter).unwrap();
            let d_s = DevBuf::zeros(rows * ngrp * 4).unwrap();
            let bytes = ((2 * rows * inter + rows * ngrp) * 4 + rows * inter) as f64;
            let avg_ms = timer
                .time_ms(5, 50, || unsafe {
                    launch_swiglu_quant_i8(
                        d_g.ptr,
                        d_u.ptr,
                        d_q.ptr,
                        d_s.ptr,
                        rows as c_int,
                        inter as c_int,
                        std::ptr::null_mut(),
                    )
                    .unwrap();
                })
                .unwrap();
            let gbps = bytes / (avg_ms as f64 * 1e6);
            println!("bench_rdna4_bandwidth swiglu_quant_i8 (rows=16,inter=17408): {avg_ms:.4} ms, {gbps:.1} GB/s");
        }

        // 6. w8a8_gemv_i8 (M=1, N=6656, K=6656)
        {
            let (m, n, k) = (1usize, 6656usize, 6656usize);
            let ngrp = k.div_ceil(128);
            let w_q8 = vec![17_i8; n * k];
            let w_scales = vec![0.02_f32; n * ngrp];
            let x_q8 = vec![9_i8; m * k];
            let x_scales = vec![0.05_f32; m * ngrp];
            let d_w = DevBuf::upload(&w_q8).unwrap();
            let d_ws = DevBuf::upload(&w_scales).unwrap();
            let d_x = DevBuf::upload(&x_q8).unwrap();
            let d_xs = DevBuf::upload(&x_scales).unwrap();
            let d_y = DevBuf::zeros(m * n * 4).unwrap();
            let bytes = (w_q8.len() + x_q8.len() + (w_scales.len() + x_scales.len() + m * n) * 4) as f64;
            let avg_ms = timer
                .time_ms(5, 50, || unsafe {
                    launch_w8a8_gemv_i8(
                        d_w.ptr,
                        d_ws.ptr,
                        d_x.ptr,
                        d_xs.ptr,
                        d_y.ptr,
                        m as c_int,
                        n as c_int,
                        k as c_int,
                        std::ptr::null_mut(),
                    )
                    .unwrap();
                })
                .unwrap();
            let gbps = bytes / (avg_ms as f64 * 1e6);
            println!("bench_rdna4_bandwidth w8a8_gemv_i8 (M=1,N=6656,K=6656): {avg_ms:.4} ms, {gbps:.1} GB/s");
        }
    }
}
