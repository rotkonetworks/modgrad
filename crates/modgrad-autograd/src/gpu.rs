//! VRAM-resident `Ops` engine (`RocmCtx`, `RocmEager`, `RocmTape`).
//!
//! Design:
//! - Caller-owned `RocmArena` bump slabs (`act_arena` for forward activations,
//!   `grad_arena` with size-class free-list recycling for reverse-mode gradients,
//!   `i32_arena` for column-gather index arrays).
//! - Pinned `GpuParamSlab` + `GpuGradBuf` so weights never bounce across PCIe
//!   inside a rollout tick or BPTT chunk.
//! - Dedicated `hipblasHandle_t` + standalone `ops_tape.co` kernels, all launched
//!   stream-ordered on the default stream with zero intermediate host syncs.
//! - Strict shape/bounds validation before every FFI call; safe Rust public surface.

use std::collections::HashMap;
use std::os::raw::c_void;

use modgrad_device::backend::ops_hip as oh;
use modgrad_device::backend::rocm::{ffi, HipBuffer, RocmArena};
use modgrad_device::backend::BackendError;

use crate::kernels::{permuted_dims, strides4};
use crate::numeric::Ops;
use crate::tape::Var;
use crate::tensor::Tensor;

/// Copyable typed device-memory view `[rows, cols]` (`f32` row-major).
#[derive(Debug, Clone, Copy)]
pub struct DevBuf {
    ptr: *mut f32,
    rows: usize,
    cols: usize,
}

unsafe impl Send for DevBuf {}
unsafe impl Sync for DevBuf {}

impl DevBuf {
    #[inline]
    pub fn rows(&self) -> usize { self.rows }
    #[inline]
    pub fn cols(&self) -> usize { self.cols }
    #[inline]
    pub fn shape(&self) -> (usize, usize) { (self.rows, self.cols) }
    #[inline]
    pub fn len(&self) -> usize {
        self.rows.checked_mul(self.cols).expect("DevBuf size overflow")
    }
    #[inline]
    pub fn is_empty(&self) -> bool { self.len() == 0 }
    #[inline]
    pub fn as_ptr(&self) -> *const f32 { self.ptr }
    #[inline]
    pub fn as_mut_ptr(&self) -> *mut f32 { self.ptr }
}

/// Copyable device-memory view of an `i32` row/slot index array.
#[derive(Debug, Clone, Copy)]
pub struct DevIdxBuf {
    ptr: *const i32,
    len: usize,
}

unsafe impl Send for DevIdxBuf {}
unsafe impl Sync for DevIdxBuf {}

impl DevIdxBuf {
    #[inline]
    pub fn len(&self) -> usize { self.len }
    #[inline]
    pub fn is_empty(&self) -> bool { self.len == 0 }
}

/// Persistent owned VRAM tensor `[rows, cols]` (`f32` row-major), e.g. for
/// rollout state pools that stay resident across ticks.
pub struct GpuTensor {
    buf: HipBuffer,
    rows: usize,
    cols: usize,
}

impl GpuTensor {
    pub fn new_zeros(rows: usize, cols: usize) -> Result<Self, BackendError> {
        let len = rows.checked_mul(cols).expect("GpuTensor::new_zeros overflow");
        let nbytes = len.checked_mul(4).expect("GpuTensor::new_zeros bytes overflow").max(4);
        let buf = HipBuffer::new(nbytes)?;
        if len > 0 {
            let e = unsafe { ffi::hipMemsetAsync(buf.device_ptr(), 0, len * 4, std::ptr::null_mut()) };
            if e != 0 {
                return Err(BackendError::Runtime(format!(
                    "hipMemsetAsync(GpuTensor): {}",
                    ffi::hip_err_str(e)
                )));
            }
        }
        Ok(Self { buf, rows, cols })
    }

    pub fn upload(&mut self, data: &[f32]) -> Result<(), BackendError> {
        let expected = self.rows.checked_mul(self.cols).expect("GpuTensor::upload overflow");
        assert_eq!(data.len(), expected, "GpuTensor::upload length mismatch");
        if expected > 0 {
            self.buf.upload_f32(data)?;
        }
        Ok(())
    }

    #[inline]
    pub fn as_dev_buf(&self) -> DevBuf {
        DevBuf { ptr: self.buf.as_f32_ptr(), rows: self.rows, cols: self.cols }
    }

    #[inline]
    pub fn rows(&self) -> usize { self.rows }
    #[inline]
    pub fn cols(&self) -> usize { self.cols }
}

/// Pinned flat parameter buffer in VRAM (mirrors `ParamStore::data`).
pub struct GpuParamSlab {
    buf: HipBuffer,
    len: usize,
}

impl GpuParamSlab {
    pub fn new(data: &[f32]) -> Result<Self, BackendError> {
        let nbytes = data.len().checked_mul(4).expect("GpuParamSlab overflow").max(4);
        let buf = HipBuffer::new(nbytes)?;
        if !data.is_empty() {
            buf.upload_f32(data)?;
        }
        Ok(Self { buf, len: data.len() })
    }

    pub fn len(&self) -> usize { self.len }
    pub fn is_empty(&self) -> bool { self.len == 0 }

    pub fn upload(&mut self, data: &[f32]) -> Result<(), BackendError> {
        assert_eq!(data.len(), self.len, "GpuParamSlab::upload length mismatch");
        if !data.is_empty() {
            self.buf.upload_f32(data)?;
        }
        Ok(())
    }

    /// Zero-copy view of `[rows, cols]` starting at flat element `offset`.
    pub fn slice(&self, offset: usize, rows: usize, cols: usize) -> DevBuf {
        let n = rows.checked_mul(cols).expect("GpuParamSlab::slice overflow");
        let end = offset.checked_add(n).expect("GpuParamSlab::slice overflow");
        assert!(end <= self.len, "GpuParamSlab::slice out of bounds ({end} > {})", self.len);
        let ptr = unsafe { self.buf.as_f32_ptr().add(offset) };
        DevBuf { ptr, rows, cols }
    }
}

/// Pinned flat gradient accumulator in VRAM (matches `GpuParamSlab` layout).
pub struct GpuGradBuf {
    buf: HipBuffer,
    len: usize,
}

impl GpuGradBuf {
    pub fn new(len: usize) -> Result<Self, BackendError> {
        let nbytes = len.checked_mul(4).expect("GpuGradBuf overflow").max(4);
        let buf = HipBuffer::new(nbytes)?;
        let mut g = Self { buf, len };
        g.zero()?;
        Ok(g)
    }

    pub fn len(&self) -> usize { self.len }
    pub fn is_empty(&self) -> bool { self.len == 0 }

    pub fn zero(&mut self) -> Result<(), BackendError> {
        if self.len == 0 {
            return Ok(());
        }
        let e = unsafe {
            ffi::hipMemsetAsync(self.buf.device_ptr(), 0, self.len * 4, std::ptr::null_mut())
        };
        if e != 0 {
            return Err(BackendError::Runtime(format!(
                "hipMemsetAsync(grad): {}",
                ffi::hip_err_str(e)
            )));
        }
        Ok(())
    }

    pub fn download(&self, dst: &mut [f32]) -> Result<(), BackendError> {
        assert_eq!(dst.len(), self.len, "GpuGradBuf::download length mismatch");
        if self.len == 0 {
            return Ok(());
        }
        let e = unsafe { ffi::hipStreamSynchronize(std::ptr::null_mut()) };
        if e != 0 {
            return Err(BackendError::Runtime(format!(
                "hipStreamSynchronize: {}",
                ffi::hip_err_str(e)
            )));
        }
        self.buf.download_f32(dst)
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut f32 {
        self.buf.as_f32_ptr()
    }
}

/// Caller-owned ROCm compute context: dedicated hipBLAS handle + step arenas.
pub struct RocmCtx {
    handle: ffi::hipblasHandle_t,
    act_arena: RocmArena,
    grad_arena: RocmArena,
    i32_arena: RocmArena,
    idx_cache: HashMap<Vec<usize>, *const i32>,
    idx_bufs: Vec<HipBuffer>,
}

unsafe impl Send for RocmCtx {}
unsafe impl Sync for RocmCtx {}

impl Drop for RocmCtx {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { ffi::hipblasDestroy(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

impl RocmCtx {
    pub fn new(act_bytes: usize, grad_bytes: usize) -> Result<Self, BackendError> {
        // Ensure ops_tape code object loads cleanly up front.
        oh::kernels()?;
        let mut handle: ffi::hipblasHandle_t = std::ptr::null_mut();
        let st = unsafe { ffi::hipblasCreate(&mut handle) };
        if st != 0 || handle.is_null() {
            return Err(BackendError::Runtime(format!("hipblasCreate status={st}")));
        }
        let act_arena = RocmArena::with_capacity(act_bytes)?;
        let grad_arena = RocmArena::with_capacity(grad_bytes)?;
        let i32_arena = RocmArena::with_capacity(4 * 1024 * 1024)?;
        Ok(Self {
            handle,
            act_arena,
            grad_arena,
            i32_arena,
            idx_cache: HashMap::new(),
            idx_bufs: Vec::new(),
        })
    }

    /// O(1) rewind of all step arenas (invalidates all previously returned `DevBuf`s).
    pub fn reset(&mut self) {
        self.act_arena.reset();
        self.grad_arena.reset();
        self.i32_arena.reset();
    }

    pub fn act_used_bytes(&self) -> usize { self.act_arena.used_bytes() }
    pub fn grad_used_bytes(&self) -> usize { self.grad_arena.used_bytes() }

    #[inline]
    pub fn alloc_f32(&mut self, rows: usize, cols: usize) -> DevBuf {
        let n = rows.checked_mul(cols).expect("alloc_f32 overflow");
        let ptr = if n == 0 {
            std::ptr::null_mut()
        } else {
            self.act_arena.alloc_f32(n).expect("RocmCtx act_arena OOM")
        };
        DevBuf { ptr, rows, cols }
    }

    /// Async H2D upload into `act_arena`. Note: caller's slice is copied synchronously
    /// for small pageable buffers or staged via `hipMemcpyAsync` on default stream.
    pub fn upload(&mut self, t: &Tensor) -> DevBuf {
        let buf = self.alloc_f32(t.rows, t.cols);
        let n = buf.len();
        if n > 0 {
            let e = unsafe {
                ffi::hipMemcpy(
                    buf.ptr as *mut c_void,
                    t.data.as_ptr() as *const c_void,
                    n * 4,
                    ffi::HIP_MEMCPY_HOST_TO_DEVICE,
                )
            };
            assert_eq!(e, 0, "hipMemcpy H2D upload: {}", ffi::hip_err_str(e));
        }
        buf
    }

    /// Synchronize default stream and copy `b` back to host `Tensor`.
    pub fn download(&self, b: DevBuf) -> Tensor {
        let n = b.len();
        let mut data = vec![0.0f32; n];
        if n > 0 {
            self.sync();
            let e = unsafe {
                ffi::hipMemcpy(
                    data.as_mut_ptr() as *mut c_void,
                    b.ptr as *const c_void,
                    n * 4,
                    ffi::HIP_MEMCPY_DEVICE_TO_HOST,
                )
            };
            assert_eq!(e, 0, "hipMemcpy D2H download: {}", ffi::hip_err_str(e));
        }
        Tensor { data, rows: b.rows, cols: b.cols }
    }

    /// Pack and upload multiple host tensors into `act_arena` in **one** H2D transfer
    /// (64-`f32` / 256-byte aligned slices).
    pub fn upload_many(&mut self, tensors: &[&Tensor]) -> Vec<DevBuf> {
        let mut offs = Vec::with_capacity(tensors.len());
        let mut total = 0usize;
        for t in tensors {
            let n = t.rows.checked_mul(t.cols).expect("upload_many size overflow");
            assert_eq!(t.data.len(), n, "upload_many tensor shape/data mismatch");
            offs.push((total, t.rows, t.cols, n));
            if n > 0 {
                let aligned = n.checked_add(63).expect("upload_many align overflow") & !63;
                total = total.checked_add(aligned).expect("upload_many total overflow");
            }
        }
        if total == 0 {
            return offs
                .into_iter()
                .map(|(_, rows, cols, _)| DevBuf { ptr: std::ptr::null_mut(), rows, cols })
                .collect();
        }
        let mut packed = vec![0.0f32; total];
        for (&t, &(off, _, _, n)) in tensors.iter().zip(offs.iter()) {
            if n > 0 {
                packed[off..off + n].copy_from_slice(&t.data);
            }
        }
        let base = self.act_arena.alloc_f32(total).expect("RocmCtx act_arena OOM (upload_many)");
        let e = unsafe {
            ffi::hipMemcpy(
                base as *mut c_void,
                packed.as_ptr() as *const c_void,
                total * 4,
                ffi::HIP_MEMCPY_HOST_TO_DEVICE,
            )
        };
        assert_eq!(e, 0, "hipMemcpy H2D upload_many: {}", ffi::hip_err_str(e));
        offs.into_iter()
            .map(|(off, rows, cols, n)| DevBuf {
                ptr: if n == 0 { std::ptr::null_mut() } else { unsafe { base.add(off) } },
                rows,
                cols,
            })
            .collect()
    }

    /// Gather multiple device buffers via async D2D into one contiguous scratch slice
    /// in `act_arena`, then perform **one** sync and **one** D2H transfer.
    pub fn download_many(&mut self, bufs: &[DevBuf]) -> Vec<Tensor> {
        let mut offs = Vec::with_capacity(bufs.len());
        let mut total = 0usize;
        for b in bufs {
            let n = b.len();
            offs.push((total, b.rows, b.cols, n));
            total = total.checked_add(n).expect("download_many total overflow");
        }
        if total == 0 {
            return offs
                .into_iter()
                .map(|(_, rows, cols, _)| Tensor { data: Vec::new(), rows, cols })
                .collect();
        }
        let scratch = self.act_arena.alloc_f32(total).expect("RocmCtx act_arena OOM (download_many)");
        for (&b, &(off, _, _, n)) in bufs.iter().zip(offs.iter()) {
            if n > 0 {
                let e = unsafe {
                    ffi::hipMemcpyAsync(
                        scratch.add(off) as *mut c_void,
                        b.ptr as *const c_void,
                        n * 4,
                        ffi::HIP_MEMCPY_DEVICE_TO_DEVICE,
                        std::ptr::null_mut(),
                    )
                };
                assert_eq!(e, 0, "hipMemcpyAsync D2D download_many: {}", ffi::hip_err_str(e));
            }
        }
        self.sync();
        let mut packed = vec![0.0f32; total];
        let e = unsafe {
            ffi::hipMemcpy(
                packed.as_mut_ptr() as *mut c_void,
                scratch as *const c_void,
                total * 4,
                ffi::HIP_MEMCPY_DEVICE_TO_HOST,
            )
        };
        assert_eq!(e, 0, "hipMemcpy D2H download_many: {}", ffi::hip_err_str(e));
        offs.into_iter()
            .map(|(off, rows, cols, n)| Tensor {
                data: packed[off..off + n].to_vec(),
                rows,
                cols,
            })
            .collect()
    }

    pub fn sync(&self) {
        let e = unsafe { ffi::hipStreamSynchronize(std::ptr::null_mut()) };
        assert_eq!(e, 0, "hipStreamSynchronize: {}", ffi::hip_err_str(e));
    }

    /// Upload a small `i32` row-index slice into `self.i32_arena`.
    pub fn upload_i32(&mut self, idx: &[i32]) -> DevIdxBuf {
        if idx.is_empty() {
            return DevIdxBuf { ptr: std::ptr::null(), len: 0 };
        }
        let nbytes = idx.len().checked_mul(4).expect("upload_i32 overflow");
        let ptr = self.i32_arena.alloc(nbytes).expect("RocmCtx i32_arena OOM");
        let e = unsafe {
            ffi::hipMemcpy(
                ptr,
                idx.as_ptr() as *const c_void,
                nbytes,
                ffi::HIP_MEMCPY_HOST_TO_DEVICE,
            )
        };
        assert_eq!(e, 0, "hipMemcpy H2D upload_i32: {}", ffi::hip_err_str(e));
        DevIdxBuf { ptr: ptr as *const i32, len: idx.len() }
    }

    /// Gather rows from a `[planes * src_rows, cols]` device tensor using `idx`
    /// into a fresh `[planes * idx.len(), cols]` buffer in `act_arena`.
    pub fn gather_rows_batched(
        &mut self,
        src: DevBuf,
        idx: DevIdxBuf,
        planes: usize,
        src_rows: usize,
    ) -> DevBuf {
        let expected_rows = planes.checked_mul(src_rows).expect("gather_rows_batched overflow");
        assert_eq!(src.rows(), expected_rows, "gather_rows_batched: src.rows mismatch");
        let sb = idx.len();
        let out_rows = planes.checked_mul(sb).expect("gather_rows_batched out overflow");
        let out = self.alloc_f32(out_rows, src.cols());
        unsafe {
            oh::gather_rows_batched(src.ptr, idx.ptr, out.ptr, planes, src_rows, sb, src.cols())
                .expect("gather_rows_batched");
        }
        out
    }

    /// Scatter rows from `[planes * src_rows, cols]` (`src_rows == idx.len()` or `1`
    /// for broadcast) into `[planes * dst_rows, cols]` `dst` at row indices `idx`.
    pub fn scatter_rows_batched(
        &mut self,
        src: DevBuf,
        idx: DevIdxBuf,
        dst: DevBuf,
        planes: usize,
        dst_rows: usize,
    ) {
        let expected_dst = planes.checked_mul(dst_rows).expect("scatter_rows_batched overflow");
        assert_eq!(dst.rows(), expected_dst, "scatter_rows_batched: dst.rows mismatch");
        assert_eq!(src.cols(), dst.cols(), "scatter_rows_batched: cols mismatch");
        let sb = idx.len();
        if planes == 0 || sb == 0 || dst.cols() == 0 {
            return;
        }
        assert!(
            src.rows() == planes * sb || src.rows() == planes,
            "scatter_rows_batched: src.rows={} incompatible with planes={planes}, sb={sb}",
            src.rows(),
        );
        let src_rows = src.rows() / planes;
        unsafe {
            oh::scatter_rows_batched(
                src.ptr,
                idx.ptr,
                dst.ptr,
                planes,
                src_rows,
                dst_rows,
                sb,
                dst.cols(),
            )
            .expect("scatter_rows_batched");
        }
    }

    /// Cached upload of constant column-gather indices as `*const i32` in VRAM.
    fn cached_indices(&mut self, idx: &[usize]) -> *const i32 {
        if let Some(&ptr) = self.idx_cache.get(idx) {
            return ptr;
        }
        let i32s: Vec<i32> = idx.iter().map(|&v| i32::try_from(v).expect("index > i32::MAX")).collect();
        let nbytes = i32s.len().checked_mul(4).expect("idx overflow").max(4);
        let hb = HipBuffer::new(nbytes).expect("HipBuffer idx alloc");
        if !i32s.is_empty() {
            let e = unsafe {
                ffi::hipMemcpy(
                    hb.device_ptr(),
                    i32s.as_ptr() as *const c_void,
                    i32s.len() * 4,
                    ffi::HIP_MEMCPY_HOST_TO_DEVICE,
                )
            };
            assert_eq!(e, 0, "hipMemcpy idx H2D: {}", ffi::hip_err_str(e));
        }
        let ptr = hb.f32_ptr() as *const i32;
        self.idx_bufs.push(hb);
        self.idx_cache.insert(idx.to_vec(), ptr);
        ptr
    }

    /// Copy `src` rows into a contiguous `vcat` buffer via D2D `hipMemcpyAsync`.
    fn vcat_exec(&mut self, parts: &[DevBuf]) -> DevBuf {
        assert!(!parts.is_empty(), "vcat: empty");
        let cols = parts[0].cols;
        let mut total_rows = 0usize;
        for p in parts {
            assert_eq!(p.cols, cols, "vcat: column mismatch");
            total_rows = total_rows.checked_add(p.rows).expect("vcat rows overflow");
        }
        let out = self.alloc_f32(total_rows, cols);
        let mut off = 0usize;
        for p in parts {
            let n = p.len();
            if n > 0 {
                let e = unsafe {
                    ffi::hipMemcpyAsync(
                        out.ptr.add(off) as *mut c_void,
                        p.ptr as *const c_void,
                        n * 4,
                        ffi::HIP_MEMCPY_DEVICE_TO_DEVICE,
                        std::ptr::null_mut(),
                    )
                };
                assert_eq!(e, 0, "hipMemcpyAsync D2D vcat: {}", ffi::hip_err_str(e));
                off += n;
            }
        }
        out
    }

    #[inline]
    fn assert_same(a: DevBuf, b: DevBuf, name: &str) {
        assert_eq!((a.rows, a.cols), (b.rows, b.cols), "{name}: shape mismatch");
    }
}

/// Shared forward op launchers operating directly on `DevBuf` (no tape overhead).
impl RocmCtx {
    #[inline]
    fn fwd_matmul(&mut self, a: DevBuf, b: DevBuf) -> DevBuf {
        assert_eq!(a.cols, b.rows, "matmul inner dim mismatch");
        let out = self.alloc_f32(a.rows, b.cols);
        unsafe {
            oh::gemm_f32(self.handle, a.ptr, b.ptr, out.ptr, a.rows, a.cols, b.cols, false, false, 1.0, 0.0)
                .expect("gemm_f32 matmul");
        }
        out
    }
    #[inline]
    fn fwd_linear(&mut self, x: DevBuf, w: DevBuf, b: Option<DevBuf>) -> DevBuf {
        assert_eq!(x.cols, w.cols, "linear: x cols {} vs w cols {}", x.cols, w.cols);
        let out = self.alloc_f32(x.rows, w.rows);
        unsafe {
            oh::gemm_f32(self.handle, x.ptr, w.ptr, out.ptr, x.rows, x.cols, w.rows, false, true, 1.0, 0.0)
                .expect("gemm_f32 linear");
            if let Some(bv) = b {
                assert_eq!(bv.len(), w.rows, "linear: bias length");
                let tmp = self.alloc_f32(out.rows, out.cols);
                oh::bias_add_fwd(out.ptr, bv.ptr, tmp.ptr, out.rows, out.cols).expect("bias_add_fwd");
                return tmp;
            }
        }
        out
    }
    #[inline]
    fn fwd_bias_add(&mut self, x: DevBuf, b: DevBuf) -> DevBuf {
        assert_eq!(b.len(), x.cols, "bias_add: length mismatch");
        let out = self.alloc_f32(x.rows, x.cols);
        unsafe { oh::bias_add_fwd(x.ptr, b.ptr, out.ptr, x.rows, x.cols).expect("bias_add_fwd") };
        out
    }
    #[inline]
    fn fwd_bin(&mut self, name: &str, a: DevBuf, b: DevBuf) -> DevBuf {
        Self::assert_same(a, b, name);
        let out = self.alloc_f32(a.rows, a.cols);
        unsafe { oh::bin_fwd(name, a.ptr, b.ptr, out.ptr, out.len()).expect(name) };
        out
    }
    #[inline]
    fn fwd_scalar(&mut self, name: &str, a: DevBuf, s: f32) -> DevBuf {
        let out = self.alloc_f32(a.rows, a.cols);
        unsafe { oh::scalar_fwd(name, a.ptr, out.ptr, s, out.len()).expect(name) };
        out
    }
    #[inline]
    fn fwd_unary(&mut self, name: &str, a: DevBuf) -> DevBuf {
        let out = self.alloc_f32(a.rows, a.cols);
        unsafe { oh::unary_fwd(name, a.ptr, out.ptr, out.len()).expect(name) };
        out
    }
    #[inline]
    fn fwd_sum(&mut self, a: DevBuf) -> DevBuf {
        let out = self.alloc_f32(1, 1);
        unsafe { oh::sum_fwd(a.ptr, out.ptr, a.len()).expect("sum_fwd") };
        out
    }
    #[inline]
    fn fwd_row_op(&mut self, name: &str, a: DevBuf) -> DevBuf {
        let out = self.alloc_f32(a.rows, a.cols);
        unsafe { oh::row_op_fwd(name, a.ptr, out.ptr, a.rows, a.cols).expect(name) };
        out
    }
    #[inline]
    fn fwd_bmm(&mut self, a: DevBuf, b: DevBuf, e: usize, n: usize, k: usize, m: usize, tb: bool) -> DevBuf {
        assert_eq!(a.len(), e * n * k, "bmm: a size");
        assert_eq!(b.len(), e * k * m, "bmm: b size");
        let out = self.alloc_f32(e * n, m);
        unsafe {
            oh::bmm_f32(self.handle, a.ptr, b.ptr, out.ptr, e, n, k, m, false, tb, 1.0, 0.0)
                .expect("bmm_f32");
        }
        out
    }
    #[inline]
    fn fwd_permute4(&mut self, x: DevBuf, dims: [usize; 4], perm: [usize; 4]) -> DevBuf {
        let total: usize = dims.iter().product();
        assert_eq!(x.len(), total, "permute4: size");
        let od = permuted_dims(dims, perm);
        let is = strides4(dims);
        let ps = [is[perm[0]], is[perm[1]], is[perm[2]], is[perm[3]]];
        let out = self.alloc_f32(od[0] * od[1] * od[2], od[3]);
        unsafe { oh::permute4_fwd(x.ptr, out.ptr, od, ps).expect("permute4_fwd") };
        out
    }
    #[inline]
    fn fwd_gather_cols(&mut self, x: DevBuf, idx_ptr: *const i32, p: usize) -> DevBuf {
        let out = self.alloc_f32(x.rows, p);
        unsafe { oh::gather_cols_fwd(x.ptr, idx_ptr, out.ptr, x.rows, x.cols, p).expect("gather_cols_fwd") };
        out
    }
    #[inline]
    fn fwd_grouped_linear(&mut self, x: DevBuf, w: DevBuf, b: DevBuf, g: usize, ki: usize, ko: usize) -> DevBuf {
        assert_eq!(x.cols, g * ki, "grouped_linear: x cols");
        assert_eq!(w.len(), g * ko * ki, "grouped_linear: w size");
        assert_eq!(b.len(), g * ko, "grouped_linear: b size");
        let out = self.alloc_f32(x.rows, g * ko);
        unsafe { oh::grouped_linear_fwd(x.ptr, w.ptr, b.ptr, out.ptr, x.rows, g, ki, ko).expect("grouped_linear_fwd") };
        out
    }
    #[inline]
    fn fwd_grouped_glu(&mut self, x: DevBuf, g: usize, h: usize) -> DevBuf {
        assert_eq!(x.cols, g * 2 * h, "grouped_glu: x cols");
        let out = self.alloc_f32(x.rows, g * h);
        unsafe { oh::grouped_glu_fwd(x.ptr, out.ptr, x.rows, g, h).expect("grouped_glu_fwd") };
        out
    }
    #[inline]
    fn fwd_mul_row(&mut self, x: DevBuf, r: DevBuf) -> DevBuf {
        assert_eq!(r.len(), x.cols, "mul_row: r length");
        let out = self.alloc_f32(x.rows, x.cols);
        unsafe { oh::mul_row_fwd(x.ptr, r.ptr, out.ptr, x.rows, x.cols).expect("mul_row_fwd") };
        out
    }
    #[inline]
    fn fwd_exp_neg_clamp(&mut self, x: DevBuf, lo: f32, hi: f32) -> DevBuf {
        let out = self.alloc_f32(x.rows, x.cols);
        unsafe { oh::exp_neg_clamp_fwd(x.ptr, out.ptr, lo, hi, out.len()).expect("exp_neg_clamp_fwd") };
        out
    }
    #[inline]
    fn fwd_clamp(&mut self, x: DevBuf, lo: f32, hi: f32) -> DevBuf {
        let out = self.alloc_f32(x.rows, x.cols);
        unsafe { oh::clamp_fwd(x.ptr, out.ptr, lo, hi, out.len()).expect("clamp_fwd") };
        out
    }
    #[inline]
    fn fwd_repeat_rows(&mut self, x: DevBuf, times: usize) -> DevBuf {
        let out = self.alloc_f32(x.rows * times, x.cols);
        unsafe { oh::repeat_rows_fwd(x.ptr, out.ptr, x.rows, x.cols, times).expect("repeat_rows_fwd") };
        out
    }
    #[inline]
    fn fwd_layernorm(&mut self, x: DevBuf, scale: DevBuf, bias: DevBuf, eps: f32) -> DevBuf {
        assert_eq!(scale.len(), x.cols, "layer_norm scale length");
        assert_eq!(bias.len(), x.cols, "layer_norm bias length");
        let out = self.alloc_f32(x.rows, x.cols);
        unsafe { oh::layernorm_fwd(x.ptr, scale.ptr, bias.ptr, out.ptr, x.rows, x.cols, eps).expect("layernorm_fwd") };
        out
    }
    #[inline]
    fn fwd_rmsnorm(&mut self, x: DevBuf, scale: DevBuf, eps: f32) -> DevBuf {
        assert_eq!(scale.len(), x.cols, "rms_norm scale length");
        let out = self.alloc_f32(x.rows, x.cols);
        unsafe { oh::rmsnorm_fwd(x.ptr, scale.ptr, out.ptr, x.rows, x.cols, eps).expect("rmsnorm_fwd") };
        out
    }
    #[inline]
    fn fwd_hcat(&mut self, a: DevBuf, b: DevBuf) -> DevBuf {
        assert_eq!(a.rows, b.rows, "hcat row mismatch");
        let out = self.alloc_f32(a.rows, a.cols + b.cols);
        unsafe { oh::hcat_fwd(a.ptr, b.ptr, out.ptr, a.rows, a.cols, b.cols).expect("hcat_fwd") };
        out
    }
    #[inline]
    fn fwd_slice_cols(&mut self, x: DevBuf, start: usize, len: usize) -> DevBuf {
        assert!(start + len <= x.cols, "slice_cols out of range");
        let out = self.alloc_f32(x.rows, len);
        unsafe { oh::slice_cols_fwd(x.ptr, out.ptr, x.rows, x.cols, start, len).expect("slice_cols_fwd") };
        out
    }
    #[inline]
    fn fwd_scale_by(&mut self, x: DevBuf, s: DevBuf) -> DevBuf {
        assert_eq!(s.len(), 1, "scale_by: scalar must be [1,1]");
        let out = self.alloc_f32(x.rows, x.cols);
        unsafe { oh::scale_by_fwd(x.ptr, s.ptr, out.ptr, out.len()).expect("scale_by_fwd") };
        out
    }
}

/// Zero-copy VRAM-resident eager backend (`Ops<Val = DevBuf>`).
pub struct RocmEager<'a>(pub &'a mut RocmCtx);

impl Ops for RocmEager<'_> {
    type Val = DevBuf;
    fn constant(&mut self, t: Tensor) -> DevBuf { self.0.upload(&t) }
    fn matmul(&mut self, a: &DevBuf, b: &DevBuf) -> DevBuf { self.0.fwd_matmul(*a, *b) }
    fn bias_add(&mut self, x: &DevBuf, b: &DevBuf) -> DevBuf { self.0.fwd_bias_add(*x, *b) }
    fn add(&mut self, a: &DevBuf, b: &DevBuf) -> DevBuf { self.0.fwd_bin("ops_add_fwd", *a, *b) }
    fn sub(&mut self, a: &DevBuf, b: &DevBuf) -> DevBuf { self.0.fwd_bin("ops_sub_fwd", *a, *b) }
    fn mul(&mut self, a: &DevBuf, b: &DevBuf) -> DevBuf { self.0.fwd_bin("ops_mul_fwd", *a, *b) }
    fn scalar_mul(&mut self, a: &DevBuf, s: f32) -> DevBuf { self.0.fwd_scalar("ops_scalar_mul_fwd", *a, s) }
    fn minimum(&mut self, a: &DevBuf, b: &DevBuf) -> DevBuf { self.0.fwd_bin("ops_minimum_fwd", *a, *b) }
    fn clamp(&mut self, x: &DevBuf, lo: f32, hi: f32) -> DevBuf { self.0.fwd_clamp(*x, lo, hi) }
    fn gelu(&mut self, a: &DevBuf) -> DevBuf { self.0.fwd_unary("ops_gelu_fwd", *a) }
    fn relu(&mut self, a: &DevBuf) -> DevBuf { self.0.fwd_unary("ops_relu_fwd", *a) }
    fn sum(&mut self, a: &DevBuf) -> DevBuf { self.0.fwd_sum(*a) }
    fn shape(&self, a: &DevBuf) -> (usize, usize) { a.shape() }
    fn linear(&mut self, x: &DevBuf, w: &DevBuf, b: Option<&DevBuf>) -> DevBuf { self.0.fwd_linear(*x, *w, b.copied()) }
    fn softmax_rows(&mut self, x: &DevBuf) -> DevBuf { self.0.fwd_row_op("ops_softmax_rows_fwd", *x) }
    fn log_softmax_rows(&mut self, x: &DevBuf) -> DevBuf { self.0.fwd_row_op("ops_log_softmax_rows_fwd", *x) }
    fn bmm(&mut self, a: &DevBuf, b: &DevBuf, e: usize, n: usize, k: usize, m: usize, tb: bool) -> DevBuf {
        self.0.fwd_bmm(*a, *b, e, n, k, m, tb)
    }
    fn permute4(&mut self, x: &DevBuf, dims: [usize; 4], perm: [usize; 4]) -> DevBuf {
        self.0.fwd_permute4(*x, dims, perm)
    }
    fn gather_cols(&mut self, x: &DevBuf, idx: &[usize]) -> DevBuf {
        for &s in idx { assert!(s < x.cols, "gather_cols out of bounds"); }
        let ptr = self.0.cached_indices(idx);
        self.0.fwd_gather_cols(*x, ptr, idx.len())
    }
    fn grouped_linear(&mut self, x: &DevBuf, w: &DevBuf, b: &DevBuf, g: usize, ki: usize, ko: usize) -> DevBuf {
        self.0.fwd_grouped_linear(*x, *w, *b, g, ki, ko)
    }
    fn grouped_glu(&mut self, x: &DevBuf, g: usize, h: usize) -> DevBuf { self.0.fwd_grouped_glu(*x, g, h) }
    fn mul_row(&mut self, x: &DevBuf, r: &DevBuf) -> DevBuf { self.0.fwd_mul_row(*x, *r) }
    fn sqrt(&mut self, x: &DevBuf) -> DevBuf { self.0.fwd_unary("ops_sqrt_fwd", *x) }
    fn cos(&mut self, x: &DevBuf) -> DevBuf { self.0.fwd_unary("ops_cos_fwd", *x) }
    fn sin(&mut self, x: &DevBuf) -> DevBuf { self.0.fwd_unary("ops_sin_fwd", *x) }
    fn ln(&mut self, x: &DevBuf) -> DevBuf { self.0.fwd_unary("ops_ln_fwd", *x) }
    fn exp_neg_clamp(&mut self, x: &DevBuf, lo: f32, hi: f32) -> DevBuf { self.0.fwd_exp_neg_clamp(*x, lo, hi) }
    fn vcat(&mut self, parts: &[DevBuf]) -> DevBuf { self.0.vcat_exec(parts) }
    fn repeat_rows(&mut self, x: &DevBuf, times: usize) -> DevBuf { self.0.fwd_repeat_rows(*x, times) }
    fn sigmoid(&mut self, x: &DevBuf) -> DevBuf { self.0.fwd_unary("ops_sigmoid_fwd", *x) }
    fn softplus(&mut self, x: &DevBuf) -> DevBuf { self.0.fwd_unary("ops_softplus_fwd", *x) }
    fn layer_norm(&mut self, x: &DevBuf, scale: &DevBuf, bias: &DevBuf, eps: f32) -> DevBuf {
        self.0.fwd_layernorm(*x, *scale, *bias, eps)
    }
    fn rms_norm(&mut self, x: &DevBuf, scale: &DevBuf, eps: f32) -> DevBuf { self.0.fwd_rmsnorm(*x, *scale, eps) }
    fn add_scalar(&mut self, x: &DevBuf, s: f32) -> DevBuf { self.0.fwd_scalar("ops_add_scalar_fwd", *x, s) }
    fn recip(&mut self, x: &DevBuf) -> DevBuf { self.0.fwd_unary("ops_recip_fwd", *x) }
    fn slice_rows(&mut self, x: &DevBuf, start: usize, rows: usize) -> DevBuf {
        let end = start.checked_add(rows).expect("slice_rows overflow");
        assert!(end <= x.rows, "slice_rows out of bounds ({end} > {})", x.rows);
        let ptr = if rows == 0 || x.cols == 0 {
            x.ptr
        } else {
            unsafe { x.ptr.add(start * x.cols) }
        };
        DevBuf { ptr, rows, cols: x.cols }
    }
    fn reshape(&mut self, x: &DevBuf, rows: usize, cols: usize) -> DevBuf {
        assert_eq!(x.len(), rows.checked_mul(cols).expect("reshape overflow"), "reshape size");
        DevBuf { ptr: x.ptr, rows, cols }
    }
    fn hcat(&mut self, a: &DevBuf, b: &DevBuf) -> DevBuf { self.0.fwd_hcat(*a, *b) }
    fn slice_cols(&mut self, x: &DevBuf, start: usize, len: usize) -> DevBuf { self.0.fwd_slice_cols(*x, start, len) }
    fn scale_by(&mut self, x: &DevBuf, s: &DevBuf) -> DevBuf { self.0.fwd_scale_by(*x, *s) }
    fn to_tensor(&self, x: &DevBuf) -> Tensor { self.0.download(*x) }
}

#[derive(Debug, Clone)]
enum GpuNode {
    Leaf,
    Add(usize, usize),
    Sub(usize, usize),
    Mul(usize, usize),
    ScalarMul(usize, f32),
    Minimum(usize, usize),
    Clamp { x: usize, lo: f32, hi: f32 },
    MatMul { a: usize, b: usize, n: usize, k: usize, m: usize },
    BiasAdd { x: usize, b: usize, n: usize, m: usize },
    Linear { x: usize, w: usize, b: Option<usize>, n: usize, k: usize, m: usize },
    Gelu(usize),
    Relu(usize),
    Sigmoid(usize),
    Softplus(usize),
    Sqrt(usize),
    Cos(usize),
    Sin(usize),
    Ln(usize),
    Recip(usize),
    AddScalar(usize),
    ExpNegClamp { x: usize, lo: f32, hi: f32 },
    Sum(usize),
    SoftmaxRows(usize),
    LogSoftmaxRows(usize),
    LayerNorm { x: usize, scale: usize, bias: usize, n: usize, d: usize, eps: f32 },
    RmsNorm { x: usize, scale: usize, n: usize, d: usize, eps: f32 },
    Bmm { a: usize, b: usize, e: usize, n: usize, k: usize, m: usize, tb: bool },
    Permute4 { x: usize, dims: [usize; 4], perm: [usize; 4] },
    GatherCols { x: usize, idx_ptr: *const i32, p: usize },
    GroupedLinear { x: usize, w: usize, b: usize, g: usize, ki: usize, ko: usize },
    GroupedGlu { x: usize, g: usize, h: usize },
    MulRow { x: usize, r: usize },
    VCat { list: usize },
    RepeatRows { x: usize, times: usize },
    SliceRows { x: usize, start_elem: usize },
    Reshape(usize),
    HCat { a: usize, b: usize, n: usize, ca: usize, cb: usize },
    SliceCols { x: usize, start: usize, len: usize },
    ScaleBy { x: usize, s: usize },
}

/// VRAM-resident reverse-mode autodiff tape (`Ops<Val = Var>`).
pub struct RocmTape<'a> {
    pub ctx: &'a mut RocmCtx,
    vals: Vec<DevBuf>,
    nodes: Vec<GpuNode>,
    varlists: Vec<Vec<usize>>,
}

impl<'a> RocmTape<'a> {
    pub fn new(ctx: &'a mut RocmCtx) -> Self {
        Self {
            ctx,
            vals: Vec::new(),
            nodes: Vec::new(),
            varlists: Vec::new(),
        }
    }

    #[inline]
    fn push(&mut self, val: DevBuf, node: GpuNode) -> Var {
        let id = self.vals.len();
        self.vals.push(val);
        self.nodes.push(node);
        Var(id)
    }

    /// Zero-copy leaf referencing a pinned `GpuParamSlab` slice (or any live VRAM buffer).
    #[inline]
    pub fn leaf_view(&mut self, buf: DevBuf) -> Var {
        self.push(buf, GpuNode::Leaf)
    }

    /// Zero-copy GPU stop-grad: shares `v`'s VRAM pointer with no backward edge.
    #[inline]
    pub fn detach(&mut self, v: Var) -> Var {
        let buf = self.vals[v.0];
        self.push(buf, GpuNode::Leaf)
    }

    /// Upload a host tensor onto `act_arena` and record it as a leaf.
    #[inline]
    pub fn leaf(&mut self, t: Tensor) -> Var {
        let buf = self.ctx.upload(&t);
        self.push(buf, GpuNode::Leaf)
    }

    /// Download a single variable (typically a scalar metric after forward/backward).
    #[inline]
    pub fn val(&self, v: Var) -> Tensor {
        self.ctx.download(self.vals[v.0])
    }

    /// Zero-copy buffer accessor.
    #[inline]
    pub fn buf(&self, v: Var) -> DevBuf {
        self.vals[v.0]
    }

    /// Run reverse-mode autodiff on GPU with arena free-list gradient recycling,
    /// accumulating gradients for `leaf_targets` directly into `grad_accum`.
    pub fn backward_into(
        &mut self,
        root: Var,
        leaf_targets: &[(Var, usize)],
        grad_accum: &mut GpuGradBuf,
    ) {
        let n_nodes = self.nodes.len();
        let mut is_target = vec![false; n_nodes];
        for &(v, off) in leaf_targets {
            let len = self.vals[v.0].len();
            assert!(off.checked_add(len).expect("target overflow") <= grad_accum.len(),
                "leaf target out of grad_accum bounds");
            is_target[v.0] = true;
        }

        let mut grads: Vec<Option<*mut f32>> = vec![None; n_nodes];
        let mut free: HashMap<usize, Vec<*mut f32>> = HashMap::new();
        let grad_arena = &mut self.ctx.grad_arena;
        let handle = self.ctx.handle;

        let ensure = |id: usize,
                      vals: &[DevBuf],
                      grads: &mut [Option<*mut f32>],
                      free: &mut HashMap<usize, Vec<*mut f32>>,
                      arena: &mut RocmArena|
         -> *mut f32 {
            if let Some(p) = grads[id] {
                return p;
            }
            let len = vals[id].len();
            if len == 0 {
                grads[id] = Some(std::ptr::null_mut());
                return std::ptr::null_mut();
            }
            let ptr = if let Some(p) = free.get_mut(&len).and_then(Vec::pop) {
                p
            } else {
                arena.alloc_f32(len).expect("RocmCtx grad_arena OOM")
            };
            let e = unsafe { ffi::hipMemsetAsync(ptr as *mut c_void, 0, len * 4, std::ptr::null_mut()) };
            assert_eq!(e, 0, "hipMemsetAsync(node grad): {}", ffi::hip_err_str(e));
            grads[id] = Some(ptr);
            ptr
        };

        let root_len = self.vals[root.0].len();
        assert_eq!(root_len, 1, "backward_into expects scalar root [1,1]");
        let rptr = ensure(root.0, &self.vals, &mut grads, &mut free, grad_arena);
        unsafe { oh::fill_f32(rptr, 1.0, 1).expect("fill root grad") };

        for i in (0..n_nodes).rev() {
            let Some(gi) = grads[i] else { continue };
            let out_buf = self.vals[i];
            let n = out_buf.len();
            if n > 0 {
                match self.nodes[i] {
                    GpuNode::Leaf => {}
                    GpuNode::Add(a, b) => {
                        if a == b {
                            let da = ensure(a, &self.vals, &mut grads, &mut free, grad_arena);
                            unsafe { oh::add_scaled_inplace(da, gi, 2.0, n).expect("add bwd same") };
                        } else {
                            let da = ensure(a, &self.vals, &mut grads, &mut free, grad_arena);
                            let db = ensure(b, &self.vals, &mut grads, &mut free, grad_arena);
                            unsafe {
                                oh::inplace_bin("ops_add_inplace", da, gi, n).expect("add bwd a");
                                oh::inplace_bin("ops_add_inplace", db, gi, n).expect("add bwd b");
                            }
                        }
                    }
                    GpuNode::Sub(a, b) => {
                        if a != b {
                            let da = ensure(a, &self.vals, &mut grads, &mut free, grad_arena);
                            let db = ensure(b, &self.vals, &mut grads, &mut free, grad_arena);
                            unsafe {
                                oh::inplace_bin("ops_add_inplace", da, gi, n).expect("sub bwd a");
                                oh::inplace_bin("ops_sub_inplace", db, gi, n).expect("sub bwd b");
                            }
                        }
                    }
                    GpuNode::Mul(a, b) => {
                        let (va, vb) = (self.vals[a].ptr, self.vals[b].ptr);
                        if a == b {
                            // d(x*x)/dx = 2*x*g — use non-aliasing sequential mul kernel path via tmp
                            let da = ensure(a, &self.vals, &mut grads, &mut free, grad_arena);
                            let tmp = if let Some(p) = free.get_mut(&n).and_then(Vec::pop) { p } else { grad_arena.alloc_f32(n).expect("grad_arena tmp") };
                            unsafe {
                                oh::bin_fwd("ops_mul_fwd", gi, va, tmp, n).expect("mul same tmp");
                                oh::add_scaled_inplace(da, tmp, 2.0, n).expect("mul same acc");
                            }
                            free.entry(n).or_default().push(tmp);
                        } else {
                            let da = ensure(a, &self.vals, &mut grads, &mut free, grad_arena);
                            let db = ensure(b, &self.vals, &mut grads, &mut free, grad_arena);
                            unsafe { oh::mul_bwd_acc(gi, va, vb, da, db, n).expect("mul bwd") };
                        }
                    }
                    GpuNode::ScalarMul(a, s) => {
                        let da = ensure(a, &self.vals, &mut grads, &mut free, grad_arena);
                        unsafe { oh::add_scaled_inplace(da, gi, s, n).expect("scalar_mul bwd") };
                    }
                    GpuNode::Minimum(a, b) => {
                        let (va, vb) = (self.vals[a].ptr, self.vals[b].ptr);
                        if a == b {
                            let da = ensure(a, &self.vals, &mut grads, &mut free, grad_arena);
                            unsafe { oh::inplace_bin("ops_add_inplace", da, gi, n).expect("min bwd same") };
                        } else {
                            let da = ensure(a, &self.vals, &mut grads, &mut free, grad_arena);
                            let db = ensure(b, &self.vals, &mut grads, &mut free, grad_arena);
                            unsafe { oh::minimum_bwd_acc(gi, va, vb, da, db, n).expect("min bwd") };
                        }
                    }
                    GpuNode::Clamp { x, lo, hi } => {
                        let dx = ensure(x, &self.vals, &mut grads, &mut free, grad_arena);
                        let vx = self.vals[x].ptr;
                        unsafe { oh::clamp_bwd_acc(gi, vx, dx, lo, hi, n).expect("clamp bwd") };
                    }
                    GpuNode::MatMul { a, b, n: nn, k, m } => {
                        let (va, vb) = (self.vals[a].ptr, self.vals[b].ptr);
                        let da = ensure(a, &self.vals, &mut grads, &mut free, grad_arena);
                        let db = ensure(b, &self.vals, &mut grads, &mut free, grad_arena);
                        unsafe {
                            oh::gemm_f32(handle, gi, vb, da, nn, m, k, false, true, 1.0, 1.0).expect("matmul bwd dA");
                            oh::gemm_f32(handle, va, gi, db, k, nn, m, true, false, 1.0, 1.0).expect("matmul bwd dB");
                        }
                    }
                    GpuNode::BiasAdd { x, b, n: nn, m } => {
                        let dx = ensure(x, &self.vals, &mut grads, &mut free, grad_arena);
                        let db = ensure(b, &self.vals, &mut grads, &mut free, grad_arena);
                        unsafe {
                            oh::inplace_bin("ops_add_inplace", dx, gi, nn * m).expect("bias bwd dx");
                            oh::col_sum_acc(gi, db, nn, m).expect("bias bwd db");
                        }
                    }
                    GpuNode::Linear { x, w, b, n: nn, k, m } => {
                        let (vx, vw) = (self.vals[x].ptr, self.vals[w].ptr);
                        let dx = ensure(x, &self.vals, &mut grads, &mut free, grad_arena);
                        let dw = ensure(w, &self.vals, &mut grads, &mut free, grad_arena);
                        unsafe {
                            oh::gemm_f32(handle, gi, vw, dx, nn, m, k, false, false, 1.0, 1.0).expect("linear bwd dx");
                            oh::gemm_f32(handle, gi, vx, dw, m, nn, k, true, false, 1.0, 1.0).expect("linear bwd dw");
                            if let Some(bi) = b {
                                let db = ensure(bi, &self.vals, &mut grads, &mut free, grad_arena);
                                oh::col_sum_acc(gi, db, nn, m).expect("linear bwd db");
                            }
                        }
                    }
                    GpuNode::Gelu(a) => {
                        let da = ensure(a, &self.vals, &mut grads, &mut free, grad_arena);
                        unsafe { oh::unary_bwd_acc("ops_gelu_bwd_acc", gi, self.vals[a].ptr, da, n).expect("gelu bwd") };
                    }
                    GpuNode::Relu(a) => {
                        let da = ensure(a, &self.vals, &mut grads, &mut free, grad_arena);
                        unsafe { oh::unary_bwd_acc("ops_relu_bwd_acc", gi, self.vals[a].ptr, da, n).expect("relu bwd") };
                    }
                    GpuNode::Sigmoid(a) => {
                        let da = ensure(a, &self.vals, &mut grads, &mut free, grad_arena);
                        unsafe { oh::unary_bwd_acc("ops_sigmoid_bwd_acc", gi, out_buf.ptr, da, n).expect("sigmoid bwd") };
                    }
                    GpuNode::Softplus(a) => {
                        let da = ensure(a, &self.vals, &mut grads, &mut free, grad_arena);
                        unsafe { oh::unary_bwd_acc("ops_softplus_bwd_acc", gi, self.vals[a].ptr, da, n).expect("softplus bwd") };
                    }
                    GpuNode::Sqrt(a) => {
                        let da = ensure(a, &self.vals, &mut grads, &mut free, grad_arena);
                        unsafe { oh::unary_bwd_acc("ops_sqrt_bwd_acc", gi, out_buf.ptr, da, n).expect("sqrt bwd") };
                    }
                    GpuNode::Cos(a) => {
                        let da = ensure(a, &self.vals, &mut grads, &mut free, grad_arena);
                        unsafe { oh::unary_bwd_acc("ops_cos_bwd_acc", gi, self.vals[a].ptr, da, n).expect("cos bwd") };
                    }
                    GpuNode::Sin(a) => {
                        let da = ensure(a, &self.vals, &mut grads, &mut free, grad_arena);
                        unsafe { oh::unary_bwd_acc("ops_sin_bwd_acc", gi, self.vals[a].ptr, da, n).expect("sin bwd") };
                    }
                    GpuNode::Ln(a) => {
                        let da = ensure(a, &self.vals, &mut grads, &mut free, grad_arena);
                        unsafe { oh::unary_bwd_acc("ops_ln_bwd_acc", gi, self.vals[a].ptr, da, n).expect("ln bwd") };
                    }
                    GpuNode::Recip(a) => {
                        let da = ensure(a, &self.vals, &mut grads, &mut free, grad_arena);
                        unsafe { oh::unary_bwd_acc("ops_recip_bwd_acc", gi, out_buf.ptr, da, n).expect("recip bwd") };
                    }
                    GpuNode::AddScalar(a) => {
                        let da = ensure(a, &self.vals, &mut grads, &mut free, grad_arena);
                        unsafe { oh::inplace_bin("ops_add_inplace", da, gi, n).expect("add_scalar bwd") };
                    }
                    GpuNode::ExpNegClamp { x, lo, hi } => {
                        let dx = ensure(x, &self.vals, &mut grads, &mut free, grad_arena);
                        unsafe { oh::exp_neg_clamp_bwd_acc(gi, self.vals[x].ptr, out_buf.ptr, dx, lo, hi, n).expect("exp_neg_clamp bwd") };
                    }
                    GpuNode::Sum(a) => {
                        let da = ensure(a, &self.vals, &mut grads, &mut free, grad_arena);
                        let an = self.vals[a].len();
                        unsafe { oh::sum_bwd_acc(gi, da, an).expect("sum bwd") };
                    }
                    GpuNode::SoftmaxRows(a) => {
                        let da = ensure(a, &self.vals, &mut grads, &mut free, grad_arena);
                        unsafe { oh::row_op_bwd_acc("ops_softmax_rows_bwd_acc", gi, out_buf.ptr, da, out_buf.rows, out_buf.cols).expect("softmax bwd") };
                    }
                    GpuNode::LogSoftmaxRows(a) => {
                        let da = ensure(a, &self.vals, &mut grads, &mut free, grad_arena);
                        unsafe { oh::row_op_bwd_acc("ops_log_softmax_rows_bwd_acc", gi, out_buf.ptr, da, out_buf.rows, out_buf.cols).expect("log_softmax bwd") };
                    }
                    GpuNode::LayerNorm { x, scale, bias, n: nn, d, eps } => {
                        let dx = ensure(x, &self.vals, &mut grads, &mut free, grad_arena);
                        let ds = ensure(scale, &self.vals, &mut grads, &mut free, grad_arena);
                        let db = ensure(bias, &self.vals, &mut grads, &mut free, grad_arena);
                        unsafe { oh::layernorm_bwd_acc(gi, self.vals[x].ptr, self.vals[scale].ptr, dx, ds, db, nn, d, eps).expect("layernorm bwd") };
                    }
                    GpuNode::RmsNorm { x, scale, n: nn, d, eps } => {
                        let dx = ensure(x, &self.vals, &mut grads, &mut free, grad_arena);
                        let ds = ensure(scale, &self.vals, &mut grads, &mut free, grad_arena);
                        unsafe { oh::rmsnorm_bwd_acc(gi, self.vals[x].ptr, self.vals[scale].ptr, dx, ds, nn, d, eps).expect("rmsnorm bwd") };
                    }
                    GpuNode::Bmm { a, b, e, n: nn, k, m, tb } => {
                        let (va, vb) = (self.vals[a].ptr, self.vals[b].ptr);
                        let da = ensure(a, &self.vals, &mut grads, &mut free, grad_arena);
                        let db = ensure(b, &self.vals, &mut grads, &mut free, grad_arena);
                        unsafe {
                            if tb {
                                oh::bmm_f32(handle, gi, vb, da, e, nn, m, k, false, false, 1.0, 1.0).expect("bmm tb bwd dA");
                                oh::bmm_f32(handle, gi, va, db, e, m, nn, k, true, false, 1.0, 1.0).expect("bmm tb bwd dB");
                            } else {
                                oh::bmm_f32(handle, gi, vb, da, e, nn, m, k, false, true, 1.0, 1.0).expect("bmm bwd dA");
                                oh::bmm_f32(handle, va, gi, db, e, k, nn, m, true, false, 1.0, 1.0).expect("bmm bwd dB");
                            }
                        }
                    }
                    GpuNode::Permute4 { x, dims, perm } => {
                        let dx = ensure(x, &self.vals, &mut grads, &mut free, grad_arena);
                        let od = permuted_dims(dims, perm);
                        let is = strides4(dims);
                        let ps = [is[perm[0]], is[perm[1]], is[perm[2]], is[perm[3]]];
                        unsafe { oh::permute4_bwd_acc(gi, dx, od, ps).expect("permute4 bwd") };
                    }
                    GpuNode::GatherCols { x, idx_ptr, p } => {
                        let dx = ensure(x, &self.vals, &mut grads, &mut free, grad_arena);
                        unsafe { oh::gather_cols_bwd_acc(gi, idx_ptr, dx, self.vals[x].rows, self.vals[x].cols, p).expect("gather_cols bwd") };
                    }
                    GpuNode::GroupedLinear { x, w, b, g, ki, ko } => {
                        let (vx, vw) = (self.vals[x].ptr, self.vals[w].ptr);
                        let dx = ensure(x, &self.vals, &mut grads, &mut free, grad_arena);
                        let dw = ensure(w, &self.vals, &mut grads, &mut free, grad_arena);
                        let db = ensure(b, &self.vals, &mut grads, &mut free, grad_arena);
                        let nn = self.vals[x].rows;
                        unsafe { oh::grouped_linear_bwd_acc(gi, vx, vw, dx, dw, db, nn, g, ki, ko).expect("grouped_linear bwd") };
                    }
                    GpuNode::GroupedGlu { x, g, h } => {
                        let dx = ensure(x, &self.vals, &mut grads, &mut free, grad_arena);
                        let nn = self.vals[x].rows;
                        unsafe { oh::grouped_glu_bwd_acc(gi, self.vals[x].ptr, dx, nn, g, h).expect("grouped_glu bwd") };
                    }
                    GpuNode::MulRow { x, r } => {
                        let (vx, vr) = (self.vals[x].ptr, self.vals[r].ptr);
                        let dx = ensure(x, &self.vals, &mut grads, &mut free, grad_arena);
                        let dr = ensure(r, &self.vals, &mut grads, &mut free, grad_arena);
                        unsafe { oh::mul_row_bwd_acc(gi, vx, vr, dx, dr, out_buf.rows, out_buf.cols).expect("mul_row bwd") };
                    }
                    GpuNode::VCat { list } => {
                        let mut off = 0usize;
                        for &src in &self.varlists[list] {
                            let len = self.vals[src].len();
                            if len > 0 {
                                let ds = ensure(src, &self.vals, &mut grads, &mut free, grad_arena);
                                unsafe { oh::inplace_bin("ops_add_inplace", ds, gi.add(off), len).expect("vcat bwd") };
                                off += len;
                            }
                        }
                    }
                    GpuNode::RepeatRows { x, times } => {
                        let dx = ensure(x, &self.vals, &mut grads, &mut free, grad_arena);
                        unsafe { oh::repeat_rows_bwd_acc(gi, dx, self.vals[x].rows, self.vals[x].cols, times).expect("repeat_rows bwd") };
                    }
                    GpuNode::SliceRows { x, start_elem } => {
                        let dx = ensure(x, &self.vals, &mut grads, &mut free, grad_arena);
                        unsafe { oh::inplace_bin("ops_add_inplace", dx.add(start_elem), gi, n).expect("slice_rows bwd") };
                    }
                    GpuNode::Reshape(a) => {
                        let da = ensure(a, &self.vals, &mut grads, &mut free, grad_arena);
                        unsafe { oh::inplace_bin("ops_add_inplace", da, gi, n).expect("reshape bwd") };
                    }
                    GpuNode::HCat { a, b, n: nn, ca, cb } => {
                        let da = ensure(a, &self.vals, &mut grads, &mut free, grad_arena);
                        let db = ensure(b, &self.vals, &mut grads, &mut free, grad_arena);
                        unsafe { oh::hcat_bwd_acc(gi, da, db, nn, ca, cb).expect("hcat bwd") };
                    }
                    GpuNode::SliceCols { x, start, len } => {
                        let dx = ensure(x, &self.vals, &mut grads, &mut free, grad_arena);
                        unsafe { oh::slice_cols_bwd_acc(gi, dx, self.vals[x].rows, self.vals[x].cols, start, len).expect("slice_cols bwd") };
                    }
                    GpuNode::ScaleBy { x, s } => {
                        let (vx, vs) = (self.vals[x].ptr, self.vals[s].ptr);
                        let dx = ensure(x, &self.vals, &mut grads, &mut free, grad_arena);
                        let ds = ensure(s, &self.vals, &mut grads, &mut free, grad_arena);
                        unsafe { oh::scale_by_bwd_acc(gi, vx, vs, dx, ds, n).expect("scale_by bwd") };
                    }
                }
            }
            if !is_target[i] {
                grads[i] = None;
                if n > 0 {
                    free.entry(n).or_default().push(gi);
                }
            }
        }

        // Accumulate target leaf gradients directly into caller's persistent GpuGradBuf
        let dst_base = grad_accum.as_mut_ptr();
        for &(v, off) in leaf_targets {
            if let Some(gv) = grads[v.0] {
                let len = self.vals[v.0].len();
                if len > 0 {
                    unsafe {
                        oh::inplace_bin("ops_add_inplace", dst_base.add(off), gv, len)
                            .expect("accumulate leaf grad");
                    }
                }
            }
        }
    }

    /// Convenience helper for parity tests: download gradients for `leaves`.
    pub fn backward_collect(&mut self, root: Var, leaves: &[Var]) -> Vec<Tensor> {
        let mut total = 0usize;
        let mut targets = Vec::with_capacity(leaves.len());
        for &v in leaves {
            targets.push((v, total));
            total += self.vals[v.0].len();
        }
        let mut acc = GpuGradBuf::new(total).expect("GpuGradBuf::new");
        self.backward_into(root, &targets, &mut acc);
        let mut flat = vec![0.0f32; total];
        acc.download(&mut flat).expect("download grads");
        leaves
            .iter()
            .zip(targets.iter())
            .map(|(&v, &(_, off))| {
                let b = self.vals[v.0];
                Tensor {
                    data: flat[off..off + b.len()].to_vec(),
                    rows: b.rows,
                    cols: b.cols,
                }
            })
            .collect()
    }
}

impl Ops for RocmTape<'_> {
    type Val = Var;
    fn constant(&mut self, t: Tensor) -> Var { self.leaf(t) }
    fn matmul(&mut self, a: &Var, b: &Var) -> Var {
        let (va, vb) = (self.vals[a.0], self.vals[b.0]);
        let out = self.ctx.fwd_matmul(va, vb);
        self.push(out, GpuNode::MatMul { a: a.0, b: b.0, n: va.rows, k: va.cols, m: vb.cols })
    }
    fn bias_add(&mut self, x: &Var, b: &Var) -> Var {
        let (vx, vb) = (self.vals[x.0], self.vals[b.0]);
        let out = self.ctx.fwd_bias_add(vx, vb);
        self.push(out, GpuNode::BiasAdd { x: x.0, b: b.0, n: vx.rows, m: vx.cols })
    }
    fn add(&mut self, a: &Var, b: &Var) -> Var {
        let (va, vb) = (self.vals[a.0], self.vals[b.0]);
        let out = self.ctx.fwd_bin("ops_add_fwd", va, vb);
        self.push(out, GpuNode::Add(a.0, b.0))
    }
    fn sub(&mut self, a: &Var, b: &Var) -> Var {
        let (va, vb) = (self.vals[a.0], self.vals[b.0]);
        let out = self.ctx.fwd_bin("ops_sub_fwd", va, vb);
        self.push(out, GpuNode::Sub(a.0, b.0))
    }
    fn mul(&mut self, a: &Var, b: &Var) -> Var {
        let (va, vb) = (self.vals[a.0], self.vals[b.0]);
        let out = self.ctx.fwd_bin("ops_mul_fwd", va, vb);
        self.push(out, GpuNode::Mul(a.0, b.0))
    }
    fn scalar_mul(&mut self, a: &Var, s: f32) -> Var {
        let va = self.vals[a.0];
        let out = self.ctx.fwd_scalar("ops_scalar_mul_fwd", va, s);
        self.push(out, GpuNode::ScalarMul(a.0, s))
    }
    fn minimum(&mut self, a: &Var, b: &Var) -> Var {
        let (va, vb) = (self.vals[a.0], self.vals[b.0]);
        let out = self.ctx.fwd_bin("ops_minimum_fwd", va, vb);
        self.push(out, GpuNode::Minimum(a.0, b.0))
    }
    fn clamp(&mut self, x: &Var, lo: f32, hi: f32) -> Var {
        let vx = self.vals[x.0];
        let out = self.ctx.fwd_clamp(vx, lo, hi);
        self.push(out, GpuNode::Clamp { x: x.0, lo, hi })
    }
    fn gelu(&mut self, a: &Var) -> Var {
        let va = self.vals[a.0];
        let out = self.ctx.fwd_unary("ops_gelu_fwd", va);
        self.push(out, GpuNode::Gelu(a.0))
    }
    fn relu(&mut self, a: &Var) -> Var {
        let va = self.vals[a.0];
        let out = self.ctx.fwd_unary("ops_relu_fwd", va);
        self.push(out, GpuNode::Relu(a.0))
    }
    fn sum(&mut self, a: &Var) -> Var {
        let va = self.vals[a.0];
        let out = self.ctx.fwd_sum(va);
        self.push(out, GpuNode::Sum(a.0))
    }
    fn shape(&self, a: &Var) -> (usize, usize) { self.vals[a.0].shape() }
    fn linear(&mut self, x: &Var, w: &Var, b: Option<&Var>) -> Var {
        let (vx, vw) = (self.vals[x.0], self.vals[w.0]);
        let vb = b.map(|bv| self.vals[bv.0]);
        let out = self.ctx.fwd_linear(vx, vw, vb);
        self.push(out, GpuNode::Linear { x: x.0, w: w.0, b: b.map(|bv| bv.0), n: vx.rows, k: vx.cols, m: vw.rows })
    }
    fn softmax_rows(&mut self, x: &Var) -> Var {
        let vx = self.vals[x.0];
        let out = self.ctx.fwd_row_op("ops_softmax_rows_fwd", vx);
        self.push(out, GpuNode::SoftmaxRows(x.0))
    }
    fn log_softmax_rows(&mut self, x: &Var) -> Var {
        let vx = self.vals[x.0];
        let out = self.ctx.fwd_row_op("ops_log_softmax_rows_fwd", vx);
        self.push(out, GpuNode::LogSoftmaxRows(x.0))
    }
    fn bmm(&mut self, a: &Var, b: &Var, e: usize, n: usize, k: usize, m: usize, tb: bool) -> Var {
        let (va, vb) = (self.vals[a.0], self.vals[b.0]);
        let out = self.ctx.fwd_bmm(va, vb, e, n, k, m, tb);
        self.push(out, GpuNode::Bmm { a: a.0, b: b.0, e, n, k, m, tb })
    }
    fn permute4(&mut self, x: &Var, dims: [usize; 4], perm: [usize; 4]) -> Var {
        let vx = self.vals[x.0];
        let out = self.ctx.fwd_permute4(vx, dims, perm);
        self.push(out, GpuNode::Permute4 { x: x.0, dims, perm })
    }
    fn gather_cols(&mut self, x: &Var, idx: &[usize]) -> Var {
        let vx = self.vals[x.0];
        for &s in idx { assert!(s < vx.cols, "gather_cols out of bounds"); }
        let idx_ptr = self.ctx.cached_indices(idx);
        let out = self.ctx.fwd_gather_cols(vx, idx_ptr, idx.len());
        self.push(out, GpuNode::GatherCols { x: x.0, idx_ptr, p: idx.len() })
    }
    fn grouped_linear(&mut self, x: &Var, w: &Var, b: &Var, g: usize, ki: usize, ko: usize) -> Var {
        let (vx, vw, vb) = (self.vals[x.0], self.vals[w.0], self.vals[b.0]);
        let out = self.ctx.fwd_grouped_linear(vx, vw, vb, g, ki, ko);
        self.push(out, GpuNode::GroupedLinear { x: x.0, w: w.0, b: b.0, g, ki, ko })
    }
    fn grouped_glu(&mut self, x: &Var, g: usize, h: usize) -> Var {
        let vx = self.vals[x.0];
        let out = self.ctx.fwd_grouped_glu(vx, g, h);
        self.push(out, GpuNode::GroupedGlu { x: x.0, g, h })
    }
    fn mul_row(&mut self, x: &Var, r: &Var) -> Var {
        let (vx, vr) = (self.vals[x.0], self.vals[r.0]);
        let out = self.ctx.fwd_mul_row(vx, vr);
        self.push(out, GpuNode::MulRow { x: x.0, r: r.0 })
    }
    fn sqrt(&mut self, x: &Var) -> Var {
        let vx = self.vals[x.0];
        let out = self.ctx.fwd_unary("ops_sqrt_fwd", vx);
        self.push(out, GpuNode::Sqrt(x.0))
    }
    fn cos(&mut self, x: &Var) -> Var {
        let vx = self.vals[x.0];
        let out = self.ctx.fwd_unary("ops_cos_fwd", vx);
        self.push(out, GpuNode::Cos(x.0))
    }
    fn sin(&mut self, x: &Var) -> Var {
        let vx = self.vals[x.0];
        let out = self.ctx.fwd_unary("ops_sin_fwd", vx);
        self.push(out, GpuNode::Sin(x.0))
    }
    fn ln(&mut self, x: &Var) -> Var {
        let vx = self.vals[x.0];
        let out = self.ctx.fwd_unary("ops_ln_fwd", vx);
        self.push(out, GpuNode::Ln(x.0))
    }
    fn exp_neg_clamp(&mut self, x: &Var, lo: f32, hi: f32) -> Var {
        let vx = self.vals[x.0];
        let out = self.ctx.fwd_exp_neg_clamp(vx, lo, hi);
        self.push(out, GpuNode::ExpNegClamp { x: x.0, lo, hi })
    }
    fn vcat(&mut self, parts: &[Var]) -> Var {
        let bufs: Vec<DevBuf> = parts.iter().map(|p| self.vals[p.0]).collect();
        let out = self.ctx.vcat_exec(&bufs);
        let list = self.varlists.len();
        self.varlists.push(parts.iter().map(|p| p.0).collect());
        self.push(out, GpuNode::VCat { list })
    }
    fn repeat_rows(&mut self, x: &Var, times: usize) -> Var {
        let vx = self.vals[x.0];
        let out = self.ctx.fwd_repeat_rows(vx, times);
        self.push(out, GpuNode::RepeatRows { x: x.0, times })
    }
    fn sigmoid(&mut self, x: &Var) -> Var {
        let vx = self.vals[x.0];
        let out = self.ctx.fwd_unary("ops_sigmoid_fwd", vx);
        self.push(out, GpuNode::Sigmoid(x.0))
    }
    fn softplus(&mut self, x: &Var) -> Var {
        let vx = self.vals[x.0];
        let out = self.ctx.fwd_unary("ops_softplus_fwd", vx);
        self.push(out, GpuNode::Softplus(x.0))
    }
    fn layer_norm(&mut self, x: &Var, scale: &Var, bias: &Var, eps: f32) -> Var {
        let (vx, vs, vb) = (self.vals[x.0], self.vals[scale.0], self.vals[bias.0]);
        let out = self.ctx.fwd_layernorm(vx, vs, vb, eps);
        self.push(out, GpuNode::LayerNorm { x: x.0, scale: scale.0, bias: bias.0, n: vx.rows, d: vx.cols, eps })
    }
    fn rms_norm(&mut self, x: &Var, scale: &Var, eps: f32) -> Var {
        let (vx, vs) = (self.vals[x.0], self.vals[scale.0]);
        let out = self.ctx.fwd_rmsnorm(vx, vs, eps);
        self.push(out, GpuNode::RmsNorm { x: x.0, scale: scale.0, n: vx.rows, d: vx.cols, eps })
    }
    fn add_scalar(&mut self, x: &Var, s: f32) -> Var {
        let vx = self.vals[x.0];
        let out = self.ctx.fwd_scalar("ops_add_scalar_fwd", vx, s);
        self.push(out, GpuNode::AddScalar(x.0))
    }
    fn recip(&mut self, x: &Var) -> Var {
        let vx = self.vals[x.0];
        let out = self.ctx.fwd_unary("ops_recip_fwd", vx);
        self.push(out, GpuNode::Recip(x.0))
    }
    fn slice_rows(&mut self, x: &Var, start: usize, rows: usize) -> Var {
        let vx = self.vals[x.0];
        let end = start.checked_add(rows).expect("slice_rows overflow");
        assert!(end <= vx.rows, "slice_rows out of bounds ({end} > {})", vx.rows);
        let start_elem = start * vx.cols;
        let ptr = if rows == 0 || vx.cols == 0 {
            vx.ptr
        } else {
            unsafe { vx.ptr.add(start_elem) }
        };
        let out = DevBuf { ptr, rows, cols: vx.cols };
        self.push(out, GpuNode::SliceRows { x: x.0, start_elem })
    }
    fn reshape(&mut self, x: &Var, rows: usize, cols: usize) -> Var {
        let vx = self.vals[x.0];
        assert_eq!(vx.len(), rows.checked_mul(cols).expect("reshape overflow"), "reshape size");
        self.push(DevBuf { ptr: vx.ptr, rows, cols }, GpuNode::Reshape(x.0))
    }
    fn hcat(&mut self, a: &Var, b: &Var) -> Var {
        let (va, vb) = (self.vals[a.0], self.vals[b.0]);
        let out = self.ctx.fwd_hcat(va, vb);
        self.push(out, GpuNode::HCat { a: a.0, b: b.0, n: va.rows, ca: va.cols, cb: vb.cols })
    }
    fn slice_cols(&mut self, x: &Var, start: usize, len: usize) -> Var {
        let vx = self.vals[x.0];
        let out = self.ctx.fwd_slice_cols(vx, start, len);
        self.push(out, GpuNode::SliceCols { x: x.0, start, len })
    }
    fn scale_by(&mut self, x: &Var, s: &Var) -> Var {
        let (vx, vs) = (self.vals[x.0], self.vals[s.0]);
        let out = self.ctx.fwd_scale_by(vx, vs);
        self.push(out, GpuNode::ScaleBy { x: x.0, s: s.0 })
    }
    fn to_tensor(&self, x: &Var) -> Tensor {
        self.ctx.download(self.vals[x.0])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Tape;

    fn mk_tensor(r: usize, c: usize, seed: f32) -> Tensor {
        let data: Vec<f32> = (0..r * c)
            .map(|i| ((i as f32 * 0.37 + seed).sin()) * 0.6)
            .collect();
        Tensor { data, rows: r, cols: c }
    }

    fn build_all_ops<O: Ops>(o: &mut O, leaves: &[Tensor]) -> (O::Val, Vec<O::Val>) {
        let lv: Vec<O::Val> = leaves.iter().cloned().map(|t| o.constant(t)).collect();
        let (x, w, b, s, g_w, g_b, ln_g, ln_b, a, c, sc, rv, x_pos, bmm_a, bmm_b, bmm_bt) = (
            &lv[0], &lv[1], &lv[2], &lv[3], &lv[4], &lv[5], &lv[6], &lv[7],
            &lv[8], &lv[9], &lv[10], &lv[11], &lv[12], &lv[13], &lv[14], &lv[15],
        );
        let lin = o.linear(x, w, Some(b));
        let mm = o.matmul(&lin, a);
        let ba = o.bias_add(&mm, ln_b);
        let ln1 = o.layer_norm(&ba, ln_g, ln_b, 1e-5);
        let rn1 = o.rms_norm(&ln1, ln_g, 1e-5);
        let sm = o.softmax_rows(&rn1);
        let lsm = o.log_softmax_rows(&rn1);
        let mx = o.add(&sm, &lsm);
        let subv = o.sub(&mx, &ba);
        let mulv = o.mul(&subv, &subv);
        let mr = o.mul_row(&mulv, rv);
        let scv = o.scale_by(&mr, sc);
        let minv = o.minimum(&scv, c);
        let clv = o.clamp(&minv, -0.5, 0.5);
        let gl = o.gelu(&clv);
        let gl_p = o.add_scalar(&gl, 0.1);
        let rl = o.relu(&gl_p);
        let sg = o.sigmoid(&rl);
        let sp = o.softplus(&sg);
        let sp_p = o.add_scalar(&sp, 0.2);
        let sq = o.sqrt(&sp_p);
        let cs = o.cos(&sq);
        let sn = o.sin(&cs);
        let pos_sp = o.abs_like_pos(x_pos);
        let pos_p = o.add_scalar(&pos_sp, 0.5);
        let lnv = o.ln(&pos_p);
        let lnv_p = o.add_scalar(&lnv, 2.0);
        let rc = o.recip(&lnv_p);
        let sn_rc = o.add(&sn, &rc);
        let enc = o.exp_neg_clamp(&sn_rc, -0.3, 0.3);
        let slc = o.slice_cols(&enc, 1, 4);
        let slc0 = o.slice_cols(&enc, 0, 2);
        let hc = o.hcat(&slc, &slc0);
        let slc2 = o.slice_cols(&enc, 0, 6);
        let vc = o.vcat(&[hc.clone(), slc2]);
        let rp = o.repeat_rows(&vc, 2);
        let sr = o.slice_rows(&rp, 1, 4);
        let gc = o.gather_cols(&sr, &[0, 2, 2, 5]);
        let rsh = o.reshape(&gc, 2, 8);
        let p4 = o.permute4(&rsh, [1, 2, 2, 4], [0, 2, 1, 3]);
        let p4_r = o.reshape(&p4, 2, 8);
        let glin = o.grouped_linear(&p4_r, g_w, g_b, 2, 4, 6);
        let gglu = o.grouped_glu(&glin, 2, 3);
        let bm1 = o.bmm(bmm_a, bmm_b, 2, 3, 4, 5, false);
        let bm2 = o.bmm(bmm_a, bmm_bt, 2, 3, 4, 5, true);
        let bms = o.add(&bm1, &bm2);
        let l_gg = o.sum(&gglu);
        let l_bm = o.sum(&bms);
        let s_sc = o.scalar_mul(s, 0.7);
        let l_s = o.sum(&s_sc);
        let l_bs = o.add(&l_bm, &l_s);
        let loss = o.add(&l_gg, &l_bs);
        (loss, lv)
    }

    trait AbsHelper: Ops {
        fn abs_like_pos(&mut self, x: &Self::Val) -> Self::Val {
            self.softplus(x)
        }
    }
    impl<T: Ops> AbsHelper for T {}

    #[test]
    fn rocm_tape_matches_cpu_tape_all_ops() {
        let mut ctx = match RocmCtx::new(32 * 1024 * 1024, 16 * 1024 * 1024) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("skipping rocm_tape_matches_cpu_tape_all_ops: {e}");
                return;
            }
        };
        let leaves = vec![
            mk_tensor(4, 6, 0.1),  // x
            mk_tensor(8, 6, 0.5),  // w
            mk_tensor(1, 8, 0.9),  // b
            mk_tensor(3, 2, 1.3),  // s
            mk_tensor(2, 24, 1.7), // g_w [g=2, ko=6, ki=4]
            mk_tensor(1, 12, 2.1), // g_b [g=2, ko=6]
            mk_tensor(1, 6, 2.5),  // ln_g
            mk_tensor(1, 6, 2.9),  // ln_b
            mk_tensor(8, 6, 3.3),  // a
            mk_tensor(4, 6, 3.7),  // c
            mk_tensor(1, 1, 4.1),  // sc
            mk_tensor(1, 6, 4.5),  // rv
            mk_tensor(4, 6, 4.9),  // x_pos
            mk_tensor(6, 4, 5.3),  // bmm_a [e=2, n=3, k=4]
            mk_tensor(8, 5, 5.7),  // bmm_b [e=2, k=4, m=5]
            mk_tensor(10, 4, 6.1), // bmm_bt [e=2, m=5, k=4]
        ];
        let mut cpu_tape = Tape::new();
        let (cpu_loss, cpu_lv) = build_all_ops(&mut cpu_tape, &leaves);
        let cpu_loss_val = cpu_tape.val(cpu_loss).data[0];
        let cpu_g = cpu_tape.backward(cpu_loss);

        let mut gpu_tape = RocmTape::new(&mut ctx);
        let (gpu_loss, gpu_lv) = build_all_ops(&mut gpu_tape, &leaves);
        let gpu_loss_val = gpu_tape.val(gpu_loss).data[0];
        let gpu_g = gpu_tape.backward_collect(gpu_loss, &gpu_lv);

        assert!((cpu_loss_val - gpu_loss_val).abs() < 1e-3, "loss diff: cpu={cpu_loss_val} gpu={gpu_loss_val}");
        for (i, (&cv, gg)) in cpu_lv.iter().zip(gpu_g.iter()).enumerate() {
            let cg = &cpu_g.get(cv).data;
            let max_d = cg.iter().zip(&gg.data).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_d < 5e-3, "leaf {i} grad mismatch: max_d={max_d}");
        }
    }

    #[test]
    fn rocm_upload_download_many_roundtrip() {
        let mut ctx = match RocmCtx::new(4 * 1024 * 1024, 1024 * 1024) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("skipping rocm_upload_download_many_roundtrip: {e}");
                return;
            }
        };
        let t0 = mk_tensor(3, 5, 0.25);
        let t_empty = Tensor { data: Vec::new(), rows: 0, cols: 4 };
        let t2 = mk_tensor(1, 1, -1.5);
        let t3 = mk_tensor(7, 13, 2.75);
        let bufs = ctx.upload_many(&[&t0, &t_empty, &t2, &t3]);
        assert_eq!(bufs.len(), 4);
        assert!(bufs[1].as_ptr().is_null());
        // Verify 256-byte (64-f32) alignment on non-empty buffers
        for (i, b) in bufs.iter().enumerate() {
            if !b.is_empty() {
                assert_eq!((b.as_ptr() as usize) % 256, 0, "buf {i} not 256B aligned");
            }
        }
        let got = ctx.download_many(&bufs);
        assert_eq!(got.len(), 4);
        for (i, (orig, out)) in [&t0, &t_empty, &t2, &t3].iter().zip(got.iter()).enumerate() {
            assert_eq!((orig.rows, orig.cols), (out.rows, out.cols), "shape {i}");
            assert_eq!(orig.data, out.data, "data {i}");
        }
        // All-empty edge case
        let empty_bufs = ctx.upload_many(&[&t_empty]);
        let empty_got = ctx.download_many(&empty_bufs);
        assert_eq!(empty_got.len(), 1);
        assert!(empty_got[0].data.is_empty());
        ctx.reset();
    }

    #[test]
    fn rocm_gather_scatter_rows_batched() {
        let mut ctx = match RocmCtx::new(4 * 1024 * 1024, 1024 * 1024) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("skipping rocm_gather_scatter_rows_batched: {e}");
                return;
            }
        };
        let (planes, n_slots, cols) = (4usize, 6usize, 5usize);
        let mut pool = GpuTensor::new_zeros(planes * n_slots, cols).expect("pool");
        let init: Vec<f32> = (0..planes * n_slots * cols).map(|i| i as f32 * 0.25).collect();
        pool.upload(&init).expect("upload");

        // Gather planes=4, non-contiguous indices [4, 1, 5]
        let idx_host = [4i32, 1, 5];
        let idx = ctx.upload_i32(&idx_host);
        let g = ctx.gather_rows_batched(pool.as_dev_buf(), idx, planes, n_slots);
        let gt = ctx.download(g);
        assert_eq!((gt.rows, gt.cols), (planes * 3, cols));
        for p in 0..planes {
            for (r, &slot) in idx_host.iter().enumerate() {
                for c in 0..cols {
                    let want = init[(p * n_slots + slot as usize) * cols + c];
                    let got = gt.data[(p * 3 + r) * cols + c];
                    assert_eq!(got, want, "gather mismatch p={p} r={r} c={c}");
                }
            }
        }

        // Scatter back modified values (planes=4)
        let upd_t = mk_tensor(planes * 3, cols, 3.1);
        let upd = ctx.upload(&upd_t);
        ctx.scatter_rows_batched(upd, idx, pool.as_dev_buf(), planes, n_slots);
        let after = ctx.download(pool.as_dev_buf());
        for p in 0..planes {
            for slot in 0..n_slots {
                for c in 0..cols {
                    let got = after.data[(p * n_slots + slot) * cols + c];
                    let want = if let Some(r) = idx_host.iter().position(|&s| s as usize == slot) {
                        upd_t.data[(p * 3 + r) * cols + c]
                    } else {
                        init[(p * n_slots + slot) * cols + c]
                    };
                    assert_eq!(got, want, "scatter mismatch p={p} slot={slot} c={c}");
                }
            }
        }

        // Broadcast scatter (planes=1, src_rows=1 → slots [2, 0])
        let mut bpool = GpuTensor::new_zeros(n_slots, cols).expect("bpool");
        let bval_t = mk_tensor(1, cols, -1.2);
        let bval = ctx.upload(&bval_t);
        let bidx = ctx.upload_i32(&[2, 0]);
        ctx.scatter_rows_batched(bval, bidx, bpool.as_dev_buf(), 1, n_slots);
        let bafter = ctx.download(bpool.as_dev_buf());
        for slot in 0..n_slots {
            for c in 0..cols {
                let want = if slot == 2 || slot == 0 { bval_t.data[c] } else { 0.0 };
                assert_eq!(bafter.data[slot * cols + c], want, "bcast slot={slot} c={c}");
            }
        }
        ctx.reset();
    }
}
