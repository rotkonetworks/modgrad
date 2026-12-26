//! Zero-copy mmap-backed GGUF quantized matrix views and upload helpers.

#[cfg(feature = "rocm")]
use modgrad_device::backend::HipBuffer;
use modgrad_device::kfd::gguf::{dequantize_row_into, dequantize_tensor, GgmlType, GgufFile};
use rayon::prelude::*;

/// Descriptor for a 2D or 3D quantized matrix living directly inside a GGUF mmap.
#[derive(Debug, Clone, Copy)]
pub struct QuantView {
    /// Absolute byte offset in the mmap.
    pub file_offset: usize,
    pub dtype: GgmlType,
    pub n_cols: usize,
    pub n_rows: usize,
    pub row_bytes: usize,
}

impl QuantView {
    /// Validate and construct a 2D quantized view `[expect_cols, expect_rows]` from a GGUF file.
    pub fn from_gguf(gguf: &GgufFile, name: &str, expect_cols: usize, expect_rows: usize) -> Result<Self, String> {
        let info = gguf.tensors.get(name).ok_or_else(|| format!("missing GGUF tensor: {name}"))?;
        if info.dims.len() != 2 || info.dims[0] != expect_cols || info.dims[1] != expect_rows {
            return Err(format!(
                "tensor {name} shape mismatch: got {:?}, expected [{expect_cols}, {expect_rows}]",
                info.dims
            ));
        }
        let (bb, be) = info.dtype.block_size();
        if bb == 0 || expect_cols % be != 0 {
            return Err(format!(
                "tensor {name} unsupported dtype {:?} or unaligned cols {expect_cols} (block_elems={be})",
                info.dtype
            ));
        }
        Ok(Self {
            file_offset: gguf.data_offset + info.offset,
            dtype: info.dtype,
            n_cols: expect_cols,
            n_rows: expect_rows,
            row_bytes: (expect_cols / be) * bb,
        })
    }

    /// Validate and construct a 3D expert tensor view `[expect_cols, expect_rows_per_exp, expect_experts]`.
    /// Returns `(view, expert_bytes)`.
    pub fn expert_from_gguf(
        gguf: &GgufFile,
        name: &str,
        expect_cols: usize,
        expect_rows_per_exp: usize,
        expect_experts: usize,
    ) -> Result<(Self, usize), String> {
        let info = gguf.tensors.get(name).ok_or_else(|| format!("missing GGUF tensor: {name}"))?;
        if info.dims.len() != 3
            || info.dims[0] != expect_cols
            || info.dims[1] != expect_rows_per_exp
            || info.dims[2] != expect_experts
        {
            return Err(format!(
                "tensor {name} shape mismatch: got {:?}, expected [{expect_cols}, {expect_rows_per_exp}, {expect_experts}]",
                info.dims
            ));
        }
        let (bb, be) = info.dtype.block_size();
        if bb == 0 || expect_cols % be != 0 {
            return Err(format!(
                "tensor {name} unsupported dtype {:?} or unaligned cols {expect_cols} (block_elems={be})",
                info.dtype
            ));
        }
        let row_bytes = (expect_cols / be) * bb;
        let expert_bytes = row_bytes * expect_rows_per_exp;
        Ok((
            Self {
                file_offset: gguf.data_offset + info.offset,
                dtype: info.dtype,
                n_cols: expect_cols,
                n_rows: expect_rows_per_exp,
                row_bytes,
            },
            expert_bytes,
        ))
    }

    /// Compute `W @ x` in parallel on CPU directly from quantized mmap bytes.
    #[inline]
    pub fn matvec(&self, mmap: &[u8], x: &[f32]) -> Vec<f32> {
        self.matvec_offset_rows(mmap, self.file_offset, self.n_rows, x)
    }

    /// Compute `W[base_off..][0..n_rows] @ x` in parallel on CPU directly from quantized mmap bytes.
    #[inline]
    pub fn matvec_offset_rows(&self, mmap: &[u8], base_off: usize, n_rows: usize, x: &[f32]) -> Vec<f32> {
        debug_assert_eq!(x.len(), self.n_cols);
        let mut out = vec![0.0f32; n_rows];
        let cols = self.n_cols;
        let rb = self.row_bytes;
        let dt = self.dtype;
        let chunk = if n_rows >= 4096 { 256 } else { 64 };
        out.par_chunks_mut(chunk)
            .enumerate()
            .for_each_init(
                || vec![0.0f32; cols],
                |scratch, (ci, slice)| {
                    let r0 = ci * chunk;
                    for (local, dst) in slice.iter_mut().enumerate() {
                        let off = base_off + (r0 + local) * rb;
                        dequantize_row_into(dt, &mmap[off..off + rb], scratch);
                        *dst = dot_f32(scratch, x);
                    }
                },
            );
        out
    }

    /// Dequantize a single row into a fresh `Vec<f32>`.
    #[inline]
    pub fn read_row(&self, mmap: &[u8], row: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; self.n_cols];
        let off = self.file_offset + row * self.row_bytes;
        dequantize_row_into(self.dtype, &mmap[off..off + self.row_bytes], &mut out);
        out
    }
}

/// 4-way unrolled dot product of two `f32` slices.
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut i = 0;
    while i + 4 <= n {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        i += 4;
    }
    let mut s = (s0 + s1) + (s2 + s3);
    while i < n {
        s += a[i] * b[i];
        i += 1;
    }
    s
}

/// Dequantize a named GGUF tensor into a `Vec<f32>`.
pub fn load_f32(gguf: &GgufFile, mmap: &[u8], name: &str) -> Result<Vec<f32>, String> {
    let info = gguf.tensors.get(name).ok_or_else(|| format!("missing GGUF tensor: {name}"))?;
    let n = info.n_elements();
    let bytes = info.data_bytes();
    let off = gguf.data_offset + info.offset;
    Ok(dequantize_tensor(info.dtype, &mmap[off..off + bytes], n))
}

/// Dequantize an optional named GGUF tensor into a `Vec<f32>`.
pub fn load_f32_opt(gguf: &GgufFile, mmap: &[u8], name: &str) -> Result<Option<Vec<f32>>, String> {
    if gguf.tensors.contains_key(name) {
        Ok(Some(load_f32(gguf, mmap, name)?))
    } else {
        Ok(None)
    }
}

/// Transpose GGUF `[k_conv, channels]` (`src[c * k_conv + tap]`) into `[tap * channels + c]`
/// matching [`crate::short_conv::causal_short_conv_step`].
pub fn load_conv_weight(gguf: &GgufFile, mmap: &[u8], name: &str, k_conv: usize, ch: usize) -> Result<Vec<f32>, String> {
    let raw = load_f32(gguf, mmap, name)?;
    if raw.len() != k_conv * ch {
        return Err(format!("conv tensor {name}: got {} elems, expected {}", raw.len(), k_conv * ch));
    }
    let mut out = vec![0.0f32; k_conv * ch];
    for c in 0..ch {
        for t in 0..k_conv {
            out[t * ch + c] = raw[c * k_conv + t];
        }
    }
    Ok(out)
}

/// Allocate and upload a `f32` vector to HIP device memory, adding bytes to `total`.
#[cfg(feature = "rocm")]
pub fn upload_f32_vec(v: &[f32], total: &mut usize) -> Result<HipBuffer, String> {
    let b = v.len() * 4;
    let buf = HipBuffer::new(b).map_err(|e| format!("hipMalloc f32({b}): {e}"))?;
    buf.copy_from_host(v).map_err(|e| format!("hipMemcpy f32({b}): {e}"))?;
    *total += b;
    Ok(buf)
}

/// Allocate and upload raw quantized GGUF bytes for `v` to HIP device memory, adding bytes to `total`.
#[cfg(feature = "rocm")]
pub fn upload_view(mmap: &[u8], v: &QuantView, n_bytes: usize, total: &mut usize) -> Result<HipBuffer, String> {
    let buf = HipBuffer::new(n_bytes).map_err(|e| format!("hipMalloc({n_bytes}): {e}"))?;
    buf.copy_from_host_bytes(&mmap[v.file_offset..v.file_offset + n_bytes])
        .map_err(|e| format!("hipMemcpy H2D({n_bytes}): {e}"))?;
    *total += n_bytes;
    Ok(buf)
}
