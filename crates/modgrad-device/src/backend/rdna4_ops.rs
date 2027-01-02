//! Unified runtime dispatcher for the RDNA 4 / Wave32 Glimmer inference kernels.
//!
//! `Rdna4Device::auto()` selects the AMD ROCm HIP backend (`rdna4_hip`) when
//! compiled with `feature = "rocm"`, a compatible AMD GPU is detected, and the
//! `rdna4_glimmer.co` code object is present. Otherwise (and for shapes outside
//! a kernel's compiled bounds) it falls back seamlessly to the portable
//! `rayon`-parallel CPU implementation in `rdna4_cpu`.

use super::{rdna4_cpu, BackendError};

/// Single benchmark row returned by [`Rdna4Device::bench_resident`] and [`bench_resident_kernels`].
#[derive(Debug, Clone)]
pub struct ResidentBenchRow {
    pub name: String,
    pub avg_ms: f64,
    pub gbps: f64,
}

/// Active execution backend selected by [`Rdna4Device`].

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rdna4Backend {
    /// Portable CPU fallback (`rdna4_cpu`), rayon-parallelized for large work.
    Cpu,
    /// AMD ROCm HIP kernels (`rdna4_hip`) compiled from `kernels/rdna4_glimmer.hip`.
    #[cfg(all(feature = "rocm", not(target_arch = "wasm32")))]
    RocmHip,
}

/// Unified safe dispatcher over `rdna4_hip` (GPU) and `rdna4_cpu` (CPU fallback).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rdna4Device {
    backend: Rdna4Backend,
}

impl Default for Rdna4Device {
    fn default() -> Self {
        Self::auto()
    }
}

impl Rdna4Device {
    /// Construct a CPU-only dispatcher backed by `rdna4_cpu`.
    pub fn cpu() -> Self {
        Self {
            backend: Rdna4Backend::Cpu,
        }
    }

    /// Probe the host and select the best available backend.
    ///
    /// Uses `rdna4_hip` when `feature = "rocm"` is enabled on a non-wasm target,
    /// `rdna4_glimmer.co` was embedded at build time, at least one ROCm GPU is
    /// visible, and the kernel module loads cleanly. Otherwise falls back to
    /// [`Rdna4Backend::Cpu`].
    pub fn auto() -> Self {
        #[cfg(all(feature = "rocm", not(target_arch = "wasm32")))]
        {
            if gpu::is_available() {
                return Self {
                    backend: Rdna4Backend::RocmHip,
                };
            }
        }
        Self::cpu()
    }

    /// Return the selected [`Rdna4Backend`].
    pub fn backend(&self) -> Rdna4Backend {
        self.backend
    }

    /// Return `true` when dispatching to the AMD ROCm HIP backend.
    pub fn is_gpu(&self) -> bool {
        match self.backend {
            Rdna4Backend::Cpu => false,
            #[cfg(all(feature = "rocm", not(target_arch = "wasm32")))]
            Rdna4Backend::RocmHip => true,
        }
    }

    /// Short human-readable backend identifier (`"rocm-hip"` or `"cpu"`).
    pub fn backend_name(&self) -> &'static str {
        match self.backend {
            Rdna4Backend::Cpu => "cpu",
            #[cfg(all(feature = "rocm", not(target_arch = "wasm32")))]
            Rdna4Backend::RocmHip => "rocm-hip",
        }
    }

    /// Compute packed 4-bit Q4_K GEMV/GEMM (`y = x * W^T`).
    #[allow(clippy::too_many_arguments)]
    pub fn q4k_gemv_f16(
        &self,
        w_qs: &[u8],
        w_scales_f16: &[u16],
        w_mins_f16: &[u16],
        x_f16: &[u16],
        y_f32: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), BackendError> {
        #[cfg(all(feature = "rocm", not(target_arch = "wasm32")))]
        if self.backend == Rdna4Backend::RocmHip && gpu::can_run_gemv(m, n, k) {
            return gpu::q4k_gemv_f16(w_qs, w_scales_f16, w_mins_f16, x_f16, y_f32, m, n, k);
        }
        rdna4_cpu::q4k_gemv_f16(w_qs, w_scales_f16, w_mins_f16, x_f16, y_f32, m, n, k)
            .map_err(BackendError::Runtime)
    }

    /// Compute packed 4-bit IQ4-LUT GEMV/GEMM (`y = x * W^T`).
    #[allow(clippy::too_many_arguments)]
    pub fn iq4_gemv_f16(
        &self,
        w_qs: &[u8],
        w_scales_f16: &[u16],
        lut16: &[f32; 16],
        x_f16: &[u16],
        y_f32: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), BackendError> {
        #[cfg(all(feature = "rocm", not(target_arch = "wasm32")))]
        if self.backend == Rdna4Backend::RocmHip && gpu::can_run_gemv(m, n, k) {
            return gpu::iq4_gemv_f16(w_qs, w_scales_f16, lut16, x_f16, y_f32, m, n, k);
        }
        rdna4_cpu::iq4_gemv_f16(w_qs, w_scales_f16, lut16, x_f16, y_f32, m, n, k)
            .map_err(BackendError::Runtime)
    }

    /// Compute INT8 KV cache Flash-Decoding attention (GQA + optional sliding window).
    #[allow(clippy::too_many_arguments)]
    pub fn q8_kv_flash_decode_f16(
        &self,
        q_f16: &[u16],
        k_q8: &[i8],
        k_scale_f16: &[u16],
        v_q8: &[i8],
        v_scale_f16: &[u16],
        out_f32: &mut [f32],
        q_len: usize,
        kv_len: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        sliding_window: usize,
        sm_scale: f32,
    ) -> Result<(), BackendError> {
        #[cfg(all(feature = "rocm", not(target_arch = "wasm32")))]
        if self.backend == Rdna4Backend::RocmHip
            && gpu::can_run_kv_decode(q_len, kv_len, num_q_heads, num_kv_heads, head_dim)
        {
            return gpu::q8_kv_flash_decode_f16(
                q_f16,
                k_q8,
                k_scale_f16,
                v_q8,
                v_scale_f16,
                out_f32,
                q_len,
                kv_len,
                num_q_heads,
                num_kv_heads,
                head_dim,
                sliding_window,
                sm_scale,
            );
        }
        rdna4_cpu::q8_kv_flash_decode_f16(
            q_f16,
            k_q8,
            k_scale_f16,
            v_q8,
            v_scale_f16,
            out_f32,
            q_len,
            kv_len,
            num_q_heads,
            num_kv_heads,
            head_dim,
            sliding_window,
            sm_scale,
        )
        .map_err(BackendError::Runtime)
    }

    /// Compute packed 4-bit KV cache Flash-Decoding attention (GQA + optional sliding window).
    #[allow(clippy::too_many_arguments)]
    pub fn q4_kv_flash_decode_f16(
        &self,
        q_f16: &[u16],
        k_q4: &[u8],
        k_scale_f16: &[u16],
        k_min_f16: &[u16],
        v_q4: &[u8],
        v_scale_f16: &[u16],
        v_min_f16: &[u16],
        out_f32: &mut [f32],
        q_len: usize,
        kv_len: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        sliding_window: usize,
        sm_scale: f32,
    ) -> Result<(), BackendError> {
        #[cfg(all(feature = "rocm", not(target_arch = "wasm32")))]
        if self.backend == Rdna4Backend::RocmHip
            && (head_dim & 1) == 0
            && gpu::can_run_kv_decode(q_len, kv_len, num_q_heads, num_kv_heads, head_dim)
        {
            return gpu::q4_kv_flash_decode_f16(
                q_f16,
                k_q4,
                k_scale_f16,
                k_min_f16,
                v_q4,
                v_scale_f16,
                v_min_f16,
                out_f32,
                q_len,
                kv_len,
                num_q_heads,
                num_kv_heads,
                head_dim,
                sliding_window,
                sm_scale,
            );
        }
        rdna4_cpu::q4_kv_flash_decode_f16(
            q_f16,
            k_q4,
            k_scale_f16,
            k_min_f16,
            v_q4,
            v_scale_f16,
            v_min_f16,
            out_f32,
            q_len,
            kv_len,
            num_q_heads,
            num_kv_heads,
            head_dim,
            sliding_window,
            sm_scale,
        )
        .map_err(BackendError::Runtime)
    }

    /// Update Gated DeltaNet recurrent state across `chunk_len` tokens.
    #[allow(clippy::too_many_arguments)]
    pub fn deltanet_chunk_f32(
        &self,
        state: &mut [f32],
        q: &[f32],
        k: &[f32],
        v: &[f32],
        gate: &[f32],
        beta: &[f32],
        out: &mut [f32],
        chunk_len: usize,
        num_heads: usize,
        head_dim: usize,
    ) -> Result<(), BackendError> {
        #[cfg(all(feature = "rocm", not(target_arch = "wasm32")))]
        if self.backend == Rdna4Backend::RocmHip
            && gpu::can_run_deltanet(chunk_len, num_heads, head_dim)
        {
            return gpu::deltanet_chunk_f32(
                state, q, k, v, gate, beta, out, chunk_len, num_heads, head_dim,
            );
        }
        rdna4_cpu::deltanet_chunk_f32(
            state, q, k, v, gate, beta, out, chunk_len, num_heads, head_dim,
        )
        .map_err(BackendError::Runtime)
    }

    /// Update Gated DeltaNet recurrent state for a single token (`chunk_len = 1`).
    #[allow(clippy::too_many_arguments)]
    pub fn deltanet_step_f32(
        &self,
        state: &mut [f32],
        q: &[f32],
        k: &[f32],
        v: &[f32],
        gate: &[f32],
        beta: &[f32],
        out: &mut [f32],
        num_heads: usize,
        head_dim: usize,
    ) -> Result<(), BackendError> {
        self.deltanet_chunk_f32(state, q, k, v, gate, beta, out, 1, num_heads, head_dim)
    }

    /// Compute INT8 `lm_head` logits and return the descending `top_k` IDs and logits.
    ///
    /// Ties break toward the smaller token index across both GPU and CPU paths.
    #[allow(clippy::too_many_arguments)]
    pub fn lm_head_q8_topk(
        &self,
        w_q8: &[i8],
        w_scale_f16: &[u16],
        x_f16: &[u16],
        out_ids: &mut [i32],
        out_logits: &mut [f32],
        vocab_size: usize,
        hidden_dim: usize,
        top_k: usize,
    ) -> Result<(), BackendError> {
        #[cfg(all(feature = "rocm", not(target_arch = "wasm32")))]
        if self.backend == Rdna4Backend::RocmHip
            && gpu::can_run_lm_head(vocab_size, hidden_dim, top_k)
        {
            return gpu::lm_head_q8_topk(
                w_q8,
                w_scale_f16,
                x_f16,
                out_ids,
                out_logits,
                vocab_size,
                hidden_dim,
                top_k,
            );
        }
        rdna4_cpu::lm_head_q8_topk(
            w_q8,
            w_scale_f16,
            x_f16,
            out_ids,
            out_logits,
            vocab_size,
            hidden_dim,
            top_k,
        )
        .map_err(BackendError::Runtime)
    }

    /// Verify a DFlash-2 speculative draft tree and return accepted path length (including bonus).
    #[allow(clippy::too_many_arguments)]
    pub fn dflash2_verify_tree(
        &self,
        draft_tokens: &[i32],
        parent_idx: &[i32],
        target_argmax: &[i32],
        target_probs: Option<&[f32]>,
        draft_probs: Option<&[f32]>,
        rand_u: Option<&[f32]>,
        out_accepted_tokens: &mut [i32],
        greedy: bool,
    ) -> Result<usize, BackendError> {
        #[cfg(all(feature = "rocm", not(target_arch = "wasm32")))]
        if self.backend == Rdna4Backend::RocmHip && gpu::can_run_dflash2(draft_tokens.len()) {
            return gpu::dflash2_verify_tree(
                draft_tokens,
                parent_idx,
                target_argmax,
                target_probs,
                draft_probs,
                rand_u,
                out_accepted_tokens,
                greedy,
            );
        }
        rdna4_cpu::dflash2_verify_tree(
            draft_tokens,
            parent_idx,
            target_argmax,
            target_probs,
            draft_probs,
            rand_u,
            out_accepted_tokens,
            greedy,
        )
        .map_err(BackendError::Runtime)
    }

    /// Apply FP64-precision NeoX RoPE in place on `[num_tokens, num_heads, head_dim]`.
    #[allow(clippy::too_many_arguments)]
    pub fn rope_fp64(
        &self,
        qk: &mut [f32],
        positions: &[i32],
        num_tokens: usize,
        num_heads: usize,
        head_dim: usize,
        rope_theta: f64,
        freq_scale: f64,
    ) -> Result<(), BackendError> {
        #[cfg(all(feature = "rocm", not(target_arch = "wasm32")))]
        if self.backend == Rdna4Backend::RocmHip
            && gpu::can_run_rope(num_tokens, num_heads, head_dim)
        {
            return gpu::rope_fp64(
                qk,
                positions,
                num_tokens,
                num_heads,
                head_dim,
                rope_theta,
                freq_scale,
            );
        }
        rdna4_cpu::rope_fp64(
            qk,
            positions,
            num_tokens,
            num_heads,
            head_dim,
            rope_theta,
            freq_scale,
        )
        .map_err(BackendError::Runtime)
    }

    /// Fused sandwich RMSNorm + in-place residual add + per-128 symmetric INT8 quantization.
    #[allow(clippy::too_many_arguments)]
    pub fn sandwich_rmsnorm_quant_i8(
        &self,
        x: &[f32],
        residual: &mut [f32],
        w_post: &[f32],
        w_norm: &[f32],
        q_out: &mut [i8],
        scales_out: &mut [f32],
        rows: usize,
        hidden: usize,
        eps_post: f32,
        eps_norm: f32,
    ) -> Result<(), BackendError> {
        #[cfg(all(feature = "rocm", not(target_arch = "wasm32")))]
        if self.backend == Rdna4Backend::RocmHip
            && gpu::can_run_sandwich_rmsnorm_quant_i8(rows, hidden)
        {
            return gpu::sandwich_rmsnorm_quant_i8(
                x, residual, w_post, w_norm, q_out, scales_out, rows, hidden, eps_post, eps_norm,
            );
        }
        rdna4_cpu::sandwich_rmsnorm_quant_i8(
            x, residual, w_post, w_norm, q_out, scales_out, rows, hidden, eps_post, eps_norm,
        )
        .map_err(BackendError::Runtime)
    }

    /// Fused single-pass SwiGLU (`silu(gate) * up`) + per-128 symmetric INT8 quantization.
    pub fn swiglu_quant_i8(
        &self,
        gate: &[f32],
        up: &[f32],
        q_out: &mut [i8],
        scales_out: &mut [f32],
        rows: usize,
        inter: usize,
    ) -> Result<(), BackendError> {
        #[cfg(all(feature = "rocm", not(target_arch = "wasm32")))]
        if self.backend == Rdna4Backend::RocmHip && gpu::can_run_swiglu_quant_i8(rows, inter) {
            return gpu::swiglu_quant_i8(gate, up, q_out, scales_out, rows, inter);
        }
        rdna4_cpu::swiglu_quant_i8(gate, up, q_out, scales_out, rows, inter)
            .map_err(BackendError::Runtime)
    }

    /// W8A8 per-128 symmetric INT8 GEMV/GEMM (`y = x * W^T`).
    #[allow(clippy::too_many_arguments)]
    pub fn w8a8_gemv_i8(
        &self,
        w_q8: &[i8],
        w_scales: &[f32],
        x_q8: &[i8],
        x_scales: &[f32],
        y_out: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), BackendError> {
        #[cfg(all(feature = "rocm", not(target_arch = "wasm32")))]
        if self.backend == Rdna4Backend::RocmHip && gpu::can_run_w8a8_gemv(m, n, k) {
            return gpu::w8a8_gemv_i8(w_q8, w_scales, x_q8, x_scales, y_out, m, n, k);
        }
        rdna4_cpu::w8a8_gemv_i8(w_q8, w_scales, x_q8, x_scales, y_out, m, n, k)
            .map_err(BackendError::Runtime)
    }

    /// Benchmark VRAM-resident RDNA 4 kernels (plus a full Glimmer fused decode layer,
    /// optionally captured in one HIP Graph when `use_graph` is `true`).
    pub fn bench_resident(
        &self,
        iters: usize,
        use_graph: bool,
    ) -> Result<Vec<ResidentBenchRow>, BackendError> {
        #[cfg(all(feature = "rocm", not(target_arch = "wasm32")))]
        if self.backend == Rdna4Backend::RocmHip {
            return gpu::bench_resident_kernels(iters, use_graph);
        }
        let _ = use_graph;
        cpu_bench_resident_kernels(iters)
    }
}

/// Run the VRAM-resident RDNA 4 kernel benchmark suite on the auto-selected device.
pub fn bench_resident_kernels(
    iters: usize,
    use_graph: bool,
) -> Result<Vec<ResidentBenchRow>, BackendError> {
    Rdna4Device::auto().bench_resident(iters, use_graph)
}

fn f32_to_f16_bits_bench(v: f32) -> u16 {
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

fn cpu_bench_resident_kernels(iters: usize) -> Result<Vec<ResidentBenchRow>, BackendError> {
    use std::time::Instant;
    let iters = iters.max(1);
    let mut rows = Vec::with_capacity(7);

    let time_cpu = |name: &str, bytes: f64, f: &mut dyn FnMut() -> Result<(), String>| -> Result<ResidentBenchRow, BackendError> {
        f().map_err(BackendError::Runtime)?;
        let t0 = Instant::now();
        for _ in 0..iters {
            f().map_err(BackendError::Runtime)?;
        }
        let avg_ms = (t0.elapsed().as_secs_f64() * 1e3) / (iters as f64);
        let gbps = if avg_ms > 0.0 { bytes / (avg_ms * 1e6) } else { 0.0 };
        Ok(ResidentBenchRow {
            name: name.to_string(),
            avg_ms,
            gbps,
        })
    };

    // 1. q4k_gemv_m1 (M=1, N=6656, K=6656)
    {
        let (m, n, k) = (1usize, 6656usize, 6656usize);
        let nblk = k.div_ceil(32);
        let w_qs = vec![0x53_u8; n * (k / 2)];
        let w_scales = vec![f32_to_f16_bits_bench(0.05); n * nblk];
        let w_mins = vec![f32_to_f16_bits_bench(0.1); n * nblk];
        let x = vec![f32_to_f16_bits_bench(0.25); m * k];
        let mut y = vec![0.0_f32; m * n];
        let bytes = (w_qs.len() + (w_scales.len() + w_mins.len() + x.len()) * 2 + m * n * 4) as f64;
        rows.push(time_cpu("q4k_gemv_m1 (1,6656,6656)", bytes, &mut || {
            rdna4_cpu::q4k_gemv_f16(&w_qs, &w_scales, &w_mins, &x, &mut y, m, n, k)
        })?);
    }

    // 2. w8a8_gemv_i8 (M=1, N=6656, K=6656)
    {
        let (m, n, k) = (1usize, 6656usize, 6656usize);
        let ngrp = k.div_ceil(128);
        let w_q8 = vec![17_i8; n * k];
        let w_scales = vec![0.02_f32; n * ngrp];
        let x_q8 = vec![9_i8; m * k];
        let x_scales = vec![0.05_f32; m * ngrp];
        let mut y = vec![0.0_f32; m * n];
        let bytes = (w_q8.len() + x_q8.len() + (w_scales.len() + x_scales.len() + m * n) * 4) as f64;
        rows.push(time_cpu("w8a8_gemv_i8 (1,6656,6656)", bytes, &mut || {
            rdna4_cpu::w8a8_gemv_i8(&w_q8, &w_scales, &x_q8, &x_scales, &mut y, m, n, k)
        })?);
    }

    // 3. deltanet_step (52,128)
    {
        let (nh, hd) = (52usize, 128usize);
        let mut state = vec![0.01_f32; nh * hd * hd];
        let q = vec![0.1_f32; nh * hd];
        let k = vec![0.1_f32; nh * hd];
        let v = vec![0.1_f32; nh * hd];
        let gate = vec![0.95_f32; nh];
        let beta = vec![0.35_f32; nh];
        let mut out = vec![0.0_f32; nh * hd];
        let bytes = ((2 * state.len() + q.len() + k.len() + v.len() + out.len() + nh * 2) * 4) as f64;
        rows.push(time_cpu("deltanet_step (52,128)", bytes, &mut || {
            rdna4_cpu::deltanet_step_f32(&mut state, &q, &k, &v, &gate, &beta, &mut out, nh, hd)
        })?);
    }

    // 4. sandwich_rmsnorm_quant_i8 (16,6656)
    {
        let (r, h) = (16usize, 6656usize);
        let ngrp = h.div_ceil(128);
        let x = vec![0.25_f32; r * h];
        let mut res = vec![0.1_f32; r * h];
        let wp = vec![1.0_f32; h];
        let wn = vec![1.0_f32; h];
        let mut q = vec![0_i8; r * h];
        let mut s = vec![0.0_f32; r * ngrp];
        let bytes = ((3 * r * h + 2 * h + r * ngrp) * 4 + r * h) as f64;
        rows.push(time_cpu("sandwich_rmsnorm_quant_i8 (16,6656)", bytes, &mut || {
            rdna4_cpu::sandwich_rmsnorm_quant_i8(&x, &mut res, &wp, &wn, &mut q, &mut s, r, h, 1e-6, 1e-6)
        })?);
    }

    // 5. swiglu_quant_i8 (16,17408)
    {
        let (r, inter) = (16usize, 17_408usize);
        let ngrp = inter.div_ceil(128);
        let g = vec![0.5_f32; r * inter];
        let u = vec![0.25_f32; r * inter];
        let mut q = vec![0_i8; r * inter];
        let mut s = vec![0.0_f32; r * ngrp];
        let bytes = ((2 * r * inter + r * ngrp) * 4 + r * inter) as f64;
        rows.push(time_cpu("swiglu_quant_i8 (16,17408)", bytes, &mut || {
            rdna4_cpu::swiglu_quant_i8(&g, &u, &mut q, &mut s, r, inter)
        })?);
    }

    // 6. lm_head_q8_topk (32768,4096,16)
    {
        let (v, h, tk) = (32_768usize, 4096usize, 16usize);
        let w = vec![1_i8; v * h];
        let ws = vec![f32_to_f16_bits_bench(0.02); v];
        let x = vec![f32_to_f16_bits_bench(0.1); h];
        let mut ids = vec![0_i32; tk];
        let mut vals = vec![0.0_f32; tk];
        let bytes = (w.len() + (ws.len() + x.len()) * 2 + tk * 8) as f64;
        rows.push(time_cpu("lm_head_q8_topk (32768,4096,16)", bytes, &mut || {
            rdna4_cpu::lm_head_q8_topk(&w, &ws, &x, &mut ids, &mut vals, v, h, tk)
        })?);
    }

    // 7. glimmer_decode_layer (M=1, hidden=6656, inter=17408)
    {
        let (h, inter, nh, hd) = (6656usize, 17_408usize, 52usize, 128usize);
        let ngrp_h = h.div_ceil(128);
        let ngrp_i = inter.div_ceil(128);
        let x = vec![0.25_f32; h];
        let mut res = vec![0.1_f32; h];
        let wp = vec![1.0_f32; h];
        let wn = vec![1.0_f32; h];
        let mut q_h = vec![0_i8; h];
        let mut s_h = vec![0.0_f32; ngrp_h];
        let w_hh = vec![11_i8; h * h];
        let ws_hh = vec![0.02_f32; h * ngrp_h];
        let mut y_h = vec![0.0_f32; h];
        let mut state = vec![0.01_f32; nh * hd * hd];
        let gate_dn = vec![0.95_f32; nh];
        let beta_dn = vec![0.35_f32; nh];
        let mut dn_out = vec![0.0_f32; h];
        let w_ih = vec![11_i8; inter * h];
        let ws_ih = vec![0.02_f32; inter * ngrp_h];
        let mut ffn_g = vec![0.0_f32; inter];
        let mut ffn_u = vec![0.0_f32; inter];
        let mut q_i = vec![0_i8; inter];
        let mut s_i = vec![0.0_f32; ngrp_i];
        let w_hi = vec![11_i8; h * inter];
        let ws_hi = vec![0.02_f32; h * ngrp_i];
        let layer_bytes = (2 * w_hh.len() + 2 * w_ih.len() + w_hi.len() + 2 * state.len() * 4) as f64;
        rows.push(time_cpu("glimmer_decode_layer (cpu)", layer_bytes, &mut || {
            rdna4_cpu::sandwich_rmsnorm_quant_i8(&x, &mut res, &wp, &wn, &mut q_h, &mut s_h, 1, h, 1e-6, 1e-6)?;
            rdna4_cpu::w8a8_gemv_i8(&w_hh, &ws_hh, &q_h, &s_h, &mut y_h, 1, h, h)?;
            rdna4_cpu::deltanet_step_f32(&mut state, &y_h, &y_h, &y_h, &gate_dn, &beta_dn, &mut dn_out, nh, hd)?;
            rdna4_cpu::w8a8_gemv_i8(&w_hh, &ws_hh, &q_h, &s_h, &mut y_h, 1, h, h)?;
            rdna4_cpu::sandwich_rmsnorm_quant_i8(&y_h, &mut res, &wp, &wn, &mut q_h, &mut s_h, 1, h, 1e-6, 1e-6)?;
            rdna4_cpu::w8a8_gemv_i8(&w_ih, &ws_ih, &q_h, &s_h, &mut ffn_g, 1, inter, h)?;
            rdna4_cpu::w8a8_gemv_i8(&w_ih, &ws_ih, &q_h, &s_h, &mut ffn_u, 1, inter, h)?;
            rdna4_cpu::swiglu_quant_i8(&ffn_g, &ffn_u, &mut q_i, &mut s_i, 1, inter)?;
            rdna4_cpu::w8a8_gemv_i8(&w_hi, &ws_hi, &q_i, &s_i, &mut y_h, 1, h, inter)
        })?);
    }

    Ok(rows)
}


#[cfg(all(feature = "rocm", not(target_arch = "wasm32")))]
mod gpu {
    use std::os::raw::{c_int, c_void};

    use super::super::rdna4_hip::{
        self, HipEventTimer, LmHeadScratch, Rdna4HipGraph, MAX_DELTANET_CHUNK, MAX_TOP_K,
        MAX_TREE_NODES,
    };
    use super::{f32_to_f16_bits_bench, ResidentBenchRow};
    use super::super::rocm::ffi;
    use super::super::BackendError;

    pub(super) fn is_available() -> bool {
        if !rdna4_hip::kernels_present() {
            return false;
        }
        let mut count: c_int = 0;
        let e = unsafe { ffi::hipGetDeviceCount(&mut count) };
        if e != 0 || count <= 0 {
            return false;
        }
        rdna4_hip::kernels().is_ok()
    }

    pub(super) fn can_run_gemv(m: usize, n: usize, k: usize) -> bool {
        m > 0
            && n > 0
            && k > 0
            && (k & 1) == 0
            && c_int::try_from(m).is_ok()
            && c_int::try_from(n).is_ok()
            && c_int::try_from(k).is_ok()
    }

    pub(super) fn can_run_kv_decode(
        q_len: usize,
        kv_len: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> bool {
        q_len > 0
            && kv_len >= q_len
            && num_q_heads > 0
            && num_kv_heads > 0
            && (num_q_heads % num_kv_heads) == 0
            && head_dim > 0
            && head_dim <= 256
            && c_int::try_from(q_len).is_ok()
            && c_int::try_from(kv_len).is_ok()
            && c_int::try_from(num_q_heads).is_ok()
            && c_int::try_from(num_kv_heads).is_ok()
            && c_int::try_from(head_dim).is_ok()
    }

    pub(super) fn can_run_deltanet(chunk_len: usize, num_heads: usize, head_dim: usize) -> bool {
        (1..=(MAX_DELTANET_CHUNK as usize)).contains(&chunk_len)
            && num_heads > 0
            && head_dim > 0
            && (head_dim & 31) == 0
            && c_int::try_from(chunk_len).is_ok()
            && c_int::try_from(num_heads).is_ok()
            && c_int::try_from(head_dim).is_ok()
    }

    pub(super) fn can_run_lm_head(vocab_size: usize, hidden_dim: usize, top_k: usize) -> bool {
        vocab_size > 0
            && hidden_dim > 0
            && (1..=(MAX_TOP_K as usize)).contains(&top_k)
            && top_k <= vocab_size
            && c_int::try_from(vocab_size).is_ok()
            && c_int::try_from(hidden_dim).is_ok()
            && c_int::try_from(top_k).is_ok()
    }

    pub(super) fn can_run_dflash2(num_nodes: usize) -> bool {
        (1..=(MAX_TREE_NODES as usize)).contains(&num_nodes) && c_int::try_from(num_nodes).is_ok()
    }

    pub(super) fn can_run_rope(num_tokens: usize, num_heads: usize, head_dim: usize) -> bool {
        (head_dim & 1) == 0
            && c_int::try_from(num_tokens).is_ok()
            && c_int::try_from(num_heads).is_ok()
            && c_int::try_from(head_dim).is_ok()
    }

    pub(super) fn can_run_sandwich_rmsnorm_quant_i8(rows: usize, hidden: usize) -> bool {
        c_int::try_from(rows).is_ok() && c_int::try_from(hidden).is_ok()
    }

    pub(super) fn can_run_swiglu_quant_i8(rows: usize, inter: usize) -> bool {
        c_int::try_from(rows).is_ok() && c_int::try_from(inter).is_ok()
    }

    pub(super) fn can_run_w8a8_gemv(m: usize, n: usize, k: usize) -> bool {
        c_int::try_from(m).is_ok() && c_int::try_from(n).is_ok() && c_int::try_from(k).is_ok()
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
                if let Err(e) = chk(
                    unsafe {
                        ffi::hipMemcpy(
                            ptr,
                            slice.as_ptr() as *const c_void,
                            bytes,
                            ffi::HIP_MEMCPY_HOST_TO_DEVICE,
                        )
                    },
                    "hipMemcpy(H2D)",
                ) {
                    unsafe {
                        let _ = ffi::hipFree(ptr);
                    }
                    return Err(e);
                }
            }
            Ok(Self { ptr, bytes })
        }

        fn alloc(bytes: usize) -> Result<Self, BackendError> {
            let mut ptr: *mut c_void = std::ptr::null_mut();
            chk(unsafe { ffi::hipMalloc(&mut ptr, bytes.max(1)) }, "hipMalloc")?;
            Ok(Self { ptr, bytes })
        }

        fn download_into<T>(&self, dst: &mut [T]) -> Result<(), BackendError> {
            let bytes = std::mem::size_of_val(dst);
            if bytes > self.bytes {
                return Err(BackendError::Runtime(
                    "DevBuf::download_into: destination larger than allocation".into(),
                ));
            }
            if bytes > 0 {
                chk(
                    unsafe {
                        ffi::hipMemcpy(
                            dst.as_mut_ptr() as *mut c_void,
                            self.ptr,
                            bytes,
                            ffi::HIP_MEMCPY_DEVICE_TO_HOST,
                        )
                    },
                    "hipMemcpy(D2H)",
                )?;
            }
            Ok(())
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

    #[allow(clippy::too_many_arguments)]
    pub(super) fn q4k_gemv_f16(
        w_qs: &[u8],
        w_scales_f16: &[u16],
        w_mins_f16: &[u16],
        x_f16: &[u16],
        y_f32: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), BackendError> {
        let row_bytes = k / 2;
        let nblk = (k + 31) / 32;
        if w_qs.len() < n * row_bytes
            || w_scales_f16.len() < n * nblk
            || w_mins_f16.len() < n * nblk
            || x_f16.len() < m * k
            || y_f32.len() < m * n
        {
            return Err(BackendError::Runtime(
                "q4k_gemv_f16: buffer length mismatch".into(),
            ));
        }
        let d_w = DevBuf::upload(&w_qs[..n * row_bytes])?;
        let d_s = DevBuf::upload(&w_scales_f16[..n * nblk])?;
        let d_m = DevBuf::upload(&w_mins_f16[..n * nblk])?;
        let d_x = DevBuf::upload(&x_f16[..m * k])?;
        let d_y = DevBuf::alloc(m * n * std::mem::size_of::<f32>())?;
        unsafe {
            rdna4_hip::launch_q4k_gemv_f16(
                d_w.ptr,
                d_s.ptr,
                d_m.ptr,
                d_x.ptr,
                d_y.ptr,
                m as c_int,
                n as c_int,
                k as c_int,
                std::ptr::null_mut(),
            )?;
        }
        chk(unsafe { ffi::hipDeviceSynchronize() }, "hipDeviceSynchronize")?;
        d_y.download_into(&mut y_f32[..m * n])
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn iq4_gemv_f16(
        w_qs: &[u8],
        w_scales_f16: &[u16],
        lut16: &[f32; 16],
        x_f16: &[u16],
        y_f32: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), BackendError> {
        let row_bytes = k / 2;
        let nblk = (k + 31) / 32;
        if w_qs.len() < n * row_bytes
            || w_scales_f16.len() < n * nblk
            || x_f16.len() < m * k
            || y_f32.len() < m * n
        {
            return Err(BackendError::Runtime(
                "iq4_gemv_f16: buffer length mismatch".into(),
            ));
        }
        let d_w = DevBuf::upload(&w_qs[..n * row_bytes])?;
        let d_s = DevBuf::upload(&w_scales_f16[..n * nblk])?;
        let d_lut = DevBuf::upload(lut16.as_slice())?;
        let d_x = DevBuf::upload(&x_f16[..m * k])?;
        let d_y = DevBuf::alloc(m * n * std::mem::size_of::<f32>())?;
        unsafe {
            rdna4_hip::launch_iq4_gemv_f16(
                d_w.ptr,
                d_s.ptr,
                d_lut.ptr,
                d_x.ptr,
                d_y.ptr,
                m as c_int,
                n as c_int,
                k as c_int,
                std::ptr::null_mut(),
            )?;
        }
        chk(unsafe { ffi::hipDeviceSynchronize() }, "hipDeviceSynchronize")?;
        d_y.download_into(&mut y_f32[..m * n])
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn q8_kv_flash_decode_f16(
        q_f16: &[u16],
        k_q8: &[i8],
        k_scale_f16: &[u16],
        v_q8: &[i8],
        v_scale_f16: &[u16],
        out_f32: &mut [f32],
        q_len: usize,
        kv_len: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        sliding_window: usize,
        sm_scale: f32,
    ) -> Result<(), BackendError> {
        let q_elems = q_len * num_q_heads * head_dim;
        let kv_elems = kv_len * num_kv_heads * head_dim;
        let s_elems = kv_len * num_kv_heads;
        if q_f16.len() < q_elems
            || k_q8.len() < kv_elems
            || v_q8.len() < kv_elems
            || k_scale_f16.len() < s_elems
            || v_scale_f16.len() < s_elems
            || out_f32.len() < q_elems
        {
            return Err(BackendError::Runtime(
                "q8_kv_flash_decode_f16: buffer length mismatch".into(),
            ));
        }
        let d_q = DevBuf::upload(&q_f16[..q_elems])?;
        let d_k = DevBuf::upload(&k_q8[..kv_elems])?;
        let d_ks = DevBuf::upload(&k_scale_f16[..s_elems])?;
        let d_v = DevBuf::upload(&v_q8[..kv_elems])?;
        let d_vs = DevBuf::upload(&v_scale_f16[..s_elems])?;
        let d_o = DevBuf::alloc(q_elems * std::mem::size_of::<f32>())?;
        unsafe {
            rdna4_hip::launch_q8_kv_flash_decode_f16(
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
                sliding_window as c_int,
                sm_scale,
                std::ptr::null_mut(),
            )?;
        }
        chk(unsafe { ffi::hipDeviceSynchronize() }, "hipDeviceSynchronize")?;
        d_o.download_into(&mut out_f32[..q_elems])
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn q4_kv_flash_decode_f16(
        q_f16: &[u16],
        k_q4: &[u8],
        k_scale_f16: &[u16],
        k_min_f16: &[u16],
        v_q4: &[u8],
        v_scale_f16: &[u16],
        v_min_f16: &[u16],
        out_f32: &mut [f32],
        q_len: usize,
        kv_len: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        sliding_window: usize,
        sm_scale: f32,
    ) -> Result<(), BackendError> {
        let q_elems = q_len * num_q_heads * head_dim;
        let kv_bytes = kv_len * num_kv_heads * (head_dim / 2);
        let s_elems = kv_len * num_kv_heads;
        if q_f16.len() < q_elems
            || k_q4.len() < kv_bytes
            || v_q4.len() < kv_bytes
            || k_scale_f16.len() < s_elems
            || k_min_f16.len() < s_elems
            || v_scale_f16.len() < s_elems
            || v_min_f16.len() < s_elems
            || out_f32.len() < q_elems
        {
            return Err(BackendError::Runtime(
                "q4_kv_flash_decode_f16: buffer length mismatch".into(),
            ));
        }
        let d_q = DevBuf::upload(&q_f16[..q_elems])?;
        let d_k = DevBuf::upload(&k_q4[..kv_bytes])?;
        let d_ks = DevBuf::upload(&k_scale_f16[..s_elems])?;
        let d_km = DevBuf::upload(&k_min_f16[..s_elems])?;
        let d_v = DevBuf::upload(&v_q4[..kv_bytes])?;
        let d_vs = DevBuf::upload(&v_scale_f16[..s_elems])?;
        let d_vm = DevBuf::upload(&v_min_f16[..s_elems])?;
        let d_o = DevBuf::alloc(q_elems * std::mem::size_of::<f32>())?;
        unsafe {
            rdna4_hip::launch_q4_kv_flash_decode_f16(
                d_q.ptr,
                d_k.ptr,
                d_ks.ptr,
                d_km.ptr,
                d_v.ptr,
                d_vs.ptr,
                d_vm.ptr,
                d_o.ptr,
                q_len as c_int,
                kv_len as c_int,
                num_q_heads as c_int,
                num_kv_heads as c_int,
                head_dim as c_int,
                sliding_window as c_int,
                sm_scale,
                std::ptr::null_mut(),
            )?;
        }
        chk(unsafe { ffi::hipDeviceSynchronize() }, "hipDeviceSynchronize")?;
        d_o.download_into(&mut out_f32[..q_elems])
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn deltanet_chunk_f32(
        state: &mut [f32],
        q: &[f32],
        k: &[f32],
        v: &[f32],
        gate: &[f32],
        beta: &[f32],
        out: &mut [f32],
        chunk_len: usize,
        num_heads: usize,
        head_dim: usize,
    ) -> Result<(), BackendError> {
        let vec_len = chunk_len * num_heads * head_dim;
        let state_len = num_heads * head_dim * head_dim;
        let gb_len = chunk_len * num_heads;
        if state.len() < state_len
            || q.len() < vec_len
            || k.len() < vec_len
            || v.len() < vec_len
            || gate.len() < gb_len
            || beta.len() < gb_len
            || out.len() < vec_len
        {
            return Err(BackendError::Runtime(
                "deltanet_chunk_f32: buffer length mismatch".into(),
            ));
        }
        let d_state = DevBuf::upload(&state[..state_len])?;
        let d_q = DevBuf::upload(&q[..vec_len])?;
        let d_k = DevBuf::upload(&k[..vec_len])?;
        let d_v = DevBuf::upload(&v[..vec_len])?;
        let d_g = DevBuf::upload(&gate[..gb_len])?;
        let d_b = DevBuf::upload(&beta[..gb_len])?;
        let d_out = DevBuf::alloc(vec_len * std::mem::size_of::<f32>())?;
        unsafe {
            rdna4_hip::launch_deltanet_chunk_f32(
                d_state.ptr,
                d_q.ptr,
                d_k.ptr,
                d_v.ptr,
                d_g.ptr,
                d_b.ptr,
                d_out.ptr,
                chunk_len as c_int,
                num_heads as c_int,
                head_dim as c_int,
                std::ptr::null_mut(),
            )?;
        }
        chk(unsafe { ffi::hipDeviceSynchronize() }, "hipDeviceSynchronize")?;
        d_state.download_into(&mut state[..state_len])?;
        d_out.download_into(&mut out[..vec_len])
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn lm_head_q8_topk(
        w_q8: &[i8],
        w_scale_f16: &[u16],
        x_f16: &[u16],
        out_ids: &mut [i32],
        out_logits: &mut [f32],
        vocab_size: usize,
        hidden_dim: usize,
        top_k: usize,
    ) -> Result<(), BackendError> {
        if w_q8.len() < vocab_size * hidden_dim
            || w_scale_f16.len() < vocab_size
            || x_f16.len() < hidden_dim
            || out_ids.len() < top_k
            || out_logits.len() < top_k
        {
            return Err(BackendError::Runtime(
                "lm_head_q8_topk: buffer length mismatch".into(),
            ));
        }
        let scratch = LmHeadScratch::new(top_k as c_int)?;
        let d_w = DevBuf::upload(&w_q8[..vocab_size * hidden_dim])?;
        let d_s = DevBuf::upload(&w_scale_f16[..vocab_size])?;
        let d_x = DevBuf::upload(&x_f16[..hidden_dim])?;
        let d_out_ids = DevBuf::alloc(top_k * std::mem::size_of::<i32>())?;
        let d_out_vals = DevBuf::alloc(top_k * std::mem::size_of::<f32>())?;
        unsafe {
            rdna4_hip::launch_lm_head_q8_topk(
                d_w.ptr,
                d_s.ptr,
                d_x.ptr,
                scratch.cand_ids_ptr(),
                scratch.cand_vals_ptr(),
                d_out_ids.ptr,
                d_out_vals.ptr,
                vocab_size as c_int,
                hidden_dim as c_int,
                top_k as c_int,
                std::ptr::null_mut(),
            )?;
        }
        chk(unsafe { ffi::hipDeviceSynchronize() }, "hipDeviceSynchronize")?;
        d_out_ids.download_into(&mut out_ids[..top_k])?;
        d_out_vals.download_into(&mut out_logits[..top_k])
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn dflash2_verify_tree(
        draft_tokens: &[i32],
        parent_idx: &[i32],
        target_argmax: &[i32],
        target_probs: Option<&[f32]>,
        draft_probs: Option<&[f32]>,
        rand_u: Option<&[f32]>,
        out_accepted_tokens: &mut [i32],
        greedy: bool,
    ) -> Result<usize, BackendError> {
        let num_nodes = draft_tokens.len();
        if parent_idx.len() < num_nodes
            || target_argmax.len() < num_nodes
            || out_accepted_tokens.len() < num_nodes
        {
            return Err(BackendError::Runtime(
                "dflash2_verify_tree: invalid buffer lengths".into(),
            ));
        }
        if !greedy && (target_probs.is_none() || draft_probs.is_none() || rand_u.is_none()) {
            return Err(BackendError::Runtime(
                "dflash2_verify_tree: stochastic verify requires probs and rand_u".into(),
            ));
        }
        let d_draft = DevBuf::upload(draft_tokens)?;
        let d_par = DevBuf::upload(&parent_idx[..num_nodes])?;
        let d_arg = DevBuf::upload(&target_argmax[..num_nodes])?;
        let d_tp = if let Some(tp) = target_probs {
            if tp.len() < num_nodes {
                return Err(BackendError::Runtime(
                    "dflash2_verify_tree: target_probs too short".into(),
                ));
            }
            Some(DevBuf::upload(&tp[..num_nodes])?)
        } else {
            None
        };
        let d_dp = if let Some(dp) = draft_probs {
            if dp.len() < num_nodes {
                return Err(BackendError::Runtime(
                    "dflash2_verify_tree: draft_probs too short".into(),
                ));
            }
            Some(DevBuf::upload(&dp[..num_nodes])?)
        } else {
            None
        };
        let d_u = if let Some(u) = rand_u {
            if u.len() < num_nodes {
                return Err(BackendError::Runtime(
                    "dflash2_verify_tree: rand_u too short".into(),
                ));
            }
            Some(DevBuf::upload(&u[..num_nodes])?)
        } else {
            None
        };
        let d_out_toks = DevBuf::alloc(num_nodes * std::mem::size_of::<i32>())?;
        let d_out_len = DevBuf::alloc(std::mem::size_of::<i32>())?;
        unsafe {
            rdna4_hip::launch_dflash2_verify_tree(
                d_draft.ptr,
                d_par.ptr,
                d_arg.ptr,
                d_tp.as_ref().map_or(std::ptr::null(), |b| b.ptr),
                d_dp.as_ref().map_or(std::ptr::null(), |b| b.ptr),
                d_u.as_ref().map_or(std::ptr::null(), |b| b.ptr),
                d_out_toks.ptr,
                d_out_len.ptr,
                num_nodes as c_int,
                if greedy { 1 } else { 0 },
                std::ptr::null_mut(),
            )?;
        }
        chk(unsafe { ffi::hipDeviceSynchronize() }, "hipDeviceSynchronize")?;
        let mut len_buf = [0_i32; 1];
        d_out_len.download_into(&mut len_buf)?;
        let len = len_buf[0].max(0) as usize;
        if len > out_accepted_tokens.len() {
            return Err(BackendError::Runtime(
                "dflash2_verify_tree: GPU returned length exceeding output buffer".into(),
            ));
        }
        if len > 0 {
            d_out_toks.download_into(&mut out_accepted_tokens[..len])?;
        }
        Ok(len)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn rope_fp64(
        qk: &mut [f32],
        positions: &[i32],
        num_tokens: usize,
        num_heads: usize,
        head_dim: usize,
        rope_theta: f64,
        freq_scale: f64,
    ) -> Result<(), BackendError> {
        let total = num_tokens * num_heads * head_dim;
        if positions.len() < num_tokens || qk.len() < total {
            return Err(BackendError::Runtime(
                "rope_fp64: buffer length mismatch".into(),
            ));
        }
        if total == 0 {
            return Ok(());
        }
        let d_qk = DevBuf::upload(&qk[..total])?;
        let d_pos = DevBuf::upload(&positions[..num_tokens])?;
        unsafe {
            rdna4_hip::launch_rope_fp64(
                d_qk.ptr,
                d_pos.ptr,
                num_tokens as c_int,
                num_heads as c_int,
                head_dim as c_int,
                rope_theta,
                freq_scale,
                std::ptr::null_mut(),
            )?;
        }
        chk(unsafe { ffi::hipDeviceSynchronize() }, "hipDeviceSynchronize")?;
        d_qk.download_into(&mut qk[..total])
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn sandwich_rmsnorm_quant_i8(
        x: &[f32],
        residual: &mut [f32],
        w_post: &[f32],
        w_norm: &[f32],
        q_out: &mut [i8],
        scales_out: &mut [f32],
        rows: usize,
        hidden: usize,
        eps_post: f32,
        eps_norm: f32,
    ) -> Result<(), BackendError> {
        if rows == 0 || hidden == 0 {
            return Ok(());
        }
        let num_groups = hidden.div_ceil(128);
        let elems = rows * hidden;
        if x.len() < elems
            || residual.len() < elems
            || w_post.len() < hidden
            || w_norm.len() < hidden
            || q_out.len() < elems
            || scales_out.len() < rows * num_groups
        {
            return Err(BackendError::Runtime(
                "sandwich_rmsnorm_quant_i8: buffer length mismatch".into(),
            ));
        }
        let d_x = DevBuf::upload(&x[..elems])?;
        let d_res = DevBuf::upload(&residual[..elems])?;
        let d_wp = DevBuf::upload(&w_post[..hidden])?;
        let d_wn = DevBuf::upload(&w_norm[..hidden])?;
        let d_q = DevBuf::alloc(elems)?;
        let d_s = DevBuf::alloc(rows * num_groups * std::mem::size_of::<f32>())?;
        unsafe {
            rdna4_hip::launch_sandwich_rmsnorm_quant_i8(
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
            )?;
        }
        chk(unsafe { ffi::hipDeviceSynchronize() }, "hipDeviceSynchronize")?;
        d_res.download_into(&mut residual[..elems])?;
        d_q.download_into(&mut q_out[..elems])?;
        d_s.download_into(&mut scales_out[..rows * num_groups])
    }

    pub(super) fn swiglu_quant_i8(
        gate: &[f32],
        up: &[f32],
        q_out: &mut [i8],
        scales_out: &mut [f32],
        rows: usize,
        inter: usize,
    ) -> Result<(), BackendError> {
        if rows == 0 || inter == 0 {
            return Ok(());
        }
        let num_groups = inter.div_ceil(128);
        let elems = rows * inter;
        if gate.len() < elems
            || up.len() < elems
            || q_out.len() < elems
            || scales_out.len() < rows * num_groups
        {
            return Err(BackendError::Runtime(
                "swiglu_quant_i8: buffer length mismatch".into(),
            ));
        }
        let d_g = DevBuf::upload(&gate[..elems])?;
        let d_u = DevBuf::upload(&up[..elems])?;
        let d_q = DevBuf::alloc(elems)?;
        let d_s = DevBuf::alloc(rows * num_groups * std::mem::size_of::<f32>())?;
        unsafe {
            rdna4_hip::launch_swiglu_quant_i8(
                d_g.ptr,
                d_u.ptr,
                d_q.ptr,
                d_s.ptr,
                rows as c_int,
                inter as c_int,
                std::ptr::null_mut(),
            )?;
        }
        chk(unsafe { ffi::hipDeviceSynchronize() }, "hipDeviceSynchronize")?;
        d_q.download_into(&mut q_out[..elems])?;
        d_s.download_into(&mut scales_out[..rows * num_groups])
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn w8a8_gemv_i8(
        w_q8: &[i8],
        w_scales: &[f32],
        x_q8: &[i8],
        x_scales: &[f32],
        y_out: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), BackendError> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let num_groups = k.div_ceil(128);
        if w_q8.len() < n * k
            || w_scales.len() < n * num_groups
            || x_q8.len() < m * k
            || x_scales.len() < m * num_groups
            || y_out.len() < m * n
        {
            return Err(BackendError::Runtime(
                "w8a8_gemv_i8: buffer length mismatch".into(),
            ));
        }
        let d_w = DevBuf::upload(&w_q8[..n * k])?;
        let d_ws = DevBuf::upload(&w_scales[..n * num_groups])?;
        let d_x = DevBuf::upload(&x_q8[..m * k])?;
        let d_xs = DevBuf::upload(&x_scales[..m * num_groups])?;
        let d_y = DevBuf::alloc(m * n * std::mem::size_of::<f32>())?;
        unsafe {
            rdna4_hip::launch_w8a8_gemv_i8(
                d_w.ptr,
                d_ws.ptr,
                d_x.ptr,
                d_xs.ptr,
                d_y.ptr,
                m as c_int,
                n as c_int,
                k as c_int,
                std::ptr::null_mut(),
            )?;
        }
        chk(unsafe { ffi::hipDeviceSynchronize() }, "hipDeviceSynchronize")?;
        d_y.download_into(&mut y_out[..m * n])
    }

    pub(super) fn bench_resident_kernels(
        iters: usize,
        use_graph: bool,
    ) -> Result<Vec<ResidentBenchRow>, BackendError> {
        let iters = iters.max(1);
        let warmup = 5usize.min(iters.max(2));
        let timer = HipEventTimer::new()?;
        let mut rows = Vec::with_capacity(7);

        // 1. q4k_gemv_m1 (M=1, N=6656, K=6656)
        {
            let (m, n, k) = (1usize, 6656usize, 6656usize);
            let nblk = k.div_ceil(32);
            let w_qs = vec![0x53_u8; n * (k / 2)];
            let w_scales = vec![f32_to_f16_bits_bench(0.05); n * nblk];
            let w_mins = vec![f32_to_f16_bits_bench(0.1); n * nblk];
            let x = vec![f32_to_f16_bits_bench(0.25); m * k];
            let d_w = DevBuf::upload(&w_qs)?;
            let d_s = DevBuf::upload(&w_scales)?;
            let d_m = DevBuf::upload(&w_mins)?;
            let d_x = DevBuf::upload(&x)?;
            let d_y = DevBuf::alloc(m * n * 4)?;
            let bytes = (w_qs.len() + (w_scales.len() + w_mins.len() + x.len()) * 2 + m * n * 4) as f64;
            let avg_ms = timer.time_stream_ms(std::ptr::null_mut(), warmup, iters, || unsafe {
                rdna4_hip::launch_q4k_gemv_f16(
                    d_w.ptr, d_s.ptr, d_m.ptr, d_x.ptr, d_y.ptr,
                    m as c_int, n as c_int, k as c_int, std::ptr::null_mut(),
                )
            })?;
            rows.push(ResidentBenchRow {
                name: "q4k_gemv_m1 (1,6656,6656)".into(),
                avg_ms,
                gbps: if avg_ms > 0.0 { bytes / (avg_ms * 1e6) } else { 0.0 },
            });
        }

        // 2. w8a8_gemv_i8 (M=1, N=6656, K=6656)
        {
            let (m, n, k) = (1usize, 6656usize, 6656usize);
            let ngrp = k.div_ceil(128);
            let w_q8 = vec![17_i8; n * k];
            let w_scales = vec![0.02_f32; n * ngrp];
            let x_q8 = vec![9_i8; m * k];
            let x_scales = vec![0.05_f32; m * ngrp];
            let d_w = DevBuf::upload(&w_q8)?;
            let d_ws = DevBuf::upload(&w_scales)?;
            let d_x = DevBuf::upload(&x_q8)?;
            let d_xs = DevBuf::upload(&x_scales)?;
            let d_y = DevBuf::alloc(m * n * 4)?;
            let bytes = (w_q8.len() + x_q8.len() + (w_scales.len() + x_scales.len() + m * n) * 4) as f64;
            let avg_ms = timer.time_stream_ms(std::ptr::null_mut(), warmup, iters, || unsafe {
                rdna4_hip::launch_w8a8_gemv_i8(
                    d_w.ptr, d_ws.ptr, d_x.ptr, d_xs.ptr, d_y.ptr,
                    m as c_int, n as c_int, k as c_int, std::ptr::null_mut(),
                )
            })?;
            rows.push(ResidentBenchRow {
                name: "w8a8_gemv_i8 (1,6656,6656)".into(),
                avg_ms,
                gbps: if avg_ms > 0.0 { bytes / (avg_ms * 1e6) } else { 0.0 },
            });
        }

        // 3. deltanet_step (52,128)
        {
            let (nh, hd) = (52usize, 128usize);
            let state = vec![0.01_f32; nh * hd * hd];
            let q = vec![0.1_f32; nh * hd];
            let k = vec![0.1_f32; nh * hd];
            let v = vec![0.1_f32; nh * hd];
            let gate = vec![0.95_f32; nh];
            let beta = vec![0.35_f32; nh];
            let d_state = DevBuf::upload(&state)?;
            let d_q = DevBuf::upload(&q)?;
            let d_k = DevBuf::upload(&k)?;
            let d_v = DevBuf::upload(&v)?;
            let d_g = DevBuf::upload(&gate)?;
            let d_b = DevBuf::upload(&beta)?;
            let d_out = DevBuf::alloc(nh * hd * 4)?;
            let bytes = ((2 * state.len() + q.len() + k.len() + v.len() + nh * hd + nh * 2) * 4) as f64;
            let avg_ms = timer.time_stream_ms(std::ptr::null_mut(), warmup, iters, || unsafe {
                rdna4_hip::launch_deltanet_step_f32(
                    d_state.ptr, d_q.ptr, d_k.ptr, d_v.ptr, d_g.ptr, d_b.ptr, d_out.ptr,
                    nh as c_int, hd as c_int, std::ptr::null_mut(),
                )
            })?;
            rows.push(ResidentBenchRow {
                name: "deltanet_step (52,128)".into(),
                avg_ms,
                gbps: if avg_ms > 0.0 { bytes / (avg_ms * 1e6) } else { 0.0 },
            });
        }

        // 4. sandwich_rmsnorm_quant_i8 (16,6656)
        {
            let (r, h) = (16usize, 6656usize);
            let ngrp = h.div_ceil(128);
            let x = vec![0.25_f32; r * h];
            let res = vec![0.1_f32; r * h];
            let wp = vec![1.0_f32; h];
            let wn = vec![1.0_f32; h];
            let d_x = DevBuf::upload(&x)?;
            let d_res = DevBuf::upload(&res)?;
            let d_wp = DevBuf::upload(&wp)?;
            let d_wn = DevBuf::upload(&wn)?;
            let d_q = DevBuf::alloc(r * h)?;
            let d_s = DevBuf::alloc(r * ngrp * 4)?;
            let bytes = ((3 * r * h + 2 * h + r * ngrp) * 4 + r * h) as f64;
            let avg_ms = timer.time_stream_ms(std::ptr::null_mut(), warmup, iters, || unsafe {
                rdna4_hip::launch_sandwich_rmsnorm_quant_i8(
                    d_x.ptr, d_res.ptr, d_wp.ptr, d_wn.ptr, d_q.ptr, d_s.ptr,
                    r as c_int, h as c_int, 1e-6_f32, 1e-6_f32, std::ptr::null_mut(),
                )
            })?;
            rows.push(ResidentBenchRow {
                name: "sandwich_rmsnorm_quant_i8 (16,6656)".into(),
                avg_ms,
                gbps: if avg_ms > 0.0 { bytes / (avg_ms * 1e6) } else { 0.0 },
            });
        }

        // 5. swiglu_quant_i8 (16,17408)
        {
            let (r, inter) = (16usize, 17_408usize);
            let ngrp = inter.div_ceil(128);
            let gate = vec![0.5_f32; r * inter];
            let up = vec![0.25_f32; r * inter];
            let d_g = DevBuf::upload(&gate)?;
            let d_u = DevBuf::upload(&up)?;
            let d_q = DevBuf::alloc(r * inter)?;
            let d_s = DevBuf::alloc(r * ngrp * 4)?;
            let bytes = ((2 * r * inter + r * ngrp) * 4 + r * inter) as f64;
            let avg_ms = timer.time_stream_ms(std::ptr::null_mut(), warmup, iters, || unsafe {
                rdna4_hip::launch_swiglu_quant_i8(
                    d_g.ptr, d_u.ptr, d_q.ptr, d_s.ptr,
                    r as c_int, inter as c_int, std::ptr::null_mut(),
                )
            })?;
            rows.push(ResidentBenchRow {
                name: "swiglu_quant_i8 (16,17408)".into(),
                avg_ms,
                gbps: if avg_ms > 0.0 { bytes / (avg_ms * 1e6) } else { 0.0 },
            });
        }

        // 6. lm_head_q8_topk (32768,4096,16)
        {
            let (v, h, tk) = (32_768usize, 4096usize, 16usize);
            let w_q8 = vec![1_i8; v * h];
            let w_scale = vec![f32_to_f16_bits_bench(0.02); v];
            let x_f16 = vec![f32_to_f16_bits_bench(0.1); h];
            let scratch = LmHeadScratch::new(tk as c_int)?;
            let d_w = DevBuf::upload(&w_q8)?;
            let d_s = DevBuf::upload(&w_scale)?;
            let d_x = DevBuf::upload(&x_f16)?;
            let d_ids = DevBuf::alloc(tk * 4)?;
            let d_vals = DevBuf::alloc(tk * 4)?;
            let bytes = (w_q8.len() + (w_scale.len() + x_f16.len()) * 2 + tk * 8) as f64;
            let avg_ms = timer.time_stream_ms(std::ptr::null_mut(), warmup.min(3), iters, || unsafe {
                rdna4_hip::launch_lm_head_q8_topk(
                    d_w.ptr, d_s.ptr, d_x.ptr,
                    scratch.cand_ids_ptr(), scratch.cand_vals_ptr(),
                    d_ids.ptr, d_vals.ptr,
                    v as c_int, h as c_int, tk as c_int, std::ptr::null_mut(),
                )
            })?;
            rows.push(ResidentBenchRow {
                name: "lm_head_q8_topk (32768,4096,16)".into(),
                avg_ms,
                gbps: if avg_ms > 0.0 { bytes / (avg_ms * 1e6) } else { 0.0 },
            });
        }

        // 7. Full Glimmer fused decode layer (M=1, hidden=6656, inter=17408, heads=52, d=128)
        //    Captured in a single HIP Graph when `use_graph == true`.
        {
            let (h, inter, nh, hd) = (6656usize, 17_408usize, 52usize, 128usize);
            let ngrp_h = h.div_ceil(128);
            let ngrp_i = inter.div_ceil(128);

            let d_x = DevBuf::upload(&vec![0.25_f32; h])?;
            let d_res = DevBuf::upload(&vec![0.1_f32; h])?;
            let d_wp = DevBuf::upload(&vec![1.0_f32; h])?;
            let d_wn = DevBuf::upload(&vec![1.0_f32; h])?;
            let d_q_h = DevBuf::alloc(h)?;
            let d_s_h = DevBuf::alloc(ngrp_h * 4)?;

            let d_w_hh = DevBuf::upload(&vec![11_i8; h * h])?;
            let d_ws_hh = DevBuf::upload(&vec![0.02_f32; h * ngrp_h])?;
            let d_y_h = DevBuf::alloc(h * 4)?;

            let d_state = DevBuf::upload(&vec![0.01_f32; nh * hd * hd])?;
            let d_gate_dn = DevBuf::upload(&vec![0.95_f32; nh])?;
            let d_beta_dn = DevBuf::upload(&vec![0.35_f32; nh])?;
            let d_dn_out = DevBuf::alloc(h * 4)?;

            let d_w_ih = DevBuf::upload(&vec![11_i8; inter * h])?;
            let d_ws_ih = DevBuf::upload(&vec![0.02_f32; inter * ngrp_h])?;
            let d_ffn_g = DevBuf::alloc(inter * 4)?;
            let d_ffn_u = DevBuf::alloc(inter * 4)?;
            let d_q_i = DevBuf::alloc(inter)?;
            let d_s_i = DevBuf::alloc(ngrp_i * 4)?;

            let d_w_hi = DevBuf::upload(&vec![11_i8; h * inter])?;
            let d_ws_hi = DevBuf::upload(&vec![0.02_f32; h * ngrp_i])?;

            let launch_layer = |stream: ffi::hipStream_t| -> Result<(), BackendError> {
                unsafe {
                    rdna4_hip::launch_sandwich_rmsnorm_quant_i8(
                        d_x.ptr, d_res.ptr, d_wp.ptr, d_wn.ptr, d_q_h.ptr, d_s_h.ptr,
                        1, h as c_int, 1e-6_f32, 1e-6_f32, stream,
                    )?;
                    rdna4_hip::launch_w8a8_gemv_i8(
                        d_w_hh.ptr, d_ws_hh.ptr, d_q_h.ptr, d_s_h.ptr, d_y_h.ptr,
                        1, h as c_int, h as c_int, stream,
                    )?;
                    rdna4_hip::launch_deltanet_step_f32(
                        d_state.ptr, d_y_h.ptr, d_y_h.ptr, d_y_h.ptr,
                        d_gate_dn.ptr, d_beta_dn.ptr, d_dn_out.ptr,
                        nh as c_int, hd as c_int, stream,
                    )?;
                    rdna4_hip::launch_w8a8_gemv_i8(
                        d_w_hh.ptr, d_ws_hh.ptr, d_q_h.ptr, d_s_h.ptr, d_y_h.ptr,
                        1, h as c_int, h as c_int, stream,
                    )?;
                    rdna4_hip::launch_sandwich_rmsnorm_quant_i8(
                        d_y_h.ptr, d_res.ptr, d_wp.ptr, d_wn.ptr, d_q_h.ptr, d_s_h.ptr,
                        1, h as c_int, 1e-6_f32, 1e-6_f32, stream,
                    )?;
                    rdna4_hip::launch_w8a8_gemv_i8(
                        d_w_ih.ptr, d_ws_ih.ptr, d_q_h.ptr, d_s_h.ptr, d_ffn_g.ptr,
                        1, inter as c_int, h as c_int, stream,
                    )?;
                    rdna4_hip::launch_w8a8_gemv_i8(
                        d_w_ih.ptr, d_ws_ih.ptr, d_q_h.ptr, d_s_h.ptr, d_ffn_u.ptr,
                        1, inter as c_int, h as c_int, stream,
                    )?;
                    rdna4_hip::launch_swiglu_quant_i8(
                        d_ffn_g.ptr, d_ffn_u.ptr, d_q_i.ptr, d_s_i.ptr,
                        1, inter as c_int, stream,
                    )?;
                    rdna4_hip::launch_w8a8_gemv_i8(
                        d_w_hi.ptr, d_ws_hi.ptr, d_q_i.ptr, d_s_i.ptr, d_y_h.ptr,
                        1, h as c_int, inter as c_int, stream,
                    )
                }
            };

            let layer_bytes =
                (2 * h * h + 2 * inter * h + h * inter + 2 * nh * hd * hd * 4) as f64;
            let (name, avg_ms) = if use_graph {
                let graph = Rdna4HipGraph::capture(launch_layer)?;
                let ms = timer.time_stream_ms(graph.stream(), warmup, iters, || graph.launch())?;
                ("glimmer_decode_layer (graph)".to_string(), ms)
            } else {
                let ms = timer.time_stream_ms(std::ptr::null_mut(), warmup, iters, || {
                    launch_layer(std::ptr::null_mut())
                })?;
                ("glimmer_decode_layer (stream)".to_string(), ms)
            };
            rows.push(ResidentBenchRow {
                name,
                avg_ms,
                gbps: if avg_ms > 0.0 { layer_bytes / (avg_ms * 1e6) } else { 0.0 },
            });
        }

        Ok(rows)
    }
}

#[cfg(test)]

mod tests {
    use super::*;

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

    #[test]
    fn rdna4_device_cpu_dispatch_smoke() {
        let dev = Rdna4Device::cpu();
        assert_eq!(dev.backend(), Rdna4Backend::Cpu);
        assert!(!dev.is_gpu());
        assert_eq!(dev.backend_name(), "cpu");

        let (m, n, k) = (2usize, 4usize, 64usize);
        let nblk = k / 32;
        let w_qs: Vec<u8> = (0..n * (k / 2)).map(|i| ((i * 19 + 5) & 0xFF) as u8).collect();
        let scales = vec![f32_to_f16_bits(0.1); n * nblk];
        let mins = vec![f32_to_f16_bits(0.5); n * nblk];
        let x: Vec<u16> = (0..m * k)
            .map(|i| f32_to_f16_bits((i % 5) as f32 * 0.25))
            .collect();
        let mut y_q4k = vec![0.0; m * n];
        let mut y_iq4 = vec![0.0; m * n];
        let lut: [f32; 16] = std::array::from_fn(|i| i as f32 - 7.5);
        dev.q4k_gemv_f16(&w_qs, &scales, &mins, &x, &mut y_q4k, m, n, k)
            .unwrap();
        dev.iq4_gemv_f16(&w_qs, &scales, &lut, &x, &mut y_iq4, m, n, k)
            .unwrap();
        assert!(y_q4k.iter().all(|v| v.is_finite()));
        assert!(y_iq4.iter().all(|v| v.is_finite()));

        let mut qk = vec![1.0_f32, 0.0, 0.0, 1.0];
        dev.rope_fp64(&mut qk, &[500_000], 1, 1, 4, 500_000.0, 1.0)
            .unwrap();
        assert!(((qk[0] * qk[0] + qk[2] * qk[2]) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn rdna4_device_auto_dispatch_matches_cpu() {
        let cpu = Rdna4Device::cpu();
        let auto = Rdna4Device::auto();
        assert!(!auto.backend_name().is_empty());

        // lm_head_q8_topk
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
        let mut cpu_ids = vec![0_i32; top_k];
        let mut cpu_vals = vec![0.0_f32; top_k];
        let mut auto_ids = vec![0_i32; top_k];
        let mut auto_vals = vec![0.0_f32; top_k];
        cpu.lm_head_q8_topk(
            &w_q8,
            &w_scale,
            &x_f16,
            &mut cpu_ids,
            &mut cpu_vals,
            vocab,
            hidden,
            top_k,
        )
        .unwrap();
        auto.lm_head_q8_topk(
            &w_q8,
            &w_scale,
            &x_f16,
            &mut auto_ids,
            &mut auto_vals,
            vocab,
            hidden,
            top_k,
        )
        .unwrap();
        assert_eq!(auto_ids, cpu_ids);
        for i in 0..top_k {
            assert!(
                (auto_vals[i] - cpu_vals[i]).abs() < 1e-2,
                "rank {i}: auto={} cpu={}",
                auto_vals[i],
                cpu_vals[i]
            );
        }

        // dflash2_verify_tree
        let parent = [-1_i32, 0, 0, 0, 2];
        let draft = [10_i32, 11, 12, 13, 14];
        let mut target = [99_i32; 5];
        target[0] = 12;
        target[2] = 14;
        target[4] = 42;
        let mut cpu_acc = [0_i32; 5];
        let mut auto_acc = [0_i32; 5];
        let cpu_len = cpu
            .dflash2_verify_tree(&draft, &parent, &target, None, None, None, &mut cpu_acc, true)
            .unwrap();
        let auto_len = auto
            .dflash2_verify_tree(&draft, &parent, &target, None, None, None, &mut auto_acc, true)
            .unwrap();
        assert_eq!(auto_len, cpu_len);
        assert_eq!(&auto_acc[..auto_len], &cpu_acc[..cpu_len]);

        // deltanet_step_f32
        let mut cpu_state = vec![0.0_f32; 2 * 128 * 128];
        let mut auto_state = cpu_state.clone();
        let q = vec![0.25_f32; 2 * 128];
        let k = vec![0.25_f32; 2 * 128];
        let v = vec![0.5_f32; 2 * 128];
        let gate = vec![0.9_f32; 2];
        let beta = vec![0.3_f32; 2];
        let mut cpu_out = vec![0.0_f32; 2 * 128];
        let mut auto_out = vec![0.0_f32; 2 * 128];
        cpu.deltanet_step_f32(&mut cpu_state, &q, &k, &v, &gate, &beta, &mut cpu_out, 2, 128)
            .unwrap();
        auto.deltanet_step_f32(&mut auto_state, &q, &k, &v, &gate, &beta, &mut auto_out, 2, 128)
            .unwrap();
        let max_err = cpu_out
            .iter()
            .zip(&auto_out)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_err < 1e-4, "deltanet max_err={max_err}");
    }

    #[test]
    fn rdna4_device_lm_head_tie_break() {
        let vocab = 16usize;
        let hidden = 16usize;
        let top_k = 4usize;
        let w_q8 = vec![1_i8; vocab * hidden];
        let w_scale = vec![f32_to_f16_bits(0.5); vocab];
        let x_f16 = vec![f32_to_f16_bits(1.0); hidden];

        for dev in [Rdna4Device::cpu(), Rdna4Device::auto()] {
            let mut ids = vec![-1_i32; top_k];
            let mut vals = vec![0.0_f32; top_k];
            dev.lm_head_q8_topk(&w_q8, &w_scale, &x_f16, &mut ids, &mut vals, vocab, hidden, top_k)
                .unwrap();
            assert_eq!(ids, vec![0, 1, 2, 3], "backend={}", dev.backend_name());
        }
    }

    #[test]
    fn rdna4_device_sandwich_rmsnorm_quant_i8() {
        let rows = 4usize;
        let hidden = 256usize;
        let ngrp = hidden.div_ceil(128);
        let x: Vec<f32> = (0..rows * hidden)
            .map(|i| (((i * 23 + 7) % 101) as f32 - 50.0) * 0.03)
            .collect();
        let res_init: Vec<f32> = (0..rows * hidden)
            .map(|i| (((i * 13 + 5) % 83) as f32 - 41.0) * 0.02)
            .collect();
        let w_post: Vec<f32> = (0..hidden)
            .map(|i| 0.8 + ((i % 13) as f32) * 0.03)
            .collect();
        let w_norm: Vec<f32> = (0..hidden)
            .map(|i| 0.9 + ((i % 11) as f32) * 0.025)
            .collect();

        let cpu = Rdna4Device::cpu();
        let auto = Rdna4Device::auto();

        let mut cpu_res = res_init.clone();
        let mut cpu_q = vec![0_i8; rows * hidden];
        let mut cpu_s = vec![0.0_f32; rows * ngrp];
        cpu.sandwich_rmsnorm_quant_i8(
            &x,
            &mut cpu_res,
            &w_post,
            &w_norm,
            &mut cpu_q,
            &mut cpu_s,
            rows,
            hidden,
            1e-6,
            1e-5,
        )
        .unwrap();

        let mut auto_res = res_init;
        let mut auto_q = vec![0_i8; rows * hidden];
        let mut auto_s = vec![0.0_f32; rows * ngrp];
        auto.sandwich_rmsnorm_quant_i8(
            &x,
            &mut auto_res,
            &w_post,
            &w_norm,
            &mut auto_q,
            &mut auto_s,
            rows,
            hidden,
            1e-6,
            1e-5,
        )
        .unwrap();

        assert!(cpu_s.iter().all(|s| *s > 0.0 && s.is_finite()));
        let res_err = cpu_res
            .iter()
            .zip(&auto_res)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let scale_err = cpu_s
            .iter()
            .zip(&auto_s)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let q_diff = cpu_q
            .iter()
            .zip(&auto_q)
            .map(|(&a, &b)| (a as i32 - b as i32).abs())
            .max()
            .unwrap_or(0);
        assert!(res_err < 1e-4, "res_err={res_err}");
        assert!(scale_err < 1e-5, "scale_err={scale_err}");
        assert!(q_diff <= 1, "q_diff={q_diff}");
    }

    #[test]
    fn rdna4_device_swiglu_quant_i8() {
        let rows = 4usize;
        let inter = 512usize;
        let ngrp = inter.div_ceil(128);
        let gate: Vec<f32> = (0..rows * inter)
            .map(|i| (((i * 29 + 3) % 97) as f32 - 48.0) * 0.05)
            .collect();
        let up: Vec<f32> = (0..rows * inter)
            .map(|i| (((i * 19 + 11) % 89) as f32 - 44.0) * 0.04)
            .collect();

        let cpu = Rdna4Device::cpu();
        let auto = Rdna4Device::auto();

        let mut cpu_q = vec![0_i8; rows * inter];
        let mut cpu_s = vec![0.0_f32; rows * ngrp];
        cpu.swiglu_quant_i8(&gate, &up, &mut cpu_q, &mut cpu_s, rows, inter)
            .unwrap();

        let mut auto_q = vec![0_i8; rows * inter];
        let mut auto_s = vec![0.0_f32; rows * ngrp];
        auto.swiglu_quant_i8(&gate, &up, &mut auto_q, &mut auto_s, rows, inter)
            .unwrap();

        assert!(cpu_s.iter().all(|s| *s > 0.0 && s.is_finite()));
        let scale_err = cpu_s
            .iter()
            .zip(&auto_s)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let q_diff = cpu_q
            .iter()
            .zip(&auto_q)
            .map(|(&a, &b)| (a as i32 - b as i32).abs())
            .max()
            .unwrap_or(0);
        assert!(scale_err < 1e-5, "scale_err={scale_err}");
        assert!(q_diff <= 1, "q_diff={q_diff}");
    }
}
