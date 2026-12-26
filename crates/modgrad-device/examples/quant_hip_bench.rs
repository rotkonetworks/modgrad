//! Pure-Rust GPU bandwidth microbenchmark and GGUF active-byte ceiling auditor
//! for `modgrad-device::backend::quant_hip`.
//!
//! Usage (on ROCm host):
//!   ROCM_ARCH=gfx1201 cargo run --release -p modgrad-device --features rocm \
//!     --example quant_hip_bench -- [path/to/model.gguf]

#[cfg(feature = "rocm")]
mod bench_impl {
    use std::collections::BTreeMap;
    use std::fs::File;
    use std::io::BufReader;
    use std::os::raw::{c_int, c_void};
    use std::time::Instant;

    use modgrad_device::backend::quant_hip;
    use modgrad_device::backend::rocm::{ffi, HipBuffer};
    use modgrad_device::kfd::gguf::{f32_to_f16, GgmlType, GgufFile};

    const HIP_MEMCPY_DEVICE_TO_DEVICE: c_int = 3;

    type HipEvent = *mut c_void;

    #[link(name = "amdhip64")]
    unsafe extern "C" {
        fn hipEventCreate(event: *mut HipEvent) -> ffi::hipError_t;
        fn hipEventRecord(event: HipEvent, stream: ffi::hipStream_t) -> ffi::hipError_t;
        fn hipEventSynchronize(event: HipEvent) -> ffi::hipError_t;
        fn hipEventElapsedTime(ms: *mut f32, start: HipEvent, stop: HipEvent) -> ffi::hipError_t;
        fn hipEventDestroy(event: HipEvent) -> ffi::hipError_t;
    }

    struct EventTimer {
        start: HipEvent,
        stop: HipEvent,
    }

    impl EventTimer {
        fn new() -> Self {
            let mut start: HipEvent = std::ptr::null_mut();
            let mut stop: HipEvent = std::ptr::null_mut();
            unsafe {
                assert_eq!(hipEventCreate(&mut start), 0);
                assert_eq!(hipEventCreate(&mut stop), 0);
            }
            Self { start, stop }
        }

        fn measure_ms(&self, iters: usize, mut f: impl FnMut()) -> f32 {
            // Warmup
            f();
            quant_hip::stream_sync().unwrap();
            unsafe {
                assert_eq!(hipEventRecord(self.start, std::ptr::null_mut()), 0);
                for _ in 0..iters {
                    f();
                }
                assert_eq!(hipEventRecord(self.stop, std::ptr::null_mut()), 0);
                assert_eq!(hipEventSynchronize(self.stop), 0);
                let mut ms = 0.0f32;
                assert_eq!(hipEventElapsedTime(&mut ms, self.start, self.stop), 0);
                ms / iters as f32
            }
        }
    }

    impl Drop for EventTimer {
        fn drop(&mut self) {
            unsafe {
                hipEventDestroy(self.start);
                hipEventDestroy(self.stop);
            }
        }
    }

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
            GgmlType::Q8_0
            | GgmlType::IQ4_NL
            | GgmlType::IQ2_XS
            | GgmlType::IQ2_S
            | GgmlType::IQ3_XXS
            | GgmlType::IQ3_S => {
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

    fn tensor_group(name: &str) -> &'static str {
        if name == "output.weight" {
            "lm_head"
        } else if name == "token_embd.weight" {
            "tok_embd"
        } else if name.contains("ffn_gate_up_exps") {
            "moe_gate_up"
        } else if name.contains("ffn_down_exps") {
            "moe_down"
        } else if name.contains("ffn_gate_inp") {
            "router"
        } else if name.contains("attn_output") {
            "wo"
        } else if name.contains("attn_q")
            || name.contains("attn_k")
            || name.contains("attn_v")
            || name.contains("attn_rel")
            || name.contains("attn_sink")
            || name.contains("wqkv_gate")
        {
            if name.ends_with(".weight") && !name.contains("norm") && !name.contains("clip") && !name.contains("conv") {
                "attn_proj"
            } else {
                "attn_aux"
            }
        } else if name.contains("loop") {
            "loop_ctrl"
        } else {
            "other"
        }
    }

    fn audit_gguf(path: &str, measured_bw_gbs: f64) -> Result<(), String> {
        let f = File::open(path).map_err(|e| format!("open {path}: {e}"))?;
        let mut r = BufReader::new(f);
        let gguf = GgufFile::parse(&mut r)?;
        let n_layers = gguf.meta_u32("inkling2_loop.block_count").unwrap_or(24) as usize;
        let loop_start = gguf.meta_u32("inkling2_loop.loop.start").unwrap_or(n_layers as u32) as usize;
        let loop_end = gguf.meta_u32("inkling2_loop.loop.end").unwrap_or(n_layers as u32) as usize;
        let loop_count = gguf.meta_u32("inkling2_loop.loop.count").unwrap_or(1) as usize;
        let n_exp = gguf.meta_u32("inkling2_loop.expert_count").unwrap_or(1) as usize;
        let top_k = gguf.meta_u32("inkling2_loop.expert_used_count").unwrap_or(1) as usize;

        let mut total_by_dt: BTreeMap<String, usize> = BTreeMap::new();
        let mut active_by_dt: BTreeMap<String, f64> = BTreeMap::new();
        let mut active_by_grp: BTreeMap<&'static str, f64> = BTreeMap::new();
        let mut active_grp_dt: BTreeMap<(&'static str, String), f64> = BTreeMap::new();
        let mut total_bytes = 0usize;
        let mut active_bytes = 0.0f64;

        for (name, info) in &gguf.tensors {
            let bytes = info.data_bytes();
            total_bytes += bytes;
            let dt_s = format!("{:?}", info.dtype);
            *total_by_dt.entry(dt_s.clone()).or_default() += bytes;

            let passes = if let Some(rest) = name.strip_prefix("blk.") {
                if let Some((idx_s, _)) = rest.split_once('.') {
                    if let Ok(phys) = idx_s.parse::<usize>() {
                        if phys >= loop_start && phys < loop_end {
                            loop_count as f64
                        } else {
                            1.0
                        }
                    } else {
                        1.0
                    }
                } else {
                    1.0
                }
            } else if name.contains("loop_ctrl") || name.contains("loop.") {
                loop_count.saturating_sub(1) as f64
            } else {
                1.0
            };

            let act = if name == "token_embd.weight" {
                let d = info.dims.first().copied().unwrap_or(0);
                (d * 2) as f64
            } else if name.contains("_exps.weight") {
                (bytes as f64) * (top_k as f64 / n_exp.max(1) as f64) * passes
            } else {
                (bytes as f64) * passes
            };

            let grp = tensor_group(name);
            active_bytes += act;
            *active_by_dt.entry(dt_s.clone()).or_default() += act;
            *active_by_grp.entry(grp).or_default() += act;
            *active_grp_dt.entry((grp, dt_s)).or_default() += act;
        }

        println!("\n=== GGUF Audit: {path} ===");
        println!(
            "arch={:?} total={:.2} GiB | loop={loop_start}..{loop_end} x{loop_count} experts={top_k}/{n_exp}",
            gguf.architecture(),
            total_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
        );
        println!("Active bytes/token (ideal, 0 cache reuse): {:.2} MiB ({:.3} GB)", active_bytes / (1024.0 * 1024.0), active_bytes / 1e9);
        let floor_ms = (active_bytes / 1e9) / measured_bw_gbs * 1000.0;
        println!("Theoretical floor @ {:.1} GB/s D2D: {:.2} ms/tok ({:.1} tok/s)", measured_bw_gbs, floor_ms, 1000.0 / floor_ms);

        println!("\n--- By tensor group (active MiB/tok & ideal ms) ---");
        let mut grps: Vec<_> = active_by_grp.into_iter().collect();
        grps.sort_by(|a, b| b.1.total_cmp(&a.1));
        for (g, b) in grps {
            let ms = (b / 1e9) / measured_bw_gbs * 1000.0;
            println!("  {g:12}: {:7.2} MiB ({:5.1}%)  floor={:.2} ms", b / (1024.0 * 1024.0), 100.0 * b / active_bytes, ms);
        }

        println!("\n--- By GGML dtype (total MiB | active MiB/tok) ---");
        let mut dts: Vec<_> = active_by_dt.into_iter().collect();
        dts.sort_by(|a, b| b.1.total_cmp(&a.1));
        for (dt, ab) in dts {
            let tb = total_by_dt.get(&dt).copied().unwrap_or(0);
            println!("  {dt:10}: total={:8.2} MiB | active={:7.2} MiB/tok ({:5.1}%)", tb as f64 / (1024.0 * 1024.0), ab / (1024.0 * 1024.0), 100.0 * ab / active_bytes);
        }

        println!("\n--- Hot (group, dtype) breakdown (>= 1 MiB/tok) ---");
        let mut gd: Vec<_> = active_grp_dt.into_iter().collect();
        gd.sort_by(|a, b| b.1.total_cmp(&a.1));
        for ((g, dt), ab) in gd {
            if ab >= 1024.0 * 1024.0 {
                println!("  {g:12} {dt:10}: {:7.2} MiB/tok", ab / (1024.0 * 1024.0));
            }
        }
        Ok(())
    }

    pub fn run() -> Result<(), String> {
        let gguf_path = std::env::args()
            .nth(1)
            .unwrap_or_else(|| "/steam/llm/inkling-2-mini/Inkling-2-Mini-UD-Q3_K_XL.gguf".into());

        let timer = EventTimer::new();

        // 1. Measure real D2D bandwidth (256 MiB copy -> 512 MiB R+W traffic).
        let copy_bytes = 256usize * 1024 * 1024;
        let d_src = HipBuffer::new(copy_bytes).map_err(|e| e.to_string())?;
        let d_dst = HipBuffer::new(copy_bytes).map_err(|e| e.to_string())?;
        let d2d_ms = timer.measure_ms(30, || unsafe {
            let e = ffi::hipMemcpy(
                d_dst.device_ptr(),
                d_src.device_ptr(),
                copy_bytes,
                HIP_MEMCPY_DEVICE_TO_DEVICE,
            );
            assert_eq!(e, 0, "hipMemcpy D2D failed: {e}");
        });
        let d2d_gbs = (2.0 * copy_bytes as f64) / (d2d_ms as f64 * 1e6);
        println!("Measured D2D memcpy (256 MiB): {:.3} ms -> {:.1} GB/s (R+W)", d2d_ms, d2d_gbs);
        drop(d_src);
        drop(d_dst);

        // 2. Audit GGUF active bytes / ceiling.
        if std::path::Path::new(&gguf_path).exists() {
            audit_gguf(&gguf_path, d2d_gbs)?;
        } else {
            println!("Skipping GGUF audit (not found: {gguf_path})");
        }

        // 3. Benchmark all 13 matvec_* kernels across representative shapes.
        let dtypes = [
            GgmlType::F32,
            GgmlType::BF16,
            GgmlType::Q8_0,
            GgmlType::IQ4_NL,
            GgmlType::NVFP4,
            GgmlType::IQ2_XS,
            GgmlType::IQ2_S,
            GgmlType::IQ3_XXS,
            GgmlType::IQ3_S,
            GgmlType::Q3_K,
            GgmlType::Q4_K,
            GgmlType::Q5_K,
            GgmlType::Q6_K,
        ];
        let shapes: &[(usize, usize, usize)] = &[
            (2304, 2304, 50),
            (3072, 2304, 50),
            (1024, 2304, 80),
            (128, 2304, 150),
            (24, 2304, 200),
        ];

        println!("\n=== matvec_* bandwidth (GB/s) across shapes (n_rows x n_cols) ===");
        print!("{:10}", "dtype");
        for &(r, c, _) in shapes {
            print!(" | {:>13}", format!("{r}x{c}"));
        }
        println!();
        for (di, &dt) in dtypes.iter().enumerate() {
            print!("{:10}", format!("{dt:?}"));
            for &(n_rows, n_cols, iters) in shapes {
                let raw = make_valid_tensor(dt, n_rows, n_cols, 10 + di as u64 * 31 + n_rows as u64);
                let w_bytes = raw.len();
                let d_w = HipBuffer::new(w_bytes).map_err(|e| e.to_string())?;
                d_w.copy_from_host_bytes(&raw).map_err(|e| e.to_string())?;
                let x = vec![0.01f32; n_cols];
                let d_x = HipBuffer::new(n_cols * 4).map_err(|e| e.to_string())?;
                d_x.copy_from_host(&x).map_err(|e| e.to_string())?;
                let d_y = HipBuffer::new(n_rows * 4).map_err(|e| e.to_string())?;
                let ms = timer.measure_ms(iters, || unsafe {
                    quant_hip::launch_matvec(
                        dt,
                        d_w.device_ptr(),
                        0,
                        d_x.device_ptr(),
                        d_y.device_ptr(),
                        n_rows,
                        n_cols,
                        1.0,
                        false,
                    )
                    .unwrap();
                });
                let total_b = (w_bytes + n_cols * 4 + n_rows * 4) as f64;
                let gbs = total_b / (ms as f64 * 1e6);
                print!(" | {:5.1} ({:4.0}u)", gbs, ms * 1000.0);
            }
            println!();
        }

        // 4. Benchmark matvec_moe_* (top_k=8, 128 experts allocated for realistic cache-cold reads).
        let n_exp = 128usize;
        let top_k = 8usize;
        let moe_shapes: &[(usize, usize, bool)] = &[
            (2304, 2304, false), // gate_up
            (2304, 1152, true),  // down
        ];
        let exp_ids: [i32; 8] = [3, 19, 41, 57, 73, 88, 102, 125];
        let exp_scales: [f32; 8] = [0.5; 8];
        let id_bytes: Vec<u8> = exp_ids.iter().flat_map(|i| i.to_le_bytes()).collect();
        let d_ids = HipBuffer::new(top_k * 4).map_err(|e| e.to_string())?;
        d_ids.copy_from_host_bytes(&id_bytes).map_err(|e| e.to_string())?;
        let d_sc = HipBuffer::new(top_k * 4).map_err(|e| e.to_string())?;
        d_sc.copy_from_host(&exp_scales).map_err(|e| e.to_string())?;

        println!("\n=== matvec_moe_* bandwidth (top_k=8, 128 experts) ===");
        println!("{:10} | {:>15} | {:>15}", "dtype", "2304x2304 (gu)", "2304x1152 (dn)");
        for (di, &dt) in dtypes.iter().enumerate() {
            // Skip F32 MoE if 128 experts would be huge (> 2.5 GiB).
            if dt == GgmlType::F32 {
                println!("{:10} | {:>15} | {:>15}", "F32", "skip (OOM)", "skip (OOM)");
                continue;
            }
            print!("{:10}", format!("{dt:?}"));
            for &(n_rows, n_cols, per_exp_x) in moe_shapes {
                let (bb, be) = dt.block_size();
                let exp_bytes = n_rows * (n_cols / be) * bb;
                let total_alloc = n_exp * exp_bytes;
                let t0 = Instant::now();
                let raw = make_valid_tensor(dt, 1, n_cols, 500 + di as u64);
                let mut one_exp = Vec::with_capacity(exp_bytes);
                for _ in 0..n_rows {
                    one_exp.extend_from_slice(&raw);
                }
                let d_w = HipBuffer::new(total_alloc).map_err(|e| e.to_string())?;
                // Copy distinct offsets for the 8 active experts (skip initializing all 128 for speed).
                for &eid in &exp_ids {
                    unsafe {
                        let dst = (d_w.device_ptr() as *mut u8).add(eid as usize * exp_bytes) as *mut c_void;
                        let e = ffi::hipMemcpy(
                            dst,
                            one_exp.as_ptr() as *const c_void,
                            exp_bytes,
                            ffi::HIP_MEMCPY_HOST_TO_DEVICE,
                        );
                        assert_eq!(e, 0);
                    }
                }
                let _ = t0;
                let x_stride = if per_exp_x { n_cols } else { 0 };
                let x_len = if per_exp_x { top_k * n_cols } else { n_cols };
                let d_x = HipBuffer::new(x_len * 4).map_err(|e| e.to_string())?;
                d_x.copy_from_host(&vec![0.01f32; x_len]).map_err(|e| e.to_string())?;
                let d_y = HipBuffer::new(top_k * n_rows * 4).map_err(|e| e.to_string())?;
                let ms = timer.measure_ms(50, || unsafe {
                    quant_hip::launch_matvec_moe(
                        dt,
                        d_w.device_ptr(),
                        exp_bytes as u64,
                        d_ids.device_ptr(),
                        d_sc.device_ptr(),
                        d_x.device_ptr(),
                        x_stride,
                        d_y.device_ptr(),
                        top_k,
                        n_rows,
                        n_cols,
                    )
                    .unwrap();
                });
                let read_b = (top_k * exp_bytes + x_len * 4 + top_k * n_rows * 4) as f64;
                let gbs = read_b / (ms as f64 * 1e6);
                print!(" | {:6.1} ({:4.0}u)", gbs, ms * 1000.0);
            }
            println!();
        }
        Ok(())
    }
}

fn main() -> Result<(), String> {
    #[cfg(feature = "rocm")]
    {
        bench_impl::run()
    }
    #[cfg(not(feature = "rocm"))]
    {
        Err("quant_hip_bench requires --features rocm".into())
    }
}
