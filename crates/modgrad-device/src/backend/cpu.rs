//! CPU reference backend. Always registered, handles every `Op` variant.
//!
//! Performance is not the primary goal — correctness is. These
//! implementations are the ground truth for the parity harness in
//! Task 1.3; GPU backends are considered correct exactly when their
//! output matches this one to a small tolerance.
//!
//! Parallelism via rayon where it's a clear win (matmul, sync, outer
//! product). Small ops stay serial because rayon overhead dominates.

use crate::rayon_shim::*;

use super::{AdamWArgs, Backend, BackendError, BufferBackend, ComputeCtx, DeviceInfo, DeviceKind, HostBuffer, Op, QuantKind, SyncBackwardScatterArgs};

/// Always-available fallback. Handles every op via pure Rust / rayon.
pub struct CpuBackend {
    threads: usize,
}

impl CpuBackend {
    pub fn new() -> Self {
        // rayon is native-only; wasm runs single-threaded via rayon_shim.
        #[cfg(not(target_arch = "wasm32"))]
        let threads = rayon::current_num_threads();
        #[cfg(target_arch = "wasm32")]
        let threads = 1;
        Self { threads }
    }
}

impl Default for CpuBackend {
    fn default() -> Self { Self::new() }
}

impl Backend for CpuBackend {
    fn name(&self) -> &'static str { "cpu" }

    fn device_info(&self) -> DeviceInfo {
        DeviceInfo {
            kind: DeviceKind::Cpu,
            name: format!("cpu ({} threads)", self.threads),
            total_mem_bytes: 0, // CPU has "infinite" from this layer's POV
            arch: None,
        }
    }

    fn supports(&self, op: &Op) -> bool {
        // CPU declines the Q4_K quantized path — nobody has written a
        // CPU Q4_K decoder in this crate, and the KFD kernel depends on
        // a specific weight layout that isn't trivially unpacked.
        // Future: port the GGUF Q4_K decode from modgrad-io.
        //
        // CPU also declines `MatvecResident` and the other Resident
        // variants — the operands are hip device pointers and CPU can't
        // dereference them. Callers must downgrade to the host-slice
        // variants for CPU dispatch.
        match op {
            Op::Matvec { quant: QuantKind::Q4K, .. } => false,
            Op::MatvecResident { .. } => false,
            Op::MatvecTResident { .. } => false,
            Op::OuterProductAccResident { .. } => false,
            Op::SgdUpdateResident { .. } => false,
            Op::AxpyResident { .. } => false,
            Op::SuperLinearFwdResident { .. } => false,
            Op::SuperLinearBwdDwResident { .. } => false,
            Op::SuperLinearBwdDxResident { .. } => false,
            Op::MatmulResidentNN { .. } => false,
            Op::MatmulResidentNT { .. } => false,
            Op::MatmulResidentTN { .. } => false,
            Op::MatmulResidentBf16Nn { .. } => false,
            Op::MatmulResidentBf16Nt { .. } => false,
            Op::MatmulResidentBf16Tn { .. } => false,
            Op::MatvecResidentBf16 { .. } => false,
            Op::RmsNormResident { .. } => false,
            Op::RmsNormBackwardResident { .. } => false,
            Op::DequantQ4KResident { .. } => false,
            Op::AdamWResident { .. } => false,
            Op::RopeBackwardResident { .. } => false,
            Op::LayerNormResident { .. } => false,
            Op::SoftmaxResident { .. } => false,
            Op::ActivationResident { .. } => false,
            Op::GluResident { .. } => false,
            Op::PerNeuronGluBatchedResident { .. } => false,
            Op::PerNeuronGluBwdBatchedResident { .. } => false,
            Op::OpTensorResident { .. } => false,
            Op::LayerNormBackwardResident { .. } => false,
            Op::SoftmaxBackwardResident { .. } => false,
            Op::ActivationBackwardResident { .. } => false,
            Op::GluBackwardResident { .. } => false,
            Op::GatherRowsResident { .. }
            | Op::ScatterAddRowsResident { .. }
            | Op::BmvMmResident { .. }
            | Op::BmvMmBackwardResident { .. } => false,
            _ => true,
        }
    }

    fn dispatch(&self, op: &mut Op) -> Result<(), BackendError> {
        match op {
            Op::MatmulNN { a, b, out, bias, m, k, n } => {
                matmul(a, b, out, *m, *k, *n, MatmulKind::NN);
                apply_bias(out, *bias, *m, *n);
                Ok(())
            }
            Op::MatmulNT { a, b, out, bias, m, k, n } => {
                matmul(a, b, out, *m, *k, *n, MatmulKind::NT);
                apply_bias(out, *bias, *m, *n);
                Ok(())
            }
            Op::MatmulTN { a, b, out, bias, m, k, n } => {
                matmul(a, b, out, *m, *k, *n, MatmulKind::TN);
                apply_bias(out, *bias, *m, *n);
                Ok(())
            }
            Op::Matvec { x, weight, bias, out, out_dim, in_dim, quant: QuantKind::F32 } => {
                matvec(x, weight, bias, out, *out_dim, *in_dim);
                Ok(())
            }
            Op::Matvec { quant: QuantKind::Q4K, .. } => Err(BackendError::Unsupported {
                op: "matvec",
                backend: "cpu",
            }),
            Op::MatvecResident { .. } => Err(BackendError::Unsupported {
                op: "matvec_resident",
                backend: "cpu",
            }),
            Op::MatvecTResident { .. } => Err(BackendError::Unsupported {
                op: "matvec_t_resident",
                backend: "cpu",
            }),
            Op::OuterProductAccResident { .. } => Err(BackendError::Unsupported {
                op: "outer_product_acc_resident",
                backend: "cpu",
            }),
            Op::SgdUpdateResident { .. } => Err(BackendError::Unsupported {
                op: "sgd_update_resident",
                backend: "cpu",
            }),
            Op::AxpyResident { .. } => Err(BackendError::Unsupported {
                op: "axpy_resident",
                backend: "cpu",
            }),
            Op::SuperLinearFwdResident { .. } => Err(BackendError::Unsupported {
                op: "super_linear_fwd_resident",
                backend: "cpu",
            }),
            Op::SuperLinearBwdDwResident { .. } => Err(BackendError::Unsupported {
                op: "super_linear_bwd_dw_resident",
                backend: "cpu",
            }),
            Op::SuperLinearBwdDxResident { .. } => Err(BackendError::Unsupported {
                op: "super_linear_bwd_dx_resident",
                backend: "cpu",
            }),
            Op::MatmulResidentNN { .. } => Err(BackendError::Unsupported {
                op: "matmul_resident_nn",
                backend: "cpu",
            }),
            Op::MatmulResidentNT { .. } => Err(BackendError::Unsupported {
                op: "matmul_resident_nt",
                backend: "cpu",
            }),
            Op::MatmulResidentTN { .. } => Err(BackendError::Unsupported {
                op: "matmul_resident_tn",
                backend: "cpu",
            }),
            Op::MatmulResidentBf16Nn { .. } => Err(BackendError::Unsupported {
                op: "matmul_resident_bf16_nn",
                backend: "cpu",
            }),
            Op::MatmulResidentBf16Nt { .. } => Err(BackendError::Unsupported {
                op: "matmul_resident_bf16_nt",
                backend: "cpu",
            }),
            Op::MatmulResidentBf16Tn { .. } => Err(BackendError::Unsupported {
                op: "matmul_resident_bf16_tn",
                backend: "cpu",
            }),
            Op::MatvecResidentBf16 { .. } => Err(BackendError::Unsupported {
                op: "matvec_resident_bf16",
                backend: "cpu",
            }),
            Op::RmsNormResident { .. } => Err(BackendError::Unsupported {
                op: "rms_norm_resident",
                backend: "cpu",
            }),
            Op::RmsNormBackwardResident { .. } => Err(BackendError::Unsupported {
                op: "rms_norm_backward_resident",
                backend: "cpu",
            }),
            Op::DequantQ4KResident { .. } => Err(BackendError::Unsupported {
                op: "dequant_q4k_resident",
                backend: "cpu",
            }),
            Op::AdamWResident { .. } => Err(BackendError::Unsupported {
                op: "adamw_resident",
                backend: "cpu",
            }),
            Op::RopeBackwardResident { .. } => Err(BackendError::Unsupported {
                op: "rope_backward_resident",
                backend: "cpu",
            }),
            Op::LayerNormResident { .. } => Err(BackendError::Unsupported {
                op: "layer_norm_resident",
                backend: "cpu",
            }),
            Op::SoftmaxResident { .. } => Err(BackendError::Unsupported {
                op: "softmax_resident",
                backend: "cpu",
            }),
            Op::ActivationResident { .. } => Err(BackendError::Unsupported {
                op: "activation_resident",
                backend: "cpu",
            }),
            Op::GluResident { .. } => Err(BackendError::Unsupported {
                op: "glu_resident",
                backend: "cpu",
            }),
            Op::PerNeuronGluBatchedResident { .. } => Err(BackendError::Unsupported {
                op: "per_neuron_glu_batched_resident",
                backend: "cpu",
            }),
            Op::PerNeuronGluBwdBatchedResident { .. } => Err(BackendError::Unsupported {
                op: "per_neuron_glu_bwd_batched_resident",
                backend: "cpu",
            }),
            Op::OpTensorResident { .. } => Err(BackendError::Unsupported {
                op: "op_tensor_resident",
                backend: "cpu",
            }),
            Op::LayerNormBackwardResident { .. } => Err(BackendError::Unsupported {
                op: "layer_norm_backward_resident",
                backend: "cpu",
            }),
            Op::SoftmaxBackwardResident { .. } => Err(BackendError::Unsupported {
                op: "softmax_backward_resident",
                backend: "cpu",
            }),
            Op::ActivationBackwardResident { .. } => Err(BackendError::Unsupported {
                op: "activation_backward_resident",
                backend: "cpu",
            }),
            Op::GluBackwardResident { .. } => Err(BackendError::Unsupported {
                op: "glu_backward_resident",
                backend: "cpu",
            }),
            Op::MatvecT { d_out, weight, d_input, out_dim, in_dim } => {
                matvec_t(d_out, weight, d_input, *out_dim, *in_dim);
                Ok(())
            }
            Op::OuterProductAcc { a, b, accum, m, n } => {
                outer_product_acc(a, b, accum, *m, *n);
                Ok(())
            }

            Op::LayerNormFwd { x, gamma, beta, out, cache, n_rows, n_cols } => {
                layer_norm_fwd(x, gamma, beta, out, cache.as_deref_mut(), *n_rows, *n_cols);
                Ok(())
            }
            Op::LayerNormBwd { d_out, x, gamma, cache, d_x, d_gamma, d_beta, n_rows, n_cols } => {
                layer_norm_bwd(d_out, x, gamma, cache, d_x, d_gamma, d_beta, *n_rows, *n_cols);
                Ok(())
            }
            Op::LnSiluFwd { x, gamma, beta, out, cache, n_rows, n_cols } => {
                ln_silu_fwd(x, gamma, beta, out, cache.as_deref_mut(), *n_rows, *n_cols);
                Ok(())
            }
            Op::SiluFwd { x, out } => { silu_fwd(x, out); Ok(()) }
            Op::SiluFwdInplace { x } => { silu_fwd_inplace(x); Ok(()) }
            Op::SiluBwd { d_out, x, d_x } => { silu_bwd(d_out, x, d_x); Ok(()) }
            Op::GluFwd { x, out } => { glu_fwd(x, out); Ok(()) }
            Op::GluBwd { d_out, x, d_x } => { glu_bwd(d_out, x, d_x); Ok(()) }
            Op::PerNeuronGluBwd { d_out, x, d_x, n_neurons, feat_per_neuron } => {
                per_neuron_glu_bwd(d_out, x, d_x, *n_neurons, *feat_per_neuron);
                Ok(())
            }

            Op::ReduceL2Sq { x, out } => {
                out[0] = x.iter().map(|v| v * v).sum();
                Ok(())
            }
            Op::SgdUpdate { w, g, lr } => {
                let lr = *lr;
                for (w, g) in w.iter_mut().zip(g.iter()) { *w -= lr * *g; }
                Ok(())
            }
            Op::AdamW(args) => {
                adamw(args);
                Ok(())
            }

            Op::SuperLinearFwd { trace, weights, biases, out, cache, d_model, memory_length, out_per } => {
                super_linear_fwd(trace, weights, biases, out, cache.as_deref_mut(), *d_model, *memory_length, *out_per);
                Ok(())
            }
            Op::SuperLinearBwdDw { d_out, trace, d_weights, d_model, memory_length, out_per } => {
                super_linear_bwd_dw(d_out, trace, d_weights, *d_model, *memory_length, *out_per);
                Ok(())
            }
            Op::SuperLinearBwdDx { d_out, weights, d_trace, d_model, memory_length, out_per } => {
                super_linear_bwd_dx(d_out, weights, d_trace, *d_model, *memory_length, *out_per);
                Ok(())
            }

            Op::SyncUpdateFwd { h, pairs_left, pairs_right, decay, sync_state, sync_out, n_pairs } => {
                sync_update_fwd(h, pairs_left, pairs_right, decay, sync_state, sync_out, *n_pairs);
                Ok(())
            }
            Op::SyncBackwardScatter(args) => {
                sync_backward_scatter(args);
                Ok(())
            }
            Op::TraceRotateInplace { trace, new_val, d_model, memory_length } => {
                trace_rotate_inplace(trace, new_val, *d_model, *memory_length);
                Ok(())
            }

            Op::SynapseForward { weight, bias, x, out, out_dim, in_dim } => {
                synapse_forward(weight, bias, x, out, *out_dim, *in_dim);
                Ok(())
            }
            Op::LayerNormInplace { x, n_rows, n_cols } => {
                layer_norm_inplace(x, *n_rows, *n_cols);
                Ok(())
            }
            Op::GatherRows { x, idx, out, e, d } => {
                let d = *d;
                for k in 0..*e {
                    let t = idx[k] as usize;
                    out[k * d..(k + 1) * d].copy_from_slice(&x[t * d..(t + 1) * d]);
                }
                Ok(())
            }
            Op::ScatterAddRows { src, idx, out, e, d } => {
                let d = *d;
                for k in 0..*e {
                    let t = idx[k] as usize;
                    for i in 0..d {
                        out[t * d + i] += src[k * d + i];
                    }
                }
                Ok(())
            }
            Op::BmvMm { x, w, out, e, m, k } => {
                let (m, k) = (*m, *k);
                for b in 0..*e {
                    let xb = &x[b * k..(b + 1) * k];
                    for i in 0..m {
                        let wr = &w[(b * m + i) * k..(b * m + i + 1) * k];
                        out[b * m + i] = xb.iter().zip(wr).map(|(a, c)| a * c).sum();
                    }
                }
                Ok(())
            }
            Op::BmvMmBackward { x, w, g, dx, dw, e, m, k } => {
                let (m, k) = (*m, *k);
                for b in 0..*e {
                    for i in 0..m {
                        let gi = g[b * m + i];
                        let wrow = (b * m + i) * k;
                        for j in 0..k {
                            dx[b * k + j] += gi * w[wrow + j];
                            dw[wrow + j] += gi * x[b * k + j];
                        }
                    }
                }
                Ok(())
            }
            Op::Bmm { a, b, out, e, n, k, m, trans_a, trans_b } => {
                let (e, n, k, m, ta, tb) = (*e, *n, *k, *m, *trans_a, *trans_b);
                for p in 0..e {
                    let ao = p * n * k;
                    let bo = p * k * m;
                    let oo = p * n * m;
                    for i in 0..n {
                        for j in 0..m {
                            let mut acc = 0.0f32;
                            for t in 0..k {
                                let av = if ta { a[ao + t * n + i] } else { a[ao + i * k + t] };
                                let bv = if tb { b[bo + j * k + t] } else { b[bo + t * m + j] };
                                acc += av * bv;
                            }
                            out[oo + i * m + j] = acc;
                        }
                    }
                }
                Ok(())
            }
            Op::GroupedLinearFwd { x, w, b, out, n, g, ki, ko } => {
                super_linear_fwd_batched(x, w, b, out, *n, *g, *ki, *ko);
                Ok(())
            }
            Op::GroupedLinearBwd { dy, x, w, dx, dw, db, n, g, ki, ko } => {
                let (n, g, ki, ko) = (*n, *g, *ki, *ko);
                for r in 0..n {
                    for q in 0..g {
                        let xo = (r * g + q) * ki;
                        let go = (r * g + q) * ko;
                        let xr = &x[xo..xo + ki];
                        let gr = &dy[go..go + ko];
                        for o in 0..ko {
                            let gv = gr[o];
                            if gv == 0.0 { continue; }
                            db[q * ko + o] += gv;
                            let wo = (q * ko + o) * ki;
                            let wr = &w[wo..wo + ki];
                            let dwr = &mut dw[wo..wo + ki];
                            let dxr = &mut dx[xo..xo + ki];
                            for t in 0..ki {
                                dxr[t] += gv * wr[t];
                                dwr[t] += gv * xr[t];
                            }
                        }
                    }
                }
                Ok(())
            }
            Op::GroupedGluFwd { x, out, n, g, h } => {
                let (n, g, h) = (*n, *g, *h);
                let sig = |v: f32| if v >= 0.0 { 1.0 / (1.0 + (-v).exp()) } else { let e = v.exp(); e / (1.0 + e) };
                for r in 0..n {
                    for q in 0..g {
                        let base = (r * g + q) * 2 * h;
                        let ob = (r * g + q) * h;
                        for j in 0..h {
                            let v = x[base + j];
                            let s = sig(x[base + h + j]);
                            out[ob + j] = v * s;
                        }
                    }
                }
                Ok(())
            }
            Op::GroupedGluBwd { x, dy, dx, n, g, h } => {
                let (n, g, h) = (*n, *g, *h);
                let sig = |v: f32| if v >= 0.0 { 1.0 / (1.0 + (-v).exp()) } else { let e = v.exp(); e / (1.0 + e) };
                for r in 0..n {
                    for q in 0..g {
                        let base = (r * g + q) * 2 * h;
                        let go = (r * g + q) * h;
                        for j in 0..h {
                            let gv = dy[go + j];
                            let s = sig(x[base + h + j]);
                            dx[base + j] += gv * s;
                            dx[base + h + j] += gv * x[base + j] * s * (1.0 - s);
                        }
                    }
                }
                Ok(())
            }
            Op::GatherRowsResident { .. }
            | Op::ScatterAddRowsResident { .. }
            | Op::BmvMmResident { .. }
            | Op::BmvMmBackwardResident { .. } => Err(BackendError::Unsupported {
                op: op_name_static(op),
                backend: "cpu",
            }),
        }
    }
}

fn op_name_static(op: &Op) -> &'static str {
    op.name()
}

/// CPU backend's device-resident "Buffer" is just host memory — a
/// `HostBuffer` (a `Vec<f32>` newtype). Explicit impl is kept simple:
/// zero-allocate and hand back. Not strictly required (the default
/// `HostBuffer` is what every non-GPU backend uses) but making it
/// explicit documents intent at the module level.
impl BufferBackend for CpuBackend {
    type Buffer = HostBuffer;

    fn alloc_buffer(&self, n: usize) -> Result<HostBuffer, BackendError> {
        Ok(HostBuffer::new(n))
    }
}

/// CPU has nothing resembling a device arena or an async submit queue,
/// so both lifecycle hooks are genuine no-ops here. They exist to let
/// generic call sites write `ctx.arena_reset()` / `ctx.flush()` without
/// peeking at the concrete backend.
impl ComputeCtx<CpuBackend> {
    /// No-op on CPU — no arena to reset.
    pub fn arena_reset(&self) {}

    /// No-op on CPU — dispatch is synchronous, nothing to flush.
    pub fn flush(&self) {}
}

// ─── Free-function implementations ───────────────────────────

/// Private transpose selector for the shared matmul kernel. The public
/// `Op` splits NN/NT/TN into distinct variants; we collapse them here
/// so the inner loop stays one implementation instead of three copies.
#[derive(Clone, Copy)]
enum MatmulKind { NN, NT, TN }

#[inline]
fn apply_bias(out: &mut [f32], bias: Option<&[f32]>, m: usize, n: usize) {
    if let Some(bias) = bias {
        // Broadcast bias across rows: out[r, c] += bias[c]
        for r in 0..m {
            let row = &mut out[r * n..(r + 1) * n];
            for c in 0..n { row[c] += bias[c]; }
        }
    }
}

fn matmul(a: &[f32], b: &[f32], out: &mut [f32], m: usize, k: usize, n: usize, kind: MatmulKind) {
    if m == 0 || n == 0 { return; }
    if k == 0 { out[..m * n].fill(0.0); return; }
    // Fast zero-pack SIMD paths for rank-1 / vector shapes (m == 1 or k == 1):
    // matrixmultiply::sgemm packs the full B matrix into L1 tiles even for m == 1,
    // which dominates single-step CTM/CMM forward & backward. These contiguous loops
    // auto-vectorize directly to AVX2/AVX-512 FMA with zero packing overhead.
    match kind {
        MatmulKind::NN if m == 1 => {
            let dst = &mut out[..n];
            dst.fill(0.0);
            for l in 0..k {
                let al = a[l];
                if al == 0.0 { continue; }
                let brow = &b[l * n..(l + 1) * n];
                for j in 0..n {
                    dst[j] += al * brow[j];
                }
            }
            return;
        }
        MatmulKind::NT if m == 1 => {
            let av = &a[..k];
            for j in 0..n {
                let brow = &b[j * k..(j + 1) * k];
                let mut acc = 0.0f32;
                for l in 0..k {
                    acc += av[l] * brow[l];
                }
                out[j] = acc;
            }
            return;
        }
        MatmulKind::TN if k == 1 => {
            let bv = &b[..n];
            for i in 0..m {
                let ai = a[i];
                let dst = &mut out[i * n..(i + 1) * n];
                for j in 0..n {
                    dst[j] = ai * bv[j];
                }
            }
            return;
        }
        _ => {}
    }
    // Cache-blocked SGEMM (matrixmultiply), split over rayon. The previous
    // scalar triple loop read B (NN/TN) with stride n and dominated batched
    // CTM training time (~70% of a step).
    let (rsa, csa) = match kind {
        MatmulKind::NN | MatmulKind::NT => (k as isize, 1isize),
        MatmulKind::TN => (1isize, m as isize),
    };
    let (rsb, csb) = match kind {
        MatmulKind::NN | MatmulKind::TN => (n as isize, 1isize),
        MatmulKind::NT => (1isize, k as isize),
    };
    #[cfg(not(target_arch = "wasm32"))]
    let threads = if rayon::current_thread_index().is_some() { 1 } else { rayon::current_num_threads().max(1) };
    #[cfg(target_arch = "wasm32")]
    let threads = 1usize;
    sgemm_par(m, k, n, a, rsa, csa, b, rsb, csb, out, false, threads);
}

/// Raw output pointer shared across rayon tasks that write DISJOINT blocks.
#[derive(Clone, Copy)]
struct SyncPtr(*mut f32);
unsafe impl Send for SyncPtr {}
unsafe impl Sync for SyncPtr {}

/// C[m×n] = A·B (+ C if `acc`) with arbitrary A/B strides, C dense row-major.
/// Splits over rows when there are many, else over column blocks (so B is
/// packed once per block rather than once per tiny row chunk).
#[allow(clippy::too_many_arguments)]
fn sgemm_par(m: usize, k: usize, n: usize, a: &[f32], rsa: isize, csa: isize,
             b: &[f32], rsb: isize, csb: isize, c: &mut [f32], acc: bool, threads: usize) {
    if m == 0 || n == 0 { return; }
    if k == 0 { if !acc { c[..m * n].fill(0.0); } return; }
    let beta = if acc { 1.0 } else { 0.0 };
    let cp = SyncPtr(c.as_mut_ptr());
    let call = |r0: usize, mm: usize, c0: usize, nn: usize| {
        let cp = cp;
        // SAFETY: (r0..r0+mm, c0..c0+nn) is in bounds and disjoint per task.
        unsafe {
            matrixmultiply::sgemm(mm, k, nn, 1.0,
                a.as_ptr().offset(r0 as isize * rsa), rsa, csa,
                b.as_ptr().offset(c0 as isize * csb), rsb, csb,
                beta, cp.0.add(r0 * n + c0), n as isize, 1);
        }
    };
    if threads <= 1 || m * k * n < (1 << 17) {
        call(0, m, 0, n);
    } else if m >= 32 * threads {
        let rp = m.div_ceil(threads * 2);
        (0..m.div_ceil(rp)).into_par_iter().for_each(|i| { let r0 = i * rp; call(r0, rp.min(m - r0), 0, n); });
    } else {
        let cpb = n.div_ceil(threads).div_ceil(16).max(1) * 16;
        (0..n.div_ceil(cpb)).into_par_iter().for_each(|j| { let c0 = j * cpb; call(0, m, c0, cpb.min(n - c0)); });
    }
}

/// Rayon scheduling adds ~1-3μs of overhead per `par_iter`. For shapes
/// where the whole compute takes <1μs (tiny matvecs inside a tick loop:
/// d_model=8, d_route=32 etc.) that overhead dwarfs the work. Anything
/// below this total-element threshold stays on the serial path.
const PAR_THRESHOLD: usize = 4096;

fn matvec(x: &[f32], weight: &[f32], bias: &[f32], out: &mut [f32], _out_dim: usize, in_dim: usize) {
    // out_dim is implicit in `out.len()` and `bias.len()`; parameter
    // kept for symmetry with GPU backends whose FFI wants it explicit.
    let n_rows = out.len();
    if n_rows * in_dim < PAR_THRESHOLD {
        for i in 0..n_rows {
            let row = &weight[i * in_dim..(i + 1) * in_dim];
            let mut acc = bias[i];
            for j in 0..in_dim { acc += row[j] * x[j]; }
            out[i] = acc;
        }
    } else {
        out.par_iter_mut().enumerate().for_each(|(i, y)| {
            let row = &weight[i * in_dim..(i + 1) * in_dim];
            let mut acc = bias[i];
            for j in 0..in_dim { acc += row[j] * x[j]; }
            *y = acc;
        });
    }
}

fn matvec_t(d_out: &[f32], weight: &[f32], d_input: &mut [f32], out_dim: usize, in_dim: usize) {
    // d_input[j] = sum_i weight[i, j] * d_out[i]
    if out_dim * in_dim < PAR_THRESHOLD {
        for j in 0..in_dim {
            let mut acc = 0.0f32;
            for i in 0..out_dim { acc += weight[i * in_dim + j] * d_out[i]; }
            d_input[j] = acc;
        }
    } else {
        d_input.par_iter_mut().enumerate().for_each(|(j, dx)| {
            let mut acc = 0.0f32;
            for i in 0..out_dim { acc += weight[i * in_dim + j] * d_out[i]; }
            *dx = acc;
        });
    }
}

fn outer_product_acc(a: &[f32], b: &[f32], accum: &mut [f32], m: usize, n: usize) {
    // accum[i, j] += a[i] * b[j]
    if m * n < PAR_THRESHOLD {
        for i in 0..m {
            let ai = a[i];
            let row = &mut accum[i * n..(i + 1) * n];
            for j in 0..n { row[j] += ai * b[j]; }
        }
    } else {
        accum.par_chunks_mut(n).enumerate().for_each(|(i, row)| {
            let ai = a[i];
            for j in 0..n { row[j] += ai * b[j]; }
        });
    }
    let _ = m;
}

fn layer_norm_fwd(
    x: &[f32], gamma: &[f32], beta: &[f32], out: &mut [f32],
    mut cache: Option<&mut [f32]>, n_rows: usize, n_cols: usize,
) {
    // `cache` mirrors the `SuperLinearFwd` pattern: when `Some`, we
    // persist mean/rstd for a subsequent backward; when `None`, we
    // still compute them (they feed the output) but drop them.
    for r in 0..n_rows {
        let row = &x[r * n_cols..(r + 1) * n_cols];
        let mean: f32 = row.iter().sum::<f32>() / n_cols as f32;
        let var: f32 = row.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / n_cols as f32;
        let rstd = 1.0 / (var + 1e-5).sqrt();
        if let Some(ref mut c) = cache {
            c[r * 2] = mean;
            c[r * 2 + 1] = rstd;
        }
        let out_row = &mut out[r * n_cols..(r + 1) * n_cols];
        for c in 0..n_cols {
            out_row[c] = (row[c] - mean) * rstd * gamma[c] + beta[c];
        }
    }
}

pub(crate) fn layer_norm_bwd(
    d_out: &[f32], x: &[f32], gamma: &[f32], cache: &[f32],
    d_x: &mut [f32], d_gamma: &mut [f32], d_beta: &mut [f32],
    n_rows: usize, n_cols: usize,
) {
    // d_gamma / d_beta ACCUMULATE (see `Op::LayerNormBwd`); d_x is
    // overwritten.
    for r in 0..n_rows {
        let mean = cache[r * 2];
        let rstd = cache[r * 2 + 1];
        let row = &x[r * n_cols..(r + 1) * n_cols];
        let d_row_in = &d_out[r * n_cols..(r + 1) * n_cols];
        let d_row_out = &mut d_x[r * n_cols..(r + 1) * n_cols];
        // Accumulate d_gamma, d_beta
        for c in 0..n_cols {
            let x_hat = (row[c] - mean) * rstd;
            d_gamma[c] += d_row_in[c] * x_hat;
            d_beta[c] += d_row_in[c];
        }
        // With g[c] = gamma[c] * d_out[c] (gradient w.r.t. x_hat):
        //   d_x[c] = rstd * (g[c] - mean(g) - x_hat[c] * mean(g * x_hat))
        // gamma multiplies d_out BEFORE the centering terms; it must not
        // also scale the whole bracket (that only coincides at gamma = 1).
        let n = n_cols as f32;
        let sum_d: f32 = (0..n_cols).map(|c| d_row_in[c] * gamma[c]).sum();
        let sum_dx: f32 = (0..n_cols).map(|c| {
            let x_hat = (row[c] - mean) * rstd;
            d_row_in[c] * gamma[c] * x_hat
        }).sum();
        for c in 0..n_cols {
            let x_hat = (row[c] - mean) * rstd;
            d_row_out[c] = rstd * (gamma[c] * d_row_in[c] - (sum_d + x_hat * sum_dx) / n);
        }
    }
}

fn ln_silu_fwd(
    x: &[f32], gamma: &[f32], beta: &[f32], out: &mut [f32],
    cache: Option<&mut [f32]>, n_rows: usize, n_cols: usize,
) {
    // Compose: out = silu(layer_norm(x) * gamma + beta)
    layer_norm_fwd(x, gamma, beta, out, cache, n_rows, n_cols);
    for v in out.iter_mut() {
        let s = sigmoid(*v);
        *v *= s;
    }
}

fn silu_fwd(x: &[f32], out: &mut [f32]) {
    for (o, &v) in out.iter_mut().zip(x.iter()) { *o = v * sigmoid(v); }
}

fn silu_fwd_inplace(x: &mut [f32]) {
    for v in x.iter_mut() {
        let s = sigmoid(*v);
        *v *= s;
    }
}

fn silu_bwd(d_out: &[f32], x: &[f32], d_x: &mut [f32]) {
    for ((dx, &v), &d) in d_x.iter_mut().zip(x.iter()).zip(d_out.iter()) {
        let s = sigmoid(v);
        *dx = d * (s + v * s * (1.0 - s));
    }
}

fn glu_fwd(x: &[f32], out: &mut [f32]) {
    let half = x.len() / 2;
    for i in 0..half { out[i] = x[i] * sigmoid(x[half + i]); }
}

fn glu_bwd(d_out: &[f32], x: &[f32], d_x: &mut [f32]) {
    let half = x.len() / 2;
    for i in 0..half {
        let v = x[i];
        let g = x[half + i];
        let s = sigmoid(g);
        d_x[i] = d_out[i] * s;
        d_x[half + i] = d_out[i] * v * s * (1.0 - s);
    }
}

fn per_neuron_glu_bwd(d_out: &[f32], x: &[f32], d_x: &mut [f32], n_neurons: usize, feat_per_neuron: usize) {
    // Each neuron's slice is [feat_per_neuron] value + [feat_per_neuron] gate.
    // Neurons are independent: parallel over neurons for large inputs.
    let block = feat_per_neuron * 2;
    if block == 0 { return; }
    let neuron = |(n, dx): (usize, &mut [f32])| {
        let xs = &x[n * block..(n + 1) * block];
        let ds = &d_out[n * feat_per_neuron..(n + 1) * feat_per_neuron];
        for i in 0..feat_per_neuron {
            let v = xs[i];
            let g = xs[feat_per_neuron + i];
            let s = sigmoid(g);
            dx[i] = ds[i] * s;
            dx[feat_per_neuron + i] = ds[i] * v * s * (1.0 - s);
        }
    };
    let dxs = &mut d_x[..n_neurons * block];
    if n_neurons * feat_per_neuron < 1 << 14 {
        dxs.chunks_mut(block).enumerate().for_each(neuron);
    } else {
        dxs.par_chunks_mut(block).enumerate().for_each(neuron);
    }
}

fn adamw(args: &mut AdamWArgs<'_>) {
    let AdamWArgs {
        w, g, m, v,
        lr, beta1, beta2, eps, weight_decay, bc1_inv, bc2_inv,
    } = args;
    modgrad_traits::optim::adamw_update(w, g, m, v,
        *lr, *beta1, *beta2, *eps, *weight_decay, *bc1_inv, *bc2_inv, 1.0);
}

fn super_linear_fwd(
    trace: &[f32], weights: &[f32], biases: &[f32],
    out: &mut [f32], mut cache: Option<&mut [f32]>,
    d_model: usize, memory_length: usize, out_per: usize,
) {
    // Per-neuron matvec: for each of d_model neurons, weight of shape
    // [out_per × memory_length] applied to the neuron's trace slice.
    // When `cache` is Some, the pre-activation output is mirrored there
    // for a subsequent backward pass.
    for n in 0..d_model {
        let t = &trace[n * memory_length..(n + 1) * memory_length];
        let w_off = n * out_per * memory_length;
        let b_off = n * out_per;
        let o_off = n * out_per;
        for i in 0..out_per {
            let row = &weights[w_off + i * memory_length..w_off + (i + 1) * memory_length];
            let mut acc = biases[b_off + i];
            for k in 0..memory_length { acc += row[k] * t[k]; }
            out[o_off + i] = acc;
            if let Some(ref mut c) = cache {
                c[o_off + i] = acc;
            }
        }
    }
}

fn super_linear_bwd_dw(
    d_out: &[f32], trace: &[f32], d_weights: &mut [f32],
    d_model: usize, memory_length: usize, out_per: usize,
) {
    for n in 0..d_model {
        let t = &trace[n * memory_length..(n + 1) * memory_length];
        let w_off = n * out_per * memory_length;
        let o_off = n * out_per;
        for i in 0..out_per {
            let d = d_out[o_off + i];
            for k in 0..memory_length {
                d_weights[w_off + i * memory_length + k] += d * t[k];
            }
        }
    }
}

fn super_linear_bwd_dx(
    d_out: &[f32], weights: &[f32], d_trace: &mut [f32],
    d_model: usize, memory_length: usize, out_per: usize,
) {
    for n in 0..d_model {
        let w_off = n * out_per * memory_length;
        let o_off = n * out_per;
        let t_off = n * memory_length;
        for k in 0..memory_length {
            let mut acc = 0.0f32;
            for i in 0..out_per {
                acc += weights[w_off + i * memory_length + k] * d_out[o_off + i];
            }
            d_trace[t_off + k] = acc;
        }
    }
}

// ─── Batched per-neuron linear (NLM) ───────────────────────────
//
// `x`/`trace` is `[batch × n × in_per]`, `out`/`d_out` is `[batch × n × out_per]`,
// weights are `[n × out_per × in_per]` (shared across the batch). The
// per-example kernels above re-read every neuron's weights once per example;
// these loop the batch INSIDE each neuron so a neuron's weight block is loaded
// once and stays in cache, and run neurons in parallel. Every output element
// accumulates in exactly the same order as the per-example loop, so results
// are bit-identical to it (tested below).

/// Below this many multiply-adds, stay serial (rayon overhead dominates).
const SUPER_LINEAR_PAR_MIN: usize = 1 << 15;

pub(crate) fn super_linear_fwd_batched(
    x: &[f32], weights: &[f32], biases: &[f32], out: &mut [f32],
    batch: usize, n: usize, in_per: usize, out_per: usize,
) {
    let (in_sz, out_sz) = (n * in_per, n * out_per);
    let op = SyncPtr(out.as_mut_ptr());
    // LANES examples at a time: their traces are transposed into a
    // [in_per × LANES] tile so the inner update is a contiguous LANES-wide
    // vector op. Each example's dot product still sums k in ascending order
    // (lanes are independent), so the result stays bit-identical.
    const LANES: usize = 8;
    let neuron = |j: usize| {
        let op = op;
        let w = &weights[j * out_per * in_per..(j + 1) * out_per * in_per];
        let bias = &biases[j * out_per..(j + 1) * out_per];
        let mut tile = vec![0.0f32; in_per * LANES];
        let mut b0 = 0;
        while b0 + LANES <= batch {
            for l in 0..LANES {
                let t = &x[(b0 + l) * in_sz + j * in_per..(b0 + l) * in_sz + (j + 1) * in_per];
                for k in 0..in_per { tile[k * LANES + l] = t[k]; }
            }
            for i in 0..out_per {
                let row = &w[i * in_per..(i + 1) * in_per];
                let mut acc = [bias[i]; LANES];
                for k in 0..in_per {
                    let rk = row[k];
                    let tk = &tile[k * LANES..(k + 1) * LANES];
                    for l in 0..LANES { acc[l] += rk * tk[l]; }
                }
                for l in 0..LANES {
                    // SAFETY: element (b, j, i) is written by neuron j only.
                    unsafe { *op.0.add((b0 + l) * out_sz + j * out_per + i) = acc[l]; }
                }
            }
            b0 += LANES;
        }
        for b in b0..batch {
            let t = &x[b * in_sz + j * in_per..b * in_sz + (j + 1) * in_per];
            for i in 0..out_per {
                let row = &w[i * in_per..(i + 1) * in_per];
                let mut acc = bias[i];
                for k in 0..in_per { acc += row[k] * t[k]; }
                // SAFETY: as above.
                unsafe { *op.0.add(b * out_sz + j * out_per + i) = acc; }
            }
        }
    };
    if batch * n * in_per * out_per < SUPER_LINEAR_PAR_MIN {
        (0..n).for_each(neuron);
    } else {
        (0..n).into_par_iter().for_each(neuron);
    }
}

/// `d_weights += Σ_b d_out[b] ⊗ trace[b]` per neuron (accumulates).
pub(crate) fn super_linear_bwd_dw_batched(
    d_out: &[f32], trace: &[f32], d_weights: &mut [f32],
    batch: usize, n: usize, in_per: usize, out_per: usize,
) {
    let (in_sz, out_sz) = (n * in_per, n * out_per);
    let neuron = |(j, dw): (usize, &mut [f32])| {
        for b in 0..batch {
            let t = &trace[b * in_sz + j * in_per..b * in_sz + (j + 1) * in_per];
            let d = &d_out[b * out_sz + j * out_per..b * out_sz + (j + 1) * out_per];
            for i in 0..out_per {
                let di = d[i];
                let row = &mut dw[i * in_per..(i + 1) * in_per];
                for k in 0..in_per { row[k] += di * t[k]; }
            }
        }
    };
    let chunks = &mut d_weights[..n * out_per * in_per];
    if batch * n * in_per * out_per < SUPER_LINEAR_PAR_MIN {
        chunks.chunks_mut(out_per * in_per).enumerate().for_each(neuron);
    } else {
        chunks.par_chunks_mut(out_per * in_per).enumerate().for_each(neuron);
    }
}

/// `d_trace[b] = W^T · d_out[b]` per neuron (overwrites).
pub(crate) fn super_linear_bwd_dx_batched(
    d_out: &[f32], weights: &[f32], d_trace: &mut [f32],
    batch: usize, n: usize, in_per: usize, out_per: usize,
) {
    let (in_sz, out_sz) = (n * in_per, n * out_per);
    let tp = SyncPtr(d_trace.as_mut_ptr());
    let neuron = |j: usize| {
        let tp = tp;
        let w = &weights[j * out_per * in_per..(j + 1) * out_per * in_per];
        let mut acc = vec![0.0f32; in_per];
        for b in 0..batch {
            let d = &d_out[b * out_sz + j * out_per..b * out_sz + (j + 1) * out_per];
            acc.iter_mut().for_each(|a| *a = 0.0);
            // Row-major over W (contiguous); per element k the sum still
            // runs over i in ascending order, as in the per-example kernel.
            for i in 0..out_per {
                let di = d[i];
                let row = &w[i * in_per..(i + 1) * in_per];
                for k in 0..in_per { acc[k] += row[k] * di; }
            }
            // SAFETY: elements (b, j, ..) are written by neuron j only.
            unsafe {
                std::ptr::copy_nonoverlapping(acc.as_ptr(), tp.0.add(b * in_sz + j * in_per), in_per);
            }
        }
    };
    if batch * n * in_per * out_per < SUPER_LINEAR_PAR_MIN {
        (0..n).for_each(neuron);
    } else {
        (0..n).into_par_iter().for_each(neuron);
    }
}

fn sync_update_fwd(
    h: &[f32], pairs_left: &[u32], pairs_right: &[u32], decay: &[f32],
    sync_state: &mut [f32], sync_out: &mut [f32], n_pairs: usize,
) {
    // sync[p] = decay[p] * state[p] + h[left[p]] * h[right[p]]
    for p in 0..n_pairs {
        let l = pairs_left[p] as usize;
        let r = pairs_right[p] as usize;
        sync_state[p] = decay[p] * sync_state[p] + h[l] * h[r];
        sync_out[p] = sync_state[p];
    }
}

fn sync_backward_scatter(args: &mut SyncBackwardScatterArgs<'_>) {
    let SyncBackwardScatterArgs {
        d_sync, pairs_left, pairs_right,
        activated, beta, d_act, n_pairs, d_model,
    } = args;
    let (n_pairs, d_model) = (*n_pairs, *d_model);
    for p in 0..n_pairs {
        let l = pairs_left[p] as usize;
        let r = pairs_right[p] as usize;
        if l < d_model && r < d_model {
            let inv_sqrt_beta = 1.0 / beta[p].sqrt().max(1e-8);
            d_act[l] += d_sync[p] * activated[r] * inv_sqrt_beta;
            d_act[r] += d_sync[p] * activated[l] * inv_sqrt_beta;
        }
    }
}

/// Fused synapse forward — CPU composition.
///
/// Pipeline: matvec (2*out_dim) → GLU (halves to out_dim) → SiLU inplace →
/// LayerNorm inplace (single row, n_cols = out_dim). Matches the KFD
/// `synapse_forward` kernel chain in `stream.rs`. Scratch is allocated
/// locally (one f32 Vec of size 2*out_dim) and dropped on return — not
/// exposed through the Op boundary by design.
fn synapse_forward(
    weight: &[f32], bias: &[f32], x: &[f32], out: &mut [f32],
    out_dim: usize, in_dim: usize,
) {
    let matvec_out = out_dim * 2;
    let mut scratch = vec![0.0f32; matvec_out];
    // matvec: weight is [2*out_dim × in_dim], bias is [2*out_dim].
    matvec(x, weight, bias, &mut scratch, matvec_out, in_dim);
    // GLU halves: out[i] = scratch[i] * sigmoid(scratch[out_dim + i])
    glu_fwd(&scratch, out);
    // SiLU inplace on the halved buffer.
    silu_fwd_inplace(out);
    // LayerNorm inplace, single row, n_cols = out_dim.
    layer_norm_inplace(out, 1, out_dim);
}

/// Row-wise in-place LayerNorm with no affine.
///
/// For each of `n_rows` rows of length `n_cols`, subtracts the row mean
/// then divides by √(var + 1e-5). No gamma/beta — the affine step is
/// handled by upstream ops (e.g. the synapse pipeline's preceding
/// matvec+GLU already realised the scaling). Matches the KFD
/// `layer_norm_fwd` kernel which the `try_layer_norm_inplace` entry
/// point dispatches.
fn layer_norm_inplace(x: &mut [f32], n_rows: usize, n_cols: usize) {
    debug_assert_eq!(
        n_rows * n_cols, x.len(),
        "layer_norm_inplace: n_rows * n_cols must equal x.len()",
    );
    for r in 0..n_rows {
        let row = &mut x[r * n_cols..(r + 1) * n_cols];
        let mean: f32 = row.iter().sum::<f32>() / n_cols as f32;
        let var: f32 = row.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / n_cols as f32;
        let rstd = 1.0 / (var + 1e-5).sqrt();
        for v in row.iter_mut() { *v = (*v - mean) * rstd; }
    }
}

fn trace_rotate_inplace(trace: &mut [f32], new_val: &[f32], d_model: usize, memory_length: usize) {
    // Shift each neuron's trace history by one slot; write new_val into slot 0.
    for n in 0..d_model {
        let base = n * memory_length;
        for k in (1..memory_length).rev() { trace[base + k] = trace[base + k - 1]; }
        trace[base] = new_val[n];
    }
}

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    if x > 12.0 { 1.0 } else if x < -12.0 { 0.0 } else { 1.0 / (1.0 + (-x).exp()) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{BackendRegistry, Op};

    /// Batched per-neuron linear kernels are bit-identical to running the
    /// per-example kernels over the batch, for sizes on both sides of the
    /// parallel threshold.
    #[test]
    fn super_linear_batched_bit_identical_to_per_example() {
        let mut seed = 0x9E37_79B9u32;
        let mut r = || { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); (seed >> 8) as f32 / (1 << 24) as f32 - 0.5 };
        for &(batch, n, ip, op) in &[(3usize, 5usize, 7usize, 4usize), (16, 64, 16, 32), (33, 40, 9, 6)] {
            let x: Vec<f32> = (0..batch * n * ip).map(|_| r()).collect();
            let w: Vec<f32> = (0..n * op * ip).map(|_| r()).collect();
            let bias: Vec<f32> = (0..n * op).map(|_| r()).collect();
            let d: Vec<f32> = (0..batch * n * op).map(|_| r()).collect();
            let (isz, osz) = (n * ip, n * op);

            let mut out_ref = vec![0.0f32; batch * osz];
            let mut dw_ref: Vec<f32> = (0..n * op * ip).map(|_| r()).collect();
            let mut dx_ref = vec![0.0f32; batch * isz];
            let mut dw_new = dw_ref.clone();
            for b in 0..batch {
                super_linear_fwd(&x[b * isz..(b + 1) * isz], &w, &bias, &mut out_ref[b * osz..(b + 1) * osz], None, n, ip, op);
                super_linear_bwd_dw(&d[b * osz..(b + 1) * osz], &x[b * isz..(b + 1) * isz], &mut dw_ref, n, ip, op);
                super_linear_bwd_dx(&d[b * osz..(b + 1) * osz], &w, &mut dx_ref[b * isz..(b + 1) * isz], n, ip, op);
            }
            let mut out_new = vec![0.0f32; batch * osz];
            let mut dx_new = vec![7.0f32; batch * isz]; // overwritten
            super_linear_fwd_batched(&x, &w, &bias, &mut out_new, batch, n, ip, op);
            super_linear_bwd_dw_batched(&d, &x, &mut dw_new, batch, n, ip, op);
            super_linear_bwd_dx_batched(&d, &w, &mut dx_new, batch, n, ip, op);
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&out_new), bits(&out_ref), "fwd {batch}x{n}x{ip}x{op}");
            assert_eq!(bits(&dw_new), bits(&dw_ref), "dw {batch}x{n}x{ip}x{op}");
            assert_eq!(bits(&dx_new), bits(&dx_ref), "dx {batch}x{n}x{ip}x{op}");
        }
    }

    #[test]
    fn matmul_nn_2x2() {
        let be = CpuBackend::new();
        let a = [1.0, 2.0, 3.0, 4.0];         // [[1,2],[3,4]]
        let b = [5.0, 6.0, 7.0, 8.0];         // [[5,6],[7,8]]
        let mut out = [0.0f32; 4];
        let mut op = Op::MatmulNN {
            a: &a, b: &b, out: &mut out, bias: None,
            m: 2, k: 2, n: 2,
        };
        be.dispatch(&mut op).unwrap();
        // Expected: [[19,22],[43,50]]
        assert_eq!(out, [19.0, 22.0, 43.0, 50.0]);
    }

    #[test]
    fn matvec_identity_plus_bias() {
        let be = CpuBackend::new();
        let x = [1.0, 2.0, 3.0];
        let weight = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]; // I
        let bias = [10.0, 20.0, 30.0];
        let mut out = [0.0f32; 3];
        let mut op = Op::Matvec {
            x: &x, weight: &weight, bias: &bias, out: &mut out,
            out_dim: 3, in_dim: 3, quant: QuantKind::F32,
        };
        be.dispatch(&mut op).unwrap();
        assert_eq!(out, [11.0, 22.0, 33.0]);
    }

    #[test]
    fn silu_matches_formula() {
        let be = CpuBackend::new();
        let x = [0.0f32, 1.0, -1.0];
        let mut out = [0.0f32; 3];
        let mut op = Op::SiluFwd { x: &x, out: &mut out };
        be.dispatch(&mut op).unwrap();
        assert!((out[0] - 0.0).abs() < 1e-6);
        assert!((out[1] - 1.0 * sigmoid(1.0)).abs() < 1e-6);
        assert!((out[2] - (-1.0) * sigmoid(-1.0)).abs() < 1e-6);
    }

    #[test]
    fn adamw_step_moves_toward_zero_grad() {
        let be = CpuBackend::new();
        let mut w = [1.0f32, 2.0, 3.0];
        let g = [0.5f32, 0.5, 0.5];
        let mut m = [0.0f32; 3];
        let mut v = [0.0f32; 3];
        let mut op = Op::AdamW(crate::backend::AdamWArgs {
            w: &mut w, g: &g, m: &mut m, v: &mut v,
            lr: 0.1, beta1: 0.9, beta2: 0.999, eps: 1e-8,
            weight_decay: 0.0,
            bc1_inv: 1.0 / (1.0 - 0.9_f32.powi(1)),
            bc2_inv: 1.0 / (1.0 - 0.999_f32.powi(1)),
        });
        be.dispatch(&mut op).unwrap();
        // With positive gradients and lr=0.1, weights should decrease by ~lr.
        for wi in &w { assert!(*wi < 3.01); assert!(*wi > 0.0); }
    }

    #[test]
    fn reduce_l2_sq_correct() {
        let be = CpuBackend::new();
        let x = [1.0f32, 2.0, 3.0, 4.0];
        let mut out = [0.0f32; 1];
        let mut op = Op::ReduceL2Sq { x: &x, out: &mut out };
        be.dispatch(&mut op).unwrap();
        assert_eq!(out[0], 30.0); // 1+4+9+16
    }

    #[test]
    fn registry_picks_cpu_when_its_the_only_backend() {
        let mut reg = BackendRegistry::new();
        reg.register(Box::new(CpuBackend::new()));
        let x = [1.0f32, 1.0, 1.0, 1.0];
        let mut out = [0.0f32; 1];
        let mut op = Op::ReduceL2Sq { x: &x, out: &mut out };
        let chose = reg.dispatch(&mut op).unwrap();
        assert_eq!(chose, "cpu");
        assert_eq!(out[0], 4.0);
    }

    #[test]
    fn cpu_declines_q4k() {
        let be = CpuBackend::new();
        let x = [0.0f32; 4];
        // Previously built an empty slice from a mis-aligned `[u8; 0]`
        // via `from_raw_parts` — that's UB (pointer not f32-aligned)
        // and aborted in debug under Rust 2024. Use a real, aligned,
        // zero-length slice of f32.
        let weight: &[f32] = &[];
        let bias = [0.0f32; 4];
        let mut out = [0.0f32; 4];
        let op = Op::Matvec {
            x: &x, weight, bias: &bias, out: &mut out,
            out_dim: 4, in_dim: 4, quant: QuantKind::Q4K,
        };
        assert!(!be.supports(&op));
    }
}
