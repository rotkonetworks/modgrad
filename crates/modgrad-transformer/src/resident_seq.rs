//! Sequence-batched device-resident forward, fused cross-entropy, and
//! input-gradient backward engine for mid-training native episodic memory
//! (`EMEM1`) inside a frozen GPU-resident Llama/Qwen2-family transformer.
//!
//! All transformer math — embeddings, RMSNorm, Q/K/V/O/MLP/lm_head GEMMs
//! (`hipblasSgemm`), RoPE, causal GQA forward/backward, SwiGLU, residual adds,
//! fused vocab-wide cross-entropy loss+grad, and greedy argmax — runs entirely
//! on the resident GPU with **zero per-layer host↔device transfers** and
//! **zero per-step allocations**. The host only sees `[T, d]` hidden states at
//! the compressor tap and reader insertion layers (`mem_layers`), plus `T`
//! scalar row losses (or a single `i32` token ID for greedy decoding).

#![cfg(feature = "rocm")]

use modgrad_compute::backend::ResidencyError;
use modgrad_device::backend::ops::{matmul_resident_nn, matmul_resident_nt};
use modgrad_device::backend::{seq_hip, HipBuffer};

use crate::mem_xattn::{EpisodicMemoryBank, GatedMemXAttnCache, GatedMemXAttnGrads};
use crate::resident::{hip_memcpy_d2d, GptModelResident};

struct GpuBlockCache {
    attn_in: HipBuffer,      // [max_seq, d]
    attn_inv_rms: HipBuffer, // [max_seq]
    q_rope: HipBuffer,       // [max_seq, d]
    k_rope: HipBuffer,       // [max_seq, kv_dim]
    v_proj: HipBuffer,       // [max_seq, kv_dim]
    probs: HipBuffer,        // [n_heads, max_seq, max_seq]
    mlp_in: HipBuffer,       // [max_seq, d]
    mlp_inv_rms: HipBuffer,  // [max_seq]
    gate: HipBuffer,         // [max_seq, mlp_dim]
    up: HipBuffer,           // [max_seq, mlp_dim]
}

/// Cached per-layer state from [`ResidentSeqEngine::forward_with_mem_device`] needed by backward.
/// Heavy activation tensors live inside `ResidentSeqEngine`'s pre-allocated GPU buffers.
pub struct SeqForwardCache {
    seq_len: usize,
    reader_idx: Vec<Option<usize>>,
    reader_caches: Vec<Option<GatedMemXAttnCache>>,
}

/// 100% GPU-resident sequence forward + fused CE + backward engine.
pub struct ResidentSeqEngine {
    max_seq: usize,
    model_dim: usize,
    kv_dim: usize,
    mlp_dim: usize,
    vocab: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    norm_eps: f32,
    q_scale: f32,
    // Pre-uploaded RoPE tables [max_seq, half_dim].
    d_rope_cos: HipBuffer,
    d_rope_sin: HipBuffer,
    // Per-layer pre-allocated GPU activation caches (reused across steps).
    layer_caches: Vec<GpuBlockCache>,
    d_final_in: HipBuffer,      // [max_seq, d]
    d_final_inv_rms: HipBuffer, // [max_seq]
    // Reusable device scratch buffers sized for `max_seq`.
    d_h: HipBuffer,       // [max_seq, d]
    d_h2: HipBuffer,      // [max_seq, d]
    d_normed: HipBuffer,  // [max_seq, d]
    d_inv_rms: HipBuffer, // [max_seq]
    d_q: HipBuffer,       // [max_seq, d]
    d_k: HipBuffer,       // [max_seq, kv_dim]
    d_v: HipBuffer,       // [max_seq, kv_dim]
    d_attn: HipBuffer,    // [max_seq, d]
    d_gate: HipBuffer,    // [max_seq, mlp_dim]
    d_up: HipBuffer,      // [max_seq, mlp_dim]
    d_mlp_act: HipBuffer, // [max_seq, mlp_dim]
    d_out: HipBuffer,     // [max_seq, d]
    d_logits: HipBuffer,  // [max_seq, vocab]
    // Backward scratch buffers.
    d_ds: HipBuffer,    // [n_heads, max_seq, max_seq]
    d_dq: HipBuffer,    // [max_seq, d]
    d_dk: HipBuffer,    // [max_seq, kv_dim]
    d_dv: HipBuffer,    // [max_seq, kv_dim]
    d_dgate: HipBuffer, // [max_seq, mlp_dim]
    d_dup: HipBuffer,   // [max_seq, mlp_dim]
    // Tiny control buffers.
    d_ids: HipBuffer,    // [max_seq] i32
    d_losses: HipBuffer, // [max_seq] f32
    d_argmax: HipBuffer, // [1] i32
}

#[inline]
fn f32_ptr(b: &HipBuffer) -> *mut f32 {
    b.device_ptr() as *mut f32
}

#[inline]
fn f32_cptr(b: &HipBuffer) -> *const f32 {
    b.device_ptr() as *const f32
}

#[inline]
fn i32_slice_as_f32(xs: &[i32]) -> &[f32] {
    unsafe { std::slice::from_raw_parts(xs.as_ptr() as *const f32, xs.len()) }
}

#[inline]
fn i32_slice_as_f32_mut(xs: &mut [i32]) -> &mut [f32] {
    unsafe { std::slice::from_raw_parts_mut(xs.as_mut_ptr() as *mut f32, xs.len()) }
}

impl ResidentSeqEngine {
    pub fn new(model: &GptModelResident, max_seq: usize) -> Result<Self, ResidencyError> {
        assert!(max_seq > 0);
        assert!(!model.blocks.is_empty());
        assert!(
            !model.use_qk_norm(),
            "ResidentSeqEngine currently supports QK-norm-free Llama/Qwen2-style blocks"
        );
        let b0 = &model.blocks[0];
        let model_dim = model.model_dim();
        let kv_dim = b0.attn.kv_dim;
        let mlp_dim = b0.mlp.mlp_dim();
        let vocab = model.vocab_size();
        let n_heads = b0.attn.num_heads;
        let n_kv_heads = b0.attn.num_kv_heads;
        let head_dim = b0.attn.head_dim;
        let q_scale = b0.attn.q_scale();
        let norm_eps = model.norm_eps();
        assert!(head_dim <= 256, "seq_ops causal_gqa kernels require head_dim <= 256");

        // Ensure runtime-loaded HIP module initializes cleanly up front.
        seq_hip::kernels()?;

        let half = model.rope.half_dim();
        let rope_len = max_seq.min(model.rope.max_seq_len());
        let mut cos_host = vec![0.0f32; max_seq * half];
        let mut sin_host = vec![0.0f32; max_seq * half];
        for pos in 0..rope_len {
            let off = pos * half;
            cos_host[off..off + half].copy_from_slice(model.rope.cos_at(pos));
            sin_host[off..off + half].copy_from_slice(model.rope.sin_at(pos));
        }
        let d_rope_cos = HipBuffer::new(max_seq * half * 4)?;
        let d_rope_sin = HipBuffer::new(max_seq * half * 4)?;
        d_rope_cos.copy_from_host(&cos_host)?;
        d_rope_sin.copy_from_host(&sin_host)?;

        let mut layer_caches = Vec::with_capacity(model.blocks.len());
        for _ in 0..model.blocks.len() {
            layer_caches.push(GpuBlockCache {
                attn_in: HipBuffer::new(max_seq * model_dim * 4)?,
                attn_inv_rms: HipBuffer::new(max_seq * 4)?,
                q_rope: HipBuffer::new(max_seq * model_dim * 4)?,
                k_rope: HipBuffer::new(max_seq * kv_dim * 4)?,
                v_proj: HipBuffer::new(max_seq * kv_dim * 4)?,
                probs: HipBuffer::new(n_heads * max_seq * max_seq * 4)?,
                mlp_in: HipBuffer::new(max_seq * model_dim * 4)?,
                mlp_inv_rms: HipBuffer::new(max_seq * 4)?,
                gate: HipBuffer::new(max_seq * mlp_dim * 4)?,
                up: HipBuffer::new(max_seq * mlp_dim * 4)?,
            });
        }

        Ok(Self {
            max_seq,
            model_dim,
            kv_dim,
            mlp_dim,
            vocab,
            n_heads,
            n_kv_heads,
            head_dim,
            norm_eps,
            q_scale,
            d_rope_cos,
            d_rope_sin,
            layer_caches,
            d_final_in: HipBuffer::new(max_seq * model_dim * 4)?,
            d_final_inv_rms: HipBuffer::new(max_seq * 4)?,
            d_h: HipBuffer::new(max_seq * model_dim * 4)?,
            d_h2: HipBuffer::new(max_seq * model_dim * 4)?,
            d_normed: HipBuffer::new(max_seq * model_dim * 4)?,
            d_inv_rms: HipBuffer::new(max_seq * 4)?,
            d_q: HipBuffer::new(max_seq * model_dim * 4)?,
            d_k: HipBuffer::new(max_seq * kv_dim * 4)?,
            d_v: HipBuffer::new(max_seq * kv_dim * 4)?,
            d_attn: HipBuffer::new(max_seq * model_dim * 4)?,
            d_gate: HipBuffer::new(max_seq * mlp_dim * 4)?,
            d_up: HipBuffer::new(max_seq * mlp_dim * 4)?,
            d_mlp_act: HipBuffer::new(max_seq * mlp_dim * 4)?,
            d_out: HipBuffer::new(max_seq * model_dim * 4)?,
            d_logits: HipBuffer::new(max_seq * vocab * 4)?,
            d_ds: HipBuffer::new(n_heads * max_seq * max_seq * 4)?,
            d_dq: HipBuffer::new(max_seq * model_dim * 4)?,
            d_dk: HipBuffer::new(max_seq * kv_dim * 4)?,
            d_dv: HipBuffer::new(max_seq * kv_dim * 4)?,
            d_dgate: HipBuffer::new(max_seq * mlp_dim * 4)?,
            d_dup: HipBuffer::new(max_seq * mlp_dim * 4)?,
            d_ids: HipBuffer::new(max_seq * 4)?,
            d_losses: HipBuffer::new(max_seq * 4)?,
            d_argmax: HipBuffer::new(4)?,
        })
    }

    fn upload_ids(&self, token_ids: &[i64]) -> Result<(), ResidencyError> {
        let t = token_ids.len();
        assert!(t > 0 && t <= self.max_seq, "seq_len {t} out of range 1..={}", self.max_seq);
        let ids_i32: Vec<i32> = token_ids
            .iter()
            .map(|&id| id.clamp(0, self.vocab as i64 - 1) as i32)
            .collect();
        self.d_ids.copy_from_host(i32_slice_as_f32(&ids_i32))?;
        Ok(())
    }

    fn d2d_copy(&self, dst: &HipBuffer, src: &HipBuffer, elems: usize) -> Result<(), ResidencyError> {
        unsafe { hip_memcpy_d2d(dst.device_ptr(), src.device_ptr(), elems * 4) }
    }

    fn run_block_fwd(
        &self,
        model: &GptModelResident,
        li: usize,
        x: &HipBuffer,
        y: &HipBuffer,
        t: usize,
        save: bool,
    ) -> Result<(), ResidencyError> {
        let blk = &model.blocks[li];
        let lc = &self.layer_caches[li];
        let md = self.model_dim;
        let kvd = self.kv_dim;
        let mld = self.mlp_dim;

        let (q_buf, k_buf, v_buf, probs_buf, a_inv_buf, m_inv_buf, mlp_in_buf, gate_buf, up_buf) =
            if save {
                self.d2d_copy(&lc.attn_in, x, t * md)?;
                (
                    &lc.q_rope,
                    &lc.k_rope,
                    &lc.v_proj,
                    &lc.probs,
                    &lc.attn_inv_rms,
                    &lc.mlp_inv_rms,
                    &lc.mlp_in,
                    &lc.gate,
                    &lc.up,
                )
            } else {
                (
                    &self.d_q,
                    &self.d_k,
                    &self.d_v,
                    &self.d_ds,
                    &self.d_inv_rms,
                    &self.d_inv_rms,
                    &self.d_h2,
                    &self.d_gate,
                    &self.d_up,
                )
            };

        unsafe {
            // Attention norm.
            seq_hip::rms_norm_fwd_f32(
                f32_cptr(x),
                f32_cptr(&blk.attn_norm_weight_dev),
                f32_ptr(&self.d_normed),
                f32_ptr(a_inv_buf),
                t,
                md,
                self.norm_eps,
            )?;

            // Q, K, V projections + biases.
            matmul_resident_nt(
                f32_cptr(&self.d_normed),
                f32_cptr(&blk.attn.q_proj.weight_dev),
                f32_ptr(q_buf),
                t,
                md,
                md,
            )?;
            seq_hip::add_bias_rows_f32(f32_ptr(q_buf), f32_cptr(&blk.attn.q_proj.bias_dev), t, md)?;

            matmul_resident_nt(
                f32_cptr(&self.d_normed),
                f32_cptr(&blk.attn.k_proj.weight_dev),
                f32_ptr(k_buf),
                t,
                md,
                kvd,
            )?;
            seq_hip::add_bias_rows_f32(f32_ptr(k_buf), f32_cptr(&blk.attn.k_proj.bias_dev), t, kvd)?;

            matmul_resident_nt(
                f32_cptr(&self.d_normed),
                f32_cptr(&blk.attn.v_proj.weight_dev),
                f32_ptr(v_buf),
                t,
                md,
                kvd,
            )?;
            seq_hip::add_bias_rows_f32(f32_ptr(v_buf), f32_cptr(&blk.attn.v_proj.bias_dev), t, kvd)?;

            // RoPE in place on Q and K.
            seq_hip::rope_seq_f32(
                f32_ptr(q_buf),
                f32_cptr(&self.d_rope_cos),
                f32_cptr(&self.d_rope_sin),
                t,
                self.n_heads,
                self.head_dim,
                false,
            )?;
            seq_hip::rope_seq_f32(
                f32_ptr(k_buf),
                f32_cptr(&self.d_rope_cos),
                f32_cptr(&self.d_rope_sin),
                t,
                self.n_kv_heads,
                self.head_dim,
                false,
            )?;

            // Causal GQA + O projection + residual add.
            seq_hip::causal_gqa_fwd_f32(
                f32_cptr(q_buf),
                f32_cptr(k_buf),
                f32_cptr(v_buf),
                f32_ptr(&self.d_attn),
                f32_ptr(probs_buf),
                t,
                self.n_heads,
                self.n_kv_heads,
                self.head_dim,
                self.q_scale,
            )?;
            matmul_resident_nt(
                f32_cptr(&self.d_attn),
                f32_cptr(&blk.attn.o_proj.weight_dev),
                f32_ptr(&self.d_out),
                t,
                md,
                md,
            )?;
            seq_hip::add_bias_rows_f32(
                f32_ptr(&self.d_out),
                f32_cptr(&blk.attn.o_proj.bias_dev),
                t,
                md,
            )?;
            seq_hip::add_vec_f32(f32_cptr(x), f32_cptr(&self.d_out), f32_ptr(mlp_in_buf), t * md)?;

            // MLP norm + SwiGLU MLP + residual add.
            seq_hip::rms_norm_fwd_f32(
                f32_cptr(mlp_in_buf),
                f32_cptr(&blk.mlp_norm_weight_dev),
                f32_ptr(&self.d_normed),
                f32_ptr(m_inv_buf),
                t,
                md,
                self.norm_eps,
            )?;
            matmul_resident_nt(
                f32_cptr(&self.d_normed),
                f32_cptr(&blk.mlp.gate.weight_dev),
                f32_ptr(gate_buf),
                t,
                md,
                mld,
            )?;
            matmul_resident_nt(
                f32_cptr(&self.d_normed),
                f32_cptr(&blk.mlp.up.weight_dev),
                f32_ptr(up_buf),
                t,
                md,
                mld,
            )?;
            seq_hip::swiglu_fwd_f32(
                f32_cptr(gate_buf),
                f32_cptr(up_buf),
                f32_ptr(&self.d_mlp_act),
                t * mld,
            )?;
            matmul_resident_nt(
                f32_cptr(&self.d_mlp_act),
                f32_cptr(&blk.mlp.down.weight_dev),
                f32_ptr(&self.d_out),
                t,
                mld,
                md,
            )?;
            seq_hip::add_vec_f32(f32_cptr(mlp_in_buf), f32_cptr(&self.d_out), f32_ptr(y), t * md)?;
        }
        Ok(())
    }

    /// Run layers `0..=tap_layer` entirely on resident GPU and return hidden states `[T, d]`.
    pub fn encode_tap(
        &mut self,
        model: &GptModelResident,
        token_ids: &[i64],
        tap_layer: usize,
    ) -> Result<Vec<f32>, ResidencyError> {
        let t = token_ids.len();
        let md = self.model_dim;
        self.upload_ids(token_ids)?;
        unsafe {
            seq_hip::gather_embed_f32(
                f32_cptr(&model.embed_dev),
                self.d_ids.device_ptr() as *const i32,
                f32_ptr(&self.d_h),
                t,
                md,
                self.vocab,
            )?;
        }
        let end = tap_layer.min(model.blocks.len() - 1);
        for li in 0..=end {
            self.run_block_fwd(model, li, &self.d_h, &self.d_h2, t, false)?;
            self.d2d_copy(&self.d_h, &self.d_h2, t * md)?;
        }
        let mut h = vec![0.0f32; t * md];
        self.d_h.copy_to_host(&mut h[..t * md])?;
        Ok(h)
    }

    /// Run full sequence forward on GPU leaving logits `[T, vocab]` in `self.d_logits`.
    fn forward_with_mem_device(
        &mut self,
        model: &GptModelResident,
        token_ids: &[i64],
        mem_slots: &[f32],
        m_slots: usize,
        bank: &EpisodicMemoryBank,
        save_for_bwd: bool,
    ) -> Result<Option<SeqForwardCache>, ResidencyError> {
        let t = token_ids.len();
        let md = self.model_dim;
        let n_layers = model.blocks.len();
        self.upload_ids(token_ids)?;
        unsafe {
            seq_hip::gather_embed_f32(
                f32_cptr(&model.embed_dev),
                self.d_ids.device_ptr() as *const i32,
                f32_ptr(&self.d_h),
                t,
                md,
                self.vocab,
            )?;
        }

        let mut reader_idx = vec![None; n_layers];
        let mut reader_caches: Vec<Option<GatedMemXAttnCache>> =
            (0..n_layers).map(|_| None).collect();
        let mut h_host_tmp = Vec::new();

        for li in 0..n_layers {
            self.run_block_fwd(model, li, &self.d_h, &self.d_h2, t, save_for_bwd)?;
            self.d2d_copy(&self.d_h, &self.d_h2, t * md)?;

            if m_slots > 0 {
                if let Some(ri) = bank.reader_index_for_layer(li) {
                    if h_host_tmp.len() != t * md {
                        h_host_tmp.resize(t * md, 0.0);
                    }
                    self.d_h.copy_to_host(&mut h_host_tmp)?;
                    let (h_mem, rc) = bank.readers[ri].forward(&h_host_tmp, t, mem_slots, m_slots);
                    self.d_h.copy_from_host(&h_mem)?;
                    if save_for_bwd {
                        reader_idx[li] = Some(ri);
                        reader_caches[li] = Some(rc);
                    }
                }
            }
        }

        if save_for_bwd {
            self.d2d_copy(&self.d_final_in, &self.d_h, t * md)?;
        }
        let f_inv = if save_for_bwd { &self.d_final_inv_rms } else { &self.d_inv_rms };
        unsafe {
            seq_hip::rms_norm_fwd_f32(
                f32_cptr(&self.d_h),
                f32_cptr(&model.final_norm_weight_dev),
                f32_ptr(&self.d_normed),
                f32_ptr(f_inv),
                t,
                md,
                self.norm_eps,
            )?;
            matmul_resident_nt(
                f32_cptr(&self.d_normed),
                f32_cptr(&model.lm_head.weight_dev),
                f32_ptr(&self.d_logits),
                t,
                md,
                self.vocab,
            )?;
            seq_hip::add_bias_rows_f32(
                f32_ptr(&self.d_logits),
                f32_cptr(&model.lm_head.bias_dev),
                t,
                self.vocab,
            )?;
        }

        Ok(if save_for_bwd {
            Some(SeqForwardCache { seq_len: t, reader_idx, reader_caches })
        } else {
            None
        })
    }

    /// Run forward pass and copy full `[T, vocab]` logits back to host (used for parity checks).
    pub fn forward_with_mem(
        &mut self,
        model: &GptModelResident,
        token_ids: &[i64],
        mem_slots: &[f32],
        m_slots: usize,
        bank: &EpisodicMemoryBank,
        save_for_bwd: bool,
    ) -> Result<(Vec<f32>, Option<SeqForwardCache>), ResidencyError> {
        let t = token_ids.len();
        let cache =
            self.forward_with_mem_device(model, token_ids, mem_slots, m_slots, bank, save_for_bwd)?;
        let mut logits = vec![0.0f32; t * self.vocab];
        self.d_logits.copy_to_host(&mut logits)?;
        Ok((logits, cache))
    }

    /// Run GPU backward starting from `d_logits` already resident in `self.d_logits`.
    fn backward_from_device_dlogits(
        &mut self,
        model: &GptModelResident,
        cache: &SeqForwardCache,
        bank: &EpisodicMemoryBank,
    ) -> Result<(Vec<GatedMemXAttnGrads>, Vec<f32>), ResidencyError> {
        let t = cache.seq_len;
        let md = self.model_dim;
        let kvd = self.kv_dim;
        let mld = self.mlp_dim;
        let m_slots = bank.cfg.num_slots;
        let min_mem_layer = bank.cfg.mem_layers.iter().copied().min().unwrap_or(0);

        unsafe {
            // lm_head backward: d_normed = d_logits @ W_lm_head
            matmul_resident_nn(
                f32_cptr(&self.d_logits),
                f32_cptr(&model.lm_head.weight_dev),
                f32_ptr(&self.d_out),
                t,
                self.vocab,
                md,
            )?;
            // final rms norm backward -> d_h
            seq_hip::rms_norm_bwd_dx_f32(
                f32_cptr(&self.d_final_in),
                f32_cptr(&model.final_norm_weight_dev),
                f32_cptr(&self.d_final_inv_rms),
                f32_cptr(&self.d_out),
                f32_ptr(&self.d_h),
                t,
                md,
            )?;
        }

        let mut reader_grads: Vec<GatedMemXAttnGrads> =
            bank.readers.iter().map(GatedMemXAttnGrads::zero_like).collect();
        let mut d_mem_total = vec![0.0f32; m_slots * md];
        let mut dh_host = Vec::new();

        for li in (min_mem_layer..model.blocks.len()).rev() {
            if let (Some(ri), Some(rc)) = (cache.reader_idx[li], cache.reader_caches[li].as_ref()) {
                if dh_host.len() != t * md {
                    dh_host.resize(t * md, 0.0);
                }
                self.d_h.copy_to_host(&mut dh_host)?;
                let (dh_before_mem, d_mem, rg) = bank.readers[ri].backward(&dh_host, rc);
                self.d_h.copy_from_host(&dh_before_mem)?;
                reader_grads[ri].add_assign(&rg);
                if d_mem.len() == d_mem_total.len() {
                    for (acc, &g) in d_mem_total.iter_mut().zip(&d_mem) {
                        *acc += g;
                    }
                }
            }
            if li == min_mem_layer {
                break;
            }

            let blk = &model.blocks[li];
            let lc = &self.layer_caches[li];

            unsafe {
                // MLP backward.
                matmul_resident_nn(
                    f32_cptr(&self.d_h),
                    f32_cptr(&blk.mlp.down.weight_dev),
                    f32_ptr(&self.d_mlp_act),
                    t,
                    md,
                    mld,
                )?;
                seq_hip::swiglu_bwd_f32(
                    f32_cptr(&self.d_mlp_act),
                    f32_cptr(&lc.gate),
                    f32_cptr(&lc.up),
                    f32_ptr(&self.d_dgate),
                    f32_ptr(&self.d_dup),
                    t * mld,
                )?;
                matmul_resident_nn(
                    f32_cptr(&self.d_dgate),
                    f32_cptr(&blk.mlp.gate.weight_dev),
                    f32_ptr(&self.d_out),
                    t,
                    mld,
                    md,
                )?;
                matmul_resident_nn(
                    f32_cptr(&self.d_dup),
                    f32_cptr(&blk.mlp.up.weight_dev),
                    f32_ptr(&self.d_normed),
                    t,
                    mld,
                    md,
                )?;
                seq_hip::add_inplace_f32(f32_ptr(&self.d_out), f32_cptr(&self.d_normed), t * md)?;
                seq_hip::rms_norm_bwd_dx_f32(
                    f32_cptr(&lc.mlp_in),
                    f32_cptr(&blk.mlp_norm_weight_dev),
                    f32_cptr(&lc.mlp_inv_rms),
                    f32_cptr(&self.d_out),
                    f32_ptr(&self.d_normed),
                    t,
                    md,
                )?;
                // d_mlp_in = d_h + d_mlp_in_branch (stored into d_h).
                seq_hip::add_inplace_f32(f32_ptr(&self.d_h), f32_cptr(&self.d_normed), t * md)?;

                // Attention backward.
                matmul_resident_nn(
                    f32_cptr(&self.d_h),
                    f32_cptr(&blk.attn.o_proj.weight_dev),
                    f32_ptr(&self.d_attn),
                    t,
                    md,
                    md,
                )?;
                seq_hip::causal_gqa_bwd_dq_f32(
                    f32_cptr(&self.d_attn),
                    f32_cptr(&lc.k_rope),
                    f32_cptr(&lc.v_proj),
                    f32_cptr(&lc.probs),
                    f32_ptr(&self.d_dq),
                    f32_ptr(&self.d_ds),
                    t,
                    self.n_heads,
                    self.n_kv_heads,
                    self.head_dim,
                    self.q_scale,
                )?;
                seq_hip::causal_gqa_bwd_dkv_f32(
                    f32_cptr(&self.d_attn),
                    f32_cptr(&lc.q_rope),
                    f32_cptr(&lc.probs),
                    f32_cptr(&self.d_ds),
                    f32_ptr(&self.d_dk),
                    f32_ptr(&self.d_dv),
                    t,
                    self.n_heads,
                    self.n_kv_heads,
                    self.head_dim,
                )?;
                seq_hip::rope_seq_f32(
                    f32_ptr(&self.d_dq),
                    f32_cptr(&self.d_rope_cos),
                    f32_cptr(&self.d_rope_sin),
                    t,
                    self.n_heads,
                    self.head_dim,
                    true,
                )?;
                seq_hip::rope_seq_f32(
                    f32_ptr(&self.d_dk),
                    f32_cptr(&self.d_rope_cos),
                    f32_cptr(&self.d_rope_sin),
                    t,
                    self.n_kv_heads,
                    self.head_dim,
                    true,
                )?;
                matmul_resident_nn(
                    f32_cptr(&self.d_dq),
                    f32_cptr(&blk.attn.q_proj.weight_dev),
                    f32_ptr(&self.d_out),
                    t,
                    md,
                    md,
                )?;
                matmul_resident_nn(
                    f32_cptr(&self.d_dk),
                    f32_cptr(&blk.attn.k_proj.weight_dev),
                    f32_ptr(&self.d_normed),
                    t,
                    kvd,
                    md,
                )?;
                seq_hip::add_inplace_f32(f32_ptr(&self.d_out), f32_cptr(&self.d_normed), t * md)?;
                matmul_resident_nn(
                    f32_cptr(&self.d_dv),
                    f32_cptr(&blk.attn.v_proj.weight_dev),
                    f32_ptr(&self.d_normed),
                    t,
                    kvd,
                    md,
                )?;
                seq_hip::add_inplace_f32(f32_ptr(&self.d_out), f32_cptr(&self.d_normed), t * md)?;
                seq_hip::rms_norm_bwd_dx_f32(
                    f32_cptr(&lc.attn_in),
                    f32_cptr(&blk.attn_norm_weight_dev),
                    f32_cptr(&lc.attn_inv_rms),
                    f32_cptr(&self.d_out),
                    f32_ptr(&self.d_normed),
                    t,
                    md,
                )?;
                seq_hip::add_inplace_f32(f32_ptr(&self.d_h), f32_cptr(&self.d_normed), t * md)?;
            }
        }

        Ok((reader_grads, d_mem_total))
    }

    /// Backpropagate host `d_logits [T, vocab]` through `lm_head`, `final_norm`, and frozen layers.
    pub fn backward_with_mem(
        &mut self,
        model: &GptModelResident,
        d_logits: &[f32],
        cache: &SeqForwardCache,
        bank: &EpisodicMemoryBank,
    ) -> Result<(Vec<GatedMemXAttnGrads>, Vec<f32>), ResidencyError> {
        self.d_logits.copy_from_host(d_logits)?;
        self.backward_from_device_dlogits(model, cache, bank)
    }

    /// Fused forward + in-place GPU softmax cross-entropy + backward (never copies logits!).
    /// Returns `(mean_loss, reader_grads, d_mem_slots)`.
    pub fn forward_ce_and_backward_with_mem(
        &mut self,
        model: &GptModelResident,
        token_ids: &[i64],
        loss_start: usize,
        mem_slots: &[f32],
        m_slots: usize,
        bank: &EpisodicMemoryBank,
    ) -> Result<(f64, Vec<GatedMemXAttnGrads>, Vec<f32>), ResidencyError> {
        let t = token_ids.len();
        let cache = self
            .forward_with_mem_device(model, token_ids, mem_slots, m_slots, bank, true)?
            .expect("forward_with_mem_device(save=true) returns cache");

        if t < 2 {
            let rg = bank.readers.iter().map(GatedMemXAttnGrads::zero_like).collect();
            return Ok((0.0, rg, vec![0.0; bank.cfg.num_slots * self.model_dim]));
        }
        let start = loss_start.min(t - 1);
        let n_valid = t - 1 - start;
        let inv_n = 1.0f32 / n_valid.max(1) as f32;

        unsafe {
            seq_hip::ce_loss_grad_f32(
                f32_ptr(&self.d_logits),
                self.d_ids.device_ptr() as *const i32,
                f32_ptr(&self.d_losses),
                t,
                self.vocab,
                start,
                inv_n,
                true,
            )?;
        }
        let mut row_losses = vec![0.0f32; t];
        self.d_losses.copy_to_host(&mut row_losses)?;
        let loss_sum: f64 = row_losses[start..t - 1].iter().map(|&x| x as f64).sum();
        let mean_loss = loss_sum / n_valid.max(1) as f64;

        let (rg, d_mem) = self.backward_from_device_dlogits(model, &cache, bank)?;
        Ok((mean_loss, rg, d_mem))
    }

    /// Evaluate exact mean next-token cross-entropy NLL over `loss_start..T-1` entirely on GPU.
    pub fn eval_nll(
        &mut self,
        model: &GptModelResident,
        token_ids: &[i64],
        loss_start: usize,
        mem_slots: &[f32],
        m_slots: usize,
        bank: &EpisodicMemoryBank,
    ) -> Result<f64, ResidencyError> {
        let t = token_ids.len();
        if t < 2 {
            return Ok(0.0);
        }
        self.forward_with_mem_device(model, token_ids, mem_slots, m_slots, bank, false)?;
        let start = loss_start.min(t - 1);
        let n_valid = t - 1 - start;
        unsafe {
            seq_hip::ce_loss_grad_f32(
                f32_ptr(&self.d_logits),
                self.d_ids.device_ptr() as *const i32,
                f32_ptr(&self.d_losses),
                t,
                self.vocab,
                start,
                0.0,
                false,
            )?;
        }
        let mut row_losses = vec![0.0f32; t];
        self.d_losses.copy_to_host(&mut row_losses)?;
        let sum_nll: f64 = row_losses[start..t - 1].iter().map(|&x| x as f64).sum();
        Ok(sum_nll / n_valid.max(1) as f64)
    }

    /// Clean greedy decoding using `forward_with_mem_device` + GPU `argmax_row_f32` (copies 4B/tok).
    pub fn generate_greedy_with_mem(
        &mut self,
        model: &GptModelResident,
        prompt_ids: &[i64],
        mem_slots: &[f32],
        m_slots: usize,
        bank: &EpisodicMemoryBank,
        max_new: usize,
        eos_ids: &[i64],
    ) -> Result<Vec<i64>, ResidencyError> {
        let mut seq = prompt_ids.to_vec();
        let mut out = Vec::with_capacity(max_new);
        let v = self.vocab;
        let mut idx_buf = [0i32; 1];
        for _ in 0..max_new {
            if seq.len() >= self.max_seq {
                break;
            }
            self.forward_with_mem_device(model, &seq, mem_slots, m_slots, bank, false)?;
            unsafe {
                let last_row = f32_cptr(&self.d_logits).add((seq.len() - 1) * v);
                seq_hip::argmax_row_f32(last_row, self.d_argmax.device_ptr() as *mut i32, v)?;
            }
            self.d_argmax.copy_to_host(i32_slice_as_f32_mut(&mut idx_buf))?;
            let next_id = idx_buf[0] as i64;
            if eos_ids.contains(&next_id) {
                break;
            }
            out.push(next_id);
            seq.push(next_id);
        }
        Ok(out)
    }
}
