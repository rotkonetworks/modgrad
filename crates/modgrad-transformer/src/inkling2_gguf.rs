//! Zero-copy mmap-backed GGUF loader & CPU execution for `Inkling2Loop` models
//! (e.g. `unsloth/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q3_K_XL.gguf`).
//!
//! Large matrices (attention projections, MoE experts, embeddings, LM head) stay
//! in their native quantized GGUF bytes inside the `memmap2::Mmap` — zero extra
//! RAM copies. Only small norms, clip vectors, conv taps, scales, relative biases,
//! and rank-64 loop controllers (~120 MB total) are decoded to `f32` at load time.

use std::fs::File;
use std::io::BufReader;
use std::path::Path;
#[cfg(feature = "rocm")]
use std::sync::Mutex;

use memmap2::Mmap;
#[cfg(feature = "rocm")]
use modgrad_device::backend::{quant_hip, HipBuffer};
use modgrad_device::kfd::gguf::{dequantize_row_into, dequantize_tensor, GgmlType, GgufFile, MetaValue};
use rayon::prelude::*;

use crate::inkling2::{
    attn_res_mix, causal_short_conv_step, l2_clip_vec, loop_control, rms_norm_vec,
    Inkling2LoopConfig, Inkling2LoopState,
};

/// Descriptor for a 2D or 3D quantized matrix living directly inside the GGUF mmap.
#[derive(Debug, Clone, Copy)]
struct QuantView {
    /// Absolute byte offset in the mmap.
    file_offset: usize,
    dtype: GgmlType,
    n_cols: usize,
    n_rows: usize,
    row_bytes: usize,
}

impl QuantView {
    fn from_gguf(gguf: &GgufFile, name: &str, expect_cols: usize, expect_rows: usize) -> Result<Self, String> {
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

    fn expert_from_gguf(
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

    #[inline]
    fn matvec(&self, mmap: &[u8], x: &[f32]) -> Vec<f32> {
        self.matvec_offset_rows(mmap, self.file_offset, self.n_rows, x)
    }

    #[inline]
    fn matvec_offset_rows(&self, mmap: &[u8], base_off: usize, n_rows: usize, x: &[f32]) -> Vec<f32> {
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

    #[inline]
    fn read_row(&self, mmap: &[u8], row: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; self.n_cols];
        let off = self.file_offset + row * self.row_bytes;
        dequantize_row_into(self.dtype, &mmap[off..off + self.row_bytes], &mut out);
        out
    }
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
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

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

fn load_f32(gguf: &GgufFile, mmap: &[u8], name: &str) -> Result<Vec<f32>, String> {
    let info = gguf.tensors.get(name).ok_or_else(|| format!("missing GGUF tensor: {name}"))?;
    let n = info.n_elements();
    let bytes = info.data_bytes();
    let off = gguf.data_offset + info.offset;
    Ok(dequantize_tensor(info.dtype, &mmap[off..off + bytes], n))
}

fn load_f32_opt(gguf: &GgufFile, mmap: &[u8], name: &str) -> Result<Option<Vec<f32>>, String> {
    if gguf.tensors.contains_key(name) {
        Ok(Some(load_f32(gguf, mmap, name)?))
    } else {
        Ok(None)
    }
}

/// Transpose GGUF `[k_conv, channels]` (`src[c * k_conv + tap]`) into `[tap * channels + c]`
/// matching `inkling2::causal_short_conv_step`.
fn load_conv_weight(gguf: &GgufFile, mmap: &[u8], name: &str, k_conv: usize, ch: usize) -> Result<Vec<f32>, String> {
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

struct QLayer {
    attn_res_query: Option<Vec<f32>>, // None for blk.0; [d] (SWA) or [3*d] (global)
    attn_norm: Option<Vec<f32>>,      // SWA layers
    attn_q_inp_norm: Option<Vec<f32>>, // global layers
    attn_k_inp_norm: Option<Vec<f32>>,
    attn_v_inp_norm: Option<Vec<f32>>,
    wq: QuantView,
    wk: QuantView,
    wv: QuantView,
    wo: QuantView,
    wqkv_gate: QuantView,
    attn_k_conv: Vec<f32>,
    attn_v_conv: Vec<f32>,
    attn_k_conv_proj: Option<QuantView>, // global layers
    attn_v_conv_proj: Option<QuantView>,
    attn_post_conv: Vec<f32>,
    attn_q_clip: Vec<f32>,   // [n_head * head_dim]
    attn_rel_clip: Vec<f32>, // [n_head * d_rel]
    attn_sink_proj: QuantView,
    attn_rel: QuantView,
    attn_rel_bias: Vec<f32>, // [rel_extent * d_rel]
    ffn_res_query: Vec<f32>,
    ffn_norm: Vec<f32>,
    ffn_gate_inp: QuantView,
    ffn_exp_bias: Option<Vec<f32>>,
    ffn_gate_up: QuantView,
    ffn_gate_up_exp_bytes: usize,
    ffn_gate_up_scale: Option<Vec<f32>>,
    ffn_down: QuantView,
    ffn_down_exp_bytes: usize,
    ffn_down_scale: Option<Vec<f32>>,
    ffn_post_conv: Vec<f32>,
}

struct QLoopCtrl {
    msg_query: Vec<f32>,
    ctrl_down: [Vec<f32>; 4],
    ctrl_gain: [Vec<f32>; 4],
    ctrl_forget: [Vec<f32>; 4],
}

/// Zero-copy mmap-backed `Inkling2Loop` model runnable directly from a GGUF file.
pub struct QuantizedInkling2Model {
    pub cfg: Inkling2LoopConfig,
    pub gguf: GgufFile,
    mmap: Mmap,
    tok_embd: QuantView,
    tok_norm: Vec<f32>,
    layers: Vec<QLayer>,
    loop_ctrls: Vec<QLoopCtrl>,
    output_res_query: Vec<f32>,
    output_norm: Vec<f32>,
    output: QuantView,
    #[cfg(feature = "rocm")]
    gpu: Option<GpuState>,
}

#[cfg(feature = "rocm")]
struct GpuLayerBufs {
    wq: HipBuffer,
    wk: HipBuffer,
    wv: HipBuffer,
    wo: HipBuffer,
    wqkv_gate: HipBuffer,
    attn_rel: HipBuffer,
    attn_sink_proj: HipBuffer,
    attn_k_conv_proj: Option<HipBuffer>,
    attn_v_conv_proj: Option<HipBuffer>,
    attn_norm_q: HipBuffer,
    attn_norm_k: HipBuffer,
    attn_norm_v: HipBuffer,
    ffn_norm: HipBuffer,
    ffn_gate_inp: HipBuffer,
    ffn_gate_up: HipBuffer,
    ffn_down: HipBuffer,
    attn_res_query: Option<HipBuffer>,
    ffn_res_query: HipBuffer,
    attn_q_clip: HipBuffer,
    attn_rel_clip: HipBuffer,
    attn_rel_bias: HipBuffer,
    attn_k_conv: HipBuffer,
    attn_v_conv: HipBuffer,
    attn_post_conv: HipBuffer,
    ffn_post_conv: HipBuffer,
    ffn_exp_bias: Option<HipBuffer>,
    ffn_gate_up_scale: Option<HipBuffer>,
    ffn_down_scale: Option<HipBuffer>,
}

#[cfg(feature = "rocm")]
struct GpuLoopCtrlBufs {
    msg_query: HipBuffer,
    down: [HipBuffer; 4],
    gain: [HipBuffer; 4],
    forget: [HipBuffer; 4],
}

#[cfg(feature = "rocm")]
struct GpuScratch {
    d_x: HipBuffer,
    d_attn_proj: HipBuffer,
    d_wo_out: HipBuffer,
    d_router_out: HipBuffer,
    d_gu: HipBuffer,
    d_h: HipBuffer,
    d_moe_parts: HipBuffer,
    d_moe_out: HipBuffer,
    d_logits: HipBuffer,
    d_exp_ids: HipBuffer,
    d_exp_sc_gu: HipBuffer,
    d_exp_sc_dn: HipBuffer,
    d_lc_in: HipBuffer,
    d_lc_norm: HipBuffer,
    d_lc_gate: HipBuffer,
    d_lc_g: HipBuffer,
    d_lc_f: HipBuffer,
    d_lc_bl: HipBuffer,
    // Full device-resident decode buffers (zero mid-forward CPU<->GPU syncs).
    d_cur: HipBuffer,
    d_cur_next: HipBuffer,
    d_inp_sa: HipBuffer,
    d_ffn_inp: HipBuffer,
    d_blocks: HipBuffer,
    d_bank: HipBuffer,
    d_prelude: HipBuffer,
    d_bank_out: HipBuffer,
    d_ar_out: HipBuffer,
    d_msgs: HipBuffer,
    d_k_conv_out: HipBuffer,
    d_v_conv_out: HipBuffer,
    d_attn_out: HipBuffer,
    d_attn_post: HipBuffer,
    d_ffn_post: HipBuffer,
    d_taps: HipBuffer,
    d_pos: HipBuffer,
    graph_with_out: Option<quant_hip::HipGraphRunner>,
    graph_tap_visits: Vec<usize>,
    active_session_id: u64,
    active_pos: usize,
    h_x3: Vec<f32>,
    h_lc_in: Vec<f32>,
    h_attn_proj: Vec<f32>,
    h_wo_out: Vec<f32>,
    h_router_out: Vec<f32>,
    h_moe_out: Vec<f32>,
    h_exp_id_bytes: Vec<u8>,
    h_exp_sc_gu: Vec<f32>,
    h_exp_sc_dn: Vec<f32>,
    h_taps: Vec<f32>,
}

#[cfg(feature = "rocm")]
#[derive(Default)]
struct GpuProfile {
    attn_res_loop_us: u64,
    attn_proj_us: u64,
    sconv_gqa_us: u64,
    wo_us: u64,
    ffn_res_loop_us: u64,
    router_us: u64,
    moe_us: u64,
    ffn_post_us: u64,
    lm_head_us: u64,
}

#[cfg(feature = "rocm")]
impl GpuProfile {
    fn print(&self, tok_pos: usize) {
        let f = |u: u64| u as f64 / 1000.0;
        let sum = self.attn_res_loop_us
            + self.attn_proj_us
            + self.sconv_gqa_us
            + self.wo_us
            + self.ffn_res_loop_us
            + self.router_us
            + self.moe_us
            + self.ffn_post_us
            + self.lm_head_us;
        eprintln!(
            "[prof pos={tok_pos:2}] total={:.2}ms | attn_res+loop={:.2} attn_proj={:.2} sconv+gqa={:.2} wo={:.2} ffn_res+loop={:.2} router={:.2} moe={:.2} ffn_post={:.2} lm_head={:.2}",
            f(sum), f(self.attn_res_loop_us), f(self.attn_proj_us), f(self.sconv_gqa_us),
            f(self.wo_us), f(self.ffn_res_loop_us), f(self.router_us), f(self.moe_us),
            f(self.ffn_post_us), f(self.lm_head_us)
        );
    }
}

#[cfg(feature = "rocm")]
fn prof_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("INKLING_PROFILE").is_some())
}

#[cfg(feature = "rocm")]
struct GpuState {
    layers: Vec<GpuLayerBufs>,
    loop_ctrls: Vec<GpuLoopCtrlBufs>,
    output: HipBuffer,
    output_res_query: HipBuffer,
    output_norm: HipBuffer,
    max_global_seq: usize,
    slot_cap: Vec<usize>,
    k_caches: Vec<HipBuffer>,
    v_caches: Vec<HipBuffer>,
    k_conv_hist: Vec<HipBuffer>,
    v_conv_hist: Vec<HipBuffer>,
    attn_conv_hist: Vec<HipBuffer>,
    ffn_conv_hist: Vec<HipBuffer>,
    scratch: Mutex<GpuScratch>,
    vram_bytes: usize,
}

#[cfg(feature = "rocm")]
fn upload_f32_vec(v: &[f32], total: &mut usize) -> Result<HipBuffer, String> {
    let b = v.len() * 4;
    let buf = HipBuffer::new(b).map_err(|e| format!("hipMalloc f32({b}): {e}"))?;
    buf.copy_from_host(v).map_err(|e| format!("hipMemcpy f32({b}): {e}"))?;
    *total += b;
    Ok(buf)
}

#[cfg(feature = "rocm")]
fn upload_view(mmap: &[u8], v: &QuantView, n_bytes: usize, total: &mut usize) -> Result<HipBuffer, String> {
    let buf = HipBuffer::new(n_bytes).map_err(|e| format!("hipMalloc({n_bytes}): {e}"))?;
    buf.copy_from_host_bytes(&mmap[v.file_offset..v.file_offset + n_bytes])
        .map_err(|e| format!("hipMemcpy H2D({n_bytes}): {e}"))?;
    *total += n_bytes;
    Ok(buf)
}

impl QuantizedInkling2Model {
    /// Open and validate an `inkling2_loop` GGUF file via `mmap` (zero extra weight copies).
    pub fn open(path: impl AsRef<Path>) -> Result<Self, String> {
        let file = File::open(path.as_ref()).map_err(|e| format!("open gguf: {e}"))?;
        let mut reader = BufReader::new(&file);
        let gguf = GgufFile::parse(&mut reader)?;
        if gguf.architecture() != Some("inkling2_loop") {
            return Err(format!("expected architecture inkling2_loop, got {:?}", gguf.architecture()));
        }
        let cfg = config_from_gguf(&gguf)?;
        let mmap = unsafe { Mmap::map(&file) }.map_err(|e| format!("mmap gguf: {e}"))?;

        let d = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let k_conv = cfg.sconv_kernel_size;
        let n_exp = cfg.n_routed_experts;
        let inter = cfg.intermediate_size;

        let tok_embd = QuantView::from_gguf(&gguf, "token_embd.weight", d, cfg.vocab_size_padded)?;
        let tok_norm = load_f32(&gguf, &mmap, "token_embd_norm.weight")?;
        let output = QuantView::from_gguf(&gguf, "output.weight", d, cfg.vocab_size_padded)?;
        let output_norm = load_f32(&gguf, &mmap, "output_norm.weight")?;
        let output_res_query = load_f32(&gguf, &mmap, "output_res_query.weight")?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let p = |suffix: &str| format!("blk.{i}.{suffix}");
            let is_swa = cfg.is_swa(i);
            let (ffn_gate_up, ffn_gate_up_exp_bytes) =
                QuantView::expert_from_gguf(&gguf, &p("ffn_gate_up_exps.weight"), d, 2 * inter, n_exp)?;
            let (ffn_down, ffn_down_exp_bytes) =
                QuantView::expert_from_gguf(&gguf, &p("ffn_down_exps.weight"), inter, d, n_exp)?;
            let (attn_norm, attn_q_inp_norm, attn_k_inp_norm, attn_v_inp_norm, attn_k_conv_proj, attn_v_conv_proj) =
                if is_swa {
                    (Some(load_f32(&gguf, &mmap, &p("attn_norm.weight"))?), None, None, None, None, None)
                } else {
                    (
                        None,
                        Some(load_f32(&gguf, &mmap, &p("attn_q_inp_norm.weight"))?),
                        Some(load_f32(&gguf, &mmap, &p("attn_k_inp_norm.weight"))?),
                        Some(load_f32(&gguf, &mmap, &p("attn_v_inp_norm.weight"))?),
                        Some(QuantView::from_gguf(&gguf, &p("attn_k_conv_proj.weight"), d, k_conv * cfg.num_kv_heads)?),
                        Some(QuantView::from_gguf(&gguf, &p("attn_v_conv_proj.weight"), d, k_conv * cfg.num_kv_heads)?),
                    )
                };
            layers.push(QLayer {
                attn_res_query: if i > 0 { Some(load_f32(&gguf, &mmap, &p("attn_res_query.weight"))?) } else { None },
                attn_norm,
                attn_q_inp_norm,
                attn_k_inp_norm,
                attn_v_inp_norm,
                wq: QuantView::from_gguf(&gguf, &p("attn_q.weight"), d, q_dim)?,
                wk: QuantView::from_gguf(&gguf, &p("attn_k.weight"), d, kv_dim)?,
                wv: QuantView::from_gguf(&gguf, &p("attn_v.weight"), d, kv_dim)?,
                wo: QuantView::from_gguf(&gguf, &p("attn_output.weight"), q_dim, d)?,
                wqkv_gate: QuantView::from_gguf(&gguf, &p("attn_gate.weight"), d, q_dim)?,
                attn_k_conv: load_conv_weight(&gguf, &mmap, &p("attn_k_conv.weight"), k_conv, kv_dim)?,
                attn_v_conv: load_conv_weight(&gguf, &mmap, &p("attn_v_conv.weight"), k_conv, kv_dim)?,
                attn_k_conv_proj,
                attn_v_conv_proj,
                attn_post_conv: load_conv_weight(&gguf, &mmap, &p("attn_post_conv.weight"), k_conv, d)?,
                attn_q_clip: load_f32(&gguf, &mmap, &p("attn_q_clip.weight"))?,
                attn_rel_clip: load_f32(&gguf, &mmap, &p("attn_rel_clip.weight"))?,
                attn_sink_proj: QuantView::from_gguf(&gguf, &p("attn_sink_proj.weight"), d, cfg.num_attention_heads)?,
                attn_rel: QuantView::from_gguf(&gguf, &p("attn_rel.weight"), d, cfg.num_attention_heads * cfg.d_rel)?,
                attn_rel_bias: load_f32(&gguf, &mmap, &p("attn_rel_bias.weight"))?,
                ffn_res_query: load_f32(&gguf, &mmap, &p("ffn_res_query.weight"))?,
                ffn_norm: load_f32(&gguf, &mmap, &p("ffn_norm.weight"))?,
                ffn_gate_inp: QuantView::from_gguf(&gguf, &p("ffn_gate_inp.weight"), d, n_exp)?,
                ffn_exp_bias: load_f32_opt(&gguf, &mmap, &p("exp_probs_b.bias"))?,
                ffn_gate_up,
                ffn_gate_up_exp_bytes,
                ffn_gate_up_scale: load_f32_opt(&gguf, &mmap, &p("ffn_gate_up_exps.scale"))?,
                ffn_down,
                ffn_down_exp_bytes,
                ffn_down_scale: load_f32_opt(&gguf, &mmap, &p("ffn_down_exps.scale"))?,
                ffn_post_conv: load_conv_weight(&gguf, &mmap, &p("ffn_post_conv.weight"), k_conv, d)?,
            });
        }

        let mut loop_ctrls = Vec::with_capacity(cfg.core_end - cfg.core_start);
        for i in cfg.core_start..cfg.core_end {
            let p = |suffix: &str| format!("blk.{i}.{suffix}");
            let names = ["q", "k", "v", "ffn"];
            let mut ctrl_down: [Vec<f32>; 4] = Default::default();
            let mut ctrl_gain: [Vec<f32>; 4] = Default::default();
            let mut ctrl_forget: [Vec<f32>; 4] = Default::default();
            for (j, tag) in names.iter().enumerate() {
                ctrl_down[j] = load_f32(&gguf, &mmap, &p(&format!("loop_{tag}_ctrl_down.weight")))?;
                ctrl_gain[j] = load_f32(&gguf, &mmap, &p(&format!("loop_{tag}_ctrl_gain.weight")))?;
                ctrl_forget[j] = load_f32(&gguf, &mmap, &p(&format!("loop_{tag}_ctrl_forget.weight")))?;
            }
            loop_ctrls.push(QLoopCtrl {
                msg_query: load_f32(&gguf, &mmap, &p("loop_msg_query.weight"))?,
                ctrl_down,
                ctrl_gain,
                ctrl_forget,
            });
        }

        Ok(Self {
            cfg,
            gguf,
            mmap,
            tok_embd,
            tok_norm,
            layers,
            loop_ctrls,
            output_res_query,
            output_norm,
            output,
            #[cfg(feature = "rocm")]
            gpu: None,
        })
    }

    /// Upload all quantized matvec weights (except `token_embd`) to resident GPU VRAM.
    /// Returns total VRAM bytes allocated for weights + reusable scratch buffers.
    #[cfg(feature = "rocm")]
    pub fn enable_gpu(&mut self) -> Result<usize, String> {
        // Eagerly load quant_matvec.co before allocating 12+ GiB.
        quant_hip::QuantKernels::get().map_err(|e| format!("load quant kernels: {e}"))?;
        let c = &self.cfg;
        let d = c.hidden_size;
        let q_dim = c.num_attention_heads * c.head_dim;
        let kv_dim = c.num_kv_heads * c.head_dim;
        let rel_dim = c.num_attention_heads * c.d_rel;
        let dyn_dim = c.sconv_kernel_size * c.num_kv_heads;
        let n_exp = c.n_routed_experts;
        let top_k = c.num_experts_per_tok;
        let inter = c.intermediate_size;
        let mut total = 0usize;

        let mut glayers = Vec::with_capacity(self.layers.len());
        for (li, l) in self.layers.iter().enumerate() {
            let up_2d = |v: &QuantView, tot: &mut usize| upload_view(&self.mmap, v, v.n_rows * v.row_bytes, tot);
            let attn_k_conv_proj = match &l.attn_k_conv_proj {
                Some(v) => Some(up_2d(v, &mut total)?),
                None => None,
            };
            let attn_v_conv_proj = match &l.attn_v_conv_proj {
                Some(v) => Some(up_2d(v, &mut total)?),
                None => None,
            };
            let (nq, nk, nv) = if c.is_swa(li) {
                let n = l.attn_norm.as_deref().unwrap();
                (upload_f32_vec(n, &mut total)?, upload_f32_vec(n, &mut total)?, upload_f32_vec(n, &mut total)?)
            } else {
                (
                    upload_f32_vec(l.attn_q_inp_norm.as_deref().unwrap(), &mut total)?,
                    upload_f32_vec(l.attn_k_inp_norm.as_deref().unwrap(), &mut total)?,
                    upload_f32_vec(l.attn_v_inp_norm.as_deref().unwrap(), &mut total)?,
                )
            };
            let ffn_norm_buf = upload_f32_vec(&l.ffn_norm, &mut total)?;
            let attn_res_query = match &l.attn_res_query {
                Some(v) => Some(upload_f32_vec(v, &mut total)?),
                None => None,
            };
            let ffn_exp_bias = match &l.ffn_exp_bias {
                Some(v) => Some(upload_f32_vec(v, &mut total)?),
                None => None,
            };
            let ffn_gate_up_scale = match &l.ffn_gate_up_scale {
                Some(v) => Some(upload_f32_vec(v, &mut total)?),
                None => None,
            };
            let ffn_down_scale = match &l.ffn_down_scale {
                Some(v) => Some(upload_f32_vec(v, &mut total)?),
                None => None,
            };
            glayers.push(GpuLayerBufs {
                wq: up_2d(&l.wq, &mut total)?,
                wk: up_2d(&l.wk, &mut total)?,
                wv: up_2d(&l.wv, &mut total)?,
                wo: up_2d(&l.wo, &mut total)?,
                wqkv_gate: up_2d(&l.wqkv_gate, &mut total)?,
                attn_rel: up_2d(&l.attn_rel, &mut total)?,
                attn_sink_proj: up_2d(&l.attn_sink_proj, &mut total)?,
                attn_k_conv_proj,
                attn_v_conv_proj,
                attn_norm_q: nq,
                attn_norm_k: nk,
                attn_norm_v: nv,
                ffn_norm: ffn_norm_buf,
                ffn_gate_inp: up_2d(&l.ffn_gate_inp, &mut total)?,
                ffn_gate_up: upload_view(&self.mmap, &l.ffn_gate_up, n_exp * l.ffn_gate_up_exp_bytes, &mut total)?,
                ffn_down: upload_view(&self.mmap, &l.ffn_down, n_exp * l.ffn_down_exp_bytes, &mut total)?,
                attn_res_query,
                ffn_res_query: upload_f32_vec(&l.ffn_res_query, &mut total)?,
                attn_q_clip: upload_f32_vec(&l.attn_q_clip, &mut total)?,
                attn_rel_clip: upload_f32_vec(&l.attn_rel_clip, &mut total)?,
                attn_rel_bias: upload_f32_vec(&l.attn_rel_bias, &mut total)?,
                attn_k_conv: upload_f32_vec(&l.attn_k_conv, &mut total)?,
                attn_v_conv: upload_f32_vec(&l.attn_v_conv, &mut total)?,
                attn_post_conv: upload_f32_vec(&l.attn_post_conv, &mut total)?,
                ffn_post_conv: upload_f32_vec(&l.ffn_post_conv, &mut total)?,
                ffn_exp_bias,
                ffn_gate_up_scale,
                ffn_down_scale,
            });
        }
        let mut gloop_ctrls = Vec::with_capacity(self.loop_ctrls.len());
        for lc in &self.loop_ctrls {
            gloop_ctrls.push(GpuLoopCtrlBufs {
                msg_query: upload_f32_vec(&lc.msg_query, &mut total)?,
                down: [
                    upload_f32_vec(&lc.ctrl_down[0], &mut total)?,
                    upload_f32_vec(&lc.ctrl_down[1], &mut total)?,
                    upload_f32_vec(&lc.ctrl_down[2], &mut total)?,
                    upload_f32_vec(&lc.ctrl_down[3], &mut total)?,
                ],
                gain: [
                    upload_f32_vec(&lc.ctrl_gain[0], &mut total)?,
                    upload_f32_vec(&lc.ctrl_gain[1], &mut total)?,
                    upload_f32_vec(&lc.ctrl_gain[2], &mut total)?,
                    upload_f32_vec(&lc.ctrl_gain[3], &mut total)?,
                ],
                forget: [
                    upload_f32_vec(&lc.ctrl_forget[0], &mut total)?,
                    upload_f32_vec(&lc.ctrl_forget[1], &mut total)?,
                    upload_f32_vec(&lc.ctrl_forget[2], &mut total)?,
                    upload_f32_vec(&lc.ctrl_forget[3], &mut total)?,
                ],
            });
        }
        let output = upload_view(
            &self.mmap,
            &self.output,
            c.vocab_size_unpadded * self.output.row_bytes,
            &mut total,
        )?;
        let output_res_query = upload_f32_vec(&self.output_res_query, &mut total)?;
        let output_norm = upload_f32_vec(&self.output_norm, &mut total)?;

        let attn_proj_len = q_dim + kv_dim + kv_dim + rel_dim + c.num_attention_heads + q_dim + 2 * dyn_dim;
        let alloc_f32 = |n: usize, tot: &mut usize| -> Result<HipBuffer, String> {
            let b = n * 4;
            *tot += b;
            HipBuffer::new(b).map_err(|e| format!("hipMalloc scratch({b}): {e}"))
        };

        // Device-resident KV cache + short-conv history for zero-sync decode.
        let max_global_seq = 2048usize;
        let n_slots = c.virtual_layers();
        let need_past = c.sconv_kernel_size.saturating_sub(1).max(1);
        let mut slot_cap = Vec::with_capacity(n_slots);
        let mut k_caches = Vec::with_capacity(n_slots);
        let mut v_caches = Vec::with_capacity(n_slots);
        let mut k_conv_hist = Vec::with_capacity(n_slots);
        let mut v_conv_hist = Vec::with_capacity(n_slots);
        let mut attn_conv_hist = Vec::with_capacity(n_slots);
        let mut ffn_conv_hist = Vec::with_capacity(n_slots);
        for slot in 0..n_slots {
            let phys = c.phys_of_slot(slot);
            let cap = if c.is_swa(phys) { c.sliding_window_size } else { max_global_seq };
            slot_cap.push(cap);
            k_caches.push(alloc_f32(cap * kv_dim, &mut total)?);
            v_caches.push(alloc_f32(cap * kv_dim, &mut total)?);
            k_conv_hist.push(alloc_f32(need_past * kv_dim, &mut total)?);
            v_conv_hist.push(alloc_f32(need_past * kv_dim, &mut total)?);
            attn_conv_hist.push(alloc_f32(need_past * d, &mut total)?);
            ffn_conv_hist.push(alloc_f32(need_past * d, &mut total)?);
        }

        let max_blocks = 16usize;
        let max_taps = c.tap_layers.len().max(1);
        let scratch = GpuScratch {
            d_x: alloc_f32((3 * d).max(q_dim), &mut total)?,
            d_attn_proj: alloc_f32(attn_proj_len, &mut total)?,
            d_wo_out: alloc_f32(d, &mut total)?,
            d_router_out: alloc_f32(n_exp, &mut total)?,
            d_gu: alloc_f32(top_k * 2 * inter, &mut total)?,
            d_h: alloc_f32(top_k * inter, &mut total)?,
            d_moe_parts: alloc_f32(top_k * d, &mut total)?,
            d_moe_out: alloc_f32(d, &mut total)?,
            d_logits: alloc_f32(c.vocab_size_unpadded, &mut total)?,
            d_exp_ids: alloc_f32(top_k, &mut total)?,
            d_exp_sc_gu: alloc_f32(top_k, &mut total)?,
            d_exp_sc_dn: alloc_f32(top_k, &mut total)?,
            d_lc_in: alloc_f32(6 * d, &mut total)?,
            d_lc_norm: alloc_f32(2 * d, &mut total)?,
            d_lc_gate: alloc_f32(c.gate_rank, &mut total)?,
            d_lc_g: alloc_f32(d, &mut total)?,
            d_lc_f: alloc_f32(d, &mut total)?,
            d_lc_bl: alloc_f32(d, &mut total)?,
            d_cur: alloc_f32(d, &mut total)?,
            d_cur_next: alloc_f32(d, &mut total)?,
            d_inp_sa: alloc_f32(d, &mut total)?,
            d_ffn_inp: alloc_f32(d, &mut total)?,
            d_blocks: alloc_f32(max_blocks * d, &mut total)?,
            d_bank: alloc_f32(max_blocks * d, &mut total)?,
            d_prelude: alloc_f32(d, &mut total)?,
            d_bank_out: alloc_f32(d, &mut total)?,
            d_ar_out: alloc_f32(4 * d, &mut total)?,
            d_msgs: alloc_f32(4 * d, &mut total)?,
            d_k_conv_out: alloc_f32(kv_dim, &mut total)?,
            d_v_conv_out: alloc_f32(kv_dim, &mut total)?,
            d_attn_out: alloc_f32(q_dim, &mut total)?,
            d_attn_post: alloc_f32(d, &mut total)?,
            d_ffn_post: alloc_f32(d, &mut total)?,
            d_taps: alloc_f32(max_taps * d, &mut total)?,
            d_pos: alloc_f32(1, &mut total)?,
            graph_with_out: None,
            graph_tap_visits: Vec::new(),
            active_session_id: 0,
            active_pos: 0,
            h_x3: vec![0.0f32; 3 * d],
            h_lc_in: vec![0.0f32; 6 * d],
            h_attn_proj: vec![0.0f32; attn_proj_len],
            h_wo_out: vec![0.0f32; d],
            h_router_out: vec![0.0f32; n_exp],
            h_moe_out: vec![0.0f32; d],
            h_exp_id_bytes: vec![0u8; top_k * 4],
            h_exp_sc_gu: vec![0.0f32; top_k],
            h_exp_sc_dn: vec![0.0f32; top_k],
            h_taps: vec![0.0f32; max_taps * d],
        };

        self.gpu = Some(GpuState {
            layers: glayers,
            loop_ctrls: gloop_ctrls,
            output,
            output_res_query,
            output_norm,
            max_global_seq,
            slot_cap,
            k_caches,
            v_caches,
            k_conv_hist,
            v_conv_hist,
            attn_conv_hist,
            ffn_conv_hist,
            scratch: Mutex::new(scratch),
            vram_bytes: total,
        });
        Ok(total)
    }

    #[cfg(feature = "rocm")]
    pub fn gpu_vram_bytes(&self) -> Option<usize> {
        self.gpu.as_ref().map(|g| g.vram_bytes)
    }

    fn run_layer(
        &self,
        slot_state: &mut crate::inkling2::Inkling2SlotState,
        phys: usize,
        pos: usize,
        cur_in: &[f32],
        blocks: &mut Vec<Vec<f32>>,
        messages: Option<&[Vec<f32>]>,
        ctrl: Option<&QLoopCtrl>,
    ) -> Vec<f32> {
        let c = &self.cfg;
        let d = c.hidden_size;
        let l = &self.layers[phys];
        let is_swa = c.is_swa(phys);
        let q_dim = c.num_attention_heads * c.head_dim;
        let kv_dim = c.num_kv_heads * c.head_dim;
        let tau = if !is_swa {
            let ratio = ((pos + 1) as f32 / c.log_scale_floor.max(1) as f32).max(1.0);
            1.0 + c.log_scale_alpha * ratio.ln()
        } else {
            1.0
        };

        let inp_sa = cur_in.to_vec();
        let mut inputs = match &l.attn_res_query {
            Some(rq) => {
                let nq = if is_swa { 1 } else { 3 };
                let mixed = attn_res_mix(blocks, cur_in, rq, nq, d, c.rms_norm_eps);
                if is_swa {
                    [mixed[0].clone(), mixed[0].clone(), mixed[0].clone()]
                } else {
                    [mixed[0].clone(), mixed[1].clone(), mixed[2].clone()]
                }
            }
            None => [inp_sa.clone(), inp_sa.clone(), inp_sa.clone()],
        };
        if let (Some(msgs), Some(lc)) = (messages, ctrl) {
            for j in 0..3 {
                inputs[j] = loop_control(
                    &inputs[j],
                    &msgs[j],
                    &lc.ctrl_down[j],
                    &lc.ctrl_gain[j],
                    &lc.ctrl_forget[j],
                    c.gate_rank,
                    c.rms_norm_eps,
                );
            }
        }
        let normed: [Vec<f32>; 3] = if is_swa && messages.is_some() {
            let w = l.attn_norm.as_deref();
            [
                rms_norm_vec(&inputs[0], w, c.rms_norm_eps),
                rms_norm_vec(&inputs[1], w, c.rms_norm_eps),
                rms_norm_vec(&inputs[2], w, c.rms_norm_eps),
            ]
        } else if is_swa {
            let n0 = rms_norm_vec(&inputs[0], l.attn_norm.as_deref(), c.rms_norm_eps);
            [n0.clone(), n0.clone(), n0]
        } else {
            [
                rms_norm_vec(&inputs[0], l.attn_q_inp_norm.as_deref(), c.rms_norm_eps),
                rms_norm_vec(&inputs[1], l.attn_k_inp_norm.as_deref(), c.rms_norm_eps),
                rms_norm_vec(&inputs[2], l.attn_v_inp_norm.as_deref(), c.rms_norm_eps),
            ]
        };

        let q_raw = l.wq.matvec(&self.mmap, &normed[0]);
        let trace = std::env::var_os("INKLING_TRACE").is_some();
        let dbg_n = |tag: &str, v: &[f32]| {
            if trace {
                let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
                let nf = v.iter().filter(|x| !x.is_finite()).count();
                let mx = v.iter().copied().fold(0.0f32, |a, b| a.max(b.abs()));
                eprintln!("  [p{phys}@{pos}] {tag:10} norm={n:10.3} max={mx:10.3} nonfin={nf}");
            }
        };
        if trace {
            dbg_n("in", cur_in);
            dbg_n("norm0", &normed[0]);
            dbg_n("q_raw", &q_raw);
        }
        let k_dyn = l.attn_k_conv_proj.map(|v| v.matvec(&self.mmap, &normed[1]));
        let v_dyn = l.attn_v_conv_proj.map(|v| v.matvec(&self.mmap, &normed[2]));
        let k_raw = causal_short_conv_step(
            &l.wk.matvec(&self.mmap, &normed[1]),
            &l.attn_k_conv,
            k_dyn.as_deref(),
            &mut slot_state.k_conv_hist,
            c.sconv_kernel_size,
        );
        let v_raw = causal_short_conv_step(
            &l.wv.matvec(&self.mmap, &normed[2]),
            &l.attn_v_conv,
            v_dyn.as_deref(),
            &mut slot_state.v_conv_hist,
            c.sconv_kernel_size,
        );
        if trace {
            if let Some(ref kd) = k_dyn { dbg_n("k_dyn", kd); }
            dbg_n("k_raw", &k_raw);
            dbg_n("v_raw", &v_raw);
        }
        let r_raw = l.attn_rel.matvec(&self.mmap, &normed[0]);
        let sinks = l.attn_sink_proj.matvec(&self.mmap, &normed[0]);

        let mut q_heads = vec![0.0f32; q_dim];
        for h in 0..c.num_attention_heads {
            let hs = h * c.head_dim;
            let mut qh = l2_clip_vec(&q_raw[hs..hs + c.head_dim], Some(&l.attn_q_clip[hs..hs + c.head_dim]), c.qk_l2_clip);
            if !is_swa {
                for v in &mut qh { *v *= tau; }
            }
            q_heads[hs..hs + c.head_dim].copy_from_slice(&qh);
        }
        let mut k_heads = vec![0.0f32; kv_dim];
        let mut v_heads = vec![0.0f32; kv_dim];
        for kh in 0..c.num_kv_heads {
            let hs = kh * c.head_dim;
            let ksl = l2_clip_vec(&k_raw[hs..hs + c.head_dim], None, c.qk_l2_clip);
            let vsl = rms_norm_vec(&v_raw[hs..hs + c.head_dim], None, c.rms_norm_eps);
            k_heads[hs..hs + c.head_dim].copy_from_slice(&ksl);
            v_heads[hs..hs + c.head_dim].copy_from_slice(&vsl);
        }
        slot_state.k_cache.push(k_heads);
        slot_state.v_cache.push(v_heads);

        let gqa = c.num_attention_heads / c.num_kv_heads;
        let inv_sqrt_hd = 1.0 / (c.head_dim as f32).sqrt();
        let t_end = slot_state.k_cache.len();
        let t_start = if is_swa { t_end.saturating_sub(c.sliding_window_size) } else { 0 };
        let rel_rows = l.attn_rel_bias.len() / c.d_rel;
        let mut attn_out = vec![0.0f32; q_dim];
        for h in 0..c.num_attention_heads {
            let kh = h / gqa;
            let qh = &q_heads[h * c.head_dim..(h + 1) * c.head_dim];
            let rs = h * c.d_rel;
            let mut rh = l2_clip_vec(&r_raw[rs..rs + c.d_rel], Some(&l.attn_rel_clip[rs..rs + c.d_rel]), c.rel_l2_clip);
            if !is_swa {
                for v in &mut rh { *v *= tau; }
            }
            let sink_t = sinks[h];
            let mut logits = Vec::with_capacity(t_end - t_start + 1);
            for t in t_start..t_end {
                let kvec = &slot_state.k_cache[t][kh * c.head_dim..(kh + 1) * c.head_dim];
                let dist = (t_end - 1 - t).min(rel_rows.saturating_sub(1));
                let rel_b = dot_f32(&l.attn_rel_bias[dist * c.d_rel..(dist + 1) * c.d_rel], &rh);
                logits.push(dot_f32(qh, kvec) * inv_sqrt_hd + rel_b - sink_t);
            }
            logits.push(0.0);
            let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for v in &mut logits {
                *v = (*v - max_l).exp();
                sum += *v;
            }
            let inv_s = 1.0 / sum.max(1e-12);
            let out_h = &mut attn_out[h * c.head_dim..(h + 1) * c.head_dim];
            for (idx, t) in (t_start..t_end).enumerate() {
                let w = logits[idx] * inv_s;
                let vvec = &slot_state.v_cache[t][kh * c.head_dim..(kh + 1) * c.head_dim];
                for j in 0..c.head_dim {
                    out_h[j] += w * vvec[j];
                }
            }
        }

        let gate = l.wqkv_gate.matvec(&self.mmap, &normed[0]);
        for i in 0..q_dim {
            attn_out[i] *= sigmoid(gate[i]);
        }
        let attn_proj = causal_short_conv_step(
            &l.wo.matvec(&self.mmap, &attn_out),
            &l.attn_post_conv,
            None,
            &mut slot_state.attn_conv_hist,
            c.sconv_kernel_size,
        );

        dbg_n("attn_proj", &attn_proj);
        let mut cur = attn_proj;
        if phys % c.attn_res_block_size == 0 {
            blocks.push(inp_sa);
        } else {
            for i in 0..d { cur[i] += inp_sa[i]; }
        }

        let ffn_inp = cur.clone();
        let mut ffn_x = attn_res_mix(blocks, &cur, &l.ffn_res_query, 1, d, c.rms_norm_eps).pop().unwrap();
        if let (Some(msgs), Some(lc)) = (messages, ctrl) {
            ffn_x = loop_control(
                &ffn_x,
                &msgs[3],
                &lc.ctrl_down[3],
                &lc.ctrl_gain[3],
                &lc.ctrl_forget[3],
                c.gate_rank,
                c.rms_norm_eps,
            );
        }
        let ffn_n = rms_norm_vec(&ffn_x, Some(&l.ffn_norm), c.rms_norm_eps);

        // Sparse MoE (only touches the 8 active experts in the mmap!)
        let mut raw = l.ffn_gate_inp.matvec(&self.mmap, &ffn_n);
        let mut scores = vec![0.0f32; c.n_routed_experts];
        for i in 0..c.n_routed_experts {
            let bias = l.ffn_exp_bias.as_deref().map_or(0.0, |b| b[i]);
            scores[i] = sigmoid(raw[i] + bias);
            raw[i] = sigmoid(raw[i]);
        }
        let mut order: Vec<usize> = (0..c.n_routed_experts).collect();
        order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
        order.truncate(c.num_experts_per_tok);
        let w_sum: f32 = order.iter().map(|&e| raw[e]).sum::<f32>().max(1e-20);

        let mut moe_out = vec![0.0f32; d];
        for e in order {
            let wt = (raw[e] / w_sum) * c.route_scale;
            let gu_scale = l.ffn_gate_up_scale.as_deref().map_or(1.0, |s| s[e]);
            let dn_scale = l.ffn_down_scale.as_deref().map_or(1.0, |s| s[e]);
            let gu_off = l.ffn_gate_up.file_offset + e * l.ffn_gate_up_exp_bytes;
            let gu = l.ffn_gate_up.matvec_offset_rows(&self.mmap, gu_off, 2 * c.intermediate_size, &ffn_n);
            let mut h = vec![0.0f32; c.intermediate_size];
            for i in 0..c.intermediate_size {
                let g_raw = gu[i] * gu_scale;
                let u_raw = gu[c.intermediate_size + i] * gu_scale;
                let act = c.mlp_gate_softcap * (g_raw / c.mlp_gate_softcap).tanh() * sigmoid(g_raw);
                let u = c.mlp_up_softcap * (u_raw / c.mlp_up_softcap).tanh();
                h[i] = act * u;
            }
            let dn_off = l.ffn_down.file_offset + e * l.ffn_down_exp_bytes;
            let down = l.ffn_down.matvec_offset_rows(&self.mmap, dn_off, d, &h);
            if trace {
                let gu_nf = gu.iter().filter(|x| !x.is_finite()).count();
                let dn_nf = down.iter().filter(|x| !x.is_finite()).count();
                if gu_nf > 0 || dn_nf > 0 {
                    eprintln!("  [p{phys}@{pos}] exp={e} gu_dt={:?} gu_sc={gu_scale} gu_nf={gu_nf} dn_dt={:?} dn_sc={dn_scale} dn_nf={dn_nf}",
                        l.ffn_gate_up.dtype, l.ffn_down.dtype);
                }
            }
            for i in 0..d {
                moe_out[i] += wt * down[i] * dn_scale;
            }
        }
        dbg_n("ffn_n", &ffn_n);
        dbg_n("moe_out", &moe_out);

        let ffn_conv = causal_short_conv_step(
            &moe_out,
            &l.ffn_post_conv,
            None,
            &mut slot_state.ffn_conv_hist,
            c.sconv_kernel_size,
        );
        let mut out = vec![0.0f32; d];
        for i in 0..d { out[i] = ffn_inp[i] + ffn_conv[i]; }
        out
    }

    /// Run one token through all 48 virtual layers and return `(unpadded_logits, residual_taps)`.
    pub fn forward_step_with_taps(
        &self,
        state: &mut Inkling2LoopState,
        token_id: u32,
    ) -> (Vec<f32>, Vec<(usize, Vec<f32>)>) {
        let c = &self.cfg;
        let d = c.hidden_size;
        let pos = state.pos;
        let tok = (token_id as usize).min(c.vocab_size_padded.saturating_sub(1));
        let emb = self.tok_embd.read_row(&self.mmap, tok);
        let mut cur = rms_norm_vec(&emb, Some(&self.tok_norm), c.rms_norm_eps);
        let mut blocks: Vec<Vec<f32>> = Vec::new();
        let mut taps = Vec::new();
        let mut visit = 0usize;

        for phys in 0..c.core_start {
            if c.tap_layers.contains(&visit) { taps.push((visit, cur.clone())); }
            visit += 1;
            cur = self.run_layer(&mut state.slots[phys], phys, pos, &cur, &mut blocks, None, None);
        }

        let prelude = cur.clone();
        let prelude_blocks = blocks.clone();
        for pass in 0..c.num_passes {
            let mut bank: Vec<Vec<f32>> = Vec::new();
            let mut bank_out: Vec<f32> = Vec::new();
            if pass > 0 {
                let skip = prelude_blocks.len() + 1;
                if blocks.len() > skip {
                    bank = blocks[skip..].to_vec();
                }
                bank_out = cur.clone();
                cur = prelude.clone();
                blocks = prelude_blocks.clone();
            }
            for phys in c.core_start..c.core_end {
                let slot = if pass == 0 {
                    phys
                } else {
                    c.num_hidden_layers + (pass - 1) * (c.core_end - c.core_start) + (phys - c.core_start)
                };
                if c.tap_layers.contains(&visit) { taps.push((visit, cur.clone())); }
                visit += 1;
                if pass == 0 {
                    cur = self.run_layer(&mut state.slots[slot], phys, pos, &cur, &mut blocks, None, None);
                } else {
                    let lc = &self.loop_ctrls[phys - c.core_start];
                    let msgs = attn_res_mix(&bank, &bank_out, &lc.msg_query, 4, d, c.rms_norm_eps);
                    cur = self.run_layer(
                        &mut state.slots[slot],
                        phys,
                        pos,
                        &cur,
                        &mut blocks,
                        Some(&msgs),
                        Some(lc),
                    );
                }
            }
        }

        for phys in c.core_end..c.num_hidden_layers {
            if c.tap_layers.contains(&visit) { taps.push((visit, cur.clone())); }
            visit += 1;
            cur = self.run_layer(&mut state.slots[phys], phys, pos, &cur, &mut blocks, None, None);
        }

        let mixed = attn_res_mix(&blocks, &cur, &self.output_res_query, 1, d, c.rms_norm_eps).pop().unwrap();
        let h_final = rms_norm_vec(&mixed, Some(&self.output_norm), c.rms_norm_eps);
        if c.tap_layers.contains(&visit) { taps.push((visit, h_final.clone())); }

        let mut logits = self.output.matvec_offset_rows(&self.mmap, self.output.file_offset, c.vocab_size_unpadded, &h_final);
        if c.final_logit_softcapping > 0.0 {
            let cap = c.final_logit_softcapping;
            for v in &mut logits { *v = cap * (*v / cap).tanh(); }
        }
        state.pos += 1;
        (logits, taps)
    }

    #[cfg(feature = "rocm")]
    fn run_layer_gpu(
        &self,
        gpu: &GpuState,
        slot_state: &mut crate::inkling2::Inkling2SlotState,
        phys: usize,
        pos: usize,
        cur_in: &[f32],
        blocks: &mut Vec<Vec<f32>>,
        messages: Option<&[Vec<f32>]>,
        ctrl_idx: Option<usize>,
        mut prof: Option<&mut GpuProfile>,
    ) -> Result<Vec<f32>, String> {
        let tp = if prof.is_some() { Some(std::time::Instant::now()) } else { None };
        let mut mark = |field: fn(&mut GpuProfile) -> &mut u64, t_prev: &mut Option<std::time::Instant>| {
            if let (Some(p), Some(tp0)) = (prof.as_deref_mut(), t_prev.as_mut()) {
                let now = std::time::Instant::now();
                *field(p) += (now - *tp0).as_micros() as u64;
                *tp0 = now;
            }
        };
        let mut t_cur = tp;
        let c = &self.cfg;
        let d = c.hidden_size;
        let l = &self.layers[phys];
        let gl = &gpu.layers[phys];
        let is_swa = c.is_swa(phys);
        let q_dim = c.num_attention_heads * c.head_dim;
        let kv_dim = c.num_kv_heads * c.head_dim;
        let rel_dim = c.num_attention_heads * c.d_rel;
        let dyn_dim = c.sconv_kernel_size * c.num_kv_heads;
        let tau = if !is_swa {
            let ratio = ((pos + 1) as f32 / c.log_scale_floor.max(1) as f32).max(1.0);
            1.0 + c.log_scale_alpha * ratio.ln()
        } else {
            1.0
        };

        let inp_sa = cur_in.to_vec();
        let inputs = match &l.attn_res_query {
            Some(rq) => {
                let nq = if is_swa { 1 } else { 3 };
                let mixed = attn_res_mix(blocks, cur_in, rq, nq, d, c.rms_norm_eps);
                if is_swa {
                    [mixed[0].clone(), mixed[0].clone(), mixed[0].clone()]
                } else {
                    [mixed[0].clone(), mixed[1].clone(), mixed[2].clone()]
                }
            }
            None => [inp_sa.clone(), inp_sa.clone(), inp_sa.clone()],
        };

        mark(|p| &mut p.attn_res_loop_us, &mut t_cur);

        let mut sc_guard = gpu.scratch.lock().map_err(|_| "gpu scratch mutex poisoned".to_string())?;
        let sc = &mut *sc_guard;
        let map_e = |e: modgrad_device::backend::BackendError| e.to_string();

        // Batch 1: upload inputs (+ loop msgs on pass > 0), run GPU loop_control + rms_norm if looped,
        // then launch all attention projections back-to-back with ONE D2H readback.
        if let (Some(msgs), Some(cidx)) = (messages, ctrl_idx) {
            let glc = &gpu.loop_ctrls[cidx];
            for j in 0..3 {
                sc.h_lc_in[j * 2 * d..(j * 2 + 1) * d].copy_from_slice(&inputs[j]);
                sc.h_lc_in[(j * 2 + 1) * d..(j * 2 + 2) * d].copy_from_slice(&msgs[j]);
            }
            sc.d_lc_in.copy_from_host(&sc.h_lc_in).map_err(map_e)?;
            let norms = [&gl.attn_norm_q, &gl.attn_norm_k, &gl.attn_norm_v];
            unsafe {
                for j in 0..3 {
                    let cur_p = sc.d_lc_in.f32_at(j * 2 * d) as *const _;
                    let msg_p = sc.d_lc_in.f32_at((j * 2 + 1) * d) as *const _;
                    quant_hip::launch_rms_norm_batch(cur_p, std::ptr::null(), sc.d_lc_norm.device_ptr(), 2, d, c.rms_norm_eps).map_err(map_e)?;
                    quant_hip::launch_matvec(GgmlType::F32, glc.down[j].device_ptr(), 0, sc.d_lc_norm.device_ptr(), sc.d_lc_gate.device_ptr(), c.gate_rank, 2 * d, 1.0, false).map_err(map_e)?;
                    quant_hip::launch_matvec(GgmlType::F32, glc.gain[j].device_ptr(), 0, sc.d_lc_gate.device_ptr(), sc.d_lc_g.device_ptr(), d, c.gate_rank, 1.0, false).map_err(map_e)?;
                    quant_hip::launch_matvec(GgmlType::F32, glc.forget[j].device_ptr(), 0, sc.d_lc_gate.device_ptr(), sc.d_lc_f.device_ptr(), d, c.gate_rank, 1.0, false).map_err(map_e)?;
                    quant_hip::launch_loop_blend(cur_p, msg_p, sc.d_lc_g.device_ptr(), sc.d_lc_f.device_ptr(), sc.d_lc_bl.device_ptr(), d).map_err(map_e)?;
                    quant_hip::launch_rms_norm_batch(sc.d_lc_bl.device_ptr(), norms[j].device_ptr(), sc.d_x.f32_at(j * d) as *mut _, 1, d, c.rms_norm_eps).map_err(map_e)?;
                }
            }
        } else {
            sc.h_x3[0..d].copy_from_slice(&inputs[0]);
            sc.h_x3[d..2 * d].copy_from_slice(&inputs[1]);
            sc.h_x3[2 * d..3 * d].copy_from_slice(&inputs[2]);
            sc.d_lc_in.copy_from_host(&sc.h_x3).map_err(map_e)?;
            unsafe {
                quant_hip::launch_rms_norm_batch(sc.d_lc_in.f32_at(0) as *const _, gl.attn_norm_q.device_ptr(), sc.d_x.f32_at(0) as *mut _, 1, d, c.rms_norm_eps).map_err(map_e)?;
                quant_hip::launch_rms_norm_batch(sc.d_lc_in.f32_at(d) as *const _, gl.attn_norm_k.device_ptr(), sc.d_x.f32_at(d) as *mut _, 1, d, c.rms_norm_eps).map_err(map_e)?;
                quant_hip::launch_rms_norm_batch(sc.d_lc_in.f32_at(2 * d) as *const _, gl.attn_norm_v.device_ptr(), sc.d_x.f32_at(2 * d) as *mut _, 1, d, c.rms_norm_eps).map_err(map_e)?;
            }
        }

        let x0 = sc.d_x.f32_at(0) as *const std::os::raw::c_void;
        let x1 = sc.d_x.f32_at(d) as *const std::os::raw::c_void;
        let x2 = sc.d_x.f32_at(2 * d) as *const std::os::raw::c_void;
        let mut off = 0usize;
        let off_q = off; off += q_dim;
        let off_k = off; off += kv_dim;
        let off_v = off; off += kv_dim;
        let off_rel = off; off += rel_dim;
        let off_sink = off; off += c.num_attention_heads;
        let off_gate = off; off += q_dim;
        let off_kdyn = off;
        let off_vdyn = off + dyn_dim;
        let total_attn = if is_swa { off } else { off + 2 * dyn_dim };

        unsafe {
            quant_hip::launch_matvec(l.wq.dtype, gl.wq.device_ptr(), 0, x0, sc.d_attn_proj.f32_at(off_q) as *mut _, q_dim, d, 1.0, false).map_err(map_e)?;
            quant_hip::launch_matvec(l.wk.dtype, gl.wk.device_ptr(), 0, x1, sc.d_attn_proj.f32_at(off_k) as *mut _, kv_dim, d, 1.0, false).map_err(map_e)?;
            quant_hip::launch_matvec(l.wv.dtype, gl.wv.device_ptr(), 0, x2, sc.d_attn_proj.f32_at(off_v) as *mut _, kv_dim, d, 1.0, false).map_err(map_e)?;
            quant_hip::launch_matvec(l.attn_rel.dtype, gl.attn_rel.device_ptr(), 0, x0, sc.d_attn_proj.f32_at(off_rel) as *mut _, rel_dim, d, 1.0, false).map_err(map_e)?;
            quant_hip::launch_matvec(l.attn_sink_proj.dtype, gl.attn_sink_proj.device_ptr(), 0, x0, sc.d_attn_proj.f32_at(off_sink) as *mut _, c.num_attention_heads, d, 1.0, false).map_err(map_e)?;
            quant_hip::launch_matvec(l.wqkv_gate.dtype, gl.wqkv_gate.device_ptr(), 0, x0, sc.d_attn_proj.f32_at(off_gate) as *mut _, q_dim, d, 1.0, false).map_err(map_e)?;
            if !is_swa {
                let kp = l.attn_k_conv_proj.unwrap();
                let vp = l.attn_v_conv_proj.unwrap();
                let gkp = gl.attn_k_conv_proj.as_ref().unwrap();
                let gvp = gl.attn_v_conv_proj.as_ref().unwrap();
                quant_hip::launch_matvec(kp.dtype, gkp.device_ptr(), 0, x1, sc.d_attn_proj.f32_at(off_kdyn) as *mut _, dyn_dim, d, 1.0, false).map_err(map_e)?;
                quant_hip::launch_matvec(vp.dtype, gvp.device_ptr(), 0, x2, sc.d_attn_proj.f32_at(off_vdyn) as *mut _, dyn_dim, d, 1.0, false).map_err(map_e)?;
            }
        }
        sc.d_attn_proj.copy_to_host(&mut sc.h_attn_proj[..total_attn]).map_err(map_e)?;
        mark(|p| &mut p.attn_proj_us, &mut t_cur);

        let q_raw = &sc.h_attn_proj[off_q..off_q + q_dim];
        let k_proj = &sc.h_attn_proj[off_k..off_k + kv_dim];
        let v_proj = &sc.h_attn_proj[off_v..off_v + kv_dim];
        let r_raw = &sc.h_attn_proj[off_rel..off_rel + rel_dim];
        let sinks = &sc.h_attn_proj[off_sink..off_sink + c.num_attention_heads];
        let gate = &sc.h_attn_proj[off_gate..off_gate + q_dim];
        let k_dyn = if is_swa { None } else { Some(&sc.h_attn_proj[off_kdyn..off_kdyn + dyn_dim]) };
        let v_dyn = if is_swa { None } else { Some(&sc.h_attn_proj[off_vdyn..off_vdyn + dyn_dim]) };

        let k_raw = causal_short_conv_step(k_proj, &l.attn_k_conv, k_dyn, &mut slot_state.k_conv_hist, c.sconv_kernel_size);
        let v_raw = causal_short_conv_step(v_proj, &l.attn_v_conv, v_dyn, &mut slot_state.v_conv_hist, c.sconv_kernel_size);

        let mut q_heads = vec![0.0f32; q_dim];
        for h in 0..c.num_attention_heads {
            let hs = h * c.head_dim;
            let mut qh = l2_clip_vec(&q_raw[hs..hs + c.head_dim], Some(&l.attn_q_clip[hs..hs + c.head_dim]), c.qk_l2_clip);
            if !is_swa {
                for v in &mut qh { *v *= tau; }
            }
            q_heads[hs..hs + c.head_dim].copy_from_slice(&qh);
        }
        let mut k_heads = vec![0.0f32; kv_dim];
        let mut v_heads = vec![0.0f32; kv_dim];
        for kh in 0..c.num_kv_heads {
            let hs = kh * c.head_dim;
            let ksl = l2_clip_vec(&k_raw[hs..hs + c.head_dim], None, c.qk_l2_clip);
            let vsl = rms_norm_vec(&v_raw[hs..hs + c.head_dim], None, c.rms_norm_eps);
            k_heads[hs..hs + c.head_dim].copy_from_slice(&ksl);
            v_heads[hs..hs + c.head_dim].copy_from_slice(&vsl);
        }
        slot_state.k_cache.push(k_heads);
        slot_state.v_cache.push(v_heads);

        let gqa = c.num_attention_heads / c.num_kv_heads;
        let inv_sqrt_hd = 1.0 / (c.head_dim as f32).sqrt();
        let t_end = slot_state.k_cache.len();
        let t_start = if is_swa { t_end.saturating_sub(c.sliding_window_size) } else { 0 };
        let rel_rows = l.attn_rel_bias.len() / c.d_rel;
        let mut attn_out = vec![0.0f32; q_dim];
        for h in 0..c.num_attention_heads {
            let kh = h / gqa;
            let qh = &q_heads[h * c.head_dim..(h + 1) * c.head_dim];
            let rs = h * c.d_rel;
            let mut rh = l2_clip_vec(&r_raw[rs..rs + c.d_rel], Some(&l.attn_rel_clip[rs..rs + c.d_rel]), c.rel_l2_clip);
            if !is_swa {
                for v in &mut rh { *v *= tau; }
            }
            let sink_t = sinks[h];
            let mut logits = Vec::with_capacity(t_end - t_start + 1);
            for t in t_start..t_end {
                let kvec = &slot_state.k_cache[t][kh * c.head_dim..(kh + 1) * c.head_dim];
                let dist = (t_end - 1 - t).min(rel_rows.saturating_sub(1));
                let rel_b = dot_f32(&l.attn_rel_bias[dist * c.d_rel..(dist + 1) * c.d_rel], &rh);
                logits.push(dot_f32(qh, kvec) * inv_sqrt_hd + rel_b - sink_t);
            }
            logits.push(0.0);
            let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for v in &mut logits {
                *v = (*v - max_l).exp();
                sum += *v;
            }
            let inv_s = 1.0 / sum.max(1e-12);
            let out_h = &mut attn_out[h * c.head_dim..(h + 1) * c.head_dim];
            for (idx, t) in (t_start..t_end).enumerate() {
                let w = logits[idx] * inv_s;
                let vvec = &slot_state.v_cache[t][kh * c.head_dim..(kh + 1) * c.head_dim];
                for j in 0..c.head_dim {
                    out_h[j] += w * vvec[j];
                }
            }
        }
        for i in 0..q_dim {
            attn_out[i] *= sigmoid(gate[i]);
        }
        mark(|p| &mut p.sconv_gqa_us, &mut t_cur);

        // Batch 2: wo projection
        sc.d_x.copy_from_host(&attn_out).map_err(map_e)?;
        unsafe {
            quant_hip::launch_matvec(l.wo.dtype, gl.wo.device_ptr(), 0, sc.d_x.device_ptr(), sc.d_wo_out.device_ptr(), d, q_dim, 1.0, false).map_err(map_e)?;
        }
        sc.d_wo_out.copy_to_host(&mut sc.h_wo_out).map_err(map_e)?;
        mark(|p| &mut p.wo_us, &mut t_cur);
        let attn_proj = causal_short_conv_step(
            &sc.h_wo_out,
            &l.attn_post_conv,
            None,
            &mut slot_state.attn_conv_hist,
            c.sconv_kernel_size,
        );

        let mut cur = attn_proj;
        if phys % c.attn_res_block_size == 0 {
            blocks.push(inp_sa);
        } else {
            for i in 0..d { cur[i] += inp_sa[i]; }
        }

        let ffn_inp = cur.clone();
        let ffn_x = attn_res_mix(blocks, &cur, &l.ffn_res_query, 1, d, c.rms_norm_eps).pop().unwrap();
        mark(|p| &mut p.ffn_res_loop_us, &mut t_cur);

        // Batch 3: optional GPU loop_control + rms_norm -> router -> ONE readback
        if let (Some(msgs), Some(cidx)) = (messages, ctrl_idx) {
            let glc = &gpu.loop_ctrls[cidx];
            sc.h_lc_in[0..d].copy_from_slice(&ffn_x);
            sc.h_lc_in[d..2 * d].copy_from_slice(&msgs[3]);
            sc.d_lc_in.copy_from_host(&sc.h_lc_in[..2 * d]).map_err(map_e)?;
            unsafe {
                let cur_p = sc.d_lc_in.f32_at(0) as *const _;
                let msg_p = sc.d_lc_in.f32_at(d) as *const _;
                quant_hip::launch_rms_norm_batch(cur_p, std::ptr::null(), sc.d_lc_norm.device_ptr(), 2, d, c.rms_norm_eps).map_err(map_e)?;
                quant_hip::launch_matvec(GgmlType::F32, glc.down[3].device_ptr(), 0, sc.d_lc_norm.device_ptr(), sc.d_lc_gate.device_ptr(), c.gate_rank, 2 * d, 1.0, false).map_err(map_e)?;
                quant_hip::launch_matvec(GgmlType::F32, glc.gain[3].device_ptr(), 0, sc.d_lc_gate.device_ptr(), sc.d_lc_g.device_ptr(), d, c.gate_rank, 1.0, false).map_err(map_e)?;
                quant_hip::launch_matvec(GgmlType::F32, glc.forget[3].device_ptr(), 0, sc.d_lc_gate.device_ptr(), sc.d_lc_f.device_ptr(), d, c.gate_rank, 1.0, false).map_err(map_e)?;
                quant_hip::launch_loop_blend(cur_p, msg_p, sc.d_lc_g.device_ptr(), sc.d_lc_f.device_ptr(), sc.d_lc_bl.device_ptr(), d).map_err(map_e)?;
                quant_hip::launch_rms_norm_batch(sc.d_lc_bl.device_ptr(), gl.ffn_norm.device_ptr(), sc.d_x.device_ptr(), 1, d, c.rms_norm_eps).map_err(map_e)?;
            }
        } else {
            sc.d_lc_in.copy_from_host(&ffn_x).map_err(map_e)?;
            unsafe {
                quant_hip::launch_rms_norm_batch(sc.d_lc_in.device_ptr(), gl.ffn_norm.device_ptr(), sc.d_x.device_ptr(), 1, d, c.rms_norm_eps).map_err(map_e)?;
            }
        }
        unsafe {
            quant_hip::launch_matvec(
                l.ffn_gate_inp.dtype,
                gl.ffn_gate_inp.device_ptr(),
                0,
                sc.d_x.device_ptr(),
                sc.d_router_out.device_ptr(),
                c.n_routed_experts,
                d,
                1.0,
                false,
            ).map_err(map_e)?;
        }
        sc.d_router_out.copy_to_host(&mut sc.h_router_out).map_err(map_e)?;
        mark(|p| &mut p.router_us, &mut t_cur);

        let mut raw = sc.h_router_out.clone();
        let mut scores = vec![0.0f32; c.n_routed_experts];
        for i in 0..c.n_routed_experts {
            let bias = l.ffn_exp_bias.as_deref().map_or(0.0, |b| b[i]);
            scores[i] = sigmoid(raw[i] + bias);
            raw[i] = sigmoid(raw[i]);
        }
        let mut order: Vec<usize> = (0..c.n_routed_experts).collect();
        order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
        order.truncate(c.num_experts_per_tok);
        let w_sum: f32 = order.iter().map(|&e| raw[e]).sum::<f32>().max(1e-20);

        let top_k = order.len();
        let inter = c.intermediate_size;
        for (k, &e) in order.iter().enumerate() {
            sc.h_exp_id_bytes[k * 4..(k + 1) * 4].copy_from_slice(&(e as i32).to_le_bytes());
            sc.h_exp_sc_gu[k] = l.ffn_gate_up_scale.as_deref().map_or(1.0, |s| s[e]);
            let wt = (raw[e] / w_sum) * c.route_scale;
            sc.h_exp_sc_dn[k] = wt * l.ffn_down_scale.as_deref().map_or(1.0, |s| s[e]);
        }
        sc.d_exp_ids.copy_from_host_bytes(&sc.h_exp_id_bytes[..top_k * 4]).map_err(map_e)?;
        sc.d_exp_sc_gu.copy_from_host(&sc.h_exp_sc_gu[..top_k]).map_err(map_e)?;
        sc.d_exp_sc_dn.copy_from_host(&sc.h_exp_sc_dn[..top_k]).map_err(map_e)?;
        unsafe {
            quant_hip::launch_matvec_moe(
                l.ffn_gate_up.dtype,
                gl.ffn_gate_up.device_ptr(),
                l.ffn_gate_up_exp_bytes as u64,
                sc.d_exp_ids.device_ptr(),
                sc.d_exp_sc_gu.device_ptr(),
                sc.d_x.device_ptr(),
                0,
                sc.d_gu.device_ptr(),
                top_k,
                2 * inter,
                d,
            ).map_err(map_e)?;
            quant_hip::launch_situ_act(
                sc.d_gu.device_ptr(),
                sc.d_h.device_ptr(),
                top_k,
                inter,
                c.mlp_gate_softcap,
                c.mlp_up_softcap,
            ).map_err(map_e)?;
            quant_hip::launch_matvec_moe(
                l.ffn_down.dtype,
                gl.ffn_down.device_ptr(),
                l.ffn_down_exp_bytes as u64,
                sc.d_exp_ids.device_ptr(),
                sc.d_exp_sc_dn.device_ptr(),
                sc.d_h.device_ptr(),
                inter,
                sc.d_moe_parts.device_ptr(),
                top_k,
                d,
                inter,
            ).map_err(map_e)?;
            quant_hip::launch_moe_reduce(
                sc.d_moe_parts.device_ptr(),
                sc.d_moe_out.device_ptr(),
                top_k,
                d,
            ).map_err(map_e)?;
        }
        sc.d_moe_out.copy_to_host(&mut sc.h_moe_out).map_err(map_e)?;
        mark(|p| &mut p.moe_us, &mut t_cur);

        let ffn_conv = causal_short_conv_step(
            &sc.h_moe_out,
            &l.ffn_post_conv,
            None,
            &mut slot_state.ffn_conv_hist,
            c.sconv_kernel_size,
        );
        let mut out = vec![0.0f32; d];
        for i in 0..d { out[i] = ffn_inp[i] + ffn_conv[i]; }
        mark(|p| &mut p.ffn_post_us, &mut t_cur);
        Ok(out)
    }

    /// Execute one layer visit 100% on GPU with zero CPU<->GPU syncs.
    #[cfg(feature = "rocm")]
    fn run_layer_gpu_resident(
        &self,
        gpu: &GpuState,
        sc: &mut GpuScratch,
        slot: usize,
        phys: usize,
        pos: usize,
        use_dpos: bool,
        blocks_len: &mut usize,
        ctrl_idx: Option<usize>,
        mut prof: Option<&mut GpuProfile>,
    ) -> Result<(), String> {
        let do_prof = prof.is_some();
        let map_e = |e: modgrad_device::backend::BackendError| e.to_string();
        let mut t_cur = if do_prof {
            quant_hip::stream_sync().map_err(map_e)?;
            Some(std::time::Instant::now())
        } else {
            None
        };
        let mut mark = |field: fn(&mut GpuProfile) -> &mut u64, t_prev: &mut Option<std::time::Instant>| -> Result<(), String> {
            if let (Some(p), Some(tp0)) = (prof.as_deref_mut(), t_prev.as_mut()) {
                quant_hip::stream_sync().map_err(map_e)?;
                let now = std::time::Instant::now();
                *field(p) += (now - *tp0).as_micros() as u64;
                *tp0 = now;
            }
            Ok(())
        };

        let c = &self.cfg;
        let d = c.hidden_size;
        let l = &self.layers[phys];
        let gl = &gpu.layers[phys];
        let is_swa = c.is_swa(phys);
        let q_dim = c.num_attention_heads * c.head_dim;
        let kv_dim = c.num_kv_heads * c.head_dim;
        let rel_dim = c.num_attention_heads * c.d_rel;
        let dyn_dim = c.sconv_kernel_size * c.num_kv_heads;
        let tau = if !is_swa {
            let ratio = ((pos + 1) as f32 / c.log_scale_floor.max(1) as f32).max(1.0);
            1.0 + c.log_scale_alpha * ratio.ln()
        } else {
            1.0
        };
        let cap = gpu.slot_cap[slot];
        let k_cache_p = gpu.k_caches[slot].device_ptr();
        let v_cache_p = gpu.v_caches[slot].device_ptr();
        let k_hist_p = gpu.k_conv_hist[slot].device_ptr();
        let v_hist_p = gpu.v_conv_hist[slot].device_ptr();
        let attn_hist_p = gpu.attn_conv_hist[slot].device_ptr();
        let ffn_hist_p = gpu.ffn_conv_hist[slot].device_ptr();
        let eps = c.rms_norm_eps;

        unsafe {
            // Save residual input and compute Attention Residuals depth mix.
            quant_hip::launch_vec_copy(sc.d_cur.device_ptr(), sc.d_inp_sa.device_ptr(), d).map_err(map_e)?;
            let shared_qkv_in = is_swa || gl.attn_res_query.is_none();
            if let Some(rq) = &gl.attn_res_query {
                let nq = if is_swa { 1 } else { 3 };
                quant_hip::launch_attn_res_mix(
                    sc.d_blocks.device_ptr(),
                    *blocks_len,
                    sc.d_cur.device_ptr(),
                    rq.device_ptr(),
                    sc.d_ar_out.device_ptr(),
                    nq,
                    d,
                    eps,
                ).map_err(map_e)?;
            } else {
                quant_hip::launch_vec_copy(sc.d_cur.device_ptr(), sc.d_ar_out.device_ptr(), d).map_err(map_e)?;
            }

            // Optional loop_control + input RMSNorm on Q, K, V streams.
            let norms = [&gl.attn_norm_q, &gl.attn_norm_k, &gl.attn_norm_v];
            if let Some(cidx) = ctrl_idx {
                let glc = &gpu.loop_ctrls[cidx];
                for j in 0..3 {
                    let cur_p = if shared_qkv_in {
                        sc.d_ar_out.device_ptr() as *const _
                    } else {
                        sc.d_ar_out.f32_at(j * d) as *const _
                    };
                    let msg_p = sc.d_msgs.f32_at(j * d) as *const _;
                    quant_hip::launch_vec_copy(cur_p, sc.d_lc_in.f32_at(0) as *mut _, d).map_err(map_e)?;
                    quant_hip::launch_vec_copy(msg_p, sc.d_lc_in.f32_at(d) as *mut _, d).map_err(map_e)?;
                    quant_hip::launch_rms_norm_batch(sc.d_lc_in.device_ptr(), std::ptr::null(), sc.d_lc_norm.device_ptr(), 2, d, eps).map_err(map_e)?;
                    quant_hip::launch_matvec(GgmlType::F32, glc.down[j].device_ptr(), 0, sc.d_lc_norm.device_ptr(), sc.d_lc_gate.device_ptr(), c.gate_rank, 2 * d, 1.0, false).map_err(map_e)?;
                    quant_hip::launch_matvec(GgmlType::F32, glc.gain[j].device_ptr(), 0, sc.d_lc_gate.device_ptr(), sc.d_lc_g.device_ptr(), d, c.gate_rank, 1.0, false).map_err(map_e)?;
                    quant_hip::launch_matvec(GgmlType::F32, glc.forget[j].device_ptr(), 0, sc.d_lc_gate.device_ptr(), sc.d_lc_f.device_ptr(), d, c.gate_rank, 1.0, false).map_err(map_e)?;
                    quant_hip::launch_loop_blend(cur_p, msg_p, sc.d_lc_g.device_ptr(), sc.d_lc_f.device_ptr(), sc.d_lc_bl.device_ptr(), d).map_err(map_e)?;
                    quant_hip::launch_rms_norm_batch(sc.d_lc_bl.device_ptr(), norms[j].device_ptr(), sc.d_x.f32_at(j * d) as *mut _, 1, d, eps).map_err(map_e)?;
                }
            } else if shared_qkv_in {
                quant_hip::launch_rms_norm_batch(sc.d_ar_out.device_ptr(), gl.attn_norm_q.device_ptr(), sc.d_x.f32_at(0) as *mut _, 1, d, eps).map_err(map_e)?;
            } else {
                for j in 0..3 {
                    quant_hip::launch_rms_norm_batch(sc.d_ar_out.f32_at(j * d) as *const _, norms[j].device_ptr(), sc.d_x.f32_at(j * d) as *mut _, 1, d, eps).map_err(map_e)?;
                }
            }
        }
        mark(|p| &mut p.attn_res_loop_us, &mut t_cur)?;

        let x0 = sc.d_x.f32_at(0) as *const std::os::raw::c_void;
        let same_x = is_swa && ctrl_idx.is_none();
        let x1 = if same_x { x0 } else { sc.d_x.f32_at(d) as *const std::os::raw::c_void };
        let x2 = if same_x { x0 } else { sc.d_x.f32_at(2 * d) as *const std::os::raw::c_void };
        let mut off = 0usize;
        let off_q = off; off += q_dim;
        let off_k = off; off += kv_dim;
        let off_v = off; off += kv_dim;
        let off_rel = off; off += rel_dim;
        let off_sink = off; off += c.num_attention_heads;
        let off_gate = off; off += q_dim;
        let off_kdyn = off;
        let off_vdyn = off + dyn_dim;

        unsafe {
            quant_hip::launch_matvec(l.wq.dtype, gl.wq.device_ptr(), 0, x0, sc.d_attn_proj.f32_at(off_q) as *mut _, q_dim, d, 1.0, false).map_err(map_e)?;
            quant_hip::launch_matvec(l.wk.dtype, gl.wk.device_ptr(), 0, x1, sc.d_attn_proj.f32_at(off_k) as *mut _, kv_dim, d, 1.0, false).map_err(map_e)?;
            quant_hip::launch_matvec(l.wv.dtype, gl.wv.device_ptr(), 0, x2, sc.d_attn_proj.f32_at(off_v) as *mut _, kv_dim, d, 1.0, false).map_err(map_e)?;
            quant_hip::launch_matvec(l.attn_rel.dtype, gl.attn_rel.device_ptr(), 0, x0, sc.d_attn_proj.f32_at(off_rel) as *mut _, rel_dim, d, 1.0, false).map_err(map_e)?;
            quant_hip::launch_matvec(l.attn_sink_proj.dtype, gl.attn_sink_proj.device_ptr(), 0, x0, sc.d_attn_proj.f32_at(off_sink) as *mut _, c.num_attention_heads, d, 1.0, false).map_err(map_e)?;
            quant_hip::launch_matvec(l.wqkv_gate.dtype, gl.wqkv_gate.device_ptr(), 0, x0, sc.d_attn_proj.f32_at(off_gate) as *mut _, q_dim, d, 1.0, false).map_err(map_e)?;
            if !is_swa {
                let kp = l.attn_k_conv_proj.unwrap();
                let vp = l.attn_v_conv_proj.unwrap();
                let gkp = gl.attn_k_conv_proj.as_ref().unwrap();
                let gvp = gl.attn_v_conv_proj.as_ref().unwrap();
                quant_hip::launch_matvec(kp.dtype, gkp.device_ptr(), 0, x1, sc.d_attn_proj.f32_at(off_kdyn) as *mut _, dyn_dim, d, 1.0, false).map_err(map_e)?;
                quant_hip::launch_matvec(vp.dtype, gvp.device_ptr(), 0, x2, sc.d_attn_proj.f32_at(off_vdyn) as *mut _, dyn_dim, d, 1.0, false).map_err(map_e)?;
            }
        }
        mark(|p| &mut p.attn_proj_us, &mut t_cur)?;

        unsafe {
            let kdyn_p = if is_swa { std::ptr::null() } else { sc.d_attn_proj.f32_at(off_kdyn) as *const _ };
            let vdyn_p = if is_swa { std::ptr::null() } else { sc.d_attn_proj.f32_at(off_vdyn) as *const _ };
            let n_dyn_h = if is_swa { 0 } else { c.num_kv_heads };
            quant_hip::launch_short_conv_step(
                sc.d_attn_proj.f32_at(off_k) as *const _,
                gl.attn_k_conv.device_ptr(),
                kdyn_p,
                k_hist_p,
                sc.d_k_conv_out.device_ptr(),
                kv_dim,
                c.sconv_kernel_size,
                n_dyn_h,
            ).map_err(map_e)?;
            quant_hip::launch_short_conv_step(
                sc.d_attn_proj.f32_at(off_v) as *const _,
                gl.attn_v_conv.device_ptr(),
                vdyn_p,
                v_hist_p,
                sc.d_v_conv_out.device_ptr(),
                kv_dim,
                c.sconv_kernel_size,
                n_dyn_h,
            ).map_err(map_e)?;
            if use_dpos {
                quant_hip::launch_kv_append_dpos(
                    sc.d_k_conv_out.device_ptr(),
                    sc.d_v_conv_out.device_ptr(),
                    k_cache_p,
                    v_cache_p,
                    sc.d_pos.device_ptr(),
                    cap,
                    c.num_kv_heads,
                    c.head_dim,
                    c.qk_l2_clip,
                    eps,
                ).map_err(map_e)?;
                let rel_rows = l.attn_rel_bias.len() / c.d_rel;
                quant_hip::launch_gqa_rel_sink_decode_dpos(
                    sc.d_attn_proj.f32_at(off_q) as *const _,
                    gl.attn_q_clip.device_ptr(),
                    sc.d_attn_proj.f32_at(off_rel) as *const _,
                    gl.attn_rel_clip.device_ptr(),
                    gl.attn_rel_bias.device_ptr(),
                    sc.d_attn_proj.f32_at(off_sink) as *const _,
                    sc.d_attn_proj.f32_at(off_gate) as *const _,
                    k_cache_p,
                    v_cache_p,
                    sc.d_attn_out.device_ptr(),
                    c.num_attention_heads,
                    c.num_kv_heads,
                    c.head_dim,
                    c.d_rel,
                    rel_rows,
                    sc.d_pos.device_ptr(),
                    is_swa,
                    c.sliding_window_size,
                    cap,
                    c.log_scale_floor,
                    c.log_scale_alpha,
                    c.qk_l2_clip,
                    c.rel_l2_clip,
                ).map_err(map_e)?;
            } else {
                quant_hip::launch_kv_append(
                    sc.d_k_conv_out.device_ptr(),
                    sc.d_v_conv_out.device_ptr(),
                    k_cache_p,
                    v_cache_p,
                    pos % cap,
                    c.num_kv_heads,
                    c.head_dim,
                    c.qk_l2_clip,
                    eps,
                ).map_err(map_e)?;
                let t_end = pos + 1;
                let t_start = if is_swa { t_end.saturating_sub(c.sliding_window_size) } else { 0 };
                let rel_rows = l.attn_rel_bias.len() / c.d_rel;
                quant_hip::launch_gqa_rel_sink_decode(
                    sc.d_attn_proj.f32_at(off_q) as *const _,
                    gl.attn_q_clip.device_ptr(),
                    sc.d_attn_proj.f32_at(off_rel) as *const _,
                    gl.attn_rel_clip.device_ptr(),
                    gl.attn_rel_bias.device_ptr(),
                    sc.d_attn_proj.f32_at(off_sink) as *const _,
                    sc.d_attn_proj.f32_at(off_gate) as *const _,
                    k_cache_p,
                    v_cache_p,
                    sc.d_attn_out.device_ptr(),
                    c.num_attention_heads,
                    c.num_kv_heads,
                    c.head_dim,
                    c.d_rel,
                    rel_rows,
                    t_start,
                    t_end,
                    cap,
                    c.qk_l2_clip,
                    c.rel_l2_clip,
                    tau,
                ).map_err(map_e)?;
            }
        }
        mark(|p| &mut p.sconv_gqa_us, &mut t_cur)?;

        unsafe {
            quant_hip::launch_matvec(l.wo.dtype, gl.wo.device_ptr(), 0, sc.d_attn_out.device_ptr(), sc.d_wo_out.device_ptr(), d, q_dim, 1.0, false).map_err(map_e)?;
            quant_hip::launch_short_conv_step(
                sc.d_wo_out.device_ptr(),
                gl.attn_post_conv.device_ptr(),
                std::ptr::null(),
                attn_hist_p,
                sc.d_attn_post.device_ptr(),
                d,
                c.sconv_kernel_size,
                0,
            ).map_err(map_e)?;
            if phys % c.attn_res_block_size == 0 {
                quant_hip::launch_vec_copy(sc.d_inp_sa.device_ptr(), sc.d_blocks.f32_at(*blocks_len * d) as *mut _, d).map_err(map_e)?;
                *blocks_len += 1;
                quant_hip::launch_vec_copy(sc.d_attn_post.device_ptr(), sc.d_ffn_inp.device_ptr(), d).map_err(map_e)?;
            } else {
                quant_hip::launch_vec_add(sc.d_attn_post.device_ptr(), sc.d_inp_sa.device_ptr(), sc.d_ffn_inp.device_ptr(), d).map_err(map_e)?;
            }
        }
        mark(|p| &mut p.wo_us, &mut t_cur)?;

        unsafe {
            quant_hip::launch_attn_res_mix(
                sc.d_blocks.device_ptr(),
                *blocks_len,
                sc.d_ffn_inp.device_ptr(),
                gl.ffn_res_query.device_ptr(),
                sc.d_ar_out.device_ptr(),
                1,
                d,
                eps,
            ).map_err(map_e)?;
            if let Some(cidx) = ctrl_idx {
                let glc = &gpu.loop_ctrls[cidx];
                let msg_p = sc.d_msgs.f32_at(3 * d) as *const _;
                quant_hip::launch_vec_copy(sc.d_ar_out.device_ptr(), sc.d_lc_in.f32_at(0) as *mut _, d).map_err(map_e)?;
                quant_hip::launch_vec_copy(msg_p, sc.d_lc_in.f32_at(d) as *mut _, d).map_err(map_e)?;
                quant_hip::launch_rms_norm_batch(sc.d_lc_in.device_ptr(), std::ptr::null(), sc.d_lc_norm.device_ptr(), 2, d, eps).map_err(map_e)?;
                quant_hip::launch_matvec(GgmlType::F32, glc.down[3].device_ptr(), 0, sc.d_lc_norm.device_ptr(), sc.d_lc_gate.device_ptr(), c.gate_rank, 2 * d, 1.0, false).map_err(map_e)?;
                quant_hip::launch_matvec(GgmlType::F32, glc.gain[3].device_ptr(), 0, sc.d_lc_gate.device_ptr(), sc.d_lc_g.device_ptr(), d, c.gate_rank, 1.0, false).map_err(map_e)?;
                quant_hip::launch_matvec(GgmlType::F32, glc.forget[3].device_ptr(), 0, sc.d_lc_gate.device_ptr(), sc.d_lc_f.device_ptr(), d, c.gate_rank, 1.0, false).map_err(map_e)?;
                quant_hip::launch_loop_blend(sc.d_ar_out.device_ptr(), msg_p, sc.d_lc_g.device_ptr(), sc.d_lc_f.device_ptr(), sc.d_lc_bl.device_ptr(), d).map_err(map_e)?;
                quant_hip::launch_rms_norm_batch(sc.d_lc_bl.device_ptr(), gl.ffn_norm.device_ptr(), sc.d_x.device_ptr(), 1, d, eps).map_err(map_e)?;
            } else {
                quant_hip::launch_rms_norm_batch(sc.d_ar_out.device_ptr(), gl.ffn_norm.device_ptr(), sc.d_x.device_ptr(), 1, d, eps).map_err(map_e)?;
            }
        }
        mark(|p| &mut p.ffn_res_loop_us, &mut t_cur)?;

        let top_k = c.num_experts_per_tok;
        let inter = c.intermediate_size;
        let bias_p = gl.ffn_exp_bias.as_ref().map_or(std::ptr::null(), |b| b.device_ptr());
        let gu_sc_p = gl.ffn_gate_up_scale.as_ref().map_or(std::ptr::null(), |b| b.device_ptr());
        let dn_sc_p = gl.ffn_down_scale.as_ref().map_or(std::ptr::null(), |b| b.device_ptr());
        unsafe {
            quant_hip::launch_matvec(l.ffn_gate_inp.dtype, gl.ffn_gate_inp.device_ptr(), 0, sc.d_x.device_ptr(), sc.d_router_out.device_ptr(), c.n_routed_experts, d, 1.0, false).map_err(map_e)?;
            quant_hip::launch_router_topk_warp(
                sc.d_router_out.device_ptr(),
                bias_p,
                gu_sc_p,
                dn_sc_p,
                sc.d_exp_ids.device_ptr(),
                sc.d_exp_sc_gu.device_ptr(),
                sc.d_exp_sc_dn.device_ptr(),
                c.n_routed_experts,
                top_k,
                c.route_scale,
            ).map_err(map_e)?;
        }
        mark(|p| &mut p.router_us, &mut t_cur)?;

        unsafe {
            quant_hip::launch_matvec_moe(
                l.ffn_gate_up.dtype,
                gl.ffn_gate_up.device_ptr(),
                l.ffn_gate_up_exp_bytes as u64,
                sc.d_exp_ids.device_ptr(),
                sc.d_exp_sc_gu.device_ptr(),
                sc.d_x.device_ptr(),
                0,
                sc.d_gu.device_ptr(),
                top_k,
                2 * inter,
                d,
            ).map_err(map_e)?;
            quant_hip::launch_situ_act(
                sc.d_gu.device_ptr(),
                sc.d_h.device_ptr(),
                top_k,
                inter,
                c.mlp_gate_softcap,
                c.mlp_up_softcap,
            ).map_err(map_e)?;
            quant_hip::launch_matvec_moe(
                l.ffn_down.dtype,
                gl.ffn_down.device_ptr(),
                l.ffn_down_exp_bytes as u64,
                sc.d_exp_ids.device_ptr(),
                sc.d_exp_sc_dn.device_ptr(),
                sc.d_h.device_ptr(),
                inter,
                sc.d_moe_parts.device_ptr(),
                top_k,
                d,
                inter,
            ).map_err(map_e)?;
            quant_hip::launch_moe_reduce(sc.d_moe_parts.device_ptr(), sc.d_moe_out.device_ptr(), top_k, d).map_err(map_e)?;
        }
        mark(|p| &mut p.moe_us, &mut t_cur)?;

        unsafe {
            quant_hip::launch_short_conv_step(
                sc.d_moe_out.device_ptr(),
                gl.ffn_post_conv.device_ptr(),
                std::ptr::null(),
                ffn_hist_p,
                sc.d_ffn_post.device_ptr(),
                d,
                c.sconv_kernel_size,
                0,
            ).map_err(map_e)?;
            quant_hip::launch_vec_add(sc.d_ffn_inp.device_ptr(), sc.d_ffn_post.device_ptr(), sc.d_cur.device_ptr(), d).map_err(map_e)?;
        }
        mark(|p| &mut p.ffn_post_us, &mut t_cur)?;
        Ok(())
    }

    #[cfg(feature = "rocm")]
    fn enqueue_token_gpu_body(
        &self,
        gpu: &GpuState,
        sc: &mut GpuScratch,
        pos: usize,
        use_dpos: bool,
        inject: Option<(usize, &[f32], f32)>,
        want_output: bool,
        mut prof: Option<&mut GpuProfile>,
    ) -> Result<Vec<usize>, String> {
        let map_e = |e: modgrad_device::backend::BackendError| e.to_string();
        let c = &self.cfg;
        let d = c.hidden_size;
        let mut blocks_len = 0usize;
        let mut visit = 0usize;
        let mut tap_visits: Vec<usize> = Vec::new();
        let record_tap = |v: usize, sc: &mut GpuScratch, tap_visits: &mut Vec<usize>| -> Result<(), String> {
            if want_output && c.tap_layers.contains(&v) && tap_visits.len() < sc.h_taps.len() / d {
                let ti = tap_visits.len();
                unsafe {
                    quant_hip::launch_vec_copy(sc.d_cur.device_ptr(), sc.d_taps.f32_at(ti * d) as *mut _, d).map_err(map_e)?;
                }
                tap_visits.push(v);
            }
            Ok(())
        };
        let maybe_inject = |v: usize, sc: &mut GpuScratch| -> Result<(), String> {
            if let Some((iv, delta, alpha)) = inject {
                if v == iv {
                    sc.d_inp_sa.copy_from_host(delta).map_err(map_e)?;
                    unsafe {
                        quant_hip::launch_vec_axpy(sc.d_cur.device_ptr(), sc.d_inp_sa.device_ptr(), alpha, d).map_err(map_e)?;
                    }
                }
            }
            Ok(())
        };

        for phys in 0..c.core_start {
            record_tap(visit, sc, &mut tap_visits)?;
            maybe_inject(visit, sc)?;
            visit += 1;
            self.run_layer_gpu_resident(gpu, sc, phys, phys, pos, use_dpos, &mut blocks_len, None, prof.as_deref_mut())?;
        }

        unsafe {
            quant_hip::launch_vec_copy(sc.d_cur.device_ptr(), sc.d_prelude.device_ptr(), d).map_err(map_e)?;
        }
        let prelude_blocks_len = blocks_len;
        let mut bank_len = 0usize;

        for pass in 0..c.num_passes {
            if pass > 0 {
                let skip = prelude_blocks_len + 1;
                bank_len = blocks_len.saturating_sub(skip);
                unsafe {
                    if bank_len > 0 {
                        quant_hip::launch_vec_copy(sc.d_blocks.f32_at(skip * d) as *const _, sc.d_bank.device_ptr(), bank_len * d).map_err(map_e)?;
                    }
                    quant_hip::launch_vec_copy(sc.d_cur.device_ptr(), sc.d_bank_out.device_ptr(), d).map_err(map_e)?;
                    quant_hip::launch_vec_copy(sc.d_prelude.device_ptr(), sc.d_cur.device_ptr(), d).map_err(map_e)?;
                }
                blocks_len = prelude_blocks_len;
            }
            for phys in c.core_start..c.core_end {
                let slot = if pass == 0 {
                    phys
                } else {
                    c.num_hidden_layers + (pass - 1) * (c.core_end - c.core_start) + (phys - c.core_start)
                };
                record_tap(visit, sc, &mut tap_visits)?;
                maybe_inject(visit, sc)?;
                visit += 1;
                if pass == 0 {
                    self.run_layer_gpu_resident(gpu, sc, slot, phys, pos, use_dpos, &mut blocks_len, None, prof.as_deref_mut())?;
                } else {
                    let cidx = phys - c.core_start;
                    let glc = &gpu.loop_ctrls[cidx];
                    unsafe {
                        quant_hip::launch_attn_res_mix(
                            sc.d_bank.device_ptr(),
                            bank_len,
                            sc.d_bank_out.device_ptr(),
                            glc.msg_query.device_ptr(),
                            sc.d_msgs.device_ptr(),
                            4,
                            d,
                            c.rms_norm_eps,
                        ).map_err(map_e)?;
                    }
                    self.run_layer_gpu_resident(gpu, sc, slot, phys, pos, use_dpos, &mut blocks_len, Some(cidx), prof.as_deref_mut())?;
                }
            }
        }

        for phys in c.core_end..c.num_hidden_layers {
            record_tap(visit, sc, &mut tap_visits)?;
            maybe_inject(visit, sc)?;
            visit += 1;
            self.run_layer_gpu_resident(gpu, sc, phys, phys, pos, use_dpos, &mut blocks_len, None, prof.as_deref_mut())?;
        }

        if !want_output {
            return Ok(Vec::new());
        }

        unsafe {
            quant_hip::launch_attn_res_mix(
                sc.d_blocks.device_ptr(),
                blocks_len,
                sc.d_cur.device_ptr(),
                gpu.output_res_query.device_ptr(),
                sc.d_ar_out.device_ptr(),
                1,
                d,
                c.rms_norm_eps,
            ).map_err(map_e)?;
            quant_hip::launch_rms_norm_batch(
                sc.d_ar_out.device_ptr(),
                gpu.output_norm.device_ptr(),
                sc.d_cur.device_ptr(),
                1,
                d,
                c.rms_norm_eps,
            ).map_err(map_e)?;
        }
        record_tap(visit, sc, &mut tap_visits)?;

        unsafe {
            quant_hip::launch_matvec(
                self.output.dtype,
                gpu.output.device_ptr(),
                0,
                sc.d_cur.device_ptr(),
                sc.d_logits.device_ptr(),
                c.vocab_size_unpadded,
                d,
                1.0,
                false,
            ).map_err(map_e)?;
            if c.final_logit_softcapping > 0.0 {
                quant_hip::launch_softcap(sc.d_logits.device_ptr(), c.final_logit_softcapping, c.vocab_size_unpadded).map_err(map_e)?;
            }
        }
        Ok(tap_visits)
    }

    #[cfg(feature = "rocm")]
    fn run_token_gpu_resident(
        &self,
        gpu: &GpuState,
        sc: &mut GpuScratch,
        token_id: u32,
        pos: usize,
        inject: Option<(usize, &[f32], f32)>,
        want_output: bool,
        mut prof: Option<&mut GpuProfile>,
    ) -> Result<(Vec<f32>, Vec<(usize, Vec<f32>)>), String> {
        let map_e = |e: modgrad_device::backend::BackendError| e.to_string();
        let c = &self.cfg;
        let d = c.hidden_size;
        let tok = (token_id as usize).min(c.vocab_size_padded.saturating_sub(1));
        let emb = self.tok_embd.read_row(&self.mmap, tok);
        let cur0 = rms_norm_vec(&emb, Some(&self.tok_norm), c.rms_norm_eps);

        // Fast path: single-launch HIP Graph replay (zero host launch overhead!).
        if want_output && inject.is_none() && prof.is_none() {
            if sc.graph_with_out.is_none() {
                let mut cap_taps = Vec::new();
                let runner = quant_hip::HipGraphRunner::capture(|| {
                    cap_taps = self
                        .enqueue_token_gpu_body(gpu, sc, 0, true, None, true, None)
                        .map_err(modgrad_device::backend::BackendError::Runtime)?;
                    Ok(())
                })
                .map_err(|e| format!("HIP graph capture failed: {e}"))?;
                sc.graph_tap_visits = cap_taps;
                sc.graph_with_out = Some(runner);
            }
            let mut logits = vec![0.0f32; c.vocab_size_unpadded];
            let runner = sc.graph_with_out.as_ref().unwrap();
            let pos_bytes = (pos as i32).to_le_bytes();
            let tap_visits = &sc.graph_tap_visits;
            unsafe {
                runner.copy_h2d_f32_async(sc.d_cur.device_ptr(), &cur0).map_err(map_e)?;
                runner.copy_h2d_bytes_async(sc.d_pos.device_ptr(), &pos_bytes).map_err(map_e)?;
                runner.launch().map_err(map_e)?;
                runner.copy_d2h_f32_async(&mut logits, sc.d_logits.device_ptr()).map_err(map_e)?;
                if !tap_visits.is_empty() {
                    let n = tap_visits.len() * d;
                    runner.copy_d2h_f32_async(&mut sc.h_taps[..n], sc.d_taps.device_ptr()).map_err(map_e)?;
                }
                runner.sync().map_err(map_e)?;
            }
            let mut taps = Vec::with_capacity(tap_visits.len());
            for (ti, &v) in tap_visits.iter().enumerate() {
                taps.push((v, sc.h_taps[ti * d..(ti + 1) * d].to_vec()));
            }
            return Ok((logits, taps));
        }

        // Un-captured path (profiling, residual injection, or prefix replay without output).
        sc.d_cur.copy_from_host(&cur0).map_err(map_e)?;
        let t_lm_start = if prof.is_some() { Some(std::time::Instant::now()) } else { None };
        let tap_visits = self.enqueue_token_gpu_body(gpu, sc, pos, false, inject, want_output, prof.as_deref_mut())?;
        if !want_output {
            return Ok((Vec::new(), Vec::new()));
        }
        let mut logits = vec![0.0f32; c.vocab_size_unpadded];
        sc.d_logits.copy_to_host(&mut logits).map_err(map_e)?;
        if let (Some(p), Some(t0)) = (prof.as_deref_mut(), t_lm_start) {
            let _ = t0;
            p.print(pos);
        }
        let mut taps = Vec::with_capacity(tap_visits.len());
        if !tap_visits.is_empty() {
            let n = tap_visits.len() * d;
            sc.d_taps.copy_to_host(&mut sc.h_taps[..n]).map_err(map_e)?;
            for (ti, &v) in tap_visits.iter().enumerate() {
                taps.push((v, sc.h_taps[ti * d..(ti + 1) * d].to_vec()));
            }
        }
        Ok((logits, taps))
    }

    /// Run one token through all 48 virtual layers using resident GPU quantized matvecs.
    /// Returns `(unpadded_logits, residual_taps)`.
    #[cfg(feature = "rocm")]
    pub fn forward_step_with_taps_gpu(
        &self,
        state: &mut Inkling2LoopState,
        token_id: u32,
    ) -> Result<(Vec<f32>, Vec<(usize, Vec<f32>)>), String> {
        self.forward_step_with_taps_and_inject_gpu(state, token_id, None)
    }

    /// Run one token through all 48 virtual layers fully on GPU (zero mid-forward CPU<->GPU syncs),
    /// optionally injecting `alpha * delta` into the residual stream at virtual visit `inject_visit`.
    #[cfg(feature = "rocm")]
    pub fn forward_step_with_taps_and_inject_gpu(
        &self,
        state: &mut Inkling2LoopState,
        token_id: u32,
        inject: Option<(usize, &[f32], f32)>,
    ) -> Result<(Vec<f32>, Vec<(usize, Vec<f32>)>), String> {
        let gpu = self.gpu.as_ref().ok_or("GPU not enabled; call enable_gpu() first")?;
        let pos = state.pos;
        if pos < gpu.max_global_seq {
            let mut sc_guard = gpu.scratch.lock().map_err(|_| "gpu scratch mutex poisoned".to_string())?;
            let sc = &mut *sc_guard;
            let map_e = |e: modgrad_device::backend::BackendError| e.to_string();
            let zero_hists = |sc_in: &mut GpuScratch| -> Result<(), String> {
                let _ = sc_in;
                let need_past = self.cfg.sconv_kernel_size.saturating_sub(1).max(1);
                let kv_b = need_past * self.cfg.num_kv_heads * self.cfg.head_dim * 4;
                let d_b = need_past * self.cfg.hidden_size * 4;
                unsafe {
                    for s in 0..gpu.k_conv_hist.len() {
                        quant_hip::memset_zero(gpu.k_conv_hist[s].device_ptr(), kv_b).map_err(map_e)?;
                        quant_hip::memset_zero(gpu.v_conv_hist[s].device_ptr(), kv_b).map_err(map_e)?;
                        quant_hip::memset_zero(gpu.attn_conv_hist[s].device_ptr(), d_b).map_err(map_e)?;
                        quant_hip::memset_zero(gpu.ffn_conv_hist[s].device_ptr(), d_b).map_err(map_e)?;
                    }
                }
                quant_hip::stream_sync().map_err(map_e)?;
                Ok(())
            };
            if pos == 0 {
                zero_hists(sc)?;
                sc.active_session_id = state.gpu_session_id;
                sc.active_pos = 0;
            } else if sc.active_session_id != state.gpu_session_id || sc.active_pos != pos {
                if state.token_ids.len() == pos {
                    // Cloned or interleaved session (e.g. J-lens probing): transparently replay prefix on GPU.
                    zero_hists(sc)?;
                    for (rp, &tid) in state.token_ids.iter().enumerate() {
                        let _ = self.run_token_gpu_resident(gpu, sc, tid, rp, None, false, None)?;
                    }
                    sc.active_session_id = state.gpu_session_id;
                    sc.active_pos = pos;
                } else {
                    return Err(format!(
                        "GPU KV session mismatch (active={}@{}, state={}@{}, token_ids={})",
                        sc.active_session_id, sc.active_pos, state.gpu_session_id, pos, state.token_ids.len()
                    ));
                }
            }
            let mut prof_opt = if prof_on() { Some(GpuProfile::default()) } else { None };
            let res = self.run_token_gpu_resident(gpu, sc, token_id, pos, inject, true, prof_opt.as_mut())?;
            sc.active_pos = pos + 1;
            state.pos = pos + 1;
            state.token_ids.push(token_id);
            return Ok(res);
        }

        // Hybrid fallback only when pos >= max_global_seq.
        let c = &self.cfg;
        let d = c.hidden_size;
        let pos = state.pos;
        let tok = (token_id as usize).min(c.vocab_size_padded.saturating_sub(1));
        let emb = self.tok_embd.read_row(&self.mmap, tok);
        let mut cur = rms_norm_vec(&emb, Some(&self.tok_norm), c.rms_norm_eps);
        let mut blocks: Vec<Vec<f32>> = Vec::new();
        let mut taps = Vec::new();
        let mut visit = 0usize;
        let mut prof_opt = if prof_on() { Some(GpuProfile::default()) } else { None };
        let maybe_inject = |v: usize, cur: &mut Vec<f32>| {
            if let Some((iv, delta, alpha)) = inject {
                if v == iv {
                    for (x, &dv) in cur.iter_mut().zip(delta.iter()) {
                        *x += alpha * dv;
                    }
                }
            }
        };

        for phys in 0..c.core_start {
            if c.tap_layers.contains(&visit) { taps.push((visit, cur.clone())); }
            maybe_inject(visit, &mut cur);
            visit += 1;
            cur = self.run_layer_gpu(gpu, &mut state.slots[phys], phys, pos, &cur, &mut blocks, None, None, prof_opt.as_mut())?;
        }

        let prelude = cur.clone();
        let prelude_blocks = blocks.clone();
        for pass in 0..c.num_passes {
            let mut bank: Vec<Vec<f32>> = Vec::new();
            let mut bank_out: Vec<f32> = Vec::new();
            if pass > 0 {
                let skip = prelude_blocks.len() + 1;
                if blocks.len() > skip {
                    bank = blocks[skip..].to_vec();
                }
                bank_out = cur.clone();
                cur = prelude.clone();
                blocks = prelude_blocks.clone();
            }
            for phys in c.core_start..c.core_end {
                let slot = if pass == 0 {
                    phys
                } else {
                    c.num_hidden_layers + (pass - 1) * (c.core_end - c.core_start) + (phys - c.core_start)
                };
                if c.tap_layers.contains(&visit) { taps.push((visit, cur.clone())); }
                maybe_inject(visit, &mut cur);
                visit += 1;
                if pass == 0 {
                    cur = self.run_layer_gpu(gpu, &mut state.slots[slot], phys, pos, &cur, &mut blocks, None, None, prof_opt.as_mut())?;
                } else {
                    let cidx = phys - c.core_start;
                    let lc = &self.loop_ctrls[cidx];
                    let msgs = attn_res_mix(&bank, &bank_out, &lc.msg_query, 4, d, c.rms_norm_eps);
                    cur = self.run_layer_gpu(gpu, &mut state.slots[slot], phys, pos, &cur, &mut blocks, Some(&msgs), Some(cidx), prof_opt.as_mut())?;
                }
            }
        }

        for phys in c.core_end..c.num_hidden_layers {
            if c.tap_layers.contains(&visit) { taps.push((visit, cur.clone())); }
            maybe_inject(visit, &mut cur);
            visit += 1;
            cur = self.run_layer_gpu(gpu, &mut state.slots[phys], phys, pos, &cur, &mut blocks, None, None, prof_opt.as_mut())?;
        }

        let mixed = attn_res_mix(&blocks, &cur, &self.output_res_query, 1, d, c.rms_norm_eps).pop().unwrap();
        let h_final = rms_norm_vec(&mixed, Some(&self.output_norm), c.rms_norm_eps);
        if c.tap_layers.contains(&visit) { taps.push((visit, h_final.clone())); }

        let t_lm = prof_opt.as_ref().map(|_| std::time::Instant::now());
        let mut logits = vec![0.0f32; c.vocab_size_unpadded];
        {
            let sc = gpu.scratch.lock().map_err(|_| "gpu scratch mutex poisoned".to_string())?;
            let map_e = |e: modgrad_device::backend::BackendError| e.to_string();
            sc.d_x.copy_from_host(&h_final).map_err(map_e)?;
            unsafe {
                quant_hip::launch_matvec(
                    self.output.dtype,
                    gpu.output.device_ptr(),
                    0,
                    sc.d_x.device_ptr(),
                    sc.d_logits.device_ptr(),
                    c.vocab_size_unpadded,
                    d,
                    1.0,
                    false,
                ).map_err(map_e)?;
            }
            sc.d_logits.copy_to_host(&mut logits).map_err(map_e)?;
        }
        if let (Some(p), Some(t0)) = (prof_opt.as_mut(), t_lm) {
            p.lm_head_us += t0.elapsed().as_micros() as u64;
            p.print(pos);
        }
        if c.final_logit_softcapping > 0.0 {
            let cap = c.final_logit_softcapping;
            for v in &mut logits { *v = cap * (*v / cap).tanh(); }
        }
        state.pos += 1;
        Ok((logits, taps))
    }

    /// Read & dequantize one row of the LM head (`output.weight`) for sparse-vocab sleep gradients.
    pub fn output_row(&self, token_id: u32) -> Vec<f32> {
        self.output.read_row(&self.mmap, token_id as usize)
    }

    /// Project a normalized `hidden_size` vector through the unpadded LM head (`output.weight`).
    /// Applies `output_norm` when `apply_norm` is true, and final logit softcapping.
    pub fn project_logits(&self, h: &[f32], apply_norm: bool, use_gpu: bool) -> Result<Vec<f32>, String> {
        let c = &self.cfg;
        let hn = if apply_norm {
            rms_norm_vec(h, Some(&self.output_norm), c.rms_norm_eps)
        } else {
            h.to_vec()
        };
        let mut logits = if use_gpu {
            #[cfg(feature = "rocm")]
            {
                let gpu = self.gpu.as_ref().ok_or("GPU not enabled; call enable_gpu() first")?;
                let sc = gpu.scratch.lock().map_err(|_| "gpu scratch mutex poisoned".to_string())?;
                let map_e = |e: modgrad_device::backend::BackendError| e.to_string();
                let mut out = vec![0.0f32; c.vocab_size_unpadded];
                sc.d_x.copy_from_host(&hn).map_err(map_e)?;
                unsafe {
                    quant_hip::launch_matvec(
                        self.output.dtype,
                        gpu.output.device_ptr(),
                        0,
                        sc.d_x.device_ptr(),
                        sc.d_logits.device_ptr(),
                        c.vocab_size_unpadded,
                        c.hidden_size,
                        1.0,
                        false,
                    ).map_err(map_e)?;
                }
                sc.d_logits.copy_to_host(&mut out).map_err(map_e)?;
                out
            }
            #[cfg(not(feature = "rocm"))]
            {
                return Err("built without --features rocm".into());
            }
        } else {
            self.output.matvec_offset_rows(&self.mmap, self.output.file_offset, c.vocab_size_unpadded, &hn)
        };
        if c.final_logit_softcapping > 0.0 {
            let cap = c.final_logit_softcapping;
            for v in &mut logits { *v = cap * (*v / cap).tanh(); }
        }
        Ok(logits)
    }
}

fn config_from_gguf(gguf: &GgufFile) -> Result<Inkling2LoopConfig, String> {
    let u = |k: &str| gguf.meta_u32(k).map(|x| x as usize).ok_or_else(|| format!("missing u32 meta {k}"));
    let f = |k: &str, def: f32| gguf.meta_f32(k).unwrap_or(def);
    let head_count = match gguf.meta("inkling2_loop.attention.head_count") {
        Some(MetaValue::Array(a)) => a.first().and_then(MetaValue::as_u32).ok_or("bad head_count")? as usize,
        Some(v) => v.as_u32().ok_or("bad head_count")? as usize,
        None => return Err("missing head_count".into()),
    };
    let head_count_kv = match gguf.meta("inkling2_loop.attention.head_count_kv") {
        Some(MetaValue::Array(a)) => a.first().and_then(MetaValue::as_u32).ok_or("bad head_count_kv")? as usize,
        Some(v) => v.as_u32().ok_or("bad head_count_kv")? as usize,
        None => return Err("missing head_count_kv".into()),
    };
    let swa_pattern = gguf
        .meta("inkling2_loop.attention.sliding_window_pattern")
        .and_then(MetaValue::as_bool_array)
        .ok_or("missing sliding_window_pattern")?;
    let local_layer_ids: Vec<usize> = swa_pattern
        .iter()
        .enumerate()
        .filter_map(|(i, &b)| if b { Some(i) } else { None })
        .collect();
    let vocab_padded = u("inkling2_loop.vocab_size")?;
    let vocab_unpadded = gguf.meta_u32("inkling2_loop.vocab_size_unpadded").map(|x| x as usize).unwrap_or(vocab_padded);
    Ok(Inkling2LoopConfig {
        hidden_size: u("inkling2_loop.embedding_length")?,
        num_hidden_layers: u("inkling2_loop.block_count")?,
        vocab_size_padded: vocab_padded,
        vocab_size_unpadded: vocab_unpadded,
        num_attention_heads: head_count,
        num_kv_heads: head_count_kv,
        head_dim: u("inkling2_loop.attention.key_length")?,
        d_rel: u("inkling2_loop.attention.relative_length")?,
        rel_extent: u("inkling2_loop.attention.relative_extent")?,
        sliding_window_size: u("inkling2_loop.attention.sliding_window")?,
        local_layer_ids,
        attn_res_block_size: u("inkling2_loop.attn_res.block_size")?,
        sconv_kernel_size: u("inkling2_loop.shortconv.l_cache")?,
        n_routed_experts: u("inkling2_loop.expert_count")?,
        num_experts_per_tok: u("inkling2_loop.expert_used_count")?,
        intermediate_size: u("inkling2_loop.expert_feed_forward_length")?,
        rms_norm_eps: f("inkling2_loop.attention.layer_norm_rms_epsilon", 1e-6),
        qk_l2_clip: f("inkling2_loop.attention.qk_clip", 22.627_417),
        rel_l2_clip: f("inkling2_loop.attention.relative_clip", 8.0),
        log_scale_floor: u("inkling2_loop.attention.log_scale_floor")?,
        log_scale_alpha: f("inkling2_loop.attention.log_scale_alpha", 0.1),
        mlp_gate_softcap: f("inkling2_loop.activation.situ_beta", 4.0),
        mlp_up_softcap: f("inkling2_loop.activation.situ_linear_beta", 25.0),
        route_scale: f("inkling2_loop.expert_weights_scale", 8.0),
        final_logit_softcapping: f("inkling2_loop.final_logit_softcapping", 30.0),
        core_start: u("inkling2_loop.loop.start")?,
        core_end: u("inkling2_loop.loop.end")?,
        num_passes: u("inkling2_loop.loop.count")?,
        gate_rank: u("inkling2_loop.loop.gate_rank")?,
        tap_layers: vec![5, 23, 41, 48],
    })
}
