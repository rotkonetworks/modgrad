//! CPU f32 forward pass of a Leela Chess Zero BT-family board encoder
//! (attention body with relative-position encodings, no smolgen), returning the
//! hidden state of every layer.
//!
//! Release: Queen HCE-4 (`princeton-nlp/queen_hce-4`, arXiv 2610.03695), file
//! `lc0/model.safetensors` + `lc0/config.json`; `release.json` names the encoder
//! `BT5-1024x15x32h-rpe-swa-3700000` (1024 wide, 15 layers, 32 heads of 32,
//! FFN 4096, RPE on q/k/v, Mish).
//!
//! Mirrored reference: `Lc0Bt4HFModel` in the release's `lc0/hf_model.py`
//! (identical to `models/encoder.py`). Each piece maps to one reference function:
//!
//! | here                     | reference                                   |
//! |--------------------------|---------------------------------------------|
//! | [`mish`]                 | `_mish` (branched form, verbatim)           |
//! | [`layer_norm_skip`]      | `_layer_norm_with_skip`                     |
//! | `Bt5Encoder::embed`      | `forward`, input-embedding block            |
//! | `Bt5Encoder::layer`      | `_forward_encoder`                          |
//! | `rpe_bucket`             | `_rpe_map` (the 225 x 4096 one-hot factoriser) |
//! | RPE terms in `attend_head` | `_rpe_logits` (q, k) and `_rpe_values`    |
//!
//! The returned states follow Queen's `utils.encode_planes` convention: state 0
//! is the input-embedding output (the first `_forward_encoder` input), states
//! 1..=15 are the encoder-layer outputs, so `[16, 64, 1024]` per position. Square
//! order is the planes' POV order (index 0 = side-to-move's a1).
//! The policy/value/moves-left heads and the unused `pos_encoding` buffer are not
//! part of this module.
//!
//! RPE is computed without materialising the reference's
//! `rpe_weights @ factorizer` product: the factoriser is a one-hot map, so
//! `rpe[d, h, q, k] = W[d * heads + h, bucket(q, k)]` with
//! `bucket(q, k) = 15 * (rank(q) - rank(k) + 7) + (file(q) - file(k) + 7)`.
//! Note the reference's reshape makes the RPE row index head-dim-major
//! (`d * heads + h`), while q/k/v channels are head-major (`h * head_dim + d`).

use std::path::Path;

use rayon::prelude::*;
use safetensors::{Dtype, SafeTensors};

/// Squares per board (tokens per position).
pub const SQUARES: usize = 64;
/// Number of RPE buckets (15 x 15 relative rank/file offsets).
pub const RPE_BUCKETS: usize = 225;

/// Activation codes of the reference config (`Activation` in `hf_model.py`).
const ACT_MISH: i64 = 1;

/// Architecture hyper-parameters, read from the release's `lc0/config.json`.
#[derive(Clone, Debug, PartialEq)]
pub struct Bt5Config {
    /// Model width (`embedding_size`).
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub head_dim: usize,
    /// FFN width (`dff_size`).
    pub dff: usize,
    /// Per-square width of the dense position preprocessing (`embedding_dense_size`).
    pub dense: usize,
    /// Input planes (112).
    pub input_planes: usize,
    /// Width fed to `ip_emb` (`input_planes + dense`).
    pub input_size: usize,
    /// Residual scale applied to the branch before each skip-LayerNorm.
    pub alpha: f32,
    pub encoder_eps: f32,
    pub embedding_eps: f32,
    pub rpe_q: bool,
    pub rpe_k: bool,
    pub rpe_v: bool,
}

impl Bt5Config {
    /// Parse `lc0/config.json`. Rejects features this port does not implement
    /// (smolgen, non-Mish activations, non-classical input format).
    pub fn from_json_str(s: &str) -> Result<Self, String> {
        let v: serde_json::Value = serde_json::from_str(s).map_err(|e| format!("config json: {e}"))?;
        let u = |k: &str| -> Result<usize, String> {
            v.get(k).and_then(|x| x.as_u64()).map(|x| x as usize).ok_or(format!("config: missing int {k}"))
        };
        let f = |k: &str| -> Result<f32, String> {
            v.get(k).and_then(|x| x.as_f64()).map(|x| x as f32).ok_or(format!("config: missing float {k}"))
        };
        let b = |k: &str| v.get(k).and_then(|x| x.as_bool()).unwrap_or(false);
        let i = |k: &str| v.get(k).and_then(|x| x.as_i64());
        if b("use_smolgen") {
            return Err("config: smolgen is not implemented".into());
        }
        for k in ["default_activation", "ffn_activation"] {
            if i(k) != Some(ACT_MISH) {
                return Err(format!("config: {k} = {:?}, only Mish (1) is implemented", i(k)));
            }
        }
        if i("input_format").unwrap_or(1) != 1 {
            return Err("config: only input_format 1 (classical 112 planes) is implemented".into());
        }
        let cfg = Self {
            hidden: u("embedding_size")?,
            layers: u("num_encoders")?,
            heads: u("num_heads")?,
            head_dim: u("head_dim")?,
            dff: u("dff_size")?,
            dense: u("embedding_dense_size")?,
            input_planes: u("input_planes")?,
            input_size: u("input_size")?,
            alpha: f("alpha")?,
            encoder_eps: f("encoder_eps")?,
            embedding_eps: f("embedding_eps")?,
            rpe_q: b("use_rpe_q"),
            rpe_k: b("use_rpe_k"),
            rpe_v: b("use_rpe_v"),
        };
        if cfg.heads * cfg.head_dim != cfg.hidden {
            return Err(format!("config: heads {} x head_dim {} != hidden {}", cfg.heads, cfg.head_dim, cfg.hidden));
        }
        if cfg.input_planes + cfg.dense != cfg.input_size {
            return Err(format!("config: input_planes {} + dense {} != input_size {}", cfg.input_planes, cfg.dense, cfg.input_size));
        }
        Ok(cfg)
    }

    /// Hidden states returned per position (embedding output + one per layer).
    pub fn num_states(&self) -> usize {
        self.layers + 1
    }
}

/// One encoder layer. Linear weights are `[out, in]` (torch `F.linear` layout).
struct Layer {
    q_w: Vec<f32>,
    q_b: Vec<f32>,
    k_w: Vec<f32>,
    k_b: Vec<f32>,
    v_w: Vec<f32>,
    v_b: Vec<f32>,
    dense_w: Vec<f32>,
    dense_b: Vec<f32>,
    ln1_g: Vec<f32>,
    ln1_b: Vec<f32>,
    ffn1_w: Vec<f32>,
    ffn1_b: Vec<f32>,
    ffn2_w: Vec<f32>,
    ffn2_b: Vec<f32>,
    ln2_g: Vec<f32>,
    ln2_b: Vec<f32>,
    /// RPE tables re-laid out head-major: `[heads][head_dim][225]`.
    rpe_q: Vec<f32>,
    rpe_k: Vec<f32>,
    rpe_v: Vec<f32>,
}

/// The loaded encoder.
pub struct Bt5Encoder {
    pub cfg: Bt5Config,
    emb_pre_w: Vec<f32>,
    emb_pre_b: Vec<f32>,
    emb_w: Vec<f32>,
    emb_b: Vec<f32>,
    emb_ln_g: Vec<f32>,
    emb_ln_b: Vec<f32>,
    mult_gate: Vec<f32>,
    add_gate: Vec<f32>,
    emb_ffn1_w: Vec<f32>,
    emb_ffn1_b: Vec<f32>,
    emb_ffn2_w: Vec<f32>,
    emb_ffn2_b: Vec<f32>,
    emb_ffn_ln_g: Vec<f32>,
    emb_ffn_ln_b: Vec<f32>,
    layers: Vec<Layer>,
    /// `bucket[q * 64 + k]`, the `_rpe_map` index.
    bucket: Vec<u16>,
}

/// `_rpe_map`: bucket of query square `q`, key square `k` (row-major squares).
pub fn rpe_bucket(q: usize, k: usize) -> usize {
    let (qr, qf) = ((q / 8) as isize, (q % 8) as isize);
    let (kr, kf) = ((k / 8) as isize, (k % 8) as isize);
    (15 * (qr - kr + 7) + (qf - kf + 7)) as usize
}

fn read_f32(st: &SafeTensors, name: &str, shape: &[usize]) -> Result<Vec<f32>, String> {
    let t = st.tensor(name).map_err(|e| format!("tensor {name}: {e}"))?;
    if t.dtype() != Dtype::F32 {
        return Err(format!("tensor {name}: dtype {:?}, expected F32", t.dtype()));
    }
    if t.shape() != shape {
        return Err(format!("tensor {name}: shape {:?}, expected {shape:?}", t.shape()));
    }
    let bytes = t.data();
    Ok(bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

/// `[d * heads + h][225]` (reference layout) -> `[h][d][225]`.
fn relayout_rpe(w: &[f32], heads: usize, head_dim: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; w.len()];
    for d in 0..head_dim {
        for h in 0..heads {
            let src = (d * heads + h) * RPE_BUCKETS;
            let dst = (h * head_dim + d) * RPE_BUCKETS;
            out[dst..dst + RPE_BUCKETS].copy_from_slice(&w[src..src + RPE_BUCKETS]);
        }
    }
    out
}

impl Bt5Encoder {
    /// Load from a release directory holding `config.json` and `model.safetensors`
    /// (the release's `lc0/` folder).
    pub fn load_dir(dir: impl AsRef<Path>) -> Result<Self, String> {
        let dir = dir.as_ref();
        Self::load(dir.join("config.json"), dir.join("model.safetensors"))
    }

    /// Load and shape-check every tensor against the config.
    pub fn load(config: impl AsRef<Path>, weights: impl AsRef<Path>) -> Result<Self, String> {
        let cfg_s = std::fs::read_to_string(config.as_ref())
            .map_err(|e| format!("{}: {e}", config.as_ref().display()))?;
        let cfg = Bt5Config::from_json_str(&cfg_s)?;
        let file = std::fs::File::open(weights.as_ref())
            .map_err(|e| format!("{}: {e}", weights.as_ref().display()))?;
        // SAFETY: read-only map of a weights file we do not modify while loaded.
        let mmap = unsafe { memmap2::Mmap::map(&file) }.map_err(|e| format!("mmap: {e}"))?;
        let st = SafeTensors::deserialize(&mmap).map_err(|e| format!("safetensors: {e}"))?;
        let (h, f, s) = (cfg.hidden, cfg.dff, SQUARES);
        let r = |n: &str, sh: &[usize]| read_f32(&st, n, sh);
        let mut layers = Vec::with_capacity(cfg.layers);
        for l in 0..cfg.layers {
            let p = |n: &str| format!("encoders.{l}.{n}");
            let rl = |n: &str, sh: &[usize]| read_f32(&st, &p(n), sh);
            let rpe = |n: &str| -> Result<Vec<f32>, String> {
                Ok(relayout_rpe(&rl(n, &[h, RPE_BUCKETS])?, cfg.heads, cfg.head_dim))
            };
            // Smolgen tensors must be empty: the config says it is off.
            let cw = st.tensor(&p("smolgen.compress_w")).map_err(|e| format!("{e}"))?;
            if cw.shape().iter().product::<usize>() != 0 {
                return Err(format!("layer {l}: non-empty smolgen weights"));
            }
            layers.push(Layer {
                q_w: rl("q_w", &[h, h])?,
                q_b: rl("q_b", &[h])?,
                k_w: rl("k_w", &[h, h])?,
                k_b: rl("k_b", &[h])?,
                v_w: rl("v_w", &[h, h])?,
                v_b: rl("v_b", &[h])?,
                dense_w: rl("dense_w", &[h, h])?,
                dense_b: rl("dense_b", &[h])?,
                ln1_g: rl("ln1_gammas", &[h])?,
                ln1_b: rl("ln1_betas", &[h])?,
                ffn1_w: rl("ffn_dense1_w", &[f, h])?,
                ffn1_b: rl("ffn_dense1_b", &[f])?,
                ffn2_w: rl("ffn_dense2_w", &[h, f])?,
                ffn2_b: rl("ffn_dense2_b", &[h])?,
                ln2_g: rl("ln2_gammas", &[h])?,
                ln2_b: rl("ln2_betas", &[h])?,
                rpe_q: rpe("rpe_q")?,
                rpe_k: rpe("rpe_k")?,
                rpe_v: rpe("rpe_v")?,
            });
        }
        let mut bucket = vec![0u16; s * s];
        for q in 0..s {
            for k in 0..s {
                bucket[q * s + k] = rpe_bucket(q, k) as u16;
            }
        }
        Ok(Self {
            emb_pre_w: r("ip_emb_pre_w", &[s * cfg.dense, s * 12])?,
            emb_pre_b: r("ip_emb_pre_b", &[s * cfg.dense])?,
            emb_w: r("ip_emb_w", &[h, cfg.input_size])?,
            emb_b: r("ip_emb_b", &[h])?,
            emb_ln_g: r("ip_emb_ln_gammas", &[h])?,
            emb_ln_b: r("ip_emb_ln_betas", &[h])?,
            mult_gate: r("ip_mult_gate", &[s, h])?,
            add_gate: r("ip_add_gate", &[s, h])?,
            emb_ffn1_w: r("ip_emb_ffn_dense1_w", &[f, h])?,
            emb_ffn1_b: r("ip_emb_ffn_dense1_b", &[f])?,
            emb_ffn2_w: r("ip_emb_ffn_dense2_w", &[h, f])?,
            emb_ffn2_b: r("ip_emb_ffn_dense2_b", &[h])?,
            emb_ffn_ln_g: r("ip_emb_ffn_ln_gammas", &[h])?,
            emb_ffn_ln_b: r("ip_emb_ffn_ln_betas", &[h])?,
            layers,
            bucket,
            cfg,
        })
    }

    /// Floats per position in [`Self::forward_states`]'s output.
    pub fn states_len(&self) -> usize {
        self.cfg.num_states() * SQUARES * self.cfg.hidden
    }

    /// Forward a batch of plane stacks (`[batch][112][64]`, as built by
    /// [`crate::encode::lc0_planes`]) and return every hidden state,
    /// `[batch][layers + 1][64][hidden]`.
    pub fn forward_states(&self, planes: &[f32], batch: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; batch * self.states_len()];
        self.forward_with(planes, batch, |state, x| {
            let per = SQUARES * self.cfg.hidden;
            for b in 0..batch {
                let dst = (b * self.cfg.num_states() + state) * per;
                out[dst..dst + per].copy_from_slice(&x[b * per..(b + 1) * per]);
            }
        });
        out
    }

    /// Forward a batch and return only the last layer, `[batch][64][hidden]`.
    pub fn forward_last(&self, planes: &[f32], batch: usize) -> Vec<f32> {
        let last = self.cfg.layers;
        let mut out = Vec::new();
        self.forward_with(planes, batch, |state, x| {
            if state == last {
                out = x.to_vec();
            }
        });
        out
    }

    /// Core forward. Calls `sink(state_index, x)` with `x = [batch * 64][hidden]`
    /// after the embedding (state 0) and after every layer (states 1..=layers).
    pub fn forward_with(&self, planes: &[f32], batch: usize, mut sink: impl FnMut(usize, &[f32])) {
        let c = &self.cfg;
        assert_eq!(planes.len(), batch * c.input_planes * SQUARES, "planes length != batch * 112 * 64");
        let mut x = self.embed(planes, batch);
        sink(0, &x);
        for (l, layer) in self.layers.iter().enumerate() {
            x = self.layer(&x, batch, layer);
            sink(l + 1, &x);
        }
    }

    /// Input embedding (`forward`, up to the first `_forward_encoder` call).
    fn embed(&self, planes: &[f32], batch: usize) -> Vec<f32> {
        let c = &self.cfg;
        let (h, s, np) = (c.hidden, SQUARES, c.input_planes);
        let rows = batch * s;
        // pos_info = planes[:, :12, :].transpose(1, 2).reshape(B, 64 * 12): index sq * 12 + plane.
        let mut pos_in = vec![0.0f32; batch * s * 12];
        for b in 0..batch {
            for p in 0..12 {
                for sq in 0..s {
                    pos_in[b * s * 12 + sq * 12 + p] = planes[(b * np + p) * s + sq];
                }
            }
        }
        let pos_info = linear(&pos_in, batch, &self.emb_pre_w, Some(&self.emb_pre_b), s * 12, s * c.dense, false);
        // x = cat([planes^T (112), pos_info (dense)], -1): [B * 64, input_size].
        let mut xin = vec![0.0f32; rows * c.input_size];
        for b in 0..batch {
            for sq in 0..s {
                let row = &mut xin[(b * s + sq) * c.input_size..(b * s + sq + 1) * c.input_size];
                for p in 0..np {
                    row[p] = planes[(b * np + p) * s + sq];
                }
                let src = (b * s + sq) * c.dense;
                row[np..].copy_from_slice(&pos_info[src..src + c.dense]);
            }
        }
        let mut x = linear(&xin, rows, &self.emb_w, Some(&self.emb_b), c.input_size, h, true);
        layer_norm_skip(&mut x, None, 1.0, &self.emb_ln_g, &self.emb_ln_b, c.embedding_eps, h);
        for r in 0..rows {
            let sq = r % s;
            let xr = &mut x[r * h..(r + 1) * h];
            let mg = &self.mult_gate[sq * h..(sq + 1) * h];
            let ag = &self.add_gate[sq * h..(sq + 1) * h];
            for j in 0..h {
                xr[j] = xr[j] * mg[j] + ag[j];
            }
        }
        let f1 = linear(&x, rows, &self.emb_ffn1_w, Some(&self.emb_ffn1_b), h, c.dff, true);
        let mut f2 = linear(&f1, rows, &self.emb_ffn2_w, Some(&self.emb_ffn2_b), c.dff, h, false);
        layer_norm_skip(&mut f2, Some(&x), c.alpha, &self.emb_ffn_ln_g, &self.emb_ffn_ln_b, c.embedding_eps, h);
        f2
    }

    /// One encoder layer (`_forward_encoder`).
    fn layer(&self, x: &[f32], batch: usize, l: &Layer) -> Vec<f32> {
        let c = &self.cfg;
        let (h, rows) = (c.hidden, batch * SQUARES);
        let q = linear(x, rows, &l.q_w, Some(&l.q_b), h, h, false);
        let k = linear(x, rows, &l.k_w, Some(&l.k_b), h, h, false);
        let v = linear(x, rows, &l.v_w, Some(&l.v_b), h, h, false);
        // Attention per (position, head); heads write disjoint column blocks.
        let heads: Vec<(usize, usize, Vec<f32>)> = (0..batch * c.heads)
            .into_par_iter()
            .map(|t| {
                let (b, hd) = (t / c.heads, t % c.heads);
                let off = b * SQUARES * h;
                let o = self.attend_head(&q[off..off + SQUARES * h], &k[off..off + SQUARES * h], &v[off..off + SQUARES * h], hd, l);
                (b, hd, o)
            })
            .collect();
        let mut att = vec![0.0f32; rows * h];
        for (b, hd, o) in heads {
            for qi in 0..SQUARES {
                let dst = (b * SQUARES + qi) * h + hd * c.head_dim;
                att[dst..dst + c.head_dim].copy_from_slice(&o[qi * c.head_dim..(qi + 1) * c.head_dim]);
            }
        }
        let mut x1 = linear(&att, rows, &l.dense_w, Some(&l.dense_b), h, h, false);
        layer_norm_skip(&mut x1, Some(x), c.alpha, &l.ln1_g, &l.ln1_b, c.encoder_eps, h);
        let f1 = linear(&x1, rows, &l.ffn1_w, Some(&l.ffn1_b), h, c.dff, true);
        let mut f2 = linear(&f1, rows, &l.ffn2_w, Some(&l.ffn2_b), c.dff, h, false);
        layer_norm_skip(&mut f2, Some(&x1), c.alpha, &l.ln2_g, &l.ln2_b, c.encoder_eps, h);
        f2
    }

    /// One head of one position. `q`, `k`, `v` are `[64][hidden]`; returns `[64][head_dim]`.
    fn attend_head(&self, q: &[f32], k: &[f32], v: &[f32], hd: usize, l: &Layer) -> Vec<f32> {
        let c = &self.cfg;
        let (s, dh, h, nb) = (SQUARES, c.head_dim, c.hidden, RPE_BUCKETS);
        let col = hd * dh;
        let wsz = dh * nb;
        let wq = &l.rpe_q[hd * wsz..(hd + 1) * wsz];
        let wk = &l.rpe_k[hd * wsz..(hd + 1) * wsz];
        let wv = &l.rpe_v[hd * wsz..(hd + 1) * wsz];
        // logits = q k^T  (64 x 64)
        let mut logits = vec![0.0f32; s * s];
        unsafe {
            matrixmultiply::sgemm(
                s, dh, s, 1.0,
                q.as_ptr().add(col), h as isize, 1,
                k.as_ptr().add(col), 1, h as isize,
                0.0, logits.as_mut_ptr(), s as isize, 1,
            );
        }
        // _rpe_logits("q"): sum_d q[qi, d] * rpe[d, h, qi, ki] = (q_h @ W_h)[qi, bucket(qi, ki)].
        // _rpe_logits("k"): sum_d k[ki, d] * rpe[d, h, qi, ki] = (k_h @ W_h)[ki, bucket(qi, ki)].
        let proj = |src: &[f32], w: &[f32]| -> Vec<f32> {
            let mut p = vec![0.0f32; s * nb];
            unsafe {
                matrixmultiply::sgemm(
                    s, dh, nb, 1.0,
                    src.as_ptr().add(col), h as isize, 1,
                    w.as_ptr(), nb as isize, 1,
                    0.0, p.as_mut_ptr(), nb as isize, 1,
                );
            }
            p
        };
        if c.rpe_q {
            let pq = proj(q, wq);
            for qi in 0..s {
                for ki in 0..s {
                    logits[qi * s + ki] += pq[qi * nb + self.bucket[qi * s + ki] as usize];
                }
            }
        }
        if c.rpe_k {
            let pk = proj(k, wk);
            for qi in 0..s {
                for ki in 0..s {
                    logits[qi * s + ki] += pk[ki * nb + self.bucket[qi * s + ki] as usize];
                }
            }
        }
        // attn * (1 / sqrt(head_dim)), then softmax over keys.
        let scale = 1.0f32 / (dh as f32).sqrt();
        for row in logits.chunks_exact_mut(s) {
            let mut m = f32::NEG_INFINITY;
            for x in row.iter_mut() {
                *x *= scale;
                m = m.max(*x);
            }
            let mut sum = 0.0f32;
            for x in row.iter_mut() {
                *x = (*x - m).exp();
                sum += *x;
            }
            let inv = 1.0 / sum;
            for x in row.iter_mut() {
                *x *= inv;
            }
        }
        // out = A v_h  (64 x dh)
        let mut out = vec![0.0f32; s * dh];
        unsafe {
            matrixmultiply::sgemm(
                s, s, dh, 1.0,
                logits.as_ptr(), s as isize, 1,
                v.as_ptr().add(col), h as isize, 1,
                0.0, out.as_mut_ptr(), dh as isize, 1,
            );
        }
        // _rpe_values: out[qi, d] += sum_ki A[qi, ki] * W[d, bucket(qi, ki)]
        //            = (S @ W^T)[qi, d] with S[qi, b] = A[qi, ki] where bucket(qi, ki) = b
        // (for fixed qi the bucket map is injective, so S is a scatter).
        if c.rpe_v {
            let mut sc = vec![0.0f32; s * nb];
            for qi in 0..s {
                for ki in 0..s {
                    sc[qi * nb + self.bucket[qi * s + ki] as usize] = logits[qi * s + ki];
                }
            }
            unsafe {
                matrixmultiply::sgemm(
                    s, nb, dh, 1.0,
                    sc.as_ptr(), nb as isize, 1,
                    wv.as_ptr(), 1, nb as isize,
                    1.0, out.as_mut_ptr(), dh as isize, 1,
                );
            }
        }
        out
    }
}

/// `_mish`, verbatim: `e = exp(x); n = e^2 + 2e; d = x / (n + 2)`,
/// `x <= -0.125 ? n * d : x - 2d`.
#[inline]
pub fn mish(x: f32) -> f32 {
    let e = x.exp();
    let n = e * e + 2.0 * e;
    let d = x / (n + 2.0);
    if x <= -0.125 { n * d } else { x - 2.0 * d }
}

/// `_layer_norm_with_skip` in place over rows of width `width`:
/// `out = data * alpha (+ skip)`, then `betas + gammas * (out - mean) / sqrt(var + eps)`
/// with the population variance.
pub fn layer_norm_skip(data: &mut [f32], skip: Option<&[f32]>, alpha: f32, g: &[f32], b: &[f32], eps: f32, width: usize) {
    data.par_chunks_mut(width).enumerate().for_each(|(r, row)| {
        for (j, x) in row.iter_mut().enumerate() {
            *x *= alpha;
            if let Some(s) = skip {
                *x += s[r * width + j];
            }
        }
        let mean = (row.iter().map(|&x| x as f64).sum::<f64>() / width as f64) as f32;
        let var = (row.iter().map(|&x| ((x - mean) as f64).powi(2)).sum::<f64>() / width as f64) as f32;
        let inv = 1.0 / (var + eps).sqrt();
        for (j, x) in row.iter_mut().enumerate() {
            *x = b[j] + g[j] * (*x - mean) * inv;
        }
    });
}

#[derive(Clone, Copy)]
struct SendPtr(*mut f32);
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}

/// `F.linear` (+ optional Mish): `y[rows][out] = x[rows][inp] @ w[out][inp]^T + b`.
/// Tiled over rows and output columns; tiles run in parallel on rayon.
fn linear(x: &[f32], rows: usize, w: &[f32], b: Option<&[f32]>, inp: usize, out: usize, mish_act: bool) -> Vec<f32> {
    debug_assert_eq!(x.len(), rows * inp);
    debug_assert_eq!(w.len(), out * inp);
    const TR: usize = 128;
    const TC: usize = 256;
    let mut y = vec![0.0f32; rows * out];
    let yp = SendPtr(y.as_mut_ptr());
    let nr = rows.div_ceil(TR);
    let nc = out.div_ceil(TC);
    (0..nr * nc).into_par_iter().for_each(|t| {
        let yp = yp;
        let (r0, c0) = ((t / nc) * TR, (t % nc) * TC);
        let (m, n) = (TR.min(rows - r0), TC.min(out - c0));
        // SAFETY: each tile writes the disjoint block y[r0..r0+m][c0..c0+n].
        unsafe {
            let c = yp.0.add(r0 * out + c0);
            matrixmultiply::sgemm(
                m, inp, n, 1.0,
                x.as_ptr().add(r0 * inp), inp as isize, 1,
                w.as_ptr().add(c0 * inp), 1, inp as isize,
                0.0, c, out as isize, 1,
            );
            for i in 0..m {
                let row = std::slice::from_raw_parts_mut(c.add(i * out), n);
                if let Some(b) = b {
                    for (j, v) in row.iter_mut().enumerate() {
                        *v += b[c0 + j];
                    }
                }
                if mish_act {
                    for v in row.iter_mut() {
                        *v = mish(*v);
                    }
                }
            }
        }
    });
    y
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The bucket formula reproduces `_rpe_map`'s one-hot placement
    /// `out[15 * (i - k + 7) + (j - l + 7), 64 * (i * 8 + j) + k * 8 + l] = 1`.
    #[test]
    fn rpe_bucket_matches_map() {
        for i in 0..8 {
            for j in 0..8 {
                for k in 0..8 {
                    for l in 0..8 {
                        let b = 15 * (i + 7 - k) + (j + 7 - l);
                        assert_eq!(rpe_bucket(i * 8 + j, k * 8 + l), b);
                    }
                }
            }
        }
    }

    #[test]
    fn mish_branches_agree_with_closed_form() {
        for i in -200..200 {
            let x = i as f32 * 0.05;
            let r = x * ((1.0 + x.exp()).ln()).tanh();
            assert!((mish(x) - r).abs() < 1e-5, "x={x} {} {r}", mish(x));
        }
    }

    #[test]
    fn linear_matches_naive() {
        let (rows, inp, out) = (130, 37, 300);
        let x: Vec<f32> = (0..rows * inp).map(|i| ((i * 7 % 13) as f32 - 6.0) * 0.1).collect();
        let w: Vec<f32> = (0..out * inp).map(|i| ((i * 5 % 11) as f32 - 5.0) * 0.1).collect();
        let b: Vec<f32> = (0..out).map(|i| i as f32 * 0.01).collect();
        let y = linear(&x, rows, &w, Some(&b), inp, out, false);
        for r in 0..rows {
            for o in 0..out {
                let mut s = b[o] as f64;
                for i in 0..inp {
                    s += (x[r * inp + i] * w[o * inp + i]) as f64;
                }
                assert!((y[r * out + o] as f64 - s).abs() < 1e-4);
            }
        }
    }
}
