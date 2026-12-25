//! NVMe-backed sharded episode/distillation cache with compact BF16 activations
//! and sparse top-K + uniform-tail teacher targets.
//!
//! Designed so Phase 2 scaling (`1.7B–4B+`) streams cached layer-`L` student
//! inputs and teacher targets from disk (e.g. 4 TB PCIe 5 NVMe) with a strictly
//! bounded RAM working set.

use std::collections::VecDeque;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use modgrad_transformer::lens::JldBasis;
use modgrad_transformer::model::GptModel;
use modgrad_transformer::seq::{BlockSaved, Segment};
use serde::{Deserialize, Serialize};

use crate::adapter::{AdapterGrads, MemoryAdapter};
use crate::distill::{standardise_rows, DistillConfig, LossParts, StudentInput, Target};

/// Convert an `f32` to IEEE/Brain-float16 bit representation using
/// round-to-nearest-even.
pub fn f32_to_bf16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

/// Convert BF16 bits back to `f32`.
pub fn bf16_bits_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

fn log_softmax_rows(logits: &[f32], vocab: usize) -> Vec<f32> {
    let mut out = logits.to_vec();
    for row in out.chunks_mut(vocab) {
        let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let lse = m + row.iter().map(|x| (x - m).exp()).sum::<f32>().ln();
        row.iter_mut().for_each(|x| *x -= lse);
    }
    out
}

/// Sparse teacher target storing BF16 standardized latent rows and top-`K`
/// vocabulary log-probabilities plus a uniform residual tail.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SparseTarget {
    pub cue_len: usize,
    pub d: usize,
    pub vocab: usize,
    pub top_k: usize,
    /// `[cue_len × d]` standardized hidden states encoded as BF16.
    pub z_bf16: Vec<u16>,
    /// `[cue_len × top_k]` token IDs for the top-`K` probabilities per row.
    pub top_ids: Vec<u32>,
    /// `[cue_len × top_k]` log-probabilities matching `top_ids`.
    pub top_logp: Vec<f32>,
    /// `[cue_len]` uniform probability assigned to each non-top-`K` token.
    pub tail_prob: Vec<f32>,
    /// `[cue_len]` log-probability corresponding to `tail_prob`.
    pub tail_logp: Vec<f32>,
}

impl SparseTarget {
    /// Compress a dense [`Target`] into top-`top_k` + uniform tail representation.
    pub fn from_dense(target: &Target, d: usize, vocab: usize, top_k: usize) -> Self {
        let cue_len = target.cue_len;
        let k = top_k.clamp(1, vocab);
        assert_eq!(target.z.len(), cue_len * d);
        assert_eq!(target.logp.len(), cue_len * vocab);

        let z_bf16: Vec<u16> = target.z.iter().map(|&v| f32_to_bf16_bits(v)).collect();
        let mut top_ids = Vec::with_capacity(cue_len * k);
        let mut top_logp = Vec::with_capacity(cue_len * k);
        let mut tail_prob = Vec::with_capacity(cue_len);
        let mut tail_logp = Vec::with_capacity(cue_len);

        let mut idxs: Vec<usize> = (0..vocab).collect();
        let rest_n = vocab.saturating_sub(k);
        for row in target.logp.chunks_exact(vocab) {
            idxs.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
            let mut sum_top = 0.0f64;
            for &id in &idxs[..k] {
                let lp = row[id];
                top_ids.push(id as u32);
                top_logp.push(lp);
                sum_top += (lp as f64).exp();
            }
            if rest_n == 0 {
                tail_prob.push(0.0);
                tail_logp.push(0.0);
            } else {
                let tp = ((1.0 - sum_top).max(0.0) / rest_n as f64) as f32;
                let tl = if tp > 0.0 { tp.ln() } else { -80.0 };
                tail_prob.push(tp);
                tail_logp.push(tl);
            }
        }

        Self {
            cue_len,
            d,
            vocab,
            top_k: k,
            z_bf16,
            top_ids,
            top_logp,
            tail_prob,
            tail_logp,
        }
    }

    /// Decode BF16 standardized latent rows back to `f32`.
    pub fn z_f32(&self) -> Vec<f32> {
        self.z_bf16.iter().map(|&b| bf16_bits_to_f32(b)).collect()
    }
}

/// Compact BF16 representation of a cached [`StudentInput`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompactStudentInput {
    pub layer: usize,
    pub start: usize,
    pub len: usize,
    pub d: usize,
    pub h_bf16: Vec<u16>,
}

impl CompactStudentInput {
    pub fn from_input(inp: &StudentInput, d: usize) -> Self {
        assert_eq!(inp.h.len(), inp.len * d);
        Self {
            layer: inp.layer,
            start: inp.start,
            len: inp.len,
            d,
            h_bf16: inp.h.iter().map(|&v| f32_to_bf16_bits(v)).collect(),
        }
    }

    pub fn to_input(&self) -> StudentInput {
        StudentInput {
            layer: self.layer,
            h: self.h_bf16.iter().map(|&b| bf16_bits_to_f32(b)).collect(),
            start: self.start,
            len: self.len,
        }
    }
}

/// One serialized episode distillation cue stored in an [`NvmeShardCache`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CachedEpisodeCue {
    pub episode_id: u64,
    pub fact_idx: usize,
    pub input: CompactStudentInput,
    pub target: SparseTarget,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ShardEntry {
    shard_id: usize,
    offset: u64,
    len: u64,
}

/// Sequential sharded on-disk cache for [`CachedEpisodeCue`] records with a
/// bounded FIFO/clock RAM working set.
pub struct NvmeShardCache {
    dir: PathBuf,
    max_shard_bytes: u64,
    max_ram_items: usize,
    index: Vec<ShardEntry>,
    cur_shard_id: usize,
    cur_shard_bytes: u64,
    ram_cache: VecDeque<(usize, CachedEpisodeCue)>,
}

impl NvmeShardCache {
    /// Open or create a shard cache at `dir`.
    pub fn open(dir: impl AsRef<Path>, max_shard_bytes: u64, max_ram_items: usize) -> io::Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        fs::create_dir_all(&dir)?;
        let index_path = dir.join("index.bin");
        let index: Vec<ShardEntry> = if index_path.exists() {
            let bytes = fs::read(&index_path)?;
            bincode::deserialize(&bytes)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?
        } else {
            Vec::new()
        };
        let (cur_shard_id, cur_shard_bytes) = if let Some(last) = index.last() {
            let p = Self::shard_path(&dir, last.shard_id);
            let sz = fs::metadata(p).map(|m| m.len()).unwrap_or(last.offset + last.len);
            (last.shard_id, sz)
        } else {
            (0, 0)
        };
        Ok(Self {
            dir,
            max_shard_bytes: max_shard_bytes.max(1),
            max_ram_items,
            index,
            cur_shard_id,
            cur_shard_bytes,
            ram_cache: VecDeque::new(),
        })
    }

    fn shard_path(dir: &Path, shard_id: usize) -> PathBuf {
        dir.join(format!("shard_{shard_id:04}.bin"))
    }

    pub fn len(&self) -> usize {
        self.index.len()
    }

    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    pub fn num_shards(&self) -> usize {
        if self.index.is_empty() {
            0
        } else {
            self.index.iter().map(|e| e.shard_id + 1).max().unwrap_or(0)
        }
    }

    pub fn ram_cached_len(&self) -> usize {
        self.ram_cache.len()
    }

    /// Append one record, rotating to a new shard file once `max_shard_bytes`
    /// would be exceeded. Returns the assigned global item index.
    pub fn push(&mut self, item: &CachedEpisodeCue) -> io::Result<usize> {
        let payload = bincode::serialize(item)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let record_len = 8u64 + payload.len() as u64;
        if self.cur_shard_bytes > 0 && self.cur_shard_bytes + record_len > self.max_shard_bytes {
            self.cur_shard_id += 1;
            self.cur_shard_bytes = 0;
        }
        let spath = Self::shard_path(&self.dir, self.cur_shard_id);
        let mut f = OpenOptions::new().create(true).append(true).open(spath)?;
        let offset = self.cur_shard_bytes;
        f.write_all(&(payload.len() as u64).to_le_bytes())?;
        f.write_all(&payload)?;
        self.cur_shard_bytes += record_len;
        let idx = self.index.len();
        self.index.push(ShardEntry {
            shard_id: self.cur_shard_id,
            offset,
            len: payload.len() as u64,
        });
        Ok(idx)
    }

    /// Persist the shard manifest (`index.bin`) so the cache can be reopened.
    pub fn flush_index(&self) -> io::Result<()> {
        let bytes = bincode::serialize(&self.index)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        fs::write(self.dir.join("index.bin"), bytes)
    }

    /// Read item `idx` via the bounded RAM cache or `seek + read_exact` on disk.
    pub fn get(&mut self, idx: usize) -> io::Result<CachedEpisodeCue> {
        if let Some(pos) = self.ram_cache.iter().position(|(k, _)| *k == idx) {
            return Ok(self.ram_cache[pos].1.clone());
        }
        let entry = self
            .index
            .get(idx)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "shard index out of range"))?;
        let mut f = File::open(Self::shard_path(&self.dir, entry.shard_id))?;
        f.seek(SeekFrom::Start(entry.offset))?;
        let mut len_buf = [0u8; 8];
        f.read_exact(&mut len_buf)?;
        let n = u64::from_le_bytes(len_buf);
        if n != entry.len {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "shard length mismatch"));
        }
        let mut buf = vec![0u8; n as usize];
        f.read_exact(&mut buf)?;
        let item: CachedEpisodeCue = bincode::deserialize(&buf)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        if self.max_ram_items > 0 {
            if self.ram_cache.len() >= self.max_ram_items {
                self.ram_cache.pop_front();
            }
            self.ram_cache.push_back((idx, item.clone()));
        }
        Ok(item)
    }
}

/// Student forward/backward directly against a [`SparseTarget`], avoiding
/// allocation of `[cue_len × vocab]` teacher log-probabilities. Supports
/// optional [`JldBasis`] projection on the latent MSE term.
pub fn student_grads_sparse(
    model: &GptModel,
    ad: &MemoryAdapter,
    bank: &[f32],
    inp: &StudentInput,
    target: &SparseTarget,
    cfg: &DistillConfig,
    jld: Option<&JldBasis>,
) -> (LossParts, AdapterGrads, Vec<f32>) {
    let (d, vocab) = (model.config.model_dim.get(), model.config.vocab_size.get());
    let nb = model.blocks.len();
    let at_lat = cfg.latent.layer;
    assert!(ad.layer < at_lat && at_lat < nb);
    assert_eq!(inp.layer, ad.layer);
    assert_eq!(inp.len - inp.start, target.cue_len);
    assert_eq!(target.d, d);
    assert_eq!(target.vocab, vocab);

    let segs = [Segment { start: 0, len: inp.len }];
    let start = inp.start;
    let mut h = inp.h.clone();
    let pm = ad.prepare_rows(bank);
    let (delta, rc) = ad.forward(&h, &pm);
    for (x, dx) in h.iter_mut().zip(&delta) {
        *x += dx;
    }
    let mut saved: Vec<BlockSaved> = vec![BlockSaved::default(); nb];
    let mut zs = Vec::new();
    for li in ad.layer + 1..nb {
        model.blocks[li].forward_seq(&mut h, &segs, &model.rope, &model.lambdas, Some(&mut saved[li]));
        if li == at_lat {
            zs = standardise_rows(&cfg.latent, &h[start * d..]);
        }
    }

    let z_target = target.z_f32();
    let mut dz = vec![0.0f32; target.cue_len * d];
    let latent = if let Some(basis) = jld {
        let k = basis.k;
        let denom = (target.cue_len * k) as f32;
        let scale = cfg.w_latent / denom;
        let mut acc = 0.0f32;
        for r in 0..target.cue_len {
            let sr = &zs[r * d..(r + 1) * d];
            let tr = &z_target[r * d..(r + 1) * d];
            let err: Vec<f32> = sr.iter().zip(tr).map(|(a, b)| a - b).collect();
            let proj = basis.project(&err);
            acc += proj.iter().map(|&v| v * v).sum::<f32>();
            let dzr = &mut dz[r * d..(r + 1) * d];
            for (m, &pv) in proj.iter().enumerate() {
                let brow = &basis.basis[m * d..(m + 1) * d];
                for j in 0..d {
                    dzr[j] += pv * brow[j];
                }
            }
            for j in 0..d {
                dzr[j] *= 2.0 * scale * cfg.latent.inv_sd[j];
            }
        }
        acc * scale
    } else {
        let n_el = (target.cue_len * d) as f32;
        let mut acc = 0.0f32;
        for (i, (s, t)) in zs.iter().zip(&z_target).enumerate() {
            let e = s - t;
            acc += e * e;
            dz[i] = cfg.w_latent * 2.0 * e * cfg.latent.inv_sd[i % d] / n_el;
        }
        acc * cfg.w_latent / n_el
    };

    let rows: Vec<usize> = (start..inp.len).collect();
    let (logits, _) = model.logits_rows(&h, &rows);
    let logq = log_softmax_rows(&logits, vocab);
    let nr = rows.len() as f32;
    let k = target.top_k;
    let mut kl = 0.0f32;
    let mut dlogits = vec![0.0f32; logits.len()];
    for r in 0..rows.len() {
        let lq = &logq[r * vocab..(r + 1) * vocab];
        let dl = &mut dlogits[r * vocab..(r + 1) * vocab];
        let tp = target.tail_prob[r];
        let tl = target.tail_logp[r];
        // Initialize every vocab entry with the uniform tail contribution.
        if tp > 0.0 {
            for v in 0..vocab {
                kl += tp * (tl - lq[v]);
                dl[v] = cfg.w_kl * (lq[v].exp() - tp) / nr;
            }
        } else {
            for v in 0..vocab {
                dl[v] = cfg.w_kl * lq[v].exp() / nr;
            }
        }
        // Overwrite the top-K entries with their exact teacher probabilities.
        let ids = &target.top_ids[r * k..(r + 1) * k];
        let lps = &target.top_logp[r * k..(r + 1) * k];
        for (&id, &lp) in ids.iter().zip(lps) {
            let v = id as usize;
            let p = lp.exp();
            if tp > 0.0 {
                kl -= tp * (tl - lq[v]);
            }
            kl += p * (lp - lq[v]);
            dl[v] = cfg.w_kl * (lq[v].exp() - p) / nr;
        }
    }
    kl *= cfg.w_kl / nr;

    let mut dh = vec![0.0f32; h.len()];
    model.backward_logits_rows(&h, &rows, &dlogits, &mut dh);
    for li in (ad.layer + 1..nb).rev() {
        if li == at_lat {
            for (g, dzi) in dh[start * d..].iter_mut().zip(&dz) {
                *g += dzi;
            }
        }
        model.blocks[li].backward_seq_input(&mut dh, &saved[li], &segs, &model.rope, &model.lambdas);
    }
    let (g, dbank) = ad.backward_rows(&pm, &rc, &dh);
    (LossParts { latent, kl }, g, dbank)
}

/// Packed-segment batched version of [`student_grads_sparse`].
///
/// Packs all `batch` cues into a single contiguous tensor and `segs` slice so
/// the adapter, transformer blocks, and LM head each run once per step (much
/// larger `m` for hipBLAS, fewer PCIe syncs). Each item carries a positive
/// `sample_weight` (e.g. from `AdaptivePainFocus`) normalized by the batch
/// weight sum.
pub fn student_grads_batched_sparse(
    model: &GptModel,
    ad: &MemoryAdapter,
    bank: &[f32],
    batch: &[(&StudentInput, &SparseTarget, f32)],
    cfg: &DistillConfig,
    jld: Option<&JldBasis>,
) -> (LossParts, AdapterGrads, Vec<f32>) {
    assert!(!batch.is_empty(), "empty batch");
    let (d, vocab) = (model.config.model_dim.get(), model.config.vocab_size.get());
    let nb = model.blocks.len();
    let at_lat = cfg.latent.layer;
    assert!(ad.layer < at_lat && at_lat < nb);

    let mut total_len = 0usize;
    let mut total_cue_rows = 0usize;
    let mut w_sum = 0.0f32;
    for &(inp, target, w) in batch {
        assert_eq!(inp.layer, ad.layer);
        assert_eq!(inp.len - inp.start, target.cue_len);
        assert_eq!(target.d, d);
        assert_eq!(target.vocab, vocab);
        assert!(w >= 0.0 && w.is_finite());
        total_len += inp.len;
        total_cue_rows += target.cue_len;
        w_sum += w;
    }
    let inv_w_sum = if w_sum > 0.0 { 1.0 / w_sum } else { 0.0 };

    let mut h_packed = Vec::with_capacity(total_len * d);
    let mut segs = Vec::with_capacity(batch.len());
    let mut cue_offsets = Vec::with_capacity(batch.len());
    let mut all_cue_rows = Vec::with_capacity(total_cue_rows);
    let mut offset = 0usize;
    for &(inp, target, _) in batch {
        h_packed.extend_from_slice(&inp.h);
        segs.push(Segment { start: offset, len: inp.len });
        let cue_start = offset + inp.start;
        cue_offsets.push((cue_start, target.cue_len));
        for r in cue_start..cue_start + target.cue_len {
            all_cue_rows.push(r);
        }
        offset += inp.len;
    }

    let pm = ad.prepare_rows(bank);
    let (delta, rc) = ad.forward(&h_packed, &pm);
    for (x, dx) in h_packed.iter_mut().zip(&delta) {
        *x += dx;
    }
    let mut saved: Vec<BlockSaved> = vec![BlockSaved::default(); nb];
    let mut lat_h: Vec<f32> = Vec::new();
    for li in ad.layer + 1..nb {
        model.blocks[li].forward_seq(&mut h_packed, &segs, &model.rope, &model.lambdas, Some(&mut saved[li]));
        if li == at_lat {
            lat_h = h_packed.clone();
        }
    }

    let mut dz_packed = vec![0.0f32; total_len * d];
    let mut latent_total = 0.0f32;
    for (bi, &(_, target, w)) in batch.iter().enumerate() {
        let wn = w * inv_w_sum;
        if wn == 0.0 {
            continue;
        }
        let (cue_start, cue_len) = cue_offsets[bi];
        let zs = standardise_rows(&cfg.latent, &lat_h[cue_start * d..(cue_start + cue_len) * d]);
        let z_target = target.z_f32();
        let dz_slice = &mut dz_packed[cue_start * d..(cue_start + cue_len) * d];
        if let Some(basis) = jld {
            let k = basis.k;
            let denom = (cue_len * k) as f32;
            let scale = cfg.w_latent / denom;
            let mut acc = 0.0f32;
            for r in 0..cue_len {
                let sr = &zs[r * d..(r + 1) * d];
                let tr = &z_target[r * d..(r + 1) * d];
                let err: Vec<f32> = sr.iter().zip(tr).map(|(a, b)| a - b).collect();
                let proj = basis.project(&err);
                acc += proj.iter().map(|&v| v * v).sum::<f32>();
                let dzr = &mut dz_slice[r * d..(r + 1) * d];
                for (m, &pv) in proj.iter().enumerate() {
                    let brow = &basis.basis[m * d..(m + 1) * d];
                    for j in 0..d {
                        dzr[j] += pv * brow[j];
                    }
                }
                for j in 0..d {
                    dzr[j] *= 2.0 * wn * scale * cfg.latent.inv_sd[j];
                }
            }
            latent_total += wn * acc * scale;
        } else {
            let n_el = (cue_len * d) as f32;
            let mut acc = 0.0f32;
            for (i, (s, t)) in zs.iter().zip(&z_target).enumerate() {
                let e = s - t;
                acc += e * e;
                dz_slice[i] = wn * cfg.w_latent * 2.0 * e * cfg.latent.inv_sd[i % d] / n_el;
            }
            latent_total += wn * acc * cfg.w_latent / n_el;
        }
    }

    let (logits, _) = model.logits_rows(&h_packed, &all_cue_rows);
    let logq = log_softmax_rows(&logits, vocab);
    let mut dlogits = vec![0.0f32; logits.len()];
    let mut kl_total = 0.0f32;
    let mut row_cursor = 0usize;
    for &(_, target, w) in batch {
        let wn = w * inv_w_sum;
        let nr = target.cue_len as f32;
        let k = target.top_k;
        let mut item_kl = 0.0f32;
        for r in 0..target.cue_len {
            let g_row = row_cursor + r;
            if wn == 0.0 {
                continue;
            }
            let lq = &logq[g_row * vocab..(g_row + 1) * vocab];
            let dl = &mut dlogits[g_row * vocab..(g_row + 1) * vocab];
            let tp = target.tail_prob[r];
            let tl = target.tail_logp[r];
            let coef = wn * cfg.w_kl / nr;
            if tp > 0.0 {
                for v in 0..vocab {
                    item_kl += tp * (tl - lq[v]);
                    dl[v] = coef * (lq[v].exp() - tp);
                }
            } else {
                for v in 0..vocab {
                    dl[v] = coef * lq[v].exp();
                }
            }
            let ids = &target.top_ids[r * k..(r + 1) * k];
            let lps = &target.top_logp[r * k..(r + 1) * k];
            for (&id, &lp) in ids.iter().zip(lps) {
                let v = id as usize;
                let p = lp.exp();
                if tp > 0.0 {
                    item_kl -= tp * (tl - lq[v]);
                }
                item_kl += p * (lp - lq[v]);
                dl[v] = coef * (lq[v].exp() - p);
            }
        }
        kl_total += wn * item_kl * cfg.w_kl / nr;
        row_cursor += target.cue_len;
    }

    let mut dh = vec![0.0f32; total_len * d];
    model.backward_logits_rows(&h_packed, &all_cue_rows, &dlogits, &mut dh);
    for li in (ad.layer + 1..nb).rev() {
        if li == at_lat {
            for (g, &dzi) in dh.iter_mut().zip(&dz_packed) {
                *g += dzi;
            }
        }
        model.blocks[li].backward_seq_input(&mut dh, &saved[li], &segs, &model.rope, &model.lambdas);
    }
    let (g, dbank) = ad.backward_rows(&pm, &rc, &dh);
    (LossParts { latent: latent_total, kl: kl_total }, g, dbank)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distill::{student_grads, student_input, teacher};
    use crate::keys::LayerStats;
    use modgrad_compute::neuron::SimpleRng;
    use modgrad_transformer::seq::tiny_llama_model;

    #[test]
    fn sparse_target_matches_dense_when_full_vocab() {
        let model = tiny_llama_model(9);
        let d = model.config.model_dim.get();
        let vocab = model.config.vocab_size.get();
        let ad = MemoryAdapter::from_heads(&model, 1, &[0, 1], 0.0);
        let mut rng = SimpleRng::new(9);
        let bank: Vec<f32> = (0..4 * d).map(|_| rng.next_normal() * 0.2).collect();
        let rows: Vec<f32> = (0..8 * d).map(|_| rng.next_normal()).collect();
        let cfg = DistillConfig {
            latent: LayerStats::from_rows(2, &rows, d),
            w_latent: 1.0,
            w_kl: 0.7,
        };
        let target = teacher(&model, &[3, 14, 15], &[6, 5, 35], &cfg.latent);
        let sparse = SparseTarget::from_dense(&target, d, vocab, vocab);
        let inp = student_input(&model, ad.layer, &[7, 8], &[6, 5, 35]);

        let (ld, _, db_d) = student_grads(&model, &ad, &bank, &inp, &target, &cfg);
        let (ls, _, db_s) = student_grads_sparse(&model, &ad, &bank, &inp, &sparse, &cfg, None);
        assert!(
            (ld.latent - ls.latent).abs() < 5e-3,
            "latent mismatch: dense={} sparse={}",
            ld.latent,
            ls.latent
        );
        assert!(
            (ld.kl - ls.kl).abs() < 5e-3,
            "kl mismatch: dense={} sparse={}",
            ld.kl,
            ls.kl
        );
        let dot: f64 = db_d.iter().zip(&db_s).map(|(&a, &b)| a as f64 * b as f64).sum();
        let na: f64 = db_d.iter().map(|&a| (a as f64).powi(2)).sum::<f64>().sqrt();
        let nb: f64 = db_s.iter().map(|&b| (b as f64).powi(2)).sum::<f64>().sqrt();
        let cos = dot / (na * nb).max(1e-12);
        assert!(cos > 0.999, "dbank cosine={cos}");
    }

    #[test]
    fn nvme_shard_cache_rotates_and_reloads() {
        let dir = std::env::temp_dir().join(format!("modgrad_nvme_cache_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let items: Vec<CachedEpisodeCue> = (0..12)
            .map(|i| CachedEpisodeCue {
                episode_id: 100 + i as u64,
                fact_idx: i % 5,
                input: CompactStudentInput {
                    layer: 22,
                    start: 2,
                    len: 4,
                    d: 4,
                    h_bf16: (0..16).map(|j| f32_to_bf16_bits((i * 16 + j) as f32 * 0.25)).collect(),
                },
                target: SparseTarget {
                    cue_len: 2,
                    d: 4,
                    vocab: 8,
                    top_k: 2,
                    z_bf16: (0..8).map(|j| f32_to_bf16_bits((i + j) as f32 * 0.5)).collect(),
                    top_ids: vec![0, 1, 2, 3],
                    top_logp: vec![-0.5, -1.2, -0.4, -1.5],
                    tail_prob: vec![0.05, 0.04],
                    tail_logp: vec![0.05f32.ln(), 0.04f32.ln()],
                },
            })
            .collect();

        {
            let mut cache = NvmeShardCache::open(&dir, 512, 3).unwrap();
            for item in &items {
                cache.push(item).unwrap();
            }
            cache.flush_index().unwrap();
            assert!(cache.num_shards() > 1, "expected shard rotation");
        }

        let mut reopened = NvmeShardCache::open(&dir, 512, 3).unwrap();
        assert_eq!(reopened.len(), 12);
        let order = [11, 0, 7, 3, 9, 2, 10, 5, 1, 8, 4, 6];
        for idx in order {
            let got = reopened.get(idx).unwrap();
            let want = &items[idx];
            assert_eq!(got.episode_id, want.episode_id);
            assert_eq!(got.fact_idx, want.fact_idx);
            assert_eq!(got.input.h_bf16, want.input.h_bf16);
            assert_eq!(got.target.z_bf16, want.target.z_bf16);
            assert_eq!(got.target.top_ids, want.target.top_ids);
            assert!(reopened.ram_cached_len() <= 3, "RAM cap exceeded: {}", reopened.ram_cached_len());
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn batched_sparse_matches_sum_of_single_items() {
        let model = tiny_llama_model(11);
        let d = model.config.model_dim.get();
        let vocab = model.config.vocab_size.get();
        let ad = MemoryAdapter::from_heads(&model, 1, &[0, 1], 0.0);
        let mut rng = SimpleRng::new(11);
        let bank: Vec<f32> = (0..4 * d).map(|_| rng.next_normal() * 0.2).collect();
        let rows: Vec<f32> = (0..8 * d).map(|_| rng.next_normal()).collect();
        let cfg = DistillConfig {
            latent: LayerStats::from_rows(2, &rows, d),
            w_latent: 1.0,
            w_kl: 0.8,
        };

        let items: [(Vec<u32>, Vec<u32>, Vec<u32>, f32); 3] = [
            (vec![3, 14], vec![7], vec![6, 5, 35], 1.5),      // total len 4
            (vec![9, 2, 11], vec![4, 8], vec![12, 19, 3], 0.5), // total len 5
            (vec![15], vec![], vec![21, 1, 10], 2.0),         // total len 3
        ];
        let mut inps = Vec::new();
        let mut targets = Vec::new();
        let mut weights = Vec::new();
        for (ctx, filler, cue, w) in &items {
            let tg = teacher(&model, ctx, cue, &cfg.latent);
            targets.push(SparseTarget::from_dense(&tg, d, vocab, 8.min(vocab)));
            inps.push(student_input(&model, ad.layer, filler, cue));
            weights.push(*w);
        }
        let batch: Vec<(&StudentInput, &SparseTarget, f32)> = inps
            .iter()
            .zip(&targets)
            .zip(&weights)
            .map(|((inp, tg), &w)| (inp, tg, w))
            .collect();
        let w_sum: f32 = weights.iter().sum();

        let k = 4.min(d);
        let mut basis_rows = vec![0.0f32; k * d];
        for i in 0..k {
            basis_rows[i * d + (i * 5) % d] = 1.0;
        }
        let jld = JldBasis {
            k,
            d,
            basis: basis_rows,
            eigenvalues: vec![1.0; k],
            trace: k as f32,
        };

        let cosine = |a: &[f32], b: &[f32]| -> f64 {
            let dot: f64 = a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum();
            let na: f64 = a.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
            let nb: f64 = b.iter().map(|&y| (y as f64).powi(2)).sum::<f64>().sqrt();
            dot / (na * nb).max(1e-12)
        };

        for (label, jopt) in [("no_jld", None), ("with_jld", Some(&jld))] {
            let (lb, gb, dbb) = student_grads_batched_sparse(&model, &ad, &bank, &batch, &cfg, jopt);
            let (mut lat_ref, mut kl_ref) = (0.0f32, 0.0f32);
            let mut db_ref = vec![0.0f32; bank.len()];
            let mut wq_ref = vec![0.0f32; gb.wq.len()];
            let mut wo_ref = vec![0.0f32; gb.wo.len()];
            for &(inp, tg, w) in &batch {
                let wn = w / w_sum;
                let (l1, g1, db1) = student_grads_sparse(&model, &ad, &bank, inp, tg, &cfg, jopt);
                lat_ref += wn * l1.latent;
                kl_ref += wn * l1.kl;
                for (a, &b) in db_ref.iter_mut().zip(&db1) { *a += wn * b; }
                for (a, &b) in wq_ref.iter_mut().zip(&g1.wq) { *a += wn * b; }
                for (a, &b) in wo_ref.iter_mut().zip(&g1.wo) { *a += wn * b; }
            }
            assert!(
                (lb.latent - lat_ref).abs() < 1e-4,
                "{label} latent: {} vs {lat_ref}",
                lb.latent
            );
            assert!(
                (lb.kl - kl_ref).abs() < 1e-4,
                "{label} kl: {} vs {kl_ref}",
                lb.kl
            );
            assert!(cosine(&dbb, &db_ref) > 0.9999, "{label} dbank cos={}", cosine(&dbb, &db_ref));
            assert!(cosine(&gb.wq, &wq_ref) > 0.9999, "{label} wq cos={}", cosine(&gb.wq, &wq_ref));
            assert!(cosine(&gb.wo, &wo_ref) > 0.9999, "{label} wo cos={}", cosine(&gb.wo, &wo_ref));
        }
    }
}
