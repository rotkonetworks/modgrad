//! Thin bridge between `modgrad_memory::experience::FeltEpisodicMemory` and
//! `CmmMemory`'s read-only episodic recall channel (`[sink; B; E; A]`).
//!
//! Keeps zero duplicated store state: `FeltEpisodicMemory` owns storage,
//! affect tagging, and retention; this module only converts pure latent
//! `ExperienceSnapshot`s to and from token-major [`Recall`] tensors.

use modgrad_autograd::{Ops, Tensor};
use modgrad_memory::experience::{Affect, ExperienceSnapshot, ExperienceToken};

use super::ctm::BlockState;
use super::memory::{CmmState, Recall};

/// Capture a pure internal latent snapshot from batch member `row` of `st`
/// (zero raw observations and zero affect floats inside `tokens`).
pub fn snapshot_from_state(
    st: &BlockState<Tensor, CmmState<Tensor>>,
    row: usize,
    affect: Affect,
) -> ExperienceSnapshot {
    let d = st.z.cols;
    let tokens = st
        .extract_latent_tokens(row)
        .into_iter()
        .map(|(role, tick, pos, vec)| ExperienceToken { role, tick, pos, vec })
        .collect();
    ExperienceSnapshot {
        enc_dim: d,
        tokens,
        affect,
    }
}

fn mean_vec(vecs: &[&[f32]], d: usize) -> Option<Vec<f32>> {
    if vecs.is_empty() {
        return None;
    }
    let mut out = vec![0.0f32; d];
    for v in vecs {
        for (dst, &src) in out.iter_mut().zip(v.iter().take(d)) {
            *dst += src;
        }
    }
    let inv = 1.0 / vecs.len() as f32;
    for dst in &mut out {
        *dst *= inv;
    }
    Some(out)
}

fn fit_dim(v: &[f32], d: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; d];
    let n = v.len().min(d);
    out[..n].copy_from_slice(&v[..n]);
    out
}

/// Deterministically extract up to `k` pure-latent recall vectors of width `d`
/// from an [`ExperienceSnapshot`], matching `warlok-sim`'s `CmmState::extract_recall_tokens`:
/// - Slot 0: `role == 0` (`z`), falling back to LTM mean then STM mean.
/// - Slot 1 (if `k >= 2`): elementwise mean of `role == 2` (`mem.b`) tokens
///   (falling back to mean of `role == 1` STM tokens).
/// - Slots `2..k`: individual `role == 2` LTM rows in order, then `role == 3` sync chunks.
pub fn extract_recall_vectors(snap: &ExperienceSnapshot, d: usize, k: usize) -> Vec<Vec<f32>> {
    if k == 0 || d == 0 {
        return Vec::new();
    }
    let z_tok = snap.tokens.iter().find(|t| t.role == 0).map(|t| t.vec.as_slice());
    let stm_vecs: Vec<&[f32]> = snap.tokens.iter().filter(|t| t.role == 1).map(|t| t.vec.as_slice()).collect();
    let ltm_vecs: Vec<&[f32]> = snap.tokens.iter().filter(|t| t.role == 2).map(|t| t.vec.as_slice()).collect();
    let sync_vecs: Vec<&[f32]> = snap.tokens.iter().filter(|t| t.role == 3).map(|t| t.vec.as_slice()).collect();

    let ltm_mean = mean_vec(&ltm_vecs, d);
    let stm_mean = mean_vec(&stm_vecs, d);

    let mut out = Vec::with_capacity(k);
    // Slot 0: z (fallback to LTM mean or STM mean)
    if let Some(z) = z_tok {
        out.push(fit_dim(z, d));
    } else if let Some(ref m) = ltm_mean {
        out.push(m.clone());
    } else if let Some(ref m) = stm_mean {
        out.push(m.clone());
    } else {
        return out;
    }

    if k == 1 {
        return out;
    }

    // Slot 1: mean LTM bank B (fallback to mean STM)
    if let Some(m) = ltm_mean {
        out.push(m);
    } else if let Some(m) = stm_mean {
        out.push(m);
    }

    // Slots 2..k: individual LTM rows, then sync chunks
    for &v in ltm_vecs.iter().chain(sync_vecs.iter()) {
        if out.len() >= k {
            break;
        }
        out.push(fit_dim(v, d));
    }
    out
}

/// Pack one optional [`ExperienceSnapshot`] per batch member into a token-major
/// `[k * batch, d]` [`Recall`] value. Returns `None` if every member is `None`
/// (preserving bit-exact baseline execution).
pub fn pack_snapshots<O: Ops>(
    o: &mut O,
    snapshots: &[Option<&ExperienceSnapshot>],
    d: usize,
    k: usize,
) -> Option<Recall<O::Val>> {
    let batch = snapshots.len();
    if batch == 0 || k == 0 || d == 0 || snapshots.iter().all(|s| s.is_none()) {
        return None;
    }
    let mut tok_data = vec![0.0f32; k * batch * d];
    let mut filled = vec![false; k * batch];
    let mut any_filled = false;
    for (b, opt) in snapshots.iter().enumerate() {
        let Some(snap) = opt else { continue };
        let vecs = extract_recall_vectors(snap, d, k);
        for (slot, v) in vecs.into_iter().take(k).enumerate() {
            let idx = slot * batch + b;
            tok_data[idx * d..(idx + 1) * d].copy_from_slice(&v);
            filled[idx] = true;
            any_filled = true;
        }
    }
    if !any_filled {
        return None;
    }
    Some(Recall {
        tokens: o.constant(Tensor::from_slice(&tok_data, k * batch, d)),
        filled,
    })
}

/// Pack up to `k` distinct [`ExperienceSnapshot`]s per batch member (taking each
/// snapshot's primary `z` token, falling back to mean `B`) into a token-major
/// `[k * batch, d]` [`Recall`] value. Returns `None` if all slices are empty.
pub fn pack_multi_snapshots<O: Ops>(
    o: &mut O,
    per_member: &[&[&ExperienceSnapshot]],
    d: usize,
    k: usize,
) -> Option<Recall<O::Val>> {
    let batch = per_member.len();
    if batch == 0 || k == 0 || d == 0 || per_member.iter().all(|s| s.is_empty()) {
        return None;
    }
    let mut tok_data = vec![0.0f32; k * batch * d];
    let mut filled = vec![false; k * batch];
    let mut any_filled = false;
    for (b, snaps) in per_member.iter().enumerate() {
        for (slot, snap) in snaps.iter().take(k).enumerate() {
            let vecs = extract_recall_vectors(snap, d, 1);
            let Some(v) = vecs.into_iter().next() else { continue };
            let idx = slot * batch + b;
            tok_data[idx * d..(idx + 1) * d].copy_from_slice(&v);
            filled[idx] = true;
            any_filled = true;
        }
    }
    if !any_filled {
        return None;
    }
    Some(Recall {
        tokens: o.constant(Tensor::from_slice(&tok_data, k * batch, d)),
        filled,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::num::NonZeroU32;
    use modgrad_autograd::Eager;
    use modgrad_compute::neuron::SimpleRng;
    use super::super::ctm::{CoreOptions, Ctm, CtmCoreConfig};
    use super::super::memory::{CmmConfig, CmmMemory, Reset, Residual};
    use super::super::params::ParamStore;

    fn mk_snap(z_val: f32, ltm_a: f32, ltm_b: f32) -> ExperienceSnapshot {
        ExperienceSnapshot {
            enc_dim: 4,
            tokens: vec![
                ExperienceToken { role: 0, tick: 0, pos: 0, vec: vec![z_val; 4] },
                ExperienceToken { role: 2, tick: 0, pos: 0, vec: vec![ltm_a; 4] },
                ExperienceToken { role: 2, tick: 0, pos: 1, vec: vec![ltm_b; 4] },
            ],
            affect: Affect { valence: 0.9, arousal: 0.8, surprise: 0.5 },
        }
    }

    #[test]
    fn snapshot_and_pack_round_trip() {
        let cfg = CtmCoreConfig { d_in: 4, d: 8, m_s: 2, nlm_hidden: 2, n_sync: 8, out_dims: 2, syn_depth: 1 };
        let mem = CmmConfig { m_l: 3, blocks: 1, heads: 2, residual: Residual::Gated, cadence: NonZeroU32::MIN, recall_k: 2, ..Default::default() };
        let mut store = ParamStore::new();
        let ctm = Ctm::<CmmMemory>::build_with("sn", cfg, CoreOptions::cmm_v4(1), &mem, &mut store, &mut SimpleRng::new(5));
        let mut ea = Eager;
        let p = store.lift(&mut ea);
        let st = ctm.init(&mut ea, &p, 1, &Reset::Learned);
        let snap = snapshot_from_state(&st, 0, Affect { valence: -0.8, arousal: 0.9, surprise: 0.4 });
        assert_eq!(snap.enc_dim, 8);
        assert_eq!(snap.affect.valence, -0.8);

        let vecs = extract_recall_vectors(&snap, 8, 2);
        assert_eq!(vecs.len(), 2);
        assert_eq!(vecs[0], st.z.data);

        assert!(pack_snapshots(&mut ea, &[None, None], 8, 2).is_none());
        let rec = pack_snapshots(&mut ea, &[Some(&snap), None], 8, 2).unwrap();
        assert_eq!(rec.filled, vec![true, false, true, false]);
        assert_eq!(&rec.tokens.data[0..8], &vecs[0][..]);
        assert_eq!(&rec.tokens.data[16..24], &vecs[1][..]);
        assert!(rec.tokens.data[8..16].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn pack_multi_snapshots_places_each_primary_vector() {
        let mut ea = Eager;
        let s1 = mk_snap(1.0, 2.0, 4.0);
        let s2 = mk_snap(5.0, 6.0, 8.0);
        assert!(pack_multi_snapshots(&mut ea, &[&[], &[]], 4, 2).is_none());
        let rec = pack_multi_snapshots(&mut ea, &[&[&s1, &s2], &[&s2]], 4, 2).unwrap();
        assert_eq!(rec.filled, vec![true, true, true, false]);
        assert_eq!(&rec.tokens.data[0..4], &[1.0; 4]);
        assert_eq!(&rec.tokens.data[4..8], &[5.0; 4]);
        assert_eq!(&rec.tokens.data[8..12], &[5.0; 4]);
        assert_eq!(&rec.tokens.data[12..16], &[0.0; 4]);
        // Slot 1 of single-snapshot extract must be mean(ltm_a, ltm_b) = 3.0.
        let v = extract_recall_vectors(&s1, 4, 3);
        assert_eq!(v.len(), 3);
        assert_eq!(v[0], vec![1.0; 4]);
        assert_eq!(v[1], vec![3.0; 4]);
        assert_eq!(v[2], vec![2.0; 4]);
    }
}
