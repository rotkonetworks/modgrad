//! Moments (ctm-lm.md §13): what an episode was like for the model when it
//! happened, instead of its words. One forward pass over a whole
//! conversation (its header, e.g. "On Monday, at the gym.", then its turns);
//! each turn keeps the model's hidden states after block `layer` for the
//! header and its own tokens, computed in that live context, and how
//! surprised the model was by it.
//!
//! A moment is a function of the exact weights and layer, so it is a cache
//! over the conversation log (which stays the source of truth), never
//! portable across models: every moment carries the [`EncoderId`] it was
//! taken with, and [`rows_for`] refuses a mismatch.

use modgrad_memory::episode::{EncoderId, Precision};
use modgrad_transformer::model::GptModel;
use modgrad_transformer::seq::Segment;

use crate::lm::FrozenLm;

#[derive(Debug, Clone)]
pub struct Moment {
    /// Model, layer, precision and weights version the rows came from.
    pub enc: EncoderId,
    /// Hidden states after block `layer`, `[n × d]`: the header's rows, then
    /// the turn's.
    pub rows: Vec<f32>,
    /// Mean next-token NLL over the turn's tokens, in that context (nats).
    /// Relative to a baseline it is the episode's arousal.
    pub nll: f32,
    /// Per row of `rows`: that token's NLL in its live context (nats; the
    /// conversation's first token, which has no prediction, gets 0).
    pub row_nll: Vec<f32>,
}

/// The identity of moments taken from `lm` at `layer` (weights `version`).
pub fn encoder_id(lm: &FrozenLm, layer: usize, version: u32) -> EncoderId {
    EncoderId { model: lm.name.clone(), layer: layer as u16, precision: Precision::F32, version }
}

/// The moments of one conversation's turns.
pub fn capture_session(lm: &FrozenLm, layer: usize, header: &str, turns: &[String]) -> Vec<Moment> {
    let head = lm.encode(&format!("{header}\n"));
    let tt: Vec<Vec<u32>> = turns.iter().map(|t| lm.encode(&format!("{t}\n"))).collect();
    capture_tokens(&lm.model, encoder_id(lm, layer, 1), &head, &tt)
}

#[derive(Debug, Clone, PartialEq)]
pub struct StaleMoment { pub expected: EncoderId, pub got: EncoderId }

/// The rows of `moments`, concatenated, if every one was taken by `enc`
/// (the reader's model, layer and weights version).
pub fn rows_for<'m>(enc: &EncoderId, moments: impl IntoIterator<Item = &'m Moment>) -> Result<Vec<f32>, StaleMoment> {
    let mut out = Vec::new();
    for m in moments {
        if &m.enc != enc { return Err(StaleMoment { expected: enc.clone(), got: m.enc.clone() }); }
        out.extend_from_slice(&m.rows);
    }
    Ok(out)
}

/// [`capture_session`] on token ids; `enc.layer` is the tapped layer.
pub fn capture_tokens(model: &GptModel, enc: EncoderId, head: &[u32], turns: &[Vec<u32>]) -> Vec<Moment> {
    let layer = enc.layer as usize;
    let (d, vocab) = (model.config.model_dim.get(), model.config.vocab_size.get());
    assert!(layer < model.blocks.len(), "layer {layer} out of range");
    assert!(!head.is_empty() && turns.iter().all(|t| !t.is_empty()), "empty header or turn");
    let mut toks = head.to_vec();
    let mut spans = Vec::new();
    for tt in turns {
        spans.push((toks.len(), tt.len()));
        toks.extend_from_slice(tt);
    }
    let segs = [Segment { start: 0, len: toks.len() }];
    let mut h = model.embed_seq(&toks);
    let mut at_layer = Vec::new();
    for (li, blk) in model.blocks.iter().enumerate() {
        blk.forward_seq(&mut h, &segs, &model.rope, &model.lambdas, None);
        if li == layer { at_layer = h.clone(); }
    }
    let rows: Vec<usize> = (0..toks.len() - 1).collect();
    let (logits, _) = model.logits_rows(&h, &rows);
    let nll_at = |i: usize| -> f32 {
        // NLL of token i, predicted from row i − 1.
        let row = &logits[(i - 1) * vocab..i * vocab];
        let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let lse = m + row.iter().map(|x| (x - m).exp()).sum::<f32>().ln();
        lse - row[toks[i] as usize]
    };
    spans.iter().map(|&(s, n)| {
        let mut r = at_layer[..head.len() * d].to_vec();
        r.extend_from_slice(&at_layer[s * d..(s + n) * d]);
        let nll = (s..s + n).map(nll_at).sum::<f32>() / n as f32;
        let at = |i: usize| if i == 0 { 0.0 } else { nll_at(i) };
        let row_nll = (0..head.len()).map(at).chain((s..s + n).map(at)).collect();
        Moment { enc: enc.clone(), rows: r, nll, row_nll }
    }).collect()
}

/// A turn's actual per-layer K/V from its live conversation (§14, after
/// DeepSeek's persistent KV cache): for every layer, the keys (before RoPE)
/// and values of the header's and the turn's rows, exactly what the model
/// attended to at the time. Readable as a memory prefix
/// (`LmInputs::kv_prefix`) with no projection and no training.
#[derive(Debug, Clone)]
pub struct TurnKv { pub enc: EncoderId, pub layers: Vec<(usize, Vec<f32>, Vec<f32>)> }

impl TurnKv {
    /// The memory prefix for several turns (rows concatenated per layer).
    pub fn prefix<'t>(turns: impl IntoIterator<Item = &'t TurnKv>) -> Vec<(usize, Vec<f32>, Vec<f32>)> {
        let mut out: Vec<(usize, Vec<f32>, Vec<f32>)> = Vec::new();
        for t in turns {
            for (l, k, v) in &t.layers {
                match out.iter_mut().find(|(ol, _, _)| ol == l) {
                    Some((_, ok, ov)) => { ok.extend_from_slice(k); ov.extend_from_slice(v); }
                    None => out.push((*l, k.clone(), v.clone())),
                }
            }
        }
        out
    }
}

/// [`capture_session`]'s K/V counterpart: one pass over the conversation,
/// every layer's K/V captured, keys un-rotated to before RoPE.
pub fn capture_session_kv(lm: &FrozenLm, header: &str, turns: &[String]) -> Vec<TurnKv> {
    let head = lm.encode(&format!("{header}\n"));
    let tt: Vec<Vec<u32>> = turns.iter().map(|t| lm.encode(&format!("{t}\n"))).collect();
    capture_tokens_kv(&lm.model, encoder_id(lm, lm.model.blocks.len(), 1), &head, &tt)
}

/// [`capture_session_kv`] on token ids.
pub fn capture_tokens_kv(model: &GptModel, enc: EncoderId, head: &[u32], turns: &[Vec<u32>]) -> Vec<TurnKv> {
    let mut toks = head.to_vec();
    let mut spans = Vec::new();
    for tt in turns {
        spans.push((toks.len(), tt.len()));
        toks.extend_from_slice(tt);
    }
    let segs = [Segment { start: 0, len: toks.len() }];
    let mut h = model.embed_seq(&toks);
    let mut per_layer: Vec<(Vec<f32>, Vec<f32>, usize)> = Vec::new();
    for blk in &model.blocks {
        let mut cap = modgrad_transformer::seq::KvCapture::default();
        blk.forward_seq_mem(&mut h, &segs, &model.rope, &model.lambdas, None, Some(&mut cap), None);
        let (_, nkv, hd) = blk.attn.head_dims();
        let kvd = nkv * hd;
        let mut k = cap.keys;
        if blk.attn.use_rope {
            let half = hd / 2;
            let mut tmp = vec![0.0f32; hd];
            for t in 0..toks.len() {
                let (cos, sin) = (model.rope.cos_at(t), model.rope.sin_at(t));
                for hh in 0..nkv {
                    let sl = &mut k[t * kvd + hh * hd..t * kvd + (hh + 1) * hd];
                    modgrad_transformer::train::backward_rope(sl, cos, sin, &mut tmp, half);
                    sl.copy_from_slice(&tmp);
                }
            }
        }
        per_layer.push((k, cap.values, kvd));
    }
    spans.iter().map(|&(s, n)| {
        let rows: Vec<usize> = (0..head.len()).chain(s..s + n).collect::<Vec<usize>>();
        let layers = per_layer.iter().enumerate().map(|(l, (k, v, kvd))| {
            let pick = |m: &Vec<f32>| rows.iter().flat_map(|&r| m[r * kvd..(r + 1) * kvd].to_vec()).collect::<Vec<f32>>();
            (l, pick(k), pick(v))
        }).collect();
        TurnKv { enc: enc.clone(), layers }
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use modgrad_transformer::seq::tiny_llama_model;

    /// A turn's moment is taken in its live context: header rows first, the
    /// same turn after different earlier turns gives different rows, and
    /// the header rows are shared by every turn of the conversation.
    #[test]
    fn moments_are_taken_in_context() {
        let model = tiny_llama_model(7);
        let d = model.config.model_dim.get();
        let (head, a, b, x) = (vec![1u32, 2, 3], vec![4u32, 5], vec![6u32, 7, 8], vec![9u32, 10]);
        let enc = EncoderId { model: "tiny".into(), layer: 0, precision: Precision::F32, version: 1 };
        let m1 = capture_tokens(&model, enc.clone(), &head, &[a.clone(), x.clone()]);
        let m2 = capture_tokens(&model, enc.clone(), &head, &[b.clone(), x.clone()]);
        assert_eq!(m1[0].rows.len(), (head.len() + a.len()) * d);
        assert_eq!(m1[1].rows[..head.len() * d], m1[0].rows[..head.len() * d]);
        let tail = |m: &Moment| m.rows[head.len() * d..].to_vec();
        assert_ne!(tail(&m1[1]), tail(&m2[1]), "same turn after a different context must differ");
        assert!(m1.iter().all(|m| m.nll.is_finite() && m.nll > 0.0));
        assert!(m1.iter().all(|m| m.row_nll.len() * d == m.rows.len()));
    }

    /// A turn's captured K/V is a real cache: [header + A] replayed as a
    /// memory prefix in front of B gives B's rows of the joint pass.
    #[test]
    fn turn_kv_is_a_cache() {
        use modgrad_transformer::seq::{MemPrefix, Segment};
        let model = tiny_llama_model(9);
        let d = model.config.model_dim.get();
        let enc = EncoderId { model: "tiny".into(), layer: 3, precision: Precision::F32, version: 1 };
        let (head, a, b) = (vec![1u32, 2], vec![5u32, 6, 7], vec![9u32, 10, 11]);
        let kv = capture_tokens_kv(&model, enc, &head, &[a.clone()]);
        let prefix = TurnKv::prefix(&kv);
        let joint: Vec<u32> = head.iter().chain(&a).chain(&b).copied().collect();
        let mut hj = model.embed_seq(&joint);
        model.forward_blocks_seq(&mut hj, &[Segment { start: 0, len: joint.len() }], 0..model.blocks.len());
        let mut hb = model.embed_seq(&b);
        for (li, blk) in model.blocks.iter().enumerate() {
            let (_, k, v) = prefix.iter().find(|p| p.0 == li).unwrap();
            let n = head.len() + a.len();
            blk.forward_seq_prefix(&mut hb, &[Segment { start: 0, len: b.len() }], &model.rope, &model.lambdas, MemPrefix { keys: k, values: v, n, bias: 0.0 }, None);
        }
        for (x, y) in hb.iter().zip(&hj[(head.len() + a.len()) * d..]) { assert!((x - y).abs() < 1e-4, "{x} vs {y}"); }
    }

    /// A moment from other weights (or another layer) is refused, never read.
    #[test]
    fn stale_moments_are_refused() {
        let model = tiny_llama_model(7);
        let v1 = EncoderId { model: "tiny".into(), layer: 0, precision: Precision::F32, version: 1 };
        let m = capture_tokens(&model, v1.clone(), &[1, 2], &[vec![3, 4]]);
        assert_eq!(rows_for(&v1, &m).unwrap(), m[0].rows);
        let v2 = EncoderId { version: 2, ..v1.clone() };
        assert_eq!(rows_for(&v2, &m), Err(StaleMoment { expected: v2.clone(), got: v1.clone() }));
        let other_layer = EncoderId { layer: 1, ..v1 };
        assert!(rows_for(&other_layer, &m).is_err());
    }
}
