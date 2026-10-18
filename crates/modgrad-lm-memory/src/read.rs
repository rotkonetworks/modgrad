//! How recalled memory reaches the frozen model. One trait, swappable
//! implementations; experiments compare them (docs/design/llm-memory.md §2).

use std::sync::Arc;

use modgrad_memory::episode::Stamp;

use crate::kv_read::MomentKvRead;
use crate::lm::{LayerKv, LmInputs};
use crate::model::MemoryModel;

/// What recall produced: the recalled items' text and their stored K/V.
#[derive(Debug, Clone, Default)]
pub struct Recalled {
    pub texts: Vec<String>,
    pub kv: Vec<Vec<LayerKv>>,
    /// Each item's moment rows (`[rows × d]`, empty if none was taken).
    pub moments: Vec<Vec<f32>>,
    /// Each item's environment stamp, if it had one.
    pub stamps: Vec<Option<Stamp>>,
}

#[cfg(test)]
mod tests {
    #[test]
    fn resolved_note_is_oldest_first_and_labelled() {
        let n = super::resolved_note(&[("A's cat is Tofu.".into(), "on Monday".into()), ("A adopted Luna.".into(), "on Friday".into())]);
        assert_eq!(n, "Earlier (on Monday): A's cat is Tofu. Latest (on Friday): A adopted Luna.");
        assert_eq!(super::resolved_note(&[("B plays.".into(), "on Monday".into())]), "(on Monday): B plays.");
    }
}

pub trait ReadPath {
    fn name(&self) -> &'static str;
    fn inputs(&self, lm: &dyn MemoryModel, recalled: &Recalled) -> LmInputs;
    /// The inputs for answering `query` (paths that adapt to the question
    /// override this; the default ignores it).
    fn inputs_for(&self, lm: &dyn MemoryModel, recalled: &Recalled, query: &str) -> LmInputs {
        let _ = query;
        self.inputs(lm, recalled)
    }
}

/// Whether the environment's stamp should travel with a recall, as text,
/// for this question.
pub trait StampPolicy {
    fn tag(&self, query: &str) -> bool;
}

/// Tag only when the question asks when or where (E17: values stay the
/// moments' own; time and place come back as a tag).
pub struct AsksWhenWhere;
impl StampPolicy for AsksWhenWhere {
    fn tag(&self, query: &str) -> bool { crate::supersede::asks_when_where(query) }
}

/// Never tag.
pub struct NoStamp;
impl StampPolicy for NoStamp {
    fn tag(&self, _: &str) -> bool { false }
}

/// Recalled moments through the model's own (trained) K/V read: no memory
/// text at all, except the stamps' labels when `stamps` says the question
/// needs them ("Notes: (<label>) (<label>)").
pub struct MomentRead<'a> {
    pub read: MomentKvRead,
    pub stamps: Box<dyn StampPolicy + 'a>,
    pub label: Box<dyn Fn(&Stamp) -> String + 'a>,
}

impl ReadPath for MomentRead<'_> {
    fn name(&self) -> &'static str { "moments" }
    fn inputs(&self, _: &dyn MemoryModel, r: &Recalled) -> LmInputs {
        let rows: Vec<f32> = r.moments.iter().flatten().copied().collect();
        if rows.is_empty() { return LmInputs::default(); }
        LmInputs { kv_prefix: Some(Arc::new(self.read.prepare(&rows))), ..Default::default() }
    }
    fn inputs_for(&self, lm: &dyn MemoryModel, r: &Recalled, query: &str) -> LmInputs {
        let mut inp = self.inputs(lm, r);
        if inp.kv_prefix.is_some() && self.stamps.tag(query) {
            let tags: Vec<String> = r.stamps.iter().flatten().map(|s| format!("({})", (self.label)(s))).collect();
            if !tags.is_empty() { inp.prefix = lm.encode(&format!("Notes: {}\n", tags.join(" "))); }
        }
        inp
    }
}

/// No memory (the ablation).
pub struct NoRead;
impl ReadPath for NoRead {
    fn name(&self) -> &'static str { "none" }
    fn inputs(&self, _: &dyn MemoryModel, _: &Recalled) -> LmInputs { LmInputs::default() }
}

/// Recalled text prepended to the prompt (the baseline every read must beat).
pub struct TextRead;
impl ReadPath for TextRead {
    fn name(&self) -> &'static str { "text" }
    fn inputs(&self, lm: &dyn MemoryModel, r: &Recalled) -> LmInputs {
        if r.texts.is_empty() { return LmInputs::default(); }
        let note = format!("Notes: {}\n", r.texts.join(" "));
        LmInputs { prefix: lm.encode(&note), ..Default::default() }
    }
}

/// One note from several about the same thing, oldest first, each with
/// its stamp: "Earlier (<stamp>): <older>. Latest (<stamp>): <newest>." The
/// order is spelled out, and the newest sits nearest whatever follows.
/// `items` are oldest first, as `(text, stamp label)`.
pub fn resolved_note(items: &[(String, String)]) -> String {
    let n = items.len();
    items.iter().enumerate().map(|(i, (t, s))| {
        let t = t.trim_end_matches(['.', ' ']);
        if n == 1 { format!("({s}): {t}.") } else if i + 1 == n { format!("Latest ({s}): {t}.") } else { format!("Earlier ({s}): {t}.") }
    }).collect::<Vec<_>>().join(" ")
}

/// Recalled items' stored K/V injected at NoPE layers (no training).
pub struct KvRead;
impl ReadPath for KvRead {
    fn name(&self) -> &'static str { "kv" }
    fn inputs(&self, _: &dyn MemoryModel, r: &Recalled) -> LmInputs {
        let mut per_layer: Vec<LayerKv> = Vec::new();
        for item in &r.kv {
            for lk in item {
                match per_layer.iter_mut().find(|p| p.layer == lk.layer) {
                    Some(p) => {
                        p.keys.extend_from_slice(&lk.keys);
                        p.values.extend_from_slice(&lk.values);
                        p.rows += lk.rows;
                    }
                    None => per_layer.push(lk.clone()),
                }
            }
        }
        LmInputs { kv: per_layer, ..Default::default() }
    }
}
