//! How recalled memory reaches the frozen model. One trait, swappable
//! implementations; experiments compare them (docs/design/llm-memory.md §2).

use crate::lm::{FrozenLm, LayerKv, LmInputs};

/// What recall produced: the recalled items' text and their stored K/V.
#[derive(Debug, Clone, Default)]
pub struct Recalled {
    pub texts: Vec<String>,
    pub kv: Vec<Vec<LayerKv>>,
}

pub trait ReadPath {
    fn name(&self) -> &'static str;
    fn inputs(&self, lm: &FrozenLm, recalled: &Recalled) -> LmInputs;
}

/// No memory (the ablation).
pub struct NoRead;
impl ReadPath for NoRead {
    fn name(&self) -> &'static str { "none" }
    fn inputs(&self, _: &FrozenLm, _: &Recalled) -> LmInputs { LmInputs::default() }
}

/// Recalled text prepended to the prompt (the baseline every read must beat).
pub struct TextRead;
impl ReadPath for TextRead {
    fn name(&self) -> &'static str { "text" }
    fn inputs(&self, lm: &FrozenLm, r: &Recalled) -> LmInputs {
        if r.texts.is_empty() { return LmInputs::default(); }
        let note = format!("Notes: {}\n", r.texts.join(" "));
        LmInputs { prefix: lm.encode(&note), ..Default::default() }
    }
}

/// Recalled items' stored K/V injected at NoPE layers (no training).
pub struct KvRead;
impl ReadPath for KvRead {
    fn name(&self) -> &'static str { "kv" }
    fn inputs(&self, _: &FrozenLm, r: &Recalled) -> LmInputs {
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
