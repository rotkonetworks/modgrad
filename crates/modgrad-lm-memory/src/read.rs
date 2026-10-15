//! How recalled memory reaches the frozen model. One trait, swappable
//! implementations; experiments compare them (docs/design/llm-memory.md §2).

use crate::lm::{FrozenLm, LayerKv, LmInputs};

/// What recall produced: the recalled items' text and their stored K/V.
#[derive(Debug, Clone, Default)]
pub struct Recalled {
    pub texts: Vec<String>,
    pub kv: Vec<Vec<LayerKv>>,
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
