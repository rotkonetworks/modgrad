//! Topics: what episodes are about, as opposed to who (`entity`).
//!
//! An episode's topic keys are the content words of what happened ("went",
//! "choir", "rehearsal"), found by a [`Topics`] extractor (language-specific,
//! behind the trait); names are left to the entity index. The
//! [`TopicIndex`] is an inverted index over those keys, scored BM25-style,
//! so a key shared by half the episodes (a speaker's name, were it a key)
//! weighs almost nothing and a rare one decides.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::episode::EpisodeId;

/// Finds the topic keys of a text (with repeats: a key said twice counts
/// twice). Queries and stored texts go through the same extractor.
pub trait Topics {
    fn keys(&self, text: &str) -> Vec<String>;
    /// Whether a mention found in a text is a name, whose words belong to
    /// the entity index rather than to the text's topic keys (default:
    /// every mention is).
    fn is_name(&self, _mention: &crate::entity::Mention) -> bool { true }
}

/// BM25 parameters (Robertson's defaults).
const K1: f32 = 1.2;
const B: f32 = 0.75;

/// Inverse document frequency of a key held by `df` of `n` documents
/// (BM25's, floored at 0 by the +1).
pub fn idf(n: usize, df: usize) -> f32 {
    ((n as f32 - df as f32 + 0.5) / (df as f32 + 0.5) + 1.0).ln()
}

/// Serialised form: the documents only (postings are rebuilt on load).
#[derive(Serialize, Deserialize)]
struct Docs { docs: Vec<(EpisodeId, Vec<String>)> }

impl From<Docs> for TopicIndex {
    fn from(d: Docs) -> Self { let mut ix = TopicIndex { docs: d.docs, postings: HashMap::new() }; ix.rebuild(); ix }
}
impl From<TopicIndex> for Docs {
    fn from(ix: TopicIndex) -> Self { Docs { docs: ix.docs } }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(from = "Docs", into = "Docs")]
pub struct TopicIndex {
    /// Each indexed episode's keys, in the order indexed.
    docs: Vec<(EpisodeId, Vec<String>)>,
    /// Key → indices into `docs` holding it.
    postings: HashMap<String, Vec<usize>>,
}

impl TopicIndex {
    pub fn new() -> Self { Self::default() }
    pub fn len(&self) -> usize { self.docs.len() }
    pub fn is_empty(&self) -> bool { self.docs.is_empty() }

    fn rebuild(&mut self) {
        self.postings.clear();
        for (i, (_, keys)) in self.docs.iter().enumerate() {
            let mut seen: Vec<&String> = Vec::new();
            for k in keys {
                if !seen.contains(&k) { seen.push(k); self.postings.entry(k.clone()).or_default().push(i); }
            }
        }
    }

    /// Index `episode` under `keys` (replacing what it had).
    pub fn insert(&mut self, episode: EpisodeId, keys: Vec<String>) {
        self.remove(episode);
        let i = self.docs.len();
        let mut seen: Vec<&String> = Vec::new();
        for k in &keys {
            if !seen.contains(&k) { seen.push(k); self.postings.entry(k.clone()).or_default().push(i); }
        }
        self.docs.push((episode, keys));
    }

    /// Forget `episode` and every episode in its slot (slot reuse).
    pub fn remove(&mut self, episode: EpisodeId) {
        let before = self.docs.len();
        self.docs.retain(|(e, _)| e.slot != episode.slot);
        if self.docs.len() != before { self.rebuild(); }
    }

    /// The keys `episode` was indexed under.
    pub fn keys(&self, episode: EpisodeId) -> Option<&[String]> {
        self.docs.iter().find(|(e, _)| *e == episode).map(|(_, k)| k.as_slice())
    }

    /// How many episodes hold `key`.
    pub fn df(&self, key: &str) -> usize { self.postings.get(key).map_or(0, Vec::len) }

    /// BM25 score of every episode sharing a key with `query`, best first;
    /// episodes sharing none are left out.
    pub fn score(&self, query: &[String]) -> Vec<(EpisodeId, f32)> {
        let n = self.docs.len();
        if n == 0 { return Vec::new(); }
        let avg = self.docs.iter().map(|(_, k)| k.len()).sum::<usize>() as f32 / n as f32;
        let mut uniq: Vec<&String> = Vec::new();
        for q in query { if !uniq.contains(&q) { uniq.push(q); } }
        let mut s: HashMap<usize, f32> = HashMap::new();
        for q in uniq {
            let Some(p) = self.postings.get(q) else { continue };
            let w = idf(n, p.len());
            for &i in p {
                let keys = &self.docs[i].1;
                let tf = keys.iter().filter(|k| *k == q).count() as f32;
                let norm = 1.0 - B + B * keys.len() as f32 / avg.max(1e-6);
                *s.entry(i).or_default() += w * tf * (K1 + 1.0) / (tf + K1 * norm);
            }
        }
        let mut out: Vec<(EpisodeId, f32)> = s.into_iter().map(|(i, v)| (self.docs[i].0, v)).collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1).then((a.0.slot, a.0.generation).cmp(&(b.0.slot, b.0.generation))));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ep(i: u32) -> EpisodeId { EpisodeId { slot: i, generation: 0 } }
    fn k(s: &str) -> Vec<String> { s.split_whitespace().map(str::to_string).collect() }

    #[test]
    fn rare_keys_decide_and_common_ones_barely_count() {
        let mut ix = TopicIndex::new();
        ix.insert(ep(0), k("talk choir rehearsal"));
        ix.insert(ep(1), k("talk sketch lighthouse"));
        ix.insert(ep(2), k("talk kite beach"));
        let s = ix.score(&k("talk choir"));
        assert_eq!(s[0].0, ep(0));
        assert_eq!(s.len(), 3, "every episode shares 'talk'");
        assert!(s[0].1 > 3.0 * s[1].1, "{s:?}");
        assert!(ix.score(&k("nothing")).is_empty());
    }

    #[test]
    fn slot_reuse_replaces_and_survives_serde() {
        let mut ix = TopicIndex::new();
        ix.insert(ep(0), k("cat"));
        ix.insert(EpisodeId { slot: 0, generation: 1 }, k("dog"));
        assert_eq!(ix.len(), 1);
        assert_eq!(ix.df("cat"), 0);
        let back: TopicIndex = bincode::deserialize(&bincode::serialize(&ix).unwrap()).unwrap();
        assert_eq!(back.df("dog"), 1);
        assert_eq!(back.score(&k("dog"))[0].0, EpisodeId { slot: 0, generation: 1 });
        let mut back = back;
        back.insert(ep(4), k("dog bird"));
        assert_eq!(back.df("dog"), 2);
    }
}
