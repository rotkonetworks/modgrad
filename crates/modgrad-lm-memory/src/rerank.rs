//! Second-stage recall (ctm-lm.md §15, R3): a cheap first stage proposes
//! candidates, a slower judge rescores them; and iterative recall, where the
//! frozen model reads what the first pass found and writes one follow-up
//! query. Both sit behind traits so a learned scorer or rewriter can replace
//! the prompted ones.

use modgrad_transformer::seq::LayerCache;

use crate::lm::{CachePolicy, FrozenLm, LmInputs};

/// Rescore `candidates` for `query`; higher is more relevant.
pub trait Rerank {
    fn scores(&self, query: &str, candidates: &[String]) -> Vec<f32>;
}

/// Order `idx` (candidate ids, first-stage order) by `scores` (same
/// length), highest first; ties keep the first-stage order.
pub fn order_by(idx: &[usize], scores: &[f32]) -> Vec<usize> {
    assert_eq!(idx.len(), scores.len(), "order_by: one score per candidate");
    let mut o: Vec<usize> = (0..idx.len()).collect();
    o.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    o.into_iter().map(|j| idx[j]).collect()
}

/// Worked examples for [`LmJudge`] (generic people and events, none from
/// any benchmark): a direct answer, an off-topic turn, an answer that needs
/// the turn's date, and a turn on the right person but the wrong topic.
pub const JUDGE_SHOTS: &str = "Turn: On 3 March 2021: Priya: We finally adopted a puppy last weekend, we named him Biscuit.\nQuestion: What is the name of Priya's dog?\nDoes the turn help answer the question? Answer: yes\n\n\
Turn: On 9 July 2020: Marco: The weather has been awful all week, nonstop rain.\nQuestion: Where did Marco go on holiday?\nDoes the turn help answer the question? Answer: no\n\n\
Turn: On 14 October 2022: Lena: I ran my first half marathon yesterday!\nQuestion: When did Lena run a half marathon?\nDoes the turn help answer the question? Answer: yes\n\n\
Turn: On 2 June 2019: Omar: My sister just started a new job at the bank.\nQuestion: What instrument does Omar play?\nDoes the turn help answer the question? Answer: no\n\n";

/// The frozen model as a relevance judge: log P(" yes") − log P(" no")
/// after `shots` + "Turn: <candidate>\nQuestion: <query>\nDoes the turn
/// help answer the question? Answer:". `shots` runs once (its K/V cache is
/// kept); each candidate is one incremental pass over its own tokens.
pub struct LmJudge<'a> { pub lm: &'a FrozenLm, yes: u32, no: u32, shots: Vec<LayerCache> }

impl<'a> LmJudge<'a> {
    /// Panics if " yes" / " no" are not single tokens for `lm`.
    pub fn new(lm: &'a FrozenLm, shots: &'a str) -> Self {
        let (y, n) = (lm.encode(" yes"), lm.encode(" no"));
        assert!(y.len() == 1 && n.len() == 1, "LmJudge: \" yes\"/\" no\" must be single tokens ({y:?}, {n:?})");
        let shots = if shots.is_empty() { vec![LayerCache::default(); lm.model.blocks.len()] } else { lm.stream(&lm.encode(shots), 1 << 20, CachePolicy::Full) };
        LmJudge { lm, yes: y[0], no: n[0], shots }
    }
}

impl Rerank for LmJudge<'_> {
    fn scores(&self, query: &str, candidates: &[String]) -> Vec<f32> {
        candidates.iter().map(|c| {
            let p = self.lm.encode(&format!("Turn: {c}\nQuestion: {query}\nDoes the turn help answer the question? Answer:"));
            let s = self.lm.next_logprobs_cached(&self.shots, &p, &[self.yes, self.no]);
            s[0] - s[1]
        }).collect()
    }
}

/// One follow-up query from `query` and the notes found for it.
pub trait FollowUp {
    fn follow_up(&self, query: &str, found: &[String]) -> String;
}

/// A worked example for [`LmFollowUp`] (generic, none from any benchmark).
pub const FOLLOW_UP_SHOTS: &str = "Notes:\nOn 4 May 2021: Ines: I signed up for a pottery class downtown.\nOn 6 May 2021: Ines: My brother Tomas is visiting next week.\n\
Question: What hobbies do Ines and her brother share?\nWhat else should be looked up to answer the question? One short search query: Tomas hobbies pottery\n\n";

/// The frozen model reads the notes and writes one search query (greedy,
/// ≤ `max_new` tokens, one line).
pub struct LmFollowUp<'a> { pub lm: &'a FrozenLm, pub shots: &'a str, pub max_new: usize }

impl FollowUp for LmFollowUp<'_> {
    fn follow_up(&self, query: &str, found: &[String]) -> String {
        let p = self.lm.encode(&format!("{}Notes:\n{}\nQuestion: {query}\nWhat else should be looked up to answer the question? One short search query:",
            self.shots, found.join("\n")));
        self.lm.generate(&p, &LmInputs::default(), self.max_new, &self.lm.encode("\n"))
    }
}

/// Iterative recall's merge: the first `head` of `first`, then `second`,
/// then the rest of `first`, deduplicated, `k` long.
pub fn merge_hop(first: &[usize], second: &[usize], head: usize, k: usize) -> Vec<usize> {
    let mut out: Vec<usize> = Vec::with_capacity(k);
    for &i in first.iter().take(head).chain(second).chain(first.iter().skip(head)) {
        if out.len() >= k { break; }
        if !out.contains(&i) { out.push(i); }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn order_by_is_stable_and_merge_dedups() {
        assert_eq!(order_by(&[7, 3, 9], &[0.5, 2.0, 0.5]), vec![3, 7, 9]);
        assert_eq!(merge_hop(&[1, 2, 3, 4], &[2, 5, 6], 2, 4), vec![1, 2, 5, 6]);
        assert_eq!(merge_hop(&[1, 2, 3], &[], 2, 3), vec![1, 2, 3]);
    }
}
