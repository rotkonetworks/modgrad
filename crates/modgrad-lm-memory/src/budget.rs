//! Lossy storage that stays tight where it mattered (ctm-lm.md §14, E22–E25).
//! A memory under a fixed row budget keeps every row of what mattered
//! ("vivid" episodes) and a common fraction of the rest; inside an episode,
//! which rows survive is a separate choice. Three swappable parts:
//! [`Importance`] (what mattered: E24/E25 found the 3B model's own
//! major/minor judgement exact, per-token surprise wrong), [`RowSelect`]
//! (which rows: surprise, E22), and [`TieredBudget`] (how the budget is
//! spent).

use crate::lm::{FrozenLm, LmInputs};
use crate::moments::Moment;

/// How much an episode matters: > 0 major, ≤ 0 minor.
pub trait Importance {
    fn importance(&self, text: &str) -> f32;
}

/// Generic worked examples for [`LmImportance`] (none from any benchmark).
pub const IMPORTANCE_SHOTS: &str = "The printer ran out of paper.\nFor the people involved, this is a minor event.\n\n\
Her father died last night.\nFor the people involved, this is a major event.\n\n\
He ordered a sandwich for dinner.\nFor the people involved, this is a minor event.\n\n\
They were offered jobs on another continent and are moving.\nFor the people involved, this is a major event.\n\n";

/// The model's own judgement: log P(" major") − log P(" minor") after
/// "<text>\nFor the people involved, this is a", following `shots`.
pub struct LmImportance<'a> { pub lm: &'a FrozenLm, pub shots: &'a str }

impl Importance for LmImportance<'_> {
    fn importance(&self, text: &str) -> f32 {
        let p = self.lm.encode(&format!("{}{text}\nFor the people involved, this is a", self.shots));
        let s = self.lm.score(&p, &[self.lm.encode(" major"), self.lm.encode(" minor")], &LmInputs::default());
        s[0] - s[1]
    }
}

/// Which `k` rows of a moment to keep (ascending row indices, at least one).
pub trait RowSelect {
    fn select(&self, m: &Moment, k: usize) -> Vec<usize>;
}

/// The `k` rows the model found most surprising in their live context
/// (`Moment::row_nll`; E22).
pub struct SurpriseRows;

impl RowSelect for SurpriseRows {
    fn select(&self, m: &Moment, k: usize) -> Vec<usize> {
        let n = m.row_nll.len();
        let mut idx: Vec<usize> = (0..n).collect();
        idx.sort_by(|&a, &b| m.row_nll[b].total_cmp(&m.row_nll[a]));
        idx.truncate(k.clamp(1, n));
        idx.sort_unstable();
        idx
    }
}

/// Spend `budget` (a share of all rows) by importance: episodes the
/// [`Importance`] calls major are vivid, highest first, while they hold at
/// most `vivid_cap` of all rows; vivid episodes keep `vivid_keep` of their
/// rows, the rest share what is left at one common fraction. E25: budget
/// 0.30, cap 0.25, keep 1.0 keeps salient events at full recall; keep 0.6
/// trades one salient point for 19 routine ones.
#[derive(Debug, Clone, Copy)]
pub struct TieredBudget { pub budget: f32, pub vivid_cap: f32, pub vivid_keep: f32 }

impl TieredBudget {
    /// Vivid episodes from their importance scores.
    pub fn vivid(&self, moments: &[Moment], importance: &[f32]) -> Vec<bool> {
        let total: usize = moments.iter().map(|m| m.row_nll.len()).sum();
        let mut ord: Vec<usize> = (0..importance.len()).filter(|&i| importance[i] > 0.0).collect();
        ord.sort_by(|&a, &b| importance[b].total_cmp(&importance[a]));
        let (mut v, mut rows) = (vec![false; importance.len()], 0usize);
        for i in ord {
            let r = moments[i].row_nll.len();
            if (rows + r) as f32 > self.vivid_cap * total as f32 { break; }
            rows += r;
            v[i] = true;
        }
        v
    }

    /// Rows kept per episode, given which are vivid.
    pub fn keep(&self, moments: &[Moment], vivid: &[bool], select: &dyn RowSelect) -> Vec<Vec<usize>> {
        let kv = |m: &Moment| (m.row_nll.len() as f32 * self.vivid_keep).round() as usize;
        let total: usize = moments.iter().map(|m| m.row_nll.len()).sum();
        let vivid_rows: usize = moments.iter().zip(vivid).filter(|(_, v)| **v).map(|(m, _)| kv(m).clamp(1, m.row_nll.len())).sum();
        let rest: usize = moments.iter().zip(vivid).filter(|(_, v)| !**v).map(|(m, _)| m.row_nll.len()).sum();
        let frac = if rest == 0 { 0.0 } else { ((self.budget * total as f32 - vivid_rows as f32) / rest as f32).max(0.0) };
        moments.iter().zip(vivid).map(|(m, &v)| {
            let k = if v { kv(m) } else { (m.row_nll.len() as f32 * frac).round() as usize };
            select.select(m, k)
        }).collect()
    }

    /// [`vivid`](Self::vivid), then [`keep`](Self::keep).
    pub fn plan(&self, moments: &[Moment], importance: &[f32], select: &dyn RowSelect) -> Vec<Vec<usize>> {
        self.keep(moments, &self.vivid(moments, importance), select)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use modgrad_memory::episode::{EncoderId, Precision};

    fn moment(n: usize, seed: usize) -> Moment {
        Moment { enc: EncoderId { model: "t".into(), layer: 0, precision: Precision::F32, version: 1 }, rows: vec![0.0; n],
            nll: 0.0, row_nll: (0..n).map(|i| ((i * 7 + seed * 3) % 11) as f32).collect() }
    }

    #[test]
    fn surprise_rows_are_the_highest_nll_ascending() {
        let m = moment(8, 1);
        let got = SurpriseRows.select(&m, 3);
        let mut want: Vec<usize> = (0..8).collect();
        want.sort_by(|&a, &b| m.row_nll[b].total_cmp(&m.row_nll[a]));
        want.truncate(3);
        want.sort_unstable();
        assert_eq!(got, want);
        assert_eq!(SurpriseRows.select(&m, 0).len(), 1, "at least one row");
    }

    #[test]
    fn tiered_budget_keeps_major_episodes_whole_within_budget() {
        let ms: Vec<Moment> = (0..10).map(|i| moment(10, i)).collect();
        let imp: Vec<f32> = (0..10).map(|i| if i < 2 { 1.0 + i as f32 } else { -1.0 }).collect();
        let tb = TieredBudget { budget: 0.30, vivid_cap: 0.25, vivid_keep: 1.0 };
        let keep = tb.plan(&ms, &imp, &SurpriseRows);
        assert_eq!(keep[0].len(), 10);
        assert_eq!(keep[1].len(), 10);
        let used: usize = keep.iter().map(Vec::len).sum();
        assert!(used <= 31, "{used} of 100 rows");
        // The cap: with 4 major episodes only 2 fit in 25% of rows.
        let imp4: Vec<f32> = (0..10).map(|i| if i < 4 { 1.0 + i as f32 } else { -1.0 }).collect();
        let v = tb.vivid(&ms, &imp4);
        assert_eq!(v.iter().filter(|x| **x).count(), 2);
        assert!(v[3] && v[2], "highest importance first");
    }
}
