//! Felt episodic memory: addressed chains of latent experience snapshots
//! tagged with appraisal affect (`valence`, `arousal`, `surprise`).
//!
//! Connects two proven mechanisms in `modgrad`:
//! - **Experiencing latent state** (e.g. pure internal `Ctm<CmmMemory>` state
//!   extracted via `BlockState::extract_latent_tokens` — zero raw observations
//!   and zero event tags inside `tokens`).
//! - **Addressed felt-outcome retention** (`ChainMemory` + latest-felt
//!   protection per group, mirroring `JOIN-2`'s `SYM-FELT` / `RL-10`).
//!
//! Task-neutral: `K` is any caller-defined key (`Ord + Clone`). Affect stays
//! separate from `tokens` so a downstream reader (such as `modgrad-mouth`)
//! never receives a shortcut label beacon inside its cross-attention vectors.

use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::chains::{ChainMemory, Dropped, Entry, EntryRef, Retention, Tag, View};

/// Positive valence tag stored on `Entry::tag`.
pub const TAG_POSITIVE: Tag = Tag(1);
/// Negative valence tag stored on `Entry::tag`.
pub const TAG_NEGATIVE: Tag = Tag(2);

/// Appraisal affect stored alongside (never mixed into) latent content tokens.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Affect {
    /// Signed valence in `[-1.0, 1.0]`.
    pub valence: f32,
    /// Non-negative arousal / intensity (`>= 0.0`).
    pub arousal: f32,
    /// Non-negative prediction error / surprise (`>= 0.0`).
    pub surprise: f32,
}

impl Affect {
    /// Map signed valence to `TAG_POSITIVE`, `TAG_NEGATIVE`, or `Tag::NONE`.
    pub fn tag(&self, valence_threshold: f32) -> Tag {
        let th = valence_threshold.abs();
        if self.valence >= th {
            TAG_POSITIVE
        } else if self.valence <= -th {
            TAG_NEGATIVE
        } else {
            Tag::NONE
        }
    }

    /// Combined scalar salience (`arousal + surprise`, clamped non-negative).
    pub fn salience(&self) -> f32 {
        self.arousal.max(0.0) + self.surprise.max(0.0)
    }
}

/// One latent memory token belonging to an [`ExperienceSnapshot`].
/// Mirrors `modgrad_mouth::MemToken` without pulling GPU dependencies into
/// `modgrad-memory`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExperienceToken {
    pub role: u16,
    pub tick: u16,
    pub pos: u32,
    pub vec: Vec<f32>,
}

/// Snapshot of an experiencing model's internal latent state plus its
/// separate appraisal affect.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExperienceSnapshot {
    pub enc_dim: usize,
    pub tokens: Vec<ExperienceToken>,
    pub affect: Affect,
}

impl ExperienceSnapshot {
    /// Return a clone with every latent vector zeroed and affect reset
    /// (for zero-masking faithfulness controls).
    pub fn zero_masked(&self) -> Self {
        Self {
            enc_dim: self.enc_dim,
            tokens: self
                .tokens
                .iter()
                .map(|t| ExperienceToken {
                    role: t.role,
                    tick: t.tick,
                    pos: t.pos,
                    vec: vec![0.0; t.vec.len()],
                })
                .collect(),
            affect: Affect::default(),
        }
    }
}

/// Retention policy mirroring `JOIN-2`'s `SYM-FELT`: never evicts a chain
/// head or the latest `TAG_POSITIVE` / `TAG_NEGATIVE` entry in each `group(key)`
/// while an unprotected entry exists. Falls back to oldest non-head, then
/// oldest entry overall.
pub struct KeepHeadsAndLatestFelt<G> {
    pub group: G,
}

impl<G> KeepHeadsAndLatestFelt<G> {
    pub fn new(group: G) -> Self {
        Self { group }
    }
}

impl<K: Ord + Clone, G: Fn(&K) -> u64> Retention<K, ExperienceSnapshot> for KeepHeadsAndLatestFelt<G> {
    fn evict(&self, view: &View<'_, K, ExperienceSnapshot>, _now: u64) -> EntryRef {
        // Track the latest entry (max time, then max EntryRef) per (group, tag) for felt tags.
        let mut latest_felt: HashMap<(u64, Tag), (u64, EntryRef)> = HashMap::new();
        for it in view.iter() {
            let tag = it.entry.tag;
            if tag == TAG_POSITIVE || tag == TAG_NEGATIVE {
                let g = (self.group)(it.key);
                let cand = (it.entry.time, it.id);
                latest_felt
                    .entry((g, tag))
                    .and_modify(|cur| {
                        if cand > *cur {
                            *cur = cand;
                        }
                    })
                    .or_insert(cand);
            }
        }
        let protected: HashSet<EntryRef> = latest_felt.into_values().map(|(_, id)| id).collect();
        view.oldest_where(|it| !it.is_head() && !protected.contains(&it.id))
            .or_else(|| view.oldest_where(|it| !it.is_head()))
            .unwrap_or_else(|| view.oldest_where(|_| true).expect("evict called on empty view"))
    }
}

/// Addressed episodic archive of [`ExperienceSnapshot`]s with affect tagging
/// and optional retroactive appraisal upgrade.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(bound(
    serialize = "K: Serialize",
    deserialize = "K: Deserialize<'de> + Ord"
))]
pub struct FeltEpisodicMemory<K> {
    chains: ChainMemory<K, ExperienceSnapshot>,
    valence_threshold: f32,
}

impl<K: Ord + Clone> FeltEpisodicMemory<K> {
    /// Create an empty memory. `budget = None` keeps every recorded episode.
    pub fn new(budget: Option<usize>, valence_threshold: f32) -> Self {
        Self {
            chains: ChainMemory::new(budget),
            valence_threshold: valence_threshold.abs(),
        }
    }

    /// Record a snapshot at `time` under `key`, setting `Entry::tag` from
    /// `snap.affect.valence` and `Entry::confidence = 1 + max(0, arousal)`.
    pub fn record<R: Retention<K, ExperienceSnapshot>>(
        &mut self,
        key: K,
        time: u64,
        snap: ExperienceSnapshot,
        policy: &R,
    ) -> Vec<Dropped<K, ExperienceSnapshot>> {
        let tag = snap.affect.tag(self.valence_threshold);
        let confidence = (1.0 + snap.affect.arousal.max(0.0)) as f64;
        let entry = Entry {
            time,
            payload: snap,
            confidence,
            tag,
        };
        self.chains.write(key, entry, time, policy)
    }

    /// Retroactively upgrade stored entries in `[window_start, now]` whose
    /// current salience is strictly lower than `affect.salience()`.
    /// Leaves order, keys, and `entry.time` untouched.
    pub fn retroactive_appraise(&mut self, window_start: u64, now: u64, affect: Affect) {
        let target_sal = affect.salience();
        let th = self.valence_threshold;
        for (_, entry) in self.chains.iter_entries_mut() {
            if entry.time >= window_start
                && entry.time <= now
                && entry.payload.affect.salience() < target_sal
            {
                entry.payload.affect = affect;
                entry.tag = affect.tag(th);
                entry.confidence = (1.0 + affect.arousal.max(0.0)) as f64;
            }
        }
    }

    pub fn recall_latest(&self, key: &K) -> Option<&Entry<ExperienceSnapshot>> {
        self.chains.head(key)
    }

    /// Return the latest entry in `key`'s chain carrying `tag`.
    pub fn recall_felt(&self, key: &K, tag: Tag) -> Option<&Entry<ExperienceSnapshot>> {
        self.chains.chain(key).filter(|e| e.tag == tag).last()
    }

    pub fn recall_before(&self, key: &K, time: u64) -> Option<&Entry<ExperienceSnapshot>> {
        self.chains.before(key, time)
    }

    pub fn len(&self) -> usize {
        self.chains.len()
    }

    pub fn is_empty(&self) -> bool {
        self.chains.is_empty()
    }

    pub fn chains(&self) -> &ChainMemory<K, ExperienceSnapshot> {
        &self.chains
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chains::Oldest;

    fn snap(val: f32, arousal: f32, surprise: f32, marker: f32) -> ExperienceSnapshot {
        ExperienceSnapshot {
            enc_dim: 4,
            tokens: vec![ExperienceToken {
                role: 0,
                tick: 0,
                pos: 0,
                vec: vec![marker, 1.0, -1.0, 0.5],
            }],
            affect: Affect {
                valence: val,
                arousal,
                surprise,
            },
        }
    }

    #[test]
    fn affect_tagging_and_salience() {
        let pos = Affect { valence: 0.8, arousal: 0.5, surprise: 0.2 };
        let neg = Affect { valence: -0.6, arousal: 0.9, surprise: 0.4 };
        let neu = Affect { valence: 0.1, arousal: -0.2, surprise: -0.1 };
        assert_eq!(pos.tag(0.3), TAG_POSITIVE);
        assert_eq!(neg.tag(0.3), TAG_NEGATIVE);
        assert_eq!(neu.tag(0.3), Tag::NONE);
        assert!((pos.salience() - 0.7).abs() < 1e-6);
        assert!((neg.salience() - 1.3).abs() < 1e-6);
        assert_eq!(neu.salience(), 0.0);
    }

    #[test]
    fn felt_retention_preserves_felt_episodes_under_flood() {
        // Budget 4 across 2 entities: early felt episodes at t=0,1 followed by routine floods.
        let mut fifo = FeltEpisodicMemory::new(Some(4), 0.3);
        let mut felt = FeltEpisodicMemory::new(Some(4), 0.3);
        let p_fifo = Oldest;
        let p_felt = KeepHeadsAndLatestFelt::new(|k: &u32| *k as u64);

        let events = [
            (0u32, 0u64, snap(0.9, 1.0, 0.5, 10.0)),  // entity 0 positive
            (1u32, 1u64, snap(-0.8, 1.0, 0.6, 20.0)), // entity 1 negative
            (0u32, 2u64, snap(0.0, 0.1, 0.0, 30.0)),  // routine
            (1u32, 3u64, snap(0.0, 0.1, 0.0, 40.0)),  // routine
            (0u32, 4u64, snap(0.0, 0.1, 0.0, 50.0)),  // routine
            (1u32, 5u64, snap(0.0, 0.1, 0.0, 60.0)),  // routine
        ];
        for (k, t, s) in events {
            fifo.record(k, t, s.clone(), &p_fifo);
            felt.record(k, t, s, &p_felt);
        }

        assert!(fifo.recall_felt(&0, TAG_POSITIVE).is_none());
        assert!(fifo.recall_felt(&1, TAG_NEGATIVE).is_none());
        assert_eq!(felt.recall_felt(&0, TAG_POSITIVE).unwrap().payload.tokens[0].vec[0], 10.0);
        assert_eq!(felt.recall_felt(&1, TAG_NEGATIVE).unwrap().payload.tokens[0].vec[0], 20.0);
        assert_eq!(felt.recall_latest(&0).unwrap().time, 4);
        assert_eq!(felt.recall_latest(&1).unwrap().time, 5);
        assert_eq!(felt.len(), 4);
    }

    #[test]
    fn retroactive_appraisal_upgrades_recent_window_only() {
        let mut mem = FeltEpisodicMemory::new(None, 0.3);
        let p = Oldest;
        mem.record(0u32, 1, snap(0.0, 0.1, 0.0, 1.0), &p); // outside window
        mem.record(0u32, 5, snap(0.0, 0.1, 0.0, 2.0), &p); // inside, weak -> upgrade
        mem.record(0u32, 6, snap(0.9, 2.0, 1.0, 3.0), &p); // inside, stronger -> keep
        mem.record(0u32, 9, snap(0.0, 0.1, 0.0, 4.0), &p); // after window

        let shock = Affect { valence: -0.9, arousal: 1.0, surprise: 0.5 };
        mem.retroactive_appraise(4, 7, shock);

        assert_eq!(mem.recall_before(&0, 2).unwrap().tag, Tag::NONE);
        let e5 = mem.recall_before(&0, 6).unwrap();
        assert_eq!(e5.tag, TAG_NEGATIVE);
        assert!((e5.confidence - 2.0).abs() < 1e-6);
        let e6 = mem.recall_before(&0, 7).unwrap();
        assert_eq!(e6.tag, TAG_POSITIVE);
        assert_eq!(mem.recall_latest(&0).unwrap().tag, Tag::NONE);
    }

    #[test]
    fn zero_masked_preserves_shape_and_zeroes_vectors() {
        let s = snap(-0.7, 0.8, 0.5, 42.0);
        let m = s.zero_masked();
        assert_eq!(m.enc_dim, s.enc_dim);
        assert_eq!(m.tokens.len(), s.tokens.len());
        assert_eq!(m.tokens[0].role, s.tokens[0].role);
        assert!(m.tokens[0].vec.iter().all(|&v| v == 0.0));
        assert_eq!(m.affect, Affect::default());
    }

    #[test]
    fn serde_round_trip() {
        let mut mem = FeltEpisodicMemory::new(Some(8), 0.3);
        let p = KeepHeadsAndLatestFelt::new(|k: &String| k.len() as u64);
        mem.record("alice".to_string(), 10, snap(0.8, 0.6, 0.3, 7.0), &p);
        let bytes = bincode::serialize(&mem).unwrap();
        let back: FeltEpisodicMemory<String> = bincode::deserialize(&bytes).unwrap();
        assert_eq!(back.len(), 1);
        assert_eq!(back.recall_felt(&"alice".to_string(), TAG_POSITIVE).unwrap().time, 10);
    }
}
