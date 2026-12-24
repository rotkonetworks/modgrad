//! Per-agent episodic store: lives outside the weights and the tape.
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Episode {
    /// Newest STM entry `a^t` at write time, `[d]`.
    pub key: Vec<f32>,
    /// LTM rows after the tick, `[r × d]`.
    pub facets: Vec<f32>,
    /// Raw observation, so the episode can be re-encoded after training.
    pub obs: Vec<f32>,
    pub surprise: f32,
    pub t: u64,
    pub model_hash: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EpisodicStore {
    pub d: usize,
    pub capacity: usize,
    pub threshold: f32,
    pub episodes: Vec<Episode>,
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let (mut ab, mut aa, mut bb) = (0.0f32, 0.0f32, 0.0f32);
    for (x, y) in a.iter().zip(b) { ab += x * y; aa += x * x; bb += y * y; }
    ab / (aa * bb).sqrt().max(1e-8)
}

impl EpisodicStore {
    pub fn new(d: usize, capacity: usize, threshold: f32) -> Self {
        assert!(d > 0);
        Self { d, capacity, threshold, episodes: Vec::new() }
    }

    /// Write if surprising enough. When full, the least surprising (then oldest) goes.
    pub fn write(&mut self, e: Episode) -> bool {
        let shaped = e.key.len() == self.d && !e.facets.is_empty() && e.facets.len() % self.d == 0;
        let finite = e.surprise.is_finite() && e.key.iter().chain(&e.facets).all(|v| v.is_finite());
        if !shaped || !finite || e.surprise < self.threshold || self.capacity == 0 { return false; }
        if self.episodes.len() >= self.capacity {
            // Episodes from other weights can't be recalled, so they go first.
            let (i, x) = self.episodes.iter().enumerate()
                .min_by(|(_, a), (_, b)| {
                    let live = |x: &Episode| x.model_hash == e.model_hash;
                    live(a).cmp(&live(b))
                        .then(a.surprise.total_cmp(&b.surprise))
                        .then(a.t.cmp(&b.t))
                })
                .unwrap();
            if x.model_hash == e.model_hash && e.surprise < x.surprise { return false; }
            self.episodes.swap_remove(i);
        }
        self.episodes.push(e);
        true
    }

    /// Most similar first. Episodes from other weights are skipped.
    pub fn recall(&self, key: &[f32], model_hash: u64) -> Vec<&Episode> {
        let mut hits: Vec<(f32, &Episode)> = self.episodes.iter()
            .filter(|e| e.model_hash == model_hash)
            .map(|e| (cosine(key, &e.key), e)).collect();
        hits.sort_by(|a, b| b.0.total_cmp(&a.0));
        hits.into_iter().map(|h| h.1).collect()
    }
}

/// Recall for a batch: one store per member, `keys` is batch-major `[B × d]`.
/// Returns token-major `[K·B × d]` rows and which `[K·B]` slots are filled.
pub fn pack(stores: &[&EpisodicStore], keys: &[f32], k: usize, model_hash: u64) -> (Vec<f32>, Vec<bool>) {
    let batch = stores.len();
    if batch == 0 { return (Vec::new(), Vec::new()); }
    let d = stores[0].d;
    assert_eq!(keys.len(), batch * d);
    let mut tokens = vec![0.0f32; k * batch * d];
    let mut filled = vec![false; k * batch];
    for (b, store) in stores.iter().enumerate() {
        assert_eq!(store.d, d);
        let hits = store.recall(&keys[b * d..(b + 1) * d], model_hash);
        for (slot, row) in hits.iter().flat_map(|e| e.facets.chunks_exact(d)).take(k).enumerate() {
            let at = slot * batch + b;
            tokens[at * d..(at + 1) * d].copy_from_slice(row);
            filled[at] = true;
        }
    }
    (tokens, filled)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ep(key: [f32; 2], surprise: f32, t: u64) -> Episode {
        Episode { key: key.to_vec(), facets: key.to_vec(), obs: vec![], surprise, t, model_hash: 7 }
    }

    #[test]
    fn gates_evicts_and_packs() {
        let mut a = EpisodicStore::new(2, 2, 0.5);
        assert!(!a.write(ep([1.0, 0.0], 0.1, 0)));
        assert!(a.write(ep([1.0, 0.0], 0.6, 1)));
        assert!(a.write(ep([0.0, 1.0], 0.9, 2)));
        assert!(a.write(ep([1.0, 1.0], 0.8, 3)));
        assert_eq!(a.episodes.len(), 2);
        assert!(a.recall(&[0.0, 1.0], 8).is_empty());
        let empty = EpisodicStore::new(2, 2, 0.5);
        let (tok, filled) = pack(&[&a, &empty], &[0.0, 1.0, 0.0, 1.0], 2, 7);
        assert_eq!(filled, vec![true, false, true, false]);
        assert_eq!(&tok[..2], &[0.0, 1.0]);
    }

    #[test]
    fn stale_episodes_never_block_new_ones() {
        let mut s = EpisodicStore::new(2, 1, 0.0);
        assert!(s.write(ep([1.0, 0.0], 9.0, 0)));
        let mut fresh = ep([0.0, 1.0], 0.1, 1);
        fresh.model_hash = 8;
        assert!(s.write(fresh));
        assert_eq!(s.recall(&[0.0, 1.0], 8).len(), 1);
    }
}
