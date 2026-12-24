//! Chains: every write to a key is kept, in order, under a fixed budget.
//!
//! A [`ChainMemory`] holds, per key, the ordered list of writes made to it
//! (its *chain*). The newest entry of a chain is its *head*: what is true
//! now. Older entries answer "what was true then" ([`ChainMemory::before`])
//! and "what was it before" ([`ChainMemory::previous`]). Writes arrive in
//! non-decreasing time; an out-of-order write is still filed in its place,
//! after the entries of equal time.
//!
//! An optional budget bounds the total number of entries over all keys. When
//! a write leaves the memory over budget, a [`Retention`] policy is asked,
//! one entry at a time, which entry leaves. The policy sees only the memory
//! as it is ([`View`]). Three policies ship: [`Oldest`] (recency only),
//! [`KeepHeads`] (oldest entry that is not a head, else the oldest) and
//! [`LinearKeep`] (lowest linear score of per-entry features leaves; see
//! [`standard_features`]). Anything else is a caller-side `impl Retention`.
//!
//! Determinism. Entries are enumerated in write order ([`View::iter`]),
//! chains in key order, and every tie is broken the same way: lowest score,
//! then older time, then smaller key, then earlier write.
//!
//! This module is mechanism only: no training, no rewards, no I/O. The
//! payload `P`, the key `K` and the meaning of [`Tag`] belong to the caller.

use std::collections::{BTreeMap, HashMap};

use serde::{Deserialize, Serialize};

/// A small label on an entry. `Tag(0)` is "untagged"; any other value means
/// whatever the caller says it means.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default, Serialize, Deserialize)]
pub struct Tag(pub u8);

impl Tag {
    pub const NONE: Tag = Tag(0);
    pub fn is_tagged(self) -> bool { self.0 != 0 }
}

/// One write to a key. `P` is the caller's payload (an id, a vector, a span).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Entry<P> {
    pub time: u64,
    pub payload: P,
    /// How sure the writer was, as the caller defines it (1.0 when it did not say).
    pub confidence: f64,
    pub tag: Tag,
}

impl<P> Entry<P> {
    /// An untagged entry with confidence 1.
    pub fn new(time: u64, payload: P) -> Self {
        Entry { time, payload, confidence: 1.0, tag: Tag::NONE }
    }
}

/// An opaque handle to one stored entry, valid until that entry is dropped.
/// Handles grow with write order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct EntryRef(u64);

/// An entry that left the memory at overflow.
#[derive(Debug, Clone, PartialEq)]
pub struct Dropped<K, P> {
    pub key: K,
    pub entry: Entry<P>,
}

/// Ordered writes per key, under an optional budget on the total entry count.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(bound(
    serialize = "K: Serialize, P: Serialize",
    deserialize = "K: Deserialize<'de> + Ord, P: Deserialize<'de>"
))]
pub struct ChainMemory<K, P> {
    budget: Option<usize>,
    next: u64,
    /// Every stored entry, in write order.
    arena: BTreeMap<EntryRef, (K, Entry<P>)>,
    /// Per key, its entries oldest first. Never holds an empty chain.
    chains: BTreeMap<K, Vec<EntryRef>>,
}

/// A read-only look at a memory, handed to a [`Retention`] policy.
pub struct View<'a, K, P> {
    mem: &'a ChainMemory<K, P>,
}

impl<K, P> Clone for View<'_, K, P> { fn clone(&self) -> Self { *self } }
impl<K, P> Copy for View<'_, K, P> {}

/// One entry as a policy sees it.
pub struct Item<'a, K, P> {
    pub id: EntryRef,
    pub key: &'a K,
    pub entry: &'a Entry<P>,
    /// 0 for the head of its chain, 1 for the entry below it, and so on.
    pub depth: usize,
    /// Number of entries in its chain.
    pub chain_len: usize,
}

impl<K, P> Clone for Item<'_, K, P> { fn clone(&self) -> Self { *self } }
impl<K, P> Copy for Item<'_, K, P> {}

impl<K, P> Item<'_, K, P> {
    pub fn is_head(&self) -> bool { self.depth == 0 }
}

/// The decision at overflow: which entry leaves. Called once per entry to
/// drop, on the memory as it stands (including the entries just written).
/// `now` is the time of the write that caused the overflow. The returned
/// handle must name an entry of `view`.
pub trait Retention<K, P> {
    fn evict(&self, view: &View<'_, K, P>, now: u64) -> EntryRef;
}

impl<K: Ord + Clone, P> ChainMemory<K, P> {
    /// An empty memory. `None` means no budget: nothing is ever dropped.
    pub fn new(budget: Option<usize>) -> Self {
        ChainMemory { budget, next: 0, arena: BTreeMap::new(), chains: BTreeMap::new() }
    }

    pub fn budget(&self) -> Option<usize> { self.budget }

    /// Total number of entries over all keys.
    pub fn len(&self) -> usize { self.arena.len() }
    pub fn is_empty(&self) -> bool { self.arena.is_empty() }

    /// Keys that have at least one entry, in key order.
    pub fn keys(&self) -> impl Iterator<Item = &K> { self.chains.keys() }

    pub fn view(&self) -> View<'_, K, P> { View { mem: self } }

    /// Write one entry, then drop entries by `policy` while over budget.
    pub fn write<R: Retention<K, P>>(&mut self, key: K, entry: Entry<P>, now: u64, policy: &R) -> Vec<Dropped<K, P>> {
        self.insert(key, entry);
        self.enforce(now, policy)
    }

    /// Write all `writes` (the writes of one input), then drop entries by
    /// `policy` while over budget. The policy never sees a half-written batch.
    pub fn write_batch<R: Retention<K, P>>(
        &mut self,
        writes: impl IntoIterator<Item = (K, Entry<P>)>,
        now: u64,
        policy: &R,
    ) -> Vec<Dropped<K, P>> {
        for (k, e) in writes { self.insert(k, e); }
        self.enforce(now, policy)
    }

    /// The newest entry of `key`: what is true now.
    pub fn head(&self, key: &K) -> Option<&Entry<P>> {
        self.chains.get(key).and_then(|c| c.last()).map(|r| self.entry(*r))
    }

    /// The entry below the head of `key`.
    pub fn previous(&self, key: &K) -> Option<&Entry<P>> {
        let c = self.chains.get(key)?;
        c.len().checked_sub(2).map(|i| self.entry(c[i]))
    }

    /// The newest entry of `key` strictly older than `time`: what was true then.
    pub fn before(&self, key: &K, time: u64) -> Option<&Entry<P>> {
        self.chains.get(key)?.iter().rev().map(|r| self.entry(*r)).find(|e| e.time < time)
    }

    /// The entries of `key`, oldest first (empty if the key is unknown).
    pub fn chain<'a>(&'a self, key: &K) -> impl Iterator<Item = &'a Entry<P>> + use<'a, K, P> {
        let refs: &'a [EntryRef] = self.chains.get(key).map_or(&[], |v| v.as_slice());
        refs.iter().map(move |r| self.entry(*r))
    }

    /// The entry with the greatest time among keys accepted by `keys` and
    /// entries accepted by `entry`. Ties go to the smaller key, then to the
    /// entry written first.
    pub fn latest_where(&self, keys: impl Fn(&K) -> bool, entry: impl Fn(&Entry<P>) -> bool) -> Option<(&K, &Entry<P>)> {
        let mut best: Option<(&K, &Entry<P>)> = None;
        for (k, c) in &self.chains {
            if !keys(k) { continue; }
            for r in c {
                let e = self.entry(*r);
                if entry(e) && best.map_or(true, |(_, b)| e.time > b.time) { best = Some((k, e)); }
            }
        }
        best
    }

    /// Mutable access to every stored `(key, entry)` in write order. Callers
    /// must not mutate `entry.time` (chain ordering invariant).
    pub fn iter_entries_mut(&mut self) -> impl Iterator<Item = (&K, &mut Entry<P>)> {
        self.arena.values_mut().map(|(k, e)| (&*k, e))
    }

    fn entry(&self, r: EntryRef) -> &Entry<P> { &self.arena[&r].1 }

    fn insert(&mut self, key: K, entry: Entry<P>) {
        let id = EntryRef(self.next);
        self.next += 1;
        let chain = self.chains.entry(key.clone()).or_default();
        let arena = &self.arena;
        let pos = chain.partition_point(|r| arena[r].1.time <= entry.time);
        chain.insert(pos, id);
        self.arena.insert(id, (key, entry));
    }

    fn remove(&mut self, id: EntryRef) -> Dropped<K, P> {
        let (key, entry) = self.arena.remove(&id).expect("Retention::evict returned a handle that is not in the memory");
        let chain = self.chains.get_mut(&key).expect("chain of a stored entry");
        let pos = chain.iter().position(|r| *r == id).expect("entry is in its chain");
        chain.remove(pos);
        if chain.is_empty() { self.chains.remove(&key); }
        Dropped { key, entry }
    }

    fn enforce<R: Retention<K, P>>(&mut self, now: u64, policy: &R) -> Vec<Dropped<K, P>> {
        let mut out = Vec::new();
        let Some(b) = self.budget else { return out };
        while self.len() > b {
            let id = policy.evict(&self.view(), now);
            out.push(self.remove(id));
        }
        out
    }
}

impl<'a, K: Ord + Clone, P> View<'a, K, P> {
    pub fn len(&self) -> usize { self.mem.len() }
    pub fn is_empty(&self) -> bool { self.mem.is_empty() }

    /// The underlying memory, for `head`/`before`/... queries.
    pub fn memory(&self) -> &'a ChainMemory<K, P> { self.mem }

    /// Every entry, in write order.
    pub fn iter(&self) -> impl Iterator<Item = Item<'a, K, P>> + use<'a, K, P> {
        let mem = self.mem;
        mem.arena.iter().map(move |(id, (key, entry))| {
            let c = &mem.chains[key];
            let pos = c.iter().position(|r| r == id).expect("entry is in its chain");
            Item { id: *id, key, entry, depth: c.len() - 1 - pos, chain_len: c.len() }
        })
    }

    /// One entry by handle.
    pub fn get(&self, id: EntryRef) -> Option<Item<'a, K, P>> {
        let (key, entry) = self.mem.arena.get(&id)?;
        let c = &self.mem.chains[key];
        let pos = c.iter().position(|r| *r == id)?;
        Some(Item { id, key, entry, depth: c.len() - 1 - pos, chain_len: c.len() })
    }

    /// Chains in key order, each as handles oldest first.
    pub fn chains(&self) -> impl Iterator<Item = (&'a K, &'a [EntryRef])> + use<'a, K, P> {
        self.mem.chains.iter().map(|(k, v)| (k, v.as_slice()))
    }

    /// The oldest entry (lowest time, then smaller key, then earlier write)
    /// among those accepted by `ok`.
    pub fn oldest_where(&self, ok: impl Fn(&Item<'a, K, P>) -> bool) -> Option<EntryRef> {
        self.iter()
            .filter(|it| ok(it))
            .min_by(|a, b| a.entry.time.cmp(&b.entry.time).then_with(|| a.key.cmp(b.key)))
            .map(|it| it.id)
    }
}

/// Drops the oldest entry (lowest time, then smaller key). Recency only.
#[derive(Debug, Clone, Copy, Default)]
pub struct Oldest;

impl<K: Ord + Clone, P> Retention<K, P> for Oldest {
    fn evict(&self, view: &View<'_, K, P>, _now: u64) -> EntryRef {
        view.oldest_where(|_| true).expect("evict on an empty memory")
    }
}

/// Drops the oldest entry that is not a head; when every entry is a head,
/// the oldest head.
#[derive(Debug, Clone, Copy, Default)]
pub struct KeepHeads;

impl<K: Ord + Clone, P> Retention<K, P> for KeepHeads {
    fn evict(&self, view: &View<'_, K, P>, _now: u64) -> EntryRef {
        view.oldest_where(|it| !it.is_head())
            .or_else(|| view.oldest_where(|_| true))
            .expect("evict on an empty memory")
    }
}

/// Drops the entry with the lowest `weights · features`; ties go to the older
/// entry, then the smaller key, then the earlier write. `features` returns
/// one row per entry in [`View::iter`] order (see [`standard_features`]). The
/// score is the dot product over the first `weights.len()` features, so a
/// shorter weight vector ignores the trailing features.
pub struct LinearKeep<F, const N: usize = STANDARD_FEATURES> {
    pub weights: Vec<f64>,
    pub features: F,
}

impl<F, const N: usize> LinearKeep<F, N> {
    pub fn new(weights: Vec<f64>, features: F) -> Self { LinearKeep { weights, features } }
}

/// A [`LinearKeep`] over [`standard_features`], with `group` mapping a key to
/// the unit its "latest tagged" features are taken over.
pub fn standard_keep<K: Ord + Clone, P>(
    weights: Vec<f64>,
    group: impl Fn(&K) -> u64,
) -> LinearKeep<impl Fn(&View<'_, K, P>, u64) -> Vec<[f64; STANDARD_FEATURES]>, STANDARD_FEATURES> {
    LinearKeep::new(weights, move |v: &View<'_, K, P>, now| standard_features(v, now, &group))
}

impl<K, P, F, const N: usize> Retention<K, P> for LinearKeep<F, N>
where
    K: Ord + Clone,
    F: Fn(&View<'_, K, P>, u64) -> Vec<[f64; N]>,
{
    fn evict(&self, view: &View<'_, K, P>, now: u64) -> EntryRef {
        let items: Vec<Item<'_, K, P>> = view.iter().collect();
        let f = (self.features)(view, now);
        assert_eq!(f.len(), items.len(), "LinearKeep: features must return one row per entry");
        let sc: Vec<f64> = f.iter().map(|x| x.iter().zip(&self.weights).map(|(a, b)| a * b).sum()).collect();
        let best = (0..items.len())
            .min_by(|&a, &b| {
                sc[a].total_cmp(&sc[b])
                    .then_with(|| items[a].entry.time.cmp(&items[b].entry.time))
                    .then_with(|| items[a].key.cmp(items[b].key))
            })
            .expect("evict on an empty memory");
        items[best].id
    }
}

/// Number of columns of [`standard_features`].
pub const STANDARD_FEATURES: usize = 10;

/// The per-entry features the keep-score has been trained on, one row per
/// entry in [`View::iter`] order, at decision time `now`. Columns:
///
/// 0. head of its chain (1/0)
/// 1. the entry just below the head (1/0)
/// 2. `1 / (1 + depth)`
/// 3. recency: `1 - (now - time) / (now + 1)`
/// 4. chain length over the longest chain
/// 5. context: the share of the other chains whose head is newer than this
///    entry and for which this is the newest entry of its chain older than
///    that head (0 when there is only one chain)
/// 6. confidence
/// 7. tagged (tag != 0)
/// 8. newest entry with tag 2 among the entries whose key maps to the same
///    `group` (entries sharing that newest time all count) (1/0)
/// 9. the same for tag 1 (1/0)
///
/// `group` maps a key to the unit that "newest tagged" is taken over (the
/// entity, when a key is entity x attribute).
pub fn standard_features<K: Ord + Clone, P>(
    view: &View<'_, K, P>,
    now: u64,
    group: impl Fn(&K) -> u64,
) -> Vec<[f64; STANDARD_FEATURES]> {
    let items: Vec<Item<'_, K, P>> = view.iter().collect();
    let n = items.len();
    let at: HashMap<EntryRef, usize> = items.iter().enumerate().map(|(i, it)| (it.id, i)).collect();
    let chains: Vec<Vec<usize>> = view.chains().map(|(_, rs)| rs.iter().map(|r| at[r]).collect()).collect();
    let time = |i: usize| items[i].entry.time;

    let maxlen = chains.iter().map(|c| c.len()).max().unwrap_or(1).max(1) as f64;
    let mut cnt = vec![0usize; n];
    for (s, cs) in chains.iter().enumerate() {
        for (s2, c2) in chains.iter().enumerate() {
            if s2 == s { continue; }
            let t = time(*c2.last().unwrap());
            if let Some(&i) = cs.iter().rev().find(|&&i| time(i) < t) { cnt[i] += 1; }
        }
    }
    let denom = chains.len().saturating_sub(1) as f64;

    let mut newest: BTreeMap<(u64, u8), u64> = BTreeMap::new();
    for it in &items {
        if it.entry.tag.is_tagged() {
            let b = newest.entry((group(it.key), it.entry.tag.0)).or_insert(it.entry.time);
            if it.entry.time > *b { *b = it.entry.time; }
        }
    }
    let latest = |i: usize, tag: u8| -> f64 {
        let it = &items[i];
        (it.entry.tag.0 == tag && newest[&(group(it.key), tag)] == it.entry.time) as u8 as f64
    };

    let mut f = vec![[0.0; STANDARD_FEATURES]; n];
    for c in &chains {
        for (pos, &i) in c.iter().enumerate() {
            let depth = c.len() - 1 - pos;
            f[i] = [
                (depth == 0) as u8 as f64,
                (depth == 1) as u8 as f64,
                1.0 / (1.0 + depth as f64),
                1.0 - (now as f64 - time(i) as f64) / (now as f64 + 1.0),
                c.len() as f64 / maxlen,
                if denom > 0.0 { cnt[i] as f64 / denom } else { 0.0 },
                items[i].entry.confidence,
                items[i].entry.tag.is_tagged() as u8 as f64,
                latest(i, 2),
                latest(i, 1),
            ];
        }
    }
    f
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    type M = ChainMemory<u32, u32>;

    fn e(time: u64, payload: u32) -> Entry<u32> { Entry::new(time, payload) }

    fn times(m: &M, k: u32) -> Vec<u64> { m.chain(&k).map(|x| x.time).collect() }

    #[test]
    fn oldest_evicts_the_oldest() {
        let mut m = M::new(Some(2));
        assert!(m.write(5, e(1, 0), 1, &Oldest).is_empty());
        assert!(m.write(6, e(2, 0), 2, &Oldest).is_empty());
        let d = m.write(5, e(3, 0), 3, &Oldest);
        assert_eq!(d.len(), 1);
        assert_eq!((d[0].key, d[0].entry.time), (5, 1));
        assert_eq!(m.len(), 2);
        // the dropped head-less chain disappears from keys when emptied
        let d = m.write(7, e(4, 0), 4, &Oldest);
        assert_eq!((d[0].key, d[0].entry.time), (6, 2));
        assert_eq!(m.keys().copied().collect::<Vec<_>>(), vec![5, 7]);
    }

    #[test]
    fn keep_heads_never_evicts_a_head_while_a_non_head_exists() {
        let mut m = M::new(Some(2));
        m.write(1, e(0, 0), 0, &KeepHeads);
        m.write(2, e(1, 0), 1, &KeepHeads);
        let d = m.write(1, e(2, 0), 2, &KeepHeads);
        assert_eq!((d[0].key, d[0].entry.time), (1, 0), "the old entry of key 1 goes, not the older head of key 2");
        // all heads now: falls back to the oldest head
        let d = m.write(3, e(3, 0), 3, &KeepHeads);
        assert_eq!((d[0].key, d[0].entry.time), (2, 1));

        // randomised: whenever a non-head exists the dropped entry is a non-head
        let mut s = 12345u64;
        let mut rnd = |n: u64| { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (s >> 33) % n };
        for _ in 0..200 {
            let mut m = M::new(None);
            let n = 2 + rnd(12);
            for i in 0..n { m.write(rnd(4) as u32, e(i * 2 + rnd(2), 0), i, &Oldest); }
            let before: Vec<bool> = m.view().iter().map(|it| it.is_head()).collect();
            let id = KeepHeads.evict(&m.view(), 99);
            let pos = m.view().iter().position(|it| it.id == id).unwrap();
            if before.iter().any(|h| !h) { assert!(!before[pos]); }
        }
    }

    #[test]
    fn no_budget_evicts_nothing() {
        let mut m = M::new(None);
        for i in 0..50 { assert!(m.write((i % 3) as u32, e(i, 0), i, &Oldest).is_empty()); }
        assert_eq!(m.len(), 50);
        // a budget that is not exceeded evicts nothing either
        let mut m = M::new(Some(50));
        for i in 0..50 { assert!(m.write((i % 3) as u32, e(i, 0), i, &KeepHeads).is_empty()); }
    }

    struct Spy(RefCell<Vec<usize>>);
    impl Retention<u32, u32> for Spy {
        fn evict(&self, view: &View<'_, u32, u32>, now: u64) -> EntryRef {
            self.0.borrow_mut().push(view.len());
            Oldest.evict(view, now)
        }
    }

    #[test]
    fn write_batch_evicts_only_after_the_whole_batch() {
        let spy = Spy(RefCell::new(Vec::new()));
        let mut m = M::new(Some(1));
        let d = m.write_batch([(1, e(0, 0)), (2, e(0, 1)), (3, e(0, 2))], 0, &spy);
        assert_eq!(d.len(), 2);
        assert_eq!(*spy.0.borrow(), vec![3, 2], "the policy first sees all three entries");
        // single writes see the memory after each write
        let spy = Spy(RefCell::new(Vec::new()));
        let mut m = M::new(Some(1));
        for (i, k) in [1u32, 2, 3].iter().enumerate() { m.write(*k, e(0, 0), i as u64, &spy); }
        assert_eq!(*spy.0.borrow(), vec![2, 2]);
    }

    #[test]
    fn ties_go_to_the_smaller_key() {
        for policy in [0, 1] {
            let mut m = M::new(Some(2));
            m.write_batch([(9, e(4, 0)), (3, e(4, 0))], 4, &Oldest);
            let d = if policy == 0 { m.write(5, e(4, 0), 4, &Oldest) } else { m.write(5, e(4, 0), 4, &KeepHeads) };
            assert_eq!(d[0].key, 3, "same time: smaller key leaves first");
        }
        // LinearKeep: equal scores -> older time, then smaller key
        let lk = standard_keep::<u32, u32>(vec![0.0; 3], |_| 0);
        let mut m = M::new(Some(2));
        m.write_batch([(8, e(2, 0)), (7, e(1, 0))], 2, &lk);
        let d = m.write(9, e(3, 0), 3, &lk);
        assert_eq!((d[0].key, d[0].entry.time), (7, 1), "older time first");
        let mut m = M::new(Some(2));
        m.write_batch([(8, e(2, 0)), (7, e(2, 0))], 2, &lk);
        let d = m.write(9, e(3, 0), 3, &lk);
        assert_eq!(d[0].key, 7, "same time: smaller key");
    }

    #[test]
    fn head_previous_before_latest_where() {
        let mut m = M::new(None);
        let mut w = |k, t, p, tag: u8| { let mut x = e(t, p); x.tag = Tag(tag); m.write(k, x, t, &Oldest); };
        w(1, 1, 10, 0); w(1, 4, 11, 1); w(1, 7, 12, 0);
        w(2, 4, 20, 1); w(2, 6, 21, 0);
        assert_eq!(m.head(&1).unwrap().payload, 12);
        assert_eq!(m.previous(&1).unwrap().payload, 11);
        assert_eq!(m.previous(&2).unwrap().payload, 20);
        assert!(m.head(&3).is_none() && m.previous(&3).is_none() && m.before(&3, 9).is_none());
        assert_eq!(m.before(&1, 7).unwrap().payload, 11, "strictly older");
        assert_eq!(m.before(&1, 8).unwrap().payload, 12);
        assert_eq!(m.before(&1, 4).unwrap().payload, 10);
        assert!(m.before(&1, 1).is_none());
        assert_eq!(times(&m, 1), vec![1, 4, 7]);
        assert_eq!(m.chain(&3).count(), 0);
        let (k, x) = m.latest_where(|_| true, |_| true).unwrap();
        assert_eq!((*k, x.payload), (1, 12));
        let (k, x) = m.latest_where(|_| true, |x| x.tag == Tag(1)).unwrap();
        assert_eq!((*k, x.time), (1, 4), "tie at time 4: smaller key");
        let (k, x) = m.latest_where(|k| *k == 2, |_| true).unwrap();
        assert_eq!((*k, x.payload), (2, 21));
        assert!(m.latest_where(|_| true, |x| x.time > 100).is_none());
    }

    #[test]
    fn out_of_order_write_is_filed_by_time() {
        let mut m = M::new(None);
        m.write(1, e(5, 0), 5, &Oldest);
        m.write(1, e(2, 1), 5, &Oldest);
        m.write(1, e(5, 2), 5, &Oldest);
        assert_eq!(m.chain(&1).map(|x| x.payload).collect::<Vec<_>>(), vec![1, 0, 2]);
    }

    fn hand_built() -> M {
        // key 10 and 11 are one group (key / 10 == 1), key 20 another.
        let mut m = M::new(None);
        let mut w = |k, t, c: f64, tag: u8| m.write(k, Entry { time: t, payload: 0, confidence: c, tag: Tag(tag) }, t, &Oldest);
        w(10, 0, 1.0, 0); // e0
        w(20, 1, 0.8, 1); // e1
        w(11, 2, 0.6, 2); // e2
        w(10, 3, 0.4, 2); // e3
        w(11, 3, 0.2, 2); // e4 (same time as e3, same group, same tag)
        w(20, 5, 0.9, 0); // e5
        m
    }

    #[test]
    fn standard_features_on_a_hand_built_memory() {
        let m = hand_built();
        let f = standard_features(&m.view(), 6, |k| (*k / 10) as u64);
        let r = |x: f64| x / 7.0;
        let want: [[f64; 10]; 6] = [
            [0.0, 1.0, 0.5, r(1.0), 1.0, 0.5, 1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.5, r(2.0), 1.0, 1.0, 0.8, 1.0, 0.0, 1.0],
            [0.0, 1.0, 0.5, r(3.0), 1.0, 0.5, 0.6, 1.0, 0.0, 0.0],
            [1.0, 0.0, 1.0, r(4.0), 1.0, 0.5, 0.4, 1.0, 1.0, 0.0],
            [1.0, 0.0, 1.0, r(4.0), 1.0, 0.5, 0.2, 1.0, 1.0, 0.0],
            [1.0, 0.0, 1.0, r(6.0), 1.0, 0.0, 0.9, 0.0, 0.0, 0.0],
        ];
        assert_eq!(f.len(), 6);
        for (i, (a, b)) in f.iter().zip(&want).enumerate() {
            for j in 0..10 { assert!((a[j] - b[j]).abs() < 1e-12, "entry {i} feature {j}: {} vs {}", a[j], b[j]); }
        }
        // with every key in its own group: key 11's older tag-2 entry (e2) is no longer newest, e3 and e4 are
        let f = standard_features(&m.view(), 6, |k| *k as u64);
        assert_eq!((f[2][8], f[3][8], f[4][8]), (0.0, 1.0, 1.0));
        // a single chain has no context
        let mut one = M::new(None);
        one.write(1, e(0, 0), 0, &Oldest);
        one.write(1, e(1, 0), 1, &Oldest);
        let f = standard_features(&one.view(), 1, |_| 0);
        assert_eq!((f[0][5], f[1][5]), (0.0, 0.0));
    }

    #[test]
    fn linear_keep_on_heads_keeps_heads() {
        let lk = standard_keep::<u32, u32>(vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], |_| 0);
        let mut m = hand_built();
        // heads are e3, e4, e5; with weights only on feature 0 any non-head leaves first
        m.budget = Some(3);
        let d = m.write(30, e(6, 0), 6, &lk);
        assert_eq!(d.len(), 4);
        for x in &d { assert!(x.entry.time <= 3); }
        // ties among equal scores broke to the oldest: e0 (time 0) first
        assert_eq!(d[0].entry.time, 0);
        assert!(m.view().iter().all(|it| it.is_head()));
    }

    #[test]
    fn serde_round_trip() {
        let mut m = hand_built();
        m.budget = Some(4);
        let bytes = bincode::serialize(&m).unwrap();
        let back: M = bincode::deserialize(&bytes).unwrap();
        assert_eq!(back.len(), m.len());
        assert_eq!(back.budget(), Some(4));
        for k in [10u32, 11, 20] { assert_eq!(times(&back, k), times(&m, k)); }
        let a = standard_features(&m.view(), 6, |k| (*k / 10) as u64);
        let b = standard_features(&back.view(), 6, |k| (*k / 10) as u64);
        assert_eq!(a, b);
        // the restored memory keeps working: handles keep growing
        let mut back = back;
        back.write(10, e(9, 0), 9, &Oldest);
        assert_eq!(back.len(), 4);
    }
}
