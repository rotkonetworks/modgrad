//! N-gram hints: an exact, count-based next-token store that a backbone reads
//! as a hint, after Brunborg's "n-gram hinted LM" (brunborg.com/n-gram-hinted-lm).
//!
//! Unlike [`crate::engram`] (hashed rows learned by gradient), nothing in the
//! table is trained. For each n-gram order the table remembers which token
//! followed each n-gram in the token stream it has observed, how often the
//! n-gram occurred (count) and how often its top continuation followed it
//! (purity = top count / count). At a position `t` the hint is the top
//! continuation of the longest observed n-gram ending at `t`: a guess for the
//! token at `t + 1`.
//!
//! The backbone takes the hint through its own embedding of the hinted token
//! and a learned trust per (order, count bucket, purity bucket):
//!
//! ```text
//! b      = (ℓ, c, p)                       order index, count bucket, purity bucket
//! y_{s,t} = α_s · (σ_b · E[hint_t] + β_b)   at each insertion site s; 0 without a hint
//! ```
//!
//! [`HintTable`] is the store; [`HintTrust`] the dense parameters and their
//! Ops-generic forward. The store grows by [`HintTable::observe`], so the
//! same structure serves a corpus (built ahead) and an episode (the stream so
//! far): looking a position up before observing it keeps hints causal.
//!
//! Approximation: each n-gram keeps up to [`TRACKED`] candidate continuations
//! with counts (space-saving: a new token replaces the least counted one,
//! inheriting its count). With more distinct continuations than that, top
//! and purity are estimates. Different n-grams can share a 64-bit key with
//! probability ~n²/2⁶⁵; the table does not detect that.

use std::collections::HashMap;

use modgrad_autograd::{Ops, Tensor};
use modgrad_compute::neuron::SimpleRng;
use serde::{Deserialize, Serialize};

/// Candidate continuations tracked per n-gram.
pub const TRACKED: usize = 4;

/// Shape of a hint store and its trust parameters.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HintConfig {
    /// N-gram orders, any order; lookups try the longest first.
    pub orders: Vec<usize>,
    /// Lower edges of the count buckets after the first (the first holds
    /// counts below `count_edges[0]`): `count_edges.len() + 1` buckets.
    pub count_edges: Vec<u32>,
    /// Lower edges of the purity buckets after the first, in (0, 1].
    pub purity_edges: Vec<f32>,
    /// A hint needs its n-gram seen at least this often.
    pub min_count: u32,
}

impl HintConfig {
    /// 7 count buckets and 6 purity buckets, as the article.
    pub fn new(orders: Vec<usize>) -> Self {
        HintConfig { orders, count_edges: vec![2, 3, 5, 9, 17, 65], purity_edges: vec![0.3, 0.5, 0.7, 0.9, 0.99], min_count: 1 }
    }
    pub fn n_count(&self) -> usize { self.count_edges.len() + 1 }
    pub fn n_purity(&self) -> usize { self.purity_edges.len() + 1 }
    /// Trust buckets: orders × count buckets × purity buckets.
    pub fn n_buckets(&self) -> usize { self.orders.len() * self.n_count() * self.n_purity() }
}

/// One hint: the guessed next token and the bucket that sets its trust.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Hint {
    pub token: u32,
    /// Index into the config's orders (sorted longest first, see [`HintTable::orders`]).
    pub order: usize,
    pub count: u32,
    pub top_count: u32,
    /// Flat trust bucket in `0..n_buckets`.
    pub bucket: usize,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct Entry {
    total: u32,
    cand: [(u32, u32); TRACKED],
    used: u8,
}

impl Entry {
    fn add(&mut self, tok: u32) {
        self.total = self.total.saturating_add(1);
        let n = self.used as usize;
        if let Some(c) = self.cand[..n].iter_mut().find(|c| c.0 == tok) { c.1 += 1; return; }
        if n < TRACKED { self.cand[n] = (tok, 1); self.used += 1; return; }
        let m = (0..TRACKED).min_by_key(|&i| self.cand[i].1).unwrap();
        self.cand[m] = (tok, self.cand[m].1 + 1);
    }
    fn top(&self) -> (u32, u32) {
        *self.cand[..self.used as usize].iter().max_by(|a, b| a.1.cmp(&b.1).then(b.0.cmp(&a.0))).expect("entry is never empty")
    }
}

/// The store: one map per order from an n-gram's key to its continuations.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HintTable {
    pub cfg: HintConfig,
    /// The orders, longest first; [`Hint::order`] indexes this.
    orders: Vec<usize>,
    maps: Vec<HashMap<u64, Entry>>,
    /// The last `max order` tokens observed, so streams can be fed in pieces.
    tail: Vec<u32>,
    observed: u64,
}

/// Key of the n-gram `gram` (frozen: tables saved under it must keep their keys).
fn key(gram: &[u32]) -> u64 {
    const MUL: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut h = 0x6E67_7261_6D68_696E_u64 ^ gram.len() as u64;
    for &x in gram { h = (h ^ x as u64).wrapping_mul(MUL); h ^= h >> 31; }
    h ^ (h >> 29)
}

impl HintTable {
    pub fn new(cfg: HintConfig) -> Self {
        assert!(!cfg.orders.is_empty() && cfg.orders.iter().all(|&n| n >= 1), "orders must be ≥ 1");
        assert!(cfg.count_edges.windows(2).all(|w| w[0] < w[1]) && cfg.purity_edges.windows(2).all(|w| w[0] < w[1]), "bucket edges must increase");
        let mut orders = cfg.orders.clone();
        orders.sort_unstable_by(|a, b| b.cmp(a));
        orders.dedup();
        assert_eq!(orders.len(), cfg.orders.len(), "orders must be distinct");
        let maps = vec![HashMap::new(); orders.len()];
        HintTable { cfg, orders, maps, tail: Vec::new(), observed: 0 }
    }

    /// The orders, longest first.
    pub fn orders(&self) -> &[usize] { &self.orders }
    /// Tokens observed so far.
    pub fn observed(&self) -> u64 { self.observed }
    /// Distinct n-grams stored per order (longest first).
    pub fn sizes(&self) -> Vec<usize> { self.maps.iter().map(|m| m.len()).collect() }

    /// Append `tokens` to the observed stream: every n-gram that now has a
    /// following token counts that token.
    pub fn observe(&mut self, tokens: &[u32]) {
        let max = self.orders[0];
        let mut buf = std::mem::take(&mut self.tail);
        let start = buf.len();
        buf.extend_from_slice(tokens);
        for j in start..buf.len() {
            for (oi, &n) in self.orders.iter().enumerate() {
                if j >= n { self.maps[oi].entry(key(&buf[j - n..j])).or_default().add(buf[j]); }
            }
        }
        self.observed += tokens.len() as u64;
        let keep = buf.len().min(max);
        self.tail = buf[buf.len() - keep..].to_vec();
    }

    /// Forget the stream's tail so the next [`Self::observe`] starts a new
    /// stream (no n-gram spans the break). Counts are kept.
    pub fn break_stream(&mut self) { self.tail.clear(); }

    /// The hint for the token after `context` (its last tokens are the
    /// n-gram): the longest order whose n-gram was seen at least
    /// `min_count` times.
    pub fn lookup(&self, context: &[u32]) -> Option<Hint> {
        for (oi, &n) in self.orders.iter().enumerate() {
            if context.len() < n { continue; }
            let Some(e) = self.maps[oi].get(&key(&context[context.len() - n..])) else { continue };
            if e.total < self.cfg.min_count { continue; }
            let (token, top_count) = e.top();
            return Some(Hint { token, order: oi, count: e.total, top_count, bucket: self.bucket(oi, e.total, top_count) });
        }
        None
    }

    /// The hint from order index `oi` alone (no fallback to shorter orders).
    pub fn lookup_at(&self, context: &[u32], oi: usize) -> Option<Hint> {
        let n = self.orders[oi];
        if context.len() < n { return None; }
        let e = self.maps[oi].get(&key(&context[context.len() - n..]))?;
        if e.total < self.cfg.min_count { return None; }
        let (token, top_count) = e.top();
        Some(Hint { token, order: oi, count: e.total, top_count, bucket: self.bucket(oi, e.total, top_count) })
    }

    /// Hints for every position of `tokens`: position `t` sees `prefix`
    /// (tokens before the sequence, may be empty) then `tokens[..=t]`.
    pub fn lookup_all(&self, prefix: &[u32], tokens: &[u32]) -> Vec<Option<Hint>> {
        let max = self.orders[0];
        let p = &prefix[prefix.len().saturating_sub(max)..];
        let mut ctx: Vec<u32> = p.to_vec();
        tokens.iter().map(|&x| {
            ctx.push(x);
            if ctx.len() > 2 * max { ctx.drain(..ctx.len() - max); }
            self.lookup(&ctx)
        }).collect()
    }

    /// Flat trust bucket of (order index, count, top count).
    pub fn bucket(&self, order: usize, count: u32, top_count: u32) -> usize {
        let c = self.cfg.count_edges.iter().take_while(|&&e| count >= e).count();
        let purity = top_count as f32 / count.max(1) as f32;
        let p = self.cfg.purity_edges.iter().take_while(|&&e| purity >= e).count();
        (order * self.cfg.n_count() + c) * self.cfg.n_purity() + p
    }
}

/// A frozen hint store built in one pass over a token array, 8 bytes per
/// distinct n-gram per order: what a corpus-sized table needs (the hash-map
/// [`HintTable`] costs ~50 bytes per n-gram and grows by observation).
///
/// Counts are exact (all `(n-gram, next)` pairs are sorted per order), then
/// each n-gram keeps one open-addressed 64-bit slot: a 40-bit fingerprint of
/// its key, the top continuation (16 bits, so vocabularies up to 65536),
/// and the count and purity buckets (4 bits each). A lookup can match a
/// different n-gram with the same fingerprint, probability ~probes / 2⁴⁰.
/// [`Hint::count`] and [`Hint::top_count`] are 0: only the bucket is kept.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompactHints {
    pub cfg: HintConfig,
    orders: Vec<usize>,
    tables: Vec<Vec<u64>>,
}

const FP_BITS: u32 = 40;

impl CompactHints {
    /// Build from `tokens` (one stream; n-grams may cross document
    /// separators, which are ordinary tokens here).
    pub fn build(cfg: HintConfig, tokens: &[u32]) -> Self {
        assert!(cfg.n_count() <= 16 && cfg.n_purity() <= 16, "buckets must fit 4 bits");
        assert!(tokens.iter().all(|&t| t < 1 << 16), "token ids must fit 16 bits");
        let shape = HintTable::new(cfg.clone());
        let orders = shape.orders.clone();
        let mut tables = Vec::with_capacity(orders.len());
        for (oi, &n) in orders.iter().enumerate() {
            if tokens.len() <= n { tables.push(vec![0; 1]); continue; }
            let mut pairs: Vec<u128> = (n..tokens.len()).map(|j| ((key(&tokens[j - n..j]) as u128) << 32) | tokens[j] as u128).collect();
            #[cfg(not(target_arch = "wasm32"))]
            { use rayon::slice::ParallelSliceMut; pairs.par_sort_unstable(); }
            #[cfg(target_arch = "wasm32")]
            pairs.sort_unstable();
            let distinct = 1 + pairs.windows(2).filter(|w| w[0] >> 32 != w[1] >> 32).count();
            let slots = ((distinct as f64 / 0.7) as usize).next_power_of_two().max(2);
            let mut t = vec![0u64; slots];
            let mut i = 0;
            while i < pairs.len() {
                let k = (pairs[i] >> 32) as u64;
                let (mut total, mut top, mut top_n) = (0u32, 0u32, 0u32);
                while i < pairs.len() && (pairs[i] >> 32) as u64 == k {
                    let tok = pairs[i] as u32;
                    let mut c = 0u32;
                    while i < pairs.len() && pairs[i] == ((k as u128) << 32 | tok as u128) { c += 1; i += 1; }
                    total = total.saturating_add(c);
                    if c > top_n { top = tok; top_n = c; }
                }
                if total < cfg.min_count { continue; }
                let b = shape.bucket(oi, total, top_n);
                let (cb, pb) = ((b / cfg.n_purity()) % cfg.n_count(), b % cfg.n_purity());
                let slot = Self::fp(k) << 24 | (top as u64) << 8 | (cb as u64) << 4 | pb as u64;
                let mut h = k as usize & (slots - 1);
                while t[h] != 0 { h = (h + 1) & (slots - 1); }
                t[h] = slot;
            }
            tables.push(t);
        }
        CompactHints { cfg, orders, tables }
    }

    fn fp(k: u64) -> u64 { ((k >> 24) & ((1 << FP_BITS) - 1)) | 1 }

    pub fn orders(&self) -> &[usize] { &self.orders }
    /// Bytes held by the slot tables.
    pub fn bytes(&self) -> usize { self.tables.iter().map(|t| t.len() * 8).sum() }

    /// The hint from order index `oi` alone.
    pub fn lookup_at(&self, context: &[u32], oi: usize) -> Option<Hint> {
        let n = self.orders[oi];
        if context.len() < n { return None; }
        let t = &self.tables[oi];
        let k = key(&context[context.len() - n..]);
        let f = Self::fp(k);
        let mut h = k as usize & (t.len() - 1);
        loop {
            let s = t[h];
            if s == 0 { return None; }
            if s >> 24 == f {
                let (cb, pb) = (((s >> 4) & 15) as usize, (s & 15) as usize);
                let bucket = (oi * self.cfg.n_count() + cb) * self.cfg.n_purity() + pb;
                return Some(Hint { token: ((s >> 8) & 0xFFFF) as u32, order: oi, count: 0, top_count: 0, bucket });
            }
            h = (h + 1) & (t.len() - 1);
        }
    }

    /// The longest order's hint.
    pub fn lookup(&self, context: &[u32]) -> Option<Hint> {
        (0..self.orders.len()).find_map(|oi| self.lookup_at(context, oi))
    }
}

/// The learned trust: per insertion site a scale `alpha`, per bucket a
/// scale `sigma` and a vector `beta`. Fields are the structure: a value
/// type `V` per tensor (`Tensor` eagerly, `Var` on a tape).
#[derive(Debug, Clone)]
pub struct HintTrustParams<V> {
    /// `[1 × n_sites]`.
    pub alpha: V,
    /// `[n_buckets × 1]`.
    pub sigma: V,
    /// `[n_buckets × d_model]`.
    pub beta: V,
}

impl<V> HintTrustParams<V> {
    pub fn map<W>(&self, mut f: impl FnMut(&V) -> W) -> HintTrustParams<W> {
        HintTrustParams { alpha: f(&self.alpha), sigma: f(&self.sigma), beta: f(&self.beta) }
    }
    pub fn zip_mut<W>(&mut self, other: &HintTrustParams<W>, mut f: impl FnMut(&mut V, &W)) {
        f(&mut self.alpha, &other.alpha); f(&mut self.sigma, &other.sigma); f(&mut self.beta, &other.beta);
    }
}

/// Trust parameters for `n_sites` insertion points.
#[derive(Debug, Clone)]
pub struct HintTrust {
    pub n_sites: usize,
    pub n_buckets: usize,
    pub d_model: usize,
    pub params: HintTrustParams<Tensor>,
}

impl HintTrust {
    /// `alpha` starts at `alpha0` per site, `sigma` at 1, `beta` small.
    pub fn new(cfg: &HintConfig, n_sites: usize, d_model: usize, alpha0: f32, seed: u64) -> Self {
        let nb = cfg.n_buckets();
        let mut rng = SimpleRng::new(seed);
        let s = 0.02;
        let beta: Vec<f32> = (0..nb * d_model).map(|_| rng.next_normal() * s).collect();
        HintTrust {
            n_sites, n_buckets: nb, d_model,
            params: HintTrustParams {
                alpha: Tensor::from_slice(&vec![alpha0; n_sites], 1, n_sites),
                sigma: Tensor::from_slice(&vec![1.0; nb], nb, 1),
                beta: Tensor::from_slice(&beta, nb, d_model),
            },
        }
    }

    pub fn lift<O: Ops>(&self, o: &mut O) -> HintTrustParams<O::Val> { self.params.map(|t| o.constant(t.clone())) }

    /// One-hot bucket selector `[N × n_buckets]` for `hints` (zero rows
    /// where there is none). Built on the host; a constant on the tape.
    pub fn selector(&self, hints: &[Option<Hint>]) -> Tensor {
        let mut d = vec![0.0; hints.len() * self.n_buckets];
        for (i, h) in hints.iter().enumerate() { if let Some(h) = h { d[i * self.n_buckets + h.bucket] = 1.0; } }
        Tensor::from_slice(&d, hints.len(), self.n_buckets)
    }

    /// The hint term before the site scale, `σ_b · e + β_b` per row,
    /// `[N × d_model]`. `sel` from [`Self::selector`]; `e [N × d_model]`
    /// the backbone's embedding rows of the hinted tokens (any rows where
    /// there is no hint: the selector zeroes them).
    pub fn base<O: Ops>(&self, o: &mut O, p: &HintTrustParams<O::Val>, sel: &O::Val, e: &O::Val) -> O::Val {
        let ones = o.constant(Tensor::from_slice(&vec![1.0; self.d_model], 1, self.d_model));
        let sig = o.matmul(sel, &p.sigma);
        let sig = o.matmul(&sig, &ones);
        let se = o.mul(&sig, e);
        let b = o.matmul(sel, &p.beta);
        o.add(&se, &b)
    }

    /// The term added at site `s`: `α_s · base`.
    pub fn at_site<O: Ops>(&self, o: &mut O, p: &HintTrustParams<O::Val>, base: &O::Val, s: usize) -> O::Val {
        assert!(s < self.n_sites, "site {s} of {}", self.n_sites);
        let (n, _) = o.shape(base);
        let a = o.slice_cols(&p.alpha, s, 1);
        let ones = o.constant(Tensor::from_slice(&vec![1.0; n], n, 1));
        let a = o.matmul(&ones, &a);
        let ones_d = o.constant(Tensor::from_slice(&vec![1.0; self.d_model], 1, self.d_model));
        let a = o.matmul(&a, &ones_d);
        o.mul(&a, base)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use modgrad_autograd::{Eager, Tape};

    fn table(orders: Vec<usize>) -> HintTable { HintTable::new(HintConfig::new(orders)) }

    #[test]
    fn counts_and_purity_are_exact_under_tracked() {
        let mut t = table(vec![2]);
        // "1 2" is followed by 3, 3, 4: count 3, top 3 with 2.
        t.observe(&[1, 2, 3, 1, 2, 3, 1, 2, 4]);
        let h = t.lookup(&[1, 2]).unwrap();
        assert_eq!((h.token, h.count, h.top_count), (3, 3, 2));
        assert!(t.lookup(&[9, 9]).is_none());
    }

    #[test]
    fn longest_order_wins() {
        let mut t = table(vec![1, 3]);
        // After "5": 6 twice, 7 once; after "4 4 5": 7.
        t.observe(&[1, 5, 6, 2, 5, 6, 4, 4, 5, 7]);
        assert_eq!(t.lookup(&[4, 4, 5]).unwrap().token, 7);
        assert_eq!(t.lookup(&[0, 0, 5]).unwrap().token, 6);
        assert_eq!(t.orders(), &[3, 1]);
        assert_eq!(t.lookup(&[4, 4, 5]).unwrap().order, 0);
    }

    #[test]
    fn pieces_equal_one_stream_and_breaks_cut_it() {
        let s: Vec<u32> = (0..200).map(|i| (i * 7 % 13) as u32).collect();
        let (mut a, mut b) = (table(vec![2, 4]), table(vec![2, 4]));
        a.observe(&s);
        for c in s.chunks(7) { b.observe(c); }
        for t in 0..s.len() { assert_eq!(a.lookup(&s[..=t]), b.lookup(&s[..=t])); }
        let mut c = table(vec![2]);
        c.observe(&[1, 2]);
        c.break_stream();
        c.observe(&[3]);
        assert!(c.lookup(&[1, 2]).is_none(), "an n-gram across a break was counted");
    }

    #[test]
    fn lookup_before_observe_is_causal() {
        // Hints for a sequence looked up before it is observed never see it.
        let mut t = table(vec![2]);
        t.observe(&[1, 2, 3]);
        let s = [1, 2, 9, 1, 2];
        let hs = t.lookup_all(&[], &s);
        assert_eq!(hs[1].unwrap().token, 3);
        assert_eq!(hs[4].unwrap().token, 3, "saw its own future");
        t.observe(&s);
        // "1 2" now followed by 3 and 9; the last "1 2" has no follower yet.
        assert_eq!(t.lookup(&[1, 2]).unwrap().count, 2);
    }

    #[test]
    fn buckets_cover_the_range() {
        let t = table(vec![2, 4, 8]);
        let c = &t.cfg;
        assert_eq!(c.n_buckets(), 3 * 7 * 6);
        assert_eq!(t.bucket(0, 1, 1), 5);
        assert_eq!(t.bucket(2, 1000, 1), 2 * 42 + 6 * 6);
        let all: std::collections::HashSet<usize> = (0..3).flat_map(|o| [1u32, 2, 4, 8, 16, 64, 1000].map(|n| (o, n)))
            .flat_map(|(o, n)| (1..=n).map(move |k| (o, n, k))).map(|(o, n, k)| t.bucket(o, n, k)).collect();
        assert!(all.iter().all(|&b| b < c.n_buckets()));
    }

    #[test]
    fn key_is_pinned() {
        assert_eq!(key(&[1, 2, 3]), key(&[1, 2, 3]));
        assert_ne!(key(&[1, 2]), key(&[2, 1]));
        assert_ne!(key(&[0]), key(&[0, 0]));
        assert_eq!(key(&[1, 2, 3]), PIN);
    }
    const PIN: u64 = 12729469812827960877;

    fn two_sites<O: Ops>(o: &mut O, tr: &HintTrust, p: &HintTrustParams<O::Val>, sel: &O::Val, e: &O::Val) -> O::Val {
        let b = tr.base(o, p, sel, e);
        let y0 = tr.at_site(o, p, &b, 0);
        let y1 = tr.at_site(o, p, &b, 1);
        let y1 = o.scalar_mul(&y1, 2.0);
        o.add(&y0, &y1)
    }

    #[test]
    fn trust_gradcheck() {
        let cfg = HintConfig::new(vec![2, 3]);
        let (d, n) = (4usize, 5usize);
        let tr = HintTrust::new(&cfg, 2, d, 0.5, 3);
        let hint = |token, bucket| Some(Hint { token, order: 0, count: 3, top_count: 2, bucket });
        let sel = tr.selector(&[hint(0, 7), None, hint(1, 80), hint(2, 7), None]);
        let e = Tensor::from_slice(&(0..n * d).map(|i| (i as f32 * 0.41).sin()).collect::<Vec<_>>(), n, d);
        let w: Vec<f32> = (0..n * d).map(|i| (i as f32 * 0.23).cos()).collect();
        let loss = |p: &HintTrustParams<Tensor>, e: &Tensor| -> f32 {
            let mut o = Eager;
            let y = two_sites(&mut o, &tr, p, &sel, e);
            y.data.iter().zip(&w).map(|(a, b)| a * b).sum()
        };
        let mut t = Tape::new();
        let p = tr.lift(&mut t);
        let s = t.constant(sel.clone());
        let ev = t.constant(e.clone());
        let y = two_sites(&mut t, &tr, &p, &s, &ev);
        let wv = t.constant(Tensor::from_slice(&w, n, d));
        let l = t.mul(y, wv);
        let l = t.sum(l);
        let g = t.backward(l);
        let eps = 1e-3;
        let mut base = tr.params.clone();
        let mut check = |name: &str, get: fn(&mut HintTrustParams<Tensor>) -> &mut Tensor, an: Vec<f32>| {
            for i in 0..an.len() {
                let x = get(&mut base).data[i];
                get(&mut base).data[i] = x + eps; let lp = loss(&base, &e);
                get(&mut base).data[i] = x - eps; let lm = loss(&base, &e);
                get(&mut base).data[i] = x;
                let fd = (lp - lm) / (2.0 * eps);
                assert!((fd - an[i]).abs() < 1e-2 * (1.0 + fd.abs()), "{name}[{i}]: fd {fd} vs {}", an[i]);
            }
        };
        check("alpha", |p| &mut p.alpha, g.get(p.alpha).data.clone());
        check("sigma", |p| &mut p.sigma, g.get(p.sigma).data.clone());
        check("beta", |p| &mut p.beta, g.get(p.beta).data.clone());
        // The embedding rows get gradient only where there is a hint.
        let ge = g.get(ev);
        assert!(ge.data[d..2 * d].iter().all(|&x| x == 0.0) && ge.data[..d].iter().any(|&x| x != 0.0));
    }

    #[test]
    fn compact_matches_the_map() {
        let s: Vec<u32> = (0..5000u32).map(|i| (i * i % 97 + i / 50) % 41).collect();
        let cfg = HintConfig::new(vec![2, 3, 5]);
        let mut m = HintTable::new(cfg.clone());
        m.observe(&s);
        let c = CompactHints::build(cfg, &s);
        let q: Vec<u32> = (0..3000u32).map(|i| (i * 7 % 41 + i % 3) % 41).collect();
        for t in 0..q.len() {
            let (a, b) = (m.lookup(&q[..=t]), c.lookup(&q[..=t]));
            assert_eq!(a.map(|h| (h.order, h.bucket)), b.map(|h| (h.order, h.bucket)), "at {t}");
            // Ties in the top continuation may break differently; counts never.
            if let (Some(a), Some(b)) = (a, b) { if a.top_count * 2 > a.count { assert_eq!(a.token, b.token); } }
        }
    }

    #[test]
    fn no_hint_rows_add_nothing() {
        let cfg = HintConfig::new(vec![2]);
        let tr = HintTrust::new(&cfg, 1, 3, 1.0, 1);
        let sel = tr.selector(&[None, None]);
        let mut o = Eager;
        let p = tr.lift(&mut o);
        let s = o.constant(sel);
        let e = o.constant(Tensor::from_slice(&[1.0; 6], 2, 3));
        let b = tr.base(&mut o, &p, &s, &e);
        let y = tr.at_site(&mut o, &p, &b, 0);
        assert!(y.data.iter().all(|&x| x == 0.0));
    }
}
