//! E25 (docs/design/e25-keys.md): candidate retrieval keys for the
//! episodic tier, over a growing set of stored texts. Task-neutral: the
//! keys see token ids and the frozen model's hidden states only.

use modgrad_lm_memory::FrozenLm;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Key { K0, K1, K2, K3, K4, K5, K6, K7 }

impl Key {
    /// E25's candidates (sentence-level keys and BM25).
    pub const ALL: [Key; 6] = [Key::K0, Key::K1, Key::K2, Key::K3, Key::K4, Key::K5];
    /// E28's token-level (late-interaction) keys.
    pub const TOKEN: [Key; 2] = [Key::K6, Key::K7];
    pub fn parse(s: &str) -> Option<Key> { Key::ALL.into_iter().chain(Key::TOKEN).find(|k| k.name().eq_ignore_ascii_case(s)) }
    pub fn name(self) -> &'static str { ["K0", "K1", "K2", "K3", "K4", "K5", "K6", "K7"][self as usize] }
    pub fn label(self) -> &'static str {
        match self {
            Key::K0 => "block-8 mean skip-1 centred (E24)",
            Key::K1 => "IDF-weighted block-8 mean, centred",
            Key::K2 => "block-8 max-pool, centred",
            Key::K3 => "BM25 over token ids",
            Key::K4 => "z(K0) + z(BM25)",
            Key::K5 => "K0 + block-28 last-token cosine",
            Key::K6 => "MaxSim: mean over query tokens of the best event-token cosine (centred block 8)",
            Key::K7 => "IDF-weighted MaxSim",
        }
    }
}

const L_MEAN: usize = 8;
const L_LAST: usize = 28;

/// One text's features.
#[derive(Clone)]
pub struct Feat { toks: Vec<u32>, rows: Vec<Vec<f32>>, last: Vec<f32> }

pub struct KeyIndex<'a> {
    lm: &'a FrozenLm,
    centre: Vec<f32>,
    /// Token sets of the calibration texts (IDF background).
    background: Vec<Vec<u32>>,
    docs: Vec<Feat>,
}

fn unit(v: &[f32]) -> Vec<f32> { let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12); v.iter().map(|x| x / n).collect() }
fn dot(a: &[f32], b: &[f32]) -> f32 { a.iter().zip(b).map(|(x, y)| x * y).sum() }
fn zs(v: &[f32]) -> Vec<f32> {
    let n = v.len().max(1) as f32;
    let m = v.iter().sum::<f32>() / n;
    let s = (v.iter().map(|x| (x - m).powi(2)).sum::<f32>() / n).sqrt().max(1e-6);
    v.iter().map(|x| (x - m) / s).collect()
}

impl<'a> KeyIndex<'a> {
    /// `background`: calibration texts (the centre and the IDF background).
    pub fn new(lm: &'a FrozenLm, background: &[&str]) -> Self {
        let d = lm.model.config.model_dim.get();
        let mut centre = vec![0.0f32; d];
        let mut n = 0usize;
        let mut bg = Vec::new();
        for t in background {
            let toks = lm.encode(t);
            for r in lm.token_hidden(&toks, L_MEAN).chunks(d).skip(1) { for (a, x) in centre.iter_mut().zip(r) { *a += x; } n += 1; }
            bg.push(toks);
        }
        centre.iter_mut().for_each(|x| *x /= n.max(1) as f32);
        KeyIndex { lm, centre, background: bg, docs: Vec::new() }
    }
    pub fn len(&self) -> usize { self.docs.len() }
    pub fn is_empty(&self) -> bool { self.docs.is_empty() }

    pub fn feat(&self, text: &str) -> Feat {
        let d = self.lm.model.config.model_dim.get();
        let toks = self.lm.encode(text);
        let rows: Vec<Vec<f32>> = self.lm.token_hidden(&toks, L_MEAN).chunks(d).skip(1).map(|r| r.iter().zip(&self.centre).map(|(x, c)| x - c).collect()).collect();
        let h28 = self.lm.token_hidden(&toks, L_LAST);
        let last = h28[h28.len() - d..].to_vec();
        Feat { toks, rows, last }
    }
    pub fn add(&mut self, text: &str) { let f = self.feat(text); self.docs.push(f); }

    /// Document frequency over the background plus the stored docs.
    fn idf(&self, t: u32) -> f32 {
        let n = (self.background.len() + self.docs.len()) as f32;
        let df = self.background.iter().filter(|b| b.contains(&t)).count() + self.docs.iter().filter(|d| d.toks.contains(&t)).count();
        (n / (1.0 + df as f32)).ln().max(0.0)
    }
    fn mean(rows: &[Vec<f32>], w: Option<&[f32]>) -> Vec<f32> {
        let d = rows.first().map_or(0, |r| r.len());
        let mut v = vec![0.0f32; d];
        for (i, r) in rows.iter().enumerate() { let wi = w.map_or(1.0, |w| w[i]); for (a, x) in v.iter_mut().zip(r) { *a += wi * x; } }
        v
    }
    fn k0(f: &Feat) -> Vec<f32> { unit(&Self::mean(&f.rows, None)) }
    fn k1(&self, f: &Feat) -> Vec<f32> { let w: Vec<f32> = f.toks[1..].iter().map(|&t| self.idf(t)).collect(); unit(&Self::mean(&f.rows, Some(&w))) }
    fn k2(f: &Feat) -> Vec<f32> {
        let d = f.rows.first().map_or(0, |r| r.len());
        unit(&(0..d).map(|j| f.rows.iter().map(|r| r[j]).fold(f32::MIN, f32::max)).collect::<Vec<f32>>())
    }
    /// Late interaction: per query token (after the first), the best cosine
    /// against any stored token; weighted mean over query tokens.
    fn maxsim(q: &Feat, d: &Feat, w: Option<&[f32]>) -> f32 {
        let dn: Vec<Vec<f32>> = d.rows.iter().map(|r| unit(r)).collect();
        let (mut s, mut z) = (0.0f32, 0.0f32);
        for (i, r) in q.rows.iter().enumerate() {
            let qr = unit(r);
            let best = dn.iter().map(|x| dot(&qr, x)).fold(f32::MIN, f32::max);
            let wi = w.map_or(1.0, |w| w[i]);
            s += wi * best;
            z += wi;
        }
        if z > 0.0 { s / z } else { 0.0 }
    }
    fn bm25(&self, q: &Feat) -> Vec<f32> {
        let avg = self.docs.iter().map(|d| d.toks.len()).sum::<usize>() as f32 / self.docs.len().max(1) as f32;
        let mut qt = q.toks.clone();
        qt.sort_unstable();
        qt.dedup();
        self.docs.iter().map(|d| qt.iter().map(|&t| {
            let tf = d.toks.iter().filter(|&&x| x == t).count() as f32;
            if tf == 0.0 { 0.0 } else { self.idf(t) * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * d.toks.len() as f32 / avg.max(1.0))) }
        }).sum()).collect()
    }

    /// Scores of every stored doc for a query under `key`.
    pub fn scores(&self, key: Key, query: &str) -> Vec<f32> {
        let q = self.feat(query);
        let cos = |f: &dyn Fn(&Feat) -> Vec<f32>| { let qv = f(&q); self.docs.iter().map(|d| dot(&qv, &f(d))).collect::<Vec<f32>>() };
        match key {
            Key::K0 => cos(&Self::k0),
            Key::K1 => cos(&|f| self.k1(f)),
            Key::K2 => cos(&Self::k2),
            Key::K3 => self.bm25(&q),
            Key::K4 => zs(&cos(&Self::k0)).iter().zip(zs(&self.bm25(&q))).map(|(a, b)| a + b).collect(),
            Key::K5 => { let ql = unit(&q.last); cos(&Self::k0).iter().zip(&self.docs).map(|(a, d)| a + dot(&ql, &unit(&d.last))).collect() }
            Key::K6 => self.docs.iter().map(|d| Self::maxsim(&q, d, None)).collect(),
            Key::K7 => { let w: Vec<f32> = q.toks[1..].iter().map(|&t| self.idf(t)).collect(); self.docs.iter().map(|d| Self::maxsim(&q, d, Some(&w))).collect() }
        }
    }
    /// A fixed vector whose cosine ranks stored texts exactly as `key` does,
    /// for keys that do not depend on the store's contents: K0 and K2 (the
    /// unit key), K5 (`[unit(K0) ; unit(block-28 last token)]`, whose cosine is
    /// half the K5 score). This is what an `EpisodeStore` `what` facet holds,
    /// read by `nearest_dense`. K1 / K3 / K4 / K6 / K7 use store statistics
    /// (IDF) or token sets and have no fixed vector.
    pub fn facet(&self, key: Key, text: &str) -> Vec<f32> {
        let f = self.feat(text);
        match key {
            Key::K0 => Self::k0(&f),
            Key::K2 => Self::k2(&f),
            Key::K5 => { let mut v = Self::k0(&f); v.extend(unit(&f.last)); v }
            k => panic!("KeyIndex::facet: {} has no fixed vector", k.name()),
        }
    }

    /// Index of the best stored doc, if any.
    pub fn nearest(&self, key: Key, query: &str) -> Option<usize> {
        if self.docs.is_empty() { return None; }
        let s = self.scores(key, query);
        (0..s.len()).max_by(|&a, &b| s[a].total_cmp(&s[b]))
    }
}
