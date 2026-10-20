//! Engram: conditional memory by hashed n-gram lookup (Cheng et al. 2026,
//! arXiv:2601.07372), a static parametric memory a backbone layer reads with
//! O(1) cost per token.
//!
//! Per position `t` of a token sequence (ids canonicalised by an optional
//! surjective map, e.g. case/NFKC folding):
//!
//! ```text
//! g_{t,n}   = (x'_{t−n+1}, …, x'_t)                 suffix n-gram, n ∈ orders
//! z_{t,n,k} = φ_{n,k}(g_{t,n}) mod M_{n,k}          K hash heads per order, prime M
//! e_t       = ‖_{n,k} E_{n,k}[z_{t,n,k}]            [d_mem], d_mem = |orders|·K·d_head
//! k_t = W_K e_t,  v_t = W_V e_t                     [d_model]
//! α_t = σ(RMSNorm(h_t) · RMSNorm(k_t) / √d_model)   context gate from the hidden state
//! ṽ_t = α_t · v_t
//! Y   = SiLU(CausalConv1D(RMSNorm(Ṽ))) + Ṽ          depthwise, kernel w, dilation δ
//! ```
//!
//! The caller adds `Y` to the hidden state (`H ← H + Y`). The convolution
//! starts at zero, so at init `Y = Ṽ`.
//!
//! **The tables never go on the tape.** Addresses depend only on token ids, so
//! [`Engram::addresses`] and [`Engram::gather`] run on the host before the
//! forward; only the gathered rows `[N, d_mem]` are lifted (one leaf), and
//! their gradient is scattered back by [`Engram::step_rows`] with a lazy
//! per-row Adam that touches only the rows read. Table size therefore costs
//! memory, never compute or gradient bandwidth — the property that lets the
//! tables grow (or live in host memory) independently of the backbone.
//!
//! The dense part ([`EngramParams`]) is generic over the value type, so the
//! same forward runs eagerly (`Tensor`) and on the tape (`Var`).
//!
//! Not here: the paper's multi-branch (mHC) fusion, which needs a
//! multi-stream backbone.

use modgrad_autograd::{Ops, Tensor};
use modgrad_compute::neuron::SimpleRng;
use serde::{Deserialize, Serialize};

/// Shape of an Engram module.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngramConfig {
    /// N-gram orders looked up (the paper's best: `[2, 3]`).
    pub orders: Vec<usize>,
    /// Hash heads per order (independent tables, fewer joint collisions).
    pub heads: usize,
    /// Rows per table before rounding up to a prime (each table gets its
    /// own prime, the next after the previous table's).
    pub table_rows: usize,
    /// Width of one table's row.
    pub d_head: usize,
    /// Backbone hidden width.
    pub d_model: usize,
    /// Causal convolution kernel width (the paper: 4).
    pub kernel: usize,
    /// Which address function the tables were trained under. Addresses
    /// must never change for a trained table, so the function is frozen
    /// per version (pinned by tests) and a config names its version.
    #[serde(default = "hash_v1")]
    pub hash_version: u32,
    /// Seed of the per-table hash seeds: addresses depend only on this,
    /// the version and the token ids.
    #[serde(default)]
    pub hash_seed: u64,
}

/// The current (and only) address function.
pub const HASH_VERSION: u32 = 1;
fn hash_v1() -> u32 { 1 }

impl EngramConfig {
    pub fn n_tables(&self) -> usize { self.orders.len() * self.heads }
    pub fn d_mem(&self) -> usize { self.n_tables() * self.d_head }
    /// Convolution dilation: the largest order (the paper's choice).
    pub fn dilation(&self) -> usize { self.orders.iter().copied().max().unwrap_or(1) }
}

/// The dense, always-active parameters. Fields are the structure: a value
/// type `V` per tensor (`Tensor` eagerly, `Var` on a tape).
#[derive(Debug, Clone)]
pub struct EngramParams<V> {
    /// Key and value projections from memory to the hidden width, `[d_model × d_mem]`.
    pub wk: V,
    pub wv: V,
    /// Depthwise causal kernel, row `j` taps `t − j·δ`, `[kernel × d_model]`.
    pub conv: V,
    /// RMSNorm gains `[1 × d_model]` for the hidden state, the key, and `Ṽ`.
    pub h_scale: V,
    pub k_scale: V,
    pub v_scale: V,
}

impl<V> EngramParams<V> {
    /// Apply `f` to every tensor, keeping the structure.
    pub fn map<W>(&self, mut f: impl FnMut(&V) -> W) -> EngramParams<W> {
        EngramParams { wk: f(&self.wk), wv: f(&self.wv), conv: f(&self.conv), h_scale: f(&self.h_scale), k_scale: f(&self.k_scale), v_scale: f(&self.v_scale) }
    }
    /// Visit every tensor mutably alongside the matching one of `other`.
    pub fn zip_mut<W>(&mut self, other: &EngramParams<W>, mut f: impl FnMut(&mut V, &W)) {
        f(&mut self.wk, &other.wk); f(&mut self.wv, &other.wv); f(&mut self.conv, &other.conv);
        f(&mut self.h_scale, &other.h_scale); f(&mut self.k_scale, &other.k_scale); f(&mut self.v_scale, &other.v_scale);
    }
}

/// A forward's outputs.
pub struct EngramOut<V> {
    /// What the caller adds to the hidden state, `[N × d_model]`.
    pub y: V,
    /// The context gate α, `[N × 1]`.
    pub gate: V,
}

/// Lazy Adam over table rows: moments live per row and only rows that were
/// read in a step are updated (bias correction by the global step count).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RowAdam {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    m: Vec<f32>,
    v: Vec<f32>,
    step: u32,
}

impl RowAdam {
    pub fn new(n_params: usize, lr: f32) -> Self {
        RowAdam { lr, beta1: 0.9, beta2: 0.999, eps: 1e-8, m: vec![0.0; n_params], v: vec![0.0; n_params], step: 0 }
    }
}

/// Engram: hashed tables plus the dense fusion.
#[derive(Debug, Clone)]
pub struct Engram {
    pub cfg: EngramConfig,
    /// Prime row count of each table.
    pub rows: Vec<usize>,
    /// All tables, flat: table `j` starts at `offset[j]`, rows of `d_head`.
    pub tables: Vec<f32>,
    offset: Vec<usize>,
    /// Hash seed per table.
    seeds: Vec<u64>,
    pub dense: EngramParams<Tensor>,
}

/// Stands for "before the sequence start" inside an n-gram.
const PAD: u64 = u32::MAX as u64 + 1;

fn is_prime(n: usize) -> bool {
    if n < 2 { return false; }
    let mut i = 2;
    while i * i <= n { if n % i == 0 { return false; } i += 1; }
    true
}

fn next_prime(mut n: usize) -> usize { while !is_prime(n) { n += 1; } n }

/// Multiplicative-XOR hash of an n-gram under `seed` (address function
/// v1; frozen: a change re-addresses every trained table, so it fails the
/// pinned-address test and needs a new [`HASH_VERSION`]).
fn hash(seed: u64, gram: impl Iterator<Item = u64>) -> u64 {
    const MUL: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut h = seed;
    for x in gram { h = (h ^ x).wrapping_mul(MUL); h ^= h >> 31; }
    h ^ (h >> 29)
}

impl Engram {
    pub fn new(cfg: EngramConfig, seed: u64) -> Self {
        assert!(!cfg.orders.is_empty() && cfg.orders.iter().all(|&n| n >= 1), "orders must be ≥ 1");
        assert_eq!(cfg.hash_version, HASH_VERSION, "tables addressed by hash v{} cannot be read by v{HASH_VERSION}", cfg.hash_version);
        assert!(cfg.heads >= 1 && cfg.d_head >= 1 && cfg.d_model >= 1 && cfg.kernel >= 1 && cfg.table_rows >= 2);
        let mut rng = SimpleRng::new(seed);
        let (mut rows, mut offset, mut seeds) = (Vec::new(), Vec::new(), Vec::new());
        let mut p = cfg.table_rows - 1;
        let mut total = 0;
        for j in 0..cfg.n_tables() {
            p = next_prime(p + 1);
            rows.push(p);
            offset.push(total);
            total += p * cfg.d_head;
            seeds.push(hash(cfg.hash_seed, std::iter::once(j as u64)));
        }
        let s = 1.0 / (cfg.d_head as f32).sqrt();
        let tables = (0..total).map(|_| rng.next_normal() * s).collect();
        let (dm, dmem) = (cfg.d_model, cfg.d_mem());
        let w = 1.0 / (dmem as f32).sqrt();
        let mut normal = |n: usize| -> Vec<f32> { (0..n).map(|_| rng.next_normal() * w).collect() };
        let dense = EngramParams {
            wk: Tensor::from_slice(&normal(dm * dmem), dm, dmem),
            wv: Tensor::from_slice(&normal(dm * dmem), dm, dmem),
            conv: Tensor::zeros(cfg.kernel, dm),
            h_scale: Tensor::from_slice(&vec![1.0; dm], 1, dm),
            k_scale: Tensor::from_slice(&vec![1.0; dm], 1, dm),
            v_scale: Tensor::from_slice(&vec![1.0; dm], 1, dm),
        };
        Engram { cfg, rows, tables, offset, seeds, dense }
    }

    /// Table rows read by each position: `[tokens.len() × n_tables]`, as
    /// indices into the flat [`Self::tables`] in units of rows (`row ·
    /// d_head` is the element offset). `canon` maps raw ids to canonical
    /// ones (ids past its end map to themselves). Positions before an
    /// n-gram is complete hash the missing tokens as a pad symbol, so every
    /// position reads every table. Sequences are independent: call once per
    /// sequence.
    pub fn addresses(&self, tokens: &[u32], canon: Option<&[u32]>) -> Vec<usize> {
        let c = |x: u32| -> u64 { canon.and_then(|m| m.get(x as usize)).copied().unwrap_or(x) as u64 };
        let ids: Vec<u64> = tokens.iter().map(|&x| c(x)).collect();
        let mut out = Vec::with_capacity(tokens.len() * self.cfg.n_tables());
        for t in 0..ids.len() {
            let mut j = 0;
            for &n in &self.cfg.orders {
                for _ in 0..self.cfg.heads {
                    let gram = (0..n).map(|i| if t + i + 1 >= n { ids[t + i + 1 - n] } else { PAD });
                    let z = (hash(self.seeds[j], gram) % self.rows[j] as u64) as usize;
                    out.push(self.offset[j] / self.cfg.d_head + z);
                    j += 1;
                }
            }
        }
        out
    }

    /// The memory vectors `e_t` for addresses from [`Self::addresses`]
    /// (any number of sequences concatenated): `[N × d_mem]`.
    pub fn gather(&self, addr: &[usize]) -> Tensor {
        let (nt, dh) = (self.cfg.n_tables(), self.cfg.d_head);
        assert_eq!(addr.len() % nt, 0, "addresses come in groups of n_tables");
        let mut data = Vec::with_capacity(addr.len() * dh);
        for &r in addr { data.extend_from_slice(&self.tables[r * dh..(r + 1) * dh]); }
        Tensor::from_slice(&data, addr.len() / nt, nt * dh)
    }

    /// The fusion. `e [N × d_mem]` (gathered rows), `h [N × d_model]` (the
    /// backbone's hidden state at the insertion layer); `N` is a stack of
    /// sequences of `seq_len` rows each, and the convolution never reaches
    /// across a sequence boundary.
    pub fn forward<O: Ops>(&self, o: &mut O, p: &EngramParams<O::Val>, e: &O::Val, h: &O::Val, seq_len: usize) -> EngramOut<O::Val> {
        let dm = self.cfg.d_model;
        let (n, _) = o.shape(h);
        assert!(seq_len >= 1 && n % seq_len == 0, "rows {n} are not whole sequences of {seq_len}");
        let k = o.linear(e, &p.wk, None);
        let v = o.linear(e, &p.wv, None);
        let hn = o.rms_norm(h, &p.h_scale, 1e-6);
        let kn = o.rms_norm(&k, &p.k_scale, 1e-6);
        let hk = o.mul(&hn, &kn);
        let ones_in = o.constant(Tensor::from_slice(&vec![1.0; dm], 1, dm));
        let dot = o.linear(&hk, &ones_in, None);
        let dot = o.scalar_mul(&dot, 1.0 / (dm as f32).sqrt());
        let gate = o.sigmoid(&dot);
        let ones_out = o.constant(Tensor::from_slice(&vec![1.0; dm], dm, 1));
        let gb = o.linear(&gate, &ones_out, None);
        let vt = o.mul(&gb, &v);
        let r = o.rms_norm(&vt, &p.v_scale, 1e-6);
        let mut c: Option<O::Val> = None;
        for j in 0..self.cfg.kernel {
            let s = j * self.cfg.dilation();
            let shifted = if s == 0 { r.clone() } else {
                let mut parts = Vec::new();
                for b in 0..n / seq_len {
                    let keep = seq_len.saturating_sub(s);
                    parts.push(o.constant(Tensor::zeros(seq_len - keep, dm)));
                    if keep > 0 { parts.push(o.slice_rows(&r, b * seq_len, keep)); }
                }
                o.vcat(&parts)
            };
            let w = o.slice_rows(&p.conv, j, 1);
            let term = o.mul_row(&shifted, &w);
            c = Some(match c { None => term, Some(acc) => o.add(&acc, &term) });
        }
        let c = c.unwrap();
        let sc = o.sigmoid(&c);
        let silu = o.mul(&c, &sc);
        let y = o.add(&silu, &vt);
        EngramOut { y, gate }
    }

    /// Lift the dense parameters as values of `o` (leaves on a tape).
    pub fn lift<O: Ops>(&self, o: &mut O) -> EngramParams<O::Val> {
        self.dense.map(|t| o.constant(t.clone()))
    }

    /// Scatter a gradient of the gathered rows (`grad_e [N × d_mem]`, from
    /// the leaf lifted from [`Self::gather`]`(addr)`) back to the tables and
    /// take one lazy Adam step on exactly those rows. Rows read more than
    /// once get their gradients summed first. No weight decay.
    pub fn step_rows(&mut self, addr: &[usize], grad_e: &Tensor, opt: &mut RowAdam) {
        let dh = self.cfg.d_head;
        assert_eq!(grad_e.data.len(), addr.len() * dh, "gradient is for other addresses");
        assert_eq!(opt.m.len(), self.tables.len(), "optimizer is for another table");
        let mut acc: std::collections::HashMap<usize, Vec<f32>> = std::collections::HashMap::new();
        for (i, &r) in addr.iter().enumerate() {
            let g = &grad_e.data[i * dh..(i + 1) * dh];
            let a = acc.entry(r).or_insert_with(|| vec![0.0; dh]);
            for (x, y) in a.iter_mut().zip(g) { *x += y; }
        }
        opt.step += 1;
        let bc1 = 1.0 - opt.beta1.powi(opt.step as i32);
        let bc2 = 1.0 - opt.beta2.powi(opt.step as i32);
        for (r, g) in acc {
            for (i, gi) in g.into_iter().enumerate() {
                let k = r * dh + i;
                opt.m[k] = opt.beta1 * opt.m[k] + (1.0 - opt.beta1) * gi;
                opt.v[k] = opt.beta2 * opt.v[k] + (1.0 - opt.beta2) * gi * gi;
                self.tables[k] -= opt.lr * (opt.m[k] / bc1) / ((opt.v[k] / bc2).sqrt() + opt.eps);
            }
        }
    }

    /// Parameters in the tables and in the dense part.
    pub fn n_params(&self) -> (usize, usize) {
        let d = &self.dense;
        (self.tables.len(), [&d.wk, &d.wv, &d.conv, &d.h_scale, &d.k_scale, &d.v_scale].iter().map(|t| t.data.len()).sum())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use modgrad_autograd::{Eager, Tape};

    fn cfg() -> EngramConfig {
        EngramConfig { orders: vec![2, 3], heads: 2, table_rows: 97, d_head: 3, d_model: 5, kernel: 3, hash_version: HASH_VERSION, hash_seed: 0 }
    }

    const PIN_RAW: [u64; 3] = [7204111610020089664, 14970076884242802768, 6320623120569143778];
    const PIN_ADDR: [usize; 20] = [75, 126, 212, 322, 94, 178, 267, 304, 91, 195, 291, 399, 3, 151, 245, 309, 10, 110, 291, 344];

    fn noise(n: usize, seed: usize) -> Vec<f32> {
        (0..n).map(|i| ((i * 31 + seed * 7) as f32 * 0.37).sin()).collect()
    }

    #[test]
    fn addresses_are_deterministic_and_heads_differ() {
        let g = Engram::new(cfg(), 1);
        let toks = [5u32, 9, 2, 5, 9, 2, 7];
        let a = g.addresses(&toks, None);
        assert_eq!(a, g.addresses(&toks, None));
        assert_eq!(a.len(), toks.len() * 4);
        // Per position: [order 2 head 0, head 1, order 3 head 0, head 1].
        // Positions 1 and 4 both end in the bigram "5 9" (their trigrams
        // differ: pad vs 2); positions 2 and 5 share "9 2" and "5 9 2".
        assert_eq!(a[4..6], a[16..18]);
        assert_ne!(a[6..8], a[18..20]);
        assert_eq!(a[8..12], a[20..24]);
        // Two heads of one order read different tables (and so different rows).
        assert_ne!(a[4], a[5]);
        // A canonical map that folds 9 into 3 makes "5 3" read as "5 9".
        let mut canon: Vec<u32> = (0..10).collect();
        canon[3] = 9;
        assert_eq!(g.addresses(&[5, 3], Some(&canon)), g.addresses(&[5, 9], None));
        // Rows land in their own table.
        let nt = g.cfg.n_tables();
        for (i, &r) in a.iter().enumerate() {
            let j = i % nt;
            let start = g.offset[j] / g.cfg.d_head;
            assert!(r >= start && r < start + g.rows[j]);
        }
    }

    /// Address function v1, pinned: these numbers must never change.
    #[test]
    fn addresses_are_pinned() {
        let raw = [hash(0, [1u64, 2].into_iter()), hash(7, [42u64].into_iter()), hash(0, [PAD, 5, 9].into_iter())];
        let g = Engram::new(cfg(), 1);
        let a = g.addresses(&[3, 1, 4, 1, 5], None);
        assert_eq!(raw, PIN_RAW);
        assert_eq!(g.rows, [97, 101, 103, 107]);
        assert_eq!(a, PIN_ADDR);
    }

    /// Distinct n-grams spread evenly: bucket counts of 50 000 bigrams over
    /// a prime table pass a χ² test (1008 degrees of freedom: mean 1008,
    /// sd ≈ 45; the bound is ≈ 4 sd).
    #[test]
    fn addresses_are_uniform() {
        let m = 1009u64;
        let mut counts = vec![0usize; m as usize];
        for a in 0..250u64 { for b in 0..200u64 { counts[(hash(3, [a, b].into_iter()) % m) as usize] += 1; } }
        let e = 50_000.0 / m as f64;
        let chi2: f64 = counts.iter().map(|&c| (c as f64 - e).powi(2) / e).sum();
        assert!(chi2 < 1190.0 && chi2 > 830.0, "χ² {chi2}");
    }

    #[test]
    fn zero_conv_is_the_gated_value() {
        let g = Engram::new(cfg(), 2);
        let toks = [1u32, 2, 3, 4];
        let e = g.gather(&g.addresses(&toks, None));
        let h = Tensor::from_slice(&noise(4 * 5, 1), 4, 5);
        let mut o = Eager;
        let p = g.lift(&mut o);
        let out = g.forward(&mut o, &p, &e, &h, 4);
        let v = o.linear(&e, &p.wv, None);
        for t in 0..4 { for i in 0..5 {
            let want = out.gate.data[t] * v.data[t * 5 + i];
            assert!((out.y.data[t * 5 + i] - want).abs() < 1e-6);
        } }
    }

    /// FD through every dense tensor, the gathered rows and the hidden
    /// state, with a non-zero convolution and two stacked sequences.
    #[test]
    fn gradients_match_finite_differences() {
        let mut g = Engram::new(cfg(), 3);
        g.dense.conv = Tensor::from_slice(&noise(3 * 5, 9).iter().map(|x| 0.5 * x).collect::<Vec<_>>(), 3, 5);
        g.dense.v_scale = Tensor::from_slice(&noise(5, 4).iter().map(|x| 1.0 + 0.3 * x).collect::<Vec<_>>(), 1, 5);
        let (seq, b) = (7, 2);
        let mut addr = g.addresses(&[3, 1, 4, 1, 5, 9, 2], None);
        addr.extend(g.addresses(&[6, 5, 3, 5, 8, 9, 7], None));
        let e0 = g.gather(&addr);
        let h0 = Tensor::from_slice(&noise(seq * b * 5, 2), seq * b, 5);
        let w = Tensor::from_slice(&noise(seq * b * 5, 5), seq * b, 5);
        let loss = |g: &Engram, e: &Tensor, h: &Tensor| -> f32 {
            let mut o = Eager;
            let p = g.lift(&mut o);
            let y = g.forward(&mut o, &p, e, h, seq).y;
            y.data.iter().zip(&w.data).map(|(a, b)| a * b).sum()
        };
        let mut t = Tape::new();
        let p = g.lift(&mut t);
        let ev = t.constant(e0.clone());
        let hv = t.constant(h0.clone());
        let y = g.forward(&mut t, &p, &ev, &hv, seq).y;
        let wv = t.constant(w.clone());
        let l = t.mul(y, wv);
        let l = t.sum(l);
        let grads = t.backward(l);
        let mut worst = 0.0f32;
        let mut check = |name: &str, analytic: &[f32], mut perturb: Box<dyn FnMut(usize, f32) -> f32 + '_>| {
            for i in (0..analytic.len()).step_by((analytic.len() / 12).max(1)) {
                let eps = 1e-3;
                let fd = (perturb(i, eps) - perturb(i, -eps)) / (2.0 * eps);
                let err = (fd - analytic[i]).abs() / fd.abs().max(analytic[i].abs()).max(2e-2);
                if err > 5e-2 { eprintln!("FD MISMATCH {name}[{i}]: analytic {} fd {fd}", analytic[i]); }
                worst = worst.max(err);
            }
        };
        let names = ["wk", "wv", "conv", "h_scale", "k_scale", "v_scale"];
        let leaves = [p.wk, p.wv, p.conv, p.h_scale, p.k_scale, p.v_scale];
        for (name, leaf) in names.iter().zip(leaves) {
            let an = grads.get(leaf).data.clone();
            check(name, &an, Box::new(|i, d| {
                let mut g2 = g.clone();
                let mut k = 0;
                g2.dense.zip_mut(&g.dense, |dst, _| { if k == names.iter().position(|n| n == name).unwrap() { dst.data[i] += d; } k += 1; });
                loss(&g2, &e0, &h0)
            }));
        }
        let an = grads.get(ev).data.clone();
        check("e", &an, Box::new(|i, d| { let mut e = e0.clone(); e.data[i] += d; loss(&g, &e, &h0) }));
        let an = grads.get(hv).data.clone();
        check("h", &an, Box::new(|i, d| { let mut h = h0.clone(); h.data[i] += d; loss(&g, &e0, &h) }));
        assert!(worst < 5e-2, "worst relative FD error {worst}");
    }

    #[test]
    fn row_step_touches_only_rows_read() {
        let mut g = Engram::new(cfg(), 4);
        let before = g.tables.clone();
        let addr = g.addresses(&[2, 7, 2, 7], None);
        let grad = Tensor::from_slice(&vec![1.0; addr.len() * g.cfg.d_head], 4, g.cfg.d_mem());
        let mut opt = RowAdam::new(g.tables.len(), 0.1);
        g.step_rows(&addr, &grad, &mut opt);
        let dh = g.cfg.d_head;
        for r in 0..g.tables.len() / dh {
            let changed = (0..dh).any(|i| g.tables[r * dh + i].to_bits() != before[r * dh + i].to_bits());
            assert_eq!(changed, addr.contains(&r), "row {r}");
        }
    }

    /// The memory learns what follows each bigram: targets are a fixed
    /// function of the last two tokens, the hidden state is noise, and
    /// training the tables and the dense part drives the error down.
    #[test]
    fn learns_a_bigram_lookup() {
        let c = EngramConfig { orders: vec![2], heads: 2, table_rows: 211, d_head: 4, d_model: 6, kernel: 2, hash_version: HASH_VERSION, hash_seed: 0 };
        let mut g = Engram::new(c, 5);
        let mut rng = SimpleRng::new(6);
        let toks: Vec<u32> = (0..48).map(|_| rng.below(6) as u32).collect();
        let n = toks.len();
        let target: Vec<f32> = (0..n).flat_map(|t| {
            let (prev, cur) = (if t > 0 { toks[t - 1] } else { 6 }, toks[t]);
            (0..6).map(move |i| (((prev * 7 + cur * 3 + i as u32) % 5) as f32 - 2.0) * 0.5)
        }).collect();
        let h = Tensor::from_slice(&noise(n * 6, 3), n, 6);
        let addr = g.addresses(&toks, None);
        let mut row_opt = RowAdam::new(g.tables.len(), 0.05);
        let mut dense_m = g.dense.map(|t| vec![0.0f32; t.data.len()]);
        let mut first = None;
        let mut last = 0.0;
        for _ in 0..300 {
            let mut t = Tape::new();
            let p = g.lift(&mut t);
            let ev = t.constant(g.gather(&addr));
            let hv = t.constant(h.clone());
            let y = g.forward(&mut t, &p, &ev, &hv, n).y;
            let tv = t.constant(Tensor::from_slice(&target, n, 6));
            let d = t.sub(y, tv);
            let d2 = t.mul(d, d);
            let l = t.sum(d2);
            let lv = t.vals[l.0].data[0] / n as f32;
            first.get_or_insert(lv);
            last = lv;
            let grads = t.backward(l);
            g.step_rows(&addr, grads.get(ev), &mut row_opt);
            // Plain momentum SGD on the dense part.
            let gd = p.map(|v| grads.get(*v).data.clone());
            dense_m.zip_mut(&gd, |m, gr| for (a, b) in m.iter_mut().zip(gr) { *a = 0.9 * *a + b; });
            g.dense.zip_mut(&dense_m, |w, m| for (a, b) in w.data.iter_mut().zip(m) { *a -= 0.002 * b; });
        }
        let first = first.unwrap();
        assert!(last < 0.25 * first, "loss {first} → {last}");
    }
}
