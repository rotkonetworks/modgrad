//! Tier-0 health of a recorded state (docs/design/obs-neurons.md §4a): a few
//! scalars per state that say whether a run is healthy, cheap enough to log
//! at every log step as ordinary metrics.
//!
//! A *state* is a named `[rows x width]` activation (a layer's units, a
//! projection, a prediction). One [`HealthAcc`] per state streams rows in one
//! pass; [`HealthAcc::finish`] gives a [`StateHealth`], and
//! [`StateHealth::metrics`] the flat map `neurons/<state>/<metric>`.
//!
//! Definitions (n = rows observed, x_j = coordinate j of a row):
//! - **sink_share / sink_coord**: share of total squared value
//!   `sum_rows sum_j x_j^2` carried by the single largest coordinate, and
//!   which one (0 when the state is all zero).
//! - **dead_frac**: share of coordinates whose `|x_j| < dead_eps` on at least
//!   `dead_share` (0.99) of the rows. `dead_eps` is absolute (default 1e-6:
//!   numerically zero, as a ReLU or a closed gate gives); scale it with the
//!   state if its activations are tiny by design.
//! - **sat_frac** (only when [`HealthConfig::saturation`] is set, for bounded
//!   states such as a tanh or a gate pre-activation): share of coordinates
//!   with `|x_j| >= saturation` on at least `dead_share` of the rows.
//! - **erank**: participation ratio of the covariance eigenvalues,
//!   `(sum l)^2 / sum l^2 = tr(C)^2 / ||C||_F^2` with
//!   `C = (1/n) sum (x - mean)(x - mean)^T` (population covariance; the ratio
//!   is scale-free). It is 1 for a state on one line and `r` for `r` equal,
//!   orthogonal directions; no eigendecomposition is needed. 0 when the
//!   state does not vary. **erank_frac** = erank / width.
//!   Memory: up to [`HealthConfig::exact_max_width`] (default 1024) the
//!   upper triangle of `sum x x^T` is kept exactly (`8 * w (w + 1) / 2` bytes,
//!   4 MiB at 1024). Wider states estimate `||C||_F^2` with `probes`
//!   Rademacher vectors g (`E ||C g||^2 = ||C||_F^2`, Hutchinson), keeping
//!   `sum x (x . g)` per probe: `12 * probes * w` bytes, relative standard
//!   deviation of the estimate at most `sqrt(2 / probes)`; `erank_exact`
//!   says which. Moments are taken about the first row (shifted data), so
//!   a large common offset does not cancel the covariance away.
//! - **rms**: `sqrt(mean over rows and coordinates of x^2)`.
//! - **std_pXX / mean_pXX**: quantiles over coordinates of the per-coordinate
//!   standard deviation and mean, nearest rank: the `q` quantile of `N`
//!   sorted values is the one at rank `max(1, ceil(q N))`.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HealthConfig {
    pub dead_eps: f32,
    /// Share of rows a coordinate must be near zero (or saturated) on.
    pub dead_share: f32,
    pub saturation: Option<f32>,
    pub exact_max_width: usize,
    pub probes: usize,
    pub seed: u64,
}

impl Default for HealthConfig {
    fn default() -> Self {
        Self { dead_eps: 1e-6, dead_share: 0.99, saturation: None, exact_max_width: 1024, probes: 128, seed: 0x0b5e_4e75 }
    }
}

/// Quantiles reported for the per-coordinate stats.
pub const QUANTILES: [(f64, &str); 3] = [(0.1, "p10"), (0.5, "p50"), (0.9, "p90")];

enum Cov {
    /// Upper triangle of `sum (x - s)(x - s)^T`, row-major.
    Exact(Vec<f64>),
    /// Rademacher signs `[probes x w]` and `sum (x - s) ((x - s) . g)`.
    Sketch { signs: Vec<f32>, acc: Vec<f64> },
}

/// One-pass accumulator for one state's health. Memory is
/// O(width) plus the covariance part (see the module docs); it does not
/// grow with the rows.
pub struct HealthAcc {
    name: String,
    width: usize,
    cfg: HealthConfig,
    n: u64,
    shift: Vec<f32>,
    sum: Vec<f64>,
    sumsq: Vec<f64>,
    energy: Vec<f64>,
    near0: Vec<u64>,
    sat: Vec<u64>,
    cov: Cov,
    scratch: Vec<f64>,
}

fn sign(seed: u64, i: u64) -> f32 {
    let mut z = seed.wrapping_add(i.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    if (z ^ (z >> 31)) & 1 == 0 { 1.0 } else { -1.0 }
}

impl HealthAcc {
    pub fn new(name: &str, width: usize, cfg: HealthConfig) -> Self {
        let cov = if width <= cfg.exact_max_width {
            Cov::Exact(vec![0.0; width * (width + 1) / 2])
        } else {
            let p = cfg.probes.max(1);
            Cov::Sketch { signs: (0..p * width).map(|i| sign(cfg.seed, i as u64)).collect(), acc: vec![0.0; p * width] }
        };
        Self {
            name: name.to_string(), width, cfg, n: 0, shift: Vec::new(),
            sum: vec![0.0; width], sumsq: vec![0.0; width], energy: vec![0.0; width],
            near0: vec![0; width], sat: vec![0; width], cov, scratch: vec![0.0; width],
        }
    }

    pub fn name(&self) -> &str { &self.name }
    pub fn width(&self) -> usize { self.width }
    pub fn rows(&self) -> u64 { self.n }

    /// Bytes held (independent of the rows seen).
    pub fn bytes(&self) -> usize {
        let w = self.width;
        w * (4 + 8 * 4 + 8 * 2) + match &self.cov { Cov::Exact(c) => c.len() * 8, Cov::Sketch { signs, acc } => signs.len() * 4 + acc.len() * 8 }
    }

    /// Observe one row (`width` values).
    pub fn observe_row(&mut self, x: &[f32]) {
        assert_eq!(x.len(), self.width, "health {}: row width", self.name);
        if self.shift.is_empty() { self.shift = x.to_vec(); }
        let w = self.width;
        for j in 0..w {
            let v = x[j];
            let a = v.abs();
            if a < self.cfg.dead_eps { self.near0[j] += 1; }
            if self.cfg.saturation.is_some_and(|s| a >= s) { self.sat[j] += 1; }
            self.energy[j] += (v as f64) * (v as f64);
            let c = v as f64 - self.shift[j] as f64;
            self.scratch[j] = c;
            self.sum[j] += c;
            self.sumsq[j] += c * c;
        }
        let c = &self.scratch;
        match &mut self.cov {
            Cov::Exact(m) => {
                let mut at = 0;
                for i in 0..w {
                    let ci = c[i];
                    let row = &mut m[at..at + (w - i)];
                    if ci != 0.0 { for (r, &cj) in row.iter_mut().zip(&c[i..]) { *r += ci * cj; } }
                    at += w - i;
                }
            }
            Cov::Sketch { signs, acc } => {
                for (g, a) in signs.chunks_exact(w).zip(acc.chunks_exact_mut(w)) {
                    let dot: f64 = g.iter().zip(c).map(|(&s, &v)| s as f64 * v).sum();
                    for (ai, &v) in a.iter_mut().zip(c) { *ai += v * dot; }
                }
            }
        }
        self.n += 1;
    }

    /// Observe `data.len() / width` rows, row-major.
    pub fn observe(&mut self, data: &[f32]) {
        assert!(self.width > 0 && data.len() % self.width == 0, "health {}: data is not [rows x {}]", self.name, self.width);
        for row in data.chunks_exact(self.width) { self.observe_row(row); }
    }

    /// Per-coordinate mean, mean square (raw, not shifted) and near-zero share.
    pub fn unit_stats(&self) -> Vec<(f32, f32, f32)> {
        let n = self.n.max(1) as f64;
        (0..self.width).map(|j| {
            let mean = self.sum[j] / n + self.shift.get(j).copied().unwrap_or(0.0) as f64;
            (mean as f32, (self.energy[j] / n) as f32, (self.near0[j] as f64 / n) as f32)
        }).collect()
    }

    /// Total squared value per coordinate (for the sink check).
    pub fn energy(&self) -> &[f64] { &self.energy }

    pub fn finish(&self) -> StateHealth {
        let (w, n) = (self.width, self.n);
        let nf = n.max(1) as f64;
        let total: f64 = self.energy.iter().sum();
        let (coord, max) = self.energy.iter().enumerate().fold((0usize, 0.0f64), |a, (j, &x)| if x > a.1 { (j, x) } else { a });
        let need = |count: u64| n > 0 && count as f64 >= self.cfg.dead_share as f64 * n as f64;
        let frac = |c: &[u64]| if w == 0 { 0.0 } else { c.iter().filter(|&&k| need(k)).count() as f32 / w as f32 };
        let mu: Vec<f64> = self.sum.iter().map(|s| s / nf).collect();
        let var: Vec<f64> = (0..w).map(|j| (self.sumsq[j] / nf - mu[j] * mu[j]).max(0.0)).collect();
        let trace: f64 = var.iter().sum();
        let (fro2, exact) = match &self.cov {
            Cov::Exact(m) => {
                let mut f = 0.0;
                let mut at = 0;
                for i in 0..w {
                    for j in i..w {
                        let c = m[at + j - i] / nf - mu[i] * mu[j];
                        f += if i == j { c * c } else { 2.0 * c * c };
                    }
                    at += w - i;
                }
                (f, true)
            }
            Cov::Sketch { signs, acc } => {
                let p = signs.len() / w.max(1);
                let mut f = 0.0;
                for (g, a) in signs.chunks_exact(w).zip(acc.chunks_exact(w)) {
                    let mg: f64 = g.iter().zip(&mu).map(|(&s, &m)| s as f64 * m).sum();
                    f += a.iter().zip(&mu).map(|(&ai, &m)| { let y = ai / nf - m * mg; y * y }).sum::<f64>();
                }
                (f / p.max(1) as f64, false)
            }
        };
        let erank = if trace > 0.0 && fro2 > 0.0 { (trace * trace / fro2) as f32 } else { 0.0 };
        let means: Vec<f64> = (0..w).map(|j| mu[j] + self.shift.get(j).copied().unwrap_or(0.0) as f64).collect();
        let stds: Vec<f64> = var.iter().map(|v| v.sqrt()).collect();
        StateHealth {
            name: self.name.clone(),
            width: w as u32,
            rows: n,
            sink_share: if total > 0.0 { (max / total) as f32 } else { 0.0 },
            sink_coord: coord as u32,
            dead_frac: frac(&self.near0),
            dead_eps: self.cfg.dead_eps,
            sat_frac: self.cfg.saturation.map(|_| frac(&self.sat)),
            erank,
            erank_exact: exact,
            rms: if w == 0 { 0.0 } else { (total / (nf * w as f64)).sqrt() as f32 },
            std_q: quantiles(&stds),
            mean_q: quantiles(&means),
        }
    }
}

/// Nearest-rank quantiles [`QUANTILES`] of `v` (0 for an empty slice).
pub fn quantiles(v: &[f64]) -> [f32; 3] {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    QUANTILES.map(|(q, _)| {
        if s.is_empty() { return 0.0; }
        let rank = ((q * s.len() as f64).ceil() as usize).max(1);
        s[rank.min(s.len()) - 1] as f32
    })
}

/// The health of one state (see the module docs for every field).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StateHealth {
    pub name: String,
    pub width: u32,
    pub rows: u64,
    pub sink_share: f32,
    pub sink_coord: u32,
    pub dead_frac: f32,
    pub dead_eps: f32,
    pub sat_frac: Option<f32>,
    pub erank: f32,
    pub erank_exact: bool,
    pub rms: f32,
    /// Per-coordinate std at [`QUANTILES`].
    pub std_q: [f32; 3],
    /// Per-coordinate mean at [`QUANTILES`].
    pub mean_q: [f32; 3],
}

impl StateHealth {
    /// Add `neurons/<state>/<metric>` scalars to `out`.
    pub fn metrics_into(&self, out: &mut BTreeMap<String, f64>) {
        let k = |m: &str| format!("neurons/{}/{m}", self.name);
        out.insert(k("sink_share"), self.sink_share as f64);
        out.insert(k("sink_coord"), self.sink_coord as f64);
        out.insert(k("dead_frac"), self.dead_frac as f64);
        if let Some(s) = self.sat_frac { out.insert(k("sat_frac"), s as f64); }
        out.insert(k("erank"), self.erank as f64);
        out.insert(k("erank_frac"), if self.width == 0 { 0.0 } else { self.erank as f64 / self.width as f64 });
        out.insert(k("rms"), self.rms as f64);
        for (i, (_, q)) in QUANTILES.iter().enumerate() {
            out.insert(k(&format!("std_{q}")), self.std_q[i] as f64);
            out.insert(k(&format!("mean_{q}")), self.mean_q[i] as f64);
        }
    }

    pub fn metrics(&self) -> BTreeMap<String, f64> {
        let mut m = BTreeMap::new();
        self.metrics_into(&mut m);
        m
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rnd(seed: u64, i: u64) -> f32 {
        let mut z = seed.wrapping_add(i.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }

    /// Brute-force covariance, then eigen-free PR, sink and dead fraction.
    fn brute(rows: &[Vec<f32>], eps: f32) -> (f64, f32, usize, f32) {
        let (n, w) = (rows.len() as f64, rows[0].len());
        let mu: Vec<f64> = (0..w).map(|j| rows.iter().map(|r| r[j] as f64).sum::<f64>() / n).collect();
        let mut c = vec![vec![0.0f64; w]; w];
        for r in rows { for i in 0..w { for j in 0..w { c[i][j] += (r[i] as f64 - mu[i]) * (r[j] as f64 - mu[j]) / n; } } }
        let tr: f64 = (0..w).map(|i| c[i][i]).sum();
        let f2: f64 = c.iter().flatten().map(|x| x * x).sum();
        let e: Vec<f64> = (0..w).map(|j| rows.iter().map(|r| (r[j] as f64).powi(2)).sum()).collect();
        let tot: f64 = e.iter().sum();
        let (coord, mx) = e.iter().enumerate().fold((0, 0.0), |a, (j, &x)| if x > a.1 { (j, x) } else { a });
        let dead = (0..w).filter(|&j| rows.iter().filter(|r| r[j].abs() < eps).count() as f64 >= 0.99 * n).count();
        (tr * tr / f2, (mx / tot) as f32, coord, dead as f32 / w as f32)
    }

    /// `n` rows of rank `r` in width `w`: equal-variance orthogonal
    /// directions (coordinate axes rotated by a fixed sign pattern) plus an offset.
    fn rank_rows(n: usize, w: usize, r: usize, seed: u64) -> Vec<Vec<f32>> {
        // r orthonormal directions: disjoint blocks of coordinates with +-1 signs.
        let block = w / r;
        (0..n).map(|i| {
            let mut x = vec![5.0f32; w];
            for d in 0..r {
                let a = rnd(seed, (i * r + d) as u64) * 3.0;
                for j in d * block..(d + 1) * block { x[j] += a * sign(seed ^ 9, j as u64) / (block as f32).sqrt(); }
            }
            x
        }).collect()
    }

    #[test]
    fn erank_counts_equal_orthogonal_directions() {
        // Exact PR of the *sample* covariance is close to r (equal population
        // variances; sample ones differ a little), and matches brute force.
        for r in [1usize, 3, 6] {
            let rows = rank_rows(4000, 24, r, r as u64);
            let mut acc = HealthAcc::new("s", 24, HealthConfig::default());
            for x in &rows { acc.observe_row(x); }
            let h = acc.finish();
            let (pr, ..) = brute(&rows, 1e-6);
            assert!(h.erank_exact);
            assert!((h.erank as f64 - pr).abs() < 1e-3 * pr, "r={r}: {} vs brute {pr}", h.erank);
            assert!((h.erank - r as f32).abs() < 0.1 * r as f32, "r={r}: {}", h.erank);
        }
    }

    #[test]
    fn sketch_erank_tracks_exact() {
        let rows = rank_rows(1500, 48, 4, 7);
        let exact = { let mut a = HealthAcc::new("s", 48, HealthConfig::default()); for x in &rows { a.observe_row(x); } a.finish() };
        let cfg = HealthConfig { exact_max_width: 8, probes: 256, ..HealthConfig::default() };
        let sk = { let mut a = HealthAcc::new("s", 48, cfg); for x in &rows { a.observe_row(x); } a.finish() };
        assert!(!sk.erank_exact);
        assert!((sk.erank - exact.erank).abs() < 0.2 * exact.erank, "sketch {} exact {}", sk.erank, exact.erank);
        // Everything but erank is computed the same way.
        assert_eq!((sk.sink_share, sk.dead_frac, sk.std_q, sk.mean_q), (exact.sink_share, exact.dead_frac, exact.std_q, exact.mean_q));
    }

    #[test]
    fn sink_and_dead_match_brute_force() {
        let (n, w) = (300usize, 10usize);
        let rows: Vec<Vec<f32>> = (0..n).map(|i| (0..w).map(|j| {
            let v = rnd(3, (i * w + j) as u64);
            match j {
                2 => 0.0,                                     // dead
                5 => if i < 2 { 1.0 } else { 0.0 },           // 298/300 = 99.3% zero: dead
                6 => if i < 4 { 1.0 } else { 0.0 },           // 296/300 = 98.7%: alive
                7 => v * 30.0,                                // sink
                _ => v,
            }
        }).collect()).collect();
        let mut acc = HealthAcc::new("st", w, HealthConfig::default());
        for x in &rows { acc.observe_row(x); }
        let h = acc.finish();
        let (pr, share, coord, dead) = brute(&rows, 1e-6);
        assert_eq!(h.sink_coord as usize, coord);
        assert_eq!(coord, 7);
        assert!((h.sink_share - share).abs() < 1e-6);
        assert_eq!(h.dead_frac, dead);
        assert_eq!(h.dead_frac, 0.2);
        assert!((h.erank as f64 - pr).abs() < 1e-3 * pr);
        assert!(h.sat_frac.is_none());
        let m = h.metrics();
        assert_eq!(m["neurons/st/sink_coord"], 7.0);
        assert_eq!(m["neurons/st/dead_frac"], 0.2f32 as f64);
        assert!(m.contains_key("neurons/st/std_p50") && m.contains_key("neurons/st/erank_frac") && !m.contains_key("neurons/st/sat_frac"));
    }

    #[test]
    fn saturation_and_quantiles() {
        let rows: Vec<Vec<f32>> = (0..200).map(|i| vec![5.0, -6.0, if i % 2 == 0 { 5.0 } else { 0.1 }, 0.0]).collect();
        let mut acc = HealthAcc::new("g", 4, HealthConfig { saturation: Some(4.0), ..HealthConfig::default() });
        for x in &rows { acc.observe_row(x); }
        let h = acc.finish();
        assert_eq!(h.sat_frac, Some(0.5));
        assert_eq!(h.dead_frac, 0.25);
        assert_eq!(h.erank, 1.0);
        // means 5, -6, 2.55, 0 -> sorted -6, 0, 2.55, 5; p10 rank 1, p50 rank 2, p90 rank 4.
        assert_eq!(h.mean_q, [-6.0, 0.0, 5.0]);
        assert_eq!(quantiles(&[]), [0.0; 3]);
        assert_eq!(quantiles(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]), [1.0, 5.0, 9.0]);
    }

    #[test]
    fn constant_and_empty_states_are_zero_not_nan() {
        let mut acc = HealthAcc::new("c", 3, HealthConfig::default());
        let h0 = acc.finish();
        assert_eq!((h0.erank, h0.sink_share, h0.dead_frac, h0.rms), (0.0, 0.0, 0.0, 0.0));
        for _ in 0..10 { acc.observe_row(&[1.0, 2.0, 3.0]); }
        let h = acc.finish();
        assert_eq!(h.erank, 0.0);
        assert!(h.metrics().values().all(|v| v.is_finite()));
    }

    #[test]
    fn memory_does_not_grow_with_rows() {
        let mut acc = HealthAcc::new("m", 16, HealthConfig::default());
        let b0 = acc.bytes();
        for i in 0..5000 { acc.observe_row(&(0..16).map(|j| rnd(1, i * 16 + j)).collect::<Vec<_>>()); }
        assert_eq!(acc.bytes(), b0);
        let wide = HealthAcc::new("w", 4096, HealthConfig::default());
        assert!(wide.bytes() <= 12 * 128 * 4096 + 4096 * 64, "{}", wide.bytes());
    }
}
