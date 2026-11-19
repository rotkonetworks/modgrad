//! Item-paired comparison of a candidate against its parent.
//!
//! For tasks whose evaluator scores many items per seed. This is an
//! exploratory screen, never a verdict: the verdict stays the seed-paired
//! rule in [`crate::rule`]. Differences are `candidate - parent`; positive
//! means the candidate scored higher (swap the columns for lower-is-better).

use std::collections::HashSet;
use std::fmt;

/// One scored item.
#[derive(Clone, Debug, PartialEq)]
pub struct Item {
    pub id: String,
    pub parent: f64,
    pub candidate: f64,
}

/// A benchmark: items paired by id.
#[derive(Clone, Debug, PartialEq)]
pub struct Group {
    pub name: String,
    pub items: Vec<Item>,
}

impl Group {
    /// Pair two `(id, score)` lists by id. The id sets must be equal and
    /// without duplicates; items come out in the parent's order.
    pub fn pair_by_id(
        name: &str,
        parent: &[(String, f64)],
        candidate: &[(String, f64)],
    ) -> Result<Group, CompareError> {
        if parent.len() != candidate.len() {
            return Err(CompareError(format!("group {name}: parent and candidate item counts differ")));
        }
        let cand: std::collections::HashMap<&str, f64> =
            candidate.iter().map(|(i, s)| (i.as_str(), *s)).collect();
        if cand.len() != candidate.len() {
            return Err(CompareError(format!("group {name}: duplicate candidate ids")));
        }
        let mut items = Vec::with_capacity(parent.len());
        for (id, p) in parent {
            let c = cand.get(id.as_str()).ok_or_else(|| CompareError(format!("group {name}: id {id} missing in candidate")))?;
            items.push(Item { id: id.clone(), parent: *p, candidate: *c });
        }
        Ok(Group { name: name.to_string(), items })
    }
}

/// Invalid input to [`compare`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompareError(pub String);
impl fmt::Display for CompareError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "compare: {}", self.0)
    }
}
impl std::error::Error for CompareError {}

/// Result of [`compare`]. Every presentation must label `separable` as an
/// exploratory screen.
#[derive(Clone, Debug, PartialEq)]
pub struct Comparison {
    /// Equal-weight mean over groups of each group's mean difference.
    pub mean: f64,
    /// 95% percentile bootstrap interval of `mean`.
    pub ci_low: f64,
    pub ci_high: f64,
    /// Two-sided exact sign test over all items pooled, ties dropped.
    pub sign_p: f64,
    pub wins: usize,
    pub losses: usize,
    pub ties: usize,
    pub group_means: Vec<f64>,
    /// Exploratory screen: interval excludes 0, `sign_p < 0.05`, and the
    /// sign counts point the same way as `mean`. Not a verdict.
    pub separable: bool,
}

/// SplitMix64 stream.
#[derive(Clone, Debug)]
pub struct SplitMix64(pub u64);
impl SplitMix64 {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in `0..n` (multiply-high; bias below 2^-32 for n < 2^32).
    pub fn below(&mut self, n: usize) -> usize {
        ((self.next_u64() as u128 * n as u128) >> 64) as usize
    }
}

/// Two-sided exact binomial sign test p-value for `wins` and `losses`
/// (ties already dropped): `min(1, 2 * P(X <= min(wins, losses)))`,
/// `X ~ Binomial(n, 1/2)`. Exact integer arithmetic up to n = 120, log
/// space above.
pub fn sign_test_p(wins: usize, losses: usize) -> f64 {
    let n = wins + losses;
    if n == 0 {
        return 1.0;
    }
    let m = wins.min(losses);
    let p = if n <= 120 {
        let mut c: u128 = 1; // C(n, 0)
        let mut sum: u128 = 0;
        for k in 0..=m {
            sum += c;
            c = c * (n - k) as u128 / (k + 1) as u128;
        }
        sum as f64 / 2f64.powi(n as i32)
    } else {
        let mut lf = vec![0.0f64; n + 1];
        for i in 1..=n {
            lf[i] = lf[i - 1] + (i as f64).ln();
        }
        let ln2n = n as f64 * std::f64::consts::LN_2;
        (0..=m).map(|k| (lf[n] - lf[k] - lf[n - k] - ln2n).exp()).sum::<f64>()
    };
    (2.0 * p).min(1.0)
}

/// Compare a candidate with its parent over `groups`; see the module docs.
/// `resamples >= 1`; the bootstrap stream is `SplitMix64(seed)`, drawing
/// for each resample, each group in order, one index per item.
pub fn compare(groups: &[Group], resamples: usize, seed: u64) -> Result<Comparison, CompareError> {
    if groups.is_empty() {
        return Err(CompareError("no groups".into()));
    }
    if resamples == 0 {
        return Err(CompareError("resamples must be at least 1".into()));
    }
    let mut diffs: Vec<Vec<f64>> = Vec::with_capacity(groups.len());
    for g in groups {
        if g.items.is_empty() {
            return Err(CompareError(format!("group {} has no items", g.name)));
        }
        let mut ids = HashSet::new();
        let mut d = Vec::with_capacity(g.items.len());
        for it in &g.items {
            if !ids.insert(it.id.as_str()) {
                return Err(CompareError(format!("group {}: duplicate id {}", g.name, it.id)));
            }
            if !it.parent.is_finite() || !it.candidate.is_finite() {
                return Err(CompareError(format!("group {}: non-finite score for {}", g.name, it.id)));
            }
            d.push(it.candidate - it.parent);
        }
        diffs.push(d);
    }
    let mean_of = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let group_means: Vec<f64> = diffs.iter().map(|d| mean_of(d)).collect();
    let mean = mean_of(&group_means);
    let (mut wins, mut losses, mut ties) = (0, 0, 0);
    for d in diffs.iter().flatten() {
        if *d > 0.0 { wins += 1 } else if *d < 0.0 { losses += 1 } else { ties += 1 }
    }
    let mut rng = SplitMix64(seed);
    let mut means = Vec::with_capacity(resamples);
    for _ in 0..resamples {
        let mut tot = 0.0;
        for d in &diffs {
            let mut s = 0.0;
            for _ in 0..d.len() {
                s += d[rng.below(d.len())];
            }
            tot += s / d.len() as f64;
        }
        means.push(tot / diffs.len() as f64);
    }
    means.sort_by(|a, b| a.total_cmp(b));
    let b = resamples as f64;
    let lo = ((b * 0.025).floor() as usize).min(resamples - 1);
    let hi = (((b * 0.975).ceil() as usize).max(1) - 1).min(resamples - 1);
    let (ci_low, ci_high) = (means[lo], means[hi]);
    let sign_p = sign_test_p(wins, losses);
    let excludes_zero = ci_low > 0.0 || ci_high < 0.0;
    let agrees = (wins > losses && mean > 0.0) || (losses > wins && mean < 0.0);
    Ok(Comparison {
        mean,
        ci_low,
        ci_high,
        sign_p,
        wins,
        losses,
        ties,
        group_means,
        separable: excludes_zero && sign_p < 0.05 && agrees,
    })
}

/// Two verified gains on the same parent are tied when
/// `best_g - g <= 1.96 * sqrt(s^2 + best_s^2)`. Non-finite input is not tied.
pub fn tied(g: f64, s: f64, best_g: f64, best_s: f64) -> bool {
    if ![g, s, best_g, best_s].iter().all(|x| x.is_finite()) {
        return false;
    }
    best_g - g <= 1.96 * (s * s + best_s * best_s).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn group(name: &str, d: &[f64]) -> Group {
        Group {
            name: name.into(),
            items: d.iter().enumerate().map(|(i, x)| Item { id: format!("i{i}"), parent: 10.0, candidate: 10.0 + x }).collect(),
        }
    }

    #[test]
    fn all_plus_one() {
        let c = compare(&[group("a", &[1.0; 10])], 1000, 7).unwrap();
        assert_eq!(c.mean, 1.0);
        assert_eq!((c.ci_low, c.ci_high), (1.0, 1.0));
        assert_eq!(c.sign_p, 0.001953125);
        assert!(c.separable);
        assert_eq!((c.wins, c.losses, c.ties), (10, 0, 0));
    }

    #[test]
    fn six_four_not_separable() {
        let d = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0];
        let c = compare(&[group("a", &d)], 1000, 7).unwrap();
        assert!((c.mean - 0.2).abs() < 1e-12);
        assert_eq!(c.sign_p, 0.75390625);
        assert!(!c.separable);
        assert!(c.ci_low < 0.0 && c.ci_high > 0.0);
    }

    #[test]
    fn equal_weight_groups() {
        let c = compare(&[group("A", &[1.0, 1.0]), group("B", &[0.0; 6])], 200, 1).unwrap();
        assert!((c.mean - 0.5).abs() < 1e-12);
        assert_eq!(c.group_means, vec![1.0, 0.0]);
        assert_eq!(c.ties, 6);
        // pooled sign test drops the ties: 2 wins, 0 losses
        assert_eq!(c.sign_p, 0.5);
    }

    #[test]
    fn deterministic_and_seed_sensitive() {
        let d = [1.0, -0.5, 2.0, 0.3, -1.0, 0.7, 0.1, 0.9];
        let g = [group("a", &d), group("b", &d[..5])];
        let a = compare(&g, 500, 42).unwrap();
        assert_eq!(a, compare(&g, 500, 42).unwrap());
        assert_ne!(a.ci_low, compare(&g, 500, 43).unwrap().ci_low);
    }

    #[test]
    fn splitmix_known_vector() {
        let mut r = SplitMix64(0);
        assert_eq!(r.next_u64(), 0xE220_A839_7B1D_CDAF);
        assert_eq!(r.next_u64(), 0x6E78_9E6A_A1B9_65F4);
    }

    #[test]
    fn sign_test_values() {
        assert_eq!(sign_test_p(0, 0), 1.0);
        assert_eq!(sign_test_p(5, 5), 1.0);
        assert_eq!(sign_test_p(3, 0), 0.25);
        // log-space branch agrees with the exact branch at the boundary
        let exact = sign_test_p(50, 70); // n = 120
        let lg = sign_test_p(51, 70); // n = 121, log space
        assert!(exact > 0.0 && lg > 0.0 && (exact - lg).abs() < 0.1);
        assert!(sign_test_p(5000, 5000) == 1.0);
        assert!(sign_test_p(0, 2000) < 1e-100);
    }

    #[test]
    fn rejects_bad_input() {
        assert!(compare(&[], 10, 0).is_err());
        assert!(compare(&[group("a", &[1.0])], 0, 0).is_err());
        assert!(compare(&[Group { name: "e".into(), items: vec![] }], 10, 0).is_err());
        let mut g = group("a", &[1.0, 2.0]);
        g.items[1].id = "i0".into();
        assert!(compare(&[g], 10, 0).is_err());
        let mut g = group("a", &[1.0]);
        g.items[0].candidate = f64::NAN;
        assert!(compare(&[g], 10, 0).is_err());
    }

    #[test]
    fn pairing_by_id() {
        let p = vec![("a".to_string(), 1.0), ("b".to_string(), 2.0)];
        let c = vec![("b".to_string(), 5.0), ("a".to_string(), 4.0)];
        let g = Group::pair_by_id("g", &p, &c).unwrap();
        assert_eq!(g.items[0], Item { id: "a".into(), parent: 1.0, candidate: 4.0 });
        assert_eq!(g.items[1].candidate, 5.0);
        assert!(Group::pair_by_id("g", &p, &c[..1]).is_err());
        let c2 = vec![("a".to_string(), 4.0), ("z".to_string(), 5.0)];
        assert!(Group::pair_by_id("g", &p, &c2).is_err());
    }

    #[test]
    fn tie_band() {
        assert!(tied(1.0, 0.3, 1.5, 0.2));
        assert!(!tied(0.5, 0.1, 1.5, 0.2));
        assert!(tied(1.5, 0.2, 1.5, 0.2)); // the best is tied with itself
        assert!(!tied(f64::NAN, 0.1, 1.5, 0.2));
    }
}
