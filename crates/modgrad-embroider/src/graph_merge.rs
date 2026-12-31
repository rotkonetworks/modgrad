//! K3: Felzenszwalb–Huttenlocher graph merge over the segment graph
//! (paper §3.2, Appendix A.2).
//!
//! Each segment's feature is the mean of its pixels' *unit-normalised*
//! features. Adjacent segments `u, v` are joined by an edge of weight
//! `s_bar * (1 - cos(f_u, f_v))`, where `s_bar` is the mean edge strength
//! over the boundary pixel pairs (each pair contributes
//! `0.5 * (s[p] + s[q])`). Edges are visited in ascending weight order and
//! `u, v` merge when
//!
//! ```text
//! w(u, v) <= min(internal[u] + k / |u|, internal[v] + k / |v|)
//! ```
//!
//! with `internal` the largest weight merged into the component so far.
//! The scale `k` is bisected so that `target_k` segments remain
//! (`DEFAULT_TARGET_K = 162`); because the segment count is monotone
//! non-increasing in `k`, bisection converges on the smallest `k` whose
//! count is at most `target_k`. If even an unbounded scale cannot reach
//! `target_k` (only possible when `target_k < 1` is rejected, or the
//! region graph is already fully merged), the most-merged result is kept.
//!
//! Deterministic: edges are sorted by `(weight, a, b)` before the greedy
//! pass, and labels are compacted to `0..ret` in first-appearance order.
//! Panics on zero dimensions, length mismatches, `dim == 0`,
//! `num_regions == 0`, `target_k == 0`, or non-finite inputs.

use std::collections::HashMap;

/// Mean of the unit-normalised features of the given pixels: each pixel's
/// vector is scaled to unit length first (a zero vector contributes
/// nothing), then averaged. Returns a zero vector for an empty pixel set.
pub fn unit_feature_mean(features: &[f64], dim: usize, pixels: &[usize]) -> Vec<f64> {
    assert!(dim > 0, "unit_feature_mean: dim must be non-zero");
    let mut sum = vec![0.0f64; dim];
    let mut n = 0usize;
    for &p in pixels {
        let base = p * dim;
        let mut norm_sq = 0.0;
        for c in 0..dim {
            norm_sq += features[base + c] * features[base + c];
        }
        if norm_sq < 1e-24 {
            continue;
        }
        let inv = 1.0 / norm_sq.sqrt();
        for c in 0..dim {
            sum[c] += features[base + c] * inv;
        }
        n += 1;
    }
    if n > 0 {
        for v in sum.iter_mut() {
            *v /= n as f64;
        }
    }
    sum
}

/// Cosine similarity of two vectors. Returns `1.0` when either vector has
/// (near-)zero norm, matching the zero-feature convention of the K4
/// Stage-1 merge.
pub fn feature_cosine(a: &[f64], b: &[f64]) -> f64 {
    let (mut dot, mut na, mut nb) = (0.0, 0.0, 0.0);
    for i in 0..a.len().min(b.len()) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    if na < 1e-12 || nb < 1e-12 {
        1.0
    } else {
        (dot / (na.sqrt() * nb.sqrt())).clamp(-1.0, 1.0)
    }
}

/// Edge weight `s_bar * (1 - cos)`, clamped to be non-negative.
pub fn segment_weight(s_bar: f64, cos: f64) -> f64 {
    (s_bar * (1.0 - cos)).max(0.0)
}

fn dsu_find(p: &mut [usize], mut x: usize) -> usize {
    while p[x] != x {
        p[x] = p[p[x]];
        x = p[x];
    }
    x
}

/// Felzenszwalb–Huttenlocher merge of the regions in `labels`
/// (row-major, `w * h` entries, ids in `0..num_regions`). `features` is
/// the per-pixel feature buffer (`w * h * dim`, row-major); `s` is the
/// edge-strength field. Mutates `labels` in place, compacted to
/// `0..ret`, and returns the new region count after bisecting the scale
/// so at most `target_k` segments remain (exactly `target_k` whenever the
/// count can take that value; the most-merged result otherwise).
#[allow(clippy::too_many_arguments)]
pub fn graph_merge(
    labels: &mut [u32],
    num_regions: usize,
    features: &[f64],
    dim: usize,
    s: &[f64],
    w: usize,
    h: usize,
    target_k: usize,
) -> usize {
    check(labels, features, dim, s, w, h, num_regions, target_k);
    if num_regions <= 1 {
        return num_regions;
    }

    // Per-region counts and feature sums of unit-normalised pixels.
    let mut count = vec![0usize; num_regions];
    let mut fsum: Vec<Vec<f64>> = vec![vec![0.0; dim]; num_regions];
    for k in 0..w * h {
        let r = labels[k] as usize;
        if r >= num_regions {
            continue;
        }
        count[r] += 1;
        let base = k * dim;
        let mut norm_sq = 0.0;
        for c in 0..dim {
            norm_sq += features[base + c] * features[base + c];
        }
        if norm_sq < 1e-24 {
            continue;
        }
        let inv = 1.0 / norm_sq.sqrt();
        for c in 0..dim {
            fsum[r][c] += features[base + c] * inv;
        }
    }
    for (sum, &n) in fsum.iter_mut().zip(count.iter()) {
        if n > 0 {
            for v in sum.iter_mut() {
                *v /= n as f64;
            }
        }
    }

    // Boundary adjacency: (count, summed 0.5*(s[p]+s[q])) per region pair.
    let mut adj: HashMap<(usize, usize), (usize, f64)> = HashMap::new();
    for y in 0..h {
        for x in 0..w {
            let k = y * w + x;
            let a = labels[k] as usize;
            for k2 in [(x + 1 < w).then(|| k + 1), (y + 1 < h).then(|| k + w)]
                .into_iter()
                .flatten()
            {
                let b = labels[k2] as usize;
                if a == b || a >= num_regions || b >= num_regions {
                    continue;
                }
                let key = if a < b { (a, b) } else { (b, a) };
                let e = adj.entry(key).or_insert((0, 0.0));
                e.0 += 1;
                e.1 += 0.5 * (s[k] + s[k2]);
            }
        }
    }

    let mut edges: Vec<(usize, usize, f64)> = adj
        .iter()
        .map(|(&(a, b), &(cnt, es))| {
            let s_bar = es / cnt.max(1) as f64;
            (a, b, segment_weight(s_bar, feature_cosine(&fsum[a], &fsum[b])))
        })
        .collect();
    edges.sort_by(|x, y| x.2.total_cmp(&y.2).then(x.0.cmp(&y.0)).then(x.1.cmp(&y.1)));

    let run_fh = |k: f64| -> (Vec<usize>, usize) {
        let mut p: Vec<usize> = (0..num_regions).collect();
        let mut size: Vec<f64> = count.iter().map(|&c| c.max(1) as f64).collect();
        let mut internal = vec![0.0f64; num_regions];
        let mut segs = count.iter().filter(|&&c| c > 0).count();
        for &(a, b, wt) in &edges {
            let (ra, rb) = (dsu_find(&mut p, a), dsu_find(&mut p, b));
            if ra == rb {
                continue;
            }
            if wt <= (internal[ra] + k / size[ra]).min(internal[rb] + k / size[rb]) {
                p[rb] = ra;
                size[ra] += size[rb];
                internal[ra] = wt.max(internal[ra]).max(internal[rb]);
                segs -= 1;
            }
        }
        (p, segs)
    };

    let (mut parent, segs0) = run_fh(0.0);
    if segs0 > target_k {
        // Bracket: double `hi` until the count drops to target_k; `lo`
        // tracks the last scale known to stay above it.
        let mut lo = 0.0f64;
        let mut hi = 1.0f64;
        let mut last = parent.clone();
        let mut best: Option<Vec<usize>> = None;
        while hi < 1.0e9 {
            let (p, segs) = run_fh(hi);
            last = p.clone();
            if segs <= target_k {
                best = Some(p);
                break;
            }
            lo = hi;
            hi *= 2.0;
        }
        match best {
            Some(mut bp) => {
                for _ in 0..40 {
                    let mid = 0.5 * (lo + hi);
                    let (p, segs) = run_fh(mid);
                    if segs <= target_k {
                        hi = mid;
                        bp = p;
                    } else {
                        lo = mid;
                    }
                }
                parent = bp;
            }
            None => parent = last,
        }
    }

    // Compact labels by root, in first-appearance order. Labels above
    // `num_regions` are left untouched.
    let mut remap: HashMap<usize, u32> = HashMap::new();
    let mut next = 0u32;
    for lbl in labels.iter_mut() {
        if (*lbl as usize) >= num_regions {
            continue;
        }
        let root = dsu_find(&mut parent, *lbl as usize);
        *lbl = *remap.entry(root).or_insert_with(|| {
            let id = next;
            next += 1;
            id
        });
    }
    next as usize
}

#[allow(clippy::too_many_arguments)]
fn check(
    labels: &[u32],
    features: &[f64],
    dim: usize,
    s: &[f64],
    w: usize,
    h: usize,
    num_regions: usize,
    target_k: usize,
) {
    assert!(w > 0 && h > 0, "graph_merge: dimensions must be non-zero");
    assert!(dim > 0, "graph_merge: dim must be non-zero");
    assert!(
        num_regions > 0,
        "graph_merge: num_regions must be non-zero"
    );
    assert!(target_k > 0, "graph_merge: target_k must be non-zero");
    assert_eq!(labels.len(), w * h, "graph_merge: labels.len() must equal w * h");
    assert_eq!(s.len(), w * h, "graph_merge: s.len() must equal w * h");
    assert_eq!(
        features.len(),
        w * h * dim,
        "graph_merge: features.len() must equal w * h * dim"
    );
    assert!(
        s.iter().all(|v| v.is_finite()),
        "graph_merge: s must be finite"
    );
    assert!(
        features.iter().all(|v| v.is_finite()),
        "graph_merge: features must be finite"
    );
}
