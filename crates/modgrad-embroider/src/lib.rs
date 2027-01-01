//! EmbroiderAnything (arXiv:2612.17744) CPU reference kernels.
//!
//! K4 (`blend_merge`, paper §3.2 / Appendix A.3): two-thread CMY blend merge.
//! Ported from the Lab-only prototype `semantic_graph_merge` in
//! `/steam/rotko/digitointi/crates/embroidery-core/src/photo.rs` (read-only
//! source; that file is not edited here). Differences from the prototype:
//! adjacency / edge iteration is sorted so ties break deterministically
//! instead of depending on `HashMap` iteration order. Arithmetic is `f64`
//! throughout, matching the prototype.
//!
//! Stage 1 (Felzenszwalb–Huttenlocher greedy merge on
//! `s_bar * (1 - cos(f_u, f_v))`, scale bisected to `target_k` segments)
//! is kept in [`semantic_graph_merge`] so the K4 tests exercise the same
//! two-stage pipeline as the prototype. [`blend_merge`] is the standalone
//! Stage-2 entry point: starting from the caller's labels it merges only
//! via the two-thread blend fit.

pub mod barycentric;
pub mod chaining;
pub mod direction_field;
pub mod graph_merge;
pub mod persistence;
pub mod ridges;
pub mod scale_space_ridges;
pub mod watershed;

use std::collections::HashMap;

/// Default `tau_c` (mean CIE76 dE) from the doc table.
pub const DEFAULT_TAU_C: f64 = 4.0;
/// Default segment count `K` from the doc table.
pub const DEFAULT_TARGET_K: usize = 162;
/// Blend merge never crosses a boundary whose mean edge strength
/// `s_bar >= S_BAR_BLOCK` (doc table: 0.4).
pub const S_BAR_BLOCK: f64 = 0.4;

// ---------------------------------------------------------------------------
// Color helpers (ported verbatim in behaviour from the prototype)
// ---------------------------------------------------------------------------

fn srgb_to_linear(c: u8) -> f64 {
    let v = c as f64 / 255.0;
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb(v: f64) -> u8 {
    let c = v.clamp(0.0, 1.0);
    let s = if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0).round().clamp(0.0, 255.0) as u8
}

/// D65 sRGB → CIELAB (`L* ∈ [0, 100]`).
pub fn srgb_to_lab(r: u8, g: u8, b: u8) -> [f64; 3] {
    let rl = srgb_to_linear(r);
    let gl = srgb_to_linear(g);
    let bl = srgb_to_linear(b);

    let x = (0.4124564 * rl + 0.3575761 * gl + 0.1804375 * bl) / 0.95047;
    let y = (0.2126729 * rl + 0.7151522 * gl + 0.0721750 * bl) / 1.00000;
    let z = (0.0193339 * rl + 0.1191920 * gl + 0.9503041 * bl) / 1.08883;

    let f = |t: f64| {
        if t > 0.008856 {
            t.cbrt()
        } else {
            7.787 * t + 16.0 / 116.0
        }
    };
    let fx = f(x);
    let fy = f(y);
    let fz = f(z);
    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

/// CIELAB (`D65`) → sRGB8.
pub fn lab_to_srgb(lab: [f64; 3]) -> (u8, u8, u8) {
    let fy = (lab[0] + 16.0) / 116.0;
    let fx = lab[1] / 500.0 + fy;
    let fz = fy - lab[2] / 200.0;

    let finv = |t: f64| {
        let t3 = t * t * t;
        if t3 > 0.008856 {
            t3
        } else {
            (t - 16.0 / 116.0) / 7.787
        }
    };
    let x = finv(fx) * 0.95047;
    let y = finv(fy) * 1.00000;
    let z = finv(fz) * 1.08883;

    let rl = 3.2404542 * x - 1.5371385 * y - 0.4985314 * z;
    let gl = -0.9692660 * x + 1.8760108 * y + 0.0415560 * z;
    let bl = 0.0556434 * x - 0.2040259 * y + 1.0572252 * z;
    (linear_to_srgb(rl), linear_to_srgb(gl), linear_to_srgb(bl))
}

/// CIE76 colour difference between two Lab colours.
pub fn delta_e76(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dl = a[0] - b[0];
    let da = a[1] - b[1];
    let db = a[2] - b[2];
    (dl * dl + da * da + db * db).sqrt()
}

// ---------------------------------------------------------------------------
// DSU
// ---------------------------------------------------------------------------

fn dsu_find(p: &mut [usize], mut x: usize) -> usize {
    while p[x] != x {
        p[x] = p[p[x]];
        x = p[x];
    }
    x
}

// ---------------------------------------------------------------------------
// Two-thread blend fit (paper §A.3)
// ---------------------------------------------------------------------------

/// Mean CIE76 dE of the union of two pixel sets under a single two-thread
/// fit: first principal axis (power iteration, 24 steps) of the pixel
/// colours in CMY space, ends at the 10th/90th percentile of the
/// projection, per-pixel density `d = clamp((t - t0) / (t1 - t0), 0, 1)`.
///
/// `pix_a`/`pix_b` are global pixel indices into `lab`.
pub fn blend_residual(lab: &[[f64; 3]], pix_a: &[usize], pix_b: &[usize]) -> f64 {
    let px: Vec<[f64; 3]> = pix_a
        .iter()
        .chain(pix_b.iter())
        .map(|&p| {
            let (r, g, bl) = lab_to_srgb(lab[p]);
            [
                1.0 - r as f64 / 255.0,
                1.0 - g as f64 / 255.0,
                1.0 - bl as f64 / 255.0,
            ]
        })
        .collect();
    let m = px.len().max(1) as f64;
    let mut mu = [0.0f64; 3];
    for c in &px {
        for i in 0..3 {
            mu[i] += c[i] / m;
        }
    }
    let mut cov = [[0.0f64; 3]; 3];
    for c in &px {
        for i in 0..3 {
            for j in 0..3 {
                cov[i][j] += (c[i] - mu[i]) * (c[j] - mu[j]) / m;
            }
        }
    }
    let mut v = [0.577, 0.577, 0.577];
    for _ in 0..24 {
        let nv = [
            cov[0][0] * v[0] + cov[0][1] * v[1] + cov[0][2] * v[2],
            cov[1][0] * v[0] + cov[1][1] * v[1] + cov[1][2] * v[2],
            cov[2][0] * v[0] + cov[2][1] * v[1] + cov[2][2] * v[2],
        ];
        let n = (nv[0] * nv[0] + nv[1] * nv[1] + nv[2] * nv[2]).sqrt();
        if n < 1e-12 {
            break;
        }
        v = [nv[0] / n, nv[1] / n, nv[2] / n];
    }
    let ts: Vec<f64> = px
        .iter()
        .map(|c| (c[0] - mu[0]) * v[0] + (c[1] - mu[1]) * v[1] + (c[2] - mu[2]) * v[2])
        .collect();
    let mut sorted = ts.clone();
    sorted.sort_by(|x, y| x.total_cmp(y));
    let pct = |q: f64| sorted[((sorted.len() - 1) as f64 * q).round() as usize];
    let (t0, t1) = (pct(0.10), pct(0.90));
    let span = t1 - t0;
    let to_lab = |c: [f64; 3]| {
        let q = |x: f64| ((1.0 - x).clamp(0.0, 1.0) * 255.0).round() as u8;
        srgb_to_lab(q(c[0]), q(c[1]), q(c[2]))
    };
    let end0 = [mu[0] + t0 * v[0], mu[1] + t0 * v[1], mu[2] + t0 * v[2]];
    let end1 = [mu[0] + t1 * v[0], mu[1] + t1 * v[1], mu[2] + t1 * v[2]];
    let mut sum = 0.0;
    for (i, t) in ts.into_iter().enumerate() {
        let d = if span < 1e-9 {
            0.0
        } else {
            ((t - t0) / span).clamp(0.0, 1.0)
        };
        let blend = [
            end0[0] + d * (end1[0] - end0[0]),
            end0[1] + d * (end1[1] - end0[1]),
            end0[2] + d * (end1[2] - end0[2]),
        ];
        let src = if i < pix_a.len() {
            pix_a[i]
        } else {
            pix_b[i - pix_a.len()]
        };
        sum += delta_e76(lab[src], to_lab(blend));
    }
    sum / m
}

// ---------------------------------------------------------------------------
// Stage 2: greedy two-thread blend merge
// ---------------------------------------------------------------------------

/// Adjacency over region ids: `(count, summed_edge, summed_delta_e76)`
/// accumulated over right/down neighbour pairs, as in the prototype.
fn build_adjacency(
    labels: &[u32],
    lab: &[[f64; 3]],
    edge: &[f64],
    w: usize,
    h: usize,
    num_regions: usize,
) -> HashMap<(usize, usize), (usize, f64, f64)> {
    let mut adj: HashMap<(usize, usize), (usize, f64, f64)> = HashMap::new();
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
                let e = adj.entry(key).or_insert((0, 0.0, 0.0));
                e.0 += 1;
                e.1 += 0.5 * (edge[k] + edge[k2]);
                e.2 += delta_e76(lab[k], lab[k2]);
            }
        }
    }
    adj
}

/// Greedy two-thread blend merge (Stage 2 only). Merges the adjacent pair
/// with the smallest union residual, never across a boundary with mean
/// edge strength `s_bar >= 0.4`, stopping when the best residual exceeds
/// `tau_c`. Mutates `labels` in place (compacted to `0..ret`) and returns
/// the new region count.
pub fn blend_merge(
    labels: &mut [u32],
    num_regions: usize,
    lab: &[[f64; 3]],
    edge: &[f64],
    w: usize,
    h: usize,
    tau_c: f64,
) -> usize {
    if num_regions <= 1 {
        return num_regions.max(1);
    }
    let n = w
        .saturating_mul(h)
        .min(labels.len())
        .min(lab.len())
        .min(edge.len());
    let mut pix: Vec<Vec<usize>> = vec![Vec::new(); num_regions];
    for k in 0..n {
        let r = labels[k] as usize;
        if r < num_regions {
            pix[r].push(k);
        }
    }
    let mut parent: Vec<usize> = (0..num_regions).collect();
    let mut adj = build_adjacency(labels, lab, edge, w, h, num_regions);

    loop {
        // Deterministic scan order (prototype iterated a HashMap).
        let mut keys: Vec<(usize, usize)> = adj.keys().copied().collect();
        keys.sort_unstable();
        let mut best: Option<(f64, usize, usize)> = None;
        for (a, b) in &keys {
            let &(c, e, _) = &adj[&(*a, *b)];
            if e / c.max(1) as f64 >= S_BAR_BLOCK {
                continue;
            }
            let r = blend_residual(lab, &pix[*a], &pix[*b]);
            if best.map_or(true, |x| r < x.0) {
                best = Some((r, *a, *b));
            }
        }
        let Some((r, a, b)) = best else { break };
        if r > tau_c {
            break;
        }
        let mut moved = std::mem::take(&mut pix[b]);
        pix[a].append(&mut moved);
        parent[b] = a;
        let old = std::mem::take(&mut adj);
        for ((x, y), (c, e, d)) in old {
            let x2 = if x == b { a } else { x };
            let y2 = if y == b { a } else { y };
            if x2 == y2 {
                continue;
            }
            let key = if x2 < y2 { (x2, y2) } else { (y2, x2) };
            let s = adj.entry(key).or_insert((0, 0.0, 0.0));
            s.0 += c;
            s.1 += e;
            s.2 += d;
        }
    }

    // Compact labels.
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

// ---------------------------------------------------------------------------
// Full two-stage pipeline (prototype `semantic_graph_merge`)
// ---------------------------------------------------------------------------

/// Stage 1 + Stage 2. `feats` is `(w*h*dim row-major per-pixel features,
/// dim)`; `None` falls back to normalized Lab (`L-50, a, b`) vectors.
/// Returns the new region count. Stage 1 bisects the FH scale so
/// `target_k` segments remain (or keeps the Stage-1 result if even
/// unbounded scale stays above `target_k`, matching the prototype);
/// Stage 2 is [`blend_merge`] semantics folded onto Stage-1 roots.
#[allow(clippy::too_many_arguments)]
pub fn semantic_graph_merge(
    labels: &mut [u32],
    num_regions: usize,
    lab: &[[f64; 3]],
    feats: Option<(&[f64], usize)>,
    edge: &[f64],
    w: usize,
    h: usize,
    target_k: usize,
    tau_c: f64,
) -> usize {
    if num_regions <= 1 {
        return num_regions.max(1);
    }
    let n = w
        .saturating_mul(h)
        .min(labels.len())
        .min(lab.len())
        .min(edge.len());
    let dim = feats.map(|f| f.1).unwrap_or(3).max(1);
    let mut count = vec![0usize; num_regions];
    let mut fsum = vec![vec![0.0f64; dim]; num_regions];
    let mut pix: Vec<Vec<usize>> = vec![Vec::new(); num_regions];
    for k in 0..n {
        let r = labels[k] as usize;
        if r >= num_regions {
            continue;
        }
        count[r] += 1;
        pix[r].push(k);
        match feats {
            Some((f, d)) => {
                for c in 0..d {
                    fsum[r][c] += f[k * d + c];
                }
            }
            None => {
                fsum[r][0] += lab[k][0] - 50.0;
                fsum[r][1] += lab[k][1];
                fsum[r][2] += lab[k][2];
            }
        }
    }
    let adj = build_adjacency(labels, lab, edge, w, h, num_regions);
    let mut parent: Vec<usize> = (0..num_regions).collect();

    // ---- Stage 1: FH greedy merge on s_bar * (1 - cos(f_u, f_v)) ----------
    let cosine = |a: &[f64], b: &[f64]| -> f64 {
        let (mut d, mut na, mut nb) = (0.0, 0.0, 0.0);
        for i in 0..a.len() {
            d += a[i] * b[i];
            na += a[i] * a[i];
            nb += b[i] * b[i];
        }
        if na < 1e-12 || nb < 1e-12 {
            1.0
        } else {
            d / (na.sqrt() * nb.sqrt())
        }
    };
    let mut edges: Vec<(usize, usize, f64)> = adj
        .iter()
        .map(|(&(a, b), &(cnt, es, _))| {
            let s_bar = es / cnt.max(1) as f64;
            let cs = cosine(&fsum[a], &fsum[b]);
            (a, b, (s_bar * (1.0 - cs)).max(0.0))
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
    let (p0, segs0) = run_fh(0.0);
    if segs0 > target_k {
        let mut hi = 1.0f64;
        let mut best = None;
        while hi < 1.0e9 {
            let (p, s) = run_fh(hi);
            if s <= target_k {
                best = Some(p);
                break;
            }
            hi *= 4.0;
        }
        let mut lo = hi / 4.0;
        if let Some(mut bp) = best {
            for _ in 0..20 {
                let mid = 0.5 * (lo + hi);
                let (p, s) = run_fh(mid);
                if s <= target_k {
                    hi = mid;
                    bp = p;
                } else {
                    lo = mid;
                }
            }
            parent = bp;
        } else {
            parent = p0;
        }
    } else {
        parent = (0..num_regions).collect();
    }

    // Fold per-region stats and adjacency onto Stage-1 roots.
    let mut pixr: Vec<Vec<usize>> = vec![Vec::new(); num_regions];
    for r in 0..num_regions {
        let root = dsu_find(&mut parent, r);
        let mut v = std::mem::take(&mut pix[r]);
        pixr[root].append(&mut v);
    }
    let mut adj2: HashMap<(usize, usize), (usize, f64, f64)> = HashMap::new();
    for (&(a, b), &(c, e, d)) in &adj {
        let (ra, rb) = (dsu_find(&mut parent, a), dsu_find(&mut parent, b));
        if ra == rb {
            continue;
        }
        let key = if ra < rb { (ra, rb) } else { (rb, ra) };
        let s = adj2.entry(key).or_insert((0, 0.0, 0.0));
        s.0 += c;
        s.1 += e;
        s.2 += d;
    }

    // ---- Stage 2: greedy two-thread blend merge (lowest union residual) ---
    loop {
        let mut keys: Vec<(usize, usize)> = adj2.keys().copied().collect();
        keys.sort_unstable();
        let mut best: Option<(f64, usize, usize)> = None;
        for (a, b) in &keys {
            let &(c, e, _) = &adj2[&(*a, *b)];
            if e / c.max(1) as f64 >= S_BAR_BLOCK {
                continue;
            }
            let r = blend_residual(lab, &pixr[*a], &pixr[*b]);
            if best.map_or(true, |x| r < x.0) {
                best = Some((r, *a, *b));
            }
        }
        let Some((r, a, b)) = best else { break };
        if r > tau_c {
            break;
        }
        let mut moved = std::mem::take(&mut pixr[b]);
        pixr[a].append(&mut moved);
        parent[b] = a;
        let old = std::mem::take(&mut adj2);
        for ((x, y), (c, e, d)) in old {
            let x2 = if x == b { a } else { x };
            let y2 = if y == b { a } else { y };
            if x2 == y2 {
                continue;
            }
            let key = if x2 < y2 { (x2, y2) } else { (y2, x2) };
            let s = adj2.entry(key).or_insert((0, 0.0, 0.0));
            s.0 += c;
            s.1 += e;
            s.2 += d;
        }
    }

    // Compact labels.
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
