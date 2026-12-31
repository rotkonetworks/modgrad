//! K6: ridges (paper A.8).
//!
//! A pixel is a ridge when its edge strength `s` (largest structure-tensor
//! eigenvalue, normalised to `[0, 1]`) stands at least [`TAU_R`] above the
//! median of `s` over a neighbourhood of six thread widths
//! ([`RIDGE_WINDOW_MM`] = 2.4 mm). Ridges are skeletonised together with
//! foreground strips too thin to fill (local width < one thread width,
//! [`THREAD_WIDTH_MM`] = 0.4 mm), and every skeleton branch longer than
//! [`BRANCH_MIN_MM`] = 1.5 mm becomes one ridge thread, sewn in the colour
//! of the image beneath it.
//!
//! CPU reference only: the doc table gives no HIP kernel for K6, so there
//! is no parity test here. Validation panics, matching the other stages.

/// `tau_r` from the doc table / paper A.8.
pub const TAU_R: f64 = 0.1;
/// Thread width in mm (doc table constant).
pub const THREAD_WIDTH_MM: f64 = 0.4;
/// Ridge-test neighbourhood: six thread widths.
pub const RIDGE_WINDOW_MM: f64 = 2.4;
/// Minimum skeleton-branch length that becomes a ridge thread.
pub const BRANCH_MIN_MM: f64 = 1.5;

/// One skeleton branch longer than [`BRANCH_MIN_MM`], in the colour of the
/// image beneath it.
#[derive(Debug, Clone, PartialEq)]
pub struct RidgeThread {
    /// Pixel indices along the branch, in path order (8-connected steps).
    pub pixels: Vec<usize>,
    /// Path length in mm.
    pub length_mm: f64,
    /// Mean RGB of the image beneath the branch pixels.
    pub colour: [u8; 3],
}

/// One maximal skeleton path between two non-degree-2 pixels (endpoints or
/// junctions), or a closed loop / isolated pixel. Unfiltered by length.
#[derive(Debug, Clone, PartialEq)]
pub struct Branch {
    pub pixels: Vec<usize>,
    pub length_mm: f64,
}

fn check_dims(s_len: usize, w: usize, h: usize, what: &str) {
    assert!(w > 0 && h > 0, "ridges: dimensions must be non-zero");
    assert_eq!(s_len, w * h, "ridges: {what} length must equal w * h");
}

fn check_mm_per_px(mm_per_px: f64) {
    assert!(
        mm_per_px.is_finite() && mm_per_px > 0.0,
        "ridges: mm_per_px must be finite and > 0"
    );
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
}

/// Local-median ridge test on edge strength `s`. The window is the square
/// of radius `round((RIDGE_WINDOW_MM / 2) / mm_per_px)` pixels, clipped at
/// the image borders; a pixel is a ridge when
/// `s[p] >= median(window) + TAU_R`.
pub fn ridge_mask(s: &[f64], w: usize, h: usize, mm_per_px: f64) -> Vec<bool> {
    check_dims(s.len(), w, h, "s");
    check_mm_per_px(mm_per_px);
    assert!(s.iter().all(|v| v.is_finite()), "ridges: s must be finite");
    let r = ((RIDGE_WINDOW_MM / 2.0) / mm_per_px).round() as usize;
    let mut out = vec![false; w * h];
    let mut window = Vec::with_capacity((2 * r + 1) * (2 * r + 1));
    for y in 0..h {
        let y0 = y.saturating_sub(r);
        let y1 = (y + r).min(h - 1);
        for x in 0..w {
            let x0 = x.saturating_sub(r);
            let x1 = (x + r).min(w - 1);
            window.clear();
            for yy in y0..=y1 {
                for xx in x0..=x1 {
                    window.push(s[yy * w + xx]);
                }
            }
            if s[y * w + x] >= median(window.clone()) + TAU_R {
                out[y * w + x] = true;
            }
        }
    }
    out
}

/// Foreground pixels of strips too thin to fill: local width, estimated as
/// twice the distance from the pixel centre to the nearest background
/// boundary (chamfer distance transform minus half a pixel), below one
/// thread width.
pub fn thin_strip_mask(fg: &[bool], w: usize, h: usize, mm_per_px: f64) -> Vec<bool> {
    check_dims(fg.len(), w, h, "fg");
    check_mm_per_px(mm_per_px);
    const SQRT2: f64 = std::f64::consts::SQRT_2;
    // Two-pass chamfer distance transform from background seeds (dist 0).
    let mut dist = vec![f64::INFINITY; w * h];
    for (i, &f) in fg.iter().enumerate() {
        if !f {
            dist[i] = 0.0;
        }
    }
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            if y > 0 {
                dist[i] = dist[i].min(dist[i - w] + 1.0);
                if x > 0 {
                    dist[i] = dist[i].min(dist[i - w - 1] + SQRT2);
                }
                if x + 1 < w {
                    dist[i] = dist[i].min(dist[i - w + 1] + SQRT2);
                }
            }
            if x > 0 {
                dist[i] = dist[i].min(dist[i - 1] + 1.0);
            }
        }
    }
    for y in (0..h).rev() {
        for x in (0..w).rev() {
            let i = y * w + x;
            if y + 1 < h {
                dist[i] = dist[i].min(dist[i + w] + 1.0);
                if x > 0 {
                    dist[i] = dist[i].min(dist[i + w - 1] + SQRT2);
                }
                if x + 1 < w {
                    dist[i] = dist[i].min(dist[i + w + 1] + SQRT2);
                }
            }
            if x + 1 < w {
                dist[i] = dist[i].min(dist[i + 1] + 1.0);
            }
        }
    }
    fg.iter()
        .enumerate()
        .map(|(i, &f)| {
            // Width estimate: 2 * (centre-to-background distance).
            f && 2.0 * (dist[i] * mm_per_px - 0.5 * mm_per_px) < THREAD_WIDTH_MM
        })
        .collect()
}

/// Zhang-Suen thinning: reduces a binary mask to a 1-pixel-wide skeleton,
/// preserving endpoints, junctions and connectivity.
pub fn skeletonize(mask: &[bool], w: usize, h: usize) -> Vec<bool> {
    check_dims(mask.len(), w, h, "mask");
    let mut cur = mask.to_vec();
    loop {
        let mut changed = false;
        for sub in 0..2 {
            let mut del = Vec::new();
            for y in 1..h.saturating_sub(1) {
                for x in 1..w.saturating_sub(1) {
                    let i = y * w + x;
                    if !cur[i] {
                        continue;
                    }
                    // P2..P9 clockwise from north.
                    let p = [
                        cur[(y - 1) * w + x],
                        cur[(y - 1) * w + x + 1],
                        cur[y * w + x + 1],
                        cur[(y + 1) * w + x + 1],
                        cur[(y + 1) * w + x],
                        cur[(y + 1) * w + x - 1],
                        cur[y * w + x - 1],
                        cur[(y - 1) * w + x - 1],
                    ];
                    let b = p.iter().filter(|&&v| v).count();
                    if !(2..=6).contains(&b) {
                        continue;
                    }
                    let a = (0..8)
                        .filter(|&k| !p[k] && p[(k + 1) % 8])
                        .count();
                    if a != 1 {
                        continue;
                    }
                    let (p2, p4, p6, p8) = (p[0], p[2], p[4], p[6]);
                    let cond = if sub == 0 {
                        !(p2 && p4 && p6) && !(p4 && p6 && p8)
                    } else {
                        !(p2 && p4 && p8) && !(p2 && p6 && p8)
                    };
                    if cond {
                        del.push(i);
                    }
                }
            }
            if !del.is_empty() {
                changed = true;
                for i in del {
                    cur[i] = false;
                }
            }
        }
        if !changed {
            break;
        }
    }
    cur
}

fn neighbours8(i: usize, w: usize, h: usize) -> Vec<usize> {
    let (x, y) = (i % w, i / w);
    let mut out = Vec::with_capacity(8);
    for dy in -1isize..=1 {
        for dx in -1isize..=1 {
            if dx == 0 && dy == 0 {
                continue;
            }
            let (nx, ny) = (x as isize + dx, y as isize + dy);
            if nx >= 0 && ny >= 0 && (nx as usize) < w && (ny as usize) < h {
                out.push(ny as usize * w + nx as usize);
            }
        }
    }
    out
}

fn step_mm(a: usize, b: usize, w: usize, mm_per_px: f64) -> f64 {
    let (ax, ay) = (a % w, a / w);
    let (bx, by) = (b % w, b / w);
    let d = if ax == bx || ay == by { 1.0 } else { std::f64::consts::SQRT_2 };
    d * mm_per_px
}

/// Split a skeleton into maximal branches between endpoints (degree 1),
/// junctions (degree >= 3), isolated pixels, and closed loops.
pub fn extract_branches(skel: &[bool], w: usize, h: usize, mm_per_px: f64) -> Vec<Branch> {
    check_dims(skel.len(), w, h, "skel");
    check_mm_per_px(mm_per_px);
    // Diagonal neighbours only count when both orthogonal intermediates
    // are background: otherwise the diagonal is a corner-cut through a
    // junction, not a real step along the branch.
    let alive: Vec<Vec<usize>> = (0..w * h)
        .map(|i| {
            if !skel[i] {
                return Vec::new();
            }
            let (x, y) = (i % w, i / w);
            neighbours8(i, w, h)
                .into_iter()
                .filter(|&n| {
                    if !skel[n] {
                        return false;
                    }
                    let (nx, ny) = (n % w, n / w);
                    if nx != x && ny != y {
                        !(skel[y * w + nx] || skel[ny * w + x])
                    } else {
                        true
                    }
                })
                .collect()
        })
        .collect();
    let is_node = |i: usize| skel[i] && alive[i].len() != 2;
    let mut used_edges: std::collections::HashSet<(usize, usize)> = std::collections::HashSet::new();
    let mut branches = Vec::new();

    fn walk(
        start: usize,
        first: usize,
        alive: &[Vec<usize>],
        is_node: &dyn Fn(usize) -> bool,
        used: &mut std::collections::HashSet<(usize, usize)>,
        w: usize,
        mm_per_px: f64,
    ) -> Branch {
        let mut pixels = vec![start, first];
        let mut len = step_mm(start, first, w, mm_per_px);
        used.insert((start.min(first), start.max(first)));
        let (mut prev, mut cur) = (start, first);
        while !is_node(cur) {
            let next = alive[cur]
                .iter()
                .copied()
                .find(|&n| n != prev && !used.contains(&(cur.min(n), cur.max(n))));
            match next {
                Some(n) => {
                    used.insert((cur.min(n), cur.max(n)));
                    len += step_mm(cur, n, w, mm_per_px);
                    pixels.push(n);
                    prev = cur;
                    cur = n;
                }
                None => break, // dead end inside a degree-2 chain: stop
            }
        }
        Branch {
            pixels,
            length_mm: len,
        }
    }

    for i in 0..w * h {
        if !skel[i] {
            continue;
        }
        if is_node(i) {
            if alive[i].is_empty() {
                branches.push(Branch {
                    pixels: vec![i],
                    length_mm: 0.0,
                });
            }
            for &n in &alive[i] {
                if !used_edges.contains(&(i.min(n), i.max(n))) {
                    branches.push(walk(
                        i, n, &alive, &is_node, &mut used_edges, w, mm_per_px,
                    ));
                }
            }
        }
    }
    // Pure loops have no nodes: start at any pixel with an unused edge.
    for i in 0..w * h {
        if !skel[i] || is_node(i) {
            continue;
        }
        if let Some(&n) = alive[i]
            .iter()
            .find(|&&n| !used_edges.contains(&(i.min(n), i.max(n))))
        {
            branches.push(walk(
                i, n, &alive, &is_node, &mut used_edges, w, mm_per_px,
            ));
        }
    }
    branches.sort_by(|a, b| a.pixels.first().cmp(&b.pixels.first()));
    branches
}

/// Full K6 pipeline: ridge test (optionally unioned with thin strips from
/// `occupancy`), skeletonise, keep branches longer than
/// [`BRANCH_MIN_MM`], colour each from the RGB image beneath it.
pub fn ridge_threads(
    s: &[f64],
    rgb: &[u8],
    w: usize,
    h: usize,
    mm_per_px: f64,
    occupancy: Option<&[bool]>,
) -> Vec<RidgeThread> {
    check_dims(s.len(), w, h, "s");
    check_mm_per_px(mm_per_px);
    assert!(s.iter().all(|v| v.is_finite()), "ridges: s must be finite");
    assert_eq!(rgb.len(), w * h * 3, "ridges: rgb length must equal w * h * 3");
    if let Some(fg) = occupancy {
        check_dims(fg.len(), w, h, "occupancy");
    }
    let mut mask = ridge_mask(s, w, h, mm_per_px);
    if let Some(fg) = occupancy {
        for (m, t) in mask.iter_mut().zip(thin_strip_mask(fg, w, h, mm_per_px)) {
            *m = *m || t;
        }
    }
    let skel = skeletonize(&mask, w, h);
    extract_branches(&skel, w, h, mm_per_px)
        .into_iter()
        .filter(|b| b.length_mm > BRANCH_MIN_MM)
        .map(|b| {
            let mut sum = [0.0f64; 3];
            for &p in &b.pixels {
                for c in 0..3 {
                    sum[c] += rgb[p * 3 + c] as f64;
                }
            }
            let n = b.pixels.len() as f64;
            RidgeThread {
                pixels: b.pixels,
                length_mm: b.length_mm,
                colour: [
                    (sum[0] / n).round() as u8,
                    (sum[1] / n).round() as u8,
                    (sum[2] / n).round() as u8,
                ],
            }
        })
        .collect()
}
