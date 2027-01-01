//! K7: stroke chaining (paper A.5–A.7).
//!
//! Streamlines are traced through the direction field at even row spacing
//! (K5 output). Short streamlines ("strokes") are then chained: a hop from
//! the end of one stroke to the end of another is admissible when the
//! perpendicular miss from the end's tangent line is at most one thread
//! width ([`PERP_ERR_MM`] = 0.4 mm) and either the hop is short
//! (<= [`SHORT_HOP_MAX_MM`] = 1.5 mm, direction unconstrained) or it is a
//! long hop (<= [`LONG_HOP_MAX_MM`] = 4 mm) whose axis turns by at most
//! [`MAX_DTHETA_DEG`] = 10°. Candidate hops are matched greedily by
//! descending weight, one hop per stroke end, with union–find cycle
//! rejection: joining two ends already in the same chain would close a
//! loop, so the hop is rejected even if both ends are free. Tracing that
//! runs into already-sewn holes is undone by [`backtrack`], and strokes
//! shorter than [`PRUNE_MIN_MM`] = 5 mm are dropped.
//!
//! CPU reference only: the doc table gives no HIP kernel for K7, so there
//! is no parity test here. Validation panics, matching the other stages.
//! Arithmetic is `f64` throughout, in millimetres.

use std::collections::{HashMap, HashSet};
use std::f64::consts::PI;

/// Maximum perpendicular error of a hop from the source end's tangent
/// line, in mm (one thread width).
pub const PERP_ERR_MM: f64 = 0.4;
/// Hop length above which the hop is "long" and direction-constrained.
pub const SHORT_HOP_MAX_MM: f64 = 1.5;
/// Maximum length of a direction-constrained hop, in mm.
pub const LONG_HOP_MAX_MM: f64 = 4.0;
/// Maximum axis turn (deg) for a long hop.
pub const MAX_DTHETA_DEG: f64 = 10.0;
/// Strokes shorter than this are pruned, in mm.
pub const PRUNE_MIN_MM: f64 = 5.0;

/// Maximum axis turn for a long hop, in radians.
pub const MAX_DTHETA_RAD: f64 = MAX_DTHETA_DEG * PI / 180.0;

/// One end of a stroke polyline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum End {
    /// First point of the polyline.
    Head,
    /// Last point of the polyline.
    Tail,
}

/// A stroke: an ordered polyline in mm coordinates (x, y), at least two
/// points. The tangent at an end is the direction of its first/last
/// segment, pointing outward from the polyline.
#[derive(Debug, Clone, PartialEq)]
pub struct Stroke {
    pub points: Vec<[f64; 2]>,
}

impl Stroke {
    /// Endpoint position for `end`.
    pub fn endpoint(&self, end: End) -> [f64; 2] {
        match end {
            End::Head => self.points[0],
            End::Tail => self.points[self.points.len() - 1],
        }
    }

    /// Outward unit tangent at `end` (angle in radians, uncanonicalised).
    pub fn tangent(&self, end: End) -> (f64, f64) {
        let d = match end {
            End::Head => sub(self.points[0], self.points[1]),
            End::Tail => sub(
                *self.points.last().unwrap(),
                self.points[self.points.len() - 2],
            ),
        };
        let n = norm(d);
        assert!(n > 0.0, "chaining: stroke end segment has zero length");
        (d[0] / n, d[1] / n)
    }

    /// Total polyline length in mm.
    pub fn length_mm(&self) -> f64 {
        self.points
            .windows(2)
            .map(|w| dist(w[0], w[1]))
            .sum()
    }
}

fn sub(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] - b[0], a[1] - b[1]]
}
fn dist(a: [f64; 2], b: [f64; 2]) -> f64 {
    norm(sub(a, b))
}
fn norm(v: [f64; 2]) -> f64 {
    (v[0] * v[0] + v[1] * v[1]).sqrt()
}

/// Validate a stroke for the chaining entry points.
fn check_stroke(s: &Stroke) {
    assert!(
        s.points.len() >= 2,
        "chaining: stroke needs at least 2 points"
    );
    assert!(
        s.points.iter().all(|p| p[0].is_finite() && p[1].is_finite()),
        "chaining: stroke points must be finite"
    );
}

/// Axis difference between two angles, folded to `[0, PI/2]` (directions
/// are 2-RoSy axes: `theta` and `theta + PI` are the same axis).
pub fn axis_angle_diff(a: f64, b: f64) -> f64 {
    let d = (a - b).rem_euclid(PI);
    if d > PI / 2.0 {
        PI - d
    } else {
        d
    }
}

/// A directed hop from end `a_end` of stroke `a` to end `b_end` of
/// stroke `b`.
///
/// Returns `Some(weight)` in `(0, 1]`, decreasing in perpendicular error,
/// hop length and axis turn, when the hop satisfies the A.5–A.7 rule:
/// `perp_err <= PERP_ERR_MM`, and either `len <= SHORT_HOP_MAX_MM` or
/// (`dtheta <= MAX_DTHETA_RAD` and `len <= LONG_HOP_MAX_MM`). Returns
/// `None` when the hop is inadmissible.
pub fn hop_weight(
    a: &Stroke,
    a_end: End,
    b: &Stroke,
    b_end: End,
) -> Option<f64> {
    check_stroke(a);
    check_stroke(b);
    assert_ne!(a.points.as_ptr(), b.points.as_ptr(), "chaining: self-hop");
    let (ux, uy) = a.tangent(a_end);
    let d = sub(b.endpoint(b_end), a.endpoint(a_end));
    let len = norm(d);
    let perp_err = (d[0] * -uy + d[1] * ux).abs();
    if perp_err > PERP_ERR_MM {
        return None;
    }
    let (vx, vy) = b.tangent(b_end);
    let dtheta = axis_angle_diff(uy.atan2(ux), vy.atan2(vx));
    if len > SHORT_HOP_MAX_MM
        && !(dtheta <= MAX_DTHETA_RAD && len <= LONG_HOP_MAX_MM)
    {
        return None;
    }
    let w = 1.0
        - 0.5 * (perp_err / PERP_ERR_MM)
        - 0.3 * (len / LONG_HOP_MAX_MM)
        - 0.2 * (dtheta / MAX_DTHETA_RAD).min(1.0);
    Some(w.clamp(0.0, 1.0))
}

/// Undirected candidate between two distinct stroke ends: admissible if
/// the hop is admissible in either direction; weight is the better of
/// the two directed weights.
pub fn candidate_weight(
    strokes: &[Stroke],
    a: usize,
    a_end: End,
    b: usize,
    b_end: End,
) -> Option<f64> {
    assert!(a != b, "chaining: candidate needs two distinct strokes");
    assert!(a < strokes.len() && b < strokes.len(), "chaining: index");
    let fwd = hop_weight(&strokes[a], a_end, &strokes[b], b_end);
    let rev = hop_weight(&strokes[b], b_end, &strokes[a], a_end);
    match (fwd, rev) {
        (Some(x), Some(y)) => Some(x.max(y)),
        (Some(x), None) => Some(x),
        (None, Some(y)) => Some(y),
        (None, None) => None,
    }
}

/// A hop candidate ready for matching, with its precomputed weight.
#[derive(Debug, Clone, PartialEq)]
pub struct HopCandidate {
    pub a: usize,
    pub a_end: End,
    pub b: usize,
    pub b_end: End,
    pub weight: f64,
}

fn find(parent: &mut [usize], mut x: usize) -> usize {
    let mut root = x;
    while parent[root] != root {
        root = parent[root];
    }
    while parent[x] != root {
        let next = parent[x];
        parent[x] = root;
        x = next;
    }
    root
}

/// Greedy max-weight matching over hop candidates: candidates are taken
/// in descending weight order (ties broken by `(a, a_end, b, b_end)`) and
/// accepted only if both ends are still free and the two strokes are in
/// different union–find sets — joining ends of one chain would close a
/// cycle, so the hop is rejected. Returns the accepted hops in the order
/// they were taken.
pub fn match_hops(candidates: &[HopCandidate], num_strokes: usize) -> Vec<HopCandidate> {
    assert!(
        candidates
            .iter()
            .all(|c| c.a < num_strokes && c.b < num_strokes && c.a != c.b),
        "chaining: candidate endpoints out of range"
    );
    let mut ordered: Vec<&HopCandidate> = candidates.iter().collect();
    ordered.sort_by(|x, y| {
        y.weight
            .total_cmp(&x.weight)
            .then((x.a, x.a_end, x.b, x.b_end).cmp(&(y.a, y.a_end, y.b, y.b_end)))
    });
    let mut parent: Vec<usize> = (0..num_strokes).collect();
    let mut used: HashSet<(usize, End)> = HashSet::new();
    let mut accepted = Vec::new();
    for c in ordered {
        if used.contains(&(c.a, c.a_end)) || used.contains(&(c.b, c.b_end)) {
            continue;
        }
        if find(&mut parent, c.a) == find(&mut parent, c.b) {
            continue; // would close a cycle
        }
        let ra = find(&mut parent, c.a);
            let rb = find(&mut parent, c.b);
            if ra == rb { continue; }
            parent[rb] = ra;
        used.insert((c.a, c.a_end));
        used.insert((c.b, c.b_end));
        accepted.push((*c).clone());
    }
    accepted
}

/// Assemble accepted hops into chains of stroke indices, in traversal
/// order. Unmatched strokes form singleton chains. Works from any member:
/// walks both directions out of `start`, then reverses the backward half
/// so the chain runs from one free end to the other.
pub fn chain_strokes(num_strokes: usize, hops: &[HopCandidate]) -> Vec<Vec<usize>> {
    let mut link: HashMap<(usize, End), (usize, End)> = HashMap::new();
    for h in hops {
        link.insert((h.a, h.a_end), (h.b, h.b_end));
        link.insert((h.b, h.b_end), (h.a, h.a_end));
    }
    let mut visited = vec![false; num_strokes];
    let mut chains = Vec::new();
    for start in 0..num_strokes {
        if visited[start] {
            continue;
        }
        let mut fwd = Vec::new();
        let mut cur = (start, End::Head);
        while let Some(&next) = link.get(&cur) {
            if visited[next.0] || next.0 == start {
                break;
            }
            fwd.push(next.0);
            cur = (next.0, other(next.1));
        }
        for &s in std::iter::once(&start).chain(fwd.iter()) {
            visited[s] = true;
        }
        let mut back = Vec::new();
        let mut cur = (start, End::Tail);
        while let Some(&next) = link.get(&cur) {
            if visited[next.0] || next.0 == start {
                break;
            }
            back.push(next.0);
            cur = (next.0, other(next.1));
        }
        for &s in &back {
            visited[s] = true;
        }
        let mut chain = back.into_iter().rev().collect::<Vec<_>>();
        chain.push(start);
        chain.extend(fwd);
        if chain.len() > 1 && chain[0] > *chain.last().unwrap() {
            chain.reverse();
        }
        chains.push(chain);
    }
    chains
}
fn other(e: End) -> End {
    match e {
        End::Head => End::Tail,
        End::Tail => End::Head,
    }
}

/// All admissible candidate hops between every pair of stroke ends.
/// Deterministic order: `(a, a_end, b, b_end)` ascending.
pub fn all_candidates(strokes: &[Stroke]) -> Vec<HopCandidate> {
    let mut out = Vec::new();
    for a in 0..strokes.len() {
        for b in (a + 1)..strokes.len() {
            for a_end in [End::Head, End::Tail] {
                for b_end in [End::Head, End::Tail] {
                    if let Some(weight) =
                        candidate_weight(strokes, a, a_end, b, b_end)
                    {
                        out.push(HopCandidate {
                            a,
                            a_end,
                            b,
                            b_end,
                            weight,
                        });
                    }
                }
            }
        }
    }
    out
}

/// Full chaining pipeline: candidates → max-weight matching → chains.
pub fn chain_all(strokes: &[Stroke]) -> Vec<Vec<usize>> {
    let hops = match_hops(&all_candidates(strokes), strokes.len());
    chain_strokes(strokes.len(), &hops)
}

/// Drop strokes shorter than `min_mm` (default [`PRUNE_MIN_MM`]); keeps
/// strokes of exactly `min_mm` ("prune < 5 mm").
pub fn prune_short(strokes: &[Stroke], min_mm: f64) -> Vec<Stroke> {
    assert!(
        min_mm.is_finite() && min_mm >= 0.0,
        "chaining: min_mm must be finite and >= 0"
    );
    strokes
        .iter()
        .filter(|s| s.length_mm() >= min_mm)
        .cloned()
        .collect()
}

/// Backtrack a traced polyline out of already-sewn holes: drop the
/// trailing run of points that satisfy `covered` (e.g. a point inside a
/// sewn hole), keeping the prefix up to the last uncovered point. If
/// every point is covered the result is empty.
pub fn backtrack(points: &[[f64; 2]], covered: impl Fn(&[f64; 2]) -> bool) -> Vec<[f64; 2]> {
    let mut keep = points.len();
    while keep > 0 && covered(&points[keep - 1]) {
        keep -= 1;
    }
    points[..keep].to_vec()
}

/// Trace streamlines through a direction field (`theta` per pixel,
/// canonicalised as in [`crate::direction_field`]) at even row spacing:
/// seed rows are `spacing_mm` apart starting at row 0, one streamline
/// per seed, stepped one pixel at a time along the local axis, choosing
/// the axis sign that continues the previous step. A streamline stops at
/// the image border or when it would revisit a pixel. Points are in mm
/// (`x * mm_per_px, y * mm_per_px`).
pub fn trace_streamlines(
    theta: &[f64],
    w: usize,
    h: usize,
    mm_per_px: f64,
    spacing_mm: f64,
) -> Vec<Stroke> {
    assert!(w > 0 && h > 0, "chaining: dimensions must be non-zero");
    assert_eq!(theta.len(), w * h, "chaining: theta length must equal w * h");
    assert!(
        mm_per_px.is_finite() && mm_per_px > 0.0,
        "chaining: mm_per_px must be finite and > 0"
    );
    assert!(
        spacing_mm.is_finite() && spacing_mm > 0.0,
        "chaining: spacing_mm must be finite and > 0"
    );
    let step = (spacing_mm / mm_per_px).round().max(1.0) as usize;
    let mut strokes = Vec::new();
    let mut y = 0usize;
    while y < h {
        strokes.push(trace_one(theta, w, h, mm_per_px, 0, y));
        y += step;
    }
    strokes.retain(|s| s.points.len() >= 2);
    strokes
}

fn trace_one(
    theta: &[f64],
    w: usize,
    h: usize,
    mm_per_px: f64,
    seed_x: usize,
    seed_y: usize,
) -> Stroke {
    // Walk both ways from the seed and join them.
    let mut forward = walk(theta, w, h, 1.0, seed_x, seed_y);
    let mut backward = walk(theta, w, h, -1.0, seed_x, seed_y);
    backward.pop(); // duplicate seed
    backward.reverse();
    backward.append(&mut forward);
    Stroke {
        points: backward
            .into_iter()
            .map(|(px, py)| [px as f64 * mm_per_px, py as f64 * mm_per_px])
            .collect(),
    }
}

fn walk(
    theta: &[f64],
    w: usize,
    h: usize,
    sign: f64,
    seed_x: usize,
    seed_y: usize,
) -> Vec<(usize, usize)> {
    let mut visited: HashSet<usize> = HashSet::new();
    let mut pts = vec![(seed_x, seed_y)];
    visited.insert(seed_y * w + seed_x);
    let mut prev_dir: Option<(f64, f64)> = None;
    loop {
        let (x, y) = *pts.last().unwrap();
        let t = theta[y * w + x];
        let mut u = (t.cos(), t.sin());
        if let Some(p) = prev_dir {
            if u.0 * p.0 + u.1 * p.1 < 0.0 {
                u = (-u.0, -u.1);
            }
        } else {
            u = (u.0 * sign, u.1 * sign);
        }
        let next = (
            ((x as f64 + u.0).round() as i64),
            ((y as f64 + u.1).round() as i64),
        );
        if next.0 < 0 || next.1 < 0 || next.0 >= w as i64 || next.1 >= h as i64 {
            break;
        }
        let (nx, ny) = (next.0 as usize, next.1 as usize);
        if !visited.insert(ny * w + nx) {
            break;
        }
        prev_dir = Some(u);
        pts.push((nx, ny));
    }
    pts
}
