//! EM-02: scale-normalised ridge detection (Lindeberg 1998; Steger 1998).
//!
//! Gaussian scale space `L(·; t)`, `t = σ²`, computed with separable
//! Gaussian-derivative kernels (CPU reference). In the local gradient
//! frame (`p` across, `q` along the ridge) a ridge point satisfies
//! `L_p = 0` and `L_pp ≠ 0` (negative bright, positive dark), located
//! sub-pixel by the 1-D Taylor offset `δ = -L_p / L_pp`. The
//! γ-normalised strength is `R_γ = t^{2γ} (L_pp - L_qq)²` with
//! `γ = 3/4`, i.e. `σ³ (L_pp - L_qq)²`; the selected scale is the
//! discrete maximum of `R_γ` over `scales`. Contrast is
//! `L(ridge) - ½(L(flank₁) + L(flank₂))` sampled at `±2σ` along `p`
//! from the smoothed image at the selected scale.
//!
//! [`link_ridge_points`] chains surviving points by 8-neighbourhood,
//! preferring neighbours whose ridge axis (`dir`) agrees with the
//! current point's. Plain functions, no hidden state, `f64` throughout.

/// Normalisation exponent of the Lindeberg ridge strength.
pub const GAMMA: f64 = 0.75;
/// Flank distance for contrast, in multiples of the selected `σ`.
pub const CONTRAST_FLANK_SIGMAS: f64 = 2.0;
/// Maximum |Steger offset| (px) for a detection to belong to this pixel.
pub const MAX_OFFSET_PX: f64 = 0.5;

/// Row-major grayscale image in L* units.
#[derive(Clone, Debug, PartialEq)]
pub struct GrayImage {
    pub width: usize,
    pub height: usize,
    pub data: Vec<f64>,
}

impl GrayImage {
    pub fn new(width: usize, height: usize, data: Vec<f64>) -> GrayImage {
        assert!(width > 0 && height > 0, "GrayImage: dimensions must be positive");
        assert_eq!(data.len(), width * height, "GrayImage: data length must equal width * height");
        assert!(data.iter().all(|v| v.is_finite()), "GrayImage: data must be finite");
        GrayImage { width, height, data }
    }

    pub fn filled(width: usize, height: usize, value: f64) -> GrayImage {
        GrayImage::new(width, height, vec![value; width * height])
    }

    pub fn at(&self, x: usize, y: usize) -> f64 {
        self.data[y * self.width + x]
    }
}

/// One sub-pixel ridge detection.
#[derive(Clone, Debug, PartialEq)]
pub struct RidgePoint {
    pub x: f64,
    pub y: f64,
    pub scale: f64,
    pub strength: f64,
    pub contrast: f64,
    pub dir: f64,
}

/// A chain of ridge points ordered along the ridge.
#[derive(Clone, Debug, PartialEq)]
pub struct Polyline {
    pub points: Vec<RidgePoint>,
}

impl Polyline {
    pub fn length_px(&self) -> f64 {
        self.points.windows(2).map(|w| (w[1].x - w[0].x).hypot(w[1].y - w[0].y)).sum()
    }
}

/// Detect ridges with no contrast threshold.
pub fn scale_space_ridges(img: &GrayImage, scales: &[f64], min_strength: f64) -> Vec<RidgePoint> {
    scale_space_ridges_filtered(img, scales, min_strength, 0.0)
}

/// Detect ridges, keeping only points with `|contrast| >= min_contrast`.
pub fn scale_space_ridges_filtered(
    img: &GrayImage,
    scales: &[f64],
    min_strength: f64,
    min_contrast: f64,
) -> Vec<RidgePoint> {
    assert!(!scales.is_empty(), "scale_space_ridges: scales must be non-empty");
    assert!(
        scales.iter().all(|s| s.is_finite() && *s > 0.0),
        "scale_space_ridges: scales must be positive and finite"
    );
    assert!(min_strength.is_finite() && min_strength >= 0.0, "scale_space_ridges: min_strength must be >= 0");
    assert!(min_contrast.is_finite() && min_contrast >= 0.0, "scale_space_ridges: min_contrast must be >= 0");

    let mut sorted: Vec<f64> = scales.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    sorted.dedup_by(|a, b| *a == *b);

    let (w, h) = (img.width, img.height);
    let mut best: Vec<Option<(f64, RidgePoint)>> = vec![None; w * h];

    for &sigma in &sorted {
        let (lx, ly, lxx, lyy, lxy, ls) = derivatives_at(img, sigma);
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let (gx, gy) = (lx[i], ly[i]);
                let g = (gx * gx + gy * gy).sqrt();
                if !(g > 1e-12) {
                    continue;
                }
                let (px, py) = (gx / g, gy / g);
                let (qx, qy) = (-py, px);
                let lpp = px * px * lxx[i] + 2.0 * px * py * lxy[i] + py * py * lyy[i];
                if lpp.abs() < 1e-12 {
                    continue;
                }
                let lqq = qx * qx * lxx[i] + 2.0 * qx * qy * lxy[i] + qy * qy * lyy[i];
                let offset = -g / lpp;
                if offset.abs() > MAX_OFFSET_PX {
                    continue;
                }
                if !is_local_max_along_p(&lxx, &lyy, &lxy, i, w, h, px, py, lpp) {
                    continue;
                }
                let t = sigma * sigma;
                let strength = t.powf(2.0 * GAMMA) * (lpp - lqq).powi(2);
                if strength < min_strength {
                    continue;
                }
                if let Some((prev, _)) = &best[i] {
                    if strength <= *prev {
                        continue;
                    }
                }
                let cx = x as f64 + offset * px;
                let cy = y as f64 + offset * py;
                let contrast = contrast_at(&ls, w, h, cx, cy, px, py, sigma);
                if contrast.abs() < min_contrast {
                    continue;
                }
                let mut dir = qy.atan2(qx);
                if dir < 0.0 {
                    dir += std::f64::consts::PI;
                }
                best[i] = Some((
                    strength,
                    RidgePoint { x: cx, y: cy, scale: sigma, strength, contrast, dir },
                ));
            }
        }
    }

    best.into_iter().flatten().map(|(_, p)| p).collect()
}

/// Chain ridge points into polylines. Returns only chains of ≥ 2 points.
pub fn link_ridge_points(points: &[RidgePoint]) -> Vec<Polyline> {
    if points.len() < 2 {
        return Vec::new();
    }
    let mut cells: Vec<Option<RidgePoint>> = Vec::new();
    let mut index_of: std::collections::HashMap<(i64, i64), usize> = std::collections::HashMap::new();
    for p in points {
        let key = (p.x.round() as i64, p.y.round() as i64);
        match index_of.get(&key) {
            Some(&idx) if cells[idx].as_ref().map(|q: &RidgePoint| q.strength >= p.strength).unwrap_or(false) => {}
            Some(&idx) => cells[idx] = Some(p.clone()),
            None => {
                index_of.insert(key, cells.len());
                cells.push(Some(p.clone()));
            }
        }
    }
    let mut used = vec![false; cells.len()];
    let mut order: Vec<usize> = (0..cells.len()).collect();
    order.sort_by(|&a, &b| {
        cells[b].as_ref().unwrap().strength.partial_cmp(&cells[a].as_ref().unwrap().strength).unwrap()
    });
    const DIRS: [(i64, i64); 8] = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)];
    let pi = std::f64::consts::PI;

    let mut out: Vec<Polyline> = Vec::new();
    for &start in &order {
        if used[start] {
            continue;
        }
        let mut chain = vec![start];
        used[start] = true;
        for reverse in [false, true] {
            let mut cur = start;
            loop {
                let cur_pt = cells[cur].as_ref().unwrap();
                let (cx, cy) = (cur_pt.x.round() as i64, cur_pt.y.round() as i64);
                let mut best_next: Option<usize> = None;
                let mut best_score = f64::INFINITY;
                for &(dx, dy) in &DIRS {
                    let Some(&idx) = index_of.get(&(cx + dx, cy + dy)) else { continue };
                    if used[idx] {
                        continue;
                    }
                    let cand = cells[idx].as_ref().unwrap();
                    let mut d = (cand.dir - cur_pt.dir).abs() % pi;
                    if d > pi / 2.0 {
                        d = pi - d;
                    }
                    if d > pi / 4.0 {
                        continue;
                    }
                    let step = ((cand.x - cur_pt.x).hypot(cand.y - cur_pt.y)).max(1e-9);
                    let score = d / (pi / 4.0) - 0.01 * (cand.strength / (cur_pt.strength + 1.0)).min(1.0) + 0.001 * step;
                    if score < best_score {
                        best_score = score;
                        best_next = Some(idx);
                    }
                }
                let Some(next) = best_next else { break };
                used[next] = true;
                if reverse {
                    chain.insert(0, next);
                } else {
                    chain.push(next);
                }
                cur = next;
            }
        }
        if chain.len() >= 2 {
            out.push(Polyline {
                points: chain.into_iter().map(|i| cells[i].clone().unwrap()).collect(),
            });
        }
    }
    out
}

// --- internals ---------------------------------------------------------

/// (Lx, Ly, Lxx, Lyy, Lxy, L) at one scale.
fn derivatives_at(img: &GrayImage, sigma: f64) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let (g, d1, d2) = kernels(sigma);
    let (w, h) = (img.width, img.height);
    let tmp = |kx: &[f64], ky: &[f64]| -> Vec<f64> {
        let rows = convolve_axis(&img.data, w, h, kx, true);
        convolve_axis(&rows, w, h, ky, false)
    };
    (tmp(&d1, &g), tmp(&g, &d1), tmp(&d2, &g), tmp(&g, &d2), tmp(&d1, &d1), tmp(&g, &g))
}

fn kernels(sigma: f64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let radius = (3.0 * sigma).ceil().max(2.0) as usize;
    let mut raw = Vec::with_capacity(2 * radius + 1);
    for k in -(radius as isize)..=(radius as isize) {
        raw.push((-(k as f64).powi(2) / (2.0 * sigma * sigma)).exp());
    }
    let sum: f64 = raw.iter().sum();
    let g: Vec<f64> = raw.iter().map(|&v| v / sum).collect();
    // Kernel is sampled at offset `off` (convolve_axis reads src[x+off]),
    // so it must hold g'(-off) = +(off/σ²)·g(off) — g' is odd.
    let d1: Vec<f64> = raw
        .iter()
        .enumerate()
        .map(|(j, &v)| ((j as isize - radius as isize) as f64) / (sigma * sigma) * (v / sum))
        .collect();
    let d2: Vec<f64> = raw
        .iter()
        .enumerate()
        .map(|(j, &v)| (((j as isize - radius as isize) as f64).powi(2) / (sigma.powi(4)) - 1.0 / (sigma * sigma)) * (v / sum))
        .collect();
    (g, d1, d2)
}

/// Separable convolution along one axis; out-of-range samples clamp to the edge.
fn convolve_axis(src: &[f64], w: usize, h: usize, kernel: &[f64], along_x: bool) -> Vec<f64> {
    let radius = kernel.len() / 2;
    let mut out = vec![0.0; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0;
            for (j, &k) in kernel.iter().enumerate() {
                let off = j as isize - radius as isize;
                let (sx, sy) = if along_x {
                    ((x as isize + off).clamp(0, w as isize - 1) as usize, y)
                } else {
                    (x, (y as isize + off).clamp(0, h as isize - 1) as usize)
                };
                acc += k * src[sy * w + sx];
            }
            out[y * w + x] = acc;
        }
    }
    out
}

/// Non-maximum suppression on |L_pp| along the gradient axis: a
/// candidate must not be strictly weaker than either neighbour one
/// pixel along ±p. (Sub-pixel NMS by |δ| ≤ ½ is enforced by the caller.)
fn is_local_max_along_p(
    lxx: &[f64],
    lyy: &[f64],
    lxy: &[f64],
    i: usize,
    w: usize,
    h: usize,
    px: f64,
    py: f64,
    lpp: f64,
) -> bool {
    let (x, y) = (i % w, i / w);
    for sign in [-1.0f64, 1.0] {
        let nx = (x as f64 + sign * px).round().clamp(0.0, (w - 1) as f64) as usize;
        let ny = (y as f64 + sign * py).round().clamp(0.0, (h - 1) as f64) as usize;
        if nx == x && ny == y {
            continue;
        }
        let j = ny * w + nx;
        let nlpp = px * px * lxx[j] + 2.0 * px * py * lxy[j] + py * py * lyy[j];
        // Direction is per-pixel; using the same frame is the standard
        // approximation for a one-pixel NMS step.
        if nlpp.abs() > lpp.abs() {
            return false;
        }
    }
    true
}

fn contrast_at(ls: &[f64], w: usize, h: usize, cx: f64, cy: f64, px: f64, py: f64, sigma: f64) -> f64 {
    let d = CONTRAST_FLANK_SIGMAS * sigma;
    let centre = sample_bilinear(ls, w, h, cx, cy);
    let f1 = sample_bilinear(ls, w, h, cx + d * px, cy + d * py);
    let f2 = sample_bilinear(ls, w, h, cx - d * px, cy - d * py);
    centre - 0.5 * (f1 + f2)
}

fn sample_bilinear(v: &[f64], w: usize, h: usize, x: f64, y: f64) -> f64 {
    let x0 = x.floor().clamp(0.0, (w - 1) as f64) as usize;
    let y0 = y.floor().clamp(0.0, (h - 1) as f64) as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = (x - x0 as f64).clamp(0.0, 1.0);
    let fy = (y - y0 as f64).clamp(0.0, 1.0);
    let a = v[y0 * w + x0];
    let b = v[y0 * w + x1];
    let c = v[y1 * w + x0];
    let d = v[y1 * w + x1];
    (1.0 - fx) * (1.0 - fy) * a + fx * (1.0 - fy) * b + (1.0 - fx) * fy * c + fx * fy * d
}
