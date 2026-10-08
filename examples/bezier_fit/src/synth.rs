//! Synthetic data generator for boundary-curve fitting.
//!
//! Generates random closed smooth shapes and rasterizes their FILLED
//! interior to an [H×W] f32 mask. No external ML, no hand labeling.
//!
//! Pipeline:
//!   1. Sample `N` boundary anchor points around a perturbed circle
//!      (radius jittered per anchor, small angular jitter). The anchors
//!      are kept in canonical order (angle 0 → 2π) so the regression
//!      target is a FIXED ORDERED point set — this is what lets us skip
//!      Hungarian/set-matching (which modgrad lacks).
//!   2. Build a smooth closed curve through the anchors with a
//!      Catmull-Rom → cubic-Bezier conversion, sample it into a dense
//!      polygon.
//!   3. Scanline (even-odd) fill the polygon into the mask.
//!
//! Returns `(mask [H*W] f32 in {0,1}, anchors [2N] f32 in [0,1])`.
//! The anchors ARE the regression target: N ordered boundary control
//! points (x,y) that fully determine the mask.

/// Tiny deterministic RNG (xorshift64*). Pure Rust, reproducible.
pub struct Rng(pub u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        // avoid the zero fixed-point
        Rng(seed ^ 0x9E3779B97F4A7C15)
    }
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }
    /// Uniform f32 in [0,1).
    #[inline]
    pub fn f01(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
    /// Uniform f32 in [lo,hi).
    #[inline]
    pub fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.f01()
    }
}

/// Number of boundary control points (anchors) per shape.
pub const N_CTRL: usize = 8;

/// One synthetic example.
pub struct Sample {
    /// Filled mask, row-major [H*W], values 0.0 or 1.0.
    pub mask: Vec<f32>,
    /// Ground-truth anchors, flattened [x0,y0,x1,y1,...] length 2*N_CTRL,
    /// normalized to [0,1].
    pub ctrl: Vec<f32>,
}

/// Generate the N ordered anchor points (normalized [0,1]) for one shape.
fn gen_anchors(rng: &mut Rng) -> Vec<(f32, f32)> {
    let cx = 0.5;
    let cy = 0.5;
    let base_r = rng.range(0.24, 0.34);
    // Per-shape "lumpiness": how much each anchor's radius deviates.
    let lump = rng.range(0.02, 0.12);
    let mut pts = Vec::with_capacity(N_CTRL);
    for k in 0..N_CTRL {
        // Canonical angular slot + small jitter that never reorders anchors.
        let slot = 2.0 * std::f32::consts::PI * (k as f32) / (N_CTRL as f32);
        let jitter = rng.range(-0.35, 0.35) * (std::f32::consts::PI / N_CTRL as f32);
        let ang = slot + jitter;
        let r = base_r * (1.0 + rng.range(-lump, lump) / base_r.max(1e-3));
        let r = r.clamp(0.10, 0.44);
        let x = (cx + r * ang.cos()).clamp(0.02, 0.98);
        let y = (cy + r * ang.sin()).clamp(0.02, 0.98);
        pts.push((x, y));
    }
    pts
}

/// Catmull-Rom → cubic-Bezier, sample the closed curve into a dense polygon.
fn sample_closed_curve(pts: &[(f32, f32)], samples_per_seg: usize) -> Vec<(f32, f32)> {
    let n = pts.len();
    let mut poly = Vec::with_capacity(n * samples_per_seg);
    for i in 0..n {
        let p0 = pts[(i + n - 1) % n];
        let p1 = pts[i];
        let p2 = pts[(i + 1) % n];
        let p3 = pts[(i + 2) % n];
        // Catmull-Rom control handles for the p1→p2 segment.
        let c1 = (p1.0 + (p2.0 - p0.0) / 6.0, p1.1 + (p2.1 - p0.1) / 6.0);
        let c2 = (p2.0 - (p3.0 - p1.0) / 6.0, p2.1 - (p3.1 - p1.1) / 6.0);
        for s in 0..samples_per_seg {
            let t = s as f32 / samples_per_seg as f32;
            let u = 1.0 - t;
            // Cubic Bezier B(t) with control points p1, c1, c2, p2.
            let b0 = u * u * u;
            let b1 = 3.0 * u * u * t;
            let b2 = 3.0 * u * t * t;
            let b3 = t * t * t;
            let x = b0 * p1.0 + b1 * c1.0 + b2 * c2.0 + b3 * p2.0;
            let y = b0 * p1.1 + b1 * c1.1 + b2 * c2.1 + b3 * p2.1;
            poly.push((x, y));
        }
    }
    poly
}

/// Scanline even-odd fill of a closed polygon (normalized coords) into a mask.
/// Shared by the synthetic generator and the real-glyph data-prep binary.
pub fn rasterize_fill(poly: &[(f32, f32)], h: usize, w: usize) -> Vec<f32> {
    let mut mask = vec![0.0f32; h * w];
    let np = poly.len();
    for row in 0..h {
        // Sample at pixel-center y.
        let py = (row as f32 + 0.5) / h as f32;
        // Collect x-crossings of the polygon with this scanline.
        let mut xs: Vec<f32> = Vec::new();
        for i in 0..np {
            let (x0, y0) = poly[i];
            let (x1, y1) = poly[(i + 1) % np];
            // Does edge straddle py? (half-open to avoid double-counting vertices)
            let (ya, yb, xa, xb) = if y0 <= y1 { (y0, y1, x0, x1) } else { (y1, y0, x1, x0) };
            if py >= ya && py < yb {
                let t = (py - ya) / (yb - ya);
                xs.push(xa + t * (xb - xa));
            }
        }
        xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        // Fill between consecutive crossing pairs.
        let mut i = 0;
        while i + 1 < xs.len() {
            let xl = xs[i] * w as f32;
            let xr = xs[i + 1] * w as f32;
            let cl = xl.ceil().max(0.0) as usize;
            let cr = (xr.floor() as i64).min(w as i64 - 1);
            let mut col = cl;
            while (col as i64) <= cr {
                mask[row * w + col] = 1.0;
                col += 1;
            }
            i += 2;
        }
    }
    mask
}

/// Generate one synthetic sample.
pub fn gen_sample(rng: &mut Rng, h: usize, w: usize) -> Sample {
    let anchors = gen_anchors(rng);
    let poly = sample_closed_curve(&anchors, 24);
    let mask = rasterize_fill(&poly, h, w);
    let mut ctrl = Vec::with_capacity(2 * N_CTRL);
    for (x, y) in &anchors {
        ctrl.push(*x);
        ctrl.push(*y);
    }
    Sample { mask, ctrl }
}

/// ASCII-dump a mask to stdout (for visual verification).
pub fn dump_ascii(mask: &[f32], h: usize, w: usize, ctrl: &[f32]) {
    // Downsample to ~40 cols for terminal.
    let cols = 40usize.min(w);
    let rows = 20usize.min(h);
    // Mark anchor cells.
    let mut marks = vec![false; rows * cols];
    let mut k = 0;
    while k + 1 < ctrl.len() {
        let ax = (ctrl[k] * cols as f32) as usize;
        let ay = (ctrl[k + 1] * rows as f32) as usize;
        if ax < cols && ay < rows {
            marks[ay * cols + ax] = true;
        }
        k += 2;
    }
    for r in 0..rows {
        let sy = r * h / rows;
        let mut line = String::with_capacity(cols);
        for c in 0..cols {
            let sx = c * w / cols;
            let ch = if marks[r * cols + c] {
                '+'
            } else if mask[sy * w + sx] > 0.5 {
                '#'
            } else {
                '.'
            };
            line.push(ch);
        }
        println!("{line}");
    }
}

/// Write a mask as a binary PGM (P5) for external visual inspection.
pub fn write_pgm(path: &str, mask: &[f32], h: usize, w: usize) -> std::io::Result<()> {
    use std::io::Write;
    let mut f = std::fs::File::create(path)?;
    write!(f, "P5\n{w} {h}\n255\n")?;
    let bytes: Vec<u8> = mask.iter().map(|&v| (v.clamp(0.0, 1.0) * 255.0) as u8).collect();
    f.write_all(&bytes)?;
    Ok(())
}
