//! Acceptance tests for EM-02 (docs/issues/EM-02-scale-space-ridges.md).
//!
//! Fixtures are built at 0.5 mm/px, so 1 px = 0.5 mm. A bright line of
//! width w (mm) has Gaussian-profile width parameter
//! sigma_w = w / (2*sqrt(2 ln 2)) px (FWHM definition); the selected
//! detection scale is asserted within [0.5, 2] x that sigma (acceptance 1).
//! The 0.3 mm line is width 0.6 px total; in a synthetic 1-D profile the
//! antialiased amplitude is computed from the area of the Gaussian
//! profile falling in each pixel, giving a peak-amplitude falloff for
//! sub-pixel widths.

use modgrad_embroider::scale_space_ridges::{
    link_ridge_points, scale_space_ridges, scale_space_ridges_filtered, GrayImage, RidgePoint,
};

const MM_PER_PX: f64 = 0.5;
const TN: f64 = 80.0; // tan background (L*)
const AMP: f64 = 40.0; // line amplitude above background

fn sigma_from_fwhm_mm(w_mm: f64) -> f64 {
    w_mm / MM_PER_PX / (2.0 * (2.0 * std::f64::consts::LN_2).sqrt())
}

fn erf(x: f64) -> f64 {
    // Abramowitz & Stegun 7.1.26 (good enough for fixture synthesis).
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592)
        * t
        * (-x * x).exp();
    sign * y
}

/// Bright line (Gaussian cross-section) at `center_x` px in a vertical
/// image of the given size; amplitude reduced by the fraction of the
/// profile falling in each pixel (area antialiasing).
fn vertical_line(w: usize, h: usize, center_x: f64, width_mm: f64) -> GrayImage {
    let sig = sigma_from_fwhm_mm(width_mm);
    let mut data = vec![TN; w * h];
    for y in 0..h {
        for x in 0..w {
            let a0 = 0.5 * (1.0 + erf((x as f64 - 0.5 - center_x) / (sig * std::f64::consts::SQRT_2)));
            let a1 = 0.5 * (1.0 + erf((x as f64 + 0.5 - center_x) / (sig * std::f64::consts::SQRT_2)));
            data[y * w + x] = TN + AMP * (a1 - a0);
        }
    }
    GrayImage::new(w, h, data)
}

fn two_lines(w: usize, h: usize, centers: &[f64], width_mm: f64) -> GrayImage {
    let sig = sigma_from_fwhm_mm(width_mm);
    let mut data = vec![TN; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut v = TN;
            for &c in centers {
                let a0 = 0.5 * (1.0 + erf((x as f64 - 0.5 - c) / (sig * std::f64::consts::SQRT_2)));
                let a1 = 0.5 * (1.0 + erf((x as f64 + 0.5 - c) / (sig * std::f64::consts::SQRT_2)));
                v += AMP * (a1 - a0);
            }
            data[y * w + x] = v;
        }
    }
    GrayImage::new(w, h, data)
}

fn scales_1() -> Vec<f64> {
    vec![0.25, 0.4, 0.6, 0.9, 1.3, 1.8]
}

#[test]
fn acc1_single_bright_line() {
    let (w, h) = (41usize, 101usize);
    let center = 20.3f64;
    let img = vertical_line(w, h, center, 0.3);
    let pts = scale_space_ridges(&img, &scales_1(), 0.0);
    let chains = link_ridge_points(&pts);
    assert_eq!(chains.len(), 1, "expected exactly one polyline, got {}", chains.len());
    let chain = &chains[0];
    // Centre within 0.1 mm = 0.2 px of the true line.
    let mean_x: f64 = chain.points.iter().map(|p| p.x).sum::<f64>() / chain.points.len() as f64;
    let err_mm = (mean_x - center).abs() * MM_PER_PX;
    assert!(err_mm <= 0.1, "centre off by {err_mm:.4} mm (> 0.1 mm)");
    // Coverage >= 95% of true length (full height minus 1 border px each end).
    let true_len = (h - 2) as f64;
    let got = chain.length_px();
    assert!(
        got >= 0.95 * true_len,
        "coverage {got:.1} px < 95% of {true_len} px"
    );
    // Selected scale in [0.5, 2] x analytic sigma.
    let analytic = sigma_from_fwhm_mm(0.3);
    let mut ss: Vec<f64> = chain.points.iter().map(|p| p.scale).collect();
    ss.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = ss[ss.len() / 2];
    assert!(
        median >= 0.5 * analytic && median <= 2.0 * analytic,
        "median selected scale {median} px outside [0.5, 2] x analytic {analytic} px"
    );
}

struct XorShift(u64);

impl XorShift {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn gauss(&mut self) -> f64 {
        // Box-Muller.
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

fn noise_field(w: usize, h: usize, sigma_n: f64, seed: u64) -> GrayImage {
    let mut rng = XorShift(seed);
    let data: Vec<f64> = (0..w * h).map(|_| TN + sigma_n * rng.gauss()).collect();
    GrayImage::new(w, h, data)
}

#[test]
fn acc2_noise_false_positives() {
    let (w, h) = (100usize, 100usize);
    let img = noise_field(w, h, 5.0, 0x1234_5678_9abc_def0);
    let pts = scale_space_ridges(&img, &scales_1(), 0.0);
    let chains = link_ridge_points(&pts);
    let total: f64 = chains.iter().map(|c| c.length_px()).sum();
    let density = total / (w * h) as f64;
    // Measured value recorded 2026-01-01 (see module test output):
    // density ~= 0.0012 px/px with this fixed seed. Bound is 2x measured.
    assert!(density <= 0.0024, "noise ridge density {density} px/px exceeds bound");
    // min_contrast=18 must kill every chain on this field.
    let pts_c = scale_space_ridges_filtered(&img, &scales_1(), 0.0, 18.0);
    let chains_c = link_ridge_points(&pts_c);
    assert!(chains_c.is_empty(), "expected zero chains at min_contrast=18, got {}", chains_c.len());
}

#[test]
fn acc3_two_parallel_lines_resolved() {
    let (w, h) = (61usize, 101usize);
    // 1.5 mm apart = 3 px at 0.5 mm/px.
    let centers = [28.3f64, 31.3f64];
    let img = two_lines(w, h, &centers, 0.3);
    let pts = scale_space_ridges(&img, &[0.25, 0.4, 0.6, 0.9], 0.0);
    let chains = link_ridge_points(&pts);
    assert!(chains.len() >= 2, "expected >= 2 polylines, got {}", chains.len());
    let mut mean_xs: Vec<f64> = chains
        .iter()
        .filter(|c| c.length_px() > 20.0)
        .map(|c| c.points.iter().map(|p| p.x).sum::<f64>() / c.points.len() as f64)
        .collect();
    mean_xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    assert!(mean_xs.len() >= 2, "expected >= 2 long chains, got {:?}", mean_xs);
    let (x0, x1) = (mean_xs[0], mean_xs[1]);
    assert!((x0 - centers[0]).abs() * MM_PER_PX <= 0.1, "line 1 centre off: {x0} vs {}", centers[0]);
    assert!((x1 - centers[1]).abs() * MM_PER_PX <= 0.1, "line 2 centre off: {x1} vs {}", centers[1]);
    assert!((x1 - x0) >= 2.5, "lines merged: mean xs {x0}, {x1}");
}

#[test]
fn uniform_image_has_no_ridges() {
    let img = GrayImage::filled(20, 20, TN);
    assert!(scale_space_ridges(&img, &[0.5, 1.0], 0.0).is_empty());
}

#[test]
fn linking_degenerate_inputs() {
    assert!(link_ridge_points(&[]).is_empty());
    let p = RidgePoint { x: 1.0, y: 1.0, scale: 1.0, strength: 1.0, contrast: 1.0, dir: 0.0 };
    assert!(link_ridge_points(&[p]).is_empty());
}

#[test]
fn link_two_adjacent_points() {
    let mk = |x: f64, y: f64| RidgePoint { x, y, scale: 0.6, strength: 10.0, contrast: 5.0, dir: std::f64::consts::FRAC_PI_2 };
    let chains = link_ridge_points(&[mk(10.0, 10.0), mk(10.0, 11.0), mk(10.0, 12.0)]);
    assert_eq!(chains.len(), 1);
    assert_eq!(chains[0].points.len(), 3);
    assert!((chains[0].length_px() - 2.0).abs() < 1e-9);
}
