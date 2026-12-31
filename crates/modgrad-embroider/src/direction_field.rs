//! K5: direction field (paper §3.3, Appendix A.4).
//!
//! The minor eigenvector of the structure tensor is a *direction*, not a
//! vector: `theta` and `theta + PI` are the same axis. Averaging angles
//! directly therefore breaks on opposite tangents (e.g. `0` and `PI`
//! average to `PI/2`, perpendicular to both). Instead each axis is lifted
//! to its 2-RoSy (double-angle) representation
//!
//! ```text
//! (cos(2*theta), sin(2*theta))
//! ```
//!
//! where `theta` and `theta + PI` map to the *same* unit vector, so they
//! reinforce rather than cancel. The field is smoothed by a Gaussian of
//! scale [`SIGMA_D_MM`] = 0.5 mm in doubled-angle space, renormalised,
//! and mapped back with `theta = 0.5 * atan2(sin, cos)`, canonicalised to
//! `[-PI/2, PI/2)`. The magnitude of the (unit-weighted) mean, in
//! `[0, 1]`, is the field's coherence: `1` when all neighbours agree on
//! one axis, `0` when they cancel (e.g. two perpendicular axes).
//!
//! Depth prior (optional): when `depth` is supplied, each Gaussian tap is
//! additionally weighted by `exp(-(d_i - d_j)^2 / (2*sigma^2))`, so
//! smoothing does not leak directions across a depth discontinuity —
//! the two sides of a border keep their own axis (border ownership).
//! Without a depth prior the smoothing is plain 2-RoSy Gaussian.
//
//! Arithmetic is `f64` throughout, matching the other CPU references.

use std::f64::consts::PI;

/// Smoothing scale for the direction field, in millimetres (doc table).
pub const SIGMA_D_MM: f64 = 0.5;

/// A smoothed 2-RoSy direction field.
///
/// `theta` holds per-pixel axis angles canonicalised to `[-PI/2, PI/2)`;
/// `coherence` holds the magnitude of the doubled-angle mean, in `[0, 1]`.
#[derive(Debug, Clone, PartialEq)]
pub struct DirectionField {
    /// Per-pixel axis angle in `[-PI/2, PI/2)`, row-major.
    pub theta: Vec<f64>,
    /// Per-pixel coherence in `[0, 1]`, row-major.
    pub coherence: Vec<f64>,
    pub width: usize,
    pub height: usize,
}

/// Wrap `theta` into the canonical axis range `[-PI/2, PI/2)`.
pub fn canonicalize_theta(theta: f64) -> f64 {
    ((theta + PI / 2.0).rem_euclid(PI)) - PI / 2.0
}

/// Lift an axis angle to its 2-RoSy unit vector `(cos 2t, sin 2t)`.
/// `theta` and `theta + PI` give (up to rounding) the same vector.
pub fn rosy2_vector(theta: f64) -> (f64, f64) {
    let (s, c) = (2.0 * theta).sin_cos();
    (c, s)
}

/// Recover an axis angle from a doubled-angle vector `(c, s)`.
/// Returns `0.0` for the zero vector (undefined axis); the result is
/// canonicalised to `[-PI/2, PI/2)`.
pub fn rosy2_to_theta(c: f64, s: f64) -> f64 {
    if c == 0.0 && s == 0.0 {
        return 0.0;
    }
    canonicalize_theta(0.5 * s.atan2(c))
}

/// Weighted 2-RoSy mean of `(weight, theta)` samples.
///
/// Returns `(theta, coherence)` with `theta` canonicalised and coherence
/// the magnitude of the weighted mean of unit doubled vectors. When the
/// mean magnitude is (numerically) zero the axis is undefined; the
/// fallback is the first sample's canonicalised angle, and coherence `0`.
/// Empty input yields `(0.0, 0.0)`.
pub fn weighted_2rosy_mean(samples: &[(f64, f64)]) -> (f64, f64) {
    let mut c = 0.0;
    let mut s = 0.0;
    let mut wsum = 0.0;
    for &(w, theta) in samples {
        if w == 0.0 {
            continue;
        }
        let (cc, ss) = rosy2_vector(theta);
        c += w * cc;
        s += w * ss;
        wsum += w;
    }
    if wsum <= 0.0 {
        return (0.0, 0.0);
    }
    let (c, s) = (c / wsum, s / wsum);
    let coherence = c.hypot(s);
    if coherence < 1e-12 {
        let fallback = samples
            .iter()
            .find(|&&(w, _)| w > 0.0)
            .map(|&(_, t)| canonicalize_theta(t))
            .unwrap_or(0.0);
        return (fallback, 0.0);
    }
    (rosy2_to_theta(c, s), coherence)
}

fn check_inputs(theta: &[f64], w: usize, h: usize, mm_per_px: f64, what: &str) {
    assert!(
        w > 0 && h > 0,
        "direction_field: dimensions must be non-zero"
    );
    assert_eq!(
        theta.len(),
        w * h,
        "direction_field: {what} length must equal w * h"
    );
    assert!(
        mm_per_px.is_finite() && mm_per_px > 0.0,
        "direction_field: mm_per_px must be finite and > 0"
    );
    assert!(
        theta.iter().all(|t| t.is_finite()),
        "direction_field: theta must be finite"
    );
}

/// Smooth `theta` (per-pixel minor-eigenvector angles, any range) into a
/// 2-RoSy direction field with Gaussian scale [`SIGMA_D_MM`].
pub fn direction_field(theta: &[f64], w: usize, h: usize, mm_per_px: f64) -> DirectionField {
    direction_field_impl(theta, None, 0.0, w, h, mm_per_px)
}

/// As [`direction_field`], but with an optional depth prior: Gaussian
/// taps across a depth discontinuity are down-weighted by
/// `exp(-(d_i - d_j)^2 / (2*depth_sigma^2))`, so each side of a border
/// keeps its own axis. `depth_sigma` is in the units of `depth`.
pub fn direction_field_with_depth(
    theta: &[f64],
    depth: Option<&[f64]>,
    depth_sigma: f64,
    w: usize,
    h: usize,
    mm_per_px: f64,
) -> DirectionField {
    direction_field_impl(theta, depth, depth_sigma, w, h, mm_per_px)
}

fn direction_field_impl(
    theta: &[f64],
    depth: Option<&[f64]>,
    depth_sigma: f64,
    w: usize,
    h: usize,
    mm_per_px: f64,
) -> DirectionField {
    check_inputs(theta, w, h, mm_per_px, "theta");
    if let Some(d) = depth {
        assert_eq!(
            d.len(),
            w * h,
            "direction_field: depth length must equal w * h"
        );
        assert!(
            depth_sigma.is_finite() && depth_sigma > 0.0,
            "direction_field: depth_sigma must be finite and > 0"
        );
        assert!(
            d.iter().all(|v| v.is_finite()),
            "direction_field: depth must be finite"
        );
    }

    // Gaussian kernel of radius ceil(3 * sigma_px); weights clipped at the
    // borders and renormalised by the accumulated weight, so border
    // pixels are not dimmed.
    let sigma_px = SIGMA_D_MM / mm_per_px;
    let radius = ((3.0 * sigma_px).ceil() as usize).max(1);
    let kernel: Vec<f64> = (0..=radius)
        .map(|k| (-(k as f64).powi(2) / (2.0 * sigma_px * sigma_px)).exp())
        .collect();

    let mut out_theta = Vec::with_capacity(w * h);
    let mut coherence = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            // Accumulate the doubled-angle mean directly (equivalent to
            // weighted_2rosy_mean on a 2-D neighbourhood).
            let mut c = 0.0f64;
            let mut s = 0.0f64;
            let mut wsum = 0.0f64;
            for dy in -(radius as isize)..=(radius as isize) {
                let ny = y as isize + dy;
                if ny < 0 || ny as usize >= h {
                    continue;
                }
                for dx in -(radius as isize)..=(radius as isize) {
                    let nx = x as isize + dx;
                    if nx < 0 || nx as usize >= w {
                        continue;
                    }
                    let mut gw = kernel[dy.unsigned_abs()] * kernel[dx.unsigned_abs()];
                    if let Some(d) = depth {
                        let di = d[i];
                        let dd = di - d[ny as usize * w + nx as usize];
                        gw *= (-(dd * dd) / (2.0 * depth_sigma * depth_sigma)).exp();
                    }
                    if gw == 0.0 {
                        continue;
                    }
                    let (cc, ss) = rosy2_vector(theta[ny as usize * w + nx as usize]);
                    c += gw * cc;
                    s += gw * ss;
                    wsum += gw;
                }
            }
            let (c, s) = (c / wsum, s / wsum);
            let mag = c.hypot(s);
            if mag < 1e-12 {
                // Undefined axis (cancelling neighbours): keep this
                // pixel's own axis, report zero coherence.
                out_theta.push(canonicalize_theta(theta[i]));
                coherence.push(0.0);
            } else {
                out_theta.push(rosy2_to_theta(c, s));
                coherence.push(mag.min(1.0));
            }
        }
    }
    DirectionField {
        theta: out_theta,
        coherence,
        width: w,
        height: h,
    }
}
