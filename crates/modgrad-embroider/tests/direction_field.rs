//! K5 `direction_field` tests: 2-RoSy averaging must make opposite
//! tangents reinforce (they are the same axis), not cancel; smoothing
//! preserves a constant field, recovers a clean axis from a noisy
//! +/- PI pair, and depth prior keeps borders owned by their own side.

use std::f64::consts::{FRAC_PI_2, PI};

use modgrad_embroider::direction_field::{
    SIGMA_D_MM, canonicalize_theta, direction_field, direction_field_with_depth, rosy2_to_theta,
    rosy2_vector, weighted_2rosy_mean,
};

const MM_PX: f64 = 0.1; // 1 px = 0.1 mm => sigma_d = 5 px

fn close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol
}

#[test]
fn constants_from_doc_table() {
    assert_eq!(SIGMA_D_MM, 0.5);
}

#[test]
fn canonicalize_wraps_to_half_pi() {
    assert!(close(canonicalize_theta(0.0), 0.0, 1e-12));
    assert!(close(canonicalize_theta(PI), 0.0, 1e-12));
    assert!(close(canonicalize_theta(-PI), 0.0, 1e-12));
    assert!(close(canonicalize_theta(FRAC_PI_2), -FRAC_PI_2, 1e-12));
    assert!(
        close(canonicalize_theta(3.0 * FRAC_PI_2), -FRAC_PI_2, 1e-12),
        "3pi/2 is the same axis as -pi/2 (canonical range excludes +pi/2)"
    );
    for t in [-10.0, -PI, 0.3, PI / 3.0, 5.0] {
        let c = canonicalize_theta(t);
        assert!(c >= -FRAC_PI_2 && c < FRAC_PI_2, "{c} not in [-pi/2, pi/2)");
    }
}

#[test]
fn opposite_tangent_vectors_average_to_same_direction() {
    // Headline K5 property: theta and theta + PI are the same axis.
    // Naive angle averaging gives PI/2; 2-RoSy must give 0 (coh 1).
    let (t, coh) = weighted_2rosy_mean(&[(1.0, 0.0), (1.0, PI)]);
    assert!(close(t, 0.0, 1e-12), "expected axis 0, got {t}");
    assert!(close(coh, 1.0, 1e-12), "expected coherence 1, got {coh}");
    let (t, coh) = weighted_2rosy_mean(&[(1.0, PI), (1.0, 0.0)]);
    assert!(close(t, 0.0, 1e-12) && close(coh, 1.0, 1e-12));
    // Same for an arbitrary axis, both signs.
    let (t, _) = weighted_2rosy_mean(&[(1.0, 0.4), (1.0, 0.4 + PI)]);
    assert!(close(t, 0.4, 1e-12), "expected 0.4, got {t}");
    let (t, _) = weighted_2rosy_mean(&[(1.0, -0.7), (1.0, PI - 0.7)]);
    assert!(close(t, -0.7, 1e-12), "expected -0.7, got {t}");
    // Lifted vectors agree too.
    let a = rosy2_vector(0.3);
    let b = rosy2_vector(0.3 + PI);
    assert!(close(a.0, b.0, 1e-12) && close(a.1, b.1, 1e-12));
}

#[test]
fn perpendicular_axes_cancel() {
    // 0 and PI/2 are different axes: doubled vectors are antipodal,
    // mean magnitude 0, coherence 0.
    let (_, coh) = weighted_2rosy_mean(&[(1.0, 0.0), (1.0, FRAC_PI_2)]);
    assert!(coh < 1e-12, "expected coherence ~0, got {coh}");
}

#[test]
fn weighted_mean_favours_heavier_sample() {
    let (t, coh) = weighted_2rosy_mean(&[(3.0, 0.0), (1.0, FRAC_PI_2)]);
    // Mean of (1,0)x3 + (-1,0)x1 = (0.5, 0) -> axis 0, coherence 0.5.
    assert!(close(t, 0.0, 1e-12));
    assert!(close(coh, 0.5, 1e-12));
}

#[test]
fn rosy2_round_trip() {
    for t in [-1.2, -0.4, 0.0, 0.9, 1.4] {
        let (c, s) = rosy2_vector(t);
        let back = rosy2_to_theta(c, s);
        assert!(close(back, canonicalize_theta(t), 1e-12), "{t} -> {back}");
    }
    assert_eq!(rosy2_to_theta(0.0, 0.0), 0.0);
}

#[test]
fn empty_and_zero_weight_means_are_zero() {
    assert_eq!(weighted_2rosy_mean(&[]), (0.0, 0.0));
    assert_eq!(weighted_2rosy_mean(&[(0.0, 1.0)]), (0.0, 0.0));
}

#[test]
fn constant_field_is_preserved() {
    let (w, h) = (9, 9);
    let field = direction_field(&vec![0.35; w * h], w, h, MM_PX);
    assert!(field.theta.iter().all(|&t| (t - 0.35).abs() < 1e-12));
    assert!(field.coherence.iter().all(|&c| c > 1.0 - 1e-12));
    assert_eq!((field.width, field.height), (w, h));
}

#[test]
fn field_of_opposite_tangents_stays_on_axis() {
    // Checkerboard of 0 and PI (same axis): smoothing must not drift
    // perpendicular; coherence stays 1 even though naive averaging
    // would report ~PI/2.
    let (w, h) = (11, 11);
    let theta: Vec<f64> = (0..w * h)
        .map(|i| if (i % w + i / w) % 2 == 0 { 0.0 } else { PI })
        .collect();
    let field = direction_field(&theta, w, h, MM_PX);
    assert!(
        field.theta.iter().all(|&t| t.abs() < 1e-9),
        "{:?}",
        field.theta
    );
    assert!(field.coherence.iter().all(|&c| c > 1.0 - 1e-9));
}

#[test]
fn single_pixel_and_zero_mm_rejected_by_panic_ok() {
    assert!(close(
        direction_field(&[0.2], 1, 1, MM_PX).theta[0],
        0.2,
        1e-12
    ));
    let bad = std::panic::catch_unwind(|| direction_field(&[0.0], 1, 1, 0.0));
    assert!(bad.is_err());
}

#[test]
fn depth_prior_keeps_border_owned() {
    // Two halves: left axis 0, right axis 0.9 rad, sharp depth step.
    // Without depth, the seam pixels blend to ~0.45. With a depth
    // prior (sigma 0.5, step 5), the centre seam stays on its own side.
    let (w, h) = (21, 11);
    let theta: Vec<f64> = (0..w * h)
        .map(|i| if i % w < w / 2 { 0.0 } else { 0.9 })
        .collect();
    let depth: Vec<f64> = (0..w * h)
        .map(|i| if i % w < w / 2 { 0.0 } else { 5.0 })
        .collect();
    let plain = direction_field(&theta, w, h, 0.25);
    let owned = direction_field_with_depth(&theta, Some(&depth), 0.5, w, h, 0.25);
    let seam = 5 * w + (w / 2 - 1); // last left pixel
    let seam_r = 5 * w + w / 2; // first right pixel
    // Without depth, both seam pixels are pulled away from their side.
    assert!(
        plain.theta[seam] > 0.1,
        "plain left seam should blend: {}",
        plain.theta[seam]
    );
    assert!(
        plain.theta[seam_r] < 0.8,
        "plain right seam should blend: {}",
        plain.theta[seam_r]
    );
    // With depth, each seam pixel stays close to its own axis.
    assert!(
        owned.theta[seam].abs() < 0.05,
        "depth left seam: {}",
        owned.theta[seam]
    );
    assert!(
        (owned.theta[seam_r] - 0.9).abs() < 0.05,
        "depth right seam: {}",
        owned.theta[seam_r]
    );
    // Interior (away from border) is unaffected by the prior.
    assert!(close(owned.theta[5 * w + 2], plain.theta[5 * w + 2], 1e-9));
    // None depth == plain field.
    let none = direction_field_with_depth(&theta, None, 1.0, w, h, 0.25);
    assert_eq!(none, plain);
}

#[test]
fn no_depth_with_bad_sigma_rejected() {
    let bad = std::panic::catch_unwind(|| {
        direction_field_with_depth(&[0.0], Some(&[0.0]), 0.0, 1, 1, MM_PX)
    });
    assert!(bad.is_err());
}
