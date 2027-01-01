//! EM-01 acceptance tests for persistence-based region survival.
//!
//! Semantics (from docs/issues/EM-01-persistence-feature-survival.md):
//! 0-dim sublevel-set persistence of the edge-strength field `s` on the
//! 4-connected pixel grid. Pixels are processed in increasing `s` with
//! union-find and the elder rule; a younger component dies at the saddle
//! value of the pixel that connects it to an elder component, with
//! `pers = saddle - min`. A thin high-contrast strip therefore survives
//! on persistence alone, regardless of its area.

use modgrad_embroider::persistence::{merge_by_persistence, persistence_basins, Basin};
use modgrad_embroider::watershed::watershed;

fn basin_by_label(basins: &[Basin], label: usize) -> Basin {
    *basins.iter().find(|b| b.label == label).unwrap()
}

#[test]
fn single_pixel_is_immortal_basin() {
    let basins = persistence_basins(&[0.42], 1, 1);
    assert_eq!(basins.len(), 1);
    assert_eq!(basins[0].label, 0);
    assert_eq!(basins[0].min, 0.42);
    assert_eq!(basins[0].pers, f64::INFINITY);
    assert_eq!(basins[0].area, 1);
}

#[test]
fn constant_field_is_one_basin() {
    // A plateau of equal minima is one basin, not one per pixel.
    let basins = persistence_basins(&vec![0.5; 9], 3, 3);
    assert_eq!(basins.len(), 1);
    assert_eq!(basins[0].min, 0.5);
    assert_eq!(basins[0].pers, f64::INFINITY);
    assert_eq!(basins[0].area, 9);
}

#[test]
fn two_basins_ridge_persistence() {
    // Valley 0.0 | ridge 1.0 | valley 0.2. The 0.2 basin dies at the
    // ridge: pers = 1.0 - 0.2 = 0.8, area = 1 pixel.
    let s = [0.0, 1.0, 0.2];
    let basins = persistence_basins(&s, 3, 1);
    assert_eq!(basins.len(), 2);
    let younger = basin_by_label(&basins, 2);
    assert_eq!(younger.min, 0.2);
    assert!((younger.pers - 0.8).abs() < 1e-12);
    assert_eq!(younger.area, 1);
    let elder = basin_by_label(&basins, 0);
    assert_eq!(elder.pers, f64::INFINITY);
    assert_eq!(elder.area, 3);
}

#[test]
fn thin_high_contrast_strip_survives_wide_low_contrast_dies() {
    // 1-px-wide strip (centre, width 1) between two 0.9 ridges.
    let strip = [0.0, 0.9, 0.1, 0.9, 0.0];
    let strip_basins = persistence_basins(&strip, 5, 1);
    let centre = basin_by_label(&strip_basins, 2);
    assert_eq!(centre.area, 1, "the strip is exactly one pixel wide");
    assert!((centre.pers - 0.8).abs() < 1e-12, "strip pers = 0.9 - 0.1");

    // Wide (3 px) low-contrast basin between 0.15 ridges.
    let wide = [0.0, 0.15, 0.1, 0.15, 0.0];
    let wide_basins = persistence_basins(&wide, 5, 1);
    let centre_w = basin_by_label(&wide_basins, 2);
    assert!((centre_w.pers - 0.05).abs() < 1e-12);

    // Same tau: strip survives, wide basin merges.
    let mut ls = watershed(&strip, 5, 1);
    assert_eq!(merge_by_persistence(&mut ls, &strip, 5, 1, 0.1), 3);
    let mut lw = watershed(&wide, 5, 1);
    assert_eq!(merge_by_persistence(&mut lw, &wide, 5, 1, 0.1), 2);
}

#[test]
fn merge_into_neighbour_across_lowest_saddle() {
    let s = [0.0, 1.0, 0.2];
    let mut labels = watershed(&s, 3, 1);
    assert_eq!(labels, vec![0, 0, 1]);
    // pers 0.8 >= tau 0.5: both basins survive.
    assert_eq!(merge_by_persistence(&mut labels, &s, 3, 1, 0.5), 2);
    assert_eq!(labels, vec![0, 0, 1]);
    // pers 0.8 < tau 0.9: the 0.2 basin merges into the elder across
    // the ridge pixel.
    assert_eq!(merge_by_persistence(&mut labels, &s, 3, 1, 0.9), 1);
    assert!(labels.iter().all(|&l| l == 0));
}

#[test]
fn merge_chains_follow_elder_to_global_survivor() {
    // Births: p0 (0.0), p6 (0.0), p2 (0.1), p4 (0.2); saddles 0.5.
    // p2 dies into p0 (pers 0.4), p4 dies into p0 (pers 0.3),
    // p6 dies into p0 (pers 0.5).
    let s = [0.0, 0.5, 0.1, 0.5, 0.2, 0.5, 0.0];
    let basins = persistence_basins(&s, 7, 1);
    assert_eq!(basins.len(), 4);
    assert!((basin_by_label(&basins, 2).pers - 0.4).abs() < 1e-12);
    assert!((basin_by_label(&basins, 4).pers - 0.3).abs() < 1e-12);
    assert!((basin_by_label(&basins, 6).pers - 0.5).abs() < 1e-12);
    let mut labels = watershed(&s, 7, 1);
    // tau 0.35 kills p4 (0.3) only; across its lowest saddle it merges
    // into the elder basin p2 (pers 0.4 >= tau, survives).
    assert_eq!(merge_by_persistence(&mut labels, &s, 7, 1, 0.35), 3);
    assert_eq!(labels[4], labels[2]);
    assert_ne!(labels[2], labels[0]);
    assert_ne!(labels[6], labels[0]);
}

#[test]
fn tau_zero_keeps_all_watershed_regions() {
    let s = [0.0, 0.9, 0.1, 0.9, 0.0];
    let expected = watershed(&s, 5, 1);
    let mut labels = expected.clone();
    assert_eq!(merge_by_persistence(&mut labels, &s, 5, 1, 0.0), 3);
    assert_eq!(labels, expected);
}

#[test]
fn huge_tau_collapses_to_one_region() {
    let s = [0.0, 0.9, 0.1, 0.9, 0.0];
    let mut labels = watershed(&s, 5, 1);
    assert_eq!(merge_by_persistence(&mut labels, &s, 5, 1, 1.0e9), 1);
    assert!(labels.iter().all(|&l| l == 0));
}

#[test]
fn deterministic_and_finite() {
    let s = [0.3, 0.1, 0.4, 0.2, 0.5, 0.0, 0.6, 0.2, 0.3];
    let a = persistence_basins(&s, 3, 3);
    let b = persistence_basins(&s, 3, 3);
    assert_eq!(a, b);
    // Exactly one immortal basin; all others have finite pers >= 0.
    assert_eq!(a.iter().filter(|x| x.pers.is_infinite()).count(), 1);
    assert!(a.iter().all(|x| x.pers >= 0.0 && x.area > 0));
}

#[test]
#[should_panic(expected = "persistence")]
fn rejects_length_mismatch() {
    persistence_basins(&[0.0; 3], 2, 2);
}

#[test]
#[should_panic(expected = "persistence")]
fn rejects_non_finite() {
    persistence_basins(&[0.0, f64::NAN], 2, 1);
}

#[test]
#[should_panic(expected = "persistence")]
fn merge_rejects_label_length_mismatch() {
    let mut labels = vec![0u32; 2];
    merge_by_persistence(&mut labels, &[0.0, 0.1, 0.2], 3, 1, 0.1);
}
