//! K3 `graph_merge` tests: Felzenszwalb–Huttenlocher merge on
//! `s_bar * (1 - cos)` weights with the scale bisected to `target_k`.
//!
//! The six-region chain below is the bisection fixture: singleton regions
//! with alternating orthogonal features and `s = [0, 2, 4, 6, 8, 10]`, so
//! the five boundary weights are `1, 3, 5, 7, 9`. The FH segment count
//! steps down by one at a time (6, 5, 4, 3, 2, 1), so every target from
//! 1 to 6 is reachable and bisection must land on it exactly.

use modgrad_embroider::graph_merge::{
    feature_cosine, graph_merge, segment_weight, unit_feature_mean,
};
use modgrad_embroider::DEFAULT_TARGET_K;

/// A 6x1 chain: labels 0..6, features alternate [1,0] / [0,1],
/// boundary weights 1, 3, 5, 7, 9.
fn chain() -> (Vec<u32>, Vec<f64>, Vec<f64>) {
    let mut feats = Vec::new();
    for i in 0..6 {
        feats.extend(if i % 2 == 0 { [1.0, 0.0] } else { [0.0, 1.0] });
    }
    (vec![0, 1, 2, 3, 4, 5], feats, vec![0.0, 2.0, 4.0, 6.0, 8.0, 10.0])
}

fn run_chain(target_k: usize) -> (Vec<u32>, usize) {
    let (mut labels, feats, s) = chain();
    let ret = graph_merge(&mut labels, 6, &feats, 2, &s, 6, 1, target_k);
    (labels, ret)
}

#[test]
fn bisection_hits_each_target() {
    for target in 1..=6usize {
        let (labels, ret) = run_chain(target);
        assert_eq!(ret, target, "target {target}: got {ret}");
        assert_eq!(
            labels.iter().collect::<std::collections::HashSet<_>>().len(),
            target,
            "target {target}: labels {labels:?}"
        );
    }
}

#[test]
fn bisection_result_is_deterministic() {
    let (a, _) = run_chain(3);
    let (b, _) = run_chain(3);
    assert_eq!(a, b);
}

#[test]
fn identical_features_merge_to_one() {
    let mut labels = vec![0, 1, 2, 3];
    let feats = vec![1.0, 0.0].repeat(4);
    let s = vec![0.9; 4];
    let ret = graph_merge(&mut labels, 4, &feats, 2, &s, 4, 1, 1);
    assert_eq!(ret, 1);
    assert!(labels.iter().all(|&l| l == 0));
}

#[test]
fn single_region_is_identity() {
    let mut labels = vec![0u32; 6];
    let feats = vec![1.0, 0.0].repeat(6);
    let s = vec![0.5; 6];
    let ret = graph_merge(&mut labels, 1, &feats, 2, &s, 3, 2, 1);
    assert_eq!(ret, 1);
    assert_eq!(labels, vec![0u32; 6]);
}

#[test]
fn unreachable_target_keeps_most_merged() {
    // target beyond the region count: keep the k=0 result, which for
    // identical features is a single segment.
    let mut labels = vec![0, 1, 2];
    let feats = vec![1.0, 0.0].repeat(3);
    let s = vec![0.0; 3];
    let ret = graph_merge(&mut labels, 3, &feats, 2, &s, 3, 1, 10);
    assert_eq!(ret, 1);
}

#[test]
fn empty_region_id_gap_is_handled() {
    // Region 1 has no pixels; regions 0 and 2 are adjacent and share
    // features, so they merge.
    let mut labels = vec![0, 2];
    let feats = vec![1.0, 0.0].repeat(2);
    let s = vec![0.0; 2];
    let ret = graph_merge(&mut labels, 3, &feats, 2, &s, 2, 1, 1);
    assert_eq!(ret, 1);
    assert_eq!(labels, vec![0, 0]);
}

#[test]
fn exactly_162_segments_at_k0() {
    // 324 pixels in 162 blocks of two; pixels inside a block share a
    // feature (cos = 1 -> weight 0, merged at k = 0), pixels across a
    // block boundary are orthogonal with s = 1 (weight 1).
    let w = 324;
    let mut labels = Vec::with_capacity(w);
    let mut feats = Vec::with_capacity(2 * w);
    for block in 0..162 {
        let v = if block % 2 == 0 { [1.0, 0.0] } else { [0.0, 1.0] };
        for _ in 0..2 {
            labels.push(block as u32);
            feats.extend(v);
        }
    }
    let s = vec![1.0; w];
    let ret = graph_merge(&mut labels, 162, &feats, 2, &s, w, 1, DEFAULT_TARGET_K);
    assert_eq!(ret, 162);
    assert_eq!(labels.len(), w);
}

#[test]
fn weight_and_cosine_units() {
    assert_eq!(segment_weight(0.3, 0.0), 0.3);
    assert_eq!(segment_weight(0.5, 1.0), 0.0);
    assert_eq!(segment_weight(0.5, -1.0), 1.0);
    assert_eq!(segment_weight(0.0, 0.5), 0.0);
    assert!((feature_cosine(&[1.0, 0.0], &[0.0, 1.0]) - 0.0).abs() < 1e-12);
    assert!((feature_cosine(&[2.0, 0.0], &[1.0, 0.0]) - 1.0).abs() < 1e-12);
    assert_eq!(feature_cosine(&[0.0, 0.0], &[1.0, 0.0]), 1.0);
    // Mean of unit-normalised [2,0] and [0,3] is [0.5, 0.5].
    let mean = unit_feature_mean(&[2.0, 0.0, 0.0, 3.0], 2, &[0, 1]);
    assert!((mean[0] - 0.5).abs() < 1e-12 && (mean[1] - 0.5).abs() < 1e-12);
    // Zero vectors are skipped, not averaged in.
    let mean = unit_feature_mean(&[0.0, 0.0, 1.0, 0.0], 2, &[0, 1]);
    assert_eq!(mean, vec![1.0, 0.0]);
}

#[test]
#[should_panic(expected = "target_k")]
fn zero_target_k_panics() {
    let (mut labels, feats, s) = chain();
    graph_merge(&mut labels, 6, &feats, 2, &s, 6, 1, 0);
}

#[test]
#[should_panic(expected = "dim")]
fn zero_dim_panics() {
    let (mut labels, _feats, s) = chain();
    graph_merge(&mut labels, 6, &[], 0, &s, 6, 1, 3);
}

#[test]
#[should_panic(expected = "labels.len()")]
fn length_mismatch_panics() {
    let (mut labels, feats, s) = chain();
    graph_merge(&mut labels, 6, &feats, 2, &s, 5, 1, 3);
}

#[test]
#[should_panic(expected = "s must be finite")]
fn non_finite_s_panics() {
    let (mut labels, feats, mut s) = chain();
    s[0] = f64::NAN;
    graph_merge(&mut labels, 6, &feats, 2, &s, 6, 1, 3);
}
