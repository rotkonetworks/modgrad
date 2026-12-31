//! K2 `watershed` tests on synthetic ridges: constant field, single
//! basin, two valleys split by a ridge, plateau minima, and diagonal
//! minima (4-connectivity, so diagonal minima are separate basins).

use modgrad_embroider::watershed::{local_minima_mask, watershed};

#[test]
fn constant_field_is_one_basin() {
    let s = vec![0.5; 9];
    let labels = watershed(&s, 3, 3);
    assert_eq!(labels, vec![0u32; 9]);
}

#[test]
fn single_pixel() {
    assert_eq!(watershed(&[0.3], 1, 1), vec![0]);
}

#[test]
fn two_minima_ridge_row() {
    // Minima at both ends, ridge in the middle; the first flood
    // (left) claims the ridge pixel by insertion order.
    let s = [0.1, 0.2, 0.9, 0.2, 0.1];
    assert_eq!(watershed(&s, 5, 1), vec![0, 0, 0, 1, 1]);
}

#[test]
fn two_valleys_split_by_ridge_column() {
    // 5x3: low columns on both sides, high ridge column in the middle.
    let mut s = Vec::new();
    for _ in 0..3 {
        s.extend_from_slice(&[0.1, 0.2, 1.0, 0.2, 0.1]);
    }
    let labels = watershed(&s, 5, 3);
    for row in labels.chunks_exact(5) {
        assert_eq!(row, &[0, 0, 0, 1, 1]);
    }
    assert_eq!(labels.iter().filter(|&&l| l == 0).count(), 9);
    assert_eq!(labels.iter().filter(|&&l| l == 1).count(), 6);
}

#[test]
fn single_minimum_floods_everything() {
    let mut s = Vec::new();
    for y in 0..3 {
        for x in 0..3 {
            s.push((x + y) as f64 * 0.1);
        }
    }
    assert_eq!(watershed(&s, 3, 3), vec![0u32; 9]);
}

#[test]
fn diagonal_minima_are_separate_basins() {
    // 4-connectivity: the two minima touch only diagonally, so they
    // are distinct seeds; the two high pixels flood from the left
    // seed first (lower insertion sequence).
    let s = [0.1, 0.9, 0.9, 0.1];
    assert_eq!(watershed(&s, 2, 2), vec![0, 0, 0, 1]);
}

#[test]
fn plateau_minima_merge_into_one_basin() {
    // Equal-valued adjacent minima form a single seed basin.
    let s = [0.1, 0.1, 0.5, 0.9];
    assert_eq!(watershed(&s, 4, 1), vec![0, 0, 0, 0]);
}

#[test]
fn local_minima_mask_row() {
    let s = [0.1, 0.2, 0.9, 0.2, 0.1];
    assert_eq!(
        local_minima_mask(&s, 5, 1),
        vec![true, false, false, false, true]
    );
    // Equal plateau: both pixels are local minima under `<=`.
    assert_eq!(
        local_minima_mask(&[0.1, 0.1, 0.5], 3, 1),
        vec![true, true, false]
    );
}

#[test]
fn deterministic_and_dense_labels() {
    let mut s = Vec::new();
    for _ in 0..3 {
        s.extend_from_slice(&[0.1, 0.2, 1.0, 0.2, 0.1]);
    }
    let a = watershed(&s, 5, 3);
    let b = watershed(&s, 5, 3);
    assert_eq!(a, b, "watershed must be deterministic");
    let mut labs: Vec<u32> = a.iter().copied().collect();
    labs.sort_unstable();
    labs.dedup();
    assert_eq!(labs, (0..labs.len() as u32).collect::<Vec<_>>());
}

#[test]
#[should_panic]
fn length_mismatch_panics() {
    let _ = watershed(&[0.1; 3], 2, 2);
}

#[test]
#[should_panic]
fn zero_dimension_panics() {
    let _ = watershed(&[], 0, 0);
}

#[test]
#[should_panic]
fn non_finite_panics() {
    let _ = watershed(&[f64::NAN, 0.1], 2, 1);
}
