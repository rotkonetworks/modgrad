//! K4 `blend_merge` tests, ported from the prototype tests in
//! `/steam/rotko/digitointi/crates/embroidery-core/src/photo.rs`
//! (`smooth_gradient_merges`, `high_edge_boundary_blocks_blend_merge`,
//! `small_eye_behind_salient_edge_survives_even_at_8`), plus the
//! `s_bar >= 0.4` boundary and `blend_residual` unit tests.

use modgrad_embroider::{
    blend_merge, blend_residual, lab_to_srgb, semantic_graph_merge, srgb_to_lab, DEFAULT_TAU_C,
    DEFAULT_TARGET_K,
};

/// Two 16x8 blocks: left `L=50`, right `L=50 + de_gap`; the two columns
/// straddling the boundary carry `edge_val`.
fn two_blocks(de_gap: f64, edge_val: f64) -> (Vec<u32>, Vec<[f64; 3]>, Vec<f64>) {
    let (w, h) = (16usize, 8usize);
    let mut labels = vec![0u32; w * h];
    let mut lab = vec![[50.0, 0.0, 0.0]; w * h];
    let mut edge = vec![0.02; w * h];
    for y in 0..h {
        for x in 0..w {
            if x >= 8 {
                labels[y * w + x] = 1;
                lab[y * w + x] = [50.0 + de_gap, 0.0, 0.0];
            }
            if x == 7 || x == 8 {
                edge[y * w + x] = edge_val;
            }
        }
    }
    (labels, lab, edge)
}

#[test]
fn smooth_gradient_merges() {
    let (mut l, lab, e) = two_blocks(2.0, 0.05);
    let n = semantic_graph_merge(&mut l, 2, &lab, None, &e, 16, 8, DEFAULT_TARGET_K, DEFAULT_TAU_C);
    assert_eq!(n, 1);
}

#[test]
fn smooth_gradient_merges_blend_merge_only() {
    let (mut l, lab, e) = two_blocks(2.0, 0.05);
    let n = blend_merge(&mut l, 2, &lab, &e, 16, 8, DEFAULT_TAU_C);
    assert_eq!(n, 1);
    assert!(l.iter().all(|&v| v == 0), "labels compacted to one segment");
}

#[test]
fn high_edge_boundary_blocks_blend_merge() {
    let (mut l, lab, e) = two_blocks(2.0, 0.9);
    let n = semantic_graph_merge(&mut l, 2, &lab, None, &e, 16, 8, DEFAULT_TARGET_K, DEFAULT_TAU_C);
    assert_eq!(n, 2);
}

#[test]
fn high_edge_boundary_blocks_blend_merge_only() {
    let (mut l, lab, e) = two_blocks(2.0, 0.9);
    assert_eq!(blend_merge(&mut l, 2, &lab, &e, 16, 8, DEFAULT_TAU_C), 2);
}

#[test]
fn s_bar_boundary_just_below_0_4_merges() {
    // Mean edge across the boundary is exactly `edge_val` (both columns
    // carry it), so 0.39 < 0.4 must not block the blend merge.
    let (mut l, lab, e) = two_blocks(2.0, 0.39);
    assert_eq!(blend_merge(&mut l, 2, &lab, &e, 16, 8, DEFAULT_TAU_C), 1);
}

#[test]
fn s_bar_boundary_0_41_blocks() {
    // `s_bar >= 0.4` blocks: anything above 0.4 must not merge. (Exactly
    // 0.4 is an IEEE knife-edge: the boundary mean accumulated as
    // sum(0.5*(0.4+0.4))/8 lands an ulp below the literal 0.4, so the
    // prototype's own bound also does not trigger there.)
    let (mut l, lab, e) = two_blocks(2.0, 0.41);
    assert_eq!(blend_merge(&mut l, 2, &lab, &e, 16, 8, DEFAULT_TAU_C), 2);
}

#[test]
fn small_eye_behind_salient_edge_survives_even_at_8() {
    let (w, h) = (24usize, 24usize);
    let mut labels = vec![0u32; w * h];
    let mut lab = vec![[60.0, 0.0, 0.0]; w * h];
    let mut edge = vec![0.05; w * h];
    for y in 8..16 {
        for x in 8..16 {
            let inside = (9..15).contains(&x) && (9..15).contains(&y);
            if inside {
                labels[y * w + x] = 1;
                lab[y * w + x] = [53.0, 0.0, 0.0];
            } else {
                edge[y * w + x] = 0.9; // salient ring around the eye
            }
        }
    }
    for tau in [4.0, 8.0] {
        let mut l = labels.clone();
        let n = semantic_graph_merge(&mut l, 2, &lab, None, &edge, w, h, DEFAULT_TARGET_K, tau);
        assert_eq!(n, 2, "eye must survive at tau_c={tau}");
    }
    // Stage 2 alone must also keep the eye.
    for tau in [4.0, 8.0] {
        let mut l = labels.clone();
        let n = blend_merge(&mut l, 2, &lab, &edge, w, h, tau);
        assert_eq!(n, 2, "blend_merge alone: eye must survive at tau_c={tau}");
    }
}

#[test]
fn blend_residual_small_for_smooth_two_block() {
    let (_, lab, _) = two_blocks(2.0, 0.05);
    let a: Vec<usize> = (0..64).collect();
    let b: Vec<usize> = (64..128).collect();
    let r = blend_residual(&lab, &a, &b);
    assert!(r < DEFAULT_TAU_C, "residual {r} must fit tau_c=4");
}

#[test]
fn blend_residual_zero_for_identical_colour() {
    // Identical Lab -> zero-variance CMY cloud -> span 0 -> every pixel
    // projects to mu; residual is only the u8 quantisation of that path
    // (< 1 dE), as in the prototype (which has no such test).
    let lab = vec![[60.0, 10.0, -5.0]; 8];
    let (a, b) = (vec![0usize, 1, 2], vec![3usize, 4]);
    assert!(blend_residual(&lab, &a, &b) < 1.0);
}

#[test]
fn lab_roundtrip_within_one_step() {
    for rgb in [(0u8, 0, 0), (255, 255, 255), (128, 128, 128), (200, 30, 90), (12, 180, 240)] {
        let back = lab_to_srgb(srgb_to_lab(rgb.0, rgb.1, rgb.2));
        for (got, want) in [(back.0, rgb.0), (back.1, rgb.1), (back.2, rgb.2)] {
            assert!((i32::from(got) - i32::from(want)).abs() <= 1, "{rgb:?} -> {back:?}");
        }
    }
}

#[test]
fn single_region_is_identity() {
    let mut l = vec![0u32; 12];
    let lab = vec![[50.0, 0.0, 0.0]; 12];
    let e = vec![0.0; 12];
    assert_eq!(blend_merge(&mut l, 1, &lab, &e, 4, 3, DEFAULT_TAU_C), 1);
    assert_eq!(
        semantic_graph_merge(&mut l, 1, &lab, None, &e, 4, 3, DEFAULT_TARGET_K, DEFAULT_TAU_C),
        1
    );
}
