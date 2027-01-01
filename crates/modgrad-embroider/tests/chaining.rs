use modgrad_embroider::chaining::*;
use std::f64::consts::{FRAC_PI_2, PI};

fn seg(x0: f64, y0: f64, x1: f64, y1: f64) -> Stroke {
    Stroke {
        points: vec![[x0, y0], [x1, y1]],
    }
}

fn cand(a: usize, a_end: End, b: usize, b_end: End, weight: f64) -> HopCandidate {
    HopCandidate {
        a,
        a_end,
        b,
        b_end,
        weight,
    }
}

#[test]
fn constants_from_doc_table() {
    assert_eq!(PERP_ERR_MM, 0.4);
    assert_eq!(SHORT_HOP_MAX_MM, 1.5);
    assert_eq!(LONG_HOP_MAX_MM, 4.0);
    assert_eq!(MAX_DTHETA_DEG, 10.0);
    assert_eq!(PRUNE_MIN_MM, 5.0);
}

#[test]
fn axis_diff_folds_pi_period() {
    assert!(axis_angle_diff(0.0, PI).abs() < 1e-12);
    assert!((axis_angle_diff(0.0, FRAC_PI_2) - FRAC_PI_2).abs() < 1e-12);
    assert!((axis_angle_diff(0.0, PI - FRAC_PI_2) - FRAC_PI_2).abs() < 1e-12);
    assert!((axis_angle_diff(0.1, 0.1 + 20.0 * PI / 180.0) - 20.0 * PI / 180.0).abs() < 1e-12);
}

#[test]
fn short_hop_allowed_regardless_of_direction() {
    // Collinear-ish tails close together, but b points vertically (90 deg
    // turn): short-hop rule ignores dtheta.
    let a = seg(0.0, 0.0, 5.0, 0.0);
    let b = seg(5.5, 0.0, 5.5, 5.0);
    assert!(hop_weight(&a, End::Tail, &b, End::Head).is_some());
}

#[test]
fn perp_err_beyond_thread_width_rejected() {
    let a = seg(0.0, 0.0, 5.0, 0.0); // tangent +x at tail (5,0)
    let b = seg(5.0, 0.41, 10.0, 0.41); // perpendicular miss 0.41 > 0.4
    assert!(hop_weight(&a, End::Tail, &b, End::Head).is_none());
    let b_ok = seg(5.0, 0.4, 10.0, 0.4);
    assert!(hop_weight(&a, End::Tail, &b_ok, End::Head).is_some());
}

#[test]
fn long_hop_requires_aligned_axis_and_max_length() {
    let a = seg(0.0, 0.0, 5.0, 0.0);
    // 3 mm ahead, turned 20 deg (head tangent): rejected via dtheta.
    let b = seg(8.0, 0.0, 8.0 - (20.0f64.to_radians()).cos() * 5.0, (20.0f64.to_radians()).sin() * 5.0);
    assert!(hop_weight(&a, End::Tail, &b, End::Head).is_none());
    // 3 mm ahead, aligned: accepted.
    let c = seg(8.0, 0.0, 13.0, 0.0);
    assert!(hop_weight(&a, End::Tail, &c, End::Head).is_some());
    // 4.5 mm ahead, aligned: over LONG_HOP_MAX_MM.
    let d = seg(9.5, 0.0, 14.5, 0.0);
    assert!(hop_weight(&a, End::Tail, &d, End::Head).is_none());
    // exactly 1.5 mm ahead, turned 90 deg: short-hop rule still applies.
    let e = seg(6.5, 0.0, 6.5, 5.0);
    assert!(hop_weight(&a, End::Tail, &e, End::Head).is_some());
}

#[test]
fn long_hop_boundary_10_deg_and_4_mm_accepted() {
    let a = seg(0.0, 0.0, 5.0, 0.0);
    let th = 10.0f64.to_radians();
    let b = seg(9.0, 0.0, 9.0 - th.cos() * 5.0, th.sin() * 5.0);
    assert!(hop_weight(&a, End::Tail, &b, End::Head).is_some());
    let th11 = 11.0f64.to_radians();
    let c = seg(9.0, 0.0, 9.0 - th11.cos() * 5.0, th11.sin() * 5.0);
    assert!(hop_weight(&a, End::Tail, &c, End::Head).is_none());
}

#[test]
fn weight_decreases_with_perp_err_and_length() {
    let a = seg(0.0, 0.0, 5.0, 0.0);
    let perfect = hop_weight(&a, End::Tail, &seg(5.5, 0.0, 10.5, 0.0), End::Head).unwrap();
    let off_axis = hop_weight(&a, End::Tail, &seg(5.5, 0.3, 10.5, 0.3), End::Head).unwrap();
    let long = hop_weight(&a, End::Tail, &seg(8.0, 0.0, 13.0, 0.0), End::Head).unwrap();
    assert!(perfect > off_axis && perfect > long);
    assert!((0.0..=1.0).contains(&perfect));
}

#[test]
fn matching_takes_greedy_highest_weight_first() {
    let cs = vec![
        cand(0, End::Tail, 2, End::Head, 0.5),
        cand(0, End::Tail, 1, End::Head, 0.9),
        cand(1, End::Head, 2, End::Head, 0.7),
    ];
    let got = match_hops(&cs, 3);
    assert_eq!(got.len(), 1);
    assert_eq!((got[0].a, got[0].b), (0, 1));
}

#[test]
fn matching_rejects_cycle_closing_hop() {
    // 0-1 and 1-2 accepted; 0-2 (both ends free, heavy) would close a
    // cycle through union-find, so it must be rejected.
    let cs = vec![
        cand(0, End::Tail, 1, End::Head, 0.9),
        cand(1, End::Tail, 2, End::Head, 0.8),
        cand(0, End::Head, 2, End::Tail, 0.7),
    ];
    let got = match_hops(&cs, 3);
    assert_eq!(got.len(), 2);
    assert!(!got.iter().any(|c| c.a == 0 && c.b == 2));
    // chain still covers all three strokes
    let chains = chain_strokes(3, &got);
    assert_eq!(chains.len(), 1);
    assert_eq!(chains[0].len(), 3);
}

#[test]
fn matching_deterministic_tie_break() {
    // Equal weights: lower (a, a_end, b, b_end) wins, regardless of input order.
    let cs = vec![
        cand(1, End::Head, 2, End::Head, 0.5),
        cand(0, End::Tail, 2, End::Head, 0.5),
    ];
    let got = match_hops(&cs, 3);
    assert_eq!(got.len(), 1);
    assert_eq!((got[0].a, got[0].b), (0, 2));
}

#[test]
fn chain_all_assembles_collinear_segments() {
    let strokes = vec![
        seg(0.0, 0.0, 5.0, 0.0),
        seg(6.0, 0.0, 11.0, 0.0),
        seg(12.0, 0.0, 17.0, 0.0),
        seg(0.0, 9.0, 5.0, 9.0),
    ];
    let chains = chain_all(&strokes);
    assert_eq!(chains.len(), 2);
    assert!(chains.contains(&vec![0, 1, 2]));
    assert!(chains.contains(&vec![3]));
}

#[test]
fn chain_from_middle_stroke_is_end_to_end() {
    // Feed match order where `start` (lowest index) is the middle stroke.
    let strokes = vec![
        seg(6.0, 0.0, 11.0, 0.0), // middle
        seg(0.0, 0.0, 5.0, 0.0),
        seg(12.0, 0.0, 17.0, 0.0),
    ];
    let chains = chain_all(&strokes);
    assert_eq!(chains.len(), 1);
    let c = &chains[0];
    assert_eq!(c.len(), 3);
    // A valid traversal, either orientation.
    assert!(c == &[1, 0, 2] || c == &[2, 0, 1]);
}

#[test]
fn prune_drops_only_strictly_short_strokes() {
    let strokes = vec![
        seg(0.0, 0.0, 4.9, 0.0),
        seg(0.0, 0.0, 5.0, 0.0),
        seg(0.0, 0.0, 5.1, 0.0),
        // two-point polyline, 4 mm total via a bend
        Stroke {
            points: vec![[0.0, 0.0], [3.0, 0.0], [3.0, 1.0]],
        },
    ];
    let kept = prune_short(&strokes, PRUNE_MIN_MM);
    assert_eq!(kept.len(), 2);
    assert!(kept.iter().all(|s| s.length_mm() >= 5.0));
    assert_eq!(kept[0].length_mm(), 5.0);
}

#[test]
fn backtrack_removes_covered_tail_only() {
    let pts = vec![[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]];
    // hole covers x >= 2
    let got = backtrack(&pts, |p| p[0] >= 2.0);
    assert_eq!(got, vec![[0.0, 0.0], [1.0, 0.0]]);
    // nothing covered: unchanged; all covered: empty
    assert_eq!(backtrack(&pts, |_| false), pts);
    assert!(backtrack(&pts, |_| true).is_empty());
}

#[test]
fn trace_streamlines_even_rows_and_axis_direction() {
    // Uniform horizontal field, 1 px = 1 mm; spacing 10 mm -> rows 0, 10
    // (h=12 rows gives y=0 and y=10 seeds only).
    let theta = vec![0.0f64; 20 * 12];
    let strokes = trace_streamlines(&theta, 20, 12, 1.0, 10.0);
    assert_eq!(strokes.len(), 2);
    for s in &strokes {
        // One row of pixels: constant y, x spans the full width.
        assert!(s.points.iter().all(|p| p[1] == s.points[0][1]));
        assert_eq!(s.points.first().unwrap()[0], 0.0);
        assert_eq!(s.points.last().unwrap()[0], 19.0);
        assert!(s.length_mm() >= 19.0);
    }
    assert_eq!(strokes[0].points[0][1], 0.0);
    assert_eq!(strokes[1].points[0][1], 10.0);
}

#[test]
fn trace_vertical_field_covers_height() {
    let theta = vec![FRAC_PI_2; 12 * 20];
    let strokes = trace_streamlines(&theta, 12, 20, 1.0, 5.0);
    assert!(!strokes.is_empty());
    assert!(strokes.iter().all(|s| s.points.iter().all(|p| p[0] == s.points[0][0])));
    assert!(strokes.iter().any(|s| s.points.len() >= 19));
}
