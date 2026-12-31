use modgrad_embroider::ridges::{
    extract_branches, ridge_mask, ridge_threads, skeletonize, thin_strip_mask, BRANCH_MIN_MM,
    RIDGE_WINDOW_MM, TAU_R, THREAD_WIDTH_MM,
};

const MM_PX: f64 = 0.1; // 100 dpi-ish test scale: 1 px = 0.1 mm

fn tan_rgb(w: usize, h: usize) -> Vec<u8> {
    let mut rgb = Vec::with_capacity(w * h * 3);
    for _ in 0..w * h {
        rgb.extend_from_slice(&[210, 180, 140]);
    }
    rgb
}

fn on(mask: &[bool], w: usize) -> Vec<(usize, usize)> {
    mask.iter()
        .enumerate()
        .filter(|&(_, &m)| m)
        .map(|(i, _)| (i % w, i / w))
        .collect()
}

#[test]
fn constants_from_doc_table() {
    assert_eq!(TAU_R, 0.1);
    assert_eq!(THREAD_WIDTH_MM, 0.4);
    assert!((RIDGE_WINDOW_MM - 6.0 * THREAD_WIDTH_MM).abs() < 1e-12);
    assert_eq!(BRANCH_MIN_MM, 1.5);
}

#[test]
fn uniform_field_has_no_ridges() {
    let s = vec![0.30; 40 * 40];
    assert!(ridge_mask(&s, 40, 40, MM_PX).iter().all(|&m| !m));
}

#[test]
fn bright_line_on_flat_background_is_ridge() {
    let (w, h) = (40, 40);
    let mut s = vec![0.10; w * h];
    for x in 5..35 {
        s[20 * w + x] = 0.80;
    }
    let mask = ridge_mask(&s, w, h, MM_PX);
    assert!(mask[20 * w + 10], "line pixel must pass median + tau_r");
    assert!(!mask[0], "background pixel must not be a ridge");
}

#[test]
fn weak_bump_below_tau_r_is_not_ridge() {
    let (w, h) = (40, 40);
    let mut s = vec![0.20; w * h];
    s[20 * w + 20] = 0.20 + TAU_R - 0.01; // inside window median 0.20
    assert!(!ridge_mask(&s, w, h, MM_PX)[20 * w + 20]);
}

#[test]
fn skeletonize_block_keeps_centre() {
    let (w, h) = (11, 11);
    let mut mask = vec![false; w * h];
    for y in 3..8 {
        for x in 3..8 {
            mask[y * w + x] = true;
        }
    }
    let skel = skeletonize(&mask, w, h);
    let pts = on(&skel, w);
    assert_eq!(pts.len(), 1, "5x5 block skeletons to one pixel: {pts:?}");
    assert_eq!(pts[0], (5, 5));
}

#[test]
fn thin_strip_distinguishes_narrow_from_wide() {
    let (w, h) = (30, 30);
    // 1 px wide column (0.1 mm < 0.4 mm thread) vs 8 px wide block.
    let mut fg = vec![false; w * h];
    for y in 0..h {
        fg[y * w + 5] = true;
    }
    for y in 10..20 {
        for x in 18..26 {
            fg[y * w + x] = true;
        }
    }
    let thin = thin_strip_mask(&fg, w, h, MM_PX);
    assert!(thin[15 * w + 5], "1-px strip is too thin to fill");
    assert!(!thin[15 * w + 22], "8-px block (0.8 mm) can be filled");
}

#[test]
fn extract_branches_splits_at_junction() {
    // T shape: junction at (5,5), three arms of length 4.
    let (w, h) = (11, 11);
    let mut skel = vec![false; w * h];
    for x in 1..=9 {
        skel[5 * w + x] = true;
    }
    for y in 5..=9 {
        skel[y * w + 5] = true;
    }
    let branches = extract_branches(&skel, w, h, MM_PX);
    assert_eq!(branches.len(), 3, "T must split into 3 branches: {branches:?}");
    assert!(branches.iter().all(|b| b.pixels.len() == 5));
    assert!((branches[0].length_mm - 0.4).abs() < 1e-9);
}

#[test]
#[should_panic]
fn ridge_mask_rejects_bad_length() {
    ridge_mask(&[0.1; 5], 3, 3, MM_PX);
}

#[test]
#[should_panic]
fn ridge_threads_rejects_bad_mm_per_px() {
    ridge_threads(&[0.1; 9], &vec![0u8; 27], 3, 3, 0.0, None);
}

#[test]
fn bright_line_0_3mm_on_tan_is_one_continuous_branch_over_1_5mm() {
    // 40x40 px at 0.1 mm/px: a 0.3 mm (2-3 px) bright line on tan,
    // 3.0 mm long; its centre ridge must come out as ONE continuous
    // branch > 1.5 mm, NOT fragments.
    let (w, h) = (40, 40);
    let mut s = vec![0.05; w * h];
    let mut rgb = tan_rgb(w, h);
    for x in 5..=35 {
        for y in 19..=21 {
            s[y * w + x] = 0.9;
            rgb[(y * w + x) * 3..(y * w + x) * 3 + 3].copy_from_slice(&[255, 255, 255]);
        }
    }
    let threads = ridge_threads(&s, &rgb, w, h, MM_PX, None);
    assert_eq!(
        threads.len(),
        1,
        "expected one continuous ridge thread, got {threads:?}"
    );
    let t = &threads[0];
    assert!(t.length_mm > 1.5, "branch length {} mm", t.length_mm);
    for wnd in t.pixels.windows(2) {
        let (a, b) = (wnd[0], wnd[1]);
        let d = ((a % w).abs_diff(b % w), (a / w).abs_diff(b / w));
        assert!(d.0 <= 1 && d.1 <= 1, "gap between {a} and {b}");
    }
    assert_eq!(t.colour, [255, 255, 255], "colour from image beneath");
}

#[test]
fn short_ridge_is_pruned() {
    let (w, h) = (40, 40);
    let mut s = vec![0.05; w * h];
    for x in 18..=22 {
        s[20 * w + x] = 0.9; // 13 px run of edge? no: 5 px = 0.4 mm
    }
    let threads = ridge_threads(&s, &tan_rgb(w, h), w, h, MM_PX, None);
    assert!(threads.is_empty(), "sub-1.5 mm ridge must not be sewn");
}

#[test]
fn thin_strip_sewn_without_edge_strength() {
    // Uniform s (no ridge signal): a 2-px-wide (0.2 mm) fg strip must
    // still become one ridge thread via the thin-strip path.
    let (w, h) = (40, 40);
    let s = vec![0.05; w * h];
    let mut fg = vec![false; w * h];
    for y in 6..=33 {
        fg[y * w + 19] = true;
        fg[y * w + 20] = true;
    }
    let threads = ridge_threads(&s, &tan_rgb(w, h), w, h, MM_PX, Some(&fg));
    assert_eq!(threads.len(), 1, "thin strip -> one thread: {threads:?}");
    assert!(threads[0].length_mm > 1.5);
    assert_eq!(threads[0].colour, [210, 180, 140]);
}
