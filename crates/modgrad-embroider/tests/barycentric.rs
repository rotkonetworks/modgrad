//! K10 acceptance tests: barycentric discretisation preserves total
//! mass and first moment, is exact for linear probes, and its cosine
//! probe error falls ~4x when `mass_per_atom` is halved.

use modgrad_embroider::barycentric::{
    barycentric_discretize, barycentric_discretize_scanlines,
    barycentric_discretize_streamline, Atom, BarycentricDiscretize,
    BarycentricRequest, Stage,
};

const TOL: f64 = 1e-12;

fn trap_mass(p: &[f64], du: f64) -> f64 {
    p.windows(2)
        .map(|w| 0.5 * (w[0] + w[1]) * du)
        .sum()
}

fn trap_first_moment(p: &[f64], du: f64) -> f64 {
    p.windows(2)
        .enumerate()
        .map(|(i, w)| {
            // Cell [i*du, (i+1)*du], density linear (trapezoid rule):
            // integral of u * p(u) du over the cell.
            let u0 = i as f64 * du;
            let (p0, p1) = (w[0], w[1]);
            let dp = p1 - p0;
            // Antiderivative of (u0 + t) * (p0 + (dp/du) * t), times du.
            let f = |t: f64| u0 * p0 * t + (u0 * dp + du * p0) * t * t * 0.5
                + du * dp * t * t * t / 3.0;
            du * (f(1.0) - f(0.0))
        })
        .sum()
}

fn probe_error(p: &[f64], du: f64, mpa: f64, g: fn(f64) -> f64) -> f64 {
    // Reference: integral of p*G with G linearly interpolated between
    // samples (exact when G itself is linear). For a cell, with
    // p(u) = p0 + dp*t and G(u) = G0 + (G1-G0)*t:
    //   int p*(1-t) du = du*(p0/2 + dp/6),  int p*t du = du*(p0/2 + dp/3).
    let reference: f64 = p
        .windows(2)
        .enumerate()
        .map(|(i, w)| {
            let u0 = i as f64 * du;
            let dp = w[1] - w[0];
            du * ((0.5 * w[0] + dp / 6.0) * g(u0)
                + (0.5 * w[0] + dp / 3.0) * g(u0 + du))
        })
        .sum();
    let discrete: f64 = barycentric_discretize(p, du, mpa)
        .iter()
        .map(|a| a.mass * g(a.pos))
        .sum();
    (reference - discrete).abs()
}

fn check_moments(p: &[f64], du: f64, mpa: f64) {
    let atoms = barycentric_discretize(p, du, mpa);
    assert!(!atoms.is_empty(), "density with mass produced no atoms");
    let mass: f64 = atoms.iter().map(|a| a.mass).sum();
    let moment: f64 = atoms.iter().map(|a| a.mass * a.pos).sum();
    assert!(
        (mass - trap_mass(p, du)).abs() <= TOL,
        "mass: discrete {mass} vs trapezoidal {}",
        trap_mass(p, du)
    );
    assert!(
        (moment - trap_first_moment(p, du)).abs() <= TOL,
        "first moment: discrete {moment} vs trapezoidal {}",
        trap_first_moment(p, du)
    );
}

#[test]
fn constant_density_atoms_are_exactly_unit_mass() {
    let p = vec![2.0; 11]; // domain [0, 10], total mass 20
    let atoms = barycentric_discretize(&p, 1.0, 1.0);
    assert_eq!(atoms.len(), 20);
    for (i, a) in atoms.iter().enumerate() {
        assert!((a.mass - 1.0).abs() <= TOL, "atom {i} mass {a:?}");
        // Unit mass at constant density 2 -> width 0.5, centre at
        // i*0.5 + 0.25.
        assert!(
            (a.pos - (i as f64 * 0.5 + 0.25)).abs() <= TOL,
            "atom {i} pos {a:?}"
        );
    }
}

#[test]
fn mass_and_first_moment_preserved() {
    let du = 0.01;
    let n = 101;
    // Mixed smooth density, strictly positive across the domain.
    let p: Vec<f64> = (0..n)
        .map(|i| {
            let u = i as f64 * du;
            1.0 + 0.8 * u.sin() + 0.5 * (2.0 * u).cos()
        })
        .collect();
    for mpa in [0.5, 1.0, 2.5, 7.0] {
        check_moments(&p, du, mpa);
    }
    // Non-integer total mass: last atom is a partial one.
    let p2: Vec<f64> = (0..n)
        .map(|i| {
            let u = i as f64 * du;
            1.3 * (1.0 + 0.4 * u.sin())
        })
        .collect();
    for mpa in [0.25, 1.0, 3.0] {
        check_moments(&p2, du, mpa);
    }
    // Varying mass_per_atom on a step density with zero-density cells.
    let p3: Vec<f64> = (0..n)
        .map(|i| {
            let u = i as f64 * du;
            if (0.3..0.6).contains(&u) {
                3.0
            } else if (0.7..0.9).contains(&u) {
                1.5
            } else {
                0.0
            }
        })
        .collect();
    for mpa in [0.5, 1.0, 2.0] {
        check_moments(&p3, du, mpa);
    }
}

#[test]
fn linear_probe_is_exact() {
    let du = 0.01;
    let p: Vec<f64> = (0..101)
        .map(|i| {
            let u = i as f64 * du;
            1.0 + 0.8 * u.sin() + 0.5 * (2.0 * u).cos()
        })
        .collect();
    // 1 and u are linear probes: error is the 0th/1st moment residual,
    // i.e. zero to rounding. (A quadratic probe cannot be exact: one
    // atom per interval leaves the second moment unmatched.)
    assert!(probe_error(&p, du, 1.0, |_| 1.0) <= TOL);
    assert!(probe_error(&p, du, 1.0, |u| u) <= 1e-12);
    assert!(probe_error(&p, du, 0.25, |u| 3.0 - 2.0 * u) <= TOL);
}

#[test]
fn cosine_probe_error_falls_about_fourfold_when_mass_halved() {
    let du = 0.01;
    let p: Vec<f64> = (0..101)
        .map(|i| {
            let u = i as f64 * du;
            1.0 + 0.8 * u.sin() + 0.5 * (2.0 * u).cos()
        })
        .collect();
    let g = |u: f64| (5.0 * u).cos();
    let e32 = probe_error(&p, du, 3.2, g);
    let e16 = probe_error(&p, du, 1.6, g);
    let e08 = probe_error(&p, du, 0.8, g);
    assert!(e32 > e16 && e16 > e08, "errors {e32} {e16} {e08}");
    // Halving the mass halves the interval width; the error bound is
    // ~ width^2, so the ratio should be near 4 (allow non-ideal
    // sampling: expect at least 3x, at most 6x).
    let r1 = e32 / e16;
    let r2 = e16 / e08;
    assert!((3.0..=6.0).contains(&r1), "ratio {e32}/{e16} = {r1}");
    assert!((3.0..=6.0).contains(&r2), "ratio {e16}/{e08} = {r2}");
}

#[test]
fn atoms_strictly_inside_their_intervals_and_sorted() {
    let du = 0.01;
    let p: Vec<f64> = (0..101)
        .map(|i| {
            let u = i as f64 * du;
            1.0 + 0.8 * u.sin() + 0.5 * (2.0 * u).cos()
        })
        .collect();
    // bounds check below re-derives intervals independently.
                                 // from the intervals left-to-right by walking
                                 // the density and re-cutting at cumulative
                                 // mass (independent check of the bounds)
    let atoms = barycentric_discretize(&p, du, 1.0);
    // Atom positions strictly increasing and inside the domain.
    let mut prev = -1.0;
    for a in &atoms {
        assert!(a.pos > prev, "atom {a:?} not increasing");
        assert!(a.pos > 0.0 && a.pos < 1.0, "atom {a:?} outside domain");
        assert!(a.mass > 0.0);
        prev = a.pos;
    }
    // Interval boundaries from cumulative mass: walk the grid, cut
    // where cumulative mass crosses integers; each atom must lie
    // strictly between its interval's endpoints.
    let mut bounds: Vec<f64> = vec![0.0];
    let mut cum = 0.0;
    for (i, w) in p.windows(2).enumerate() {
        let cell = 0.5 * (w[0] + w[1]) * du;
        if cum + cell >= (bounds.len() as f64) {
            // Two subcases:
            // (a) partial final cell: fraction is the remaining mass
            //     of the last interval, so the cut is *inside* the
            //     same cell (we do not exhaust the cell).
            // (b) full cell: the interval mass threshold equals
            //     `cum + cell`, so the cut falls exactly at the next
            //     grid point.
            // Setting `cum` to the next threshold keeps the walk
            //     consistent in both cases (in a) the remainder of
            //     this cell is still mass left to reach the next
            //     threshold).
            let u0 = i as f64 * du;
            let frac = ((bounds.len() as f64) - cum) / cell;
            bounds.push(u0 + frac * du);
            cum = bounds.len() as f64;
        } else {
            cum += cell;
        }
    }
    bounds.push(1.0);
    assert_eq!(atoms.len(), bounds.len() - 1, "atom/interval count");
    for (a, w) in atoms.iter().zip(bounds.windows(2)) {
        let (lo, hi) = (w[0], w[1]);
        assert!(
            a.pos > lo && a.pos < hi,
            "atom {:?} not strictly inside ({lo}, {hi})",
            a
        );
    }
    // Zero-density run between two positive blocks: no atom inside it.
    let p_gap: Vec<f64> = (0..101)
        .map(|i| if i < 25 || i > 74 { 2.0 } else { 0.0 })
        .collect();
    let atoms_gap = barycentric_discretize(&p_gap, du, 1.0);
    assert!(atoms_gap.iter().all(|a| a.pos < 0.25 || a.pos > 0.75));
}

#[test]
fn edge_cases() {
    assert!(barycentric_discretize(&[], 1.0, 1.0).is_empty());
    assert!(barycentric_discretize(&[1.0], 1.0, 1.0).is_empty());
    assert!(barycentric_discretize(&[0.0, 0.0, 0.0], 1.0, 1.0).is_empty());
    // mass_per_atom larger than the total mass: one atom.
    let atoms = barycentric_discretize(&[1.0, 1.0], 1.0, 10.0);
    assert_eq!(atoms.len(), 1);
    assert!((atoms[0].mass - 1.0).abs() <= TOL);
    assert!((atoms[0].pos - 0.5).abs() <= TOL);
    // Single cell ramp: barycentre of a linear density is not the
    // midpoint: integral of u*(1+u) / integral of (1+u) = 7/12.
    let atoms = barycentric_discretize(&[1.0, 2.0], 1.0, 1.0);
    assert_eq!(atoms.len(), 1);
    assert!((atoms[0].mass - 1.5).abs() <= TOL);
    assert!((atoms[0].pos - 7.0 / 12.0).abs() <= 1e-12, "{atoms:?}");
}

#[test]
#[should_panic(expected = "du must be positive")]
fn zero_du_panics() {
    barycentric_discretize(&[1.0, 1.0], 0.0, 1.0);
}

#[test]
#[should_panic(expected = "density must be finite")]
fn negative_density_panics() {
    barycentric_discretize(&[1.0, -1.0], 1.0, 1.0);
}

#[test]
fn stage_delegates_and_reports_errors() {
    let out = BarycentricDiscretize
        .call(BarycentricRequest {
            density: vec![2.0; 11],
            du: 1.0,
            mass_per_atom: 1.0,
        })
        .unwrap();
    assert_eq!(out.atoms.len(), 20);
    assert!((out.total_mass - 20.0).abs() <= TOL);
    assert!((out.first_moment - 10.0).abs() <= TOL);
    assert!(out.atoms.iter().all(|a| (a.mass - 1.0).abs() <= TOL));
    let err = BarycentricDiscretize
        .call(BarycentricRequest {
            density: vec![-1.0, 1.0],
            du: 1.0,
            mass_per_atom: 1.0,
        })
        .unwrap_err();
    assert!(err.to_string().contains("non-negative"));
    let err = BarycentricDiscretize
        .call(BarycentricRequest {
            density: vec![1.0, 1.0],
            du: 0.0,
            mass_per_atom: 1.0,
        })
        .unwrap_err();
    assert!(err.to_string().contains("du"));
}

#[test]
fn scanlines_map_to_mm_positions() {
    let rows: Vec<&[f64]> = vec![&[2.0, 2.0, 2.0], &[0.0, 0.0, 0.0], &[1.0, 3.0, 1.0]];
    let out = barycentric_discretize_scanlines(&rows, 0.5, 1.0);
    assert_eq!(out.len(), 3);
    assert_eq!(out[1].len(), 0);
    assert!(out[0].iter().all(|a| a.y == 0.0 && a.mass > 0.0));
    assert!(out[2].iter().all(|a| a.y == 1.0));
    // Row 0: mass 4 at density 2 -> 4 unit atoms: widths 0.25 each.
    let xs: Vec<f64> = out[0].iter().map(|a| a.x).collect();
    assert_eq!(xs.len(), 4);
    assert!((xs[0] - 0.125).abs() <= TOL && (xs[3] - 0.875).abs() <= TOL);
}

#[test]
fn streamline_maps_arc_length_to_polyline() {
    // L-shaped polyline: (0,0) -> (2,0) -> (2,2), ds = 0.5.
    let points = [[0.0, 0.0], [2.0, 0.0], [2.0, 2.0]];
    let density = vec![1.0; 9]; // samples at 0, .5, 1, ..., 4
    let atoms = barycentric_discretize_streamline(&points, &density, 0.5, 1.0);
    // 8 unit atoms at arc positions 0.25, 0.75, 1.25, 1.75, 2.25, ...
    assert_eq!(atoms.len(), 8);
    let first = atoms[0];
    assert!((first.x - 0.25).abs() <= TOL && first.y == 0.0 && first.mass == 1.0);
    let corner = atoms[4]; // arc position 2.25 -> up the second leg
    assert!((corner.x - 2.0).abs() <= TOL && (corner.y - 0.25).abs() <= TOL);
    let last = atoms[7];
    assert!((last.x - 2.0).abs() <= TOL && (last.y - 1.75).abs() <= TOL);
    let _ = Atom { pos: 0.0, mass: 0.0 };
}
