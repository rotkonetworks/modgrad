//! K10: moment-preserving barycentric discretization.
//!
//! Given a non-negative 1-D density `p(u)` sampled at spacing `du` on
//! `[0, U]`, split it into intervals of (approximately) `mass_per_atom`
//! integrated mass -- cuts where the cumulative mass `N(u) = ∫p` crosses
//! multiples of `mass_per_atom` -- and replace each interval by ONE atom
//! at its barycentre `b = ∫u p du / ∫p du`.
//!
//! Each atom preserves the 0th and 1st moment of its interval exactly
//! (up to `f64` rounding), so for any probe `G` the discretisation error
//! is bounded by `½ · sup|G''| · Var(interval)` and shrinks as
//! `(width)²` when `mass_per_atom` is halved. In particular the error
//! against any *linear* probe is zero; quadratic and cosine probes only
//! improve with smaller atoms (a single barycentre atom cannot match a
//! second moment, so no quadratic exactness is claimed). The final
//! interval is a partial one when the total mass is not a multiple of
//! `mass_per_atom`; it keeps its actual (smaller) mass.
//!
//! On the (piecewise-linear interpolant of the) density, interval
//! boundaries are located exactly: within a cell `p` is linear, so the
//! mass/moment integrals and the cut fraction are closed-form
//! polynomials, never a search over sample points. A barycentre of a
//! positive-mass interval is always strictly inside that interval.
//!
//! Stage shape follows the Service/Filter section of
//! `docs/EMBROIDER_ANYTHING_KERNELS.md`: [`BarycentricDiscretize`] is a
//! [`Stage`], the pure function [`barycentric_discretize`] is the CPU
//! reference it delegates to, and [`validate`] is the single shared
//! input check. Positions are in the caller's units (mm for the
//! scanline/streamline helpers).

use std::fmt;

/// One discretised atom: a point mass at `pos` carrying `mass`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Atom {
    pub pos: f64,
    pub mass: f64,
}

/// A 2-D atom: a point mass at `(x, y)` carrying `mass` (positions in mm).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Atom2d {
    pub x: f64,
    pub y: f64,
    pub mass: f64,
}

/// Error returned by a [`Stage`] call on invalid input.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StageError(pub String);

impl fmt::Display for StageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "stage error: {}", self.0)
    }
}

impl std::error::Error for StageError {}

/// A synchronous batch stage ("service" in the doc's Service/Filter
/// section): plain `Result`, no async.
pub trait Stage<In, Out> {
    fn call(&self, req: In) -> Result<Out, StageError>;
}

/// Immutable request for [`BarycentricDiscretize`].
#[derive(Debug, Clone, PartialEq)]
pub struct BarycentricRequest {
    /// Density samples `p`, all finite and `>= 0`.
    pub density: Vec<f64>,
    /// Sample spacing (must be `> 0` and finite).
    pub du: f64,
    /// Target integrated mass per interval (must be `> 0` and finite).
    pub mass_per_atom: f64,
}

/// Immutable output of [`BarycentricDiscretize`].
#[derive(Debug, Clone, PartialEq)]
pub struct BarycentricOutput {
    pub atoms: Vec<Atom>,
    /// Total integrated mass `∫p du` (trapezoidal, piecewise-linear `p`).
    pub total_mass: f64,
    /// Total first moment `∫u p du`.
    pub first_moment: f64,
}

/// The K10 stage. Stateless; `call` validates and delegates to
/// [`barycentric_discretize`].
#[derive(Debug, Clone, Copy, Default)]
pub struct BarycentricDiscretize;

impl Stage<BarycentricRequest, BarycentricOutput> for BarycentricDiscretize {
    fn call(&self, req: BarycentricRequest) -> Result<BarycentricOutput, StageError> {
        validate(&req.density, req.du, req.mass_per_atom)?;
        let atoms = barycentric_discretize(&req.density, req.du, req.mass_per_atom);
        let (total_mass, first_moment) = total_moments(&req.density, req.du);
        Ok(BarycentricOutput {
            atoms,
            total_mass,
            first_moment,
        })
    }
}

/// Shared validity check; returns the error the stage reports.
fn validate(p: &[f64], du: f64, mass_per_atom: f64) -> Result<(), StageError> {
    if !du.is_finite() || du <= 0.0 {
        return Err(StageError("barycentric_discretize: du must be positive and finite".into()));
    }
    if !mass_per_atom.is_finite() || mass_per_atom <= 0.0 {
        return Err(StageError(
            "barycentric_discretize: mass_per_atom must be positive and finite".into(),
        ));
    }
    if p.iter().any(|&v| !v.is_finite() || v < 0.0) {
        return Err(StageError(
            "barycentric_discretize: density must be finite and non-negative".into(),
        ));
    }
    Ok(())
}

/// `(mass, first moment)` of the piecewise-linear interpolant of `p`
/// over `[0, (len-1) * du]`, by the trapezoid rule.
fn total_moments(p: &[f64], du: f64) -> (f64, f64) {
    let mut mass = 0.0;
    let mut moment = 0.0;
    for i in 0..p.len().saturating_sub(1) {
        let (m, f) = cell_integral(i as f64 * du, p[i], p[i + 1], du, 0.0, 1.0);
        mass += m;
        moment += f;
    }
    (mass, moment)
}

/// Exact `(mass, first moment)` of `p` restricted to the fraction
/// `[t0, t1]` of the cell starting at `u0` with endpoint densities
/// `p0`, `p1` and width `h`. `p` is linear in `t` within the cell, so
/// both integrals are closed-form polynomials in `t`.
fn cell_integral(u0: f64, p0: f64, p1: f64, h: f64, t0: f64, t1: f64) -> (f64, f64) {
    let dp = p1 - p0;
    let mass = h * (p0 * (t1 - t0) + dp * (t1 * t1 - t0 * t0) * 0.5);
    // Antiderivative of (u0 + h*s) * (p0 + dp*s) in s, times h.
    let f = |s: f64| u0 * p0 * s + (u0 * dp + h * p0) * s * s * 0.5 + h * dp * s * s * s / 3.0;
    (mass, h * (f(t1) - f(t0)))
}

/// Fraction `t1` in `[t0, 1]` at which the cell integral from `t0`
/// reaches mass `r` (precondition: `0 < r <=` full cell mass from `t0`).
/// Solves the quadratic mass polynomial for its root in range.
fn fraction_for_mass(p0: f64, p1: f64, h: f64, t0: f64, r: f64) -> f64 {
    let dp = p1 - p0;
    let a = h * dp * 0.5;
    let b = h * p0;
    let c = -h * (p0 * t0 + dp * t0 * t0 * 0.5) - r;
    if a == 0.0 {
        // Constant density in this cell (dp == 0); p0 > 0 here by the
        // precondition (a zero-density cell never reaches this).
        return t0 + r / b;
    }
    let disc = (b * b - 4.0 * a * c).max(0.0).sqrt();
    for t in [(-b + disc) / (2.0 * a), (-b - disc) / (2.0 * a)] {
        if t >= t0 - 1e-12 && t <= 1.0 + 1e-12 {
            return t.clamp(t0, 1.0);
        }
    }
    // Unreachable when `r` is within the cell; clamp defensively.
    1.0
}

/// Discretise density `p` (samples spaced `du`) into barycentric atoms
/// of target mass `mass_per_atom`. See the module docs.
///
/// Panics if `du` or `mass_per_atom` is non-positive/non-finite, or if
/// any sample is negative or non-finite. Fewer than two samples (no
/// interval) or zero total mass yields no atoms.
pub fn barycentric_discretize(p: &[f64], du: f64, mass_per_atom: f64) -> Vec<Atom> {
    assert!(
        du.is_finite() && du > 0.0,
        "barycentric_discretize: du must be positive and finite"
    );
    assert!(
        mass_per_atom.is_finite() && mass_per_atom > 0.0,
        "barycentric_discretize: mass_per_atom must be positive and finite"
    );
    assert!(
        p.iter().all(|&v| v.is_finite() && v >= 0.0),
        "barycentric_discretize: density must be finite and non-negative"
    );
    if p.len() < 2 {
        return Vec::new();
    }
    let (total_mass, _first_moment) = total_moments(p, du);
    if !(total_mass > 0.0) {
        return Vec::new();
    }

    // Stateless cut-walking: `cell`/`t_start` locate the start of the
    // next interval (a cut never stays inside acc_* state). For each
    // interval, walk forward computing whole-cell integrals until the
    // interval mass is reached, cutting inside the final cell with
    // `fraction_for_mass`. Zero-density cells contribute nothing.
    let mut atoms = Vec::new();
    let mut cell = 0usize;
    let mut t_start = 0.0f64;
    let mut cumulative_emitted = 0.0f64;
    loop {
        let target = mass_per_atom.min(total_mass - cumulative_emitted);
        if target <= 0.0 {
            break;
        }
        let mut mass = 0.0f64;
        let mut moment = 0.0f64;
        let mut i = cell;
        let mut t0 = t_start;
        let mut cut: Option<(usize, f64)> = None;
        while i + 1 < p.len() {
            let u0 = i as f64 * du;
            let (cm, cmo) = cell_integral(u0, p[i], p[i + 1], du, t0, 1.0);
            if cm == 0.0 {
                i += 1;
                t0 = 0.0;
                continue;
            }
            if mass + cm < target {
                mass += cm;
                moment += cmo;
                i += 1;
                t0 = 0.0;
                continue;
            }
            let t1 = fraction_for_mass(p[i], p[i + 1], du, t0, target - mass);
            let (pm, pmo) = cell_integral(u0, p[i], p[i + 1], du, t0, t1);
            mass += pm;
            moment += pmo;
            cut = Some((i, t1));
            break;
        }
        if mass <= 0.0 {
            break; // only zero-density cells remain
        }
        atoms.push(Atom { pos: moment / mass, mass });
        cumulative_emitted += mass;
        match cut {
            Some((i, t1)) => {
                cell = i;
                t_start = t1;
            }
            None => break, // consumed the domain entirely
        }
    }
    atoms
}
/// in mm. Empty rows yield empty atom lists.
pub fn barycentric_discretize_scanlines(
    rows: &[&[f64]],
    du: f64,
    mass_per_atom: f64,
) -> Vec<Vec<Atom2d>> {
    rows.iter()
        .enumerate()
        .map(|(j, row)| {
            barycentric_discretize(row, du, mass_per_atom)
                .into_iter()
                .map(|a| Atom2d {
                    x: a.pos,
                    y: j as f64 * du,
                    mass: a.mass,
                })
                .collect()
        })
        .collect()
}

/// 2-D helper: discretise a density sampled along a streamline polyline
/// at arc-length spacing `ds` (sample 0 at `points[0]`). Each atom's
/// arc-length position is mapped back onto the polyline, giving `(x, y)`
/// in the polyline's units (mm). Arc lengths past the end of the
/// polyline clamp to its last point.
pub fn barycentric_discretize_streamline(
    points: &[[f64; 2]],
    density: &[f64],
    ds: f64,
    mass_per_atom: f64,
) -> Vec<Atom2d> {
    assert!(!points.is_empty(), "streamline needs at least one point");
    assert!(
        ds.is_finite() && ds > 0.0,
        "barycentric_discretize_streamline: ds must be positive and finite"
    );
    barycentric_discretize(density, ds, mass_per_atom)
        .into_iter()
        .map(|a| {
            let (x, y) = point_at_arc_length(points, a.pos);
            Atom2d {
                x,
                y,
                mass: a.mass,
            }
        })
        .collect()
}

/// Point at arc length `s` along `points` (linear interpolation inside
/// the segment, clamped to the polyline ends).
fn point_at_arc_length(points: &[[f64; 2]], s: f64) -> (f64, f64) {
    if s <= 0.0 {
        return (points[0][0], points[0][1]);
    }
    let mut acc = 0.0;
    for w in points.windows(2) {
        let (dx, dy) = (w[1][0] - w[0][0], w[1][1] - w[0][1]);
        let seg = (dx * dx + dy * dy).sqrt();
        if seg == 0.0 {
            continue;
        }
        if s <= acc + seg {
            let t = (s - acc) / seg;
            return (w[0][0] + t * dx, w[0][1] + t * dy);
        }
        acc += seg;
    }
    let last = points[points.len() - 1];
    (last[0], last[1])
}
