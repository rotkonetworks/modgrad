//! Multigrid V-cycle — the "pooling" the flat Sheaf is missing.
//!
//! A weight-tied smoother (our ADMM K-sweeps, the CTM's ticks) kills local
//! high-frequency error fast but STALLS on the global low-frequency mode at
//! O(N^2) sweeps — the coordination horizon that pins OOD-by-size at ~0%.
//! Restricting the residual to a coarse level, (approximately) solving there,
//! and prolonging the correction back kills that global mode in O(1) cycles,
//! independent of N. Measured 700_000x–2_200_000x at N=1023 (see the memory
//! `multigrid-reach-confirmed`); this module is that result made reusable.
//!
//! The combinator is generic: a caller supplies the per-level operations via
//! [`LevelOps`]. It's verified on a Poisson hierarchy in `tests/multigrid.rs`
//! (a problem with a known answer, so a wrong restrict/prolong can't hide). The
//! learned-Sheaf level (restriction maps == the encoder's per-edge maps, coarse
//! operator == pooled agents) is the next instantiation.

/// Operations for one grid level of a multigrid hierarchy. The same operator
/// family lives at every level, differing only in resolution.
pub trait LevelOps {
    /// Degrees of freedom at this level.
    fn len(&self) -> usize;
    /// True when this level holds no unknowns.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Damped relaxation toward `A u = rhs`: `iters` in-place smoothing sweeps.
    /// This is the ADMM sweep / weighted-Jacobi / whatever the level's operator is.
    fn smooth(&self, u: &mut [f64], rhs: &[f64], iters: usize);
    /// Residual `rhs - A u` at this level.
    fn residual(&self, u: &[f64], rhs: &[f64]) -> Vec<f64>;
    /// Restrict a fine-level vector down to the next coarser level (pooling).
    fn restrict(&self, fine: &[f64]) -> Vec<f64>;
    /// Prolong a coarse-level vector up to this (fine) level; result has `len()`.
    fn prolong(&self, coarse: &[f64]) -> Vec<f64>;
}

/// V-cycle schedule: pre/post smoothing counts and the coarsest-level effort.
#[derive(Clone, Copy, Debug)]
pub struct VCycle {
    /// Pre-smoothing sweeps on the way down.
    pub nu1: usize,
    /// Post-smoothing sweeps on the way up.
    pub nu2: usize,
    /// Sweeps at the coarsest level — heavy enough to ~solve it exactly.
    pub coarse_iters: usize,
}

impl Default for VCycle {
    fn default() -> Self {
        Self { nu1: 2, nu2: 2, coarse_iters: 200 }
    }
}

impl VCycle {
    /// Apply one V-cycle over `levels[lvl..]`, correcting `u` toward `A u = rhs`
    /// at level `lvl`. Recurses to the coarsest level and back. `u.len()` and
    /// `rhs.len()` must equal `levels[lvl].len()`.
    pub fn run(&self, levels: &[Box<dyn LevelOps>], lvl: usize, u: &mut [f64], rhs: &[f64]) {
        debug_assert_eq!(u.len(), levels[lvl].len());
        debug_assert_eq!(rhs.len(), levels[lvl].len());

        // Coarsest level: smooth hard — stands in for an exact solve.
        if lvl + 1 == levels.len() {
            levels[lvl].smooth(u, rhs, self.coarse_iters);
            return;
        }

        // Down: pre-smooth, take the residual, restrict it to the coarse grid.
        levels[lvl].smooth(u, rhs, self.nu1);
        let r = levels[lvl].residual(u, rhs);
        let rc = levels[lvl].restrict(&r);

        // Coarse-grid correction: solve A_c e_c = r_c (recursively), start at 0.
        let mut ec = vec![0.0; rc.len()];
        self.run(levels, lvl + 1, &mut ec, &rc);

        // Up: prolong the correction, apply it, post-smooth.
        let ef = levels[lvl].prolong(&ec);
        debug_assert_eq!(ef.len(), u.len());
        for i in 0..u.len() {
            u[i] += ef[i];
        }
        levels[lvl].smooth(u, rhs, self.nu2);
    }

    /// Iterate V-cycles until `‖error‖` drops by `tol` or `max_cycles` is hit.
    /// Solving `A u = rhs` from initial guess `u`; `err` returns the quantity to
    /// monitor (e.g. residual norm, or ‖u‖ when the exact solution is 0).
    /// Returns the number of cycles run.
    pub fn solve(
        &self,
        levels: &[Box<dyn LevelOps>],
        u: &mut [f64],
        rhs: &[f64],
        tol: f64,
        max_cycles: usize,
        err: impl Fn(&[f64]) -> f64,
    ) -> usize {
        let e0 = err(u).max(1e-300);
        for k in 1..=max_cycles {
            self.run(levels, 0, u, rhs);
            if err(u) / e0 < tol {
                return k;
            }
        }
        max_cycles
    }
}
