//! Correctness harness for the V-cycle combinator, on a problem with a KNOWN
//! answer (1D Poisson, exact solution 0). If restriction/prolongation/recursion
//! are wired wrong, a V-cycle diverges or stalls — so convergence in a handful
//! of cycles, independent of N, is a real proof the primitive is correct in our
//! engine. Mirrors the standalone go/no-go that decided the direction.

use modgrad_sheaf::multigrid::{LevelOps, VCycle};

const OMEGA: f64 = 2.0 / 3.0; // weighted-Jacobi smoothing factor

/// One level of a 1D Poisson hierarchy: A_j = (2u_j - u_{j-1} - u_{j+1}) / h^2,
/// Dirichlet-0 boundary, `n` interior points.
struct Poisson1D {
    n: usize,
    h: f64,
}

impl LevelOps for Poisson1D {
    fn len(&self) -> usize {
        self.n
    }

    fn smooth(&self, u: &mut [f64], rhs: &[f64], iters: usize) {
        let n = self.n;
        let hh = self.h * self.h;
        let mut next = vec![0.0; n];
        for _ in 0..iters {
            for j in 0..n {
                let l = if j > 0 { u[j - 1] } else { 0.0 };
                let r = if j + 1 < n { u[j + 1] } else { 0.0 };
                // u_j += w * (rhs_j - A u_j) / diag,  diag = 2/h^2
                next[j] = (1.0 - OMEGA) * u[j] + OMEGA * (0.5 * (l + r) + 0.5 * hh * rhs[j]);
            }
            u.copy_from_slice(&next);
        }
    }

    fn residual(&self, u: &[f64], rhs: &[f64]) -> Vec<f64> {
        let inv = 1.0 / (self.h * self.h);
        (0..self.n)
            .map(|j| {
                let l = if j > 0 { u[j - 1] } else { 0.0 };
                let r = if j + 1 < self.n { u[j + 1] } else { 0.0 };
                rhs[j] - (2.0 * u[j] - l - r) * inv
            })
            .collect()
    }

    fn restrict(&self, fine: &[f64]) -> Vec<f64> {
        let nc = (self.n - 1) / 2;
        (0..nc)
            .map(|jc| 0.25 * fine[2 * jc] + 0.5 * fine[2 * jc + 1] + 0.25 * fine[2 * jc + 2])
            .collect()
    }

    fn prolong(&self, coarse: &[f64]) -> Vec<f64> {
        let n = self.n;
        let mut ef = vec![0.0; n];
        for (jc, &c) in coarse.iter().enumerate() {
            ef[2 * jc + 1] = c; // coincident points
        }
        for jf in (0..n).step_by(2) {
            let left = if jf >= 1 { coarse[(jf - 1) / 2] } else { 0.0 };
            let right = if jf + 1 < n { coarse[jf / 2] } else { 0.0 };
            ef[jf] = 0.5 * (left + right); // linear interpolation
        }
        ef
    }
}

/// Build a geometric hierarchy from `n_fine` (must be 2^k - 1) down to <= 15.
fn hierarchy(n_fine: usize) -> Vec<Box<dyn LevelOps>> {
    let mut levels: Vec<Box<dyn LevelOps>> = Vec::new();
    let mut n = n_fine;
    loop {
        let h = 1.0 / (n as f64 + 1.0);
        levels.push(Box::new(Poisson1D { n, h }));
        if n <= 15 {
            break;
        }
        n = (n - 1) / 2;
    }
    levels
}

/// The global low-frequency mode sin(pi x) — the "coordinate the two ends"
/// signal that a flat smoother stalls on.
fn low_mode(n: usize) -> Vec<f64> {
    (0..n)
        .map(|j| ((j + 1) as f64 * std::f64::consts::PI / (n + 1) as f64).sin())
        .collect()
}

fn norm(u: &[f64]) -> f64 {
    u.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// Flat weighted-Jacobi sweeps to reduce the mode by `tol` (the O(N^2) baseline).
fn flat_sweeps(n: usize, tol: f64, cap: usize) -> usize {
    let lvl = Poisson1D { n, h: 1.0 / (n as f64 + 1.0) };
    let mut u = low_mode(n);
    let rhs = vec![0.0; n];
    let n0 = norm(&u);
    for k in 1..=cap {
        lvl.smooth(&mut u, &rhs, 1);
        if norm(&u) / n0 < tol {
            return k;
        }
    }
    cap
}

#[test]
fn vcycle_kills_global_mode_in_constant_cycles() {
    let tol = 1e-6;
    let vc = VCycle::default();
    let mut counts = Vec::new();

    for &n in &[63usize, 255, 1023] {
        let levels = hierarchy(n);
        let mut u = low_mode(n);
        let rhs = vec![0.0; n];
        let cycles = vc.solve(&levels, &mut u, &rhs, tol, 100, |x| norm(x));
        println!("N={:>5}  V-cycles={:>3}  final ‖u‖={:.2e}", n, cycles, norm(&u));
        counts.push(cycles);

        // Converged (didn't hit the cap) — proves restrict/prolong are correct.
        assert!(cycles < 100, "V-cycle failed to converge at N={n} (bad transfer op?)");
        // O(1) reach: a handful of cycles regardless of domain width.
        assert!(cycles <= 12, "V-cycle took {cycles} at N={n} — not O(1)");
    }

    // Independence of N: the 16x-wider domain must not need materially more cycles.
    let (small, big) = (counts[0], counts[2]);
    assert!(big <= small + 2, "V-cycle count grew with N ({small} -> {big}) — reach not scale-free");
}

#[test]
fn flat_smoother_stalls_showing_the_coordination_horizon() {
    // The contrast: the flat smoother's sweep count blows up ~O(N^2). Tested at
    // modest N so the test stays fast; the trend is the point.
    let tol = 1e-6;
    let s63 = flat_sweeps(63, tol, 2_000_000);
    let s255 = flat_sweeps(255, tol, 2_000_000);
    println!("flat sweeps: N=63 -> {s63}, N=255 -> {s255}  (ratio {:.1}x)", s255 as f64 / s63 as f64);

    // Doubling N twice (63 -> 255) should quadruple twice -> ~16x more sweeps.
    assert!(s255 > s63 * 8, "flat smoother did not blow up with N ({s63} -> {s255})");
    // And it's far worse than the V-cycle's ~2-5 cycles — the whole point.
    assert!(s255 > 100_000, "expected the flat smoother to need >>1e5 sweeps at N=255");
}
