//! LeJEPA objective pieces for an Ops-generic encoder: SIGReg, the view
//! invariance term, a projector MLP, and the [`Views`] trait that samples
//! observations of one latent state.
//!
//! Source: Balestriero & LeCun, *LeJEPA: Provable and Scalable
//! Self-Supervised Learning Without the Heuristics*, arXiv 2511.08544.
//!
//! Everything is written over [`Ops`], so on a [`modgrad_autograd::Tape`] the
//! gradient flows through whatever produced the embeddings (e.g. a CMM's LTM
//! bank, `CmmMemory::ltm_mean`).
//!
//! ## SIGReg (Sketched Isotropic Gaussian Regularisation)
//!
//! For embeddings `Z [N, D]` and `K` unit directions `a_k` (columns of
//! `A [D, K]`, drawn fresh per call by [`random_directions`]):
//!
//! ```text
//! y_nk      = z_n · a_k
//! φ̂_k(t)    = (1/N) Σ_n cos(t·y_nk)  +  i (1/N) Σ_n sin(t·y_nk)
//! φ(t)      = exp(−t²/2)                                   (CF of N(0,1))
//! EP_k      = N · Σ_j  w_j · |φ̂_k(t_j) − φ(t_j)|²
//! SIGReg(Z) = (1/K) Σ_k EP_k
//! ```
//!
//! `EP_k` is the Epps–Pulley statistic of the 1-D projection against
//! N(0,1), with the integral `∫ |φ̂(t) − φ(t)|² ω(t) dt` under the Gaussian
//! window `ω(t) = exp(−t²/2)` discretised by the trapezoid rule on a fixed
//! grid ([`EppsPulleyGrid::lejepa`]: 17 equispaced points on `[−5, 5]`,
//! spacing `h = 0.625`, trapezoid weights `h` inside and `h/2` at the two
//! ends, each multiplied by `ω(t_j)`). Grid, window and the factor `N` follow
//! the reference implementation listed in the paper (`torch.linspace(-5, 5,
//! 17)`, `err · exp_f`, `torch.trapz(err, t) · N`).
//!
//! Scale: under the null (`Z ~ N(0, I)`) `E|φ̂ − φ|² = (1 − e^{−t²})/N`, so
//! `E[SIGReg] ≈ ∫ (1 − e^{−t²}) e^{−t²/2} dt = √(2π) − √(2π/3) ≈ 1.06`,
//! independent of `N`; for a constant embedding at 0 it is
//! `N · (√(2π) − 2√π + √(2π/3)) ≈ 0.409·N`. [`sigreg`] returns the `N`-scaled
//! statistic; divide by `N` for the bare integral (→ 0 under the null).
//!
//! ## Invariance
//!
//! [`invariance`]: given `V` views `[N, D]` each, the first `n_global` of
//! them global, the target is the mean of the global views (no stop-gradient:
//! the gradient flows into the target too), and the term is the mean over all
//! `V` views (globals included) and the `N` rows of the squared distance to
//! it; [`InvReduce`] picks whether the squared distance is summed over `D`
//! (the Euclidean squared distance) or averaged over `D` (the paper's
//! reference code, `(centers − emb).square().mean()`).

use modgrad_autograd::{Ops, Tensor};
use modgrad_compute::neuron::SimpleRng;

use super::params::{Init, ParamStore, P};

/// A source of observations of one latent state: given a state id and an
/// RNG, sample `k` observations. What an observation is (token ids, an image
/// crop, …) and how the `k` relate (e.g. the first few global, the rest
/// local) is the implementor's contract.
pub trait Views {
    type Obs;
    fn sample(&self, state: u64, k: usize, rng: &mut SimpleRng) -> Vec<Self::Obs>;
}

/// Quadrature for the Epps–Pulley integral: nodes `t_j` and weights `w_j`
/// with the Gaussian window already folded into `w_j`.
#[derive(Debug, Clone, PartialEq)]
pub struct EppsPulleyGrid {
    pub points: Vec<f32>,
    pub weights: Vec<f32>,
}

impl EppsPulleyGrid {
    /// Trapezoid rule on `n` equispaced points over `[−t_max, t_max]`, window
    /// `exp(−t²/2)`.
    pub fn trapezoid(t_max: f32, n: usize) -> Self {
        assert!(n >= 2 && t_max > 0.0, "Epps–Pulley grid needs n ≥ 2 and t_max > 0");
        let h = 2.0 * t_max / (n - 1) as f32;
        let points: Vec<f32> = (0..n).map(|j| -t_max + h * j as f32).collect();
        let weights = points.iter().enumerate().map(|(j, &t)| {
            let trap = if j == 0 || j == n - 1 { 0.5 * h } else { h };
            trap * (-0.5 * t * t).exp()
        }).collect();
        Self { points, weights }
    }

    /// LeJEPA's grid: 17 points on `[−5, 5]`.
    pub fn lejepa() -> Self { Self::trapezoid(5.0, 17) }
}

impl Default for EppsPulleyGrid {
    fn default() -> Self { Self::lejepa() }
}

/// `k` directions in `R^d`, each `N(0, I)` normalised to unit length,
/// as the columns of a `[d, k]` tensor.
pub fn random_directions(d: usize, k: usize, rng: &mut SimpleRng) -> Tensor {
    let mut a: Vec<f32> = (0..d * k).map(|_| rng.next_normal()).collect();
    for c in 0..k {
        let n = (0..d).map(|r| a[r * k + c] * a[r * k + c]).sum::<f32>().sqrt().max(1e-12);
        for r in 0..d { a[r * k + c] /= n; }
    }
    Tensor::from_slice(&a, d, k)
}

/// SIGReg of `z [N, D]` on the given directions `dirs [D, K]` (see the
/// module docs for the exact formula). Returns a `[1, 1]` value.
pub fn sigreg<O: Ops>(o: &mut O, z: &O::Val, dirs: &Tensor, grid: &EppsPulleyGrid) -> O::Val {
    let (n, d) = o.shape(z);
    assert!(n >= 1, "SIGReg needs at least one row");
    assert_eq!(dirs.rows, d, "SIGReg: directions are [{} × K], embeddings are [N × {d}]", dirs.rows);
    let k = dirs.cols;
    let a = o.constant(dirs.clone());
    let y = o.matmul(z, &a); // [N, K]
    let mean_rows = o.constant(Tensor::from_slice(&vec![1.0 / n as f32; n], 1, n));
    let mut acc: Option<O::Val> = None;
    for (&t, &w) in grid.points.iter().zip(&grid.weights) {
        let ty = o.scalar_mul(&y, t);
        let c = o.cos(&ty);
        let s = o.sin(&ty);
        let c = o.matmul(&mean_rows, &c); // [1, K]
        let s = o.matmul(&mean_rows, &s);
        let dc = o.add_scalar(&c, -(-0.5 * t * t).exp());
        let re = o.mul(&dc, &dc);
        let im = o.mul(&s, &s);
        let err = o.add(&re, &im);
        let err = o.scalar_mul(&err, w);
        acc = Some(match acc { None => err, Some(a) => o.add(&a, &err) });
    }
    let tot = o.sum(&acc.expect("non-empty grid"));
    o.scalar_mul(&tot, n as f32 / k as f32)
}

/// [`sigreg`] on `k` fresh directions drawn from `rng`.
pub fn sigreg_sampled<O: Ops>(o: &mut O, z: &O::Val, k: usize, rng: &mut SimpleRng, grid: &EppsPulleyGrid) -> O::Val {
    let (_, d) = o.shape(z);
    let dirs = random_directions(d, k, rng);
    sigreg(o, z, &dirs, grid)
}

/// How [`invariance`] reduces the squared difference over embedding dims.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InvReduce {
    /// `‖z − c‖²` (sum over dims).
    SquaredDistance,
    /// `‖z − c‖² / D` (LeJEPA reference code).
    PerDim,
}

/// Mean over views and rows of the squared distance of every view to the mean
/// of the first `n_global` views. `views[v]` is `[N, D]`. Returns `[1, 1]`.
pub fn invariance<O: Ops>(o: &mut O, views: &[O::Val], n_global: usize, reduce: InvReduce) -> O::Val {
    assert!(n_global >= 1 && n_global <= views.len(), "invariance: n_global {n_global} of {} views", views.len());
    let (n, d) = o.shape(&views[0]);
    let mut c = views[0].clone();
    for v in &views[1..n_global] { c = o.add(&c, v); }
    let c = o.scalar_mul(&c, 1.0 / n_global as f32);
    let mut acc: Option<O::Val> = None;
    for v in views {
        assert_eq!(o.shape(v), (n, d), "invariance: views differ in shape");
        let dv = o.sub(v, &c);
        let sq = o.mul(&dv, &dv);
        let s = o.sum(&sq);
        acc = Some(match acc { None => s, Some(a) => o.add(&a, &s) });
    }
    let per = match reduce { InvReduce::SquaredDistance => 1.0, InvReduce::PerDim => 1.0 / d as f32 };
    o.scalar_mul(&acc.unwrap(), per / (views.len() * n) as f32)
}

/// Two-layer MLP projector `d_in → hidden → out`: `W₂ · GELU(W₁ x + b₁) + b₂`.
#[derive(Debug, Clone)]
pub struct Projector {
    w1: P, b1: P, w2: P, b2: P,
    pub d_in: usize,
    pub hidden: usize,
    pub out: usize,
}

impl Projector {
    /// Register under `{prefix}.*`; weights `N(0, 1/fan_in)`, biases zero.
    pub fn build(prefix: &str, d_in: usize, hidden: usize, out: usize, store: &mut ParamStore, rng: &mut SimpleRng) -> Self {
        let n = |x: &str| format!("{prefix}.{x}");
        let w1 = store.add(n("w1"), hidden, d_in, Init::Normal(1.0 / (d_in as f32).sqrt()), rng);
        let b1 = store.add(n("b1"), 1, hidden, Init::Zeros, rng);
        let w2 = store.add(n("w2"), out, hidden, Init::Normal(1.0 / (hidden as f32).sqrt()), rng);
        let b2 = store.add(n("b2"), 1, out, Init::Zeros, rng);
        Self { w1, b1, w2, b2, d_in, hidden, out }
    }

    /// `x [N, d_in]` → `[N, out]`.
    pub fn forward<O: Ops>(&self, o: &mut O, p: &[O::Val], x: &O::Val) -> O::Val {
        let h = o.linear(x, &p[self.w1.0], Some(&p[self.b1.0]));
        let h = o.gelu(&h);
        o.linear(&h, &p[self.w2.0], Some(&p[self.b2.0]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use modgrad_autograd::{Eager, Tape};

    fn normal(n: usize, d: usize, seed: u64) -> Vec<f32> {
        let mut r = SimpleRng::new(seed);
        (0..n * d).map(|_| r.next_normal()).collect()
    }

    fn sig_eager(z: &[f32], n: usize, d: usize, dirs: &Tensor) -> f32 {
        let mut e = Eager;
        let zv = e.constant(Tensor::from_slice(z, n, d));
        sigreg(&mut e, &zv, dirs, &EppsPulleyGrid::lejepa()).data[0]
    }

    /// Brute force in f64, straight from the formula in the module docs.
    fn sig_brute(z: &[f32], n: usize, d: usize, dirs: &Tensor) -> f64 {
        let g = EppsPulleyGrid::lejepa();
        let k = dirs.cols;
        let mut tot = 0.0f64;
        for c in 0..k {
            let y: Vec<f64> = (0..n).map(|i| (0..d).map(|r| z[i * d + r] as f64 * dirs.data[r * k + c] as f64).sum()).collect();
            for (&t, &w) in g.points.iter().zip(&g.weights) {
                let t = t as f64;
                let re = y.iter().map(|v| (t * v).cos()).sum::<f64>() / n as f64 - (-0.5 * t * t).exp();
                let im = y.iter().map(|v| (t * v).sin()).sum::<f64>() / n as f64;
                tot += w as f64 * (re * re + im * im);
            }
        }
        tot * n as f64 / k as f64
    }

    #[test]
    fn grid_is_lejepa_trapezoid() {
        let g = EppsPulleyGrid::lejepa();
        assert_eq!(g.points.len(), 17);
        assert!((g.points[0] + 5.0).abs() < 1e-6 && (g.points[16] - 5.0).abs() < 1e-6 && g.points[8].abs() < 1e-6);
        // Σ w ≈ ∫ exp(−t²/2) dt = √(2π).
        let s: f32 = g.weights.iter().sum();
        assert!((s - (2.0 * std::f32::consts::PI).sqrt()).abs() < 1e-3, "Σw = {s}");
    }

    #[test]
    fn directions_are_unit_and_fresh() {
        let mut rng = SimpleRng::new(3);
        let a = random_directions(7, 5, &mut rng);
        for c in 0..5 { let n: f32 = (0..7).map(|r| a.data[r * 5 + c].powi(2)).sum(); assert!((n - 1.0).abs() < 1e-5); }
        let b = random_directions(7, 5, &mut rng);
        assert_ne!(a.data, b.data, "directions must be drawn fresh per call");
    }

    #[test]
    fn sigreg_matches_brute_force() {
        let (n, d) = (9, 5);
        let z: Vec<f32> = normal(n, d, 1).iter().map(|v| 0.7 * v + 0.2).collect();
        let dirs = random_directions(d, 6, &mut SimpleRng::new(2));
        let (a, b) = (sig_eager(&z, n, d, &dirs) as f64, sig_brute(&z, n, d, &dirs));
        assert!((a - b).abs() < 1e-4 * b.max(1.0), "ops {a} vs brute {b}");
    }

    #[test]
    fn sigreg_small_for_gaussian_large_for_collapse() {
        let (n, d, k) = (2048, 16, 256);
        let dirs = random_directions(d, k, &mut SimpleRng::new(5));
        let gauss = sig_eager(&normal(n, d, 4), n, d, &dirs);
        // Null expectation √(2π) − √(2π/3) ≈ 1.059 (N-scaled); bare integral ≈ 0.
        let null = (2.0 * std::f32::consts::PI).sqrt() - (2.0 * std::f32::consts::PI / 3.0).sqrt();
        assert!((gauss - null).abs() < 0.25 * null, "N(0,I): {gauss} vs null expectation {null}");
        assert!(gauss / (n as f32) < 1e-3, "bare integral under the null {}", gauss / n as f32);
        // Constant embeddings: ≈ 0.409·N at 0, larger elsewhere.
        let zero = sig_eager(&vec![0.0; n * d], n, d, &dirs);
        assert!((zero / n as f32 - 0.409).abs() < 0.01, "constant-0: {} per row", zero / n as f32);
        let constant = sig_eager(&vec![0.3; n * d], n, d, &dirs);
        assert!(constant > 300.0 * gauss, "constant: {constant} vs gaussian {gauss}");
        // Collapsed to one direction (rank 1): still large.
        let mut r = SimpleRng::new(6);
        let rank1: Vec<f32> = (0..n).flat_map(|_| { let s = r.next_normal() * 2.0; (0..d).map(move |_| s) }).collect();
        let c1 = sig_eager(&rank1, n, d, &dirs);
        assert!(c1 > 50.0 * gauss, "rank-1: {c1} vs gaussian {gauss}");
        // Scaled Gaussian (wrong variance) is penalised too.
        let wide: Vec<f32> = normal(n, d, 7).iter().map(|v| 3.0 * v).collect();
        assert!(sig_eager(&wide, n, d, &dirs) > 50.0 * gauss);
    }

    fn fd_check(z: &[f32], n: usize, d: usize, f: &dyn Fn(&mut Tape, modgrad_autograd::Var) -> modgrad_autograd::Var) -> f32 {
        let mut t = Tape::new();
        let zv = t.leaf(Tensor::from_slice(z, n, d));
        let root = f(&mut t, zv);
        let g = t.backward(root).get(zv).data.clone();
        let eval = |zz: &[f32]| { let mut t = Tape::new(); let zv = t.leaf(Tensor::from_slice(zz, n, d)); let r = f(&mut t, zv); t.vals[r.0].data[0] };
        let mut worst = 0.0f32;
        let mut zz = z.to_vec();
        for i in 0..z.len() {
            let mut best = f32::MAX;
            for eps in [1e-2f32, 3e-3] {
                let o = zz[i];
                zz[i] = o + eps; let lp = eval(&zz);
                zz[i] = o - eps; let lm = eval(&zz);
                zz[i] = o;
                let fd = (lp - lm) / (2.0 * eps);
                best = best.min((fd - g[i]).abs() / fd.abs().max(g[i].abs()).max(1e-2));
            }
            worst = worst.max(best);
        }
        worst
    }

    #[test]
    fn sigreg_gradients_match_finite_differences() {
        let (n, d) = (7, 5);
        let z: Vec<f32> = normal(n, d, 11).iter().map(|v| 0.8 * v + 0.1).collect();
        // Directions fixed across evaluations (the same RNG state every time).
        let dirs = random_directions(d, 8, &mut SimpleRng::new(12));
        let g = EppsPulleyGrid::lejepa();
        let worst = fd_check(&z, n, d, &|t, zv| sigreg(t, &zv, &dirs, &g));
        assert!(worst < 2e-2, "SIGReg FD worst rel {worst}");
        // sigreg_sampled with a cloned RNG is the same function.
        let worst = fd_check(&z, n, d, &|t, zv| sigreg_sampled(t, &zv, 8, &mut SimpleRng::new(12), &g));
        assert!(worst < 2e-2, "SIGReg (sampled) FD worst rel {worst}");
    }

    #[test]
    fn invariance_value_and_gradients() {
        let (n, d, v, ng) = (3, 4, 5, 2);
        let z = normal(v * n, d, 21);
        for reduce in [InvReduce::SquaredDistance, InvReduce::PerDim] {
            let f = |t: &mut Tape, zv: modgrad_autograd::Var| {
                let views: Vec<_> = (0..v).map(|k| t.slice_reshape(zv, k * n * d, n, d)).collect();
                invariance(t, &views, ng, reduce)
            };
            // Value vs brute force.
            let mut tt = Tape::new();
            let zv = tt.leaf(Tensor::from_slice(&z, v * n, d));
            let r = f(&mut tt, zv);
            let mut want = 0.0f64;
            for k in 0..v { for i in 0..n { for j in 0..d {
                let c = (0..ng).map(|g| z[(g * n + i) * d + j] as f64).sum::<f64>() / ng as f64;
                want += (z[(k * n + i) * d + j] as f64 - c).powi(2);
            } } }
            want /= (v * n) as f64;
            if reduce == InvReduce::PerDim { want /= d as f64; }
            assert!((tt.vals[r.0].data[0] as f64 - want).abs() < 1e-4 * want.max(1.0));
            let worst = fd_check(&z, v * n, d, &f);
            assert!(worst < 2e-2, "invariance FD worst rel {worst} ({reduce:?})");
        }
        // Identical views: zero.
        let one = normal(n, d, 22);
        let mut e = Eager;
        let views: Vec<Tensor> = (0..v).map(|_| Tensor::from_slice(&one, n, d)).collect();
        assert!(invariance(&mut e, &views, ng, InvReduce::SquaredDistance).data[0].abs() < 1e-10);
    }

    #[test]
    fn projector_gradients_flow_and_match_fd() {
        let (n, d) = (3, 6);
        let mut st = ParamStore::new();
        let pr = Projector::build("proj", d, 8, 5, &mut st, &mut SimpleRng::new(30));
        let z = normal(n, d, 31);
        let dirs = random_directions(5, 4, &mut SimpleRng::new(32));
        let g = EppsPulleyGrid::lejepa();
        let loss = |st: &ParamStore, t: &mut Tape| -> (modgrad_autograd::Var, Vec<modgrad_autograd::Var>) {
            let leaves = st.lift_tape(t);
            let zv = t.leaf(Tensor::from_slice(&z, n, d));
            let y = pr.forward(t, &leaves, &zv);
            let s = sigreg(t, &y, &dirs, &g);
            (s, leaves)
        };
        let mut t = Tape::new();
        let (root, leaves) = loss(&st, &mut t);
        let grads = st.collect_grads(&t.backward(root), &leaves);
        let mut worst = 0.0f32;
        for i in 0..st.data.len() {
            let mut best = f32::MAX;
            for eps in [1e-2f32, 3e-3] {
                let o = st.data[i];
                st.data[i] = o + eps; let mut t = Tape::new(); let (r, _) = loss(&st, &mut t); let lp = t.vals[r.0].data[0];
                st.data[i] = o - eps; let mut t = Tape::new(); let (r, _) = loss(&st, &mut t); let lm = t.vals[r.0].data[0];
                st.data[i] = o;
                let fd = (lp - lm) / (2.0 * eps);
                best = best.min((fd - grads[i]).abs() / fd.abs().max(grads[i].abs()).max(1e-2));
            }
            worst = worst.max(best);
        }
        assert!(worst < 2e-2, "projector+SIGReg FD worst rel {worst}");
    }

    /// e = mean of the LTM rows after the last step: matches a manual mean,
    /// `ltm_rows` is the batch-major view, and SIGReg + invariance on a
    /// projector of e gradcheck through the whole CMM.
    #[test]
    fn ltm_embedding_and_lejepa_gradcheck_through_cmm() {
        use crate::cmm::{CmmConfig, CmmMemory, CoreOptions, Ctm, CtmCoreConfig, Reset, Residual};
        let (batch, d_in, ticks) = (3, 4, 3);
        let cfg = CtmCoreConfig { d_in, d: 8, m_s: 3, nlm_hidden: 1, n_sync: 8, out_dims: 2, syn_depth: 1 };
        let mcfg = CmmConfig { m_l: 4, blocks: 1, heads: 2, residual: Residual::Plain, ..Default::default() };
        let mut st = ParamStore::new();
        let mut rng = SimpleRng::new(40);
        let ctm: Ctm<CmmMemory> = Ctm::build_with("ctm", cfg, CoreOptions::cmm_paper(), &mcfg, &mut st, &mut rng);
        let pr = Projector::build("proj", 8, 6, 5, &mut st, &mut rng);
        let xs: Vec<Vec<f32>> = (0..2 * ticks).map(|t| (0..batch * d_in).map(|i| ((t * 7 + i) as f32 * 0.31).sin()).collect()).collect();
        let dirs = random_directions(5, 6, &mut SimpleRng::new(41));
        let g = EppsPulleyGrid::lejepa();
        // Two "views" of each of `batch` states: ticks 0..3 and 3..6.
        let loss = |st: &ParamStore, t: &mut Tape| -> (modgrad_autograd::Var, Vec<modgrad_autograd::Var>, Tensor, Tensor) {
            let leaves = st.lift_tape(t);
            let mut zs = Vec::new();
            let (mut e_last, mut rows_last) = (None, None);
            for v in 0..2 {
                let mut s = ctm.init(t, &leaves, batch, &Reset::Learned);
                for x in &xs[v * ticks..(v + 1) * ticks] {
                    let xv = t.leaf(Tensor::from_slice(x, batch, d_in));
                    ctm.tick(t, &leaves, &mut s, &xv, batch);
                }
                let e = ctm.mem.ltm_mean(t, s.memory(), batch);
                let rows = ctm.mem.ltm_rows(t, s.memory(), batch);
                e_last = Some(t.vals[e.0].clone());
                rows_last = Some((t.vals[rows.0].clone(), t.vals[s.memory().b.0].clone()));
                zs.push(pr.forward(t, &leaves, &e));
            }
            let inv = invariance(t, &zs, 1, InvReduce::SquaredDistance);
            let all = t.vcat(&zs);
            let sg = sigreg(t, &all, &dirs, &g);
            let sg = t.scalar_mul(sg, 0.1);
            let root = t.add(inv, sg);
            let (rows, bank) = rows_last.unwrap();
            let _ = rows;
            (root, leaves, e_last.unwrap(), bank)
        };
        let mut t = Tape::new();
        let (root, leaves, e, bank) = loss(&st, &mut t);
        // Manual mean over the token-major bank.
        for b in 0..batch { for j in 0..8 {
            let m: f32 = (0..4).map(|m| bank.data[(m * batch + b) * 8 + j]).sum::<f32>() / 4.0;
            assert!((m - e.data[b * 8 + j]).abs() < 1e-6);
        } }
        let grads = st.collect_grads(&t.backward(root), &leaves);
        // Gradient reaches the CMM's own parameters.
        let bank_grad: f32 = st.entries.iter().filter(|en| en.name.starts_with("cmm.")).map(|en| grads[en.offset..en.offset + en.rows * en.cols].iter().map(|x| x.abs()).sum::<f32>()).sum();
        assert!(bank_grad > 0.0, "no gradient into the CMM");
        let mut probe = SimpleRng::new(42);
        let mut worst = 0.0f32;
        for _ in 0..60 {
            let i = probe.below(st.data.len());
            let mut best = f32::MAX;
            for eps in [3e-3f32, 1e-3] {
                let o = st.data[i];
                st.data[i] = o + eps; let mut t = Tape::new(); let (r, ..) = loss(&st, &mut t); let lp = t.vals[r.0].data[0];
                st.data[i] = o - eps; let mut t = Tape::new(); let (r, ..) = loss(&st, &mut t); let lm = t.vals[r.0].data[0];
                st.data[i] = o;
                let fd = (lp - lm) / (2.0 * eps);
                best = best.min((fd - grads[i]).abs() / fd.abs().max(grads[i].abs()).max(1e-2));
            }
            worst = worst.max(best);
        }
        assert!(worst < 5e-2, "CMM→e→projector→LeJEPA FD worst rel {worst}");
        // ltm_rows is the batch-major permutation of the bank.
        let mut e2 = modgrad_autograd::Eager;
        let p = st.lift(&mut e2);
        let mut s = ctm.init(&mut e2, &p, batch, &Reset::Learned);
        for x in &xs[..ticks] { let xv = Tensor::from_slice(x, batch, d_in); ctm.tick(&mut e2, &p, &mut s, &xv, batch); }
        let rows = ctm.mem.ltm_rows(&mut e2, s.memory(), batch);
        for b in 0..batch { for m in 0..4 { for j in 0..8 {
            assert_eq!(rows.data[(b * 4 + m) * 8 + j], s.memory().b.data[(m * batch + b) * 8 + j]);
        } } }
    }
}
