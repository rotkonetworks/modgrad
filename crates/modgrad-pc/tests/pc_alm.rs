//! Correctness tests for PC / PC-ALM against BP and an independent f64
//! reference (finite differences, plain-PC gradient descent).

use modgrad_pc::{cosine, reference, rel_err, Act, InferCfg, Net, Rng};

fn rand_batch(d: usize, o: usize, bsz: usize, seed: u64) -> (Vec<f32>, Vec<f32>) {
    let mut rng = Rng::new(seed);
    let x = (0..bsz * d).map(|_| rng.normal()).collect();
    let y = (0..bsz * o).map(|_| rng.normal()).collect();
    (x, y)
}

fn row64(v: &[f32], b: usize, w: usize) -> Vec<f64> {
    v[b * w..(b + 1) * w].iter().map(|&q| q as f64).collect()
}

/// Mean over the batch of the reference Lagrangian (f64).
fn batch_lagrangian(net: &Net, x: &[f32], y: &[f32], h: &[Vec<f32>], lam: &[Vec<f32>], bsz: usize, rho: f64) -> f64 {
    let n = net.n;
    let mut tot = 0.0;
    for b in 0..bsz {
        let hb: Vec<Vec<f64>> = h.iter().map(|hk| row64(hk, b, n)).collect();
        let lb: Vec<Vec<f64>> = lam.iter().map(|lk| row64(lk, b, n)).collect();
        tot += reference::lagrangian(net, &row64(x, b, net.d), &row64(y, b, net.o), &hb, &lb, rho);
    }
    tot / bsz as f64
}

/// Finite-difference check of ∇_h L_ρ and ∇_W L_ρ at a non-feasible state
/// with nonzero λ (exercises eq. 11 incl. the residual identity term).
#[test]
fn finite_difference_grads() {
    for act in [Act::Tanh, Act::Identity] {
        let (d, n, l, o, bsz) = (5, 4, 4, 3, 2);
        let net = Net::new(d, n, l, o, act, 1.0, 7);
        let (x, y) = rand_batch(d, o, bsz, 11);
        let rho = 0.7f32;
        let mut st = net.init_state(&x, &y, bsz);
        let mut rng = Rng::new(3);
        for hk in st.h.iter_mut() {
            for v in hk.iter_mut() {
                *v += 0.3 * rng.normal();
            }
        }
        for lk in st.lam.iter_mut() {
            for v in lk.iter_mut() {
                *v = 0.5 * rng.normal();
            }
        }
        net.residuals(&mut st, &y);

        // ∇_h (per sample, of the sum ⇒ compare to bsz · ∂mean/∂h)
        let gh = net.grad_h_of(&st, rho);
        let eps = 1e-3f32;
        let mut max_err = 0.0f64;
        let mut max_mag = 0.0f64;
        for k in 0..st.h.len() {
            for i in 0..st.h[k].len() {
                let mut hp = st.h.clone();
                hp[k][i] += eps;
                let mut hm = st.h.clone();
                hm[k][i] -= eps;
                let fd = (batch_lagrangian(&net, &x, &y, &hp, &st.lam, bsz, rho as f64)
                    - batch_lagrangian(&net, &x, &y, &hm, &st.lam, bsz, rho as f64))
                    / (2.0 * eps as f64)
                    * bsz as f64;
                max_err = max_err.max((fd - gh[k][i] as f64).abs());
                max_mag = max_mag.max(fd.abs());
            }
        }
        assert!(max_err < 1e-3 * max_mag.max(1.0), "{act:?} grad_h FD err {max_err} (mag {max_mag})");

        // ∇_W (mean over batch)
        let gw = net.weight_grads(&st, &x, rho);
        let mut max_err = 0.0f64;
        let mut max_mag = 0.0f64;
        for k in 0..net.l {
            for i in 0..net.w[k].len() {
                let mut np = net.clone();
                np.w[k][i] += eps;
                let mut nm = net.clone();
                nm.w[k][i] -= eps;
                let fd = (batch_lagrangian(&np, &x, &y, &st.h, &st.lam, bsz, rho as f64)
                    - batch_lagrangian(&nm, &x, &y, &st.h, &st.lam, bsz, rho as f64))
                    / (2.0 * eps as f64);
                max_err = max_err.max((fd - gw[k][i] as f64).abs());
                max_mag = max_mag.max(fd.abs());
            }
        }
        assert!(max_err < 1e-3 * max_mag.max(1e-2), "{act:?} grad_W FD err {max_err} (mag {max_mag})");
    }
}

/// BP gradient vs finite differences of the forward loss.
#[test]
fn bp_matches_finite_difference() {
    let (d, n, l, o, bsz) = (5, 4, 5, 3, 3);
    let net = Net::new(d, n, l, o, Act::Tanh, 1.0, 1);
    let (x, y) = rand_batch(d, o, bsz, 2);
    let (g, _, _) = net.bp_grads(&x, &y, bsz);
    let loss = |net: &Net| -> f64 {
        let mut t = 0.0;
        for b in 0..bsz {
            let (_, yh) = reference::forward(net, &row64(&x, b, d));
            t += 0.5 * yh.iter().zip(row64(&y, b, o)).map(|(p, q)| (p - q).powi(2)).sum::<f64>();
        }
        t / bsz as f64
    };
    let eps = 1e-3f32;
    for k in 0..l {
        for i in 0..net.w[k].len() {
            let mut np = net.clone();
            np.w[k][i] += eps;
            let mut nm = net.clone();
            nm.w[k][i] -= eps;
            let fd = (loss(&np) - loss(&nm)) / (2.0 * eps as f64);
            assert!((fd - g[k][i] as f64).abs() < 1e-4 + 1e-3 * fd.abs(), "layer {k} idx {i}: fd {fd} bp {}", g[k][i]);
        }
    }
}

/// Claim 1: linear net, PC-ALM fixed point ⇒ exact BP gradients, λ = -δ.
#[test]
fn linear_pc_alm_is_exact_bp() {
    let (d, n, l, o, bsz) = (6, 5, 6, 3, 4);
    let net = Net::new(d, n, l, o, Act::Identity, 1.0, 5);
    let (x, y) = rand_batch(d, o, bsz, 6);
    let lmax = net.lambda_max(&x, bsz, 200, 0);
    let cfg = InferCfg { t: 20_000, eta_h: 1.0 / lmax, alpha: 1.0, rho: 1.0 };
    let st = net.infer(&x, &y, bsz, cfg);
    let rmax = st.r.iter().flatten().fold(0.0f32, |m, &v| m.max(v.abs()));
    assert!(rmax < 1e-5, "not converged: max|r| = {rmax}");

    let g = net.weight_grads(&st, &x, cfg.rho);
    let (gbp, delta, _) = net.bp_grads(&x, &y, bsz);
    let e = rel_err(&g, &gbp);
    let neg_delta: Vec<Vec<f32>> = delta.iter().map(|dk| dk.iter().map(|v| -v).collect()).collect();
    let el = rel_err(&st.lam, &neg_delta);
    eprintln!("lambda_max={lmax:.4} max|r|={rmax:.2e} rel_err(dW)={e:.2e} rel_err(lambda,-delta)={el:.2e}");
    for k in 0..l {
        let ek = rel_err(&g[k..k + 1], &gbp[k..k + 1]);
        assert!(ek < 1e-4, "layer {k}: rel err {ek}");
    }
    assert!(e < 1e-4);
    assert!(el < 1e-4);
}

/// Claim (b): α = 0 reproduces plain PC (gradient descent on F), checked
/// against the independent f64 reference.
#[test]
fn alpha_zero_is_pc() {
    let (d, n, l, o, bsz) = (7, 6, 6, 4, 3);
    for act in [Act::Tanh, Act::Relu, Act::Identity] {
        let net = Net::new(d, n, l, o, act, 1.0, 9);
        let (x, y) = rand_batch(d, o, bsz, 10);
        let (t, eta, rho) = (25, 0.2f32, 1.0f32);
        let st = net.infer(&x, &y, bsz, InferCfg { t, eta_h: eta, alpha: 0.0, rho });
        assert!(st.lam.iter().flatten().all(|&v| v == 0.0));
        for b in 0..bsz {
            let hr = reference::pc_infer(&net, &row64(&x, b, d), &row64(&y, b, o), t, eta as f64, rho as f64);
            let (mut num, mut den) = (0.0f64, 0.0f64);
            for k in 0..l - 1 {
                for i in 0..n {
                    num += (st.h[k][b * n + i] as f64 - hr[k][i]).powi(2);
                    den += hr[k][i].powi(2);
                }
            }
            let e = (num / den).sqrt();
            assert!(e < 1e-5, "{act:?} sample {b}: rel err {e}");
        }
        // and PC moved h off the feed-forward pass (non-trivial check)
        let (h0, _) = net.forward(&x, bsz);
        assert!(rel_err(&st.h, &h0) > 1e-6);
    }
}

/// Claim (c): cosine(ΔW_PC-ALM, ΔW_BP) rises with T, with the jump around
/// t ≈ L/√(α η_h) (≈ 2L here), and PC-ALM ends far above PC.
///
/// NOTE (measured, not asserted away): for nonlinear nets the ALM dynamics
/// are underdamped — past the inflection the cosine oscillates (here between
/// ~0.84 and ~0.998 over t ∈ [64, 2000]) rather than rising monotonically.
/// So we assert the rise up to the inflection and the PC-ALM ≫ PC gap, not
/// strict monotonicity.
#[test]
fn cosine_rises_with_t() {
    let (d, n, l, o, bsz) = (20, 16, 8, 5, 16);
    let net = Net::new(d, n, l, o, Act::Tanh, 1.0, 21);
    let (x, y) = rand_batch(d, o, bsz, 22);
    let (gbp, _, _) = net.bp_grads(&x, &y, bsz);
    let lmax = net.lambda_max(&x, bsz, 100, 0);
    let ts = [1usize, l / 2, l, 2 * l, 4 * l];
    let mut cos_alm = vec![];
    let cfg = InferCfg { t: 4 * l, eta_h: 1.0 / lmax, alpha: 1.0, rho: 1.0 };
    net.infer_with(&x, &y, bsz, cfg, |t, st| {
        if ts.contains(&t) {
            cos_alm.push(cosine(&net.weight_grads(st, &x, 1.0), &gbp));
        }
    });
    let mut cos_pc = vec![];
    net.infer_with(&x, &y, bsz, InferCfg { alpha: 0.0, ..cfg }, |t, st| {
        if ts.contains(&t) {
            cos_pc.push(cosine(&net.weight_grads(st, &x, 1.0), &gbp));
        }
    });
    let t_pred = l as f32 / (1.0 / lmax).sqrt();
    eprintln!("lambda_max={lmax:.3} t_infl_pred={t_pred:.1} T={ts:?}\n cos PC-ALM={cos_alm:.4?}\n cos PC    ={cos_pc:.4?}");
    for w in cos_alm.windows(2) {
        assert!(w[1] >= w[0] - 1e-3, "cosine not rising up to 4L: {cos_alm:?}");
    }
    assert!(cos_alm[2] < 0.7, "should not be aligned before the inflection");
    assert!(cos_alm[3] > 0.9 && cos_alm[4] > 0.9);
    assert!(cos_pc[4] < cos_alm[4] - 0.2, "PC should lag PC-ALM");
}

/// λ_max sanity: deep residual chains with J ≈ I have σ_max(A) → 2.
#[test]
fn lambda_max_deep_residual() {
    let net = Net::new(30, 32, 64, 10, Act::Relu, 1.0, 0);
    let (x, _) = rand_batch(30, 10, 8, 1);
    let lm = net.lambda_max(&x, 8, 300, 0);
    eprintln!("lambda_max(32,64,relu)={lm}");
    assert!(lm > 3.0 && lm < 6.0, "{lm}");
}
