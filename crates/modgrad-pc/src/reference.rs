//! Naive single-sample f64 reference implementations, written independently
//! of the batched kernels in `lib.rs`. Used only to cross-check them
//! (finite differences, PC equivalence). Slow by design.

use crate::Net;

fn mat(net: &Net, k: usize) -> (usize, usize, Vec<f64>) {
    let (r, c) = net.layer_dims(k);
    (r, c, net.w[k].iter().map(|&v| v as f64).collect())
}

fn sig(net: &Net, v: f64) -> f64 {
    match net.act {
        crate::Act::Identity => v,
        crate::Act::Tanh => v.tanh(),
        crate::Act::Relu => v.max(0.0),
    }
}

fn dsig(net: &Net, v: f64) -> f64 {
    match net.act {
        crate::Act::Identity => 1.0,
        crate::Act::Tanh => 1.0 - v.tanh().powi(2),
        crate::Act::Relu => (v > 0.0) as u8 as f64,
    }
}

/// `f_k(input)` for weight layer k (0-based), single sample.
/// k = 0: a W x ; middle: h + a W σ(h) ; last: a W σ(h).
pub fn layer(net: &Net, k: usize, inp: &[f64]) -> Vec<f64> {
    let (r, c, w) = mat(net, k);
    let a = net.a[k] as f64;
    let z: Vec<f64> = if k == 0 { inp.to_vec() } else { inp.iter().map(|&v| sig(net, v)).collect() };
    let mut out = vec![0.0; r];
    for i in 0..r {
        let mut s = 0.0;
        for j in 0..c {
            s += w[i * c + j] * z[j];
        }
        out[i] = a * s;
        if k > 0 && k < net.l - 1 {
            out[i] += inp[i];
        }
    }
    out
}

/// Forward pass of one sample: (hidden states, ŷ).
pub fn forward(net: &Net, x: &[f64]) -> (Vec<Vec<f64>>, Vec<f64>) {
    let mut h = vec![layer(net, 0, x)];
    for k in 1..net.l - 1 {
        let nx = layer(net, k, h.last().unwrap());
        h.push(nx);
    }
    let y = layer(net, net.l - 1, h.last().unwrap());
    (h, y)
}

/// Residuals r_k = h_k - f_k(h_{k-1}) and output ŷ for an arbitrary h.
pub fn residuals(net: &Net, x: &[f64], h: &[Vec<f64>]) -> (Vec<Vec<f64>>, Vec<f64>) {
    let mut r = vec![];
    for k in 0..net.l - 1 {
        let f = if k == 0 { layer(net, 0, x) } else { layer(net, k, &h[k - 1]) };
        r.push(h[k].iter().zip(&f).map(|(a, b)| a - b).collect());
    }
    let y = layer(net, net.l - 1, &h[net.l - 2]);
    (r, y)
}

/// L_ρ(h, θ, λ) for one sample.
pub fn lagrangian(net: &Net, x: &[f64], y: &[f64], h: &[Vec<f64>], lam: &[Vec<f64>], rho: f64) -> f64 {
    let (r, yhat) = residuals(net, x, h);
    let mut v = 0.5 * y.iter().zip(&yhat).map(|(a, b)| (a - b).powi(2)).sum::<f64>();
    for (rk, lk) in r.iter().zip(lam) {
        for (&rv, &lv) in rk.iter().zip(lk) {
            v += 0.5 * rho * rv * rv + lv * rv;
        }
    }
    v
}

/// ∇_h of the PC energy F (λ = 0), single sample, direct chain rule.
pub fn energy_grad_h(net: &Net, x: &[f64], y: &[f64], h: &[Vec<f64>], rho: f64) -> Vec<Vec<f64>> {
    let nh = net.l - 1;
    let (r, yhat) = residuals(net, x, h);
    let mut g: Vec<Vec<f64>> = r.iter().map(|rk| rk.iter().map(|&v| rho * v).collect()).collect();
    // dependence of r_{k+1} on h_k: ∂r_{k+1}/∂h_k = -(I + a W diag σ'(h_k))
    for k in 0..nh {
        let (rr, cc, w, a, v): (usize, usize, Vec<f64>, f64, Vec<f64>) = if k + 1 < nh {
            let (rr, cc, w) = mat(net, k + 1);
            (rr, cc, w, net.a[k + 1] as f64, r[k + 1].iter().map(|&q| rho * q).collect())
        } else {
            let (rr, cc, w) = mat(net, net.l - 1);
            // ∂(½‖y-ŷ‖²)/∂ŷ = -(y-ŷ), ∂ŷ/∂h = a W diag σ'
            (rr, cc, w, net.a[net.l - 1] as f64, y.iter().zip(&yhat).map(|(a, b)| -(a - b)).collect())
        };
        for j in 0..cc {
            let mut s = 0.0;
            for i in 0..rr {
                s += w[i * cc + j] * v[i];
            }
            let ds = dsig(net, h[k][j]);
            if k + 1 < nh {
                g[k][j] -= v[j] + a * ds * s;
            } else {
                g[k][j] += a * ds * s;
            }
        }
    }
    g
}

/// Plain PC inference by gradient descent on F from the forward pass.
pub fn pc_infer(net: &Net, x: &[f64], y: &[f64], t: usize, eta: f64, rho: f64) -> Vec<Vec<f64>> {
    let (mut h, _) = forward(net, x);
    for _ in 0..t {
        let g = energy_grad_h(net, x, y, &h, rho);
        for (hk, gk) in h.iter_mut().zip(&g) {
            for (hv, gv) in hk.iter_mut().zip(gk) {
                *hv -= eta * gv;
            }
        }
    }
    h
}
