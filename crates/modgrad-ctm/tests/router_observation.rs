//! Router brains must see their observation.
//!
//! Regression: with a router (`eight_region`), the connection synapses are
//! bypassed and the observation was never added to any region, so the brain
//! was input-independent (identical outputs for any input, every region,
//! every tick). Now observation-receiving regions get `obs_proj(obs)` added.

use modgrad_ctm::graph::{RegionalBrain, RegionalConfig, RegionalState, RegionalWeights};
use modgrad_traits::{Brain, TokenInput};

const OBS: usize = 8;
const OUT: usize = 4;

fn weights() -> RegionalWeights {
    let cfg = RegionalConfig::eight_region(OBS, OUT, 2);
    assert!(cfg.router.is_some(), "this test is about the router path");
    let mut w = RegionalWeights::new_seeded(cfg, 5);
    w.outer_exit_gate = None;
    for r in &mut w.regions { r.exit_gate = None; }
    w
}

fn input(x: &[f32]) -> TokenInput { TokenInput { tokens: x.to_vec(), n_tokens: 1, token_dim: OBS } }

fn obs(seed: f32) -> Vec<f32> { (0..OBS).map(|i| ((i as f32 + 1.0) * seed).sin()).collect() }

fn loss(w: &RegionalWeights, x: &[f32], dp: &[Vec<f32>]) -> f64 {
    let (out, _, _) = RegionalBrain::forward_cached(w, RegionalState::new(w), &input(x));
    out.predictions.iter().zip(dp).map(|(p, d)| p.iter().zip(d).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>()).sum()
}

#[test]
fn router_brain_depends_on_its_input() {
    let w = weights();
    let (a, _, _) = RegionalBrain::forward_cached(&w, RegionalState::new(&w), &input(&obs(0.7)));
    let (b, _, _) = RegionalBrain::forward_cached(&w, RegionalState::new(&w), &input(&obs(2.3)));
    let diff: f32 = a.predictions[0].iter().zip(&b.predictions[0]).map(|(x, y)| (x - y).abs()).sum();
    assert!(diff > 1e-4, "router brain ignores its observation (|Δpred| = {diff})");
}

#[test]
fn router_obs_proj_gradient_matches_finite_differences() {
    let w = weights();
    let x = obs(0.9);
    let dp: Vec<Vec<f32>> = (0..2).map(|t| (0..OUT).map(|j| ((t * OUT + j) as f32 * 1.3).cos()).collect()).collect();
    let (_, _, cache) = RegionalBrain::forward_cached(&w, RegionalState::new(&w), &input(&x));
    let g = RegionalBrain::backward(&w, cache, &dp);
    let n = w.obs_proj.weight.len();
    let dir: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.61).sin()).collect();
    let analytic: f64 = g.obs_proj_dw.iter().zip(&dir).map(|(a, b)| *a as f64 * *b as f64).sum();
    assert!(analytic.abs() > 1e-6, "obs_proj gets no gradient on the router path");
    let mut best = f64::MAX;
    for eps in [1e-2f32, 3e-3, 1e-3] {
        let shifted = |s: f32| { let mut wp = w.clone(); for (p, d) in wp.obs_proj.weight.iter_mut().zip(&dir) { *p += s * eps * d; } loss(&wp, &x, &dp) };
        let fd = (shifted(1.0) - shifted(-1.0)) / (2.0 * eps as f64);
        best = best.min((fd - analytic).abs() / fd.abs().max(analytic.abs()).max(1e-3));
    }
    assert!(best < 0.02, "obs_proj grad vs FD: rel {best:.4} (analytic {analytic:.6})");
}
