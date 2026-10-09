//! The training forward (`<RegionalBrain as Brain>::forward_cached`, whose
//! cache the backward consumes) and the deployed inference forward
//! (`regional_forward` on `RegionalState::new`) must compute the same
//! function — including the hippocampus, which used to attend over an
//! episodic KV buffer at inference that training never saw.

use modgrad_ctm::graph::{regional_forward, RegionalBrain, RegionalConfig, RegionalState, RegionalWeights};
use modgrad_traits::{Brain, TokenInput};

const OBS_DIM: usize = 6;

fn obs(salt: f32) -> Vec<f32> {
    (0..OBS_DIM).map(|i| (i as f32 * 0.9 + 0.3 + salt).sin() * 0.7).collect()
}

fn weights(ticks: usize) -> RegionalWeights {
    let cfg = RegionalConfig::eight_region_small_scaled(OBS_DIM, 4, ticks, 32, 4);
    let mut w = RegionalWeights::new_seeded(cfg, 3);
    // The outer gate early-exits at inference only; this test is about the
    // per-tick function, not the halting rule.
    w.outer_exit_gate = None;
    // Per-region inner exit gates are removed for the same reason: the
    // inference `ctm_forward` early-exits a region's inner tick loop when
    // its gate CDF passes the threshold, while every training forward runs
    // all inner iterations. That is a SEPARATE train/deploy mismatch (with
    // these seeded weights it first shows at outer tick 3); it is not
    // the episodic buffer and is out of scope here.
    for r in &mut w.regions { r.exit_gate = None; }
    w
}

fn max_abs_diff(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
    assert_eq!(a.len(), b.len(), "different number of ticks");
    a.iter().zip(b).flat_map(|(x, y)| x.iter().zip(y).map(|(p, q)| (p - q).abs()))
        .fold(0.0f32, f32::max)
}

#[test]
fn training_forward_matches_inference_forward() {
    for ticks in 1..=4 {
        let w = weights(ticks);
        assert!(w.config.region_names.iter().any(|n| n.contains("hippocampus")));
        for salt in [0.0f32, 1.3] {
            let x = obs(salt);
            let mut st = RegionalState::new(&w);
            let inf = regional_forward(&w, &mut st, &x);
            let input = TokenInput { tokens: x.clone(), n_tokens: 1, token_dim: OBS_DIM };
            let (tr, _s, _c) = RegionalBrain::forward_cached(&w, RegionalState::new(&w), &input);
            let d = max_abs_diff(&inf.predictions, &tr.predictions);
            eprintln!("T={ticks} salt={salt}: max |Δpred| = {d:e}");
            assert!(d < 1e-5, "T={ticks}: training and inference forwards differ by {d:e}");
        }
    }
}

/// Same, across consecutive calls on a threaded state (the NeuralComputer /
/// per-step deployment pattern): the episodic buffer used to grow across
/// calls at inference only.
#[test]
fn training_forward_matches_inference_across_calls() {
    let w = weights(2);
    let mut st_inf = RegionalState::new(&w);
    let mut st_tr = RegionalState::new(&w);
    for step in 0..4 {
        let x = obs(step as f32 * 0.7);
        let inf = regional_forward(&w, &mut st_inf, &x);
        let input = TokenInput { tokens: x.clone(), n_tokens: 1, token_dim: OBS_DIM };
        let (tr, s, _c) = RegionalBrain::forward_cached(&w, st_tr, &input);
        st_tr = s;
        let d = max_abs_diff(&inf.predictions, &tr.predictions);
        eprintln!("step {step}: max |Δpred| = {d:e}");
        assert!(d < 1e-5, "step {step}: training and inference forwards differ by {d:e}");
    }
}
