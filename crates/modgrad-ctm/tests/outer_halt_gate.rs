//! The outer exit gate must learn a meaningful halting rule: on inputs the
//! brain already answers at the first outer tick ("easy") it should halt
//! earlier than on inputs whose answer still changes ("hard").
//!
//! Setup: a seeded, frozen brain. Only the outer gate is trained, through
//! the real training backward (`<RegionalBrain as Brain>::backward`), then
//! halting is measured with the deployed forward (`regional_forward`).

use modgrad_ctm::config::ExitStrategy;
use modgrad_ctm::graph::{regional_forward, RegionalBrain, RegionalConfig, RegionalState, RegionalWeights};
use modgrad_traits::{Brain, TokenInput};

const OBS_DIM: usize = 6;
const OUT: usize = 4;
const TICKS: usize = 3;

fn frac(i: usize, salt: f32) -> f32 {
    let x = ((i as f32 + 1.0) * 12.9898 + salt * 78.233).sin() * 43758.547;
    x - x.floor()
}

fn argmax(v: &[f32]) -> usize {
    v.iter().enumerate().fold(0, |b, (i, x)| if *x > v[b] { i } else { b })
}

fn inputs(n: usize) -> Vec<Vec<f32>> {
    (0..n).map(|k| (0..OBS_DIM).map(|i| 3.0 * (frac(i, k as f32 + 0.5) - 0.5)).collect()).collect()
}

#[test]
fn outer_gate_halts_earlier_on_easy_inputs() {
    let mut cfg = RegionalConfig::eight_region_small_scaled(OBS_DIM, OUT, TICKS, 16, 4);
    cfg.exit_strategy = ExitStrategy::AdaptiveGate { beta: 0.1, threshold: 0.9 };
    let mut w = RegionalWeights::new_seeded(cfg, 7);
    assert!(w.outer_exit_gate.is_some());
    // Inner per-region early exit is a separate inference-only behaviour.
    for r in &mut w.regions { r.exit_gate = None; }

    let xs = inputs(64);

    // Classify each input with the full-compute forward (gate disabled).
    let mut no_gate = w.clone();
    no_gate.outer_exit_gate = None;
    let mut easy = Vec::new();
    let mut hard = Vec::new();
    for (k, x) in xs.iter().enumerate() {
        let out = regional_forward(&no_gate, &mut RegionalState::new(&no_gate), x);
        assert_eq!(out.predictions.len(), TICKS);
        let fin = argmax(out.predictions.last().unwrap());
        // Easy: the first outer tick already gives the final answer.
        if argmax(&out.predictions[0]) == fin { easy.push(k); } else { hard.push(k); }
    }
    eprintln!("easy {} hard {} (of {})", easy.len(), hard.len(), xs.len());
    assert!(easy.len() >= 4 && hard.len() >= 4, "toy needs both kinds of input");

    // Train only the outer gate (brain frozen) via the training backward.
    let zero_dp = vec![vec![0.0f32; OUT]; TICKS];
    let lr = 0.2f32;
    for _epoch in 0..100 {
        for x in &xs {
            let input = TokenInput { tokens: x.clone(), n_tokens: 1, token_dim: OBS_DIM };
            let (_o, _s, cache) = RegionalBrain::forward_cached(&w, RegionalState::new(&w), &input);
            let g = RegionalBrain::backward(&w, cache, &zero_dp);
            let gate = w.outer_exit_gate.as_mut().unwrap();
            for (p, d) in gate.weight.iter_mut().zip(g.outer_exit_gate_dw.as_ref().unwrap()) { *p -= lr * d; }
            for (p, d) in gate.bias.iter_mut().zip(g.outer_exit_gate_db.as_ref().unwrap()) { *p -= lr * d; }
        }
    }

    // Deployed halting.
    let halt = |ks: &[usize]| -> f32 {
        ks.iter().map(|&k| regional_forward(&w, &mut RegionalState::new(&w), &xs[k]).ticks_used as f32)
            .sum::<f32>() / ks.len() as f32
    };
    let (he, hh) = (halt(&easy), halt(&hard));
    eprintln!("mean ticks used: easy {he:.2}, hard {hh:.2}");
    assert!(he < hh - 0.5,
        "gate should halt earlier on easy inputs: easy {he:.2} vs hard {hh:.2} ticks");
    assert!(he < TICKS as f32, "gate never halts early on easy inputs ({he:.2})");
}
