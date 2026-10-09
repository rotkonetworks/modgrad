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

/// Multi-seed. Whether a frozen random brain gives a usable toy (enough
/// inputs whose first-tick answer already equals the final one, and enough
/// whose answer changes) depends on its random dynamics, so seeds whose toy
/// has fewer than 8 of either kind are skipped. On the valid seeds the gate
/// must halt clearly earlier on easy inputs on most of them.
#[test]
fn outer_gate_halts_earlier_on_easy_inputs() {
    let mut gaps = Vec::new();
    for s in 1u64..=8 {
        if let Some((he, hh)) = trained_halting(s) {
            eprintln!("seed {s}: easy {he:.2} hard {hh:.2} ticks");
            gaps.push(hh - he);
        }
    }
    assert!(gaps.len() >= 3, "too few seeds give a usable toy: {}", gaps.len());
    let clear = gaps.iter().filter(|&&g| g > 0.3).count();
    let mean = gaps.iter().sum::<f32>() / gaps.len() as f32;
    eprintln!("easy-vs-hard tick gaps on {} valid seeds: {gaps:?} (mean {mean:.2}, clear {clear})", gaps.len());
    assert!(2 * clear > gaps.len(), "gate should halt clearly earlier on easy inputs on most seeds: gaps {gaps:?}");
    assert!(mean > 0.3, "mean easy-vs-hard gap too small: {mean:.2} (gaps {gaps:?})");
}

/// Train only the outer gate on a frozen seeded brain; return mean ticks
/// used on (easy, hard) inputs.
fn trained_halting(seed: u64) -> Option<(f32, f32)> {
    let mut cfg = RegionalConfig::eight_region_small_scaled(OBS_DIM, OUT, TICKS, 16, 4);
    cfg.exit_strategy = ExitStrategy::AdaptiveGate { beta: 0.1, threshold: 0.9 };
    let mut w = RegionalWeights::new_seeded(cfg, seed);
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
    if easy.len() < 8 || hard.len() < 8 { return None; }

    // Train only the outer gate (brain frozen) via the training backward.
    let zero_dp = vec![vec![0.0f32; OUT]; TICKS];
    // 1.0 since the CMM sync normalisation (SyncNorm::Linear, the default for
    // new configs) shrank the gate's input: at 0.2 only 1 of 4 seeds kept a
    // clear gap, at 0.02/0.05 the gate never learned to halt in 100 epochs,
    // at 1.0 the gaps are 1.33/0.44/0.29/0.69 (2026-10-10).
    let lr = 1.0f32;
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
    Some((he, hh))
}
