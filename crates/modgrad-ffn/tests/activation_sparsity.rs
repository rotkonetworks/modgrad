//! Activation-sparsity recipe tests (ReLU gate + activation L1 + dead
//! reinit). The golden hash was recorded on the unmodified SwiGLU code
//! (commit 4ae6aa9) so the default path is checked bit-for-bit.

use modgrad_ffn::*;
use modgrad_traits::ParamIter;

fn fnv(h: &mut u64, xs: &[f32]) {
    for x in xs {
        for b in x.to_bits().to_le_bytes() {
            *h ^= b as u64;
            *h = h.wrapping_mul(0x100000001b3);
        }
    }
}

/// Hash of logits + grads after one forward/backward, then of 5 train-step
/// losses and the resulting weights. Recorded before the sparsity change.
///
/// Bit-exact, so it also pins the CPU matmul's summation order. Re-recorded
/// after 7bbbc5b (scalar triple loop → matrixmultiply SGEMM): with the old
/// loop restored the previous value 0x86c9c0b7120f0434 still reproduces, so
/// the change is float reassociation only. Same value at 1 and 3 rayon
/// threads. If the CPU GEMM kernel changes again, re-record it.
const GOLDEN_DEFAULT: u64 = 0x7b74a1bddc641fa9;

fn golden_cfg() -> FfnConfig {
    FfnConfig { vocab: 7, d_model: 16, hidden: 32, n_layers: 2, context: 16, gate_act: GateAct::Silu }
}

/// The pre-2026-10 init (`Linear::new(in, out)` seeds from `in ^ out`, so
/// gate == up and every block is identical). Kept test-local so the golden
/// hash keeps pinning the forward/backward/AdamW numerics bit-for-bit,
/// independent of the (since fixed) init.
fn legacy_init_weights(cfg: FfnConfig) -> FfnWeights {
    use modgrad_compute::neuron::Linear;
    let mut w = FfnWeights::new(cfg);
    let (d, h) = (w.config.d_model, w.config.hidden);
    for b in &mut w.blocks {
        b.gate = Linear::new(d, h);
        b.up = Linear::new(d, h);
        b.down = Linear::new(h, d);
    }
    w
}

#[test]
fn default_config_is_bit_identical() {
    let mut w = legacy_init_weights(golden_cfg());
    let toks: Vec<usize> = (0..13).map(|i| (i * 5 + 3) % 7).collect();
    let (logits, cache) = ffn_forward(&w, &toks[..12]);
    let (_l, dl) = ffn_loss(&logits, &toks[1..]);
    let mut g = FfnGradients::zeros(&w);
    ffn_backward(&w, &cache, &dl, &mut g);
    let mut h = 0xcbf29ce484222325u64;
    for l in &logits { fnv(&mut h, l); }
    g.walk_params(&mut |_, d| fnv(&mut h, d));
    let mut opt = FfnAdamW::new(&w).with_lr(1e-2);
    let mut losses = vec![];
    for _ in 0..5 { losses.push(ffn_train_step(&mut w, &mut opt, &mut g, &toks).0); }
    fnv(&mut h, &losses);
    w.walk_params(&mut |_, d| fnv(&mut h, d));
    assert_eq!(h, GOLDEN_DEFAULT, "default SwiGLU path changed numerically (got {h:#018x})");
}

#[test]
fn train_step_with_default_opts_matches_train_step() {
    let toks: Vec<usize> = (0..13).map(|i| (i * 5 + 3) % 7).collect();
    let mut w1 = FfnWeights::new(golden_cfg());
    let mut w2 = w1.clone();
    let mut o1 = FfnAdamW::new(&w1).with_lr(1e-2);
    let mut o2 = o1.clone();
    let mut g1 = FfnGradients::zeros(&w1);
    let mut g2 = g1.clone();
    for _ in 0..5 {
        let (l1, _) = ffn_train_step(&mut w1, &mut o1, &mut g1, &toks);
        let out = ffn_train_step_with(&mut w2, &mut o2, &mut g2, &toks, &FfnTrainOpts::default());
        assert_eq!(l1.to_bits(), out.loss.to_bits());
        assert_eq!(out.l1_penalty, 0.0);
        assert_eq!(out.reinit_rows, 0);
    }
    let (mut a, mut b) = (vec![], vec![]);
    w1.walk_params(&mut |_, d| a.extend(d.iter().map(|x| x.to_bits())));
    w2.walk_params(&mut |_, d| b.extend(d.iter().map(|x| x.to_bits())));
    assert_eq!(a, b);
}

/// The objective whose gradient `ffn_backward_with` computes:
/// `N · (mean_CE + act_l1 · L1(hidden))` (see its scale-convention doc).
fn total_loss(w: &FfnWeights, toks: &[usize], coef: f32) -> f64 {
    let n = toks.len() - 1;
    let (logits, cache) = ffn_forward(w, &toks[..n]);
    let (ce, _) = ffn_loss(&logits, &toks[1..]);
    let stats = ffn_act_stats(w, &cache);
    n as f64 * (ce as f64 + ffn_act_l1(&stats, coef) as f64)
}

/// Central-difference check of `ffn_backward_with` under a ReLU gate with
/// a large L1 coefficient (so the L1 term dominates some gradients).
/// Entries whose perturbation flips a gate's sign (the ReLU kink) are
/// skipped — the finite difference is meaningless there.
#[test]
fn relu_gate_l1_gradient_check() { grad_check(GateAct::Relu, 0.5); }

#[test]
fn silu_gate_gradient_check() { grad_check(GateAct::Silu, 0.0); }

#[test]
fn relu_gate_no_l1_gradient_check() { grad_check(GateAct::Relu, 0.0); }

fn grad_check(gate: GateAct, coef: f32) {
    let cfg = FfnConfig { vocab: 5, d_model: 4, hidden: 8, n_layers: 2, context: 8, gate_act: gate };
    let mut w = FfnWeights::new(cfg);
    // Break the per-block weight symmetry (`Linear::new` seeds by shape)
    // and give biases non-zero values so the check isn't degenerate.
    let mut rng = modgrad_compute::neuron::SimpleRng::new(7);
    w.walk_params_mut(&mut |_, d| for x in d.iter_mut() { *x += 0.3 * rng.next_normal(); });

    let toks = vec![0usize, 3, 1, 4, 2];
    let n = toks.len() - 1;

    let (logits, cache) = ffn_forward(&w, &toks[..n]);
    let (_ce, dl) = ffn_loss(&logits, &toks[1..]);
    let mut g = FfnGradients::zeros(&w);
    ffn_backward_with(&w, &cache, &dl, &mut g, coef);
    let gate_sign0: Vec<Vec<bool>> = cache.per_layer.iter()
        .map(|lc| lc.gate_out.iter().map(|&v| v > 0.0).collect()).collect();

    let mut analytic: Vec<(String, Vec<f32>)> = vec![];
    g.walk_params(&mut |name, d| analytic.push((name.to_string(), d.to_vec())));

    let eps = 1e-3f32;
    let mut checked = 0usize;
    let mut worst = 0.0f64;
    let n_tensors = analytic.len();
    for ti in 0..n_tensors {
        let len = analytic[ti].1.len();
        for k in 0..len {
            let mut plus = w.clone();
            let mut minus = w.clone();
            let mut idx = 0;
            plus.walk_params_mut(&mut |_, d| { if idx == ti { d[k] += eps; } idx += 1; });
            idx = 0;
            minus.walk_params_mut(&mut |_, d| { if idx == ti { d[k] -= eps; } idx += 1; });
            // Skip if either perturbation crosses a ReLU kink.
            let crosses = |m: &FfnWeights| {
                let (_, c) = ffn_forward(m, &toks[..n]);
                c.per_layer.iter().zip(&gate_sign0).any(|(lc, s0)|
                    lc.gate_out.iter().zip(s0).any(|(&v, &s)| (v > 0.0) != s))
            };
            if crosses(&plus) || crosses(&minus) { continue; }
            let num = (total_loss(&plus, &toks, coef) - total_loss(&minus, &toks, coef))
                / (2.0 * eps as f64);
            let ana = analytic[ti].1[k] as f64;
            // f32 forward: loss ≈ 6, so central differences carry ~1e-3
            // absolute noise at eps=1e-3. Tolerance = abs floor + 2% rel.
            let err = (num - ana).abs() / (2e-3 + 2e-2 * num.abs().max(ana.abs()));
            worst = worst.max(err);
            assert!(err < 1.0, "{}[{k}]: analytic {ana:.6} vs numeric {num:.6} (err {err:.3})",
                analytic[ti].0);
            checked += 1;
        }
    }
    assert!(checked > 100, "only {checked} entries checked");
    eprintln!("gradient check: {checked} entries, worst rel err {worst:.2e}");
}

/// The L1 term must actually contribute: gradients with coef>0 differ
/// from coef=0 by exactly the injected term on `down`'s input side.
#[test]
fn l1_changes_gradient_only_through_hidden() {
    let cfg = FfnConfig { vocab: 5, d_model: 4, hidden: 8, n_layers: 1, context: 8, gate_act: GateAct::Relu };
    let w = FfnWeights::new(cfg);
    let toks = vec![0usize, 3, 1, 4, 2];
    let (logits, cache) = ffn_forward(&w, &toks[..4]);
    let (_ce, dl) = ffn_loss(&logits, &toks[1..]);
    let mut g0 = FfnGradients::zeros(&w);
    let mut g1 = FfnGradients::zeros(&w);
    ffn_backward_with(&w, &cache, &dl, &mut g0, 0.0);
    ffn_backward_with(&w, &cache, &dl, &mut g1, 1.0);
    // down / lm_head / final LN grads don't see the penalty.
    assert_eq!(g0.blocks[0].down_w, g1.blocks[0].down_w);
    assert_eq!(g0.lm_head, g1.lm_head);
    // up grads do (wherever hidden != 0).
    assert_ne!(g0.blocks[0].up_w, g1.blocks[0].up_w);
}

/// Byte-level toy corpus: a few repeated sentences.
fn toy_corpus() -> Vec<usize> {
    let text = "the quick brown fox jumps over the lazy dog. \
                a stitch in time saves nine. \
                all that glitters is not gold. ";
    text.repeat(8).bytes().map(|b| b as usize).collect()
}

fn train_toy(gate: GateAct, opts: &FfnTrainOpts, steps: usize) -> (f32, f32, SparsityWindow) {
    let cfg = FfnConfig { vocab: 256, d_model: 32, hidden: 128, n_layers: 2, context: 32, gate_act: gate };
    let mut w = FfnWeights::new(cfg);
    let mut opt = FfnAdamW::new(&w).with_lr(3e-3);
    let mut g = FfnGradients::zeros(&w);
    let data = toy_corpus();
    let mut win = SparsityWindow::new(2, 128);
    let mut last_loss = 0.0;
    let mut off = 0;
    for step in 0..steps {
        if off + 33 > data.len() { off = 0; }
        let out = ffn_train_step_with(&mut w, &mut opt, &mut g, &data[off..off + 33], opts);
        off += 32;
        last_loss = out.loss;
        if step + 20 >= steps { win.observe(&out.stats); }
    }
    (last_loss, win.l0_mean(), win)
}

#[test]
fn l1_reduces_l0_on_small_run() {
    let (loss0, l0_base, _) = train_toy(GateAct::Relu, &FfnTrainOpts::default(), 300);
    // 0.3: calibrated on the distinct-seed FFN init (gate != up). The
    // old identical-projection init reached the 20% cut at 0.1.
    let opts = FfnTrainOpts { act_l1: 0.3, ..Default::default() };
    let (loss1, l0_l1, win) = train_toy(GateAct::Relu, &opts, 300);
    eprintln!("relu: coef 0 → loss {loss0:.3} L0 {l0_base:.1}/128; \
               coef 0.3 → loss {loss1:.3} L0 {l0_l1:.1}/128 dead {:.2}", win.dead_frac());
    assert!(l0_l1 < 0.8 * l0_base, "L1 should cut L0: {l0_base} → {l0_l1}");
    assert!(loss1.is_finite());
}

#[test]
fn silu_gate_is_dense_and_relu_gate_is_not() {
    let (_, l0_silu, w_silu) = train_toy(GateAct::Silu, &FfnTrainOpts::default(), 20);
    let (_, l0_relu, _) = train_toy(GateAct::Relu, &FfnTrainOpts::default(), 20);
    assert!(l0_silu > 127.0, "SiLU hidden should be dense, L0 {l0_silu}");
    assert_eq!(w_silu.l0_max(), 128);
    assert!(l0_relu < 100.0, "ReLU gate should zero ~half, L0 {l0_relu}");
}

#[test]
fn dead_reinit_touches_only_dead_rows() {
    let cfg = FfnConfig { vocab: 5, d_model: 4, hidden: 8, n_layers: 1, context: 8, gate_act: GateAct::Relu };
    let mut w = FfnWeights::new(cfg);
    // Force gate rows 0..4 dead: large negative bias.
    for j in 0..4 { w.blocks[0].gate.bias[j] = -100.0; }
    let before = w.blocks[0].gate.weight.clone();
    let mut opt = FfnAdamW::new(&w).with_lr(0.0);
    let mut g = FfnGradients::zeros(&w);
    let opts = FfnTrainOpts { act_l1: 0.0, dead_reinit: Some(DeadReinit::default()) };
    let out = ffn_train_step_with(&mut w, &mut opt, &mut g, &[0, 3, 1, 4, 2], &opts);
    let dead: Vec<usize> = (0..8).filter(|&j| !out.stats.layers[0].gate_active[j]).collect();
    assert!((0..4).all(|j| dead.contains(&j)));
    assert_eq!(out.reinit_rows, dead.len());
    let d = 4;
    for j in 0..8 {
        let changed = before[j * d..(j + 1) * d] != w.blocks[0].gate.weight[j * d..(j + 1) * d];
        assert_eq!(changed, dead.contains(&j), "row {j}");
    }
}

#[test]
fn json_config_without_gate_act_defaults_to_silu() {
    let js = r#"{"vocab":4,"d_model":8,"hidden":16,"n_layers":1,"context":16}"#;
    let cfg: FfnConfig = serde_json::from_str(js).unwrap();
    assert_eq!(cfg.gate_act, GateAct::Silu);
}
