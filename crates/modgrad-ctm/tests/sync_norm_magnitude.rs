//! CMM App. A.3 property on the real CTM forward: same weights, same
//! constant input, think longer.
//!
//! Decay parameters are set to 0 (`r = e^0 = 1`, the slow end of the clamp
//! range). That is the regime the normalisation matters in: at the init
//! decay (`r = e^{-1}`) `β_t → 1/(1-r)` saturates in both modes and the two
//! read-outs differ only by a constant. Learned decays drift toward 0 for
//! long-memory pairs, so this is the case that breaks run-longer.
//!
//! Do NOT "fix" this test by restoring the default decay: it would pass
//! trivially for both modes and test nothing.
//!
//! The attention sink is OFF here on purpose: with one KV token and no sink
//! the query (which reads the action sync) cannot affect the output, so the
//! activation trajectory is identical under both norms and the measured
//! difference is purely the read-out normalisation.

use modgrad_ctm::forward::{ctm_forward, CtmInput};
use modgrad_ctm::weights::{CtmState, CtmWeights};
use modgrad_ctm::{CtmConfig, SyncNorm};

fn final_sync_rms(norm: SyncNorm, ticks: usize) -> f32 {
    let cfg = CtmConfig {
        iterations: ticks, d_model: 32, d_input: 16, heads: 2,
        n_synch_out: 32, n_synch_action: 16, synapse_depth: 1,
        memory_length: 4, deep_nlms: false, memory_hidden_dims: 0,
        out_dims: 4, min_width: 8, sync_norm: norm,
        attn_sink: modgrad_ctm::AttnSink::Off, ..Default::default()
    };
    // Same weights for both modes: sync_norm does not touch initialisation.
    let mut w = CtmWeights::new(cfg, 5);
    for p in w.decay_params_out.iter_mut().chain(w.decay_params_action.iter_mut()) { *p = 0.0; }
    let obs = [0.4f32, -0.3, 0.8, 0.1, -0.6];
    let mut st = CtmState::new(&w);
    let out = ctm_forward(&w, &mut st, CtmInput::Raw { obs: &obs, n_tokens: 1, raw_dim: 5 });
    (out.sync_out.iter().map(|x| x * x).sum::<f32>() / out.sync_out.len() as f32).sqrt()
}

#[test]
fn sync_magnitude_linear_bounded_legacy_grows_sqrt_t() {
    let ks = [8usize, 32, 128, 512];
    let lin: Vec<f32> = ks.iter().map(|&k| final_sync_rms(SyncNorm::Linear, k)).collect();
    let leg: Vec<f32> = ks.iter().map(|&k| final_sync_rms(SyncNorm::LegacySqrt, k)).collect();
    for (i, k) in ks.iter().enumerate() {
        eprintln!("K={k:4}  rms(S) Linear={:.4}  LegacySqrt={:.4}  Legacy/√K={:.4}",
            lin[i], leg[i], leg[i] / (*k as f32).sqrt());
    }
    // Linear: bounded and roughly constant from 8 to 512 ticks (64×).
    let (lmin, lmax) = lin.iter().fold((f32::MAX, 0.0f32), |(a, b), &x| (a.min(x), b.max(x)));
    assert!(lmax / lmin < 1.5, "Linear sync magnitude drifts with ticks: {lin:?}");
    // LegacySqrt: grows ~√K once past the start-up transient. Measured from
    // 32 ticks: 16× more ticks ⇒ ≈4× larger (allow 3–5×). (8 ticks is still
    // in the transient with random cross-neuron pairs: Legacy/√K = 0.031,
    // 0.038, 0.041, 0.042 at 8/32/128/512.)
    let growth = leg[3] / leg[1];
    assert!((3.0..5.0).contains(&growth), "LegacySqrt growth 32→512 ticks = {growth:.2}, expected ≈4 (√16)");
}
