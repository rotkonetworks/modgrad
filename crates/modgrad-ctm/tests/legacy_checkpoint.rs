//! Shipped-checkpoint compatibility guard.
//!
//! `fixtures/parity_weights_legacy.json` is the parity CTM shipped on
//! modgrad.com (`public/models/parity_weights.json`), written before
//! `sync_norm` / `attn_sink` existed. `fixtures/parity_reference_legacy.json`
//! holds the per-tick predictions that the exporter recorded at the time.
//!
//! Invariant: an old checkpoint must load with the legacy semantics and give
//! **bit-identical** per-tick predictions. Any new config field must default
//! (on deserialise) to the behaviour the checkpoint was trained with.

use modgrad_ctm::forward::{ctm_forward, CtmInput};
use modgrad_ctm::weights::{CtmState, CtmWeights};
use serde::Deserialize;

#[derive(Deserialize)]
struct Sample {
    bits: Vec<f32>,
    predictions: Vec<Vec<f32>>,
}
#[derive(Deserialize)]
struct Reference {
    samples: Vec<Sample>,
}

fn fixture(name: &str) -> String {
    format!("{}/tests/fixtures/{}", env!("CARGO_MANIFEST_DIR"), name)
}

#[test]
fn legacy_parity_checkpoint_is_bit_identical() {
    let w = CtmWeights::load(&fixture("parity_weights_legacy.json")).expect("load legacy weights");
    let r: Reference = serde_json::from_str(
        &std::fs::read_to_string(fixture("parity_reference_legacy.json")).unwrap(),
    )
    .unwrap();
    assert!(!r.samples.is_empty());
    for (si, s) in r.samples.iter().enumerate() {
        let mut state = CtmState::new(&w);
        let out = ctm_forward(&w, &mut state, CtmInput::Raw {
            obs: &s.bits, n_tokens: s.bits.len(), raw_dim: 1,
        });
        assert_eq!(out.predictions.len(), s.predictions.len(), "sample {si}: tick count");
        for (t, (got, want)) in out.predictions.iter().zip(&s.predictions).enumerate() {
            for (j, (g, e)) in got.iter().zip(want).enumerate() {
                // Bit-identical on the CPU build. With `rocm` compiled in, some
                // ops dispatch to the GPU and round differently (observed 16 ulp),
                // which is a backend difference, not a semantics change.
                if cfg!(feature = "rocm") {
                    assert!((g - e).abs() <= 1e-5 * (1.0 + e.abs()),
                        "sample {si} tick {t} logit {j}: got {g} want {e}");
                } else {
                    assert_eq!(g.to_bits(), e.to_bits(),
                        "sample {si} tick {t} logit {j}: got {g} want {e} (not bit-identical)");
                }
            }
        }
    }
}

#[test]
fn legacy_checkpoint_config_loads_as_legacy_sqrt() {
    let w = CtmWeights::load(&fixture("parity_weights_legacy.json")).unwrap();
    assert_eq!(w.config.sync_norm, modgrad_ctm::SyncNorm::LegacySqrt);
}

/// New configs (built in code) get the CMM normalisation, and it survives a
/// save/load round-trip through the named binary format.
#[test]
fn new_config_is_linear_and_roundtrips() {
    let cfg = modgrad_ctm::CtmConfig { d_model: 16, d_input: 8, n_synch_out: 16,
        n_synch_action: 8, out_dims: 2, ..Default::default() };
    assert_eq!(cfg.sync_norm, modgrad_ctm::SyncNorm::Linear);
    let w = CtmWeights::new(cfg, 3);
    let path = std::env::temp_dir().join(format!("syncnorm_rt_{}.bin", std::process::id()));
    w.save(path.to_str().unwrap()).unwrap();
    let back = CtmWeights::load(path.to_str().unwrap()).unwrap();
    std::fs::remove_file(&path).ok();
    assert_eq!(back.config.sync_norm, modgrad_ctm::SyncNorm::Linear);
}
