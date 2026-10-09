//! Sync pairs must be random pairs, not self-pairs.
//!
//! Regression: indices were drawn as `SimpleRng::next_u64() % d`. The low k
//! bits of an LCG cycle with period 2^k, so for power-of-two `d` the left and
//! right index lists were the same permutation: every region's sync-out pairs
//! were (i, i) — the readout saw squared activations, no synchronization
//! between neurons — and ~21% of global pairs were self-pairs.

use modgrad_ctm::graph::{RegionalConfig, RegionalWeights};

#[test]
fn sync_pairs_are_mostly_distinct_neurons() {
    for (name, cfg) in [
        ("eight_region_small_scaled c16", RegionalConfig::eight_region_small_scaled(128, 100, 16, 16, 4)),
        ("eight_region_small_scaled c64", RegionalConfig::eight_region_small_scaled(128, 100, 16, 64, 4)),
        ("eight_region(16,4,2)", RegionalConfig::eight_region(16, 4, 2)),
    ] {
        let w = RegionalWeights::new(cfg);
        let frac = |l: &[usize], r: &[usize]| l.iter().zip(r).filter(|(a, b)| a == b).count() as f32 / l.len() as f32;
        let g = frac(&w.global_sync_left, &w.global_sync_right);
        assert!(g < 0.1, "{name}: {:.0}% global self-pairs", g * 100.0);
        for (ri, r) in w.regions.iter().enumerate() {
            // Random pairs among d neurons are self-pairs ~1/d of the time
            // (25% in a 4-neuron region is expected, 100% is the bug).
            let chance = 1.0 / r.config.d_model as f32;
            let forced = r.config.n_random_pairing_self as f32 / r.sync_out_left.len() as f32;
            let bound = forced + 2.0 * chance + 0.15;
            let s = frac(&r.sync_out_left, &r.sync_out_right);
            assert!(s < bound, "{name} region {ri} (d={}): {:.0}% sync-out self-pairs", r.config.d_model, s * 100.0);
            let a = frac(&r.sync_action_left, &r.sync_action_right);
            assert!(a < bound, "{name} region {ri} (d={}): {:.0}% sync-action self-pairs", r.config.d_model, a * 100.0);
        }
    }
}
