//! `inspect` on the typed CTM (the one `modgrad-tasks` trains): the probe
//! reproduces the plain forward, the recorded GLU is the one behind `z`, the
//! readers are the output pairs, and records are deterministic.

use modgrad_ctm::config::{CtmConfig, ExitStrategy};
use modgrad_ctm::forward::{ctm_forward_typed_batched, compute_certainty_pub};
use modgrad_ctm::inspect::{inspect, typed_layout, typed_probe, BatchProbe, Config, Input, Inspectable, InspectError, Layout, Tag, TickSelect};
use modgrad_ctm::weights::{CtmWeights, CtmWeightsTyped};
use modgrad_device::backend::tensor::Cpu;

const RAW: usize = 6;

fn weights(seed: u64, ticks: usize, deep: bool) -> CtmWeightsTyped<Cpu> {
    let cfg = CtmConfig {
        iterations: ticks, d_model: 12, d_input: 8, heads: 2, n_synch_out: 12, n_synch_action: 6, synapse_depth: 2,
        memory_length: 3, deep_nlms: deep, memory_hidden_dims: 4, out_dims: 5, n_random_pairing_self: 0, min_width: 16,
        exit_strategy: ExitStrategy::None, collect_trajectories: false, spatial: None,
        sync_norm: modgrad_ctm::SyncNorm::Linear, attn_sink: modgrad_ctm::AttnSink::LearnedKey,
    };
    CtmWeightsTyped::<Cpu>::from_untyped(&CtmWeights::new_seeded(cfg, RAW, seed)).unwrap()
}

fn obs(n: usize) -> Vec<f32> {
    (0..n * RAW).map(|i| ((i * 37 % 101) as f32 / 50.0) - 1.0).collect()
}

struct Typed { w: CtmWeightsTyped<Cpu> }

impl Inspectable<Vec<f32>> for Typed {
    fn layout(&self) -> Result<Layout, InspectError> { typed_layout(&self.w, 3) }
    fn probe(&mut self, batch: &[&Vec<f32>]) -> Result<BatchProbe, InspectError> {
        let flat: Vec<f32> = batch.iter().flat_map(|x| x.iter().copied()).collect();
        typed_probe(&self.w, &flat, batch.len())
    }
}

/// The cached and cache-free batched forwards agree to rounding (not bitwise).
fn close(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b) { assert!((x - y).abs() <= 1e-4 * y.abs().max(1.0), "{x} vs {y}"); }
}

#[test]
fn probe_reproduces_the_forward_and_the_glu() {
    for deep in [true, false] {
        let w = weights(3, 4, deep);
        let (b, d) = (5, 12);
        let o = obs(b);
        let probe = typed_probe(&w, &o, b).unwrap();
        // Same forward without the cache: last-tick state and predictions.
        let mut act = w.start_activated.to_vec().unwrap().repeat(b);
        let mut tr = w.start_trace.to_vec().unwrap().repeat(b);
        let (preds, _) = ctm_forward_typed_batched(&w, &mut act, &mut tr, &o, b).unwrap();
        assert_eq!(probe.ticks.len(), 4);
        close(&probe.ticks[3].z, &act);
        for (t, p) in preds.iter().enumerate() {
            let pl = probe.ticks[t].layers.iter().find(|l| l.name == "pred").unwrap();
            close(&pl.data, p);
            let c = probe.ticks[t].certainty.as_ref().unwrap();
            assert!((c[2] - compute_certainty_pub(&pl.data[2 * 5..3 * 5])[1]).abs() < 1e-6);
        }
        // z = value * sigmoid(gate): the recorded pair is the GLU behind z
        // (deep: stage 2; shallow: stage 1 when it is a plain pair).
        for tp in &probe.ticks {
            if let Some((v, g)) = &tp.glu {
                for i in 0..b * d {
                    let want = v[i] / (1.0 + (-g[i]).exp());
                    assert!((tp.z[i] - want).abs() <= 1e-5 * want.abs().max(1.0), "{} vs {want}", tp.z[i]);
                }
            }
        }
        assert!(probe.ticks[0].glu.is_some(), "the NLM's last stage has out_per 2: a GLU is in the path (deep={deep})");
    }
}

#[test]
fn readers_are_the_output_pairs() {
    let w = weights(5, 3, true);
    let lay = typed_layout(&w, 4).unwrap();
    let np = w.sync_out_left.len();
    let ow = w.output_proj.weight.to_vec().unwrap();
    let col = |i: usize| (0..5).map(|o| ow[o * np + i].powi(2)).sum::<f32>().sqrt();
    // Every pair appears once on each side (once if it is (n, n)); counts match the pair lists.
    let selfp = (0..np).filter(|&i| w.sync_out_left[i] == w.sync_out_right[i]).count();
    assert_eq!(lay.readers.iter().map(|r| r.0 as usize).sum::<usize>(), 2 * np - selfp);
    for (n, (total, rs)) in lay.readers.iter().enumerate() {
        let want = (0..np).filter(|&i| w.sync_out_left[i] == n || w.sync_out_right[i] == n).count();
        assert_eq!(*total as usize, want);
        assert!(rs.len() <= 4 && rs.len() <= want);
        assert!(rs.windows(2).all(|p| p[0].weight >= p[1].weight));
        for r in rs {
            let i = r.pair as usize;
            assert_eq!(r.weight, col(i));
            let (l, rr) = (w.sync_out_left[i], w.sync_out_right[i]);
            assert!((l == n && rr == r.partner as usize) || (rr == n && l == r.partner as usize));
        }
    }
}

#[test]
fn typed_records_are_deterministic() {
    let data: Vec<Input<Vec<f32>>> = (0..23).map(|i| Input {
        tag: Tag { id: i as u64, label: format!("c{}", i % 4), context: i as u32 % 5 + 1 },
        data: obs(23)[i * RAW..(i + 1) * RAW].to_vec(),
    }).collect();
    let cfg = Config { top_k: 3, bins: 10, tick: TickSelect::Last, batch: 7 };
    let run = || inspect(&mut Typed { w: weights(9, 4, true) }, &data, "c", &cfg).unwrap();
    let (a, b) = (run(), run());
    assert_eq!(a.neurons, b.neurons);
    assert_eq!(a.layers, b.layers);
    assert_eq!(a.neurons.len(), 12);
    assert!(a.neurons.iter().all(|n| n.hist.counts.iter().sum::<u64>() == 23 && n.regimes.unwrap().iter().sum::<u64>() == 23));
    let names: Vec<_> = a.layers.iter().map(|l| l.name.as_str()).collect();
    assert_eq!(names, ["z", "synapse", "sync_out", "pred"]);
}
