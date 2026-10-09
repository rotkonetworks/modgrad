//! Bridge mechanics on a tiny random Llama-family LM (fast; needs a GPU
//! because the BLT cross-attention is device-resident).

use modgrad_mouth::*;
use modgrad_transformer::model::GptModel;
use modgrad_transformer::seq::{tiny_llama_model, Segment};

fn have_gpu() -> bool { modgrad_device::backend::rocm::ffi::runtime_available() }

fn enc_states(n_layers: usize, n_enc: usize, ed: usize, seed: u64) -> EncStates {
    let mut r = modgrad_compute::neuron::SimpleRng::new(seed);
    (0..n_layers).map(|_| (0..n_enc * ed).map(|_| r.next_normal()).collect()).collect()
}

#[test]
fn alpha_zero_is_bit_identical() {
    if !have_gpu() { eprintln!("no GPU, skip"); return; }
    let lm = tiny_llama_model(3);
    let cfg = GatedXAttnConfig { lm_dim: 32, enc_dim: 16, num_heads: 2, head_dim: 8, norm_eps: 1e-6 };
    let br = Bridge::new(cfg, vec![(0, 0), (2, 1)], 5, 0.0).unwrap();
    let toks: Vec<u32> = vec![3, 17, 42, 8, 1, 49];
    let e = enc_states(2, 5, 16, 9);
    let segs = vec![Segment { start: 0, len: 6 }];
    let w = forward(&lm, &br, lm.embed_seq(&toks), 0, &segs, &[&e], false).unwrap();
    let rows: Vec<usize> = (0..6).collect();
    let (a, _) = lm.logits_rows(&w.h, &rows);
    let b = lm.forward_seq_logits(&toks);
    assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()), "α=0 bridge changed logits");
}

#[test]
fn bridge_grads_match_directional_fd_tiny() {
    if !have_gpu() { eprintln!("no GPU, skip"); return; }
    let lm = tiny_llama_model(3);
    let cfg = GatedXAttnConfig { lm_dim: 32, enc_dim: 16, num_heads: 2, head_dim: 8, norm_eps: 1e-6 };
    let mut br = Bridge::new(cfg, vec![(0, 0), (1, 1)], 5, 0.6).unwrap();
    let toks: Vec<u32> = vec![3, 17, 42, 8, 1, 49, 7];
    let segs = vec![Segment { start: 0, len: 4 }, Segment { start: 4, len: 3 }];
    let e0 = enc_states(2, 5, 16, 9);
    let e1 = enc_states(2, 3, 16, 10);
    let encs = [&e0, &e1];
    let rows = vec![1usize, 3, 5, 6];
    let tg = vec![5u32, 9, 0, 33];
    let eps: f32 = std::env::var("FD_EPS").ok().and_then(|v| v.parse().ok()).unwrap_or(3e-3);
    let report = directional_gradcheck(&lm, &mut br, &toks, &segs, &encs, &rows, &tg, eps);
    for (name, a, fd, rel) in &report { eprintln!("{name:<12} analytic {a:+.6e} fd {fd:+.6e} rel {rel:.2e}"); }
    assert!(report.iter().all(|r| r.3 < 2e-2), "gradcheck failed");
}

