//! Bridge mechanics on a tiny random Llama-family LM (fast; needs a GPU
//! because the BLT cross-attention is device-resident).

use modgrad_mouth::*;
use modgrad_transformer::model::GptModel;
use modgrad_transformer::seq::{cross_entropy_rows, tiny_llama_model, Segment};

fn have_gpu() -> bool { modgrad_device::backend::rocm::ffi::runtime_available() }

fn enc_states(n_layers: usize, n_enc: usize, ed: usize, seed: u64) -> EncStates {
    let mut r = modgrad_compute::neuron::SimpleRng::new(seed);
    (0..n_layers).map(|_| (0..n_enc * ed).map(|_| r.next_normal()).collect()).collect()
}

fn loss(lm: &GptModel, br: &Bridge, toks: &[u32], segs: &[Segment], encs: &[&EncStates],
        rows: &[usize], tg: &[u32]) -> f64 {
    let h = lm.embed_seq(toks);
    let w = forward(lm, br, h, 0, segs, encs, false).unwrap();
    let (lg, _) = lm.logits_rows(&w.h, rows);
    cross_entropy_rows(&lg, tg, lm.config.vocab_size.get()).0 as f64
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
    let report = check(&lm, &mut br, &toks, &segs, &encs, &rows, &tg, eps);
    for (name, a, fd, rel) in &report { eprintln!("{name:<12} analytic {a:+.6e} fd {fd:+.6e} rel {rel:.2e}"); }
    assert!(report.iter().all(|r| r.3 < 2e-2), "gradcheck failed");
}

/// Directional FD for every param tensor of every block (and α).
#[allow(clippy::too_many_arguments)]
pub fn check(lm: &GptModel, br: &mut Bridge, toks: &[u32], segs: &[Segment], encs: &[&EncStates],
             rows: &[usize], tg: &[u32], eps: f32) -> Vec<(String, f64, f64, f64)> {
    let vocab = lm.config.vocab_size.get();
    br.zero_grads().unwrap();
    let w = forward(lm, br, lm.embed_seq(toks), 0, segs, encs, true).unwrap();
    let (lg, _) = lm.logits_rows(&w.h, rows);
    let (_, dl) = cross_entropy_rows(&lg, tg, vocab);
    let mut dh = vec![0.0f32; w.h.len()];
    lm.backward_logits_rows(&w.h, rows, &dl, &mut dh);
    backward(lm, br, &w, dh, segs, encs, false).unwrap();
    let mut out = Vec::new();
    let mut rng = modgrad_compute::neuron::SimpleRng::new(77);
    for bi in 0..br.blocks.len() {
        let grads = br.blocks[bi].grads_host();
        for (pi, pname) in ["q", "k", "v", "o"].iter().enumerate() {
            for (is_bias, g) in [(false, &grads[pi].0), (true, &grads[pi].1)] {
                let u: Vec<f32> = (0..g.len()).map(|_| rng.next_normal()).collect();
                let analytic: f64 = g.iter().zip(&u).map(|(a, b)| (*a as f64) * (*b as f64)).sum();
                let mut lp = [0.0f64; 2];
                for (k, sgn) in [1.0f32, -1.0].iter().enumerate() {
                    let orig = { let l = &br.blocks[bi].host[pi]; if is_bias { l.bias.clone() } else { l.weight.clone() } };
                    {
                        let l = &mut br.blocks[bi].host[pi];
                        let p = if is_bias { &mut l.bias } else { &mut l.weight };
                        for (x, du) in p.iter_mut().zip(&u) { *x += sgn * eps * du; }
                    }
                    br.blocks[bi].sync().unwrap();
                    lp[k] = loss(lm, br, toks, segs, encs, rows, tg);
                    let l = &mut br.blocks[bi].host[pi];
                    if is_bias { l.bias = orig; } else { l.weight = orig; }
                    br.blocks[bi].sync().unwrap();
                }
                let fd = (lp[0] - lp[1]) / (2.0 * eps as f64);
                let rel = (fd - analytic).abs() / fd.abs().max(analytic.abs()).max(1e-2);
                out.push((format!("b{bi}.{pname}.{}", if is_bias { "b" } else { "W" }), analytic, fd, rel));
            }
        }
        let a0 = br.blocks[bi].alpha;
        br.blocks[bi].alpha = a0 + eps;
        let lp = loss(lm, br, toks, segs, encs, rows, tg);
        br.blocks[bi].alpha = a0 - eps;
        let lm_ = loss(lm, br, toks, segs, encs, rows, tg);
        br.blocks[bi].alpha = a0;
        let fd = (lp - lm_) / (2.0 * eps as f64);
        let an = br.blocks[bi].d_alpha as f64;
        out.push((format!("b{bi}.alpha"), an, fd, (fd - an).abs() / fd.abs().max(an.abs()).max(1e-2)));
    }
    out
}
