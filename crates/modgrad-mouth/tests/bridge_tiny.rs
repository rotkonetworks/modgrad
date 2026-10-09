//! Bridge mechanics on a tiny random Llama-family LM (fast; needs a GPU
//! because the BLT cross-attention is device-resident).

use modgrad_mouth::*;
use modgrad_transformer::seq::{tiny_llama_model, Segment};

fn have_gpu() -> bool { modgrad_device::backend::rocm::ffi::runtime_available() }

/// Two ticks × a few positions × two roles of random state.
fn mem(n: usize, ed: usize, seed: u64) -> Vec<MemToken> {
    let mut r = modgrad_compute::neuron::SimpleRng::new(seed);
    (0..n).map(|i| MemToken {
        role: (i % 2) as u16, tick: (i / 3 % 2) as u16, pos: i as u32,
        vec: (0..ed).map(|_| r.next_normal()).collect(),
    }).collect()
}

fn small_cfg() -> GatedXAttnConfig {
    GatedXAttnConfig { lm_dim: 32, enc_dim: 16, num_heads: 2, head_dim: 8, norm_eps: 1e-6 }
}

#[test]
fn alpha_zero_is_bit_identical() {
    if !have_gpu() { eprintln!("no GPU, skip"); return; }
    let lm = tiny_llama_model(3);
    let mut br = Bridge::new(small_cfg(), vec![0, 2], 4, 3, 5, 0.0).unwrap();
    // non-trivial tick/role tables so the check isn't vacuous
    for v in br.mem.tick.iter_mut() { *v = 0.3; }
    let toks: Vec<u32> = vec![3, 17, 42, 8, 1, 49];
    let m = mem(5, 16, 9);
    let segs = vec![Segment { start: 0, len: 6 }];
    let w = forward(&lm, &br, lm.embed_seq(&toks), 0, &segs, &[&m], false, false).unwrap();
    let rows: Vec<usize> = (0..6).collect();
    let (a, _) = lm.logits_rows(&w.h, &rows);
    let b = lm.forward_seq_logits(&toks);
    assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()), "α=0 bridge changed logits");
}

#[test]
fn bridge_grads_match_directional_fd_tiny() {
    if !have_gpu() { eprintln!("no GPU, skip"); return; }
    let lm = tiny_llama_model(3);
    let mut br = Bridge::new(small_cfg(), vec![0, 1], 4, 3, 5, 0.6).unwrap();
    let mut r = modgrad_compute::neuron::SimpleRng::new(1);
    for v in br.mem.tick.iter_mut().chain(br.mem.role.iter_mut()) { *v = 0.3 * r.next_normal(); }
    let toks: Vec<u32> = vec![3, 17, 42, 8, 1, 49, 7];
    let segs = vec![Segment { start: 0, len: 4 }, Segment { start: 4, len: 3 }];
    let m0 = mem(5, 16, 9);
    let m1 = mem(3, 16, 10);
    let mems: [&[MemToken]; 2] = [&m0, &m1];
    let rows = vec![1usize, 3, 5, 6];
    let tg = vec![5u32, 9, 0, 33];
    let eps: f32 = std::env::var("FD_EPS").ok().and_then(|v| v.parse().ok()).unwrap_or(3e-3);
    let report = directional_gradcheck(&lm, &mut br, &toks, &segs, &mems, &rows, &tg, eps);
    for (name, a, fd, rel) in &report { eprintln!("{name:<16} analytic {a:+.6e} fd {fd:+.6e} rel {rel:.2e}"); }
    assert!(report.iter().all(|r| r.3 < 2e-2), "gradcheck failed");
}

#[test]
#[ignore]
fn bench_block_at_smollm3_width() {
    if !have_gpu() { return; }
    let cfg = GatedXAttnConfig { lm_dim: 2048, enc_dim: 256, num_heads: 4, head_dim: 64, norm_eps: 1e-6 };
    let mut b = GatedXAttn::new(cfg, 1, 0.5).unwrap();
    let rows = 20;
    let mut y: Vec<f32> = (0..rows * 2048).map(|i| ((i % 17) as f32 - 8.0) * 0.1).collect();
    let enc: Vec<f32> = (0..64 * 256).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
    let _ = b.forward(&mut y.clone(), &enc, false).unwrap(); // warm-up
    let t = std::time::Instant::now();
    let s = b.forward(&mut y, &enc, true).unwrap().unwrap();
    let tf = t.elapsed().as_secs_f32();
    let t = std::time::Instant::now();
    let mut dy = y.clone();
    b.backward(&mut dy, &s, None).unwrap();
    eprintln!("one block, {rows} rows x 64 mem: fwd {:.1} ms, bwd {:.1} ms", tf * 1e3, t.elapsed().as_secs_f32() * 1e3);
}
