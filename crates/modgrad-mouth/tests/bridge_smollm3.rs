//! End-to-end FD gradcheck of the bridge through REAL SmolLM3-3B layers
//! (CPU f32 LM, GPU f32 bridge). Needs the HF cache snapshot + a GPU.
//!   cargo test --release -p modgrad-mouth --test bridge_smollm3 -- --ignored --nocapture

use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family};
use modgrad_mouth::*;
use modgrad_transformer::seq::Segment;

#[test]
#[ignore]
fn bridge_gradcheck_through_real_smollm3_layers() {
    let Some(snap) = hf_cache_snapshot("HuggingFaceTB/SmolLM3-3B") else { eprintln!("no model"); return };
    if !modgrad_device::backend::rocm::ffi::runtime_available() { eprintln!("no GPU"); return; }
    // First 3 real decoder layers (layer 3 would be the first NoPE layer;
    // take 4 so one NoPE layer is on the path) + final norm + tied LM head.
    let n_layers: usize = std::env::var("GC_LAYERS").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
    let lm = load_hf_llama_family(&snap, 128, Some(n_layers)).unwrap();
    let cfg = GatedXAttnConfig { lm_dim: 2048, enc_dim: 256, num_heads: 4, head_dim: 64, norm_eps: 1e-6 };
    // Block 0 before layer 0 (grads cross all n_layers), block 1 before layer 2.
    let mut br = Bridge::new(cfg, vec![0, 2], 4, 3, 21, 0.6).unwrap();
    let mut r = modgrad_compute::neuron::SimpleRng::new(5);
    for v in br.mem.tick.iter_mut().chain(br.mem.role.iter_mut()) { *v = 0.3 * r.next_normal(); }
    let toks: Vec<u32> = vec![791, 6864, 315, 9822, 374, 12366, 13, 578, 6864, 315, 9635, 374];
    let segs = vec![Segment { start: 0, len: toks.len() }];
    let mem: Vec<MemToken> = (0..16).map(|i| MemToken {
        role: (i % 3) as u16, tick: (i / 4 % 4) as u16, pos: i as u32,
        vec: (0..256).map(|_| r.next_normal()).collect(),
    }).collect();
    let rows: Vec<usize> = vec![4, 8, 11];
    let tg = vec![12366u32, 6864, 7295];
    // f32 FD through a 3B-scale head has no single good eps: 3e-3 is at the
    // roundoff floor for small-magnitude grads (and for k-bias, whose true
    // grad is 0 by softmax shift-invariance), 1e-2 shows curvature on the
    // weight matrices. Each entry must pass at one of the two step sizes.
    let r1 = directional_gradcheck(&lm, &mut br, &toks, &segs, &[&mem[..]], &rows, &tg, 3e-3);
    let r2 = directional_gradcheck(&lm, &mut br, &toks, &segs, &[&mem[..]], &rows, &tg, 1e-2);
    let mut worst: f64 = 0.0;
    for ((name, a, fd1, rel1), (_, _, fd2, rel2)) in r1.iter().zip(&r2) {
        let best = rel1.min(*rel2);
        eprintln!("{name:<16} analytic {a:+.6e}  fd(3e-3) {fd1:+.6e} rel {rel1:.2e}  fd(1e-2) {fd2:+.6e} rel {rel2:.2e}");
        worst = worst.max(best);
    }
    eprintln!("layers={n_layers} worst best-of-two rel {worst:.2e}");
    assert!(worst < 2e-2);
}
