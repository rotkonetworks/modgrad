//! G0: GFLOP/s of the exact CPU GEMMs `g1_cpu_gpt` trains with
//! (`seq::gemm_nt` forward, `gemm_nn` input grad, `gemm_tn_acc` weight
//! grad), at trainer shapes, on one thread and on the whole rayon pool; plus
//! one Llama block's forward + backward (attention included) at seq 1024.
//! Sizes the model for a box. Runs in well under 30 s.
//!   RAYON_NUM_THREADS=64 cargo run --release -p modgrad-lm-memory-bench --bin g0_gemm_bench
//! Env: G0_ROWS (4096), G0_D (512), G0_SEQ (1024), G0_VOCAB (50257).

use std::time::Instant;

use modgrad_transformer::config::*;
use modgrad_transformer::dims::*;
use modgrad_transformer::seq::{gemm_nn, gemm_nt, gemm_tn_acc, llama_family_model, BlockGrads, BlockSaved, Segment};
use modgrad_transformer::tensor::WeightView;

fn env(k: &str, v: usize) -> usize { std::env::var(k).ok().and_then(|s| s.parse().ok()).unwrap_or(v) }

fn fill(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n).map(|_| { s ^= s << 13; s ^= s >> 7; s ^= s << 17; ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5 }).collect()
}

/// Seconds per call: one warm-up, then repeat until ~0.4 s or 5 calls (a
/// warm-up over 1 s is the measurement).
fn time(mut f: impl FnMut()) -> f64 {
    let t = Instant::now();
    f();
    let first = t.elapsed().as_secs_f64();
    if first > 1.0 { return first; }
    let (t, mut n) = (Instant::now(), 0);
    while n < 5 && (n == 0 || t.elapsed().as_secs_f64() < 0.4) { f(); n += 1; }
    t.elapsed().as_secs_f64() / n as f64
}

fn gemms(rows: usize, d: usize, outs: &[usize]) {
    for &n in outs {
        let x = fill(rows * d, 1);
        let w = fill(n * d, 2);
        let dy = fill(rows * n, 3);
        let mut y = vec![0.0f32; rows * n];
        let mut dx = vec![0.0f32; rows * d];
        let mut dw = vec![0.0f32; n * d];
        let gf = 2.0 * rows as f64 * d as f64 * n as f64 / 1e9;
        let nt = time(|| gemm_nt(&x, WeightView::F32(&w), &mut y, rows, d, n));
        let nn = time(|| gemm_nn(&dy, WeightView::F32(&w), &mut dx, rows, n, d, false));
        let tn = time(|| gemm_tn_acc(&dy, &x, &mut dw, rows, n, d));
        println!("  {rows:>5} x {d:>4} x {n:>6}  nt {:7.1}  nn {:7.1}  tn_acc {:7.1} GFLOP/s   ({:.3} / {:.3} / {:.3} s)",
            gf / nt, gf / nn, gf / tn, nt, nn, tn);
    }
}

/// One Llama block (d, heads of 64, MLP 4d·2/3 rounded to 64, rows split
/// into segments of `seq`): forward with saved activations, then weight +
/// input backward.
fn block(rows: usize, d: usize, seq: usize) {
    let (hd, f) = (64, (8 * d / 3).div_ceil(64) * 64);
    let nh = d / hd;
    let config = GptConfig {
        model_dim: ModelDim::new(d), num_heads: NumHeads::new(nh), num_kv_heads: NumKvHeads::new(nh),
        head_dim: HeadDim::new(hd), num_layers: NumLayers::new(1), vocab_size: VocabSize::new(8),
        mlp_dim: MlpDim::new(f), max_seq_len: SeqLen::new(seq), rope_base: 10_000.0,
        qk_norm_scale: 1.0, use_qk_norm: false, window_pattern: WindowPattern::Full,
        mlp_activation: MlpActivation::SwiGlu, layer_overrides: vec![LayerOverride::default()], tie_embeddings: true,
        logit_cap: 0.0, recurrent_steps: 1, has_exit_gate: false, value_embed: ValueEmbedConfig::default(),
        residual: ResidualConfig { resid_start: 1.0, resid_end: 1.0, x0_start: 0.0, x0_end: 0.0, backout_lambda: 0.0 },
        smear: SmearConfig::default(), precision: Precision::F32, norm_eps: 1e-6,
    };
    let s = 0.02;
    let sc = |v: Vec<f32>| v.into_iter().map(|x| x * s).collect::<Vec<f32>>();
    let layer = modgrad_transformer::seq::LlamaLayerWeights {
        wq: sc(fill(d * d, 4)), wk: sc(fill(d * d, 5)), wv: sc(fill(d * d, 6)), wo: sc(fill(d * d, 7)),
        gate: sc(fill(f * d, 8)), up: sc(fill(f * d, 9)), down: sc(fill(d * f, 10)),
        attn_norm: vec![1.0; d], mlp_norm: vec![1.0; d],
    };
    let m = llama_family_model(config, fill(8 * d, 11), vec![1.0; d], None, vec![layer]).unwrap();
    let b = &m.blocks[0];
    let segs: Vec<Segment> = (0..rows.div_ceil(seq)).map(|i| Segment { start: i * seq, len: seq.min(rows - i * seq) }).collect();
    let x = fill(rows * d, 12);
    let mut sv = BlockSaved::default();
    let fwd = time(|| { let mut h = x.clone(); b.forward_seq(&mut h, &segs, &m.rope, &m.lambdas, Some(&mut sv)); });
    let mut g = BlockGrads::zeros(b);
    let bwd = time(|| { let mut dh = x.clone(); b.backward_seq_weights(&mut dh, &sv, &segs, &m.rope, &m.lambdas, &mut g); });
    let proj = 2.0 * rows as f64 * (4.0 * d as f64 * d as f64 + 3.0 * d as f64 * f as f64);
    let attn = 2.0 * 2.0 * nh as f64 * hd as f64 * segs.iter().map(|s| (s.len * (s.len + 1) / 2) as f64).sum::<f64>();
    let gf = (proj + attn) / 1e9;
    println!("  block d {d} mlp {f} rows {rows} seq {seq}: fwd {fwd:.3} s ({:.1} GFLOP/s)  fwd+bwd {:.3} s ({:.1} GFLOP/s, bwd counted 2x fwd)  → {:.0} tok/s/layer",
        gf / fwd, fwd + bwd, 3.0 * gf / (fwd + bwd), rows as f64 / (fwd + bwd));
}

fn main() {
    let (rows, d, seq, vocab) = (env("G0_ROWS", 4096), env("G0_D", 512), env("G0_SEQ", 1024), env("G0_VOCAB", 50257));
    let all = rayon::current_num_threads();
    let outs = [d, 3 * d, 4 * d];
    let one = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    let t0 = Instant::now();
    println!("G0 CPU GEMM bench (matrixmultiply sgemm, rayon tiles); avx512f {} avx2 {} fma {}",
        std::is_x86_feature_detected!("avx512f"), std::is_x86_feature_detected!("avx2"), std::is_x86_feature_detected!("fma"));
    println!("1 thread (rows {}):", rows / 8);
    one.install(|| gemms(rows / 8, d, &outs));
    one.install(|| gemms(rows / 8, d, &[vocab / 8]));
    println!("{all} threads (rows {rows}):");
    gemms(rows, d, &outs);
    gemms(rows, d, &[vocab]);
    block(rows, d, seq);
    println!("total {:.1} s", t0.elapsed().as_secs_f64());
}
