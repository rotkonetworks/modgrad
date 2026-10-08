//! Proof-of-life: train a CNN to regress the ordered boundary control
//! points of a shape from its raster mask, on purely synthetic data.
//!
//! Run:
//!   cargo run --release --example bezier_fit
//!   cargo run --release --example bezier_fit -- --steps 600 --overfit 16
//!
//! Two demonstrations that it LEARNS:
//!   1. OVERFIT a tiny fixed set  → train loss drives toward ~0.
//!   2. GENERALIZE: train on fresh random batches, eval on a held-out
//!      val set → val loss decreases.

mod model;
mod synth;

use model::{mse_loss, Model, Opt};
use modgrad_compute::tensor::Tensor;
use modgrad_training::optim::OptimizerConfig;
use synth::{gen_sample, Rng, Sample, N_CTRL};

const H: usize = 64;
const W: usize = 64;

/// Pack a slice of samples into (masks [n×1×H×W], gt [n×2N]).
fn pack(samples: &[Sample]) -> (Vec<f32>, Tensor) {
    let n = samples.len();
    let mut masks = Vec::with_capacity(n * H * W);
    let mut gt = Tensor::zeros(n, 2 * N_CTRL);
    for (b, s) in samples.iter().enumerate() {
        masks.extend_from_slice(&s.mask);
        gt.data[b * 2 * N_CTRL..(b + 1) * 2 * N_CTRL].copy_from_slice(&s.ctrl);
    }
    (masks, gt)
}

fn arg_val(args: &[String], flag: &str, default: usize) -> usize {
    args.iter()
        .position(|a| a == flag)
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let steps = arg_val(&args, "--steps", 500);
    let overfit_n = arg_val(&args, "--overfit", 12);

    // ── 0. Data-gen sanity: dump one mask (ASCII + PGM) ────────────
    let mut rng = Rng::new(7);
    let demo = gen_sample(&mut rng, H, W);
    let filled: usize = demo.mask.iter().filter(|&&v| v > 0.5).count();
    println!("=== synthetic sample (H={H} W={W}, N_CTRL={N_CTRL}) ===");
    println!("filled pixels: {filled}/{}  ('#'=inside, '+'=control anchor)", H * W);
    synth::dump_ascii(&demo.mask, H, W, &demo.ctrl);
    let pgm = "/tmp/claude-1000/-steam-rotko-digitointi/4c4e2a37-f755-4137-aaa5-a0cd663700b7/scratchpad/bezier_demo.pgm";
    if synth::write_pgm(pgm, &demo.mask, H, W).is_ok() {
        println!("wrote mask PGM → {pgm}");
    }

    // ── 1. OVERFIT a tiny fixed set ────────────────────────────────
    println!("\n=== overfit {overfit_n} fixed shapes (train loss → ~0) ===");
    let mut set_rng = Rng::new(42);
    let fixed: Vec<Sample> = (0..overfit_n).map(|_| gen_sample(&mut set_rng, H, W)).collect();
    let (masks, gt) = pack(&fixed);

    let mut m = Model::new(H, W);
    let cfg = OptimizerConfig { lr: 3e-3, weight_decay: 1e-5, grad_clip: 1.0, ..Default::default() };
    let mut opt = Opt::new(&m, cfg.clone());

    let t0 = std::time::Instant::now();
    for step in 0..steps {
        let (pred, cache) = m.forward(&masks, fixed.len());
        let (loss, d_pred) = mse_loss(&pred, &gt);
        let grads = m.backward(&d_pred, &cache);
        opt.step(&mut m, grads, cfg.lr);
        if step % (steps / 20).max(1) == 0 || step == steps - 1 {
            // Also report mean per-coord L1 error in pixels for intuition.
            let mut l1 = 0.0f32;
            for i in 0..pred.data.len() {
                l1 += (pred.data[i] - gt.data[i]).abs();
            }
            l1 /= pred.data.len() as f32;
            println!("step {step:4}  mse {loss:.6}  mean|Δ| {:.4} ({:.2}px)",
                     l1, l1 * W as f32);
        }
    }
    println!("overfit done in {:.1}s", t0.elapsed().as_secs_f32());

    // Show one prediction vs ground truth.
    let (pred, _) = m.forward(&masks, fixed.len());
    println!("\nsample 0 — pred vs gt (normalized xy):");
    for k in 0..N_CTRL {
        let (px, py) = (pred.data[2 * k], pred.data[2 * k + 1]);
        let (gx, gy) = (gt.data[2 * k], gt.data[2 * k + 1]);
        println!("  ctrl {k}: pred ({px:.3},{py:.3})  gt ({gx:.3},{gy:.3})");
    }

    // ── 2. GENERALIZATION: train on fresh batches, eval on val set ─
    println!("\n=== generalization: train fresh random batches, eval held-out val ===");
    let batch = 16usize;
    let mut m = Model::new(H, W);
    let mut opt = Opt::new(&m, cfg.clone());

    // Fixed val set (unseen during training).
    let mut val_rng = Rng::new(999);
    let val: Vec<Sample> = (0..64).map(|_| gen_sample(&mut val_rng, H, W)).collect();
    let (val_masks, val_gt) = pack(&val);

    let mut train_rng = Rng::new(1);
    let gen_steps = steps;
    for step in 0..gen_steps {
        let batch_samples: Vec<Sample> =
            (0..batch).map(|_| gen_sample(&mut train_rng, H, W)).collect();
        let (bm, bg) = pack(&batch_samples);
        let (pred, cache) = m.forward(&bm, batch);
        let (_loss, d_pred) = mse_loss(&pred, &bg);
        let grads = m.backward(&d_pred, &cache);
        opt.step(&mut m, grads, cfg.lr);

        if step % (gen_steps / 15).max(1) == 0 || step == gen_steps - 1 {
            let (vp, _) = m.forward(&val_masks, val.len());
            let (vloss, _) = mse_loss(&vp, &val_gt);
            let (tp, _) = m.forward(&bm, batch);
            let (tloss, _) = mse_loss(&tp, &bg);
            println!("step {step:4}  train mse {tloss:.6}  val mse {vloss:.6} ({:.2}px rms)",
                     vloss.sqrt() * W as f32);
        }
    }
    println!("\ndone.");
}
