//! Reconstruction decoder — now a proper modgrad citizen.
//!
//! Frozen (Hebbian-warmed) `VisualCortex` → V4 spatial features → a LEARNED
//! per-pixel field decoder (`MlpHead`, out_dim=1: seam-correct, `Vjp`, serde) →
//! sigmoid soft-render → reconstruction MSE. The first real slice of the SDF
//! autoencoder: the decoder emits an occupancy/field, and training it de-jaggies
//! the retina's eyesight. Reuses `nn::{MlpOpt, recon_step}` — same modular
//! machinery as the other heads.
//!
//! Renders [input | decoder@init | decoder@trained]. Run:
//!   cargo run --release --example bezier_fit --bin train_recon

#[path = "nn.rs"]
mod nn;

use modgrad_codec::mlp::MlpHead;
use modgrad_codec::retina::VisualCortex;
use modgrad_training::optim::OptimizerConfig;
use nn::{recon_step, to_rgb, MlpOpt, H, W};
use std::fs::File;
use std::io::{BufWriter, Read, Write};

const GH: usize = 32; // V4 grid
const GW: usize = 32;

fn load_masks(path: &str, max: usize) -> Vec<Vec<f32>> {
    let mut f = File::open(path).unwrap();
    let mut hdr = [0u8; 16];
    f.read_exact(&mut hdr).unwrap();
    let count = u32::from_le_bytes(hdr[0..4].try_into().unwrap()) as usize;
    let n = u32::from_le_bytes(hdr[4..8].try_into().unwrap()) as usize;
    let (h, w) = (
        u32::from_le_bytes(hdr[8..12].try_into().unwrap()) as usize,
        u32::from_le_bytes(hdr[12..16].try_into().unwrap()) as usize,
    );
    let (ab, mb) = (n * 2 * 4, h * w * 4);
    let take = count.min(max);
    let mut out = Vec::with_capacity(take);
    for _ in 0..take {
        let mut s = vec![0u8; ab];
        f.read_exact(&mut s).unwrap();
        let mut m = vec![0u8; mb];
        f.read_exact(&mut m).unwrap();
        out.push(m.chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect());
    }
    out
}

/// V4 features pixel-major `[GH*GW × ch]` (the layout `spatial_tokens` returns).
fn v4_pixels(c: &VisualCortex, mask: &[f32]) -> (usize, Vec<f32>) {
    let (tokens, n_tokens, ch) = c.spatial_tokens(&to_rgb(mask));
    assert_eq!(n_tokens, GH * GW);
    (ch, tokens)
}

/// Average-pool a 64×64 mask to the 32×32 grid (reconstruction target).
fn pool_target(mask: &[f32]) -> Vec<f32> {
    let (sy, sx) = (H / GH, W / GW);
    let mut t = vec![0.0f32; GH * GW];
    for y in 0..GH {
        for x in 0..GW {
            let mut s = 0.0;
            for dy in 0..sy { for dx in 0..sx { s += mask[(y * sy + dy) * W + (x * sx + dx)]; } }
            t[y * GW + x] = s / (sy * sx) as f32;
        }
    }
    t
}

fn field_recon(d: &MlpHead, feats: &[f32], npix: usize) -> Vec<f32> {
    let (field, _) = d.forward(feats, npix);
    field.iter().map(|&x| 1.0 / (1.0 + (-x).exp())).collect()
}

fn main() {
    let train = load_masks("data/prep_train/train.bin", 400);
    let val = load_masks("data/prep_val/train.bin", 12);
    println!("train {} / val {} glyphs", train.len(), val.len());

    let mut cortex = VisualCortex::preserve_spatial(H, W);
    let bank: Vec<Vec<f32>> = train.iter().take(256).map(|m| to_rgb(m)).collect();
    let refs: Vec<&[f32]> = bank.iter().map(|v| v.as_slice()).collect();
    cortex.train_hebbian(&refs, 3, 0.01);

    let t0 = std::time::Instant::now();
    let mut ch = 0;
    let feats: Vec<Vec<f32>> = train.iter().map(|m| { let (c, f) = v4_pixels(&cortex, m); ch = c; f }).collect();
    let targs: Vec<Vec<f32>> = train.iter().map(|m| pool_target(m)).collect();
    let vfeats: Vec<Vec<f32>> = val.iter().map(|m| v4_pixels(&cortex, m).1).collect();
    let vtargs: Vec<Vec<f32>> = val.iter().map(|m| pool_target(m)).collect();
    println!("encoded V4 features (dim {ch}) in {:.1}s", t0.elapsed().as_secs_f32());
    let npix = GH * GW;

    // proper-citizen field decoder: MlpHead(in=ch, hid=96, out=1)
    let mut dec = MlpHead::new(ch, 96, 1);
    let dec_init = dec.clone();
    let cfg = OptimizerConfig { lr: 3e-3, weight_decay: 1e-5, grad_clip: 1.0, ..Default::default() };
    let mut opt = MlpOpt::new(&dec, cfg);

    let recon_mse = |d: &MlpHead, fs: &[Vec<f32>], ts: &[Vec<f32>]| -> f32 {
        let mut s = 0.0; let mut cnt = 0;
        for (f, t) in fs.iter().zip(ts) {
            let r = field_recon(d, f, npix);
            for i in 0..npix { let e = r[i] - t[i]; s += e * e; cnt += 1; }
        }
        s / cnt as f32
    };
    println!("val recon MSE @init  {:.5}", recon_mse(&dec, &vfeats, &vtargs));

    let (epochs, img_batch) = (40usize, 8usize);
    let mut rng = 99u64;
    for epoch in 0..epochs {
        let steps = train.len() / img_batch;
        let mut ep = 0.0;
        for _ in 0..steps {
            let mut xs = Vec::with_capacity(img_batch * npix * ch);
            let mut ts = Vec::with_capacity(img_batch * npix);
            for _ in 0..img_batch {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let idx = (rng >> 33) as usize % train.len();
                xs.extend_from_slice(&feats[idx]);
                ts.extend_from_slice(&targs[idx]);
            }
            ep += recon_step(&mut dec, &mut opt, &xs, &ts, img_batch * npix);
        }
        if epoch % 8 == 0 || epoch == epochs - 1 {
            println!("epoch {epoch:3}  train {:.5}  val {:.5}", ep / (train.len() / img_batch) as f32, recon_mse(&dec, &vfeats, &vtargs));
        }
    }
    println!("val recon MSE @trained {:.5}", recon_mse(&dec, &vfeats, &vtargs));

    let json = serde_json::to_string(&dec).unwrap();
    std::fs::write("data/recon_decoder.json", &json).unwrap();
    println!("saved field decoder → data/recon_decoder.json ({} KB)", json.len() / 1024);

    // montage: input64 | before(init)↑ | after(trained)↑
    let rows = val.len();
    let cell = W + 2;
    let (cols, mw, mh) = (3, 3 * cell, rows * cell);
    let mut img = vec![24u8; mw * mh];
    let up = |g: &[f32], out: &mut [u8], ox: usize, oy: usize, mw: usize| {
        for y in 0..H { for x in 0..W {
            let v = g[(y * GH / H) * GW + (x * GW / W)];
            out[(oy + y) * mw + ox + x] = (v.clamp(0.0, 1.0) * 255.0) as u8;
        }}
    };
    for r in 0..rows {
        let oy = r * cell + 1;
        for y in 0..H { for x in 0..W { img[(oy + y) * mw + 1 + x] = (val[r][y * W + x].clamp(0.0, 1.0) * 255.0) as u8; } }
        up(&field_recon(&dec_init, &vfeats[r], npix), &mut img, cell + 1, oy, mw);
        up(&field_recon(&dec, &vfeats[r], npix), &mut img, 2 * cell + 1, oy, mw);
    }
    let _ = cols;
    let path = "/tmp/claude-1000/-steam-rotko-digitointi/4c4e2a37-f755-4137-aaa5-a0cd663700b7/scratchpad/recon_before_after.pgm";
    let mut f = BufWriter::new(File::create(path).unwrap());
    write!(f, "P5\n{mw} {mh}\n255\n").unwrap();
    f.write_all(&img).unwrap();
    f.flush().unwrap();
    println!("wrote {path}  (input | decoder@init | decoder@trained)");
}
