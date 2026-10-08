//! Real input → encode → decode reconstruction through `VisualCortex`.
//!
//! Baseline for the "pointy eyesight" question: take a recognizable shape
//! (a real glyph mask from our svg-fonts prep, no PNG dep), Hebbian-train the
//! cortex so V2/V4 hold real features (random init would be trivial noise),
//! then run encode (retina→V1→V2→V4) and decode via the SAME linear conv
//! adjoint the retina dreams through. With no smoothness/shape prior the
//! round-trip is expected to come back speckled — the before-picture the V4
//! curve-bottleneck + differentiable renderer will replace. Pure Rust, CPU.
//!
//! Run (after prep_data has written data/prep_train/train.bin):
//!   cargo run --release --example bezier_fit --bin retina_recon

use modgrad_codec::retina::VisualCortex;
use std::fs::File;
use std::io::{BufWriter, Read, Write};

const H: usize = 64;
const W: usize = 64;

fn leaky(v: &mut [f32]) {
    for x in v.iter_mut() {
        if *x < 0.0 {
            *x *= 0.1;
        }
    }
}

/// Load the first `max` masks from a prep `train.bin` (skips the anchor block).
fn load_masks(path: &str, max: usize) -> Vec<Vec<f32>> {
    let mut f = File::open(path).expect("open train.bin");
    let mut hdr = [0u8; 16];
    f.read_exact(&mut hdr).unwrap();
    let count = u32::from_le_bytes(hdr[0..4].try_into().unwrap()) as usize;
    let n = u32::from_le_bytes(hdr[4..8].try_into().unwrap()) as usize;
    let h = u32::from_le_bytes(hdr[8..12].try_into().unwrap()) as usize;
    let w = u32::from_le_bytes(hdr[12..16].try_into().unwrap()) as usize;
    assert_eq!((h, w), (H, W), "mask dims must match H×W");
    let anchor_bytes = n * 2 * 4;
    let mask_bytes = h * w * 4;
    let take = count.min(max);
    let mut out = Vec::with_capacity(take);
    for _ in 0..take {
        let mut skip = vec![0u8; anchor_bytes];
        f.read_exact(&mut skip).unwrap();
        let mut mb = vec![0u8; mask_bytes];
        f.read_exact(&mut mb).unwrap();
        out.push(mb.chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect());
    }
    out
}

/// 1-channel H×W mask → 3-channel CHW input (grayscale replicated).
fn to_rgb(mask: &[f32]) -> Vec<f32> {
    let mut v = Vec::with_capacity(3 * mask.len());
    for _ in 0..3 {
        v.extend_from_slice(mask);
    }
    v
}

/// Encode a real image then decode via the conv adjoint → [3×H×W] pixels.
fn reconstruct(c: &VisualCortex, img: &[f32]) -> Vec<f32> {
    let (rh, rw, h1, w1, h2, w2, h4, w4) = c.stage_dims();
    let (mut r, _, _) = c.retina.forward(img, 1, H, W);
    leaky(&mut r);
    let (mut a, _, _) = c.v1.forward(&r, 1, rh, rw);
    leaky(&mut a);
    let (mut b, _, _) = c.v2.forward(&a, 1, h1, w1);
    leaky(&mut b);
    let (mut d, _, _) = c.v4.forward(&b, 1, h2, w2);
    leaky(&mut d);
    // decode (linear adjoint, mirroring dream_pixel — no reverse nonlinearity)
    let v2g = c.v4.transpose_forward(&d, 1, h4, w4, h2, w2);
    let v1g = c.v2.transpose_forward(&v2g, 1, h2, w2, h1, w1);
    let rg = c.v1.transpose_forward(&v1g, 1, h1, w1, rh, rw);
    c.retina.transpose_forward(&rg, 1, rh, rw, H, W)
}

/// Take channel 0 of a [3×H×W] buffer, min-max normalize to [0,1].
fn gray_norm(px: &[f32]) -> Vec<f32> {
    let ch = &px[0..H * W];
    let (mn, mx) = ch.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), &v| (a.min(v), b.max(v)));
    let span = (mx - mn).max(1e-6);
    ch.iter().map(|&v| (v - mn) / span).collect()
}

fn main() {
    let bin = "data/prep_train/train.bin";
    let masks = load_masks(bin, 300);
    assert!(masks.len() >= 20, "need training masks — run prep_data first");
    println!("loaded {} glyph masks from {bin}", masks.len());

    // Hebbian-train V2/V4 on the bank (V1 fixed) so features are real.
    let bank: Vec<Vec<f32>> = masks.iter().take(256).map(|m| to_rgb(m)).collect();
    let bank_refs: Vec<&[f32]> = bank.iter().map(|v| v.as_slice()).collect();
    let mut cortex = VisualCortex::preserve_spatial(H, W);
    let errs = cortex.train_hebbian(&bank_refs, 3, 0.01);
    println!("hebbian per-layer recon error (last epoch): {:?}", errs);

    // Reconstruct a handful of HELD-OUT glyphs (indices past the training bank).
    let show: Vec<usize> = (256..masks.len()).take(8).collect();
    let cols = 3; // [input | recon | gap]
    let rows = show.len();
    let cell = W + 2;
    let mw = cols * cell;
    let mh = rows * cell;
    let mut img = vec![32u8; mw * mh];
    let mut mean_input_edges = 0.0f64;
    let mut mean_recon_edges = 0.0f64;
    for (ri, &idx) in show.iter().enumerate() {
        let input = &masks[idx];
        let recon_px = reconstruct(&cortex, &to_rgb(input));
        let recon = gray_norm(&recon_px);
        // edge energy (|∇|) as a jaggedness proxy
        let edge = |m: &[f32]| -> f64 {
            let mut e = 0.0;
            for y in 0..H {
                for x in 0..W {
                    let c = m[y * W + x];
                    if x + 1 < W { e += (c - m[y * W + x + 1]).abs() as f64; }
                    if y + 1 < H { e += (c - m[(y + 1) * W + x]).abs() as f64; }
                }
            }
            e
        };
        mean_input_edges += edge(input);
        mean_recon_edges += edge(&recon);
        let oy = ri * cell + 1;
        for y in 0..H {
            for x in 0..W {
                img[(oy + y) * mw + 1 + x] = (input[y * W + x].clamp(0.0, 1.0) * 255.0) as u8;
                img[(oy + y) * mw + cell + 1 + x] = (recon[y * W + x].clamp(0.0, 1.0) * 255.0) as u8;
            }
        }
    }
    mean_input_edges /= show.len() as f64;
    mean_recon_edges /= show.len() as f64;

    let out = "/tmp/claude-1000/-steam-rotko-digitointi/4c4e2a37-f755-4137-aaa5-a0cd663700b7/scratchpad/retina_recon.pgm";
    let mut f = BufWriter::new(File::create(out).unwrap());
    write!(f, "P5\n{mw} {mh}\n255\n").unwrap();
    f.write_all(&img).unwrap();
    f.flush().unwrap();
    println!("wrote {out}  (left=input, right=reconstruction)");
    println!(
        "edge energy — input {mean_input_edges:.1}  recon {mean_recon_edges:.1}  (recon/input ratio {:.2}× = jaggedness)",
        mean_recon_edges / mean_input_edges.max(1e-9)
    );
}
