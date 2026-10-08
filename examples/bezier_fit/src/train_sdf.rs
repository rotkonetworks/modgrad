//! Geometric autoencoder: retina V4 → field decoder → **signed distance field**.
//!
//! The real target. Instead of occupancy, the decoder regresses a clipped SDF
//! (negative inside, positive outside, zero on the boundary). Thresholding at 0
//! recovers a clean shape; the field itself is the stitch-ready representation
//! (offset curves, satin widths, underlay spacing are all just thresholds/
//! gradients on an SDF).
//!
//! Trains the decoder and — with `TRAIN=all` — the encoder (V4) END-TO-END:
//! reconstruction loss → decoder → V4 tokens → `Conv2d::backward`. This is
//! "the dream trains the retina," fused. Frozen path (`TRAIN=head`, default)
//! caches tokens and is fast; end-to-end re-encodes per batch (bounded subset).
//!
//! Renders [input | predicted SDF (gray) | threshold@0]. Run:
//!   cargo run --release --example bezier_fit --bin train_sdf          # decoder only
//!   TRAIN=all cargo run --release --example bezier_fit --bin train_sdf # + fine-tune V4

#[path = "nn.rs"]
mod nn;

use modgrad_codec::mlp::MlpHead;
use modgrad_codec::retina::VisualCortex;
use modgrad_training::optim::OptimizerConfig;
use nn::{encode_v4_spatial, to_rgb, v4_grads_spatial, EncOpt, MlpOpt, TrainSel, H, W};
use std::fs::File;
use std::io::{BufWriter, Read, Write};

const GH: usize = 32;
const GW: usize = 32;
const SDF_R: f32 = 8.0; // clip radius (grid px) → target normalized to [-1,1]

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

/// Clipped signed distance field of a glyph at GH×GW, normalized to [-1,1]
/// (negative = inside). Brute-force nearest-opposite-class (32² is cheap).
fn sdf_target(mask: &[f32]) -> Vec<f32> {
    let (sy, sx) = (H / GH, W / GW);
    let mut inside = vec![false; GH * GW];
    for y in 0..GH {
        for x in 0..GW {
            let mut s = 0.0;
            for dy in 0..sy { for dx in 0..sx { s += mask[(y * sy + dy) * W + (x * sx + dx)]; } }
            inside[y * GW + x] = s / (sy * sx) as f32 > 0.5;
        }
    }
    let mut out = vec![0.0f32; GH * GW];
    for y in 0..GH {
        for x in 0..GW {
            let me = inside[y * GW + x];
            let mut best = f32::MAX;
            for yy in 0..GH {
                for xx in 0..GW {
                    if inside[yy * GW + xx] != me {
                        let d = (((y as i32 - yy as i32).pow(2) + (x as i32 - xx as i32).pow(2)) as f32).sqrt();
                        if d < best { best = d; }
                    }
                }
            }
            if best == f32::MAX { best = SDF_R; }
            let signed = if me { -best } else { best };
            out[y * GW + x] = (signed / SDF_R).clamp(-1.0, 1.0);
        }
    }
    out
}

fn field_of(d: &MlpHead, feats: &[f32], npix: usize) -> Vec<f32> {
    d.forward(feats, npix).0
}

fn eval_sdf(d: &MlpHead, feats: &[Vec<f32>], targs: &[Vec<f32>], npix: usize) -> f32 {
    let mut s = 0.0;
    let mut cnt = 0;
    for (f, t) in feats.iter().zip(targs) {
        let field = field_of(d, f, npix);
        for i in 0..npix {
            let e = field[i] - t[i];
            s += e * e;
            cnt += 1;
        }
    }
    s / cnt as f32
}

fn main() {
    let sel = TrainSel::default();
    let train = load_masks("data/prep_train/train.bin", if sel.encoder { 300 } else { 400 });
    let val = load_masks("data/prep_val/train.bin", 12);
    println!("train {} / val {} glyphs  sel={sel:?}", train.len(), val.len());
    let npix = GH * GW;

    let mut cortex = VisualCortex::preserve_spatial(H, W);
    let bank: Vec<Vec<f32>> = train.iter().take(256).map(|m| to_rgb(m)).collect();
    let refs: Vec<&[f32]> = bank.iter().map(|v| v.as_slice()).collect();
    cortex.train_hebbian(&refs, 3, 0.01);

    // SDF targets (shared)
    let tr_sdf: Vec<Vec<f32>> = train.iter().map(|m| sdf_target(m)).collect();
    let va_sdf: Vec<Vec<f32>> = val.iter().map(|m| sdf_target(m)).collect();

    // encode tokens (frozen path caches; end-to-end re-encodes each step)
    let mut ch = cortex.v4.out_channels;
    let va_feat: Vec<Vec<f32>> = val.iter().map(|m| { let (t, _, _) = encode_v4_spatial(&cortex, m); t }).collect();

    let mut dec = MlpHead::new(ch, 96, 1);
    let dec_init = dec.clone();
    let cfg_h = OptimizerConfig { lr: 3e-3, weight_decay: 1e-5, grad_clip: 1.0, ..Default::default() };
    let cfg_e = OptimizerConfig { lr: 5e-4, weight_decay: 1e-5, grad_clip: 1.0, ..Default::default() };
    let mut hopt = MlpOpt::new(&dec, cfg_h);
    let mut eopt = EncOpt::new(&cortex, cfg_e);

    let (epochs, ibatch) = if sel.encoder { (10usize, 6usize) } else { (40usize, 8usize) };
    let mut rng = 0x5DFu64;

    if !sel.encoder {
        // FROZEN encoder: cache tokens once, train decoder fast
        let tr_feat: Vec<Vec<f32>> = train.iter().map(|m| { let (t, _, _) = encode_v4_spatial(&cortex, m); ch = cortex.v4.out_channels; t }).collect();
        println!("sdf MSE @init {:.5}", eval_sdf(&dec, &va_feat, &va_sdf, npix));
        for epoch in 0..epochs {
            let steps = train.len() / ibatch;
            let mut ep = 0.0;
            for _ in 0..steps {
                let mut xs = Vec::with_capacity(ibatch * npix * ch);
                let mut ts = Vec::with_capacity(ibatch * npix);
                for _ in 0..ibatch {
                    rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let idx = (rng >> 33) as usize % train.len();
                    xs.extend_from_slice(&tr_feat[idx]);
                    ts.extend_from_slice(&tr_sdf[idx]);
                }
                let n = ibatch * npix;
                let (field, cache) = dec.forward(&xs, n);
                let mut d = vec![0.0f32; n];
                let mut loss = 0.0;
                for i in 0..n { let e = field[i] - ts[i]; loss += e * e; d[i] = 2.0 * e / n as f32; }
                let g = dec.backward(&d, &cache);
                hopt.apply(&mut dec, &g);
                ep += loss / n as f32;
            }
            if epoch % 8 == 0 || epoch == epochs - 1 {
                println!("epoch {epoch:3}  train {:.5}  val sdf {:.5}", ep / (train.len() / ibatch) as f32, eval_sdf(&dec, &va_feat, &va_sdf, npix));
            }
        }
    } else {
        // END-TO-END: re-encode per batch, train decoder + V4 jointly
        println!("[joint] SDF autoencoder, fine-tuning V4 end-to-end");
        let eval_live = |cortex: &VisualCortex, dec: &MlpHead| -> f32 {
            let mut s = 0.0; let mut cnt = 0;
            for i in 0..val.len() {
                let (t, _, _) = encode_v4_spatial(cortex, &val[i]);
                let field = field_of(dec, &t, npix);
                for k in 0..npix { let e = field[k] - va_sdf[i][k]; s += e * e; cnt += 1; }
            }
            s / cnt as f32
        };
        println!("[joint] val sdf {:.5} @init", eval_live(&cortex, &dec));
        for epoch in 0..epochs {
            let steps = train.len() / ibatch;
            let mut ep = 0.0;
            for _ in 0..steps {
                let mut idxs = Vec::with_capacity(ibatch);
                for _ in 0..ibatch {
                    rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    idxs.push((rng >> 33) as usize % train.len());
                }
                // encode batch keeping caches
                let mut xs = Vec::with_capacity(ibatch * npix * ch);
                let mut ts = Vec::with_capacity(ibatch * npix);
                let mut caches = Vec::with_capacity(ibatch);
                for &i in &idxs {
                    let (t, _, c) = encode_v4_spatial(&cortex, &train[i]);
                    xs.extend_from_slice(&t);
                    ts.extend_from_slice(&tr_sdf[i]);
                    caches.push(c);
                }
                let n = ibatch * npix;
                let (field, cache) = dec.forward(&xs, n);
                let mut d = vec![0.0f32; n];
                let mut loss = 0.0;
                for i in 0..n { let e = field[i] - ts[i]; loss += e * e; d[i] = 2.0 * e / n as f32; }
                let g = dec.backward(&d, &cache);
                // V4 grads: split decoder d_input per glyph → v4 backward
                let mut dw = vec![0.0f32; cortex.v4.weight.len()];
                let mut db = vec![0.0f32; cortex.v4.bias.len()];
                for (bi, c) in caches.iter().enumerate() {
                    let seg = &g.d_input[bi * npix * ch..(bi + 1) * npix * ch];
                    let (dwi, dbi) = v4_grads_spatial(&cortex, c, seg);
                    for k in 0..dw.len() { dw[k] += dwi[k] / ibatch as f32; }
                    for k in 0..db.len() { db[k] += dbi[k] / ibatch as f32; }
                }
                hopt.apply(&mut dec, &g);
                eopt.apply(&mut cortex, &dw, &db);
                ep += loss / n as f32;
            }
            if epoch % 3 == 0 || epoch == epochs - 1 {
                println!("[joint] epoch {epoch:2}  train {:.5}  val sdf {:.5}", ep / (train.len() / ibatch) as f32, eval_live(&cortex, &dec));
            }
        }
    }

    // final eval uses freshly-encoded val (works for both paths)
    let va_final: Vec<Vec<f32>> = val.iter().map(|m| { let (t, _, _) = encode_v4_spatial(&cortex, m); t }).collect();
    println!("final val sdf MSE {:.5}", eval_sdf(&dec, &va_final, &va_sdf, npix));
    let json = serde_json::to_string(&dec).unwrap();
    std::fs::write("data/sdf_decoder.json", &json).unwrap();
    println!("saved SDF decoder → data/sdf_decoder.json");

    // montage: input | predicted SDF (gray, [-1,1]→[0,255]) | threshold@0
    let rows = val.len();
    let cell = W + 2;
    let (mw, mh) = (3 * cell, rows * cell);
    let mut img = vec![24u8; mw * mh];
    let up = |g: &[f32], out: &mut [u8], ox: usize, oy: usize, mw: usize, map: &dyn Fn(f32) -> u8| {
        for y in 0..H { for x in 0..W {
            let v = g[(y * GH / H) * GW + (x * GW / W)];
            out[(oy + y) * mw + ox + x] = map(v);
        }}
    };
    let gray = |v: f32| -> u8 { (((v + 1.0) * 0.5).clamp(0.0, 1.0) * 255.0) as u8 };
    let thresh = |v: f32| -> u8 { if v < 0.0 { 255 } else { 20 } };
    let _ = dec_init;
    for r in 0..rows {
        let oy = r * cell + 1;
        for y in 0..H { for x in 0..W { img[(oy + y) * mw + 1 + x] = (val[r][y * W + x].clamp(0.0, 1.0) * 255.0) as u8; } }
        let field = field_of(&dec, &va_final[r], npix);
        up(&field, &mut img, cell + 1, oy, mw, &gray);
        up(&field, &mut img, 2 * cell + 1, oy, mw, &thresh);
    }
    let path = "/tmp/claude-1000/-steam-rotko-digitointi/4c4e2a37-f755-4137-aaa5-a0cd663700b7/scratchpad/sdf_field.pgm";
    let mut f = BufWriter::new(File::create(path).unwrap());
    write!(f, "P5\n{mw} {mh}\n255\n").unwrap();
    f.write_all(&img).unwrap();
    f.flush().unwrap();
    println!("wrote {path}  (input | SDF field | threshold@0)");
}
