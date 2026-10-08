//! DLSS-style super-resolution retina: LOW-res input → HIGH-res SDF.
//!
//! The "perfected retina" trained as a super-resolver. A cheap low-res (64²)
//! mask patch goes through the FROZEN retina to a coarse V4 feature grid (32²).
//! An IMPLICIT FIELD DECODER then hallucinates the boundary at HIGH res (128²):
//! for any continuous query point it bilinearly samples the coarse features,
//! concatenates a positional encoding, and an `MlpHead` regresses the signed
//! distance there. Querying denser than the feature grid = learned upscaling —
//! the DLSS trick, minus the temporal (CTM tick) accumulation which slots in
//! next.
//!
//! Trained on real-image layer crops (`embroidery-raster` `sdf_pairs` → the
//! varsity M's colour layers), NOT synthetic glyphs. Retina frozen, decoder
//! only — the honest first rung before end-to-end / CTM.
//!
//! Renders a pretrain→posttrain series: [input | pred@init | pred@trained |
//! target | threshold@trained]. Run:
//!   cargo run --release --example bezier_fit --bin train_supersdf -- <pairs.bin>

#[path = "nn.rs"]
mod nn;

use modgrad_codec::mlp::MlpHead;
use modgrad_codec::retina::{init_retinal_ganglion_filters, Conv2d, VisualCortex};
use modgrad_ctm::train::CtmAdamW;
use modgrad_ctm::{backward_from_activated, Ctm, CtmCache, CtmWeights};
use modgrad_traits::{Brain, TokenInput};
use modgrad_training::optim::OptimizerConfig;
use nn::{to_rgb, MlpOpt};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};

const LOW: usize = 64;
const HIGH: usize = 128;
const POS: usize = 18; // positional-encoding dims (see pos_enc)
const SAMPLES: usize = 1024; // random query points per training step
// Boundary-weighted loss: pixels near the zero-crossing (|sdf|→0) are weighted
// up so thin strokes (few pixels) aren't rounded away by an MSE dominated by
// the large smooth fills. w = 1 + BW_K · exp(−(sdf/BW_S)²).
const BW_K: f32 = 8.0;
const BW_S: f32 = 0.15;

/// Load pairs.bin: [u32 n][u32 low][u32 high] then per pair low² input, high² target.
fn load_pairs(path: &str) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let mut r = BufReader::new(File::open(path).unwrap());
    let mut hdr = [0u8; 12];
    r.read_exact(&mut hdr).unwrap();
    let n = u32::from_le_bytes(hdr[0..4].try_into().unwrap()) as usize;
    let low = u32::from_le_bytes(hdr[4..8].try_into().unwrap()) as usize;
    let high = u32::from_le_bytes(hdr[8..12].try_into().unwrap()) as usize;
    assert_eq!(low, LOW);
    assert_eq!(high, HIGH);
    let (il, tl) = (low * low, high * high);
    let (mut ins, mut tgs) = (Vec::with_capacity(n), Vec::with_capacity(n));
    let mut buf = vec![0u8; (il + tl) * 4];
    for _ in 0..n {
        r.read_exact(&mut buf).unwrap();
        let f: Vec<f32> = buf.chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        ins.push(f[..il].to_vec());
        tgs.push(f[il..].to_vec());
    }
    (ins, tgs)
}

/// Fourier positional encoding of a normalized (nx,ny) ∈ [0,1]² query.
fn pos_enc(nx: f32, ny: f32) -> [f32; POS] {
    use std::f32::consts::PI;
    [
        nx, ny,
        (PI * nx).sin(), (PI * nx).cos(),
        (PI * ny).sin(), (PI * ny).cos(),
        (2.0 * PI * nx).sin(), (2.0 * PI * nx).cos(),
        (2.0 * PI * ny).sin(), (2.0 * PI * ny).cos(),
        (4.0 * PI * nx).sin(), (4.0 * PI * nx).cos(),
        (4.0 * PI * ny).sin(), (4.0 * PI * ny).cos(),
        (8.0 * PI * nx).sin(), (8.0 * PI * nx).cos(),
        (8.0 * PI * ny).sin(), (8.0 * PI * ny).cos(),
    ]
}

/// Coarse V4 feature grid for one 64² mask: tokens `[gh*gw × ch]` + dims.
struct Grid { tok: Vec<f32>, gw: usize, gh: usize, ch: usize }

fn encode(cortex: &VisualCortex, mask: &[f32]) -> Grid {
    let (tok, n_tok, ch) = cortex.spatial_tokens(&to_rgb(mask));
    let (_, _, _, _, _, _, gh, gw) = cortex.stage_dims();
    assert_eq!(n_tok, gh * gw);
    Grid { tok, gw, gh, ch }
}

/// Bilinearly sample the coarse feature grid at (nx,ny) ∈ [0,1]² → [ch].
fn sample(g: &Grid, nx: f32, ny: f32, out: &mut [f32]) {
    let fx = nx * (g.gw - 1) as f32;
    let fy = ny * (g.gh - 1) as f32;
    let x0 = fx.floor() as usize;
    let y0 = fy.floor() as usize;
    let x1 = (x0 + 1).min(g.gw - 1);
    let y1 = (y0 + 1).min(g.gh - 1);
    let (tx, ty) = (fx - x0 as f32, fy - y0 as f32);
    let ch = g.ch;
    let idx = |x: usize, y: usize| (y * g.gw + x) * ch;
    let (a, b, c, d) = (idx(x0, y0), idx(x1, y0), idx(x0, y1), idx(x1, y1));
    for k in 0..ch {
        let top = g.tok[a + k] * (1.0 - tx) + g.tok[b + k] * tx;
        let bot = g.tok[c + k] * (1.0 - tx) + g.tok[d + k] * tx;
        out[k] = top * (1.0 - ty) + bot * ty;
    }
}

/// Build the decoder input row for a query point:
/// `[local feat (ch) ⊕ gestalt (gdim, CTM only) ⊕ pos_enc (POS)]`.
fn feat_row(g: &Grid, gest: &[f32], nx: f32, ny: f32, buf: &mut Vec<f32>) {
    buf.clear();
    buf.resize(g.ch, 0.0);
    sample(g, nx, ny, buf);
    buf.extend_from_slice(gest);
    buf.extend_from_slice(&pos_enc(nx, ny));
}

/// Pool the coarse V4 grid to one obs vector [ch] (the CTM's observation).
fn pool_obs(g: &Grid) -> Vec<f32> {
    let np = g.gw * g.gh;
    let mut obs = vec![0.0f32; g.ch];
    for t in 0..np {
        for c in 0..g.ch {
            obs[c] += g.tok[t * g.ch + c];
        }
    }
    for c in 0..g.ch {
        obs[c] /= np as f32;
    }
    obs
}

/// Run the CTM over the pooled gestalt: obs → K ticks → refined gestalt
/// (final `activated`, [d_model]) + the cache for `backward_from_activated`.
fn ctm_gestalt(w: &CtmWeights, g: &Grid) -> (Vec<f32>, CtmCache) {
    let obs = pool_obs(g);
    let input = TokenInput { tokens: obs, n_tokens: 1, token_dim: g.ch };
    let (_out, state, cache) = Ctm::forward_cached(w, Ctm::init_state(w), &input);
    (state.activated, cache)
}

/// Predict the full HIGH² field (for eval / rendering).
fn render_field(dec: &MlpHead, g: &Grid, gest: &[f32]) -> Vec<f32> {
    let indim = g.ch + gest.len() + POS;
    let mut x = vec![0.0f32; HIGH * HIGH * indim];
    let mut row = Vec::with_capacity(indim);
    for ty in 0..HIGH {
        for tx in 0..HIGH {
            let nx = (tx as f32 + 0.5) / HIGH as f32;
            let ny = (ty as f32 + 0.5) / HIGH as f32;
            feat_row(g, gest, nx, ny, &mut row);
            let base = (ty * HIGH + tx) * indim;
            x[base..base + indim].copy_from_slice(&row);
        }
    }
    let (field, _) = dec.forward(&x, HIGH * HIGH);
    field
}

fn field_mse(dec: &MlpHead, grids: &[Grid], gests: &[Vec<f32>], targets: &[Vec<f32>]) -> f32 {
    let mut s = 0.0;
    let mut cnt = 0usize;
    for ((g, gest), t) in grids.iter().zip(gests).zip(targets) {
        let f = render_field(dec, g, gest);
        for i in 0..HIGH * HIGH {
            let e = f[i] - t[i];
            s += e * e;
            cnt += 1;
        }
    }
    s / cnt as f32
}

fn main() {
    let path = std::env::args().nth(1).unwrap_or_else(|| {
        "/tmp/claude-1000/-steam-rotko-digitointi/4c4e2a37-f755-4137-aaa5-a0cd663700b7/scratchpad/mdataset/pairs.bin".into()
    });
    let (inputs, targets) = load_pairs(&path);
    let n = inputs.len();
    // Shuffle-free split: every 12th sample → val (spread across all layers).
    let mut tr_i = Vec::new();
    let mut va_i = Vec::new();
    for i in 0..n {
        if i % 12 == 0 { va_i.push(i) } else { tr_i.push(i) }
    }
    tr_i.truncate(1536); // cap for CPU + RAM budget (64² grid ≈ 2 MB each)
    println!("dataset {n} pairs → {} train / {} val", tr_i.len(), va_i.len());

    // Frozen retina (deterministic). Raise the FEATURE GRID: default retina is
    // stride-2 (64²→32² features = 4×4 output px/cell, which smooths 1px lines
    // into a single cell). Swap in a STRIDE-1 retina so 64²→64² features (2×2
    // px/cell) — the direct fix for thin lines going missing. V1/V2/V4 already
    // stride-1 in preserve_spatial, so the whole stack now stays at 64².
    let mut cortex = VisualCortex::preserve_spatial(LOW, LOW);
    let mut retina = Conv2d::new(3, 12, 3, 1, 1);
    init_retinal_ganglion_filters(&mut retina);
    cortex.retina = retina;
    let bank: Vec<Vec<f32>> = tr_i.iter().take(256).map(|&i| to_rgb(&inputs[i])).collect();
    let refs: Vec<&[f32]> = bank.iter().map(|v| v.as_slice()).collect();
    cortex.train_hebbian(&refs, 3, 0.01);

    let t0 = std::time::Instant::now();
    let tr_g: Vec<Grid> = tr_i.iter().map(|&i| encode(&cortex, &inputs[i])).collect();
    let va_g: Vec<Grid> = va_i.iter().map(|&i| encode(&cortex, &inputs[i])).collect();
    let tr_t: Vec<Vec<f32>> = tr_i.iter().map(|&i| targets[i].clone()).collect();
    let va_t: Vec<Vec<f32>> = va_i.iter().map(|&i| targets[i].clone()).collect();
    let ch = tr_g[0].ch;
    println!("encoded {} grids (V4 {}×{}×{ch}) in {:.1}s", tr_g.len(), tr_g[0].gh, tr_g[0].gw, t0.elapsed().as_secs_f32());

    // CTM=1 → insert the V4-CTM as a tick-refined GESTALT that conditions every
    // query (DLSS temporal accumulation). Trained end-to-end with the decoder.
    let use_ctm = std::env::var("CTM").is_ok();
    let mut ctm_w = cortex.v4_ctm.weights.clone();
    let mut ctm_opt = CtmAdamW::zeros(&ctm_w);
    let gdim = if use_ctm { ch } else { 0 };
    println!("CTM gestalt: {}", if use_ctm { format!("ON (d_model={ch}, {} ticks in loop)", ctm_w.config.iterations) } else { "off (baseline)".into() });

    // Recompute all gestalts against the current CTM weights (for eval/render).
    let eval_gests = |w: &CtmWeights, grids: &[Grid]| -> Vec<Vec<f32>> {
        grids.iter().map(|g| if use_ctm { ctm_gestalt(w, g).0 } else { Vec::new() }).collect()
    };

    let indim = ch + gdim + POS;
    let mut dec = MlpHead::new(indim, 256, 1);
    let dec_init = dec.clone();
    let cfg = OptimizerConfig { lr: 3e-3, weight_decay: 1e-5, grad_clip: 1.0, ..Default::default() };
    let base_lr = cfg.lr;
    let mut opt = MlpOpt::new(&dec, cfg);

    println!("val SDF MSE @init  {:.5}", field_mse(&dec, &va_g, &eval_gests(&ctm_w, &va_g), &va_t));

    let (epochs, steps) = (24usize, tr_g.len());
    let mut rng = 0x51F5_1F5Du64;
    let mut row = Vec::with_capacity(indim);
    for epoch in 0..epochs {
        // Step decay: drop LR 10× for the final third — kills the end-of-run
        // val bounce a constant 3e-3 was causing.
        let lr = if epoch >= epochs * 2 / 3 { base_lr * 0.1 } else { base_lr };
        opt.set_lr(lr);
        let mut ep = 0.0;
        for _ in 0..steps {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let gi = (rng >> 33) as usize % tr_g.len();
            let g = &tr_g[gi];
            let t = &tr_t[gi];
            // CTM forward: pooled obs → K ticks → gestalt + BPTT cache.
            let (gest, ctm_cache) = if use_ctm {
                let (ge, ca) = ctm_gestalt(&ctm_w, g);
                (ge, Some(ca))
            } else {
                (Vec::new(), None)
            };
            // Stochastic query points (implicit-field training).
            let mut x = vec![0.0f32; SAMPLES * indim];
            let mut ys = vec![0.0f32; SAMPLES];
            for s in 0..SAMPLES {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let px = (rng >> 33) as usize % HIGH;
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let py = (rng >> 33) as usize % HIGH;
                let nx = (px as f32 + 0.5) / HIGH as f32;
                let ny = (py as f32 + 0.5) / HIGH as f32;
                feat_row(g, &gest, nx, ny, &mut row);
                x[s * indim..(s + 1) * indim].copy_from_slice(&row);
                ys[s] = t[py * HIGH + px];
            }
            let (pred, cache) = dec.forward(&x, SAMPLES);
            let mut d_pred = vec![0.0f32; SAMPLES];
            let mut loss = 0.0;
            // Boundary-weighted MSE: emphasise near-zero-crossing pixels so thin
            // strokes aren't averaged away. Normalise by total weight.
            let mut wsum = 0.0f32;
            let w: Vec<f32> = ys.iter().map(|&t| {
                let wi = 1.0 + BW_K * (-(t / BW_S).powi(2)).exp();
                wsum += wi;
                wi
            }).collect();
            for s in 0..SAMPLES {
                let e = pred[s] - ys[s];
                loss += w[s] * e * e;
                d_pred[s] = 2.0 * w[s] * e / wsum;
            }
            loss /= wsum;
            let grads = dec.backward(&d_pred, &cache);
            // CTM backward: the gestalt is broadcast to every query, so its
            // gradient is the SUM of the gestalt-slice of d_input over queries.
            // Seed it onto the final activated state → full tick BPTT.
            if use_ctm {
                let mut d_gest = vec![0.0f32; gdim];
                for s in 0..SAMPLES {
                    let base = s * indim + ch;
                    for j in 0..gdim {
                        d_gest[j] += grads.d_input[base + j];
                    }
                }
                let mut res = backward_from_activated(&ctm_w, ctm_cache.as_ref().unwrap(), &d_gest);
                ctm_opt.step(&mut ctm_w, &mut res.grads, lr);
            }
            opt.apply(&mut dec, &grads);
            // `loss` is already the weighted per-sample mean (÷wsum above) —
            // the old extra ÷SAMPLES under-reported train ~1000× ("0.00000")
            // and made a capacity plateau look like memorization.
            ep += loss;
        }
        if epoch % 4 == 0 || epoch == epochs - 1 {
            let vg = eval_gests(&ctm_w, &va_g);
            // Unweighted field MSE on a fixed train subset — the SAME quantity
            // as val, so the train/val gap is finally an honest read.
            let tsub = &tr_g[..24.min(tr_g.len())];
            let tg = eval_gests(&ctm_w, tsub);
            println!(
                "epoch {epoch:2}  lr {lr:.0e}  train(bw) {:.5}  train SDF {:.5}  val SDF {:.5}",
                ep / steps as f32,
                field_mse(&dec, tsub, &tg, &tr_t[..tsub.len()]),
                field_mse(&dec, &va_g, &vg, &va_t)
            );
        }
    }
    let va_gest = eval_gests(&ctm_w, &va_g);
    let vfin = field_mse(&dec, &va_g, &va_gest, &va_t);
    println!("val SDF MSE @trained {:.5}", vfin);

    let json = serde_json::to_string(&dec).unwrap();
    std::fs::write("data/supersdf_decoder.json", &json).unwrap();
    println!("saved super-res decoder → data/supersdf_decoder.json ({} KB)", json.len() / 1024);

    // Full inference bundle for the wasm client (modgrad-wasm supersdf API):
    // the Hebbian-warmed cortex + decoder + geometry in one fetchable JSON.
    let bundle = serde_json::json!({
        "low": LOW, "high": HIGH, "pos": POS,
        "cortex": &cortex, "decoder": &dec,
    });
    let bjson = serde_json::to_string(&bundle).unwrap();
    std::fs::write("data/supersdf_bundle.json", &bjson).unwrap();
    println!("saved wasm bundle → data/supersdf_bundle.json ({} KB)", bjson.len() / 1024);

    // pretrain→posttrain series: [input↑ | pred@init | pred@trained | target | thresh@trained]
    let rows = va_g.len().min(8);
    let cols = 5;
    let cell = HIGH + 2;
    let (mw, mh) = (cols * cell, rows * cell);
    let mut img = vec![24u8; mw * mh];
    let blit = |img: &mut [u8], ox: usize, oy: usize, f: &dyn Fn(usize, usize) -> u8| {
        for y in 0..HIGH { for x in 0..HIGH { img[(oy + y) * mw + ox + x] = f(x, y); } }
    };
    for r in 0..rows {
        let oy = r * cell + 1;
        let g = &va_g[r];
        let t = &va_t[r];
        let inp = &inputs[va_i[r]];
        let f0 = render_field(&dec_init, g, &va_gest[r]);
        let f1 = render_field(&dec, g, &va_gest[r]);
        blit(&mut img, 1, oy, &|x, y| {
            let v = inp[(y * LOW / HIGH) * LOW + (x * LOW / HIGH)];
            (v.clamp(0.0, 1.0) * 255.0) as u8
        });
        let sdf_gray = |v: f32| (((v + 1.0) * 0.5).clamp(0.0, 1.0) * 255.0) as u8;
        blit(&mut img, cell + 1, oy, &|x, y| sdf_gray(f0[y * HIGH + x]));
        blit(&mut img, 2 * cell + 1, oy, &|x, y| sdf_gray(f1[y * HIGH + x]));
        blit(&mut img, 3 * cell + 1, oy, &|x, y| sdf_gray(t[y * HIGH + x]));
        blit(&mut img, 4 * cell + 1, oy, &|x, y| if f1[y * HIGH + x] < 0.0 { 255 } else { 0 });
    }
    let out = "/tmp/claude-1000/-steam-rotko-digitointi/4c4e2a37-f755-4137-aaa5-a0cd663700b7/scratchpad/supersdf_series.pgm";
    let mut f = BufWriter::new(File::create(out).unwrap());
    write!(f, "P5\n{mw} {mh}\n255\n").unwrap();
    f.write_all(&img).unwrap();
    f.flush().unwrap();
    println!("wrote {out}  (input | pred@init | pred@trained | target | thresh)");
}
