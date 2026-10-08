//! Browser API for the super-resolution SDF retina (train_supersdf's model).
//!
//! Loads the training bin's inference bundle — `{low, high, pos, cortex,
//! decoder}` — and evaluates the implicit field: a `low²` grayscale mask goes
//! through the frozen Hebbian-warmed `VisualCortex` to a spatial V4 feature
//! grid, then the `MlpHead` decoder regresses the signed distance at every
//! `high²` query point (bilinear feature sample ⊕ Fourier positional
//! encoding). Same math as `train_supersdf::render_field`, wasm-facing.
//!
//! With the `parallel` feature the field render fans out over the rayon pool
//! (wasm-bindgen-rayon Web Workers in the browser, plain rayon natively).

use std::cell::RefCell;

use modgrad_codec::mlp::MlpHead;
use modgrad_codec::retina::VisualCortex;
use serde::Deserialize;

#[derive(Deserialize)]
pub struct SuperSdfBundle {
    pub low: usize,
    pub high: usize,
    pub pos: usize,
    pub cortex: VisualCortex,
    pub decoder: MlpHead,
}

thread_local! {
    static SUPERSDF: RefCell<Option<SuperSdfBundle>> = const { RefCell::new(None) };
}

pub fn load_supersdf_inner(json: &str) -> Result<(usize, usize), String> {
    let b: SuperSdfBundle =
        serde_json::from_str(json).map_err(|e| format!("load_supersdf: {e}"))?;
    if b.pos != 18 {
        return Err(format!("load_supersdf: pos={} unsupported (expect 18)", b.pos));
    }
    let dims = (b.low, b.high);
    SUPERSDF.with(|s| *s.borrow_mut() = Some(b));
    Ok(dims)
}

/// Fourier positional encoding of a normalized (nx,ny) ∈ [0,1]² query point.
/// Mirrors train_supersdf::pos_enc (POS = 18).
fn pos_enc(nx: f32, ny: f32) -> [f32; 18] {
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

struct Grid {
    tok: Vec<f32>,
    gw: usize,
    gh: usize,
    ch: usize,
}

/// Bilinearly sample the coarse feature grid at (nx,ny) ∈ [0,1]² → out[ch].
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

fn render_rows(
    dec: &MlpHead,
    g: &Grid,
    high: usize,
    y0: usize,
    y1: usize,
    pos: usize,
) -> Vec<f32> {
    let indim = g.ch + pos;
    let rows = y1 - y0;
    let mut x = vec![0.0f32; rows * high * indim];
    for (r, ty) in (y0..y1).enumerate() {
        for tx in 0..high {
            let nx = (tx as f32 + 0.5) / high as f32;
            let ny = (ty as f32 + 0.5) / high as f32;
            let base = (r * high + tx) * indim;
            sample(g, nx, ny, &mut x[base..base + g.ch]);
            x[base + g.ch..base + indim].copy_from_slice(&pos_enc(nx, ny));
        }
    }
    let (field, _) = dec.forward(&x, rows * high);
    field
}

/// `low²` grayscale mask (0..1, ink=1) → `high²` SDF field (negative = inside).
pub fn supersdf_field_inner(mask: &[f32]) -> Result<Vec<f32>, String> {
    SUPERSDF.with(|s| {
        let s = s.borrow();
        let b = s.as_ref().ok_or("supersdf_field: model not loaded")?;
        if mask.len() != b.low * b.low {
            return Err(format!(
                "supersdf_field: mask len {} ≠ {}²",
                mask.len(),
                b.low
            ));
        }
        // mask → RGB (the cortex expects 3 channels)
        let mut rgb = Vec::with_capacity(3 * mask.len());
        for _ in 0..3 {
            rgb.extend_from_slice(mask);
        }
        let (tok, n_tok, ch) = b.cortex.spatial_tokens(&rgb);
        let (_, _, _, _, _, _, gh, gw) = b.cortex.stage_dims();
        if n_tok != gh * gw {
            return Err(format!("supersdf_field: token grid {n_tok} ≠ {gh}×{gw}"));
        }
        let g = Grid { tok, gw, gh, ch };
        let high = b.high;

        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            const BAND: usize = 8; // rows per task
            let bands: Vec<(usize, usize)> = (0..high)
                .step_by(BAND)
                .map(|y| (y, (y + BAND).min(high)))
                .collect();
            let parts: Vec<Vec<f32>> = bands
                .par_iter()
                .map(|&(y0, y1)| render_rows(&b.decoder, &g, high, y0, y1, b.pos))
                .collect();
            Ok(parts.concat())
        }
        #[cfg(not(feature = "parallel"))]
        {
            Ok(render_rows(&b.decoder, &g, high, 0, high, b.pos))
        }
    })
}
