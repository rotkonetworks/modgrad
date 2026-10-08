//! Multi-source super-resolution pairs: StarVector parquets → (64² mask, 128² SDF).
//!
//! v2 — the "better training data" run. Reads any number of StarVector-format
//! parquets (`Svg` column: svg-fonts, svg-icons, …), and per SHAPE emits
//! exactly ONE pair (so the trainer's every-12th val split is a clean
//! shape-level holdout, no crop/whole leakage), alternating two regimes:
//!   even shapes: WHOLE silhouette at 256² (the demo's thumbnail regime)
//!   odd shapes:  boundary-centred 256² CROP of a 512² raster (the tiled
//!                full-resolution regime — sub-pixel boundary refinement)
//! Rasterized with EVEN-ODD subpath parity (counters stay open), then
//!   INPUT  = average-pool → 64², then a deterministic DEGRADATION
//!            (i%6: clean / gauss noise / box blur / down-up AA / salt&pepper
//!             / blur+noise) — inputs get dirty, targets stay exact
//!   TARGET = exact signed EDT, pooled → 128², /24 px clip → [-1,1]
//! Same pairs.bin format as before; train_supersdf consumes it unchanged.
//!
//! Run: cargo run --release -p bezier_fit --bin prep_supersdf -- <out_dir> \
//!        --limit-per 4000 data/data/train-00000-of-00009.parquet \
//!        data/icons-train.parquet

#[path = "prep.rs"]
mod prep;
#[path = "synth.rs"]
mod synth;

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use parquet::file::reader::{FileReader, SerializedFileReader};
use parquet::record::RowAccessor;

const RASTER: usize = 256;
const LOW: usize = 64;
const HIGH: usize = 128;
const CLIP: f32 = 24.0; // px at RASTER scale, matches sdf_pairs

// ── exact signed EDT (Felzenszwalb), same as embroidery-raster sdf_pairs ──
fn edt1d(f: &[f32]) -> Vec<f32> {
    let n = f.len();
    let inf = f32::INFINITY;
    let mut d = vec![0.0f32; n];
    let mut v = vec![0isize; n];
    let mut z = vec![0.0f32; n + 1];
    let mut k: isize = 0;
    z[0] = -inf;
    z[1] = inf;
    for q in 1..n {
        let qf = q as f32;
        loop {
            let vk = v[k as usize] as f32;
            let s = ((f[q] + qf * qf) - (f[v[k as usize] as usize] + vk * vk)) / (2.0 * qf - 2.0 * vk);
            if s <= z[k as usize] {
                k -= 1;
            } else {
                k += 1;
                v[k as usize] = q as isize;
                z[k as usize] = s;
                z[k as usize + 1] = inf;
                break;
            }
        }
    }
    k = 0;
    for q in 0..n {
        let qf = q as f32;
        while z[k as usize + 1] < qf {
            k += 1;
        }
        let vk = v[k as usize];
        let dq = qf - vk as f32;
        d[q] = dq * dq + f[vk as usize];
    }
    d
}

fn edt2d(seed: &[bool], w: usize, h: usize) -> Vec<f32> {
    let big = 1e12f32;
    let mut g: Vec<f32> = seed.iter().map(|&s| if s { 0.0 } else { big }).collect();
    let mut col = vec![0.0f32; h];
    for x in 0..w {
        for y in 0..h {
            col[y] = g[y * w + x];
        }
        let d = edt1d(&col);
        for y in 0..h {
            g[y * w + x] = d[y];
        }
    }
    let mut row = vec![0.0f32; w];
    for y in 0..h {
        row.copy_from_slice(&g[y * w..y * w + w]);
        let d = edt1d(&row);
        g[y * w..y * w + w].copy_from_slice(&d);
    }
    g
}

fn signed_sdf(mask: &[bool], w: usize, h: usize) -> Vec<f32> {
    let d_out = edt2d(mask, w, h);
    let comp: Vec<bool> = mask.iter().map(|&m| !m).collect();
    let d_in = edt2d(&comp, w, h);
    (0..w * h).map(|i| d_out[i].sqrt() - d_in[i].sqrt()).collect()
}

/// Even-odd rasterization at `side`²: parity of per-subpath hard coverage.
fn rasterize_evenodd(subpaths: &[Vec<(f64, f64)>], side: usize) -> Vec<bool> {
    let mut parity = vec![0u8; side * side];
    for sp in subpaths {
        if sp.len() < 3 {
            continue;
        }
        let poly: Vec<(f32, f32)> = sp.iter().map(|&(x, y)| (x as f32, y as f32)).collect();
        let cov = synth::rasterize_fill(&poly, side, side);
        for (p, &c) in parity.iter_mut().zip(&cov) {
            if c >= 0.5 {
                *p ^= 1;
            }
        }
    }
    parity.into_iter().map(|p| p == 1).collect()
}

// ── deterministic degradations (input side only; targets stay exact) ──
fn lcg(state: &mut u64) -> f32 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*state >> 33) as f32) / (1u64 << 31) as f32
}

fn box_blur3(x: &[f32], side: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; side * side];
    for y in 0..side {
        for xx in 0..side {
            let mut s = 0.0;
            let mut c = 0;
            for dy in -1i32..=1 {
                for dx in -1i32..=1 {
                    let ny = y as i32 + dy;
                    let nx = xx as i32 + dx;
                    if ny >= 0 && ny < side as i32 && nx >= 0 && nx < side as i32 {
                        s += x[ny as usize * side + nx as usize];
                        c += 1;
                    }
                }
            }
            out[y * side + xx] = s / c as f32;
        }
    }
    out
}

/// Variant i%6: 0 clean · 1 gaussian-ish noise · 2 blur · 3 down-up AA mush ·
/// 4 salt&pepper · 5 blur+noise. Mirrors what scans/JPEG/low-res uploads do.
fn degrade(input: &mut Vec<f32>, side: usize, variant: usize, rng: &mut u64) {
    match variant {
        1 | 5 => {
            if variant == 5 {
                *input = box_blur3(input, side);
            }
            let sigma = 0.06 + 0.08 * lcg(rng);
            for v in input.iter_mut() {
                // cheap normal-ish: sum of two uniforms, centered
                let n = (lcg(rng) + lcg(rng) - 1.0) * sigma * 2.0;
                *v = (*v + n).clamp(0.0, 1.0);
            }
        }
        2 => *input = box_blur3(input, side),
        3 => {
            // downsample 2× then nearest-upsample: kills sub-pixel detail
            let half = side / 2;
            let mut small = vec![0.0f32; half * half];
            for y in 0..half {
                for x in 0..half {
                    small[y * half + x] = (input[(2 * y) * side + 2 * x]
                        + input[(2 * y) * side + 2 * x + 1]
                        + input[(2 * y + 1) * side + 2 * x]
                        + input[(2 * y + 1) * side + 2 * x + 1])
                        / 4.0;
                }
            }
            for y in 0..side {
                for x in 0..side {
                    input[y * side + x] = small[(y / 2) * half + x / 2];
                }
            }
        }
        4 => {
            let frac = 0.005 + 0.015 * lcg(rng);
            let flips = ((side * side) as f32 * frac) as usize;
            for _ in 0..flips {
                let i = (lcg(rng) * (side * side) as f32) as usize % (side * side);
                input[i] = if lcg(rng) < 0.5 { 0.0 } else { 1.0 };
            }
        }
        _ => {}
    }
}

fn pool(src: &[f32], sw: usize, dst_side: usize) -> Vec<f32> {
    let k = sw / dst_side;
    let mut out = vec![0.0f32; dst_side * dst_side];
    for y in 0..dst_side {
        for x in 0..dst_side {
            let mut s = 0.0;
            for dy in 0..k {
                for dx in 0..k {
                    s += src[(y * k + dy) * sw + x * k + dx];
                }
            }
            out[y * dst_side + x] = s / (k * k) as f32;
        }
    }
    out
}

/// One (input, target) pair from a shape. Regime: whole silhouette at 256² or
/// a boundary-centred 256² crop of a 512² raster (the tiled full-res regime).
fn make_pair(
    subpaths: &[Vec<(f64, f64)>],
    crop_regime: bool,
    rng: &mut u64,
) -> Option<(Vec<f32>, Vec<f32>)> {
    if !crop_regime {
        let mask = rasterize_evenodd(subpaths, RASTER);
        let ink = mask.iter().filter(|&&m| m).count();
        if ink < RASTER * RASTER / 100 || ink > RASTER * RASTER * 9 / 10 {
            return None;
        }
        let maskf: Vec<f32> = mask.iter().map(|&m| if m { 1.0 } else { 0.0 }).collect();
        let input = pool(&maskf, RASTER, LOW);
        let sdf = signed_sdf(&mask, RASTER, RASTER);
        let target =
            pool(&sdf, RASTER, HIGH).into_iter().map(|v| (v / CLIP).clamp(-1.0, 1.0)).collect();
        return Some((input, target));
    }
    // crop regime: shape rendered 2× larger, window on a boundary point
    const BIG: usize = 512;
    let mask = rasterize_evenodd(subpaths, BIG);
    let ink = mask.iter().filter(|&&m| m).count();
    if ink < BIG * BIG / 100 || ink > BIG * BIG * 9 / 10 {
        return None;
    }
    let mut boundary: Vec<usize> = Vec::new();
    for y in 1..BIG - 1 {
        for x in 1..BIG - 1 {
            let c = mask[y * BIG + x];
            if c != mask[y * BIG + x - 1]
                || c != mask[y * BIG + x + 1]
                || c != mask[(y - 1) * BIG + x]
                || c != mask[(y + 1) * BIG + x]
            {
                boundary.push(y * BIG + x);
            }
        }
    }
    if boundary.is_empty() {
        return None;
    }
    let b = boundary[(lcg(rng) * boundary.len() as f32) as usize % boundary.len()];
    let (bx, by) = (b % BIG, b / BIG);
    let half = RASTER / 2;
    let x0 = bx.clamp(half, BIG - half) - half;
    let y0 = by.clamp(half, BIG - half) - half;
    let sdf = signed_sdf(&mask, BIG, BIG);
    let mut cmask = vec![0.0f32; RASTER * RASTER];
    let mut csdf = vec![0.0f32; RASTER * RASTER];
    for y in 0..RASTER {
        for x in 0..RASTER {
            let gi = (y0 + y) * BIG + x0 + x;
            cmask[y * RASTER + x] = if mask[gi] { 1.0 } else { 0.0 };
            csdf[y * RASTER + x] = sdf[gi];
        }
    }
    let input = pool(&cmask, RASTER, LOW);
    let target =
        pool(&csdf, RASTER, HIGH).into_iter().map(|v| (v / CLIP).clamp(-1.0, 1.0)).collect();
    Some((input, target))
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let usage = "usage: prep_supersdf <out_dir> [--limit-per N] <src.parquet>...";
    let out = args.first().expect(usage).clone();
    let limit_per: usize = args
        .iter()
        .position(|a| a == "--limit-per")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(4000);
    let sources: Vec<&String> = {
        let mut skip_next = false;
        args.iter()
            .skip(1)
            .filter(|a| {
                if skip_next {
                    skip_next = false;
                    return false;
                }
                if *a == "--limit-per" {
                    skip_next = true;
                    return false;
                }
                a.ends_with(".parquet")
            })
            .collect()
    };
    assert!(!sources.is_empty(), "{usage}");
    std::fs::create_dir_all(&out).expect("mkdir out");

    let bin_path = Path::new(&out).join("pairs.bin");
    let mut bw = BufWriter::new(File::create(&bin_path).expect("create pairs.bin"));
    bw.write_all(&0u32.to_le_bytes()).unwrap(); // count, patched at the end
    bw.write_all(&(LOW as u32).to_le_bytes()).unwrap();
    bw.write_all(&(HIGH as u32).to_le_bytes()).unwrap();

    let mut kept = 0usize;
    let mut rng = 0xC0FFEE_5EEDu64;
    for src in sources {
        let file = File::open(src).expect("open parquet");
        let reader = SerializedFileReader::new(file).expect("parquet reader");
        let schema = reader.metadata().file_metadata().schema_descr();
        let svg_idx = (0..schema.num_columns())
            .find(|&c| schema.column(c).name().eq_ignore_ascii_case("Svg"))
            .expect("no Svg column");
        let mut src_kept = 0usize;
        let mut seen = 0usize;
        for row in reader.get_row_iter(None).expect("row iter") {
            if src_kept >= limit_per {
                break;
            }
            let row = row.expect("row");
            seen += 1;
            let Ok(svg) = row.get_string(svg_idx) else { continue };
            let Some(d) = prep::extract_d(svg) else { continue };
            let Some(mut subpaths) = prep::parse_path(d) else { continue };
            if subpaths.is_empty() || !prep::norm_fit(&mut subpaths, 0.1) {
                continue;
            }
            let Some((mut input, target)) = make_pair(&subpaths, kept % 2 == 1, &mut rng) else {
                continue;
            };
            degrade(&mut input, LOW, kept % 6, &mut rng);
            for &v in &input {
                bw.write_all(&v.to_le_bytes()).unwrap();
            }
            for &v in &target {
                bw.write_all(&v.to_le_bytes()).unwrap();
            }
            kept += 1;
            src_kept += 1;
            if kept % 1000 == 0 {
                eprintln!("{kept} pairs…");
            }
        }
        eprintln!("{src}: {src_kept} pairs ({seen} rows scanned)");
    }
    let mut f = bw.into_inner().unwrap();
    use std::io::Seek;
    f.seek(std::io::SeekFrom::Start(0)).unwrap();
    f.write_all(&(kept as u32).to_le_bytes()).unwrap();
    eprintln!(
        "wrote {kept} pairs (whole/crop alternating, degradations i%6) → {}",
        bin_path.display()
    );
}
