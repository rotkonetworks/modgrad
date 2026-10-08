//! svg-fonts glyph → (H×W fill mask, N ordered boundary anchors) training pairs.
//!
//! Milestone-1 data pipeline for the bezier_fit retina, PURE RUST. Reads the
//! HF `starvector/svg-fonts` parquet (Snappy, pure-Rust `snap` codec), parses
//! each glyph `<path>` (M/L/C/H/V/Z, abs+rel), flattens cubics to a polyline,
//! fills the interior to a soft mask (reusing `synth::rasterize_fill`), and
//! arc-length-resamples the OUTER contour to N ordered anchors with a
//! deterministic start (top-left vertex) + CCW winding — the fixed-length
//! ordered target the model regresses.
//!
//! Single-contour glyphs only (one subpath): a fixed boundary polygon can't
//! express holes (O/A/B). Output `train.bin`:
//!   [u32 count][u32 N][u32 H][u32 W] then per sample: N*2 f32 anchors, H*W f32 mask.
//!
//! Run:
//!   cargo run --release --example bezier_fit --bin prep_data -- \
//!     data/data/train-00000-of-00009.parquet out/train --n 24 --limit 20000 --preview 24
//! (identical layout to synth so the trainer loads either.)

#[path = "synth.rs"]
mod synth;

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use parquet::file::reader::{FileReader, SerializedFileReader};
use parquet::record::RowAccessor;

fn arg_val<T: std::str::FromStr>(args: &[String], flag: &str, default: T) -> T {
    args.iter()
        .position(|a| a == flag)
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

type Pt = (f64, f64);

/// Extract the first `<path ... d="...">` payload from an SVG string.
pub(crate) fn extract_d(svg: &str) -> Option<&str> {
    let p = svg.find("<path")?;
    let rest = &svg[p..];
    let d = rest.find(" d=\"").or_else(|| rest.find(" d='"))?;
    let after = &rest[d + 4..];
    let end = after.find(['"', '\'']).unwrap_or(after.len());
    Some(&after[..end])
}

/// Tokenize + parse a path into subpaths (cubics flattened). Returns None on an
/// unsupported command (Q/S/A/T) so that glyph is skipped.
pub(crate) fn parse_path(d: &str) -> Option<Vec<Vec<Pt>>> {
    // Tokenize into commands (single alpha) and numbers.
    #[derive(Clone)]
    enum Tok { Cmd(char), Num(f64) }
    let mut toks: Vec<Tok> = Vec::new();
    let b = d.as_bytes();
    let mut i = 0;
    while i < b.len() {
        let c = b[i] as char;
        if c.is_ascii_alphabetic() {
            toks.push(Tok::Cmd(c));
            i += 1;
        } else if c == '-' || c == '+' || c == '.' || c.is_ascii_digit() {
            let start = i;
            i += 1;
            while i < b.len() {
                let d = b[i] as char;
                if d.is_ascii_digit() || d == '.' {
                    i += 1;
                } else if (d == 'e' || d == 'E')
                    || ((d == '-' || d == '+') && matches!(b[i - 1] as char, 'e' | 'E'))
                {
                    i += 1;
                } else {
                    break;
                }
            }
            toks.push(Tok::Num(d[start..i].parse().ok()?));
        } else {
            i += 1; // whitespace / comma
        }
    }

    let mut subpaths: Vec<Vec<Pt>> = Vec::new();
    let mut poly: Vec<Pt> = Vec::new();
    let mut cur: Pt = (0.0, 0.0);
    let mut start: Pt = (0.0, 0.0);
    let mut cmd: char = ' ';
    let mut ti = 0;
    let mut num = |ti: &mut usize| -> Option<f64> {
        while *ti < toks.len() {
            if let Tok::Num(v) = toks[*ti] {
                *ti += 1;
                return Some(v);
            }
            return None;
        }
        None
    };

    let flat_cubic = |p0: Pt, p1: Pt, p2: Pt, p3: Pt, out: &mut Vec<Pt>| {
        let steps = 10;
        for s in 1..=steps {
            let t = s as f64 / steps as f64;
            let u = 1.0 - t;
            let x = u * u * u * p0.0 + 3.0 * u * u * t * p1.0 + 3.0 * u * t * t * p2.0 + t * t * t * p3.0;
            let y = u * u * u * p0.1 + 3.0 * u * u * t * p1.1 + 3.0 * u * t * t * p2.1 + t * t * t * p3.1;
            out.push((x, y));
        }
    };

    while ti < toks.len() {
        match toks[ti] {
            Tok::Cmd(c) => {
                ti += 1;
                if c == 'Z' || c == 'z' {
                    if !poly.is_empty() {
                        poly.push(start);
                        subpaths.push(std::mem::take(&mut poly));
                    }
                    cur = start;
                    continue;
                }
                cmd = c;
                // fall through to consume operands for this command below
                ti -= 1; // reprocess as operand run
                // advance past the command token again
                ti += 1;
                let rel = cmd.is_ascii_lowercase();
                match cmd.to_ascii_uppercase() {
                    'M' => {
                        let x = num(&mut ti)?;
                        let y = num(&mut ti)?;
                        let p = if rel { (cur.0 + x, cur.1 + y) } else { (x, y) };
                        if !poly.is_empty() {
                            subpaths.push(std::mem::take(&mut poly));
                        }
                        poly.push(p);
                        cur = p;
                        start = p;
                        cmd = if rel { 'l' } else { 'L' }; // implicit lineto for extra pairs
                    }
                    'L' => {
                        let x = num(&mut ti)?;
                        let y = num(&mut ti)?;
                        let p = if rel { (cur.0 + x, cur.1 + y) } else { (x, y) };
                        poly.push(p);
                        cur = p;
                    }
                    'H' => {
                        let x = num(&mut ti)?;
                        let nx = if rel { cur.0 + x } else { x };
                        let p = (nx, cur.1);
                        poly.push(p);
                        cur = p;
                    }
                    'V' => {
                        let y = num(&mut ti)?;
                        let ny = if rel { cur.1 + y } else { y };
                        let p = (cur.0, ny);
                        poly.push(p);
                        cur = p;
                    }
                    'C' => {
                        let v: Vec<f64> = (0..6).map(|_| num(&mut ti)).collect::<Option<_>>()?;
                        let (p1, p2, p3) = if rel {
                            ((cur.0 + v[0], cur.1 + v[1]), (cur.0 + v[2], cur.1 + v[3]), (cur.0 + v[4], cur.1 + v[5]))
                        } else {
                            ((v[0], v[1]), (v[2], v[3]), (v[4], v[5]))
                        };
                        flat_cubic(cur, p1, p2, p3, &mut poly);
                        cur = p3;
                    }
                    _ => return None, // Q/S/A/T unsupported → skip glyph
                }
            }
            Tok::Num(_) => {
                // operand run continuing the previous command (implicit repeat)
                let rel = cmd.is_ascii_lowercase();
                match cmd.to_ascii_uppercase() {
                    'L' => {
                        let x = num(&mut ti)?;
                        let y = num(&mut ti)?;
                        let p = if rel { (cur.0 + x, cur.1 + y) } else { (x, y) };
                        poly.push(p);
                        cur = p;
                    }
                    'H' => {
                        let x = num(&mut ti)?;
                        let nx = if rel { cur.0 + x } else { x };
                        let p = (nx, cur.1);
                        poly.push(p);
                        cur = p;
                    }
                    'V' => {
                        let y = num(&mut ti)?;
                        let ny = if rel { cur.1 + y } else { y };
                        let p = (cur.0, ny);
                        poly.push(p);
                        cur = p;
                    }
                    'C' => {
                        let v: Vec<f64> = (0..6).map(|_| num(&mut ti)).collect::<Option<_>>()?;
                        let (p1, p2, p3) = if rel {
                            ((cur.0 + v[0], cur.1 + v[1]), (cur.0 + v[2], cur.1 + v[3]), (cur.0 + v[4], cur.1 + v[5]))
                        } else {
                            ((v[0], v[1]), (v[2], v[3]), (v[4], v[5]))
                        };
                        flat_cubic(cur, p1, p2, p3, &mut poly);
                        cur = p3;
                    }
                    _ => return None,
                }
            }
        }
    }
    if !poly.is_empty() {
        subpaths.push(poly);
    }
    Some(subpaths)
}

/// Fit all points into [margin, 1-margin]², aspect-preserved, centered.
pub(crate) fn norm_fit(subpaths: &mut Vec<Vec<Pt>>, margin: f64) -> bool {
    let (mut lo, mut hi) = ((f64::MAX, f64::MAX), (f64::MIN, f64::MIN));
    for sp in subpaths.iter() {
        for &(x, y) in sp {
            lo.0 = lo.0.min(x); lo.1 = lo.1.min(y);
            hi.0 = hi.0.max(x); hi.1 = hi.1.max(y);
        }
    }
    let span = (hi.0 - lo.0).max(hi.1 - lo.1);
    if span <= 1e-9 {
        return false;
    }
    let scale = (1.0 - 2.0 * margin) / span;
    let off = (0.5 - scale * (lo.0 + hi.0) / 2.0, 0.5 - scale * (lo.1 + hi.1) / 2.0);
    for sp in subpaths.iter_mut() {
        for p in sp.iter_mut() {
            *p = (p.0 * scale + off.0, p.1 * scale + off.1);
        }
    }
    true
}

/// Arc-length resample a closed contour to n ordered points; CCW winding,
/// canonical start = min-y then min-x vertex.
fn resample(poly: &[Pt], n: usize) -> Option<Vec<Pt>> {
    if poly.len() < 4 {
        return None;
    }
    let mut p: Vec<Pt> = poly.to_vec();
    // signed area → CCW
    let mut area = 0.0;
    for k in 0..p.len() {
        let a = p[k];
        let b = p[(k + 1) % p.len()];
        area += a.0 * b.1 - b.0 * a.1;
    }
    if area < 0.0 {
        p.reverse();
    }
    // canonical start
    let s0 = (0..p.len())
        .min_by(|&a, &b| {
            p[a].1.partial_cmp(&p[b].1).unwrap().then(p[a].0.partial_cmp(&p[b].0).unwrap())
        })
        .unwrap();
    p.rotate_left(s0);
    // close
    p.push(p[0]);
    // cumulative arc length
    let mut cum = vec![0.0f64; p.len()];
    for k in 1..p.len() {
        let dx = p[k].0 - p[k - 1].0;
        let dy = p[k].1 - p[k - 1].1;
        cum[k] = cum[k - 1] + (dx * dx + dy * dy).sqrt();
    }
    let total = *cum.last().unwrap();
    if total <= 1e-9 {
        return None;
    }
    let mut out = Vec::with_capacity(n);
    for k in 0..n {
        let t = total * (k as f64) / (n as f64);
        // find segment
        let mut j = match cum.binary_search_by(|v| v.partial_cmp(&t).unwrap()) {
            Ok(x) => x,
            Err(x) => x.saturating_sub(1),
        };
        if j >= p.len() - 1 {
            j = p.len() - 2;
        }
        let seg = (cum[j + 1] - cum[j]).max(1e-9);
        let f = (t - cum[j]) / seg;
        out.push((p[j].0 + f * (p[j + 1].0 - p[j].0), p[j].1 + f * (p[j + 1].1 - p[j].1)));
    }
    Some(out)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let pos: Vec<&String> = args.iter().skip(1).filter(|a| !a.starts_with("--")).collect();
    // skip flag-values from the positional set
    let mut positionals: Vec<String> = Vec::new();
    let mut k = 1;
    while k < args.len() {
        if args[k].starts_with("--") {
            k += 2;
        } else {
            positionals.push(args[k].clone());
            k += 1;
        }
    }
    let _ = pos;
    if positionals.len() < 2 {
        eprintln!("usage: prep_data <in.parquet> <out_dir> [--n 24] [--H 64] [--W 64] [--limit 0] [--preview 0]");
        std::process::exit(2);
    }
    let inp = &positionals[0];
    let out = &positionals[1];
    let n = arg_val(&args, "--n", 24usize);
    let h = arg_val(&args, "--H", 64usize);
    let w = arg_val(&args, "--W", 64usize);
    let limit = arg_val(&args, "--limit", 0usize);
    let preview = arg_val(&args, "--preview", 0usize);

    std::fs::create_dir_all(out).expect("mkdir out");
    let file = File::open(inp).expect("open parquet");
    let reader = SerializedFileReader::new(file).expect("parquet reader");
    // Locate the Svg column index.
    let schema = reader.metadata().file_metadata().schema_descr();
    let svg_idx = (0..schema.num_columns())
        .find(|&c| schema.column(c).name().eq_ignore_ascii_case("Svg"))
        .expect("no Svg column");

    let bin_path = Path::new(out).join("train.bin");
    let mut bw = BufWriter::new(File::create(&bin_path).expect("create train.bin"));
    bw.write_all(&(0u32).to_le_bytes()).unwrap(); // count (patched)
    bw.write_all(&(n as u32).to_le_bytes()).unwrap();
    bw.write_all(&(h as u32).to_le_bytes()).unwrap();
    bw.write_all(&(w as u32).to_le_bytes()).unwrap();

    let mut kept = 0u32;
    let mut skipped = 0u32;
    let mut previews: Vec<(Vec<f32>, Vec<Pt>)> = Vec::new();

    let iter = reader.get_row_iter(None).expect("row iter");
    for row in iter {
        let row = match row { Ok(r) => r, Err(_) => { skipped += 1; continue } };
        let svg = match row.get_string(svg_idx) { Ok(s) => s.clone(), Err(_) => { skipped += 1; continue } };
        let d = match extract_d(&svg) { Some(d) => d, None => { skipped += 1; continue } };
        let mut subpaths = match parse_path(d) { Some(s) => s, None => { skipped += 1; continue } };
        subpaths.retain(|sp| sp.len() >= 4);
        if subpaths.len() != 1 {
            skipped += 1;
            continue; // single-contour only (M1)
        }
        if !norm_fit(&mut subpaths, 0.10) {
            skipped += 1;
            continue;
        }
        let anchors = match resample(&subpaths[0], n) { Some(a) => a, None => { skipped += 1; continue } };
        let poly_f32: Vec<(f32, f32)> = subpaths[0].iter().map(|&(x, y)| (x as f32, y as f32)).collect();
        let mask = synth::rasterize_fill(&poly_f32, h, w);
        if mask.iter().filter(|&&v| v > 0.5).count() < 8 {
            skipped += 1;
            continue;
        }
        // write anchors then mask
        for &(x, y) in &anchors {
            bw.write_all(&(x as f32).to_le_bytes()).unwrap();
            bw.write_all(&(y as f32).to_le_bytes()).unwrap();
        }
        for &v in &mask {
            bw.write_all(&v.to_le_bytes()).unwrap();
        }
        if previews.len() < preview {
            previews.push((mask, anchors));
        }
        kept += 1;
        if limit != 0 && kept as usize >= limit {
            break;
        }
    }
    bw.flush().unwrap();
    drop(bw);
    // patch count
    {
        use std::io::Seek;
        let mut f = std::fs::OpenOptions::new().write(true).open(&bin_path).unwrap();
        f.seek(std::io::SeekFrom::Start(0)).unwrap();
        f.write_all(&kept.to_le_bytes()).unwrap();
    }
    let rate = kept as f64 / (kept + skipped).max(1) as f64 * 100.0;
    println!("kept {kept}  skipped {skipped}  (single-contour rate {rate:.1}%)  → {}", bin_path.display());

    // Preview montage as a PGM with anchors burned in (bright dots).
    if !previews.is_empty() {
        let cols = 8usize.min(previews.len());
        let rows = previews.len().div_ceil(cols);
        let cell = w + 4;
        let (mw, mh) = (cols * cell, rows * cell);
        let mut img = vec![40u8; mw * mh];
        for (idx, (mask, anch)) in previews.iter().enumerate() {
            let (ox, oy) = ((idx % cols) * cell + 2, (idx / cols) * cell + 2);
            for yy in 0..h {
                for xx in 0..w {
                    let v = (mask[yy * w + xx].clamp(0.0, 1.0) * 255.0) as u8;
                    img[(oy + yy) * mw + ox + xx] = v;
                }
            }
            for (ai, &(ax, ay)) in anch.iter().enumerate() {
                let px = (ax * w as f64) as isize;
                let py = (ay * h as f64) as isize;
                let val = if ai == 0 { 128u8 } else { 255u8 }; // start dimmer to distinguish
                for dy in -1..=1isize {
                    for dx in -1..=1isize {
                        let (gx, gy) = (px + dx, py + dy);
                        if gx >= 0 && gy >= 0 && (gx as usize) < w && (gy as usize) < h {
                            img[(oy + gy as usize) * mw + ox + gx as usize] = val;
                        }
                    }
                }
            }
        }
        let pth = Path::new(out).join("preview.pgm");
        let mut f = BufWriter::new(File::create(&pth).unwrap());
        write!(f, "P5\n{mw} {mh}\n255\n").unwrap();
        f.write_all(&img).unwrap();
        f.flush().unwrap();
        println!("preview → {}", pth.display());
    }
}
