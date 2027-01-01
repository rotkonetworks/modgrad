// Diagnostic only: replicate kernels/convolve verbatim from scale_space_ridges.rs
// and dump Lx, Lxx at pixels around the line for the acc1 fixture, plus analytic
// Gaussian cross-checks. Delete after debugging.
fn erf(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592)
        * t
        * (-x * x).exp();
    sign * y
}

fn kernels(sigma: f64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let radius = (3.0 * sigma).ceil().max(2.0) as usize;
    let mut raw = Vec::with_capacity(2 * radius + 1);
    for k in -(radius as isize)..=(radius as isize) {
        raw.push((-(k as f64).powi(2) / (2.0 * sigma * sigma)).exp());
    }
    let sum: f64 = raw.iter().sum();
    let g: Vec<f64> = raw.iter().map(|&v| v / sum).collect();
    let d1: Vec<f64> = raw
        .iter()
        .enumerate()
        .map(|(j, &v)| ((j as isize - radius as isize) as f64) / (sigma * sigma) * (v / sum))
        .collect();
    let d2: Vec<f64> = raw
        .iter()
        .enumerate()
        .map(|(j, &v)| (((j as isize - radius as isize) as f64).powi(2) / (sigma.powi(4)) - 1.0 / (sigma * sigma)) * (v / sum))
        .collect();
    (g, d1, d2)
}

fn convolve_axis(src: &[f64], w: usize, h: usize, kernel: &[f64], along_x: bool) -> Vec<f64> {
    let radius = kernel.len() / 2;
    let mut out = vec![0.0; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0;
            for (j, &k) in kernel.iter().enumerate() {
                let off = j as isize - radius as isize;
                let (sx, sy) = if along_x {
                    ((x as isize + off).clamp(0, w as isize - 1) as usize, y)
                } else {
                    (x, (y as isize + off).clamp(0, h as isize - 1) as usize)
                };
                acc += k * src[sy * w + sx];
            }
            out[y * w + x] = acc;
        }
    }
    out
}

fn main() {
    let (w, h) = (41usize, 101usize);
    let center = 20.3f64;
    let sig = 0.3f64 / 0.5 / (2.0 * (2.0 * std::f64::consts::LN_2).sqrt());
    let mut data = vec![0.0; w * h];
    for y in 0..h {
        for x in 0..w {
            let a0 = 0.5 * (1.0 + erf((x as f64 - 0.5 - center) / (sig * std::f64::consts::SQRT_2)));
            let a1 = 0.5 * (1.0 + erf((x as f64 + 0.5 - center) / (sig * std::f64::consts::SQRT_2)));
            data[y * w + x] = 80.0 + 40.0 * (a1 - a0);
        }
    }
    for &sigma in &[0.25f64, 0.4, 0.6, 0.9] {
        let (g, d1, d2) = kernels(sigma);
        let lx = convolve_axis(&convolve_axis(&data, w, h, &d1, true), w, h, &g, false);
        let lxx = convolve_axis(&convolve_axis(&data, w, h, &d2, true), w, h, &g, false);
        let s2 = sig * sig + sigma * sigma;
        println!("sigma={sigma}: analytic width s={} (s2={s2:.4})", s2.sqrt());
        for x in 18..=22usize {
            let i = 50 * w + x;
            // Taylor offset per current code: offset = -|g|/Lpp, then cx = x + offset*px
            let gmag = lx[i].abs();
            let off = -gmag / lxx[i];
            let cx = x as f64 + off * (lx[i] / gmag);
            println!("  x={x} Lx={:.4} Lxx={:.4} off={off:.4} -> cx={cx:.4}", lx[i], lxx[i]);
        }
    }
}
