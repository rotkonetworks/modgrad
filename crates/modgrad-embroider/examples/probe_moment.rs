// Diagnostic: moment-corrected discrete Gaussian derivative kernels.
fn erf(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592)
        * t
        * (-x * x).exp();
    sign * y
}

// Solve Ax = b by Gaussian elimination (small dense).
fn solve(a: &mut Vec<Vec<f64>>, b: &mut Vec<f64>) -> Vec<f64> {
    let n = b.len();
    for col in 0..n {
        let mut piv = col;
        for r in (col + 1)..n { if a[r][col].abs() > a[piv][col].abs() { piv = r; } }
        a.swap(col, piv); b.swap(col, piv);
        let d = a[col][col];
        for r in (col + 1)..n {
            let f = a[r][col] / d;
            for c in col..n { a[r][c] -= f * a[col][c]; }
            b[r] -= f * b[col];
        }
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut s = b[i];
        for c in (i + 1)..n { s -= a[i][c] * x[c]; }
        x[i] = s / a[i][i];
    }
    x
}

// Project `a` (indexed by offset m in -r..=r) onto constraints C k = b,
// minimizing ||k - a||^2. Rows of C are monomials m^p.
fn project(a: &[f64], r: usize, powers: &[usize], rhs: &[f64]) -> Vec<f64> {
    let m = powers.len();
    let n = a.len();
    let mut c = vec![vec![0.0; n]; m];
    for (row, &p) in powers.iter().enumerate() {
        for j in 0..n {
            let off = j as isize - r as isize;
            c[row][j] = (off as f64).powi(p as i32);
        }
    }
    let mut ca = vec![0.0; m];
    for row in 0..m { ca[row] = c[row].iter().zip(a.iter()).map(|(x, y)| x * y).sum(); }
    let resid: Vec<f64> = rhs.iter().zip(&ca).map(|(r, c)| r - c).collect();
    // G = C C^T
    let mut g = vec![vec![0.0; m]; m];
    for i in 0..m { for j in 0..m { g[i][j] = c[i].iter().zip(&c[j]).map(|(x, y)| x * y).sum(); } }
    let mut gb = g.clone(); let mut rb = resid.clone();
    let lam = solve(&mut gb, &mut rb);
    let mut k = a.to_vec();
    for j in 0..n {
        k[j] += lam.iter().zip(c.iter()).map(|(l, row)| l * row[j]).sum::<f64>();
    }
    k
}

fn kernels_moment(sigma: f64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let radius = (3.0 * sigma).ceil().max(2.0) as usize;
    let mut raw = Vec::with_capacity(2 * radius + 1);
    for k in -(radius as isize)..=(radius as isize) {
        raw.push((-(k as f64).powi(2) / (2.0 * sigma * sigma)).exp());
    }
    let sum: f64 = raw.iter().sum();
    let g: Vec<f64> = raw.iter().map(|&v| v / sum).collect();
    let a1: Vec<f64> = raw.iter().enumerate()
        .map(|(j, &v)| ((j as isize - radius as isize) as f64) / (sigma * sigma) * (v / sum)).collect();
    // d1 exact for polynomials to degree 3: sum=0, sum*m=1, sum*m^2=0, sum*m^3=0
    let d1 = project(&a1, radius, &[0, 1, 2, 3], &[0.0, 1.0, 0.0, 0.0]);
    let a2: Vec<f64> = raw.iter().enumerate()
        .map(|(j, &v)| (((j as isize - radius as isize) as f64).powi(2) / (sigma.powi(4)) - 1.0 / (sigma * sigma)) * (v / sum)).collect();
    // d2 exact for polynomials to degree 4: sum=0, sum*m=0, sum*m^2=2, sum*m^3=0, sum*m^4=0
    let d2 = project(&a2, radius, &[0, 1, 2, 3, 4], &[0.0, 0.0, 2.0, 0.0, 0.0]);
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
    println!("row50: {:?}", (0..w).map(|x| format!("{:.2}", data[50 * w + x])).collect::<Vec<_>>().join(" "));
    for &sigma in &[0.25f64, 0.4, 0.6, 0.9, 1.3, 1.8] {
        let (g, d1, d2) = kernels_moment(sigma);
        let lx = convolve_axis(&convolve_axis(&data, w, h, &d1, true), w, h, &g, false);
        let lxx = convolve_axis(&convolve_axis(&data, w, h, &d2, true), w, h, &g, false);
        println!("sigma={sigma}: d1={:?}", d1.iter().map(|v| format!("{v:.4}")).collect::<Vec<_>>().join(" "));
        println!("          d2={:?}", d2.iter().map(|v| format!("{v:.4}")).collect::<Vec<_>>().join(" "));
        for x in 19..=21usize {
            let i = 50 * w + x;
            let gmag = lx[i].abs();
            let off = -gmag / lxx[i];
            let cx = x as f64 + off * (lx[i] / gmag);
            let strength = (sigma * sigma).powf(1.5) * (lxx[i] - 0.0).powi(2);
            println!("  x={x} Lx={:.4} Lxx={:.4} off={off:.4} -> cx={cx:.4} str(xOnly)={strength:.2}", lx[i], lxx[i]);
        }
    }
}
