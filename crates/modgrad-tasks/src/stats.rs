//! Small statistics helpers: mean and a Student-t 95% CI half-width.

/// Two-sided 95% Student-t critical value for `df` degrees of freedom.
pub fn t95(df: usize) -> f64 {
    const T: [f64; 10] = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228];
    if df == 0 { f64::NAN } else if df <= 10 { T[df - 1] } else { 1.96 + 2.4 / df as f64 }
}

/// (mean, 95% CI half-width) over seeds.
pub fn mean_ci(xs: &[f64]) -> (f64, f64) {
    let n = xs.len();
    if n == 0 { return (f64::NAN, f64::NAN); }
    let m = xs.iter().sum::<f64>() / n as f64;
    if n == 1 { return (m, f64::NAN); }
    let var = xs.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (n - 1) as f64;
    (m, t95(n - 1) * (var / n as f64).sqrt())
}

pub fn fmt_ci(xs: &[f64]) -> String {
    let (m, h) = mean_ci(xs);
    format!("{:.3} ± {:.3} (n={})", m, h, xs.len())
}
