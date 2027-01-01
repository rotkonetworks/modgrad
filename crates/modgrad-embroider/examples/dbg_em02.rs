use modgrad_embroider::scale_space_ridges::{link_ridge_points, scale_space_ridges, GrayImage};

fn erf(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * (-x * x).exp();
    sign * y
}

fn main() {
    let (w, h) = (41usize, 101usize);
    let center = 20.3f64;
    let sig = 0.6 / (2.0 * (2.0 * std::f64::consts::LN_2).sqrt());
    let mut data = vec![80.0; w * h];
    for y in 0..h {
        for x in 0..w {
            let a0 = 0.5 * (1.0 + erf((x as f64 - 0.5 - center) / (sig * std::f64::consts::SQRT_2)));
            let a1 = 0.5 * (1.0 + erf((x as f64 + 0.5 - center) / (sig * std::f64::consts::SQRT_2)));
            data[y * w + x] = 80.0 + 40.0 * (a1 - a0);
        }
    }
    let img = GrayImage::new(w, h, data);
    let pts = scale_space_ridges(&img, &[0.25, 0.4, 0.6, 0.9, 1.3, 1.8], 0.0);
    println!("pts={}", pts.len());
    for p in pts.iter().take(12) {
        println!("x={:.3} y={:.1} scale={} strength={:.3} contrast={:.3}", p.x, p.y, p.scale, p.strength, p.contrast);
    }
    let chains = link_ridge_points(&pts);
    println!("chains={}", chains.len());
    for c in &chains {
        let mx: f64 = c.points.iter().map(|p| p.x).sum::<f64>() / c.points.len() as f64;
        let mut ss: Vec<f64> = c.points.iter().map(|p| p.scale).collect();
        ss.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!("len={} length_px={:.1} mean_x={:.4} median_scale={}", c.points.len(), c.length_px(), mx, ss[ss.len() / 2]);
    }
    println!("analytic sigma={}", sig);
}
