use modgrad_embroider::scale_space_ridges::{GrayImage, scale_space_ridges};

fn erf(x: f64) -> f64 {
    let t = 1.0 / (1.0 + 0.3275911 * x.abs());
    let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.060235929) * t - 0.333997307) * t + 0.254829592) * t * (-x * x).exp();
    if x < 0.0 { -y } else { y }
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
    let img = GrayImage::new(w, h, data);
    println!("sig(analytic)={sig}");
    for &s in &[0.25f64, 0.4, 0.6, 0.9, 1.3, 1.8] {
        let pts: Vec<_> = scale_space_ridges(&img, &[s], 0.0)
            .into_iter()
            .filter(|p| (p.y - 50.0).abs() < 0.6)
            .collect();
        println!("sigma={s}: n={} ", pts.len());
        for p in &pts { println!("  x={:.4} y={:.3} str={:.2} con={:.3}", p.x, p.y, p.strength, p.contrast); }
    }
    let all = scale_space_ridges(&img, &[0.25, 0.4, 0.6, 0.9, 1.3, 1.8], 0.0);
    let mut rs: Vec<f64> = all.iter().map(|p| p.scale).collect(); rs.sort_by(|a,b| a.partial_cmp(b).unwrap());
    println!("all scales median={} n={}", rs[rs.len()/2], rs.len());
    // print raw row 50
    let img2 = img.clone(); let _ = img2;
    println!("row50: {:?}", (0..w).map(|x| format!("{:.2}", img.data[50*w+x])).collect::<Vec<_>>().join(" "));
}
