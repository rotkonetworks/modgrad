//! Claim 3: cos(ΔW_PC-ALM(t), ΔW_BP) vs inference step t, at initialisation,
//! on one Fashion-MNIST batch. Locates the empirical inflection and compares
//! it to the predicted t_infl ≈ L / √(α η_h).
//!
//! ```text
//! cargo run --release -p modgrad-pc --example pc_cosine -- [data_dir] [act] [trace N L alpha]
//! ```
//!
//! Inflection estimators (t ≤ 6·t_pred window):
//! * `t_maxslope`: argmax of cos(t+1) − cos(t) before the first peak,
//! * `t_half`: first t with cos ≥ (cos(1) + peak)/2.

use modgrad_pc::data::{load_idx, one_hot};
use modgrad_pc::{cosine, Act, InferCfg, Net};
use rayon::prelude::*;
use std::path::PathBuf;

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let dir = PathBuf::from(argv.first().cloned().unwrap_or("data".into())).join("fashion_mnist");
    let act = Act::parse(argv.get(1).map(String::as_str).unwrap_or("relu")).unwrap();
    let tr = load_idx(&dir, "train").unwrap();
    let bsz = 64;
    let d = tr.d;
    let x = tr.x[..bsz * d].to_vec();
    let y = one_hot(&tr.labels[..bsz], 10);

    if argv.get(2).map(String::as_str) == Some("trace") {
        let n: usize = argv[3].parse().unwrap();
        let l: usize = argv[4].parse().unwrap();
        let alpha: f32 = argv[5].parse().unwrap();
        let net = Net::new(d, n, l, 10, act, 1.0, 1000);
        let (gbp, _, _) = net.bp_grads(&x, &y, bsz);
        let lmax = net.lambda_max(&x, bsz, 60, 0);
        let cfg = InferCfg { t: 8 * l, eta_h: 1.0 / lmax, alpha, rho: 1.0 };
        println!("# N={n} L={l} alpha={alpha} lmax={lmax:.3} t_pred={:.1}", l as f32 / (alpha / lmax).sqrt());
        net.infer_with(&x, &y, bsz, cfg, |t, st| println!("{t} {:.5}", cosine(&net.weight_grads(st, &x, 1.0), &gbp)));
        return;
    }

    let mut cases = vec![];
    for &(n, l) in &[(32usize, 8usize), (32, 16), (32, 32), (32, 64), (128, 16), (64, 32)] {
        for &alpha in &[0.25f32, 1.0, 4.0] {
            cases.push((n, l, alpha));
        }
    }
    let rows: Vec<String> = cases
        .par_iter()
        .map(|&(n, l, alpha)| {
            let net = Net::new(d, n, l, 10, act, 1.0, 1000);
            let (gbp, _, _) = net.bp_grads(&x, &y, bsz);
            let lmax = net.lambda_max(&x, bsz, 60, 0);
            let eta_h = 1.0 / lmax;
            let t_pred = l as f32 / (alpha * eta_h).sqrt();
            let tmax = (6.0 * t_pred).ceil() as usize;
            let mut cos = vec![];
            let cfg = InferCfg { t: tmax, eta_h, alpha, rho: 1.0 };
            net.infer_with(&x, &y, bsz, cfg, |_, st| cos.push(cosine(&net.weight_grads(st, &x, 1.0), &gbp)));
            // first peak = first local max that is within 2% of the window max
            let peak = cos.iter().cloned().fold(f64::MIN, f64::max);
            let ipk = cos.iter().position(|&c| c >= peak - 0.02 * (peak - cos[0]).abs()).unwrap();
            let mut best = (0usize, f64::MIN);
            for i in 0..ipk.max(1) {
                let s = cos[i + 1] - cos[i];
                if s > best.1 {
                    best = (i + 1, s);
                }
            }
            let half = 0.5 * (cos[0] + peak);
            let t_half = cos.iter().position(|&c| c >= half).unwrap() + 1;
            let at = |t: usize| cos[(t.min(tmax)) - 1];
            let pc_cos = {
                let mut c = 0.0;
                let cfg = InferCfg { t: 2 * l, alpha: 0.0, ..cfg };
                net.infer_with(&x, &y, bsz, cfg, |t, st| {
                    if t == 2 * l {
                        c = cosine(&net.weight_grads(st, &x, 1.0), &gbp)
                    }
                });
                c
            };
            format!(
                "| {n} | {l} | {alpha} | {eta_h:.3} | {t_pred:.1} | {} | {} | {:.2} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} |",
                best.0,
                t_half,
                t_half as f32 / t_pred,
                at(1),
                at(l),
                at(2 * l),
                peak,
                pc_cos
            )
        })
        .collect();
    println!("act={act:?}, Fashion-MNIST batch of {bsz}, at init");
    println!("| N | L | α | η_h | t_pred=L/√(αη_h) | t_maxslope | t_half | t_half/t_pred | cos(1) | cos(L) | cos(2L) | peak(≤6 t_pred) | PC cos(2L) |");
    println!("|---|---|---|---|---|---|---|---|---|---|---|---|---|");
    for r in rows {
        println!("{r}");
    }
}
