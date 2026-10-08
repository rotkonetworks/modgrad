//! 1-epoch MNIST / Fashion-MNIST comparison of BP, PC and PC-ALM on the
//! mean-field residual MLP (Seely & Gould 2026, Fig. 2 / Fig. 9 protocol):
//! batch 64, Adam with lr = η0·γ0²·√(N/L), MSE on one-hot targets, T = 2L,
//! η_h = 1/λ_max (empirical σ_max(A)² at init), ρ = 1, α = 1.
//!
//! ```text
//! RAYON_NUM_THREADS=10 cargo run --release -p modgrad-pc --example pc_mnist -- \
//!     --data data --datasets fashion,mnist --cells 32x8,32x32,32x64,128x16 \
//!     --methods bp,pc,pcalm --seeds 0,1,2 --eta0 0.01
//! ```
//!
//! `--val` trains on the first 50k train images and scores on the last 10k
//! (for choosing η0 without touching test).
//!
//! Runs are independent and parallelised over rayon (one run per thread).

use modgrad_pc::data::{load_idx, one_hot, Split};
use modgrad_pc::{accuracy, Act, Adam, InferCfg, Method, Net, Rng};
use rayon::prelude::*;
use std::path::PathBuf;
use std::time::Instant;

struct Args {
    data: PathBuf,
    datasets: Vec<String>,
    cells: Vec<(usize, usize)>,
    methods: Vec<Method>,
    seeds: Vec<u64>,
    eta0s: Vec<f32>,
    act: Act,
    t_mult: f32,
    alpha: f32,
    rho: f32,
    gamma0: f32,
    batch: usize,
    max_batches: usize,
    val: bool,
    /// Every `diag` batches: print current λ_max and cos(ΔW, ΔW_BP) (0 = off).
    diag: usize,
    /// Re-estimate λ_max (and η_h = 1/λ_max) every `relmax` batches on the
    /// current batch and weights (0 = fixed at init, the default).
    relmax: usize,
}

fn parse() -> Args {
    let mut a = Args {
        data: PathBuf::from("data"),
        datasets: vec!["fashion".into()],
        cells: vec![(32, 8), (32, 32), (32, 64), (128, 16)],
        methods: vec![Method::Bp, Method::Pc, Method::PcAlm],
        seeds: vec![0],
        eta0s: vec![0.01],
        act: Act::Relu,
        t_mult: 2.0,
        alpha: 1.0,
        rho: 1.0,
        gamma0: 1.0,
        batch: 64,
        max_batches: usize::MAX,
        val: false,
        diag: 0,
        relmax: 0,
    };
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < argv.len() {
        let k = argv[i].as_str();
        let v = || argv.get(i + 1).cloned().unwrap_or_else(|| panic!("missing value for {k}"));
        match k {
            "--data" => a.data = PathBuf::from(v()),
            "--datasets" => a.datasets = v().split(',').map(String::from).collect(),
            "--cells" => {
                a.cells = v()
                    .split(',')
                    .map(|c| {
                        let (n, l) = c.split_once('x').expect("cell NxL");
                        (n.parse().unwrap(), l.parse().unwrap())
                    })
                    .collect()
            }
            "--methods" => {
                a.methods = v()
                    .split(',')
                    .map(|m| match m {
                        "bp" => Method::Bp,
                        "pc" => Method::Pc,
                        "pcalm" | "pc-alm" => Method::PcAlm,
                        _ => panic!("method {m}"),
                    })
                    .collect()
            }
            "--seeds" => a.seeds = v().split(',').map(|s| s.parse().unwrap()).collect(),
            "--eta0" => a.eta0s = v().split(',').map(|s| s.parse().unwrap()).collect(),
            "--act" => a.act = Act::parse(&v()).expect("act"),
            "--t-mult" => a.t_mult = v().parse().unwrap(),
            "--alpha" => a.alpha = v().parse().unwrap(),
            "--rho" => a.rho = v().parse().unwrap(),
            "--gamma0" => a.gamma0 = v().parse().unwrap(),
            "--batch" => a.batch = v().parse().unwrap(),
            "--max-batches" => a.max_batches = v().parse().unwrap(),
            "--diag" => a.diag = v().parse().unwrap(),
            "--relmax" => a.relmax = v().parse().unwrap(),
            "--val" => {
                a.val = true;
                i -= 1;
            }
            _ => panic!("unknown arg {k}"),
        }
        i += 2;
    }
    a
}

struct Data {
    train: Split,
    eval: Split,
}

fn load(args: &Args, name: &str) -> Data {
    let dir = args.data.join(match name {
        "fashion" => "fashion_mnist",
        "mnist" => "mnist",
        _ => panic!("dataset {name}"),
    });
    let train = load_idx(&dir, "train").unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
    if args.val {
        let d = train.d;
        let cut = 50_000;
        let eval = Split { x: train.x[cut * d..].to_vec(), labels: train.labels[cut..].to_vec(), d };
        let tr = Split { x: train.x[..cut * d].to_vec(), labels: train.labels[..cut].to_vec(), d };
        Data { train: tr, eval }
    } else {
        let eval = load_idx(&dir, "t10k").unwrap();
        Data { train, eval }
    }
}

#[derive(Clone)]
struct Job {
    ds: usize,
    n: usize,
    l: usize,
    method: Method,
    seed: u64,
    eta0: f32,
}

struct Res {
    job: Job,
    acc: f64,
    lmax: f32,
    secs: f64,
    last_loss: f32,
}

fn run(args: &Args, data: &Data, job: &Job) -> Res {
    let t0 = Instant::now();
    let (n, l) = (job.n, job.l);
    let d = data.train.d;
    let bsz = args.batch;
    let mut net = Net::new(d, n, l, 10, args.act, args.gamma0, 1000 + job.seed);
    let mut order: Vec<usize> = (0..data.train.len()).collect();
    Rng::new(77 + job.seed).shuffle(&mut order);

    let gather = |idx: &[usize]| -> (Vec<f32>, Vec<f32>) {
        let mut x = Vec::with_capacity(idx.len() * d);
        let mut lab = Vec::with_capacity(idx.len());
        for &i in idx {
            x.extend_from_slice(&data.train.x[i * d..(i + 1) * d]);
            lab.push(data.train.labels[i]);
        }
        (x, one_hot(&lab, 10))
    };

    // η_h = 1/λ_max, λ_max = σ_max(A)² at init, max over a few batches.
    let mut lmax = 0.0f32;
    if job.method != Method::Bp {
        for c in order.chunks(bsz).take(4) {
            let (x, _) = gather(c);
            lmax = lmax.max(net.lambda_max(&x, c.len(), 60, job.seed));
        }
    }
    let mut cfg = InferCfg {
        t: ((args.t_mult * l as f32).round() as usize).max(1),
        eta_h: if lmax > 0.0 { 1.0 / lmax } else { 0.0 },
        alpha: if job.method == Method::Pc { 0.0 } else { args.alpha },
        rho: args.rho,
    };
    let lr = job.eta0 * args.gamma0 * args.gamma0 * (n as f32 / l as f32).sqrt();
    let mut opt = Adam::new(&net, lr);
    let mut last_loss = 0.0;
    let nb = (data.train.len() / bsz).min(args.max_batches);
    for (bi, c) in order.chunks_exact(bsz).take(nb).enumerate() {
        let (x, y) = gather(c);
        if args.relmax > 0 && job.method != Method::Bp && bi > 0 && bi % args.relmax == 0 {
            cfg.eta_h = 1.0 / net.lambda_max(&x, bsz, 60, job.seed);
        }
        let g = match job.method {
            Method::Bp => {
                let (g, _, loss) = net.bp_grads(&x, &y, bsz);
                if bi + 50 >= nb {
                    last_loss += loss / 50.0;
                }
                g
            }
            _ => net.pc_grads(&x, &y, bsz, cfg),
        };
        if args.diag > 0 && bi % args.diag == 0 {
            let (gbp, _, loss) = net.bp_grads(&x, &y, bsz);
            let lm_now = net.lambda_max(&x, bsz, 60, 0);
            let st = net.infer(&x, &y, bsz, cfg);
            let rn = st.r.iter().flatten().map(|v| v * v).sum::<f32>().sqrt() / (bsz as f32).sqrt();
            let gn = g.iter().flatten().map(|v| v * v).sum::<f32>().sqrt();
            let wn = net.w.iter().map(|w| (w.iter().map(|v| v * v).sum::<f32>() / w.len() as f32).sqrt()).fold(0.0f32, f32::max);
            println!(
                "DIAG {} N={n} L={l} seed={} batch={bi} loss={loss:.4} lmax_now={lm_now:.3} eta_h*lmax_now={:.3} cos_bp={:.4} |r|/sample={rn:.3e} |g|={gn:.3e} max_rms_w={wn:.3}",
                job.method.name(),
                job.seed,
                cfg.eta_h * lm_now,
                modgrad_pc::cosine(&g, &gbp)
            );
        }
        opt.step(&mut net, &g);
    }
    let acc = accuracy(&net, &data.eval.x, &data.eval.labels, 500);
    Res { job: job.clone(), acc, lmax, secs: t0.elapsed().as_secs_f64(), last_loss }
}

fn main() {
    let args = parse();
    let data: Vec<Data> = args.datasets.iter().map(|n| load(&args, n)).collect();
    eprintln!(
        "act={:?} T={}L alpha={} rho={} gamma0={} batch={} eval={} relmax={} threads={}",
        args.act,
        args.t_mult,
        args.alpha,
        args.rho,
        args.gamma0,
        args.batch,
        if args.val { "val(last 10k train)" } else { "test" },
        args.relmax,
        rayon::current_num_threads()
    );
    let mut jobs = vec![];
    for ds in 0..data.len() {
        for &(n, l) in &args.cells {
            for &eta0 in &args.eta0s {
                for &seed in &args.seeds {
                    for &method in &args.methods {
                        jobs.push(Job { ds, n, l, method, seed, eta0 });
                    }
                }
            }
        }
    }
    // Most expensive first (PC/PC-ALM cost ∝ T·L·N²) for better packing.
    jobs.sort_by_key(|j| std::cmp::Reverse(if j.method == Method::Bp { 0 } else { j.l * j.l * j.n * j.n }));
    let res: Vec<Res> = jobs
        .par_iter()
        .map(|j| {
            let r = run(&args, &data[j.ds], j);
            println!(
                "RUN ds={} N={} L={} method={} seed={} eta0={} acc={:.4} lmax={:.3} secs={:.1} bp_loss_tail={:.4}",
                args.datasets[j.ds],
                j.n,
                j.l,
                j.method.name(),
                j.seed,
                j.eta0,
                r.acc,
                r.lmax,
                r.secs,
                r.last_loss
            );
            r
        })
        .collect();

    // Summary: mean ± sd over seeds.
    println!("\n| dataset | N | L | eta0 | BP | PC | PC-ALM | ALM-BP | ALM-PC |");
    println!("|---|---|---|---|---|---|---|---|---|");
    for ds in 0..data.len() {
        for &(n, l) in &args.cells {
            for &eta0 in &args.eta0s {
                let stat = |m: Method| -> Option<(f64, f64, usize)> {
                    let v: Vec<f64> = res
                        .iter()
                        .filter(|r| r.job.ds == ds && r.job.n == n && r.job.l == l && r.job.method == m && r.job.eta0 == eta0)
                        .map(|r| 100.0 * r.acc)
                        .collect();
                    if v.is_empty() {
                        return None;
                    }
                    let mu = v.iter().sum::<f64>() / v.len() as f64;
                    let sd = (v.iter().map(|x| (x - mu).powi(2)).sum::<f64>() / v.len() as f64).sqrt();
                    Some((mu, sd, v.len()))
                };
                let f = |s: Option<(f64, f64, usize)>| s.map_or("-".to_string(), |(m, sd, k)| format!("{m:.2} ± {sd:.2} (n={k})"));
                let (bp, pc, alm) = (stat(Method::Bp), stat(Method::Pc), stat(Method::PcAlm));
                let diff = |a: Option<(f64, f64, usize)>, b: Option<(f64, f64, usize)>| match (a, b) {
                    (Some(a), Some(b)) => format!("{:+.2}", a.0 - b.0),
                    _ => "-".into(),
                };
                println!(
                    "| {} | {n} | {l} | {eta0} | {} | {} | {} | {} | {} |",
                    args.datasets[ds],
                    f(bp),
                    f(pc),
                    f(alm),
                    diff(alm, bp),
                    diff(alm, pc)
                );
            }
        }
    }
}
