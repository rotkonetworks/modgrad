//! K11 (CPU experiment): barycentric vs random-sample / k-means++ VQ codebook init.
//!
//! No trained VQ-VAE / CIFAR-10 latents are on disk under ~/rotko/modgrad, so
//! the data are synthetic: 16-D Gaussian-mixture latents, 5 clusters.
//!
//! Barycentric init: for each latent dimension, build a 256-bin histogram of
//! the 1-D marginal (counts, bin-index units) and call
//! `barycentric_discretize` with `mass = N / n_codes`; code `i` pairs the
//! `i`-th (rank-ordered) atom of every dimension. Baselines are random-sample
//! and k-means++ inits. Each init is run through the existing
//! `quantize` / `update_codebook` EMA loop for a fixed number of steps.
//! Metrics are computed from the assignment indices directly (MSE, used-code
//! fraction, perplexity), not from the EMA `usage` state.
//!
//! Run: `cargo run --release --example vq_barycentric_init -p modgrad-embroider`
//! CPU only, no GPU/kernels, no edits to existing crates.

use modgrad_codec::vqvae::VectorQuantizer;
use modgrad_embroider::barycentric::barycentric_discretize;

const DIM: usize = 16;
const N_CLUSTERS: usize = 5;
const N: usize = 4000;
const N_CODES: usize = 32;
const STEPS: usize = 20;
const BINS: usize = 256;
const SEEDS: [u64; 3] = [1, 2, 3];

// ── deterministic RNG (SplitMix64 + Box-Muller) ─────────────────────────────

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn gauss(&mut self, mean: f64, std: f64) -> f64 {
        // Box-Muller, one variate per call (no spare cache needed here).
        let u1 = self.uniform().max(1e-12);
        let u2 = self.uniform();
        mean + std * (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
}

// ── synthetic data ───────────────────────────────────────────────────────────

/// 5 isotropic Gaussian clusters in 16-D; centres drawn once per seed so the
/// three seeds differ in both centres and sample draws.
fn make_data(seed: u64) -> Vec<f32> {
    let mut rng = Rng(seed.wrapping_mul(0x2545F4914F6CDD1D) ^ 0x9E3779B97F4A7C15);
    let centres: Vec<Vec<f64>> = (0..N_CLUSTERS)
        .map(|_| (0..DIM).map(|_| rng.gauss(0.0, 2.0)).collect())
        .collect();
    let mut data = Vec::with_capacity(N * DIM);
    for _ in 0..N {
        let c = &centres[rng.below(N_CLUSTERS)];
        for j in 0..DIM {
            data.push(rng.gauss(c[j], 0.7) as f32);
        }
    }
    data
}

// ── inits ────────────────────────────────────────────────────────────────────

/// Per-dimension histogram → barycentric atoms, paired in rank order.
fn barycentric_init(data: &[f32]) -> Vec<f32> {
    let n = data.len() / DIM;
    let mut per_dim: Vec<Vec<f64>> = Vec::with_capacity(DIM);
    for j in 0..DIM {
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for i in 0..n {
            let v = data[i * DIM + j] as f64;
            lo = lo.min(v);
            hi = hi.max(v);
        }
        // Pad by half a bin so the first/last bins are (near-)empty: the
        // trapezoid integral of the counts then equals N, so
        // mass = N / n_codes yields exactly n_codes atoms.
        let w = (hi - lo) / BINS as f64;
        lo -= 0.5 * w;
        let mut counts = vec![0.0f64; BINS + 1];
        for i in 0..n {
            let mut b = ((data[i * DIM + j] as f64 - lo) / w) as usize;
            if b >= BINS {
                b = BINS - 1;
            }
            counts[b] += 1.0;
        }
        let atoms = barycentric_discretize(&counts, 1.0, n as f64 / N_CODES as f64);
        debug_assert_eq!(
            atoms.len(),
            N_CODES,
            "barycentric init: dim {j} gave {} atoms, want {N_CODES}",
            atoms.len()
        );
        per_dim.push(
            // Atom pos is in bin-index units; map to a bin-centre value.
            atoms
                .iter()
                .map(|a| lo + (a.pos + 0.5) * w)
                .collect(),
        );
    }
    // Rank-order pairing: code i = i-th atom of every dimension.
    let mut codebook = vec![0.0f32; N_CODES * DIM];
    for i in 0..N_CODES {
        for j in 0..DIM {
            codebook[i * DIM + j] = per_dim[j][i.min(per_dim[j].len() - 1)] as f32;
        }
    }
    codebook
}

fn random_sample_init(data: &[f32], rng: &mut Rng) -> Vec<f32> {
    let n = data.len() / DIM;
    let mut picks: Vec<usize> = Vec::with_capacity(N_CODES);
    while picks.len() < N_CODES {
        let p = rng.below(n);
        if !picks.contains(&p) {
            picks.push(p);
        }
    }
    picks.iter().flat_map(|&p| data[p * DIM..(p + 1) * DIM].iter().copied()).collect()
}

fn kmeanspp_init(data: &[f32], rng: &mut Rng) -> Vec<f32> {
    let n = data.len() / DIM;
    let mut centres: Vec<usize> = vec![rng.below(n)];
    let mut d2: Vec<f64> = vec![f64::MAX; n];
    while centres.len() < N_CODES {
        for i in 0..n {
            let mut best = f64::MAX;
            for &c in &centres {
                let d: f64 = (0..DIM)
                    .map(|j| {
                        let dd = data[i * DIM + j] as f64 - data[c * DIM + j] as f64;
                        dd * dd
                    })
                    .sum();
                best = best.min(d);
            }
            d2[i] = best;
        }
        let total: f64 = d2.iter().sum();
        let mut pick = rng.uniform() * total;
        let mut next = n - 1;
        for i in 0..n {
            pick -= d2[i];
            if pick <= 0.0 {
                next = i;
                break;
            }
        }
        centres.push(next);
    }
    centres
        .iter()
        .flat_map(|&c| data[c * DIM..(c + 1) * DIM].iter().copied())
        .collect()
}

// ── metrics + experiment ─────────────────────────────────────────────────────

struct Metrics {
    mse: f64,
    usage: f64,      // fraction of codes assigned at least once
    perplexity: f64, // exp(entropy of the assignment distribution)
}

fn evaluate(vq: &VectorQuantizer, data: &[f32]) -> Metrics {
    let (_, indices) = vq.quantize(data);
    let mse = indices
        .iter()
        .enumerate()
        .map(|(i, &c)| {
            (0..DIM)
                .map(|j| {
                    let d = data[i * DIM + j] as f64 - vq.codebook[c * DIM + j] as f64;
                    d * d
                })
                .sum::<f64>()
        })
        .sum::<f64>()
        / (data.len() as f64);
    let mut counts = vec![0usize; N_CODES];
    for &c in &indices {
        counts[c] += 1;
    }
    let used = counts.iter().filter(|&&c| c > 0).count();
    let entropy: f64 = counts
        .iter()
        .filter(|&&c| c > 0)
        .map(|&c| {
            let p = c as f64 / indices.len() as f64;
            -p * p.ln()
        })
        .sum();
    Metrics {
        mse,
        usage: used as f64 / N_CODES as f64,
        perplexity: entropy.exp(),
    }
}

fn run_init(data: &[f32], init: Vec<f32>) -> (Metrics, Metrics) {
    let mut vq = VectorQuantizer::new(N_CODES, DIM);
    // Sync the EMA state to the init so update_codebook starts from it, not
    // from VectorQuantizer::new's default random codebook.
    vq.codebook = init.clone();
    vq.ema_means = init;
    vq.ema_counts = vec![1.0; N_CODES];
    let start = evaluate(&vq, data);
    for _ in 0..STEPS {
        let (_, indices) = vq.quantize(data);
        vq.update_codebook(data, &indices);
    }
    (start, evaluate(&vq, data))
}

fn main() {
    println!(
        "K11 barycentric VQ init — synthetic {DIM}-D Gaussian mixture, {N_CLUSTERS} clusters, \
         N={N}, n_codes={N_CODES}, {STEPS} quantize/update_codebook steps, {bins} bins/dim",
        bins = BINS
    );
    println!(
        "{:<12} {:>5} {:>10} {:>8} {:>9} | {:>10} {:>8} {:>9}",
        "init", "seed", "mse@0", "use@0", "pplx@0", "mse@end", "use@end", "pplx@end"
    );
    // name, seed, start metrics, end metrics
    let mut rows: Vec<(&str, u64, Metrics, Metrics)> = Vec::new();
    for seed in SEEDS {
        let data = make_data(seed);
        let bary = barycentric_init(&data);
        let mut rng = Rng(seed ^ 0xA5A5_5A5A);
        let rand = random_sample_init(&data, &mut rng);
        let kmpp = kmeanspp_init(&data, &mut rng);
        for (name, init) in [
            ("barycentric", bary),
            ("random", rand),
            ("kmeans++", kmpp),
        ] {
            let (start, end) = run_init(&data, init);
            println!(
                "{:<12} {:>5} {:>10.5} {:>8.3} {:>9.2} | {:>10.5} {:>8.3} {:>9.2}",
                name, seed, start.mse, start.usage, start.perplexity, end.mse, end.usage,
                end.perplexity
            );
            rows.push((name, seed, start, end));
        }
    }
    println!("-- mean over seeds --");
    for name in ["barycentric", "random", "kmeans++"] {
        let sel: Vec<_> = rows.iter().filter(|r| r.0 == name).collect();
        let avg = |f: &dyn Fn(&Metrics) -> f64| sel.iter().map(|r| f(&r.3)).sum::<f64>() / sel.len() as f64;
        println!(
            "{:<12} {:>10.5} {:>8.3} {:>9.2}",
            name,
            avg(&|m| m.mse),
            avg(&|m| m.usage),
            avg(&|m| m.perplexity)
        );
    }
}
