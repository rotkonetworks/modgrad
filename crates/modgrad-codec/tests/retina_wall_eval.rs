//! Retina representation eval — a *deterministic* instrument for the
//! sparse-coding retina, built to A/B the "iterated predictive code vs one-shot
//! code" change (piece 1 of the fixed-point retina plan).
//!
//! Two metrics, both deterministic (no training-seed noise floor):
//!   1. RECON ERROR @ matched sparsity K — normalized ‖patch − Wᵀ·topK(W·patch)‖²
//!      / ‖patch‖². The one-shot top-K code's reconstruction quality. An
//!      iterated ISTA code (piece 1) should LOWER this at the same K.
//!   2. OCCUPANCY DECODABILITY — a linear ridge probe from the retina code at
//!      each spatial position to that cell's wall/open bit, held-out accuracy.
//!      Ties to the measured "brain never encodes local walls" failure: how
//!      linearly available is local occupancy in the code.
//!
//! The dictionary is trained with the REAL `Conv2d::hebbian_update` (the
//! sparse-coding rule under study) on rendered mazes; the readout math
//! (code/recon/probe) is replicated in-file so the metric is transparent.
//!
//! Run: `cargo test -p modgrad-codec --test retina_wall_eval -- --nocapture`

use modgrad_codec::retina::Conv2d;

// ── deterministic maze source (xorshift + randomized-DFS, true = open) ───────
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

fn gen_maze(size: usize, rng: &mut Rng) -> Vec<bool> {
    let mut grid = vec![false; size * size];
    let mut stack = vec![(0usize, 0usize)];
    grid[0] = true;
    while let Some(&(x, y)) = stack.last() {
        let mut dirs = [0usize, 1, 2, 3];
        for i in (1..4).rev() {
            dirs.swap(i, rng.below(i + 1));
        }
        let mut advanced = false;
        for &d in &dirs {
            let (dx, dy): (isize, isize) = match d {
                0 => (0, -1),
                1 => (0, 1),
                2 => (-1, 0),
                _ => (1, 0),
            };
            let nx = x as isize + dx * 2;
            let ny = y as isize + dy * 2;
            if nx >= 0
                && ny >= 0
                && (nx as usize) < size
                && (ny as usize) < size
                && !grid[ny as usize * size + nx as usize]
            {
                let wx = (x as isize + dx) as usize;
                let wy = (y as isize + dy) as usize;
                grid[wy * size + wx] = true;
                grid[ny as usize * size + nx as usize] = true;
                stack.push((nx as usize, ny as usize));
                advanced = true;
                break;
            }
        }
        if !advanced {
            stack.pop();
        }
    }
    grid
}

// grid (true = open) → 1-channel image: open = 1.0, wall = 0.0.
fn maze_image(grid: &[bool]) -> Vec<f32> {
    grid.iter().map(|&o| if o { 1.0 } else { 0.0 }).collect()
}

// ── plain-Rust readout math (transparent; mirrors hebbian_update steps) ──────
// im2col for 1 channel, kxk, stride 1, padding 1 → [patch_size × n_patches].
fn im2col1(img: &[f32], size: usize, k: usize) -> (Vec<f32>, usize) {
    let p = k / 2;
    let out = size; // stride 1, pad k/2 → same size
    let ps = k * k;
    let n_patches = out * out;
    let mut col = vec![0.0f32; ps * n_patches];
    for oy in 0..out {
        for ox in 0..out {
            let c = oy * out + ox;
            for ky in 0..k {
                for kx in 0..k {
                    let iy = oy as isize + ky as isize - p as isize;
                    let ix = ox as isize + kx as isize - p as isize;
                    let v = if iy >= 0 && ix >= 0 && (iy as usize) < size && (ix as usize) < size {
                        img[iy as usize * size + ix as usize]
                    } else {
                        0.0
                    };
                    col[(ky * k + kx) * n_patches + c] = v;
                }
            }
        }
    }
    (col, n_patches)
}

// Z = W·patches : W[oc×ps], patches[ps×cols] → [oc×cols].
fn encode(weight: &[f32], patches: &[f32], oc: usize, ps: usize, cols: usize) -> Vec<f32> {
    let mut z = vec![0.0f32; oc * cols];
    for o in 0..oc {
        for c in 0..cols {
            let mut acc = 0.0f32;
            for r in 0..ps {
                acc += weight[o * ps + r] * patches[r * cols + c];
            }
            z[o * cols + c] = acc;
        }
    }
    z
}

// per-column top-K by |value|; others zeroed.
fn topk(z: &[f32], oc: usize, cols: usize, k: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; oc * cols];
    let mut scratch: Vec<(usize, f32)> = Vec::with_capacity(oc);
    for c in 0..cols {
        scratch.clear();
        for o in 0..oc {
            scratch.push((o, z[o * cols + c]));
        }
        scratch.sort_unstable_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));
        for &(o, v) in scratch.iter().take(k.min(oc)) {
            out[o * cols + c] = v;
        }
    }
    out
}

// recon = Wᵀ·Z : [ps×cols]; return normalized MSE over non-trivial columns.
fn recon_error(weight: &[f32], patches: &[f32], z: &[f32], oc: usize, ps: usize, cols: usize) -> f32 {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for c in 0..cols {
        let mut energy = 0.0f32;
        for r in 0..ps {
            let v = patches[r * cols + c];
            energy += v * v;
        }
        if energy < 1e-6 {
            continue;
        }
        for r in 0..ps {
            let mut rec = 0.0f32;
            for o in 0..oc {
                rec += weight[o * ps + r] * z[o * cols + c];
            }
            let e = patches[r * cols + c] - rec;
            num += (e * e) as f64;
            den += (patches[r * cols + c] * patches[r * cols + c]) as f64;
        }
    }
    (num / den.max(1e-9)) as f32
}

// λmax(WWᵀ) via power iteration on the oc-dim gram operator (sets a safe IHT
// step η < 2/λmax so the gradient part is a contraction).
fn lambda_max(weight: &[f32], oc: usize, ps: usize, iters: usize) -> f32 {
    // WWᵀ v : first t[r] = Σ_b W[b,r]v[b]  (Wᵀv), then out[o] = Σ_r W[o,r]t[r].
    let mut v = vec![1.0f32 / (oc as f32).sqrt(); oc];
    let mut lam = 1.0f32;
    for _ in 0..iters {
        let mut t = vec![0.0f32; ps];
        for r in 0..ps {
            let mut s = 0.0;
            for b in 0..oc {
                s += weight[b * ps + r] * v[b];
            }
            t[r] = s;
        }
        let mut out = vec![0.0f32; oc];
        for o in 0..oc {
            let mut s = 0.0;
            for r in 0..ps {
                s += weight[o * ps + r] * t[r];
            }
            out[o] = s;
        }
        lam = out.iter().map(|x| x * x).sum::<f32>().sqrt();
        if lam < 1e-9 {
            break;
        }
        for (vi, oi) in v.iter_mut().zip(out.iter()) {
            *vi = oi / lam;
        }
    }
    lam
}

// Iterative Hard Thresholding sparse code at fixed sparsity K:
//   z ← topK( z + η·(Wx − WWᵀz) )   [gradient step on ½‖x−Wᵀz‖² + hard top-K].
// z_0 = 0 ⇒ iter 1 = topK(η·Wx) = the one-shot code (up to η). Returns the final
// code, recon-error-per-iter, and ‖Δz‖-per-iter (contractivity trace).
fn code_iht(
    weight: &[f32], patches: &[f32], oc: usize, ps: usize, cols: usize,
    k: usize, iters: usize, eta: f32,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let wx = encode(weight, patches, oc, ps, cols); // W·patches
    let mut z = vec![0.0f32; oc * cols];
    let mut recon_hist = Vec::with_capacity(iters);
    let mut delta_hist = Vec::with_capacity(iters);
    for _ in 0..iters {
        let mut nz = vec![0.0f32; oc * cols];
        for c in 0..cols {
            let mut t = vec![0.0f32; ps]; // Wᵀz for this column
            for r in 0..ps {
                let mut s = 0.0;
                for b in 0..oc {
                    s += weight[b * ps + r] * z[b * cols + c];
                }
                t[r] = s;
            }
            for o in 0..oc {
                let mut wwtz = 0.0;
                for r in 0..ps {
                    wwtz += weight[o * ps + r] * t[r];
                }
                nz[o * cols + c] = z[o * cols + c] + eta * (wx[o * cols + c] - wwtz);
            }
        }
        let zs = topk(&nz, oc, cols, k);
        let mut d = 0.0f64;
        for i in 0..oc * cols {
            let e = (zs[i] - z[i]) as f64;
            d += e * e;
        }
        delta_hist.push((d / (oc * cols) as f64).sqrt() as f32);
        recon_hist.push(recon_error(weight, patches, &zs, oc, ps, cols));
        z = zs;
    }
    (z, recon_hist, delta_hist)
}

// ── ridge-regression linear probe (closed form, Gauss-Jordan inverse) ────────
// features rows [n × f] (f includes a bias column of 1s), targets [n], returns
// weight vector [f]. Solves (XᵀX + λI) w = Xᵀy.
fn ridge_fit(x: &[f32], y: &[f32], n: usize, f: usize, lambda: f32) -> Vec<f32> {
    let mut a = vec![0.0f64; f * f];
    let mut b = vec![0.0f64; f];
    for i in 0..n {
        let row = &x[i * f..(i + 1) * f];
        let yi = y[i] as f64;
        for r in 0..f {
            b[r] += row[r] as f64 * yi;
            for c in 0..f {
                a[r * f + c] += row[r] as f64 * row[c] as f64;
            }
        }
    }
    for d in 0..f {
        a[d * f + d] += lambda as f64;
    }
    // solve a w = b via Gauss-Jordan.
    let mut aug = vec![0.0f64; f * (f + 1)];
    for r in 0..f {
        for c in 0..f {
            aug[r * (f + 1) + c] = a[r * f + c];
        }
        aug[r * (f + 1) + f] = b[r];
    }
    for col in 0..f {
        // pivot
        let mut piv = col;
        for r in (col + 1)..f {
            if aug[r * (f + 1) + col].abs() > aug[piv * (f + 1) + col].abs() {
                piv = r;
            }
        }
        if piv != col {
            for c in 0..(f + 1) {
                aug.swap(col * (f + 1) + c, piv * (f + 1) + c);
            }
        }
        let d = aug[col * (f + 1) + col];
        if d.abs() < 1e-12 {
            continue;
        }
        for c in 0..(f + 1) {
            aug[col * (f + 1) + c] /= d;
        }
        for r in 0..f {
            if r == col {
                continue;
            }
            let factor = aug[r * (f + 1) + col];
            for c in 0..(f + 1) {
                aug[r * (f + 1) + c] -= factor * aug[col * (f + 1) + c];
            }
        }
    }
    (0..f).map(|r| aug[r * (f + 1) + f] as f32).collect()
}

#[test]
fn retina_wall_eval_baseline() {
    let size = 15;
    let oc = 32;
    let k = 3;
    let sparsity = 4;
    let n_train = 200;
    let n_test = 100;

    // 1-channel retina conv (V1-simple-cell-like) trained by the real rule.
    let mut conv = Conv2d::new(1, oc, k, 1, 1);
    let mut rng = Rng(0x1234_5678);

    // train the dictionary with the REAL Conv2d::hebbian_update on maze images.
    for _epoch in 0..15 {
        for _ in 0..n_train {
            let grid = gen_maze(size, &mut rng);
            let img = maze_image(&grid);
            conv.hebbian_update(&img, 1, size, size, 0.05, sparsity);
        }
    }

    // ---- held-out evaluation ----
    let mut rng_eval = Rng(0x0BAD_F00D);
    let ps = k * k;

    // metric 1: recon error @ matched sparsity, one-shot top-K code.
    let mut recon_sum = 0.0f64;
    // metric 2: occupancy decodability — gather (code, occupancy) over positions.
    let f = oc + 1; // + bias
    let mut feats: Vec<f32> = Vec::new();
    let mut targ: Vec<f32> = Vec::new();

    for _ in 0..n_test {
        let grid = gen_maze(size, &mut rng_eval);
        let img = maze_image(&grid);
        let (col, cols) = im2col1(&img, size, k);
        let z = encode(&conv.weight, &col, oc, ps, cols);
        let zs = topk(&z, oc, cols, sparsity);
        recon_sum += recon_error(&conv.weight, &col, &zs, oc, ps, cols) as f64;
        // dense code (pre-topK) as probe features per position.
        for c in 0..cols {
            for o in 0..oc {
                feats.push(z[o * cols + c]);
            }
            feats.push(1.0); // bias
            targ.push(img[c]); // occupancy of this cell (1 open, 0 wall)
        }
    }
    let recon = (recon_sum / n_test as f64) as f32;

    // ---- PIECE 1: iterated (IHT) code at matched sparsity K ----
    // η < 2/λmax(WWᵀ) makes the gradient step a contraction; iter 1 == one-shot.
    let lam = lambda_max(&conv.weight, oc, ps, 50);
    let eta = 1.0 / lam.max(1e-6);
    let max_iters = 16usize;
    let mut iht_recon = vec![0.0f64; max_iters];
    let mut iht_delta = vec![0.0f64; max_iters];
    let mut rng_iht = Rng(0x0BAD_F00D); // same held-out mazes as metric 1
    for _ in 0..n_test {
        let grid = gen_maze(size, &mut rng_iht);
        let img = maze_image(&grid);
        let (col, cols) = im2col1(&img, size, k);
        let (_z, rh, dh) = code_iht(&conv.weight, &col, oc, ps, cols, sparsity, max_iters, eta);
        for i in 0..max_iters {
            iht_recon[i] += rh[i] as f64;
            iht_delta[i] += dh[i] as f64;
        }
    }
    for i in 0..max_iters {
        iht_recon[i] /= n_test as f64;
        iht_delta[i] /= n_test as f64;
    }

    // split positions into probe-train / probe-test (deterministic halves).
    let n = targ.len();
    let split = n / 2;
    let w = ridge_fit(&feats[..split * f], &targ[..split], split, f, 1.0);
    // accuracy on held-out half.
    let mut correct = 0usize;
    let mut ones = 0usize;
    for i in split..n {
        let row = &feats[i * f..(i + 1) * f];
        let mut pred = 0.0f32;
        for j in 0..f {
            pred += w[j] * row[j];
        }
        let bit = if pred >= 0.5 { 1.0 } else { 0.0 };
        if (bit - targ[i]).abs() < 0.5 {
            correct += 1;
        }
        if targ[i] > 0.5 {
            ones += 1;
        }
    }
    let acc = correct as f32 / (n - split) as f32;
    let majority = (ones.max((n - split) - ones)) as f32 / (n - split) as f32;

    println!("\n=== RETINA WALL EVAL (baseline: one-shot top-K code) ===");
    println!("dict: {oc} filters, {k}x{k}, sparsity K={sparsity}, maze {size}x{size}");
    println!("metric 1  recon error @K={sparsity} (norm MSE): {recon:.4}   (lower = better; iterated ISTA target)");
    println!("metric 2  occupancy decodability (held-out acc): {:.1}%   (SATURATED — 3x3 RF trivially sees the cell; majority {:.1}%)", acc * 100.0, majority * 100.0);
    println!("--- PIECE 1: iterated IHT code @K={sparsity} (η=1/λmax, λmax={lam:.2}) ---");
    let show = [1usize, 2, 4, 8, 16];
    for &it in &show {
        if it <= max_iters {
            println!(
                "  iter {:>2}:  recon {:.4}   ‖Δz‖ {:.4}",
                it, iht_recon[it - 1], iht_delta[it - 1]
            );
        }
    }
    let base = iht_recon[0];
    let conv_r = iht_recon[max_iters - 1];
    let drop = (base - conv_r) / base * 100.0;
    println!("  ⇒ iterating cut recon {:.4} → {:.4}  ({:.1}% lower at matched K)", base, conv_r, drop);
    println!("========================================================\n");

    // sanity guards only — this is a measurement, not a pass/fail gate.
    assert!(recon.is_finite());
    assert!(acc >= majority - 0.05);
    assert!(iht_recon[max_iters - 1].is_finite());
}
