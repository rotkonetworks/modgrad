//! Maze I/O: the map between a raw token grid and the per-agent representation.
//!
//! Agents sit on a regular grid of centers, each owning a `patch` square patch
//! (one-hot, with a wall-token border so boundary agents see walls not zeros).
//! The agent graph is the grid adjacency. After ADMM the per-agent logit patches
//! are stitched back by averaging overlaps. Mirrors `data/views.py`.

use crate::config::SheafConfig;

pub const WALL_TOKEN: usize = 1;
pub const PATH_TOKEN: usize = 5;

/// Agent centers on a regular grid: first center at `patch/2`, stepping by
/// `stride`. Row-major `(y, x)`.
pub fn grid_agent_centers(h: usize, w: usize, stride: usize, patch: usize) -> Vec<(usize, usize)> {
    let c = patch / 2;
    let mut out = Vec::new();
    let mut y = c;
    while y < h {
        let mut x = c;
        while x < w {
            out.push((y, x));
            x += stride;
        }
        y += stride;
    }
    out
}

/// Undirected grid edges (each pair once): right, down (+ down-right, down-left
/// for 8-connectivity). Indices into `centers`.
pub fn build_edges(centers: &[(usize, usize)], stride: usize, connectivity: usize) -> Vec<(usize, usize)> {
    use std::collections::HashMap;
    let idx: HashMap<(i64, i64), usize> = centers
        .iter()
        .enumerate()
        .map(|(i, &(y, x))| ((y as i64, x as i64), i))
        .collect();
    let s = stride as i64;
    let mut offsets = vec![(0i64, s), (s, 0i64)];
    if connectivity == 8 {
        offsets.push((s, s));
        offsets.push((s, -s));
    }
    let mut edges = Vec::new();
    for (i, &(cy, cx)) in centers.iter().enumerate() {
        for &(dy, dx) in &offsets {
            if let Some(&j) = idx.get(&(cy as i64 + dy, cx as i64 + dx)) {
                edges.push((i, j));
            }
        }
    }
    edges
}

/// Extract one-hot maze patches `[N*B*patch*patch*C]` from token grids
/// `[B*H*W]`. Out-of-bounds pixels take the wall token (border pre-pad).
pub fn patchify(cfg: &SheafConfig, tokens: &[usize], batch: usize, h: usize, w: usize, centers: &[(usize, usize)]) -> Vec<f32> {
    let (ps, c) = (cfg.patch, cfg.num_classes);
    let border = ps / 2;
    let plen = ps * ps * c;
    let n = centers.len();
    let mut out = vec![0.0f32; n * batch * plen];
    for (ai, &(cy, cx)) in centers.iter().enumerate() {
        for bi in 0..batch {
            let base = (ai * batch + bi) * plen;
            for dy in 0..ps {
                for dx in 0..ps {
                    let oy = cy as i64 - border as i64 + dy as i64;
                    let ox = cx as i64 - border as i64 + dx as i64;
                    let tok = if oy >= 0 && (oy as usize) < h && ox >= 0 && (ox as usize) < w {
                        tokens[(bi * h + oy as usize) * w + ox as usize]
                    } else {
                        WALL_TOKEN
                    };
                    // one-hot
                    out[base + (dy * ps + dx) * c + tok] = 1.0;
                }
            }
        }
    }
    out
}

/// Per-agent label patches as class indices, laid out `[N*B*ps*ps]` in the same
/// `(agent*batch + bi)` / `(dy*ps+dx)` order as [`patchify`]. Out-of-bounds cells
/// map to [`WALL_TOKEN`] (matching the input path), so per-batch slices feed the
/// fused softmax-CE directly (reshape `[N*ps*ps]` ↔ the decoder's `[N, ps*ps*C]`
/// logits reshaped to `[N*ps*ps, C]`). This is the supervised target for an
/// in-browser sleep/consolidation step.
pub fn label_patches(cfg: &SheafConfig, labels: &[usize], batch: usize, h: usize, w: usize, centers: &[(usize, usize)]) -> Vec<usize> {
    let ps = cfg.patch;
    let border = ps / 2;
    let cells = ps * ps;
    let n = centers.len();
    let mut out = vec![WALL_TOKEN; n * batch * cells];
    for (ai, &(cy, cx)) in centers.iter().enumerate() {
        for bi in 0..batch {
            let base = (ai * batch + bi) * cells;
            for dy in 0..ps {
                for dx in 0..ps {
                    let oy = cy as i64 - border as i64 + dy as i64;
                    let ox = cx as i64 - border as i64 + dx as i64;
                    if oy >= 0 && (oy as usize) < h && ox >= 0 && (ox as usize) < w {
                        out[base + dy * ps + dx] = labels[(bi * h + oy as usize) * w + ox as usize];
                    }
                }
            }
        }
    }
    out
}

/// Stitch per-agent logit patches `[N*B*ps*ps*C]` into a global grid and argmax,
/// averaging overlaps. Returns predicted tokens `[B*H*W]`.
pub fn reassemble_argmax(cfg: &SheafConfig, logits: &[f32], batch: usize, h: usize, w: usize, centers: &[(usize, usize)]) -> Vec<usize> {
    let (ps, c) = (cfg.patch, cfg.num_classes);
    let border = ps / 2;
    let mut sum = vec![0.0f32; batch * h * w * c];
    let mut cnt = vec![0.0f32; batch * h * w];
    let plen = ps * ps * c;
    for (ai, &(cy, cx)) in centers.iter().enumerate() {
        for bi in 0..batch {
            let base = (ai * batch + bi) * plen;
            for py in 0..ps {
                for px in 0..ps {
                    let ty = cy as i64 - border as i64 + py as i64;
                    let tx = cx as i64 - border as i64 + px as i64;
                    if ty < 0 || ty as usize >= h || tx < 0 || tx as usize >= w {
                        continue;
                    }
                    let (ty, tx) = (ty as usize, tx as usize);
                    let cell = (bi * h + ty) * w + tx;
                    for k in 0..c {
                        sum[cell * c + k] += logits[base + (py * ps + px) * c + k];
                    }
                    cnt[cell] += 1.0;
                }
            }
        }
    }
    let mut pred = vec![0usize; batch * h * w];
    for cell in 0..batch * h * w {
        let d = cnt[cell].max(1.0);
        let mut best = 0usize;
        let mut bestv = f32::NEG_INFINITY;
        for k in 0..c {
            let v = sum[cell * c + k] / d;
            if v > bestv {
                bestv = v;
                best = k;
            }
        }
        pred[cell] = best;
    }
    pred
}

/// Whether the predicted path token set exactly matches the labels' path set
/// (the reference `solved` metric).
pub fn solved(pred: &[usize], labels: &[usize]) -> bool {
    pred.iter().zip(labels).all(|(&p, &l)| (p == PATH_TOKEN) == (l == PATH_TOKEN))
}
