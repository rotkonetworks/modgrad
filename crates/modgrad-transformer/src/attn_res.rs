//! Attention Residuals depth mixing and L2-clipped RMSNorm helpers (CPU f32).

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// RMSNorm over a single vector with optional learned weight `gamma`.
pub fn rms_norm_vec(x: &[f32], weight: Option<&[f32]>, eps: f32) -> Vec<f32> {
    let n = x.len().max(1) as f32;
    let ms = x.iter().map(|v| v * v).sum::<f32>() / n;
    let inv = 1.0 / (ms + eps).sqrt();
    match weight {
        Some(w) => x.iter().zip(w.iter()).map(|(v, g)| v * inv * g).collect(),
        None => x.iter().map(|v| v * inv).collect(),
    }
}

/// Scale vector down so its L2 norm never exceeds `threshold`, after optional per-channel scaling.
pub fn l2_clip_vec(x: &[f32], scale: Option<&[f32]>, threshold: f32) -> Vec<f32> {
    let mut y: Vec<f32> = match scale {
        Some(s) => x.iter().zip(s.iter()).map(|(v, g)| v * g).collect(),
        None => x.to_vec(),
    };
    let norm = y.iter().map(|v| v * v).sum::<f32>().sqrt();
    if norm > threshold && norm > 0.0 {
        let f = threshold / norm;
        for v in &mut y {
            *v *= f;
        }
    }
    y
}

/// Attention Residuals depth mixer:
/// Stacks `[norm(b_n-1), ..., norm(b_0), norm(cur)]`, scores against `n_queries` learned vectors
/// (`[n_queries, d]`), softmaxes over depth with scale `1/sqrt(d)`, and returns one mixed vector per query.
pub fn attn_res_mix(
    blocks: &[Vec<f32>],
    cur: &[f32],
    queries: &[f32],
    n_queries: usize,
    d: usize,
    eps: f32,
) -> Vec<Vec<f32>> {
    let mut states: Vec<Vec<f32>> = Vec::with_capacity(blocks.len() + 1);
    for b in blocks.iter().rev() {
        states.push(rms_norm_vec(b, None, eps));
    }
    states.push(rms_norm_vec(cur, None, eps));

    let inv_sqrt_d = 1.0 / (d.max(1) as f32).sqrt();
    let mut outputs = Vec::with_capacity(n_queries);
    for q in 0..n_queries {
        let qv = &queries[q * d..(q + 1) * d];
        let mut scores: Vec<f32> = states.iter().map(|st| dot(st, qv) * inv_sqrt_d).collect();
        let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        for s in &mut scores {
            *s = (*s - max_s).exp();
            sum += *s;
        }
        let inv_s = 1.0 / sum.max(1e-12);
        let mut mixed = vec![0.0f32; d];
        for (st, &sc) in states.iter().zip(scores.iter()) {
            let w = sc * inv_s;
            for i in 0..d {
                mixed[i] += w * st[i];
            }
        }
        outputs.push(mixed);
    }
    outputs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn l2_clip_and_attn_res_math() {
        let big = vec![3.0f32, 4.0f32];
        let clipped = l2_clip_vec(&big, None, 2.5);
        let norm = clipped.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm - 2.5).abs() < 1e-5, "norm={norm}");

        let blocks = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        let cur = vec![0.5, 0.5];
        let mixed = attn_res_mix(&blocks, &cur, &[1.0, 0.0], 1, 2, 1e-6);
        assert_eq!(mixed.len(), 1);
        assert!(mixed[0].iter().all(|v| v.is_finite()));
        assert!(mixed[0][0] > mixed[0][1]);
    }
}
