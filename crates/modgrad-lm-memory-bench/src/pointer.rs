//! Scoring and loss for a pointer read over candidate spans, shared by the
//! two-hop benches (C27–C29).
//!
//! A tick's pointer attention is `[M × c]` (M slots over the percept's c
//! rows); a candidate owns the rows `spans[j] = (lo, hi)`. Its score is its
//! rows' attention summed, mean over slots. The loss at a tick is the
//! cross-entropy of the normalised scores against the target candidate;
//! its gradient w.r.t. the attention is written out by hand
//! ([`pointer_seed`]) and seeded into the tape's backward.

/// Each candidate's share of one tick's attention `a` (`[M × c]`).
pub fn cand_scores(a: &[f32], spans: &[(usize, usize)], c: usize) -> Vec<f32> {
    let m = a.len() / c;
    spans.iter().map(|&(s, e)| (0..m).map(|h| (s..e).map(|j| a[h * c + j]).sum::<f32>()).sum::<f32>() / m as f32).collect()
}

/// 1 − the normalised entropy of a tick's candidate scores (the CTM
/// paper's certainty).
pub fn certainty(sc: &[f32]) -> f32 {
    let z: f32 = sc.iter().sum::<f32>().max(1e-12);
    let h: f32 = sc.iter().map(|&x| { let p = (x / z).max(1e-12); -p * p.ln() }).sum();
    1.0 - h / (sc.len() as f32).ln()
}

/// Indices by descending score.
pub fn argsort(s: &[f32]) -> Vec<usize> {
    let mut i: Vec<usize> = (0..s.len()).collect();
    i.sort_by(|a, b| s[*b].total_cmp(&s[*a]));
    i
}

/// The top candidate.
pub fn top(s: &[f32]) -> usize { (0..s.len()).max_by(|&a, &b| s[a].total_cmp(&s[b])).unwrap() }

/// −ln(score[target] / Σ score), the loss at one tick.
pub fn pointer_loss(s: &[f32], target: usize) -> f32 {
    let z: f32 = s.iter().sum::<f32>().max(1e-12);
    -(s[target] / z).max(1e-9).ln()
}

/// Accumulate `w · ∂(pointer_loss)/∂att` for one tick into `seed`, the
/// gradient slab of that tick's attention `[M × c]` (`seed.len() == M·c`).
pub fn pointer_seed(seed: &mut [f32], s: &[f32], spans: &[(usize, usize)], c: usize, target: usize, w: f32) {
    let m = seed.len() / c;
    let (sg, z) = (s[target].max(1e-12), s.iter().sum::<f32>().max(1e-12));
    for h in 0..m {
        for (j, &(lo, hi)) in spans.iter().enumerate() {
            let g = w * (1.0 / m as f32) * (1.0 / z - if j == target { 1.0 / sg } else { 0.0 });
            for i in lo..hi { seed[h * c + i] += g; }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The hand-written seed is the gradient of the loss it claims, by
    /// central differences on every attention entry.
    #[test]
    fn seed_matches_finite_differences() {
        let (m, c) = (3usize, 9usize);
        let spans = [(2usize, 4usize), (4, 7), (7, 9)];
        let a: Vec<f32> = (0..m * c).map(|i| 0.05 + ((i * 7 % 11) as f32) * 0.03).collect();
        let (target, w) = (1usize, 0.7f32);
        let loss = |a: &[f32]| w * pointer_loss(&cand_scores(a, &spans, c), target);
        let mut seed = vec![0.0f32; m * c];
        pointer_seed(&mut seed, &cand_scores(&a, &spans, c), &spans, c, target, w);
        let eps = 1e-3f32;
        for i in 0..a.len() {
            let (mut p, mut q) = (a.clone(), a.clone());
            p[i] += eps;
            q[i] -= eps;
            let fd = (loss(&p) - loss(&q)) / (2.0 * eps);
            assert!((fd - seed[i]).abs() < 1e-3 * (1.0 + fd.abs()), "att[{i}]: seed {} fd {fd}", seed[i]);
        }
        // Rows outside every span (the question's) get no gradient.
        assert!(seed[..2].iter().chain(&seed[c..c + 2]).all(|&g| g == 0.0));
    }
}
