//! Per-head attention output gate ("gated attention").
//!
//! Before the output projection, head `h`'s output is scaled by
//!
//!   g_h = range · σ(W_h · x[..channels])
//!
//! where `x` is the attention block's normed input at the same position.
//! The gate lets a head switch itself off per token, which removes the need
//! for attention sinks and stabilises training (Qiu et al. 2025, "Gated
//! Attention for LLMs"; the standalone form of modded-nanogpt's per-head
//! attention gate). `W` starts at zero, so with the default `range = 2`
//! every gate is 1 at init and the block computes plain attention.

/// Gate weights for one attention layer.
#[derive(Debug, Clone)]
pub struct AttnOutGate {
    /// `[num_heads × channels]`, row-major.
    pub weight: Vec<f32>,
    pub num_heads: usize,
    /// Leading channels of the normed input the gate reads.
    pub channels: usize,
    /// Upper bound of the gate; `range · σ(0)` is the init value.
    pub range: f32,
}

impl AttnOutGate {
    /// Zero-initialised gate (identity at `range = 2`).
    pub fn zeros(num_heads: usize, channels: usize, range: f32) -> Self {
        assert!(num_heads > 0 && channels > 0, "AttnOutGate: empty shape");
        assert!(range > 0.0 && range.is_finite(), "AttnOutGate: range must be positive");
        Self { weight: vec![0.0; num_heads * channels], num_heads, channels, range }
    }

    /// Gate values `[num_heads]` for one position's normed input `x`.
    pub fn gates(&self, x: &[f32], out: &mut [f32]) {
        assert!(x.len() >= self.channels, "AttnOutGate: input shorter than channels");
        assert_eq!(out.len(), self.num_heads);
        let xc = &x[..self.channels];
        for (h, o) in out.iter_mut().enumerate() {
            let w = &self.weight[h * self.channels..(h + 1) * self.channels];
            let z: f32 = w.iter().zip(xc).map(|(a, b)| a * b).sum();
            *o = self.range / (1.0 + (-z).exp());
        }
    }

    /// Scale each head's slice of `concat` `[num_heads × head_dim]` in place.
    pub fn apply(&self, x: &[f32], concat: &mut [f32]) {
        let mut g = vec![0.0f32; self.num_heads];
        self.gates(x, &mut g);
        let hd = concat.len() / self.num_heads;
        assert_eq!(hd * self.num_heads, concat.len(), "AttnOutGate: concat not divisible by heads");
        for (h, gh) in g.iter().enumerate() {
            for v in &mut concat[h * hd..(h + 1) * hd] { *v *= gh; }
        }
    }

    /// Backward for one position.
    ///
    /// `pre`: the head outputs before gating; `d_out`: gradient w.r.t. the
    /// gated outputs. Returns the gradient w.r.t. `pre` in place of `d_out`,
    /// and accumulates into `d_weight` `[num_heads × channels]` and
    /// `d_x[..channels]`.
    pub fn backward(&self, x: &[f32], pre: &[f32], d_out: &mut [f32],
                    d_weight: &mut [f32], d_x: &mut [f32]) {
        assert_eq!(pre.len(), d_out.len());
        assert_eq!(d_weight.len(), self.weight.len());
        let mut g = vec![0.0f32; self.num_heads];
        self.gates(x, &mut g);
        let hd = pre.len() / self.num_heads;
        assert_eq!(hd * self.num_heads, pre.len(), "AttnOutGate: concat not divisible by heads");
        assert!(x.len() >= self.channels && d_x.len() >= self.channels, "AttnOutGate: input shorter than channels");
        let c = self.channels;
        for h in 0..self.num_heads {
            let span = h * hd..(h + 1) * hd;
            let dg: f32 = d_out[span.clone()].iter().zip(&pre[span.clone()]).map(|(a, b)| a * b).sum();
            for v in &mut d_out[span] { *v *= g[h]; }
            // g = r·σ(z) → dg/dz = g · (1 − g/r)
            let dz = dg * g[h] * (1.0 - g[h] / self.range);
            let w = &self.weight[h * c..(h + 1) * c];
            for i in 0..c {
                d_weight[h * c + i] += dz * x[i];
                d_x[i] += dz * w[i];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rng(seed: u64) -> impl FnMut() -> f32 {
        let mut s = seed;
        move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }
    }

    #[test]
    fn zero_init_is_identity() {
        let g = AttnOutGate::zeros(3, 4, 2.0);
        let x = [0.3, -1.0, 2.0, 0.5, 9.0];
        let mut c: Vec<f32> = (0..6).map(|i| i as f32).collect();
        let before = c.clone();
        g.apply(&x, &mut c);
        assert_eq!(c, before);
    }

    /// Analytic gradients match central differences of L = Σ r ⊙ gated.
    #[test]
    fn backward_matches_finite_difference() {
        let mut r = rng(5);
        let (heads, hd, ch, md) = (3, 2, 4, 6);
        let mut gate = AttnOutGate::zeros(heads, ch, 2.0);
        for w in &mut gate.weight { *w = r(); }
        let x: Vec<f32> = (0..md).map(|_| r()).collect();
        let pre: Vec<f32> = (0..heads * hd).map(|_| r()).collect();
        let probe: Vec<f32> = (0..heads * hd).map(|_| r()).collect();
        let loss = |g: &AttnOutGate, x: &[f32], pre: &[f32]| {
            let mut c = pre.to_vec();
            g.apply(x, &mut c);
            c.iter().zip(&probe).map(|(a, b)| (a * b) as f64).sum::<f64>()
        };

        let mut d_pre = probe.clone();
        let mut d_w = vec![0.0f32; heads * ch];
        let mut d_x = vec![0.0f32; md];
        gate.backward(&x, &pre, &mut d_pre, &mut d_w, &mut d_x);

        let eps = 1e-3f32;
        let close = |a: f32, b: f64| (a as f64 - b).abs() < 1e-3 * (1.0 + b.abs());
        for i in 0..gate.weight.len() {
            let (mut p, mut m) = (gate.clone(), gate.clone());
            p.weight[i] += eps;
            m.weight[i] -= eps;
            let fd = (loss(&p, &x, &pre) - loss(&m, &x, &pre)) / (2.0 * eps as f64);
            assert!(close(d_w[i], fd), "dW[{i}] {} vs {fd}", d_w[i]);
        }
        for i in 0..md {
            let (mut xp, mut xm) = (x.clone(), x.clone());
            xp[i] += eps;
            xm[i] -= eps;
            let fd = (loss(&gate, &xp, &pre) - loss(&gate, &xm, &pre)) / (2.0 * eps as f64);
            assert!(close(d_x[i], fd), "dx[{i}] {} vs {fd}", d_x[i]);
        }
        for i in 0..pre.len() {
            let (mut pp, mut pm) = (pre.clone(), pre.clone());
            pp[i] += eps;
            pm[i] -= eps;
            let fd = (loss(&gate, &x, &pp) - loss(&gate, &x, &pm)) / (2.0 * eps as f64);
            assert!(close(d_pre[i], fd), "dpre[{i}] {} vs {fd}", d_pre[i]);
        }
    }
}
