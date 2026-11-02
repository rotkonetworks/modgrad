//! Data-mixture schedules and a token-fraction sampler.
//!
//! Song, Zhang, Tajwar et al., "Training Foundation Models with a Single
//! Algorithm", arXiv:2610.40564. With one weighted-MLE loss
//! ([`crate::weighted_mle`]) for every stage, training is specified by the
//! data mixture alone: each source `s` has a target fraction `f_s(u)` of the
//! loss-bearing tokens, as a function of training progress `u ∈ [0, 1]`.
//!
//! The sampler draws, per update with token budget `B`,
//!
//! ```text
//! n_s ≈ B · f_s(u) / T̄_s      examples from source s,
//! ```
//!
//! `T̄_s` = mean loss-bearing tokens per example of `s`
//! ([`WeightedSeq::num_loss_tokens`]), so source `s` contributes about
//! `B · f_s(u)` tokens. Counts use cumulative rounding: the sampler keeps the
//! running real-valued target `C_s = Σ_t B f_s(u_t)/T̄_s` and issues
//! `round(C_s) − issued_s` this update, so fractional counts carry across
//! updates and `|issued_s − C_s| ≤ 1/2` always.
//!
//! Fractions are used as given, not renormalised: if `Σ_s f_s(u) ≠ 1` the
//! update holds about `B · Σ_s f_s(u)` tokens.

use crate::weighted_mle::WeightedSeq;

/// A source's target token fraction over training progress `u ∈ [0, 1]`
/// (`u` is clamped). `a` is the average fraction over `u ∈ [0, 1]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Schedule {
    /// `f(u) = a`.
    Constant { a: f64 },
    /// `f(u) = 2a(1 − u)`.
    FullAnneal { a: f64 },
    /// `f(u) = 2a·u`.
    Growth { a: f64 },
    /// `f(u) = 4a·max(1 − 2u, 0)`.
    HalfAnneal { a: f64 },
    /// Starts at `f0`, decays linearly to 0 at `u = c`, then stays 0:
    /// `f(u) = f0·max(1 − u/c, 0)`. Average `f0·c/2` for `c ≤ 1`. `FullAnneal{a}` is
    /// `{f0: 2a, c: 1}`, `HalfAnneal{a}` is `{f0: 4a, c: 1/2}`.
    AnnealToZero { f0: f64, c: f64 },
}

impl Schedule {
    /// [`Schedule::AnnealToZero`] with average `a`: `f0 = 2a/c`.
    pub fn anneal_to_zero_with_average(a: f64, c: f64) -> Self {
        assert!(c > 0.0 && c <= 1.0, "anneal end point c must be in (0, 1]");
        Schedule::AnnealToZero { f0: 2.0 * a / c, c }
    }

    /// Target fraction at progress `u` (clamped to `[0, 1]`).
    pub fn fraction(&self, u: f64) -> f64 {
        let u = u.clamp(0.0, 1.0);
        match *self {
            Schedule::Constant { a } => a,
            Schedule::FullAnneal { a } => 2.0 * a * (1.0 - u),
            Schedule::Growth { a } => 2.0 * a * u,
            Schedule::HalfAnneal { a } => 4.0 * a * (1.0 - 2.0 * u).max(0.0),
            Schedule::AnnealToZero { f0, c } => {
                if c <= 0.0 { 0.0 } else { f0 * (1.0 - u / c).max(0.0) }
            }
        }
    }

    /// Closed-form `∫₀¹ f(u) du`.
    pub fn average(&self) -> f64 {
        match *self {
            Schedule::Constant { a }
            | Schedule::FullAnneal { a }
            | Schedule::Growth { a }
            | Schedule::HalfAnneal { a } => a,
            // c ≤ 1: triangle of area f0·c/2. c > 1: trapezoid on [0, 1],
            // f0·(1 − 1/(2c)).
            Schedule::AnnealToZero { f0, c } => {
                if c <= 0.0 { 0.0 } else if c <= 1.0 { f0 * c / 2.0 } else { f0 * (1.0 - 1.0 / (2.0 * c)) }
            }
        }
    }
}

/// A data source: a name, a mixture schedule, its mean loss-bearing tokens
/// per example, and a way to draw examples. The RNG type is the caller's;
/// it is passed explicitly to every draw.
pub trait Source<R> {
    fn name(&self) -> &str;
    fn schedule(&self) -> Schedule;
    /// `T̄_s`: mean of [`WeightedSeq::num_loss_tokens`] over this source's
    /// examples (known, or estimated by the caller).
    fn mean_loss_tokens(&self) -> f64;
    fn draw(&mut self, rng: &mut R) -> WeightedSeq;
}

/// Cumulative-rounding example counter for a mixture of sources.
#[derive(Clone, Debug, PartialEq)]
pub struct MixtureSampler {
    /// Loss-bearing token budget per update, `B`.
    pub tokens_per_update: f64,
    cum_target: Vec<f64>,
    issued: Vec<u64>,
}

impl MixtureSampler {
    pub fn new(num_sources: usize, tokens_per_update: f64) -> Self {
        assert!(tokens_per_update.is_finite() && tokens_per_update >= 0.0);
        Self { tokens_per_update, cum_target: vec![0.0; num_sources], issued: vec![0; num_sources] }
    }

    /// Running real-valued example targets `C_s`.
    pub fn cumulative_target(&self) -> &[f64] {
        &self.cum_target
    }

    /// Examples issued so far per source.
    pub fn issued(&self) -> &[u64] {
        &self.issued
    }

    /// Example counts for one update: adds `B · fractions[s] / mean_tokens[s]`
    /// to `C_s` (0 if the fraction or mean is non-positive) and returns
    /// `round(C_s) − issued_s`.
    pub fn counts(&mut self, fractions: &[f64], mean_tokens: &[f64]) -> Vec<usize> {
        assert_eq!(fractions.len(), self.cum_target.len());
        assert_eq!(mean_tokens.len(), self.cum_target.len());
        (0..fractions.len())
            .map(|s| {
                let (f, t) = (fractions[s], mean_tokens[s]);
                if f > 0.0 && t > 0.0 && f.is_finite() && t.is_finite() {
                    self.cum_target[s] += self.tokens_per_update * f / t;
                }
                let want = self.cum_target[s].round().max(0.0) as u64;
                let n = want.saturating_sub(self.issued[s]);
                self.issued[s] += n;
                n as usize
            })
            .collect()
    }

    /// Draw one update's batch at progress `u`: counts from each source's
    /// schedule and `T̄_s`, then that many draws. Returns `(source index,
    /// example)` pairs, grouped by source in index order.
    pub fn next_batch<R>(
        &mut self,
        sources: &mut [&mut dyn Source<R>],
        u: f64,
        rng: &mut R,
    ) -> Vec<(usize, WeightedSeq)> {
        let fractions: Vec<f64> = sources.iter().map(|s| s.schedule().fraction(u)).collect();
        let means: Vec<f64> = sources.iter().map(|s| s.mean_loss_tokens()).collect();
        let counts = self.counts(&fractions, &means);
        let mut out = Vec::with_capacity(counts.iter().sum());
        for (s, &n) in counts.iter().enumerate() {
            for _ in 0..n {
                out.push((s, sources[s].draw(rng)));
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(state: &mut u64) -> u64 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *state >> 33
    }

    #[test]
    fn schedule_averages_equal_a() {
        let a = 0.3;
        let schedules = [
            Schedule::Constant { a },
            Schedule::FullAnneal { a },
            Schedule::Growth { a },
            Schedule::HalfAnneal { a },
            Schedule::anneal_to_zero_with_average(a, 0.25),
            Schedule::anneal_to_zero_with_average(a, 0.8),
            Schedule::anneal_to_zero_with_average(a, 1.0),
        ];
        let k = 200_000;
        for s in schedules {
            let num: f64 = (0..k).map(|i| s.fraction((i as f64 + 0.5) / k as f64)).sum::<f64>() / k as f64;
            assert!((num - a).abs() < 1e-6, "{s:?}: {num}");
            assert!((s.average() - a).abs() < 1e-12, "{s:?}");
        }
        let late = Schedule::AnnealToZero { f0: 1.0, c: 2.0 };
        let num: f64 = (0..k).map(|i| late.fraction((i as f64 + 0.5) / k as f64)).sum::<f64>() / k as f64;
        assert!((num - 0.75).abs() < 1e-6 && (late.average() - 0.75).abs() < 1e-12, "{num}");
        assert_eq!(Schedule::HalfAnneal { a }.fraction(0.75), 0.0);
        assert_eq!(Schedule::AnnealToZero { f0: 0.5, c: 0.4 }.fraction(0.0), 0.5);
        assert_eq!(Schedule::AnnealToZero { f0: 0.5, c: 0.4 }.fraction(0.4), 0.0);
        let full = Schedule::FullAnneal { a };
        let half = Schedule::HalfAnneal { a };
        for i in 0..=10 {
            let u = i as f64 / 10.0;
            assert!((full.fraction(u) - Schedule::AnnealToZero { f0: 2.0 * a, c: 1.0 }.fraction(u)).abs() < 1e-12);
            assert!((half.fraction(u) - Schedule::AnnealToZero { f0: 4.0 * a, c: 0.5 }.fraction(u)).abs() < 1e-12);
        }
    }

    /// A source whose examples have `prompt + U[lo, hi]` loss tokens.
    struct RandLen {
        name: &'static str,
        schedule: Schedule,
        prompt: usize,
        lo: usize,
        hi: usize,
    }

    impl Source<u64> for RandLen {
        fn name(&self) -> &str {
            self.name
        }
        fn schedule(&self) -> Schedule {
            self.schedule
        }
        fn mean_loss_tokens(&self) -> f64 {
            (self.lo + self.hi) as f64 / 2.0
        }
        fn draw(&mut self, rng: &mut u64) -> WeightedSeq {
            let n = self.lo + (lcg(rng) as usize) % (self.hi - self.lo + 1);
            // prompt_len 0 loses token 0 as a target; add one so the source
            // still has exactly n loss tokens.
            let len = self.prompt.max(1) + n;
            WeightedSeq::completion(vec![0; len], self.prompt, 1.0).unwrap()
        }
    }

    #[test]
    fn sampler_realises_target_token_fractions() {
        let mut a = RandLen { name: "a", schedule: Schedule::Constant { a: 0.5 }, prompt: 0, lo: 50, hi: 150 };
        let mut b = RandLen { name: "b", schedule: Schedule::FullAnneal { a: 0.25 }, prompt: 30, lo: 5, hi: 35 };
        let mut c = RandLen { name: "c", schedule: Schedule::Growth { a: 0.25 }, prompt: 10, lo: 200, hi: 600 };
        assert_eq!((a.name(), b.name(), c.name()), ("a", "b", "c"));
        let mut sampler = MixtureSampler::new(3, 4096.0);
        let mut rng = 42u64;
        let updates = 2000;
        let windows = 10;
        let per = updates / windows;
        let mut total = [0.0f64; 3];
        for w in 0..windows {
            let mut tok = [0.0f64; 3];
            let mut target = [0.0f64; 3];
            for t in w * per..(w + 1) * per {
                let u = t as f64 / (updates - 1) as f64;
                let mut srcs: [&mut dyn Source<u64>; 3] = [&mut a, &mut b, &mut c];
                for (s, f) in srcs.iter().map(|s| s.schedule().fraction(u)).enumerate() {
                    target[s] += f;
                }
                for (s, seq) in sampler.next_batch(&mut srcs, u, &mut rng) {
                    tok[s] += seq.num_loss_tokens() as f64;
                }
                for s in 0..3 {
                    assert!((sampler.issued()[s] as f64 - sampler.cumulative_target()[s]).abs() <= 0.5 + 1e-9);
                }
            }
            let sum: f64 = tok.iter().sum();
            let tsum: f64 = target.iter().sum();
            for s in 0..3 {
                let got = tok[s] / sum;
                let want = target[s] / tsum;
                assert!((got - want).abs() < 0.02, "window {w} source {s}: {got} vs {want}");
                total[s] += tok[s];
            }
        }
        let sum: f64 = total.iter().sum();
        for (s, want) in [0.5, 0.25, 0.25].iter().enumerate() {
            assert!((total[s] / sum - want).abs() < 0.01, "source {s}: {}", total[s] / sum);
        }
        // Budget is met on average.
        assert!((sum / updates as f64 - 4096.0).abs() < 4096.0 * 0.02, "{}", sum / updates as f64);
    }

    #[test]
    fn cumulative_rounding_carries_fractions() {
        // 0.3 examples per update: 3 per 10 updates, never 0 or 1 everywhere.
        let mut s = MixtureSampler::new(1, 3.0);
        let n: usize = (0..10).map(|_| s.counts(&[1.0], &[10.0])[0]).sum();
        assert_eq!(n, 3);
        let n: usize = (0..1000).map(|_| s.counts(&[1.0], &[10.0])[0]).sum();
        assert_eq!(n, 300);
        assert_eq!(s.counts(&[0.0], &[10.0]), vec![0]);
    }
}
