//! Cross-entropy method: a derivative-free maximiser for a vector of reals.
//!
//! Each generation draws `population` vectors from independent Gaussians
//! (`mean`, `sd` per dimension), scores them, keeps the `elite` best, and
//! refits the Gaussians to the elite (sd floored at `sd_floor`). Nothing here
//! knows what is being optimised.
//!
//! The caller owns the two things that vary: randomness (a closure returning
//! uniform draws in [0, 1), so any generator works and runs are reproducible)
//! and evaluation (a closure that scores a whole population at once, so the
//! caller decides how to parallelise it). Pure std; compiles on wasm32.
//!
//! Determinism contract: per generation, samples are drawn sample by sample,
//! active dimension by active dimension, two uniforms per Gaussian (Box-Muller,
//! cosine branch); the elite are the best by reward, ties to the lower sample
//! index; the new mean and sd are the elite's per-dimension mean and population
//! standard deviation.

/// Settings of one optimisation.
#[derive(Debug, Clone, PartialEq)]
pub struct Cem {
    pub population: usize,
    pub elite: usize,
    pub generations: usize,
    /// Starting mean of every active dimension.
    pub init_mean: f64,
    /// Starting standard deviation of every active dimension.
    pub init_sd: f64,
    /// Lower bound on the standard deviation after each refit.
    pub sd_floor: f64,
}

/// What a generation produced, handed to the per-generation callback.
#[derive(Debug, Clone, Copy)]
pub struct Generation<'a> {
    /// 1-based generation number.
    pub generation: usize,
    /// Best reward in the population.
    pub best: f64,
    /// Mean reward of the population.
    pub mean_reward: f64,
    /// The mean after refitting to the elite (the current estimate).
    pub new_mean: &'a [f64],
}

/// One standard-normal draw from two uniforms (Box-Muller, cosine branch).
fn gauss(uniform: &mut impl FnMut() -> f32) -> f64 {
    let u1 = (uniform() as f64).max(1e-12);
    let u2 = uniform() as f64;
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

impl Cem {
    /// Maximise over `dim` dimensions and return the final mean.
    ///
    /// `active` (when given, length `dim`) switches dimensions off: an
    /// inactive dimension is 0 in every sample, in the returned mean and in
    /// `new_mean`, and consumes no random draws.
    ///
    /// `evaluate` receives the whole population and returns one reward per
    /// sample, in order. `on_generation` is called after each refit.
    pub fn maximise(
        &self,
        dim: usize,
        active: Option<&[bool]>,
        uniform: &mut impl FnMut() -> f32,
        mut evaluate: impl FnMut(&[Vec<f64>]) -> Vec<f64>,
        mut on_generation: impl FnMut(&Generation<'_>),
    ) -> Vec<f64> {
        if let Some(a) = active { assert_eq!(a.len(), dim, "active mask length must equal dim"); }
        assert!(self.population > 0 && self.elite > 0, "population and elite must be positive");
        let on = |j: usize| active.map_or(true, |a| a[j]);
        let (mut mean, mut sd) = (vec![0.0f64; dim], vec![0.0f64; dim]);
        for j in 0..dim { if on(j) { mean[j] = self.init_mean; sd[j] = self.init_sd; } }
        for g in 1..=self.generations {
            let samples: Vec<Vec<f64>> = (0..self.population)
                .map(|_| {
                    let mut s = vec![0.0; dim];
                    for j in 0..dim { if on(j) { s[j] = mean[j] + sd[j] * gauss(uniform); } }
                    s
                })
                .collect();
            let rw = evaluate(&samples);
            assert_eq!(rw.len(), samples.len(), "evaluate must return one reward per sample");
            let mut order: Vec<usize> = (0..self.population).collect();
            order.sort_by(|&a, &b| rw[b].total_cmp(&rw[a]).then(a.cmp(&b)));
            let el: Vec<&Vec<f64>> = order.iter().take(self.elite).map(|&i| &samples[i]).collect();
            for j in 0..dim {
                if !on(j) { continue; }
                let m = el.iter().map(|s| s[j]).sum::<f64>() / el.len() as f64;
                let v = el.iter().map(|s| (s[j] - m).powi(2)).sum::<f64>() / el.len() as f64;
                mean[j] = m;
                sd[j] = v.sqrt().max(self.sd_floor);
            }
            let (best, avg) = (rw[order[0]], rw.iter().sum::<f64>() / self.population as f64);
            on_generation(&Generation { generation: g, best, mean_reward: avg, new_mean: &mean });
        }
        mean
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small deterministic uniform stream (xorshift), values in [0, 1).
    fn stream(seed: u64) -> impl FnMut() -> f32 {
        let mut s = seed | 1;
        move || {
            s ^= s << 13; s ^= s >> 7; s ^= s << 17;
            ((s >> 40) as f32) / (1u64 << 24) as f32
        }
    }

    fn cem() -> Cem {
        Cem { population: 64, elite: 12, generations: 40, init_mean: 0.0, init_sd: 1.0, sd_floor: 0.05 }
    }

    fn quad(target: &[f64]) -> impl Fn(&[Vec<f64>]) -> Vec<f64> + '_ {
        move |pop| pop.iter().map(|s| -s.iter().zip(target).map(|(a, b)| (a - b).powi(2)).sum::<f64>()).collect()
    }

    #[test]
    fn maximises_a_concave_quadratic() {
        let target = [1.5, -2.0, 0.5];
        let mut u = stream(7);
        let mut gens = 0;
        let mut last_best = f64::NEG_INFINITY;
        let w = cem().maximise(3, None, &mut u, quad(&target), |g| {
            gens += 1;
            assert_eq!(g.generation, gens);
            assert_eq!(g.new_mean.len(), 3);
            last_best = g.best;
        });
        for (a, b) in w.iter().zip(&target) { assert!((a - b).abs() < 0.1, "{w:?}"); }
        assert_eq!(gens, 40);
        assert!(last_best > -0.05);
    }

    #[test]
    fn mask_leaves_inactive_dims_at_zero_and_draws_nothing_for_them() {
        let target = [1.0, 3.0, -1.0, 4.0];
        let active = [true, false, true, false];
        let mut draws = 0usize;
        let mut inner = stream(3);
        let mut u = || { draws += 1; inner() };
        let mut seen = Vec::new();
        let w = cem().maximise(4, Some(&active), &mut u, |pop| {
            for s in pop { assert_eq!((s[1], s[3]), (0.0, 0.0)); }
            seen.push(pop.len());
            quad(&target)(pop)
        }, |g| assert_eq!((g.new_mean[1], g.new_mean[3]), (0.0, 0.0)));
        assert_eq!((w[1], w[3]), (0.0, 0.0));
        assert!((w[0] - 1.0).abs() < 0.2 && (w[2] + 1.0).abs() < 0.2, "{w:?}");
        // two uniforms per Gaussian, two active dims, population 64, 40 generations
        assert_eq!(draws, 2 * 2 * 64 * 40);
        assert!(seen.iter().all(|&n| n == 64));
    }

    #[test]
    fn deterministic_given_the_same_uniform_stream() {
        let target = [0.3, -0.7];
        let run = |seed| cem().maximise(2, None, &mut stream(seed), quad(&target), |_| {});
        assert_eq!(run(11), run(11));
        assert_ne!(run(11), run(12));
    }

    #[test]
    fn elite_ties_go_to_the_lower_index() {
        // every reward equal: the elite are samples 0..elite, so the new mean is their mean
        let c = Cem { population: 4, elite: 2, generations: 1, init_mean: 0.0, init_sd: 1.0, sd_floor: 0.05 };
        let mut pop_seen = Vec::new();
        let w = c.maximise(1, None, &mut stream(5), |pop| { pop_seen = pop.to_vec(); vec![1.0; pop.len()] }, |_| {});
        assert_eq!(w[0], (pop_seen[0][0] + pop_seen[1][0]) / 2.0);
    }
}
