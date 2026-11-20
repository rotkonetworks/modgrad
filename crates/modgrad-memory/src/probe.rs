//! A linear softmax probe: `classes` linear read-outs (with a bias each) over
//! a feature vector, turned into class probabilities by a softmax.
//!
//! This is the parameters and the forward computation, plus the gradient of
//! the cross-entropy loss for one example. Everything that decides how the
//! parameters are fitted (batching, shuffling, optimiser, epochs, data) stays
//! with the caller, which owns [`SoftmaxProbe::weights_mut`]. Nothing here
//! knows what the classes mean.
//!
//! Layout: class `c` owns `weights[c * (din + 1) .. (c + 1) * (din + 1)]`;
//! the first `din` entries multiply the features, the last one is the bias.
//! Arithmetic is `f32` and the summation order is fixed (bias first, then the
//! features in order), so results are reproducible bit for bit.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SoftmaxProbe {
    din: usize,
    classes: usize,
    weights: Vec<f32>,
}

impl SoftmaxProbe {
    /// A probe with all parameters zero (every class equally likely).
    pub fn zeros(din: usize, classes: usize) -> Self {
        assert!(classes > 0, "a probe needs at least one class");
        SoftmaxProbe { din, classes, weights: vec![0.0; classes * (din + 1)] }
    }

    /// A probe with the given parameters (see the module docs for the layout).
    pub fn from_weights(din: usize, classes: usize, weights: Vec<f32>) -> Self {
        assert!(classes > 0, "a probe needs at least one class");
        assert_eq!(weights.len(), classes * (din + 1), "weights must hold classes * (din + 1) values");
        SoftmaxProbe { din, classes, weights }
    }

    pub fn din(&self) -> usize { self.din }
    pub fn classes(&self) -> usize { self.classes }
    /// Number of parameters: `classes * (din + 1)`.
    pub fn n_params(&self) -> usize { self.weights.len() }
    pub fn weights(&self) -> &[f32] { &self.weights }
    pub fn weights_mut(&mut self) -> &mut [f32] { &mut self.weights }

    /// One raw score per class: `bias + w . x`. `x` must hold `din` values.
    pub fn logits(&self, x: &[f32]) -> Vec<f32> {
        assert_eq!(x.len(), self.din, "feature length must equal din");
        let d = self.din;
        (0..self.classes)
            .map(|c| {
                let w = &self.weights[c * (d + 1)..(c + 1) * (d + 1)];
                w[d] + x.iter().zip(w).map(|(a, b)| a * b).sum::<f32>()
            })
            .collect()
    }

    /// Class probabilities (softmax of [`logits`](Self::logits), max-shifted).
    pub fn probabilities(&self, x: &[f32]) -> Vec<f32> {
        softmax(&self.logits(x))
    }

    /// The class with the highest score; ties go to the lower index.
    pub fn predict(&self, x: &[f32]) -> usize {
        let z = self.logits(x);
        (0..self.classes).max_by(|&a, &b| z[a].total_cmp(&z[b]).then(b.cmp(&a))).expect("at least one class")
    }

    /// Add to `grad` the gradient of this example's cross-entropy loss with
    /// respect to the parameters, divided by `batch_len` (so summing over a
    /// batch of that size gives the mean gradient). `grad` has the layout of
    /// [`weights`](Self::weights).
    pub fn accumulate_gradient(&self, x: &[f32], label: usize, batch_len: usize, grad: &mut [f32]) {
        assert!(label < self.classes, "label out of range");
        assert_eq!(grad.len(), self.weights.len(), "gradient must have one slot per parameter");
        let din = self.din;
        let p = self.probabilities(x);
        for c in 0..self.classes {
            let d = (p[c] - (c == label) as u8 as f32) / batch_len as f32;
            let gw = &mut grad[c * (din + 1)..(c + 1) * (din + 1)];
            for (gj, xj) in gw.iter_mut().zip(x) { *gj += d * xj; }
            gw[din] += d;
        }
    }
}

/// Softmax of `z`, shifted by its maximum.
pub fn softmax(z: &[f32]) -> Vec<f32> {
    let mx = z.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f32> = z.iter().map(|a| (a - mx).exp()).collect();
    let s: f32 = e.iter().sum();
    e.iter().map(|v| v / s).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_probe_is_uniform_and_ties_go_to_the_lowest_class() {
        let p = SoftmaxProbe::zeros(3, 4);
        assert_eq!(p.n_params(), 16);
        let x = [1.0, -2.0, 0.5];
        assert_eq!(p.logits(&x), vec![0.0; 4]);
        for v in p.probabilities(&x) { assert!((v - 0.25).abs() < 1e-7); }
        assert_eq!(p.predict(&x), 0);
    }

    #[test]
    fn logits_are_bias_plus_dot_product() {
        // class 0: w = [1, 2], b = 0.5 ; class 1: w = [-1, 0], b = 2
        let p = SoftmaxProbe::from_weights(2, 2, vec![1.0, 2.0, 0.5, -1.0, 0.0, 2.0]);
        assert_eq!(p.logits(&[3.0, 4.0]), vec![11.5, -1.0]);
        assert_eq!(p.predict(&[3.0, 4.0]), 0);
        assert_eq!(p.predict(&[-3.0, 0.0]), 1);
    }

    #[test]
    fn probabilities_sum_to_one_and_survive_large_logits() {
        let p = SoftmaxProbe::from_weights(1, 3, vec![100.0, 0.0, -100.0, 0.0, 0.0, 0.0]);
        let pr = p.probabilities(&[50.0]);
        assert!(pr.iter().all(|v| v.is_finite()));
        assert!((pr.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn gradient_matches_finite_differences() {
        let w: Vec<f32> = (0..9).map(|i| (i as f32 * 0.37).sin() * 0.5).collect();
        let p = SoftmaxProbe::from_weights(2, 3, w.clone());
        let (x, y) = ([0.7f32, -1.3], 2usize);
        let mut g = vec![0.0; 9];
        p.accumulate_gradient(&x, y, 1, &mut g);
        let loss = |w: &[f32]| -> f64 { -(SoftmaxProbe::from_weights(2, 3, w.to_vec()).probabilities(&x)[y] as f64).ln() };
        for k in 0..9 {
            let (mut a, mut b) = (w.clone(), w.clone());
            a[k] += 1e-2; b[k] -= 1e-2;
            let fd = (loss(&a) - loss(&b)) / 2e-2;
            assert!((fd - g[k] as f64).abs() < 2e-3, "param {k}: fd {fd} vs {}", g[k]);
        }
    }

    #[test]
    fn gradient_is_divided_by_the_batch_size_and_accumulates() {
        let p = SoftmaxProbe::zeros(2, 3);
        let (mut g1, mut g4) = (vec![0.0; 9], vec![0.0; 9]);
        p.accumulate_gradient(&[1.0, 2.0], 1, 1, &mut g1);
        p.accumulate_gradient(&[1.0, 2.0], 1, 4, &mut g4);
        for (a, b) in g1.iter().zip(&g4) { assert!((a / 4.0 - b).abs() < 1e-7); }
        p.accumulate_gradient(&[1.0, 2.0], 1, 4, &mut g4);
        for (a, b) in g1.iter().zip(&g4) { assert!((a / 2.0 - b).abs() < 1e-7); }
    }

    #[test]
    fn a_plain_gradient_descent_loop_separates_toy_classes() {
        let xs: Vec<[f32; 3]> = (0..30).map(|i| { let mut v = [0.0; 3]; v[i % 3] = 1.0; v }).collect();
        let mut p = SoftmaxProbe::zeros(3, 3);
        for _ in 0..200 {
            let mut g = vec![0.0; p.n_params()];
            for (i, x) in xs.iter().enumerate() { p.accumulate_gradient(x, i % 3, xs.len(), &mut g); }
            for (w, gk) in p.weights_mut().iter_mut().zip(&g) { *w -= 1.0 * gk; }
        }
        assert!(xs.iter().enumerate().all(|(i, x)| p.predict(x) == i % 3));
    }

    #[test]
    fn serde_round_trip() {
        let p = SoftmaxProbe::from_weights(2, 2, vec![1.0, 2.0, 0.5, -1.0, 0.0, 2.0]);
        let bytes = bincode::serialize(&p).unwrap();
        let q: SoftmaxProbe = bincode::deserialize(&bytes).unwrap();
        assert_eq!(p, q);
    }
}
