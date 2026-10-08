//! Gated-delta test-time memory (Family B) — the learned, differentiable
//! counterpart to the hand-tuned `episodic`/`hippocampus` stores.
//!
//! The write **is** an optimizer step. Per tick, on the activated state `x_t`:
//!
//! ```text
//! k_t = W_k x_t   q_t = W_q x_t   v_t = W_v x_t
//! β_t = σ(w_β·x_t)   α_t = σ(w_α·x_t)   g_t = σ(w_g·x_t)
//! err_t = v_t − α_t·S_{t-1} k_t                    # surprise = −∇ of ½‖S̃ k − v‖², S̃ = α_t S_{t-1}
//! S_t = α_t·S_{t-1} + β_t·(err_t k_tᵀ)             # gated delta write
//!     = α_t·S_{t-1}(I − β_t k_t k_tᵀ) + β_t v_t k_tᵀ   (Gated DeltaNet form)
//! o_t = g_t·(S_t q_t)                              # read, primed by g_t
//! ```
//!
//! Decay first, then a delta-rule step on the decayed state. Along `k`
//! (`κ = k_tᵀk_t`) the residual after the write is `(1 − β_t κ)·err_t`, so the
//! write never overshoots while `β_t κ ≤ 1`, whatever `α_t` is (always, for
//! unit-norm keys, since `β_t < 1`).
//!
//! `β_t` is the write strength (step size on the recall-loss gradient), `α_t`
//! is learned forgetting (weight decay), `g_t` is the priming gate (the
//! trigger-miss knob). All six projections are learned; `S` is the test-time
//! state, reset per sequence, with gradients flowing **through** it across
//! ticks (BPTT for free on the tape).
//!
//! This is the Phase-1 reference on the `modgrad-autograd` tape — the smallest
//! thing that locks the mechanism with a finite-difference gradcheck. The
//! device-side `Tensor<D>` port (with a `step()`-style `TestTimeMemory` trait)
//! and the CTM tick-loop wiring are Phase 2. See `LEARNED_WRITE_DESIGN.md`.

use modgrad_autograd::{Grads, Tape, Tensor, Var};

/// Row-major tensor from owned data (fields are public across the workspace).
fn t(data: Vec<f32>, rows: usize, cols: usize) -> Tensor {
    debug_assert_eq!(data.len(), rows * cols);
    Tensor { data, rows, cols }
}

/// Learned parameters of the gated-delta memory. `S` (the fast weight) is not
/// stored here — it lives on the tape per sequence and resets between them.
#[derive(Clone, Debug)]
pub struct GatedDeltaMemory {
    /// Input (activated-state) dimension.
    pub d_model: usize,
    /// Memory key/value dimension (`d_k == d_v == d`).
    pub d: usize,
    /// Projections, row-major: `W_k/W_q/W_v` are `[d, d_model]`.
    pub wk: Vec<f32>,
    pub wq: Vec<f32>,
    pub wv: Vec<f32>,
    /// Gate weights `[1, d_model]` (β write, α forget, g priming).
    pub wb: Vec<f32>,
    pub wa: Vec<f32>,
    pub wg: Vec<f32>,
}

/// Tape handles produced by [`GatedDeltaMemory::record`]: the per-tick read-outs
/// and surprises, plus the six parameter leaves (for reading back gradients).
pub struct Recorded {
    /// `o_t = g_t·(S_t q_t)`, one `[d,1]` per tick.
    pub outs: Vec<Var>,
    /// `err_t = v_t − α_t·S_{t-1} k_t`, one `[d,1]` per tick (the surprise signal).
    pub errs: Vec<Var>,
    pub wk: Var,
    pub wq: Var,
    pub wv: Var,
    pub wb: Var,
    pub wa: Var,
    pub wg: Var,
}

impl GatedDeltaMemory {
    /// Deterministic small init (no RNG/clock — reproducible across runs).
    pub fn new_seeded(d_model: usize, d: usize) -> Self {
        // Tiny index hash in [-0.15, 0.15]; gates start near zero (β,α,g ≈ 0.5).
        let h = |i: usize, salt: usize| -> f32 {
            let v = ((i * 9301 + salt * 49297) % 233280) as f32 / 233280.0;
            (v - 0.5) * 0.3
        };
        Self {
            d_model,
            d,
            wk: (0..d * d_model).map(|i| h(i, 1)).collect(),
            wq: (0..d * d_model).map(|i| h(i, 2)).collect(),
            wv: (0..d * d_model).map(|i| h(i, 3)).collect(),
            wb: (0..d_model).map(|i| h(i, 4)).collect(),
            wa: (0..d_model).map(|i| h(i, 5)).collect(),
            wg: (0..d_model).map(|i| h(i, 6)).collect(),
        }
    }

    /// Record the full unrolled recurrence over `ticks` steps of `xs`
    /// (`[ticks × d_model]`, row-major) onto `tape`. `S_0 = 0`.
    pub fn record(&self, tape: &mut Tape, xs: &[f32], ticks: usize) -> Recorded {
        let (dm, d) = (self.d_model, self.d);
        assert_eq!(xs.len(), ticks * dm, "xs must be [ticks × d_model]");

        let wk = tape.leaf(t(self.wk.clone(), d, dm));
        let wq = tape.leaf(t(self.wq.clone(), d, dm));
        let wv = tape.leaf(t(self.wv.clone(), d, dm));
        let wb = tape.leaf(t(self.wb.clone(), 1, dm));
        let wa = tape.leaf(t(self.wa.clone(), 1, dm));
        let wg = tape.leaf(t(self.wg.clone(), 1, dm));

        let mut s = tape.leaf(t(vec![0.0; d * d], d, d)); // S_0
        let mut outs = Vec::with_capacity(ticks);
        let mut errs = Vec::with_capacity(ticks);

        for step in 0..ticks {
            let x = tape.leaf(t(xs[step * dm..(step + 1) * dm].to_vec(), dm, 1)); // [dm,1]
            let k = tape.matmul(wk, x); // [d,1]
            let q = tape.matmul(wq, x); // [d,1]
            let v = tape.matmul(wv, x); // [d,1]

            // Scalar gates [1,1] = σ([1,dm]·[dm,1]).
            let beta = {
                let z = tape.matmul(wb, x);
                tape.sigmoid(z)
            };
            let alpha = {
                let z = tape.matmul(wa, x);
                tape.sigmoid(z)
            };
            let gate = {
                let z = tape.matmul(wg, x);
                tape.sigmoid(z)
            };

            // Surprise on the decayed state: err = v − α·S_{t-1} k.
            let sk = tape.matmul(s, k); // [d,1]
            let ask = tape.broadcast_scalar_mul(sk, alpha);
            let err = tape.sub(v, ask); // [d,1]

            // Gated-delta write: S_t = α·S_{t-1} + β·(err kᵀ)
            //                        = α·S_{t-1}(I − β k kᵀ) + β v kᵀ.
            let kt = tape.transpose(k); // [1,d]
            let outer = tape.matmul(err, kt); // [d,d]
            let write = tape.broadcast_scalar_mul(outer, beta);
            let decayed = tape.broadcast_scalar_mul(s, alpha);
            s = tape.add(decayed, write); // S_t

            // Read, primed by g_t: o = g·(S_t q).
            let sq = tape.matmul(s, q); // [d,1]
            let o = tape.broadcast_scalar_mul(sq, gate);

            outs.push(o);
            errs.push(err);
        }

        Recorded { outs, errs, wk, wq, wv, wb, wa, wg }
    }

    /// Sum of all read-out elements — a scalar surrogate loss for gradchecking.
    fn sum_outs(tape: &mut Tape, outs: &[Var]) -> Var {
        let mut acc = tape.sum(outs[0]);
        for &o in &outs[1..] {
            let s = tape.sum(o);
            acc = tape.add(acc, s);
        }
        acc
    }

    /// Forward-only value of the surrogate loss `Σ o_t` (fresh tape).
    pub fn loss_total(&self, xs: &[f32], ticks: usize) -> f32 {
        let mut tape = Tape::new();
        let r = self.record(&mut tape, xs, ticks);
        let total = Self::sum_outs(&mut tape, &r.outs);
        tape.val(total).data[0]
    }

    /// Analytic gradient of `Σ o_t` w.r.t. every leaf (fresh tape). Returns the
    /// recorded handles alongside, so callers index grads by parameter.
    pub fn grads(&self, xs: &[f32], ticks: usize) -> (Recorded, Grads) {
        let mut tape = Tape::new();
        let r = self.record(&mut tape, xs, ticks);
        let total = Self::sum_outs(&mut tape, &r.outs);
        let g = tape.backward(total);
        (r, g)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Lock the mechanism: the tape's analytic `∂(Σ o_t)/∂θ` matches central
    /// finite differences, through the whole unrolled gated-delta recurrence,
    /// for a linear projection (`W_v`) and a gate (`w_β`, through σ + the
    /// scalar-broadcast write). If this holds, backward is wired correctly.
    #[test]
    fn gated_delta_fd_gradcheck() {
        let (dm, d, ticks) = (3usize, 4usize, 4usize);
        let mem = GatedDeltaMemory::new_seeded(dm, d);
        let xs: Vec<f32> = (0..ticks * dm).map(|i| ((i * 3 % 7) as f32 - 3.0) * 0.2).collect();

        let (r, g) = mem.grads(&xs, ticks);
        const EPS: f32 = 1e-3;

        // (param name, analytic grad, mutable accessor into a clone)
        let checks: [(&str, Vec<f32>); 2] =
            [("wv", g.get(r.wv).data.clone()), ("wb", g.get(r.wb).data.clone())];

        for (name, analytic) in checks {
            let n = analytic.len();
            for &idx in &[0usize, n / 2, n - 1] {
                let mut mp = mem.clone();
                let mut mm = mem.clone();
                match name {
                    "wv" => {
                        mp.wv[idx] += EPS;
                        mm.wv[idx] -= EPS;
                    }
                    "wb" => {
                        mp.wb[idx] += EPS;
                        mm.wb[idx] -= EPS;
                    }
                    _ => unreachable!(),
                }
                let fd = (mp.loss_total(&xs, ticks) - mm.loss_total(&xs, ticks)) / (2.0 * EPS);
                let a = analytic[idx];
                let abs = (fd - a).abs();
                let rel = abs / fd.abs().max(a.abs()).max(1e-4);
                assert!(
                    rel < 1e-2 || abs < 1e-3,
                    "{name}[{idx}]: analytic={a} fd={fd} rel={rel} abs={abs}"
                );
            }
        }
    }

    /// The property the whole layer exists for: within a sequence, the write
    /// **reduces recall loss**. Feed the same observation every tick; the
    /// surprise `‖err_t‖²` must fall monotonically as the association is
    /// written into `S`. Identity projections (q=k=v=x) give `βκ ≈ 0.74`, under
    /// the no-overshoot bound `βκ ≤ 1`; high α (slow forget) keeps the floor
    /// low (`err_∞ = (1−α)/(1−α+αβκ)·v`, ≈ 4% of `v` here), so the decrease
    /// is clean and large — a direct check that "surprise = gradient, write =
    /// step" actually descends the recall loss.
    #[test]
    fn recall_improves_within_sequence() {
        let dim = 4usize;
        let ticks = 6usize;
        let ident: Vec<f32> = (0..dim * dim)
            .map(|i| if i / dim == i % dim { 1.0 } else { 0.0 })
            .collect();
        let mem = GatedDeltaMemory {
            d_model: dim,
            d: dim,
            wk: ident.clone(),
            wq: ident.clone(),
            wv: ident.clone(),
            wb: vec![1.0; dim],  // β ≈ 0.86 at this x
            wa: vec![2.0; dim],  // α ≈ 0.97 → slow forget, low error floor
            wg: vec![0.0; dim],  // g = 0.5 (irrelevant to err)
        };

        let x0 = [0.6f32, 0.5, 0.4, 0.3];
        let xs: Vec<f32> = (0..ticks).flat_map(|_| x0.iter().copied()).collect();

        let mut tape = Tape::new();
        let r = mem.record(&mut tape, &xs, ticks);
        let norm2 = |v: Var| -> f32 { tape.val(v).data.iter().map(|e| e * e).sum() };

        // Strictly non-increasing surprise across ticks.
        for w in 1..ticks {
            let prev = norm2(r.errs[w - 1]);
            let cur = norm2(r.errs[w]);
            assert!(cur <= prev + 1e-6, "surprise rose at tick {w}: prev={prev} cur={cur}");
        }
        // And a substantial total reduction (memory actually learned the assoc).
        let first = norm2(r.errs[0]);
        let last = norm2(r.errs[ticks - 1]);
        assert!(last < 0.5 * first, "surprise should at least halve: first={first} last={last}");
    }
}
