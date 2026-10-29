//! Routed slot memory — a sparse-write sibling of [`crate::gated_delta`].
//!
//! The state is `M` slots of a key and a value. Each tick a router picks
//! the top-K slots, and only those decay and take the new write; every
//! other slot is left exactly as it was (Raven, Afzal, Bick et al. 2026,
//! "High-Recall Sequence Modeling with Sparse Memory Routing", eq. 18–20):
//!
//! ```text
//! m_t = σ(W_r x_t + n_t)                        # n_t: Gumbel noise in training, else 0
//! g_t = m_t on its top-K entries, 0 elsewhere
//! r_t = g_t / (α_norm · Σ g_t)                  # write intensity per slot
//! a_t = −softplus(w_a·x_t) · e^Δ                # forgetting rate (< 0)
//! S^k_t = e^{a_t r_t} ⊙ S^k_{t-1} + (1 − e^{a_t r_t}) k_tᵀ
//! S^v_t = e^{a_t r_t} ⊙ S^v_{t-1} + (1 − e^{a_t r_t}) v_tᵀ
//! o_t = σ(W_g x_t) ⊙ (S^v_t)ᵀ softmax(S^k_t q_t)
//! ```
//!
//! `gated_delta` writes densely: every tick touches the whole state, so
//! stored associations interfere. Here a slot changes only when the router
//! picks it, so content routed to its own slot persists until the router
//! chooses that slot again. The top-K selection is piecewise constant and
//! carries no gradient; the router learns through the selected slots'
//! intensities `r_t`. Like `gated_delta`, `S` lives on the tape per
//! sequence, reset between sequences.

use modgrad_autograd::{Grads, Tape, Tensor, Var};

/// Row-major tensor from owned data (fields are public across the workspace).
fn t(data: Vec<f32>, rows: usize, cols: usize) -> Tensor {
    debug_assert_eq!(data.len(), rows * cols);
    Tensor { data, rows, cols }
}

/// Learned parameters of the routed slot memory. The slot states are not
/// stored here — they live on the tape per sequence.
#[derive(Clone, Debug)]
pub struct RoutedSlotMemory {
    /// Input (activated-state) dimension.
    pub d_model: usize,
    /// Key/value dimension per slot.
    pub d: usize,
    /// Number of slots `M`.
    pub slots: usize,
    /// Slots written per tick `K` (`K == M` is a dense write).
    pub top_k: usize,
    /// Router normaliser `α_norm` (the paper uses 1 at 400M, 4 at 800M).
    pub alpha_norm: f32,
    /// Projections, row-major: `W_k/W_q/W_v/W_g` are `[d, d_model]`,
    /// `W_r` is `[slots, d_model]`.
    pub wk: Vec<f32>,
    pub wq: Vec<f32>,
    pub wv: Vec<f32>,
    pub wg: Vec<f32>,
    pub wr: Vec<f32>,
    /// Decay weights `[1, d_model]` and the log-scale `Δ`.
    pub wa: Vec<f32>,
    pub delta: f32,
}

/// Tape handles produced by [`RoutedSlotMemory::record`].
pub struct Recorded {
    /// `o_t`, one `[d,1]` per tick.
    pub outs: Vec<Var>,
    /// Write intensities `r_t` per tick (`[slots]`, zero off the top-K) —
    /// host values, for effective-sequence-length analysis.
    pub routes: Vec<Vec<f32>>,
    /// Slot states after the last tick, `[slots, d]`.
    pub keys: Var,
    pub values: Var,
    pub wk: Var,
    pub wq: Var,
    pub wv: Var,
    pub wg: Var,
    pub wr: Var,
    pub wa: Var,
    pub delta: Var,
}

/// A Gumbel(0, 1) sample from a uniform `u ∈ (0, 1)`.
pub fn gumbel(u: f32) -> f32 {
    let u = u.clamp(1e-7, 1.0 - 1e-7);
    -(-u.ln()).ln()
}

/// Indices of the `k` largest entries, ties to the lower index.
fn top_k_mask(scores: &[f32], k: usize) -> Vec<f32> {
    let mut idx: Vec<usize> = (0..scores.len()).collect();
    idx.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    let mut mask = vec![0.0; scores.len()];
    for &i in &idx[..k] { mask[i] = 1.0; }
    mask
}

impl RoutedSlotMemory {
    /// Deterministic small init (no RNG/clock — reproducible across runs).
    pub fn new_seeded(d_model: usize, d: usize, slots: usize, top_k: usize) -> Self {
        assert!(top_k >= 1 && top_k <= slots, "RoutedSlotMemory: need 1 ≤ top_k ≤ slots");
        let h = |i: usize, salt: usize| -> f32 {
            let v = ((i * 9301 + salt * 49297) % 233280) as f32 / 233280.0;
            (v - 0.5) * 0.3
        };
        Self {
            d_model, d, slots, top_k,
            alpha_norm: 1.0,
            wk: (0..d * d_model).map(|i| h(i, 1)).collect(),
            wq: (0..d * d_model).map(|i| h(i, 2)).collect(),
            wv: (0..d * d_model).map(|i| h(i, 3)).collect(),
            wg: (0..d * d_model).map(|i| h(i, 4)).collect(),
            wr: (0..slots * d_model).map(|i| h(i, 5)).collect(),
            wa: (0..d_model).map(|i| h(i, 6)).collect(),
            delta: 0.0,
        }
    }

    /// Record the unrolled recurrence over `ticks` steps of `xs`
    /// (`[ticks × d_model]`) onto `tape`; slots start at zero. `noise`, if
    /// given, is `[ticks × slots]` added to the router logits (Gumbel
    /// samples in training, see [`gumbel`]); pass `None` at inference.
    pub fn record(&self, tape: &mut Tape, xs: &[f32], ticks: usize, noise: Option<&[f32]>) -> Recorded {
        let (dm, d, m) = (self.d_model, self.d, self.slots);
        assert_eq!(xs.len(), ticks * dm, "xs must be [ticks × d_model]");
        if let Some(n) = noise { assert_eq!(n.len(), ticks * m, "noise must be [ticks × slots]"); }

        let wk = tape.leaf(t(self.wk.clone(), d, dm));
        let wq = tape.leaf(t(self.wq.clone(), d, dm));
        let wv = tape.leaf(t(self.wv.clone(), d, dm));
        let wg = tape.leaf(t(self.wg.clone(), d, dm));
        let wr = tape.leaf(t(self.wr.clone(), m, dm));
        let wa = tape.leaf(t(self.wa.clone(), 1, dm));
        let delta = tape.leaf(t(vec![self.delta], 1, 1));
        let ones_d = tape.leaf(t(vec![1.0; d], 1, d)); // broadcasts [m,1] across columns
        let ones_m = tape.leaf(t(vec![1.0; m], m, 1));

        let mut sk = tape.leaf(t(vec![0.0; m * d], m, d));
        let mut sv = tape.leaf(t(vec![0.0; m * d], m, d));
        let mut outs = Vec::with_capacity(ticks);
        let mut routes = Vec::with_capacity(ticks);

        // e^Δ, constant across ticks.
        let neg_delta = tape.scalar_mul(delta, -1.0);
        let exp_delta = tape.exp_neg_clamp(neg_delta, -30.0, 30.0);

        for step in 0..ticks {
            let x = tape.leaf(t(xs[step * dm..(step + 1) * dm].to_vec(), dm, 1));
            let k = tape.matmul(wk, x); // [d,1]
            let q = tape.matmul(wq, x);
            let v = tape.matmul(wv, x);

            // Router: σ of (noisy) logits, top-K kept, normalised.
            let logits = tape.matmul(wr, x); // [m,1]
            let logits = match noise {
                Some(n) => {
                    let nz = tape.leaf(t(n[step * m..(step + 1) * m].to_vec(), m, 1));
                    tape.add(logits, nz)
                }
                None => logits,
            };
            let scores = tape.sigmoid(logits);
            let mask = top_k_mask(&tape.val(scores).data, self.top_k);
            let mask = tape.leaf(t(mask, m, 1));
            let g = tape.mul(scores, mask);
            let total = tape.sum(g);
            let inv = tape.recip(total);
            let inv = tape.scalar_mul(inv, 1.0 / self.alpha_norm);
            let r = tape.broadcast_scalar_mul(g, inv); // [m,1]
            routes.push(tape.val(r).data.clone());

            // keep = e^{a r} with a = −softplus(w_a·x)·e^Δ, so keep = e^{−(z r)}, z > 0.
            let za = tape.matmul(wa, x);
            let za = tape.softplus(za);
            let z = tape.mul(za, exp_delta); // [1,1]
            let zr = tape.broadcast_scalar_mul(r, z);
            let keep = tape.exp_neg_clamp(zr, -1.0, 60.0); // [m,1]
            let write = tape.sub(ones_m, keep);

            let keep_md = tape.matmul(keep, ones_d); // [m,d]
            let kt = tape.transpose(k);
            let vt = tape.transpose(v);
            let kept_k = tape.mul(sk, keep_md);
            let new_k = tape.matmul(write, kt);
            sk = tape.add(kept_k, new_k);
            let kept_v = tape.mul(sv, keep_md);
            let new_v = tape.matmul(write, vt);
            sv = tape.add(kept_v, new_v);

            // Read: softmax over slots of S^k q, then gate.
            let sc = tape.matmul(sk, q); // [m,1]
            let sc = tape.transpose(sc); // [1,m]
            let p = tape.softmax_rows(sc);
            let p = tape.transpose(p); // [m,1]
            let svt = tape.transpose(sv); // [d,m]
            let read = tape.matmul(svt, p); // [d,1]
            let gz = tape.matmul(wg, x);
            let gate = tape.sigmoid(gz);
            outs.push(tape.mul(read, gate));
        }

        Recorded { outs, routes, keys: sk, values: sv, wk, wq, wv, wg, wr, wa, delta }
    }

    /// Ticks each slot was written, from [`Recorded::routes`] (the paper's
    /// effective sequence length per slot).
    pub fn effective_lengths(routes: &[Vec<f32>]) -> Vec<usize> {
        let m = routes.first().map_or(0, |r| r.len());
        (0..m).map(|i| routes.iter().filter(|r| r[i] != 0.0).count()).collect()
    }

    fn sum_outs(tape: &mut Tape, outs: &[Var]) -> Var {
        let mut acc = tape.sum(outs[0]);
        for &o in &outs[1..] {
            let s = tape.sum(o);
            acc = tape.add(acc, s);
        }
        acc
    }

    /// Forward-only value of the surrogate loss `Σ o_t` (fresh tape).
    pub fn loss_total(&self, xs: &[f32], ticks: usize, noise: Option<&[f32]>) -> f32 {
        let mut tape = Tape::new();
        let r = self.record(&mut tape, xs, ticks, noise);
        let total = Self::sum_outs(&mut tape, &r.outs);
        tape.val(total).data[0]
    }

    /// Analytic gradient of `Σ o_t` w.r.t. every leaf (fresh tape).
    pub fn grads(&self, xs: &[f32], ticks: usize, noise: Option<&[f32]>) -> (Recorded, Grads) {
        let mut tape = Tape::new();
        let r = self.record(&mut tape, xs, ticks, noise);
        let total = Self::sum_outs(&mut tape, &r.outs);
        let g = tape.backward(total);
        (r, g)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn inputs(ticks: usize, dm: usize) -> Vec<f32> {
        (0..ticks * dm).map(|i| ((i * 5 % 11) as f32 - 5.0) * 0.2).collect()
    }

    /// The tape's `∂(Σ o_t)/∂θ` matches central differences through the
    /// routed recurrence, for every parameter group. The inputs keep the
    /// router's top-K away from ties, so ±EPS never flips a selection.
    #[test]
    fn routed_slots_fd_gradcheck() {
        let (dm, d, m, k, ticks) = (3usize, 4usize, 5usize, 2usize, 5usize);
        let mut mem = RoutedSlotMemory::new_seeded(dm, d, m, k);
        // Fast decay and large inputs so the router's intensities move the
        // output enough to check against a tight floor.
        mem.delta = 1.5;
        mem.wr.iter_mut().for_each(|w| *w *= 8.0);
        let xs: Vec<f32> = inputs(ticks, dm).iter().map(|x| x * 3.0).collect();
        let noise: Vec<f32> = (0..ticks * m).map(|i| gumbel(((i * 7 % 13) as f32 + 0.5) / 13.0)).collect();
        let (r, g) = mem.grads(&xs, ticks, Some(&noise));
        const EPS: f32 = 1e-3;

        let groups = ["wk", "wq", "wv", "wg", "wr", "wa", "delta"];
        for name in groups {
            let analytic = match name {
                "wk" => g.get(r.wk), "wq" => g.get(r.wq), "wv" => g.get(r.wv),
                "wg" => g.get(r.wg), "wr" => g.get(r.wr), "wa" => g.get(r.wa),
                _ => g.get(r.delta),
            }.data.clone();
            let n = analytic.len();
            for &idx in &[0usize, n / 2, n - 1] {
                let bump = |mem: &mut RoutedSlotMemory, e: f32| match name {
                    "wk" => mem.wk[idx] += e, "wq" => mem.wq[idx] += e, "wv" => mem.wv[idx] += e,
                    "wg" => mem.wg[idx] += e, "wr" => mem.wr[idx] += e, "wa" => mem.wa[idx] += e,
                    _ => mem.delta += e,
                };
                let (mut mp, mut mm) = (mem.clone(), mem.clone());
                bump(&mut mp, EPS);
                bump(&mut mm, -EPS);
                let fd = (mp.loss_total(&xs, ticks, Some(&noise)) - mm.loss_total(&xs, ticks, Some(&noise))) / (2.0 * EPS);
                let a = analytic[idx];
                let abs = (fd - a).abs();
                let rel = abs / fd.abs().max(a.abs()).max(1e-4);
                assert!(rel < 2e-2 || abs < 2e-5, "{name}[{idx}]: analytic={a} fd={fd} rel={rel}");
            }
        }
    }

    /// A slot the router does not pick is left bit-for-bit unchanged.
    #[test]
    fn unselected_slots_are_frozen() {
        let (dm, d, m, ticks) = (3usize, 4usize, 6usize, 6usize);
        let mem = RoutedSlotMemory::new_seeded(dm, d, m, 1);
        let xs = inputs(ticks, dm);
        for upto in 1..ticks {
            let mut a = Tape::new();
            let ra = mem.record(&mut a, &xs[..upto * dm], upto, None);
            let mut b = Tape::new();
            let rb = mem.record(&mut b, &xs[..(upto + 1) * dm], upto + 1, None);
            let picked = rb.routes[upto].iter().position(|&w| w != 0.0).unwrap();
            assert_eq!(rb.routes[upto].iter().filter(|&&w| w != 0.0).count(), 1);
            let (ka, kb) = (&a.val(ra.keys).data, &b.val(rb.keys).data);
            let (va, vb) = (&a.val(ra.values).data, &b.val(rb.values).data);
            for s in (0..m).filter(|&s| s != picked) {
                assert_eq!(ka[s * d..(s + 1) * d], kb[s * d..(s + 1) * d], "tick {upto}: key slot {s} moved");
                assert_eq!(va[s * d..(s + 1) * d], vb[s * d..(s + 1) * d], "tick {upto}: value slot {s} moved");
            }
        }
    }

    /// The point of routing: a needle sent to its own slot survives a long
    /// run of filler when writes are sparse (K = 1), and is diluted when
    /// every slot is written each tick (K = M).
    #[test]
    fn sparse_routing_keeps_the_needle() {
        // Features: [needle, filler_a, filler_b, payload_0, payload_1].
        let (dm, d, m) = (5usize, 2usize, 4usize);
        let mut mem = RoutedSlotMemory::new_seeded(dm, d, m, 1);
        let zero = |n: usize| vec![0.0f32; n];
        // Keys: needle and filler point different ways; query = needle direction.
        mem.wk = zero(d * dm);
        mem.wk[0] = 4.0;            // k[0] ← needle
        mem.wk[dm + 1] = 4.0;       // k[1] ← filler_a
        mem.wk[dm + 2] = 4.0;       // k[1] ← filler_b
        mem.wq = zero(d * dm);
        mem.wq[0] = 4.0;            // q[0] ← needle (the cue)
        mem.wv = zero(d * dm);
        mem.wv[3] = 1.0;            // v[0] ← payload_0
        mem.wv[dm + 4] = 1.0;       // v[1] ← payload_1
        mem.wg = zero(d * dm);      // gate 0.5 everywhere
        // Router: the needle to slot 0, filler to slots 1–3, never slot 0.
        mem.wr = zero(m * dm);
        mem.wr[0] = 6.0;
        for s in 1..m { mem.wr[s * dm + 1] = 3.0 + s as f32; mem.wr[s * dm + 2] = 6.0 - s as f32; }
        mem.wa = zero(dm);
        mem.delta = 1.0;            // fast forgetting where written

        let mut xs = vec![1.0, 0.0, 0.0, 1.0, 0.0]; // needle carries payload (1, 0)
        let filler = 40;
        for i in 0..filler {
            let (a, b) = if i % 2 == 0 { (1.0, 0.0) } else { (0.0, 1.0) };
            xs.extend_from_slice(&[0.0, a, b, 0.0, 1.0]); // filler payload (0, 1)
        }
        xs.extend_from_slice(&[1.0, 0.0, 0.0, 0.0, 0.0]); // cue: the needle's key, no payload
        let ticks = filler + 2;

        let recall = |mem: &RoutedSlotMemory| -> f32 {
            let mut tape = Tape::new();
            let r = mem.record(&mut tape, &xs, ticks, None);
            let o = &tape.val(*r.outs.last().unwrap()).data;
            o[0] / (o[0].abs() + o[1].abs()) // share of the read that is the needle's payload
        };
        let sparse = recall(&mem);
        let mut dense = mem.clone();
        dense.top_k = m;
        let dense = recall(&dense);
        assert!(sparse > 0.9, "sparse routing lost the needle: {sparse}");
        assert!(dense < sparse - 0.3, "dense write should dilute the needle: dense {dense} sparse {sparse}");
    }
}
