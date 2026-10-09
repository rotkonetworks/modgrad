//! `Tensor<D>` port of the gated-delta test-time memory (Phase 2).
//!
//! Same mechanism as [`crate::gated_delta`], on the typed device substrate the
//! CTM tick loop uses, so the two can be wired together and trained jointly by
//! the CTM's manual-backward optimizer. Per tick, on the activated state `x`:
//!
//! ```text
//! k = W_k x   q = W_q x   v = W_v x
//! β = σ(w_β·x)   α = σ(w_α·x)   g = σ(w_g·x)
//! err = v − α·S_{t-1} k                    # surprise on the decayed state
//! S_t = α·S_{t-1} + β·(err kᵀ)             # gated-delta write
//!     = α·S_{t-1}(I − β k kᵀ) + β v kᵀ     # (Gated DeltaNet form)
//! o   = g·(S_t q)                          # read, primed by g
//! ```
//!
//! See [`crate::gated_delta`] for the no-overshoot bound (`βκ ≤ 1`).
//!
//! **Step API.** The write must interleave with the CTM tick loop (the read
//! `o_t` primes the *next* tick), so the primitives are per-tick:
//! [`GatedDeltaMemory::step_forward`] mutates an external running state `S`
//! (`[d·d]`, caller-owned, zeroed per sequence for per-event reset) and returns
//! `(o, Step)`; the caller stores each `Step` (in the CTM's per-patch cache).
//! [`GatedDeltaMemory::step_backward`] consumes a `Step` in reverse order,
//! threading the `dS` cotangent through a caller-owned carry and accumulating
//! parameter gradients into `g_*`. [`GatedDeltaMemory::forward`] /
//! [`GatedDeltaMemory::backward`] are thin sequence wrappers used by the tests.
//!
//! The op is host-bridged (`to_vec` → compute → `from_slice`), the pattern
//! `rope`/`sdpa` use in the device backend: the memory is `d×d` (tiny next to
//! the CTM's matmuls) and a host loop keeps the hand-derived BPTT auditable. The
//! backward is validated two ways in tests: finite differences, and exact
//! agreement with the autograd-tape reference.

use modgrad_device::backend::tensor::{Device, Tensor};
use modgrad_device::backend::BackendError;

#[inline]
fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// One tick's forward intermediates, retained for its backward.
pub struct Step {
    x: Vec<f32>,      // d_model (the activated state the memory read)
    k: Vec<f32>,      // d
    q: Vec<f32>,      // d
    err: Vec<f32>,    // d
    sk: Vec<f32>,     // d   (S_{t-1} k, before the α decay)
    beta: f32,
    alpha: f32,
    gate: f32,
    s_prev: Vec<f32>, // d·d  (S before this tick's write)
}

/// Gated-delta memory: parameters on device `D`, gradients accumulated on host.
pub struct GatedDeltaMemory<D: Device> {
    d_model: usize,
    d: usize,
    // Projections `[d, d_model]` row-major; gates `[d_model]`.
    wk: Tensor<D>,
    wq: Tensor<D>,
    wv: Tensor<D>,
    wb: Tensor<D>,
    wa: Tensor<D>,
    wg: Tensor<D>,
    // Accumulated gradients (host), same shapes. Flushed by `zero_grads`.
    pub g_wk: Vec<f32>,
    pub g_wq: Vec<f32>,
    pub g_wv: Vec<f32>,
    pub g_wb: Vec<f32>,
    pub g_wa: Vec<f32>,
    pub g_wg: Vec<f32>,
}

impl<D: Device> GatedDeltaMemory<D> {
    /// Build from host parameter arrays (`W_* : [d·d_model]`, gates `[d_model]`).
    #[allow(clippy::too_many_arguments)]
    pub fn from_host(
        d_model: usize,
        d: usize,
        wk: &[f32],
        wq: &[f32],
        wv: &[f32],
        wb: &[f32],
        wa: &[f32],
        wg: &[f32],
    ) -> Result<Self, BackendError> {
        assert_eq!(wk.len(), d * d_model);
        assert_eq!(wq.len(), d * d_model);
        assert_eq!(wv.len(), d * d_model);
        assert_eq!(wb.len(), d_model);
        assert_eq!(wa.len(), d_model);
        assert_eq!(wg.len(), d_model);
        Ok(Self {
            d_model,
            d,
            wk: Tensor::<D>::from_slice(wk)?,
            wq: Tensor::<D>::from_slice(wq)?,
            wv: Tensor::<D>::from_slice(wv)?,
            wb: Tensor::<D>::from_slice(wb)?,
            wa: Tensor::<D>::from_slice(wa)?,
            wg: Tensor::<D>::from_slice(wg)?,
            g_wk: vec![0.0; d * d_model],
            g_wq: vec![0.0; d * d_model],
            g_wv: vec![0.0; d * d_model],
            g_wb: vec![0.0; d_model],
            g_wa: vec![0.0; d_model],
            g_wg: vec![0.0; d_model],
        })
    }

    pub fn d_model(&self) -> usize {
        self.d_model
    }
    pub fn dim(&self) -> usize {
        self.d
    }

    /// A fresh running state `S_0 = 0` (`[d·d]`). One per sequence/event.
    pub fn new_state(&self) -> Vec<f32> {
        vec![0.0; self.d * self.d]
    }

    /// Reset accumulated parameter gradients to zero (call between minibatches).
    pub fn zero_grads(&mut self) {
        self.g_wk.iter_mut().for_each(|x| *x = 0.0);
        self.g_wq.iter_mut().for_each(|x| *x = 0.0);
        self.g_wv.iter_mut().for_each(|x| *x = 0.0);
        self.g_wb.iter_mut().for_each(|x| *x = 0.0);
        self.g_wa.iter_mut().for_each(|x| *x = 0.0);
        self.g_wg.iter_mut().for_each(|x| *x = 0.0);
    }

    /// One tick forward. Reads `x` (`[d_model]`), writes into the running state
    /// `s` (`[d·d]`, mutated in place), and returns the read-out `o` (`[d]`,
    /// already primed by `g`) plus the `Step` the backward needs.
    pub fn step_forward(&self, s: &mut [f32], x: &[f32]) -> Result<(Vec<f32>, Step), BackendError> {
        let (dm, d) = (self.d_model, self.d);
        assert_eq!(x.len(), dm);
        assert_eq!(s.len(), d * d);
        let (wk, wq, wv) = (self.wk.to_vec()?, self.wq.to_vec()?, self.wv.to_vec()?);
        let (wb, wa, wg) = (self.wb.to_vec()?, self.wa.to_vec()?, self.wg.to_vec()?);

        let mut k = vec![0.0f32; d];
        let mut q = vec![0.0f32; d];
        let mut v = vec![0.0f32; d];
        for i in 0..d {
            let (mut ak, mut aq, mut av) = (0.0f32, 0.0f32, 0.0f32);
            for j in 0..dm {
                ak += wk[i * dm + j] * x[j];
                aq += wq[i * dm + j] * x[j];
                av += wv[i * dm + j] * x[j];
            }
            k[i] = ak;
            q[i] = aq;
            v[i] = av;
        }
        let (mut bz, mut az, mut gz) = (0.0f32, 0.0f32, 0.0f32);
        for j in 0..dm {
            bz += wb[j] * x[j];
            az += wa[j] * x[j];
            gz += wg[j] * x[j];
        }
        let (beta, alpha, gate) = (sigmoid(bz), sigmoid(az), sigmoid(gz));

        let s_prev = s.to_vec();
        let mut sk = vec![0.0f32; d];
        let mut err = vec![0.0f32; d];
        for i in 0..d {
            for j in 0..d {
                sk[i] += s[i * d + j] * k[j];
            }
            err[i] = v[i] - alpha * sk[i];
        }
        // Gated-delta write: S = α·S + β·(err kᵀ) = α·S(I − β k kᵀ) + β v kᵀ.
        for i in 0..d {
            for j in 0..d {
                s[i * d + j] = alpha * s[i * d + j] + beta * err[i] * k[j];
            }
        }
        // Read: o = g·(S q).
        let mut o = vec![0.0f32; d];
        for i in 0..d {
            let mut sq = 0.0f32;
            for j in 0..d {
                sq += s[i * d + j] * q[j];
            }
            o[i] = gate * sq;
        }

        Ok((o, Step { x: x.to_vec(), k, q, err, sk, beta, alpha, gate, s_prev }))
    }

    /// One tick backward, in reverse tick order. `d_o` is the cotangent on this
    /// tick's read-out; `ds_carry` (`[d·d]`, caller-owned, zeroed at the start
    /// of the reverse pass) threads the `dS` cotangent to the earlier tick.
    /// Accumulates parameter grads into `g_*`; returns `d_x` (`[d_model]`).
    pub fn step_backward(
        &mut self,
        step: &Step,
        d_o: &[f32],
        ds_carry: &mut Vec<f32>,
    ) -> Result<Vec<f32>, BackendError> {
        let (dm, d) = (self.d_model, self.d);
        assert_eq!(d_o.len(), d);
        assert_eq!(ds_carry.len(), d * d);
        let (wk, wq, wv) = (self.wk.to_vec()?, self.wq.to_vec()?, self.wv.to_vec()?);
        let (wb, wa, wg) = (self.wb.to_vec()?, self.wa.to_vec()?, self.wg.to_vec()?);
        let (k, q, err, sk, x, s_prev) = (&step.k, &step.q, &step.err, &step.sk, &step.x, &step.s_prev);
        let (beta, alpha, gate) = (step.beta, step.alpha, step.gate);

        // Recompute S_t = α·S_prev + β·(err kᵀ).
        let mut s_t = vec![0.0f32; d * d];
        for i in 0..d {
            for j in 0..d {
                s_t[i * d + j] = alpha * s_prev[i * d + j] + beta * err[i] * k[j];
            }
        }
        // Read backward: o = g·(S_t q).
        let mut d_sq = vec![0.0f32; d];
        let mut d_gate = 0.0f32;
        for i in 0..d {
            let mut sq = 0.0f32;
            for j in 0..d {
                sq += s_t[i * d + j] * q[j];
            }
            d_gate += d_o[i] * sq;
            d_sq[i] = gate * d_o[i];
        }
        let mut ds = ds_carry.clone(); // cotangent on S_t = read + future carry
        let mut d_q = vec![0.0f32; d];
        for i in 0..d {
            for j in 0..d {
                ds[i * d + j] += d_sq[i] * q[j];
                d_q[j] += d_sq[i] * s_t[i * d + j];
            }
        }
        // Write backward: S_t = α·S_prev + β·(err kᵀ).
        let mut d_alpha = 0.0f32;
        let mut d_beta = 0.0f32;
        let mut ds_prev = vec![0.0f32; d * d];
        let mut d_err = vec![0.0f32; d];
        let mut d_k = vec![0.0f32; d];
        for i in 0..d {
            for j in 0..d {
                let g = ds[i * d + j];
                d_alpha += g * s_prev[i * d + j];
                ds_prev[i * d + j] += alpha * g;
                d_beta += g * err[i] * k[j];
                let d_outer = beta * g;
                d_err[i] += d_outer * k[j];
                d_k[j] += d_outer * err[i];
            }
        }
        // err = v − α·(S_prev k)  ⇒  d_v = d_err ; d_α −= d_err·sk ;
        // d_sk = −α·d_err.
        let d_v = d_err.clone();
        for i in 0..d {
            d_alpha -= d_err[i] * sk[i];
            let d_sk = -alpha * d_err[i];
            for j in 0..d {
                ds_prev[i * d + j] += d_sk * k[j];
                d_k[j] += d_sk * s_prev[i * d + j];
            }
        }
        // Gate pre-activations (scalars) + projections → param grads and d_x.
        let d_bz = d_beta * beta * (1.0 - beta);
        let d_az = d_alpha * alpha * (1.0 - alpha);
        let d_gz = d_gate * gate * (1.0 - gate);
        let mut d_x = vec![0.0f32; dm];
        for j in 0..dm {
            self.g_wb[j] += d_bz * x[j];
            self.g_wa[j] += d_az * x[j];
            self.g_wg[j] += d_gz * x[j];
            d_x[j] += d_bz * wb[j] + d_az * wa[j] + d_gz * wg[j];
        }
        for i in 0..d {
            let (dk, dq, dv) = (d_k[i], d_q[i], d_v[i]);
            for j in 0..dm {
                self.g_wk[i * dm + j] += dk * x[j];
                self.g_wq[i * dm + j] += dq * x[j];
                self.g_wv[i * dm + j] += dv * x[j];
                d_x[j] += dk * wk[i * dm + j] + dq * wq[i * dm + j] + dv * wv[i * dm + j];
            }
        }

        *ds_carry = ds_prev; // hand S_{t-1}'s cotangent to the previous tick
        Ok(d_x)
    }

    /// Sequence forward (test convenience): `xs = [ticks × d_model]`, `S_0 = 0`.
    /// Returns per-tick read-outs `[ticks × d]` and the per-tick steps.
    pub fn forward(&self, xs: &[f32], ticks: usize) -> Result<(Vec<f32>, Vec<Step>), BackendError> {
        let (dm, d) = (self.d_model, self.d);
        assert_eq!(xs.len(), ticks * dm);
        let mut s = self.new_state();
        let mut outs = vec![0.0f32; ticks * d];
        let mut steps = Vec::with_capacity(ticks);
        for t in 0..ticks {
            let (o, step) = self.step_forward(&mut s, &xs[t * dm..(t + 1) * dm])?;
            outs[t * d..(t + 1) * d].copy_from_slice(&o);
            steps.push(step);
        }
        Ok((outs, steps))
    }

    /// Sequence backward (test convenience): `d_outs = [ticks × d]`. Accumulates
    /// param grads into `g_*`; returns `d_xs = [ticks × d_model]`.
    pub fn backward(&mut self, d_outs: &[f32], steps: &[Step]) -> Result<Vec<f32>, BackendError> {
        let (dm, d) = (self.d_model, self.d);
        let ticks = steps.len();
        assert_eq!(d_outs.len(), ticks * d);
        let mut d_xs = vec![0.0f32; ticks * dm];
        let mut carry = vec![0.0f32; d * d];
        for t in (0..ticks).rev() {
            let d_x = self.step_backward(&steps[t], &d_outs[t * d..(t + 1) * d], &mut carry)?;
            d_xs[t * dm..(t + 1) * dm].copy_from_slice(&d_x);
        }
        Ok(d_xs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gated_delta::GatedDeltaMemory as TapeMem;
    use modgrad_device::backend::tensor::Cpu;

    fn device_from(p: &TapeMem) -> GatedDeltaMemory<Cpu> {
        GatedDeltaMemory::<Cpu>::from_host(p.d_model, p.d, &p.wk, &p.wq, &p.wv, &p.wb, &p.wa, &p.wg)
            .unwrap()
    }

    /// The device forward AND its hand-derived BPTT backward must match the
    /// autograd-tape reference exactly (same params, loss = Σ o ⇒ d_o = ones).
    /// Pins the manual backward against an independent autodiff oracle.
    #[test]
    fn device_matches_tape_forward_and_grad() {
        let (dm, d, ticks) = (3usize, 4usize, 5usize);
        let p = TapeMem::new_seeded(dm, d);
        let xs: Vec<f32> = (0..ticks * dm).map(|i| ((i * 5 % 9) as f32 - 4.0) * 0.15).collect();

        let mut tape = modgrad_autograd::Tape::new();
        let rec = p.record(&mut tape, &xs, ticks);
        let tape_outs: Vec<f32> = rec.outs.iter().flat_map(|o| tape.val(*o).data.clone()).collect();
        let (rec2, grads) = p.grads(&xs, ticks);
        let tape_dwv = grads.get(rec2.wv).data.clone();
        let tape_dwk = grads.get(rec2.wk).data.clone();
        let tape_dwa = grads.get(rec2.wa).data.clone();

        let mut dev = device_from(&p);
        let (dev_outs, steps) = dev.forward(&xs, ticks).unwrap();
        let d_o = vec![1.0f32; ticks * d];
        dev.backward(&d_o, &steps).unwrap();

        for (a, b) in tape_outs.iter().zip(&dev_outs) {
            assert!((a - b).abs() < 1e-5, "forward mismatch: tape={a} dev={b}");
        }
        for (name, tape_g, dev_g) in [("wv", &tape_dwv, &dev.g_wv), ("wk", &tape_dwk, &dev.g_wk), ("wa", &tape_dwa, &dev.g_wa)] {
            for (i, (a, b)) in tape_g.iter().zip(dev_g).enumerate() {
                assert!((a - b).abs() < 1e-4, "d_{name}[{i}] mismatch: tape={a} dev={b}");
            }
        }
    }

    /// The write is the published Gated DeltaNet update
    /// `S_t = α·S_{t-1}(I − β k kᵀ) + β v kᵀ` (α also scales the erase term),
    /// checked against that formula directly on a non-zero `S_{t-1}` with a
    /// strong forget (α ≈ 0.14) so the two forms can't coincide.
    #[test]
    fn write_is_gated_deltanet_form() {
        let dim = 4usize;
        let ident: Vec<f32> = (0..dim * dim).map(|i| if i / dim == i % dim { 1.0 } else { 0.0 }).collect();
        let mem = GatedDeltaMemory::<Cpu>::from_host(
            dim, dim, &ident, &ident, &ident, &[1.0; 4], &[-1.0; 4], &[0.0; 4],
        ).unwrap();
        let mut s = mem.new_state();
        mem.step_forward(&mut s, &[0.6, 0.5, 0.4, 0.3]).unwrap();
        let x1 = [0.2f32, -0.4, 0.5, 0.1]; // v = k = x1 (identity projections)
        let (_, st) = mem.step_forward(&mut s, &x1).unwrap();
        assert!(st.alpha < 0.5, "test needs a strong forget, alpha={}", st.alpha);

        for i in 0..dim {
            for j in 0..dim {
                // [S_prev (I − β k kᵀ)]_ij = S_prev_ij − β (S_prev k)_i k_j
                let s_prev_k: f32 = (0..dim).map(|m| st.s_prev[i * dim + m] * x1[m]).sum();
                let erased = st.s_prev[i * dim + j] - st.beta * s_prev_k * x1[j];
                let want = st.alpha * erased + st.beta * x1[i] * x1[j];
                let got = s[i * dim + j];
                assert!((got - want).abs() < 1e-6, "S[{i},{j}]: got {got}, Gated DeltaNet {want}");
            }
        }
    }

    /// Independent finite-difference gradcheck of the device path, including the
    /// forget gate `w_α` (reaches the loss only through the S recurrence, so it
    /// exercises the BPTT carry).
    #[test]
    fn device_fd_gradcheck() {
        let (dm, d, ticks) = (3usize, 4usize, 4usize);
        let p = TapeMem::new_seeded(dm, d);
        let xs: Vec<f32> = (0..ticks * dm).map(|i| ((i * 3 % 7) as f32 - 3.0) * 0.2).collect();

        let mut dev = device_from(&p);
        let (_outs, steps) = dev.forward(&xs, ticks).unwrap();
        dev.backward(&vec![1.0f32; ticks * d], &steps).unwrap(); // loss = Σ o
        let (dwv, dwa) = (dev.g_wv.clone(), dev.g_wa.clone());

        let loss_of = |which: &str, idx: usize, delta: f32| -> f32 {
            let mut pp = p.clone();
            match which {
                "wv" => pp.wv[idx] += delta,
                "wa" => pp.wa[idx] += delta,
                _ => unreachable!(),
            }
            device_from(&pp).forward(&xs, ticks).unwrap().0.iter().sum()
        };
        const EPS: f32 = 1e-3;
        for (name, analytic) in [("wv", &dwv), ("wa", &dwa)] {
            let n = analytic.len();
            for &idx in &[0usize, n / 2, n - 1] {
                let fd = (loss_of(name, idx, EPS) - loss_of(name, idx, -EPS)) / (2.0 * EPS);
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
}
