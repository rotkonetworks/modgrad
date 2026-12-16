//! **Attention Residuals (`AttnRes`)** and **SiTU-GLU** from Kimi K3
//! (arXiv:2607.24653 §2.2 & §2.3.2).
//!
//! - [`AttnRes`]: replaces uniform additive residual accumulation across depth
//!   with softmax attention over preceding layer/block representations using a
//!   learned pseudo-query `w_l ∈ R^d` and `RMSNorm` keys so large-norm layers
//!   cannot dominate:
//!   `α_{i→l} = softmax_i(w_lᵀ · RMSNorm(v_i))`, `h_l = Σ_i α_{i→l} · v_i`.
//! - [`BlockAttnRes`]: groups `S` consecutive layers into block sums `b_n` and
//!   attends over `[b_0, ..., b_{n-1}, partial_n]`, dropping depth memory from
//!   `O(L·d)` to `O(N·d)`.
//! - [`situ_glu`]: Sigmoid Tanh Unit GLU
//!   `[β₁·tanh(g/β₁) ⊙ σ(g)] ⊙ [β₂·tanh(u/β₂)]` (Kimi K3 defaults `β₁=4, β₂=25`),
//!   matching SwiGLU near the origin while strictly bounding outputs to
//!   `|y| ≤ β₁·β₂` (`≤ 100`) to prevent activation explosion in RL & low precision.

use modgrad_autograd::Ops;
use modgrad_compute::neuron::SimpleRng;

use super::params::{Init, ParamStore, P};

/// Learned depth-attention residual mixer for a single layer (`Kimi K3 §2.2`).
#[derive(Debug, Clone)]
pub struct AttnRes {
    pub d: usize,
    /// Learned pseudo-query `w_l ∈ [1, d]`, zero-initialized so initial depth
    /// weights are uniform `1 / K`.
    pub query: P,
    /// Learned RMSNorm key scale `[1, d]`, initialized to ones.
    pub key_norm: P,
}

impl AttnRes {
    /// Register an `AttnRes` mixer of width `d` under `prefix`.
    pub fn build(prefix: &str, d: usize, store: &mut ParamStore, rng: &mut SimpleRng) -> Self {
        let query = store.add(format!("{prefix}.attnres.q"), 1, d, Init::Zeros, rng);
        let key_norm = store.add(format!("{prefix}.attnres.kn"), 1, d, Init::Ones, rng);
        Self { d, query, key_norm }
    }

    /// Mix `sources` (each `[batch, d]`, non-empty) via depth softmax attention.
    ///
    /// Returns `[batch, d]`. When `sources.len() == 1`, returns `sources[0]` directly.
    pub fn mix<O: Ops>(&self, o: &mut O, p: &[O::Val], sources: &[O::Val], batch: usize) -> O::Val {
        assert!(!sources.is_empty(), "AttnRes::mix requires at least one source");
        if sources.len() == 1 {
            return sources[0].clone();
        }
        let k = sources.len();
        let d = self.d;
        // Stack sources as [K * B, d]
        let v_cat = o.vcat(sources);
        // Keys = RMSNorm(V) so high-magnitude layers cannot dominate logits.
        let k_cat = o.rms_norm(&v_cat, &p[self.key_norm.0], 1e-6);
        // Logits: [K * B, d] · [1, d]ᵀ → [K * B, 1]
        let logits_kb = o.linear(&k_cat, &p[self.query.0], None);
        // Transpose [K, B] → [B, K] via permute4([K, B, 1, 1], [1, 0, 2, 3])
        let logits_bk = o.permute4(&logits_kb, [k, batch, 1, 1], [1, 0, 2, 3]);
        let logits_bk = o.reshape(&logits_bk, batch, k);
        let weights_bk = o.softmax_rows(&logits_bk); // [B, K]

        // Values [K, B, 1, d] → [B, K, 1, d] → [B * K, d]
        let v_bk = o.permute4(&v_cat, [k, batch, 1, d], [1, 0, 2, 3]);
        let v_bk = o.reshape(&v_bk, batch * k, d);
        // Batched weighted sum: [B, 1, K] × [B, K, d] → [B, 1, d] → [B, d]
        let out = o.bmm(&weights_bk, &v_bk, batch, 1, k, d, false);
        o.reshape(&out, batch, d)
    }
}

/// Block Attention Residuals state accumulator (`Kimi K3 §2.2 Eq. 10`).
///
/// Groups layers into blocks of size `block_size`: completed blocks are stored
/// as summed representations `[b_0, b_1, ..., b_{n-1}]` (`b_0 = h_1` embedding),
/// and the in-progress block maintains its running partial sum `b_n^{(i)}`.
#[derive(Debug, Clone)]
pub struct BlockAttnRes<V> {
    pub block_size: usize,
    pub blocks: Vec<V>,
    pub partial: Option<V>,
    pub partial_count: usize,
}

impl<V: Clone> BlockAttnRes<V> {
    /// Start a new depth trace seeded with `b_0 = embedding`.
    pub fn new(embedding: V, block_size: usize) -> Self {
        assert!(block_size >= 1);
        Self {
            block_size,
            blocks: vec![embedding],
            partial: None,
            partial_count: 0,
        }
    }

    /// Build the source slice `[b_0, ..., b_{n-1}]` (plus `partial` if non-empty)
    /// and mix using `mixer`.
    pub fn query<O: Ops<Val = V>>(&self, o: &mut O, p: &[V], mixer: &AttnRes, batch: usize) -> V {
        let mut srcs = self.blocks.clone();
        if let Some(ref part) = self.partial {
            srcs.push(part.clone());
        }
        mixer.mix(o, p, &srcs, batch)
    }

    /// Record a layer output `f_l(h_l)` into the current block partial sum,
    /// committing a new block once `block_size` layers have accumulated.
    pub fn push<O: Ops<Val = V>>(&mut self, o: &mut O, layer_out: V) {
        let next = match &self.partial {
            None => layer_out,
            Some(prev) => o.add(prev, &layer_out),
        };
        self.partial_count += 1;
        if self.partial_count >= self.block_size {
            self.blocks.push(next);
            self.partial = None;
            self.partial_count = 0;
        } else {
            self.partial = Some(next);
        }
    }
}

/// Smooth soft-cap `β · tanh(x / β)` expressed purely via `Ops::sigmoid`
/// (`tanh(u) = 2·σ(2u) − 1`), 100% differentiable on `Eager` and `Tape`.
pub fn softcap<O: Ops>(o: &mut O, x: &O::Val, beta: f32) -> O::Val {
    debug_assert!(beta > 0.0);
    let scaled = o.scalar_mul(x, 2.0 / beta);
    let sig = o.sigmoid(&scaled);
    let two_sig = o.scalar_mul(&sig, 2.0);
    let tanh_v = o.add_scalar(&two_sig, -1.0);
    o.scalar_mul(&tanh_v, beta)
}

/// **SiTU-GLU** (Sigmoid Tanh Unit GLU, Kimi K3 arXiv:2607.24653 §2.3.2 Eq. 12):
///
/// ```text
/// SiTU-GLU(g, u) = [β₁ · tanh(g / β₁) ⊙ σ(g)] ⊙ [β₂ · tanh(u / β₂)]
/// ```
///
/// Kimi K3 uses `beta_gate = 4.0`, `beta_up = 25.0` (strict output bound `≤ 100`).
pub fn situ_glu<O: Ops>(o: &mut O, gate: &O::Val, up: &O::Val, beta_gate: f32, beta_up: f32) -> O::Val {
    let g_cap = softcap(o, gate, beta_gate);
    let g_sig = o.sigmoid(gate);
    let g_branch = o.mul(&g_cap, &g_sig);
    let u_branch = softcap(o, up, beta_up);
    o.mul(&g_branch, &u_branch)
}

/// Pure scalar helper for inspecting/testing `SiTU-GLU` bounds.
#[inline]
pub fn situ_glu_scalar(gate: f32, up: f32, beta_gate: f32, beta_up: f32) -> f32 {
    let sig = 1.0 / (1.0 + (-gate).exp());
    (beta_gate * (gate / beta_gate).tanh() * sig) * (beta_up * (up / beta_up).tanh())
}

#[cfg(test)]
mod tests {
    use super::*;
    use modgrad_autograd::{Eager, Tape, Tensor};

    #[test]
    fn attn_res_block_eager_tape_and_fd_gradcheck() {
        let mut store = ParamStore::new();
        let mut rng = SimpleRng::new(41);
        let d = 6;
        let batch = 2;
        let m1 = AttnRes::build("l1", d, &mut store, &mut rng);
        let m2 = AttnRes::build("l2", d, &mut store, &mut rng);
        let w_out = store.add("w_out", 3, d, Init::Uniform(0.5), &mut rng);
        // Perturb queries off zero so gradients through softmax are non-trivial.
        for e in &store.entries.clone() {
            if e.name.ends_with(".q") {
                for k in 0..(e.rows * e.cols) {
                    store.data[e.offset + k] = 0.25 * ((k + 1) as f32).cos();
                }
            }
        }
        let mk = |seed: usize| -> Tensor {
            let v: Vec<f32> = (0..batch * d).map(|i| ((seed * 17 + i * 3 + 1) as f32 * 0.31).sin()).collect();
            Tensor::from_slice(&v, batch, d)
        };
        let (x0, f1, f2, f3) = (mk(1), mk(2), mk(3), mk(4));

        let run = |o: &mut Eager, p: &[Tensor]| -> Tensor {
            let v0 = o.constant(x0.clone());
            let mut acc = BlockAttnRes::new(v0, 2);
            let v1 = o.constant(f1.clone());
            acc.push(o, v1);
            let h1 = acc.query(o, p, &m1, batch);
            let v2 = o.constant(f2.clone());
            acc.push(o, v2); // commits block 1
            let v3 = o.constant(f3.clone());
            acc.push(o, v3); // partial of block 2
            let h2 = acc.query(o, p, &m2, batch);
            let s = o.add(&h1, &h2);
            o.linear(&s, &p[w_out.0], None)
        };
        let mut ea = Eager;
        let pe = store.lift(&mut ea);
        let y_e = run(&mut ea, &pe);

        let eval = |st_data: &ParamStore| -> (f32, Vec<f32>, Vec<f32>) {
            let mut t = Tape::new();
            let p = st_data.lift_tape(&mut t);
            let v0 = t.constant(x0.clone());
            let mut acc = BlockAttnRes::new(v0, 2);
            let v1 = t.constant(f1.clone());
            acc.push(&mut t, v1);
            let h1 = acc.query(&mut t, &p, &m1, batch);
            let v2 = t.constant(f2.clone());
            acc.push(&mut t, v2);
            let v3 = t.constant(f3.clone());
            acc.push(&mut t, v3);
            let h2 = acc.query(&mut t, &p, &m2, batch);
            let s = t.add(h1, h2);
            let y = t.linear(s, p[w_out.0], None);
            let out = t.vals[y.0].data.clone();
            let loss = t.softmax_cross_entropy(y, vec![0, 2]);
            let lv = t.vals[loss.0].data[0];
            (lv, st_data.collect_grads(&t.backward(loss), &p), out)
        };
        let (_, grad, y_t) = eval(&store);
        for (a, b) in y_e.data.iter().zip(&y_t) {
            assert!((a - b).abs() < 1e-5, "AttnRes Eager vs Tape: {a} vs {b}");
        }
        let mut worst = 0.0f32;
        for i in 0..store.data.len() {
            let orig = store.data[i];
            let eps = 2e-3f32;
            store.data[i] = orig + eps; let (lp, _, _) = eval(&store);
            store.data[i] = orig - eps; let (lm, _, _) = eval(&store);
            store.data[i] = orig;
            let fd = (lp - lm) / (2.0 * eps);
            let rel = (fd - grad[i]).abs() / fd.abs().max(grad[i].abs()).max(1e-2);
            worst = worst.max(rel);
        }
        assert!(worst < 3e-2, "AttnRes FD mismatch: worst rel={worst}");
    }

    #[test]
    fn situ_glu_bounded_and_fd_gradcheck() {
        // Strictly bounded by beta1 * beta2 = 100 even at huge inputs.
        assert!(situ_glu_scalar(1000.0, 1000.0, 4.0, 25.0) <= 100.0 + 1e-5);
        assert!(situ_glu_scalar(1000.0, 1000.0, 4.0, 25.0) > 99.9);
        assert!(situ_glu_scalar(-1000.0, 1000.0, 4.0, 25.0).abs() < 1e-5);
        // Matches SwiGLU closely near origin.
        let swiglu_05 = 0.5 * (1.0 / (1.0 + (-0.5f32).exp())) * 0.5;
        let situ_05 = situ_glu_scalar(0.5, 0.5, 4.0, 25.0);
        assert!((swiglu_05 - situ_05).abs() < 0.01);

        // Ops Eager == Tape + FD gradient check.
        let mut g_vec = vec![-2.5f32, -0.4, 0.3, 1.8, 5.0, -0.1];
        let u_vec = vec![1.2f32, -3.0, 0.7, 2.4, -8.0, 0.5];
        let mut ea = Eager;
        let ge = ea.constant(Tensor::from_slice(&g_vec, 2, 3));
        let ue = ea.constant(Tensor::from_slice(&u_vec, 2, 3));
        let ye = situ_glu(&mut ea, &ge, &ue, 4.0, 25.0);

        let eval = |gv: &[f32]| -> (f32, Vec<f32>, Vec<f32>) {
            let mut t = Tape::new();
            let g = t.leaf(Tensor::from_slice(gv, 2, 3));
            let u = t.constant(Tensor::from_slice(&u_vec, 2, 3));
            let y = situ_glu(&mut t, &g, &u, 4.0, 25.0);
            let out = t.vals[y.0].data.clone();
            let loss = t.sum(y);
            let lv = t.vals[loss.0].data[0];
            let gs = t.backward(loss);
            (lv, gs.get(g).data.clone(), out)
        };
        let (_, grad, yt) = eval(&g_vec);
        for (a, b) in ye.data.iter().zip(&yt) {
            assert!((a - b).abs() < 1e-5);
        }
        for i in 0..g_vec.len() {
            let orig = g_vec[i];
            let eps = 2e-3f32;
            g_vec[i] = orig + eps; let (lp, _, _) = eval(&g_vec);
            g_vec[i] = orig - eps; let (lm, _, _) = eval(&g_vec);
            g_vec[i] = orig;
            let fd = (lp - lm) / (2.0 * eps);
            assert!((fd - grad[i]).abs() < 1e-2, "situ_glu fd={fd} grad={}", grad[i]);
        }
    }
}
