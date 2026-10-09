//! Predictive coding (PC) and Augmented-Lagrangian predictive coding (PC-ALM)
//! for a mean-field residual MLP, plus the backprop (BP) reference.
//!
//! Reproduction of Seely & Gould, "Augmented Lagrangian Predictive Coding"
//! (arXiv 2605.31022), standalone — nothing here touches the brain stack.
//!
//! # Network (Innocenti et al. mean-field parameterisation)
//!
//! ```text
//! h_0 = x                                         (clamped, dim D)
//! h_1 = a_1 W_1 h_0                               (dim N)
//! h_i = h_{i-1} + a_i W_i σ(h_{i-1})              2 <= i <= L-1
//! ŷ   = a_L W_L σ(h_{L-1})                        (dim O)
//! a_1 = 1/√D,  a_i = 1/√(L N),  a_L = 1/(γ0 N),   W ~ N(0, 1), no biases
//! ```
//!
//! # Objective
//!
//! Residuals `r_i = h_i - f_i(h_{i-1})`, PC energy
//! `F = ½‖y - ŷ‖² + ρ/2 Σ‖r_i‖²`, augmented Lagrangian
//! `L_ρ = F + Σ λ_iᵀ r_i`. With the composite error `e_i = ρ r_i + λ_i` and
//! the residual Jacobian `J_{i+1} = I + a_{i+1} W_{i+1} diag σ'(h_i)`:
//!
//! ```text
//! ∇_{h_i} L_ρ     = e_i - J_{i+1}ᵀ e_{i+1}                 (i < L-1)
//! ∇_{h_{L-1}} L_ρ = e_{L-1} - a_L σ'(h_{L-1}) ⊙ W_Lᵀ (y - ŷ)
//! ∇_{W_i} L_ρ     = -a_i e_i σ(h_{i-1})ᵀ   (σ → identity for i = 1)
//! ∇_{W_L} L_ρ     = -a_L (y - ŷ) σ(h_{L-1})ᵀ
//! ```
//!
//! At a feasible KKT point `r = 0`, `λ_i = -δ_i` (δ = BP adjoint ∂loss/∂h_i),
//! so the weight gradient equals the BP gradient exactly. α = 0 is plain PC.
//!
//! Layout: everything is batched row-major `B × dim`. Weight `W_k` is stored
//! `out × in`; a transposed copy is kept for the forward axpy kernel.

pub mod data;
pub mod reference;

/// Pointwise nonlinearity σ.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Act {
    Identity,
    Tanh,
    Relu,
}

impl Act {
    #[inline]
    pub fn f(self, x: f32) -> f32 {
        match self {
            Act::Identity => x,
            Act::Tanh => x.tanh(),
            Act::Relu => x.max(0.0),
        }
    }
    #[inline]
    pub fn df(self, x: f32) -> f32 {
        match self {
            Act::Identity => 1.0,
            Act::Tanh => {
                let t = x.tanh();
                1.0 - t * t
            }
            Act::Relu => {
                if x > 0.0 {
                    1.0
                } else {
                    0.0
                }
            }
        }
    }
    pub fn parse(s: &str) -> Option<Act> {
        match s {
            "identity" | "linear" => Some(Act::Identity),
            "tanh" => Some(Act::Tanh),
            "relu" => Some(Act::Relu),
            _ => None,
        }
    }
}

// ─── small deterministic RNG (no external deps) ─────────────────────────────

/// SplitMix64 + Box–Muller. Deterministic per seed.
#[derive(Clone)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed ^ 0x9E37_79B9_7F4A_7C15)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in (0, 1).
    pub fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    pub fn normal(&mut self) -> f32 {
        let u1 = self.uniform();
        let u2 = self.uniform();
        ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
    pub fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            let j = self.below(i + 1);
            v.swap(i, j);
        }
    }
}

// ─── batched kernels (row axpys so f32 autovectorises) ─────────────────────

/// `out[b, :] (+)= scale · Σ_j x[b, j] · wt[j, :]`, `wt` is `k × m`.
fn mm_x_wt(x: &[f32], bsz: usize, k: usize, wt: &[f32], m: usize, scale: f32, out: &mut [f32], acc: bool) {
    debug_assert_eq!(x.len(), bsz * k);
    debug_assert_eq!(wt.len(), k * m);
    debug_assert_eq!(out.len(), bsz * m);
    for b in 0..bsz {
        let o = &mut out[b * m..(b + 1) * m];
        if !acc {
            o.fill(0.0);
        }
        let xr = &x[b * k..(b + 1) * k];
        for (j, &xv) in xr.iter().enumerate() {
            if xv == 0.0 {
                continue;
            }
            let s = scale * xv;
            let w = &wt[j * m..(j + 1) * m];
            for (oo, &ww) in o.iter_mut().zip(w) {
                *oo += s * ww;
            }
        }
    }
}

/// Weight-gradient accumulate: `g[m, :] += scale · Σ_b e[b, m] · s[b, :]`,
/// `g` is `m × k`.
fn outer_acc(e: &[f32], s: &[f32], bsz: usize, m: usize, k: usize, scale: f32, g: &mut [f32]) {
    for b in 0..bsz {
        let er = &e[b * m..(b + 1) * m];
        let sr = &s[b * k..(b + 1) * k];
        for (mi, &ev) in er.iter().enumerate() {
            if ev == 0.0 {
                continue;
            }
            let c = scale * ev;
            let gr = &mut g[mi * k..(mi + 1) * k];
            for (gg, &ss) in gr.iter_mut().zip(sr) {
                *gg += c * ss;
            }
        }
    }
}

fn transpose(w: &[f32], rows: usize, cols: usize, out: &mut [f32]) {
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = w[r * cols + c];
        }
    }
}

fn dot(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum()
}

// ─── network ────────────────────────────────────────────────────────────────

#[derive(Clone)]
pub struct Net {
    pub d: usize,
    pub n: usize,
    /// Number of weight layers L (>= 2). Hidden states h_1..h_{L-1}.
    pub l: usize,
    pub o: usize,
    pub act: Act,
    /// `w[k]` = W_{k+1}, row-major `out × in`.
    pub w: Vec<Vec<f32>>,
    /// Transposed copies (`in × out`), refreshed by [`Net::sync`].
    wt: Vec<Vec<f32>>,
    /// `a[k]` = a_{k+1}.
    pub a: Vec<f32>,
}

/// Per-batch inference state for PC / PC-ALM.
#[derive(Clone)]
pub struct State {
    pub bsz: usize,
    /// Hidden activities, `h[k]` = h_{k+1}, each `B × N`.
    pub h: Vec<Vec<f32>>,
    /// Multipliers λ_{k+1}.
    pub lam: Vec<Vec<f32>>,
    /// Residuals r_{k+1} at the current h.
    pub r: Vec<Vec<f32>>,
    /// Output error y - ŷ at the current h, `B × O`.
    pub e_out: Vec<f32>,
    /// Constant a_1 W_1 x (h_0 is clamped).
    c1: Vec<f32>,
    /// σ(h) cache.
    s: Vec<Vec<f32>>,
    /// scratch
    grad: Vec<Vec<f32>>,
    tmp: Vec<f32>,
}

/// Inference hyper-parameters. `t` is the number of primal steps (Algorithm 1
/// does T-1 primal+dual iterations then one final primal step).
#[derive(Clone, Copy, Debug)]
pub struct InferCfg {
    pub t: usize,
    pub eta_h: f32,
    pub alpha: f32,
    pub rho: f32,
}

impl Net {
    pub fn layer_dims(&self, k: usize) -> (usize, usize) {
        if k == 0 {
            (self.n, self.d)
        } else if k == self.l - 1 {
            (self.o, self.n)
        } else {
            (self.n, self.n)
        }
    }

    pub fn new(d: usize, n: usize, l: usize, o: usize, act: Act, gamma0: f32, seed: u64) -> Net {
        assert!(l >= 2, "need at least an input and an output layer");
        let mut rng = Rng::new(seed);
        let mut net = Net { d, n, l, o, act, w: vec![], wt: vec![], a: vec![] };
        for k in 0..l {
            let (r, c) = net.layer_dims(k);
            net.w.push((0..r * c).map(|_| rng.normal()).collect());
            net.wt.push(vec![0.0; r * c]);
            net.a.push(if k == 0 {
                1.0 / (d as f32).sqrt()
            } else if k == l - 1 {
                1.0 / (gamma0 * n as f32)
            } else {
                1.0 / ((l * n) as f32).sqrt()
            });
        }
        net.sync();
        net
    }

    /// Refresh the transposed weight copies after editing `w`.
    pub fn sync(&mut self) {
        for k in 0..self.l {
            let (r, c) = self.layer_dims(k);
            transpose(&self.w[k], r, c, &mut self.wt[k]);
        }
    }

    pub fn n_hidden(&self) -> usize {
        self.l - 1
    }

    /// σ for every hidden state.
    fn sigma_all(&self, h: &[Vec<f32>], s: &mut [Vec<f32>]) {
        let act = self.act;
        for (hk, sk) in h.iter().zip(s.iter_mut()) {
            for (sv, &hv) in sk.iter_mut().zip(hk) {
                *sv = act.f(hv);
            }
        }
    }

    /// Feed-forward pass. Returns hidden states h_1..h_{L-1} and ŷ.
    pub fn forward(&self, x: &[f32], bsz: usize) -> (Vec<Vec<f32>>, Vec<f32>) {
        let n = self.n;
        let nh = self.n_hidden();
        let mut h: Vec<Vec<f32>> = vec![vec![0.0; bsz * n]; nh];
        mm_x_wt(x, bsz, self.d, &self.wt[0], n, self.a[0], &mut h[0], false);
        let mut s = vec![0.0; bsz * n];
        for k in 1..nh {
            for (sv, &hv) in s.iter_mut().zip(&h[k - 1]) {
                *sv = self.act.f(hv);
            }
            let (prev, cur) = h.split_at_mut(k);
            cur[0].copy_from_slice(&prev[k - 1]);
            mm_x_wt(&s, bsz, n, &self.wt[k], n, self.a[k], &mut cur[0], true);
        }
        for (sv, &hv) in s.iter_mut().zip(&h[nh - 1]) {
            *sv = self.act.f(hv);
        }
        let mut y = vec![0.0; bsz * self.o];
        mm_x_wt(&s, bsz, n, &self.wt[self.l - 1], self.o, self.a[self.l - 1], &mut y, false);
        (h, y)
    }

    pub fn predict(&self, x: &[f32], bsz: usize) -> Vec<f32> {
        self.forward(x, bsz).1
    }

    /// `out = J_{k}ᵀ v` contribution: `out[b,:] = a_k σ'(h_prev) ⊙ (v W_k)`
    /// (the non-identity part of the residual pullback through weight k).
    /// `w` is `m × n` (out × in), `v` is `B × m`.
    fn pull(&self, k: usize, v: &[f32], m: usize, h_prev: &[f32], bsz: usize, out: &mut [f32]) {
        let n = self.n;
        let w = &self.w[k];
        let a = self.a[k];
        for b in 0..bsz {
            let o = &mut out[b * n..(b + 1) * n];
            o.fill(0.0);
            let vr = &v[b * m..(b + 1) * m];
            for (mi, &vv) in vr.iter().enumerate() {
                if vv == 0.0 {
                    continue;
                }
                let wr = &w[mi * n..(mi + 1) * n];
                for (oo, &ww) in o.iter_mut().zip(wr) {
                    *oo += vv * ww;
                }
            }
            let hp = &h_prev[b * n..(b + 1) * n];
            for (oo, &hv) in o.iter_mut().zip(hp) {
                *oo *= a * self.act.df(hv);
            }
        }
    }

    // ── backprop ────────────────────────────────────────────────────────────

    /// BP on the MSE loss `½‖y - ŷ‖²` averaged over the batch.
    /// Returns (weight grads, adjoints δ_k = ∂loss_b/∂h_{k+1} per sample, mean loss).
    pub fn bp_grads(&self, x: &[f32], y: &[f32], bsz: usize) -> (Vec<Vec<f32>>, Vec<Vec<f32>>, f32) {
        let n = self.n;
        let nh = self.n_hidden();
        let (h, yhat) = self.forward(x, bsz);
        let e_out: Vec<f32> = y.iter().zip(&yhat).map(|(a, b)| a - b).collect();
        let loss = 0.5 * e_out.iter().map(|v| v * v).sum::<f32>() / bsz as f32;
        let mut s: Vec<Vec<f32>> = vec![vec![0.0; bsz * n]; nh];
        self.sigma_all(&h, &mut s);
        // δ_{L-1} = -a_L σ' ⊙ W_Lᵀ e_out
        let mut delta: Vec<Vec<f32>> = vec![vec![0.0; bsz * n]; nh];
        let mut tmp = vec![0.0; bsz * n];
        self.pull(self.l - 1, &e_out, self.o, &h[nh - 1], bsz, &mut tmp);
        for (d, &t) in delta[nh - 1].iter_mut().zip(&tmp) {
            *d = -t;
        }
        for k in (0..nh - 1).rev() {
            // δ_k = J_{k+1}ᵀ δ_{k+1} = δ_{k+1} + pull
            self.pull(k + 1, &delta[k + 1], n, &h[k], bsz, &mut tmp);
            let (lo, hi) = delta.split_at_mut(k + 1);
            for ((d, &dn), &t) in lo[k].iter_mut().zip(&hi[0]).zip(&tmp) {
                *d = dn + t;
            }
        }
        // grads = a_k δ_k inputᵀ / B ; output = -a_L e_out σᵀ / B
        let inv = 1.0 / bsz as f32;
        let mut g: Vec<Vec<f32>> = self.w.iter().map(|w| vec![0.0; w.len()]).collect();
        outer_acc(&delta[0], x, bsz, n, self.d, self.a[0] * inv, &mut g[0]);
        for k in 1..nh {
            outer_acc(&delta[k], &s[k - 1], bsz, n, n, self.a[k] * inv, &mut g[k]);
        }
        outer_acc(&e_out, &s[nh - 1], bsz, self.o, n, -self.a[self.l - 1] * inv, &mut g[self.l - 1]);
        (g, delta, loss)
    }

    // ── PC / PC-ALM ─────────────────────────────────────────────────────────

    /// Forward-initialised inference state with λ = 0.
    pub fn init_state(&self, x: &[f32], y: &[f32], bsz: usize) -> State {
        let n = self.n;
        let nh = self.n_hidden();
        let (h, _) = self.forward(x, bsz);
        let mut c1 = vec![0.0; bsz * n];
        mm_x_wt(x, bsz, self.d, &self.wt[0], n, self.a[0], &mut c1, false);
        let mut st = State {
            bsz,
            h,
            lam: vec![vec![0.0; bsz * n]; nh],
            r: vec![vec![0.0; bsz * n]; nh],
            e_out: vec![0.0; bsz * self.o],
            c1,
            s: vec![vec![0.0; bsz * n]; nh],
            grad: vec![vec![0.0; bsz * n]; nh],
            tmp: vec![0.0; bsz * n],
        };
        self.residuals(&mut st, y);
        st
    }

    /// Recompute σ(h), residuals r and output error at the current h.
    pub fn residuals(&self, st: &mut State, y: &[f32]) {
        let n = self.n;
        let nh = self.n_hidden();
        let bsz = st.bsz;
        self.sigma_all(&st.h, &mut st.s);
        for (r, (&h, &c)) in st.r[0].iter_mut().zip(st.h[0].iter().zip(&st.c1)) {
            *r = h - c;
        }
        for k in 1..nh {
            // r_k = h_k - h_{k-1} - a_k σ(h_{k-1}) W_kᵀ
            let r = &mut st.r[k];
            mm_x_wt(&st.s[k - 1], bsz, n, &self.wt[k], n, -self.a[k], r, false);
            for ((rv, &hv), &hp) in r.iter_mut().zip(&st.h[k]).zip(&st.h[k - 1]) {
                *rv += hv - hp;
            }
        }
        mm_x_wt(&st.s[nh - 1], bsz, n, &self.wt[self.l - 1], self.o, -self.a[self.l - 1], &mut st.e_out, false);
        for (e, &yv) in st.e_out.iter_mut().zip(y) {
            *e += yv;
        }
    }

    /// e_k = ρ r_k + λ_k, written into `st.grad` as a first step; then
    /// ∇_h L_ρ assembled in place. Uses `st.r`, `st.lam`, `st.e_out`.
    fn grad_h(&self, st: &mut State, rho: f32) {
        let n = self.n;
        let nh = self.n_hidden();
        let bsz = st.bsz;
        for k in 0..nh {
            for ((g, &r), &l) in st.grad[k].iter_mut().zip(&st.r[k]).zip(&st.lam[k]) {
                *g = rho * r + l;
            }
        }
        self.pull(self.l - 1, &st.e_out, self.o, &st.h[nh - 1], bsz, &mut st.tmp);
        for (g, &t) in st.grad[nh - 1].iter_mut().zip(&st.tmp) {
            *g -= t;
        }
        // Residual pullback J_{k+1}ᵀ e_{k+1} = e_{k+1} + a σ'(h_k) ⊙ W_{k+1}ᵀ e_{k+1};
        // e_{k+1} is recomputed since grad[k+1] has already been overwritten.
        let mut e_next = vec![0.0; bsz * n];
        for k in (0..nh - 1).rev() {
            for ((e, &r), &l) in e_next.iter_mut().zip(&st.r[k + 1]).zip(&st.lam[k + 1]) {
                *e = rho * r + l;
            }
            self.pull(k + 1, &e_next, n, &st.h[k], bsz, &mut st.tmp);
            for ((g, &e), &t) in st.grad[k].iter_mut().zip(&e_next).zip(&st.tmp) {
                *g -= e + t;
            }
        }
    }

    /// ∇_h L_ρ at the state's current (h, λ, r). Allocates; for tests/diagnostics.
    pub fn grad_h_of(&self, st: &State, rho: f32) -> Vec<Vec<f32>> {
        let mut s = st.clone();
        self.grad_h(&mut s, rho);
        s.grad
    }

    /// One Jacobi primal step on all hidden layers, then refresh residuals.
    pub fn primal_step(&self, st: &mut State, y: &[f32], eta_h: f32, rho: f32) {
        self.grad_h(st, rho);
        for (h, g) in st.h.iter_mut().zip(&st.grad) {
            for (hv, &gv) in h.iter_mut().zip(g) {
                *hv -= eta_h * gv;
            }
        }
        self.residuals(st, y);
    }

    /// λ ← λ + α r at the current h.
    pub fn dual_step(&self, st: &mut State, alpha: f32) {
        if alpha == 0.0 {
            return;
        }
        for (l, r) in st.lam.iter_mut().zip(&st.r) {
            for (lv, &rv) in l.iter_mut().zip(r) {
                *lv += alpha * rv;
            }
        }
    }

    /// Algorithm 1 inner loop. `on_step(t, &state)` is called after primal
    /// step t (1-based) with the λ the algorithm would use if T = t.
    pub fn infer_with(
        &self,
        x: &[f32],
        y: &[f32],
        bsz: usize,
        cfg: InferCfg,
        mut on_step: impl FnMut(usize, &State),
    ) -> State {
        let mut st = self.init_state(x, y, bsz);
        for t in 1..=cfg.t {
            self.primal_step(&mut st, y, cfg.eta_h, cfg.rho);
            on_step(t, &st);
            if t < cfg.t {
                self.dual_step(&mut st, cfg.alpha);
            }
        }
        st
    }

    pub fn infer(&self, x: &[f32], y: &[f32], bsz: usize, cfg: InferCfg) -> State {
        self.infer_with(x, y, bsz, cfg, |_, _| {})
    }

    /// ∇_W L_ρ(h, θ, λ) averaged over the batch, at the state's h and λ.
    pub fn weight_grads(&self, st: &State, x: &[f32], rho: f32) -> Vec<Vec<f32>> {
        let n = self.n;
        let nh = self.n_hidden();
        let bsz = st.bsz;
        let inv = 1.0 / bsz as f32;
        let mut g: Vec<Vec<f32>> = self.w.iter().map(|w| vec![0.0; w.len()]).collect();
        let mut e = vec![0.0; bsz * n];
        for k in 0..nh {
            for ((ev, &r), &l) in e.iter_mut().zip(&st.r[k]).zip(&st.lam[k]) {
                *ev = rho * r + l;
            }
            let (inp, din): (&[f32], usize) = if k == 0 { (x, self.d) } else { (&st.s[k - 1], n) };
            outer_acc(&e, inp, bsz, n, din, -self.a[k] * inv, &mut g[k]);
        }
        outer_acc(&st.e_out, &st.s[nh - 1], bsz, self.o, n, -self.a[self.l - 1] * inv, &mut g[self.l - 1]);
        g
    }

    /// Full PC-ALM (α > 0) / PC (α = 0) weight gradient for a batch.
    pub fn pc_grads(&self, x: &[f32], y: &[f32], bsz: usize, cfg: InferCfg) -> Vec<Vec<f32>> {
        let st = self.infer(x, y, bsz, cfg);
        self.weight_grads(&st, x, cfg.rho)
    }

    // ── step size ───────────────────────────────────────────────────────────

    /// Empirical λ_max = σ_max(A)² where A = ∂r/∂h is the (block lower
    /// bidiagonal) linearised constraint operator at the forward pass of
    /// this batch. Power iteration on AᵀA over the whole batch (block
    /// diagonal across samples, so this is the max over samples).
    pub fn lambda_max(&self, x: &[f32], bsz: usize, iters: usize, seed: u64) -> f32 {
        let n = self.n;
        let nh = self.n_hidden();
        let (h, _) = self.forward(x, bsz);
        let mut rng = Rng::new(seed);
        let mut v: Vec<Vec<f32>> = (0..nh).map(|_| (0..bsz * n).map(|_| rng.normal()).collect()).collect();
        let mut av: Vec<Vec<f32>> = vec![vec![0.0; bsz * n]; nh];
        let mut tmp = vec![0.0; bsz * n];
        let mut est = 0.0f64;
        for _ in 0..iters {
            let norm = v.iter().map(|vk| dot(vk, vk)).sum::<f64>().sqrt() as f32;
            for vk in v.iter_mut() {
                for x in vk.iter_mut() {
                    *x /= norm;
                }
            }
            // (A v)_0 = v_0 ; (A v)_k = v_k - J_k v_{k-1},
            // J_k v = v + a_k (σ'(h_{k-1}) ⊙ v) W_kᵀ
            av[0].copy_from_slice(&v[0]);
            for k in 1..nh {
                for ((t, &vv), &hv) in tmp.iter_mut().zip(&v[k - 1]).zip(&h[k - 1]) {
                    *t = self.act.df(hv) * vv;
                }
                let o = &mut av[k];
                mm_x_wt(&tmp, bsz, n, &self.wt[k], n, -self.a[k], o, false);
                for ((ov, &vk), &vp) in o.iter_mut().zip(&v[k]).zip(&v[k - 1]) {
                    *ov += vk - vp;
                }
            }
            est = av.iter().map(|a| dot(a, a)).sum::<f64>();
            // v = Aᵀ (A v): (Aᵀu)_k = u_k - J_{k+1}ᵀ u_{k+1}
            for k in 0..nh {
                v[k].copy_from_slice(&av[k]);
                if k + 1 < nh {
                    self.pull(k + 1, &av[k + 1], n, &h[k], bsz, &mut tmp);
                    for ((vv, &u), &t) in v[k].iter_mut().zip(&av[k + 1]).zip(&tmp) {
                        *vv -= u + t;
                    }
                }
            }
        }
        est as f32
    }
}

/// Global cosine similarity between two lists of weight tensors.
pub fn cosine(a: &[Vec<f32>], b: &[Vec<f32>]) -> f64 {
    let (mut ab, mut aa, mut bb) = (0.0, 0.0, 0.0);
    for (x, y) in a.iter().zip(b) {
        ab += dot(x, y);
        aa += dot(x, x);
        bb += dot(y, y);
    }
    ab / (aa.sqrt() * bb.sqrt() + 1e-300)
}

/// Max relative error ‖a-b‖ / ‖b‖ over the concatenation.
pub fn rel_err(a: &[Vec<f32>], b: &[Vec<f32>]) -> f64 {
    let (mut num, mut den) = (0.0, 0.0);
    for (x, y) in a.iter().zip(b) {
        for (&p, &q) in x.iter().zip(y) {
            num += ((p - q) as f64).powi(2);
            den += (q as f64).powi(2);
        }
    }
    (num / den).sqrt()
}

// ─── Adam ───────────────────────────────────────────────────────────────────

pub struct Adam {
    pub lr: f32,
    pub b1: f32,
    pub b2: f32,
    pub eps: f32,
    t: i32,
    m: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
}

impl Adam {
    pub fn new(net: &Net, lr: f32) -> Adam {
        Adam {
            lr,
            b1: 0.9,
            b2: 0.999,
            eps: 1e-8,
            t: 0,
            m: net.w.iter().map(|w| vec![0.0; w.len()]).collect(),
            v: net.w.iter().map(|w| vec![0.0; w.len()]).collect(),
        }
    }
    pub fn step(&mut self, net: &mut Net, g: &[Vec<f32>]) {
        self.t += 1;
        let c1 = 1.0 - self.b1.powi(self.t);
        let c2 = 1.0 - self.b2.powi(self.t);
        for k in 0..net.w.len() {
            for i in 0..net.w[k].len() {
                let gi = g[k][i];
                let m = &mut self.m[k][i];
                let v = &mut self.v[k][i];
                *m = self.b1 * *m + (1.0 - self.b1) * gi;
                *v = self.b2 * *v + (1.0 - self.b2) * gi * gi;
                net.w[k][i] -= self.lr * (*m / c1) / ((*v / c2).sqrt() + self.eps);
            }
        }
        net.sync();
    }
}

// ─── training ───────────────────────────────────────────────────────────────

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Method {
    Bp,
    /// PC = PC-ALM with α = 0.
    Pc,
    PcAlm,
}

impl Method {
    pub fn name(self) -> &'static str {
        match self {
            Method::Bp => "BP",
            Method::Pc => "PC",
            Method::PcAlm => "PC-ALM",
        }
    }
}

/// Accuracy of argmax ŷ against integer labels.
pub fn accuracy(net: &Net, x: &[f32], labels: &[u8], chunk: usize) -> f64 {
    let d = net.d;
    let mut correct = 0usize;
    for (ci, lab) in labels.chunks(chunk).enumerate() {
        let b = lab.len();
        let xb = &x[ci * chunk * d..ci * chunk * d + b * d];
        let y = net.predict(xb, b);
        for (i, &l) in lab.iter().enumerate() {
            let row = &y[i * net.o..(i + 1) * net.o];
            let mut am = 0;
            for j in 1..net.o {
                if row[j] > row[am] {
                    am = j;
                }
            }
            if am == l as usize {
                correct += 1;
            }
        }
    }
    correct as f64 / labels.len() as f64
}
