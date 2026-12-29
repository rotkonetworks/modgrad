//! `LoopSpatialCtm`: LoopLM-style Prelude / Recurrent Core / Coda wrapper around
//! [`Ctm`] on a 2D spatial lattice (`batch × h × w`), combining:
//!
//! - **Residual Prelude**: linear projection → LayerNorm → GELU + 3×3 spatial conv residual.
//! - **Per-tick input injection (Huginn-style)**: re-injects `x_pre` every tick alongside
//!   spatial mixing of the normalized, bounded previous state `z_scaled`.
//! - **STARS bounded residual scale**: `alpha = stars_max_alpha * sigmoid(raw) ∈ (0, stars_max_alpha)`
//!   applied after LayerNorm on `z` to prevent depth-extrapolation drift.
//! - **Local + global spatial mixing**: 3×3 GELU conv (`s_local`) and per-image mean-pool
//!   broadcast (`g_act`), forming `x_t = [ x_pre ; s_local ; g_act ]`.
//! - **Ouro adaptive exit**: enables `CoreOptions::with_exit_gate(true)` so each tick returns
//!   per-cell halting probability `λ_t` for [`super::loop_exit::loop_stage1_loss`] and
//!   [`super::loop_exit::q_exit_step`].
//!
//! Ops-generic over `O: Ops` and pluggable over `M: WorkingMemory` (e.g. [`CmmMemory`] or
//! [`super::memory::NoMemory`]).

use modgrad_autograd::{Eager, Ops, Tensor};
use modgrad_compute::neuron::SimpleRng;
use serde::{Deserialize, Serialize};

use super::ctm::{CoreOptions, Ctm, CtmCoreConfig};
use super::loop_exit::q_exit_step;
use super::memory::{CmmConfig, CmmMemory, Reset, WorkingMemory};
use super::params::{Init, ParamStore, P};

/// Configuration for [`LoopSpatialCtm`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoopSpatialCtmConfig {
    /// Input feature dimension per spatial cell.
    pub d_in: usize,
    /// Prelude feature dimension (`x_pre`).
    pub prelude_dim: usize,
    /// Output channels of the per-tick 3×3 conv over `z_scaled` (`s_local`).
    pub z_conv_dim: usize,
    /// Output channels of the per-tick global mean-pool broadcast (`g_act`).
    pub global_dim: usize,
    /// Upper bound on the learnable STARS state scale `alpha = stars_max_alpha * sigmoid(raw)`.
    pub stars_max_alpha: f32,
    /// Inner [`Ctm`] core configuration; `core.d_in` must equal
    /// `prelude_dim + z_conv_dim + global_dim`.
    pub core: CtmCoreConfig,
}

/// Per-tick outputs emitted by [`LoopSpatialCtm::forward_ticks`] /
/// [`LoopSpatialCtm::forward_ticks_cached`].
pub struct LoopSpatialOutput<V> {
    /// Readout logits/predictions per tick, each `[batch * h * w, out_dims]`.
    pub outputs: Vec<V>,
    /// Adaptive exit probabilities `λ_t` per tick, each `[batch * h * w, 1]`.
    pub exit_lambdas: Vec<V>,
    /// Post-activation state `z_t` per tick, each `[batch * h * w, d]`.
    pub z_states: Vec<V>,
}

/// Build 3×3 neighborhood gather index for `[batch * h * w]` cells with a
/// zero-padding sentinel column at index `batch * h * w`.
pub fn conv3_index(batch: usize, h: usize, w: usize) -> Vec<usize> {
    let n = batch * h * w;
    let mut idx = Vec::with_capacity(9 * n);
    for dy in -1i64..=1 {
        for dx in -1i64..=1 {
            for b in 0..batch {
                for y in 0..h as i64 {
                    for x in 0..w as i64 {
                        let (yy, xx) = (y + dy, x + dx);
                        idx.push(if yy < 0 || xx < 0 || yy >= h as i64 || xx >= w as i64 {
                            n
                        } else {
                            b * h * w + (yy as usize) * w + xx as usize
                        });
                    }
                }
            }
        }
    }
    idx
}

/// Build block-averaging `(pool, broadcast)` matrices for global mean-pool
/// across each image's `cells = h * w` patches inside a batch.
///
/// - `pool`: `[batch, batch * cells]`
/// - `broadcast`: `[batch * cells, batch]`
pub fn global_pool_mats(batch: usize, cells: usize) -> (Tensor, Tensor) {
    let n = batch * cells;
    let inv = 1.0 / cells.max(1) as f32;
    let mut pool = vec![0.0f32; batch * n];
    let mut bcast = vec![0.0f32; n * batch];
    for b in 0..batch {
        for c in 0..cells {
            let row = b * cells + c;
            pool[b * n + row] = inv;
            bcast[row * batch + b] = 1.0;
        }
    }
    (
        Tensor::from_slice(&pool, batch, n),
        Tensor::from_slice(&bcast, n, batch),
    )
}

fn conv3_gelu<O: Ops>(
    o: &mut O,
    x: &O::Val,
    w: &O::Val,
    b: &O::Val,
    c_in: usize,
    n: usize,
    idx: &[usize],
) -> O::Val {
    let xt = o.permute4(x, [1, n, c_in, 1], [0, 2, 1, 3]);
    let xt = o.reshape(&xt, c_in, n);
    let zero = o.constant(Tensor::zeros(c_in, 1));
    let xt = o.hcat(&xt, &zero);
    let g = o.gather_cols(&xt, idx);
    let g = o.permute4(&g, [c_in, 9, n, 1], [2, 1, 0, 3]);
    let g = o.reshape(&g, n, 9 * c_in);
    let y = o.linear(&g, w, Some(b));
    o.gelu(&y)
}

/// LoopLM-style spatial recurrent CTM over pluggable working memory `M`.
pub struct LoopSpatialCtm<M: WorkingMemory> {
    pub cfg: LoopSpatialCtmConfig,
    pub pre_w: P,
    pub pre_b: P,
    pub pre_ln_g: P,
    pub pre_ln_b: P,
    pub pre_cw: P,
    pub pre_cb: P,
    pub z_ln_g: P,
    pub z_ln_b: P,
    pub stars_alpha_raw: P,
    pub zconv_w: P,
    pub zconv_b: P,
    pub gproj_w: P,
    pub gproj_b: P,
    pub ctm: Ctm<M>,
}

impl<M: WorkingMemory> LoopSpatialCtm<M> {
    /// Build a [`LoopSpatialCtm`] with explicit [`CoreOptions`] and working-memory config.
    ///
    /// Forces `opts.with_exit_gate(true)` so per-tick exit probabilities are always produced.
    pub fn build_with(
        prefix: &str,
        cfg: LoopSpatialCtmConfig,
        opts: CoreOptions,
        mem_cfg: &M::Config,
        store: &mut ParamStore,
        rng: &mut SimpleRng,
    ) -> Self {
        assert_eq!(
            cfg.core.d_in,
            cfg.prelude_dim + cfg.z_conv_dim + cfg.global_dim,
            "LoopSpatialCtm: core.d_in ({}) must equal prelude_dim + z_conv_dim + global_dim ({})",
            cfg.core.d_in,
            cfg.prelude_dim + cfg.z_conv_dim + cfg.global_dim
        );
        assert!(
            cfg.stars_max_alpha > 0.0,
            "LoopSpatialCtm: stars_max_alpha ({}) must be > 0",
            cfg.stars_max_alpha
        );
        let nm = |s: &str| format!("{prefix}.{s}");

        let pre_w = store.add(
            nm("pre.w"),
            cfg.prelude_dim,
            cfg.d_in,
            Init::Normal(1.0 / (cfg.d_in as f32).sqrt()),
            rng,
        );
        let pre_b = store.add(nm("pre.b"), 1, cfg.prelude_dim, Init::Zeros, rng);
        let pre_ln_g = store.add(nm("pre.ln.g"), 1, cfg.prelude_dim, Init::Ones, rng);
        let pre_ln_b = store.add(nm("pre.ln.b"), 1, cfg.prelude_dim, Init::Zeros, rng);
        let pre_cw = store.add(
            nm("pre.cw"),
            cfg.prelude_dim,
            9 * cfg.prelude_dim,
            Init::Normal(1.0 / ((9 * cfg.prelude_dim) as f32).sqrt()),
            rng,
        );
        let pre_cb = store.add(nm("pre.cb"), 1, cfg.prelude_dim, Init::Zeros, rng);

        let d = cfg.core.d;
        let z_ln_g = store.add(nm("zln.g"), 1, d, Init::Ones, rng);
        let z_ln_b = store.add(nm("zln.b"), 1, d, Init::Zeros, rng);
        let stars_alpha_raw = store.add(nm("stars.a"), 1, 1, Init::Zeros, rng);
        let zconv_w = store.add(
            nm("zc.w"),
            cfg.z_conv_dim,
            9 * d,
            Init::Normal(1.0 / ((9 * d) as f32).sqrt()),
            rng,
        );
        let zconv_b = store.add(nm("zc.b"), 1, cfg.z_conv_dim, Init::Zeros, rng);
        let gproj_w = store.add(
            nm("gp.w"),
            cfg.global_dim,
            d,
            Init::Normal(1.0 / (d as f32).sqrt()),
            rng,
        );
        let gproj_b = store.add(nm("gp.b"), 1, cfg.global_dim, Init::Zeros, rng);

        let ctm = Ctm::<M>::build_with(
            prefix,
            cfg.core.clone(),
            opts.with_exit_gate(true),
            mem_cfg,
            store,
            rng,
        );

        Self {
            cfg,
            pre_w,
            pre_b,
            pre_ln_g,
            pre_ln_b,
            pre_cw,
            pre_cb,
            z_ln_g,
            z_ln_b,
            stars_alpha_raw,
            zconv_w,
            zconv_b,
            gproj_w,
            gproj_b,
            ctm,
        }
    }

    /// Run `ticks` recurrent steps using precomputed `conv3_index` and `global_pool_mats`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_ticks_cached<O: Ops>(
        &self,
        o: &mut O,
        p: &[O::Val],
        x_raw: &O::Val,
        batch: usize,
        h: usize,
        w: usize,
        ticks: usize,
        reset: &Reset,
        idx: &[usize],
        pool: &Tensor,
        bcast: &Tensor,
    ) -> LoopSpatialOutput<O::Val> {
        let cells = h * w;
        let n_rows = batch * cells;
        debug_assert_eq!(o.shape(x_raw), (n_rows, self.cfg.d_in));
        debug_assert_eq!(idx.len(), 9 * n_rows);
        debug_assert_eq!((pool.rows, pool.cols), (batch, n_rows));
        debug_assert_eq!((bcast.rows, bcast.cols), (n_rows, batch));

        let h0 = o.linear(x_raw, &p[self.pre_w.0], Some(&p[self.pre_b.0]));
        let h0 = o.layer_norm(&h0, &p[self.pre_ln_g.0], &p[self.pre_ln_b.0], 1e-5);
        let h0 = o.gelu(&h0);
        let x_pre_c = conv3_gelu(
            o,
            &h0,
            &p[self.pre_cw.0],
            &p[self.pre_cb.0],
            self.cfg.prelude_dim,
            n_rows,
            idx,
        );
        let x_pre = o.add(&h0, &x_pre_c);

        let a_sig = o.sigmoid(&p[self.stars_alpha_raw.0]);
        let alpha = o.scalar_mul(&a_sig, self.cfg.stars_max_alpha);
        let alpha_rep = o.repeat_rows(&alpha, n_rows);
        let ones_d = o.constant(Tensor::from_slice(&vec![1.0f32; self.cfg.core.d], 1, self.cfg.core.d));
        let alpha_mat = o.matmul(&alpha_rep, &ones_d);

        let pool_c = o.constant(pool.clone());
        let bcast_c = o.constant(bcast.clone());

        let mut st = self.ctm.init(o, p, n_rows, reset);
        let mut outputs = Vec::with_capacity(ticks);
        let mut exit_lambdas = Vec::with_capacity(ticks);
        let mut z_states = Vec::with_capacity(ticks);
        for _ in 0..ticks {
            let z_norm = o.layer_norm(&st.z, &p[self.z_ln_g.0], &p[self.z_ln_b.0], 1e-5);
            let z_scaled = o.mul(&z_norm, &alpha_mat);

            let s_local = conv3_gelu(
                o,
                &z_scaled,
                &p[self.zconv_w.0],
                &p[self.zconv_b.0],
                self.cfg.core.d,
                n_rows,
                idx,
            );
            let z_g = o.linear(&z_scaled, &p[self.gproj_w.0], Some(&p[self.gproj_b.0]));
            let g_mean = o.matmul(&pool_c, &z_g);
            let g_bc = o.matmul(&bcast_c, &g_mean);
            let g_act = o.gelu(&g_bc);

            let xg = o.hcat(&x_pre, &s_local);
            let x_t = o.hcat(&xg, &g_act);
            let (y, lam) = self.ctm.step_with_exit(o, p, &mut st, &x_t, n_rows);
            outputs.push(y);
            exit_lambdas.push(lam.expect("LoopSpatialCtm enables exit gate"));
            z_states.push(st.z.clone());
        }
        LoopSpatialOutput {
            outputs,
            exit_lambdas,
            z_states,
        }
    }

    /// Run `ticks` recurrent steps, constructing `conv3_index` and `global_pool_mats` on the fly.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_ticks<O: Ops>(
        &self,
        o: &mut O,
        p: &[O::Val],
        x_raw: &O::Val,
        batch: usize,
        h: usize,
        w: usize,
        ticks: usize,
        reset: &Reset,
    ) -> LoopSpatialOutput<O::Val> {
        let idx = conv3_index(batch, h, w);
        let (pool, bcast) = global_pool_mats(batch, h * w);
        self.forward_ticks_cached(o, p, x_raw, batch, h, w, ticks, reset, &idx, &pool, &bcast)
    }

    /// Run eager inference with deterministic Ouro Q-exit halting per cell.
    ///
    /// Returns `(selected_output, exit_ticks, mean_ticks)` where `selected_output`
    /// has shape `[batch * h * w, out_dims]` and each `exit_ticks[row] ∈ 1..=max_ticks`.
    #[allow(clippy::too_many_arguments)]
    pub fn infer_q_exit(
        &self,
        store: &ParamStore,
        x_raw: &Tensor,
        batch: usize,
        h: usize,
        w: usize,
        max_ticks: usize,
        q_thresh: f32,
        reset: &Reset,
    ) -> (Tensor, Vec<usize>, f32) {
        let n_rows = batch * h * w;
        let out_dims = self.cfg.core.out_dims;
        if max_ticks == 0 || n_rows == 0 {
            return (Tensor::zeros(n_rows, out_dims), vec![0; n_rows], 0.0);
        }

        let mut e = Eager;
        let pe = store.lift(&mut e);
        let x_val = e.constant(x_raw.clone());
        let out = self.forward_ticks(&mut e, &pe, &x_val, batch, h, w, max_ticks, reset);

        let mut selected = vec![0.0f32; n_rows * out_dims];
        let mut exit_ticks = Vec::with_capacity(n_rows);
        let mut lam_buf = vec![0.0f32; max_ticks];
        let mut tick_sum = 0usize;

        for row in 0..n_rows {
            for t in 0..max_ticks {
                lam_buf[t] = out.exit_lambdas[t].data[row];
            }
            let (steps_used, _) = q_exit_step(&lam_buf, q_thresh);
            let t_idx = steps_used.clamp(1, max_ticks) - 1;
            let src_off = row * out_dims;
            selected[src_off..src_off + out_dims]
                .copy_from_slice(&out.outputs[t_idx].data[src_off..src_off + out_dims]);
            exit_ticks.push(steps_used);
            tick_sum += steps_used;
        }
        let mean_ticks = tick_sum as f32 / n_rows as f32;
        (Tensor::from_slice(&selected, n_rows, out_dims), exit_ticks, mean_ticks)
    }
}

impl LoopSpatialCtm<CmmMemory> {
    /// Build a [`LoopSpatialCtm`] backed by [`CmmMemory`] with paper-default
    /// [`CoreOptions::cmm_paper`] and exit gate enabled.
    pub fn build_cmm(
        prefix: &str,
        cfg: LoopSpatialCtmConfig,
        cmm_cfg: &CmmConfig,
        store: &mut ParamStore,
        rng: &mut SimpleRng,
    ) -> Self {
        Self::build_with(
            prefix,
            cfg,
            CoreOptions::cmm_paper().with_exit_gate(true),
            cmm_cfg,
            store,
            rng,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cmm::ctm::init_log_spaced_decay;
    use crate::cmm::loop_exit::loop_stage1_loss;
    use crate::cmm::memory::{NoMemory, Residual};
    use modgrad_autograd::Tape;
    use std::num::NonZeroU32;

    fn small_cfg() -> LoopSpatialCtmConfig {
        LoopSpatialCtmConfig {
            d_in: 4,
            prelude_dim: 4,
            z_conv_dim: 2,
            global_dim: 2,
            stars_max_alpha: 0.5,
            core: CtmCoreConfig {
                d_in: 8,
                d: 6,
                m_s: 2,
                nlm_hidden: 4,
                n_sync: 6,
                out_dims: 3,
                syn_depth: 1,
            },
        }
    }

    fn small_cmm() -> CmmConfig {
        CmmConfig {
            m_l: 2,
            blocks: 1,
            heads: 2,
            residual: Residual::Gated,
            cadence: NonZeroU32::MIN,
            recurrent_steps: 2,
            sandwich_norm: true,
            ..Default::default()
        }
    }

    fn sample_input(n_rows: usize, d_in: usize) -> Tensor {
        let data: Vec<f32> = (0..n_rows * d_in)
            .map(|i| (((i * 37 + 13) % 29) as f32 - 14.0) * 0.08)
            .collect();
        Tensor::from_slice(&data, n_rows, d_in)
    }

    fn l2_norm(xs: &[f32]) -> f32 {
        xs.iter().map(|v| v * v).sum::<f32>().sqrt()
    }

    fn stage1_mse_loss(
        m: &LoopSpatialCtm<CmmMemory>,
        store: &ParamStore,
        x_t: &Tensor,
        target: &Tensor,
        batch: usize,
        h: usize,
        w: usize,
        ticks: usize,
    ) -> (f32, Vec<f32>) {
        let n_rows = batch * h * w;
        let out_dims = m.cfg.core.out_dims;
        let mut tp = Tape::new();
        let leaves = store.lift_tape(&mut tp);
        let x = tp.constant(x_t.clone());
        let tgt = tp.constant(target.clone());
        let ones_c = tp.constant(Tensor::from_slice(&vec![1.0f32; out_dims], out_dims, 1));
        let out = m.forward_ticks(&mut tp, &leaves, &x, batch, h, w, ticks, &Reset::Learned);
        let step_losses: Vec<_> = out
            .outputs
            .iter()
            .map(|y| {
                let diff = tp.sub(*y, tgt);
                let sq = tp.mul(diff, diff);
                let row_sum = tp.matmul(sq, ones_c);
                tp.scalar_mul(row_sum, 1.0 / out_dims as f32)
            })
            .collect();
        let s1 = loop_stage1_loss(&mut tp, &step_losses, &out.exit_lambdas, 0.05);
        let loss = tp.vals[s1.loss.0].data[0];
        let g = tp.backward(s1.loss);
        assert_eq!(n_rows, target.rows);
        (loss, store.collect_grads(&g, &leaves))
    }

    #[test]
    fn eager_tape_parity_spatial_coupling_and_batch_isolation() {
        let mut rng = SimpleRng::new(11);
        let mut store = ParamStore::new();
        let cfg = small_cfg();
        let m = LoopSpatialCtm::build_cmm("ls", cfg.clone(), &small_cmm(), &mut store, &mut rng);
        init_log_spaced_decay(&mut store, 0.35, 3.0);

        let (batch, h, w, ticks) = (2, 3, 3, 3);
        let cells = h * w;
        let n_rows = batch * cells;
        let x_t = sample_input(n_rows, cfg.d_in);

        let mut e = Eager;
        let pe = store.lift(&mut e);
        let xe = e.constant(x_t.clone());
        let eo = m.forward_ticks(&mut e, &pe, &xe, batch, h, w, ticks, &Reset::Learned);

        let mut tp = Tape::new();
        let pt = store.lift_tape(&mut tp);
        let xt = tp.constant(x_t.clone());
        let to = m.forward_ticks(&mut tp, &pt, &xt, batch, h, w, ticks, &Reset::Learned);

        for t in 0..ticks {
            let max_y = eo.outputs[t]
                .data
                .iter()
                .zip(&tp.vals[to.outputs[t].0].data)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let max_l = eo.exit_lambdas[t]
                .data
                .iter()
                .zip(&tp.vals[to.exit_lambdas[t].0].data)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let max_z = eo.z_states[t]
                .data
                .iter()
                .zip(&tp.vals[to.z_states[t].0].data)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_y < 1e-5, "tick {t} output parity diff {max_y}");
            assert!(max_l < 1e-5, "tick {t} lambda parity diff {max_l}");
            assert!(max_z < 1e-5, "tick {t} z parity diff {max_z}");
        }

        // Perturb corner pixel (0, 0) of image 0; verify both neighbor (0, 1)
        // and far pixel (2, 2) react (via global pool), while image 1 is unchanged.
        let mut x_pert = x_t.clone();
        x_pert.data[0] += 0.75;
        let xpe = e.constant(x_pert);
        let po = m.forward_ticks(&mut e, &pe, &xpe, batch, h, w, ticks, &Reset::Learned);

        let od = cfg.core.out_dims;
        let row_diff = |row: usize, t: usize| -> f32 {
            let off = row * od;
            (0..od)
                .map(|c| (eo.outputs[t].data[off + c] - po.outputs[t].data[off + c]).abs())
                .fold(0.0f32, f32::max)
        };
        assert!(row_diff(1, 0) > 1e-6, "adjacent pixel (0,1) should couple via 3x3 prelude/zconv");
        assert!(row_diff(8, 1) > 1e-6, "distant pixel (2,2) should couple via global pool by tick 1");
        for row in cells..n_rows {
            for t in 0..ticks {
                let off = row * od;
                assert_eq!(
                    &eo.outputs[t].data[off..off + od],
                    &po.outputs[t].data[off..off + od],
                    "image 1 row {row} tick {t} must be isolated from image 0"
                );
            }
        }
    }

    #[test]
    fn gradients_match_finite_differences() {
        let mut rng = SimpleRng::new(23);
        let mut store = ParamStore::new();
        let cfg = small_cfg();
        let m = LoopSpatialCtm::build_cmm("ls", cfg.clone(), &small_cmm(), &mut store, &mut rng);
        for e in store.entries.clone() {
            let s = &mut store.data[e.offset..e.offset + e.rows * e.cols];
            if e.name.ends_with("decay") {
                for v in s.iter_mut() {
                    *v = 0.3;
                }
            } else if e.name.ends_with("gamma") {
                for v in s.iter_mut() {
                    *v = 0.35;
                }
            } else if e.name.ends_with("sink") || e.name.ends_with(".a0") {
                for (k, v) in s.iter_mut().enumerate() {
                    *v = 0.1 * (k as f32 + 1.0).sin();
                }
            }
            if e.name.ends_with(".b") && (e.name.contains("pre.c") || e.name.contains("zc.") || e.name.contains("gp.")) {
                for (i, v) in s.iter_mut().enumerate() {
                    *v = 0.1 * ((i % 3) as f32 - 0.5) + 0.15;
                }
            }
        }

        let (batch, h, w, ticks) = (2, 2, 2, 3);
        let n_rows = batch * h * w;
        let x_t = sample_input(n_rows, cfg.d_in);
        let tgt = sample_input(n_rows, cfg.core.out_dims);

        let (_, g) = stage1_mse_loss(&m, &store, &x_t, &tgt, batch, h, w, ticks);
        let mut probe = SimpleRng::new(29);
        let idxs: Vec<usize> = store
            .entries
            .iter()
            .map(|e| e.offset + probe.below(e.rows * e.cols))
            .collect();

        let mut worst = 0.0f32;
        for i in idxs {
            let orig = store.data[i];
            let mut best = f32::INFINITY;
            let mut fds = [0.0f32; 3];
            for (k, eps) in [3e-4f32, 1e-3, 3e-3].iter().copied().enumerate() {
                store.data[i] = orig + eps;
                let (lp, _) = stage1_mse_loss(&m, &store, &x_t, &tgt, batch, h, w, ticks);
                store.data[i] = orig - eps;
                let (lm, _) = stage1_mse_loss(&m, &store, &x_t, &tgt, batch, h, w, ticks);
                store.data[i] = orig;
                let fd = (lp - lm) / (2.0 * eps);
                fds[k] = fd;
                let rel = (fd - g[i]).abs() / fd.abs().max(g[i].abs()).max(1e-2);
                best = best.min(rel);
            }
            if best > 5e-2 {
                let e = store
                    .entries
                    .iter()
                    .find(|e| i >= e.offset && i < e.offset + e.rows * e.cols)
                    .unwrap();
                eprintln!("FD MISMATCH {} [{}]: analytic={} fds={fds:?}", e.name, i - e.offset, g[i]);
            }
            worst = worst.max(best);
        }
        assert!(worst < 5e-2, "worst relative FD error {worst}");
    }

    #[test]
    fn q_exit_halting_and_depth_extrapolation() {
        let mut rng = SimpleRng::new(31);
        let mut store = ParamStore::new();
        let cfg = small_cfg();
        let m = LoopSpatialCtm::build_cmm("ls", cfg.clone(), &small_cmm(), &mut store, &mut rng);
        init_log_spaced_decay(&mut store, 0.35, 3.0);

        let (batch, h, w) = (2, 3, 3);
        let n_rows = batch * h * w;
        let x_t = sample_input(n_rows, cfg.d_in);

        let (sel, ticks_used, mean_t) =
            m.infer_q_exit(&store, &x_t, batch, h, w, 4, 0.65, &Reset::Learned);
        assert_eq!((sel.rows, sel.cols), (n_rows, cfg.core.out_dims));
        assert!(sel.data.iter().all(|v| v.is_finite()));
        assert_eq!(ticks_used.len(), n_rows);
        assert!(ticks_used.iter().all(|&t| (1..=4).contains(&t)));
        assert!((1.0..=4.0).contains(&mean_t));

        let mut e = Eager;
        let pe = store.lift(&mut e);
        let xe = e.constant(x_t);
        let out8 = m.forward_ticks(&mut e, &pe, &xe, batch, h, w, 8, &Reset::Learned);
        for z in &out8.z_states {
            assert!(z.data.iter().all(|v| v.is_finite()));
        }
        let n4 = l2_norm(&out8.z_states[3].data);
        let n8 = l2_norm(&out8.z_states[7].data);
        let ratio = n8 / n4.max(1e-6);
        assert!(ratio < 5.0, "expected bounded T=8/T=4 state norm ratio, got {ratio}");
    }

    #[test]
    fn works_with_cmm_and_no_memory() {
        let cfg = small_cfg();
        let (batch, h, w) = (1, 2, 2);
        let x_t = sample_input(batch * h * w, cfg.d_in);

        let mut rng_c = SimpleRng::new(41);
        let mut store_c = ParamStore::new();
        let mc = LoopSpatialCtm::build_cmm("c", cfg.clone(), &small_cmm(), &mut store_c, &mut rng_c);
        let (yc, tc, _) = mc.infer_q_exit(&store_c, &x_t, batch, h, w, 3, 0.65, &Reset::Learned);
        assert_eq!((yc.rows, yc.cols), (4, cfg.core.out_dims));
        assert_eq!(tc.len(), 4);

        let mut rng_n = SimpleRng::new(43);
        let mut store_n = ParamStore::new();
        let mn = LoopSpatialCtm::<NoMemory>::build_with(
            "n",
            cfg.clone(),
            CoreOptions::cmm_paper(),
            &(),
            &mut store_n,
            &mut rng_n,
        );
        let (yn, tn, _) = mn.infer_q_exit(&store_n, &x_t, batch, h, w, 3, 0.65, &Reset::Learned);
        assert_eq!((yn.rows, yn.cols), (4, cfg.core.out_dims));
        assert_eq!(tn.len(), 4);
    }
}
