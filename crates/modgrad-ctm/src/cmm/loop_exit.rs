//! Ops-generic Ouro-style LoopLM adaptive exit losses and Q-exit halting
//! (Zhu et al., arXiv 2510.25741 §3.2–§3.4), reusable across `Ctm<CmmMemory>`
//! and any `O: Ops` recurrent architecture.

use modgrad_autograd::{Ops, Tensor};

fn tensor_ones(rows: usize, cols: usize) -> Tensor {
    Tensor {
        data: vec![1.0; rows * cols],
        rows,
        cols,
    }
}

/// Per-row cross-entropy loss `[batch, 1]` from `logits [batch, classes]`
/// and per-row target indices `targets.len() == batch`.
pub fn per_row_ce<O: Ops>(o: &mut O, logits: &O::Val, targets: &[usize]) -> O::Val {
    let (batch, classes) = o.shape(logits);
    assert_eq!(targets.len(), batch, "per_row_ce: target count mismatch");
    let mut mask_data = vec![0.0f32; batch * classes];
    for (b, &tgt) in targets.iter().enumerate() {
        assert!(tgt < classes, "per_row_ce: target {tgt} >= classes {classes}");
        mask_data[b * classes + tgt] = -1.0;
    }
    let mask = o.constant(Tensor::from_slice(&mask_data, batch, classes));
    let lsm = o.log_softmax_rows(logits);
    let neg = o.mul(&lsm, &mask);
    let ones_c = o.constant(tensor_ones(classes, 1));
    o.matmul(&neg, &ones_c)
}

/// Output of [`loop_stage1_loss`].
pub struct LoopStage1Output<V> {
    /// Total entropy-regularized objective `E_t[L^(t)] - β H(p)`.
    pub loss: V,
    /// Expected task loss `E_t[L^(t)]` averaged across the batch.
    pub expected_task_loss: V,
    /// Mean exit-distribution entropy `H(p)` averaged across the batch.
    pub entropy: V,
    /// Per-step exit probability tensors `p_ϕ(t | x)` each `[batch, 1]`.
    pub exit_probs: Vec<V>,
}

/// Ouro Stage I entropy-regularized adaptive exit loss (Eq. 4):
///
/// `L = mean_b [ Σ_t p(t | x_b) · L_b^(t) - β · H(p(· | x_b)) ]`
///
/// where `p(t) = λ_t · Π_{j<t} (1 - λ_j)` for `t < T - 1` and
/// `p(T - 1) = Π_{j<T-1} (1 - λ_j)`.
///
/// Each `step_losses[t]` and `lambdas[t]` must have shape `[batch, 1]`.
pub fn loop_stage1_loss<O: Ops>(
    o: &mut O,
    step_losses: &[O::Val],
    lambdas: &[O::Val],
    beta: f32,
) -> LoopStage1Output<O::Val> {
    let steps = step_losses.len();
    assert!(steps >= 1, "loop_stage1_loss: empty step_losses");
    assert_eq!(steps, lambdas.len(), "loop_stage1_loss: step_losses/lambdas len mismatch");
    let (batch, cols) = o.shape(&step_losses[0]);
    assert_eq!(cols, 1, "loop_stage1_loss: step_losses must be [batch, 1]");
    assert!(batch >= 1, "loop_stage1_loss: empty batch");

    if steps == 1 {
        let p0 = o.constant(tensor_ones(batch, 1));
        let sum_l = o.sum(&step_losses[0]);
        let expected_task_loss = o.scalar_mul(&sum_l, 1.0 / batch as f32);
        let entropy = o.constant(Tensor::zeros(1, 1));
        let loss = expected_task_loss.clone();
        return LoopStage1Output {
            loss,
            expected_task_loss,
            entropy,
            exit_probs: vec![p0],
        };
    }

    let mut surv = o.constant(tensor_ones(batch, 1));
    let mut exit_probs = Vec::with_capacity(steps);
    for t in 0..steps - 1 {
        let (lb, lc) = o.shape(&lambdas[t]);
        assert_eq!((lb, lc), (batch, 1), "loop_stage1_loss: lambda shape mismatch at step {t}");
        let p_t = o.mul(&lambdas[t], &surv);
        let neg_lam = o.scalar_mul(&lambdas[t], -1.0);
        let one_minus = o.add_scalar(&neg_lam, 1.0);
        surv = o.mul(&surv, &one_minus);
        exit_probs.push(p_t);
    }
    exit_probs.push(surv);

    let mut task_vec = o.mul(&exit_probs[0], &step_losses[0]);
    let p0_safe = o.add_scalar(&exit_probs[0], 1e-8);
    let lp0 = o.ln(&p0_safe);
    let mut neg_ent_vec = o.mul(&exit_probs[0], &lp0);

    for t in 1..steps {
        let prod = o.mul(&exit_probs[t], &step_losses[t]);
        task_vec = o.add(&task_vec, &prod);
        let pt_safe = o.add_scalar(&exit_probs[t], 1e-8);
        let lpt = o.ln(&pt_safe);
        let plp = o.mul(&exit_probs[t], &lpt);
        neg_ent_vec = o.add(&neg_ent_vec, &plp);
    }

    let inv_b = 1.0 / batch as f32;
    let task_sum = o.sum(&task_vec);
    let expected_task_loss = o.scalar_mul(&task_sum, inv_b);
    let neg_ent_sum = o.sum(&neg_ent_vec);
    let entropy = o.scalar_mul(&neg_ent_sum, -inv_b);
    let beta_ent = o.scalar_mul(&entropy, beta);
    let loss = o.sub(&expected_task_loss, &beta_ent);

    LoopStage1Output {
        loss,
        expected_task_loss,
        entropy,
        exit_probs,
    }
}

/// Hyperparameters for Ouro Stage II focused adaptive exit training (§3.4).
#[derive(Debug, Clone, Copy)]
pub struct Stage2GateConfig {
    /// Logistic steepness `k` in `w_t = σ(k · (I_t - γ))`.
    pub slope_k: f32,
    /// Marginal loss-improvement threshold `γ`.
    pub threshold_gamma: f32,
}

impl Default for Stage2GateConfig {
    fn default() -> Self {
        Self {
            slope_k: 50.0,
            threshold_gamma: 0.005,
        }
    }
}

/// Ouro Stage II focused adaptive gate loss (Eqs. 5–6).
///
/// Trains only the exit gate against detached per-step losses from a frozen
/// backbone:
/// - `I_b^(t) = max(0, L_b^(t-1) - L_b^(t))`
/// - `w_b^(t) = σ(k · (I_b^(t) - γ))` (target continuation probability)
/// - Supervises `lambdas[t - 1]` (exit probability at step `t - 1`, which
///   decides whether to exit before step `t`) with BCE:
///   `-[w · ln(1 - λ + 1e-7) + (1 - w) · ln(λ + 1e-7)]`.
pub fn loop_stage2_loss<O: Ops>(
    o: &mut O,
    detached_step_losses: &[Tensor],
    lambdas: &[O::Val],
    cfg: Stage2GateConfig,
) -> O::Val {
    let steps = detached_step_losses.len();
    assert_eq!(steps, lambdas.len(), "loop_stage2_loss: length mismatch");
    if steps <= 1 {
        return o.constant(Tensor::zeros(1, 1));
    }
    let batch = detached_step_losses[0].rows;
    assert_eq!(detached_step_losses[0].cols, 1, "loop_stage2_loss: losses must be [batch, 1]");
    assert!(batch >= 1, "loop_stage2_loss: empty batch");

    let mut total: Option<O::Val> = None;
    for t in 1..steps {
        let prev = &detached_step_losses[t - 1].data;
        let curr = &detached_step_losses[t].data;
        assert_eq!(prev.len(), batch);
        assert_eq!(curr.len(), batch);

        let mut w_data = vec![0.0f32; batch];
        let mut omw_data = vec![0.0f32; batch];
        for b in 0..batch {
            let imp = (prev[b] - curr[b]).max(0.0);
            let z = cfg.slope_k * (imp - cfg.threshold_gamma);
            let w = 1.0 / (1.0 + (-z).exp());
            w_data[b] = w;
            omw_data[b] = 1.0 - w;
        }
        let w_v = o.constant(Tensor::from_slice(&w_data, batch, 1));
        let omw_v = o.constant(Tensor::from_slice(&omw_data, batch, 1));

        let lam = &lambdas[t - 1];
        let neg_lam = o.scalar_mul(lam, -1.0);
        let cont = o.add_scalar(&neg_lam, 1.0);
        let cont_safe = o.add_scalar(&cont, 1e-7);
        let exit_safe = o.add_scalar(lam, 1e-7);
        let log_cont = o.ln(&cont_safe);
        let log_exit = o.ln(&exit_safe);
        let t1 = o.mul(&w_v, &log_cont);
        let t2 = o.mul(&omw_v, &log_exit);
        let sum_t = o.add(&t1, &t2);
        let bce = o.scalar_mul(&sum_t, -1.0);
        let bce_sum = o.sum(&bce);
        total = Some(match total {
            None => bce_sum,
            Some(acc) => o.add(&acc, &bce_sum),
        });
    }

    let inv = 1.0 / ((steps - 1) * batch) as f32;
    o.scalar_mul(&total.unwrap(), inv)
}

/// Deterministic Q-exit halting criterion (Ouro §3.2): returns `(steps_used, cdf)`
/// where `steps_used ∈ 1..=lambdas.len()` is the first step whose cumulative
/// halting probability crosses `q`.
pub fn q_exit_step(lambdas: &[f32], q: f32) -> (usize, f32) {
    let steps = lambdas.len();
    if steps == 0 {
        return (0, 0.0);
    }
    let mut surv = 1.0f32;
    let mut cdf = 0.0f32;
    for (t, &lam) in lambdas.iter().enumerate().take(steps - 1) {
        let l = lam.clamp(0.0, 1.0);
        cdf += l * surv;
        surv *= 1.0 - l;
        if cdf >= q {
            return (t + 1, cdf);
        }
    }
    (steps, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cmm::ctm::{init_log_spaced_decay, CoreOptions, Ctm, CtmCoreConfig};
    use crate::cmm::memory::{CmmConfig, CmmMemory, Reset, Residual};
    use crate::cmm::params::ParamStore;
    use modgrad_autograd::{Eager, Tape};
    use modgrad_compute::neuron::SimpleRng;
    use std::num::NonZeroU32;

    #[test]
    fn stage1_cmm_looped_exit_eager_tape_and_fd() {
        let mut store = ParamStore::new();
        let mut rng = SimpleRng::new(41);
        let cfg = CtmCoreConfig {
            d_in: 4,
            d: 8,
            m_s: 3,
            nlm_hidden: 2,
            n_sync: 10,
            out_dims: 3,
            syn_depth: 1,
        };
        let mem = CmmConfig {
            m_l: 2,
            blocks: 1,
            heads: 2,
            residual: Residual::Gated,
            cadence: NonZeroU32::MIN,
            recurrent_steps: 2,
            sandwich_norm: true,
            ..Default::default()
        };
        let ctm = Ctm::<CmmMemory>::build_with(
            "lp",
            cfg,
            CoreOptions::cmm_v4(1).with_exit_gate(true),
            &mem,
            &mut store,
            &mut rng,
        );
        init_log_spaced_decay(&mut store, 0.35, 3.0);
        for e in &store.entries.clone() {
            if e.name.ends_with("gamma") {
                for k in 0..(e.rows * e.cols) {
                    store.data[e.offset + k] = 0.35;
                }
            } else if e.name.ends_with("sink") || e.name.ends_with(".a0") {
                for k in 0..(e.rows * e.cols) {
                    store.data[e.offset + k] = 0.1 * (k as f32 + 1.0).sin();
                }
            }
        }
        let batch = 2usize;
        let x_data: Vec<f32> = (0..batch * 4).map(|i| ((i * 7 + 1) as f32 * 0.4).sin()).collect();
        let targets = vec![1usize, 2usize];
        let beta = 0.1f32;
        let max_ticks = 4usize;

        let mut ea = Eager;
        let pe = store.lift(&mut ea);
        let mut ste = ctm.init(&mut ea, &pe, batch, &Reset::Learned);
        let xe = Ctm::<CmmMemory>::input(&mut ea, &x_data, batch, 4);
        let (ye, le) = ctm.step_looped(&mut ea, &pe, &mut ste, &xe, batch, max_ticks);
        let ce_e: Vec<_> = ye.iter().map(|y| per_row_ce(&mut ea, y, &targets)).collect();
        let out_e = loop_stage1_loss(&mut ea, &ce_e, &le, beta);

        let eval = |st_data: &ParamStore| -> (f32, Vec<f32>) {
            let mut t = Tape::new();
            let p = st_data.lift_tape(&mut t);
            let mut st = ctm.init(&mut t, &p, batch, &Reset::Learned);
            let x = Ctm::<CmmMemory>::input(&mut t, &x_data, batch, 4);
            let (ys, ls) = ctm.step_looped(&mut t, &p, &mut st, &x, batch, max_ticks);
            let ces: Vec<_> = ys.iter().map(|y| per_row_ce(&mut t, y, &targets)).collect();
            let out = loop_stage1_loss(&mut t, &ces, &ls, beta);
            let lv = t.val(out.loss).data[0];
            let g = st_data.collect_grads(&t.backward(out.loss), &p);
            (lv, g)
        };
        let (loss_t, grad) = eval(&store);
        assert!(
            (out_e.loss.data[0] - loss_t).abs() < 1e-5,
            "Eager vs Tape stage1 loss: {} vs {}",
            out_e.loss.data[0],
            loss_t
        );

        let mut indices: Vec<usize> = store
            .entries
            .iter()
            .filter(|e| {
                e.name.contains(".exit.")
                    || e.name.contains("post_ln1")
                    || e.name.contains("post_ln2")
            })
            .flat_map(|e| (e.offset..e.offset + e.rows * e.cols).step_by(3))
            .collect();
        let mut probe = SimpleRng::new(53);
        for _ in 0..24 {
            indices.push(probe.below(store.data.len()));
        }
        let mut worst = 0.0f32;
        for i in indices {
            let orig = store.data[i];
            let eps = 1e-3f32;
            store.data[i] = orig + eps;
            let (lp, _) = eval(&store);
            store.data[i] = orig - eps;
            let (lm, _) = eval(&store);
            store.data[i] = orig;
            let fd = (lp - lm) / (2.0 * eps);
            let rel = (fd - grad[i]).abs() / fd.abs().max(grad[i].abs()).max(1e-2);
            if rel > 5e-2 {
                let en = store
                    .entries
                    .iter()
                    .find(|en| i >= en.offset && i < en.offset + en.rows * en.cols)
                    .unwrap();
                eprintln!(
                    "STAGE1 FD MISMATCH {} idx={} fd={} grad={} rel={}",
                    en.name,
                    i - en.offset,
                    fd,
                    grad[i],
                    rel
                );
            }
            worst = worst.max(rel);
        }
        assert!(worst < 5e-2, "stage1 FD mismatch: worst rel={worst}");
    }

    #[test]
    fn stage2_cmm_gate_loss_fd_and_q_exit() {
        let mut store = ParamStore::new();
        let mut rng = SimpleRng::new(67);
        let cfg = CtmCoreConfig {
            d_in: 4,
            d: 8,
            m_s: 3,
            nlm_hidden: 2,
            n_sync: 10,
            out_dims: 3,
            syn_depth: 1,
        };
        let mem = CmmConfig {
            m_l: 2,
            blocks: 1,
            heads: 2,
            residual: Residual::Gated,
            cadence: NonZeroU32::MIN,
            recurrent_steps: 2,
            sandwich_norm: true,
            ..Default::default()
        };
        let ctm = Ctm::<CmmMemory>::build_with(
            "s2",
            cfg,
            CoreOptions::cmm_v4(1).with_exit_gate(true),
            &mem,
            &mut store,
            &mut rng,
        );
        init_log_spaced_decay(&mut store, 0.35, 3.0);
        let batch = 2usize;
        let x_data: Vec<f32> = (0..batch * 4).map(|i| ((i * 5 + 3) as f32 * 0.3).cos()).collect();
        let targets = vec![0usize, 2usize];
        let max_ticks = 4usize;

        // Gather detached per-step losses from frozen backbone.
        let mut ea = Eager;
        let pe = store.lift(&mut ea);
        let mut ste = ctm.init(&mut ea, &pe, batch, &Reset::Learned);
        let xe = Ctm::<CmmMemory>::input(&mut ea, &x_data, batch, 4);
        let (ye, _) = ctm.step_looped(&mut ea, &pe, &mut ste, &xe, batch, max_ticks);
        let detached: Vec<Tensor> = ye.iter().map(|y| per_row_ce(&mut ea, y, &targets)).collect();
        let s2_cfg = Stage2GateConfig {
            slope_k: 20.0,
            threshold_gamma: 0.01,
        };

        let eval = |st_data: &ParamStore| -> (f32, Vec<f32>) {
            let mut t = Tape::new();
            let p = st_data.lift_tape(&mut t);
            let mut st = ctm.init(&mut t, &p, batch, &Reset::Learned);
            let x = Ctm::<CmmMemory>::input(&mut t, &x_data, batch, 4);
            let (_ys, ls) = ctm.step_looped(&mut t, &p, &mut st, &x, batch, max_ticks);
            let loss = loop_stage2_loss(&mut t, &detached, &ls, s2_cfg);
            let lv = t.val(loss).data[0];
            let g = st_data.collect_grads(&t.backward(loss), &p);
            (lv, g)
        };
        let (_, grad) = eval(&store);
        let (ew, eb) = ctm.exit_params().unwrap();
        let exit_entries: Vec<_> = store
            .entries
            .iter()
            .filter(|e| e.offset == store.entries[ew.0].offset || e.offset == store.entries[eb.0].offset)
            .cloned()
            .collect();
        assert_eq!(exit_entries.len(), 2);
        for en in &exit_entries {
            for k in 0..(en.rows * en.cols) {
                let i = en.offset + k;
                let orig = store.data[i];
                let eps = 1e-3f32;
                store.data[i] = orig + eps;
                let (lp, _) = eval(&store);
                store.data[i] = orig - eps;
                let (lm, _) = eval(&store);
                store.data[i] = orig;
                let fd = (lp - lm) / (2.0 * eps);
                let rel = (fd - grad[i]).abs() / fd.abs().max(grad[i].abs()).max(1e-2);
                assert!(
                    rel < 5e-2,
                    "stage2 exit FD mismatch {}[{}]: fd={fd} ana={} rel={rel}",
                    en.name, k, grad[i]
                );
            }
        }

        // Verify q_exit_step & step_q_exit early exit vs full depth.
        assert_eq!(q_exit_step(&[0.9, 0.5, 0.5, 0.5], 0.5).0, 1);
        assert_eq!(q_exit_step(&[0.2, 0.5, 0.5, 0.5], 0.5).0, 2);
        assert_eq!(q_exit_step(&[0.01, 0.01, 0.01, 0.01], 0.99).0, 4);

        let eb_off = store.entries[eb.0].offset;
        let orig_b = store.data[eb_off];
        // High bias -> λ ≈ 1 -> stops at tick 1 for small q.
        store.data[eb_off] = 6.0;
        let pe_hi = store.lift(&mut ea);
        let mut st_hi = ctm.init(&mut ea, &pe_hi, 1, &Reset::Learned);
        let x1 = Tensor::from_slice(&x_data[..4], 1, 4);
        let (_, ticks_early, _) = ctm.step_q_exit(&pe_hi, &mut st_hi, &x1, 4, 0.5);
        assert_eq!(ticks_early, 1);

        // Low bias -> λ ≈ 0 -> runs full depth for high q.
        store.data[eb_off] = -6.0;
        let pe_lo = store.lift(&mut ea);
        let mut st_lo = ctm.init(&mut ea, &pe_lo, 1, &Reset::Learned);
        let (_, ticks_full, _) = ctm.step_q_exit(&pe_lo, &mut st_lo, &x1, 4, 0.99);
        assert_eq!(ticks_full, 4);
        store.data[eb_off] = orig_b;
    }
}
