//! Tape-backed multi-head behavior cloning (BC), PPO clipped surrogate,
//! and CMM LeJEPA SIGReg loss helpers.

use modgrad_autograd::{Tape, Tensor, Var};
use modgrad_compute::neuron::SimpleRng;

use super::lejepa::{self, EppsPulleyGrid};

/// Descriptor for one discrete categorical head packed inside a flat `[1, D]`
/// policy output tensor `y`.
#[derive(Debug, Clone, Copy)]
pub struct HeadSpec<'a> {
    /// Starting column index within `y`.
    pub offset: usize,
    /// Number of logits in this head.
    pub width: usize,
    /// Optional action-validity mask (`false` entries receive `-1e4` logit penalty).
    pub mask: Option<&'a [bool]>,
    /// Selected action index in `0..width`.
    pub action: usize,
    /// Whether this head contributes to the joint log-prob / BC cross-entropy.
    pub active: bool,
    /// Weight applied to this head's Shannon entropy in PPO (`0.0` skips it).
    pub entropy_weight: f32,
}

/// Metrics returned by [`ppo_multihead_loss`] for a single timestep.
#[derive(Debug, Clone, Copy, Default)]
pub struct PpoStepMetrics {
    pub approx_kl: f32,
    pub entropy: f32,
    pub value_loss: f32,
}

fn masked_logits(tape: &mut Tape, y: Var, h: &HeadSpec<'_>) -> Var {
    let raw = tape.slice_cols(y, h.offset, h.width);
    if let Some(mask) = h.mask {
        debug_assert_eq!(mask.len(), h.width, "HeadSpec mask length mismatch");
        let pen: Vec<f32> = mask.iter().map(|&ok| if ok { 0.0 } else { -1e4 }).collect();
        let pv = tape.leaf(Tensor { data: pen, rows: 1, cols: h.width });
        tape.add(raw, pv)
    } else {
        raw
    }
}

/// Multi-head masked cross-entropy loss for behavior cloning on a `Tape`.
///
/// Sums `-log p_h(action_h)` across all heads with `active == true`, scaled by
/// `scale`. Returns `(scaled_loss_var, unscaled_ce_sum)`.
pub fn bc_multihead_loss(
    tape: &mut Tape,
    y: Var,
    heads: &[HeadSpec<'_>],
    scale: f32,
) -> (Var, f32) {
    let mut acc: Option<Var> = None;
    let mut ce_sum = 0.0f32;
    for h in heads {
        if !h.active {
            continue;
        }
        debug_assert!(h.action < h.width, "HeadSpec action out of bounds");
        let logits = masked_logits(tape, y, h);
        let lp = tape.log_softmax_rows(logits);
        let mut w = vec![0.0f32; h.width];
        w[h.action] = -scale;
        let wv = tape.leaf(Tensor { data: w, rows: 1, cols: h.width });
        let prod = tape.mul(lp, wv);
        let term = tape.sum(prod);
        ce_sum += if scale != 0.0 {
            tape.val(term).data[0] / scale
        } else {
            -tape.val(lp).data[h.action]
        };
        acc = Some(match acc {
            None => term,
            Some(prev) => tape.add(prev, term),
        });
    }
    let loss = acc.unwrap_or_else(|| tape.leaf(Tensor::zeros(1, 1)));
    (loss, ce_sum)
}

/// Multi-head masked PPO-Clip + entropy bonus + MSE value loss on a `Tape`.
///
/// Computes the joint log-prob across all `active` heads, applies clipped
/// policy gradient using `clip_eps`, adds `-ent_coef * scale * Σ_h w_h H_h`,
/// and adds `0.5 * vf_coef * scale * (V - ret)^2` on column `value_col`.
#[allow(clippy::too_many_arguments)]
pub fn ppo_multihead_loss(
    tape: &mut Tape,
    y: Var,
    heads: &[HeadSpec<'_>],
    value_col: usize,
    old_logp: f32,
    advantage: f32,
    ret: f32,
    clip_eps: f32,
    ent_coef: f32,
    vf_coef: f32,
    scale: f32,
) -> (Var, PpoStepMetrics) {
    let mut lps: Vec<Option<Var>> = Vec::with_capacity(heads.len());
    let mut prs: Vec<Option<Var>> = Vec::with_capacity(heads.len());
    let mut joint_lp = 0.0f32;

    for h in heads {
        if !h.active && h.entropy_weight == 0.0 {
            lps.push(None);
            prs.push(None);
            continue;
        }
        let logits = masked_logits(tape, y, h);
        let lp = tape.log_softmax_rows(logits);
        if h.active {
            debug_assert!(h.action < h.width, "HeadSpec action out of bounds");
            joint_lp += tape.val(lp).data[h.action];
        }
        let pr = if h.entropy_weight != 0.0 {
            Some(tape.softmax_rows(logits))
        } else {
            None
        };
        lps.push(Some(lp));
        prs.push(pr);
    }

    let diff = (joint_lp - old_logp).clamp(-10.0, 10.0);
    let ratio = diff.exp();
    let approx_kl = (ratio - 1.0) - diff;
    let clipped = (advantage > 0.0 && ratio > 1.0 + clip_eps)
        || (advantage < 0.0 && ratio < 1.0 - clip_eps);
    let pg_coeff = if clipped { 0.0 } else { -ratio * advantage * scale };

    let mut l_pg: Option<Var> = None;
    let mut neg_h_acc: Option<Var> = None;

    for (i, h) in heads.iter().enumerate() {
        let Some(lp) = lps[i] else { continue };
        if h.active {
            let mut w = vec![0.0f32; h.width];
            w[h.action] = pg_coeff;
            let wv = tape.leaf(Tensor { data: w, rows: 1, cols: h.width });
            let prod = tape.mul(lp, wv);
            let term = tape.sum(prod);
            l_pg = Some(match l_pg {
                None => term,
                Some(prev) => tape.add(prev, term),
            });
        }
        if h.entropy_weight != 0.0 {
            let pr = prs[i].expect("softmax computed for entropy head");
            let e_v = tape.mul(pr, lp);
            let h_raw = tape.sum(e_v);
            let h_w = if (h.entropy_weight - 1.0).abs() > 1e-6 {
                tape.scalar_mul(h_raw, h.entropy_weight)
            } else {
                h_raw
            };
            neg_h_acc = Some(match neg_h_acc {
                None => h_w,
                Some(prev) => tape.add(prev, h_w),
            });
        }
    }

    let mut total = l_pg.unwrap_or_else(|| tape.leaf(Tensor::zeros(1, 1)));
    let mut entropy = 0.0f32;
    if let Some(neg_h) = neg_h_acc {
        entropy = -tape.val(neg_h).data[0];
        let l_ent = tape.scalar_mul(neg_h, ent_coef * scale);
        total = tape.add(total, l_ent);
    }

    let val = tape.slice_cols(y, value_col, 1);
    let ret_v = tape.leaf(Tensor { data: vec![ret], rows: 1, cols: 1 });
    let dv = tape.sub(val, ret_v);
    let sq = tape.mul(dv, dv);
    let vr = tape.sum(sq);
    let value_loss = 0.5 * tape.val(vr).data[0];
    let l_vf = tape.scalar_mul(vr, 0.5 * vf_coef * scale);
    total = tape.add(total, l_vf);

    (
        total,
        PpoStepMetrics {
            approx_kl,
            entropy,
            value_loss,
        },
    )
}

/// LeJEPA SIGReg regularization bundle on CMM latent trajectory `z_vars` and
/// optional persistent Matrix LTM bank `ltm_b` (weighted `1.5×`).
#[allow(clippy::too_many_arguments)]
pub fn cmm_sigreg_loss(
    tape: &mut Tape,
    z_vars: &[Var],
    ltm_b: Option<Var>,
    d: usize,
    d_mem: usize,
    m_l: usize,
    coef: f32,
    inv_batch: f32,
    grid: &EppsPulleyGrid,
    seed: u64,
) -> Option<Var> {
    if coef <= 0.0 || z_vars.len() < 4 {
        return None;
    }
    let mut srng = SimpleRng::new(seed);
    let dz = lejepa::random_directions(d, 16, &mut srng);
    let z_mat = tape.stack_rows(z_vars);
    let sz = lejepa::sigreg(tape, &z_mat, &dz, grid);
    let mut acc = tape.scalar_mul(sz, coef * inv_batch / z_vars.len() as f32);
    if let Some(lb) = ltm_b {
        if m_l >= 2 {
            let dl = lejepa::random_directions(d_mem, 16, &mut srng);
            let sl = lejepa::sigreg(tape, &lb, &dl, grid);
            let lsl = tape.scalar_mul(sl, coef * 1.5 * inv_batch / m_l as f32);
            acc = tape.add(acc, lsl);
        }
    }
    Some(acc)
}

#[cfg(test)]
mod tests {
    use super::*;
    use modgrad_autograd::grad_check;

    #[test]
    fn bc_and_ppo_multihead_losses_match_fd() {
        let y_data = vec![0.3f32, -0.4, 0.8, 0.1, -0.2, 0.5, -0.6, 0.2, 0.7];
        let mask1 = [true, false, true, true];
        let make_heads = || {
            vec![
                HeadSpec { offset: 0, width: 4, mask: None, action: 2, active: true, entropy_weight: 1.0 },
                HeadSpec { offset: 4, width: 4, mask: Some(&mask1), action: 3, active: true, entropy_weight: 0.25 },
            ]
        };
        let scale = 0.25f32;

        // BC FD check
        let bc_eval = |ys: &[f32]| -> (f32, Vec<f32>) {
            let mut t = Tape::new();
            let yv = t.leaf(Tensor::from_slice(ys, 1, ys.len()));
            let heads = make_heads();
            let (l, _) = bc_multihead_loss(&mut t, yv, &heads, scale);
            let lv = t.val(l).data[0];
            let g = t.backward(l).get(yv).data.clone();
            (lv, g)
        };
        let (_, bc_g) = bc_eval(&y_data);
        let bc_err = grad_check(&y_data, &bc_g, |ys| bc_eval(ys).0, 1e-3);
        assert!(bc_err < 1e-2, "bc_multihead_loss FD err={bc_err}");

        // PPO FD check (unclipped point)
        let ppo_eval = |ys: &[f32]| -> (f32, Vec<f32>) {
            let mut t = Tape::new();
            let yv = t.leaf(Tensor::from_slice(ys, 1, ys.len()));
            let heads = make_heads();
            let (l, _) = ppo_multihead_loss(
                &mut t, yv, &heads, 8, -2.5, 0.8, 1.2, 0.2, 0.01, 0.25, scale,
            );
            let lv = t.val(l).data[0];
            let g = t.backward(l).get(yv).data.clone();
            (lv, g)
        };
        let (_, ppo_g) = ppo_eval(&y_data);
        let ppo_err = grad_check(&y_data, &ppo_g, |ys| ppo_eval(ys).0, 1e-3);
        assert!(ppo_err < 1e-2, "ppo_multihead_loss FD err={ppo_err}");
    }
}
