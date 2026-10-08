//! The maze Sheaf-ADMM forward pass: encode -> K ADMM sweeps -> decode.
//!
//! `encode` is per-agent and shared; the ADMM loop alternates a closed-form
//! per-agent x-update (`diagonal_prox`), an unrolled-CG consensus z-update
//! (soft/`prox` mode) coupling agents through the sheaf Laplacian, and a dual
//! y-update. The decoder reads the final x-iterate. Mirrors `sheaf_model.py`.

use crate::config::SheafConfig;
use crate::geometry::{Geometry, LoraFactors, build_edge_topo};
use crate::ops::{gelu_tanh, inverse_softplus, layer_norm, rms_norm, soft_threshold, softplus};
use crate::weights::SheafWeights;

/// Per-agent, per-batch encoder outputs (the local convex-subproblem params).
/// Public so tools (e.g. the reach-proof) can build the live `Geometry` and
/// probe the real learned Laplacian without re-running the whole forward pass.
pub struct EncOut {
    pub h: Vec<Vec<f32>>,      // [n] consensus seed  [d_v]
    pub q_diag: Vec<Vec<f32>>, // [n] [d_v]
    pub q: Vec<Vec<f32>>,      // [n] [d_v]
    pub l1: Vec<Vec<f32>>,     // [n] [d_v]
    pub upper: Vec<Vec<f32>>,  // [n] [d_v]
    pub a: Vec<Vec<f32>>,      // [n] [K*d_e*r]
    pub b: Vec<Vec<f32>>,      // [n] [K*d_v*r]
}

pub struct ForwardOut {
    /// Final x-iterate, `[N*B*d_v]` row-major `(n, b, d)`.
    pub final_x: Vec<f32>,
    /// Decoded logits, `[N*B*patch*patch*num_classes]` row-major.
    pub logits: Vec<f32>,
}

/// Run the encoder for every agent of one batch element `b`.
pub fn encode(w: &SheafWeights, patches: &[f32], n_agents: usize, batch: usize, bi: usize) -> EncOut {
    let cfg = &w.cfg;
    let e = &w.encoder;
    let plen = cfg.patch_len();
    let mut out = EncOut {
        h: Vec::with_capacity(n_agents),
        q_diag: Vec::with_capacity(n_agents),
        q: Vec::with_capacity(n_agents),
        l1: Vec::with_capacity(n_agents),
        upper: Vec::with_capacity(n_agents),
        a: Vec::with_capacity(n_agents),
        b: Vec::with_capacity(n_agents),
    };
    for n in 0..n_agents {
        let base = (n * batch + bi) * plen;
        let patch = &patches[base..base + plen];
        // flatten -> RMSNorm -> Dense -> GELU
        let x0 = rms_norm(patch, &e.input_norm_scale, cfg.rms_eps);
        let mut hid = e.dense.forward_vec(&x0);
        for v in hid.iter_mut() {
            *v = gelu_tanh(*v);
        }
        // consensus seed h = LayerNorm(comm_dense(hid))
        let comm = e.comm_dense.forward_vec(&hid);
        let h = layer_norm(&comm, &e.comm_norm.scale, &e.comm_norm.bias, cfg.ln_eps);
        // objective heads (read the hidden features)
        let mut q_diag = e.q_diag.forward_vec(&hid);
        for v in q_diag.iter_mut() {
            *v = softplus(*v) + cfg.q_epsilon;
        }
        let q = e.q.forward_vec(&hid);
        let mut l1 = e.l1.forward_vec(&hid);
        for v in l1.iter_mut() {
            *v = softplus(*v);
        }
        let mut upper = e.upper.forward_vec(&hid);
        for v in upper.iter_mut() {
            *v = softplus(*v);
        }
        // LoRA factors (read LayerNorm(hidden))
        let lora_x = layer_norm(&hid, &e.lora_pre_ln.scale, &e.lora_pre_ln.bias, cfg.ln_eps);
        let a = e.lora_a.forward_vec(&lora_x);
        let b = e.lora_b.forward_vec(&lora_x);
        out.h.push(h);
        out.q_diag.push(q_diag);
        out.q.push(q);
        out.l1.push(l1);
        out.upper.push(upper);
        out.a.push(a);
        out.b.push(b);
    }
    out
}

/// Closed-form diagonal proximal x-update for one batch element (in place into `x`).
fn x_update(cfg: &SheafConfig, enc: &EncOut, z: &[f32], y: &[f32], rho: f32, x: &mut [f32], n_agents: usize) {
    let dv = cfg.d_v;
    for n in 0..n_agents {
        for d in 0..dv {
            let idx = n * dv + d;
            let a = enc.q_diag[n][d] + rho;
            let t = (rho * (z[idx] - y[idx]) - enc.q[n][d]) / a;
            let xv = soft_threshold(t, enc.l1[n][d] / a);
            x[idx] = xv.clamp(0.0, enc.upper[n][d]);
        }
    }
}

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Unrolled batched CG for `(gamma L + rho I) z = rho z_target` (prox mode,
/// legacy warm-start `z0 = z_target`). Fixed `cfg.cg_iters` steps.
fn z_update_prox(cfg: &SheafConfig, geom: &Geometry, z_target: &[f32], rho: f32, n_agents: usize) -> Vec<f32> {
    let matvec = |w: &[f32]| -> Vec<f32> {
        let lw = geom.laplacian_apply(w, n_agents);
        (0..w.len()).map(|i| cfg.gamma * lw[i] + rho * w[i]).collect()
    };
    let b: Vec<f32> = z_target.iter().map(|&v| rho * v).collect();
    let mut x = z_target.to_vec(); // legacy init
    let ax = matvec(&x);
    let mut r: Vec<f32> = (0..b.len()).map(|i| b[i] - ax[i]).collect();
    let mut p = r.clone();
    let mut rtr = dot(&r, &r);
    for _ in 0..cfg.cg_iters {
        let ap = matvec(&p);
        let ptap = dot(&p, &ap);
        let alpha = rtr / (ptap + cfg.cg_denom_eps);
        for i in 0..x.len() {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        let rtr_new = dot(&r, &r);
        let beta = rtr_new / (rtr + cfg.cg_denom_eps);
        for i in 0..p.len() {
            p[i] = r[i] + beta * p[i];
        }
        rtr = rtr_new;
    }
    x
}

/// Full forward pass over a `[N,B,...]` batch.
pub fn forward(
    w: &SheafWeights,
    patches: &[f32],
    edges: &[(usize, usize)],
    node_pos: &[(f32, f32)],
    n_agents: usize,
    batch: usize,
    k_iters: usize,
) -> ForwardOut {
    let cfg = &w.cfg;
    let dv = cfg.d_v;
    let plen = cfg.patch_len();
    let out_len = plen; // decoder output patch = same [patch,patch,C]
    let rho = softplus(w.rho_raw + inverse_softplus(cfg.rho_init));
    let topo = build_edge_topo(edges, node_pos, cfg.num_directions);

    let mut final_x = vec![0.0f32; n_agents * batch * dv];
    let mut logits = vec![0.0f32; n_agents * batch * out_len];

    for bi in 0..batch {
        let enc = encode(w, patches, n_agents, batch, bi);
        let lora = LoraFactors { a: &enc.a, b: &enc.b };
        let geom = Geometry { cfg, rm: &w.rm, topo: &topo, lora: &lora };

        // ADMM init: x = z = h, y = 0
        let mut z: Vec<f32> = enc.h.iter().flatten().copied().collect();
        let mut x = z.clone();
        let mut y = vec![0.0f32; n_agents * dv];

        for _ in 0..k_iters {
            x_update(cfg, &enc, &z, &y, rho, &mut x, n_agents);
            // relaxation_alpha = 1.0 -> x_relaxed = x
            let z_target: Vec<f32> = (0..x.len()).map(|i| x[i] + y[i]).collect();
            z = z_update_prox(cfg, &geom, &z_target, rho, n_agents);
            for i in 0..y.len() {
                y[i] += x[i] - z[i];
            }
        }

        // stash final x and decode
        let e = &w.decoder;
        for n in 0..n_agents {
            let xf = &x[n * dv..(n + 1) * dv];
            let fx_base = (n * batch + bi) * dv;
            final_x[fx_base..fx_base + dv].copy_from_slice(xf);

            // decoder: concat(flatten(patch), x) -> RMSNorm -> Dense -> GELU -> Dense
            let pbase = (n * batch + bi) * plen;
            let mut cat = Vec::with_capacity(plen + dv);
            cat.extend_from_slice(&patches[pbase..pbase + plen]);
            cat.extend_from_slice(xf);
            let hn = rms_norm(&cat, &e.input_norm_scale, cfg.rms_eps);
            let mut hid = e.dense.forward_vec(&hn);
            for v in hid.iter_mut() {
                *v = gelu_tanh(*v);
            }
            let lg = e.output_dense.forward_vec(&hid);
            let lbase = (n * batch + bi) * out_len;
            logits[lbase..lbase + out_len].copy_from_slice(&lg);
        }
    }

    ForwardOut { final_x, logits }
}
