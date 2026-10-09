//! The maze Sheaf-ADMM forward pass, expressed on the `modgrad-autograd` tape.
//!
//! This is the SAME computation as `forward.rs` (encode → K ADMM sweeps → decode),
//! but every op records onto a `Tape`, so a single reverse pass gives gradients
//! w.r.t. all parameters — BPTT through the unrolled ADMM + conjugate-gradient
//! loop, for free. `traced_forward` runs it and reads the output values, matching
//! the eager `forward` signature so the two can be checked for numeric parity.

use std::cell::Cell;

use modgrad_autograd::{value_and_grad, Tape, Tensor, Var};

use crate::config::SheafConfig;
use crate::geometry::direction_index;
use crate::ops::{inverse_softplus, softplus, Dense};
use crate::weights::SheafWeights;

thread_local! {
    /// Test-only: when set, `x_update` skips the L1-prox soft-threshold and the
    /// upper clamp, making the x-update linear (smooth). Used to validate that the
    /// BPTT gradient matches finite differences without kink-crossing artifacts.
    static SMOOTH_X: Cell<bool> = const { Cell::new(false) };
}

/// Test hook: enable/disable the smooth (kink-free) x-update. Not for training.
pub fn set_smooth_x(on: bool) {
    SMOOTH_X.with(|c| c.set(on));
}

// ---------- lifted parameters (leaves) ----------

struct LDense {
    w: Var, // [in, out]  (transposed from Dense's [out,in])
    b: Var, // [1, out]
}

fn lift_dense(t: &mut Tape, d: &Dense) -> LDense {
    let (o, i) = (d.out_dim, d.in_dim);
    let mut wt = vec![0.0f32; i * o];
    for oo in 0..o {
        for ii in 0..i {
            wt[ii * o + oo] = d.w[oo * i + ii];
        }
    }
    LDense {
        w: t.leaf(Tensor::from_slice(&wt, i, o)),
        b: t.leaf(Tensor::from_slice(&d.b, 1, o)),
    }
}

fn dense_fwd(t: &mut Tape, x: Var, d: &LDense) -> Var {
    let m = t.matmul(x, d.w);
    t.bias_add(m, d.b)
}

fn leaf_row(t: &mut Tape, v: &[f32]) -> Var {
    t.leaf(Tensor::from_slice(v, 1, v.len()))
}

struct LEnc {
    input_norm_scale: Var,
    dense: LDense,
    comm_dense: LDense,
    comm_scale: Var,
    comm_bias: Var,
    q_diag: LDense,
    q: LDense,
    l1: LDense,
    upper: LDense,
    lora_pre_scale: Var,
    lora_pre_bias: Var,
    lora_a: LDense,
    lora_b: LDense,
}

struct LDec {
    input_norm_scale: Var,
    dense: LDense,
    output_dense: LDense,
}

struct LWeights {
    enc: LEnc,
    dec: LDec,
    rm: Vec<Var>,   // 8 base maps [d_e, d_v]
    rm_t: Vec<Var>, // their transposes [d_v, d_e]
    /// `[1,1]` raw ADMM penalty; `rho = softplus(rho_raw + invsp(rho_init))`.
    rho_raw: Var,
}

/// The ADMM penalty as a `[1,1]` tape scalar: `softplus(rho_raw + invsp(rho_init))`
/// (reference `_learned_scalar("rho_raw", rho_init, rho_learnable=True)`). Its
/// value is bit-identical to the eager `ops::softplus` path.
fn rho_var(t: &mut Tape, lw: &LWeights, cfg: &SheafConfig) -> Var {
    let shifted = t.add_scalar(lw.rho_raw, inverse_softplus(cfg.rho_init));
    t.softplus(shifted)
}

fn lift_weights(t: &mut Tape, w: &SheafWeights) -> LWeights {
    let e = &w.encoder;
    let enc = LEnc {
        input_norm_scale: leaf_row(t, &e.input_norm_scale),
        dense: lift_dense(t, &e.dense),
        comm_dense: lift_dense(t, &e.comm_dense),
        comm_scale: leaf_row(t, &e.comm_norm.scale),
        comm_bias: leaf_row(t, &e.comm_norm.bias),
        q_diag: lift_dense(t, &e.q_diag),
        q: lift_dense(t, &e.q),
        l1: lift_dense(t, &e.l1),
        upper: lift_dense(t, &e.upper),
        lora_pre_scale: leaf_row(t, &e.lora_pre_ln.scale),
        lora_pre_bias: leaf_row(t, &e.lora_pre_ln.bias),
        lora_a: lift_dense(t, &e.lora_a),
        lora_b: lift_dense(t, &e.lora_b),
    };
    let d = &w.decoder;
    let dec = LDec {
        input_norm_scale: leaf_row(t, &d.input_norm_scale),
        dense: lift_dense(t, &d.dense),
        output_dense: lift_dense(t, &d.output_dense),
    };
    let rm: Vec<Var> = w
        .rm
        .iter()
        .map(|m| t.leaf(Tensor::from_slice(m, w.cfg.d_e, w.cfg.d_v)))
        .collect();
    let rm_t: Vec<Var> = rm.iter().map(|&m| t.transpose(m)).collect();
    let rho_raw = t.leaf(Tensor::from_slice(&[w.rho_raw], 1, 1));
    LWeights { enc, dec, rm, rm_t, rho_raw }
}

// ---------- encoder ----------

struct EncVars {
    h: Var,      // [n, d_v]  consensus seed
    q_diag: Var, // [n, d_v]
    q: Var,      // [n, d_v]
    l1: Var,     // [n, d_v]
    upper: Var,  // [n, d_v]
    a: Var,      // [n, K*d_e*r]
    b: Var,      // [n, K*d_v*r]
}

fn encode(t: &mut Tape, lw: &LWeights, patch: Var, cfg: &SheafConfig) -> EncVars {
    let e = &lw.enc;
    let x0 = t.rms_norm(patch, e.input_norm_scale, cfg.rms_eps);
    let hid = {
        let d = dense_fwd(t, x0, &e.dense);
        t.gelu(d)
    };
    let comm = dense_fwd(t, hid, &e.comm_dense);
    let h = t.layer_norm(comm, e.comm_scale, e.comm_bias, cfg.ln_eps);
    let q_diag = {
        let d = dense_fwd(t, hid, &e.q_diag);
        let sp = t.softplus(d);
        t.add_scalar(sp, cfg.q_epsilon)
    };
    let q = dense_fwd(t, hid, &e.q);
    let l1 = {
        let d = dense_fwd(t, hid, &e.l1);
        t.softplus(d)
    };
    let upper = {
        let d = dense_fwd(t, hid, &e.upper);
        t.softplus(d)
    };
    let lora_x = t.layer_norm(hid, e.lora_pre_scale, e.lora_pre_bias, cfg.ln_eps);
    let a = dense_fwd(t, lora_x, &e.lora_a);
    let b = dense_fwd(t, lora_x, &e.lora_b);
    EncVars { h, q_diag, q, l1, upper, a, b }
}

// ---------- sheaf Laplacian (BATCHED over all edges) ----------

/// Per-edge sheaf factors, stacked across ALL edges into `[E, ...]` tensors so the
/// whole Laplacian is a handful of batched ops (`bmv_mm`) instead of a 272-edge
/// loop. Precomputed once per batch element (constant across ADMM/CG iterations).
/// Layouts chosen so `bmv_mm(x[E,k], w[E,m,k])` needs no per-op transpose.
struct EdgeLora {
    // u endpoint
    ruv: Var,   // [E, d_e, d_v]  base map R (for R z)
    ruvt: Var,  // [E, d_v, d_e]  Rᵀ       (for Rᵀ r)
    au: Var,    // [E, d_e, r]    A        (for A·(Bᵀz)  and adjoint reuse)
    aut: Var,   // [E, r, d_e]    Aᵀ       (for Aᵀ r)
    bu: Var,    // [E, d_v, r]    B        (for B·(Aᵀr))
    but: Var,   // [E, r, d_v]    Bᵀ       (for Bᵀ z)
    // v endpoint
    rvu: Var,
    rvut: Var,
    av: Var,
    avt: Var,
    bv: Var,
    bvt: Var,
}

/// Edge topology as parallel vectors: endpoints and the direction slot each
/// endpoint indexes for its base map + LoRA factors. Constant per graph.
pub struct EdgeTopoV {
    u: Vec<usize>,
    v: Vec<usize>,
    dir_uv: Vec<usize>,
    dir_vu: Vec<usize>,
}

/// Build the edge topology from raw edges + node positions.
pub fn build_topo(edges: &[(usize, usize)], node_pos: &[(f32, f32)], cfg: &SheafConfig) -> EdgeTopoV {
    let mut topo = EdgeTopoV { u: vec![], v: vec![], dir_uv: vec![], dir_vu: vec![] };
    for &(u, v) in edges {
        let dy = node_pos[v].0 - node_pos[u].0;
        let dx = node_pos[v].1 - node_pos[u].1;
        topo.u.push(u);
        topo.v.push(v);
        topo.dir_uv.push(direction_index(dy, dx, cfg.num_directions));
        topo.dir_vu.push(direction_index(-dy, -dx, cfg.num_directions));
    }
    topo
}

/// Stack per-direction maps (each `[a,b]`) into `[num_dirs, a*b]` for edge-gathering.
fn stack_maps(t: &mut Tape, maps: &[Var]) -> Var {
    let rows: Vec<Var> = maps
        .iter()
        .map(|&m| {
            let (r, c) = (t.val(m).rows, t.val(m).cols);
            t.reshape(m, 1, r * c)
        })
        .collect();
    t.stack_rows(&rows)
}

/// Precompute the batched per-edge factors. `stacked_rm`=[K, d_e·d_v],
/// `stacked_rmt`=[K, d_v·d_e] (built once from the maps). LoRA blocks are gathered
/// from the encoder outputs by flattening `a`=[n, K·d_e·r] to `[n·K, d_e·r]` and
/// indexing `agent·K + dir` — one gather for all edges.
fn precompute_edge_lora(
    t: &mut Tape,
    enc: &EncVars,
    topo: &EdgeTopoV,
    stacked_rm: Var,
    stacked_rmt: Var,
    n_agents: usize,
    cfg: &SheafConfig,
) -> EdgeLora {
    let (de, dv, r, kk) = (cfg.d_e, cfg.d_v, cfg.lora_rank, cfg.num_directions);
    // R maps per edge (gather by direction)
    let ruv = t.gather_rows(stacked_rm, topo.dir_uv.clone());
    let rvu = t.gather_rows(stacked_rm, topo.dir_vu.clone());
    let ruvt = t.gather_rows(stacked_rmt, topo.dir_uv.clone());
    let rvut = t.gather_rows(stacked_rmt, topo.dir_vu.clone());
    // LoRA A/B per edge: flatten [n, K·blk] -> [n·K, blk], gather agent·K + dir
    let a_flat = t.reshape(enc.a, n_agents * kk, de * r);
    let b_flat = t.reshape(enc.b, n_agents * kk, dv * r);
    let u_a: Vec<usize> = topo.u.iter().zip(&topo.dir_uv).map(|(&u, &d)| u * kk + d).collect();
    let v_a: Vec<usize> = topo.v.iter().zip(&topo.dir_vu).map(|(&v, &d)| v * kk + d).collect();
    let au = t.gather_rows(a_flat, u_a.clone());
    let av = t.gather_rows(a_flat, v_a.clone());
    let bu = t.gather_rows(b_flat, u_a);
    let bv = t.gather_rows(b_flat, v_a);
    let aut = t.batched_transpose(au, de, r);
    let avt = t.batched_transpose(av, de, r);
    let but = t.batched_transpose(bu, dv, r);
    let bvt = t.batched_transpose(bv, dv, r);
    EdgeLora { ruv, ruvt, au, aut, bu, but, rvu, rvut, av, avt, bv, bvt }
}

/// `(R + scale·A Bᵀ) z`,  z [E,d_v] -> [E,d_e], batched over all edges.
#[allow(clippy::too_many_arguments)]
fn apply_endpoint(t: &mut Tape, z: Var, ruv: Var, au: Var, but: Var, scale: f32, de: usize, dv: usize, r: usize) -> Var {
    let rz = t.bmv_mm(z, ruv, de, dv); // [E,d_e]
    let btz = t.bmv_mm(z, but, r, dv); // [E,r]
    let abtz = t.bmv_mm(btz, au, de, r); // [E,d_e]
    let sc = t.scalar_mul(abtz, scale);
    t.add(rz, sc)
}

/// `(R + scale·A Bᵀ)ᵀ resid`,  resid [E,d_e] -> [E,d_v], batched.
#[allow(clippy::too_many_arguments)]
fn adjoint_endpoint(t: &mut Tape, resid: Var, ruvt: Var, aut: Var, bu: Var, scale: f32, de: usize, dv: usize, r: usize) -> Var {
    let rtr = t.bmv_mm(resid, ruvt, dv, de); // [E,d_v]
    let atr = t.bmv_mm(resid, aut, r, de); // [E,r]
    let batr = t.bmv_mm(atr, bu, dv, r); // [E,d_v]
    let sc = t.scalar_mul(batr, scale);
    t.add(rtr, sc)
}

fn laplacian_apply(t: &mut Tape, w: Var, topo: &EdgeTopoV, lora: &EdgeLora, scale: f32, n_agents: usize, cfg: &SheafConfig) -> Var {
    let (de, dv, r) = (cfg.d_e, cfg.d_v, cfg.lora_rank);
    let zu = t.gather_rows(w, topo.u.clone()); // [E,d_v]
    let zv = t.gather_rows(w, topo.v.clone());
    let fz_u = apply_endpoint(t, zu, lora.ruv, lora.au, lora.but, scale, de, dv, r);
    let fz_v = apply_endpoint(t, zv, lora.rvu, lora.av, lora.bvt, scale, de, dv, r);
    let resid = t.sub(fz_u, fz_v); // [E,d_e]
    let cu = adjoint_endpoint(t, resid, lora.ruvt, lora.aut, lora.bu, scale, de, dv, r);
    let cv = adjoint_endpoint(t, resid, lora.rvut, lora.avt, lora.bv, scale, de, dv, r);
    let out_u = t.scatter_add_rows(cu, topo.u.clone(), n_agents);
    let out_v = t.scatter_add_rows(cv, topo.v.clone(), n_agents);
    t.sub(out_u, out_v)
}

#[allow(clippy::too_many_arguments)]
fn matvec(t: &mut Tape, w: Var, topo: &EdgeTopoV, lora: &EdgeLora, scale: f32, rho: Var, cfg: &SheafConfig, n_agents: usize) -> Var {
    let lw_out = laplacian_apply(t, w, topo, lora, scale, n_agents, cfg);
    let g_lw = t.scalar_mul(lw_out, cfg.gamma);
    let rho_w = t.broadcast_scalar_mul(w, rho);
    t.add(g_lw, rho_w)
}

// ---------- x / z / y updates ----------

fn x_update(t: &mut Tape, z: Var, y: Var, enc: &EncVars, rho: Var) -> Var {
    let zmy = t.sub(z, y);
    let rho_zmy = t.broadcast_scalar_mul(zmy, rho);
    let num = t.sub(rho_zmy, enc.q);
    // q_diag + rho (broadcast): 1·rho is exact, so this is bit-identical to add_scalar
    let (qr, qc) = (t.val(enc.q_diag).rows, t.val(enc.q_diag).cols);
    let ones = t.leaf(Tensor::from_slice(&vec![1.0f32; qr * qc], qr, qc));
    let rho_b = t.broadcast_scalar_mul(ones, rho);
    let a_denom = t.add(enc.q_diag, rho_b);
    let inv_a = t.recip(a_denom);
    let tt = t.mul(num, inv_a);
    if SMOOTH_X.with(|c| c.get()) {
        return tt; // linear, kink-free (gradcheck only)
    }
    let thr = t.mul(enc.l1, inv_a);
    // soft_threshold(tt, thr) = relu(tt - thr) - relu(-tt - thr)   (thr >= 0)
    let tm = t.sub(tt, thr);
    let neg_tt = t.scalar_mul(tt, -1.0);
    let ntm = t.sub(neg_tt, thr);
    let pos = t.relu(tm);
    let neg = t.relu(ntm);
    let st = t.sub(pos, neg);
    // clamp(st, 0, upper) = min(relu(st), upper)
    let r0 = t.relu(st);
    t.minimum(r0, enc.upper)
}

#[allow(clippy::too_many_arguments)]
fn cg_solve(
    t: &mut Tape,
    z_target: Var,
    topo: &EdgeTopoV,
    lora: &EdgeLora,
    scale: f32,
    rho: Var,
    cfg: &SheafConfig,
    n_agents: usize,
) -> Var {
    let b_rhs = t.broadcast_scalar_mul(z_target, rho);
    let mut x = z_target; // warm start z0 = z_target
    let ax = matvec(t, x, topo, lora, scale, rho, cfg, n_agents);
    let mut r = t.sub(b_rhs, ax);
    let mut p = r;
    let mut rtr = {
        let m = t.mul(r, r);
        t.sum(m)
    };
    for _ in 0..cfg.cg_iters {
        let ap = matvec(t, p, topo, lora, scale, rho, cfg, n_agents);
        let ptap = {
            let m = t.mul(p, ap);
            t.sum(m)
        };
        let denom = t.add_scalar(ptap, cfg.cg_denom_eps);
        let alpha = {
            let inv = t.recip(denom);
            t.mul(rtr, inv)
        };
        x = {
            let s = t.broadcast_scalar_mul(p, alpha);
            t.add(x, s)
        };
        r = {
            let s = t.broadcast_scalar_mul(ap, alpha);
            t.sub(r, s)
        };
        let rtr_new = {
            let m = t.mul(r, r);
            t.sum(m)
        };
        let denom2 = t.add_scalar(rtr, cfg.cg_denom_eps);
        let beta = {
            let inv = t.recip(denom2);
            t.mul(rtr_new, inv)
        };
        p = {
            let s = t.broadcast_scalar_mul(p, beta);
            t.add(r, s)
        };
        rtr = rtr_new;
    }
    x
}

// ---------- trainable params (flat <-> tape leaves) ----------

/// The `[in,out]` (tape) transpose of a Dense's `[out,in]` weight, as a Tensor.
fn dense_wt(d: &Dense) -> Tensor {
    let (o, i) = (d.out_dim, d.in_dim);
    let mut wt = vec![0.0f32; i * o];
    for oo in 0..o {
        for ii in 0..i {
            wt[ii * o + oo] = d.w[oo * i + ii];
        }
    }
    Tensor::from_slice(&wt, i, o)
}

/// Number of flat trainable parameter tensors (`param_tensors` order).
pub const N_PARAMS: usize = 35;
/// Index of the first of the `num_directions` restriction maps.
pub const RM_PARAM0: usize = 26;
/// Index of the `[1,1]` raw ADMM penalty `rho_raw` (always last).
pub const RHO_PARAM: usize = 34;

/// The ADMM penalty `rho = softplus(rho_raw + invsp(rho_init))` read from flat
/// params (`params[RHO_PARAM]`).
pub fn rho_from_params(params: &[Tensor], cfg: &SheafConfig) -> f32 {
    softplus(params[RHO_PARAM].data[0] + inverse_softplus(cfg.rho_init))
}

/// `d rho / d rho_raw = sigmoid(rho_raw + invsp(rho_init))` — the softplus chain
/// factor the hand-differentiated (fused / GPU) cores apply on the host.
pub fn rho_raw_chain(params: &[Tensor], cfg: &SheafConfig) -> f32 {
    let x = params[RHO_PARAM].data[0] + inverse_softplus(cfg.rho_init);
    1.0 / (1.0 + (-x).exp())
}

/// Flat trainable parameters in a FIXED order (mirrored exactly by
/// `rebuild_weights`): encoder, decoder, the restriction maps (from
/// `RM_PARAM0`), then the learnable ADMM penalty `rho_raw` as a `[1,1]` tensor
/// at `RHO_PARAM` (reference `rho_learnable: True`).
pub fn param_tensors(w: &SheafWeights) -> Vec<Tensor> {
    let e = &w.encoder;
    let d = &w.decoder;
    let mut v: Vec<Tensor> = Vec::new();
    let row = |s: &[f32]| Tensor::from_slice(s, 1, s.len());
    let mut push_dense = |v: &mut Vec<Tensor>, ld: &Dense| {
        v.push(dense_wt(ld));
        v.push(Tensor::from_slice(&ld.b, 1, ld.out_dim));
    };
    v.push(row(&e.input_norm_scale));
    push_dense(&mut v, &e.dense);
    push_dense(&mut v, &e.comm_dense);
    v.push(row(&e.comm_norm.scale));
    v.push(row(&e.comm_norm.bias));
    push_dense(&mut v, &e.q_diag);
    push_dense(&mut v, &e.q);
    push_dense(&mut v, &e.l1);
    push_dense(&mut v, &e.upper);
    v.push(row(&e.lora_pre_ln.scale));
    v.push(row(&e.lora_pre_ln.bias));
    push_dense(&mut v, &e.lora_a);
    push_dense(&mut v, &e.lora_b);
    v.push(row(&d.input_norm_scale));
    push_dense(&mut v, &d.dense);
    push_dense(&mut v, &d.output_dense);
    for m in &w.rm {
        v.push(Tensor::from_slice(m, w.cfg.d_e, w.cfg.d_v));
    }
    v.push(Tensor::from_slice(&[w.rho_raw], 1, 1));
    debug_assert_eq!(v.len(), N_PARAMS);
    v
}

fn take(p: &[Var], i: &mut usize) -> Var {
    let v = p[*i];
    *i += 1;
    v
}

/// Rebuild the lifted-weights struct from param leaves `p` (same order as
/// `param_tensors`); derives Rᵀ via `transpose` so map gradients tie.
fn rebuild_weights(t: &mut Tape, p: &[Var], cfg: &SheafConfig) -> LWeights {
    let mut i = 0usize;
    let enc = LEnc {
        input_norm_scale: take(p, &mut i),
        dense: LDense { w: take(p, &mut i), b: take(p, &mut i) },
        comm_dense: LDense { w: take(p, &mut i), b: take(p, &mut i) },
        comm_scale: take(p, &mut i),
        comm_bias: take(p, &mut i),
        q_diag: LDense { w: take(p, &mut i), b: take(p, &mut i) },
        q: LDense { w: take(p, &mut i), b: take(p, &mut i) },
        l1: LDense { w: take(p, &mut i), b: take(p, &mut i) },
        upper: LDense { w: take(p, &mut i), b: take(p, &mut i) },
        lora_pre_scale: take(p, &mut i),
        lora_pre_bias: take(p, &mut i),
        lora_a: LDense { w: take(p, &mut i), b: take(p, &mut i) },
        lora_b: LDense { w: take(p, &mut i), b: take(p, &mut i) },
    };
    let dec = LDec {
        input_norm_scale: take(p, &mut i),
        dense: LDense { w: take(p, &mut i), b: take(p, &mut i) },
        output_dense: LDense { w: take(p, &mut i), b: take(p, &mut i) },
    };
    let rm: Vec<Var> = (0..cfg.num_directions).map(|_| take(p, &mut i)).collect();
    let rm_t: Vec<Var> = rm.iter().map(|&m| t.transpose(m)).collect();
    let rho_raw = take(p, &mut i);
    assert_eq!(i, p.len(), "param count mismatch: consumed {i} of {} (expected {N_PARAMS}, rho_raw last)", p.len());
    LWeights { enc, dec, rm, rm_t, rho_raw }
}

/// Decode one x-iterate to per-agent logits `[n_agents, patch_len]`:
/// concat(patch, x) -> RMSNorm -> Dense -> GELU -> Dense.
fn decode_logits(t: &mut Tape, lw: &LWeights, patch_leaf: Var, x: Var, cfg: &SheafConfig) -> Var {
    let cat = t.hcat(patch_leaf, x);
    let hn = t.rms_norm(cat, lw.dec.input_norm_scale, cfg.rms_eps);
    let hid = {
        let d = dense_fwd(t, hn, &lw.dec.dense);
        t.gelu(d)
    };
    dense_fwd(t, hid, &lw.dec.output_dense)
}

/// Like `forward_batch_logits`, but decodes the x-iterate after each of the last
/// `loss_window` ADMM sweeps (the reference's windowed readout, `loss_window: 4`
/// in maze_sheaf.yaml). Returns `[batch][window]` Vars, window in sweep order
/// (last element = the final iterate). `loss_window=1` is exactly the old
/// final-only readout.
#[allow(clippy::too_many_arguments)]
fn forward_batch_logits_window(
    t: &mut Tape,
    lw: &LWeights,
    patches: &[f32],
    topo: &EdgeTopoV,
    cfg: &SheafConfig,
    scale: f32,
    n_agents: usize,
    batch: usize,
    k_iters: usize,
    loss_window: usize,
) -> Vec<Vec<Var>> {
    let (dv, plen) = (cfg.d_v, cfg.patch_len());
    let rho = rho_var(t, lw, cfg);
    // stacked restriction maps (once): [K, d_e·d_v] and [K, d_v·d_e]
    let stacked_rm = stack_maps(t, &lw.rm);
    let stacked_rmt = stack_maps(t, &lw.rm_t);
    let tail_start = k_iters.saturating_sub(loss_window.max(1));
    let mut out = Vec::with_capacity(batch);
    for bi in 0..batch {
        let mut pbuf = vec![0.0f32; n_agents * plen];
        for n in 0..n_agents {
            let base = (n * batch + bi) * plen;
            pbuf[n * plen..(n + 1) * plen].copy_from_slice(&patches[base..base + plen]);
        }
        let patch_leaf = t.leaf(Tensor::from_slice(&pbuf, n_agents, plen));
        let enc = encode(t, lw, patch_leaf, cfg);
        let lora = precompute_edge_lora(t, &enc, topo, stacked_rm, stacked_rmt, n_agents, cfg);
        let mut z = enc.h;
        let mut x; // assigned by the first sweep (k_iters >= 1)
        let mut y = t.leaf(Tensor::zeros(n_agents, dv));
        let mut window = Vec::with_capacity(loss_window.max(1));
        for k in 0..k_iters {
            x = x_update(t, z, y, &enc, rho);
            let z_target = t.add(x, y);
            z = cg_solve(t, z_target, topo, &lora, scale, rho, cfg, n_agents);
            let xz = t.sub(x, z);
            y = t.add(y, xz);
            if k >= tail_start {
                window.push(decode_logits(t, lw, patch_leaf, x, cfg));
            }
        }
        out.push(window);
    }
    out
}

/// Build the per-batch-element decoder logits on a shared tape (weights lifted
/// once). Each returned Var is `[n_agents, patch_len]` (final iterate only —
/// the `loss_window=1` case of `forward_batch_logits_window`).
#[allow(clippy::too_many_arguments)]
fn forward_batch_logits(
    t: &mut Tape,
    lw: &LWeights,
    patches: &[f32],
    topo: &EdgeTopoV,
    cfg: &SheafConfig,
    scale: f32,
    n_agents: usize,
    batch: usize,
    k_iters: usize,
) -> Vec<Var> {
    forward_batch_logits_window(t, lw, patches, topo, cfg, scale, n_agents, batch, k_iters, 1)
        .into_iter()
        .map(|mut w| w.pop().expect("k_iters >= 1"))
        .collect()
}

/// Value + gradient of a scalar loss over the maze forward, w.r.t. all flat
/// params (same order as `param_tensors`). `loss_fn` receives the per-batch
/// logits Vars (`[n_agents, patch_len]` each) and returns a scalar loss Var.
/// This is the BPTT training entry point: one reverse pass through the unrolled
/// ADMM + CG. The ADMM penalty is the learnable `params[RHO_PARAM]`.
#[allow(clippy::too_many_arguments)]
pub fn value_and_grad_logits<L>(
    params: &[Tensor],
    patches: &[f32],
    topo: &EdgeTopoV,
    cfg: &SheafConfig,
    n_agents: usize,
    batch: usize,
    k_iters: usize,
    loss_fn: L,
) -> (f32, Vec<Tensor>)
where
    L: FnOnce(&mut Tape, &[Var]) -> Var,
{
    let scale = cfg.lora_alpha / cfg.lora_rank as f32;
    let f = move |t: &mut Tape, p: &[Var], _inp: &[Var]| -> Var {
        let lw = rebuild_weights(t, p, cfg);
        let logits = forward_batch_logits(t, &lw, patches, topo, cfg, scale, n_agents, batch, k_iters);
        loss_fn(t, &logits)
    };
    value_and_grad(params, &[], f)
}

/// As `value_and_grad_logits`, but with the reference's WINDOWED readout: the
/// x-iterate is decoded after each of the last `loss_window` ADMM sweeps and the
/// loss closure receives `[batch][window]` logit Vars (window in sweep order,
/// last = final iterate). This is the training entry matching maze_sheaf.yaml's
/// `loss_window: 4`. `loss_window=1` reduces exactly to `value_and_grad_logits`.
#[allow(clippy::too_many_arguments)]
pub fn value_and_grad_logits_window<L>(
    params: &[Tensor],
    patches: &[f32],
    topo: &EdgeTopoV,
    cfg: &SheafConfig,
    n_agents: usize,
    batch: usize,
    k_iters: usize,
    loss_window: usize,
    loss_fn: L,
) -> (f32, Vec<Tensor>)
where
    L: FnOnce(&mut Tape, &[Vec<Var>]) -> Var,
{
    let scale = cfg.lora_alpha / cfg.lora_rank as f32;
    let f = move |t: &mut Tape, p: &[Var], _inp: &[Var]| -> Var {
        let lw = rebuild_weights(t, p, cfg);
        let logits =
            forward_batch_logits_window(t, &lw, patches, topo, cfg, scale, n_agents, batch, k_iters, loss_window);
        loss_fn(t, &logits)
    };
    value_and_grad(params, &[], f)
}

/// Like `forward_batch_logits`, but also accumulates a CONTRACTIVITY PENALTY:
/// the mean squared state-increment `‖Δs‖²`, `s=(x,z,y)`, over the last
/// `resid_tail` ADMM sweeps. Driving this → 0 forces the iterate to stop moving
/// by sweep K — i.e. to actually reach a fixed point (a first-order, double-
/// backward-free surrogate for `ρ(J)<1`, so it trains with one reverse pass).
/// Returns `(per-batch logit Vars, penalty Var[1,1])`.
#[allow(clippy::too_many_arguments)]
fn forward_batch_logits_resid(
    t: &mut Tape,
    lw: &LWeights,
    patches: &[f32],
    topo: &EdgeTopoV,
    cfg: &SheafConfig,
    scale: f32,
    n_agents: usize,
    batch: usize,
    k_iters: usize,
    resid_tail: usize,
) -> (Vec<Var>, Var) {
    let (dv, plen) = (cfg.d_v, cfg.patch_len());
    let rho = rho_var(t, lw, cfg);
    let stacked_rm = stack_maps(t, &lw.rm);
    let stacked_rmt = stack_maps(t, &lw.rm_t);
    let tail_start = k_iters.saturating_sub(resid_tail);
    let mut out = Vec::with_capacity(batch);
    let mut penalty: Option<Var> = None;
    let sq = |t: &mut Tape, a: Var, b: Var| -> Var {
        let d = t.sub(a, b);
        let m = t.mul(d, d);
        t.sum(m)
    };
    for bi in 0..batch {
        let mut pbuf = vec![0.0f32; n_agents * plen];
        for n in 0..n_agents {
            let base = (n * batch + bi) * plen;
            pbuf[n * plen..(n + 1) * plen].copy_from_slice(&patches[base..base + plen]);
        }
        let patch_leaf = t.leaf(Tensor::from_slice(&pbuf, n_agents, plen));
        let enc = encode(t, lw, patch_leaf, cfg);
        let lora = precompute_edge_lora(t, &enc, topo, stacked_rm, stacked_rmt, n_agents, cfg);
        let mut z = enc.h;
        let mut x = z;
        let mut y = t.leaf(Tensor::zeros(n_agents, dv));
        for k in 0..k_iters {
            let xp = x_update(t, z, y, &enc, rho);
            let z_target = t.add(xp, y);
            let zp = cg_solve(t, z_target, topo, &lora, scale, rho, cfg, n_agents);
            let xz = t.sub(xp, zp);
            let yp = t.add(y, xz);
            if k >= tail_start {
                let dxx = sq(t, xp, x);
                let dzz = sq(t, zp, z);
                let dyy = sq(t, yp, y);
                let s1 = t.add(dxx, dzz);
                let s2 = t.add(s1, dyy);
                penalty = Some(match penalty {
                    Some(p) => t.add(p, s2),
                    None => s2,
                });
            }
            x = xp;
            z = zp;
            y = yp;
        }
        let cat = t.hcat(patch_leaf, x);
        let hn = t.rms_norm(cat, lw.dec.input_norm_scale, cfg.rms_eps);
        let hid = {
            let d = dense_fwd(t, hn, &lw.dec.dense);
            t.gelu(d)
        };
        out.push(dense_fwd(t, hid, &lw.dec.output_dense));
    }
    // normalize to a mean over (batch · tail · 3 blocks · n_agents · d_v) elements
    let tail = k_iters - tail_start;
    let count = (batch * tail.max(1) * 3 * n_agents * dv) as f32;
    let penalty = match penalty {
        Some(p) => t.scalar_mul(p, 1.0 / count),
        None => t.leaf(Tensor::zeros(1, 1)),
    };
    (out, penalty)
}

/// BPTT training step with a contractivity penalty: total = task + λ·resid, where
/// `resid` is the mean late-sweep `‖Δs‖²` (see `forward_batch_logits_resid`).
/// Returns `(total_loss, task_loss, resid_penalty, d total / d params)` so the
/// probe can watch task accuracy and contractivity move independently.
#[allow(clippy::too_many_arguments)]
pub fn value_and_grad_logits_contractive<L>(
    params: &[Tensor],
    patches: &[f32],
    topo: &EdgeTopoV,
    cfg: &SheafConfig,
    n_agents: usize,
    batch: usize,
    k_iters: usize,
    resid_lambda: f32,
    resid_tail: usize,
    loss_fn: L,
) -> (f32, f32, f32, Vec<Tensor>)
where
    L: FnOnce(&mut Tape, &[Var]) -> Var,
{
    let scale = cfg.lora_alpha / cfg.lora_rank as f32;
    let mut t = Tape::new();
    let pv: Vec<Var> = params.iter().map(|x| t.leaf(x.clone())).collect();
    let lw = rebuild_weights(&mut t, &pv, cfg);
    let (logits, penalty) =
        forward_batch_logits_resid(&mut t, &lw, patches, topo, cfg, scale, n_agents, batch, k_iters, resid_tail);
    let task = loss_fn(&mut t, &logits);
    let task_v = t.val(task).data[0];
    let pen_v = t.val(penalty).data[0];
    let total = {
        let lp = t.scalar_mul(penalty, resid_lambda);
        t.add(task, lp)
    };
    let total_v = t.val(total).data[0];
    let grads = t.backward(total);
    let pg = pv.iter().map(|v| grads.get(*v).clone()).collect();
    (total_v, task_v, pen_v, pg)
}

/// Forward-only scalar loss (no backward) — for finite-difference checks and eval.
#[allow(clippy::too_many_arguments)]
pub fn loss_logits<L>(
    params: &[Tensor],
    patches: &[f32],
    topo: &EdgeTopoV,
    cfg: &SheafConfig,
    n_agents: usize,
    batch: usize,
    k_iters: usize,
    loss_fn: L,
) -> f32
where
    L: FnOnce(&mut Tape, &[Var]) -> Var,
{
    let scale = cfg.lora_alpha / cfg.lora_rank as f32;
    let mut t = Tape::new();
    let pv: Vec<Var> = params.iter().map(|x| t.leaf(x.clone())).collect();
    let lw = rebuild_weights(&mut t, &pv, cfg);
    let logits = forward_batch_logits(&mut t, &lw, patches, topo, cfg, scale, n_agents, batch, k_iters);
    let l = loss_fn(&mut t, &logits);
    t.val(l).data[0]
}

/// Inference from flat params (same order as `param_tensors`): runs the maze
/// forward and returns logits in the `[N*B*patch_len]` row-major layout
/// (`base = (agent*batch + bi)*patch_len`) that `maze::reassemble_argmax`
/// consumes. Records a tape but takes no backward — this keeps flat params the
/// single source of truth for BOTH `value_and_grad_logits` (training) and
/// inference, so an in-browser sleep step and the solve it feeds stay coherent.
#[allow(clippy::too_many_arguments)]
pub fn forward_logits(
    params: &[Tensor],
    patches: &[f32],
    topo: &EdgeTopoV,
    cfg: &SheafConfig,
    n_agents: usize,
    batch: usize,
    k_iters: usize,
) -> Vec<f32> {
    let scale = cfg.lora_alpha / cfg.lora_rank as f32;
    let plen = cfg.patch_len();
    let mut t = Tape::new();
    let pv: Vec<Var> = params.iter().map(|x| t.leaf(x.clone())).collect();
    let lw = rebuild_weights(&mut t, &pv, cfg);
    let logits = forward_batch_logits(&mut t, &lw, patches, topo, cfg, scale, n_agents, batch, k_iters);
    let mut out = vec![0.0f32; n_agents * batch * plen];
    for (bi, &lg) in logits.iter().enumerate() {
        let lv = &t.val(lg).data;
        for n in 0..n_agents {
            let dst = (n * batch + bi) * plen;
            out[dst..dst + plen].copy_from_slice(&lv[n * plen..(n + 1) * plen]);
        }
    }
    out
}

// ---------- contraction diagnostics (piece 0) ----------

fn l2(v: &[f32]) -> f32 {
    (v.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>()).sqrt() as f32
}
fn l2diff(a: &[f32], b: &[f32]) -> f32 {
    (a.iter().zip(b).map(|(x, y)| { let d = (x - y) as f64; d * d }).sum::<f64>()).sqrt() as f32
}

/// Damping knobs that reshape the ADMM sweep toward a contraction (piece 0).
/// Defaults = the trained model's native sweep (no damping).
#[derive(Clone, Copy)]
pub struct Damping {
    /// Multiply the ADMM penalty `ρ` (>1 tightens the x-prox denom `q_diag+ρ`
    /// and the z-solve `(γL+ρI)`, weakening the coupling — changes the eigenvalues).
    pub rho_scale: f32,
    /// Dual ascent step `y ← y + η(x−z)` (η<1 under-relaxes the dual — the usual
    /// source of the expansive ADMM mode).
    pub dual_eta: f32,
    /// Krasnosel'skii–Mann state averaging `s ← (1−λ)s + λ·T(s)` (λ<1 averages
    /// toward the previous iterate; helps near-unit-circle modes, not real >1).
    pub km_lambda: f32,
}
impl Default for Damping {
    fn default() -> Self {
        Damping { rho_scale: 1.0, dual_eta: 1.0, km_lambda: 1.0 }
    }
}

/// One damped ADMM sweep `s=(x,z,y) ↦ s'` on the tape (shared by warm-up and the
/// Jacobian measurement so the operating point matches the map being probed).
#[allow(clippy::too_many_arguments)]
fn damped_sweep(
    t: &mut Tape,
    x: Var,
    z: Var,
    y: Var,
    enc: &EncVars,
    topo: &EdgeTopoV,
    lora: &EdgeLora,
    scale: f32,
    rho: Var,
    cfg: &SheafConfig,
    n_agents: usize,
    damp: Damping,
) -> (Var, Var, Var) {
    let xp0 = x_update(t, z, y, enc, rho);
    let z_target = t.add(xp0, y);
    let zp0 = cg_solve(t, z_target, topo, lora, scale, rho, cfg, n_agents);
    let xz = t.sub(xp0, zp0);
    let dy = if (damp.dual_eta - 1.0).abs() < 1e-9 { xz } else { t.scalar_mul(xz, damp.dual_eta) };
    let yp0 = t.add(y, dy);
    // Krasnosel'skii–Mann averaging toward the previous state (λ=1 ⇒ no-op).
    if (damp.km_lambda - 1.0).abs() < 1e-9 {
        (xp0, zp0, yp0)
    } else {
        let l = damp.km_lambda;
        let lerp = |t: &mut Tape, old: Var, new: Var| -> Var {
            let a = t.scalar_mul(old, 1.0 - l);
            let b = t.scalar_mul(new, l);
            t.add(a, b)
        };
        let xp = lerp(t, x, xp0);
        let zp = lerp(t, z, zp0);
        let yp = lerp(t, y, yp0);
        (xp, zp, yp)
    }
}

/// Diagnostics for whether the ADMM sweep is a contraction at its operating point.
pub struct ContractionReport {
    /// Spectral radius ρ(J) of the sweep Jacobian `J = ∂s'/∂s`, `s=(x,z,y)`,
    /// estimated by power iteration on `Jᵀ`. `< 1` ⇔ contraction ⇔ the
    /// implicit-diff (Neumann) backward converges; `≥ 1` ⇔ it does not.
    pub rho: f32,
    /// Forward residual ratios `‖Δs_k‖ / ‖Δs_{k-1}‖` across the warm-up sweeps —
    /// a cheap independent read: settling `< 1` ⇒ the forward is converging.
    pub resid_ratios: Vec<f32>,
}

/// Measure the ADMM sweep's contraction factor for one batch element `bi`.
///
/// The sweep `s = (x, z, y) ↦ s'` is a fixed map (the encoder outputs are
/// constant in the state), so its Jacobian at the operating point reached after
/// `k_warm` sweeps has a well-defined spectral radius. We estimate it with
/// `power_iters` power-iteration steps on `Jᵀ`, each step a single
/// `backward_seeded` of ONE recorded sweep — i.e. exactly the operator the
/// implicit-diff Neumann solve iterates. This is the honest "does our forward
/// actually converge" measurement that gates piece 1 on the real Sheaf model.
#[allow(clippy::too_many_arguments)]
pub fn admm_spectral_radius(
    w: &SheafWeights,
    patches: &[f32],
    edges: &[(usize, usize)],
    node_pos: &[(f32, f32)],
    n_agents: usize,
    batch: usize,
    bi: usize,
    k_warm: usize,
    power_iters: usize,
) -> ContractionReport {
    admm_spectral_radius_damped(w, patches, edges, node_pos, n_agents, batch, bi, k_warm, power_iters, Damping::default())
}

/// As `admm_spectral_radius`, but runs the sweep under `damp` (piece-0 search:
/// find the damping that pulls ρ(J) below 1 without wrecking the solve).
#[allow(clippy::too_many_arguments)]
pub fn admm_spectral_radius_damped(
    w: &SheafWeights,
    patches: &[f32],
    edges: &[(usize, usize)],
    node_pos: &[(f32, f32)],
    n_agents: usize,
    batch: usize,
    bi: usize,
    k_warm: usize,
    power_iters: usize,
    damp: Damping,
) -> ContractionReport {
    let cfg = &w.cfg;
    let topo = build_topo(edges, node_pos, cfg);
    spectral_core(
        |t| lift_weights(t, w),
        patches, &topo, cfg, n_agents, batch, bi, k_warm, power_iters, damp,
    )
}

/// As `admm_spectral_radius`, but driven from FLAT params (same order as
/// `param_tensors`) instead of a `SheafWeights` — so a fine-tune loop can measure
/// ρ(J) of the params it is currently updating, with no re-import. The ADMM
/// penalty comes from `params[RHO_PARAM]`.
#[allow(clippy::too_many_arguments)]
pub fn admm_spectral_radius_params(
    params: &[Tensor],
    patches: &[f32],
    topo: &EdgeTopoV,
    cfg: &SheafConfig,
    n_agents: usize,
    batch: usize,
    bi: usize,
    k_warm: usize,
    power_iters: usize,
) -> ContractionReport {
    spectral_core(
        |t| {
            let pv: Vec<Var> = params.iter().map(|x| t.leaf(x.clone())).collect();
            rebuild_weights(t, &pv, cfg)
        },
        patches, topo, cfg, n_agents, batch, bi, k_warm, power_iters, Damping::default(),
    )
}

/// Shared spectral-radius core: `build` lifts the weights onto a tape (from a
/// `SheafWeights` or from flat param leaves — called once per tape). The ADMM
/// penalty (from the lifted weights) is scaled by `damp.rho_scale` here.
#[allow(clippy::too_many_arguments)]
fn spectral_core(
    build: impl Fn(&mut Tape) -> LWeights,
    patches: &[f32],
    topo: &EdgeTopoV,
    cfg: &SheafConfig,
    n_agents: usize,
    batch: usize,
    bi: usize,
    k_warm: usize,
    power_iters: usize,
    damp: Damping,
) -> ContractionReport {
    let (dv, plen) = (cfg.d_v, cfg.patch_len());
    let scale = cfg.lora_alpha / cfg.lora_rank as f32;
    let sdim = n_agents * dv;

    // this batch element's patches, contiguous [n_agents, plen]
    let mut pbuf = vec![0.0f32; n_agents * plen];
    for n in 0..n_agents {
        let base = (n * batch + bi) * plen;
        pbuf[n * plen..(n + 1) * plen].copy_from_slice(&patches[base..base + plen]);
    }

    // ── warm-up: k_warm sweeps, capture the operating-point state + residual ratios ──
    let (x0, z0, y0, resid_ratios) = {
        let mut t = Tape::new();
        let lw = build(&mut t);
        let rho = {
            let r = rho_var(&mut t, &lw, cfg);
            t.scalar_mul(r, damp.rho_scale)
        };
        let patch_leaf = t.leaf(Tensor::from_slice(&pbuf, n_agents, plen));
        let stacked_rm = stack_maps(&mut t, &lw.rm);
        let stacked_rmt = stack_maps(&mut t, &lw.rm_t);
        let enc = encode(&mut t, &lw, patch_leaf, cfg);
        let lora = precompute_edge_lora(&mut t, &enc, &topo, stacked_rm, stacked_rmt, n_agents, cfg);
        let mut z = enc.h;
        let mut x = z;
        let mut y = t.leaf(Tensor::zeros(n_agents, dv));
        let mut prev: Option<Vec<f32>> = None;
        let mut prev_delta = 0.0f32;
        let mut ratios = Vec::new();
        for _ in 0..k_warm {
            let (xp, zp, yp) = damped_sweep(&mut t, x, z, y, &enc, &topo, &lora, scale, rho, cfg, n_agents, damp);
            x = xp;
            z = zp;
            y = yp;
            let mut s = Vec::with_capacity(3 * sdim);
            s.extend_from_slice(&t.val(x).data);
            s.extend_from_slice(&t.val(z).data);
            s.extend_from_slice(&t.val(y).data);
            if let Some(p) = &prev {
                let delta = l2diff(&s, p);
                if prev_delta > 1e-12 {
                    ratios.push(delta / prev_delta);
                }
                prev_delta = delta;
            }
            prev = Some(s);
        }
        (t.val(x).data.clone(), t.val(z).data.clone(), t.val(y).data.clone(), ratios)
    };

    // ── measurement tape: ONE sweep from fresh state leaves x0,z0,y0 ──
    let mut t = Tape::new();
    let lw = build(&mut t);
    let rho = {
        let r = rho_var(&mut t, &lw, cfg);
        t.scalar_mul(r, damp.rho_scale)
    };
    let patch_leaf = t.leaf(Tensor::from_slice(&pbuf, n_agents, plen));
    let stacked_rm = stack_maps(&mut t, &lw.rm);
    let stacked_rmt = stack_maps(&mut t, &lw.rm_t);
    let enc = encode(&mut t, &lw, patch_leaf, cfg);
    let lora = precompute_edge_lora(&mut t, &enc, &topo, stacked_rm, stacked_rmt, n_agents, cfg);
    let x = t.leaf(Tensor::from_slice(&x0, n_agents, dv));
    let z = t.leaf(Tensor::from_slice(&z0, n_agents, dv));
    let y = t.leaf(Tensor::from_slice(&y0, n_agents, dv));
    let (xp, zp, yp) = damped_sweep(&mut t, x, z, y, &enc, &topo, &lora, scale, rho, cfg, n_agents, damp);
    // combined output root [1, 3·sdim], blocks ordered [x'; z'; y']
    let xp_r = t.reshape(xp, 1, sdim);
    let zp_r = t.reshape(zp, 1, sdim);
    let yp_r = t.reshape(yp, 1, sdim);
    let stacked = t.stack_rows(&[xp_r, zp_r, yp_r]);
    let s_out = t.reshape(stacked, 1, 3 * sdim);

    // power iteration on Jᵀ: v ← Jᵀv / ‖Jᵀv‖, ρ = ‖Jᵀv‖ (v unit) at convergence
    let dim = 3 * sdim;
    let mut v = vec![0.0f32; dim];
    for (i, vi) in v.iter_mut().enumerate() {
        *vi = ((i as f32 * 0.61803398875).fract() - 0.5) * 2.0; // deterministic, non-degenerate
    }
    let nv = l2(&v);
    for vi in v.iter_mut() {
        *vi /= nv;
    }
    let mut rho_est = 0.0f32;
    for _ in 0..power_iters {
        let g = t.backward_seeded(s_out, &v);
        let mut jtv = Vec::with_capacity(dim);
        jtv.extend_from_slice(&g.get(x).data);
        jtv.extend_from_slice(&g.get(z).data);
        jtv.extend_from_slice(&g.get(y).data);
        rho_est = l2(&jtv);
        if rho_est < 1e-30 {
            break;
        }
        for i in 0..dim {
            v[i] = jtv[i] / rho_est;
        }
    }

    ContractionReport { rho: rho_est, resid_ratios }
}

// ---------- full forward (value-only, for parity) ----------

/// Traced maze forward. Returns `(final_x, logits)` in the same `[N*B*·]`
/// row-major layout as the eager `forward`, computed on a tape.
#[allow(clippy::too_many_arguments)]
pub fn traced_forward(
    w: &SheafWeights,
    patches: &[f32],
    edges: &[(usize, usize)],
    node_pos: &[(f32, f32)],
    n_agents: usize,
    batch: usize,
    k_iters: usize,
) -> (Vec<f32>, Vec<f32>) {
    let cfg = &w.cfg;
    let (dv, plen) = (cfg.d_v, cfg.patch_len());
    let out_len = plen;
    let scale = cfg.lora_alpha / cfg.lora_rank as f32;

    let topo = build_topo(edges, node_pos, cfg);

    let mut final_x = vec![0.0f32; n_agents * batch * dv];
    let mut logits = vec![0.0f32; n_agents * batch * out_len];

    for bi in 0..batch {
        let mut t = Tape::new();
        let lw = lift_weights(&mut t, w);
        let rho = rho_var(&mut t, &lw, cfg);

        // gather this batch element's patches into a contiguous [n_agents, plen] leaf
        let mut pbuf = vec![0.0f32; n_agents * plen];
        for n in 0..n_agents {
            let base = (n * batch + bi) * plen;
            pbuf[n * plen..(n + 1) * plen].copy_from_slice(&patches[base..base + plen]);
        }
        let patch_leaf = t.leaf(Tensor::from_slice(&pbuf, n_agents, plen));

        let stacked_rm = stack_maps(&mut t, &lw.rm);
        let stacked_rmt = stack_maps(&mut t, &lw.rm_t);
        let enc = encode(&mut t, &lw, patch_leaf, cfg);
        let lora = precompute_edge_lora(&mut t, &enc, &topo, stacked_rm, stacked_rmt, n_agents, cfg);

        // ADMM: x = z = h, y = 0
        let mut z = enc.h;
        let mut x = z;
        let mut y = t.leaf(Tensor::zeros(n_agents, dv));
        for _ in 0..k_iters {
            x = x_update(&mut t, z, y, &enc, rho);
            let z_target = t.add(x, y);
            z = cg_solve(&mut t, z_target, &topo, &lora, scale, rho, cfg, n_agents);
            let xz = t.sub(x, z);
            y = t.add(y, xz);
        }

        // read final x
        let xv = t.val(x).data.clone();
        for n in 0..n_agents {
            let fx_base = (n * batch + bi) * dv;
            final_x[fx_base..fx_base + dv].copy_from_slice(&xv[n * dv..(n + 1) * dv]);
        }

        // decode: concat(patch, x) -> RMSNorm -> Dense -> GELU -> Dense
        let cat = t.hcat(patch_leaf, x);
        let hn = t.rms_norm(cat, lw.dec.input_norm_scale, cfg.rms_eps);
        let hid = {
            let d = dense_fwd(&mut t, hn, &lw.dec.dense);
            t.gelu(d)
        };
        let lg = dense_fwd(&mut t, hid, &lw.dec.output_dense);
        let lgv = t.val(lg).data.clone();
        for n in 0..n_agents {
            let lbase = (n * batch + bi) * out_len;
            logits[lbase..lbase + out_len].copy_from_slice(&lgv[n * out_len..(n + 1) * out_len]);
        }
    }

    (final_x, logits)
}

// ---------- fused-core training step (encoder/decoder on the tape) ----------

/// The ADMM core of a training step, pluggable between the CPU reference
/// (`fused::admm_forward/backward`) and a device-resident implementation.
/// `forward` returns an opaque saved state plus the window x-iterates
/// `[B, W, N, d_v]`; `backward` consumes it with their cotangent.
#[cfg(not(target_arch = "wasm32"))]
pub trait AdmmCore {
    type Saved;
    #[allow(clippy::too_many_arguments)]
    fn forward(
        &mut self,
        p: &crate::fused::CoreParams,
        rm: &[f32],
        enc: &crate::fused::EncBatch,
        batch: usize,
        k_iters: usize,
        window: usize,
    ) -> (Self::Saved, Vec<f32>);
    fn backward(
        &mut self,
        p: &crate::fused::CoreParams,
        rm: &[f32],
        enc: &crate::fused::EncBatch,
        saved: Self::Saved,
        gxw: &[f32],
        batch: usize,
    ) -> crate::fused::FusedGrads;
}

/// CPU reference core: the hand-differentiated batched sweep (`fused.rs`).
#[cfg(not(target_arch = "wasm32"))]
pub struct CpuCore {
    pub topo: crate::fused::FusedTopo,
}

#[cfg(not(target_arch = "wasm32"))]
impl AdmmCore for CpuCore {
    type Saved = crate::fused::FusedFwd;
    fn forward(
        &mut self,
        p: &crate::fused::CoreParams,
        rm: &[f32],
        enc: &crate::fused::EncBatch,
        batch: usize,
        k_iters: usize,
        window: usize,
    ) -> (Self::Saved, Vec<f32>) {
        let f = crate::fused::admm_forward(p, &self.topo, rm, enc, batch, k_iters, window);
        let xw = f.xw.clone();
        (f, xw)
    }
    fn backward(
        &mut self,
        p: &crate::fused::CoreParams,
        rm: &[f32],
        enc: &crate::fused::EncBatch,
        saved: Self::Saved,
        gxw: &[f32],
        batch: usize,
    ) -> crate::fused::FusedGrads {
        crate::fused::admm_backward(p, &self.topo, rm, enc, &saved, gxw, batch)
    }
}

/// Encoder tape for one chunk of mazes, kept alive between the forward and the
/// encoder VJP (step 5 of `value_and_grad_fused`).
#[cfg(not(target_arch = "wasm32"))]
struct EncChunk {
    tape: Tape,
    pv: Vec<Var>,
    enc: EncVars,
    rm: Vec<f32>,
}

/// Windowed-CE training step with the ADMM core run by `core` (no tape through
/// the K sweeps). Same loss and gradient as `value_and_grad_logits_window` with
/// the per-element CE used by `train::train_step`, up to f32 reassociation:
///
/// 1. encoder on tapes over chunks of mazes' agent rows (maze-major, rayon);
/// 2. `core.forward` → window x-iterates;
/// 3. decoder + CE on per-chunk tapes with the x-iterates as leaves;
/// 4. `core.backward` with the x cotangents → encoder-output + `rm` grads;
/// 5. encoder-tape VJP via the surrogate `Σ ⟨out, g_out⟩`.
///
/// `patches` is maze-major `[B·N, patch_len]`; `targets` maze-major
/// `[B·N·ps·ps]` class indices. Returns `(mean loss, grads)` in
/// `param_tensors` order.
#[cfg(not(target_arch = "wasm32"))]
#[allow(clippy::too_many_arguments)]
pub fn value_and_grad_fused<C: AdmmCore>(
    core: &mut C,
    params: &[Tensor],
    patches: &[f32],
    targets: &[usize],
    cfg: &SheafConfig,
    n_agents: usize,
    batch: usize,
    k_iters: usize,
    loss_window: usize,
) -> (f32, Vec<Tensor>) {
    use crate::fused::{CoreParams, EncBatch};
    use rayon::prelude::*;
    let (dv, plen) = (cfg.d_v, cfg.patch_len());
    let (ps, nc) = (cfg.patch, cfg.num_classes);
    let window = loss_window.max(1).min(k_iters);
    let rho = rho_from_params(params, cfg);
    let p = CoreParams::new(cfg, rho);
    let sv = n_agents * dv;
    let prof = std::env::var("MG_PROFILE").as_deref() == Ok("1");
    let t0 = std::time::Instant::now();
    let lap = |what: &str| {
        if prof {
            eprintln!("  [fused] {what:<14} {:8.1} ms", t0.elapsed().as_secs_f64() * 1e3);
        }
    };
    // maze chunks: one tape each, run in parallel
    let n_chunks = rayon::current_num_threads().clamp(1, batch);
    let chunks: Vec<(usize, usize)> =
        (0..n_chunks).map(|c| (c * batch / n_chunks, (c + 1) * batch / n_chunks)).filter(|(a, b)| b > a).collect();

    // 1. encoder tapes
    let mut enc_chunks: Vec<EncChunk> = chunks
        .par_iter()
        .map(|&(m0, m1)| {
            let rows = (m1 - m0) * n_agents;
            let mut t = Tape::new();
            let pv: Vec<Var> = params.iter().map(|x| t.leaf(x.clone())).collect();
            let lw = rebuild_weights(&mut t, &pv, cfg);
            let pl = t.leaf(Tensor::from_slice(&patches[m0 * n_agents * plen..m1 * n_agents * plen], rows, plen));
            let enc = encode(&mut t, &lw, pl, cfg);
            let rm: Vec<f32> = lw.rm.iter().flat_map(|&m| t.val(m).data.clone()).collect();
            EncChunk { tape: t, pv, enc, rm }
        })
        .collect();
    let mut eb = EncBatch::default();
    for ch in &enc_chunks {
        let t = &ch.tape;
        eb.h.extend_from_slice(&t.val(ch.enc.h).data);
        eb.qd.extend_from_slice(&t.val(ch.enc.q_diag).data);
        eb.q.extend_from_slice(&t.val(ch.enc.q).data);
        eb.l1.extend_from_slice(&t.val(ch.enc.l1).data);
        eb.up.extend_from_slice(&t.val(ch.enc.upper).data);
        eb.la.extend_from_slice(&t.val(ch.enc.a).data);
        eb.lb.extend_from_slice(&t.val(ch.enc.b).data);
    }
    let rm_flat = enc_chunks[0].rm.clone();
    lap("encoder fwd");

    // 2. core forward
    let (saved, xw) = core.forward(&p, &rm_flat, &eb, batch, k_iters, window);
    lap("core fwd");

    // 3. decoder tapes: x-iterates as leaves, CE averaged over the window; each
    // chunk's CE is weighted by its share of rows so the sum is the batch mean.
    let rows_total = (batch * n_agents * ps * ps) as f32;
    let dec: Vec<(f32, Vec<Tensor>, Vec<f32>)> = chunks
        .par_iter()
        .map(|&(m0, m1)| {
            let nm = m1 - m0;
            let rows = nm * n_agents;
            let mut t = Tape::new();
            let pv: Vec<Var> = params.iter().map(|x| t.leaf(x.clone())).collect();
            let lw = rebuild_weights(&mut t, &pv, cfg);
            let pl = t.leaf(Tensor::from_slice(&patches[m0 * n_agents * plen..m1 * n_agents * plen], rows, plen));
            let tg = targets[m0 * n_agents * ps * ps..m1 * n_agents * ps * ps].to_vec();
            let mut xls = Vec::with_capacity(window);
            let mut acc: Option<Var> = None;
            for w in 0..window {
                let mut buf = vec![0.0f32; rows * dv];
                for m in 0..nm {
                    let src = ((m0 + m) * window + w) * sv;
                    buf[m * sv..(m + 1) * sv].copy_from_slice(&xw[src..src + sv]);
                }
                let xl = t.leaf(Tensor::from_slice(&buf, rows, dv));
                xls.push(xl);
                let lg = decode_logits(&mut t, &lw, pl, xl, cfg);
                let cells = t.reshape(lg, rows * ps * ps, nc);
                let l = t.softmax_cross_entropy(cells, tg.clone());
                acc = Some(match acc {
                    None => l,
                    Some(a) => t.add(a, l),
                });
            }
            let share = (rows * ps * ps) as f32 / rows_total;
            let loss = t.scalar_mul(acc.expect("window >= 1"), share / window as f32);
            let lv = t.val(loss).data[0];
            let g = t.backward(loss);
            let pg: Vec<Tensor> = pv.iter().map(|v| g.get(*v).clone()).collect();
            let mut gx = vec![0.0f32; nm * window * sv];
            for (w, xl) in xls.iter().enumerate() {
                let gl = &g.get(*xl).data;
                for m in 0..nm {
                    let dst = (m * window + w) * sv;
                    gx[dst..dst + sv].copy_from_slice(&gl[m * sv..(m + 1) * sv]);
                }
            }
            (lv, pg, gx)
        })
        .collect();
    let mut loss_v = 0.0f32;
    let mut gxw = Vec::with_capacity(batch * window * sv);
    let mut grads: Vec<Tensor> = params.iter().map(|x| Tensor::zeros(x.rows, x.cols)).collect();
    for (lv, pg, gx) in dec {
        loss_v += lv;
        gxw.extend(gx);
        for (a, b) in grads.iter_mut().zip(&pg) {
            for (x, y) in a.data.iter_mut().zip(&b.data) {
                *x += y;
            }
        }
    }
    lap("decoder f+b");

    // 4. core backward
    let cg = core.backward(&p, &rm_flat, &eb, saved, &gxw, batch);
    lap("core bwd");

    // 5. encoder VJP per chunk: d/dθ Σ ⟨enc_out, g⟩
    let la = cfg.num_directions * cfg.d_e * cfg.lora_rank * n_agents;
    let lb = cfg.num_directions * cfg.d_v * cfg.lora_rank * n_agents;
    let enc_grads: Vec<Vec<Tensor>> = enc_chunks
        .par_iter_mut()
        .zip(chunks.par_iter())
        .map(|(ch, &(m0, m1))| {
            let t = &mut ch.tape;
            let e = &ch.enc;
            let (a0, a1) = (m0 * sv, m1 * sv);
            let pairs = [
                (e.h, &cg.enc.h[a0..a1]),
                (e.q_diag, &cg.enc.qd[a0..a1]),
                (e.q, &cg.enc.q[a0..a1]),
                (e.l1, &cg.enc.l1[a0..a1]),
                (e.upper, &cg.enc.up[a0..a1]),
                (e.a, &cg.enc.la[m0 * la..m1 * la]),
                (e.b, &cg.enc.lb[m0 * lb..m1 * lb]),
            ];
            let mut sur: Option<Var> = None;
            for (v, g) in pairs {
                let (r, c) = (t.val(v).rows, t.val(v).cols);
                let gl = t.leaf(Tensor::from_slice(g, r, c));
                let m = t.mul(v, gl);
                let s = t.sum(m);
                sur = Some(match sur {
                    None => s,
                    Some(a) => t.add(a, s),
                });
            }
            let g = t.backward(sur.expect("non-empty"));
            ch.pv.iter().map(|v| g.get(*v).clone()).collect()
        })
        .collect();
    for eg in enc_grads {
        for (a, b) in grads.iter_mut().zip(&eg) {
            for (x, y) in a.data.iter_mut().zip(&b.data) {
                *x += y;
            }
        }
    }
    let blk = cfg.d_e * cfg.d_v;
    for d in 0..cfg.num_directions {
        for (a, b) in grads[RM_PARAM0 + d].data.iter_mut().zip(&cg.rm[d * blk..(d + 1) * blk]) {
            *a += b;
        }
    }
    // rho = softplus(rho_raw + c)  ⇒  d/d rho_raw = d/d rho · sigmoid(rho_raw + c)
    grads[RHO_PARAM].data[0] += cg.rho * rho_raw_chain(params, cfg);
    lap("encoder bwd");
    (loss_v, grads)
}
