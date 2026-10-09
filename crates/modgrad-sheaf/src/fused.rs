//! Fused, hand-differentiated ADMM core: the K-sweep loop (x-prox → unrolled CG
//! z-solve over the LoRA sheaf Laplacian → dual update) as ONE forward and ONE
//! reverse pass over a batch of mazes, with no tape.
//!
//! This is the same math as `traced.rs` (`x_update` / `cg_solve` / `matvec`),
//! written so it maps 1:1 onto a GPU kernel (one workgroup per maze): every
//! maze is independent, the sheaf Laplacian is a per-edge compute followed by a
//! deterministic per-agent incidence gather (the scatter-add, without atomics),
//! and the backward recomputes each sweep's CG internals from the saved sweep
//! state (checkpointing per sweep — memory is O(K·N·d_v), not O(K·cg·E·…)).
//!
//! Role: (1) the CPU reference the ROCm kernel (`modgrad-device`
//! `kernels/sheaf_admm.hip`) is validated against, and (2) a fast CPU training
//! core in its own right. Gradients are validated against the tape in
//! `tests/fused_grad_equiv.rs`.
//!
//! Layouts are maze-major and contiguous per maze (what the encoder emits when
//! run on `[B·N, ·]` rows): `h/qd/q/l1/up` are `[B, N, d_v]`, `la` is
//! `[B, N, K_dir·d_e·r]` (row-major `(dir, d_e, r)`), `lb` is
//! `[B, N, K_dir·d_v·r]` (`(dir, d_v, r)`), `rm` is `[K_dir, d_e, d_v]`.

use rayon::prelude::*;

use crate::config::SheafConfig;
use crate::geometry::direction_index;

/// Static graph for the fused core: edge endpoints + direction slots, and the
/// per-agent incidence list (CSR) used for the deterministic scatter-add.
#[derive(Clone, Debug)]
pub struct FusedTopo {
    pub n_agents: usize,
    pub u: Vec<u32>,
    pub v: Vec<u32>,
    pub su: Vec<u32>, // direction slot at endpoint u (u -> v)
    pub sv: Vec<u32>, // direction slot at endpoint v (v -> u)
    /// CSR row pointer over agents, `n_agents + 1` entries.
    pub inc_ptr: Vec<u32>,
    /// Incidence entries `2·edge + endpoint` (endpoint 0 = this agent is `u`,
    /// 1 = this agent is `v`), in ascending edge order per agent.
    pub inc: Vec<u32>,
}

impl FusedTopo {
    pub fn build(edges: &[(usize, usize)], node_pos: &[(f32, f32)], n_agents: usize, cfg: &SheafConfig) -> Self {
        let mut t = FusedTopo {
            n_agents,
            u: vec![],
            v: vec![],
            su: vec![],
            sv: vec![],
            inc_ptr: vec![],
            inc: vec![],
        };
        let mut lists: Vec<Vec<u32>> = vec![Vec::new(); n_agents];
        // (agent, slot) pairs must be unique: then each LoRA slot's gradient has
        // exactly one writer edge (no atomics needed on the GPU).
        let mut seen = std::collections::HashSet::new();
        // Edges are stably sorted by direction slot: the GPU kernel's
        // restriction-map gradient is shared per direction, and runs of
        // same-direction edges let a wave reduce before its LDS atomics.
        let mut order: Vec<(usize, usize, usize, usize)> = edges
            .iter()
            .map(|&(u, v)| {
                let dy = node_pos[v].0 - node_pos[u].0;
                let dx = node_pos[v].1 - node_pos[u].1;
                let su = direction_index(dy, dx, cfg.num_directions);
                let sv = direction_index(-dy, -dx, cfg.num_directions);
                (su, sv, u, v)
            })
            .collect();
        order.sort_by_key(|&(su, sv, ..)| (su, sv));
        for (e, &(su, sv, u, v)) in order.iter().enumerate() {
            assert!(seen.insert((u, su)) && seen.insert((v, sv)), "duplicate (agent, direction) slot at edge {e}");
            t.u.push(u as u32);
            t.v.push(v as u32);
            t.su.push(su as u32);
            t.sv.push(sv as u32);
            lists[u].push(2 * e as u32);
            lists[v].push(2 * e as u32 + 1);
        }
        t.inc_ptr.push(0);
        for l in &lists {
            t.inc.extend_from_slice(l);
            t.inc_ptr.push(t.inc.len() as u32);
        }
        t
    }
    pub fn n_edges(&self) -> usize {
        self.u.len()
    }
}

/// Stack `batch` copies of a per-maze index list (rows of a `[stride, ·]`
/// per-maze block) into one batched index list over `[batch·stride, ·]`:
/// copy `b` is offset by `b·stride`. All mazes of a split share one graph, so
/// this turns a per-maze gather/scatter into one GPU-sized op.
pub fn batched_indices(idx: &[usize], stride: usize, batch: usize) -> Vec<u32> {
    let mut out = Vec::with_capacity(idx.len() * batch);
    for b in 0..batch {
        out.extend(idx.iter().map(|&i| (b * stride + i) as u32));
    }
    out
}

/// Encoder outputs for a batch (maze-major, see module docs).
#[derive(Clone, Debug, Default)]
pub struct EncBatch {
    pub h: Vec<f32>,
    pub qd: Vec<f32>,
    pub q: Vec<f32>,
    pub l1: Vec<f32>,
    pub up: Vec<f32>,
    pub la: Vec<f32>,
    pub lb: Vec<f32>,
}

impl EncBatch {
    pub fn zeros_like(o: &EncBatch) -> EncBatch {
        EncBatch {
            h: vec![0.0; o.h.len()],
            qd: vec![0.0; o.qd.len()],
            q: vec![0.0; o.q.len()],
            l1: vec![0.0; o.l1.len()],
            up: vec![0.0; o.up.len()],
            la: vec![0.0; o.la.len()],
            lb: vec![0.0; o.lb.len()],
        }
    }
}

/// Scalars shared by every maze.
#[derive(Clone, Copy, Debug)]
pub struct CoreParams {
    pub d_v: usize,
    pub d_e: usize,
    pub r: usize,
    pub n_dir: usize,
    pub cg_iters: usize,
    pub rho: f32,
    pub gamma: f32,
    pub scale: f32,
    pub eps: f32,
}

impl CoreParams {
    pub fn new(cfg: &SheafConfig, rho: f32) -> Self {
        CoreParams {
            d_v: cfg.d_v,
            d_e: cfg.d_e,
            r: cfg.lora_rank,
            n_dir: cfg.num_directions,
            cg_iters: cfg.cg_iters,
            rho,
            gamma: cfg.gamma,
            scale: cfg.lora_alpha / cfg.lora_rank as f32,
            eps: cfg.cg_denom_eps,
        }
    }
    fn la_len(&self) -> usize {
        self.n_dir * self.d_e * self.r
    }
    fn lb_len(&self) -> usize {
        self.n_dir * self.d_v * self.r
    }
}

/// Forward results kept for the backward: the sweep states `z_k, y_k` for
/// `k = 0..=K` (`[B, K+1, N, d_v]` each) and the decoded window iterates
/// `x` for the last `window` sweeps (`[B, W, N, d_v]`, sweep order).
pub struct FusedFwd {
    pub k_iters: usize,
    pub window: usize,
    pub zs: Vec<f32>,
    pub ys: Vec<f32>,
    pub xw: Vec<f32>,
}

/// Gradients of the core w.r.t. its inputs (same layout as `EncBatch`) plus the
/// restriction maps `[K_dir, d_e, d_v]` and the ADMM penalty `rho` (both summed
/// over the batch). `rho` is `d loss / d rho`; the softplus chain to `rho_raw`
/// is applied by the caller.
pub struct FusedGrads {
    pub enc: EncBatch,
    pub rm: Vec<f32>,
    pub rho: f32,
}

// ───────────────────────── per-maze views ─────────────────────────

struct MazeEnc<'a> {
    qd: &'a [f32],
    q: &'a [f32],
    l1: &'a [f32],
    up: &'a [f32],
    la: &'a [f32],
    lb: &'a [f32],
}

fn maze_enc<'a>(e: &'a EncBatch, m: usize, sv: usize, sa: usize, sb: usize) -> (&'a [f32], MazeEnc<'a>) {
    (
        &e.h[m * sv..(m + 1) * sv],
        MazeEnc {
            qd: &e.qd[m * sv..(m + 1) * sv],
            q: &e.q[m * sv..(m + 1) * sv],
            l1: &e.l1[m * sv..(m + 1) * sv],
            up: &e.up[m * sv..(m + 1) * sv],
            la: &e.la[m * sa..(m + 1) * sa],
            lb: &e.lb[m * sb..(m + 1) * sb],
        },
    )
}

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut s = 0.0f32;
    for i in 0..a.len() {
        s += a[i] * b[i];
    }
    s
}

/// Endpoint map `(R + s·A Bᵀ) z` → `out[d_e]`, also returning `Bᵀz` in `btz[r]`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn ep_apply(p: &CoreParams, rmap: &[f32], a: &[f32], b: &[f32], z: &[f32], out: &mut [f32], btz: &mut [f32]) {
    let (dv, de, r) = (p.d_v, p.d_e, p.r);
    for rr in 0..r {
        let mut s = 0.0;
        for j in 0..dv {
            s += b[j * r + rr] * z[j];
        }
        btz[rr] = s;
    }
    for i in 0..de {
        let mut acc = 0.0;
        for j in 0..dv {
            acc += rmap[i * dv + j] * z[j];
        }
        let mut lo = 0.0;
        for rr in 0..r {
            lo += a[i * r + rr] * btz[rr];
        }
        out[i] = acc + p.scale * lo;
    }
}

/// Endpoint adjoint `(R + s·A Bᵀ)ᵀ g` → `out[d_v]`, also returning `Aᵀg` in `atg[r]`.
#[inline]
fn ep_adjoint(p: &CoreParams, rmap: &[f32], a: &[f32], b: &[f32], g: &[f32], out: &mut [f32], atg: &mut [f32]) {
    let (dv, de, r) = (p.d_v, p.d_e, p.r);
    for rr in 0..r {
        let mut s = 0.0;
        for i in 0..de {
            s += a[i * r + rr] * g[i];
        }
        atg[rr] = s;
    }
    for j in 0..dv {
        let mut acc = 0.0;
        for i in 0..de {
            acc += rmap[i * dv + j] * g[i];
        }
        let mut lo = 0.0;
        for rr in 0..r {
            lo += b[j * r + rr] * atg[rr];
        }
        out[j] = acc + p.scale * lo;
    }
}

/// Slices of edge `e`'s base maps + LoRA blocks for its two endpoints.
#[inline]
fn edge_ops<'a>(p: &CoreParams, t: &FusedTopo, rm: &'a [f32], me: &MazeEnc<'a>, e: usize) -> [(&'a [f32], &'a [f32], &'a [f32]); 2] {
    let (dv, de, r) = (p.d_v, p.d_e, p.r);
    let (la_len, lb_len) = (p.la_len(), p.lb_len());
    let mk = |agent: usize, slot: usize| {
        (
            &rm[slot * de * dv..(slot + 1) * de * dv],
            &me.la[agent * la_len + slot * de * r..agent * la_len + (slot + 1) * de * r],
            &me.lb[agent * lb_len + slot * dv * r..agent * lb_len + (slot + 1) * dv * r],
        )
    };
    [mk(t.u[e] as usize, t.su[e] as usize), mk(t.v[e] as usize, t.sv[e] as usize)]
}

/// `out = γ·L w + ρ·w`. `c` is `[E, 2, d_v]` edge scratch.
fn matvec(p: &CoreParams, t: &FusedTopo, rm: &[f32], me: &MazeEnc, w: &[f32], out: &mut [f32], c: &mut [f32]) {
    let (dv, de) = (p.d_v, p.d_e);
    let mut fu = [0.0f32; 16];
    let mut fv = [0.0f32; 16];
    let mut res = [0.0f32; 16];
    let mut tmp = [0.0f32; 16];
    for e in 0..t.n_edges() {
        let (u, v) = (t.u[e] as usize, t.v[e] as usize);
        let [(ru, au, bu), (rv, av, bv)] = edge_ops(p, t, rm, me, e);
        ep_apply(p, ru, au, bu, &w[u * dv..(u + 1) * dv], &mut fu[..de], &mut tmp);
        ep_apply(p, rv, av, bv, &w[v * dv..(v + 1) * dv], &mut fv[..de], &mut tmp);
        for i in 0..de {
            res[i] = fu[i] - fv[i];
        }
        let (c0, c1) = c[e * 2 * dv..(e + 1) * 2 * dv].split_at_mut(dv);
        ep_adjoint(p, ru, au, bu, &res[..de], c0, &mut tmp);
        ep_adjoint(p, rv, av, bv, &res[..de], c1, &mut tmp);
    }
    gather_incident(p, t, c, w, out, p.gamma, p.rho);
}

/// Deterministic scatter-add: `out[n] = a·Σ_{inc} ±c[e,ep] + b·w[n]`
/// (`+` for endpoint 0 / `u`, `−` for endpoint 1 / `v`).
fn gather_incident(p: &CoreParams, t: &FusedTopo, c: &[f32], w: &[f32], out: &mut [f32], a: f32, b: f32) {
    let dv = p.d_v;
    for n in 0..t.n_agents {
        let mut acc = [0.0f32; 16];
        for k in t.inc_ptr[n] as usize..t.inc_ptr[n + 1] as usize {
            let ent = t.inc[k] as usize;
            let (e, ep) = (ent / 2, ent % 2);
            let src = &c[(e * 2 + ep) * dv..(e * 2 + ep + 1) * dv];
            if ep == 0 {
                for j in 0..dv {
                    acc[j] += src[j];
                }
            } else {
                for j in 0..dv {
                    acc[j] -= src[j];
                }
            }
        }
        for j in 0..dv {
            out[n * dv + j] = a * acc[j] + b * w[n * dv + j];
        }
    }
}

/// Reverse of `matvec` at input `w` with output cotangent `g`: accumulates
/// `gw += ρ·g + γ·∂(L w)/∂w ᵀ g`, the parameter grads (scaled by γ) into
/// `gla/glb` (this maze) and `grm`, and `grho += ⟨g, w⟩`. `c` is `[E, 2, d_v]`
/// scratch.
#[allow(clippy::too_many_arguments)]
fn matvec_bwd(
    p: &CoreParams,
    t: &FusedTopo,
    rm: &[f32],
    me: &MazeEnc,
    w: &[f32],
    g: &[f32],
    gw: &mut [f32],
    gla: &mut [f32],
    glb: &mut [f32],
    grm: &mut [f32],
    grho: &mut f32,
    c: &mut [f32],
) {
    let (dv, de, r) = (p.d_v, p.d_e, p.r);
    let (la_len, lb_len) = (p.la_len(), p.lb_len());
    let s = p.scale;
    *grho += dot(g, w);
    let mut fu = [0.0f32; 16];
    let mut fv = [0.0f32; 16];
    let mut res = [0.0f32; 16];
    let mut btz_u = [0.0f32; 8];
    let mut btz_v = [0.0f32; 8];
    let mut atr_u = [0.0f32; 8];
    let mut atr_v = [0.0f32; 8];
    let mut gres = [0.0f32; 16];
    let mut tmp = [0.0f32; 16];
    let mut btg = [0.0f32; 8];
    let mut atg = [0.0f32; 8];
    for e in 0..t.n_edges() {
        let (u, v) = (t.u[e] as usize, t.v[e] as usize);
        let (slu, slv) = (t.su[e] as usize, t.sv[e] as usize);
        let [(ru, au, bu), (rv, av, bv)] = edge_ops(p, t, rm, me, e);
        let zu = &w[u * dv..(u + 1) * dv];
        let zv = &w[v * dv..(v + 1) * dv];
        ep_apply(p, ru, au, bu, zu, &mut fu[..de], &mut btz_u[..r]);
        ep_apply(p, rv, av, bv, zv, &mut fv[..de], &mut btz_v[..r]);
        for i in 0..de {
            res[i] = fu[i] - fv[i];
        }
        // Aᵀ res per endpoint (used by the cu/cv B-grads)
        for rr in 0..r {
            let (mut su_, mut sv_) = (0.0, 0.0);
            for i in 0..de {
                su_ += au[i * r + rr] * res[i];
                sv_ += av[i * r + rr] * res[i];
            }
            atr_u[rr] = su_;
            atr_v[rr] = sv_;
        }
        // cotangents of cu (+g_u) and cv (−g_v), scaled by γ
        let mut gcu = [0.0f32; 16];
        let mut gcv = [0.0f32; 16];
        for j in 0..dv {
            gcu[j] = p.gamma * g[u * dv + j];
            gcv[j] = -p.gamma * g[v * dv + j];
        }
        let ga_u = &mut gla[u * la_len + slu * de * r..u * la_len + (slu + 1) * de * r];
        let gb_u = &mut glb[u * lb_len + slu * dv * r..u * lb_len + (slu + 1) * dv * r];
        // ---- cu = Rᵀres + s·B(Aᵀres) backward (u endpoint) ----
        // gres = R gcu + s·A(Bᵀ gcu)
        ep_apply(p, ru, au, bu, &gcu[..dv], &mut gres[..de], &mut btg[..r]);
        for i in 0..de {
            for j in 0..dv {
                grm[slu * de * dv + i * dv + j] += res[i] * gcu[j];
            }
            for rr in 0..r {
                ga_u[i * r + rr] += s * res[i] * btg[rr];
            }
        }
        for j in 0..dv {
            for rr in 0..r {
                gb_u[j * r + rr] += s * gcu[j] * atr_u[rr];
            }
        }
        // ---- cv backward (v endpoint) ----
        ep_apply(p, rv, av, bv, &gcv[..dv], &mut tmp[..de], &mut btg[..r]);
        for i in 0..de {
            gres[i] += tmp[i];
        }
        {
            let ga_v = &mut gla[v * la_len + slv * de * r..v * la_len + (slv + 1) * de * r];
            for i in 0..de {
                for j in 0..dv {
                    grm[slv * de * dv + i * dv + j] += res[i] * gcv[j];
                }
                for rr in 0..r {
                    ga_v[i * r + rr] += s * res[i] * btg[rr];
                }
            }
            let gb_v = &mut glb[v * lb_len + slv * dv * r..v * lb_len + (slv + 1) * dv * r];
            for j in 0..dv {
                for rr in 0..r {
                    gb_v[j * r + rr] += s * gcv[j] * atr_v[rr];
                }
            }
        }
        // ---- res = fu − fv; fz = R z + s·A(Bᵀz) backward ----
        // u endpoint: gfu = gres
        let (c0, c1) = c[e * 2 * dv..(e + 1) * 2 * dv].split_at_mut(dv);
        ep_adjoint(p, ru, au, bu, &gres[..de], c0, &mut atg[..r]);
        {
            let ga_u = &mut gla[u * la_len + slu * de * r..u * la_len + (slu + 1) * de * r];
            for i in 0..de {
                for j in 0..dv {
                    grm[slu * de * dv + i * dv + j] += gres[i] * zu[j];
                }
                for rr in 0..r {
                    ga_u[i * r + rr] += s * gres[i] * btz_u[rr];
                }
            }
            let gb_u = &mut glb[u * lb_len + slu * dv * r..u * lb_len + (slu + 1) * dv * r];
            for j in 0..dv {
                for rr in 0..r {
                    gb_u[j * r + rr] += s * zu[j] * atg[rr];
                }
            }
        }
        // v endpoint: gfv = −gres  →  stored as +adjoint(gres) and subtracted in the gather
        ep_adjoint(p, rv, av, bv, &gres[..de], c1, &mut atg[..r]);
        {
            let ga_v = &mut gla[v * la_len + slv * de * r..v * la_len + (slv + 1) * de * r];
            for i in 0..de {
                for j in 0..dv {
                    grm[slv * de * dv + i * dv + j] -= gres[i] * zv[j];
                }
                for rr in 0..r {
                    ga_v[i * r + rr] -= s * gres[i] * btz_v[rr];
                }
            }
            let gb_v = &mut glb[v * lb_len + slv * dv * r..v * lb_len + (slv + 1) * dv * r];
            for j in 0..dv {
                for rr in 0..r {
                    gb_v[j * r + rr] -= s * zv[j] * atg[rr];
                }
            }
        }
    }
    // gw += Σ_inc ±c  (+ ρ·g)
    for n in 0..t.n_agents {
        for k in t.inc_ptr[n] as usize..t.inc_ptr[n + 1] as usize {
            let ent = t.inc[k] as usize;
            let (e, ep) = (ent / 2, ent % 2);
            let src = &c[(e * 2 + ep) * dv..(e * 2 + ep + 1) * dv];
            if ep == 0 {
                for j in 0..dv {
                    gw[n * dv + j] += src[j];
                }
            } else {
                for j in 0..dv {
                    gw[n * dv + j] -= src[j];
                }
            }
        }
        for j in 0..dv {
            gw[n * dv + j] += p.rho * g[n * dv + j];
        }
    }
}

/// Closed-form x-update (prox), elementwise. Same op sequence as `traced::x_update`.
fn x_update(p: &CoreParams, me: &MazeEnc, z: &[f32], y: &[f32], x: &mut [f32]) {
    for i in 0..x.len() {
        let num = p.rho * (z[i] - y[i]) - me.q[i];
        let inv = 1.0 / (me.qd[i] + p.rho);
        let tt = num * inv;
        let thr = me.l1[i] * inv;
        let st = (tt - thr).max(0.0) - (-tt - thr).max(0.0);
        x[i] = st.max(0.0).min(me.up[i]);
    }
}

/// Reverse of `x_update` with cotangent `gx`: accumulates into `gz, gy` and the
/// encoder-head grads (this maze). Mirrors the tape's relu (`>0`) and minimum
/// (`a<=b` → a) subgradient conventions exactly.
#[allow(clippy::too_many_arguments)]
fn x_update_bwd(
    p: &CoreParams,
    me: &MazeEnc,
    z: &[f32],
    y: &[f32],
    gx: &[f32],
    gz: &mut [f32],
    gy: &mut [f32],
    g: &mut MazeEncGradMut,
    grho: &mut f32,
) {
    for i in 0..gx.len() {
        let num = p.rho * (z[i] - y[i]) - me.q[i];
        let inv = 1.0 / (me.qd[i] + p.rho);
        let tt = num * inv;
        let thr = me.l1[i] * inv;
        let tm = tt - thr;
        let ntm = -tt - thr;
        let st = tm.max(0.0) - ntm.max(0.0);
        let r0 = st.max(0.0);
        let gr0 = if r0 <= me.up[i] {
            gx[i]
        } else {
            g.up[i] += gx[i];
            0.0
        };
        let gst = if st > 0.0 { gr0 } else { 0.0 };
        let gtm = if tm > 0.0 { gst } else { 0.0 };
        let gntm = if ntm > 0.0 { -gst } else { 0.0 };
        let gtt = gtm - gntm;
        let gthr = -gtm - gntm;
        let gnum = gtt * inv;
        let ginv = gtt * num + gthr * me.l1[i];
        g.l1[i] += gthr * inv;
        g.qd[i] += ginv * (-inv * inv);
        g.q[i] -= gnum;
        // num = ρ(z−y) − q ; inv = 1/(qd+ρ)
        *grho += gnum * (z[i] - y[i]) + ginv * (-inv * inv);
        let gzmy = p.rho * gnum;
        gz[i] += gzmy;
        gy[i] -= gzmy;
    }
}

struct MazeEncGradMut<'a> {
    qd: &'a mut [f32],
    q: &'a mut [f32],
    l1: &'a mut [f32],
    up: &'a mut [f32],
    la: &'a mut [f32],
    lb: &'a mut [f32],
}

/// CG history of one z-solve, kept for its reverse.
struct CgHist {
    r: Vec<Vec<f32>>,  // r_0..r_C
    p: Vec<Vec<f32>>,  // p_0..p_{C-1}
    ap: Vec<Vec<f32>>, // Ap_0..Ap_{C-1}
    rtr: Vec<f32>,     // rtr_0..rtr_C
    ptap: Vec<f32>,
    alpha: Vec<f32>,
    beta: Vec<f32>,
}

/// Unrolled CG for `(γL+ρI) X = ρ·zt`, warm start `X0 = zt`. Returns `X_C`
/// (and the history when `hist` is requested).
fn cg_solve(p: &CoreParams, t: &FusedTopo, rm: &[f32], me: &MazeEnc, zt: &[f32], c: &mut [f32], want_hist: bool) -> (Vec<f32>, Option<CgHist>) {
    let nv = zt.len();
    let mut x = zt.to_vec();
    let mut ax = vec![0.0f32; nv];
    matvec(p, t, rm, me, &x, &mut ax, c);
    let mut r: Vec<f32> = (0..nv).map(|i| p.rho * zt[i] - ax[i]).collect();
    let mut pv = r.clone();
    let mut rtr = dot(&r, &r);
    let mut h = CgHist { r: vec![], p: vec![], ap: vec![], rtr: vec![], ptap: vec![], alpha: vec![], beta: vec![] };
    if want_hist {
        h.r.push(r.clone());
        h.rtr.push(rtr);
    }
    let mut ap = vec![0.0f32; nv];
    for _ in 0..p.cg_iters {
        matvec(p, t, rm, me, &pv, &mut ap, c);
        let ptap = dot(&pv, &ap);
        let alpha = rtr * (1.0 / (ptap + p.eps));
        for i in 0..nv {
            x[i] += pv[i] * alpha;
            r[i] -= ap[i] * alpha;
        }
        let rtr_new = dot(&r, &r);
        let beta = rtr_new * (1.0 / (rtr + p.eps));
        if want_hist {
            h.p.push(pv.clone());
            h.ap.push(ap.clone());
            h.ptap.push(ptap);
            h.alpha.push(alpha);
            h.beta.push(beta);
            h.r.push(r.clone());
            h.rtr.push(rtr_new);
        }
        for i in 0..nv {
            pv[i] = r[i] + pv[i] * beta;
        }
        rtr = rtr_new;
    }
    (x, if want_hist { Some(h) } else { None })
}

/// Reverse of `cg_solve` given `gX` (cotangent of `X_C`); returns `gzt` and
/// accumulates parameter grads.
#[allow(clippy::too_many_arguments)]
fn cg_bwd(
    p: &CoreParams,
    t: &FusedTopo,
    rm: &[f32],
    me: &MazeEnc,
    zt: &[f32],
    h: &CgHist,
    gxo: &[f32],
    g: &mut MazeEncGradMut,
    grm: &mut [f32],
    grho: &mut f32,
    c: &mut [f32],
) -> Vec<f32> {
    let nv = zt.len();
    let eps = p.eps;
    let mut gp = vec![0.0f32; nv]; // grad of p_{i+1}
    let mut gr = vec![0.0f32; nv]; // grad of r_{i+1}
    let mut grtr_next = 0.0f32; // grad of rtr_{i+1}
    let mut gap = vec![0.0f32; nv];
    let mut gpi = vec![0.0f32; nv];
    for i in (0..p.cg_iters).rev() {
        let (pi, api, r1) = (&h.p[i], &h.ap[i], &h.r[i + 1]);
        let (rtr_i, rtr_1) = (h.rtr[i], h.rtr[i + 1]);
        let (alpha, beta, ptap) = (h.alpha[i], h.beta[i], h.ptap[i]);
        // p_{i+1} = r_{i+1} + β p_i
        let mut gbeta = 0.0f32;
        for k in 0..nv {
            gr[k] += gp[k];
            gbeta += gp[k] * pi[k];
            gpi[k] = gp[k] * beta;
        }
        // β = rtr_{i+1} · 1/(rtr_i+ε)
        let inv_b = 1.0 / (rtr_i + eps);
        grtr_next += gbeta * inv_b;
        let mut grtr_i = gbeta * rtr_1 * (-inv_b * inv_b);
        // rtr_{i+1} = r_{i+1}·r_{i+1}
        for k in 0..nv {
            gr[k] += 2.0 * grtr_next * r1[k];
        }
        // r_{i+1} = r_i − α Ap_i ;  X_{i+1} = X_i + α p_i
        let mut galpha = 0.0f32;
        for k in 0..nv {
            galpha -= gr[k] * api[k];
            gap[k] = -gr[k] * alpha;
            galpha += gxo[k] * pi[k];
            gpi[k] += gxo[k] * alpha;
        }
        // α = rtr_i · 1/(ptap+ε)
        let inv_a = 1.0 / (ptap + eps);
        grtr_i += galpha * inv_a;
        let gptap = galpha * rtr_i * (-inv_a * inv_a);
        // ptap = p_i·Ap_i
        for k in 0..nv {
            gpi[k] += gptap * api[k];
            gap[k] += gptap * pi[k];
        }
        // Ap_i = A p_i
        matvec_bwd(p, t, rm, me, pi, &gap, &mut gpi, g.la, g.lb, grm, grho, c);
        std::mem::swap(&mut gp, &mut gpi);
        // gr (grad of r_{i+1}) flows unchanged into r_i
        grtr_next = grtr_i;
    }
    // p_0 = r_0 ; rtr_0 = r_0·r_0
    let r0 = &h.r[0];
    for k in 0..nv {
        gr[k] += gp[k] + 2.0 * grtr_next * r0[k];
    }
    // r_0 = ρ·zt − A zt ;  X_0 = zt
    let mut gzt: Vec<f32> = (0..nv).map(|k| gxo[k] + p.rho * gr[k]).collect();
    // the explicit ρ·zt term (cancels the ρ·zt inside A·zt analytically; both
    // kept so the arithmetic mirrors the tape and the GPU kernel)
    *grho += dot(&gr, zt);
    let neg: Vec<f32> = gr.iter().map(|&x| -x).collect();
    matvec_bwd(p, t, rm, me, zt, &neg, &mut gzt, g.la, g.lb, grm, grho, c);
    gzt
}

/// Batched fused forward: K ADMM sweeps per maze, saving `(z_k, y_k)` and the
/// last `window` x-iterates. Mazes run in parallel (rayon).
pub fn admm_forward(p: &CoreParams, t: &FusedTopo, rm: &[f32], enc: &EncBatch, batch: usize, k_iters: usize, window: usize) -> FusedFwd {
    assert!(k_iters >= 1 && window >= 1 && window <= k_iters);
    let n = t.n_agents;
    let sv = n * p.d_v;
    let (sa, sb) = (n * p.la_len(), n * p.lb_len());
    let per: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> = (0..batch)
        .into_par_iter()
        .map(|m| {
            let (h, me) = maze_enc(enc, m, sv, sa, sb);
            let mut c = vec![0.0f32; t.n_edges() * 2 * p.d_v];
            let mut zs = Vec::with_capacity((k_iters + 1) * sv);
            let mut ys = Vec::with_capacity((k_iters + 1) * sv);
            let mut xw = Vec::with_capacity(window * sv);
            let mut z = h.to_vec();
            let mut y = vec![0.0f32; sv];
            let mut x = vec![0.0f32; sv];
            zs.extend_from_slice(&z);
            ys.extend_from_slice(&y);
            for k in 0..k_iters {
                x_update(p, &me, &z, &y, &mut x);
                let zt: Vec<f32> = (0..sv).map(|i| x[i] + y[i]).collect();
                let (znew, _) = cg_solve(p, t, rm, &me, &zt, &mut c, false);
                for i in 0..sv {
                    y[i] += x[i] - znew[i];
                }
                z = znew;
                zs.extend_from_slice(&z);
                ys.extend_from_slice(&y);
                if k >= k_iters - window {
                    xw.extend_from_slice(&x);
                }
            }
            (zs, ys, xw)
        })
        .collect();
    let mut out = FusedFwd { k_iters, window, zs: vec![], ys: vec![], xw: vec![] };
    for (zs, ys, xw) in per {
        out.zs.extend(zs);
        out.ys.extend(ys);
        out.xw.extend(xw);
    }
    out
}

/// Batched fused backward. `gxw` is the cotangent of `FusedFwd::xw`
/// (`[B, W, N, d_v]`). Returns grads for every encoder output and `rm`.
pub fn admm_backward(p: &CoreParams, t: &FusedTopo, rm: &[f32], enc: &EncBatch, fwd: &FusedFwd, gxw: &[f32], batch: usize) -> FusedGrads {
    let n = t.n_agents;
    let sv = n * p.d_v;
    let (sa, sb) = (n * p.la_len(), n * p.lb_len());
    let (kk, win) = (fwd.k_iters, fwd.window);
    let rm_len = rm.len();
    let per: Vec<(EncBatch, Vec<f32>, f32)> = (0..batch)
        .into_par_iter()
        .map(|m| {
            let (_h, me) = maze_enc(enc, m, sv, sa, sb);
            let mut c = vec![0.0f32; t.n_edges() * 2 * p.d_v];
            let mut ge = EncBatch {
                h: vec![],
                qd: vec![0.0; sv],
                q: vec![0.0; sv],
                l1: vec![0.0; sv],
                up: vec![0.0; sv],
                la: vec![0.0; sa],
                lb: vec![0.0; sb],
            };
            let mut grm = vec![0.0f32; rm_len];
            let mut grho = 0.0f32;
            let zs = &fwd.zs[m * (kk + 1) * sv..(m + 1) * (kk + 1) * sv];
            let ys = &fwd.ys[m * (kk + 1) * sv..(m + 1) * (kk + 1) * sv];
            let gxw_m = &gxw[m * win * sv..(m + 1) * win * sv];
            let mut gz = vec![0.0f32; sv]; // cotangent of z_{k+1}
            let mut gy = vec![0.0f32; sv]; // cotangent of y_{k+1}
            let mut x = vec![0.0f32; sv];
            for k in (0..kk).rev() {
                let z = &zs[k * sv..(k + 1) * sv];
                let y = &ys[k * sv..(k + 1) * sv];
                // recompute this sweep's forward (with CG history)
                x_update(p, &me, z, y, &mut x);
                let zt: Vec<f32> = (0..sv).map(|i| x[i] + y[i]).collect();
                let (_znew, hist) = cg_solve(p, t, rm, &me, &zt, &mut c, true);
                let hist = hist.unwrap();
                // y' = y + x − z'
                let mut gx = vec![0.0f32; sv];
                if k >= kk - win {
                    let w = k - (kk - win);
                    gx.copy_from_slice(&gxw_m[w * sv..(w + 1) * sv]);
                }
                let mut gzt_out = vec![0.0f32; sv]; // cotangent of z' (= X_C)
                for i in 0..sv {
                    gx[i] += gy[i];
                    gzt_out[i] = gz[i] - gy[i];
                }
                let mut gm = MazeEncGradMut { qd: &mut ge.qd, q: &mut ge.q, l1: &mut ge.l1, up: &mut ge.up, la: &mut ge.la, lb: &mut ge.lb };
                let gzt = cg_bwd(p, t, rm, &me, &zt, &hist, &gzt_out, &mut gm, &mut grm, &mut grho, &mut c);
                // zt = x + y
                let mut gy_prev = gy.clone();
                for i in 0..sv {
                    gx[i] += gzt[i];
                    gy_prev[i] += gzt[i];
                }
                let mut gz_prev = vec![0.0f32; sv];
                x_update_bwd(p, &me, z, y, &gx, &mut gz_prev, &mut gy_prev, &mut gm, &mut grho);
                gz = gz_prev;
                gy = gy_prev;
            }
            ge.h = gz; // z_0 = h
            (ge, grm, grho)
        })
        .collect();
    let mut out = FusedGrads {
        enc: EncBatch::default(),
        rm: vec![0.0f32; rm_len],
        rho: 0.0,
    };
    for (ge, grm, grho) in per {
        out.rho += grho;
        out.enc.h.extend(ge.h);
        out.enc.qd.extend(ge.qd);
        out.enc.q.extend(ge.q);
        out.enc.l1.extend(ge.l1);
        out.enc.up.extend(ge.up);
        out.enc.la.extend(ge.la);
        out.enc.lb.extend(ge.lb);
        for (a, b) in out.rm.iter_mut().zip(&grm) {
            *a += b;
        }
    }
    out
}
