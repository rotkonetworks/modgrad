//! Sheaf geometry: the restriction-map Laplacian `L_F = F^T F` applied as a
//! matvec, with per-agent LoRA-modulated maps `F = R + (alpha/r) A B^T`.
//!
//! This is the only coupling between agents in the ADMM loop; everything else is
//! per-agent and closed-form. Mirrors `geometry/lora.py::LoRAGeometry`.

use crate::config::SheafConfig;

/// 4-way/8-way direction index for a position delta `(dy, dx)`.
/// Matches `restriction_maps.compute_direction_index` (vertical takes priority).
pub fn direction_index(dy: f32, dx: f32, num_directions: usize) -> usize {
    let (is_n, is_s, is_e, is_w) = (dy < 0.0, dy > 0.0, dx > 0.0, dx < 0.0);
    if num_directions == 4 {
        return if is_n { 0 } else if is_s { 2 } else if is_e { 1 } else { 3 };
    }
    // 8-way: 0=N 1=NE 2=E 3=SE 4=S 5=SW 6=W 7=NW
    if is_n && is_e { 1 } else if is_n && is_w { 7 } else if is_n { 0 }
    else if is_s && is_e { 3 } else if is_s && is_w { 5 } else if is_s { 4 }
    else if is_e { 2 } else { 6 }
}

/// Precomputed per-edge topology: endpoints and the direction slot each endpoint
/// uses to index its base map + LoRA factors.
pub struct EdgeTopo {
    pub u: usize,
    pub v: usize,
    pub dir_uv: usize, // slot for endpoint u (direction u->v)
    pub dir_vu: usize, // slot for endpoint v (direction v->u)
}

pub fn build_edge_topo(
    edges: &[(usize, usize)],
    node_pos: &[(f32, f32)],
    num_directions: usize,
) -> Vec<EdgeTopo> {
    edges
        .iter()
        .map(|&(u, v)| {
            let dy = node_pos[v].0 - node_pos[u].0;
            let dx = node_pos[v].1 - node_pos[u].1;
            EdgeTopo {
                u,
                v,
                dir_uv: direction_index(dy, dx, num_directions),
                dir_vu: direction_index(-dy, -dx, num_directions),
            }
        })
        .collect()
}

/// Per-agent LoRA factors emitted by the encoder, for one batch element.
/// `a[n]`: `[K * d_e * r]` row-major `(k, d_e, r)`; `b[n]`: `[K * d_v * r]`.
pub struct LoraFactors<'a> {
    pub a: &'a [Vec<f32>], // per agent
    pub b: &'a [Vec<f32>],
}

/// The sheaf geometry for one batch element: base maps + LoRA factors + topology.
pub struct Geometry<'a> {
    pub cfg: &'a SheafConfig,
    pub rm: &'a [Vec<f32>],       // 8 base maps, each [d_e, d_v]
    pub topo: &'a [EdgeTopo],
    pub lora: &'a LoraFactors<'a>,
}

impl<'a> Geometry<'a> {
    #[inline]
    fn scale(&self) -> f32 {
        self.cfg.lora_alpha / self.cfg.lora_rank as f32
    }

    /// `(R + scale A B^T) z_e` for one endpoint. `z_e` is `[d_v]`, output `[d_e]`.
    fn apply_endpoint(&self, z_e: &[f32], r_map: &[f32], a: &[f32], b: &[f32], slot: usize) -> Vec<f32> {
        let (dv, de, r) = (self.cfg.d_v, self.cfg.d_e, self.cfg.lora_rank);
        // R z
        let mut out = vec![0.0f32; de];
        for i in 0..de {
            let mut acc = 0.0;
            for j in 0..dv {
                acc += r_map[i * dv + j] * z_e[j];
            }
            out[i] = acc;
        }
        // B^T z  ([r])
        let bslot = &b[slot * dv * r..(slot + 1) * dv * r]; // [d_v, r]
        let mut btz = vec![0.0f32; r];
        for j in 0..dv {
            for rr in 0..r {
                btz[rr] += bslot[j * r + rr] * z_e[j];
            }
        }
        // scale * A (B^T z)  ([d_e])
        let aslot = &a[slot * de * r..(slot + 1) * de * r]; // [d_e, r]
        let s = self.scale();
        for i in 0..de {
            let mut acc = 0.0;
            for rr in 0..r {
                acc += aslot[i * r + rr] * btz[rr];
            }
            out[i] += s * acc;
        }
        out
    }

    /// `(R + scale A B^T)^T r_e` for one endpoint. `r_e` is `[d_e]`, output `[d_v]`.
    fn adjoint_endpoint(&self, r_e: &[f32], r_map: &[f32], a: &[f32], b: &[f32], slot: usize) -> Vec<f32> {
        let (dv, de, r) = (self.cfg.d_v, self.cfg.d_e, self.cfg.lora_rank);
        // R^T r  ([d_v])
        let mut out = vec![0.0f32; dv];
        for i in 0..de {
            let ri = r_e[i];
            for j in 0..dv {
                out[j] += r_map[i * dv + j] * ri;
            }
        }
        // A^T r  ([r])
        let aslot = &a[slot * de * r..(slot + 1) * de * r];
        let mut atr = vec![0.0f32; r];
        for i in 0..de {
            for rr in 0..r {
                atr[rr] += aslot[i * r + rr] * r_e[i];
            }
        }
        // scale * B (A^T r)  ([d_v])
        let bslot = &b[slot * dv * r..(slot + 1) * dv * r];
        let s = self.scale();
        for j in 0..dv {
            let mut acc = 0.0;
            for rr in 0..r {
                acc += bslot[j * r + rr] * atr[rr];
            }
            out[j] += s * acc;
        }
        out
    }

    /// Sheaf Laplacian matvec for one batch element. `z` and output are
    /// `[n_agents * d_v]` row-major.
    pub fn laplacian_apply(&self, z: &[f32], n_agents: usize) -> Vec<f32> {
        let dv = self.cfg.d_v;
        let mut out = vec![0.0f32; n_agents * dv];
        for e in self.topo {
            let (u, v) = (e.u, e.v);
            let zu = &z[u * dv..(u + 1) * dv];
            let zv = &z[v * dv..(v + 1) * dv];
            let r_uv = &self.rm[e.dir_uv];
            let r_vu = &self.rm[e.dir_vu];
            let fz_u = self.apply_endpoint(zu, r_uv, &self.lora.a[u], &self.lora.b[u], e.dir_uv);
            let fz_v = self.apply_endpoint(zv, r_vu, &self.lora.a[v], &self.lora.b[v], e.dir_vu);
            let resid: Vec<f32> = (0..self.cfg.d_e).map(|i| fz_u[i] - fz_v[i]).collect();
            let cu = self.adjoint_endpoint(&resid, r_uv, &self.lora.a[u], &self.lora.b[u], e.dir_uv);
            let cv = self.adjoint_endpoint(&resid, r_vu, &self.lora.a[v], &self.lora.b[v], e.dir_vu);
            for j in 0..dv {
                out[u * dv + j] += cu[j];
                out[v * dv + j] -= cv[j];
            }
        }
        out
    }
}
