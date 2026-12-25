//! J-space-routed plastic workspace LoRA banks for lifelong episodic consolidation.
//!
//! Designed for frozen residual-stream / looped-core language models (e.g.
//! `Inkling-2-Mini`):
//! - [`JldSubspaceProjector`] loads an exported `JLD1` binary file containing
//!   per-layer orthonormal top-`k` JLD pullback bases `(mu_x, eigvals, basis)`.
//! - [`WorkspaceLoraBank`] is a rank-`r` gated residual delta operating on
//!   `[rms_norm(h_48); rms_norm(h_41)]`, zero-initialized at birth so spawning a
//!   new bank never perturbs the frozen model (`Δh ≡ 0`).
//! - [`RoutedPlasticMemory`] manages a growable pool of specialist banks with
//!   [`DualShadowPrice`] stability control, cosine-threshold abstention on
//!   unrelated controls, and neurogenesis (fresh bank allocation) when a bank
//!   reaches capacity or saturates.
//!
//! Pure Rust, zero `unsafe`, zero GPU dependencies (CPU-unit-testable).

use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;

use modgrad_ctm::bio::sleep_policy::DualShadowPrice;
pub use modgrad_transformer::lens::{JldLayerBasis, JldSubspaceProjector};
use serde::{Deserialize, Serialize};

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[inline]
fn norm_l2(a: &[f32]) -> f32 {
    dot(a, a).sqrt()
}

#[inline]
pub fn normalize_l2(mut v: Vec<f32>) -> Vec<f32> {
    let n = norm_l2(&v);
    if n > 1e-8 {
        let inv = 1.0 / n;
        for x in &mut v {
            *x *= inv;
        }
    }
    v
}

#[inline]
pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let na = norm_l2(a);
    let nb = norm_l2(b);
    if na < 1e-12 || nb < 1e-12 {
        0.0
    } else {
        dot(a, b) / (na * nb)
    }
}

#[inline]
pub fn rms_norm(x: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len().max(1) as f32;
    let inv = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() / n + eps).sqrt();
    x.iter().map(|v| v * inv).collect()
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

#[inline]
fn silu_grad(x: f32) -> f32 {
    let s = sigmoid(x);
    s * (1.0 + x * (1.0 - s))
}

/// Forward cache saved by [`WorkspaceLoraBank::forward`] for exact analytical backward.
pub struct WorkspaceLoraCache {
    pub x: Vec<f32>,      // [in_dim] = [norm(h_48); norm(h_41)]
    pub h48_n: Vec<f32>,  // [d]
    pub pre: Vec<f32>,    // [rank]
    pub hid: Vec<f32>,    // [rank]
    pub out_raw: Vec<f32>,// [d]
    pub gate: f32,
}

/// Rank-`r` gated residual LoRA bank attached to the model's workspace taps `[h_48, h_41]`.
///
/// Stores ONLY parameters + compact J-space prototype vectors (zero raw text).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkspaceLoraBank {
    pub d: usize,
    pub in_dim: usize,
    pub rank: usize,
    pub a: Vec<f32>,      // [rank, in_dim]
    pub b: Vec<f32>,      // [d, rank] (zero-init -> Δh = 0 at birth)
    pub gate_w: Vec<f32>, // [d] (zero-init)
    pub gate_b: f32,      // init -2.0 (mild opening, opens during consolidation)
    // AdamW moments
    m_a: Vec<f32>, v_a: Vec<f32>,
    m_b: Vec<f32>, v_b: Vec<f32>,
    m_gw: Vec<f32>, v_gw: Vec<f32>,
    m_gb: f32, v_gb: f32,
    adam_t: i32,
    /// Compact J-space key prototypes belonging to facts consolidated in this bank (zero text).
    pub prototypes: Vec<Vec<f32>>,
    pub fact_count: usize,
    pub centroid: Vec<f32>,
}

impl WorkspaceLoraBank {
    pub fn new(d: usize, rank: usize, seed: u64) -> Self {
        let in_dim = 2 * d;
        let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let scale = 1.0 / (in_dim as f32).sqrt();
        let a: Vec<f32> = (0..rank * in_dim)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((s >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0;
                u * scale
            })
            .collect();
        let b = vec![0.0f32; d * rank];
        let gate_w = vec![0.0f32; d];
        Self {
            d,
            in_dim,
            rank,
            m_a: vec![0.0; a.len()],
            v_a: vec![0.0; a.len()],
            m_b: vec![0.0; b.len()],
            v_b: vec![0.0; b.len()],
            m_gw: vec![0.0; gate_w.len()],
            v_gw: vec![0.0; gate_w.len()],
            m_gb: 0.0,
            v_gb: 0.0,
            adam_t: 0,
            a,
            b,
            gate_w,
            gate_b: -2.0,
            prototypes: Vec::new(),
            fact_count: 0,
            centroid: Vec::new(),
        }
    }

    pub fn forward(&self, h41: &[f32], h48: &[f32]) -> (Vec<f32>, WorkspaceLoraCache) {
        let h48_n = rms_norm(h48, 1e-6);
        let h41_n = rms_norm(h41, 1e-6);
        let mut x = Vec::with_capacity(self.in_dim);
        x.extend_from_slice(&h48_n);
        x.extend_from_slice(&h41_n);

        let mut pre = vec![0.0f32; self.rank];
        let mut hid = vec![0.0f32; self.rank];
        for r in 0..self.rank {
            let p = dot(&self.a[r * self.in_dim..(r + 1) * self.in_dim], &x);
            pre[r] = p;
            hid[r] = silu(p);
        }

        let gate = sigmoid(dot(&self.gate_w, &h48_n) + self.gate_b);
        let mut out_raw = vec![0.0f32; self.d];
        let mut delta = vec![0.0f32; self.d];
        for i in 0..self.d {
            let o = dot(&self.b[i * self.rank..(i + 1) * self.rank], &hid);
            out_raw[i] = o;
            delta[i] = gate * o;
        }
        (
            delta,
            WorkspaceLoraCache { x, h48_n, pre, hid, out_raw, gate },
        )
    }

    /// Accumulate exact analytical gradients into `(ga, gb, ggw, ggb)` from `d_delta` (`[d]`).
    pub fn backward(
        &self,
        cache: &WorkspaceLoraCache,
        d_delta: &[f32],
        ga: &mut [f32],
        gb: &mut [f32],
        ggw: &mut [f32],
        ggb: &mut f32,
    ) {
        let g = cache.gate;
        let mut d_gate = 0.0f32;
        let mut d_hid = vec![0.0f32; self.rank];

        for i in 0..self.d {
            let dd = d_delta[i];
            d_gate += dd * cache.out_raw[i];
            let d_out_i = dd * g;
            let b_row = &self.b[i * self.rank..(i + 1) * self.rank];
            let gb_row = &mut gb[i * self.rank..(i + 1) * self.rank];
            for r in 0..self.rank {
                gb_row[r] += d_out_i * cache.hid[r];
                d_hid[r] += d_out_i * b_row[r];
            }
        }
        let d_z = d_gate * g * (1.0 - g);
        *ggb += d_z;
        for i in 0..self.d {
            ggw[i] += d_z * cache.h48_n[i];
        }
        for r in 0..self.rank {
            let dp = d_hid[r] * silu_grad(cache.pre[r]);
            if dp == 0.0 {
                continue;
            }
            let ga_row = &mut ga[r * self.in_dim..(r + 1) * self.in_dim];
            for j in 0..self.in_dim {
                ga_row[j] += dp * cache.x[j];
            }
        }
    }

    /// Apply one clipped AdamW step from accumulated gradients.
    pub fn adamw_step(
        &mut self,
        ga: &[f32],
        gb: &[f32],
        ggw: &[f32],
        ggb: f32,
        lr: f32,
        wd: f32,
        clip_norm: f32,
    ) {
        let norm_sq: f32 = ga.iter().map(|x| x * x).sum::<f32>()
            + gb.iter().map(|x| x * x).sum::<f32>()
            + ggw.iter().map(|x| x * x).sum::<f32>()
            + ggb * ggb;
        let gn = norm_sq.sqrt();
        let sc = if clip_norm > 0.0 && gn > clip_norm { clip_norm / gn } else { 1.0 };

        self.adam_t += 1;
        let b1 = 0.9f32;
        let b2 = 0.999f32;
        let eps = 1e-8f32;
        let bc1 = 1.0 - b1.powi(self.adam_t);
        let bc2 = 1.0 - b2.powi(self.adam_t);

        let upd = |p: &mut [f32], m: &mut [f32], v: &mut [f32], g: &[f32]| {
            for i in 0..p.len() {
                let gi = g[i] * sc;
                m[i] = b1 * m[i] + (1.0 - b1) * gi;
                v[i] = b2 * v[i] + (1.0 - b2) * gi * gi;
                let mh = m[i] / bc1;
                let vh = v[i] / bc2;
                p[i] -= lr * (mh / (vh.sqrt() + eps) + wd * p[i]);
            }
        };
        upd(&mut self.a, &mut self.m_a, &mut self.v_a, ga);
        upd(&mut self.b, &mut self.m_b, &mut self.v_b, gb);
        upd(&mut self.gate_w, &mut self.m_gw, &mut self.v_gw, ggw);
        let gi = ggb * sc;
        self.m_gb = b1 * self.m_gb + (1.0 - b1) * gi;
        self.v_gb = b2 * self.v_gb + (1.0 - b2) * gi * gi;
        self.gate_b -= lr * ((self.m_gb / bc1) / ((self.v_gb / bc2).sqrt() + eps));
    }

    pub fn add_prototype(&mut self, key: Vec<f32>) {
        let kn = normalize_l2(key);
        if self.centroid.is_empty() {
            self.centroid = kn.clone();
        } else {
            let n = self.prototypes.len() as f32;
            for (c, &x) in self.centroid.iter_mut().zip(&kn) {
                *c = (*c * n + x) / (n + 1.0);
            }
            self.centroid = normalize_l2(std::mem::take(&mut self.centroid));
        }
        self.prototypes.push(kn);
    }

    /// Frobenius norm of `B`, used as a lightweight saturation diagnostic.
    pub fn b_fro_norm(&self) -> f32 {
        self.b.iter().map(|x| x * x).sum::<f32>().sqrt()
    }

    /// Cosine match score against this bank's stored J-space prototypes.
    pub fn match_score(&self, query_key: &[f32]) -> f32 {
        if self.prototypes.is_empty() {
            return -1.0;
        }
        let mut best = -1.0f32;
        for p in &self.prototypes {
            let c = cosine(query_key, p);
            if c > best {
                best = c;
            }
        }
        best
    }

    pub fn is_saturated(&self, fact_cap: usize, max_b_norm: f32) -> bool {
        self.fact_count >= fact_cap || (max_b_norm > 0.0 && self.b_fro_norm() >= max_b_norm)
    }
}

/// Growable pool of J-space-routed plastic LoRA banks with dual shadow pricing.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RoutedPlasticMemory {
    pub d: usize,
    pub rank: usize,
    pub cos_thresh: f32,
    pub fact_cap: usize,
    pub max_banks: usize,
    pub max_b_norm: f32,
    pub banks: Vec<WorkspaceLoraBank>,
    pub dual: DualShadowPrice,
    pub next_seed: u64,
}

impl RoutedPlasticMemory {
    pub fn new(d: usize, rank: usize, cos_thresh: f32, fact_cap: usize, max_banks: usize) -> Self {
        Self {
            d,
            rank,
            cos_thresh,
            fact_cap,
            max_banks,
            max_b_norm: 0.0,
            banks: Vec::new(),
            dual: DualShadowPrice::default(),
            next_seed: 0xE9_2026_0001,
        }
    }

    /// Route an unseen query J-space key to the highest-scoring bank above `cos_thresh`.
    /// Returns `None` when no bank clears the threshold (protecting untouched base controls).
    pub fn route(&self, query_key: &[f32]) -> Option<(usize, f32)> {
        let mut best: Option<(usize, f32)> = None;
        for (bi, bank) in self.banks.iter().enumerate() {
            let sc = bank.match_score(query_key);
            if best.map_or(true, |(_, bs)| sc > bs) {
                best = Some((bi, sc));
            }
        }
        match best {
            Some((bi, sc)) if sc >= self.cos_thresh => Some((bi, sc)),
            _ => None,
        }
    }

    /// Assign a new episode key to the best unsaturated bank above `cos_thresh`,
    /// or spawn a fresh specialist bank (structural neurogenesis) if saturated or novel.
    pub fn assign_or_spawn(&mut self, key: Vec<f32>) -> (usize, bool) {
        let mut best_open: Option<(usize, f32)> = None;
        for (bi, bank) in self.banks.iter().enumerate() {
            if bank.is_saturated(self.fact_cap, self.max_b_norm) {
                continue;
            }
            let sc = bank.match_score(&key);
            if best_open.map_or(true, |(_, bs)| sc > bs) {
                best_open = Some((bi, sc));
            }
        }
        if let Some((bi, sc)) = best_open {
            if sc >= self.cos_thresh || self.banks.len() >= self.max_banks {
                return (bi, false);
            }
        }
        if self.banks.len() < self.max_banks {
            let seed = self.next_seed;
            self.next_seed += 1;
            self.banks.push(WorkspaceLoraBank::new(self.d, self.rank, seed));
            let bi = self.banks.len() - 1;
            return (bi, true);
        }
        // Fallback when all banks are full: pick highest cosine match overall.
        let (bi, _) = self
            .banks
            .iter()
            .enumerate()
            .map(|(i, b)| (i, b.match_score(&key)))
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap();
        (bi, false)
    }

    /// Route `query_key` and compute the matched bank's residual delta `Δh`
    /// from `(h_mid, h_top)`, returning `None` if no bank clears `cos_thresh`.
    pub fn forward_delta(
        &self,
        query_key: &[f32],
        h_top: &[f32],
        h_mid: &[f32],
        _rms_eps: f32,
    ) -> Option<(usize, f32, Vec<f32>)> {
        let (bi, sim) = self.route(query_key)?;
        let (delta, _) = self.banks[bi].forward(h_mid, h_top);
        Some((bi, sim, delta))
    }

    /// Persist this routed plastic memory (`"RPM1"` magic + bincode payload).
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), String> {
        let payload = bincode::serialize(self).map_err(|e| format!("serialize RPM1: {e}"))?;
        let mut f = File::create(path.as_ref()).map_err(|e| format!("create RPM1: {e}"))?;
        f.write_all(b"RPM1").map_err(|e| e.to_string())?;
        f.write_all(&payload).map_err(|e| e.to_string())?;
        Ok(())
    }

    /// Load a persisted routed plastic memory (`"RPM1"` magic + bincode payload).
    pub fn load(path: impl AsRef<Path>) -> Result<Self, String> {
        let mut f = File::open(path.as_ref()).map_err(|e| format!("open RPM1: {e}"))?;
        let mut magic = [0u8; 4];
        f.read_exact(&mut magic).map_err(|e| e.to_string())?;
        if &magic != b"RPM1" {
            return Err(format!("bad RPM1 magic: {:?}", magic));
        }
        let mut buf = Vec::new();
        f.read_to_end(&mut buf).map_err(|e| e.to_string())?;
        bincode::deserialize(&buf).map_err(|e| format!("deserialize RPM1: {e}"))
    }
}

/// Unsupervised Bayesian precision / uncertainty gate for memory override.
///
/// Near-exact episodic matches (`cos_sim >= cos_override`) always fire at full strength (`1.0`).
/// Fuzzier paraphrase matches yield to high-confidence frozen priors (`H(p_base) < h_floor`),
/// ramping linearly to `1.0` as base Shannon entropy (in nats) rises across `[h_floor, h_floor + h_span]`.
/// Uses only the frozen model's own logits (zero labels, zero control peeking).
pub fn uncertainty_gate(
    base_logits: &[f32],
    cos_sim: f32,
    cos_override: f32,
    h_floor: f32,
    h_span: f32,
) -> f32 {
    if h_floor < 0.0 || cos_sim >= cos_override {
        return 1.0;
    }
    if base_logits.is_empty() {
        return 1.0;
    }
    let mx = base_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum_e = 0.0f64;
    let mut sum_e_z = 0.0f64;
    for &z in base_logits {
        let d = (z - mx) as f64;
        let e = d.exp();
        sum_e += e;
        sum_e_z += e * d;
    }
    // H = log(sum_e) - sum(p * (z - mx))
    let h = (sum_e.max(1e-30).ln() - sum_e_z / sum_e.max(1e-30)).max(0.0) as f32;
    ((h - h_floor) / h_span.max(1e-4)).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_init_produces_zero_delta() {
        let bank = WorkspaceLoraBank::new(16, 4, 42);
        let h41 = vec![0.3f32; 16];
        let h48 = vec![-0.7f32; 16];
        let (delta, _) = bank.forward(&h41, &h48);
        assert!(delta.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn workspace_lora_backward_matches_finite_diff() {
        let d = 8usize;
        let rank = 4usize;
        let mut bank = WorkspaceLoraBank::new(d, rank, 99);
        for (i, v) in bank.b.iter_mut().enumerate() {
            *v = ((i as f32) * 0.37).sin() * 0.25;
        }
        for (i, v) in bank.gate_w.iter_mut().enumerate() {
            *v = ((i as f32) * 0.51).cos() * 0.2;
        }
        bank.gate_b = 0.3;

        let h41: Vec<f32> = (0..d).map(|i| ((i as f32) * 0.7).sin() * 1.3).collect();
        let h48: Vec<f32> = (0..d).map(|i| ((i as f32) * 1.1).cos() * 0.9).collect();
        let target: Vec<f32> = (0..d).map(|i| ((i as f32) * 0.43).sin() * 0.5).collect();

        let (delta, cache) = bank.forward(&h41, &h48);
        let d_delta: Vec<f32> = delta.iter().zip(&target).map(|(p, t)| p - t).collect();

        let mut ga = vec![0.0f32; bank.a.len()];
        let mut gb = vec![0.0f32; bank.b.len()];
        let mut ggw = vec![0.0f32; bank.gate_w.len()];
        let mut ggb = 0.0f32;
        bank.backward(&cache, &d_delta, &mut ga, &mut gb, &mut ggw, &mut ggb);

        let loss = |bk: &WorkspaceLoraBank| -> f64 {
            let (out, _) = bk.forward(&h41, &h48);
            out.iter().zip(&target).map(|(&p, &t)| 0.5 * (p as f64 - t as f64) * (p as f64 - t as f64)).sum()
        };
        let eps = 5e-3f32;
        let check = |ana: f32, num: f64, name: &str| {
            let af = ana as f64;
            let rel = (af - num).abs() / (1e-5 + af.abs().max(num.abs()));
            assert!(rel < 1e-2, "{name}: ana={ana} num={num} rel={rel}");
        };
        for i in [0usize, 5, 17, 31] {
            let orig = bank.a[i];
            bank.a[i] = orig + eps; let lp = loss(&bank);
            bank.a[i] = orig - eps; let lm = loss(&bank);
            bank.a[i] = orig;
            check(ga[i], (lp - lm) / (2.0 * eps as f64), &format!("a[{i}]"));
        }
        for i in [0usize, 7, 19] {
            let orig = bank.b[i];
            bank.b[i] = orig + eps; let lp = loss(&bank);
            bank.b[i] = orig - eps; let lm = loss(&bank);
            bank.b[i] = orig;
            check(gb[i], (lp - lm) / (2.0 * eps as f64), &format!("b[{i}]"));
        }
        for i in [0usize, 3, 7] {
            let orig = bank.gate_w[i];
            bank.gate_w[i] = orig + eps; let lp = loss(&bank);
            bank.gate_w[i] = orig - eps; let lm = loss(&bank);
            bank.gate_w[i] = orig;
            check(ggw[i], (lp - lm) / (2.0 * eps as f64), &format!("gw[{i}]"));
        }
        let orig = bank.gate_b;
        bank.gate_b = orig + eps; let lp = loss(&bank);
        bank.gate_b = orig - eps; let lm = loss(&bank);
        bank.gate_b = orig;
        check(ggb, (lp - lm) / (2.0 * eps as f64), "gate_b");
    }

    #[test]
    fn routed_memory_spawns_on_saturation_and_rejects_unrelated_controls() {
        let mut mem = RoutedPlasticMemory::new(8, 4, 0.70, 2, 4);
        let k_a1 = vec![1.0, 0.0, 0.0, 0.0];
        let k_a2 = vec![0.99, 0.1, 0.0, 0.0];
        let k_a3 = vec![0.98, 0.15, 0.0, 0.0];
        let k_ctrl = vec![0.0, 0.0, 1.0, 0.0];

        let (b0, sp0) = mem.assign_or_spawn(k_a1.clone());
        assert_eq!((b0, sp0), (0, true));
        mem.banks[b0].add_prototype(k_a1.clone());
        mem.banks[b0].fact_count += 1;

        let (b1, sp1) = mem.assign_or_spawn(k_a2.clone());
        assert_eq!((b1, sp1), (0, false));
        mem.banks[b1].add_prototype(k_a2);
        mem.banks[b1].fact_count += 1;

        // Bank 0 is now saturated (fact_count == 2), so neurogenesis spawns bank 1!
        let (b2, sp2) = mem.assign_or_spawn(k_a3);
        assert_eq!((b2, sp2), (1, true));

        // Unrelated control is cleanly rejected (returns None -> zero base drift)
        assert!(mem.route(&k_ctrl).is_none());
        // Matching query routes straight to bank 0
        assert_eq!(mem.route(&k_a1).map(|(i, _)| i), Some(0));
    }

    #[test]
    fn uncertainty_gate_respects_entropy_and_override() {
        // Very peaked distribution -> H ≈ 0.0
        let peaked = [20.0f32, 0.0, 0.0, 0.0];
        // Uniform 16-way -> H = ln(16) ≈ 2.77
        let flat = vec![0.0f32; 16];
        assert_eq!(uncertainty_gate(&peaked, 0.85, 0.95, 0.6, 1.2), 0.0);
        assert!((uncertainty_gate(&flat, 0.85, 0.95, 0.6, 1.2) - 1.0).abs() < 1e-6);
        // Near-exact episodic match overrides even a peaked frozen prior
        assert_eq!(uncertainty_gate(&peaked, 0.96, 0.95, 0.6, 1.2), 1.0);
        // Negative h_floor disables gating cleanly
        assert_eq!(uncertainty_gate(&peaked, 0.85, 0.95, -1.0, 1.2), 1.0);
    }

    #[test]
    fn routed_plastic_memory_save_load_roundtrip() {
        let d = 8usize;
        let mut mem = RoutedPlasticMemory::new(d, 4, 0.70, 4, 4);
        let key = vec![0.6f32, 0.8, 0.0, 0.0];
        let (bi, spawned) = mem.assign_or_spawn(key.clone());
        assert!(spawned);
        let h_mid: Vec<f32> = (0..d).map(|i| ((i as f32) * 0.5).sin()).collect();
        let h_top: Vec<f32> = (0..d).map(|i| ((i as f32) * 0.9).cos()).collect();
        let (_, cache) = mem.banks[bi].forward(&h_mid, &h_top);
        let mut ga = vec![0.0f32; mem.banks[bi].a.len()];
        let mut gb = vec![0.0f32; mem.banks[bi].b.len()];
        let mut ggw = vec![0.0f32; mem.banks[bi].gate_w.len()];
        let mut ggb = 0.0f32;
        let d_delta = vec![0.25f32; d];
        mem.banks[bi].backward(&cache, &d_delta, &mut ga, &mut gb, &mut ggw, &mut ggb);
        mem.banks[bi].adamw_step(&ga, &gb, &ggw, ggb, 1e-2, 0.0, 1.0);
        mem.banks[bi].add_prototype(key.clone());
        mem.banks[bi].fact_count = 1;
        mem.dual.update(4.3, 4.0);

        let path = std::env::temp_dir().join(format!(
            "modgrad_rpm1_test_{}.bin",
            std::process::id()
        ));
        mem.save(&path).expect("save RPM1");
        let loaded = RoutedPlasticMemory::load(&path).expect("load RPM1");
        let _ = std::fs::remove_file(&path);

        assert_eq!(mem.route(&key), loaded.route(&key));
        let (b0, s0, d0) = mem.forward_delta(&key, &h_top, &h_mid, 1e-6).unwrap();
        let (b1, s1, d1) = loaded.forward_delta(&key, &h_top, &h_mid, 1e-6).unwrap();
        assert_eq!(b0, b1);
        assert_eq!(s0.to_bits(), s1.to_bits());
        assert_eq!(d0.len(), d1.len());
        for (a, b) in d0.iter().zip(&d1) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        assert_eq!(loaded.dual.lambda.to_bits(), mem.dual.lambda.to_bits());
    }
}
