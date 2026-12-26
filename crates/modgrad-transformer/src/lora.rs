//! General-purpose low-rank adaptation (`LoRA`) forward/backward (`VJP`) and
//! checkpoint format (`"LORA1"`) for frozen dense or quantized linear layers.
//!
//! Pure Rust, zero `unsafe`, zero model-specific logic (CPU-unit-testable).

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;

use serde::{Deserialize, Serialize};

/// Saved forward intermediates for exact analytical [`LoraAdapter::backward`].
#[derive(Debug, Clone)]
pub struct LoraCache {
    pub x: Vec<f32>,
    pub h: Vec<f32>,
}

/// Rank-`r` linear adapter computing `Δy = (alpha / rank) * B (A x)`.
///
/// `A` (`[rank, in_dim]`) uses deterministic LCG initialization scaled by
/// `1 / sqrt(in_dim)` and `B` (`[out_dim, rank]`) is zero-initialized so
/// attaching a new adapter leaves the frozen base model unchanged (`Δy ≡ 0`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoraAdapter {
    pub in_dim: usize,
    pub out_dim: usize,
    pub rank: usize,
    pub alpha: f32,
    pub a: Vec<f32>,
    pub b: Vec<f32>,
    m_a: Vec<f32>,
    v_a: Vec<f32>,
    m_b: Vec<f32>,
    v_b: Vec<f32>,
    adam_t: i32,
}

impl LoraAdapter {
    /// Create a zero-delta adapter (`B = 0`) with deterministic LCG `A` init.
    pub fn new(in_dim: usize, out_dim: usize, rank: usize, alpha: f32, seed: u64) -> Self {
        let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let scale = 1.0 / (in_dim.max(1) as f32).sqrt();
        let a: Vec<f32> = (0..rank * in_dim)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((s >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0;
                u * scale
            })
            .collect();
        let b = vec![0.0f32; out_dim * rank];
        Self {
            in_dim,
            out_dim,
            rank,
            alpha,
            m_a: vec![0.0f32; a.len()],
            v_a: vec![0.0f32; a.len()],
            m_b: vec![0.0f32; b.len()],
            v_b: vec![0.0f32; b.len()],
            adam_t: 0,
            a,
            b,
        }
    }

    #[inline]
    pub fn scale(&self) -> f32 {
        if self.rank == 0 {
            0.0
        } else {
            self.alpha / self.rank as f32
        }
    }

    /// Compute `Δy = (alpha / rank) * B (A x)` and return the forward cache for backward.
    pub fn forward_delta(&self, x: &[f32]) -> (Vec<f32>, LoraCache) {
        debug_assert_eq!(x.len(), self.in_dim);
        let mut h = vec![0.0f32; self.rank];
        for r in 0..self.rank {
            let row = &self.a[r * self.in_dim..(r + 1) * self.in_dim];
            h[r] = row.iter().zip(x).map(|(w, v)| w * v).sum();
        }
        let sc = self.scale();
        let mut dy = vec![0.0f32; self.out_dim];
        for i in 0..self.out_dim {
            let row = &self.b[i * self.rank..(i + 1) * self.rank];
            let dot: f32 = row.iter().zip(&h).map(|(w, v)| w * v).sum();
            dy[i] = sc * dot;
        }
        (dy, LoraCache { x: x.to_vec(), h })
    }

    /// Accumulate exact analytical gradients into `ga` (`[rank, in_dim]`) and
    /// `gb` (`[out_dim, rank]`), and return `d_x_lora = (alpha / rank) * A^T (B^T d_out)`.
    pub fn backward(
        &self,
        cache: &LoraCache,
        d_out: &[f32],
        ga: &mut [f32],
        gb: &mut [f32],
    ) -> Vec<f32> {
        debug_assert_eq!(d_out.len(), self.out_dim);
        debug_assert_eq!(ga.len(), self.a.len());
        debug_assert_eq!(gb.len(), self.b.len());
        let sc = self.scale();
        let mut d_h = vec![0.0f32; self.rank];
        for i in 0..self.out_dim {
            let g = d_out[i] * sc;
            let b_row = &self.b[i * self.rank..(i + 1) * self.rank];
            let gb_row = &mut gb[i * self.rank..(i + 1) * self.rank];
            for r in 0..self.rank {
                gb_row[r] += g * cache.h[r];
                d_h[r] += g * b_row[r];
            }
        }
        let mut d_x = vec![0.0f32; self.in_dim];
        for r in 0..self.rank {
            let dh = d_h[r];
            if dh == 0.0 {
                continue;
            }
            let a_row = &self.a[r * self.in_dim..(r + 1) * self.in_dim];
            let ga_row = &mut ga[r * self.in_dim..(r + 1) * self.in_dim];
            for j in 0..self.in_dim {
                ga_row[j] += dh * cache.x[j];
                d_x[j] += dh * a_row[j];
            }
        }
        d_x
    }

    /// Apply one globally clipped AdamW step from accumulated gradients `(ga, gb)`.
    pub fn adamw_step(&mut self, ga: &[f32], gb: &[f32], lr: f32, wd: f32, clip_norm: f32) {
        let norm_sq: f32 =
            ga.iter().map(|x| x * x).sum::<f32>() + gb.iter().map(|x| x * x).sum::<f32>();
        let gn = norm_sq.sqrt();
        let sc = if clip_norm > 0.0 && gn > clip_norm {
            clip_norm / gn
        } else {
            1.0
        };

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
    }

    /// Frobenius norm of `B`, useful as an adapter magnitude / saturation diagnostic.
    pub fn b_fro_norm(&self) -> f32 {
        self.b.iter().map(|x| x * x).sum::<f32>().sqrt()
    }
}

/// Named collection of [`LoraAdapter`]s persisted with `"LORA1"` magic + bincode payload.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LoraBankSet {
    pub adapters: BTreeMap<String, LoraAdapter>,
}

impl LoraBankSet {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, name: impl Into<String>, adapter: LoraAdapter) {
        self.adapters.insert(name.into(), adapter);
    }

    pub fn get(&self, name: &str) -> Option<&LoraAdapter> {
        self.adapters.get(name)
    }

    pub fn get_mut(&mut self, name: &str) -> Option<&mut LoraAdapter> {
        self.adapters.get_mut(name)
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), String> {
        let payload = bincode::serialize(self).map_err(|e| format!("serialize LORA1: {e}"))?;
        let mut f = File::create(path.as_ref()).map_err(|e| format!("create LORA1: {e}"))?;
        f.write_all(b"LORA1").map_err(|e| e.to_string())?;
        f.write_all(&payload).map_err(|e| e.to_string())?;
        Ok(())
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self, String> {
        let mut f = File::open(path.as_ref()).map_err(|e| format!("open LORA1: {e}"))?;
        let mut magic = [0u8; 5];
        f.read_exact(&mut magic).map_err(|e| e.to_string())?;
        if &magic != b"LORA1" {
            return Err(format!("bad LORA1 magic: {:?}", magic));
        }
        let mut buf = Vec::new();
        f.read_to_end(&mut buf).map_err(|e| e.to_string())?;
        bincode::deserialize(&buf).map_err(|e| format!("deserialize LORA1: {e}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_init_produces_zero_delta() {
        let adapter = LoraAdapter::new(16, 12, 4, 8.0, 42);
        let x: Vec<f32> = (0..16).map(|i| (i as f32 * 0.37).sin()).collect();
        let (dy, _) = adapter.forward_delta(&x);
        assert_eq!(dy.len(), 12);
        assert!(dy.iter().all(|&v| v == 0.0));
        assert_eq!(adapter.b_fro_norm(), 0.0);
    }

    #[test]
    fn lora_backward_matches_finite_differences() {
        let in_dim = 6usize;
        let out_dim = 5usize;
        let rank = 3usize;
        let mut adapter = LoraAdapter::new(in_dim, out_dim, rank, 6.0, 123);
        for (i, v) in adapter.b.iter_mut().enumerate() {
            *v = ((i as f32) * 0.41).sin() * 0.35;
        }
        let x: Vec<f32> = (0..in_dim).map(|i| ((i as f32) * 0.73).cos() * 1.1).collect();
        let target: Vec<f32> = (0..out_dim).map(|i| ((i as f32) * 0.59).sin() * 0.7).collect();

        let (dy, cache) = adapter.forward_delta(&x);
        let d_out: Vec<f32> = dy.iter().zip(&target).map(|(p, t)| p - t).collect();
        let mut ga = vec![0.0f32; adapter.a.len()];
        let mut gb = vec![0.0f32; adapter.b.len()];
        let dx = adapter.backward(&cache, &d_out, &mut ga, &mut gb);

        let loss = |ad: &LoraAdapter, xv: &[f32]| -> f64 {
            let (out, _) = ad.forward_delta(xv);
            out.iter()
                .zip(&target)
                .map(|(&p, &t)| 0.5 * (p as f64 - t as f64) * (p as f64 - t as f64))
                .sum()
        };
        let eps = 1e-3f32;
        let check = |ana: f32, num: f64, name: &str| {
            let af = ana as f64;
            let rel = (af - num).abs() / (1e-5 + af.abs().max(num.abs()));
            assert!(rel < 1e-2, "{name}: ana={ana} num={num} rel={rel}");
        };

        for i in 0..adapter.a.len() {
            let orig = adapter.a[i];
            adapter.a[i] = orig + eps;
            let lp = loss(&adapter, &x);
            adapter.a[i] = orig - eps;
            let lm = loss(&adapter, &x);
            adapter.a[i] = orig;
            check(ga[i], (lp - lm) / (2.0 * eps as f64), &format!("a[{i}]"));
        }
        for i in 0..adapter.b.len() {
            let orig = adapter.b[i];
            adapter.b[i] = orig + eps;
            let lp = loss(&adapter, &x);
            adapter.b[i] = orig - eps;
            let lm = loss(&adapter, &x);
            adapter.b[i] = orig;
            check(gb[i], (lp - lm) / (2.0 * eps as f64), &format!("b[{i}]"));
        }
        let mut x_mut = x.clone();
        for j in 0..in_dim {
            let orig = x_mut[j];
            x_mut[j] = orig + eps;
            let lp = loss(&adapter, &x_mut);
            x_mut[j] = orig - eps;
            let lm = loss(&adapter, &x_mut);
            x_mut[j] = orig;
            check(dx[j], (lp - lm) / (2.0 * eps as f64), &format!("x[{j}]"));
        }
    }

    #[test]
    fn lora_bank_set_save_load_roundtrip() {
        let mut set = LoraBankSet::new();
        let mut ad = LoraAdapter::new(8, 6, 2, 4.0, 7);
        let x: Vec<f32> = (0..8).map(|i| i as f32 * 0.25).collect();
        let (_, cache) = ad.forward_delta(&x);
        let mut ga = vec![0.0f32; ad.a.len()];
        let mut gb = vec![0.0f32; ad.b.len()];
        let d_out = vec![0.3f32; 6];
        let _ = ad.backward(&cache, &d_out, &mut ga, &mut gb);
        ad.adamw_step(&ga, &gb, 1e-2, 1e-4, 1.0);
        set.insert("blk.6.wq", ad);

        let path = std::env::temp_dir().join(format!("modgrad_lora1_test_{}.bin", std::process::id()));
        set.save(&path).expect("save LORA1");
        let loaded = LoraBankSet::load(&path).expect("load LORA1");
        let _ = std::fs::remove_file(&path);

        let orig = set.get("blk.6.wq").unwrap();
        let got = loaded.get("blk.6.wq").unwrap();
        assert_eq!(orig.rank, got.rank);
        assert_eq!(orig.b_fro_norm().to_bits(), got.b_fro_norm().to_bits());
        let (d0, _) = orig.forward_delta(&x);
        let (d1, _) = got.forward_delta(&x);
        for (a, b) in d0.iter().zip(&d1) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
}
