//! Static architecture + solver configuration for the maze Sheaf-ADMM model.
//!
//! Mirrors the reference `configs/experiment/maze_sheaf.yaml` (resolved with the
//! `ModelConfig` defaults). Only the fields the forward pass actually consumes
//! are kept; the numbers are the Table-1 maze anchor (182K params).

use serde::{Deserialize, Serialize};

/// The eight grid directions, in the reference order used to stack the
/// per-direction restriction maps and LoRA slots (see `restriction_maps.py`
/// `get_direction_names(8)`).
pub const DIR_NAMES: [&str; 8] = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SheafConfig {
    pub d_v: usize,           // vertex stalk dim (10)
    pub d_e: usize,           // edge stalk dim (5)
    pub num_directions: usize, // 8
    pub patch: usize,         // 3
    pub num_classes: usize,   // 6
    pub enc_hidden: usize,    // 256
    pub dec_hidden: usize,    // 256
    pub lora_rank: usize,     // 4
    pub lora_alpha: f32,      // 1.0
    pub gamma: f32,           // 5.0  (soft-consensus weight in the prox z-solver)
    pub cg_iters: usize,      // 5    (fixed inner CG steps)
    pub q_epsilon: f32,       // 1e-4 (q_diag floor)
    pub rho_init: f32,        // 0.25 (offset for the softplus-parameterized rho)
    pub relaxation_alpha: f32, // 1.0 (ADMM over-relaxation; 1.0 = none)
    pub ln_eps: f32,          // 1e-6 (LayerNorm epsilon)
    pub rms_eps: f32,         // 1e-6 (RMSNorm epsilon)
    pub cg_denom_eps: f32,    // 1e-8 (CG denominator guard)
}

impl Default for SheafConfig {
    fn default() -> Self {
        Self {
            d_v: 10,
            d_e: 5,
            num_directions: 8,
            patch: 3,
            num_classes: 6,
            enc_hidden: 256,
            dec_hidden: 256,
            lora_rank: 4,
            lora_alpha: 1.0,
            gamma: 5.0,
            cg_iters: 5,
            q_epsilon: 1e-4,
            rho_init: 0.25,
            relaxation_alpha: 1.0,
            ln_eps: 1e-6,
            rms_eps: 1e-6,
            cg_denom_eps: 1e-8,
        }
    }
}

impl SheafConfig {
    /// Flattened per-agent patch length (`patch*patch*num_classes`).
    pub fn patch_len(&self) -> usize {
        self.patch * self.patch * self.num_classes
    }
    /// Decoder concat input length (`patch_len + d_v`).
    pub fn dec_in(&self) -> usize {
        self.patch_len() + self.d_v
    }
}
