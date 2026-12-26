//! Simplex-slot-anchored Proof-of-Throughput (`SpeedCertificate` + `SpeedTier`) bound to
//! ZODA 1-layer SwiGLU MLP verification.
//!
//! Because no pure ZK proof can prove wall-clock speed on its own, throughput is anchored
//! between two consensus events:
//! 1. Unpredictable `SpeedChallenge` derived from Simplex `start_slot` + `start_block_hash`
//!    (2-second slots on Penumbra-2), preventing precomputation.
//! 2. Provider generates `tokens_generated` tokens and commits a ZODA `GF(2^32)` trace whose
//!    `batch.session_id == challenge.prompt_seed`, landing by `end_slot`.
//! 3. Any 8 GB auditor spot-checks 1 random MLP layer from `zoda_root`, preventing tiny-model
//!    or unauthorized Q4/FP8 speed cheating.

use serde::{Deserialize, Serialize};

use crate::crypto::{penumbra_blake3_hash, Hash32};
use crate::zoda::{
    audit_zoda_mlp_trace, PrecisionTier, SwiGluLayerWeights, ZodaAuditReport, ZodaShard,
};

/// Penumbra-2 Simplex consensus slot duration in milliseconds (2.0 s).
pub const SIMPLEX_SLOT_MS: u64 = 2_000;

/// Objective on-chain throughput tier proven via Simplex slots + ZODA MLP verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SpeedTier {
    Economy,
    Fast,
    Turbo,
}

impl SpeedTier {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "economy" => Ok(Self::Economy),
            "fast" => Ok(Self::Fast),
            "turbo" => Ok(Self::Turbo),
            other => Err(format!(
                "unknown speed tier `{other}` (expected economy, fast, or turbo)"
            )),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Economy => "economy",
            Self::Fast => "fast",
            Self::Turbo => "turbo",
        }
    }

    pub fn rank(&self) -> u8 {
        match self {
            Self::Economy => 1,
            Self::Fast => 2,
            Self::Turbo => 3,
        }
    }

    pub fn min_tok_per_s(&self) -> f64 {
        match self {
            Self::Economy => 15.0,
            Self::Fast => 40.0,
            Self::Turbo => 80.0,
        }
    }

    pub fn from_tok_per_s(tps: f64) -> Option<Self> {
        if tps >= 80.0 {
            Some(Self::Turbo)
        } else if tps >= 40.0 {
            Some(Self::Fast)
        } else if tps >= 15.0 {
            Some(Self::Economy)
        } else {
            None
        }
    }
}

/// Unpredictable burst challenge derived from a Simplex block hash.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpeedChallenge {
    pub start_slot: u64,
    pub block_hash: Hash32,
    pub model_id: Hash32,
    pub target_tokens: u32,
    pub prompt_seed: Hash32,
}

impl SpeedChallenge {
    pub fn derive(
        start_slot: u64,
        block_hash: Hash32,
        model_id: Hash32,
        target_tokens: u32,
    ) -> Self {
        let mut buf = Vec::with_capacity(8 + 32 + 32 + 4);
        buf.extend_from_slice(&start_slot.to_le_bytes());
        buf.extend_from_slice(&block_hash);
        buf.extend_from_slice(&model_id);
        buf.extend_from_slice(&target_tokens.to_le_bytes());
        let prompt_seed = penumbra_blake3_hash(b"penumbra2-speed-vrf-v1", &buf);
        Self {
            start_slot,
            block_hash,
            model_id,
            target_tokens,
            prompt_seed,
        }
    }
}

/// Provider's submitted Proof-of-Throughput certificate anchored between two Simplex slots.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SpeedCertificate {
    pub provider_id: String,
    pub model_id: Hash32,
    pub declared_tier: PrecisionTier,
    pub start_slot: u64,
    pub start_block_hash: Hash32,
    pub end_slot: u64,
    pub tokens_generated: u32,
    pub prompt_seed: Hash32,
    pub zoda_root: Hash32,
    pub slot_ms: u64,
}

impl SpeedCertificate {
    pub fn elapsed_slots(&self) -> u64 {
        self.end_slot.saturating_sub(self.start_slot)
    }

    pub fn elapsed_ms(&self) -> u64 {
        self.elapsed_slots().saturating_mul(self.slot_ms)
    }

    pub fn proven_tok_per_s(&self) -> f64 {
        let ms = self.elapsed_ms();
        if ms == 0 {
            0.0
        } else {
            self.tokens_generated as f64 / (ms as f64 / 1_000.0)
        }
    }

    pub fn proven_speed_tier(&self) -> Option<SpeedTier> {
        SpeedTier::from_tok_per_s(self.proven_tok_per_s())
    }
}

/// Verified result pairing slot-derived throughput with the ZODA 1-layer MLP audit.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VerifiedSpeedAttestation {
    pub provider_id: String,
    pub start_slot: u64,
    pub end_slot: u64,
    pub elapsed_ms: u64,
    pub tokens_generated: u32,
    pub proven_tok_per_s: f64,
    pub speed_tier: Option<SpeedTier>,
    pub zoda_audit: ZodaAuditReport,
    pub valid: bool,
}

/// Verify a `SpeedCertificate`:
/// 1. Validates slot interval, token count, and slot duration.
/// 2. Re-derives the VRF `SpeedChallenge` and confirms `cert.prompt_seed` matches (no forged prompt).
/// 3. Audits the ZODA-committed 1-layer SwiGLU MLP trace against `cert.declared_tier`.
/// 4. Enforces `zoda_audit.batch_session_id == cert.prompt_seed` (no replaying an old trace!).
/// 5. Computes sustained `tok/s` lower bound and objective `SpeedTier` badge.
pub fn verify_speed_certificate(
    cert: &SpeedCertificate,
    sampled_shards: &[ZodaShard],
    layers: &[SwiGluLayerWeights],
    sample_seed: &Hash32,
) -> Result<VerifiedSpeedAttestation, String> {
    if cert.end_slot <= cert.start_slot {
        return Err(format!(
            "invalid slot interval: end_slot ({}) <= start_slot ({})",
            cert.end_slot, cert.start_slot
        ));
    }
    if cert.tokens_generated == 0 {
        return Err("tokens_generated must be > 0".into());
    }
    if cert.slot_ms == 0 {
        return Err("slot_ms must be > 0".into());
    }

    let expected_challenge = SpeedChallenge::derive(
        cert.start_slot,
        cert.start_block_hash,
        cert.model_id,
        cert.tokens_generated,
    );
    if cert.prompt_seed != expected_challenge.prompt_seed {
        return Err("prompt_seed does not match Simplex VRF challenge (forged or stale)".into());
    }

    let zoda_audit = audit_zoda_mlp_trace(
        &cert.zoda_root,
        sampled_shards,
        layers,
        cert.declared_tier,
        sample_seed,
    )?;

    if zoda_audit.batch_session_id != cert.prompt_seed {
        return Err(
            "ZODA trace session_id does not match challenge prompt_seed (replay rejected)".into(),
        );
    }

    let elapsed_ms = cert.elapsed_ms();
    let proven_tok_per_s = cert.proven_tok_per_s();
    let speed_tier = if zoda_audit.passed {
        SpeedTier::from_tok_per_s(proven_tok_per_s)
    } else {
        None
    };
    let valid = zoda_audit.passed;

    Ok(VerifiedSpeedAttestation {
        provider_id: cert.provider_id.clone(),
        start_slot: cert.start_slot,
        end_slot: cert.end_slot,
        elapsed_ms,
        tokens_generated: cert.tokens_generated,
        proven_tok_per_s,
        speed_tier,
        zoda_audit,
        valid,
    })
}
