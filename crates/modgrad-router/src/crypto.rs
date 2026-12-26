//! Exact Penumbra-2-compatible BLAKE3 sponge hashing and post-quantum PayWord channels.
//!
//! Matches `/home/alice/rotko/penumbra/crates/pq/pq-pool/src/keys.rs` and `compute.rs`
//! byte-for-byte using `ligerito::FiatShamir::new_blake3()`.

use ligerito::{FiatShamir, Transcript};
use ligerito_binary_fields::{BinaryElem128, BinaryFieldElement};
use serde::{Deserialize, Serialize};

pub type Hash32 = [u8; 32];

/// Exact PayWord hash-chain domain tag from Penumbra-2 `compute.rs`.
pub const PAYWORD_CHAIN_DOMAIN: &[u8] = b"penumbra2-compute-payword-v1";

/// Exact domain-separated 32-byte BLAKE3 digest matching Penumbra-2 `pq-pool::keys::blake3_hash`.
#[inline]
pub fn penumbra_blake3_hash(domain: &[u8], data: &[u8]) -> Hash32 {
    let mut fs = FiatShamir::new_blake3();
    fs.absorb_bytes(domain, data);
    let c0 = fs.get_challenge::<BinaryElem128>().poly().value();
    let c1 = fs.get_challenge::<BinaryElem128>().poly().value();
    let mut out = [0u8; 32];
    out[..16].copy_from_slice(&c0.to_le_bytes());
    out[16..].copy_from_slice(&c1.to_le_bytes());
    out
}

/// Lowercase hex encoder.
pub fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0xf) as usize] as char);
    }
    s
}

/// Hex decoder accepting optional `0x`/`0X` prefix.
pub fn hex_decode(s: &str) -> Result<Vec<u8>, String> {
    let clean = s
        .trim()
        .strip_prefix("0x")
        .or_else(|| s.trim().strip_prefix("0X"))
        .unwrap_or(s.trim());
    if clean.len() % 2 != 0 {
        return Err(format!("odd hex length ({})", clean.len()));
    }
    let bytes = clean.as_bytes();
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for i in (0..bytes.len()).step_by(2) {
        let hi = nibble(bytes[i])?;
        let lo = nibble(bytes[i + 1])?;
        out.push((hi << 4) | lo);
    }
    Ok(out)
}

#[inline]
fn nibble(b: u8) -> Result<u8, String> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(format!("invalid hex byte 0x{b:02x}")),
    }
}

/// One PayWord hash-chain step: `H(x)`.
#[inline]
pub fn chain_step(x: &Hash32) -> Hash32 {
    penumbra_blake3_hash(PAYWORD_CHAIN_DOMAIN, x)
}

/// `H^n(x)`.
pub fn chain_hash(x: &Hash32, n: u64) -> Hash32 {
    let mut h = *x;
    for _ in 0..n {
        h = chain_step(&h);
    }
    h
}

/// Compute the PayWord preimage paying for `units_paid` units out of `credits`:
/// `chain[credits - units_paid] = H^(credits - units_paid)(seed)`.
pub fn payword_token(seed: &Hash32, credits: u64, units_paid: u64) -> Hash32 {
    assert!(units_paid <= credits, "units_paid exceeds channel credits");
    chain_hash(seed, credits - units_paid)
}

/// Verify that `preimage` unlocks `units` credits against `hash_root`.
pub fn verify_payword(hash_root: &Hash32, preimage: &Hash32, units: u64) -> bool {
    chain_hash(preimage, units) == *hash_root
}

/// Deterministic PRNG (`SplitMix64`) used for synthetic benchmarks and seeds.
#[derive(Clone, Debug)]
pub struct SplitMix64(pub u64);

impl SplitMix64 {
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn next_f32_signed(&mut self) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / ((1u64 << 24) as f32);
        u * 2.0 - 1.0
    }

    pub fn next_hash32(&mut self) -> Hash32 {
        let mut out = [0u8; 32];
        for chunk in out.chunks_exact_mut(8) {
            chunk.copy_from_slice(&self.next_u64().to_le_bytes());
        }
        out
    }
}

/// Post-quantum PayWord hash-chain micropayment channel matching Penumbra-2 `ComputeChannel`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PayWordChannel {
    pub channel_id: Hash32,
    pub provider_id: String,
    pub credits: u64,
    pub unit_price_um: u64,
    pub hash_root: Hash32,
    /// Only populated on the router/buyer (holder) side to mint progressive preimages.
    #[serde(skip_serializing)]
    seed: Option<Hash32>,
    pub highest_units_paid: u64,
    pub highest_preimage: Option<Hash32>,
    pub settled: bool,
}

impl PayWordChannel {
    /// Open a new PayWord channel funded with `credits` units at `unit_price_um`.
    pub fn open(provider_id: &str, credits: u64, unit_price_um: u64, seed: Hash32) -> Self {
        let hash_root = chain_hash(&seed, credits);
        let mut id_buf = Vec::with_capacity(provider_id.len() + 40);
        id_buf.extend_from_slice(provider_id.as_bytes());
        id_buf.extend_from_slice(&hash_root);
        id_buf.extend_from_slice(&credits.to_le_bytes());
        let channel_id = penumbra_blake3_hash(b"penumbra2-compute-channel-id", &id_buf);
        Self {
            channel_id,
            provider_id: provider_id.to_string(),
            credits,
            unit_price_um,
            hash_root,
            seed: Some(seed),
            highest_units_paid: 0,
            highest_preimage: None,
            settled: false,
        }
    }

    /// Remaining unpaid credits in this channel.
    pub fn remaining_credits(&self) -> u64 {
        self.credits.saturating_sub(self.highest_units_paid)
    }

    /// Holder side: advance the channel by `delta_units` and emit the cumulative `(units, preimage)`.
    pub fn mint_payment(&mut self, delta_units: u64) -> Result<(u64, Hash32), String> {
        if self.settled {
            return Err("channel already settled".into());
        }
        if delta_units == 0 {
            return Err("delta_units must be > 0".into());
        }
        let seed = self
            .seed
            .ok_or_else(|| "cannot mint payment without channel seed".to_string())?;
        let new_units = self
            .highest_units_paid
            .checked_add(delta_units)
            .ok_or_else(|| "channel units overflow".to_string())?;
        if new_units > self.credits {
            return Err(format!(
                "channel exhausted: need {new_units} > {} credits",
                self.credits
            ));
        }
        let preimage = payword_token(&seed, self.credits, new_units);
        debug_assert!(verify_payword(&self.hash_root, &preimage, new_units));
        self.highest_units_paid = new_units;
        self.highest_preimage = Some(preimage);
        Ok((new_units, preimage))
    }

    /// Provider side: verify a cumulative PayWord preimage strictly advances paid units.
    pub fn verify_and_advance(&mut self, units: u64, preimage: &Hash32) -> Result<u64, String> {
        if self.settled {
            return Err("channel already settled".into());
        }
        if units <= self.highest_units_paid || units > self.credits {
            return Err(format!(
                "invalid PayWord units {units} (prev={}, max={})",
                self.highest_units_paid, self.credits
            ));
        }
        if !verify_payword(&self.hash_root, preimage, units) {
            return Err("PayWord preimage does not hash to channel root".into());
        }
        let delta = units - self.highest_units_paid;
        self.highest_units_paid = units;
        self.highest_preimage = Some(*preimage);
        Ok(delta)
    }

    pub fn channel_id_hex(&self) -> String {
        hex_encode(&self.channel_id)
    }
}
