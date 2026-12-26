//! Pure-Rust Polkadot/Substrate (`sr25519`, SS58 prefix 42) wallet for FLOP Network.
//!
//! Compatible with Polkadot.js, `subkey`, and FLOP's `MINER_SIGNER_FILE` (`0x` 32-byte hex seed).
//! Persists wallet files with `0600` permissions on Unix and never logs secrets.

use std::fs;
use std::path::{Path, PathBuf};

use bip39::{Language, Mnemonic};
use blake2::digest::consts::U32;
use blake2::{Blake2b, Blake2b512, Digest};
use parity_scale_codec::Encode;
use pbkdf2::pbkdf2_hmac;
use qrcode::{Color, QrCode};
use rand::rngs::OsRng;
use rand::RngCore;
use schnorrkel::context::signing_context;
use schnorrkel::derive::ChainCode;
use schnorrkel::{ExpansionMode, MiniSecretKey, PublicKey, Signature};
use serde::{Deserialize, Serialize};
use sha2::Sha512;

use crate::modelpack::hex_encode;

/// FLOP Network uses Substrate generic SS58 prefix 42.
pub const FLOP_SS58_PREFIX: u8 = 42;
pub const FLOP_DECIMALS: u32 = 18;
pub const FLOP_PLANCK_PER_TOKEN: u128 = 1_000_000_000_000_000_000;

/// Standard Substrate dev mnemonic used for `//Alice`, `//Bob`, etc.
pub const SUBSTRATE_DEV_MNEMONIC: &str =
    "bottom drive obey lake curtain smoke basket hold race lonely fit walk";

/// Decode hex string (optional `0x`/`0X` prefix) into bytes.
pub fn hex_decode(s: &str) -> Result<Vec<u8>, String> {
    let clean = s
        .trim()
        .strip_prefix("0x")
        .or_else(|| s.trim().strip_prefix("0X"))
        .unwrap_or(s.trim());
    if clean.len() % 2 != 0 {
        return Err(format!("odd hex length ({})", clean.len()));
    }
    let mut out = Vec::with_capacity(clean.len() / 2);
    let bytes = clean.as_bytes();
    for i in (0..bytes.len()).step_by(2) {
        let hi = hex_nibble(bytes[i])?;
        let lo = hex_nibble(bytes[i + 1])?;
        out.push((hi << 4) | lo);
    }
    Ok(out)
}

fn hex_nibble(b: u8) -> Result<u8, String> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(format!("invalid hex byte: 0x{b:02x}")),
    }
}

/// Write bytes with `0600` permissions on Unix.
pub fn write_secret_file(path: &Path, contents: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
        }
    }
    fs::write(path, contents).map_err(|e| format!("write {}: {e}", path.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(path, fs::Permissions::from_mode(0o600))
            .map_err(|e| format!("chmod 0600 {}: {e}", path.display()))?;
    }
    Ok(())
}

/// Default local wallet path: `$XDG_CONFIG_HOME/modgrad-flop-miner/wallet.json`
/// or `$HOME/.config/modgrad-flop-miner/wallet.json`.
pub fn default_wallet_path() -> PathBuf {
    if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
        if !xdg.trim().is_empty() {
            return PathBuf::from(xdg).join("modgrad-flop-miner").join("wallet.json");
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        if !home.trim().is_empty() {
            return PathBuf::from(home)
                .join(".config")
                .join("modgrad-flop-miner")
                .join("wallet.json");
        }
    }
    PathBuf::from("wallet.json")
}

/// Encode a 32-byte Substrate AccountId32 into SS58 with the given prefix (FLOP uses 42).
pub fn encode_ss58(pubkey: &[u8; 32], prefix: u8) -> String {
    let mut payload = Vec::with_capacity(35);
    if prefix < 64 {
        payload.push(prefix);
    } else {
        let ident = prefix as u16;
        let first = ((ident & 0b0000_0000_1111_1100) >> 2) as u8 | 0b0100_0000;
        let second = ((ident >> 8) as u8) | ((ident & 0b0000_0000_0000_0011) << 6) as u8;
        payload.push(first);
        payload.push(second);
    }
    payload.extend_from_slice(pubkey);

    let mut hasher = Blake2b512::new();
    hasher.update(b"SS58PRE");
    hasher.update(&payload);
    let hash = hasher.finalize();

    payload.extend_from_slice(&hash[..2]);
    bs58::encode(payload).into_string()
}

/// Decode an SS58 address (1-byte or 2-byte prefix, Blake2b512 `"SS58PRE"` checksum verified)
/// or a `0x`-prefixed 32-byte hex public key into `[u8; 32]`.
pub fn decode_ss58(input: &str) -> Result<[u8; 32], String> {
    let s = input.trim();
    if s.is_empty() {
        return Err("empty address".into());
    }
    if s.starts_with("0x") || s.starts_with("0X") {
        let bytes = hex_decode(s)?;
        if bytes.len() != 32 {
            return Err(format!("hex account id must be 32 bytes, got {}", bytes.len()));
        }
        let mut arr = [0u8; 32];
        arr.copy_from_slice(&bytes);
        return Ok(arr);
    }

    let raw = bs58::decode(s)
        .into_vec()
        .map_err(|e| format!("invalid base58 in SS58 address: {e}"))?;
    if raw.len() < 3 {
        return Err("SS58 address too short".into());
    }
    let prefix_len = if raw[0] < 64 {
        1usize
    } else if raw[0] < 128 {
        2usize
    } else {
        return Err(format!("unsupported SS58 prefix byte {}", raw[0]));
    };
    let expected_len = prefix_len + 32 + 2;
    if raw.len() != expected_len {
        return Err(format!(
            "invalid SS58 length: expected {expected_len}, got {}",
            raw.len()
        ));
    }

    let payload = &raw[..prefix_len + 32];
    let checksum = &raw[prefix_len + 32..];
    let mut hasher = Blake2b512::new();
    hasher.update(b"SS58PRE");
    hasher.update(payload);
    let hash = hasher.finalize();
    if checksum != &hash[..2] {
        return Err("invalid SS58 checksum".into());
    }

    let mut arr = [0u8; 32];
    arr.copy_from_slice(&raw[prefix_len..prefix_len + 32]);
    Ok(arr)
}

/// Returns true if `input` is a valid SS58 address or 32-byte `0x` hex public key.
pub fn validate_ss58(input: &str) -> bool {
    decode_ss58(input).is_ok()
}

/// Short display form of an SS58 address (`5Grwva...KutQY`).
pub fn short_ss58(ss58: &str) -> String {
    if ss58.len() <= 14 {
        ss58.to_string()
    } else {
        format!("{}...{}", &ss58[..6], &ss58[ss58.len() - 5..])
    }
}

/// On-disk JSON format stored with mode `0600`.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct WalletFile {
    label: String,
    ss58: String,
    public_key_hex: String,
    seed_hex: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    mnemonic: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    derivation_path: Option<String>,
}

/// In-memory FLOP / Polkadot `sr25519` wallet.
#[derive(Clone)]
pub struct FlopWallet {
    pub label: String,
    pub ss58: String,
    pub public_key: [u8; 32],
    mini_secret: [u8; 32],
    pub mnemonic: Option<String>,
    pub derivation_path: Option<String>,
}

impl std::fmt::Debug for FlopWallet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FlopWallet")
            .field("label", &self.label)
            .field("ss58", &self.ss58)
            .field("has_mnemonic", &self.mnemonic.is_some())
            .field("derivation_path", &self.derivation_path)
            .finish()
    }
}

fn chain_code_from_junction(junction: &str) -> ChainCode {
    let encoded = junction.encode();
    let mut cc = [0u8; 32];
    if encoded.len() <= 32 {
        cc[..encoded.len()].copy_from_slice(&encoded);
    } else {
        let h = Blake2b::<U32>::digest(&encoded);
        cc.copy_from_slice(&h);
    }
    ChainCode(cc)
}

fn derive_mini_from_mnemonic(mnemonic: &Mnemonic) -> Result<[u8; 32], String> {
    // Substrate BIP39 derivation uses entropy bytes (NOT the 64-byte BIP39 English seed!).
    let entropy = mnemonic.to_entropy();
    let mut seed = [0u8; 64];
    pbkdf2_hmac::<Sha512>(&entropy, b"mnemonic", 2048, &mut seed);
    let mut mini = [0u8; 32];
    mini.copy_from_slice(&seed[..32]);
    Ok(mini)
}

fn pubkey_from_mini(mini_secret: &[u8; 32]) -> Result<[u8; 32], String> {
    let mini = MiniSecretKey::from_bytes(mini_secret)
        .map_err(|e| format!("invalid mini secret key: {e:?}"))?;
    let kp = mini.expand(ExpansionMode::Ed25519).to_keypair();
    Ok(kp.public.to_bytes())
}

impl FlopWallet {
    /// Generate a fresh 12- or 24-word BIP39 `sr25519` wallet.
    pub fn generate(word_count: usize, label: &str) -> Result<Self, String> {
        let entropy_len = match word_count {
            12 => 16,
            24 => 32,
            _ => return Err(format!("word_count must be 12 or 24, got {word_count}")),
        };
        let mut entropy = vec![0u8; entropy_len];
        OsRng.fill_bytes(&mut entropy);
        let mnemonic = Mnemonic::from_entropy_in(Language::English, &entropy)
            .map_err(|e| format!("bip39 entropy error: {e}"))?;
        let phrase = mnemonic.to_string();
        Self::from_suri(&phrase, label)
    }

    /// Derive a wallet from:
    /// - A `0x`-prefixed 32-byte hex seed (matches FLOP `MINER_SIGNER_FILE`).
    /// - A BIP39 mnemonic with optional `//hard` derivation junctions.
    /// - A Substrate dev URI like `//Alice` or `//Bob` (uses standard dev mnemonic).
    pub fn from_suri(input: &str, label: &str) -> Result<Self, String> {
        let trimmed = input.trim();
        if trimmed.is_empty() {
            return Err("empty mnemonic or seed".into());
        }

        // Direct 0x-prefixed 32-byte hex seed (FLOP MINER_SIGNER_FILE compatible).
        if trimmed.starts_with("0x") || trimmed.starts_with("0X") {
            let bytes = hex_decode(trimmed)?;
            if bytes.len() != 32 {
                return Err(format!("hex seed must be 32 bytes, got {}", bytes.len()));
            }
            let mut mini_secret = [0u8; 32];
            mini_secret.copy_from_slice(&bytes);
            let public_key = pubkey_from_mini(&mini_secret)?;
            let ss58 = encode_ss58(&public_key, FLOP_SS58_PREFIX);
            return Ok(Self {
                label: label.to_string(),
                ss58,
                public_key,
                mini_secret,
                mnemonic: None,
                derivation_path: None,
            });
        }

        // Split base phrase and optional //hard derivation junctions.
        let (base, path_opt) = if let Some(idx) = trimmed.find("//") {
            (&trimmed[..idx], Some(&trimmed[idx..]))
        } else {
            (trimmed, None)
        };

        let phrase = if base.trim().is_empty() && path_opt.is_some() {
            SUBSTRATE_DEV_MNEMONIC
        } else {
            base.trim()
        };

        let mnemonic = Mnemonic::parse_in(Language::English, phrase)
            .map_err(|e| format!("invalid BIP39 mnemonic: {e}"))?;
        let mut mini_bytes = derive_mini_from_mnemonic(&mnemonic)?;

        if let Some(path) = path_opt {
            let mut mini = MiniSecretKey::from_bytes(&mini_bytes)
                .map_err(|e| format!("invalid mini secret: {e:?}"))?;
            for junction in path.split("//").filter(|s| !s.is_empty()) {
                let cc = chain_code_from_junction(junction);
                mini = mini
                    .expand(ExpansionMode::Ed25519)
                    .hard_derive_mini_secret_key(Some(cc), b"")
                    .0;
            }
            mini_bytes = mini.to_bytes();
        }

        let public_key = pubkey_from_mini(&mini_bytes)?;
        let ss58 = encode_ss58(&public_key, FLOP_SS58_PREFIX);
        Ok(Self {
            label: label.to_string(),
            ss58,
            public_key,
            mini_secret: mini_bytes,
            mnemonic: Some(phrase.to_string()),
            derivation_path: path_opt.map(String::from),
        })
    }

    /// Return `0x<64-hex>` mini-secret seed (compatible with FLOP `MINER_SIGNER_FILE`).
    pub fn seed_hex(&self) -> String {
        format!("0x{}", hex_encode(&self.mini_secret))
    }

    /// Sign a Substrate V4 extrinsic payload with `sr25519` using context `b"substrate"`.
    /// Payloads longer than 256 bytes are pre-hashed with Blake2b-256 per Substrate spec.
    pub fn sign_substrate(&self, payload: &[u8]) -> [u8; 64] {
        let hashed = if payload.len() > 256 {
            Some(Blake2b::<U32>::digest(payload))
        } else {
            None
        };
        let msg: &[u8] = match &hashed {
            Some(h) => h.as_slice(),
            None => payload,
        };
        let mini = MiniSecretKey::from_bytes(&self.mini_secret).expect("valid mini_secret");
        let kp = mini.expand(ExpansionMode::Ed25519).to_keypair();
        let sig = kp.sign(signing_context(b"substrate").bytes(msg));
        sig.to_bytes()
    }

    /// Verify a Substrate `sr25519` signature (handles >256B Blake2b-256 pre-hashing).
    pub fn verify_substrate(pubkey: &[u8; 32], payload: &[u8], sig_bytes: &[u8; 64]) -> bool {
        let Ok(pk) = PublicKey::from_bytes(pubkey) else {
            return false;
        };
        let Ok(sig) = Signature::from_bytes(sig_bytes) else {
            return false;
        };
        let hashed = if payload.len() > 256 {
            Some(Blake2b::<U32>::digest(payload))
        } else {
            None
        };
        let msg: &[u8] = match &hashed {
            Some(h) => h.as_slice(),
            None => payload,
        };
        pk.verify(signing_context(b"substrate").bytes(msg), &sig).is_ok()
    }

    /// Save wallet JSON to `path` with `0600` permissions on Unix.
    pub fn save(&self, path: &Path) -> Result<(), String> {
        let wf = WalletFile {
            label: self.label.clone(),
            ss58: self.ss58.clone(),
            public_key_hex: format!("0x{}", hex_encode(&self.public_key)),
            seed_hex: self.seed_hex(),
            mnemonic: self.mnemonic.clone(),
            derivation_path: self.derivation_path.clone(),
        };
        let json = serde_json::to_vec_pretty(&wf)
            .map_err(|e| format!("serialize wallet: {e}"))?;
        write_secret_file(path, &json)
    }

    /// Load wallet JSON from `path` and cross-check derived public key & SS58 address.
    pub fn load(path: &Path) -> Result<Self, String> {
        let raw = fs::read_to_string(path)
            .map_err(|e| format!("read wallet {}: {e}", path.display()))?;
        let wf: WalletFile = serde_json::from_str(&raw)
            .map_err(|e| format!("parse wallet {}: {e}", path.display()))?;
        let seed_bytes = hex_decode(&wf.seed_hex)?;
        if seed_bytes.len() != 32 {
            return Err(format!("wallet seed_hex must be 32 bytes, got {}", seed_bytes.len()));
        }
        let mut mini_secret = [0u8; 32];
        mini_secret.copy_from_slice(&seed_bytes);
        let public_key = pubkey_from_mini(&mini_secret)?;
        let ss58 = encode_ss58(&public_key, FLOP_SS58_PREFIX);
        if !wf.ss58.is_empty() && wf.ss58 != ss58 {
            return Err(format!(
                "wallet file ss58 mismatch: file has {}, seed derives {ss58}",
                wf.ss58
            ));
        }
        Ok(Self {
            label: wf.label,
            ss58,
            public_key,
            mini_secret,
            mnemonic: wf.mnemonic,
            derivation_path: wf.derivation_path,
        })
    }

    /// Export `0x<64-hex>\n` signer seed file (`0600`) for `miner-worker`'s `MINER_SIGNER_FILE`.
    pub fn write_signer_seed_file(&self, path: &Path) -> Result<(), String> {
        let line = format!("{}\n", self.seed_hex());
        write_secret_file(path, line.as_bytes())
    }
}

/// Parse a decimal FLOP string (up to 18 fractional digits) into exact `u128` planck.
pub fn parse_flop_to_planck(s: &str) -> Result<u128, String> {
    let clean = s.trim().replace('_', "");
    if clean.is_empty() {
        return Err("empty FLOP amount".into());
    }
    if clean.starts_with('-') {
        return Err("FLOP amount cannot be negative".into());
    }
    let clean = clean.strip_prefix('+').unwrap_or(&clean);
    let (int_s, frac_s) = match clean.split_once('.') {
        Some((i, f)) => {
            if f.contains('.') {
                return Err(format!("invalid FLOP amount `{s}`"));
            }
            (i, f)
        }
        None => (clean, ""),
    };
    if int_s.is_empty() && frac_s.is_empty() {
        return Err(format!("invalid FLOP amount `{s}`"));
    }
    if !int_s.bytes().all(|b| b.is_ascii_digit()) || !frac_s.bytes().all(|b| b.is_ascii_digit()) {
        return Err(format!("invalid FLOP amount `{s}`"));
    }
    if frac_s.len() > FLOP_DECIMALS as usize {
        return Err(format!("FLOP supports at most {FLOP_DECIMALS} decimal places"));
    }
    let int_part: u128 = if int_s.is_empty() {
        0
    } else {
        int_s.parse::<u128>().map_err(|_| format!("amount overflow: `{s}`"))?
    };
    let mut padded_frac = String::with_capacity(FLOP_DECIMALS as usize);
    padded_frac.push_str(frac_s);
    while padded_frac.len() < FLOP_DECIMALS as usize {
        padded_frac.push('0');
    }
    let frac_part: u128 = padded_frac
        .parse::<u128>()
        .map_err(|_| format!("fractional overflow: `{s}`"))?;
    int_part
        .checked_mul(FLOP_PLANCK_PER_TOKEN)
        .and_then(|v| v.checked_add(frac_part))
        .ok_or_else(|| format!("FLOP amount overflow: `{s}`"))
}

/// Format planck (`10^18` per FLOP) into a human-readable decimal string with up to
/// `max_frac_digits` fractional digits (trailing zeros trimmed, keeping at least 4 if requested
/// by callers? Here trims trailing zeros down to clean display, keeping `"0"` when zero).
pub fn format_planck_to_flop(planck: u128, max_frac_digits: usize) -> String {
    let whole = planck / FLOP_PLANCK_PER_TOKEN;
    let rem = planck % FLOP_PLANCK_PER_TOKEN;
    let digits = max_frac_digits.min(FLOP_DECIMALS as usize);
    if digits == 0 || rem == 0 {
        return whole.to_string();
    }
    let full_frac = format!("{rem:018}");
    let sliced = &full_frac[..digits];
    let trimmed = sliced.trim_end_matches('0');
    if trimmed.is_empty() {
        whole.to_string()
    } else {
        format!("{whole}.{trimmed}")
    }
}

/// Generate a QR code boolean pixel matrix `(width, dark_pixels)` for native GUI rendering.
pub fn qr_matrix(data: &str) -> Result<(usize, Vec<bool>), String> {
    let code = QrCode::new(data.as_bytes()).map_err(|e| format!("QR encode error: {e}"))?;
    let width = code.width();
    let pixels = code
        .to_colors()
        .into_iter()
        .map(|c| matches!(c, Color::Dark))
        .collect();
    Ok((width, pixels))
}

/// Generate a compact Unicode half-block QR code string for headless terminals.
pub fn qr_ascii(data: &str) -> Result<String, String> {
    let (w, px) = qr_matrix(data)?;
    let quiet = 1isize;
    let total = w as isize + quiet * 2;
    let is_dark = |x: isize, y: isize| -> bool {
        let rx = x - quiet;
        let ry = y - quiet;
        if rx < 0 || ry < 0 || rx >= w as isize || ry >= w as isize {
            false
        } else {
            px[ry as usize * w + rx as usize]
        }
    };
    let mut out = String::new();
    let mut y = 0isize;
    while y < total {
        for x in 0..total {
            let top = is_dark(x, y);
            let bot = y + 1 < total && is_dark(x, y + 1);
            let ch = match (top, bot) {
                (true, true) => '█',
                (true, false) => '▀',
                (false, true) => '▄',
                (false, false) => ' ',
            };
            out.push(ch);
        }
        out.push('\n');
        y += 2;
    }
    Ok(out)
}
