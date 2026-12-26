//! Pure-Rust FLOP / Substrate HTTPS JSON-RPC client (zero `tokio`, zero OpenSSL).
//!
//! Queries live on-chain balances (`System::Account`), runtime versions, and dynamically
//! resolves `Balances::transfer_*` call indices from `state_getMetadata` before signing
//! and submitting V4 extrinsics over plain HTTPS POST.

use std::time::Duration;

use blake2::digest::consts::U16;
use blake2::{Blake2b, Digest};
use parity_scale_codec::{Compact, Decode, Encode};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use subxt_metadata::Metadata;
use twox_hash::XxHash64;

use crate::modelpack::hex_encode;
use crate::wallet::{decode_ss58, format_planck_to_flop, hex_decode, FlopWallet};

pub const TESTNET_HTTP_RPC: &str = "https://testnet.flop.network";
pub const DEVNET_HTTP_RPC: &str = "https://rpc.devnet.flop.network";
pub const TESTNET_WS_RPC: &str = "wss://testnet.flop.network";
pub const DEVNET_WS_RPC: &str = "wss://rpc.devnet.flop.network";
pub const TESTNET_EXPLORER_URL: &str = "https://flops.rotko.net";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FlopNetwork {
    Testnet,
    Devnet,
}

impl FlopNetwork {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "testnet" => Ok(Self::Testnet),
            "devnet" => Ok(Self::Devnet),
            other => Err(format!("unknown network `{other}` (expected testnet or devnet)")),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Testnet => "testnet",
            Self::Devnet => "devnet",
        }
    }

    pub fn http_rpc(&self) -> &'static str {
        match self {
            Self::Testnet => TESTNET_HTTP_RPC,
            Self::Devnet => DEVNET_HTTP_RPC,
        }
    }

    pub fn ws_rpc(&self) -> &'static str {
        match self {
            Self::Testnet => TESTNET_WS_RPC,
            Self::Devnet => DEVNET_WS_RPC,
        }
    }

    pub fn explorer_account_url(&self, ss58: &str) -> Option<String> {
        match self {
            Self::Testnet => Some(format!("{TESTNET_EXPLORER_URL}/account/{ss58}")),
            Self::Devnet => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransferMode {
    KeepAlive,
    AllowDeath,
    All,
}

impl TransferMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "keep-alive" | "keep_alive" | "keepalive" => Ok(Self::KeepAlive),
            "allow-death" | "allow_death" | "allowdeath" => Ok(Self::AllowDeath),
            "all" | "transfer-all" | "transfer_all" => Ok(Self::All),
            other => Err(format!(
                "unknown transfer mode `{other}` (expected keep-alive, allow-death, or all)"
            )),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::KeepAlive => "keep-alive",
            Self::AllowDeath => "allow-death",
            Self::All => "all",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChainInfo {
    pub chain: String,
    pub spec_version: u32,
    pub tx_version: u32,
    pub rpc_url: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AccountBalance {
    pub ss58: String,
    pub nonce: u32,
    pub consumers: u32,
    pub providers: u32,
    pub sufficients: u32,
    pub free_planck: u128,
    pub reserved_planck: u128,
    pub frozen_planck: u128,
    pub flags: u128,
}

impl AccountBalance {
    pub fn free_flop(&self) -> String {
        format_planck_to_flop(self.free_planck, 4)
    }

    pub fn reserved_flop(&self) -> String {
        format_planck_to_flop(self.reserved_planck, 4)
    }

    pub fn frozen_flop(&self) -> String {
        format_planck_to_flop(self.frozen_planck, 4)
    }

    pub fn transferable_planck(&self) -> u128 {
        self.free_planck.saturating_sub(self.frozen_planck)
    }

    pub fn transferable_flop(&self) -> String {
        format_planck_to_flop(self.transferable_planck(), 4)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BalancesCallMeta {
    pub pallet_index: u8,
    pub transfer_keep_alive_index: u8,
    pub transfer_allow_death_index: u8,
    pub transfer_all_index: u8,
    pub has_metadata_hash: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TransferReceipt {
    pub tx_hash: String,
    pub from_ss58: String,
    pub to_ss58: String,
    pub amount_planck: u128,
    pub mode: String,
    pub nonce: u32,
    pub rpc_url: String,
}

fn make_rpc_agent() -> ureq::Agent {
    let cfg = ureq::config::Config::builder()
        .timeout_global(Some(Duration::from_secs(20)))
        .http_status_as_error(false)
        .build();
    ureq::Agent::new_with_config(cfg)
}

/// Issue a JSON-RPC 2.0 POST over HTTPS and return `result`.
pub fn rpc_call(rpc_url: &str, method: &str, params: Value) -> Result<Value, String> {
    let agent = make_rpc_agent();
    let payload = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": method,
        "params": params,
    });
    let body_str = serde_json::to_string(&payload).map_err(|e| format!("encode rpc: {e}"))?;
    let mut resp = agent
        .post(rpc_url)
        .header("Content-Type", "application/json")
        .header("User-Agent", "modgrad-flop-miner")
        .send(body_str.as_bytes())
        .map_err(|e| format!("RPC {method} @ {rpc_url}: {e}"))?;
    let status = resp.status().as_u16();
    let text = resp
        .body_mut()
        .read_to_string()
        .map_err(|e| format!("read RPC {method}: {e}"))?;
    if !(200..300).contains(&status) {
        return Err(format!("RPC {method} HTTP {status}: {text}"));
    }
    let val: Value = serde_json::from_str(&text)
        .map_err(|e| format!("parse RPC {method}: {e}"))?;
    if let Some(err) = val.get("error").filter(|v| !v.is_null()) {
        let msg = err["message"].as_str().unwrap_or("unknown RPC error");
        let data = err
            .get("data")
            .filter(|v| !v.is_null())
            .map(|d| format!(" ({d})"))
            .unwrap_or_default();
        return Err(format!("RPC {method} failed: {msg}{data}"));
    }
    Ok(val.get("result").cloned().unwrap_or(Value::Null))
}

/// Substrate `twox_128`: `XxHash64(seed=0) || XxHash64(seed=1)` little-endian.
pub fn twox_128(data: &[u8]) -> [u8; 16] {
    let h0 = XxHash64::oneshot(0, data).to_le_bytes();
    let h1 = XxHash64::oneshot(1, data).to_le_bytes();
    let mut out = [0u8; 16];
    out[..8].copy_from_slice(&h0);
    out[8..].copy_from_slice(&h1);
    out
}

/// Substrate `blake2_128`: true 16-byte-output `Blake2b<U16>`.
pub fn blake2_128(data: &[u8]) -> [u8; 16] {
    let d = Blake2b::<U16>::digest(data);
    let mut out = [0u8; 16];
    out.copy_from_slice(&d);
    out
}

/// Storage key for `System::Account(AccountId32)`:
/// `twox128("System") || twox128("Account") || blake2_128_concat(pubkey)`.
pub fn system_account_storage_key(pubkey: &[u8; 32]) -> String {
    let mut key = Vec::with_capacity(80);
    key.extend_from_slice(&twox_128(b"System"));
    key.extend_from_slice(&twox_128(b"Account"));
    key.extend_from_slice(&blake2_128(pubkey));
    key.extend_from_slice(pubkey);
    format!("0x{}", hex_encode(&key))
}

/// Decode an 80-byte SCALE `frame_system::AccountInfo<u32, pallet_balances::AccountData<u128>>`.
pub fn decode_account_info(bytes: &[u8], ss58: &str) -> Result<AccountBalance, String> {
    if bytes.len() < 80 {
        return Err(format!("AccountInfo too short: expected >=80 bytes, got {}", bytes.len()));
    }
    let u32_at = |off: usize| -> u32 {
        u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap())
    };
    let u128_at = |off: usize| -> u128 {
        u128::from_le_bytes(bytes[off..off + 16].try_into().unwrap())
    };
    Ok(AccountBalance {
        ss58: ss58.to_string(),
        nonce: u32_at(0),
        consumers: u32_at(4),
        providers: u32_at(8),
        sufficients: u32_at(12),
        free_planck: u128_at(16),
        reserved_planck: u128_at(32),
        frozen_planck: u128_at(48),
        flags: u128_at(64),
    })
}

/// Query chain name and runtime versions.
pub fn fetch_chain_info(rpc_url: &str) -> Result<ChainInfo, String> {
    let chain = rpc_call(rpc_url, "system_chain", json!([]))?
        .as_str()
        .unwrap_or("FLOP")
        .to_string();
    let rv = rpc_call(rpc_url, "state_getRuntimeVersion", json!([]))?;
    let spec_version = rv["specVersion"]
        .as_u64()
        .ok_or_else(|| "missing specVersion in state_getRuntimeVersion".to_string())?
        as u32;
    let tx_version = rv["transactionVersion"]
        .as_u64()
        .ok_or_else(|| "missing transactionVersion in state_getRuntimeVersion".to_string())?
        as u32;
    Ok(ChainInfo {
        chain,
        spec_version,
        tx_version,
        rpc_url: rpc_url.to_string(),
    })
}

/// Fetch live on-chain balance and pending nonce for an SS58 or `0x` hex address.
pub fn fetch_account_balance(rpc_url: &str, ss58: &str) -> Result<AccountBalance, String> {
    let pubkey = decode_ss58(ss58)?;
    let key = system_account_storage_key(&pubkey);
    let storage_val = rpc_call(rpc_url, "state_getStorage", json!([key]))?;
    let mut bal = match storage_val.as_str() {
        Some(hex_blob) => {
            let bytes = hex_decode(hex_blob)?;
            decode_account_info(&bytes, ss58)?
        }
        None => AccountBalance {
            ss58: ss58.to_string(),
            ..Default::default()
        },
    };
    if let Ok(next_idx) = rpc_call(rpc_url, "system_accountNextIndex", json!([ss58])) {
        if let Some(n) = next_idx.as_u64() {
            bal.nonce = n as u32;
        }
    }
    Ok(bal)
}

/// Decode SCALE runtime metadata and dynamically look up `Balances` pallet/call indices
/// plus whether `CheckMetadataHash` is in the signed extensions.
pub fn resolve_balances_metadata(metadata_bytes: &[u8]) -> Result<BalancesCallMeta, String> {
    let meta = Metadata::decode(&mut &metadata_bytes[..])
        .map_err(|e| format!("decode runtime metadata: {e}"))?;
    let pallet = meta
        .pallet_by_name("Balances")
        .ok_or_else(|| "pallet `Balances` not found in runtime metadata".to_string())?;
    let pallet_index = pallet.call_index();

    let call_idx = |name: &str| -> Result<u8, String> {
        pallet
            .call_variant_by_name(name)
            .map(|v| v.index)
            .ok_or_else(|| format!("call `Balances::{name}` not found in runtime metadata"))
    };

    let has_metadata_hash = meta
        .extrinsic()
        .transaction_extensions_by_version(4)
        .map(|mut exts| exts.any(|ext| ext.identifier() == "CheckMetadataHash"))
        .unwrap_or(false);

    Ok(BalancesCallMeta {
        pallet_index,
        transfer_keep_alive_index: call_idx("transfer_keep_alive")?,
        transfer_allow_death_index: call_idx("transfer_allow_death")?,
        transfer_all_index: call_idx("transfer_all")?,
        has_metadata_hash,
    })
}

/// Build and sign a Substrate V4 extrinsic for `Balances::transfer_*`.
/// Returns the length-prefixed wire bytes ready for `author_submitExtrinsic`.
pub fn build_signed_transfer_extrinsic(
    wallet: &FlopWallet,
    meta: &BalancesCallMeta,
    dest_pubkey: &[u8; 32],
    amount_planck: u128,
    mode: TransferMode,
    nonce: u32,
    tip_planck: u128,
    spec_version: u32,
    tx_version: u32,
    genesis_hash: &[u8; 32],
) -> Result<Vec<u8>, String> {
    // 1. Encode call
    let mut call = Vec::with_capacity(64);
    call.push(meta.pallet_index);
    match mode {
        TransferMode::KeepAlive => {
            call.push(meta.transfer_keep_alive_index);
            call.push(0x00); // MultiAddress::Id
            call.extend_from_slice(dest_pubkey);
            Compact(amount_planck).encode_to(&mut call);
        }
        TransferMode::AllowDeath => {
            call.push(meta.transfer_allow_death_index);
            call.push(0x00); // MultiAddress::Id
            call.extend_from_slice(dest_pubkey);
            Compact(amount_planck).encode_to(&mut call);
        }
        TransferMode::All => {
            call.push(meta.transfer_all_index);
            call.push(0x00); // MultiAddress::Id
            call.extend_from_slice(dest_pubkey);
            call.push(0x00); // keep_alive = false
        }
    }

    // 2. Encode transaction extension `extra`
    let mut extra = Vec::with_capacity(32);
    extra.push(0x00); // Era::Immortal
    Compact(nonce).encode_to(&mut extra);
    Compact(tip_planck).encode_to(&mut extra);
    if meta.has_metadata_hash {
        extra.push(0x00); // CheckMetadataHash::Disabled
    }

    // 3. Encode `additional_signed`
    let mut additional = Vec::with_capacity(80);
    additional.extend_from_slice(&spec_version.to_le_bytes());
    additional.extend_from_slice(&tx_version.to_le_bytes());
    additional.extend_from_slice(genesis_hash); // CheckGenesis
    additional.extend_from_slice(genesis_hash); // CheckMortality (immortal checkpoint = genesis)
    if meta.has_metadata_hash {
        additional.push(0x00); // CheckMetadataHash metadata_hash = None
    }

    // 4. Sign `call || extra || additional_signed`
    let mut payload = Vec::with_capacity(call.len() + extra.len() + additional.len());
    payload.extend_from_slice(&call);
    payload.extend_from_slice(&extra);
    payload.extend_from_slice(&additional);
    let sig = wallet.sign_substrate(&payload);

    // 5. Wrap V4 signed extrinsic: Compact(len) || 0x84 || MultiAddress::Id || MultiSignature::Sr25519 || extra || call
    let mut inner = Vec::with_capacity(1 + 33 + 65 + extra.len() + call.len());
    inner.push(0x84); // signed bit (0x80) | version 4
    inner.push(0x00); // MultiAddress::Id
    inner.extend_from_slice(&wallet.public_key);
    inner.push(0x01); // MultiSignature::Sr25519
    inner.extend_from_slice(&sig);
    inner.extend_from_slice(&extra);
    inner.extend_from_slice(&call);

    let mut wire = Vec::with_capacity(inner.len() + 4);
    Compact(inner.len() as u32).encode_to(&mut wire);
    wire.extend_from_slice(&inner);
    Ok(wire)
}

/// Sign and submit a real FLOP `Balances::transfer_*` extrinsic over HTTPS JSON-RPC.
pub fn send_flop(
    rpc_url: &str,
    wallet: &FlopWallet,
    dest_ss58: &str,
    amount_planck: u128,
    mode: TransferMode,
) -> Result<TransferReceipt, String> {
    let dest_pubkey = decode_ss58(dest_ss58)?;
    if !matches!(mode, TransferMode::All) && amount_planck == 0 {
        return Err("transfer amount must be greater than zero".into());
    }

    let genesis_val = rpc_call(rpc_url, "chain_getBlockHash", json!([0]))?;
    let genesis_hex = genesis_val
        .as_str()
        .ok_or_else(|| "missing genesis block hash".to_string())?;
    let genesis_vec = hex_decode(genesis_hex)?;
    if genesis_vec.len() != 32 {
        return Err(format!("unexpected genesis hash len {}", genesis_vec.len()));
    }
    let mut genesis_hash = [0u8; 32];
    genesis_hash.copy_from_slice(&genesis_vec);

    let rv = rpc_call(rpc_url, "state_getRuntimeVersion", json!([]))?;
    let spec_version = rv["specVersion"]
        .as_u64()
        .ok_or_else(|| "missing specVersion".to_string())? as u32;
    let tx_version = rv["transactionVersion"]
        .as_u64()
        .ok_or_else(|| "missing transactionVersion".to_string())? as u32;

    let nonce_val = rpc_call(rpc_url, "system_accountNextIndex", json!([wallet.ss58]))?;
    let nonce = nonce_val
        .as_u64()
        .ok_or_else(|| "missing accountNextIndex".to_string())? as u32;

    let meta_val = rpc_call(rpc_url, "state_getMetadata", json!([]))?;
    let meta_hex = meta_val
        .as_str()
        .ok_or_else(|| "missing state_getMetadata hex".to_string())?;
    let meta_bytes = hex_decode(meta_hex)?;
    let call_meta = resolve_balances_metadata(&meta_bytes)?;

    let wire = build_signed_transfer_extrinsic(
        wallet,
        &call_meta,
        &dest_pubkey,
        amount_planck,
        mode,
        nonce,
        0,
        spec_version,
        tx_version,
        &genesis_hash,
    )?;

    let wire_hex = format!("0x{}", hex_encode(&wire));
    let submit = rpc_call(rpc_url, "author_submitExtrinsic", json!([wire_hex]))?;
    let tx_hash = submit
        .as_str()
        .ok_or_else(|| "missing tx hash from author_submitExtrinsic".to_string())?
        .to_string();

    Ok(TransferReceipt {
        tx_hash,
        from_ss58: wallet.ss58.clone(),
        to_ss58: dest_ss58.to_string(),
        amount_planck,
        mode: mode.as_str().to_string(),
        nonce,
        rpc_url: rpc_url.to_string(),
    })
}
