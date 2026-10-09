//! Unified weight persistence — wincode binary, JSON fallback.
//!
//! All weight types should use these functions instead of ad-hoc
//! serde_json calls. Binary (wincode) is 10× faster and 3× smaller
//! than JSON, and writes directly into the final heap allocation
//! on deserialize — no intermediate staging buffer.
//!
//! File format detection: `.bin` → binary, `.json` → JSON.
//! Unknown extension → binary (the default for new code).
//!
//! **Binary versions** (byte 4 after the `ISIS` magic):
//!
//! | version | payload | fields | written by |
//! |---|---|---|---|
//! | 1 | wincode (bincode-1 wire format) | **positional** | old builds (read-only now) |
//! | 2 | CBOR via serde | **by name** | `save` / `save_to_bytes` |
//!
//! v1 is positional: adding a field to any persisted struct shifts every
//! byte after it, so old v1 files can only be read if the new field is
//! `#[wincode(skip = ...)]` (it then takes its legacy default). v2 is
//! self-describing, so `#[serde(default = ...)]` handles a missing field
//! by name and new fields round-trip. New writes are always v2.
//!
//! **Wire-compat note**: wincode produces identical bytes to
//! bincode 1.x's default encoding, so any `.bin` files that
//! existed under the earlier bincode implementation still load
//! correctly via this wincode path.
//!
//! Every persisted type needs both `#[derive(Serialize, Deserialize)]`
//! (for JSON + foreign-type interop) and `#[derive(SchemaRead,
//! SchemaWrite)]` (for wincode). The derives stack.

use serde::{Serialize, de::DeserializeOwned};
use std::io;
use std::path::Path;
use wincode::config::Configuration;
use wincode::len::UseIntLen;

/// Magic header for isis binary files. Prevents deserializing
/// random data or files from other programs as brain weights.
const MAGIC: &[u8; 4] = b"ISIS";
/// Positional wincode payload (legacy; still readable, no longer written).
const VERSION_POSITIONAL: u8 = 1;
/// Self-describing CBOR payload: fields by name, serde defaults apply.
const VERSION_NAMED: u8 = 2;
/// Highest version this build reads.
const VERSION: u8 = VERSION_NAMED;

/// Wincode config used for all modgrad persistence. Raises the
/// preallocation-size ceiling from wincode's default 4 MiB (intended
/// as an anti-DoS bound for deserializing untrusted input) to 16 GiB
/// — plenty for a 1B-param f32 model + optimizer state, and aligned
/// with the 32 GiB cap applied at the checkpoint-bundle layer. The
/// zero-copy + LEN-encoding bits stay at their bincode-compatible
/// defaults so existing .bin files still round-trip.
// The preallocation ceiling is a const-generic `usize`. On wasm32 `usize`
// is 32-bit, so `16 * 1024^3` overflows at compile time — cap it at the
// 32-bit max instead. Native (64-bit usize) keeps the full 16 GiB ceiling
// byte-for-byte; wincode's wire format does not depend on this value, so
// existing .bin files round-trip identically on both targets.
#[cfg(not(target_arch = "wasm32"))]
pub type ModgradConfig = Configuration<
    true,
    { 16 * 1024 * 1024 * 1024 }, // 16 GiB
    UseIntLen<u64, 0>,
>;
#[cfg(target_arch = "wasm32")]
pub type ModgradConfig = Configuration<
    true,
    { usize::MAX }, // 4 GiB-1 on wasm32 (32-bit usize); ceiling only
    UseIntLen<u64, 0>,
>;

/// Instance used in the hot path. Created as a const so monomorphised
/// copies fold at compile time rather than per call.
const MODGRAD_CONFIG: ModgradConfig = Configuration::new();

/// Save any type to a file.
/// Format selected by extension: `.json` → JSON, anything else → binary.
/// Binary files get a 5-byte header (magic + version) for integrity.
pub fn save<T>(value: &T, path: impl AsRef<Path>) -> io::Result<()>
where
    T: Serialize + wincode::SchemaWrite<ModgradConfig, Src = T>,
{
    let path = path.as_ref();
    if is_json(path) {
        let data = serde_json::to_string(value)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        std::fs::write(path, data)
    } else {
        std::fs::write(path, save_to_bytes(value)?)
    }
}

/// Write the v2 (named-field CBOR) binary payload with its ISIS header.
fn encode_named<T: Serialize>(value: &T) -> io::Result<Vec<u8>> {
    let mut data = Vec::with_capacity(1 << 16);
    data.extend_from_slice(MAGIC);
    data.push(VERSION_NAMED);
    ciborium::into_writer(value, &mut data)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData,
            format!("cbor serialize: {e}")))?;
    Ok(data)
}

/// Decode an ISIS binary blob (header included), dispatching on version.
fn decode_isis<T>(data: &[u8]) -> io::Result<T>
where
    T: DeserializeOwned + for<'de> wincode::SchemaRead<'de, ModgradConfig, Dst = T>,
{
    if data.len() < 5 || &data[..4] != MAGIC {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "missing ISIS magic header"));
    }
    match data[4] {
        VERSION_POSITIONAL => wincode::config::deserialize(&data[5..], MODGRAD_CONFIG)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData,
                format!("wincode (v1, positional) deserialize: {e:?}"))),
        VERSION_NAMED => ciborium::from_reader(&data[5..])
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData,
                format!("cbor (v2, named) deserialize: {e}"))),
        v => Err(io::Error::new(io::ErrorKind::InvalidData,
            format!("file version {} > supported {}", v, VERSION))),
    }
}

/// Serialize to in-memory bytes (binary, with the 5-byte ISIS header).
/// The filesystem-free twin of `save`, used by wasm / in-browser builds.
pub fn save_to_bytes<T>(value: &T) -> io::Result<Vec<u8>>
where
    T: Serialize + wincode::SchemaWrite<ModgradConfig, Src = T>,
{
    encode_named(value)
}

/// Deserialize from in-memory bytes (binary, ISIS magic header).
/// The filesystem-free twin of `load`, used by wasm / in-browser builds.
pub fn load_from_bytes<T>(data: &[u8]) -> io::Result<T>
where
    T: DeserializeOwned + for<'de> wincode::SchemaRead<'de, ModgradConfig, Dst = T>,
{
    decode_isis(data)
}

/// Load any type from a file.
/// Format selected by extension: `.json` → JSON, anything else → binary.
/// Binary files must have the ISIS magic header. Falls back to JSON for legacy.
pub fn load<T>(path: impl AsRef<Path>) -> io::Result<T>
where
    T: DeserializeOwned
        + for<'de> wincode::SchemaRead<'de, ModgradConfig, Dst = T>,
{
    let path = path.as_ref();
    let data = std::fs::read(path)?;

    if is_json(path) {
        serde_json::from_slice(&data)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
    } else if data.len() >= 5 && &data[..4] == MAGIC {
        decode_isis(&data)
    } else {
        // No magic header — try JSON fallback for legacy files
        serde_json::from_slice(&data)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData,
                format!("not an ISIS binary file and invalid JSON: {}", e)))
    }
}

/// File size estimate for a serialized value (bincode).
pub fn estimated_size<T: Serialize>(value: &T) -> usize {
    bincode::serialized_size(value).unwrap_or(0) as usize
}

fn is_json(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map_or(false, |e| e.eq_ignore_ascii_case("json"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::{Deserialize, Serialize};
    use wincode_derive::{SchemaRead, SchemaWrite};

    #[derive(Debug, PartialEq, Serialize, Deserialize, SchemaRead, SchemaWrite)]
    struct TestWeights {
        data: Vec<f32>,
        name: String,
    }

    /// Wire-compat guard: a file written via the new wincode-based
    /// `save` must be readable by a legacy bincode deserializer, and
    /// vice versa. If this test ever fails, someone changed the
    /// binary encoding in a way that breaks existing .bin files.
    #[derive(Debug, PartialEq, Serialize, Deserialize, SchemaRead, SchemaWrite)]
    struct WireCompatProbe {
        data: Vec<f32>,
        vocab: u32,
        d_model: u32,
    }

    #[test]
    fn wincode_bytes_match_bincode_bytes() {
        let w = WireCompatProbe {
            data: vec![1.0, 2.0, 3.0, 4.0, 5.0],
            vocab: 256,
            d_model: 128,
        };
        let bin_bytes = bincode::serialize(&w).unwrap();
        let win_bytes = wincode::serialize(&w).unwrap();
        assert_eq!(bin_bytes, win_bytes,
            "wincode must produce byte-identical output to bincode default \
             encoding — existing .bin files depend on it");
    }

    #[test]
    fn load_reads_bincode_written_files() {
        // Write a file via bincode directly (simulating what an older
        // checkpoint on disk looks like), then make sure our new
        // wincode-based `load` reads it cleanly.
        let w = WireCompatProbe {
            data: vec![0.1, 0.2, 0.3],
            vocab: 512,
            d_model: 64,
        };
        let path = format!("/tmp/isis_test_load_reads_bincode_{}.bin",
            std::process::id());
        let payload = bincode::serialize(&w).unwrap();
        let mut bytes = Vec::with_capacity(5 + payload.len());
        bytes.extend_from_slice(MAGIC);
        bytes.push(VERSION_POSITIONAL);
        bytes.extend_from_slice(&payload);
        std::fs::write(&path, bytes).unwrap();

        let loaded: WireCompatProbe = load(&path).unwrap();
        assert_eq!(w, loaded);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn bincode_roundtrip() {
        let w = TestWeights { data: vec![1.0, 2.0, 3.0], name: "test".into() };
        let path = "/tmp/isis_test_bincode.bin";
        save(&w, path).unwrap();
        let loaded: TestWeights = load(path).unwrap();
        assert_eq!(w, loaded);
        let size = std::fs::metadata(path).unwrap().len();
        std::fs::remove_file(path).ok();
        // Bincode should be much smaller than JSON
        assert!(size < 100, "bincode should be compact, got {} bytes", size);
    }

    #[test]
    fn json_roundtrip() {
        let w = TestWeights { data: vec![1.0, 2.0], name: "json".into() };
        let path = "/tmp/isis_test_json.json";
        save(&w, path).unwrap();
        let loaded: TestWeights = load(path).unwrap();
        assert_eq!(w, loaded);
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn json_fallback_on_bin_extension() {
        // Save as JSON but with .bin extension — load should try bincode, fail, then JSON
        let w = TestWeights { data: vec![4.0], name: "fallback".into() };
        let path = "/tmp/isis_test_fallback.bin";
        // Write JSON manually with .bin extension
        let json = serde_json::to_string(&w).unwrap();
        std::fs::write(path, json).unwrap();
        // load should fall back to JSON
        let loaded: TestWeights = load(path).unwrap();
        assert_eq!(w, loaded);
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn size_comparison() {
        let big = TestWeights {
            data: (0..10000).map(|i| i as f32 * 0.001).collect(),
            name: "large".into(),
        };
        let json_size = serde_json::to_string(&big).unwrap().len();
        let bin_size = estimated_size(&big);
        eprintln!("  JSON: {} bytes, bincode: {} bytes, ratio: {:.1}×",
            json_size, bin_size, json_size as f64 / bin_size as f64);
        assert!(bin_size < json_size / 2, "bincode should be at least 2× smaller");
    }

    // ── Versioning: new fields vs old files ───────────────────────

    /// Shape of a type before a field was added.
    #[derive(Debug, PartialEq, Serialize, Deserialize, SchemaRead, SchemaWrite)]
    struct ProbeOld { data: Vec<f32>, d_model: u32 }

    #[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize, SchemaRead, SchemaWrite)]
    enum Mode { #[default] Legacy, New }

    /// Same type after adding `mode`. `serde(default)` covers v2 (by name),
    /// `wincode(skip)` covers v1 (positional: the field was never written).
    #[derive(Debug, PartialEq, Serialize, Deserialize, SchemaRead, SchemaWrite)]
    struct ProbeNew {
        data: Vec<f32>,
        d_model: u32,
        #[serde(default)]
        #[wincode(skip)]
        mode: Mode,
    }

    #[test]
    fn v1_positional_file_loads_new_field_as_legacy_default() {
        let old = ProbeOld { data: vec![1.5, -2.0], d_model: 64 };
        let mut bytes = MAGIC.to_vec();
        bytes.push(VERSION_POSITIONAL);
        bytes.extend_from_slice(&bincode::serialize(&old).unwrap());
        let new: ProbeNew = load_from_bytes(&bytes).unwrap();
        assert_eq!(new, ProbeNew { data: old.data.clone(), d_model: 64, mode: Mode::Legacy });
    }

    #[test]
    fn v2_named_file_missing_field_loads_legacy_and_new_field_roundtrips() {
        // Old-shape value written in the named format: field absent → default.
        let old = ProbeOld { data: vec![0.25], d_model: 8 };
        let new: ProbeNew = load_from_bytes(&save_to_bytes(&old).unwrap()).unwrap();
        assert_eq!(new.mode, Mode::Legacy);
        // A non-default value survives a round-trip (v1 would silently drop it).
        let n = ProbeNew { data: vec![3.0, f32::MIN_POSITIVE, -0.0], d_model: 9, mode: Mode::New };
        let bytes = save_to_bytes(&n).unwrap();
        assert_eq!(bytes[4], VERSION_NAMED);
        let back: ProbeNew = load_from_bytes(&bytes).unwrap();
        assert_eq!(back, n);
        for (a, b) in back.data.iter().zip(&n.data) { assert_eq!(a.to_bits(), b.to_bits()); }
    }

    #[test]
    fn future_version_is_rejected() {
        let mut bytes = save_to_bytes(&ProbeOld { data: vec![], d_model: 1 }).unwrap();
        bytes[4] = VERSION + 1;
        assert!(load_from_bytes::<ProbeOld>(&bytes).is_err());
    }
}
