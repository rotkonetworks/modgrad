//! Exact Rust port of FLOP `flop_model_artifact` (`content-v1` + `verity-v1`).
//!
//! Produces byte-for-byte identical commitments to `flop_model_artifact/pack.py`
//! and `dmverity.py`:
//! - Regular files only; symlinks are refused.
//! - Relative POSIX paths sorted ascending by UTF-8 bytes.
//! - `content_root`: `sha256(for e: u32_be(len(path)) || path || sha256(file))`.
//! - `verity_root`: dm-verity v1 SHA-256 hash tree over 4096-byte zero-padded
//!   block-aligned file bytes (empty salt).

use std::fs::{self, File};
use std::io::Read;
use std::path::Path;

use serde::Serialize;
use sha2::{Digest, Sha256};

pub const DEFAULT_BLOCK_SIZE: usize = 4096;
const READ_CHUNK: usize = 1 << 20;

#[derive(Debug, Clone, Serialize)]
pub struct FileEntry {
    pub path: String,
    pub size: u64,
    pub sha256: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct PackResult {
    pub files: Vec<FileEntry>,
    pub content_root: String,
    pub verity_root: String,
    pub image_size: u64,
    pub missing_members: Vec<&'static str>,
}

impl PackResult {
    /// Return `"content-v1"` or `"verity-v1"` if these files reproduce `claimed`.
    pub fn scheme_of(&self, claimed: &str) -> Option<&'static str> {
        let want = claimed.trim().trim_start_matches("0x").trim_start_matches("0X").to_ascii_lowercase();
        if want == self.content_root {
            Some("content-v1")
        } else if want == self.verity_root {
            Some("verity-v1")
        } else {
            None
        }
    }
}

pub fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0xf) as usize] as char);
    }
    s
}

pub fn hex_decode_32(s: &str, name: &str) -> Result<[u8; 32], String> {
    let raw = s.trim().trim_start_matches("0x").trim_start_matches("0X").to_ascii_lowercase();
    if raw.len() != 64 || !raw.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!("{name} must be 32-byte hex"));
    }
    let mut out = [0u8; 32];
    for i in 0..32 {
        out[i] = u8::from_str_radix(&raw[i * 2..i * 2 + 2], 16)
            .map_err(|_| format!("{name} invalid hex"))?;
    }
    Ok(out)
}

fn walk_dir(root: &Path, dir: &Path, out: &mut Vec<(String, std::path::PathBuf)>) -> Result<(), String> {
    let mut entries: Vec<_> = fs::read_dir(dir)
        .map_err(|e| format!("read_dir {}: {e}", dir.display()))?
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| format!("read_dir entry {}: {e}", dir.display()))?;
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        let path = entry.path();
        let meta = fs::symlink_metadata(&path)
            .map_err(|e| format!("stat {}: {e}", path.display()))?;
        let rel = path
            .strip_prefix(root)
            .map_err(|e| format!("strip_prefix: {e}"))?
            .components()
            .map(|c| c.as_os_str().to_string_lossy().into_owned())
            .collect::<Vec<_>>()
            .join("/");
        if meta.file_type().is_symlink() {
            return Err(format!("symlink not allowed in a model package: {rel}"));
        } else if meta.is_dir() {
            walk_dir(root, &path, out)?;
        } else if meta.is_file() {
            out.push((rel, path));
        }
    }
    Ok(())
}

fn sha256_file(path: &Path) -> Result<(u64, [u8; 32]), String> {
    let mut f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; READ_CHUNK];
    let mut total = 0u64;
    loop {
        let n = f.read(&mut buf).map_err(|e| format!("read {}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total += n as u64;
    }
    let digest: [u8; 32] = hasher.finalize().into();
    Ok((total, digest))
}

fn compute_verity_root(root: &Path, entries: &[FileEntry]) -> Result<(String, u64), String> {
    let mut level: Vec<[u8; 32]> = Vec::new();
    let mut image_size = 0u64;
    let mut read_buf = vec![0u8; READ_CHUNK];
    let mut block_buf = Vec::with_capacity(DEFAULT_BLOCK_SIZE * 2);

    for e in entries {
        let mut f = File::open(root.join(&e.path))
            .map_err(|err| format!("open {}: {err}", e.path))?;
        block_buf.clear();
        loop {
            let n = f
                .read(&mut read_buf)
                .map_err(|err| format!("read {}: {err}", e.path))?;
            if n == 0 {
                break;
            }
            block_buf.extend_from_slice(&read_buf[..n]);
            let mut offset = 0;
            while block_buf.len() - offset >= DEFAULT_BLOCK_SIZE {
                let d: [u8; 32] = Sha256::digest(&block_buf[offset..offset + DEFAULT_BLOCK_SIZE]).into();
                level.push(d);
                image_size += DEFAULT_BLOCK_SIZE as u64;
                offset += DEFAULT_BLOCK_SIZE;
            }
            if offset > 0 {
                block_buf.drain(..offset);
            }
        }
        if !block_buf.is_empty() {
            block_buf.resize(DEFAULT_BLOCK_SIZE, 0);
            let d: [u8; 32] = Sha256::digest(&block_buf).into();
            level.push(d);
            image_size += DEFAULT_BLOCK_SIZE as u64;
            block_buf.clear();
        }
    }

    if level.is_empty() {
        return Err("cannot compute a verity root over an empty data device".into());
    }

    let per_block = DEFAULT_BLOCK_SIZE / 32; // 128
    let mut hash_block = vec![0u8; DEFAULT_BLOCK_SIZE];
    loop {
        let mut next_level: Vec<[u8; 32]> = Vec::with_capacity((level.len() + per_block - 1) / per_block);
        for chunk in level.chunks(per_block) {
            hash_block.fill(0);
            for (i, d) in chunk.iter().enumerate() {
                hash_block[i * 32..(i + 1) * 32].copy_from_slice(d);
            }
            let h: [u8; 32] = Sha256::digest(&hash_block).into();
            next_level.push(h);
        }
        if next_level.len() == 1 {
            return Ok((hex_encode(&next_level[0]), image_size));
        }
        level = next_level;
    }
}

pub fn missing_members(entries: &[FileEntry]) -> Vec<&'static str> {
    let names: Vec<String> = entries
        .iter()
        .map(|e| {
            e.path
                .rsplit('/')
                .next()
                .unwrap_or(&e.path)
                .to_ascii_lowercase()
        })
        .collect();
    let has = |patterns: &[&str]| {
        names.iter().any(|n| {
            patterns.iter().any(|p| {
                if p.starts_with('.') { n.ends_with(p) } else { n == *p }
            })
        })
    };
    let mut missing = Vec::new();
    if !has(&[".safetensors", ".bin", ".gguf", ".pt"]) {
        missing.push("weights");
    }
    if !has(&["tokenizer.json", "tokenizer.model", "tokenizer_config.json", ".spm"]) {
        missing.push("tokenizer");
    }
    if !has(&["chat_template.json", "chat_template.jinja", "tokenizer_config.json"]) {
        missing.push("chat_template");
    }
    if !has(&["generation_config.json"]) {
        missing.push("generation_config");
    }
    missing
}

/// Measure a model checkpoint directory identically to FLOP's `modelpack`.
pub fn pack_dir(model_dir: &Path) -> Result<PackResult, String> {
    let root = fs::canonicalize(model_dir)
        .map_err(|e| format!("canonicalize {}: {e}", model_dir.display()))?;
    if !root.is_dir() {
        return Err(format!("not a directory: {}", root.display()));
    }
    let mut raw = Vec::new();
    walk_dir(&root, &root, &mut raw)?;
    if raw.is_empty() {
        return Err(format!("no files found under {}", root.display()));
    }
    raw.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));

    let mut entries = Vec::with_capacity(raw.len());
    let mut c_hasher = Sha256::new();
    for (rel, full) in raw {
        let (size, digest) = sha256_file(&full)?;
        let pb = rel.as_bytes();
        c_hasher.update((pb.len() as u32).to_be_bytes());
        c_hasher.update(pb);
        c_hasher.update(digest);
        entries.push(FileEntry { path: rel, size, sha256: hex_encode(&digest) });
    }
    let content_root = hex_encode(&c_hasher.finalize());
    let (verity_root, image_size) = compute_verity_root(&root, &entries)?;
    let missing = missing_members(&entries);

    Ok(PackResult {
        files: entries,
        content_root,
        verity_root,
        image_size,
        missing_members: missing,
    })
}
