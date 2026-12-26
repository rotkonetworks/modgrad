//! FLOP Network `releases.json` model registry, GPU auto-detector,
//! resumable Hugging Face snapshot downloader, and `miner-worker` config generator.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const DEFAULT_RELEASES_URL: &str = "https://flop.network/releases.json";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectedGpu {
    pub vendor: String,
    pub name: String,
    pub vram_mb: u64,
    pub arch: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FlopModelEntry {
    pub hash: String,
    pub name: String,
    pub repo: Option<String>,
    pub revision: Option<String>,
    pub arch: String,
    pub est_vram_gb: f32,
    pub phase: u8, // 1 = native dense Qwen2.5/Qwen3, 2 = MoE/FP8/DeepSeek planned
    pub decode_policy_hash: Option<String>,
    pub decode_policy_json: Option<String>,
    pub max_model_len: Option<u64>,
    pub tool_parser: Option<String>,
}

impl FlopModelEntry {
    pub fn fits_vram_mb(&self, vram_mb: u64) -> bool {
        (self.est_vram_gb * 1024.0) <= (vram_mb as f32 * 1.05)
    }

    pub fn slug(&self) -> String {
        self.name.to_ascii_lowercase()
    }

    pub fn dir_name(&self) -> String {
        self.name
            .rsplit('/')
            .next()
            .unwrap_or(&self.name)
            .to_ascii_lowercase()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FlopReleaseManifest {
    pub cli_latest: String,
    pub worker_latest: String,
    pub backend_latest: String,
    pub models: Vec<FlopModelEntry>,
}

fn classify_model(name: &str) -> (&'static str, f32, u8) {
    let l = name.to_ascii_lowercase();
    if l.contains("qwen2.5-0.5b") {
        ("Qwen2.5-Dense", 2.5, 1)
    } else if l.contains("qwen3-1.7b") {
        ("Qwen3-Dense", 4.5, 1)
    } else if l.contains("qwen3-4b") {
        ("Qwen3-Dense", 9.5, 1)
    } else if l.contains("qwen2.5-7b") || l.contains("qwen2.5-coder-7b") {
        ("Qwen2.5-Dense", 16.0, 1)
    } else if l.contains("qwen3-8b") {
        ("Qwen3-Dense", 18.0, 1)
    } else if l.contains("qwen2.5-14b") {
        ("Qwen2.5-Dense", 30.0, 1)
    } else if l.contains("qwen3-14b") {
        ("Qwen3-Dense", 30.0, 1)
    } else if l.contains("qwen3.8-27b") || l.contains("arete-27b") {
        ("Qwen3-Dense", 58.0, 1)
    } else if l.contains("qwen3-30b-a3b") || l.contains("qwen3-coder-30b-a3b") {
        ("Qwen3-MoE-FP8", 34.0, 2)
    } else if l.contains("qwen3-32b-fp8") {
        ("Qwen3-Dense-FP8", 36.0, 2)
    } else if l.contains("qwen4-35b-a3b-fp8") {
        ("Qwen4-MoE-FP8", 38.0, 2)
    } else if l.contains("deepseek-v4.1") {
        ("DeepSeek-V4.1", 160.0, 2)
    } else {
        ("Unknown", 24.0, 2)
    }
}

fn make_agent() -> ureq::Agent {
    let cfg = ureq::config::Config::builder()
        .timeout_global(Some(Duration::from_secs(30)))
        .http_status_as_error(false)
        .build();
    ureq::Agent::new_with_config(cfg)
}

/// Fetch and parse `https://flop.network/releases.json`.
pub fn fetch_releases(url: &str) -> Result<FlopReleaseManifest, String> {
    let agent = make_agent();
    let mut resp = agent
        .get(url)
        .header("User-Agent", "modgrad-flop-miner")
        .call()
        .map_err(|e| format!("GET {url}: {e}"))?;
    let status = resp.status().as_u16();
    if !(200..300).contains(&status) {
        return Err(format!("GET {url} returned HTTP {status}"));
    }
    let body = resp
        .body_mut()
        .read_to_string()
        .map_err(|e| format!("read {url}: {e}"))?;
    let val: Value = serde_json::from_str(&body).map_err(|e| format!("parse {url}: {e}"))?;

    let cli_latest = val["cli"]["latest"].as_str().unwrap_or("unknown").to_string();
    let worker_latest = val["miner-worker"]["latest"].as_str().unwrap_or("unknown").to_string();
    let backend_latest = val["miner-vllm-toploc"]["latest"].as_str().unwrap_or("unknown").to_string();

    let mut models = Vec::new();
    if let Some(map) = val["models"].as_object() {
        for (hash, entry) in map {
            let name = entry["name"].as_str().unwrap_or("unknown").to_string();
            let repo = entry["source"]["repo"].as_str().map(String::from);
            let revision = entry["source"]["revision"].as_str().map(String::from);
            let (arch, est_vram_gb, phase) = classify_model(&name);

            let (decode_policy_hash, decode_policy_json, max_model_len, tool_parser) =
                if let Some(dp_map) = entry["decode_policies"].as_object() {
                    if let Some((ph, pv)) = dp_map.iter().next() {
                        let json = serde_json::to_string(pv).ok();
                        let mml = pv["serving"]["max_model_len"].as_u64();
                        let tp = pv["serving"]["tool_parser"].as_str().map(String::from);
                        (Some(ph.clone()), json, mml, tp)
                    } else {
                        (None, None, None, None)
                    }
                } else {
                    (None, None, None, None)
                };

            models.push(FlopModelEntry {
                hash: hash.clone(),
                name,
                repo,
                revision,
                arch: arch.to_string(),
                est_vram_gb,
                phase,
                decode_policy_hash,
                decode_policy_json,
                max_model_len,
                tool_parser,
            });
        }
    }
    models.sort_by(|a, b| {
        a.phase
            .cmp(&b.phase)
            .then_with(|| a.est_vram_gb.total_cmp(&b.est_vram_gb))
            .then_with(|| a.name.cmp(&b.name))
    });

    Ok(FlopReleaseManifest { cli_latest, worker_latest, backend_latest, models })
}

/// Detect local GPUs (AMD ROCm via `rocm-smi`, NVIDIA via `nvidia-smi`).
pub fn detect_gpus() -> Vec<DetectedGpu> {
    let mut gpus = Vec::new();

    if let Ok(out) = Command::new("nvidia-smi")
        .args(["--query-gpu=name,memory.total", "--format=csv,noheader,nounits"])
        .output()
    {
        if out.status.success() {
            for line in String::from_utf8_lossy(&out.stdout).lines() {
                let mut parts = line.split(',');
                if let (Some(name), Some(mb_s)) = (parts.next(), parts.next()) {
                    if let Ok(mb) = mb_s.trim().parse::<u64>() {
                        gpus.push(DetectedGpu {
                            vendor: "NVIDIA".into(),
                            name: name.trim().into(),
                            vram_mb: mb,
                            arch: None,
                        });
                    }
                }
            }
        }
    }

    if gpus.is_empty() {
        let mut rocm_out = Command::new("rocm-smi")
            .args(["--showproductname", "--showmeminfo", "vram", "--json"])
            .output();
        if rocm_out.is_err() {
            rocm_out = Command::new("/opt/rocm/bin/rocm-smi")
                .args(["--showproductname", "--showmeminfo", "vram", "--json"])
                .output();
        }
        if let Ok(out) = rocm_out {
            if out.status.success() {
                if let Ok(v) = serde_json::from_slice::<Value>(&out.stdout) {
                    if let Some(obj) = v.as_object() {
                        for (card, info) in obj {
                            if !card.starts_with("card") {
                                continue;
                            }
                            let name = info["Card Series"]
                                .as_str()
                                .or_else(|| info["Card model"].as_str())
                                .unwrap_or("AMD ROCm GPU")
                                .to_string();
                            let bytes = info["VRAM Total Memory (B)"]
                                .as_str()
                                .and_then(|s| s.parse::<u64>().ok())
                                .or_else(|| info["VRAM Total Memory (B)"].as_u64())
                                .unwrap_or(0);
                            if bytes > 0 {
                                gpus.push(DetectedGpu {
                                    vendor: "AMD".into(),
                                    name,
                                    vram_mb: bytes / (1024 * 1024),
                                    arch: detect_rocm_arch(),
                                });
                            }
                        }
                    }
                }
            }
        }
    }

    gpus
}

fn detect_rocm_arch() -> Option<String> {
    let mut cmd = Command::new("rocminfo");
    let out = cmd
        .output()
        .or_else(|_| Command::new("/opt/rocm/bin/rocminfo").output())
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    for line in text.lines() {
        let t = line.trim();
        if t.starts_with("Name:") && t.contains("gfx") {
            let arch = t.trim_start_matches("Name:").trim();
            if arch.starts_with("gfx11") || arch.starts_with("gfx12") || arch.starts_with("gfx9") {
                return Some(arch.to_string());
            }
        }
    }
    None
}

/// Download a pinned Hugging Face snapshot into `out_dir` (resumable, pure Rust).
pub fn fetch_model_snapshot(
    repo: &str,
    revision: &str,
    out_dir: &Path,
    progress: impl Fn(&str, u64, u64),
) -> Result<Vec<PathBuf>, String> {
    fs::create_dir_all(out_dir).map_err(|e| format!("mkdir {}: {e}", out_dir.display()))?;
    let agent = make_agent();
    let api_url = format!("https://huggingface.co/api/models/{repo}/revision/{revision}");
    let mut resp = agent
        .get(&api_url)
        .header("User-Agent", "modgrad-flop-miner")
        .call()
        .map_err(|e| format!("GET {api_url}: {e}"))?;
    let status = resp.status().as_u16();
    if !(200..300).contains(&status) {
        return Err(format!("HF API {api_url} returned HTTP {status}"));
    }
    let body = resp
        .body_mut()
        .read_to_string()
        .map_err(|e| format!("read HF API: {e}"))?;
    let val: Value = serde_json::from_str(&body).map_err(|e| format!("parse HF API: {e}"))?;

    let siblings = val["siblings"]
        .as_array()
        .ok_or("HF API response missing siblings list")?;

    let mut downloaded = Vec::new();
    let total_files = siblings.len() as u64;
    for (idx, sib) in siblings.iter().enumerate() {
        let Some(rfilename) = sib["rfilename"].as_str() else {
            continue;
        };
        if rfilename.starts_with('.') {
            continue;
        }
        let dest = out_dir.join(rfilename);
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
        }
        if dest.is_file() {
            progress(rfilename, (idx + 1) as u64, total_files);
            downloaded.push(dest);
            continue;
        }

        let dl_url = format!("https://huggingface.co/{repo}/resolve/{revision}/{rfilename}");
        let dl_agent = ureq::Agent::new_with_config(
            ureq::config::Config::builder()
                .timeout_global(Some(Duration::from_secs(3600)))
                .http_status_as_error(false)
                .build(),
        );
        let mut r = dl_agent
            .get(&dl_url)
            .header("User-Agent", "modgrad-flop-miner")
            .call()
            .map_err(|e| format!("GET {dl_url}: {e}"))?;
        let st = r.status().as_u16();
        if !(200..300).contains(&st) {
            return Err(format!("download {rfilename}: HTTP {st}"));
        }
        let tmp = dest.with_extension("part");
        let mut out = File::create(&tmp).map_err(|e| format!("create {}: {e}", tmp.display()))?;
        let mut reader = r.body_mut().as_reader();
        let mut buf = vec![0u8; 64 * 1024];
        loop {
            let n = reader.read(&mut buf).map_err(|e| format!("read {rfilename}: {e}"))?;
            if n == 0 {
                break;
            }
            out.write_all(&buf[..n]).map_err(|e| format!("write {rfilename}: {e}"))?;
        }
        out.flush().map_err(|e| e.to_string())?;
        fs::rename(&tmp, &dest).map_err(|e| format!("rename {}: {e}", dest.display()))?;
        progress(rfilename, (idx + 1) as u64, total_files);
        downloaded.push(dest);
    }
    Ok(downloaded)
}

/// Pick the largest Phase 1 model that fits the best local GPU (or smallest Phase 1 for CPU-only).
pub fn recommend_model<'a>(
    manifest: &'a FlopReleaseManifest,
    gpus: &[DetectedGpu],
) -> Option<&'a FlopModelEntry> {
    let max_vram_mb = gpus.iter().map(|g| g.vram_mb).max().unwrap_or(0);
    if max_vram_mb > 0 {
        manifest
            .models
            .iter()
            .filter(|m| m.phase == 1 && m.fits_vram_mb(max_vram_mb))
            .max_by(|a, b| a.est_vram_gb.total_cmp(&b.est_vram_gb))
            .or_else(|| manifest.models.iter().find(|m| m.phase == 1))
    } else {
        manifest
            .models
            .iter()
            .filter(|m| m.phase == 1)
            .min_by(|a, b| a.est_vram_gb.total_cmp(&b.est_vram_gb))
    }
}

/// Write `<out_dir>/signer` with `0600` permissions for `miner-worker`.
pub fn write_signer_into_bundle(out_dir: &Path, seed_hex: &str) -> Result<PathBuf, String> {
    fs::create_dir_all(out_dir).map_err(|e| format!("mkdir {}: {e}", out_dir.display()))?;
    let p = out_dir.join("signer");
    let line = format!("{}\n", seed_hex.trim());
    fs::write(&p, line.as_bytes()).map_err(|e| format!("write signer: {e}"))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&p, fs::Permissions::from_mode(0o600))
            .map_err(|e| format!("chmod 0600 signer: {e}"))?;
    }
    Ok(p)
}

/// Write `miner.env`, `docker-compose.modgrad.yml`, and `gpus.csv` pairing this native
/// `modgrad-flop-miner` backend with FLOP's official `miner-worker` container.
pub fn write_worker_bundle(
    out_dir: &Path,
    entry: &FlopModelEntry,
    checkpoint_dir: &Path,
    public_host: &str,
    network: &str,
    api_key: &str,
    session_auth_token: &str,
    backend_port: u16,
    manifest: Option<&FlopReleaseManifest>,
) -> Result<BTreeMap<String, PathBuf>, String> {
    fs::create_dir_all(out_dir).map_err(|e| format!("mkdir {}: {e}", out_dir.display()))?;
    let mut written = BTreeMap::new();

    let (rpc, mailbox) = match network {
        "testnet" => ("wss://testnet.flop.network", "https://mailbox.testnet.flop.network"),
        _ => ("wss://rpc.devnet.flop.network", "https://mailbox.devnet.flop.network"),
    };
    let worker_ver = manifest.map(|m| m.worker_latest.as_str()).unwrap_or("stable");
    let cli_ver = manifest.map(|m| m.cli_latest.as_str()).unwrap_or("stable");
    let worker_img = if worker_ver == "stable" {
        "ghcr.io/flop-labs/flop-core/miner-worker:stable".to_string()
    } else {
        format!("ghcr.io/flop-labs/flop-core/miner-worker:v{worker_ver}")
    };
    let cli_img = if cli_ver == "stable" {
        "ghcr.io/flop-labs/flop-core/cli:stable".to_string()
    } else {
        format!("ghcr.io/flop-labs/flop-core/cli:v{cli_ver}")
    };

    let dp_json = entry.decode_policy_json.as_deref().unwrap_or("");
    let dp_hash = entry.decode_policy_hash.as_deref().unwrap_or("");
    let env_text = format!(
        "FLOP_NETWORK={network}\n\
         FLOP_CLI={cli_img}\n\
         FLOP_WORKER_IMAGE={worker_img}\n\
         FLOP_RPC={rpc}\n\
         GHOST_MAILBOX_URL={mailbox}\n\
         MODEL_NAME={}\n\
         OPENROUTER_MODEL_SLUG={}\n\
         MODEL_HASH={}\n\
         MODEL_CHECKPOINT_DIR={}\n\
         MODEL_PRECISION=BF16\n\
         TOPLOC_PRECISION=bf16\n\
         DECODE_POLICY='{dp_json}'\n\
         DECODE_POLICY_HASH={dp_hash}\n\
         OPENAI_BASE_URL=http://host.docker.internal:{backend_port}/v1\n\
         INFERENCE_API_KEY={api_key}\n\
         SESSION_PUBLIC_HOST={public_host}\n\
         SESSION_AUTH_TOKEN={session_auth_token}\n\
         SESSION_BIND_IP=127.0.0.1\n\
         SESSION_HOST_PORT=8645\n\
         MINER_SIGNER_FILE={}/signer\n\
         MINER_ENCLAVE_KEY_FILE={}/session-keys/enclave.seed\n",
        entry.name,
        entry.slug(),
        entry.hash,
        checkpoint_dir.display(),
        out_dir.display(),
        out_dir.display(),
    );
    let env_path = out_dir.join("miner.env");
    fs::write(&env_path, env_text).map_err(|e| format!("write miner.env: {e}"))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&env_path, fs::Permissions::from_mode(0o600));
    }
    written.insert("miner.env".into(), env_path);

    let gpus = detect_gpus();
    let mut csv = String::new();
    for g in &gpus {
        csv.push_str(&format!("{}, {}\n", g.name, g.vram_mb));
    }
    let csv_path = out_dir.join("gpus.csv");
    fs::write(&csv_path, csv).map_err(|e| format!("write gpus.csv: {e}"))?;
    written.insert("gpus.csv".into(), csv_path);

    let compose = format!(
        "# Pairs FLOP's official miner-worker with native modgrad-flop-miner on port {backend_port}.\n\
         services:\n\
           worker:\n\
             image: ${{FLOP_WORKER_IMAGE}}\n\
             restart: unless-stopped\n\
             extra_hosts:\n\
               - \"host.docker.internal:host-gateway\"\n\
             env_file:\n\
               - miner.env\n\
             environment:\n\
               MODEL_CHECKPOINT_DIR: /models/checkpoint\n\
               GPU_INVENTORY_FILE: /gpu-inventory/gpus.csv\n\
               GPU_INVENTORY_STATE_FILE: /data/gpu-inventory.json\n\
             volumes:\n\
               - worker-data:/data\n\
               - ./gpus.csv:/gpu-inventory/gpus.csv:ro\n\
               - ${{MODEL_CHECKPOINT_DIR}}:/models/checkpoint:ro\n\
               - ${{MINER_SIGNER_FILE}}:/keys/signer:ro\n\
               - ${{MINER_ENCLAVE_KEY_FILE}}:/keys/enclave.seed:ro\n\
             ports:\n\
               - \"127.0.0.1:8645:8645\"\n\
         volumes:\n\
           worker-data:\n"
    );
    let compose_path = out_dir.join("docker-compose.modgrad.yml");
    fs::write(&compose_path, compose).map_err(|e| format!("write compose: {e}"))?;
    written.insert("docker-compose.modgrad.yml".into(), compose_path);

    Ok(written)
}
