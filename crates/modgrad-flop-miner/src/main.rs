//! Headless CLI binary for `modgrad-flop-miner`.

use std::fs;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use clap::{Parser, Subcommand};
use modgrad_flop_miner::chain::{
    fetch_account_balance, fetch_chain_info, send_flop, FlopNetwork, TransferMode,
};
use modgrad_flop_miner::decode_policy::decode_policy_hash;
use modgrad_flop_miner::engine::{EngineConfig, FlopInferenceEngine, MinerMetrics};
use modgrad_flop_miner::modelpack::{hex_encode, pack_dir};
use modgrad_flop_miner::registry::{
    detect_gpus, fetch_model_snapshot, fetch_releases, recommend_model, write_signer_into_bundle,
    write_worker_bundle, DEFAULT_RELEASES_URL,
};
use modgrad_flop_miner::server::spawn_server;
use modgrad_flop_miner::toploc::FINAL_NORM_WIRE_INDEX;
use modgrad_flop_miner::wallet::{
    default_wallet_path, format_planck_to_flop, parse_flop_to_planck, qr_ascii, FlopWallet,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

#[derive(Parser)]
#[command(
    name = "modgrad-flop-miner",
    about = "Pure-Rust FLOP Network miner, TOPLOC backend, and built-in Polkadot/FLOP wallet"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// One-command NiceHash-simple setup: wallet + best model + worker bundle + start mining server.
    Quickstart {
        #[arg(long, default_value = "testnet")]
        network: String,
        #[arg(long)]
        model: Option<String>,
        #[arg(long)]
        checkpoint_dir: Option<PathBuf>,
        #[arg(long, default_value = "./flop-miner-bundle")]
        out_dir: PathBuf,
        #[arg(long, default_value = "127.0.0.1")]
        public_host: String,
        #[arg(long, default_value_t = 8000)]
        port: u16,
        #[arg(long)]
        mock_reference: bool,
        #[arg(long)]
        wallet_path: Option<PathBuf>,
        #[arg(long, default_value = DEFAULT_RELEASES_URL)]
        releases_url: String,
    },
    /// Built-in Polkadot/Substrate (sr25519, SS58 prefix 42) FLOP wallet.
    Wallet {
        #[command(subcommand)]
        action: WalletCmd,
    },
    /// Fetch live flop.network/releases.json and list registered models + local GPU fit.
    Models {
        #[arg(long, default_value = DEFAULT_RELEASES_URL)]
        releases_url: String,
    },
    /// Verify a local checkpoint directory against FLOP modelpack (content-v1 / verity-v1).
    Verify {
        dir: PathBuf,
        #[arg(long)]
        expected_hash: Option<String>,
    },
    /// Download a pinned Hugging Face model snapshot into a local directory.
    Fetch {
        repo: String,
        revision: String,
        out_dir: PathBuf,
    },
    /// Generate miner.env, gpus.csv, and docker-compose.modgrad.yml pairing with miner-worker.
    Init {
        #[arg(long)]
        model: String,
        #[arg(long)]
        checkpoint_dir: PathBuf,
        #[arg(long)]
        out_dir: PathBuf,
        #[arg(long)]
        public_host: String,
        #[arg(long, default_value = "devnet")]
        network: String,
        #[arg(long, default_value_t = 8000)]
        port: u16,
        #[arg(long)]
        wallet_path: Option<PathBuf>,
        #[arg(long, default_value = DEFAULT_RELEASES_URL)]
        releases_url: String,
    },
    /// Run the drop-in miner-vllm-toploc HTTP server (Bearer-authenticated).
    Serve {
        #[arg(long, env = "MODEL_NAME", default_value = "Qwen/Qwen2.5-0.5B-Instruct")]
        model_name: String,
        #[arg(long, env = "MODEL_DIR")]
        model_dir: Option<String>,
        #[arg(long, env = "MODEL_HASH")]
        model_hash: Option<String>,
        #[arg(long, env = "TOPLOC_PRECISION", default_value = "bf16")]
        precision: String,
        #[arg(long, env = "DECODE_POLICY")]
        decode_policy: Option<String>,
        #[arg(long, env = "DECODE_POLICY_HASH")]
        decode_policy_hash: Option<String>,
        #[arg(long, env = "INFERENCE_API_KEY")]
        api_key: String,
        #[arg(long, env = "BIND", default_value = "127.0.0.1:8000")]
        bind: String,
        #[arg(long, env = "MAX_MODEL_LEN", default_value_t = 8192)]
        max_model_len: usize,
        #[arg(long, env = "MAX_NEW_TOKENS", default_value_t = 1024)]
        max_new_tokens: usize,
        #[arg(long)]
        mock_reference: bool,
        #[arg(long, env = "MODGRAD_URL")]
        obs_url: Option<String>,
        #[arg(long, env = "MODGRAD_TOKEN")]
        obs_token: Option<String>,
        #[arg(long, env = "MODGRAD_RUN")]
        obs_run: Option<String>,
    },
    /// Run a loopback end-to-end /health + /v1/chat/completions TOPLOC self-test.
    SelfTest,
}

#[derive(Subcommand)]
enum WalletCmd {
    /// Generate a new sr25519 FLOP wallet (12 or 24 BIP39 words), saved with 0600 permissions.
    Create {
        #[arg(long, default_value_t = 12)]
        words: usize,
        #[arg(long, default_value = "miner")]
        label: String,
        #[arg(long)]
        path: Option<PathBuf>,
        #[arg(long)]
        force: bool,
    },
    /// Import an existing wallet from mnemonic, 0x hex seed, or dev URI (//Alice).
    Import {
        #[arg(long)]
        from_file: Option<PathBuf>,
        #[arg(long)]
        from_env: Option<String>,
        #[arg(long)]
        suri: Option<String>,
        #[arg(long, default_value = "miner")]
        label: String,
        #[arg(long)]
        path: Option<PathBuf>,
        #[arg(long)]
        force: bool,
    },
    /// Show receiving SS58 address and ASCII QR code.
    Address {
        #[arg(long)]
        path: Option<PathBuf>,
        #[arg(long)]
        no_qr: bool,
    },
    /// Query live on-chain FLOP balance and nonce over HTTPS JSON-RPC.
    Balance {
        #[arg(long)]
        address: Option<String>,
        #[arg(long, default_value = "testnet")]
        network: String,
        #[arg(long)]
        rpc: Option<String>,
        #[arg(long)]
        path: Option<PathBuf>,
    },
    /// Sign and send FLOP via Balances::transfer_* extrinsic.
    Send {
        #[arg(long)]
        to: String,
        #[arg(long)]
        amount: String,
        #[arg(long, default_value = "keep-alive")]
        mode: String,
        #[arg(long, default_value = "testnet")]
        network: String,
        #[arg(long)]
        rpc: Option<String>,
        #[arg(long)]
        path: Option<PathBuf>,
    },
}

fn gen_hex_32() -> String {
    let mut h = Sha256::new();
    h.update(std::process::id().to_le_bytes());
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    h.update(now.as_nanos().to_le_bytes());
    hex_encode(&h.finalize())
}

fn resolve_rpc(network: &str, rpc_override: Option<&str>) -> Result<(FlopNetwork, String), String> {
    let net = FlopNetwork::parse(network)?;
    let url = rpc_override
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| net.http_rpc().to_string());
    Ok((net, url))
}

fn main() {
    let cli = Cli::parse();
    if let Err(e) = run(cli) {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run(cli: Cli) -> Result<(), String> {
    match cli.cmd {
        Cmd::Quickstart {
            network,
            model,
            checkpoint_dir,
            out_dir,
            public_host,
            port,
            mock_reference,
            wallet_path,
            releases_url,
        } => {
            let net = FlopNetwork::parse(&network)?;
            let wp = wallet_path.unwrap_or_else(default_wallet_path);
            let wallet = if wp.is_file() {
                let w = FlopWallet::load(&wp)?;
                println!("Wallet loaded   : {} ({})", w.ss58, wp.display());
                w
            } else {
                let w = FlopWallet::generate(12, "miner")?;
                w.save(&wp)?;
                println!("Wallet created  : {} (saved 0600 at {})", w.ss58, wp.display());
                println!("BACKUP NOTICE   : Run `modgrad-flop-miner wallet address` or inspect {} securely to back up your recovery phrase.", wp.display());
                w
            };

            if let Ok(qr) = qr_ascii(&wallet.ss58) {
                println!("\nReceive FLOP (SS58 prefix 42):\n{}\n{qr}", wallet.ss58);
            }

            let gpus = detect_gpus();
            if gpus.is_empty() {
                println!("GPU             : none detected (CPU mode)");
            } else {
                for g in &gpus {
                    println!(
                        "GPU             : {} {} ({:.1} GiB{})",
                        g.vendor,
                        g.name,
                        g.vram_mb as f64 / 1024.0,
                        g.arch.as_deref().map(|a| format!(", {a}")).unwrap_or_default()
                    );
                }
            }

            let manifest = fetch_releases(&releases_url)?;
            let entry = if let Some(ref want_name) = model {
                let want = want_name.to_ascii_lowercase();
                manifest
                    .models
                    .iter()
                    .find(|e| e.name.to_ascii_lowercase() == want || e.hash.to_ascii_lowercase() == want)
                    .ok_or_else(|| format!("model `{want_name}` not found in {releases_url}"))?
            } else {
                recommend_model(&manifest, &gpus)
                    .ok_or_else(|| "no Phase 1 models found in releases.json".to_string())?
            };
            println!(
                "Model selected  : {} ({}, {:.1} GiB est.)",
                entry.name, entry.arch, entry.est_vram_gb
            );

            let ckpt = checkpoint_dir
                .unwrap_or_else(|| PathBuf::from("./models").join(entry.dir_name()));
            let api_key = gen_hex_32();
            let session_tok = gen_hex_32();
            let files = write_worker_bundle(
                &out_dir,
                entry,
                &ckpt,
                &public_host,
                net.as_str(),
                &api_key,
                &session_tok,
                port,
                Some(&manifest),
            )?;
            let signer_path = write_signer_into_bundle(&out_dir, &wallet.seed_hex())?;
            println!("Worker bundle   : {} ({} files + signer {})", out_dir.display(), files.len(), signer_path.display());

            let metrics = MinerMetrics::new();
            let engine = Arc::new(FlopInferenceEngine::load(
                EngineConfig {
                    model_name: entry.name.clone(),
                    model_dir: if mock_reference {
                        None
                    } else {
                        Some(ckpt.to_string_lossy().into_owned())
                    },
                    model_hash: Some(entry.hash.clone()),
                    precision: "bf16".into(),
                    decode_policy_json: entry.decode_policy_json.clone(),
                    decode_policy_hash: entry.decode_policy_hash.clone(),
                    max_model_len: entry.max_model_len.unwrap_or(8192) as usize,
                    max_new_tokens: 1024,
                    mock_reference,
                    obs_url: std::env::var("MODGRAD_URL").ok(),
                    obs_token: std::env::var("MODGRAD_TOKEN").ok(),
                    obs_run: std::env::var("MODGRAD_RUN").ok(),
                },
                metrics,
            )?);
            let bind = format!("127.0.0.1:{port}");
            let mut srv = spawn_server(&bind, api_key, engine.clone())?;
            println!(
                "\nMining server LIVE: http://{} ({}, {})",
                srv.addr,
                engine.model_name,
                engine.backend_label()
            );
            let running = Arc::new(AtomicBool::new(true));
            while running.load(Ordering::Relaxed) {
                thread::sleep(Duration::from_secs(5));
            }
            srv.stop();
        }
        Cmd::Wallet { action } => match action {
            WalletCmd::Create { words, label, path, force } => {
                let wp = path.unwrap_or_else(default_wallet_path);
                if wp.exists() && !force {
                    return Err(format!(
                        "wallet already exists at {} (pass --force to overwrite)",
                        wp.display()
                    ));
                }
                let w = FlopWallet::generate(words, &label)?;
                w.save(&wp)?;
                println!("Created FLOP wallet (mode 0600): {}", wp.display());
                println!("Label   : {}", w.label);
                println!("Address : {}", w.ss58);
                if let Some(ref phrase) = w.mnemonic {
                    println!("\n=== BACK UP THIS RECOVERY PHRASE (SHOWN ONCE) ===");
                    println!("{phrase}");
                    println!("=================================================\n");
                }
                println!("{}", qr_ascii(&w.ss58)?);
            }
            WalletCmd::Import {
                from_file,
                from_env,
                suri,
                label,
                path,
                force,
            } => {
                let wp = path.unwrap_or_else(default_wallet_path);
                if wp.exists() && !force {
                    return Err(format!(
                        "wallet already exists at {} (pass --force to overwrite)",
                        wp.display()
                    ));
                }
                let secret = if let Some(f) = from_file {
                    fs::read_to_string(&f)
                        .map_err(|e| format!("read {}: {e}", f.display()))?
                } else if let Some(var) = from_env {
                    std::env::var(&var)
                        .map_err(|_| format!("env var `{var}` is not set"))?
                } else if let Some(s) = suri {
                    s
                } else {
                    return Err(
                        "provide one of --from-file, --from-env, or --suri".into()
                    );
                };
                let w = FlopWallet::from_suri(&secret, &label)?;
                w.save(&wp)?;
                println!("Imported FLOP wallet (mode 0600): {}", wp.display());
                println!("Label   : {}", w.label);
                println!("Address : {}", w.ss58);
            }
            WalletCmd::Address { path, no_qr } => {
                let wp = path.unwrap_or_else(default_wallet_path);
                let w = FlopWallet::load(&wp)?;
                println!("Label   : {}", w.label);
                println!("Address : {}", w.ss58);
                if !no_qr {
                    println!("\n{}", qr_ascii(&w.ss58)?);
                }
            }
            WalletCmd::Balance { address, network, rpc, path } => {
                let (net, rpc_url) = resolve_rpc(&network, rpc.as_deref())?;
                let ss58 = match address {
                    Some(a) => a,
                    None => {
                        let wp = path.unwrap_or_else(default_wallet_path);
                        FlopWallet::load(&wp)?.ss58
                    }
                };
                let info = fetch_chain_info(&rpc_url)?;
                let bal = fetch_account_balance(&rpc_url, &ss58)?;
                println!("Network      : {} ({}, spec v{})", info.chain, net.as_str(), info.spec_version);
                println!("RPC          : {}", info.rpc_url);
                println!("Address      : {}", bal.ss58);
                println!("Free         : {} FLOP", bal.free_flop());
                println!("Reserved     : {} FLOP", bal.reserved_flop());
                println!("Frozen       : {} FLOP", bal.frozen_flop());
                println!("Transferable : {} FLOP", bal.transferable_flop());
                println!("Nonce        : {}", bal.nonce);
                if let Some(ex) = net.explorer_account_url(&bal.ss58) {
                    println!("Explorer     : {ex}");
                }
            }
            WalletCmd::Send { to, amount, mode, network, rpc, path } => {
                let (_net, rpc_url) = resolve_rpc(&network, rpc.as_deref())?;
                let transfer_mode = TransferMode::parse(&mode)?;
                let wp = path.unwrap_or_else(default_wallet_path);
                let w = FlopWallet::load(&wp)?;
                let amount_planck = if matches!(transfer_mode, TransferMode::All) {
                    0
                } else {
                    parse_flop_to_planck(&amount)?
                };
                let bal = fetch_account_balance(&rpc_url, &w.ss58)?;
                if !matches!(transfer_mode, TransferMode::All)
                    && amount_planck > bal.transferable_planck()
                {
                    return Err(format!(
                        "insufficient transferable balance: have {} FLOP, trying to send {} FLOP",
                        bal.transferable_flop(),
                        format_planck_to_flop(amount_planck, 4)
                    ));
                }
                let receipt = send_flop(&rpc_url, &w, &to, amount_planck, transfer_mode)?;
                println!("Submitted FLOP transfer!");
                println!("From    : {}", receipt.from_ss58);
                println!("To      : {}", receipt.to_ss58);
                println!("Mode    : {}", receipt.mode);
                if !matches!(transfer_mode, TransferMode::All) {
                    println!("Amount  : {} FLOP", format_planck_to_flop(receipt.amount_planck, 6));
                }
                println!("Nonce   : {}", receipt.nonce);
                println!("Tx Hash : {}", receipt.tx_hash);
            }
        },
        Cmd::Models { releases_url } => {
            let gpus = detect_gpus();
            if gpus.is_empty() {
                println!("GPUs detected: none (CPU fallback available)");
            } else {
                for g in &gpus {
                    println!(
                        "GPU: {} {} ({:.1} GiB{})",
                        g.vendor,
                        g.name,
                        g.vram_mb as f64 / 1024.0,
                        g.arch.as_deref().map(|a| format!(", {a}")).unwrap_or_default()
                    );
                }
            }
            let max_vram_mb = gpus.iter().map(|g| g.vram_mb).max().unwrap_or(0);
            let m = fetch_releases(&releases_url)?;
            println!(
                "\nFLOP releases: cli={} worker={} backend={}\n",
                m.cli_latest, m.worker_latest, m.backend_latest
            );
            println!(
                "{:<42} {:<18} {:>6} {:>6} {:>7}  {}",
                "MODEL", "ARCH", "VRAM", "PHASE", "FIT", "HASH"
            );
            for entry in &m.models {
                let fit = if max_vram_mb == 0 {
                    "cpu?"
                } else if entry.fits_vram_mb(max_vram_mb) {
                    "YES"
                } else {
                    "no"
                };
                println!(
                    "{:<42} {:<18} {:>5.1}G {:>6} {:>7}  {}..",
                    entry.name,
                    entry.arch,
                    entry.est_vram_gb,
                    format!("P{}", entry.phase),
                    fit,
                    &entry.hash[..14]
                );
            }
        }
        Cmd::Verify { dir, expected_hash } => {
            let pack = pack_dir(&dir)?;
            println!("files         : {}", pack.files.len());
            println!("image_size    : {} bytes", pack.image_size);
            println!("content_root  : 0x{}", pack.content_root);
            println!("verity_root   : 0x{}", pack.verity_root);
            if !pack.missing_members.is_empty() {
                println!("missing       : {:?}", pack.missing_members);
            }
            if let Some(exp) = expected_hash {
                match pack.scheme_of(&exp) {
                    Some(scheme) => println!("MATCH ({scheme})"),
                    None => return Err(format!("hash mismatch against expected {exp}")),
                }
            }
        }
        Cmd::Fetch { repo, revision, out_dir } => {
            let files = fetch_model_snapshot(&repo, &revision, &out_dir, |name, i, total| {
                println!("[{i}/{total}] {name}");
            })?;
            println!("Downloaded {} files to {}", files.len(), out_dir.display());
        }
        Cmd::Init {
            model,
            checkpoint_dir,
            out_dir,
            public_host,
            network,
            port,
            wallet_path,
            releases_url,
        } => {
            let manifest = fetch_releases(&releases_url)?;
            let want = model.to_ascii_lowercase();
            let entry = manifest
                .models
                .iter()
                .find(|e| e.name.to_ascii_lowercase() == want || e.hash.to_ascii_lowercase() == want)
                .ok_or_else(|| format!("model `{model}` not found in {releases_url}"))?;
            let api_key = gen_hex_32();
            let session_tok = gen_hex_32();
            let mut files = write_worker_bundle(
                &out_dir,
                entry,
                &checkpoint_dir,
                &public_host,
                &network,
                &api_key,
                &session_tok,
                port,
                Some(&manifest),
            )?;
            let wp = wallet_path.unwrap_or_else(default_wallet_path);
            if wp.is_file() {
                let w = FlopWallet::load(&wp)?;
                let sp = write_signer_into_bundle(&out_dir, &w.seed_hex())?;
                files.insert("signer".into(), sp);
            }
            println!("Generated FLOP worker bundle in {}:", out_dir.display());
            for (k, p) in files {
                println!("  {k:<28} -> {}", p.display());
            }
            println!("\nNext: start `modgrad-flop-miner serve` using INFERENCE_API_KEY from miner.env, then `docker compose -f {}/docker-compose.modgrad.yml up -d`.", out_dir.display());
        }
        Cmd::Serve {
            model_name,
            model_dir,
            model_hash,
            precision,
            decode_policy,
            decode_policy_hash,
            api_key,
            bind,
            max_model_len,
            max_new_tokens,
            mock_reference,
            obs_url,
            obs_token,
            obs_run,
        } => {
            let metrics = MinerMetrics::new();
            let engine = Arc::new(FlopInferenceEngine::load(
                EngineConfig {
                    model_name,
                    model_dir,
                    model_hash,
                    precision,
                    decode_policy_json: decode_policy,
                    decode_policy_hash,
                    max_model_len,
                    max_new_tokens,
                    mock_reference,
                    obs_url,
                    obs_token,
                    obs_run,
                },
                metrics.clone(),
            )?);
            let mut srv = spawn_server(&bind, api_key, engine.clone())?;
            println!(
                "modgrad-flop-miner serving {} ({}) on http://{}",
                engine.model_name,
                engine.backend_label(),
                srv.addr
            );
            let running = Arc::new(AtomicBool::new(true));
            while running.load(Ordering::Relaxed) {
                thread::sleep(Duration::from_secs(5));
            }
            srv.stop();
        }
        Cmd::SelfTest => {
            let policy = json!({
                "version": 1,
                "class": "TextGeneration",
                "tokenizer_hash": "0x2bbf852c64037038b4243a9cc241eed572abcfbcb3415d9242586c1d3a3cd255",
                "sampling": {
                    "temperature_milli": 0,
                    "top_p_ppm": 1000000,
                    "top_k": 0,
                    "repetition_penalty_ppm": 1000000,
                    "beam_width": 1,
                    "seed": 0
                },
                "stop_conditions_hash": "0x0454b5eb044b87362d1ea53a8555252f3588701e6578a2947d9c28eb54cfd999",
                "output_transform": "Identity",
                "class_policy_hash": "0x9ccdebf81e8e3430d2748f94383da74334931feff1c7cd54cc91d29d6d965d1c"
            });
            let dp_hash = decode_policy_hash(&policy)?;
            let mhash = "5f64659375fbdf7870207a6d2839971ceee586bf79cb208f99723d0c2efdd099";
            let key = "selftest-key";
            let eng = Arc::new(FlopInferenceEngine::load(
                EngineConfig {
                    model_name: "Qwen/Qwen2.5-0.5B-Instruct".into(),
                    model_dir: None,
                    model_hash: Some(mhash.into()),
                    precision: "bf16".into(),
                    decode_policy_json: Some(serde_json::to_string(&policy).unwrap()),
                    decode_policy_hash: Some(dp_hash.clone()),
                    max_model_len: 4096,
                    max_new_tokens: 128,
                    mock_reference: true,
                    obs_url: None,
                    obs_token: None,
                    obs_run: None,
                },
                MinerMetrics::new(),
            )?);
            let mut srv = spawn_server("127.0.0.1:0", key.into(), eng)?;
            let send = |raw: &str| -> Result<(u16, String), String> {
                let mut s = TcpStream::connect(&srv.addr).map_err(|e| e.to_string())?;
                s.write_all(raw.as_bytes()).map_err(|e| e.to_string())?;
                let mut buf = String::new();
                s.read_to_string(&mut buf).map_err(|e| e.to_string())?;
                let code = buf
                    .lines()
                    .next()
                    .and_then(|l| l.split_whitespace().nth(1))
                    .and_then(|c| c.parse().ok())
                    .unwrap_or(0);
                let body = buf.split_once("\r\n\r\n").map(|(_, b)| b.to_string()).unwrap_or_default();
                Ok((code, body))
            };
            let (c0, _) = send("GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n")?;
            let (c1, hb) = send(&format!("GET /health HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {key}\r\n\r\n"))?;
            let prompt = "modgrad self-test";
            let ph = hex_encode(&Sha256::digest(prompt.as_bytes()));
            let seed = "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f";
            let body = serde_json::to_string(&json!({
                "messages": [{ "role": "user", "content": prompt }],
                "toploc": {
                    "task_hash": seed,
                    "model_hash": mhash,
                    "prompt_hash": ph,
                    "decode_policy_hash": dp_hash,
                    "seed": seed,
                    "precision": "bf16",
                    "layer_index": FINAL_NORM_WIRE_INDEX,
                    "turn": 0,
                    "producer": "topk",
                    "k": 8
                }
            }))
            .unwrap();
            let (c2, cb) = send(&format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            ))?;
            srv.stop();
            let cv: Value = serde_json::from_str(&cb).map_err(|e| e.to_string())?;
            println!("health unauth : HTTP {c0} (expected 401)");
            println!("health auth   : HTTP {c1} {hb}");
            println!("chat TOPLOC   : HTTP {c2} lanes={}", cv["toploc"]["lanes"]);
            if c0 != 401 || c1 != 200 || c2 != 200 {
                return Err("self-test failed".into());
            }
            println!("SELF-TEST PASS");
        }
    }
    Ok(())
}
