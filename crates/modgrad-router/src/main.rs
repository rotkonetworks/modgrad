//! CLI binary for `modgrad-router`: Penumbra-2 PropAMM compute router + ZODA MLP auditor.

use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use clap::{Parser, Subcommand};
use modgrad_router::crypto::{hex_encode, penumbra_blake3_hash, SplitMix64};
use modgrad_router::propamm::MIN_PROVIDER_BOND_UM;
use modgrad_router::server::{spawn_router, RouterState};
use modgrad_router::zoda::{
    audit_zoda_mlp_trace, generate_mlp_trace, PrecisionTier, SwiGluLayerWeights, ZodaConfig,
};
use serde_json::{json, Value};

#[derive(Parser)]
#[command(
    name = "modgrad-router",
    about = "Penumbra-2 OpenRouter PropAMM compute liquidity pool + ZODA GF(2^32) 1-layer MLP auditor"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Benchmark ZODA GF(2^32) encoding + 1-layer SwiGLU MLP drift across BF16, FP8, and Q4_0.
    ZodaDemo {
        #[arg(long, default_value_t = 8)]
        layers: usize,
        #[arg(long, default_value_t = 256)]
        hidden: usize,
        #[arg(long, default_value_t = 768)]
        intermediate: usize,
        #[arg(long, default_value_t = 3)]
        k: usize,
        #[arg(long, default_value_t = 7)]
        n: usize,
    },
    /// Run the OpenAI-compatible PropAMM compute router HTTP server.
    Serve {
        #[arg(long, default_value = "127.0.0.1:8080")]
        bind: String,
        #[arg(long, default_value_t = 150)]
        spread_bps: u64,
        #[arg(long, default_value_t = 3)]
        k: usize,
        #[arg(long, default_value_t = 7)]
        n: usize,
        #[arg(long)]
        demo_providers: bool,
    },
    /// Run a full loopback end-to-end PropAMM + PayWord + ZODA slash self-test.
    SelfTest,
}

fn main() {
    let cli = Cli::parse();
    if let Err(e) = run(cli) {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn http_req(addr: &str, raw: &str) -> Result<(u16, String), String> {
    let mut s = TcpStream::connect(addr).map_err(|e| e.to_string())?;
    s.write_all(raw.as_bytes()).map_err(|e| e.to_string())?;
    let mut out = String::new();
    s.read_to_string(&mut out).map_err(|e| e.to_string())?;
    let code = out
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|c| c.parse().ok())
        .unwrap_or(0);
    let body = out
        .split_once("\r\n\r\n")
        .map(|(_, b)| b.to_string())
        .unwrap_or_default();
    Ok((code, body))
}

fn run(cli: Cli) -> Result<(), String> {
    match cli.cmd {
        Cmd::ZodaDemo {
            layers,
            hidden,
            intermediate,
            k,
            n,
        } => {
            let cfg = ZodaConfig { k, n };
            cfg.validate()?;
            let model_id = penumbra_blake3_hash(b"penumbra2-model-id", b"Qwen/Qwen3-8B");
            let ws: Vec<SwiGluLayerWeights> = (0..layers)
                .map(|i| SwiGluLayerWeights::deterministic(0x5000 + i as u64, hidden, intermediate))
                .collect();
            let mut rng = SplitMix64(0x20D4_CAFE_1234);
            let sample_seed = rng.next_hash32();

            println!(
                "ZODA GF(2^32) 1-Layer SwiGLU MLP Audit Demo ({layers} layers, hidden={hidden}, inter={intermediate}, k={k}, n={n})\n"
            );
            println!(
                "{:<20} {:<8} {:>9} {:>10} {:>10} {:>9} {:>8}  {}",
                "SCENARIO", "CLAIM", "ENC_MS", "AUDIT_MS", "REL_L2", "MAX_ABS", "LIMIT", "VERDICT"
            );
            for (label, actual, declared) in [
                ("Honest BF16", PrecisionTier::Bf16, PrecisionTier::Bf16),
                ("Honest FP8", PrecisionTier::Fp8, PrecisionTier::Fp8),
                ("FP8 as BF16 (cheat)", PrecisionTier::Fp8, PrecisionTier::Bf16),
                ("Q4 as BF16 (cheat)", PrecisionTier::Q4, PrecisionTier::Bf16),
                ("Honest Q4", PrecisionTier::Q4, PrecisionTier::Q4),
            ] {
                let sess_id = rng.next_hash32();
                let batch = generate_mlp_trace(model_id, sess_id, &ws, 2, actual, 0x777);
                let raw_len = batch.to_bytes().len();
                let t0 = Instant::now();
                let enc = batch.commit_zoda(cfg)?;
                let enc_ms = t0.elapsed().as_secs_f64() * 1000.0;

                // Sample `k` distributed shards (no need to download all `n`).
                let sampled: Vec<_> = enc.shards.iter().step_by(2).take(k).cloned().collect();
                let use_shards = if sampled.len() == k {
                    sampled
                } else {
                    enc.shards[..k].to_vec()
                };
                let t1 = Instant::now();
                let report =
                    audit_zoda_mlp_trace(&enc.zoda_root, &use_shards, &ws, declared, &sample_seed)?;
                let audit_ms = t1.elapsed().as_secs_f64() * 1000.0;
                let verdict = if report.passed { "PASS" } else { "SLASH!" };
                println!(
                    "{:<20} {:<8} {:>8.2}m {:>9.2}m {:>10.5} {:>9.5} {:>8.3}  {}  (root=0x{}.. {}B)",
                    label,
                    declared.as_str(),
                    enc_ms,
                    audit_ms,
                    report.rel_l2_drift,
                    report.max_abs_err,
                    report.max_allowed_eps,
                    verdict,
                    &hex_encode(&enc.zoda_root)[..10],
                    raw_len
                );
            }
        }
        Cmd::Serve {
            bind,
            spread_bps,
            k,
            n,
            demo_providers,
        } => {
            let cfg = ZodaConfig { k, n };
            cfg.validate()?;
            let mut st = RouterState::new(spread_bps, cfg);
            if demo_providers {
                st.install_demo_providers()?;
            }
            let mut srv = spawn_router(&bind, Arc::new(Mutex::new(st)))?;
            println!(
                "modgrad-router LIVE on http://{} (spread={} bps, ZODA k={}/n={})",
                srv.addr, spread_bps, k, n
            );
            let running = Arc::new(AtomicBool::new(true));
            while running.load(Ordering::Relaxed) {
                thread::sleep(Duration::from_secs(5));
            }
            srv.stop();
        }
        Cmd::SelfTest => {
            let mut st = RouterState::new(150, ZodaConfig::validators_7());
            st.install_demo_providers()?;
            let mut srv = spawn_router("127.0.0.1:0", Arc::new(Mutex::new(st)))?;

            let (_, pb0) = http_req(&srv.addr, "GET /v1/router/pool HTTP/1.1\r\nHost: localhost\r\n\r\n")?;
            let p0: Value = serde_json::from_str(&pb0).map_err(|e| e.to_string())?;
            let sp0 = p0["share_price"].as_f64().unwrap_or(1.0);

            let chat = serde_json::to_string(&json!({
                "model": "Qwen/Qwen3-8B",
                "quality_tier": "bf16",
                "buyer_id": "default-buyer",
                "units": 5,
                "messages": [{ "role": "user", "content": "hello propamm" }]
            }))
            .unwrap();
            let (c1, b1) = http_req(
                &srv.addr,
                &format!("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{chat}", chat.len()),
            )?;
            let v1: Value = serde_json::from_str(&b1).map_err(|e| e.to_string())?;

            let audit_req = serde_json::to_string(&json!({
                "provider_id": "gpu-cheater-q4",
                "auditor_id": "auditor-1"
            }))
            .unwrap();
            let (c2, b2) = http_req(
                &srv.addr,
                &format!("POST /v1/router/audit HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{audit_req}", audit_req.len()),
            )?;
            let v2: Value = serde_json::from_str(&b2).map_err(|e| e.to_string())?;

            let (c3, b3) = http_req(
                &srv.addr,
                &format!("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{chat}", chat.len()),
            )?;
            let v3: Value = serde_json::from_str(&b3).map_err(|e| e.to_string())?;
            let sp1 = v2["share_price"].as_f64().unwrap_or(1.0);
            srv.stop();

            println!("route #1      : HTTP {c1} provider={} cost={} spread={} zoda=0x{}..", v1["penumbra_routing"]["provider_id"], v1["penumbra_routing"]["provider_cost_um"], v1["penumbra_routing"]["spread_um"], &v1["penumbra_routing"]["zoda_root_hex"].as_str().unwrap_or("")[..12]);
            println!("audit cheater : HTTP {c2} passed={} rel_l2={:.5} slashed={} inv_ok={}", v2["audit"]["passed"], v2["audit"]["rel_l2_drift"].as_f64().unwrap_or(0.0), v2["slash"]["slashed_um"], v2["invariants_ok"]);
            println!("route #2      : HTTP {c3} provider={} (auto-rerouted!)", v3["penumbra_routing"]["provider_id"]);
            println!("LP share price: {sp0:.6} -> {sp1:.6}");

            if c1 != 200
                || c2 != 200
                || c3 != 200
                || v2["audit"]["passed"] != false
                || v2["slash"]["slashed_um"].as_u64() != Some(MIN_PROVIDER_BOND_UM)
                || v2["invariants_ok"] != true
                || v3["penumbra_routing"]["provider_id"] != "gpu-honest-bf16"
                || !(sp1 > sp0)
            {
                return Err("modgrad-router self-test failed".into());
            }
            println!("SELF-TEST PASS");
        }
    }
    Ok(())
}
