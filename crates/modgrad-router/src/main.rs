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
use modgrad_router::speed::{
    verify_speed_certificate, SpeedCertificate, SpeedChallenge, SIMPLEX_SLOT_MS,
};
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
    /// Demonstrate Simplex-slot-anchored Proof-of-Throughput + ZODA verification & replay defense.
    SpeedDemo {
        #[arg(long, default_value_t = 4)]
        layers: usize,
        #[arg(long, default_value_t = 128)]
        hidden: usize,
        #[arg(long, default_value_t = 384)]
        intermediate: usize,
    },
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
        Cmd::SpeedDemo {
            layers,
            hidden,
            intermediate,
        } => {
            let model_id = penumbra_blake3_hash(b"penumbra2-model-id", b"Qwen/Qwen3-8B");
            let ws: Vec<SwiGluLayerWeights> = (0..layers)
                .map(|i| SwiGluLayerWeights::deterministic(0x6000 + i as u64, hidden, intermediate))
                .collect();
            let cfg = ZodaConfig::validators_7();
            let mut rng = SplitMix64(0x5933_D00D_2026);
            let sample_seed = rng.next_hash32();
            let block_hash = penumbra_blake3_hash(b"penumbra2-simplex-block", &1000u64.to_le_bytes());

            println!(
                "Simplex-Slot Proof-of-Throughput + ZODA Demo (slot=2.0s, {layers} layers, k=3/n=7)\n"
            );
            println!(
                "{:<28} {:>8} {:>7} {:>9} {:>10}  {}",
                "SCENARIO", "TOKENS", "SLOTS", "TOK/S", "REL_L2", "VERDICT"
            );

            for (label, tokens, end_slot, actual, declared, replay) in [
                ("Honest BF16 Turbo", 512u32, 1003u64, PrecisionTier::Bf16, PrecisionTier::Bf16, false),
                ("Honest BF16 Economy", 160u32, 1004u64, PrecisionTier::Bf16, PrecisionTier::Bf16, false),
                ("Q4-as-BF16 Cheat (256 t/s)", 512u32, 1001u64, PrecisionTier::Q4, PrecisionTier::Bf16, false),
                ("Precomputed Replay Attack", 512u32, 1001u64, PrecisionTier::Bf16, PrecisionTier::Bf16, true),
            ] {
                let ch = SpeedChallenge::derive(1000, block_hash, model_id, tokens);
                let session_id = if replay { [0xAAu8; 32] } else { ch.prompt_seed };
                let batch = generate_mlp_trace(model_id, session_id, &ws, 2, actual, 0x999);
                let enc = batch.commit_zoda(cfg)?;
                let sampled = vec![enc.shards[0].clone(), enc.shards[2].clone(), enc.shards[4].clone()];
                let cert = SpeedCertificate {
                    provider_id: "demo-gpu".into(),
                    model_id,
                    declared_tier: declared,
                    start_slot: 1000,
                    start_block_hash: block_hash,
                    end_slot,
                    tokens_generated: tokens,
                    prompt_seed: ch.prompt_seed,
                    zoda_root: enc.zoda_root,
                    slot_ms: SIMPLEX_SLOT_MS,
                };
                match verify_speed_certificate(&cert, &sampled, &ws, &sample_seed) {
                    Ok(att) => {
                        let verdict = if att.valid {
                            format!(
                                "VERIFIED {}",
                                att.speed_tier.map(|t| t.as_str()).unwrap_or("unranked")
                            )
                        } else {
                            "ZODA SLASH!".to_string()
                        };
                        println!(
                            "{:<28} {:>8} {:>7} {:>9.1} {:>10.5}  {}",
                            label,
                            tokens,
                            end_slot - 1000,
                            att.proven_tok_per_s,
                            att.zoda_audit.rel_l2_drift,
                            verdict
                        );
                    }
                    Err(e) => {
                        println!(
                            "{:<28} {:>8} {:>7} {:>9.1} {:>10}  REJECTED ({})",
                            label,
                            tokens,
                            end_slot - 1000,
                            cert.proven_tok_per_s(),
                            "-",
                            e
                        );
                    }
                }
            }
        }
        Cmd::SelfTest => {
            let mut st = RouterState::new(150, ZodaConfig::validators_7());
            st.install_demo_providers()?;
            let mut srv = spawn_router("127.0.0.1:0", Arc::new(Mutex::new(st)))?;

            let (_, pb0) = http_req(&srv.addr, "GET /v1/router/pool HTTP/1.1\r\nHost: localhost\r\n\r\n")?;
            let p0: Value = serde_json::from_str(&pb0).map_err(|e| e.to_string())?;
            let sp0 = p0["share_price"].as_f64().unwrap_or(1.0);

            // 1. Honest BF16 earns Turbo badge via Simplex-slot proof (512 tok / 3 slots = 85.3 tok/s)
            let attest_honest = serde_json::to_string(&json!({
                "provider_id": "gpu-honest-bf16",
                "start_slot": 1000,
                "end_slot": 1003,
                "tokens_generated": 512,
                "auditor_id": "auditor-1"
            }))
            .unwrap();
            let (ca1, ba1) = http_req(
                &srv.addr,
                &format!("POST /v1/router/speed-attest HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{attest_honest}", attest_honest.len()),
            )?;
            let va1: Value = serde_json::from_str(&ba1).map_err(|e| e.to_string())?;

            // 2. Cheater Q4 attempts speed proof (claims 256 tok/s BF16) -> ZODA slashes bond!
            let attest_cheat = serde_json::to_string(&json!({
                "provider_id": "gpu-cheater-q4",
                "start_slot": 1000,
                "end_slot": 1001,
                "tokens_generated": 512,
                "auditor_id": "auditor-1"
            }))
            .unwrap();
            let (ca2, ba2) = http_req(
                &srv.addr,
                &format!("POST /v1/router/speed-attest HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{attest_cheat}", attest_cheat.len()),
            )?;
            let va2: Value = serde_json::from_str(&ba2).map_err(|e| e.to_string())?;

            // 3. Buyer requests bf16 + turbo + simulates slow TTFT to trigger SLA discount!
            let chat = serde_json::to_string(&json!({
                "model": "Qwen/Qwen3-8B",
                "quality_tier": "bf16",
                "min_speed_tier": "turbo",
                "buyer_id": "default-buyer",
                "units": 5,
                "observed_ttft_ms": 350.0,
                "observed_tok_per_s": 85.0,
                "messages": [{ "role": "user", "content": "hello propamm" }]
            }))
            .unwrap();
            let (c1, b1) = http_req(
                &srv.addr,
                &format!("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{chat}", chat.len()),
            )?;
            let v1: Value = serde_json::from_str(&b1).map_err(|e| e.to_string())?;

            let (_, pb1) = http_req(&srv.addr, "GET /v1/router/pool HTTP/1.1\r\nHost: localhost\r\n\r\n")?;
            let p1: Value = serde_json::from_str(&pb1).map_err(|e| e.to_string())?;
            let sp1 = p1["share_price"].as_f64().unwrap_or(1.0);
            let inv_ok = p1["invariants_ok"].as_bool().unwrap_or(false);
            srv.stop();

            println!(
                "speed attest honest : HTTP {ca1} tier={} tps={:.1}",
                va1["attestation"]["speed_tier"],
                va1["attestation"]["proven_tok_per_s"].as_f64().unwrap_or(0.0)
            );
            println!(
                "speed attest cheater: HTTP {ca2} valid={} rel_l2={:.5} slashed={}",
                va2["attestation"]["valid"],
                va2["attestation"]["zoda_audit"]["rel_l2_drift"].as_f64().unwrap_or(0.0),
                va2["slash"]["slashed_um"]
            );
            println!(
                "route turbo+SLA     : HTTP {c1} provider={} speed={} sla_met={} discount={}",
                v1["penumbra_routing"]["provider_id"],
                v1["penumbra_routing"]["verified_speed_tier"],
                v1["penumbra_routing"]["sla_met"],
                v1["penumbra_routing"]["sla_discount_um"]
            );
            println!("LP share price      : {sp0:.6} -> {sp1:.6} (inv_ok={inv_ok})");

            if ca1 != 200
                || ca2 != 200
                || c1 != 200
                || va1["attestation"]["speed_tier"] != "turbo"
                || va2["attestation"]["valid"] != false
                || va2["slash"]["slashed_um"].as_u64() != Some(MIN_PROVIDER_BOND_UM)
                || v1["penumbra_routing"]["provider_id"] != "gpu-honest-bf16"
                || v1["penumbra_routing"]["sla_met"] != false
                || v1["penumbra_routing"]["sla_discount_um"].as_u64().unwrap_or(0) == 0
                || !inv_ok
                || !(sp1 > sp0)
            {
                return Err("modgrad-router self-test failed".into());
            }
            println!("SELF-TEST PASS");
        }
    }
    Ok(())
}
