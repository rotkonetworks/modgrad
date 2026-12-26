//! Pure-Rust HTTP/1.1 OpenRouter-style PropAMM compute router server (`std::net::TcpListener`).

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use serde_json::{json, Value};

use crate::crypto::{hex_encode, penumbra_blake3_hash, Hash32, SplitMix64};
use crate::propamm::{ProviderNode, RouterPool};
use crate::speed::{
    verify_speed_certificate, SpeedCertificate, SpeedChallenge, SpeedTier, SIMPLEX_SLOT_MS,
};
use crate::zoda::{
    audit_zoda_mlp_trace, generate_mlp_trace, PrecisionTier, SwiGluLayerWeights, ZodaConfig,
    ZodaShard,
};

#[derive(Clone)]
pub struct CommittedTrace {
    pub zoda_root: Hash32,
    pub shards: Vec<ZodaShard>,
    pub model_name: String,
    pub declared_tier: PrecisionTier,
}

pub struct RouterState {
    pub pool: RouterPool,
    pub model_layers: BTreeMap<String, Vec<SwiGluLayerWeights>>,
    pub latest_traces: BTreeMap<String, CommittedTrace>,
    pub zoda_cfg: ZodaConfig,
    pub rng: SplitMix64,
}

impl RouterState {
    pub fn new(spread_bps: u64, zoda_cfg: ZodaConfig) -> Self {
        Self {
            pool: RouterPool::new(spread_bps),
            model_layers: BTreeMap::new(),
            latest_traces: BTreeMap::new(),
            zoda_cfg,
            rng: SplitMix64(0xC0FFEE_B00B_20D4),
        }
    }

    /// Populate demo providers for `Qwen/Qwen3-8B`:
    /// - `gpu-honest-bf16`: honest BF16 provider (slightly pricier)
    /// - `gpu-cheater-q4`: claims BF16 at a lower price, secretly runs Q4_0 (caught by ZODA!)
    /// - `gpu-honest-fp8`: honest FP8 tier provider
    pub fn install_demo_providers(&mut self) -> Result<(), String> {
        use crate::propamm::{PropAmmQuote, MIN_PROVIDER_BOND_UM};

        let model_name = "Qwen/Qwen3-8B";
        let model_id = penumbra_blake3_hash(b"penumbra2-model-id", model_name.as_bytes());
        let layers: Vec<SwiGluLayerWeights> = (0..4)
            .map(|i| SwiGluLayerWeights::deterministic(0x1000 + i, 128, 384))
            .collect();
        self.model_layers.insert(model_name.to_string(), layers);

        self.pool.register_provider(
            ProviderNode {
                provider_id: "gpu-cheater-q4".into(),
                model_name: model_name.into(),
                model_id,
                quality_tier: PrecisionTier::Bf16, // claims BF16!
                endpoint: None,
                bond_um: MIN_PROVIDER_BOND_UM,
                quote: PropAmmQuote {
                    base_price_um: 800, // undercuts honest BF16!
                    slope_bps: 10_000,
                    capacity_tps: 100,
                    active_inflight: 0,
                },
                ewma_ttft_ms: 42.0,
                verified_tok_per_s: 0.0,
                verified_speed_tier: None,
                sla_target_ttft_ms: 150.0,
                sla_target_tps: 60.0,
                sla_penalty_bps: 2_500,
                served_requests: 0,
                served_units: 0,
                earned_um: 0,
                zoda_audits_passed: 0,
                slashed: false,
                simulate_actual_precision: PrecisionTier::Q4, // secretly Q4!
            },
            10_000,
        )?;
        self.pool.register_provider(
            ProviderNode {
                provider_id: "gpu-honest-bf16".into(),
                model_name: model_name.into(),
                model_id,
                quality_tier: PrecisionTier::Bf16,
                endpoint: None,
                bond_um: MIN_PROVIDER_BOND_UM,
                quote: PropAmmQuote {
                    base_price_um: 1_000,
                    slope_bps: 10_000,
                    capacity_tps: 100,
                    active_inflight: 0,
                },
                ewma_ttft_ms: 55.0,
                verified_tok_per_s: 0.0,
                verified_speed_tier: None,
                sla_target_ttft_ms: 200.0,
                sla_target_tps: 50.0,
                sla_penalty_bps: 2_000,
                served_requests: 0,
                served_units: 0,
                earned_um: 0,
                zoda_audits_passed: 0,
                slashed: false,
                simulate_actual_precision: PrecisionTier::Bf16,
            },
            10_000,
        )?;
        self.pool.register_provider(
            ProviderNode {
                provider_id: "gpu-honest-fp8".into(),
                model_name: model_name.into(),
                model_id,
                quality_tier: PrecisionTier::Fp8,
                endpoint: None,
                bond_um: MIN_PROVIDER_BOND_UM,
                quote: PropAmmQuote {
                    base_price_um: 600,
                    slope_bps: 8_000,
                    capacity_tps: 200,
                    active_inflight: 0,
                },
                ewma_ttft_ms: 35.0,
                verified_tok_per_s: 0.0,
                verified_speed_tier: None,
                sla_target_ttft_ms: 120.0,
                sla_target_tps: 80.0,
                sla_penalty_bps: 2_000,
                served_requests: 0,
                served_units: 0,
                earned_um: 0,
                zoda_audits_passed: 0,
                slashed: false,
                simulate_actual_precision: PrecisionTier::Fp8,
            },
            10_000,
        )?;
        self.pool.deposit_lp("genesis-lp", 50_000_000)?;
        self.pool.deposit_buyer("default-buyer", 5_000_000)?;
        Ok(())
    }
}

pub struct RouterHandle {
    pub addr: String,
    stop: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
}

impl RouterHandle {
    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        let _ = TcpStream::connect(&self.addr);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

impl Drop for RouterHandle {
    fn drop(&mut self) {
        self.stop();
    }
}

pub fn spawn_router(bind: &str, state: Arc<Mutex<RouterState>>) -> Result<RouterHandle, String> {
    let listener = TcpListener::bind(bind).map_err(|e| format!("bind {bind}: {e}"))?;
    listener
        .set_nonblocking(false)
        .map_err(|e| format!("listener config: {e}"))?;
    let addr = listener
        .local_addr()
        .map_err(|e| e.to_string())?
        .to_string();
    let stop = Arc::new(AtomicBool::new(false));
    let stop_c = stop.clone();

    let join = thread::spawn(move || {
        for incoming in listener.incoming() {
            if stop_c.load(Ordering::Relaxed) {
                break;
            }
            let Ok(mut stream) = incoming else { continue };
            let _ = stream.set_read_timeout(Some(Duration::from_secs(15)));
            let st = state.clone();
            thread::spawn(move || {
                let _ = handle_conn(&mut stream, &st);
            });
        }
    });

    Ok(RouterHandle {
        addr,
        stop,
        join: Some(join),
    })
}

fn read_http_request(stream: &mut TcpStream) -> Result<(String, String, Vec<u8>), String> {
    let mut buf = Vec::with_capacity(4096);
    let mut tmp = [0u8; 4096];
    let header_end;
    loop {
        let n = stream.read(&mut tmp).map_err(|e| e.to_string())?;
        if n == 0 {
            return Err("eof".into());
        }
        buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            header_end = pos + 4;
            break;
        }
        if buf.len() > 64 * 1024 {
            return Err("headers too large".into());
        }
    }
    let hdr_text = String::from_utf8_lossy(&buf[..header_end]);
    let mut lines = hdr_text.lines();
    let req_line = lines.next().unwrap_or("");
    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let path = parts.next().unwrap_or("").to_string();

    let mut content_len = 0usize;
    for l in lines {
        if let Some((k, v)) = l.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse().unwrap_or(0);
            }
        }
    }
    while buf.len() < header_end + content_len {
        let n = stream.read(&mut tmp).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&tmp[..n]);
    }
    let body = buf[header_end..(header_end + content_len).min(buf.len())].to_vec();
    Ok((method, path, body))
}

fn write_json(stream: &mut TcpStream, status: u16, reason: &str, val: &Value) {
    let body = serde_json::to_string(val).unwrap_or_else(|_| "{}".into());
    let resp = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(resp.as_bytes());
}

fn handle_conn(stream: &mut TcpStream, state: &Arc<Mutex<RouterState>>) -> Result<(), String> {
    let (method, path, body) = read_http_request(stream)?;
    let path_only = path.split('?').next().unwrap_or(&path);

    match (method.as_str(), path_only) {
        ("GET", "/health") => {
            write_json(stream, 200, "OK", &json!({ "ok": true, "router": "modgrad-router", "protocol": "penumbra2-propamm-zoda-v1" }));
        }
        ("GET", "/v1/models") => {
            let st = state.lock().unwrap();
            let mut models: Vec<Value> = st
                .model_layers
                .keys()
                .map(|m| json!({ "id": m, "object": "model", "owned_by": "penumbra-compute-propamm" }))
                .collect();
            if models.is_empty() {
                models.push(json!({ "id": "Qwen/Qwen3-8B", "object": "model" }));
            }
            write_json(stream, 200, "OK", &json!({ "object": "list", "data": models }));
        }
        ("GET", "/v1/router/quotes") => {
            let st = state.lock().unwrap();
            let quotes: Vec<Value> = st
                .pool
                .providers
                .values()
                .map(|p| {
                    json!({
                        "provider_id": p.provider_id,
                        "model_name": p.model_name,
                        "quality_tier": p.quality_tier.as_str(),
                        "base_price_um": p.quote.base_price_um,
                        "effective_price_um": p.quote.effective_price_um(),
                        "utilization_bps": p.quote.utilization_bps(),
                        "bond_um": p.bond_um,
                        "ewma_ttft_ms": p.ewma_ttft_ms,
                        "verified_tok_per_s": p.verified_tok_per_s,
                        "verified_speed_tier": p.verified_speed_tier.map(|t| t.as_str()),
                        "sla_target_ttft_ms": p.sla_target_ttft_ms,
                        "sla_target_tps": p.sla_target_tps,
                        "served_requests": p.served_requests,
                        "zoda_audits_passed": p.zoda_audits_passed,
                        "slashed": p.slashed,
                    })
                })
                .collect();
            write_json(stream, 200, "OK", &json!({ "quotes": quotes }));
        }
        ("GET", "/v1/router/pool") => {
            let st = state.lock().unwrap();
            let inv = st.pool.check_invariants();
            write_json(
                stream,
                200,
                "OK",
                &json!({
                    "spread_bps": st.pool.spread_bps,
                    "pool_cash_um": st.pool.pool_cash_um,
                    "lp_equity_um": st.pool.lp_equity_um,
                    "total_lp_shares": st.pool.total_lp_shares.to_string(),
                    "share_price": st.pool.share_price(),
                    "total_routed_requests": st.pool.total_routed_requests,
                    "total_spread_earned_um": st.pool.total_spread_earned_um,
                    "total_slashed_um": st.pool.total_slashed_um,
                    "auditor_bounties_um": st.pool.auditor_bounties_um,
                    "buyer_balances_um": st.pool.buyer_balances_um,
                    "invariants_ok": inv.is_ok(),
                    "invariant_error": inv.err(),
                }),
            );
        }
        ("POST", "/v1/router/lp/deposit") => {
            let v: Value = match serde_json::from_slice(&body) {
                Ok(v) => v,
                Err(e) => {
                    write_json(stream, 400, "Bad Request", &json!({ "error": e.to_string() }));
                    return Ok(());
                }
            };
            let lp_id = v["lp_id"].as_str().unwrap_or("lp");
            let amount = v["amount_um"].as_u64().unwrap_or(0);
            let mut st = state.lock().unwrap();
            match st.pool.deposit_lp(lp_id, amount) {
                Ok(shares) => write_json(
                    stream,
                    200,
                    "OK",
                    &json!({ "lp_id": lp_id, "shares_minted": shares.to_string(), "share_price": st.pool.share_price() }),
                ),
                Err(e) => write_json(stream, 400, "Bad Request", &json!({ "error": e })),
            }
        }
        ("POST", "/v1/router/lp/withdraw") => {
            let v: Value = match serde_json::from_slice(&body) {
                Ok(v) => v,
                Err(e) => {
                    write_json(stream, 400, "Bad Request", &json!({ "error": e.to_string() }));
                    return Ok(());
                }
            };
            let lp_id = v["lp_id"].as_str().unwrap_or("lp");
            let shares = v["shares"]
                .as_str()
                .and_then(|s| s.parse::<u128>().ok())
                .or_else(|| v["shares"].as_u64().map(|x| x as u128))
                .unwrap_or(0);
            let mut st = state.lock().unwrap();
            match st.pool.withdraw_lp(lp_id, shares) {
                Ok(out_um) => write_json(
                    stream,
                    200,
                    "OK",
                    &json!({ "lp_id": lp_id, "withdrawn_um": out_um, "share_price": st.pool.share_price() }),
                ),
                Err(e) => write_json(stream, 400, "Bad Request", &json!({ "error": e })),
            }
        }
        ("POST", "/v1/router/buyer/deposit") => {
            let v: Value = match serde_json::from_slice(&body) {
                Ok(v) => v,
                Err(e) => {
                    write_json(stream, 400, "Bad Request", &json!({ "error": e.to_string() }));
                    return Ok(());
                }
            };
            let buyer_id = v["buyer_id"].as_str().unwrap_or("default-buyer");
            let amount = v["amount_um"].as_u64().unwrap_or(0);
            let mut st = state.lock().unwrap();
            match st.pool.deposit_buyer(buyer_id, amount) {
                Ok(()) => write_json(
                    stream,
                    200,
                    "OK",
                    &json!({ "buyer_id": buyer_id, "balance_um": st.pool.buyer_balances_um.get(buyer_id).copied().unwrap_or(0) }),
                ),
                Err(e) => write_json(stream, 400, "Bad Request", &json!({ "error": e })),
            }
        }
        ("POST", "/v1/chat/completions") => {
            let v: Value = match serde_json::from_slice(&body) {
                Ok(v) => v,
                Err(e) => {
                    write_json(stream, 400, "Bad Request", &json!({ "error": e.to_string() }));
                    return Ok(());
                }
            };
            let model = v["model"].as_str().unwrap_or("Qwen/Qwen3-8B").to_string();
            let buyer_id = v["buyer_id"].as_str().unwrap_or("default-buyer").to_string();
            let min_tier = match v["quality_tier"].as_str() {
                Some(s) => match PrecisionTier::parse(s) {
                    Ok(t) => t,
                    Err(e) => {
                        write_json(stream, 400, "Bad Request", &json!({ "error": e }));
                        return Ok(());
                    }
                },
                None => PrecisionTier::Bf16,
            };
            let min_speed = match v["min_speed_tier"].as_str() {
                Some(s) => match SpeedTier::parse(s) {
                    Ok(t) => Some(t),
                    Err(e) => {
                        write_json(stream, 400, "Bad Request", &json!({ "error": e }));
                        return Ok(());
                    }
                },
                None => None,
            };
            let observed_ttft_ms = v["observed_ttft_ms"].as_f64();
            let observed_tok_per_s = v["observed_tok_per_s"].as_f64();
            let units = v["units"].as_u64().unwrap_or(1);

            let mut st = state.lock().unwrap();
            let provider_id = match st.pool.select_best_provider_with_speed(&model, min_tier, min_speed) {
                Ok(id) => id,
                Err(e) => {
                    write_json(stream, 503, "Service Unavailable", &json!({ "error": e }));
                    return Ok(());
                }
            };
            let p = st.pool.providers[&provider_id].clone();
            let layers = st.model_layers.get(&p.model_name).cloned().unwrap_or_default();
            let session_id = st.rng.next_hash32();
            let seed = st.rng.next_u64();
            let batch = generate_mlp_trace(
                p.model_id,
                session_id,
                &layers,
                2,
                p.simulate_actual_precision,
                seed,
            );
            let encoded = match batch.commit_zoda(st.zoda_cfg) {
                Ok(e) => e,
                Err(e) => {
                    write_json(stream, 500, "Internal Server Error", &json!({ "error": e }));
                    return Ok(());
                }
            };
            let receipt = match st.pool.route_and_settle_with_sla(
                &buyer_id,
                &model,
                min_tier,
                min_speed,
                units,
                &encoded.zoda_root,
                encoded.config.k,
                encoded.config.n,
                observed_ttft_ms,
                observed_tok_per_s,
            ) {
                Ok(r) => r,
                Err(e) => {
                    write_json(stream, 402, "Payment Required", &json!({ "error": e }));
                    return Ok(());
                }
            };
            st.latest_traces.insert(
                provider_id.clone(),
                CommittedTrace {
                    zoda_root: encoded.zoda_root,
                    shards: encoded.shards,
                    model_name: p.model_name,
                    declared_tier: p.quality_tier,
                },
            );

            write_json(
                stream,
                200,
                "OK",
                &json!({
                    "id": format!("chatcmpl-{}", hex_encode(&session_id[..8])),
                    "object": "chat.completion",
                    "model": receipt.model_name,
                    "choices": [{
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": format!("Served by {} ({}) with ZODA root 0x{}..", receipt.provider_id, receipt.quality_tier.as_str(), &receipt.zoda_root_hex[..12])
                        },
                        "finish_reason": "stop"
                    }],
                    "penumbra_routing": receipt,
                }),
            );
        }
        ("POST", "/v1/router/audit") => {
            let v: Value = match serde_json::from_slice(&body) {
                Ok(v) => v,
                Err(e) => {
                    write_json(stream, 400, "Bad Request", &json!({ "error": e.to_string() }));
                    return Ok(());
                }
            };
            let provider_id = v["provider_id"].as_str().unwrap_or("");
            let auditor_id = v["auditor_id"].as_str().unwrap_or("auditor-1");
            let slash_bps = v["slash_bps"].as_u64().unwrap_or(10_000);

            let mut st = state.lock().unwrap();
            let Some(trace) = st.latest_traces.get(provider_id).cloned() else {
                write_json(stream, 404, "Not Found", &json!({ "error": format!("no committed ZODA trace for `{provider_id}`") }));
                return Ok(());
            };
            let Some(layers) = st.model_layers.get(&trace.model_name).cloned() else {
                write_json(stream, 404, "Not Found", &json!({ "error": "missing layer weights" }));
                return Ok(());
            };
            let sample_seed = st.rng.next_hash32();
            // Sample `k` shards (e.g. indices 0, 2, 4 or first k) as a light auditor would.
            let k = trace.shards.first().map(|s| s.k).unwrap_or(1);
            let sampled: Vec<ZodaShard> = trace.shards.iter().step_by(2).take(k).cloned().collect();
            let use_shards = if sampled.len() == k {
                sampled
            } else {
                trace.shards[..k.min(trace.shards.len())].to_vec()
            };
            let report = match audit_zoda_mlp_trace(
                &trace.zoda_root,
                &use_shards,
                &layers,
                trace.declared_tier,
                &sample_seed,
            ) {
                Ok(r) => r,
                Err(e) => {
                    write_json(stream, 500, "Internal Server Error", &json!({ "error": e }));
                    return Ok(());
                }
            };
            let slash = if report.passed {
                st.pool.record_zoda_pass(provider_id);
                None
            } else {
                st.pool
                    .apply_zoda_slash(provider_id, auditor_id, &report, slash_bps)
                    .ok()
            };
            write_json(
                stream,
                200,
                "OK",
                &json!({
                    "audit": report,
                    "slash": slash,
                    "share_price": st.pool.share_price(),
                    "invariants_ok": st.pool.check_invariants().is_ok(),
                }),
            );
        }
        ("POST", "/v1/router/speed-attest") => {
            let v: Value = match serde_json::from_slice(&body) {
                Ok(v) => v,
                Err(e) => {
                    write_json(stream, 400, "Bad Request", &json!({ "error": e.to_string() }));
                    return Ok(());
                }
            };
            let provider_id = v["provider_id"].as_str().unwrap_or("");
            let auditor_id = v["auditor_id"].as_str().unwrap_or("auditor-1");
            let start_slot = v["start_slot"].as_u64().unwrap_or(1_000);
            let end_slot = v["end_slot"].as_u64().unwrap_or(start_slot + 3);
            let tokens_generated = v["tokens_generated"].as_u64().unwrap_or(512) as u32;
            let slash_bps = v["slash_bps"].as_u64().unwrap_or(10_000);

            let mut st = state.lock().unwrap();
            let Some(p) = st.pool.providers.get(provider_id).cloned() else {
                write_json(stream, 404, "Not Found", &json!({ "error": format!("unknown provider `{provider_id}`") }));
                return Ok(());
            };
            let Some(layers) = st.model_layers.get(&p.model_name).cloned() else {
                write_json(stream, 404, "Not Found", &json!({ "error": "missing layer weights" }));
                return Ok(());
            };

            let start_block_hash = penumbra_blake3_hash(
                b"penumbra2-simplex-block",
                &start_slot.to_le_bytes(),
            );
            let challenge = SpeedChallenge::derive(
                start_slot,
                start_block_hash,
                p.model_id,
                tokens_generated,
            );
            let seed = st.rng.next_u64();
            let batch = generate_mlp_trace(
                p.model_id,
                challenge.prompt_seed,
                &layers,
                2,
                p.simulate_actual_precision,
                seed,
            );
            let encoded = match batch.commit_zoda(st.zoda_cfg) {
                Ok(e) => e,
                Err(e) => {
                    write_json(stream, 500, "Internal Server Error", &json!({ "error": e }));
                    return Ok(());
                }
            };
            let k = encoded.config.k;
            let sampled: Vec<ZodaShard> = encoded.shards.iter().step_by(2).take(k).cloned().collect();
            let use_shards = if sampled.len() == k {
                sampled
            } else {
                encoded.shards[..k].to_vec()
            };
            let cert = SpeedCertificate {
                provider_id: p.provider_id.clone(),
                model_id: p.model_id,
                declared_tier: p.quality_tier,
                start_slot,
                start_block_hash,
                end_slot,
                tokens_generated,
                prompt_seed: challenge.prompt_seed,
                zoda_root: encoded.zoda_root,
                slot_ms: SIMPLEX_SLOT_MS,
            };
            let sample_seed = st.rng.next_hash32();
            let att = match verify_speed_certificate(&cert, &use_shards, &layers, &sample_seed) {
                Ok(a) => a,
                Err(e) => {
                    write_json(stream, 400, "Bad Request", &json!({ "error": e }));
                    return Ok(());
                }
            };
            let slash = match st.pool.record_speed_attestation(&att, auditor_id, slash_bps) {
                Ok(s) => s,
                Err(e) => {
                    write_json(stream, 400, "Bad Request", &json!({ "error": e }));
                    return Ok(());
                }
            };
            write_json(
                stream,
                200,
                "OK",
                &json!({
                    "attestation": att,
                    "slash": slash,
                    "share_price": st.pool.share_price(),
                    "invariants_ok": st.pool.check_invariants().is_ok(),
                }),
            );
        }
        _ => {
            write_json(stream, 404, "Not Found", &json!({ "error": "not found" }));
        }
    }
    Ok(())
}
