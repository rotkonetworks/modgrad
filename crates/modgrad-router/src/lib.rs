//! Penumbra-2-compatible OpenRouter PropAMM aggregator, DeFi compute liquidity pool,
//! post-quantum PayWord hash-chain settlement, and ZODA `GF(2^32)` 1-layer MLP quality auditor.

pub mod crypto;
pub mod propamm;
pub mod server;
pub mod speed;
pub mod zoda;

#[cfg(test)]
mod tests {
    use std::io::{Read, Write};
    use std::net::TcpStream;
    use std::sync::{Arc, Mutex};

    use serde_json::{json, Value};

    use crate::crypto::{penumbra_blake3_hash, verify_payword, PayWordChannel, SplitMix64};
    use crate::propamm::{PropAmmQuote, ProviderNode, RouterPool, MIN_PROVIDER_BOND_UM};
    use crate::server::{spawn_router, RouterState};
    use crate::zoda::{
        audit_zoda_mlp_trace, encode_block_da, generate_mlp_trace, reconstruct_block_da,
        verify_shard, PrecisionTier, SwiGluLayerWeights, ZodaConfig,
    };

    #[test]
    fn payword_chain_and_channel_monotonicity() {
        let mut rng = SplitMix64(42);
        let seed = rng.next_hash32();
        let mut holder = PayWordChannel::open("gpu-1", 100, 1_000, seed);
        let mut provider = holder.clone();

        let (u1, tok1) = holder.mint_payment(5).unwrap();
        assert_eq!(u1, 5);
        assert!(verify_payword(&holder.hash_root, &tok1, 5));
        assert!(!verify_payword(&holder.hash_root, &tok1, 6));
        assert_eq!(provider.verify_and_advance(u1, &tok1).unwrap(), 5);

        // Replay must be rejected.
        assert!(provider.verify_and_advance(u1, &tok1).is_err());

        // Cumulative advance works.
        let (u2, tok2) = holder.mint_payment(7).unwrap();
        assert_eq!(u2, 12);
        assert_eq!(provider.verify_and_advance(u2, &tok2).unwrap(), 7);
        assert_eq!(holder.remaining_credits(), 88);
    }

    #[test]
    fn zoda_gf32_encode_verify_reconstruct_and_tamper_rejection() {
        let payload: Vec<u8> = (0..5000u32).map(|i| (i * 37 + 13) as u8).collect();
        let cfg = ZodaConfig::validators_7();
        let enc = encode_block_da(&payload, cfg).unwrap();
        assert_eq!(enc.shards.len(), 7);

        for s in &enc.shards {
            assert!(verify_shard(&enc.zoda_root, s));
        }

        // Reconstruct from 3 arbitrary non-systematic parity/mixed shards (1, 4, 6).
        let subset = vec![
            enc.shards[1].clone(),
            enc.shards[4].clone(),
            enc.shards[6].clone(),
        ];
        let rec = reconstruct_block_da(&enc.zoda_root, &subset).unwrap();
        assert_eq!(rec, payload);

        // Tampered shard must be rejected.
        let mut bad = enc.shards[1].clone();
        bad.words[0] ^= 0xDEAD_BEEF;
        assert!(!verify_shard(&enc.zoda_root, &bad));
        let bad_subset = vec![bad, enc.shards[4].clone(), enc.shards[6].clone()];
        assert!(reconstruct_block_da(&enc.zoda_root, &bad_subset).is_err());
    }

    #[test]
    fn zoda_single_layer_mlp_catches_q4_and_passes_bf16() {
        let model_id = penumbra_blake3_hash(b"test-model", b"Qwen/Qwen3-8B");
        let sess_id = [7u8; 32];
        let layers: Vec<SwiGluLayerWeights> = (0..4)
            .map(|i| SwiGluLayerWeights::deterministic(0xABC0 + i, 128, 384))
            .collect();
        let cfg = ZodaConfig::validators_7();
        let sample_seed = [0x11u8; 32];

        // Honest BF16 passes BF16 tier.
        let b_bf16 = generate_mlp_trace(model_id, sess_id, &layers, 2, PrecisionTier::Bf16, 100);
        let e_bf16 = b_bf16.commit_zoda(cfg).unwrap();
        let r_bf16 = audit_zoda_mlp_trace(
            &e_bf16.zoda_root,
            &[e_bf16.shards[0].clone(), e_bf16.shards[3].clone(), e_bf16.shards[5].clone()],
            &layers,
            PrecisionTier::Bf16,
            &sample_seed,
        )
        .unwrap();
        assert!(r_bf16.passed, "honest bf16 failed: {:?}", r_bf16);
        assert!(r_bf16.rel_l2_drift < 0.005, "bf16 drift={}", r_bf16.rel_l2_drift);

        // Honest FP8 passes FP8 tier, fails BF16 tier.
        let b_fp8 = generate_mlp_trace(model_id, sess_id, &layers, 2, PrecisionTier::Fp8, 100);
        let e_fp8 = b_fp8.commit_zoda(cfg).unwrap();
        let s_fp8 = [e_fp8.shards[1].clone(), e_fp8.shards[2].clone(), e_fp8.shards[6].clone()];
        let r_fp8_ok = audit_zoda_mlp_trace(&e_fp8.zoda_root, &s_fp8, &layers, PrecisionTier::Fp8, &sample_seed).unwrap();
        let r_fp8_bad = audit_zoda_mlp_trace(&e_fp8.zoda_root, &s_fp8, &layers, PrecisionTier::Bf16, &sample_seed).unwrap();
        assert!(r_fp8_ok.passed, "honest fp8 failed fp8 tier: {:?}", r_fp8_ok);
        assert!(!r_fp8_bad.passed, "fp8 falsely passed bf16 tier: {:?}", r_fp8_bad);

        // Cheating Q4-as-BF16 is caught immediately!
        let b_q4 = generate_mlp_trace(model_id, sess_id, &layers, 2, PrecisionTier::Q4, 100);
        let e_q4 = b_q4.commit_zoda(cfg).unwrap();
        let s_q4 = [e_q4.shards[2].clone(), e_q4.shards[4].clone(), e_q4.shards[6].clone()];
        let r_q4_cheat = audit_zoda_mlp_trace(&e_q4.zoda_root, &s_q4, &layers, PrecisionTier::Bf16, &sample_seed).unwrap();
        let r_q4_honest = audit_zoda_mlp_trace(&e_q4.zoda_root, &s_q4, &layers, PrecisionTier::Q4, &sample_seed).unwrap();
        assert!(!r_q4_cheat.passed, "q4 cheat escaped bf16 audit: {:?}", r_q4_cheat);
        assert!(r_q4_honest.passed, "honest q4 failed q4 tier: {:?}", r_q4_honest);
    }

    #[test]
    fn propamm_router_pool_spread_lp_yield_slash_and_invariants() {
        let mut pool = RouterPool::new(150); // 1.5% spread
        let lp_shares = pool.deposit_lp("lp-alice", 10_000_000).unwrap();
        assert_eq!(lp_shares, 10_000_000);
        pool.deposit_buyer("buyer-bob", 1_000_000).unwrap();

        let model_id = [1u8; 32];
        pool.register_provider(
            ProviderNode {
                provider_id: "cheap-cheat".into(),
                model_name: "Qwen/Qwen3-8B".into(),
                model_id,
                quality_tier: PrecisionTier::Bf16,
                endpoint: None,
                bond_um: MIN_PROVIDER_BOND_UM,
                quote: PropAmmQuote { base_price_um: 800, slope_bps: 10_000, capacity_tps: 10, active_inflight: 0 },
                ewma_ttft_ms: 40.0,
                verified_tok_per_s: 0.0,
                verified_speed_tier: None,
                sla_target_ttft_ms: 150.0,
                sla_target_tps: 50.0,
                sla_penalty_bps: 2_000,
                served_requests: 0,
                served_units: 0,
                earned_um: 0,
                zoda_audits_passed: 0,
                slashed: false,
                simulate_actual_precision: PrecisionTier::Q4,
            },
            100,
        )
        .unwrap();
        pool.register_provider(
            ProviderNode {
                provider_id: "honest-bf16".into(),
                model_name: "Qwen/Qwen3-8B".into(),
                model_id,
                quality_tier: PrecisionTier::Bf16,
                endpoint: None,
                bond_um: MIN_PROVIDER_BOND_UM,
                quote: PropAmmQuote { base_price_um: 1_000, slope_bps: 10_000, capacity_tps: 10, active_inflight: 0 },
                ewma_ttft_ms: 50.0,
                verified_tok_per_s: 0.0,
                verified_speed_tier: None,
                sla_target_ttft_ms: 150.0,
                sla_target_tps: 50.0,
                sla_penalty_bps: 2_000,
                served_requests: 0,
                served_units: 0,
                earned_um: 0,
                zoda_audits_passed: 0,
                slashed: false,
                simulate_actual_precision: PrecisionTier::Bf16,
            },
            100,
        )
        .unwrap();

        // First route goes to cheaper provider; utilization curve raises its price on subsequent routes!
        let r1 = pool.route_and_settle_unit("buyer-bob", "Qwen/Qwen3-8B", PrecisionTier::Bf16, 4, &[2u8; 32], 3, 7).unwrap();
        assert_eq!(r1.provider_id, "cheap-cheat");
        assert!(pool.providers["cheap-cheat"].quote.effective_price_um() > 1_000);
        // Next route automatically shifts to honest-bf16 because PropAMM surge pushed cheap-cheat above 1000!
        let r2 = pool.route_and_settle_unit("buyer-bob", "Qwen/Qwen3-8B", PrecisionTier::Bf16, 1, &[3u8; 32], 3, 7).unwrap();
        assert_eq!(r2.provider_id, "honest-bf16");
        pool.check_invariants().unwrap();

        // Simulated failed ZODA audit slashes cheap-cheat and boosts LP share price!
        let sp_before = pool.share_price();
        let fake_fail = crate::zoda::ZodaAuditReport {
            zoda_root: [2u8; 32],
            batch_session_id: [0u8; 32],
            shards_verified: 3,
            sampled_layer: 1,
            sampled_token: 0,
            declared_tier: PrecisionTier::Bf16,
            rel_l2_drift: 0.14,
            max_abs_err: 0.25,
            max_allowed_eps: 0.015,
            passed: false,
        };
        let slash = pool.apply_zoda_slash("cheap-cheat", "auditor-7", &fake_fail, 10_000).unwrap();
        assert_eq!(slash.slashed_um, MIN_PROVIDER_BOND_UM);
        assert_eq!(slash.auditor_bounty_um, MIN_PROVIDER_BOND_UM / 5);
        assert!(pool.share_price() > sp_before);
        pool.check_invariants().unwrap();

        let out = pool.withdraw_lp("lp-alice", lp_shares).unwrap();
        assert!(out > 10_000_000);
        pool.check_invariants().unwrap();
    }

    fn http_req(addr: &str, raw: &str) -> (u16, String) {
        let mut s = TcpStream::connect(addr).unwrap();
        s.write_all(raw.as_bytes()).unwrap();
        let mut out = String::new();
        s.read_to_string(&mut out).unwrap();
        let code = out
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|c| c.parse().ok())
            .unwrap_or(0);
        let body = out.split_once("\r\n\r\n").map(|(_, b)| b.to_string()).unwrap_or_default();
        (code, body)
    }

    #[test]
    fn http_router_end_to_end_chat_and_audit_slash() {
        let mut st = RouterState::new(150, ZodaConfig::validators_7());
        st.install_demo_providers().unwrap();
        let mut srv = spawn_router("127.0.0.1:0", Arc::new(Mutex::new(st))).unwrap();

        let (c, _) = http_req(&srv.addr, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert_eq!(c, 200);

        let chat = serde_json::to_string(&json!({
            "model": "Qwen/Qwen3-8B",
            "quality_tier": "bf16",
            "buyer_id": "default-buyer",
            "units": 2,
            "messages": [{ "role": "user", "content": "hi" }]
        }))
        .unwrap();
        let (c, b) = http_req(
            &srv.addr,
            &format!("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{chat}", chat.len()),
        );
        assert_eq!(c, 200, "body={b}");
        let v: Value = serde_json::from_str(&b).unwrap();
        assert_eq!(v["penumbra_routing"]["provider_id"], "gpu-cheater-q4");

        // Audit catches and slashes gpu-cheater-q4!
        let audit_body = serde_json::to_string(&json!({ "provider_id": "gpu-cheater-q4", "auditor_id": "auditor-1" })).unwrap();
        let (c, ab) = http_req(
            &srv.addr,
            &format!("POST /v1/router/audit HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{audit_body}", audit_body.len()),
        );
        assert_eq!(c, 200, "body={ab}");
        let av: Value = serde_json::from_str(&ab).unwrap();
        assert_eq!(av["audit"]["passed"], false);
        assert_eq!(av["invariants_ok"], true);
        assert!(av["slash"]["slashed_um"].as_u64().unwrap() == MIN_PROVIDER_BOND_UM);

        // Next BF16 request automatically routes to honest provider!
        let (c2, b2) = http_req(
            &srv.addr,
            &format!("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{chat}", chat.len()),
        );
        assert_eq!(c2, 200);
        let v2: Value = serde_json::from_str(&b2).unwrap();
        assert_eq!(v2["penumbra_routing"]["provider_id"], "gpu-honest-bf16");

        srv.stop();
    }

    #[test]
    fn speed_certificate_simplex_slots_replay_and_q4_cheat_slash() {
        use crate::speed::{
            verify_speed_certificate, SpeedCertificate, SpeedChallenge, SpeedTier, SIMPLEX_SLOT_MS,
        };

        let model_id = penumbra_blake3_hash(b"penumbra2-model-id", b"Qwen/Qwen3-8B");
        let block_hash = penumbra_blake3_hash(b"penumbra2-simplex-block", &1000u64.to_le_bytes());
        let layers: Vec<SwiGluLayerWeights> = (0..4)
            .map(|i| SwiGluLayerWeights::deterministic(0x7000 + i, 128, 384))
            .collect();
        let cfg = ZodaConfig::validators_7();
        let sample_seed = [0x33u8; 32];

        // 1. Honest BF16 Turbo: 512 tokens in 3 Simplex slots (6s) = 85.33 tok/s.
        let ch = SpeedChallenge::derive(1000, block_hash, model_id, 512);
        let b_ok = generate_mlp_trace(model_id, ch.prompt_seed, &layers, 2, PrecisionTier::Bf16, 42);
        let e_ok = b_ok.commit_zoda(cfg).unwrap();
        let s_ok = [e_ok.shards[0].clone(), e_ok.shards[2].clone(), e_ok.shards[4].clone()];
        let c_ok = SpeedCertificate {
            provider_id: "bf16-turbo".into(),
            model_id,
            declared_tier: PrecisionTier::Bf16,
            start_slot: 1000,
            start_block_hash: block_hash,
            end_slot: 1003,
            tokens_generated: 512,
            prompt_seed: ch.prompt_seed,
            zoda_root: e_ok.zoda_root,
            slot_ms: SIMPLEX_SLOT_MS,
        };
        let att_ok = verify_speed_certificate(&c_ok, &s_ok, &layers, &sample_seed).unwrap();
        assert!(att_ok.valid);
        assert_eq!(att_ok.speed_tier, Some(SpeedTier::Turbo));
        assert!(att_ok.proven_tok_per_s > 85.0);

        // 2. Replay attack with wrong session_id must be rejected!
        let b_replay = generate_mlp_trace(model_id, [0x99u8; 32], &layers, 2, PrecisionTier::Bf16, 42);
        let e_replay = b_replay.commit_zoda(cfg).unwrap();
        let s_replay = [e_replay.shards[0].clone(), e_replay.shards[2].clone(), e_replay.shards[4].clone()];
        let c_replay = SpeedCertificate { zoda_root: e_replay.zoda_root, ..c_ok.clone() };
        assert!(verify_speed_certificate(&c_replay, &s_replay, &layers, &sample_seed).is_err());

        // 3. Q4 cheating on BF16 speed challenge must fail ZODA audit!
        let b_q4 = generate_mlp_trace(model_id, ch.prompt_seed, &layers, 2, PrecisionTier::Q4, 42);
        let e_q4 = b_q4.commit_zoda(cfg).unwrap();
        let s_q4 = [e_q4.shards[1].clone(), e_q4.shards[3].clone(), e_q4.shards[5].clone()];
        let c_q4 = SpeedCertificate {
            provider_id: "q4-cheat".into(),
            end_slot: 1001,
            zoda_root: e_q4.zoda_root,
            ..c_ok
        };
        let att_q4 = verify_speed_certificate(&c_q4, &s_q4, &layers, &sample_seed).unwrap();
        assert!(!att_q4.valid);
        assert_eq!(att_q4.speed_tier, None);
    }

    #[test]
    fn propamm_speed_tier_routing_and_sla_discount() {
        use crate::speed::{SpeedTier, VerifiedSpeedAttestation};

        let mut pool = RouterPool::new(150);
        pool.deposit_lp("lp-1", 10_000_000).unwrap();
        pool.deposit_buyer("buyer-1", 1_000_000).unwrap();
        let model_id = [5u8; 32];

        pool.register_provider(
            ProviderNode {
                provider_id: "slow-cheap".into(),
                model_name: "Qwen/Qwen3-8B".into(),
                model_id,
                quality_tier: PrecisionTier::Bf16,
                endpoint: None,
                bond_um: MIN_PROVIDER_BOND_UM,
                quote: PropAmmQuote { base_price_um: 500, slope_bps: 10_000, capacity_tps: 100, active_inflight: 0 },
                ewma_ttft_ms: 90.0,
                verified_tok_per_s: 20.0,
                verified_speed_tier: Some(SpeedTier::Economy),
                sla_target_ttft_ms: 200.0,
                sla_target_tps: 15.0,
                sla_penalty_bps: 2_000,
                served_requests: 0,
                served_units: 0,
                earned_um: 0,
                zoda_audits_passed: 1,
                slashed: false,
                simulate_actual_precision: PrecisionTier::Bf16,
            },
            100,
        )
        .unwrap();
        pool.register_provider(
            ProviderNode {
                provider_id: "turbo-node".into(),
                model_name: "Qwen/Qwen3-8B".into(),
                model_id,
                quality_tier: PrecisionTier::Bf16,
                endpoint: None,
                bond_um: MIN_PROVIDER_BOND_UM,
                quote: PropAmmQuote { base_price_um: 1_000, slope_bps: 10_000, capacity_tps: 100, active_inflight: 0 },
                ewma_ttft_ms: 40.0,
                verified_tok_per_s: 0.0,
                verified_speed_tier: None,
                sla_target_ttft_ms: 150.0,
                sla_target_tps: 80.0,
                sla_penalty_bps: 2_500,
                served_requests: 0,
                served_units: 0,
                earned_um: 0,
                zoda_audits_passed: 0,
                slashed: false,
                simulate_actual_precision: PrecisionTier::Bf16,
            },
            100,
        )
        .unwrap();

        // Grant Turbo badge to turbo-node.
        let att = VerifiedSpeedAttestation {
            provider_id: "turbo-node".into(),
            start_slot: 10,
            end_slot: 13,
            elapsed_ms: 6_000,
            tokens_generated: 512,
            proven_tok_per_s: 85.33,
            speed_tier: Some(SpeedTier::Turbo),
            zoda_audit: crate::zoda::ZodaAuditReport {
                zoda_root: [0u8; 32],
                batch_session_id: [0u8; 32],
                shards_verified: 3,
                sampled_layer: 0,
                sampled_token: 0,
                declared_tier: PrecisionTier::Bf16,
                rel_l2_drift: 0.0,
                max_abs_err: 0.0,
                max_allowed_eps: 0.015,
                passed: true,
            },
            valid: true,
        };
        assert!(pool.record_speed_attestation(&att, "aud", 10_000).unwrap().is_none());

        // Requesting turbo routes to turbo-node even though slow-cheap is cheaper!
        let r = pool
            .route_and_settle_with_sla(
                "buyer-1",
                "Qwen/Qwen3-8B",
                PrecisionTier::Bf16,
                Some(SpeedTier::Turbo),
                2,
                &[1u8; 32],
                3,
                7,
                Some(300.0), // missed 150ms TTFT SLA -> 25% discount!
                Some(85.0),
            )
            .unwrap();
        assert_eq!(r.provider_id, "turbo-node");
        assert!(!r.sla_met);
        assert_eq!(r.sla_discount_um, 500);
        assert_eq!(r.provider_cost_um, 1_500);
        pool.check_invariants().unwrap();
    }
}
