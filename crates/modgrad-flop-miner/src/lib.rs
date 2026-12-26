//! Pure-Rust FLOP Network inference + TOPLOC proof backend and launcher.
//!
//! Drop-in replacement for NVIDIA-only `miner-vllm-toploc` across AMD ROCm
//! (`gfx1102` / `gfx1201`), NVIDIA CUDA, and CPU.

pub mod chain;
pub mod decode_policy;
pub mod engine;
pub mod modelpack;
pub mod registry;
pub mod server;
pub mod toploc;
pub mod wallet;

#[cfg(test)]
mod tests {
    use std::fs;
    use std::io::{Read, Write};
    use std::net::TcpStream;
    use std::sync::Arc;

    use serde_json::{json, Value};
    use sha2::{Digest, Sha256};

    use crate::decode_policy::{decode_policy_hash, resolve_sampling, serving_class_hash};
    use crate::engine::{EngineConfig, FlopInferenceEngine, MinerMetrics};
    use crate::modelpack::{hex_encode, pack_dir};
    use crate::server::spawn_server;
    use crate::toploc::{flatten_messages, produce_lanes, reference_hidden, FINAL_NORM_WIRE_INDEX};

    #[test]
    fn flatten_messages_keeps_empty_slots() {
        let msgs = vec![
            json!({ "role": "user", "content": "hello" }),
            json!({ "role": "assistant", "tool_calls": [] }),
            json!({ "role": "user", "content": [{ "type": "text", "text": "a" }, { "type": "image" }, { "type": "input_text", "text": "b" }] }),
        ];
        assert_eq!(flatten_messages(&msgs), "hello\n\na\nb");
    }

    #[test]
    fn decode_policy_and_serving_profile_hash_deterministically() {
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
        let h = decode_policy_hash(&policy).unwrap();
        // Known hash directly from https://flop.network/releases.json for Qwen4-35B-A3B-FP8!
        assert_eq!(h, "6084f9c3c60ea79a77d1ba56ad333a0b593bef4e27dd023bd15b182e62a679b3");

        let profile = json!({
            "version": "flop.text-serving.v1",
            "chat_profile": "flop.qwen4-chat.v1",
            "max_model_len": 8192,
            "max_output_tokens": 1024,
            "tool_parser": "none"
        });
        let ch = serving_class_hash(
            "0x5f64659375fbdf7870207a6d2839971ceee586bf79cb208f99723d0c2efdd099",
            &profile,
        )
        .unwrap();
        assert_eq!(ch, "0x217bd74f5618f74020c0d92604b0f6547d7b1e2f7d003e746381dd92cd4b9785");
    }

    #[test]
    fn resolve_sampling_rejects_conflict() {
        let ps = json!({ "temperature_milli": 0, "top_p_ppm": 1000000, "top_k": 0, "repetition_penalty_ppm": 1000000 });
        assert!(resolve_sampling(Some(&ps), &json!({ "temperature": 0.0 })).is_ok());
        assert!(resolve_sampling(Some(&ps), &json!({ "temperature": 0.7 })).is_err());
    }

    #[test]
    fn modelpack_verity_and_content_roots_work() {
        let tmp = std::env::temp_dir().join(format!("modgrad_modelpack_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(tmp.join("sub")).unwrap();
        fs::write(tmp.join("a.bin"), b"hello world").unwrap();
        fs::write(tmp.join("sub/b.json"), b"{\"ok\":true}").unwrap();
        let res = pack_dir(&tmp).unwrap();
        assert_eq!(res.files.len(), 2);
        assert_eq!(res.image_size, 8192);
        // Bit-for-bit parity with flop_model_artifact/pack.py & dmverity.py
        assert_eq!(res.content_root, "20a798ad8cd95bd4f30be817e6d27359b01da1e2befe490bc42f01a9e699f960");
        assert_eq!(res.verity_root, "2ed31a2343b5625459b58beba42159bcf59b68c9f2b4e17d1bb5253c90831538");
        assert_eq!(res.scheme_of(&format!("0x{}", res.content_root)), Some("content-v1"));
        assert_eq!(res.scheme_of(&format!("0x{}", res.verity_root)), Some("verity-v1"));
        let _ = fs::remove_dir_all(&tmp);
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
            .and_then(|c| c.parse::<u16>().ok())
            .unwrap_or(0);
        let body = out.split_once("\r\n\r\n").map(|(_, b)| b.to_string()).unwrap_or_default();
        (code, body)
    }

    #[test]
    fn server_auth_health_and_toploc_chat_end_to_end() {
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
        let dp_hash = decode_policy_hash(&policy).unwrap();
        let mhash = "5f64659375fbdf7870207a6d2839971ceee586bf79cb208f99723d0c2efdd099";
        let eng = Arc::new(
            FlopInferenceEngine::load(
                EngineConfig {
                    model_name: "Qwen/Qwen2.5-0.5B-Instruct".into(),
                    model_dir: None,
                    model_hash: Some(mhash.into()),
                    precision: "bf16".into(),
                    decode_policy_json: Some(serde_json::to_string(&policy).unwrap()),
                    decode_policy_hash: Some(dp_hash.clone()),
                    max_model_len: 4096,
                    max_new_tokens: 256,
                    mock_reference: true,
                    obs_url: None,
                    obs_token: None,
                    obs_run: None,
                },
                MinerMetrics::new(),
            )
            .unwrap(),
        );
        let mut srv = spawn_server("127.0.0.1:0", "test-secret".into(), eng).unwrap();

        // Missing auth -> 401
        let (c, _) = http_req(&srv.addr, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert_eq!(c, 401);

        // Valid auth -> 200
        let (c, b) = http_req(&srv.addr, "GET /health HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer test-secret\r\n\r\n");
        assert_eq!(c, 200);
        let hv: Value = serde_json::from_str(&b).unwrap();
        assert_eq!(hv["ok"], true);
        assert_eq!(hv["toploc"], "final-norm");

        // Valid TOPLOC chat completion -> 200 with exact reference lanes
        let prompt = "hello flop";
        let ph = hex_encode(&Sha256::digest(prompt.as_bytes()));
        let seed_hex = "0102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f20";
        let payload = serde_json::to_string(&json!({
            "messages": [{ "role": "user", "content": prompt }],
            "temperature": 0.0,
            "toploc": {
                "task_hash": seed_hex,
                "model_hash": mhash,
                "prompt_hash": ph,
                "decode_policy_hash": dp_hash,
                "seed": seed_hex,
                "precision": "bf16",
                "layer_index": FINAL_NORM_WIRE_INDEX,
                "turn": 0,
                "producer": "difr",
                "k": 8
            }
        }))
        .unwrap();
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer test-secret\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{payload}",
            payload.len()
        );
        let (c, b) = http_req(&srv.addr, &req);
        assert_eq!(c, 200, "body={b}");
        let rv: Value = serde_json::from_str(&b).unwrap();
        assert_eq!(rv["toploc"]["source"], "reference");
        assert_eq!(rv["toploc"]["lanes"].as_array().unwrap().len(), 8);

        // Sampling conflict -> 400
        let bad = serde_json::to_string(&json!({
            "messages": [{ "role": "user", "content": prompt }],
            "temperature": 0.9,
            "toploc": {
                "task_hash": seed_hex,
                "model_hash": mhash,
                "prompt_hash": ph,
                "decode_policy_hash": dp_hash,
                "seed": seed_hex,
                "precision": "bf16",
                "layer_index": FINAL_NORM_WIRE_INDEX,
                "turn": 0,
                "producer": "topk",
                "k": 8
            }
        }))
        .unwrap();
        let req2 = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer test-secret\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{bad}",
            bad.len()
        );
        let (c2, _) = http_req(&srv.addr, &req2);
        assert_eq!(c2, 400);

        // Direct producer smoke check
        let mut mh = [0u8; 32];
        let mut sb = [0u8; 32];
        mh[0] = 0x5f;
        sb[0] = 1;
        let h = reference_hidden(prompt, &mh, FINAL_NORM_WIRE_INDEX, 0, &sb, 32);
        // Bit-for-bit parity with lane_producer.py
        assert_eq!(produce_lanes(&h, "topk", &sb, 8).unwrap(), vec![-994, -973, 960, 952, -942, 867, 863, 839]);
        assert_eq!(produce_lanes(&h, "difr", &sb, 8).unwrap(), vec![-614, -616, 713, -756, -284, 473, 477, -938]);

        srv.stop();
    }

    #[test]
    fn wallet_alice_suri_and_ss58_match_substrate_kat() {
        use crate::wallet::{decode_ss58, encode_ss58, qr_ascii, qr_matrix, FlopWallet, FLOP_SS58_PREFIX};

        let alice = FlopWallet::from_suri("//Alice", "alice").unwrap();
        let expected = "5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY";
        assert_eq!(alice.ss58, expected);
        let decoded = decode_ss58(expected).unwrap();
        assert_eq!(decoded, alice.public_key);
        assert_eq!(encode_ss58(&decoded, FLOP_SS58_PREFIX), expected);

        // Tampered checksum must fail.
        let bad = "5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQZ";
        assert!(decode_ss58(bad).is_err());

        // Sign & verify both short (<=256B) and long (>256B Blake2b-256 pre-hashed) payloads.
        let short = b"hello substrate";
        let sig_short = alice.sign_substrate(short);
        assert!(FlopWallet::verify_substrate(&alice.public_key, short, &sig_short));
        assert!(!FlopWallet::verify_substrate(&alice.public_key, b"tampered", &sig_short));

        let long = vec![0x42u8; 400];
        let sig_long = alice.sign_substrate(&long);
        assert!(FlopWallet::verify_substrate(&alice.public_key, &long, &sig_long));

        // Direct 0x seed round-trip.
        let from_seed = FlopWallet::from_suri(&alice.seed_hex(), "seed").unwrap();
        assert_eq!(from_seed.ss58, expected);

        // QR generation works cleanly.
        let (w, px) = qr_matrix(expected).unwrap();
        assert!(w >= 21 && px.len() == w * w);
        let ascii = qr_ascii(expected).unwrap();
        assert!(!ascii.is_empty());
    }

    #[test]
    fn flop_amount_parsing_and_formatting_exact() {
        use crate::wallet::{format_planck_to_flop, parse_flop_to_planck, FLOP_PLANCK_PER_TOKEN};

        assert_eq!(parse_flop_to_planck("0").unwrap(), 0);
        assert_eq!(parse_flop_to_planck("10").unwrap(), 10 * FLOP_PLANCK_PER_TOKEN);
        assert_eq!(parse_flop_to_planck("0.25").unwrap(), FLOP_PLANCK_PER_TOKEN / 4);
        assert_eq!(
            parse_flop_to_planck("1.000000000000000001").unwrap(),
            FLOP_PLANCK_PER_TOKEN + 1
        );
        assert!(parse_flop_to_planck("-1").is_err());
        assert!(parse_flop_to_planck("0.1234567890123456789").is_err());

        assert_eq!(format_planck_to_flop(0, 4), "0");
        assert_eq!(format_planck_to_flop(1_500_000_000_000_000_000, 4), "1.5");
        assert_eq!(format_planck_to_flop(FLOP_PLANCK_PER_TOKEN + 1, 18), "1.000000000000000001");
    }

    #[test]
    fn storage_key_and_account_info_scale_decode() {
        use crate::chain::{blake2_128, decode_account_info, system_account_storage_key, twox_128};
        use crate::modelpack::hex_encode;
        use crate::wallet::decode_ss58;

        assert_eq!(hex_encode(&twox_128(b"System")), "26aa394eea5630e07c48ae0c9558cef7");
        assert_eq!(hex_encode(&twox_128(b"Account")), "b99d880ec681799c0cf30e8886371da9");

        let alice = decode_ss58("5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY").unwrap();
        let key = system_account_storage_key(&alice);
        assert!(key.starts_with("0x26aa394eea5630e07c48ae0c9558cef7b99d880ec681799c0cf30e8886371da9"));
        assert_eq!(key.len(), 2 + 160);
        assert_eq!(blake2_128(&alice).len(), 16);

        let mut blob = [0u8; 80];
        blob[0..4].copy_from_slice(&21u32.to_le_bytes()); // nonce
        blob[8..12].copy_from_slice(&1u32.to_le_bytes()); // providers
        blob[16..32].copy_from_slice(&(123u128 * 1_000_000_000_000_000_000u128).to_le_bytes()); // free
        blob[32..48].copy_from_slice(&(4u128 * 1_000_000_000_000_000_000u128).to_le_bytes()); // reserved
        let info = decode_account_info(&blob, "alice").unwrap();
        assert_eq!(info.nonce, 21);
        assert_eq!(info.providers, 1);
        assert_eq!(info.free_flop(), "123");
        assert_eq!(info.reserved_flop(), "4");
    }

    #[test]
    fn metadata_and_v4_extrinsic_encoding() {
        use std::path::Path;
        use parity_scale_codec::{Compact, Decode};
        use crate::chain::{
            build_signed_transfer_extrinsic, resolve_balances_metadata, BalancesCallMeta, TransferMode,
        };
        use crate::wallet::{decode_ss58, FlopWallet};

        let meta_path = Path::new("/home/alice/rotko/flopnet/flop_testnet.scale");
        let meta = if meta_path.is_file() {
            let bytes = fs::read(meta_path).unwrap();
            resolve_balances_metadata(&bytes).unwrap()
        } else {
            BalancesCallMeta {
                pallet_index: 5,
                transfer_keep_alive_index: 3,
                transfer_allow_death_index: 0,
                transfer_all_index: 4,
                has_metadata_hash: true,
            }
        };

        let alice = FlopWallet::from_suri("//Alice", "alice").unwrap();
        let bob_pk = decode_ss58("5FHneW46xGXgs5mUiveU4sbTyGBzmstUspZC92UhjJM694ty").unwrap();
        let genesis = [0x91u8; 32];
        let wire = build_signed_transfer_extrinsic(
            &alice,
            &meta,
            &bob_pk,
            1_000_000_000_000_000_000,
            TransferMode::KeepAlive,
            21,
            0,
            1_014_058,
            2,
            &genesis,
        )
        .unwrap();

        let mut slice = wire.as_slice();
        let len: Compact<u32> = Compact::decode(&mut slice).unwrap();
        assert_eq!(len.0 as usize, slice.len());
        assert_eq!(slice[0], 0x84); // V4 signed
        assert_eq!(slice[1], 0x00); // MultiAddress::Id
        assert_eq!(&slice[2..34], &alice.public_key);
        assert_eq!(slice[34], 0x01); // MultiSignature::Sr25519
    }
}
