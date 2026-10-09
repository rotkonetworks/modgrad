//! SmolLM2 configs map onto GptConfig with no extra code (config-only check;
//! skips if the snapshot is absent).
use modgrad_io::hf_llama::{config_from_hf_json, hf_cache_snapshot};

#[test]
fn smollm2_360m_config_parses() {
    let Some(snap) = hf_cache_snapshot("HuggingFaceTB/SmolLM2-360M") else { return };
    let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(snap.join("config.json")).unwrap()).unwrap();
    let c = config_from_hf_json(&v, 256).unwrap();
    eprintln!("d={} heads={} kv={} hd={} layers={} ff={} vocab={} theta={} tied={} nope={}",
        c.model_dim.get(), c.num_heads.get(), c.num_kv_heads.get(), c.head_dim.get(), c.num_layers.get(),
        c.mlp_dim.get(), c.vocab_size.get(), c.rope_base, c.tie_embeddings,
        c.layer_overrides.iter().filter(|o| o.no_rope).count());
    c.validate().unwrap();
    assert_eq!(c.head_dim.get(), 64);
    assert!(c.layer_overrides.iter().all(|o| !o.no_rope));
}
