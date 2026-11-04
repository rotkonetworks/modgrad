//! E24 key diagnostic (e24-episodic.md amendment 1): retrieval@1 of
//! candidate key rules on facts E24 never tests (the 30 distractors and 30
//! controls stored together, each queried with its own cue and reworded
//! prompt), so the key is chosen without reading any trained fact's recall.

use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::FrozenLm;
use modgrad_lm_memory_bench::bench::{fact_set_large, Fact, CALIBRATION};
use modgrad_lm_memory_bench::fc1;
use modgrad_memory::episode::{Affect, Cue, EncoderId, EpisodeStore, Facet, Precision, StoreConfig};

fn main() {
    let name = "HuggingFaceTB/SmolLM2-360M";
    let snap = hf_cache_snapshot(name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let lm = FrozenLm { model: load_hf_llama_family_bf16(&snap, 1024, None).unwrap(), tok, name: name.into() };
    let d = lm.model.config.model_dim.get();
    let all = fact_set_large(0);
    let held: Vec<Fact> = all.iter().enumerate().filter(|(i, _)| (5..15).contains(&(i % 15))).map(|(_, f)| f.clone()).collect();
    let first = lm.encode("Aino's cat is called Mochi.");
    eprintln!("tokens of a statement: {first:?} (first decodes to {:?})", lm.tok.decode(&first[..1]).unwrap_or_default());
    for layer in [8, 16, 22, 28] {
        // rows of hidden states per text
        let rows = |t: &str| { let h = lm.token_hidden(&lm.encode(t), layer); h.chunks(d).map(|r| r.to_vec()).collect::<Vec<Vec<f32>>>() };
        let mean = |rs: &[Vec<f32>]| { let mut v = vec![0.0f32; d]; for r in rs { for (a, x) in v.iter_mut().zip(r) { *a += x / rs.len() as f32; } } v };
        let calib_mean = mean(&CALIBRATION.iter().flat_map(|t| { let r = rows(t); r[1..].to_vec() }).collect::<Vec<_>>());
        let rules: [(&str, Box<dyn Fn(&str) -> Vec<f32>>); 4] = [
            ("mean all", Box::new(|t: &str| mean(&rows(t)))),
            ("mean skip-1", Box::new(|t: &str| { let r = rows(t); mean(&r[1..]) })),
            ("mean skip-1 centred", Box::new(|t: &str| { let r = rows(t); mean(&r[1..]).iter().zip(&calib_mean).map(|(a, b)| a - b).collect() })),
            ("last token", Box::new(|t: &str| rows(t).last().unwrap().clone())),
        ];
        for (rn, key) in &rules {
            let unit = |v: Vec<f32>| { let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12); v.into_iter().map(|x| x / n).collect::<Vec<f32>>() };
            let keys: Vec<Vec<f32>> = held.iter().map(|f| unit(key(&f.statement))).collect();
            let mut hits = [0usize; 2];
            for (i, f) in held.iter().enumerate() {
                for (k, p) in [fc1::cue_prompt(f), fc1::para_prompt(f)].iter().enumerate() {
                    let q = unit(key(p));
                    let best = (0..keys.len()).max_by(|&a, &b| dot(&q, &keys[a]).total_cmp(&dot(&q, &keys[b]))).unwrap();
                    hits[k] += (best == i) as usize;
                }
            }
            // The same keys through EpisodeStore (kWTA index, default config).
            let enc = EncoderId { model: name.into(), layer: layer as u16, precision: Precision::Bf16, version: 1 };
            let wenc = EncoderId { model: "constant".into(), layer: 0, precision: Precision::F32, version: 1 };
            let mut st = EpisodeStore::new(StoreConfig::new(256, enc.clone(), d, wenc.clone(), 1));
            let ids: Vec<_> = keys.iter().map(|k| st.store(Facet { enc: enc.clone(), v: k.clone() }, Facet { enc: wenc.clone(), v: vec![1.0] }, Affect::default()).unwrap()).collect();
            let mut sh = [0usize; 2];
            for (i, f) in held.iter().enumerate() {
                for (k, p) in [fc1::cue_prompt(f), fc1::para_prompt(f)].iter().enumerate() {
                    let cue = Cue { what: Some(Facet { enc: enc.clone(), v: unit(key(p)) }), ..Default::default() };
                    sh[k] += (st.nearest(&cue, 1).unwrap()[0].0 == ids[i]) as usize;
                }
            }
            println!("layer {layer:2} {rn:22} ret@1 of 60: cosine cue {:5.1} para {:5.1} | EpisodeStore cue {:5.1} para {:5.1}", 100.0 * hits[0] as f32 / 60.0, 100.0 * hits[1] as f32 / 60.0,
                100.0 * sh[0] as f32 / 60.0, 100.0 * sh[1] as f32 / 60.0);
        }
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 { a.iter().zip(b).map(|(x, y)| x * y).sum() }
