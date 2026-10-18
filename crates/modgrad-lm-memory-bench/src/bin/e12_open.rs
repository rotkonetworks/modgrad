//! E12: open-generation recall. Multiple choice flatters memory (the demo:
//! "where" scores 100 in E9/E11's 4-way but 0/4 from moments when asked
//! openly). Here the model generates an answer and it counts only if the
//! gold value appears in it.
//!   cargo run --release -p modgrad-lm-memory-bench --bin e12_open
//!
//! PRE-REGISTERED (written 2026-10-17, before the first run):
//! - SmolLM2-360M bf16. Questions: E8 dev worlds 0–7 and held-out worlds
//!   0–7 (32 each per world). Memory = the question's resolved turns
//!   (ORACLE-1 selection, so this measures reading, not retrieval).
//! - Arms: NONE; NOTES (stamped turns as text); MOMENTS-UNTRAINED (moment
//!   K/V read, own projections); MOMENTS-TRAINED (E11's read_seed0.bin, if
//!   present). Greedy, ≤ 10 new tokens, stop at newline.
//! - Correct iff the gold candidate appears in the generation (case-
//!   insensitive, whole word). Per kind, mean over worlds.
//! - Questions: the E8 text as is. When/Where answers ("Saturday", "at the
//!   gym") are matched on the day / the place noun ("gym", "office",
//!   "café", "home").
//! - Reported, not a pass/fail: MOMENTS vs NOTES per kind. Prediction:
//!   NOTES ≥ MOMENTS-UNTRAINED by 10–25 points overall (demo: 9 vs 7 of 12),
//!   Where low for both, NONE near 0.
//!
//! RESULT (2026-10-18): overall dev / held-out — NONE 3.1 / 1.2, NOTES 91.7 /
//! 88.9, MOMENTS-UNTRAINED 65.6 / 44.8, MOMENTS-TRAINED (E11 seed 0) 80.7 /
//! 76.6. Trained moments reach notes on values (dev Current 95.8, Previous
//! 97.9, Lure 100; held-out 85–98) but not on When (81 / 75 vs 98 / 100) and
//! not on Where (19 / 17 vs 56 / 52). Prediction (notes ahead of untrained
//! by 10–25) was too small: 26 / 44.

use std::sync::Arc;

use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::kv_read::MomentKvRead;
use modgrad_lm_memory_bench::moment_read::world;
use modgrad_lm_memory_bench::timeline::{heldout_timeline, timeline, Timeline, KINDS};
use modgrad_lm_memory::{FrozenLm, LmInputs, ReadPath, Recalled, TextRead};

fn key(gold: &str) -> String {
    let g = gold.to_lowercase();
    g.strip_prefix("at the ").or_else(|| g.strip_prefix("at ")).unwrap_or(&g).to_string()
}

fn hit(text: &str, gold: &str) -> bool {
    let k = key(gold);
    text.to_lowercase().split(|c: char| !c.is_alphanumeric() && c != 'é').any(|w| w == k)
}

fn main() {
    let name = "HuggingFaceTB/SmolLM2-360M";
    let snap = hf_cache_snapshot(name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let lm = FrozenLm { model: load_hf_llama_family_bf16(&snap, 2048, None).unwrap(), tok, name: name.into() };
    let untrained = MomentKvRead::from_model(&lm.model, 22);
    let trained: Option<MomentKvRead> = std::fs::read("benchmarks/e11_kv_read/read_seed0.bin").ok()
        .and_then(|b| bincode::deserialize::<(String, MomentKvRead)>(&b).ok()).filter(|(m, _)| m == name).map(|(_, r)| r);
    let arms = ["NONE", "NOTES", "MOMENTS-UNTRAINED", "MOMENTS-TRAINED"];
    let stop = lm.encode("\n");
    println!("E12 open-generation recall, {name} bf16; trained read {}", if trained.is_some() { "loaded" } else { "absent" });
    for (set, make) in [("dev", timeline as fn(usize) -> Timeline), ("held-out", heldout_timeline)] {
        // acc[arm][kind] over worlds
        let mut acc = vec![vec![Vec::new(); KINDS.len()]; arms.len()];
        for wi in 0..8 {
            let w = world(&lm, 22, make(wi));
            let mut right = vec![[0usize; 6]; arms.len()];
            let mut n = [0usize; 6];
            for q in &w.t.questions {
                let k = KINDS.iter().position(|x| *x == q.kind).unwrap();
                n[k] += 1;
                let prompt = lm.encode(&format!("Q: {}\nA:", q.text));
                let rows: Vec<f32> = q.resolved.iter().flat_map(|&i| w.moments[i].rows.clone()).collect();
                let inputs = [
                    LmInputs::default(),
                    TextRead.inputs(&lm, &Recalled { texts: q.resolved.iter().map(|&i| w.t.turns[i].stamped()).collect(), ..Default::default() }),
                    LmInputs { kv_prefix: Some(Arc::new(untrained.prepare(&rows))), ..Default::default() },
                    match &trained { Some(r) => LmInputs { kv_prefix: Some(Arc::new(r.prepare(&rows))), ..Default::default() }, None => LmInputs::default() },
                ];
                for (a, inp) in inputs.iter().enumerate() {
                    if a == 3 && trained.is_none() { continue; }
                    right[a][k] += hit(&lm.generate(&prompt, inp, 10, &stop), &q.candidates[0]) as usize;
                }
            }
            for a in 0..arms.len() { for k in 0..6 { acc[a][k].push(right[a][k] as f32 / n[k].max(1) as f32); } }
            eprintln!("{set} world {wi}: {}", arms.iter().enumerate().map(|(a, s)| format!("{s} {:?}", right[a])).collect::<Vec<_>>().join(" | "));
        }
        println!("{set}: {}", KINDS.iter().map(|k| format!("{k:?}")).collect::<Vec<_>>().join(" / "));
        for (a, s) in arms.iter().enumerate() {
            if a == 3 && trained.is_none() { continue; }
            let m: Vec<String> = acc[a].iter().map(|v| format!("{:5.1}", 100.0 * v.iter().sum::<f32>() / v.len() as f32)).collect();
            let all = acc[a].iter().flatten().sum::<f32>() / acc[a].iter().flatten().count() as f32;
            println!("  {s:18} {}   | all {:.1}", m.join(" "), all * 100.0);
        }
    }
}
