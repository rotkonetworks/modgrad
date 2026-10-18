//! E6c diagnostics (not pre-registered), on held-out relations:
//!  1. In-context ceiling: all 16 / 60 episodes pasted as text before the
//!     question (what "memory as if in context" can achieve for this model).
//!  2. Retrieval vs write: head-c's attention mass on the target episode from
//!     the question's last token, vs its uniform share, at 16 / 60 episodes.
//!   cargo run --release -p modgrad-lm-memory-bench --bin e6c_ceiling

use modgrad_compute::neuron::SimpleRng;
use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory_bench::bench::{fact_set, DISTRACTORS};
use modgrad_lm_memory::{FrozenLm, LmInputs, MemoryAdapter};

const L: usize = 22;

fn main() {
    let snap = hf_cache_snapshot("HuggingFaceTB/SmolLM2-360M").expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let model = load_hf_llama_family(&snap, 2048, None).unwrap();
    let lm = FrozenLm { model, tok, name: "HuggingFaceTB/SmolLM2-360M".into() };
    let ad: MemoryAdapter = serde_json::from_slice(&std::fs::read("/tmp/claude-1000/e6c-head-c.json").unwrap()).unwrap();
    for n_mem in [16usize, 60] {
        let mut drng = SimpleRng::new(200 + n_mem as u64);
        let (mut text_all, mut q) = (0usize, 0usize);
        let mut mass = vec![0.0f32; ad.heads];
        let mut share = 0.0f32;
        for set in 0..3 {
            let facts = fact_set(set);
            let pool: Vec<String> = facts.iter().map(|f| f.statement.clone()).chain(DISTRACTORS.iter().map(|s| s.to_string())).collect();
            for (k, f) in facts.iter().enumerate() {
                let ids: Vec<usize> = if n_mem >= pool.len() {
                    let mut ids: Vec<usize> = (0..pool.len()).collect();
                    for i in (1..ids.len()).rev() { let j = drng.below(i + 1); ids.swap(i, j); }
                    ids
                } else {
                    let mut others: Vec<usize> = (0..pool.len()).filter(|&i| i != k).collect();
                    for i in (1..others.len()).rev() { let j = drng.below(i + 1); others.swap(i, j); }
                    let mut ids = others[..n_mem - 1].to_vec();
                    ids.insert(drng.below(n_mem), k);
                    ids
                };
                let prompt = lm.encode(&format!("Q: {}\nA:", f.question));
                let conts: Vec<Vec<u32>> = f.candidates.iter().map(|c| lm.encode(&format!(" {c}"))).collect();
                // 1. In-context ceiling.
                let ctx: Vec<&str> = ids.iter().map(|&i| pool[i].as_str()).collect();
                let inp = LmInputs { prefix: lm.encode(&format!("{}\n", ctx.join(" "))), ..Default::default() };
                let s = lm.score(&prompt, &conts, &inp);
                text_all += ((0..s.len()).max_by(|&a, &b| s[a].total_cmp(&s[b])).unwrap() == 0) as usize;
                // 2. Attention mass of the memory read on the target episode.
                let eps: Vec<Vec<u32>> = ids.iter().map(|&i| lm.encode(&pool[i])).collect();
                let per = lm.token_hidden_packed(&eps, L);
                let rows: Vec<usize> = per.iter().map(|s| s.len() / ad.d).collect();
                let pos = ids.iter().position(|&i| i == k).unwrap();
                let start: usize = rows[..pos].iter().sum();
                let pm = ad.prepare(&per.iter().flatten().copied().collect::<Vec<f32>>());
                let qh = lm.token_hidden(&prompt, L);
                let att = ad.attention(&qh, &pm);
                let t_last = qh.len() / ad.d - 1;
                for e in 0..ad.heads {
                    let a = &att[(t_last * ad.heads + e) * (pm.n + 1)..(t_last * ad.heads + e + 1) * (pm.n + 1)];
                    mass[e] += a[1 + start..1 + start + rows[pos]].iter().sum::<f32>();
                }
                share += rows[pos] as f32 / pm.n as f32;
                q += 1;
            }
        }
        println!("{n_mem} episodes: in-context ceiling (all pasted) {text_all}/{q}; head-c attention on target per head {:?} (uniform share {:.3})",
            mass.iter().map(|m| (m / q as f32 * 1000.0).round() / 1000.0).collect::<Vec<_>>(), share / q as f32);
    }
}
