//! Which of the frozen model's own attention heads retrieve an episode when it
//! is in context? (Instrument for E6b, not a pre-registered test.) For 60
//! training-distribution examples the 16 episodes are put in context before
//! "Q: …\nA:"; for every block and query head we measure the attention mass
//! from the final prompt token onto the target episode's tokens.
//!   cargo run --release -p modgrad-lm-memory-bench --bin e6_heads [model]

use modgrad_compute::neuron::SimpleRng;
use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory_bench::bench::train_example;
use modgrad_lm_memory::FrozenLm;
use modgrad_transformer::seq::{BlockSaved, Segment};

fn main() {
    let name = std::env::args().nth(1).unwrap_or("HuggingFaceTB/SmolLM2-360M".into());
    let snap = hf_cache_snapshot(&name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let model = load_hf_llama_family(&snap, 1024, None).unwrap();
    let lm = FrozenLm { model, tok, name };
    let m = &lm.model;
    let (nh, _, _) = m.blocks[0].attn.head_dims();
    let nb = m.blocks.len();
    let mut mass = vec![0.0f64; nb * nh];
    let mut share = 0.0f64;
    let mut rng = SimpleRng::new(7);
    let n_ex = 60;
    for _ in 0..n_ex {
        let ex = train_example(&mut rng, 16);
        let mut toks = Vec::new();
        let mut range = (0, 0);
        for (i, e) in ex.episodes.iter().enumerate() {
            let t = lm.encode(&if i == 0 { e.clone() } else { format!(" {e}") });
            if i == ex.target { range = (toks.len(), toks.len() + t.len()); }
            toks.extend(t);
        }
        let mem_len = toks.len();
        toks.extend(lm.encode(&format!("\n{}", ex.prompt)));
        let n = toks.len();
        share += (range.1 - range.0) as f64 / n as f64;
        let segs = [Segment { start: 0, len: n }];
        let mut h = m.embed_seq(&toks);
        for (li, blk) in m.blocks.iter().enumerate() {
            let mut sv = BlockSaved::default();
            blk.forward_seq(&mut h, &segs, &m.rope, &m.lambdas, Some(&mut sv));
            for hd in 0..nh {
                let p = &sv.probs[hd];
                let row = &p[(n - 1) * n..n * n];
                mass[li * nh + hd] += row[range.0..range.1].iter().map(|x| *x as f64).sum::<f64>();
            }
        }
        let _ = mem_len;
    }
    let mut ranked: Vec<(usize, usize, f64)> = (0..nb * nh).map(|i| (i / nh, i % nh, mass[i] / n_ex as f64)).collect();
    ranked.sort_by(|a, b| b.2.total_cmp(&a.2));
    println!("uniform share of the target episode: {:.3}", share / n_ex as f64);
    for (l, hd, v) in ranked.iter().take(15) { println!("block {l:2} head {hd:2}: target mass {v:.3}"); }
}
