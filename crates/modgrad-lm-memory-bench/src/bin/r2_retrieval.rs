//! R2 (ctm-lm.md §15): retrieval that beats keywords on real conversation.
//! R1: on LoCoMo the entity index narrows nothing, the agent's 360M MaxSim
//! trails BM25 (coverage@10 43 vs 49), and retrieval costs half the 3B
//! reader's ceiling (F1 22 vs 44). Three changes, each cheap: keys from the
//! 3B model's states; fusing those with keywords; and the dialogue's own
//! structure (an answer often sits in the turn after a mention).
//!   cargo run --release -p modgrad-lm-memory-bench --bin r2_retrieval   (R2_DATA, R2_GPU=1 with --features rocm)
//!
//! PRE-REGISTERED (written 2026-10-18, before the first run):
//! - LoCoMo as R1 (categories 1, 2, 4; 1444 questions; same turn text).
//! - Arms (coverage@10 and @25, all questions): BM25; LATE-360M (R1's
//!   agent keys); LATE-3B (the agent on SmolLM3-3B, key layer 34, MaxSim
//!   over its token states); RRF (reciprocal-rank fusion, k 60, of BM25 and
//!   LATE-3B); RRF+NEXT (the fused top k/2, i.e. 5 for @10 and 12 for @25,
//!   each followed by the next turn of its session, then the fused order to
//!   fill k).
//! - Reader (SmolLM3-3B, R1's prompt, 40 questions per conversation, R1's
//!   seeds): BM25-10, RRF-10, RRF+NEXT-10; token F1.
//! - FUSION BEATS KEYWORDS if RRF or RRF+NEXT coverage@10 ≥ BM25 + 5.
//! - Prediction: LATE-3B ≈ BM25 (≈ 48); RRF ≈ 54; RRF+NEXT ≈ 56: YES; F1
//!   RRF+NEXT ≈ 26 (BM25 23).
//!
//! RESULT (2026-10-19): FUSION BEATS KEYWORDS: YES. Coverage@10 (all):
//! BM25 49.0, LATE-360M 43.3, LATE-3B 48.0, RRF 54.3, RRF+NEXT 57.5 (@25:
//! 57.2 / 51.4 / 57.1 / 63.5 / 66.2). The 3B keys alone only match keywords;
//! fused, they add 5.3, and the next turn another 3.2 (single-hop 64.6 →
//! 72.3, multi-hop 10.3 → 6.7 at @10, as the expansion halves the fused
//! slots). Reader F1: BM25-10 22.9, RRF-10 23.3, RRF+NEXT-10 26.4. Every
//! prediction within 1.

use std::collections::HashMap;
use std::path::PathBuf;

use modgrad_compute::neuron::SimpleRng;
use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::{Agent, AgentConfig, FrozenLm, ReadPath, Recalled, TextRead};
use modgrad_lm_memory_bench::bench::CALIBRATION;
use modgrad_lm_memory_bench::locomo::{f1, load as load_locomo, rrf, Bm25};
use modgrad_memory::episode::{EpisodeId, Stamp};

fn load(name: &str, gpu: bool) -> FrozenLm {
    let snap = hf_cache_snapshot(name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    #[allow(unused_mut)]
    let mut model = load_hf_llama_family_bf16(&snap, 4096, None).unwrap();
    if gpu {
        #[cfg(feature = "rocm")]
        { model.upload_weights_to_device().expect("upload"); }
        #[cfg(not(feature = "rocm"))]
        panic!("R2_GPU needs --features rocm");
    }
    FrozenLm { model, tok, name: name.into() }
}

/// An agent over `texts` on `lm`; returns it and each turn's episode id.
fn ingest<'a>(lm: &'a FrozenLm, dir: PathBuf, texts: &[(String, u64)]) -> (Agent<'a>, HashMap<(u32, u32), usize>) {
    let _ = std::fs::remove_dir_all(&dir);
    let cfg = AgentConfig { key_layer: lm.model.blocks.len() - 2, kv_layers: Vec::new(),
        calibration: CALIBRATION.iter().map(|s| s.to_string()).collect(), capacity: 2048 };
    let mut agent = Agent::open(&dir, lm, cfg).unwrap();
    let mut of = HashMap::new();
    for (i, (t, day)) in texts.iter().enumerate() {
        let e: EpisodeId = agent.observe_at(t, Stamp { time: *day, place: String::new() });
        of.insert((e.slot, e.generation), i);
    }
    (agent, of)
}

fn late(agent: &Agent, of: &HashMap<(u32, u32), usize>, q: &str, n: usize) -> Vec<usize> {
    agent.recall_late_scored(q, n).into_iter().map(|(e, _)| of[&(e.slot, e.generation)]).collect()
}

/// The fused top `head`, each followed by its session's next turn, then the
/// fused order, deduplicated, `k` long.
fn with_next(fused: &[usize], session: &[usize], head: usize, k: usize) -> Vec<usize> {
    let mut out: Vec<usize> = Vec::new();
    for &i in fused.iter().take(head) {
        for j in [i, i + 1] { if j < session.len() && session[j] == session[i] && !out.contains(&j) && out.len() < k { out.push(j); } }
    }
    for &i in fused { if out.len() >= k { break; } if !out.contains(&i) { out.push(i); } }
    out
}

fn main() {
    let data = std::env::var("R2_DATA").expect("R2_DATA = path to locomo10.json");
    let gpu = std::env::var("R2_GPU").is_ok_and(|v| v == "1");
    let cats = [1u64, 2, 4];
    let convs = load_locomo(&data, &cats);
    let small = load("HuggingFaceTB/SmolLM2-360M", false);
    let big = load("HuggingFaceTB/SmolLM3-3B", gpu);
    let stop = big.encode("\n");
    const ARMS: [&str; 5] = ["BM25", "LATE-360M", "LATE-3B", "RRF", "RRF+NEXT"];
    const READ: [&str; 3] = ["BM25-10", "RRF-10", "RRF+NEXT-10"];
    let mut cov = [[[(0f32, 0usize); 3]; 2]; 5];
    let mut f1s = [[(0f32, 0usize); 3]; 3];
    println!("R2 LoCoMo retrieval: BM25, MaxSim keys of SmolLM2-360M and SmolLM3-3B, fusion, next-turn expansion; reader SmolLM3-3B");
    for (ci, c) in convs.iter().enumerate() {
        let texts: Vec<(String, u64)> = c.turns.iter().map(|t| (t.text.clone(), t.day)).collect();
        let n = texts.len();
        let session: Vec<usize> = c.turns.iter().map(|t| t.session).collect();
        let t0 = std::time::Instant::now();
        let (a_small, of_small) = ingest(&small, PathBuf::from(format!("/tmp/claude-1000/r2-small-{ci}")), &texts);
        let (a_big, of_big) = ingest(&big, PathBuf::from(format!("/tmp/claude-1000/r2-big-{ci}")), &texts);
        eprintln!("conversation {ci}: {n} turns ingested ({:.0}s)", t0.elapsed().as_secs_f32());
        let bm = Bm25::new(&c.turns.iter().map(|t| t.text.clone()).collect::<Vec<_>>());
        // R1's reading seeds and order.
        let mut rng = SimpleRng::new(0x51_0000 + ci as u64);
        let mut order: Vec<usize> = (0..c.questions.len()).collect();
        for i in (1..order.len()).rev() { let j = rng.below(i + 1); order.swap(i, j); }
        let read_set: Vec<usize> = order.iter().copied().take(40).collect();
        for (qi, q) in c.questions.iter().enumerate() {
            let cat = cats.iter().position(|x| *x == q.category).unwrap();
            let r_bm = bm.rank(&q.text);
            let r_ls = late(&a_small, &of_small, &q.text, n);
            let r_lb = late(&a_big, &of_big, &q.text, n);
            let fused = rrf(&[&r_bm, &r_lb], n);
            let ranked: [Vec<usize>; 5] = [r_bm.clone(), r_ls, r_lb, fused.clone(), with_next(&fused, &session, 5, n)];
            for (a, r) in ranked.iter().enumerate() {
                for (ki, k) in [10usize, 25].iter().enumerate() {
                    let got: Vec<usize> = if a == 4 { with_next(&fused, &session, k / 2, *k) } else { r.iter().copied().take(*k).collect() };
                    let cv = &mut cov[a][ki][cat];
                    cv.0 += q.evidence.iter().all(|e| got.contains(e)) as u8 as f32;
                    cv.1 += 1;
                }
            }
            if !read_set.contains(&qi) { continue; }
            let notes = |sel: &[usize]| -> Recalled {
                let mut s = sel.to_vec();
                s.sort_unstable();
                Recalled { texts: s.iter().map(|&i| format!("On {}: {}", c.turns[i].date, c.turns[i].text)).collect(), ..Default::default() }
            };
            let sets = [r_bm[..10.min(n)].to_vec(), fused[..10.min(n)].to_vec(), with_next(&fused, &session, 5, 10)];
            let prompt = big.encode(&format!("Q: {}\nA:", q.text));
            for (a, sel) in sets.iter().enumerate() {
                let out = big.generate(&prompt, &TextRead.inputs(&big, &notes(sel)), 24, &stop);
                let f = &mut f1s[a][cat];
                f.0 += f1(&out, &q.answer);
                f.1 += 1;
            }
        }
        eprintln!("conversation {ci} done ({:.0}s)", t0.elapsed().as_secs_f32());
    }
    let pct = |x: (f32, usize)| 100.0 * x.0 / x.1.max(1) as f32;
    let all = |v: &[(f32, usize); 3]| (v.iter().map(|x| x.0).sum::<f32>(), v.iter().map(|x| x.1).sum::<usize>());
    println!("coverage (all evidence in top-k), multi-hop / temporal / single-hop / all:");
    for (a, nm) in ARMS.iter().enumerate() {
        for (ki, k) in [10, 25].iter().enumerate() {
            let v = &cov[a][ki];
            println!("  {nm:10} @{k:2}  {:5.1} {:5.1} {:5.1} | {:5.1}", pct(v[0]), pct(v[1]), pct(v[2]), pct(all(v)));
        }
    }
    println!("token F1 (40 questions per conversation), multi-hop / temporal / single-hop / all:");
    for (a, nm) in READ.iter().enumerate() { let v = &f1s[a]; println!("  {nm:12} {:5.1} {:5.1} {:5.1} | {:5.1}", pct(v[0]), pct(v[1]), pct(v[2]), pct(all(v))); }
    let bm10 = pct(all(&cov[0][0]));
    let best = pct(all(&cov[3][0])).max(pct(all(&cov[4][0])));
    println!("best fusion @10 {best:.1} vs BM25 @10 {bm10:.1} → FUSION BEATS KEYWORDS: {}", if best >= bm10 + 5.0 { "YES" } else { "NO" });
}
