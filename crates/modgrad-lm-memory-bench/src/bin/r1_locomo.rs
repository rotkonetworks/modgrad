//! R1 (ctm-lm.md §15): the memory on real conversation. Every result so far
//! is on generated worlds, where names are distinct, events are one sentence
//! and each question names whoever it is about. LoCoMo (Maharana et al.
//! 2024): 10 long two-person conversations (19–32 sessions, 5882 turns),
//! questions with annotated evidence turns. The same agent, unchanged.
//!   cargo run --release -p modgrad-lm-memory-bench --bin r1_locomo
//!   R1_DATA (path to locomo10.json), R1_GPU=1 (with --features rocm),
//!   R1_COREF=1 (3B write-time coreference), R1_PER_CONV (40)
//!
//! PRE-REGISTERED (written 2026-10-18, before the first run):
//! - Ingest: each turn as "<speaker>: <text>" (a shared photo appended as
//!   "[shares a photo: <caption>]"), stamped with its session's date (day
//!   number; place unknown, left empty). Agent as E15: SmolLM2-360M keys,
//!   `LexicalMentions`; coreference off (R1_COREF=1: on, a second row).
//!   Update judge OFF: it compares each turn with every earlier episode of
//!   each entity it names, and here everything names one of two speakers;
//!   the number of comparisons it would need is reported instead.
//!   Supersession on real data is a separate experiment.
//! - Questions: categories 1 (multi-hop), 2 (temporal), 4 (single-hop),
//!   all 1444; 3 (inference) and 5 (adversarial) excluded.
//! - Stage 1, retrieval (reader-independent): coverage@k = share of
//!   questions whose evidence turns are all among the k recalled, k = 10
//!   and 25. Arms: RANDOM; BM25 (k1 1.2, b 0.75, over turn text); LATE
//!   (`recall_late_scored`, the agent's MaxSim over 360M token states);
//!   INDEX→LATE (`resolve` candidates, ranked by LATE inside; LATE if the
//!   question names no known entity). Reported: mean INDEX candidates as a
//!   share of the conversation's turns.
//! - Stage 2, reading: SmolLM3-3B, notes = the 10 recalled turns as
//!   "On <date>: <turn>" in time order via `TextRead`, then "Q: …\nA:",
//!   greedy ≤ 24 tokens. 40 questions per conversation (seeded, from the
//!   1444). Token F1 (LoCoMo normalisation). Arms: NONE, ORACLE (evidence
//!   turns), BM25-10, INDEX→LATE-10.
//! - STRUCTURE HELPS ON REAL DATA if INDEX→LATE coverage@10 ≥ BM25 + 5.
//! - Predictions (expected negatives stated): the index collapses (mean
//!   candidates ≥ 50% of turns: two speakers, every turn names one);
//!   INDEX→LATE ≈ LATE < BM25 on coverage@10 (≈ 30 vs 40); bar NO. F1:
//!   NONE ≈ 5, ORACLE ≈ 45, BM25-10 ≈ 25, INDEX→LATE-10 ≈ 20. The judge
//!   would need > 10⁵ comparisons per conversation: infeasible as built.
//!
//! RESULT (2026-10-18, coreference off): STRUCTURE HELPS ON REAL DATA: NO —
//! the predicted negatives, as predicted. The index collapses (candidates =
//! 56% of a conversation's turns); the update judge would need 1,712,400
//! comparisons. Coverage@10 (multi-hop / temporal / single-hop / all):
//! RANDOM 0.0 / 2.5 / 2.3 / 1.9, BM25 7.1 / 57.8 / 59.7 / 49.0, LATE 6.0 /
//! 56.9 / 50.7 / 43.3, INDEX→LATE 6.0 / 58.1 / 49.6 / 43.0 (@25: BM25 57.2,
//! INDEX→LATE 50.2). Token F1 (400 questions): NONE 8.6, ORACLE 44.3,
//! BM25-10 22.9, INDEX→LATE-10 22.0. On real conversation the identity
//! layer adds nothing over late interaction, 360M MaxSim trails keyword
//! search by 6 points, multi-hop evidence is almost never all retrieved,
//! and retrieval costs half the reader's ceiling (22 vs 44).

use std::collections::HashMap;
use std::path::PathBuf;

use modgrad_compute::neuron::SimpleRng;
use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory_bench::bench::CALIBRATION;
use modgrad_lm_memory::coref::LmCoref;
use modgrad_lm_memory::mentions::LexicalMentions;
use modgrad_lm_memory::{Agent, AgentConfig, FrozenLm, ReadPath, Recalled, TextRead};
use modgrad_memory::episode::{EpisodeId, Stamp};
use serde_json::Value;

fn load(name: &str, gpu: bool) -> FrozenLm {
    let snap = hf_cache_snapshot(name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    #[allow(unused_mut)]
    let mut model = load_hf_llama_family_bf16(&snap, 4096, None).unwrap();
    if gpu {
        #[cfg(feature = "rocm")]
        { model.upload_weights_to_device().expect("upload"); }
        #[cfg(not(feature = "rocm"))]
        panic!("R1_GPU needs --features rocm");
    }
    FrozenLm { model, tok, name: name.into() }
}

/// "1:56 pm on 8 May, 2023" → (days since 1970-01-01, "8 May 2023").
fn parse_date(s: &str) -> (u64, String) {
    const MONTHS: [&str; 12] = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
    let date = s.rsplit(" on ").next().unwrap().replace(',', "");
    let p: Vec<&str> = date.split_whitespace().collect();
    let (d, m, y): (i64, i64, i64) = (p[0].parse().unwrap(), MONTHS.iter().position(|x| *x == p[1]).unwrap() as i64 + 1, p[2].parse().unwrap());
    // Days from civil (Howard Hinnant).
    let y2 = if m <= 2 { y - 1 } else { y };
    let era = y2.div_euclid(400);
    let yoe = y2 - era * 400;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    ((era * 146097 + doe - 719468) as u64, format!("{d} {} {y}", MONTHS[m as usize - 1]))
}

fn words(s: &str) -> Vec<String> {
    s.to_lowercase().split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).map(str::to_string).collect()
}

/// LoCoMo's answer normalisation, then token F1.
fn f1(pred: &str, gold: &str) -> f32 {
    let norm = |s: &str| -> Vec<String> { words(s).into_iter().filter(|w| !matches!(w.as_str(), "a" | "an" | "the" | "and")).collect() };
    let (p, g) = (norm(pred), norm(gold));
    if p.is_empty() || g.is_empty() { return (p == g) as u8 as f32; }
    let mut gc: HashMap<&str, usize> = HashMap::new();
    for w in &g { *gc.entry(w).or_default() += 1; }
    let mut common = 0;
    for w in &p { if let Some(c) = gc.get_mut(w.as_str()) { if *c > 0 { *c -= 1; common += 1; } } }
    if common == 0 { return 0.0; }
    let (pr, rc) = (common as f32 / p.len() as f32, common as f32 / g.len() as f32);
    2.0 * pr * rc / (pr + rc)
}

struct Bm25 { docs: Vec<HashMap<String, usize>>, len: Vec<f32>, avg: f32, df: HashMap<String, usize> }
impl Bm25 {
    fn new(texts: &[String]) -> Self {
        let docs: Vec<HashMap<String, usize>> = texts.iter().map(|t| { let mut m = HashMap::new(); for w in words(t) { *m.entry(w).or_default() += 1; } m }).collect();
        let len: Vec<f32> = texts.iter().map(|t| words(t).len() as f32).collect();
        let avg = len.iter().sum::<f32>() / len.len() as f32;
        let mut df = HashMap::new();
        for d in &docs { for w in d.keys() { *df.entry(w.clone()).or_default() += 1; } }
        Bm25 { docs, len, avg, df }
    }
    fn rank(&self, q: &str) -> Vec<usize> {
        let n = self.docs.len() as f32;
        let qw = words(q);
        let mut s: Vec<(usize, f32)> = self.docs.iter().enumerate().map(|(i, d)| {
            let score = qw.iter().map(|w| {
                let (Some(&tf), Some(&df)) = (d.get(w), self.df.get(w)) else { return 0.0 };
                let idf = ((n - df as f32 + 0.5) / (df as f32 + 0.5) + 1.0).ln();
                let tf = tf as f32;
                idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * self.len[i] / self.avg))
            }).sum::<f32>();
            (i, score)
        }).collect();
        s.sort_by(|a, b| b.1.total_cmp(&a.1));
        s.into_iter().map(|(i, _)| i).collect()
    }
}

struct Q { text: String, answer: String, category: u64, evidence: Vec<usize> }

fn main() {
    let data = std::env::var("R1_DATA").expect("R1_DATA = path to locomo10.json");
    let gpu = std::env::var("R1_GPU").is_ok_and(|v| v == "1");
    let coref = std::env::var("R1_COREF").is_ok_and(|v| v == "1");
    let per_conv: usize = std::env::var("R1_PER_CONV").ok().and_then(|s| s.parse().ok()).unwrap_or(40);
    let convs: Vec<Value> = serde_json::from_str(&std::fs::read_to_string(&data).expect("read data")).expect("parse data");
    let lm = load("HuggingFaceTB/SmolLM2-360M", false);
    let big = load("HuggingFaceTB/SmolLM3-3B", gpu);
    let stop = big.encode("\n");
    const ARMS1: [&str; 4] = ["RANDOM", "BM25", "LATE", "INDEX→LATE"];
    const ARMS2: [&str; 4] = ["NONE", "ORACLE", "BM25-10", "INDEX→LATE-10"];
    let cats = [1u64, 2, 4];
    // coverage[arm][k-index][cat], f1[arm][cat]: (sum, n)
    let mut cov = [[[(0f32, 0usize); 3]; 2]; 4];
    let mut f1s = [[(0f32, 0usize); 3]; 4];
    let (mut cand_share, mut cand_n, mut judge_pairs) = (0f32, 0usize, 0u64);
    println!("R1 LoCoMo, agent keys SmolLM2-360M, reader SmolLM3-3B, coreference {}", if coref { "3B few-shot" } else { "off" });
    for (ci, conv) in convs.iter().enumerate() {
        let c = &conv["conversation"];
        let dir = PathBuf::from(format!("/tmp/claude-1000/r1-locomo-{ci}"));
        let _ = std::fs::remove_dir_all(&dir);
        let cfg = AgentConfig { key_layer: lm.model.blocks.len() - 2, kv_layers: Vec::new(),
            calibration: CALIBRATION.iter().map(|s| s.to_string()).collect(), capacity: 2048 };
        let mut agent = Agent::open(&dir, &lm, cfg).unwrap().with_mentions(Box::new(LexicalMentions));
        if coref { agent = agent.with_coref(Box::new(LmCoref { lm: &big, window: 4, max_candidates: 4, few_shot: true })); }
        // Turns in order: (dia_id, text, date label, episode).
        let (mut ids, mut texts, mut dates, mut eps): (Vec<String>, Vec<String>, Vec<String>, Vec<EpisodeId>) = Default::default();
        for s in 1.. {
            let Some(turns) = c.get(format!("session_{s}")).and_then(Value::as_array) else { break };
            let (day, label) = parse_date(c[format!("session_{s}_date_time")].as_str().unwrap());
            agent.begin_conversation();
            for t in turns {
                let mut text = format!("{}: {}", t["speaker"].as_str().unwrap(), t["text"].as_str().unwrap());
                if let Some(cap) = t.get("blip_caption").and_then(Value::as_str) { text.push_str(&format!(" [shares a photo: {cap}]")); }
                eps.push(agent.observe_at(&text, Stamp { time: day, place: String::new() }));
                ids.push(t["dia_id"].as_str().unwrap().to_string());
                texts.push(text);
                dates.push(label.clone());
            }
        }
        let n = texts.len();
        let pos: HashMap<&str, usize> = ids.iter().enumerate().map(|(i, d)| (d.as_str(), i)).collect();
        let of_ep: HashMap<(u32, u32), usize> = eps.iter().enumerate().map(|(i, e)| ((e.slot, e.generation), i)).collect();
        for e in agent.entities().iter() { let k = e.episodes.len() as u64; judge_pairs += k * k.saturating_sub(1) / 2; }
        let bm = Bm25::new(&texts);
        let qs: Vec<Q> = conv["qa"].as_array().unwrap().iter().filter_map(|q| {
            let category = q["category"].as_u64()?;
            if !cats.contains(&category) { return None; }
            // Evidence ids are sometimes malformed ("D8:6; D9:17"); split them.
            let evidence: Vec<usize> = q["evidence"].as_array()?.iter().filter_map(Value::as_str)
                .flat_map(|s| s.split(|c: char| c == ';' || c == ',' || c == ' ').map(str::trim).filter(|x| !x.is_empty()).map(str::to_string).collect::<Vec<_>>())
                .filter_map(|d| pos.get(d.as_str()).copied()).collect();
            if evidence.is_empty() { return None; }
            let answer = match &q["answer"] { Value::String(s) => s.clone(), v => v.to_string() };
            Some(Q { text: q["question"].as_str()?.to_string(), answer, category, evidence })
        }).collect();
        let mut rng = SimpleRng::new(0x51_0000 + ci as u64);
        let mut order: Vec<usize> = (0..qs.len()).collect();
        for i in (1..order.len()).rev() { let j = rng.below(i + 1); order.swap(i, j); }
        let read_set: Vec<usize> = order.iter().copied().take(per_conv).collect();
        for (qi, q) in qs.iter().enumerate() {
            let cat = cats.iter().position(|c| *c == q.category).unwrap();
            let late: Vec<usize> = agent.recall_late_scored(&q.text, n).into_iter().map(|(e, _)| of_ep[&(e.slot, e.generation)]).collect();
            let cands: Vec<usize> = agent.resolve(&q.text).iter().map(|c| of_ep[&(c.id.slot, c.id.generation)]).collect();
            cand_share += if cands.is_empty() { 1.0 } else { cands.len() as f32 / n as f32 };
            cand_n += 1;
            let index: Vec<usize> = if cands.is_empty() { late.clone() } else { late.iter().copied().filter(|i| cands.contains(i)).collect() };
            let mut random: Vec<usize> = (0..n).collect();
            for i in (1..n).rev() { let j = rng.below(i + 1); random.swap(i, j); }
            let ranked = [random, bm.rank(&q.text), late, index];
            for (a, r) in ranked.iter().enumerate() {
                for (ki, k) in [10usize, 25].iter().enumerate() {
                    let got = &r[..(*k).min(r.len())];
                    let c = &mut cov[a][ki][cat];
                    c.0 += q.evidence.iter().all(|e| got.contains(e)) as u8 as f32;
                    c.1 += 1;
                }
            }
            if !read_set.contains(&qi) { continue; }
            let notes = |sel: &[usize]| -> Recalled {
                let mut s = sel.to_vec();
                s.sort_unstable();
                Recalled { texts: s.iter().map(|&i| format!("On {}: {}", dates[i], texts[i])).collect(), ..Default::default() }
            };
            let sets: [Vec<usize>; 4] = [Vec::new(), q.evidence.clone(), ranked[1][..10.min(n)].to_vec(), ranked[3][..10.min(ranked[3].len())].to_vec()];
            let prompt = big.encode(&format!("Q: {}\nA:", q.text));
            for (a, sel) in sets.iter().enumerate() {
                let inp = TextRead.inputs(&big, &notes(sel));
                let out = big.generate(&prompt, &inp, 24, &stop);
                let f = &mut f1s[a][cat];
                f.0 += f1(&out, &q.answer);
                f.1 += 1;
                if qi == read_set[0] { eprintln!("  [{}] {} → {:?} (gold {:?})", ARMS2[a], q.text, out.trim(), q.answer); }
            }
        }
        eprintln!("conversation {ci}: {n} turns, {} questions, {} entities", qs.len(), agent.entities().len());
    }
    let pct = |x: (f32, usize)| 100.0 * x.0 / x.1.max(1) as f32;
    println!("index candidates: {:.1}% of a conversation's turns on average; update judge would need {judge_pairs} comparisons (all conversations)",
        100.0 * cand_share / cand_n as f32);
    println!("stage 1 coverage (all evidence in top-k), multi-hop / temporal / single-hop / all:");
    let all = |v: &[(f32, usize); 3]| (v.iter().map(|x| x.0).sum::<f32>(), v.iter().map(|x| x.1).sum::<usize>());
    for (a, nm) in ARMS1.iter().enumerate() {
        for (ki, k) in [10, 25].iter().enumerate() {
            let v = &cov[a][ki];
            println!("  {nm:11} @{k:2}  {:5.1} {:5.1} {:5.1} | {:5.1}", pct(v[0]), pct(v[1]), pct(v[2]), pct(all(v)));
        }
    }
    println!("stage 2 token F1 ({per_conv} questions per conversation), multi-hop / temporal / single-hop / all:");
    for (a, nm) in ARMS2.iter().enumerate() {
        let v = &f1s[a];
        println!("  {nm:14} {:5.1} {:5.1} {:5.1} | {:5.1}", pct(v[0]), pct(v[1]), pct(v[2]), pct(all(v)));
    }
    let (ix, bm) = (pct(all(&cov[3][0])), pct(all(&cov[1][0])));
    println!("INDEX→LATE @10 {ix:.1} vs BM25 @10 {bm:.1} → STRUCTURE HELPS ON REAL DATA: {}", if ix >= bm + 5.0 { "YES" } else { "NO" });
}
