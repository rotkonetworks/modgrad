//! R4a (ctm-lm.md §15): time at write time on real conversation. R1: on
//! LoCoMo's temporal questions the 3B reader reaches token F1 27.8 even
//! with the evidence turns in hand, and 18.8 from BM25's top 10. The turns
//! say "yesterday", "last Friday", "next month"; the note's session date is
//! there ("On 8 May 2023: …") but the reader has to do the calendar
//! arithmetic itself. Resolving the expressions when a turn is stored
//! (`RuleTimeResolver`, `annotate`: the same path as `Agent::note`) hands
//! it the absolute date instead.
//!   cargo run --release -p modgrad-lm-memory-bench --bin r4a_time
//!   R4_DATA (path to locomo10.json), R4_GPU=1 (with --features rocm)
//!
//! PRE-REGISTERED (written 2026-10-19, before the first run):
//! - Questions: LoCoMo category 2 (temporal), all 321 whose evidence
//!   resolves (R1's loader). The rules were written from general English
//!   plus a look at 12 temporal questions of conversation 0 and a count of
//!   which expressions occur in temporal evidence turns (249 of 374 have
//!   one: last week 58, yesterday 45, next month 22, last Friday 17, …).
//! - Resolution (rule-based, v1): a day for yesterday / today / tonight /
//!   tomorrow / last night / N days ago / last|next|this <weekday> / a bare
//!   weekday (most recent before the date, the next one if the sentence is
//!   about the future); "the week before|of|after <date>" for last / this /
//!   next week, "the week of <date − 7N>" for N weeks ago; "the weekend of
//!   <Saturday>"; "<Month> <year>" for last / this / next month and N
//!   months ago; "<year>" for last / this / next year and N years ago.
//!   Vague ones (a few days ago, recently) are left. Rendering: the
//!   resolution in parentheses after the expression, original words kept:
//!   "On 8 May 2023: Caroline: I went to a LGBTQ support group yesterday
//!   (7 May 2023) and …". Retrieval keys stay on the original text.
//! - Reader: SmolLM3-3B, R1's prompt (notes in time order via `TextRead`,
//!   then "Q: …\nA:", greedy ≤ 24 tokens), token F1 (LoCoMo
//!   normalisation). Paired arms over identical turn sets: ORACLE (the
//!   evidence turns) vs ORACLE+TIME; BM25-10 (top 10 by BM25 over the
//!   original text) vs BM25-10+TIME.
//! - Reported: mean F1 per arm on all 321 and on the RESOLVABLE subset
//!   (some evidence turn has a resolution); per-question wins / ties /
//!   losses of +TIME against its pair; how many of all turns get a
//!   resolution; 60 sampled resolutions (log) checked by hand for
//!   correctness against the session date.
//! - TIME AT WRITE HELPS if BM25-10+TIME ≥ BM25-10 + 5 F1 (all 321).
//! - Predictions: ORACLE ≈ 28 → ORACLE+TIME ≈ 40; BM25-10 ≈ 19 → +TIME ≈
//!   26: YES. Wins outnumber losses ≥ 3 : 1. Gains come from day-precise
//!   answers ("7 May 2023"); week answers gain less (the gold is "the week
//!   before 9 June 2023", which the reader can already copy from the
//!   date), and answers given as years or durations ("4 years") not at
//!   all. Hand check: ≥ 90% of sampled resolutions correct; bare weekdays
//!   and habitual uses are the expected errors.
//!
//! RESULT (2026-10-19, GPU, 3h18 of which most queued): TIME AT WRITE
//! HELPS: YES. 320 questions (one fewer than the pre-registration's count:
//! that count was of evidence ids, not of loaded questions); 233
//! resolvable. Token F1 all / resolvable: ORACLE 26.7 / 23.6 → ORACLE+TIME
//! 42.3 / 44.9; BM25-10 20.0 / 18.7 → BM25-10+TIME 30.3 / 32.3 (+10.3, bar
//! +5). Wins / ties / losses: oracle 158 / 132 / 30, BM25 130 / 169 / 21
//! (≥ 3 : 1, as predicted). The predictions were low on the gains (+15.6
//! oracle vs ≈ +12, +10.3 BM25 vs ≈ +7). 463 of 5882 turns (7.9%) get a
//! resolution. Hand check: the sampler drew 29 resolutions, not 60 (1 in
//! 20 of 463 turns); all 29 are right against the session date (one
//! arguable: "last weekend" said on a Sunday → the weekend 8 days back).
//! Most losses are the metric, not the resolution: the reader now answers
//! the right absolute date ("21 January 2022") where the gold is relative
//! ("The Friday before 23 January, 2022") and an earlier wrong answer
//! that copied the session date shared more tokens with it. So F1
//! understates the gain. Not run: a model-based resolver (the rules leave
//! little visible error at this sample size).

use std::path::PathBuf;

use modgrad_compute::neuron::SimpleRng;
use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::time::RuleTimeResolver;
use modgrad_lm_memory::{FrozenLm, ReadPath, Recalled, TextRead};
use modgrad_lm_memory_bench::locomo::{f1, load as load_locomo, Bm25};
use modgrad_memory::entity::{annotate, TimeResolver};

fn load(name: &str, gpu: bool) -> FrozenLm {
    let snap = hf_cache_snapshot(name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    #[allow(unused_mut)]
    let mut model = load_hf_llama_family_bf16(&snap, 4096, None).unwrap();
    if gpu {
        #[cfg(feature = "rocm")]
        { model.upload_weights_to_device().expect("upload"); }
        #[cfg(not(feature = "rocm"))]
        panic!("R4_GPU needs --features rocm");
    }
    FrozenLm { model, tok, name: name.into() }
}

const ARMS: [&str; 4] = ["ORACLE", "ORACLE+TIME", "BM25-10", "BM25-10+TIME"];

fn main() {
    let data = std::env::var("R4_DATA").expect("R4_DATA = path to locomo10.json");
    let gpu = std::env::var("R4_GPU").is_ok_and(|v| v == "1");
    let convs = load_locomo(&data, &[2]);
    let big = load("HuggingFaceTB/SmolLM3-3B", gpu);
    let stop = big.encode("\n");
    let resolver = RuleTimeResolver;
    // f1[arm][subset]: all, resolvable.
    let mut f1s = [[(0f32, 0usize); 2]; 4];
    // wins / ties / losses of +TIME over its pair: [oracle, bm25].
    let mut wtl = [[0usize; 3]; 2];
    let (mut turns_total, mut turns_resolved) = (0usize, 0usize);
    let mut samples: Vec<String> = Vec::new();
    let mut rng = SimpleRng::new(0x54_0000);
    let mut out = String::new();
    for (ci, conv) in convs.iter().enumerate() {
        let texts: Vec<String> = conv.turns.iter().map(|t| t.text.clone()).collect();
        let notes: Vec<String> = conv.turns.iter().map(|t| {
            let refs = resolver.resolve(&t.text, t.day);
            turns_total += 1;
            if !refs.is_empty() {
                turns_resolved += 1;
                if rng.below(20) == 0 && samples.len() < 60 {
                    samples.push(format!("[{}] {} | {}", t.date, refs.iter().map(|r| format!("{:?} → {}", &t.text[r.start..r.end], r.resolved)).collect::<Vec<_>>().join("; "), t.text));
                }
            }
            annotate(&t.text, &refs)
        }).collect();
        let bm = Bm25::new(&texts);
        for q in &conv.questions {
            let resolvable = q.evidence.iter().any(|&e| notes[e] != texts[e]);
            let render = |sel: &[usize], time: bool| -> Recalled {
                let mut s = sel.to_vec();
                s.sort_unstable();
                Recalled { texts: s.iter().map(|&i| format!("On {}: {}", conv.turns[i].date, if time { &notes[i] } else { &texts[i] })).collect(), ..Default::default() }
            };
            let top: Vec<usize> = bm.rank(&q.text).into_iter().take(10).collect();
            let sets = [(&q.evidence, false), (&q.evidence, true), (&top, false), (&top, true)];
            let prompt = big.encode(&format!("Q: {}\nA:", q.text));
            let mut got = [0f32; 4];
            for (a, (sel, time)) in sets.iter().enumerate() {
                let inp = TextRead.inputs(&big, &render(sel, *time));
                let ans = big.generate(&prompt, &inp, 24, &stop);
                got[a] = f1(&ans, &q.answer);
                for (s, on) in [(0, true), (1, resolvable)] { if on { f1s[a][s].0 += got[a]; f1s[a][s].1 += 1; } }
                out.push_str(&format!("c{ci} [{}] {} → {:?} (gold {:?}) F1 {:.2}\n", ARMS[a], q.text, ans.trim(), q.answer, got[a]));
            }
            for (p, (x, y)) in [(got[1], got[0]), (got[3], got[2])].iter().enumerate() {
                wtl[p][if x > y { 0 } else if x == y { 1 } else { 2 }] += 1;
            }
        }
        eprintln!("conversation {ci}: {} turns, {} temporal questions", conv.turns.len(), conv.questions.len());
    }
    let dir = PathBuf::from("benchmarks/r4a_time");
    let _ = std::fs::create_dir_all(&dir);
    let _ = std::fs::write(dir.join("answers.txt"), &out);
    let _ = std::fs::write(dir.join("resolutions_sample.txt"), samples.join("\n") + "\n");
    let pct = |x: (f32, usize)| 100.0 * x.0 / x.1.max(1) as f32;
    println!("R4a time at write time, LoCoMo temporal questions, reader SmolLM3-3B, rule-based resolver");
    println!("turns with a resolution: {turns_resolved} of {turns_total} ({:.1}%)", 100.0 * turns_resolved as f32 / turns_total as f32);
    println!("token F1, all ({}) / resolvable ({}):", f1s[0][0].1, f1s[0][1].1);
    for (a, nm) in ARMS.iter().enumerate() { println!("  {nm:14} {:5.1} {:5.1}", pct(f1s[a][0]), pct(f1s[a][1])); }
    for (p, nm) in ["ORACLE", "BM25-10"].iter().enumerate() {
        println!("  {nm}+TIME vs {nm}: wins {} / ties {} / losses {}", wtl[p][0], wtl[p][1], wtl[p][2]);
    }
    let (t, b) = (pct(f1s[3][0]), pct(f1s[2][0]));
    println!("BM25-10+TIME {t:.1} vs BM25-10 {b:.1} → TIME AT WRITE HELPS: {}", if t >= b + 5.0 { "YES" } else { "NO" });
}
