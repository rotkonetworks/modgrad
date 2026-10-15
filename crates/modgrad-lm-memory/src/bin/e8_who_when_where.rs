//! E8 (ctm-lm.md §12): who / when / where across conversations. The floor:
//! what today's agent and plain baselines do on `timeline`, before any
//! identity layer exists. No night, no training: everything is same-day.
//!   cargo run --release -p modgrad-lm-memory --bin e8_who_when_where
//!   E8_MODEL=HuggingFaceTB/SmolLM3-3B   E8_WORLDS=8   E8_GATE=1 (only
//!   NONE / ORACLE / ORACLE-1)   E8_ALL=1 (add the long-context arm)
//!   E8_DUMP=1 prints world 0.
//!
//! PILOT (2026-10-15, SmolLM2-360M, 3 worlds, protocol v1): not a result;
//! it showed the benchmark was broken. Where gold was skewed (world 0: 5 of
//! 6 "at the office"; NONE 50%) and When the mirror (NONE 5.6%); same-name
//! pairs used a changeable relation, so they read as a move (Lure ORACLE
//! 50.0 ± 0 in every world); 6 items per cell (std ±25). Kept in
//! benchmarks/e8_who_when_where/pilot_360m.txt.
//!
//! PRE-REGISTERED, protocol v2 (written after the pilot, before any v2 run):
//! - Benchmark: places balanced (each hosts 3 of 12 conversations);
//!   same-name pairs use facts that can't change (born in, allergic to);
//!   worlds are independent, 8 by default (48 items per category, 32 for
//!   Alias and Lure). 4-way multiple choice, chance 25%.
//! - Scoring: calibrated, logp(c | notes) − logp(c | no notes), so answer
//!   priors cancel (the pilot's NONE numbers). NONE is reported raw, as the
//!   prior.
//! - Arms (TextRead): NONE; AGENT (today's `Agent`, plain text, recall_late
//!   top-4); STAMPED (same, turns stored as "On <day>, <place>: <text>");
//!   ORACLE (all evidence turns, stamped, time order); ORACLE-1 (only what
//!   a memory that resolves updates and identities would hand over: the
//!   latest value, the earlier value, the matching person); ALL (whole
//!   stamped transcript; optional).
//! - Evidence recall: share of questions whose evidence turns are all in
//!   the top-4, for AGENT and STAMPED.
//! - Per category: INVALID if ORACLE-1 < 60 (beyond this LM). Otherwise
//!   - RETRIEVAL TARGET if STAMPED evidence recall < 80%;
//!   - RESOLVE BEFORE READ if ORACLE-1 − ORACLE > 20 points and > 2× pooled
//!     std (the reader can't sort two notes; the memory must).
//! - Predictions: When/Where are neither (stamps fix them); Current is
//!   RESOLVE BEFORE READ on 360M (pilot: the reader takes the earlier note);
//!   Alias is a RETRIEVAL TARGET (the question names a person the fact
//!   doesn't); Lure is RESOLVE BEFORE READ.

use std::path::PathBuf;

use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::bench::CALIBRATION;
use modgrad_lm_memory::timeline::{timeline, Timeline, DAYS, KINDS, PLACES};
use modgrad_lm_memory::{Agent, AgentConfig, FrozenLm, ReadPath, Recalled, TextRead};

const ARMS: [&str; 6] = ["NONE", "AGENT", "STAMPED", "ORACLE", "ORACLE-1", "ALL"];
const NONE: usize = 0;
const AGENT: usize = 1;
const STAMPED: usize = 2;
const ORACLE: usize = 3;
const ORACLE1: usize = 4;
const ALL: usize = 5;
const K: usize = 4;

fn config(key_layer: usize) -> AgentConfig {
    AgentConfig {
        key_layer,
        kv_layers: Vec::new(),
        calibration: CALIBRATION.iter().map(|s| s.to_string()).collect(),
        capacity: 256,
    }
}

fn scores(lm: &FrozenLm, notes: &[String], question: &str, cands: &[String]) -> Vec<f32> {
    let prompt = lm.encode(&format!("Q: {question}\nA:"));
    let conts: Vec<Vec<u32>> = cands.iter().map(|c| lm.encode(&format!(" {c}"))).collect();
    let r = Recalled { texts: notes.to_vec(), ..Default::default() };
    lm.score(&prompt, &conts, &TextRead.inputs(lm, &r))
}

fn argmax(s: &[f32]) -> usize { (0..s.len()).max_by(|&a, &b| s[a].total_cmp(&s[b])).unwrap() }

fn mean_std(v: &[f32]) -> (f32, f32) {
    let m = v.iter().sum::<f32>() / v.len() as f32;
    (m, (v.iter().map(|x| (x - m).powi(2)).sum::<f32>() / (v.len() - 1).max(1) as f32).sqrt())
}

fn dump(t: &Timeline) {
    for (i, turn) in t.turns.iter().enumerate() { println!("{i:3} {}", turn.stamped()); }
    for q in &t.questions { println!("{:?}: {} {:?} ev {:?} resolved {:?}", q.kind, q.text, q.candidates, q.evidence, q.resolved); }
}

fn main() {
    let name = std::env::var("E8_MODEL").unwrap_or_else(|_| "HuggingFaceTB/SmolLM2-360M".into());
    let flag = |k: &str| std::env::var(k).is_ok_and(|v| v == "1");
    if flag("E8_DUMP") { dump(&timeline(0)); return; }
    let worlds: usize = std::env::var("E8_WORLDS").ok().and_then(|s| s.parse().ok()).unwrap_or(8);
    let (gate, all) = (flag("E8_GATE"), flag("E8_ALL"));
    let on = |a: usize| match a { AGENT | STAMPED => !gate, ALL => all, _ => true };
    let snap = hf_cache_snapshot(&name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let model = load_hf_llama_family(&snap, 2048, None).unwrap();
    let lm = FrozenLm { model, tok, name: name.clone() };
    // The late-layer index key (ctm-lm.md §10.1): next-to-last block.
    let key_layer = lm.model.blocks.len() - 2;

    // acc[arm][kind] and recall[arm][kind]: per-world fractions.
    let mut acc = vec![vec![Vec::new(); KINDS.len()]; ARMS.len()];
    let mut recall = vec![vec![Vec::new(); KINDS.len()]; ARMS.len()];
    for w in 0..worlds {
        let t = timeline(w);
        let plain: Vec<String> = t.turns.iter().map(|x| x.text.clone()).collect();
        let stamped: Vec<String> = t.turns.iter().map(|x| x.stamped()).collect();
        let agents: Vec<Option<(Agent, Vec<_>)>> = [(AGENT, &plain), (STAMPED, &stamped)].iter().map(|&(arm, texts)| {
            on(arm).then(|| {
                let dir = PathBuf::from(format!("/tmp/claude-1000/e8-{}-w{w}", ARMS[arm]));
                let _ = std::fs::remove_dir_all(&dir);
                let mut a = Agent::open(&dir, &lm, config(key_layer)).unwrap();
                let ids: Vec<_> = texts.iter().map(|x| a.observe(x)).collect();
                (a, ids)
            })
        }).collect();
        let mut right = vec![[0usize; 6]; ARMS.len()];
        let mut found = vec![[0usize; 6]; ARMS.len()];
        let mut total = [0usize; 6];
        for q in &t.questions {
            let ki = KINDS.iter().position(|k| *k == q.kind).unwrap();
            total[ki] += 1;
            let prior = scores(&lm, &[], &q.text, &q.candidates);
            right[NONE][ki] += (argmax(&prior) == 0) as usize;
            for arm in [AGENT, STAMPED, ORACLE, ORACLE1, ALL] {
                if !on(arm) { continue; }
                let notes: Vec<String> = match arm {
                    AGENT | STAMPED => {
                        let (a, ids) = agents[arm - AGENT].as_ref().unwrap();
                        let (got, r) = a.recall_late(&q.text, K);
                        found[arm][ki] += q.evidence.iter().all(|&e| got.contains(&ids[e])) as usize;
                        r.texts
                    }
                    ORACLE => q.evidence.iter().map(|&i| stamped[i].clone()).collect(),
                    ORACLE1 => q.resolved.iter().map(|&i| stamped[i].clone()).collect(),
                    _ => stamped.clone(),
                };
                let s = scores(&lm, &notes, &q.text, &q.candidates);
                let cal: Vec<f32> = s.iter().zip(&prior).map(|(a, b)| a - b).collect();
                right[arm][ki] += (argmax(&cal) == 0) as usize;
            }
        }
        eprintln!("world {w}: {}", ARMS.iter().enumerate().filter(|(a, _)| on(*a)).map(|(ai, a)| format!("{a} {:?}", right[ai])).collect::<Vec<_>>().join(" | "));
        for ai in 0..ARMS.len() {
            for ki in 0..KINDS.len() {
                acc[ai][ki].push(right[ai][ki] as f32 / total[ki] as f32);
                recall[ai][ki].push(found[ai][ki] as f32 / total[ki] as f32);
            }
        }
    }

    println!("E8 v2 who/when/where, {name}, {worlds} worlds × 32 questions, chance 25%, calibrated scoring, recall top-{K}");
    println!("({} days × 2 conversations, places {:?})", DAYS.len(), PLACES);
    print!("{:16}", "");
    for k in KINDS { print!("{:>14}", format!("{k:?}")); }
    println!();
    let row = |label: String, v: &Vec<Vec<f32>>| {
        print!("{label:16}");
        for vk in v { let (m, s) = mean_std(vk); print!("{:>14}", format!("{:.1} ± {:.1}", m * 100.0, s * 100.0)); }
        println!();
    };
    for (ai, a) in ARMS.iter().enumerate() {
        if !on(ai) { continue; }
        row(if ai == NONE { "NONE (raw)".into() } else { a.to_string() }, &acc[ai]);
    }
    for ai in [AGENT, STAMPED] {
        if on(ai) { row(format!("{} ev.recall", ARMS[ai]), &recall[ai]); }
    }
    for (ki, k) in KINDS.iter().enumerate() {
        let (o, o1) = (mean_std(&acc[ORACLE][ki]), mean_std(&acc[ORACLE1][ki]));
        let mut v = Vec::new();
        if o1.0 < 0.60 { v.push("INVALID: beyond this LM (ORACLE-1 < 60)".to_string()); }
        else {
            if on(STAMPED) {
                let r = mean_std(&recall[STAMPED][ki]).0;
                if r < 0.80 { v.push(format!("RETRIEVAL TARGET (STAMPED evidence recall {:.1})", r * 100.0)); }
            }
            let gap = o1.0 - o.0;
            let pooled = ((o.1.powi(2) + o1.1.powi(2)) / 2.0).sqrt();
            let resolve = gap > 0.20 && gap > 2.0 * pooled;
            v.push(format!("ORACLE-1 − ORACLE {:+.1} (pooled std {:.1}){}", gap * 100.0, pooled * 100.0,
                if resolve { " → RESOLVE BEFORE READ" } else { "" }));
        }
        println!("{:9} {}", format!("{k:?}"), v.join("; "));
    }
}
