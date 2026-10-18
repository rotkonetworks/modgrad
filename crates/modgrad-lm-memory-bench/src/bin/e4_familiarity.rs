//! E4 (docs/design/llm-memory.md §0c): is reinstated state *felt* as
//! familiarity? The model is asked whether it has seen a sentence before;
//! the only way to know is its own past state coming back. No text is read
//! in the product arms.
//!   cargo run --release -p modgrad-lm-memory-bench --bin e4_familiarity
//!
//! PRE-REGISTERED (written before the first run, 2026-10-10):
//! - 3 rotations r: experienced = fact_set(r) (30), lures = fact_set(r+1 mod 3)
//!   (30, same templates, different people and values). The store holds the
//!   30 experienced facts + 30 distractors. Per stored sentence: its own
//!   K/V at all 9 NoPE layers, and its centred pooled state after block 23.
//! - Trigger (CRI cosine, no query): cos between the probe sentence's centred
//!   pooled state and each stored state; θ = 95th percentile over the
//!   calibration texts' best cosines; gate g = clamp((cos − θ)/(1 − θ), 0, 1)
//!   for the best match.
//! - Probe: "{S}\nHave you seen this sentence before? Answer:" scored as
//!   " Yes" vs " No"; margin = logp(Yes) − logp(No).
//! - Arms: NONE; KV (if g > 0, the best match's K/V injected at all NoPE
//!   layers); STEER (g × its centred state added to the residual after block
//!   23); TEXT (if g > 0, "Notes: <its text>" prepended: the RAG reference,
//!   same trigger). Forced on experienced items (no trigger): own vs another
//!   stored fact's state (KV and STEER), for content specificity.
//! - Metrics: AUC of the margin (experienced vs lures) per arm; AUC of the
//!   trigger cosine alone; forced own − other mean margin.
//! - PRIMARY: KV AUC − NONE AUC > 0.10 and > 2× the pooled std across
//!   rotations → REINSTATEMENT IS FELT AS FAMILIARITY; mirror → HURTS; else
//!   NO EFFECT. Same rule reported for STEER (secondary). Specificity holds if
//!   own − other > 0 by > 2σ across rotations.
//!
//! RESULT 2026-10-10: AUC none 0.500 ± 0.029, kv 0.464 ± 0.054, steer
//! 0.614 ± 0.033, text 0.457 ± 0.034, trigger-cos 1.000 (θ ≈ 0.97; fires on
//! 30/30 experienced and 16–21/30 lures). PRIMARY KV − NONE −0.036 → NO
//! EFFECT. Secondary STEER − NONE +0.114 (pooled std 0.031) → passes the rule.
//! Specificity (forced own − other margin): kv +0.082 ± 0.030, steer +0.121 ±
//! 0.034 → both SPECIFIC but small (margins in nats ≈ 0.1).
//! Reading: the trigger knows perfectly; the model barely feels it. Caveats:
//! the probe is weak (text read is also at chance, so a 3B model doesn't make
//! recognition judgements well), and steer's AUC may partly track the gate
//! magnitude (lures fire with smaller g) rather than content. Raw stored state
//! is not a value the downstream layers can read → solve the value
//! (episodic FFN neurons, §0c).

use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory_bench::bench::{fact_set, CALIBRATION, DISTRACTORS};
use modgrad_lm_memory::{FrozenLm, LayerKv, LmInputs, NopeLayer};

const L: usize = 23;

fn mean_std(v: &[f32]) -> (f32, f32) {
    let m = v.iter().sum::<f32>() / v.len() as f32;
    (m, (v.iter().map(|x| (x - m).powi(2)).sum::<f32>() / (v.len() - 1).max(1) as f32).sqrt())
}

fn cos(a: &[f32], b: &[f32]) -> f32 {
    let d: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    d / (a.iter().map(|x| x * x).sum::<f32>().sqrt() * b.iter().map(|x| x * x).sum::<f32>().sqrt()).max(1e-8)
}

/// P(score of a random positive > score of a random negative).
fn auc(pos: &[f32], neg: &[f32]) -> f32 {
    let mut s = 0.0f32;
    for p in pos { for n in neg { s += if p > n { 1.0 } else if p == n { 0.5 } else { 0.0 }; } }
    s / (pos.len() * neg.len()) as f32
}

struct Ep { text: String, v: Vec<f32>, kv: Vec<LayerKv> }

fn main() {
    let snap = hf_cache_snapshot("HuggingFaceTB/SmolLM3-3B").expect("SmolLM3-3B snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let model = load_hf_llama_family(&snap, 512, None).unwrap();
    let lm = FrozenLm { model, tok, name: "HuggingFaceTB/SmolLM3-3B".into() };
    let nope = NopeLayer::all_from(&lm.model, 0);
    assert_eq!(nope.len(), 9, "SmolLM3 has 9 NoPE layers");
    let d = lm.model.config.model_dim.get();
    let mut center = vec![0.0f32; d];
    for t in CALIBRATION { for (c, x) in center.iter_mut().zip(lm.pooled_hidden(&lm.encode(t), L)) { *c += x / CALIBRATION.len() as f32; } }
    let state = |t: &str| -> Vec<f32> { lm.pooled_hidden(&lm.encode(t), L).iter().zip(&center).map(|(x, c)| x - c).collect() };
    let (yes, no) = (lm.encode(" Yes"), lm.encode(" No"));
    let margin = |s: &str, inputs: &LmInputs| -> f32 {
        let p = lm.encode(&format!("{s}\nHave you seen this sentence before? Answer:"));
        let r = lm.score(&p, &[yes.clone(), no.clone()], inputs);
        r[0] - r[1]
    };
    let arms = ["none", "kv", "steer", "text"];
    let mut aucs: Vec<Vec<f32>> = vec![Vec::new(); arms.len() + 1];
    let (mut spec_kv, mut spec_steer) = (Vec::new(), Vec::new());
    for r in 0..3 {
        let seen = fact_set(r);
        let lures = fact_set((r + 1) % 3);
        let store: Vec<Ep> = seen.iter().map(|f| f.statement.clone()).chain(DISTRACTORS.iter().map(|s| s.to_string()))
            .map(|text| { let toks = lm.encode(&text); Ep { v: state(&text), kv: lm.capture_kv(&toks, &nope), text } }).collect();
        let best = |v: &[f32]| -> (usize, f32) {
            store.iter().enumerate().map(|(i, e)| (i, cos(v, &e.v))).max_by(|a, b| a.1.total_cmp(&b.1)).unwrap()
        };
        let mut cal: Vec<f32> = CALIBRATION.iter().map(|t| best(&state(t)).1).collect();
        cal.sort_by(f32::total_cmp);
        let theta = cal[((cal.len() as f32 * 0.95).ceil() as usize).min(cal.len()) - 1];
        let mut m: Vec<[Vec<f32>; 2]> = (0..=arms.len()).map(|_| [Vec::new(), Vec::new()]).collect();
        let mut fired = [0usize; 2];
        for (cls, set) in [&seen, &lures].into_iter().enumerate() {
            for f in set {
                let s = &f.statement;
                let (i, c) = best(&state(s));
                let g = ((c - theta) / (1.0 - theta)).clamp(0.0, 1.0);
                fired[cls] += (g > 0.0) as usize;
                let ep = &store[i];
                let kv = if g > 0.0 { LmInputs { kv: ep.kv.clone(), ..Default::default() } } else { LmInputs::default() };
                let steer = LmInputs { steer: vec![(L, ep.v.iter().map(|x| x * g).collect())], ..Default::default() };
                let text = if g > 0.0 { LmInputs { prefix: lm.encode(&format!("Notes: {}\n", ep.text)), ..Default::default() } } else { LmInputs::default() };
                for (ai, inp) in [LmInputs::default(), kv, steer, text].iter().enumerate() { m[ai][cls].push(margin(s, inp)); }
                m[arms.len()][cls].push(c);
            }
        }
        // Forced reinstatement on experienced items: own vs another fact's state.
        let (mut own_kv, mut oth_kv, mut own_st, mut oth_st) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for (k, f) in seen.iter().enumerate() {
            let (own, other) = (&store[k], &store[(k + 7) % seen.len()]);
            own_kv += margin(&f.statement, &LmInputs { kv: own.kv.clone(), ..Default::default() });
            oth_kv += margin(&f.statement, &LmInputs { kv: other.kv.clone(), ..Default::default() });
            own_st += margin(&f.statement, &LmInputs { steer: vec![(L, own.v.clone())], ..Default::default() });
            oth_st += margin(&f.statement, &LmInputs { steer: vec![(L, other.v.clone())], ..Default::default() });
        }
        let n = seen.len() as f32;
        spec_kv.push((own_kv - oth_kv) / n);
        spec_steer.push((own_st - oth_st) / n);
        let mut line = format!("rotation {r}: θ {theta:.3}, fired seen {}/30 lures {}/30 |", fired[0], fired[1]);
        for (ai, name) in arms.iter().chain(["trigger-cos"].iter()).enumerate() {
            let a = auc(&m[ai][0], &m[ai][1]);
            aucs[ai].push(a);
            line.push_str(&format!(" {name} AUC {a:.3}"));
        }
        line.push_str(&format!(" | forced own−other: kv {:+.3} steer {:+.3}", spec_kv[r], spec_steer[r]));
        eprintln!("{line}");
    }
    println!("E4 results (3 rotations, 30 experienced vs 30 lures)");
    for (ai, name) in arms.iter().chain(["trigger-cos"].iter()).enumerate() {
        let (mu, sd) = mean_std(&aucs[ai]);
        println!("  {name:12} AUC {mu:.3} ± {sd:.3}");
    }
    let rule = |a: usize| {
        let ((ma, sa), (mn, sn)) = (mean_std(&aucs[a]), mean_std(&aucs[0]));
        let (gap, pooled) = (ma - mn, ((sa * sa + sn * sn) / 2.0).sqrt());
        let v = if gap > 0.10 && gap > 2.0 * pooled { "REINSTATEMENT IS FELT AS FAMILIARITY" }
            else if -gap > 0.10 && -gap > 2.0 * pooled { "HURTS" } else { "NO EFFECT" };
        format!("{:+.3} AUC (pooled std {pooled:.3}) → {v}", gap)
    };
    println!("PRIMARY KV − NONE: {}", rule(1));
    println!("secondary STEER − NONE: {}", rule(2));
    for (name, v) in [("kv", &spec_kv), ("steer", &spec_steer)] {
        let (mu, sd) = mean_std(v);
        println!("specificity {name}: own − other margin {mu:+.3} ± {sd:.3} → {}", if mu > 2.0 * sd && mu > 0.0 { "SPECIFIC" } else { "NOT SHOWN" });
    }
}
