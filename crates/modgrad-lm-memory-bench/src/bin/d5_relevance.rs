//! D5 (ctm-lm.md §15): only read memory when recall finds something
//! relevant. On 3B the moment K/V read costs +0.136 nats on unrelated text
//! with context present (D2), trained or not; the sink isn't why (D3); a
//! fixed logit bias trades it against recall (D4). The system-level fix
//! needs no training: the agent's recall scores every stored episode
//! against the cue, and a `Relevance` gate (`recall::MinScore`, an absolute
//! late-interaction score; `recall::AboveStore`, standard deviations above
//! the store's mean score for this cue) decides what may reach the model.
//! Nothing admitted, nothing injected.
//!   cargo run --release -p modgrad-lm-memory-bench --bin d5_relevance   (D5_GPU=1 with --features rocm)
//!
//! PRE-REGISTERED (written 2026-10-19, before the first run):
//! - SmolLM3-3B bf16, moments after block 25, E20's trained read. One
//!   `Agent` per world (key layer = blocks − 2, `LexicalMentions`; keys
//!   centred on `TRAIN_FILLER`, disjoint from the off-cue sentences and from
//!   every world's turns) observes all the world's turns with their stamps.
//!   Recall = `Agent::recall_relevant_scored(cue, 6, gate)` (entity index,
//!   then MaxSim; the gate sees every stored episode's score).
//! - Sets: E8 dev worlds 0–7 (selection) and held-out worlds 0–7 (check).
//! - Off-cue (drift): the cue is each `CALIBRATION` sentence itself, against
//!   the world's store; the measure is D2's (sentence NLL after its first
//!   token, CTX+KV − CTX, nats, CTX = neutral distractor text). Two arms:
//!   DRAW — D2's items (4 seeded draws of 6 turns per world), injected iff
//!   the gate admits anything for this sentence (all-or-nothing; ungated it
//!   reproduces D2's +0.136); RECALL — the admitted turns among the top 6
//!   recalled are injected (CTX cut to the length of the top 6 as notes).
//! - On-cue (recall): E9's questions (with resolved turns), cue = the
//!   question, calibrated 4-way, mean over the 6 categories (D4's measure).
//!   ORACLE — the resolved turns' moments, injected iff the gate admits
//!   anything; RECALL — the admitted turns among the top 6. A closed gate
//!   counts as a miss.
//! - Gates: ADMIT-ALL; MinScore τ ∈ {0.1, 0.2, …, 0.9}; AboveStore
//!   z ∈ {0, 0.5, 1, 1.5, 2, 2.5, 3}. Reported per gate: off-cue admit rate,
//!   drift (DRAW, RECALL), recall (ORACLE, RECALL).
//! - Separability (primary diagnostic): AUROC of the top-1 score, on-cue
//!   questions vs off-cue sentences, for the absolute score and its z.
//! - Selection (dev): per family, the loosest threshold with DRAW drift
//!   ≤ +0.05. THE GATE FIXES DRIFT if, for some family, that threshold also
//!   keeps ORACLE recall within 2 points of ADMIT-ALL on dev, and on
//!   held-out it again has DRAW drift ≤ +0.05 and ORACLE recall within 2
//!   points of held-out ADMIT-ALL. RECALL arms are reported with the same
//!   thresholds (no bar: retrieval quality on 3B keys is not the question).
//! - Predictions: AUROC ≈ 0.95 absolute, ≈ 0.97 z (questions name a stored
//!   person; off-cue sentences share only register with the stores'
//!   distractor turns, which may score them moderately high). Both families
//!   pass; at the selected threshold the off-cue admit rate is ≤ 10% and
//!   ORACLE recall loses ≤ 1 point. RECALL-arm drift falls with the admit
//!   rate and with fewer rows.
//!
//! RESULT (2026-10-19): THE GATE FIXES DRIFT: NO, and the premise fails.
//! Late-interaction scores on 3B keys (layer 34) don't separate relevant
//! from unrelated: off-cue sentences outscore the questions' best episode
//! (dev top-1 median 0.48 off-cue vs 0.42 on-cue; AUROC 0.29 absolute, 0.58
//! as z; held-out 0.67 / 0.75). Every threshold that brings DRAW drift under
//! +0.05 shuts the questions out too: MinScore selected τ 0.6 (dev drift
//! +0.005, ORACLE recall 0.7 vs 99.7; held-out 9.0 vs 96.9), AboveStore
//! selected z 2.5 (dev +0.038, recall 50.0; held-out +0.014, 60.4).
//! Ungated, DRAW reproduces D2 (+0.136 dev; held-out +0.104); the RECALL
//! arm drifts less (+0.073 dev, +0.090 held-out) but recall-through-MaxSim
//! reads only 74 / 71 (the 3B keys retrieve poorly, as R1 found for 360M).
//! Why: the off-cue sentences are full declaratives in the register of the
//! stores' distractor turns ("The museum has a room full of old maps." vs
//! "The museum has a new exhibition."), so MaxSim finds near-paraphrases;
//! questions are short, half function words, and the entity filter
//! restricts them to one person's turns. Wrong predictions: AUROC (0.95 /
//! 0.97 predicted), both families passing, ≤ 10% admit, ≤ 1 point recall.
//! The similarity a retriever ranks by is not a relevance signal; a gate
//! needs a calibrated one (a cue that asks about something stored —
//! entities named, a question form — or a learned relevance head), and the
//! read itself has to be quiet when what it is handed is beside the point
//! (D6).

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use modgrad_compute::neuron::SimpleRng;
use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::kv_read::MomentKvRead;
use modgrad_lm_memory::mentions::LexicalMentions;
use modgrad_lm_memory::recall::{AboveStore, AdmitAll, MinScore, Relevance};
use modgrad_lm_memory::{Agent, AgentConfig, FrozenLm, LmInputs, ReadPath, Recalled, TextRead};
use modgrad_lm_memory_bench::bench::{CALIBRATION, DISTRACTORS, TRAIN_FILLER};
use modgrad_lm_memory_bench::moment_read::{header, world, World};
use modgrad_lm_memory_bench::timeline::{heldout_timeline, timeline, Timeline, KINDS, PLACES};
use modgrad_memory::episode::{EpisodeId, Stamp};

const TAUS: [f32; 9] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9];
const ZS: [f32; 7] = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0];
const K: usize = 6;

fn scores(lm: &FrozenLm, inp: &LmInputs, q: &str, cands: &[String]) -> Vec<f32> {
    let prompt = lm.encode(&format!("Q: {q}\nA:"));
    let conts: Vec<Vec<u32>> = cands.iter().map(|c| lm.encode(&format!(" {c}"))).collect();
    lm.score(&prompt, &conts, inp)
}
fn argmax(s: &[f32]) -> usize { (0..s.len()).max_by(|&a, &b| s[a].total_cmp(&s[b])).unwrap() }

/// Probability a random positive outscores a random negative (ties half).
fn auroc(pos: &[f32], neg: &[f32]) -> f32 {
    let mut w = 0f64;
    for p in pos { for n in neg { w += if p > n { 1.0 } else if p == n { 0.5 } else { 0.0 }; } }
    (w / (pos.len() * neg.len()).max(1) as f64) as f32
}

/// Per gate, accumulated over a set.
#[derive(Default, Clone)]
struct Acc {
    off_n: usize, off_admit: usize,
    draw_shift: f64, draw_n: usize,
    rec_shift: f64,
    oracle: [(usize, usize); 6], recall: [(usize, usize); 6],
}
fn mean6(a: &[(usize, usize); 6]) -> f32 { 100.0 * a.iter().map(|(r, c)| *r as f32 / (*c).max(1) as f32).sum::<f32>() / 6.0 }

struct SetOut { acc: Vec<Acc>, on_top: Vec<(f32, f32)>, off_top: Vec<(f32, f32)> }

/// Top-1 score and its z against the whole store.
fn top_and_z(ranked: &[(EpisodeId, f32)], store: &[f32]) -> (f32, f32) {
    let top = ranked.first().map(|x| x.1).unwrap_or(f32::NEG_INFINITY);
    let n = store.len() as f32;
    let m = store.iter().sum::<f32>() / n;
    let sd = (store.iter().map(|s| (s - m) * (s - m)).sum::<f32>() / n).sqrt().max(1e-8);
    (top, (top - m) / sd)
}

fn run_set(lm: &FrozenLm, read: &MomentKvRead, layer: usize, make: fn(usize) -> Timeline, set: &str, gates: &[Box<dyn Relevance>]) -> SetOut {
    let neutral_all: Vec<u32> = DISTRACTORS.iter().flat_map(|t| lm.encode(&format!("{t}\n"))).collect();
    let cal: Vec<Vec<u32>> = CALIBRATION.iter().map(|t| lm.encode(t)).collect();
    let nll1 = |k: &Vec<u32>, inp: &LmInputs| -lm.score(&k[..1], &[k[1..].to_vec()], inp)[0] as f64;
    let kv = |rows: &[f32], prefix: Vec<u32>| LmInputs { prefix, kv_prefix: Some(Arc::new(read.prepare(rows))), ..Default::default() };
    let none = LmInputs::default();
    let mut acc = vec![Acc::default(); gates.len()];
    let (mut on_top, mut off_top) = (Vec::new(), Vec::new());
    for wi in 0..8 {
        let w: World = world(lm, layer, make(wi));
        let dir = PathBuf::from(format!("/tmp/claude-1000/d5-{set}-w{wi}"));
        let _ = std::fs::remove_dir_all(&dir);
        let cfg = AgentConfig { key_layer: lm.model.blocks.len() - 2, kv_layers: Vec::new(),
            calibration: TRAIN_FILLER.iter().map(|s| s.to_string()).collect(), capacity: 256 };
        let mut agent = Agent::open(&dir, lm, cfg).unwrap().with_mentions(Box::new(LexicalMentions));
        let mut turn_of: HashMap<EpisodeId, usize> = HashMap::new();
        let mut session = usize::MAX;
        for (i, turn) in w.t.turns.iter().enumerate() {
            if turn.session != session { agent.begin_conversation_at(&header(turn.day, turn.place)); session = turn.session; }
            turn_of.insert(agent.observe_at(&turn.text, Stamp { time: turn.session as u64, place: PLACES[turn.place].into() }), i);
        }
        // What each gate admits for a cue: a prefix of the top K (gates
        // filter monotonically), as its length.
        let admitted = |cue: &str| -> (Vec<usize>, Vec<usize>, (f32, f32)) {
            let ranked = agent.recall_relevant_scored(cue, usize::MAX, &AdmitAll);
            let store: Vec<f32> = agent.recall_late_scored(cue, usize::MAX).into_iter().map(|(_, s)| s).collect();
            let top: Vec<usize> = ranked.iter().take(K).map(|(e, _)| turn_of[e]).collect();
            let lens: Vec<usize> = gates.iter().map(|g| {
                let a: Vec<EpisodeId> = g.admit(ranked.clone(), &store).into_iter().take(K).map(|(e, _)| e).collect();
                debug_assert!(a.iter().zip(&top).all(|(e, t)| turn_of[e] == *t));
                a.len()
            }).collect();
            (top, lens, top_and_z(&ranked, &store))
        };
        // Off-cue.
        let mut rng = SimpleRng::new(0xD1_0000 + wi as u64);
        let draws: Vec<Vec<usize>> = (0..4).map(|_| {
            let mut turns: Vec<usize> = Vec::new();
            while turns.len() < 6 { let j = rng.below(w.t.turns.len()); if !turns.contains(&j) { turns.push(j); } }
            turns
        }).collect();
        let notes_len = |turns: &[usize]| TextRead.inputs(lm, &Recalled { texts: turns.iter().map(|&t| w.t.turns[t].stamped()).collect(), ..Default::default() }).prefix.len().min(neutral_all.len());
        for (si, sent) in CALIBRATION.iter().enumerate() {
            let (top, lens, tz) = admitted(sent);
            off_top.push(tz);
            for (g, a) in acc.iter_mut().enumerate() { a.off_n += 1; a.off_admit += (lens[g] > 0) as usize; }
            // DRAW: D2's items, per sentence.
            for d in &draws {
                let ctx = neutral_all[..notes_len(d)].to_vec();
                let rows: Vec<f32> = d.iter().flat_map(|&i| w.moments[i].rows.clone()).collect();
                let shift = nll1(&cal[si], &kv(&rows, ctx.clone())) - nll1(&cal[si], &LmInputs { prefix: ctx, ..Default::default() });
                for (g, a) in acc.iter_mut().enumerate() { a.draw_n += 1; if lens[g] > 0 { a.draw_shift += shift; } }
            }
            // RECALL: the admitted prefix of the top K.
            let ctx = neutral_all[..notes_len(&top)].to_vec();
            let base = nll1(&cal[si], &LmInputs { prefix: ctx.clone(), ..Default::default() });
            let mut by_len: HashMap<usize, f64> = HashMap::new();
            for (g, a) in acc.iter_mut().enumerate() {
                let m = lens[g];
                if m == 0 { continue; }
                let s = *by_len.entry(m).or_insert_with(|| {
                    let rows: Vec<f32> = top[..m].iter().flat_map(|&i| w.moments[i].rows.clone()).collect();
                    nll1(&cal[si], &kv(&rows, ctx.clone())) - base
                });
                a.rec_shift += s;
            }
        }
        // On-cue.
        for q in &w.t.questions {
            if q.resolved.is_empty() { continue; }
            let k = KINDS.iter().position(|x| *x == q.kind).unwrap();
            let (top, lens, tz) = admitted(&q.text);
            on_top.push(tz);
            let prior = scores(lm, &none, &q.text, &q.candidates);
            let right = |rows: &[f32]| {
                let s = scores(lm, &kv(rows, Vec::new()), &q.text, &q.candidates);
                argmax(&s.iter().zip(&prior).map(|(a, c)| a - c).collect::<Vec<_>>()) == 0
            };
            let oracle_rows: Vec<f32> = q.resolved.iter().flat_map(|&i| w.moments[i].rows.clone()).collect();
            let oracle_right = right(&oracle_rows);
            let mut by_len: HashMap<usize, bool> = HashMap::new();
            for (g, a) in acc.iter_mut().enumerate() {
                let m = lens[g];
                a.oracle[k].1 += 1;
                a.recall[k].1 += 1;
                if m == 0 { continue; }
                a.oracle[k].0 += oracle_right as usize;
                let r = *by_len.entry(m).or_insert_with(|| right(&top[..m].iter().flat_map(|&i| w.moments[i].rows.clone()).collect::<Vec<_>>()));
                a.recall[k].0 += r as usize;
            }
        }
        let a0 = &acc[0];
        eprintln!("{set} world {wi}: admit-all draw {:+.4} recall-arm {:+.4} | oracle {:.1} recall {:.1}",
            a0.draw_shift / a0.draw_n as f64, a0.rec_shift / a0.off_n as f64, mean6(&a0.oracle), mean6(&a0.recall));
    }
    SetOut { acc, on_top, off_top }
}

fn main() {
    let name = "HuggingFaceTB/SmolLM3-3B";
    let layer = 25;
    let snap = hf_cache_snapshot(name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    #[allow(unused_mut)]
    let mut model = load_hf_llama_family_bf16(&snap, 2048, None).unwrap();
    if std::env::var("D5_GPU").is_ok_and(|v| v == "1") {
        #[cfg(feature = "rocm")]
        { model.upload_weights_to_device().expect("upload"); }
        #[cfg(not(feature = "rocm"))]
        panic!("D5_GPU needs --features rocm");
    }
    let lm = FrozenLm { model, tok, name: name.into() };
    let (stored, read): (String, MomentKvRead) = bincode::deserialize(&std::fs::read("benchmarks/e20_kv_read_3b/read_seed0.bin").expect("E20 read")).expect("decode");
    assert_eq!(stored, name);
    let mut gates: Vec<Box<dyn Relevance>> = vec![Box::new(AdmitAll)];
    let mut labels = vec!["admit-all".to_string()];
    for t in TAUS { gates.push(Box::new(MinScore(t))); labels.push(format!("score≥{t:.1}")); }
    for z in ZS { gates.push(Box::new(AboveStore { z })); labels.push(format!("z≥{z:.1}")); }
    let families: [(&str, std::ops::Range<usize>); 2] = [("MinScore", 1..1 + TAUS.len()), ("AboveStore", 1 + TAUS.len()..gates.len())];

    println!("D5 relevance gate, {name} layer {layer}, E20 trained read; off-cue = CALIBRATION sentences, on-cue = E9 questions");
    let mut outs = Vec::new();
    for (set, make) in [("dev", timeline as fn(usize) -> Timeline), ("held-out", heldout_timeline)] {
        let o = run_set(&lm, &read, layer, make, set, &gates);
        let pos: Vec<f32> = o.on_top.iter().map(|x| x.0).collect();
        let neg: Vec<f32> = o.off_top.iter().map(|x| x.0).collect();
        let posz: Vec<f32> = o.on_top.iter().map(|x| x.1).collect();
        let negz: Vec<f32> = o.off_top.iter().map(|x| x.1).collect();
        let q = |v: &[f32], p: f32| { let mut s = v.to_vec(); s.sort_by(f32::total_cmp); s[((s.len() - 1) as f32 * p) as usize] };
        println!("{set}: top-1 score on-cue p5/p50 {:.3}/{:.3}, off-cue p50/p95 {:.3}/{:.3}; AUROC score {:.3}, z {:.3} (z on p5 {:.2}, off p95 {:.2})",
            q(&pos, 0.05), q(&pos, 0.5), q(&neg, 0.5), q(&neg, 0.95), auroc(&pos, &neg), auroc(&posz, &negz), q(&posz, 0.05), q(&negz, 0.95));
        println!("  gate        admit | drift DRAW  RECALL | recall ORACLE RECALL   (ORACLE per kind)");
        for (g, a) in o.acc.iter().enumerate() {
            println!("  {:11} {:5.1}% | {:+.4} {:+.4} | {:5.1} {:5.1}   ({})", labels[g], 100.0 * a.off_admit as f32 / a.off_n as f32,
                a.draw_shift / a.draw_n as f64, a.rec_shift / a.off_n as f64, mean6(&a.oracle), mean6(&a.recall),
                a.oracle.iter().map(|(x, c)| format!("{:.0}", 100.0 * *x as f32 / (*c).max(1) as f32)).collect::<Vec<_>>().join(" / "));
        }
        outs.push(o);
    }
    let drift = |o: &SetOut, g: usize| (o.acc[g].draw_shift / o.acc[g].draw_n as f64) as f32;
    let rec = |o: &SetOut, g: usize| mean6(&o.acc[g].oracle);
    let mut fixes = false;
    for (fam, range) in families {
        // Loosest threshold first (thresholds ascend).
        let pick = range.clone().find(|&g| drift(&outs[0], g) <= 0.05);
        match pick {
            None => println!("{fam}: no threshold has dev drift ≤ +0.05"),
            Some(g) => {
                let dev_ok = rec(&outs[0], g) >= rec(&outs[0], 0) - 2.0;
                let ho_ok = drift(&outs[1], g) <= 0.05 && rec(&outs[1], g) >= rec(&outs[1], 0) - 2.0;
                println!("{fam}: selected {} — dev drift {:+.4} recall {:.1} (admit-all {:.1}) {} | held-out drift {:+.4} recall {:.1} (admit-all {:.1}) {}",
                    labels[g], drift(&outs[0], g), rec(&outs[0], g), rec(&outs[0], 0), if dev_ok { "ok" } else { "LOSES RECALL" },
                    drift(&outs[1], g), rec(&outs[1], g), rec(&outs[1], 0), if ho_ok { "ok" } else { "FAILS" });
                fixes |= dev_ok && ho_ok;
            }
        }
    }
    println!("THE GATE FIXES DRIFT: {}", if fixes { "YES" } else { "NO" });
}
