//! E13 (ctm-lm.md §14): replay a turn's true per-layer K/V. A turn's keys
//! and values at the upper layers were computed in its live conversation,
//! so the key of "She" at layer 28 already attended to "Ansel". Stored as
//! is (DeepSeek's persistent KV cache, `moments::TurnKv`) and replayed as a
//! memory prefix: no projection, no training. Does that carry the context
//! that E11's read (projected from layer-22 states) didn't?
//!   cargo run --release -p modgrad-lm-memory-bench --bin e13_true_kv
//!
//! PRE-REGISTERED (written 2026-10-18, before the first run):
//! - SmolLM2-360M bf16, frozen, nothing trained; one deterministic run.
//! - E10 questions (worlds 0–7) and E9 questions (E8 dev worlds 0–7). Memory
//!   = the answer-stating turns only (E10: fact turns; E9: resolved turns),
//!   never their conversation's other turns.
//! - Arms: TEXT-1 (those turns as notes); TEXT-CONV (E10 only: their whole
//!   conversations as text); KV-PROJ (E11's untrained projected read, layer
//!   22 → 23–31); TRUE-UPPER (the turns' captured K/V at layers 23–31);
//!   TRUE-ALL (captured K/V at every layer).
//! - Calibrated 4-way (no-notes prior), raw beside it.
//! - CARRIES CONTEXT if, on Pronoun (the valid E10 kind), TRUE-ALL − TEXT-1
//!   > 20 points. Ellipsis reported (invalid in E10: TEXT-CONV < 60).
//! - Prediction: TRUE-ALL ≈ 62 on Pronoun (between TEXT-1 48 and TEXT-CONV
//!   69), TRUE-UPPER lower; on E9's questions TRUE-ALL ≈ TEXT-1.
//!
//! RESULT (2026-10-18): CARRIES CONTEXT: NO. Pronoun TEXT-1 47.9, TEXT-CONV
//! 68.8, KV-PROJ 52.1, TRUE-UPPER 54.2, TRUE-ALL 50.0 (+2.1). On E9's
//! questions TRUE-ALL = TEXT-1 calibrated and nearly raw (93.8 / 81.2 / 100
//! / 100 / 90.6 / 100 vs 93.8 / 77.1 / …): replaying a turn's true K/V is
//! having its text in context, and no more. The referent of "She" is not in
//! a form a question about "Ansel" can find; coreference has to be resolved
//! at write time, in the index (as names are), not left to the read.

use std::sync::Arc;

use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory_bench::contextual::{contextual, CKINDS};
use modgrad_lm_memory::kv_read::MomentKvRead;
use modgrad_lm_memory_bench::moment_read::header;
use modgrad_lm_memory::moments::{capture_session, capture_session_kv, Moment, TurnKv};
use modgrad_lm_memory_bench::timeline::{timeline, Turn, KINDS};
use modgrad_lm_memory::{FrozenLm, LmInputs, ReadPath, Recalled, TextRead};

const L: usize = 22;

/// A conversation-structured world with each turn's moment and true K/V.
struct Cap { turns: Vec<Turn>, moments: Vec<Moment>, kv: Vec<TurnKv>, sessions: Vec<(String, Vec<usize>)> }

fn capture(lm: &FrozenLm, turns: Vec<Turn>) -> Cap {
    let n_s = turns.iter().map(|t| t.session).max().unwrap() + 1;
    let mut moments: Vec<Option<Moment>> = vec![None; turns.len()];
    let mut kv: Vec<Option<TurnKv>> = vec![None; turns.len()];
    let mut sessions = Vec::new();
    for s in 0..n_s {
        let idx: Vec<usize> = (0..turns.len()).filter(|&i| turns[i].session == s).collect();
        let h = header(turns[idx[0]].day, turns[idx[0]].place);
        let texts: Vec<String> = idx.iter().map(|&i| turns[i].text.clone()).collect();
        for (i, m) in idx.iter().zip(capture_session(lm, L, &h, &texts)) { moments[*i] = Some(m); }
        for (i, k) in idx.iter().zip(capture_session_kv(lm, &h, &texts)) { kv[*i] = Some(k); }
        sessions.push((h, idx));
    }
    Cap { turns, moments: moments.into_iter().map(Option::unwrap).collect(), kv: kv.into_iter().map(Option::unwrap).collect(), sessions }
}

fn lived(c: &Cap, turns: &[usize]) -> String {
    let mut ss: Vec<usize> = turns.iter().map(|&i| c.turns[i].session).collect();
    ss.sort_unstable();
    ss.dedup();
    ss.iter().map(|&s| { let (h, idx) = &c.sessions[s]; format!("{h}\n{}\n", idx.iter().map(|&i| c.turns[i].text.clone()).collect::<Vec<_>>().join("\n")) }).collect()
}

fn scores(lm: &FrozenLm, inp: &LmInputs, q: &str, cands: &[String]) -> Vec<f32> {
    let prompt = lm.encode(&format!("Q: {q}\nA:"));
    let conts: Vec<Vec<u32>> = cands.iter().map(|c| lm.encode(&format!(" {c}"))).collect();
    lm.score(&prompt, &conts, inp)
}
fn argmax(s: &[f32]) -> usize { (0..s.len()).max_by(|&a, &b| s[a].total_cmp(&s[b])).unwrap() }

struct Q { world: usize, text: String, cands: Vec<String>, kind: usize, mem: Vec<usize>, prior: Vec<f32> }

fn run(lm: &FrozenLm, qs: &[Q], nk: usize, inp: &dyn Fn(&Q) -> LmInputs) -> (Vec<f32>, Vec<f32>) {
    let (mut c, mut r, mut n) = (vec![0usize; nk], vec![0usize; nk], vec![0usize; nk]);
    for q in qs {
        let s = scores(lm, &inp(q), &q.text, &q.cands);
        let cal: Vec<f32> = s.iter().zip(&q.prior).map(|(a, b)| a - b).collect();
        n[q.kind] += 1;
        c[q.kind] += (argmax(&cal) == 0) as usize;
        r[q.kind] += (argmax(&s) == 0) as usize;
    }
    ((0..nk).map(|k| c[k] as f32 / n[k].max(1) as f32).collect(), (0..nk).map(|k| r[k] as f32 / n[k].max(1) as f32).collect())
}

fn main() {
    let name = "HuggingFaceTB/SmolLM2-360M";
    let snap = hf_cache_snapshot(name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let lm = FrozenLm { model: load_hf_llama_family_bf16(&snap, 2048, None).unwrap(), tok, name: name.into() };
    let nb = lm.model.blocks.len();
    let proj = MomentKvRead::from_model(&lm.model, L);
    let none = LmInputs::default();
    println!("E13 true per-layer K/V replay, {name} bf16, untrained (calibrated %, raw in brackets)");
    for (set, nk, kinds) in [("E10", 2usize, CKINDS.iter().map(|k| format!("{k:?}")).collect::<Vec<_>>()), ("E9", 6, KINDS.iter().map(|k| format!("{k:?}")).collect())] {
        let mut caps = Vec::new();
        let mut qs = Vec::new();
        for w in 0..8 {
            if set == "E10" {
                let c = contextual(w);
                for q in &c.questions {
                    qs.push(Q { world: w, text: q.text.clone(), cands: q.candidates.clone(), kind: CKINDS.iter().position(|k| *k == q.kind).unwrap(),
                        mem: q.fact_turns.clone(), prior: scores(&lm, &none, &q.text, &q.candidates) });
                }
                caps.push(capture(&lm, c.turns));
            } else {
                let t = timeline(w);
                for q in &t.questions {
                    qs.push(Q { world: w, text: q.text.clone(), cands: q.candidates.clone(), kind: KINDS.iter().position(|k| *k == q.kind).unwrap(),
                        mem: q.resolved.clone(), prior: scores(&lm, &none, &q.text, &q.candidates) });
                }
                caps.push(capture(&lm, t.turns));
            }
        }
        let rows = |q: &Q| -> Vec<f32> { q.mem.iter().flat_map(|&i| caps[q.world].moments[i].rows.clone()).collect() };
        let true_kv = |q: &Q, upper: bool| -> LmInputs {
            let mut p = TurnKv::prefix(q.mem.iter().map(|&i| &caps[q.world].kv[i]));
            if upper { p.retain(|(l, _, _)| *l > L); }
            LmInputs { kv_prefix: Some(Arc::new(p)), ..Default::default() }
        };
        let arms: Vec<(&str, (Vec<f32>, Vec<f32>))> = vec![
            ("TEXT-1", run(&lm, &qs, nk, &|q| TextRead.inputs(&lm, &Recalled { texts: q.mem.iter().map(|&i| caps[q.world].turns[i].stamped()).collect(), ..Default::default() }))),
            ("TEXT-CONV", if set == "E10" { run(&lm, &qs, nk, &|q| LmInputs { prefix: lm.encode(&lived(&caps[q.world], &q.mem)), ..Default::default() }) } else { (vec![f32::NAN; nk], vec![f32::NAN; nk]) }),
            ("KV-PROJ", run(&lm, &qs, nk, &|q| LmInputs { kv_prefix: Some(Arc::new(proj.prepare(&rows(q)))), ..Default::default() })),
            ("TRUE-UPPER", run(&lm, &qs, nk, &|q| true_kv(q, true))),
            ("TRUE-ALL", run(&lm, &qs, nk, &|q| true_kv(q, false))),
        ];
        println!("{set} ({} questions): {}", qs.len(), kinds.join(" / "));
        for (a, (c, r)) in &arms {
            let f = |v: &Vec<f32>| v.iter().map(|x| format!("{:5.1}", x * 100.0)).collect::<Vec<_>>().join(" ");
            println!("  {a:11} {}   [{}]", f(c), f(r));
        }
        if set == "E10" {
            let (t1, ta) = (arms[0].1 .0[0], arms[4].1 .0[0]);
            println!("  Pronoun TRUE-ALL − TEXT-1 {:+.1} → {}", (ta - t1) * 100.0, if ta - t1 > 0.20 { "CARRIES CONTEXT" } else { "no" });
        }
        let _ = nb;
    }
}
