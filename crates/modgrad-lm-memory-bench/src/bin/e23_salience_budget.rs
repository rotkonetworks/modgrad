//! E23 (ctm-lm.md §14): memory is lossy, but not uniformly. With a fixed
//! storage budget, keep what mattered tighter: does spending rows by the
//! model's own surprise keep salient events intact while routine ones fade?
//!   cargo run --release -p modgrad-lm-memory-bench --bin e23_salience_budget
//!
//! PRE-REGISTERED (written 2026-10-18, before the first run):
//! - SmolLM2-360M bf16, E11's trained K/V read. `salience_world` 0–15: per
//!   world 6 salient events (lottery, broken leg, secret wedding, house fire)
//!   and 6 routine ones (lunch, shopping, bus, watering), each in its own
//!   conversation with 2 filler turns; one question per event.
//! - Store: every turn's moment (layer 22). Budget: 30% of all the world's
//!   rows, fillers included. Within a kept turn, rows are its highest-NLL
//!   rows (E22).
//!   * FULL: no budget (reference).
//!   * UNIFORM: every turn keeps 30% of its rows.
//!   * SURPRISE-TIERED: turns ranked by their mean NLL in context
//!     (`Moment::nll`); the top 25% keep all rows ("vivid"); the rest share
//!     what remains of the budget at one common fraction.
//!   * LABEL-TIERED: the same, with the salient event turns as the vivid
//!     tier (the benchmark's labels: how much tiering could give if the
//!     importance signal were right).
//! - Read: the question's event turn, kept rows, through the read.
//!   Calibrated 4-way and open generation, salient and routine separately.
//! - TIGHTER WHERE IT MATTERED if SURPRISE-TIERED, within the budget (≤ 31%),
//!   scores salient questions ≥ UNIFORM + 10 and within 5 of FULL on 4-way,
//!   and routine ≥ UNIFORM − 15. Also reported: share of salient event turns
//!   in the surprise-vivid tier.
//! - Prediction: LABEL-TIERED passes; SURPRISE-TIERED passes only if
//!   salient sentences really are more surprising than routine ones and
//!   filler (expected: salient > routine; filler mixed), so partly.
//!
//! RESULT (2026-10-18): TIGHTER WHERE IT MATTERED: NO — surprise is the
//! wrong importance signal. At the same ~30% budget: LABEL-TIERED keeps
//! salient events exactly at FULL (4-way 77.1, open 76.0) while routine ones
//! fade (97.9 → 52.1): the tiering idea works when importance is known.
//! SURPRISE-TIERED is worse than UNIFORM everywhere (salient 38.5 vs 60.4):
//! routine sentences are *more* surprising per token than salient ones (mean
//! NLL 3.85 vs 3.58; filler 3.34), so the vivid tier got 25 of 96 salient
//! turns. Token surprise picks rows within a turn (E22) but doesn't rank
//! what mattered.
//!
//! PRE-REGISTERED E24 (2026-10-18, before running; E23_JUDGE=1): adds
//! JUDGE-TIERED — the vivid tier is the top 25% of turns by the 3B model's
//! judgement, log P(" major") − log P(" minor") after
//! "<turn>\nFor the people involved, this is a" (worked examples: generic,
//! none from the benchmark; prompt fixed now, not tuned on any world).
//! Same budget rule. Bar: E23's, for JUDGE-TIERED. Prediction: passes;
//! salient turns fill most of the vivid tier (≥ 80 of 96).
//!
//! RESULT E24 (2026-10-18): the judge finds importance perfectly (96 / 96
//! salient turns in its vivid tier) and keeps salient events at FULL (4-way
//! 77.1, open 76.0, vs UNIFORM 60.4 / 37.5). The bar still fails: budget
//! 32.3% (> 31: the vivid tier's 25% of turns also took 3 non-salient turns
//! per world in full) and routine 37.5 < UNIFORM − 15 (LABEL-TIERED fails
//! that clause too, 52.1). The routine clause was too strict for a 30%
//! budget spent mostly on the important third; the policy, not the signal,
//! needs tuning (vivid size = what the judge calls major, not a fixed 25%).
//!
//! PRE-REGISTERED E25 (2026-10-18, before running; E23_JUDGE=1 runs it with
//! E24, same judge prompt and margins):
//! - JUDGE-MAJOR: the vivid tier is every turn the judge calls major
//!   (margin > 0), not a fixed share; if those turns hold more than 25% of
//!   the world's rows, the lowest-margin ones drop out until they fit, so
//!   the rest always get ≥ 5% of the budget. Vivid turns keep all rows.
//! - JUDGE-MAJOR-60 (exploratory): the same tier, vivid turns keep their
//!   top 60% rows by NLL; the saving goes to everything else.
//! - Bar (JUDGE-MAJOR): budget ≤ 31%, salient 4-way within 5 of FULL and
//!   ≥ UNIFORM + 10, routine 4-way ≥ LABEL-TIERED − 5. The routine clause is
//!   now relative to the label oracle: with ~30% of rows, fading routine
//!   events to oracle level is what a right tiering costs (E24).
//!   Also reported: margin > 0 counts among salient / routine / filler turns.
//! - Prediction: JUDGE-MAJOR passes (≈ LABEL-TIERED: the judge's major set
//!   is mostly the salient turns); JUDGE-MAJOR-60 trades a few salient
//!   points (≈ 72) for routine (≈ 65).
//!
//! RESULT E25 (2026-10-18): TIGHTER WHERE IT MATTERED: YES. The judge's
//! margin > 0 picks exactly the salient turns (96 / 96; routine 0, filler
//! 0). JUDGE-MAJOR at 29.6%: salient 77.1 / 76.0 (= FULL), routine 52.1 /
//! 32.3 (= LABEL-TIERED). JUDGE-MAJOR-60 at 30.7%: salient 76.0 / 66.7,
//! routine 70.8 / 42.7: keeping 60% of a vivid turn's rows costs one
//! salient point on 4-way and buys 19 routine points.

use std::sync::Arc;

use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::kv_read::MomentKvRead;
use modgrad_lm_memory_bench::moment_read::header;
use modgrad_lm_memory::moments::{capture_session, Moment};
use modgrad_lm_memory_bench::salience::salience_world;
use modgrad_lm_memory_bench::timeline::Turn;
use modgrad_lm_memory::{FrozenLm, LmInputs};

const L: usize = 22;
const BUDGET: f32 = 0.30;
const VIVID: f32 = 0.25;
const VIVID_ROWS_CAP: f32 = 0.25;
const ARMS: [&str; 7] = ["FULL", "UNIFORM", "SURPRISE-TIERED", "LABEL-TIERED", "JUDGE-TIERED", "JUDGE-MAJOR", "JUDGE-MAJOR-60"];

const JUDGE_SHOTS: &str = "The printer ran out of paper.\nFor the people involved, this is a minor event.\n\n\
Her father died last night.\nFor the people involved, this is a major event.\n\n\
He ordered a sandwich for dinner.\nFor the people involved, this is a minor event.\n\n\
They were offered jobs on another continent and are moving.\nFor the people involved, this is a major event.\n\n";

fn capture(lm: &FrozenLm, turns: &[Turn]) -> Vec<Moment> {
    let n_s = turns.iter().map(|t| t.session).max().unwrap() + 1;
    let mut out: Vec<Option<Moment>> = vec![None; turns.len()];
    for s in 0..n_s {
        let idx: Vec<usize> = (0..turns.len()).filter(|&i| turns[i].session == s).collect();
        let h = header(turns[idx[0]].day, turns[idx[0]].place);
        let texts: Vec<String> = idx.iter().map(|&i| turns[i].text.clone()).collect();
        for (i, m) in idx.iter().zip(capture_session(lm, L, &h, &texts)) { out[*i] = Some(m); }
    }
    out.into_iter().map(Option::unwrap).collect()
}

/// The `k` highest-NLL rows of `m` (at least one), ascending.
fn top_rows(m: &Moment, k: usize) -> Vec<usize> {
    let n = m.row_nll.len();
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&a, &b| m.row_nll[b].total_cmp(&m.row_nll[a]));
    idx.truncate(k.clamp(1, n));
    idx.sort_unstable();
    idx
}

/// Rows kept per turn under a tiering: `vivid` turns keep everything, the
/// rest a common fraction that fills the remaining budget.
fn tiered(moments: &[Moment], vivid: &[bool]) -> Vec<Vec<usize>> { tiered_at(moments, vivid, 1.0) }

/// As `tiered`, with vivid turns keeping their top `keep` fraction of rows.
fn tiered_at(moments: &[Moment], vivid: &[bool], keep: f32) -> Vec<Vec<usize>> {
    let kv = |m: &Moment| (m.row_nll.len() as f32 * keep).round() as usize;
    let total: usize = moments.iter().map(|m| m.row_nll.len()).sum();
    let vivid_rows: usize = moments.iter().zip(vivid).filter(|(_, v)| **v).map(|(m, _)| kv(m).clamp(1, m.row_nll.len())).sum();
    let rest: usize = moments.iter().zip(vivid).filter(|(_, v)| !**v).map(|(m, _)| m.row_nll.len()).sum();
    let frac = if rest == 0 { 0.0 } else { ((BUDGET * total as f32 - vivid_rows as f32) / rest as f32).max(0.0) };
    moments.iter().zip(vivid).map(|(m, &v)| if v { top_rows(m, kv(m)) } else { top_rows(m, (m.row_nll.len() as f32 * frac).round() as usize) }).collect()
}

/// Turns with margin > 0, highest margin first, while they hold at most
/// `VIVID_ROWS_CAP` of all rows.
fn major_tier(moments: &[Moment], margin: &[f32]) -> Vec<bool> {
    let total: usize = moments.iter().map(|m| m.row_nll.len()).sum();
    let mut ord: Vec<usize> = (0..margin.len()).filter(|&i| margin[i] > 0.0).collect();
    ord.sort_by(|&a, &b| margin[b].total_cmp(&margin[a]));
    let (mut v, mut rows) = (vec![false; margin.len()], 0usize);
    for i in ord {
        let r = moments[i].row_nll.len();
        if (rows + r) as f32 > VIVID_ROWS_CAP * total as f32 { break; }
        rows += r;
        v[i] = true;
    }
    v
}

fn scores(lm: &FrozenLm, inp: &LmInputs, q: &str, cands: &[String]) -> Vec<f32> {
    let prompt = lm.encode(&format!("Q: {q}\nA:"));
    let conts: Vec<Vec<u32>> = cands.iter().map(|c| lm.encode(&format!(" {c}"))).collect();
    lm.score(&prompt, &conts, inp)
}
fn argmax(s: &[f32]) -> usize { (0..s.len()).max_by(|&a, &b| s[a].total_cmp(&s[b])).unwrap() }
fn hit(text: &str, gold: &str) -> bool { text.to_lowercase().split(|c: char| !c.is_alphanumeric()).any(|w| w == gold.to_lowercase()) }

fn main() {
    let name = "HuggingFaceTB/SmolLM2-360M";
    let snap = hf_cache_snapshot(name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let lm = FrozenLm { model: load_hf_llama_family_bf16(&snap, 2048, None).unwrap(), tok, name: name.into() };
    let d = lm.model.config.model_dim.get();
    let read: MomentKvRead = bincode::deserialize::<(String, MomentKvRead)>(&std::fs::read("benchmarks/e11_kv_read/read_seed0.bin").expect("E11 read")).expect("decode").1;
    let stop = lm.encode("\n");
    let none = LmInputs::default();
    // [arm][salient?] counts: (4-way right, open right, n)
    let judge = std::env::var("E23_JUDGE").is_ok_and(|v| v == "1");
    let big = judge.then(|| {
        let snap = hf_cache_snapshot("HuggingFaceTB/SmolLM3-3B").expect("3B snapshot");
        let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
        FrozenLm { model: load_hf_llama_family_bf16(&snap, 2048, None).unwrap(), tok, name: "HuggingFaceTB/SmolLM3-3B".into() }
    });
    let na = if judge { 7 } else { 4 };
    let mut acc = [[(0usize, 0usize, 0usize); 2]; 7];
    let (mut used, mut total_rows) = ([0usize; 7], 0usize);
    let mut vivid_judge_salient = 0usize;
    // margin > 0 counts: salient / routine / filler, and major-tier salient
    let (mut major, mut major_salient) = ([0usize; 3], 0usize);
    let (mut vivid_salient, mut salient_turns) = (0usize, 0usize);
    let (mut nll_s, mut nll_r, mut nll_f) = (Vec::new(), Vec::new(), Vec::new());
    for w in 0..16 {
        let sw = salience_world(w);
        let moments = capture(&lm, &sw.turns);
        let n = moments.len();
        let is_salient_turn: Vec<bool> = (0..n).map(|i| sw.questions.iter().any(|q| q.turn == i && q.salient)).collect();
        let is_event: Vec<bool> = (0..n).map(|i| sw.questions.iter().any(|q| q.turn == i)).collect();
        for i in 0..n {
            let x = moments[i].nll;
            if is_salient_turn[i] { nll_s.push(x) } else if is_event[i] { nll_r.push(x) } else { nll_f.push(x) }
        }
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| moments[b].nll.total_cmp(&moments[a].nll));
        let k = (n as f32 * VIVID).round() as usize;
        let mut vivid = vec![false; n];
        for &i in order.iter().take(k) { vivid[i] = true; }
        vivid_salient += (0..n).filter(|&i| vivid[i] && is_salient_turn[i]).count();
        salient_turns += is_salient_turn.iter().filter(|x| **x).count();
        let mut keeps: Vec<Vec<Vec<usize>>> = vec![
            moments.iter().map(|m| (0..m.row_nll.len()).collect()).collect(),
            moments.iter().map(|m| top_rows(m, (m.row_nll.len() as f32 * BUDGET).round() as usize)).collect(),
            tiered(&moments, &vivid),
            tiered(&moments, &is_salient_turn),
        ];
        if let Some(b) = &big {
            let margin: Vec<f32> = sw.turns.iter().map(|t| {
                let p = b.encode(&format!("{JUDGE_SHOTS}{}\nFor the people involved, this is a", t.text));
                let s = b.score(&p, &[b.encode(" major"), b.encode(" minor")], &LmInputs::default());
                s[0] - s[1]
            }).collect();
            let mut ord: Vec<usize> = (0..n).collect();
            ord.sort_by(|&a, &b| margin[b].total_cmp(&margin[a]));
            let mut vj = vec![false; n];
            for &i in ord.iter().take(k) { vj[i] = true; }
            vivid_judge_salient += (0..n).filter(|&i| vj[i] && is_salient_turn[i]).count();
            keeps.push(tiered(&moments, &vj));
            for i in 0..n {
                if margin[i] > 0.0 { major[if is_salient_turn[i] { 0 } else if is_event[i] { 1 } else { 2 }] += 1; }
            }
            let mt = major_tier(&moments, &margin);
            major_salient += (0..n).filter(|&i| mt[i] && is_salient_turn[i]).count();
            keeps.push(tiered(&moments, &mt));
            keeps.push(tiered_at(&moments, &mt, 0.6));
        }
        total_rows += moments.iter().map(|m| m.row_nll.len()).sum::<usize>();
        for a in 0..na { used[a] += keeps[a].iter().map(|k| k.len()).sum::<usize>(); }
        for q in &sw.questions {
            let prior = scores(&lm, &none, &q.text, &q.candidates);
            let prompt = lm.encode(&format!("Q: {}\nA:", q.text));
            for a in 0..na {
                let m = &moments[q.turn];
                let rows: Vec<f32> = keeps[a][q.turn].iter().flat_map(|&r| m.rows[r * d..(r + 1) * d].to_vec()).collect();
                let inp = LmInputs { kv_prefix: Some(Arc::new(read.prepare(&rows))), ..Default::default() };
                let s = scores(&lm, &inp, &q.text, &q.candidates);
                let cal: Vec<f32> = s.iter().zip(&prior).map(|(x, y)| x - y).collect();
                let c = &mut acc[a][q.salient as usize];
                c.0 += (argmax(&cal) == 0) as usize;
                c.1 += hit(&lm.generate(&prompt, &inp, 10, &stop), &q.candidates[0]) as usize;
                c.2 += 1;
            }
        }
        eprintln!("world {w} done");
    }
    let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len().max(1) as f32;
    println!("E23 salience under a {:.0}% row budget, SmolLM2-360M bf16, E11 trained K/V read, 16 worlds × (6 salient + 6 routine)", BUDGET * 100.0);
    println!("mean turn NLL: salient {:.2} | routine {:.2} | filler {:.2}; salient event turns in the surprise-vivid tier: {}/{}",
        mean(&nll_s), mean(&nll_r), mean(&nll_f), vivid_salient, salient_turns);
    let pct = |x: usize, n: usize| 100.0 * x as f32 / n.max(1) as f32;
    if judge {
        println!("salient event turns in the judge-vivid tier: {vivid_judge_salient}/{salient_turns}");
        println!("judge margin > 0: salient {} | routine {} | filler {}; salient turns in the major tier (after the cap): {major_salient}/{salient_turns}", major[0], major[1], major[2]);
    }
    for (a, nm) in ARMS.iter().enumerate().take(na) {
        let (s, r) = (acc[a][1], acc[a][0]);
        println!("  {nm:16} budget {:5.1}% | salient 4-way {:5.1} open {:5.1} | routine 4-way {:5.1} open {:5.1}",
            pct(used[a], total_rows), pct(s.0, s.2), pct(s.1, s.2), pct(r.0, r.2), pct(r.1, r.2));
    }
    let sal = |a: usize| pct(acc[a][1].0, acc[a][1].2);
    let rou = |a: usize| pct(acc[a][0].0, acc[a][0].2);
    let ok = pct(used[2], total_rows) <= 31.0 && sal(2) >= sal(1) + 10.0 && sal(2) >= sal(0) - 5.0 && rou(2) >= rou(1) - 15.0;
    println!("TIGHTER WHERE IT MATTERED (surprise-tiered): {}", if ok { "YES" } else { "NO" });
    if judge {
        let okj = pct(used[4], total_rows) <= 31.0 && sal(4) >= sal(1) + 10.0 && sal(4) >= sal(0) - 5.0 && rou(4) >= rou(1) - 15.0;
        println!("TIGHTER WHERE IT MATTERED (judge-tiered, E24): {}", if okj { "YES" } else { "NO" });
        let ok25 = pct(used[5], total_rows) <= 31.0 && sal(5) >= sal(1) + 10.0 && sal(5) >= sal(0) - 5.0 && rou(5) >= rou(3) - 5.0;
        println!("TIGHTER WHERE IT MATTERED (judge-major, E25): {}", if ok25 { "YES" } else { "NO" });
    }
}
