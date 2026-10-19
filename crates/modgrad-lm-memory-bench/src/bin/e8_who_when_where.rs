//! E8 (ctm-lm.md §12): who / when / where across conversations. The floor:
//! what today's agent and plain baselines do on `timeline`, before any
//! identity layer exists. No night, no training: everything is same-day.
//!   cargo run --release -p modgrad-lm-memory-bench --bin e8_who_when_where
//!   E8_MODEL=HuggingFaceTB/SmolLM3-3B   E8_WORLDS=8   E8_GATE=1 (only
//!   NONE / ORACLE / ORACLE-1)   E8_ALL=1 (add the long-context arm)
//!   E8_DUMP=1 prints world 0.   E8_DEVICE_GEMM=1 (with --features rocm):
//!   forward GEMMs on the GPU via hipBLAS.   E8_BF16=1: weights stored bf16
//!   (half the memory; answers must match f32).   E8_SET=heldout: the held-out set
//!   (`heldout_timeline`, 2026-10-17), run once per frozen memory version.   E8_FAULTS=1 prints every IDENTITY miss
//!   (notes, raw / prior / calibrated scores).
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
//!
//! RESULT v2 (2026-10-16, 360M, 8 worlds): as predicted, plus Previous is
//! RESOLVE BEFORE READ too. ORACLE-1 ≈ 100 everywhere; Alias evidence
//! recall 19%. See ctm-lm.md §12.
//!
//! PRE-REGISTERED, identity arms (written 2026-10-16, before their first
//! run; NONE…ORACLE-1 unchanged):
//! - IDENTITY: the agent observes stamped turns (environment time = the
//!   conversation index, place = its label) with `LexicalMentions` linking
//!   episodes to entities; the read is `recall_about` (the question's
//!   entities, narrowed to a place named in the question, oldest first),
//!   rendered as one `resolved_note` ("<newest> (<stamp>). Before that: …").
//!   No question-kind information reaches the read.
//! - IDENTITY-LIST: the same episodes as separate stamped notes in time
//!   order (does the one-note rendering matter?).
//! - Bar: IDENTITY closes ≥ half the AGENT → ORACLE-1 gap in every
//!   category, and Lure > 75%. Evidence recall reported for IDENTITY.
//! - Prediction: passes Current, Previous, Where, Alias, Lure; When is the
//!   risk (the note carries both stamps; the reader must pick the one next
//!   to the matching statement).
//!
//! RESULT identity v1 (2026-10-16, 360M, 8 worlds): FAILS the bar. Lure
//! 100, Alias 96.9, Where 97.9, When 79.2 pass; Previous 79.2 (closes 44%)
//! and Current 39.6 (6%) miss. Fault analysis (E8_FAULTS=1, 51 misses,
//! identity_faults_360m.txt): 25 are the scoring — the raw answer was
//! right, but calibrating against a no-notes prior hands any rare word
//! that appears in the notes a large bonus (9 of 10 Previous misses, 13 of
//! 29 Current); the other Current misses take the old value, which the
//! newest-first note puts next to the question; When misses take the other
//! stamp in the note.
//!
//! PRE-REGISTERED, v3 (written 2026-10-16 after that analysis, before any
//! v3 run). Three changes, each aimed at one fault class:
//! - Scoring: primary is calibrated against the same notes with a
//!   content-free question ("Q: N/A"), so neither answer priors nor mere
//!   presence in the notes earn credit. Raw and the v2 (no-notes)
//!   calibration are reported beside it for every arm.
//! - `resolved_note` lists oldest first, labelled "Earlier (<stamp>): …
//!   Latest (<stamp>): …", so the current value is nearest the question.
//! - `recall_about`: if the question quotes one of the entity's episodes
//!   (≥ 90% of its words appear in the question), only that episode is
//!   returned.
//! - Same bar on the primary score: IDENTITY closes ≥ half the AGENT →
//!   ORACLE-1 gap in every category, Lure > 75%. Prediction: passes; Current
//!   is still the risk.
//!
//! RESULT v3 (2026-10-16, 360M, 8 worlds): FAILS, and the new primary
//! score is itself broken: with the single right note, ORACLE-1 falls to
//! 50 (Previous) and 60 (Where), because a null question over a note that
//! names only the answer already favours it, so calibrating cancels the
//! evidence. Read on raw / v2-cal instead (independent of that choice):
//! the quote rule fixed When (79 → 98–100); oldest-first moved Current up
//! (v2-cal 40 → 48) and Previous down (79 → 69), i.e. the reader takes
//! whichever value sits nearest the question, labels or not. Who / where
//! hold (Where, Alias, Lure 94–100 raw). Two values in one note don't work
//! at 360M; the memory has to hand over one.
//!
//! v4 (2026-10-16): the null-question score is removed; the primary score
//! is the v2 calibration (no-notes prior) again, raw reported beside it.
//! E8_ARMS=NONE,ORACLE,… runs a subset (NONE and ORACLE-1 always run).
//!
//! PRE-REGISTERED, SmolLM3-3B (2026-10-16, before its run; same code as the
//! 360M identity run except oldest-first notes and the quote rule): does a
//! bigger reader sort two values itself? Same bar. Prediction: ORACLE
//! (both notes) Current rises above 70, and IDENTITY passes the bar; if
//! ORACLE Current stays below 60, supersession belongs in the store at
//! every size we run, not only 360M.
//!
//! RESULT 3B (2026-10-16, 8 worlds): ORACLE Current 77 (> 70, as
//! predicted); the IDENTITY bar still FAILS on Current (75, closes 29%; the
//! agent is already at 65), passes everything else: Previous 85, When /
//! Where / Alias / Lure 100 (agent 27 / 25 / 41 / 38). Capacity explains
//! most of 360M's conflict failure (both notes: Current 46 → 77, Previous
//! 67 → 96), but the one resolved note is still 100, so resolving in the
//! store still buys ~23 points on Current at 3B. Separate stamped notes
//! (IDENTITY-LIST) are as good as or better than the combined note
//! (Previous 96 vs 85).
//!
//! PRE-REGISTERED, IDENTITY+UPDATES (2026-10-16, before its first run):
//! - Same agent as IDENTITY, plus an update judge at write time: for each
//!   new episode, the judge model (SmolLM3-3B, `supersede::update_margin`,
//!   threshold 2.0 fitted on calibration worlds 100–103 and cross-relation
//!   pairs: AUROC 0.97, 3/100 false merges, 4/30 missed updates; 360M
//!   can't judge, AUROC 0.45) decides whether it updates an earlier,
//!   still-current episode about the same entity.
//! - Read: `recall_current(question, asks_past(question))`: the entity's
//!   current episodes, or the ones that were updated if the question asks
//!   about the past; separate stamped notes in time order (IDENTITY-LIST's
//!   format, the better one at 3B).
//! - Same bar. Predictions: passes on both readers; Current ≥ 85 (3B) and
//!   ≥ 80 (360M); missed car updates are the expected residue.
//! - With the 360M reader the judge is still 3B (a bigger model at write
//!   time than at read time); reported as such.
//!
//! RESULT IDENTITY+UPDATES (2026-10-16, 8 worlds): PASSES on both readers.
//! 3B reader: 100 in every category (= ORACLE-1; agent 25–65). 360M reader
//! (3B judge): Current 87.5, Previous 95.8, When / Where 100, Alias / Lure
//! 96.9 (agent 19–63). Predictions held (Current ≥ 85 / ≥ 80). Caveats:
//! templated text; the mention extractor and the past cue were written
//! knowing E8's phrasing; the judge threshold comes from the same
//! generator's calibration worlds; at most one changing fact per person.
//!
//! PRE-REGISTERED, held-out run (2026-10-17, memory frozen at 887cab1, before
//! any held-out run): `E8_SET=heldout`, worlds 0–7, readers 360M (3B judge)
//! and 3B, arms AGENT / ORACLE-1 / IDENTITY+UPDATES, bf16 weights. Same
//! bar as the dev set: IDENTITY+UPDATES closes ≥ half the AGENT → ORACLE-1
//! gap in every category and Lure > 75. Nothing is tuned on it; whatever
//! it shows is the generalisation result. Prediction: passes on 3B; on
//! 360M, Current/Previous drop a few points where the judge misses the new
//! update phrasings ("renamed the boat", "gone over to reading").
//!
//! RESULT held-out, 360M reader + 3B judge (2026-10-17): PASSES.
//! IDENTITY+UPDATES 100 / 97.9 / 100 / 100 / 100 / 100 (Current / Previous /
//! When / Where / Alias / Lure) = ORACLE-1 in every category; AGENT 44 / 60 /
//! 33 / 23 / 34 / 53. Better than the dev set (Current 87.5 there): the
//! prediction of a drop was wrong. (The ORACLE arm wasn't run, so the
//! ORACLE-1 − ORACLE lines of that output are empty.)
//! RESULT held-out, 3B reader + 3B judge: PASSES. IDENTITY+UPDATES 100 /
//! 91.7 / 100 / 100 / 100 / 100 = ORACLE-1 in every category (raw 100 /
//! 97.9 / 100 …); AGENT 60 / 35 / 25 / 19 / 44 / 50.
//!
//! PRE-REGISTERED, bounded judge (R4, 2026-10-19, before its runs): on
//! LoCoMo the judge compares a new turn with every earlier episode of each
//! person it names (1.7M comparisons). `E8_JUDGE_K=k` bounds it to the k
//! earlier current episodes per entity most like the new one
//! (`Agent::similarity`, which skips tokens both texts share, i.e. the
//! name). Held-out set, 360M reader, 3B judge, f32 weights on the CPU, arms
//! AGENT / ORACLE-1 / IDENTITY+UPDATES: the recorded run's settings
//! (heldout_360m.txt), with the bound added.
//! - k = 10 (the bound used on LoCoMo): IDENTITY+UPDATES must not drop
//!   from 100 / 97.9 / 100 / 100 / 100 / 100. No E8 person has more than
//!   three episodes, so the bound never binds: the table is expected to be
//!   identical (a guard that the bounded path changes nothing).
//! - k = 1 (the discriminating check): when an update arrives, the one
//!   episode judged must be the fact it updates, not the alias
//!   introduction ("My mentor, Percival, came round for dinner.") or
//!   another fact. Prediction: identical as well; at most one question
//!   lower in Current / Previous where the alias turn outranks the fact.
//!
//! RESULT bounded judge (2026-10-19): does not drop. k = 10 and k = 1 both
//! give IDENTITY+UPDATES 100 / 97.9 / 100 / 100 / 100 / 100 (raw 89.6 /
//! 83.3 / 100 / 100 / 84.4 / 93.8), the recorded table, identical per
//! world; bar PASSES. With k = 1 the similarity ranking always handed the
//! judge the fact being updated. (AGENT Alias reads 37.5 here vs 34.4
//! recorded, one question; that arm has no judge, so it is not the bound.)
//! heldout_360m_judgek{10,1}.txt.

use std::path::PathBuf;

use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory_bench::bench::CALIBRATION;
use modgrad_lm_memory_bench::timeline::{heldout_timeline, timeline, Kind, Timeline, DAYS, KINDS, PLACES};
use modgrad_lm_memory::mentions::LexicalMentions;
use modgrad_lm_memory::supersede::{asks_past, LmUpdateJudge};
use modgrad_lm_memory::{resolved_note, Agent, AgentConfig, FrozenLm, ReadPath, Recalled, TextRead};
use modgrad_memory::episode::Stamp;

const ARMS: [&str; 9] = ["NONE", "AGENT", "STAMPED", "ORACLE", "ORACLE-1", "ALL", "IDENTITY", "IDENTITY-LIST", "IDENTITY+UPDATES"];
const NONE: usize = 0;
const AGENT: usize = 1;
const STAMPED: usize = 2;
const ORACLE: usize = 3;
const ORACLE1: usize = 4;
const ALL: usize = 5;
const IDENTITY: usize = 6;
const IDENTITY_LIST: usize = 7;
const UPDATES: usize = 8;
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
    // E8_SET=heldout: the held-out vocabulary (run once per frozen memory
    // version; E8's own worlds are the dev set).
    let heldout = std::env::var("E8_SET").is_ok_and(|v| v == "heldout");
    let world_of: fn(usize) -> Timeline = if heldout { heldout_timeline } else { timeline };
    if flag("E8_DUMP") { dump(&world_of(0)); return; }
    let worlds: usize = std::env::var("E8_WORLDS").ok().and_then(|s| s.parse().ok()).unwrap_or(8);
    let (gate, all, faults) = (flag("E8_GATE"), flag("E8_ALL"), flag("E8_FAULTS"));
    // E8_JUDGE_K=k: the update judge sees only the k most similar earlier
    // episodes per entity.
    let judge_k: Option<usize> = std::env::var("E8_JUDGE_K").ok().and_then(|s| s.parse().ok());
    let only: Option<Vec<String>> = std::env::var("E8_ARMS").ok().map(|s| s.split(',').map(str::to_string).collect());
    let on = |a: usize| match a {
        _ if faults => a == NONE || a == IDENTITY,
        NONE | ORACLE1 => true,
        _ if only.is_some() => only.as_ref().unwrap().iter().any(|x| x == ARMS[a]),
        AGENT | STAMPED | IDENTITY | IDENTITY_LIST | UPDATES => !gate, ALL => all, _ => true,
    };
    // E8_DEVICE_GEMM=1 (build with --features rocm): forward GEMMs through
    // hipBLAS, weights uploaded per call. Timing only; results must match.
    if flag("E8_DEVICE_GEMM") { modgrad_transformer::seq::set_device_gemm(true); }
    let snap = hf_cache_snapshot(&name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let model = (if flag("E8_BF16") { load_hf_llama_family_bf16(&snap, 2048, None) } else { load_hf_llama_family(&snap, 2048, None) }).unwrap();
    #[allow(unused_mut)]
    let mut model = model;
    // E8_GPU=1 (build with --features rocm): frozen weights resident on the
    // GPU, matmuls there; attention and the memory hooks stay on the host.
    if flag("E8_GPU") {
        #[cfg(feature = "rocm")]
        { let b = model.upload_weights_to_device().expect("upload weights"); eprintln!("E8_GPU: {:.2} GB of weights resident", b as f64 / 1e9); }
        #[cfg(not(feature = "rocm"))]
        panic!("E8_GPU needs a --features rocm build");
    }
    let lm = FrozenLm { model, tok, name: name.clone() };
    let judge_name = std::env::var("E8_JUDGE_MODEL").unwrap_or_else(|_| "HuggingFaceTB/SmolLM3-3B".into());
    let judge_lm = (on(UPDATES) && judge_name != name).then(|| {
        let snap = hf_cache_snapshot(&judge_name).expect("judge snapshot");
        let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
        FrozenLm { model: (if flag("E8_BF16") { load_hf_llama_family_bf16(&snap, 2048, None) } else { load_hf_llama_family(&snap, 2048, None) }).unwrap(), tok, name: judge_name.clone() }
    });
    let judge_lm: &FrozenLm = judge_lm.as_ref().unwrap_or(&lm);
    // The late-layer index key (ctm-lm.md §10.1): next-to-last block.
    let key_layer = lm.model.blocks.len() - 2;

    // acc[arm][kind] and recall[arm][kind]: per-world fractions.
    let mut acc = vec![vec![Vec::new(); KINDS.len()]; ARMS.len()];
    let mut recall = vec![vec![Vec::new(); KINDS.len()]; ARMS.len()];
    let mut acc_raw = vec![vec![Vec::new(); KINDS.len()]; ARMS.len()];
    if flag("E8_JUDGE") {
        // Calibration worlds + cross-relation pairs: the update judge's
        // margin per pair class.
        let mut pairs: Vec<(&str, String, String)> = Vec::new();
        for w in 100..104 {
            let t = timeline(w);
            for q in t.questions.iter().filter(|q| matches!(q.kind, Kind::Current | Kind::Alias | Kind::Lure)) {
                let (x, y) = (&t.turns[q.evidence[0]].text, &t.turns[q.evidence[1]].text);
                let class = match q.kind { Kind::Current => "update", Kind::Alias => "alias", _ => "namesake" };
                if !pairs.iter().any(|p| p.1 == *x && p.2 == *y) { pairs.push((class, x.clone(), y.clone())); }
            }
        }
        let facts = ["{P}'s cat is called Pepper.", "{P} works as a dentist.", "{P} lives in Bergen.", "{P} drives a Saab.", "{P} plays the harp.",
            "{P} was born in Hanoi.", "{P} is allergic to kiwi.", "{P} adopted a new cat called Nugget.", "{P} has moved to Quito.", "{P} has started a new job as a pilot."];
        for p in ["Arvid", "Beatriz"] {
            for i in 0..facts.len() { for j in i + 1..facts.len() {
                let same = matches!((i, j), (0, 7) | (2, 8) | (1, 9));
                pairs.push((if same { "update" } else { "different" }, facts[i].replace("{P}", p), facts[j].replace("{P}", p)));
            }}
        }
        for (class, x, y) in &pairs {
            println!("JUDGE {class} {:+.2} | {x} | {y}", modgrad_lm_memory::supersede::update_margin(&lm, x, y));
        }
        return;
    }
    if flag("E8_TOPIC") {
        // Calibration worlds (never evaluated): similarity of the two
        // episodes behind each update (same topic), alias (different
        // topics: the introduction and the fact) and namesake pair.
        for w in 100..104 {
            let t = timeline(w);
            let dir = PathBuf::from(format!("/tmp/claude-1000/e8-topic-w{w}"));
            let _ = std::fs::remove_dir_all(&dir);
            let mut a = Agent::open(&dir, &lm, config(key_layer)).unwrap();
            let ids: Vec<_> = t.turns.iter().map(|x| a.observe(&x.text)).collect();
            for q in t.questions.iter().filter(|q| matches!(q.kind, Kind::Current | Kind::Alias | Kind::Lure)) {
                let (x, y) = (ids[q.evidence[0]], ids[q.evidence[1]]);
                println!("TOPIC {:?} {:.3} | {} | {}", q.kind, a.similarity(x, y).unwrap(), a.text(x).unwrap(), a.text(y).unwrap());
            }
        }
        // Same person, two different relations (E8 has none): must stay
        // apart. Names and values not used above.
        let dir = PathBuf::from("/tmp/claude-1000/e8-topic-cross");
        let _ = std::fs::remove_dir_all(&dir);
        let mut a = Agent::open(&dir, &lm, config(key_layer)).unwrap();
        let facts = ["{P}'s cat is called Pepper.", "{P} works as a dentist.", "{P} lives in Bergen.", "{P} drives a Saab.", "{P} plays the harp.",
            "{P} was born in Hanoi.", "{P} is allergic to kiwi.", "{P} adopted a new cat called Nugget.", "{P} has moved to Quito.", "{P} has started a new job as a pilot."];
        for (n, p) in ["Arvid", "Beatriz", "Cosmo", "Dina"].iter().enumerate() {
            let ids: Vec<_> = facts.iter().map(|f| a.observe(&f.replace("{P}", p))).collect();
            for i in 0..facts.len() { for j in i + 1..facts.len() {
                let same = matches!((i, j), (0, 7) | (2, 8) | (1, 9));
                if n == 0 || !same { println!("CROSS {} {:.3} | {} | {}", if same { "same" } else { "diff" }, a.similarity(ids[i], ids[j]).unwrap(), a.text(ids[i]).unwrap(), a.text(ids[j]).unwrap()); }
            }}
        }
        return;
    }
    for w in 0..worlds {
        let t = world_of(w);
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
        let identity = (on(IDENTITY) || on(IDENTITY_LIST)).then(|| {
            let dir = PathBuf::from(format!("/tmp/claude-1000/e8-IDENTITY-w{w}"));
            let _ = std::fs::remove_dir_all(&dir);
            let mut a = Agent::open(&dir, &lm, config(key_layer)).unwrap().with_mentions(Box::new(LexicalMentions));
            let ids: Vec<_> = t.turns.iter().map(|x| a.observe_at(&x.text, Stamp { time: x.session as u64, place: PLACES[x.place].into() })).collect();
            (a, ids)
        });
        let updates = on(UPDATES).then(|| {
            let dir = PathBuf::from(format!("/tmp/claude-1000/e8-UPDATES-w{w}"));
            let _ = std::fs::remove_dir_all(&dir);
            let a = Agent::open(&dir, &lm, config(key_layer)).unwrap().with_mentions(Box::new(LexicalMentions))
                .with_judge(Box::new(LmUpdateJudge { lm: judge_lm, threshold: 2.0 }));
            let mut a = match judge_k { Some(k) => a.with_judge_bound(k), None => a };
            let ids: Vec<_> = t.turns.iter().map(|x| a.observe_at(&x.text, Stamp { time: x.session as u64, place: PLACES[x.place].into() })).collect();
            (a, ids)
        });
        let label = |s: &Stamp| format!("on {}, {}", DAYS[s.time as usize / 2], s.place);
        let mut right = vec![[0usize; 6]; ARMS.len()];
        let mut right_raw = vec![[0usize; 6]; ARMS.len()];
        let mut found = vec![[0usize; 6]; ARMS.len()];
        let mut total = [0usize; 6];
        for q in &t.questions {
            let ki = KINDS.iter().position(|k| *k == q.kind).unwrap();
            total[ki] += 1;
            let prior = scores(&lm, &[], &q.text, &q.candidates);
            right[NONE][ki] += (argmax(&prior) == 0) as usize;
            for arm in [AGENT, STAMPED, ORACLE, ORACLE1, ALL, IDENTITY, IDENTITY_LIST, UPDATES] {
                if !on(arm) { continue; }
                let notes: Vec<String> = match arm {
                    AGENT | STAMPED => {
                        let (a, ids) = agents[arm - AGENT].as_ref().unwrap();
                        let (got, r) = a.recall_late(&q.text, K);
                        found[arm][ki] += q.evidence.iter().all(|&e| got.contains(&ids[e])) as usize;
                        r.texts
                    }
                    IDENTITY | IDENTITY_LIST => {
                        let (a, ids) = identity.as_ref().unwrap();
                        let got = a.recall_about(&q.text);
                        if arm == IDENTITY { found[arm][ki] += q.evidence.iter().all(|&e| got.contains(&ids[e])) as usize; }
                        let items: Vec<(String, String)> = got.iter().map(|e| (a.text(*e).unwrap().to_string(), label(a.stamp(*e).unwrap()))).collect();
                        if items.is_empty() { Vec::new() }
                        else if arm == IDENTITY { vec![resolved_note(&items)] }
                        else { got.iter().map(|e| { let st = a.stamp(*e).unwrap(); format!("On {}, {}: {}", DAYS[st.time as usize / 2], st.place, a.text(*e).unwrap()) }).collect() }
                    }
                    UPDATES => {
                        let (a, ids) = updates.as_ref().unwrap();
                        let got = a.recall_current(&q.text, asks_past(&q.text));
                        found[arm][ki] += q.resolved.iter().all(|&e| got.contains(&ids[e])) as usize;
                        got.iter().map(|e| { let st = a.stamp(*e).unwrap(); format!("On {}, {}: {}", DAYS[st.time as usize / 2], st.place, a.text(*e).unwrap()) }).collect()
                    }
                    ORACLE => q.evidence.iter().map(|&i| stamped[i].clone()).collect(),
                    ORACLE1 => q.resolved.iter().map(|&i| stamped[i].clone()).collect(),
                    _ => stamped.clone(),
                };
                let s = scores(&lm, &notes, &q.text, &q.candidates);
                let cal: Vec<f32> = s.iter().zip(&prior).map(|(a, b)| a - b).collect();
                right[arm][ki] += (argmax(&cal) == 0) as usize;
                right_raw[arm][ki] += (argmax(&s) == 0) as usize;
                if faults && arm == IDENTITY && argmax(&cal) != 0 {
                    println!("FAULT w{w} {:?}: {}\n  notes: {:?}", q.kind, q.text, notes);
                    for (i, c) in q.candidates.iter().enumerate() {
                        println!("  {}{c:14} raw {:6.2} prior {:6.2} cal {:+6.2}", if i == 0 { "*" } else { " " }, s[i], prior[i], cal[i]);
                    }
                }
            }
        }
        eprintln!("world {w}: {}", ARMS.iter().enumerate().filter(|(a, _)| on(*a)).map(|(ai, a)| format!("{a} {:?}", right[ai])).collect::<Vec<_>>().join(" | "));
        for ai in 0..ARMS.len() {
            for ki in 0..KINDS.len() {
                acc[ai][ki].push(right[ai][ki] as f32 / total[ki] as f32);
                acc_raw[ai][ki].push(right_raw[ai][ki] as f32 / total[ki] as f32);
                recall[ai][ki].push(found[ai][ki] as f32 / total[ki] as f32);
            }
        }
    }

    println!("E8 v4 who/when/where ({}), {name},", if heldout { "HELD-OUT set" } else { "dev set" });
    println!("  {name}, {worlds} worlds × 32 questions, chance 25%, calibrated scoring (no-notes prior), recall top-{K}");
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
    for (tag, table) in [("raw", &acc_raw)] {
        for ai in 1..ARMS.len() {
            if on(ai) { row(format!("{} {tag}", ARMS[ai]), &table[ai]); }
        }
    }
    for ai in [AGENT, STAMPED, IDENTITY, UPDATES] {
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
    for arm in [IDENTITY, UPDATES] {
        if !on(arm) || !on(AGENT) { continue; }
        let mut pass = true;
        for (ki, k) in KINDS.iter().enumerate() {
            let (a, o1, id) = (mean_std(&acc[AGENT][ki]).0, mean_std(&acc[ORACLE1][ki]).0, mean_std(&acc[arm][ki]).0);
            let closed = if o1 > a { (id - a) / (o1 - a) } else { 1.0 };
            let ok = closed >= 0.5 && (*k != Kind::Lure || id > 0.75);
            pass &= ok;
            println!("{} {:9} {:.1} closes {:.0}% of AGENT→ORACLE-1 → {}", ARMS[arm], format!("{k:?}"), id * 100.0, closed * 100.0, if ok { "ok" } else { "MISS" });
        }
        println!("{} bar: {}", ARMS[arm], if pass { "PASSES" } else { "FAILS" });
    }
}
