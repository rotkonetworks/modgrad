//! EP-1 (docs/design/ep1-episodes.md): episodes per slot, and recall of the
//! past. Builds on RW-3's units, features and write policies.
//!
//!   MODGRAD_BACKEND=cpu ep1_episodes --out DIR [--train-episodes 100] [--test-episodes 60] [--epochs 30]
//!
//! Memory: a slot's CHAIN is the ordered list of every event written to the
//! slot (entity, attribute); nothing is overwritten. The write policies are
//! RW-3's, trained exactly as in rw3_slots (SUP on the change log, RL on the
//! questions alone, seeds 0/1/2, no judgement features); a policy's write
//! decision for a (event, named entity, attribute) appends the event to that
//! slot's chain.
//!
//! Questions about the past are built from the simulator's log (`changes` +
//! `change_values` + the event lines). Per Test unit, at most 10 of each type
//! (shuffled with `SimpleRng::new(unit.seed ^ 0xE91)`), a question kept only
//! if its gold event exists. Candidates are enumerated in a fixed order
//! (entities in the domain's name order, attributes in suffix order) before
//! the shuffle.
//! - PREVIOUS: second-to-last change of a key (every key with >= 2 changes).
//! - AT-SAME (PEOPLE): P's last place change before P's latest manager change.
//! - AT-OTHER: another entity's last change before the reference event
//!   (PEOPLE: P's latest manager change, to Q; INVENTORY: item A's latest
//!   change when it is a move to container T).
//!
//! The harness passes the question's STRUCTURED fields (asked slot, reference
//! slot, other party, target slot) to the chain memory; the question text is
//! used only by the K7 baseline.
//!
//! Chain answering: PREVIOUS returns the second-to-last entry of the asked
//! slot's chain. AT-TIME finds the LATEST entry of the reference slot's chain
//! whose event text names the other party (whole word for a person, substring
//! for a container), takes its event index t, and returns the last entry of
//! the target slot's chain with event index < t. Any missing step is a miss.
//! exact = the returned event is the gold event.
//!
//! Arms: ORACLE (chains from the log), RULE-FIRST (first-named entity's
//! slots), SUP-S0..2, RL-S0..2, K7-TOP1 (no chains: a KeyIndex over the unit's
//! event lines as e27_latest builds it, top-1 line of `scores(K7, question)`,
//! ties to the earlier index; also whether the gold is in the top 5).
//!
//! Outputs: rows.jsonl (one row per question), chains.txt (share of slots
//! whose whole chain equals the log's chain, per chain arm).

use std::collections::HashMap;
use std::io::Write;
use std::path::PathBuf;

use modgrad_compute::neuron::SimpleRng;
use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::FrozenLm;
use modgrad_lm_memory_bench::bench::CALIBRATION;
use modgrad_lm_memory_bench::carried;
use modgrad_lm_memory_bench::keys25::{Key, KeyIndex};
use modgrad_lm_memory_bench::slots::{attr_id, extract, find_word, train_policy, Mlp, UnitData, N_ATTR};
use modgrad_lm_memory_bench::state_track::{build_split, build_split_v, slot_entities, Domain, Split, Unit};

type Slot = (usize, usize);
type Chains = HashMap<Slot, Vec<usize>>;

#[derive(Clone, Copy, PartialEq)]
enum QType { Previous, AtSame, AtOther }
impl QType { fn label(self) -> &'static str { match self { QType::Previous => "PREVIOUS", QType::AtSame => "AT-SAME", QType::AtOther => "AT-OTHER" } } }

/// Who the reference event of an AT-TIME question names.
enum Party { Person(String), Container(String) }

struct PastQ {
    ty: QType,
    text: String,
    gold: usize,
    /// PREVIOUS: the asked slot. AT-TIME: the target slot.
    slot: Slot,
    /// AT-TIME: the reference slot and the other party named by the reference event.
    reference: Option<(Slot, Party)>,
}

/// Slot of a log key: (entity index, attribute index), None for container keys.
fn key_slot(d: Domain, key: &str) -> Option<Slot> {
    let (names, suf) = slot_entities(d);
    names.iter().enumerate().find_map(|(i, n)| suf.iter().position(|s| format!("{n}{s}") == key).map(|a| (i, a)))
}

/// The log's per-key history: slot -> [(event, value)] in event order.
fn log_history(u: &Unit) -> HashMap<Slot, Vec<(usize, String)>> {
    let mut h: HashMap<Slot, Vec<(usize, String)>> = HashMap::new();
    for ((ev, key), val) in u.ep.changes.iter().zip(&u.ep.change_values) {
        if let Some(s) = key_slot(u.domain, key) { h.entry(s).or_default().push((*ev, val.clone())); }
    }
    h
}

/// Last change of `slot` with event index < `before`.
fn last_before(h: &HashMap<Slot, Vec<(usize, String)>>, slot: Slot, before: usize) -> Option<usize> {
    h.get(&slot)?.iter().rev().find(|(e, _)| *e < before).map(|(e, _)| *e)
}

fn build_questions(u: &Unit) -> Vec<PastQ> {
    let (names, _) = slot_entities(u.domain);
    let h = log_history(u);
    let (mut prev, mut same, mut other) = (Vec::new(), Vec::new(), Vec::new());
    let n_attr = if u.domain == Domain::People { 2 } else { 1 };
    // PREVIOUS
    for (e, name) in names.iter().enumerate() { for a in 0..n_attr {
        let Some(c) = h.get(&(e, a)) else { continue };
        if c.len() < 2 { continue; }
        let cur = &c[c.len() - 1].1;
        let text = match (u.domain, a) {
            (Domain::People, 0) => format!("Where was {name} before {cur}?"),
            (Domain::People, _) => format!("Who managed {name} before {cur}?"),
            _ if cur.starts_with("nowhere") => format!("Where was the {name} before it was thrown away?"),
            _ => format!("Where was the {name} before {cur}?"),
        };
        prev.push(PastQ { ty: QType::Previous, text, gold: c[c.len() - 2].0, slot: (e, a), reference: None });
    } }
    if u.domain == Domain::People {
        for (p, pn) in names.iter().enumerate() {
            let Some((r, q)) = h.get(&(p, 1)).and_then(|c| c.last()).cloned() else { continue };
            let qi = names.iter().position(|n| *n == q).expect("manager is a person");
            if let Some(g) = last_before(&h, (p, 0), r) {
                same.push(PastQ { ty: QType::AtSame, text: format!("Where was {pn} when {q} became {pn}'s manager?"), gold: g, slot: (p, 0), reference: Some(((p, 1), Party::Person(names[qi].to_string()))) });
            }
            for (ri, rn) in names.iter().enumerate() {
                if ri == p || ri == qi { continue; }
                if let Some(g) = last_before(&h, (ri, 0), r) {
                    other.push(PastQ { ty: QType::AtOther, text: format!("Where was {rn} when {q} became {pn}'s manager?"), gold: g, slot: (ri, 0), reference: Some(((p, 1), Party::Person(names[qi].to_string()))) });
                }
            }
        }
    } else {
        for (a, an) in names.iter().enumerate() {
            let Some((r, t)) = h.get(&(a, 0)).and_then(|c| c.last()).cloned() else { continue };
            if t.starts_with("nowhere") { continue; }
            for (b, bn) in names.iter().enumerate() {
                if b == a { continue; }
                if let Some(g) = last_before(&h, (b, 0), r) {
                    other.push(PastQ { ty: QType::AtOther, text: format!("Where was the {bn} when the {an} was moved to {t}?"), gold: g, slot: (b, 0), reference: Some(((a, 0), Party::Container(t.clone()))) });
                }
            }
        }
    }
    let mut rng = SimpleRng::new(u.seed ^ 0xE91);
    let mut out = Vec::new();
    for mut v in [prev, same, other] {
        for i in (1..v.len()).rev() { let j = rng.below(i + 1); v.swap(i, j); }
        v.truncate(10);
        out.extend(v);
    }
    out
}

/// Chains under write decisions `w[cand][attr]`: events appended in candidate (= event) order.
fn chains(d: &UnitData, w: &dyn Fn(usize, usize) -> bool) -> Chains {
    let mut c: Chains = HashMap::new();
    for (i, cand) in d.cands.iter().enumerate() { for a in 0..d.n_attr { if w(i, a) { c.entry((cand.entity, a)).or_default().push(cand.event); } } }
    c
}

fn log_chains(u: &Unit) -> Chains { log_history(u).into_iter().map(|(s, v)| (s, v.into_iter().map(|(e, _)| e).collect())).collect() }

fn answer(c: &Chains, lines: &[&String], q: &PastQ) -> Option<usize> {
    match &q.reference {
        None => { let ch = c.get(&q.slot)?; if ch.len() < 2 { None } else { Some(ch[ch.len() - 2]) } }
        Some((rs, party)) => {
            let t = *c.get(rs)?.iter().rev().find(|&&e| match party {
                Party::Person(n) => find_word(lines[e], n.as_str()).is_some(),
                Party::Container(s) => lines[e].contains(s.as_str()),
            })?;
            c.get(&q.slot)?.iter().rev().find(|&&e| e < t).copied()
        }
    }
}

fn main() {
    let v: Vec<String> = std::env::args().skip(1).collect();
    let val = |k: &str| v.iter().position(|a| a == k).and_then(|i| v.get(i + 1).cloned());
    let num = |k: &str, d: usize| val(k).map_or(d, |x| x.parse().unwrap());
    let out = PathBuf::from(val("--out").expect("--out"));
    std::fs::create_dir_all(&out).unwrap();
    let (n_train, n_test, epochs) = (num("--train-episodes", 100), num("--test-episodes", 60), num("--epochs", 30));

    let name = "HuggingFaceTB/SmolLM2-360M";
    let snap = hf_cache_snapshot(name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let lm = FrozenLm { model: load_hf_llama_family_bf16(&snap, 4096, None).unwrap(), tok, name: name.into() };
    let dim = lm.model.config.model_dim.get();
    let din = 2 * dim + 1;

    let doms = [Domain::People, Domain::Inventory];
    // EP-1c: `--variety N` is the training-only wording level of the Train split (default 0 = EP-1).
    let variety = num("--variety", 0);
    eprintln!("train variety level {variety}");
    let train_u = build_split_v(&doms, n_train, &[40, 60, 80], 1, Split::Train, variety);
    let test_u = build_split(&doms, n_test, &[40, 60, 80], 0, Split::Test);
    let t0 = std::time::Instant::now();
    let feats = |units: &[Unit], label: &str| -> Vec<UnitData> {
        units.iter().enumerate().map(|(i, u)| {
            if carried::user_playing() { eprintln!("dota2 is running: stopping (rerun to redo)"); std::process::exit(3); }
            if i % 20 == 0 { eprintln!("{label} features: unit {i}/{} ({:.0}s)", units.len(), t0.elapsed().as_secs_f32()); }
            extract(&lm, u, dim)
        }).collect()
    };
    let mut train = feats(&train_u, "train");
    let mut test = feats(&test_u, "test");

    // z-score with Train statistics (as rw3_slots).
    let n: f64 = train.iter().map(|d| d.cands.len() as f64).sum();
    let (mut mu, mut sd) = (vec![0.0f64; din], vec![0.0f64; din]);
    for d in &train { for r in d.x.chunks_exact(din) { for j in 0..din { mu[j] += r[j] as f64; sd[j] += (r[j] as f64).powi(2); } } }
    for j in 0..din { mu[j] /= n; sd[j] = (sd[j] / n - mu[j] * mu[j]).max(0.0).sqrt(); }
    let floor = 1e-3 * sd.iter().cloned().fold(0.0, f64::max);
    for d in train.iter_mut().chain(test.iter_mut()) { for r in d.x.chunks_exact_mut(din) { for j in 0..din { r[j] = ((r[j] as f64 - mu[j]) / sd[j].max(floor)) as f32; } } }

    let lr = 1e-3f32;
    let mut models: Vec<(String, Mlp)> = Vec::new();
    for arm in ["SUP", "RL"] { for seed in 0..3u64 {
        models.push((format!("{arm}-S{seed}"), train_policy(arm, arm, din, seed, epochs, lr, &train, &train_u)));
    } }

    let chain_arms: Vec<String> = ["ORACLE", "RULE-FIRST"].iter().map(|s| s.to_string()).chain(models.iter().map(|(n, _)| n.clone())).collect();
    let arms: Vec<String> = chain_arms.iter().cloned().chain(["K7-TOP1".to_string()]).collect();
    let mut f = std::fs::File::create(out.join("rows.jsonl")).unwrap();
    // chain quality: per chain arm, [domain][equal, total]
    let mut quality = vec![[[0usize; 2]; 2]; chain_arms.len()];
    let (mut n_rows, mut k7_secs, mut per_type) = (0usize, 0.0f64, [0usize; 3]);
    for (ui, (u, d)) in test_u.iter().zip(&test).enumerate() {
        if carried::user_playing() { eprintln!("dota2 is running: stopping (rerun to redo)"); std::process::exit(3); }
        let lines: Vec<&String> = u.ep.chunks[1..].iter().flatten().collect();
        let zs: Vec<Vec<f32>> = models.iter().map(|(_, m)| m.forward(&d.x).1).collect();
        let truth = log_chains(u);
        let mut tables = vec![truth.clone(), chains(d, &|i, _| d.cands[i].first)];
        for z in &zs { tables.push(chains(d, &|i, a| z[i * N_ATTR + attr_id(d.domain, a)] > 0.0)); }
        let dom = usize::from(u.domain == Domain::Inventory);
        let (names, suf) = slot_entities(u.domain);
        for (ai, t) in tables.iter().enumerate() { for e in 0..names.len() { for a in 0..suf.len() {
            let (x, y) = (t.get(&(e, a)), truth.get(&(e, a)));
            if x.is_none() && y.is_none() { continue; }
            quality[ai][dom][1] += 1;
            quality[ai][dom][0] += usize::from(x == y);
        } } }
        let qs = build_questions(u);
        let tk = std::time::Instant::now();
        let mut ix = KeyIndex::new(&lm, CALIBRATION);
        for l in &lines { ix.add(l); }
        for q in &qs {
            let mut got: Vec<Option<usize>> = tables.iter().map(|t| answer(t, &lines, q)).collect();
            let sc = ix.scores(Key::K7, &q.text);
            let mut o: Vec<usize> = (0..sc.len()).collect();
            o.sort_by(|&a, &b| sc[b].total_cmp(&sc[a]).then(a.cmp(&b)));
            got.push(o.first().copied());
            let at5 = o[..5.min(o.len())].contains(&q.gold);
            writeln!(f, "{}", serde_json::json!({"unit": ui, "domain": d.domain.label(), "type": q.ty.label(), "question": q.text, "gold": q.gold, "gold_text": lines[q.gold],
                "arms": arms, "got": got, "exact": got.iter().map(|g| *g == Some(q.gold)).collect::<Vec<_>>(), "k7_at5": at5})).unwrap();
            n_rows += 1;
            per_type[match q.ty { QType::Previous => 0, QType::AtSame => 1, QType::AtOther => 2 }] += 1;
        }
        k7_secs += tk.elapsed().as_secs_f64();
        if ui % 10 == 0 { eprintln!("test unit {ui}/{} ({:.0}s)", test_u.len(), t0.elapsed().as_secs_f32()); }
    }

    let pct = |c: [usize; 2]| 100.0 * c[0] as f64 / c[1].max(1) as f64;
    let mut s = format!("EP-1 chains | Test seed 0 | {} units | {n_rows} past questions (PREVIOUS {}, AT-SAME {}, AT-OTHER {}) | share of slots whose whole chain equals the log's (slots where either is non-empty)\n", test.len(), per_type[0], per_type[1], per_type[2]);
    for (ai, n) in chain_arms.iter().enumerate() {
        let pooled = [quality[ai][0][0] + quality[ai][1][0], quality[ai][0][1] + quality[ai][1][1]];
        s += &format!("{n}: pooled {:.1} (n={}) | PEOPLE {:.1} (n={}) | INVENTORY {:.1} (n={})\n", pct(pooled), pooled[1], pct(quality[ai][0]), quality[ai][0][1], pct(quality[ai][1]), quality[ai][1][1]);
    }
    s += &format!("K7 index + queries: {:.2} s per unit\n", k7_secs / test.len().max(1) as f64);
    std::fs::write(out.join("chains.txt"), &s).unwrap();
    print!("{s}");
}
