//! JOIN-2 (docs/design/join2-felt-outcomes.md): JOIN-1's stream with felt
//! outcomes. After generation some event lines get an outcome clause (p = 0.25;
//! Train: any of the 10 training wordings per valence, Test: the held-out one).
//! A three-way linear probe on the write policy's z-scored candidate features
//! tags each written entry none/positive/negative; the drop policy can use the tag.
//! Questions: NOW, PAST (JOIN-1's) and FELT ("when did things last go badly/well
//! for X?"). Combined = mean of the available NOW / PAST / FELT exact rates.
//!
//!   MODGRAD_BACKEND=cpu join2 --out DIR [--train-episodes 100] [--test-episodes 60]
//!       [--epochs 30] [--variety 1] [--gens 40] [--pop 64] [--elite 12]
//!   join2 --self-check        (no LM)
//!   join2 --golden-oracle DIR (no LM: the ORACLE-WRITE arm only, same args)
//!
//! Outputs: rows.jsonl (one row per Test unit x write arm x m x drop arm x cem seed;
//! m = "inf" rows carry drop = "NONE"; scores are fractions in 0..1), cem_log.jsonl,
//! weights.json, summary.json.
#![allow(dead_code)]

use std::cell::Cell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::Write;
use std::path::PathBuf;

use rayon::prelude::*;

use modgrad_compute::neuron::SimpleRng;
use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::FrozenLm;
use modgrad_lm_memory_bench::carried;
use modgrad_lm_memory_bench::routine;
use modgrad_lm_memory_bench::slots::{attr_id, extract, find_word, train_policy, UnitData, N_ATTR};
use modgrad_lm_memory_bench::state_track::{build_split, build_split_v, slot_entities, Domain, Split, Unit};
use modgrad_memory::chains::{standard_features, standard_keep, ChainMemory, Entry, EntryRef, KeepHeads, Oldest, Retention, Tag, View};
use modgrad_memory::probe::SoftmaxProbe;
use modgrad_training::cem::Cem;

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



fn log_chains(u: &Unit) -> Chains { log_history(u).into_iter().map(|(s, v)| (s, v.into_iter().map(|(e, _)| e).collect())).collect() }

fn answer(c: &Chains, lines: &[String], q: &PastQ) -> Option<usize> {
    match &q.reference {
        None => { let ch = c.get(&q.slot)?; if ch.len() < 2 { None } else { Some(ch[ch.len() - 2]) } }
        Some((rs, party)) => {
            let t = *c.get(rs)?.iter().rev().find(|&&e| match party {
                Party::Person(n) => find_word(&lines[e], n.as_str()).is_some(),
                Party::Container(s) => lines[e].contains(s.as_str()),
            })?;
            c.get(&q.slot)?.iter().rev().find(|&&e| e < t).copied()
        }
    }
}

// ---------------------------------------------------------------- outcomes (JOIN-2)

/// Training clause wordings: base indices 0..2 and the level-1 extras 4..=10 (10 values; 3 is held out).
const TRAIN_CLAUSES: [usize; 10] = [0, 1, 2, 4, 5, 6, 7, 8, 9, 10];

/// Append outcome clauses to the unit's event lines (in place), in event order, with
/// `SimpleRng::new(unit.seed ^ 0x0F17)`. Every event draws the same number of values in
/// both splits (the wording is drawn and ignored for Test). Returns the outcome per event
/// (Some(true) = positive).
fn add_outcomes(u: &mut Unit, train: bool) -> Vec<Option<bool>> {
    let mut rng = SimpleRng::new(u.seed ^ 0x0F17);
    let mut out = Vec::new();
    for line in u.ep.chunks[1..].iter_mut().flatten() {
        if rng.next_f32() < 0.25 {
            let positive = rng.below(2) == 0;
            let wi = rng.below(TRAIN_CLAUSES.len());
            let idx = if train { TRAIN_CLAUSES[wi] } else { routine::HELD_OUT };
            line.push_str(routine::clause_text(positive, idx));
            out.push(Some(positive));
        } else { out.push(None); }
    }
    out
}

fn tag_of(o: Option<bool>) -> u8 { match o { None => 0, Some(true) => 1, Some(false) => 2 } }

// ---------------------------------------------------------------- memory simulation

const NF: usize = 10;
type W = [f64; NF];

/// A unit's writes in event order: (event index, [(slot, confidence, tag)]).
type Writes = Vec<(usize, Vec<(Slot, f64, u8)>)>;

#[derive(Clone)]
enum Arm { Fifo, Sym, SymFelt, Rl(W), OracleDrop }

/// "When did things last go badly (tag 2) / well (tag 1) for entity X?"
struct FeltQ { entity: usize, tag: u8, gold: usize }

struct Prep {
    domain: Domain,
    seed: u64,
    n_events: usize,
    lines: Vec<String>,
    qs: Vec<PastQ>,
    felt: Vec<FeltQ>,
    /// (slot, last change event) for every slot with >= 1 log change.
    now_gold: Vec<(Slot, usize)>,
    needed: HashSet<(Slot, usize)>,
    n_slots: usize,
}

fn build_felt(u: &Unit, outcome: &[Option<bool>]) -> Vec<FeltQ> {
    let (names, _) = slot_entities(u.domain);
    let h = log_history(u);
    let mut v = Vec::new();
    for e in 0..names.len() {
        for tag in [2u8, 1u8] {
            let gold = h.iter().filter(|(s, _)| s.0 == e).flat_map(|(_, c)| c.iter().map(|x| x.0))
                .filter(|&ev| tag_of(outcome.get(ev).copied().flatten()) == tag).max();
            if let Some(gold) = gold { v.push(FeltQ { entity: e, tag, gold }); }
        }
    }
    let mut rng = SimpleRng::new(u.seed ^ 0xFE17);
    for i in (1..v.len()).rev() { let j = rng.below(i + 1); v.swap(i, j); }
    v.truncate(10);
    v
}

fn prep(u: &Unit, outcome: &[Option<bool>]) -> Prep {
    let lines: Vec<String> = u.ep.chunks[1..].iter().flatten().cloned().collect();
    let h = log_history(u);
    let mut now_gold: Vec<(Slot, usize)> = h.iter().map(|(s, v)| (*s, v.last().unwrap().0)).collect();
    now_gold.sort();
    let qs = build_questions(u);
    let felt = build_felt(u, outcome);
    let mut needed: HashSet<(Slot, usize)> = now_gold.iter().cloned().collect();
    for q in &qs {
        needed.insert((q.slot, q.gold));
        if let Some((rs, _)) = &q.reference { if let Some(l) = h.get(rs).and_then(|v| v.last()) { needed.insert((*rs, l.0)); } }
    }
    for q in &felt {
        for (s, c) in &h { if s.0 == q.entity && c.iter().any(|x| x.0 == q.gold) { needed.insert((*s, q.gold)); } }
    }
    let (names, suf) = slot_entities(u.domain);
    Prep { domain: u.domain, seed: u.seed, n_events: u.n_events, lines, qs, felt, now_gold, needed, n_slots: names.len() * suf.len() }
}

fn budget(m: f64, p: &Prep) -> usize { if m.is_infinite() { usize::MAX } else { (m * p.n_slots as f64).round() as usize } }

/// ORACLE-WRITE: chains from the log, tags = the event's true outcome.
fn log_writes(u: &Unit, outcome: &[Option<bool>]) -> Writes {
    let mut m: BTreeMap<usize, Vec<(Slot, f64, u8)>> = BTreeMap::new();
    for (s, v) in log_history(u) { for (e, _) in v { m.entry(e).or_default().push((s, 1.0, tag_of(outcome.get(e).copied().flatten()))); } }
    m.into_iter().map(|(e, mut v)| { v.sort_by_key(|x| x.0); (e, v) }).collect()
}

/// SUP writes; `tags[i]` is the probe's tag for candidate i.
fn sup_writes(d: &UnitData, z: &[f32], tags: &[u8]) -> Writes {
    let mut m: BTreeMap<usize, Vec<(Slot, f64, u8)>> = BTreeMap::new();
    for (i, cand) in d.cands.iter().enumerate() {
        for a in 0..d.n_attr {
            let zz = z[i * N_ATTR + attr_id(d.domain, a)] as f64;
            if zz > 0.0 { m.entry(cand.event).or_default().push(((cand.entity, a), 1.0 / (1.0 + (-zz).exp()), tags[i])); }
        }
    }
    m.into_iter().collect()
}

/// A unit's memory: chains per slot, no payload (the event index is the entry time).
type Mem = ChainMemory<Slot, ()>;

/// The unit "latest tagged" is taken over: the entity of a slot.
fn entity_of(k: &Slot) -> u64 { k.0 as u64 }

/// SYM-FELT: drop the oldest entry that is neither a head nor the latest tagged
/// entry of its entity; else the oldest non-head; else the oldest.
struct KeepHeadsAndTagged;
impl Retention<Slot, ()> for KeepHeadsAndTagged {
    fn evict(&self, view: &View<'_, Slot, ()>, now: u64) -> EntryRef {
        let f = standard_features(view, now, entity_of);
        let latest: HashMap<EntryRef, bool> = view.iter().zip(&f).map(|(it, r)| (it.id, r[8] == 1.0 || r[9] == 1.0)).collect();
        view.oldest_where(|it| !it.is_head() && !latest[&it.id])
            .or_else(|| view.oldest_where(|it| !it.is_head()))
            .or_else(|| view.oldest_where(|_| true))
            .expect("non-empty memory")
    }
}

/// ORACLE-DROP: hindsight. Drops the oldest entry no question needs, else the oldest.
struct OracleDrop<'a>(&'a HashSet<(Slot, usize)>);
impl Retention<Slot, ()> for OracleDrop<'_> {
    fn evict(&self, view: &View<'_, Slot, ()>, _now: u64) -> EntryRef {
        view.oldest_where(|it| !self.0.contains(&(*it.key, it.entry.time as usize)))
            .or_else(|| view.oldest_where(|_| true))
            .expect("non-empty memory")
    }
}

fn run_writes<R: Retention<Slot, ()>>(mem: &mut Mem, writes: &Writes, policy: &R) {
    for (ev, ws) in writes {
        mem.write_batch(ws.iter().map(|(s, c, t)| (*s, Entry { time: *ev as u64, payload: (), confidence: *c, tag: Tag(*t) })), *ev as u64, policy);
    }
}

fn simulate(p: &Prep, writes: &Writes, b: usize, arm: &Arm) -> Mem {
    let mut mem = Mem::new(Some(b));
    match arm {
        Arm::Fifo => run_writes(&mut mem, writes, &Oldest),
        Arm::Sym => run_writes(&mut mem, writes, &KeepHeads),
        Arm::SymFelt => run_writes(&mut mem, writes, &KeepHeadsAndTagged),
        Arm::OracleDrop => run_writes(&mut mem, writes, &OracleDrop(&p.needed)),
        Arm::Rl(w) => run_writes(&mut mem, writes, &standard_keep::<Slot, ()>(w.to_vec(), entity_of)),
    }
    mem
}

fn to_chains(m: &Mem) -> Chains {
    m.keys().map(|k| (*k, m.chain(k).map(|e| e.time as usize).collect())).collect()
}


struct Score { now_exact: usize, now_n: usize, past_exact: usize, past_n: usize, felt_exact: usize, felt_n: usize }
impl Score {
    /// Mean of the available NOW / PAST / FELT exact rates.
    fn combined(&self) -> f64 {
        let rs: Vec<f64> = [(self.now_exact, self.now_n), (self.past_exact, self.past_n), (self.felt_exact, self.felt_n)]
            .iter().filter(|(_, n)| *n > 0).map(|&(e, n)| e as f64 / n as f64).collect();
        if rs.is_empty() { 0.0 } else { rs.iter().sum::<f64>() / rs.len() as f64 }
    }
}

/// The memory's FELT answer: the surviving entry with the highest event index among the
/// entity's chains carrying the tag.
fn felt_answer(ent: &Mem, q: &FeltQ) -> Option<usize> {
    ent.latest_where(|k| k.0 == q.entity, |e| e.tag == Tag(q.tag)).map(|(_, e)| e.time as usize)
}

fn score(p: &Prep, ent: &Mem) -> Score {
    let c = to_chains(ent);
    let now_exact = p.now_gold.iter().filter(|(s, g)| c.get(s).and_then(|v| v.last()) == Some(g)).count();
    let past_exact = p.qs.iter().filter(|q| answer(&c, &p.lines, q) == Some(q.gold)).count();
    let felt_exact = p.felt.iter().filter(|q| felt_answer(ent, q) == Some(q.gold)).count();
    Score { now_exact, now_n: p.now_gold.len(), past_exact, past_n: p.qs.len(), felt_exact, felt_n: p.felt.len() }
}


// ---------------------------------------------------------------- tag probe

/// Classes of the tag probe: none / positive / negative (the entry's `Tag` value).
const TAG_CLASSES: usize = 3;

/// `rows`: (feature row, label). Minibatch 64, shuffled each epoch with `SimpleRng::new(seed)`,
/// zero init, Adam. The probe (parameters, forward, per-example gradient) is the SDK's.
fn train_probe(rows: &[(&[f32], u8)], din: usize, seed: u64, epochs: usize, lr: f32) -> SoftmaxProbe {
    let mut p = SoftmaxProbe::zeros(din, TAG_CLASSES);
    let n_par = p.n_params();
    let (mut m, mut v) = (vec![0.0f32; n_par], vec![0.0f32; n_par]);
    let mut rng = SimpleRng::new(seed);
    let mut order: Vec<usize> = (0..rows.len()).collect();
    let mut t = 0i32;
    for _ in 0..epochs {
        for i in (1..order.len()).rev() { let j = rng.below(i + 1); order.swap(i, j); }
        for batch in order.chunks(64) {
            let mut g = vec![0.0f32; n_par];
            for &r in batch {
                let (x, y) = rows[r];
                p.accumulate_gradient(x, y as usize, batch.len(), &mut g);
            }
            t += 1;
            let (b1, b2) = (0.9f32, 0.999f32);
            let (c1, c2) = (1.0 - b1.powi(t), 1.0 - b2.powi(t));
            let w = p.weights_mut();
            for k in 0..n_par {
                m[k] = b1 * m[k] + (1.0 - b1) * g[k];
                v[k] = b2 * v[k] + (1.0 - b2) * g[k] * g[k];
                w[k] -= lr * (m[k] / c1) / ((v[k] / c2).sqrt() + 1e-8);
            }
        }
    }
    p
}

#[derive(Default, Clone, Copy)]
struct ProbeStats { n: usize, correct: usize, n_none: usize, false_tag: usize, n_out: usize, miss: usize }
impl ProbeStats {
    fn json(&self) -> serde_json::Value {
        let r = |a: usize, b: usize| if b == 0 { f64::NAN } else { a as f64 / b as f64 };
        serde_json::json!({"n": self.n, "accuracy": r(self.correct, self.n), "false_tag_rate": r(self.false_tag, self.n_none), "miss_rate": r(self.miss, self.n_out),
            "n_no_outcome": self.n_none, "n_outcome": self.n_out})
    }
}

fn probe_tags(p: &SoftmaxProbe, d: &UnitData, din: usize) -> Vec<u8> { d.x.chunks_exact(din).map(|r| p.predict(r) as u8).collect() }

fn probe_stats(data: &[UnitData], tags: &[Vec<u8>], outcomes: &[Vec<Option<bool>>]) -> ProbeStats {
    let mut s = ProbeStats::default();
    for ((d, t), o) in data.iter().zip(tags).zip(outcomes) {
        for (c, &pt) in d.cands.iter().zip(t) {
            let y = tag_of(o[c.event]);
            s.n += 1; s.correct += (pt == y) as usize;
            if y == 0 { s.n_none += 1; s.false_tag += (pt != 0) as usize; } else { s.n_out += 1; s.miss += (pt != y) as usize; }
        }
    }
    s
}

// ---------------------------------------------------------------- CEM

const TRAIN_MS: [f64; 3] = [1.5, 2.0, 3.0];

fn reward(ps: &[Prep], ws: &[Writes], w: &W) -> f64 {
    let arm = Arm::Rl(*w);
    let mut tot = 0.0;
    for (p, wr) in ps.iter().zip(ws) { for &m in &TRAIN_MS { tot += score(p, &simulate(p, wr, budget(m, p), &arm)).combined(); } }
    tot / (ps.len() * TRAIN_MS.len()) as f64
}

fn bail_if_playing() { if carried::user_playing() { eprintln!("dota2 is running: stopping (rerun to redo)"); std::process::exit(3); } }

/// CEM over the first `nd` weights (the rest stay 0: RL-7 uses nd = 7, RL-10 nd = 10).
fn cem(ps: &[Prep], ws: &[Writes], label: &str, seed: u64, nd: usize, gens: usize, pop: usize, elite: usize, log: &mut std::fs::File) -> W {
    let mut rng = SimpleRng::new(0x0E11 ^ seed.wrapping_mul(0x9E3779B97F4A7C15) ^ label.bytes().fold(7u64, |a, b| a.wrapping_mul(131).wrapping_add(b as u64)));
    let settings = Cem { population: pop, elite, generations: gens, init_mean: 0.0, init_sd: 1.0, sd_floor: 0.05 };
    let active: Vec<bool> = (0..NF).map(|j| j < nd).collect();
    let t0 = Cell::new(std::time::Instant::now());
    let w = settings.maximise(NF, Some(&active), &mut || rng.next_f32(), |samples| {
        bail_if_playing();
        t0.set(std::time::Instant::now());
        samples.par_iter().map(|s| reward(ps, ws, &W::try_from(s.as_slice()).unwrap())).collect()
    }, |g| {
        let secs = t0.get().elapsed().as_secs_f64();
        writeln!(log, "{}", serde_json::json!({"write": label, "cem_seed": seed, "nd": nd, "gen": g.generation, "best": g.best, "mean": g.mean_reward, "secs": secs, "new_mean": g.new_mean})).unwrap();
        if g.generation == 1 || g.generation % 5 == 0 || g.generation == gens { eprintln!("CEM {label} seed {seed} gen {}: best {:.4} mean {:.4} | {secs:.2} s/gen", g.generation, g.best, g.mean_reward); }
    });
    W::try_from(w.as_slice()).unwrap()
}


/// The RL arms: (name, number of active weights). RL-7 forces weights 8..10 to 0.
const RL_ARMS: [(&str, usize); 2] = [("RL-7", 7), ("RL-10", 10)];

/// CEM seeds 0/1/2 for each RL arm of one write arm: (learned weights [arm][seed], weights.json entries).
fn fit_arm(wn: &str, ps: &[Prep], ws: &[Writes], gens: usize, pop: usize, elite: usize, log: &mut std::fs::File) -> (Vec<Vec<W>>, Vec<serde_json::Value>) {
    let (mut per_arm, mut js) = (Vec::new(), Vec::new());
    for (an, nd) in RL_ARMS {
        let mut per = Vec::new();
        for cs in 0..3u64 {
            let w = cem(ps, ws, &format!("{wn}/{an}"), cs, nd, gens, pop, elite, log);
            let r = reward(ps, ws, &w);
            eprintln!("CEM {wn} {an} seed {cs}: final {w:?} Train reward {r:.4}");
            js.push(serde_json::json!({"write": wn, "arm": an, "cem_seed": cs, "weights": w, "train_reward": r}));
            per.push(w);
        }
        per_arm.push(per);
    }
    (per_arm, js)
}

/// Test rows (jsonl lines) of one unit under one write arm, over every m and drop arm.
fn arm_rows(ui: usize, u: &Unit, p: &Prep, wn: &str, w: &Writes, learned: &[Vec<W>]) -> Vec<String> {
    let ms: [(f64, &str); 4] = [(1.5, "1.5"), (2.0, "2"), (3.0, "3"), (f64::INFINITY, "inf")];
    let mut rows = Vec::new();
    let mut emit = |m: &(f64, &str), drop: &str, cs: Option<u64>, arm: &Arm| {
        let ent = simulate(p, w, budget(m.0, p), arm);
        let s = score(p, &ent);
        let mval = if m.0.is_infinite() { serde_json::json!("inf") } else { serde_json::json!(m.0) };
        rows.push(serde_json::json!({"unit": ui, "domain": u.domain.label(), "n_events": p.n_events, "write": wn, "m": mval, "drop": drop,
            "cem_seed": cs, "now_exact": s.now_exact, "now_n": s.now_n, "past_exact": s.past_exact, "past_n": s.past_n,
            "felt_exact": s.felt_exact, "felt_n": s.felt_n, "combined": s.combined(), "entries_kept": ent.len()}).to_string());
    };
    for m in &ms {
        if m.0.is_infinite() { emit(m, "NONE", None, &Arm::Fifo); continue; }
        for (dn, arm) in [("FIFO", Arm::Fifo), ("SYM", Arm::Sym), ("SYM-FELT", Arm::SymFelt), ("ORACLE-DROP", Arm::OracleDrop)] { emit(m, dn, None, &arm); }
        for (ai, (an, _)) in RL_ARMS.iter().enumerate() { for cs in 0..3 { emit(m, an, Some(cs as u64), &Arm::Rl(learned[ai][cs])); } }
    }
    rows
}

// ---------------------------------------------------------------- self-check

fn self_check() {
    let doms = [Domain::People, Domain::Inventory];

    // clause appending: changes untouched, lines only appended to, wordings by split
    for (split, train) in [(Split::Train, true), (Split::Test, false)] {
        let orig = if train { build_split_v(&doms, 3, &[40, 60, 80], 1, split, 1) } else { build_split(&doms, 3, &[40, 60, 80], 0, split) };
        let mut cl = orig.clone();
        let (mut n_ev, mut n_out, mut used) = (0usize, 0usize, HashSet::new());
        for (o, c) in orig.iter().zip(cl.iter_mut()) {
            let outc = add_outcomes(c, train);
            assert_eq!(o.ep.changes, c.ep.changes, "changes untouched");
            assert_eq!(o.ep.change_values, c.ep.change_values);
            assert_eq!(o.ep.chunks[0], c.ep.chunks[0], "opening state untouched");
            assert_eq!(o.ep.chunks.len(), c.ep.chunks.len());
            let (ol, cl_) = (o.ep.chunks[1..].iter().flatten(), c.ep.chunks[1..].iter().flatten());
            for (i, (a, b)) in ol.zip(cl_).enumerate() {
                n_ev += 1;
                assert!(b.starts_with(a.as_str()), "clause only appended");
                let suffix = &b[a.len()..];
                match outc[i] {
                    None => assert!(suffix.is_empty()),
                    Some(pos) => {
                        n_out += 1;
                        let idx = (0..11).find(|&k| routine::clause_text(pos, k) == suffix).expect("suffix is a known clause");
                        used.insert(idx);
                        if train { assert_ne!(idx, routine::HELD_OUT, "Train never uses the held-out wording"); assert!(TRAIN_CLAUSES.contains(&idx)); }
                        else { assert_eq!(idx, routine::HELD_OUT, "Test uses only the held-out wording"); }
                    }
                }
            }
            assert_eq!(outc.len(), o.ep.chunks[1..].iter().map(|c| c.len()).sum::<usize>());
            // outcomes are a function of the unit seed only: rerun gives the same
            let mut c2 = o.clone();
            assert_eq!(add_outcomes(&mut c2, train), outc);
        }
        println!("{}: {n_out}/{n_ev} events with an outcome, wordings used {:?}", if train { "Train" } else { "Test" }, { let mut u: Vec<_> = used.into_iter().collect(); u.sort(); u });
    }
    // same number of RNG draws per event: Train and Test of one seed agree on has-outcome and valence
    {
        let u = build_split_v(&doms, 1, &[60], 1, Split::Train, 1).remove(0);
        let (mut a, mut b) = (u.clone(), u.clone());
        let (oa, ob) = (add_outcomes(&mut a, true), add_outcomes(&mut b, false));
        assert_eq!(oa, ob, "outcome events and valence do not depend on the split");
    }

    let mut units = build_split_v(&doms, 3, &[40, 60, 80], 1, Split::Train, 1);
    let outs: Vec<Vec<Option<bool>>> = units.iter_mut().map(|u| add_outcomes(u, true)).collect();
    let p0 = prep(&units[0], &outs[0]);
    // The mechanisms themselves (oldest / keep-heads / linear keep / standard features) are
    // unit-tested in modgrad-memory::chains; here: the arms as wired, on hand-built writes.
    // slot (0,0): events 0,3 ; slot (1,0): event 1 ; slot (2,0): events 2,5
    let wr = |es: &[(Slot, usize, u8)]| -> Writes { es.iter().map(|&(s, ev, t)| (ev, vec![(s, 1.0, t)])).collect() };
    let kept = |m: &Mem| -> Vec<(Slot, usize)> { let mut v: Vec<(Slot, usize)> = m.view().iter().map(|it| (*it.key, it.entry.time as usize)).collect(); v.sort(); v };
    let base = wr(&[((0, 0), 0, 0), ((1, 0), 1, 0), ((2, 0), 2, 0), ((0, 0), 3, 0), ((2, 0), 5, 0)]);
    assert_eq!(kept(&simulate(&p0, &base, 4, &Arm::Fifo)), vec![((0, 0), 3), ((1, 0), 1), ((2, 0), 2), ((2, 0), 5)], "FIFO drops the oldest");
    assert_eq!(kept(&simulate(&p0, &base, 4, &Arm::Sym)), vec![((0, 0), 3), ((1, 0), 1), ((2, 0), 2), ((2, 0), 5)], "SYM drops oldest non-head");
    assert_eq!(kept(&simulate(&p0, &base, 4, &Arm::SymFelt)), kept(&simulate(&p0, &base, 4, &Arm::Sym)), "SYM-FELT without tags is SYM");
    // SYM-FELT keeps the latest tagged entry of an entity while another non-head is available:
    // entity 0 has tag-2 entries at events 1 and 3 (slot (0,1)), then a head overwrites; budget forces a drop.
    let te = wr(&[((0, 0), 0, 0), ((0, 0), 1, 2), ((1, 0), 2, 0), ((0, 0), 3, 0), ((1, 0), 4, 0)]);
    let m = simulate(&p0, &te, 4, &Arm::SymFelt);
    assert!(kept(&m).contains(&((0, 0), 1)), "latest tagged entry survives: {:?}", kept(&m));
    assert!(!kept(&m).contains(&((0, 0), 0)), "the plain older entry is the one dropped");
    // FELT answer = the surviving entry with the highest event among the entity's tagged chains
    let fm = simulate(&p0, &wr(&[((0, 0), 1, 2), ((0, 1), 3, 2), ((1, 0), 4, 1), ((0, 0), 5, 1)]), usize::MAX, &Arm::Fifo);
    assert_eq!(felt_answer(&fm, &FeltQ { entity: 0, tag: 2, gold: 0 }), Some(3));
    assert_eq!(felt_answer(&fm, &FeltQ { entity: 0, tag: 1, gold: 0 }), Some(5));
    assert_eq!(felt_answer(&fm, &FeltQ { entity: 2, tag: 1, gold: 0 }), None);
    // RL: weight on feature 1 (head) keeps heads; RL-10 weight on "latest negative" keeps that entry
    let mut w = [0.0; NF]; w[0] = 1.0;
    assert!(!kept(&simulate(&p0, &base, 4, &Arm::Rl(w))).contains(&((0, 0), 0)));
    let mut w = [0.0; NF]; w[8] = 5.0; w[3] = 0.1;
    assert!(kept(&simulate(&p0, &te, 4, &Arm::Rl(w))).contains(&((0, 0), 1)), "latest negative-tagged entry kept");
    // m = inf: nothing dropped
    let writes: Writes = vec![(0, vec![((0, 0), 1.0, 0), ((1, 0), 1.0, 1)]), (1, vec![((0, 0), 1.0, 2)]), (2, vec![((0, 0), 0.5, 0)])];
    for arm in [Arm::Fifo, Arm::Sym, Arm::SymFelt, Arm::OracleDrop, Arm::Rl([0.3; NF])] {
        assert_eq!(simulate(&p0, &writes, usize::MAX, &arm).len(), 4, "m=inf drops nothing");
    }
    assert_eq!(simulate(&p0, &writes, 2, &Arm::Fifo).len(), 2);
    // ORACLE-WRITE at m = inf: NOW, PAST and FELT all 1.0 on 5 Train units
    let mut tot_felt = 0;
    for (u, o) in units.iter().zip(&outs).take(5) {
        let p = prep(u, o);
        let s = score(&p, &simulate(&p, &log_writes(u, o), usize::MAX, &Arm::Fifo));
        assert_eq!(s.now_exact, s.now_n, "oracle NOW");
        assert_eq!(s.past_exact, s.past_n, "oracle PAST");
        assert_eq!(s.felt_exact, s.felt_n, "oracle FELT");
        assert!(s.now_n > 0);
        assert!(s.felt_n <= 10);
        tot_felt += s.felt_n;
        assert!((s.combined() - 1.0).abs() < 1e-12);
        println!("unit {} {}: NOW {}/{} PAST {}/{} FELT {}/{}", u.index, u.domain.label(), s.now_exact, s.now_n, s.past_exact, s.past_n, s.felt_exact, s.felt_n);
        for arm in [Arm::OracleDrop, Arm::SymFelt, Arm::Rl([0.3; NF])] { let _ = score(&p, &simulate(&p, &log_writes(u, o), budget(1.5, &p), &arm)); }
        // felt golds are in the needed set
        for q in &p.felt { assert!(p.needed.iter().any(|(s, e)| *e == q.gold && s.0 == q.entity)); }
    }
    assert!(tot_felt > 0, "FELT questions exist");
    // probe sanity: separable toy data is learned
    {
        let xs: Vec<Vec<f32>> = (0..300).map(|i| { let c = i % 3; let mut v = vec![0.0f32; 4]; v[c] = 1.0; v[3] = (i % 7) as f32 * 0.01; v }).collect();
        let rows: Vec<(&[f32], u8)> = xs.iter().enumerate().map(|(i, x)| (x.as_slice(), (i % 3) as u8)).collect();
        let p = train_probe(&rows, 4, 0, 30, 1e-2);
        let acc = rows.iter().filter(|(x, y)| p.predict(x) == *y as usize).count() as f64 / rows.len() as f64;
        assert!(acc > 0.99, "probe accuracy {acc}");
    }
    println!("self-check OK");
}

// ---------------------------------------------------------------- main

fn main() {
    let v: Vec<String> = std::env::args().skip(1).collect();
    if v.iter().any(|a| a == "--self-check") { self_check(); return; }
    let val = |k: &str| v.iter().position(|a| a == k).and_then(|i| v.get(i + 1).cloned());
    let num = |k: &str, d: usize| val(k).map_or(d, |x| x.parse().unwrap());
    let out = PathBuf::from(val("--out").expect("--out"));
    std::fs::create_dir_all(&out).unwrap();
    let (n_train, n_test, epochs) = (num("--train-episodes", 100), num("--test-episodes", 60), num("--epochs", 30));
    let (variety, gens, pop, elite) = (num("--variety", 1), num("--gens", 40), num("--pop", 64), num("--elite", 12));
    let t_all = std::time::Instant::now();

    if let Some(dir) = val("--golden-oracle") {
        // Golden check without the LM: only the ORACLE-WRITE arm, end to end (its writes and tags come
        // from the log and the generated outcomes, so no hidden state is needed). Its rows and weights
        // must equal the ORACLE-WRITE lines of the registered run.
        let dir = PathBuf::from(dir);
        std::fs::create_dir_all(&dir).unwrap();
        let doms = [Domain::People, Domain::Inventory];
        let mut train_u = build_split_v(&doms, n_train, &[40, 60, 80], 1, Split::Train, variety);
        let mut test_u = build_split(&doms, n_test, &[40, 60, 80], 0, Split::Test);
        let train_o: Vec<Vec<Option<bool>>> = train_u.iter_mut().map(|u| add_outcomes(u, true)).collect();
        let test_o: Vec<Vec<Option<bool>>> = test_u.iter_mut().map(|u| add_outcomes(u, false)).collect();
        let train_p: Vec<Prep> = train_u.iter().zip(&train_o).map(|(u, o)| prep(u, o)).collect();
        let test_p: Vec<Prep> = test_u.iter().zip(&test_o).map(|(u, o)| prep(u, o)).collect();
        let train_w: Vec<Writes> = train_u.iter().zip(&train_o).map(|(u, o)| log_writes(u, o)).collect();
        let test_w: Vec<Writes> = test_u.iter().zip(&test_o).map(|(u, o)| log_writes(u, o)).collect();
        let wn = "ORACLE-WRITE";
        let mut cem_log = std::fs::File::create(dir.join("cem_log.jsonl")).unwrap();
        let (learned, wjson) = fit_arm(wn, &train_p, &train_w, gens, pop, elite, &mut cem_log);
        std::fs::write(dir.join("weights.json"), serde_json::to_string_pretty(&wjson).unwrap()).unwrap();
        let lines_by_unit: Vec<Vec<String>> = (0..test_u.len()).into_par_iter().map(|ui| arm_rows(ui, &test_u[ui], &test_p[ui], wn, &test_w[ui], &learned)).collect();
        let mut f = std::fs::File::create(dir.join("rows.jsonl")).unwrap();
        for l in lines_by_unit.iter().flatten() { writeln!(f, "{l}").unwrap(); }
        return;
    }

    let name = "HuggingFaceTB/SmolLM2-360M";
    let snap = hf_cache_snapshot(name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let lm = FrozenLm { model: load_hf_llama_family_bf16(&snap, 4096, None).unwrap(), tok, name: name.into() };
    let dim = lm.model.config.model_dim.get();
    let din = 2 * dim + 1;

    let doms = [Domain::People, Domain::Inventory];
    let mut train_u = build_split_v(&doms, n_train, &[40, 60, 80], 1, Split::Train, variety);
    let mut test_u = build_split(&doms, n_test, &[40, 60, 80], 0, Split::Test);
    // outcome clauses, appended before feature extraction
    let train_o: Vec<Vec<Option<bool>>> = train_u.iter_mut().map(|u| add_outcomes(u, true)).collect();
    let test_o: Vec<Vec<Option<bool>>> = test_u.iter_mut().map(|u| add_outcomes(u, false)).collect();
    let t0 = std::time::Instant::now();
    let feats = |units: &[Unit], label: &str| -> Vec<UnitData> {
        units.iter().enumerate().map(|(i, u)| {
            bail_if_playing();
            if i % 20 == 0 { eprintln!("{label} features: unit {i}/{} ({:.0}s)", units.len(), t0.elapsed().as_secs_f32()); }
            extract(&lm, u, dim)
        }).collect()
    };
    let mut train = feats(&train_u, "train");
    let mut test = feats(&test_u, "test");
    let feat_secs = t0.elapsed().as_secs_f64();
    let feat_per_unit = feat_secs / (train_u.len() + test_u.len()).max(1) as f64;

    let n: f64 = train.iter().map(|d| d.cands.len() as f64).sum();
    let (mut mu, mut sd) = (vec![0.0f64; din], vec![0.0f64; din]);
    for d in &train { for r in d.x.chunks_exact(din) { for j in 0..din { mu[j] += r[j] as f64; sd[j] += (r[j] as f64).powi(2); } } }
    for j in 0..din { mu[j] /= n; sd[j] = (sd[j] / n - mu[j] * mu[j]).max(0.0).sqrt(); }
    let floor = 1e-3 * sd.iter().cloned().fold(0.0, f64::max);
    for d in train.iter_mut().chain(test.iter_mut()) { for r in d.x.chunks_exact_mut(din) { for j in 0..din { r[j] = ((r[j] as f64 - mu[j]) / sd[j].max(floor)) as f32; } } }

    let lr = 1e-3f32;
    let models: Vec<(String, modgrad_lm_memory_bench::slots::Mlp)> = (0..3u64).map(|seed| (format!("SUP-S{seed}"), train_policy("SUP", "SUP", din, seed, epochs, lr, &train, &train_u))).collect();

    // tag probes, one per write seed, trained on all Train candidates
    let t_probe = std::time::Instant::now();
    let probe_rows: Vec<(&[f32], u8)> = train.iter().zip(&train_o).flat_map(|(d, o)| d.cands.iter().zip(d.x.chunks_exact(din)).map(move |(c, r)| (r, tag_of(o[c.event])))).collect();
    let probes: Vec<SoftmaxProbe> = (0..3u64).map(|seed| train_probe(&probe_rows, din, seed, epochs, lr)).collect();
    drop(probe_rows);
    let probe_secs = t_probe.elapsed().as_secs_f64();
    let train_tags: Vec<Vec<Vec<u8>>> = probes.iter().map(|p| train.iter().map(|d| probe_tags(p, d, din)).collect()).collect();
    let test_tags: Vec<Vec<Vec<u8>>> = probes.iter().map(|p| test.iter().map(|d| probe_tags(p, d, din)).collect()).collect();
    let mut probe_json = serde_json::Map::new();
    for s in 0..3 {
        let (st, sr) = (probe_stats(&test, &test_tags[s], &test_o), probe_stats(&train, &train_tags[s], &train_o));
        let (a, b) = (st.json(), sr.json());
        eprintln!("PROBE SUP-S{s}: Test accuracy {:.4}, false-tag rate {:.4}, miss rate {:.4} | Train accuracy {:.4}", a["accuracy"].as_f64().unwrap(), a["false_tag_rate"].as_f64().unwrap(), a["miss_rate"].as_f64().unwrap(), b["accuracy"].as_f64().unwrap());
        probe_json.insert(format!("SUP-S{s}"), serde_json::json!({"test": a, "train": b}));
    }
    eprintln!("probes trained in {probe_secs:.1}s");

    let train_p: Vec<Prep> = train_u.iter().zip(&train_o).map(|(u, o)| prep(u, o)).collect();
    let test_p: Vec<Prep> = test_u.iter().zip(&test_o).map(|(u, o)| prep(u, o)).collect();
    // write arms: ORACLE-WRITE then SUP-S0..2
    let mut wnames = vec!["ORACLE-WRITE".to_string()];
    let mut train_w: Vec<Vec<Writes>> = vec![train_u.iter().zip(&train_o).map(|(u, o)| log_writes(u, o)).collect()];
    let mut test_w: Vec<Vec<Writes>> = vec![test_u.iter().zip(&test_o).map(|(u, o)| log_writes(u, o)).collect()];
    for (s, (nm, m)) in models.iter().enumerate() {
        wnames.push(nm.clone());
        train_w.push(train.iter().enumerate().map(|(i, d)| sup_writes(d, &m.forward(&d.x).1, &train_tags[s][i])).collect());
        test_w.push(test.iter().enumerate().map(|(i, d)| sup_writes(d, &m.forward(&d.x).1, &test_tags[s][i])).collect());
    }
    // Train-side writes per unit by domain
    let mut written = serde_json::Map::new();
    for (wi, wn) in wnames.iter().enumerate() {
        let mut per = [[0usize; 2]; 2];
        for (u, w) in train_u.iter().zip(&train_w[wi]) { let k = usize::from(u.domain == Domain::Inventory); per[k][0] += w.iter().map(|x| x.1.len()).sum::<usize>(); per[k][1] += 1; }
        let avg = |k: usize| per[k][0] as f64 / per[k][1].max(1) as f64;
        eprintln!("{wn}: mean entries written per Train unit: PEOPLE {:.1}, INVENTORY {:.1}", avg(0), avg(1));
        written.insert(wn.clone(), serde_json::json!({"PEOPLE": avg(0), "INVENTORY": avg(1)}));
    }
    // Train outcome counts and FELT questions per unit, by domain
    let mut outc = serde_json::Map::new();
    for dom in doms {
        let idx: Vec<usize> = (0..train_u.len()).filter(|&i| train_u[i].domain == dom).collect();
        let k = idx.len().max(1) as f64;
        let ev: f64 = idx.iter().map(|&i| train_o[i].iter().filter(|o| o.is_some()).count() as f64).sum::<f64>() / k;
        let pos: f64 = idx.iter().map(|&i| train_o[i].iter().filter(|o| **o == Some(true)).count() as f64).sum::<f64>() / k;
        let felt: f64 = idx.iter().map(|&i| train_p[i].felt.len() as f64).sum::<f64>() / k;
        let events: f64 = idx.iter().map(|&i| train_o[i].len() as f64).sum::<f64>() / k;
        eprintln!("Train {}: {events:.1} events, {ev:.1} outcome events ({pos:.1} positive) and {felt:.2} FELT questions per unit", dom.label());
        outc.insert(dom.label().to_string(), serde_json::json!({"events_per_unit": events, "outcome_events_per_unit": ev, "positive_per_unit": pos, "felt_questions_per_unit": felt}));
    }

    // CEM: RL-7 (mask: weights 8..10 forced to 0) and RL-10, per write arm x CEM seed
    let mut cem_log = std::fs::File::create(out.join("cem_log.jsonl")).unwrap();
    let t_cem = std::time::Instant::now();
    let mut learned: Vec<Vec<Vec<W>>> = Vec::new();
    let mut wjson = Vec::new();
    for (wi, wn) in wnames.iter().enumerate() {
        let (per_arm, js) = fit_arm(wn, &train_p, &train_w[wi], gens, pop, elite, &mut cem_log);
        wjson.extend(js);
        learned.push(per_arm);
    }
    let cem_secs = t_cem.elapsed().as_secs_f64();
    let cem_per_gen = cem_secs / (wnames.len() * RL_ARMS.len() * 3 * gens).max(1) as f64;
    std::fs::write(out.join("weights.json"), serde_json::to_string_pretty(&wjson).unwrap()).unwrap();

    // Test rows
    let lines_by_unit: Vec<Vec<String>> = (0..test_u.len()).into_par_iter().map(|ui| {
        wnames.iter().enumerate().flat_map(|(wi, wn)| arm_rows(ui, &test_u[ui], &test_p[ui], wn, &test_w[wi][ui], &learned[wi])).collect()
    }).collect();
    let mut f = std::fs::File::create(out.join("rows.jsonl")).unwrap();
    for l in lines_by_unit.iter().flatten() { writeln!(f, "{l}").unwrap(); }

    let no_past = |ps: &[Prep]| ps.iter().filter(|p| p.qs.is_empty()).count();
    let summary = serde_json::json!({
        "args": v, "n_train_units": train_u.len(), "n_test_units": test_u.len(), "variety": variety, "gens": gens, "pop": pop, "elite": elite, "epochs": epochs,
        "train_clause_wordings_per_valence": TRAIN_CLAUSES.len(), "heldout_clause_index": routine::HELD_OUT,
        "units_without_past_questions": {"train": no_past(&train_p), "test": no_past(&test_p)},
        "train_entries_written_per_unit": written,
        "train_outcomes_and_felt_per_unit": outc,
        "tag_probe": probe_json, "probe_secs": probe_secs,
        "feature_extraction_secs_per_unit": feat_per_unit, "cem_secs_per_generation": cem_per_gen, "cem_secs_total": cem_secs,
        "wall_secs": t_all.elapsed().as_secs_f64(),
    });
    std::fs::write(out.join("summary.json"), serde_json::to_string_pretty(&summary).unwrap()).unwrap();
    eprintln!("done: features {feat_per_unit:.2} s/unit, CEM {cem_per_gen:.2} s/gen, wall {:.0}s", t_all.elapsed().as_secs_f32());
}
