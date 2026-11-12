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
//!
//! Outputs: rows.jsonl (one row per Test unit x write arm x m x drop arm x cem seed;
//! m = "inf" rows carry drop = "NONE"; scores are fractions in 0..1), cem_log.jsonl,
//! weights.json, summary.json.
#![allow(dead_code)]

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

#[derive(Clone, Copy)]
struct Entry { slot: Slot, ev: usize, conf: f64, tag: u8 }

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

fn sid(s: Slot) -> usize { s.0 * 2 + s.1 }

/// For each entry: it is tagged (tag != 0) and has the highest event index among the
/// surviving entries of its entity (any attribute) with that tag. `want` restricts to one tag.
fn latest_tagged(ent: &[Entry], want: Option<u8>) -> Vec<bool> {
    let mut best: HashMap<(usize, u8), usize> = HashMap::new();
    for e in ent { if e.tag != 0 { let b = best.entry((e.slot.0, e.tag)).or_insert(e.ev); if e.ev > *b { *b = e.ev; } } }
    ent.iter().map(|e| e.tag != 0 && want.map_or(true, |t| t == e.tag) && best[&(e.slot.0, e.tag)] == e.ev).collect()
}

/// The ten keep-score features for every entry, at decision time `cur`.
fn features(ent: &[Entry], cur: usize) -> Vec<W> {
    let mut chain: Vec<Vec<usize>> = vec![Vec::new(); 32];
    for (i, e) in ent.iter().enumerate() { chain[sid(e.slot)].push(i); }
    let maxlen = chain.iter().map(|c| c.len()).max().unwrap_or(1).max(1) as f64;
    let head_ev = |c: &Vec<usize>| ent[*c.last().unwrap()].ev;
    let nonempty: Vec<usize> = (0..32).filter(|&s| !chain[s].is_empty()).collect();
    let mut cnt = vec![0usize; ent.len()];
    for &s in &nonempty { for &s2 in &nonempty {
        if s2 == s { continue; }
        let t = head_ev(&chain[s2]);
        if let Some(&i) = chain[s].iter().rev().find(|&&i| ent[i].ev < t) { cnt[i] += 1; }
    } }
    let denom = nonempty.len().saturating_sub(1) as f64;
    let (lneg, lpos) = (latest_tagged(ent, Some(2)), latest_tagged(ent, Some(1)));
    let mut f = vec![[0.0; NF]; ent.len()];
    for c in &chain { for (pos, &i) in c.iter().enumerate() {
        let depth = c.len() - 1 - pos;
        f[i] = [
            (depth == 0) as u8 as f64,
            (depth == 1) as u8 as f64,
            1.0 / (1.0 + depth as f64),
            1.0 - (cur as f64 - ent[i].ev as f64) / (cur as f64 + 1.0),
            c.len() as f64 / maxlen,
            if denom > 0.0 { cnt[i] as f64 / denom } else { 0.0 },
            ent[i].conf,
            (ent[i].tag != 0) as u8 as f64,
            lneg[i] as u8 as f64,
            lpos[i] as u8 as f64,
        ];
    } }
    f
}

fn is_head(ent: &[Entry]) -> Vec<bool> {
    let mut last: HashMap<Slot, usize> = HashMap::new();
    for (i, e) in ent.iter().enumerate() { last.insert(e.slot, i); }
    ent.iter().enumerate().map(|(i, e)| last[&e.slot] == i).collect()
}

/// index of the oldest (lowest event, then lower slot) entry among those where `ok`.
fn oldest(ent: &[Entry], ok: &dyn Fn(usize) -> bool) -> Option<usize> {
    (0..ent.len()).filter(|&i| ok(i)).min_by_key(|&i| (ent[i].ev, ent[i].slot))
}

fn pick(ent: &[Entry], cur: usize, arm: &Arm, p: &Prep) -> usize {
    match arm {
        Arm::Fifo => oldest(ent, &|_| true).unwrap(),
        Arm::Sym => { let h = is_head(ent); oldest(ent, &|i| !h[i]).or_else(|| oldest(ent, &|_| true)).unwrap() }
        Arm::SymFelt => {
            let (h, l) = (is_head(ent), latest_tagged(ent, None));
            oldest(ent, &|i| !h[i] && !l[i]).or_else(|| oldest(ent, &|i| !h[i])).or_else(|| oldest(ent, &|_| true)).unwrap()
        }
        Arm::OracleDrop => oldest(ent, &|i| !p.needed.contains(&(ent[i].slot, ent[i].ev))).or_else(|| oldest(ent, &|_| true)).unwrap(),
        Arm::Rl(w) => {
            let f = features(ent, cur);
            let sc: Vec<f64> = f.iter().map(|x| x.iter().zip(w).map(|(a, b)| a * b).sum()).collect();
            (0..ent.len()).min_by(|&a, &b| sc[a].total_cmp(&sc[b]).then((ent[a].ev, ent[a].slot).cmp(&(ent[b].ev, ent[b].slot)))).unwrap()
        }
    }
}

fn simulate(p: &Prep, writes: &Writes, b: usize, arm: &Arm) -> Vec<Entry> {
    let mut ent: Vec<Entry> = Vec::new();
    for (ev, ws) in writes {
        for (s, c, t) in ws { ent.push(Entry { slot: *s, ev: *ev, conf: *c, tag: *t }); }
        while ent.len() > b { let i = pick(&ent, *ev, arm, p); ent.remove(i); }
    }
    ent
}

fn to_chains(ent: &[Entry]) -> Chains {
    let mut c: Chains = HashMap::new();
    for e in ent { c.entry(e.slot).or_default().push(e.ev); }
    c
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
fn felt_answer(ent: &[Entry], q: &FeltQ) -> Option<usize> {
    ent.iter().filter(|e| e.slot.0 == q.entity && e.tag == q.tag).map(|e| e.ev).max()
}

fn score(p: &Prep, ent: &[Entry]) -> Score {
    let c = to_chains(ent);
    let now_exact = p.now_gold.iter().filter(|(s, g)| c.get(s).and_then(|v| v.last()) == Some(g)).count();
    let past_exact = p.qs.iter().filter(|q| answer(&c, &p.lines, q) == Some(q.gold)).count();
    let felt_exact = p.felt.iter().filter(|q| felt_answer(ent, q) == Some(q.gold)).count();
    Score { now_exact, now_n: p.now_gold.len(), past_exact, past_n: p.qs.len(), felt_exact, felt_n: p.felt.len() }
}

// ---------------------------------------------------------------- tag probe

/// Three-way linear softmax (none / positive / negative) with bias; zero init, Adam.
struct Probe { din: usize, w: Vec<f32> }

impl Probe {
    fn logits(&self, x: &[f32]) -> [f32; 3] {
        let d = self.din;
        let mut z = [0.0f32; 3];
        for c in 0..3 { let w = &self.w[c * (d + 1)..(c + 1) * (d + 1)]; z[c] = w[d] + x.iter().zip(w).map(|(a, b)| a * b).sum::<f32>(); }
        z
    }
    fn predict(&self, x: &[f32]) -> u8 {
        let z = self.logits(x);
        (0..3).max_by(|&a, &b| z[a].total_cmp(&z[b]).then(b.cmp(&a))).unwrap() as u8
    }
}

/// `rows`: (feature row, label). Minibatch 64, shuffled each epoch with `SimpleRng::new(seed)`.
fn train_probe(rows: &[(&[f32], u8)], din: usize, seed: u64, epochs: usize, lr: f32) -> Probe {
    let n_par = 3 * (din + 1);
    let mut p = Probe { din, w: vec![0.0; n_par] };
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
                let z = p.logits(x);
                let mx = z.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let e: Vec<f32> = z.iter().map(|a| (a - mx).exp()).collect();
                let s: f32 = e.iter().sum();
                for c in 0..3 {
                    let d = (e[c] / s - (c == y as usize) as u8 as f32) / batch.len() as f32;
                    let gw = &mut g[c * (din + 1)..(c + 1) * (din + 1)];
                    for (gj, xj) in gw.iter_mut().zip(x) { *gj += d * xj; }
                    gw[din] += d;
                }
            }
            t += 1;
            let (b1, b2) = (0.9f32, 0.999f32);
            let (c1, c2) = (1.0 - b1.powi(t), 1.0 - b2.powi(t));
            for k in 0..n_par {
                m[k] = b1 * m[k] + (1.0 - b1) * g[k];
                v[k] = b2 * v[k] + (1.0 - b2) * g[k] * g[k];
                p.w[k] -= lr * (m[k] / c1) / ((v[k] / c2).sqrt() + 1e-8);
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

fn probe_tags(p: &Probe, d: &UnitData, din: usize) -> Vec<u8> { d.x.chunks_exact(din).map(|r| p.predict(r)).collect() }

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

fn gauss(rng: &mut SimpleRng) -> f64 {
    let u1 = (rng.next_f32() as f64).max(1e-12);
    let u2 = rng.next_f32() as f64;
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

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
    let (mut mean, mut sd) = ([0.0f64; NF], [1.0f64; NF]);
    for g in 1..=gens {
        bail_if_playing();
        let t0 = std::time::Instant::now();
        let samples: Vec<W> = (0..pop).map(|_| { let mut s = [0.0; NF]; for j in 0..nd { s[j] = mean[j] + sd[j] * gauss(&mut rng); } s }).collect();
        let rw: Vec<f64> = samples.par_iter().map(|s| reward(ps, ws, s)).collect();
        let mut order: Vec<usize> = (0..pop).collect();
        order.sort_by(|&a, &b| rw[b].total_cmp(&rw[a]).then(a.cmp(&b)));
        let el: Vec<&W> = order.iter().take(elite).map(|&i| &samples[i]).collect();
        for j in 0..nd {
            let m = el.iter().map(|s| s[j]).sum::<f64>() / el.len() as f64;
            let v = el.iter().map(|s| (s[j] - m).powi(2)).sum::<f64>() / el.len() as f64;
            mean[j] = m; sd[j] = v.sqrt().max(0.05);
        }
        let (best, avg) = (rw[order[0]], rw.iter().sum::<f64>() / pop as f64);
        let secs = t0.elapsed().as_secs_f64();
        writeln!(log, "{}", serde_json::json!({"write": label, "cem_seed": seed, "nd": nd, "gen": g, "best": best, "mean": avg, "secs": secs, "new_mean": mean})).unwrap();
        if g == 1 || g % 5 == 0 || g == gens { eprintln!("CEM {label} seed {seed} gen {g}: best {best:.4} mean {avg:.4} | {secs:.2} s/gen"); }
    }
    mean
}

// ---------------------------------------------------------------- self-check

fn self_check() {
    let mk = |s: Slot, ev: usize| Entry { slot: s, ev, conf: 1.0, tag: 0 };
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
    let rl_tag = |s: Slot, ev: usize, tag: u8| Entry { slot: s, ev, conf: 1.0, tag };
    // slot (0,0): events 0,3 ; slot (1,0): event 1 ; slot (2,0): events 2,5
    let ent = vec![mk((0, 0), 0), mk((1, 0), 1), mk((2, 0), 2), mk((0, 0), 3), mk((2, 0), 5)];
    assert_eq!(pick(&ent, 5, &Arm::Fifo, &p0), 0, "FIFO drops the oldest");
    assert_eq!(pick(&ent, 5, &Arm::Sym, &p0), 0, "SYM drops oldest non-head");
    assert_eq!(pick(&ent, 5, &Arm::SymFelt, &p0), 0, "SYM-FELT without tags is SYM");
    let mut r = SimpleRng::new(7);
    for _ in 0..300 {
        let n = 2 + r.below(12);
        let mut e: Vec<Entry> = (0..n).map(|i| rl_tag((r.below(4), r.below(2)), i * 2 + r.below(2), r.below(3) as u8)).collect();
        e.sort_by_key(|x| x.ev);
        let h = is_head(&e);
        let l = latest_tagged(&e, None);
        // latest-tagged definition: highest event among surviving entries of the entity with that tag
        for (i, x) in e.iter().enumerate() {
            let want = x.tag != 0 && !e.iter().any(|y| y.slot.0 == x.slot.0 && y.tag == x.tag && y.ev > x.ev);
            assert_eq!(l[i], want);
        }
        let i = pick(&e, 30, &Arm::Sym, &p0);
        if h.iter().any(|&x| !x) { assert!(!h[i], "SYM dropped a head with a non-head present"); }
        let i = pick(&e, 30, &Arm::SymFelt, &p0);
        if h.iter().any(|&x| !x) { assert!(!h[i], "SYM-FELT dropped a head with a non-head present"); }
        if (0..e.len()).any(|k| !h[k] && !l[k]) { assert!(!h[i] && !l[i], "SYM-FELT dropped a head or latest-tagged entry with another available"); }
    }
    let heads = vec![mk((0, 0), 4), mk((1, 0), 2), mk((2, 0), 9)];
    assert_eq!(pick(&heads, 9, &Arm::Sym, &p0), 1);
    assert_eq!(pick(&heads, 9, &Arm::SymFelt, &p0), 1);
    // features 8, 9, 10
    let te = vec![rl_tag((0, 0), 1, 2), rl_tag((0, 1), 3, 2), rl_tag((1, 0), 4, 1), rl_tag((0, 0), 5, 1), rl_tag((0, 1), 6, 0)];
    let f = features(&te, 6);
    let got: Vec<[f64; 3]> = f.iter().map(|x| [x[7], x[8], x[9]]).collect();
    assert_eq!(got, vec![[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [1.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 0.0, 0.0]]);
    // two slots of one entity sharing the latest event both count
    let te2 = vec![rl_tag((0, 0), 5, 2), rl_tag((0, 1), 5, 2), rl_tag((0, 0), 2, 2)];
    assert_eq!(latest_tagged(&te2, Some(2)), vec![true, true, false]);
    // RL: weight on feature 1 (head) keeps heads; RL-7 mask: weights 8..10 zero => same as RL with them present but 0
    let mut w = [0.0; NF]; w[0] = 1.0;
    assert!(!is_head(&ent)[pick(&ent, 5, &Arm::Rl(w), &p0)]);
    // RL-10 weight on "latest negative" keeps that entry
    let mut w = [0.0; NF]; w[8] = 5.0; w[3] = 0.1;
    let i = pick(&te, 6, &Arm::Rl(w), &p0);
    assert!(i != 1, "latest negative-tagged entry kept");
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
        let acc = rows.iter().filter(|(x, y)| p.predict(x) == *y).count() as f64 / rows.len() as f64;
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
    let probes: Vec<Probe> = (0..3u64).map(|seed| train_probe(&probe_rows, din, seed, epochs, lr)).collect();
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
    let rl_arms: [(&str, usize); 2] = [("RL-7", 7), ("RL-10", 10)];
    let mut cem_log = std::fs::File::create(out.join("cem_log.jsonl")).unwrap();
    let t_cem = std::time::Instant::now();
    let mut learned: Vec<Vec<Vec<W>>> = Vec::new();
    let mut wjson = Vec::new();
    for (wi, wn) in wnames.iter().enumerate() {
        let mut per_arm = Vec::new();
        for (an, nd) in rl_arms {
            let mut per = Vec::new();
            for cs in 0..3u64 {
                let w = cem(&train_p, &train_w[wi], &format!("{wn}/{an}"), cs, nd, gens, pop, elite, &mut cem_log);
                let r = reward(&train_p, &train_w[wi], &w);
                eprintln!("CEM {wn} {an} seed {cs}: final {w:?} Train reward {r:.4}");
                wjson.push(serde_json::json!({"write": wn, "arm": an, "cem_seed": cs, "weights": w, "train_reward": r}));
                per.push(w);
            }
            per_arm.push(per);
        }
        learned.push(per_arm);
    }
    let cem_secs = t_cem.elapsed().as_secs_f64();
    let cem_per_gen = cem_secs / (wnames.len() * rl_arms.len() * 3 * gens).max(1) as f64;
    std::fs::write(out.join("weights.json"), serde_json::to_string_pretty(&wjson).unwrap()).unwrap();

    // Test rows
    let ms: [(f64, &str); 4] = [(1.5, "1.5"), (2.0, "2"), (3.0, "3"), (f64::INFINITY, "inf")];
    let lines_by_unit: Vec<Vec<String>> = (0..test_u.len()).into_par_iter().map(|ui| {
        let (u, p) = (&test_u[ui], &test_p[ui]);
        let mut rows = Vec::new();
        for (wi, wn) in wnames.iter().enumerate() {
            let w = &test_w[wi][ui];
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
                for (ai, (an, _)) in rl_arms.iter().enumerate() { for cs in 0..3 { emit(m, an, Some(cs as u64), &Arm::Rl(learned[wi][ai][cs])); } }
            }
        }
        rows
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
