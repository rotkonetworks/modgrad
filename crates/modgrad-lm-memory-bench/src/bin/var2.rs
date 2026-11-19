//! VAR-2 (docs/design/var2-generated-wordings.md): ENT-1b plus generated Train wordings for the two INVENTORY
//! event types (variety level 2). Arms: GIVEN-LIST, DISCOVERED-WIDE (ENT-1b's arm, rerun: same labels and seeds),
//! DISCOVERED-WIDE-V2 (147-word vocabulary + level-2 Train), ORACLE-WRITE.
//!
//!   MODGRAD_BACKEND=cpu var2 --out DIR --vocab benchmarks/ent1b/vocab/vocab.txt --wordings benchmarks/var2/wordings.json
//!       [--train-episodes 100] [--test-episodes 60] [--epochs 30] [--gens 40] [--pop 64] [--elite 12]
//!   var2 --self-check                  (no LM)
//!   --smoke (hidden): skip the vocabulary and wordings hash checks (dry-run files).
//!
//! Outputs: rows.jsonl (with `arm`), cem_log.jsonl, weights.json, summary.json (scores are fractions in 0..1).
//! summary.json `discovered_test_write_stats_renamed` also carries item / people write recall on Test split by
//! the event line's form (held-out index-3 form vs the three Train forms).
#![allow(dead_code)]

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::io::Write;
use std::path::PathBuf;

use rayon::prelude::*;

use modgrad_compute::neuron::SimpleRng;
use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::FrozenLm;
use modgrad_lm_memory_bench::carried;
use modgrad_lm_memory_bench::slots::{attr_id, find_word, key_of, train_policy, Cand, Mlp, UnitData, LAYER, N_ATTR};
use modgrad_lm_memory_bench::state_track::{build_split, build_split_v, build_split_w, is_heldout_form, slot_entities, Domain, Split, Unit, Wordings, DOMAINS};

/// (entity index or word id, attribute)
type Slot = (usize, usize);
type Chains = HashMap<Slot, Vec<usize>>;

const NEW_PEOPLE: [&str; 8] = ["Lena", "Omar", "Petra", "Hugo", "Yuki", "Dario", "Nadia", "Felix"];
const NEW_ITEMS: [&str; 12] = ["vase", "coin", "mug", "diary", "glove", "radio", "candle", "atlas", "brooch", "pencil", "clock", "teapot"];

fn new_names(d: Domain) -> &'static [&'static str] { match d { Domain::People => &NEW_PEOPLE, Domain::Inventory => &NEW_ITEMS, Domain::Files => unreachable!() } }
fn orig_names(d: Domain) -> Vec<String> { slot_entities(d).0.iter().map(|s| s.to_string()).collect() }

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

/// The log's per-key history (entity-index slots): slot -> [(event, value)] in event order.
fn log_history(u: &Unit) -> HashMap<Slot, Vec<(usize, String)>> {
    let mut h: HashMap<Slot, Vec<(usize, String)>> = HashMap::new();
    for ((ev, key), val) in u.ep.changes.iter().zip(&u.ep.change_values) {
        if let Some(s) = key_slot(u.domain, key) { h.entry(s).or_default().push((*ev, val.clone())); }
    }
    h
}

fn last_before(h: &HashMap<Slot, Vec<(usize, String)>>, slot: Slot, before: usize) -> Option<usize> {
    h.get(&slot)?.iter().rev().find(|(e, _)| *e < before).map(|(e, _)| *e)
}

fn build_questions(u: &Unit) -> Vec<PastQ> {
    let (names, _) = slot_entities(u.domain);
    let h = log_history(u);
    let (mut prev, mut same, mut other) = (Vec::new(), Vec::new(), Vec::new());
    let n_attr = if u.domain == Domain::People { 2 } else { 1 };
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

/// A unit's writes in event order: (event index, [(slot, confidence)]), one entry per (slot, event).
type Writes = Vec<(usize, Vec<(Slot, f64)>)>;

/// Group (event, slot, confidence) triples; a repeated (slot, event) keeps the highest confidence.
fn writes_from(items: impl Iterator<Item = (usize, Slot, f64)>) -> Writes {
    let mut m: BTreeMap<usize, BTreeMap<Slot, f64>> = BTreeMap::new();
    for (e, s, c) in items { let x = m.entry(e).or_default().entry(s).or_insert(c); if c > *x { *x = c; } }
    m.into_iter().map(|(e, v)| (e, v.into_iter().collect())).collect()
}

fn log_writes(u: &Unit) -> Writes {
    writes_from(log_history(u).into_iter().flat_map(|(s, v)| v.into_iter().map(move |(e, _)| (e, s, 1.0))))
}

fn sup_writes(d: &UnitData, z: &[f32]) -> Writes {
    writes_from(d.cands.iter().enumerate().flat_map(|(i, cand)| (0..d.n_attr).filter_map(move |a| {
        let zz = z[i * N_ATTR + attr_id(d.domain, a)] as f64;
        (zz > 0.0).then(|| (cand.event, (cand.entity, a), 1.0 / (1.0 + (-zz).exp())))
    })))
}

/// Writes from perfect labels: exactly where y is true.
fn label_writes(d: &UnitData) -> Writes {
    writes_from(d.cands.iter().enumerate().flat_map(|(i, c)| (0..d.n_attr).filter(move |&a| d.y[i][a]).map(move |a| (c.event, (c.entity, a), 1.0))))
}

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

// ---------------------------------------------------------------- renaming, candidates

/// Maximal ASCII-alphanumeric runs of `line`: (byte start, byte length).
fn runs(line: &str) -> Vec<(usize, usize)> {
    let b = line.as_bytes();
    let mut v = Vec::new();
    let mut i = 0;
    while i < b.len() {
        if b[i].is_ascii_alphanumeric() {
            let s = i;
            while i < b.len() && b[i].is_ascii_alphanumeric() { i += 1; }
            v.push((s, i - s));
        } else { i += 1; }
    }
    v
}

/// Whole-word replacement of `from[i]` by `to[i]`, all occurrences, in one pass (a new name is never re-replaced).
fn rename_line(line: &str, from: &[String], to: &[&str]) -> String {
    let mut out = String::with_capacity(line.len() + 8);
    let mut last = 0;
    for (s, l) in runs(line) {
        let w = &line[s..s + l];
        if let Some(i) = from.iter().position(|n| n == w) {
            out.push_str(&line[last..s]);
            out.push_str(to[i]);
            last = s + l;
        }
    }
    out.push_str(&line[last..]);
    out
}

fn unit_lines(u: &Unit) -> Vec<String> { u.ep.chunks[1..].iter().flatten().cloned().collect() }

fn renamed_lines(u: &Unit) -> Vec<String> {
    let from = orig_names(u.domain);
    unit_lines(u).iter().map(|l| rename_line(l, &from, new_names(u.domain))).collect()
}

/// No new name (either domain's list) occurs as a whole word, case-insensitively, in any line of any chunk of `units`.
fn assert_new_names_absent(units: &[Unit], what: &str) {
    let all: Vec<String> = NEW_PEOPLE.iter().chain(NEW_ITEMS.iter()).map(|s| s.to_lowercase()).collect();
    for u in units { for line in u.ep.chunks.iter().flatten() {
        let low = line.to_lowercase();
        for n in &all { assert!(find_word(&low, n).is_none(), "new name {n} occurs in {what} line: {line}"); }
    } }
}

/// One candidate before features: its byte span in the line, its slot id and its labels.
struct Span { event: usize, s: usize, len: usize, id: usize, y: Vec<bool>, first: bool, tpl: bool }

struct Spans { v: Vec<Span>, /// DISCOVERED: distinct lower-cased words (id = index); GIVEN-LIST: empty
    vocab: Vec<String> }

/// Candidates of `lines`. `used` = the entity names as they appear in these lines (index = entity).
fn spans(domain: Domain, changes: &[(usize, String)], lines: &[String], used: &[String], discovered: bool) -> Spans {
    let n_attr = slot_entities(domain).1.len();
    let changed = |e: usize, ent: usize, at: usize| { let k = key_of(domain, ent, at); changes.iter().any(|(ev, key)| *ev == e && *key == k) };
    let (mut v, mut vocab, mut vid) = (Vec::new(), Vec::<String>::new(), HashMap::<String, usize>::new());
    for (e, line) in lines.iter().enumerate() {
        let tpl = line.contains("->") || line.starts_with("Log:") || line.starts_with("Org change:");
        if !discovered {
            let mut found: Vec<(usize, usize)> = used.iter().enumerate().filter_map(|(i, n)| find_word(line, n).map(|s| (s, i))).collect();
            found.sort();
            for (rank, &(s, ent)) in found.iter().enumerate() {
                v.push(Span { event: e, s, len: used[ent].len(), id: ent, y: (0..n_attr).map(|at| changed(e, ent, at)).collect(), first: rank == 0, tpl });
            }
        } else {
            let mut seen: HashSet<usize> = HashSet::new();
            for (s, l) in runs(line) {
                let w = &line[s..s + l];
                let low = w.to_lowercase();
                let next = vocab.len();
                let id = *vid.entry(low.clone()).or_insert(next);
                if id == next { vocab.push(low); }
                let ent = used.iter().position(|n| n == w);
                let first_of_name = ent.map_or(false, |i| seen.insert(i));
                let y = (0..n_attr).map(|at| first_of_name && changed(e, ent.unwrap(), at)).collect();
                v.push(Span { event: e, s, len: l, id, y, first: false, tpl });
            }
        }
    }
    Spans { v, vocab }
}

/// Hidden states of a unit's lines (shared by both arms).
fn hidden(lm: &FrozenLm, lines: &[String]) -> (Vec<Vec<u32>>, Vec<Vec<f32>>) {
    let toks: Vec<Vec<u32>> = lines.iter().map(|l| lm.encode(l)).collect();
    let hid = lm.token_hidden_packed(&toks, LAYER);
    (toks, hid)
}

/// Feature rows exactly as `slots::extract`: mean hidden over the word's tokens, last-token hidden, a / t.
fn build_ud(lm: &FrozenLm, domain: Domain, sp: &Spans, lines: &[String], toks: &[Vec<u32>], hid: &[Vec<f32>], dim: usize) -> UnitData {
    let n_attr = slot_entities(domain).1.len();
    let (mut cands, mut x, mut y) = (Vec::with_capacity(sp.v.len()), Vec::with_capacity(sp.v.len() * (2 * dim + 1)), Vec::with_capacity(sp.v.len()));
    for c in &sp.v {
        let (line, t, h) = (&lines[c.event], toks[c.event].len(), &hid[c.event]);
        let a = lm.encode(&line[..c.s]).len().min(t - 1);
        let b = lm.encode(&line[..c.s + c.len]).len().clamp(a + 1, t);
        let mut f = vec![0.0f32; 2 * dim + 1];
        for k in a..b { for j in 0..dim { f[j] += h[k * dim + j] / (b - a) as f32; } }
        f[dim..2 * dim].copy_from_slice(&h[(t - 1) * dim..t * dim]);
        f[2 * dim] = a as f32 / t as f32;
        x.extend_from_slice(&f);
        y.push(c.y.clone());
        cands.push(Cand { event: c.event, entity: c.id, first: c.first, heldout_tpl: c.tpl });
    }
    UnitData { domain, cands, x, y, n_attr }
}

/// Labels only (no features): for the self-check.
fn label_ud(domain: Domain, sp: &Spans) -> UnitData {
    let n_attr = slot_entities(domain).1.len();
    UnitData { domain, cands: sp.v.iter().map(|c| Cand { event: c.event, entity: c.id, first: c.first, heldout_tpl: c.tpl }).collect(), x: Vec::new(), y: sp.v.iter().map(|c| c.y.clone()).collect(), n_attr }
}

// ---------------------------------------------------------------- memory simulation

const NF: usize = 7;
type W7 = [f64; NF];

#[derive(Clone, Copy)]
struct Entry { slot: Slot, ev: usize, conf: f64 }

#[derive(Clone)]
enum Arm { Fifo, Sym, Rl(W7), OracleDrop }

struct Prep {
    domain: Domain,
    seed: u64,
    n_events: usize,
    /// The lines the memory's chains index (renamed or original).
    lines: Vec<String>,
    qs: Vec<PastQ>,
    /// (slot, last change event) for every slot with >= 1 log change.
    now_gold: Vec<(Slot, usize)>,
    needed: HashSet<(Slot, usize)>,
    /// True slot count (entities x attributes), also for DISCOVERED.
    n_slots: usize,
}

/// `lines`/`used`: the text the memory sees and its entity names. `map`: entity index -> slot id
/// (DISCOVERED: id of the lower-cased name in the unit's word list); None = entity index.
fn prep(u: &Unit, lines: Vec<String>, used: &[String], map: Option<&[usize]>) -> Prep {
    let h = log_history(u);
    let (names, suf) = slot_entities(u.domain);
    let ms = |s: Slot| -> Slot { (map.map_or(s.0, |m| m[s.0]), s.1) };
    let mut now_gold: Vec<(Slot, usize)> = h.iter().map(|(s, v)| (*s, v.last().unwrap().0)).collect();
    now_gold.sort();
    let mut qs = build_questions(u);
    let mut needed: HashSet<(Slot, usize)> = now_gold.iter().cloned().collect();
    for q in &qs {
        needed.insert((q.slot, q.gold));
        if let Some((rs, _)) = &q.reference { if let Some(l) = h.get(rs).and_then(|v| v.last()) { needed.insert((*rs, l.0)); } }
    }
    for q in qs.iter_mut() {
        q.slot = ms(q.slot);
        if let Some((rs, party)) = q.reference.as_mut() {
            *rs = ms(*rs);
            if let Party::Person(n) = party { let i = names.iter().position(|x| x == n).unwrap(); *n = used[i].clone(); }
        }
    }
    let now_gold = now_gold.into_iter().map(|(s, g)| (ms(s), g)).collect();
    let needed = needed.into_iter().map(|(s, e)| (ms(s), e)).collect();
    Prep { domain: u.domain, seed: u.seed, n_events: u.n_events, lines, qs, now_gold, needed, n_slots: names.len() * suf.len() }
}

fn prep_plain(u: &Unit) -> Prep { prep(u, unit_lines(u), &orig_names(u.domain), None) }

/// Entity index -> id of its lower-cased name among `vocab`; a name that never occurs gets a fresh id that no write can use.
fn word_map(vocab: &[String], used: &[String]) -> Vec<usize> {
    used.iter().enumerate().map(|(i, n)| vocab.iter().position(|w| *w == n.to_lowercase()).unwrap_or(vocab.len() + i)).collect()
}

fn budget(m: f64, p: &Prep) -> usize { if m.is_infinite() { usize::MAX } else { (m * p.n_slots as f64).round() as usize } }

/// The seven RL-DROP features for every entry, at decision time `cur`.
fn features(ent: &[Entry], cur: usize) -> Vec<W7> {
    let mut slots: Vec<Slot> = ent.iter().map(|e| e.slot).collect();
    slots.sort_unstable();
    slots.dedup();
    let sid = |s: Slot| slots.binary_search(&s).unwrap();
    let mut chain: Vec<Vec<usize>> = vec![Vec::new(); slots.len()];
    for (i, e) in ent.iter().enumerate() { chain[sid(e.slot)].push(i); }
    let maxlen = chain.iter().map(|c| c.len()).max().unwrap_or(1).max(1) as f64;
    let head_ev = |c: &Vec<usize>| ent[*c.last().unwrap()].ev;
    let mut cnt = vec![0usize; ent.len()];
    for s in 0..chain.len() { for s2 in 0..chain.len() {
        if s2 == s { continue; }
        let t = head_ev(&chain[s2]);
        if let Some(&i) = chain[s].iter().rev().find(|&&i| ent[i].ev < t) { cnt[i] += 1; }
    } }
    let denom = chain.len().saturating_sub(1) as f64;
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
        ];
    } }
    f
}

fn is_head(ent: &[Entry]) -> Vec<bool> {
    let mut last: HashMap<Slot, usize> = HashMap::new();
    for (i, e) in ent.iter().enumerate() { last.insert(e.slot, i); }
    ent.iter().enumerate().map(|(i, e)| last[&e.slot] == i).collect()
}

fn oldest(ent: &[Entry], ok: &dyn Fn(usize) -> bool) -> Option<usize> {
    (0..ent.len()).filter(|&i| ok(i)).min_by_key(|&i| (ent[i].ev, ent[i].slot))
}

fn pick(ent: &[Entry], cur: usize, arm: &Arm, p: &Prep) -> usize {
    match arm {
        Arm::Fifo => oldest(ent, &|_| true).unwrap(),
        Arm::Sym => { let h = is_head(ent); oldest(ent, &|i| !h[i]).or_else(|| oldest(ent, &|_| true)).unwrap() }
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
        for (s, c) in ws { ent.push(Entry { slot: *s, ev: *ev, conf: *c }); }
        while ent.len() > b { let i = pick(&ent, *ev, arm, p); ent.remove(i); }
    }
    ent
}

fn to_chains(ent: &[Entry]) -> Chains {
    let mut c: Chains = HashMap::new();
    for e in ent { c.entry(e.slot).or_default().push(e.ev); }
    c
}

struct Score { now_exact: usize, now_n: usize, past_exact: usize, past_n: usize }
impl Score {
    fn combined(&self) -> f64 {
        let now = self.now_exact as f64 / self.now_n.max(1) as f64;
        if self.past_n == 0 { return now; }
        0.5 * (now + self.past_exact as f64 / self.past_n as f64)
    }
}

fn score(p: &Prep, ent: &[Entry]) -> Score {
    let c = to_chains(ent);
    let now_exact = p.now_gold.iter().filter(|(s, g)| c.get(s).and_then(|v| v.last()) == Some(g)).count();
    let past_exact = p.qs.iter().filter(|q| answer(&c, &p.lines, q) == Some(q.gold)).count();
    Score { now_exact, now_n: p.now_gold.len(), past_exact, past_n: p.qs.len() }
}

// ---------------------------------------------------------------- CEM

fn gauss(rng: &mut SimpleRng) -> f64 {
    let u1 = (rng.next_f32() as f64).max(1e-12);
    let u2 = rng.next_f32() as f64;
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

const TRAIN_MS: [f64; 3] = [1.5, 2.0, 3.0];

fn reward(ps: &[Prep], ws: &[Writes], w: &W7) -> f64 {
    let arm = Arm::Rl(*w);
    let mut tot = 0.0;
    for (p, wr) in ps.iter().zip(ws) { for &m in &TRAIN_MS { tot += score(p, &simulate(p, wr, budget(m, p), &arm)).combined(); } }
    tot / (ps.len() * TRAIN_MS.len()) as f64
}

fn bail_if_playing() { if carried::user_playing() { eprintln!("dota2 is running: stopping (rerun to redo)"); std::process::exit(3); } }

fn cem(ps: &[Prep], ws: &[Writes], label: &str, seed: u64, gens: usize, pop: usize, elite: usize, log: &mut std::fs::File) -> W7 {
    let mut rng = SimpleRng::new(0x0E11 ^ seed.wrapping_mul(0x9E3779B97F4A7C15) ^ label.bytes().fold(7u64, |a, b| a.wrapping_mul(131).wrapping_add(b as u64)));
    let (mut mean, mut sd) = ([0.0f64; NF], [1.0f64; NF]);
    for g in 1..=gens {
        bail_if_playing();
        let t0 = std::time::Instant::now();
        let samples: Vec<W7> = (0..pop).map(|_| { let mut s = [0.0; NF]; for j in 0..NF { s[j] = mean[j] + sd[j] * gauss(&mut rng); } s }).collect();
        let rw: Vec<f64> = samples.par_iter().map(|s| reward(ps, ws, s)).collect();
        let mut order: Vec<usize> = (0..pop).collect();
        order.sort_by(|&a, &b| rw[b].total_cmp(&rw[a]).then(a.cmp(&b)));
        let el: Vec<&W7> = order.iter().take(elite).map(|&i| &samples[i]).collect();
        for j in 0..NF {
            let m = el.iter().map(|s| s[j]).sum::<f64>() / el.len() as f64;
            let v = el.iter().map(|s| (s[j] - m).powi(2)).sum::<f64>() / el.len() as f64;
            mean[j] = m; sd[j] = v.sqrt().max(0.05);
        }
        let (best, avg) = (rw[order[0]], rw.iter().sum::<f64>() / pop as f64);
        let secs = t0.elapsed().as_secs_f64();
        writeln!(log, "{}", serde_json::json!({"write": label, "cem_seed": seed, "gen": g, "best": best, "mean": avg, "secs": secs, "new_mean": mean})).unwrap();
        if g == 1 || g % 5 == 0 || g == gens { eprintln!("CEM {label} seed {seed} gen {g}: best {best:.4} mean {avg:.4} | {secs:.2} s/gen"); }
    }
    mean
}

// ---------------------------------------------------------------- self-check

fn self_check() {
    let mk = |s: Slot, ev: usize| Entry { slot: s, ev, conf: 1.0 };
    let doms = [Domain::People, Domain::Inventory];
    let train = build_split_v(&doms, 20, &[40, 60, 80], 1, Split::Train, 1);
    let test = build_split(&doms, 10, &[40, 60, 80], 0, Split::Test);

    // ---- memory mechanics (JOIN-1's checks on the generalised slot)
    let p0 = prep_plain(&train[0]);
    let ent = vec![mk((0, 0), 0), mk((1, 0), 1), mk((2, 0), 2), mk((0, 0), 3), mk((2, 0), 5)];
    assert_eq!(pick(&ent, 5, &Arm::Fifo, &p0), 0);
    assert_eq!(pick(&ent, 5, &Arm::Sym, &p0), 0);
    let mut r = SimpleRng::new(7);
    for _ in 0..200 {
        let n = 2 + r.below(12);
        let mut e: Vec<Entry> = (0..n).map(|i| mk((r.below(50), r.below(2)), i * 2 + r.below(2))).collect();
        e.sort_by_key(|x| x.ev);
        let h = is_head(&e);
        let i = pick(&e, 30, &Arm::Sym, &p0);
        if h.iter().any(|&x| !x) { assert!(!h[i], "SYM dropped a head with a non-head present"); }
    }
    let mut w = [0.0; NF]; w[0] = 1.0;
    assert!(!is_head(&ent)[pick(&ent, 5, &Arm::Rl(w), &p0)]);
    // slot ids above 32 work (feature extraction, drop)
    let big = vec![mk((100, 0), 0), mk((57, 1), 1), mk((100, 0), 2)];
    let f = features(&big, 3);
    assert_eq!(f.len(), 3);
    assert_eq!(f[2][0], 1.0);
    let writes: Writes = vec![(0, vec![((0, 0), 1.0), ((1, 0), 1.0)]), (1, vec![((0, 0), 1.0)]), (2, vec![((0, 0), 0.5)])];
    for arm in [Arm::Fifo, Arm::Sym, Arm::OracleDrop, Arm::Rl([0.3; NF])] { assert_eq!(simulate(&p0, &writes, usize::MAX, &arm).len(), 4); }
    assert_eq!(simulate(&p0, &writes, 2, &Arm::Fifo).len(), 2);
    // duplicate (slot, event) writes dedupe, keeping the larger confidence
    let dd = writes_from([(3, (5, 0), 0.4), (3, (5, 0), 0.9), (3, (6, 0), 0.1)].into_iter());
    assert_eq!(dd, vec![(3, vec![((5, 0), 0.9), ((6, 0), 0.1)])]);

    // ---- word-run candidates on a hand-written line
    let line = "Mira left the café, Ana's key.";
    let got: Vec<(usize, &str)> = runs(line).into_iter().map(|(s, l)| (s, &line[s..s + l])).collect();
    assert_eq!(got, vec![(0, "Mira"), (5, "left"), (10, "the"), (14, "caf"), (21, "Ana"), (25, "s"), (27, "key")]);
    println!("runs on {line:?}: {got:?}");
    // labels: first mention of an entity with a logged change is positive, a repeat is not
    let used = orig_names(Domain::People);
    let lines = vec!["Mira left, Mira and Ana.".to_string(), "Ana is at home, Ana^ Mira.".to_string()];
    let ch = vec![(0usize, "Mira@".to_string()), (1usize, "Ana^".to_string())];
    let sp = spans(Domain::People, &ch, &lines, &used, true);
    let pos: Vec<(usize, usize, usize, bool, bool)> = sp.v.iter().filter(|c| c.y.iter().any(|&b| b)).map(|c| (c.event, c.s, c.id, c.y[0], c.y[1])).collect();
    assert_eq!(pos.len(), 2, "{pos:?}");
    assert_eq!((pos[0].0, pos[0].1, pos[0].3, pos[0].4), (0, 0, true, false), "first Mira, attr 0 only");
    assert_eq!((pos[1].0, pos[1].3, pos[1].4), (1, false, true), "first Ana in line 1, attr 1");
    assert_eq!(sp.v.iter().filter(|c| c.event == 0).count(), 5);
    assert_eq!(sp.vocab[sp.v[0].id], "mira");
    assert_eq!(sp.v[0].id, sp.v[2].id, "repeats share a word id");
    println!("label rule OK ({} candidates in the 2 test lines)", sp.v.len());

    // ---- renaming
    let tr5: Vec<&Unit> = [Domain::People, Domain::Inventory].iter().flat_map(|&d| test.iter().filter(move |u| u.domain == d).take(5)).collect();
    assert_new_names_absent(&train, "Train");
    assert_new_names_absent(&test, "original Test");
    for u in &tr5 {
        let (orig, ren) = (unit_lines(u), renamed_lines(u));
        let from = orig_names(u.domain);
        let to = new_names(u.domain);
        let mut n_rep = 0;
        for (o, r) in orig.iter().zip(&ren) {
            assert_eq!(o.split_whitespace().count(), r.split_whitespace().count(), "word count changed: {o} | {r}");
            for n in &from { assert!(find_word(r, n).is_none(), "{n} remains in {r}"); }
            // segment-wise: everything but the names is identical
            let (ro, rr) = (runs(o), runs(r));
            assert_eq!(ro.len(), rr.len());
            let mut o_nonrun = o.clone(); let mut r_nonrun = r.clone();
            for (&(s, l), &(s2, l2)) in ro.iter().zip(&rr).rev() {
                let (wo, wr) = (&o[s..s + l], &r[s2..s2 + l2]);
                match from.iter().position(|n| n == wo) { Some(i) => { assert_eq!(wr, to[i]); n_rep += 1; } None => assert_eq!(wo, wr) }
                o_nonrun.replace_range(s..s + l, "\u{1}"); r_nonrun.replace_range(s2..s2 + l2, "\u{1}");
            }
            assert_eq!(o_nonrun, r_nonrun, "non-word text changed");
        }
        assert!(n_rep > 0);
    }
    println!("renaming OK on {} Test units (names replaced, nothing else changed, new names absent from Train and original Test)", tr5.len());

    // ---- ORACLE-WRITE on renamed Test, DISCOVERED chains from perfect labels, GIVEN-LIST from perfect labels
    for u in &tr5 {
        let (ren, used) = (renamed_lines(u), new_names(u.domain).iter().map(|s| s.to_string()).collect::<Vec<_>>());
        let p = prep(u, ren.clone(), &used, None);
        let s = score(&p, &simulate(&p, &log_writes(u), usize::MAX, &Arm::Fifo));
        assert!(s.now_n > 0);
        assert_eq!((s.now_exact, s.past_exact), (s.now_n, s.past_n), "oracle on renamed");
        let sg = spans(u.domain, &u.ep.changes, &ren, &used, false);
        let dg = label_ud(u.domain, &sg);
        let s2 = score(&p, &simulate(&p, &label_writes(&dg), usize::MAX, &Arm::Fifo));
        assert_eq!((s2.now_exact, s2.past_exact), (s2.now_n, s2.past_n), "given-list labels");
        let sd = spans(u.domain, &u.ep.changes, &ren, &used, true);
        let pd = prep(u, ren.clone(), &used, Some(&word_map(&sd.vocab, &used)));
        let dd = label_ud(u.domain, &sd);
        let s3 = score(&pd, &simulate(&pd, &label_writes(&dd), usize::MAX, &Arm::Fifo));
        assert_eq!((s3.now_exact, s3.past_exact), (s3.now_n, s3.past_n), "discovered labels");
        // the original-name given-list also reproduces
        let po = prep_plain(u);
        let so = spans(u.domain, &u.ep.changes, &unit_lines(u), &orig_names(u.domain), false);
        let s4 = score(&po, &simulate(&po, &label_writes(&label_ud(u.domain, &so)), usize::MAX, &Arm::Fifo));
        assert_eq!((s4.now_exact, s4.past_exact), (s4.now_n, s4.past_n));
        println!("unit {} {}: ORACLE {}/{} {}/{} | DISCOVERED labels {}/{} {}/{} | candidates given {} discovered {} (positives {})",
            u.index, u.domain.label(), s.now_exact, s.now_n, s.past_exact, s.past_n, s3.now_exact, s3.now_n, s3.past_exact, s3.past_n,
            sg.v.len(), sd.v.len(), dd.y.iter().filter(|y| y.iter().any(|&b| b)).count());
        let _ = score(&p, &simulate(&p, &log_writes(u), budget(1.5, &p), &Arm::OracleDrop));
    }
    println!("self-check OK");
}

// ---------------------------------------------------------------- feature standardisation

fn stats(train: &[UnitData], din: usize) -> (Vec<f64>, Vec<f64>, f64) {
    let n: f64 = train.iter().map(|d| d.cands.len() as f64).sum();
    let (mut mu, mut sd) = (vec![0.0f64; din], vec![0.0f64; din]);
    for d in train { for r in d.x.chunks_exact(din) { for j in 0..din { mu[j] += r[j] as f64; sd[j] += (r[j] as f64).powi(2); } } }
    for j in 0..din { mu[j] /= n; sd[j] = (sd[j] / n - mu[j] * mu[j]).max(0.0).sqrt(); }
    let floor = 1e-3 * sd.iter().cloned().fold(0.0, f64::max);
    (mu, sd, floor)
}

fn zscore(ds: &mut [UnitData], st: &(Vec<f64>, Vec<f64>, f64), din: usize) {
    let (mu, sd, floor) = st;
    for d in ds.iter_mut() { for r in d.x.chunks_exact_mut(din) { for j in 0..din { r[j] = ((r[j] as f64 - mu[j]) / sd[j].max(*floor)) as f32; } } }
}

// ---------------------------------------------------------------- ENT-1b: vocabulary

const VOCAB_SEED: u64 = 20261119;

fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2];
    let mut h: [u32; 8] = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];
    let mut msg = data.to_vec();
    msg.push(0x80);
    while msg.len() % 64 != 56 { msg.push(0); }
    msg.extend_from_slice(&((data.len() as u64) * 8).to_be_bytes());
    for blk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 { w[i] = u32::from_be_bytes([blk[4 * i], blk[4 * i + 1], blk[4 * i + 2], blk[4 * i + 3]]); }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let mut v = h;
        for i in 0..64 {
            let s1 = v[4].rotate_right(6) ^ v[4].rotate_right(11) ^ v[4].rotate_right(25);
            let ch = (v[4] & v[5]) ^ (!v[4] & v[6]);
            let t1 = v[7].wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = v[0].rotate_right(2) ^ v[0].rotate_right(13) ^ v[0].rotate_right(22);
            let maj = (v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]);
            let t2 = s0.wrapping_add(maj);
            v = [t1.wrapping_add(t2), v[0], v[1], v[2], v[3].wrapping_add(t1), v[4], v[5], v[6]];
        }
        for i in 0..8 { h[i] = h[i].wrapping_add(v[i]); }
    }
    h.iter().map(|x| format!("{x:08x}")).collect()
}

fn add_words(s: &mut BTreeSet<String>, t: &str) { for (a, l) in runs(t) { s.insert(t[a..a + l].to_lowercase()); } }

/// Every lower-cased whole word (maximal ASCII-alphanumeric run) of the original streams: every line,
/// state and question of every Train / Test unit of every domain at variety levels 0 and 1 (three
/// seeds, 200 units per domain), the domain headers, the entity lists and ENT-1's Test names.
fn stream_words() -> BTreeSet<String> {
    let mut s = BTreeSet::new();
    for d in DOMAINS { for n in slot_entities(d).0 { add_words(&mut s, n); } add_words(&mut s, d.header()); }
    for n in NEW_PEOPLE.iter().chain(NEW_ITEMS.iter()) { add_words(&mut s, n); }
    for split in [Split::Train, Split::Test] { for level in 0..=1usize { for seed in 0..3u64 {
        for u in build_split_v(&DOMAINS, 200, &[40, 60, 80], seed, split, level) {
            for l in u.ep.chunks.iter().flatten() { add_words(&mut s, l); }
            add_words(&mut s, &u.ep.state);
            for q in &u.ep.questions { add_words(&mut s, &q.text); for c in &q.candidates { add_words(&mut s, c); } }
        }
    } } }
    s
}

fn word_ok(w: &str) -> bool { (3..=12).contains(&w.len()) && w.bytes().all(|b| b.is_ascii_lowercase()) }

/// Read the vocabulary, verify its hash (unless `smoke`), assert the format and that no stream or Test word is in it.
fn load_vocab(path: &str, hash_file: &str, smoke: bool) -> Vec<String> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("vocab {path}: {e}"));
    let got = sha256_hex(&bytes);
    if smoke { eprintln!("--smoke: vocabulary hash not checked ({got})"); } else {
        let want = std::fs::read_to_string(hash_file).unwrap_or_else(|e| panic!("hash file {hash_file}: {e}"));
        let want = want.split_whitespace().next().expect("empty hash file").to_lowercase();
        assert_eq!(got, want, "vocabulary SHA-256 does not match {hash_file}");
        eprintln!("vocabulary hash OK: {got}");
    }
    let text = String::from_utf8(bytes).expect("vocab utf-8");
    let v: Vec<String> = text.lines().map(|l| l.trim().to_string()).filter(|l| !l.is_empty()).collect();
    assert!(v.len() >= 48, "vocabulary has {} words (need at least 48)", v.len());
    assert!(v.windows(2).all(|w| w[0] < w[1]), "vocabulary must be sorted and duplicate-free");
    for w in &v { assert!(word_ok(w), "bad vocabulary word {w:?}"); }
    let test_names: HashSet<String> = NEW_PEOPLE.iter().chain(NEW_ITEMS.iter()).map(|s| s.to_lowercase()).collect();
    for w in &v { assert!(!test_names.contains(w), "Test name {w} is in the vocabulary"); }
    let sw = stream_words();
    for w in &v { assert!(!sw.contains(w), "vocabulary word {w} occurs in an original stream"); }
    eprintln!("vocabulary: {} words, no Test name and no stream word among them", v.len());
    v
}

/// `n` distinct elements of `pool`, a seeded partial Fisher-Yates draw.
fn draw_distinct(pool: &[String], n: usize, seed: u64) -> Vec<String> {
    assert!(pool.len() >= n);
    let mut idx: Vec<usize> = (0..pool.len()).collect();
    let mut r = SimpleRng::new(seed);
    for i in 0..n { let j = i + r.below(idx.len() - i); idx.swap(i, j); }
    idx[..n].iter().map(|&i| pool[i].clone()).collect()
}

/// A full seeded shuffle (Fisher-Yates).
fn seeded_shuffle(v: &[String], seed: u64) -> Vec<String> {
    let mut o = v.to_vec();
    let mut r = SimpleRng::new(seed);
    for i in (1..o.len()).rev() { let j = r.below(i + 1); o.swap(i, j); }
    o
}

/// A Train INVENTORY unit with its twelve item nouns replaced, whole word, by twelve distinct words of `pool`
/// (seed 20261119 + unit index). Returns (lines, the names as they now appear, entity index = original index).
fn renamed_train(u: &Unit, pool: &[String]) -> (Vec<String>, Vec<String>) {
    assert!(u.domain == Domain::Inventory);
    let from = orig_names(u.domain);
    let used = draw_distinct(pool, from.len(), VOCAB_SEED + u.index as u64);
    let to: Vec<&str> = used.iter().map(|s| s.as_str()).collect();
    let lines: Vec<String> = unit_lines(u).iter().map(|l| rename_line(l, &from, &to)).collect();
    for l in &lines { for n in &from { assert!(find_word(l, n).is_none(), "{n} remains in renamed Train line {l}"); } }
    (lines, used)
}

fn clone_ud(d: &UnitData) -> UnitData {
    UnitData { domain: d.domain, cands: d.cands.iter().map(|c| Cand { event: c.event, entity: c.entity, first: c.first, heldout_tpl: c.heldout_tpl }).collect(), x: d.x.clone(), y: d.y.clone(), n_attr: d.n_attr }
}

fn cand_stats_of(ds: &[UnitData], doms: &[Domain]) -> serde_json::Value {
    let mut o = serde_json::Map::new();
    for &dom in doms {
        let sel: Vec<&UnitData> = ds.iter().filter(|d| d.domain == dom).collect();
        let nc: usize = sel.iter().map(|d| d.cands.len()).sum();
        let pos_c: usize = sel.iter().map(|d| d.y.iter().filter(|y| y.iter().any(|&b| b)).count()).sum();
        let pos_ca: usize = sel.iter().map(|d| d.y.iter().map(|y| y.iter().filter(|&&b| b).count()).sum::<usize>()).sum();
        let ntot_ca: usize = sel.iter().map(|d| d.cands.len() * d.n_attr).sum();
        let per = nc as f64 / sel.len().max(1) as f64;
        o.insert(dom.label().to_string(), serde_json::json!({"units": sel.len(), "candidates_per_unit": per, "positive_candidates": pos_c, "candidates": nc,
            "positive_share": pos_c as f64 / nc.max(1) as f64, "positive_cand_attr_share": pos_ca as f64 / ntot_ca.max(1) as f64}));
    }
    serde_json::Value::Object(o)
}

fn self_check_b() {
    // SHA-256 test vectors
    assert_eq!(sha256_hex(b""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    assert_eq!(sha256_hex(b"abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    let pool: Vec<String> = (0..100).map(|i| format!("w{}", (b'a' + (i % 26) as u8) as char) + &"x".repeat(i / 26)).collect();
    let a = draw_distinct(&pool, 12, 5);
    assert_eq!(a, draw_distinct(&pool, 12, 5));
    assert_eq!(a.iter().collect::<HashSet<_>>().len(), 12);
    let sh = seeded_shuffle(&pool, 9);
    assert_eq!(sh.iter().collect::<HashSet<_>>().len(), pool.len());
    // renamed Train unit: structure preserved, entity i's new name is used[i]
    let train = build_split_v(&[Domain::Inventory], 6, &[40, 60, 80], 1, Split::Train, 1);
    for u in &train {
        let (lines, used) = renamed_train(u, &pool);
        let orig = unit_lines(u);
        assert_eq!(lines.len(), orig.len());
        for (o, r) in orig.iter().zip(&lines) { assert_eq!(o.split_whitespace().count(), r.split_whitespace().count()); }
        let sp = spans(u.domain, &u.ep.changes, &lines, &used, true);
        let po = spans(u.domain, &u.ep.changes, &orig, &orig_names(u.domain), true);
        let npos = |s: &Spans| s.v.iter().filter(|c| c.y.iter().any(|&b| b)).count();
        assert_eq!(npos(&sp), npos(&po), "renaming must not change the positive candidates");
        assert!(npos(&sp) > 0);
        let p = prep(u, lines.clone(), &used, Some(&word_map(&sp.vocab, &used)));
        let s = score(&p, &simulate(&p, &label_writes(&label_ud(u.domain, &sp)), usize::MAX, &Arm::Fifo));
        assert_eq!((s.now_exact, s.past_exact), (s.now_n, s.past_n), "label writes on renamed Train");
    }
    // ---- VAR-2: level-2 Train units with synthetic wordings
    let w = Wordings {
        mv: (0..25).map(|k| format!("{{A}} delivered the {{I}} from {{F}} into {{T}} during round {k}.")).collect(),
        discard: (0..25).map(|k| format!("{{A}} sent the {{I}} to the landfill during round {k}.")).collect(),
    };
    w.validate().unwrap();
    assert!(!w.mv.iter().chain(&w.discard).any(|t| wording_words_has_name(t)));
    assert!(wording_words_has_name("Dear diary, {A} moved the {I}."));
    let tr1 = build_split_v(&[Domain::People, Domain::Inventory], 6, &[40, 60, 80], 1, Split::Train, 1);
    let tr2 = build_split_w(&[Domain::People, Domain::Inventory], 6, &[40, 60, 80], 1, Split::Train, 2, Some(&w));
    assert_level2_is_level1_worlds(&tr1, &tr2);
    assert_no_heldout_cues(&tr2);
    assert_new_names_absent(&tr2, "Train level 2");
    let mut n_gen = 0;
    for u in tr2.iter().filter(|u| u.domain == Domain::Inventory) {
        let (lines, used) = renamed_train(u, &pool);
        n_gen += lines.iter().filter(|l| l.contains("during round")).count();
        let sp = spans(u.domain, &u.ep.changes, &lines, &used, true);
        let p = prep(u, lines.clone(), &used, Some(&word_map(&sp.vocab, &used)));
        let s = score(&p, &simulate(&p, &label_writes(&label_ud(u.domain, &sp)), usize::MAX, &Arm::Fifo));
        assert_eq!((s.now_exact, s.past_exact), (s.now_n, s.past_n), "label writes on level-2 renamed Train");
    }
    assert!(n_gen > 50, "generated wordings are drawn ({n_gen})");
    println!("self-check VAR-2 OK (level-2 worlds = level-1 worlds, PEOPLE identical, no held-out cue, labels replay on renamed level-2 Train: {n_gen} generated lines)");
    println!("self-check ENT-1b OK (sha256, draws, renamed Train units)");
}

// ---------------------------------------------------------------- VAR-2: wordings

/// Read the generated wordings (`{"move": [...], "discard": [...]}`), verify the file's SHA-256 against
/// `hash_file` (unless `smoke`), check each list is sorted and duplicate-free and re-run the build's
/// deterministic vetoes ([`Wordings::validate`]). Returns the wordings and the file's hash.
fn load_wordings(path: &str, hash_file: &str, smoke: bool) -> (Wordings, String) {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("wordings {path}: {e}"));
    let got = sha256_hex(&bytes);
    if smoke { eprintln!("--smoke: wordings hash not checked ({got})"); } else {
        let want = std::fs::read_to_string(hash_file).unwrap_or_else(|e| panic!("hash file {hash_file}: {e}"));
        let want = want.split_whitespace().next().expect("empty hash file").to_lowercase();
        assert_eq!(got, want, "wordings SHA-256 does not match {hash_file}");
        eprintln!("wordings hash OK: {got}");
    }
    let j: serde_json::Value = serde_json::from_slice(&bytes).expect("wordings json");
    let list = |k: &str| -> Vec<String> { j[k].as_array().unwrap_or_else(|| panic!("wordings: no {k} list")).iter().map(|x| x.as_str().expect("wording string").to_string()).collect() };
    let w = Wordings { mv: list("move"), discard: list("discard") };
    for (k, l) in [("move", &w.mv), ("discard", &w.discard)] {
        assert!(l.windows(2).all(|p| p[0] < p[1]), "wordings {k} must be sorted and duplicate-free");
        if l.len() < 60 { eprintln!("WARNING: only {} {k} wordings (< 60; the build records this)", l.len()); }
        assert!(!l.is_empty(), "wordings {k}: empty");
    }
    w.validate().unwrap_or_else(|e| panic!("wordings fail the build's vetoes: {e}"));
    let bad: Vec<&str> = w.mv.iter().chain(&w.discard).map(|s| s.as_str()).filter(|t| wording_words_has_name(t)).collect();
    assert!(bad.is_empty(), "wordings mention a Test or original name: {bad:?}");
    eprintln!("wordings: {} move + {} discard, sorted, vetoes re-checked, no Test or original name in them", w.mv.len(), w.discard.len());
    (w, got)
}

/// True if a wording contains an original or Test name as a whole word (case-insensitive).
fn wording_words_has_name(t: &str) -> bool {
    let low = t.to_lowercase();
    let mut names: Vec<String> = NEW_PEOPLE.iter().chain(NEW_ITEMS.iter()).map(|s| s.to_lowercase()).collect();
    for d in [Domain::People, Domain::Inventory] { names.extend(orig_names(d).iter().map(|s| s.to_lowercase())); }
    names.extend(["ana", "ben", "chen", "dora"].iter().map(|s| s.to_string()));
    names.iter().any(|n| find_word(&low, n).is_some())
}

/// Level 2 changes only wordings: same worlds, same questions, PEOPLE byte-identical to level 1.
fn assert_level2_is_level1_worlds(a: &[Unit], b: &[Unit]) {
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b) {
        assert_eq!((x.domain, x.index, x.n_events, x.seed), (y.domain, y.index, y.n_events, y.seed));
        assert_eq!((&x.ep.changes, &x.ep.change_values, &x.ep.state, &x.ep.chunks[0]), (&y.ep.changes, &y.ep.change_values, &y.ep.state, &y.ep.chunks[0]));
        assert_eq!(format!("{:?}", x.ep.questions), format!("{:?}", y.ep.questions));
        if x.domain == Domain::People { assert_eq!(x.ep.chunks, y.ep.chunks, "PEOPLE at level 2 must render as level 1"); }
    }
}

/// No Train line is in a held-out form.
fn assert_no_heldout_cues(units: &[Unit]) {
    for u in units { for l in u.ep.chunks.iter().flatten() { assert!(!is_heldout_form(l), "held-out form in a Train line: {l}"); } }
}

// ---------------------------------------------------------------- main

/// One test-time write arm: which chains, on which text, with which learned drop policy.
struct WA<'a> { arm: String, names: &'static str, seed: Option<u64>, cem_key: String, preps: &'a [Prep], writes: &'a [Writes] }

/// A renamed Train INVENTORY unit's text and raw (un-z-scored) DISCOVERED features.
struct RenTrain { lines: Vec<String>, used: Vec<String>, vocab: Vec<String>, ud: UnitData }

/// One DISCOVERED arm's per-unit Train preps and write sets (3 write seeds), and Test writes.
struct DiscArm { name: &'static str, cem_prefix: &'static str, train_p: Vec<Prep>, train_w: Vec<Vec<Writes>>, test_w: Vec<Vec<Writes>> }

fn main() {
    let v: Vec<String> = std::env::args().skip(1).collect();
    let val = |k: &str| v.iter().position(|a| a == k).and_then(|i| v.get(i + 1).cloned());
    if v.iter().any(|a| a == "--self-check") { self_check(); self_check_b(); return; }
    if let Some(f) = val("--dump-stream-words") {
        let w = stream_words();
        std::fs::write(&f, w.iter().map(|x| format!("{x}\n")).collect::<String>()).unwrap();
        eprintln!("{} words -> {f}", w.len());
        return;
    }
    let num = |k: &str, d: usize| val(k).map_or(d, |x| x.parse().unwrap());
    let out = PathBuf::from(val("--out").expect("--out"));
    std::fs::create_dir_all(&out).unwrap();
    let smoke = v.iter().any(|a| a == "--smoke");
    let vocab = load_vocab(&val("--vocab").expect("--vocab FILE"), &val("--vocab-hash").unwrap_or("benchmarks/ent1b/vocab/vocab.sha256".into()), smoke);
    let wordings_path = val("--wordings").expect("--wordings FILE");
    let (wordings, wordings_sha) = load_wordings(&wordings_path, &val("--wordings-hash").unwrap_or("benchmarks/var2/wordings.sha256".into()), smoke);
    let (n_train, n_test, epochs) = (num("--train-episodes", 100), num("--test-episodes", 60), num("--epochs", 30));
    let (gens, pop, elite) = (num("--gens", 40), num("--pop", 64), num("--elite", 12));
    let variety = 1usize; // the baseline arms: ENT-1b exactly (Train variety level 1)
    let t_all = std::time::Instant::now();
    bail_if_playing();

    let name = "HuggingFaceTB/SmolLM2-360M";
    let snap = hf_cache_snapshot(name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let lm = FrozenLm { model: load_hf_llama_family_bf16(&snap, 4096, None).unwrap(), tok, name: name.into() };
    let dim = lm.model.config.model_dim.get();
    let din = 2 * dim + 1;

    let doms = [Domain::People, Domain::Inventory];
    let train_u = build_split_v(&doms, n_train, &[40, 60, 80], 1, Split::Train, variety);
    // VAR-2: the same worlds at level 2 (INVENTORY move / discard from the 12 level-1 wordings plus the generated ones)
    let train_u2 = build_split_w(&doms, n_train, &[40, 60, 80], 1, Split::Train, 2, Some(&wordings));
    assert_level2_is_level1_worlds(&train_u, &train_u2);
    assert_new_names_absent(&train_u2, "Train level 2");
    assert_no_heldout_cues(&train_u2);
    let test_u = build_split(&doms, n_test, &[40, 60, 80], 0, Split::Test);
    assert_new_names_absent(&train_u, "Train");
    assert_new_names_absent(&test_u, "original Test");
    let used_orig: Vec<Vec<String>> = test_u.iter().map(|u| orig_names(u.domain)).collect();
    let used_new: Vec<Vec<String>> = test_u.iter().map(|u| new_names(u.domain).iter().map(|s| s.to_string()).collect()).collect();

    // ---- features. Hidden states are computed once per text and shared.
    let (mut t_hid, mut t_given, mut t_disc) = (0.0f64, 0.0f64, 0.0f64);
    let t0 = std::time::Instant::now();
    let timed = |acc: &mut f64, f: &mut dyn FnMut()| { let t = std::time::Instant::now(); f(); *acc += t.elapsed().as_secs_f64(); };
    let (mut train_g, mut train_d, mut train_vocab) = (Vec::new(), Vec::new(), Vec::new());
    let mut train_lines: Vec<Vec<String>> = Vec::new();
    let mut renv2: Vec<Option<RenTrain>> = Vec::new();
    let mut renw: Vec<Option<RenTrain>> = Vec::new();
    let (mut t_ren_hid, mut n_ren) = (0.0f64, 0usize);
    for (i, u) in train_u.iter().enumerate() {
        bail_if_playing();
        if i % 10 == 0 { eprintln!("train features: unit {i}/{} ({:.0}s)", train_u.len(), t0.elapsed().as_secs_f32()); }
        let (lines, used) = (unit_lines(u), orig_names(u.domain));
        let mut hd = None;
        timed(&mut t_hid, &mut || hd = Some(hidden(&lm, &lines)));
        let (toks, hid) = hd.unwrap();
        timed(&mut t_given, &mut || { let sp = spans(u.domain, &u.ep.changes, &lines, &used, false); train_g.push(build_ud(&lm, u.domain, &sp, &lines, &toks, &hid, dim)); });
        timed(&mut t_disc, &mut || { let sp = spans(u.domain, &u.ep.changes, &lines, &used, true); train_d.push(build_ud(&lm, u.domain, &sp, &lines, &toks, &hid, dim)); train_vocab.push(sp.vocab); });
        train_lines.push(lines);
        drop((toks, hid));
        // the renamed INVENTORY texts of DISCOVERED-WIDE (level-1 wordings) and DISCOVERED-WIDE-V2 (level-2 wordings, same nouns)
        for (uu, dst) in [(u, &mut renw), (&train_u2[i], &mut renv2)] {
            if u.domain != Domain::Inventory { dst.push(None); continue; }
            let (rl, ru) = renamed_train(uu, &vocab);
            let mut hd = None;
            let tt = std::time::Instant::now();
            timed(&mut t_hid, &mut || hd = Some(hidden(&lm, &rl)));
            t_ren_hid += tt.elapsed().as_secs_f64(); n_ren += 1;
            let (toks, hid) = hd.unwrap();
            let sp = spans(u.domain, &u.ep.changes, &rl, &ru, true);
            let mut ud = None;
            timed(&mut t_disc, &mut || ud = Some(build_ud(&lm, u.domain, &sp, &rl, &toks, &hid, dim)));
            dst.push(Some(RenTrain { lines: rl, used: ru, vocab: sp.vocab, ud: ud.unwrap() }));
        }
    }
    let (mut test_g_ren, mut test_d_ren, mut test_g_orig, mut test_vocab) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut test_lines_ren: Vec<Vec<String>> = Vec::new();
    let mut test_lines_orig: Vec<Vec<String>> = Vec::new();
    for (i, u) in test_u.iter().enumerate() {
        bail_if_playing();
        if i % 10 == 0 { eprintln!("test features: unit {i}/{} ({:.0}s)", test_u.len(), t0.elapsed().as_secs_f32()); }
        let (ren, orig) = (renamed_lines(u), unit_lines(u));
        let mut hd = None;
        timed(&mut t_hid, &mut || hd = Some(hidden(&lm, &ren)));
        let (toks, hid) = hd.unwrap();
        timed(&mut t_given, &mut || { let sp = spans(u.domain, &u.ep.changes, &ren, &used_new[i], false); test_g_ren.push(build_ud(&lm, u.domain, &sp, &ren, &toks, &hid, dim)); });
        timed(&mut t_disc, &mut || { let sp = spans(u.domain, &u.ep.changes, &ren, &used_new[i], true); test_d_ren.push(build_ud(&lm, u.domain, &sp, &ren, &toks, &hid, dim)); test_vocab.push(sp.vocab); });
        drop((toks, hid));
        let mut hd = None;
        timed(&mut t_hid, &mut || hd = Some(hidden(&lm, &orig)));
        let (toks, hid) = hd.unwrap();
        timed(&mut t_given, &mut || { let sp = spans(u.domain, &u.ep.changes, &orig, &used_orig[i], false); test_g_orig.push(build_ud(&lm, u.domain, &sp, &orig, &toks, &hid, dim)); });
        test_lines_ren.push(ren);
        test_lines_orig.push(orig);
    }
    let feat_secs = t0.elapsed().as_secs_f64();
    eprintln!("features done: {feat_secs:.0}s total; renamed-Train hidden {:.2}s/unit over {n_ren} texts", t_ren_hid / n_ren.max(1) as f64);

    // candidate counts (Train)
    let mut cand_stats = serde_json::Map::new();
    cand_stats.insert("GIVEN-LIST".into(), cand_stats_of(&train_g, &doms));
    for (nm, r) in [("DISCOVERED-WIDE", &renw), ("DISCOVERED-WIDE-V2", &renv2)] {
        let ds: Vec<UnitData> = r.iter().flatten().map(|x| clone_ud(&x.ud)).collect();
        cand_stats.insert(nm.into(), cand_stats_of(&ds, &[Domain::Inventory]));
    }

    // ---- GIVEN-LIST: its own Train statistics (also its two Test sets)
    let lr = 1e-3f32;
    let st_g = stats(&train_g, din);
    zscore(&mut train_g, &st_g, din); zscore(&mut test_g_ren, &st_g, din); zscore(&mut test_g_orig, &st_g, din);
    let t_pol = std::time::Instant::now();
    let mg: Vec<Mlp> = (0..3u64).into_par_iter().map(|s| train_policy("SUP", "GIVEN-LIST", din, s, epochs, lr, &train_g, &train_u)).collect();
    let pol_given_secs = t_pol.elapsed().as_secs_f64();
    let wr = |ms: &[Mlp], ds: &[UnitData]| -> Vec<Vec<Writes>> { ms.iter().map(|m| ds.iter().map(|d| sup_writes(d, &m.forward(&d.x).1)).collect()).collect() };
    let train_wg = wr(&mg, &train_g);
    let (test_wg_ren, test_wg_orig) = (wr(&mg, &test_g_ren), wr(&mg, &test_g_orig));
    drop((train_g, test_g_ren, test_g_orig));

    let train_pg: Vec<Prep> = train_u.iter().zip(&train_lines).map(|(u, l)| prep(u, l.clone(), &orig_names(u.domain), None)).collect();
    let test_pg_ren: Vec<Prep> = (0..test_u.len()).map(|i| prep(&test_u[i], test_lines_ren[i].clone(), &used_new[i], None)).collect();
    let test_pg_orig: Vec<Prep> = (0..test_u.len()).map(|i| prep(&test_u[i], test_lines_orig[i].clone(), &used_orig[i], None)).collect();
    let test_pd_ren: Vec<Prep> = (0..test_u.len()).map(|i| prep(&test_u[i], test_lines_ren[i].clone(), &used_new[i], Some(&word_map(&test_vocab[i], &used_new[i])))).collect();
    let train_wo: Vec<Writes> = train_u.iter().map(log_writes).collect();
    let test_wo: Vec<Writes> = test_u.iter().map(log_writes).collect();

    // ---- DISCOVERED arms: each with its own Train statistics, three write-policy seeds
    let mut disc_arms: Vec<DiscArm> = Vec::new();
    let mut disc_stats = Vec::new();
    let mut pol_secs: BTreeMap<String, f64> = BTreeMap::new();
    pol_secs.insert("GIVEN-LIST".into(), pol_given_secs);
    // (arm, CEM label prefix, renamed INVENTORY Train texts, the Train units of the arm). DISCOVERED-WIDE is ENT-1b's arm
    // unchanged (same label, so same write-policy and CEM seeds); PEOPLE Train units are identical in both (level 1).
    let variants: [(&'static str, &'static str, &Vec<Option<RenTrain>>, &[Unit]); 2] =
        [("DISCOVERED-WIDE", "DISCOVERED-WIDE", &renw, &train_u), ("DISCOVERED-WIDE-V2", "DISCOVERED-WIDE-V2", &renv2, &train_u2)];
    for (aname, cem_prefix, ren, tu) in variants {
        let renamed = |i: usize| ren[i].as_ref();
        let mut ds: Vec<UnitData> = (0..train_u.len()).map(|i| clone_ud(renamed(i).map_or(&train_d[i], |r| &r.ud))).collect();
        let st = stats(&ds, din);
        zscore(&mut ds, &st, din);
        let mut tds: Vec<UnitData> = test_d_ren.iter().map(clone_ud).collect();
        zscore(&mut tds, &st, din);
        let t_pol = std::time::Instant::now();
        let md: Vec<Mlp> = (0..3u64).into_par_iter().map(|s| train_policy("SUP", aname, din, s, epochs, lr, &ds, tu)).collect();
        pol_secs.insert(aname.into(), t_pol.elapsed().as_secs_f64());
        eprintln!("policy training {aname}: {:.1}s for 3 seeds", t_pol.elapsed().as_secs_f64());
        let train_w = wr(&md, &ds);
        let test_w = wr(&md, &tds);
        // Train-side numbers only: SUP recall / precision of the write policy on its own Train units
        for s in 0..3usize {
            let (mut tw, mut hit, mut tn) = (0usize, 0usize, 0usize);
            for (i, u) in tu.iter().enumerate() {
                let (used, vo) = renamed(i).map_or((orig_names(u.domain), train_vocab[i].clone()), |r| (r.used.clone(), r.vocab.clone()));
                let map = word_map(&vo, &used);
                let truth: HashSet<(Slot, usize)> = log_writes(u).into_iter().flat_map(|(e, ws)| ws.into_iter().map(move |(sl, _)| (sl, e))).map(|(sl, e)| ((map[sl.0], sl.1), e)).collect();
                tn += truth.len();
                for (e, ws) in &train_w[s][i] { for (sl, _) in ws { tw += 1; if truth.contains(&(*sl, *e)) { hit += 1; } } }
            }
            eprintln!("{aname} Train write seed {s}: recall {:.3} precision {:.3} ({tn} true changes, {tw} writes)", hit as f64 / tn.max(1) as f64, hit as f64 / tw.max(1) as f64);
        }
        // Test write statistics (renamed Test), per write seed and domain
        for s in 0..3usize {
            let mut per: BTreeMap<&'static str, [usize; 10]> = BTreeMap::new(); // tw, non_ent, spur, hit, true_n, units, true_heldout_form, hit_heldout_form, true_train_forms, hit_train_forms
            for (ui, u) in test_u.iter().enumerate() {
                let map = word_map(&test_vocab[ui], &used_new[ui]);
                let ent_ids: HashSet<usize> = map.iter().cloned().collect();
                let truth: HashSet<(Slot, usize)> = log_writes(u).into_iter().flat_map(|(e, ws)| ws.into_iter().map(move |(sl, _)| (sl, e))).map(|(sl, e)| ((map[sl.0], sl.1), e)).collect();
                let mut words: HashSet<usize> = HashSet::new();
                let (mut tw, mut ne, mut hit) = (0, 0, 0);
                let mut written: HashSet<(Slot, usize)> = HashSet::new();
                for (e, ws) in &test_w[s][ui] { for (sl, _) in ws {
                    tw += 1;
                    if !ent_ids.contains(&sl.0) { ne += 1; words.insert(sl.0); }
                    if truth.contains(&(*sl, *e)) { hit += 1; }
                    written.insert((*sl, *e));
                } }
                // recall split by the form of the event line: the held-out index-3 form (never in Train) vs the three Train forms
                let (mut th, mut hh, mut tt, mut ht) = (0, 0, 0, 0);
                for (sl, e) in &truth {
                    let w = written.contains(&(*sl, *e));
                    if is_heldout_form(&test_lines_ren[ui][*e]) { th += 1; hh += w as usize; } else { tt += 1; ht += w as usize; }
                }
                for key in [u.domain.label(), "ALL"] {
                    let a = per.entry(key).or_default();
                    a[0] += tw; a[1] += ne; a[2] += words.len(); a[3] += hit; a[4] += truth.len(); a[5] += 1;
                    a[6] += th; a[7] += hh; a[8] += tt; a[9] += ht;
                }
            }
            for (dom, a) in per {
                let st = serde_json::json!({"arm": aname, "write_seed": s, "domain": dom, "total_writes": a[0], "writes_per_unit": a[0] as f64 / a[5].max(1) as f64,
                    "share_non_entity_writes": a[1] as f64 / a[0].max(1) as f64, "non_entity_writes": a[1], "mean_spurious_slots_per_unit": a[2] as f64 / a[5].max(1) as f64,
                    "recall": a[3] as f64 / a[4].max(1) as f64, "precision": a[3] as f64 / a[0].max(1) as f64, "true_changes": a[4], "units": a[5],
                    "recall_heldout_form": a[7] as f64 / a[6].max(1) as f64, "true_changes_heldout_form": a[6], "recall_train_forms": a[9] as f64 / a[8].max(1) as f64, "true_changes_train_forms": a[8]});
                if dom == "ALL" { eprintln!("{aname} renamed Test, write seed {s}: writes {} units {}", a[0], a[5]); }
                disc_stats.push(st);
            }
        }
        let train_p: Vec<Prep> = tu.iter().enumerate().map(|(i, u)| match renamed(i) {
            Some(r) => prep(u, r.lines.clone(), &r.used, Some(&word_map(&r.vocab, &r.used))),
            None => { let used = orig_names(u.domain); prep(u, train_lines[i].clone(), &used, Some(&word_map(&train_vocab[i], &used))) }
        }).collect();
        disc_arms.push(DiscArm { name: aname, cem_prefix, train_p, train_w, test_w });
    }
    drop((train_d, test_d_ren, renv2, renw));

    // ---- CEM on each (arm, write seed)'s Train chains (retrained per arm)
    let mut cem_log = std::fs::File::create(out.join("cem_log.jsonl")).unwrap();
    let mut learned: HashMap<String, Vec<W7>> = HashMap::new();
    let mut wjson = Vec::new();
    let mut cem_secs: BTreeMap<String, f64> = BTreeMap::new();
    let mut jobs: Vec<(String, String, Option<u64>, &[Prep], &[Writes])> = vec![("ORACLE-WRITE".into(), "ORACLE-WRITE".into(), None, &train_pg, &train_wo)];
    for s in 0..3usize { jobs.push((format!("GIVEN-LIST-S{s}"), "GIVEN-LIST".into(), Some(s as u64), &train_pg, &train_wg[s])); }
    for a in &disc_arms { for s in 0..3usize { jobs.push((format!("{}-S{s}", a.cem_prefix), a.name.into(), Some(s as u64), &a.train_p, &a.train_w[s])); } }
    for (key, arm, seed, ps, ws) in &jobs {
        let mut per = Vec::new();
        let t = std::time::Instant::now();
        for cs in 0..3u64 {
            let w = cem(ps, ws, key, cs, gens, pop, elite, &mut cem_log);
            let r = reward(ps, ws, &w);
            eprintln!("CEM {key} seed {cs}: final {w:?} Train reward {r:.4}");
            wjson.push(serde_json::json!({"arm": arm, "write": key, "write_seed": seed, "cem_seed": cs, "weights": w, "train_reward": r}));
            per.push(w);
        }
        *cem_secs.entry(arm.clone()).or_default() += t.elapsed().as_secs_f64();
        learned.insert(key.clone(), per);
    }
    std::fs::write(out.join("weights.json"), serde_json::to_string_pretty(&wjson).unwrap()).unwrap();
    let cem_per_gen: BTreeMap<String, f64> = cem_secs.iter().map(|(k, s)| (k.clone(), s / ((if k == "ORACLE-WRITE" { 1 } else { 3 }) * 3 * gens).max(1) as f64)).collect();

    // ---- Test rows
    let mut was: Vec<WA> = vec![WA { arm: "ORACLE-WRITE".into(), names: "renamed", seed: None, cem_key: "ORACLE-WRITE".into(), preps: &test_pg_ren, writes: &test_wo }];
    for s in 0..3usize {
        was.push(WA { arm: "GIVEN-LIST".into(), names: "renamed", seed: Some(s as u64), cem_key: format!("GIVEN-LIST-S{s}"), preps: &test_pg_ren, writes: &test_wg_ren[s] });
        was.push(WA { arm: "GIVEN-LIST".into(), names: "original", seed: Some(s as u64), cem_key: format!("GIVEN-LIST-S{s}"), preps: &test_pg_orig, writes: &test_wg_orig[s] });
        for a in &disc_arms {
            was.push(WA { arm: a.name.into(), names: "renamed", seed: Some(s as u64), cem_key: format!("{}-S{s}", a.cem_prefix), preps: &test_pd_ren, writes: &a.test_w[s] });
        }
    }
    let ms: [(f64, &str); 4] = [(1.5, "1.5"), (2.0, "2"), (3.0, "3"), (f64::INFINITY, "inf")];
    let lines_by_unit: Vec<Vec<String>> = (0..test_u.len()).into_par_iter().map(|ui| {
        let u = &test_u[ui];
        let mut rows = Vec::new();
        for wa in &was {
            let (p, w) = (&wa.preps[ui], &wa.writes[ui]);
            let mut emit = |m: &(f64, &str), drop: &str, cs: Option<u64>, arm: &Arm| {
                let ent = simulate(p, w, budget(m.0, p), arm);
                let s = score(p, &ent);
                let mval = if m.0.is_infinite() { serde_json::json!("inf") } else { serde_json::json!(m.0) };
                rows.push(serde_json::json!({"unit": ui, "domain": u.domain.label(), "n_events": p.n_events, "names": wa.names, "arm": wa.arm, "write_seed": wa.seed, "m": mval, "drop": drop,
                    "cem_seed": cs, "now_exact": s.now_exact, "now_n": s.now_n, "past_exact": s.past_exact, "past_n": s.past_n, "combined": s.combined(), "entries_kept": ent.len()}).to_string());
            };
            for m in &ms {
                if m.0.is_infinite() { emit(m, "NONE", None, &Arm::Fifo); continue; }
                emit(m, "FIFO", None, &Arm::Fifo);
                emit(m, "SYM", None, &Arm::Sym);
                if wa.arm == "ORACLE-WRITE" { emit(m, "ORACLE-DROP", None, &Arm::OracleDrop); }
                for cs in 0..3 { emit(m, "RL-DROP", Some(cs as u64), &Arm::Rl(learned[&wa.cem_key][cs])); }
            }
        }
        rows
    }).collect();
    let mut f = std::fs::File::create(out.join("rows.jsonl")).unwrap();
    for l in lines_by_unit.iter().flatten() { writeln!(f, "{l}").unwrap(); }

    let no_past = |ps: &[Prep]| ps.iter().filter(|p| p.qs.is_empty()).count();
    let summary = serde_json::json!({
        "args": v, "smoke": smoke, "wordings_sha256": wordings_sha, "wordings_move": wordings.mv.len(), "wordings_discard": wordings.discard.len(), "wordings_file": wordings_path, "vocab_words": vocab.len(), "vocab_sha256": sha256_hex(std::fs::read(val("--vocab").unwrap()).unwrap().as_slice()),
        "n_train_units": train_u.len(), "n_test_units": test_u.len(), "variety": variety, "gens": gens, "pop": pop, "elite": elite, "epochs": epochs,
        "units_without_past_questions": {"train": no_past(&train_pg), "test": no_past(&test_pg_ren)},
        "train_candidates": cand_stats,
        "discovered_test_write_stats_renamed": disc_stats,
        "timings": {"feature_hidden_secs_per_unit": t_hid / (train_u.len() * 3 + test_u.len()) as f64, "feature_given_build_secs": t_given, "feature_discovered_build_secs": t_disc,
            "feature_total_secs": feat_secs, "policy_secs_3seeds": pol_secs, "cem_secs_per_generation": cem_per_gen, "cem_secs_total": cem_secs, "wall_secs": t_all.elapsed().as_secs_f64()},
    });
    std::fs::write(out.join("summary.json"), serde_json::to_string_pretty(&summary).unwrap()).unwrap();
    eprintln!("done: wall {:.0}s", t_all.elapsed().as_secs_f32());
}
