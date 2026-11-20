//! CO-1 (docs/design/co1-coreference.md): writes to entities named by a pronoun or a description. VAR-3's stream
//! (PEOPLE and INVENTORY, Train level 2 with VAR-3's sealed formats, the 147-word vocabulary, renamed Test) plus
//! REFERENCE LINES (state_track option, p = 0.3): an event line whose entity is the previous event line's is rendered
//! "Then she moved to the library." / "Later it was moved to the shelf." (Train: 6 templates per event type, Test: 2
//! different ones). Arms: GIVEN-LIST (the name list, as ENT-1b), WORD (VAR-3's DISCOVERED-WIDE-V2 writer retrained on this
//! Train), QUERY (RT-1's PP design: one write decision per (entity so far in the unit, line)), ORACLE-WRITE.
//!
//!   MODGRAD_BACKEND=cpu co1 --out DIR --vocab benchmarks/ent1b/vocab/vocab.txt --wordings benchmarks/var3/wordings.json
//!       --wordings-hash benchmarks/var3/wordings.sha256 [--train-episodes 100] [--test-episodes 60] [--epochs 30]
//!       [--gens 40] [--pop 64] [--elite 12] [--ref-prob 0.3]
//!   co1 --self-check                       (no LM)
//!   --refs-off-test: validity rerun. Test is built with NO reference lines (byte-identical to VAR-3's Test); Train is
//!                    unchanged (references on); the QUERY arm is skipped. WORD must then reproduce VAR-3's
//!                    DISCOVERED-WIDE-V2 (benchmarks/co1/primary_co1.py checks it against benchmarks/var3/run/rows.jsonl).
//!   --smoke (hidden): skip the vocabulary / wordings hash checks, and REDACT every Test-split number (rows carry ids
//!                    only, summary test statistics are null, nothing about Test is printed).
//!
//! QUERY, as built (the registration leaves two choices open; both documented here and in summary.json "query"):
//!   * Entity set. Test: the words the WORD writer (same write seed) has written under at an event <= the current line
//!     (a word it has written under before, or is writing under on this line), so a reference needs its referent to have
//!     been written once by WORD. This is the registration's rule ("a word the WORD writer has written under before"). It
//!     includes WORD's non-entity writes (junk) and pronoun slots. Train (teacher forcing): the entities that changed at an
//!     event <= the current line on a line that names them, plus up to 2 distractor words of the line (not entities; on a
//!     reference line the reference word itself, e.g. "she" / "person" / "it" / "one", and one random word), so the
//!     writer also sees junk candidates. summary.json reports the share of Test reference lines whose entity is in the set.
//!   * Query text: previous line + " " + current line + "\n" + the entity word (first surface form seen in the unit);
//!     features as rt1's PP: last-token state, end-of-current-line state, mean state of the entity word's first mention in
//!     the current line (zeros if not named), a mention flag. SUP on the change log (per attribute for PEOPLE), 3 seeds.
//!
//! Outputs: rows.jsonl (with `arm`), cem_log.jsonl, weights.json, summary.json (scores are fractions in 0..1).
//! Helpers below are copied from `var2.rs` (a binary cannot be imported); var2.rs and rt1.rs are untouched.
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
use modgrad_lm_memory_bench::state_track::{build_split, build_split_r, build_split_v, is_heldout_form, slot_entities, Domain, RefLine, Split, Unit, Wordings, DOMAINS, R_TEST, R_TRAIN};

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
        assert_eq!(x.refs, y.refs, "reference lines must not depend on the level");
        if x.domain == Domain::People { assert_eq!(x.ep.chunks, y.ep.chunks, "PEOPLE at level 2 must render as level 1"); }
    }
}

/// No Train line is in a held-out form.
fn assert_no_heldout_cues(units: &[Unit]) {
    for u in units { for l in u.ep.chunks.iter().flatten() { assert!(!is_heldout_form(l), "held-out form in a Train line: {l}"); } }
}


// ---------------------------------------------------------------- CO-1: reference lines, QUERY writer

/// No word of a reference template or reference expression may be in the vocabulary (the vocabulary was drawn to avoid the
/// original streams' words, which did not include these).
fn assert_vocab_clear_of_ref_templates(vocab: &[String]) {
    let v: HashSet<&str> = vocab.iter().map(|s| s.as_str()).collect();
    for t in R_TRAIN.iter().flatten().chain(R_TEST.iter().flatten()).chain(["she he they her him them it that one the same person"].iter()) {
        let mut plain = t.to_string();
        for sl in ["{R}", "{O}", "{A}", "{F}", "{T}", "{Q}", "{P}", "{I}"] { plain = plain.replace(sl, " "); }
        for (a, l) in runs(&plain) { let w = plain[a..a + l].to_lowercase(); assert!(!v.contains(w.as_str()), "reference word {w} is in the vocabulary"); }
    }
}

fn ref_at(u: &Unit, e: usize) -> Option<&RefLine> { u.refs.get(e).and_then(|r| r.as_ref()) }
fn n_refs(u: &Unit) -> usize { u.refs.iter().filter(|r| r.is_some()).count() }
fn line_words(line: &str) -> HashSet<String> { runs(line).into_iter().map(|(a, l)| line[a..a + l].to_lowercase()).collect() }

/// One QUERY decision: entity word `wid` (id in the unit's vocabulary) at line `k`; `y[a]` = the log says the entity's attribute `a` changes there.
struct QRow { k: usize, wid: usize, y: Vec<bool> }

/// (event, entity index, attribute) of every logged change of an entity.
fn change_set(u: &Unit) -> HashSet<(usize, usize, usize)> {
    log_history(u).into_iter().flat_map(|(s, v)| v.into_iter().map(move |(e, _)| (e, s.0, s.1))).collect()
}

/// QUERY's Train rows (teacher forcing). At line `k` the entities are those that changed at an event <= k on a line that names
/// them (so a reference's referent is always among them: a reference follows a line of the same entity, which names it);
/// plus up to 2 distractor words of the line that are not entities (on a reference line the reference word, e.g. she / person
/// / it / one, and one random word; otherwise 2 random words), seeded from the unit seed.
fn gold_query_rows(u: &Unit, lines: &[String], used: &[String], vocab: &[String]) -> Vec<QRow> {
    let n_attr = slot_entities(u.domain).1.len();
    let map = word_map(vocab, used);
    let ch = change_set(u);
    let words: Vec<HashSet<String>> = lines.iter().map(|l| line_words(l)).collect();
    let low: Vec<String> = used.iter().map(|n| n.to_lowercase()).collect();
    let ent_wids: HashSet<usize> = map.iter().cloned().collect();
    let vid: HashMap<&str, usize> = vocab.iter().enumerate().map(|(i, w)| (w.as_str(), i)).collect();
    let mut written = vec![false; used.len()];
    let mut out = Vec::new();
    for k in 0..lines.len() {
        for e in 0..used.len() { if !written[e] && words[k].contains(&low[e]) && (0..n_attr).any(|a| ch.contains(&(k, e, a))) { written[e] = true; } }
        let mut rows: BTreeMap<usize, Vec<bool>> = BTreeMap::new();
        for e in 0..used.len() { if written[e] { rows.insert(map[e], (0..n_attr).map(|a| ch.contains(&(k, e, a))).collect()); } }
        let mut pool: Vec<usize> = words[k].iter().filter_map(|w| vid.get(w.as_str()).copied()).filter(|id| !ent_wids.contains(id)).collect();
        pool.sort();
        let mut picked: Vec<usize> = Vec::new();
        if let Some(rf) = ref_at(u, k) {
            if let Some(&id) = rf.expr.split(' ').last().and_then(|w| vid.get(w)) { picked.push(id); pool.retain(|&p| p != id); }
        }
        let mut r = SimpleRng::new(u.seed ^ (0xC01_0000 + k as u64).wrapping_mul(0x9E3779B97F4A7C15));
        while picked.len() < 2 && !pool.is_empty() { let j = r.below(pool.len()); picked.push(pool.swap_remove(j)); }
        for id in picked { rows.entry(id).or_insert_with(|| vec![false; n_attr]); }
        for (wid, y) in rows { out.push(QRow { k, wid, y }); }
    }
    out
}

/// First surface form (original case) of every vocabulary word in `lines`.
fn surfaces(lines: &[String], vocab: &[String]) -> Vec<String> {
    let vid: HashMap<&str, usize> = vocab.iter().enumerate().map(|(i, w)| (w.as_str(), i)).collect();
    let mut s = vec![String::new(); vocab.len()];
    for l in lines { for (a, len) in runs(l) {
        let w = &l[a..a + len];
        if let Some(&id) = vid.get(w.to_lowercase().as_str()) { if s[id].is_empty() { s[id] = w.to_string(); } }
    } }
    s
}

/// The query text: previous line, current line, newline, entity word. Returns (text, byte start and end of the current line in it).
fn query_text(lines: &[String], k: usize, entity: &str) -> (String, usize, usize) {
    let mut t = String::new();
    if k > 0 { t.push_str(&lines[k - 1]); t.push(' '); }
    let start = t.len();
    t.push_str(&lines[k]);
    let end = t.len();
    t.push('\n');
    t.push_str(entity);
    (t, start, end)
}

/// Feature rows of QUERY (rt1's PP features, 3 * dim + 1): last-token state of the query text, state at the end of the current
/// line, mean state of the entity word's first mention in the current line (zeros if it is not named there), the mention flag.
fn query_ud(lm: &FrozenLm, domain: Domain, lines: &[String], vocab: &[String], rows: &[QRow], dim: usize) -> UnitData {
    let n_attr = slot_entities(domain).1.len();
    let surf = surfaces(lines, vocab);
    let (mut cands, mut x, mut y) = (Vec::with_capacity(rows.len()), Vec::with_capacity(rows.len() * (3 * dim + 1)), Vec::with_capacity(rows.len()));
    for chunk in rows.chunks(64) {
        let texts: Vec<(String, usize, usize)> = chunk.iter().map(|r| query_text(lines, r.k, &surf[r.wid])).collect();
        let toks: Vec<Vec<u32>> = texts.iter().map(|t| lm.encode(&t.0)).collect();
        let hid = lm.token_hidden_packed(&toks, LAYER);
        for (i, r) in chunk.iter().enumerate() {
            let (text, start, end) = (&texts[i].0, texts[i].1, texts[i].2);
            let (t, h) = (toks[i].len(), &hid[i]);
            let mut f = vec![0.0f32; 3 * dim + 1];
            f[..dim].copy_from_slice(&h[(t - 1) * dim..t * dim]);
            let e = lm.encode(&text[..end]).len().saturating_sub(1).min(t - 1);
            f[dim..2 * dim].copy_from_slice(&h[e * dim..(e + 1) * dim]);
            let cur = &lines[r.k];
            if let Some((s, l)) = runs(cur).into_iter().find(|&(s, l)| cur[s..s + l].to_lowercase() == vocab[r.wid]) {
                let o = start + s;
                let a = lm.encode(&text[..o]).len().min(t - 1);
                let b = lm.encode(&text[..o + l]).len().clamp(a + 1, t);
                for tk in a..b { for j in 0..dim { f[2 * dim + j] += h[tk * dim + j] / (b - a) as f32; } }
                f[3 * dim] = 1.0;
            }
            x.extend_from_slice(&f);
            y.push(r.y.clone());
            cands.push(Cand { event: r.k, entity: r.wid, first: true, heldout_tpl: is_heldout_form(cur) });
        }
    }
    UnitData { domain, cands, x, y, n_attr }
}

/// Test entity sets from a WORD write set: per line k, the word ids WORD wrote under at an event <= k.
fn word_sets(w: &Writes, n_lines: usize) -> Vec<BTreeSet<usize>> {
    let mut by: Vec<Vec<usize>> = vec![Vec::new(); n_lines];
    for (e, ws) in w { for (s, _) in ws { by[*e].push(s.0); } }
    let mut cur: BTreeSet<usize> = BTreeSet::new();
    (0..n_lines).map(|k| { cur.extend(by[k].iter().cloned()); cur.clone() }).collect()
}

/// QUERY's Test rows: the union over the seeds' entity sets of (line, word).
fn rows_from_sets(sets: &[&Vec<BTreeSet<usize>>], n_attr: usize) -> Vec<QRow> {
    let n = sets[0].len();
    let mut out = Vec::new();
    for k in 0..n {
        let u: BTreeSet<usize> = sets.iter().flat_map(|s| s[k].iter().cloned()).collect();
        for wid in u { out.push(QRow { k, wid, y: vec![false; n_attr] }); }
    }
    out
}

/// Writes of rows whose (line, word) is in the seed's own entity set.
fn query_writes(d: &UnitData, z: &[f32], allowed: &[BTreeSet<usize>]) -> Writes {
    writes_from(d.cands.iter().enumerate().filter(|(_, c)| allowed[c.event].contains(&c.entity)).flat_map(|(i, cand)| (0..d.n_attr).filter_map(move |a| {
        let zz = z[i * N_ATTR + attr_id(d.domain, a)] as f64;
        (zz > 0.0).then(|| (cand.event, (cand.entity, a), 1.0 / (1.0 + (-zz).exp())))
    })))
}

// ---------------------------------------------------------------- CO-1: write statistics

/// Index 0 named line, 1 reference line (all), 2 reference by pronoun, 3 reference by description.
#[derive(Default, Clone)]
struct WS { n_true: [usize; 4], hit: [usize; 4], writes: [usize; 2], whit: [usize; 2], nonent: [usize; 2], ref_in_set: usize, ref_set_n: usize, units: usize, lines: usize, ref_lines: usize }

impl WS {
    fn add(&mut self, o: &WS) {
        for i in 0..4 { self.n_true[i] += o.n_true[i]; self.hit[i] += o.hit[i]; }
        for i in 0..2 { self.writes[i] += o.writes[i]; self.whit[i] += o.whit[i]; self.nonent[i] += o.nonent[i]; }
        self.ref_in_set += o.ref_in_set; self.ref_set_n += o.ref_set_n; self.units += o.units; self.lines += o.lines; self.ref_lines += o.ref_lines;
    }
    fn json(&self) -> serde_json::Value {
        let r = |a: usize, b: usize| (b > 0).then(|| a as f64 / b as f64);
        serde_json::json!({
            "recall_named": r(self.hit[0], self.n_true[0]), "recall_ref": r(self.hit[1], self.n_true[1]),
            "recall_ref_pronoun": r(self.hit[2], self.n_true[2]), "recall_ref_description": r(self.hit[3], self.n_true[3]),
            "true_named": self.n_true[0], "true_ref": self.n_true[1], "true_ref_pronoun": self.n_true[2], "true_ref_description": self.n_true[3],
            "hit_named": self.hit[0], "hit_ref": self.hit[1], "hit_ref_pronoun": self.hit[2], "hit_ref_description": self.hit[3],
            "precision": r(self.whit[0] + self.whit[1], self.writes[0] + self.writes[1]),
            "precision_on_named_lines": r(self.whit[0], self.writes[0]), "precision_on_ref_lines": r(self.whit[1], self.writes[1]),
            "writes_on_named_lines": self.writes[0], "writes_on_ref_lines": self.writes[1], "nonentity_writes_on_named_lines": self.nonent[0], "nonentity_writes_on_ref_lines": self.nonent[1],
            "ref_entity_in_set_share": r(self.ref_in_set, self.ref_set_n), "units": self.units, "event_lines": self.lines, "reference_lines": self.ref_lines,
        })
    }
}

/// One Test unit's write statistics. `map`: entity index -> word id (None: slots are entity indices); `qsets`: QUERY's entity sets.
fn ws_unit(u: &Unit, w: &Writes, map: Option<&[usize]>, qsets: Option<&Vec<BTreeSet<usize>>>) -> WS {
    let ms = |s: Slot| -> Slot { (map.map_or(s.0, |m| m[s.0]), s.1) };
    let truth: HashSet<(Slot, usize)> = log_writes(u).into_iter().flat_map(|(e, v)| v.into_iter().map(move |(s, _)| (s, e))).map(|(s, e)| (ms(s), e)).collect();
    let written: HashSet<(Slot, usize)> = w.iter().flat_map(|(e, v)| v.iter().map(move |(s, _)| (*s, *e))).collect();
    let ent_ids: Option<HashSet<usize>> = map.map(|m| m.iter().cloned().collect());
    let mut a = WS { units: 1, lines: u.ep.chunks[1..].iter().map(|c| c.len()).sum(), ref_lines: n_refs(u), ..Default::default() };
    for (s, e) in &truth {
        let hit = written.contains(&(*s, *e)) as usize;
        let cats: Vec<usize> = match ref_at(u, *e) { None => vec![0], Some(r) => vec![1, if r.pronoun { 2 } else { 3 }] };
        for c in cats { a.n_true[c] += 1; a.hit[c] += hit; }
        if let (Some(rf), Some(qs)) = (ref_at(u, *e), qsets) { let _ = rf; a.ref_set_n += 1; a.ref_in_set += qs[*e].contains(&s.0) as usize; }
    }
    for (e, v) in w { for (s, _) in v {
        let i = ref_at(u, *e).is_some() as usize;
        a.writes[i] += 1;
        a.whit[i] += truth.contains(&(*s, *e)) as usize;
        if ent_ids.as_ref().map_or(false, |ids| !ids.contains(&s.0)) { a.nonent[i] += 1; }
    } }
    a
}

// ---------------------------------------------------------------- self-check

fn self_check() {
    let doms = [Domain::People, Domain::Inventory];
    let ev = [40usize, 60, 80];
    // refs off is byte-identical to the original builders
    let a = build_split(&doms, 10, &ev, 0, Split::Test);
    let b = build_split_r(&doms, 10, &ev, 0, Split::Test, 0, None, None);
    for (x, y) in a.iter().zip(&b) { assert_eq!(format!("{:?}", x.ep), format!("{:?}", y.ep)); assert!(y.refs.is_empty()); }
    // the reference words are not in the vocabulary
    if let Ok(t) = std::fs::read_to_string("benchmarks/ent1b/vocab/vocab.txt") {
        let v: Vec<String> = t.lines().map(|l| l.trim().to_string()).filter(|l| !l.is_empty()).collect();
        assert_vocab_clear_of_ref_templates(&v);
        eprintln!("reference templates vs the {}-word vocabulary: no collision", v.len());
    }
    let test = build_split_r(&doms, 30, &ev, 0, Split::Test, 0, None, Some(0.3));
    let train = build_split_r(&doms, 30, &ev, 1, Split::Train, 1, None, Some(0.3));
    assert_new_names_absent(&test, "Test with references");
    assert_new_names_absent(&train, "Train with references");
    assert_no_heldout_cues(&train);
    let (mut n_ref, mut n_line) = (0usize, 0usize);
    for u in test.iter().chain(&train) { n_ref += n_refs(u); n_line += u.refs.len(); }
    assert!(n_ref * 100 > 2 * n_line, "references occur ({n_ref}/{n_line})");

    // ORACLE-WRITE on renamed Test with references: exact; GIVEN-LIST / WORD labels write nothing on reference lines
    let (mut given_ref, mut word_ref, mut word_named_hit, mut word_named) = (0usize, 0usize, 0usize, 0usize);
    for u in &test {
        let (ren, used) = (renamed_lines(u), new_names(u.domain).iter().map(|s| s.to_string()).collect::<Vec<_>>());
        let p = prep(u, ren.clone(), &used, None);
        let s = score(&p, &simulate(&p, &log_writes(u), usize::MAX, &Arm::Fifo));
        assert_eq!((s.now_exact, s.past_exact), (s.now_n, s.past_n), "oracle on renamed Test with references");
        for e in 0..ren.len() { if ref_at(u, e).is_some() { assert!(!ren[e].is_empty()); for n in &used { assert!(find_word(&ren[e], n).is_none() || u.domain == Domain::People, "{}", ren[e]); } } }
        let sg = spans(u.domain, &u.ep.changes, &ren, &used, false);
        let dg = label_ud(u.domain, &sg);
        let wg = label_writes(&dg);
        given_ref += wg.iter().filter(|(e, _)| ref_at(u, *e).is_some()).count();
        let sd = spans(u.domain, &u.ep.changes, &ren, &used, true);
        let dd = label_ud(u.domain, &sd);
        let ww = label_writes(&dd);
        word_ref += ww.iter().filter(|(e, _)| ref_at(u, *e).is_some()).count();
        for (e, _) in &ww { if ref_at(u, *e).is_none() { word_named_hit += 1; } }
        word_named += u.ep.chunks[1..].iter().map(|c| c.len()).sum::<usize>() - n_refs(u);
        // QUERY: with WORD's perfect labels as the entity sets, every reference's referent is in the set
        let map = word_map(&sd.vocab, &used);
        let qs = word_sets(&ww, ren.len());
        let st = ws_unit(u, &ww, Some(&map), Some(&qs));
        assert_eq!(st.ref_in_set, st.ref_set_n, "every reference's referent is an earlier WORD write");
        // write statistics: the label writes of WORD find every named change and no reference change; the log writes find all
        let sw = ws_unit(u, &ww, Some(&map), None);
        assert_eq!((sw.hit[0], sw.n_true[0]), (sw.n_true[0], sw.n_true[0]));
        assert_eq!((sw.hit[1], sw.hit[2], sw.hit[3]), (0, 0, 0));
        assert_eq!(sw.n_true[1], n_refs(u));
        assert_eq!(sw.n_true[2] + sw.n_true[3], sw.n_true[1]);
        assert_eq!((sw.writes[1], sw.whit[0] + sw.whit[1]), (0, sw.writes[0]));
        let so = ws_unit(u, &log_writes(u), None, None);
        assert_eq!((so.hit, so.n_true), (so.n_true, so.n_true));
        assert_eq!((so.writes, so.whit), (so.writes, so.writes));
    }
    assert_eq!((given_ref, word_ref), (0, 0), "an entity-word label never exists on a reference line");
    assert!(word_named_hit > 0 && word_named > 0);

    // QUERY Train rows replay the log: label writes from the gold rows reproduce the oracle chains (renamed Train INVENTORY, original PEOPLE)
    let pool: Vec<String> = (0..60).map(|i| format!("w{}", (b'a' + (i % 26) as u8) as char) + &"x".repeat(i / 26 + 1)).collect();
    let (mut rows_n, mut pos_n, mut distr_n, mut ref_rows) = (0usize, 0usize, 0usize, 0usize);
    for u in &train {
        let (lines, used) = if u.domain == Domain::Inventory { renamed_train(u, &pool) } else { (unit_lines(u), orig_names(u.domain)) };
        let sp = spans(u.domain, &u.ep.changes, &lines, &used, true);
        let rows = gold_query_rows(u, &lines, &used, &sp.vocab);
        let n_attr = slot_entities(u.domain).1.len();
        let w = writes_from(rows.iter().flat_map(|r| (0..n_attr).filter(move |&a| r.y[a]).map(move |a| (r.k, (r.wid, a), 1.0))));
        let p = prep(u, lines.clone(), &used, Some(&word_map(&sp.vocab, &used)));
        let s = score(&p, &simulate(&p, &w, usize::MAX, &Arm::Fifo));
        assert_eq!((s.now_exact, s.past_exact), (s.now_n, s.past_n), "QUERY gold rows replay the log");
        // every logged change has its (line, entity word) row, and the rows are unique
        let map = word_map(&sp.vocab, &used);
        let have: HashSet<(usize, usize)> = rows.iter().map(|r| (r.k, r.wid)).collect();
        assert_eq!(have.len(), rows.len());
        for (e, key) in &u.ep.changes { if let Some(slot) = key_slot(u.domain, key) { assert!(have.contains(&(*e, map[slot.0]))); } }
        // a reference line has the referent AND the reference word as rows
        for e in 0..lines.len() { if let Some(r) = ref_at(u, e) {
            ref_rows += 1;
            assert!(have.contains(&(e, map[r.entity])));
            let last = r.expr.split(' ').last().unwrap();
            assert!(have.contains(&(e, sp.vocab.iter().position(|w| w == last).unwrap())), "reference word {last} is a distractor row");
        } }
        rows_n += rows.len(); pos_n += rows.iter().filter(|r| r.y.iter().any(|&b| b)).count();
        distr_n += rows.iter().filter(|r| !r.y.iter().any(|&b| b)).count();
        // the query text
        let surf = surfaces(&lines, &sp.vocab);
        let k = lines.len() / 2;
        let (t, s0, e0) = query_text(&lines, k, &surf[rows.iter().find(|r| r.k == k).unwrap().wid]);
        assert_eq!(&t[s0..e0], lines[k].as_str());
        assert!(t.starts_with(&lines[k - 1]) && t.contains('\n'));
    }
    assert!(ref_rows > 0 && pos_n > 0 && distr_n > pos_n / 4);
    // word_sets is cumulative
    let w: Writes = vec![(1, vec![((5, 0), 1.0)]), (3, vec![((7, 0), 1.0), ((5, 1), 1.0)])];
    let ws = word_sets(&w, 5);
    assert_eq!((ws[0].len(), ws[1].len(), ws[2].len(), ws[3].len(), ws[4].len()), (0, 1, 1, 2, 2));
    println!("self-check CO-1 OK: references on {n_ref}/{n_line} lines; ORACLE exact; WORD/GIVEN labels never on a reference line; QUERY gold rows ({rows_n} rows, {pos_n} positive, {distr_n} distractors, {ref_rows} reference lines) replay the log");
}

// ---------------------------------------------------------------- main

/// One test-time write arm: which chains, on which text, with which learned drop policy.
struct WA<'a> { arm: &'static str, seed: Option<u64>, cem_key: String, preps: &'a [Prep], writes: &'a [Writes] }

/// A Train unit's text, entity names and unit vocabulary as the DISCOVERED-style arms see them.
struct TrainUnit { lines: Vec<String>, used: Vec<String>, vocab: Vec<String> }

fn main() {
    let v: Vec<String> = std::env::args().skip(1).collect();
    let val = |k: &str| v.iter().position(|a| a == k).and_then(|i| v.get(i + 1).cloned());
    if v.iter().any(|a| a == "--self-check") { self_check(); return; }
    let num = |k: &str, d: usize| val(k).map_or(d, |x| x.parse().unwrap());
    let out = PathBuf::from(val("--out").expect("--out"));
    std::fs::create_dir_all(&out).unwrap();
    let smoke = v.iter().any(|a| a == "--smoke");
    let refs_off_test = v.iter().any(|a| a == "--refs-off-test");
    let do_query = !refs_off_test;
    let p_ref: f32 = val("--ref-prob").map_or(0.3, |x| x.parse().unwrap());
    let vocab = load_vocab(&val("--vocab").expect("--vocab FILE"), &val("--vocab-hash").unwrap_or("benchmarks/ent1b/vocab/vocab.sha256".into()), smoke);
    assert_vocab_clear_of_ref_templates(&vocab);
    let wordings_path = val("--wordings").unwrap_or("benchmarks/var3/wordings.json".into());
    let (wordings, wordings_sha) = load_wordings(&wordings_path, &val("--wordings-hash").unwrap_or("benchmarks/var3/wordings.sha256".into()), smoke);
    let (n_train, n_test, epochs) = (num("--train-episodes", 100), num("--test-episodes", 60), num("--epochs", 30));
    let (gens, pop, elite) = (num("--gens", 40), num("--pop", 64), num("--elite", 12));
    let t_all = std::time::Instant::now();
    bail_if_playing();
    let redact = smoke;

    let name = "HuggingFaceTB/SmolLM2-360M";
    let snap = hf_cache_snapshot(name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let lm = FrozenLm { model: load_hf_llama_family_bf16(&snap, 4096, None).unwrap(), tok, name: name.into() };
    let dim = lm.model.config.model_dim.get();
    let (din, din_q) = (2 * dim + 1, 3 * dim + 1);

    let doms = [Domain::People, Domain::Inventory];
    let ev = [40usize, 60, 80];
    // Train: VAR-3's (level 1 for GIVEN-LIST and PEOPLE, level 2 with the generated formats for INVENTORY), with references on
    let train_u = build_split_r(&doms, n_train, &ev, 1, Split::Train, 1, None, Some(p_ref));
    let train_u2 = build_split_r(&doms, n_train, &ev, 1, Split::Train, 2, Some(&wordings), Some(p_ref));
    assert_level2_is_level1_worlds(&train_u, &train_u2);
    assert_new_names_absent(&train_u2, "Train level 2");
    assert_no_heldout_cues(&train_u2);
    assert_new_names_absent(&train_u, "Train");
    let test_refs = if refs_off_test { None } else { Some(p_ref) };
    let test_u = build_split_r(&doms, n_test, &ev, 0, Split::Test, 0, None, test_refs);
    assert_new_names_absent(&test_u, "original Test");
    if refs_off_test {
        // byte-identical to VAR-3's Test stream
        for (x, y) in test_u.iter().zip(&build_split(&doms, n_test, &ev, 0, Split::Test)) { assert_eq!(format!("{:?}", x.ep), format!("{:?}", y.ep)); }
        assert!(test_u.iter().all(|u| u.refs.is_empty()));
    }
    let used_new: Vec<Vec<String>> = test_u.iter().map(|u| new_names(u.domain).iter().map(|s| s.to_string()).collect()).collect();
    let ref_counts = |us: &[Unit]| -> serde_json::Value {
        let mut o = serde_json::Map::new();
        for d in doms { let sel: Vec<&Unit> = us.iter().filter(|u| u.domain == d).collect();
            let (mut lines, mut r, mut p) = (0usize, 0usize, 0usize);
            for u in &sel { lines += u.ep.chunks[1..].iter().map(|c| c.len()).sum::<usize>(); r += n_refs(u); p += u.refs.iter().flatten().filter(|x| x.pronoun).count(); }
            o.insert(d.label().into(), serde_json::json!({"units": sel.len(), "event_lines": lines, "reference_lines": r, "reference_lines_pronoun": p, "reference_lines_description": r - p}));
        }
        serde_json::Value::Object(o)
    };

    // ---- features. Hidden states are computed once per text and shared between GIVEN-LIST and WORD.
    let t0 = std::time::Instant::now();
    let (mut train_g, mut train_wd, mut train_q): (Vec<UnitData>, Vec<UnitData>, Vec<UnitData>) = (Vec::new(), Vec::new(), Vec::new());
    let mut tl: Vec<TrainUnit> = Vec::new();
    let (mut t_query_train, mut t_query_test) = (0.0f64, 0.0f64);
    for (i, u) in train_u.iter().enumerate() {
        bail_if_playing();
        if i % 10 == 0 { eprintln!("train features: unit {i}/{} ({:.0}s)", train_u.len(), t0.elapsed().as_secs_f32()); }
        let (lines, used) = (unit_lines(u), orig_names(u.domain));
        let (toks, hid) = hidden(&lm, &lines);
        let sp = spans(u.domain, &u.ep.changes, &lines, &used, false);
        train_g.push(build_ud(&lm, u.domain, &sp, &lines, &toks, &hid, dim));
        if u.domain == Domain::Inventory {
            drop((toks, hid));
            let (rl, ru) = renamed_train(&train_u2[i], &vocab);
            let (toks, hid) = hidden(&lm, &rl);
            let sp = spans(u.domain, &u.ep.changes, &rl, &ru, true);
            train_wd.push(build_ud(&lm, u.domain, &sp, &rl, &toks, &hid, dim));
            tl.push(TrainUnit { lines: rl, used: ru, vocab: sp.vocab });
        } else {
            let sp = spans(u.domain, &u.ep.changes, &lines, &used, true);
            train_wd.push(build_ud(&lm, u.domain, &sp, &lines, &toks, &hid, dim));
            tl.push(TrainUnit { lines, used, vocab: sp.vocab });
        }
        if do_query {
            let tq = std::time::Instant::now();
            let t = tl.last().unwrap();
            let rows = gold_query_rows(u, &t.lines, &t.used, &t.vocab);
            train_q.push(query_ud(&lm, u.domain, &t.lines, &t.vocab, &rows, dim));
            t_query_train += tq.elapsed().as_secs_f64();
        }
    }
    let (mut test_g, mut test_d, mut test_vocab, mut test_lines): (Vec<UnitData>, Vec<UnitData>, Vec<Vec<String>>, Vec<Vec<String>>) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (i, u) in test_u.iter().enumerate() {
        bail_if_playing();
        if i % 10 == 0 { eprintln!("test features: unit {i}/{} ({:.0}s)", test_u.len(), t0.elapsed().as_secs_f32()); }
        let ren = renamed_lines(u);
        let (toks, hid) = hidden(&lm, &ren);
        let sp = spans(u.domain, &u.ep.changes, &ren, &used_new[i], false);
        test_g.push(build_ud(&lm, u.domain, &sp, &ren, &toks, &hid, dim));
        let sp = spans(u.domain, &u.ep.changes, &ren, &used_new[i], true);
        test_d.push(build_ud(&lm, u.domain, &sp, &ren, &toks, &hid, dim));
        test_vocab.push(sp.vocab);
        test_lines.push(ren);
    }
    let feat_secs = t0.elapsed().as_secs_f64();
    eprintln!("features done: {feat_secs:.0}s (QUERY Train rows {t_query_train:.0}s)");

    let lr = 1e-3f32;
    let wr = |ms: &[Mlp], ds: &[UnitData]| -> Vec<Vec<Writes>> { ms.iter().map(|m| ds.iter().map(|d| sup_writes(d, &m.forward(&d.x).1)).collect()).collect() };
    let mut pol_secs: BTreeMap<String, f64> = BTreeMap::new();

    // ---- GIVEN-LIST
    let st_g = stats(&train_g, din);
    zscore(&mut train_g, &st_g, din); zscore(&mut test_g, &st_g, din);
    let t_pol = std::time::Instant::now();
    let mg: Vec<Mlp> = (0..3u64).into_par_iter().map(|s| train_policy("SUP", "GIVEN-LIST", din, s, epochs, lr, &train_g, &train_u)).collect();
    pol_secs.insert("GIVEN-LIST".into(), t_pol.elapsed().as_secs_f64());
    let train_wg = wr(&mg, &train_g);
    let test_wg = wr(&mg, &test_g);
    drop((train_g, test_g, mg));

    // ---- WORD (= VAR-3's DISCOVERED-WIDE-V2, retrained on this Train; same label so the same write-policy and CEM seeds)
    let st_w = stats(&train_wd, din);
    zscore(&mut train_wd, &st_w, din); zscore(&mut test_d, &st_w, din);
    let t_pol = std::time::Instant::now();
    let mw: Vec<Mlp> = (0..3u64).into_par_iter().map(|s| train_policy("SUP", "DISCOVERED-WIDE-V2", din, s, epochs, lr, &train_wd, &train_u2)).collect();
    pol_secs.insert("WORD".into(), t_pol.elapsed().as_secs_f64());
    eprintln!("policy training WORD: {:.1}s for 3 seeds", t_pol.elapsed().as_secs_f64());
    let train_ww = wr(&mw, &train_wd);
    let test_ww = wr(&mw, &test_d);
    for s in 0..3usize {
        let (mut tw, mut hit, mut tn) = (0usize, 0usize, 0usize);
        for (i, u) in train_u2.iter().enumerate() {
            let map = word_map(&tl[i].vocab, &tl[i].used);
            let truth: HashSet<(Slot, usize)> = log_writes(u).into_iter().flat_map(|(e, ws)| ws.into_iter().map(move |(sl, _)| (sl, e))).map(|(sl, e)| ((map[sl.0], sl.1), e)).collect();
            tn += truth.len();
            for (e, ws) in &train_ww[s][i] { for (sl, _) in ws { tw += 1; if truth.contains(&(*sl, *e)) { hit += 1; } } }
        }
        eprintln!("WORD Train write seed {s}: recall {:.3} precision {:.3} ({tn} true changes, {tw} writes)", hit as f64 / tn.max(1) as f64, hit as f64 / tw.max(1) as f64);
    }
    drop((train_wd, test_d, mw));

    // ---- QUERY
    let mut train_wq: Vec<Vec<Writes>> = Vec::new();
    let mut test_wq: Vec<Vec<Writes>> = vec![Vec::new(); 3];
    let mut qsets: Vec<Vec<Vec<BTreeSet<usize>>>> = vec![Vec::new(); 3];
    if do_query {
        let st_q = stats(&train_q, din_q);
        zscore(&mut train_q, &st_q, din_q);
        let (rows_tr, pos_tr): (usize, usize) = (train_q.iter().map(|d| d.cands.len()).sum(), train_q.iter().map(|d| d.y.iter().filter(|y| y.iter().any(|&b| b)).count()).sum());
        eprintln!("QUERY Train rows {rows_tr}, positive {pos_tr}");
        let t_pol = std::time::Instant::now();
        let mq: Vec<Mlp> = (0..3u64).into_par_iter().map(|s| train_policy("SUP", "QUERY", din_q, s, epochs, lr, &train_q, &train_u2)).collect();
        pol_secs.insert("QUERY".into(), t_pol.elapsed().as_secs_f64());
        eprintln!("policy training QUERY: {:.1}s for 3 seeds", t_pol.elapsed().as_secs_f64());
        train_wq = wr(&mq, &train_q);
        drop(train_q);
        let tq = std::time::Instant::now();
        for (ui, u) in test_u.iter().enumerate() {
            bail_if_playing();
            if ui % 10 == 0 { eprintln!("QUERY test features: unit {ui}/{} ({:.0}s)", test_u.len(), tq.elapsed().as_secs_f32()); }
            let n_attr = slot_entities(u.domain).1.len();
            let sets: Vec<Vec<BTreeSet<usize>>> = (0..3).map(|s| word_sets(&test_ww[s][ui], test_lines[ui].len())).collect();
            let rows = rows_from_sets(&sets.iter().collect::<Vec<_>>(), n_attr);
            let mut qud = query_ud(&lm, u.domain, &test_lines[ui], &test_vocab[ui], &rows, dim);
            zscore(std::slice::from_mut(&mut qud), &st_q, din_q);
            for s in 0..3 {
                let z = mq[s].forward(&qud.x).1;
                test_wq[s].push(query_writes(&qud, &z, &sets[s]));
            }
            for (s, set) in sets.into_iter().enumerate() { qsets[s].push(set); }
        }
        t_query_test = tq.elapsed().as_secs_f64();
    }

    // ---- preps
    let train_pg: Vec<Prep> = train_u.iter().map(|u| prep(u, unit_lines(u), &orig_names(u.domain), None)).collect();
    let train_pd: Vec<Prep> = train_u2.iter().zip(&tl).map(|(u, t)| prep(u, t.lines.clone(), &t.used, Some(&word_map(&t.vocab, &t.used)))).collect();
    let test_pg: Vec<Prep> = (0..test_u.len()).map(|i| prep(&test_u[i], test_lines[i].clone(), &used_new[i], None)).collect();
    let test_pd: Vec<Prep> = (0..test_u.len()).map(|i| prep(&test_u[i], test_lines[i].clone(), &used_new[i], Some(&word_map(&test_vocab[i], &used_new[i])))).collect();
    let train_wo: Vec<Writes> = train_u.iter().map(log_writes).collect();
    let test_wo: Vec<Writes> = test_u.iter().map(log_writes).collect();

    // ---- Test write statistics (redacted in smoke)
    let maps: Vec<Vec<usize>> = (0..test_u.len()).map(|i| word_map(&test_vocab[i], &used_new[i])).collect();
    let mut write_stats = Vec::new();
    if !redact {
        let mut arms: Vec<(&str, usize, Vec<WS>)> = Vec::new();
        for s in 0..3usize {
            arms.push(("GIVEN-LIST", s, (0..test_u.len()).map(|i| ws_unit(&test_u[i], &test_wg[s][i], None, None)).collect()));
            arms.push(("WORD", s, (0..test_u.len()).map(|i| ws_unit(&test_u[i], &test_ww[s][i], Some(&maps[i]), None)).collect()));
            if do_query { arms.push(("QUERY", s, (0..test_u.len()).map(|i| ws_unit(&test_u[i], &test_wq[s][i], Some(&maps[i]), Some(&qsets[s][i]))).collect())); }
        }
        for (arm, s, per) in &arms {
            for dom in ["PEOPLE", "INVENTORY", "ALL"] {
                let mut a = WS::default();
                for (u, w) in test_u.iter().zip(per) { if dom == "ALL" || u.domain.label() == dom { a.add(w); } }
                let mut j = a.json();
                j["arm"] = (*arm).into(); j["write_seed"] = (*s).into(); j["domain"] = dom.into();
                write_stats.push(j);
            }
        }
    }

    // ---- CEM on each (arm, write seed)'s Train chains
    let mut cem_log = std::fs::File::create(out.join("cem_log.jsonl")).unwrap();
    let mut learned: HashMap<String, Vec<W7>> = HashMap::new();
    let mut wjson = Vec::new();
    let mut cem_secs: BTreeMap<String, f64> = BTreeMap::new();
    let mut jobs: Vec<(String, &str, Option<u64>, &[Prep], &[Writes])> = vec![("ORACLE-WRITE".into(), "ORACLE-WRITE", None, &train_pg, &train_wo)];
    for s in 0..3usize { jobs.push((format!("GIVEN-LIST-S{s}"), "GIVEN-LIST", Some(s as u64), &train_pg, &train_wg[s])); }
    for s in 0..3usize { jobs.push((format!("DISCOVERED-WIDE-V2-S{s}"), "WORD", Some(s as u64), &train_pd, &train_ww[s])); }
    if do_query { for s in 0..3usize { jobs.push((format!("QUERY-S{s}"), "QUERY", Some(s as u64), &train_pd, &train_wq[s])); } }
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
        *cem_secs.entry(arm.to_string()).or_default() += t.elapsed().as_secs_f64();
        learned.insert(key.clone(), per);
    }
    std::fs::write(out.join("weights.json"), serde_json::to_string_pretty(&wjson).unwrap()).unwrap();

    // ---- Test rows
    let mut was: Vec<WA> = vec![WA { arm: "ORACLE-WRITE", seed: None, cem_key: "ORACLE-WRITE".into(), preps: &test_pg, writes: &test_wo }];
    for s in 0..3usize {
        was.push(WA { arm: "GIVEN-LIST", seed: Some(s as u64), cem_key: format!("GIVEN-LIST-S{s}"), preps: &test_pg, writes: &test_wg[s] });
        was.push(WA { arm: "WORD", seed: Some(s as u64), cem_key: format!("DISCOVERED-WIDE-V2-S{s}"), preps: &test_pd, writes: &test_ww[s] });
        if do_query { was.push(WA { arm: "QUERY", seed: Some(s as u64), cem_key: format!("QUERY-S{s}"), preps: &test_pd, writes: &test_wq[s] }); }
    }
    let ms: [(f64, &str); 4] = [(1.5, "1.5"), (2.0, "2"), (3.0, "3"), (f64::INFINITY, "inf")];
    let refs_label = if refs_off_test { "off" } else { "on" };
    let lines_by_unit: Vec<Vec<String>> = (0..test_u.len()).into_par_iter().map(|ui| {
        let u = &test_u[ui];
        let mut rows = Vec::new();
        for wa in &was {
            let (p, w) = (&wa.preps[ui], &wa.writes[ui]);
            let mut emit = |m: &(f64, &str), drop: &str, cs: Option<u64>, arm: &Arm| {
                let mval = if m.0.is_infinite() { serde_json::json!("inf") } else { serde_json::json!(m.0) };
                let mut j = serde_json::json!({"unit": ui, "domain": u.domain.label(), "n_events": p.n_events, "arm": wa.arm, "write_seed": wa.seed, "m": mval, "drop": drop, "cem_seed": cs,
                    "test_refs": refs_label, "reference_lines": n_refs(u)});
                if redact { j["redacted"] = serde_json::json!(true); } else {
                    let ent = simulate(p, w, budget(m.0, p), arm);
                    let s = score(p, &ent);
                    j["now_exact"] = s.now_exact.into(); j["now_n"] = s.now_n.into(); j["past_exact"] = s.past_exact.into(); j["past_n"] = s.past_n.into();
                    j["combined"] = s.combined().into(); j["entries_kept"] = ent.len().into();
                }
                rows.push(j.to_string());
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

    let summary = serde_json::json!({
        "args": v, "smoke": smoke, "redacted_test": redact, "refs_off_test": refs_off_test, "ref_prob": p_ref,
        "wordings_sha256": wordings_sha, "wordings_file": wordings_path, "vocab_words": vocab.len(), "vocab_sha256": sha256_hex(std::fs::read(val("--vocab").unwrap()).unwrap().as_slice()),
        "n_train_units": train_u.len(), "n_test_units": test_u.len(), "gens": gens, "pop": pop, "elite": elite, "epochs": epochs,
        "reference_lines": {"train": ref_counts(&train_u), "test": ref_counts(&test_u)},
        "query": {"entity_set_test": "words the WORD writer (same write seed) wrote under at an event <= the current line (registration rule); includes WORD's non-entity writes",
            "entity_set_train": "teacher forcing: entities changed at an event <= k on a line that names them, + <= 2 distractor words of the line (on a reference line the reference word)",
            "query_text": "previous line + ' ' + current line + '\\n' + entity word (first surface form in the unit)", "features": "rt1 PP: last-token, end-of-line, mention mean, mention flag (3*dim+1)",
            "din": din_q, "train_rows_unredacted_note": "see stderr 'QUERY Train rows'"},
        "test_write_stats_renamed": if redact { serde_json::json!("REDACTED (smoke)") } else { serde_json::Value::Array(write_stats) },
        "timings": {"feature_secs": feat_secs, "query_train_feature_secs": t_query_train, "query_test_feature_secs": t_query_test, "policy_secs_3seeds": pol_secs, "cem_secs_total": cem_secs, "wall_secs": t_all.elapsed().as_secs_f64()},
    });
    std::fs::write(out.join("summary.json"), serde_json::to_string_pretty(&summary).unwrap()).unwrap();
    eprintln!("done: wall {:.0}s", t_all.elapsed().as_secs_f32());
}
