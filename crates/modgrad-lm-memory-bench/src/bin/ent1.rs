//! ENT-1 (docs/design/ent1-discovered-entities.md): JOIN-1's memory without the entity list.
//! Test event lines are RENAMED (new entity names never seen in Train). Arms:
//!   GIVEN-LIST   candidates = words on the true name list, entity = list index
//!   DISCOVERED   candidates = every alphanumeric word, slot = (lower-cased word, attribute)
//!   ORACLE-WRITE chains from the log
//! Write policy SUP seeds 0/1/2 per learned arm; drop arms FIFO / SYM / RL-DROP (CEM) and, for
//! ORACLE-WRITE only, ORACLE-DROP. Budget B = round(m * true slot count), m in {1.5, 2, 3, inf}.
//!
//!   MODGRAD_BACKEND=cpu ent1 --out DIR [--train-episodes 100] [--test-episodes 60]
//!       [--epochs 30] [--variety 1] [--gens 40] [--pop 64] [--elite 12]
//!   ent1 --self-check        (no LM)
//!   ent1 --golden-oracle DIR (no LM: the ORACLE-WRITE arm on renamed Test only, same args)
//!
//! Outputs: rows.jsonl, cem_log.jsonl, weights.json, summary.json (scores are fractions in 0..1).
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
use modgrad_lm_memory_bench::slots::{attr_id, find_word, key_of, train_policy, Cand, Mlp, UnitData, LAYER, N_ATTR};
use modgrad_lm_memory_bench::state_track::{build_split, build_split_v, slot_entities, Domain, Split, Unit};
use modgrad_memory::chains::{standard_keep, ChainMemory, Entry, EntryRef, KeepHeads, Oldest, Retention, Tag, View};
use modgrad_training::cem::Cem;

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

/// A unit's memory: chains per slot, no payload (the event index is the entry time).
type Mem = ChainMemory<Slot, ()>;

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
        mem.write_batch(ws.iter().map(|(s, c)| (*s, Entry { time: *ev as u64, payload: (), confidence: *c, tag: Tag::NONE })), *ev as u64, policy);
    }
}

fn simulate(p: &Prep, writes: &Writes, b: usize, arm: &Arm) -> Mem {
    let mut mem = Mem::new(Some(b));
    match arm {
        Arm::Fifo => run_writes(&mut mem, writes, &Oldest),
        Arm::Sym => run_writes(&mut mem, writes, &KeepHeads),
        Arm::OracleDrop => run_writes(&mut mem, writes, &OracleDrop(&p.needed)),
        // seven weights: the SDK's score ignores the trailing (tag) features
        Arm::Rl(w) => run_writes(&mut mem, writes, &standard_keep::<Slot, ()>(w.to_vec(), |k| k.0 as u64)),
    }
    mem
}

fn to_chains(m: &Mem) -> Chains {
    m.keys().map(|k| (*k, m.chain(k).map(|e| e.time as usize).collect())).collect()
}

struct Score { now_exact: usize, now_n: usize, past_exact: usize, past_n: usize }
impl Score {
    fn combined(&self) -> f64 {
        let now = self.now_exact as f64 / self.now_n.max(1) as f64;
        if self.past_n == 0 { return now; }
        0.5 * (now + self.past_exact as f64 / self.past_n as f64)
    }
}

fn score(p: &Prep, ent: &Mem) -> Score {
    let c = to_chains(ent);
    let now_exact = p.now_gold.iter().filter(|(s, g)| c.get(s).and_then(|v| v.last()) == Some(g)).count();
    let past_exact = p.qs.iter().filter(|q| answer(&c, &p.lines, q) == Some(q.gold)).count();
    Score { now_exact, now_n: p.now_gold.len(), past_exact, past_n: p.qs.len() }
}

// ---------------------------------------------------------------- CEM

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
    let settings = Cem { population: pop, elite, generations: gens, init_mean: 0.0, init_sd: 1.0, sd_floor: 0.05 };
    let t0 = Cell::new(std::time::Instant::now());
    let w = settings.maximise(NF, None, &mut || rng.next_f32(), |samples| {
        bail_if_playing();
        t0.set(std::time::Instant::now());
        samples.par_iter().map(|s| reward(ps, ws, &W7::try_from(s.as_slice()).unwrap())).collect()
    }, |g| {
        let secs = t0.get().elapsed().as_secs_f64();
        writeln!(log, "{}", serde_json::json!({"write": label, "cem_seed": seed, "gen": g.generation, "best": g.best, "mean": g.mean_reward, "secs": secs, "new_mean": g.new_mean})).unwrap();
        if g.generation == 1 || g.generation % 5 == 0 || g.generation == gens { eprintln!("CEM {label} seed {seed} gen {}: best {:.4} mean {:.4} | {secs:.2} s/gen", g.generation, g.best, g.mean_reward); }
    });
    W7::try_from(w.as_slice()).unwrap()
}

/// CEM seeds 0/1/2 for one write arm: (learned weights per seed, weights.json entries).
fn fit_arm(key: &str, arm: &str, seed: Option<u64>, ps: &[Prep], ws: &[Writes], gens: usize, pop: usize, elite: usize, log: &mut std::fs::File) -> (Vec<W7>, Vec<serde_json::Value>) {
    let (mut per, mut js) = (Vec::new(), Vec::new());
    for cs in 0..3u64 {
        let w = cem(ps, ws, key, cs, gens, pop, elite, log);
        let r = reward(ps, ws, &w);
        eprintln!("CEM {key} seed {cs}: final {w:?} Train reward {r:.4}");
        js.push(serde_json::json!({"arm": arm, "write": key, "write_seed": seed, "cem_seed": cs, "weights": w, "train_reward": r}));
        per.push(w);
    }
    (per, js)
}

// ---------------------------------------------------------------- self-check

fn self_check() {
    let doms = [Domain::People, Domain::Inventory];
    let train = build_split_v(&doms, 20, &[40, 60, 80], 1, Split::Train, 1);
    let test = build_split(&doms, 10, &[40, 60, 80], 0, Split::Test);

    // ---- memory mechanics (JOIN-1's checks on the generalised slot)
    let p0 = prep_plain(&train[0]);
    // The mechanisms (oldest / keep-heads / linear keep / standard features) are unit-tested in
    // modgrad-memory::chains; here: the arms as wired, on hand-built writes, including slot ids above 32.
    let wr = |es: &[(Slot, usize)]| -> Writes { es.iter().map(|&(s, ev)| (ev, vec![(s, 1.0)])).collect() };
    let kept = |m: &Mem| -> Vec<(Slot, usize)> { let mut v: Vec<(Slot, usize)> = m.view().iter().map(|it| (*it.key, it.entry.time as usize)).collect(); v.sort(); v };
    let base = wr(&[((0, 0), 0), ((1, 0), 1), ((2, 0), 2), ((0, 0), 3), ((2, 0), 5)]);
    let want = vec![((0, 0), 3), ((1, 0), 1), ((2, 0), 2), ((2, 0), 5)];
    assert_eq!(kept(&simulate(&p0, &base, 4, &Arm::Fifo)), want);
    assert_eq!(kept(&simulate(&p0, &base, 4, &Arm::Sym)), want);
    let mut w = [0.0; NF]; w[0] = 1.0;
    assert!(!kept(&simulate(&p0, &base, 4, &Arm::Rl(w))).contains(&((0, 0), 0)), "head weight keeps heads");
    let big = wr(&[((100, 0), 0), ((57, 1), 1), ((100, 0), 2)]);
    let m = simulate(&p0, &big, 2, &Arm::Rl(w));
    assert_eq!(kept(&m), vec![((57, 1), 1), ((100, 0), 2)], "big slot ids: the non-head of slot (100,0) is dropped");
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

// ---------------------------------------------------------------- main

/// One test-time write arm: which chains, on which text, with which learned drop policy.
struct WA<'a> { arm: &'static str, names: &'static str, seed: Option<u64>, cem_key: String, preps: &'a [Prep], writes: &'a [Writes] }

/// Test rows (jsonl lines) of one unit under one write arm, over every m and drop arm.
fn arm_rows(ui: usize, u: &Unit, wa: &WA, learned: &[W7]) -> Vec<String> {
    let ms: [(f64, &str); 4] = [(1.5, "1.5"), (2.0, "2"), (3.0, "3"), (f64::INFINITY, "inf")];
    let (p, w) = (&wa.preps[ui], &wa.writes[ui]);
    let mut rows = Vec::new();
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
        for cs in 0..3 { emit(m, "RL-DROP", Some(cs as u64), &Arm::Rl(learned[cs])); }
    }
    rows
}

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
    bail_if_playing();

    if let Some(dir) = val("--golden-oracle") {
        // Golden check without the LM: only the ORACLE-WRITE arm (renamed Test), end to end. Its writes
        // come from the log, so no hidden state is needed. Its rows and weights must equal the
        // ORACLE-WRITE lines of the registered run.
        let dir = PathBuf::from(dir);
        std::fs::create_dir_all(&dir).unwrap();
        let doms = [Domain::People, Domain::Inventory];
        let train_u = build_split_v(&doms, n_train, &[40, 60, 80], 1, Split::Train, variety);
        let test_u = build_split(&doms, n_test, &[40, 60, 80], 0, Split::Test);
        let used_new: Vec<Vec<String>> = test_u.iter().map(|u| new_names(u.domain).iter().map(|s| s.to_string()).collect()).collect();
        let train_lines: Vec<Vec<String>> = train_u.iter().map(unit_lines).collect();
        let train_pg: Vec<Prep> = train_u.iter().zip(&train_lines).map(|(u, l)| prep(u, l.clone(), &orig_names(u.domain), None)).collect();
        let test_lines_ren: Vec<Vec<String>> = test_u.iter().map(renamed_lines).collect();
        let test_pg_ren: Vec<Prep> = (0..test_u.len()).map(|i| prep(&test_u[i], test_lines_ren[i].clone(), &used_new[i], None)).collect();
        let train_wo: Vec<Writes> = train_u.iter().map(log_writes).collect();
        let test_wo: Vec<Writes> = test_u.iter().map(log_writes).collect();
        let mut cem_log = std::fs::File::create(dir.join("cem_log.jsonl")).unwrap();
        let (learned, wjson) = fit_arm("ORACLE-WRITE", "ORACLE-WRITE", None, &train_pg, &train_wo, gens, pop, elite, &mut cem_log);
        std::fs::write(dir.join("weights.json"), serde_json::to_string_pretty(&wjson).unwrap()).unwrap();
        let wa = WA { arm: "ORACLE-WRITE", names: "renamed", seed: None, cem_key: "ORACLE-WRITE".into(), preps: &test_pg_ren, writes: &test_wo };
        let lines_by_unit: Vec<Vec<String>> = (0..test_u.len()).into_par_iter().map(|ui| arm_rows(ui, &test_u[ui], &wa, &learned)).collect();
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
    let train_u = build_split_v(&doms, n_train, &[40, 60, 80], 1, Split::Train, variety);
    let test_u = build_split(&doms, n_test, &[40, 60, 80], 0, Split::Test);
    assert_new_names_absent(&train_u, "Train");
    assert_new_names_absent(&test_u, "original Test");
    let used_orig: Vec<Vec<String>> = test_u.iter().map(|u| orig_names(u.domain)).collect();
    let used_new: Vec<Vec<String>> = test_u.iter().map(|u| new_names(u.domain).iter().map(|s| s.to_string()).collect()).collect();

    // ---- features. Hidden states are computed once per text and shared by both arms.
    let (mut t_hid, mut t_given, mut t_disc) = (0.0f64, 0.0f64, 0.0f64);
    let t0 = std::time::Instant::now();
    let timed = |acc: &mut f64, f: &mut dyn FnMut()| { let t = std::time::Instant::now(); f(); *acc += t.elapsed().as_secs_f64(); };
    let (mut train_g, mut train_d, mut train_vocab) = (Vec::new(), Vec::new(), Vec::new());
    let mut train_lines: Vec<Vec<String>> = Vec::new();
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
    let n_units = (train_u.len() + test_u.len()) as f64;
    eprintln!("features done: {feat_secs:.0}s total; per unit: hidden {:.2}s, GIVEN-LIST build {:.2}s, DISCOVERED build {:.2}s (Test units counted once each for hidden of both texts)", t_hid / n_units, t_given / n_units, t_disc / n_units);

    // candidate counts (Train)
    let mut cand_stats = serde_json::Map::new();
    for (arm, ds) in [("GIVEN-LIST", &train_g), ("DISCOVERED", &train_d)] {
        let mut o = serde_json::Map::new();
        for dom in doms {
            let sel: Vec<&UnitData> = ds.iter().filter(|d| d.domain == dom).collect();
            let nc: usize = sel.iter().map(|d| d.cands.len()).sum();
            let pos_c: usize = sel.iter().map(|d| d.y.iter().filter(|y| y.iter().any(|&b| b)).count()).sum();
            let pos_ca: usize = sel.iter().map(|d| d.y.iter().map(|y| y.iter().filter(|&&b| b).count()).sum::<usize>()).sum();
            let ntot_ca: usize = sel.iter().map(|d| d.cands.len() * d.n_attr).sum();
            let per = nc as f64 / sel.len().max(1) as f64;
            eprintln!("{arm} Train {}: {:.1} candidates/unit; positive candidates {:.3}% ({pos_c}/{nc}); positive (cand, attr) {:.3}%", dom.label(), per, 100.0 * pos_c as f64 / nc.max(1) as f64, 100.0 * pos_ca as f64 / ntot_ca.max(1) as f64);
            o.insert(dom.label().to_string(), serde_json::json!({"units": sel.len(), "candidates_per_unit": per, "positive_candidates": pos_c, "candidates": nc, "positive_share": pos_c as f64 / nc.max(1) as f64, "positive_cand_attr_share": pos_ca as f64 / ntot_ca.max(1) as f64}));
        }
        cand_stats.insert(arm.to_string(), serde_json::Value::Object(o));
    }

    // ---- z-score each arm with its own Train statistics (Given: also its two Test sets)
    let st_g = stats(&train_g, din);
    zscore(&mut train_g, &st_g, din); zscore(&mut test_g_ren, &st_g, din); zscore(&mut test_g_orig, &st_g, din);
    let st_d = stats(&train_d, din);
    zscore(&mut train_d, &st_d, din); zscore(&mut test_d_ren, &st_d, din);

    // ---- write policies (seeds in parallel)
    let lr = 1e-3f32;
    let t_pol = std::time::Instant::now();
    let mg: Vec<Mlp> = (0..3u64).into_par_iter().map(|s| train_policy("SUP", "GIVEN-LIST", din, s, epochs, lr, &train_g, &train_u)).collect();
    let pol_given_secs = t_pol.elapsed().as_secs_f64();
    let t_pol = std::time::Instant::now();
    let md: Vec<Mlp> = (0..3u64).into_par_iter().map(|s| train_policy("SUP", "DISCOVERED", din, s, epochs, lr, &train_d, &train_u)).collect();
    let pol_disc_secs = t_pol.elapsed().as_secs_f64();
    eprintln!("policy training wall: GIVEN-LIST {:.1}s ({:.2} s/epoch for 3 seeds), DISCOVERED {:.1}s ({:.2} s/epoch for 3 seeds)", pol_given_secs, pol_given_secs / epochs.max(1) as f64, pol_disc_secs, pol_disc_secs / epochs.max(1) as f64);

    // ---- chains / writes; then the features are no longer needed
    let wr = |ms: &[Mlp], ds: &[UnitData]| -> Vec<Vec<Writes>> { ms.iter().map(|m| ds.iter().map(|d| sup_writes(d, &m.forward(&d.x).1)).collect()).collect() };
    let (train_wg, train_wd) = (wr(&mg, &train_g), wr(&md, &train_d));
    let (test_wg_ren, test_wg_orig, test_wd_ren) = (wr(&mg, &test_g_ren), wr(&mg, &test_g_orig), wr(&md, &test_d_ren));
    drop((train_g, train_d, test_g_ren, test_g_orig, test_d_ren));

    let train_pg: Vec<Prep> = train_u.iter().zip(&train_lines).map(|(u, l)| prep(u, l.clone(), &orig_names(u.domain), None)).collect();
    let train_pd: Vec<Prep> = train_u.iter().zip(&train_lines).zip(&train_vocab).map(|((u, l), vo)| { let used = orig_names(u.domain); prep(u, l.clone(), &used, Some(&word_map(vo, &used))) }).collect();
    let test_pg_ren: Vec<Prep> = (0..test_u.len()).map(|i| prep(&test_u[i], test_lines_ren[i].clone(), &used_new[i], None)).collect();
    let test_pg_orig: Vec<Prep> = (0..test_u.len()).map(|i| prep(&test_u[i], test_lines_orig[i].clone(), &used_orig[i], None)).collect();
    let test_pd_ren: Vec<Prep> = (0..test_u.len()).map(|i| prep(&test_u[i], test_lines_ren[i].clone(), &used_new[i], Some(&word_map(&test_vocab[i], &used_new[i])))).collect();
    let train_wo: Vec<Writes> = train_u.iter().map(log_writes).collect();
    let test_wo: Vec<Writes> = test_u.iter().map(log_writes).collect();

    // ---- DISCOVERED write statistics on renamed Test, per write seed
    let mut disc_stats = Vec::new();
    for s in 0..3 {
        let (mut tw, mut non_ent, mut spur, mut hit, mut true_n, mut spur_units) = (0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
        for (ui, u) in test_u.iter().enumerate() {
            let map = word_map(&test_vocab[ui], &used_new[ui]);
            let ent_ids: HashSet<usize> = map.iter().cloned().collect();
            let truth: HashSet<(Slot, usize)> = log_writes(u).into_iter().flat_map(|(e, ws)| ws.into_iter().map(move |(sl, _)| (sl, e))).map(|(sl, e)| ((map[sl.0], sl.1), e)).collect();
            true_n += truth.len();
            let mut words: HashSet<usize> = HashSet::new();
            for (e, ws) in &test_wd_ren[s][ui] { for (sl, _) in ws {
                tw += 1;
                if !ent_ids.contains(&sl.0) { non_ent += 1; words.insert(sl.0); }
                if truth.contains(&(*sl, *e)) { hit += 1; }
            } }
            spur += words.len();
            spur_units += 1;
        }
        let st = serde_json::json!({"write_seed": s, "total_writes": tw, "writes_per_unit": tw as f64 / spur_units.max(1) as f64, "share_non_entity_writes": non_ent as f64 / tw.max(1) as f64,
            "mean_spurious_slots_per_unit": spur as f64 / spur_units.max(1) as f64, "recall": hit as f64 / true_n.max(1) as f64, "precision": hit as f64 / tw.max(1) as f64, "true_changes": true_n});
        eprintln!("DISCOVERED renamed Test, write seed {s}: {st}");
        disc_stats.push(st);
    }

    // ---- CEM on each (arm, write seed)'s Train chains
    let mut cem_log = std::fs::File::create(out.join("cem_log.jsonl")).unwrap();
    let mut learned: HashMap<String, Vec<W7>> = HashMap::new();
    let mut wjson = Vec::new();
    let mut cem_secs: BTreeMap<String, f64> = BTreeMap::new();
    let mut jobs: Vec<(String, &'static str, Option<u64>, &[Prep], &[Writes])> = vec![("ORACLE-WRITE".into(), "ORACLE-WRITE", None, &train_pg, &train_wo)];
    for s in 0..3usize { jobs.push((format!("GIVEN-LIST-S{s}"), "GIVEN-LIST", Some(s as u64), &train_pg, &train_wg[s])); }
    for s in 0..3usize { jobs.push((format!("DISCOVERED-S{s}"), "DISCOVERED", Some(s as u64), &train_pd, &train_wd[s])); }
    for (key, arm, seed, ps, ws) in &jobs {
        let t = std::time::Instant::now();
        let (per, js) = fit_arm(key, arm, *seed, ps, ws, gens, pop, elite, &mut cem_log);
        wjson.extend(js);
    *cem_secs.entry(arm.to_string()).or_default() += t.elapsed().as_secs_f64();
        learned.insert(key.clone(), per);
    }
    std::fs::write(out.join("weights.json"), serde_json::to_string_pretty(&wjson).unwrap()).unwrap();
    let cem_per_gen: BTreeMap<String, f64> = cem_secs.iter().map(|(k, s)| (k.clone(), s / ((if k == "ORACLE-WRITE" { 1 } else { 3 }) * 3 * gens).max(1) as f64)).collect();

    // ---- Test rows
    let mut was: Vec<WA> = vec![WA { arm: "ORACLE-WRITE", names: "renamed", seed: None, cem_key: "ORACLE-WRITE".into(), preps: &test_pg_ren, writes: &test_wo }];
    for s in 0..3usize {
        was.push(WA { arm: "GIVEN-LIST", names: "renamed", seed: Some(s as u64), cem_key: format!("GIVEN-LIST-S{s}"), preps: &test_pg_ren, writes: &test_wg_ren[s] });
        was.push(WA { arm: "GIVEN-LIST", names: "original", seed: Some(s as u64), cem_key: format!("GIVEN-LIST-S{s}"), preps: &test_pg_orig, writes: &test_wg_orig[s] });
        was.push(WA { arm: "DISCOVERED", names: "renamed", seed: Some(s as u64), cem_key: format!("DISCOVERED-S{s}"), preps: &test_pd_ren, writes: &test_wd_ren[s] });
    }
    let lines_by_unit: Vec<Vec<String>> = (0..test_u.len()).into_par_iter().map(|ui| {
        was.iter().flat_map(|wa| arm_rows(ui, &test_u[ui], wa, &learned[&wa.cem_key])).collect()
    }).collect();
    let mut f = std::fs::File::create(out.join("rows.jsonl")).unwrap();
    for l in lines_by_unit.iter().flatten() { writeln!(f, "{l}").unwrap(); }

    let no_past = |ps: &[Prep]| ps.iter().filter(|p| p.qs.is_empty()).count();
    let summary = serde_json::json!({
        "args": v, "n_train_units": train_u.len(), "n_test_units": test_u.len(), "variety": variety, "gens": gens, "pop": pop, "elite": elite, "epochs": epochs,
        "units_without_past_questions": {"train": no_past(&train_pg), "test": no_past(&test_pg_ren)},
        "train_candidates": cand_stats,
        "discovered_test_write_stats_renamed": disc_stats,
        "timings": {"feature_hidden_secs_per_unit": t_hid / n_units, "feature_given_build_secs_per_unit": t_given / n_units, "feature_discovered_build_secs_per_unit": t_disc / n_units,
            "feature_total_secs": feat_secs, "policy_given_secs_3seeds": pol_given_secs, "policy_discovered_secs_3seeds": pol_disc_secs,
            "policy_given_secs_per_epoch_3seeds": pol_given_secs / epochs.max(1) as f64, "policy_discovered_secs_per_epoch_3seeds": pol_disc_secs / epochs.max(1) as f64,
            "cem_secs_per_generation": cem_per_gen, "cem_secs_total": cem_secs, "wall_secs": t_all.elapsed().as_secs_f64()},
    });
    std::fs::write(out.join("summary.json"), serde_json::to_string_pretty(&summary).unwrap()).unwrap();
    eprintln!("done: wall {:.0}s", t_all.elapsed().as_secs_f32());
}
