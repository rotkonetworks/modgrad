//! JOIN-1 (docs/design/join1-one-stream.md): write policy, chains and
//! reward-trained retention on one stream. The learned write policy (SUP,
//! seeds 0/1/2, as `ep1_episodes --variety 1`) writes per-slot chains into a
//! memory of fixed size B = round(m * slots); when it overflows a drop arm
//! decides what to forget. Questions: NOW (head of chain is the last change)
//! and PAST (EP-1's). Combined score = mean(NOW rate, PAST rate) per unit.
//!
//!   MODGRAD_BACKEND=cpu join1 --out DIR [--train-episodes 100] [--test-episodes 60]
//!       [--epochs 30] [--variety 1] [--gens 40] [--pop 64] [--elite 12]
//!   join1 --self-check        (no LM)
//!
//! Outputs: rows.jsonl (one row per Test unit x write arm x m x drop arm x cem seed;
//! m = "inf" rows carry drop = "NONE"; scores are fractions in 0..1), cem_log.jsonl,
//! weights.json, summary.json.
#![allow(dead_code)]

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::Write;
use std::path::PathBuf;

use rayon::prelude::*;

use modgrad_compute::neuron::SimpleRng;
use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::FrozenLm;
use modgrad_lm_memory_bench::carried;
use modgrad_lm_memory_bench::slots::{attr_id, extract, find_word, train_policy, UnitData, N_ATTR};
use modgrad_lm_memory_bench::state_track::{build_split, build_split_v, slot_entities, Domain, Split, Unit};
use modgrad_memory::chains::{standard_keep, ChainMemory, Entry, EntryRef, KeepHeads, Oldest, Retention, Tag, View};
use modgrad_training::cem::Cem;

type Slot = (usize, usize);
type Chains = HashMap<Slot, Vec<usize>>;
/// A unit's memory: chains per slot, no payload (the event index is the entry time).
type Mem = ChainMemory<Slot, ()>;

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

// ---------------------------------------------------------------- memory simulation

const NF: usize = 7;
type W7 = [f64; NF];

/// A unit's writes in event order: (event index, [(slot, confidence)]).
type Writes = Vec<(usize, Vec<(Slot, f64)>)>;

#[derive(Clone)]
enum Arm { Fifo, Random, Sym, Rl(W7), OracleDrop }

struct Prep {
    domain: Domain,
    seed: u64,
    n_events: usize,
    lines: Vec<String>,
    qs: Vec<PastQ>,
    /// (slot, last change event) for every slot with >= 1 log change.
    now_gold: Vec<(Slot, usize)>,
    needed: HashSet<(Slot, usize)>,
    n_slots: usize,
}

fn prep(u: &Unit) -> Prep {
    let lines: Vec<String> = u.ep.chunks[1..].iter().flatten().cloned().collect();
    let h = log_history(u);
    let mut now_gold: Vec<(Slot, usize)> = h.iter().map(|(s, v)| (*s, v.last().unwrap().0)).collect();
    now_gold.sort();
    let qs = build_questions(u);
    let mut needed: HashSet<(Slot, usize)> = now_gold.iter().cloned().collect();
    for q in &qs {
        needed.insert((q.slot, q.gold));
        if let Some((rs, _)) = &q.reference { if let Some(l) = h.get(rs).and_then(|v| v.last()) { needed.insert((*rs, l.0)); } }
    }
    let (names, suf) = slot_entities(u.domain);
    Prep { domain: u.domain, seed: u.seed, n_events: u.n_events, lines, qs, now_gold, needed, n_slots: names.len() * suf.len() }
}

fn budget(m: f64, p: &Prep) -> usize { if m.is_infinite() { usize::MAX } else { (m * p.n_slots as f64).round() as usize } }

fn log_writes(u: &Unit) -> Writes {
    let mut m: BTreeMap<usize, Vec<(Slot, f64)>> = BTreeMap::new();
    for (s, v) in log_history(u) { for (e, _) in v { m.entry(e).or_default().push((s, 1.0)); } }
    m.into_iter().map(|(e, mut v)| { v.sort_by_key(|x| x.0); (e, v) }).collect()
}

fn sup_writes(d: &UnitData, z: &[f32]) -> Writes {
    let mut m: BTreeMap<usize, Vec<(Slot, f64)>> = BTreeMap::new();
    for (i, cand) in d.cands.iter().enumerate() {
        for a in 0..d.n_attr {
            let zz = z[i * N_ATTR + attr_id(d.domain, a)] as f64;
            if zz > 0.0 { m.entry(cand.event).or_default().push(((cand.entity, a), 1.0 / (1.0 + (-zz).exp()))); }
        }
    }
    m.into_iter().collect()
}

/// RANDOM drop: one uniform draw per eviction over the entries in write order.
struct RandomDrop(RefCell<SimpleRng>);
impl Retention<Slot, ()> for RandomDrop {
    fn evict(&self, view: &View<'_, Slot, ()>, _now: u64) -> EntryRef {
        let i = self.0.borrow_mut().below(view.len());
        view.iter().nth(i).expect("non-empty memory").id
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
        mem.write_batch(ws.iter().map(|(s, c)| (*s, Entry { time: *ev as u64, payload: (), confidence: *c, tag: Tag::NONE })), *ev as u64, policy);
    }
}

fn simulate(p: &Prep, writes: &Writes, b: usize, arm: &Arm) -> Mem {
    let mut mem = Mem::new(Some(b));
    match arm {
        Arm::Fifo => run_writes(&mut mem, writes, &Oldest),
        Arm::Random => run_writes(&mut mem, writes, &RandomDrop(RefCell::new(SimpleRng::new(p.seed ^ 0x101)))),
        Arm::Sym => run_writes(&mut mem, writes, &KeepHeads),
        Arm::OracleDrop => run_writes(&mut mem, writes, &OracleDrop(&p.needed)),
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
fn fit_arm(wn: &str, ps: &[Prep], ws: &[Writes], gens: usize, pop: usize, elite: usize, log: &mut std::fs::File) -> (Vec<W7>, Vec<serde_json::Value>) {
    let (mut per, mut js) = (Vec::new(), Vec::new());
    for cs in 0..3u64 {
        let w = cem(ps, ws, wn, cs, gens, pop, elite, log);
        let r = reward(ps, ws, &w);
        eprintln!("CEM {wn} seed {cs}: final {w:?} Train reward {r:.4}");
        js.push(serde_json::json!({"write": wn, "cem_seed": cs, "weights": w, "train_reward": r}));
        per.push(w);
    }
    (per, js)
}

/// Test rows (jsonl lines) of one unit under one write arm, over every m and drop arm.
fn arm_rows(ui: usize, u: &Unit, p: &Prep, wn: &str, w: &Writes, learned: &[W7]) -> Vec<String> {
    let ms: [(f64, &str); 4] = [(1.5, "1.5"), (2.0, "2"), (3.0, "3"), (f64::INFINITY, "inf")];
    let mut rows = Vec::new();
    let mut emit = |m: &(f64, &str), drop: &str, cs: Option<u64>, arm: &Arm| {
        let ent = simulate(p, w, budget(m.0, p), arm);
        let s = score(p, &ent);
        let mval = if m.0.is_infinite() { serde_json::json!("inf") } else { serde_json::json!(m.0) };
        rows.push(serde_json::json!({"unit": ui, "domain": u.domain.label(), "n_events": p.n_events, "write": wn, "m": mval, "drop": drop,
            "cem_seed": cs, "now_exact": s.now_exact, "now_n": s.now_n, "past_exact": s.past_exact, "past_n": s.past_n, "combined": s.combined(), "entries_kept": ent.len()}).to_string());
    };
    for m in &ms {
        if m.0.is_infinite() { emit(m, "NONE", None, &Arm::Fifo); continue; }
        for (dn, arm) in [("FIFO", Arm::Fifo), ("RANDOM", Arm::Random), ("SYM", Arm::Sym), ("ORACLE-DROP", Arm::OracleDrop)] { emit(m, dn, None, &arm); }
        for cs in 0..3 { emit(m, "RL-DROP", Some(cs as u64), &Arm::Rl(learned[cs])); }
    }
    rows
}

// ---------------------------------------------------------------- self-check

fn self_check() {
    // slot (0,0): events 0,3 ; slot (1,0): event 1 ; slot (2,0): events 2,5
    let build = |es: &[(Slot, usize)]| { let mut m = Mem::new(None); for &(s, ev) in es { m.write(s, Entry::new(ev as u64, ()), ev as u64, &Oldest); } m };
    let ent = build(&[((0, 0), 0), ((1, 0), 1), ((2, 0), 2), ((0, 0), 3), ((2, 0), 5)]);
    let units = build_split_v(&[Domain::People, Domain::Inventory], 3, &[40, 60, 80], 1, Split::Train, 1);
    let p0 = prep(&units[0]);
    let dropped = |m: &Mem, id: EntryRef| { let it = m.view().get(id).unwrap(); (*it.key, it.entry.time as usize, it.is_head()) };
    let (a, b, _) = dropped(&ent, Oldest.evict(&ent.view(), 5));
    assert_eq!((a, b), ((0, 0), 0), "FIFO drops the oldest");
    // SYM: oldest non-head is event 0 (slot (0,0), head is ev 3)
    let (a, b, _) = dropped(&ent, KeepHeads.evict(&ent.view(), 5));
    assert_eq!((a, b), ((0, 0), 0), "SYM drops oldest non-head");
    // SYM never drops a head while a non-head exists (random memories)
    let mut r = SimpleRng::new(7);
    for _ in 0..200 {
        let n = 2 + r.below(12);
        let mut es: Vec<(Slot, usize)> = (0..n).map(|i| ((r.below(4), r.below(2)), i * 2 + r.below(2))).collect();
        es.sort_by_key(|x| x.1);
        let e = build(&es);
        let any_non_head = e.view().iter().any(|it| !it.is_head());
        let (_, _, head) = dropped(&e, KeepHeads.evict(&e.view(), 30));
        if any_non_head { assert!(!head, "SYM dropped a head with a non-head present"); }
    }
    // all heads: drops the oldest head
    let heads = build(&[((1, 0), 2), ((0, 0), 4), ((2, 0), 9)]);
    assert_eq!(dropped(&heads, KeepHeads.evict(&heads.view(), 9)).1, 2);
    // RL: weight on feature 1 (head) keeps heads
    let mut w = [0.0; NF]; w[0] = 1.0;
    let rl = standard_keep::<Slot, ()>(w.to_vec(), |k| k.0 as u64);
    assert!(!dropped(&ent, rl.evict(&ent.view(), 5)).2);
    // m = inf: nothing dropped
    let writes: Writes = vec![(0, vec![((0, 0), 1.0), ((1, 0), 1.0)]), (1, vec![((0, 0), 1.0)]), (2, vec![((0, 0), 0.5)])];
    for arm in [Arm::Fifo, Arm::Random, Arm::Sym, Arm::OracleDrop, Arm::Rl([0.3; NF])] {
        assert_eq!(simulate(&p0, &writes, usize::MAX, &arm).len(), 4, "m=inf drops nothing");
    }
    assert_eq!(simulate(&p0, &writes, 2, &Arm::Fifo).len(), 2);
    // ORACLE-WRITE at m = inf: NOW 1.0 and PAST 1.0 on 5 Train units
    for u in units.iter().take(5) {
        let p = prep(u);
        let s = score(&p, &simulate(&p, &log_writes(u), usize::MAX, &Arm::Fifo));
        assert_eq!(s.now_exact, s.now_n, "oracle NOW");
        assert_eq!(s.past_exact, s.past_n, "oracle PAST");
        assert!(s.now_n > 0);
        println!("unit {} {}: NOW {}/{} PAST {}/{}", u.index, u.domain.label(), s.now_exact, s.now_n, s.past_exact, s.past_n);
        // ORACLE-DROP at m=1.5 never worse than FIFO here is not asserted; just runs
        let _ = score(&p, &simulate(&p, &log_writes(u), budget(1.5, &p), &Arm::OracleDrop));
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
        // Golden check without the LM: only the ORACLE-WRITE arm, end to end.
        let dir = PathBuf::from(dir);
        std::fs::create_dir_all(&dir).unwrap();
        let doms = [Domain::People, Domain::Inventory];
        let train_u = build_split_v(&doms, n_train, &[40, 60, 80], 1, Split::Train, variety);
        let test_u = build_split(&doms, n_test, &[40, 60, 80], 0, Split::Test);
        let train_p: Vec<Prep> = train_u.iter().map(prep).collect();
        let test_p: Vec<Prep> = test_u.iter().map(prep).collect();
        let train_w: Vec<Writes> = train_u.iter().map(log_writes).collect();
        let test_w: Vec<Writes> = test_u.iter().map(log_writes).collect();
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
    let train_u = build_split_v(&doms, n_train, &[40, 60, 80], 1, Split::Train, variety);
    let test_u = build_split(&doms, n_test, &[40, 60, 80], 0, Split::Test);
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

    let train_p: Vec<Prep> = train_u.iter().map(prep).collect();
    let test_p: Vec<Prep> = test_u.iter().map(prep).collect();
    // write arms: ORACLE-WRITE then SUP-S0..2
    let mut wnames = vec!["ORACLE-WRITE".to_string()];
    let mut train_w: Vec<Vec<Writes>> = vec![train_u.iter().map(log_writes).collect()];
    let mut test_w: Vec<Vec<Writes>> = vec![test_u.iter().map(log_writes).collect()];
    for (nm, m) in &models {
        wnames.push(nm.clone());
        train_w.push(train.iter().map(|d| sup_writes(d, &m.forward(&d.x).1)).collect());
        test_w.push(test.iter().map(|d| sup_writes(d, &m.forward(&d.x).1)).collect());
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

    // CEM
    let mut cem_log = std::fs::File::create(out.join("cem_log.jsonl")).unwrap();
    let t_cem = std::time::Instant::now();
    let mut learned: Vec<Vec<W7>> = Vec::new();
    let mut wjson = Vec::new();
    for (wi, wn) in wnames.iter().enumerate() {
        let (per, js) = fit_arm(wn, &train_p, &train_w[wi], gens, pop, elite, &mut cem_log);
        wjson.extend(js);
        learned.push(per);
    }
    let cem_secs = t_cem.elapsed().as_secs_f64();
    let cem_per_gen = cem_secs / (wnames.len() * 3 * gens).max(1) as f64;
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
        "units_without_past_questions": {"train": no_past(&train_p), "test": no_past(&test_p)},
        "train_entries_written_per_unit": written,
        "feature_extraction_secs_per_unit": feat_per_unit, "cem_secs_per_generation": cem_per_gen, "cem_secs_total": cem_secs,
        "wall_secs": t_all.elapsed().as_secs_f64(),
    });
    std::fs::write(out.join("summary.json"), serde_json::to_string_pretty(&summary).unwrap()).unwrap();
    eprintln!("done: features {feat_per_unit:.2} s/unit, CEM {cem_per_gen:.2} s/gen, wall {:.0}s", t_all.elapsed().as_secs_f32());
}
