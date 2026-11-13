//! KEY-1b (docs/design/key1-synaptic-addressing.md, last section): KEY-1 with the code map trained.
//! Code = kWTA(W . centred block-2 state), W 4096 x 960 trained by in-batch InfoNCE on word occurrences
//! of the Train control stream (80% of the vocabulary by FNV-1a hash; 20% held out to set tau).
//! Arms per key seed: LATENT, LATENT+BIND (gate seed = key seed), LATENT+BIND-TRUE; WORD, ORACLE-ID once.
//!
//!   MODGRAD_BACKEND=cpu key1b --out DIR [--train-episodes 100] [--test-episodes 60] [--epochs 30]
//!       [--sel-per-domain 20] [--key-steps 3000]
//!   key1b --self-check        (no LM)
//!
//! Outputs: rows.jsonl (with key_seed), selection.json, summary.json (scores are fractions in 0..1).
#![allow(dead_code)]

use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::path::PathBuf;

use rayon::prelude::*;

use modgrad_compute::neuron::SimpleRng;
use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::FrozenLm;
use modgrad_lm_memory_bench::carried;
use modgrad_lm_memory_bench::slots::{find_word, sigmoid, Mlp, N_ATTR};
use modgrad_lm_memory_bench::state_track::{build_split, build_split_v, slot_entities, Domain, Split, Unit};
use modgrad_memory::episode::{kwta, overlap, IndexProjection};

type Slot = (usize, usize);
/// (address, attribute) -> events written under it, in order.
type Chains = HashMap<(usize, usize), Vec<usize>>;

/// Block index of the hidden state (KEY-1's chosen layer; not re-selected).
const LAYER: usize = 2;
const KEY_TEMP: f32 = 0.1;
const KEY_BATCH: usize = 64;
const KEY_LR: f32 = 1e-3;
const CODE_DIM: usize = 4096;
const K: usize = 64;
const PROJ_SEED: u64 = 0x4B31;

const NEW_PEOPLE: [&str; 8] = ["Lena", "Omar", "Petra", "Hugo", "Yuki", "Dario", "Nadia", "Felix"];
const NEW_ITEMS: [&str; 12] = ["vase", "coin", "mug", "diary", "glove", "radio", "candle", "atlas", "brooch", "pencil", "clock", "teapot"];

const PEOPLE_TRAIN: [&str; 8] = ["baker", "nurse", "pilot", "tailor", "farmer", "sailor", "miller", "clerk"];
const PEOPLE_TEST: [&str; 8] = ["warden", "cobbler", "ranger", "butcher", "mason", "courier", "brewer", "plumber"];
const INV_TRAIN: [&str; 12] = ["gadget", "widget", "device", "object", "article", "relic", "token", "gizmo", "tool", "thing", "artefact", "belonging"];
const INV_TEST: [&str; 12] = ["heirloom", "keepsake", "trinket", "curio", "souvenir", "memento", "bauble", "treasure", "novelty", "specimen", "valuable", "possession"];

/// {N} = the entity's name expression (PEOPLE: the name; INVENTORY: "the <name>"), {A} = "the <alias>".
const BIND_TRAIN: [&str; 6] = [
    "{N} is also known as {A}.",
    "{N} and {A} are one and the same.",
    "{A} is another name for {N}.",
    "{N} goes by {A} too.",
    "{N} is also called {A}.",
    "Another name for {N} is {A}.",
];
const BIND_TEST: &str = "Remember: {N} is identical to {A}.";

fn new_names(d: Domain) -> Vec<String> {
    match d { Domain::People => NEW_PEOPLE.iter().map(|s| s.to_string()).collect(), Domain::Inventory => NEW_ITEMS.iter().map(|s| s.to_string()).collect(), Domain::Files => unreachable!() }
}
fn orig_names(d: Domain) -> Vec<String> { slot_entities(d).0.iter().map(|s| s.to_string()).collect() }
fn alias_list(d: Domain, split: Split) -> Vec<String> {
    let v: &[&str] = match (d, split) {
        (Domain::People, Split::Train) => &PEOPLE_TRAIN, (Domain::People, Split::Test) => &PEOPLE_TEST,
        (Domain::Inventory, Split::Train) => &INV_TRAIN, (Domain::Inventory, Split::Test) => &INV_TEST,
        _ => unreachable!(),
    };
    v.iter().map(|s| s.to_string()).collect()
}

fn bail_if_playing() { if carried::user_playing() { eprintln!("dota2 is running: stopping (rerun to redo)"); std::process::exit(3); } }

// ---------------------------------------------------------------- log, renaming (as ent1)

fn key_slot(d: Domain, key: &str) -> Option<Slot> {
    let (names, suf) = slot_entities(d);
    names.iter().enumerate().find_map(|(i, n)| suf.iter().position(|s| format!("{n}{s}") == key).map(|a| (i, a)))
}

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

/// Maximal ASCII-alphanumeric runs: (byte start, byte length).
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

fn rename_line(line: &str, from: &[String], to: &[String]) -> String {
    let mut out = String::with_capacity(line.len() + 8);
    let mut last = 0;
    for (s, l) in runs(line) {
        let w = &line[s..s + l];
        if let Some(i) = from.iter().position(|n| n == w) {
            out.push_str(&line[last..s]);
            out.push_str(&to[i]);
            last = s + l;
        }
    }
    out.push_str(&line[last..]);
    out
}

fn unit_lines(u: &Unit) -> Vec<String> { u.ep.chunks[1..].iter().flatten().cloned().collect() }
fn renamed_lines(u: &Unit) -> Vec<String> {
    let (from, to) = (orig_names(u.domain), new_names(u.domain));
    unit_lines(u).iter().map(|l| rename_line(l, &from, &to)).collect()
}

fn assert_new_names_absent(units: &[Unit], what: &str) {
    let all: Vec<String> = NEW_PEOPLE.iter().chain(NEW_ITEMS.iter()).map(|s| s.to_lowercase()).collect();
    for u in units { for line in u.ep.chunks.iter().flatten() {
        let low = line.to_lowercase();
        for n in &all { assert!(find_word(&low, n).is_none(), "new name {n} occurs in {what} line: {line}"); }
    } }
}

// ---------------------------------------------------------------- aliases and binding wordings

fn tpl_tokens(t: &str) -> Vec<String> {
    t.split_whitespace().map(|w| w.trim_matches(|c: char| !c.is_alphanumeric() && c != '{' && c != '}').to_lowercase()).collect()
}
fn trigrams(t: &str) -> HashSet<Vec<String>> {
    let tk = tpl_tokens(t);
    tk.windows(3).map(|w| w.to_vec()).collect()
}

/// Every alias is an ASCII lower-case word occurring nowhere else (whole word, case-insensitive).
fn check_aliases(train: &[Unit], test: &[Unit]) {
    let doms = [Domain::People, Domain::Inventory];
    let mut all: Vec<(String, String)> = Vec::new(); // (alias, label)
    for d in doms { for sp in [Split::Train, Split::Test] { for a in alias_list(d, sp) { all.push((a, format!("{:?}/{:?}", d, sp))); } } }
    assert_eq!(PEOPLE_TRAIN.len(), 8); assert_eq!(PEOPLE_TEST.len(), 8); assert_eq!(INV_TRAIN.len(), 12); assert_eq!(INV_TEST.len(), 12);
    for (a, l) in &all { assert!(!a.is_empty() && a.bytes().all(|b| b.is_ascii_lowercase()), "alias {a} ({l}) must be ascii lower-case letters"); }
    let set: HashSet<&String> = all.iter().map(|(a, _)| a).collect();
    assert_eq!(set.len(), all.len(), "aliases not distinct");
    assert!(PEOPLE_TEST.contains(&"warden"));
    let mut others: Vec<String> = Vec::new();
    for d in doms { others.extend(orig_names(d).iter().map(|s| s.to_lowercase())); others.extend(new_names(d).iter().map(|s| s.to_lowercase())); }
    for (a, l) in &all {
        assert!(!others.contains(a), "alias {a} ({l}) is an entity name");
        for w in BIND_TRAIN.iter().chain([&BIND_TEST]) { assert!(!tpl_tokens(w).contains(a), "alias {a} occurs in a binding wording"); }
        for u in train.iter().chain(test) {
            for line in u.ep.chunks.iter().flatten() {
                assert!(find_word(&line.to_lowercase(), a).is_none(), "alias {a} ({l}) occurs in line: {line}");
            }
            if test.iter().any(|t| std::ptr::eq(t, u)) {
                for line in renamed_lines(u) { assert!(find_word(&line.to_lowercase(), a).is_none(), "alias {a} occurs in renamed line: {line}"); }
            }
        }
    }
}

fn check_wordings() {
    let (mut name_first, mut alias_first) = (0, 0);
    for t in BIND_TRAIN.iter().chain([&BIND_TEST]) {
        assert_eq!(t.matches("{N}").count(), 1, "{t}"); assert_eq!(t.matches("{A}").count(), 1, "{t}");
    }
    for t in &BIND_TRAIN { if t.find("{N}").unwrap() < t.find("{A}").unwrap() { name_first += 1; } else { alias_first += 1; } }
    assert!(name_first >= 4 && alias_first >= 1, "name first {name_first}, alias first {alias_first}");
    let test_g = trigrams(BIND_TEST);
    for t in &BIND_TRAIN {
        let sh: Vec<_> = trigrams(t).intersection(&test_g).cloned().collect();
        assert!(sh.is_empty(), "Test wording shares a 3-word run with Train wording {t}: {sh:?}");
    }
    let mut seen = HashSet::new();
    for t in &BIND_TRAIN { assert!(seen.insert(*t)); }
}

// ---------------------------------------------------------------- streams

/// One mention: true entity, byte span of the mention WORD (name or alias noun), whether it is the alias.
#[derive(Clone, Debug, PartialEq)]
struct M { ent: usize, s: usize, len: usize, alias: bool }

struct SLine { text: String, ments: Vec<M>, bind: bool }

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum QKind { Now, Previous, AtSame, AtOther }

#[derive(Clone)]
enum Party { Person(usize), Container(String) }

/// A question, independent of the stream it is rendered in.
#[derive(Clone)]
struct Qd { kind: QKind, tgt: Slot, reference: Option<(Slot, Party)>, cur: String, gold: usize }

struct Stream {
    dom: Domain,
    names: Vec<String>,
    aliases: Vec<String>,
    /// Binding lines first, then the unit's event lines.
    lines: Vec<SLine>,
    n_bind: usize,
    ev_low: Vec<String>,
    qd: Vec<Qd>,
    qtext: Vec<String>,
    qm: Vec<(M, Option<M>)>,
    /// Per event: (entity, attribute, index of the entity's first mention in the line).
    wr: Vec<Vec<(usize, usize, usize)>>,
    skipped: usize,
    n_writes: usize,
}

/// Renders `line` with `names`; each mention (left to right) is replaced by its alias when `sub()` says so.
fn render_line(line: &str, d: Domain, names: &[String], aliases: &[String], sub: &mut dyn FnMut() -> bool) -> (String, Vec<M>) {
    let mut out = String::with_capacity(line.len() + 16);
    let mut last = 0;
    let mut ments = Vec::new();
    for (s, l) in runs(line) {
        let w = &line[s..s + l];
        let Some(i) = names.iter().position(|n| n == w) else { continue };
        out.push_str(&line[last..s]);
        last = s + l;
        if sub() {
            if d == Domain::People { out.push_str(if out.is_empty() { "The " } else { "the " }); }
            ments.push(M { ent: i, s: out.len(), len: aliases[i].len(), alias: true });
            out.push_str(&aliases[i]);
        } else {
            ments.push(M { ent: i, s: out.len(), len: l, alias: false });
            out.push_str(w);
        }
    }
    out.push_str(&line[last..]);
    (out, ments)
}

fn render_bind(d: Domain, tpl: &str, name: &str, alias: &str, ent: usize) -> (String, Vec<M>) {
    let mut out = String::new();
    let mut ments = Vec::new();
    let mut rest = tpl;
    while let Some(p) = rest.find('{') {
        out.push_str(&rest[..p]);
        let is_alias = &rest[p..p + 3] == "{A}";
        rest = &rest[p + 3..];
        let word = if is_alias { alias } else { name };
        if is_alias || d == Domain::Inventory { out.push_str(if out.is_empty() { "The " } else { "the " }); }
        ments.push(M { ent, s: out.len(), len: word.len(), alias: is_alias });
        out.push_str(word);
    }
    out.push_str(rest);
    (out, ments)
}

/// Question descriptors: PAST (as ent1's `build_questions`) then NOW, in the order the RNG draws are made.
fn build_qd(u: &Unit) -> Vec<Qd> {
    let (names, _) = slot_entities(u.domain);
    let h = log_history(u);
    let (mut prev, mut same, mut other) = (Vec::new(), Vec::new(), Vec::new());
    let n_attr = if u.domain == Domain::People { 2 } else { 1 };
    for e in 0..names.len() { for a in 0..n_attr {
        let Some(c) = h.get(&(e, a)) else { continue };
        if c.len() < 2 { continue; }
        prev.push(Qd { kind: QKind::Previous, tgt: (e, a), reference: None, cur: c[c.len() - 1].1.clone(), gold: c[c.len() - 2].0 });
    } }
    if u.domain == Domain::People {
        for p in 0..names.len() {
            let Some((r, q)) = h.get(&(p, 1)).and_then(|c| c.last()).cloned() else { continue };
            let qi = names.iter().position(|n| *n == q).expect("manager is a person");
            if let Some(g) = last_before(&h, (p, 0), r) {
                same.push(Qd { kind: QKind::AtSame, tgt: (p, 0), reference: Some(((p, 1), Party::Person(qi))), cur: String::new(), gold: g });
            }
            for ri in 0..names.len() {
                if ri == p || ri == qi { continue; }
                if let Some(g) = last_before(&h, (ri, 0), r) {
                    other.push(Qd { kind: QKind::AtOther, tgt: (ri, 0), reference: Some(((p, 1), Party::Person(qi))), cur: String::new(), gold: g });
                }
            }
        }
    } else {
        for a in 0..names.len() {
            let Some((r, t)) = h.get(&(a, 0)).and_then(|c| c.last()).cloned() else { continue };
            if t.starts_with("nowhere") { continue; }
            for b in 0..names.len() {
                if b == a { continue; }
                if let Some(g) = last_before(&h, (b, 0), r) {
                    other.push(Qd { kind: QKind::AtOther, tgt: (b, 0), reference: Some(((a, 0), Party::Container(t.clone()))), cur: String::new(), gold: g });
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
    let mut now: Vec<(Slot, usize)> = h.iter().map(|(s, v)| (*s, v.last().unwrap().0)).collect();
    now.sort();
    for (s, g) in now { out.push(Qd { kind: QKind::Now, tgt: s, reference: None, cur: String::new(), gold: g }); }
    out
}

fn push_m(out: &mut String, d: Domain, ent: usize, alias: bool, names: &[String], aliases: &[String]) -> M {
    if alias || d == Domain::Inventory { out.push_str("the "); }
    let s = out.len();
    let w = if alias { &aliases[ent] } else { &names[ent] };
    out.push_str(w);
    M { ent, s, len: w.len(), alias }
}

/// Question text in the stream's names; the target's mention is the alias when `alias_tgt`; the
/// reference entity (AT-TIME) is always addressed through its name. Returns (text, target mention, reference mention).
fn render_q(d: Domain, q: &Qd, names: &[String], aliases: &[String], alias_tgt: bool) -> (String, M, Option<M>) {
    let mut o = String::new();
    let (t, r);
    match q.kind {
        QKind::Now => {
            o.push_str(if d == Domain::People && q.tgt.1 == 1 { "Who manages " } else { "Where is " });
            t = push_m(&mut o, d, q.tgt.0, alias_tgt, names, aliases);
            o.push_str(" now?");
            r = None;
        }
        QKind::Previous => {
            let orig = slot_entities(d).0;
            if d == Domain::People {
                o.push_str(if q.tgt.1 == 0 { "Where was " } else { "Who managed " });
                t = push_m(&mut o, d, q.tgt.0, alias_tgt, names, aliases);
                o.push_str(" before ");
                if q.tgt.1 == 0 { o.push_str(&q.cur); } else { o.push_str(&names[orig.iter().position(|n| *n == q.cur).expect("manager is a person")]); }
                o.push('?');
            } else {
                o.push_str("Where was ");
                t = push_m(&mut o, d, q.tgt.0, alias_tgt, names, aliases);
                if q.cur.starts_with("nowhere") { o.push_str(" before it was thrown away?"); } else { o.push_str(" before "); o.push_str(&q.cur); o.push('?'); }
            }
            r = None;
        }
        QKind::AtSame | QKind::AtOther => {
            let ((re, _), party) = q.reference.as_ref().unwrap();
            o.push_str("Where was ");
            t = push_m(&mut o, d, q.tgt.0, alias_tgt, names, aliases);
            match party {
                Party::Person(qi) => {
                    o.push_str(" when "); o.push_str(&names[*qi]); o.push_str(" became ");
                    r = Some(push_m(&mut o, d, *re, false, names, aliases));
                    o.push_str("'s manager?");
                }
                Party::Container(c) => {
                    o.push_str(" when ");
                    r = Some(push_m(&mut o, d, *re, false, names, aliases));
                    o.push_str(" was moved to "); o.push_str(c); o.push('?');
                }
            }
        }
    }
    (o, t, r)
}

/// Build one stream of a unit. `renamed`: Test (new entity names). `alias`: binding lines + substitution.
fn build_stream(u: &Unit, split: Split, renamed: bool, alias: bool) -> Stream {
    let d = u.domain;
    let names = if renamed { new_names(d) } else { orig_names(d) };
    let aliases = alias_list(d, split);
    let src = if renamed { renamed_lines(u) } else { unit_lines(u) };
    let mut lines = Vec::new();
    let mut n_bind = 0;
    if alias {
        let mut brng = SimpleRng::new(u.seed ^ 0xB14D);
        for i in 0..names.len() {
            let tpl = if split == Split::Train { BIND_TRAIN[brng.below(BIND_TRAIN.len())] } else { BIND_TEST };
            let (text, ments) = render_bind(d, tpl, &names[i], &aliases[i], i);
            lines.push(SLine { text, ments, bind: true });
        }
        n_bind = lines.len();
    }
    let mut srng = SimpleRng::new(u.seed ^ 0xA11A5);
    for l in &src {
        let (text, ments) = if alias { render_line(l, d, &names, &aliases, &mut || srng.next_f32() < 0.5) } else { render_line(l, d, &names, &aliases, &mut || false) };
        lines.push(SLine { text, ments, bind: false });
    }
    let ev_low: Vec<String> = lines[n_bind..].iter().map(|l| l.text.to_lowercase()).collect();
    let qd = build_qd(u);
    let mut qrng = SimpleRng::new(u.seed ^ 0x0A5C);
    let (mut qtext, mut qm) = (Vec::new(), Vec::new());
    for q in &qd {
        let sub = alias && qrng.next_f32() < 0.5;
        let (t, tm, rm) = render_q(d, q, &names, &aliases, sub);
        qtext.push(t); qm.push((tm, rm));
    }
    let mut ws: Vec<(usize, Slot)> = log_history(u).into_iter().flat_map(|(s, v)| v.into_iter().map(move |(e, _)| (e, s))).collect();
    ws.sort();
    let mut wr = vec![Vec::new(); src.len()];
    let (mut skipped, mut n_writes) = (0, 0);
    for (ev, (ent, attr)) in ws {
        n_writes += 1;
        match lines[n_bind + ev].ments.iter().position(|m| m.ent == ent) {
            Some(mi) => wr[ev].push((ent, attr, mi)),
            None => skipped += 1,
        }
    }
    Stream { dom: d, names, aliases, lines, n_bind, ev_low, qd, qtext, qm, wr, skipped, n_writes }
}

fn party_hits(st: &Stream, p: &Party, ev: usize) -> bool {
    let l = &st.ev_low[ev];
    match p {
        Party::Person(i) => find_word(l, &st.names[*i].to_lowercase()).is_some() || find_word(l, &st.aliases[*i]).is_some(),
        Party::Container(s) => l.contains(&s.to_lowercase()),
    }
}

/// The answer from chains; `tgt` / `rf` are the addresses the target / reference mentions resolved to.
fn answer(c: &Chains, st: &Stream, q: &Qd, tgt: Option<usize>, rf: Option<usize>) -> Option<usize> {
    match q.kind {
        QKind::Now => c.get(&(tgt?, q.tgt.1))?.last().copied(),
        QKind::Previous => { let ch = c.get(&(tgt?, q.tgt.1))?; if ch.len() < 2 { None } else { Some(ch[ch.len() - 2]) } }
        _ => {
            let (rs, party) = q.reference.as_ref()?;
            let t = *c.get(&(rf?, rs.1))?.iter().rev().find(|&&e| party_hits(st, party, e))?;
            c.get(&(tgt?, q.tgt.1))?.iter().rev().find(|&&e| e < t).copied()
        }
    }
}

// ---------------------------------------------------------------- the matrix memory

/// Addresses (code of the first mention opened under each) and the association matrix A (4096 x 4096,
/// rows allocated on first use).
struct Latent { tau: usize, addrs: Vec<Vec<u32>>, rows: Vec<Option<Vec<f32>>> }

impl Latent {
    fn new(tau: usize) -> Self { Self { tau, addrs: Vec::new(), rows: (0..CODE_DIM).map(|_| None).collect() } }
    /// A += a b^T + b a^T
    fn bind(&mut self, a: &[u32], b: &[u32]) {
        for (x, y) in [(a, b), (b, a)] {
            for &i in x {
                let row = self.rows[i as usize].get_or_insert_with(|| vec![0.0; CODE_DIM]);
                for &j in y { row[j as usize] += 1.0; }
            }
        }
    }
    /// kWTA(A c): the (up to) 64 largest strictly positive entries, ties to the lower index; None if A c = 0.
    fn read(&self, c: &[u32]) -> Option<Vec<u32>> {
        let mut out = vec![0.0f32; CODE_DIM];
        for &i in c { if let Some(r) = &self.rows[i as usize] { for (o, v) in out.iter_mut().zip(r) { *o += v; } } }
        let mut idx: Vec<u32> = (0..CODE_DIM as u32).filter(|&j| out[j as usize] > 0.0).collect();
        if idx.is_empty() { return None; }
        idx.sort_by(|&a, &b| out[b as usize].total_cmp(&out[a as usize]).then(a.cmp(&b)));
        idx.truncate(K);
        idx.sort_unstable();
        Some(idx)
    }
    /// The address with the highest overlap, if >= tau (ties to the earlier address).
    fn best(&self, c: &[u32]) -> Option<usize> {
        let mut best: Option<(usize, usize)> = None;
        for (i, a) in self.addrs.iter().enumerate() {
            let o = overlap(a, c);
            if o >= self.tau && best.map_or(true, |(_, bo)| o > bo) { best = Some((i, o)); }
        }
        best.map(|(i, _)| i)
    }
    fn resolve(&self, c: &[u32]) -> Option<usize> {
        self.best(c).or_else(|| self.read(c).and_then(|r| self.best(&r)))
    }
    fn resolve_or_open(&mut self, c: &[u32]) -> usize {
        if let Some(i) = self.resolve(c) { return i; }
        self.addrs.push(c.to_vec());
        self.addrs.len() - 1
    }
}

// ---------------------------------------------------------------- arms

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Arm { Oracle, Word, Latent, Bind(usize), BindTrue }
impl Arm {
    fn label(self) -> &'static str { match self { Arm::Oracle => "ORACLE-ID", Arm::Word => "WORD", Arm::Latent => "LATENT", Arm::Bind(_) => "LATENT+BIND", Arm::BindTrue => "LATENT+BIND-TRUE" } }
    fn seed(self) -> Option<usize> { if let Arm::Bind(s) = self { Some(s) } else { None } }
}

/// Everything an arm needs from the language model: codes of every mention, and the learned gate's decisions.
struct Coded {
    /// [line][mention] -> code
    mcode: Vec<Vec<Vec<u32>>>,
    /// per question: (target code, reference code)
    qcode: Vec<(Vec<u32>, Option<Vec<u32>>)>,
    /// [seed][line] -> ordered mention-index pairs the gate binds
    gate: Vec<Vec<Vec<(usize, usize)>>>,
}

#[derive(Default, Clone, Debug)]
struct Out { now_exact: usize, now_n: usize, past_exact: usize, past_n: usize, addrs: usize, true_ents: usize, false_merges: usize, splits: usize }
impl Out {
    fn combined(&self) -> f64 {
        let now = self.now_exact as f64 / self.now_n.max(1) as f64;
        if self.past_n == 0 { return now; }
        0.5 * (now + self.past_exact as f64 / self.past_n as f64)
    }
}

fn run_arm(st: &Stream, coded: Option<&Coded>, arm: Arm, tau: usize) -> Out {
    let mut chains: Chains = HashMap::new();
    let mut lat = Latent::new(tau);
    let mut words: HashMap<String, usize> = HashMap::new();
    let mut recs: Vec<(usize, usize)> = Vec::new(); // (address, true entity) of each written mention
    let latent = matches!(arm, Arm::Latent | Arm::Bind(_) | Arm::BindTrue);
    for (li, line) in st.lines.iter().enumerate() {
        match arm {
            Arm::Bind(s) => { for &(i, j) in &coded.unwrap().gate[s][li] { let mc = &coded.unwrap().mcode[li]; lat.bind(&mc[i], &mc[j]); } }
            Arm::BindTrue => if line.bind { let mc = &coded.unwrap().mcode[li]; lat.bind(&mc[0], &mc[1]); },
            _ => {}
        }
        if li < st.n_bind { continue; }
        let ev = li - st.n_bind;
        for &(ent, attr, mi) in &st.wr[ev] {
            let m = &line.ments[mi];
            let addr = match arm {
                Arm::Oracle => ent,
                Arm::Word => { let w = line.text[m.s..m.s + m.len].to_lowercase(); let n = words.len(); *words.entry(w).or_insert(n) }
                _ => lat.resolve_or_open(&coded.unwrap().mcode[li][mi]),
            };
            chains.entry((addr, attr)).or_default().push(ev);
            recs.push((addr, ent));
        }
    }
    let mut out = Out::default();
    for (qi, q) in st.qd.iter().enumerate() {
        let (tm, rm) = &st.qm[qi];
        let text = &st.qtext[qi];
        let look = |m: &M, code: Option<&Vec<u32>>| -> Option<usize> {
            match arm {
                Arm::Oracle => Some(m.ent),
                Arm::Word => words.get(&text[m.s..m.s + m.len].to_lowercase()).copied(),
                _ => lat.resolve(code.unwrap()),
            }
        };
        let (tc, rc) = match coded { Some(c) => (Some(&c.qcode[qi].0), c.qcode[qi].1.as_ref()), None => (None, None) };
        debug_assert!(!latent || tc.is_some());
        let tgt = look(tm, tc);
        let rf = rm.as_ref().and_then(|m| look(m, rc));
        let ok = answer(&chains, st, q, tgt, rf) == Some(q.gold);
        if q.kind == QKind::Now { out.now_n += 1; out.now_exact += ok as usize; } else { out.past_n += 1; out.past_exact += ok as usize; }
    }
    let mut by_addr: HashMap<usize, HashSet<usize>> = HashMap::new();
    let mut by_ent: HashMap<usize, HashSet<usize>> = HashMap::new();
    for &(a, e) in &recs { by_addr.entry(a).or_default().insert(e); by_ent.entry(e).or_default().insert(a); }
    out.addrs = by_addr.len();
    out.true_ents = by_ent.len();
    out.false_merges = by_addr.values().filter(|s| s.len() >= 2).count();
    out.splits = by_ent.values().map(|s| s.len() - 1).sum();
    out
}

// ---------------------------------------------------------------- hidden states

static HID_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static HID_TEXTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Per text: mean hidden state of each span (block `layer`, text encoded alone), and the last-token state.
fn states(lm: &FrozenLm, texts: &[&str], spans: &[Vec<(usize, usize)>], layer: usize, dim: usize, want_end: bool) -> (Vec<Vec<Vec<f32>>>, Vec<Vec<f32>>) {
    if texts.is_empty() { return (Vec::new(), Vec::new()); }
    let t0 = std::time::Instant::now();
    let toks: Vec<Vec<u32>> = texts.iter().map(|t| lm.encode(t)).collect();
    let hid = lm.token_hidden_packed(&toks, layer);
    let (mut ms, mut ends) = (Vec::new(), Vec::new());
    for (i, text) in texts.iter().enumerate() {
        let (t, h) = (toks[i].len(), &hid[i]);
        let mut per = Vec::new();
        for &(s, l) in &spans[i] {
            let a = lm.encode(&text[..s]).len().min(t - 1);
            let b = lm.encode(&text[..s + l]).len().clamp(a + 1, t);
            let mut f = vec![0.0f32; dim];
            for k in a..b { for j in 0..dim { f[j] += h[k * dim + j] / (b - a) as f32; } }
            per.push(f);
        }
        ms.push(per);
        if want_end { ends.push(h[(t - 1) * dim..t * dim].to_vec()); }
    }
    HID_NS.fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    HID_TEXTS.fetch_add(texts.len() as u64, std::sync::atomic::Ordering::Relaxed);
    (ms, ends)
}

/// The fixed (KEY-1) code, for the comparison only.
fn fixed_code(proj: &IndexProjection, st: &[f32], mean: &[f32]) -> Vec<u32> {
    let x: Vec<f32> = st.iter().zip(mean).map(|(a, b)| a - b).collect();
    proj.code(&x, K)
}

/// kWTA(W (st - mean), k); W is dout x din row-major.
fn learned_code(w: &[f32], din: usize, dout: usize, st: &[f32], mean: &[f32], k: usize) -> Vec<u32> {
    let x: Vec<f32> = st.iter().zip(mean).map(|(a, b)| a - b).collect();
    let z: Vec<f32> = (0..dout).map(|j| dot(&w[j * din..(j + 1) * din], &x)).collect();
    kwta(&z, k)
}

fn line_spans(st: &Stream) -> Vec<Vec<(usize, usize)>> { st.lines.iter().map(|l| l.ments.iter().map(|m| (m.s, m.len)).collect()).collect() }

// ---------------------------------------------------------------- selection (Train, control stream)

struct Sel { auroc: f64, tau: usize, ba: f64, tpr: f64, tnr: f64, n_pos: u64, n_neg: u64 }

/// Within-unit pairs of mention codes: same lower-cased word (positive) against different word.
fn select_tau(units: &[Vec<(String, Vec<u32>)>]) -> Sel {
    let (mut pos, mut neg) = ([0u64; K + 1], [0u64; K + 1]);
    for u in units {
        for i in 0..u.len() { for j in i + 1..u.len() {
            let o = overlap(&u[i].1, &u[j].1);
            if u[i].0 == u[j].0 { pos[o] += 1; } else { neg[o] += 1; }
        } }
    }
    let (p, n): (u64, u64) = (pos.iter().sum(), neg.iter().sum());
    if p == 0 || n == 0 { return Sel { auroc: 0.5, tau: 1, ba: 0.5, tpr: 0.0, tnr: 0.0, n_pos: p, n_neg: n }; }
    let (mut below, mut wins) = (0u64, 0.0f64);
    for k in 0..=K { wins += pos[k] as f64 * (below as f64 + 0.5 * neg[k] as f64); below += neg[k]; }
    let auroc = wins / (p as f64 * n as f64);
    let (mut best, mut best_t) = (-1.0f64, 1usize);
    let (mut btpr, mut btnr) = (0.0, 0.0);
    for tau in 1..=K {
        let tpr = pos[tau..].iter().sum::<u64>() as f64 / p as f64;
        let tnr = neg[..tau].iter().sum::<u64>() as f64 / n as f64;
        let ba = 0.5 * (tpr + tnr);
        if ba > best + 1e-12 { best = ba; best_t = tau; btpr = tpr; btnr = tnr; }
    }
    Sel { auroc, tau: best_t, ba: best, tpr: btpr, tnr: btnr, n_pos: p, n_neg: n }
}

// ---------------------------------------------------------------- the bind gate

struct GateData { x: Vec<f32>, y: Vec<bool> }
struct Zs { mu: Vec<f64>, sd: Vec<f64>, floor: f64 }

fn pairs_of(n: usize) -> Vec<(usize, usize)> { (0..n).flat_map(|i| (0..n).filter(move |&j| j != i).map(move |j| (i, j))).collect() }

fn zstats(data: &[GateData], din: usize) -> Zs {
    let n: f64 = data.iter().map(|d| d.y.len() as f64).sum::<f64>().max(1.0);
    let (mut mu, mut sd) = (vec![0.0f64; din], vec![0.0f64; din]);
    for d in data { for r in d.x.chunks_exact(din) { for j in 0..din { mu[j] += r[j] as f64; sd[j] += (r[j] as f64).powi(2); } } }
    for j in 0..din { mu[j] /= n; sd[j] = (sd[j] / n - mu[j] * mu[j]).max(0.0).sqrt(); }
    let floor = 1e-3 * sd.iter().cloned().fold(0.0, f64::max);
    Zs { mu, sd, floor }
}
fn zapply(x: &mut [f32], z: &Zs, din: usize) {
    for r in x.chunks_exact_mut(din) { for j in 0..din { r[j] = ((r[j] as f64 - z.mu[j]) / z.sd[j].max(z.floor)) as f32; } }
}

fn train_gate(data: &[GateData], din: usize, seed: u64, epochs: usize, lr: f32) -> Mlp {
    let n_pos: usize = data.iter().map(|d| d.y.iter().filter(|&&b| b).count()).sum();
    let n_neg: usize = data.iter().map(|d| d.y.iter().filter(|&&b| !b).count()).sum();
    let w_pos = n_neg as f32 / n_pos.max(1) as f32;
    let mut m = Mlp::new(din, seed);
    let mut order: Vec<usize> = (0..data.len()).collect();
    let mut rng = SimpleRng::new(seed + 77);
    for ep in 0..epochs {
        for i in (1..order.len()).rev() { let j = rng.below(i + 1); order.swap(i, j); }
        let mut tot = 0.0f64;
        for &ui in &order {
            let d = &data[ui];
            if d.y.is_empty() { continue; }
            let (pre, z) = m.forward(&d.x);
            let w: Vec<f32> = d.y.iter().map(|&b| if b { w_pos } else { 1.0 }).collect();
            let k: f32 = w.iter().sum();
            let mut dz = vec![0.0f32; z.len()];
            for i in 0..d.y.len() {
                let p = sigmoid(z[i * N_ATTR]);
                let y = if d.y[i] { 1.0 } else { 0.0 };
                tot -= (w[i] * (if d.y[i] { p } else { 1.0 - p }).max(1e-9).ln()) as f64 / k as f64;
                dz[i * N_ATTR] = w[i] * (p - y) / k;
            }
            m.step(&d.x, &pre, &dz, lr);
        }
        if ep % 5 == 4 || ep + 1 == epochs { eprintln!("gate s{seed} epoch {} mean weighted loss {:.4}", ep + 1, tot / data.len().max(1) as f64); }
    }
    m
}

fn gate_probs(m: &Mlp, x: &[f32]) -> Vec<f32> {
    if x.is_empty() { return Vec::new(); }
    let (_, z) = m.forward(x);
    (0..x.len() / m.din).map(|i| sigmoid(z[i * N_ATTR])).collect()
}

#[derive(Default, Clone, Copy)]
struct Pr { tp: u64, fp: u64, fn_: u64, tn: u64 }
impl Pr {
    fn add(&mut self, pred: bool, y: bool) { match (pred, y) { (true, true) => self.tp += 1, (true, false) => self.fp += 1, (false, true) => self.fn_ += 1, _ => self.tn += 1 } }
    fn json(&self) -> serde_json::Value {
        serde_json::json!({"tp": self.tp, "fp": self.fp, "fn": self.fn_, "tn": self.tn,
            "precision": self.tp as f64 / (self.tp + self.fp).max(1) as f64, "recall": self.tp as f64 / (self.tp + self.fn_).max(1) as f64})
    }
}

/// Gate features of every ordered pair of distinct mentions of every line: rows [state a, state b, line end].
fn gate_rows(st: &Stream, ms: &[Vec<Vec<f32>>], ends: &[Vec<f32>], dim: usize) -> (Vec<f32>, Vec<bool>, Vec<(usize, usize, usize)>) {
    let (mut x, mut y, mut idx) = (Vec::new(), Vec::new(), Vec::new());
    for (li, line) in st.lines.iter().enumerate() {
        for (i, j) in pairs_of(line.ments.len()) {
            x.extend_from_slice(&ms[li][i]); x.extend_from_slice(&ms[li][j]); x.extend_from_slice(&ends[li]);
            y.push(line.bind);
            idx.push((li, i, j));
        }
    }
    let _ = dim;
    (x, y, idx)
}

// ---------------------------------------------------------------- self-check

fn rand_code(r: &mut SimpleRng) -> Vec<u32> {
    let mut s = HashSet::new();
    while s.len() < K { s.insert(r.below(CODE_DIM) as u32); }
    let mut v: Vec<u32> = s.into_iter().collect();
    v.sort_unstable();
    v
}

fn self_check() {
    let doms = [Domain::People, Domain::Inventory];
    let train = build_split_v(&doms, 20, &[40, 60, 80], 1, Split::Train, 1);
    let test = build_split(&doms, 10, &[40, 60, 80], 0, Split::Test);
    assert_new_names_absent(&train, "Train");
    assert_new_names_absent(&test, "original Test");
    check_aliases(&train, &test);
    check_wordings();
    println!("alias lists and binding wordings OK");
    for d in doms { println!("  {:?} Train aliases {:?}", d, alias_list(d, Split::Train)); println!("  {:?} Test aliases {:?}", d, alias_list(d, Split::Test)); }
    for t in &BIND_TRAIN { println!("  Train wording: {t}"); }
    println!("  Test wording: {BIND_TEST}");

    // ---- streams on 5 units per domain, Train (original names) and Test (renamed)
    let pick: Vec<(&Unit, Split, bool)> = doms.iter().flat_map(|&d| {
        train.iter().filter(move |u| u.domain == d).take(5).map(|u| (u, Split::Train, false))
            .chain(test.iter().filter(move |u| u.domain == d).take(5).map(|u| (u, Split::Test, true)))
    }).collect();
    let (mut n_ment, mut n_alias, mut skipped, mut writes) = (0usize, 0usize, 0usize, 0usize);
    for (u, split, renamed) in &pick {
        let (changes0, values0) = (u.ep.changes.clone(), u.ep.change_values.clone());
        let al = build_stream(u, *split, *renamed, true);
        let co = build_stream(u, *split, *renamed, false);
        assert!(u.ep.changes == changes0 && u.ep.change_values == values0, "log changed");
        let src = if *renamed { renamed_lines(u) } else { unit_lines(u) };
        assert_eq!(al.lines.len(), al.n_bind + src.len());
        assert_eq!(al.n_bind, al.names.len());
        assert_eq!(co.n_bind, 0);
        // control: no substitution, text unchanged, mentions are the names
        for (l, s) in co.lines.iter().zip(&src) {
            assert_eq!(&l.text, s);
            for m in &l.ments { assert!(!m.alias); assert_eq!(&l.text[m.s..m.s + m.len], co.names[m.ent]); }
        }
        // alias stream: bookkeeping, reconstruction of the original line
        for (li, l) in al.lines.iter().enumerate() {
            let mut prev_end = 0;
            for m in &l.ments {
                let w = &l.text[m.s..m.s + m.len];
                assert_eq!(w, if m.alias { &al.aliases[m.ent] } else { &al.names[m.ent] }, "span word in {:?}", l.text);
                assert!(m.s >= prev_end, "mentions left to right");
                prev_end = m.s + m.len;
                n_ment += (li >= al.n_bind) as usize; n_alias += (li >= al.n_bind && m.alias) as usize;
            }
            if li < al.n_bind {
                assert!(l.bind && l.ments.len() == 2);
                assert_eq!(l.text.matches(&al.aliases[l.ments[0].ent]).count() + l.text.matches(&al.aliases[l.ments[1].ent]).count() >= 1, true);
                let (nm, am) = if l.ments[0].alias { (&l.ments[1], &l.ments[0]) } else { (&l.ments[0], &l.ments[1]) };
                assert!(!nm.alias && am.alias && nm.ent == am.ent && nm.ent == li);
                assert!(l.text.contains(&format!("the {}", al.aliases[am.ent])) || l.text.contains(&format!("The {}", al.aliases[am.ent])));
                assert_eq!(l.text.to_lowercase().matches(&format!("the {}", al.aliases[am.ent])).count(), 1);
                assert_eq!(find_word(&l.text.to_lowercase(), &al.names[nm.ent].to_lowercase()).is_some(), true);
            } else {
                let mut rec = l.text.clone();
                for m in l.ments.iter().rev().filter(|m| m.alias) {
                    let (a, b) = if al.dom == Domain::People { (m.s - 4, m.s + m.len) } else { (m.s, m.s + m.len) };
                    if al.dom == Domain::People { assert!(rec[a..m.s].eq_ignore_ascii_case("the ")); }
                    rec.replace_range(a..b, &al.names[m.ent]);
                }
                assert_eq!(rec, src[li - al.n_bind], "alias substitution does not reconstruct the original line");
            }
        }
        // questions: spans hold the mention words
        for (qi, (tm, rm)) in al.qm.iter().enumerate() {
            let t = &al.qtext[qi];
            assert_eq!(&t[tm.s..tm.s + tm.len], if tm.alias { &al.aliases[tm.ent] } else { &al.names[tm.ent] });
            if let Some(r) = rm { assert!(!r.alias); assert_eq!(&t[r.s..r.s + r.len], al.names[r.ent]); }
            assert_eq!(tm.ent, al.qd[qi].tgt.0);
        }
        for (qi, (tm, _)) in co.qm.iter().enumerate() { assert!(!tm.alias); let _ = qi; }
        assert_eq!(al.qd.len(), co.qd.len());
        skipped += al.skipped; writes += al.n_writes;
        assert_eq!(al.skipped, co.skipped);
        // ORACLE-ID on both streams
        for st in [&al, &co] {
            let o = run_arm(st, None, Arm::Oracle, 0);
            assert!(o.now_n > 0);
            assert_eq!((o.now_exact, o.past_exact), (o.now_n, o.past_n), "ORACLE-ID {:?} unit {} {:?}: {:?}", u.domain, u.index, st.n_bind, o);
            assert_eq!((o.false_merges, o.splits), (0, 0));
        }
        let w = run_arm(&co, None, Arm::Word, 0);
        assert_eq!((w.now_exact, w.past_exact), (w.now_n, w.past_n), "WORD on control: {:?}", w);
        let wa = run_arm(&al, None, Arm::Word, 0);
        println!("unit {} {:?} {:?}: ORACLE 1.0/1.0 both streams (NOW {} PAST {}) | WORD control 1.0/1.0 | WORD alias NOW {}/{} PAST {}/{} (addresses {} vs entities {}, splits {})",
            u.index, u.domain, split, w.now_n, w.past_n, wa.now_exact, wa.now_n, wa.past_exact, wa.past_n, wa.addrs, wa.true_ents, wa.splits);
    }
    println!("mentions in alias-stream event lines: {n_ment}, aliased {n_alias} ({:.1}%); writes {writes}, skipped (no mention in the line) {skipped}", 100.0 * n_alias as f64 / n_ment.max(1) as f64);

    // ---- the matrix: bind a, b among 12 other pairs; kWTA(A a) overlaps b by >= 60
    let mut r = SimpleRng::new(99);
    let mut lat = Latent::new(20);
    let (a, b) = (rand_code(&mut r), rand_code(&mut r));
    for _ in 0..12 { let (x, y) = (rand_code(&mut r), rand_code(&mut r)); lat.bind(&x, &y); }
    lat.bind(&a, &b);
    let rd = lat.read(&a).unwrap();
    let ov = overlap(&rd, &b);
    println!("matrix: kWTA(A a) overlaps b by {ov}/64 among 12 other bound pairs");
    assert!(ov >= 60);
    let rb = lat.read(&b).unwrap();
    assert!(overlap(&rb, &a) >= 60, "symmetric");
    assert!(Latent::new(5).read(&a).is_none(), "A c = 0 fails");

    // ---- resolve logic on hand-made codes
    let mut lt = Latent::new(10);
    let c1: Vec<u32> = (0..64).collect();
    let c2: Vec<u32> = (1000..1064).collect();
    let near1: Vec<u32> = (20..84).collect(); // overlap 44 with c1
    let far: Vec<u32> = (2000..2064).collect();
    assert_eq!(lt.resolve_or_open(&c1), 0);
    assert_eq!(lt.resolve_or_open(&near1), 0, "overlap >= tau goes to the existing address");
    assert_eq!(lt.resolve_or_open(&c2), 1);
    assert_eq!(lt.resolve(&far), None);
    assert_eq!(lt.resolve_or_open(&far), 2);
    let mid: Vec<u32> = (50..114).collect(); // overlap 14 with c1 (50..64), 0 with c2
    assert_eq!(lt.resolve(&mid), Some(0));
    let tie: Vec<u32> = (0..5).chain(1000..1005).chain(3000..3054).collect(); // 5+5 < tau
    assert_eq!(lt.resolve(&tie), None);
    // bound alias: a code unrelated to any address reaches address 1 through the matrix
    let alias_code: Vec<u32> = (3000..3064).collect();
    assert_eq!(lt.resolve(&alias_code), None);
    lt.bind(&alias_code, &c2);
    assert_eq!(lt.resolve(&alias_code), Some(1), "matrix read of the alias code finds c2's address");
    let noisy_alias: Vec<u32> = (3010..3074).collect(); // overlap 54 with alias_code
    assert_eq!(lt.resolve(&noisy_alias), Some(1));
    // highest overlap wins, ties to the earlier address
    let mut l2 = Latent::new(3);
    l2.addrs.push((0..64).collect()); l2.addrs.push((10..74).collect());
    let q: Vec<u32> = (8..72).collect(); // overlap 56 with addr 0, 62 with addr 1
    assert_eq!(l2.best(&q), Some(1));
    let q2: Vec<u32> = (0..32).chain(100..132).collect(); // 32 with addr 0, 22 with addr 1
    assert_eq!(l2.best(&q2), Some(0));
    println!("resolve logic OK");

    // ---- selection statistics on hand-made codes
    let mk = |w: &str, lo: u32| (w.to_string(), (lo..lo + 64).collect::<Vec<u32>>());
    let s = select_tau(&[vec![mk("a", 0), mk("a", 4), mk("b", 1000), mk("b", 1004), mk("c", 2000)]]);
    assert!((s.auroc - 1.0).abs() < 1e-9 && s.tau >= 1 && s.tau <= 60, "auroc {} tau {}", s.auroc, s.tau);
    println!("select_tau on hand-made codes: AUROC {:.2} tau {} BA {:.2}", s.auroc, s.tau, s.ba);
    check_fnv();
    check_gradient();
    check_toy_training();
    println!("self-check OK");
}



// ---------------------------------------------------------------- the trained key

/// FNV-1a, 64 bit.
fn fnv1a64(b: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &x in b { h ^= x as u64; h = h.wrapping_mul(0x100000001b3); }
    h
}
fn is_heldout(word: &str) -> bool { fnv1a64(word.as_bytes()) % 5 == 0 }

fn check_fnv() {
    assert_eq!(fnv1a64(b""), 0xcbf29ce484222325);
    assert_eq!(fnv1a64(b"a"), 0xaf63dc4c8601ec8c);
    println!("fnv1a64 vectors OK (held-out: 'a' {}, 'warden' {}, 'the' {})", is_heldout("a"), is_heldout("warden"), is_heldout("the"));
}

/// Dot product with 8 fixed accumulators (vectorisable, fixed reduction order).
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let (ra, rb) = (ca.remainder(), cb.remainder());
    let mut acc = [0.0f32; 8];
    for (x, y) in ca.zip(cb) { for i in 0..8 { acc[i] += x[i] * y[i]; } }
    let mut s = ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
    for (x, y) in ra.iter().zip(rb) { s += x * y; }
    s
}
fn axpy(y: &mut [f32], x: &[f32], c: f32) { for (a, b) in y.iter_mut().zip(x) { *a += c * b; } }

/// Symmetric in-batch InfoNCE of z = W x (W: dout x din). `x` holds 2b rows: rows 0..b are the first
/// occurrences a_i, rows b..2b the second occurrences b_i of word i. u = z/|z|, S = U_a U_b^T / temp,
/// loss = 0.5 (mean_i CE(row i of S, i) + mean_k CE(column k of S, k)).
/// If `grad` is given it receives dloss/dW (dout x din). Deterministic for any thread count: every
/// output row is one task with a fixed summation order.
fn loss_grad(w: &[f32], x: &[f32], b: usize, din: usize, dout: usize, temp: f32, grad: Option<&mut [f32]>) -> f32 {
    let n = 2 * b;
    assert_eq!(w.len(), dout * din); assert_eq!(x.len(), n * din);
    let mut zt = vec![0.0f32; dout * n]; // zt[j*n + r] = z_r[j]
    zt.par_chunks_mut(n).enumerate().for_each(|(j, col)| {
        let wj = &w[j * din..(j + 1) * din];
        for r in 0..n { col[r] = dot(wj, &x[r * din..(r + 1) * din]); }
    });
    let mut u = vec![0.0f32; n * dout];
    let mut nrm = vec![0.0f32; n];
    for r in 0..n {
        let mut s = 0.0f64;
        for j in 0..dout { let v = zt[j * n + r] as f64; s += v * v; }
        let nr = (s.sqrt() as f32).max(1e-12);
        nrm[r] = nr;
        for j in 0..dout { u[r * dout + j] = zt[j * n + r] / nr; }
    }
    let mut sm = vec![0.0f32; b * b];
    for i in 0..b { for k in 0..b { sm[i * b + k] = dot(&u[i * dout..(i + 1) * dout], &u[(b + k) * dout..(b + k + 1) * dout]) / temp; } }
    // row softmax P, column softmax Q (f64)
    let mut p = vec![0.0f64; b * b];
    let mut q = vec![0.0f64; b * b];
    let (mut ce_r, mut ce_c) = (0.0f64, 0.0f64);
    for i in 0..b {
        let mx = (0..b).map(|k| sm[i * b + k]).fold(f32::NEG_INFINITY, f32::max) as f64;
        let z: f64 = (0..b).map(|k| (sm[i * b + k] as f64 - mx).exp()).sum();
        for k in 0..b { p[i * b + k] = (sm[i * b + k] as f64 - mx).exp() / z; }
        ce_r += mx + z.ln() - sm[i * b + i] as f64;
    }
    for k in 0..b {
        let mx = (0..b).map(|i| sm[i * b + k]).fold(f32::NEG_INFINITY, f32::max) as f64;
        let z: f64 = (0..b).map(|i| (sm[i * b + k] as f64 - mx).exp()).sum();
        for i in 0..b { q[i * b + k] = (sm[i * b + k] as f64 - mx).exp() / z; }
        ce_c += mx + z.ln() - sm[k * b + k] as f64;
    }
    let loss = (0.5 * (ce_r + ce_c) / b as f64) as f32;
    let Some(grad) = grad else { return loss };
    assert_eq!(grad.len(), dout * din);
    // dS
    let mut ds = vec![0.0f32; b * b];
    for i in 0..b { for k in 0..b {
        let d = if i == k { 1.0 } else { 0.0 };
        ds[i * b + k] = (0.5 / b as f64 * ((p[i * b + k] - d) + (q[i * b + k] - d))) as f32;
    } }
    // dU
    let mut du = vec![0.0f32; n * dout];
    du.par_chunks_mut(dout).enumerate().for_each(|(r, row)| {
        if r < b { for k in 0..b { axpy(row, &u[(b + k) * dout..(b + k + 1) * dout], ds[r * b + k] / temp); } }
        else { let k = r - b; for i in 0..b { axpy(row, &u[i * dout..(i + 1) * dout], ds[i * b + k] / temp); } }
    });
    // dz = (dU - u (u . dU)) / |z|, stored transposed
    let mut dzt = vec![0.0f32; dout * n];
    for r in 0..n {
        let (ur, dr) = (&u[r * dout..(r + 1) * dout], &du[r * dout..(r + 1) * dout]);
        let c = dot(ur, dr);
        for j in 0..dout { dzt[j * n + r] = (dr[j] - ur[j] * c) / nrm[r]; }
    }
    grad.par_chunks_mut(din).enumerate().for_each(|(j, row)| {
        for v in row.iter_mut() { *v = 0.0; }
        for r in 0..n { axpy(row, &x[r * din..(r + 1) * din], dzt[j * n + r]); }
    });
    loss
}

/// The same loss, written naively in f64 (reference for the gradient check).
fn ref_loss_f64(w: &[f64], x: &[f64], b: usize, din: usize, dout: usize, temp: f64) -> f64 {
    let n = 2 * b;
    let mut u = vec![vec![0.0f64; dout]; n];
    for r in 0..n {
        let z: Vec<f64> = (0..dout).map(|j| (0..din).map(|c| w[j * din + c] * x[r * din + c]).sum()).collect();
        let nr = z.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-12);
        for j in 0..dout { u[r][j] = z[j] / nr; }
    }
    let s = |i: usize, k: usize| -> f64 { (0..dout).map(|j| u[i][j] * u[b + k][j]).sum::<f64>() / temp };
    let mut tot = 0.0;
    for i in 0..b {
        let l: f64 = (0..b).map(|k| s(i, k).exp()).sum::<f64>().ln();
        tot += l - s(i, i);
        let l2: f64 = (0..b).map(|r| s(r, i).exp()).sum::<f64>().ln();
        tot += l2 - s(i, i);
    }
    0.5 * tot / b as f64
}

fn check_gradient() {
    let (b, din, dout) = (4usize, 8usize, 16usize);
    let mut r = SimpleRng::new(12345);
    let w: Vec<f32> = (0..dout * din).map(|_| r.next_normal() / (din as f32).sqrt()).collect();
    let x: Vec<f32> = (0..2 * b * din).map(|_| 2.0 * r.next_normal()).collect();
    let mut g = vec![0.0f32; dout * din];
    let l = loss_grad(&w, &x, b, din, dout, KEY_TEMP, Some(&mut g));
    let (w64, x64): (Vec<f64>, Vec<f64>) = (w.iter().map(|&v| v as f64).collect(), x.iter().map(|&v| v as f64).collect());
    let l64 = ref_loss_f64(&w64, &x64, b, din, dout, KEY_TEMP as f64);
    assert!((l as f64 - l64).abs() < 1e-4, "loss f32 {l} vs f64 reference {l64}");
    let eps = 1e-5;
    let mut worst = 0.0f64;
    for idx in 0..w64.len() {
        let mut wp = w64.clone(); wp[idx] += eps;
        let mut wm = w64.clone(); wm[idx] -= eps;
        let fd = (ref_loss_f64(&wp, &x64, b, din, dout, KEY_TEMP as f64) - ref_loss_f64(&wm, &x64, b, din, dout, KEY_TEMP as f64)) / (2.0 * eps);
        let a = g[idx] as f64;
        let rel = (a - fd).abs() / a.abs().max(fd.abs()).max(1e-3);
        worst = worst.max(rel);
    }
    println!("gradient check ({dout}x{din}, batch {b}): loss {l:.5} (f64 ref {l64:.5}); worst relative error over all {} entries {worst:.2e}", w.len());
    assert!(worst < 1e-3, "gradient check failed: {worst}");
    // determinism: same result at 1 and 3 threads
    let run = |t: usize| { let pool = rayon::ThreadPoolBuilder::new().num_threads(t).build().unwrap(); pool.install(|| { let mut g = vec![0.0f32; dout * din]; let l = loss_grad(&w, &x, b, din, dout, KEY_TEMP, Some(&mut g)); (l, g) }) };
    let (a, c) = (run(1), run(3));
    assert!(a.0.to_bits() == c.0.to_bits() && a.1.iter().zip(&c.1).all(|(x, y)| x.to_bits() == y.to_bits()), "thread-count dependence");
    println!("loss/gradient bit-identical at 1 and 3 threads");
}

struct KeyOut { w: Vec<f32>, first_loss: f32, final_loss: f32, secs: f64 }

/// Train W (dout x din). `x`: occurrence states (rows of din, centred); `line[o]`: global line id of
/// occurrence o; `words[i]`: occurrence indices of trainable word i (>= 2 different lines each).
fn train_key(x: &[f32], line: &[u32], words: &[Vec<u32>], din: usize, dout: usize, steps: usize, seed: u64, lr: f32, tag: &str) -> KeyOut {
    let t0 = std::time::Instant::now();
    let mut rng = SimpleRng::new(0x4B31B ^ seed);
    let std = 1.0 / (din as f32).sqrt();
    let mut w: Vec<f32> = (0..dout * din).map(|_| rng.next_normal() * std).collect();
    let b = words.len().min(KEY_BATCH);
    if b < 2 { eprintln!("WARNING {tag}: fewer than 2 trainable words ({}); W stays at its initialisation", words.len()); return KeyOut { w, first_loss: f32::NAN, final_loss: f32::NAN, secs: 0.0 }; }
    let mut srng = SimpleRng::new((0x4B31B ^ seed) ^ 0x5A17_5A17);
    let mut perm: Vec<usize> = (0..words.len()).collect();
    let (mut m, mut v) = (vec![0.0f32; w.len()], vec![0.0f32; w.len()]);
    let mut grad = vec![0.0f32; w.len()];
    let mut xb = vec![0.0f32; 2 * b * din];
    let (mut first, mut losses) = (f32::NAN, Vec::with_capacity(steps));
    let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
    for step in 0..steps {
        for i in 0..b { let j = i + srng.below(perm.len() - i); perm.swap(i, j); }
        for i in 0..b {
            let occs = &words[perm[i]];
            let a = occs[srng.below(occs.len())] as usize;
            let cands: Vec<u32> = occs.iter().copied().filter(|&o| line[o as usize] != line[a]).collect();
            let c = cands[srng.below(cands.len())] as usize;
            xb[i * din..(i + 1) * din].copy_from_slice(&x[a * din..(a + 1) * din]);
            xb[(b + i) * din..(b + i + 1) * din].copy_from_slice(&x[c * din..(c + 1) * din]);
        }
        let l = loss_grad(&w, &xb, b, din, dout, KEY_TEMP, Some(&mut grad));
        if step == 0 { first = l; }
        losses.push(l);
        let t = (step + 1) as i32;
        let (c1, c2) = (1.0 - b1.powi(t), 1.0 - b2.powi(t));
        w.par_chunks_mut(4096).zip(m.par_chunks_mut(4096)).zip(v.par_chunks_mut(4096)).zip(grad.par_chunks(4096)).for_each(|(((w, m), v), g)| {
            for i in 0..w.len() {
                m[i] = b1 * m[i] + (1.0 - b1) * g[i];
                v[i] = b2 * v[i] + (1.0 - b2) * g[i] * g[i];
                w[i] -= lr * (m[i] / c1) / ((v[i] / c2).sqrt() + eps);
            }
        });
        if step % 100 == 0 || step + 1 == steps { eprintln!("{tag} step {step}/{steps}: loss {l:.4} ({:.0}s)", t0.elapsed().as_secs_f32()); }
    }
    let tail = losses.len().min(100).max(1);
    let fin = losses[losses.len() - tail..].iter().sum::<f32>() / tail as f32;
    KeyOut { w, first_loss: first, final_loss: fin, secs: t0.elapsed().as_secs_f64() }
}

fn check_toy_training() {
    let (din, dout, kk, nw, per) = (64usize, 512usize, 16usize, 40usize, 30usize);
    let mut r = SimpleRng::new(777);
    let wv: Vec<Vec<f32>> = (0..nw).map(|_| (0..din).map(|_| r.next_normal()).collect()).collect();
    let mut nd: Vec<f32> = (0..din).map(|_| r.next_normal()).collect();
    let nn = nd.iter().map(|v| v * v).sum::<f32>().sqrt();
    for v in nd.iter_mut() { *v /= nn; }
    let (mut x, mut line, mut occ_word) = (Vec::new(), Vec::new(), Vec::new());
    for wi in 0..nw { for _ in 0..per {
        let g = 20.0 * r.next_normal();
        for j in 0..din { x.push(wv[wi][j] + g * nd[j] + 0.1 * r.next_normal()); }
        line.push(line.len() as u32); occ_word.push(wi);
    } }
    // train on words 0..20, evaluate on the 20 unseen words and on the training words
    let words: Vec<Vec<u32>> = (0..20).map(|wi| (0..per).map(|o| (wi * per + o) as u32).collect()).collect();
    let key = train_key(&x, &line, &words, din, dout, 400, 0, 3e-3, "toy");
    let proj = IndexProjection::new(din, dout, 0x4B31);
    let eval = |lo: usize, hi: usize, code: &dyn Fn(&[f32]) -> Vec<u32>| -> f64 {
        let mut u = Vec::new();
        for wi in lo..hi { for o in 0..8 { let i = wi * per + o; u.push((wi.to_string(), code(&x[i * din..(i + 1) * din]))); } }
        select_tau(&[u]).auroc
    };
    let zero = vec![0.0f32; din];
    let lc = |s: &[f32]| learned_code(&key.w, din, dout, s, &zero, kk);
    let fc = |s: &[f32]| proj.code(s, kk);
    let (f_seen, f_unseen, l_seen, l_unseen) = (eval(0, 20, &fc), eval(20, 40, &fc), eval(0, 20, &lc), eval(20, 40, &lc));
    println!("toy training: loss {:.3} -> {:.3}; AUROC fixed {f_seen:.3} (train words) {f_unseen:.3} (unseen words); trained {l_seen:.3} (train words) {l_unseen:.3} (unseen words)", key.first_loss, key.final_loss);
    assert!(l_seen > 0.95 && l_unseen > 0.95 && l_unseen > f_unseen && l_seen > f_seen, "toy training failed");
}

// ---------------------------------------------------------------- word bank (Train control stream)

struct Bank { ids: HashMap<String, u32>, names: Vec<String>, x: Vec<f32>, wid: Vec<u32>, line: Vec<u32>, unit: Vec<u32> }

fn rss_kb() -> u64 {
    std::fs::read_to_string("/proc/self/status").ok().and_then(|s| s.lines().find(|l| l.starts_with("VmHWM:")).and_then(|l| l.split_whitespace().nth(1).and_then(|x| x.parse().ok()))).unwrap_or(0)
}

fn par_codes<F: Fn(&[f32]) -> Vec<u32> + Sync>(states: &[&[f32]], f: F) -> Vec<Vec<u32>> { states.par_iter().map(|s| f(s)).collect() }

// ---------------------------------------------------------------- main

fn main() {
    let v: Vec<String> = std::env::args().skip(1).collect();
    if v.iter().any(|a| a == "--self-check") { self_check(); return; }
    let val = |k: &str| v.iter().position(|a| a == k).and_then(|i| v.get(i + 1).cloned());
    let num = |k: &str, d: usize| val(k).map_or(d, |x| x.parse().unwrap());
    let out = PathBuf::from(val("--out").expect("--out"));
    std::fs::create_dir_all(&out).unwrap();
    let (n_train, n_test, epochs, sel_pd, key_steps) = (num("--train-episodes", 100), num("--test-episodes", 60), num("--epochs", 30), num("--sel-per-domain", 20), num("--key-steps", 3000));
    let t_all = std::time::Instant::now();
    bail_if_playing();

    let name = "HuggingFaceTB/SmolLM2-360M";
    let snap = hf_cache_snapshot(name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let lm = FrozenLm { model: load_hf_llama_family_bf16(&snap, 4096, None).unwrap(), tok, name: name.into() };
    let dim = lm.model.config.model_dim.get();
    let din = 3 * dim;

    let doms = [Domain::People, Domain::Inventory];
    let train_u = build_split_v(&doms, n_train, &[40, 60, 80], 1, Split::Train, 1);
    let test_u = build_split(&doms, n_test, &[40, 60, 80], 0, Split::Test);
    assert_new_names_absent(&train_u, "Train");
    assert_new_names_absent(&test_u, "original Test");
    check_aliases(&train_u, &test_u);
    check_wordings();
    let proj = IndexProjection::new(dim, CODE_DIM, PROJ_SEED);
    let sel_idx: Vec<usize> = doms.iter().flat_map(|&d| train_u.iter().enumerate().filter(move |(_, u)| u.domain == d).map(|(i, _)| i).take(sel_pd)).collect();

    // ---- Train pass at block LAYER: alias stream (gate data), control stream (every word occurrence)
    let t_tr = std::time::Instant::now();
    let hid0 = (HID_NS.load(std::sync::atomic::Ordering::Relaxed), HID_TEXTS.load(std::sync::atomic::Ordering::Relaxed));
    let mut bank = Bank { ids: HashMap::new(), names: Vec::new(), x: Vec::new(), wid: Vec::new(), line: Vec::new(), unit: Vec::new() };
    let mut gate_data: Vec<GateData> = Vec::new();
    let mut train_skipped = 0usize;
    let mut gl = 0u32;
    for (ui, u) in train_u.iter().enumerate() {
        bail_if_playing();
        if ui % 10 == 0 { eprintln!("train pass: unit {ui}/{} ({:.0}s)", train_u.len(), t_tr.elapsed().as_secs_f32()); }
        let al = build_stream(u, Split::Train, false, true);
        train_skipped += al.skipped;
        let texts: Vec<&str> = al.lines.iter().map(|l| l.text.as_str()).collect();
        let (ms, ends) = states(&lm, &texts, &line_spans(&al), LAYER, dim, true);
        let (x, y, _) = gate_rows(&al, &ms, &ends, dim);
        gate_data.push(GateData { x, y });
        let co = build_stream(u, Split::Train, false, false);
        let texts: Vec<&str> = co.lines.iter().map(|l| l.text.as_str()).collect();
        let spans: Vec<Vec<(usize, usize)>> = co.lines.iter().map(|l| runs(&l.text)).collect();
        let (ms, _) = states(&lm, &texts, &spans, LAYER, dim, false);
        for (li, l) in co.lines.iter().enumerate() {
            for (k, &(s, len)) in spans[li].iter().enumerate() {
                let w = l.text[s..s + len].to_lowercase();
                let n = bank.names.len() as u32;
                let id = *bank.ids.entry(w.clone()).or_insert(n);
                if id == n { bank.names.push(w); }
                bank.x.extend_from_slice(&ms[li][k]);
                bank.wid.push(id); bank.line.push(gl + li as u32); bank.unit.push(ui as u32);
            }
        }
        gl += co.lines.len() as u32;
    }
    let n_occ = bank.wid.len();
    // centring: mean over ALL Train control word states (differs from KEY-1's mention-only centring)
    let mut mean64 = vec![0.0f64; dim];
    for o in 0..n_occ { for j in 0..dim { mean64[j] += bank.x[o * dim + j] as f64; } }
    let mean: Vec<f32> = mean64.iter().map(|x| (x / n_occ.max(1) as f64) as f32).collect();
    for o in 0..n_occ { for j in 0..dim { bank.x[o * dim + j] -= mean[j]; } }
    let train_secs = t_tr.elapsed().as_secs_f64();
    let hid1 = (HID_NS.load(std::sync::atomic::Ordering::Relaxed), HID_TEXTS.load(std::sync::atomic::Ordering::Relaxed));
    let train_hid_per_unit_stream = (hid1.0 - hid0.0) as f64 * 1e-9 / (2.0 * train_u.len() as f64).max(1.0);
    eprintln!("train pass done: {train_secs:.0}s, {n_occ} word occurrences, {} distinct words; hidden-state time {:.2}s per Train unit-stream (1 layer)", bank.names.len(), train_hid_per_unit_stream);

    // ---- vocabulary split, trainable words, selection occurrences
    let nw = bank.names.len();
    let mut occs: Vec<Vec<u32>> = vec![Vec::new(); nw];
    for o in 0..n_occ { occs[bank.wid[o] as usize].push(o as u32); }
    let heldout: Vec<bool> = bank.names.iter().map(|w| is_heldout(w)).collect();
    let n_lines = |w: usize| { let mut c = 0; let mut last = u32::MAX; for &o in &occs[w] { let l = bank.line[o as usize]; if l != last { c += 1; last = l; } } c };
    let trainable: Vec<usize> = (0..nw).filter(|&w| !heldout[w] && n_lines(w) >= 2).collect();
    let words: Vec<Vec<u32>> = trainable.iter().map(|&w| occs[w].clone()).collect();
    let n_heldout_words = heldout.iter().filter(|&&h| h).count();
    let sel_occ: Vec<Vec<usize>> = sel_idx.iter().map(|&ui| (0..n_occ).filter(|&o| bank.unit[o] as usize == ui && heldout[bank.wid[o] as usize]).collect()).collect();
    eprintln!("vocabulary: {nw} words; held-out (fnv1a64 % 5 == 0) {n_heldout_words}; trainable (not held-out, >= 2 lines) {}; {} training occurrences; selection units {} with {} held-out occurrences",
        trainable.len(), words.iter().map(|w| w.len()).sum::<usize>(), sel_idx.len(), sel_occ.iter().map(|s| s.len()).sum::<usize>());
    // fixed-code AUROC on the same pairs
    let sel_pairs = |codes: &(dyn Fn(usize) -> Vec<u32> + Sync)| -> Sel {
        let units: Vec<Vec<(String, Vec<u32>)>> = sel_occ.iter().map(|os| os.par_iter().map(|&o| (bank.wid[o].to_string(), codes(o))).collect()).collect();
        select_tau(&units)
    };
    let fixed_sel = sel_pairs(&|o| proj.code(&bank.x[o * dim..(o + 1) * dim], K));
    eprintln!("fixed code on the held-out pairs: AUROC {:.4} ({} same-word, {} different-word pairs)", fixed_sel.auroc, fixed_sel.n_pos, fixed_sel.n_neg);
    if fixed_sel.n_pos < 50 { eprintln!("WARNING: fewer than 50 positive held-out pairs ({}); tau and the held-out AUROC are weakly determined", fixed_sel.n_pos); }

    // ---- train the key, 3 seeds
    let mut keys: Vec<KeyOut> = Vec::new();
    let mut sel_json = Vec::new();
    let mut taus = Vec::new();
    for s in 0..3u64 {
        bail_if_playing();
        let k = train_key(&bank.x, &bank.line, &words, dim, CODE_DIM, key_steps, s, KEY_LR, &format!("key s{s}"));
        let sl = sel_pairs(&|o| learned_code(&k.w, dim, CODE_DIM, &bank.x[o * dim..(o + 1) * dim], &vec![0.0; dim], K));
        eprintln!("key seed {s}: held-out AUROC {:.4} (fixed {:.4}), tau {} BA {:.4} (TPR {:.3} TNR {:.3}); loss {:.4} -> {:.4}; {:.0}s ({:.3}s/step)",
            sl.auroc, fixed_sel.auroc, sl.tau, sl.ba, sl.tpr, sl.tnr, k.first_loss, k.final_loss, k.secs, k.secs / key_steps.max(1) as f64);
        sel_json.push(serde_json::json!({"key_seed": s, "heldout_auroc": sl.auroc, "fixed_auroc": fixed_sel.auroc, "tau": sl.tau, "balanced_acc": sl.ba, "tpr": sl.tpr, "tnr": sl.tnr,
            "n_pos": sl.n_pos, "n_neg": sl.n_neg, "n_train_words": trainable.len(), "n_heldout_words": n_heldout_words, "final_loss": k.final_loss, "first_loss": k.first_loss, "train_secs": k.secs, "steps": key_steps}));
        taus.push(sl.tau);
        keys.push(k);
    }
    std::fs::write(out.join("selection.json"), serde_json::to_string_pretty(&serde_json::json!({
        "per_key_seed": sel_json, "layer_block": LAYER, "k": K, "code_dim": CODE_DIM, "fixed_proj_seed": PROJ_SEED, "selection_units": sel_idx.len(),
        "centring": "mean over all Train control-stream word states at block 2 (differs from KEY-1's mention-only centring); used for Test mentions too",
        "held_out_rule": "fnv1a64(lower-cased word) % 5 == 0", "n_train_occurrences": words.iter().map(|w| w.len()).sum::<usize>(), "n_word_occurrences": n_occ,
    })).unwrap()).unwrap();
    drop(bank); drop(occs); drop(words);

    // ---- bind gate: z-score with Train statistics, train 3 seeds (unchanged)
    let zs = zstats(&gate_data, din);
    for d in gate_data.iter_mut() { zapply(&mut d.x, &zs, din); }
    let n_pos: usize = gate_data.iter().map(|d| d.y.iter().filter(|&&b| b).count()).sum();
    let n_neg: usize = gate_data.iter().map(|d| d.y.len()).sum::<usize>() - n_pos;
    eprintln!("gate data: {} Train units, {n_pos} positive pairs, {n_neg} negative pairs", gate_data.len());
    let t_gate = std::time::Instant::now();
    let gates: Vec<Mlp> = (0..3u64).into_par_iter().map(|s| train_gate(&gate_data, din, s, epochs, 1e-3)).collect();
    let gate_secs = t_gate.elapsed().as_secs_f64();
    let mut train_pr = [Pr::default(); 3];
    for (s, g) in gates.iter().enumerate() { for d in &gate_data { for (p, &y) in gate_probs(g, &d.x).iter().zip(&d.y) { train_pr[s].add(*p > 0.5, y); } } }
    for s in 0..3 { eprintln!("gate seed {s} Train: precision {:.3} recall {:.3}", train_pr[s].tp as f64 / (train_pr[s].tp + train_pr[s].fp).max(1) as f64, train_pr[s].tp as f64 / (train_pr[s].tp + train_pr[s].fn_).max(1) as f64); }
    drop(gate_data);

    // ---- Test: per unit, both streams, every arm
    let t_te = std::time::Instant::now();
    let hid0 = (HID_NS.load(std::sync::atomic::Ordering::Relaxed), HID_TEXTS.load(std::sync::atomic::Ordering::Relaxed));
    let mut test_pr = [Pr::default(); 3];
    let mut control_false_binds = [0u64; 3];
    let (mut test_skipped, mut test_writes) = (0usize, 0usize);
    let mut rows = std::fs::File::create(out.join("rows.jsonl")).unwrap();
    for (ui, u) in test_u.iter().enumerate() {
        bail_if_playing();
        if ui % 5 == 0 { eprintln!("test: unit {ui}/{} ({:.0}s)", test_u.len(), t_te.elapsed().as_secs_f32()); }
        for (stream_name, alias) in [("alias", true), ("control", false)] {
            let st = build_stream(u, Split::Test, true, alias);
            test_skipped += st.skipped; test_writes += st.n_writes;
            let mut texts: Vec<&str> = st.lines.iter().map(|l| l.text.as_str()).collect();
            let mut spans = line_spans(&st);
            for (qi, t) in st.qtext.iter().enumerate() {
                texts.push(t);
                let (tm, rm) = &st.qm[qi];
                let mut sp = vec![(tm.s, tm.len)];
                if let Some(r) = rm { sp.push((r.s, r.len)); }
                spans.push(sp);
            }
            let (ms_all, ends_all) = states(&lm, &texts, &spans, LAYER, dim, true);
            let nl = st.lines.len();
            let (ms, qs) = (&ms_all[..nl], &ms_all[nl..]);
            let (mut x, y, idx) = gate_rows(&st, ms, &ends_all[..nl], dim);
            zapply(&mut x, &zs, din);
            let mut gate = Vec::new();
            for s in 0..3 {
                let p = gate_probs(&gates[s], &x);
                let mut per_line: Vec<Vec<(usize, usize)>> = vec![Vec::new(); nl];
                for (k, &(li, i, j)) in idx.iter().enumerate() {
                    let pred = p[k] > 0.5;
                    if pred { per_line[li].push((i, j)); }
                    if alias { test_pr[s].add(pred, y[k]); } else if pred { control_false_binds[s] += 1; }
                }
                gate.push(per_line);
            }
            let write_row = |rows: &mut std::fs::File, arm: Arm, key_seed: Option<usize>, o: &Out| {
                writeln!(rows, "{}", serde_json::json!({"unit": ui, "domain": u.domain.label(), "n_events": u.n_events, "stream": stream_name, "arm": arm.label(), "gate_seed": arm.seed(), "key_seed": key_seed,
                    "now_exact": o.now_exact, "now_n": o.now_n, "past_exact": o.past_exact, "past_n": o.past_n, "combined": o.combined(),
                    "addresses_opened": o.addrs, "true_entities_mentioned": o.true_ents, "false_merges": o.false_merges, "splits": o.splits})).unwrap();
            };
            for arm in [Arm::Oracle, Arm::Word] { let o = run_arm(&st, None, arm, 0); write_row(&mut rows, arm, None, &o); }
            for ks in 0..3usize {
                let w = &keys[ks].w;
                let flat: Vec<&[f32]> = ms.iter().flat_map(|per| per.iter().map(|s| s.as_slice())).collect();
                let flat_codes = par_codes(&flat, |s| learned_code(w, dim, CODE_DIM, s, &mean, K));
                let mut it = flat_codes.into_iter();
                let mcode: Vec<Vec<Vec<u32>>> = ms.iter().map(|per| per.iter().map(|_| it.next().unwrap()).collect()).collect();
                let qflat: Vec<&[f32]> = qs.iter().flat_map(|per| per.iter().map(|s| s.as_slice())).collect();
                let q_codes = par_codes(&qflat, |s| learned_code(w, dim, CODE_DIM, s, &mean, K));
                let mut it = q_codes.into_iter();
                let qcode: Vec<(Vec<u32>, Option<Vec<u32>>)> = qs.iter().map(|per| { let t = it.next().unwrap(); let r = if per.len() > 1 { it.next() } else { None }; (t, r) }).collect();
                let coded = Coded { mcode, qcode, gate: gate.clone() };
                for arm in [Arm::Latent, Arm::Bind(ks), Arm::BindTrue] { let o = run_arm(&st, Some(&coded), arm, taus[ks]); write_row(&mut rows, arm, Some(ks), &o); }
            }
        }
    }
    let test_secs = t_te.elapsed().as_secs_f64();
    let hid1 = (HID_NS.load(std::sync::atomic::Ordering::Relaxed), HID_TEXTS.load(std::sync::atomic::Ordering::Relaxed));
    let test_hid_per_unit_stream = (hid1.0 - hid0.0) as f64 * 1e-9 / (2.0 * test_u.len() as f64).max(1.0);
    for s in 0..3 { eprintln!("gate seed {s} Test: precision {:.3} recall {:.3}", test_pr[s].tp as f64 / (test_pr[s].tp + test_pr[s].fp).max(1) as f64, test_pr[s].tp as f64 / (test_pr[s].tp + test_pr[s].fn_).max(1) as f64); }

    let summary = serde_json::json!({
        "args": v, "n_train_units": train_u.len(), "n_test_units": test_u.len(), "epochs": epochs, "key_steps": key_steps, "model": name, "dim": dim,
        "layer_block": LAYER, "taus": taus, "k": K, "code_dim": CODE_DIM, "key_temp": KEY_TEMP, "key_batch": KEY_BATCH, "key_lr": KEY_LR,
        "alias_lists": {"people_train": PEOPLE_TRAIN, "people_test": PEOPLE_TEST, "inventory_train": INV_TRAIN, "inventory_test": INV_TEST},
        "wordings": {"train": BIND_TRAIN, "test": BIND_TEST},
        "gate": {"train": (0..3).map(|s| train_pr[s].json()).collect::<Vec<_>>(), "test": (0..3).map(|s| test_pr[s].json()).collect::<Vec<_>>(),
            "control_stream_test_false_binds": control_false_binds, "train_positive_pairs": n_pos, "train_negative_pairs": n_neg},
        "skipped_writes": {"train_alias_stream": train_skipped, "test_per_stream_total": test_skipped, "test_writes_total_both_streams": test_writes},
        "timings": {"train_pass_secs": train_secs, "train_hidden_secs_per_unit_stream_1layer": train_hid_per_unit_stream,
            "key_train_secs": keys.iter().map(|k| k.secs).collect::<Vec<_>>(), "key_secs_per_step": keys.iter().map(|k| k.secs / key_steps.max(1) as f64).collect::<Vec<_>>(),
            "gate_train_secs_3seeds": gate_secs, "test_pass_secs": test_secs, "test_hidden_secs_per_unit_stream_incl_questions": test_hid_per_unit_stream,
            "wall_secs": t_all.elapsed().as_secs_f64(), "peak_rss_kb": rss_kb()},
    });
    std::fs::write(out.join("summary.json"), serde_json::to_string_pretty(&summary).unwrap()).unwrap();
    eprintln!("done: wall {:.0}s, peak RSS {} MB", t_all.elapsed().as_secs_f32(), rss_kb() / 1024);
}
