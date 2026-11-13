//! KEY-1c (docs/design/key1-synaptic-addressing.md): chains addressed by a LEXICAL sparse code
//! (64-of-4096 code of the mention's lower-cased word, 64 FNV-1a hashed positions (murmur-finalised); no hidden state
//! in the address); aliases bound in a Hebbian association matrix by the KEY-1 learned gate (hidden
//! states of block 2). Arms: ORACLE-ID, WORD, LEX, LEX+BIND (gate seeds 0/1/2), LEX+BIND-TRUE.
//! LEX must score exactly like WORD (checked; exit 4 otherwise).
//!
//!   MODGRAD_BACKEND=cpu key1c --out DIR [--train-episodes 100] [--test-episodes 60] [--epochs 30]
//!   key1c --self-check        (no LM)
//!
//! Outputs: rows.jsonl, summary.json (scores are fractions in 0..1).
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
use modgrad_memory::episode::{overlap, IndexProjection};

type Slot = (usize, usize);
/// (address, attribute) -> events written under it, in order.
type Chains = HashMap<(usize, usize), Vec<usize>>;

/// Block index of the hidden states the bind gate reads (KEY-1's chosen layer).
const GATE_LAYER: usize = 2;
/// Lookup threshold: overlap >= TAU is the same address.
const TAU: usize = 48;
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
enum Arm { Oracle, Word, Lex, Bind(usize), BindTrue }
impl Arm {
    fn label(self) -> &'static str { match self { Arm::Oracle => "ORACLE-ID", Arm::Word => "WORD", Arm::Lex => "LEX", Arm::Bind(_) => "LEX+BIND", Arm::BindTrue => "LEX+BIND-TRUE" } }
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
    let latent = matches!(arm, Arm::Lex | Arm::Bind(_) | Arm::BindTrue);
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

fn fnv1a64(b: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &x in b { h ^= x as u64; h = h.wrapping_mul(0x100000001b3); }
    h
}

/// murmur3 finalizer. Raw FNV-1a mod 2^12 depends only on the low 12 bits of the running state, so
/// two words whose hashes agree there get identical positions (found by the self-check: "ana" and
/// "ring" had identical codes); the avalanche step makes every bit of the hash reach the position.
fn fmix64(mut h: u64) -> u64 {
    h ^= h >> 33; h = h.wrapping_mul(0xff51afd7ed558ccd);
    h ^= h >> 33; h = h.wrapping_mul(0xc4ceb9fe1a85ec53);
    h ^ (h >> 33)
}

/// 64 distinct positions in 0..CODE_DIM from the word's bytes: fnv1a64(word ++ [i]) % CODE_DIM for
/// i = 0, 1, ..., skipping duplicates, until 64 are collected. Sorted.
fn lex_positions(word: &str) -> Vec<usize> {
    let mut seen = HashSet::new();
    let mut pos = Vec::new();
    let mut b = word.as_bytes().to_vec();
    b.push(0);
    let n = b.len();
    for i in 0..=255u8 {
        b[n - 1] = i;
        let p = (fmix64(fnv1a64(&b)) % CODE_DIM as u64) as usize;
        if seen.insert(p) { pos.push(p); if pos.len() == K { break; } }
    }
    assert_eq!(pos.len(), K, "could not find {K} distinct positions for {word:?}");
    pos.sort_unstable();
    pos
}

/// The lexical code map, cached per lower-cased word.
struct Lexicon { proj: IndexProjection, cache: HashMap<String, Vec<u32>> }
impl Lexicon {
    fn new() -> Self { Self { proj: IndexProjection::new(CODE_DIM, CODE_DIM, PROJ_SEED), cache: HashMap::new() } }
    fn code(&mut self, word: &str) -> Vec<u32> {
        let w = word.to_lowercase();
        if let Some(c) = self.cache.get(&w) { return c.clone(); }
        let c = self.proj.code_active(&lex_positions(&w), K);
        self.cache.insert(w, c.clone());
        self.cache[word.to_lowercase().as_str()].clone()
    }
}

/// Lexical codes of every mention in the stream's lines and questions; `gate` left empty.
fn lex_coded(st: &Stream, lex: &mut Lexicon) -> Coded {
    let mcode = st.lines.iter().map(|l| l.ments.iter().map(|m| lex.code(&l.text[m.s..m.s + m.len])).collect()).collect();
    let qcode = st.qm.iter().zip(&st.qtext).map(|((tm, rm), t)| (lex.code(&t[tm.s..tm.s + tm.len]), rm.as_ref().map(|r| lex.code(&t[r.s..r.s + r.len])))).collect();
    Coded { mcode, qcode, gate: Vec::new() }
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

    // ---- KEY-1c: lexical codes
    let mut lex = Lexicon::new();
    if std::env::var("KEY1C_DEBUG").is_ok() {
        for w in ["ana", "ring", "warden", "vase", "lena"] { println!("DBG {w}: pos {:?} code {:?}", &lex_positions(w)[..6], &lex.code(w)[..8]); }
    }
    let (c1, c2) = (lex.code("Warden"), lex.code("warden"));
    assert_eq!(c1, c2, "identical words must give identical codes");
    assert_eq!(c1.len(), K);
    assert_eq!(lex_positions("warden").len(), K);
    assert_eq!(overlap(&c1, &lex.code("warden")), K);
    let mut words: HashSet<String> = HashSet::new();
    let mut streams: Vec<(&Unit, Split, Stream, Stream)> = Vec::new();
    for (u, split, renamed) in &pick {
        let al = build_stream(u, *split, *renamed, true);
        let co = build_stream(u, *split, *renamed, false);
        for st in [&al, &co] {
            for l in &st.lines { for m in &l.ments { words.insert(l.text[m.s..m.s + m.len].to_lowercase()); } }
            for ((tm, rm), t) in st.qm.iter().zip(&st.qtext) { words.insert(t[tm.s..tm.s + tm.len].to_lowercase()); if let Some(r) = rm { words.insert(t[r.s..r.s + r.len].to_lowercase()); } }
        }
        streams.push((u, *split, al, co));
    }
    let mut wv: Vec<String> = words.into_iter().collect();
    wv.sort();
    let codes: Vec<Vec<u32>> = wv.iter().map(|w| lex.code(w)).collect();
    let (mut maxov, mut arg) = (0usize, (0usize, 0usize));
    for i in 0..wv.len() { for j in i + 1..wv.len() { let o = overlap(&codes[i], &codes[j]); if o > maxov { maxov = o; arg = (i, j); } } }
    println!("lexical codes: {} distinct mention words over {} units (both streams, aliases and new names); max overlap between different words {} ({:?} vs {:?}), tau {TAU}", wv.len(), pick.len(), maxov, wv[arg.0], wv[arg.1]);
    assert!(maxov < TAU, "different words overlap by {maxov} >= {TAU}");
    let (mut nn, mut np, mut en, mut ep) = (0usize, 0usize, 0usize, 0usize);
    for (u, split, al, co) in &streams {
        for st in [al, co] {
            let coded = lex_coded(st, &mut lex);
            let o = run_arm(st, Some(&coded), Arm::Oracle, TAU);
            assert_eq!((o.now_exact, o.past_exact), (o.now_n, o.past_n), "ORACLE-ID");
            let w = run_arm(st, None, Arm::Word, 0);
            let l = run_arm(st, Some(&coded), Arm::Lex, TAU);
            assert_eq!((w.now_exact, w.now_n, w.past_exact, w.past_n, w.addrs, w.splits, w.false_merges), (l.now_exact, l.now_n, l.past_exact, l.past_n, l.addrs, l.splits, l.false_merges),
                "LEX differs from WORD on unit {} {:?} {:?}", u.index, u.domain, split);
        }
        let coded = lex_coded(al, &mut lex);
        let t = run_arm(al, Some(&coded), Arm::BindTrue, TAU);
        if *split == Split::Train { println!("unit {} {:?} {:?}: LEX+BIND-TRUE alias NOW {}/{} PAST {}/{} (addresses {} vs entities {}, false merges {}, splits {})", u.index, u.domain, split, t.now_exact, t.now_n, t.past_exact, t.past_n, t.addrs, t.true_ents, t.false_merges, t.splits); }
        if *split == Split::Train { nn += t.now_n; np += t.past_n; en += t.now_exact; ep += t.past_exact; }
    }
    println!("ORACLE-ID 1.0/1.0 both streams; LEX == WORD on all {} units x 2 streams", streams.len());
    println!("LEX+BIND-TRUE alias stream, Train-side units pooled: NOW {:.1}% ({en}/{nn}) PAST {:.1}% ({ep}/{np})", 100.0 * en as f64 / nn.max(1) as f64, 100.0 * ep as f64 / np.max(1) as f64);
    println!("self-check OK");
}


// ---------------------------------------------------------------- main

fn rss_kb() -> u64 {
    std::fs::read_to_string("/proc/self/status").ok().and_then(|s| s.lines().find(|l| l.starts_with("VmHWM:")).and_then(|l| l.split_whitespace().nth(1).and_then(|x| x.parse().ok()))).unwrap_or(0)
}

fn main() {
    let v: Vec<String> = std::env::args().skip(1).collect();
    if v.iter().any(|a| a == "--self-check") { self_check(); return; }
    let val = |k: &str| v.iter().position(|a| a == k).and_then(|i| v.get(i + 1).cloned());
    let num = |k: &str, d: usize| val(k).map_or(d, |x| x.parse().unwrap());
    let out = PathBuf::from(val("--out").expect("--out"));
    std::fs::create_dir_all(&out).unwrap();
    let (n_train, n_test, epochs) = (num("--train-episodes", 100), num("--test-episodes", 60), num("--epochs", 30));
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
    let mut lex = Lexicon::new();

    // ---- Train pass: alias stream only, hidden states of block GATE_LAYER, gate data
    let t_tr = std::time::Instant::now();
    let hid0 = (HID_NS.load(std::sync::atomic::Ordering::Relaxed), HID_TEXTS.load(std::sync::atomic::Ordering::Relaxed));
    let mut gate_data: Vec<GateData> = Vec::new();
    let mut train_skipped = 0usize;
    for (ui, u) in train_u.iter().enumerate() {
        bail_if_playing();
        if ui % 10 == 0 { eprintln!("train pass: unit {ui}/{} ({:.0}s)", train_u.len(), t_tr.elapsed().as_secs_f32()); }
        let al = build_stream(u, Split::Train, false, true);
        train_skipped += al.skipped;
        let texts: Vec<&str> = al.lines.iter().map(|l| l.text.as_str()).collect();
        let (ms, ends) = states(&lm, &texts, &line_spans(&al), GATE_LAYER, dim, true);
        let (x, y, _) = gate_rows(&al, &ms, &ends, dim);
        gate_data.push(GateData { x, y });
    }
    let train_secs = t_tr.elapsed().as_secs_f64();
    let hid1 = (HID_NS.load(std::sync::atomic::Ordering::Relaxed), HID_TEXTS.load(std::sync::atomic::Ordering::Relaxed));
    let train_hid_per_unit_stream = (hid1.0 - hid0.0) as f64 * 1e-9 / (train_u.len() as f64).max(1.0);
    eprintln!("train pass done: {train_secs:.0}s; hidden-state time {:.2}s per Train unit-stream (1 layer)", train_hid_per_unit_stream);

    // ---- bind gate: z-score with Train statistics, train 3 seeds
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
    let arms: Vec<Arm> = vec![Arm::Oracle, Arm::Word, Arm::Lex, Arm::Bind(0), Arm::Bind(1), Arm::Bind(2), Arm::BindTrue];
    for (ui, u) in test_u.iter().enumerate() {
        bail_if_playing();
        if ui % 5 == 0 { eprintln!("test: unit {ui}/{} ({:.0}s)", test_u.len(), t_te.elapsed().as_secs_f32()); }
        for (stream_name, alias) in [("alias", true), ("control", false)] {
            let st = build_stream(u, Split::Test, true, alias);
            test_skipped += st.skipped; test_writes += st.n_writes;
            let texts: Vec<&str> = st.lines.iter().map(|l| l.text.as_str()).collect();
            let (ms, ends) = states(&lm, &texts, &line_spans(&st), GATE_LAYER, dim, true);
            let mut coded = lex_coded(&st, &mut lex);
            let (mut x, y, idx) = gate_rows(&st, &ms, &ends, dim);
            zapply(&mut x, &zs, din);
            let nl = st.lines.len();
            for s in 0..3 {
                let p = gate_probs(&gates[s], &x);
                let mut per_line: Vec<Vec<(usize, usize)>> = vec![Vec::new(); nl];
                for (k, &(li, i, j)) in idx.iter().enumerate() {
                    let pred = p[k] > 0.5;
                    if pred { per_line[li].push((i, j)); }
                    if alias { test_pr[s].add(pred, y[k]); } else if pred { control_false_binds[s] += 1; }
                }
                coded.gate.push(per_line);
            }
            let mut by_arm: HashMap<&'static str, Out> = HashMap::new();
            for &arm in &arms {
                let o = run_arm(&st, Some(&coded), arm, TAU);
                if matches!(arm, Arm::Word | Arm::Lex) { by_arm.insert(arm.label(), o.clone()); }
                writeln!(rows, "{}", serde_json::json!({"unit": ui, "domain": u.domain.label(), "n_events": u.n_events, "stream": stream_name, "arm": arm.label(), "gate_seed": arm.seed(),
                    "now_exact": o.now_exact, "now_n": o.now_n, "past_exact": o.past_exact, "past_n": o.past_n, "combined": o.combined(),
                    "addresses_opened": o.addrs, "true_entities_mentioned": o.true_ents, "false_merges": o.false_merges, "splits": o.splits})).unwrap();
            }
            let (w, l) = (&by_arm["WORD"], &by_arm["LEX"]);
            if (w.now_exact, w.now_n, w.past_exact, w.past_n, w.addrs) != (l.now_exact, l.now_n, l.past_exact, l.past_n, l.addrs) {
                rows.flush().ok();
                eprintln!("ERROR: LEX differs from WORD on unit {ui} ({:?}) stream {stream_name}: WORD {:?} LEX {:?} (the lexical code collides or splits)", u.domain, w, l);
                std::process::exit(4);
            }
        }
    }
    let test_secs = t_te.elapsed().as_secs_f64();
    let hid1 = (HID_NS.load(std::sync::atomic::Ordering::Relaxed), HID_TEXTS.load(std::sync::atomic::Ordering::Relaxed));
    let test_hid_per_unit_stream = (hid1.0 - hid0.0) as f64 * 1e-9 / (2.0 * test_u.len() as f64).max(1.0);
    for s in 0..3 { eprintln!("gate seed {s} Test: precision {:.3} recall {:.3}", test_pr[s].tp as f64 / (test_pr[s].tp + test_pr[s].fp).max(1) as f64, test_pr[s].tp as f64 / (test_pr[s].tp + test_pr[s].fn_).max(1) as f64); }

    let summary = serde_json::json!({
        "args": v, "n_train_units": train_u.len(), "n_test_units": test_u.len(), "epochs": epochs, "model": name, "dim": dim,
        "gate_layer_block": GATE_LAYER, "tau": TAU, "k": K, "code_dim": CODE_DIM, "proj_seed": PROJ_SEED, "code": "lexical: 64 FNV-1a positions of the lower-cased word",
        "alias_lists": {"people_train": PEOPLE_TRAIN, "people_test": PEOPLE_TEST, "inventory_train": INV_TRAIN, "inventory_test": INV_TEST},
        "wordings": {"train": BIND_TRAIN, "test": BIND_TEST},
        "gate": {"train": (0..3).map(|s| train_pr[s].json()).collect::<Vec<_>>(), "test": (0..3).map(|s| test_pr[s].json()).collect::<Vec<_>>(),
            "control_stream_test_false_binds": control_false_binds, "train_positive_pairs": n_pos, "train_negative_pairs": n_neg},
        "skipped_writes": {"train_alias_stream": train_skipped, "test_per_stream_total": test_skipped, "test_writes_total_both_streams": test_writes},
        "timings": {"train_pass_secs": train_secs, "train_hidden_secs_per_unit_stream_1layer": train_hid_per_unit_stream,
            "gate_train_secs_3seeds": gate_secs, "test_pass_secs": test_secs, "test_hidden_secs_per_unit_stream": test_hid_per_unit_stream,
            "wall_secs": t_all.elapsed().as_secs_f64(), "peak_rss_kb": rss_kb()},
    });
    std::fs::write(out.join("summary.json"), serde_json::to_string_pretty(&summary).unwrap()).unwrap();
    eprintln!("done: wall {:.0}s, peak RSS {} MB", t_all.elapsed().as_secs_f32(), rss_kb() / 1024);
}
