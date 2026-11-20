//! RT-1 (docs/design/rt1-propara.md): the state memory on real text (ProPara). Does the memory know WHEN each
//! participant changed? Arms: MENTION (rule), SYN (VAR-3's DISCOVERED-WIDE-V2 write policy, zero-shot), PP
//! (query-conditioned MLP trained on ProPara train), ORACLE (gold). Reader-free questions: for every
//! participant and every step k = 1..n, the sentence that last changed it at or before k, or none.
//!
//!   MODGRAD_BACKEND=cpu rt1 --data DIR/emnlp18 --out DIR
//!       [--vocab benchmarks/ent1b/vocab/vocab.txt --vocab-hash benchmarks/ent1b/vocab/vocab.sha256]
//!       [--wordings benchmarks/var3/wordings.json --wordings-hash benchmarks/var3/wordings.sha256]
//!       [--syn-train-episodes 100] [--syn-epochs 30] [--epochs 30]
//!       [--train-paragraphs N] [--test-paragraphs N] [--dev-paragraphs N]
//!   --smoke: few paragraphs, few SYN units / epochs, no hash checks, and every Test-split number redacted
//!            (rows carry ids only; summary arms are null). MENTION / ORACLE on dev paragraphs stay unredacted
//!            (dev selects nothing) so the scorer can be validated against benchmarks/rt1/mention_check.py.
//!
//! The data files are JSON Lines (one paragraph object per line; a JSON list is also accepted). The VAR-2/3
//! helpers below are copied verbatim from `var2.rs` (a binary cannot be imported); var2 is untouched.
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
use modgrad_lm_memory_bench::slots::{attr_id, find_word, key_of, sigmoid, train_policy, Cand, Mlp, UnitData, LAYER, N_ATTR};
use modgrad_lm_memory_bench::state_track::{build_split, build_split_v, build_split_w, is_heldout_form, slot_entities, Domain, Split, Unit, Wordings, DOMAINS};

// ================================================================ copied from var2.rs

const NEW_PEOPLE: [&str; 8] = ["Lena", "Omar", "Petra", "Hugo", "Yuki", "Dario", "Nadia", "Felix"];
const NEW_ITEMS: [&str; 12] = ["vase", "coin", "mug", "diary", "glove", "radio", "candle", "atlas", "brooch", "pencil", "clock", "teapot"];

fn new_names(d: Domain) -> &'static [&'static str] { match d { Domain::People => &NEW_PEOPLE, Domain::Inventory => &NEW_ITEMS, Domain::Files => unreachable!() } }
fn orig_names(d: Domain) -> Vec<String> { slot_entities(d).0.iter().map(|s| s.to_string()).collect() }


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

// ================================================================ ProPara data

/// One paragraph: sentences, participants (each a list of `;`-separated names, trimmed), states[p][0..=n].
struct Para { id: String, sents: Vec<String>, names: Vec<Vec<String>>, states: Vec<Vec<String>> }

/// Read a ProPara grids file: JSON Lines (the shipped format) or one JSON list. Parsed only, never executed.
fn load_paras(path: &std::path::Path) -> Vec<Para> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let vals: Vec<serde_json::Value> = if text.trim_start().starts_with('[') {
        serde_json::from_str(&text).expect("json list")
    } else {
        text.lines().filter(|l| !l.trim().is_empty()).map(|l| serde_json::from_str(l).expect("json line")).collect()
    };
    let strs = |v: &serde_json::Value| -> Vec<String> { v.as_array().expect("array").iter().map(|x| x.as_str().expect("string").to_string()).collect() };
    vals.iter().map(|v| {
        let sents = strs(&v["sentence_texts"]);
        let parts = strs(&v["participants"]);
        let names: Vec<Vec<String>> = parts.iter().map(|p| p.split(';').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect()).collect();
        let states: Vec<Vec<String>> = v["states"].as_array().expect("states").iter().map(strs).collect();
        let id = v["para_id"].as_str().map(|s| s.to_string()).unwrap_or_else(|| v["para_id"].to_string());
        assert!(!sents.is_empty(), "paragraph {id}: no sentences");
        assert_eq!(states.len(), names.len(), "paragraph {id}: participants vs states");
        for (n, s) in names.iter().zip(&states) {
            assert!(!n.is_empty(), "paragraph {id}: participant with no name");
            assert_eq!(s.len(), sents.len() + 1, "paragraph {id}: states row length");
        }
        for s in &sents { assert!(!runs(s).is_empty(), "paragraph {id}: sentence without a word: {s:?}"); }
        Para { id, sents, names, states }
    }).collect()
}

/// Lower-cased whole words (ASCII-alphanumeric runs, as ENT-1's candidates) of all of a participant's names.
fn name_words(names: &[String]) -> HashSet<String> {
    names.iter().flat_map(|n| runs(n).into_iter().map(move |(s, l)| n[s..s + l].to_lowercase())).collect()
}

const KINDS: [&str; 4] = ["move", "create", "destroy", "unk"];
/// Change kind of a label transition a -> b (a != b): `?` on either side = "unk"; `-` -> x create; x -> `-` destroy; else move.
fn kind_of(a: &str, b: &str) -> usize {
    if a == "?" || b == "?" { 3 } else if a == "-" { 1 } else if b == "-" { 2 } else { 0 }
}

/// Gold and mention structure of a paragraph; index `[participant][k - 1]` for sentence k = 1..=n.
struct Gold { n: usize, kind: Vec<Vec<Option<usize>>>, named: Vec<Vec<bool>>, words: Vec<HashSet<String>>, sent_words: Vec<HashSet<String>> }

fn gold_of(p: &Para) -> Gold {
    let n = p.sents.len();
    let words: Vec<HashSet<String>> = p.names.iter().map(|x| name_words(x)).collect();
    let sent_words: Vec<HashSet<String>> = p.sents.iter().map(|s| runs(s).into_iter().map(|(a, l)| s[a..a + l].to_lowercase()).collect()).collect();
    let kind = p.states.iter().map(|st| (1..=n).map(|k| (st[k - 1] != st[k]).then(|| kind_of(&st[k - 1], &st[k]))).collect()).collect();
    let named = words.iter().map(|w| (0..n).map(|k| !w.is_disjoint(&sent_words[k])).collect()).collect();
    Gold { n, kind, named, words, sent_words }
}

// ================================================================ scoring

#[derive(Default, Clone)]
struct Cnt {
    now_e: usize, now_n: usize, past_e: usize, past_n: usize,
    tp: usize, fp: usize, fnn: usize,
    kind_tp: [usize; 4], kind_n: [usize; 4],
    /// index 0 = p named in sentence k, 1 = not named
    nm_tp: [usize; 2], nm_fp: [usize; 2], nm_n: [usize; 2],
}

/// Score write decisions `pred[p][k-1]`: the questions (last write at or before k, or none; exact) and the change detection.
fn evaluate(g: &Gold, pred: &[Vec<bool>]) -> Cnt {
    let mut c = Cnt::default();
    for (p, row) in g.kind.iter().enumerate() {
        let (mut lg, mut lp): (Option<usize>, Option<usize>) = (None, None);
        for k in 1..=g.n {
            let gold = row[k - 1];
            let w = pred[p][k - 1];
            if gold.is_some() { lg = Some(k); }
            if w { lp = Some(k); }
            let ok = (lg == lp) as usize;
            if k == g.n { c.now_e += ok; c.now_n += 1; } else { c.past_e += ok; c.past_n += 1; }
            let nm = if g.named[p][k - 1] { 0 } else { 1 };
            match (gold, w) {
                (Some(kd), true) => { c.tp += 1; c.kind_tp[kd] += 1; c.kind_n[kd] += 1; c.nm_tp[nm] += 1; c.nm_n[nm] += 1; }
                (Some(kd), false) => { c.fnn += 1; c.kind_n[kd] += 1; c.nm_n[nm] += 1; }
                (None, true) => { c.fp += 1; c.nm_fp[nm] += 1; }
                (None, false) => {}
            }
        }
    }
    c
}

fn cnt_json(c: &Cnt) -> serde_json::Value {
    let kinds: serde_json::Map<String, serde_json::Value> = (0..4).map(|i| (KINDS[i].to_string(), serde_json::json!([c.kind_tp[i], c.kind_n[i]]))).collect();
    let nm = |i: usize| serde_json::json!({"tp": c.nm_tp[i], "fp": c.nm_fp[i], "n_gold": c.nm_n[i]});
    serde_json::json!({"now_exact": c.now_e, "now_n": c.now_n, "past_exact": c.past_e, "past_n": c.past_n, "tp": c.tp, "fp": c.fp, "fn": c.fnn,
        "kind": kinds, "named": nm(0), "not_named": nm(1)})
}

fn ratio(a: usize, b: usize) -> Option<f64> { (b > 0).then(|| a as f64 / b as f64) }

/// Aggregate of one (arm, seed) over paragraphs: mean over paragraphs of the per-paragraph fractions (questions),
/// micro-pooled change detection. Flat name -> value (NaN-free: a missing denominator is omitted).
fn agg(rows: &[Cnt]) -> BTreeMap<String, f64> {
    let mut m = BTreeMap::new();
    let mean = |f: &dyn Fn(&Cnt) -> Option<f64>| -> Option<f64> { let v: Vec<f64> = rows.iter().filter_map(f).collect(); (!v.is_empty()).then(|| v.iter().sum::<f64>() / v.len() as f64) };
    let mut put = |k: &str, v: Option<f64>| if let Some(v) = v { m.insert(k.to_string(), v); };
    put("now", mean(&|c| ratio(c.now_e, c.now_n)));
    put("past", mean(&|c| ratio(c.past_e, c.past_n)));
    put("combined", mean(&|c| ratio(c.now_e + c.past_e, c.now_n + c.past_n)));
    let s = |f: &dyn Fn(&Cnt) -> usize| rows.iter().map(f).sum::<usize>();
    let (tp, fp, fnn) = (s(&|c| c.tp), s(&|c| c.fp), s(&|c| c.fnn));
    let (pr, rc) = (ratio(tp, tp + fp), ratio(tp, tp + fnn));
    put("precision", pr); put("recall", rc);
    put("f1", match (pr, rc) { (Some(p), Some(r)) if p + r > 0.0 => Some(2.0 * p * r / (p + r)), (Some(_), Some(_)) => Some(0.0), _ => None });
    for i in 0..4 { put(&format!("recall_{}", KINDS[i]), ratio(s(&|c| c.kind_tp[i]), s(&|c| c.kind_n[i]))); }
    for (i, nm) in ["named", "not_named"].iter().enumerate() {
        put(&format!("recall_{nm}"), ratio(s(&|c| c.nm_tp[i]), s(&|c| c.nm_n[i])));
        put(&format!("precision_{nm}"), ratio(s(&|c| c.nm_tp[i]), s(&|c| c.nm_tp[i] + c.nm_fp[i])));
        put(&format!("n_gold_{nm}"), Some(s(&|c| c.nm_n[i]) as f64));
    }
    put("n_gold", Some((tp + fnn) as f64)); put("n_pred", Some((tp + fp) as f64));
    put("paragraphs", Some(rows.len() as f64));
    m
}

// ================================================================ arms

fn pred_oracle(g: &Gold) -> Vec<Vec<bool>> { g.kind.iter().map(|r| r.iter().map(|k| k.is_some()).collect()).collect() }
fn pred_mention(g: &Gold) -> Vec<Vec<bool>> { g.named.clone() }

fn bail_if_playing() { if carried::user_playing() { eprintln!("dota2 is running: stopping (rerun to redo)"); std::process::exit(3); } }

// ---------------------------------------------------------------- SYN: VAR-3's DISCOVERED-WIDE-V2 write policies

struct SynModel { mlps: Vec<Mlp>, st: (Vec<f64>, Vec<f64>, f64), din: usize, check: serde_json::Value }

/// VAR-3's registered DISCOVERED-WIDE-V2 recipe (var2.rs main with `--wordings benchmarks/var3/wordings.json`): the
/// same Train units (level 1 and level-2 wordings), PEOPLE on their original lines, INVENTORY renamed onto the
/// 147-word vocabulary, discovered candidates, this arm's own z-score statistics, three SUP write policies.
fn syn_train(lm: &FrozenLm, vocab: &[String], wordings: &Wordings, n_train: usize, epochs: usize, registered: bool) -> SynModel {
    let dim = lm.model.config.model_dim.get();
    let din = 2 * dim + 1;
    let doms = [Domain::People, Domain::Inventory];
    let train_u = build_split_v(&doms, n_train, &[40, 60, 80], 1, Split::Train, 1);
    let train_u2 = build_split_w(&doms, n_train, &[40, 60, 80], 1, Split::Train, 2, Some(wordings));
    assert_level2_is_level1_worlds(&train_u, &train_u2);
    assert_new_names_absent(&train_u2, "Train level 2");
    assert_no_heldout_cues(&train_u2);
    assert_new_names_absent(&train_u, "Train");
    let t0 = std::time::Instant::now();
    let mut ds: Vec<UnitData> = Vec::new();
    for (i, u) in train_u.iter().enumerate() {
        bail_if_playing();
        if i % 10 == 0 { eprintln!("SYN train features: unit {i}/{} ({:.0}s)", train_u.len(), t0.elapsed().as_secs_f32()); }
        if u.domain == Domain::Inventory {
            let (rl, ru) = renamed_train(&train_u2[i], vocab);
            let (toks, hid) = hidden(lm, &rl);
            let sp = spans(u.domain, &u.ep.changes, &rl, &ru, true);
            ds.push(build_ud(lm, u.domain, &sp, &rl, &toks, &hid, dim));
        } else {
            let (lines, used) = (unit_lines(u), orig_names(u.domain));
            let (toks, hid) = hidden(lm, &lines);
            let sp = spans(u.domain, &u.ep.changes, &lines, &used, true);
            ds.push(build_ud(lm, u.domain, &sp, &lines, &toks, &hid, dim));
        }
    }
    let st = stats(&ds, din);
    zscore(&mut ds, &st, din);
    bail_if_playing();
    let t_pol = std::time::Instant::now();
    let mlps: Vec<Mlp> = (0..3u64).into_par_iter().map(|s| train_policy("SUP", "DISCOVERED-WIDE-V2", din, s, epochs, 1e-3, &ds, &train_u2)).collect();
    eprintln!("SYN policy training: {:.1}s for 3 seeds", t_pol.elapsed().as_secs_f64());
    // Train write statistics, as var2's `DISCOVERED-WIDE-V2 Train write seed s` lines: distinct (word, attribute, event) writes.
    let mut seeds = Vec::new();
    for (s, m) in mlps.iter().enumerate() {
        let (mut tn, mut tw, mut hit) = (0usize, 0usize, 0usize);
        for d in &ds {
            let z = m.forward(&d.x).1;
            let mut truth: HashSet<(usize, usize, usize)> = HashSet::new();
            let mut wr: HashSet<(usize, usize, usize)> = HashSet::new();
            for (i, c) in d.cands.iter().enumerate() { for a in 0..d.n_attr {
                if d.y[i][a] { truth.insert((c.event, c.entity, a)); }
                if z[i * N_ATTR + attr_id(d.domain, a)] > 0.0 { wr.insert((c.event, c.entity, a)); }
            } }
            tn += truth.len(); tw += wr.len(); hit += wr.intersection(&truth).count();
        }
        let (rec, prec) = (hit as f64 / tn.max(1) as f64, hit as f64 / tw.max(1) as f64);
        eprintln!("SYN (DISCOVERED-WIDE-V2) Train write seed {s}: recall {rec:.3} precision {prec:.3} ({tn} true changes, {tw} writes)");
        seeds.push((tn, tw, rec, prec));
    }
    // VAR-3's run.err (benchmarks/var3/run.err lines 101-103): (true changes, writes, recall, precision) at 3 decimals.
    let want: [(usize, usize, f64, f64); 3] = [(11499, 11555, 0.998, 0.993), (11499, 11517, 0.996, 0.994), (11499, 11517, 0.996, 0.994)];
    let r3 = |x: f64| (x * 1000.0).round() / 1000.0;
    let same: Vec<bool> = seeds.iter().zip(&want).map(|(g, w)| g.0 == w.0 && g.1 == w.1 && r3(g.2) == w.2 && r3(g.3) == w.3).collect();
    let verdict = if !registered { "NOT APPLICABLE (not the registered 100 episodes / 30 epochs)".to_string() }
        else if same.iter().all(|&b| b) { "PASS".to_string() } else { "FAIL (bf16 CPU forward can differ across machines; compare on the VAR-3 machine)".to_string() };
    eprintln!("SYN reproduction of VAR-3 DISCOVERED-WIDE-V2 Train write counts: {verdict}");
    let check = serde_json::json!({"verdict": verdict, "registered_args": registered, "got": seeds.iter().map(|g| serde_json::json!({"true_changes": g.0, "writes": g.1, "recall": g.2, "precision": g.3})).collect::<Vec<_>>(),
        "want_var3_run_err": want.iter().map(|w| serde_json::json!({"true_changes": w.0, "writes": w.1, "recall": w.2, "precision": w.3})).collect::<Vec<_>>(), "seed_matches": same,
        "note": "var3/run/weights.json holds only the CEM drop weights, so the MLPs are retrained; equality is checked on the Train write counts (integers) and 3-decimal rates printed by VAR-3's run.err"});
    SynModel { mlps, st, din, check }
}

/// SYN on a ProPara paragraph: candidates = every whole word of each sentence (sentences encoded alone, as VAR-3's
/// lines); a write on the location attribute (logit 2, `attr_id(Inventory, 0)`) under a word that is one of p's name
/// words is a write for p at that sentence. One prediction matrix per seed.
fn syn_predict(lm: &FrozenLm, m: &SynModel, p: &Para, g: &Gold) -> Vec<Vec<Vec<bool>>> {
    let dim = lm.model.config.model_dim.get();
    let (toks, hid) = hidden(lm, &p.sents);
    let mut sp = Spans { v: Vec::new(), vocab: Vec::new() };
    let mut word_of: Vec<String> = Vec::new();
    for (e, line) in p.sents.iter().enumerate() {
        for (s, l) in runs(line) {
            sp.v.push(Span { event: e, s, len: l, id: 0, y: vec![false], first: false, tpl: false });
            word_of.push(line[s..s + l].to_lowercase());
        }
    }
    let mut ud = [build_ud(lm, Domain::Inventory, &sp, &p.sents, &toks, &hid, dim)];
    zscore(&mut ud, &m.st, m.din);
    let ud = &ud[0];
    m.mlps.iter().map(|mlp| {
        let z = mlp.forward(&ud.x).1;
        let mut pred = vec![vec![false; g.n]; g.words.len()];
        for (i, c) in ud.cands.iter().enumerate() {
            if z[i * N_ATTR + attr_id(Domain::Inventory, 0)] > 0.0 {
                for (pi, w) in g.words.iter().enumerate() { if w.contains(&word_of[i]) { pred[pi][c.event] = true; } }
            }
        }
        pred
    }).collect()
}

// ---------------------------------------------------------------- PP: query-conditioned features

/// Features of every (p, k): `sentences 1..k` joined by a space, then `\n` and p's first name, as one text.
/// (1) hidden of the last token, (2) hidden at the end of sentence k, (3) mean hidden of p's first mention
/// (first whole-word occurrence of any name word) in sentence k, else zeros, (4) the mention flag. Rows are p-major, k = 1..=n.
fn pp_features(lm: &FrozenLm, p: &Para, g: &Gold) -> UnitData {
    let dim = lm.model.config.model_dim.get();
    let n = g.n;
    // byte start of each sentence in the space-joined text
    let mut start = Vec::with_capacity(n);
    let mut off = 0;
    for s in &p.sents { start.push(off); off += s.len() + 1; }
    let mut texts: Vec<String> = Vec::new();
    for pi in 0..p.names.len() { for k in 1..=n {
        let mut t = p.sents[..k].join(" ");
        t.push('\n');
        t.push_str(&p.names[pi][0]);
        texts.push(t);
    } }
    let toks: Vec<Vec<u32>> = texts.iter().map(|t| lm.encode(t)).collect();
    let hid = lm.token_hidden_packed(&toks, LAYER);
    let (mut x, mut y, mut cands) = (Vec::with_capacity(texts.len() * (3 * dim + 1)), Vec::new(), Vec::new());
    for pi in 0..p.names.len() { for k in 1..=n {
        let ti = pi * n + (k - 1);
        let (text, t, h) = (&texts[ti], toks[ti].len(), &hid[ti]);
        let mut f = vec![0.0f32; 3 * dim + 1];
        f[..dim].copy_from_slice(&h[(t - 1) * dim..t * dim]);
        let end_sent = start[k - 1] + p.sents[k - 1].len();
        let e = lm.encode(&text[..end_sent]).len().saturating_sub(1).min(t - 1);
        f[dim..2 * dim].copy_from_slice(&h[e * dim..(e + 1) * dim]);
        if let Some((s, l)) = runs(&p.sents[k - 1]).into_iter().find(|&(s, l)| g.words[pi].contains(&p.sents[k - 1][s..s + l].to_lowercase())) {
            let o = start[k - 1] + s;
            let a = lm.encode(&text[..o]).len().min(t - 1);
            let b = lm.encode(&text[..o + l]).len().clamp(a + 1, t);
            for tk in a..b { for j in 0..dim { f[2 * dim + j] += h[tk * dim + j] / (b - a) as f32; } }
            f[3 * dim] = 1.0;
        }
        debug_assert_eq!(f[3 * dim] == 1.0, g.named[pi][k - 1]);
        x.extend_from_slice(&f);
        y.push(vec![g.kind[pi][k - 1].is_some()]);
        cands.push(Cand { event: k - 1, entity: pi, first: true, heldout_tpl: false });
    } }
    UnitData { domain: Domain::Inventory, cands, x, y, n_attr: 1 }
}

/// SUP on the change labels, one live logit (index 2 = `attr_id(Inventory, 0)`; the other two outputs get no gradient),
/// mirroring `slots::train_policy`'s SUP loop: per-epoch shuffle (`SimpleRng::new(seed + 77)`), one Adam step per paragraph,
/// BCE averaged over the paragraph's rows, last epoch kept.
fn pp_train(din: usize, seed: u64, epochs: usize, lr: f32, train: &[UnitData]) -> Mlp {
    let mut m = Mlp::new(din, seed);
    let mut order: Vec<usize> = (0..train.len()).collect();
    let mut rng = SimpleRng::new(seed + 77);
    for ep in 0..epochs {
        for i in (1..order.len()).rev() { let j = rng.below(i + 1); order.swap(i, j); }
        let mut tot = 0.0f64;
        for &ui in &order {
            let d = &train[ui];
            let (pre, z) = m.forward(&d.x);
            let mut dz = vec![0.0f32; z.len()];
            let k = d.cands.len().max(1) as f32;
            for i in 0..d.cands.len() {
                let g = attr_id(d.domain, 0);
                let p = sigmoid(z[i * N_ATTR + g]);
                let y = if d.y[i][0] { 1.0 } else { 0.0 };
                tot -= (if d.y[i][0] { p } else { 1.0 - p }).max(1e-9).ln() as f64 / k as f64;
                dz[i * N_ATTR + g] = (p - y) / k;
            }
            m.step(&d.x, &pre, &dz, lr);
        }
        if ep % 5 == 4 || ep + 1 == epochs { eprintln!("PP s{seed} epoch {} mean loss {:.4}", ep + 1, tot / train.len() as f64); }
    }
    m
}

fn pp_predict(m: &Mlp, d: &UnitData, n_part: usize, n: usize) -> Vec<Vec<bool>> {
    let z = m.forward(&d.x).1;
    let g = attr_id(d.domain, 0);
    (0..n_part).map(|p| (0..n).map(|k| z[(p * n + k) * N_ATTR + g] > 0.0).collect()).collect()
}

// ================================================================ main

fn main() {
    let v: Vec<String> = std::env::args().skip(1).collect();
    let val = |k: &str| v.iter().position(|a| a == k).and_then(|i| v.get(i + 1).cloned());
    let num = |k: &str, d: usize| val(k).map_or(d, |x| x.parse().unwrap());
    let smoke = v.iter().any(|a| a == "--smoke");
    let data = PathBuf::from(val("--data").expect("--data DIR (the emnlp18 directory)"));
    let out = PathBuf::from(val("--out").expect("--out DIR"));
    std::fs::create_dir_all(&out).unwrap();
    let syn_train_n = num("--syn-train-episodes", if smoke { 4 } else { 100 });
    let syn_epochs = num("--syn-epochs", if smoke { 2 } else { 30 });
    let pp_epochs = num("--epochs", if smoke { 2 } else { 30 });
    let registered = !smoke && syn_train_n == 100 && syn_epochs == 30;
    let lim = |k: &str, d: usize| num(k, if smoke { d } else { usize::MAX });
    let (n_tr, n_te, n_dev) = (lim("--train-paragraphs", 6), lim("--test-paragraphs", 4), lim("--dev-paragraphs", 4));
    let t_all = std::time::Instant::now();
    bail_if_playing();

    let take = |mut v: Vec<Para>, n: usize| { v.truncate(n); v };
    let train = take(load_paras(&data.join("grids.v1.train.json")), n_tr);
    let dev = take(load_paras(&data.join("grids.v1.dev.json")), n_dev);
    let test = take(load_paras(&data.join("grids.v1.test.json")), n_te);
    let (g_tr, g_dev, g_te): (Vec<Gold>, Vec<Gold>, Vec<Gold>) = (train.iter().map(gold_of).collect(), dev.iter().map(gold_of).collect(), test.iter().map(gold_of).collect());
    eprintln!("paragraphs: train {} dev {} test {}", train.len(), dev.len(), test.len());

    // data statistics (Train always; Test only outside smoke)
    let data_stats = |ps: &[Para], gs: &[Gold]| {
        let mut kinds = [0usize; 4];
        let (mut parts, mut multi, mut never, mut qs, mut changes, mut named_changes) = (0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
        for (p, g) in ps.iter().zip(gs) {
            for pi in 0..p.names.len() {
                parts += 1;
                if p.names[pi].len() > 1 { multi += 1; }
                if g.named[pi].iter().all(|&b| !b) { never += 1; }
                for k in 0..g.n { qs += 1; if let Some(kd) = g.kind[pi][k] { kinds[kd] += 1; changes += 1; if g.named[pi][k] { named_changes += 1; } } }
            }
        }
        serde_json::json!({"paragraphs": ps.len(), "participants": parts, "multi_name_participants": multi, "never_named_participants": never,
            "questions": qs, "changes": changes, "changes_named": named_changes, "changes_by_kind": KINDS.iter().zip(kinds).map(|(k, n)| (k.to_string(), n)).collect::<BTreeMap<_, _>>()})
    };

    let name = "HuggingFaceTB/SmolLM2-360M";
    let snap = hf_cache_snapshot(name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let lm = FrozenLm { model: load_hf_llama_family_bf16(&snap, 4096, None).unwrap(), tok, name: name.into() };
    let dim = lm.model.config.model_dim.get();

    // ---- SYN: retrain VAR-3's DISCOVERED-WIDE-V2 policies
    let vocab_path = val("--vocab").unwrap_or("benchmarks/ent1b/vocab/vocab.txt".into());
    let wordings_path = val("--wordings").unwrap_or("benchmarks/var3/wordings.json".into());
    let vocab = load_vocab(&vocab_path, &val("--vocab-hash").unwrap_or("benchmarks/ent1b/vocab/vocab.sha256".into()), smoke);
    let (wordings, wordings_sha) = load_wordings(&wordings_path, &val("--wordings-hash").unwrap_or("benchmarks/var3/wordings.sha256".into()), smoke);
    let vocab_sha = sha256_hex(&std::fs::read(&vocab_path).unwrap());
    let t_syn = std::time::Instant::now();
    let syn = syn_train(&lm, &vocab, &wordings, syn_train_n, syn_epochs, registered);
    let syn_train_secs = t_syn.elapsed().as_secs_f64();

    // ---- predictions per arm: (arm, seed, per-paragraph prediction matrices)
    let t_syn_app = std::time::Instant::now();
    let mut syn_pred: Vec<Vec<Vec<Vec<bool>>>> = vec![Vec::new(); 3]; // [seed][para]
    for (p, g) in test.iter().zip(&g_te) {
        bail_if_playing();
        for (s, pr) in syn_predict(&lm, &syn, p, g).into_iter().enumerate() { syn_pred[s].push(pr); }
    }
    let syn_apply_secs = t_syn_app.elapsed().as_secs_f64();
    let syn_check = syn.check.clone();
    drop(syn);

    // ---- PP
    let t_pp = std::time::Instant::now();
    let din = 3 * dim + 1;
    let mut tr_ud: Vec<UnitData> = Vec::new();
    for (i, (p, g)) in train.iter().zip(&g_tr).enumerate() {
        bail_if_playing();
        if i % 20 == 0 { eprintln!("PP train features: paragraph {i}/{} ({:.0}s)", train.len(), t_pp.elapsed().as_secs_f32()); }
        tr_ud.push(pp_features(&lm, p, g));
    }
    let mut te_ud: Vec<UnitData> = Vec::new();
    for (i, (p, g)) in test.iter().zip(&g_te).enumerate() {
        bail_if_playing();
        if i % 20 == 0 { eprintln!("PP test features: paragraph {i}/{} ({:.0}s)", test.len(), t_pp.elapsed().as_secs_f32()); }
        te_ud.push(pp_features(&lm, p, g));
    }
    let feat_secs = t_pp.elapsed().as_secs_f64();
    let st = stats(&tr_ud, din);
    zscore(&mut tr_ud, &st, din);
    zscore(&mut te_ud, &st, din);
    let pos: usize = tr_ud.iter().map(|d| d.y.iter().filter(|y| y[0]).count()).sum();
    let rows_tr: usize = tr_ud.iter().map(|d| d.cands.len()).sum();
    eprintln!("PP Train rows {rows_tr}, positive {pos}");
    let mlps: Vec<Mlp> = (0..3u64).into_par_iter().map(|s| pp_train(din, s, pp_epochs, 1e-3, &tr_ud)).collect();
    let pp_pred: Vec<Vec<Vec<Vec<bool>>>> = mlps.iter().map(|m| te_ud.iter().zip(&test).zip(&g_te).map(|((d, p), g)| pp_predict(m, d, p.names.len(), g.n)).collect()).collect();
    let pp_secs = t_pp.elapsed().as_secs_f64();

    // ---- rows: (split, para index, arm, seed) -> Cnt
    let mut rows = std::fs::File::create(out.join("rows.jsonl")).unwrap();
    let mut test_cnt: BTreeMap<(String, i64), Vec<Cnt>> = BTreeMap::new(); // (arm, seed or -1)
    let mut dev_cnt: BTreeMap<(String, i64), Vec<Cnt>> = BTreeMap::new();
    let mut emit = |split: &str, p: &Para, g: &Gold, arm: &str, seed: Option<usize>, pred: &[Vec<bool>], redact: bool| {
        let c = evaluate(g, pred);
        let mut j = serde_json::json!({"split": split, "para_id": p.id, "arm": arm, "seed": seed, "n_sentences": g.n, "n_participants": p.names.len()});
        if redact { j["redacted"] = serde_json::json!(true); } else {
            if let serde_json::Value::Object(m) = cnt_json(&c) { for (k, x) in m { j[k] = x; } }
            let tgt = if split == "test" { &mut test_cnt } else { &mut dev_cnt };
            tgt.entry((arm.to_string(), seed.map_or(-1, |s| s as i64))).or_default().push(c);
        }
        writeln!(rows, "{j}").unwrap();
    };
    for (p, g) in dev.iter().zip(&g_dev) {
        emit("dev", p, g, "ORACLE", None, &pred_oracle(g), false);
        emit("dev", p, g, "MENTION", None, &pred_mention(g), false);
    }
    for (i, (p, g)) in test.iter().zip(&g_te).enumerate() {
        emit("test", p, g, "ORACLE", None, &pred_oracle(g), smoke);
        emit("test", p, g, "MENTION", None, &pred_mention(g), smoke);
        for s in 0..3 {
            emit("test", p, g, "SYN", Some(s), &syn_pred[s][i], smoke);
            emit("test", p, g, "PP", Some(s), &pp_pred[s][i], smoke);
        }
    }
    drop(emit);

    // ---- summary
    let arm_json = |cnt: &BTreeMap<(String, i64), Vec<Cnt>>| -> serde_json::Value {
        let mut o = serde_json::Map::new();
        for arm in ["ORACLE", "MENTION", "SYN", "PP"] {
            let keys: Vec<i64> = cnt.keys().filter(|k| k.0 == arm).map(|k| k.1).collect();
            if keys.is_empty() { continue; }
            let per: Vec<BTreeMap<String, f64>> = keys.iter().map(|&s| agg(&cnt[&(arm.to_string(), s)])).collect();
            let mut mean: BTreeMap<String, f64> = BTreeMap::new();
            for k in per[0].keys() { let xs: Vec<f64> = per.iter().filter_map(|m| m.get(k)).cloned().collect(); mean.insert(k.clone(), xs.iter().sum::<f64>() / xs.len() as f64); }
            o.insert(arm.into(), serde_json::json!({"seeds": keys, "per_seed": per, "mean_over_seeds": mean}));
        }
        serde_json::Value::Object(o)
    };
    let summary = serde_json::json!({
        "args": v, "smoke": smoke, "registered_syn_args": registered, "scores": "fractions in 0..1; accuracy = mean over paragraphs of per-paragraph exact fraction; precision/recall/F1 pooled over (participant, sentence) pairs",
        "kinds": KINDS, "wordings_sha256": wordings_sha, "vocab_sha256": vocab_sha,
        "train_data": data_stats(&train, &g_tr), "test_data": if smoke { serde_json::json!("redacted (smoke)") } else { data_stats(&test, &g_te) },
        "syn_reproduction_of_var3": syn_check,
        "arms_test": if smoke { serde_json::json!("REDACTED (smoke)") } else { arm_json(&test_cnt) },
        "arms_dev_validity": arm_json(&dev_cnt),
        "pp": {"train_rows": rows_tr, "train_positive": pos, "din": din, "epochs": pp_epochs},
        "timings": {"syn_train_secs": syn_train_secs, "syn_apply_secs": syn_apply_secs, "pp_feature_secs": feat_secs, "pp_total_secs": pp_secs, "wall_secs": t_all.elapsed().as_secs_f64()},
    });
    std::fs::write(out.join("summary.json"), serde_json::to_string_pretty(&summary).unwrap()).unwrap();
    eprintln!("done: wall {:.0}s", t_all.elapsed().as_secs_f32());
}
