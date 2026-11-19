//! EXT-0b (docs/design/ext0-ask-the-model.md, section "EXT-0b"): EXT-0 with a per-domain prompt. Each domain gets its own
//! question line and two examples of that domain (Train sentence forms, original names). Three written candidate
//! questions per domain are scored on Train lines only (phase 1: 600 Train lines per domain, INVENTORY units renamed with
//! the 147-word vocabulary as ENT-1b's `renamed_train`); the best Train top-1 is fixed per domain (ties a > b > c) and
//! written to selection.json BEFORE any Test line is scored. Phase 2 scores ENT-1b's renamed Test exactly as EXT-0.
//!
//!   MODGRAD_BACKEND=cpu ext0b --out DIR [--vocab benchmarks/ent1b/vocab/vocab.txt] [--units 60] [--smoke]
//!       [--train-lines 600] [--test-limit N]
//!
//! `--smoke` redacts every Test-derived accuracy (stdout, summary, rows); Train selection accuracies are shown.
//! `--train-lines` / `--test-limit` (a strided Test subsample) exist only to make smoke runs short.
#![allow(dead_code)]

use std::collections::BTreeMap;
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use rayon::prelude::*;
use serde_json::json;

use modgrad_compute::neuron::SimpleRng;
use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::{CachePolicy, FrozenLm};
use modgrad_transformer::seq::LayerCache;
use modgrad_lm_memory_bench::carried;
use modgrad_lm_memory_bench::slots::find_word;
use modgrad_lm_memory_bench::state_track::{build_split, build_split_v, is_heldout_form, slot_entities, Domain, Split, Unit};


const VOCAB_SEED: u64 = 20261119;
const SEL_SEED: u64 = 0xE470_00B1;
const NEW_PEOPLE: [&str; 8] = ["Lena", "Omar", "Petra", "Hugo", "Yuki", "Dario", "Nadia", "Felix"];
const NEW_ITEMS: [&str; 12] = ["vase", "coin", "mug", "diary", "glove", "radio", "candle", "atlas", "brooch", "pencil", "clock", "teapot"];
const EXAMPLE_SEED: u64 = 0xE470_0001;
/// The candidate questions, fixed in the pre-registration (exact strings). Index 0/1/2 = a/b/c.
const Q_INV: [&str; 3] = ["Which object was moved or thrown away?", "The item this line is about:", "What thing changed place?"];
const Q_PEO: [&str; 3] = ["Who moved, or got a new boss?", "The person whose place or boss changed:", "Which person changed place or manager?"];
const CAND_ID: [&str; 3] = ["a", "b", "c"];
fn questions(d: Domain) -> &'static [&'static str; 3] { match d { Domain::Inventory => &Q_INV, Domain::People => &Q_PEO, Domain::Files => unreachable!() } }

/// FrozenLm is only read during scoring (its position encodings hold immutable tables, no interior mutability),
/// but the `dyn PositionEncoding` box carries no `Sync` bound; this local wrapper shares it across rayon threads.
struct Sh<'a>(&'a FrozenLm);
unsafe impl Sync for Sh<'_> {}
impl<'a> Sh<'a> { fn get(&self) -> &'a FrozenLm { self.0 } }

fn new_names(d: Domain) -> &'static [&'static str] { match d { Domain::People => &NEW_PEOPLE, Domain::Inventory => &NEW_ITEMS, Domain::Files => unreachable!() } }
fn orig_names(d: Domain) -> Vec<String> { slot_entities(d).0.iter().map(|s| s.to_string()).collect() }
fn dom_name(d: Domain) -> &'static str { match d { Domain::People => "PEOPLE", Domain::Inventory => "INVENTORY", Domain::Files => "FILES" } }

/// Maximal ASCII-alphanumeric runs of `line`: (byte start, byte length). (As ent1b.)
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

/// Whole-word replacement of `from[i]` by `to[i]`, one pass. (As ent1b.)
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

/// Entity index named by a change-log key, None for container keys.
fn key_entity(d: Domain, key: &str) -> Option<usize> {
    let (names, suf) = slot_entities(d);
    names.iter().position(|n| suf.iter().any(|s| format!("{n}{s}") == key))
}

/// Per line of `u`: the original-name entity indices whose state the line changed (deduplicated, sorted).
fn changed_entities(u: &Unit, n_lines: usize) -> Vec<Vec<usize>> {
    let mut v = vec![Vec::new(); n_lines];
    for (ev, key) in &u.ep.changes {
        if let Some(e) = key_entity(u.domain, key) { if !v[*ev].contains(&e) { v[*ev].push(e); } }
    }
    for x in &mut v { x.sort(); }
    v
}

struct Item { unit: usize, domain: Domain, event: usize, heldout: bool, line: String, truth: Vec<String> }

fn test_items(units: &[Unit]) -> Vec<Item> {
    let mut out = Vec::new();
    for u in units {
        let from = orig_names(u.domain);
        let orig = unit_lines(u);
        let ents = changed_entities(u, orig.len());
        for (e, ol) in orig.iter().enumerate() {
            let line = rename_line(ol, &from, new_names(u.domain));
            let truth: Vec<String> = ents[e].iter().map(|&i| new_names(u.domain)[i].to_string()).collect();
            assert!(!truth.is_empty(), "unit {} event {e}: no changed entity ({ol:?})", u.index);
            for t in &truth { assert!(find_word(&line, t).is_some(), "true entity {t} missing from line {line:?}"); }
            out.push(Item { unit: u.index, domain: u.domain, event: e, heldout: is_heldout_form(&line), line, truth });
        }
    }
    out
}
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

/// `n` distinct elements of `pool`, a seeded partial Fisher-Yates draw (as ent1b).
fn draw_distinct(pool: &[String], n: usize, seed: u64) -> Vec<String> {
    assert!(pool.len() >= n);
    let mut idx: Vec<usize> = (0..pool.len()).collect();
    let mut r = SimpleRng::new(seed);
    for i in 0..n { let j = i + r.below(idx.len() - i); idx.swap(i, j); }
    idx[..n].iter().map(|&i| pool[i].clone()).collect()
}

fn word_ok(w: &str) -> bool { (3..=12).contains(&w.len()) && w.bytes().all(|b| b.is_ascii_lowercase()) }

/// The 147-word vocabulary, SHA-256 checked against `hash_file` (as ent1b's `load_vocab`, minus the stream/Test-name
/// scans, which the pinned hash already covers).
fn load_vocab(path: &str, hash_file: &str) -> Vec<String> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("vocab {path}: {e}"));
    let got = sha256_hex(&bytes);
    let want = std::fs::read_to_string(hash_file).unwrap_or_else(|e| panic!("hash file {hash_file}: {e}"));
    let want = want.split_whitespace().next().expect("empty hash file").to_lowercase();
    assert_eq!(got, want, "vocabulary SHA-256 does not match {hash_file}");
    let text = String::from_utf8(bytes).expect("vocab utf-8");
    let v: Vec<String> = text.lines().map(|l| l.trim().to_string()).filter(|l| !l.is_empty()).collect();
    assert_eq!(v.len(), 147, "vocabulary has {} words, expected 147", v.len());
    assert!(v.windows(2).all(|w| w[0] < w[1]), "vocabulary must be sorted and duplicate-free");
    for w in &v { assert!(word_ok(w), "bad vocabulary word {w:?}"); }
    eprintln!("vocabulary hash OK: {got} ({} words)", v.len());
    v
}

/// A Train INVENTORY unit with its twelve item nouns replaced, whole word, by twelve distinct words of `pool`
/// (seed 20261119 + unit index), exactly as ent1b's `renamed_train`. Returns (lines, the names as they now appear).
fn renamed_train(u: &Unit, pool: &[String]) -> (Vec<String>, Vec<String>) {
    assert!(u.domain == Domain::Inventory);
    let from = orig_names(u.domain);
    let used = draw_distinct(pool, from.len(), VOCAB_SEED + u.index as u64);
    let to: Vec<&str> = used.iter().map(|s| s.as_str()).collect();
    let lines: Vec<String> = unit_lines(u).iter().map(|l| rename_line(l, &from, &to)).collect();
    for l in &lines { for n in &from { assert!(find_word(l, n).is_none(), "{n} remains in renamed Train line {l}"); } }
    (lines, used)
}

/// Two few-shot examples per domain from Train sentence forms, original Train names. Fixed seed (the EXT-0 draw: INVENTORY
/// first, then PEOPLE, one shared rng); a held-out-form line is never eligible; each example has one changed entity and
/// the two answers are distinct. Returns per domain [(line, answer)] and the (unit, event) ids used, so selection can
/// exclude them.
struct Examples { inv: Vec<(String, String)>, peo: Vec<(String, String)>, used: Vec<(Domain, usize, usize)> }

fn pick_examples() -> Examples {
    let train = build_split_v(&[Domain::People, Domain::Inventory], 20, &[40, 60, 80], 1, Split::Train, 1);
    let mut pool: BTreeMap<&'static str, Vec<(usize, usize, Domain, String, String)>> = BTreeMap::new();
    for u in &train {
        let lines = unit_lines(u);
        let ents = changed_entities(u, lines.len());
        let names = slot_entities(u.domain).0;
        for (e, l) in lines.iter().enumerate() {
            if is_heldout_form(l) || ents[e].len() != 1 { continue; }
            let ans = names[ents[e][0]].to_string();
            if find_word(l, &ans).is_none() { continue; }
            pool.entry(dom_name(u.domain)).or_default().push((u.index, e, u.domain, l.clone(), ans));
        }
    }
    let mut rng = SimpleRng::new(EXAMPLE_SEED);
    let mut take = |k: &str| -> Vec<(usize, usize, Domain, String, String)> {
        let v = pool.get_mut(k).expect("pool");
        for i in (1..v.len()).rev() { let j = rng.below(i + 1); v.swap(i, j); }
        let mut got: Vec<(usize, usize, Domain, String, String)> = Vec::new();
        for x in v.iter() { if got.len() < 2 && !got.iter().any(|g| g.4 == x.4) { got.push(x.clone()); } }
        got
    };
    let (inv, peo) = (take("INVENTORY"), take("PEOPLE"));
    assert!(inv.len() == 2 && peo.len() == 2);
    let used = inv.iter().chain(peo.iter()).map(|x| (x.2, x.0, x.1)).collect();
    let strip = |v: Vec<(usize, usize, Domain, String, String)>| v.into_iter().map(|x| (x.3, x.4)).collect::<Vec<_>>();
    Examples { inv: strip(inv), peo: strip(peo), used }
}

/// One prompt: the domain's question line, then two examples.
fn prompt_text(question: &str, ex: &[(String, String)]) -> String {
    let mut p = format!("{question}\n");
    for (l, a) in ex { p.push_str(&format!("Line: {l}\nChanged: {a}\n")); }
    p
}

/// Phase-1 lines: `n_lines` seeded-sampled Train lines of domain `d` (seed 1, level 1, 60 units, sentence forms only,
/// INVENTORY renamed with the vocabulary, PEOPLE original names), excluding the example lines.
fn train_items(d: Domain, n_lines: usize, pool: &[String], ex: &Examples) -> Vec<Item> {
    let units = build_split_v(&[d], 60, &[40, 60, 80], 1, Split::Train, 1);
    let mut all: Vec<Item> = Vec::new();
    for u in &units {
        let orig = unit_lines(u);
        let ents = changed_entities(u, orig.len());
        let (lines, names): (Vec<String>, Vec<String>) = match d {
            Domain::Inventory => renamed_train(u, pool),
            _ => (orig.clone(), orig_names(d)),
        };
        for (e, line) in lines.iter().enumerate() {
            if is_heldout_form(&orig[e]) || ex.used.contains(&(d, u.index, e)) { continue; }
            let truth: Vec<String> = ents[e].iter().map(|&i| names[i].clone()).collect();
            assert!(!truth.is_empty(), "Train unit {} event {e}: no changed entity", u.index);
            for t in &truth { assert!(find_word(line, t).is_some(), "true entity {t} missing from {line:?}"); }
            all.push(Item { unit: u.index, domain: d, event: e, heldout: false, line: line.clone(), truth });
        }
    }
    let mut rng = SimpleRng::new(SEL_SEED ^ d.index() as u64);
    for i in (1..all.len()).rev() { let j = rng.below(i + 1); all.swap(i, j); }
    assert!(all.len() >= n_lines, "only {} Train lines for {}", all.len(), dom_name(d));
    all.truncate(n_lines);
    all
}

struct Scored { words: Vec<String>, sc: Vec<f32>, order: Vec<usize>, rank: usize }

/// Score every whole word of `it.line` under `caches` (the prompt's prefix); mean log-prob of the word's tokens.
fn score_item(lm: &FrozenLm, caches: &[LayerCache], it: &Item) -> Scored {
    if carried::user_playing() { eprintln!("dota2 is running: stopping"); std::process::exit(3); }
    let prompt = lm.encode(&format!("Line: {}\nChanged:", it.line));
    let mut words: Vec<String> = Vec::new();
    for (s, l) in runs(&it.line) { let w = it.line[s..s + l].to_string(); if !words.contains(&w) { words.push(w); } }
    let conts: Vec<Vec<u32>> = words.iter().map(|w| lm.encode(&format!(" {w}"))).collect();
    let sc = lm.score_cached(caches, &prompt, &conts);
    let mut order: Vec<usize> = (0..words.len()).collect();
    order.sort_by(|&a, &b| sc[b].total_cmp(&sc[a]).then(a.cmp(&b)));
    let rank = order.iter().position(|&i| it.truth.contains(&words[i])).map(|p| p + 1).expect("a true word is a candidate");
    Scored { words, sc, order, rank }
}

/// Joint-vs-piecewise tokenisation check of `prefix` against `items` (as EXT-0): returns (mismatches, checked).
fn tok_check(lm: &FrozenLm, prefix: &str, items: &[Item]) -> (usize, usize) {
    let (mut bad, mut n) = (0, 0);
    let pt = lm.encode(prefix);
    for it in items {
        let r = format!("Line: {}\nChanged:", it.line);
        let rt = lm.encode(&r);
        n += 1;
        if lm.encode(&format!("{prefix}{r}")) != [pt.clone(), rt.clone()].concat() { bad += 1; }
        for (s, l) in runs(&it.line) {
            let w = &it.line[s..s + l];
            let sep = [pt.clone(), rt.clone(), lm.encode(&format!(" {w}"))].concat();
            n += 1;
            if lm.encode(&format!("{prefix}{r} {w}")) != sep { bad += 1; }
        }
    }
    (bad, n)
}

fn main() {
    let v: Vec<String> = std::env::args().skip(1).collect();
    let val = |k: &str| v.iter().position(|a| a == k).and_then(|i| v.get(i + 1).cloned());
    let smoke = v.iter().any(|a| a == "--smoke");
    let units: usize = val("--units").map_or(60, |x| x.parse().unwrap());
    let n_train_lines: usize = val("--train-lines").map_or(600, |x| x.parse().unwrap());
    let test_limit: Option<usize> = val("--test-limit").map(|x| x.parse().unwrap());
    let out = PathBuf::from(val("--out").expect("--out DIR"));
    std::fs::create_dir_all(&out).unwrap();
    if carried::user_playing() { eprintln!("dota2 is running: stopping (rerun to redo)"); std::process::exit(3); }
    let t_all = Instant::now();

    let vocab = load_vocab(&val("--vocab").unwrap_or("benchmarks/ent1b/vocab/vocab.txt".into()), &val("--vocab-hash").unwrap_or("benchmarks/ent1b/vocab/vocab.sha256".into()));
    let name = "HuggingFaceTB/SmolLM2-360M";
    let snap = hf_cache_snapshot(name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let lm = FrozenLm { model: load_hf_llama_family_bf16(&snap, 4096, None).unwrap(), tok, name: name.into() };
    let shl = Sh(&lm);

    let ex = pick_examples();
    let doms = [Domain::Inventory, Domain::People];
    let ex_of = |d: Domain| -> &Vec<(String, String)> { if d == Domain::Inventory { &ex.inv } else { &ex.peo } };
    let prefix_of = |d: Domain, c: usize| prompt_text(questions(d)[c], ex_of(d));

    // ---------------- Phase 1: prompt selection on Train only (no Test line exists yet)
    let t_sel = Instant::now();
    let mut sel_json = serde_json::Map::new();
    let mut chosen: BTreeMap<&'static str, usize> = BTreeMap::new();
    let mut tok_mismatch = 0usize;
    let mut tok_checked = 0usize;
    for d in doms {
        let items = train_items(d, n_train_lines, &vocab, &ex);
        eprintln!("{}: {} Train selection lines", dom_name(d), items.len());
        let mut cands = Vec::new();
        let mut best: Option<(usize, usize)> = None; // (hits, candidate)
        for c in 0..3 {
            let prefix = prefix_of(d, c);
            let ptoks = lm.encode(&prefix);
            let (b, n) = tok_check(&lm, &prefix, &items[..items.len().min(8)]);
            tok_mismatch += b; tok_checked += n;
            assert_eq!(b, 0, "tokenisation mismatch in {} prompt {}", dom_name(d), CAND_ID[c]);
            let caches = lm.stream(&ptoks, 256, CachePolicy::Full);
            let t0 = Instant::now();
            let hits = items.par_iter().filter(|it| score_item(shl.get(), &caches, it).rank == 1).count();
            let acc = hits as f64 / items.len() as f64;
            eprintln!("  {} {}: Train top-1 {:.1}% ({hits}/{}) [{:.1}s] {:?}", dom_name(d), CAND_ID[c], 100.0 * acc, items.len(), t0.elapsed().as_secs_f64(), questions(d)[c]);
            cands.push(json!({"id": CAND_ID[c], "question": questions(d)[c], "prefix_tokens": ptoks.len(), "train_top1": acc, "hits": hits, "n": items.len()}));
            if best.map_or(true, |(h, _)| hits > h) { best = Some((hits, c)); } // strict >: ties keep a > b > c
        }
        let c = best.unwrap().1;
        chosen.insert(dom_name(d), c);
        eprintln!("CHOICE {}: {} ({:?})", dom_name(d), CAND_ID[c], questions(d)[c]);
        sel_json.insert(dom_name(d).into(), json!({"chosen": CAND_ID[c], "chosen_question": questions(d)[c], "candidates": cands,
            "examples": ex_of(d).iter().map(|(l, a)| json!({"line": l, "answer": a})).collect::<Vec<_>>()}));
    }
    let sel_secs = t_sel.elapsed().as_secs_f64();
    let selection = json!({"experiment": "EXT-0b selection", "train_lines_per_domain": n_train_lines, "train_seed": 1, "variety": 1,
        "vocab_seed": VOCAB_SEED, "selection_sample_seed": SEL_SEED, "example_seed": EXAMPLE_SEED, "domains": sel_json, "secs": sel_secs});
    std::fs::write(out.join("selection.json"), serde_json::to_string_pretty(&selection).unwrap()).unwrap();
    eprintln!("selection.json written ({sel_secs:.0}s); Test is built and scored only now");

    // ---------------- Phase 2: Test, once, with the chosen prompt per domain
    let test = build_split(&[Domain::People, Domain::Inventory], units, &[40, 60, 80], 0, Split::Test);
    let mut items = test_items(&test);
    if let Some(k) = test_limit { let step = (items.len() / k.max(1)).max(1); items = items.into_iter().step_by(step).take(k).collect(); }
    eprintln!("{} Test lines ({} units per domain)", items.len(), units);
    let mut prefixes: BTreeMap<&'static str, (String, Vec<LayerCache>, usize)> = BTreeMap::new();
    for d in doms {
        let c = chosen[dom_name(d)];
        let prefix = prefix_of(d, c);
        let sample: Vec<&Item> = items.iter().filter(|i| i.domain == d).take(5).collect();
        let owned: Vec<Item> = sample.iter().map(|i| Item { unit: i.unit, domain: i.domain, event: i.event, heldout: i.heldout, line: i.line.clone(), truth: i.truth.clone() }).collect();
        let (b, n) = tok_check(&lm, &prefix, &owned);
        tok_mismatch += b; tok_checked += n;
        assert_eq!(b, 0, "tokenisation mismatch in chosen {} prompt", dom_name(d));
        let ptoks = lm.encode(&prefix);
        let caches = lm.stream(&ptoks, 256, CachePolicy::Full);
        prefixes.insert(dom_name(d), (prefix, caches, ptoks.len()));
    }
    let t_score = Instant::now();
    let rows: Vec<serde_json::Value> = items.par_iter().map(|it| {
        let lm = shl.get();
        let t0 = Instant::now();
        let (_, caches, _) = &prefixes[dom_name(it.domain)];
        let s = score_item(lm, caches, it);
        let secs = t0.elapsed().as_secs_f64();
        let mut row = json!({
            "unit": it.unit, "domain": dom_name(it.domain), "event": it.event, "prompt": CAND_ID[chosen[dom_name(it.domain)]],
            "form": if it.heldout { "heldout" } else { "train" }, "line": it.line,
            "n_cands": s.words.len(), "secs": secs,
        });
        if !smoke {
            row["true"] = json!(it.truth);
            row["top"] = json!(s.words[s.order[0]]);
            row["rank"] = json!(s.rank);
            row["top5"] = json!(s.order.iter().take(5).map(|&i| json!([s.words[i], s.sc[i]])).collect::<Vec<_>>());
        }
        row
    }).collect();
    let score_secs = t_score.elapsed().as_secs_f64();

    let mut f = std::fs::File::create(out.join("rows.jsonl")).unwrap();
    for r in &rows { writeln!(f, "{r}").unwrap(); }

    let mean_line_secs: f64 = rows.iter().map(|r| r["secs"].as_f64().unwrap()).sum::<f64>() / rows.len() as f64;
    let mut summary = json!({
        "experiment": "EXT-0b", "smoke": smoke, "model": name, "units_per_domain": units, "n_lines": rows.len(),
        "chosen_prompts": doms.iter().map(|&d| (dom_name(d).to_string(), json!({"id": CAND_ID[chosen[dom_name(d)]], "question": questions(d)[chosen[dom_name(d)]], "prefix": prefixes[dom_name(d)].0, "prefix_tokens": prefixes[dom_name(d)].2}))).collect::<serde_json::Map<_, _>>(),
        "selection": selection,
        "example_seed": EXAMPLE_SEED,
        "tokenisation_mismatches": tok_mismatch, "tokenisation_checked": tok_checked,
        "timing": {"selection_secs": sel_secs, "wall_score_secs": score_secs, "wall_total_secs": t_all.elapsed().as_secs_f64(), "mean_thread_secs_per_line": mean_line_secs, "wall_secs_per_line": score_secs / rows.len() as f64},
    });
    if smoke {
        println!("smoke OK: selection {sel_secs:.1}s; {} Test lines scored in {score_secs:.1}s wall ({:.2}s/line wall, {mean_line_secs:.2}s/line per-thread); Test accuracies redacted", rows.len(), score_secs / rows.len() as f64);
    } else {
        let mut cells: BTreeMap<String, (usize, usize)> = BTreeMap::new();
        for r in &rows {
            let k = format!("{}/{}", r["domain"].as_str().unwrap(), r["form"].as_str().unwrap());
            let c = cells.entry(k).or_default();
            c.1 += 1;
            if r["rank"].as_u64().unwrap() == 1 { c.0 += 1; }
        }
        let acc: BTreeMap<String, serde_json::Value> = cells.iter().map(|(k, (h, n))| (k.clone(), json!({"top1": *h as f64 / *n as f64, "hits": h, "n": n}))).collect();
        summary["top1_by_domain_form"] = json!(acc);
        for (k, (h, n)) in &cells { println!("{k}: top-1 {:.1}% ({h}/{n})", 100.0 * *h as f64 / *n as f64); }
    }
    std::fs::write(out.join("summary.json"), serde_json::to_string_pretty(&summary).unwrap()).unwrap();
}
