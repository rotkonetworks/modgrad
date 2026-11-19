//! EXT-0 (docs/design/ext0-ask-the-model.md): with no training, can the frozen SmolLM2-360M say which word of an
//! event line names the entity whose state changed? A four-example few-shot prompt, the line, "Changed:", then each
//! whole word of the line as the continuation; score = mean log-probability of the word's tokens (what
//! `FrozenLm::score_cached` returns); the prediction is the highest-scoring word.
//!
//!   MODGRAD_BACKEND=cpu ext0 --out DIR [--units 60] [--smoke]
//!
//! Lines: every event line of ENT-1b's Test (seed 0, `--units` per domain, events 40/60/80), renamed as ENT-1b
//! renames them. Outputs: rows.jsonl, summary.json. `--smoke` redacts every Test-derived accuracy (stdout, summary
//! and rows): it only proves the pipeline runs and reports timings.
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
use modgrad_lm_memory_bench::carried;
use modgrad_lm_memory_bench::slots::find_word;
use modgrad_lm_memory_bench::state_track::{build_split, build_split_v, is_heldout_form, slot_entities, Domain, Split, Unit};

const NEW_PEOPLE: [&str; 8] = ["Lena", "Omar", "Petra", "Hugo", "Yuki", "Dario", "Nadia", "Felix"];
const NEW_ITEMS: [&str; 12] = ["vase", "coin", "mug", "diary", "glove", "radio", "candle", "atlas", "brooch", "pencil", "clock", "teapot"];
const EXAMPLE_SEED: u64 = 0xE470_0001;
const HEADER: &str = "Each line reports one change. Name the thing or person whose place or boss changed.\n";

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

/// Four few-shot examples from Train sentence forms, original Train names: two INVENTORY, two PEOPLE, interleaved
/// (INV, PEO, INV, PEO). Fixed seed; a held-out-form line is never eligible; each example has one changed entity
/// and the four answers are distinct words.
fn pick_examples() -> Vec<(Domain, String, String)> {
    let train = build_split_v(&[Domain::People, Domain::Inventory], 20, &[40, 60, 80], 1, Split::Train, 1);
    let mut pool: BTreeMap<&'static str, Vec<(Domain, String, String)>> = BTreeMap::new();
    for u in &train {
        let lines = unit_lines(u);
        let ents = changed_entities(u, lines.len());
        let names = slot_entities(u.domain).0;
        for (e, l) in lines.iter().enumerate() {
            if is_heldout_form(l) || ents[e].len() != 1 { continue; }
            let ans = names[ents[e][0]].to_string();
            if find_word(l, &ans).is_none() { continue; }
            pool.entry(dom_name(u.domain)).or_default().push((u.domain, l.clone(), ans));
        }
    }
    let mut rng = SimpleRng::new(EXAMPLE_SEED);
    let mut take = |k: &str| -> Vec<(Domain, String, String)> {
        let v = pool.get_mut(k).expect("pool");
        for i in (1..v.len()).rev() { let j = rng.below(i + 1); v.swap(i, j); }
        let mut got: Vec<(Domain, String, String)> = Vec::new();
        for x in v.iter() { if got.len() < 2 && !got.iter().any(|g| g.2 == x.2) { got.push(x.clone()); } }
        got
    };
    let (inv, peo) = (take("INVENTORY"), take("PEOPLE"));
    assert!(inv.len() == 2 && peo.len() == 2);
    vec![inv[0].clone(), peo[0].clone(), inv[1].clone(), peo[1].clone()]
}

fn main() {
    let v: Vec<String> = std::env::args().skip(1).collect();
    let val = |k: &str| v.iter().position(|a| a == k).and_then(|i| v.get(i + 1).cloned());
    let smoke = v.iter().any(|a| a == "--smoke");
    let units: usize = val("--units").map_or(60, |x| x.parse().unwrap());
    let out = PathBuf::from(val("--out").expect("--out DIR"));
    std::fs::create_dir_all(&out).unwrap();
    if carried::user_playing() { eprintln!("dota2 is running: stopping (rerun to redo)"); std::process::exit(3); }
    let t_all = Instant::now();

    let name = "HuggingFaceTB/SmolLM2-360M";
    let snap = hf_cache_snapshot(name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let lm = FrozenLm { model: load_hf_llama_family_bf16(&snap, 4096, None).unwrap(), tok, name: name.into() };

    let examples = pick_examples();
    let mut prefix = String::from(HEADER);
    for (_, l, a) in &examples { prefix.push_str(&format!("Line: {l}\nChanged: {a}\n")); }
    let prefix_toks = lm.encode(&prefix);
    let caches = lm.stream(&prefix_toks, 256, CachePolicy::Full);
    eprintln!("few-shot prefix: {} tokens", prefix_toks.len());

    let test = build_split(&[Domain::People, Domain::Inventory], units, &[40, 60, 80], 0, Split::Test);
    let items = test_items(&test);
    eprintln!("{} Test lines ({} units per domain)", items.len(), units);

    // Tokenisation check: prefix + "Line: ..\nChanged:" + " word" encoded jointly equals the pieces.
    let rest = |l: &str| format!("Line: {l}\nChanged:");
    let mut tok_mismatch = 0usize;
    let mut tok_checked = 0usize;
    for it in items.iter().take(40) {
        let r = rest(&it.line);
        let (rt, pt) = (lm.encode(&r), lm.encode(&prefix));
        let joint = lm.encode(&format!("{prefix}{r}"));
        tok_checked += 1;
        if joint != [pt.clone(), rt.clone()].concat() { tok_mismatch += 1; }
        for (s, l) in runs(&it.line) {
            let w = &it.line[s..s + l];
            let full = lm.encode(&format!("{prefix}{r} {w}"));
            let sep = [pt.clone(), rt.clone(), lm.encode(&format!(" {w}"))].concat();
            tok_checked += 1;
            if full != sep { tok_mismatch += 1; }
        }
    }
    eprintln!("tokenisation check: {tok_mismatch} mismatches of {tok_checked}");
    assert_eq!(tok_mismatch, 0, "joint vs piecewise tokenisation differs; the candidate encoding is not what the model would see in context");

    let t_score = Instant::now();
    let shl = Sh(&lm);
    let rows: Vec<serde_json::Value> = items.par_iter().map(|it| {
        let lm = shl.get();
        if carried::user_playing() { eprintln!("dota2 is running: stopping"); std::process::exit(3); }
        let t0 = Instant::now();
        let prompt = lm.encode(&rest(&it.line));
        let mut words: Vec<String> = Vec::new();
        for (s, l) in runs(&it.line) { let w = it.line[s..s + l].to_string(); if !words.contains(&w) { words.push(w); } }
        let conts: Vec<Vec<u32>> = words.iter().map(|w| lm.encode(&format!(" {w}"))).collect();
        // score_cached returns the MEAN log-probability over each continuation's tokens, as the spec asks.
        let sc = lm.score_cached(&caches, &prompt, &conts);
        let mut order: Vec<usize> = (0..words.len()).collect();
        order.sort_by(|&a, &b| sc[b].total_cmp(&sc[a]).then(a.cmp(&b)));
        let rank = order.iter().position(|&i| it.truth.contains(&words[i])).map(|p| p + 1).expect("a true word is a candidate");
        let top = &words[order[0]];
        let secs = t0.elapsed().as_secs_f64();
        let mut row = json!({
            "unit": it.unit, "domain": dom_name(it.domain), "event": it.event,
            "form": if it.heldout { "heldout" } else { "train" }, "line": it.line,
            "n_cands": words.len(), "secs": secs,
        });
        if !smoke {
            row["true"] = json!(it.truth);
            row["top"] = json!(top);
            row["rank"] = json!(rank);
            row["top5"] = json!(order.iter().take(5).map(|&i| json!([words[i], sc[i]])).collect::<Vec<_>>());
        }
        row
    }).collect();
    let score_secs = t_score.elapsed().as_secs_f64();

    let mut f = std::fs::File::create(out.join("rows.jsonl")).unwrap();
    for r in &rows { writeln!(f, "{r}").unwrap(); }

    let mean_line_secs: f64 = rows.iter().map(|r| r["secs"].as_f64().unwrap()).sum::<f64>() / rows.len() as f64;
    let mut summary = json!({
        "experiment": "EXT-0", "smoke": smoke, "model": name, "units_per_domain": units, "n_lines": rows.len(),
        "examples": examples.iter().map(|(d, l, a)| json!({"domain": dom_name(*d), "line": l, "answer": a})).collect::<Vec<_>>(),
        "example_seed": EXAMPLE_SEED, "prefix_tokens": prefix_toks.len(),
        "tokenisation_mismatches": tok_mismatch, "tokenisation_checked": tok_checked,
        "timing": {"wall_score_secs": score_secs, "wall_total_secs": t_all.elapsed().as_secs_f64(), "mean_thread_secs_per_line": mean_line_secs, "wall_secs_per_line": score_secs / rows.len() as f64},
    });
    if smoke {
        println!("smoke OK: {} lines scored in {score_secs:.1}s wall ({:.2}s/line wall, {mean_line_secs:.2}s/line per-thread); Test accuracies redacted", rows.len(), score_secs / rows.len() as f64);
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
