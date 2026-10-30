//! A trained C27 brain in the browser (obs `#view=chase`, live mode).
//!
//! Load a `.brain` file (the bench's C27_SAVE), regenerate the C27 world and
//! test set from the seeds in its meta (the same questions as the bench's
//! test set and its C27_DUMP), and run the brain's realigned pointer loop on
//! one question for K ticks: the bench's eval kind `rl-<bridge>@<α>` (C27f
//! CHAINN: `rl-name@1`, visited mask on), every tick's attention per line and
//! per row, as JSON. A question can also be edited (any row's token swapped,
//! the row keeping its noise; `c27::Item::edited`).
//!
//! The logic is in the `*_inner` functions (plain `Result<String, String>`)
//! so native tests run exactly what the browser runs; the `#[wasm_bindgen]`
//! exports only adapt the error type. In the browser the scores agree with a
//! native run to float rounding (wasm's libm `exp`/`ln`/`cos` are not glibc's,
//! last-ulp differences), and the picks agree.

use std::cell::RefCell;

use modgrad_autograd::{Eager, Tensor};
use modgrad_ctm::cmm::CmmMemory;
use modgrad_lm_memory::brain::Brain;
use modgrad_lm_memory::brain_file::BrainFile;
use modgrad_lm_memory_bench::c27::{self, Bridge, Item, World};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use wasm_bindgen::prelude::*;

/// Longest loop the browser will run (the bench reads up to 16).
pub const MAX_TICKS: usize = 64;

struct Live {
    brain: Brain<CmmMemory>,
    p: Vec<Tensor>,
    meta: Value,
    world: World,
    test_seed: u64,
    n_test: usize,
    /// Test items generated so far (question i needs items 0..=i of the test rng).
    test: Vec<Item>,
    bridge: Bridge,
    alpha: f32,
    raw: bool,
    visited: bool,
}

thread_local! { static LIVE: RefCell<Option<Live>> = const { RefCell::new(None) }; }

fn with_live<T>(f: impl FnOnce(&mut Live) -> Result<T, String>) -> Result<T, String> {
    LIVE.with(|l| f(l.borrow_mut().as_mut().ok_or("no brain loaded (load_brain)")?))
}

impl Live {
    fn item(&mut self, i: usize) -> Result<Item, String> {
        if i >= self.n_test { return Err(format!("question {i}: the test set has {}", self.n_test)); }
        if self.test.len() <= i {
            // The test rng is sequential: regenerate from the start (cheap).
            self.test = self.world.items(self.test_seed, i + 1);
        }
        Ok(self.test[i].clone())
    }
    fn kind(&self) -> String { format!("rl-{}@{}", self.bridge.tag(), self.alpha) }
    fn run(&self, it: &Item, k: usize) -> Value {
        let mut ea = Eager;
        let r = c27::chase_rl(&mut ea, &self.p, &self.brain, it, k, self.bridge, self.alpha, self.raw, self.visited);
        let (h1, h2) = Item::roles(&it.qtok, &it.tok);
        let mut v = serde_json::to_value(&r).unwrap();
        let o = v.as_object_mut().unwrap();
        o.insert("kind".into(), json!(self.kind()));
        o.insert("k".into(), json!(k));
        o.insert("hop1".into(), json!(h1.map_or(-1, |x| x as i64)));
        o.insert("hop2".into(), json!(h2.map_or(-1, |x| x as i64)));
        o.insert("qtok".into(), json!(it.qtok));
        o.insert("tok".into(), json!(it.tok));
        v
    }
}

/// Load a `.brain` file; returns its summary as JSON: `{arm, seed, steps,
/// n_test, kind, visited, params, meta}`.
pub fn load_brain_inner(bytes: &[u8]) -> Result<String, String> {
    let f = BrainFile::from_bytes(bytes)?;
    let m = &f.meta;
    if m["bench"] != "c27_synth_two_hop" { return Err(format!("not a C27 brain (meta.bench = {})", m["bench"])); }
    let (brain, store) = f.build::<CmmMemory>()?;
    let p = store.lift(&mut Eager);
    let u = |k: &str, d: u64| m[k].as_u64().unwrap_or(d);
    // The scored cell: the first realign bridge and α the run evaluated
    // (C27f CHAINN: name, 1); name@1 when the run had none.
    let bridge = m["realign"].as_array().and_then(|a| a.first()).and_then(|b| b.as_str()).map(Bridge::parse).unwrap_or(Bridge::Name);
    let alpha = m["alphas"].as_array().and_then(|a| a.first()).and_then(|a| a.as_f64()).unwrap_or(1.0) as f32;
    let live = Live {
        brain, p, meta: m.clone(),
        world: World::new(u("world_seed", c27::WORLD_SEED)),
        test_seed: u("test_seed", c27::TEST_SEED),
        n_test: u("n_test", 512) as usize,
        test: Vec::new(),
        bridge, alpha,
        raw: m["raw"].as_bool().unwrap_or(false),
        visited: m["visited"].as_bool().unwrap_or(false),
    };
    let info = json!({
        "arm": m["arm"], "seed": m["seed"], "steps": m["steps"], "n_test": live.n_test, "kind": live.kind(),
        "visited": live.visited, "params": store.len(), "lines": c27::LINES, "meta": m,
    });
    LIVE.with(|l| *l.borrow_mut() = Some(live));
    Ok(info.to_string())
}

/// Test question `i`: its tokens (`qtok` [qword, attr, attr]; `tok` per line
/// [name, attr, attr, filler], vocabulary ids), hop 1, hop 2, and each id's
/// kind and index (`labels`: id → "name 17").
pub fn question_inner(i: usize) -> Result<String, String> {
    with_live(|l| {
        let it = l.item(i)?;
        Ok(json!({ "q": i, "qtok": it.qtok, "tok": it.tok, "hop1": it.hop1, "hop2": it.hop2 }).to_string())
    })
}

/// The loop on test question `i` for `k` ticks.
pub fn chase_inner(i: usize, k: usize) -> Result<String, String> {
    check_k(k)?;
    with_live(|l| { let it = l.item(i)?; let mut v = l.run(&it, k); v["q"] = json!(i); Ok(v.to_string()) })
}

#[derive(Deserialize)]
struct Edit { qtok: [usize; 3], tok: Vec<[usize; 4]> }

/// The loop on test question `i` edited to `edit_json` (`{qtok, tok}`, the
/// shape [`question_inner`] returns) for `k` ticks; hop 1 / hop 2 are
/// recomputed from the tokens (−1: none).
pub fn chase_edited_inner(i: usize, edit_json: &str, k: usize) -> Result<String, String> {
    check_k(k)?;
    let e: Edit = serde_json::from_str(edit_json).map_err(|e| format!("edit: {e}"))?;
    with_live(|l| {
        let it = l.item(i)?.edited(&l.world, e.qtok, e.tok)?;
        let mut v = l.run(&it, k);
        v["q"] = json!(i);
        v["edited"] = json!(true);
        Ok(v.to_string())
    })
}

/// What a vocabulary id is: `["name", 17]`.
pub fn token_label(id: usize) -> String { let (k, i) = c27::token_kind(id); format!("{k} {i}") }

fn check_k(k: usize) -> Result<(), String> {
    if k == 0 || k > MAX_TICKS { Err(format!("ticks {k}: 1..={MAX_TICKS}")) } else { Ok(()) }
}

/// Meta of the loaded brain (for the page header).
pub fn meta_inner() -> Result<String, String> { with_live(|l| Ok(l.meta.to_string())) }

#[derive(Serialize)]
struct Vocab { names: usize, attrs: usize, fillers: usize, qwords: usize }

/// The vocabulary layout: ids are names, then attributes, fillers, qwords.
pub fn vocab_inner() -> String {
    serde_json::to_string(&Vocab { names: c27::NAMES, attrs: c27::ATTRS, fillers: c27::FILLERS, qwords: c27::QWORDS }).unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;
    use modgrad_lm_memory::brain_file::BrainFile;
    use modgrad_lm_memory_bench::c27::{Force, realigned, ticks, visited_set};
    use modgrad_lm_memory_bench::pointer::{cand_scores, top};

    const N_TEST: usize = 6;

    fn meta() -> Value {
        json!({ "bench": "c27_synth_two_hop", "arm": "CHAINN", "seed": 0, "steps": 0, "lr": 3e-4,
                "world_seed": c27::WORLD_SEED, "test_seed": c27::TEST_SEED, "n_test": N_TEST,
                "rq": true, "inhibit": false, "visited": true, "realign": ["name"], "alphas": [1.0], "raw": false })
    }

    /// A C27f CHAINN brain (fresh weights, moved off init so the pointer is
    /// not near uniform), saved the way the bench saves it.
    fn brain() -> (Brain<CmmMemory>, modgrad_ctm::cmm::ParamStore, Vec<u8>) {
        let ext = c27::extensions(true, false);
        let (b, mut store) = c27::build_brain(0, &ext);
        for (i, x) in store.data.iter_mut().enumerate() { *x += ((i * 31 % 17) as f32 - 8.0) * 0.004; }
        let bytes = BrainFile::capture(&b.cfg, &c27::cmm_config(), c27::build_seed(0), &ext, &store, meta()).to_bytes();
        (b, store, bytes)
    }

    fn f32s(v: &Value) -> Vec<f32> { v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect() }

    /// The export's output for test questions 0..N equals the bench's own
    /// eval of kind rl-name@1 (its loop, written out as in
    /// `c27_synth_two_hop`'s main: t1 from a one-tick pass, `realigned`, the
    /// visited set, 16 ticks fed the read) on the brain that was saved:
    /// every tick's line scores bit for bit, the tops, and hop 1 / hop 2.
    #[test]
    fn export_equals_the_bench_eval() {
        let (b, store, bytes) = brain();
        let info: Value = serde_json::from_str(&load_brain_inner(&bytes).unwrap()).unwrap();
        assert_eq!((info["kind"].as_str(), info["n_test"].as_u64(), info["visited"].as_bool()), (Some("rl-name@1"), Some(N_TEST as u64), Some(true)));
        let mut ea = Eager;
        let p = store.lift(&mut ea);
        let test = World::new(c27::WORLD_SEED).test_set(N_TEST);
        let k = 16;
        for (i, it) in test.iter().enumerate() {
            let (atts, _, spans, cn, _) = ticks(&mut ea, &p, &b, it, 1, Force::Own, None);
            let t1 = top(&cand_scores(&atts[0].data, &spans, cn));
            let (r, line, _, _) = realigned(&mut ea, &p, &b, it, Bridge::Name, 1.0, false);
            let vis = visited_set(t1, Some(line));
            let (atts, _, spans, cn, _) = ticks(&mut ea, &p, &b, it, k, Force::Read(r), Some(&vis));
            let got: Value = serde_json::from_str(&chase_inner(i, k).unwrap()).unwrap();
            assert_eq!((got["hop1"].as_u64(), got["hop2"].as_u64()), (Some(it.hop1 as u64), Some(it.hop2 as u64)), "q{i}");
            assert_eq!((got["t1"].as_u64(), got["fed"].as_u64()), (Some(t1 as u64), Some(line as u64)), "q{i}");
            assert_eq!(got["visited"], json!(vis), "q{i}");
            let sc = got["scores"].as_array().unwrap();
            assert_eq!(sc.len(), k);
            for t in 0..k {
                let want = cand_scores(&atts[t].data, &spans, cn);
                assert_eq!(f32s(&sc[t]), want, "q{i} tick {}", t + 1);
                assert_eq!(got["tops"][t].as_u64(), Some(top(&want) as u64));
                // Visited lines get exactly zero from tick 2 on.
                if t > 0 { for &l in &vis { assert_eq!(want[l], 0.0); } }
                let rows = f32s(&got["rows"][t]);
                assert_eq!(rows.len(), cn);
                assert!((rows.iter().sum::<f32>() - 1.0).abs() < 1e-4, "rows are one softmax (mean over slots)");
            }
        }
        // A question is the same alone as within a longer test set.
        let q: Value = serde_json::from_str(&question_inner(N_TEST - 1).unwrap()).unwrap();
        assert_eq!(q["hop2"].as_u64(), Some(test[N_TEST - 1].hop2 as u64));
        assert!(question_inner(N_TEST).is_err(), "past the bench's test set");
    }

    /// An edit that changes nothing is the question; swapping hop 2's name
    /// with another line's moves hop 2, and the loop is rerun on the new rows.
    #[test]
    fn edits_rerun_the_loop() {
        let (_, _, bytes) = brain();
        load_brain_inner(&bytes).unwrap();
        let q: Value = serde_json::from_str(&question_inner(2).unwrap()).unwrap();
        let same = json!({ "qtok": q["qtok"], "tok": q["tok"] }).to_string();
        let a: Value = serde_json::from_str(&chase_inner(2, 6).unwrap()).unwrap();
        let e: Value = serde_json::from_str(&chase_edited_inner(2, &same, 6).unwrap()).unwrap();
        assert_eq!(a["scores"], e["scores"]);
        let (h1, h2) = (q["hop1"].as_u64().unwrap() as usize, q["hop2"].as_u64().unwrap() as usize);
        let other = (0..c27::LINES).find(|&j| j != h1 && j != h2).unwrap();
        let mut tok: Vec<[usize; 4]> = serde_json::from_value(q["tok"].clone()).unwrap();
        let (x, y) = (tok[h2][0], tok[other][0]);
        tok[h2][0] = y;
        tok[other][0] = x;
        let e: Value = serde_json::from_str(&chase_edited_inner(2, &json!({ "qtok": q["qtok"], "tok": tok }).to_string(), 6).unwrap()).unwrap();
        assert_eq!((e["hop1"].as_u64(), e["hop2"].as_u64()), (Some(h1 as u64), Some(other as u64)));
        assert_ne!(a["scores"], e["scores"]);
        assert!(chase_edited_inner(2, "{\"qtok\":[0,0,0],\"tok\":[]}", 6).is_err());
        assert!(chase_inner(2, 0).is_err() && chase_inner(2, MAX_TICKS + 1).is_err());
        assert_eq!(token_label(c27::NAMES + 3), "attr 3");
    }

    #[test]
    fn refuses_without_a_brain_and_on_other_files() {
        assert!(chase_inner(0, 4).unwrap_err().contains("no brain"));
        assert!(load_brain_inner(b"not a brain").is_err());
        let (b, store, _) = brain();
        let other = BrainFile::capture(&b.cfg, &c27::cmm_config(), c27::build_seed(0), &c27::extensions(true, false), &store, json!({"bench": "other"}));
        assert!(load_brain_inner(&other.to_bytes()).unwrap_err().contains("not a C27 brain"));
    }

    /// The world alone against any C27 dump (C27_CHECK_QUESTIONS=<jsonl>;
    /// skipped otherwise): every question's hop 1 / hop 2 as the bench had
    /// them, whatever brain produced the dump.
    #[test]
    fn questions_match_a_dump() {
        let Ok(dump) = std::env::var("C27_CHECK_QUESTIONS") else { eprintln!("C27_CHECK_QUESTIONS unset: skipped"); return; };
        let d: Vec<Value> = std::fs::read_to_string(&dump).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
        let n = d.iter().map(|x| x["q"].as_u64().unwrap() as usize + 1).max().unwrap();
        let test = World::new(c27::WORLD_SEED).test_set(n);
        for x in &d {
            let it = &test[x["q"].as_u64().unwrap() as usize];
            assert_eq!((x["hop1"].as_u64(), x["hop2"].as_u64()), (Some(it.hop1 as u64), Some(it.hop2 as u64)), "{x:.80}");
        }
        eprintln!("{} dump lines over {n} questions match the regenerated world", d.len());
    }

    /// A real checkpoint against the bench's own dump of it (set
    /// C27_CHECK_BRAIN=<.brain> and C27_CHECK_DUMP=<C27_DUMP jsonl> from the
    /// same run; skipped otherwise): every rl-<bridge>@<α> line's hop 1 /
    /// hop 2 and its scores at K = 1, 2, 4, 8, 16, bit for bit.
    #[test]
    fn matches_a_bench_dump() {
        let (Ok(brain), Ok(dump)) = (std::env::var("C27_CHECK_BRAIN"), std::env::var("C27_CHECK_DUMP")) else {
            eprintln!("C27_CHECK_BRAIN / C27_CHECK_DUMP unset: skipped");
            return;
        };
        let info: Value = serde_json::from_str(&load_brain_inner(&std::fs::read(&brain).unwrap()).unwrap()).unwrap();
        let kind = info["kind"].as_str().unwrap().to_string();
        let mut n = 0;
        for line in std::fs::read_to_string(&dump).unwrap().lines() {
            let d: Value = serde_json::from_str(line).unwrap();
            if d["kind"] != kind.as_str() { continue; }
            let q = d["q"].as_u64().unwrap() as usize;
            let got: Value = serde_json::from_str(&chase_inner(q, 16).unwrap()).unwrap();
            assert_eq!((&got["hop1"], &got["hop2"], &got["fed"]), (&d["hop1"], &d["hop2"], &d["fed"]), "q{q}");
            for (ki, kk) in [1usize, 2, 4, 8, 16].iter().enumerate() {
                assert_eq!(f32s(&got["scores"][kk - 1]), f32s(&d["scores"][ki]), "q{q} K{kk}");
            }
            n += 1;
        }
        assert!(n > 0, "no {kind} lines in {dump}");
        eprintln!("{n} questions of {kind} match {dump}");
    }
}

#[wasm_bindgen] pub fn load_brain(bytes: &[u8]) -> Result<String, JsValue> { load_brain_inner(bytes).map_err(|e| JsValue::from_str(&e)) }
#[wasm_bindgen] pub fn question(i: usize) -> Result<String, JsValue> { question_inner(i).map_err(|e| JsValue::from_str(&e)) }
#[wasm_bindgen] pub fn chase(i: usize, k: usize) -> Result<String, JsValue> { chase_inner(i, k).map_err(|e| JsValue::from_str(&e)) }
#[wasm_bindgen] pub fn chase_edited(i: usize, edit_json: &str, k: usize) -> Result<String, JsValue> { chase_edited_inner(i, edit_json, k).map_err(|e| JsValue::from_str(&e)) }
#[wasm_bindgen] pub fn label(id: usize) -> String { token_label(id) }
#[wasm_bindgen] pub fn vocab() -> String { vocab_inner() }
#[wasm_bindgen] pub fn brain_meta() -> Result<String, JsValue> { meta_inner().map_err(|e| JsValue::from_str(&e)) }
