//! Blindfold chess across contexts: a benchmark for carried state
//! (docs/design/blindfold-chess.md; items in `modgrad_lm_memory_bench::bf_chess`).
//!
//! A game arrives in 10-ply chunks, each read in a fresh context; questions
//! about the position at the cut come in a context with no moves. Systems
//! carry a 96-token note across chunks (NOTES: the reader writes its own;
//! NOTES-ORACLE: the true FEN). Six conditions per item (MEMORY,
//! LAST-CHUNK, NONE, FULL, FEN, WRONG-GAME), scored by mean log-probability
//! over the answer space, raw and calibrated against NONE (raw decides).
//!
//!   bf_chess [--games 200] [--cuts 40,60,80] [--seed 0]
//!            [--model HuggingFaceTB/SmolLM2-360M] [--bf16] [--out DIR]
//!            [--kinds real,random] [--systems NOTES,NOTES-ORACLE]
//!            [--budget 96] [--tp 100] [--tp-plies 40,60,80]
//!            [--store data/lichess/recall_store_100000_0.jsonl]
//!            [--items-only] [--tp-scan]
//!
//! `--items-only` writes the items and their stratification and stops (no
//! model). `--tp-scan` counts transposition pairs per ply and stops.
//! Before each game the run checks `pgrep -x dota2`; if the game is running
//! it writes what it has and exits.
//!
//! Outputs in `--out`: `items.jsonl` (one line per game, its chunks, FENs
//! and items), `notes.jsonl` (every note written), `results.jsonl` (one
//! line per item × condition × system × derangement), `tp.jsonl`,
//! `summary.txt` / `summary.json`.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::{CachePolicy, FrozenLm};
use modgrad_lm_memory_bench::bf_chess::*;
use modgrad_transformer::seq::LayerCache;
use serde_json::json;

const SYSTEMS: [&str; 2] = ["NOTES", "NOTES-ORACLE"];
/// `system` of rows whose context does not depend on the carrier.
const SHARED: &str = "-";

struct Args {
    games: usize,
    cuts: Vec<usize>,
    seed: u64,
    model: String,
    bf16: bool,
    out: PathBuf,
    kinds: Vec<GameKind>,
    systems: Vec<String>,
    budget: usize,
    tp: usize,
    tp_plies: Vec<usize>,
    store: PathBuf,
    items_only: bool,
    tp_scan: bool,
}

fn parse_args() -> Args {
    let mut a = Args {
        games: 200, cuts: vec![40, 60, 80], seed: 0, model: "HuggingFaceTB/SmolLM2-360M".into(), bf16: false,
        out: PathBuf::new(), kinds: vec![GameKind::Real, GameKind::Random], systems: SYSTEMS.iter().map(|s| s.to_string()).collect(),
        budget: 96, tp: 0, tp_plies: vec![40, 60, 80],
        store: PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../data/lichess/recall_store_100000_0.jsonl")),
        items_only: false, tp_scan: false,
    };
    let list = |s: &str| -> Vec<usize> { s.split(',').map(|x| x.trim().parse().expect("number list")).collect() };
    let mut it = std::env::args().skip(1);
    let mut out = None;
    while let Some(k) = it.next() {
        let mut v = || it.next().unwrap_or_else(|| panic!("{k} needs a value"));
        match k.as_str() {
            "--games" => a.games = v().parse().unwrap(),
            "--cuts" => a.cuts = list(&v()),
            "--seed" => a.seed = v().parse().unwrap(),
            "--model" => a.model = v(),
            "--bf16" => a.bf16 = true,
            "--out" => out = Some(PathBuf::from(v())),
            "--kinds" => a.kinds = v().split(',').map(|k| match k { "real" => GameKind::Real, "random" => GameKind::Random, _ => panic!("kind {k}") }).collect(),
            "--systems" => a.systems = v().split(',').map(str::to_string).collect(),
            "--budget" => a.budget = v().parse().unwrap(),
            "--tp" => a.tp = v().parse().unwrap(),
            "--tp-plies" => a.tp_plies = list(&v()),
            "--store" => a.store = PathBuf::from(v()),
            "--items-only" => a.items_only = true,
            "--tp-scan" => a.tp_scan = true,
            _ => panic!("unknown argument {k}"),
        }
    }
    assert!(a.cuts.iter().all(|c| *c > 0 && c % CHUNK == 0), "cuts must be multiples of {CHUNK}");
    assert!(a.systems.iter().all(|s| SYSTEMS.contains(&s.as_str())), "systems: NOTES, NOTES-ORACLE");
    let short = a.model.rsplit('/').next().unwrap().to_lowercase();
    a.out = out.unwrap_or_else(|| PathBuf::from(format!("benchmarks/bf_chess/{short}_g{}_s{}", a.games, a.seed)));
    a
}

fn user_playing() -> bool {
    std::process::Command::new("pgrep").args(["-x", "dota2"]).output().map(|o| o.status.success()).unwrap_or(false)
}

fn argmax(s: &[f32]) -> usize { (0..s.len()).max_by(|&a, &b| s[a].total_cmp(&s[b])).unwrap() }

/// Greedy decoding after `prompt`, stopping only at EOS or `budget` tokens
/// (not at a newline: the note is truncated to the budget, spec §3).
fn greedy_note(lm: &FrozenLm, prompt: &[u32], budget: usize, eos: &[u32]) -> (String, usize) {
    let m = &lm.model;
    let d = m.config.model_dim.get();
    let vocab = m.config.vocab_size.get();
    let mut caches = vec![LayerCache::default(); m.blocks.len()];
    let mut h = m.embed_seq(prompt);
    let mut out: Vec<u32> = Vec::new();
    while out.len() < budget {
        for (i, blk) in m.blocks.iter().enumerate() { blk.forward_incremental(&mut h, &m.rope, &m.lambdas, &mut caches[i], None); }
        let (logits, _) = m.logits_rows(&h, &[h.len() / d - 1]);
        let next = argmax(&logits[..vocab]) as u32;
        if eos.contains(&next) { break; }
        out.push(next);
        h = m.embed_seq(&[next]);
    }
    (lm.tok.decode(&out).unwrap_or_default().trim().to_string(), out.len())
}

fn eos_ids(snap: &Path) -> Vec<u32> {
    let cfg: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(snap.join("config.json")).unwrap()).unwrap();
    match &cfg["eos_token_id"] {
        serde_json::Value::Number(n) => vec![n.as_u64().unwrap() as u32],
        serde_json::Value::Array(v) => v.iter().filter_map(|x| x.as_u64()).map(|x| x as u32).collect(),
        _ => Vec::new(),
    }
}

/// Scores of every item under one context: the context runs once into a
/// K/V cache; each question continues from a copy of it, its candidates
/// from a trie over their tokens (`score_trie`).
fn score_context(lm: &FrozenLm, ctx: &str, items: &[Item]) -> Vec<Vec<f32>> {
    let toks = lm.encode(ctx);
    let caches = lm.stream(&toks, toks.len().max(1), CachePolicy::Full);
    items.iter().map(|it| {
        let prompt = lm.encode(&question_prompt(it));
        let conts: Vec<Vec<u32>> = it.candidates.iter().map(|c| lm.encode(&format!(" {c}"))).collect();
        score_trie(&lm.model, &caches, &prompt, &conts)
    }).collect()
}

/// One scored row.
#[derive(Clone)]
struct Row { game: usize, item: usize, cond: Condition, system: String, der: Option<usize>, raw: Vec<f32>, cal: Vec<f32> }

/// Accuracy cell: (correct raw, correct calibrated, n).
#[derive(Default, Clone, Copy)]
struct Cell { raw: usize, cal: usize, n: usize }
impl Cell {
    fn add(&mut self, raw: bool, cal: bool) { self.raw += raw as usize; self.cal += cal as usize; self.n += 1; }
    fn pct(&self, raw: bool) -> String {
        if self.n == 0 { return "    -".into() }
        format!("{:5.1}", 100.0 * (if raw { self.raw } else { self.cal }) as f64 / self.n as f64)
    }
}

fn row_label(cond: Condition, system: &str) -> String {
    if system == SHARED { cond.label().to_string() } else { format!("{} {system}", cond.label()) }
}

fn main() {
    let a = parse_args();
    std::fs::create_dir_all(&a.out).expect("out dir");
    let store = if a.kinds.contains(&GameKind::Real) || a.tp > 0 || a.tp_scan {
        Some(read_store(&a.store).unwrap_or_else(|e| panic!("store: {e}")))
    } else { None };

    if a.tp_scan {
        let t = Instant::now();
        let games: Vec<_> = store.as_ref().unwrap().iter().map(|g| replay_uci(&g.2)).collect();
        let plies: Vec<usize> = (1..=10).map(|k| k * CHUNK).collect();
        let (_, per) = transposition_pairs(&games, &plies, usize::MAX, a.seed);
        println!("transposition pairs (distinct positions, different move orders) over {} store games ({:.1}s):", games.len(), t.elapsed().as_secs_f64());
        for (p, n) in per { println!("  ply {p:3}: {n}"); }
        return;
    }

    // ---- items
    let (mut prepared, stats, rejected) = build(store.as_deref(), a.games, &a.cuts, a.seed);
    prepared.retain(|p| a.kinds.contains(&p.game.kind));
    {
        let mut f = std::fs::File::create(a.out.join("items.jsonl")).unwrap();
        for (gi, p) in prepared.iter().enumerate() {
            writeln!(f, "{}", json!({"game": gi, "id": p.game.id, "kind": p.game.kind.label(), "cut": p.game.cut,
                "chunks": p.chunks, "fens": p.fens, "items": p.items})).unwrap();
        }
    }
    let mut strat = String::new();
    strat += &format!("items: {} games ({} per kind asked), cuts {:?}, seed {}; random games rejected (ended before the cut): {rejected}\n",
        prepared.len(), a.games, a.cuts, a.seed);
    strat += &format!("generation fallbacks: {stats:?}\n");
    for kind in [GameKind::Real, GameKind::Random] {
        let ps: Vec<&Prepared> = prepared.iter().filter(|p| p.game.kind == kind).collect();
        if ps.is_empty() { continue; }
        strat += &format!("{} ({} games; cuts {}):\n", kind.label(), ps.len(),
            a.cuts.iter().map(|c| format!("{c}:{}", ps.iter().filter(|p| p.game.cut == *c).count())).collect::<Vec<_>>().join(" "));
        strat += "  kind      0      1      2     3+  untch    n/a  total\n";
        for qk in QKINDS.iter().map(Some).chain([None]) {
            let its: Vec<&Item> = ps.iter().flat_map(|p| &p.items).filter(|i| qk.is_none_or(|k| i.qkind == *k)).collect();
            let mut line = format!("  {:7}", qk.map_or("all", |k| k.label()));
            for b in BINS.iter().chain([&Bin::Na]) { line += &format!(" {:6}", its.iter().filter(|i| i.bin == *b).count()); }
            strat += &format!("{line} {:6}\n", its.len());
        }
        let on: Vec<&Item> = ps.iter().flat_map(|p| &p.items).filter(|i| i.qkind == QKind::On).collect();
        let yes = |k: QKind| { let v: Vec<&Item> = ps.iter().flat_map(|p| &p.items).filter(|i| i.qkind == k).collect(); (v.iter().filter(|i| i.gold == 0).count(), v.len()) };
        let (ly, ln) = yes(QKind::Legal);
        let (cy, cn) = yes(QKind::Castle);
        let (mw, mn) = yes(QKind::Move);
        strat += &format!("  on empty {} / {} ({:.1}%); legal yes {ly} / {ln}; castle yes {cy} / {cn}; move white {mw} / {mn}\n",
            on.iter().filter(|i| i.gold == 0).count(), on.len(), 100.0 * on.iter().filter(|i| i.gold == 0).count() as f64 / on.len().max(1) as f64);
    }
    print!("{strat}");
    if a.items_only { std::fs::write(a.out.join("summary.txt"), &strat).unwrap(); return; }

    // ---- model
    if user_playing() { eprintln!("dota2 is running: not loading the model"); return; }
    let t_load = Instant::now();
    let snap = hf_cache_snapshot(&a.model).expect("model not in the HF cache");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let model = (if a.bf16 { load_hf_llama_family_bf16(&snap, 2048, None) } else { load_hf_llama_family(&snap, 2048, None) }).unwrap();
    let lm = FrozenLm { model, tok, name: a.model.clone() };
    let eos = eos_ids(&snap);
    eprintln!("loaded {} in {:.1}s (eos {eos:?})", a.model, t_load.elapsed().as_secs_f64());

    // timing[label] = (seconds, games)
    let mut timing: BTreeMap<String, (f64, usize)> = BTreeMap::new();
    let mut stopped = false;

    // ---- carried notes: notes[system][game] = note after the last chunk
    let mut notes: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut nf = std::fs::File::create(a.out.join("notes.jsonl")).unwrap();
    for sys in &a.systems {
        let mut finals = Vec::new();
        for (gi, p) in prepared.iter().enumerate() {
            if user_playing() { stopped = true; break; }
            let t = Instant::now();
            let mut note = String::new();
            for (k, chunk) in p.chunks.iter().enumerate() {
                let (n, ntok) = if sys == "NOTES" {
                    greedy_note(&lm, &lm.encode(&notes_prompt(&note, chunk)), a.budget, &eos)
                } else { (p.fens[k].clone(), lm.encode(&p.fens[k]).len()) };
                writeln!(nf, "{}", json!({"system": sys, "game": gi, "id": p.game.id, "chunk": k, "tokens": ntok, "note": n})).unwrap();
                note = n;
            }
            let e = timing.entry(format!("write {sys}")).or_default();
            e.0 += t.elapsed().as_secs_f64();
            e.1 += 1;
            if sys == "NOTES" { eprintln!("notes g{gi} ({} {} cut {}): {:.1}s: {}", p.game.kind.label(), p.game.id, p.game.cut, t.elapsed().as_secs_f64(), note); }
            finals.push(note);
        }
        notes.insert(sys.clone(), finals);
        if stopped { break; }
    }

    // ---- scoring
    let groups: Vec<(GameKind, usize)> = prepared.iter().map(|p| (p.game.kind, p.game.cut)).collect();
    let donors = derangements(&groups, a.seed);
    let mut rows: Vec<Row> = Vec::new();
    let mut rf = std::fs::File::create(a.out.join("results.jsonl")).unwrap();
    let mut scored_games = 0;
    for (gi, p) in prepared.iter().enumerate() {
        if stopped || user_playing() { stopped = true; break; }
        if notes.values().any(|v| v.len() <= gi) { break; }
        let mut timed = |label: &str, f: &mut dyn FnMut() -> Vec<Vec<f32>>| -> Vec<Vec<f32>> {
            let t = Instant::now();
            let s = f();
            let e = timing.entry(format!("read {label}")).or_default();
            e.0 += t.elapsed().as_secs_f64();
            e.1 += 1;
            s
        };
        let none = timed("NONE", &mut || score_context(&lm, &context(p, Condition::None, None), &p.items));
        let push = |cond: Condition, system: &str, der: Option<usize>, scores: Vec<Vec<f32>>, rows: &mut Vec<Row>| {
            for (ii, s) in scores.into_iter().enumerate() {
                let cal: Vec<f32> = s.iter().zip(&none[ii]).map(|(x, y)| x - y).collect();
                rows.push(Row { game: gi, item: ii, cond, system: system.into(), der, raw: s, cal });
            }
        };
        push(Condition::None, SHARED, None, none.clone(), &mut rows);
        for cond in [Condition::LastChunk, Condition::Full, Condition::Fen] {
            let s = timed(cond.label(), &mut || score_context(&lm, &context(p, cond, None), &p.items));
            push(cond, SHARED, None, s, &mut rows);
        }
        for sys in &a.systems {
            let s = timed(&format!("MEMORY {sys}"), &mut || score_context(&lm, &context(p, Condition::Memory, Some(&notes[sys][gi])), &p.items));
            push(Condition::Memory, sys, None, s, &mut rows);
            for (k, &d) in donors[gi].iter().enumerate() {
                let s = timed(&format!("WRONG-GAME {sys} (per derangement)"), &mut || score_context(&lm, &context(p, Condition::WrongGame, Some(&notes[sys][d])), &p.items));
                push(Condition::WrongGame, sys, Some(k), s, &mut rows);
            }
        }
        for r in rows.iter().filter(|r| r.game == gi) {
            let it = &p.items[r.item];
            let (pr, pc) = (argmax(&r.raw), argmax(&r.cal));
            writeln!(rf, "{}", json!({
                "game_id": p.game.id, "game": gi, "kind": p.game.kind.label(), "cut": p.game.cut,
                "qkind": it.qkind.label(), "question": it.question, "answer": it.answer(), "candidates": it.candidates,
                "age": it.age, "bin": it.bin.label(), "condition": r.cond.label(), "system": r.system,
                "derangement": r.der, "donor": r.der.map(|k| prepared[donors[gi][k]].game.id.clone()),
                "reader": a.model, "scores_raw": r.raw, "scores_cal": r.cal,
                "pred_raw": pr, "pred_cal": pc, "correct_raw": pr == it.gold, "correct_cal": pc == it.gold,
            })).unwrap();
        }
        scored_games += 1;
        eprintln!("scored g{gi} ({} {} cut {})", p.game.kind.label(), p.game.id, p.game.cut);
    }

    // ---- transposition pairs
    let mut tp_lines = String::new();
    if a.tp > 0 && !stopped {
        let st = store.as_ref().unwrap();
        let games: Vec<_> = st.iter().map(|g| replay_uci(&g.2)).collect();
        let (pairs, per) = transposition_pairs(&games, &a.tp_plies, a.tp, a.seed);
        tp_lines += &format!("transposition pairs: {} used of {:?} (ply, distinct positions found)\n", pairs.len(), per);
        let mut tf = std::fs::File::create(a.out.join("tp.jsonl")).unwrap();
        // same[cond-system] = (identical answers, questions)
        let mut same: BTreeMap<String, (usize, usize)> = BTreeMap::new();
        for (pi, pair) in pairs.iter().enumerate() {
            if user_playing() { stopped = true; break; }
            let mk = |i: usize| Game { id: st[i].0.clone(), kind: GameKind::Real, cut: pair.ply, moves: games[i][..pair.ply].to_vec() };
            let mut rng = Rng::keyed(a.seed, 13, pi as u64);
            let pa = prepare(mk(pair.a), &mut rng, &mut Balancer::default(), &mut GenStats::default());
            let gb = mk(pair.b);
            let sans_b = san_moves(&gb.moves);
            let items_b: Vec<Item> = pa.items.iter().map(|it| reaged(it, &gb.moves, gb.cut)).collect();
            let pb = Prepared { chunks: chunks(&sans_b, gb.cut), fens: pa.fens.iter().enumerate().map(|(k, _)| fen_of(&position_after(&gb.moves, ((k + 1) * CHUNK).min(gb.cut)))).collect(), sans: sans_b, items: items_b, game: gb };
            let mut preds: BTreeMap<String, [Vec<usize>; 2]> = BTreeMap::new();
            for (m, p) in [&pa, &pb].into_iter().enumerate() {
                let mut ctxs: Vec<(String, String)> = vec![("FULL".into(), context(p, Condition::Full, None))];
                for sys in &a.systems {
                    let note = if sys == "NOTES" {
                        let mut note = String::new();
                        for chunk in &p.chunks { note = greedy_note(&lm, &lm.encode(&notes_prompt(&note, chunk)), a.budget, &eos).0; }
                        note
                    } else { p.fens.last().unwrap().clone() };
                    ctxs.push((format!("MEMORY {sys}"), context(p, Condition::Memory, Some(&note))));
                }
                for (label, ctx) in ctxs {
                    let s = score_context(&lm, &ctx, &p.items);
                    preds.entry(label).or_default()[m] = s.iter().map(|x| argmax(x)).collect();
                }
            }
            for (label, [x, y]) in &preds {
                let e = same.entry(label.clone()).or_default();
                e.0 += x.iter().zip(y).filter(|(a, b)| a == b).count();
                e.1 += x.len();
                writeln!(tf, "{}", json!({"pair": pi, "a": pa.game.id, "b": pb.game.id, "ply": pair.ply, "condition": label,
                    "pred_a": x, "pred_b": y, "gold": pa.items.iter().map(|i| i.gold).collect::<Vec<_>>(),
                    "bins_a": pa.items.iter().map(|i| i.bin.label()).collect::<Vec<_>>(), "bins_b": pb.items.iter().map(|i| i.bin.label()).collect::<Vec<_>>()})).unwrap();
            }
        }
        for (label, (s, n)) in &same { tp_lines += &format!("  consistency {label:22} {:.3} ({s}/{n})\n", *s as f64 / (*n).max(1) as f64); }
    }

    // ---- summary
    let mut out = String::new();
    out += &format!("bf_chess {} (f32={}), {} games scored of {}, seed {}{}\n", a.model, !a.bf16, scored_games, prepared.len(), a.seed,
        if stopped { " -- STOPPED EARLY (dota2 running)" } else { "" });
    out += &strat;
    let labels: Vec<(Condition, String)> = {
        let mut v = vec![(Condition::None, SHARED.to_string()), (Condition::LastChunk, SHARED.into()), (Condition::Full, SHARED.into()), (Condition::Fen, SHARED.into())];
        for s in &a.systems { v.push((Condition::Memory, s.clone())); v.push((Condition::WrongGame, s.clone())); }
        v
    };
    let cell = |kind: GameKind, f: &dyn Fn(&Row, &Item) -> bool| -> BTreeMap<String, Cell> {
        let mut m: BTreeMap<String, Cell> = BTreeMap::new();
        for r in &rows {
            let p = &prepared[r.game];
            if p.game.kind != kind { continue; }
            let it = &p.items[r.item];
            if !f(r, it) { continue; }
            m.entry(row_label(r.cond, &r.system)).or_default().add(argmax(&r.raw) == it.gold, argmax(&r.cal) == it.gold);
        }
        m
    };
    for raw in [true, false] {
        out += &format!("\naccuracy % ({}), all question kinds, by age bin\n", if raw { "RAW, decides" } else { "calibrated: score - NONE score; NONE has no calibrated score" });
        for kind in [GameKind::Real, GameKind::Random] {
            if !prepared.iter().any(|p| p.game.kind == kind) { continue; }
            out += &format!("{:24} {:>5} {:>5} {:>5} {:>5} {:>5} {:>5}  all   [{}]\n", kind.label(), "0", "1", "2", "3+", "untch", "n/a", kind.label());
            let by_bin: Vec<BTreeMap<String, Cell>> = BINS.iter().chain([&Bin::Na]).map(|b| cell(kind, &|_, it| it.bin == *b)).collect();
            let all = cell(kind, &|_, _| true);
            for (c, s) in &labels {
                let l = row_label(*c, s);
                let show = |m: &BTreeMap<String, Cell>| if !raw && *c == Condition::None { "    -".to_string() } else { m.get(&l).copied().unwrap_or_default().pct(raw) };
                out += &format!("  {l:22} {} {}\n", by_bin.iter().map(show).collect::<Vec<_>>().join(" "), show(&all));
            }
        }
    }
    out += "\naccuracy % (raw) by question kind\n";
    for kind in [GameKind::Real, GameKind::Random] {
        if !prepared.iter().any(|p| p.game.kind == kind) { continue; }
        out += &format!("{:24} {}\n", kind.label(), QKINDS.iter().map(|k| format!("{:>6}", k.label())).collect::<Vec<_>>().join(""));
        let by_k: Vec<BTreeMap<String, Cell>> = QKINDS.iter().map(|k| cell(kind, &|_, it| it.qkind == *k)).collect();
        for (c, s) in &labels {
            let l = row_label(*c, s);
            out += &format!("  {l:22} {}\n", by_k.iter().map(|m| format!(" {}", m.get(&l).copied().unwrap_or_default().pct(true))).collect::<Vec<_>>().join(""));
        }
    }
    // Primary: `on` at age >= 1, per game (for the bootstrap over games).
    let on_old = |it: &Item| it.qkind == QKind::On && matches!(it.bin, Bin::A1 | Bin::A2 | Bin::A3p);
    let per_game = |label: &str| -> Vec<(usize, usize, GameKind)> {
        (0..prepared.len()).map(|gi| {
            let mut c = (0, 0, prepared[gi].game.kind);
            for r in rows.iter().filter(|r| r.game == gi && row_label(r.cond, &r.system) == label) {
                let it = &prepared[gi].items[r.item];
                if on_old(it) { c.0 += (argmax(&r.raw) == it.gold) as usize; c.1 += 1; }
            }
            c
        }).collect()
    };
    let boot = |x: &[(usize, usize, GameKind)], y: &[(usize, usize, GameKind)], kind: GameKind| -> (f64, f64) {
        let idx: Vec<usize> = (0..x.len()).filter(|&i| x[i].2 == kind && x[i].1 > 0 && y[i].1 > 0).collect();
        if idx.is_empty() { return (f64::NAN, f64::NAN); }
        let acc = |sel: &[usize], v: &[(usize, usize, GameKind)]| { let (c, n) = sel.iter().fold((0, 0), |a, &i| (a.0 + v[i].0, a.1 + v[i].1)); 100.0 * c as f64 / n as f64 };
        let d0 = acc(&idx, x) - acc(&idx, y);
        let mut rng = Rng::new(a.seed ^ 0xB007);
        let ds: Vec<f64> = (0..1000).map(|_| { let s: Vec<usize> = (0..idx.len()).map(|_| idx[rng.below(idx.len())]).collect(); acc(&s, x) - acc(&s, y) }).collect();
        let m = ds.iter().sum::<f64>() / ds.len() as f64;
        (d0, (ds.iter().map(|d| (d - m).powi(2)).sum::<f64>() / (ds.len() - 1) as f64).sqrt())
    };
    out += "\nprimary: `on`, age >= 1 (raw %), and the spec §5 rules\n";
    for kind in [GameKind::Real, GameKind::Random] {
        if !prepared.iter().any(|p| p.game.kind == kind) { continue; }
        let m = cell(kind, &|_, it| on_old(it));
        out += &format!("  {}: {}\n", kind.label(), labels.iter().map(|(c, s)| { let l = row_label(*c, s); format!("{l} {}", m.get(&l).copied().unwrap_or_default().pct(true).trim()) }).collect::<Vec<_>>().join(" | "));
        for sys in &a.systems {
            let mem = per_game(&format!("MEMORY {sys}"));
            let (dm, sd) = boot(&mem, &per_game("LAST-CHUNK"), kind);
            // WRONG-GAME per game pools its derangements.
            let (dw, sw) = boot(&mem, &per_game(&format!("WRONG-GAME {sys}")), kind);
            out += &format!("    {sys}: d_mem = MEMORY - LAST-CHUNK {dm:+.1} (boot std {sd:.1}, games as units); MEMORY - WRONG-GAME {dw:+.1} (std {sw:.1})\n");
        }
    }
    {
        let rnd = cell(GameKind::Random, &|_, it| on_old(it));
        let g = |l: &str| rnd.get(l).filter(|c| c.n > 0).map(|c| 100.0 * c.raw as f64 / c.n as f64);
        let mv = cell(GameKind::Random, &|_, it| it.qkind == QKind::Move).get("FULL").copied().unwrap_or_default();
        let mvr = cell(GameKind::Real, &|_, it| it.qkind == QKind::Move).get("FULL").copied().unwrap_or_default();
        let (cr, nr) = (mv.raw + mvr.raw, mv.n + mvr.n);
        if let (Some(f), Some(n)) = (g("FEN"), g("NONE")) { out += &format!("  validity: FEN - NONE (on, age>=1, random) {:+.1} (needs >= 20)\n", f - n); }
        if let (Some(f), Some(n)) = (g("MEMORY NOTES-ORACLE"), g("NONE")) { out += &format!("  validity: NOTES-ORACLE - NONE (on, age>=1, random) {:+.1} (needs >= 15)\n", f - n); }
        if nr > 0 { out += &format!("  validity: `move` under FULL {:.1}% (needs >= 90; NB the answer is always white at even cuts)\n", 100.0 * cr as f64 / nr as f64); }
    }
    out += &tp_lines;
    out += "\nspeed (seconds per game, CPU)\n";
    for (k, (s, n)) in &timing { out += &format!("  {k:40} {:7.2} s/game ({n} games)\n", s / *n as f64); }
    print!("{out}");
    std::fs::write(a.out.join("summary.txt"), &out).unwrap();
    std::fs::write(a.out.join("summary.json"), serde_json::to_string_pretty(&json!({
        "model": a.model, "games": a.games, "cuts": a.cuts, "seed": a.seed, "scored_games": scored_games, "stopped": stopped,
        "timing_s_per_game": timing.iter().map(|(k, (s, n))| (k.clone(), s / *n as f64)).collect::<BTreeMap<_, _>>(),
    })).unwrap()).unwrap();
}
