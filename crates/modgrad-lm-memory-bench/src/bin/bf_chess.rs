//! Blindfold chess across contexts: a benchmark for carried state
//! (docs/design/blindfold-chess.md; items in `modgrad_lm_memory_bench::bf_chess`).
//!
//! A game arrives in 10-ply chunks, each read in a fresh context; questions
//! about the position at the cut come in a context with no moves. Systems
//! carry a 96-token note across chunks (NOTES: the reader writes its own;
//! NOTES-ORACLE: the true FEN). Six conditions per item (MEMORY,
//! LAST-CHUNK, NONE, FULL, FEN, WRONG-GAME), each candidate scored by its
//! log-probability after the question (options listed, sorted).
//!
//! Scoring (spec amendment 1): the **calibrated summed log-probability**
//! decides, Σ log p(answer | context) − Σ log p(answer | NONE context), the
//! answer's PMI with the moves. The raw sum and the mean per token (E8's)
//! are reported beside it, in the JSONL and the summary. NONE's calibrated
//! scores are all zero, so NONE has no calibrated accuracy; the
//! reader-validity rules (spec §5) compare against NONE on the raw sum, the
//! calibrated accuracy beside. Transposition-pair consistency compares
//! calibrated decisions.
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
use std::path::PathBuf;
use std::time::Instant;

use modgrad_lm_memory::FrozenLm;
use modgrad_lm_memory_bench::bf_chess::*;
use modgrad_lm_memory_bench::carried::{self, argmax, carry_notes, boot_diff, load_reader, user_playing, Scored, Timing};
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

/// Scores (sums and token counts) of every item's candidates under one
/// context (`carried::score_context`).
fn score_context(lm: &FrozenLm, ctx: &str, items: &[Item]) -> Vec<Scored> {
    let qs: Vec<(String, Vec<String>)> = items.iter().map(|it| (question_prompt(it), it.candidates.clone())).collect();
    carried::score_context(lm, ctx, &qs)
}

/// One scored row. `sum`/`mean`: raw summed / per-token log-probability;
/// `cal`: the sum minus NONE's sum (decides).
#[derive(Clone)]
struct Row { game: usize, item: usize, cond: Condition, system: String, der: Option<usize>, sum: Vec<f32>, mean: Vec<f32>, cal: Vec<f32> }

impl Row {
    /// The row of one item's scores `s` under `cond`, calibrated against
    /// the same item's scores under NONE.
    fn new(game: usize, item: usize, cond: Condition, system: &str, der: Option<usize>, s: Scored, none: &Scored) -> Row {
        let cal = carried::calibrate(&s.sum, &none.sum);
        Row { game, item, cond, system: system.into(), der, mean: s.mean(), sum: s.sum, cal }
    }
    fn pred(&self, s: Score) -> usize { argmax(match s { Score::Cal => &self.cal, Score::Sum => &self.sum, Score::Mean => &self.mean }) }
}

#[derive(Clone, Copy, PartialEq)]
enum Score { Cal, Sum, Mean }
const SCORES: [(Score, &str); 3] = [
    (Score::Cal, "CALIBRATED summed log-prob (score - NONE score), decides; NONE has none"),
    (Score::Sum, "raw summed log-prob"),
    (Score::Mean, "mean log-prob per token (E8's)"),
];

fn pct(c: usize, n: usize) -> String { if n == 0 { "    -".into() } else { format!("{:5.1}", 100.0 * c as f64 / n as f64) } }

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
    let (lm, eos) = load_reader(&a.model, a.bf16);
    eprintln!("loaded {} in {:.1}s (eos {eos:?})", a.model, t_load.elapsed().as_secs_f64());

    // timing[label] = (seconds, games)
    let mut timing = Timing::default();
    let mut stopped = false;

    // ---- carried notes: notes[system][game] = note after the last chunk
    let mut notes: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut nf = std::fs::File::create(a.out.join("notes.jsonl")).unwrap();
    for sys in &a.systems {
        let mut finals = Vec::new();
        for (gi, p) in prepared.iter().enumerate() {
            if user_playing() { stopped = true; break; }
            let t = Instant::now();
            let written = if sys == "NOTES" {
                carry_notes(&lm, &eos, a.budget, &p.chunks, &|prev, chunk| carried::for_reader(&a.model, notes_prompt(prev, chunk)))
            } else { p.fens.iter().map(|f| (f.clone(), lm.encode(f).len())).collect() };
            for (k, (n, ntok)) in written.iter().enumerate() {
                writeln!(nf, "{}", json!({"system": sys, "game": gi, "id": p.game.id, "chunk": k, "tokens": ntok, "note": n})).unwrap();
            }
            let note = written.last().map(|w| w.0.clone()).unwrap_or_default();
            timing.add(&format!("write {sys}"), t.elapsed().as_secs_f64());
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
        let mut timed = |label: &str, f: &mut dyn FnMut() -> Vec<Scored>| -> Vec<Scored> { timing.time(&format!("read {label}"), f) };
        let none = timed("NONE", &mut || score_context(&lm, &context(p, Condition::None, None), &p.items));
        let push = |cond: Condition, system: &str, der: Option<usize>, scores: Vec<Scored>, rows: &mut Vec<Row>| {
            for (ii, s) in scores.into_iter().enumerate() { rows.push(Row::new(gi, ii, cond, system, der, s, &none[ii])); }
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
            let (pc, ps, pm) = (r.pred(Score::Cal), r.pred(Score::Sum), r.pred(Score::Mean));
            writeln!(rf, "{}", json!({
                "game_id": p.game.id, "game": gi, "kind": p.game.kind.label(), "cut": p.game.cut,
                "qkind": it.qkind.label(), "question": it.question, "answer": it.answer(), "candidates": it.candidates,
                "age": it.age, "bin": it.bin.label(), "condition": r.cond.label(), "system": r.system,
                "derangement": r.der, "donor": r.der.map(|k| prepared[donors[gi][k]].game.id.clone()),
                "reader": a.model, "gold": it.gold, "scores_sum": r.sum, "scores_mean": r.mean, "scores_cal": r.cal,
                "pred_cal": pc, "pred_sum": ps, "pred_mean": pm,
                "correct_cal": pc == it.gold, "correct_sum": ps == it.gold, "correct_mean": pm == it.gold,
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
            let pb = Prepared { chunks: chunks(&sans_b, gb.cut), fens: pa.fens.iter().enumerate().map(|(k, _)| fen_of(&position_after(&gb.moves, chunk_end(k, gb.cut)))).collect(), sans: sans_b, items: items_b, game: gb };
            let mut preds: BTreeMap<String, [Vec<usize>; 2]> = BTreeMap::new();
            for (m, p) in [&pa, &pb].into_iter().enumerate() {
                let none = score_context(&lm, &context(p, Condition::None, None), &p.items);
                let mut ctxs: Vec<(String, String)> = vec![("FULL".into(), context(p, Condition::Full, None))];
                for sys in &a.systems {
                    let note = if sys == "NOTES" {
                        carry_notes(&lm, &eos, a.budget, &p.chunks, &|prev, chunk| carried::for_reader(&a.model, notes_prompt(prev, chunk))).pop().map(|w| w.0).unwrap_or_default()
                    } else { p.fens.last().unwrap().clone() };
                    ctxs.push((format!("MEMORY {sys}"), context(p, Condition::Memory, Some(&note))));
                }
                for (label, ctx) in ctxs {
                    let s = score_context(&lm, &ctx, &p.items);
                    preds.entry(label).or_default()[m] = s.into_iter().zip(&none).enumerate()
                        .map(|(ii, (x, n))| Row::new(0, ii, Condition::None, SHARED, None, x, n).pred(Score::Cal)).collect();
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
        for (label, (s, n)) in &same { tp_lines += &format!("  consistency (calibrated) {label:22} {:.3} ({s}/{n})\n", *s as f64 / (*n).max(1) as f64); }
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
    // cells[label] = (correct, n) over rows of `kind` passing `f`, by score.
    let cells = |kind: GameKind, sc: Score, f: &dyn Fn(&Item) -> bool| -> BTreeMap<String, (usize, usize)> {
        let mut m: BTreeMap<String, (usize, usize)> = BTreeMap::new();
        for r in &rows {
            let p = &prepared[r.game];
            if p.game.kind != kind { continue; }
            let it = &p.items[r.item];
            if !f(it) { continue; }
            let e = m.entry(row_label(r.cond, &r.system)).or_default();
            e.0 += (r.pred(sc) == it.gold) as usize;
            e.1 += 1;
        }
        m
    };
    let shown = |m: &BTreeMap<String, (usize, usize)>, l: &str, c: Condition, sc: Score| -> String {
        if sc == Score::Cal && c == Condition::None { "    -".into() } else { m.get(l).map_or("    -".into(), |x| pct(x.0, x.1)) }
    };
    for (sc, title) in SCORES {
        out += &format!("\naccuracy % ({title}), all question kinds, by age bin\n");
        for kind in [GameKind::Real, GameKind::Random] {
            if !prepared.iter().any(|p| p.game.kind == kind) { continue; }
            out += &format!("{:24} {:>5} {:>5} {:>5} {:>5} {:>5} {:>5}  all   [{}]\n", kind.label(), "0", "1", "2", "3+", "untch", "n/a", kind.label());
            let by_bin: Vec<_> = BINS.iter().chain([&Bin::Na]).map(|b| cells(kind, sc, &|it| it.bin == *b)).collect();
            let all = cells(kind, sc, &|_| true);
            for (c, s) in &labels {
                let l = row_label(*c, s);
                out += &format!("  {l:22} {} {}\n", by_bin.iter().map(|m| shown(m, &l, *c, sc)).collect::<Vec<_>>().join(" "), shown(&all, &l, *c, sc));
            }
        }
    }
    out += "\naccuracy % by question kind, calibrated (raw sum / mean per token in brackets)\n";
    for kind in [GameKind::Real, GameKind::Random] {
        if !prepared.iter().any(|p| p.game.kind == kind) { continue; }
        out += &format!("{:24} {}\n", kind.label(), QKINDS.iter().map(|k| format!("{:>20}", k.label())).collect::<Vec<_>>().join(""));
        let by_k: Vec<[BTreeMap<String, (usize, usize)>; 3]> = QKINDS.iter()
            .map(|k| [Score::Cal, Score::Sum, Score::Mean].map(|sc| cells(kind, sc, &|it| it.qkind == *k))).collect();
        for (c, s) in &labels {
            let l = row_label(*c, s);
            out += &format!("  {l:22} {}\n", by_k.iter().map(|m| format!(" {} [{}/{}]", shown(&m[0], &l, *c, Score::Cal),
                shown(&m[1], &l, *c, Score::Sum).trim(), shown(&m[2], &l, *c, Score::Mean).trim())).collect::<Vec<_>>().join(""));
        }
    }
    // Primary: `on` at age >= 1, calibrated, per game (for the bootstrap over games).
    let on_old = |it: &Item| it.qkind == QKind::On && matches!(it.bin, Bin::A1 | Bin::A2 | Bin::A3p);
    let per_game = |label: &str| -> Vec<(usize, usize, GameKind)> {
        (0..prepared.len()).map(|gi| {
            let mut c = (0, 0, prepared[gi].game.kind);
            for r in rows.iter().filter(|r| r.game == gi && row_label(r.cond, &r.system) == label) {
                let it = &prepared[gi].items[r.item];
                if on_old(it) { c.0 += (r.pred(Score::Cal) == it.gold) as usize; c.1 += 1; }
            }
            c
        }).collect()
    };
    let boot = |x: &[(usize, usize, GameKind)], y: &[(usize, usize, GameKind)], kind: GameKind| -> (f64, f64) {
        let idx: Vec<usize> = (0..x.len()).filter(|&i| x[i].2 == kind && x[i].1 > 0 && y[i].1 > 0).collect();
        let cn = |v: &[(usize, usize, GameKind)]| v.iter().map(|t| (t.0, t.1)).collect::<Vec<_>>();
        boot_diff(&cn(x), &cn(y), &idx, a.seed ^ 0xB007)
    };
    out += "\nprimary: `on`, age >= 1, calibrated summed log-prob % (raw sum / mean per token in brackets); bootstrap: games as units\n";
    for kind in [GameKind::Real, GameKind::Random] {
        if !prepared.iter().any(|p| p.game.kind == kind) { continue; }
        let m: [BTreeMap<String, (usize, usize)>; 3] = [Score::Cal, Score::Sum, Score::Mean].map(|sc| cells(kind, sc, &on_old));
        out += &format!("  {}: {}\n", kind.label(), labels.iter().map(|(c, s)| { let l = row_label(*c, s);
            format!("{l} {} [{}/{}]", shown(&m[0], &l, *c, Score::Cal).trim(), shown(&m[1], &l, *c, Score::Sum).trim(), shown(&m[2], &l, *c, Score::Mean).trim()) }).collect::<Vec<_>>().join(" | "));
        for sys in &a.systems {
            let mem = per_game(&format!("MEMORY {sys}"));
            let (dm, sd) = boot(&mem, &per_game("LAST-CHUNK"), kind);
            // WRONG-GAME per game pools its derangements.
            let (dw, sw) = boot(&mem, &per_game(&format!("WRONG-GAME {sys}")), kind);
            out += &format!("    {sys}: d_mem = MEMORY - LAST-CHUNK {dm:+.1} (boot std {sd:.1}, games as units); MEMORY - WRONG-GAME {dw:+.1} (std {sw:.1})\n");
        }
    }
    {
        out += "\nreader validity (spec §5; `on`, age >= 1, random games; NONE compared on the raw sum, since its calibrated scores are all zero; calibrated accuracy beside)\n";
        let acc = |m: &BTreeMap<String, (usize, usize)>, l: &str| m.get(l).filter(|x| x.1 > 0).map(|x| 100.0 * x.0 as f64 / x.1 as f64);
        let raw = cells(GameKind::Random, Score::Sum, &on_old);
        let cal = cells(GameKind::Random, Score::Cal, &on_old);
        if let Some(none) = acc(&raw, "NONE") {
            for (l, need) in [("FEN", 20.0), ("MEMORY NOTES-ORACLE", 15.0)] {
                match acc(&raw, l) {
                    Some(x) => out += &format!("  validity: {l} - NONE (raw sum) {:+.1} (needs >= {need}; NONE {none:.1}, {l} {x:.1}; calibrated {l} {})\n",
                        x - none, acc(&cal, l).map_or("-".into(), |c| format!("{c:.1}"))),
                    None => out += &format!("  validity: {l} not run\n"),
                }
            }
        }
        // `move` under FULL, both kinds pooled: calibrated decides, raw sum beside.
        let mv = |sc: Score| [GameKind::Real, GameKind::Random].iter().map(|k| cells(*k, sc, &|it| it.qkind == QKind::Move).get("FULL").copied().unwrap_or_default())
            .fold((0, 0), |a, x| (a.0 + x.0, a.1 + x.1));
        let ((cc, n), (cs, _)) = (mv(Score::Cal), mv(Score::Sum));
        if n > 0 { out += &format!("  validity: `move` under FULL {:.1}% calibrated (needs >= 90; raw sum {:.1}%)\n", 100.0 * cc as f64 / n as f64, 100.0 * cs as f64 / n as f64); }
    }
    out += &tp_lines;
    out += "\nspeed (seconds per game, CPU)\n";
    out += &timing.lines("game");
    print!("{out}");
    std::fs::write(a.out.join("summary.txt"), &out).unwrap();
    std::fs::write(a.out.join("summary.json"), serde_json::to_string_pretty(&json!({
        "model": a.model, "games": a.games, "cuts": a.cuts, "seed": a.seed, "scored_games": scored_games, "stopped": stopped,
        "timing_s_per_game": timing.per_unit(),
    })).unwrap()).unwrap();
}

#[cfg(test)]
mod tests {
    use super::*;
    use modgrad_transformer::seq::{tiny_llama_model, LayerCache, Segment};

    /// Word-hash token ids for the tiny model (vocab 50, max_seq_len 64):
    /// the last `keep` words of `s` (as in `carried`'s tests).
    fn enc(s: &str, keep: usize) -> Vec<u32> {
        let v: Vec<u32> = s.split_whitespace().map(|w| { let mut h: u32 = 2166136261; for b in w.bytes() { h = (h ^ b as u32).wrapping_mul(16777619); } h % 50 }).collect();
        v[v.len().saturating_sub(keep)..].to_vec()
    }

    /// The runner's decision (`Row::new` + `Score::Cal`) on the tiny model
    /// equals argmax over candidates of Σ log p(c | ctx, q) − Σ log p(c | NONE, q),
    /// the sums computed independently by plain full forwards; the sum and
    /// mean predictions are the argmaxes of those scores.
    #[test]
    fn calibrated_sum_decides_on_the_tiny_model() {
        let model = tiny_llama_model(5);
        let vocab = model.config.vocab_size.get();
        let (ps, _, _) = build(None, 3, &[40], 0);
        let p = &ps[0];
        let items: Vec<(Vec<u32>, Vec<Vec<u32>>)> = p.items.iter().take(8).map(|it| (enc(&question_prompt(it), 12),
            it.candidates.iter().map(|c| { let mut e = enc(&format!("x {c}"), 3); if e.is_empty() { e.push(1) } e }).collect())).collect();
        let run = |ctx: &[u32]| { let mut caches = vec![LayerCache::default(); model.blocks.len()]; carried::advance(&model, &mut caches, ctx); carried::score_items(&model, &caches, &items) };
        // Σ log p(c | pre, prompt) by one full forward over the whole sequence.
        let full = |pre: &[u32], prompt: &[u32], c: &[u32]| -> f32 {
            let toks: Vec<u32> = pre.iter().chain(prompt).chain(c).copied().collect();
            let mut h = model.embed_seq(&toks);
            for blk in &model.blocks { blk.forward_seq(&mut h, &[Segment { start: 0, len: toks.len() }], &model.rope, &model.lambdas, None); }
            let at = pre.len() + prompt.len();
            let (lg, _) = model.logits_rows(&h, &(0..c.len()).map(|j| at + j - 1).collect::<Vec<_>>());
            lg.chunks(vocab).zip(c).map(|(row, &t)| { let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max); row[t as usize] - (m + row.iter().map(|x| (x - m).exp()).sum::<f32>().ln()) }).sum()
        };
        let none_ctx = enc(&context(p, Condition::None, None), 20);
        let none = run(&none_ctx);
        let (mut nonzero, mut strict) = (false, 0);
        for (cond, mem) in [(Condition::None, None), (Condition::LastChunk, None), (Condition::Full, None), (Condition::Fen, None), (Condition::Memory, Some(p.fens.last().unwrap().as_str()))] {
            let ctx = enc(&context(p, cond, mem), 20);
            for (ii, s) in run(&ctx).into_iter().enumerate() {
                let r = Row::new(0, ii, cond, SHARED, None, s.clone(), &none[ii]);
                let (prompt, conts) = &items[ii];
                let pmi: Vec<f32> = conts.iter().map(|c| full(&ctx, prompt, c) - full(&none_ctx, prompt, c)).collect();
                for (x, y) in r.cal.iter().zip(&pmi) { assert!((x - y).abs() < 1e-4, "{cond:?} item {ii}: {:?} vs {pmi:?}", r.cal); }
                nonzero |= pmi.iter().any(|x| x.abs() > 1e-3);
                if cond == Condition::None { assert!(r.cal.iter().all(|x| *x == 0.0)); }
                // Candidates whose hashed tokens collide tie exactly; elsewhere the
                // decision is the argmax itself, and a tie may go either way.
                let mut sorted = pmi.clone();
                sorted.sort_by(|a, b| b.total_cmp(a));
                if cond != Condition::None {
                    if sorted[0] - sorted[1] > 1e-3 { assert_eq!(r.pred(Score::Cal), argmax(&pmi)); strict += 1; }
                    else { assert!(pmi[r.pred(Score::Cal)] >= sorted[0] - 1e-4); }
                }
                assert_eq!(r.pred(Score::Sum), argmax(&s.sum));
                assert_eq!(r.pred(Score::Mean), argmax(&s.mean()));
            }
        }
        assert!(nonzero, "the contexts change the scores");
        assert!(strict >= 20, "too few strict decisions checked: {strict}");
    }
}
