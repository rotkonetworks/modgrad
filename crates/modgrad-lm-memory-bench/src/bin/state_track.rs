//! Carried state outside chess: inventory, files, people
//! (docs/design/state-tracking.md; items in `modgrad_lm_memory_bench::state_track`,
//! the shared machinery in `modgrad_lm_memory_bench::carried`).
//!
//! An episode is an opening (chunk 0) and 10-event chunks, each read in a
//! fresh context; 20 questions about the final state come in a context with
//! no events. Systems carry a 96-token note across chunks (NOTES: the reader
//! writes its own; NOTES-ORACLE: the true state, `Episode.state`). Six
//! conditions per item: MEMORY, LAST-CHUNK, NONE, FULL, ORACLE-STATE,
//! WRONG-EPISODE (up to 3 derangements within the same domain and event
//! count).
//!
//! The opening plays chess's start position: it is in every reader context
//! and every NOTES prompt, so NONE is the opening alone. Scoring
//! (blindfold-chess amendment 1): the **calibrated summed log-probability**
//! decides, Σ log p(answer | context) − Σ log p(answer | NONE), the answer's
//! PMI with what the context adds to the opening. The raw sum and the mean
//! per token are reported. NONE's calibrated scores are all zero, so NONE
//! has no calibrated accuracy; the reader-validity rules (spec §3) compare
//! against NONE on the raw sum, the calibrated oracle accuracy beside.
//!
//!   state_track [--episodes 200] [--events 40,60,80] [--seed 0]
//!               [--domains inventory,files,people]
//!               [--model HuggingFaceTB/SmolLM2-360M | HuggingFaceTB/SmolLM3-3B]
//!               [--bf16] [--systems NOTES,NOTES-ORACLE] [--budget 96]
//!               [--out DIR] [--items-only] [--smoke N]
//!
//! `--smoke N` = N episodes per domain, out dir `benchmarks/state_track/smoke_…`
//! (use `--events 40` so each (domain, events) group holds N episodes and
//! WRONG-EPISODE has donors). `--items-only` writes the items and their
//! stratification and stops (no model). Before each episode the run checks
//! `pgrep -x dota2`; if the game is running it writes what it has and exits.
//!
//! Outputs in `--out`: `items.jsonl` (one line per episode), `notes.jsonl`
//! (every note written), `results.jsonl` (one line per item × condition ×
//! system × derangement), `summary.txt` / `summary.json`.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use modgrad_lm_memory::FrozenLm;
use modgrad_lm_memory_bench::carried::{self, argmax, boot_diff, carry_notes, load_reader, notes_verdict, user_playing, Condition, Scored, Timing};
use modgrad_lm_memory_bench::state_track::*;
use serde_json::json;

const SYSTEMS: [&str; 2] = ["NOTES", "NOTES-ORACLE"];
/// `system` of rows whose context does not depend on the carrier.
const SHARED: &str = "-";
const BIN_LABELS: [&str; 5] = ["untouched", "0", "1", "2", "3+"];

struct Args {
    episodes: usize,
    events: Vec<usize>,
    seed: u64,
    domains: Vec<Domain>,
    model: String,
    bf16: bool,
    systems: Vec<String>,
    budget: usize,
    out: PathBuf,
    items_only: bool,
}

fn parse_args() -> Args {
    let mut a = Args {
        episodes: 200, events: EVENT_COUNTS.to_vec(), seed: 0, domains: DOMAINS.to_vec(),
        model: "HuggingFaceTB/SmolLM2-360M".into(), bf16: false, systems: SYSTEMS.iter().map(|s| s.to_string()).collect(),
        budget: 96, out: PathBuf::new(), items_only: false,
    };
    let mut it = std::env::args().skip(1);
    let (mut out, mut smoke) = (None, None);
    while let Some(k) = it.next() {
        let mut v = || it.next().unwrap_or_else(|| panic!("{k} needs a value"));
        match k.as_str() {
            "--episodes" => a.episodes = v().parse().unwrap(),
            "--events" => a.events = v().split(',').map(|x| x.trim().parse().expect("event counts")).collect(),
            "--seed" => a.seed = v().parse().unwrap(),
            "--domains" => a.domains = v().split(',').map(|d| Domain::parse(d).unwrap_or_else(|| panic!("domain {d}: inventory, files, people"))).collect(),
            "--model" => a.model = v(),
            "--bf16" => a.bf16 = true,
            "--systems" => a.systems = v().split(',').map(str::to_string).collect(),
            "--budget" => a.budget = v().parse().unwrap(),
            "--out" => out = Some(PathBuf::from(v())),
            "--items-only" => a.items_only = true,
            "--smoke" => smoke = Some(v().parse::<usize>().unwrap()),
            "--help" | "-h" => { println!("see the doc comment of src/bin/state_track.rs"); std::process::exit(0) }
            _ => panic!("unknown argument {k}"),
        }
    }
    if let Some(n) = smoke { a.episodes = n; }
    assert!(a.events.iter().all(|e| *e > 0 && e % EVENTS_PER_CHUNK == 0), "event counts must be multiples of {EVENTS_PER_CHUNK}");
    assert!(a.systems.iter().all(|s| SYSTEMS.contains(&s.as_str())), "systems: NOTES, NOTES-ORACLE");
    let short = a.model.rsplit('/').next().unwrap().to_lowercase();
    let ev = a.events.iter().map(|e| e.to_string()).collect::<Vec<_>>().join("-");
    a.out = out.unwrap_or_else(|| PathBuf::from(match smoke {
        Some(n) => format!("benchmarks/state_track/smoke_{short}_n{n}_e{ev}_s{}", a.seed),
        None => format!("benchmarks/state_track/{short}_n{}_s{}", a.episodes, a.seed),
    }));
    a
}

/// Scores of every question of an episode under one context.
fn score_context(lm: &FrozenLm, ctx: &str, qs: &[Question]) -> Vec<Scored> {
    let qs: Vec<(String, Vec<String>)> = qs.iter().map(|q| (question_prompt(q), q.candidates.clone())).collect();
    carried::score_context(lm, ctx, &qs)
}

/// One scored row. `sum`/`mean`: raw summed / per-token log-probability;
/// `cal`: the sum minus NONE's sum (decides).
struct Row { unit: usize, item: usize, cond: Condition, system: String, der: Option<usize>, sum: Vec<f32>, mean: Vec<f32>, cal: Vec<f32> }

impl Row {
    fn pred(&self, s: Score) -> usize { argmax(match s { Score::Cal => &self.cal, Score::Sum => &self.sum, Score::Mean => &self.mean }) }
}

#[derive(Clone, Copy, PartialEq)]
enum Score { Cal, Sum, Mean }
const SCORES: [(Score, &str); 3] = [
    (Score::Cal, "CALIBRATED summed log-prob (score - NONE score), decides; NONE has none"),
    (Score::Sum, "raw summed log-prob"),
    (Score::Mean, "mean log-prob per token (E8's)"),
];

fn row_label(cond: Condition, system: &str) -> String {
    let l = cond.label(&NAMES);
    if system == SHARED { l.to_string() } else { format!("{l} {system}") }
}

fn pct(c: usize, n: usize) -> String { if n == 0 { "    -".into() } else { format!("{:5.1}", 100.0 * c as f64 / n as f64) } }

fn main() {
    let a = parse_args();
    std::fs::create_dir_all(&a.out).expect("out dir");

    // ---- items
    let units = build(&a.domains, a.episodes, &a.events, a.seed);
    {
        let mut f = std::fs::File::create(a.out.join("items.jsonl")).unwrap();
        for (ui, u) in units.iter().enumerate() {
            writeln!(f, "{}", json!({"unit": ui, "domain": u.domain.label(), "index": u.index, "events": u.n_events, "seed": u.seed,
                "chunks": u.ep.chunks, "state": u.ep.state,
                "questions": u.ep.questions.iter().map(|q| json!({"kind": q.kind, "text": q.text, "candidates": q.candidates, "gold": q.gold,
                    "answer": q.candidates[q.gold], "bin": q.age.bin(), "stale": q.stale, "changes": q.changes})).collect::<Vec<_>>()})).unwrap();
        }
    }
    let mut strat = format!("items: {} episodes per domain ({:?}), events {:?}, seed {}, split Test\n", a.episodes,
        a.domains.iter().map(|d| d.label()).collect::<Vec<_>>(), a.events, a.seed);
    for d in &a.domains {
        let us: Vec<&Unit> = units.iter().filter(|u| u.domain == *d).collect();
        let qs: Vec<&Question> = us.iter().flat_map(|u| &u.ep.questions).collect();
        strat += &format!("{} ({} episodes; events {}):\n  kind       untch      0      1      2     3+  total  >=2chg  yes/2-way\n", d.label(), us.len(),
            a.events.iter().map(|e| format!("{e}:{}", us.iter().filter(|u| u.n_events == *e).count())).collect::<Vec<_>>().join(" "));
        let mut kinds: Vec<&str> = qs.iter().map(|q| q.kind).collect();
        kinds.sort();
        kinds.dedup();
        for k in kinds.iter().map(|k| Some(*k)).chain([None]) {
            let v: Vec<&&Question> = qs.iter().filter(|q| k.is_none_or(|k| q.kind == k)).collect();
            let mut line = format!("  {:9}", k.unwrap_or("all"));
            for b in BIN_LABELS { line += &format!(" {:6}", v.iter().filter(|q| q.age.bin() == b).count()); }
            let yn: Vec<_> = v.iter().filter(|q| q.candidates.len() == 2).collect();
            let yes = if yn.is_empty() { "-".to_string() } else { format!("{}/{}", yn.iter().filter(|q| q.gold == 0).count(), yn.len()) };
            strat += &format!("{line} {:6} {:6.1}%  {yes}\n", v.len(), 100.0 * v.iter().filter(|q| q.changes >= 2).count() as f64 / v.len().max(1) as f64);
        }
    }
    print!("{strat}");
    if a.items_only { std::fs::write(a.out.join("summary.txt"), &strat).unwrap(); return; }

    // ---- model
    if user_playing() { eprintln!("dota2 is running: not loading the model"); return; }
    let t_load = Instant::now();
    let (lm, eos) = load_reader(&a.model, a.bf16);
    eprintln!("loaded {} in {:.1}s (eos {eos:?})", a.model, t_load.elapsed().as_secs_f64());
    let mut timing = Timing::default();
    let mut stopped = false;

    // ---- carried notes: notes[system][unit] = note after the last chunk
    let mut notes: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut note_tokens: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    let mut nf = std::fs::File::create(a.out.join("notes.jsonl")).unwrap();
    for sys in &a.systems {
        let mut finals = Vec::new();
        for (ui, u) in units.iter().enumerate() {
            if user_playing() { stopped = true; break; }
            let t = Instant::now();
            let chunks: Vec<String> = u.events().iter().map(|c| events_text(c)).collect();
            // NOTES-ORACLE: only the final state is scored, so it is the one note.
            let written: Vec<(usize, String, usize)> = if sys == "NOTES" {
                carry_notes(&lm, &eos, a.budget, &chunks, &|prev, chunk| carried::for_reader(&a.model, notes_prompt(&u.ep, prev, chunk)))
                    .into_iter().enumerate().map(|(k, (n, t))| (k + 1, n, t)).collect()
            } else { vec![(u.ep.chunks.len() - 1, u.ep.state.clone(), lm.encode(&u.ep.state).len())] };
            for (k, n, ntok) in &written {
                writeln!(nf, "{}", json!({"system": sys, "unit": ui, "domain": u.domain.label(), "index": u.index, "chunk": k, "tokens": ntok, "note": n})).unwrap();
            }
            let (_, note, ntok) = written.last().cloned().unwrap();
            assert!(sys == "NOTES" || ntok <= a.budget, "NOTES-ORACLE note of {ntok} tokens exceeds the {} budget (state-tracking.md amendment 3)", a.budget);
            timing.add(&format!("write {sys}"), t.elapsed().as_secs_f64());
            if sys == "NOTES" { eprintln!("notes u{ui} ({} #{} {} events): {:.1}s: {note}", u.domain.label(), u.index, u.n_events, t.elapsed().as_secs_f64()); }
            note_tokens.entry(sys.clone()).or_default().push(ntok);
            finals.push(note);
        }
        notes.insert(sys.clone(), finals);
        if stopped { break; }
    }

    // ---- scoring
    let groups: Vec<u64> = units.iter().map(Unit::group).collect();
    let donors = carried::derangements(&groups, a.seed);
    let mut rows: Vec<Row> = Vec::new();
    let mut rf = std::fs::File::create(a.out.join("results.jsonl")).unwrap();
    let mut scored = 0;
    for (ui, u) in units.iter().enumerate() {
        if stopped || user_playing() { stopped = true; break; }
        if notes.values().any(|v| v.len() <= ui) { break; }
        let qs = &u.ep.questions;
        let first = rows.len();
        let none = timing.time("read NONE", || score_context(&lm, &context(&u.ep, Condition::None, None), qs));
        let push = |cond: Condition, system: &str, der: Option<usize>, scores: Vec<Scored>, rows: &mut Vec<Row>| {
            for (ii, s) in scores.into_iter().enumerate() {
                let cal = carried::calibrate(&s.sum, &none[ii].sum);
                rows.push(Row { unit: ui, item: ii, cond, system: system.into(), der, mean: s.mean(), sum: s.sum, cal });
            }
        };
        push(Condition::None, SHARED, None, none.clone(), &mut rows);
        for cond in [Condition::LastChunk, Condition::Full, Condition::Oracle] {
            let s = timing.time(&format!("read {}", cond.label(&NAMES)), || score_context(&lm, &context(&u.ep, cond, None), qs));
            push(cond, SHARED, None, s, &mut rows);
        }
        for sys in &a.systems {
            let s = timing.time(&format!("read MEMORY {sys}"), || score_context(&lm, &context(&u.ep, Condition::Memory, Some(&notes[sys][ui])), qs));
            push(Condition::Memory, sys, None, s, &mut rows);
            for (k, &d) in donors[ui].iter().enumerate() {
                let s = timing.time(&format!("read WRONG-EPISODE {sys} (per derangement)"), || score_context(&lm, &context(&u.ep, Condition::Wrong, Some(&notes[sys][d])), qs));
                push(Condition::Wrong, sys, Some(k), s, &mut rows);
            }
        }
        for r in &rows[first..] {
            let q = &qs[r.item];
            let (pc, ps, pm) = (r.pred(Score::Cal), r.pred(Score::Sum), r.pred(Score::Mean));
            writeln!(rf, "{}", json!({
                "unit": ui, "domain": u.domain.label(), "index": u.index, "events": u.n_events,
                "kind": q.kind, "question": q.text, "answer": q.candidates[q.gold], "candidates": q.candidates, "gold": q.gold,
                "bin": q.age.bin(), "changes": q.changes, "stale": q.stale,
                "condition": r.cond.label(&NAMES), "system": r.system, "derangement": r.der,
                "donor": r.der.map(|k| json!({"domain": units[donors[ui][k]].domain.label(), "index": units[donors[ui][k]].index})),
                "reader": a.model, "scores_sum": r.sum, "scores_mean": r.mean, "scores_cal": r.cal,
                "pred_cal": pc, "pred_sum": ps, "pred_mean": pm,
                "correct_cal": pc == q.gold, "correct_sum": ps == q.gold, "correct_mean": pm == q.gold,
            })).unwrap();
        }
        scored += 1;
        eprintln!("scored u{ui} ({} #{} {} events)", u.domain.label(), u.index, u.n_events);
    }

    // ---- summary
    let mut out = format!("state_track {} (f32={}), {} episodes scored of {}, seed {}{}\n", a.model, !a.bf16, scored, units.len(), a.seed,
        if stopped { " -- STOPPED EARLY (dota2 running)" } else { "" });
    out += &strat;
    for (sys, t) in &note_tokens {
        out += &format!("final note tokens {sys}: mean {:.1}, max {} (budget {}{})\n", t.iter().sum::<usize>() as f64 / t.len().max(1) as f64,
            t.iter().max().unwrap_or(&0), a.budget, if sys == "NOTES-ORACLE" { "; the oracle is not truncated" } else { "" });
    }
    let labels: Vec<(Condition, String)> = {
        let mut v = vec![(Condition::None, SHARED.to_string()), (Condition::LastChunk, SHARED.into()), (Condition::Full, SHARED.into()), (Condition::Oracle, SHARED.into())];
        for s in &a.systems { v.push((Condition::Memory, s.clone())); v.push((Condition::Wrong, s.clone())); }
        v
    };
    let q_of = |r: &Row| &units[r.unit].ep.questions[r.item];
    // cells[label] = (correct, n) over rows in `domain` passing `f`, by score.
    let cells = |domain: Domain, s: Score, f: &dyn Fn(&Question) -> bool| -> BTreeMap<String, (usize, usize)> {
        let mut m: BTreeMap<String, (usize, usize)> = BTreeMap::new();
        for r in rows.iter().filter(|r| units[r.unit].domain == domain) {
            let q = q_of(r);
            if !f(q) { continue; }
            let e = m.entry(row_label(r.cond, &r.system)).or_default();
            e.0 += (r.pred(s) == q.gold) as usize;
            e.1 += 1;
        }
        m
    };
    let shown = |m: &BTreeMap<String, (usize, usize)>, l: &str, c: Condition, s: Score| -> String {
        if s == Score::Cal && c == Condition::None { "    -".into() } else { m.get(l).map_or("    -".into(), |x| pct(x.0, x.1)) }
    };
    for (s, title) in SCORES {
        out += &format!("\naccuracy % ({title}), by age bin\n");
        for d in &a.domains {
            out += &format!("{:28} {:>5} {:>5} {:>5} {:>5} {:>5}  >=1    all   [{}]\n", d.label(), "untch", "0", "1", "2", "3+", d.label());
            let by_bin: Vec<_> = BIN_LABELS.iter().map(|b| cells(*d, s, &|q| q.age.bin() == *b)).collect();
            let old = cells(*d, s, &|q| matches!(q.age.bin(), "1" | "2" | "3+"));
            let all = cells(*d, s, &|_| true);
            for (c, sys) in &labels {
                let l = row_label(*c, sys);
                out += &format!("  {l:26} {} {} {}\n", by_bin.iter().map(|m| shown(m, &l, *c, s)).collect::<Vec<_>>().join(" "), shown(&old, &l, *c, s), shown(&all, &l, *c, s));
            }
        }
    }
    out += "\naccuracy % (calibrated) by question kind, all ages; chance in brackets\n";
    for d in &a.domains {
        let mut kinds: Vec<&str> = units.iter().filter(|u| u.domain == *d).flat_map(|u| u.ep.questions.iter().map(|q| q.kind)).collect();
        kinds.sort();
        kinds.dedup();
        let chance = |k: &str| { let v: Vec<f64> = units.iter().filter(|u| u.domain == *d).flat_map(|u| &u.ep.questions).filter(|q| q.kind == k).map(|q| 1.0 / q.candidates.len() as f64).collect(); 100.0 * v.iter().sum::<f64>() / v.len().max(1) as f64 };
        out += &format!("{:28} {}\n", d.label(), kinds.iter().map(|k| format!("{:>9}", format!("{k}[{:.0}]", chance(k)))).collect::<String>());
        let by_k: Vec<_> = kinds.iter().map(|k| cells(*d, Score::Cal, &|q| q.kind == *k)).collect();
        for (c, sys) in &labels {
            let l = row_label(*c, sys);
            out += &format!("  {l:26} {}\n", by_k.iter().map(|m| format!("    {}", shown(m, &l, *c, Score::Cal))).collect::<String>());
        }
    }

    // ---- primary: age >= 1, calibrated, per episode (bootstrap over episodes)
    let old = |q: &Question| matches!(q.age.bin(), "1" | "2" | "3+");
    let per_unit = |label: &str, s: Score| -> Vec<(usize, usize)> {
        let mut v = vec![(0, 0); units.len()];
        for r in rows.iter().filter(|r| row_label(r.cond, &r.system) == label) {
            let q = q_of(r);
            if old(q) { v[r.unit].0 += (r.pred(s) == q.gold) as usize; v[r.unit].1 += 1; }
        }
        v
    };
    let mut verdicts = BTreeMap::new();
    out += "\nprimary: age >= 1, calibrated summed log-prob (bootstrap: episodes as units)\n";
    for d in &a.domains {
        let m = cells(*d, Score::Cal, &old);
        out += &format!("  {}: {}\n", d.label(), labels.iter().filter(|(c, _)| *c != Condition::None)
            .map(|(c, s)| { let l = row_label(*c, s); format!("{l} {}", m.get(&l).map_or("-".into(), |x| pct(x.0, x.1).trim().to_string())) }).collect::<Vec<_>>().join(" | "));
        for sys in &a.systems {
            let mem = per_unit(&format!("MEMORY {sys}"), Score::Cal);
            let last = per_unit("LAST-CHUNK", Score::Cal);
            let wrong = per_unit(&format!("WRONG-EPISODE {sys}"), Score::Cal);
            let idx = |y: &[(usize, usize)]| (0..units.len()).filter(|&i| units[i].domain == *d && mem[i].1 > 0 && y[i].1 > 0).collect::<Vec<_>>();
            let (dm, sd) = boot_diff(&mem, &last, &idx(&last), a.seed ^ 0xB007);
            let (dw, sw) = boot_diff(&mem, &wrong, &idx(&wrong), a.seed ^ 0xB007);
            let v = notes_verdict(dm, sd, if dw.is_nan() { f64::NEG_INFINITY } else { dw });
            out += &format!("    {sys}: d_mem = MEMORY - LAST-CHUNK {dm:+.1} (boot std {sd:.1}); specificity MEMORY - WRONG-EPISODE {dw:+.1} (std {sw:.1}){}\n",
                if sys == "NOTES" { format!("; verdict {v}") } else { String::new() });
            if sys == "NOTES" { verdicts.insert(d.label(), v); }
        }
    }

    // ---- stale-value rate
    out += "\nstale-value rate: wrong answers on entities changed >= 2 times that name an earlier value (`stale`; for PEOPLE `previous`, the current one)\n";
    out += &format!("  {:28} {:>22} {:>22} {:>22}\n", "", "calibrated all", "calibrated n-way", "raw sum all");
    for d in &a.domains {
        out += &format!("  {}\n", d.label());
        for (c, sys) in &labels {
            let l = row_label(*c, sys);
            let rate = |s: Score, nway: bool| -> String {
                let (mut st, mut wr) = (0, 0);
                for r in rows.iter().filter(|r| units[r.unit].domain == *d && row_label(r.cond, &r.system) == l) {
                    let q = q_of(r);
                    if q.changes < 2 || (nway && q.candidates.len() <= 2) { continue; }
                    let p = r.pred(s);
                    if p == q.gold { continue; }
                    wr += 1;
                    st += q.stale.contains(&p) as usize;
                }
                if wr == 0 || (s == Score::Cal && *c == Condition::None) { "-".into() } else { format!("{:.1}% ({st}/{wr})", 100.0 * st as f64 / wr as f64) }
            };
            out += &format!("    {l:26} {:>22} {:>22} {:>22}\n", rate(Score::Cal, false), rate(Score::Cal, true), rate(Score::Sum, false));
        }
    }

    // ---- reader validity (spec §3), raw summed log-prob against NONE
    out += "\nreader validity (age >= 1; NONE compared on the raw sum, since its calibrated scores are all zero; calibrated accuracy beside)\n";
    let mut validity = BTreeMap::new();
    for d in &a.domains {
        for (part, f) in [("all", &(|q: &Question| old(q)) as &dyn Fn(&Question) -> bool), ("yes/no", &|q: &Question| old(q) && q.candidates.len() == 2), ("n-way", &|q: &Question| old(q) && q.candidates.len() > 2)] {
            let raw = cells(*d, Score::Sum, f);
            let cal = cells(*d, Score::Cal, f);
            let acc = |m: &BTreeMap<String, (usize, usize)>, l: &str| m.get(l).filter(|x| x.1 > 0).map(|x| 100.0 * x.0 as f64 / x.1 as f64);
            let Some(none) = acc(&raw, "NONE") else { continue };
            let mut line = format!("  {:10} {:7} NONE {none:.1}", d.label(), part);
            let mut ok = true;
            for (l, need) in [("ORACLE-STATE", 20.0), ("MEMORY NOTES-ORACLE", 15.0)] {
                match acc(&raw, l) {
                    Some(x) => { ok &= x - none >= need; line += &format!(" | {l} - NONE {:+.1} (needs >= {need}; calibrated {l} {})", x - none, acc(&cal, l).map_or("-".into(), |c| format!("{c:.1}"))); }
                    None => { ok = false; line += &format!(" | {l} not run"); }
                }
            }
            line += if ok { "  => VALID\n" } else { "  => INVALID\n" };
            out += &line;
            if part == "all" { validity.insert(d.label(), ok); }
        }
    }

    out += "\nspeed (seconds per episode, CPU unless --model is on GPU)\n";
    out += &timing.lines("episode");
    let per_ep: f64 = timing.0.values().map(|(s, _)| s).sum::<f64>() / scored.max(1) as f64;
    out += &format!("  total {per_ep:.1} s/episode scored (writing + reading); this config x {} episodes ≈ {:.1} h\n", units.len(), per_ep * units.len() as f64 / 3600.0);
    print!("{out}");
    std::fs::write(a.out.join("summary.txt"), &out).unwrap();
    std::fs::write(a.out.join("summary.json"), serde_json::to_string_pretty(&json!({
        "model": a.model, "episodes": a.episodes, "events": a.events, "seed": a.seed, "domains": a.domains.iter().map(|d| d.label()).collect::<Vec<_>>(),
        "scored": scored, "stopped": stopped, "verdicts_notes": verdicts, "valid": validity,
        "timing_s_per_episode": timing.per_unit(),
    })).unwrap()).unwrap();
}
